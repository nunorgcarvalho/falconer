"""PoPS (polygenic priority score; Weeks et al. 2023) for one or many traits: numerical core.

The published program (pops.py v0.2) does, for one trait and one choice of genes:

  1. error covariance of the MAGMA gene Z-scores: the gene-gene correlations of `.genes.raw`,
     block-diagonal by chromosome, plus a ridge  r = |min(lambda_min, 0)| + 0.05 + 0.9 max(0, var(Z) - 1);
  2. generalised least squares of Z on six MAGMA covariates (+ intercept); Y = Z - fitted;
  3. for every feature a marginal GLS regression of Y on the feature (intercept projected out);
     features with p < 0.05, and the control features, are selected;
  4. ridge regression of Y on the selected features in the whitened space (intercept projected
     out), penalty from a grid of 25 values by exact leave-one-gene-out error (scikit-learn's
     RidgeCV); prediction = raw features x coefficients for every gene of the feature matrix.

Here the same numbers are obtained with different algebra:

  * the gene-gene correlations are banded (MAGMA lists each gene's correlation with a few dozen
    preceding genes), so is the Cholesky factor: whitening a block of features is a blocked
    forward substitution inside the envelope, O(genes x band x features) instead of a dense
    product, and no genes x genes matrix is ever formed for more than one chromosome;
  * GLS statistics are sums over chromosomes of small cross-products (`X_w' [1_w Y_w C_w]`,
    column sums of squares), so one pass over the features gives the marginal statistics of
    every trait and of every leave-one-chromosome-out fold: a fold is "total minus one
    chromosome".  Each stored block of features is read once for all traits; only the columns
    something selected are whitened again for the ridge fits;
  * the ridge fit works on the features x features Gram matrix (or genes x genes when there
    are more selected features than genes): one symmetric eigendecomposition gives the
    leave-one-out errors of all 25 penalties (hat-matrix diagonal in the eigenbasis); the Gram
    matrix of a fold is the total minus the left-out chromosome's block.

Whitening uses the same lower Cholesky factor as the published program (the leave-one-gene-out
errors are defined in that basis), so the chosen penalty is the same.
"""
import hashlib
import json
import os
import re
import time

import numpy as np
import scipy.linalg as sla
import scipy.special as ssp

ALPHAS = np.logspace(-2, 10, num=25)
COV_NAMES = ['gene_size', 'log_gene_size', 'gene_density', 'log_gene_density', 'inverse_mac', 'log_inverse_mac']
HLA = ('6', 20e6, 40e6)


def keep_freed_memory():
    """Ask glibc's malloc to serve large arrays from the heap and to keep freed heap memory.

    By default every array above 128 kB gets its own memory mapping, which is returned to the
    system when the array is freed; the next work array then starts as untouched pages again.
    This program allocates work arrays of 50-200 MB per block of features and per ridge fit,
    and on a machine under memory pressure those page faults were seen to cost four times the
    arithmetic (2 min of system time against 33 s of user time; 18 s with this setting).
    No effect, and no error, where the C library has no `mallopt` (macOS, musl).  Call once,
    before the worker processes are forked.  Returns True when the options were set."""
    try:
        import ctypes
        libc = ctypes.CDLL('libc.so.6')
        ok = libc.mallopt(-4, 0)                       # M_MMAP_MAX = 0: no separate mappings
        ok &= libc.mallopt(-1, 2 ** 31 - 1)            # M_TRIM_THRESHOLD: do not shrink the heap
        ok &= libc.mallopt(-2, 256 * 2 ** 20)          # M_TOP_PAD: grow the heap in steps of 256 MB
        return bool(ok)
    except (OSError, AttributeError):
        return False


def natural_key(s):
    return [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', str(s))]


# ----------------------------------------------------------------------------- inputs

class GeneAnnot:
    """gene annotation: ENSGID, CHR, TSS (whitespace-separated, with header)"""

    def __init__(self, path):
        import pandas as pd
        df = pd.read_csv(path, sep=r'\s+', dtype={'CHR': str})
        for c in ('ENSGID', 'CHR', 'TSS'):
            if c not in df.columns:
                raise ValueError('%s: column %s is required' % (path, c))
        self.ids = df['ENSGID'].values.astype(str)
        self.chr = df['CHR'].values.astype(str)
        self.tss = df['TSS'].values.astype(float)
        self.index = {g: i for i, g in enumerate(self.ids)}
        self.chromosomes = sorted(set(self.chr), key=natural_key)
        self.hla = (self.chr == HLA[0]) & (self.tss >= HLA[1]) & (self.tss <= HLA[2])

    def lookup(self, genes):
        try:
            return np.array([self.index[g] for g in genes], dtype=np.int64)
        except KeyError as e:
            raise ValueError('gene %s of the MAGMA results is not in the gene annotation' % e)


class Magma:
    """MAGMA gene results: Z from <prefix>.genes.out; covariates and gene-gene correlations from
    <prefix>.genes.raw.  Correlations are kept as given: for gene i the values for the k_i genes
    just before it on its chromosome (rows of a strictly lower-triangular band)."""

    def __init__(self, prefix):
        import pandas as pd
        out = pd.read_csv(prefix + '.genes.out', sep=r'\s+', dtype={'GENE': str})
        self.genes = out['GENE'].values.astype(str)
        self.z = out['ZSTAT'].values.astype(float)
        ids, chrom, meta, cnt, vals = [], [], [], [], []
        with open(prefix + '.genes.raw') as f:
            for ln, line in enumerate(f):
                if ln < 2:
                    continue
                p = line.split()
                if not p:
                    continue
                ids.append(p[0])
                chrom.append(p[1])
                meta.append((p[4], p[5], p[7]))
                cnt.append(len(p) - 9)
                vals.extend(p[9:])
        n = len(ids)
        if n != len(self.genes) or not (np.array(ids) == self.genes).all():
            raise ValueError("%s: genes of .genes.raw and .genes.out don't match" % prefix)
        self.mchr = np.array(chrom)
        brk = np.flatnonzero(self.mchr[:-1] != self.mchr[1:])
        if len(brk) != len(set(chrom)) - 1:
            raise ValueError('%s.genes.raw: chromosomes are not sequentially ordered' % prefix)
        meta = np.array(meta, dtype=float)
        self.nsnps, self.nparam, self.mac = meta[:, 0], meta[:, 1], meta[:, 2]
        self.cnt = np.array(cnt, dtype=np.int64)
        self.indptr = np.concatenate([[0], np.cumsum(self.cnt)])
        self.vals = np.array(vals, dtype=float) if vals else np.zeros(0)
        start = np.concatenate([[0], brk + 1])                         # first gene of each chromosome
        pos_in_chr = np.arange(n) - np.repeat(start, np.diff(np.concatenate([start, [n]])))
        if (self.cnt > pos_in_chr).any():
            raise ValueError('%s.genes.raw: a gene lists more correlations than it has preceding genes' % prefix)
        h = hashlib.sha1()
        for a in (self.genes.astype('S'), self.mchr.astype('S'), self.cnt, self.vals):
            h.update(np.ascontiguousarray(a).tobytes())
        self.cov_key = h.hexdigest()                                    # same genes, same correlations

    def covariates(self):
        size = self.nparam
        dens = self.nparam / self.nsnps
        imac = 1.0 / self.mac
        return np.stack((size, np.log(size), dens, np.log(dens), imac, np.log(imac)), axis=1)

    def coo(self):
        """strictly lower-triangular entries (row, column, value) in gene indices"""
        rows = np.repeat(np.arange(len(self.genes)), self.cnt)
        cols = rows - np.repeat(self.cnt, self.cnt) + (np.arange(len(self.vals)) - np.repeat(self.indptr[:-1], self.cnt))
        return rows, cols, self.vals


class ErrorCov:
    """the MAGMA error covariance as a set of chromosome blocks (labels = chromosome of the gene
    in the gene annotation, as the published program)"""

    def __init__(self, magma, labels):
        self.n = len(magma.genes)
        self.labels = np.asarray(labels)
        self.rows, self.cols, self.vals = magma.coo()
        same = self.labels[self.rows] == self.labels[self.cols]         # entries across labels are never used
        self.rows, self.cols, self.vals = self.rows[same], self.cols[same], self.vals[same]
        self._min = None

    def block(self, idx, ridge=0.0):
        """dense covariance of the genes idx (increasing gene indices of one label)"""
        m = len(idx)
        pos = np.full(self.n, -1, dtype=np.int64)
        pos[idx] = np.arange(m)
        lo, hi = np.searchsorted(self.rows, idx[0]), np.searchsorted(self.rows, idx[-1], side='right')
        r, c = pos[self.rows[lo:hi]], pos[self.cols[lo:hi]]
        ok = (r >= 0) & (c >= 0)
        A = np.zeros((m, m))
        A[r[ok], c[ok]] = self.vals[lo:hi][ok]
        A = A + A.T
        A[np.arange(m), np.arange(m)] = 1.0 + ridge
        return A

    def band(self, idx, ridge=0.0):
        """the covariance of the genes idx (as `block`) in LAPACK lower band storage, ab[i - j, j],
        and the first non-zero column of each row (the envelope of the Cholesky factor)"""
        m = len(idx)
        pos = np.full(self.n, -1, dtype=np.int64)
        pos[idx] = np.arange(m)
        lo, hi = np.searchsorted(self.rows, idx[0]), np.searchsorted(self.rows, idx[-1], side='right')
        r, c = pos[self.rows[lo:hi]], pos[self.cols[lo:hi]]
        ok = (r >= 0) & (c >= 0)
        r, c = r[ok], c[ok]
        ab = np.zeros((int((r - c).max()) + 1 if len(r) else 1, m))
        ab[r - c, c] = self.vals[lo:hi][ok]
        ab[0] = 1.0 + ridge
        first = np.arange(m)
        np.minimum.at(first, r, c)
        return ab, first

    def min_eig(self):
        """min(0, smallest eigenvalue over the blocks of all genes).  A block can only lower the
        running minimum if (block - minimum I) is not positive definite, which a banded Cholesky
        factorisation tells cheaply; only blocks that fail that test get an eigenvalue solve."""
        if self._min is None:
            lam = 0.0
            pos = np.empty(self.n, dtype=np.int64)
            blocks = [np.flatnonzero(self.labels == c) for c in set(self.labels)]
            for idx in sorted(blocks, key=len, reverse=True):
                pos[idx] = np.arange(len(idx))
                m = self.labels[self.rows] == self.labels[idx[0]]
                r, k = pos[self.rows[m]], pos[self.cols[m]]
                ab = np.zeros((int((r - k).max()) + 1 if len(r) else 1, len(idx)))
                ab[r - k, k] = self.vals[m]
                ab[0] = 1.0 - lam
                try:
                    sla.cholesky_banded(ab, lower=True, check_finite=False)
                except np.linalg.LinAlgError:
                    lam = min(lam, float(sla.eigvalsh(self.block(idx), check_finite=False, subset_by_index=[0, 0])[0]))
            self._min = lam
        return self._min

    def ridge(self, z):
        """the published regulariser (depends on the trait through var(Z))"""
        return abs(min(self.min_eig(), 0.0)) + 0.05 + 0.9 * max(0.0, float(np.var(z)) - 1.0)


class Whitener:
    """L^-1 for the genes `use` (boolean over the MAGMA genes), L = lower Cholesky factor of each
    chromosome block of (correlations + ridge I) restricted to those genes (banded factorisation).  Rows of everything
    this class returns are in block order: `order` gives the gene index of each row, `slices`
    the rows of each chromosome label.  cov = None: identity (error covariance ignored)."""

    def __init__(self, cov, labels, use, ridge, bs=32):
        labels = np.asarray(labels)
        self.blocks, self.slices, order, at = [], {}, [], 0
        for c in sorted(set(labels[use]), key=natural_key):
            idx = np.flatnonzero(use & (labels == c))
            self.slices[c] = slice(at, at + len(idx))
            at += len(idx)
            order.append(idx)
            if cov is None:
                self.blocks.append(None)
                continue
            ab, first = cov.band(idx, ridge)
            cb = sla.cholesky_banded(ab, lower=True, check_finite=False)   # L[i, j] = cb[i - j, j]
            bw = cb.shape[0] - 1
            plan = []
            for i0 in range(0, len(idx), bs):
                i1 = min(i0 + bs, len(idx))
                f = int(first[i0:i1].min())
                d = np.arange(i0, i1)[:, None] - np.arange(f, i1)[None, :]
                ok = (d >= 0) & (d <= bw)
                Lb = np.zeros(d.shape)                                   # L[i0:i1, f:i1]
                Lb[ok] = cb[d[ok], np.broadcast_to(np.arange(f, i1)[None, :], d.shape)[ok]]
                Dinv = sla.solve_triangular(Lb[:, i0 - f:], np.eye(i1 - i0), lower=True, check_finite=False)
                plan.append((i0, i1, f, np.ascontiguousarray(Dinv), np.ascontiguousarray(Dinv @ Lb[:, :i0 - f])))
            self.blocks.append(plan)
        self.order = np.concatenate(order) if order else np.zeros(0, dtype=np.int64)
        self.n = at
        self.labels = list(self.slices)

    def apply(self, B, out=None):
        """L^-1 B for B with rows in block order (blocked forward substitution in the envelope);
        out: an array of the shape of B to write into (not B itself)"""
        B = np.asarray(B, dtype=float)
        one = B.ndim == 1
        if one:
            B = B[:, None]
        W = np.empty_like(B) if out is None else out
        for c, plan in zip(self.labels, self.blocks):
            sl = self.slices[c]
            if plan is None:
                W[sl] = B[sl]
                continue
            Bb, Wb = B[sl], W[sl]
            for i0, i1, f, Dinv, M in plan:
                if i0 > f:
                    Wb[i0:i1] = Dinv @ Bb[i0:i1] - M @ Wb[f:i0]
                else:
                    Wb[i0:i1] = Dinv @ Bb[i0:i1]
        return W[:, 0] if one else W

    def rows_without(self, label):
        """row indices of all blocks except `label` (None: all rows)"""
        if label is None or label not in self.slices:
            return slice(0, self.n)
        sl = self.slices[label]
        return np.r_[0:sl.start, sl.stop:self.n]


# ----------------------------------------------------------------------------- feature matrix

class FeatureStore:
    """Gene x feature matrix in column chunks.  Two layouts:
      published   <prefix>.rows.txt, <prefix>.cols.<i>.txt, <prefix>.mat.<i>.npy   (munge_feature_directory.py)
      native      <dir>/meta.json, rows.txt, cols.txt, X.f64: the chunks one after the other in one
                  file, each genes x chunk in C order (read sequentially or memory-mapped)"""

    def __init__(self, prefix=None, num_chunks=None, native=None):
        if native is not None:
            with open(os.path.join(native, 'meta.json')) as f:
                self.meta = json.load(f)
            self.rows = np.array(open(os.path.join(native, 'rows.txt')).read().split())
            self.cols = np.array(open(os.path.join(native, 'cols.txt')).read().split())
            n, p, ch = self.meta['genes'], self.meta['features'], self.meta['chunk']
            assert n == len(self.rows) and p == len(self.cols), 'native feature store: sizes do not match meta.json'
            self.bounds = [(a, min(a + ch, p)) for a in range(0, p, ch)]
            self.path, self.native = os.path.join(native, 'X.f64'), True
        else:
            self.rows = np.array(open(prefix + '.rows.txt').read().split())
            self.native, self.files, self.bounds, cols, at = False, [], [], [], 0
            for i in range(num_chunks):
                c = open(prefix + '.cols.%d.txt' % i).read().split()
                cols.extend(c)
                self.bounds.append((at, at + len(c)))
                at += len(c)
                self.files.append(prefix + '.mat.%d.npy' % i)
            self.cols = np.array(cols)
        self.n, self.p = len(self.rows), len(self.cols)
        self.row_index = {g: i for i, g in enumerate(self.rows)}

    def block(self, k):
        """stored chunk k, whole, as a float64 array genes x features (one sequential read)"""
        a, b = self.bounds[k]
        if self.native:
            M = np.fromfile(self.path, dtype='<f8', count=self.n * (b - a), offset=8 * self.n * a).reshape(self.n, b - a)
        else:
            M = np.load(self.files[k])
        if M.shape != (self.n, b - a):
            raise ValueError('feature chunk %d: shape %s, expected %s' % (k, M.shape, (self.n, b - a)))
        return np.asarray(M, dtype=float)

    def read(self, lo, hi, rows=None):
        """columns lo:hi as float64, genes (or the given rows) x (hi - lo); memory-mapped, for a few columns"""
        parts = []
        for k, (a, b) in enumerate(self.bounds):
            if b <= lo or a >= hi:
                continue
            if self.native:
                M = np.memmap(self.path, dtype='<f8', mode='r', offset=8 * self.n * a, shape=(self.n, b - a))
            else:
                M = np.load(self.files[k], mmap_mode='r')
            M = M[:, max(lo, a) - a:min(hi, b) - a]
            parts.append(np.asarray(M, dtype=float) if rows is None else np.asarray(M[rows], dtype=float))
        return parts[0] if len(parts) == 1 else np.hstack(parts)


def write_native(store, outdir, chunk=1000):
    """convert a feature matrix to the native layout; returns the number of bytes written"""
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'rows.txt'), 'w') as f:
        f.write('\n'.join(store.rows) + '\n')
    with open(os.path.join(outdir, 'cols.txt'), 'w') as f:
        f.write('\n'.join(store.cols) + '\n')
    tmp = os.path.join(outdir, 'X.f64.tmp')
    with open(tmp, 'wb') as f:
        hold, width = [], 0                                   # re-cut the stored chunks into blocks of `chunk` features
        last = len(store.bounds) - 1
        for k in range(len(store.bounds)):
            hold.append(store.block(k))
            width += hold[-1].shape[1]
            while width >= chunk or (k == last and width > 0):
                M = np.hstack(hold) if len(hold) > 1 else hold[0]
                f.write(np.ascontiguousarray(M[:, :chunk], dtype='<f8').tobytes())
                hold, width = [M[:, chunk:]], max(width - chunk, 0)
    os.replace(tmp, os.path.join(outdir, 'X.f64'))
    with open(os.path.join(outdir, 'meta.json'), 'w') as f:
        json.dump(dict(genes=int(store.n), features=int(store.p), chunk=int(chunk), dtype='<f8', layout='chunks of '
                       'features one after the other, each genes x chunk in C order'), f)
    return 8 * store.n * store.p


# ----------------------------------------------------------------------------- ridge with leave-one-out

def ridge_loo(X, y, alphas=ALPHAS, gram=None):
    """Ridge regression without intercept, penalty chosen among `alphas` by the exact
    leave-one-out squared error (what scikit-learn's RidgeCV(fit_intercept=False) computes).

    X: n x p (already whitened and projected), y: n.  gram: X'X if the caller has it.
    Returns alpha, best score (- mean squared leave-one-out error), coefficients.
    Works in the smaller dimension: the p x p Gram matrix when n > p (hat-matrix diagonal
    h_i = sum_k Z_ik^2 / (d_k + alpha) with Z = X V, X'X = V d V'), else the n x n kernel."""
    n, p = X.shape
    alphas = np.asarray(alphas, dtype=float)
    if p == 0:
        return float(alphas[0]), -float(np.mean(y ** 2)), np.zeros(0)
    if n > p:
        G = X.T @ X if gram is None else gram
        d, V = sla.eigh(G, overwrite_a=True, check_finite=False, driver='evd')
        del G
        d = np.maximum(d, 0.0)
        Z = X @ V
        zy = Z.T @ y
        W = 1.0 / (d[:, None] + alphas[None, :])                        # p x a
        fit = Z @ (W * zy[:, None])                                     # n x a
        np.square(Z, out=Z)
        H = Z @ W                                                       # hat-matrix diagonals, n x a
        del Z
        score = -np.mean(((y[:, None] - fit) / (1.0 - H)) ** 2, axis=0)
        k = int(np.argmax(score))                                       # first maximum, as RidgeCV
        coef = V @ (zy / (d + alphas[k]))
    else:
        K = X @ X.T
        e, Q = sla.eigh(K, overwrite_a=True, check_finite=False, driver='evd')
        del K
        qy = Q.T @ y
        W = 1.0 / (e[:, None] + alphas[None, :])
        C = Q @ (W * qy[:, None])                                       # dual coefficients, n x a
        np.square(Q, out=Q)
        Ginv = Q @ W
        del Q
        score = -np.mean((C / Ginv) ** 2, axis=0)
        k = int(np.argmax(score))
        coef = X.T @ C[:, k]
    return float(alphas[k]), float(score[k]), coef


# ----------------------------------------------------------------------------- the analysis

class Options:
    """analysis options (defaults = defaults of the published program)"""

    def __init__(self, **kw):
        self.use_covariates = True
        self.use_error_cov = True
        self.chr_project = None            # lists of chromosomes; None = all of the gene annotation
        self.chr_select = None
        self.chr_train = None
        self.hla_project = True            # True = remove HLA genes
        self.hla_select = True
        self.hla_train = True
        self.p_cutoff = 0.05
        self.max_num = None
        self.subset = None                 # set of feature names, or None
        self.control = None                # set of feature names, or None
        self.loco = []                     # chromosomes left out in turn ([] = none)
        self.fold_tables = False           # keep the marginal table of every fold
        self.fixed_ridge = None            # not None: use this error-covariance ridge for every trait
        self.width = 512                   # features whitened at a time
        self.lstsq_cond = 'sklearn'        # singular-value cut-off of the covariate regression
        self.__dict__.update(kw)


def group_traits(annot, magmas, opt):
    """traits that can share the whitening: same genes, same correlations, same covariates and
    the same error-covariance ridge.  Returns a list of lists of trait indices and the ridges."""
    covs, ridge, keys = {}, [], []
    for m in magmas:
        r = 0.0
        if opt.use_error_cov:
            if m.cov_key not in covs:
                covs[m.cov_key] = ErrorCov(m, annot.chr[annot.lookup(m.genes)])
            r = float(opt.fixed_ridge) if opt.fixed_ridge is not None else covs[m.cov_key].ridge(m.z)
        ridge.append(r)
        keys.append((m.cov_key, repr(r), hashlib.sha1(np.stack((m.nsnps, m.nparam, m.mac)).tobytes()).hexdigest()))
    groups = {}
    for t, k in enumerate(keys):
        groups.setdefault(k, []).append(t)
    return list(groups.values()), ridge, covs


_S = {}                                    # state inherited by forked workers


def _gene_sets(annot, ai, opt, left_out=None):
    """boolean arrays over the MAGMA genes: used for projection, feature selection, training"""
    out = []
    for chrs, hla in ((opt.chr_project, opt.hla_project), (opt.chr_select, opt.hla_select), (opt.chr_train, opt.hla_train)):
        chrs = annot.chromosomes if chrs is None else chrs
        use = np.isin(annot.chr[ai], [c for c in chrs if c != left_out])
        if hla:
            use &= ~annot.hla[ai]
        out.append(use)
    return out


def _lstsq(A, B, cond):
    if cond == 'sklearn':                                               # scikit-learn >= 1.2 (LinearRegression)
        cond = max(A.shape) * np.finfo(float).eps
    return sla.lstsq(A, B, cond=cond, check_finite=False)[0]


def _marginal(xx, x1, xy, sc):
    """marginal GLS statistics of a block of features from cross-products (see module docstring)"""
    s11, s1y, yy, n = sc['s11'], sc['s1y'], sc['yy'], sc['n']
    ssx = xx - x1 * x1 / s11
    xyp = xy - x1 * (s1y / s11)
    yyp = yy - s1y * s1y / s11
    near = np.isclose(ssx, 0.0)
    safe = np.where(near, 1.0, ssx)
    with np.errstate(divide='ignore', invalid='ignore'):
        beta = xyp / safe
        mse = np.maximum((yyp - 2.0 * beta * xyp + beta * beta * ssx) / n, 0.0)
        se = np.sqrt(mse / safe)
        z = beta / se
        pval = ssp.chdtrc(1.0, z * z)
        r2 = 1.0 - mse / sc['vary']
    out = np.stack((beta, se, pval, r2), axis=1)
    out[near] = np.nan
    return out


def _prepare(g):
    """everything of one group that does not involve the features: Cholesky factors, whitened
    Z / covariates / intercept, the covariate projection of the full fit and of every fold"""
    S = _S
    annot, opt, magmas = S['annot'], S['opt'], [S['magmas'][t] for t in S['groups'][g]]
    m0, T = magmas[0], len(magmas)
    ai = annot.lookup(m0.genes)
    labels = annot.chr[ai]
    Y = np.stack([m.z for m in magmas], axis=1)
    folds = [None] + list(opt.loco)
    use_p, use_s, use_t = _gene_sets(annot, ai, opt)
    ecov = S['covs'].get(m0.cov_key) if opt.use_error_cov else None
    ridge = S['ridge'][S['groups'][g][0]]
    W_sel = Whitener(ecov, labels, use_s, ridge)
    W_train = W_sel if (use_t == use_s).all() else Whitener(ecov, labels, use_t, ridge)
    W_proj = W_sel if (use_p == use_s).all() else (W_train if (use_p == use_t).all() else Whitener(ecov, labels, use_p, ridge))
    # covariates (+ intercept unless one column is constant), as the published program
    if opt.use_covariates:
        C = m0.covariates()
        if not np.isclose(C.var(axis=0), 0).any():
            C = np.hstack((C, np.ones((len(C), 1))))
    else:
        C = np.zeros((len(Y), 0))
    q = C.shape[1]
    base = np.hstack((np.ones((len(Y), 1)), Y, C))                      # [1 | Y | C]
    Vs = {id(W): W.apply(base[W.order]) for W in (W_sel, W_train, W_proj)}
    gamma, Yproj = {}, {}
    Vp = Vs[id(W_proj)]
    for c in folds:                                                     # covariate projection without chromosome c
        rows = W_proj.rows_without(c)
        gamma[c] = _lstsq(Vp[rows, 1 + T:], Vp[rows, 1:1 + T], opt.lstsq_cond) if q else np.zeros((0, T))
        Yproj[c] = Y - C @ gamma[c] if q else Y
    V = Vs[id(W_sel)]
    scal = {}
    for c in folds:                                                     # scalars of the marginal regressions
        rows = W_sel.rows_without(c)
        ones = V[rows, 0]
        Yw = V[rows, 1:1 + T] - V[rows, 1 + T:] @ gamma[c]
        s11, s1y, n = float(ones @ ones), ones @ Yw, len(ones)
        yy = np.einsum('ij,ij->j', Yw, Yw)
        mean_p = (Yw.sum(axis=0) - s1y / s11 * ones.sum()) / n
        scal[c] = [dict(s11=s11, s1y=float(s1y[t]), yy=float(yy[t]), n=n,
                        vary=float((yy[t] - s1y[t] ** 2 / s11) / n - mean_p[t] ** 2)) for t in range(T)]
    store = S['store']

    def row_map(W, what):
        try:
            return np.array([store.row_index[x] for x in m0.genes[W.order]], dtype=np.int64)
        except KeyError as e:
            raise ValueError('gene %s (used for %s) is not a row of the feature matrix' % (e, what))
    in_y = {x: i for i, x in enumerate(m0.genes)}
    return dict(T=T, folds=folds, W_sel=W_sel, W_train=W_train, V_sel=V, V_train=Vs[id(W_train)], gamma=gamma,
                Y=Y, Yproj=Yproj if q else None, scal=scal, rows_sel=row_map(W_sel, 'feature selection'),
                rows_train=row_map(W_train, 'training'), ai=ai, ridge=ridge,
                yrow=np.array([in_y.get(x, -1) for x in store.rows], dtype=np.int64))


def _chunk(job):
    """one stored block of features, for some groups of traits: whiten it `width` columns at a
    time with each group's factor; marginal statistics and selection for every trait and fold"""
    k, glist = job
    S = _S
    opt = S['opt']
    M = S['store'].block(k)                                             # all genes of the matrix, raw; read once
    lo0, nb = S['store'].bounds[k][0], M.shape[1]
    elig, ctrl = S['eligible'][lo0:lo0 + nb], S['is_control'][lo0:lo0 + nb]
    out, keep, buf = {}, np.zeros(nb, dtype=bool), {}
    for g in glist:
        G = S['ctx'][g]
        W, V, T = G['W_sel'], G['V_sel'], G['T']                        # V = [1_w | Y_w | C_w]
        keys = [(c, t) for c in G['folds'] for t in range(T)]
        tables, sel = {q: [] for q in keys}, {q: [] for q in keys}
        for a in range(0, nb, opt.width):
            b = min(a + opt.width, nb)
            shape = (W.n, b - a)                                        # two work arrays per shape, reused across slices and groups
            if shape not in buf:
                buf[shape] = (np.empty(shape), np.empty(shape))
            Xc, Xw = buf[shape]
            np.take(M[:, a:b], G['rows_sel'], axis=0, out=Xc, mode='clip')
            Xc -= Xc.mean(axis=0)                                       # GLS statistics do not depend on it; less cancellation
            W.apply(Xc, out=Xw)
            tot_xx = np.einsum('ij,ij->j', Xw, Xw)
            tot_xa = Xw.T @ V
            for c in G['folds']:
                if c is not None and c in W.slices:                     # the fit without chromosome c: total minus its block
                    sl = W.slices[c]
                    xx, xa = tot_xx - np.einsum('ij,ij->j', Xw[sl], Xw[sl]), tot_xa - Xw[sl].T @ V[sl]
                else:
                    xx, xa = tot_xx, tot_xa
                for t in range(T):
                    gm = G['gamma'][c][:, t]
                    xy = xa[:, 1 + t] - (xa[:, 1 + T:] @ gm if len(gm) else 0.0)
                    tab = _marginal(xx, xa[:, 0], xy, G['scal'][c][t])
                    with np.errstate(invalid='ignore'):
                        s = elig[a:b] & ~np.isnan(tab[:, 2]) & (ctrl[a:b] | (tab[:, 2] < opt.p_cutoff))
                    sel[(c, t)].append(s)
                    if c is None or opt.fold_tables:
                        tables[(c, t)].append(tab)
                    elif opt.max_num is not None:
                        tables[(c, t)].append(tab[:, 2].copy())
        sel = {q: np.concatenate(v) for q, v in sel.items()}
        for s in sel.values():
            keep |= s
        out[g] = ({q: (np.concatenate(v) if v else None) for q, v in tables.items()}, sel)
    return k, out, keep, np.ascontiguousarray(M[:, keep])


def _fold(job):
    """ridge fit of one fold of the trait prepared by _trait: alpha, score, coefficients"""
    c, idx = job
    S = _S
    W, Xw = S['fit_W'], S['fit_Xw']
    rows = W.rows_without(c)
    ones = S['fit_ones'][rows]
    yw = S['fit_y'][c][rows]
    s11 = float(ones @ ones)
    y = yw - ones * (float(ones @ yw) / s11)
    X = Xw[np.ix_(rows, idx)] if not isinstance(rows, slice) else Xw[:, idx]
    a = X.T @ ones
    n, p = X.shape
    gram = None
    if n > p:
        Gt = S['fit_gram']
        if Gt is None:
            gram = X.T @ X
        else:                                                           # total minus the left-out chromosome
            gram = Gt[np.ix_(idx, idx)]
            if c is not None and c in W.slices:
                Xb = Xw[W.slices[c]][:, idx]
                gram -= Xb.T @ Xb
        gram -= np.outer(a, a) / s11
    X -= np.outer(ones, a / s11)                                        # project the whitened intercept out
    alpha, score, coef = ridge_loo(X, y, gram=gram)
    return c, alpha, score, coef, int(n)


def _trait(job, threads=1):
    """one trait: whiten its selected features (any fold) with the training factor, fit the
    full model and every fold, predict; hands the result to the sink and returns its message"""
    g, t = job
    S = _S
    G, opt, store, annot = S['ctx'][g], S['opt'], S['store'], S['annot']
    T, W, folds = G['T'], G['W_train'], G['folds']
    sel = {c: S['sel'][g][(c, t)] for c in folds}
    union = np.zeros(store.p, dtype=bool)
    for s in sel.values():
        union |= s
    upos = S['kept_pos'][union]                                         # columns of the kept raw matrix
    where = np.full(store.p, -1, dtype=np.int64)
    where[union] = np.arange(len(upos))
    Xc = S['raw'][np.ix_(G['rows_train'], upos)]
    Xc -= Xc.mean(axis=0)
    Xw = W.apply(Xc)
    del Xc
    V = G['V_train']
    S.update(fit_W=W, fit_Xw=Xw, fit_ones=V[:, 0], fit_gram=(Xw.T @ Xw) if (len(folds) > 1 and Xw.shape[0] > Xw.shape[1]) else None,
             fit_y={c: V[:, 1 + t] - (V[:, 1 + T:] @ G['gamma'][c][:, t] if G['gamma'][c].shape[0] else 0.0) for c in folds})
    fits = {r[0]: r[1:] for r in _map(_fold, [(c, where[sel[c]]) for c in folds], threads)}
    for k in ('fit_W', 'fit_Xw', 'fit_ones', 'fit_gram', 'fit_y'):
        S.pop(k)
    del Xw
    yrow, per = G['yrow'], {}
    tables = S['tables'][g]
    for c in folds:
        alpha, score, coef, ntrain = fits[c]
        flags = [np.where(yrow >= 0, u[np.maximum(yrow, 0)], False) for u in _gene_sets(annot, G['ai'], opt, left_out=c)]
        per[c] = dict(marginals=tables[(c, t)] if (c is None or opt.fold_tables) else None, selected=sel[c],
                      alpha=alpha, score=score, coef=coef, features=np.flatnonzero(sel[c]),
                      pred=S['raw'][:, S['kept_pos'][sel[c]]] @ coef, n_train=ntrain,
                      y=np.where(yrow >= 0, G['Y'][np.maximum(yrow, 0), t], np.nan),
                      y_proj=np.where(yrow >= 0, G['Yproj'][c][np.maximum(yrow, 0), t], np.nan) if G['Yproj'] is not None else None,
                      flags=flags, gamma=G['gamma'][c][:, t])
    full = per.pop(None)
    full['folds'] = per
    full['ridge'] = G['ridge']
    return S['sink'](S['groups'][g][t], full)


def _map(fn, jobs, threads):
    if threads > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(threads, len(jobs))) as pool:
            return pool.map(fn, jobs, chunksize=1)
    return [fn(j) for j in jobs]


def run(annot, store, magmas, opt, sink, threads=1, log=None):
    """PoPS for all traits.  `sink(trait index, result)` is called once per trait, in a worker
    process when traits run in parallel, and its return values are returned in trait order.
    A result holds:
        marginals  p x 4 (beta, se, pval, r2), selected (bool, p)
        alpha, score, coef (selected features in matrix order), features (their indices)
        pred (all genes of the feature matrix), y, y_proj, the three gene flags, ridge
        folds: {chromosome: the same items for the fit that leaves the chromosome out}

    Order of work: (1) per group of traits that share the whitening, the factors and the
    covariate projections; (2) one pass over the stored blocks of features, each read once and
    whitened with every group's factor, giving the marginal statistics and the selection of
    every trait and fold; the raw columns that anything selected are kept; (3) per trait, the
    selected columns are whitened again (a small part of the matrix) and the ridge fits run."""
    say = log or (lambda s: None)
    t0 = time.time()
    groups, ridge, covs = group_traits(annot, magmas, opt)
    eligible = np.ones(store.p, dtype=bool) if opt.subset is None else np.isin(store.cols, list(opt.subset))
    is_control = np.zeros(store.p, dtype=bool) if opt.control is None else np.isin(store.cols, list(opt.control))
    _S.clear()
    _S.update(annot=annot, store=store, magmas=magmas, opt=opt, groups=groups, ridge=ridge, covs=covs,
              eligible=eligible, is_control=is_control, sink=sink)
    t1 = time.time()
    _S['ctx'] = _map(_prepare, list(range(len(groups))), threads)
    t2 = time.time()
    nb, ng = len(store.bounds), len(groups)
    parts = max(1, min(ng, -(-threads // nb)))                          # split the groups when there are more workers than blocks
    glists = [list(range(ng))[i::parts] for i in range(parts)]
    res = _map(_chunk, [(k, gl) for k in range(nb) for gl in glists], threads)
    keep, raw, tables, sel = [], [], [dict() for _ in groups], [dict() for _ in groups]
    for k in range(nb):
        mine = [r for r in res if r[0] == k]
        kp = np.zeros(store.bounds[k][1] - store.bounds[k][0], dtype=bool)
        for r in mine:
            kp |= r[2]
        R = np.empty((store.n, int(kp.sum())))
        pos = np.cumsum(kp) - 1
        for r in mine:
            R[:, pos[r[2]]] = r[3]
            for g, (tb, sl) in r[1].items():
                for key in sl:
                    tables[g].setdefault(key, []).append(tb[key])
                    sel[g].setdefault(key, []).append(sl[key])
        keep.append(kp)
        raw.append(R)
    del res
    keep = np.concatenate(keep)
    raw = np.hstack(raw)                                                # all genes x kept features, raw
    for g in range(ng):
        tables[g] = {key: (np.concatenate(v) if v[0] is not None else None) for key, v in tables[g].items()}
        sel[g] = {key: np.concatenate(v) for key, v in sel[g].items()}
        if opt.max_num is not None:                                     # the max_num smallest p-values (controls do not count)
            for key, s in sel[g].items():
                pv = tables[g][key][:, 2] if tables[g][key].ndim == 2 else tables[g][key]
                cand = np.flatnonzero(s & ~is_control)
                if len(cand) > opt.max_num:
                    s[cand[np.argsort(pv[cand], kind='stable')[opt.max_num:]]] = False
    kept_pos = np.full(store.p, -1, dtype=np.int64)
    kept_pos[keep] = np.arange(int(keep.sum()))
    t3 = time.time()
    say('%d features, %d selected by some trait or fold' % (store.p, int(keep.sum())))
    _S.update(tables=tables, sel=sel, raw=raw, kept_pos=kept_pos)
    jobs = [(g, t) for g in range(ng) for t in range(len(groups[g]))]
    if threads > 1 and len(jobs) > 1:
        out = _map(_trait, jobs, threads)                               # traits in parallel, the folds of a trait in turn
    else:
        out = [_trait(j, threads) for j in jobs]                        # one trait at a time, its folds in parallel
    _S.clear()
    say('factors and covariate projections %.1fs (smallest eigenvalues %.1fs), feature pass %.1fs, ridge fits and output %.1fs'
        % (t2 - t0, t1 - t0, t3 - t2, time.time() - t3))
    order = [groups[g][t] for g, t in jobs]
    return [out[order.index(i)] for i in range(len(magmas))], groups


def loco_scores(annot, store, result, loco):
    """leave-one-chromosome-out score of every gene of the feature matrix: the prediction of the
    fit that left the gene's chromosome out (NaN for genes on other chromosomes or without one)"""
    chrom = np.array([annot.chr[annot.index[g]] if g in annot.index else '' for g in store.rows])
    pred = np.full(store.n, np.nan)
    yproj = np.full(store.n, np.nan)
    for c in loco:
        m = chrom == c
        pred[m] = result['folds'][c]['pred'][m]
        if result['folds'][c]['y_proj'] is not None:
            yproj[m] = result['folds'][c]['y_proj'][m]
    return chrom, pred, yproj
