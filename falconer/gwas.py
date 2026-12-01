"""Genome-wide association in memory: per-SNP least squares, many phenotypes in one pass over
the genotypes, in a population sample, within sibships, or in trios.

    from falconer import gwas
    r = gwas.assoc(G, Y, X)                                   # G: (n, m) dosages, Bed or (packed, n)
    r.beta, r.se, r.t, r.p                                    # (m, k), one column per phenotype
    r = gwas.assoc(G, Y, X, design='sib_difference', family=fid)
    r = gwas.assoc(G, Y, X, design='trio', mother=mo, father=fa)   # rows of G, or parental genotypes
    r.beta_parental, r.se_parental, r.cov                     # trio: the parental effect, cov(direct, parental)
    r.table(), r.to_dict(), r.frame('height')

Model
-----
For each SNP j and each phenotype, the ordinary least-squares fit of

    population      y = 1 a + C b + x_j beta + e
    sib_difference  y = F a + C b + x_j beta + e          F: one indicator column per family
    trio            y = 1 a + C b + x_j beta + (x_j,mother + x_j,father) beta_parental + e

with x_j the individual's dosage (copies of the counted allele), C the covariates and e
independent with constant variance.  sib_difference is the within-family regression: with
the family fixed effects only differences between members of a family inform beta, which
with families of two is the sibling-difference regression.  trio estimates the direct
effect (of the individual's own genotype) and the parental effect (of the sum of the
parents' genotypes, per parental allele) jointly; their sampling covariance is `cov`.

Computation (Frisch-Waugh-Lovell): the nuisance terms N (intercept or family indicators,
plus covariates) are removed once from the phenotypes and from the covariates, r = M Y with
M = I - N (N'N)^-1 N'; each SNP then needs only x'M x, x'M Y (and, in trios, the same with
the parental sum t and x'M t).  With Q an orthonormal basis of the covariates after removing
the intercept or the family means, M x = x_c - Q Q'x_c where x_c is x centred within its group
(the sample, or the family), and every column of V = [Q, M Y] sums to zero within each group,
so x'M Y and Q'x_c are the products g'V of the raw dosage g with V.  For packed genotypes the
C kernel (_gwas.c) gets them without decoding anything to a matrix: g takes one value per
2-bit code, so g'V is a sum of the rows of V of the individuals with each code (one pass over
the individuals for a tile of SNPs, V read once per tile, OpenMP over tiles); x_c'x_c comes
from the code counts (exactly, in integers, when no call is missing) and the per-family sums;
in trios the products of own and parental dosages come from joint histograms of the codes.
Dense input (and packed input without a C compiler) is decoded in blocks of SNPs, imputed
and centred, and multiplied by V with BLAS.  Memory: the genotypes as given, V, and the
per-SNP outputs (dense input: plus one block of `block_snps` x n doubles, three in trios).

Estimates and standard errors are the usual ones: beta = x'M y / x'M x, residual variance
s2 = (y'M y - beta x'M y) / df with df = n - rank(N) - (1, or 2 in trios), se =
sqrt(s2 / x'M x); in trios the 2 x 2 system of (x, t).  t = beta / se and p is its two-sided
p-value under Student's t with df degrees of freedom.

Conventions
-----------
* Counted allele: genotypes from a .bed (`falconer.geno.Bed`, or a (packed, n) tuple in
  PLINK's SNP-major 2-bit layout) count A1, the first allele of the .bim (code 00 = two
  copies), as everywhere in the suite.  A dense (n, m) matrix counts whatever it holds;
  it may hold dosages that are not whole numbers (imputed dosages).
* Missing genotype calls (code 01; NaN or a negative value in a dense matrix) are replaced
  by the mean of the observed calls of the individuals used at that SNP.  `n_obs` counts the
  observed calls; `freq` is the frequency of the counted allele among them.
* Individuals: rows of Y (and X, family, mother, father) are the rows of the genotypes.  An
  individual is used when every phenotype and covariate is observed (not NaN) and the design
  can use it: in sib_difference it needs a family label shared with at least one other used
  individual (labels: integers with -1 for none, or strings with '' for none); in trio with
  parent indices both parents must be known.  Fit traits with different missing individuals
  in separate calls.
* Covariates are reduced to a linearly independent set after removing the intercept or the
  family means (pivoted QR, a column is dropped when its pivot is below max(n, c) x eps x
  the largest, or below 1e-12); a constant column, or one constant within families, is
  dropped.  `covariates` names the columns kept.
* SNPs with no variation left after removing the nuisance terms (x'M x <= 1e-9 n), and in
  trios also those whose own and parental genotypes are collinear (determinant <= 1e-9 x
  x'M x t'M t, e.g. every genotype the same as the parental mean), get NaN.
* These rules are those of popstatgensim's native GWAS (`cohort/gwas.py`), which this module
  reproduces to rounding error (see gwas/README.md).

Threads: n_threads limits the kernel's OpenMP team (per call) and BLAS (scoped to the call
with falconer.threads.blas_threads).
"""
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import build
from .results import Result
from .threads import available_cpus, blas_threads

__all__ = ['DESIGNS', 'GWASResult', 'assoc']

DESIGNS = ('population', 'sib_difference', 'trio')

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_gwas.c')
_BLOCK_BYTES = 1 << 26          # decoded genotypes per block: 64 MB of doubles
_TOL = 1e-9                     # degenerate SNPs (popstatgensim's rule)

# dosage per 2-bit code (copies of A1): 00 -> 2, 01 -> missing, 10 -> 1, 11 -> 0
_LUT = np.empty((256, 4), dtype=np.float64)
for _b in range(256):
    for _k in range(4):
        _LUT[_b, _k] = (2.0, np.nan, 1.0, 0.0)[(_b >> (2 * _k)) & 3]


def _lib():
    lib = build.load(_SRC, openmp=True)
    if lib is not None and not getattr(lib, '_fsg_ready', False):
        import ctypes
        p, i64, ci = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        lib.fsg_gwas_xv.argtypes = [p, i64, p, i64, i64, i64, p, i64, i64, p, i64, p, p, p, p, ci]
        lib.fsg_gwas_xv.restype = None
        lib.fsg_gwas_trio.argtypes = [p, p, p, p, p, p, i64, i64, i64, i64, p, i64,
                                      p, p, p, p, p, p, p, ci]
        lib.fsg_gwas_trio.restype = None
        lib._fsg_ready = True
    return lib


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------
@dataclass
class GWASResult(Result):
    """The result of `assoc`.  Per-SNP arrays have one row per input SNP (in the input
    order) and, where per phenotype, one column per phenotype (in the order of `traits`).

    beta, se, t, p   (m, k) effect of one copy of the counted allele (the direct effect in
                     trios), its standard error, beta / se and the two-sided p-value
    beta_parental, se_parental, t_parental, p_parental, cov
                     (m, k) trio only (else None): effect of one parental copy, and the
                     sampling covariance of beta and beta_parental
    freq, n_obs      (m,) frequency of the counted allele and number of observed calls among
                     the individuals used (in trios, of the offspring)
    n, df            individuals used, residual degrees of freedom
    n_groups         families used (sib_difference), else 1
    individuals      (n,) rows of the input used, ascending

    table(), per trait: lambda_gc (median chi^2 / 0.4549, chi^2 = t^2) and mean_chisq, with
    the label 'direct' / 'parental' in trios (no label otherwise); se NaN."""
    design: str
    traits: list
    covariates: list
    n: int
    df: int
    n_groups: int
    beta: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray
    freq: np.ndarray
    n_obs: np.ndarray
    beta_parental: np.ndarray = None
    se_parental: np.ndarray = None
    t_parental: np.ndarray = None
    p_parental: np.ndarray = None
    cov: np.ndarray = None
    individuals: np.ndarray = field(default=None, repr=False)

    _dict_exclude = ('beta', 'se', 't', 'p', 'freq', 'n_obs', 'beta_parental', 'se_parental',
                     't_parental', 'p_parental', 'cov', 'individuals')

    @property
    def m(self):
        return self.beta.shape[0]

    def _effects(self):
        if self.design == 'trio':
            return (('direct', self.t), ('parental', self.t_parental))
        return ((None, self.t),)

    def _params(self):
        for k, tr in enumerate(self.traits):
            for lab, t in self._effects():
                chi2 = t[:, k] ** 2
                chi2 = chi2[np.isfinite(chi2)]
                med = float(np.median(chi2)) / 0.454936423119572 if len(chi2) else math.nan
                yield 'lambda_gc', lab, (tr,), med, None
                yield 'mean_chisq', lab, (tr,), float(np.mean(chi2)) if len(chi2) else math.nan, None

    def _col(self, trait):
        if isinstance(trait, (int, np.integer)):
            return int(trait)
        try:
            return self.traits.index(trait)
        except ValueError:
            raise KeyError('no trait %r; the traits are %s' % (trait, self.traits))

    def frame(self, trait=0, bim=None):
        """pandas DataFrame of one phenotype's statistics (trait: name or column), one row
        per SNP.  With bim (a DataFrame as falconer.geno.read_bim returns, one row per SNP)
        the columns CHR SNP BP A1 A2 come first; A1 is the counted allele."""
        import pandas as pd
        k = self._col(trait)
        cols = {}
        if bim is not None:
            if len(bim) != self.m:
                raise ValueError('bim must have one row per SNP (%d)' % self.m)
            for c in ('CHR', 'SNP', 'BP', 'A1', 'A2'):
                cols[c] = np.asarray(bim[c])
        cols.update(FREQ=self.freq, N_OBS=self.n_obs, BETA=self.beta[:, k], SE=self.se[:, k],
                    T=self.t[:, k], P=self.p[:, k])
        if self.design == 'trio':
            cols.update(BETA_PAR=self.beta_parental[:, k], SE_PAR=self.se_parental[:, k],
                        T_PAR=self.t_parental[:, k], P_PAR=self.p_parental[:, k], COV=self.cov[:, k])
        return pd.DataFrame(cols)


# --------------------------------------------------------------------------
# genotype sources
# --------------------------------------------------------------------------
class _Source(object):
    """Genotypes as given: 2-bit packed (Bed, (packed, n)) or a dense (n, m) matrix.
    `centered(rows, lo, hi, starts)` returns SNPs lo..hi-1 of the rows (None: all, in order),
    decoded, imputed and centred within the groups `starts` (the NumPy path: dense input, or
    packed input without the C kernel)."""

    def __init__(self, geno, what='geno'):
        self.packed = None
        if isinstance(geno, tuple):
            if len(geno) != 2:
                raise ValueError('%s: a tuple must be (packed, n)' % what)
            self.packed = np.ascontiguousarray(geno[0], dtype=np.uint8)
            self.n = int(geno[1])
        elif hasattr(geno, 'packed') and hasattr(geno, 'n'):          # falconer.geno.Bed
            self.packed = np.ascontiguousarray(geno.packed, dtype=np.uint8)
            self.n = int(geno.n)
        else:
            self.dense = np.asarray(geno)
            if self.dense.ndim != 2:
                raise ValueError('%s must be an (n, m) dosage matrix, a falconer.geno.Bed, or a '
                                 '(packed, n) tuple' % what)
            if self.dense.dtype.kind not in 'biuf':
                raise ValueError('%s: dosages must be numbers' % what)
            self.n, self.m = self.dense.shape
            return
        if self.packed.ndim != 2 or self.packed.shape[1] != (self.n + 3) // 4:
            raise ValueError('%s: packed genotypes must be (m, ceil(n/4)) = (m, %d), got %s'
                             % (what, (self.n + 3) // 4, self.packed.shape))
        self.m = self.packed.shape[0]
        self.bps = self.packed.shape[1]

    def centered(self, rows, lo, hi, starts, out):
        w = hi - lo
        n = self.n if rows is None else len(rows)
        X = out[:w * n].reshape(w, n)
        if self.packed is not None:
            g = _LUT[self.packed[lo:hi]].reshape(w, -1)[:, :self.n]
            X[...] = g if rows is None else g[:, rows]
        else:
            g = self.dense[:, lo:hi] if rows is None else self.dense[rows, lo:hi]
            X[...] = g.T
        return _center(X, starts)


def _center(X, starts):
    """Impute and centre, in place, the (w, n) dosages X (NaN or negative: missing); returns
    X, the sums and numbers of the called dosages, and the sums of squares of the result."""
    miss = ~(X >= 0)
    if miss.any():
        nobs = (~miss).sum(axis=1)
        X[miss] = 0.0
        s = X.sum(axis=1)
        mu = np.divide(s, nobs, out=np.zeros(len(s)), where=nobs > 0)
        X[miss] = np.take(mu, np.nonzero(miss)[0])
    else:
        nobs = np.full(X.shape[0], X.shape[1], dtype=np.int64)
        s = X.sum(axis=1)
    if len(starts) == 2:
        X -= X.mean(axis=1)[:, None]
    else:
        size = np.diff(starts)
        gm = np.add.reduceat(X, starts[:-1], axis=1) / size
        X -= np.repeat(gm, size, axis=1)
    ss = np.einsum('ij,ij->i', X, X)
    return X, s, nobs, ss


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------
def _matrix(name, a, n):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] != n:
        raise ValueError('%s must have one row per individual of the genotypes (%d), got shape %s'
                         % (name, n, np.shape(a)))
    return a


def _labels(family, n):
    """(n,) family labels -> (n,) bool labelled."""
    fam = np.asarray(family)
    if fam.shape != (n,):
        raise ValueError('family must have one label per individual (%d), got shape %s' % (n, fam.shape))
    if fam.dtype.kind in 'iu':
        return fam, fam >= 0
    if fam.dtype.kind == 'f':
        ok = np.isfinite(fam) & (fam >= 0)
        return np.where(ok, fam, -1).astype(np.int64), ok
    fam = fam.astype(str)
    return fam, (fam != '') & (fam != 'None') & (fam != 'nan')


def _parents(mother, father, n, m):
    """Trio parents: index arrays into the genotypes, or genotype sources aligned with them."""
    index = [not isinstance(v, tuple) and not hasattr(v, 'packed') and np.ndim(v) == 1
             and np.asarray(v).dtype.kind in 'iu' for v in (mother, father)]
    if index[0] != index[1]:
        raise ValueError('mother and father must both be row indices, or both genotypes')
    if index[0]:
        mo, fa = (np.asarray(v, dtype=np.int64) for v in (mother, father))
        for v, nm in ((mo, 'mother'), (fa, 'father')):
            if v.shape != (n,):
                raise ValueError('%s must have one index per individual (%d)' % (nm, n))
            if v.max(initial=-1) >= n:
                raise ValueError('%s indices out of bounds' % nm)
        return mo, fa, None, None
    src = []
    for v, nm in ((mother, 'mother'), (father, 'father')):
        s = _Source(v, nm)
        if s.n != n or s.m != m:
            raise ValueError('%s genotypes must have the shape of geno (%d individuals, %d SNPs), got (%d, %d)'
                             % (nm, n, m, s.n, s.m))
        src.append(s)
    return None, None, src[0], src[1]


def _reduce(A, starts):
    """Remove the mean of each group of consecutive rows (one group: the column means)."""
    if len(starts) == 2:
        return A - A.mean(axis=0)
    size = np.diff(starts)
    gm = np.add.reduceat(A, starts[:-1], axis=0) / size[:, None]
    return A - np.repeat(gm, size, axis=0)


def _basis(C, names, say, removed):
    """Orthonormal basis of the columns of C (already group-centred) and the names of a
    linearly independent subset (popstatgensim's rank rule)."""
    from scipy.linalg import qr
    if C.shape[1] == 0:
        return np.zeros((C.shape[0], 0)), []
    Q, R, piv = qr(C, mode='economic', pivoting=True)
    d = np.abs(np.diag(R))
    tol = max(C.shape) * np.finfo(float).eps * (d[0] if d.size else 0.0)
    r = int(np.sum(d > max(tol, 1e-12)))
    kept = [names[j] for j in sorted(piv[:r])]
    if r < C.shape[1]:
        say('dropped %d covariate(s) that are constant or linearly dependent after removing the %s: %s'
            % (C.shape[1] - r, removed, ', '.join(names[j] for j in sorted(piv[r:]))))
    return np.ascontiguousarray(Q[:, :r]), kept


# --------------------------------------------------------------------------
# association
# --------------------------------------------------------------------------
def assoc(geno, Y, X=None, *, design='population', family=None, mother=None, father=None,
          traits=None, covariate_names=None, block_snps=None, log=None, n_threads=1):
    """Per-SNP association of one or several phenotypes, one pass over the genotypes.
    Returns a GWASResult (see the module docstring for the model and the conventions).

    geno      genotypes of n individuals at m SNPs: an (n, m) dosage matrix (any numeric
              dtype; missing NaN or negative), a falconer.geno.Bed, or a tuple (packed, n)
              with packed the (m, ceil(n/4)) uint8 SNP-major 2-bit matrix (a .bed body)
    Y         (n,) or (n, k) phenotypes; NaN = missing (the individual is not used)
    X         (n, c) covariates or None; the intercept (or the family effects) is implied
    design    'population', 'sib_difference' or 'trio'
    family    sib_difference: (n,) family labels (integers, -1 = none; or strings, '' = none)
    mother, father
              trio: either (n,) integer row indices into geno (-1 = unknown; individuals
              with both parents known and observed phenotypes are the offspring analysed),
              or genotypes of the same kind and shape as geno whose row i is the parent of
              row i of geno
    traits    names of the phenotypes (default 'y', or 'y1', 'y2', ...)
    covariate_names  names of the columns of X (default 'x1', 'x2', ...)
    block_snps  SNPs per block (default: 4096 for packed genotypes with the C kernel; for
              dense input, as many as make about 64 MB of decoded doubles)
    log       callable for the progress lines (all lines also go to result.messages)
    n_threads threads of the kernel and BLAS (None: all available to the process for the
              kernel, BLAS left unchanged)"""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    if design not in DESIGNS:
        raise ValueError('design must be one of %s, got %r' % (DESIGNS, design))
    src = _Source(geno)
    n_all, m = src.n, src.m
    Y = _matrix('Y', Y, n_all)
    k = Y.shape[1]
    traits = list(traits) if traits is not None else (['y'] if k == 1 else ['y%d' % (j + 1) for j in range(k)])
    traits = [str(t) for t in traits]
    if len(traits) != k or len(set(traits)) != k:
        raise ValueError('traits must give one distinct name per column of Y')
    if X is None:
        X = np.zeros((n_all, 0))
        cnames = []
    else:
        X = _matrix('X', X, n_all)
        cnames = [str(c) for c in covariate_names] if covariate_names is not None else \
            ['x%d' % (j + 1) for j in range(X.shape[1])]
        if len(cnames) != X.shape[1]:
            raise ValueError('covariate_names must name each column of X')
    ok = np.all(np.isfinite(Y), axis=1) & np.all(np.isfinite(X), axis=1)
    if ok.sum() < n_all:
        say('%d of %d individuals have every phenotype and covariate observed' % (ok.sum(), n_all))

    if design != 'sib_difference' and family is not None:
        raise ValueError("family= is used by design='sib_difference' only")
    if design != 'trio' and (mother is not None or father is not None):
        raise ValueError("mother= and father= are used by design='trio' only")
    mo = fa = msrc = fsrc = None
    if design == 'trio':
        if mother is None or father is None:
            raise ValueError("design='trio' needs mother= and father=")
        mo, fa, msrc, fsrc = _parents(mother, father, n_all, m)
        if mo is not None:
            ok &= (mo >= 0) & (fa >= 0)
    if design == 'sib_difference':
        if family is None:
            raise ValueError("design='sib_difference' needs family= labels")
        lab, labelled = _labels(family, n_all)
        ok &= labelled
        cand = np.flatnonzero(ok)
        _, inv, cnt = np.unique(lab[cand], return_inverse=True, return_counts=True)
        rows = cand[cnt[inv.reshape(-1)] >= 2]
        _, gid = np.unique(lab[rows], return_inverse=True)
        gid = gid.reshape(-1)
        order = np.argsort(gid, kind='stable')
        rows, gid = rows[order], gid[order]
        G = int(gid[-1]) + 1 if len(gid) else 0
        starts = np.r_[0, np.flatnonzero(np.diff(gid)) + 1, len(gid)].astype(np.int64)
        if len(rows) < len(cand):
            say('%d individual(s) without another member of their family dropped' % (len(cand) - len(rows)))
        if G < 2:
            raise ValueError('sib_difference needs at least two families with two or more members')
    else:
        rows = np.flatnonzero(ok)
        G = 1
        starts = np.array([0, len(rows)], dtype=np.int64)
    n = len(rows)
    if n == 0:
        raise ValueError('no individuals to analyse')

    nt = int(n_threads) if n_threads else available_cpus()
    t0 = time.time()
    with blas_threads(n_threads):
        Q, cnames_kept = _basis(_reduce(X[rows], starts), cnames, say,
                                'family means' if G > 1 else 'intercept')
        r = Q.shape[1]
        trio = design == 'trio'
        df = n - (G + r) - (2 if trio else 1)
        if df < 1:
            raise ValueError('no residual degrees of freedom (%d individuals used)' % n)
        Yr = _reduce(Y[rows], starts)
        if r:
            Yr -= Q @ (Q.T @ Yr)
        yy = np.einsum('ij,ij->j', Yr, Yr)
        V = np.ascontiguousarray(np.column_stack([Q, Yr]))
        crows = None if np.array_equal(rows, np.arange(n_all)) else np.ascontiguousarray(rows, dtype=np.int64)
        if trio:
            if mo is not None:
                prow = [np.ascontiguousarray(mo[rows]), np.ascontiguousarray(fa[rows])]
                psrc = [src, src]
            else:
                prow, psrc = [crows, crows], [msrc, fsrc]
        lib = _lib()
        kernel = lib is not None and src.packed is not None and \
            (not trio or all(ps.packed is not None for ps in psrc))
        c = V.shape[1]
        if kernel:                       # nothing decoded: blocks only bound the outputs
            w = int(block_snps) if block_snps else 4096
            cp = -(-(c + 1) // 8) * 8    # V padded to a multiple of 8 columns, one of them ones
            Vk = np.zeros((n, cp))
            Vk[:, :c] = V
            Vk[:, c] = 1.0
        else:                            # decoded blocks of (w, n) doubles
            n_arr = 3 if trio else 1
            w = int(block_snps) if block_snps else int(min(8192, max(16, _BLOCK_BYTES // (8 * n * n_arr))))
            bufs = [np.empty(min(w, m) * n) for _ in range(n_arr)]
        w = max(1, min(w, m))
        timing = dict(setup=time.time() - t0)

        names = ('beta', 'se') + (('beta_parental', 'se_parental', 'cov') if trio else ())
        out = {nm: np.full((m, k), np.nan) for nm in names}
        freq = np.full(m, np.nan)
        n_obs = np.zeros(m, dtype=np.int64)
        t_pass = t_est = 0.0
        P = build.ptr
        for lo in range(0, m, w):
            hi = min(m, lo + w)
            wb = hi - lo
            ta = time.time()
            if kernel:
                s, nobs = np.empty(wb), np.empty(wb, dtype=np.int64)
                if not trio:
                    A, ss = np.empty((wb, cp)), np.empty(wb)
                    lib.fsg_gwas_xv(P(src.packed), src.bps, P(crows), n, lo, wb, P(Vk), cp, c, P(starts),
                                    len(starts) - 1, P(A), P(s), P(nobs), P(ss), nt)
                else:
                    A, At = np.empty((wb, cp)), np.empty((wb, cp))
                    ss, tt, xt = np.empty(wb), np.empty(wb), np.empty(wb)
                    lib.fsg_gwas_trio(P(src.packed), P(crows), P(psrc[0].packed), P(prow[0]),
                                      P(psrc[1].packed), P(prow[1]), src.bps, n, lo, wb, P(Vk), cp,
                                      P(A), P(At), P(s), P(nobs), P(ss), P(tt), P(xt), nt)
                QX, sxy = A[:, :r], A[:, r:c]
                sxx = ss - np.einsum('ij,ij->i', QX, QX)
                if trio:
                    QT, sty = At[:, :r], At[:, r:c]
                    stt = tt - np.einsum('ij,ij->i', QT, QT)
                    sxt = xt - np.einsum('ij,ij->i', QX, QT)
            else:
                Xc, s, nobs, ss = src.centered(crows, lo, hi, starts, bufs[0])
                A = Xc @ V
                QX, sxy = A[:, :r], A[:, r:]
                sxx = ss - np.einsum('ij,ij->i', QX, QX)
                if trio:
                    Tm = psrc[0].centered(prow[0], lo, hi, starts, bufs[1])[0]
                    Tm += psrc[1].centered(prow[1], lo, hi, starts, bufs[2])[0]
                    At = Tm @ V
                    QT, sty = At[:, :r], At[:, r:]
                    stt = np.einsum('ij,ij->i', Tm, Tm) - np.einsum('ij,ij->i', QT, QT)
                    sxt = np.einsum('ij,ij->i', Xc, Tm) - np.einsum('ij,ij->i', QX, QT)
            tb = time.time()
            with np.errstate(divide='ignore', invalid='ignore'):
                freq[lo:hi] = s / (2.0 * nobs)
            n_obs[lo:hi] = nobs
            if not trio:
                good = sxx > _TOL * n
                b = sxy[good] / sxx[good, None]
                s2 = (yy[None, :] - b * sxy[good]) / df
                out['beta'][lo:hi][good] = b
                out['se'][lo:hi][good] = np.sqrt(s2 / sxx[good, None])
            else:
                det = sxx * stt - sxt ** 2
                good = (sxx > _TOL * n) & (stt > _TOL * n) & (det > _TOL * sxx * stt)
                with np.errstate(divide='ignore', invalid='ignore'):
                    inv = np.where(good, 1.0 / det, np.nan)[:, None]
                    bd = (stt[:, None] * sxy - sxt[:, None] * sty) * inv
                    bp = (sxx[:, None] * sty - sxt[:, None] * sxy) * inv
                    s2 = (yy[None, :] - bd * sxy - bp * sty) / df
                    out['beta'][lo:hi] = bd
                    out['beta_parental'][lo:hi] = bp
                    out['se'][lo:hi] = np.sqrt(s2 * stt[:, None] * inv)
                    out['se_parental'][lo:hi] = np.sqrt(s2 * sxx[:, None] * inv)
                    out['cov'][lo:hi] = -s2 * sxt[:, None] * inv
            t_pass += tb - ta
            t_est += time.time() - tb
    from scipy.special import stdtr

    def tp(b, se):
        with np.errstate(divide='ignore', invalid='ignore'):
            t = b / se
        return t, 2.0 * stdtr(df, -np.abs(t))

    t, p = tp(out['beta'], out['se'])
    extra = {}
    if trio:
        tpar, ppar = tp(out['beta_parental'], out['se_parental'])
        extra = dict(beta_parental=out['beta_parental'], se_parental=out['se_parental'],
                     t_parental=tpar, p_parental=ppar, cov=out['cov'])
    n_nan = int(np.sum(~np.isfinite(out['beta'][:, 0]))) if k else 0
    res = GWASResult(design=design, traits=traits, covariates=cnames_kept, n=int(n), df=int(df),
                     n_groups=int(G), beta=out['beta'], se=out['se'], t=t, p=p, freq=freq,
                     n_obs=n_obs, individuals=np.sort(rows), messages=msgs, **extra,
                     diagnostics=dict(n_snps=int(m), n_traits=int(k), block_snps=int(w),
                                      n_snps_undefined=n_nan,
                                      kernel=bool(kernel)))
    say('GWAS (%s): %d individuals%s, %d SNPs, %d phenotype(s), %d covariate(s), df = %d'
        % (design, n, ' in %d families' % G if design == 'sib_difference' else '', m, k, r, df))
    if n_nan:
        say('%d SNP(s) without variation after removing the nuisance terms: NaN' % n_nan)
    res.timing = dict(timing, genotypes=t_pass, estimates=t_est, total=time.time() - t_start)
    return res
