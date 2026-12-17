r"""Randomized Haseman-Elston RDR straight from genotypes: no n x n matrix is formed.

    from falconer import rdr
    res = rdr.fit_streaming(bed, y, pcs, mother=mo, father=fa)      # true parents (rows of bed)
    res = rdr.fit_streaming(geno, y, pcs, parental_sum=S)           # imputed parental sums
    res.v_direct, res.v_nondirect, res.fit.n_probes                 # -> RDRResult
    ops = rdr.operators(bed, mother=mo, father=fa)                  # build once ...
    res = rdr.fit_streaming(ops, y1, pcs)                           # ... fit many phenotypes
    res = rdr.fit(ops, y2, pcs, method='he', n_probes=100)          # the same fit

What it computes
----------------
The fit of `falconer.rdr.fit(grm.rdr(...), y, pcs, method='he')`, the exact route, with the
same matrices, centering, scaling, covariates and PC accounting:

    Z_o = (x_o - 2 p_o) / sqrt(2 p_o (1 - p_o)),   Z_p = (g - 4 p_par) / sqrt(2 p_par (1 - p_par))
    R_oo = Z_o Z_o' / M,   R_pp = Z_p Z_p' / (2 M),   R_op = (Z_o Z_p' + Z_p Z_o') / (2 M)

with g the parental sum, p_o and p_par the in-sample frequencies of the offspring and their
parents over the offspring rows (`grm.rdr`'s, or `freq` for both), M the sites polymorphic
in both, and missing calls at the mean (Z = 0; a missing parent counts as 2 p_par).  Only
the moment equations' traces tr(P A_a P K_k) are estimated, from random probes, by
`falconer.he_stream` (see its docstring): y'R y, tr(R), the diagonals and every covariate term
are exact.  The same two projections Z_o' w and Z_p' w serve all three matrices,

    R_op w = (Z_o (Z_p' w) + Z_p (Z_o' w)) / (2 M),

and the trace of R_op, sum_i z_o,i' z_p,i / M, is computed from the genotypes.  It is not n:
each diagonal entry is the offspring-parental-sum covariance of one individual's standardized
genotypes, about 1 in expectation with true parents under random mating (with sampling noise,
and missing calls pulling it down), and less with imputed sums, by the imputation's
shrinkage.

The parental matrix needs no second genotype matrix:

* true parents as rows of geno (mother=, father= indices): Z_p is the packed-genotype
  operator `pca.Standardized` over the rows [mothers; fathers], with the parental frequency
  as its centering and scale, folded (row i of Z_p = mother row i + father row i), so that
  Z_p w is one kernel product and Z_p' u one transposed product of [u; u];
* parental genotypes aligned with the offspring (mother=, father= genotypes): two such
  operators with the pooled parental frequency, summed;
* parental sums (parental_sum=, dense (n, m) on the 0-4 scale or fam_impute's
  (values_mt, target_of)): decoded block by block exactly as `grm.rdr` decodes them, and
  multiplied through BLAS (one decoded site block in memory).

Cost: per probe and fixed-effect column, one Z'U and two Z V products over the sites for
each operator (the [mothers; fathers] operator has 2n rows), so about 9 n m (B + c) kernel
operations with true parents, against 2 n m (B + c) for one GRM in `he.fit_streaming`.
Memory: O(n (B + c)) plus, per operator, a packed copy of its rows in each layout (SNP-major
and individual-major, n m / 4 bytes each; 2n m / 4 for the parents), so Z'U runs over the
operator's rows only, whatever else the input holds; for the jackknife, the per-block
products in single precision (12 n (B + c) bytes per block) when they fit `max_memory_gb`.
BLAS runs on one thread.

Standard errors (se=, see `falconer.he_stream`): 'sandwich', the randomized Gaussian
sandwich of the exact route (`he.fit`'s) from se_probes of the fit's probes plus the Monte
Carlo variance of the traces; 'jackknife', a delete-one-block jackknife over sites (n_blocks
contiguous blocks), as `he.fit_streaming`; or None.  The default 'auto' is the sandwich for
parental sums (parental_sum=, i.e. imputed parents) and the jackknife for parental genotypes
(true parents, mother=/father=).  The jackknife cannot see the phenotype variance carried by
entries of R_pp and R_op that are nearly the same in every site block, which imputed sums make
common (each is built from a person's own and relatives' genotypes): with fam_impute's sums
(two generations, about 2,000 and 4,900 people, 140 datasets) its standard errors were 0.26
to 0.81 of the actual spread of the estimates, the sandwich's 0.88 to 1.16, as the exact
route's.  With true parents of one generation both are calibrated (1.0 to 1.2).  The sandwich
costs about 0.6 of the fit's passes at 100 probes, as the jackknife does once its per-block
products no longer fit in max_memory_gb, and stores none of them.
The PC variance (`pc_var` and its parts) is computed exactly as in `rdr.fit`, with the
products R_k A of the fixed-effect columns formed from the genotypes.

Rows: y, pcs, X and direct_pcs have one row per offspring row of the operators
(`RDROperators.individuals`, as for `grm.rdr`'s matrices): all rows of geno, `rows`, or with
parent indices the rows with both parents known.  Individuals with a missing phenotype,
covariate or PC are dropped after the frequencies are computed (as `rdr.fit` subsets
`grm.rdr`'s matrices).
"""
import threading
import time

import numpy as np

from . import grm as _grm
from .pca import Standardized
from .threads import available_cpus

__all__ = ['RDROperators', 'operators', 'fit_streaming']


# --------------------------------------------------------------------------
# per-block operators
# --------------------------------------------------------------------------
class _View(object):
    """Rows of one or several per-block operators combined: output row i is the sum over
    `bases` and over the `fold` row groups of base row (f n0 + i), then the rows `sel` (None:
    all n0).  matvec, rmatvec and block as `pca.Standardized`, 2-D arguments."""

    def __init__(self, bases, fold, sel, polymorphic):
        self.bases, self.fold = list(bases), int(fold)
        self.n0 = self.bases[0].n // self.fold
        self.sel = None if sel is None else np.ascontiguousarray(sel, dtype=np.int64)
        self.n = self.n0 if self.sel is None else len(self.sel)
        self.m = self.bases[0].m
        self.polymorphic = polymorphic
        self.kernel = all(getattr(b, 'kernel', False) for b in self.bases)

    def subset(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        return _View(self.bases, self.fold, idx if self.sel is None else self.sel[idx], self.polymorphic)

    def _fold(self, X):
        if self.fold > 1:
            X = X.reshape(self.fold, self.n0, -1).sum(axis=0)
        return X if self.sel is None else X[self.sel]

    def matvec(self, V):
        V = np.asarray(V, dtype=np.float64)
        out = None
        for b in self.bases:
            o = self._fold(b.matvec(V).reshape(b.n, -1))
            out = o if out is None else out + o
        return out[:, 0] if V.ndim == 1 else out

    def rmatvec(self, U):
        U = np.asarray(U, dtype=np.float64)
        U2 = U.reshape(self.n, -1)
        if self.sel is not None:
            full = np.zeros((self.n0, U2.shape[1]))
            full[self.sel] = U2
            U2 = full
        if self.fold > 1:
            U2 = np.tile(U2, (self.fold, 1))
        out = None
        for b in self.bases:
            o = b.rmatvec(U2)
            out = o if out is None else out + o
        return out[:, 0] if U.ndim == 1 else out

    def block(self, lo, hi):
        out = None
        for b in self.bases:
            o = self._fold(b.block(lo, hi))
            out = o if out is None else out + o
        return out


class _BlockCache(object):
    """Thread-safe 1-slot cache holding the last decoded block for one RDROperators."""

    def __init__(self):
        self._lock = threading.Lock()
        self._owner = None
        self._data = None

    def get(self, owner, build):
        with self._lock:
            if self._owner is owner and self._data is not None:
                return self._data
            self._owner = None
            self._data = None
            arr = build()
            self._owner = owner
            self._data = arr
            return arr

    def clear(self):
        with self._lock:
            self._owner = None
            self._data = None


class _Decoded(object):
    """Dense standardized values of one site block (parental sums): decoded by the `grm`
    source (`_Geno` dense, or `_TargetSum`) with the per-site table `lut` (centre, scale,
    value if missing), held as (p, n) float32 values while the block is in use (one block at
    a time per RDROperators instance), multiplied through BLAS."""
    kernel = False

    def __init__(self, src, rows, cols, lut, n_threads, cache=None):
        self.src, self.rows = src, rows
        self.cols = np.ascontiguousarray(cols, dtype=np.int64)
        self.lut = np.ascontiguousarray(lut, dtype=np.float64)
        self.n = src.n if rows is None else len(rows)
        self.m = len(self.cols)
        self.nt = n_threads
        self._cache = _BlockCache() if cache is None else cache

    def _build(self):
        out = np.empty((self.m, self.n), dtype=np.float32)
        self.src.decode(self.rows, self.cols, self.lut, out, self.nt)
        return out

    def _Zt(self):
        return self._cache.get(self, self._build)

    def matvec(self, V):
        return (self._Zt().T @ np.asarray(V, dtype=np.float32)).astype(np.float64)

    def rmatvec(self, U):
        return (self._Zt() @ np.asarray(U, dtype=np.float32)).astype(np.float64)

    def block(self, lo, hi):
        return self._Zt()[lo:hi].T.astype(np.float64)


def _rescale(op, mu, inv):
    """Give a pca.Standardized operator the centering mu (2 p) and scale inv (1 / sd) per
    site, 0 outside the sites used (inv = 0 there)."""
    op.mu = np.ascontiguousarray(mu, dtype=np.float64)
    op.inv = np.ascontiguousarray(inv, dtype=np.float64)
    op.polymorphic = op.inv != 0
    op.m_poly = int(op.polymorphic.sum())
    op.trace = float('nan')
    if op.kernel:
        tab = np.empty((op.m, 4))
        for c, x in enumerate((2.0, np.nan, 1.0, 0.0)):
            tab[:, c] = 0.0 if c == 1 else (x - op.mu) * op.inv
        op.tab = np.ascontiguousarray(tab)


def _repack(geno_block, rows, n_threads):
    """A packed (packed, n) block restricted to `rows` (in order, repeats allowed) as its own
    SNP-major packed matrix, through the transposition kernel of falconer.pca (twice), so that
    Z'U runs over those rows only and not over every row of the input.  Dense input, or no C
    kernel: returned as it is (with rows still to be selected)."""
    from . import build, pca
    if not isinstance(geno_block, tuple) or rows is None:
        return geno_block, rows
    lib = pca._lib()
    if lib is None:
        return geno_block, rows
    packed = np.ascontiguousarray(geno_block[0], dtype=np.uint8)
    m, bps = packed.shape
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    n, bpt = len(rows), (m + 3) // 4
    pt = np.empty((n, bpt), dtype=np.uint8)
    lib.fsg_pca_transpose(build.ptr(packed), bps, m, build.ptr(rows), n, build.ptr(pt), bpt, n_threads)
    out = np.empty((m, (n + 3) // 4), dtype=np.uint8)
    lib.fsg_pca_transpose(build.ptr(pt), bpt, n, None, m, build.ptr(out), (n + 3) // 4, n_threads)
    return (out, n), None


def _slicer(geno):
    """(n, m, sub) of a genotype input: sub(lo, hi) the input restricted to sites lo..hi-1,
    in a form pca.Standardized takes."""
    if isinstance(geno, tuple):
        packed, n = np.asarray(geno[0]), int(geno[1])
        return n, packed.shape[0], (lambda lo, hi: (packed[lo:hi], n))
    if hasattr(geno, 'packed') and hasattr(geno, 'n'):
        packed, n = geno.packed, int(geno.n)
        return n, packed.shape[0], (lambda lo, hi: (packed[lo:hi], n))
    G = np.asarray(geno)
    if G.ndim != 2:
        raise ValueError('genotypes must be an (n, m) dosage matrix, a falconer.geno.Bed, or a '
                         '(packed, n) tuple')
    return G.shape[0], G.shape[1], (lambda lo, hi: G[:, lo:hi])


# --------------------------------------------------------------------------
# the operator set
# --------------------------------------------------------------------------
class RDROperators(object):
    """RDR's three relationship matrices as operators on the genotypes, per block of sites
    (`operators` builds it).  `falconer.rdr.fit` and `fit_streaming` fit it by randomized
    Haseman-Elston; the same object serves any number of phenotypes.

    Attributes: names (of R_oo, R_pp, R_op), K = 3, n (offspring rows), individuals (their
    rows of geno), freq (p_o) and freq_parents (p_par) per site (NaN where not computed),
    n_snps (M, the sites used), n_blocks, parents (how the parents were given: 'index',
    'pair', 'sum' or 'target'), timing, messages."""

    def __init__(self, ops, names, individuals, n_blocks, info, _cache=None):
        self.ops = ops                                  # [offspring blocks, parental blocks]
        self.names = list(names)
        self.K = 3
        self.n = ops[0][0].n
        self.individuals = individuals
        self.n_blocks = int(n_blocks)
        self.terms = [dict(terms=[(0, 0, 1.0)]), dict(terms=[(1, 1, 0.5)]),
                      dict(terms=[(0, 1, 0.5), (1, 0, 0.5)])]
        self.__dict__.update(info)
        self._symv = (None, None)
        self._cache = _cache

    def subset(self, idx):
        """The operators over the offspring idx (positions among the current rows); the
        frequencies stay those of the full set, as `GRMSet.subset` keeps the matrices'."""
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        idx = np.asarray(idx, dtype=np.int64)
        info = {k: v for k, v in self.__dict__.items()
                if k not in ('ops', 'names', 'K', 'n', 'individuals', 'n_blocks', 'terms', '_symv', '_cache')}
        return RDROperators([[v.subset(idx) for v in ol] for ol in self.ops], self.names,
                            np.asarray(self.individuals)[idx], self.n_blocks, info, _cache=self._cache)

    def symv(self, k, A):
        """R_k A (exact) for an (n,) or (n, l) array A; the products of all three matrices
        are formed together and kept for the last A."""
        from .he_stream import _expand, _project
        if self._symv[0] is not A:
            A2 = np.ascontiguousarray(np.asarray(A, dtype=np.float64).reshape(self.n, -1))
            S = np.zeros((self.K, self.n, A2.shape[1]))
            for b in range(self.n_blocks):
                U = _project(self.ops, self.terms, b, A2)
                S += _expand(self.ops, self.terms, b, U, self.n, A2.shape[1])
            self._symv = (A, S / self.n_snps)
        out = self._symv[1][k]
        return out[:, 0] if np.ndim(A) == 1 else out


def operators(geno, mother=None, father=None, *, parental_sum=None, rows=None, freq=None,
              names=('o', 'p', 'op'), n_blocks=100, log=None, n_threads=1):
    """RDR's matrices R_oo, R_pp, R_op as genotype operators (an RDROperators), for
    `fit_streaming` or `falconer.rdr.fit(..., method='he')`.  The arguments are those of
    `falconer.grm.rdr`, with the same meaning, frequencies and missing-value conventions:

    geno      offspring genotypes: dense (n, m) dosages, a falconer.geno.Bed, or (packed, n)
    mother, father
              (n,) integer row indices into geno (-1 unknown; the offspring are the rows
              with both parents known), or genotypes of n rows aligned with geno (row i the
              parent of row i; packed or dense, dense may be non-integer, NaN missing)
    parental_sum
              instead of mother and father: (n, m) dense parental sums on the 0-4 scale (NaN
              missing), or fam_impute's (values_mt, target_of) pair
    rows      offspring rows to use (default all; with parent indices, all with both known)
    freq      (m,) external frequencies for both p_o and p_par (default in-sample)
    names     names of the three matrices
    n_blocks  contiguous blocks of sites: the jackknife units and the unit of work
    n_threads threads of the genotype kernel (None: all); BLAS runs on one thread

    Building it decodes nothing: it computes the frequencies and an individual-major copy of
    the packed genotypes for the offspring and (true parents) the [mothers; fathers] rows."""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    nt = int(n_threads) if n_threads else available_cpus()
    lib = _grm._lib()
    n_all, m, sub = _slicer(geno)
    par = _grm._parent_sources(mother, father, parental_sum, n_all, m, lib)
    kind = par[0]
    if kind == 'index':
        mo, fa = par[1], par[2]
        cand = _grm._rows(rows, n_all)
        cand = np.arange(n_all) if cand is None else cand
        orows = cand[(mo[cand] >= 0) & (fa[cand] >= 0)]
        if len(orows) < len(cand):
            say('%d of %d individuals have both parents known: the offspring used'
                % (len(orows), len(cand)))
        prows = np.r_[mo[orows], fa[orows]]
    else:
        orows = _grm._rows(rows, n_all)
        orows = np.arange(n_all) if orows is None else orows
    n = len(orows)
    if n < 1:
        raise ValueError('no offspring')
    names = [str(x) for x in names]
    if len(names) != 3:
        raise ValueError('names must name the three matrices')
    n_blocks = int(n_blocks)
    if n_blocks < 1 or n_blocks > m:
        raise ValueError('n_blocks must be between 1 and the number of sites (%d)' % m)
    if freq is not None:
        freq = np.asarray(freq, dtype=np.float64).reshape(-1)
        if freq.shape != (m,):
            raise ValueError('freq must have one entry per SNP (%d)' % m)
    if kind == 'pair':
        msub = _slicer(mother)[2]
        fsub = _slicer(father)[2]
    oind = None if np.array_equal(orows, np.arange(n_all)) else orows
    edges = np.linspace(0, m, n_blocks + 1).round().astype(np.int64)
    ops_o, ops_p = [], []
    block_cache = _BlockCache() if kind in ('sum', 'target') else None
    p_o_all, p_p_all = np.full(m, np.nan), np.full(m, np.nan)
    use_all = np.zeros(m, dtype=bool)
    with np.errstate(divide='ignore', invalid='ignore'):
        for b in range(n_blocks):
            lo, hi = int(edges[b]), int(edges[b + 1])
            oo = Standardized(*_repack(sub(lo, hi), oind, nt), n_threads=nt)
            if kind == 'index':
                bases = [Standardized(*_repack(sub(lo, hi), prows, nt), n_threads=nt)]
                fold = 2
                p_p = bases[0].freq
            elif kind == 'pair':
                bases = [Standardized(*_repack(msub(lo, hi), oind, nt), n_threads=nt),
                         Standardized(*_repack(fsub(lo, hi), oind, nt), n_threads=nt)]
                fold = 1
                s = sum(2.0 * np.where(o.n_obs > 0, o.freq, 0.0) * o.n_obs for o in bases)
                p_p = s / (2.0 * (bases[0].n_obs + bases[1].n_obs))
            else:
                bases, fold = None, 1
                s, nobs = par[1].called(oind, np.arange(lo, hi), nt)
                p_p = s / (4.0 * nobs)
            p_o = oo.freq
            if freq is not None:
                p_o = p_p = freq[lo:hi]
            use = (np.isfinite(p_o) & np.isfinite(p_p) & (p_o > 0) & (p_o < 1)
                   & (p_p > 0) & (p_p < 1))
            inv_o = np.where(use, 1.0 / np.sqrt(2.0 * p_o * (1.0 - p_o)), 0.0)
            inv_p = np.where(use, 1.0 / np.sqrt(2.0 * p_p * (1.0 - p_p)), 0.0)
            c_o = np.where(use, 2.0 * p_o, 0.0)
            c_p = np.where(use, 2.0 * p_p, 0.0)
            _rescale(oo, c_o, inv_o)
            if bases is not None:
                for o in bases:
                    _rescale(o, c_p, inv_p)
            else:                                   # parental sums: centre 4 p_par
                lut = np.column_stack([2.0 * c_p, inv_p, np.zeros(hi - lo)])
                bases = [_Decoded(par[1], oind, np.arange(lo, hi), lut, nt, cache=block_cache)]
            ops_o.append(_View([oo], 1, None, use))
            ops_p.append(_View(bases, fold, None, use))
            p_o_all[lo:hi], p_p_all[lo:hi], use_all[lo:hi] = p_o, p_p, use
    M = int(use_all.sum())
    if M == 0:
        raise ValueError('no SNP is polymorphic in both the offspring and their parents')
    if M < m:
        say('%d SNP(s) monomorphic in the offspring or the parents left out' % (m - M))
    say('RDR operators: %d offspring, %d SNPs (%s), %d blocks of sites'
        % (n, M, {'index': 'parent rows of geno', 'pair': 'aligned parental genotypes',
                  'sum': 'aligned parental sums', 'target': 'parental sums by target'}[kind],
           n_blocks))
    info = dict(freq=p_o_all, freq_parents=p_p_all, n_snps=M, parents=kind, n_threads=nt,
                messages=msgs, timing=dict(total=time.time() - t_start))
    return RDROperators([ops_o, ops_p], names, orows, n_blocks, info, _cache=block_cache)


# --------------------------------------------------------------------------
# the fits
# --------------------------------------------------------------------------
def _blas_threads(G):
    """BLAS threads during the fit: one.  BLAS threads left spinning between the products of
    the parental sums take the cores from the genotype kernel's OpenMP threads (measured at
    n = 6000 on 4 cores: 3.9 s with one BLAS thread, 27.6 s with four)."""
    return 1


def _auto_se(G):
    """The default standard errors of the randomized fit: the randomized sandwich for
    parental sums (imputed parents), where the jackknife over sites is too small, and the
    jackknife over sites for parental genotypes (true parents), where it is calibrated and
    nearly free."""
    return 'sandwich' if G.parents in ('sum', 'target') else 'jackknife'


def _he_fit(G, y, X=None, *, grm_names=None, covariate_names=None, log=None, n_threads=None,
            diagonal=False, n_probes=50, seed=0, se='auto', max_memory_gb=2.0,
            add_intercept=True, se_probes=20):
    """Randomized HE on an RDROperators: the counterpart of `he.fit` that `rdr.fit` calls
    (same arguments and an HEStreamResult).  Rows with a missing phenotype or covariate are
    dropped."""
    from .he_stream import _fit_ops
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    if se not in ('auto', 'jackknife', 'sandwich', None, 'none'):
        raise ValueError("se must be 'auto', 'jackknife', 'sandwich' or None for the randomized "
                         "fit, got %r" % (se,))
    if se == 'auto':
        se = _auto_se(G)
    elif se == 'jackknife' and G.parents in ('sum', 'target'):
        say("se='jackknife' with parental sums: the jackknife over sites understates the "
            "standard errors with imputed parents (0.26 to 0.81 of the spread in simulations); "
            "se='sandwich' (the default) is calibrated")
    jackknife = se == 'jackknife'
    if jackknife and G.n_blocks < 2:
        raise ValueError('the jackknife needs at least 2 blocks of sites (operators(n_blocks=))')
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if y.shape[0] != G.n:
        raise ValueError('y must have one value per offspring row (%d), got %d' % (G.n, y.shape[0]))
    if X is None:
        X, cnames = np.zeros((G.n, 0)), []
    else:
        X = np.asarray(X, dtype=np.float64)
        X = X[:, None] if X.ndim == 1 else X
        if X.shape[0] != G.n:
            raise ValueError('X must have one row per offspring row (%d), got %s' % (G.n, X.shape))
        cnames = list(covariate_names) if covariate_names is not None else \
            ['x%d' % (j + 1) for j in range(X.shape[1])]
    if add_intercept:
        X = np.column_stack([np.ones(G.n), X])
        cnames = ['intercept'] + cnames
    if X.shape[1] == 0:
        raise ValueError('no fixed effects: add_intercept=False needs covariates in X')
    keep = np.flatnonzero(np.isfinite(y) & np.all(np.isfinite(X), axis=1))
    if len(keep) < G.n:
        say('%d of %d individuals have the phenotype and every covariate observed' % (len(keep), G.n))
        G = G.subset(keep)
    if len(keep) < 10:
        raise ValueError('there are <10 individuals in analysis.')
    comps = list(grm_names) if grm_names is not None else list(G.names)
    if len(comps) != 3:
        raise ValueError('grm_names must name the three matrices')
    blas = _blas_threads(G)
    try:
        return _fit_ops(G.ops, G.terms, comps, y[keep], X[keep], cnames, keep,
                        diagonal=diagonal, n_probes=n_probes, seed=seed, jackknife=jackknife,
                        n_blocks=G.n_blocks, max_memory_gb=max_memory_gb, say=say, msgs=msgs,
                        timing={}, t_start=t_start, blas=blas, store_dtype=np.float32,
                        diagnostics=dict(n_snps=int(G.n_snps), parents=G.parents),
                        sandwich=se == 'sandwich', se_probes=se_probes)
    finally:
        if getattr(G, '_cache', None) is not None:
            G._cache.clear()                        # release the last decoded block


def fit_streaming(geno, y, pcs=None, X=None, *, mother=None, father=None, parental_sum=None,
                  rows=None, freq=None, n_probes=50, seed=0, se='auto', n_blocks=100,
                  diagonal=False, max_memory_gb=2.0, log=None, n_threads=1, **rdr_kw):
    """RDR by randomized Haseman-Elston from genotypes, without an n x n matrix: the
    estimator of `rdr.fit(grm.rdr(geno, ...), y, pcs, X, method='he')` with the traces
    tr(P R_a P R_k) estimated from `n_probes` random probes.  Returns an RDRResult whose
    `fit` is an HEStreamResult (n_probes, seed); see the module docstring of
    falconer.rdr_stream.

    geno      offspring genotypes (dense (n, m), a Bed or (packed, n)), with mother/father
              or parental_sum, rows and freq as in `falconer.grm.rdr`; or an RDROperators
              from `operators` (then those arguments must be left out)
    y, pcs, X (n,) phenotype, (n, k) PCs whose variance goes to the non-direct total, (n, c)
              other covariates; one row per offspring row (RDROperators.individuals; with
              parent indices, the rows of geno with both parents known).  NaN = missing
    n_probes  random probes for the traces; Monte Carlo noise shrinks as 1/sqrt(n_probes)
    seed      seed of the probes (numpy default_rng); kept in result.fit.seed
    se        'auto' (default: 'sandwich' for parental sums, 'jackknife' for parental
              genotypes), 'sandwich' (randomized Gaussian sandwich + Monte Carlo variance),
              'jackknife' (delete-one-block over n_blocks blocks of sites) or None; see the
              module docstring
    n_blocks  contiguous blocks of sites (ignored when geno is an RDROperators)
    diagonal  False (default): distinct pairs only, as he.fit; True: also the squares
    max_memory_gb  keep the per-block products for the jackknife (single precision, 12 n
              (n_probes + c) bytes per block) when they fit in this, otherwise recompute
              them (one more pass over the genotypes)
    n_threads threads of the genotype kernel (None: all available)
    rdr_kw    passed on to `falconer.rdr.fit`: direct_pcs, min_segregation, grm_names,
              direct, nondirect, covariate_names (pc_effect must stay 'fixed'), and
              se_probes (se='sandwich': the fit's probes used for its traces, default 20)"""
    from . import rdr
    if isinstance(geno, RDROperators):
        if any(v is not None for v in (mother, father, parental_sum, rows, freq)):
            raise ValueError('geno is an RDROperators: give the parents, rows and freq to '
                             'operators(), not here')
        G = geno
    else:
        G = operators(geno, mother, father, parental_sum=parental_sum, rows=rows, freq=freq,
                      n_blocks=n_blocks, log=log, n_threads=n_threads)
    res = rdr.fit(G, y, pcs, X, method='he', n_probes=n_probes, seed=seed, se=se,
                  diagonal=diagonal, max_memory_gb=max_memory_gb, log=log, n_threads=n_threads,
                  **rdr_kw)
    if G is not geno:
        res.timing['operators'] = G.timing['total']
        res.messages[:0] = G.messages
    return res
