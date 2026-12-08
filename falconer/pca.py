"""Principal components of genotypes in memory: the leading eigenvectors of the genetic
relationship matrix, exactly or by a randomized block Krylov method, from packed genotypes.

    from falconer import pca
    r = pca.pca(G, k=10)                          # G: (n, m) dosages, Bed or (packed, n)
    r.vectors, r.values, r.loadings               # (n, k) eigenvectors, (k,) eigenvalues, (m, k)
    r.scores, r.explained, r.trace                # U sqrt(values), values / trace, trace(K)
    r.project(X)                                  # scores of new rows (dense dosages)
    r = pca.pca(G, k=10, method='exact')          # or 'randomized'; 'auto' picks by size
    r.frame(fam), r.table(), r.to_dict()
    Z = pca.Standardized(G)                       # the standardized matrix as an operator
    Z.matvec(V), Z.rmatvec(U)                     # Z V and Z'U from the packed genotypes

Model
-----
With x_ij the dosage of individual i at SNP j (copies of the counted allele) and p_j the
frequency of the counted allele among the individuals used, the standardized matrix is

    Z_ij = (x_ij - 2 p_j) / sqrt(2 p_j (1 - p_j))       (0 for a missing call, and for every
                                                         individual at a monomorphic SNP)

and the genetic relationship matrix is K = Z Z' / m with m the number of polymorphic SNPs.
The principal components are its leading eigenvectors: K = U diag(values) U', Z = U S V'
with values = S^2 / m.  `vectors` are U (unit norm), `loadings` the right singular vectors
V of Z (unit norm), `scores` U S / sqrt(m) = U sqrt(values), `trace` = trace(K) (the sum of
all n eigenvalues, so values / trace is the share explained).  Sign convention: the entry of
largest magnitude of each eigenvector is positive, and its loading vector carries the same
sign.  These are the standardization and the conventions of popstatgensim's native PCA
(`cohort/pca.py`), which this module reproduces (see pca/README.md), and the scaling of
PLINK 2 --pca (its eigenvalues are those of the same K).

Methods
-------
'exact'       the Gram matrix of the smaller side (Z Z' when n <= m, else Z'Z), accumulated
              from decoded blocks with BLAS (dsyrk), and its k leading eigenpairs (LAPACK
              dsyevr, only the k wanted); the other side from one more pass over the
              genotypes.  Time O(n m min(n, m) + min(n, m)^2 k), memory min(n, m)^2 doubles.
'randomized'  randomized block Krylov (block Lanczos with full reorthogonalization): a
              Gaussian start block of `block` columns, Q_0 = orth(Z Omega), then
              Q_{i+1} = orth(K Q_i minus its projection on Q_0 .. Q_i), with the Rayleigh-Ritz
              approximation of K on span(Q_0 .. Q_i) after every block (from the stored
              products K Q_j, no extra pass); stops when every one of the k Ritz pairs has
              relative residual ||K u - theta u|| / theta <= tol, then one pass for the
              loadings.  2 i + 2 passes over the genotypes for i blocks, memory O((n + m)
              block) plus the basis, 2 x i x block vectors of the smaller side.  This is the
              algorithm family of FastPCA (Galinsky et al. 2016) and PLINK 2 --pca approx
              (randomized block Krylov, Rokhlin, Szlam and Tygert 2009; Musco and Musco 2015),
              with the residual stop instead of a fixed number of iterations.
'auto'        'exact' when min(n, m) <= EXACT_MAX, else 'randomized'.

Computation: the products Z V and Z'U come from the 2-bit codes without decoding a matrix.
Z'U = diag(1/sd) (D'U - 2p (1'U - M'U)) with D the dosages (missing calls 0) and M the
missing-call indicators; Z V likewise from the dosages of each individual.  D'U is a sum over
pairs of genotypes (nibbles) of one of 16 partial sums of rows of U, tabulated once per pass
for every nibble position; each row of genotypes then costs one table look-up and one vector
addition per two genotypes, with the tables and the accumulators in the level-1 cache
(falconer/_pca.c; the "Mailman" idea of ProPCA).  Z'U runs over the SNP-major .bed rows,
Z V over an individual-major copy of the genotypes made once per call (the same size as the
input); M'U only over the rows that have missing calls.  Dense input (and packed input
without a C compiler) is standardized in blocks of SNPs and multiplied with BLAS.

Conventions
-----------
* Counted allele: genotypes from a .bed (`falconer.geno.Bed`, or a (packed, n) tuple in
  PLINK's SNP-major 2-bit layout) count A1, the first allele of the .bim, as everywhere in
  the suite; a dense (n, m) matrix counts whatever it holds (it may hold dosages that are
  not whole numbers).  The components do not depend on the counted allele; the loadings
  change sign with it.
* Missing calls (code 01; NaN or a negative value in a dense matrix) are replaced by the
  mean of the called dosages at the SNP (so their Z is 0); p_j, `freq` and `n_obs` count
  the called genotypes of the individuals used.
* `individuals` selects (and orders) the rows used; the vectors and scores have one row per
  individual used, in that order.

Threads: n_threads limits the kernel's OpenMP team (per call) and BLAS (scoped to the call
with falconer.threads.blas_threads).  The two never run side by side: the randomized
method keeps BLAS to one thread for its small dense steps, and the exact method's Gram
matrix decodes its blocks with one thread and leaves the threads to BLAS (OpenBLAS and
OpenMP threads that spin-wait next to each other slowed the randomized method 7-fold on a
4-core allocation).
"""
import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import build
from .results import Result
from .threads import available_cpus, blas_threads

__all__ = ['METHODS', 'EXACT_MAX', 'PCAResult', 'Standardized', 'pca']

METHODS = ('auto', 'exact', 'randomized')
#: Largest min(n, m) for which method='auto' uses the exact eigendecomposition.
EXACT_MAX = 3000

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_pca.c')
_BLOCK_BYTES = 1 << 26          # decoded doubles per block: 64 MB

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
        lib.fsg_pca_counts.argtypes = [p, i64, i64, i64, p, i64, p, ci]
        lib.fsg_pca_transpose.argtypes = [p, i64, i64, p, i64, p, i64, ci]
        lib.fsg_pca_gtu.argtypes = [p, i64, i64, p, p, i64, p, p, p, ci]
        lib.fsg_pca_decode.argtypes = [p, i64, i64, i64, i64, i64, p, p, ci]
        for f in (lib.fsg_pca_counts, lib.fsg_pca_transpose, lib.fsg_pca_gtu, lib.fsg_pca_decode):
            f.restype = None
        lib._fsg_ready = True
    return lib


def _pad8(x):
    return -(-int(x) // 8) * 8


# --------------------------------------------------------------------------
# the standardized matrix
# --------------------------------------------------------------------------
class Standardized(object):
    """The standardized genotype matrix Z (n individuals x m SNPs; see the module docstring)
    as an operator: `matvec(V)` = Z V, `rmatvec(U)` = Z'U, `gram(side)` = Z Z' or Z'Z,
    `block(lo, hi)` the decoded columns lo..hi-1.

    geno         an (n, m) dosage matrix (missing NaN or negative), a falconer.geno.Bed, or
                 a tuple (packed, n), packed the (m, ceil(n/4)) uint8 SNP-major .bed body
    individuals  rows to use, in order (None: all)

    Attributes: n, m, freq (m,), n_obs (m,), polymorphic (m,) bool, m_poly, trace (of
    Z Z' / m_poly), individuals (rows used), kernel (whether the C kernel is used)."""

    def __init__(self, geno, individuals=None, n_threads=1, block_snps=None):
        self.n_threads = int(n_threads) if n_threads else available_cpus()
        self.packed = self.dense = None
        if isinstance(geno, tuple):
            if len(geno) != 2:
                raise ValueError('geno: a tuple must be (packed, n)')
            self.packed, n_all = np.ascontiguousarray(geno[0], dtype=np.uint8), int(geno[1])
        elif hasattr(geno, 'packed') and hasattr(geno, 'n'):          # falconer.geno.Bed
            self.packed, n_all = np.ascontiguousarray(geno.packed, dtype=np.uint8), int(geno.n)
        else:
            self.dense = np.asarray(geno)
            if self.dense.ndim != 2:
                raise ValueError('geno must be an (n, m) dosage matrix, a falconer.geno.Bed, or a '
                                 '(packed, n) tuple')
            if self.dense.dtype.kind not in 'biuf':
                raise ValueError('geno: dosages must be numbers')
            n_all, self.m = self.dense.shape
        if self.packed is not None:
            if self.packed.ndim != 2 or self.packed.shape[1] != (n_all + 3) // 4:
                raise ValueError('packed genotypes must be (m, ceil(n/4)) = (m, %d), got %s'
                                 % ((n_all + 3) // 4, self.packed.shape))
            self.m = self.packed.shape[0]
            self.bps = self.packed.shape[1]
        self.n_all = n_all
        if individuals is None:
            self.rows = None
            self.individuals = np.arange(n_all, dtype=np.int64)
        else:
            r = np.asarray(individuals)
            if r.dtype == bool:
                if r.shape != (n_all,):
                    raise ValueError('individuals: a mask must have one entry per row of geno (%d)' % n_all)
                r = np.flatnonzero(r)
            r = np.ascontiguousarray(r, dtype=np.int64).reshape(-1)
            if len(r) and (r.min() < 0 or r.max() >= n_all):
                raise ValueError('individuals: row indices out of bounds')
            self.rows = None if np.array_equal(r, np.arange(n_all)) else r
            self.individuals = r
        self.n = len(self.individuals)
        if self.n == 0:
            raise ValueError('no individuals to analyse')
        self.lib = _lib() if self.packed is not None else None
        self.kernel = self.lib is not None
        self._dup = self.rows is not None and len(np.unique(self.rows)) < len(self.rows)
        self._block = int(block_snps) if block_snps else \
            int(min(8192, max(16, _BLOCK_BYTES // (8 * self.n))))
        self._stats()
        self.pt = None
        if self.kernel:
            self._transpose()

    # ---- per-SNP statistics ----
    def _stats(self):
        m = self.m
        if self.packed is not None and self.kernel:
            cnt = np.empty((m, 4), dtype=np.int64)
            idx = self.rows
            self.lib.fsg_pca_counts(build.ptr(self.packed), self.bps, m, self.n_all, build.ptr(idx),
                                    0 if idx is None else len(idx), build.ptr(cnt), self.n_threads)
            nobs = cnt[:, 0] + cnt[:, 2] + cnt[:, 3]
            s = (2 * cnt[:, 0] + cnt[:, 2]).astype(np.float64)
            ss = (4 * cnt[:, 0] + cnt[:, 2]).astype(np.float64)
            self.n_miss = np.ascontiguousarray(cnt[:, 1])
        else:
            nobs = np.zeros(m, dtype=np.int64)
            s, ss = np.zeros(m), np.zeros(m)
            for lo in range(0, m, self._block):
                hi = min(m, lo + self._block)
                g = self._raw(lo, hi)
                ok = g >= 0
                g = np.where(ok, g, 0.0)
                nobs[lo:hi] = ok.sum(axis=0)
                s[lo:hi] = g.sum(axis=0)
                ss[lo:hi] = np.einsum('ij,ij->j', g, g)
            self.n_miss = self.n - nobs
        with np.errstate(divide='ignore', invalid='ignore'):
            p = s / (2.0 * nobs)
        self.freq, self.n_obs = p, nobs
        poly = (nobs > 0) & (p > 0) & (p < 1)
        self.polymorphic = poly
        self.m_poly = int(poly.sum())
        sd = np.sqrt(2.0 * p * (1.0 - p), where=poly, out=np.zeros(m))
        self.inv = np.divide(1.0, sd, out=np.zeros(m), where=poly)
        self.mu = np.where(poly, 2.0 * p, 0.0)
        # trace(Z Z') = sum_j inv_j^2 sum_called (x - 2p)^2 = inv^2 (sum x^2 - 4 p^2 n_obs)
        q = np.where(poly, ss - self.mu ** 2 * nobs, 0.0)
        self.trace = float(np.sum(q * self.inv ** 2)) / self.m_poly if self.m_poly else float('nan')

    def _raw(self, lo, hi):
        """(n, hi-lo) float dosages of SNPs lo..hi-1 of the rows used, NaN for missing."""
        if self.packed is not None:
            g = _LUT[self.packed[lo:hi]].reshape(hi - lo, -1)[:, :self.n_all].T
        else:
            g = self.dense[:, lo:hi].astype(np.float64)
            g[~(g >= 0)] = np.nan
        return g if self.rows is None else g[self.rows]

    def _transpose(self):
        self.bpt = (self.m + 3) // 4
        self.pt = np.empty((self.n, self.bpt), dtype=np.uint8)
        self.lib.fsg_pca_transpose(build.ptr(self.packed), self.bps, self.m, build.ptr(self.rows), self.n,
                                   build.ptr(self.pt), self.bpt, self.n_threads)
        cnt = np.empty((self.n, 4), dtype=np.int64)
        self.lib.fsg_pca_counts(build.ptr(self.pt), self.bpt, self.n, self.m, None, 0, build.ptr(cnt),
                                self.n_threads)
        self.n_miss_ind = np.ascontiguousarray(cnt[:, 1])
        # value of each code at each SNP, for decoding: (x - 2p) inv, missing 0
        tab = np.empty((self.m, 4))
        for c, x in enumerate((2.0, np.nan, 1.0, 0.0)):
            tab[:, c] = 0.0 if c == 1 else (x - self.mu) * self.inv
        self.tab = np.ascontiguousarray(tab)

    # ---- decoded blocks ----
    def block(self, lo, hi, n_threads=None):
        """(n, hi-lo) standardized columns lo..hi-1 (rows: the individuals used)."""
        if self.kernel:
            X = np.empty((self.n, hi - lo))
            self.lib.fsg_pca_decode(build.ptr(self.pt), self.bpt, 0, self.n, lo, hi - lo, build.ptr(self.tab),
                                    build.ptr(X), self.n_threads if n_threads is None else n_threads)
            return X
        g = self._raw(lo, hi)
        g -= self.mu[lo:hi]
        g *= self.inv[lo:hi]
        g[np.isnan(g)] = 0.0
        return g

    def _rows_block(self, lo, hi):
        """(hi-lo, m) standardized rows lo..hi-1 of the individuals used (kernel only)."""
        X = np.empty((hi - lo, self.m))
        self.lib.fsg_pca_decode(build.ptr(self.pt), self.bpt, lo, hi - lo, 0, self.m, build.ptr(self.tab),
                                build.ptr(X), 1)
        return X

    # ---- products ----
    def _gtu(self, packed, bps, nrows, U, Um, nmiss):
        l = U.shape[1]
        G = np.empty((nrows, l))
        M = np.empty((nrows, l)) if Um is not None else None
        self.lib.fsg_pca_gtu(build.ptr(packed), bps, nrows, build.ptr(U), build.ptr(Um), l,
                             build.ptr(nmiss), build.ptr(G), build.ptr(M), self.n_threads)
        return G, M

    def rmatvec(self, U):
        """Z'U: (m,) or (m, l) for U (n,) or (n, l)."""
        U = np.asarray(U, dtype=np.float64)
        vec = U.ndim == 1
        U = U.reshape(self.n, -1)
        l = U.shape[1]
        if not self.kernel:
            out = np.empty((self.m, l))
            for lo in range(0, self.m, self._block):
                hi = min(self.m, lo + self._block)
                out[lo:hi] = self.block(lo, hi).T @ U
            return out[:, 0] if vec else out
        lp = _pad8(l)
        Uf = np.zeros((4 * self.bps, lp))
        if self.rows is None:
            Uf[:self.n, :l] = U
        elif self._dup:
            np.add.at(Uf, (self.rows, slice(0, l)), U)
        else:
            Uf[self.rows, :l] = U
        G, M = self._gtu(self.packed, self.bps, self.m, Uf, Uf, self.n_miss)
        T = Uf.sum(axis=0)
        out = self.inv[:, None] * (G - self.mu[:, None] * (T[None, :] - M))
        out = np.ascontiguousarray(out[:, :l])
        return out[:, 0] if vec else out

    def matvec(self, V):
        """Z V: (n,) or (n, l) for V (m,) or (m, l)."""
        V = np.asarray(V, dtype=np.float64)
        vec = V.ndim == 1
        V = V.reshape(self.m, -1)
        l = V.shape[1]
        if not self.kernel:
            out = np.zeros((self.n, l))
            for lo in range(0, self.m, self._block):
                hi = min(self.m, lo + self._block)
                out += self.block(lo, hi) @ V[lo:hi]
            return out[:, 0] if vec else out
        lp = _pad8(l)
        W = np.zeros((4 * self.bpt, lp))
        W[:self.m, :l] = self.inv[:, None] * V
        Wm = np.zeros_like(W)
        Wm[:self.m] = self.mu[:, None] * W[:self.m]
        G, M = self._gtu(self.pt, self.bpt, self.n, W, Wm, self.n_miss_ind)
        out = G - Wm.sum(axis=0)[None, :] + M
        out = np.ascontiguousarray(out[:, :l])
        return out[:, 0] if vec else out

    def gram(self, side='n'):
        """Z Z' (side 'n', n x n) or Z'Z (side 'm', m x m), lower triangle filled (the upper
        is not referenced), Fortran order, accumulated with BLAS dsyrk.  The blocks are decoded
        by one thread: the time is in dsyrk, and OpenMP threads left spinning next to BLAS
        threads would slow both."""
        from scipy.linalg.blas import dsyrk
        d = self.n if side == 'n' else self.m
        K = np.zeros((d, d), order='F')
        if side == 'n':
            for lo in range(0, self.m, self._block):
                hi = min(self.m, lo + self._block)
                X = self.block(lo, hi, 1)                   # (n, w) C order: X.T is (w, n) Fortran
                K = dsyrk(1.0, X.T, beta=1.0, c=K, trans=1, lower=1, overwrite_c=1)
        else:
            if not self.kernel:
                raise ValueError("gram(side='m') needs packed genotypes and the C kernel")
            w = int(min(8192, max(16, _BLOCK_BYTES // (8 * self.m))))
            for lo in range(0, self.n, w):
                hi = min(self.n, lo + w)
                X = self._rows_block(lo, hi)                # (b, m) C order: X.T is (m, b) Fortran
                K = dsyrk(1.0, X.T, beta=1.0, c=K, trans=0, lower=1, overwrite_c=1)
        return K


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------
@dataclass
class PCAResult(Result):
    """The result of `pca` (see the module docstring for the definitions).

    vectors      (n, k) eigenvectors of K = Z Z' / m (unit norm), one row per individual used
    values       (k,) eigenvalues of K, decreasing
    loadings     (m, k) right singular vectors of Z (unit norm), one row per SNP of the input
    trace        trace(K), the sum of all n eigenvalues
    n_sites      m, the polymorphic SNPs used for the scaling
    n            individuals used
    method       'exact' or 'randomized'
    freq, n_obs  (m,) frequency of the counted allele and called genotypes among the
                 individuals used
    individuals  (n,) rows of the input used, in the order of the rows of `vectors`

    table(): per component (label 'PC1', 'PC2', ...) 'eigenvalue' and 'explained'
    (eigenvalue / trace); se NaN.  diagnostics: the method's details (for 'randomized' the
    block size, blocks, passes over the genotypes, largest relative residual, converged)."""
    method: str
    n: int
    n_sites: int
    trace: float
    values: np.ndarray
    vectors: np.ndarray
    loadings: np.ndarray
    freq: np.ndarray
    n_obs: np.ndarray
    individuals: np.ndarray = field(default=None, repr=False)

    _dict_exclude = ('vectors', 'loadings', 'freq', 'n_obs', 'individuals')

    @property
    def k(self):
        return int(self.values.shape[0])

    @property
    def scores(self):
        """(n, k) principal component scores U sqrt(values) = Z V / sqrt(m)."""
        return self.vectors * np.sqrt(np.maximum(self.values, 0.0))

    @property
    def explained(self):
        """(k,) share of trace(K) explained by each component."""
        return self.values / self.trace

    def project(self, X, block=4096, negative_missing=True):
        """(q, k) scores of new rows on these components: Z_new V / sqrt(n_sites), with Z_new
        standardized by the fit's own frequencies, as `scores` are for the rows used (projecting
        them reproduces `scores`).  X is a dense (q, m) array of dosages over the SNPs of the
        input, in copies of the counted allele, and may hold non-integer values (e.g. a
        mid-parent dosage, an imputed parental sum / 2).  NaN counts as missing and is replaced
        by the fit's mean (Z = 0), as is every SNP monomorphic in the fit; so does a negative
        value (a missing-genotype code) unless `negative_missing` is False, which projects
        negative values as they are (expected dosages from an imputation, whose rounding can
        leave values just below 0).  Plain projection, without a correction for its
        shrinkage."""
        X = np.asarray(X)
        X = X[None, :] if X.ndim == 1 else X
        m = self.loadings.shape[0]
        if X.shape[1] != m:
            raise ValueError('X must have one column per SNP of the input (%d), got %d'
                             % (m, X.shape[1]))
        p = np.asarray(self.freq, dtype=np.float64)
        poly = (np.asarray(self.n_obs) > 0) & (p > 0) & (p < 1)
        mu = np.where(poly, 2.0 * p, 0.0)
        inv = np.where(poly, 1.0 / np.sqrt(2.0 * np.where(poly, p * (1.0 - p), 1.0)), 0.0)
        L = np.asarray(self.loadings, dtype=np.float64) / np.sqrt(self.n_sites)
        out = np.zeros((X.shape[0], self.k))
        for lo in range(0, m, int(block)):
            hi = min(m, lo + int(block))
            D = np.asarray(X[:, lo:hi], dtype=np.float64)
            ok = np.isfinite(D) if not negative_missing else np.isfinite(D) & (D >= 0)
            D = np.where(ok, D, mu[lo:hi])
            out += ((D - mu[lo:hi]) * inv[lo:hi]) @ L[lo:hi]
        return out

    def _params(self):
        for j in range(self.k):
            yield 'eigenvalue', 'PC%d' % (j + 1), (), float(self.values[j]), None
            yield 'explained', 'PC%d' % (j + 1), (), float(self.explained[j]), None

    def frame(self, fam=None, scores=False):
        """pandas DataFrame of the components, one row per individual used: FID IID (from
        fam, a DataFrame as falconer.geno.read_fam returns with one row per row of the input
        genotypes) then PC1 .. PCk, the eigenvectors (scores=True: the scores)."""
        import pandas as pd
        cols = {}
        if fam is not None:
            for c in ('FID', 'IID'):
                cols[c] = np.asarray(fam[c])[self.individuals]
        X = self.scores if scores else self.vectors
        for j in range(self.k):
            cols['PC%d' % (j + 1)] = X[:, j]
        return pd.DataFrame(cols)


# --------------------------------------------------------------------------
# methods
# --------------------------------------------------------------------------
def _fix_signs(U, V):
    """Flip column pairs so each column of U has its largest-magnitude entry positive."""
    if U.size == 0:
        return
    idx = np.argmax(np.abs(U), axis=0)
    s = np.sign(U[idx, np.arange(U.shape[1])])
    s[s == 0] = 1.0
    U *= s
    V *= s


def _exact(Z, k, side, say):
    from scipy.linalg import eigh
    t0 = time.time()
    K = Z.gram(side)
    t1 = time.time()
    d = K.shape[0]
    ev, E = eigh(K, lower=True, subset_by_index=[d - k, d - 1], driver='evr', overwrite_a=True,
                 check_finite=False)
    del K
    t2 = time.time()
    ev, E = ev[::-1], np.ascontiguousarray(E[:, ::-1])
    s = np.sqrt(np.maximum(ev, 0.0))
    O = Z.rmatvec(E) if side == 'n' else Z.matvec(E)
    np.divide(O, s, out=O, where=s > 0)
    U, V = (E, O) if side == 'n' else (O, E)
    say('exact: Gram matrix of the %s side (%d x %d) %.1f s, eigenvectors %.1f s'
        % ('individual' if side == 'n' else 'SNP', d, d, t1 - t0, t2 - t1))
    return U, ev, V, dict(gram=t1 - t0, eigen=t2 - t1, other_side=time.time() - t2), dict(side=side)


def _orth(W, Qb, rng):
    """Orthonormal basis of W after removing its projection on the columns of Qb (twice);
    columns that vanish are replaced by random directions orthogonal to everything."""
    nrm = np.linalg.norm(W, axis=0)
    for _ in range(2):
        if Qb is not None:
            W -= Qb @ (Qb.T @ W)
    Q, R = np.linalg.qr(W)
    bad = np.abs(np.diag(R)) <= 1e-10 * np.maximum(nrm, 1e-300)
    if bad.any():
        X = rng.standard_normal((W.shape[0], int(bad.sum())))
        B = Q[:, ~bad] if Qb is None else np.hstack([Qb, Q[:, ~bad]])
        for _ in range(2):
            X -= B @ (B.T @ X)
        Q[:, bad] = np.linalg.qr(X)[0]
    return Q


def _randomized(Z, k, side, block, tol, max_iter, rng, say):
    d = Z.n if side == 'n' else Z.m_poly
    fwd, back = (Z.matvec, Z.rmatvec) if side == 'n' else (Z.rmatvec, Z.matvec)
    l = min(block, d)
    t0 = time.time()
    Om = rng.standard_normal((Z.m if side == 'n' else Z.n, l))
    Q = _orth(fwd(Om), None, rng)
    del Om
    Qs, KQs = [Q], []
    T = np.zeros((0, 0))
    passes, it, conv = 1, 0, False
    res = np.full(k, np.inf)
    while True:
        W = fwd(back(Qs[-1]))
        passes += 2
        it += 1
        KQs.append(W)
        Qb = np.hstack(Qs)
        s = Qb.shape[1]
        Tn = np.zeros((s, s))
        Tn[:s - l, :s - l] = T
        C = Qb.T @ W
        Tn[:, s - l:] = C
        Tn[s - l:, :] = C.T
        Tn[s - l:, s - l:] = 0.5 * (C[s - l:] + C[s - l:].T)
        T = Tn
        th, Y = np.linalg.eigh(T)
        th, Y = th[::-1][:k], Y[:, ::-1][:, :k]
        KQb = np.hstack(KQs)
        U = Qb @ Y
        R = KQb @ Y - U * th
        res = np.linalg.norm(R, axis=0) / np.maximum(np.abs(th), 1e-300)
        say('randomized: block %d, %d vectors, largest relative residual %.2e' % (it, s, res.max()))
        if res.max() <= tol:
            conv = True
            break
        if it >= max_iter or s + l > d:
            conv = s >= d
            break
        Qs.append(_orth(W.copy(), Qb, rng))
    t1 = time.time()
    s_ = np.sqrt(np.maximum(th, 0.0))
    O = back(U)
    passes += 1
    np.divide(O, s_, out=O, where=s_ > 0)
    Uo, Vo = (U, O) if side == 'n' else (O, U)
    if not conv:
        say('randomized: not converged to tol = %.1e after %d blocks (largest relative residual %.2e); '
            'raise max_iter or use method="exact"' % (tol, it, res.max()))
    return Uo, th, Vo, dict(krylov=t1 - t0, other_side=time.time() - t1), \
        dict(side=side, block=int(l), blocks=int(it), passes=int(passes), basis=int(Qb.shape[1]),
             residual=float(res.max()), residuals=[float(x) for x in res], converged=bool(conv), tol=float(tol))


def pca(geno, k=10, method='auto', *, individuals=None, block=None, tol=1e-4, max_iter=50, seed=0,
        block_snps=None, log=None, n_threads=1):
    """The k leading principal components of the genotypes.  Returns a PCAResult (see the
    module docstring for the definitions and methods).

    geno        genotypes of n individuals at m SNPs: an (n, m) dosage matrix (any numeric
                dtype; missing NaN or negative), a falconer.geno.Bed, or a tuple (packed, n)
                with packed the (m, ceil(n/4)) uint8 SNP-major 2-bit matrix (a .bed body)
    k           components (1 <= k <= min(n, polymorphic SNPs))
    method      'auto', 'exact' or 'randomized'
    individuals rows of geno to use, in order (index array or boolean mask; None: all)
    block       randomized: columns per Krylov block (default the multiple of 8 at or above
                k + 2; the kernel's cost per pass grows in steps of 8 columns)
    tol         randomized: largest relative residual ||K u - theta u|| / theta of the k Ritz
                pairs at which to stop; the eigenvalues are then accurate to about tol^2
                relative and the eigenvectors to about tol x theta / gap (the gap to the
                nearest other eigenvalue)
    max_iter    randomized: largest number of Krylov blocks
    seed        randomized: seed of the Gaussian start block (numpy default_rng)
    block_snps  SNPs per decoded block (exact method, dense input; default about 64 MB)
    log         callable for the progress lines (all lines also go to result.messages)
    n_threads   threads of the kernel and BLAS (None: all available to the process for the
                kernel, BLAS left unchanged)"""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    if method not in METHODS:
        raise ValueError('method must be one of %s, got %r' % (METHODS, method))
    with blas_threads(n_threads):
        t0 = time.time()
        Z = Standardized(geno, individuals=individuals, n_threads=n_threads, block_snps=block_snps)
        if Z.m_poly == 0:
            raise ValueError('no polymorphic SNP among the individuals used')
        k = int(k)
        d = min(Z.n, Z.m_poly)
        if not 1 <= k <= d:
            raise ValueError('k must be between 1 and min(n, polymorphic SNPs) = %d' % d)
        if method == 'auto':
            method = 'exact' if min(Z.n, Z.m) <= EXACT_MAX else 'randomized'
        side = 'n' if Z.n <= Z.m or not Z.kernel else 'm'
        timing = dict(setup=time.time() - t0)
        say('PCA (%s): %d individuals, %d SNPs (%d polymorphic), %d components'
            % (method, Z.n, Z.m, Z.m_poly, k))
        if method == 'exact':
            U, th, V, tm, diag = _exact(Z, k, side, say)
        else:
            if side == 'm' and k > Z.m_poly:
                raise ValueError('k exceeds the number of polymorphic SNPs')
            b = _pad8(k + 2) if block is None else int(block)
            if b < 1:
                raise ValueError('block must be positive')
            # the dense steps are small next to the passes over the genotypes; BLAS threads
            # spinning between them would compete with the kernel's OpenMP threads
            with blas_threads(1):
                U, th, V, tm, diag = _randomized(Z, k, side, b, float(tol), int(max_iter),
                                                 np.random.default_rng(seed), say)
        timing.update(tm)
    _fix_signs(U, V)
    values = th / Z.m_poly
    diag.update(kernel=bool(Z.kernel), n_snps=int(Z.m), n_missing=int(np.sum(Z.n_miss)))
    res = PCAResult(method=method, n=int(Z.n), n_sites=int(Z.m_poly), trace=float(Z.trace),
                    values=np.ascontiguousarray(values), vectors=np.ascontiguousarray(U),
                    loadings=np.ascontiguousarray(V), freq=Z.freq, n_obs=Z.n_obs,
                    individuals=Z.individuals, messages=msgs, diagnostics=diag)
    say('eigenvalues: %s' % ' '.join('%.4g' % x for x in values))
    res.timing = dict(timing, total=time.time() - t_start)
    return res
