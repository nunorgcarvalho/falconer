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

from . import bedops, build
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
        self.kernel = (self.lib is not None) and bedops.available()
        self._dup = self.rows is not None and len(np.unique(self.rows)) < len(self.rows)
        self._block = int(block_snps) if block_snps else \
            int(min(8192, max(16, _BLOCK_BYTES // (8 * self.n))))
        self._stats()
        self.pt = None
        if self.kernel:
            self._build_tab()

    # ---- per-SNP statistics ----
    def _stats(self):
        m = self.m
        if self.packed is not None and self.kernel:
            cnt = bedops.counts(self.packed, self.n_all, rows=self.rows, n_threads=self.n_threads)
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
        # a SNP heterozygous in every individual has p = 0.5 but a zero centered column: it is
        # not counted as polymorphic (it inflated m_poly, the scaling of the GRM)
        with np.errstate(invalid='ignore'):
            q0 = ss - 4.0 * p * p * nobs
        poly = (nobs > 0) & (p > 0) & (p < 1) & (q0 > 1e-8 * np.maximum(nobs, 1))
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

    def _build_tab(self):
        """Per-SNP 4-entry standardized code LUT: (x - 2p) * inv, missing (code 1) -> 0.
        No individual-major transpose (`self.pt`) is allocated."""
        tab = np.empty((self.m, 4), dtype=np.float64)
        tab[:, 0] = (2.0 - self.mu) * self.inv
        tab[:, 1] = 0.0
        tab[:, 2] = (1.0 - self.mu) * self.inv
        tab[:, 3] = -self.mu * self.inv
        self.tab = np.ascontiguousarray(tab)

    # ---- decoded blocks ----
    def block(self, lo, hi, n_threads=None):
        """(n, hi-lo) standardized columns lo..hi-1 (rows: the individuals used)."""
        if self.kernel:
            nt = self.n_threads if n_threads is None else int(n_threads)
            return bedops.decode(self.packed, self.n_all, rows=self.rows, col0=lo, p=hi - lo,
                                 lut=self.tab[lo:hi], order='ind', n_threads=nt)
        g = self._raw(lo, hi)
        g -= self.mu[lo:hi]
        g *= self.inv[lo:hi]
        g[np.isnan(g)] = 0.0
        return g

    def _rows_block(self, lo, hi):
        """(hi-lo, m) standardized rows lo..hi-1 of the individuals used (kernel only)."""
        rows_blk = np.arange(lo, hi, dtype=np.int64) if self.rows is None else self.rows[lo:hi]
        return bedops.decode(self.packed, self.n_all, rows=rows_blk, col0=0, p=self.m,
                             lut=self.tab, order='ind', n_threads=1)

    # ---- products ----
    def rmatvec(self, U):
        """Z'U: (m,) or (m, l) for U (n,) or (n, l)."""
        U = np.asarray(U, dtype=np.float64)
        vec = U.ndim == 1
        U2 = U[:, None] if vec else U.reshape(self.n, -1)
        if not self.kernel:
            out = np.empty((self.m, U2.shape[1]))
            for lo in range(0, self.m, self._block):
                hi = min(self.m, lo + self._block)
                out[lo:hi] = self.block(lo, hi).T @ U2
            return out[:, 0] if vec else out
        out = bedops.zt_v(self.packed, self.n_all, U2, rows=self.rows, lut=self.tab,
                          n_threads=self.n_threads)
        return out[:, 0] if vec else out

    def matvec(self, V):
        """Z V: (n,) or (n, l) for V (m,) or (m, l)."""
        V = np.asarray(V, dtype=np.float64)
        vec = V.ndim == 1
        V2 = V[:, None] if vec else V.reshape(self.m, -1)
        if not self.kernel:
            out = np.zeros((self.n, V2.shape[1]))
            for lo in range(0, self.m, self._block):
                hi = min(self.m, lo + self._block)
                out += self.block(lo, hi) @ V2[lo:hi]
            return out[:, 0] if vec else out
        out = bedops.z_u(self.packed, self.n_all, V2, rows=self.rows, lut=self.tab,
                         n_threads=self.n_threads)
        return out[:, 0] if vec else out

    def z_zt_v(self, U, scale=1.0, return_zt_v=False):
        """Fused single-pass scale * Z (Z' U) directly from SNP-major genotypes (zero transpose)."""
        U = np.asarray(U, dtype=np.float64)
        vec = U.ndim == 1
        U2 = U[:, None] if vec else U.reshape(self.n, -1)
        if self.kernel:
            res = bedops.z_zt_v(self.packed, self.n_all, U2, rows=self.rows, lut=self.tab,
                                scale=scale, return_zt_v=return_zt_v, n_threads=self.n_threads)
            if return_zt_v:
                out, W = res
                return (out[:, 0], W[:, 0]) if vec else (out, W)
            return res[:, 0] if vec else res
        out = np.zeros((self.n, U2.shape[1]), dtype=np.float64)
        W_all = np.empty((self.m, U2.shape[1]), dtype=np.float64) if return_zt_v else None
        for lo in range(0, self.m, self._block):
            hi = min(self.m, lo + self._block)
            X = self.block(lo, hi)
            W = X.T @ U2
            if return_zt_v:
                W_all[lo:hi] = W
            out += (scale * X) @ W
        if return_zt_v:
            return (out[:, 0], W_all[:, 0]) if vec else (out, W_all)
        return out[:, 0] if vec else out

    def subset_view(self, sub_idx):
        """Lightweight zero-copy view over rows `sub_idx` (indices into 0..self.n-1),
        preserving this operator's full-cohort standardization (`mu`, `inv`, `tab`, `m_poly`)."""
        sub_idx = np.ascontiguousarray(sub_idx, dtype=np.int64).reshape(-1)
        sub = Standardized.__new__(Standardized)
        sub.n_threads = self.n_threads
        sub.packed = self.packed
        sub.dense = self.dense
        sub.m = self.m
        if self.packed is not None:
            sub.bps = self.bps
        sub.n_all = self.n_all
        sub.individuals = np.ascontiguousarray(self.individuals[sub_idx], dtype=np.int64)
        sub.rows = sub_idx if self.rows is None else np.ascontiguousarray(self.rows[sub_idx], dtype=np.int64)
        sub.n = len(sub_idx)
        sub.lib = self.lib
        sub.kernel = self.kernel
        sub._dup = False
        sub._block = int(min(8192, max(16, _BLOCK_BYTES // (8 * max(sub.n, 1)))))
        sub.freq = self.freq
        sub.n_obs = self.n_obs
        sub.n_miss = self.n_miss
        sub.polymorphic = self.polymorphic
        sub.m_poly = self.m_poly
        sub.inv = self.inv
        sub.mu = self.mu
        sub.trace = self.trace
        sub.pt = None
        if self.kernel:
            sub.tab = self.tab
        return sub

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
    directions W lacks (numerical rank below its width) are filled with random directions
    orthogonal to everything.  A column-pivoted QR finds the rank: with plain QR, a
    rank-deficient W gave columns that were neither orthogonal to Qb nor inside span(W)."""
    from scipy.linalg import qr as _qr
    nrm = np.linalg.norm(W, axis=0)
    for _ in range(2):
        if Qb is not None:
            W -= Qb @ (Qb.T @ W)
    Q, R, _piv = _qr(W, mode='economic', pivoting=True)
    d = np.abs(np.diag(R))
    r = int(np.sum(d > 1e-10 * max(float(nrm.max()) if nrm.size else 0.0, 1e-300)))
    if r < W.shape[1]:
        X = rng.standard_normal((W.shape[0], W.shape[1] - r))
        B = Q[:, :r] if Qb is None else np.hstack([Qb, Q[:, :r]])
        for _ in range(2):
            X -= B @ (B.T @ X)
        Q = np.hstack([Q[:, :r], np.linalg.qr(X)[0]])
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
        W = Z.z_zt_v(Qs[-1]) if side == 'n' else fwd(back(Qs[-1]))
        passes += 2
        it += 1
        KQs.append(W)
        Qb = np.hstack(Qs)
        s = Qb.shape[1]
        lb = Qs[-1].shape[1]                     # width of the newest block (the last may be narrower)
        Tn = np.zeros((s, s))
        Tn[:s - lb, :s - lb] = T
        C = Qb.T @ W
        Tn[:, s - lb:] = C
        Tn[s - lb:, :] = C.T
        Tn[s - lb:, s - lb:] = 0.5 * (C[s - lb:] + C[s - lb:].T)
        T = Tn
        th, Y = np.linalg.eigh(T)
        th, Y = th[::-1][:k], Y[:, ::-1][:, :k]
        KQb = np.hstack(KQs)
        U = Qb @ Y
        R = KQb @ Y - U * th
        res = np.linalg.norm(R, axis=0) / np.maximum(np.abs(th), 1e-300)
        say('randomized: block %d, %d vectors, largest relative residual %.2e' % (it, s, res.max()))
        if res.max() <= tol and len(th) >= k:
            conv = True
            break
        if it >= max_iter or s >= d:
            conv = s >= d                        # a basis of the whole space is exact
            break
        # the last block is shrunk to the directions left (it used to stop one block short)
        Qs.append(_orth(W.copy(), Qb, rng)[:, :min(l, d - s)])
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


def _subsampled(Z, k, sub_n, sub_method, block, tol, max_iter, rng, say):
    """Subsampled cohort SVD on `sub_n` random individuals + 1-pass projection of all `n`
    individuals via `Z.matvec` (`bedops.z_u`), followed by exact Rayleigh-Ritz SVD on the
    projected (n, r_sub) matrix so U and V are strictly orthonormal on the full cohort."""
    t0 = time.time()
    sub_idx = np.sort(rng.choice(Z.n, size=int(sub_n), replace=False)).astype(np.int64)
    Z_sub = Z.subset_view(sub_idx)
    # For randomized Krylov, `_randomized` already oversamples via `block` and checks
    # convergence only on the top `k` Ritz pairs (avoiding wasted steps on bulk noise).
    r_sub = min(k + 4, Z_sub.n, Z_sub.m_poly) if sub_method == 'exact' else k
    sub_side = 'n' if Z_sub.n <= Z_sub.m or not Z_sub.kernel else 'm'
    say('subsampled PCA: %d of %d individuals (%s, rank %d) + 1-pass full projection'
        % (Z_sub.n, Z.n, sub_method, r_sub))
    if sub_method == 'exact':
        _, _, V_sub, tm_sub, diag_sub = _exact(Z_sub, r_sub, sub_side, say)
        sub_passes = 2
    else:
        b_sub = min(Z_sub.n if sub_side == 'n' else Z_sub.m_poly, max(k + 10, block))
        with blas_threads(1):
            _, _, V_sub, tm_sub, diag_sub = _randomized(
                Z_sub, r_sub, sub_side, b_sub, tol, max_iter, rng, say)
        sub_passes = int(diag_sub.get('passes', 0))
    t1 = time.time()
    # 1-pass projection of ALL n individuals via bedops.z_u (zero transpose!)
    W = Z.matvec(V_sub)
    t2 = time.time()
    # Exact Rayleigh-Ritz SVD on W (n x r_sub) -> strictly orthonormal U, V and full-cohort eigenvalues
    G_w = W.T @ W
    G_w = 0.5 * (G_w + G_w.T)
    ev, R = np.linalg.eigh(G_w)
    th = np.maximum(ev[::-1][:k], 0.0)
    Rk = np.ascontiguousarray(R[:, ::-1][:, :k])
    s = np.sqrt(th)
    U = W @ Rk
    np.divide(U, s, out=U, where=s > 0)
    V = V_sub @ Rk
    t3 = time.time()
    tm = dict(subsample_svd=t1 - t0, project=t2 - t1, rayleigh_ritz=t3 - t2)
    for kk, vv in tm_sub.items():
        tm['sub_' + kk] = vv
    diag = dict(
        sub_n=int(Z_sub.n),
        sub_method=sub_method,
        sub_rank=int(r_sub),
        sub_passes=int(sub_passes),
        full_passes=1,
        passes=1,
        side=sub_side,
        converged=bool(diag_sub.get('converged', True)),
        tol=float(tol),
    )
    return U, th, V, tm, diag


def pca(geno, k=10, method='auto', *, individuals=None, block=None, tol=None, max_iter=50, seed=0,
        block_snps=None, fast=False, sub_n=None, log=None, n_threads=1):
    """The k leading principal components of the genotypes.  Returns a PCAResult (see the
    module docstring for the definitions and methods).

    geno        genotypes of n individuals at m SNPs: an (n, m) dosage matrix (any numeric
                dtype; missing NaN or negative), a falconer.geno.Bed, or a tuple (packed, n)
                with packed the (m, ceil(n/4)) uint8 SNP-major 2-bit matrix (a .bed body)
    k           components (1 <= k <= min(n, polymorphic SNPs))
    method      'auto', 'exact' or 'randomized'
    individuals rows of geno to use, in order (index array or boolean mask; None: all)
    block       randomized: columns per Krylov block (default the multiple of 8 at or above
                k + 2; with fast=True, defaults to k + 10)
    tol         randomized: largest relative residual ||K u - theta u|| / theta of the k Ritz
                pairs at which to stop (default 1e-4, or 1e-3 with fast=True); the eigenvalues
                are accurate to about tol^2 relative and the eigenvectors to about
                tol x theta / gap (the gap to the nearest other eigenvalue)
    max_iter    randomized: largest number of Krylov blocks
    seed        randomized / sub_n: seed of the RNG (numpy default_rng)
    block_snps  SNPs per decoded block (exact method, dense input; default about 64 MB)
    fast        fast UKB preset: defaults tol=1e-3, block=k+10, and selects 'randomized'
                under method='auto' for min(n, m) > 500
    sub_n       opt-in integer: run SVD on `sub_n` random individuals (with full-cohort SNP
                standardization) followed by 1-pass projection of all `n` individuals via
                `bedops` and exact Rayleigh-Ritz orthonormalization (ignored if sub_n >= n)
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
    fast = bool(fast)
    if tol is None:
        tol = 1e-3 if fast else 1e-4
    tol = float(tol)
    if sub_n is not None:
        if isinstance(sub_n, bool) or not isinstance(sub_n, (int, np.integer)):
            raise ValueError('sub_n must be a positive integer, got %r' % (sub_n,))
        sub_n = int(sub_n)
    with blas_threads(n_threads):
        t0 = time.time()
        Z = Standardized(geno, individuals=individuals, n_threads=n_threads, block_snps=block_snps)
        if Z.m_poly == 0:
            raise ValueError('no polymorphic SNP among the individuals used')
        k = int(k)
        d = min(Z.n, Z.m_poly)
        if not 1 <= k <= d:
            raise ValueError('k must be between 1 and min(n, polymorphic SNPs) = %d' % d)
        if sub_n is not None and sub_n < max(k, 2):
            raise ValueError('sub_n (%d) must be >= max(k, 2) = %d' % (sub_n, max(k, 2)))
        timing = dict(setup=time.time() - t0)
        use_sub = sub_n is not None and sub_n < Z.n
        if use_sub:
            sub_m = method
            if sub_m == 'auto':
                exact_lim = 500 if fast else EXACT_MAX
                sub_m = 'exact' if min(sub_n, Z.m) <= exact_lim else 'randomized'
            b = (k + 10) if (block is None and fast) else (_pad8(k + 2) if block is None else int(block))
            if b < 1:
                raise ValueError('block must be positive')
            say('PCA (subsampled, sub_n=%d): %d individuals, %d SNPs (%d polymorphic), %d components'
                % (sub_n, Z.n, Z.m, Z.m_poly, k))
            U, th, V, tm, diag = _subsampled(
                Z, k, sub_n, sub_m, b, tol, int(max_iter), np.random.default_rng(seed), say)
            out_method = 'subsampled'
        else:
            if method == 'auto':
                exact_lim = 500 if fast else EXACT_MAX
                method = 'exact' if min(Z.n, Z.m) <= exact_lim else 'randomized'
            side = 'n' if Z.n <= Z.m or not Z.kernel else 'm'
            say('PCA (%s): %d individuals, %d SNPs (%d polymorphic), %d components'
                % (method, Z.n, Z.m, Z.m_poly, k))
            if method == 'exact':
                U, th, V, tm, diag = _exact(Z, k, side, say)
            else:
                if side == 'm' and k > Z.m_poly:
                    raise ValueError('k exceeds the number of polymorphic SNPs')
                if block is None:
                    b = (k + 10) if fast else _pad8(k + 2)
                else:
                    b = int(block)
                if b < 1:
                    raise ValueError('block must be positive')
                # the dense steps are small next to the passes over the genotypes; BLAS threads
                # spinning between them would compete with the kernel's OpenMP threads
                with blas_threads(1):
                    U, th, V, tm, diag = _randomized(Z, k, side, b, tol, int(max_iter),
                                                     np.random.default_rng(seed), say)
            out_method = method
        timing.update(tm)
    _fix_signs(U, V)
    values = th / Z.m_poly
    diag.update(kernel=bool(Z.kernel), n_snps=int(Z.m), n_missing=int(np.sum(Z.n_miss)), fast=fast)
    res = PCAResult(method=out_method, n=int(Z.n), n_sites=int(Z.m_poly), trace=float(Z.trace),
                    values=np.ascontiguousarray(values), vectors=np.ascontiguousarray(U),
                    loadings=np.ascontiguousarray(V), freq=Z.freq, n_obs=Z.n_obs,
                    individuals=Z.individuals, messages=msgs, diagnostics=diag)
    say('eigenvalues: %s' % ' '.join('%.4g' % x for x in values))
    res.timing = dict(timing, total=time.time() - t_start)
    return res
