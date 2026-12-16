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
the parental sum t and x'M t).  For packed genotypes, `falconer.bedops` computes x'V via
individual-tiled (`IB = 4096`) LUT-decoded BLAS-3 block-GEMM in float64 directly from the
SNP-major 2-bit bytes.  When phenotypes have different missingness masks (`sample=None` /
`'per_trait'`), each trait is residualized on its own observed sample and zeroed elsewhere,
so one pass over the genotypes computes all traits' x'M Y together and exact sparse
missing-row corrections recover each trait's exact x'M x and Q'x without re-scanning all
individuals.  Student-t two-sided p-values are evaluated in parallel in `_gwas.c`.

Conventions
-----------
* Counted allele: genotypes from a .bed (`falconer.geno.Bed`, or a (packed, n) tuple in
  PLINK's SNP-major 2-bit layout) count A1, the first allele of the .bim (code 00 = two
  copies), as everywhere in the suite.  A dense (n, m) matrix counts whatever it holds;
  it may hold dosages that are not whole numbers (imputed dosages).
* Missing genotype calls (code 01; NaN or a negative value in a dense matrix) are replaced
  by the mean of the observed calls of the individuals used for that trait at that SNP.
  `n_obs` counts the observed calls; `freq` is the frequency of the counted allele among
  them (and `n_obs_trait`, `freq_trait` hold per-trait values when traits have distinct
  samples).
* Individuals: rows of Y (and X, family, mother, father) are the rows of the genotypes.
  By default (`sample=None` or `'per_trait'`), each trait uses every individual with that
  trait and all covariates observed (and valid design: in sib_difference a family label
  shared with at least one other individual in that trait's sample; in trio with parent
  indices both parents known).  Pass `sample='common'` to restrict all traits to the
  complete-case intersection where every phenotype is observed.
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

from . import bedops, build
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
        lib.fsg_gwas_group_ss.argtypes = [p, i64, p, i64, i64, i64, p, i64, p, p, p, ci]
        lib.fsg_gwas_group_ss.restype = None
        lib.fsg_gwas_trio_hist.argtypes = [p, p, p, p, p, p, i64, i64, i64, i64, p, ci]
        lib.fsg_gwas_trio_hist.restype = None
        lib.fsg_gwas_trio.argtypes = [p, p, p, p, p, p, i64, i64, i64, i64, p, i64,
                                      p, p, p, p, p, p, p, ci]
        lib.fsg_gwas_trio.restype = None
        lib.fsg_gwas_tpval.argtypes = [p, i64, i64, p, p, ci]
        lib.fsg_gwas_tpval.restype = None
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
                     the union individuals used (in trios, of the offspring)
    freq_trait, n_obs_trait
                     (m, k) per-trait frequency and observed call counts when traits have
                     distinct samples (None when all traits share one sample)
    n, df            union individuals used, residual degrees of freedom (first trait when
                     traits have distinct samples)
    n_trait, df_trait  (k,) per-trait sample sizes and residual degrees of freedom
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
    n_trait: np.ndarray = None
    df_trait: np.ndarray = None
    freq_trait: np.ndarray = None
    n_obs_trait: np.ndarray = None
    individuals: np.ndarray = field(default=None, repr=False)

    _dict_exclude = ('beta', 'se', 't', 'p', 'freq', 'n_obs', 'beta_parental', 'se_parental',
                     't_parental', 'p_parental', 'cov', 'freq_trait', 'n_obs_trait', 'individuals')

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
        frq = self.freq_trait[:, k] if self.freq_trait is not None else self.freq
        nob = self.n_obs_trait[:, k] if self.n_obs_trait is not None else self.n_obs
        cols.update(FREQ=frq, N_OBS=nob, BETA=self.beta[:, k], SE=self.se[:, k],
                    T=self.t[:, k], P=self.p[:, k])
        if self.design == 'trio':
            cols.update(BETA_PAR=self.beta_parental[:, k], SE_PAR=self.se_parental[:, k],
                        T_PAR=self.t_parental[:, k], P_PAR=self.p_parental[:, k], COV=self.cov[:, k])
        return pd.DataFrame(cols)


# --------------------------------------------------------------------------
# genotype sources
# --------------------------------------------------------------------------
class _Source(object):
    """Genotypes as given: 2-bit packed (Bed, (packed, n)) or a dense (n, m) matrix."""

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

    def raw(self, rows, lo, hi, out):
        """(hi-lo, n) float64 raw dosages (NaN or negative = missing)."""
        w = hi - lo
        n = self.n if rows is None else len(rows)
        X = out[:w * n].reshape(w, n)
        if self.packed is not None:
            g = _LUT[self.packed[lo:hi]].reshape(w, -1)[:, :self.n]
            X[...] = g if rows is None else g[:, rows]
        else:
            g = self.dense[:, lo:hi] if rows is None else self.dense[rows, lo:hi]
            X[...] = g.T
        return X

    def centered(self, rows, lo, hi, starts, out):
        X = self.raw(rows, lo, hi, out)
        return _center(X, starts)


def _center(X, starts):
    """Impute and center, in place, the (w, n) dosages X (NaN or negative: missing); returns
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
# helpers
# --------------------------------------------------------------------------
def _ss_from_counts(cnt, n):
    """Exact s, nobs, mu, ss from (w, 4) int64 code counts (00, 01=miss, 10, 11)."""
    c0, c1, c2 = cnt[:, 0], cnt[:, 1], cnt[:, 2]
    nobs = n - c1
    s_int = 2 * c0 + c2
    s = s_int.astype(np.float64)
    mu = np.divide(s, nobs, out=np.zeros(len(s)), where=nobs > 0)
    q = 4 * c0 + c2
    sq = q.astype(np.float64) + mu * mu * c1
    if n > 0:
        ss = np.where(c1 == 0, (n * q - s_int * s_int) / float(n),
                      sq - (s + mu * c1) ** 2 / float(n))
    else:
        ss = np.zeros(len(s))
    return s, nobs, mu, ss


def _trio_stats_from_hist(hist, n):
    """Exact (sum_x, nobs_x, mux, mum, muf, xx, tt, xt) from (w, 64) joint code histogram."""
    wb = hist.shape[0]
    h3 = hist.reshape(wb, 4, 4, 4)
    nx = h3.sum(axis=(2, 3))
    nm = h3.sum(axis=(1, 3))
    nf = h3.sum(axis=(1, 2))
    hxm = h3.sum(axis=3)
    hxf = h3.sum(axis=2)
    hmf = h3.sum(axis=1)

    sxi = 2 * nx[:, 0] + nx[:, 2]
    smi = 2 * nm[:, 0] + nm[:, 2]
    sfi = 2 * nf[:, 0] + nf[:, 2]
    nobs_x = n - nx[:, 1]
    nobs_m = n - nm[:, 1]
    nobs_f = n - nf[:, 1]
    mux = np.divide(sxi, nobs_x, out=np.zeros(wb), where=nobs_x > 0)
    mum = np.divide(smi, nobs_m, out=np.zeros(wb), where=nobs_m > 0)
    muf = np.divide(sfi, nobs_f, out=np.zeros(wb), where=nobs_f > 0)

    # Exact integer path for SNPs with no missing calls in any role
    no_miss = (nx[:, 1] == 0) & (nm[:, 1] == 0) & (nf[:, 1] == 0)
    xx = np.empty(wb, dtype=np.float64)
    tt = np.empty(wb, dtype=np.float64)
    xt = np.empty(wb, dtype=np.float64)
    if no_miss.any():
        ix = np.array([2, 0, 1, 0], dtype=np.int64)
        ix2 = ix * ix
        ix_out = np.outer(ix, ix)
        m_nm = no_miss
        qxx = nx[m_nm] @ ix2
        qmm = nm[m_nm] @ ix2
        qff = nf[m_nm] @ ix2
        qxm = np.einsum('ijk,jk->i', hxm[m_nm], ix_out)
        qxf = np.einsum('ijk,jk->i', hxf[m_nm], ix_out)
        qmf = np.einsum('ijk,jk->i', hmf[m_nm], ix_out)
        sti = smi[m_nm] + sfi[m_nm]
        xx[m_nm] = (n * qxx - sxi[m_nm] * sxi[m_nm]) / float(n)
        tt[m_nm] = (n * (qmm + 2 * qmf + qff) - sti * sti) / float(n)
        xt[m_nm] = (n * (qxm + qxf) - sxi[m_nm] * sti) / float(n)
    if (~no_miss).any():
        m_hm = ~no_miss
        nh = int(m_hm.sum())
        ones = np.ones(nh)
        zeros = np.zeros(nh)
        twos = np.full(nh, 2.0)
        vx = np.column_stack([twos, mux[m_hm], ones, zeros])
        vm = np.column_stack([twos, mum[m_hm], ones, zeros])
        vf = np.column_stack([twos, muf[m_hm], ones, zeros])
        Sx = (nx[m_hm] * vx).sum(axis=1)
        Sm = (nm[m_hm] * vm).sum(axis=1)
        Sf = (nf[m_hm] * vf).sum(axis=1)
        Qxx = (nx[m_hm] * vx * vx).sum(axis=1)
        Qmm = (nm[m_hm] * vm * vm).sum(axis=1)
        Qff = (nf[m_hm] * vf * vf).sum(axis=1)
        Qxm = np.einsum('ijk,ij,ik->i', hxm[m_hm], vx, vm)
        Qxf = np.einsum('ijk,ij,ik->i', hxf[m_hm], vx, vf)
        Qmf = np.einsum('ijk,ij,ik->i', hmf[m_hm], vm, vf)
        St = Sm + Sf
        xx[m_hm] = Qxx - Sx * Sx / float(n)
        tt[m_hm] = Qmm + 2.0 * Qmf + Qff - St * St / float(n)
        xt[m_hm] = Qxm + Qxf - Sx * St / float(n)
    return sxi.astype(np.float64), nobs_x, mux, mum, muf, xx, tt, xt


def _make_imp_lut(mu):
    wb = len(mu)
    lut = np.empty((wb, 4), dtype=np.float64)
    lut[:, 0] = 2.0
    lut[:, 1] = mu
    lut[:, 2] = 1.0
    lut[:, 3] = 0.0
    return lut


def _tp_values(b, se, df_col, lib, nt):
    """Compute t = b / se and exact two-sided Student-t p-values (C parallel when available)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.ascontiguousarray(b / se, dtype=np.float64)
    m, k = t.shape
    df_arr = np.ascontiguousarray(df_col, dtype=np.float64).reshape(k)
    if lib is not None and m > 0 and k > 0:
        p = np.empty((m, k), dtype=np.float64)
        lib.fsg_gwas_tpval(build.ptr(t), m, k, build.ptr(df_arr), build.ptr(p), nt)
        return t, p
    from scipy.special import stdtr
    return t, 2.0 * stdtr(df_arr[None, :], -np.abs(t))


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
    """Orthonormal basis of the columns of C (already group-centered) and the names of a
    linearly independent subset (popstatgensim's rank rule)."""
    from scipy.linalg import qr
    if C.shape[1] == 0:
        return np.zeros((C.shape[0], 0)), []
    Q, R, piv = qr(C, mode='economic', pivoting=True)
    d = np.abs(np.diag(R))
    tol = max(C.shape) * np.finfo(float).eps * (d[0] if d.size else 0.0)
    r = int(np.sum(d > max(tol, 1e-12)))
    kept = [names[j] for j in sorted(piv[:r])]
    if r < C.shape[1] and say is not None:
        say('dropped %d covariate(s) that are constant or linearly dependent after removing the %s: %s'
            % (C.shape[1] - r, removed, ', '.join(names[j] for j in sorted(piv[r:]))))
    return np.ascontiguousarray(Q[:, :r]), kept


def _basis_transform(Q0, obs_g, miss_g):
    """Linear map T_g (r0, r_g) and mean qbar (r0,) such that Q_g = (Q0[obs_g] - qbar) @ T_g
    is an orthonormal basis of centered Q0[obs_g].  When |miss_g| <= n/4 and well-conditioned,
    computes T_g in O(r0^2 |miss_g| + r0^3) via the r0 x r0 Gram update instead of an
    O(n r0^2) QR factorization; falls back to pivoted QR if near-singular or heavily missing."""
    n, r0 = Q0.shape
    n_g = len(obs_g)
    if r0 == 0:
        return np.zeros(0), np.zeros((0, 0)), 0
    if len(miss_g) == 0:
        return np.zeros(r0), np.eye(r0), r0
    if len(miss_g) <= n // 4:
        Qm = Q0[miss_g]
        qbar = -Qm.sum(axis=0) / float(n_g)
        G_g = np.eye(r0) - Qm.T @ Qm - float(n_g) * np.outer(qbar, qbar)
        G_g = 0.5 * (G_g + G_g.T)
        w, U = np.linalg.eigh(G_g)
        if w.size and w[0] > 1e-8 * max(float(w[-1]), 1.0):
            T_g = np.ascontiguousarray(U / np.sqrt(w)[None, :])
            return qbar, T_g, r0
    from scipy.linalg import qr, solve_triangular
    Q0_sub = Q0[obs_g]
    qbar = Q0_sub.mean(axis=0)
    Cg = Q0_sub - qbar
    Qg, Rg, piv = qr(Cg, mode='economic', pivoting=True)
    d = np.abs(np.diag(Rg))
    tol = max(Cg.shape) * np.finfo(float).eps * (d[0] if d.size else 0.0)
    r_g = int(np.sum(d > max(tol, 1e-12)))
    T_g = np.zeros((r0, r_g), dtype=np.float64)
    if r_g > 0:
        T_g[piv[:r_g], :] = solve_triangular(Rg[:r_g, :r_g], np.eye(r_g), lower=False)
    return qbar, T_g, r_g


def _sib_filter(cand, lab):
    """Keep individuals in `cand` whose family label appears >= 2 times; return sorted
    (rows, starts, G)."""
    if len(cand) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64), 0
    _, inv, cnt = np.unique(lab[cand], return_inverse=True, return_counts=True)
    rows = cand[cnt[inv.reshape(-1)] >= 2]
    if len(rows) == 0:
        return rows, np.zeros(1, dtype=np.int64), 0
    _, gid = np.unique(lab[rows], return_inverse=True)
    gid = gid.reshape(-1)
    order = np.argsort(gid, kind='stable')
    rows, gid = rows[order], gid[order]
    G = int(gid[-1]) + 1
    starts = np.r_[0, np.flatnonzero(np.diff(gid)) + 1, len(gid)].astype(np.int64)
    return rows, starts, G


def _solve_pop(sxx, sxy, yy, n_g, df_g):
    good = sxx > _TOL * n_g
    wb, kt = sxy.shape
    beta = np.full((wb, kt), np.nan)
    se = np.full((wb, kt), np.nan)
    if good.any():
        b = sxy[good] / sxx[good, None]
        s2 = (yy[None, :] - b * sxy[good]) / df_g
        beta[good] = b
        with np.errstate(invalid='ignore'):
            se[good] = np.sqrt(s2 / sxx[good, None])
    return beta, se


def _solve_trio(sxx, stt, sxt, sxy, sty, yy, n_g, df_g):
    det = sxx * stt - sxt ** 2
    good = (sxx > _TOL * n_g) & (stt > _TOL * n_g) & (det > _TOL * sxx * stt)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = np.where(good, 1.0 / det, np.nan)[:, None]
        bd = (stt[:, None] * sxy - sxt[:, None] * sty) * inv
        bp = (sxx[:, None] * sty - sxt[:, None] * sxy) * inv
        s2 = (yy[None, :] - bd * sxy - bp * sty) / df_g
        sed = np.sqrt(s2 * stt[:, None] * inv)
        sep = np.sqrt(s2 * sxx[:, None] * inv)
        cov = -s2 * sxt[:, None] * inv
    return bd, bp, sed, sep, cov


# --------------------------------------------------------------------------
# association
# --------------------------------------------------------------------------
def assoc(geno, Y, X=None, *, design='population', family=None, mother=None, father=None,
          traits=None, covariate_names=None, sample=None, block_snps=None, log=None,
          n_threads=1):
    """Per-SNP association of one or several phenotypes, one pass over the genotypes.
    Returns a GWASResult (see the module docstring for the model and the conventions).

    geno      genotypes of n individuals at m SNPs: an (n, m) dosage matrix (any numeric
              dtype; missing NaN or negative), a falconer.geno.Bed, or a tuple (packed, n)
              with packed the (m, ceil(n/4)) uint8 SNP-major 2-bit matrix (a .bed body)
    Y         (n,) or (n, k) phenotypes; NaN = missing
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
    sample    None or 'per_trait' (default): each trait uses its own observed individuals
              in a single pass over the genotypes; 'common': restrict all traits to the
              complete-case intersection where every phenotype is observed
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
    if sample not in (None, 'per_trait', 'common'):
        raise ValueError("sample must be None, 'per_trait', or 'common', got %r" % (sample,))
    common_only = (sample == 'common')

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

    if design != 'sib_difference' and family is not None:
        raise ValueError("family= is used by design='sib_difference' only")
    if design != 'trio' and (mother is not None or father is not None):
        raise ValueError("mother= and father= are used by design='trio' only")
    mo = fa = msrc = fsrc = None
    trio = (design == 'trio')
    sib = (design == 'sib_difference')
    base_ok = np.all(np.isfinite(X), axis=1)
    if trio:
        if mother is None or father is None:
            raise ValueError("design='trio' needs mother= and father=")
        mo, fa, msrc, fsrc = _parents(mother, father, n_all, m)
        if mo is not None:
            base_ok &= (mo >= 0) & (fa >= 0)
    lab = None
    if sib:
        if family is None:
            raise ValueError("design='sib_difference' needs family= labels")
        lab, labelled = _labels(family, n_all)
        base_ok &= labelled

    ok_y = np.isfinite(Y) & base_ok[:, None]
    if common_only or k <= 1:
        ok_all = np.all(np.isfinite(Y), axis=1) & np.all(np.isfinite(X), axis=1)
        if ok_all.sum() < n_all:
            say('%d of %d individuals have every phenotype and covariate observed' % (ok_all.sum(), n_all))
        ok_eff = np.broadcast_to((ok_all & base_ok)[:, None], (n_all, k)).copy()
    else:
        ok_eff = ok_y.copy()
        if not np.all(np.all(np.isfinite(Y), axis=1) & np.all(np.isfinite(X), axis=1)):
            n_any = int(np.any(ok_eff, axis=1).sum())
            n_all_obs = int((np.all(np.isfinite(Y), axis=1) & np.all(np.isfinite(X), axis=1)).sum())
            if n_all_obs == n_any:
                say('%d of %d individuals have every phenotype and covariate observed' % (n_all_obs, n_all))
            else:
                say('%d of %d individuals have at least one phenotype and every covariate observed' % (n_any, n_all))

    # Group traits by their effective observed sample mask
    if sib:
        eff_masks = np.zeros((n_all, k), dtype=bool)
        for t_i in range(k):
            cand_t = np.flatnonzero(ok_eff[:, t_i])
            r_t, _, g_t = _sib_filter(cand_t, lab)
            if len(r_t) == 0:
                raise ValueError('no individuals to analyse')
            if g_t < 2:
                raise ValueError('sib_difference needs at least two families with two or more members')
            eff_masks[r_t, t_i] = True
    else:
        eff_masks = ok_eff

    # Build distinct sample groups across traits
    key_to_gid = {}
    trait_gid = np.zeros(k, dtype=np.int64)
    group_traits = []
    for t_i in range(k):
        kb = np.packbits(eff_masks[:, t_i]).tobytes()
        if kb not in key_to_gid:
            key_to_gid[kb] = len(group_traits)
            group_traits.append([])
        g_idx = key_to_gid[kb]
        trait_gid[t_i] = g_idx
        group_traits[g_idx].append(t_i)
    n_samp_groups = len(group_traits)

    # Construct union `rows` (for sib_difference, ordered by family)
    if n_samp_groups == 1:
        if sib:
            cand = np.flatnonzero(ok_eff[:, 0])
            rows, starts, G = _sib_filter(cand, lab)
            if len(rows) < len(cand):
                say('%d individual(s) without another member of their family dropped' % (len(cand) - len(rows)))
            if G < 2:
                raise ValueError('sib_difference needs at least two families with two or more members')
        else:
            rows = np.flatnonzero(eff_masks[:, 0]) if k > 0 else np.flatnonzero(base_ok)
            G = 1
            starts = np.array([0, len(rows)], dtype=np.int64)
    else:
        union_mask = np.any(eff_masks, axis=1)
        if sib:
            cand = np.flatnonzero(union_mask)
            rows, starts, G = _sib_filter(cand, lab)
        else:
            rows = np.flatnonzero(union_mask)
            G = 1
            starts = np.array([0, len(rows)], dtype=np.int64)

    n = len(rows)
    if n == 0:
        raise ValueError('no individuals to analyse')

    nt = int(n_threads) if n_threads else available_cpus()
    t0 = time.time()
    P = build.ptr
    with blas_threads(n_threads):
        crows = None if np.array_equal(rows, np.arange(n_all)) else np.ascontiguousarray(rows, dtype=np.int64)
        if trio:
            if mo is not None:
                prow = [np.ascontiguousarray(mo[rows]), np.ascontiguousarray(fa[rows])]
                psrc = [src, src]
            else:
                prow, psrc = [crows, crows], [msrc, fsrc]

        lib = _lib()
        kernel = (lib is not None and bedops.available() and src.packed is not None and
                  (not trio or all(ps.packed is not None for ps in psrc)))

        # ---- Setup nuisance projections and residualized phenotypes ----
        if n_samp_groups == 1:
            Q, cnames_kept = _basis(_reduce(X[rows], starts), cnames, say,
                                    'family means' if G > 1 else 'intercept')
            r = Q.shape[1]
            df = n - (G + r) - (2 if trio else 1)
            if df < 1:
                raise ValueError('no residual degrees of freedom (%d individuals used)' % n)
            n_trait = np.full(k, n, dtype=np.int64)
            df_trait = np.full(k, df, dtype=np.int64)
            Yr = _reduce(Y[rows], starts)
            if r:
                Yr -= Q @ (Q.T @ Yr)
            yy = np.einsum('ij,ij->j', Yr, Yr)
            V = np.ascontiguousarray(np.column_stack([Q, Yr]))
            groups_info = None
        else:
            # Multi-sample per-trait missingness setup (exact 1-pass!)
            Q0, cnames_kept = _basis(_reduce(X[rows], np.array([0, n], dtype=np.int64)), cnames, say,
                                     'family means' if sib else 'intercept')
            r0 = Q0.shape[1]
            r = r0
            Yr = np.zeros((n, k), dtype=np.float64)
            yy = np.zeros(k, dtype=np.float64)
            n_trait = np.zeros(k, dtype=np.int64)
            df_trait = np.zeros(k, dtype=np.int64)
            groups_info = []
            for g_idx, t_cols in enumerate(group_traits):
                in_g = eff_masks[rows, t_cols[0]]
                obs_g = np.flatnonzero(in_g)
                miss_g = np.flatnonzero(~in_g)
                n_g = int(len(obs_g))
                if n_g == 0:
                    raise ValueError('no individuals to analyse for trait %s' % traits[t_cols[0]])
                if sib:
                    # Family groups within obs_g (rows are already sorted by family!)
                    fams_g = lab[rows[obs_g]]
                    _, gid_g = np.unique(fams_g, return_inverse=True)
                    gid_g = gid_g.reshape(-1)
                    ord_g = np.argsort(gid_g, kind='stable')
                    obs_g = obs_g[ord_g]
                    gid_g = gid_g[ord_g]
                    G_g = int(gid_g[-1]) + 1
                    starts_g = np.r_[0, np.flatnonzero(np.diff(gid_g)) + 1, n_g].astype(np.int64)
                    Q_g_sub, _ = _basis(_reduce(X[rows[obs_g]], starts_g), cnames, None, 'family means')
                    r_g = Q_g_sub.shape[1]
                    qbar_g = T_g = None
                else:
                    G_g = 1
                    starts_g = np.array([0, n_g], dtype=np.int64)
                    qbar_g, T_g, r_g = _basis_transform(Q0, obs_g, miss_g)
                    Q_g_sub = None if kernel else ((Q0[obs_g] - qbar_g) @ T_g if r_g else np.zeros((n_g, 0)))
                df_g = n_g - (G_g + r_g) - (2 if trio else 1)
                if df_g < 1:
                    raise ValueError('no residual degrees of freedom (%d individuals used for %s)'
                                     % (n_g, traits[t_cols[0]]))
                Yt = _reduce(Y[rows[obs_g]][:, t_cols], starts_g)
                if r_g:
                    if Q_g_sub is not None:
                        Yt -= Q_g_sub @ (Q_g_sub.T @ Yt)
                    else:
                        alpha = T_g @ (T_g.T @ (Q0[obs_g].T @ Yt))
                        Yt -= (Q0[obs_g] - qbar_g) @ alpha
                Yr[obs_g[:, None], np.asarray(t_cols)[None, :]] = Yt
                for idx_c, tc in enumerate(t_cols):
                    yy[tc] = float(Yt[:, idx_c] @ Yt[:, idx_c])
                    n_trait[tc] = n_g
                    df_trait[tc] = df_g
                use_miss = (not sib) and (len(miss_g) <= n // 4)
                sub_idx = miss_g if use_miss else obs_g
                rows_sub = np.ascontiguousarray(rows[sub_idx], dtype=np.int64)
                prow_sub = None
                if trio:
                    if mo is not None:
                        prow_sub = [np.ascontiguousarray(mo[rows_sub]), np.ascontiguousarray(fa[rows_sub])]
                    else:
                        prow_sub = [rows_sub, rows_sub]
                groups_info.append(dict(
                    cols=np.asarray(t_cols, dtype=np.int64),
                    obs=obs_g, miss=miss_g, n_g=n_g, G_g=G_g, starts_g=starts_g,
                    df_g=df_g, r_g=r_g, Q_sub=Q_g_sub, qbar=qbar_g, T_g=T_g,
                    use_miss=use_miss, sub_idx=sub_idx, rows_sub=rows_sub, prow_sub=prow_sub,
                ))
            df = int(df_trait[0]) if k > 0 else 0
            V = np.ascontiguousarray(Yr if sib else np.column_stack([Q0, Yr]))

        if kernel:
            w = int(block_snps) if block_snps else 4096
            bufs = None
        else:
            n_arr = 3 if trio else 1
            w = int(block_snps) if block_snps else int(min(8192, max(16, _BLOCK_BYTES // (8 * n * n_arr))))
            bufs = [np.empty(min(w, m) * n) for _ in range(n_arr)]
        w = max(1, min(w, m))
        timing = dict(setup=time.time() - t0)

        names = ('beta', 'se') + (('beta_parental', 'se_parental', 'cov') if trio else ())
        out = {nm: np.full((m, k), np.nan) for nm in names}
        freq = np.full(m, np.nan)
        n_obs = np.zeros(m, dtype=np.int64)
        freq_trait = np.full((m, k), np.nan) if n_samp_groups > 1 else None
        n_obs_trait = np.zeros((m, k), dtype=np.int64) if n_samp_groups > 1 else None
        t_pass = t_est = 0.0

        for lo in range(0, m, w):
            hi = min(m, lo + w)
            wb = hi - lo
            ta = time.time()

            if n_samp_groups == 1:
                # ---- Fast path: single common sample across all traits ----
                if kernel:
                    if not trio:
                        if G == 1:
                            cnt = bedops.counts(src.packed, src.n, rows=crows, col0=lo, p=wb, n_threads=nt)
                            s, nobs, mu, ss = _ss_from_counts(cnt, n)
                        else:
                            s = np.empty(wb, dtype=np.float64)
                            nobs = np.empty(wb, dtype=np.int64)
                            ss = np.empty(wb, dtype=np.float64)
                            lib.fsg_gwas_group_ss(P(src.packed), src.bps, P(crows), n, lo, wb,
                                                  P(starts), G, P(s), P(nobs), P(ss), nt)
                            mu = np.divide(s, nobs, out=np.zeros(wb), where=nobs > 0)
                        lut = _make_imp_lut(mu)
                        A = bedops.zt_v(src.packed, src.n, V, rows=crows, col0=lo, p=wb,
                                        lut=lut, n_threads=nt)
                        QX, sxy = A[:, :r], A[:, r:]
                        sxx = ss - np.einsum('ij,ij->i', QX, QX)
                    else:
                        hist = np.empty((wb, 64), dtype=np.int64)
                        lib.fsg_gwas_trio_hist(P(src.packed), P(crows), P(psrc[0].packed), P(prow[0]),
                                               P(psrc[1].packed), P(prow[1]), src.bps, n, lo, wb,
                                               P(hist), nt)
                        s, nobs, mux, mum, muf, ss, tt, xt = _trio_stats_from_hist(hist, n)
                        A = bedops.zt_v(src.packed, src.n, V, rows=crows, col0=lo, p=wb,
                                        lut=_make_imp_lut(mux), n_threads=nt)
                        At = bedops.zt_v(psrc[0].packed, psrc[0].n, V, rows=prow[0], col0=lo, p=wb,
                                         lut=_make_imp_lut(mum), n_threads=nt)
                        At += bedops.zt_v(psrc[1].packed, psrc[1].n, V, rows=prow[1], col0=lo, p=wb,
                                          lut=_make_imp_lut(muf), n_threads=nt)
                        QX, sxy = A[:, :r], A[:, r:]
                        sxx = ss - np.einsum('ij,ij->i', QX, QX)
                        QT, sty = At[:, :r], At[:, r:]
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
                    b, se = _solve_pop(sxx, sxy, yy, n, df)
                    out['beta'][lo:hi] = b
                    out['se'][lo:hi] = se
                else:
                    bd, bp, sed, sep, cov = _solve_trio(sxx, stt, sxt, sxy, sty, yy, n, df)
                    out['beta'][lo:hi] = bd
                    out['beta_parental'][lo:hi] = bp
                    out['se'][lo:hi] = sed
                    out['se_parental'][lo:hi] = sep
                    out['cov'][lo:hi] = cov
                t_pass += tb - ta
                t_est += time.time() - tb
                continue

            # ---- Exact 1-pass per-trait missingness path (n_samp_groups > 1) ----
            if kernel:
                cnt_all = bedops.counts(src.packed, src.n, rows=crows, col0=lo, p=wb, n_threads=nt)
                s_all = (2 * cnt_all[:, 0] + cnt_all[:, 2]).astype(np.float64)
                nobs_all = n - cnt_all[:, 1]
                A_raw = bedops.zt_v(src.packed, src.n, V, rows=crows, col0=lo, p=wb,
                                    lut=None, n_threads=nt)
                if (cnt_all[:, 1] > 0).any():
                    M_raw = bedops.missing_sum(src.packed, src.n, V, rows=crows, col0=lo, p=wb,
                                               n_miss=cnt_all[:, 1], n_threads=nt)
                else:
                    M_raw = np.zeros((wb, V.shape[1]), dtype=np.float64)
                if not sib:
                    A0, AY = A_raw[:, :r0], A_raw[:, r0:]
                    mQ0, mY = M_raw[:, :r0], M_raw[:, r0:]
                else:
                    AY, mY = A_raw, M_raw

                if trio:
                    hist_all = np.empty((wb, 64), dtype=np.int64)
                    lib.fsg_gwas_trio_hist(P(src.packed), P(crows), P(psrc[0].packed), P(prow[0]),
                                           P(psrc[1].packed), P(prow[1]), src.bps, n, lo, wb,
                                           P(hist_all), nt)
                    cnt_m_all = hist_all.reshape(wb, 4, 4, 4).sum(axis=(1, 3))
                    cnt_f_all = hist_all.reshape(wb, 4, 4, 4).sum(axis=(1, 2))
                    Am_raw = bedops.zt_v(psrc[0].packed, psrc[0].n, V, rows=prow[0], col0=lo, p=wb,
                                         lut=None, n_threads=nt)
                    Af_raw = bedops.zt_v(psrc[1].packed, psrc[1].n, V, rows=prow[1], col0=lo, p=wb,
                                         lut=None, n_threads=nt)
                    Mm_raw = (bedops.missing_sum(psrc[0].packed, psrc[0].n, V, rows=prow[0], col0=lo,
                                                 p=wb, n_miss=cnt_m_all[:, 1], n_threads=nt)
                              if (cnt_m_all[:, 1] > 0).any() else np.zeros_like(Am_raw))
                    Mf_raw = (bedops.missing_sum(psrc[1].packed, psrc[1].n, V, rows=prow[1], col0=lo,
                                                 p=wb, n_miss=cnt_f_all[:, 1], n_threads=nt)
                              if (cnt_f_all[:, 1] > 0).any() else np.zeros_like(Af_raw))
                    Am0, AmY = Am_raw[:, :r0], Am_raw[:, r0:]
                    Af0, AfY = Af_raw[:, :r0], Af_raw[:, r0:]
                    mQm0, mYm = Mm_raw[:, :r0], Mm_raw[:, r0:]
                    mQf0, mYf = Mf_raw[:, :r0], Mf_raw[:, r0:]
            else:
                X_raw = src.raw(crows, lo, hi, bufs[0])
                miss_x = ~(X_raw >= 0)
                D_x = np.where(miss_x, 0.0, X_raw)
                nobs_all = (~miss_x).sum(axis=1)
                s_all = D_x.sum(axis=1)
                A_raw = D_x @ V
                M_raw = miss_x.astype(np.float64) @ V if miss_x.any() else np.zeros((wb, V.shape[1]))
                if not sib:
                    A0, AY = A_raw[:, :r0], A_raw[:, r0:]
                    mQ0, mY = M_raw[:, :r0], M_raw[:, r0:]
                else:
                    AY, mY = A_raw, M_raw
                if trio:
                    Xm_raw = psrc[0].raw(prow[0], lo, hi, bufs[1])
                    Xf_raw = psrc[1].raw(prow[1], lo, hi, bufs[2])
                    miss_m, miss_f = ~(Xm_raw >= 0), ~(Xf_raw >= 0)
                    D_m, D_f = np.where(miss_m, 0.0, Xm_raw), np.where(miss_f, 0.0, Xf_raw)
                    Am_raw, Af_raw = D_m @ V, D_f @ V
                    Mm_raw = miss_m.astype(np.float64) @ V if miss_m.any() else np.zeros_like(Am_raw)
                    Mf_raw = miss_f.astype(np.float64) @ V if miss_f.any() else np.zeros_like(Af_raw)
                    Am0, AmY = Am_raw[:, :r0], Am_raw[:, r0:]
                    Af0, AfY = Af_raw[:, :r0], Af_raw[:, r0:]
                    mQm0, mYm = Mm_raw[:, :r0], Mm_raw[:, r0:]
                    mQf0, mYf = Mf_raw[:, :r0], Mf_raw[:, r0:]

            with np.errstate(divide='ignore', invalid='ignore'):
                freq[lo:hi] = s_all / (2.0 * nobs_all)
            n_obs[lo:hi] = nobs_all

            # Per-group exact sparse missing-row correction & estimation
            tb = time.time()
            for gi in groups_info:
                cols_g = gi['cols']
                n_g, df_g, r_g = gi['n_g'], gi['df_g'], gi['r_g']
                sub_idx, rows_sub = gi['sub_idx'], gi['rows_sub']

                if not trio and not sib:
                    if kernel:
                        if gi['use_miss']:
                            if len(rows_sub) == 0:
                                cnt_sub = np.zeros((wb, 4), dtype=np.int64)
                                cnt_g = cnt_all
                            else:
                                cnt_sub = bedops.counts(src.packed, src.n, rows=rows_sub, col0=lo, p=wb, n_threads=nt)
                                cnt_g = cnt_all - cnt_sub
                        else:
                            cnt_g = bedops.counts(src.packed, src.n, rows=rows_sub, col0=lo, p=wb, n_threads=nt)
                        s_g, nobs_g, mu_g, ss_g = _ss_from_counts(cnt_g, n_g)
                        if r_g > 0:
                            if gi['use_miss'] and len(rows_sub) == 0:
                                AQ_g, mQ_g = A0, mQ0
                            else:
                                Qsub = np.ascontiguousarray(Q0[sub_idx])
                                A_sub = bedops.zt_v(src.packed, src.n, Qsub, rows=rows_sub, col0=lo, p=wb,
                                                    lut=None, n_threads=nt)
                                cm_sub = cnt_sub[:, 1] if gi['use_miss'] else cnt_g[:, 1]
                                mQ_sub = (bedops.missing_sum(src.packed, src.n, Qsub, rows=rows_sub, col0=lo,
                                                             p=wb, n_miss=cm_sub, n_threads=nt)
                                          if (cm_sub > 0).any() else np.zeros((wb, r0)))
                                AQ_g = (A0 - A_sub) if gi['use_miss'] else A_sub
                                mQ_g = (mQ0 - mQ_sub) if gi['use_miss'] else mQ_sub
                            QX_g = (AQ_g + mu_g[:, None] * mQ_g - (n_g * mu_g)[:, None] * gi['qbar'][None, :]) @ gi['T_g']
                            sxx_g = ss_g - np.einsum('ij,ij->i', QX_g, QX_g)
                        else:
                            sxx_g = ss_g
                    else:
                        Xg = X_raw[:, gi['obs']].copy()
                        Xg, s_g, nobs_g, ss_g = _center(Xg, gi['starts_g'])
                        mu_g = np.divide(s_g, nobs_g, out=np.zeros(wb), where=nobs_g > 0)
                        if r_g > 0:
                            QX_g = Xg @ gi['Q_sub']
                            sxx_g = ss_g - np.einsum('ij,ij->i', QX_g, QX_g)
                        else:
                            sxx_g = ss_g
                    sxy_g = AY[:, cols_g] + mu_g[:, None] * mY[:, cols_g]
                    b_g, se_g = _solve_pop(sxx_g, sxy_g, yy[cols_g], n_g, df_g)
                    out['beta'][lo:hi, cols_g] = b_g
                    out['se'][lo:hi, cols_g] = se_g
                elif sib:
                    if kernel:
                        s_g = np.empty(wb, dtype=np.float64)
                        nobs_g = np.empty(wb, dtype=np.int64)
                        ss_g = np.empty(wb, dtype=np.float64)
                        lib.fsg_gwas_group_ss(P(src.packed), src.bps, P(rows_sub), n_g, lo, wb,
                                              P(gi['starts_g']), gi['G_g'], P(s_g), P(nobs_g), P(ss_g), nt)
                        mu_g = np.divide(s_g, nobs_g, out=np.zeros(wb), where=nobs_g > 0)
                        if r_g > 0:
                            QX_g = bedops.zt_v(src.packed, src.n, gi['Q_sub'], rows=rows_sub, col0=lo, p=wb,
                                               lut=_make_imp_lut(mu_g), n_threads=nt)
                            sxx_g = ss_g - np.einsum('ij,ij->i', QX_g, QX_g)
                        else:
                            sxx_g = ss_g
                    else:
                        Xg = X_raw[:, gi['obs']].copy()
                        Xg, s_g, nobs_g, ss_g = _center(Xg, gi['starts_g'])
                        mu_g = np.divide(s_g, nobs_g, out=np.zeros(wb), where=nobs_g > 0)
                        if r_g > 0:
                            QX_g = Xg @ gi['Q_sub']
                            sxx_g = ss_g - np.einsum('ij,ij->i', QX_g, QX_g)
                        else:
                            sxx_g = ss_g
                    sxy_g = AY[:, cols_g] + mu_g[:, None] * mY[:, cols_g]
                    b_g, se_g = _solve_pop(sxx_g, sxy_g, yy[cols_g], n_g, df_g)
                    out['beta'][lo:hi, cols_g] = b_g
                    out['se'][lo:hi, cols_g] = se_g
                else:
                    # Trio with per-trait missingness
                    if kernel:
                        prow_sub = gi['prow_sub']
                        if gi['use_miss'] and len(rows_sub) == 0:
                            hist_sub = np.zeros((wb, 64), dtype=np.int64)
                            hist_g = hist_all
                        else:
                            hist_sub = np.empty((wb, 64), dtype=np.int64)
                            lib.fsg_gwas_trio_hist(P(src.packed), P(rows_sub), P(psrc[0].packed), P(prow_sub[0]),
                                                   P(psrc[1].packed), P(prow_sub[1]), src.bps, len(rows_sub),
                                                   lo, wb, P(hist_sub), nt)
                            hist_g = (hist_all - hist_sub) if gi['use_miss'] else hist_sub
                        s_g, nobs_g, mux_g, mum_g, muf_g, ss_g, tt_g, xt_g = _trio_stats_from_hist(hist_g, n_g)
                        if r_g > 0:
                            Qsub = np.ascontiguousarray(Q0[sub_idx])
                            h3_sub = (hist_sub if gi['use_miss'] else hist_g).reshape(wb, 4, 4, 4)
                            cx_m = h3_sub.sum(axis=(2, 3))[:, 1]
                            cm_m = h3_sub.sum(axis=(1, 3))[:, 1]
                            cf_m = h3_sub.sum(axis=(1, 2))[:, 1]

                            def _proj_role(p_src, p_rows, A_full, mQ_full, c_miss, mu_r):
                                if gi['use_miss'] and len(rows_sub) == 0:
                                    AQ, mQ = A_full, mQ_full
                                else:
                                    A_s = bedops.zt_v(p_src.packed, p_src.n, Qsub, rows=p_rows, col0=lo, p=wb,
                                                      lut=None, n_threads=nt)
                                    mQ_s = (bedops.missing_sum(p_src.packed, p_src.n, Qsub, rows=p_rows, col0=lo,
                                                               p=wb, n_miss=c_miss, n_threads=nt)
                                            if (c_miss > 0).any() else np.zeros((wb, r0)))
                                    AQ = (A_full - A_s) if gi['use_miss'] else A_s
                                    mQ = (mQ_full - mQ_s) if gi['use_miss'] else mQ_s
                                return (AQ + mu_r[:, None] * mQ - (n_g * mu_r)[:, None] * gi['qbar'][None, :]) @ gi['T_g']

                            QX_g = _proj_role(src, rows_sub, A0, mQ0, cx_m, mux_g)
                            QT_g = (_proj_role(psrc[0], prow_sub[0], Am0, mQm0, cm_m, mum_g)
                                    + _proj_role(psrc[1], prow_sub[1], Af0, mQf0, cf_m, muf_g))
                            sxx_g = ss_g - np.einsum('ij,ij->i', QX_g, QX_g)
                            stt_g = tt_g - np.einsum('ij,ij->i', QT_g, QT_g)
                            sxt_g = xt_g - np.einsum('ij,ij->i', QX_g, QT_g)
                        else:
                            sxx_g, stt_g, sxt_g = ss_g, tt_g, xt_g
                    else:
                        Xg, s_g, nobs_g, ss_g = _center(X_raw[:, gi['obs']].copy(), gi['starts_g'])
                        mux_g = np.divide(s_g, nobs_g, out=np.zeros(wb), where=nobs_g > 0)
                        Xm_g, sm_g, nm_g, _ = _center(Xm_raw[:, gi['obs']].copy(), gi['starts_g'])
                        Xf_g, sf_g, nf_g, _ = _center(Xf_raw[:, gi['obs']].copy(), gi['starts_g'])
                        mum_g = np.divide(sm_g, nm_g, out=np.zeros(wb), where=nm_g > 0)
                        muf_g = np.divide(sf_g, nf_g, out=np.zeros(wb), where=nf_g > 0)
                        Tm_g = Xm_g + Xf_g
                        tt_g = np.einsum('ij,ij->i', Tm_g, Tm_g)
                        xt_g = np.einsum('ij,ij->i', Xg, Tm_g)
                        if r_g > 0:
                            QX_g = Xg @ gi['Q_sub']
                            QT_g = Tm_g @ gi['Q_sub']
                            sxx_g = ss_g - np.einsum('ij,ij->i', QX_g, QX_g)
                            stt_g = tt_g - np.einsum('ij,ij->i', QT_g, QT_g)
                            sxt_g = xt_g - np.einsum('ij,ij->i', QX_g, QT_g)
                        else:
                            sxx_g, stt_g, sxt_g = ss_g, tt_g, xt_g
                    sxy_g = AY[:, cols_g] + mux_g[:, None] * mY[:, cols_g]
                    sty_g = (AmY[:, cols_g] + mum_g[:, None] * mYm[:, cols_g]
                             + AfY[:, cols_g] + muf_g[:, None] * mYf[:, cols_g])
                    bd_g, bp_g, sed_g, sep_g, cov_g = _solve_trio(
                        sxx_g, stt_g, sxt_g, sxy_g, sty_g, yy[cols_g], n_g, df_g)
                    out['beta'][lo:hi, cols_g] = bd_g
                    out['beta_parental'][lo:hi, cols_g] = bp_g
                    out['se'][lo:hi, cols_g] = sed_g
                    out['se_parental'][lo:hi, cols_g] = sep_g
                    out['cov'][lo:hi, cols_g] = cov_g

                with np.errstate(divide='ignore', invalid='ignore'):
                    frq_g = s_g / (2.0 * nobs_g)
                freq_trait[lo:hi, cols_g] = frq_g[:, None]
                n_obs_trait[lo:hi, cols_g] = nobs_g[:, None]

            t_pass += tb - ta
            t_est += time.time() - tb

    tp0 = time.time()
    t_stat, p_val = _tp_values(out['beta'], out['se'], df_trait, lib, nt)
    extra = {}
    if trio:
        tpar, ppar = _tp_values(out['beta_parental'], out['se_parental'], df_trait, lib, nt)
        extra = dict(beta_parental=out['beta_parental'], se_parental=out['se_parental'],
                     t_parental=tpar, p_parental=ppar, cov=out['cov'])
    t_pval = time.time() - tp0

    n_nan = int(np.sum(~np.isfinite(out['beta'][:, 0]))) if k else 0
    res = GWASResult(design=design, traits=traits, covariates=cnames_kept, n=int(n), df=int(df),
                     n_groups=int(G), beta=out['beta'], se=out['se'], t=t_stat, p=p_val, freq=freq,
                     n_obs=n_obs, n_trait=n_trait, df_trait=df_trait, freq_trait=freq_trait,
                     n_obs_trait=n_obs_trait, individuals=np.sort(rows), messages=msgs, **extra,
                     diagnostics=dict(n_snps=int(m), n_traits=int(k), block_snps=int(w),
                                      n_sample_groups=int(n_samp_groups),
                                      n_snps_undefined=n_nan,
                                      kernel=bool(kernel)))
    say('GWAS (%s): %d individuals%s, %d SNPs, %d phenotype(s), %d covariate(s), df = %d'
        % (design, n, ' in %d families' % G if design == 'sib_difference' else '', m, k, r, df))
    if n_nan:
        say('%d SNP(s) without variation after removing the nuisance terms: NaN' % n_nan)
    res.timing = dict(timing, genotypes=t_pass, estimates=t_est, pvalues=t_pval,
                      total=time.time() - t_start)
    return res
