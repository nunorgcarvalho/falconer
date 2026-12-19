r"""Haseman-Elston regression over a set of pairs, with pair-level regressors.

    from falconer import he
    res = he.fit_pairs([R_oo, R_pp, R_op], y, X)                   # sparse (or dense) matrices
    out = he.fit_pairs([R_oo, R_pp, R_op], Y, X)                   # Y (n, T): a list of T results,
                                                                    # the moments shared
    res = he.fit_pairs({'D_TT': (i, x, d_tt), 'D_UT': (i, x, d_ut)}, y, pairs=focal,
                       groups=family)                               # a pair table, D-0190 pairs
    res.get('var', 'D_TT'), res.get('var_e'), res.loo
    out = he_pairs.fit_pairs_models({'bands': bands, 'nested': nested}, Y, groups=sibship)
                                                                    # several models, shared matrices
    bands = he_pairs.band_matrices(i, x, cm, [2, 5, 13, 35, 100], n, genome_length=L)
    blk = he_pairs.region_blocks(birth_region, groups=sibship)      # fit_pairs(blocks=blk, n_blocks=None)
    he_pairs.predict_se(bands, var_y=1.0)['se']                     # naive SEs before fitting

Model and estimator
-------------------
The phenotype covariance is modeled as V = sum_k b_k K_k + var_e I, where K_k is the k-th
regressor as a symmetric relationship matrix (every pair it stores, with its diagonal), and
r = P y is the phenotype residualized on the covariates (an intercept is added unless
add_intercept=False; P projects them out).  The fit solves the moment equations of
`falconer.he.fit` (diagonal=False):

    r' A_a r  =  sum_k b_k tr(P A_a P K_k) + var_e tr(P A_a P),     a = 1..K, and A = I,

where the test matrix A_a is the k-th regressor restricted to the **set of pairs** (zero
diagonal).  With all pairs and dense matrices this is `falconer.he.fit` exactly (same
estimates, jackknife values and sandwich); the set only restricts which pair products
r_i r_j inform the slopes, not the covariance model, so excluding pairs (for example those
within a family) changes the equations' weights, not what they estimate.  The projection is
kept exactly (no intercept on the pairs): it handles the shift of E[r_i r_j] that
residualization causes, which matters with uncentered regressors (IBD shares, relationship
indicators) once the stored pairs are many per person.

**Regressors.**  A matrix (dense, or any scipy.sparse format) lists the value of every pair;
entries it does not store are zero.  A pair table is a triple (i, x, values) of row indices
into y and the pair's value, one row per unordered pair (i != x, no pair twice); pairs it
does not list are zero.  Several components can mix the two forms; their stored pairs are
merged.  Only the upper triangle of a matrix is read; a matrix that is not symmetric is an
error.

**The set of pairs** (`pairs=`):

* None (default): all pairs of distinct people among the individuals used;
* a boolean (n,) `focal` mask: the pairs with at least one focal member (design D-0190 (2):
  "pairs with at least one covered member"), the others being partners only;
* 'listed': only the pairs some regressor stores (a pair table's rows);
* (i, x): an explicit list of pairs.

Pairs the regressors do not store carry zero in every test matrix, so only the stored
pairs of the set enter the sums; the cost is O(n + stored pairs) whatever the size of the
set (n_pairs reports its size).

`exclude_within=labels` removes from the set the pairs whose two members share a label (for
example the pairs within one extended family).  The labels must nest within the jackknife
units (each label in one block); by default the units are those labels.

Variance terms
--------------
`var` holds the K slopes followed by var_e, the layout of `falconer.he.HEResult`, so
`falconer.rdr.fit` can use this fit for sparse matrices.  The error equation needs the
diagonal d_k of every regressor (a matrix's own diagonal; for a pair table, `diag=`; without
one it is taken as 0, so var_e then also holds sum_k b_k d_k).  `var_y` is the residual
variance r'r / (n - c), c the covariate columns.

Standard errors
---------------
Every pair that shares a person is correlated with the others, so least-squares errors over
pairs are wrong.  Both methods account for it:

* se='jackknife': delete-one-block jackknife over blocks of **individuals**.  Deleting
  a block removes from both sides of the equations every pair with a member in it, with the
  full-sample residuals and projection kept, as `falconer.he.fit` does.  Blocks are
  contiguous runs of individuals, whole groups (`groups=`, e.g. families), by default placed
  in blocks by `falconer.relreg.assign_blocks` ('hash': crc32 of the label mod n_blocks), so
  that the delete-one-block values line up with those of `falconer.sibreg` / `relreg` fits
  on the same labels and can be combined with them; or given directly (an integer array).
  The delete-one-block values of every estimate are kept (`loo`).
  A pair with its members in two blocks leaves with either block, so the plain jackknife counts
  its own term twice (the Efron-Stein excess of a pair statistic: about 2 for the pair-level
  part, a +30% to +50% SE where weak relatedness spread over many pairs dominates).  The fit
  removes that second count: with v_bb' the moment-equation residual of the pairs across blocks
  b and b', cov_jackknife = cov_jackknife_raw - (B - 1)/B M^-1 (sum_{b<b'} v_bb' v_bb'') M^-T
  (the pair-robust, "dyadic" variance), and `loo` holds the delete-one-block values mapped to
  that covariance (`loo_raw`, `cov_jackknife_raw` keep the plain ones).  The jackknife treats blocks as independent: under population structure (a few
  demes sharing genetic and environmental deme means) the deme-level variance of the
  parental and shared-environment components is invisible to any deletion of family blocks,
  and their jackknife SEs are too small (toy, 4 demes, F_ST 0.05: 0.4 to 0.8 of the
  empirical SD); the sandwich, which models V, stays calibrated there for that kind of
  structure.

  Warning, spatial structure: neither SE is calibrated when the phenotype carries a spatially
  structured (geographic) environment.  In Deff runs on ukb_like at 7 generations (cohorts
  of 5,000 to 20,000), the sandwich SE was calibrated without one (empirical SD / SE 0.89 to
  1.07) but, with a 50 km geographic environment, 1.4 to 1.8 times too small in the long IBD
  bands and 5 to 6 times too small in the 2 to 13 cM bands.  A delete-birth-region jackknife
  (63 regions; `region_blocks`, `grid_regions`) brought that down only to about 2 times.  Where
  such an environment is plausible, treat both SEs as lower bounds.  Otherwise the sandwich remains the
  recommended SE (se='sandwich' is the default and is unchanged).
* se='sandwich' (default): the Gaussian sandwich of `falconer.he.fit`: q_a = r'C_a r with
  C = [A_1..A_K, I], cov(q_a, q_b) = 2 tr(C_a W C_b W), W = P V P at the fitted V, and
  cov(estimates) = M^-1 cov(q) M^-T.  The traces come from n_probes Rademacher probes
  (default 200, fixed seed), or exactly (n_probes=0, dense, small n only).  The jackknife
  values are computed as well (`loo`, `cov_jackknife`), for combinations with other
  jackknifed fits.

The sandwich assumes a Gaussian phenotype; the jackknife (after the cross-block pair
correction) does not, but needs independent blocks.

Scale: O((K + 1)^2 (stored pairs + n c^2)) for the equations and their deletions (c the
covariate columns); the sandwich probes cost O(n_probes (K + 1)^2 (stored pairs + n c)).
Memory: everything is held in memory.  Per component, the stored pairs are merged into one
key array with a column of values, then held four times as symmetric CSR matrices (model,
model within blocks, test, test within blocks; two entries per pair, 12 bytes each), plus
the elementwise products formed one at a time.  Measured peak, inputs included: about 200
bytes per stored pair per component (K = 3, 0.5 to 2 million pairs, n = 20000), so about
80 GB for 10^8 pairs and K = 4.  Larger sets need chunking over pairs (not implemented).

Several phenotypes
------------------
y may be an (n, T) matrix whose columns share one missingness pattern (and so the individuals
used, the projection and the blocks).  Only the right-hand sides q, their block deletions and
var_y depend on the phenotype; M and its deletions DM are computed once, and the
delete-one-block systems are solved for all T right-hand sides together.  The sandwich's
covariance of q is quadratic in the fitted (b, var_e), so its probe products are computed once
for every pair of terms of W (`_sandwich_multi`: (2 (K + 1) + 1)(K + 1) products with the
matrices per probe, against 2 (K + 1) + K for one phenotype) from the same probes, and each
phenotype then takes a small contraction.  Every result equals the fit of its column alone to
rounding.  The exact sandwich (n_probes=0) is computed per phenotype.

Dense regressors
----------------
When the regressors store most pairs (IBD-length band matrices with background IBD in every
pair, a GRM), iterating over stored pairs is slow and memory-hungry (above).  The dense path
(`dense=`; by default chosen when all pairs are fitted, without exclude_within, exclude_pairs
or low_rank, n >= 500, and some component stores >= 10% of the pairs) holds each component as
a dense (n, n) array (a C-contiguous float64 array over every individual is used as given,
without a copy; sparse matrices and pair tables are densified) and computes the same equations
with BLAS:

* one pass over row strips of the matrices (the rows of one jackknife block, the columns in
  block order), in `n_threads` threads, gives for every pair of blocks (b, b') the Gram sums
  sum_{i in b, j in b'} K_a,ij K_k,ij and the phenotype sums sum_{i in b, j in b'} r_i K_a,ij r_j
  of every phenotype; M, its block deletions, q, its block deletions and the cross-block pair
  sums of the jackknife correction follow from these and from (n, c) products;
* the sandwich uses the same Rademacher probes as the sparse path, with the probe products
  done as BLAS calls threaded by the BLAS library: K + K (K + e) products per probe (e the
  components whose diagonal is not constant), against (2 (K + 1) + 1)(K + 1) sparse ones.

The dense path uses each matrix as given, the sparse path its upper triangle, so a matrix that
is symmetric only to the 1e-6 tolerance gives fits that differ at that level.  The results of
exactly symmetric inputs equal the sparse path's to rounding (about 1e-14 relative for the estimates, the
raw jackknife and the sandwich; the cross-block corrected jackknife amplifies rounding through
its eigenvalue floor, to about 1e-11 to 1e-8).  Cost: O(K^2 n^2 + K n^2 T) for the pass and
O(K^2 n^2 n_probes) for the sandwich; memory: the K matrices (8 n^2 bytes each), plus (K, T, B,
B) phenotype block sums and the probe products of a batch (at most about 2 GB).
`fit_pairs_models` fits several models on one phenotype set and shares the pass and the probe
products among the models' common matrices (the same array objects).

Helpers for IBD-length band (Deff) fits
---------------------------------------
* `band_matrices`: one relatedness matrix per segment-length band straight from a segment
  table (dense, sparse or pair tables; nested forms; the remainder below the first cut).
* `region_blocks`, `grid_regions`: jackknife blocks from region labels or a quantile grid of
  coordinates (Standard errors, the spatial warning).
* `predict_se`: the naive HE SE, Var(y) sqrt[(Xc'Xc)^-1], before any phenotype is fitted.

Low-rank parts of the unlisted pairs
------------------------------------
A filled RDR-IBD matrix gives a pair without IBD a value that depends on the two members'
coverages, U_i . V_x (`falconer.rdr_ibd_grm.AssembledR.low_rank`), not 0.  `low_rank=`
supplies it per component: the component is then the stored values on its stored pairs and
U_i . V_x (symmetrized: P Q' with P = [U, V], Q = [V, U] / 2) on every other pair i != x.  The
fit writes each model matrix as a sparse part (stored value minus the low-rank value on the
stored pairs, diagonal corrected) plus P Q', and each test matrix likewise; for a focal set
the low-rank test part is P Q' - (g P)(g Q)' (g: not focal), and the excluded pairs that have
a focal member (within an exclude_within label, or in exclude_pairs) are cancelled in the
sparse part.  The moment equations, their per-block deletions and the sandwich probes then
use sparse products and row-wise Kronecker products of the factors (`_moments_lr`), so they
are the dense fit's equations exactly (to rounding), without forming the unlisted pairs.  The
cost adds O(n (r_A + 3 c) r_K) per pair of components (r the ranks, c the covariates); with
exclude_within the pairs within labels are listed (at most 5e7), so pass large families' pairs
through exclude_pairs instead.  A zero or absent part runs the plain path unchanged.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from ._he_core import (jackknife_cov, make_logger, orthonormalize_covariates,
                       prep_covariates, resolve_blocks)
from .results import Result

__all__ = ['HEPairsResult', 'SparseGRMs', 'fit_pairs', 'fit_pairs_models', 'table_regressors',
           'group_matrix', 'sibling_matrix', 'band_matrices', 'band_name', 'region_blocks',
           'grid_regions', 'predict_se']

_EXACT_SANDWICH_MAX_N = 6000


def _sparse():
    import scipy.sparse as sp
    return sp


def _issparse(M):
    try:
        return _sparse().issparse(M)
    except ImportError:          # pragma: no cover
        return False


@dataclass
class HEPairsResult(Result):
    """The result of `fit_pairs`.

    table() estimates:
        var[<component>]    the coefficient of each regressor in the covariance model
        var_e               the error variance
        var_y               residual variance of the phenotype
    `var` / `var_se` / `cov` hold the K coefficients and var_e (the layout of he.HEResult);
    `estimates` / `estimates_cov` hold [var (K + 1), var_y]; `loo` their delete-one-block
    values (B, K + 2), corrected for the cross-block pairs (module docstring) so that
    cov_jackknife = jackknife_cov(loo); `loo_raw` / `cov_jackknife_raw` the values as solved and
    their plain jackknife covariance; `jackknife` the (B, K + 1) values of `var` from `loo` (as
    he.HEResult); M, q the moment equations (DM: the per-block parts of M; target_M, target_DM:
    fit_pairs(targets=))."""
    components: list
    covariates: list
    n: int
    n_pairs: int
    n_stored: int
    pair_set: str
    var: np.ndarray
    var_se: np.ndarray
    cov: np.ndarray
    var_y: float
    var_y_se: float
    se_method: str
    estimates: np.ndarray = None
    estimates_cov: np.ndarray = None
    cov_jackknife: np.ndarray = None
    cov_jackknife_raw: np.ndarray = None     # jackknife_cov(loo_raw): before the cross-block pair correction
    cov_sandwich: np.ndarray = None
    n_blocks: int = 0
    block_method: str = None
    loo: np.ndarray = field(default=None, repr=False)
    jackknife: np.ndarray = field(default=None, repr=False)
    loo_raw: np.ndarray = field(default=None, repr=False)        # the delete-one-block fits as solved
    se_probes: int = 0
    se_seed: int = None
    M: np.ndarray = field(default=None, repr=False)
    q: np.ndarray = field(default=None, repr=False)
    block: np.ndarray = field(default=None, repr=False)          # (n,) block of each individual used
    individuals: np.ndarray = field(default=None, repr=False)    # rows of the input used
    DM: np.ndarray = field(default=None, repr=False)             # (B, K + 1, K + 1) per-block parts of M
    target_names: list = field(default=None, repr=False)         # fit_pairs(targets=): their names,
    target_M: np.ndarray = field(default=None, repr=False)       # moments (K + 1, J)
    target_DM: np.ndarray = field(default=None, repr=False)      # and per-block parts (B, K + 1, J)

    _dict_exclude = ('loo', 'loo_raw', 'jackknife', 'block', 'individuals', 'M', 'q', 'DM', 'target_names',
                     'target_M', 'target_DM')

    @property
    def var_e(self):
        return float(self.var[-1])

    @property
    def var_e_se(self):
        return float(self.var_se[-1])

    def _params(self):
        K = len(self.components)
        for i, nm in enumerate(self.components):
            yield 'var', nm, (), self.var[i], self.var_se[i]
        yield 'var_e', None, (), self.var[K], self.var_se[K]
        yield 'var_y', None, (), self.var_y, self.var_y_se


class SparseGRMs(object):
    """A list of K symmetric (n, n) scipy.sparse relationship matrices with names, with the few
    methods `falconer.rdr.fit` uses (K, n, names, subset, symv).  `fit_pairs` accepts it as
    `regressors`."""

    def __init__(self, mats, names=None):
        sp = _sparse()
        self.mats = [sp.csr_matrix(M, dtype=np.float64) for M in mats]
        if not self.mats:
            raise ValueError('no matrices')
        n = self.mats[0].shape[0]
        for M in self.mats:
            if M.shape != (n, n):
                raise ValueError('every matrix must be (n, n) with the same n')
        self.n, self.K = n, len(self.mats)
        self.names = ['grm%d' % (k + 1) for k in range(self.K)] if names is None else [str(v) for v in names]
        if len(self.names) != self.K:
            raise ValueError('names must name each matrix')

    def subset(self, idx):
        idx = np.asarray(idx)
        return SparseGRMs([M[idx][:, idx] for M in self.mats], self.names)

    def symv(self, k, A):
        return np.asarray(self.mats[k] @ np.asarray(A, dtype=np.float64))


def table_regressors(i, x, columns):
    """{name: (i, x, values)} from one pair table: the row indices i, x (one row per unordered
    pair) and a mapping of column name to (n_pairs,) values (a dict, or a pandas DataFrame
    with the columns to use)."""
    i = np.asarray(i)
    x = np.asarray(x)
    return {str(k): (i, x, np.asarray(columns[k], dtype=np.float64)) for k in columns}


def group_matrix(labels, *, diag=1.0):
    """Sparse (n, n) indicator of pairs with the same label (diagonal `diag`; None / NaN /
    negative integer labels belong to no group): a sibship, household or mate-pair component."""
    sp = _sparse()
    lab = np.asarray(labels, dtype=object)
    n = len(lab)
    ok = np.array([not (v is None or (isinstance(v, float) and np.isnan(v))
                        or (isinstance(v, (int, np.integer)) and v < 0)) for v in lab], dtype=bool)
    rows, cols = [], []
    if ok.any():
        import pandas as pd
        code = pd.factorize(lab[ok])[0]
        idx = np.flatnonzero(ok)
        order = np.argsort(code, kind='stable')
        code_s, idx_s = code[order], idx[order]
        starts = np.flatnonzero(np.r_[True, code_s[1:] != code_s[:-1]])
        ends = np.r_[starts[1:], len(code_s)]
        for a, b in zip(starts, ends):
            if b - a < 2:
                continue
            m = idx_s[a:b]
            r_, c_ = np.meshgrid(m, m, indexing='ij')
            off = r_ != c_
            rows.append(r_[off])
            cols.append(c_[off])
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    M = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    if diag:
        M = M + float(diag) * sp.identity(n, format='csr')
    return M


def sibling_matrix(mother, father, *, diag=1.0):
    """Sparse (n, n) indicator of full siblings (the same two known parents), diagonal `diag`.
    mother, father: (n,) parent labels (row indices, IDs, ...; None / NaN / negative = unknown)."""
    mo = np.asarray(mother, dtype=object)
    fa = np.asarray(father, dtype=object)

    def known(v):
        return not (v is None or (isinstance(v, float) and np.isnan(v))
                    or (isinstance(v, (int, np.integer)) and v < 0))
    lab = np.array([(str(a), str(b)) if known(a) and known(b) else None for a, b in zip(mo, fa)],
                   dtype=object)
    lab = np.array([None if v is None else '%s|%s' % v for v in lab], dtype=object)
    return group_matrix(lab, diag=diag)


def band_name(lo, hi):
    """The name of the IBD-length band [lo, hi) cM: 'b2_5', or 'b100' for [100, inf)."""
    return 'b%g' % lo + ('' if not np.isfinite(hi) else '_%g' % hi)


def band_matrices(i, x, length, edges, n, *, genome_length=None, scale=None, form='dense',
                  cumulative=False, remainder=None, out=None):
    """Relatedness matrices by IBD segment length, straight from a segment table.

    i, x        (S,) row indices of the two members of each segment's pair (i != x, any order;
                a pair may have many segments, for example one per pair of haplotypes)
    length      (S,) segment lengths (cM)
    edges       ascending cut points [e_0, e_1, ..., e_m]: bands [e_0, e_1), ..., [e_m, inf).
                Segments shorter than e_0 are left out (see remainder)
    n           number of individuals (rows of the matrices)
    genome_length
                total length L of the genome (cM): a segment adds length / (2 L) to its pair, so
                the bands sum to the IBD share (1/2 for full siblings on average, summing the
                segments of the 4 pairs of haplotypes).  Or give `scale` (value = length * scale)
    form        'dense' ((n, n) arrays), 'sparse' (scipy CSR) or 'table' ((i, x, values) pair
                tables, one row per pair with i < x); all are regressors fit_pairs takes
    cumulative  False: the bands; True: the nested forms, band [e_k, inf) for every k (named
                'ge<e_k>'), K_{>=e_k} = sum of the bands from e_k up
    remainder   an (n, n) matrix of relatedness from IBD of every length (K_all; its diagonal is
                ignored): adds the band below e_0, K_all - sum of the bands (named
                band_name(0, e_0)), so that nothing is left out (form 'dense' only)
    out         a dict returned by an earlier call (same edges, form 'dense' or 'sparse'): the
                segments are added to it, so a large table can be passed in chunks (give
                remainder with the last chunk only)

    Returns {name: matrix}, longest band first, names from band_name ('b100', 'b35_100', ...).
    The diagonals are 0 (fit_pairs then takes them as 0; var_e holds the self terms).

    Cost O(S) plus the matrices (8 n^2 bytes each for 'dense'; at n = 20,000 that is 3.2 GB a
    band, so prefer 'sparse' or 'table' for the long bands, which few pairs carry)."""
    sp = _sparse()
    i = np.asarray(i).reshape(-1)
    x = np.asarray(x).reshape(-1)
    ln = np.asarray(length, dtype=np.float64).reshape(-1)
    if not (len(i) == len(x) == len(ln)):
        raise ValueError('i, x and length must have the same length')
    if len(i) and (i.dtype.kind not in 'iu' or x.dtype.kind not in 'iu'):
        if not (np.all(np.mod(i, 1) == 0) and np.all(np.mod(x, 1) == 0)):
            raise ValueError('i and x must be integer row indices')
    i, x = i.astype(np.int64), x.astype(np.int64)
    n = int(n)
    if len(i) and (min(i.min(), x.min()) < 0 or max(i.max(), x.max()) >= n):
        raise ValueError('row indices must lie in [0, %d)' % n)
    if np.any(i == x):
        raise ValueError('a segment joins two distinct people (i == x found)')
    if not np.all(np.isfinite(ln)) or np.any(ln < 0):
        raise ValueError('segment lengths must be finite and non-negative')
    e = np.asarray(edges, dtype=np.float64).reshape(-1)
    if e.size == 0 or np.any(np.diff(e) <= 0) or not np.all(np.isfinite(e)) or e[0] < 0:
        raise ValueError('edges must be finite, non-negative and strictly ascending')
    if (genome_length is None) == (scale is None):
        raise ValueError('give genome_length (values are IBD shares) or scale, not both')
    sc = float(scale) if scale is not None else 1.0 / (2.0 * float(genome_length))
    if form not in ('dense', 'sparse', 'table'):
        raise ValueError("form must be 'dense', 'sparse' or 'table', got %r" % (form,))
    if remainder is not None and form != 'dense':
        raise ValueError("remainder needs form='dense'")
    if out is not None and form == 'table':
        raise ValueError("out (adding chunks) needs form 'dense' or 'sparse'")
    hi = np.r_[e[1:], np.inf]
    order = np.argsort(-e, kind='stable')                   # longest first
    names = [('ge%g' % e[k]) if cumulative else band_name(e[k], hi[k]) for k in order]
    band = np.searchsorted(e, ln, side='right') - 1         # -1: below e_0
    r_, c_ = np.minimum(i, x), np.maximum(i, x)
    res = {} if out is None else out
    if out is not None and set(out) - {band_name(0, e[0])} != set(names):
        raise ValueError('out does not hold the bands of these edges')
    for k, nm in zip(order, names):
        sel = band >= k if cumulative else band == k
        rr, cc, vv = r_[sel], c_[sel], ln[sel] * sc
        if form == 'table':
            key = rr * n + cc
            uk, inv = np.unique(key, return_inverse=True)
            res[nm] = (uk // n, uk % n, np.bincount(inv.reshape(-1), weights=vv, minlength=len(uk)))
        elif form == 'sparse':
            M = sp.coo_matrix((np.r_[vv, vv], (np.r_[rr, cc], np.r_[cc, rr])), shape=(n, n)).tocsr()
            M.sum_duplicates()
            res[nm] = M if nm not in res else (res[nm] + M).tocsr()
        else:
            M = res.get(nm)
            if M is None:
                M = res[nm] = np.zeros((n, n))
            flat = M.reshape(-1)
            np.add.at(flat, rr * n + cc, vv)
            np.add.at(flat, cc * n + rr, vv)
    if remainder is not None:
        K = np.asarray(remainder, dtype=np.float64)
        if K.shape != (n, n):
            raise ValueError('remainder must be (%d, %d)' % (n, n))
        rem = K.copy()
        np.fill_diagonal(rem, 0.0)
        if cumulative:
            rem -= res[names[-1]]                           # K_{>= e_0}
        else:
            for nm in names:
                rem -= res[nm]
        res[band_name(0, e[0])] = rem
    return res


def grid_regions(u, v, *, n_u=10, n_v=10):
    """Regions as the cells of a quantile grid of two coordinates (for example birth easting
    and northing): u cut at its n_u quantiles, v at its n_v quantiles; (n,) integer cell labels
    u_cell * n_v + v_cell, -1 where a coordinate is missing.  Only occupied cells occur, so
    region_blocks gives one block per occupied cell (Deff runs: a 10 x 10 grid, 63 occupied)."""
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if u.shape != v.shape:
        raise ValueError('u and v must have the same length')
    ok = np.isfinite(u) & np.isfinite(v)
    out = np.full(len(u), -1, dtype=np.int64)
    if not ok.any():
        return out

    def cells(z, k):
        q = np.quantile(z, np.linspace(0, 1, int(k) + 1)[1:-1])
        return np.searchsorted(q, z, side='right')
    out[ok] = cells(u[ok], n_u) * int(n_v) + cells(v[ok], n_v)
    return out


def region_blocks(regions, *, groups=None, n_blocks=None, method='balanced'):
    """Jackknife blocks from region labels (for example birth regions), for
    `fit_pairs(..., blocks=region_blocks(region), n_blocks=None)` (or blocks= of sibreg / relreg
    fits).  Pass n_blocks=None with them: given blocks are otherwise padded with empty blocks up
    to n_blocks (default 100), and the jackknife then counts those as blocks.

    Why: the default blocks (whole families, hashed) are independent only if phenotypes of
    people in different families are; a spatially structured environment correlates them, and
    then both the family-block jackknife and the sandwich understate the uncertainty (module
    docstring, Standard errors).  Deleting whole regions keeps the spatial correlation within
    the blocks.  In Deff runs (cohort 20,000, a 50 km field) it cut the understatement of the
    single-trait SD from about 8 times (family blocks) to about 2 times (63 birth regions);
    with birth-region fixed effects as covariates, the region jackknife was conservative (0.7
    to 0.95).  Treat it as a lower bound where finer structure than the regions is plausible.

    regions     (n,) region labels; None, NaN or a negative integer = unknown (these people
                form one block of their own, after the regions)
    groups      optional (n,) family labels: each family is placed whole in the block of its
                most common known region (ties: the region seen first), so a family is never
                split across blocks (needed by exclude_within, and keeps relatives together);
                a family with no known region is in the unknown block
    n_blocks    None: one block per region.  Otherwise at most n_blocks blocks: the regions are
                merged, by method
    method      'balanced' (default): largest region first into the block with the fewest
                people so far (blocks of nearly equal size; deterministic); 'hash': crc32 of the
                region label mod n_blocks (relreg.assign_blocks), so the same region falls in
                the same block in every subset and fit
    Returns an (n,) int64 block per individual: the occupied blocks numbered 0, 1, ... (none
    empty), the unknown block last; with 'hash', the hashed numbers (some may be empty)."""
    import pandas as pd
    lab = np.asarray(regions, dtype=object).reshape(-1)
    n = len(lab)
    miss = np.array([v is None or (isinstance(v, float) and np.isnan(v))
                     or (isinstance(v, (int, np.integer)) and v < 0) for v in lab], dtype=bool)
    code = np.full(n, -1, dtype=np.int64)
    uniq = np.zeros(0, dtype=object)
    if (~miss).any():
        c_, uniq = pd.factorize(lab[~miss])
        code[~miss] = c_
    R = len(uniq)
    if groups is not None:
        g = np.asarray(groups, dtype=object).reshape(-1)
        if g.shape != (n,):
            raise ValueError('groups must have one label per individual (%d)' % n)
        gc, _ = pd.factorize(g, use_na_sentinel=False)
        G = int(gc.max()) + 1 if n else 0
        known = code >= 0
        best = np.full(G, -1, dtype=np.int64)
        if known.any():
            key = gc[known] * max(R, 1) + code[known]
            uk, cnt = np.unique(key, return_counts=True)
            kg, kr = uk // max(R, 1), uk % max(R, 1)
            first = np.full(len(uk), n, dtype=np.int64)    # first appearance, for ties
            pos = np.flatnonzero(known)
            idx = np.searchsorted(uk, key)
            np.minimum.at(first, idx, pos)
            order = np.lexsort((first, -cnt, kg))
            top = np.r_[True, kg[order][1:] != kg[order][:-1]]
            best[kg[order][top]] = kr[order][top]
        code = best[gc]
    if n_blocks is None:
        blk = code.copy()
        B = R
    else:
        nb = int(n_blocks)
        if nb < 2:
            raise ValueError('n_blocks must be at least 2')
        if method == 'hash':
            from .relreg import assign_blocks
            rb = assign_blocks(np.array([str(u) for u in uniq], dtype=object), n_blocks=nb,
                               method='hash') if R else np.zeros(0, dtype=np.int64)
            B = nb
        elif method == 'balanced':
            size = np.bincount(code[code >= 0], minlength=R)
            B = min(nb, R)
            rb = np.zeros(R, dtype=np.int64)
            load = np.zeros(max(B, 1))
            for r in np.lexsort((np.arange(R), -size)):
                k = int(np.argmin(load))
                rb[r] = k
                load[k] += size[r]
        else:
            raise ValueError("method must be 'balanced' or 'hash', got %r" % (method,))
        blk = np.where(code >= 0, rb[np.maximum(code, 0)] if R else 0, -1)
    unknown = blk < 0
    if method != 'hash' or n_blocks is None:          # number the occupied blocks 0, 1, ...
        occ = np.unique(blk[~unknown])
        blk[~unknown] = np.searchsorted(occ, blk[~unknown])
        B = len(occ)
    if unknown.any():
        blk[unknown] = B
    if len(np.unique(blk)) < 2:
        raise ValueError('the jackknife needs at least two blocks (regions)')
    return blk.astype(np.int64)


def predict_se(regressors, *, var_y=1.0, names=None, n=None):
    """The naive Haseman-Elston standard errors of the regressors' coefficients, before any
    phenotype is fitted: a cheap power and interval tool.

        SE_k = Var(y) sqrt([(Xc'Xc)^-1]_kk),

    Xc the (n (n - 1) / 2, K) matrix of the regressors' values over all pairs i < j, centered
    (the intercept).  This is the ordinary least-squares SE of the pair products y_i y_j
    regressed on the pair values, with Var(y_i y_j) = Var(y)^2 (weakly related pairs); it
    ignores the correlation of pairs that share a person and the covariance the fitted
    components add.  So it holds when many weakly related pairs carry the information and
    fails under spatial structure.  In Deff runs on ukb_like (IBD-length bands, cohorts 5,000 to
    20,000, model bands_callable) the single-trait SD over phenotypes was 0.94 to 1.24 times
    this prediction in every scenario but geography, where the SD did not shrink with n and the
    prediction understated it many times.

    regressors  as fit_pairs takes them (dense or sparse matrices, pair tables, a SparseGRMs);
                diagonals are not used
    var_y       the phenotype variance (a number, or an array of them: SEs for each)
    names       component names, as in fit_pairs
    n           number of individuals; default the matrices' size (required for pair tables
                alone)
    Returns a dict: names, se ((K,), or (len(var_y), K)), cov (Var(y)^2 (Xc'Xc)^-1, or a stack),
    xtx (Xc'Xc), mean (the regressors' means over pairs) and n_pairs.

    Cost: one pass over the stored pairs (sparse inputs and tables) or over row strips of the
    matrices (any dense input: O(K^2 n^2) by BLAS)."""
    items = _components(regressors, names)
    comps = [nm for nm, _ in items]
    K = len(comps)
    if n is None:
        for _, spec in items:
            if not _is_triple(spec):
                n = np.shape(spec)[0]
                break
        else:
            raise ValueError('give n (pair tables do not say how many individuals there are)')
    n = int(n)
    N = n * (n - 1) / 2.0
    if N < K + 1:
        raise ValueError('too few pairs for %d regressors' % K)
    if any(isinstance(spec, np.ndarray) and spec.ndim == 2 for _, spec in items):
        mats = [_dense_matrix(spec, nm, n, np.arange(n), np.zeros(n) if _is_triple(spec) else None)[0]
                for nm, spec in items]
        S1 = np.zeros(K)
        S2 = np.zeros((K, K))
        step = max(1, (1 << 26) // max(8 * K * n, 1))
        for r0 in range(0, n, step):
            r1 = min(n, r0 + step)
            Xr = np.stack([Mx[r0:r1] for Mx in mats]).reshape(K, -1)
            S2 += Xr @ Xr.T
            S1 += Xr.sum(axis=1)
        dg = np.column_stack([np.diag(Mx) for Mx in mats])
        S2 = (S2 - dg.T @ dg) / 2.0
        S1 = (S1 - dg.sum(axis=0)) / 2.0
    else:
        keys_l, vals_l, comp_l = [], [], []
        for k, (nm, spec) in enumerate(items):
            r_, c_, v_, _ = _upper(spec, n, nm)
            keys_l.append(r_ * n + c_)
            vals_l.append(v_)
            comp_l.append(np.full(len(r_), k, dtype=np.int64))
        uk, inv = np.unique(np.concatenate(keys_l), return_inverse=True)
        V = np.zeros((len(uk), K))
        np.add.at(V, (inv.reshape(-1), np.concatenate(comp_l)), np.concatenate(vals_l))
        S1 = V.sum(axis=0)
        S2 = V.T @ V
    mean = S1 / N
    xtx = S2 - np.outer(S1, S1) / N
    try:
        inv_ = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        raise ValueError('the regressors are collinear over the pairs')
    vy = np.asarray(var_y, dtype=np.float64)
    base = np.sqrt(np.maximum(np.diag(inv_), 0.0))
    se = vy[..., None] * base
    cov = (vy[..., None, None] ** 2) * inv_
    return dict(names=comps, se=se, cov=cov, xtx=xtx, mean=mean, n_pairs=int(N))


# ---------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------

def _is_triple(v):
    return (isinstance(v, (tuple, list)) and len(v) == 3 and np.ndim(v[0]) == 1 and np.ndim(v[1]) == 1
            and not _issparse(v[0]))


def _components(regressors, names):
    """[(name, spec)], spec a matrix (dense / sparse) or a triple (i, x, values)."""
    if isinstance(regressors, SparseGRMs):
        items = list(zip(regressors.names, regressors.mats))
        if names is not None:
            items = [(str(nm), m) for nm, (_, m) in zip(names, items)]
    elif isinstance(regressors, dict):
        items = [(str(k), v) for k, v in regressors.items()]
    elif _is_triple(regressors):
        items = [('x1', regressors)]
    elif _issparse(regressors) or (isinstance(regressors, np.ndarray) and regressors.ndim == 2):
        items = [('grm1', regressors)]
    else:
        items = [('grm%d' % (k + 1), v) for k, v in enumerate(regressors)]
    if names is not None:
        names = [str(v) for v in names]
        if len(names) != len(items):
            raise ValueError('names must name each regressor (%d), got %d' % (len(items), len(names)))
        items = [(nm, v) for nm, (_, v) in zip(names, items)]
    if not items:
        raise ValueError('no regressors')
    if len({nm for nm, _ in items}) != len(items):
        raise ValueError('the regressor names must be distinct: %s' % [nm for nm, _ in items])
    return items


def _upper(spec, n, name):
    """(row, col, val, diag or None) of one component: row < col, unique pairs, nonzero."""
    sp = _sparse()
    if _is_triple(spec):
        i = np.asarray(spec[0])
        x = np.asarray(spec[1])
        v = np.asarray(spec[2], dtype=np.float64).reshape(-1)
        if not (len(i) == len(x) == len(v)):
            raise ValueError('%s: i, x and values must have the same length' % name)
        if i.dtype.kind not in 'iu' or x.dtype.kind not in 'iu':
            if len(i) and not (np.all(np.equal(np.mod(i, 1), 0)) and np.all(np.equal(np.mod(x, 1), 0))):
                raise ValueError('%s: i and x must be integer row indices' % name)
            i, x = i.astype(np.int64), x.astype(np.int64)
        if len(i) and (min(i.min(), x.min()) < 0 or max(i.max(), x.max()) >= n):
            raise ValueError('%s: row indices must lie in [0, %d)' % (name, n))
        if np.any(i == x):
            raise ValueError('%s: a pair table lists pairs of distinct people (i == x found)' % name)
        if not np.all(np.isfinite(v)):
            raise ValueError('%s: values must be finite (0 for no value)' % name)
        r, c = np.minimum(i, x).astype(np.int64), np.maximum(i, x).astype(np.int64)
        key = r * n + c
        if len(np.unique(key)) < len(key):
            raise ValueError('%s: a pair is listed twice (list each unordered pair once)' % name)
        return r, c, v, None
    M = spec
    if _issparse(M):
        M = sp.csr_matrix(M, dtype=np.float64)
    else:
        M = np.asarray(M, dtype=np.float64)
        if M.ndim != 2:
            raise ValueError('%s: a matrix must be (n, n)' % name)
    if M.shape != (n, n):
        raise ValueError('%s: the matrix must be (%d, %d), got %s' % (name, n, n, M.shape))
    if _issparse(M):
        D = M - M.T
        scale = abs(M).max() if M.nnz else 0.0
        if D.nnz and abs(D).max() > 1e-6 * max(scale, 1e-300):
            raise ValueError('%s: the matrix is not symmetric' % name)
        d = np.asarray(M.diagonal(), dtype=np.float64)
        U = sp.triu(M, k=1).tocoo()
        U.sum_duplicates()
        keep = U.data != 0
        return U.row[keep].astype(np.int64), U.col[keep].astype(np.int64), U.data[keep], d
    if not np.all(np.isfinite(M)):
        raise ValueError('%s: the matrix must be finite' % name)
    if np.abs(M - M.T).max() > 1e-6 * max(np.abs(M).max(), 1e-300):
        raise ValueError('%s: the matrix is not symmetric' % name)
    r, c = np.triu_indices(n, k=1)
    v = M[r, c]
    keep = v != 0
    return r[keep].astype(np.int64), c[keep].astype(np.int64), v[keep], np.diag(M).copy()


def _diag_arg(diag, names, n):
    """{name: (n,) diagonal or None} from the diag= argument."""
    out = {nm: None for nm in names}
    if diag is None:
        return out
    if isinstance(diag, dict):
        items = diag.items()
    elif isinstance(diag, (list, tuple)):
        if len(diag) != len(names):
            raise ValueError('diag as a list needs one entry per regressor (%d)' % len(names))
        items = zip(names, diag)
    else:                                   # a number or an (n,) array for every regressor
        items = [(nm, diag) for nm in names]
    for nm, v in items:
        nm = str(nm)
        if nm not in out:
            raise ValueError('diag names an unknown regressor %r' % nm)
        if v is None:
            continue
        a = np.asarray(v, dtype=np.float64)
        out[nm] = np.full(n, float(a)) if a.ndim == 0 else a.reshape(-1)
        if out[nm].shape != (n,):
            raise ValueError('diag[%s] must be a number or one value per individual (%d)' % (nm, n))
    return out


def _labels_codes(labels, n, what):
    import pandas as pd
    lab = np.asarray(labels)
    if lab.shape != (n,):
        raise ValueError('%s must have one label per individual (%d), got shape %s' % (what, n, lab.shape))
    obj = lab.astype(object)
    miss = np.array([v is None or (isinstance(v, float) and np.isnan(v)) for v in obj], dtype=bool)
    code = np.full(n, -1, dtype=np.int64)
    if (~miss).any():
        code[~miss] = pd.factorize(obj[~miss])[0]
    top = int(code.max()) + 1 if n else 0
    code[miss] = top + np.arange(int(miss.sum()))          # a missing label: a group of its own
    return code, miss


# ---------------------------------------------------------------------------------------------
# the fit
# ---------------------------------------------------------------------------------------------

def fit_pairs(regressors, y, X=None, *, pairs=None, exclude_within=None, exclude_pairs=None,
              low_rank=None, names=None, grm_names=None,
              diag=None, groups=None, blocks=None, n_blocks=100, se='sandwich', n_probes=200, seed=0,
              add_intercept=True, covariate_names=None, log=None, n_threads=None, dense=None,
              targets=None, target_low_rank=None, target_diag=None):
    """Haseman-Elston regression of residualized phenotype products on pair-level regressors,
    over a set of pairs.  Returns an HEPairsResult (see the module docstring).

    regressors  a list or dict {name: spec} of K components; a spec is a symmetric (n, n)
                matrix (dense or scipy.sparse; unstored entries are 0) or a pair table
                (i, x, values) (one row per unordered pair; unlisted pairs are 0); or a
                SparseGRMs.  `table_regressors(i, x, columns)` builds the dict of a pair table
    y           (n,) phenotype, or (n, T) several phenotypes with one missingness pattern (a
                row observed in every column or in none); NaN = missing.  With (n, T) the
                result is a list of T HEPairsResult, each equal (to rounding) to the fit of
                that column alone: the moment matrices, their block deletions and the
                sandwich's probe products are computed once (module docstring, Several
                phenotypes)
    X           (n, c) covariates or None (an intercept is added unless add_intercept=False)
    pairs       None (all pairs), a boolean (n,) focal mask (pairs with at least one focal
                member), 'listed' (the pairs some regressor stores) or (i, x) (an explicit
                list of pairs)
    exclude_within
                (n,) labels: pairs whose members share a label are left out of the set
    exclude_pairs
                (i, x) row indices: these pairs are left out of the set (for example the pairs
                related inside a traced window, by RDR-IBD's pair-level window share)
    low_rank    {name: (U, V)} or a list per component (None for none): the value of every
                pair i != x that the component does not store is U[i] @ V[x] (both (n, r);
                symmetrized); solved exactly without materializing those pairs (module notes).
                A third entry (i, x) lists pairs the component stores even where its value is
                0 (a sparse matrix drops explicit zeros), as
                `falconer.rdr_ibd_grm.AssembledR.rdr_inputs` gives.  Pair sets None or focal
    names       names of the components (grm_names is an alias, as in he.fit)
    diag        a pair table's self-value, for var_e: a number, (n,), a list per component or
                {name: value}; a matrix uses its own diagonal
    groups      (n,) jackknife units (families); default exclude_within's labels, else each
                individual
    blocks      'hash' (default with groups: relreg.assign_blocks, aligned with sibreg /
                relreg fits on the same labels), 'contiguous' (default without groups), or an
                integer block per individual
    n_blocks    jackknife blocks (hash: the modulus; contiguous: at most this many)
    se          'sandwich' (default; Gaussian) or 'jackknife'; the delete-one-block values are
                computed either way (result.loo, cov_jackknife)
    n_probes, seed
                probes of the sandwich (0: exact, dense, n <= 6000)
    log         callable for the progress lines
    n_threads   threads of the dense path (its row pass in Python threads, its sandwich in
                BLAS threads); default all the CPUs available to the process
    dense       None (default, 'auto'), True or False: the dense BLAS path (module docstring,
                Dense regressors), equal to the sparse path to rounding.  'auto' takes it for
                all pairs without exclusions or low-rank parts, n >= 500 and a component storing
                >= 10% of the pairs; True forces it (an error where it does not apply)
    targets     {name: spec} covariances that are not fitted (sparse path only): for each, the
                moments tr(P A_a P S) of every test matrix A_a (and A = I) against it, with the
                fit's set, projection and blocks, are returned as result.target_M (K + 1, J) and
                their per-block contributions result.target_DM (B, K + 1, J), so that
                M^-1 target_M is what the fit's coefficients converge to when the covariance is
                S (`falconer.rdr_ibd.fit_classes` builds its class map this way).  A spec is a
                pair table, a sparse matrix (with target_low_rank {name: (U, V[, (i, x)])} and
                target_diag as for the regressors) or a dense (n, n) ndarray (as given, its own
                diagonal)

    Individuals with a missing phenotype, covariate, focal flag or label are dropped with
    their pairs; result.individuals gives the rows used."""
    t_start = time.time()
    msgs, say = make_logger(log)

    sp = _sparse()
    if se not in ('jackknife', 'sandwich'):
        raise ValueError("se must be 'jackknife' or 'sandwich', got %r" % (se,))
    if names is not None and grm_names is not None:
        raise ValueError('give names or grm_names, not both')
    names = grm_names if names is None else names
    y = np.asarray(y, dtype=np.float64)
    multi = y.ndim == 2
    if y.ndim not in (1, 2):
        raise ValueError('y must be (n,) or (n, T), got shape %s' % (y.shape,))
    Y = y if multi else y[:, None]
    T = Y.shape[1]
    if T == 0:
        raise ValueError('y has no phenotype column')
    fin = np.isfinite(Y)
    if multi and not np.all(fin == fin[:, :1]):
        raise ValueError('the phenotypes of y (n, T) must share one missingness pattern (a row is '
                         'observed in every column or in none); fit groups of columns with the same '
                         'pattern separately')
    n_all = Y.shape[0]
    items = _components(regressors, names)
    comps = [nm for nm, _ in items]
    K = len(comps)
    if targets:
        if dense is True:
            raise ValueError('dense=True: targets need the sparse path')
        dense = False
    if _dense_choice(dense, items, n_all, pairs, exclude_within, exclude_pairs, low_rank):
        return _fit_dense([('model', items)], y, X, diag=diag, groups=groups, blocks=blocks,
                          n_blocks=n_blocks, se=se, n_probes=n_probes, seed=seed,
                          add_intercept=add_intercept, covariate_names=covariate_names, log=log,
                          n_threads=n_threads)['model']

    # covariates
    Xm, cnames = prep_covariates(n_all, X, add_intercept, covariate_names, require_nonempty=False)
    ok = fin[:, 0] & np.all(np.isfinite(Xm), axis=1)

    # the set of pairs
    focal = None
    listed = None
    if pairs is None:
        mode = 'all'
    elif isinstance(pairs, str):
        if pairs != 'listed':
            raise ValueError("pairs must be None, a focal mask, 'listed' or (i, x), got %r" % (pairs,))
        mode = 'listed'
    elif isinstance(pairs, (tuple, list)) and len(pairs) == 2:
        mode = 'explicit'
        pi_, px_ = np.asarray(pairs[0]).astype(np.int64), np.asarray(pairs[1]).astype(np.int64)
        if pi_.shape != px_.shape or pi_.ndim != 1:
            raise ValueError('pairs=(i, x) needs two 1-D arrays of the same length')
        if np.any(pi_ == px_):
            raise ValueError('pairs lists a pair of a person with herself')
        listed = (np.minimum(pi_, px_), np.maximum(pi_, px_))
    else:
        f = np.asarray(pairs)
        if f.shape != (n_all,):
            raise ValueError('a focal mask must have one entry per individual (%d), got shape %s' % (n_all, f.shape))
        if f.dtype.kind == 'f':
            ok &= np.isfinite(f)
            f = np.where(np.isfinite(f), f, 0) != 0
        focal = f.astype(bool)
        mode = 'focal'
    lab_code = None
    if exclude_within is not None:
        lab_code, lab_miss = _labels_codes(exclude_within, n_all, 'exclude_within')
    if groups is None and exclude_within is not None:
        groups = exclude_within
    if groups is not None:
        garr = np.asarray(groups)
        if garr.shape != (n_all,):
            raise ValueError('groups must have one label per individual (%d), got shape %s' % (n_all, garr.shape))
        if garr.dtype.kind == 'f':
            ok &= np.isfinite(garr)
    used = np.flatnonzero(ok)
    n = len(used)
    if n < n_all:
        say('%d of %d individuals have the phenotype and every covariate observed' % (n, n_all))
    if n < 10:
        raise ValueError('there are <10 individuals in analysis.')
    newidx = np.full(n_all, -1, dtype=np.int64)
    newidx[used] = np.arange(n)
    lr, lr_listed = _low_rank_arg(low_rank, comps, n_all)
    has_lr = any(v is not None for v in lr.values())
    if has_lr and mode not in ('all', 'focal'):
        raise ValueError("low_rank needs pairs=None or a focal mask (the unlisted pairs are in the set)")
    lr = {nm: (None if v is None else (v[0][used], v[1][used])) for nm, v in lr.items()}
    ex_keys = None
    if exclude_pairs is not None:
        ei_, ex_ = (np.asarray(v).astype(np.int64).reshape(-1) for v in exclude_pairs)
        if ei_.shape != ex_.shape:
            raise ValueError('exclude_pairs=(i, x) needs two arrays of the same length')
        a, b = newidx[ei_], newidx[ex_]
        keep = (a >= 0) & (b >= 0) & (a != b)
        ex_keys = np.unique(np.minimum(a, b)[keep] * n + np.maximum(a, b)[keep])

    # stored pairs of every component, merged
    rows_l, cols_l, vals_l, comp_l = [], [], [], []
    dg = {}
    for k, (nm, spec) in enumerate(items):
        r_, c_, v_, d_ = _upper(spec, n_all, nm)
        dg[nm] = d_
        a, b = newidx[r_], newidx[c_]
        keep = (a >= 0) & (b >= 0)
        rows_l.append(a[keep])
        cols_l.append(b[keep])
        vals_l.append(v_[keep])
        comp_l.append(np.full(int(keep.sum()), k, dtype=np.int64))
        if has_lr and lr[nm] is not None and lr_listed[nm] is not None:   # stored zeros
            la, lb = newidx[lr_listed[nm][0]], newidx[lr_listed[nm][1]]
            keep = (la >= 0) & (lb >= 0) & (la != lb)
            rows_l.append(la[keep])
            cols_l.append(lb[keep])
            vals_l.append(np.zeros(int(keep.sum())))
            comp_l.append(np.full(int(keep.sum()), k, dtype=np.int64))
    darg = _diag_arg(diag, comps, n_all)
    for nm in comps:
        if dg[nm] is None:
            dg[nm] = darg[nm]
        elif darg[nm] is not None:
            raise ValueError('diag given for %s, a matrix with its own diagonal' % nm)
    rr = np.concatenate(rows_l)
    cc = np.concatenate(cols_l)
    a_, b_ = np.minimum(rr, cc), np.maximum(rr, cc)
    keys = a_ * n + b_
    ukeys, inv = np.unique(keys, return_inverse=True)
    V = np.zeros((len(ukeys), K))
    inv = inv.reshape(-1)
    comp_all = np.concatenate(comp_l)
    np.add.at(V, (inv, comp_all), np.concatenate(vals_l))
    pr, pc = ukeys // n, ukeys % n
    n_stored_all = len(ukeys)
    if has_lr:
        # the sparse part holds (stored value - low-rank value) on the pairs a component stores,
        # so that sparse part + low-rank part is the component on every pair (module notes)
        stored = np.zeros((len(ukeys), K), dtype=bool)
        stored[inv, comp_all] = True
        for k, nm in enumerate(comps):
            if lr[nm] is not None:
                V[:, k] -= np.where(stored[:, k], _rowdot(lr[nm][0][pr], lr[nm][1][pc]), 0.0)

    # restrict to the set
    if mode == 'focal':
        fo = focal[used]
        in_set = fo[pr] | fo[pc]
    elif mode == 'explicit':
        a, b = newidx[listed[0]], newidx[listed[1]]
        keep = (a >= 0) & (b >= 0)
        skeys = np.unique(a[keep] * n + b[keep])
        pos = np.searchsorted(skeys, ukeys)
        pos = np.minimum(pos, max(len(skeys) - 1, 0))
        hit = (skeys[pos] == ukeys) if len(skeys) else np.zeros(len(ukeys), dtype=bool)
        Vs = np.zeros((len(skeys), K))
        Vs[pos[hit]] = V[hit]
        Vmodel, prm, pcm = V, pr, pc               # the model keeps every stored pair
        V, pr, pc, ukeys = Vs, skeys // n, skeys % n, skeys
        in_set = np.ones(len(skeys), dtype=bool)
    else:
        in_set = np.ones(len(ukeys), dtype=bool)
    if mode != 'explicit':
        Vmodel, prm, pcm = V, pr, pc
    if lab_code is not None:
        lc = lab_code[used]
        in_set &= lc[pr] != lc[pc]
    if ex_keys is not None and len(ex_keys):
        in_set &= ~np.isin(ukeys, ex_keys)
    Vt, ti, tj = V[in_set], pr[in_set], pc[in_set]
    gfoc = None if mode != 'focal' else ~focal[used]
    if mode == 'all':
        gfoc = np.zeros(n, dtype=bool)

    # residuals
    Qm, cnames = orthonormalize_covariates(Xm[used], cnames, say)
    Yu = Y[used]
    R = Yu - Qm @ (Qm.T @ Yu) if Qm.shape[1] else Yu.copy()
    c_cols = Qm.shape[1]

    # blocks
    gsub = None if groups is None else np.asarray(groups)[used]
    bsub = blocks
    if blocks is not None and not isinstance(blocks, str) and np.shape(blocks) == (n_all,):
        bsub = np.asarray(blocks)[used]
    block, B, bmethod = resolve_blocks(n, gsub, bsub, n_blocks)
    if lab_code is not None:
        lc = lab_code[used]
        nl = int(lc.max()) + 1
        lb = np.full(nl, -1, dtype=np.int64)
        lb[lc] = block
        if np.any(lb[lc] != block):
            raise ValueError('exclude_within: every label must lie in one jackknife block '
                             '(use the labels, or coarser units, as groups)')

    # model matrices (every stored pair, with the diagonal) and test matrices (the set's pairs)
    dvec = [np.zeros(n) if dg[nm] is None else np.asarray(dg[nm], dtype=np.float64)[used] for nm in comps]
    nodiag = [nm for nm in comps if dg[nm] is None]
    if nodiag:
        say('no diagonal for %s: taken as 0 (var_e then holds their self terms; pass diag=)' % ', '.join(nodiag))
    same_m = block[prm] == block[pcm]
    same_t = block[ti] == block[tj]
    if has_lr:
        dvec = [d - (0.0 if lr[nm] is None else _rowdot(lr[nm][0], lr[nm][1]))
                for d, nm in zip(dvec, comps)]
    Kmod = [_sym(n, prm, pcm, Vmodel[:, k]) + sp.diags(dvec[k]) for k in range(K)]
    Kw = [_sym(n, prm[same_m], pcm[same_m], Vmodel[same_m, k]) + sp.diags(dvec[k]) for k in range(K)]
    if not has_lr:
        At = [_sym(n, ti, tj, Vt[:, k]) for k in range(K)]
        Aw = [_sym(n, ti[same_t], tj[same_t], Vt[same_t, k]) for k in range(K)]
    if mode in ('all', 'focal'):
        n_pairs = _set_count(gfoc, lab_code[used] if lab_code is not None else None)
        if ex_keys is not None and len(ex_keys):
            ea, eb = ex_keys // n, ex_keys % n
            cnt = ~(gfoc[ea] & gfoc[eb])
            if lab_code is not None:
                cnt &= lab_code[used][ea] != lab_code[used][eb]
            n_pairs -= int(cnt.sum())
    else:
        n_pairs = len(Vt)
    if not has_lr and not np.any(Vt != 0):
        raise ValueError('no pair of the set has a nonzero regressor')
    if not has_lr:
        empty = [nm for k, nm in enumerate(comps) if not np.any(Vt[:, k] != 0)]
        if empty:
            raise ValueError('no pair of the set has a nonzero value of %s (every such pair is outside '
                             'the set or left out by exclude_within / exclude_pairs): drop the '
                             'component or keep its pairs' % ', '.join(empty))
    if has_lr:
        Kmod, At = _low_rank_operators(n, comps, lr, Kmod, Kw, Vt, ti, tj, same_t, gfoc,
                                       lab_code[used] if lab_code is not None else None, ex_keys,
                                       block)
        M, DM = _moments_lr(At, Kmod, Qm, block, B)
        q, Dq = _qmoments_lr(At, R, block, B)
    else:
        M, DM = _moments(At, Aw, Kmod, Kw, Qm, block, B)
        q, Dq = _qmoments(At, Aw, R, block, B)
    dof = n - c_cols
    tmom = None
    if targets:
        tnames, Tops = _target_operators(targets, target_low_rank, target_diag, n_all, newidx, used,
                                         block)
        e0 = np.zeros((n, 0))
        Atest = At if has_lr else [_SLR(At[k], Aw[k], e0, e0) for k in range(K)]
        TM, DTM = _cross_moments_lr(Atest, Tops, Qm, block, B)
        tmom = (tnames, TM, DTM)

    def sandwich(Theta, probes, sseed):
        if T > 1 and probes:
            return _sandwich_multi(n, Qm, Kmod, At, Theta, M, dof, probes, sseed)
        return [_sandwich(n, Qm, Kmod, At, Theta[t], M, dof, probes, sseed) for t in range(T)]

    def cross(Theta):
        return _cross_block_pairs(At, Kmod, R, Theta, block, B)
    return _finish(comps=comps, cnames=cnames, n=n, n_pairs=n_pairs, n_stored=len(Vt),
                   n_stored_all=n_stored_all, mode=mode, M=M, DM=DM, q=q, Dq=Dq, R=R, block=block,
                   B=B, bmethod=bmethod, se=se, n_probes=n_probes, seed=seed, sandwich=sandwich,
                   cross=cross, used=used, msgs=msgs, say=say, log=log, multi=multi, c_cols=c_cols,
                   dvec=dvec, lr_names=[nm for nm in comps if lr[nm] is not None], t_start=t_start,
                   path='sparse', tmom=tmom)


def _finish(*, comps, cnames, n, n_pairs, n_stored, n_stored_all, mode, M, DM, q, Dq, R, block, B,
            bmethod, se, n_probes, seed, sandwich, cross, used, msgs, say, log, multi, c_cols, dvec,
            lr_names, t_start, path, shared_msgs=None, tmom=None):
    """The estimates, delete-one-block fits, cross-block pair correction, sandwich and results of
    one model from its moment equations (M, DM shared by the phenotypes; q, Dq per phenotype).
    `sandwich(Theta, probes, seed)` and `cross(Theta)` give the per-phenotype sandwich
    covariances and the cross-block pair sums of the sparse or the dense path."""
    K = len(comps)
    T = q.shape[0]
    try:
        Theta = np.linalg.solve(M, q.T).T                  # (T, K + 1)
    except np.linalg.LinAlgError:
        raise ValueError('the regressors are collinear over the set of pairs')
    Qr = np.einsum('it,it->t', R, R)
    dof = n - c_cols
    var_y = Qr / dof

    # jackknife: the moment matrices are shared by the phenotypes, only q differs
    Qb = np.zeros((B, T))
    for t in range(T):
        Qb[:, t] = np.bincount(block, weights=R[:, t] * R[:, t], minlength=B)
    nb = np.bincount(block, minlength=B)
    loo = np.empty((T, B, K + 2))
    for b in range(B):
        try:
            tb = np.linalg.solve(M - DM[b], (q - Dq[:, b]).T).T
        except np.linalg.LinAlgError:
            tb = np.full((T, K + 1), np.nan)
        loo[:, b, :K + 1] = tb
        loo[:, b, K + 1] = (Qr - Qb[b]) / max(dof - nb[b], 1)

    # sandwich
    cov_sws = [None] * T
    probes, sseed = 0, None
    if se == 'sandwich':
        probes = int(n_probes)
        sseed = int(seed) if probes else None
        cov_sws = sandwich(Theta, probes, int(seed))
    shared = list(msgs) if shared_msgs is None else list(shared_msgs)
    n0 = len(msgs)
    say('Haseman-Elston over pairs (%s): n = %d, %d pairs (%d with a stored regressor), standard errors: %s%s'
        % (mode, n, n_pairs, n_stored, 'jackknife over %d blocks (%s)' % (B, bmethod) if se == 'jackknife'
           else ('exact sandwich' if not probes else 'sandwich from %d probes (seed %d)' % (probes, sseed)),
           '; %d phenotypes sharing the moments' % T if multi else ''))
    head = msgs[n0:]
    sel = list(range(K + 1))
    cond = float(np.linalg.cond(M))
    elapsed = time.time() - t_start
    out = []
    # every pair across two blocks leaves with either block, so the delete-one-block jackknife
    # counts its own term twice (Efron-Stein): remove the second count (`_cross_block_pairs`)
    Mi = np.linalg.inv(M)
    crs = [((B - 1) / B) * Mi @ S @ Mi.T for S in cross(Theta)]
    for t in range(T):
        lt_raw = loo[t]
        cov_jk_raw = jackknife_cov(lt_raw)
        lt = lt_raw
        if crs[t] is not None:
            lt = _adjust_loo(lt_raw, cov_jk_raw, crs[t], K + 1)
            if lt is None:
                lt = lt_raw
                say('jackknife: a delete-one-block fit failed; cov_jackknife is the plain '
                    'delete-one-block covariance (no cross-block pair correction)')
        cov_jk = jackknife_cov(lt)
        cov_sw = cov_sws[t]
        cov_all = cov_sw if se == 'sandwich' else cov_jk
        sd = np.sqrt(np.maximum(np.diag(cov_all), 0.0))
        est = np.r_[Theta[t], var_y[t]]
        res = HEPairsResult(
            components=comps, covariates=list(cnames), n=int(n), n_pairs=int(n_pairs), n_stored=int(n_stored),
            pair_set=mode, var=est[sel], var_se=sd[sel], cov=cov_all[np.ix_(sel, sel)],
            var_y=float(var_y[t]), var_y_se=float(sd[K + 1]),
            se_method=se, estimates=est, estimates_cov=cov_all, cov_jackknife=cov_jk, cov_sandwich=cov_sw,
            cov_jackknife_raw=cov_jk_raw,
            n_blocks=int(B), block_method=bmethod, loo=lt, loo_raw=lt_raw, jackknife=lt[:, sel],
            se_probes=probes,
            se_seed=sseed, M=M, q=q[t], block=block, individuals=used, messages=list(shared) + list(head),
            diagnostics=dict(condition=cond, n_covariates=int(c_cols),
                             n_stored_any=int(n_stored_all), mean_diag=[float(np.mean(d)) for d in dvec],
                             low_rank=list(lr_names), n_phenotypes=int(T), path=path))
        lines = (['phenotype %d of %d' % (t + 1, T)] if multi else []) + \
            ['  %-24s %12.6g  (se %.4g)' % (e.name, e.estimate, e.se) for e in res.table()]
        for line in lines:
            res.messages.append(line)
            if log is not None:
                log(line)
        res.timing = dict(total=elapsed, shared_by=int(T))
        res.DM = DM
        if tmom is not None:
            res.target_names, res.target_M, res.target_DM = list(tmom[0]), tmom[1], tmom[2]
        out.append(res)
    return out if multi else out[0]


def _low_rank_arg(low_rank, comps, n):
    """({name: (P, Q) or None}, {name: (i, x) or None}): P Q' the symmetrized low-rank part
    U V' (P = [U, V], Q = [V, U] / 2), None for an absent or all-zero part; and the pairs the
    component lists even where its value is 0."""
    out = {nm: None for nm in comps}
    listed = {nm: None for nm in comps}
    if low_rank is None:
        return out, listed
    if isinstance(low_rank, dict):
        items = list(low_rank.items())
    else:
        if len(low_rank) != len(comps):
            raise ValueError('low_rank as a list needs one entry per regressor (%d)' % len(comps))
        items = list(zip(comps, low_rank))
    for nm, v in items:
        nm = str(nm)
        if nm not in out:
            raise ValueError('low_rank names an unknown regressor %r' % nm)
        if v is None:
            continue
        if len(v) == 3:
            li, lx = (np.asarray(a).astype(np.int64).reshape(-1) for a in v[2])
            if li.shape != lx.shape or (li.size and (min(li.min(), lx.min()) < 0
                                                     or max(li.max(), lx.max()) >= n)):
                raise ValueError('low_rank[%s]: the listed pairs must be row indices in [0, %d)'
                                 % (nm, n))
            listed[nm] = (li, lx)
        elif len(v) != 2:
            raise ValueError('low_rank[%s] must be (U, V) or (U, V, (i, x))' % nm)
        U, W = (np.asarray(a, dtype=np.float64) for a in v[:2])
        U = U[:, None] if U.ndim == 1 else U
        W = W[:, None] if W.ndim == 1 else W
        if U.shape != W.shape or U.shape[0] != n:
            raise ValueError('low_rank[%s]: U and V must both be (%d, r)' % (nm, n))
        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(W))):
            raise ValueError('low_rank[%s] must be finite' % nm)
        if not (np.any(U != 0) and np.any(W != 0)):
            continue
        out[nm] = (np.hstack([U, W]), 0.5 * np.hstack([W, U]))
    return out, listed


class _SLR(object):
    """A symmetric (n, n) matrix as sparse + X Y' (low rank), with its within-block sparse part:
    the products `fit_pairs` needs without forming the dense matrix."""

    def __init__(self, sp_, spw, X, Y):
        self.sp, self.spw, self.X, self.Y = sp_, spw, X, Y

    def __matmul__(self, Z):
        Z = np.asarray(Z, dtype=np.float64)
        out = np.asarray(self.sp @ Z)
        if self.X.shape[1]:
            out = out + self.X @ (self.Y.T @ Z)
        return out

    def within(self, Z, block, B):
        """The matrix restricted to pairs in one jackknife block (diagonal included) times Z."""
        Z = np.asarray(Z, dtype=np.float64)
        out = np.asarray(self.spw @ Z, dtype=np.float64).copy()
        Z2 = Z[:, None] if Z.ndim == 1 else Z
        o2 = out[:, None] if out.ndim == 1 else out
        for m in range(Z2.shape[1]):
            for s_ in range(self.X.shape[1]):
                G = np.bincount(block, weights=self.Y[:, s_] * Z2[:, m], minlength=B)
                o2[:, m] += self.X[:, s_] * G[block]
        return out

    def diagonal(self):
        return np.asarray(self.sp.diagonal()).reshape(-1) + _rowdot(self.X, self.Y)


def _low_rank_operators(n, comps, lr, Kmod, Kw, Vt, ti, tj, same_t, gfoc, lab, ex_keys, block):
    """Model and test matrices as `_SLR` (module notes).  Model k: the sparse part (stored
    minus low-rank values, diagonal corrected) + P_k Q_k'.  Test a: the set's pairs of the same
    matrix with zero diagonal; for a focal set, P Q' - (g P)(g Q)' (g: not focal) covers the
    pairs with a focal member, and the excluded pairs among them (within a label,
    exclude_pairs) are cancelled in the sparse part."""
    sp = _sparse()
    K = len(comps)
    g = gfoc.astype(np.float64)
    # excluded pairs with a focal member, where a low-rank value would otherwise enter
    ek = [np.zeros(0, dtype=np.int64)]
    if lab is not None:
        order = np.argsort(lab, kind='stable')
        ls = lab[order]
        starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
        ends = np.r_[starts[1:], len(ls)]
        size = ends - starts
        tot = float(np.sum(size * (size - 1) / 2.0))
        if tot > 5e7:
            raise ValueError('exclude_within with low_rank: %.3g pairs within labels is too many to '
                             'cancel (use exclude_pairs or smaller labels)' % tot)
        for a_, b_ in zip(starts[size > 1], ends[size > 1]):
            m = np.sort(order[a_:b_])
            r_, c_ = np.triu_indices(len(m), 1)
            ek.append(m[r_] * n + m[c_])
    if ex_keys is not None:
        ek.append(ex_keys)
    ek = np.unique(np.concatenate(ek))
    ei, ej = ek // n, ek % n
    keep = ~(gfoc[ei] & gfoc[ej])
    ei, ej = ei[keep], ej[keep]
    same_e = block[ei] == block[ej]
    Km, At = [], []
    for k, nm in enumerate(comps):
        if lr[nm] is None:
            P = Q = np.zeros((n, 0))
            Xa = Ya = P
            le = np.zeros(len(ei))
            dcor = np.zeros(n)
        else:
            P, Q = lr[nm]
            Xa, Ya = np.hstack([P, g[:, None] * P]), np.hstack([Q, -g[:, None] * Q])
            le = _rowdot(P[ei], Q[ej])
            dcor = (1.0 - g) * _rowdot(P, Q)
        Km.append(_SLR(Kmod[k], Kw[k], P, Q))
        r_, c_ = np.r_[ti, ei], np.r_[tj, ej]
        v_ = np.r_[Vt[:, k], -le]
        sw = np.r_[same_t, same_e]
        A = _sym(n, r_, c_, v_) - sp.diags(dcor)
        Aw_ = _sym(n, r_[sw], c_[sw], v_[sw]) - sp.diags(dcor)
        At.append(_SLR(A.tocsr(), Aw_.tocsr(), Xa, Ya))
    return Km, At


def _rowkron(A, B):
    return (A[:, :, None] * B[:, None, :]).reshape(A.shape[0], -1)


def _moments_lr(At, Kmod, U, block, B):
    """`_moments` for sparse + low-rank matrices (`_SLR`): the same equations and per-block
    deletions.  With PAP = A_sp + X Y' (X = [X_A, -U, -W, U S], Y = [Y_A, W, U, U]) the row
    sums of (PAP) o K are sums of: A_sp o K_sp (sparse); rowdot(X_K, A_sp Y_K) and
    rowdot(X, K_sp Y) (sparse times low rank); and (X (x) X_K)(Y (x) Y_K)' summed over j (row-wise
    Kronecker products); within a block the same with the within-block sparse parts and
    per-block sums of the right factors."""
    return _cross_moments_lr(At, Kmod, U, block, B, identity=True)


def _cross_moments_lr(At, Kmod, U, block, B, identity=False):
    """The moments tr(P A_a P K_k) of the K test matrices At (and A = I) against the model
    matrices Kmod (`_SLR`; a dense ndarray sparse part works too), (K + 1, J), and their
    per-block contributions (B, K + 1, J), as `_moments_lr`; identity=True appends the model
    column of I (var_e), giving `_moments_lr`'s square M."""
    K = len(At)
    J = len(Kmod)
    nA = K + 1
    nC = J + 1 if identity else J

    def per_block(rho, rho_w):
        return np.bincount(block, weights=2.0 * rho - rho_w, minlength=B)

    def bsum(Z):
        G = np.zeros((B, Z.shape[1]))
        for s_ in range(Z.shape[1]):
            G[:, s_] = np.bincount(block, weights=Z[:, s_], minlength=B)
        return G

    M = np.zeros((nA, nC))
    DM = np.zeros((B, nA, nC))
    KU = [Kk @ U for Kk in Kmod]
    KwU = [Kk.within(U, block, B) for Kk in Kmod]
    for a in range(K):
        A = At[a]
        W = A @ U
        S = U.T @ W
        X = np.hstack([A.X, -U, -W, U @ S])
        Y = np.hstack([A.Y, W, U, U])
        for k in range(J):
            Kk = Kmod[k]
            rho = np.asarray(A.sp.multiply(Kk.sp).sum(axis=1)).reshape(-1)
            rho_w = np.asarray(A.sp.multiply(Kk.spw).sum(axis=1)).reshape(-1)
            if Kk.X.shape[1]:
                rho += _rowdot(Kk.X, np.asarray(A.sp @ Kk.Y))
                rho_w += _rowdot(Kk.X, np.asarray(A.spw @ Kk.Y))
            if X.shape[1]:
                rho += _rowdot(X, np.asarray(Kk.sp @ Y))
                rho_w += _rowdot(X, np.asarray(Kk.spw @ Y))
            if X.shape[1] and Kk.X.shape[1]:
                Z1, Z2 = _rowkron(X, Kk.X), _rowkron(Y, Kk.Y)
                rho += Z1 @ Z2.sum(axis=0)
                rho_w += _rowdot(Z1, bsum(Z2)[block])
            M[a, k] = float(rho.sum())
            DM[:, a, k] = per_block(rho, rho_w)
        if identity:
            d = np.asarray(A.sp.diagonal()).reshape(-1) + _rowdot(X, Y)    # (P A P)_ii
            M[a, J] = float(d.sum())
            DM[:, a, J] = np.bincount(block, weights=d, minlength=B)
    for k in range(J):                                       # the total-variance equation (A = I)
        dk = Kmod[k].diagonal()
        rho = dk - _rowdot(U, KU[k])
        rho_w = dk - _rowdot(U, KwU[k])
        M[K, k] = float(rho.sum())
        DM[:, K, k] = per_block(rho, rho_w)
    if identity:
        pd = 1.0 - _rowdot(U, U)
        M[K, J] = float(pd.sum())
        DM[:, K, J] = np.bincount(block, weights=pd, minlength=B)
    return M, DM


def _target_operators(targets, target_low_rank, target_diag, n_all, newidx, used, block):
    """([names], [_SLR]) of the `targets` of fit_pairs over the individuals used: each the
    model matrix of a covariance that is not fitted (every pair, with its diagonal), as
    sparse + low rank, or dense (an (n, n) ndarray, used as given)."""
    sp = _sparse()
    items = _components(targets, None)
    names = [nm for nm, _ in items]
    lr, lr_listed = _low_rank_arg(target_low_rank, names, n_all)
    darg = _diag_arg(target_diag, names, n_all)
    n = len(used)
    same_b = None
    ops = []
    for nm, spec in items:
        if isinstance(spec, np.ndarray) and spec.ndim == 2 and not _is_triple(spec):
            if spec.shape != (n_all, n_all):
                raise ValueError('target %s: the matrix must be (%d, %d)' % (nm, n_all, n_all))
            if lr[nm] is not None or darg[nm] is not None:
                raise ValueError('target %s: a dense matrix takes no low_rank or diag' % nm)
            Z = np.asarray(spec, dtype=np.float64)
            Z = Z if n == n_all and np.all(used == np.arange(n_all)) else Z[np.ix_(used, used)]
            if not np.all(np.isfinite(Z)):
                raise ValueError('target %s: the matrix must be finite' % nm)
            if np.abs(Z - Z.T).max() > 1e-6 * max(np.abs(Z).max(), 1e-300):
                raise ValueError('target %s: the matrix is not symmetric' % nm)
            if same_b is None:
                same_b = block[:, None] == block[None, :]
            e0 = np.zeros((n, 0))
            ops.append(_SLR(Z, np.where(same_b, Z, 0.0), e0, e0))
            continue
        r_, c_, v_, d_ = _upper(spec, n_all, nm)
        if d_ is None:
            d_ = darg[nm]
        elif darg[nm] is not None:
            raise ValueError('target %s: diag given for a matrix with its own diagonal' % nm)
        a, b = newidx[r_], newidx[c_]
        keep = (a >= 0) & (b >= 0)
        a, b, v = a[keep], b[keep], v_[keep].copy()
        dvec = np.zeros(n) if d_ is None else np.asarray(d_, dtype=np.float64)[used]
        if lr[nm] is not None:
            P, Q = (m[used] for m in lr[nm])
            if lr_listed[nm] is not None:                   # listed zeros: stay 0
                la, lb = newidx[lr_listed[nm][0]], newidx[lr_listed[nm][1]]
                kl = (la >= 0) & (lb >= 0) & (la != lb)
                la, lb = np.minimum(la[kl], lb[kl]), np.maximum(la[kl], lb[kl])
                key = np.unique(np.r_[np.minimum(a, b) * n + np.maximum(a, b), la * n + lb])
                vv = np.zeros(key.size)
                pos = np.searchsorted(key, np.minimum(a, b) * n + np.maximum(a, b))
                np.add.at(vv, pos, v)
                a, b, v = key // n, key % n, vv
            v = v - _rowdot(P[a], Q[b])
            dvec = dvec - _rowdot(P, Q)
        else:
            P = Q = np.zeros((n, 0))
        sw = block[a] == block[b]
        Ks = _sym(n, a, b, v) + sp.diags(dvec)
        Kw = _sym(n, a[sw], b[sw], v[sw]) + sp.diags(dvec)
        ops.append(_SLR(Ks.tocsr(), Kw.tocsr(), P, Q))
    return names, ops


def _set_count(g, lab):
    """Number of pairs i < j with a focal member (g: not focal), less those within a label."""
    n_, ng = float(len(g)), float(g.sum())
    cnt = n_ * (n_ - 1) / 2 - ng * (ng - 1) / 2
    if lab is not None:
        nl = int(lab.max()) + 1
        a = np.bincount(lab, minlength=nl).astype(float)
        b = np.bincount(lab, weights=g.astype(float), minlength=nl)
        cnt -= float(np.sum(a * (a - 1) / 2 - b * (b - 1) / 2))
    return int(round(cnt))


def _rowdot(X, Y):
    return np.einsum('ij,ij->i', X, Y) if X.shape[1] else np.zeros(X.shape[0])


def _moments(At, Aw, Kmod, Kw, U, block, B):
    """The left-hand side M of the moment equations M theta = q of falconer.he.fit
    (diagonal=False), which does not depend on the phenotype (q: `_qmoments`), with test matrices
    At (the set's pairs, zero diagonal) and model matrices Kmod (every pair, with the diagonal),
    and per jackknife block the contributions DM[b] of every pair with a member in block b
    (the projection P = I - U U' kept): for the a-th test and k-th model matrix the terms
    t_ij = (P A_a P)_ij K_k,ij, with (P A P)_ij = A_ij - u_i'w_j - w_i'u_j + u_i'S u_j
    (w = A U, S = U'A U), summed as 2 (row sums) - (row sums within the block) over the block's
    members, as he.fit's jackknife does."""
    K = len(At)
    nA = K + 1

    def per_block(rho, rho_w):
        return np.bincount(block, weights=2.0 * rho - rho_w, minlength=B)

    M = np.zeros((nA, nA))
    DM = np.zeros((B, nA, nA))
    KU = [Kk @ U for Kk in Kmod]
    KwU = [Kk @ U for Kk in Kw]
    for a in range(K):
        A, Aw_ = At[a], Aw[a]
        W = np.asarray(A @ U)
        S = U.T @ W
        US = U @ S
        for k in range(K):
            E = np.asarray(A.multiply(Kmod[k]).sum(axis=1)).reshape(-1)
            Ew = np.asarray(A.multiply(Kw[k]).sum(axis=1)).reshape(-1)
            KW, KwW = np.asarray(Kmod[k] @ W), np.asarray(Kw[k] @ W)
            rho = E - _rowdot(U, KW) - _rowdot(W, KU[k]) + _rowdot(US, KU[k])
            rho_w = Ew - _rowdot(U, KwW) - _rowdot(W, KwU[k]) + _rowdot(US, KwU[k])
            M[a, k] = float(rho.sum())
            DM[:, a, k] = per_block(rho, rho_w)
        d = -2.0 * _rowdot(U, W) + _rowdot(US, U)            # (P A P)_ii, A with zero diagonal
        M[a, K] = float(d.sum())
        DM[:, a, K] = np.bincount(block, weights=d, minlength=B)
    for k in range(K):                                       # the total-variance equation (A = I)
        dk = Kmod[k].diagonal()
        rho = dk - _rowdot(U, KU[k])
        rho_w = dk - _rowdot(U, KwU[k])
        M[K, k] = float(rho.sum())
        DM[:, K, k] = per_block(rho, rho_w)
    pd = 1.0 - _rowdot(U, U)
    M[K, K] = float(pd.sum())
    DM[:, K, K] = np.bincount(block, weights=pd, minlength=B)
    return M, DM


def _qmoments(At, Aw, R, block, B):
    """The right-hand sides of `_moments`' equations for every phenotype: q (T, K + 1) with
    q[t, a] = r_t' A_a r_t (a < K) and r_t' r_t, and Dq (T, B, K + 1) their per-block
    contributions (2 (row sums) - (row sums within the block) over the block's members).  R is
    (n, T), the residualized phenotypes.  Only these depend on y."""
    K = len(At)
    T = R.shape[1]
    q = np.zeros((T, K + 1))
    Dq = np.zeros((T, B, K + 1))
    for a in range(K):
        AR = np.asarray(At[a] @ R)
        AwR = np.asarray(Aw[a] @ R) if Aw is not None else At[a].within(R, block, B)
        AR = AR.reshape(R.shape)
        AwR = np.asarray(AwR).reshape(R.shape)
        for t in range(T):
            rho, rho_w = R[:, t] * AR[:, t], R[:, t] * AwR[:, t]
            q[t, a] = float(R[:, t] @ AR[:, t])
            Dq[t, :, a] = np.bincount(block, weights=2.0 * rho - rho_w, minlength=B)
    for t in range(T):
        q[t, K] = float(R[:, t] @ R[:, t])
        Dq[t, :, K] = np.bincount(block, weights=R[:, t] * R[:, t], minlength=B)
    return q, Dq


def _qmoments_lr(At, R, block, B):
    """`_qmoments` for sparse + low-rank test matrices (`_SLR`)."""
    return _qmoments(At, None, R, block, B)


def _psd_sqrt(A, inverse=False):
    w, U = np.linalg.eigh((A + A.T) / 2)
    w = np.maximum(w, 0.0)
    if inverse:
        tol = w.max() * 1e-12 if w.size and w.max() > 0 else 0.0
        w = np.where(w > tol, 1.0 / np.sqrt(np.where(w > tol, w, 1.0)), 0.0)
    else:
        w = np.sqrt(w)
    return (U * w) @ U.T


def _adjust_loo(loo, cov_raw, excess, p):
    """Delete-one-block values whose jackknife covariance is cov_raw - excess in the first p
    columns: the deviations from their mean mapped by the symmetric A with A' R A = C (R the raw
    and C the corrected covariance, its negative eigenvalues set to 0; A = R^-1/2 (R^1/2 C
    R^1/2)^1/2 R^-1/2, the map that moves the values least; eigenvalues of C below 1e-7 tr(R)
    are raised to it).  Linear combinations of the
    returned values (and of their differences across fits) then carry the corrected covariance.
    None if a value is not finite."""
    if not np.all(np.isfinite(loo)):
        return None
    R = cov_raw[:p, :p]
    C = R - excess
    w, U = np.linalg.eigh((C + C.T) / 2)
    floor = 1e-7 * max(float(np.trace(R)), 0.0)         # keeps the square roots smooth
    C = (U * np.maximum(w, floor)) @ U.T
    Rh, Rih = _psd_sqrt(R), _psd_sqrt(R, inverse=True)
    A = Rih @ _psd_sqrt(Rh @ C @ Rh) @ Rih
    out = loo.copy()
    mu = loo[:, :p].mean(axis=0)
    out[:, :p] = mu + (loo[:, :p] - mu) @ A
    return out


def _cross_block_pairs(At, Kmod, R, Theta, block, B):
    """Per phenotype, sum over block pairs b < b' of v v' (K + 1, K + 1), v the moment-equation
    residual of the pairs with one member in b and one in b': v_a = sum over those pairs of
    2 A_a,ij (r_i r_j - sum_k theta_k K_k,ij) (a < K; the identity equation has no pairs, v_K = 0).
    The delete-one-block jackknife removes every such pair with block b and again with block b', so
    sum_b u_b u_b' (u_b what block b removes) holds sum_{b<b'} v v' twice where the pair-robust
    (dyadic) variance holds it once; with M^-1 on both sides this is the excess of the jackknife
    covariance.  The covariate projection's share of the pair terms (order c / n) is left out.
    Sparse and sparse + low-rank (`_SLR`) matrices: A = S_A + X Y', K = S_K + P Q', summed over
    block pairs as (B, B) matrices without forming the dense ones."""
    sp = _sparse()
    K = len(At)
    T = R.shape[1]
    n = R.shape[0]
    Z = sp.csr_matrix((np.ones(n), (np.arange(n), block)), shape=(n, B))
    e0 = np.zeros((n, 0))

    def parts(M):
        return (M.sp.tocsr(), M.X, M.Y) if isinstance(M, _SLR) else (sp.csr_matrix(M), e0, e0)

    def agg(i, j, w):
        return np.bincount(block[i].astype(np.int64) * B + block[j], weights=w,
                           minlength=B * B).astype(np.float64).reshape(B, B)

    def off(M):
        C = M.tocoo()
        o = block[C.row] != block[C.col]
        return C.row[o], C.col[o], C.data[o]

    A_parts = [parts(M) for M in At]
    K_parts = [parts(M) for M in Kmod]
    A_off = [off(p[0]) for p in A_parts]
    K_off = [off(p[0]) for p in K_parts]
    F = np.zeros((K, K, B, B))                  # sum over block pairs of A_a,ij K_k,ij
    for a in range(K):
        SA, X, Y = A_parts[a]
        ia, ja, va = A_off[a]
        for k in range(K):
            SK, P, Q = K_parts[k]
            kij = np.asarray(SK[ia, ja]).reshape(-1) if len(ia) else np.zeros(0)
            if P.shape[1]:
                kij = kij + _rowdot(P[ia], Q[ja])
            F[a, k] = agg(ia, ja, va * kij)
            if X.shape[1]:
                ik, jk, vk = K_off[k]
                F[a, k] += agg(ik, jk, vk * _rowdot(X[ik], Y[jk]))
                if P.shape[1]:
                    F[a, k] += np.asarray(Z.T @ _rowkron(X, P)) @ np.asarray(Z.T @ _rowkron(Y, Q)).T
    iu = np.triu_indices(B, 1)
    out = []
    for t in range(T):
        r = R[:, t]
        V = np.zeros((len(iu[0]), K + 1))
        for a in range(K):
            SA, X, Y = A_parts[a]
            ia, ja, va = A_off[a]
            Mt = agg(ia, ja, va * r[ia] * r[ja])
            if X.shape[1]:
                Mt += np.asarray(Z.T @ (r[:, None] * X)) @ np.asarray(Z.T @ (r[:, None] * Y)).T
            Mt -= np.tensordot(Theta[t, :K], F[a], axes=1)
            V[:, a] = (Mt + Mt.T)[iu]               # 2 x the sum over the pairs across b, b'
        out.append(V.T @ V)
    return out


def _sym(n, r, c, v):
    sp = _sparse()
    return sp.coo_matrix((np.r_[v, v], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()


def _sandwich(n, Qm, Kmod, At, theta, M, dof, n_probes, seed):
    """Covariance of [theta (K + 1), var_y] under a Gaussian phenotype: q_a = r'C_a r with
    C = [test matrices, I], cov(q_a, q_b) = 2 tr(C_a W C_b W), W = P V P at the fitted
    V = sum_k theta_k K_k + theta_e I, as falconer.he.fit."""
    K = len(At)

    def proj(Z):
        return Z - Qm @ (Qm.T @ Z) if Qm.shape[1] else Z

    def Wz(Z):
        Z = proj(Z)
        out = theta[K] * Z
        for k in range(K):
            out = out + theta[k] * np.asarray(Kmod[k] @ Z)
        return proj(out)

    def Cz(a, Z):
        return np.asarray(At[a] @ Z) if a < K else Z
    A = K + 1
    if n_probes == 0:
        if n > _EXACT_SANDWICH_MAX_N:
            raise ValueError('the exact sandwich (n_probes=0) is for n <= %d' % _EXACT_SANDWICH_MAX_N)
        W = Wz(np.eye(n))
        CW = [Cz(a, W) for a in range(A)]
        Cq = np.zeros((A, A))
        for a in range(A):
            for b in range(a, A):
                Cq[a, b] = Cq[b, a] = 2.0 * float(np.sum(CW[a] * CW[b].T))
    else:
        rng = np.random.default_rng(seed)
        step = max(1, min(n_probes, (1 << 22) // max(n * (A + 2), 1)))
        S = np.zeros((A, A))
        for lo in range(0, n_probes, step):
            bsz = min(step, n_probes - lo)
            Z = np.where(rng.random((bsz, n)) < 0.5, -1.0, 1.0).T
            WZ = Wz(Z)
            Ua = [Cz(a, Z) for a in range(A)]
            Y = [Wz(Cz(b, WZ)) for b in range(A)]
            for a in range(A):
                for b in range(A):
                    S[a, b] += float(np.sum(Ua[a] * Y[b]))
        Cq = (S + S.T) / n_probes
    Minv = np.linalg.inv(M)
    J = np.zeros((K + 2, A))
    J[:K + 1] = Minv
    J[K + 1, K] = 1.0 / dof
    return J @ Cq @ J.T


def _sandwich_multi(n, Qm, Kmod, At, Theta, M, dof, n_probes, seed):
    """`_sandwich` for T phenotypes at once, from the same probes.  W = sum_m theta_m W_m with
    W_m = P K_m P (W_K = P, the error term), so the probe sum S[a, b] = sum_z (C_a z)' W C_b W z
    of `_sandwich` is sum_{l, m} theta_l theta_m G[a, b, l, m] with
    G[a, b, l, m] = sum_z (W_l C_a z)' (C_b W_m z) (W_l symmetric).  G does not depend on the
    phenotype: it costs (2 A + 1)(K + 1) products with the matrices per probe, against
    (2 A + K) for one phenotype, and each phenotype then takes a (K + 1)^2 contraction.  The
    probes are the same Rademacher vectors as `_sandwich`'s (one generator, drawn in order),
    so each covariance equals `_sandwich`'s to rounding.  Returns a list of T covariances."""
    K = len(At)
    A = K + 1
    nm = K + 1

    def proj(Z):
        return Z - Qm @ (Qm.T @ Z) if Qm.shape[1] else Z

    def Wm(m, Z):                                   # W_m Z
        Z = proj(Z)
        return proj(np.asarray(Kmod[m] @ Z)) if m < K else Z

    def Cz(a, Z):
        return np.asarray(At[a] @ Z) if a < K else Z
    rng = np.random.default_rng(seed)
    step = max(1, min(n_probes, (1 << 24) // max(n * (A * nm + A + 3), 1)))
    G = np.zeros((A, A, nm, nm))
    for lo in range(0, n_probes, step):
        bsz = min(step, n_probes - lo)
        Z = np.where(rng.random((bsz, n)) < 0.5, -1.0, 1.0).T
        H = np.empty((A, nm, n, bsz))
        for m in range(nm):
            WZ = Wm(m, Z)
            for b in range(A):
                H[b, m] = Cz(b, WZ)                                     # C_b W_m Z
        for a in range(A):
            CaZ = Cz(a, Z)
            for l_ in range(nm):
                Gal = Wm(l_, CaZ)                                       # W_l C_a Z
                G[a, :, l_, :] += np.tensordot(H, Gal, axes=([2, 3], [0, 1]))
        del H
    Minv = np.linalg.inv(M)
    out = []
    for th in Theta:
        S = np.einsum('ablm,l,m->ab', G, th, th)
        Cq = (S + S.T) / n_probes
        J = np.zeros((K + 2, A))
        J[:K + 1] = Minv
        J[K + 1, K] = 1.0 / dof
        out.append(J @ Cq @ J.T)
    return out


# ---------------------------------------------------------------------------------------------
# dense regressors: a BLAS path, and several models sharing their regressors
# ---------------------------------------------------------------------------------------------

_DENSE_AUTO_SHARE = 0.1        # dense='auto': the densest component stores >= this share of pairs
_DENSE_AUTO_MIN_N = 500        # ... and n >= this
_DENSE_CHUNK_BYTES = 1 << 27   # rows of every regressor gathered per work unit of the row pass
_DENSE_PROBE_BYTES = 1 << 31   # probe products held per batch of the sandwich


def _spec_share(spec, n):
    """The share of the n (n - 1) / 2 pairs a component stores (nonzero), cheaply."""
    tot = max(n * (n - 1), 1)
    if _is_triple(spec):
        return 2.0 * len(np.asarray(spec[0])) / tot
    if _issparse(spec):
        M = spec.tocsr()
        return (M.nnz - int(np.count_nonzero(M.diagonal()))) / tot
    M = np.asarray(spec)
    if M.ndim != 2 or M.shape != (n, n):
        return 0.0
    nz = 0
    step = max(1, (1 << 24) // max(n, 1))
    for r0 in range(0, n, step):
        nz += int(np.count_nonzero(M[r0:r0 + step]))
    return (nz - int(np.count_nonzero(np.diag(M)))) / tot


def _dense_choice(dense, items, n_all, pairs, exclude_within, exclude_pairs, low_rank):
    """Whether fit_pairs takes the dense path: dense=True forces it (an error where it does not
    apply), False never, None ('auto') when it applies and the densest component stores at
    least _DENSE_AUTO_SHARE of the pairs with n >= _DENSE_AUTO_MIN_N."""
    if dense is False:
        return False
    if isinstance(dense, str):
        if dense != 'auto':
            raise ValueError("dense must be None/'auto', True or False, got %r" % (dense,))
        dense = None
    why = []
    if pairs is not None:
        why.append('pairs= (the dense path fits all pairs)')
    if exclude_within is not None or exclude_pairs is not None:
        why.append('exclude_within / exclude_pairs')
    if low_rank is not None:
        lr = low_rank.values() if isinstance(low_rank, dict) else low_rank
        if any(v is not None for v in lr):
            why.append('low_rank')
    if why:
        if dense:
            raise ValueError('dense=True: the dense path does not take %s' % ', '.join(why))
        return False
    if dense:
        return True
    if n_all < _DENSE_AUTO_MIN_N:
        return False
    return any(_spec_share(spec, n_all) >= _DENSE_AUTO_SHARE for _, spec in items)


def _dense_check(M, n_threads=1, tile=1024):
    """(finite, max |M_ij|, max |M_ij - M_ji|) of a square array, over tiles (no (n, n)
    temporary), in threads."""
    from concurrent.futures import ThreadPoolExecutor
    n = M.shape[0]
    cuts = list(range(0, n, tile)) + [n]
    jobs = [(a, b) for a in range(len(cuts) - 1) for b in range(a, len(cuts) - 1)]

    def work(ab):
        a, b = ab
        S = M[cuts[a]:cuts[a + 1], cuts[b]:cuts[b + 1]]
        St = M[cuts[b]:cuts[b + 1], cuts[a]:cuts[a + 1]].T
        if not (np.all(np.isfinite(S)) and np.all(np.isfinite(St))):
            return False, 0.0, 0.0
        return True, float(max(np.abs(S).max(), np.abs(St).max())), float(np.abs(S - St).max())
    fin, scale, asym = True, 0.0, 0.0
    with ThreadPoolExecutor(max_workers=max(1, int(n_threads or 1))) as ex:
        for f, sc, ay in ex.map(work, jobs):
            fin &= f
            scale = max(scale, sc)
            asym = max(asym, ay)
    return fin, scale, asym


def _dense_matrix(spec, name, n_all, used, diag_given, n_threads=1):
    """(dense (n, n) float64 matrix with its diagonal set, diagonal (n,), had_diagonal) of one
    component for the individuals used.  A C-contiguous float64 array over every individual is
    used as given (not copied); it must not change during the fit."""
    sp = _sparse()
    n = len(used)
    whole = n == n_all and np.array_equal(used, np.arange(n_all))
    if _is_triple(spec):
        r, c, v, _ = _upper(spec, n_all, name)           # validates the table
        newidx = np.full(n_all, -1, dtype=np.int64)
        newidx[used] = np.arange(n)
        a, b = newidx[r], newidx[c]
        keep = (a >= 0) & (b >= 0)
        D = np.zeros((n, n))
        D[a[keep], b[keep]] = v[keep]
        D[b[keep], a[keep]] = v[keep]
        d = np.zeros(n) if diag_given is None else np.asarray(diag_given, dtype=np.float64)[used]
        D[np.arange(n), np.arange(n)] = d
        return D, d.copy(), diag_given is not None
    if diag_given is not None:
        raise ValueError('diag given for %s, a matrix with its own diagonal' % name)
    if _issparse(spec):
        M = sp.csr_matrix(spec, dtype=np.float64)
        if M.shape != (n_all, n_all):
            raise ValueError('%s: the matrix must be (%d, %d), got %s' % (name, n_all, n_all, M.shape))
        Dd = M - M.T
        scale = abs(M).max() if M.nnz else 0.0
        if Dd.nnz and abs(Dd).max() > 1e-6 * max(scale, 1e-300):
            raise ValueError('%s: the matrix is not symmetric' % name)
        if not whole:
            M = M[used][:, used]
        D = M.toarray()
        return D, np.diag(D).copy(), True
    M = np.asarray(spec)
    if M.ndim != 2 or M.shape != (n_all, n_all):
        raise ValueError('%s: the matrix must be (%d, %d), got %s' % (name, n_all, n_all, np.shape(M)))
    if M.dtype != np.float64:
        M = M.astype(np.float64)
    finite, scale, asym = _dense_check(M, n_threads)
    if not finite:
        raise ValueError('%s: the matrix must be finite' % name)
    if asym > 1e-6 * max(scale, 1e-300):
        raise ValueError('%s: the matrix is not symmetric' % name)
    if whole:
        D = M if M.flags.c_contiguous else np.ascontiguousarray(M)
    else:
        D = M[np.ix_(used, used)]
    return D, np.diag(D).copy(), True


def _proj(U, Z):
    return Z - U @ (U.T @ Z) if U.shape[1] else Z


class _DenseMoments(object):
    """The moment equations of `fit_pairs` (all pairs) for a union of Ku dense regressors, from
    which every model over a subset of them takes its own (`model`).  One threaded pass over
    row strips of the matrices (rows of one jackknife block, columns in block order) gives, per
    pair of jackknife blocks (b, b'), the Gram sums F[b, b'][a, k] = sum_{i in b, j in b'}
    K_a,ij K_k,ij (BLAS) and the phenotype sums sum_{i in b, j in b'} r_i K_a,ij r_j; the
    moment matrices M, their block deletions DM, the right-hand sides q, Dq and the cross-block
    pair sums of the jackknife correction all follow from these and from a few (n, c) products
    (c the covariates).  The sandwich's probe products (`sandwich_G`) are formed once for the
    union, by BLAS, and every model's covariance is a contraction of them."""

    def __init__(self, mats, dvec, U, R, block, B, n_threads, masks):
        from concurrent.futures import ThreadPoolExecutor
        from .threads import blas_threads
        self.mats, self.dvec, self.U, self.R, self.block, self.B = mats, dvec, U, R, block, B
        self.n_threads = n_threads
        Ku = self.Ku = len(mats)
        n = self.n = U.shape[0]
        c = U.shape[1]
        T = R.shape[1]
        perm = np.argsort(block, kind='stable')
        cnt = np.bincount(block, minlength=B)
        st = np.r_[0, np.cumsum(cnt)[:-1]].astype(np.int64)
        en = st + cnt
        ne = np.flatnonzero(cnt > 0)
        self.perm, self.cnt = perm, cnt
        Dm = np.column_stack(dvec) if Ku else np.zeros((n, 0))           # (n, Ku) diagonals

        with blas_threads(n_threads):
            KU = np.stack([np.asarray(Mx @ U) for Mx in mats])             # (Ku, n, c)
        W = KU - Dm.T[:, :, None] * U[None]                              # A_a U (zero diagonal)
        Wcat = np.concatenate(list(W), axis=1) if Ku else np.zeros((n, 0))
        UW = np.hstack([U, Wcat])
        Wcat_p, UW_p, RpT = Wcat[perm], UW[perm], np.ascontiguousarray(R[perm].T)
        inv = np.empty(n, dtype=np.int64)
        inv[perm] = np.arange(n)
        use_code = Ku <= 63
        masks = [int(m) for m in masks]

        F = np.zeros((B, B, Ku, Ku))
        Mt = np.zeros((Ku, T, B, B))
        KW = np.zeros((Ku, n, Ku * c))                                   # K_k W_a, all a
        KwUW = np.zeros((Ku, n, c * (1 + Ku)))                           # within-block K_k [U, W]
        nnz = np.zeros(Ku, dtype=np.int64)
        nst = np.zeros(len(masks), dtype=np.int64)
        rmax = max(1, int(_DENSE_CHUNK_BYTES // max(8 * Ku * n, 1)))
        units = [(b, j0, min(cnt[b], j0 + rmax)) for b in ne for j0 in range(0, cnt[b], rmax)]

        def work(unit):
            b, j0, j1 = unit
            rows = perm[st[b] + j0: st[b] + j1]
            r = len(rows)
            Xp = np.empty((Ku, r, n))
            for a in range(Ku):
                np.take(np.take(mats[a], rows, axis=0), perm, axis=1, out=Xp[a])
            Fr = {}
            for b2 in ne[ne >= b]:
                Tl = Xp[:, :, st[b2]:en[b2]].reshape(Ku, -1)
                Fr[b2] = Tl @ Tl.T
            Rr = R[rows]
            Mtr = np.zeros((Ku, T, B))
            for a in range(Ku):
                E = (Rr.T @ Xp[a]) * RpT
                Mtr[a][:, ne] = np.add.reduceat(E, st[ne], axis=1)
            KWr = np.stack([Xp[k] @ Wcat_p for k in range(Ku)]) if c else None
            KwUWr = (np.stack([Xp[k][:, st[b]:en[b]] @ UW_p[st[b]:en[b]] for k in range(Ku)])
                     if c else None)
            nz = Xp != 0
            nz[:, np.arange(r), inv[rows]] = False
            nnz_r = nz.reshape(Ku, -1).sum(axis=1)
            if use_code:
                code = np.zeros((r, n), dtype=np.uint64)
                for a in range(Ku):
                    code |= nz[a].astype(np.uint64) << np.uint64(a)
                nst_r = [int(np.count_nonzero(code & np.uint64(m))) for m in masks]
            else:
                nst_r = [int(np.count_nonzero(np.any(nz[[a for a in range(Ku) if (m >> a) & 1]], axis=0)))
                         for m in masks]
            return b, rows, Fr, Mtr, KWr, KwUWr, nnz_r, nst_r

        with blas_threads(1):
            with ThreadPoolExecutor(max_workers=max(1, int(n_threads))) as ex:
                for b, rows, Fr, Mtr, KWr, KwUWr, nnz_r, nst_r in ex.map(work, units):
                    for b2, G in Fr.items():
                        F[b, b2] += G
                    Mt[:, :, b, :] += Mtr
                    if c:
                        KW[:, rows] = KWr
                        KwUW[:, rows] = KwUWr
                    nnz += nnz_r
                    nst += np.asarray(nst_r, dtype=np.int64)
        iu = np.triu_indices(B, 1)
        F[iu[1], iu[0]] = F[iu[0], iu[1]]                 # F[b', b] = F[b, b'] (symmetric matrices)
        self.F, self.Mt = F, Mt
        self.nnz = nnz // 2                               # pairs (both orientations were counted)
        self.n_stored = nst // 2

        # per-block sums
        def bsum(V):                                      # (..., n) -> (..., B), sums over each block
            out = np.zeros(V.shape[:-1] + (B,))
            if len(ne):
                out[..., ne] = np.add.reduceat(V[..., perm], st[ne], axis=-1)
            return out
        DD = np.zeros((B, Ku, Ku))                        # sum_{i in b} d_a,i d_k,i
        for b in ne:
            idx = perm[st[b]:en[b]]
            DD[b] = Dm[idx].T @ Dm[idx]
        Esum = F.sum(axis=1) - DD                         # (B, Ku, Ku): sum_{i in b} (A_a o K_k) row sums
        Ewsum = F[np.arange(B), np.arange(B)] - DD
        A = Ku + 1
        Mu = np.zeros((A, A))
        DMu = np.zeros((B, A, A))
        US = np.stack([U @ (U.T @ W[a]) for a in range(Ku)]) if Ku else np.zeros((0, n, c))
        if c:
            KW4 = KW.reshape(Ku, n, Ku, c)
            KwU = KwUW[:, :, :c]                                          # (Ku, n, c)
            KwW4 = KwUW[:, :, c:].reshape(Ku, n, Ku, c)
            rest = (-np.einsum('ic,kiac->aki', U, KW4) - np.einsum('aic,kic->aki', W, KU)
                    + np.einsum('aic,kic->aki', US, KU))
            rest_w = (-np.einsum('ic,kiac->aki', U, KwW4) - np.einsum('aic,kic->aki', W, KwU)
                      + np.einsum('aic,kic->aki', US, KwU))
            rs, rws = bsum(rest), bsum(rest_w)                           # (Ku, Ku, B)
        else:
            KwU = np.zeros((Ku, n, 0))
            rs = rws = np.zeros((Ku, Ku, B))
        tot = Esum.transpose(1, 2, 0) + rs                                # (Ku, Ku, B)
        totw = Ewsum.transpose(1, 2, 0) + rws
        Mu[:Ku, :Ku] = tot.sum(axis=2)
        DMu[:, :Ku, :Ku] = (2.0 * tot - totw).transpose(2, 0, 1)
        for a in range(Ku):
            dd = -2.0 * _rowdot(U, W[a]) + _rowdot(US[a], U)              # (P A P)_ii
            Mu[a, Ku] = float(dd.sum())
            DMu[:, a, Ku] = bsum(dd)
        for k in range(Ku):
            rho = dvec[k] - _rowdot(U, KU[k])
            rho_w = dvec[k] - _rowdot(U, KwU[k])
            Mu[Ku, k] = float(rho.sum())
            DMu[:, Ku, k] = bsum(2.0 * rho - rho_w)
        pdg = 1.0 - _rowdot(U, U)
        Mu[Ku, Ku] = float(pdg.sum())
        DMu[:, Ku, Ku] = bsum(pdg)
        # right-hand sides
        R2 = R * R
        dr = np.stack([bsum((Dm[:, a:a + 1] * R2).T) for a in range(Ku)]) if Ku else np.zeros((0, T, B))
        row = Mt.sum(axis=3) - dr                                         # (Ku, T, B)
        wit = Mt[:, :, np.arange(B), np.arange(B)] - dr
        qu = np.zeros((T, A))
        Dqu = np.zeros((T, B, A))
        qu[:, :Ku] = row.sum(axis=2).T
        Dqu[:, :, :Ku] = (2.0 * row - wit).transpose(1, 2, 0)
        qu[:, Ku] = R2.sum(axis=0)
        Dqu[:, :, Ku] = bsum(R2.T)
        self.Mu, self.DMu, self.qu, self.Dqu = Mu, DMu, qu, Dqu
        self.KU = KU
        self._G = None

    def model(self, ix):
        """M, DM, q, Dq of the model over the regressors ix (then var_e)."""
        f = list(ix) + [self.Ku]
        return (self.Mu[np.ix_(f, f)], self.DMu[:, f][:, :, f], self.qu[:, f], self.Dqu[:, :, f])

    def cross(self, ix, Theta):
        """`_cross_block_pairs` of the model over ix: per phenotype sum_{b<b'} v v'."""
        ix = list(ix)
        K = len(ix)
        B = self.B
        iu = np.triu_indices(B, 1)
        F = self.F[:, :, ix][:, :, :, ix]                                 # (B, B, K, K)
        out = []
        for t in range(Theta.shape[0]):
            Mtt = self.Mt[ix, t] - np.einsum('k,bcak->abc', Theta[t, :K], F)   # (K, B, B)
            V = np.zeros((len(iu[0]), K + 1))
            V[:, :K] = (Mtt + Mtt.transpose(0, 2, 1))[:, iu[0], iu[1]].T
            out.append(V.T @ V)
        return out

    def sandwich_G(self, n_probes, seed):
        """G[a, b, l, m] = sum_z (W_l C_a z)'(C_b W_m z) of `_sandwich_multi` over the union
        (index Ku: the error term), from the same Rademacher probes.  With L_x = K_x z,
        W_m z = P (L_m - K_m U U'z), the second-level products K_x W_m z serve both factors:
        K_x P C_a z = K_x W_a z + K_x P K_a U (U'z) - K_x P (d_a o z), the last free for a
        constant diagonal.  So each probe costs Ku + Ku (Ku + e) products with the matrices
        (e: components with a varying diagonal), done as Ku BLAS calls per batch."""
        if self._G is not None and self._G[0] == (n_probes, seed):
            return self._G[1]
        from .threads import blas_threads
        mats, dvec, U, KU = self.mats, self.dvec, self.U, self.KU
        Ku, n = self.Ku, self.n
        A = Ku + 1
        const = []
        varying = []
        for a in range(Ku):
            d = dvec[a]
            if d.size == 0 or np.all(d == d[0]):
                const.append(float(d[0]) if d.size else 0.0)
            else:
                const.append(None)
                varying.append(a)
        pos = {a: Ku + i for i, a in enumerate(varying)}
        nops = Ku + len(varying)
        with blas_threads(self.n_threads):
            PKU = np.concatenate([_proj(U, KU[a]) for a in range(Ku)], axis=1)   # (n, Ku c)
            c = U.shape[1]
            KPKU = [np.asarray(Mx @ PKU) for Mx in mats] if c else None         # K_x P K_a U
            per = 8 * n * (2 * A * A + 2 * nops + 2 * Ku + 4)
            step = max(1, min(n_probes, int(_DENSE_PROBE_BYTES // max(per, 1))))
            rng = np.random.default_rng(seed)
            Gf = np.zeros((A * A, A * A))
            for lo in range(0, n_probes, step):
                bsz = min(step, n_probes - lo)
                Z = np.where(rng.random((bsz, n)) < 0.5, -1.0, 1.0).T
                Zt = U.T @ Z
                Z0 = Z - U @ Zt
                L = [np.asarray(Mx @ Z) for Mx in mats]
                L0 = [L[x] - KU[x] @ Zt for x in range(Ku)]                     # K_x P z
                Wz = [_proj(U, L0[m]) for m in range(Ku)] + [Z0]
                ops = Wz[:Ku] + [_proj(U, dvec[a][:, None] * Z) for a in varying]
                O = np.concatenate(ops, axis=1)
                H = np.empty((A, A, n, bsz))                                    # [b, m]: C_b W_m z
                Gal = np.empty((A, A, n, bsz))                                  # [a, l]: W_l C_a z
                for x in range(Ku):
                    Px = np.asarray(mats[x] @ O)
                    dx = dvec[x][:, None]
                    for m in range(Ku):
                        H[x, m] = Px[:, m * bsz:(m + 1) * bsz] - dx * Wz[m]
                    H[x, Ku] = L0[x] - dx * Z0
                    for a in range(Ku):
                        v = Px[:, a * bsz:(a + 1) * bsz]
                        if c:
                            v = v + KPKU[x][:, a * c:(a + 1) * c] @ Zt
                        if const[a] is None:
                            v = v - Px[:, pos[a] * bsz:(pos[a] + 1) * bsz]
                        elif const[a] != 0.0:
                            v = v - const[a] * L0[x]
                        Gal[a, x] = _proj(U, v)
                    Gal[Ku, x] = Wz[x]
                    del Px
                for m in range(A):
                    H[Ku, m] = Wz[m]
                for a in range(Ku):
                    Gal[a, Ku] = _proj(U, L[a] - dvec[a][:, None] * Z)
                Gal[Ku, Ku] = Z0
                Gf += Gal.reshape(A * A, -1) @ H.reshape(A * A, -1).T
                del H, Gal, O, L, L0, Wz
        G = Gf.reshape(A, A, A, A).transpose(0, 2, 1, 3)                       # [a, b, l, m]
        self._G = ((n_probes, seed), G)
        return G

    def sandwich(self, ix, Theta, M, dof, n_probes, seed, exact=None):
        """Per phenotype covariance of [theta, var_y] (`_sandwich` / `_sandwich_multi`)."""
        K = len(ix)
        A = K + 1
        if n_probes == 0:
            Kmod, At = exact
            return [_sandwich(self.n, self.U, Kmod, At, Theta[t], M, dof, 0, seed)
                    for t in range(Theta.shape[0])]
        f = list(ix) + [self.Ku]
        G = self.sandwich_G(n_probes, seed)[np.ix_(f, f, f, f)]
        Minv = np.linalg.inv(M)
        J = np.zeros((K + 2, A))
        J[:K + 1] = Minv
        J[K + 1, K] = 1.0 / dof
        out = []
        for th in Theta:
            S = np.einsum('ablm,l,m->ab', G, th, th)
            Cq = (S + S.T) / n_probes
            out.append(J @ Cq @ J.T)
        return out


def _fit_dense(models, y, X, *, diag, groups, blocks, n_blocks, se, n_probes, seed, add_intercept,
               covariate_names, log, n_threads):
    """The dense path of `fit_pairs` / `fit_pairs_models`: all pairs, every regressor a dense
    matrix (sparse ones and pair tables are densified).  models: [(model, [(name, spec)])];
    a spec object shared by several models is one regressor of the union.  Returns
    {model: result or list of results}."""
    t_start = time.time()
    msgs, say = make_logger(log)
    from .threads import available_cpus
    if se not in ('jackknife', 'sandwich'):
        raise ValueError("se must be 'jackknife' or 'sandwich', got %r" % (se,))
    nthr = available_cpus() if n_threads is None else max(1, int(n_threads))
    y = np.asarray(y, dtype=np.float64)
    multi = y.ndim == 2
    if y.ndim not in (1, 2):
        raise ValueError('y must be (n,) or (n, T), got shape %s' % (y.shape,))
    Y = y if multi else y[:, None]
    T = Y.shape[1]
    if T == 0:
        raise ValueError('y has no phenotype column')
    fin = np.isfinite(Y)
    if multi and not np.all(fin == fin[:, :1]):
        raise ValueError('the phenotypes of y (n, T) must share one missingness pattern (a row is '
                         'observed in every column or in none); fit groups of columns with the same '
                         'pattern separately')
    n_all = Y.shape[0]
    Xm, cnames = prep_covariates(n_all, X, add_intercept, covariate_names, require_nonempty=False)
    ok = fin[:, 0] & np.all(np.isfinite(Xm), axis=1)
    if groups is not None:
        garr = np.asarray(groups)
        if garr.shape != (n_all,):
            raise ValueError('groups must have one label per individual (%d), got shape %s' % (n_all, garr.shape))
        if garr.dtype.kind == 'f':
            ok &= np.isfinite(garr)
    used = np.flatnonzero(ok)
    n = len(used)
    if n < n_all:
        say('%d of %d individuals have the phenotype and every covariate observed' % (n, n_all))
    if n < 10:
        raise ValueError('there are <10 individuals in analysis.')
    Qm, cnames = orthonormalize_covariates(Xm[used], cnames, say)
    Yu = Y[used]
    R = Yu - Qm @ (Qm.T @ Yu) if Qm.shape[1] else Yu.copy()
    c_cols = Qm.shape[1]
    gsub = None if groups is None else np.asarray(groups)[used]
    bsub = blocks
    if blocks is not None and not isinstance(blocks, str) and np.shape(blocks) == (n_all,):
        bsub = np.asarray(blocks)[used]
    block, B, bmethod = resolve_blocks(n, gsub, bsub, n_blocks)

    # the union of regressors (one per distinct spec object)
    uid, mats, dvec, uname, model_ix = {}, [], [], [], []
    nodiag = []
    for mname, items in models:
        comps = [nm for nm, _ in items]
        darg = _diag_arg(diag, comps, n_all)
        ix = []
        for nm, spec in items:
            key = (id(spec), nm) if _is_triple(spec) else id(spec)   # a table's diag goes by name
            if key not in uid:
                Dx, dx, had = _dense_matrix(spec, nm, n_all, used, darg[nm], nthr)
                uid[key] = len(mats)
                mats.append(Dx)
                dvec.append(dx)
                uname.append(nm)
                if not had:
                    nodiag.append(nm)
            ix.append(uid[key])
        model_ix.append(ix)
    if nodiag:
        say('no diagonal for %s: taken as 0 (var_e then holds their self terms; pass diag=)'
            % ', '.join(sorted(set(nodiag))))
    masks = [sum(1 << a for a in set(ix)) for ix in model_ix]
    say('dense path: %d regressor matrices for %d model(s), n = %d, %d threads'
        % (len(mats), len(models), n, nthr))
    t0 = time.time()
    DMo = _DenseMoments(mats, dvec, Qm, R, block, B, nthr, masks)
    say('dense path: moments in %.1f s' % (time.time() - t0))
    for (mname, items), ix in zip(models, model_ix):
        empty = [nm for (nm, _), a in zip(items, ix) if DMo.nnz[a] == 0]
        if empty:
            raise ValueError('no pair of the set has a nonzero value of %s (every such pair is outside '
                             'the set or left out by exclude_within / exclude_pairs): drop the '
                             'component or keep its pairs' % ', '.join(empty))
    n_pairs = n * (n - 1) // 2
    dof = n - c_cols
    shared_msgs = list(msgs)
    log_line = say
    out = {}
    for mi, ((mname, items), ix) in enumerate(zip(models, model_ix)):
        comps = [nm for nm, _ in items]
        M, DM, q, Dq = DMo.model(ix)
        exact = None
        if se == 'sandwich' and int(n_probes) == 0:
            if n > _EXACT_SANDWICH_MAX_N:
                raise ValueError('the exact sandwich (n_probes=0) is for n <= %d' % _EXACT_SANDWICH_MAX_N)
            exact = ([mats[a] for a in ix], [mats[a] - np.diag(dvec[a]) for a in ix])

        def sandwich(Theta, probes, sseed, ix=ix, M=M, exact=exact):
            fresh = DMo._G is None and probes > 0
            t1 = time.time()
            cov = DMo.sandwich(ix, Theta, M, dof, probes, sseed, exact)
            if fresh:
                log_line('dense path: sandwich probe products in %.1f s' % (time.time() - t1))
            return cov

        def cross(Theta, ix=ix):
            return DMo.cross(ix, Theta)
        mmsgs = list(shared_msgs)

        def say_m(*a, mmsgs=mmsgs):
            line = ' '.join(str(x) for x in a)
            mmsgs.append(line)
            if log is not None:
                log(line)
        out[mname] = _finish(comps=comps, cnames=cnames, n=n, n_pairs=n_pairs,
                             n_stored=int(DMo.n_stored[mi]), n_stored_all=int(DMo.n_stored[mi]),
                             mode='all', M=M, DM=DM, q=q, Dq=Dq, R=R, block=block, B=B,
                             bmethod=bmethod, se=se, n_probes=n_probes, seed=seed, sandwich=sandwich,
                             cross=cross, used=used, msgs=mmsgs, say=say_m, log=log, multi=multi,
                             c_cols=c_cols, dvec=[dvec[a] for a in ix], lr_names=[], t_start=t_start,
                             path='dense')
    return out


def fit_pairs_models(models, y, X=None, *, dense=None, n_threads=None, log=None, **kw):
    """`fit_pairs` of several models on one phenotype set, sharing the work on the regressors
    they have in common.  Returns {model: result} ({model: list of T results} for (n, T) y),
    each equal (to rounding) to `fit_pairs(models[model], y, X, **kw)`.

    models      {model: regressors}, each as fit_pairs takes them (a dict {name: spec}, a list,
                a SparseGRMs).  A spec object (the same matrix, by identity) used by several
                models is one regressor of the union
    dense       None ('auto'), True or False, as in fit_pairs.  On the dense path the models
                share one pass over the union's matrices (the Gram sums, the phenotype sums,
                their block deletions and cross-block pair sums) and one set of sandwich probe
                products; each model then takes its own submatrices and a small contraction.
                Otherwise each model is fitted by fit_pairs in turn
    **kw        the other arguments of fit_pairs (the same for every model)"""
    names = kw.pop('names', None)
    if names is not None or kw.pop('grm_names', None) is not None:
        raise ValueError('fit_pairs_models takes the component names from each model')
    y = np.asarray(y, dtype=np.float64)
    n_all = y.shape[0]
    mitems = [(str(m), _components(regs, None)) for m, regs in models.items()]
    if not mitems:
        raise ValueError('no models')
    use = [_dense_choice(dense, items, n_all, kw.get('pairs'), kw.get('exclude_within'),
                         kw.get('exclude_pairs'), kw.get('low_rank')) for _, items in mitems]
    if all(use):
        dk = {k: v for k, v in kw.items() if k not in ('pairs', 'exclude_within', 'exclude_pairs', 'low_rank')}
        return _fit_dense(mitems, y, X, log=log, n_threads=n_threads,
                          **_dense_kw(dk))
    return {m: fit_pairs(dict(items), y, X, dense=dense, n_threads=n_threads, log=log, **kw)
            for m, items in mitems}


def _dense_kw(kw):
    allowed = dict(diag=None, groups=None, blocks=None, n_blocks=100, se='sandwich', n_probes=200,
                   seed=0, add_intercept=True, covariate_names=None)
    bad = set(kw) - set(allowed)
    if bad:
        raise TypeError('unexpected arguments: %s' % ', '.join(sorted(bad)))
    allowed.update(kw)
    return allowed
