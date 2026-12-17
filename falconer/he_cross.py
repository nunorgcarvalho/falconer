"""Haseman-Elston regression of several traits at once: the genetic variance of every trait
and the genetic covariance of every pair of traits, with jackknife standard errors that hold
jointly over all of them.

    from falconer import he
    res = he.fit_cross([K], Y, X)                         # dense relationship matrices
    res = he.fit_cross_streaming(bed, Y, X)               # straight from genotypes
    res.get('cov', 'grm1', ('height', 'bmi')), res.get('rg_g', None, ('height', 'bmi'))
    res.jackknife_cov([('rg_g', None, ('height', 'bmi')), ('h2', None, ('height',))])
    res = he.merge_cross([job1, job2, job3])              # fits of trait subsets, combined

Model
-----
For traits a and b observed on the same people, cov(y_a, y_b') = sum_k C_k,ab K_k +
C_e,ab I, the multi-trait model of `falconer.greml.fit` (C_k,aa is trait a's variance
component of `he.fit`).  Each trait keeps its own sample: the individuals with that trait and
every covariate observed.  Trait a is residualized on the covariates (and an intercept)
within its own sample, r_a = P_a y_a, where P_a = D_a - U_a U_a' is the projection off the
covariates restricted to that sample (D_a the 0/1 indicator of the sample, U_a an
orthonormal basis of the covariates there).  For every pair of traits and every symmetric
test matrix A,

    E[r_a' A r_b]  =  sum_k C_k,ab tr(A P_a K_k P_b)  +  C_e,ab tr(A P_a P_b)

exactly, whatever the two samples are.  Taking A = A_k (one per component) and A = I gives a
square system per pair of traits, solved for (C_1,ab ... C_K,ab, C_e,ab).  With
diagonal=False (default) A_k = K_k with its diagonal set to zero, so the genetic terms are
identified only by products of two different people's values, as in `he.fit`; with
diagonal=True A_k = K_k.  For a = b these are exactly the equations of `he.fit` (and, with
the same probes, of `he.fit_streaming`), so a trait's own estimates are those of the
single-trait fit.  No individual is dropped because some other trait is missing; pass
`sample=` to restrict every trait to a common set instead.

Without covariates and without an intercept (X=None, add_intercept=False), and with
diagonal=False, the genetic covariance of a pair of traits with one relationship matrix is
sum_{i != j} y_a,i K_ij y_b,j / sum_{i != j} K_ij^2 over the people with a (i) and b (j): the
regression through the origin of cross-trait products on relatedness.  That is the form to
use for a matrix (and traits) from which the covariates were already taken out (see
`falconer.grm.project_covariates`).

Derived quantities, for each trait pair: the total genetic covariance cov_g = sum_k C_k,
the genetic correlation per component rg[k] = C_k,ab / sqrt(C_k,aa C_k,bb), of the total
genetic effects rg_g, of the errors rg_e; for each trait, h2 per component (the share of the
sum of its variance components) and their sum.  A correlation is NaN when either variance
is not positive.

Standard errors: delete-one-block jackknife
-------------------------------------------
Every estimate comes with its delete-one-block values (`loo_var`, blocks x traits x traits x
(K + 1)), all over the same blocks, so the jackknife covariance of any set of estimates, and
the SE of any function of them (a difference of genetic correlations, an average over pairs
of traits), follows from the same arrays: see `loo` and `jackknife_cov`.  The Gaussian
sandwich of `he.fit` gives one pair's covariance cheaply, but its covariance across pairs
needs a fourth-moment trace for every pair of pairs; the jackknife gives all of them at once.

* `fit_cross` (dense matrices): blocks of **individuals**.  Deleting a block removes every
  pair of people that involves one of its members from every sum, with the full-sample
  projections kept, exactly as `he.fit`'s jackknife (so one trait's delete-one-block values
  are those of `he.fit` with se='jackknife').  Blocks are contiguous runs in the order
  given, whole groups (`groups=`), or given directly (`blocks=`).  As noted for `he.fit`, in
  samples of nearly unrelated people this jackknife tends to overstate the SE somewhat.
* `fit_cross_streaming` (genotypes): blocks of **SNPs** (contiguous, in the order given),
  the randomized Haseman-Elston jackknife of RHE-mc.  Every sum of the estimator is a sum over
  SNP blocks, and the delete-one-block estimates are recomputed from the sums with one block
  removed, with the same probes.  What it captures: the variation of the estimates due to
  which SNPs (and so which pieces of the genome) carry the genetic signal, which for
  polygenic traits in unrelated samples is how the sampling error of HE regression arises.
  What it does not capture: variation due to the particular people sampled when it is not
  reflected across SNP blocks (phenotype variance carried by close relatives, whose
  relatedness is the same in every block, or non-Gaussian phenotypes); nor the Monte Carlo
  noise of the random probes (small: see below).  Check it by simulation for a new design
  (tests/api/test_he_cross_api.py does so for unrelated people).

Computation
-----------
The equations of one pair of traits depend on the two samples only through their indicator
vectors and covariate bases, so traits with the same sample share all of the work; the
system is assembled for every pair of samples (sample groups) and solved for every pair of
traits.  The pieces are

    r_a' K r_b, r_a' D r_b        products of the residualized traits
    tr(K P_a P_b), tr(D P_a P_b)  indicator vectors, diag(K), U' K U and the rows of K U
    tr(K_k P_a K_l P_b)           the one quadratic trace

`fit_cross` computes all of them exactly from the dense matrices (time O(n^2 (C + T + G))
for n people, T traits, G sample groups and C covariate columns over the groups; the
jackknife adds about as much again).  `fit_cross_streaming` computes them from the
standardized genotypes Z (K = Z Z' / m) without an n x n matrix: the products with K are
Z (Z' X) for the columns X = [r_a | U_g | P_g z], every term except the quadratic trace is
exact, and tr(K_k P_a K_l P_b) is estimated from Rademacher probes z (common to all groups)
as the mean of (K_k P_b z)' P_a (K_l P_b z), averaged over the two orders of the pair.  For
one trait (or traits sharing one sample) these are the probes and terms of
`he.fit_streaming`.  At biobank scale the probe noise in this trace is about 1e-3 of its
value at 10 probes, far below the sampling SE.  Cost: one pass of Z' over T + C + G B
columns, one pass of Z over C + G B columns and a second pass of Z over the G B probe columns
(the jackknife; the covariate terms are linear in each block's products and are collected in
the first), for B probes; see `fit_cross_streaming`.  The products with Z are formed for a batch of sample groups at a
time, as many as `max_memory_gb` allows, and reduced at once to G x G statistics, so memory
beyond the genotypes and the stored projections Z' X scales with the batch.

Large analyses split by trait
-----------------------------
A pair of traits needs only its own two samples, so an analysis can also be split into jobs
over subsets of the traits (every pair in at least one job) and recombined with
`merge_cross`.  The jobs must be defined on the same individuals (`individuals=`; by default
each fit uses the people with at least one of its traits) with the same blocks (and, from
genotypes, the same probes); their delete-one-block values then line up block by block and
the combined result's jackknife covariances hold across jobs.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ._tools import import_tool
from .greml import _as_grmset
from .results import Result
from .threads import available_cpus, blas_threads

__all__ = ['HECrossResult', 'fit_cross', 'fit_cross_streaming', 'merge_cross']

_CHUNK_DOUBLES = 1 << 22        # an n-wide temporary of about 32 MB
_KERNEL_COLUMNS = 256           # columns per call of the genotype kernel


# --------------------------------------------------------------------------
# result
# --------------------------------------------------------------------------
@dataclass
class HECrossResult(Result):
    """The result of `fit_cross` and `fit_cross_streaming`.

    Arrays over traits are symmetric in their two trait axes.  K components (GRMs or genotype
    sets) are followed by the error term on the last axis of `var`.

    traits, components, covariates   names
    n            (T,) individuals per trait; n_pairs (T, T) individuals with both traits
    var          (T, T, K + 1) C_k,ab per component, then C_e,ab (original units)
    var_se       jackknife SEs of var
    loo_var      (B, T, T, K + 1) delete-one-block estimates of var
    cov_g        (T, T) total genetic covariance sum_k C_k; cov_g_se
    rg           (T, T, K + 2) genetic correlation per component, of the errors, of the total
                 genetic effects (NaN on the diagonal and where a variance is not positive);
                 rg_se
    pve          (T, K + 1) each trait's variance components as shares of their sum; pve_se
    h2           (T,) sum of the genetic shares; h2_se
    M, q         (G, G, K + 1, K + 1) the equations of every pair of sample groups and
                 (T, T, K + 1) the right-hand sides; group (T,) each trait's sample group
    block_unit   'individuals' (fit_cross) or 'sites' (fit_cross_streaming); n_blocks

    table() rows (param, label, traits), as `falconer.greml`: ('var', c, (t,)), ('var_e',
    None, (t,)), ('cov', c, (t, u)), ('cov_e', None, (t, u)), ('cov_g', None, (t, u)),
    ('h2', c, (t,)), ('h2', None, (t,)), ('rg', c, (t, u)), ('rg_e', None, (t, u)),
    ('rg_g', None, (t, u)), for t before u in input order.
    """
    traits: list
    components: list
    covariates: list
    n: np.ndarray
    n_pairs: np.ndarray
    var: np.ndarray
    var_se: np.ndarray
    loo_var: np.ndarray
    cov_g: np.ndarray
    cov_g_se: np.ndarray
    rg: np.ndarray
    rg_se: np.ndarray
    pve: np.ndarray
    pve_se: np.ndarray
    h2: np.ndarray
    h2_se: np.ndarray
    diagonal: bool
    block_unit: str
    n_blocks: int
    M: np.ndarray = None
    q: np.ndarray = None
    group: np.ndarray = None
    n_probes: int = 0
    seed: object = None
    n_sites: list = None
    individuals: np.ndarray = field(default=None, repr=False)

    _dict_exclude = ('individuals', 'loo_var', 'M')

    # ---- derived quantities, from any set of variance components ----
    @staticmethod
    def _derive(var):
        """var (..., T, T, K + 1) -> dict of cov_g (..., T, T), rg (..., T, T, K + 2),
        pve (..., T, K + 1), h2 (..., T)."""
        K = var.shape[-1] - 1
        cov_g = var[..., :K].sum(axis=-1)
        parts = np.concatenate([var, cov_g[..., None]], axis=-1)              # (..., T, T, K + 2)
        dg = np.diagonal(parts, axis1=-3, axis2=-2)                           # (..., K + 2, T)
        dg = np.moveaxis(dg, -1, -2)                                          # (..., T, K + 2)
        with np.errstate(invalid='ignore', divide='ignore'):
            pos = np.where(dg > 0, dg, np.nan)
            rg = parts / np.sqrt(pos[..., :, None, :] * pos[..., None, :, :])
            own = np.diagonal(var, axis1=-3, axis2=-2)                        # (..., K + 1, T)
            own = np.moveaxis(own, -1, -2)                                    # (..., T, K + 1)
            tot = own.sum(axis=-1, keepdims=True)
            pve = own / tot
            h2 = own[..., :K].sum(axis=-1) / tot[..., 0]
        T = var.shape[-2]
        idx = np.arange(T)
        rg[..., idx, idx, :] = np.nan
        return dict(cov_g=cov_g, rg=rg, pve=pve, h2=h2)

    def _entries(self):
        """[(param, label, traits, array, index)]: every row of table(), with the array of
        `_derive` (or 'var') and the index into it."""
        T, K = len(self.traits), len(self.components)
        comps, tr = self.components, self.traits
        out = []
        for a in range(T):
            for k in range(K):
                out.append(('var', comps[k], (tr[a],), 'var', (a, a, k)))
            out.append(('var_e', None, (tr[a],), 'var', (a, a, K)))
        for a in range(T):
            for b in range(a + 1, T):
                ts = (tr[a], tr[b])
                for k in range(K):
                    out.append(('cov', comps[k], ts, 'var', (a, b, k)))
                out.append(('cov_e', None, ts, 'var', (a, b, K)))
                out.append(('cov_g', None, ts, 'cov_g', (a, b)))
        for a in range(T):
            for k in range(K):
                out.append(('h2', comps[k], (tr[a],), 'pve', (a, k)))
            out.append(('h2', None, (tr[a],), 'h2', (a,)))
        for a in range(T):
            for b in range(a + 1, T):
                ts = (tr[a], tr[b])
                for k in range(K):
                    out.append(('rg', comps[k], ts, 'rg', (a, b, k)))
                out.append(('rg_e', None, ts, 'rg', (a, b, K)))
                out.append(('rg_g', None, ts, 'rg', (a, b, K + 1)))
        return out

    def _arrays(self, var):
        d = self._derive(var)
        d['var'] = var
        return d

    def _params(self):
        full, loo = self._arrays(self.var), self._arrays(self.loo_var)
        for param, lab, ts, arr, idx in self._entries():
            yield (param, lab, ts, float(full[arr][idx]),
                   float(_jk_se(np.asarray(loo[arr][(slice(None),) + idx], dtype=float))))

    def _find(self, key):
        for param, lab, ts, arr, idx in self._entries():
            if isinstance(key, str):
                if _name(param, lab, ts) == key:
                    return arr, idx
            else:
                p, l, t = key
                t = tuple(t)
                if p == param and l == lab and (ts == t or (len(t) == 2 and ts == t[::-1])):
                    return arr, idx
        raise KeyError('no estimate %r; see table() for the names' % (key,))

    def loo(self, key):
        """Delete-one-block values (B,) of one estimate, given as its display name
        ('rg_g(a,b)') or as (param, label, traits)."""
        arr, idx = self._find(key)
        return np.asarray(self._arrays(self.loo_var)[arr][(slice(None),) + idx], dtype=float)

    def jackknife_cov(self, keys):
        """Jackknife covariance matrix of several estimates (display names or (param,
        label, traits)), from their delete-one-block values over the same blocks.  For a
        function f of the estimates, apply f to each block's values (`loo`) and take
        sqrt((B - 1) / B sum (f_b - mean f)^2)."""
        loo = self._arrays(self.loo_var)
        cols = []
        for key in keys:
            arr, idx = self._find(key)
            cols.append(loo[arr][(slice(None),) + idx])
        L = np.column_stack(cols)
        B = L.shape[0]
        D = L - L.mean(axis=0)
        return (B - 1) / B * D.T @ D


def _name(param, label, traits):
    from .results import estimate_name
    return estimate_name(param, label, traits)


def _jk_se(L):
    """Jackknife SE over the first axis (blocks)."""
    B = L.shape[0]
    return np.sqrt((B - 1) / B * ((L - L.mean(axis=0)) ** 2).sum(axis=0))


# --------------------------------------------------------------------------
# the equations of every pair of sample groups, from their sufficient statistics
# --------------------------------------------------------------------------
def _segments(U_cols):
    """Column slices of each group in the stacked covariate bases."""
    out, lo = [], 0
    for c in U_cols:
        out.append(slice(lo, lo + c))
        lo += c
    return out


def _onehot(seg, G):
    """(C, G) indicator of each covariate column's sample group."""
    C = seg[-1].stop if seg else 0
    E = np.zeros((C, G))
    for g, s in enumerate(seg):
        E[s, g] = 1.0
    return E


def _block_sum(A, B, E):
    """[g, h] = sum of A * B (elementwise) over the rows of group g and the columns of group h;
    E the (C, G) indicator of `_onehot`."""
    return E.T @ (A * B) @ E


def _group_rowsum(X, seg):
    """(n, G): row sums of X over each group's columns."""
    out = np.zeros((X.shape[0], len(seg)))
    for g, s in enumerate(seg):
        if s.stop > s.start:
            out[:, g] = X[:, s].sum(axis=1)
    return out


def _reduce_n(m, w, d, u):
    """The statistics of `_assemble` that need only n-vectors: b0, bd, bdd, xu, xdu."""
    K = d.shape[0]
    mt = w[:, None] * m
    md = [mt * d[k][:, None] for k in range(K)]
    return dict(b0=mt.T @ m, xu=mt.T @ u,
                bd=np.array([md[k].T @ m for k in range(K)]),
                bdd=np.array([[(md[k] * d[l][:, None]).T @ m for l in range(K)] for k in range(K)]),
                xdu=np.array([mt.T @ (d[k][:, None] * u) for k in range(K)]))


def _lows(UU, UKU, UDU, UDw, UKUt, E):
    """The block sums of `_assemble` (the covariate parts of the traces)."""
    K = UKU.shape[0]
    return dict(L_UU_Dw=_block_sum(UU, UDw, E),
                L_UKU_Dw=np.array([_block_sum(UKU[k], UDw, E) for k in range(K)]),
                L_UDU_Dw=np.array([_block_sum(UDU[k], UDw, E) for k in range(K)]),
                L_UU_KUt=np.array([_block_sum(UU, UKUt[l], E) for l in range(K)]),
                L_UDU_KUt=np.array([[_block_sum(UDU[k], UKUt[l], E) for l in range(K)] for k in range(K)]))


def _assemble(st, diagonal):
    """The equations (M (G, G, K + 1, K + 1), q (T, T, K + 1)) of every pair of sample groups.
    Row a of M is the test matrix A_a (A_k = K_k, minus its diagonal D_k unless diagonal;
    A_e = I), column l the component (K_l, or I for the error).  With w the weights of the
    individuals kept (all ones for the full sample and for a deleted block of SNPs; zero for
    the members of a deleted block of individuals), Dw = diag(w) and the full-sample
    projections P_g = D_g - U_g U_g' (D_g = diag(m_g)):

        M[a, l] = tr(P_g A_a P_h Dw K_l Dw),   M[a, e] = sum_i w_i (P_g A_a P_h)_ii,
        q[a, b] = (w r_a)' A (w r_b),

    so a deleted block of individuals loses every pair of people with a member in it, on the
    side of the components, as in `he.fit`.  Expanding P_g and P_h, every entry is a sum of
    the G x G statistics in st (x' = x + x.T):

        M[e, e] = b0 - xu'           + L_UU_Dw
        M[e, l] = bd[l] - xvt[l]'    + L_UU_KUt[l]
        M[k, e] = bd[k] - xv[k]'     + L_UKU_Dw[k]  - (bd[k] - xdu[k]' + L_UDU_Dw[k])
        M[k, l] = TKK[k, l]                         - (bdd[k, l] - xdvt[k, l]' + L_UDU_KUt[k, l])

    with mt = w m and d_k = diag(K_k):  b0 = mt' m, bd[k] = (mt d_k)' m, bdd[k, l] =
    (mt d_k d_l)' m, xu = mt' u, xdu[k] = mt' (d_k u), xv[k] = mt' v_k, xvt[l] = mt' vt_l,
    xdvt[k, l] = (mt d_k)' vt_l, where u, v_k and vt_l (n, G) are the row sums over each
    group's columns of U * U, U * K_k U and U * K_l Dw U; the block sums L_A_B[g, h] = sum
    of (U_g' A U_h) * (U_g' B U_h) for A, B among UU = U'U, UKU = U' K U, UDU = U' D U, UDw =
    U' Dw U, UKUt = U' Dw K Dw U; and TKK[k, l] = tr(P_g K_k P_h Dw K_l Dw).  The bracketed
    terms (the diagonals of the test matrices) are left out with diagonal=True.  q comes from
    RR = R' Dw R, RKR[k] = R' Dw K_k Dw R and RDR[k] = R' Dw D_k R."""
    K, G = st['bd'].shape[0], st['b0'].shape[0]

    def sym(x):
        return x + np.swapaxes(x, -1, -2)

    nd = 0.0 if diagonal else 1.0
    E = K
    M = np.zeros((G, G, K + 1, K + 1))
    M[:, :, E, E] = st['b0'] - sym(st['xu']) + st['L_UU_Dw']
    for l in range(K):
        M[:, :, E, l] = st['bd'][l] - sym(st['xvt'][l]) + st['L_UU_KUt'][l]
    for k in range(K):
        M[:, :, k, E] = (st['bd'][k] - sym(st['xv'][k]) + st['L_UKU_Dw'][k]
                         - nd * (st['bd'][k] - sym(st['xdu'][k]) + st['L_UDU_Dw'][k]))
        for l in range(K):
            M[:, :, k, l] = st['TKK'][k, l] - nd * (st['bdd'][k, l] - sym(st['xdvt'][k, l])
                                                     + st['L_UDU_KUt'][k, l])
    T = st['RR'].shape[0]
    q = np.zeros((T, T, K + 1))
    for k in range(K):
        q[:, :, k] = st['RKR'][k] - nd * st['RDR'][k]
    q[:, :, E] = st['RR']
    return M, q


def _safe_div(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den > 0)


def _coalesced_ratios(okf, m, group):
    """Per-trait-pair exact overlap and pair-count ratios against each pair's coalesced
    sample groups."""
    n_t = okf.sum(axis=0)                                                          # (T,)
    n_ab = okf.T @ okf                                                             # (T, T)
    n_g = m.sum(axis=0)                                                            # (G,)
    n_gh = m.T @ m                                                                 # (G, G)
    ga, gb = group[:, None], group[None, :]
    ng_a, ng_b, ng_ab = n_g[ga], n_g[gb], n_gh[ga, gb]
    na, nb = n_t[:, None], n_t[None, :]
    r_ov = _safe_div(n_ab, ng_ab)
    r_off = _safe_div(na * nb - n_ab, ng_a * ng_b - ng_ab)
    r_ua = _safe_div(_safe_div(n_ab, na), _safe_div(ng_ab, ng_a))
    r_ub = _safe_div(_safe_div(n_ab, nb), _safe_div(ng_ab, ng_b))
    return dict(n_ab=n_ab, ga=ga, gb=gb, r_ov=r_ov, r_off=r_off, r_ua=r_ua, r_ub=r_ub,
                r_uu=r_ua * r_ub)


def _assemble_coalesced(st, diagonal, ratios, bd_pair, bdd_pair=None):
    """Per-pair equations M (T, T, K + 1, K + 1), q (T, T, K + 1) from coalesced group
    statistics `st`, exact pairwise observed counts/overlaps (`ratios`), and exact per-pair
    diagonal sums `bd_pair` (and `bdd_pair` when diagonal=True)."""
    K = st['bd'].shape[0]
    T = st['RR'].shape[0]
    ga, gb = ratios['ga'], ratios['gb']
    r_ov, r_off = ratios['r_ov'], ratios['r_off']
    r_ua, r_ub, r_uu = ratios['r_ua'], ratios['r_ub'], ratios['r_uu']
    E = K
    M = np.zeros((T, T, K + 1, K + 1))

    xu = st['xu']
    M[:, :, E, E] = (ratios['n_ab']
                     - r_ub * xu[ga, gb] - r_ua * xu[gb, ga]
                     + r_uu * st['L_UU_Dw'][ga, gb])
    for k in range(K):
        xdu = st['xdu'][k]
        diag_ke = (bd_pair[k]
                   - r_ub * xdu[ga, gb] - r_ua * xdu[gb, ga]
                   + r_uu * st['L_UDU_Dw'][k][ga, gb])
        dxv = st['xv'][k] - xdu
        off_ke_g = -(dxv + dxv.T) + (st['L_UKU_Dw'][k] - st['L_UDU_Dw'][k])
        off_ke = r_ov * off_ke_g[ga, gb]
        M[:, :, E, k] = diag_ke + off_ke
        M[:, :, k, E] = (diag_ke + off_ke) if diagonal else off_ke
    for k in range(K):
        for l in range(K):
            xdvt = st['xdvt'][k, l]
            diag_kl_g = st['bdd'][k, l] - (xdvt + xdvt.T) + st['L_UDU_KUt'][k, l]
            off_kl_g = st['TKK'][k, l] - diag_kl_g
            val = r_off * off_kl_g[ga, gb]
            if diagonal:
                val = (val + bdd_pair[k, l]
                       - r_ub * xdvt[ga, gb] - r_ua * xdvt[gb, ga]
                       + r_uu * st['L_UDU_KUt'][k, l][ga, gb])
            M[:, :, k, l] = val
    nd = 0.0 if diagonal else 1.0
    q = np.zeros((T, T, K + 1))
    for k in range(K):
        q[:, :, k] = st['RKR'][k] - nd * st['RDR'][k]
    q[:, :, E] = st['RR']
    return M, q


def _solve_pairs(M, q, group=None):
    """theta (T, T, K + 1) from each pair's system M[g(a), g(b)] theta = q[a, b] (or M[a, b]
    when group is None; NaN where a system is singular)."""
    A = M if group is None else M[group[:, None], group[None, :]]                  # (T, T, K + 1, K + 1)
    T = q.shape[0]
    try:
        out = np.linalg.solve(A, q[..., None])[..., 0]
    except np.linalg.LinAlgError:
        out = np.full(q.shape, np.nan)
        for a in range(T):
            for b in range(a, T):
                try:
                    out[a, b] = np.linalg.solve(A[a, b], q[a, b])
                except np.linalg.LinAlgError:
                    pass
    low = np.tril_indices(T, -1)
    out[low] = np.swapaxes(out, 0, 1)[low]                                         # exactly symmetric
    return out


# --------------------------------------------------------------------------
# inputs: samples, groups, covariate bases, residualized traits
# --------------------------------------------------------------------------
def _mask(x, n_all, what):
    x = np.asarray(x)
    if x.shape != (n_all,) or x.dtype != bool:
        raise ValueError('%s must be a boolean array with one value per individual (%d)' % (what, n_all))
    return x


def _setup(Y, X, n_all, traits, add_intercept, covariate_names, sample, individuals, say):
    """Common input handling.  Returns dict(keep (n,) rows used (`individuals`, by default the
    union of the samples), names, Y (n, T) on keep, ok (n, T) samples, X (n, c) on keep,
    cnames)."""
    inout = import_tool('fastgreml', 'inout')
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or Y.shape[0] != n_all:
        raise ValueError('Y must be (n, T) with one row per individual (%d), got shape %s' % (n_all, Y.shape))
    T = Y.shape[1]
    names = ['y%d' % (t + 1) for t in range(T)] if traits is None else [str(t) for t in traits]
    if len(names) != T or len(set(names)) != T:
        raise ValueError('traits must give %d distinct names' % T)
    if X is None:
        X = np.zeros((n_all, 0))
        cnames = []
    else:
        X = np.asarray(X, dtype=np.float64)
        X = X[:, None] if X.ndim == 1 else X
        if X.shape[0] != n_all:
            raise ValueError('X must have one row per individual (%d), got %s' % (n_all, X.shape))
        cnames = list(covariate_names) if covariate_names is not None else \
            ['x%d' % (j + 1) for j in range(X.shape[1])]
        if len(cnames) != X.shape[1]:
            raise ValueError('covariate_names must name each column of X')
    if add_intercept:
        X = np.column_stack([np.ones(n_all), X])
        cnames = ['intercept'] + cnames
    ok = np.isfinite(Y) & np.all(np.isfinite(X), axis=1)[:, None]
    if sample is not None:
        if isinstance(sample, str):
            if sample != 'common':
                raise ValueError("sample must be None, 'common' or a boolean array, got %r" % (sample,))
            restrict = ok.all(axis=1)
        else:
            restrict = _mask(sample, n_all, 'sample')
        ok &= restrict[:, None]
    if individuals is None:
        keep = np.flatnonzero(ok.any(axis=1))
    else:
        used = _mask(individuals, n_all, 'individuals')
        ok &= used[:, None]
        keep = np.flatnonzero(used)
    for t in range(T):
        if ok[:, t].sum() < 10:
            raise ValueError('trait %s has <10 individuals in analysis.' % names[t])
    if len(keep) < n_all:
        say('%d of %d individuals used%s' % (len(keep), n_all, ' (at least one trait and every covariate '
                                              'observed)' if individuals is None else ''))
    Xk = X[keep]
    okk = ok[keep]
    Xk[~okk.any(axis=1)] = 0.0                       # people in no sample (individuals=) carry no covariate
    if Xk.shape[1]:
        sel = okk.any(axis=1)
        _, kept = inout.independent_columns(Xk[sel], list(range(Xk.shape[1])), say)
        Xk, cnames = Xk[:, kept], [cnames[i] for i in kept]
    return dict(keep=keep, names=names, Y=Y[keep], ok=okk, X=Xk, cnames=cnames)


def _build_bases(m, X):
    """Orthonormal covariate bases U (n, C) and column counts [c_g] for group masks m (n, G)."""
    from scipy.linalg import qr
    n, G = m.shape
    bases, cols = [], []
    for g in range(G):
        rows = np.flatnonzero(m[:, g] > 0)
        Ug = np.zeros((n, 0))
        if X.shape[1] and len(rows):
            Qg, Rg = qr(X[rows], mode='economic')
            dg = np.abs(np.diag(Rg))
            keepc = dg > 1e-10 * (dg.max() if len(dg) else 1.0)
            Ug = np.zeros((n, int(keepc.sum())))
            Ug[rows] = Qg[:, keepc]
        bases.append(Ug)
        cols.append(Ug.shape[1])
    U = np.hstack(bases) if bases else np.zeros((n, 0))
    return U, cols


def _groups(ok, X):
    """Sample groups (traits with the same sample), their indicator vectors, orthonormal
    covariate bases and each trait's group.  Returns (group (T,), m (n, G), U (n, C),
    U_cols [c_g])."""
    n, T = ok.shape
    keys, group = {}, np.zeros(T, dtype=np.int64)
    for t in range(T):
        kb = np.packbits(ok[:, t]).tobytes()
        if kb not in keys:
            keys[kb] = len(keys)
        group[t] = keys[kb]
    G = len(keys)
    m = np.zeros((n, G))
    for t in range(T):
        m[:, group[t]] = ok[:, t]
    U, cols = _build_bases(m, X)
    return group, m, U, cols


def _cluster_groups(ok, X, max_missing_diff):
    """Cluster traits whose observed-sample masks differ from a shared group reference mask by
    at most `max_missing_diff` (with every member mask a subset of its group reference mask).

    Near-complete masks (missing <= max_missing_diff of the n analysis individuals) with at
    least two distinct masks share the full-cohort reference mask 1_n so overlapping trait
    subsets on the same `individuals=` receive identical group bases and probes (preserving
    `merge_cross` agreement).  Sub-cohort / sex-specific masks are clustered greedily by their
    union mask; any singleton cluster keeps its exact sample mask.

    Returns (group (T,), m (n, G), U (n, C), cols [c_g], G_exact, coalesced)."""
    n, T = ok.shape
    keys, exact_group, uniq_masks, first_trait = {}, np.zeros(T, dtype=np.int64), [], []
    for t in range(T):
        kb = np.packbits(ok[:, t]).tobytes()
        if kb not in keys:
            keys[kb] = len(keys)
            uniq_masks.append(ok[:, t])
            first_trait.append(t)
        exact_group[t] = keys[kb]
    G0 = len(uniq_masks)
    if max_missing_diff <= 0.0 or G0 <= 1:
        m = np.zeros((n, G0))
        for k, mk in enumerate(uniq_masks):
            m[:, k] = mk
        U, cols = _build_bases(m, X)
        return exact_group, m, U, cols, G0, False

    U_arr = np.asarray(uniq_masks, dtype=bool)
    sizes = U_arr.sum(axis=1)
    clusters = []
    assigned = set()
    near_full = [k for k in range(G0) if (n - int(sizes[k])) / float(n) <= max_missing_diff]
    if len(near_full) >= 2:
        clusters.append(dict(members=list(near_full), mask=np.ones(n, dtype=bool),
                             min_size=int(sizes[near_full].min()), anchor=True))
        assigned.update(near_full)
    rem = sorted([k for k in range(G0) if k not in assigned], key=lambda k: (-int(sizes[k]), k))
    for k in rem:
        mk = U_arr[k]
        sk = int(sizes[k])
        best_idx = None
        best_gap = None
        best_cand = None
        best_ms = None
        for idx, cl in enumerate(clusters):
            if cl['anchor']:
                continue
            cand = cl['mask'] | mk
            nc = int(cand.sum())
            ms = min(cl['min_size'], sk)
            if nc > 0 and (nc - ms) / float(nc) <= max_missing_diff:
                gap = nc - ms
                if best_gap is None or gap < best_gap:
                    best_idx, best_gap, best_cand, best_ms = idx, gap, cand, ms
        if best_idx is not None:
            cl = clusters[best_idx]
            cl['members'].append(k)
            cl['mask'] = best_cand
            cl['min_size'] = best_ms
        else:
            clusters.append(dict(members=[k], mask=mk.copy(), min_size=sk, anchor=False))

    clusters.sort(key=lambda cl: min(first_trait[k] for k in cl['members']))
    G = len(clusters)
    umap = np.zeros(G0, dtype=np.int64)
    m = np.zeros((n, G))
    for g, cl in enumerate(clusters):
        for k in cl['members']:
            umap[k] = g
        m[:, g] = U_arr[cl['members'][0]] if len(cl['members']) == 1 else cl['mask']
    group = umap[exact_group]
    coalesced = G < G0
    U, cols = _build_bases(m, X)
    return group, m, U, cols, G0, coalesced


def _residuals(Y, ok, group, U, seg):
    """r_a = P_a y_a on its sample, 0 elsewhere (n, T)."""
    R = np.where(ok, Y, 0.0)
    for t in range(Y.shape[1]):
        Ug = U[:, seg[group[t]]]
        if Ug.shape[1]:
            R[:, t] -= Ug @ (Ug.T @ R[:, t])
        R[~ok[:, t], t] = 0.0
    return R


def _residuals_coalesced(Y, ok, m, group, U, seg):
    """Exact per-trait residualization r_t = P_t y_t on each trait's own observed sample O_t,
    zero-padded outside O_t.  Since O_t is a subset of its group reference mask O_g, the column
    space of X[O_t] equals the column space of U_g[O_t], so projecting with (U_g[O_t]' U_g[O_t])^+
    is exact to machine precision without per-trait QR."""
    R = np.zeros_like(Y, dtype=np.float64)
    g_sizes = np.rint(m.sum(axis=0)).astype(np.int64)
    for t in range(Y.shape[1]):
        g = int(group[t])
        ot = ok[:, t]
        Ug = U[:, seg[g]]
        if Ug.shape[1] == 0:
            R[ot, t] = Y[ot, t]
        elif int(ot.sum()) == int(g_sizes[g]):
            yt = np.where(ot, Y[:, t], 0.0)
            yt -= Ug @ (Ug.T @ yt)
            yt[~ot] = 0.0
            R[:, t] = yt
        else:
            Ugt = Ug[ot]
            yt_obs = Y[ot, t]
            Gt = Ugt.T @ Ugt
            evals, evecs = np.linalg.eigh(Gt)
            tol = 1e-10 * (float(evals[-1]) if len(evals) and evals[-1] > 0 else 1.0)
            keepc = evals > tol
            if keepc.any():
                V = evecs[:, keepc]
                coeff = V @ ((V.T @ (Ugt.T @ yt_obs)) / evals[keepc])
                R[ot, t] = yt_obs - Ugt @ coeff
            else:
                R[ot, t] = yt_obs
    return R


def _blocks_of_people(n, n_blocks, groups, blocks):
    """(n,) jackknife block of each individual (see fit_cross)."""
    if blocks is not None:
        _, code = np.unique(np.asarray(blocks), return_inverse=True)
        return code.astype(np.int64)
    if groups is None:
        B = max(2, min(int(n_blocks), n))
        return (np.arange(n) * B // n).astype(np.int64)
    _, code = np.unique(np.asarray(groups), return_inverse=True)
    ng = int(code.max()) + 1 if n else 0
    if ng < 2:
        raise ValueError('groups must define at least two jackknife units')
    B = max(2, min(int(n_blocks), ng))
    return (code * B // ng).astype(np.int64)


def _finish(theta, loo, names, comps, cnames, ok, group, M, q, diagonal, unit, keep, msgs, extra):
    T = len(names)
    B = loo.shape[0]
    der, dloo = HECrossResult._derive(theta), HECrossResult._derive(loo)
    okf = ok.astype(np.float64)
    res = HECrossResult(
        traits=list(names), components=list(comps), covariates=list(cnames),
        n=ok.sum(axis=0).astype(np.int64), n_pairs=(okf.T @ okf).astype(np.int64),
        var=theta, var_se=_jk_se(loo), loo_var=loo, cov_g=der['cov_g'], cov_g_se=_jk_se(dloo['cov_g']),
        rg=der['rg'], rg_se=_jk_se(dloo['rg']), pve=der['pve'], pve_se=_jk_se(dloo['pve']),
        h2=der['h2'], h2_se=_jk_se(dloo['h2']), diagonal=bool(diagonal), block_unit=unit, n_blocks=int(B),
        M=M, q=q, group=group, individuals=keep, messages=msgs, **extra)
    return res


# --------------------------------------------------------------------------
# dense relationship matrices
# --------------------------------------------------------------------------
def _dense_stats(Gs, m, U, R, seg, E, chunk, J=None, cache=None):
    """The statistics of `_assemble` from dense GRMs (a GRMSet on the individuals used).  With
    J (indices of one jackknife block) the members of J get weight 0; `cache` holds the
    full-sample products."""
    K, n = Gs.K, Gs.n
    G, C = m.shape[1], U.shape[1]
    if cache is None:
        d = np.array([Gs.diag(k) for k in range(K)], dtype=np.float64).reshape(K, n)
        KU = [np.asarray(Gs.symv(k, U), dtype=np.float64) if C else np.zeros((n, 0)) for k in range(K)]
        KR = [np.asarray(Gs.symv(k, R), dtype=np.float64) for k in range(K)]
        N = {}                                                                    # (K_k * K_l) m
        for k in range(K):
            for l in range(k, K):
                N[(k, l)] = np.zeros((n, G))
        for lo in range(0, n, chunk):
            idx = np.arange(lo, min(n, lo + chunk))
            rows = [Gs.columns(k, idx).T.astype(np.float64) for k in range(K)]
            for (k, l), Nkl in N.items():
                Nkl[idx] = (rows[k] * rows[l]) @ m
        for k in range(K):
            for l in range(k):
                N[(k, l)] = N[(l, k)]
        cache = dict(d=d, KU=KU, KR=KR, N=N, u=_group_rowsum(U * U, seg), UU=U.T @ U,
                     v=np.array([_group_rowsum(U * KU[k], seg) for k in range(K)]).reshape(K, n, G),
                     UKU=np.array([U.T @ KU[k] for k in range(K)]).reshape(K, C, C),
                     UDU=np.array([U.T @ (d[k][:, None] * U) for k in range(K)]).reshape(K, C, C))
    d, KU0, KR0 = cache['d'], cache['KU'], cache['KR']
    w = np.ones(n)
    if J is None:
        Ut, Rt, KUt, KRt = U, R, KU0, KR0
        mN = {kl: m.T @ Nkl for kl, Nkl in cache['N'].items()}
    else:
        w[J] = 0.0
        Ut, Rt = U * w[:, None], R * w[:, None]
        cols = [Gs.columns(k, J).astype(np.float64) for k in range(K)]          # (n, |J|)
        KUt = [KU0[k] - cols[k] @ U[J] for k in range(K)]                        # K_k Dw U
        KRt = [KR0[k] - cols[k] @ R[J] for k in range(K)]
        mJ = m[J]
        mN = {}
        for (k, l), Nkl in cache['N'].items():                                  # m' (Dw K_k Dw * K_l) m
            part = mJ.T @ Nkl[J]
            mN[(k, l)] = m.T @ Nkl - part - part.T + mJ.T @ (cols[k][J] * cols[l][J]) @ mJ
    mt = w[:, None] * m
    vt = np.array([_group_rowsum(U * KUt[l], seg) for l in range(K)]).reshape(K, n, G)
    UKUt = np.array([Ut.T @ KUt[l] for l in range(K)]).reshape(K, C, C)          # U' Dw K_l Dw U
    st = _reduce_n(m, w, d, cache['u'])
    st.update(_lows(cache['UU'], cache['UKU'], cache['UDU'], Ut.T @ Ut, UKUt, E))
    st['xv'] = np.array([mt.T @ cache['v'][k] for k in range(K)])
    st['xvt'] = np.array([mt.T @ vt[l] for l in range(K)])
    st['xdvt'] = np.array([[(mt * d[k][:, None]).T @ vt[l] for l in range(K)] for k in range(K)])
    TKK = np.zeros((K, K, G, G))
    for k in range(K):
        for l in range(K):
            x = mt.T @ _group_rowsum(KU0[k] * KUt[l], seg)
            TKK[k, l] = mN[(k, l)] - x - x.T + _block_sum(cache['UKU'][k], UKUt[l], E)
    st['TKK'] = TKK
    st['RR'] = Rt.T @ Rt
    st['RKR'] = np.array([Rt.T @ KRt[k] for k in range(K)])
    st['RDR'] = np.array([Rt.T @ (d[k][:, None] * Rt) for k in range(K)])
    return st, cache


def fit_cross(grms, Y, X=None, *, traits=None, grm_names=None, diagonal=False, sample=None,
              individuals=None, groups=None, blocks=None, n_blocks=100, add_intercept=True,
              covariate_names=None, chunk_rows=None, log=None, n_threads=1):
    """Haseman-Elston regression of several traits on dense relationship matrices: every
    trait's variance components and every pair's genetic and error covariances, genetic
    correlations and h2, with jackknife standard errors over blocks of individuals.  Returns
    an HECrossResult (see the module docstring of falconer.he_cross).

    grms      a GRMSet or a list of K (n, n) arrays (as `he.fit`)
    Y         (n, T) phenotypes in original units; NaN = missing (each trait keeps its own
              sample)
    X         (n, c) covariates or None; an intercept is put in front unless
              add_intercept=False
    traits, grm_names, covariate_names   labels (default y1..., the GRMSet's names, x1...)
    diagonal  False (default): genetic terms from pairs of distinct people only; True: also
              each person's own squares and products
    sample    None (default): each trait on its own sample; 'common': every trait on the
              individuals with all traits observed; or a boolean (n,) array intersected
              with each trait's sample
    individuals  boolean (n,) array: the individuals the analysis is defined on (the
              jackknife blocks are formed over them); default those with at least one trait
              observed.  Give the same mask to fits of different trait sets that are to be
              combined with `merge_cross`
    groups    (n,) labels kept whole within one jackknife block (families)
    blocks    (n,) jackknife block labels given directly (overrides n_blocks and groups)
    n_blocks  jackknife blocks: contiguous runs of individuals in the order given (or of
              groups), capped at their number
    chunk_rows  rows of an n x n matrix processed at a time (default about 32 MB)

    Time O(n^2 (C + T + G)) for the estimates and about as much for the jackknife (C
    covariate columns summed over the G sample groups); memory O(n (C + T + G)) besides the
    matrices."""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    G0 = _as_grmset(grms, n_threads)
    nt = int(n_threads) if n_threads else G0.nt
    n_all, K = G0.n, G0.K
    comps = [str(v) for v in (G0.names if grm_names is None else grm_names)]
    if len(comps) != K or len(set(comps)) != K:
        raise ValueError('grm_names must give %d distinct names' % K)
    S = _setup(Y, X, n_all, traits, add_intercept, covariate_names, sample, individuals, say)
    keep, names = S['keep'], S['names']
    n = len(keep)
    if blocks is not None:
        blocks = np.asarray(blocks)
        if blocks.shape != (n_all,):
            raise ValueError('blocks must have one label per individual (%d)' % n_all)
        block = _blocks_of_people(n, n_blocks, None, blocks[keep])
    else:
        if groups is not None:
            groups = np.asarray(groups)
            if groups.shape != (n_all,):
                raise ValueError('groups must have one label per individual (%d)' % n_all)
        block = _blocks_of_people(n, n_blocks, None if groups is None else groups[keep], None)
    order = np.argsort(block, kind='stable')
    keep, block = keep[order], block[order]
    Yk, ok, Xk = S['Y'][order], S['ok'][order], S['X'][order]
    _, block = np.unique(block, return_inverse=True)
    B = int(block.max()) + 1
    if B < 2:
        raise ValueError('the jackknife needs at least two blocks')
    chunk = int(chunk_rows) if chunk_rows else max(1, _CHUNK_DOUBLES // n)
    with blas_threads(nt):
        t0 = time.time()
        Gs = G0 if n == n_all and np.array_equal(keep, np.arange(n)) else G0.subset(keep)
        group, m, U, cols = _groups(ok, Xk)
        seg = _segments(cols)
        E = _onehot(seg, m.shape[1])
        R = _residuals(Yk, ok, group, U, seg)
        st, cache = _dense_stats(Gs, m, U, R, seg, E, chunk)
        M, q = _assemble(st, bool(diagonal))
        theta = _solve_pairs(M, q, group)
        timing = dict(moments=time.time() - t0)
        t0 = time.time()
        starts = np.flatnonzero(np.r_[True, block[1:] != block[:-1]])
        ends = np.r_[starts[1:], n]
        loo = np.full((B,) + theta.shape, np.nan)
        for b in range(B):
            J = np.arange(starts[b], ends[b])
            stb, _ = _dense_stats(Gs, m, U, R, seg, E, chunk, J=J, cache=cache)
            Mb, qb = _assemble(stb, bool(diagonal))
            loo[b] = _solve_pairs(Mb, qb, group)
        timing['jackknife'] = time.time() - t0
    res = _finish(theta, loo, names, comps, S['cnames'], ok, group, M, q, diagonal, 'individuals',
                  np.sort(keep), msgs, {})
    say('multi-trait Haseman-Elston regression (%s), %d traits in %d sample groups, %d individuals, '
        'jackknife over %d blocks of individuals' % ('with the squares' if diagonal else 'distinct pairs',
                                                     len(names), m.shape[1], n, B))
    res.timing = dict(timing, total=time.time() - t_start)
    return res


# --------------------------------------------------------------------------
# straight from genotypes
# --------------------------------------------------------------------------
def _rmat_into(op, X, out):
    """out = Z' X (X float64, contiguous), in batches of columns."""
    for lo in range(0, X.shape[1], _KERNEL_COLUMNS):
        hi = min(X.shape[1], lo + _KERNEL_COLUMNS)
        out[:, lo:hi] = op.rmatvec(np.ascontiguousarray(X[:, lo:hi]))


def _mat_into(op, V, out):
    """out += Z V, in batches of columns."""
    for lo in range(0, V.shape[1], _KERNEL_COLUMNS):
        hi = min(V.shape[1], lo + _KERNEL_COLUMNS)
        out[:, lo:hi] += op.matvec(np.ascontiguousarray(V[:, lo:hi], dtype=np.float64))


def _syrk_rows(U, wts, chunk):
    """U' diag(wts) U, a few rows at a time."""
    C = U.shape[1]
    out = np.zeros((C, C))
    for lo in range(0, U.shape[0], chunk):
        s = slice(lo, min(U.shape[0], lo + chunk))
        out += U[s].T @ (wts[s, None] * U[s])
    return out


def _plan_memory(n, sites, T, C, G, Bp, K, n_blocks, widths, budget, store_dtype):
    """Bytes of each part, the projection dtype and the largest batch of columns (C + G B
    split by whole sample groups) that fits the budget."""
    geno = sum(n * m / 4.0 for m in sites)                 # the kernel's individual-major copies
    fixed = 8.0 * n * (2 * C + T + 2 * G + 2 * Bp + _KERNEL_COLUMNS + K * (n_blocks + 2))
    per_col = 8.0 * n * (2 * K + 2)                       # products, one deleted block's products, temporaries
    ncol = T + C + G * Bp
    width = C + G * Bp
    options = [np.dtype(store_dtype)] if store_dtype is not None else [np.dtype(np.float64), np.dtype(np.float32)]
    for i, dt in enumerate(options):
        proj = dt.itemsize * float(sum(sites)) * ncol
        room = budget - geno - fixed - proj
        cols = int(room // per_col) if room > 0 else 0
        last = i == len(options) - 1
        if cols >= width or (last and cols >= max(widths)) or (not last and cols >= min(width, 4 * _KERNEL_COLUMNS)):
            return dict(geno=geno, fixed=fixed, proj=proj, per_col=per_col, dtype=dt, batch=min(cols, width))
    proj = options[-1].itemsize * float(sum(sites)) * ncol
    need = geno + fixed + proj + per_col * max(widths)
    raise ValueError('fit_cross_streaming needs at least %.3g GB (genotypes %.3g, projections %.3g), more '
                     'than max_memory_gb=%.3g: use fewer probes, fewer sample groups (sample=) or more memory'
                     % (need / 2.0 ** 30, geno / 2.0 ** 30, proj / 2.0 ** 30, budget / 2.0 ** 30))


def _batches(widths, limit):
    """Consecutive sample groups whose columns fit within limit."""
    out, lo, acc = [], 0, 0
    for g, wd in enumerate(widths):
        if acc and acc + wd > limit:
            out.append((lo, g))
            lo, acc = g, 0
        acc += wd
    out.append((lo, len(widths)))
    return out


def fit_cross_streaming(geno, Y, X=None, *, traits=None, grm_names=None, diagonal=False, sample=None,
                        individuals=None, n_probes=10, seed=0, n_blocks=100, add_intercept=True,
                        covariate_names=None, max_memory_gb=100.0, store_dtype=None,
                        coalesce_missing=True, max_missing_diff=0.05, log=None, n_threads=1):
    """Randomized multi-trait Haseman-Elston regression from genotypes, without an n x n
    matrix: every trait's variance components and every pair's genetic and error
    covariances, genetic correlations and h2, with a jackknife over blocks of SNPs.  Returns
    an HECrossResult (see the module docstring of falconer.he_cross).

    geno       genotypes of one component, or a list (one relationship matrix each), as
               `he.fit_streaming`: a falconer.geno.Bed (open it with mmap=True so the
               SNP-major file stays on disk; the kernel keeps one individual-major copy, n m / 4
               bytes, in memory), a (packed, n) tuple, or an (n, m) dosage matrix
    Y          (n, T) phenotypes; NaN = missing (each trait keeps its own sample)
    X          (n, c) covariates (and PCs) or None; an intercept is put in front unless
               add_intercept=False
    sample     None (default; each trait on its own sample), 'common', or a boolean (n,)
               array, as `fit_cross`
    individuals  boolean (n,) array: the individuals the analysis is defined on, whose
               genotypes are standardized (allele frequencies) and who carry the probes;
               default those with at least one trait observed.  To split a large analysis
               into jobs by trait, give every job the same individuals, n_probes, seed and
               n_blocks (and the same genotypes and covariates) and combine them with
               `merge_cross`: each job's delete-one-block values are then over the same
               SNP blocks
    n_probes   Rademacher probes for tr(K P_a K P_b), common to all sample groups (default
               10); seed their seed (numpy default_rng)
    n_blocks   contiguous SNP blocks: the jackknife units
    max_memory_gb  memory budget of the whole fit, genotype copy included (default 100).
               The per-block projections are kept in double precision when they fit, else
               single (store_dtype forces one), and the products with the genotypes are
               formed for as many sample groups at a time as fit (result.diagnostics); a
               budget too small even for one group at a time raises ValueError
    coalesce_missing  True (default): automatically cluster traits whose observed masks differ
               from a shared group reference mask by at most `max_missing_diff`, residualize
               each trait on its own observed sample O_t, share probes across each cluster,
               and rescale diagonal/off-diagonal moments by exact observed counts and pairwise
               overlaps (n_t, n_s n_t, n_st).  Sub-cohort or sex-specific traits with larger
               missingness automatically split into separate groups.  False (or
               max_missing_diff=0.0): exact per-mask grouping
    max_missing_diff  maximum fractional mask difference within a coalesced group (default
               0.05; must be in [0, 1))
    n_threads  threads of the genotype kernel and of the dense algebra (None: all available)

    Cost, for n individuals, m SNPs, T traits, G sample groups, C covariate columns summed
    over the groups (c per group) and B probes: Z' over T + C + G B columns, Z over C + G B
    columns and Z again over the G B probe columns (the jackknife), about 0.1 ns per person x
    SNP x column each way on one core of the packed-genotype kernel, plus n C^2 per SNP block
    for U' diag(K) U (diagonal=False).  Memory: n m / 4 bytes of genotypes, 8 m (T +
    C + G B) bytes of projections (4 in single precision), about 8 n (2 C + 6 (C + G B))
    bytes of covariate bases and products (the products scale down with the batches)."""
    from .he_stream import _blocks_of, _cross_diags, _n_rows
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    nt = int(n_threads) if n_threads else available_cpus()
    genos = list(geno) if isinstance(geno, list) else [geno]
    K = len(genos)
    if K == 0:
        raise ValueError('geno: no genotypes')
    comps = ['grm%d' % (i + 1) for i in range(K)] if grm_names is None else [str(v) for v in grm_names]
    if len(comps) != K or len(set(comps)) != K:
        raise ValueError('grm_names must give %d distinct names' % K)
    n_all = _n_rows(genos[0])
    if any(_n_rows(g) != n_all for g in genos):
        raise ValueError('every genotype input must have the same individuals')
    Bp = int(n_probes)
    if Bp < 1:
        raise ValueError('n_probes must be positive')
    nb = int(n_blocks)
    if nb < 2:
        raise ValueError('n_blocks must be at least 2 for the jackknife')
    eff_diff = float(max_missing_diff) if coalesce_missing else 0.0
    if not np.isfinite(eff_diff) or eff_diff < 0.0 or eff_diff >= 1.0:
        raise ValueError('max_missing_diff must be in [0, 1), got %r' % (max_missing_diff,))
    S = _setup(Y, X, n_all, traits, add_intercept, covariate_names, sample, individuals, say)
    keep, names = S['keep'], S['names']
    n = len(keep)
    Yk, ok, Xk = S['Y'], S['ok'], S['X']
    t0 = time.time()
    group, m, U, cols, G_exact, coalesced = _cluster_groups(ok, Xk, eff_diff)
    seg = _segments(cols)
    G = m.shape[1]
    E = _onehot(seg, G)
    R = _residuals_coalesced(Yk, ok, m, group, U, seg) if coalesced else _residuals(Yk, ok, group, U, seg)
    T, C = R.shape[1], U.shape[1]
    ncol = T + C + G * Bp
    widths = [c + Bp for c in cols]
    rng = np.random.default_rng(seed)
    Zp = rng.integers(0, 2, size=(n, Bp)).astype(np.float64) * 2.0 - 1.0
    Fp = np.kron(np.eye(G), np.ones((Bp, 1)))                                    # (G B, G) probe -> group

    def probes(g):                                                                # W_g = P_g z
        Ug = U[:, seg[g]]
        Wg = m[:, g:g + 1] * Zp
        if Ug.shape[1]:
            Wg -= Ug @ (Ug.T @ Wg)
        return Wg

    def columns(lo, hi):                                                          # [R | U | W][:, lo:hi]
        out = np.empty((n, hi - lo))
        for j0, j1, src in ((0, T, 'R'), (T, T + C, 'U'), (T + C, ncol, 'W')):
            a, b = max(lo, j0), min(hi, j1)
            if a >= b:
                continue
            if src == 'R':
                out[:, a - lo:b - lo] = R[:, a:b]
            elif src == 'U':
                out[:, a - lo:b - lo] = U[:, a - T:b - T]
            else:
                for g in range((a - j0) // Bp, (b - 1 - j0) // Bp + 1):
                    c0, c1 = j0 + g * Bp, j0 + (g + 1) * Bp
                    x0, x1 = max(a, c0), min(b, c1)
                    out[:, x0 - lo:x1 - lo] = probes(g)[:, x0 - c0:x1 - c0]
        return out

    ops, sites = [], []
    for g in genos:
        o, _, msites = _blocks_of(g, keep, nb, nt)
        ops.append(o)
        sites.append(msites)
    plan = _plan_memory(n, sites, T, C, G, Bp, K, nb, widths, float(max_memory_gb) * 2.0 ** 30, store_dtype)
    batches = _batches(widths, plan['batch'])
    sdt = plan['dtype']
    total = (plan['geno'] + plan['fixed'] + plan['proj'] + plan['per_col'] * max(
        sum(widths[a:b]) for a, b in batches)) / 2.0 ** 30
    grp_msg = ('%d sample groups (coalesced from %d, max_missing_diff=%g)' % (G, G_exact, eff_diff)
               if coalesced else '%d sample groups' % G)
    say("%d traits in %s, %d individuals, %d covariate columns, %d probes: Z' on %d columns, "
        "Z on %d in %d batch(es); memory about %.3g GB (genotypes %.3g, projections %.3g in %s)"
        % (T, grp_msg, n, C, Bp, ncol, C + G * Bp, len(batches), total, plan['geno'] / 2.0 ** 30,
           plan['proj'] / 2.0 ** 30, sdt.name))
    timing = dict(setup=time.time() - t0)

    # pass 1: the projections Z_b' [R | U | W] of every block, per-block diagonals and counts
    t0 = time.time()
    proj = [[np.empty((op.m, ncol), dtype=sdt) for op in ops[k]] for k in range(K)]
    dblk = np.zeros((nb, K, n))
    cnt_b = np.zeros((nb, K))
    for k in range(K):
        for b, op in enumerate(ops[k]):
            p = getattr(op, 'polymorphic', None)
            cnt_b[b, k] = op.m if p is None else float(np.sum(p))
            dblk[b, k] = _cross_diags({0: op}, [(0, 0)])[(0, 0)]
    with blas_threads(nt):
        for lo in range(0, ncol, _KERNEL_COLUMNS):
            hi = min(ncol, lo + _KERNEL_COLUMNS)
            Xc = columns(lo, hi)
            for k in range(K):
                for b, op in enumerate(ops[k]):
                    if sdt == np.float64:
                        _rmat_into(op, Xc, proj[k][b][:, lo:hi])
                    else:
                        proj[k][b][:, lo:hi] = op.rmatvec(np.ascontiguousarray(Xc))
            del Xc
    cnt = cnt_b.sum(axis=0)
    if np.any(cnt <= 0):
        raise ValueError('a component has no polymorphic site')
    dsum = dblk.sum(axis=0)
    timing['projections'] = time.time() - t0

    # the statistics that need only the projections and n-vectors, for the full sample (j = 0)
    # and with each block deleted (j = b + 1)
    t0 = time.time()
    rC, rW = slice(T, T + C), slice(T + C, ncol)
    chunk = max(1, _CHUNK_DOUBLES // max(1, C))

    def grams(P):
        P = P.astype(np.float64, copy=False)
        PU = P[:, rC]
        return P[:, :T].T @ P[:, :T], PU.T @ PU, PU.T @ P[:, rW]

    with blas_threads(nt):
        UU = U.T @ U
        u = _group_rowsum(U * U, seg)
        RR = R.T @ R
        gblk = [[grams(proj[k][b]) for k in range(K)] for b in range(nb)]
        tot = [[sum(gblk[b][k][i] for b in range(nb)) for i in range(3)] for k in range(K)]
        UDUt = np.array([_syrk_rows(U, dsum[k], chunk) for k in range(K)]).reshape(K, C, C)
        RDRt = np.array([R.T @ (dsum[k][:, None] * R) for k in range(K)])
        small = []
        for j in range(nb + 1):
            if j == 0:
                c_j, d_raw = cnt, dsum
                RKR, UKU, UKW, UDU, RDR = ([tot[k][0] for k in range(K)], [tot[k][1] for k in range(K)],
                                           [tot[k][2] for k in range(K)], UDUt, RDRt)
            else:
                b = j - 1
                c_j, d_raw = cnt - cnt_b[b], dsum - dblk[b]
                gb = gblk[b]
                RKR = [tot[k][0] - gb[k][0] for k in range(K)]
                UKU = [tot[k][1] - gb[k][1] for k in range(K)]
                UKW = [tot[k][2] - gb[k][2] for k in range(K)]
                UDU = UDUt - np.array([_syrk_rows(U, dblk[b, k], chunk) for k in range(K)]).reshape(K, C, C)
                RDR = RDRt - np.array([R.T @ (dblk[b, k][:, None] * R) for k in range(K)])
            d_j = d_raw / c_j[:, None]
            UKU = np.array([UKU[k] / c_j[k] for k in range(K)]).reshape(K, C, C)
            UKW = [UKW[k] / c_j[k] for k in range(K)]
            st = _reduce_n(m, np.ones(n), d_j, u)
            st.update(_lows(UU, UKU, UDU / c_j[:, None, None], UU, UKU, E))
            lowT = np.zeros((K, K, G, G))
            for k in range(K):
                for l in range(k, K):
                    lowT[k, l] = lowT[l, k] = E.T @ (UKW[k] * UKW[l]) @ Fp / Bp
            st.update(RR=RR, RKR=np.array([RKR[k] / c_j[k] for k in range(K)]),
                      RDR=RDR / c_j[:, None, None], lowT=lowT, d=d_j, c=c_j,
                      xv=np.zeros((K, G, G)), xdvt=np.zeros((K, K, G, G)), estT=np.zeros((K, K, G, G)))
            small.append(st)
        del gblk
    timing['statistics'] = time.time() - t0

    # passes 2 and 3, one batch of sample groups at a time.  Pass 2 sums the products
    # Z_b Z_b' [U_g | W_g] over blocks; the covariate terms are linear in each block's product,
    # so their deleted versions come from per-block pieces collected on the way.  When the
    # per-block probe products fit inside the remaining max_memory_gb budget, they are cached
    # during Pass 2 so Pass 3 skips recomputing Z_b (Z_b' W_g); otherwise Pass 3 recomputes
    # each block's product with the probes.  Everything is reduced at once to G x G statistics.
    t0 = time.time()
    budget = float(max_memory_gb) * 2.0 ** 30
    md_tot = [m * dsum[k][:, None] for k in range(K)]
    stored_batches = 0
    for g0, g1 in batches:
        cu = slice(seg[g0].start, seg[g1 - 1].stop)                               # columns of U
        cw = slice(g0 * Bp, g1 * Bp)                                              # columns of W
        pu, pw = slice(T + cu.start, T + cu.stop), slice(T + C + cw.start, T + C + cw.stop)
        sb = [slice(s.start - cu.start, s.stop - cu.start) for s in seg[g0:g1]]
        nU, nW = cu.stop - cu.start, cw.stop - cw.start
        Ub = U[:, cu]
        SXU, SXW = np.zeros((K, n, nU)), np.zeros((K, n, nW))
        Tb = np.zeros((n, nU))
        avail = budget - (plan['geno'] + plan['fixed'] + plan['proj'] + plan['per_col'] * (nU + nW))
        n_cache = float(nb) * K * n * nW
        if n_cache * sdt.itemsize <= avail:
            cache_dt = sdt
        elif store_dtype is None and n_cache * 4.0 <= avail:
            cache_dt = np.dtype(np.float32)
        else:
            cache_dt = None
        if cache_dt is not None:
            SXW_b = np.empty((nb, K, n, nW), dtype=cache_dt)
            Tw = np.empty((n, nW))
            stored_batches += 1
        else:
            SXW_b = Tw = None
        x_b = np.zeros((nb, K, G, g1 - g0))                                        # m' v_b
        xd_b = np.zeros((nb, K, K, G, g1 - g0))                                    # (m d_k)' v_b,l - parts
        for b in range(nb):
            vb = []
            for k in range(K):
                Tb[:] = 0.0
                _mat_into(ops[k][b], proj[k][b][:, pu], Tb)
                SXU[k] += Tb
                vb.append(_group_rowsum(Ub * Tb, sb))
                if SXW_b is not None:
                    Tw[:] = 0.0
                    _mat_into(ops[k][b], proj[k][b][:, pw], Tw)
                    SXW[k] += Tw
                    SXW_b[b, k] = Tw
                else:
                    _mat_into(ops[k][b], proj[k][b][:, pw], SXW[k])
            with blas_threads(nt):
                for k in range(K):
                    x_b[b, k] = m.T @ vb[k]
                    mdb = m * dblk[b, k][:, None]
                    for l in range(K):
                        xd_b[b, k, l] = (mdb - md_tot[k]).T @ vb[l]               # (m d_b)' v_b - (m d)' v_b
        del Tb, Tw
        vt = [_group_rowsum(Ub * SXU[k], sb) for k in range(K)]                    # unnormalized, full sample
        del SXU
        with blas_threads(nt):
            x_t = [m.T @ vt[k] for k in range(K)]
            xd_t = [[md_tot[k].T @ vt[l] for l in range(K)] for k in range(K)]
            for j in range(nb + 1):
                st = small[j]
                c_j = st['c']
                for k in range(K):
                    xv = x_t[k] if j == 0 else x_t[k] - x_b[j - 1, k]
                    st['xv'][k][:, g0:g1] = xv / c_j[k]
                    for l in range(K):
                        xd = xd_t[k][l]
                        if j:
                            xd = xd + xd_b[j - 1, k, l] - (m * dblk[j - 1, k][:, None]).T @ vt[l]
                        st['xdvt'][k, l][:, g0:g1] = xd / (c_j[k] * c_j[l])
        del vt
        Sd = np.empty_like(SXW)
        for j in range(nb + 1):
            st = small[j]
            if j == 0:
                Sd[:] = SXW
            elif SXW_b is not None:
                np.subtract(SXW, SXW_b[j - 1], out=Sd)
            else:
                Sd[:] = 0.0
                for k in range(K):
                    _mat_into(ops[k][j - 1], proj[k][j - 1][:, pw], Sd[k])
                np.subtract(SXW, Sd, out=Sd)
            for k in range(K):
                Sd[k] /= st['c'][k]
            with blas_threads(nt):
                for k in range(K):
                    for l in range(k, K):
                        hh = (Sd[k] * Sd[l]).reshape(n, g1 - g0, Bp).sum(axis=2) / Bp
                        st['estT'][k, l][:, g0:g1] = m.T @ hh
        del SXW, Sd, SXW_b
    timing['products'] = time.time() - t0

    # the equations of the full sample and of each deletion
    t0 = time.time()
    sol = []
    if coalesced:
        okf = ok.astype(np.float64)
        ratios = _coalesced_ratios(okf, m, group)
        with blas_threads(nt):
            bd_tot = np.array([okf.T @ (dsum[k][:, None] * okf) for k in range(K)])
            for j in range(nb + 1):
                st = small[j]
                st['xvt'] = st['xv']
                TKK = np.zeros((K, K, G, G))
                for k in range(K):
                    for l in range(k, K):
                        est = st['estT'][k, l] - st['lowT'][k, l]
                        TKK[k, l] = TKK[l, k] = 0.5 * (est + est.T)
                st['TKK'] = TKK
                c_j = st['c']
                if j == 0:
                    bd_pair = bd_tot / c_j[:, None, None]
                else:
                    b = j - 1
                    bd_pair = (bd_tot - np.array([okf.T @ (dblk[b, k][:, None] * okf) for k in range(K)])) / c_j[:, None, None]
                bdd_pair = None
                if diagonal:
                    d_j = st['d']
                    bdd_pair = np.zeros((K, K, T, T))
                    for k in range(K):
                        for l in range(k, K):
                            bdd_pair[k, l] = bdd_pair[l, k] = okf.T @ ((d_j[k] * d_j[l])[:, None] * okf)
                Mj, qj = _assemble_coalesced(st, bool(diagonal), ratios, bd_pair, bdd_pair)
                sol.append((Mj, qj, _solve_pairs(Mj, qj, None)))
    else:
        for j in range(nb + 1):
            st = small[j]
            st['xvt'] = st['xv']
            TKK = np.zeros((K, K, G, G))
            for k in range(K):
                for l in range(k, K):
                    est = st['estT'][k, l] - st['lowT'][k, l]
                    TKK[k, l] = TKK[l, k] = 0.5 * (est + est.T)
            st['TKK'] = TKK
            Mj, qj = _assemble(st, bool(diagonal))
            sol.append((Mj, qj, _solve_pairs(Mj, qj, group)))
    M, q, theta = sol[0]
    loo = np.array([s[2] for s in sol[1:]])
    timing['equations'] = time.time() - t0
    res = _finish(theta, loo, names, comps, S['cnames'], ok, group, M, q, diagonal, 'sites', keep, msgs,
                  dict(n_probes=Bp, seed=seed, n_sites=[int(v) for v in cnt]))
    res.diagnostics = dict(n_snps=sites, n_groups=int(G), n_exact_groups=int(G_exact),
                           coalesced=bool(coalesced), max_missing_diff=float(eff_diff),
                           n_covariate_columns=int(C), store_dtype=sdt.name,
                           n_batches=len(batches), memory_gb=float(total),
                           stored=bool(stored_batches == len(batches)),
                           kernel=bool(all(getattr(o, 'kernel', False) for ol in ops for o in ol)))
    say('randomized multi-trait Haseman-Elston regression (%s), %d probes (seed %s), jackknife over %d '
        'blocks of SNPs' % ('with the squares' if diagonal else 'distinct pairs', Bp, seed, nb))
    res.timing = dict(timing, total=time.time() - t_start)
    return res


# --------------------------------------------------------------------------
# combining fits of different trait sets
# --------------------------------------------------------------------------
def merge_cross(results, rtol=1e-8):
    """Combine HECrossResults of overlapping trait sets, fitted separately on the same
    individuals and blocks (for example jobs of one large analysis split by trait), into one
    result over the union of their traits, in order of first appearance.

    Every fit must have the same individuals (pass the same `individuals=` mask to each),
    components, covariates, `diagonal`, block unit and number of blocks, and for
    `fit_cross_streaming` the same probes (n_probes, seed) and SNP counts; their
    delete-one-block values then refer to the same blocks, so `loo`, `jackknife_cov` and the
    SEs of the combined result hold jointly across the fits.  A trait pair estimated by
    several fits is taken from the first; its estimates must agree within rtol.  Pairs in no
    fit are NaN (a message says how many).  In the result, M and q are per trait pair (group
    is 0, 1, ..., T - 1)."""
    results = list(results)
    if not results:
        raise ValueError('merge_cross: no results')
    r0 = results[0]
    for r in results[1:]:
        for attr in ('components', 'covariates', 'diagonal', 'block_unit', 'n_blocks', 'n_probes', 'seed',
                     'n_sites'):
            if getattr(r, attr) != getattr(r0, attr):
                raise ValueError('merge_cross: the fits differ in %s (%r vs %r)'
                                 % (attr, getattr(r0, attr), getattr(r, attr)))
        if not np.array_equal(np.asarray(r.individuals), np.asarray(r0.individuals)):
            raise ValueError('merge_cross: the fits use different individuals; pass the same '
                             'individuals= mask to each')
    names = []
    for r in results:
        names += [t for t in r.traits if t not in names]
    T, K, B = len(names), len(r0.components), r0.n_blocks
    pos = {t: i for i, t in enumerate(names)}
    var = np.full((T, T, K + 1), np.nan)
    loo = np.full((B, T, T, K + 1), np.nan)
    M = np.full((T, T, K + 1, K + 1), np.nan)
    q = np.full((T, T, K + 1), np.nan)
    n = np.zeros(T, dtype=np.int64)
    n_pairs = np.zeros((T, T), dtype=np.int64)
    seen = np.zeros((T, T), dtype=bool)
    for r in results:
        idx = np.array([pos[t] for t in r.traits])
        n[idx] = r.n
        if r.M.shape[0] == len(r.traits) and int(r.group.max()) + 1 < len(r.traits):
            Mr = r.M
        else:
            Mr = r.M[r.group[:, None], r.group[None, :]]
        for a_, a in enumerate(idx):
            for b_, b in enumerate(idx):
                if seen[a, b]:
                    scale = max(np.nanmax(np.abs(var[a, b])), 1e-300)
                    if not np.allclose(var[a, b], r.var[a_, b_], rtol=rtol, atol=rtol * scale, equal_nan=True):
                        raise ValueError('merge_cross: the fits disagree on traits (%s, %s); were they run on '
                                         'the same data and settings?' % (names[a], names[b]))
                    continue
                seen[a, b] = True
                var[a, b], loo[:, a, b], q[a, b], M[a, b] = r.var[a_, b_], r.loo_var[:, a_, b_], r.q[a_, b_], Mr[a_, b_]
                n_pairs[a, b] = r.n_pairs[a_, b_]
    msgs = ['merged %d fits over %d traits' % (len(results), T)]
    missing = int((~seen[np.triu_indices(T, 1)]).sum())
    if missing:
        msgs.append('%d trait pairs were in no fit and are NaN' % missing)
    der, dloo = HECrossResult._derive(var), HECrossResult._derive(loo)
    return HECrossResult(
        traits=names, components=list(r0.components), covariates=list(r0.covariates), n=n, n_pairs=n_pairs,
        var=var, var_se=_jk_se(loo), loo_var=loo, cov_g=der['cov_g'], cov_g_se=_jk_se(dloo['cov_g']),
        rg=der['rg'], rg_se=_jk_se(dloo['rg']), pve=der['pve'], pve_se=_jk_se(dloo['pve']), h2=der['h2'],
        h2_se=_jk_se(dloo['h2']), diagonal=r0.diagonal, block_unit=r0.block_unit, n_blocks=B, M=M, q=q,
        group=np.arange(T), n_probes=r0.n_probes, seed=r0.seed, n_sites=r0.n_sites, individuals=r0.individuals,
        messages=msgs)
