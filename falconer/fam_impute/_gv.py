"""Imputed parental genetic values (design section 7; task FI-9).

For effects $\\beta\\in\\mathbb R^{m\\times k}$ (k traits or scores) the imputed parental genetic
value of a target is $\\widehat{\\mathrm{GV}}=\\sum_j\\beta_j\\,\\hat S_j$, with $\\hat S$ the stored
imputed parental sum (0..4), so that $\\mathrm{GV}$ is on the parental-sum scale
($\\mathrm{GV}_m+\\mathrm{GV}_f$; halve it for the mean parent).  Two routes:

  streaming (7.1)   `impute(..., betas=B, store=False)`: after every block of SNPs the engine
                    adds $\\hat S_{\\text{block}}^\\top B_{\\text{block}}$ to a (targets, k)
                    accumulator (`GVAccumulator`); the (n, m) matrix is never formed.  Works
                    for every method, snipar included.
  PGS shortcut (7.2) `genetic_values(plan, pgs=...)`: for a linear method
                    $\\widehat{\\mathrm{GV}}_t=s\\,[\\mu^{GV}+W(\\mathrm{PGS}-\\mu^{GV})]$,
                    $s$ the plan's scale (2), with the relatives' polygenic scores computed by
                    `pgs` (one pass over the genotypes, any tool that fills missing calls with
                    $2p$ gives the same numbers).  No per-SNP imputation.

Error variance (7.3): with the loci in linkage equilibrium, $\\mathrm{Var}(\\mathrm{GV}-
\\widehat{\\mathrm{GV}})=s^2\\,\\tau^2_t\\,V_G$ with $V_G=\\sum_j\\beta_j^2\\,2p_j(1-p_j)$ (a
k-vector over the run's valid SNPs) and $\\tau^2_t$ the plan's posterior variance of the mean
parent (sigma^2 units).  Pass `vg=` (for example $\\beta^\\top\\Sigma\\beta$ with an LD matrix)
to replace $V_G$.  Block methods (snipar, snipar_lin) have no closed form; with their posterior
variance on (`pcov`, the default) the engine sums the per-cell variances instead,
$\\mathrm{Var}(\\mathrm{GV}-\\widehat{\\mathrm{GV}})=\\sum_j\\beta_j^2V_{tj}$ ($V_{tj}$ the posterior
variance of the parental sum at SNP j; a NaN cell at the fallback's $\\tau^2$ or the prior), under
the same linkage-equilibrium assumption; without it `gv_var` is NaN for their targets.
"""
from dataclasses import dataclass, field

import numpy as np

from .. import grm as _grm
from ..threads import available_cpus
from . import _fill
from ._freq import make_mean_model

__all__ = ['GVAccumulator', 'NullSink', 'PGS', 'pgs', 'genetic_values', 'GeneticValues',
           'as_betas', 'gv_moments']


def as_betas(betas, n_snps):
    """betas as a (n_snps, k) float64 array; a 1-d vector is one trait."""
    b = np.asarray(betas, dtype=np.float64)
    if b.ndim == 1:
        b = b[:, None]
    if b.ndim != 2 or b.shape[0] != n_snps:
        raise ValueError('betas must have one row per SNP of geno (%d), got shape %s'
                         % (n_snps, np.shape(betas)))
    if not np.all(np.isfinite(b)):
        raise ValueError('betas must be finite (use 0 for a SNP without an effect)')
    return b


def gv_moments(mu, valid, B):
    """(mu_gv, vg): $\\sum_j\\beta_j\\mu_j$ and $\\sum_j\\beta_j^2\\,\\mu_j(1-\\mu_j/2)$
    (k-vectors) over the valid SNPs, with mu = 2 p the expected dosage and B the (m, k)
    effects at the same SNPs."""
    mu = np.where(valid, mu, 0.0)
    sig2 = mu * (1.0 - mu / 2.0)
    return mu @ B, sig2 @ (B * B)


class NullSink:
    """Stands in for the engine's `ParSumSink` when `store=False`: writes nothing, and its
    view is a read-only (t, m) array of NaN that takes no memory (so `par_sum` of such a result
    is NaN: only the genetic values and the accuracies are kept)."""

    def __init__(self, m, t):
        self.shape = (int(t), int(m))

    def write(self, a, block):
        pass

    def close(self):
        return self.view()

    def view(self):
        return np.broadcast_to(np.float32(np.nan), self.shape)


class GVAccumulator:
    """Streaming genetic values: `update(a, Y)` after each block of the engine.

    betas    (m_all, k) float64 effects (validated by `as_betas`), one row per SNP of the genotype
             input
    sites    (m,) the run's SNP indices
    mu       the run's mean model (for V_G)
    n_t      number of targets (columns of the engine's blocks)

    NaN cells of a block (invalid frequencies, an uncovered target, a SNP a block method did
    not impute) add nothing; `finish` reports the NaN cells that fell on valid SNPs."""

    def __init__(self, betas, sites, mu, n_t):
        self.B = np.asarray(betas)[sites]
        self.k = self.B.shape[1]
        self.valid = ~mu.invalid
        self.mu_gv, self.vg = gv_moments(mu._mu, self.valid, self.B)
        self.m = int(sites.size)
        self.acc = np.zeros((n_t, self.k))
        self.nan_cells = np.zeros(n_t, dtype=np.int64)

    def update(self, a, Y):
        """Add the block Y ((b, t) float32 stored values, SNPs a..a+b-1 of the sites)."""
        b = Y.shape[0]
        nan = np.isnan(Y)
        if nan.any():
            self.nan_cells += (nan & self.valid[a:a + b, None]).sum(0)
            Y = np.where(nan, np.float32(0.0), Y)
        self.acc += np.asarray(Y.T @ self.B[a:a + b].astype(np.float32), dtype=np.float64)

    def finish(self, tau2, tscale, uncovered):
        """(gv, gv_var, n_nan) per target: gv NaN for the `uncovered` target (an index or -1);
        gv_var = tscale^2 tau2 V_G (NaN where tau2 or tscale is)."""
        gv = self.acc.copy()
        if uncovered >= 0:
            gv[uncovered] = np.nan
        var = (tscale ** 2 * tau2)[:, None] * self.vg[None, :]
        return gv, var, self.nan_cells


# ---- the PGS shortcut --------------------------------------------------------------------------

@dataclass
class PGS:
    """Polygenic scores of genotype rows with missing calls filled by $2p$, from `pgs`.

    pgs     (n_rows, k) float64 $\\sum_j\\beta_j g_{ij}$ (NaN for rows not asked for)
    mu_gv   (k,) $\\sum_j\\beta_j\\mu_j$, the expected score
    vg      (k,) $V_G=\\sum_j\\beta_j^2\\,2p_j(1-p_j)$
    n_used  number of SNPs that entered (valid frequency)"""
    pgs: np.ndarray = field(repr=False)
    mu_gv: np.ndarray
    vg: np.ndarray
    n_used: int


def pgs(geno, betas, *, rows=None, sites=None, freq=None, mean=None, freq_rows=None,
        block_snps=2048, n_threads=1):
    """Polygenic scores $\\sum_j \\beta_j g_{ij}$ of genotype rows, streamed over SNP blocks.

    geno, freq, mean, freq_rows, sites   as in `impute`; betas (n_snps_of_geno,) or (.., k)
    rows     genotype rows to score (default all); the other rows of the result are NaN
    A missing call is filled with $2p$ (the fam_impute rule); SNPs without a usable frequency
    are left out, as `impute` leaves them out of the streamed genetic values.
    Returns a `PGS`."""
    lib = _grm._lib()
    src = _grm._Geno(geno, lib)
    nt = int(n_threads) if n_threads else available_cpus()
    sites = (np.arange(src.m, dtype=np.int64) if sites is None
             else np.ascontiguousarray(np.asarray(sites, dtype=np.int64).reshape(-1)))
    B = as_betas(betas, src.m)[sites]
    mu = make_mean_model(mean, freq, src, sites, freq_rows, nt)
    valid = ~mu.invalid
    Bv = np.where(valid[:, None], B, 0.0)
    r = (np.arange(src.n, dtype=np.int64) if rows is None
         else np.ascontiguousarray(np.unique(np.asarray(rows, dtype=np.int64)), dtype=np.int64))
    if r.size and (r[0] < 0 or r[-1] >= src.n):
        raise ValueError('rows out of range [0, %d)' % src.n)
    k = B.shape[1]
    cen = np.zeros((r.size, k))
    w = max(1, int(block_snps))
    buf = np.empty((w, max(r.size, 1)), dtype=np.float32)
    for a in range(0, sites.size, w):
        sl = slice(a, min(a + w, sites.size))
        D = buf[:sl.stop - a, :r.size]
        src.decode(r, sites[sl], _fill.decode_luts(src, mu.mu_block(sl), 'centered'), D, nt)
        cen += np.asarray(D.T @ Bv[sl].astype(np.float32), dtype=np.float64)
    mu_gv, vg = gv_moments(mu._mu, valid, B)
    out = np.full((src.n, k), np.nan)
    out[r] = cen + mu_gv
    return PGS(out, mu_gv, vg, int(valid.sum()))


@dataclass
class GeneticValues:
    """Result of `genetic_values`: per proband (aligned with `probands`, sorted genotype rows),
    on the parental-sum scale.

    gv, gv_var   (n_o, k) imputed genetic values and error variances (gv_var None without V_G)
    source       (n_o,) str plan key of each proband"""
    probands: np.ndarray
    gv: np.ndarray = field(repr=False)
    gv_var: np.ndarray = field(default=None, repr=False)
    source: np.ndarray = field(default=None, repr=False)


def genetic_values(plan, pgs, betas=None, *, mu_gv=None, vg=None, freq=None, approximate=False):
    """The PGS shortcut of design 7.2 for the linear plan(s) `plan` (a `LinearPlan`, or the
    list `fam_impute.plan` returns for a cascade).

    pgs      a `PGS` from `pgs()`, or an array (n_rows, k) / (n_rows,) of scores of the genotype
             rows with missing calls filled by $2p$ (then `mu_gv` is needed, or `betas` with
             `freq`, the frequency of A1 at each SNP of `betas`)
    betas, freq   only to compute mu_gv and V_G when `pgs` is an array
    mu_gv    (k,) expected score $\\sum_j\\beta_j 2p_j$;  vg  (k,) $V_G$ (default
             $\\sum_j\\beta_j^2\\,2p_j(1-p_j)$ from betas and freq; without either, `gv_var` is None)
    approximate  a 'renormalized' plan (equal-weight lin, exact per-SNP missingness) is not
             linear in the scores; True applies its weights as if no member's call were missing
             (exact when none is).  Default: refuse.

    Returns `GeneticValues`.  For a linear plan this equals streaming (`impute(betas=...)`)
    up to rounding; block plans have no shortcut."""
    plans = list(plan) if isinstance(plan, (list, tuple)) else [plan]
    if isinstance(pgs, PGS):
        P, mu_gv = pgs.pgs, pgs.mu_gv if mu_gv is None else mu_gv
        vg = pgs.vg if vg is None else vg
    else:
        P = np.asarray(pgs, dtype=np.float64)
        if P.ndim == 1:
            P = P[:, None]
        if mu_gv is None or (vg is None and betas is not None):
            if betas is None or freq is None:
                if mu_gv is None:
                    raise ValueError('pass a PGS object, or mu_gv, or betas with freq')
            else:
                f = np.asarray(freq, dtype=np.float64)
                B = as_betas(betas, f.size)
                ok = np.isfinite(f) & (f >= 0) & (f <= 1)
                m_, v_ = gv_moments(np.where(ok, 2 * f, 0.0), ok, B)
                mu_gv = m_ if mu_gv is None else mu_gv
                vg = v_ if vg is None else vg
    mu_gv = np.asarray(mu_gv, dtype=np.float64).reshape(-1)
    k = mu_gv.size
    if P.shape[1] != k:
        raise ValueError('pgs has %d column(s), mu_gv %d' % (P.shape[1], k))
    vg = None if vg is None else np.asarray(vg, dtype=np.float64).reshape(-1)
    parts = []
    for p in plans:
        if getattr(p, 'kind', None) != 'linear':
            raise ValueError('the PGS shortcut needs linear plans; a block method (snipar) '
                             'is streamed: impute(..., betas=...)')
        if p.mode == 'renormalized' and not approximate:
            raise ValueError("%s is a 'renormalized' plan (per-SNP missingness): not linear in "
                             'the scores; pass approximate=True for the complete-data form'
                             % p.key)
        if p.rows.size and p.rows[-1] >= P.shape[0]:
            raise ValueError('pgs has %d rows, the plan reads row %d' % (P.shape[0], p.rows[-1]))
        X = P[p.rows] - mu_gv
        Z = p.scale * (mu_gv + np.asarray(p.W @ X))
        parts.append((p.probands, Z[p.target],
                      None if vg is None else (p.scale ** 2 * p.tau2[p.target])[:, None] * vg,
                      p.source))
    prob = np.concatenate([a for a, *_ in parts])
    order = np.argsort(prob, kind='stable')
    gv = np.concatenate([b for _, b, _, _ in parts])[order]
    var = (None if vg is None else np.concatenate([c for _, _, c, _ in parts])[order])
    src = np.concatenate([s for *_, s in parts])[order]
    return GeneticValues(prob[order], gv, var, src)
