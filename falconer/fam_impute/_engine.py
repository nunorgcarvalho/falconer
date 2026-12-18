"""The streaming engine (design 3.5 and 9.2): `impute` and `plan`.

One pass over SNP blocks per run.  For each block:

  1. decode the genotypes of the rows the plans read (falconer.grm._Geno: 2-bit packed,
     `Bed`, or dense), through a per-SNP table that centers them by the mean model's mu (a
     missing call becomes 0, which is the expected-value fill mu = 2 p, never p);
  2. apply every linear plan at once, one sparse product per mode: T_hat = mu_T + W (g - mu),
     stored value = scale * T_hat;  mode 'renormalized' plans form the sum over the called
     members divided by the sum of their weights;
  3. for block methods, decode float32 dosages (NaN missing) of their rows and call
     `impute_block`;
  4. write the (b, t) block to the sink: an in-memory array, or the `fam_impute.v1` store
     (a .npy memmap, optionally uint16 fixed point).

The result is a `FamImputeResult`.  Steps 1-2 run through the fused C kernel (`_kernel`,
`_famimpute.c`) for packed genotypes with a uniform mean, centered and renormalized plans alike:
it reads the 2-bit codes in place and never builds the decoded block.  The NumPy path here is
the reference and the fallback (dense input, a non-uniform mean model, no compiler,
`FSG_NO_KERNEL=1`); the kernel returns the same (b, t) block bit for bit.

Determinism.  A SNP's value is a sum over the same non-zeros in the same order whatever the
block size, and decoding has no cross-thread reductions, so results are bit-identical across
`block_snps` and `n_threads`.

Memory.  On the NumPy path a block of b SNPs holds the decoded rows (`4 b r` bytes, r the rows
read; scipy makes one transposed copy for the product) and about three (b, t) float32 blocks of
output; the default b keeps the sum near 128 MB (the fused kernel holds only the output blocks) (`block_snps` overrides it).  Besides blocks the run holds
the (m, t) store (4 m t bytes, 2 m t as uint16, none as a file memmap) and the plans (sparse W,
megabytes).  Measured, simulated: 30,000 couples, 60,000 parental rows, 3,000 SNPs, packed
genotypes: 2.3 s; peak 1.06 GB with the 360 MB store in memory.
"""
import time
import warnings
from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from .. import grm as _grm
from ..threads import available_cpus
from . import _fill
from . import _gv
from . import _kernel
from ._freq import make_mean_model
from ._plan import attach_mz, mz_add, mz_all_missing, stack_plans
from ._registry import Cascade, Context, resolve
from ._result import FamImputeResult
from ._sink import ParSumSink, write_v1

__all__ = ['impute', 'plan', 'Block']

_BLOCK_BYTES = 1 << 27


class Block:
    """What a block method's `impute_block` gets for one block of SNPs.

    pos      slice into the run's sites: the block's own SNPs
    cols     (b,) SNP indices of the input for those SNPs
    rows     (r,) genotype rows of the method's BlockPlan.rows
    g        (r, b_ext) float32 dosages of those rows, NaN = missing.  Without a halo it is
             the block's own b SNPs; with `BlockPlan.halo` it also holds the halo SNPs on both
             sides (clamped to the chromosome run), and `core` selects the block's own columns
    mu       (b,) float64 expected dosage 2 p of the run's mean model, for the block's SNPs
    ext      slice into the run's sites of the decoded columns of g (equal to `pos` without a halo)
    ext_cols (b_ext,) SNP indices of the columns of g;  ext_mu (b_ext,) their 2 p
    core     slice of g's columns that is the block's own SNPs
    run      slice into the run's sites of the block's chromosome run (the whole run unless the
             plan sets `split_chrom` and the run has `chrom`)
    chrom    the chromosome label of the run (str), None when unknown
    invalid  (b,) bool: SNPs without a usable frequency (the engine writes NaN there)
    read     read(rows, sl) -> (len(rows), n) float32 dosages (NaN missing) of genotype rows at
             the run's sites `sl` (a slice or index array into the sites): for whole-run work
             such as inferring IBD
    per_parent  True when the run wants per-parent values: return (par_sum, mother, father)
             instead of par_sum alone, each (b, n_targets), NaN where not defined
    betas    (b, k) float64 effects of the block's own SNPs when the run streams genetic
             values (`impute(betas=)`), else None: a block method with `pcov_sums` adds its
             per-cell error variances of the genetic values ('gv', 'gv_nan')"""

    def __init__(self, pos, cols, rows, g, mu, ext=None, ext_cols=None, ext_mu=None, run=None,
                 chrom=None, invalid=None, read=None, per_parent=False, betas=None):
        self.pos, self.cols, self.rows, self.g, self.mu = pos, cols, rows, g, mu
        self.ext = pos if ext is None else ext
        self.ext_cols = cols if ext_cols is None else ext_cols
        self.ext_mu = mu if ext_mu is None else ext_mu
        self.core = slice(pos.start - self.ext.start, pos.stop - self.ext.start)
        self.run, self.chrom, self.read, self.per_parent = run, chrom, read, per_parent
        self.betas = betas
        self.invalid = np.zeros(len(cols), dtype=bool) if invalid is None else invalid


def _block_ranges(m, w, runs):
    """(a, b, c0, c1) for each block: SNPs a..b of the sites, in the run c0..c1."""
    return [(a, min(a + w, c1), c0, c1) for c0, c1 in runs for a in range(c0, c1, w)]


def _chrom_runs(chrom, sites):
    """Spans (c0, c1) of consecutive sites on the same chromosome (str labels)."""
    if chrom is None or sites.size == 0:
        return [(0, int(sites.size))]
    lab = np.asarray(chrom).astype(str)[sites]
    brk = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    edges = np.r_[0, brk, lab.size]
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def _proband_rows(targets, fam, n_rows):
    """Sorted distinct genotype rows of the probands: the default is every row of a graph
    node with at least one known parent."""
    if targets is None or (isinstance(targets, str) and targets == 'parents'):
        rows = np.flatnonzero(fam.row_node >= 0)
        node = fam.row_node[rows]
        return rows[(fam.mother[node] >= 0) | (fam.father[node] >= 0)].astype(np.int64)
    t = np.asarray(targets)
    if t.dtype == bool:
        if t.shape != (n_rows,):
            raise ValueError('a boolean targets mask needs one entry per genotype row (%d)'
                             % n_rows)
        return np.flatnonzero(t).astype(np.int64)
    if t.size and t.dtype.kind not in 'iu':
        raise ValueError('targets must be None, rows (integers) or a boolean mask')
    rows = np.unique(t.astype(np.int64).reshape(-1))
    if rows.size and (rows[0] < 0 or rows[-1] >= n_rows):
        raise ValueError('targets: rows out of range [0, %d)' % n_rows)
    return rows


def _build_plans(casc, ctx, probands, say):
    """Assign probands to the methods of a cascade and build their plans.

    Returns (items, assign, methods, aux, fb) with items = [(method, positions, plan)].

    Two cascade rules live here.  (1) Under a PC mean a member without the 'pcs' token gets the
    population mean of the same model (`PCMeanModel.pooled`) and its plan is marked `pooled`, so
    `best` can mix ancestry-specific fallbacks with population-mean methods.  A single method
    keeps the run's mean.  (2) A proband assigned to a block method that may leave SNPs NaN
    (`Method.fill_nan`, snipar) also gets a *fallback* plan from the first later method that
    covers it, in `aux` ([(method, positions, plan)]; `fb` (p,) is the index of that method, -1
    for none): the engine fills the block method's NaN SNPs from it."""
    if isinstance(casc, Cascade):
        casc = casc.for_mean(ctx)          # a cascade's PC form under a PC mean (D-0115)
        if casc.mean:
            ctx.options['cascade_mean'] = 'pc' if casc.mean == 'pc' else 'pop'
            say('%s: %s members' % (casc.key, 'PC-mean' if casc.mean == 'pc'
                                    else 'population-mean'))
    ms = casc.methods if isinstance(casc, Cascade) else [casc]
    single = not isinstance(casc, Cascade)
    if single:
        miss = ms[0].run_tokens_missing(ctx)
        if miss:
            raise ValueError('%s needs %s, which this run does not supply'
                             % (ms[0].key, ', '.join(miss)))
    cas = Cascade(ms)
    cov = cas.coverage(ctx.fam, probands, ctx, skip_unavailable=not single)
    assign = cas.assign(ctx.fam, probands, cov=cov)
    pc_run = (not single) and getattr(ctx.mean, 'kind', None) == 'pc'

    def build(k, pos):
        m = ms[k]
        sub = ctx.sub(probands[pos])
        pooled = pc_run and 'pcs' not in m.requires
        if pooled:
            sub = replace(sub, mean=ctx.mean.pooled())
        p = m.plan(sub) if m.kind == 'linear' else m.prepare(sub)
        if not np.array_equal(p.probands, sub.probands):
            raise ValueError('%s returned a plan for other probands than it was given' % m.key)
        if pooled:
            p.pooled = True
        return p

    items = []
    for k, m in enumerate(ms):
        sel = np.flatnonzero(assign == k)
        if not sel.size:
            say('%s: no probands' % m.label)
            continue
        p = build(k, sel)
        items.append((m, sel, p))
        say('%s: %d probands, %d targets' % (m.label, sel.size, p.n_targets))
    fb = np.full(probands.size, -1, dtype=np.int64)
    for k, m in enumerate(ms[:-1]):
        idx = (np.flatnonzero(assign == k) if m.kind == 'block' and m.fill_nan
               else np.zeros(0, dtype=np.int64))
        if idx.size:
            later = cov[k + 1:, idx]
            has = later.any(axis=0)
            fb[idx[has]] = np.argmax(later, axis=0)[has] + k + 1
    aux = []
    for k in np.unique(fb[fb >= 0]):
        pos = np.flatnonzero(fb == k)
        aux.append((ms[int(k)], pos, build(int(k), pos)))
        say('%s: %d probands as the fallback of a block method' % (ms[int(k)].label, pos.size))
    return items, assign, ms, aux, fb


def _plan_pdiag(p):
    """(t,) posterior variances of a plan's targets (sigma^2 units, mean-parent scale): a block
    plan's from its `pcov_sums` (NaN without), a linear plan's from its pcov or else tau2."""
    if p.kind == 'block':
        s = getattr(p, 'pcov_sums', None)
        if s is None:
            return np.full(p.n_targets, np.nan)
        return (np.asarray(s['v'], dtype=np.float64) + 0.5 * np.asarray(s['nan'])) / max(int(s['n']), 1)
    if getattr(p, 'pcov', None) is not None:
        return np.asarray(sp.csr_matrix(p.pcov).diagonal(), dtype=np.float64)
    return np.asarray(p.tau2, dtype=np.float64)


def _assemble_pcov(items, offsets, aux, aux_rel, n_extra, n_unc, R_s, R_f, R_d, fill_cnt):
    r"""The result's pcov over its target columns, after the pass.

    Block-diagonal over the plans: a linear plan's pcov (without one: its tau2 on the diagonal
    for a BLUP plan, zeros for equal weights), a block plan's
    accumulated variances on the diagonal (NaN without them), with its optional off-diagonal
    sums.  A block target whose NaN SNPs a cascade's fallback filled (rule r: source column s,
    fallback column f, destination d) mixes the two estimators SNP by SNP, so its variance is
    the SNP average: $P_{dd}=(v_s+c_r P^{fb}_{ff}+\tfrac12(n^{nan}_s-c_r))/n$ with $c_r$ the
    filled cells; two columns of one block target (probands whose fallbacks differ) share the
    block method's part and, on the filled cells, the smaller of the two fills.  The
    fallback's covariances with other targets are not carried over (0)."""
    blocks = []
    for (mth, sel, p), o in zip(items, offsets):
        if p.kind == 'block':
            d = _plan_pdiag(p)
            B = sp.lil_matrix((p.n_targets, p.n_targets))
            B.setdiag(d)
            s = getattr(p, 'pcov_sums', None)
            if s is not None and s.get('off'):
                n = max(int(s['n']), 1)
                for (a, b), val in s['off'].items():
                    B[a, b] = B[b, a] = val / n
            blocks.append(B.tocsr())
        elif getattr(p, 'pcov', None) is not None:
            blocks.append(sp.csr_matrix(p.pcov))
        elif getattr(p, 'weights', None) != 'equal' and np.isfinite(p.tau2).all():
            # a BLUP plan without a pcov (lin_*, uaf_*): its tau2 is its posterior variance;
            # off-diagonal entries unknown (0)
            blocks.append(sp.diags(np.asarray(p.tau2, dtype=np.float64), format='csr'))
        else:
            blocks.append(sp.csr_matrix((p.n_targets, p.n_targets)))
    if n_extra:
        blocks.append(sp.csr_matrix((n_extra, n_extra)))
    if n_unc:
        blocks.append(sp.csr_matrix((1, 1)))
    P = sp.block_diag(blocks, format='lil') if blocks else sp.lil_matrix((0, 0))
    if not R_s.size:
        return P.tocsr()
    # the block plan that owns each source column: (v, nan, n) of its targets
    own = {}
    for (mth, sel, p), o in zip(items, offsets):
        if p.kind == 'block':
            own[o] = p
    starts = np.array(sorted(own), dtype=np.int64)
    fb = np.full(sum(p.n_targets for _, _, p in aux), np.nan)
    for (mth, pos, p), a0 in zip(aux, aux_rel):
        fb[a0:a0 + p.n_targets] = _plan_pdiag(p)
    part = {}                                     # destination column -> (source, its fill part)
    for r in range(R_s.size):
        s, d = int(R_s[r]), int(R_d[r])
        o = int(starts[np.searchsorted(starts, s, side='right') - 1])
        p = own[o]
        sums = getattr(p, 'pcov_sums', None)
        if sums is None:
            continue
        loc, n = s - o, max(int(sums['n']), 1)
        nan_s, c = float(sums['nan'][loc]), float(fill_cnt[r])
        fill = c * fb[int(R_f[r])] + 0.5 * (nan_s - c)
        v = float(sums['v'][loc])
        if fill_cnt[r] > 0 or d != s:
            P[d, d] = (v + fill) / n
        part[d] = (s, v, fill, n)
    by_src = {}
    for d, (s, v, fill, n) in part.items():
        by_src.setdefault(s, []).append((d, v, fill, n))
    for s, cols in by_src.items():
        for i in range(len(cols)):
            for j in range(i):
                (d1, v, f1, n), (d2, _, f2, _) = cols[i], cols[j]
                if d1 != d2:
                    P[d1, d2] = P[d2, d1] = (v + min(f1, f2)) / n
    return P.tocsr()


def _maf_sites(src, sites, min_maf, freq, freq_rows, nt, say):
    """The `sites` whose minor allele frequency is at least `min_maf`: from `freq` (one entry
    per SNP of geno) when given, else in-sample over `freq_rows`.  Sites with no usable
    frequency are dropped.  Returns `(sites_kept, pop_mean)` where `pop_mean` is the already-
    computed `MeanModel('pop', ...)` on `sites_kept` when `freq is None` (reused by
    `make_mean_model` to avoid scanning packed genotypes twice), else None."""
    from ._freq import MeanModel
    if not (0.0 <= min_maf < 0.5):
        raise ValueError('min_maf must be in [0, 0.5), got %r' % (min_maf,))
    if freq is not None:
        mm = MeanModel.given(freq, sites, src.m)
        f = mm.freq
    else:
        mm = MeanModel.pop(src, sites, freq_rows, nt)
        f = mm.freq
    with np.errstate(invalid='ignore'):
        keep = np.isfinite(f) & (np.minimum(f, 1.0 - f) >= min_maf)
    say('min_maf %g: %d of %d sites kept' % (min_maf, int(keep.sum()), int(sites.size)))
    if not keep.any():
        raise ValueError('min_maf=%g leaves no site' % min_maf)
    kept = np.ascontiguousarray(sites[keep])
    pop_mm = (MeanModel('pop', f[keep], None if mm.n_obs is None else mm.n_obs[keep])
              if freq is None else None)
    return kept, pop_mm


def _block_accuracy(fam, pp, target, isblk, null_t, pcov, theta, theta_perp, tau2):
    r"""Accuracies of the targets served by a block method, from the posterior variances of the
    pass (in place): $\tau^2_t=P_{tt}$, the SNP average of the per-cell posterior variance of
    the mean parent ($\sigma^2$ units, `_assemble_pcov`, including a cascade's filled cells),
    $\theta_t=1-\tau^2_t/\mathrm{Var}(T_t)$ and $\theta^\perp_t=1-\tau^2_t/\tau^2_{\rm self}$
    with the moments of the target's couple (`parent_moments`), as a linear plan reports them.
    Targets without a variance (a block plan with `pcov=false`) stay NaN.

    theta_perp in [-THETA_PERP_TOL, 0) is rounding (a target with nothing beyond the proband,
    such as an MZ-twin sibship, has tau2 = tau2_self up to it) and is set to 0.  A clearly
    negative value is kept: it is the realized posterior variance exceeding the proband-alone
    one, possible under a relatives' prior at ultra-rare SNPs (fam_impute/methods/rdr.md,
    "SNP set").  Returns (number clipped, number clearly negative, their minimum or NaN)."""
    from ._plan import parent_moments, accuracy
    from .neff import THETA_PERP_TOL
    sel = np.flatnonzero(isblk & (target >= 0) & (target != null_t))
    if not sel.size:
        return 0, 0, float('nan')
    cols, first = np.unique(target[sel], return_index=True)
    i = sel[first]
    d = np.asarray(pcov.diagonal(), dtype=np.float64)[cols]
    var_t, tau2_self, _ = parent_moments(fam, pp.mother[i], pp.father[i])
    th, tp = accuracy(d, var_t, tau2_self)
    with np.errstate(invalid='ignore'):
        rnd = (tp < 0) & (tp >= -THETA_PERP_TOL)
        neg = tp < -THETA_PERP_TOL
    tp = np.where(rnd, 0.0, tp)
    tau2[cols], theta[cols], theta_perp[cols] = d, th, tp
    return int(rnd.sum()), int(neg.sum()), float(tp[neg].min()) if neg.any() else float('nan')


def _block_gv_var(var, items, offsets, aux, aux_rel, R_s, R_f, R_d, fill_gv):
    r"""Error variances of the imputed genetic values of block-method targets (in place in
    `var`, (t_total, k)): $\sum_j\beta_j^2V_{tj}$ over the cells the method imputed (its
    per-cell posterior variance of the parental sum, `pcov_sums['gv']`), plus on its NaN cells
    the fallback's $\tau^2$ where a cascade filled them and the prior 1/2 elsewhere, times
    $\beta_j^2\,4\sigma_j^2$.  Loci in linkage equilibrium, as for linear methods (`_gv`).
    Returns the labels of the block methods that reported."""
    fb = np.full(sum(p.n_targets for _, _, p in aux), np.nan)
    for (mth, pos, p), a0 in zip(aux, aux_rel):
        fb[a0:a0 + p.n_targets] = _plan_pdiag(p)
    done = []
    for (mth, sel, p), o in zip(items, offsets):
        s = getattr(p, 'pcov_sums', None) if p.kind == 'block' else None
        if s is None or 'gv' not in s:
            continue
        g, gn = np.asarray(s['gv']), np.asarray(s['gv_nan'])
        var[o:o + p.n_targets] = g + 0.5 * gn
        for r in np.flatnonzero((R_s >= o) & (R_s < o + p.n_targets)):
            loc = int(R_s[r]) - o
            f = fill_gv[r]
            var[int(R_d[r])] = g[loc] + f * fb[int(R_f[r])] + 0.5 * (gn[loc] - f)
        done.append(mth.label)
    return done


def _plan_profile(mth, p, fam, pp_rep, theta_perp, tau2, theta, pc_run, single, v_pairs):
    r"""The information profile of one plan's targets (`_profile`), as a dict of (t,) arrays
    (split (t, 4)), and for a block plan without posterior variances the expected tau2,
    theta and theta_perp written into the given (t,) slices in place.

    pp_rep  (mother, father) nodes of each target's couple (for Var(T) and tau2_self)."""
    from ._plan import parent_moments, accuracy
    from . import _profile as P
    t = p.n_targets
    out = {}
    uses_pc_mean = ('pcs' in mth.requires) if p.kind == 'block' else (
        pc_run and not bool(getattr(p, 'pooled', False)))
    if p.kind == 'linear':
        m = P.linear_mean_weight(p)
        split = getattr(p, 'info_split', None)
        if split is None and getattr(p, 'theta_perp_by', None) is not None:
            cats = list(p.categories)
            cum = np.column_stack([p.theta_perp_by[:, cats.index('deg_leq%d' % k)]
                                   for k in (1, 2, 3)])
            split = P.split_from_cumulative(cum, theta_perp)
        if split is None:
            split = np.full((t, 4), np.nan)
        else:
            split = P._rescale(np.asarray(split, dtype=np.float64), theta_perp)
        frm = np.full(t, 'mse' if p.weights == 'equal' else 'closed_form', dtype=object)
    else:
        info = mth.profile_inputs(p) if hasattr(mth, 'profile_inputs') else None
        split = np.full((t, 4), np.nan)
        m = np.full(t, np.nan)
        frm = np.full(t, 'posterior', dtype=object)
        if info is None:
            frm[~np.isfinite(theta_perp)] = ''
        else:
            var_t, t2s, _ = parent_moments(fam, pp_rep[0], pp_rep[1])
            v = v_pairs['phased' if info['phased'] else 'unphased']
            t2_nuc = P.expected_snipar_tau2(info['n_kids'], info['one_parent'], v)
            vf, mf = P.relatives_factors(info['r2'], info['s'], info['kappa'])
            share = np.asarray(info['share'], dtype=np.float64)
            t2_tot = t2_nuc * (share * vf).sum(axis=1)
            tp_nuc_th = accuracy(t2_nuc, var_t, t2s)[1]
            tp_tot_th = accuracy(t2_tot, var_t, t2s)[1]
            nan = ~np.isfinite(theta_perp)
            if nan.any():
                tau2[nan] = t2_tot[nan]
                th, tp = accuracy(t2_tot[nan], var_t[nan], t2s[nan])
                theta[nan], theta_perp[nan] = th, tp
                frm[nan] = 'expected'
            with np.errstate(invalid='ignore', divide='ignore'):
                ratio = np.where(tp_tot_th > 0, np.clip(tp_nuc_th / tp_tot_th, 0.0, 1.0), 1.0)
            tp_nuc = theta_perp * ratio
            split = np.column_stack([tp_nuc, theta_perp - tp_nuc, np.full((t, 2), np.nan)])
            split[:, 1] = np.maximum(split[:, 1], 0.0)
            # mean weight: the nuclear part lies on the line m = 1 - theta (an allele is read or
            # filled at the frequency); the relatives then shrink each parent's share
            t2n = t2s * (1.0 - tp_nuc)
            m = (t2n / var_t) * (share * mf).sum(axis=1)
            out['rel_lumped'] = True
    mm = np.where(m <= 1e-12, 'none', 'pc' if uses_pc_mean else 'pooled').astype(object)
    mm[~np.isfinite(m)] = ''
    out.update(split=split, mean_weight=m, theta_perp_from=frm, mean_model=mm)
    return out


def _assemble_profile(fam, pp, target, items, offsets, aux, aux_rel, R_s, R_f, R_d, fill_cnt,
                      n_valid, t_total, null_t, theta, theta_perp, tau2, mu, single):
    r"""The result's `InfoProfile` over its target columns (`_profile`), after the pass and
    `_block_accuracy`.  Block targets without posterior variances get their expected tau2,
    theta and theta_perp here (`theta_perp_from` 'expected').  A block target whose NaN SNPs
    a cascade's fallback filled mixes the two methods' profiles by the share of SNPs each
    served, scaled to the target's theta_perp."""
    from . import _profile as P
    prof = P.InfoProfile.empty(t_total)
    pc_run = getattr(mu, 'kind', None) == 'pc'
    freq = (mu.pooled() if pc_run else mu).freq
    v_pairs = {'unphased': None, 'phased': P.pair_variances(freq, phased=True)}
    if any(p.kind == 'block' for _, _, p in list(items) + list(aux)):
        v_pairs['unphased'] = P.pair_variances(freq)
    def rep_parents(p, o, sel):
        first = np.full(p.n_targets, -1, dtype=np.int64)
        loc = np.asarray(p.target)
        first[loc[::-1]] = np.asarray(sel)[::-1]
        ok = first >= 0
        mo = np.full(p.n_targets, -1, dtype=np.int64)
        fa = np.full(p.n_targets, -1, dtype=np.int64)
        mo[ok], fa[ok] = pp.mother[first[ok]], pp.father[first[ok]]
        return mo, fa

    def fill(dst, d):
        prof.theta_perp_from[dst] = d['theta_perp_from']
        prof.tp_nuclear[dst] = d['split'][:, 0]
        rel = (d['split'][:, 1] if d.get('rel_lumped')
               else np.nansum(d['split'][:, 1:], axis=1))
        prof.tp_relatives[dst] = np.where(np.isfinite(d['split'][:, 0]), rel, np.nan)
        for k, c in enumerate(('tp_deg2', 'tp_deg3', 'tp_deg4')):
            getattr(prof, c)[dst] = np.nan if d.get('rel_lumped') else d['split'][:, k + 1]
        prof.mean_model[dst] = d['mean_model']
        prof.mean_weight[dst] = d['mean_weight']

    for (mth, sel, p), o in zip(items, offsets):
        sl = slice(o, o + p.n_targets)
        d = _plan_profile(mth, p, fam, rep_parents(p, o, sel), theta_perp[sl], tau2[sl],
                          theta[sl], pc_run, single, v_pairs)
        fill(np.arange(o, o + p.n_targets), d)
    if R_s.size:
        afp = []
        for (mth, pos, p), a0 in zip(aux, aux_rel):
            afp.append((a0, p.n_targets, _plan_profile(
                mth, p, fam, rep_parents(p, a0, pos), np.asarray(p.theta_perp, float).copy(),
                np.asarray(p.tau2, float).copy(), np.asarray(p.theta, float).copy(), pc_run,
                single, v_pairs)))
        base = prof.columns()
        base = {k: v.copy() for k, v in base.items()}

        def fb_of(f):
            for a0, n, d in afp:
                if a0 <= f < a0 + n:
                    return d, f - a0
            return None, -1

        for r in range(R_s.size):
            s_, d_, f_ = int(R_s[r]), int(R_d[r]), int(R_f[r])
            a = float(fill_cnt[r]) / max(int(n_valid), 1)
            for c in P.PROFILE_COLUMNS:
                getattr(prof, c)[d_] = base[c][s_]
            if a <= 0:
                continue
            fd, k = fb_of(f_)
            if fd is None:
                continue
            bs = np.array([base['tp_nuclear'][s_], base['tp_relatives'][s_], 0.0, 0.0])
            fs = fd['split'][k]
            fs = np.array([fs[0], np.nansum(fs[1:]), 0.0, 0.0])
            mix = P._rescale(((1 - a) * np.nan_to_num(bs) + a * np.nan_to_num(fs))[None],
                             theta_perp[d_:d_ + 1])[0]
            prof.tp_nuclear[d_], prof.tp_relatives[d_] = mix[0], mix[1]
            prof.tp_deg2[d_] = prof.tp_deg3[d_] = prof.tp_deg4[d_] = np.nan
            prof.mean_weight[d_] = (1 - a) * base['mean_weight'][s_] + a * fd['mean_weight'][k]
            if fd['mean_model'][k] not in ('', 'none', base['mean_model'][s_]):
                prof.mean_model[d_] = 'mixed'
    if null_t >= 0:
        prof.theta_perp_from[null_t] = ''
        prof.mean_model[null_t] = ''
    return prof


def expected_block_accuracy(p, mth, fam, freq=None):
    r"""(theta_perp, tau2) of a block plan's targets before genotypes: the plan's own values,
    and where they are NaN the expected ones of the information profile's theory (`_profile`,
    as `_plan_profile` gives a block plan run without posterior variances), from the graph
    `fam` and the frequencies `freq` (needed unless the plan is phased).  Without either, or for
    a block method with no theory (`profile_inputs`), the NaN stay."""
    from . import _profile as P
    tp = np.asarray(p.theta_perp, dtype=np.float64).copy()
    t2 = np.asarray(p.tau2, dtype=np.float64).copy()
    th = np.asarray(p.theta, dtype=np.float64).copy()
    if fam is None or not hasattr(mth, 'profile_inputs') or np.all(np.isfinite(tp)):
        return tp, t2
    phased = bool(mth.profile_inputs(p)['phased'])
    f = None if freq is None else np.asarray(freq, dtype=np.float64)
    if f is not None:
        f = f[np.isfinite(f) & (f > 0) & (f < 1)]
        f = f if f.size else None
    if f is None and not phased:
        return tp, t2
    v_pairs = {'phased': P.pair_variances(np.array([0.5]) if f is None else f, phased=True),
               'unphased': None if phased else P.pair_variances(f)}
    t = p.n_targets
    first = np.full(t, -1, dtype=np.int64)
    loc = np.asarray(p.target, dtype=np.int64)
    first[loc[::-1]] = np.arange(loc.size)[::-1]
    pp = fam.parents_of(p.probands)
    ok = first >= 0
    mo = np.full(t, -1, dtype=np.int64)
    fa = np.full(t, -1, dtype=np.int64)
    mo[ok], fa[ok] = pp.mother[first[ok]], pp.father[first[ok]]
    _plan_profile(mth, p, fam, (mo, fa), tp, t2, th, False, True, v_pairs)
    return tp, t2


def _neff_setup(items, offsets, aux, aux_rel, fam, pp, target, status, theta_perp, tau2,
                t_total, null_t, R_s, R_f, R_d, rule_n, m, calib_k):
    """The stage-5 N_eff accumulator (`_neff_stage.Stage5Neff`) of a run, and the per-rule
    weights of the cascade fills: (acc, fill_w_tp, fill_w_n, col_linear).  Block plans with
    posterior variances get the per-cell hook in their `pcov_sums` ('snp_w', 'snp_t2s',
    'snp_theta', 'snp_n'; see methods/snipar.py `_pcov_add`)."""
    from . import _neff_stage as NS
    from ._plan import parent_moments
    col_kind = np.zeros(t_total, dtype=np.int8)          # 1 linear, 2 block
    hooked = np.zeros(t_total, dtype=bool)
    for (mth, sel, p), o in zip(items, offsets):
        col_kind[o:o + p.n_targets] = 1 if p.kind == 'linear' else 2
        if p.kind == 'block' and getattr(p, 'pcov_sums', None) is not None:
            hooked[o:o + p.n_targets] = True
            T = p.n_targets
            first = np.full(T, -1, dtype=np.int64)
            loc = np.asarray(p.target, dtype=np.int64)
            first[loc[::-1]] = np.asarray(sel)[::-1]
            okf = first >= 0
            mo = np.full(T, -1, dtype=np.int64)
            fa = np.full(T, -1, dtype=np.int64)
            mo[okf], fa[okf] = pp.mother[first[okf]], pp.father[first[okf]]
            _, t2s, _ = parent_moments(fam, mo, fa)
            p.pcov_sums.update(snp_w=np.bincount(loc, minlength=T).astype(np.float64),
                               snp_t2s=np.asarray(t2s, dtype=np.float64),
                               snp_theta=np.zeros(m), snp_n=np.zeros(m))
    for s, d in zip(R_s, R_d):                         # extra columns follow their source
        if d != s:
            col_kind[d], hooked[d] = col_kind[s], hooked[s]
    tgt = np.asarray(target, dtype=np.int64)
    okp = (tgt >= 0) & (tgt != null_t)
    cnt = np.bincount(tgt[okp], minlength=t_total).astype(np.float64)
    lin = col_kind == 1
    with np.errstate(invalid='ignore'):
        bad = lin & ~(np.isfinite(theta_perp) & (theta_perp >= 0))
    cnt[bad] = 0.0                                     # theta_perp < 0 (af_*) or unknown
    cnt[col_kind == 0] = 0.0
    st_t = NS.rep_status(tgt, status, t_total)
    om = NS.target_omega(st_t, tau2, theta_perp, np.ones(t_total, dtype=bool))
    acc = NS.Stage5Neff(t_total, m, tgt, cnt, lin, np.where(lin, theta_perp, np.nan), om, hooked,
                        calib_k)
    # cascade fills of hooked block targets: the fallback's theta_perp on the filled cells
    aux_tp = np.full(sum(p.n_targets for _, _, p in aux), np.nan)
    for (mth, pos, p), a0 in zip(aux, aux_rel):
        aux_tp[a0:a0 + p.n_targets] = p.theta_perp
    hk = hooked[R_s] if R_s.size else np.zeros(0, dtype=bool)
    ftp = aux_tp[R_f] if R_f.size else np.zeros(0)
    with np.errstate(invalid='ignore'):
        w_n = np.where(hk & np.isfinite(ftp) & (ftp >= 0), np.asarray(rule_n, dtype=np.float64), 0.0)
    w_tp = w_n * np.nan_to_num(ftp)
    return acc, w_tp, w_n, lin


def plan(fam, method, targets=None, *, n_rows=None, mean=None, options=None, ibd=None):
    """The plan(s) of `method` for the probands `targets` (default: every genotyped node with
    a known parent), without genotypes: weights, theta, theta_perp and tau2 can be tabulated
    before a run.  Returns the LinearPlan (or BlockPlan) for a single method, a list of them
    (one per method that serves a proband, in cascade order) for a list or a cascade.
    `mean` (a MeanModel) is only needed by methods that read it; `ibd` only decides which
    probands a method that needs IBD covers (snipar's sibships).

    `plan.neff()` (or `plan_neff(plans)` for a list) tabulates the a-priori N_eff (tier A of
    the N_eff design); a block method's expected theta_perp there needs `mean` (its
    frequencies) unless the run is phased."""
    n_rows = fam.n_rows if n_rows is None else int(n_rows)
    probands = _proband_rows(targets, fam, n_rows)
    casc = resolve(method)
    ctx = Context(fam, probands, mean, n_rows, None, dict(options or {}), ibd)
    items = _build_plans(casc, ctx, probands, lambda *a: None)[0]
    plans = [p for _, _, p in items]
    # what plan.neff() needs for a block method's expected theta_perp (`_neff_stage`)
    freq = getattr(mean, 'freq', None)
    for mth, _, p in items:
        if p.kind == 'block':
            p._neff_ctx = (mth, fam, freq)
    if isinstance(casc, Cascade):
        return plans
    if not plans:
        raise ValueError('%s covers none of the probands' % casc.key)
    return plans[0]


def impute(geno, fam, method='best', *, targets=None, freq=None, mean=None, freq_rows=None,
           sites=None, block_snps=None, out=None, dtype='float32', n_threads=1, log=None,
           ids=None, bim=None, ibd=None, phased=None, pcs=None, chrom=None, pos=None, cm=None,
           kinship='expected', per_parent=False, betas=None, store=True, mean_options=None,
           neff=True, neff_snps=20000, min_maf=None):
    """Impute the parental sums of probands from their family (design 10.1).

    geno      genotypes as in falconer.grm.build: a falconer.geno.Bed, a (packed, n) tuple,
              or dense (n, m) dosages of the counted allele A1 (NaN or negative = missing).
              Genotype row i is individual i of `fam` (FamilyGraph rows)
    fam       the FamilyGraph (its n_rows must not exceed the rows of geno)
    method    a registry key (`'uaf_pop'`, `'lin_eq2:weights=equal'`), a Method, or a list of
              them: a cascade, each proband taking the first method that covers it.
              `methods()` lists the registry.  Default 'best' (D-0167): observed parents, then
              `transmission` whenever the run gives a pedigree, haplotype IBD segments in cM
              and cm= (tilt off by default, D-0177; kappa 1; 'best:tilt=true', 'best:tilt_kappa=...' pass
              through), then as fallback snipar_rel with the exact Mendelian prior, glaive and
              the frequency methods (methods/best.py); with PCs given (`pcs=`, mean='pc' or a
              MeanModel.pc) the fallback's PC form, every relatives-based member on the PC
              mean (D-0115; 'best:mean=pop' opts out).  `source`, `transmission['path']` and
              diagnostics['cascade_skipped'] record which method served each proband
    targets   the probands: None or 'parents' (every genotyped node with a known parent),
              genotype rows, or a boolean mask over the rows
    freq      (m,) external frequencies of A1, one per SNP of geno (mean='given')
    mean      None (given if freq else 'pop'; 'pc' when a method requires the 'pcs' token, e.g.
              uaf_pc), 'pop' (in-sample over `freq_rows`), 'given', 'pc' (the PC mean: see
              falconer.fam_impute._pcfreq), or a MeanModel (e.g. MeanModel.pc(...))
    freq_rows rows the in-sample frequencies are computed over (default: all rows of geno)
    sites     SNP indices to impute (default all); the result's `sites`
    min_maf   None, or keep only the `sites` whose minor allele frequency (in-sample over
              `freq_rows`, or `freq` when given) is at least this.  The result's `sites`, its
              theta_perp and tau2 and the RDR GRM built from `rdr_args` (on the genotypes of
              those sites) then share one SNP set.  Use the GRM's MAF floor: under the
              standardized weighting a single ultra-rare cell can dominate a family's realized
              tau2 (fam_impute/methods/rdr.md, "SNP set")
    block_snps  SNPs per block (default: sized to about 128 MB of working blocks, see the
              module docstring); results do not depend on it
    out       a path prefix: the fam_impute.v1 fileset is written there (par_sum.npy block by
              block through a memmap) and the result's arrays are memory-mapped from it.  None:
              in memory
    dtype     'float32' (NaN = not imputed) or 'uint16' (fixed point x65534/4, 65535 = not
              imputed; the result's arrays decode on indexing)
    n_threads decode threads (None: all CPUs); results do not depend on it
    log       callable taking one line
    ids, bim  DataFrames with FID/IID (one row per genotype row) and the source .bim, for the
              v1 files; taken from a Bed when not given
    ibd, phased, pcs, chrom, pos, cm   inputs of block methods and the PC mean (`pcs`: one row
              per genotype row, the PC mean's given scores).  `chrom`
              (labels), `pos` (bp) and `cm` are (m,) arrays with one entry per SNP of geno
              (indexed like `sites`); a Bed supplies chrom and pos from its .bim when they
              are not given.  `ibd`: snipar's IBD states in bp (methods/snipar.py) or
              haplotype segments in cM, transmission's input (methods/transmission.py), which
              `best` then runs first; `phased`: the haplotypes of either
    kinship   'expected' (pedigree-expected kinship) or 'realized' (realized kinship on both
              sides, for glaive and BLUP lin on FamilyGraph.from_structure(fs, realized=...);
              design 8.2); recorded in the manifest
    per_parent  ask block methods for per-parent values: `target_mother` / `target_father`
              of the result (in memory, float32, never written to the fileset), NaN for the
              targets whose method gives only the sum (linear methods, for now)
    betas     effects (n_snps_of_geno,) or (n_snps_of_geno, k): the imputed parental genetic
              values $\\sum_j\\beta_j \\hat S_j$ (parental-sum scale) are accumulated block by
              block for any method and returned in `gv` (n_o, k), with `gv_var` for linear
              methods (design section 7, `_gv`)
    store     False: do not keep the imputed values, only the genetic values (needs betas); the
              result's `par_sum` is then a NaN placeholder and no fileset is written
    mean_options  dict of options of the PC mean (n_pcs, max_pcs, unrelated, missing, shrink,
              ...: MeanModel.pc) when it is built here
    neff      True (default): the stage-5 N_eff (fam_impute/methods/neff.md): per SNP the
              result's `neff_snp` (Theta, Omega_pp, Omega_pm, Omega_mm, n_covered), per proband
              `theta_perp_emp` (the calibration statistic), `diagnostics['neff']` (the cohort
              table of `result.neff()` and the calibration per method) and the headline log
              lines.  False skips it
    neff_snps the calibration statistic uses every k-th SNP of the run, k = ceil(m / neff_snps)
              (default at most 20,000 SNPs: it decodes the probands' genotypes there); None
              uses every SNP, 0 none

    Probands that no method covers get NaN and `source == ''`.  Returns a FamImputeResult."""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    if kinship not in ('expected', 'realized'):
        raise ValueError("kinship must be 'expected' or 'realized', got %r" % (kinship,))
    lib = _grm._lib()
    src = _grm._Geno(geno, lib)
    nt = int(n_threads) if n_threads else available_cpus()
    if fam.n_rows > src.n:
        raise ValueError('the family graph has %d genotype rows, geno only %d'
                         % (fam.n_rows, src.n))
    m_all = src.m
    sites = (np.arange(m_all, dtype=np.int64) if sites is None
             else np.ascontiguousarray(np.asarray(sites, dtype=np.int64).reshape(-1)))
    if sites.size and (sites.min() < 0 or sites.max() >= m_all):
        raise ValueError('sites out of range [0, %d)' % m_all)
    maf_pop = None
    if min_maf is not None:
        sites, maf_pop = _maf_sites(src, sites, float(min_maf), freq, freq_rows, nt, say)
    m = int(sites.size)
    if dtype not in ('float32', 'uint16'):
        raise ValueError("dtype must be 'float32' or 'uint16'")
    if not store and betas is None:
        raise ValueError('store=False keeps only genetic values: pass betas')
    if not store and out is not None:
        raise ValueError('store=False writes no fileset: out must be None')
    betas_m = None if betas is None else _gv.as_betas(betas, m_all)
    bim = bim if bim is not None else src.bim
    ids = ids if ids is not None else src.fam

    # probands, the mean model, the plans
    t0 = time.time()
    probands = _proband_rows(targets, fam, src.n)
    if probands.size and probands[-1] >= fam.n_rows:
        raise ValueError('proband rows up to %d are outside the family graph (%d genotype rows): '
                         'build it with n_rows=%d' % (probands[-1], fam.n_rows, src.n))
    n = int(probands.size)
    casc = resolve(method)
    if mean is None and freq is None and any(
            'pcs' in m.requires for m in (casc.methods if isinstance(casc, Cascade) else [casc])
    ) and not (isinstance(casc, Cascade) and casc.pcs_on_request and pcs is None):
        mean = 'pc'
    if maf_pop is not None and freq is None and (mean is None or mean == 'pop'):
        mu = maf_pop
    else:
        mu = make_mean_model(mean, freq, src, sites, freq_rows, nt, fam=fam, pcs=pcs,
                             options=mean_options, log=say)
    if src.bim is not None:
        if chrom is None and 'CHR' in src.bim:
            chrom = src.bim['CHR'].to_numpy()
        if pos is None and 'BP' in src.bim:
            pos = src.bim['BP'].to_numpy()
    ctx = Context(fam, probands, mu, src.n, sites, {'kinship': kinship, 'n_threads': nt}, ibd,
                  phased, pcs, chrom, pos, cm, say)
    items, assign, ms, aux, fb = _build_plans(casc, ctx, probands, say)
    timing = {'plan': time.time() - t0}
    n_unc = int((assign < 0).sum())
    if n_unc:
        say('%d of %d probands are covered by no method: NaN, source empty' % (n_unc, n))
    if mu.invalid.any():
        say('%d SNP(s) without a usable frequency: NaN' % int(mu.invalid.sum()))

    # target layout: the plans' targets in order, then one column per extra mixed (snipar,
    # fallback) pair, then one all-NaN target for the uncovered.  The fallback plans' columns
    # (`aux`) follow those, beyond the stored columns: they are computed but not stored
    offsets, off = [], 0
    for _, _, p in items:
        offsets.append(off)
        off += p.n_targets
    off_main = off
    aux_rel, ao = [], 0
    for _, _, p in aux:
        aux_rel.append(ao)
        ao += p.n_targets
    target = np.full(n, -1, dtype=np.int64)
    for (mth, sel, p), o in zip(items, offsets):
        target[sel] = o + p.target
    isblk = np.zeros(n, dtype=bool)
    for mth, sel, p in items:
        isblk[sel] |= p.kind == 'block'
    fcol = np.full(n, -1, dtype=np.int64)       # the fallback's column, relative to the aux block
    fidx = np.full(n, -1, dtype=np.int64)       # which aux plan
    for j, ((mth, pos, p), a0) in enumerate(zip(aux, aux_rel)):
        fcol[pos] = a0 + p.target
        fidx[pos] = j
    # a (block target, fallback target) pair is one rule: the first pair of a block target is
    # filled in place, further pairs get a column of their own (probands of one family whose
    # fallbacks differ)
    ib = np.flatnonzero(isblk)
    pair_of, rule_of_pair, n_extra = None, np.zeros(0, dtype=np.int64), 0
    R_s = R_f = R_d = np.zeros(0, dtype=np.int64)
    if aux and ib.size:
        up, first_at, pair_of = np.unique(np.stack([target[ib], fcol[ib]], 1), axis=0,
                                          return_index=True, return_inverse=True)
        pair_of = pair_of.ravel()
        first = np.r_[True, up[1:, 0] != up[:-1, 0]]
        n_extra = int((~first).sum())
        dest = np.where(first, up[:, 0], off_main + np.cumsum(~first) - 1)
        target[ib] = dest[pair_of]
        has = up[:, 1] >= 0
        R_s, R_f, R_d = up[has, 0], up[has, 1], dest[has]
        rule_of_pair = np.full(up.shape[0], -1, dtype=np.int64)
        rule_of_pair[has] = np.arange(int(has.sum()))
        rule_label = [aux[int(fidx[ib[i]])][0].label for i in first_at[has]]
        rule_src = [None] * len(rule_label)              # the block method's label, set below
        rule_first = ib[first_at[has]]
    t_total = off_main + n_extra + (1 if n_unc else 0)
    null_t = off_main + n_extra if n_unc else -1
    if n_unc:
        target[assign < 0] = null_t
    t_cols = t_total + ao
    status = np.full((n, 2), -1, dtype=np.int8)
    source = np.full(n, '', dtype=object)
    theta, theta_perp, tau2 = (np.full(t_total, np.nan) for _ in range(3))
    tid = np.array(['uncovered'] * t_total, dtype=object)
    weights = set()
    for (mth, sel, p), o in zip(items, offsets):
        status[sel] = p.status
        source[sel] = p.source
        sl = slice(o, o + p.n_targets)
        theta[sl], theta_perp[sl], tau2[sl] = p.theta, p.theta_perp, p.tau2
        tid[sl] = (p.target_ids if p.target_ids is not None
                   else ['%s:%d' % (p.key, i) for i in range(p.n_targets)])
        weights.add(p.weights)
    for r in range(R_s.size):
        rule_src[r] = source[rule_first[r]]
        if R_d[r] != R_s[r]:
            tid[R_d[r]] = '%s+%s' % (tid[R_s[r]], rule_label[r])
    pp = fam.parents_of(probands)

    # stage-5 N_eff (`_neff_stage`): per-SNP Theta and Omega~, the probands' calibration sums
    nacc = None
    t_neff = 0.0
    if neff:
        rule_n = np.zeros(R_s.size)
        if R_s.size:
            r_of0 = rule_of_pair[pair_of]
            rule_n = np.bincount(r_of0[r_of0 >= 0], minlength=R_s.size).astype(np.float64)
        calib_k = (1 if neff_snps is None else
                   (0 if int(neff_snps) <= 0 else max(1, -(-m // int(neff_snps)))))
        nacc, fill_wtp, fill_wn, neff_lin = _neff_setup(
            items, offsets, aux, aux_rel, fam, pp, target, status, theta_perp, tau2, t_total,
            null_t, R_s, R_f, R_d, rule_n, m, calib_k)
        neff_design = (mu.row_design(probands) if getattr(mu, 'kind', None) == 'pc'
                       and hasattr(mu, 'row_design') else None)

    run_items = ([(mth, p, o) for (mth, _, p), o in zip(items, offsets)]
                 + [(mth, p, t_total + a0) for (mth, _, p), a0 in zip(aux, aux_rel)])
    lin = [(mth, p, o) for mth, p, o in run_items if p.kind == 'linear']
    blk = [(mth, p, o) for mth, p, o in run_items if p.kind == 'block']
    groups = []                     # (Stacked, global target columns, mean model of the group)
    for mode in ('centered', 'renormalized'):
        for pooled in (False, True):
            ps = [(p, o) for _, p, o in lin
                  if p.mode == mode and bool(getattr(p, 'pooled', False)) == pooled]
            if ps:
                stk = attach_mz(stack_plans([p for p, _ in ps]), fam)
                tcols = np.concatenate([np.arange(o, o + p.n_targets) for p, o in ps])
                groups.append((stk, tcols, mu.pooled() if pooled else mu))
    # the posterior covariance is assembled after the pass: a block method's (snipar's) is
    # accumulated during it (BlockPlan.pcov_sums)
    want_pcov = (any(getattr(p, 'pcov', None) is not None for _, p, _ in lin)      # incl. fallbacks
                 or any(getattr(p, 'pcov_sums', None) is not None for _, p, _ in blk))

    # block size
    r_max = max([g[0].rows.size for g in groups] + [p.rows.size for _, p, _ in blk] + [1])
    if block_snps:
        w = int(block_snps)
    else:
        # the decoded block, scipy's transposed copy of it, and about three (b, t) blocks
        w = int(min(8192, max(16, _BLOCK_BYTES // (4 * (2 * r_max + 3 * t_cols + 1)))))
        w = max([w] + [int(p.min_snps) for _, p, _ in blk])
    w = max(1, min(w, max(m, 1)))
    split = any(p.split_chrom for _, p, _ in blk)
    if split and ctx.chrom is None:
        say('note: no chrom given, so the sites are treated as one chromosome')
    ranges = _block_ranges(m, w, _chrom_runs(ctx.chrom, sites) if split else [(0, m)])
    n_blocks = len(ranges)
    say('fam_impute: %d probands, %d targets, %d SNPs; %d block(s) of up to %d SNPs; %s'
        % (n, t_total, m, n_blocks, w, ', '.join(mth.label for mth, _, _ in items) or 'no method'))
    if per_parent and not any(p.kind == 'block' for _, _, p in items):
        say('note: per_parent asks block methods for it; none is in this run, so '
            'target_mother / target_father are None')
    Mo = Fa = None
    if per_parent and any(p.kind == 'block' for _, _, p in items):
        Mo = np.full((t_total, m), np.nan, dtype=np.float32)
        Fa = np.full((t_total, m), np.nan, dtype=np.float32)
        if lin:
            say('note: per_parent: the linear methods give only the sum; their targets are NaN')
    chrom_lab = None if ctx.chrom is None else np.asarray(ctx.chrom).astype(str)

    def read(rows, sl):
        """float32 (len(rows), n_sites) dosages, NaN = missing, at the run's sites `sl`."""
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        cols_r = sites[sl]
        out = np.empty((cols_r.size, rows.size), dtype=np.float32)
        if rows.size and cols_r.size:
            src.decode(rows, cols_r, _fill.decode_luts(src, mu.mu_block(sl), 'nan'), out, nt)
        return out.T

    # the pass
    sink = (ParSumSink(m, t_total, dtype, None if out is None else str(out) + '.par_sum.npy')
            if store else _gv.NullSink(m, t_total))
    gvacc = None if betas_m is None else _gv.GVAccumulator(betas_m, sites, mu, t_total)
    need2 = any(g[0].mode == 'renormalized' or any(p.count_filled for p in g[0].plans)
                or g[0].mz is not None for g in groups)
    fill_cnt = np.zeros(R_s.size, dtype=np.int64)         # SNP cells each rule filled
    fill_gv = (np.zeros((R_s.size, gvacc.k)) if gvacc is not None
               else None)                                 # their sum of beta^2 4 sigma^2
    ext_s, ext_d = R_s[R_d != R_s], R_d[R_d != R_s]
    # the fused kernel (FI-10) applies a packed, uniform-mean group straight from the 2-bit
    # genotypes; the NumPy path below is its reference and the fallback
    fused = [None] * len(groups)
    for gi, (stk, tcols, gm) in enumerate(groups):
        if stk.rows.size and _kernel.available(src, gm):
            fused[gi] = _kernel.Fused(stk, tcols, stk.mode == 'centered'
                                      and any(p.count_filled for p in stk.plans))
    r_lin = max([g[0].rows.size for gi, g in enumerate(groups) if fused[gi] is None] + [0])
    buf = np.empty(w * r_lin, dtype=np.float32) if r_lin > 0 else None
    buf2 = np.empty(w * r_lin, dtype=np.float32) if need2 and r_lin > 0 else None
    Yb = np.empty((w, max(t_cols, 1)), dtype=np.float32)
    filled = {}
    t_dec = t_app = t_wr = 0.0
    for a, b_end, c0, c1 in ranges:
        b = b_end - a
        sl = slice(a, b_end)
        cols = sites[sl]
        mub = mu.mu_block(sl)
        Y = Yb[:b, :t_cols]
        Y.fill(np.nan)
        for gi, (stk, tcols, gm) in enumerate(groups):
            r = stk.rows.size
            if r == 0 and gm.uniform:
                Y[:, tcols] = (mub[:, None] * stk.scale[None, :]).astype(np.float32)
                continue
            if fused[gi] is not None:
                ta = time.time()
                fused[gi].apply(src, cols, mub, Y, nt)
                t_app += time.time() - ta
                continue
            D = buf[:b * r].reshape(b, r) if r else np.empty((b, 0), dtype=np.float32)
            ta = time.time()
            if stk.mode == 'centered' and not gm.uniform:
                tb = ta
                Z = np.asarray(gm.apply_centered(src, stk, sl, cols, D, nt), dtype=np.float32)
            elif stk.mode == 'centered':
                src.decode(stk.rows, cols, _fill.decode_luts(src, mub, 'centered'), D, nt)
                tb = time.time()
                Z = np.asarray((stk.W0 @ D.T).T)
                if stk.mz is not None:
                    O = buf2[:b * r].reshape(b, r)
                    src.decode(stk.rows, cols, _fill.decode_luts(src, mub, 'missing'), O, nt)
                    np.subtract(1.0, O, out=O)          # 1 where called
                    mz_add(stk.mz, Z, D, O)
                Z += mub.astype(np.float32)[:, None]
                Z *= stk.scale[None, :]
            elif not gm.uniform:
                raise NotImplementedError("a 'renormalized' plan with a non-uniform mean model")
            else:
                src.decode(stk.rows, cols, _fill.decode_luts(src, mub, 'raw'), D, nt)
                O = buf2[:b * r].reshape(b, r)
                src.decode(stk.rows, cols, _fill.decode_luts(src, mub, 'missing'), O, nt)
                np.subtract(1.0, O, out=O)              # 1 where called
                tb = time.time()
                num = np.asarray((stk.W0 @ D.T).T)
                cnt = np.asarray((stk.W0 @ O.T).T)
                if stk.mz is not None:
                    mz_add(stk.mz, num, D, O, cnt)
                with np.errstate(divide='ignore', invalid='ignore'):
                    Z = np.where(cnt > 0, num / cnt, mub.astype(np.float32)[:, None])
                Z *= stk.scale[None, :]
            t_dec += tb - ta
            t_app += time.time() - tb
            Y[:, tcols] = Z
            for k, p in enumerate(stk.plans):
                if p.count_filled and stk.mode == 'centered':
                    o0, o1 = stk.offset[k], stk.offset[k + 1]
                    Wp = stk.W0[o0:o1]
                    Wp = sp.csr_matrix((np.ones_like(Wp.data), Wp.indices, Wp.indptr),
                                       shape=Wp.shape)
                    M = buf2[:b * r].reshape(b, r)
                    src.decode(stk.rows, cols, _fill.decode_luts(src, mub, 'missing'), M, nt)
                    hit = np.asarray((Wp @ M.T)) > 0
                    if stk.mz is not None:      # a group is filled only when no member is called
                        gs = np.flatnonzero((stk.mz.target >= o0) & (stk.mz.target < o1))
                        if gs.size:
                            am = mz_all_missing(stk.mz, M)
                            np.logical_or.at(hit, stk.mz.target[gs] - o0, am[:, gs].T)
                    filled[p.key] = filled.get(p.key, 0) + int(hit.sum())
        for mth, p, o in blk:
            r = p.rows.size
            lo, hi = max(a - p.halo, c0), min(b_end + p.halo, c1)
            esl = slice(lo, hi)
            ecols = sites[esl]
            tb = time.time()
            G = np.empty((hi - lo, r), dtype=np.float32)
            if r:
                src.decode(p.rows, ecols, _fill.decode_luts(src, mu.mu_block(esl), 'nan'), G, nt)
            t_dec += time.time() - tb
            tb = time.time()
            blkobj = Block(sl, cols, p.rows, G.T, mub, ext=esl, ext_cols=ecols,
                           ext_mu=mu.mu_block(esl), run=slice(c0, c1),
                           chrom=None if chrom_lab is None else str(chrom_lab[sites[c0]]),
                           invalid=mu.invalid[sl], read=read, per_parent=Mo is not None,
                           betas=None if gvacc is None else gvacc.B[sl])
            out_b = mth.impute_block(p, blkobj)
            if isinstance(out_b, tuple):
                res_b = np.asarray(out_b[0], dtype=np.float32)
                if Mo is not None and o < t_total:
                    Mo[o:o + p.n_targets, sl] = np.asarray(out_b[1], dtype=np.float32).T
                    Fa[o:o + p.n_targets, sl] = np.asarray(out_b[2], dtype=np.float32).T
            else:
                res_b = np.asarray(out_b, dtype=np.float32)
            if res_b.shape != (b, p.n_targets):
                raise ValueError('%s.impute_block returned shape %s, expected %s'
                                 % (mth.key, res_b.shape, (b, p.n_targets)))
            Y[:, o:o + p.n_targets] = res_b
            t_app += time.time() - tb
        inv = mu.invalid[sl]
        if R_s.size:
            # a block method's NaN SNPs take the fallback's value (a later method of the
            # cascade); the per-parent values stay NaN there (the fallback gives the sum only)
            Ys, Yf = Y[:, R_s], Y[:, t_total + R_f]
            nanm = np.isnan(Ys)
            Y[:, R_d] = np.where(nanm, Yf, Ys)
            hitf = nanm & ~np.isnan(Yf) & ~inv[:, None]
            fill_cnt += hitf.sum(axis=0)
            if nacc is not None:
                nacc.add_fill(a, hitf, fill_wtp, fill_wn)
            if fill_gv is not None and hitf.any():
                w4 = 4.0 * mub * (1.0 - mub / 2.0)                    # 4 sigma^2 = 4 * 2p(1-p)
                fill_gv += hitf.T.astype(np.float64) @ (gvacc.B[sl] ** 2 * w4[:, None])
            if Mo is not None and ext_s.size:
                Mo[ext_d, sl], Fa[ext_d, sl] = Mo[ext_s, sl], Fa[ext_s, sl]
        if inv.any():
            Y[np.flatnonzero(inv), :] = np.nan
            if Mo is not None:
                Mo[:, a + np.flatnonzero(inv)] = np.nan
                Fa[:, a + np.flatnonzero(inv)] = np.nan
        if nacc is not None:
            tb = time.time()
            sel = None
            Gp = fq = None
            if nacc.calib_k and n:
                jj = a + np.arange(b)
                sel = np.flatnonzero((jj % nacc.calib_k == 0) & ~inv)
                if sel.size:
                    Gp = np.empty((sel.size, n), dtype=np.float32)
                    src.decode(probands, cols[sel], _fill.decode_luts(src, mub[sel], 'nan'), Gp,
                               nt)
                    fq = (mu.freq_block(neff_design, a + sel).T if neff_design is not None
                          else mub[sel] / 2.0)
            nacc.update(a, Y[:, :t_total], inv, Gp, fq, sel)
            t_neff += time.time() - tb
        if gvacc is not None:
            gvacc.update(a, Y[:, :t_total])
        tb = time.time()
        sink.write(a, Y[:, :t_total])
        t_wr += time.time() - tb
    for fg in fused:
        if fg is not None and fg.filled is not None:
            for k, p in enumerate(fg.plans):
                if p.count_filled and n_blocks:
                    o0, o1 = fg.offset[k], fg.offset[k + 1]
                    filled[p.key] = filled.get(p.key, 0) + int(fg.filled[o0:o1].sum())
    view = sink.close()
    timing.update(decode=t_dec, apply=t_app, write=t_wr, total=time.time() - t_start)

    # mixed probands: those whose block-method target had NaN SNPs filled by a fallback.  Their
    # estimate belongs to neither method: `source` reads 'snipar+glaive', pcov averages the two
    # methods' variances over the SNPs (`_assemble_pcov`) and theta, theta_perp and tau2 follow
    # from that average (`_block_accuracy`)
    cascade_fill = {}
    if R_s.size:
        mixed_rule = fill_cnt > 0
        r_of = rule_of_pair[pair_of]                     # per block-assigned proband
        hit = (r_of >= 0) & mixed_rule[np.maximum(r_of, 0)]
        for i, r in zip(ib[hit], r_of[hit]):
            source[i] = '%s+%s' % (source[i], rule_label[r])
        # a block target none of whose fallback pairs filled anything: its probands share the
        # original column again (the extra columns of the unmixed pairs stay unreferenced)
        s_filled = {int(sv): False for sv in R_s}
        for r in np.flatnonzero(mixed_rule):
            s_filled[int(R_s[r])] = True
        back = (r_of >= 0)
        back[back] = [R_d[r] != R_s[r] and not s_filled[int(R_s[r])] for r in r_of[back]]
        target[ib[back]] = R_s[r_of[back]]
        for r in np.flatnonzero(mixed_rule):
            key = '%s+%s' % (rule_src[r], rule_label[r])
            d = cascade_fill.setdefault(key, {'cells': 0, 'targets': 0, 'probands': 0})
            d['cells'] += int(fill_cnt[r])
            d['targets'] += 1
            d['probands'] += int((r_of == r).sum())
        for key, d in cascade_fill.items():
            say('cascade fill %s: %d SNP cells filled over %d target(s), %d probands marked'
                % (key, d['cells'], d['targets'], d['probands']))
    pcov = None
    tp_note = None
    if want_pcov:
        pcov = _assemble_pcov(items, offsets, aux, aux_rel, n_extra, n_unc, R_s, R_f, R_d,
                              fill_cnt)
        n_rnd, n_neg, tp_min = _block_accuracy(fam, pp, target, isblk, null_t, pcov, theta,
                                               theta_perp, tau2)
        tp_note = {'n_rounding_clipped': n_rnd, 'n_negative': n_neg,
                   'min_negative': None if not n_neg else tp_min}
        if n_neg:
            line = ('theta_perp: %d block-method target(s) below 0 (min %.3g): their realized '
                    'posterior variance exceeds the proband-alone value, typically from a few '
                    'ultra-rare SNPs under a relatives\' prior; impute with min_maf (the RDR '
                    'GRM\'s MAF floor) to avoid it (methods/rdr.md, "SNP set")' % (n_neg, tp_min))
            say(line)
            warnings.warn(line, RuntimeWarning, stacklevel=2)

    gv = gv_var = None
    if gvacc is not None:
        tscale = np.full(t_total, np.nan)
        for _, p, o in lin:
            if o < t_total:
                tscale[o:o + p.n_targets] = p.scale
        gv_t, var_t, n_nan = gvacc.finish(tau2, tscale, null_t)
        gv_blk = _block_gv_var(var_t, items, offsets, aux, aux_rel, R_s, R_f, R_d,
                               fill_gv if fill_gv is not None else np.zeros((R_s.size, gvacc.k)))
        gv, gv_var = gv_t[target], var_t[target]
        if n_unc:
            gv_var[target == null_t] = np.nan
        say('genetic values: %d trait(s); %d imputed SNP cell(s) of covered targets were NaN '
            'and add nothing' % (gvacc.k, int(n_nan[np.arange(t_total) != null_t].sum())))

    # the information profile; block targets without posterior variances get their expected
    # accuracies here (after the genetic values, whose error variances stay NaN for them)
    n_valid = int((~np.asarray(mu.invalid, dtype=bool)).sum())
    profile = _assemble_profile(fam, pp, target, items, offsets, aux, aux_rel, R_s, R_f, R_d,
                                fill_cnt, n_valid, t_total, null_t, theta, theta_perp, tau2, mu,
                                not isinstance(casc, Cascade))
    neff_snp = theta_perp_emp = None
    neff_notes = {}
    if nacc is not None:
        tb = time.time()
        for mth, sel, p in items:
            s = getattr(p, 'pcov_sums', None) if p.kind == 'block' else None
            if s is not None and 'snp_theta' in s:
                nacc.add_hook(s.pop('snp_theta'), s.pop('snp_n'))
                s.pop('snp_w', None)
                s.pop('snp_t2s', None)
        from ._neff_stage import rep_status
        neff_snp, theta_perp_emp, neff_notes = nacc.finish(
            theta_perp, tau2, rep_status(target, status, t_total), neff_lin)
        t_neff += time.time() - tb
        timing['neff'] = t_neff
    wm = weights.pop() if len(weights) == 1 else None
    options = {'mean_model': mu.to_dict(), 'weights': wm, 'kinship': kinship, 'dtype': dtype,
               'block_snps': w, 'n_threads': nt, 'store': bool(store)}
    if ctx.options.get('cascade_mean'):
        options['cascade_mean'] = ctx.options['cascade_mean']     # 'pc' or 'pop' (D-0115)
    n_by = {}
    for lab in source[source != '']:
        n_by[lab] = n_by.get(lab, 0) + 1
    diag = {'n_probands': n_by, 'n_uncovered': n_unc, 'n_blocks': n_blocks,
            'filled_cells': filled, 'cascade_fill': cascade_fill}
    if isinstance(casc, Cascade):
        # the members the run skipped and why (a missing run token, `Method.unavailable`):
        # `best` without segments in cM reads 'transmission' here (D-0167)
        diag['cascade_skipped'] = dict(ctx.options.get('cascade_skipped', {}))
    if tp_note is not None:
        diag['theta_perp'] = tp_note
    if gvacc is not None:
        diag['gv'] = {'k': gvacc.k, 'n_sites_used': int(gvacc.valid.sum()), 'vg': gvacc.vg.tolist(),
                      'mu_gv': gvacc.mu_gv.tolist(), 'streamed': True, 'store': bool(store),
                      'gv_var_methods': [mth.label for mth, _, o in lin if o < t_total] + gv_blk}
    for mth, _, p in items:
        if p.diagnostics:
            diag[mth.label] = p.diagnostics
    label = casc.label if isinstance(casc, Cascade) else casc.label
    res = FamImputeResult(
        method=label, individuals=probands, sites=sites, target=target, target_par_sum=view,
        parent_status=status, mother_row=pp.mother_row, father_row=pp.father_row,
        source=source.astype(str), theta=theta, theta_perp=theta_perp, tau2=tau2,
        target_ids=tid.astype(str), pcov=pcov, n_rows=src.n, options=options,
        target_mother=Mo, target_father=Fa, gv=gv, gv_var=gv_var, profile=profile,
        neff_snp=neff_snp, theta_perp_emp=theta_perp_emp)
    res.messages, res.timing, res.diagnostics = msgs, timing, diag
    # block methods with outputs beyond the target arrays (transmission's per-allele arrays,
    # origin table, couple orientation, other latent people) set them on the result
    for (mth, _, p), o in zip(items, offsets):
        fin = getattr(mth, 'finish', None) if p.kind == 'block' else None
        if fin is not None:
            fin(p, res, o)
    if nacc is not None:
        diag['neff'] = {'calibration_snps': int(nacc.n_calib_snps), 'notes': neff_notes}
        tab = res.neff(log=say)
        cal = res.calibration(log=say)
        diag['neff']['table'] = tab.to_dict('records')
        diag['neff']['calibration'] = None if cal is None else cal.to_dict('records')
    if out is not None and store:
        write_v1(res, str(out), bim=bim, ids=ids, skip_array=True)
        say('wrote fam_impute.v1 fileset %s.*' % out)
    return res
