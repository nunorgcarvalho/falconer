r"""N_eff at the plan and at stage 5 (imputed parents): the bookkeeping around
`falconer.fam_impute.neff`, whose pure functions hold every formula.

Design: notes/fam_impute/neff_design.md (sections 3 and 6) in thesisMgr; reporting choices,
decision D-0084: trio-equivalent unit with Tan et al.'s also logged, the pooled Model 1 direct
N_eff and $\Theta=\sum_i\theta^\perp_i$ lead, $r=0$ in the headline, median and harmonic mean
over SNPs, and the calibration check (empirical vs reported $\theta^\perp$, flag above 5%).

Three pieces:

* `Stage5Neff`, the accumulator the engine feeds during its pass: per SNP $\Theta_j$, the
  summed $\tilde\Omega_j$ (pp, pm, mm; paternal first) and the number of probands covered, and
  per proband the empirical $\theta^\perp$ (`neff.theta_perp_empirical`) over a deterministic
  subset of the SNPs;
* `cohort_table` / `plan_table` / `result_table`: the cohort table of section 6 (one row per
  estimator and target) from per-proband $\theta^\perp$ (and $\tilde\Omega$), through
  `neff.neff_table`, plus the per-SNP summaries (`neff.pooled_m1`, `neff.pooled_m2`,
  `neff.summarize`) after imputation;
* `calibration_table` (`neff.calibration` per method) and the log lines.

Conventions.
  * Families are the targets: probands sharing a target (full sibs of a couple-level method)
    share one imputation, as `neff.neff_direct` defines a family.
  * A proband whose $\theta^\perp<0$ (``af_*``: the imputation does not condition on the
    proband, condition C2 of the note) is left out, and the count is logged; one with no
    $\theta^\perp$ (nothing imputed, or a block method before genotypes without the inputs of
    its expected value) is left out too, counted as unknown.
  * Per-parent posterior covariance (Model 2): fam_impute reports the posterior variance of
    the mean parent per target, not the $2\times2$ per parent, so $\tilde P$ is set where the
    result defines the per-parent imputations: a parent passed through exactly
    (`parent_status` 0) has variance 0 and carries none of the error, so the other parent has
    $4\tau^2$; with no parent passed through, a method that gives only the sum splits it
    equally ($\hat h_p=\hat h_m=\hat S/2$, so $\tilde\Omega=\tfrac14\theta^\perp J$: Model 2
    identifies $\alpha_p+\alpha_m$ and $\delta$, not each NTC); a block method with no
    genotyped parent leaves it unknown (NaN), and the Model 2 rows are then omitted.
  * Per SNP, a linear target's $\theta^\perp$ is its plan value at every SNP where it is
    imputed (missing calls of its relatives are not modeled per SNP); a block method with
    posterior variances (`BlockPlan.pcov_sums`) reports its per-cell value (snipar: IBD state
    and frequency), one without them its target average.

Determinism.  Per-SNP sums are formed within the SNP's block as the total minus the
not-imputed cells in a fixed order, and the per-proband sums of the calibration are
accumulated in 2^-20 fixed point, so every output is identical across `block_snps` and
`n_threads`, as the engine's values are."""
import math
import warnings

import numpy as np

from . import neff as N

__all__ = ['NEFF_SNP_FIELDS', 'CALIBRATION_SNPS', 'Stage5Neff', 'target_pcov', 'target_omega',
           'cohort_table', 'plan_table', 'result_table', 'calibration_table', 'nu_direct']

NEFF_SNP_FIELDS = ('Theta', 'Omega_pp', 'Omega_pm', 'Omega_mm', 'n_covered')
CALIBRATION_SNPS = 20000        # default cap on the SNPs of the calibration statistic
_FIX = float(2 ** 20)           # fixed-point scale of the per-proband calibration sums
_ROW_COLUMNS = ('estimator', 'target', 'N', 'Theta', 'neff', 'neff_per_proband', 'neff_tan',
                'r', 'estimable', 'exact')


# ---- per target -----------------------------------------------------------------------------

def rep_status(target, status, t):
    """(t, 2) [mother, father] status of each target's first proband (-1 rows for targets no
    proband points at)."""
    out = np.full((int(t), 2), -1, dtype=np.int8)
    target = np.asarray(target, dtype=np.int64)
    ok = (target >= 0) & (target < t)
    idx = np.flatnonzero(ok)
    out[target[idx[::-1]]] = np.asarray(status, dtype=np.int8)[idx[::-1]]
    return out


def target_pcov(status, tau2, theta_perp, sum_only):
    r"""(t, 2, 2) per-parent posterior covariance $\tilde P$ in V units, (father, mother) order
    as `neff` uses, from what fam_impute reports per target (module docstring): `status` (t, 2)
    [mother, father] of a representative proband, `tau2` and `theta_perp` (t,) of the mean
    parent, `sum_only` (t,) bool, True where the method gives only the parental sum.  NaN where
    the result does not define the per-parent imputations."""
    st = np.asarray(status)
    tau2 = np.asarray(tau2, dtype=np.float64)
    tp = np.asarray(theta_perp, dtype=np.float64)
    so = np.broadcast_to(np.asarray(sum_only, dtype=bool), tau2.shape)
    t = tau2.size
    P = np.full((t, 2, 2), np.nan)
    obs_m, obs_f = st[:, 0] == 0, st[:, 1] == 0
    P[obs_m & obs_f] = 0.0
    k = obs_m & ~obs_f                              # the father carries the whole error
    P[k] = 0.0
    P[k, 0, 0] = 4.0 * tau2[k]
    k = obs_f & ~obs_m
    P[k] = 0.0
    P[k, 1, 1] = 4.0 * tau2[k]
    k = ~obs_m & ~obs_f & so                        # h_p = h_m = S / 2: Omega = (theta_perp / 4) J
    I2, J2 = np.eye(2), np.ones((2, 2))
    P[k] = (I2 - J2 / 4)[None] - (tp[k] / 4.0)[:, None, None] * J2[None]
    return P


def target_omega(status, tau2, theta_perp, sum_only):
    r"""(t, 3) $\tilde\Omega$ = (pp, pm, mm) per target, `neff.omega_from_pcov` of `target_pcov`
    (NaN where unknown)."""
    om = N.omega_from_pcov(target_pcov(status, tau2, theta_perp, sum_only))
    return np.stack([om[:, 0, 0], om[:, 0, 1], om[:, 1, 1]], axis=1)


def nu_direct(theta_perp):
    """Per-proband stand-alone direct-effect N_eff `neff.nu`, NaN where theta_perp < 0 or
    unknown."""
    tp = np.asarray(theta_perp, dtype=np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.asarray(N.nu(np.where(tp >= 0, tp, np.nan)), dtype=np.float64)
    return v


# ---- the cohort table -----------------------------------------------------------------------

def _families(target, theta_perp_t, omega_t, keep=None):
    """Per family (= target with probands): (theta_perp, omega (F, 3), family_size) and the
    counts of probands left out for theta_perp < 0 and for an unknown theta_perp."""
    target = np.asarray(target, dtype=np.int64)
    tp_t = np.asarray(theta_perp_t, dtype=np.float64)
    ok = (target >= 0) & (target < tp_t.size)
    if keep is not None:
        ok &= np.asarray(keep, dtype=bool)
    size = np.bincount(target[ok], minlength=tp_t.size)
    have = size > 0
    neg = have & np.isfinite(tp_t) & (tp_t < 0)
    unk = have & ~np.isfinite(tp_t)
    use = have & ~neg & ~unk
    om = None if omega_t is None else np.asarray(omega_t, dtype=np.float64)[use]
    return (tp_t[use], om, size[use].astype(np.float64), int(size[neg].sum()),
            int(size[unk].sum()))


def cohort_table(theta_perp, omega=None, family_size=None, r=0.0):
    """Rows of the section-6 table (`neff.neff_table`) with Tan et al.'s unit added
    (`neff.to_tan`, D-0084 choice 1, unit residual variances).  `omega` is used only when every
    family has it (else the Model 2 rows are left out).  An empty cohort gives no rows."""
    tp = np.asarray(theta_perp, dtype=np.float64)
    if tp.size == 0:
        return []
    om = omega
    if om is not None and not np.all(np.isfinite(om)):
        om = None
    rows = N.neff_table(tp, omega=om, family_size=family_size, r=r)
    for row in rows:
        tg = row['target']
        row['neff_tan'] = (float(N.to_tan(row['neff'], tg)) if tg in N.TARGETS
                           else math.nan)
    return rows


def _frame(rows, extra=()):
    import pandas as pd
    cols = list(_ROW_COLUMNS) + list(extra)
    return pd.DataFrame([{c: row.get(c, math.nan) for c in cols} for row in rows], columns=cols)


def _row(rows, est, tg):
    for row in rows:
        if row['estimator'] == est and row['target'] == tg:
            return row
    return None


def _fmt(x):
    if x is None or not np.isfinite(x):
        return 'NA'
    return '{:,.0f}'.format(x) if abs(x) >= 10 else '{:.3g}'.format(x)


def _headline(rows, label, say):
    """The D-0084 headline lines from the cohort rows."""
    d = {tg: _row(rows, 'pooled_m1', tg) for tg in N.TARGETS}
    if d['delta'] is None:
        return
    res = {'delta': d['delta']['neff'], 'alpha': d['alpha']['neff'], 'beta': d['beta']['neff'],
           'N': d['delta']['N']}
    say('%s: %s (pooled Model 1, r = %g; Tan et al. units: direct %s)'
        % (label, N.log_line(res), d['delta']['r'], _fmt(d['delta']['neff_tan'])))
    parts = ['Theta (sum of theta_perp) %s over %s probands' % (_fmt(d['delta']['Theta']),
                                                               _fmt(d['delta']['N']))]
    st = _row(rows, 'stratified', 'delta')
    if st is not None:
        parts.append('stratified direct (sum of nu) %s' % _fmt(st['neff']))
    m2 = _row(rows, 'pooled_m2', 'delta')
    if m2 is not None:
        parts.append('Model 2 direct %s%s' % (_fmt(m2['neff']),
                                              '' if m2['estimable'] else ' (not estimable)'))
    vp = _row(rows, 'rdr_3comp', 'rdr_vp')
    if vp is not None:
        parts.append('RDR v_p (3 components, null) %s%s'
                     % (_fmt(vp['neff']), '' if vp['exact'] else ' (sibs in the sample: approximate)'))
    say('N_eff %s: %s' % (label, '; '.join(parts)))


def _m2_note(rows, om, size, label, say):
    """Say why the Model 2 rows are missing when some family's Omega~ is unknown."""
    if om is None or not len(size) or _row(rows, 'pooled_m2', 'delta') is not None:
        return
    k = int(size[~np.isfinite(om).all(axis=1)].sum())
    if k:
        say('N_eff %s: Model 2 not tabulated: the per-parent posterior covariance of %d probands '
            '(a block method with no genotyped parent) is not reported' % (label, k))


def _left_out(n_neg, n_unk, label, say, unknown_why):
    if n_neg:
        say('N_eff %s: %d probands with theta_perp < 0 left out (their imputation does not '
            'condition on the proband, e.g. af_*)' % (label, n_neg))
    if n_unk:
        say('N_eff %s: %d probands with no theta_perp left out (%s)' % (label, n_unk, unknown_why))


# ---- tier A: the plan -----------------------------------------------------------------------

def _plan_theta_perp(p):
    """(theta_perp, tau2) of a plan's targets: the plan's, and for a block plan without them
    its expected values when the plan carries the inputs (`_neff_ctx`, set by `fam_impute.plan`:
    the method, the graph and the mean's frequencies)."""
    tp = np.asarray(p.theta_perp, dtype=np.float64).copy()
    t2 = np.asarray(p.tau2, dtype=np.float64).copy()
    if p.kind != 'block' or np.all(np.isfinite(tp)):
        return tp, t2
    ctx = getattr(p, '_neff_ctx', None)
    if ctx is None:
        return tp, t2
    from ._engine import expected_block_accuracy
    return expected_block_accuracy(p, *ctx)


def plan_table(plans, r=0.0, log=None):
    """Tier A (before genotypes): the cohort table of one plan or of a cascade's plans (a list,
    as `fam_impute.plan` returns), as a pandas DataFrame with the columns estimator, target, N,
    Theta, neff, neff_per_proband, neff_tan, r, estimable, exact.  Families are the targets of
    each plan.  The headline goes to `log` (a callable taking one line)."""
    plans = list(plans) if isinstance(plans, (list, tuple)) else [plans]
    say = log if log is not None else (lambda *a: None)
    tps, oms, sizes, n_neg, n_unk = [], [], [], 0, 0
    for p in plans:
        tp, t2 = _plan_theta_perp(p)
        st = rep_status(p.target, p.status, p.n_targets)
        om = target_omega(st, t2, tp, p.kind == 'linear')
        a, o, s, ng, nu_ = _families(p.target, tp, om)
        tps.append(a)
        oms.append(o)
        sizes.append(s)
        n_neg += ng
        n_unk += nu_
    tp = np.concatenate(tps) if tps else np.zeros(0)
    om = np.concatenate(oms) if oms else np.zeros((0, 3))
    size = np.concatenate(sizes) if sizes else np.zeros(0)
    rows = cohort_table(tp, om, size, r=r)
    _left_out(n_neg, n_unk, 'a priori', say,
              'a block method before genotypes: give fam_impute.plan the mean (its frequencies) '
              'for the expected value, or see result.neff()')
    _headline(rows, 'a priori', say)
    _m2_note(rows, om, size, 'a priori', say)
    return _frame(rows)


# ---- stage 5: the accumulator ---------------------------------------------------------------

class Stage5Neff:
    """Per-SNP and per-proband sums of the stage-5 N_eff, fed block by block by the engine.

    n_cols      columns of the engine's block (stored targets plus fallback columns)
    t_total     stored targets (the first t_total columns)
    m           the run's SNPs
    target      (n_o,) stored target of each proband during the pass
    cnt         (t_total,) probands per stored target counted for N_eff (uncovered and
                theta_perp < 0 excluded: 0)
    known       (t_total,) bool: the target's theta_perp is fixed before the pass (linear plans)
    tp_known, om_known
                (t_total,) and (t_total, 3) their theta_perp and Omega~ (NaN Omega allowed)
    hooked      (t_total,) bool: block columns whose per-cell theta_perp a hook reports (their
                cells add nothing here; the hook's sums are added with `add_hook`)
    calib_k     the calibration uses the run's SNPs j with j % calib_k == 0 (0: no calibration)

    Columns neither known nor hooked are deferred: their covered cells are counted per SNP and
    weighted by their final theta_perp (target average) in `finish`."""

    def __init__(self, t_total, m, target, cnt, known, tp_known, om_known, hooked, calib_k):
        self.t, self.m = int(t_total), int(m)
        self.target = np.asarray(target, dtype=np.int64)
        self.cnt = np.asarray(cnt, dtype=np.float64)
        self.known = np.asarray(known, dtype=bool)
        self.hooked = np.asarray(hooked, dtype=bool)
        self.deferred = (self.cnt > 0) & ~self.known & ~self.hooked
        kn = self.known & (self.cnt > 0)
        self.w_tp = np.where(kn, self.cnt * np.nan_to_num(tp_known), 0.0)
        om = np.asarray(om_known, dtype=np.float64)
        self.om_unknown = kn & ~np.isfinite(om).all(axis=1)
        self.w_om = np.where((kn & ~self.om_unknown)[:, None], self.cnt[:, None] * np.nan_to_num(om), 0.0)
        self.w_n = np.where(kn, self.cnt, 0.0)
        self.w_d = np.where(self.deferred, self.cnt, 0.0)
        self.w_u = np.where(self.om_unknown, self.cnt, 0.0)
        # columns any of the weights touch, and their totals
        self.cols = np.flatnonzero(kn | self.deferred)
        self.tot = np.array([self.w_tp.sum(), self.w_n.sum(), self.w_d.sum(), self.w_u.sum()])
        self.tot_om = self.w_om.sum(axis=0)
        self.theta = np.zeros(m)
        self.omega = np.zeros((m, 3))
        self.n_cov = np.zeros(m)
        self.n_def = np.zeros(m)        # deferred proband cells per SNP
        self.n_omu = np.zeros(m)        # proband cells with an unknown Omega~ per SNP
        self.hook_theta = np.zeros(m)   # per-cell sums of the hooked block columns
        self.hook_n = np.zeros(m)
        self.calib_k = int(calib_k)
        n = self.target.size
        self.e2 = np.zeros(n, dtype=np.int64)
        self.ne = np.zeros(n, dtype=np.int64)
        self.n_calib_snps = 0

    def update(self, a, Y, inv, G=None, f=None, sel=None):
        """One block of b SNPs starting at run site a: Y (b, >= t_total) the stored values
        (NaN = not imputed), inv (b,) invalid SNPs; for the calibration, G (b_s, n_o) the
        probands' dosages (NaN missing) at the block positions `sel` (indices into the block)
        and f their allele frequencies ((b_s,) or (b_s, n_o))."""
        b = Y.shape[0]
        sl = slice(a, a + b)
        th = np.full(b, self.tot[0])
        nc = np.full(b, self.tot[1])
        nd = np.full(b, self.tot[2])
        nu_ = np.full(b, self.tot[3])
        om = np.tile(self.tot_om, (b, 1))
        if self.cols.size:
            nanm = np.isnan(Y[:, self.cols])
            nanm[inv] = False
            r, c = np.nonzero(nanm)                  # row-major: a fixed order per SNP
            if r.size:
                cc = self.cols[c]
                np.subtract.at(th, r, self.w_tp[cc])
                np.subtract.at(nc, r, self.w_n[cc])
                np.subtract.at(nd, r, self.w_d[cc])
                np.subtract.at(nu_, r, self.w_u[cc])
                for k in range(3):
                    np.subtract.at(om[:, k], r, self.w_om[cc, k])
        th[inv] = nc[inv] = nd[inv] = nu_[inv] = 0.0
        om[inv] = 0.0
        self.theta[sl], self.n_cov[sl], self.n_def[sl], self.n_omu[sl] = th, nc, nd, nu_
        self.omega[sl] = om
        if G is not None and sel is not None and len(sel):
            S = Y[sel][:, self.target]                     # (b_s, n_o) the probands' sums
            fs = np.asarray(f, dtype=np.float64)
            fs = fs[:, None, None] if fs.ndim == 1 else fs[:, :, None]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                # the per-cell value: `theta_perp_empirical` over a SNP axis of length 1
                e2 = np.asarray(N.theta_perp_empirical(G[:, :, None], S[:, :, None], fs, snp_axis=-1),
                                dtype=np.float64)
            ok = np.isfinite(e2)
            self.e2 += np.rint(np.where(ok, e2, 0.0) * _FIX).astype(np.int64).sum(axis=0)
            self.ne += ok.sum(axis=0)
            self.n_calib_snps += int(len(sel))

    def add_fill(self, a, hit, w_tp, w_n):
        """Cascade fills of one block: hit (b, R) cells where rule R's fallback filled a block
        method's NaN; w_tp, w_n (R,) the probands of each rule times the fallback's theta_perp,
        and the probands."""
        r, c = np.nonzero(hit)
        if r.size:
            np.add.at(self.hook_theta, a + r, w_tp[c])
            np.add.at(self.hook_n, a + r, w_n[c])

    def add_hook(self, theta, n):
        """A block plan's per-SNP sums over the run (its `pcov_sums['snp_theta' / 'snp_n']`)."""
        self.hook_theta += np.asarray(theta, dtype=np.float64)
        self.hook_n += np.asarray(n, dtype=np.float64)

    def finish(self, theta_perp, tau2, status_t, sum_only):
        """After the pass and the final accuracies: the per-SNP arrays (dict of NEFF_SNP_FIELDS,
        float64 (m,)) and the per-proband empirical theta_perp ((n_o,), NaN without a usable
        SNP).  `theta_perp`, `tau2` (t_total,) final; `status_t` (t_total, 2) representative
        status; `sum_only` (t_total,) bool."""
        tp = np.asarray(theta_perp, dtype=np.float64)[:self.t]
        theta = self.theta + self.hook_theta
        n_cov = self.n_cov + self.hook_n
        omega = self.omega.copy()
        notes = {}
        # deferred and hooked columns: their final target averages
        om_t = target_omega(status_t, tau2, tp, sum_only)
        for name, mask, per_snp in (('deferred', self.deferred, self.n_def),
                                    ('hooked', self.hooked & (self.cnt > 0), self.hook_n)):
            w = np.where(mask, self.cnt, 0.0)
            if not w.sum():
                continue
            if name == 'deferred':
                tbar = float((w * np.nan_to_num(tp)).sum() / w.sum())
                theta = theta + per_snp * tbar
                n_cov = n_cov + per_snp
            om_m = om_t[mask]
            if np.isfinite(om_m).all():
                obar = (w[mask][:, None] * om_m).sum(axis=0) / w.sum()
                omega = omega + per_snp[:, None] * obar[None, :]
            else:
                notes['omega_unknown_' + name] = int(w[mask & ~np.isfinite(om_t).all(axis=1)].sum())
                omega[:] = np.nan
        if self.om_unknown.any():
            omega[self.n_omu > 0] = np.nan
        with np.errstate(invalid='ignore', divide='ignore'):
            emp = np.where(self.ne > 0, self.e2 / _FIX / np.maximum(self.ne, 1), np.nan)
        snp = {'Theta': theta, 'Omega_pp': omega[:, 0], 'Omega_pm': omega[:, 1],
               'Omega_mm': omega[:, 2], 'n_covered': n_cov}
        return snp, emp, notes


# ---- stage 5: the tables --------------------------------------------------------------------

def _proband_arrays(res):
    """Per proband: theta_perp, and whether it counts (some method imputed it)."""
    tp = np.asarray(res.theta_perp, dtype=np.float64)[res.target]
    covered = np.asarray(res.source).astype(str) != ''
    return tp, covered


def _sum_only(res):
    """(t,) True where the target's method gives only the sum: no per-parent values stored and
    the result's profile does not mark the target as a block method's posterior."""
    t = res.n_targets
    so = np.ones(t, dtype=bool)
    prof = getattr(res, 'profile', None)
    if prof is not None:
        frm = np.asarray(prof.theta_perp_from).astype(str)
        so &= ~np.isin(frm, ('posterior', 'expected'))
    return so


def result_omega(res):
    """(t, 3) Omega~ per stored target of a FamImputeResult (NaN where unknown)."""
    st = rep_status(res.target, res.parent_status, res.n_targets)
    return target_omega(st, res.tau2, res.theta_perp, _sum_only(res))


def result_table(res, r=0.0, log=None):
    """Tier B (after imputation): the cohort table of a FamImputeResult as a pandas DataFrame,
    the plan table's columns plus, for the estimators computed per SNP (pooled Model 1, and
    Model 2 where every covered proband has Omega~), the median and harmonic mean over SNPs of
    the per-SNP N_eff (`neff_median`, `neff_harmonic`, `n_snps`; D-0084 choice 4), from
    `result.neff_snp`.  Headline lines go to `log`."""
    say = log if log is not None else (lambda *a: None)
    tp, covered = _proband_arrays(res)
    a, o, s, n_neg, n_unk = _families(res.target, res.theta_perp, result_omega(res), keep=covered)
    rows = cohort_table(a, o, s, r=r)
    snp = getattr(res, 'neff_snp', None)
    for row in rows:
        row['neff_median'] = row['neff_harmonic'] = math.nan
        row['n_snps'] = 0
    if snp is not None and rows:
        n_cov = np.asarray(snp['n_covered'], dtype=np.float64)
        use = n_cov > 0
        per = {}
        d1 = N.pooled_m1(np.where(use, n_cov, np.nan), np.asarray(snp['Theta'], dtype=np.float64))
        for tg in N.TARGETS:
            per[('pooled_m1', tg)] = np.where(use, d1[tg], np.nan)
        om = np.stack([np.asarray(snp[k], dtype=np.float64)
                       for k in ('Omega_pp', 'Omega_pm', 'Omega_mm')], axis=1)
        if _row(rows, 'pooled_m2', 'delta') is not None and np.isfinite(om[use]).all():
            d2 = N.pooled_m2(np.where(use, n_cov, np.nan), np.where(use[:, None], om, 0.0))
            for tg in N.TARGETS:
                per[('pooled_m2', tg)] = np.where(use, d2[tg], np.nan)
        for row in rows:
            v = per.get((row['estimator'], row['target']))
            if v is None:
                continue
            sm = N.summarize(v)
            row['neff_median'], row['neff_harmonic'], row['n_snps'] = (
                sm['median'], sm['harmonic_mean'], sm['n_snps'])
    _left_out(n_neg, n_unk, 'after imputation', say, 'no posterior variance reported')
    _headline(rows, 'after imputation', say)
    _m2_note(rows, o, s, 'after imputation', say)
    d = _row(rows, 'pooled_m1', 'delta')
    if d is not None and d['n_snps']:
        al = _row(rows, 'pooled_m1', 'alpha')
        say('N_eff after imputation, per SNP (%d SNPs): direct median %s, harmonic mean %s; NTC (Theta) median %s, '
            'harmonic mean %s' % (d['n_snps'], _fmt(d['neff_median']), _fmt(d['neff_harmonic']),
                                  _fmt(al['neff_median']), _fmt(al['neff_harmonic'])))
    return _frame(rows, ('neff_median', 'neff_harmonic', 'n_snps'))


def calibration_table(res, tol=N.CALIBRATION_TOL, log=None):
    """The calibration check (D-0084 choice 6): `neff.calibration` of the probands' empirical
    vs reported theta_perp, per method (`source`) and over all, as a pandas DataFrame with
    columns group, n, sum_emp, sum_reported, ratio, flag, and the realized N_eff that the
    empirical Theta implies for the pooled direct effect (`neff_emp`, `neff.pooled_m1`).  Probands
    with theta_perp < 0 or none are left out.  None when the result has no empirical values.
    One log line, flagged methods named."""
    import pandas as pd
    emp = getattr(res, 'theta_perp_emp', None)
    if emp is None:
        return None
    tp, covered = _proband_arrays(res)
    use = covered & np.isfinite(tp) & (tp >= 0) & np.isfinite(emp)
    src = np.asarray(res.source).astype(str)
    out = []
    if use.any():
        groups = dict(N.calibration(emp[use], tp[use], groups=src[use], tol=tol))
        groups['all'] = N.calibration(emp[use], tp[use], tol=tol)['all']
        for g, v in groups.items():
            ne = N.pooled_m1(v['n'], v['sum_emp'])['delta'] if v['n'] else math.nan
            out.append(dict(group=g, n=v['n'], sum_emp=v['sum_emp'],
                            sum_reported=v['sum_reported'], ratio=v['ratio'], flag=v['flag'],
                            neff_emp=ne))
    df = pd.DataFrame(out, columns=['group', 'n', 'sum_emp', 'sum_reported', 'ratio', 'flag',
                                    'neff_emp'])
    if log is not None and len(df):
        parts = []
        for row in out:
            if row['group'] == 'all':
                continue
            rt = ('%.3f' % row['ratio']) if np.isfinite(row['ratio']) else (
                'mean %.3g vs 0' % (row['sum_emp'] / max(row['n'], 1)))
            parts.append('%s %s%s' % (row['group'], rt, ' FLAG' if row['flag'] else ''))
        al = [x for x in out if x['group'] == 'all'][0]
        k = res.diagnostics.get('neff', {}).get('calibration_snps') if isinstance(
            getattr(res, 'diagnostics', None), dict) else None
        log('calibration (empirical / reported theta_perp, flag when off by more than %g%%%s): %s; '
            'all %s (realized direct N_eff %s)'
            % (100 * tol, ', %d SNPs' % k if k else '', ', '.join(parts),
               ('%.3f' % al['ratio']) if np.isfinite(al['ratio']) else 'NA', _fmt(al['neff_emp'])))
        flagged = [x['group'] for x in out if x['flag'] and x['group'] != 'all']
        if flagged:
            log('calibration: %s off by more than %g%%: their reported theta_perp overstates or '
                'understates what the imputation carries (bias, not information; a wrong prior, '
                'IBD or pedigree errors, or a pooled mean under structure)'
                % (', '.join(flagged), 100 * tol))
    return df
