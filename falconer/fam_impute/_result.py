"""Result records of fam_impute (design section 4): `FamImputeResult` (parents of probands)
and `NodeImputeResult` (arbitrary pedigree nodes), both derived from falconer.results.Result.

Scales: a parental sum on 0..4 and a parent or node on 0..2, counting allele A1; NaN = not
imputed.  Variances (tau2, pcov) are in sigma^2 = 2 p (1 - p) units.

Targets.  Values are stored once per target: a couple-level method (glaive, snipar,
observed) has one target per couple, shared by full sibs; lin_* (both weight modes, D-0154)
has one target per proband.  `target` maps each proband to its target row, and the proband-level
arrays (`par_sum`, `mother`, `father`) are views materialized on first access by indexing
the target-level arrays with it.

Parent status codes: STATUS_OBSERVED (0, a genotyped parent, passed through exactly),
STATUS_IMPUTED (1), STATUS_NONE (-1, no parent and nothing imputed).
"""
from dataclasses import dataclass, field

import numpy as np

from ..results import Result

__all__ = ['FamImputeResult', 'NodeImputeResult', 'STATUS_OBSERVED', 'STATUS_IMPUTED',
           'STATUS_NONE', 'RDR_MIN_THETA_PERP', 'rdr_information']

STATUS_OBSERVED, STATUS_IMPUTED, STATUS_NONE = 0, 1, -1

# RDR leaves out probands whose imputation knows almost nothing about their parents beyond their
# own genotype (decision D-0065): theta_perp below this.  Calibrated on BEN-2's structured
# designs; see fam_impute/methods/rdr.md.
RDR_MIN_THETA_PERP = 0.01


def rdr_information(theta_perp, source, min_theta_perp=RDR_MIN_THETA_PERP):
    r"""Which probands RDR should use: those some method imputed and whose imputation carries
    information about the parents beyond the proband's own genotype (decision D-0065).

    theta_perp      (n_o,) $\theta^\perp$ of each proband's target,
                    $1-\tau^2/\tau^2_{\rm self}$: 0 for a lone proband (`uaf_*`), 1 for a
                    trio; NaN where the method reported no posterior variance
    source          (n_o,) str method that imputed each proband, '' for none
    min_theta_perp  probands with $\theta^\perp$ below this are left out; None keeps every
                    imputed proband

    A frequency-only parental sum is $g_i+2p$ (or $g_i+2\hat p_i$ on the PC mean), so on those
    rows $R_{pp}$ is a copy of $R_{oo}$ (or lies in the span of the PCs) and nothing separates
    $v_o$ from $v_p$; $\theta^\perp$ is the share of the parental variance left after the
    proband's genotype that the imputation recovers, the quantity that identifies $v_p$.
    A NaN $\theta^\perp$ (only in filesets written before every method reported one; block
    methods run with `pcov=false` now report the expected value) is kept: the block methods
    cover only sibships and one-parent families, which are informative.

    A negative $\theta^\perp$ below rounding (-THETA_PERP_TOL) is counted ('n_negative'):
    with a threshold above 0 those probands are left out with the rest; without one they are
    kept with a RuntimeWarning (`neff.neff_rdr` counts them as 0).  A block method's realized
    $\theta^\perp$ can be negative when a few ultra-rare SNPs dominate its standardized
    average (methods/rdr.md, "SNP set"); `af_*` methods give -1.

    Returns a dict: keep ((n_o,) bool: imputed and informative), min_theta_perp, n_imputed,
    n_kept, n_excluded, excluded_by_source ({source: count}), n_unknown (NaN, kept),
    n_negative (covered, below -THETA_PERP_TOL), message."""
    from .neff import THETA_PERP_TOL
    tp = np.asarray(theta_perp, dtype=np.float64).reshape(-1)
    src = np.asarray(source).astype(str).reshape(-1)
    if tp.shape != src.shape:
        raise ValueError('theta_perp and source must have one entry per proband')
    covered = src != ''
    unknown = covered & np.isnan(tp)
    if min_theta_perp is None:
        low = np.zeros(tp.size, dtype=bool)
    else:
        thr = float(min_theta_perp)
        if not np.isfinite(thr):
            raise ValueError('min_theta_perp must be a number or None')
        with np.errstate(invalid='ignore'):
            low = covered & (tp < thr)
    keep = covered & ~low
    by = {}
    for s in src[low]:
        by[s] = by.get(s, 0) + 1
    by = dict(sorted(by.items(), key=lambda kv: (-kv[1], kv[0])))
    n_imp, n_low = int(covered.sum()), int(low.sum())
    if min_theta_perp is None:
        msg = 'RDR: all %d imputed probands used (no information threshold)' % n_imp
    else:
        msg = ('RDR: %d of %d imputed probands have theta_perp < %g (almost no information about '
               'their parents beyond their own genotype) and are left out'
               % (n_low, n_imp, min_theta_perp))
        if by:
            msg += ': ' + ', '.join('%s %d' % kv for kv in by.items())
    if unknown.any():
        msg += '; %d with no theta_perp kept' % int(unknown.sum())
    with np.errstate(invalid='ignore'):
        neg = covered & (tp < -THETA_PERP_TOL)
    n_neg, n_neg_kept = int(neg.sum()), int((neg & keep).sum())
    if n_neg:
        msg += ('; %d with theta_perp < 0 (min %.3g), %d of them kept'
                % (n_neg, float(tp[neg].min()), n_neg_kept))
    if n_neg_kept:
        import warnings
        warnings.warn('RDR: %d kept probands have theta_perp < 0 (min %.3g); they count as 0 '
                      'in N_eff.  Ultra-rare SNPs under a relatives\' prior: impute with min_maf '
                      '(methods/rdr.md, "SNP set")' % (n_neg_kept, float(tp[neg & keep].min())),
                      RuntimeWarning, stacklevel=2)
    return {'keep': keep, 'min_theta_perp': min_theta_perp, 'n_imputed': n_imp,
            'n_kept': int(keep.sum()), 'n_excluded': n_low, 'excluded_by_source': by,
            'n_unknown': int(unknown.sum()), 'n_negative': n_neg, 'message': msg}


def _rows_1d(x, name, n=None, dtype=np.int64):
    a = np.ascontiguousarray(np.asarray(x, dtype=dtype).ravel())
    if n is not None and a.size != n:
        raise ValueError('%s must have %d entries, got %d' % (name, n, a.size))
    return a


def _check_2d(x, name, rows, m):
    if x is not None and (np.ndim(x) != 2 or x.shape[0] != rows or (m is not None and x.shape[1] != m)):
        raise ValueError('%s must have shape (%d, %s), got %s' % (name, rows, m, np.shape(x)))


@dataclass
class FamImputeResult(Result):
    """Imputed parents of probands (design section 4.1).

    method          method key with its weights mode (e.g. 'lin_eq2[blup]'), or 'best'
    individuals     (n_o,) int64 genotype rows of the probands, sorted
    sites           (m,) int64 SNP indices of the input
    target          (n_o,) int64 target row of each proband
    target_par_sum  (t, m) float32 E[G_m + G_f] per target, 0..4, NaN = not imputed
    target_mother, target_father
                    (t, m) float32 per-parent values per target, 0..2 (per_parent=True),
                    else None; when both parents are latent and the method gives only the
                    mean, mother = father = par_sum / 2.  Unoriented couples hold
                    parent_a / parent_b here
    parent_status   (n_o, 2) int8 [mother, father]: STATUS_OBSERVED / _IMPUTED / _NONE
    mother_row, father_row
                    (n_o,) int64 genotype row of an observed parent, else -1
    source          (n_o,) str method key that imputed the proband (a cascade), '' if none
    theta, theta_perp, tau2
                    (t,) float per target: accuracy, identifying accuracy and posterior
                    variance of the mean parent T (sigma^2 units); for a block method run
                    without posterior variances, their expected values (profile column
                    theta_perp_from 'expected'); NaN only for targets nothing imputed
    target_ids      (t,) str name of each target (e.g. the couple), or None
    oriented        (n_o,) bool, False where the data cannot tell which parent is the mother
                    (pedImpute's unoriented couples); None = all oriented
    profile         the per-target information profile (`_profile.InfoProfile`): how
                    theta_perp was obtained, its split into nuclear family and other relatives
                    (by degree), the mean model and the mean weight (the share of the imputed
                    mean parent taken from the mean model); None for older filesets
    pcov            block-diagonal posterior covariance over targets (scipy CSR, sigma^2
                    units, mean-parent scale), on request, else None; for snipar targets the
                    posterior variance averaged over SNPs (diagonal)
    n_obs_alleles   (n_o, m) float16 snipar's observed parental alleles, on request
    gv, gv_var      (n_o, k) imputed parental genetic values and their error variances
                    (section 7), when betas are given
    neff_snp        the stage-5 N_eff sums per SNP (fam_impute/methods/neff.md): a dict of
                    (m,) float64 arrays 'Theta' (the covered probands' sum of theta_perp),
                    'Omega_pp', 'Omega_pm', 'Omega_mm' (their summed Omega~, paternal first;
                    NaN where a covered proband's per-parent covariance is unknown) and
                    'n_covered'; None when the run skipped it
    alleles         {'mother_transmitted', 'mother_untransmitted', 'father_transmitted',
                    'father_untransmitted': (n_o, m) float32}: each parent's allele passed to
                    the row's proband and the one not passed, as P(allele is A1) (design 6.2;
                    `transmission:per_allele=true`), NaN for probands of other methods; None
                    unless asked for.  Each parent's two sum to her margin, the two
                    transmitted ones to the proband's genotype where it is called
    allele_var      the same keys: the variance p (1 - p) of each (`per_allele=var`), or None
    origin          dict of arrays (proband, chrom, pos_cm, start_cm, end_cm, degree,
                    p_hap1_maternal): parent of origin of labeled probands' haplotypes at
                    stage B's sites (`transmission:origin=true`), or None
    couple_orientation  (t,) P(the slot labeled mother is the mother), filled by transmission
                    with sex-specific maps (1 for oriented couples, NaN for other methods'
                    targets), else None
    nodes           `NodeImputeResult` of other latent people (`transmission:nodes=...`), or
                    None
    transmission    stage B's per-couple traces (`CoupleTrace`) and the target offset, when
                    `transmission` ran, else None
    theta_perp_emp  (n_o,) empirical theta_perp of each proband, the calibration statistic
                    (`neff.theta_perp_empirical` over the run's calibration SNPs); None when
                    not computed
    n_rows          size of the genotype row space the rows refer to (for rdr_args)
    options         the run's settings: mean model, weights mode, kinship mode, ...
    messages, timing, diagnostics   as every Result (diagnostics: per-method counts,
                    coverage by configuration, snipar per-SNP statistics)

    Views: par_sum, mother, father ((n_o, m), materialized on first access), g_par(),
    frame(fam), rdr_args(); neff() (the cohort N_eff table) and calibration() (empirical vs
    reported theta_perp per method).  table(): 'coverage' (share of probands imputed; per source
    with the source as label), 'theta', 'theta_perp' and 'tau2' (means over the targets
    probands point at); se NaN."""
    method: str
    individuals: np.ndarray
    sites: np.ndarray
    target: np.ndarray
    target_par_sum: np.ndarray = field(repr=False)
    parent_status: np.ndarray = field(repr=False)
    mother_row: np.ndarray = field(repr=False)
    father_row: np.ndarray = field(repr=False)
    source: np.ndarray = field(repr=False)
    theta: np.ndarray = field(repr=False)
    theta_perp: np.ndarray = field(repr=False)
    tau2: np.ndarray = field(repr=False)
    target_mother: np.ndarray = field(default=None, repr=False)
    target_father: np.ndarray = field(default=None, repr=False)
    oriented: np.ndarray = field(default=None, repr=False)
    target_ids: np.ndarray = field(default=None, repr=False)
    pcov: object = field(default=None, repr=False)
    profile: object = field(default=None, repr=False)
    n_obs_alleles: np.ndarray = field(default=None, repr=False)
    gv: np.ndarray = field(default=None, repr=False)
    gv_var: np.ndarray = field(default=None, repr=False)
    n_rows: int = None
    options: dict = field(default_factory=dict)
    neff_snp: dict = field(default=None, repr=False)
    theta_perp_emp: np.ndarray = field(default=None, repr=False)
    alleles: dict = field(default=None, repr=False)
    allele_var: dict = field(default=None, repr=False)
    origin: dict = field(default=None, repr=False)
    couple_orientation: np.ndarray = field(default=None, repr=False)
    nodes: object = field(default=None, repr=False)
    transmission: dict = field(default=None, repr=False)
    _views: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    _dict_exclude = ('individuals', 'sites', 'target', 'target_par_sum', 'target_mother',
                     'target_father', 'parent_status', 'mother_row', 'father_row', 'source',
                     'theta', 'theta_perp', 'tau2', 'oriented', 'target_ids', 'pcov', 'profile',
                     'n_obs_alleles', 'gv',
                     'gv_var', 'neff_snp', 'theta_perp_emp', 'alleles', 'allele_var', 'origin',
                     'couple_orientation', 'nodes', 'transmission', '_views')

    def __post_init__(self):
        self.individuals = _rows_1d(self.individuals, 'individuals')
        n = self.individuals.size
        if np.any(np.diff(self.individuals) <= 0):
            raise ValueError('individuals must be sorted and distinct')
        self.sites = _rows_1d(self.sites, 'sites')
        m = self.sites.size
        self.target = _rows_1d(self.target, 'target', n)
        t = int(np.shape(self.target_par_sum)[0]) if np.ndim(self.target_par_sum) == 2 else -1
        _check_2d(self.target_par_sum, 'target_par_sum', t, m)
        if n and (self.target.min() < 0 or self.target.max() >= t):
            raise ValueError('target must index the rows of target_par_sum')
        for name in ('target_mother', 'target_father'):
            _check_2d(getattr(self, name), name, t, m)
        self.parent_status = np.asarray(self.parent_status, dtype=np.int8)
        if self.parent_status.shape != (n, 2):
            raise ValueError('parent_status must have shape (%d, 2)' % n)
        self.mother_row = _rows_1d(self.mother_row, 'mother_row', n)
        self.father_row = _rows_1d(self.father_row, 'father_row', n)
        self.source = np.asarray(self.source).astype(str).ravel()
        if self.source.size != n:
            raise ValueError('source must have %d entries' % n)
        for name in ('theta', 'theta_perp', 'tau2'):
            setattr(self, name, _rows_1d(getattr(self, name), name, t, np.float64))
        if self.oriented is not None:
            self.oriented = _rows_1d(self.oriented, 'oriented', n, bool)
        if self.target_ids is not None:
            self.target_ids = np.asarray(self.target_ids).astype(str).reshape(-1)
            if self.target_ids.size != t:
                raise ValueError('target_ids must have %d entries' % t)
        if self.profile is not None and self.profile.n != t:
            raise ValueError('profile must have %d targets, got %d' % (t, self.profile.n))
        for name in ('n_obs_alleles',):
            _check_2d(getattr(self, name), name, n, m)
        for name in ('gv', 'gv_var'):
            _check_2d(getattr(self, name), name, n, None)
        if self.theta_perp_emp is not None:
            self.theta_perp_emp = _rows_1d(self.theta_perp_emp, 'theta_perp_emp', n, np.float64)
        if self.neff_snp is not None:
            self.neff_snp = {k: _rows_1d(v, 'neff_snp[%s]' % k, m, np.float64)
                             for k, v in self.neff_snp.items()}

    # -- sizes and views ------------------------------------------------------------------

    @property
    def n(self):
        """Number of probands."""
        return int(self.individuals.size)

    @property
    def m(self):
        return int(self.sites.size)

    @property
    def n_targets(self):
        return int(self.target_par_sum.shape[0])

    def _view(self, name):
        src = getattr(self, 'target_' + name)
        if src is None:
            return None
        if name not in self._views:
            self._views[name] = src[self.target]
        return self._views[name]

    @property
    def par_sum(self):
        """(n_o, m) float32 imputed parental sums of the probands (0..4, NaN = not imputed)."""
        return self._view('par_sum')

    @property
    def mother(self):
        """(n_o, m) float32 imputed mothers (0..2), or None without per-parent output."""
        return self._view('mother')

    @property
    def father(self):
        """(n_o, m) float32 imputed fathers (0..2), or None without per-parent output."""
        return self._view('father')

    def g_par(self):
        """par_sum as float64: the return value of psgs's impute_parental callable."""
        return np.asarray(self.par_sum, dtype=np.float64)

    # -- estimates ------------------------------------------------------------------------

    def _params(self):
        covered = self.source != ''
        yield 'coverage', None, (), float(covered.mean()) if self.n else float('nan'), None
        for s in np.unique(self.source[covered]):
            yield 'coverage', str(s), (), float((self.source == s).mean()), None
        tgt = np.unique(self.target[covered])
        for name in ('theta', 'theta_perp', 'tau2'):
            v = getattr(self, name)[tgt]
            v = v[np.isfinite(v)]
            yield name, None, (), float(v.mean()) if v.size else float('nan'), None

    # -- tables and hand-offs -------------------------------------------------------------

    def frame(self, fam=None):
        """pandas DataFrame, one row per proband: FID IID (from fam, a DataFrame as
        falconer.geno.read_fam returns with one row per genotype row), row, target,
        source, mother_row, father_row, status_mother, status_father, oriented, theta,
        theta_perp, tau2 (of the proband's target), then the information profile's columns
        (`_profile.PROFILE_COLUMNS`: theta_perp_from, tp_nuclear, tp_relatives, tp_deg2,
        tp_deg3, tp_deg4, mean_model, mean_weight) when the result has one, then nu_direct
        (the stand-alone direct-effect N_eff, `neff.nu` of theta_perp; NaN where theta_perp
        < 0) and theta_perp_emp (the calibration statistic) when computed."""
        import pandas as pd
        cols = {}
        if fam is not None:
            for c in ('FID', 'IID'):
                cols[c] = np.asarray(fam[c])[self.individuals]
        cols['row'] = self.individuals
        cols['target'] = self.target
        cols['source'] = self.source
        cols['mother_row'] = self.mother_row
        cols['father_row'] = self.father_row
        cols['status_mother'] = self.parent_status[:, 0]
        cols['status_father'] = self.parent_status[:, 1]
        cols['oriented'] = (np.ones(self.n, dtype=bool) if self.oriented is None
                            else self.oriented)
        for name in ('theta', 'theta_perp', 'tau2'):
            cols[name] = getattr(self, name)[self.target]
        if self.profile is not None:
            cols.update(self.profile.columns(self.target))
        from ._neff_stage import nu_direct
        cols['nu_direct'] = nu_direct(self.theta_perp[self.target])
        if self.theta_perp_emp is not None:
            cols['theta_perp_emp'] = self.theta_perp_emp
        return pd.DataFrame(cols)

    def neff(self, r=0.0, log=None):
        """The cohort N_eff table after imputation (tier B of the N_eff design; fam_impute/
        methods/neff.md): a pandas DataFrame with one row per estimator ('pooled_m1',
        'pooled_m2' where the per-parent covariances are known, 'stratified', 'sibdiff' when
        some target is shared by sibs, 'rdr_3comp', 'rdr_2comp') and target ('delta', 'alpha',
        'beta'; 'rdr_vp', 'rdr_vo', 'rdr_c'), columns estimator, target, N, Theta, neff
        (trio units, from the probands' theta_perp), neff_per_proband, neff_tan (Tan et al.'s
        unit), r, estimable, exact, and for the per-SNP estimators the median and harmonic
        mean over SNPs (neff_median, neff_harmonic, n_snps) from `neff_snp`.  Probands with
        theta_perp < 0 (af_*) or none are left out.  `r` is the sibling residual correlation
        (0, the phenotype-free headline, by default); `log` gets the headline lines."""
        from ._neff_stage import result_table
        return result_table(self, r=r, log=log)

    def calibration(self, tol=0.05, log=None):
        """The calibration check (decision D-0084): per method (`source`) and over all, the
        probands' summed empirical and reported theta_perp, their ratio, a flag when it is off
        by more than `tol`, and the realized pooled direct N_eff the empirical sum implies
        (pandas DataFrame); None without `theta_perp_emp`."""
        from ._neff_stage import calibration_table
        return calibration_table(self, tol=tol, log=log)

    def rdr_filter(self, min_theta_perp=RDR_MIN_THETA_PERP):
        """The probands RDR uses and the ones it leaves out for want of information about their
        parents (`rdr_information` on each proband's theta_perp; decision D-0065).  The dict's
        `keep` is over the probands (`individuals`)."""
        return rdr_information(self.theta_perp[self.target], self.source, min_theta_perp)

    def rdr_args(self, dense=False, min_theta_perp=RDR_MIN_THETA_PERP, log=None):
        """Keyword arguments for falconer.grm.rdr on the in-memory result:
        {'parental_sum': (values_mt, target_of), 'rows': the probands RDR uses}.
        values_mt is the (m, t) SNP-major target array (uint16 fixed point stays encoded) and
        target_of the (n_rows,) target column of each genotype row, -1 for a row that is not
        a proband, so full sibs sharing a target are never duplicated.  The genotypes passed
        to grm.rdr must hold n_rows rows and the result's SNPs (`sites`), in that order.

        rows are the probands some method imputed, less those with theta_perp below
        `min_theta_perp` (default RDR_MIN_THETA_PERP): a lone proband's imputed parents are
        its own genotype plus a mean, which identifies nothing in RDR (decision D-0065;
        `rdr_filter`, fam_impute/methods/rdr.md).  min_theta_perp=None keeps every imputed
        proband.  The counts and reasons go to `log` (a callable taking one line) and to
        diagnostics['rdr_filter']; ValueError when every imputed proband is left out.

        dense=True gives the older form, 'parental_sum' an (n_rows, m) float32 matrix with
        the probands' rows filled and NaN elsewhere (the same values, expanded)."""
        if self.n_rows is None:
            raise ValueError('rdr_args needs n_rows (the number of genotype rows)')
        flt = self.rdr_filter(min_theta_perp)
        self.diagnostics['rdr_filter'] = {k: v for k, v in flt.items() if k != 'keep'}
        if log is not None:
            log(flt['message'])
        if flt['n_imputed'] and not flt['n_kept']:
            raise ValueError(flt['message'] + '; none is left (min_theta_perp=None keeps them)')
        rows = self.individuals[flt['keep']]
        if dense:
            ps = np.full((self.n_rows, self.m), np.nan, dtype=np.float32)
            ps[self.individuals] = self.par_sum
            return {'parental_sum': ps, 'rows': rows}
        tps = self.target_par_sum
        values_mt = tps._s if hasattr(tps, '_s') else tps.T
        target_of = np.full(self.n_rows, -1, dtype=np.int64)
        target_of[self.individuals] = self.target
        return {'parental_sum': (values_mt, target_of), 'rows': rows}


@dataclass
class NodeImputeResult(Result):
    """Imputed genotypes of pedigree nodes (design section 4.2): latent nodes, or genotyped
    ones masked for validation.

    method       method key
    nodes        (t,) int64 FamilyGraph node indices imputed
    sites        (m,) int64 SNP indices of the input
    dosage       (t, m) float32 E[G_v] on 0..2 (A1 counted), NaN = not imputed
    tau2, theta  (t,) posterior variance (sigma^2 units) and accuracy 1 - tau2 / Var(G_v)
    rows         (t,) int64 genotype row of a masked genotyped node, -1 for a latent one;
                 None when not recorded
    pcov         block-diagonal posterior covariance over the nodes (CSR), on request
    gv, gv_var   (t, k) genetic values of the nodes and their error variances, on request
    options      the run's settings

    table(): 'theta' and 'tau2', means over the nodes; se NaN."""
    method: str
    nodes: np.ndarray
    sites: np.ndarray
    dosage: np.ndarray = field(repr=False)
    tau2: np.ndarray = field(repr=False)
    theta: np.ndarray = field(repr=False)
    rows: np.ndarray = field(default=None, repr=False)
    pcov: object = field(default=None, repr=False)
    gv: np.ndarray = field(default=None, repr=False)
    gv_var: np.ndarray = field(default=None, repr=False)
    options: dict = field(default_factory=dict)

    _dict_exclude = ('nodes', 'sites', 'dosage', 'tau2', 'theta', 'rows', 'pcov', 'gv', 'gv_var')

    def __post_init__(self):
        self.nodes = _rows_1d(self.nodes, 'nodes')
        t = self.nodes.size
        self.sites = _rows_1d(self.sites, 'sites')
        _check_2d(self.dosage, 'dosage', t, self.sites.size)
        self.tau2 = _rows_1d(self.tau2, 'tau2', t, np.float64)
        self.theta = _rows_1d(self.theta, 'theta', t, np.float64)
        if self.rows is not None:
            self.rows = _rows_1d(self.rows, 'rows', t)
        for name in ('gv', 'gv_var'):
            _check_2d(getattr(self, name), name, t, None)

    @property
    def n(self):
        return int(self.nodes.size)

    @property
    def m(self):
        return int(self.sites.size)

    def _params(self):
        for name in ('theta', 'tau2'):
            v = getattr(self, name)
            v = v[np.isfinite(v)]
            yield name, None, (), float(v.mean()) if v.size else float('nan'), None

    def frame(self, labels=None):
        """pandas DataFrame, one row per node: [label (from labels, e.g. FamilyGraph.labels)],
        node, row, theta, tau2."""
        import pandas as pd
        cols = {}
        if labels is not None:
            cols['label'] = np.asarray(labels)[self.nodes]
        cols['node'] = self.nodes
        cols['row'] = self.rows if self.rows is not None else np.full(self.n, -1, np.int64)
        cols['theta'] = self.theta
        cols['tau2'] = self.tau2
        return pd.DataFrame(cols)
