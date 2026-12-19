r"""Family-based GWAS of direct genetic effects: the designs compared by Guan et al. (2025, Nat
Genet 57:1044, "Family-based genome-wide association study designs for increased power and
robustness") in one entry point, on observed or imputed parental genotypes.

    from falconer import fgwas
    r = fgwas.fit(G, y, X, design='unified', mother=Gm, father=Gf, family=sibship)
    r.beta, r.se, r.z, r.p            # (m,) direct effect (population effect for 'population')
    r.alpha, r.se_alpha               # average non-transmitted coefficient (Model 1)
    r.beta_population                 # delta + alpha: the population effect (Guan et al.)
    r.neff                            # trio-equivalent effective sample size per SNP
    r.neff_dir, r.neff_dir_pred       # realized vs a-priori N_eff (also neff_ntc, neff_pop, _tan)
    fgwas.relative_neff(r_sibdiff, r) # Guan et al.'s relative effective sample size
    fgwas.bias_summary(r.beta, r.se)  # mean Z^2 and the nonsampling variance (their Eq. 2)

How this relates to the other GWAS code.  `falconer.gwas.assoc` is the fast per-SNP OLS of
three designs (population, sib_difference with family fixed effects, trio with observed parents)
on packed genotypes, many phenotypes in one pass, reproducing popstatgensim's native GWAS;
popstatgensim's `cohort/gwas.py` (`gwas_arrays`, `TrioSumStats`) runs it as its default backend.
This module is the family-GWAS layer on top: imputed parents, singletons, the sibship variance
component, and the group-wise NT and robust estimators, one phenotype per call, decoding blocks
of SNPs in NumPy.  It does not repeat `gwas.assoc`'s kernel; with observed parents, no sibship
component and no covariates other than the intercept, design 'trio' gives `gwas.assoc`'s trio
estimates (the standard errors differ only through the residual variance: fixed from the null
model here, per SNP there).

Model
-----
Every design is generalized least squares of the phenotype on a few genotype regressors per SNP
plus the covariates (intercept implied), with the phenotype covariance of the null model

    V = sigma2_e I + sigma2_s Z Z'          Z: sibship indicators (`family` labels)

(the sibship component of Young et al. 2022 and Guan et al. 2025, without their sparse GRM).
`varcomp='sibship'` estimates (sigma2_s, sigma2_e) by REML on the null model (covariates only)
over the design's individuals; 'ols' sets sigma2_s = 0 (sigma2_e: the null model's residual
variance); a tuple (sigma2_s, sigma2_e) fixes them.  As in snipar, the variance components stay
fixed across SNPs: the sampling covariance of a SNP's coefficients is (X~' V^-1 X~)^-1.  V is
block diagonal with compound-symmetric blocks, so V^(-1/2) is a quasi-demeaning within each
sibship of size n_f: a -> (a - lambda_f mean_f(a)) / sigma_e with
lambda_f = 1 - sqrt(sigma2_e / (sigma2_e + n_f sigma2_s)); GLS is OLS on the transformed data,
the covariates are projected out once (Frisch-Waugh-Lovell).

Designs (g: the individual's genotype; g_p, g_m: paternal and maternal genotypes, observed or
imputed; g_par = g_p + g_m; Guan et al.'s Model 1: y ~ g + g_par, Model 2: y ~ g + g_p + g_m;
`parsum=True` fits Model 1, False Model 2):

    population      y ~ g                                     standard GWAS: the population effect
    sib_difference  y ~ g + gbar_sib                          Guan et al. SI Eq. 8 (equivalent
                    individuals with at least one genotyped   to sib differences, SI 2.5); gbar_sib
                    sibling (`family` labels)                  the mean genotype of the sibship's
                                                              genotyped members
    trio            Model 1 / 2 on observed parents only      rows whose two parents are observed
    young           Model 1 / 2, observed or imputed parents  Young et al. 2022: the 'related
                                                              sample' (`related`, default: rows
                                                              with parental values)
    unified         Model 1 / 2 on every individual           Guan et al.'s unified estimator: a
                                                              row with no parental value is
                                                              imputed linearly, g/2 + f per parent
                                                              (g + 2f for the sum; their Eq. 1)
    nt              per NT group (below), Table 1's NT regressions, then an inverse-variance
                    meta-analysis of the direct effects
    robust          per NT group, Table 1's robust regressions, then the same meta-analysis

Imputed parents come from `falconer.fam_impute` (stage 5; `parents_from_fam_impute`).  A
parental cell that is NaN in an analysed row is filled with g/2 + f (snipar's rule for a missing
parent, `gtarray._impute_missing`); in 'unified' that is the whole linear imputation of a
singleton.  f is the in-sample allele frequency over all genotype rows, computed by
`falconer.grm.allele_freq`, the same computation as `fam_impute.MeanModel.pop` and so the same
frequency `uaf_pop` imputes with; `freq=` overrides it (an (m,) array or a uniform MeanModel).
Rows with parental values that are linear imputations themselves (`uaf_pop`, `uaf_pc`, from a
cascade) enter 'unified' as given and are left out of 'young' (`related`).

Structure and the unified estimator.  Singletons inform delta + alpha (the population effect),
so under population stratification they bias the direct effect (Guan et al. Fig. 2d).  Passing
the leading PCs as covariates removes that: given the PCs, a singleton's g + 2f is g plus a
constant.  A per-individual linear mean (`uaf_pc`, a PC-predicted frequency) must not be used
*without* the PCs as covariates: then g_par - g = 2 f_i varies with ancestry, the coefficient
on g_par absorbs the phenotype's ancestry differences as a parental effect, and the direct
effect moves by minus that amount (gwas/bench/guan2025.py, population 'sib', 44,021 individuals,
Fst 0.1: mean Z^2 2,697 with `uaf_pc` singletons and no covariates, 0.95 with 10 PCs as
covariates).
`fit` warns (and logs) when, in 'unified' without covariates, the given parental values of the
rows outside `related` minus g vary across individuals at a SNP.

NT groups (Guan et al. Table 1, Extended Data Fig. 2), per individual and SNP (`nt_group`,
see `nt_groups`): BOTH (both non-transmitted parental alleles observed: trios, sib pairs in
IBD0), ONE (one, parent unknown: sib pairs in IBD1 without a genotyped parent), PATERNAL (the
father's: father-child pairs), MATERNAL; NONE rows are not used at that SNP.  Groups must be
family-level (all members of a sibship in the same group at a SNP), so the groups' estimates
are independent under V and the meta-analysis weights are the inverse variances.  Each group's
regression has its own intercept and covariate effects (as snipar's, which projects the
covariates within each group).  Regressions per group (all with the covariates):

    group      nt                           robust
    BOTH       y ~ g + g_par                y ~ g + g_par
    ONE        y ~ g + g_par (imputed)      y ~ g + gbar_sib
    PATERNAL   y ~ g + g_p + g_m (m imp.)   y ~ t + g_p      t: the allele the father transmitted
    MATERNAL   y ~ g + g_p + g_m (p imp.)   y ~ t + g_m      t: the allele the mother transmitted

In 'nt', where the unobserved parent is not given in any row of the group at a SNP (filled
linearly as g/2 + f, collinear with g and the intercept), PATERNAL fits y ~ g + g_p and
MATERNAL y ~ g + g_m.

(with `par_sum=` only, PATERNAL/MATERNAL use Model 1 in 'nt').  `transmitted` gives t, the
allele the observed parent transmitted (phase needed when parent and child are heterozygous).

A note on snipar's robust estimator (snipar.slmm.LinearMixedModel.robust_est, upstream and
fork): its paternal group regresses y on [g, g_p, g - floor(g_m_hat)] = [g, g_p, t] and keeps
the coefficient on g.  With t in the model that coefficient is identified by the allele from
the *unobserved* mother, so it estimates delta + alpha_m (and is open to stratification through
the mother); Table 1's coefficient is the one on t (their [0] + [2]).  It also skips a SNP when
any of the four groups is empty.  This module fits Table 1 as written; the test
`test_snipar_robust_gap` keeps the difference documented.

Effective sample size, per SNP, in trio units (task 014201's neff_design.md, sections 3 and 6;
decision D-0084): n unrelated trios count n for every target.  Columns (`NEFF_COLUMNS`, also in
`frame()` under these names):

    neff_dir       realized, direct effect: 2 sigma2 / (V_j SE_j^2)
    neff_ntc       realized, average NTC (Model 2: (alpha_p + alpha_m) / 2): sigma2 / (V_j SE^2)
    neff_pop       realized, population effect delta + alpha: sigma2 / (V_j SE^2)
    neff_dir_pred  a priori, direct effect, from the imputation's theta_perp
    neff_dir_tan   neff_dir in Tan et al.'s unit, (1/2) (sigma2_y / sigma2) neff_dir

with V_j = 2 f_j (1 - f_j) (f among the analyzed rows), sigma2 = sigma2_s + sigma2_e the null
model's residual variance and sigma2_y the phenotype's variance over the analyzed rows
(`falconer.fam_impute.neff.neff_from_se`, `to_tan`).  A target the design does not estimate is
NaN ('population' has only neff_pop; 'sib_difference', 'nt' and 'robust' only neff_dir).
`neff` is the default `neff=` (trio_equivalent_neff: neff_dir, or neff_pop for 'population');
`neff=` takes another function of the result.

The prediction (tiers A/B of the note) is `neff.neff_direct` (pooled Model 1, or Model 2 with
Omega~) over the analyzed rows' sibships (the GLS groups; a sibship enters with the mean
theta_perp of its members that share an imputation, and, for 'unified', its unrelated members at
theta_perp 0, filled with g/2 + f or a linear source, as members with their own fill: `n_own`,
since such fills differ between sibs and leave no within-family information) at the fitted
sibling residual correlation r = sigma2_s / (sigma2_s + sigma2_e), so it predicts this fit's
standard errors; the design value at r = 0 (the phenotype-free headline,
D-0084 choice 3) is in `diagnostics['neff']`.  Per row, theta_perp comes from `theta_perp=`
((n,), or (n, m) for per-SNP values such as snipar's IBD-dependent ones; then exact per SNP
through the affine dependence of the information on theta_perp) and, for Model 2, Omega~ from
`omega=`; `parents_from_fam_impute` returns both.  NaN rows take the value implied by the parent
status: two genotyped parents 1 (Omega~ = I - J/4), no parental value (g/2 + f per parent) 0,
one genotyped parent with the other missing 3/4 (the second moment of the g/2 + f fill, which
is not calibrated: its NTC is biased, but the SE follows these moments; under Model 2 the pair
does not identify delta), an imputed parent unknown (the prediction is then skipped and the
reason logged).  Rows with theta_perp < 0 (`af_*`, condition C2 fails) also skip it.  For
'sib_difference' the prediction is `neff.neff_sibdiff` of the analyzed sibship sizes at r
(approximate when genotyped sibs are not analyzed: their genotypes still enter the sibship
mean); 'nt', 'robust' and 'population' have none.

The check: per SNP the ratio realized / predicted; its median over SNPs and the ratio of the
harmonic means go to `diagnostics['neff']` and a log line, flagged when the median is off by more
than `NEFF_PRED_TOL` (10%, neff_design.md section 6).  Under the note's conditions they agree to
O(p/N) (simulations in tests/api/test_fgwas_api.py: within 0.5%); a flag means the imputation
carries less (or more) than its theta_perp reports, or a departure from the note's model
(population structure, inbreeding, assortative mating, covariates that absorb genotype
variance).  The log also has one line of medians (direct [pred], NTC, population, per proband;
harmonic mean; Tan's unit), and `diagnostics['neff']` the medians and harmonic means of every
column (D-0084 choice 4), Theta, the predicted NTC and population values and, under Model 2,
`m2_estimable` (False, with a warning, when the imputations' summed Omega~ does not separate
the parents, e.g. relatives through one side only).  Guan et al.'s relative effective sample
size of estimator a against b is Var(b) / Var(a): `relative_neff(b, a)`.

Conventions: as `falconer.gwas`: the counted allele is A1 for packed input (00 = two copies),
whatever a dense matrix holds otherwise; a missing call (NaN, negative, PLINK 01) is filled with
the mean over the analysed rows; one phenotype per call; z = beta / se with a normal p-value
(GLS with fixed variance components, as snipar)."""
import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from ._linalg import independent_columns, orthonormal_basis
from .gwas import _LUT, _Source, _labels
from .results import Result

__all__ = ['DESIGNS', 'NT_NONE', 'NT_BOTH', 'NT_ONE', 'NT_PATERNAL', 'NT_MATERNAL',
           'LINEAR_SOURCES', 'NEFF_COLUMNS', 'NEFF_PRED_TOL', 'FGWASResult', 'fit', 'reml_sibship', 'nt_groups',
           'parents_from_fam_impute', 'trio_equivalent_neff', 'relative_neff', 'bias_summary']

DESIGNS = ('population', 'sib_difference', 'trio', 'young', 'unified', 'nt', 'robust')
NT_NONE, NT_BOTH, NT_ONE, NT_PATERNAL, NT_MATERNAL = 0, 1, 2, 3, 4
_GROUP_NAMES = ('both', 'one', 'paternal', 'maternal')
# fam_impute sources whose parental values are linear in the proband's own genotype
LINEAR_SOURCES = ('uaf_pop', 'uaf_pc', 'af_pop', 'af_pc')
NEFF_COLUMNS = ('neff_dir', 'neff_ntc', 'neff_pop', 'neff_dir_pred', 'neff_dir_tan')
NEFF_PRED_TOL = 0.10    # neff_design.md section 6: flag predicted vs realized off by more than 10%
_BLOCK_BYTES = 1 << 27
_DET_TOL = 1e-9


# --------------------------------------------------------------------------
# result
# --------------------------------------------------------------------------
@dataclass
class FGWASResult(Result):
    """The result of `fit`.  Per-SNP arrays have one entry per input SNP.

    design, parsum      the design and whether Model 1 (parental sum) was fitted
    beta, se, z, p      (m,) direct effect (population effect for 'population'), its standard
                        error, z = beta / se and the two-sided normal p-value
    alpha, se_alpha     (m,) Model 1: coefficient on g_par (average NTC); else None
    alpha_paternal, alpha_maternal, se_alpha_paternal, se_alpha_maternal
                        (m,) Model 2; else None
    coef, cov, coef_names
                        (m, k), (m, k, k): every genotype coefficient and its sampling
                        covariance (designs with one regression; None for nt / robust)
    beta_population, se_population
                        (m,) delta + alpha (Model 2: + (alpha_p + alpha_m) / 2) for the
                        designs with parental terms
    neff                (m,) effective sample size of `beta`'s estimand (trio-equivalent by
                        default; `neff=` replaces it)
    neff_dir, neff_ntc, neff_pop
                        (m,) realized N_eff in trio units from the standard errors (tier C of
                        neff_design.md): the direct effect, the average NTC and the population
                        effect; NaN where the design does not estimate the target
    neff_dir_pred       (m,) a-priori N_eff of the direct effect from the imputation's
                        theta_perp at the fitted sibling residual correlation (tier A/B); NaN
                        where it cannot be predicted (module docstring)
    neff_dir_tan        (m,) neff_dir in Tan et al.'s unit (unrelated individuals in a standard
                        GWAS)
    freq                (m,) frequency of the counted allele among the analysed rows
    freq_impute         (m,) frequency used for the linear imputation, or None
    n, n_sibships       individuals analysed, sibships with two or more of them
    varcomp             {'sigma2_s', 'sigma2_e', 'h', 'method'}
    n_by_group          (m, 4) nt / robust: individuals per group (both, one, paternal,
                        maternal) at each SNP; else None
    individuals         (n,) rows of the input analysed, ascending"""
    design: str
    parsum: bool
    n: int
    n_sibships: int
    varcomp: dict
    beta: np.ndarray
    se: np.ndarray
    z: np.ndarray
    p: np.ndarray
    freq: np.ndarray
    neff: np.ndarray = None
    neff_dir: np.ndarray = None
    neff_ntc: np.ndarray = None
    neff_pop: np.ndarray = None
    neff_dir_pred: np.ndarray = None
    neff_dir_tan: np.ndarray = None
    alpha: np.ndarray = None
    se_alpha: np.ndarray = None
    alpha_paternal: np.ndarray = None
    alpha_maternal: np.ndarray = None
    se_alpha_paternal: np.ndarray = None
    se_alpha_maternal: np.ndarray = None
    beta_population: np.ndarray = None
    se_population: np.ndarray = None
    coef: np.ndarray = field(default=None, repr=False)
    cov: np.ndarray = field(default=None, repr=False)
    coef_names: list = None
    freq_impute: np.ndarray = field(default=None, repr=False)
    n_by_group: np.ndarray = field(default=None, repr=False)
    individuals: np.ndarray = field(default=None, repr=False)

    _dict_exclude = ('beta', 'se', 'z', 'p', 'freq', 'neff', 'neff_dir', 'neff_ntc', 'neff_pop',
                     'neff_dir_pred', 'neff_dir_tan', 'alpha', 'se_alpha',
                     'alpha_paternal', 'alpha_maternal', 'se_alpha_paternal',
                     'se_alpha_maternal', 'beta_population', 'se_population', 'coef', 'cov',
                     'freq_impute', 'n_by_group', 'individuals')

    @property
    def m(self):
        return self.beta.shape[0]

    def _params(self):
        lab = 'population' if self.design == 'population' else 'direct'
        b = bias_summary(self.beta, self.se)
        yield 'mean_z2', lab, (), b['mean_z2'], b['se_mean_z2']
        if self.neff is not None:
            v = self.neff[np.isfinite(self.neff)]
            yield 'neff_mean', lab, (), float(np.mean(v)) if v.size else math.nan, None
        nd = self.diagnostics.get('neff') if isinstance(self.diagnostics, dict) else None
        if nd:
            for k in ('neff_dir_median', 'neff_dir_harmonic', 'neff_dir_pred', 'pred_ratio_median'):
                if k in nd:
                    yield k, None, (), float(nd[k]), None
        for k in ('sigma2_s', 'sigma2_e'):
            yield k, None, (), float(self.varcomp.get(k, math.nan)), None

    def frame(self, bim=None):
        """pandas DataFrame, one row per SNP (with bim: CHR SNP BP A1 A2 first)."""
        import pandas as pd
        cols = {}
        if bim is not None:
            if len(bim) != self.m:
                raise ValueError('bim must have one row per SNP (%d)' % self.m)
            for c in ('CHR', 'SNP', 'BP', 'A1', 'A2'):
                cols[c] = np.asarray(bim[c])
        cols.update(FREQ=self.freq, BETA=self.beta, SE=self.se, Z=self.z, P=self.p)
        for nm, a in (('ALPHA', self.alpha), ('SE_ALPHA', self.se_alpha),
                      ('ALPHA_PAT', self.alpha_paternal), ('SE_ALPHA_PAT', self.se_alpha_paternal),
                      ('ALPHA_MAT', self.alpha_maternal), ('SE_ALPHA_MAT', self.se_alpha_maternal),
                      ('BETA_POP', self.beta_population), ('SE_POP', self.se_population),
                      ('NEFF', self.neff)):
            if a is not None:
                cols[nm] = a
        # N_eff columns under the field names of neff_design.md section 6 (decision D-0084)
        for nm in NEFF_COLUMNS:
            a = getattr(self, nm)
            if a is not None:
                cols[nm] = a
        return pd.DataFrame(cols)


# --------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------
def trio_equivalent_neff(res):
    """(m,) realized N_eff in trio units from the fit's standard errors, through
    `falconer.fam_impute.neff.neff_from_se` with sigma2 = sigma2_s + sigma2_e: 2 sigma2 / (V SE^2)
    for the direct effect, sigma2 / (V SE^2) for the population effect (design 'population'),
    V = 2 f (1 - f).  A trio counts 1 for each.  The default `neff` of `fit`."""
    from .fam_impute import neff as _neff
    s2 = res.varcomp['sigma2_s'] + res.varcomp['sigma2_e']
    target = 'beta' if res.design == 'population' else 'delta'
    return np.asarray(_neff.neff_from_se(res.se, res.freq, s2, target=target), dtype=np.float64)


def relative_neff(ref, other):
    """Guan et al.'s relative effective sample size of `other` against `ref` (results or
    (m,) standard-error arrays): per SNP Var(ref) / Var(other).  Returns a dict with the
    per-SNP ratios, their mean and median over the SNPs where both are finite, and the ratio
    of the mean variances."""
    a = np.asarray(getattr(ref, 'se', ref), dtype=np.float64) ** 2
    b = np.asarray(getattr(other, 'se', other), dtype=np.float64) ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        r = a / b
    ok = np.isfinite(r)
    return {'ratio': r, 'mean': float(np.mean(r[ok])) if ok.any() else math.nan,
            'median': float(np.median(r[ok])) if ok.any() else math.nan,
            'ratio_of_means': float(np.mean(a[ok]) / np.mean(b[ok])) if ok.any() else math.nan,
            'n_snps': int(ok.sum())}


def bias_summary(beta, se):
    """Guan et al.'s measures of stratification bias over SNPs (Methods, Eq. 2): the mean of
    Z^2 = beta^2 / se^2 and the nonsampling variance B^2 = mean(beta^2) - mean(se^2), each with
    its delete-one jackknife standard error over SNPs (for a mean, sd / sqrt(L))."""
    b = np.asarray(beta, dtype=np.float64)
    s = np.asarray(se, dtype=np.float64)
    ok = np.isfinite(b) & np.isfinite(s) & (s > 0)
    b, s = b[ok], s[ok]
    L = b.size
    if L < 2:
        return {'mean_z2': math.nan, 'se_mean_z2': math.nan, 'nonsampling': math.nan,
                'se_nonsampling': math.nan, 'n_snps': L}
    z2 = (b / s) ** 2
    d = b ** 2 - s ** 2
    return {'mean_z2': float(z2.mean()), 'se_mean_z2': float(z2.std(ddof=1) / math.sqrt(L)),
            'nonsampling': float(d.mean()), 'se_nonsampling': float(d.std(ddof=1) / math.sqrt(L)),
            'n_snps': int(L)}


# --------------------------------------------------------------------------
# N_eff columns (neff_design.md section 6, decision D-0084)
# --------------------------------------------------------------------------
_OMEGA_TRIO = (0.75, -0.25, 0.75)       # Omega~ (pp, pm, mm) of two genotyped parents: I - J/4


def _default_theta_perp(st, per_parent):
    """(k,) theta_perp of rows from their parent status alone (`fit` fills NaN cells of
    `theta_perp=` with it): both parents observed 1; none (filled with g/2 + f per parent,
    the linear imputation of a singleton) 0; with per-parent input, one observed and the
    other missing (filled with g/2 + f) 3/4, the second moment of that fill: the filled
    parent's D is 0 and the observed one's Var(h - g/2) = 3V/4 (it is not the calibrated
    value 1/2 of an imputation from phase; the fill ignores the observed parent); anything
    imputed NaN (unknown: pass `theta_perp=`)."""
    st = np.asarray(st)
    out = np.full(st.shape[0], np.nan)
    obs, none = st == 0, st < 0
    out[obs.all(axis=1)] = 1.0
    out[none.all(axis=1)] = 0.0
    if per_parent:
        out[(obs[:, 0] & none[:, 1]) | (obs[:, 1] & none[:, 0])] = 0.75
    return out


def _default_omega(st):
    """(k, 3) Omega~ (pp, pm, mm) from the parent status, as `_default_theta_perp` (NaN where
    a parent is imputed).  st is [mother, father]."""
    st = np.asarray(st)
    out = np.full((st.shape[0], 3), np.nan)
    obs, none = st == 0, st < 0
    out[obs.all(axis=1)] = _OMEGA_TRIO
    out[none.all(axis=1)] = 0.0
    out[obs[:, 0] & none[:, 1]] = (0.0, 0.0, 0.75)      # mother observed, father filled
    out[obs[:, 1] & none[:, 0]] = (0.75, 0.0, 0.0)      # father observed, mother filled
    return out


def _pred_m1_per_snp(tp_f, sizes, r, own_f=None):
    """Pooled Model 1 a-priori N_eff per SNP from per-family theta_perp (F, m) at sibling
    residual correlation r: the expected GLS information of `neff.neff_direct` (model 'm1',
    with `n_own` = own_f), which is affine in theta_perp, summed per SNP.  Returns dict delta,
    alpha, beta (m,)."""
    from .fam_impute import neff as _neff
    n = sizes.astype(np.float64)
    one = np.ones(n.size)
    E0 = _neff._family_info(0.0 * one, None, n, one, one, r, 'm1', own_f)
    dE = _neff._family_info(one, None, n, one, one, r, 'm1', own_f) - E0
    E = E0.sum(0)[None] + np.einsum('fj,fab->jab', tp_f, dE)
    A, B, E22 = E[:, 0, 0], E[:, 0, 1], E[:, 1, 1]
    det = A * E22 - B * B
    with np.errstate(divide='ignore', invalid='ignore'):
        est = det > 1e-9 * A * np.maximum(E22, 1e-300)
        out = {'delta': np.where(est, 2.0 * det / E22, 0.0),
               'alpha': np.where(est, det / A, 0.0),
               'beta': np.where(est, det / (E22 - 2.0 * B + A), 0.0)}
    return out


def _neff_columns(res, *, starts, sizes, st_rows, tp_rows, om_rows, per_parent, y_rows, say,
                  rel_rows=None):
    """Fill res.neff_dir, neff_ntc, neff_pop, neff_dir_pred, neff_dir_tan and
    res.diagnostics['neff'], and log the N_eff line and the predicted-vs-realized check."""
    from .fam_impute import neff as _neff
    m = res.m
    nan = np.full(m, np.nan)
    vc = res.varcomp
    s2 = vc['sigma2_s'] + vc['sigma2_e']
    r = float(vc.get('h', 0.0)) if vc['sigma2_s'] > 0 else 0.0
    design = res.design
    trio_like = design in ('trio', 'young', 'unified')

    def from_se(se, target):
        return np.asarray(_neff.neff_from_se(se, res.freq, s2, target=target), dtype=np.float64)

    if design == 'population':
        res.neff_dir, res.neff_pop, res.neff_ntc = nan.copy(), from_se(res.se, 'beta'), nan.copy()
    else:
        res.neff_dir = from_se(res.se, 'delta')
        res.neff_ntc, res.neff_pop = nan.copy(), nan.copy()
    if trio_like:
        if res.parsum:
            se_a = res.se_alpha
        else:
            c = np.array([0.0, 0.5, 0.5])
            se_a = np.sqrt(np.einsum('i,wij,j->w', c, res.cov, c))
        res.neff_ntc = from_se(se_a, 'alpha')
        res.neff_pop = from_se(res.se_population, 'beta')
    sigma2_y = float(np.var(y_rows, ddof=1)) if y_rows.size > 1 else math.nan
    res.neff_dir_tan = np.asarray(_neff.to_tan(res.neff_dir, 'delta', sigma2_y=sigma2_y,
                                               sigma2_eps=s2), dtype=np.float64)

    # a priori (tiers A/B): the imputation's theta_perp at the fitted r
    pred = nan.copy()
    diag = {'r': r, 'sigma2_y': sigma2_y, 'sigma2': s2, 'n': int(res.n)}
    why = None
    pred_r0 = math.nan
    if trio_like:
        default = _default_theta_perp(st_rows, per_parent)
        if tp_rows is None:
            tp = default
        elif tp_rows.ndim == 1:
            tp = np.where(np.isfinite(tp_rows), tp_rows, default)
        else:
            tp = np.where(np.isfinite(tp_rows), tp_rows, default[:, None])
        tp_row_mean = tp if tp.ndim == 1 else np.mean(tp, axis=1)
        n_unknown = int(np.sum(~np.isfinite(tp_row_mean)))
        n_neg = int(np.sum(tp_row_mean < -1e-6))
        if n_unknown:
            why = ('theta_perp unknown for %d analyzed rows with imputed parents (pass '
                   'theta_perp=, e.g. from parents_from_fam_impute)' % n_unknown)
        elif n_neg:
            why = ('%d analyzed rows have theta_perp < 0 (the imputation does not condition on '
                   'the individual, condition C2; e.g. af_* methods)' % n_neg)
        else:
            tp = np.clip(tp, 0.0, None)
            # rows carrying their own linear fill (not related, theta_perp 0: g/2 + f per parent,
            # or a linear source such as uaf_pop) do not share the sibship's imputation
            own = np.zeros(tp_row_mean.size, dtype=bool)
            if rel_rows is not None and design == 'unified':
                own = ~np.asarray(rel_rows, dtype=bool) & (np.abs(tp_row_mean) <= 1e-12)
            own_f = np.add.reduceat(own.astype(np.float64), starts[:-1])
            k_f = sizes - own_f
            shared = ~own if tp.ndim == 1 else ~own[:, None]
            with np.errstate(invalid='ignore', divide='ignore'):
                tp_f = np.add.reduceat(np.where(shared, tp, 0.0), starts[:-1], axis=0) / \
                    (np.maximum(k_f, 1.0) if tp.ndim == 1 else np.maximum(k_f, 1.0)[:, None])
            tpm_f = tp_f if tp_f.ndim == 1 else np.mean(tp_f, axis=1)
            spread = np.maximum.reduceat(np.where(own, -np.inf, tp_row_mean), starts[:-1]) - \
                np.minimum.reduceat(np.where(own, np.inf, tp_row_mean), starts[:-1])
            n_mixed = int(np.sum((k_f >= 2) & (spread > 1e-6)))
            if n_mixed:
                say('N_eff prediction: %d sibships whose members differ in theta_perp enter with '
                    'their mean (neff_direct models a sibship as sharing one imputation)' % n_mixed)
            n_own_sib = int(np.sum((own_f > 0) & (sizes >= 2)))
            if n_own_sib:
                say('N_eff prediction: %d sibships of 2+ have members with their own linear fill '
                    '(g/2 + f, not shared; %d of them also have members with a shared imputation)'
                    % (n_own_sib, int(np.sum((own_f > 0) & (k_f > 0) & (sizes >= 2)))))
            own_arg = own_f if own.any() else None
            if res.parsum:
                d = _neff.neff_direct(tpm_f, family_size=sizes, r=r, model='m1', n_own=own_arg)
                d0 = _neff.neff_direct(tpm_f, family_size=sizes, r=0.0, model='m1', n_own=own_arg)
                if tp_f.ndim == 2:
                    pred = _pred_m1_per_snp(tp_f, sizes, r, own_arg)['delta']
                else:
                    pred = np.full(m, d['delta'])
            else:
                om = om_rows
                dom = _default_omega(st_rows)
                om = dom if om is None else np.where(np.isfinite(om).all(axis=1)[:, None], om, dom)
                if not np.isfinite(om).all():
                    why = ('Omega~ unknown for %d analyzed rows with imputed parents (pass omega=, '
                           'e.g. from parents_from_fam_impute)'
                           % int(np.sum(~np.isfinite(om).all(axis=1))))
                    d = d0 = None
                else:
                    om_f = np.add.reduceat(np.where(own[:, None], 0.0, om), starts[:-1], axis=0) \
                        / np.maximum(k_f, 1.0)[:, None]
                    d = _neff.neff_direct(omega=om_f, family_size=sizes, r=r, model='m2',
                                          n_own=own_arg)
                    d0 = _neff.neff_direct(omega=om_f, family_size=sizes, r=0.0, model='m2',
                                           n_own=own_arg)
                    pred = np.full(m, d['delta'])
                    diag['m2_estimable'] = bool(d['estimable']['delta'])
                    if not d['estimable']['delta']:
                        say('WARNING: Model 2: the direct effect is not estimable a priori from '
                            'these imputations (their summed Omega~ does not separate the '
                            'parents, e.g. relatives through one side only; neff_design.md 2.3); '
                            'use Model 1 (parsum=True)')
            if d is not None:
                pred_r0 = float(d0['delta'])
                diag.update(Theta=float(d['Theta']), neff_pred_ntc=float(d['alpha']),
                            neff_pred_pop=float(d['beta']), neff_dir_pred_r0=pred_r0)
    elif design == 'sib_difference':
        pred = np.full(m, _neff.neff_sibdiff(sizes, r=r))
        pred_r0 = _neff.neff_sibdiff(sizes, r=0.0)
        diag['neff_dir_pred_r0'] = pred_r0
    res.neff_dir_pred = pred
    if why is not None:
        say('N_eff prediction skipped: ' + why)

    # summaries and the predicted-vs-realized check (flag above NEFF_PRED_TOL)
    def med(a):
        return _neff.summarize(a)

    sd, sn, sp_, st_ = med(res.neff_dir), med(res.neff_ntc), med(res.neff_pop), med(res.neff_dir_tan)
    sprd = med(pred)
    diag.update(neff_dir_median=sd['median'], neff_dir_harmonic=sd['harmonic_mean'],
                neff_ntc_median=sn['median'], neff_ntc_harmonic=sn['harmonic_mean'],
                neff_pop_median=sp_['median'], neff_pop_harmonic=sp_['harmonic_mean'],
                neff_dir_tan_median=st_['median'], neff_dir_tan_harmonic=st_['harmonic_mean'],
                neff_dir_pred=sprd['median'], n_snps=sd['n_snps'] or sp_['n_snps'])
    if design == 'population':
        say('N_eff (trio units) population %s (median over %d SNPs; harmonic mean %s); per '
            'individual %.3g' % (_neff._fmt(sp_['median']), sp_['n_snps'],
                                 _neff._fmt(sp_['harmonic_mean']), sp_['median'] / max(res.n, 1)))
    else:
        line = _neff.log_line({'delta': sd['median'], 'alpha': sn['median'], 'beta': sp_['median'],
                               'N': res.n},
                              pred=sprd['median'] if np.isfinite(sprd['median']) else None)
        say(line + ' (medians over %d SNPs; harmonic mean direct %s; Tan et al.\'s unit direct %s)'
            % (sd['n_snps'], _neff._fmt(sd['harmonic_mean']), _neff._fmt(st_['median'])))
    if np.isfinite(sprd['median']):
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = res.neff_dir / pred
        sr = med(ratio)
        hr = sd['harmonic_mean'] / sprd['harmonic_mean'] if sprd['harmonic_mean'] > 0 else math.nan
        flag = bool(np.isfinite(sr['median']) and abs(sr['median'] - 1.0) > NEFF_PRED_TOL)
        diag.update(pred_ratio_median=sr['median'], pred_ratio_harmonic=hr, pred_flag=flag)
        msg = ('N_eff check, realized (from the SE) / predicted (from theta_perp at r = %.3g): median '
               '%.3f over %d SNPs, ratio of harmonic means %.3f; design value at r = 0: %s'
               % (r, sr['median'], sr['n_snps'], hr, _neff._fmt(pred_r0)))
        if flag:
            msg += ('. FLAG: off by more than %g%%: the imputation carries less (or more) than its '
                    'theta_perp reports (miscalibration), or the model departs from the '
                    'prediction (structure, inbreeding or assortative mating; covariates '
                    'absorbing genotype variance)' % (100 * NEFF_PRED_TOL))
        say(msg)
    res.diagnostics['neff'] = diag


# --------------------------------------------------------------------------
# inputs from other stages
# --------------------------------------------------------------------------
class _TargetArray(object):
    """Lazy (n_rows, m) view of per-target parental values stored SNP-major as (m, t).

    Streams only the requested SNP block on demand inside `fgwas.fit`, avoiding a dense
    (n_rows, m) float32 expansion.  `values_mt` may be a float array (including a memmap),
    a uint16 fixed-point array (value * 65534 / 4, 65535 = NaN), or an object with `shape`
    and `block(cols)` returning (len(cols), t) float32; `target_of` is an (n_rows,) integer
    array with -1 for rows that have no target (decoded as NaN)."""
    _U16_SCALE = 65534.0 / 4.0
    _U16_MISSING = 65535
    ndim = 2
    dtype = np.dtype(np.float32)

    def __init__(self, values_mt, target_of):
        self.values_mt = values_mt
        tof = np.asarray(target_of)
        if tof.ndim != 1 or tof.dtype.kind not in 'iu':
            raise ValueError('target_of must be an (n,) integer array')
        self.target_of = np.ascontiguousarray(tof, dtype=np.int64)
        shape = getattr(values_mt, 'shape', None)
        if shape is None or len(shape) != 2:
            raise ValueError('values_mt must be an (m, t) array')
        self.n = int(self.target_of.size)
        self.m = int(shape[0])
        self.t = int(shape[1])
        if self.target_of.size and self.target_of.max() >= self.t:
            raise ValueError('target_of has a column beyond the %d target(s)' % self.t)
        if not hasattr(values_mt, 'block') and np.asarray(values_mt[:0]).dtype.kind not in 'fu':
            raise ValueError('values_mt must be float or uint16 fixed point')
        self.shape = (self.n, self.m)

    def __len__(self):
        return self.n

    @classmethod
    def _decode_u16(cls, raw):
        out = raw.astype(np.float32) / np.float32(cls._U16_SCALE)
        out[raw == cls._U16_MISSING] = np.nan
        return out

    def _raw_cols(self, cols):
        if hasattr(self.values_mt, 'block'):
            return np.asarray(self.values_mt.block(cols))
        if isinstance(cols, slice):
            return np.asarray(self.values_mt[cols])
        cols = np.asarray(cols, dtype=np.int64)
        if cols.size and np.array_equal(cols, np.arange(cols[0], cols[0] + cols.size)):
            return np.asarray(self.values_mt[cols[0]:cols[0] + cols.size])
        return np.asarray(self.values_mt[cols])

    def block(self, rows, lo, hi, dtype=np.float64):
        """(len(rows), hi - lo) array of `dtype`, NaN where target_of < 0 or missing."""
        tc = self.target_of if rows is None else self.target_of[rows]
        w = int(hi) - int(lo)
        if w <= 0 or tc.size == 0:
            return np.empty((tc.size, max(w, 0)), dtype=dtype)
        valid = tc >= 0
        if not valid.any():
            return np.full((tc.size, w), np.nan, dtype=dtype)
        t_idx = tc[valid]
        cols = np.arange(lo, hi, dtype=np.int64) if hasattr(self.values_mt, 'block') else slice(lo, hi)
        raw = self._raw_cols(cols)
        if raw.dtype == np.uint16:
            if t_idx.size < self.t:
                vals = self._decode_u16(raw[:, t_idx]).T
            else:
                vals = self._decode_u16(raw)[:, t_idx].T
        else:
            vals = raw[:, t_idx].T
        if valid.all():
            return np.array(vals, dtype=dtype, order='C')
        out = np.full((tc.size, w), np.nan, dtype=dtype)
        out[valid] = vals
        return out

    def has_any_finite(self, block_snps=4096):
        """(n,) bool: True for rows whose target has at least one finite value."""
        out = np.zeros(self.n, dtype=bool)
        valid = self.target_of >= 0
        if not valid.any() or self.m == 0:
            return out
        rem = np.unique(self.target_of[valid])
        fin_t = np.zeros(self.t, dtype=bool)
        w = max(1, min(int(block_snps), self.m))
        for lo in range(0, self.m, w):
            if not rem.size:
                break
            hi = min(self.m, lo + w)
            cols = np.arange(lo, hi, dtype=np.int64) if hasattr(self.values_mt, 'block') else slice(lo, hi)
            blk = self._raw_cols(cols)[:, rem]
            if blk.dtype == np.uint16:
                hit = (blk != self._U16_MISSING).any(axis=0)
            else:
                hit = np.isfinite(blk).any(axis=0)
            if hit.any():
                fin_t[rem[hit]] = True
                rem = rem[~hit]
        out[valid] = fin_t[self.target_of[valid]]
        return out

    def copy(self):
        return self.block(None, 0, self.m, dtype=self.dtype)

    def __array__(self, dtype=None, copy=None):
        return self.block(None, 0, self.m, dtype=self.dtype if dtype is None else dtype)

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            if len(idx) != 2:
                raise IndexError('too many indices for 2-D array')
            r_idx, c_idx = idx
        else:
            r_idx, c_idx = idx, slice(None)
        r_scalar = isinstance(r_idx, (int, np.integer))
        c_scalar = isinstance(c_idx, (int, np.integer))
        tc = np.array([self.target_of[r_idx]], dtype=np.int64) if r_scalar else self.target_of[r_idx]
        if c_scalar:
            c = int(c_idx)
            if c < 0:
                c += self.m
            cols = np.array([c], dtype=np.int64)
        elif isinstance(c_idx, slice):
            start, stop, step = c_idx.indices(self.m)
            cols = slice(start, stop, step) if step == 1 and not hasattr(self.values_mt, 'block') \
                else np.arange(start, stop, step, dtype=np.int64)
        else:
            cols = np.asarray(c_idx)
            if cols.dtype == bool:
                cols = np.flatnonzero(cols)
            else:
                cols = cols.astype(np.int64)
        n_c = (cols.stop - cols.start) if isinstance(cols, slice) else int(cols.size)
        valid = tc >= 0
        out = np.full((tc.size, n_c), np.nan, dtype=self.dtype)
        if valid.any() and n_c > 0:
            t_idx = tc[valid]
            raw = self._raw_cols(cols)
            if raw.dtype == np.uint16:
                vals = (self._decode_u16(raw[:, t_idx]) if t_idx.size < self.t
                        else self._decode_u16(raw)[:, t_idx]).T
            else:
                vals = raw[:, t_idx].T
            out[valid] = vals
        if r_scalar and c_scalar:
            return out[0, 0]
        if r_scalar:
            return out[0]
        if c_scalar:
            return out[:, 0]
        return out


def _as_values_mt(arr):
    """(m, t) SNP-major backing store of a FamImputeResult target array without copying."""
    return arr._s if hasattr(arr, '_s') else arr.T


def parents_from_fam_impute(res, n_rows, *, linear_sources=LINEAR_SOURCES, dense=False):
    """Stage-5 imputed parents (`falconer.fam_impute.FamImputeResult`) as `fit`'s inputs on
    genotype rows 0..n_rows-1 (rows that are not probands get NaN / STATUS_NONE).

    By default (`dense=False`) `par_sum`, `mother` and `father` are lightweight lazy
    (n_rows, m) views backed by `(values_mt, target_of)`, so `fit` streams parental dosages
    one SNP block at a time without expanding compressed targets into dense (n_rows, m)
    float32 arrays; pass `dense=True` to materialize dense float32 ndarrays instead.

    Returns a dict: par_sum (n_rows, m) float32, mother and father (n_rows, m) when the result
    is per parent (else None), parent_status (n_rows, 2) int8 [mother, father] (0 observed, 1
    imputed, -1 none) and related (n_rows,) bool: imputed or observed by a method that is not a
    linear function of the proband alone (`linear_sources`) and with theta_perp > 0 or a
    genotyped parent; theta_perp (n_rows,) float, each proband's target value (NaN for rows
    that are not probands or have nothing imputed), and omega (n_rows, 3) float, its Omega~
    (pp, pm, mm; paternal first; NaN where unknown), for the a-priori N_eff (`neff_dir_pred`).
    Pass the arrays through as `fit(..., **parents)` keyword arguments."""
    rows = np.asarray(res.individuals, dtype=np.int64)
    m = len(res.sites)
    mo = fa = None
    if dense:
        par = np.full((n_rows, m), np.nan, dtype=np.float32)
        par[rows] = np.asarray(res.par_sum, dtype=np.float32)
        if getattr(res, 'target_mother', None) is not None:
            mo = np.full((n_rows, m), np.nan, dtype=np.float32)
            fa = np.full((n_rows, m), np.nan, dtype=np.float32)
            mo[rows] = np.asarray(res.mother, dtype=np.float32)
            fa[rows] = np.asarray(res.father, dtype=np.float32)
    else:
        target_of = np.full(n_rows, -1, dtype=np.int64)
        target_of[rows] = np.asarray(res.target, dtype=np.int64)
        par = _TargetArray(_as_values_mt(res.target_par_sum), target_of)
        if getattr(res, 'target_mother', None) is not None:
            mo = _TargetArray(_as_values_mt(res.target_mother), target_of)
            fa = _TargetArray(_as_values_mt(res.target_father), target_of)
    st = np.full((n_rows, 2), -1, dtype=np.int8)
    st[rows] = np.asarray(res.parent_status, dtype=np.int8)
    src = np.asarray(res.source).astype(str)
    lin = np.zeros(rows.size, dtype=bool)
    for s in linear_sources:
        lin |= (src == s)
    tp = np.asarray(res.theta_perp, dtype=np.float64)[np.asarray(res.target)]
    obs = (np.asarray(res.parent_status) == 0).any(axis=1)
    with np.errstate(invalid='ignore'):
        informative = obs | ~(tp <= 0)
    rel = np.zeros(n_rows, dtype=bool)
    rel[rows] = (src != '') & ~lin & informative
    from .fam_impute._neff_stage import result_omega
    tpr = np.full(n_rows, np.nan)
    tpr[rows] = np.where(src != '', tp, np.nan)
    omr = np.full((n_rows, 3), np.nan)
    omr[rows] = np.where((src != '')[:, None], result_omega(res)[np.asarray(res.target)], np.nan)
    return {'par_sum': par, 'mother': mo, 'father': fa, 'parent_status': st, 'related': rel,
            'theta_perp': tpr, 'omega': omr}


def nt_groups(n_rows, m, *, parent_status=None, sib_pairs=None, ibd_state=None):
    """(n_rows, m) int8 NT-group codes (Guan et al. Table 1) from what is known by family.

    parent_status  (n_rows, 2) [mother, father], 0 = genotyped (observed); None: no parents
    sib_pairs      (P, 2) genotype rows of full-sib pairs (each individual in at most one
                   pair; larger sibships: pass the codes yourself)
    ibd_state      (P, m) IBD state 0 / 1 / 2 of each pair at each SNP

    Rules: two genotyped parents -> BOTH; one genotyped parent -> PATERNAL (father) or
    MATERNAL, and for a sib pair with one genotyped parent BOTH where the pair is IBD0 (all
    four parental alleles seen), else that parent's group (conservative: at IBD1 the shared
    allele's origin decides, which unphased IBD states do not give); a sib pair without
    parents: IBD0 -> BOTH, IBD1 -> ONE, IBD2 -> NONE; anyone else NONE."""
    out = np.zeros((n_rows, m), dtype=np.int8)
    obs = np.zeros((n_rows, 2), dtype=bool)
    if parent_status is not None:
        obs = np.asarray(parent_status) == 0
    one_par = obs.sum(axis=1) == 1
    out[obs.all(axis=1)] = NT_BOTH
    out[one_par & obs[:, 1]] = NT_PATERNAL
    out[one_par & obs[:, 0]] = NT_MATERNAL
    if sib_pairs is not None:
        sp = np.asarray(sib_pairs, dtype=np.int64).reshape(-1, 2)
        st = np.asarray(ibd_state)
        if st.shape != (sp.shape[0], m):
            raise ValueError('ibd_state must be (n_pairs, m) = (%d, %d)' % (sp.shape[0], m))
        for k in (0, 1):
            r = sp[:, k]
            no_par = ~obs[r].any(axis=1)
            one = one_par[r]
            code = np.where(st == 0, NT_BOTH, np.where(st == 1, NT_ONE, NT_NONE)).astype(np.int8)
            out[r[no_par]] = code[no_par]
            if one.any():
                own = out[r[one]]                      # the observed parent's group
                out[r[one]] = np.where(st[one] == 0, NT_BOTH, own).astype(np.int8)
    return out


# --------------------------------------------------------------------------
# variance components
# --------------------------------------------------------------------------
def _group_mean(A, starts):
    size = np.diff(starts)
    gm = np.add.reduceat(A, starts[:-1], axis=0) / (size[:, None] if A.ndim == 2 else size)
    return np.repeat(gm, size, axis=0)


def _whiten(A, lam_row, starts, scale, *, inplace=False):
    """(A - lambda_f mean_f(A)) / scale over the sorted rows (groups contiguous)."""
    if lam_row is None:
        if inplace:
            A /= scale
            return A
        return A / scale
    gm = _group_mean(A, starts)
    gm *= (lam_row[:, None] if A.ndim == 2 else lam_row)
    if inplace:
        A -= gm
        A /= scale
        return A
    out = A - gm
    out /= scale
    return out


def _lambda(sizes, s2s, s2e):
    if s2s <= 0:
        return np.zeros(sizes.size)
    return 1.0 - np.sqrt(s2e / (s2e + sizes * s2s))


def reml_sibship(y, C, starts):
    """REML for y ~ C (C includes the intercept) with V = sigma2_e I + sigma2_s Z Z', rows sorted
    so that each sibship is the contiguous block starts[k]:starts[k+1].  The ratio
    h = sigma2_s / (sigma2_s + sigma2_e) is optimized on [0, 0.999] with the total variance
    profiled out.  Returns {'sigma2_s', 'sigma2_e', 'h', 'loglik'}."""
    from scipy.optimize import minimize_scalar
    y = np.asarray(y, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    # Drop exactly dependent columns once, on the raw design: the whitening is an invertible
    # row transform, so it keeps the same columns independent at every h, and the REML
    # log-determinant then refers to one fixed column set.
    C = C[:, independent_columns(C)]
    sizes = np.diff(starts).astype(np.float64)
    N = y.size

    def nll(h):
        lam = 1.0 - np.sqrt((1.0 - h) / (1.0 - h + sizes * h))
        lr = np.repeat(lam, sizes.astype(np.int64))
        sc = math.sqrt(1.0 - h)
        Ct = _whiten(C, lr, starts, sc)
        yt = _whiten(y, lr, starts, sc)
        Q, R = np.linalg.qr(Ct)
        d = np.abs(np.diag(R))
        p = C.shape[1]
        r = yt - Q @ (Q.T @ yt)
        rss = float(r @ r)
        ldw = float(np.sum((sizes - 1) * math.log(1.0 - h) + np.log(1.0 - h + sizes * h)))
        ll = -0.5 * ((N - p) * math.log(rss / (N - p)) + ldw + 2 * np.sum(np.log(d)))
        return -ll, rss / (N - p)

    if np.all(sizes <= 1):
        f0, s2 = nll(0.0)
        return {'sigma2_s': 0.0, 'sigma2_e': s2, 'h': 0.0, 'loglik': -f0}
    opt = minimize_scalar(lambda h: nll(h)[0], bounds=(0.0, 0.999), method='bounded',
                          options={'xatol': 1e-6})
    h = float(opt.x)
    f0 = nll(0.0)[0]
    if f0 <= opt.fun:
        h = 0.0
    f, s2 = nll(h)
    return {'sigma2_s': h * s2, 'sigma2_e': (1.0 - h) * s2, 'h': h, 'loglik': -f}


# --------------------------------------------------------------------------
# per-SNP regressions
# --------------------------------------------------------------------------
def _solve_batch(S, t):
    """Per SNP solve of the symmetric (w, k, k) systems S with right-hand sides (w, k);
    NaN where S is singular.  Returns (coef (w, k), inverse (w, k, k))."""
    w, k, _ = S.shape
    coef = np.full((w, k), np.nan)
    inv = np.full((w, k, k), np.nan)
    if w == 0:
        return coef, inv
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        if k == 1:
            a = S[:, 0, 0]
            good = np.isfinite(a) & (a > 0)
            if good.any():
                id_ = 1.0 / a[good]
                inv[good, 0, 0] = id_
                coef[good, 0] = t[good, 0] * id_
            return coef, inv
        if k == 2:
            a = S[:, 0, 0]
            b = S[:, 0, 1]
            d = S[:, 1, 1]
            det = a * d - b * b
            good = (a > 0) & (d > 0) & np.isfinite(det) & (det > _DET_TOL * a * d)
            if good.any():
                ag, bg, dg = a[good], b[good], d[good]
                id_ = 1.0 / det[good]
                i00 = dg * id_
                i01 = -bg * id_
                i11 = ag * id_
                inv[good, 0, 0] = i00
                inv[good, 0, 1] = i01
                inv[good, 1, 0] = i01
                inv[good, 1, 1] = i11
                t0, t1 = t[good, 0], t[good, 1]
                coef[good, 0] = i00 * t0 + i01 * t1
                coef[good, 1] = i01 * t0 + i11 * t1
            return coef, inv
        if k == 3:
            a = S[:, 0, 0]
            b = S[:, 0, 1]
            c = S[:, 0, 2]
            d = S[:, 1, 1]
            e = S[:, 1, 2]
            f = S[:, 2, 2]
            c00 = d * f - e * e
            c01 = c * e - b * f
            c02 = b * e - c * d
            det = a * c00 + b * c01 + c * c02
            good = (a > 0) & (d > 0) & (f > 0) & np.isfinite(det) & (det > _DET_TOL * a * d * f)
            if good.any():
                ag, bg, cg = a[good], b[good], c[good]
                dg, eg, fg = d[good], e[good], f[good]
                id_ = 1.0 / det[good]
                i00 = c00[good] * id_
                i01 = c01[good] * id_
                i02 = c02[good] * id_
                i11 = (ag * fg - cg * cg) * id_
                i12 = (bg * cg - ag * eg) * id_
                i22 = (ag * dg - bg * bg) * id_
                inv[good, 0, 0] = i00
                inv[good, 0, 1] = inv[good, 1, 0] = i01
                inv[good, 0, 2] = inv[good, 2, 0] = i02
                inv[good, 1, 1] = i11
                inv[good, 1, 2] = inv[good, 2, 1] = i12
                inv[good, 2, 2] = i22
                t0, t1, t2 = t[good, 0], t[good, 1], t[good, 2]
                coef[good, 0] = i00 * t0 + i01 * t1 + i02 * t2
                coef[good, 1] = i01 * t0 + i11 * t1 + i12 * t2
                coef[good, 2] = i02 * t0 + i12 * t1 + i22 * t2
            return coef, inv
        diag = np.einsum('wii->wi', S)
        det = np.linalg.det(S)
        good = np.all(diag > 0, axis=1) & np.isfinite(det) & \
            (det > _DET_TOL * np.prod(np.where(diag > 0, diag, 1.0), axis=1))
    if good.any():
        Si = np.linalg.inv(S[good])
        inv[good] = Si
        coef[good] = np.einsum('wij,wj->wi', Si, t[good])
    return coef, inv


def _cross(cols, y):
    """Cross-products of the (n, w) columns: S (w, k, k) and t (w, k)."""
    k = len(cols)
    w = cols[0].shape[1]
    S = np.empty((w, k, k))
    t = np.empty((w, k))
    for a in range(k):
        t[:, a] = y @ cols[a]
        for b in range(a, k):
            S[:, a, b] = S[:, b, a] = np.einsum('ij,ij->j', cols[a], cols[b])
    return S, t


def _cross_within(cols, y, mask, Cg, rcond=1e-10):
    """`_cross` of one NT group with the group's own covariate effects: the (n, w) columns and
    y regressed within the (n, w) row mask on [cols, Cg] (Cg (n, c) the whitened covariates,
    intercept included), returned as the Schur complement over Cg, S (w, k, k) and t (w, k),
    so that `_solve_batch` gives the columns' coefficients and their block of the inverse.
    Covariates dependent within a group (e.g. constant there) are handled by the
    pseudo-inverse of the covariate block."""
    Mf = mask.astype(np.float64)
    Z = [z * Mf for z in cols]
    k, c = len(Z), Cg.shape[1]
    w = Mf.shape[1]
    S = np.empty((w, k, k))
    t = np.empty((w, k))
    for a in range(k):
        t[:, a] = y @ Z[a]
        for b in range(a, k):
            S[:, a, b] = S[:, b, a] = np.einsum('ij,ij->j', Z[a], Z[b])
    ia, ib = np.triu_indices(c)
    Scc = np.empty((w, c, c))
    v = (Cg[:, ia] * Cg[:, ib]).T @ Mf                   # (c (c + 1) / 2, w)
    Scc[:, ia, ib] = v.T
    Scc[:, ib, ia] = v.T
    Szc = np.stack([Cg.T @ z for z in Z], axis=1).T      # (w, k, c)
    tc = ((Cg * y[:, None]).T @ Mf).T                    # (w, c)
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        P = np.linalg.pinv(Scc, rcond=rcond, hermitian=True)
        SzcP = np.einsum('wkc,wcd->wkd', Szc, P)
        S -= np.einsum('wkd,wld->wkl', SzcP, Szc)
        t -= np.einsum('wkd,wd->wk', SzcP, tc)
    return S, t


# --------------------------------------------------------------------------
# the entry point
# --------------------------------------------------------------------------
def _parent_input(a, name, n, m):
    if a is None:
        return None
    if isinstance(a, _TargetArray):
        if a.shape != (n, m):
            raise ValueError('%s must have shape (%d, %d), got %s' % (name, n, m, a.shape))
        return a
    if isinstance(a, tuple) and len(a) == 2 and np.ndim(a[1]) == 1:
        ta = _TargetArray(a[0], a[1])
        if ta.shape != (n, m):
            raise ValueError('%s=(values_mt, target_of) must have shape (%d, %d), got %s'
                             % (name, n, m, ta.shape))
        return ta
    if a.ndim != 2 or a.shape != (n, m):
        raise ValueError('%s must be an (n, m) = (%d, %d) array of dosages, got %s'
                         % (name, n, m, np.shape(a)))
    return a


def _read_parent_block(src, rows, lo, hi):
    """Fresh (len(rows), hi - lo) float64 block of parental values."""
    if isinstance(src, _TargetArray):
        return src.block(rows, lo, hi, dtype=np.float64)
    return np.asarray(src[rows, lo:hi], dtype=np.float64)


def _has_finite_rows(src):
    if isinstance(src, _TargetArray):
        return src.has_any_finite()
    return np.isfinite(src).any(axis=1)


def _decode(src, rows, lo, hi):
    """Fresh (len(rows), hi - lo) float64 dosages, NaN where missing."""
    if src.packed is not None:
        g = _LUT[src.packed[lo:hi]].reshape(hi - lo, -1)[:, :src.n]
        g = g.T if rows is None else g[:, rows].T
        return np.ascontiguousarray(g, dtype=np.float64)
    if rows is None:
        g = np.array(src.dense[:, lo:hi], dtype=np.float64)
    else:
        g = np.asarray(src.dense[rows, lo:hi], dtype=np.float64)
    bad = ~(g >= 0)
    if bad.any():
        g[bad] = np.nan
    return g


def fit(geno, y, X=None, *, design='unified', mother=None, father=None, par_sum=None,
        parent_status=None, related=None, family=None, nt_group=None, transmitted=None,
        freq=None, parsum=True, varcomp=None, covariate_names=None, block_snps=None, neff=None,
        theta_perp=None, omega=None, log=None):
    """Family-based GWAS of one phenotype (see the module docstring for the designs, the model
    and the conventions).  Returns an FGWASResult.

    geno        (n, m) dosages (NaN or negative = missing), a falconer.geno.Bed or
                (packed, n): the individuals' own genotypes
    y           (n,) phenotype, NaN = missing;  X  (n, c) covariates or None (intercept implied)
    design      one of DESIGNS
    mother, father
                (n, m) parental dosages per individual (observed or imputed, 0..2), NaN where
                none (Model 2, nt's parent groups); or
    par_sum     (n, m) parental sums (0..4), NaN where none (Model 1 only)
    parent_status  (n, 2) int [mother, father]: 0 observed, 1 imputed, -1 none (default:
                observed where the row has any finite value)
    related     (n,) bool: rows whose parental values are not linear in the individual's own
                genotype (default: rows with any parental value); 'young' uses these
    family      (n,) sibship labels (integers, -1 = none; or strings, '' = none): the sibship
                variance component, sib_difference, robust's ONE group
    nt_group    (n, m) int NT_* codes (nt, robust; see `nt_groups`)
    transmitted (n, m) allele (0 / 1) the observed parent transmitted (robust's PATERNAL and
                MATERNAL groups)
    freq        (m,) frequency for the linear imputation, or a uniform fam_impute MeanModel;
                default the in-sample frequency over all genotype rows
    parsum      Model 1 (True) or Model 2 (False)
    varcomp     'sibship' (REML; the default with `family`), 'ols' (the default without) or
                (sigma2_s, sigma2_e)
    neff        callable(result) -> (m,) for `result.neff` (default trio_equivalent_neff)
    theta_perp  (n,) or (n, m) theta_perp of each row's parental values (NaN: from the parent
                status, see the module docstring), for the a-priori `neff_dir_pred`
    omega       (n, 3) or (n, 2, 2) Omega~ per row (paternal first), for `neff_dir_pred` under
                Model 2 (NaN rows: from the parent status)
    block_snps  SNPs per block (default: about 128 MB of working arrays)
    log         callable for progress lines (all lines also go to result.messages)"""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    if design not in DESIGNS:
        raise ValueError('design must be one of %s, got %r' % (DESIGNS, design))
    src = _Source(geno)
    n_all, m = src.n, src.m
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if y.shape != (n_all,):
        raise ValueError('y must have one value per genotype row (%d)' % n_all)
    if X is None:
        X = np.zeros((n_all, 0))
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[0] != n_all:
        raise ValueError('X must have one row per genotype row (%d)' % n_all)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)

    # family labels: sibships
    fam_code = np.full(n_all, -1, dtype=np.int64)
    if family is not None:
        lab, labelled = _labels(family, n_all)
        if labelled.any():
            _, inv = np.unique(lab[labelled], return_inverse=True)
            fam_code[labelled] = inv.reshape(-1)
    n_fam = int(fam_code.max()) + 1 if (fam_code >= 0).any() else 0
    fam_size_all = np.bincount(fam_code[fam_code >= 0], minlength=n_fam) if n_fam else np.zeros(0)

    # parental inputs
    per_parent = mother is not None or father is not None
    if per_parent and par_sum is not None:
        raise ValueError('give mother and father, or par_sum, not both')
    if per_parent and (mother is None or father is None):
        raise ValueError('mother and father go together')
    mo = _parent_input(mother, 'mother', n_all, m)
    fa = _parent_input(father, 'father', n_all, m)
    ps = _parent_input(par_sum, 'par_sum', n_all, m)
    needs_par = design in ('trio', 'young', 'unified', 'nt', 'robust')
    if needs_par and design != 'unified' and not (per_parent or ps is not None):
        raise ValueError("design %r needs mother/father or par_sum" % design)
    if not parsum and not per_parent and design in ('trio', 'young', 'unified'):
        raise ValueError('Model 2 (parsum=False) needs mother and father')
    if parent_status is None:
        st = np.full((n_all, 2), -1, dtype=np.int8)
        if per_parent:
            st[_has_finite_rows(mo), 0] = 0
            st[_has_finite_rows(fa), 1] = 0
        elif ps is not None:
            st[_has_finite_rows(ps)] = 0
    else:
        st = np.asarray(parent_status, dtype=np.int8)
        if st.shape != (n_all, 2):
            raise ValueError('parent_status must be (n, 2)')
    tp_in = om_in = None
    if theta_perp is not None:
        tp_in = np.asarray(theta_perp, dtype=np.float64)
        if tp_in.shape not in ((n_all,), (n_all, m)):
            raise ValueError('theta_perp must be (n,) or (n, m) = (%d, %d), got %s'
                             % (n_all, m, tp_in.shape))
    if omega is not None:
        om_in = np.asarray(omega, dtype=np.float64)
        if om_in.shape == (n_all, 2, 2):
            om_in = np.stack([om_in[:, 0, 0], om_in[:, 0, 1], om_in[:, 1, 1]], axis=1)
        if om_in.shape != (n_all, 3):
            raise ValueError('omega must be (n, 3) or (n, 2, 2), got %s' % (om_in.shape,))
    if related is None:
        rel = (st >= 0).all(axis=1)
    else:
        rel = np.asarray(related, dtype=bool).reshape(-1)
        if rel.shape != (n_all,):
            raise ValueError('related must have one entry per genotype row')

    # the rows of the design
    if design == 'sib_difference':
        if family is None:
            raise ValueError("design='sib_difference' needs family= labels")
        has_sib = np.zeros(n_all, dtype=bool)
        lb = fam_code >= 0
        has_sib[lb] = fam_size_all[fam_code[lb]] >= 2
        use = ok & has_sib
    elif design == 'trio':
        use = ok & (st == 0).all(axis=1)
    elif design == 'young':
        use = ok & rel & (st >= 0).all(axis=1)
    elif design in ('nt', 'robust'):
        if nt_group is None:
            raise ValueError("design=%r needs nt_group= codes (see nt_groups)" % design)
        ntg = np.asarray(nt_group)
        if ntg.shape != (n_all, m):
            raise ValueError('nt_group must be (n, m)')
        if design == 'robust':
            if family is None and (ntg == NT_ONE).any():
                raise ValueError("robust's ONE group needs family= labels (the sibship mean)")
            if transmitted is None and ((ntg == NT_PATERNAL) | (ntg == NT_MATERNAL)).any():
                raise ValueError("robust's PATERNAL / MATERNAL groups need transmitted=")
        if design == 'nt' and (per_parent is False and ps is None):
            raise ValueError("design='nt' needs parental values")
        use = ok & (ntg != NT_NONE).any(axis=1)
    else:
        use = ok
    rows = np.flatnonzero(use)
    n = rows.size
    if n < 3:
        raise ValueError('fewer than 3 individuals to analyse')

    # GLS groups: sibships among the analysed rows (unlabelled rows alone)
    gid = np.where(fam_code[rows] >= 0, fam_code[rows], n_fam + np.arange(n))
    order = np.argsort(gid, kind='stable')
    rows, gid = rows[order], gid[order]
    starts = np.r_[0, np.flatnonzero(np.diff(gid)) + 1, n].astype(np.int64)
    sizes = np.diff(starts)
    n_sib = int(np.sum(sizes >= 2))

    C = np.column_stack([np.ones(n), X[rows]])
    if varcomp is None:
        varcomp = 'sibship' if family is not None else 'ols'
    if isinstance(varcomp, str):
        if varcomp == 'sibship':
            vc = reml_sibship(y[rows], C, starts)
            vc['method'] = 'reml_sibship'
        elif varcomp == 'ols':
            vc = reml_sibship(y[rows], C, np.arange(n + 1))
            vc = {'sigma2_s': 0.0, 'sigma2_e': vc['sigma2_e'], 'h': 0.0, 'method': 'ols'}
        else:
            raise ValueError("varcomp must be 'sibship', 'ols' or (sigma2_s, sigma2_e)")
    else:
        s2s, s2e = (float(v) for v in varcomp)
        vc = {'sigma2_s': s2s, 'sigma2_e': s2e,
              'h': s2s / (s2s + s2e) if s2s + s2e > 0 else 0.0, 'method': 'given'}
    say('variance components (%s): sigma2_s = %.4g, sigma2_e = %.4g'
        % (vc['method'], vc['sigma2_s'], vc['sigma2_e']))
    lam_row = (np.repeat(_lambda(sizes.astype(np.float64), vc['sigma2_s'], vc['sigma2_e']), sizes)
               if vc['sigma2_s'] > 0 else None)
    sc = math.sqrt(vc['sigma2_e'])
    Ct = _whiten(C, lam_row, starts, sc)
    Q, _, keep = orthonormal_basis(Ct, 1e-10)
    if (~keep).any():
        say('dropped %d covariate(s) linearly dependent on the others' % int((~keep).sum()))
    Q = np.ascontiguousarray(Q)
    Cg = np.ascontiguousarray(Ct[:, keep])  # whitened covariates (each NT group's own effects)
    yt = _whiten(y[rows], lam_row, starts, sc)
    yt -= Q @ (Q.T @ yt)

    # frequency of the linear imputation (uaf_pop's: falconer.grm.allele_freq over all rows)
    f_imp = None
    if needs_par:
        if freq is None:
            from .grm import allele_freq
            f_imp = allele_freq(geno)[0]
        else:
            f_imp = np.asarray(getattr(freq, 'freq', freq), dtype=np.float64).reshape(-1)
            if getattr(freq, 'uniform', True) is False:
                raise ValueError('freq: only a uniform mean model (pop, given) is supported; '
                                 'pass a PC-mean imputation as parental values instead')
            if f_imp.size != m:
                raise ValueError('freq must have one entry per SNP (%d)' % m)

    # sibling means: over all genotype rows of the sibship (phenotyped or not)
    need_sib = design == 'sib_difference' or (design == 'robust' and (ntg == NT_ONE).any())
    if need_sib:
        import scipy.sparse as sp
        lb = np.flatnonzero(fam_code >= 0)
        Sm = sp.csr_matrix((np.ones(lb.size), (fam_code[lb], lb)), shape=(n_fam, n_all))
        inv_size = 1.0 / np.maximum(fam_size_all, 1)

    trio_like = design in ('trio', 'young', 'unified')
    k = 1 if design == 'population' else (2 if design == 'sib_difference' or parsum else 3)
    if trio_like or design in ('population', 'sib_difference'):
        names = ['direct'] if design != 'population' else ['population']
        if design == 'sib_difference':
            names.append('sib_mean')
        elif trio_like:
            names += ['parental_sum'] if parsum else ['paternal', 'maternal']
    else:
        names = None
    n_arr = 8
    w = int(block_snps) if block_snps else int(max(16, min(4096, _BLOCK_BYTES // (8 * n_arr * max(n_all, 1)))))
    w = max(1, min(w, m))
    beta = np.full(m, np.nan)
    se = np.full(m, np.nan)
    fq = np.full(m, np.nan)
    coef = cov = nbg = None
    if names is not None:
        coef = np.full((m, k), np.nan)
        cov = np.full((m, k, k), np.nan)
    else:
        nbg = np.zeros((m, 4), dtype=np.int64)
    decode_all = need_sib
    # guard (module docstring, "Structure and the unified estimator"): linear rows given with a
    # per-individual mean (uaf_pc) and no covariates
    lin_rows = None
    if design == 'unified' and X.shape[1] == 0 and (per_parent or ps is not None):
        lin_rows = np.flatnonzero(~rel[rows])
    n_varying = 0
    for lo in range(0, m, w):
        hi = min(m, lo + w)
        G = _decode(src, None if decode_all else rows, lo, hi)
        Gu = G[rows] if decode_all else G
        with np.errstate(invalid='ignore'):
            mu = np.nanmean(Gu, axis=0)
        fq[lo:hi] = mu / 2.0
        if decode_all:
            miss = np.isnan(G)
            if miss.any():
                G[miss] = np.take(mu, np.nonzero(miss)[1])
            Gu = G[rows]
        else:
            miss = np.isnan(Gu)
            if miss.any():
                Gu[miss] = np.take(mu, np.nonzero(miss)[1])
        if need_sib:
            gbar = np.asarray(Sm @ G) * inv_size[:, None]
            gsib = np.where(fam_code[rows][:, None] >= 0, gbar[np.maximum(fam_code[rows], 0)], Gu)

        filled = {}                     # per parent: the cells par_cols filled linearly

        def par_cols(*, sum_only=False, capture_lin=False):
            """parental regressors of the analysed rows, NaN cells filled with g/2 + f."""
            fill = Gu * 0.5
            fill += f_imp[lo:hi]
            D_lin = None
            if per_parent:
                P = _read_parent_block(fa, rows, lo, hi)
                M = _read_parent_block(mo, rows, lo, hi)
                if capture_lin:
                    D_lin = M[lin_rows] + P[lin_rows]
                bad_p = ~np.isfinite(P)
                if bad_p.any():
                    P[bad_p] = fill[bad_p]
                bad_m = ~np.isfinite(M)
                if bad_m.any():
                    M[bad_m] = fill[bad_m]
                filled['P'], filled['M'] = bad_p, bad_m
                if sum_only:
                    P += M
                    return None, None, P, D_lin
                return P, M, P + M, D_lin
            if ps is not None:
                S = _read_parent_block(ps, rows, lo, hi)
                if capture_lin:
                    D_lin = S[lin_rows].copy()
                bad_s = ~np.isfinite(S)
                if bad_s.any():
                    fill *= 2.0
                    S[bad_s] = fill[bad_s]
            else:
                fill *= 2.0
                S = fill
            return None, None, S, D_lin

        def prep(A):
            A = _whiten(A, lam_row, starts, sc, inplace=True)
            A -= Q @ (Q.T @ A)
            return A

        if names is not None:
            if design == 'population':
                cols = [Gu]
            elif design == 'sib_difference':
                cols = [Gu, gsib]
            else:
                want_lin = lin_rows is not None and lin_rows.size > 1
                P, M, S, D = par_cols(sum_only=bool(parsum), capture_lin=want_lin)
                cols = [Gu, S] if parsum else [Gu, P, M]
                if want_lin and D is not None:
                    D -= Gu[lin_rows]
                    with np.errstate(invalid='ignore'), warnings.catch_warnings():
                        warnings.simplefilter('ignore', RuntimeWarning)
                        sd = np.nanstd(D, axis=0)
                    n_varying += int(np.sum(sd > 1e-3))
            cols = [prep(c) for c in cols]
            S_, t_ = _cross(cols, yt)
            cf, iv = _solve_batch(S_, t_)
            coef[lo:hi], cov[lo:hi] = cf, iv
            beta[lo:hi] = cf[:, 0]
            se[lo:hi] = np.sqrt(iv[:, 0, 0])
            continue
        # nt / robust: one regression per group, then the meta-analysis
        grp = np.asarray(ntg[rows, lo:hi])
        P, M, S, _ = par_cols() if (per_parent or ps is not None) else (None, None, None, None)
        g_w = prep(Gu)
        cache = {}

        def wc(key, A):
            if key not in cache:
                cache[key] = prep(A)
            return cache[key]

        num = np.zeros(hi - lo)
        den = np.zeros(hi - lo)
        for q, gname in zip((NT_BOTH, NT_ONE, NT_PATERNAL, NT_MATERNAL), _GROUP_NAMES):
            mask = grp == q
            cnt = mask.sum(axis=0)
            nbg[lo:hi, q - 1] = cnt
            if not cnt.any():
                continue
            if q == NT_BOTH or (q == NT_ONE and design == 'nt'):
                cols = [g_w, wc('S', S)]
            elif q == NT_ONE:
                cols = [g_w, wc('sib', gsib)]
            elif design == 'nt':
                cols = [g_w, wc('P', P), wc('M', M)] if per_parent else [g_w, wc('S', S)]
            else:
                t = np.array(transmitted[rows, lo:hi], dtype=np.float64)
                t = np.where(np.isfinite(t), t, 0.0)
                cols = [wc('t', t), wc('P', P) if q == NT_PATERNAL else wc('M', M)] if per_parent \
                    else None
                if cols is None:
                    raise ValueError("robust's parent groups need mother= and father=")
            S_, t_ = _cross_within(cols, yt, mask, Cg)
            cf, iv = _solve_batch(S_, t_)
            v = iv[:, 0, 0]
            kq = np.full(hi - lo, len(cols))
            if design == 'nt' and per_parent and q in (NT_PATERNAL, NT_MATERNAL):
                # where the unobserved parent's column is the linear fill g/2 + f in every row of
                # the group (collinear with g and the intercept), fit the observed parent alone
                obs = 'M' if q == NT_PATERNAL else 'P'
                lin = ~((~filled[obs]) & mask).any(axis=0)
                if lin.any():
                    keep_c = [g_w, wc('P', P) if q == NT_PATERNAL else wc('M', M)]
                    S2, t2 = _cross_within([c[:, lin] for c in keep_c], yt, mask[:, lin], Cg)
                    cf2, iv2 = _solve_batch(S2, t2)
                    cf[lin, 0], v[lin] = cf2[:, 0], iv2[:, 0, 0]
                    kq[lin] = 2
            good = np.isfinite(cf[:, 0]) & np.isfinite(v) & (v > 0) & (cnt >= kq + 1 + Cg.shape[1])
            num[good] += cf[good, 0] / v[good]
            den[good] += 1.0 / v[good]
        with np.errstate(divide='ignore', invalid='ignore'):
            beta[lo:hi] = np.where(den > 0, num / den, np.nan)
            se[lo:hi] = np.where(den > 0, 1.0 / np.sqrt(den), np.nan)

    if n_varying:
        msg = ('unified: at %d of %d SNPs the given parental values of the linear rows (related '
               'False) minus g vary across individuals (a per-individual mean such as uaf_pc) and '
               'no covariates were given; the direct effect absorbs ancestry differences. Pass the '
               'PCs as covariates (fgwas module docstring).' % (n_varying, m))
        say('WARNING: ' + msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    from scipy.special import ndtr
    with np.errstate(divide='ignore', invalid='ignore'):
        z = beta / se
    p = 2.0 * ndtr(-np.abs(z))
    extra = {}
    if trio_like:
        if parsum:
            extra['alpha'] = coef[:, 1]
            extra['se_alpha'] = np.sqrt(cov[:, 1, 1])
            a = np.array([1.0, 1.0])
        else:
            extra['alpha_paternal'], extra['alpha_maternal'] = coef[:, 1], coef[:, 2]
            extra['se_alpha_paternal'] = np.sqrt(cov[:, 1, 1])
            extra['se_alpha_maternal'] = np.sqrt(cov[:, 2, 2])
            a = np.array([1.0, 0.5, 0.5])
        extra['beta_population'] = coef @ a
        extra['se_population'] = np.sqrt(np.einsum('i,wij,j->w', a, cov, a))
    res = FGWASResult(design=design, parsum=bool(parsum), n=int(n), n_sibships=n_sib, varcomp=vc,
                      beta=beta, se=se, z=z, p=p, freq=fq, coef=coef, cov=cov, coef_names=names,
                      freq_impute=f_imp, n_by_group=nbg, individuals=np.sort(rows),
                      messages=msgs, **extra,
                      diagnostics=dict(n_snps=int(m), block_snps=int(w),
                                       n_snps_undefined=int(np.sum(~np.isfinite(beta)))))
    res.neff = (neff or trio_equivalent_neff)(res)
    say('family GWAS (%s%s): %d individuals, %d sibships of 2+, %d SNPs'
        % (design, '' if design in ('population', 'sib_difference', 'nt', 'robust') else
           (', Model 1' if parsum else ', Model 2'), n, n_sib, m))
    _neff_columns(res, starts=starts, sizes=sizes, st_rows=st[rows],
                  tp_rows=None if tp_in is None else tp_in[rows],
                  om_rows=None if om_in is None else om_in[rows], per_parent=per_parent,
                  y_rows=y[rows], say=say, rel_rows=rel[rows])
    if nbg is not None:
        tot = nbg.mean(axis=0)
        say('mean individuals per SNP by NT group: ' +
            ', '.join('%s %.0f' % (g, v) for g, v in zip(_GROUP_NAMES, tot)))
    res.timing = dict(total=time.time() - t_start)
    return res
