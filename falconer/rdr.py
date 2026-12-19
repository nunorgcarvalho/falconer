r"""RDR fits that return the variance explained by PCs to the non-direct total.

    from falconer import grm, rdr
    G = grm.rdr(geno, parental_sum=S)                    # R_oo, R_pp, R_op (a GRMSet)
    res = rdr.fit(G, y, pcs)                             # REML, PCs as fixed effects
    res.v_direct, res.v_nondirect, res.pc_var            # -> RDRResult
    res = rdr.fit(G, y, pcs, method='he')                # Haseman-Elston
    res = rdr.fit(G, y, pcs, pc_effect='random')         # PCs as a fourth variance component
    res = rdr.fit_streaming(bed, y, pcs, mother=mo, father=fa)   # randomized HE from genotypes,
    res = rdr.fit_streaming(geno, y, pcs, parental_sum=S)        #   no n x n matrix (rdr_stream)
    ppc = rdr.parental_pcs(pca_res, S)                   # mid-parent PCs from (imputed) parents
    res = rdr.fit(G, y, ppc, direct_pcs=pcs)             # parental PCs + the probands' own:
    res.pc_direct                                        #   direct signal along the PCs
    wf = rdr.pc_within_family_units(fam, rows, exact, fit_rows=ppcs)   # opt-in: direct PC effects
    res = rdr.fit(G, y, ppc, direct_pcs=pcs, pc_within_family=wf)     #   from exact within-family
                                                                    #   variation only (within_n)

Why
---
Relatedness disequilibrium regression (RDR; Young et al. 2018) fits
$\mathrm{Cov}(y) = v_o R_{oo} + v_p R_{pp} + v_{op} R_{op} + v_e I$, where $v_{op}$ (the
coefficient on $R_{op}$) is $2\,\mathrm{Cov}(g_o, g_{par})$.  The parental components $v_p$ and
$v_{op}$ are by design a catch-all for everything that is not a direct genetic effect: indirect
(nurture) effects, and population stratification too.  Stratification there is not a bias; what
must not happen is stratification leaking into the direct component $v_o$.

Without PCs, an environment that follows ancestry does land in $v_p$, but at the wrong scale:
$v_p$ is a coefficient on $R_{pp}$, whose between-ancestry signal is small (of the order of
$2F_{ST}$), so the coefficient that matches the environment's covariance implies a variance many
times the environment's (BEN-2: +0.59 in $v_p$ for an environmental variance of 0.05).  With PCs
as fixed effects the variance components are estimated on the part of the phenotype orthogonal to
the PCs, and the variance along the PCs is lost.  This module adds it back:

$$v_{\rm nondirect} = v_p + v_{op} + \widehat{\mathrm{Var}}(X_{PC}\beta),\qquad v_{\rm direct} = v_o .$$

The PC variance (`pc_var`)
--------------------------
With $C$ the PC columns centered over the individuals used, $S = C'C/n$ and $\hat\beta$ the
fitted PC effects,

$$\texttt{pc\_var} = \hat\beta' S \hat\beta - \mathrm{tr}\big(S\,\widehat{\mathrm{Cov}}(\hat\beta)\big),
\qquad \texttt{pc\_var\_raw} = \hat\beta' S \hat\beta .$$

`pc_var_raw` is the sample variance of the fitted values $C\hat\beta$.  It is not the quantity
to add: the genetic components are coefficients on the full matrices, so they already account for
the genetic variance that lies along the PCs (under structure the top eigenvectors of $R_{oo}$
are the PCs), and the raw value counts that part twice.  `pc_var` subtracts the variance the fitted
mixed model itself predicts along the PCs, through the mixed-model covariance of $\hat\beta$:

* REML (`method='reml'`): $\hat\beta$ is the GLS estimate and $\widehat{\mathrm{Cov}}(\hat\beta)
  = (X'\hat V^{-1}X)^{-1}$, both as `falconer.greml.fit` returns them (`beta`, `beta_cov`);
* Haseman-Elston (`method='he'`): $\hat\beta$ is the OLS estimate (HE projects the covariates out
  by least squares) and $\widehat{\mathrm{Cov}}(\hat\beta) = (A'A)^{-1}A'\hat VA(A'A)^{-1}$, with
  $A$ all fixed-effect columns and $\hat V = \sum_k \hat v_k K_k + \hat v_e I$ at the HE
  estimates.  Without other covariates this is exactly
  $(y'H_cy - \mathrm{tr}(H_c\hat V))/n$, $H_c$ the projection on the centered PCs.

So `pc_var` estimates the variance along the PCs beyond what the genetic components predict there:
an environment that follows ancestry, or genetic differentiation beyond what the relationship
matrices predict (for example under selection).  It is unbiased for the variance of the true
$C\beta$ when the model holds, and can be negative by sampling error.  On BEN-2's two-deme
population with the true parents (exact expected HE) it is 0.000 without stratification and
0.047 with an ancestry environment of variance 0.05, where `pc_var_raw` is 0.096 and 0.143.

**Caveat.**  Direct genetic effects aligned with the PCs beyond what $R_{oo}$ predicts are counted
as non-direct.  Under drift alone the relationship matrices predict them, and none are counted
twice.  Adjusting for PCs of the *parents* (e.g. computed from imputed parental genotypes) instead
of the probands' own targets this more narrowly; `pcs` takes any fixed-effect PC matrix.

Parental PCs, and the direct signal along the PCs (`direct_pcs`)
-----------------------------------------------------------------
`pcs` may be the probands' PCs or their parents' (`parental_pcs`: the parental sum / 2, true or
imputed, projected onto the same components; the mid-parent PCs of Sotoudeh et al. 2026, PNAS,
"Quantifying direct genetic signal captured by principal component adjustment").  A proband's PC
position is the mid-parent's plus a Mendelian segregation term, which is independent of ancestry
and environment given the parents.  So when the probands' own PCs $C$ are fitted next to the
parental PCs $P$ (`direct_pcs=C`, `pcs=P`), their effects $\gamma$ are identified within
families and are direct, as in Sotoudeh et al.'s within-family PC models.  The PC variance then splits with
$\hat\beta = (\hat\alpha, \hat\gamma)$, $S$ the covariance of the centered columns $[P, C]$ and
$S_C$ its $C$ block (zero elsewhere):

$$\texttt{pc\_direct} = \hat\gamma'S_{CC}\hat\gamma - \mathrm{tr}(S_C\,\widehat{\mathrm{Cov}}(\hat\beta)),\qquad
\texttt{pc\_var} = \hat\beta'(S - S_C)\hat\beta - \mathrm{tr}((S - S_C)\,\widehat{\mathrm{Cov}}(\hat\beta)),$$

and `v_direct` $= v_o +$ `pc_direct`, `v_nondirect` $= v_p + v_{op} +$ `pc_var`.  The two add up to
the `pc_var` of a fit with all the columns as `pcs`.  `pc_direct` is the variance of the direct
effects along the probands' PCs beyond what $v_oR_{oo}$ predicts there (selection, say); the
cross term between the parental and the probands' parts goes with the non-direct side, as
$v_{op}$ does.  `pc_parental` (the parental PCs alone) and `pc_cross` (the cross term) split
`pc_var`, so that another attribution of the cross term is a relabeling.  Every part has a
standard error, and so does their sum `pc_total`; `pc_split_corr` is the correlation of the
`pc_direct` and `pc_var` estimates.

`pc_direct` scales the within-family effect $\gamma$ by the whole variance of the probands' PCs,
between families included, as $v_o$ scales the direct effects by $R_{oo}$ (the default, the user,
2026-12-08).  Its noise term $\mathrm{tr}(S_C\,\mathrm{Cov}(\hat\gamma))$ is subtracted, so it
is unbiased when that covariance is right, and it can be negative (it is not clipped).  It is
identified from the segregation variance of the probands' PCs alone, so where that is small
(discrete demes; PCs that hardly vary within families) its standard error is large and it is
strongly negatively correlated with `pc_var`: the expected consequence of almost no segregation
along such a PC, while their sum stays precise.

The deviation parametrization shows the same fit another way: with $P$ and $C$ on the same axes
(column $j$ of `direct_pcs` is axis $j$ of `pcs`) and $a = \hat\alpha$, $b = \hat\gamma$,
$aP + bC = (a + b)P + bD$ with $D = C - P$, the segregation term under true parents, nearly
uncorrelated with $P$.  Then `pc_seg_direct` $= b^2\mathrm{Var}(D)$ (the within-family direct
part, a secondary quantity), `pc_seg_parental` $= (a + b)^2\mathrm{Var}(P)$ and `pc_seg_cross`
(the rest, small under Mendel), each trace-corrected and with a standard error; the three add up
to `pc_total`.  They are reported, not used in `v_direct`.  With imputed parents the gap
$D = C - \hat P$ also holds the imputation error, which follows ancestry under a pooled mean:
then $b$ is no longer purely direct (`pc_within_family`, below).  `min_segregation` (off by
default) is a diagnostic: it leaves out the probands' PCs with less than that share of their
variance left after regressing them on the parental PCs (`within_family_share`).

`pc_direct` can be poorly identified as a whole, not just on one axis: with imputed parents most
probands may be lone children whose imputed parental PCs are a function of their own, and then
almost nothing within families identifies the direct PC effect (BEN-2's sparse two-deme cell: SD of
`pc_direct` 1.8 against 0.09 pooled).  `fit` flags it, `diagnostics['pc_direct_identification']`
(`pc_direct_identification`): the noise floor of the standard error of `pc_direct`, its value if the
direct PC effect were zero, exceeds the total variance.  Nothing is changed but a message.

**Fit the PCA without the probands** (decision D-0105).  The segregation argument needs PC
weights that do not depend on the probands' own transmissions, so fit the components on rows
that are neither probands nor descendants of probands, then project the probands and the
parental sums alike (parents and siblings in the fit set are fine).  `proband_pcs(geno, fam,
probands, k)` does this by default (the fit set is `pc_fit_rows`: the unrelated rows less the
probands and their descendants; `exclude_probands=False` keeps the earlier behavior), and
`parental_pcs(result.pca, sums)` scores the parents on the same axes.  A segregation variance
estimated from siblings must likewise use only sibs neither in the fit set nor with a
descendant in it: `segregation_var_sibs(pcs, sibship_labels(fam, rows),
usable=segregation_rows(fam, fit_rows)[rows])`.  A
proband inside the fit set gets an in-sample score, inflated against its projected parents: from
$Ku = \lambda u$ its score is about $1/(1 - K_{ii}/\lambda_k)$ times what the others' fit would
give it, a large factor on the weak PCs near the noise bulk and a tiny one on strong ancestry
PCs.  Its $C - P$ then holds a part proportional to $P$ and is no longer the segregation term.
In simulations (two demes, half the probands in an unrelated fit set) Var(C - P) along the weak
PCs was 1.7 times its Mendelian value with corr(P, C - P) about 0.5; with a fit set without
probands, 1.0 and 0.  The same holds for siblings when Var(C_1 - C_2)/2 is used as the
segregation variance.  Scaling the in-sample scores by $1 - K_{ii}/\lambda_k$ overcorrects and is
not a fix.

Within-family PC effects (`pc_within_family`: the within_n estimator; opt-in)
-------------------------------------------------------------------------
With imputed parents, $C - \hat P = (C - P) + e$ holds the imputation error $e = P - \hat P$
as well as the segregation term, and $e$ follows ancestry when the imputation's mean model
misses some of it (pooled allele frequencies under structure; `best_pc` in sparse pedigrees).
Then $\gamma$ picks up part of an environment that follows ancestry and calls it direct.  With
PC-aware imputation that leak is about zero in the benchmarks, so nothing is corrected by default
(decision D-0111).  `pc_within_family=pc_within_family_units(...)` instead identifies the direct PC
effects from *exact* within-family variation only.  Per proband, with $C$ its own PCs
(`direct_pcs`) and $\hat P$ its parental PCs (`pcs`, paired axis by axis):

* $D_w = C - \hat P$ if its parents' PCs are exact (both parents genotyped; $\tau^2 = 0$);
* $D_w = C - \bar C_s$ (the mean over its sibship) if it is in a sibship of at least two such
  probands (same two parents, neither parent exact): sibs share $P$, so this is $D - \bar D_s$;
* $D_w = 0$ otherwise;

and $N = C - \hat P - D_w$, a nuisance column.  The fit is on $[\hat P, D_w, N]$ (with any
`X`), so that together the columns still span $[\hat P, C]$ and absorb the probands' ancestry;
$N$'s coefficients are discarded.  The direct PC effect is $b = $ the coefficient of $D_w$, and
the parental one is $a = $ (coefficient of $\hat P$) $- b$, so that $aP + bC$ is the fitted PC
part in the parametrization of the plain fit.  $(a, b)$ and their covariance are the linear map
of the fitted coefficients and their covariance (`pc_beta`, `pc_beta_cov`).  The parts use the
moments of the true $[P, C]$ implied by Mendel, $\mathrm{Var}(P) = \mathrm{Cov}(P, C) =
\mathrm{Var}(C) - V_D$, with $V_D = E[\mathrm{Var}(D \mid \text{parents})]$ pooled from the
within-sibship deviations of the sibships above (`segregation_var_sibs`) and $DD'$ of the exact
probands, over the `usable` rows only (decision D-0105).  The standard errors add the sampling
variance of $V_D$ (Wishart, $2\,\mathrm{tr}(GV_DGV_D)/\nu$ for a part with gradient $G$ in
$V_D$, $\nu$ its degrees of freedom) to that of the coefficients; `pc_direct` $= b'\mathrm{Var}(C)b$
does not depend on $V_D$.  When every used proband has exact parents, $N = 0$ and the fit is
exactly the plain one (empirical moments, nothing transformed).

It needs PCs fitted without the probands and their descendants (`proband_pcs`, or a fit set
with the same property), as everything that rests on segregation does.  It needs at least
`min_units` (default 20) degrees of freedom behind $V_D$ (exact probands plus sibship members
less one per sibship); with fewer, `fit` raises a ValueError rather than fall back silently.
It costs precision: only the exact rows identify $b$.  In BEN-2's simulations (8000 probands) it
removed every leak (within 0.003) where the plain fit leaked up to +0.048 (P1) and +0.144 (P3),
at a sampling SD of `pc_direct` 1.1-1.2 times the plain fit's under continuous admixture and
1 to 5 (absolute; true parents 0.26-0.42) under two discrete demes, where `pc_direct` is weakly
identified anyway; its standard errors were conservative (1.2-1.4 times the SD).

Standard errors: $\mathrm{Var}(\texttt{pc\_var}) = 4\beta'S\Sigma S\beta +
2\,\mathrm{tr}(S\Sigma S\Sigma)$ with $\Sigma = \widehat{\mathrm{Cov}}(\hat\beta)$ (Gaussian
quadratic form), with $\beta'S\Sigma S\beta$ estimated by $\hat\beta'S\Sigma S\hat\beta -
\mathrm{tr}(S\Sigma S\Sigma)$ floored at 0 (the plug-in would make the standard error up to
$\sqrt3$ times too large where the signal is small, e.g. `pc_direct` under discrete demes).  For a Gaussian phenotype $\hat\beta$ is uncorrelated with the HE estimates (a
linear and a quadratic form in $y$ whose matrix annihilates the fixed effects) and asymptotically
independent of the REML estimates, so the standard error of `v_nondirect` adds the two variances.

PCs as a random effect (`pc_effect='random'`)
---------------------------------------------
The variance-component analogue: the PCs enter as a fourth component with kernel
$K_{PC} = (n/k) H_c$ ($k$ the rank of $C$), i.e. $u = C\gamma$ with isotropic $\gamma$ in the
whitened PC space.  $K_{PC}$ has unit mean diagonal and is centered, so its variance component
would be the variance along the PCs (`pc_var`; `pc_var_raw` is NaN).  **It does not reproduce the
fixed-effect correction, and is offered as a comparison only.**  A fixed effect projects the PC
space out of every relationship matrix, so $v_o$, $v_p$, $v_{op}$ are identified from relatedness
within ancestry, and it gives each PC its own effect.  The random component does neither.  It is
isotropic: its variance is spread equally over all $k$ PC directions, each with eigenvalue $n/k$,
so the directions without excess variance pin it near zero (REML), however large the excess along
the one or two PCs that carry the stratification.  And it leaves the relationship matrices whole,
whose between-ancestry blocks are nearly collinear with it (HE).  On BEN-2's two-deme population
the PC component was within 0.007 of zero in 99% of 1,250 REML fits (largest 0.026), ancestry
environment or not (standard error about 0.002), and the fits matched those without PCs.  In exact expected HE the
environment went into $v_p$, scaled up as above.

Rows: individuals with a missing phenotype, covariate or PC are dropped before anything else.
"""
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from ._he_core import make_logger, prep_covariates
from .results import Result

__all__ = ['RDRResult', 'fit', 'fixed_effect_variance', 'parental_pcs', 'within_family_share',
           'fit_streaming', 'operators', 'RDROperators', 'pc_fit_rows', 'proband_pcs',
           'ProbandPCs', 'segregation_rows', 'sibship_labels', 'segregation_var_sibs',
           'PCWithinFamilyUnits', 'pc_within_family_units', 'pc_direct_identification']


@dataclass
class RDRResult(Result):
    """The result of `fit`.

    table() estimates:
        v_direct, v_nondirect     the direct total (direct components + pc_direct), and
                                  the non-direct total (parental components + pc_var)
        v_environment             with shared-environment components (sibling, household,
                                  mate pair; `environment`): their sum, in neither total
        pc_var, pc_var_raw        the variance along the PCs: model-corrected (added to the
                                  non-direct total) and the raw sample variance of the fitted
                                  PC values (fixed effects only)
        pc_direct                 with direct_pcs: the variance along the probands' own PCs
                                  given the parental ones, beyond what the fit predicts
                                  (0 without direct_pcs)
        pc_parental, pc_cross     with direct_pcs: pc_var split into the parental PCs alone
                                  and the cross term between the two sets (pc_var = their sum),
                                  so that the cross term can be moved to the direct side
        pc_total                  pc_var + pc_direct: the whole variance along the PCs
        (pc_split_corr: the correlation of the pc_direct and pc_var estimates, strongly
        negative where the probands' PCs hardly vary within families; not in table())
        pc_seg_direct, pc_seg_parental, pc_seg_cross
                                  with direct_pcs paired with pcs axis by axis: the same total
                                  split with the probands' PCs as deviations from the parental
                                  ones, D = C - P (a P + b C = (a + b) P + b D): b^2 Var(D)
                                  (the within-family direct part), (a + b)^2 Var(P) and the
                                  rest; reported, not added to either total
        var[<grm>], var_e         every variance component of the underlying fit
        h2_direct, h2_nondirect   shares of the total (sum of the variance components + pc_var);
                                  no standard error
    With pc_within_family (the within_n estimator) the PC parts are computed from its (a, b) and
    Mendel's moments (module docstring); diagnostics['pc_within_family'] has the unit counts and
    V_D.
    diagnostics['pc_direct_identification'] (with direct_pcs): the noise floor of pc_direct's
    standard error (its value if the direct PC effect were 0), its ratio to the total variance,
    and `poorly_identified` (ratio above 1); when flagged `fit` also logs the message (a
    RuntimeWarning without a log).  Estimates are unchanged (`pc_direct_identification`).  `fit` holds the underlying GremlResult or HEResult."""
    method: str
    pc_effect: str
    components: list
    direct: list
    nondirect: list
    n: int
    n_pcs: int
    v_direct: float
    v_direct_se: float
    v_nondirect: float
    v_nondirect_se: float
    pc_var: float
    pc_var_se: float
    pc_var_raw: float
    pc_direct: float = 0.0              # direct variance along the probands' PCs given the
    pc_direct_se: float = 0.0           # parental ones (direct_pcs only; else 0)
    n_direct_pcs: int = 0
    pc_parental: float = 0.0            # pc_var split (direct_pcs only): the parental PCs alone,
    pc_cross: float = 0.0               # and the parental-by-proband cross term (else pc_var, 0)
    pc_parental_se: float = 0.0
    pc_cross_se: float = 0.0
    pc_total: float = 0.0               # pc_var + pc_direct
    pc_total_se: float = 0.0
    pc_seg_direct: float = np.nan       # the deviation parametrization (direct_pcs paired with
    pc_seg_direct_se: float = np.nan    # pcs; else NaN): b^2 Var(C - P), (a + b)^2 Var(P), and
    pc_seg_parental: float = np.nan     # the cross term; they add up to pc_total
    pc_seg_parental_se: float = np.nan
    pc_seg_cross: float = np.nan
    pc_seg_cross_se: float = np.nan
    pc_split_corr: float = np.nan       # correlation of the pc_direct and pc_var estimates
    var: np.ndarray = None                    # (K + 1,) the variance components (GRMs, then var_e)
    var_se: np.ndarray = None
    total: float = np.nan
    fit: Result = field(default=None, repr=False)
    pc_beta: np.ndarray = None          # (k,) fixed PC effects (fixed only)
    pc_beta_cov: np.ndarray = None
    environment: list = field(default_factory=list)     # shared-environment components
    v_environment: float = 0.0                          # their sum (0 without any)
    v_environment_se: float = 0.0
    individuals: np.ndarray = field(default=None, repr=False)

    _dict_exclude = ('individuals', 'fit')

    def _params(self):
        yield 'v_direct', None, (), self.v_direct, self.v_direct_se
        yield 'v_nondirect', None, (), self.v_nondirect, self.v_nondirect_se
        if self.environment:
            yield 'v_environment', None, (), self.v_environment, self.v_environment_se
        yield 'pc_var', None, (), self.pc_var, self.pc_var_se
        yield 'pc_var_raw', None, (), self.pc_var_raw, np.nan
        yield 'pc_direct', None, (), self.pc_direct, self.pc_direct_se
        yield 'pc_parental', None, (), self.pc_parental, self.pc_parental_se
        yield 'pc_cross', None, (), self.pc_cross, self.pc_cross_se
        yield 'pc_total', None, (), self.pc_total, self.pc_total_se
        yield 'pc_seg_direct', None, (), self.pc_seg_direct, self.pc_seg_direct_se
        yield 'pc_seg_parental', None, (), self.pc_seg_parental, self.pc_seg_parental_se
        yield 'pc_seg_cross', None, (), self.pc_seg_cross, self.pc_seg_cross_se
        for i, nm in enumerate(self.components):
            yield 'var', nm, (), self.var[i], self.var_se[i]
        yield 'var_e', None, (), self.var[-1], self.var_se[-1]
        yield 'h2_direct', None, (), self.v_direct / self.total, np.nan
        yield 'h2_nondirect', None, (), self.v_nondirect / self.total, np.nan


def fixed_effect_variance(C, beta, beta_cov, part=None):
    """(pc_var, pc_var_se, pc_var_raw) for fixed effects `beta` (k,) of the columns C (n, k),
    with the sampling covariance `beta_cov` (k, k): beta'S beta - tr(S beta_cov), its standard
    error, and beta'S beta, where S = C'C / n over C centered (see the module docstring).

    part   optional (k,) bool: the same for the columns of `part` alone (S restricted to them,
           zero elsewhere): the variance of their fitted values C_part beta_part alone.  The
           rest of the total, cross terms included, is the total minus it."""
    C = np.asarray(C, dtype=np.float64)
    C = C[:, None] if C.ndim == 1 else C
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    Sig = np.asarray(beta_cov, dtype=np.float64).reshape(len(b), len(b))
    Cc = C - C.mean(axis=0)
    S = Cc.T @ Cc / Cc.shape[0]
    if part is not None:
        part = np.asarray(part, dtype=bool).reshape(-1)
        if part.size != len(b):
            raise ValueError('part must have one entry per column')
        S = np.where(np.outer(part, part), S, 0.0)
    raw = float(b @ S @ b)
    est = raw - float(np.trace(S @ Sig))
    return est, float(np.sqrt(_quad_cov(S, S, b, Sig))), raw


def _quad_cov(A, B, b, Sig):
    """The covariance of the estimates b'A b - tr(A Sig) and b'B b - tr(B Sig) of two Gaussian
    quadratic forms, b ~ N(beta, Sig): 4 beta'A Sig B beta + 2 tr(A Sig B Sig).  The signal term
    beta'A Sig B beta is estimated without bias by b'A Sig B b - tr(A Sig B Sig) (the plug-in
    b'A Sig B b overstates it by tr(A Sig B Sig), so that at beta = 0 the plug-in standard error
    is sqrt(3) times too large).  For a variance (A is B) the estimate is floored at 0, so the
    result is at least the null variance 2 tr(A Sig A Sig); for a covariance it is held within
    the Cauchy-Schwarz bound of the two floored variance terms."""
    def signal(M1, M2):
        return float(b @ M1 @ Sig @ M2 @ b) - float(np.trace(M1 @ Sig @ M2 @ Sig))
    if A is B:
        sig = max(signal(A, A), 0.0)
    else:
        bound = np.sqrt(max(signal(A, A), 0.0) * max(signal(B, B), 0.0))
        sig = float(np.clip(signal(A, B), -bound, bound))
    return 4.0 * sig + 2.0 * float(np.trace(A @ Sig @ B @ Sig))


def _quad_variance(M, beta, beta_cov):
    """beta'M beta - tr(M beta_cov) and its standard error, for a symmetric M (the general
    form of fixed_effect_variance)."""
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    Sig = np.asarray(beta_cov, dtype=np.float64)
    est = float(b @ M @ b) - float(np.trace(M @ Sig))
    return est, float(np.sqrt(_quad_cov(M, M, b, Sig)))


def pc_part_matrices(S, isdir, pair=None):
    """The matrices M of the parts of the variance along the PCs, beta'M beta, for the
    covariance S (k, k) of the centered PC columns [parental, probands'] with `isdir` (k,) marking
    the probands' own: 'tot' = S, 'dir' = S_C (pc_direct), 'nd' = S - S_C (pc_var), 'par' (the
    parental PCs alone) and 'cross' (pc_var - par).

    pair   optional (k,) int: for each probands' column the position of the parental column on
           the same PC axis (-1 for the rest).  Then also 'sdir', 'spar', 'scross': the parts of
           the deviation parametrization, the probands' columns replaced by C - P.  With
           X_dev = X A (A = I less the pairing), theta = A^-1 beta and S_dev = A'S A, each is
           A^-T M_theta A^-1 for the block M_theta of S_dev; the three add up to S."""
    S = np.asarray(S, dtype=np.float64)
    isdir = np.asarray(isdir, dtype=bool)
    Md = np.where(np.outer(isdir, isdir), S, 0.0)
    Mp = np.where(np.outer(~isdir, ~isdir), S, 0.0) if isdir.any() else S
    out = {'tot': S, 'dir': Md, 'nd': S - Md, 'par': Mp, 'cross': S - Md - Mp}
    if pair is not None and isdir.any():
        pair = np.asarray(pair, dtype=np.int64)
        A = np.eye(len(isdir))
        for c in np.flatnonzero(isdir & (pair >= 0)):
            A[pair[c], c] = -1.0
        Ai = np.linalg.inv(A)
        Sd = A.T @ S @ A
        sd = Ai.T @ np.where(np.outer(isdir, isdir), Sd, 0.0) @ Ai
        sp = Ai.T @ np.where(np.outer(~isdir, ~isdir), Sd, 0.0) @ Ai
        out.update(sdir=sd, spar=sp, scross=S - sd - sp)
    return out


def _quad_corr(M1, M2, beta, beta_cov):
    """The correlation of the two estimates beta'M1 beta - tr(M1 Sig) and beta'M2 beta -
    tr(M2 Sig) (Gaussian quadratic forms, `_quad_cov`); NaN if either variance is not
    positive."""
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    Sig = np.asarray(beta_cov, dtype=np.float64)
    v1, v2 = _quad_cov(M1, M1, b, Sig), _quad_cov(M2, M2, b, Sig)
    if not (v1 > 0 and v2 > 0):
        return np.nan
    return float(np.clip(_quad_cov(M1, M2, b, Sig) / np.sqrt(v1 * v2), -1.0, 1.0))


def parental_pcs(pca_result, parental_sum):
    """(n, k) mid-parent PC scores: the parental sums / 2 (true or imputed, (n, m) dosages
    over the SNPs of the PCA's input, NaN = missing) projected onto the components of
    `pca_result` (a falconer.pca.PCAResult), on the same scale as the probands' own scores
    (`PCAResult.project`).  This is the mid-parent genotype of Sotoudeh et al. (2026, PNAS),
    projected; for a linear imputation it is the expected parental PC position given the data.
    Only NaN counts as missing: an imputed sum is an expectation, and values just below 0
    (rounding of an exact 0) or below it (a linear prediction) are projected as they are, not
    replaced by the mean as `project` does by default."""
    S = np.asarray(parental_sum, dtype=np.float64)
    return pca_result.project(S / 2.0, negative_missing=False)


def pc_fit_rows(fam, probands, n_rows=None, *, max_degree=3, exclude_probands=True):
    """Genotype rows to fit the PCA of a within-family PC analysis on (decision D-0105): the
    unrelated rows of `fam` (`falconer.fam_impute.unrelated_rows`, greedy, unrelated beyond
    degree `max_degree`), less the `probands` and their descendants (`excluded_rows`), whose
    genotypes hold the probands' own transmissions.  Parents and siblings may stay.
    `exclude_probands=False` gives the plain unrelated set (the behavior before D-0105).
    `n_rows` defaults to `fam.n_rows` (rows past it count as outside the graph)."""
    from .fam_impute._pcfreq import unrelated_rows
    n_rows = fam.n_rows if n_rows is None else int(n_rows)
    probands = np.asarray(probands, dtype=np.int64).reshape(-1)
    return unrelated_rows(fam, n_rows, max_degree, exclude=probands if exclude_probands else None)


def segregation_rows(fam, fit_rows, n_rows=None):
    """(n_rows,) bool: genotype rows whose PC scores segregate as Mendel says given the parents,
    for the PCs fitted on `fit_rows`: rows neither in the fit set nor with a descendant in it
    (`falconer.fam_impute._pcfreq.in_sample_nodes`).  Rows outside the graph are usable unless
    they are in the fit set."""
    from .fam_impute._pcfreq import in_sample_nodes
    n_rows = fam.n_rows if n_rows is None else int(n_rows)
    fit_rows = np.asarray(fit_rows, dtype=np.int64).reshape(-1)
    out = np.ones(n_rows, dtype=bool)
    out[fit_rows] = False
    bad = in_sample_nodes(fam, fit_rows)
    m = min(n_rows, fam.n_rows)
    node = fam.row_node[:m]
    out[:m] &= ~((node >= 0) & bad[np.maximum(node, 0)])
    return out


def sibship_labels(fam, rows):
    """(len(rows),) int64 full-sibship label of each genotype row (its parents' couple in
    `fam`, -1 when a parent is unknown or the row is not in the graph), for
    `segregation_var_sibs`."""
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    out = np.full(rows.size, -1, dtype=np.int64)
    ok = rows < fam.n_rows
    if ok.any():
        out[ok] = fam.parents_of(rows[ok]).couple
    return out


def segregation_var_sibs(pcs, sibships, usable=None):
    """(V, df): the mean segregation covariance E[Var(D | parents)] of the PCs, D = C - P, from
    full sibs: the pooled within-sibship covariance of their PC scores `pcs` (n, l) (sibs share
    P, so the within-sibship deviations are those of D; for a pair it is
    (C_1 - C_2)(C_1 - C_2)' / 2).  `sibships` (n,) labels (-1: none; `sibship_labels`);
    `usable` (n,) bool, the rows that may enter (decision D-0105: pass `segregation_rows(fam,
    fit_rows)[rows]`, the sibs neither in the PC fit set nor with a descendant in it; an
    in-sample score inflates the estimate along weak PCs).  df = the pooled degrees of freedom
    (sum over sibships of usable members - 1); V is NaN when df = 0.  `fit(...,
    pc_within_family=...)` uses it for the sibship part of V_D."""
    C = np.asarray(pcs, dtype=np.float64)
    C = C[:, None] if C.ndim == 1 else C
    lab = np.asarray(sibships, dtype=np.int64).reshape(-1)
    if lab.size != C.shape[0]:
        raise ValueError('sibships must have one entry per row of pcs')
    keep = lab >= 0
    if usable is not None:
        u = np.asarray(usable, dtype=bool).reshape(-1)
        if u.size != C.shape[0]:
            raise ValueError('usable must have one entry per row of pcs')
        keep &= u
    l = C.shape[1]
    idx = np.flatnonzero(keep)
    if not idx.size:
        return np.full((l, l), np.nan), 0
    _, inv, cnt = np.unique(lab[idx], return_inverse=True, return_counts=True)
    inv = inv.ravel()
    sums = np.zeros((cnt.size, l))
    np.add.at(sums, inv, C[idx])
    dev = C[idx] - sums[inv] / cnt[inv][:, None]
    df = int((cnt - 1).sum())
    if df == 0:
        return np.full((l, l), np.nan), 0
    return dev.T @ dev / df, df


@dataclass
class ProbandPCs:
    """PCs for a within-family PC analysis (`proband_pcs`).

    pca        the falconer.pca.PCAResult (fit on `fit_rows`); `parental_pcs(pca, sums)` gives
               the parents' scores on the same axes
    scores     (len(rows), k) projected scores of `rows` (the probands by default)
    rows       the genotype rows scored
    fit_rows   the rows the PCA was fitted on
    n_excluded genotype rows left out of the fit set as probands or their descendants
    exclude_probands  whether the probands were left out (D-0105 default) or not
    """
    pca: object
    scores: np.ndarray
    rows: np.ndarray
    fit_rows: np.ndarray
    n_excluded: int
    exclude_probands: bool


def proband_pcs(geno, fam, probands, k=10, *, rows=None, exclude_probands=True, fit_rows=None,
                max_degree=3, method='auto', seed=0, n_threads=1, log=None):
    """The probands' PCs for `fit(..., direct_pcs=...)` (decision D-0105): the PCA is fitted on
    `pc_fit_rows(fam, probands)` (unrelated rows that are neither probands nor their
    descendants) and every row in `rows` (default the probands) is projected onto it with the
    fit's own frequencies and loadings, so probands and parents (`parental_pcs(result.pca,
    sums)`) are scored the same way and C - P is the segregation term.  See the module
    docstring, "Fit the PCA without the probands".

    geno        genotypes in any falconer form (an (n, m) array, a (packed, n) tuple, a Bed)
    fam         the FamilyGraph of the genotype rows
    probands    genotype rows of the probands
    exclude_probands  False: fit on the plain unrelated set, probands included (the behavior
                before D-0105; the probands in it then get in-sample scores)
    fit_rows    an explicit fit set instead (e.g. a reference panel's rows); `exclude_probands`
                is then only checked: a ValueError if it is True and the set holds a proband or
                a descendant of one
    Returns a `ProbandPCs`."""
    from . import pca as _pca
    from .fam_impute._pcfreq import _Projector, _as_geno, _raw_geno, excluded_rows
    src = _as_geno(geno)
    n_rows = src.n
    probands = np.asarray(probands, dtype=np.int64).reshape(-1)
    if probands.size and (probands.min() < 0 or probands.max() >= n_rows):
        raise ValueError('probands: rows out of range [0, %d)' % n_rows)
    ex = excluded_rows(fam, probands, n_rows)
    if fit_rows is None:
        fit = pc_fit_rows(fam, probands, n_rows, max_degree=max_degree,
                          exclude_probands=exclude_probands)
    else:
        fit = np.unique(np.asarray(fit_rows, dtype=np.int64).reshape(-1))
        if exclude_probands and ex[fit].any():
            raise ValueError('fit_rows holds %d probands or descendants of probands; pass '
                             'exclude_probands=False to allow it' % int(ex[fit].sum()))
    if fit.size <= k:
        raise ValueError('the PC fit set has %d rows, too few for %d PCs' % (fit.size, k))
    res = _pca.pca(_raw_geno(src), k=k, method=method, individuals=fit, seed=seed,
                   n_threads=n_threads, log=log)
    rows = probands if rows is None else np.asarray(rows, dtype=np.int64).reshape(-1)
    sc = _Projector(res).project(src, rows, int(n_threads) if n_threads else 1)
    if log:
        log('proband PCs: %d PCs fitted on %d rows (%s), %d rows projected'
            % (k, fit.size, 'probands and their descendants left out' if exclude_probands
               else 'probands allowed', rows.size))
    return ProbandPCs(pca=res, scores=sc, rows=rows, fit_rows=fit,
                      n_excluded=int(ex.sum()) if exclude_probands else 0,
                      exclude_probands=bool(exclude_probands))


@dataclass
class PCWithinFamilyUnits:
    """Which probands carry exact within-family PC variation, for `fit(..., pc_within_family=)`
    (the within_n estimator; module docstring).  Every array has one entry per individual of
    `y` (the rows passed to `fit`, before missing values are dropped).

    exact      (n,) bool: the proband's parental PCs are exact (both parents genotyped;
               theta_perp = 1, tau2 = 0)
    sibships   (n,) int64 full-sibship labels (-1: none; `sibship_labels`)
    usable     (n,) bool or None (all): rows whose PC scores segregate as Mendel says
               (decision D-0105: `segregation_rows(fam, fit_rows)[rows]`); only these rows act as
               within-family units, the rest go to the nuisance column
    min_units  the fewest degrees of freedom behind V_D that `fit` accepts (default 20)"""
    exact: np.ndarray
    sibships: np.ndarray
    usable: np.ndarray = None
    min_units: int = 20


def pc_within_family_units(fam, rows, exact, *, fit_rows=None, min_units=20):
    """`PCWithinFamilyUnits` for the genotype `rows` (one per individual of `y`) of the
    FamilyGraph `fam`: the sibships from `sibship_labels(fam, rows)`, and with `fit_rows` (the
    PC fit set: an array of genotype rows, or the `ProbandPCs` of `proband_pcs`) the usable rows
    `segregation_rows(fam, fit_rows)[rows]` (decision D-0105).  `exact` (len(rows),) bool marks
    the probands whose parents are both genotyped (e.g. a fam_impute result's tau2 == 0, or
    theta_perp == 1)."""
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    ex = np.asarray(exact, dtype=bool).reshape(-1)
    if ex.size != rows.size:
        raise ValueError('exact must have one entry per row')
    usable = None
    if fit_rows is not None:
        fr = fit_rows.fit_rows if isinstance(fit_rows, ProbandPCs) else fit_rows
        n_rows = max(int(fam.n_rows), int(rows.max()) + 1 if rows.size else 0)
        usable = segregation_rows(fam, fr, n_rows)[rows]
    return PCWithinFamilyUnits(exact=ex, sibships=sibship_labels(fam, rows), usable=usable,
                             min_units=int(min_units))


def _within_design(P, C, wf, used, say):
    """The within_n design on the used rows: D_w, the nuisance column N = C - P - D_w, V_D with
    its degrees of freedom, and the counts (module docstring).  P (n, k) parental PCs, C (n, k)
    the probands' own, both over the used rows; `wf` a PCWithinFamilyUnits over all rows."""
    ex = wf.exact[used]
    lab = wf.sibships[used]
    us = np.ones(len(used), dtype=bool) if wf.usable is None else wf.usable[used]
    ex = ex & us
    cand = ~ex & us & (lab >= 0)
    sib = np.zeros(len(used), dtype=bool)
    if cand.any():
        _, inv, cnt = np.unique(lab[cand], return_inverse=True, return_counts=True)
        sib[np.flatnonzero(cand)] = cnt[inv.ravel()] >= 2
    lab_s = np.where(sib, lab, -1)
    k = C.shape[1]
    Dw = np.zeros_like(C)
    Dw[ex] = C[ex] - P[ex]
    Vs, df_s = segregation_var_sibs(C, lab_s)
    n_sibships = int(np.unique(lab_s[sib]).size)
    if sib.any():
        _, inv, cnt = np.unique(lab_s[sib], return_inverse=True, return_counts=True)
        sums = np.zeros((cnt.size, k))
        np.add.at(sums, inv.ravel(), C[sib])
        Dw[sib] = C[sib] - sums[inv.ravel()] / cnt[inv.ravel()][:, None]
    n_ex = int(ex.sum())
    df = df_s + n_ex
    acc = np.zeros((k, k))
    if df_s:
        acc += Vs * df_s
    if n_ex:
        acc += Dw[ex].T @ Dw[ex]
    out = dict(Dw=Dw, N=C - P - Dw, V=acc / df if df else np.full((k, k), np.nan), df=int(df),
               n_exact=n_ex, n_sib=int(sib.sum()), n_sibships=n_sibships, df_sibs=int(df_s),
               n_other=int((~ex & ~sib).sum()), n_not_usable=int((~us).sum()),
               all_exact=bool(ex.all()))
    say('within-family PCs (within_n): %d probands with exact parents, %d in %d sibships without, '
        '%d with neither (nuisance column only%s); V_D from %d degrees of freedom (%d from sibs)'
        % (n_ex, out['n_sib'], n_sibships, out['n_other'],
           ', %d of them not usable under D-0105' % out['n_not_usable'] if out['n_not_usable'] else '',
           df, df_s))
    if df < int(wf.min_units):
        raise ValueError('pc_within_family: %d degrees of freedom of exact within-family variation '
                         '(%d probands with exact parents, %d in sibships), fewer than min_units = '
                         '%d; the direct PC effects are not identified, fit without pc_within_family'
                         % (df, n_ex, out['n_sib'], int(wf.min_units)))
    return out


def _within_parts(beta, beta_cov, Scc, V, df):
    """The PC parts of the within_n fit: (parts, Ms, raw) as in `fit`, for the effects (a, b) on
    [P, C] with covariance beta_cov, from Mendel's moments Var(P) = Cov(P, C) = Scc - V; each
    part's standard error adds the Wishart sampling variance of V (df degrees of freedom)."""
    k = Scc.shape[0]
    isdir = np.r_[np.zeros(k, dtype=bool), np.ones(k, dtype=bool)]
    pair = np.r_[np.full(k, -1), np.arange(k)]

    def moments(Vd):
        Sp = Scc - Vd
        return np.block([[Sp, Sp], [Sp, Scc]])

    def values(Vd):
        Ms_ = pc_part_matrices(moments(Vd), isdir, pair)
        return {k_: float(beta @ M_ @ beta) - float(np.trace(M_ @ beta_cov)) for k_, M_ in Ms_.items()}

    Sx = moments(V)
    Ms = pc_part_matrices(Sx, isdir, pair)
    parts = {k_: _quad_variance(M_, beta, beta_cov) for k_, M_ in Ms.items()}
    f0 = values(V)
    grads = {k_: np.zeros((k, k)) for k_ in f0}
    for j in range(k):
        for m in range(j, k):
            E = np.zeros((k, k))
            E[j, m] = E[m, j] = 1.0
            f1 = values(V + E)
            for k_ in f0:
                d = f1[k_] - f0[k_]
                grads[k_][j, m] = grads[k_][m, j] = d if j == m else d / 2.0
    for k_, (est, se) in parts.items():
        Gk = grads[k_]
        add = 2.0 * float(np.trace(Gk @ V @ Gk @ V)) / df
        parts[k_] = (est, float(np.sqrt(se ** 2 + max(add, 0.0))))
    return parts, Ms, float(beta @ Sx @ beta)


def _dense_grms(G, n_threads):
    """The GRMs of a GRMSet or a list of arrays, as a list of (n, n) float32 arrays."""
    if hasattr(G, 'G') and hasattr(G, 'columns'):
        idx = np.arange(G.n)
        return [np.ascontiguousarray(G.columns(k, idx), dtype=np.float32) for k in range(G.K)], list(G.names)
    if isinstance(G, np.ndarray) and G.ndim == 2:
        G = [G]
    return [np.asarray(K, dtype=np.float32) for K in G], None


PC_DIRECT_MAX_SE_RATIO = 1.0   # flag pc_direct when its noise floor exceeds this times the total variance


def pc_direct_identification(M_dir, beta_cov, total, pc_direct, pc_direct_se, *, share=None,
                             max_ratio=None):
    """Is `pc_direct` identified?  The noise floor of its estimate is its standard error if the
    probands' own PCs had no direct effect (beta = 0 in `_quad_cov`): sqrt(2 tr(M Sig M Sig)),
    with M = `M_dir` (the covariance of the probands' PCs in the direct columns) and Sig the
    covariance of the fitted PC effects.  It depends on the design and the fitted variance
    components, not on the estimated effect, so it does not wobble with the draw.  `pc_direct`
    is called poorly identified when the floor exceeds `max_ratio` (default
    PC_DIRECT_MAX_SE_RATIO = 1) times `total`, the total variance the fit explains plus its
    residual: even a direct PC effect as large as the whole phenotypic variance would then be
    within one standard error of zero.  That happens when almost nothing within families
    separates the probands' PCs from the parental ones (imputed parents of lone probands are a
    function of the proband's own PCs).  A flag changes no estimate.  Returns the numbers, the
    flag and, when flagged, the message that `fit` logs."""
    M = np.asarray(M_dir, dtype=np.float64)
    Sig = np.asarray(beta_cov, dtype=np.float64)
    MS = M @ Sig
    floor = float(np.sqrt(max(2.0 * np.trace(MS @ MS), 0.0)))
    ratio_max = PC_DIRECT_MAX_SE_RATIO if max_ratio is None else float(max_ratio)
    ratio = floor / total if total > 0 else np.inf
    out = dict(poorly_identified=bool(ratio > ratio_max), se_floor=floor, se=float(pc_direct_se),
               total=float(total), ratio=float(ratio), max_ratio=ratio_max, pc_direct=float(pc_direct),
               within_family_share=None if share is None else [float(x) for x in share],
               message=None)
    if out['poorly_identified']:
        out['message'] = (
            'pc_direct is poorly identified: its standard error cannot be below %.3g (%.2g x the total '
            'variance %.3g; reported se %.3g) even if the direct PC effect were zero. Given the '
            'parental PCs, almost nothing within the families varies in the probands\' PCs (typical '
            'of sparse pedigrees, where most probands are lone children whose imputed parents follow '
            'their own PCs, and of discrete-deme PCs in small samples), so the split of the PC variance '
            'into direct and non-direct is not informative, although pc_total and the genetic '
            'components are. Treat pc_direct as uninformative and report the PC part unsplit '
            '(pc_total), or use pc_within_family where there are enough exact trios or sibships.'
            % (floor, ratio, total, pc_direct_se))
    return out


def within_family_share(direct_pcs, pcs):
    """(l,) share of the variance of each column of `direct_pcs` (the probands' PCs) left after
    regressing it on [1, pcs] (the parental PCs): the variance that identifies its direct effect
    within families (Mendelian segregation, plus any imputation error that is not linear in the
    parental PCs)."""
    D = np.asarray(direct_pcs, dtype=np.float64)
    D = D[:, None] if D.ndim == 1 else D
    C = np.asarray(pcs, dtype=np.float64)
    C = C[:, None] if C.ndim == 1 else C
    A = np.column_stack([np.ones(D.shape[0]), C])
    R = D - A @ np.linalg.lstsq(A, D, rcond=None)[0]
    v = D.var(axis=0)
    return np.where(v > 0, R.var(axis=0) / np.where(v > 0, v, 1.0), 0.0)


def fit(grms, y, pcs=None, X=None, *, direct_pcs=None, min_segregation=None, pc_within_family=None,
        method='reml', pc_effect='fixed',
        grm_names=None, direct=(0,), nondirect=None, environment=None, covariate_names=None, log=None,
        n_threads=1, _shared=None, **fit_kw):
    """RDR (or any multi-component) fit with PCs whose variance is returned to the non-direct
    total.  Returns an RDRResult (see the module docstring).

    grms        a GRMSet (e.g. falconer.grm.rdr) or a list of (n, n) arrays: by default the
                three RDR matrices R_oo, R_pp, R_op in that order, then any extra components
                (a sibling, household or mate-pair indicator, `falconer.he_pairs.sibling_matrix`,
                `group_matrix`; name them with grm_names; by default they are shared-environment
                components, reported on their own and in v_environment, not in v_nondirect);
                or scipy.sparse matrices (or a
                he_pairs.SparseGRMs), e.g. RDR-IBD's, fitted with method='he' by
                `falconer.he.fit_pairs` (he.fit's moment equations on sparse matrices;
                fit_kw: se ('sandwich' or 'jackknife'), groups, blocks, n_blocks, n_probes, seed,
                pairs, exclude_pairs, low_rank (the value of unstored pairs, e.g.
                `rdr_ibd_grm.AssembledR.rdr_inputs()`); see he_pairs); or an RDROperators (falconer.rdr.operators: the same matrices as
                genotype operators), fitted by randomized Haseman-Elston with method='he' (see
                `fit_streaming`)
    y           (n,) phenotype, NaN = missing; or (n, T) several phenotypes with one
                missingness pattern, for a list of T RDRResult, each equal (to rounding) to the
                fit of that column alone.  With sparse matrices (method='he') the Haseman-Elston
                moments are computed once for all columns (`falconer.he.fit_pairs` with (n, T));
                otherwise the columns are fitted one at a time
    pcs         (n, k) PC matrix (any fixed-effect PCs: the probands', their parents', ...), or
                None (then pc_var = 0 and the result is the plain fit)
    X           (n, c) other covariates, fitted as fixed effects but not counted anywhere
    direct_pcs  (n, l) the probands' own PCs, fitted next to `pcs` (then the parents' PCs, e.g.
                from `parental_pcs`) as fixed effects; given the parental PCs their effects are
                direct (Mendelian segregation), so the variance along them (pc_direct) is added
                to v_direct, and the rest of the PC variance, cross terms included, to
                v_nondirect (see the module docstring).  Needs `pcs`; fixed effects only.  If
                it has no more columns than `pcs`, its j-th column is taken to be the same PC
                axis as the j-th column of `pcs` (as from one PCA), and the deviation parts
                pc_seg_* are reported too.
    min_segregation
                diagnostic only, off by default (None): a column of direct_pcs is used only if
                at least this share of its variance is left after regressing it on the parental
                PCs (`within_family_share`).  Tried as a default and rejected (the user,
                2026-12-08): the cutoff has no theoretical grounding, and where the direct
                effect along a PC is not identified the standard errors of the parts show it.
    pc_within_family
                opt-in (None: off, the default; decision D-0111): a `PCWithinFamilyUnits` (from
                `pc_within_family_units`).  The direct PC effects then come from exact
                within-family variation only (probands with exact parents, and sibship
                deviations), with a nuisance column for the rest: the within_n estimator of the
                module docstring.  Needs `direct_pcs` paired axis by axis with `pcs` (the same
                number of columns, from one PCA fitted without the probands: `proband_pcs`),
                fixed effects, and no `min_segregation`.  Raises a ValueError with fewer than
                `min_units` degrees of freedom behind V_D.  Use it when the parents are imputed
                with a mean model that may miss ancestry (pooled frequencies; sparse
                pedigrees); with PC-aware imputation the plain fit is unbiased in the benchmarks
                and more precise.
    method      'reml' (falconer.greml.fit) or 'he' (falconer.he.fit)
    pc_effect   'fixed' (default): PCs as fixed effects, pc_var from their fitted effects;
                'random': PCs as an extra variance component with kernel (n/k) H_c
    grm_names   names of the GRMs (default the GRMSet's, or 'o', 'p', 'op' for three)
    direct, nondirect, environment
                positions of the GRMs that make up the direct component (default (0,)), the
                non-direct (parental genetic) one, and shared environment.  Defaults: with up
                to three GRMs every GRM but the direct ones is non-direct; with more, the
                non-direct ones are positions 1 and 2 (R_pp, R_op) and every later GRM is shared
                environment (v_environment, in neither total).  Genetic extras beyond the
                three RDR matrices (e.g. maternal and paternal splits) need nondirect=; a
                given nondirect (or environment) makes the rest of the GRMs the other kind
    fit_kw      passed on to greml.fit or he.fit (solver, init, se, diagonal, ...); with
                RDROperators: n_probes, seed, se ('auto', the default: 'sandwich' for parental
                sums and 'jackknife' over sites for parental genotypes; or either, or None),
                se_probes, diagonal, max_memory_gb (see falconer.rdr_stream)

    An intercept is always added.  Individuals with a missing value in y, X or pcs are left
    out (RDRResult.individuals: the rows used)."""
    from . import greml, he
    from .rdr_stream import RDROperators
    t0 = time.time()
    if method not in ('reml', 'he'):
        raise ValueError("method must be 'reml' or 'he', got %r" % (method,))
    if pc_effect not in ('fixed', 'random'):
        raise ValueError("pc_effect must be 'fixed' or 'random', got %r" % (pc_effect,))
    stream = isinstance(grms, RDROperators)
    if stream and method != 'he':
        raise ValueError("RDR operators (rdr.operators) are fitted by method='he' (randomized "
                         "Haseman-Elston), got %r" % (method,))
    if stream and pc_effect != 'fixed':
        raise ValueError("RDR operators (rdr.operators) need pc_effect='fixed'")
    msgs, say = make_logger(log)

    from .he_pairs import SparseGRMs, _issparse
    sparse_in = isinstance(grms, SparseGRMs) or _issparse(grms) or \
        (isinstance(grms, (list, tuple)) and any(_issparse(K_) for K_ in grms))
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2 and _shared is None:
        fin = np.isfinite(y)
        if not np.all(fin == fin[:, :1]):
            raise ValueError('the phenotypes of y (n, T) must share one missingness pattern (a row is '
                             'observed in every column or in none); fit groups of columns with the '
                             'same pattern separately')
        args = dict(pcs=pcs, X=X, direct_pcs=direct_pcs, min_segregation=min_segregation,
                    pc_within_family=pc_within_family, method=method, pc_effect=pc_effect,
                    grm_names=grm_names, direct=direct, nondirect=nondirect, environment=environment,
                    covariate_names=covariate_names, log=log, n_threads=n_threads)
        sh = _SharedFit(y) if (sparse_in and not stream and method == 'he' and pc_effect == 'fixed') else None
        out = []
        for t in range(y.shape[1]):
            if sh is not None:
                sh.t = t
            out.append(fit(grms, y[:, t], _shared=sh, **args, **fit_kw))
        return out
    y = y.reshape(-1)
    n_all = y.shape[0]
    C = None if pcs is None else np.asarray(pcs, dtype=np.float64)
    if C is not None:
        C = C[:, None] if C.ndim == 1 else C
        if C.shape[0] != n_all:
            raise ValueError('pcs must have one row per individual (%d), got %s' % (n_all, C.shape))
        if C.shape[1] == 0:
            C = None
    Dp = None if direct_pcs is None else np.asarray(direct_pcs, dtype=np.float64)
    if Dp is not None:
        Dp = Dp[:, None] if Dp.ndim == 1 else Dp
        if Dp.shape[0] != n_all:
            raise ValueError('direct_pcs must have one row per individual (%d), got %s'
                             % (n_all, Dp.shape))
        if C is None:
            raise ValueError('direct_pcs needs pcs (the parental PCs): the probands\' PC '
                             'effects are direct only given their parents\'')
        if pc_effect != 'fixed':
            raise ValueError("direct_pcs needs pc_effect='fixed'")
        if Dp.shape[1] == 0:
            Dp = None
    wfu = pc_within_family
    if wfu is not None:
        if not isinstance(wfu, PCWithinFamilyUnits):
            raise ValueError('pc_within_family must be a PCWithinFamilyUnits (rdr.pc_within_family_units)')
        if Dp is None or Dp.shape != C.shape:
            raise ValueError('pc_within_family needs direct_pcs with the same columns as pcs (the '
                             'probands\' and the parents\' PCs on the same axes)')
        if min_segregation is not None:
            raise ValueError('pc_within_family and min_segregation cannot be combined')
        arrs = [np.asarray(wfu.exact, dtype=bool).reshape(-1),
                np.asarray(wfu.sibships, dtype=np.int64).reshape(-1),
                None if wfu.usable is None else np.asarray(wfu.usable, dtype=bool).reshape(-1)]
        if any(a_ is not None and a_.size != n_all for a_ in arrs):
            raise ValueError('pc_within_family: exact, sibships and usable need one entry per '
                             'individual (%d)' % n_all)
        wfu = PCWithinFamilyUnits(exact=arrs[0], sibships=arrs[1], usable=arrs[2],
                                min_units=int(wfu.min_units))
    if X is None:
        Xo, xnames = None, []
    else:
        Xo, xnames = prep_covariates(n_all, X, add_intercept=False, covariate_names=covariate_names,
                                     require_nonempty=False)
    ok = np.isfinite(y)
    if Xo is not None:
        ok &= np.all(np.isfinite(Xo), axis=1)
    if C is not None:
        ok &= np.all(np.isfinite(C), axis=1)
    if Dp is not None:
        ok &= np.all(np.isfinite(Dp), axis=1)
    used = np.flatnonzero(ok)
    if len(used) < n_all:
        say('%d of %d individuals have the phenotype, every covariate and every PC' % (len(used), n_all))
    for key_ in ('groups', 'blocks'):                  # per-individual jackknife labels follow the rows used
        v_ = fit_kw.get(key_)
        if v_ is not None and not isinstance(v_, str) and np.ndim(v_) == 1 and len(v_) == n_all \
                and len(used) < n_all:
            fit_kw[key_] = np.asarray(v_)[used]
    newrow = np.full(n_all, -1, dtype=np.int64)
    newrow[used] = np.arange(len(used))

    def _pairs_sub(v):
        """(i, x) row indices renumbered to the rows used, pairs with a dropped member out."""
        a_, b_ = (newrow[np.asarray(t_, dtype=np.int64).reshape(-1)] for t_ in v)
        k_ = (a_ >= 0) & (b_ >= 0)
        return a_[k_], b_[k_]
    if len(used) < n_all:                              # the pair set follows the rows used
        p_ = fit_kw.get('pairs')
        if p_ is not None and not isinstance(p_, str):
            if isinstance(p_, (tuple, list)) and len(p_) == 2:
                fit_kw['pairs'] = _pairs_sub(p_)
            elif np.ndim(p_) == 1 and len(p_) == n_all:
                fit_kw['pairs'] = np.asarray(p_)[used]
        w_ = fit_kw.get('exclude_within')
        if w_ is not None and not isinstance(w_, (str, bool)) and np.ndim(w_) == 1 \
                and len(w_) == n_all:
            fit_kw['exclude_within'] = np.asarray(w_)[used]
        e_ = fit_kw.get('exclude_pairs')
        if e_ is not None:
            fit_kw['exclude_pairs'] = _pairs_sub(e_)
    if fit_kw.get('low_rank') is not None and len(used) < n_all:   # per-individual factors too
        lr_ = fit_kw['low_rank']

        def sub(v):
            if v is None:
                return None
            out_ = tuple(np.asarray(f_)[used] for f_ in v[:2])
            if len(v) == 3:                            # listed pairs: renumbered, dropped rows out
                a_, b_ = (newrow[np.asarray(t_, dtype=np.int64)] for t_ in v[2])
                k_ = (a_ >= 0) & (b_ >= 0)
                out_ = out_ + ((a_[k_], b_[k_]),)
            return out_
        fit_kw['low_rank'] = ({k_: sub(v) for k_, v in lr_.items()} if isinstance(lr_, dict)
                              else [sub(v) for v in lr_])

    if sparse_in:
        if method != 'he':
            raise ValueError("sparse relationship matrices are fitted by method='he' (falconer.he.fit_pairs); "
                             "pass dense arrays for REML")
        if pc_effect != 'fixed':
            raise ValueError("sparse relationship matrices need pc_effect='fixed'")
        if not isinstance(grms, SparseGRMs):
            grms = SparseGRMs(list(grms) if isinstance(grms, (list, tuple)) else [grms])
    Ks, gnames = _dense_grms(grms, n_threads) if (pc_effect == 'random' and C is not None) else (None, None)
    G = grms
    if Ks is None:
        if not stream and not sparse_in and not (hasattr(G, 'G') and hasattr(G, 'lincomb')):
            G = greml.GRMSet.from_arrays(G if not (isinstance(G, np.ndarray) and G.ndim == 2) else [G],
                                         n_threads=n_threads or 1)
        if len(used) < n_all:
            G = G.subset(used)
        K, gnames = G.K, list(G.names)
    else:
        if len(used) < n_all:
            Ks = [np.ascontiguousarray(Kk[np.ix_(used, used)]) for Kk in Ks]
        K = len(Ks)
    if grm_names is not None:
        comps = [str(v) for v in grm_names]
    elif K == 3 and (gnames is None or [str(v) for v in gnames] in (['1', '2', '3'], ['grm1', 'grm2', 'grm3'])):
        comps = ['o', 'p', 'op']
    else:
        comps = [str(v) for v in (gnames if gnames is not None else ['%d' % (i + 1) for i in range(K)])]
    if len(comps) != K:
        raise ValueError('grm_names must name each GRM')
    direct = [int(i) for i in direct]
    rest = [i for i in range(K) if i not in direct]
    if nondirect is not None:
        nondirect = [int(i) for i in nondirect]
        environment = ([i for i in rest if i not in nondirect] if environment is None
                       else [int(i) for i in environment])
    elif environment is not None:
        environment = [int(i) for i in environment]
        nondirect = [i for i in rest if i not in environment]
    elif K <= 3:
        nondirect, environment = rest, []
    else:
        nondirect = [i for i in rest if i < 3]
        environment = [i for i in rest if i >= 3]
    allpos = direct + nondirect + environment
    if len(set(allpos)) < len(allpos) or not all(0 <= i < K for i in allpos):
        raise ValueError('direct, nondirect and environment must be distinct positions among the %d GRMs' % K)

    n = len(used)
    yk = y[used]
    Xk = None if Xo is None else Xo[used]
    Ck = None if C is None else C[used]
    Dk = None if Dp is None else Dp[used]
    if Dk is not None:
        share = within_family_share(Dk, C[used])
        keep_d = (share >= float(min_segregation) if min_segregation is not None
                  else np.ones(len(share), dtype=bool))
        d_axis = np.flatnonzero(keep_d)              # the PC axis of each probands' column kept
        if not keep_d.all():
            say('direct PCs: %d of %d left out, their within-family share below %g (%s)'
                % (int((~keep_d).sum()), len(keep_d), float(min_segregation),
                   ', '.join('%d: %.3g' % (j + 1, share[j]) for j in np.flatnonzero(~keep_d))))
        Dk = Dk[:, keep_d] if keep_d.any() else None
    k = 0 if Ck is None else Ck.shape[1]
    l_ = 0 if Dk is None else Dk.shape[1]
    pc_dir = pc_dir_se = 0.0
    pc_par = pc_x = None
    Mdir = None
    parts = {}
    split_corr = np.nan
    if stream:
        from .rdr_stream import _he_fit as fitter
    elif sparse_in:
        from .he_pairs import fit_pairs as fitter
    else:
        fitter = greml.fit if method == 'reml' else he.fit
    pc_beta = pc_beta_cov = None
    raw = np.nan
    if Ck is not None and pc_effect == 'random':
        Cc = Ck - Ck.mean(axis=0)
        U, s, _ = np.linalg.svd(Cc, full_matrices=False)
        U = U[:, s > 1e-10 * s.max()]
        k = U.shape[1]
        Kpc = (U @ U.T) * (n / k)
        Gf = greml.GRMSet.from_arrays(Ks + [Kpc.astype(np.float32)], n_threads=n_threads or 1)
        names = comps + ['pc']
        if 'pc' in comps:
            raise ValueError("a GRM is named 'pc', the name of the PC component")
        r = fitter(Gf, yk, Xk, grm_names=names, covariate_names=xnames or None, log=say,
                   n_threads=n_threads, **fit_kw)
        var, var_se, cov = np.asarray(r.var, float), np.asarray(r.var_se, float), np.asarray(r.cov, float)
        ipc = K
        pc, pc_se = float(var[ipc]), float(var_se[ipc])
        nd = nondirect + [ipc]
        v_nd = float(var[nd].sum())
        v_nd_se = float(np.sqrt(max(cov[np.ix_(nd, nd)].sum(), 0.0)))
        var_out = np.r_[var[:K], var[K + 1]]
        se_out = np.r_[var_se[:K], var_se[K + 1]]
        total = float(var.sum())
    else:
        pnames = ['pc%d' % (j + 1) for j in range(k)] + ['dpc%d' % (j + 1) for j in range(l_)]
        wd = None
        if wfu is not None and Dk is not None:
            wd = _within_design(Ck, Dk, wfu, used, say)
            if wd['all_exact']:
                say('within-family PCs: every proband has exact parents, so the nuisance column is '
                    '0 and the fit is the plain one')
            else:
                pnames = pnames + ['npc%d' % (j + 1) for j in range(k)]
        wact = wd is not None and not wd['all_exact']
        if set(pnames) & set(xnames):
            raise ValueError('covariate names must differ from the PC names %s' % pnames)
        if wact:
            Call = np.column_stack([Ck, wd['Dw'], wd['N']])
        else:
            Call = Ck if Dk is None else np.column_stack([Ck, Dk])
        isdir = np.r_[np.zeros(k, dtype=bool), np.ones(l_, dtype=bool)]
        A = Xk if Call is None else (Call if Xk is None else np.column_stack([Xk, Call]))
        cn = (xnames + pnames) or None
        if _shared is not None:
            r = _shared(fitter, used, yk, say, G, A, grm_names=comps, covariate_names=cn,
                        n_threads=n_threads, **fit_kw)
        else:
            r = fitter(G, yk, A, grm_names=comps, covariate_names=cn, log=say, n_threads=n_threads, **fit_kw)
        var, var_se, cov = np.asarray(r.var, float), np.asarray(r.var_se, float), np.asarray(r.cov, float)
        var_out, se_out = var, var_se
        pc = pc_se = 0.0
        raw = 0.0 if Ck is None else np.nan
        if Ck is not None:
            if method == 'reml':
                names = list(r.covariates)
                keep = [names.index(p) for p in pnames if p in names]
                if len(keep) < len(pnames):
                    say('%d PC column(s) dropped as linearly dependent' % (len(pnames) - len(keep)))
                pc_beta = np.asarray(r.beta, float)[0, keep]
                pc_beta_cov = np.asarray(r.beta_cov, float)[np.ix_(keep, keep)]
                cols = [pnames.index(names[j]) for j in keep]
            else:
                pc_beta, pc_beta_cov, cols = _ols_pc_effects(G, yk, Xk, Call, var, n_threads,
                                                             low_rank=fit_kw.get('low_rank'),
                                                             names=comps)
            if wact:
                # within_n: (a, b) on [P, C] from the fit on [P, D_w, N] (N discarded)
                nc = Call.shape[1]
                if not set(range(k + l_)) <= set(cols):
                    raise ValueError('pc_within_family: a parental or within-family PC column is '
                                     'linearly dependent on the others')
                bf, Sf = np.zeros(nc), np.zeros((nc, nc))
                bf[cols] = pc_beta
                Sf[np.ix_(cols, cols)] = pc_beta_cov
                I_, O_ = np.eye(k), np.zeros((k, k))
                Tm = np.block([[I_, -I_, O_], [O_, I_, O_]])
                pc_beta, pc_beta_cov = Tm @ bf, Tm @ Sf @ Tm.T
                Dc = Dk - Dk.mean(axis=0)
                parts, Ms, raw = _within_parts(pc_beta, pc_beta_cov, Dc.T @ Dc / n, wd['V'], wd['df'])
                pc_dir, pc_dir_se = parts['dir']
                pc, pc_se = parts['nd']
                Mdir = Ms['dir']
                pc_par, pc_x = parts['par'][0], parts['cross'][0]
                split_corr = _quad_corr(Ms['dir'], Ms['nd'], pc_beta, pc_beta_cov)
                say('within-family PCs: pc_direct %.5g (se %.3g), from the within-family columns '
                    'only; V_D diagonal %s' % (pc_dir, pc_dir_se,
                                               ' '.join('%.3g' % v_ for v_ in np.diag(wd['V']))))
            Cu, dsel = Call[:, cols], isdir[cols] if not wact else None
            if not wact:
                pc, pc_se, raw = fixed_effect_variance(Cu, pc_beta, pc_beta_cov)
            if l_ and not wact:
                # the direct part: the probands' own PCs alone; the non-direct part: the rest of
                # the total (the parental PCs and the cross terms)
                Cc = Cu - Cu.mean(axis=0)
                Sx = Cc.T @ Cc / Cc.shape[0]
                pair = None
                if Dp.shape[1] <= k and len(cols) == k + l_:
                    pair = np.r_[np.full(k, -1), d_axis]
                Ms = pc_part_matrices(Sx, dsel, pair)
                parts = {k_: _quad_variance(M_, pc_beta, pc_beta_cov) for k_, M_ in Ms.items()}
                pc_dir, pc_dir_se = parts['dir']
                pc, pc_se = parts['nd']
                Mdir = Ms['dir']
                pc_par, pc_x = parts['par'][0], parts['cross'][0]
                split_corr = _quad_corr(Ms['dir'], Ms['nd'], pc_beta, pc_beta_cov)
                say('direct PCs: %d of %d PC columns are the probands\' own; pc_direct %.5g '
                    '(se %.3g)' % (int(dsel.sum()), len(cols), pc_dir, pc_dir_se))
        v_nd_par = float(var[nondirect].sum())
        v_nd_par_var = float(cov[np.ix_(nondirect, nondirect)].sum())
        v_nd = v_nd_par + pc
        v_nd_se = float(np.sqrt(max(v_nd_par_var + pc_se ** 2, 0.0)))
        total = float(var.sum()) + pc + pc_dir
    v_env = float(var[environment].sum()) if environment else 0.0
    v_env_se = float(np.sqrt(max(cov[np.ix_(environment, environment)].sum(), 0.0))) if environment else 0.0
    v_d = float(var[direct].sum()) + pc_dir
    v_d_se = float(np.sqrt(max(cov[np.ix_(direct, direct)].sum() + pc_dir_se ** 2, 0.0)))
    nan2 = (np.nan, np.nan)
    tot = parts.get('tot', (float(pc), float(pc_se)))
    res = RDRResult(method=method, pc_effect=pc_effect, components=comps, direct=[comps[i] for i in direct],
                    nondirect=[comps[i] for i in nondirect], n=int(n), n_pcs=int(k), v_direct=v_d,
                    v_direct_se=v_d_se, v_nondirect=v_nd, v_nondirect_se=v_nd_se, pc_var=float(pc),
                    pc_var_se=float(pc_se), pc_var_raw=float(raw), pc_direct=float(pc_dir),
                    pc_direct_se=float(pc_dir_se),
                    pc_parental=float(pc if pc_par is None else pc_par),
                    pc_cross=float(0.0 if pc_x is None else pc_x),
                    pc_parental_se=float(parts.get('par', (0, pc_se))[1]),
                    pc_cross_se=float(parts.get('cross', (0, 0.0))[1]),
                    pc_total=float(tot[0]), pc_total_se=float(tot[1]),
                    pc_seg_direct=parts.get('sdir', nan2)[0], pc_seg_direct_se=parts.get('sdir', nan2)[1],
                    pc_seg_parental=parts.get('spar', nan2)[0],
                    pc_seg_parental_se=parts.get('spar', nan2)[1],
                    pc_seg_cross=parts.get('scross', nan2)[0], pc_seg_cross_se=parts.get('scross', nan2)[1],
                    pc_split_corr=float(split_corr), n_direct_pcs=int(l_), var=var_out, var_se=se_out, total=total,
                    fit=r, pc_beta=pc_beta, pc_beta_cov=pc_beta_cov, environment=[comps[i] for i in environment],
                    v_environment=v_env, v_environment_se=v_env_se, individuals=used, messages=msgs,
                    diagnostics=dict(r.diagnostics))
    if Dp is not None:
        res.diagnostics['within_family_share'] = [float(x) for x in share]
    if Mdir is not None:
        ident = pc_direct_identification(Mdir, pc_beta_cov, total, pc_dir, pc_dir_se,
                                         share=[float(x) for x in share])
        res.diagnostics['pc_direct_identification'] = ident
        if ident['poorly_identified']:
            say(ident['message'])
            if log is None:
                warnings.warn(ident['message'], RuntimeWarning, stacklevel=2)
    if wfu is not None and Dp is not None:
        wdg = {k_: v_ for k_, v_ in wd.items() if k_ not in ('Dw', 'N', 'V')}
        wdg['var_d'] = wd['V'].tolist()
        res.diagnostics['pc_within_family'] = wdg
    say('RDR (%s, PCs %s, k = %d, direct PCs %d): v_direct %.5g (se %.3g), v_nondirect %.5g (se %.3g), pc_var %.5g '
        '(se %.3g; raw %.5g)' % (method, pc_effect, k, l_, v_d, v_d_se, v_nd, v_nd_se, pc, pc_se, raw))
    res.timing = dict(total=time.time() - t0)
    return res


class _SharedFit(object):
    """One `falconer.he.fit_pairs` call on every column of an (n, T) phenotype, handed out
    column by column to `fit` (set `t` before each call): the moments are shared, and the rest
    of `fit` runs per column as for a single phenotype."""

    def __init__(self, Y):
        self.Y = Y
        self.t = 0
        self.out = None
        self.used = None

    def __call__(self, fitter, used, yk, log, G, A, **kw):
        if self.out is None:
            self.used = np.asarray(used)
            self.out = fitter(G, self.Y[self.used], A, log=None, **kw)
        elif not np.array_equal(used, self.used):
            raise RuntimeError('rdr.fit with (n, T): the columns use different individuals')
        if not np.array_equal(yk, self.Y[self.used, self.t]):
            raise RuntimeError('rdr.fit with (n, T): column mismatch')
        r = self.out[self.t]
        for line in r.messages:
            log(line)
        return r


def _low_rank_symv(G, k, A, P, Q, listed):
    """K_k A for a sparse component with a low-rank part (`falconer.he_pairs` module notes):
    the stored values on its stored pairs (nonzero off-diagonal entries, and the `listed` pairs
    stored as 0), its own diagonal, and (P Q')_ix on every other pair i != x."""
    import scipy.sparse as sps
    from .he_pairs import _rowdot
    S = sps.csr_matrix(G.mats[k]) if hasattr(G, 'mats') else None
    if S is None:
        raise ValueError('low_rank needs sparse relationship matrices')
    U = sps.triu(S, k=1).tocoo()
    U.sum_duplicates()
    nz = U.data != 0                                    # explicit zeros are not stored pairs
    r_, c_ = U.row[nz].astype(np.int64), U.col[nz].astype(np.int64)    # (as he_pairs._upper)
    if listed is not None:
        li, lx = (np.asarray(v, dtype=np.int64) for v in listed)
        ok = li != lx
        r_, c_ = np.r_[r_, np.minimum(li, lx)[ok]], np.r_[c_, np.maximum(li, lx)[ok]]
    n = S.shape[0]
    if r_.size:
        key = np.unique(r_ * n + c_)
        r_, c_ = key // n, key % n
    lv = _rowdot(P[r_], Q[c_])                          # low-rank values on the stored pairs
    Lst = sps.coo_matrix((np.r_[lv, lv], (np.r_[r_, c_], np.r_[c_, r_])), shape=(n, n)).tocsr()
    out = np.asarray(S @ A) + P @ (Q.T @ A) - np.asarray(Lst @ A)
    return out - _rowdot(P, Q)[:, None] * A


def _ols_pc_effects(G, y, X, C, var, n_threads, low_rank=None, names=None):
    """OLS effects of the PC columns in the regression on [1, X, C] (what HE projects out),
    their covariance (A'A)^-1 A'V A (A'A)^-1 at V = sum_k var_k K_k + var_e I (each K_k with
    its low-rank part on the unstored pairs, `low_rank` as in `rdr.fit`, on the rows used), and
    the positions of the PC columns kept (the rest are linearly dependent)."""
    n = len(y)
    A = np.column_stack([np.ones(n)] + ([] if X is None else [X]) + [C])
    Qa, Ra = np.linalg.qr(A)
    # column j is kept iff its residual on the earlier columns is not negligible relative to
    # its own norm (a small-scale but independent column is kept; cf. the batch-1
    # `falconer._linalg.independent_columns` helper, to switch to once both merge)
    keep = np.abs(np.diag(Ra)) > 1e-10 * np.linalg.norm(A, axis=0)
    pc_cols = np.arange(A.shape[1] - C.shape[1], A.shape[1])
    keep_pc = keep[pc_cols]
    A = A[:, keep]
    AtA_inv = np.linalg.inv(A.T @ A)
    beta = AtA_inv @ (A.T @ y)
    K = G.K
    lr, listed = {}, {}
    if low_rank is not None:
        from .he_pairs import _low_rank_arg
        lr, listed = _low_rank_arg(low_rank, list(names if names is not None else G.names), n)
    VA = var[K] * A
    for kk in range(K):
        nm = list(names if names is not None else G.names)[kk]
        if lr.get(nm) is not None:
            VA = VA + var[kk] * _low_rank_symv(G, kk, A, *lr[nm], listed.get(nm))
        else:
            VA = VA + var[kk] * G.symv(kk, A)
    covb = AtA_inv @ (A.T @ VA) @ AtA_inv
    pcs_set = set(pc_cols.tolist())
    sel = [i for i, c in enumerate(np.flatnonzero(keep)) if c in pcs_set]
    return beta[sel], covb[np.ix_(sel, sel)], np.flatnonzero(keep_pc)


from .rdr_stream import RDROperators, fit_streaming, operators  # noqa: E402
