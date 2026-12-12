# Effective sample size (N_eff) of imputed parents

`falconer.fam_impute.neff` turns what an imputation reports, $\theta^\perp$ per proband (and, for
Model 2, the $2\times2$ `pcov`), into effective sample sizes for family GWAS and RDR. It is a
module of pure functions: arrays in, numbers out, no I/O. The derivations and the pilots are in
the design note `neff_design.md` (task 014201); the reporting choices are decision D-0084.
Notation as in [overview.md](overview.md).

## Unit

**Trio-equivalents:** the number of unrelated trios (one phenotyped child, both parents
genotyped) that would give the same sampling variance. A trio counts 1, a proband with no
parental information 0 (for the direct effect and the NTC; 1 for the population effect).
Tan et al.'s unit (unrelated individuals in a standard GWAS) is also available (`to_tan`): for
the direct effect it is about half the trio unit.

## The formulas

With $N$ phenotyped probands and $\Theta=\sum_i\theta^\perp_i$:

| estimate | $N_{\rm eff}$ | function |
|---|---|---|
| average NTC $\alpha$ (pooled Model 1, $r=0$) | $\Theta$ | `pooled_m1`, `neff_direct` |
| direct effect $\delta$ (pooled Model 1, $r=0$) | $2N\Theta/(N+\Theta)$ | `pooled_m1`, `neff_direct` |
| population effect $\beta=\delta+\alpha$ | $N$ | `pooled_m1`, `neff_direct` |
| $\delta$ with separate parental NTCs (Model 2, $r=0$) | $2/\big(1/N+\tfrac14\mathbf 1^\top(\sum_i\tilde\Omega_i)^{-1}\mathbf 1\big)$, $\tilde\Omega_i=(I-\tfrac14J)-$ `pcov`$_i$ | `pooled_m2`, `neff_direct(model='m2')` |
| $\delta$ from one proband alone | $\nu_i=2\theta^\perp_i/(1+\theta^\perp_i)$ | `nu` |
| $\delta$, NTC stratified per configuration | $\sum_i\nu_i$ (per proband) | `neff_stratified_sum`, `neff_direct(estimator='stratified')` |
| $\delta$ from sib differences | $\sum_f(n_f-1)/(1-r)$ | `neff_sibdiff` |
| any of the above with sibling residual correlation $r$ | matrix version (within-family plus family-mean parts) | `neff_direct(..., family_size=, r=)` |
| RDR $v_p$, three components, null, unrelated probands | $N_e$ with $N_e(N_e-1)=\Theta^2-\sum_i\theta^{\perp2}_i$, i.e. about $\Theta$ | `neff_rdr` |
| RDR $v_o$, $c$; the two-component fit | closed forms from $N$, $\Theta$, $\sum\theta^{\perp2}$ | `neff_rdr(ncomp=2 or 3)` |

`neff_direct` takes one row per family (`family_size` phenotyped full sibs sharing one
imputation) with a `count`, so a configuration table and a per-proband vector use the same call.
It returns the three N_eff, their sampling (co)variances in $\sigma^2/V$ units (including
$\mathrm{Cov}(\hat\delta,\hat\alpha)$), and which targets the design identifies. A target that
is not identified (Model 2 on relatives through one side only, for example half sibs) gets
N_eff 0 and `estimable` False.

Reporting helpers: `neff_table` (the cohort table: estimator, target, `N`, `Theta`, `neff`,
`neff_per_proband`, `r`), `summarize` (median and harmonic mean over SNPs; both are reported, the
median leads), `log_line`, and the conversions `neff_from_se`, `predicted_se`, `to_tan`,
`from_tan`, `residual_inflation` ($\alpha^\top P\alpha$, Young et al. 2022 SN Lemma 4).

**Calibration check** (D-0084): `theta_perp_empirical` is the mean over SNPs of
$\big((\hat S-4f)-(g-2f)\big)^2/V$; under calibration it equals the reported $\theta^\perp$.
`calibration` compares the two per method or configuration and flags a ratio off by more than
5%. A gap means bias, not information.

## In the pipeline: the plan and stage 5

The stages call these functions; nothing below adds a formula.

**Before genotypes (tier A).** `plan.neff()` on a `LinearPlan` or `BlockPlan`, or
`fam_impute.plan_neff(plans)` for a cascade's list, gives the cohort table from each target's
$\theta^\perp$: the closed form of a linear plan, and for a block method its expected value
(the information profile's theory, [profile.md](profile.md)), which needs the frequencies
(`fam_impute.plan(..., mean=MeanModel.given(...))`) unless the input is phased.

**After imputation (tier B), `impute(..., neff=True)`, the default.**
- `result.neff_snp`: per SNP, $\Theta_j=\sum_i\theta^\perp_{ij}$ over the probands imputed at
  $j$, the summed $\tilde\Omega_j$ (`Omega_pp`, `Omega_pm`, `Omega_mm`, paternal first) and
  `n_covered`. A linear target's $\theta^\perp$ is its plan value wherever it is imputed. A
  block method with posterior variances (snipar, snipar_rel) reports each cell's own value
  (IBD state and frequency), so $\Theta_j$ follows them. Cells a cascade's fallback filled take
  the fallback's value. Missing calls of a linear target's relatives are not modeled per SNP.
- `result.theta_perp_emp`: per proband, the calibration statistic (`theta_perp_empirical`)
  over every $k$-th SNP, $k=\lceil m/$`neff_snps`$\rceil$ (at most 20,000 SNPs by default; it
  decodes the probands' genotypes there). Under a PC mean it centers each proband at its own
  frequency.
- `result.neff(r=0)`: the cohort table (`neff_table`; columns estimator, target, N, Theta, neff,
  neff_per_proband, neff_tan, r, estimable, exact). For pooled Model 1 (and Model 2), it adds the
  median and harmonic mean over SNPs of the per-SNP value (`neff_median`, `neff_harmonic`,
  `n_snps`). Families are the targets: sibs sharing an imputation are one family. `lin_*`
  has one target per proband (D-0154), so its sibs are separate families there: their
  imputations are correlated, not shared, and the rows with $r\ne0$ do not model that (an
  approximation); the $r=0$ headline uses only each proband's marginal $\theta^\perp$ and is exact.
- `result.calibration()`: `calibration` per method (`source`) and over all, with the realized
  pooled direct N_eff that the empirical $\Theta$ implies (`neff_emp`). A method off by more
  than 5% is flagged.
- `frame()` and `probands.tsv` gain `nu_direct` ($\nu_i$) and `theta_perp_emp`. The fileset
  gains `prefix.neff_snp.npy`, a structured array with the five per-SNP fields.
  `diagnostics['neff']` holds the table, the calibration and the number of calibration SNPs.
- Log lines, one per point, e.g.:
  `after imputation: N_eff (trio units) direct 240 NTC 185 population 340; per proband 0.704
  (pooled Model 1, r = 0; Tan et al. units: direct 120)`, then $\Theta$ with the stratified,
  Model 2 and RDR $v_p$ values, the per-SNP median and harmonic mean, and
  `calibration (empirical / reported theta_perp, ...): snipar 1.001; all 1.001`.

Conventions:
- A proband with $\theta^\perp<0$ (`af_*`) is left out, with a logged count. So is one with
  no $\theta^\perp$.
- A target the design does not identify has N_eff 0 and `estimable` False.
- **Model 2 needs the per-parent covariance, which fam_impute does not report.** It reports
  the mean parent's posterior variance per target. $\tilde P$ is set only where the result
  defines the per-parent imputations:
  - a genotyped parent passed through has variance 0, so the other parent carries $4\tau^2$;
  - with no parent passed through, a method that gives only the sum splits it equally,
    $\tilde\Omega=\tfrac14\theta^\perp J$, so only $\alpha_p+\alpha_m$ and $\delta$ are
    identified;
  - a block method with no genotyped parent leaves it unknown, and the Model 2 rows are left
    out with a log line.
- Every output is identical across `block_snps` and `n_threads`.

## In the family GWAS: `falconer.fgwas`

`fgwas.fit` adds five per-SNP columns (field names of the design note, section 6; also in
`frame()`), all in trio units:

| column | what | from |
|---|---|---|
| `neff_dir` | realized direct effect | the fit's SE, `neff_from_se` |
| `neff_ntc` | realized average NTC | SE of $\alpha$ (Model 2: of $(\alpha_p+\alpha_m)/2$) |
| `neff_pop` | realized population effect $\delta+\alpha$ | SE of the population effect |
| `neff_dir_pred` | a-priori direct effect | `neff_direct` from each row's $\theta^\perp$ (Model 2: $\tilde\Omega$) at the fitted sibling correlation |
| `neff_dir_tan` | `neff_dir` in Tan et al.'s unit | `to_tan` with the phenotype's variance |

- `fgwas.parents_from_fam_impute` returns each row's `theta_perp` and `omega`, so
  `fit(..., **parents)` predicts without further input. Rows with no value take the one the
  parent status implies: two genotyped parents 1, none (the $g/2+f$ fill) 0.
- A sibship enters as one family. Its members with an imputation share it; in the unified
  estimator its unrelated members ($\theta^\perp=0$: the $g/2+f$ fill, or a linear source such
  as `uaf_pop`) each carry their *own* fill (`neff_direct(..., n_own=)`). The difference matters
  only at $r\ne0$: own fills differ between sibs ($\hat S_a-\hat S_b=g_a-g_b$), so such a sibship
  has none of the within-family information on $\delta$ that a shared imputation leaves, and
  modeling it as sharing one imputation at $\theta^\perp=0$ overstates the prediction. (Found on
  the `gwas/bench/guan2025.py` benchmark, `ped` at $F_{ST}=0$: `unified[snipar]` filled the children of trios,
  which snipar alone does not cover, with $g/2+f$; their 919 sibships of 2+ put realized /
  predicted at 0.947 at $r=0.50$ and 0.970 at $r=0.22$, and 0.995 at $r=0$. With own fills
  modeled: 0.997 and 0.996.)
- The prediction is at the fitted $r=\sigma^2_s/(\sigma^2_s+\sigma^2_e)$, so it predicts this
  fit's SEs. The phenotype-free design value at $r=0$ is in `diagnostics['neff']`.
- **The check.** The log line `N_eff check, realized (from the SE) / predicted ...` gives the
  median over SNPs of `neff_dir / neff_dir_pred` and the ratio of harmonic means. It is flagged
  when off by more than 10% (`fgwas.NEFF_PRED_TOL`). Under C1-C3 they agree to $O(p/N)$. A flag
  means miscalibration, or structure, inbreeding or covariates that absorb genotype variance.
- Under Model 2, `diagnostics['neff']['m2_estimable']` is False, with a warning, when the
  imputations cannot separate the parents.

## Assumptions

- (C1) calibration: each imputation is a conditional expectation given the data it uses;
- (C2) the proband is in the conditioning set (`af_*`, $\theta^\perp=-1$, fails this; the functions
  refuse $\theta^\perp<0$);
- (C3) outbred, random-mating parents in Hardy-Weinberg equilibrium.

The GWAS formulas are large-sample exact (error $O(p/N)$, 0.3% at $N=2{,}000$) for any mix of
methods and any relatedness among probands at $r=0$; at $r\ne0$ only sibships are modeled
(members sharing one imputation, or carrying their own linear fill), and residual correlations
between other relatives are taken as zero. The RDR formulas assume unrelated probands and the null; a true signal
inflates the variances (0-5% for $v_p$, up to about 50% for $v_o$), so predicted SEs need the
fitted covariance, while N_eff stays defined under the null.

## Checked against

- Young et al. 2022, Supplementary Note Table 6 and eq. 64 (sib pairs, all four imputation rows,
  any $r$ and $f$): exact.
- Guan et al. 2025, Supplementary Note 2.1.1 (sib pairs plus singletons) and 2.1.2 (one-parent
  families plus singletons, Model 1 and Model 2, with the $\alpha_p^2$ term): exact.
- The pilots of `neff_design.md` section 7: every predicted value; and a Monte Carlo of the
  realized design in `tests/api/test_fam_impute_neff.py`.
