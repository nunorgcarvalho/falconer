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

## Assumptions

- (C1) calibration: each imputation is a conditional expectation given the data it uses;
- (C2) the proband is in the conditioning set (`af_*`, $\theta^\perp=-1$, fails this; the functions
  refuse $\theta^\perp<0$);
- (C3) outbred, random-mating parents in Hardy-Weinberg equilibrium.

The GWAS formulas are large-sample exact (error $O(p/N)$, 0.3% at $N=2{,}000$) for any mix of
methods and any relatedness among probands at $r=0$; at $r\ne0$ only sibships sharing an
imputation are modeled. The RDR formulas assume unrelated probands and the null; a true signal
inflates the variances (0-5% for $v_p$, up to about 50% for $v_o$), so predicted SEs need the
fitted covariance, while N_eff stays defined under the null.

## Checked against

- Young et al. 2022, Supplementary Note Table 6 and eq. 64 (sib pairs, all four imputation rows,
  any $r$ and $f$): exact.
- Guan et al. 2025, Supplementary Note 2.1.1 (sib pairs plus singletons) and 2.1.2 (one-parent
  families plus singletons, Model 1 and Model 2, with the $\alpha_p^2$ term): exact.
- The pilots of `neff_design.md` section 7: every predicted value; and a Monte Carlo of the
  realized design in `tests/api/test_fam_impute_neff.py`.
