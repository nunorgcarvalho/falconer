# The information profile: what an imputation knows, and from where

Every `FamImputeResult` carries, per proband, an **information profile**: its identifying
accuracy $\theta^\perp$, how that number was obtained, how it splits between the proband's
nuclear family and its other relatives, and how much of the imputed mean parent rests on the
mean model. It answers "which relatives gave which information", as the original glaive's
annotations did, on the scale every method shares. Notation as in [overview.md](overview.md).

## Two numbers, not one

Write any imputation of the mean parent as
$\hat T_i=\mu_{T,i}+\sum_\ell w_{i\ell}(g_\ell-\mu_\ell)$.

- $\theta^\perp_i=1-\tau^2_i/\tau^2_{\rm self}$ is the share of the parental variance left after the
  proband's own genotype that the imputation recovers: what separates $v_p$ from $v_o$ in RDR
  ([rdr.md](rdr.md)).
- The **mean weight** $m_i=1-\sum_\ell w_{i\ell}$ is the share of $\hat T_i$ taken from the mean
  model rather than from genotypes. If the mean model is off for this family by $\Delta_i$
  (pooled frequencies under population structure), the relatives share the offset and
  $$\mathbb E[\hat T_i-T_i\mid\text{ancestry}]=m_i\,\Delta_i .$$
  So $m_i$ is the proband's exposure to mean-model error, whatever its $\theta^\perp$.

The two differ by source:

| imputed from | $\theta^\perp$ | $m$ | $1-\theta$ |
|---|---|---|---|
| the proband alone (`uaf_*`) | 0 | 1/2 | 1/2 |
| frequencies only (`af_*`) | $-1$ | 1 | 1 |
| trio (`observed`) | 1 | 0 | 0 |
| one full sib (BLUP) | 1/3 | 1/3 | 1/3 |
| snipar (any sibship or one-parent family) | $\theta^\perp$ | $1-\theta$ | $1-\theta$ |
| one half sib, grandparent, aunt or uncle (BLUP) | 1/15 | 2/5 | 7/15 |
| one first cousin (BLUP) | 1/63 | 0.44 | 0.49 |
| two sibs and both grandparents on each side (glaive) | 1/2 | 0 | 1/4 |

Information that reveals parental alleles (the nuclear family, snipar's IBD states) lies on the
line $m=1-\theta$: an allele is either read or filled from the mean. Other relatives fall
below it, since their genotypes carry the family's mean beyond what they identify about the
parents: at a fixed $\theta^\perp$, several distant relatives give a lower $m$ than one close
relative, and both grandparents of a parent predict her with no weight on the mean at all.

## The columns

Per target (a couple, shared by full sibs); in `res.frame()`, `res.profile`
(`InfoProfile`) and the `fam_impute.v1` file `probands.tsv`.

| column | meaning |
|---|---|
| `theta_perp` | finite for every covered proband |
| `theta_perp_from` | `closed_form` (a linear BLUP), `posterior` (snipar or snipar_lin with `pcov`), `expected` (a block method run with `pcov=false`: the theory below), `mse` (equal-weight `lin_*`, not a BLUP) |
| `tp_nuclear` | the part from the proband's nuclear family (genotyped parents and full sibs; the proband's own children add nothing) |
| `tp_relatives` | the part the other relatives add on top; `tp_nuclear + tp_relatives = theta_perp` |
| `tp_deg2`, `tp_deg3`, `tp_deg4` | `tp_relatives` as successive increments by the relatives' degree to the proband: degree 2, then 3, then 4 and beyond; NaN where the method does not separate them (snipar_lin, glaive's precision form, cascade cells mixed SNP by SNP) |
| `mean_model` | `pooled` or `pc`: the mean the unobserved alleles were filled from; `none` when $m=0$; `mixed` for a cascade cell mixing two |
| `mean_weight` | $m$ |

The increments are nested BLUPs, nuclear first: for glaive the cumulative $\theta^\perp$ of the
proband plus relatives of degree $\le1,\le2,\le3$ (its sidecar `theta_perp_by`), for BLUP `lin_*`
one small solve per class. A frequency fallback has all parts zero, `observed` all nuclear.

## Block methods

- **snipar**: everything is nuclear. With `pcov` (the default) $\theta^\perp$ is the posterior
  as before; the mean weight is $1-\theta$, exact for every closed form of snipar's pair
  posterior ([snipar.md](snipar.md)).
- **snipar_lin**: $\theta^\perp$ is the posterior; it is shared out between nuclear family and
  relatives in the proportions of the theory below, and the mean weight comes from the same
  theory (a couple with no eligible relative is exactly snipar).
- **Without `pcov`**, `tau2`, `theta` and `theta_perp` are their expected values
  (`theta_perp_from` `expected`), so no proband is left without $\theta^\perp$. Genetic-value
  error variances (`gv_var`) stay NaN for them, as before.
- **Mixed cells of a cascade** (`snipar+glaive`): the two methods' profiles weighted by the share
  of SNPs each served, scaled to the target's $\theta^\perp$.

**The theory.** With IBD known at every locus, snipar takes the IBD0 pairs of a sibship if any
(posterior variance 0), else the IBD1 pairs, else the IBD2 pairs (a lone child of a genotyped
parent is its own IBD2 pair). Given the inheritance pattern, a pair's expected posterior
variance depends only on its own state, so
$$\mathbb E[\tau^2]=\Pr(\text{IBD1 branch})\,v_1+\Pr(\text{IBD2 branch})\,v_2 ,$$
with the branch probabilities from the $4^n$ inheritance patterns of $n$ genotyped children
(MZ groups count once) and $v_s$ the expected pair posterior variance under Hardy-Weinberg
priors, from snipar's pair likelihood tables, averaged over the run's SNP frequencies. No
parent genotyped: $v_1=(1+\overline{f(1-f)})/8$, $v_2=1/4$ ($\sigma^2$ units). Two sibs:
$\theta^\perp=\tfrac12-\overline{f(1-f)}/4\approx0.455$. One child of a genotyped parent: $0.41$. Phased
input resolves the ambiguous cells (no parent $v_1=1/8$; one parent $v_1=1/16$, $v_2=1/8$).

For snipar_lin, each latent parent $p$ carries a share of the nuclear family's unobserved
alleles (half each in a sibship, all of it for the missing parent of a one-parent family). Her
relatives' message, with $R^2_p$ tempered by $\kappa$,
$R^2_{\rm eff}=\kappa R^2_p/(1-R^2_p+\kappa R^2_p)$, removes the share
$\theta_u=R^2_{\rm eff}/(2-R^2_{\rm eff})$ of an unobserved allele's variance (the analytic rule of
[snipar_lin.md](snipar_lin.md)), and leaves it a mean weight $2(1-s_p)/(2-R^2_{\rm eff})$, with $s_p$
the summed weights of her relatives-only predictor scaled by $R^2_{\rm eff}/R^2_p$. That is the
Gaussian predictor of an allele given the revealed one and the relatives.

**Checks** (`tests/api/test_fam_impute_profile.py`, simulated): the expected $\theta^\perp$ equals
the posterior for a lone child of a genotyped parent (0.409 against 0.409) and is within 0.02 of
it on average for sibships and two-child one-parent families on four chromosomes; the
per-state pair variances measured from the posterior match the tables (0.098 and 0.149 against
0.099 and 0.148 for one-parent pairs); on three-generation clans snipar_lin's expected values are within 0.025 of the
posterior for sibships (above it with grandparents, where the Gaussian message falls short of
the rule) and up to 0.045 below it for one-parent families (the rule leaves out that relatives
also resolve which allele the genotyped parent transmitted).

## Does RDR bias at a fixed $\theta^\perp$ depend on the profile?

`fam_impute/bench/info_profile.py` attributes the expected Haseman-Elston bias of RDR exactly to
the probands ($b_i=M^{-1}c_i$ with $c_{ia}=\sum_k(PA_aP)_{ik}\Delta\Sigma_{ik}$; the shares add up to
the bias) and groups the shares by $\theta^\perp$ band and profile. Results:
[the calibration section below](#results).

## Results

(Filled in from the benchmark.)

## Code

`falconer/fam_impute/_profile.py` (`InfoProfile`, the theory, the splits), `_engine.py`
(`_plan_profile`, `_assemble_profile`), `methods/lin.py` (`Lin._info_split`), `methods/snipar.py`
and `methods/snipar_lin.py` (`profile_inputs`), `_result.py` (`profile`, `frame()`), `_sink.py`
(`probands.tsv`). Tests: `tests/api/test_fam_impute_profile.py`. Benchmark:
`fam_impute/bench/info_profile.py`.
