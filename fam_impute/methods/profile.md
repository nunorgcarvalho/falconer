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
| `theta_perp_from` | `closed_form` (a linear BLUP), `posterior` (snipar or snipar_rel with `pcov`), `expected` (a block method run with `pcov=false`: the theory below), `mse` (equal-weight `lin_*`, not a BLUP) |
| `tp_nuclear` | the part from the proband's nuclear family (genotyped parents and full sibs; the proband's own children add nothing) |
| `tp_relatives` | the part the other relatives add on top; `tp_nuclear + tp_relatives = theta_perp` |
| `tp_deg2`, `tp_deg3`, `tp_deg4` | `tp_relatives` as successive increments by the relatives' degree to the proband: degree 2, then 3, then 4 and beyond; NaN where the method does not separate them (snipar_rel, glaive's precision form, cascade cells mixed SNP by SNP) |
| `mean_model` | `pooled` or `pc`: the mean the unobserved alleles were filled from; `none` when $m=0$; `mixed` for a cascade cell mixing two |
| `mean_weight` | $m$ |

The increments are nested BLUPs, nuclear first: for glaive the cumulative $\theta^\perp$ of the
proband plus relatives of degree $\le1,\le2,\le3$ (its sidecar `theta_perp_by`), for BLUP `lin_*`
one small solve per class (a strict single-class set, D-0154, puts all of $\theta^\perp$ in its own
column: `lin_FS` nuclear, `lin_eqK` degree $K$). A frequency fallback has all parts zero, `observed` all nuclear.

## Block methods

- **snipar**: everything is nuclear. With `pcov` (the default) $\theta^\perp$ is the posterior
  as before; the mean weight is $1-\theta$, exact for every closed form of snipar's pair
  posterior ([snipar.md](snipar.md)).
- **snipar_rel**: $\theta^\perp$ is the posterior; it is shared out between nuclear family and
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

For snipar_rel, each latent parent $p$ carries a share of the nuclear family's unobserved
alleles (half each in a sibship, all of it for the missing parent of a one-parent family). Her
relatives' message, with $R^2_p$ tempered by $\kappa$,
$R^2_{\rm eff}=\kappa R^2_p/(1-R^2_p+\kappa R^2_p)$, removes the share
$\theta_u=R^2_{\rm eff}/(2-R^2_{\rm eff})$ of an unobserved allele's variance (the analytic rule of
[snipar_rel.md](snipar_rel.md)), and leaves it a mean weight $2(1-s_p)/(2-R^2_{\rm eff})$, with $s_p$
the summed weights of her relatives-only predictor scaled by $R^2_{\rm eff}/R^2_p$. That is the
Gaussian predictor of an allele given the revealed one and the relatives.

**Checks** (`tests/api/test_fam_impute_profile.py`, simulated): the expected $\theta^\perp$ equals
the posterior for a lone child of a genotyped parent (0.409 against 0.409) and is within 0.02 of
it on average for sibships and two-child one-parent families on four chromosomes; the
per-state pair variances measured from the posterior match the tables (0.098 and 0.149 against
0.099 and 0.148 for one-parent pairs); on three-generation clans snipar_rel's expected values are within 0.025 of the
posterior for sibships (above it with grandparents, where the Gaussian message falls short of
the rule) and up to 0.045 below it for one-parent families (the rule leaves out that relatives
also resolve which allele the genotyped parent transmitted).

## Does RDR bias at a fixed $\theta^\perp$ depend on the profile?

`fam_impute/bench/info_profile.py` attributes the expected Haseman-Elston bias of RDR exactly to
the probands ($b_i=M^{-1}c_i$ with $c_{ia}=\sum_k(PA_aP)_{ik}\Delta\Sigma_{ik}$; the shares add up to
the bias) and groups the shares by $\theta^\perp$ band and profile. In short: under pooled
frequencies, yes, through the mean weight; under the PC mean, no. The rule stays $\theta^\perp$
alone ([Results](#results)).

## Results

`pc_downstream`'s setup: `bn05_sparse` medium (seeds 1 and 2) and `mig05_sparse` medium (seed 1),
4,000 probands each, phenotypes from the RDR model, the corrected fit ($R_{pp}+2P$), with and without
10 PCs as covariates. Methods `best` (pooled frequencies), `best_pc`, `glaive` and `glaive[pc]`. The
attributed shares add up to the direct solve in every fit (to $10^{-4}$).

**Total bias at the rule ($\theta^\perp\ge0.02$, about 2,440 kept), `bn05_sparse`, mean of two seeds:**

| method | $v_o$, no PCs | $v_p$, no PCs | $v_o$, PCs | $v_p$, PCs |
|---|---|---|---|---|
| `best` | $-0.012$ | $-0.244$ | $-0.025$ | $-0.035$ |
| `best_pc` | $-0.028$ | $-0.040$ | $-0.007$ | $-0.008$ |
| `glaive` | $-0.104$ | $-0.317$ | $-0.023$ | $-0.025$ |
| `glaive[pc]` | $-0.014$ | $-0.010$ | $-0.015$ | $-0.014$ |

**Does the bias at a fixed $\theta^\perp$ depend on the profile?** Within the kept set, regress each
proband's share $n\,b_i$ of the $v_p$ bias on its profile (`bn05_sparse`, with PCs; $R^2$):

| method | $\theta^\perp$ | + mean weight | + relatives' share |
|---|---|---|---|
| `best` (pooled) | 0.85 | 0.95 | 0.95 |
| `best_pc` | 0.00 | 0.01 | 0.01 |
| `glaive` (pooled) | 0.50 | 0.72 | 0.73 |
| `glaive[pc]` | 0.03 | 0.03 | 0.03 |

(Without PCs: `best` 0.48, 0.73, 0.83; `best_pc` 0.00, 0.01, 0.01.)

- **Pooled frequencies: yes, through the mean weight.** The shares run from $-0.77$ for probands
  with $m=0$ (trios) through $-0.42$ ($m\le0.2$) and $-0.10$ ($0.2$ to $0.3$) to $+0.12$ to $+0.18$
  ($m>0.35$). The ancestry part of $R_{pp}$ is shrunk by $(1-m_i)(1-m_k)$ pair by pair, and one $v_p$
  cannot fit pairs shrunk by different amounts. So the bias comes from the spread of $m$ in the
  kept set, not from high-$m$ probands alone, and the two ends partly cancel. The HB-4 classes
  show the same thing: with PCs, the shares of `best`'s kept probands go from $+0.12$ (degree-3
  imputations) to $-0.76$ (trios).
- **PC mean: no.** Under `best_pc` and `glaive[pc]` the shares are flat at about $-0.005$ in every
  mean-weight band and every HB-4 class with more than a few probands. The profile explains at
  most 1% of their variance, and $\theta^\perp$ explains nothing beyond the threshold.
- `mig05_sparse` (weak structure): every method is within $\pm0.02$ at the rule, and the profile
  explains at most 4% of the shares. There is nothing to fix.

**Rules at equal kept counts** (bias in $v_p$, corrected fit, with PCs; seeds 1 and 2): a mean-weight
cap on top of $\theta^\perp\ge0.02$ against the same number of probands with the highest $\theta^\perp$.

| method | rule | kept | cap | top-$\theta^\perp$ set |
|---|---|---|---|---|
| `best` | $m\le0.4$ | 2,128 / 2,104 | $-0.029$ / $-0.026$ | $-0.031$ / $-0.027$ |
| `best` | $m\le0.35$ | 1,391 / 1,383 | $-0.014$ / $-0.013$ | $-0.018$ / $-0.016$ |
| `best` | $m\le0.3$ | 1,009 / 1,025 | $-0.008$ / $-0.009$ | $-0.010$ / $-0.010$ |
| `best_pc` | none | 2,471 / 2,409 | $-0.009$ / $-0.008$ | |

Under pooled frequencies the cap beats a stricter $\theta^\perp$ cut at equal counts in both seeds,
but only by 0.001 to 0.004. Most of the gain comes from keeping fewer probands, whichever rule picks
them. To get `best` down to `best_pc`'s level, the cap drops 60% of the kept probands. `best_pc`
gets there with all of them. Under `best_pc` the cap is no better than a count-matched $\theta^\perp$
set (without PCs it is worse).

**Conclusion.** The rule stays one number: $\theta^\perp\ge0.02$. What else the bias depends on is
the mean model, and the profile records it (`mean_model`, `mean_weight`). The fix is a mean model
that tracks ancestry (`best_pc`, `glaive[pc]`), or PCs as fixed effects; it is not a second
threshold. Use the profile as a diagnostic: kept probands whose `mean_model` is `pooled` and whose
`mean_weight` varies widely mean the run's $v_p$ (and to a lesser degree $v_o$) carries this bias
under population structure. Bench: `fam_impute/bench/info_profile.py`, about 1 CPU-h for the three
runs.

## Code

`falconer/fam_impute/_profile.py` (`InfoProfile`, the theory, the splits), `_engine.py`
(`_plan_profile`, `_assemble_profile`), `methods/lin.py` (`Lin._info_split`), `methods/snipar.py`
and `methods/snipar_rel.py` (`profile_inputs`), `_result.py` (`profile`, `frame()`), `_sink.py`
(`probands.tsv`). Tests: `tests/api/test_fam_impute_profile.py`. Benchmark:
`fam_impute/bench/info_profile.py`.
