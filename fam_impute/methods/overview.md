# fam_impute: overview of the methods

`falconer.fam_impute` imputes what is not genotyped in a family: the parents of a genotyped
proband, any latent member of a pedigree, and effect-weighted sums of these (genetic values).
It is a registry of methods that share one input model, one streaming engine and one result
(`FamImputeResult`, `NodeImputeResult`). This page sets the notation and the accuracy measures
that every other explainer uses, and maps the methods.

## Notation

- $g_{\ell j}$ is the dosage of person $\ell$ at SNP $j$, counting Falconer's A1 allele, on
  $[0,2]$. $p_j$ is the A1 frequency and $\sigma_j^2=2p_j(1-p_j)$. $\mu_{\ell j}=\mathbb E[g_{\ell j}]$
  is $2p_j$, or an ancestry-specific value under the PC mean ([frequency.md](frequency.md)).
- The target of a proband $i$ with mother $m$ and father $f$ is the **mean parent**
  $T_i=\tfrac12(G_m+G_f)$ on $[0,2]$. What is stored is the **parental sum** $S_i=2T_i$ on
  $[0,4]$ (`par_sum`). Full sibs share one target in the couple-level methods.
- $\phi_{ab}$ is the kinship coefficient on the pedigree, relative to its founders, and
  $K=2\Phi$ is the relationship matrix. Under the **kinship model**, which every method except
  snipar assumes,
  $$\mathrm{Cov}(g_a,g_b)=2\phi_{ab}\,\sigma^2,\qquad
    \mathrm{Var}(T)=\tfrac12(\phi_{mm}+\phi_{ff}+2\phi_{mf})\,\sigma^2 .$$
  Everything below is in $\sigma^2$ units, so for an outbred, unrelated couple
  $\mathrm{Var}(T)=\tfrac12$.
- The degree of a relative is $d=\mathrm{round}(-\log_2\phi-1)$: 1 for a parent, child or full sib,
  2 for a half sib, grandparent or aunt, 3 for a first cousin, and so on
  (`_kinship.degree_of_kinship`).

**What the kinship model assumes.** Random mating, no population structure beyond the mean,
loci treated one at a time, and Mendelian transmission. Genotypes are then treated as
Gaussian with these first two moments; the linear predictors below are the best *linear*
predictors whether or not the Gaussian approximation holds. Assortative mating and structure
are not modeled yet (see [Extension points](#extension-points)).

## Accuracy: $\tau^2$, $\theta$, $\theta^\perp$ and $P$

For a target $t$ with covariance vector $s$ to the observed genotypes $g_A$ and relationship
matrix $K_{AA}$ among them, the best linear predictor and its error variance are
$$\hat T=\mu_T+s^\top K_{AA}^{-1}(g_A-\mu_A),\qquad \tau^2=\mathrm{Var}(T)-s^\top K_{AA}^{-1}s .$$
Every plan reports, per target,
$$\theta=1-\frac{\tau^2}{\mathrm{Var}(T)},\qquad \theta^\perp=1-\frac{\tau^2}{\tau^2_{\rm self}},\qquad
  \tau^2_{\rm self}=\mathrm{Var}(T)-\frac{\mathrm{Var}(T)^2}{1+F_{\rm child}},$$
where $\tau^2_{\rm self}$ is the error variance from the proband's own genotype alone and
$F_{\rm child}=\phi_{mf}$ is the proband's inbreeding (`_plan.parent_moments`). For an outbred
couple $\tau^2_{\rm self}=\tfrac14$, so $\theta^\perp=2\theta-1$, glaive's formula.

- $\theta$ is the squared correlation of the BLUP with the truth. The lone proband already gives
  $\theta=\tfrac12$.
- $\theta^\perp$ is the accuracy *beyond* what is collinear with the proband's own genotype:
  0 for the lone proband, 1 for a trio. This is what RDR and direct-effect estimates need,
  since they already condition on the proband. Falconer's RDR path leaves out probands with
  $\theta^\perp$ below 0.02 by default ([rdr.md](rdr.md)).
- $P$ is the posterior covariance of the targets, $P=M-SK^{-1}S^\top$ for targets solved
  together ($M$ their prior covariance, $S$ their covariances with $g_A$). $\tau^2=\mathrm{diag}\,P$.
  Since the BLUP satisfies $\mathrm{Cov}(\hat T)=M-P$, a consumer that forms second moments of
  imputed parents (RDR's parental relatedness $R_{pp}$) can correct them with $P$
  (`impute(..., pcov=True)` returns it as sparse block-diagonal CSR).

Equal-weight `lin_*` ([linear.md](linear.md)) is not a BLUP. Its `tau2` is its mean squared
error, and its $\theta$ is $1-\mathrm{MSE}/\mathrm{Var}(T)$, which is not a squared correlation and
can be near zero. snipar and snipar_rel are nonlinear: their `pcov` holds each family's posterior
variance averaged over SNPs, the same correction for $R_{pp}$ ([snipar.md](snipar.md), "Posterior
variance"), and their $\tau^2$ is that average, with $\theta$ and $\theta^\perp$ from it, so every
method's accuracies are on one scale (`best` included; a proband whose SNPs two methods share
gets the SNP average). Without `pcov` they report the expected values. Each result also carries
an **information profile** per proband: $\theta^\perp$ split between the nuclear family and the
other relatives, the mean model, and the **mean weight**, the share of $\hat T$ taken from the mean
model rather than from genotypes ([profile.md](profile.md)).

### Berkson versus classical error

A BLUP is a conditional expectation (exactly so under the Gaussian model), so
$T=\hat T+e$ with $e$ uncorrelated with $\hat T$ and with everything $\hat T$ was computed
from, the proband included. This is **Berkson** error: the slope of the truth on the estimate
is 1. Regressing an outcome on $(g_i,\hat T_i)$ in place of $(g_i,T_i)$ then gives unbiased
coefficients, which is why direct-effect and RDR analyses want BLUP-weighted imputations.
An equal-weight average is a noisy version of $T$ with the wrong scale (**classical**-type
error, slope $\neq1$): for $N$ full sibs the slope is $N/(N+1)$, so downstream coefficients
are biased even though the correlation with $T$ is the same as the BLUP's.

## Missing calls

A missing call is filled with its expected dosage $\mu$ ($2p$, never $p$). In centered form
that is 0, which is how the engine decodes, so every linear method fills missing calls without
a special case (`_fill`, [observed.md](observed.md)). Equal-weight `lin_*` is the one exception:
it renormalizes over the members called at each SNP.

## The method map

| key | explainer | imputes from | what it assumes |
|---|---|---|---|
| `observed` | [observed.md](observed.md) | both parents genotyped | nothing beyond the fill rule |
| `af_pop`, `af_pc` | [frequency.md](frequency.md) | frequencies only | the mean model |
| `uaf_pop`, `uaf_pc` | [frequency.md](frequency.md) | the proband | kinship model, outbred couple, mean model |
| `lin_FS`, `lin_eqK`, `lin_leqK` | [linear.md](linear.md) | relatives of a degree class | kinship model; BLUP weights or h2est's equal weights |
| `glaive` | [gaussian.md](gaussian.md) | every genotyped relative within the degree cap | kinship model, a known pedigree (or pedImpute's moments) |
| `snipar` | [snipar.md](snipar.md) | genotyped sibs and/or one parent, with IBD | Mendelian transmission, HWE at the pooled frequency |
| `snipar_pc` | [snipar_pc.md](snipar_pc.md) | as snipar | as snipar, with ancestry-specific frequencies |
| `snipar_rel` | [snipar_rel.md](snipar_rel.md) | as snipar, plus the latent parents' other genotyped relatives | snipar's likelihood; a tempered Gaussian (kinship-model) prior from the relatives |
| `transmission` | [transmission.md](transmission.md) | every genotyped relative within the degree cap, with haplotype-level IBD segments along the genome | Mendelian transmission with recombination (Haldane), a known pedigree, HWE at the pooled frequency, segments taken as given |
| `best` | [best.md](best.md) | transmission with segments in cM; else per SNP and allele: the children (snipar_rel), relatives, frequencies | those of the method that served it |
| `best_proband` | [best.md](best.md) | the first method that covers each proband (snipar in snipar_rel's slot) | those of the method that served it |

Inputs from pedImpute (expected or realized kinship, mixtures over pedigrees, soft pair
membership) are in [pedimpute_input.md](pedimpute_input.md); dense biobank cohorts in
[dense_cohorts.md](dense_cohorts.md); genetic values in [genetic_values.md](genetic_values.md).

**When to use which.** The default is `best` (`impute(geno, fam)`): `transmission` whenever the
run gives a pedigree and haplotype IBD segments in cM (D-0167; its tilt on once the rare-SNP fix lands, D-0168), and otherwise
`snipar_rel` with the exact Mendelian prior where it covers a proband, glaive and the frequency
methods elsewhere ([best.md](best.md)). When the run has PCs (`pcs=` or a PC mean) `best` runs every
relatives-based member on the PC mean (D-0115); `best:mean=pop` opts out.

- Simulations and known pedigrees: `best` (or `glaive` alone). It uses every relative and returns
  $\theta^\perp$ per relationship class.
- Sibships and one-parent families with IBD: `snipar` uses locus-specific IBD sharing, which a
  linear method cannot; `snipar_rel` adds the parents' other genotyped relatives for the alleles
  the children do not reveal. They cover only those two configurations, so run them inside
  `best` (which uses `snipar_rel`).
- Reproducing h2est: the `lin_*` keys with `weights=equal` (except where a proband has genotyped
  children: lin never uses offspring, and there is no `lin_eq1`). With BLUP weights (the default)
  they are the BLUP over the strict class set, one target per proband: the proband and one
  relative class, no parents and no other class (D-0154, [linear.md](linear.md)).
- Pair tables without a pedigree (pedImpute's output): `glaive` or BLUP `lin_*` on
  `FamilyGraph.from_structure`.

`fam_impute.plan(fam, method)` returns the weights and accuracies of a linear method without
genotypes: the cheap way to tabulate $\theta$ and $\theta^\perp$ by configuration before a run.

## Extension points

Neither assortative mating nor population structure is modeled yet. The code has two places for
them:

- **Mean model.** Structure enters as an ancestry-specific mean; the PC mean is the first such
  model ([frequency.md](frequency.md)). The covariance stays pooled under it.
- **Covariance model.** All linear methods take their weights from the kinship model. Under
  assortative mating the per-locus moments barely change, but genetic values do, because
  assortative mating creates LD among causal loci. The planned extension is a BLUP at the
  genetic-value level with covariances from popstatgensim
  ([genetic_values.md](genetic_values.md)).

## Benchmark populations

The benches in `fam_impute/bench/` simulate with popstatgensim population profiles, not by hand:
each population of `vs_popstatgensim.POPS` is a profile plus a `generations` ascertainment
profile (the share of each of the last generations that is genotyped), with the genome and the
trait filled in as slots. All are version 1 of the generic profiles
(popstatgensim `docs/profiles/authoring.md`, section 10).

| `POPS` key | population profile | `generations(fractions=...)` |
|---|---|---|
| `rm` | `random_mating@1` | 0.2, 0.35, 0.6 |
| `rm_unl` | `random_mating@1(track_origin=True, keep_genotypes="all")`, unlinked sites | 0.2, 0.35, 0.6 |
| `bn005`, `bn05` | `demes@1(fst=0.005 / 0.05, migration=0)` | 0.2, 0.35, 0.6 |
| `mig05` | `demes@1(fst=0.05, migration=0.2)` | 0.2, 0.35, 0.6 |
| `am3`, `am6` | `assortative@1(r=0.3 / 0.6)`, 8 generations | 0.2, 0.35, 0.6 |
| `dense` | `random_mating@1(offspring_pmf=DISPERSED)` | 0.1, 0.5, 1.0 |
| `bn05_sparse`, `mig05_sparse` | `demes@1` as above, 4 times the size | 0.03, 0.06, 0.12 |

`j0_headroom.py` uses `rm`, `dense` and `bn05_sparse` the same way and the `ukb_like@3` simulation
profile for its UK Biobank-like cohort. The population draws its own random numbers from the
seed; the cohort is sampled with the seed plus 1000.

Every bench writes a record of what it simulated next to its output: the popstatgensim commit and
version, and for the population and the ascertainment the profile label with its version, digest,
parameters and seeds (`profiles_*.json`, `*_profiles_*.json` or `*.profiles.json`; a `profiles` key
in the JSON outputs of the transmission benches and `j0b_contradictions.py`). Rerun with that
commit, those profiles and seeds to reproduce a run.

## Code

`falconer/fam_impute/`: `_plan.py` (`LinearPlan`, `parent_moments`, `accuracy`),
`_engine.py` (`impute`, `plan`), `_registry.py` (keys, coverage tokens, cascades),
`_result.py` (`FamImputeResult`, `NodeImputeResult`), `methods/*.py` (one module per method).
The design these pages follow is `notes/fam_impute/fam_impute_design.md` (revision 1).
