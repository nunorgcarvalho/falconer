# `snipar_lin`: snipar with the relatives' prior

`snipar_lin` imputes the latent parents of a sibship or a one-parent family as snipar does, and
fills the parental alleles the children do not reveal from the parents' other genotyped
relatives (grandparents, aunts and uncles, cousins) instead of from the allele frequency. It is
the snipar+glaive hybrid of the design note (`notes/fam_impute/hybrid_design.md`, there called
`snipar_rel`; renamed by decision D-0062: "lin" for the linear, BLUP-type prediction from
relatives that it shares with glaive). It is the slot of `best` that covers sibships and
one-parent families ([best.md](best.md)).

**Terms.** A *nuclear family* is a couple and their children; a *family* is the whole related
network. A *latent* parent is not genotyped. A parent's *eligible relatives* are the genotyped
members of the family except the couple's genotyped children and their descendants.

## The model

At one locus, given the latent parents' genotypes, the nuclear family's genotyped children are
independent of every relative who does not descend from them (Mendelian transmission is Markov).
So the posterior factorizes:
$$\Pr(G_M,G_F\mid D_{\rm sib},D_{\rm rel})\ \propto\ \underbrace{L(G_M,G_F)}_{\text{snipar's likelihood}}\ \times\ \underbrace{\pi(G_M,G_F)}_{\text{the relatives' prior}} .$$
snipar is the case $\pi=\mathrm{HWE}(f)\otimes\mathrm{HWE}(f)$. `snipar_lin` keeps $L$ (the
children's genotypes, their IBD states, a genotyped parent, shared haplotypes in phased mode) and
changes only $\pi$. The imputed parental sum is the posterior mean of $G_M+G_F$, its variance the
posterior variance, both exact given the prior. In plain terms:

- alleles the children reveal are snipar's: where $L$ pins an allele, the prior cannot move it
  (at an IBD0 locus of two children the sum is $g_1+g_2$, as in snipar);
- alleles they do not reveal (the untransmitted allele of a parent at an IBD2 locus, both
  untransmitted alleles in a one-child family, everything where there is no usable IBD) follow
  the relatives' law of that parent, given the alleles the children show;
- the relatives also say which parent an observed allele came from, without double counting:
  they enter once, through $\pi$, and the children never enter $\pi$;
- with no eligible relative, $\pi$ is Hardy-Weinberg and `snipar_lin` equals snipar with backup,
  cell by cell.

**The prior** (`_messages.py`, task HB-2). For each latent parent $p$, glaive's machinery gives the
best linear predictor of her genotype from her eligible relatives within `degree` (default 3), in
$\sigma$ units: mean $m_p$ and variance $v_p=\sigma^2(V_p-c^\top K^{-1}c)$, with
$R_p^2=c^\top K^{-1}c/V_p$ the share of her genotype variance the relatives explain (1/4 for one
aunt or one grandparent, 1/2 for both grandparents, 1/16 for a cousin of the children). The
Gaussian posterior divided by the Gaussian prior is the relatives' likelihood of $G_p$, tempered
by $\kappa=0.8$ and multiplied into Hardy-Weinberg proportions:
$$\pi_p(k)\propto\mathrm{HWE}_f(k)\,\exp\{\kappa(\eta_pk-\tfrac12\Lambda_pk^2)\},\qquad
\Lambda_p=\frac1{v_p}-\frac1{V_p\sigma^2},\quad \eta_p=\frac{m_p}{v_p}-\frac{\mu_p}{V_p\sigma^2}.$$
A related couple gets the joint $2\times2$ message on the $3\times3$ grid; a one-parent family
gets the missing parent's prior given the genotyped parent. A relative whose call is missing at
a SNP is left out of the message there (`missing='exact'`). On a pedImpute `FamilyStructure` or a
mixture of pedigrees the same message comes from the moment tables (mixed over the pedigrees).

**The posterior** (`_snipar_lik.py`, task HB-1) follows snipar's core branch by branch: the pairs of
one IBD state (IBD0 if any, else IBD1, else IBD2, self pairs for a child whose partner's call is
missing), each pair's exact posterior under the prior, averaged; the phased branches sum over
which parent carries the shared haplotype; the backup (no IBD information) is the exact
posterior given all children. With HB-1's tables the contraction is 9 products per pair (3 in a
one-parent family). The fork's core still runs on every block: it infers IBD when `ibd='infer'`,
and the couples without relatives keep its value.

**What it assumes.** snipar's likelihood (true IBD states, no genotyping error; a
Mendelian-inconsistent pair makes the cell NaN). A prior that is Gaussian, tempered, in
expected kinship (no local IBD with the relatives: "kinship mode"; "descent mode", phased IBD
between children and relatives, is a later design, D-0065), on a Hardy-Weinberg base at the run's
pooled frequency (random mating, no structure). In a one-parent family at a SNP where the
parent's call is missing, the core uses the no-parent branch; her side's prior there is
Hardy-Weinberg.

## The exact prior (`prior='peel'`)

The Gaussian message is a linear summary of the relatives, and $\kappa$ exists only because it
is too sharp: a relative's true information about a parent is a mixture over the IBD states she
shares with that parent, which a Gaussian cannot represent. With a known pedigree the prior can
be computed exactly instead (`_peel.py`, design section 2.5, task HB-5). At one locus,
$\Pr(G_M,G_F,D_{\rm rel})$ is a pedigree likelihood: Hardy-Weinberg founders, Mendelian
transmissions, and the relatives' calls as evidence. Summing out the latent relatives by
variable elimination (Elston-Stewart on a tree, a small junction tree on a loop) gives the
$3\times3$ prior with no approximation and no $\kappa$.

- **Which relatives.** The same as the Gaussian prior's: genotyped relatives within `degree` of a
  latent parent, without the couple's genotyped children and their descendants. A genotyped
  parent of a one-parent family is not evidence (she is in $L$): the prior is the joint table of
  both parents, which the posterior conditions on her call, or uses as is where her call is
  missing.
- **The subpedigree.** The ancestors of the couple and of the evidence, restricted to nodes within
  `degree` of a latent parent (`ancestors='degree'`, the default). A parent outside that set
  stays in as a founder whose own parents are not visited, so her children remain full sibs;
  what the restriction drops is relatedness through ancestors beyond `degree` (background
  kinship, distant loops), which the evidence set leaves out too. `ancestors='all'` takes the
  whole ancestry; `'auto'` checks the restricted subpedigree's implied kinships against the
  graph's and takes the whole ancestry where they differ. Latent founders with one child are
  summed out, and nodes not connected to the couple dropped; both are exact.
- **Exact where the Gaussian prior approximates.** Missing calls (a relative's evidence is all
  ones at that SNP), an inbred parent, a related couple (their correlation comes out of the
  pedigree), MZ twins (one node, the members' calls multiplied).
- **Cost.** Per couple and block, one elimination over its subpedigree (24 nodes and 11
  relatives on average in the psgs populations), vectorized over the block's SNPs. Couples with
  identical subpedigrees are batched, but in a real population almost every couple's is unique,
  so the cost is a Python loop over couples. A tree has width 3; loops widen it; a couple wider
  than `max_width` (7) keeps the Gaussian prior (`diagnostics['snipar_lin']['peel']
  ['n_fallback']`).
- **Mendelian errors.** If the relatives' calls cannot all be true at a SNP, the prior there is
  Hardy-Weinberg (counted, `inconsistent_cells`); there is no genotyping-error model.
- **Input.** A pedigree: `from_pedigree`, `from_parents`, `from_table`, or `from_pairs` (whose
  latent nodes are pedigree nodes). Moment tables (`from_structure`) and ensembles are refused:
  use `prior='gauss'` there.

Measured: see "Measured" below (HB-5).

## Use

```python
from falconer import fam_impute as fi
res = fi.impute(geno, fam, 'snipar_lin', ibd=segments, pos=pos, chrom=chrom, per_parent=True)
res = fi.impute(geno, fam, 'best', ibd='infer', cm=cm)        # snipar_lin inside the cascade
```

| parameter | default | meaning |
|---|---|---|
| `backup` | true | the no-IBD branch (D-0062); false leaves those SNPs NaN, as plain snipar |
| `kappa` | 0.8 | tempering of the message; 0 switches the prior off (snipar with backup) |
| `degree` | 3 | relatives within this degree of a latent parent; `none`: the pedigree component |
| `form` | covariance | or `precision` (a pedigree known as a whole) |
| `max_relatives` | 200 | cap on one couple's conditioning set |
| `missing` | exact | a relative's missing call leaves her out at that SNP; `fill`: her call is $2p$ |
| `prior` | gauss | the relatives' prior: `gauss` (the tempered Gaussian message) or `peel` (exact, needs a pedigree; below) |
| `max_width` | 7 | `prior=peel`: couples whose elimination needs a wider table keep the Gaussian prior |
| `ancestors` | degree | `prior=peel`: the subpedigree's ancestry, `degree`, `all` or `auto` (above) |
| `phased`, `half_window`, `ibd_threshold`, `pcov` | as snipar | |

Coverage and run inputs are snipar's ([snipar.md](snipar.md)): one parent genotyped, or two or
more genotyped sibs with no genotyped parent (with IBD in the run). A lone child with no
genotyped parent is not covered: the Gaussian prior gains nothing over glaive there (design 6.2),
so `best` gives it to glaive.

## Outputs

- `par_sum`: the posterior mean of the parental sum (0..4);
- `target_mother`, `target_father` (with `per_parent=True`): the posterior's two margins, which
  differ once the sides' priors differ (a maternal aunt informs the mother); they sum to
  `par_sum`; the genotyped parent's own call in a one-parent family;
- `pcov`: per couple, the SNP average of the per-cell posterior variance of the mean parent in
  $\sigma^2$ units, $P_{tt}=\frac1n\sum_j\bar V_{tj}/(4\sigma_j^2)$ (snipar's definition, now
  under the relatives' prior); RDR's $R_{pp}+2P$ correction applies unchanged;
- `tau2` $=P_{tt}$, `theta` $=1-\tau^2/\mathrm{Var}(T)$, `theta_perp` $=1-\tau^2/\tau^2_{\rm self}$,
  filled by the engine after the pass, on the same scale as the linear methods';
- `gv_var` with `betas=`: $\sum_j\beta_j^2\bar V_{tj}$ (parental-sum scale, loci in linkage
  equilibrium; [genetic_values.md](genetic_values.md));
- `diagnostics['snipar_lin']['relatives']`: per couple the messages' `r2` (mother, father; NaN
  for a genotyped parent) and `n_relatives`, the number of couples with relatives, and the
  message plan's own counts; `['pcov']['mismatch_cells']` counts cells of couples without
  relatives where the recomputed posterior differs from the core (0 in every test).

## Checks

Tests (`tests/api/test_fam_impute_snipar_lin.py`, simulated): equality with `snipar:backup=true`
on nuclear families only (values, per-parent values and pcov, unphased and phased, 3% missing
calls; with `backup=false` equality with `snipar`); on three-generation clans, lower error than
snipar wherever a latent parent has relatives and the same error where none has, realized over
reported error within 12% per configuration; margins summing to `par_sum`; identical results
across block sizes and threads; a genotyped grandchild of the couple changes nothing; `kappa=0`
gives snipar.

## Measured

Simulated three-generation clans (task HB-3's check, `notes/fam_impute/hb3_check/` in thesisMgr):
one 100 cM chromosome of 2,000 SNPs, frequencies uniform on 0.05 to 0.95, true sib IBD, 150
couples per configuration, unphased; $\theta=1-$ realized mean squared error of the mean parent
over $\mathrm{Var}(T)$ ($\sigma^2$ units). "design" is the single-locus simulation of the design
note (Table A1: snipar, glaive, the tempered Gaussian prior); "removed" the share of snipar's
error that `snipar_lin` removes; "ratio" realized over reported error (`pcov`).

| nuclear family | relatives (mother's side, father's side) | design | snipar | glaive | snipar_lin | removed | ratio | $R^2$ |
|---|---|---|---|---|---|---|---|---|
| two children | none | | 0.721 | 0.661 | 0.721 | 0% | 1.001 | 0 |
| two children | aunt, aunt | 0.724, 0.700, 0.757 | 0.732 | 0.704 | 0.764 | 11.8% | 1.023 | 1/4 |
| two children | aunt, none | 0.724, 0.681, 0.738 | 0.742 | 0.694 | 0.757 | 5.7% | 1.000 | 1/4 |
| two children | two aunts, two aunts | 0.725, 0.714, 0.770 | 0.737 | 0.719 | 0.771 | 12.9% | 1.100 | 1/3 |
| two children | grandparents, grandparents | 0.723, 0.751, 0.804 | 0.726 | 0.749 | 0.804 | 28.6% | 1.014 | 1/2 |
| two children | grandparents, none | 0.725, 0.701, 0.758 | 0.734 | 0.706 | 0.764 | 11.3% | 1.013 | 1/2 |
| two children | cousin, cousin | 0.724, 0.673, 0.731 | 0.722 | 0.670 | 0.729 | 2.7% | 0.999 | 1/16 |
| one child + father | aunt (mother's side) | 0.700, 0.728, 0.752 | 0.705 | 0.732 | 0.759 | 18.2% | 1.002 | 1/4 |
| one child + father | grandparents (mother's side) | 0.698, 0.799, 0.810 | 0.703 | 0.800 | 0.812 | 36.5% | 1.021 | 1/2 |
| one child + father | cousin (mother's side) | 0.699, 0.681, 0.711 | 0.704 | 0.680 | 0.715 | 3.8% | 1.000 | 1/16 |
| two children + father | aunt (mother's side) | 0.822, 0.786, 0.854 | 0.827 | 0.789 | 0.858 | 17.9% | 1.007 | 1/4 |
| three children | aunt, aunt | 0.856, 0.770, 0.872 | 0.864 | 0.773 | 0.877 | 9.8% | 1.030 | 1/4 |

- The gains match the design's single-locus simulation and the analytic rule
  $\theta_u=R_p^2/(2-R_p^2)$ per unrevealed allele; the messages' $R^2$ equal the analytic values.
- snipar_lin beats both snipar and glaive in every configuration, including where glaive beats
  snipar (grandparents).
- Calibration: realized over reported error 1.00 to 1.03, except two aunts on each side (1.10):
  the tempered prior is still a little too sharp with several relatives per side. HB-4
  recalibrates $\kappa$ (design 2.4: a $\kappa(R^2)$ table if one value does not fit).
- Phased (same data, `phased=`): every configuration gains 2.6% to 31% of snipar's error, ratio
  0.99 to 1.04, 1.10 again with two aunts per side.
- `best` against `best_proband` on these clans (150 lone children with aunts go to glaive in
  both): mean $\theta$ 0.779 against 0.746, $\theta^\perp$ 0.557 against 0.492 (unphased).

**Cost.** On those data (7,650 genotyped rows, 3,450 couples, 2,000 SNPs, one thread): snipar with
backup and `pcov` 6.6 s, snipar_lin 25 s (phased: 15 s and 47 s). Profiled at a smaller size: a
one-time message plan (the relatives' kinship), then per block the relatives' priors (the 3x3
tilt), HB-1's posterior and the core in comparable shares, so about two to three times snipar
with `pcov` per SNP. Peak memory of the check job 1.9 GB.

## Code

`falconer/fam_impute/methods/snipar_lin.py` (`SniparLin.prepare`, `_prior`, `impute_block`);
`_messages.py` (the prior), `_snipar_lik.py` (the posterior), `methods/snipar.py` (the core
call, coverage, IBD). Tests: `tests/api/test_fam_impute_snipar_lin.py`.
