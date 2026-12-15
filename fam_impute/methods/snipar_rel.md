# `snipar_rel`: snipar with the relatives' prior

`snipar_rel` imputes the latent parents of a sibship or a one-parent family as snipar does, and
fills the parental alleles the children do not reveal from the parents' other genotyped
relatives (grandparents, aunts and uncles, cousins) instead of from the allele frequency. It is
the snipar+glaive hybrid of the design note (`notes/fam_impute/hybrid_design.md`, where it is
called `snipar_rel`; it was `snipar_lin` from decision D-0062 until D-0112 restored the name,
with the priors renamed `mendelian` (was `peel`) and `linear` (was `gauss`)). With the exact
Mendelian prior it is `best`'s imputation of missing parents (D-0112): the slot of `best`
that covers sibships and one-parent families when the run gives no haplotype IBD segments in cM;
with segments, `best` runs `transmission` first (D-0167, [best.md](best.md)).

**Terms.** A *nuclear family* is a couple and their children; a *family* is the whole related
network. A *latent* parent is not genotyped. A parent's *eligible relatives* are the genotyped
members of the family except the couple's genotyped children and their descendants.

## The model

At one locus, given the latent parents' genotypes, the nuclear family's genotyped children are
independent of every relative who does not descend from them (Mendelian transmission is Markov).
So the posterior factorizes:
$$\Pr(G_M,G_F\mid D_{\rm sib},D_{\rm rel})\ \propto\ \underbrace{L(G_M,G_F)}_{\text{snipar's likelihood}}\ \times\ \underbrace{\pi(G_M,G_F)}_{\text{the relatives' prior}} .$$
snipar is the case $\pi=\mathrm{HWE}(f)\otimes\mathrm{HWE}(f)$. `snipar_rel` keeps $L$ (the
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
- with no eligible relative, $\pi$ is Hardy-Weinberg and `snipar_rel` equals snipar with backup,
  cell by cell.

**The linear prior** (`prior='linear'`, `_messages.py`, task HB-2; the default only for inputs
with no pedigree, see `prior` below): a Gaussian message. For each latent parent $p$, glaive's machinery gives the
best linear predictor of her genotype from her eligible relatives within `degree` (default 3), in
$\sigma$ units: mean $m_p$ and variance $v_p=\sigma^2(V_p-c^\top K^{-1}c)$, with
$R_p^2=c^\top K^{-1}c/V_p$ the share of her genotype variance the relatives explain (1/4 for one
aunt or one grandparent, 1/2 for both grandparents, 1/16 for a cousin of the children). The
Gaussian posterior divided by the Gaussian prior is the relatives' likelihood of $G_p$, tempered
by $\kappa=0.7$ and multiplied into Hardy-Weinberg proportions:
$$\pi_p(k)\propto\mathrm{HWE}_f(k)\,\exp\{\kappa(\eta_pk-\tfrac12\Lambda_pk^2)\},\qquad
\Lambda_p=\frac1{v_p}-\frac1{V_p\sigma^2},\quad \eta_p=\frac{m_p}{v_p}-\frac{\mu_p}{V_p\sigma^2}.$$
A related couple gets the joint $2\times2$ message on the $3\times3$ grid; a one-parent family
gets the missing parent's prior given the genotyped parent. A relative whose call is missing at
a SNP counts as the mean $2p$ (`missing='fill'`, the default, as in glaive; `missing='exact'` leaves her out of the message there). On a pedImpute `FamilyStructure` or a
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
pooled frequency (random mating, no structure; see "The PC mean" below for `mean='pc'`). In a one-parent family at a SNP where the
parent's call is missing, the core uses the no-parent branch; her side's prior there is
Hardy-Weinberg.

## The exact Mendelian prior (`prior='mendelian'`)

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
- **Cost.** Per couple and block, one elimination over its subpedigree (26 nodes and 11
  relatives on average in the psgs populations), vectorized over the block's SNPs. Couples with
  identical subpedigrees are batched, but in a real population almost every couple's is unique,
  so the cost is a Python loop over couples. A tree has width 3; loops widen it; a couple wider
  than `max_width` (7) keeps the linear prior (`diagnostics['snipar_rel']['mendelian']
  ['n_fallback']`).
- **Mendelian errors.** If the relatives' calls cannot all be true at a SNP, the prior there is
  Hardy-Weinberg (counted, `inconsistent_cells`); there is no genotyping-error model.
- **Input.** A pedigree: `from_pedigree`, `from_parents`, `from_table`, or `from_pairs` (whose
  latent nodes are pedigree nodes). Moment tables (`from_structure`) and ensembles carry no
  single pedigree: the default `prior='auto'` (since 2026-12-07) gives them the linear prior
  with no error, while an explicit `prior='mendelian'` on them raises. `prior='linear'` stays
  available on a pedigree; `diagnostics['snipar_rel']['prior']` records the prior used.

Measured: see "Measured" below (HB-5).

## The PC mean (`mean='pc'`)

By default (`mean='pop'`) every frequency `snipar_rel` uses is the run's pooled one, also when
the run has the PC mean (`MeanModel.pc`, `pcs=`; inside `best` such a run uses `mean='pc'`,
D-0115, [best.md](best.md)): the core's, the Hardy-Weinberg base of both
priors, and the center of each relative in the linear prior. With `mean='pc'` (label
`snipar_rel[pc]`; the run must have the PC mean, as for `glaive:mean=pc`) each comes from the PC
mean's per-individual frequencies (task-20261209-002538 checked this for D-0112):

- the core runs on `snipar_pc`'s frequencies ([snipar_pc.md](snipar_pc.md)): each genotyped row
  at her own, the latent parents of a sibship at their shrunk ancestry scores, a one-parent
  family's missing parent at hers;
- each latent parent's Hardy-Weinberg base is at her own frequency (her node's design);
- the linear prior centers each relative at her own frequency and each parent's prior mean at
  hers; its genotype variance is at the mean of the two parents' frequencies;
- the Mendelian prior puts each founder of the subpedigree at her own frequency, and the unknown
  parent of a node with one parent in the subpedigree at that parent's. A latent node with no
  genotyped child has no ancestry information in the PC mean (its score is the population
  mean), so for these founders the design is the mean of its children's that have one, from
  the youngest generation up: a latent grandparent carries the ancestry her grandchildren
  show. Without this step the Mendelian prior kept most of the pooled frequency's error along
  the ancestry axis in the bn05 population.

A couple without relatives gets `snipar_pc`'s value. Not available on an ensemble. In a
two-deme test (tests/api/test_fam_impute_snipar_rel.py) it lowers the error of the mean parent by
8% and removes over 95% of the error along the deme axis that the pooled frequency leaves.

## Use

```python
from falconer import fam_impute as fi
res = fi.impute(geno, fam, 'snipar_rel', ibd=segments, pos=pos, chrom=chrom, per_parent=True)
res = fi.impute(geno, fam, 'best', ibd='infer', cm=cm)        # snipar_rel inside the cascade
```

| parameter | default | meaning |
|---|---|---|
| `backup` | true | the no-IBD branch (D-0062); false leaves those SNPs NaN, as plain snipar |
| `kappa` | 0.7 | tempering of the message; 0 switches the prior off (snipar with backup) |
| `degree` | 3 | relatives within this degree of a latent parent; `none`: the pedigree component |
| `form` | covariance | or `precision` (a pedigree known as a whole) |
| `max_relatives` | 200 | cap on one couple's conditioning set |
| `missing` | fill | a relative's missing call is $2p$ (glaive's convention); `exact`: it leaves her out at that SNP |
| `prior` | auto | the relatives' prior: `auto` is `mendelian` when a pedigree is given and `linear` otherwise (moment tables, ensembles; silently); `linear` (the tempered Gaussian message); `mendelian` (exact; an explicit `mendelian` on a moment table or ensemble raises; above) |
| `max_width` | 7 | `prior=mendelian`: couples whose elimination needs a wider table keep the linear prior |
| `ancestors` | degree | `prior=mendelian`: the subpedigree's ancestry, `degree`, `all` or `auto` (above) |
| `mean` | pop | `pc`: the PC mean's per-individual frequencies (above) |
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
- `diagnostics['snipar_rel']['relatives']`: per couple the messages' `r2` (mother, father; NaN
  for a genotyped parent) and `n_relatives`, the number of couples with relatives, and the
  message plan's own counts; `['pcov']['mismatch_cells']` counts cells of couples without
  relatives where the recomputed posterior differs from the core (0 in every test).

## Checks

Tests (`tests/api/test_fam_impute_snipar_rel.py`, simulated): equality with `snipar:backup=true`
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
error that `snipar_rel` removes; "ratio" realized over reported error (`pcov`).

| nuclear family | relatives (mother's side, father's side) | design | snipar | glaive | snipar_rel | removed | ratio | $R^2$ |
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
- snipar_rel beats both snipar and glaive in every configuration, including where glaive beats
  snipar (grandparents).
- Calibration: realized over reported error 1.00 to 1.03, except two aunts on each side (1.10):
  the tempered prior is still a little too sharp with several relatives per side. HB-4
  recalibrates $\kappa$ (design 2.4: a $\kappa(R^2)$ table if one value does not fit).
  HB-4 result: $\kappa=0.7$ (now the default; this table was measured at 0.8) brings the realized
  error to 1.011 times the reported one on average (1.036 at 0.8) with accuracy flat
  (HB-4 report).
- Phased (same data, `phased=`): every configuration gains 2.6% to 31% of snipar's error, ratio
  0.99 to 1.04, 1.10 again with two aunts per side.
- `best` against `best_proband` on these clans (150 lone children with aunts go to glaive in
  both): mean $\theta$ 0.779 against 0.746, $\theta^\perp$ 0.557 against 0.492 (unphased).

**Cost.** On those data (7,650 genotyped rows, 3,450 couples, 2,000 SNPs, one thread): snipar with
backup and `pcov` 6.6 s, snipar_rel 25 s (phased: 15 s and 47 s). Profiled at a smaller size: a
one-time message plan (the relatives' kinship), then per block the relatives' priors (the 3x3
tilt), HB-1's posterior and the core in comparable shares, so about two to three times snipar
with `pcov` per SNP. Peak memory of the check job 1.9 GB.

### The exact Mendelian prior (HB-5)

**Clans** (the data above; `notes/fam_impute/hb5/hb5_clans.py` in thesisMgr): $\theta$ of snipar,
the Gaussian prior at $\kappa$ 0.7 (the value HB-4 chose) and the exact prior, and realized over
reported error.

| nuclear family | relatives | snipar | linear | mendelian | ratio linear | ratio mendelian | phased: linear | mendelian | ratio mendelian |
|---|---|---|---|---|---|---|---|---|---|
| two children | none | 0.726 | 0.726 | 0.726 | 0.998 | 0.998 | 0.746 | 0.746 | 0.998 |
| two children | cousin, cousin | 0.723 | 0.729 | 0.730 | 1.001 | 1.003 | 0.751 | 0.752 | 1.002 |
| two children | aunt, none | 0.731 | 0.745 | 0.747 | 1.002 | 1.001 | 0.765 | 0.766 | 1.000 |
| two children | aunt, aunt | 0.739 | 0.767 | 0.771 | 1.014 | 1.014 | 0.784 | 0.787 | 1.015 |
| two children | two aunts, two aunts | 0.734 | 0.769 | 0.780 | 1.060 | 1.016 | 0.786 | 0.797 | 1.013 |
| two children | grandparents, none | 0.741 | 0.769 | 0.777 | 1.004 | 1.005 | 0.785 | 0.792 | 1.012 |
| two children | grandparents, grandparents | 0.725 | 0.802 | 0.825 | 0.986 | 1.001 | 0.814 | 0.834 | 1.000 |
| three children | aunt, aunt | 0.845 | 0.865 | 0.868 | 0.976 | 0.969 | 0.880 | 0.882 | 0.968 |
| three children | grandparents, grandparents | 0.849 | 0.890 | 0.903 | 0.987 | 1.002 | 0.899 | 0.910 | 1.003 |
| one child + father | cousin (mother's side) | 0.704 | 0.716 | 0.717 | 0.995 | 1.002 | 0.755 | 0.756 | 1.003 |
| one child + father | aunt | 0.705 | 0.760 | 0.766 | 0.966 | 0.976 | 0.787 | 0.792 | 0.981 |
| one child + father | two aunts | 0.704 | 0.768 | 0.780 | 1.025 | 1.006 | 0.792 | 0.804 | 1.007 |
| one child + father | grandparents | 0.703 | 0.811 | 0.830 | 0.978 | 1.007 | 0.826 | 0.848 | 1.005 |
| two children + father | aunt | 0.837 | 0.867 | 0.870 | 0.968 | 0.968 | 0.899 | 0.902 | 0.966 |
| two children + father | grandparents | 0.821 | 0.886 | 0.899 | 0.976 | 1.006 | 0.906 | 0.917 | 1.012 |

- The exact prior is at least as accurate as the Gaussian one in every configuration, most
  where several relatives inform one parent: grandparents (both pairs: 28% to 36% of snipar's
  error removed) and two aunts per side, the cases where one Gaussian $\kappa$ cannot fit.
- Calibration 0.97 to 1.02 everywhere with no tuning, against up to 1.06 for $\kappa$ 0.7.
- Cost on these trees (width 3, 8 distinct shapes): 80 s against 75 s for the Gaussian prior.

**psgs populations** (`fam_impute/bench/vs_popstatgensim.py`, small size, six populations
(rm, am6, bn05, mig05, dense, bn05_sparse) times three seeds, 23,358 snipar-covered probands
with relatives; `fam_impute/bench/hb5_report.py`). Pooled over populations; a class's "closest
relative" is the strongest one on the better-informed side (the bench's relative classes):

| probands | snipar | linear ($\kappa$ 0.7) | mendelian | removed linear | removed mendelian | predicted | calib. linear | calib. mendelian |
|---|---|---|---|---|---|---|---|---|
| all with relatives, unphased | 0.824 | 0.848 | 0.855 | 13.3% | 17.3% | 13.0% | 1.011 | 1.002 |
| one parent genotyped | 0.839 | 0.866 | 0.873 | 16.4% | 20.6% | 14.2% | 1.009 | 1.002 |
| two or more genotyped sibs, no parent | 0.903 | 0.914 | 0.918 | 10.9% | 15.2% | 12.8% | 1.015 | 1.003 |
| one genotyped sib, no parent | 0.726 | 0.755 | 0.765 | 10.7% | 14.2% | 11.1% | 1.011 | 1.003 |
| two or more sibs; closest relative a grandparent; both sides informed | 0.900 | 0.913 | 0.918 | 12.2% | 17.5% | 17.2% | 1.023 | 0.993 |
| two or more sibs; closest relatives two aunts or uncles; both sides informed | 0.926 | 0.934 | 0.938 | 11.4% | 16.6% | 17.0% | 1.046 | 1.030 |
| all with relatives, phased | 0.847 | 0.865 | 0.871 | 11.6% | 15.8% | 13.0% | 1.018 | 1.005 |

- The exact prior removes about 30% more of snipar's error than the Gaussian one, and reaches
  the design's prediction in the classes where the Gaussian prior fell short (sibships with
  grandparents: 12% against 17% predicted; HB-4).
- Calibration improves in every population; the Gaussian prior's worst ones (bn05, mig05: 1.022)
  go to 1.001. In RDR the cross-family covariance missed (cousins' nuclear families) falls from
  0.012-0.016 to 0.005-0.006 of a true 0.12-0.17 (0.044 to 0.035 in bn05_sparse), and the
  corrected expected biases are as small or smaller.
- `ancestors`: 'degree' (the default) beats the whole ancestry ('all', and 'auto', which extends
  almost every couple on these pedigrees): $\theta$ 0.855 against 0.854, calibration 1.002 against
  1.004, no fallback against up to 162 couples of 667 in dense, and two thirds of the time.
- Cost (seconds per call, two threads, mean over seeds): rm 6.2 against 4.1 for the Gaussian
  prior (1.5x), dense 15.4 against 9.2 (1.7x), bn05_sparse 1.1 against 1.0; snipar with backup
  2.4 and 4.0. Extra memory unchanged (0.2-0.5 GB). Widths 3 to 5, no fallback, no inconsistent
  cells; about 26 subpedigree nodes and 11 relatives per couple (dense 59 and 34); almost every
  couple's shape is distinct, so the work is a Python loop over couples.

**Medium size** (one seed, two threads; 11,828 probands with relatives in rm, 19,168 in dense):

| population | snipar | linear | mendelian | calib. linear | calib. mendelian | seconds: snipar, linear, mendelian | peak extra GB: linear, mendelian |
|---|---|---|---|---|---|---|---|
| rm | 0.798 | 0.825 | 0.832 | 0.997 | 0.999 | 173, 432, 494 (mendelian 1.14x linear) | 2.0, 2.0 |
| dense | 0.909 | 0.924 | 0.929 | 1.000 | 1.001 | 348, 770, 1170 (1.52x) | 1.75, 2.2 |

No fallback and no inconsistent cells at this size either (widths 3 to 5; 5,901 and 5,533
distinct shapes for 6,240 and 5,598 couples). The cost ratio stays near the small size's, so
the exact prior scales like the Gaussian one, linearly in couples and SNPs.

**Recommendation.** Where a pedigree is known (`from_pedigree`, `from_parents`, `from_table`,
`from_pairs`), `prior='mendelian'` is more accurate and better calibrated than the linear prior in
every population and class measured, needs no $\kappa$, and costs 1.1x to 1.7x the Gaussian
prior's time (2.6x to 3.8x snipar with backup) with the same memory. Drawbacks: it needs an
explicit pedigree (no moment tables or ensembles); a couple whose subpedigree is wider than
`max_width` keeps the Gaussian prior (none on these populations at the default `degree`);
there is no genotyping-error model (Mendelian-inconsistent cells get Hardy-Weinberg, none in
simulation, but real data have errors); and the per-couple Python loop is the cost driver in
dense pedigrees. The user made it the default on 2026-12-07 (`prior='auto'`: the exact Mendelian prior whenever
an explicit pedigree is given, the linear prior for moment tables and ensembles); `best` inherits
it, and D-0112 made `snipar_rel` with this prior the default imputation.


## Code

`falconer/fam_impute/methods/snipar_rel.py` (`SniparRel.prepare`, `_prior`, `impute_block`);
`_messages.py` (the prior), `_snipar_lik.py` (the posterior), `methods/snipar.py` (the core
call, coverage, IBD). Tests: `tests/api/test_fam_impute_snipar_rel.py`.
