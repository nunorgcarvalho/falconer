# Task 08: heritability and variance components by REML (GREML)

## Goal (plain language)

How much of the variation of a trait between people is explained by how genetically similar
they are?  From the genotypes of n unrelated people one computes an n x n *genetic
relationship matrix* (GRM): entry (i, j) says how similar persons i and j are across all
measured variants.  The trait is then modelled as covariates + a genetic part whose
covariance between people is proportional to the GRM + independent noise, and the two
proportionality constants (the *variance components*) are estimated by restricted maximum
likelihood (REML).  Their ratio, genetic variance / total variance, is the SNP heritability
h2.  With several GRMs, each built from a subset of the variants, the same model splits the
heritability between the subsets.  Every REML iteration has to factorise an n x n matrix and
measure how the likelihood reacts to each component (traces of products of n x n matrices),
which is what makes the method expensive: time grows with n^3.

## Published method

GREML (Yang et al. 2010, 2011).  The program recorded here is **MPH v0.55.1** (Jiang 2024,
"MINQUE for Partitioning Heritability", https://github.com/jiang18/mph; source and the
binary as benchmarked in `tools/mph`, built with g++ -O3, Eigen and MKL), `mph --reml`: REML
by Fisher scoring with the traces estimated from 100 random probe vectors (its defaults:
Rademacher probes, `--seed 0`, convergence `--tol 0.01`), one run per trait and model, one
thread.  The exact command is in `reference.sh`.  It is the baseline `fastgreml` was
developed against.

GCTA, the original GREML program, is not the reference here.  The only GCTA on this cluster
is the patched GCTA 1.21 binary distributed with FUSION (`gcta_nr_robust`).  On a trial
cohort (n = 1,550 analysed, one GRM) it reached the same REML optimum and log-likelihood as
an independent dense computation (-5454.173), but (a) its standard errors are 1/sqrt(2) of
the observed-information standard errors (Vp: 10.677 reported, 15.100 computed; V(G): 31.21
against 44.14, and 45.68 from the average-information matrix), and (b) it needs about six
minutes per trait at n = 3,900 on one thread, where MPH needs seconds.  A current GCTA
binary was not installed (nothing is downloaded to the cluster).

## Inputs (`data/greml/<set>/`)

| file | content |
|---|---|
| `grm/{all,func,nonfunc}.grm.bin`, `.grm.iid` | GRMs in MPH's format (int32 n, float32 sum of SNP weights, lower triangle column by column as float32; one ID per line): all SNPs, the SNPs in "functional" blocks (about 20%), the other SNPs |
| `grms.one.txt`, `grms.two.txt` | the GRM lists of the two models (`prefix weight` per line) |
| `phen.csv` | `IID`, then one column per quantitative trait (`q1`...); 3% of each trait missing (empty) |
| `covar.csv` | `IID, intercept, sex, age, age2, pc1..pc5`: fixed effects, all used |
| `traits.txt` | the traits to analyse |
| `cohort.{bed,bim,fam}`, `snp_info.csv` | the genotypes and the SNP sets the GRMs were built from (not needed for the published method; available to a submission) |

Building the GRMs is **not** part of the timed task: they are inputs (built with
`mph --make_grm` in `setup/stage_greml.sh`).  A submission may ignore them and work from the
genotypes; that time then counts.

Two models per trait: `one` = one GRM (`all`); `two` = two GRMs (`func`, `nonfunc`).

| set | individuals | SNPs | simulation |
|---|---|---|---|
| **dev** | 8,000 | about 100,000 | seed 811; effect variance grows for rarer variants (alpha = -0.38); ancestry cline of strength 1 |
| **multi** | 6,000 (3,262 analysed) | about 100,000 | seed 813; as dev, 20 traits; see "Many traits" |
| **test** | 10,000 | about 120,000 | seed 812; no frequency dependence (alpha = 0); ancestry cline of strength 2; heritabilities, causal fractions and enrichments drawn anew |

Both cohorts come from `suite/greml/sim/simulate_cohort.py`: each person is a mosaic of
0.5-cM segments of the 489 Europeans of 1000 Genomes (HapMap3 SNPs), with a continuous
ancestry gradient; 10 quantitative traits with h2 between 0.1 and 0.7, 0.2%-20% of the SNPs
causal, per-SNP heritability 1-8 times higher in the functional blocks, covariate effects
and an environmental effect correlated with ancestry.  The truth (`truth/<set>/truth.tsv`)
is the realised genetic variance of each trait and of each SNP set.

## Many traits (set `multi`)

A third set measures what happens when many traits are analysed on the same people, which is
the usual situation (a biobank has hundreds of traits and one GRM).

* Cohort: 6,000 simulated individuals, about 100,000 SNPs (seed 813, the architecture family
  of dev), **20 traits** in 10 pairs with genetic correlations drawn between -0.8 and 0.9.
  Individuals with any trait missing are missing for every trait, so that all analyses, and
  both tools, use the same **3,262** individuals.
* Univariate part (perf labels `uni.*`): the two models of the other sets for each of the 20
  traits (40 analyses; outputs `one.T.*`, `two.T.*`).
* Bivariate part (perf labels `pair.*`): for each of the **153 pairs** of the first 18 traits
  `A`, `B` (`traits.pairs.txt`, in that order) a two-trait REML with the one-GRM model, which gives the
  genetic covariance and correlation: MPH's `pair.A.B.mq.vc.csv` (six rows: genetic and
  residual (co)variances of A, of the pair, of B), `pair.A.B.mq.cor.csv` (row `G`: genetic
  correlation and its standard error) and `pair.A.B.mq.iter.csv`.
* The published program is run once per trait and once per pair (193 runs, each reading the
  GRMs again); the sizes are chosen so that this takes about a quarter of an hour.
* Scoring: Track A as on the other sets, extended to the pairs (every (co)variance within 0.5
  published standard errors and its standard error within 10%; the genetic correlation
  within 0.5 of its published standard error, its standard error within 25%: it is a
  delta-method standard error of a ratio, which moves with the point estimates when a trait
  has little heritability (in a trial the two programs differed by up to 16% for the pairs
  of one such trait while every (co)variance and its standard error agreed within 0.14
  standard errors and 4%; the tolerance was 10% before that trial); log-likelihood
  within 0.1 where reported).  Track B: the h2 headline over the 40 univariate estimates,
  plus `rg_bias`, `rg_rmse` and `rg_coverage95` of the 153 genetic correlations against the
  realised correlations of the simulated genetic values.  `performance.steps` has the two
  parts (`uni`, `pair`) separately.
* What makes the cost per trait fall: nothing about the GRMs depends on the trait.  Read
  them once, and for one GRM diagonalise it once: in its eigenbasis every further trait, and
  every pair of traits, is a problem of n independent 1 x 1 (or 2 x 2) blocks, i.e. O(n)
  per REML iteration instead of O(n^3).

## Data formats

There is no separate native format for this task: fastgreml reads the published program's
GRM files (`.grm.bin` + `.grm.iid`) as they are, straight into the packed single-precision
layout it computes on, so nothing is converted and no preparation time is recorded.  (It
also reads GCTA's `.grm.bin/.grm.N.bin/.grm.id`, which is twice the bytes and has to be
re-ordered in memory; that format is not used here.)

## Required outputs

For every model `M` in `one`, `two` and trait `T`, in the output directory, MPH's files:

* `M.T.mq.vc.csv`: one row per GRM of the model, in the order of the GRM list, and a last
  row `err`; columns used by the scorer: `vc_name` (GRM prefix, compared by its base name, or
  `err`), `var` (variance component, in trait units), `seV` (its standard error), `pve`
  (share of the phenotypic variance), `seP` (its standard error).  h2 is `1 - pve[err]`, with
  standard error `seP[err]`.
* `M.T.mq.iter.csv`: one row per REML iteration with a column `logLL`; the last row is the
  restricted log-likelihood at the solution, in MPH's convention.  It may be `NA` (not every
  REML algorithm evaluates the likelihood); it is then not compared.

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` that writes the files above into `OUTDIR` and
wraps every timed command as `$TI <label> OUTDIR/perf.tsv -- <command>` (see `ours.sh`).
Reading the GRMs is part of the timed command.

## Scoring (`score.py`)

* **Track A (same output).**  REML has one answer per trait and model, but the published
  program approximates it with random probes: against the exact solution MPH's estimates
  differ by 0.11 standard errors (root mean square) and up to 0.27 (fastgreml README, 70
  components at n = 19k).  Tolerances, for every model and trait:
  * each variance component and each share (and h2): within **0.5 x the published standard
    error** of the published value;
  * each standard error: within **10%** (relative) of the published one (expected, average
    and observed information differ by a few percent at these sample sizes);
  * restricted log-likelihood at the solution, where the submission reports one: within
    **0.1** (absolute); `logLL_compared` says for how many analyses it was compared.
  If a standard error is not reported (a component at its bound of zero) it must be missing
  in both, and the estimate is compared in units of the residual component's standard error.
* **Track B (accuracy against truth).**  For the 20 h2 estimates of a set (10 traits x 2
  models) against the realised h2: `h2_bias` (mean error), `h2_rmse`, `se_over_sd` (mean
  reported standard error / standard deviation of the errors: 1 = calibrated) and
  `coverage95` (share of estimates within 1.96 standard errors of the truth); `complete` is
  false if any estimate is missing.  The same summaries per model and for the 20 component
  shares of the two-GRM model are in `accuracy`.  With 10 traits these are coarse: the
  standard error of `h2_bias` is about 0.01-0.02, and the two models of a trait are not
  independent.  The estimator is fixed in spirit: likelihood-based (REML-type) estimates are
  what this task is about; moment estimators (Haseman-Elston, PCGC) are a different task.
* **Performance.**  Wall time, CPU time and peak memory of everything in `perf.tsv` against
  the sum of the published program's runs in the same job.

## Survival traits (sets `survival_dev`, `survival_test`, `survival_cohort`)

The same question for a time-to-event outcome: how much of the variation in risk is
explained by genetic similarity?  The model is a Cox proportional-hazards mixed model
("frailty model"): the hazard of individual *i* at time *t* is
`h0(t) * exp(covariates_i + g_i)` with `g ~ N(0, tau * G)`, `G` the genetic relationship
matrix.  The quantity to estimate is `tau`, the variance of the genetic part of the
log-hazard (on the "underlying scale" this is a heritability `tau / (tau + pi^2 / 6)`).

**Published method.**  COXMM (source in `tools/COXMM`; Laplace-approximation maximum
likelihood), one run per trait, one thread; the command is in `survival_reference.sh`.
It reports no standard error by default.

**These sets are scored against simulated truth only.**  There is no Track A: COXMM's
estimate is biased towards zero when SNPs outnumber individuals (which is the usual
situation with genome-wide data), so reproducing it is not the goal.  `score.json` has
`equivalence: null`; `accuracy.vs_published` says how a submission relates to COXMM's
estimates, for information.

**Simulation** (`make_survival.py`; exact parameters in `setup/stage_greml_survival.sh`).
All groups have 3000 individuals.  `survival_dev` is the development set, the other two are
held out (two sets rather than one because the published tool takes about 160 s per trait
and a recording job is limited to 30 minutes).  An event time is drawn as
`T = (-log U / exp(covariates + g))^(1/shape)` (Weibull baseline hazard), a censoring time
`C` uniformly on (0, 2 x a chosen quantile of T), independent of everything; the data are
`min(T, C)` and the indicator `T <= C`.

| set | group | genotypes | traits | what varies |
|---|---|---|---|---|
| `survival_dev` | `nm10` | 300 independent SNPs (10 individuals per SNP) | 5 | outcomes drawn exactly from the fitted model: every SNP has an effect, `tau` = 0.8, shape 1.3, censoring quantile 0.7 |
| `survival_dev` | `nm0.1` | 30,000 independent SNPs (0.1 individuals per SNP) | 5 | the same model; the regime where the published tool is biased |
| `survival_test` | `nm1` | 3000 independent SNPs (1 per SNP) | 4 | `tau` = 0.4, shape 0.9, heavier censoring (quantile 0.5) |
| `survival_cohort` | `cohort` | ~59,000 SNPs with real LD: mosaics of 1000 Genomes Europeans with an ancestry cline | 6 | sparse, frequency-dependent, annotation-enriched SNP effects; covariates sex, age, age^2, 5 PCs; `tau` 0.13-0.95, shape 1.0-1.9 and censoring drawn per trait |

Truth (`truth/<set>/truth.tsv`) is the realised variance of the genetic part of the
log-hazard in the simulated individuals.  What is *not* simulated: left truncation,
time-varying effects, competing risks, tied event times, censoring that depends on
covariates or genotype, and non-genetic frailty.

**Inputs** (`data/greml/<set>/<group>/`): `phen.csv` (`IID`, times `t1..`, event indicators
`e1..`), `covar.csv`, `traits.txt`, the GRM in MPH format (`all.grm.bin`, `all.grm.iid`,
listed in `grms.txt`); the same data in the layout COXMM reads (`gcta.grm.*`,
`events/<trait>.tsv`, `fixed.tsv`), converted at staging, outside any timed command; for
`cohort` also the genotypes (`cohort.bed/.bim/.fam`).

**Required output**: `OUTDIR/estimates.tsv` with columns `group`, `trait`, `tau`, `se`
(`NA` when no standard error is produced).

**Scoring** (`score_survival.py`): per group, the relative bias of `tau`
(mean estimate / mean truth - 1) and its root-mean-square error; over all traits with a
standard error, the fraction whose estimate is within 1.96 standard errors of the truth.
With 4-6 traits per group these are coarse: a bias of tens of percent is visible, a few
percent is not.  Performance is recorded as on the other sets.

## Prior art the evaluator should know about

From `suite/greml/README.md`:

* MPH already avoids exact traces (100 probe vectors, one single-precision Cholesky per
  iteration, trust-region Fisher scoring).  `fastgreml` (this suite) keeps the model and
  output files and changes how an iteration is computed: average information instead of a
  stochastic Fisher matrix, probe products computed once, control variates that cut the
  Monte-Carlo error about fourfold, packed single-precision kernels, an exact start from
  Haseman-Elston moments, and sharing of everything trait-independent across traits
  (`--each_trait`).  It reports 1.2-2.7x over MPH for one trait at n = 19k-97k with 16
  threads, more for multi-trait models.  At the sample sizes of this task its default is the
  exact `direct` solver (Cholesky and explicit inverse), which costs more per iteration than
  MPH's stochastic one; `ours.sh` therefore selects `--solver chol` on dev and test.
* GCTA `--reml` (exact AI-REML, double precision) and LDAK are the classical exact
  implementations; BOLT-REML works from genotypes without forming a GRM and scales to
  biobanks; GEMMA / FaST-LMM / gaston diagonalise a single GRM once (what
  `fastgreml --solver eigen` does), after which each trait costs O(n).  None of them is
  installed in a usable form on this cluster.
* One-GRM REML on these cohorts over-estimates h2 slightly when the causal variants are
  enriched in part of the genome or depend on allele frequency (6% high on average in the
  suite's 20k cohort): Track B measures the estimator together with the model, and the
  published tool's own row shows what the model costs.
