# Task 11: polygenic scores by PRS-CS

## Goal (plain language)

A genome-wide association study (GWAS) reports, for each genetic variant separately, how
strongly it is associated with a trait.  A *polygenic score* predicts the trait of a new
person as a weighted sum of their variants.  The per-variant GWAS effects are poor weights:
neighbouring variants are correlated ("linkage disequilibrium", LD), so one causal variant
shows up at many, and most effects are noise.  PRS-CS computes better weights from the GWAS
summary statistics and an LD reference panel alone: a Bayesian regression in which every
variant has its own shrinkage ("continuous shrinkage" prior), fitted by a Markov chain Monte
Carlo (Gibbs) sampler that works through the genome in blocks of a few hundred to 1,500
correlated variants.  The output is the posterior mean effect of every variant.  The cost is
1,000 sampler iterations, each with one matrix factorisation per block and one random draw
per variant.

## Published method

PRS-CS, Ge et al., *Nat Commun* 2019; program `PRScs.py`
(https://github.com/getian107/PRScs, commit fbc9ec0; source in `tools/PRScs`), run with
Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, h5py 3.16.0, one BLAS thread, default settings
(`a = 1`, `b = 0.5`, global shrinkage `phi` learnt from the data, 1,000 iterations, 500
burn-in, thinning 5) and `--seed=1`.  The exact command is in `reference.sh` (one run per
trait).

## Inputs (`data/prscs/`)

| file | content |
|---|---|
| `ldblk_1kg_eur/ldblk_1kg_chr{21,22}.hdf5`, `snpinfo_1kg_hm3` | the official PRS-CS LD reference panel (1000 Genomes Phase 3 Europeans, 503 people, HapMap3 variants), two chromosomes; LD matrices per block |
| `<set>/target.bim` | the variants of the target data set (PLINK `.bim`; passed as `--bim_prefix=<set>/target`) |
| `<set>/<trait>.txt` | GWAS summary statistics of one trait in one of PRS-CS's layouts (`SNP A1 A2` then `BETA` or `OR`, then `SE` or `P`) |
| `<set>/traits.tsv` | `trait chrom n_gwas sumstats`: the traits of the set, their GWAS sample size and file |

Sets (defined in `design.py`, simulated by `simulate.py`):

| set | region | variants (target / in the LD panel) | traits: regional h2, GWAS N, causal fraction, layout, variants missing |
|---|---|---|---|
| **dev** | chromosome 22, LD blocks 1-6 of the panel (16.5-25.0 Mb) | 3,368 / 3,118 | `d1` 0.010, 200k, 1%, BETA+SE; `d2` 0.005, 100k, 10%, BETA+P; `d3` 0.020, 50k, 0.3%, OR+SE; `d4` 0.010, 500k, 100%, BETA+SE, 3% missing |
| **multi** | as dev (other seed) | 3,368 / 3,118 | 10 traits `m01`-`m10`, see "Many traits" |
| **test** | chromosome 21, LD blocks 3-9 (18.1-27.3 Mb) | 4,377 / 3,962 | `x1` 0.010, 100k, 3%; `x2` 0.003, 300k, 30%, 3% missing; `x3` 0.030, 20k, 0.2%; `x4` 0.005, 1M, 1%, 10% missing (layouts BETA+SE, OR+P, BETA+P, OR+SE) |

The heritabilities, causal fractions and causal effects are not given to the tools (they
are in `truth/`).  The summary statistics are simulated on the genotypes of 489 Europeans of
1000 Genomes (FUSION's HapMap3 LD reference, not the same files as the LD panel): marginal
effects with mean `R b` and covariance `R / N`, `R` the LD of those genotypes across the
whole region, `b` sparse with frequency-dependent variance.  30% of the variants of every
file have their two alleles swapped relative to `target.bim`.  A region instead of a genome
keeps the published program at two to three minutes per trait (463 s for dev, 566 s for
test on the benchmark node); the sampler treats LD blocks
independently, so nothing about the method changes with the number of blocks.

Held-out individuals (used by the scorer only, `truth/<set>/target.npz`): 2,000 simulated
people, each a mosaic of the 489 (every 0.5-cM segment copied from a random one of them),
with their true genetic values.

## Many traits (set `multi`)

A third set has **10 traits** on the region of dev (chromosome 22, LD blocks 1-6; 3,368
target variants, 3,118 in the panel), with other causal effects and other held-out
individuals (seed 1103): regional h2 0.003-0.03, GWAS N 30k-1M, 0.3%-100% of the variants
causal, all four file layouts, 0-10% of the variants missing (`design.py`).  The published
program is run once per trait (it has no multi-trait mode) and reads and projects the LD
blocks again every time; ten traits are what fits its 22 minutes.  Scoring is that of the
other sets (Track A per trait at the same two levels, with calibration chains in
`calib/multi`; Track B means over the ten traits).

What makes the cost per trait fall: the chains of different traits share nothing
algebraically (each has its own shrinkage values, hence its own factorisations), so the
arithmetic per trait is the same as for one trait.  What can be shared is the reading and
SVD projection of the LD blocks (once per set of matched variants instead of once per
trait) and the threads: one chain cannot use more threads than it has large LD blocks,
several chains in one pool can.

## Data formats

There is no native format for this task: fastprscs reads exactly the files the published
program reads (the `ldblk_*` HDF5 panel, `.bim`, summary statistics), so nothing is
converted and no preparation time is recorded.  (A cache of the SVD-projected LD blocks was
considered by the fastprscs authors and not adopted: it would save 2-3% of a default run
for a second multi-GB copy of the panel.)

## Required outputs

For every trait `T` of the set (chromosome `C`), in the output directory, PRS-CS's own file:

* `T_pst_eff_a1_b0.5_phiauto_chrC.txt`: tab-separated, no header, columns
  `CHR SNP BP A1 A2 effect`, one line per variant present in the summary statistics, the
  target `.bim` and the LD panel.  `effect` is the posterior mean per-allele effect of `A1`.

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` that writes the files above into `OUTDIR` and
wraps every timed command as `$TI <label> OUTDIR/perf.tsv -- <command>` (see `ours.sh`).
Reading the inputs is part of the timed command.

## Scoring (`score.py`)

* **Track A (same output).**  PRS-CS is a random algorithm: two correct runs with different
  random numbers give different weights (on these sets the weights of two seeds of
  `PRScs.py` correlate 0.74-0.99 depending on the trait, the resulting scores 0.98-0.999).
  A trait passes at one of two levels, and `equivalence` reports which:
  1. *Same chain* (`same_chain`): same variants and every effect within a relative
     difference of 1e-6 of `PRScs.py --seed=1` (the file has 7 significant digits).  This
     needs NumPy's legacy random stream consumed in the same order and floating-point
     arithmetic that takes the same accept/reject decisions.  `byte_identical` is reported
     too.
  2. *Statistically the same sampler* (`statistical`), judged against four independent
     chains of the published program (seed 1 = `expected/<set>/reference`, seeds 2-4 =
     `calib/<set>/seed<k>`, produced by `calib.sh`).  With `PRS` the score in the 2,000
     held-out individuals: (a) the mean correlation of the submission's PRS with the four
     reference PRS is at least `2 min - max` of their six pairwise correlations (the
     smallest, lowered by the range they span); (b) the same for the weight vectors; (c) the regression slope of the submission's PRS on the mean
     reference PRS differs from 1 by no more than twice the largest such deviation of a
     reference chain from the mean of the other three.
  The task passes when every trait passes.
* **Track B (accuracy against truth).**  For each trait, `r2_relative` = squared correlation
  between the polygenic score and the true genetic value in the held-out individuals: the
  fraction of the best achievable prediction (1 = the true effects), and `r2` =
  `r2_relative` x regional h2, the variance of the trait explained.  Variants without a
  weight count as zero; a missing trait counts as zero.  Headline: the means over the traits
  of the set (`r2_relative_mean`, `r2_mean`).  For orientation, on dev the four chains of
  the published program differ in `r2_relative` by up to about 0.01 for a trait.
* **Performance.**  Wall time, CPU time and peak memory of everything in `perf.tsv` against
  the sum of the published program's runs in the same job.

## Prior art the evaluator should know about

From `suite/prscs/README.md`:

* `fastprscs` (this suite) continues NumPy's Mersenne-Twister stream in C with exact copies
  of NumPy's normal and gamma generators and of PRS-CS's rejection sampler, so it writes the
  published program's files byte for byte for a given seed (311 of 311 files compared;
  guaranteed by construction only with `--linalg=exact`, which is about 1.7x slower), for
  any number of threads; 4.3-4.6x faster on one thread and 24-25x on eight for a genome.
* PolygenicRiskScores.jl (Faucon et al. 2022) is a Julia port of the same estimator:
  statistically equivalent, not output-identical, reported 5.5x faster.
* Different estimators for the same goal, which is what Track B is for: LDpred2
  (spike-and-slab Gibbs), lassosum, SBayesR / SBayesRC (normal-mixture prior, low-rank LD),
  SDPR, VIPRS (variational), PRS-Bridge, DBSLMM, MegaPRS.  Variational and analytic methods
  are reported to be one to two orders of magnitude cheaper than a Gibbs sampler over dense
  LD blocks.  None of them was run on these sets.
* Known defects of the published program that a port may or may not reproduce: it does not
  run on NumPy >= 2.5 (`float()` of 1-element arrays); `--thin` values that do not divide the
  number of post-burn-in iterations scale all effects by `kept / int(kept)`; a block whose
  SVD does not converge stops the run.  None of them is triggered by this task's settings.
