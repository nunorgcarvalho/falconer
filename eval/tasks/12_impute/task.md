# Task 12: imputation of summary statistics

## Goal (plain language)

A genome-wide association study reports one test statistic (a Z-score) per genetic variant
it measured.  Different studies measure different variants, and most downstream methods
work best when every study covers the same, dense set.  Because neighbouring variants are
correlated (linkage disequilibrium, LD), the Z-score of a variant that was not measured can
be predicted from the Z-scores of measured variants nearby, using the correlations seen in
a reference panel of a few hundred genomes.  The task: given one or many studies' Z-scores
and a reference panel, write Z-scores for the panel's other variants, with an honest
measure of how well each is predicted.

## Published method

RAISS (Julienne et al. 2019; https://gitlab.pasteur.fr/statistical-genetics/raiss): the
conditional mean of a multivariate normal, `Z_untyped = C_ut (C_tt + ridge I)^+ Z_typed`,
with predicted quality `R2 = diag(C_ut (C_tt + ridge I)^+ C_tu)`; LD matrices `C` are
precomputed per LD block from the panel; windows of 500 kb with 125 kb buffers; defaults
ridge 0.1, eigenvalue threshold 0.1, output filter R2 >= 0.6, at least 4 typed variants.

As run here (`reference.sh`, RAISS 4.0.1): LD is computed with PLINK 1.9 as RAISS's own
tooling does (`--r` within 50 variants / 3 Mb, pairs with r2 > 0.4 kept, per LD block of
RAISS's European region file), then `raiss` is run per trait and chromosome.  That
truncation of the LD matrix is part of the program, not of the estimator.
SSimp (Rüeger et al. 2018) is the other widely used program for the same estimator.

## Inputs

| file | content |
|---|---|
| `data/impute/<set>/<trait>.sumstats.gz` | one study: `SNP A1 A2 Z N` (Z is for allele A1) |
| `data/impute/<set>/traits.txt` | the studies of the set |
| `data/ldsc/1000G.EUR.QC.<chr>.{bed,bim,fam}` | reference panel: 489 Europeans of the 1000 Genomes Project (PLINK format) |

| set | chromosomes (panel variants) | studies |
|---|---|---|
| `dev` | 22 (141,123) | a real prostate-cancer GWAS (PRAD, N = 140,254) and 4 simulated traits |
| `test` | 21 (138,712) and 10 (510,501) | PRAD and 2 traits of a second simulation |
| `multi` | 22 | 16 simulated traits, each measured at a slightly different set of variants |

The studies report about one variant in eight of the panel (HapMap3 variants).  In every
set 20% of the panel's variants were drawn at random and removed from every study; the
Z-scores removed that way are the truth (`truth/<set>/<trait>.tsv`).  The simulated traits
were generated from the LD of this same panel, so they are easier to impute than a real
study, whose LD differs from the panel's; the real study is the meaningful accuracy test.

## Data formats

The published tool needs LD matrices precomputed from the panel and stored (a separate,
slow step); the suite reads the panel's PLINK files directly, so there is nothing to
convert.

## Required outputs

`OUTDIR/imp.<trait>.sumstats.gz` for every study, tab-separated, one row per variant the
study reported and per imputed variant:

* `SNP A1 A2 Z N`: alleles as in the panel; for an imputed variant `Z` is scaled to unit
  variance under the null (conditional mean divided by `sqrt(R2)`) and `N` is the study's
  sample size times `R2`, so the pair can be used like that of a measured variant;
* `CHR BP IMPUTED R2`: `IMPUTED` is 1 for imputed variants, `R2` their predicted quality
  (1 for measured variants).  Imputed variants below the tool's quality threshold are left out.

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` (see `ours.sh`); timed commands wrapped as
`$TI <label> OUTDIR/perf.tsv -- <command>`.

## Scoring (`score.py`)

* **Track A**: the same variants imputed; conditional means within 0.02 and R2 within 0.01
  of RAISS's.  The recorded Falconer run does **not** pass, by design: it uses the full LD
  of a window instead of RAISS's truncated block-wise LD and therefore imputes about five
  times as many variants, with conditional means that differ (see Recorded results).
* **Track B** (hidden variants): `coverage` = fraction of the hidden variants that were
  imputed; `correlation` between imputed and hidden Z over those; `rmse` and `slope` of the
  hidden Z on the conditional mean (1 = calibrated); `r2_calibration_error` = mean absolute
  difference between predicted R2 and the realised squared correlation over R2 bins
  (`accuracy.r2_calibration` lists the bins).  Coverage and accuracy trade off through the
  quality threshold, so read them together.
* **Performance**: as on every task.  On the `multi` set `ours.sh` also runs the 16 traits
  one call each (`perf_single.tsv`, not counted in the totals) to show what sharing one
  decomposition per window across traits saves.

## Many traits (set `multi`)

The decomposition of a window depends only on which variants are measured, not on the
Z-scores.  Traits measured at the same variants are imputed with one decomposition and one
matrix product for all of them; traits with different variant sets are grouped by their
pattern within each window, and the panel's genotypes are decoded once per window for all.

## Recorded results (exclusive node)

| set | RAISS | Falconer, 1 core | Falconer, 8 cores | peak memory RAISS / Falconer |
|---|---:|---:|---:|---:|
| `dev` (5 studies, chr 22) | 428 s | 16.6 s (26x) | 9.0 s (48x) | 1.9 GB / 0.25 GB |
| `test` (3 studies, chr 21 and 10) | 1,621 s | 47.8 s (34x) | 25.2 s (64x) | 3.3 GB / 0.50 GB |
| `multi` (16 studies, chr 22) | 1,269 s | 45.1 s (28x) | 26.2 s (49x) | 1.9 GB / 0.36 GB |

RAISS's time includes computing its LD files (24 s for chr 22).  On `multi`, the 16 studies
one call each take 80.8 s in total on one core against 45.1 s in one call (1.8x): the studies
are measured at different variants, so only genotype decoding and the cross-product of a
window are shared; studies measured at the same variants share the decomposition as well.

| set | hidden variants imputed (RAISS / Falconer) | correlation with the hidden Z on variants both impute (RAISS / Falconer) | slope (RAISS / Falconer) | R2 calibration error (RAISS / Falconer) |
|---|---:|---:|---:|---:|
| `dev` | 17.8% / 73.6% | 0.968 / 0.979 | 0.949 / 1.008 | 0.056 / 0.051 |
| `test` | 17.8% / 79.1% | 0.967 / 0.970 | 0.956 / 1.009 | 0.058 / 0.028 |
| `multi` | 16.9% / 72.6% | 0.972 / 0.979 | 0.983 / 1.018 | 0.052 / 0.050 |

Over all the variants it imputes (four times as many, the additional ones harder) Falconer's
correlation with the hidden Z is 0.953 / 0.938 / 0.953 on dev / test / multi.

## Prior art the evaluator should know about

ImpG-Summary (Pasaniuc et al. 2014) and DIST (Lee et al. 2013) introduced the estimator.
RAISS (Python, precomputed LD) and SSimp (C++, LD from a VCF on the fly, shrinkage
`2/sqrt(panel size)`, an effective sample size per imputed variant, corrections for
variants measured in different numbers of people) are the programs in use; SSimp states
about 200 CPU hours for a whole genome with a 500-person panel.  FUSION and FOCUS impute
within a gene or region with the same formula.
