# Task 15: PoPS (polygenic priority score)

## Goal (plain language)

A genome-wide association study can be summarised as one score per gene (MAGMA: how strongly
the variants in the gene are associated with the trait).  PoPS asks which properties of
genes go with a high score: expression in particular tissues and cell types, membership of
pathways, protein-protein interaction neighbourhoods; tens of thousands of such "features".
It learns a weighted combination of features that predicts the gene scores and then ranks
every gene by that prediction, so that a gene can be prioritised by what kind of gene it
is and not only by the variants near it.  Neighbouring genes share variants, so their
scores are correlated, and every regression has to account for that.

The task: given MAGMA gene results for one or many traits, a gene annotation and a gene x
feature matrix, write the PoPS outputs for each trait, and the scores obtained when each
gene's chromosome is left out of the fit.

## Published method

PoPS v0.2 (Weeks et al. 2023, *Nat Genet*; https://github.com/FinucaneLab/pops, commit
76eb86c of 2025-07-21), `pops.py` with its defaults.  From the code:

1. Error covariance: the gene-gene correlations of `.genes.raw`, block-diagonal by
   chromosome, plus `r I`, `r = abs(min(lambda_min, 0)) + 0.05 + 0.9 max(0, var(Z) - 1)`.
2. Six MAGMA covariates (gene size, density, inverse minor-allele count and their logs) and
   an intercept are projected out of the gene Z-scores by generalised least squares.
3. Each feature is tested by a marginal GLS regression (intercept projected out); features
   with p < 0.05 and the control features are selected.
4. Ridge regression on the selected features in the whitened space, penalty from 25 values
   (`logspace(-2, 10)`) by exact leave-one-gene-out squared error (scikit-learn `RidgeCV`).
5. Score of every gene of the matrix = raw features x coefficients.
   Genes of the HLA region (chromosome 6, 20-40 Mb) are not used in steps 2-4.

**The published program has no leave-one-chromosome-out mode**: one run fits all
chromosomes.  A chromosome is left out by a further run with
`--project_out_covariates_chromosomes`, `--feature_selection_chromosomes` and
`--training_chromosomes` set to the other 21; that is how `reference.sh` obtains
leave-one-chromosome-out scores, and what a "fold" means in this task.

It is run with Python 3.12, numpy 2.3.4, scipy 1.16.2, pandas 2.3.3, scikit-learn 1.9.1
(its `requirements.txt` pins 2021 versions that cannot be installed on the cluster's
Python).  With these versions it reproduces the example output shipped in its repository
(computed by its authors with the 2021 versions) to a largest relative difference of 1.2e-10
over all cells of the three files; `falconer pops` on the same example: 8e-10.

## Inputs

| file | content |
|---|---|
| `data/pops/<set>/magma/<trait>.genes.out`, `.genes.raw` | MAGMA gene results of each trait of `data/pops/<set>/traits.txt` |
| `tools/pops/pops_src/example/data/utils/gene_annot_jun10.txt` | gene annotation (18,383 genes: ENSGID, CHR, TSS) |
| `tools/pops/pops_src/example/data/utils/features_jul17_control.txt` | the 84 control features |
| `data/pops/{dev,test}/features/pops_features.*` | gene x feature matrix, published layout (5 chunks) |
| `data/pops/native/{dev,test}/` | the same matrix in the suite's layout |

**Features.**  The full PoPS feature set of the Finucane lab (`PoPS.features.txt.gz`, linked
from the PoPS README; 57,742 features x 18,383 genes, 7.6 GB compressed) is too large for
the published program within the time limit of a recording.  Two subsets are used: 4,000
features drawn uniformly at random for `dev` and another, disjoint 4,000 for `test`
(`choose_features.py`, seed 1501), each with the 84 control features added: 4,084 features
per set.  The values are the published ones, unrounded.

**Traits.**

| set | features | traits | left-out chromosomes |
|---|---|---|---|
| `dev` | dev | `SCZ`: the MAGMA results shipped as the PoPS example (schizophrenia, 16,980 genes); `d1`-`d3`: simulated on its gene correlations | 6, 16, 21 |
| `test` | test | `PRAD`: MAGMA v1.10 (`--gene-model snp-wise=mean`, 1000 Genomes Europeans, HapMap3 variants) on the prostate-cancer GWAS of task 02; `GWsim1`: the same on a simulated GWAS of task 02; `t1`, `t2`: simulated on PRAD's gene correlations | 1, 12, 22 |
| `multi` | dev | `m1`-`m16`: simulated on the schizophrenia gene correlations | none (default fit only) |

Only three chromosomes are left out in `dev` and `test` because each costs the published
program a full run per trait (about 50 s); `falconer pops` is run on the same three.

**Simulated traits** (`simulate.py`; truth in `truth/<set>/`): `Z = s + c + sqrt(tau) e`.

* `e`: noise with the gene-gene correlations `C` of the base MAGMA results, per chromosome
  `e = L u` with `L L' = (C + d I) / (1 + d)`; `d = max(0, -smallest eigenvalue) + 1e-6` where the
  truncated correlations are not (numerically) positive definite, else 0.  `tau > 1` mimics the inflation of gene
  statistics of a polygenic trait (and makes the published covariance ridge differ by trait).
* `s`: the signal.  `K` features drawn at random from the non-control features of the set,
  standardised over the MAGMA genes, effects N(0, 1); the sum is scaled to variance `v`.
* `c`: 0.05 x standardised log gene size, a confounder the MAGMA covariates can absorb.

| trait | K | v | tau | | trait | K | v | tau |
|---|---|---|---|---|---|---|---|---|
| d1 | 30 | 0.05 | 1.5 | | t1 | 10 | 0.03 | 1.0 |
| d2 | 100 | 0.10 | 1.2 | | t2 | 1000 | 0.15 | 1.8 |
| d3 | 300 | 0.20 | 2.0 | | m1-m16 | 20-500 | 0.02-0.2 | 1.0-2.5 (`truth/multi/params.json`) |

Caveats: the signal is linear in features that are in the matrix, which is the model PoPS
fits, so the simulation says how well each program recovers a signal of the assumed kind,
not whether the kind is right; features are strongly correlated with one another, so a
non-causal feature that is selected is often a proxy of a causal one.

## Data formats

The published layout (`.mat.<i>.npy` chunks, `.cols.<i>.txt`, `.rows.txt`) is plain binary
and not slow to read; the published program's cost is in what it does with it.  The suite's
layout (`falconer pops munge`: one memory-mapped file of feature blocks, `meta.json`,
`rows.txt`, `cols.txt`; float64, nothing rounded) holds the same numbers.  Sizes and the
conversion cost are in the results section below; `ours.sh` reads the native layout, and
on `multi` also the published one (`perf_pubfmt.tsv`).

| | dev | test |
|---|---|---|
| published layout (5 `.npy` chunks + names) | 601 MB | 601 MB |
| native layout (`X.f64` + names) | 601 MB | 601 MB |
| conversion (`falconer pops munge`, `data/pops/native/prep.tsv`) | 4.4 s | 3.1 s |

On `multi`, one thread, the 16 traits took 59.2 s from the native layout and 61.4 s from the
published one: the layout is not what makes the difference.

## Required outputs

For each trait, in `OUTDIR`, the files of the published program with its columns:

* `pops.<trait>.preds`: `ENSGID PoPS_Score Y Y_proj project_out_covariates_gene
  feature_selection_gene training_gene` for every gene of the feature matrix;
* `pops.<trait>.coefs`: `parameter beta`: `METHOD`, `SELECTED_CV_ALPHA`, `BEST_CV_SCORE`,
  then one row per selected feature;
* `pops.<trait>.marginals`: feature, `beta se pval r2 selected`;

and for each left-out chromosome `c` of the set the same three files as
`pops.<trait>.loco_chr<c>.*`, plus `pops.<trait>.loco.preds` (`ENSGID CHR PoPS_Score Y
Y_proj`: each gene of a left-out chromosome scored by the fit without that chromosome).

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` (see `ours.sh`); timed commands wrapped as
`$TI <label> OUTDIR/perf.tsv -- <command>`.

## Scoring (`score.py`)

**Track A.**  Tolerances were fixed before any comparison was run, from what is computed:
every number is a smooth function of sums of products in double precision, except two
discrete steps (which features pass p < 0.05, which of 25 penalties wins), which must agree
exactly.  A cell passes when `|reference - submission| <= atol + rtol |reference|`.

| file | column | rtol | atol |
|---|---|---|---|
| `.marginals` | `beta` | 1e-6 | 1e-6 x the feature's `se` |
| | `se` | 1e-6 | 0 |
| | `pval` | 1e-5 | 1e-300 |
| | `r2` | 1e-6 | 1e-9 |
| | `selected` | equal | |
| `.coefs` | `SELECTED_CV_ALPHA` | 1e-9 | 0 |
| | `BEST_CV_SCORE` | 1e-6 | 0 |
| | coefficients (same features, same order) | 1e-5 | 1e-7 x the largest absolute coefficient |
| `.preds` | `PoPS_Score` | 1e-5 | 1e-7 x the standard deviation of the score |
| | `Y`, `Y_proj` | 1e-6 | 1e-9 |
| | the three gene flags | equal | |

All traits, and all left-out chromosomes of the set, must pass.

**Track B** (simulated traits; means over traits under `accuracy.headline`):

* `loco_corr`: correlation between the leave-one-chromosome-out score and the simulated
  signal `s` over the MAGMA genes of the left-out chromosomes of the set;
* `causal_selected`: share of the truly causal features selected by the default fit;
  `noncausal_selected`: share of the other features selected (not a false-positive rate,
  see the caveat above); `feature_auc`: ranking of causal against other features by
  marginal p-value;
* `fit_corr_in_sample`: the default fit's score against the signal (the fit saw the same
  genes: optimistic, for information);
* `loco_corr_all_chromosomes`: as `loco_corr` with all 22 chromosomes left out, for runs
  that provide `OUTDIR/loco/pops.<trait>.loco.preds` (`ours.sh` on `multi`).

**Performance**: wall time, CPU time and peak memory of the timed commands; `steps` splits
the published program's cost into default fits (`full`) and left-out chromosomes (`loco`).

## Many traits (set `multi`)

The published program is run once per trait.  `ours.sh` runs the 16 traits in one call
and, for information (separate files, not in the run's totals): with one thread, the same
16 traits one call each (`perf_single.tsv`) and read from the published layout
(`perf_pubfmt.tsv`); with eight threads, all 22 chromosomes left out for all 16 traits
(`perf_loco.tsv`), which the published program would need 16 x 22 further runs for; with
both, the 16 traits with one common covariance ridge (`perf_shared.tsv`,
`--error-cov-ridge 1.0`: not the published model, shown for what shared whitening saves).

What can be shared between traits is limited by the published covariance ridge, which
depends on `var(Z)` of each trait: the Cholesky factor that whitens the features differs
between traits even when their MAGMA correlations are identical.  Shared are the inputs
(read once) and the smallest eigenvalue of the correlation blocks.

## Recorded results

One job per set on the exclusive benchmark node (published program, then ours with one and
with eight threads, back to back); `expected/<set>/<run>/` on the cluster holds the outputs,
`perf.tsv`, `run.log` and `score.json`.  Peak memory is that of the largest single process
(with eight threads the workers hold further memory of their own).

| set | run | Track A | wall s | CPU s | peak memory MB | speed-up | memory ratio |
|---|---|---|---|---|---|---|---|
| dev | published | | 1007.0 | 996.7 | 7469 | | |
| dev | ours, 1 thread | pass (16 of 16) | 46.3 | 41.0 | 1509 | 21.8 | 5.0 |
| dev | ours, 8 threads | pass (16 of 16) | 19.5 | 49.0 | 1701 | 51.6 | 4.4 |
| test | published | | 790.4 | 781.9 | 7413 | | |
| test | ours, 1 thread | pass (16 of 16) | 36.0 | 31.3 | 1373 | 22.0 | 5.4 |
| test | ours, 8 threads | pass (16 of 16) | 18.1 | 37.3 | 1708 | 43.7 | 4.3 |
| multi | published (16 runs) | | 982.6 | 974.6 | 7449 | | |
| multi | ours, 1 thread | pass (16 of 16) | 59.2 | 56.8 | 2157 | 16.6 | 3.5 |
| multi | ours, 8 threads | pass (16 of 16) | 20.4 | 76.5 | 1953 | 48.2 | 3.8 |

A check is one trait's three files, for the default fit or for one left-out chromosome.
Of the published program's time on `dev`, 280 s are the 4 default fits and 727 s the 12
runs that leave a chromosome out (`test`: 207 s and 583 s).

**Track A, largest deviations** (relative, over all traits, folds and both thread counts):
coefficients 1.1e-9; scores 2.2e-9; marginal `beta` 6.4e-10, `se` 3.2e-14, `pval` 3.7e-12;
`Y_proj` 1.4e-10; selected features, penalties and gene flags identical.  Marginal `r2`
agrees to 1.4e-14 in absolute terms; relative to an `r2` that happens to be near zero that
is up to 5e-3, which is what its absolute tolerance of 1e-9 is for (it was set beforehand
for this reason).  No tolerance was changed after the comparisons were run.  The
differences are rounding: sums are taken in another order and the ridge is solved from the
Gram matrix instead of an SVD.

**Track B** (simulated traits; identical for the published program and ours to the digits
shown, as it must be when Track A passes):

| set | traits | `loco_corr` | `fit_corr_in_sample` | `causal_selected` | `noncausal_selected` | `feature_auc` |
|---|---|---|---|---|---|---|
| dev | d1-d3 | 0.716 (chromosomes 6, 16, 21: 1,805 genes) | 0.731 | 0.68 | 0.28 | 0.770 |
| test | t1, t2 | 0.695 (chromosomes 1, 12, 22: 3,130 genes) | 0.728 | 0.70 | 0.24 | 0.785 |
| multi | m1-m16 | 0.654 (all 22 chromosomes; ours only) | 0.692 | 0.54 | 0.19 | 0.737 |

Per trait `loco_corr` ranges from 0.62 (`t2`: 1,000 causal features, 39% of them selected)
to 0.77 (`t1`: 10 causal features, all selected).  The correlations are high because the
simulated signal is exactly of the form PoPS fits; they are not an estimate of what PoPS
achieves on real traits.

**Many traits** (`multi`, 16 traits; informational runs of `ours.sh`):

| run | threads | wall s | CPU s | peak memory MB |
|---|---|---|---|---|
| one call, 16 traits | 1 | 59.2 | 56.8 | 2157 |
| 16 calls, one trait each | 1 | 93.3 | 88.6 | 1252 |
| one call, published feature layout | 1 | 61.4 | 57.9 | 2160 |
| one call, common covariance ridge (not the published model) | 1 | 38.8 | 36.3 | 1986 |
| one call, common covariance ridge (not the published model) | 8 | 15.0 | 46.6 | 1638 |
| one call, all 22 chromosomes left out for the 16 traits | 8 | 89.5 | 470.3 | 2218 |

One call is 1.6 times faster than 16 calls, not more, because under the published rule
each trait needs its own whitening and its own ridge fit; the gain is the inputs read once.
The published program has no counterpart of the last row: it would take 16 x 22 more runs
(about 50 s each).

**All chromosomes for one trait** (`loco22_check.sh`, trait `d2`; not one of the sets; run
on a shared node of another type, both programs in the same job, so the ratio is indicative):
the published program's 23 runs took 1342.5 s (7336 MB); ours 50.3 s on one thread (1153
MB, 26.7 times faster) and 21.1 s on eight (63.6 times); all 23 checks of Track A pass;
`loco_corr` over all chromosomes 0.770 for both.

## Prior art the evaluator should know about

MAGMA gene-set and gene-property analysis fits one feature at a time with the same error
model; DEPICT prioritises genes from reconstituted gene sets; PoPS is the joint, penalised
version.  Its leave-one-chromosome-out use (in the paper and in most applications) is done
by wrapper scripts that call `pops.py` once per chromosome.
