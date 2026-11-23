# Task 05: expression prediction weights (TWAS step 1)

## Goal (plain language)

How much of a gene is transcribed ("expression") differs between people, partly because of
genetic variants near the gene.  In a reference study with both genotypes and measured
expression (a few hundred people), one can learn for each gene a recipe that predicts its
expression from the nearby variants: one number ("weight") per variant.  These recipes are
later applied to disease studies that have no expression data (task 06).  For every gene the
task is: (1) test whether expression is heritable at all (genes that are not are skipped),
(2) fit several prediction models (best single variant, lasso, elastic net, ridge/BLUP),
(3) estimate by cross-validation how well each predicts.  A few hundred correlated variants,
a few hundred people, thousands of genes.

## Published method

`FUSION.compute_weights.R` (Gusev et al. 2016 *Nat Genet*; https://github.com/gusevlab/fusion_twas,
source in `tools/fusion_twas`), one R process per gene, which calls PLINK 1.9 (`--lasso`,
file handling), `gcta_nr_robust` (REML heritability; GCTA 1.21, shipped with FUSION), GEMMA
0.98.5 (`-bslmm 2` = BLUP) and glmnet 5.2 (`cv.glmnet`, alpha = 0.5), binaries in
`tools/twas_bin`.  Models run: `blup,lasso,top1,enet` (FUSION's default set), 5-fold
cross-validation, covariates, heritability gate P < 0.01.  BSLMM (a Markov chain through
GEMMA, 7-32 minutes per gene in FUSION) is left out.  The exact command is in `reference.sh`.
GEMMA is called through a three-line wrapper that redirects its output directory (FUSION
issue #19: without it `blup` produces no weights).

## Inputs (`data/twas/weights/<batch>/`)

| file | content |
|---|---|
| `genes.tsv` | `gene chr start end nsnp`: the genes of the batch |
| `genes/<gene>.{bed,bim,fam}` | PLINK genotypes of the study individuals at the variants within 500 kb of the gene |
| `genes/<gene>.pheno` | `FID IID expression` |
| `covar.txt` | covariates (`FID IID C1 ...`, header) to adjust the expression for |
| `study.<chr>.{bed,bim,fam}` | the same genotypes by chromosome |
| `../../LDREF/1000G.EUR.<chr>` | the reference panel the study individuals were drawn from (not needed to fit) |

Simulated eQTL studies on real genotypes (1000 Genomes Europeans, HapMap3 variants;
`twas/sim/simulate_expression.py`): per gene a random architecture (1 causal variant to a
third of all variants; cis-heritability 0 for 10% of genes, else 0.02-0.5), covariates
explaining 20% of the variance, missing genotype calls.

| set | batch | genes | individuals | notes |
|---|---|---|---|---|
| dev | `d1` | 40 (chromosomes 21, 22) | 400 | 5 covariates, 0.2% missing calls |
| test | `t1` | 40 (chromosomes 19, 20) | 400 | same study as `d1` |
| test | `t2` | 20 (chromosome 18) | 250 | another study: other individuals, 3 covariates, 1% missing calls, other seed |

## Data formats

| | original (read by FUSION) | native (read by `fasttwas weights --expr`) |
|---|---|---|
| expression | one `genes/<gene>.pheno` per gene (400 kB for 40 genes) | one matrix `data/twas/native/weights/<batch>/expr.bed.gz`: `#chr start end gene_id <IID>...`, one row per gene (68 kB) |
| genotypes | one PLINK fileset per gene, overlapping windows (14 MB for 40 genes) | `study.<chr>` once per chromosome (3.5 MB bed for chromosomes 21 + 22); the cis window is cut on the fly |
| one-time conversion | | `make_expr_matrix.py`: 0.1-0.2 s per batch (`data/twas/native/prep.tsv`), not part of the timed run |

The published tool reads the original format; `ours.sh` the native one.  A submission may
use either.

## Required outputs

For every batch `B` of the set, in the output directory:

* `B.weights.tsv.gz`: tab-separated `gene SNP A1 A2` and one column per model (`top1 lasso
  enet blup`; a model may be absent): the weight of allele `A1`, to be multiplied with the
  **standardised** genotype (mean 0, variance 1), which is how FUSION applies all its
  weights.  `top1` holds the marginal association Z-score of every variant (FUSION's
  convention; the prediction uses the variant with the largest |Z|).  Only genes that pass
  the heritability gate.
* `B.summary.tsv`: `gene has_weights hsq hsq_se hsq_pv cv_r2_<model> cv_pv_<model>`, one row
  per gene of `genes.tsv`.

`collect.py WGT_DIR OUT_PREFIX GENES.tsv` makes both tables from FUSION-format
`<gene>.wgt.RDat` files (both `reference.sh` and `ours.sh` use it, outside the timed
commands).

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` that writes the files above and wraps every
timed command as `$TI <label> OUTDIR/perf.tsv -- <command>`.

## Scoring (`score.py`)

* **Track A (same output as FUSION).**  Counted on what FUSION computes deterministically:
  * the same genes pass the gate (a gene whose FUSION LRT P-value is within 0.005-0.02 may
    fall on either side of the 0.01 threshold);
  * `hsq` within 0.001 (the bundled GCTA stops up to 1e-4 short of the REML optimum);
  * `top1`, `enet` and `blup` weights: for every gene, max |difference| <= 1e-3 x the
    largest |weight| of the model (FUSION passes numbers through 6-7 digit text files, and
    its solvers stop at loose tolerances); their cross-validated R2 within 0.001.
  * **Not counted, reported:** the lasso.  PLINK sets the lasso's penalty from an unseeded
    random draw, so FUSION's own lasso weights change from run to run (two runs of
    `reference.sh` on these sets: every other output identical, lasso weights different in
    56 of 67 genes, by up to 2.6% of the largest weight; correlation >= 0.999); `hsq_se` (the bundled GCTA reports 1/sqrt(2) of the
    asymptotic standard error).
  Matching `enet` in practice requires reproducing `cv.glmnet`'s internal folds, i.e. R's
  random-number stream after `set.seed(1)`, and glmnet's path and stopping rule.
* **Track B (better prediction).**  For every simulated gene with a genetic component, the
  squared correlation between predicted expression and the **true** genetic value in the
  reference-panel individuals that were *not* in the study (89 for `d1`/`t1`, 239 for `t2`).
  Headline `r2_best`: the model with the highest cross-validated R2 *reported by the
  submission* (what a TWAS would use), averaged over **all** heritable genes of the set,
  a gene without weights counting 0.  Also reported: the mean per model over the genes with
  weights, and the number of non-heritable genes that were given weights.
* **Performance.**  Wall time, CPU time and peak memory against FUSION in the same job.

## Many genes (set `multi`)

Weights are computed per gene, so the scaling question of this task is the number of
genes, not of GWAS traits.  The third set is one larger batch: `m1` = **120 genes on
chromosomes 12-17** of the same simulated study as `d1` / `t1` (400 individuals, 5
covariates), the most genes FUSION finishes within the job limit (recorded: 1,366 s, one R
process per gene).  Native input: `native/weights/m1/expr.bed.gz` (200 kB, built in 0.2 s)
+ `study.<chr>`; original: 120 per-gene filesets (37 MB).  Scoring as on the other sets
(truth in `truth/multi/`).

Recorded (exclusive node): FUSION 1,366 s = 11.4 s per gene (9.6 s on `d1`, 8.1 s on `t1`);
fastStatGen 72.7 s on one core = 0.61 s per gene (0.71 on `d1`, 0.70 on `t1`), i.e. 18.8x
(13.6x on `dev`, 12.1x on `test`), and 10.7 s on eight cores (128x; 69x on `dev`, 61x on
`test`).  The per-gene gain on one core grows only moderately with the batch, and most of
that is not batch size: FUSION is slower per gene on these chromosomes, while fastStatGen's
fixed start-up and per-chromosome genotype loading are spread over more genes.  On eight
cores a larger batch keeps all workers busy (genes are independent, one worker per cis
window).  Nothing is shared between genes of different windows, so no further growth is to
be expected from still larger batches.

## Prior art the evaluator should know about

* No output-equivalent fast re-implementation of FUSION's weight computation was found
  (November 2026); existing pipelines wrap the R script.
* fastStatGen's `fasttwas weights` (`ours.sh`) fits all models from shared computations
  (one kinship eigen-decomposition for the gate and BLUP, one coordinate-descent solver and
  one penalty grid with nested folds for lasso and elastic net).  It is a **Track B**
  solution: same models and accuracy, not FUSION's digits (elastic-net weights correlate
  ~0.997 with FUSION's, h2 differs in the third decimal because the kinship is standardised
  differently, BLUP is fitted on the standardised scale).  An exact mode that reproduced
  FUSION's numbers (porting PLINK's lasso, glmnet's path, R's random numbers and the GCTA
  iteration) existed and was 3-25x faster than FUSION; it was removed from the suite
  (git history, commit `733a61d`).
* Known defects of the published tool chain, which a Track B solution need not reproduce
  (`twas/README.md`, "Findings"): cross-validation of lasso/BLUP uses sign-flipped weights at
  variants whose minor allele differs in a fold; BLUP weights are per-allele effects applied
  to standardised genotypes; GCTA's standard errors and early stop.
* Other weight models (not FUSION-compatible outputs): PrediXcan's nested elastic net, TIGAR
  (Dirichlet-process regression), SuShiE, MAGEPRO, OTTERS/SUMMIT (from summary statistics).
  Faster elastic-net solvers (adelie, biglasso, snpnet) solve the same problem with other
  paths and tolerances.
