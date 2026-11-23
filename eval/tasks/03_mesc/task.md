# Task 03: mediated expression score regression (MESC)

## Goal (plain language)

Many genetic variants affect a disease by changing how much of a gene is produced (its
*expression*).  MESC estimates what fraction of a trait's heritability is *mediated* by the
expression of genes, in two steps.

1. **Expression scores.**  From a panel of people with both genotypes and expression
   measurements, estimate for every gene (a) how heritable its expression is from nearby
   variants (*cis-heritability*, a variance-component / REML estimate) and (b) the effect
   of each nearby variant on expression (a LASSO fit).  Genes are grouped into five bins by
   cis-heritability; a variant's expression score for a bin is the sum over the bin's genes
   and over the variant's neighbours of squared, LD-weighted effects on expression.
2. **Regression.**  Regress the GWAS statistics of a trait on the expression scores together
   with ordinary LD Scores (task 02).  The coefficients of the expression scores give the
   mediated heritability `h2med` and the proportion `h2med / h2`, with block-jackknife
   standard errors.

Step 1 is thousands of small REML and LASSO problems; step 2 is one regression per trait.

## Published method

MESC, Yao et al. 2020 *Nat Genet* 52:626, https://github.com/douglasyao/mesc (Python 2.7;
source and its GCTA binary in `tools/mesc`).  `run_mesc.py --compute-expscore-indiv` starts,
per gene, PLINK 1.9 three times and the bundled `gcta_nr_robust` once;
`run_mesc.py --h2med` is the regression.  Exact commands: `reference.sh`.

## Inputs (`data/mesc/`, paths in `sets.sh`)

| file | content |
|---|---|
| `<set>/sim.expression.txt.gz` | expression matrix: `GENE CHR GENE_COORD` and one column per individual (489) |
| `<set>/sim.covar` | expression covariates `FID IID C1 C2` |
| `data/ldsc/1000G.EUR.QC.<chr>.{bed,bim,fam}` | genotypes of the same 489 individuals (1000 Genomes EUR), also the LD reference |
| `<set>/sim.<k>.sumstats.gz`, k = 1..20 | GWAS summary statistics (`SNP A1 A2 N Z`) |
| `<set>/expscore/fixed.<chr>.{expscore.gz,G,ave_h2cis,gannot.gz,hsq,lasso}` | expression scores computed once by MESC, given to every tool for the regression step |
| `mesc_data/` | MESC's own `data/` directory, chromosomes 21 and 22: HapMap3 variant list, pruned baseline-LD v2.0 LD Scores, regression weights, allele frequencies, gene coordinates |
| `<set>/sim.eqtl.txt` | (not used by the task) marginal cis-eQTL statistics of the same expression data |

The published tool needs about 1.7 s per gene, so each set is **one chromosome and at most
250 genes**: **dev** = chromosome 22 (247 genes, 20 traits), **test** = chromosome 21
(247 genes, 20 traits).  Expression and traits are simulated on the 1000 Genomes panel
(`suite/ldsc/sim/simulate_mesc.py`, commands in `setup/stage_ldsc_family.sh`); the traits
have heritability only on that chromosome.

| | dev | test |
|---|---|---|
| genes with zero cis-heritability | 25% | 40% |
| genes affecting the trait | 20% | 40% |
| trait heritability (on the chromosome) | 0.02-0.06 | 0.01-0.04 |
| mediated proportion | 0.05-0.4 | 0.1-0.6 |
| GWAS sample size | 100,000-400,000 | 150,000-500,000 |
| non-mediated effects | 0.5% of variants | 2% of variants |

Because the files are per chromosome, the regression is run in MESC's single-file mode
(`--exp`, `--ref-ld`, `--w-ld`, `--frqfile` instead of the `-chr` forms).

## Many traits (set `multi`)

Expression scores do not depend on the trait: they are computed once per expression panel
and reused for every GWAS.  The `multi` set therefore times only the regression step, for
200 traits from one set of expression scores: chromosome 22, 247 genes, the dev
architecture with a new seed (`data/mesc/multi/`, expression scores computed once by MESC:
`multi/expscore/fixed.22.*`).  Required outputs: `fixed.sim.<k>.{all,categories}.h2med`,
k = 1..200.  Track A as on the other sets; Track B is computed from these files (i.e. with
MESC's expression scores) against `truth/multi/sim.truth_traits.tsv`.  The published tool
is run once per trait.

What makes fastStatGen's cost per trait fall: nothing.  `fastmesc --h2med` also takes one
trait per run and re-reads the LD Scores and expression scores each time, so on one thread
it has no advantage here; with THREADS > 1 `ours.sh` runs that many single-threaded traits
at a time (reported peak memory is then that of one process, not their sum).

## Data formats

No native format: `fastmesc` reads the same text files as MESC.  (Its expression-score
step also leaves a TWAS weight panel `own.<chr>.weights.{npz,pos,hsq.tsv}` behind, which
other tools of the suite read, but `fastmesc` itself cannot take it as an input.)

## Required outputs

* Step 1, from the tool's own estimation: `own.<chr>.expscore.gz` (`CHR SNP BP` + one column
  per cis-heritability bin), `own.<chr>.G` (genes per bin), `own.<chr>.ave_h2cis` (mean
  cis-heritability per bin), `own.<chr>.hsq` (`Gene Chrom h2cis h2cis_se h2cis_p`).
* Step 2, for every trait k: `fixed.sim.<k>.all.h2med` and `fixed.sim.<k>.categories.h2med`
  (from the fixed expression scores) and `own.sim.<k>.all.h2med`,
  `own.sim.<k>.categories.h2med` (from the tool's own), in MESC's format (`.all.h2med`: rows
  `h2med`, `h2nonmed`, `h2`; columns `Quantity Estimate SE(Estimate) Estimate_over_h2
  SE(Estimate_over_h2)`).

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` writing the files above, every timed command
wrapped as `$TI <label> OUTDIR/perf.tsv -- <command>` (labels `expscore.*`, `h2med.fixed.*`,
`h2med.own.*` give the per-step totals).

## Scoring (`score.py`)

* **Track A (same output)** is defined on the deterministic part of MESC, the regression:
  every cell of `fixed.sim.<k>.all.h2med` and `fixed.sim.<k>.categories.h2med` within 1e-6
  relative + 1e-9 absolute of MESC's.
  The expression scores a tool builds itself are compared with MESC's **for information
  only** (correlation of cis-heritabilities and of each expression-score column, genes per
  bin, and the difference of the resulting `h2med` in units of its standard error): MESC
  cannot reproduce its own (PLINK draws the LASSO penalty from clock-seeded permutations),
  its GCTA binary stops short of the REML optimum, and it drops genes whose REML or LASSO
  "did not converge".
* **Track B (accuracy).**  From `own.sim.<k>.all.h2med` against the simulated truth
  (`truth/<set>/sim.truth_traits.tsv`), over the 20 traits.  Headline: `h2med_rel_bias`
  (mean error / mean true h2med), `h2med_rmse`, `prop_bias` and `prop_rmse` (error of
  `h2med / h2`).  Also: mean SE, SD of the error, coverage of estimate +/- 1.96 SE,
  correlation with truth, relative bias of total h2.
  Stated in advance: with one chromosome, 247 genes and an expression panel of 489 people
  the estimates are noisy and biased downward for every tool (the published tool's own row
  is the calibration point); the truth counts heritability at all variants, the regression
  estimates that of common variants.
* **Performance.**  Wall time, CPU time, peak memory against MESC in the same job, in total
  and per step.

## Prior art the evaluator should know about

* No other implementation of MESC was found.  fastStatGen's `fastmesc` reproduces `--h2med`
  and the summary-statistic expression scores exactly; for individual-level data it used to
  emulate GCTA and PLINK (matching MESC's cis-heritabilities to 5 decimals for 97% of genes)
  and now uses the suite's shared REML and LASSO instead, which agree with MESC's
  statistically (cis-heritability correlation 0.999 genome-wide, `h2med` within 0.1 SE) but
  not digit for digit.  It does not pass a digit-level comparison of step 1 and is not meant to.
* Defects of the published tool (`suite/ldsc/README.md`, section 5.5): the bundled GCTA takes
  half Newton steps and reports cis-heritability standard errors that are 1/sqrt(2) of the
  conventional ones; ~1% of genes fail to converge; with `--gene-sets` genes and bins are
  paired through Python 2 set ordering (gene sets are not part of this task).
* The per-gene quantities of step 1 are what a TWAS weight panel holds (task 05): any fast
  REML + penalised regression engine can produce them; S-PrediXcan / FUSION weights are the
  usual alternatives.
