# Task 01: LD Score estimation

## Goal (plain language)

Genetic variants that sit close together on a chromosome are correlated ("linkage
disequilibrium", LD).  The *LD Score* of a variant is the sum of its squared correlations
with all variants within a window around it; with functional annotations, one sum per
annotation (each neighbour counted with its annotation value).  LD Scores are the input of
LD Score regression (task 02).  Computing them means correlating every variant with
thousands of neighbours across a reference panel of a few hundred people, for millions of
variants.

## Published method

`ldsc.py --l2` (Bulik-Sullivan et al. 2015, Finucane et al. 2015;
https://github.com/bulik/ldsc, source in `tools/ldsc`).  The exact command is in
`reference.sh`.

## Inputs (`data/ldsc/`)

| file | content |
|---|---|
| `1000G.EUR.QC.<chr>.{bed,bim,fam}` | PLINK genotypes of 489 Europeans (1000 Genomes Phase 3), with genetic positions (cM) in the `.bim` |
| `baselineLD.<chr>.annot.gz` | 97 annotations per variant (baseline-LD v2.2) |
| `print_snps.txt` | the variants to report (HapMap3) |

Sets: **dev** = chromosome 22 (141,123 variants); **test** = chromosomes 21 (138,712) and
10 (510,501).  Each chromosome is run twice: `plain` (one LD Score) and `annot` (97).

## Data formats

Both tools read the same PLINK `.bed` files (2 bits per genotype) and gzipped annotation
tables; the suite has no separate format for this task.

## Required outputs

For every chromosome `C` and mode `M` in `plain`, `annot`, in the output directory:

* `M.C.l2.ldscore.gz`: tab-separated, columns `CHR SNP BP` then one LD Score column per
  annotation, three decimals, restricted to `print_snps.txt`
* `M.C.l2.M` and `M.C.l2.M_5_50`: number of variants (all / minor-allele frequency > 5%)
  per annotation

Window: 1 cM on each side (`--ld-wind-cm 1`).

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` that writes the files above into `OUTDIR` and
wraps every timed command as `$TI <label> OUTDIR/perf.tsv -- <command>` (see `ours.sh`).

## Scoring (`score.py`)

* **Track A (same output).**  `.l2.M` / `.l2.M_5_50` equal to a relative 1e-9 (sums of
  continuous annotations depend on the order of summation in the last digits); every LD Score within 0.0015 of
  the published tool's (the files are rounded to three decimals: this allows a difference of
  one unit in the last printed digit).
* **Track B.**  Not applicable: the statistic is defined by the published method.  A
  different estimator of LD Scores is judged by the heritability estimates it produces
  (task 02).
* **Performance.**  Wall time, CPU time and peak memory against `ldsc.py` in the same job.

## Prior art the evaluator should know about

`ldsc.py` computes the statistic in blocks of 50 variants (`--chunk-size`), which makes the
window of each variant depend on its block.  PLINK 2 (`--ld-score`) and LDAK compute a
closely related statistic with an exact per-variant window: faster, but not the same
numbers (97.7% of the variants of chromosome 22 differ from `ldsc.py`).  A Python 3 port of
ldsc is maintained at https://github.com/CBIIT/ldsc.
