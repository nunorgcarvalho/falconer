# Task 14: MAGMA gene and gene-set analysis

## Goal (plain language)

A genome-wide association study reports one test statistic per genetic variant.  Genes are
easier to interpret than variants, so the statistics of the variants in and around a gene
are combined into one statistic per gene, and the gene statistics are then asked whether
the genes of a biological pathway ("gene set") are more associated than other genes.
Variants close together are correlated, so both steps need the correlations seen in a
reference panel of genomes.  The task: from one or many studies' summary statistics, a
reference panel, gene locations and a collection of gene sets, produce the gene results,
the correlations between neighbouring genes, and the gene-set results.

## Published method

MAGMA v1.10 (de Leeuw, Mooij, Heskes, Posthuma 2015; https://cncr.nl/research/magma/).

* `--annotate window=up,down`: a SNP belongs to a gene when it lies between the gene's
  start minus `up` and its stop plus `down` (swapped for genes on the minus strand).
* Gene analysis from summary statistics (`--bfile panel --pval file ncol=N --gene-annot`),
  model `snp-wise=mean`: the statistic is the sum of the squared SNP Z-scores of the gene;
  its null distribution is that of a weighted sum of chi-square(1) variables whose weights
  are the eigenvalues of the SNP correlation matrix in the panel.  Details that the manual
  leaves open and that were read from the distributed source code: eigenvalues below 1e-4
  of the mean are dropped; a gene with more SNPs than min(panel size / 2, 1000) is cut into
  blocks whose p-values are combined by Brown's method; SNPs missing from the panel or
  without a p-value are dropped, as are panel SNPs with more than 5% missing calls or no
  variation; SNPs listed twice in the GWAS file are dropped; the tail probability is
  computed with Imhof's formula and, when that fails, by simulation with a floor of 5e-10.
* `.genes.raw`: per gene the Z-score (normal quantile of the p-value) and the correlations
  with the preceding genes within 5 Mb: sum of squared SNP-SNP correlations between the two
  genes over the square roots of the within-gene sums, computed on every s-th SNP of genes
  (or blocks) with 100 or more SNPs.
* Competitive gene-set analysis (`--gene-results x.genes.raw --set-annot sets`):
  generalised least squares of the gene Z-scores (truncated at -3 and at 6 standard
  deviations above the mean) on set membership, residual covariance = gene-gene correlation
  matrix to the power 1.1 with eigenvalues below 0.1 dropped per block of linked genes,
  after residualising on gene size, gene density, inverse minor allele count (and sample
  size when it varies) and their logarithms; one-sided test.

MAGMA's other gene models (`snp-wise=top`, `multi=snp-wise`) evaluate their p-values by
random simulation; they are not part of this task.

## Inputs

| file | content |
|---|---|
| `data/magma/<set>/<trait>.sumstats.gz` | one study: `SNP A1 A2 Z N` |
| `data/magma/<set>/pval/<trait>.pval` | the same study as MAGMA reads it: `SNP P N` |
| `data/magma/<set>/traits.txt`, `sets.txt` | the studies of the set; gene sets, one per line (name, Entrez gene ids) |
| reference panel (`env/magma.sh`: `magma_set`) | 1000 Genomes Phase 3 Europeans, 489 individuals, one PLINK file set |
| `tools/magma/loc/NCBI37.3.gene.loc` | gene locations distributed with MAGMA (build 37; 19,427 protein-coding genes) |

| set | panel | window (kb) | studies | gene sets |
|---|---|---|---|---|
| `dev` | HapMap3 SNPs, chromosomes 1-22 (1.19 M SNPs) | 35, 10 | PRAD (real prostate-cancer GWAS, N = 140,254) and 1 simulated trait | 1,721 Reactome pathways + 200 random sets |
| `test` | all common SNPs, chromosomes 20-22 (0.50 M SNPs) | 10, 10 | PRAD and 3 simulated traits (one of them null) | 212 + 200 |
| `multi` | HapMap3 SNPs, chromosomes 19-22 (88 k SNPs) | 35, 10 | 24 simulated traits: 16 with causal genes, 8 null | 379 + 200 |

Gene sets: Reactome pathways (ReactomePathways.gmt, CC0) with gene symbols mapped to Entrez
ids through the gene-location file, restricted to the chromosomes of the set and to
pathways with at least 10 (test: 8) and at most 500 mapped genes, plus 200 sets of genes
drawn at random (`RANDOM_*`, sizes drawn from the pathways').  PRAD is reported at HapMap3
SNPs only: on the dense panel of `test` it covers about a tenth of the panel's SNPs, which
is the situation in which a tool should tell the user to impute first.

### How the simulated traits are made (`simulate.py`)

The Z-scores are simulated directly, on the genotypes `X` of the panel that the tools are
then given (standardised, `n` = 489):

    z = sum_j delta_j r_j + e

* `e = X'u / sqrt(n - 1)` with `u ~ N(0, I_n)`, drawn independently per block of about 8 Mb
  (block boundaries are placed between genes).  The null part therefore has exactly the
  panel's LD within a block and is independent between blocks and chromosomes.
* A trait with signal has causal genes: a fraction (0.3; test 0.4) of the genes of 2-3
  randomly chosen Reactome sets (the "enriched" sets), plus 10-30 genes drawn from all
  genes.  Each causal gene gets one or two causal SNPs inside the gene body; a causal SNP
  `j` shifts the Z-scores of all SNPs within 1 Mb by `delta_j` times their panel correlation
  `r_j` with it, `|delta_j|` uniform in 3.5-5.5 (test: 3-5), random sign.
* Null traits have no causal SNP.  In `multi`, 6 of the 16 traits with signal each lack a
  random 2% of the SNPs (each a different 2%), as studies with different variant coverage do.
* Truth: a gene is `causal`, `near` (not causal, body +- 50 kb within 1 Mb of a causal SNP)
  or `null` (its statistics are exactly null by construction); a set is `enriched`,
  `random` or `other`.

What this simulation does not test: the LD of the GWAS equals the LD of the panel
(in-sample LD), so calibration here is the calibration of the method's null distribution,
not the effect of a mismatched panel; effects are sparse (no polygenic background).

## Required outputs

In `OUTDIR`: `annot.genes.annot`; per trait `<trait>.genes.out`, `<trait>.genes.raw` and
`<trait>.gsa.out`, in MAGMA's formats (`.genes.raw` must be readable by MAGMA's gene-set
step and by PoPS).  Optional: `fixed/<trait>.gsa.out`, the gene-set analysis of the
published program's own `.genes.raw` (`expected/<set>/reference/<trait>.genes.raw`).

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` (see `ours.sh`); timed commands wrapped as
`$TI <label> OUTDIR/perf.tsv -- <command>`.

## Scoring (`score.py`)

**Track A (same answer as MAGMA).**  Tolerances follow from what is computed: MAGMA works in
single precision and prints five significant digits.

* `annot`: identical lines.
* `.genes.out`: same genes; `NSNPS`, `N`, `NPARAM` identical; for genes with a reference
  p-value of 1e-8 or more, `|P - P_ref| <= 1e-3 P_ref + 1e-10` (and `ZSTAT` within 0.002);
  for genes with a reference p-value below 1e-8 only "also below 1e-7" is required.
  Reason for the split, known from MAGMA's source before any comparison: its Imhof
  quadrature has an absolute tolerance near 1e-11, and its fallback is a simulation with at
  most 1e9 draws that returns 5e-10 when no draw exceeds the statistic.  Its p-values below
  about 1e-9 are therefore either quadrature noise or that floor (the score reports how
  many reference genes are below 1e-8 and how many sit exactly at 5e-10).
  **Loosened after the first comparison:** up to 0.1% of the gene p-values of a set (all
  traits together) may be outside this tolerance (`gene_p_budget` in the score; its
  `strict_pass` says whether any is).  On `dev`, 18 of 36,253 gene p-values of 1e-8 or more
  differ by more than the tolerance, by 0.1% to a factor of ten; on `multi` 16 of 61,320.
  For the largest differences the tail probability was recomputed by importance sampling
  and, for genes with two components, by numerical convolution (`check_tail.py`): every one
  agrees with the submission and not with MAGMA, whose quadrature is least accurate for
  genes of two SNPs in strong LD and for p-values below about 1e-5.
* `.genes.raw`: the same pairs of genes have a correlation and every correlation is within 1e-4;
  mean minor allele count within 1e-4 (relative).  Correlations are compared as values of gene
  pairs, in whichever of the two rows they are stored: MAGMA's order of genes with identical
  start and stop is not stable from run to run (it differs between the two traits of `dev`).
* `fixed/*.gsa.out` (gene-set step on MAGMA's gene results): `BETA`, `BETA_STD`, `SE`, `P`
  within `1e-4 |ref| + 1e-7`.
* `.gsa.out` end to end: `BETA`, `BETA_STD`, `SE` within `0.01 |ref| + 0.01`, `log10 P`
  within 0.02.  Required only for traits whose reference gene analysis has no p-value below
  1e-8; for the other traits it is reported under `informational`, because the gene-set
  regression then inherits the published program's unreliable Z-scores of its most
  significant genes.  (This last rule was written after seeing that the end-to-end
  comparison on PRAD, which has 40-odd such genes, cannot hold under any tolerance; the
  other tolerances were fixed beforehand.)

**Track B (against the simulation truth).**

* genes: `fpr_0.05`, `fpr_0.001` = fraction of exactly-null genes (all genes of null
  traits, `null` genes of the other traits) below the threshold; `power_bonferroni` =
  fraction of causal genes with `P < 0.05 / number of genes`.
* sets: `fpr_0.05` over the 200 random sets of every trait; `power_0.01` over the sets
  simulated as enriched.

**Performance**: wall time, CPU time and peak memory as on every task; MAGMA has no threads
and is run once per trait.  On `multi` with one thread `ours.sh` also runs the 24 traits one
call each (`perf_single.tsv`, not in the totals): `performance.many_traits` in `score.json`.

## Many traits (set `multi`)

The annotation, the decoding of the panel, the eigenvalues of every gene (or block) and the
gene-gene correlations depend only on which SNPs a study reports.  Traits that report the
same SNPs in a gene share all of it; per trait there remain the sums of squared Z-scores
and one tail probability per gene.  In the gene-set step the blocks of linked genes are
factorised once for all traits and all sets.

## Prior art the evaluator should know about

MAGMA is the standard tool; its gene results feed FUMA, PoPS and many pipelines.  Related
gene tests from summary statistics: VEGAS / VEGAS2 (simulation of the same sum statistic),
PASCAL (the same statistic with Davies' method), fastBAT (GCTA; Saddlepoint), H-MAGMA and
eMAGMA (other SNP-to-gene annotations for the same engine), LDAK-GBAT.  Methods for the tail
of a weighted chi-square sum: Imhof (1961), Davies (1980), Kuonen's saddlepoint
approximation (1999), Liu-Tang-Zhang moment matching (2009).
