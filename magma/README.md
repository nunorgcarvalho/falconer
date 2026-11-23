# falconer magma

Gene and gene-set analysis of GWAS summary statistics after MAGMA v1.10 (de Leeuw et al.
2015, https://cncr.nl/research/magma/), for one or many GWAS in one call.

```bash
# SNPs -> genes                                   (magma --annotate window=35,10 --snp-loc ... --gene-loc ...)
falconer magma --annotate --snp-loc panel.bim --gene-loc NCBI37.3.gene.loc --window 35,10 --out ann
# gene analysis, and gene sets in the same run     (magma --bfile panel --pval gwas ncol=N --gene-annot ...;
#                                                   magma --gene-results x.genes.raw --set-annot sets.txt)
falconer magma --bfile panel --sumstats a.sumstats.gz b.sumstats.gz --names a b \
               --gene-annot ann.genes.annot --set-annot sets.txt --threads 8 --out res
#  -> res.a.genes.out  res.a.genes.raw  res.a.gsa.out  res.b. ...          (MAGMA's file formats)
# gene sets from existing gene results (MAGMA's or ours)
falconer magma --gene-results res.a.genes.raw res.b.genes.raw --names a b --set-annot sets.txt --out res
```

GWAS input: the suite's format (`SNP ... Z N`; `--n` when there is no `N` column) or MAGMA's
p-value files (`--pval`, columns `SNP P [N]`).  The reference panel is one PLINK file set or
one per chromosome (`@` in `--bfile`).  `.genes.raw` is what MAGMA's own gene-set analysis
and PoPS read.

## In plain words

A gene is tested by adding up the squared test statistics of the variants in and around it.
Because neighbouring variants are correlated, the sum of, say, 40 variants does not behave
like 40 independent tests; how it does behave follows from the correlations among those 40
variants in a reference panel.  Neighbouring genes share correlated variants too, so their
results are correlated, and the gene-set test (are the genes of this pathway more associated
than other genes?) has to know by how much.  MAGMA computes all of this once per GWAS.  Most
of it does not depend on the GWAS at all, only on which variants the GWAS reports, so here
it is computed once for every group of GWAS that report the same variants in a gene.

## What the published program computes

Read from the source code distributed with MAGMA v1.10 and confirmed against the binary
(the manual does not specify these):

| step | rule |
|---|---|
| SNPs used | in the annotation, in the panel and in the GWAS file; a SNP listed twice in the GWAS file is dropped altogether; `N < 50` dropped; panel SNPs with more than 5% missing calls, no minor allele, or variance below 1e-8 dropped.  Alleles are not used |
| panel correlations | means over observed calls, missing calls set to the mean, products rescaled by `n / (n - missing)` per SNP (by `n / (n - missing in either)` when both SNPs have missing calls) |
| gene statistic | sum of the SNPs' chi-square(1) statistics (squared Z; from a p-value file, the chi-square quantile of the p-value) |
| null distribution | weighted sum of chi-square(1) variables, weights = eigenvalues of the SNP correlation matrix above 1e-4 times their mean |
| large genes | more SNPs than `min(n / 2, 1000)` (`n` = panel size): equal blocks of consecutive SNPs, block p-values combined by Brown's method with block correlations `sum r^2 / sqrt(sum r^2 sum r^2)` |
| `NPARAM` | `round(1 + prop (k - 1))`, `prop` from `sum lambda^2` between its values for complete and for no LD |
| `N` | mean of the SNPs' sample sizes, rounded; `ZSTAT` = normal quantile of the p-value |
| gene-gene correlation | genes within 5 Mb (as long as the first gene of MAGMA's queue is within 5 Mb): `sum r^2` between the genes' SNPs over the square roots of the within-gene sums; genes or blocks of 100 or more SNPs use every s-th SNP, `s = min(k / 50, 5)` |
| gene sets | see `falconer/magma.py` (truncation of Z at -3 and mean + 6 sd; correlations to the power 1.1; eigenvalues below 0.1 dropped per block of linked genes; residualisation on gene size, density, inverse minor allele count, sample size when it varies, and their logs; `effective genes - 2` degrees of freedom; sets with fewer than 2 analysed genes dropped; a set whose indicator keeps less than 2.5% of its variance after the intercept is skipped) |

One quirk of the binary is reproduced because the `.genes.raw` files would otherwise differ:
the correlation between a gene analysed in blocks and one that is not is divided once more by
the within-gene `sqrt(sum r^2)` of the latter.  One is not: MAGMA's order of genes with the
same start and stop varies from run to run; here they are ordered by gene id (as text).

## What is different

**The tail probability.**  MAGMA evaluates the weighted chi-square tail with Imhof's formula
by adaptive quadrature and checks the result against a moment-matched bound; when the
check fails it simulates, with up to 1e9 draws, and returns 5e-10 when no draw exceeds the
statistic.  Below roughly 1e-9 its p-values are therefore the floor 5e-10 or quadrature
noise (in a prostate-cancer GWAS: 5e-10 for genes whose p-value is 3e-46 and 6e-34), and
those genes take most of its run time.  Here the same integral is taken along the vertical
line through the saddle point of the cumulant generating function (`falconer/_magma.c`): the
factor `exp(K(s) - s q)` comes out of the integral, what is left is of order one, and the
result has the same relative accuracy (1e-9 asked) at 0.5 and at 1e-250.  Checked against
closed forms (equal weights, pairs of equal weights) and a direct convolution for two
components.  Consequences: p-values below about 1e-8 differ from MAGMA's and are right;
`ZSTAT` of those genes differs; gene-set results change for traits with such genes when a
set contains them (MAGMA's truncation at 6 standard deviations limits but does not remove
this).  For p-values above 1e-8 the two programs agree to MAGMA's precision, with rare
exceptions where MAGMA's quadrature or its simulation is off by up to a few percent (seen
for genes of two SNPs in almost complete LD).

**Cost.**

1. *One pass over the panel per gene.*  Genotypes are decoded for the gene's SNPs, scaled
   once so that a dot product of two rows is MAGMA's correlation, and kept (subsampled, in
   single precision) while the gene is within reach of later genes.
2. *All neighbours in one product.*  The correlations of a gene with every gene of its
   5 Mb neighbourhood come from one matrix product of the neighbours' rows with the gene's
   rows, followed by sums over row and column segments.
3. *Nothing but the statistic depends on the trait.*  Per gene, traits are grouped by the
   SNPs they report in it; a group shares eigenvalues, blocks, `NPARAM` and correlations
   (and the text of the `.genes.raw` correlation columns).  Per trait: a sum of squares per
   block and one tail probability, evaluated for all traits of the group in one call of the
   kernel.  When traits report different SNPs in a gene, each distinct SNP set gets its own
   eigenvalues, but the matrix product with the neighbours is still done once, on the union
   of the SNPs, and the sums for every pair of SNP sets are read off it.
4. *Gene sets.*  Every block of linked genes is factorised once; all traits that share genes
   and correlations and all sets are then matrix products.  With `--set-annot` in the gene
   analysis call the `.genes.raw` files are not read back.
5. *Threads* are worker processes over stretches of consecutive genes; each starts with the
   neighbours its first gene needs.

## Not implemented / limits

* MAGMA's other gene models: `snp-wise=top` and `multi=snp-wise` (their p-values come from
  random simulation in MAGMA, so there is no fixed answer to reproduce), principal-component
  regression on raw genotypes, burden scores for rare variants, covariates and interaction
  models, conditional and joint gene-set models, gene covariates (`--gene-covar`),
  meta-analysis of `.genes.raw` files, synonym files for SNP ids, chromosome-wise batches.
* Between genes (not within a gene), pairs of SNPs that both have missing calls in the
  panel are rescaled per SNP rather than by their joint missingness (a difference of order
  missing-rate squared; none in panels without missing calls such as 1000 Genomes).
* Set names of 30 or more characters are abbreviated in `VARIABLE` as MAGMA does (first 28
  characters and `...`, full name in `FULL_NAME`); MAGMA's numbering of abbreviations that
  collide is not reproduced.  Column widths of the two formatted files can differ from
  MAGMA's by spaces.
* Correlations are accumulated from single-precision products (as in MAGMA); runs with
  different numbers of threads or traits can differ in the sixth significant digit of a
  correlation and, rarely, in the last printed digit of a gene-set result.
* Nothing is imputed.  A GWAS with statistics for fewer than 80% of the panel's usable
  SNPs in genes gets the suite's warning to run `falconer impute` first.
* Memory grows with the number of traits (statistics of the SNPs in genes, one chromosome
  at a time) and with the density of the panel within 5 Mb.

## Tests and benchmarks

```bash
python3 magma/tests/selfcheck.py     # synthetic panel: kernel, annotation, re-computation, many traits, calibration, gene sets
```

Against MAGMA v1.10 on real and simulated data: `eval/tasks/14_magma` (task description,
scripts for both programs, scoring); the recorded numbers are in `magma/bench/RESULTS.md`
(`magma/bench/summarize.py` prints its tables from the recorded scores).  In short, on a
1000 Genomes panel of 489 Europeans:

| | MAGMA v1.10 | falconer, 1 thread | 8 threads |
|---|---|---|---|
| 2 GWAS, 18,127 genes, HapMap3 SNPs, 1,921 gene sets | 561 s, 174 MB | 83 s, 618 MB | 37 s |
| 4 GWAS, 1,184 genes, all common SNPs of 3 chromosomes | 214 s, 224 MB | 32 s, 401 MB | 16 s |
| 24 GWAS, 2,555 genes, HapMap3 SNPs | 753 s, 130 MB | 48 s, 259 MB | 19 s |

Same `NSNPS`, `NPARAM`, `N` for every gene; gene-gene correlations within 1e-5; gene p-values
within 0.1% for all but 34 of the 101,868 gene p-values of 1e-8 or more (in the cases checked, MAGMA's
quadrature is the one that is off); gene-set results identical from the same gene results.
More memory than MAGMA.  One more GWAS reporting the same SNPs costs about 0.4 s where a
separate run costs 9.6 s; GWAS that each report their own SNP subset share less (4.9x for a
mix of 18 + 6 such traits against 10.9x for the 18 alone).
