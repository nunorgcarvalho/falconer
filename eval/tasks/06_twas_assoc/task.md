# Task 06: TWAS association test and joint / conditional analysis (TWAS steps 2-3)

## Goal (plain language)

A genome-wide association study (GWAS) reports, for a million genetic variants, how
strongly each is associated with a disease (a Z-score per variant).  A transcriptome-wide
association study (TWAS) asks instead, gene by gene: is the *genetically predicted
expression* of this gene associated with the disease?  It needs only the GWAS Z-scores, the
gene's prediction weights (task 05) and the correlations between the variants (from a
reference panel): the gene's statistic is the weighted sum of the Z-scores of its variants,
divided by its standard deviation.  FUSION imputes variants missing from the GWAS from the
gene's other variants; in this task the GWAS files have been imputed beforehand (see Inputs), so
that no variant of the reference panel is missing and the step under test is the
association itself.  Because neighbouring genes share variants, several genes of a region are
usually significant together; the second step ("joint / conditional analysis") finds which
of them carry independent signal and how much of the GWAS signal of the region remains
after accounting for them.

## Published method

`FUSION.assoc_test.R` and `FUSION.post_process.R` (Gusev et al. 2016 *Nat Genet*;
https://github.com/gusevlab/fusion_twas, source in `tools/fusion_twas`), R 4.5.1, one
process per chromosome and trait.  Commands in `reference.sh`: default options;
`post_process` with `--save_loci --locus_win 100000` (no plots).

## Inputs (`data/twas/`)

| file | content |
|---|---|
| `gwas_imputed/PRAD.<set>.sumstats.gz` | prostate-cancer GWAS (real, public): `CHR SNP BP A1 A2 Z N`, chromosomes of the set |
| `panels/CMC.<set>.pos`, `panels/CMC.BRAIN.RNASEQ/*.wgt.RDat` | FUSION weight panel of the CommonMind brain RNA-seq study (real): list of genes + one R file per gene (weights of up to 5 models, cross-validation statistics, heritability) |
| `gwas_imputed/sim.<set>.<1-8>.sumstats.gz` | simulated GWAS of 8 traits |
| `panels/SIM.<set>.pos`, `panels/SIM/*.wgt.RDat` | weight panel computed by FUSION for a simulated eQTL study (400 individuals) |
| `LDREF/1000G.EUR.<chr>.{bed,bim,fam}` | LD reference panel (489 Europeans of 1000 Genomes, HapMap3 variants) |

| set | real data (Track A) | simulation (Track A and B) |
|---|---|---|
| dev | chromosomes 17, 22: 441 genes, 49,639 GWAS variants | chromosomes 16-22: 102 genes x 8 traits; 5 causal genes per trait (40 pairs, 34 with the gene in the panel); GWAS N 20,000-50,000, 0.3-0.6% of trait variance mediated by expression, polygenic background 0.05-0.2% on 0.5% of the variants; seed 61 |
| test | chromosomes 19, 20, 21: 509 genes, 70,649 variants | chromosomes 9-15: 105 genes x 8 traits; 8 causal genes per trait (64 pairs, 51 in the panel); N 20,000-40,000, 0.4-0.8% mediated, background 0.1-0.3% on 2% of the variants; seed 62 |

Simulated GWAS (`twas/sim/simulate_gwas.py`): the trait is the sum of the *true* genetic
component of expression of the causal genes (true eQTL effects of the simulated eQTL study,
not the estimated weights), a polygenic background and noise; Z-scores have exactly the LD
of the reference panel; per trait up to 3% of the variants are missing and in some traits
half of the variants are reported for the other allele.  Causal genes are drawn from all
simulated heritable genes, so some are not in the panel (their expression was not heritable
enough for FUSION to make weights).

Why the effects are this small: the simulator computes the statistics in the 489 panel
individuals and scales them to N, so any signal of total variance h2 also reaches every
unlinked gene through chance correlation among those 489 people (expected chi-square
1 + N h2 / 489).  The traits are simulated at a total non-centrality where this stays
modest: genes far from the causal ones have a mean chi-square of 1.4-1.5 with the published
tool, and the causal genes 20-30.  The false-positive rate is therefore to be read against
the published tool's (0.3-0.4% at the threshold used), not against the nominal level.

The GWAS files under `gwas_imputed/` are those of `gwas/` after summary-statistics imputation to
the variants of the LD reference panel (`falconer impute --min-r2 0 --min-typed 1`,
`setup/stage_twas_imputed.sh`; columns `SNP A1 A2 Z N CHR BP IMPUTED R2 LDSCORE`): every panel
variant that can be imputed has a Z-score, so neither the published tool nor a submission has
missing variants to deal with.  `gwas/` keeps the originals.

## Data formats

| | original (read by FUSION) | native (read by `fasttwas assoc / post`) |
|---|---|---|
| weight panel | `.pos` list + one gzip-compressed R file per gene | one packed `data/twas/native/<PANEL>.<set>.npz` (concatenated weight matrices, integer-coded variant ids and alleles, CV statistics; every number kept as the same float64) |
| CMC dev / test | 441 files, 6.4 MB / 509 files, 7.8 MB | 14.7 MB / 17.8 MB |
| SIM dev / test | 102 files, 1.3 MB / 105 files, 1.3 MB | 4.0 MB / 4.4 MB |
| one-time conversion (`fasttwas.py convert`, 1 thread) | | 5.5 s / 6.7 s (CMC), 2.3 s / 2.7 s (SIM); recorded in `data/twas/native/prep.tsv`, not part of the timed run |

The packed panel is larger on disk (uncompressed) but loads in a fraction of a second and
needs no per-gene decompression.  The published tool reads the original format; `ours.sh`
the native one.  A submission may use either.

## Required outputs

In the output directory:

* `PRAD.<chr>.dat` for every real-data chromosome of the set, and `sim.<trait>.<chr>.dat`
  for every simulated trait (1-8) and chromosome: FUSION's TWAS table, tab-separated, with
  the columns `PANEL FILE ID CHR P0 P1 HSQ BEST.GWAS.ID BEST.GWAS.Z EQTL.ID EQTL.R2 EQTL.Z
  EQTL.GWAS.Z NSNP NWGT MODEL MODELCV.R2 MODELCV.PV TWAS.Z TWAS.P` (one row per gene; the
  model with the best cross-validated R2 is used).
* For every real-data chromosome, FUSION's post-processing files: `PRAD.<chr>.joint_included.dat`,
  `PRAD.<chr>.joint_dropped.dat` and one `PRAD.<chr>.loc_<k>.cond` per locus (conditional
  GWAS statistics of the variants of the locus).

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` that writes the files above and wraps every
timed command as `$TI <label> OUTDIR/perf.tsv -- <command>`.

## Scoring (`score.py`)

* **Track A (same output).**  Every table equal to FUSION's up to print rounding
  (`printed.py`): text cells equal; numeric cells within one unit of the last printed digit
  (FUSION prints rounded numbers; a difference of one in the last digit is a rounding tie).
  `PANEL` and `FILE` (paths) are not compared.  For the post-processing files a relative
  difference of 0.5% is also accepted, because each side runs on its own TWAS table and a
  TWAS Z one printed unit apart moves the conditional statistics of its locus in the third
  digit.  Rows are matched by gene `ID` (by `SNP` in `.cond` files); the set of files must
  be the same.  A different `BEST.GWAS.ID` / `EQTL.ID` is accepted when the Z printed next to
  it is identical on both sides (exactly tied variants; see "Many traits").
* **Track B (simulated traits).**  At the fixed threshold P < 0.05 / (genes in the panel):
  * `power`: significant fraction of the causal gene-trait pairs whose gene is in the panel;
  * `false_positive_rate`: significant fraction of the gene-trait pairs whose gene is not
    causal for the trait and has no causal gene of that trait within 2 Mb (these genes are
    still exposed to the polygenic background, as in real data);
  * also reported: mean chi-square of causal and far genes, and the significant fraction of
    non-causal genes within 2 Mb of a causal gene (tagging through LD and shared eQTLs).
  A table that is missing counts as no discovery.
* **Performance.**  Wall time, CPU time and peak memory against FUSION in the same job
  (FUSION: sum over its per-chromosome processes).

## Many traits (set `multi`)

A weight panel is typically tested against many GWAS.  The third set measures how the cost
grows with the number of traits: **50 simulated GWAS** (`gwas_imputed/sim50.multi.<1-50>.sumstats.gz`:
traits simulated on the 1000 Genomes panel by the TWAS benchmark, chromosomes 20-22, about
64,500 variants each, with different missing variants per trait) against the **real CMC
panel on chromosomes 21 and 22** (`panels/CMC.multi.pos`, 218 genes; native
`native/CMC.multi.npz`, 13.6 MB, converted in 5.6 s): 100 TWAS tables
`sim50.<trait>.<chr>.dat`.  The published tool is run once per trait and chromosome (100 R
processes); `ours.sh` gives all 50 files to one `fasttwas assoc` call.  The number of
traits was chosen so that FUSION finishes within the job limit (recorded: 855 s);
`post_process` is not part of this set (it is run per trait by both tools and shares
nothing between traits).

Scoring: Track A as on the other sets.  No Track B: these traits were not simulated from
the genes of this panel, so there are no known causal genes.  One addition to the Track A
rule, which applies to all sets: `BEST.GWAS.ID` / `EQTL.ID` name the variant with the
largest |Z|; when the Z printed next to it is the same on both sides, a different variant
is accepted (an exact tie between two variants in perfect LD).

Recorded (exclusive node, pre-imputed GWAS): FUSION 513 s; Falconer 9.5 s on one core (54x) and
3.0 s on eight (171x), against 27x / 43x on `test` (8 traits; FUSION 337 s, Falconer 12.6 s /
7.8 s) and 23x / 35x on `dev` (227 s; 9.9 s / 6.4 s).  All tables of all sets agree with
FUSION's to print rounding.  What makes the cost per trait fall:
everything that does not depend on the trait is done once - process start, panel and
LD-reference loading, allele matching, decoding and standardising each gene's genotype
window and the predicted expression of the reference individuals - so a further trait costs
only parsing its file and one dot product per gene.

## Prior art the evaluator should know about

* No output-equivalent fast re-implementation of `FUSION.assoc_test.R` / `post_process.R`
  was found (November 2026).  S-PrediXcan / MetaXcan compute a closely related statistic
  from pre-computed variant covariances (different weights database, no imputation of
  missing variants, different output): not the same numbers.
* Falconer's `falconer twas assoc` / `post` (`ours.sh`) reproduce FUSION's tables to print
  rounding when the GWAS reports every variant of the gene models: the denominator w'(LD)w is
  computed as the variance of the predicted expression (no p x p LD matrix), and GWAS files
  and panel are parsed once for all chromosomes.  It does not impute: summary-statistics
  imputation is a separate pre-processing step of that suite (`falconer impute`, task 12), and
  a gene with missing variants is tested with the variants the GWAS reports (a different
  number from FUSION's for that gene).
  Matching FUSION's digits required reproducing R's `format()` rules and the 80-bit
  accumulation of R's `scale()`.
* FUSION specifics that matter for equality: variants missing from the GWAS are imputed
  (ImpG with a 0.1 ridge) when at most half of the weight is missing (`--max_impute 0.5`,
  `--min_r2pred 0.7`) - not exercised by the files of this task, which are complete; alleles are matched and strand-ambiguous variants dropped; `top1`
  uses only the best variant; a known defect - a weight file without `hsq` inherits the
  heritability of the previous gene.
* Conditional and fine-mapping alternatives with different models: FOCUS (task 07), cTWAS,
  FOGS, GIFT.
