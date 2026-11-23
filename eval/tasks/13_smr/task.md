# Task 13: SMR and HEIDI

## Goal (plain language)

Many genetic variants that are associated with a disease lie outside genes, and it is not
obvious which gene they act through.  Some variants are known to change how much of a gene's
product is made (expression quantitative trait loci, eQTLs).  If a variant that changes the
expression of a gene is also associated with the disease, the gene may mediate the effect:
the ratio of the two associations estimates the effect of expression on the disease.  The
alternative explanation is linkage: two different variants that happen to be inherited
together, one changing expression and one changing disease risk.  The task: given eQTL
summary statistics of many genes, GWAS summary statistics of one or many traits and a
reference panel of genotypes, compute for every gene with a strong eQTL (1) the test of
association between expression and trait through the top eQTL variant (SMR) and (2) the
test of whether the pattern of associations across neighbouring variants is compatible with
one shared causal variant (HEIDI).

## Published method

SMR (Zhu et al. 2016, Nat Genet 48:481), program `smr --smr`, version 1.3.1 (static Linux
binary and source: `env/smr.sh`).  For the top cis-eQTL of a probe, `b_SMR = b_GWAS / b_eQTL`
with a delta-method standard error; `T_SMR = z_GWAS² z_eQTL² / (z_GWAS² + z_eQTL²)`.  HEIDI
compares `b_SMR` at up to 20 other cis-SNPs with the top SNP's, with LD from the reference
panel; its statistic is a weighted sum of chi-squares.  Defaults: `--peqtl-smr 5e-8`,
`--peqtl-heidi 1.5654e-3`, `--cis-wind 2000`, `--ld-upper-limit 0.9`, `--ld-lower-limit 0.05`,
`--heidi-min-m 3`, `--heidi-max-m 20`, `--diff-freq 0.2`, `--diff-freq-prop 0.05`.  What the
program does where its documentation is silent (tie rules, pruning order, the approximation of
the tail probability) is listed in `smr/README.md` of the repository.

SMR 1.4.3, the release on the program's site when the task was built, is run next to 1.3.1
for information (`expected/<set>/reference/v143`, `perf_v143.tsv`, `notes` of the reference's
`score.json`): it is faster (39 s / 63 s / 103 s against 71 s / 112 s / 180 s on dev / test /
multi) and differs from 1.3.1 in some HEIDI p-values only: 6 of 4,382 on dev, 1,105 of 9,724
on test (median difference 0.3%), 13 of 9,170 on multi, none on the real data.  The likely
cause is the choice among SNPs with exactly equal eQTL z-scores (identical genotypes in the
simulated-from sample), which matters most on `test`, where the reference panel is another
sample.

## Inputs

Per set, `data/smr/<set>/analyses.tsv` lists the analyses: name, eQTL data (BESD prefix and
native `.npz`), reference panel (PLINK prefix), directory of the GWAS files, traits.

| set | analysis | eQTL data | panel | GWAS |
|---|---|---|---|---|
| `dev` | `sim` | simulated, chromosomes 22 + 21: 691 probes, 279,835 SNPs, 5.2 M entries (sparse BESD) | the 489 simulated-from individuals | 6 simulated traits |
| | `real` | Westra et al. 2013 blood eQTLs: 5,966 probes, 506,049 SNPs (sparse BESD, no allele frequencies) | 1000 Genomes Europeans, HapMap3 SNPs, chromosomes 16-22 | prostate cancer (PRAD, N = 140,254) |
| `test` | `sim` | simulated, chromosomes 20 + 19: 2,028 probes, 452,096 SNPs, 15.9 M entries | the half of the 489 individuals that was *not* used to simulate (244) | 6 simulated traits |
| | `real` | Westra | HapMap3 SNPs, chromosomes 9-15 | PRAD |
| | `dense` | 40 probes of the test simulation as a dense BESD (8,355 SNPs) | as `sim` | trait `sim1` |
| `multi` | `sim` | simulated, chromosome 22: 450 probes, 141,123 SNPs, 3.3 M entries | the 489 individuals | 30 simulated traits: 20 report every SNP, 10 a common 90% |

GWAS files are in SMR's `.ma` format (`SNP A1 A2 freq b se p n`).  The public data: Westra
eQTL summary data from the SMR site; the PRAD summary statistics (Schumacher et al. 2018) as
staged for task 02, converted with `make_ma.py` (per-allele effects from Z, N and the
panel's allele frequency); 1000 Genomes Phase 3 Europeans (489 individuals).  Provenance and
URLs: `setup/stage_smr.sh`.

### How the simulated data are made (`simulate_smr.py`)

* Genotypes: 1000 Genomes Europeans, all SNPs of the task-01 panel on the set's chromosomes
  (4 per kb).  `X` = standardised genotypes of the *study sample*: all 489 individuals
  (`dev`, `multi`) or a random half of them (`test`; the other half is the reference panel the
  tools get, so that the LD of the statistics and of the reference differ as two samples of
  about 245 people do, which is more than in practice).
* Summary statistics are drawn with the LD of the study sample:
  `z = sqrt(N) R_local b + X'e / sqrt(n)`, `e ~ N(0, I)`.  The noise has the sample's full LD;
  the signal of a causal variant is spread only to SNPs within 500 kb of it.  (Otherwise the
  chance long-range correlations of a few hundred people carry trait signal across the
  chromosome and no gene is null.)  Per-allele effects and standard errors follow from z, N
  and the study-sample allele frequency; BESD values are single precision.
* Probes: the protein-coding genes of GENCODE v19 on the chromosomes, at their TSS; cis
  SNPs within 1 Mb.  70% of the genes have a cis-eQTL: one causal variant (70%) or two (30%,
  variance split 0.7 / 0.3) among the SNPs with MAF >= 5%, cis-heritability uniform in
  0.03-0.25; eQTL sample size 1,000.  The other genes are noise.
* Traits (GWAS N log-uniform in 50,000-300,000): for each trait, genes with an eQTL are
  visited in random order and made active when their causal variant is at least 3 Mb from
  every causal variant already placed; active genes alternate between
  **causal** (every eQTL variant of the gene affects the trait in proportion to its effect on
  expression; variance explained q² uniform in 1e-4 to 6e-4) and
  **linkage** (one other variant with r² between 0.3 and 0.9 with the gene's main eQTL
  variant, not an eQTL of the gene, affects the trait with variance q²).
  Every other gene with an eQTL is **null** for that trait when all its eQTL variants are more
  than 1 Mb from every causal variant of the trait (its statistics then carry no trait signal),
  and **near** otherwise (not in the headline numbers).  There is no polygenic background.
* File realism: the eQTL effect allele is the panel's second allele for 30% of the SNPs and
  each GWAS reports the other allele for 30%.

Pairs per set (truth/<set>/pairs.tsv): dev 58 causal, 46 linkage, 1,084 null; test 93, 85,
3,244; multi 148, 131, 3,511.

## Data formats

The published program reads BESD.  The suite's layout of the same data
(`data/smr/native/*.npz`, written by `falconer smr prep`: SNP and probe tables as arrays, cis
entries only, effects next to standard errors) is what `ours.sh` reads; the conversion is
timed in `data/smr/native/prep.tsv`:

| eQTL data | BESD (.besd + .esi) | native .npz | conversion |
|---|---|---|---|
| `dev` simulation | 83.7 + 10.7 MB | 83.0 MB | 2.8 s |
| `test` simulation | 253.8 + 17.1 MB | 223.2 MB | 6.9 s |
| `multi` simulation | 53.2 + 5.4 MB | 50.2 MB | 2.6 s |
| `test` dense subset | 2.7 + 0.3 MB | 3.5 MB | 0.9 s |
| Westra | 12.2 + 14.1 MB | 46.3 MB (SNP names stored as fixed-width text) | 3.3 s |

For sparse BESD the layout matters little: on the `multi` set `ours.sh` also runs the same
call on the BESD files (`perf_besd.tsv`: 12.2 s against 13.0 s on the native file).

## Required outputs

`OUTDIR/<analysis>.<trait>.smr` for every trait of every analysis, tab-separated, the
columns of the published program:

`probeID ProbeChr Gene Probe_bp topSNP topSNP_chr topSNP_bp A1 A2 Freq b_GWAS se_GWAS p_GWAS
b_eQTL se_eQTL p_eQTL b_SMR se_SMR p_SMR p_HEIDI nsnp_HEIDI`

one row per probe with a cis-eQTL at p < 5e-8 among the SNPs shared by the three data sets;
`NA` in the last two columns when no HEIDI test is possible.

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` (see `ours.sh`); timed commands wrapped as
`$TI <label> OUTDIR/perf.tsv -- <command>`.

## Scoring (`score.py`)

* **Track A** (tolerances fixed before any comparison was run, from what the program
  prints): the same probes in every table; text columns (`topSNP`, alleles, ...) and
  `nsnp_HEIDI` identical; numeric columns within a relative 1e-5 (the program prints six
  significant digits for effects and seven for p-values); `p_HEIDI` within a relative 1e-4
  (the program's root search stops at 1e-8 and its result is single precision).  No rule was
  loosened afterwards.
* **Track B** (analysis `sim`, per trait and probe with a simulated eQTL, classes from the
  truth): `power_causal` = fraction of causal pairs with `p_SMR < 0.05 / (probes in the
  trait's table)`; `heidi_reject_causal` and `heidi_reject_linkage` = fraction with
  `p_HEIDI < 0.01` among pairs with a HEIDI test; `smr_fpr_null_at_0_05` = fraction of null
  pairs with `p_SMR < 0.05` (5% when calibrated); `called_*` = SMR significant and not
  rejected by HEIDI.  `accuracy.classes` has the counts and the same rates for `near` pairs.
  HEIDI's power against linkage depends on how different the two variants look in the data
  (r², effect sizes), so `heidi_reject_linkage` is a property of this simulation, to be read
  next to the published program's number, which is in `expected/<set>/reference/score.json`.
* **Performance**: as on every task.  On `multi`, `ours.sh` with one thread also runs the 30
  traits one call each (`perf_single.tsv`, not in the totals): 73.6 s against 13.0 s for the
  one call.

Recorded: Track A passes on the three sets for one and eight threads (23,408 rows; largest
relative difference 6e-7, HEIDI p-values within 4e-6).  Track B is the same for the published
program and ours (identical tables): power for causal pairs 0.60 / 0.77 / 0.76 on dev / test /
multi; HEIDI rejects 1.8% / 5.6% / 2.7% of causal and 31% / 34% / 34% of linkage pairs at
p < 0.01; 5.6% / 4.2% / 4.1% of null pairs have p_SMR < 0.05.

`edge_cases.sh` (not timed, not part of the score) runs the published program and
`falconer smr` on 18 further cases: GWAS files with wrong or missing frequencies, unknown
alleles, lower case, missing standard errors, duplicated and unknown SNPs; a panel with 1%
missing genotype calls; non-default values of every option above.  Recorded in
`expected/edge/edge.tsv`.

## Many traits (set `multi`)

Which SNPs are shared, each probe's top eQTL, the SNPs of its HEIDI test and their LD do not
depend on the GWAS values.  Traits that report the same SNPs (after the allele and frequency
checks) can share all of it; per trait there remain the reading of its file and, per probe,
an eigenvalue problem of size at most 19.

## Prior art the evaluator should know about

SMR's own `--thread-num` parallelises parts of one run; the `--smr-multi`,
`--trans` and `.bld` modes of the program are outside this task.  Colocalisation (coloc,
task 10) and TWAS (FUSION, task 06) address the same question with other models; GSMR and
multi-SNP SMR use several instruments per gene.
