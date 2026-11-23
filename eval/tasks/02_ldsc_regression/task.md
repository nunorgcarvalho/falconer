# Task 02: LD Score regression (heritability, enrichment, genetic correlation)

## Goal (plain language)

A genome-wide association study (GWAS) reports, for each of about a million genetic
variants, a test statistic for its association with a trait.  Because neighbouring variants
are correlated, a variant's statistic also reflects the effects of its neighbours: variants
with more correlated neighbours (a higher *LD Score*, task 01) have larger statistics on
average.  LD Score regression fits that relationship: the slope gives the *heritability*
(the fraction of trait variation explained by all common variants together), the intercept
absorbs confounding.  With one LD Score per functional annotation the same regression splits
the heritability by annotation (*partitioned heritability*, *enrichment*); with the product
of two traits' statistics it gives their *genetic correlation*.  Standard errors come from a
block jackknife (refit with each of 200 blocks of the genome left out).

The inputs are text tables of a million rows; the work is parsing them, aligning variants
and alleles, and a small weighted regression that is repeated per trait, annotation set
and trait pair.

## Published method

`ldsc.py --h2` and `--rg` (Bulik-Sullivan et al. 2015 *Nat Genet* 47:291 and 47:1236;
Finucane et al. 2015 *Nat Genet* 47:1228), https://github.com/bulik/ldsc version 1.0.1,
Python 2.7 (source in `tools/ldsc`).  Exact commands: `reference.sh`.

## Inputs

Reference files (`data/ldsc/`, all 22 autosomes; public LDSC reference data):

| file | content |
|---|---|
| `eur_w_ld_chr/<chr>.l2.ldscore.gz`, `.l2.M_5_50` | one LD Score per HapMap3 variant (European), number of common variants |
| `baselineLD.<chr>.l2.ldscore.gz`, `.l2.M`, `.l2.M_5_50`, `.annot.gz` | baseline-LD v2.2: 97 annotation LD Scores, variant counts, the annotations themselves |
| `weights.hm3_noMHC.<chr>.l2.ldscore.gz` | regression weights (LD Scores among the regression variants) |
| `1000G.EUR.QC.<chr>.frq` | allele frequencies of the reference panel |

Summary statistics (`data/ldsc/sumstats/<set>/<trait>.sumstats.gz`, columns `SNP A1 A2 N Z`,
as written by `munge_sumstats.py`; some traits have flipped alleles, strand flips, missing
rows and varying `N`).  `sets.sh` lists what is run on them:

| | dev | test |
|---|---|---|
| traits | `sim.1` ... `sim.20` (simulated), `PRAD` (prostate cancer GWAS, Schumacher et al. 2018) | `sim.1` ... `sim.20` (simulated, other seed and architecture) |
| univariate heritability (`h2`) | `sim.1`-`sim.16`, `PRAD` | `sim.1`-`sim.16` |
| partitioned heritability, baseline-LD (`part`) | `sim.1`, `PRAD` | `sim.1`, `sim.2` |
| genetic correlation (`rg`), first trait against 7 others | 3 runs: `sim.1` vs `sim.2-8`; `sim.9` vs `sim.10-16`; `sim.5` vs `sim.9-15` | the same trait numbers |
| simulated architecture | h2 0.05-0.6, N 30,000-500,000, 0.05%-5% of variants causal, effect variance ~ [2p(1-p)]^-0.38, coding x8, conserved x6, enhancer x3, 3 shared genetic factors, sample-overlap correlation 0-0.3 | h2 0.05-0.3, N 50,000-300,000, 0.2%-20% causal, [2p(1-p)]^-0.25, TSS x10, H3K27ac x4, repressed x0.5, 2 factors, overlap 0-0.6 |

The traits are simulated from the 1000 Genomes European panel itself
(`suite/ldsc/sim/simulate_sumstats.py`; commands in `setup/stage_ldsc_family.sh`).

## Many traits (set `multi`)

How the cost grows with the number of traits when the reference LD Scores stay the same:
40 traits of the dev simulation (`data/ldsc/sumstats/multi/sim.1` ... `sim.40`; 1-20 are the
dev files) with univariate heritability for all 40, partitioned heritability (baseline-LD)
for `sim.1`-`sim.3`, and the genetic correlation of all 45 pairs of `sim.1`-`sim.10`.
The published tool is run as it is designed: once per trait for `--h2`, and for the pairs
once per anchor trait (`--rg` of trait i against the traits after it, 9 runs); the mix is
what fits in about 20 minutes of the published tool on the benchmark node (one partitioned
run costs as much as 15 univariate ones).  Outputs and scoring are as on the other sets,
with one addition: the pairs may be written either as `rg.<i>.log` or as one tab-separated
table `rg.rg.tsv` with the columns of the summary table (`p1 p2 rg se z p h2_obs h2_obs_se
h2_int h2_int_se gcov_int gcov_int_se`).  Track B uses the dev truth for these traits
(`truth/multi/`).

What makes fastStatGen's cost per trait fall: `fastldsc --h2 a,b,c,...` and
`--rg ... --rg-all-pairs` parse the reference (here from its binary cache) once per run
instead of once per trait, fit the traits in forked workers that share it, parse each
summary-statistic file once, and reuse the per-trait heritability fits across pairs.

## Data formats

| | original (read by `ldsc.py`) | native (read by `fastldsc --cache-dir`) |
|---|---|---|
| files | gzipped text per chromosome: `.l2.ldscore.gz`, `.annot.gz`, `.frq` | `data/ldsc/native/cache/*.npz`: one binary array file per reference file set (LD Scores; annotation overlap matrix) |
| size | 1.56 GB (LD Scores 303 MB + 151 MB, annotations 488 MB, frequencies 596 MB, weights 18 MB) | 1.3 GB (baseline-LD LD Scores 971 MB as float64, univariate LD Scores 57 MB, weights 62 MB, overlap matrix 76 kB) |
| one-time conversion | n/a | 66 s on one thread: 53 s baseline-LD, 6 s univariate, 7 s for the `--rg` run (`data/ldsc/native/prep.tsv`; each includes one regression) |

The published tool reads only the original format.  The native form is faster to load, not
smaller (uncompressed double precision).  The cache is filled by
`setup/stage_ldsc_family.sh native02`, not inside a timed run; it is keyed by path, size
and modification time of the text files, which therefore have to stay in place.  `ours.sh`
uses it unless `NATIVE=0`.  Summary statistics are read as text by both tools.

## Required outputs

In the output directory, in the formats `ldsc.py` writes:

* `h2.<trait>.log` for every univariate trait: the scorer reads the lines
  `Total Observed scale h2: X (SE)`, `Lambda GC: X`, `Mean Chi^2: X`, `Intercept: X (SE)`,
  `Ratio: X (SE)`.
* `part.<trait>.log` (the same lines) and `part.<trait>.results` (tab-separated, one row per
  annotation: `Category Prop._SNPs Prop._h2 Prop._h2_std_error Enrichment
  Enrichment_std_error Enrichment_p Coefficient Coefficient_std_error Coefficient_z-score`).
* `rg.<i>.log` for run i = 1, 2, 3: the scorer reads the table after the line
  `Summary of Genetic Correlation Results` (columns `p1 p2 rg se z p h2_obs h2_obs_se h2_int
  h2_int_se gcov_int gcov_int_se`, one row per pair, `p1`/`p2` = the summary-statistic file
  names).

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` that writes the files above and wraps every
timed command as `$TI <label> OUTDIR/perf.tsv -- <command>`.  Traits may be processed in
any grouping (`ours.sh` runs all traits of a kind in one process).

## Scoring (`score.py`)

* **Track A (same output).**  Log values and the rg summary tables within 1.5e-4 absolute
  (they are printed with four decimals: one unit of the last digit), rg tables additionally
  2e-4 relative (z and p are printed with four significant digits); every cell of the
  `.results` files within 1e-5 relative + 1e-7 absolute.
* **Track B (accuracy against simulation truth; simulated traits only).**  Truth
  (`make_truth.py`, `truth/<set>/sim.{h2,enrichment,rg}.tsv`): the expected heritability of
  variants with minor-allele frequency > 5% (what LDSC estimates with `.l2.M_5_50`), the
  expected enrichment of each annotation among those variants, and the genetic correlation
  implied by the shared-effect correlation and the overlap of the causal variants.
  Headline: `h2_bias` (mean estimate - truth), `h2_rmse`, `h2_cover95` (fraction of traits
  whose estimate +/- 1.96 SE covers the truth), and `rg_bias`, `rg_rmse`, `rg_cover95` over
  the trait pairs.  Also reported: mean SE against the empirical SD of the error
  (`se_over_sd`), relative bias, mean intercept, bias of the cross-trait intercept, and
  bias / coverage of the enrichment of the three simulated annotations.
  Caveat stated in advance: the statistics are simulated with the in-sample LD of 489
  people, which the reference LD Scores (bias-corrected, 1 cM window) do not describe
  exactly; the published tool's own Track B row is the calibration point.
* **Performance.**  Wall time, CPU time, peak memory against `ldsc.py` in the same job, in
  total and per step (`h2`, `part`, `rg`).

## Prior art the evaluator should know about

* CBIIT/ldsc is a maintained Python 3 port of `ldsc.py` (it crashes on `--h2-cts` and turns
  any per-pair `--rg` error into a crash).
* `ldsc.py` spends most of a baseline-LD run parsing the 22 x (LD Score, annotation,
  frequency) text files through pandas and holds 3-4 copies of the variants x annotations
  matrix (about 6 GB); the regression itself is small.  fastStatGen's `fastldsc` parses
  the reference once for any number of traits, keeps one copy, and optionally caches it in
  binary form (this task's native format): 4.7x faster for one baseline-LD trait, 67x for
  50 traits on one thread in the suite's own benchmark (`suite/ldsc/README.md`).
* Related estimators that are *not* drop-in replacements (different weights, windows or
  likelihoods, hence different numbers): PLINK 2's bundled `ldsc` utility, ldsc-rs,
  GenomicSEM `ldsc()`, bigsnpr `snp_ldsc`, LDAK (SumHer), HDL.  None was benchmarked here.
* `ldsc.py` mirrors: `--rg` uses the two-step estimator (cutoff 30) only for the
  heritability fits with a single LD Score; alleles that do not match between two traits
  raise an error rather than being dropped.  A Track A submission has to reproduce such
  rules, a Track B submission does not.
