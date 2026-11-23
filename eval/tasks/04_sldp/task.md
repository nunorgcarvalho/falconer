# Task 04: signed LD profile regression (SLDP)

## Goal (plain language)

A *signed* functional annotation gives, for each genetic variant, a predicted direction and
size of a molecular effect, for example how much the variant strengthens or weakens the
binding of a transcription factor.  SLDP asks whether, genome-wide, the variants' effects on
a trait go in the same direction as the annotation: a systematic positive (or negative)
correlation means the molecular mechanism raises (lowers) the trait.

GWAS statistics are blurred by LD, so the annotation is blurred the same way: its *signed LD
profile* is `R v`, the LD matrix times the annotation.  The GWAS effects are regressed on
the profile with weights that account for LD and for the trait's heritability; these
weights need, for each of ~1,700 approximately independent LD blocks, a truncated
eigen-decomposition of the block's LD matrix.  Significance comes from an empirical null:
the per-block contributions get random signs, up to a million times.

Four steps: (1) decompose the reference panel's LD blocks, (2) signed LD profiles of the
annotations, (3) weighted GWAS statistics per trait, (4) regression and sign-flip test for
every annotation-trait pair.

## Published method

SLDP, Reshef et al. 2018 *Nat Genet* 50:1483, https://github.com/yakirr/sldp (with `gprim`
and `ypy`).  The upstream code runs under neither Python 2 nor 3 as it is;
`tools/sldp/sldp_py3` is the Python 3 port that was benchmarked and `tools/sldp/sldp_py3.patch`
the patch that produced it (no numerical change).  Programs: `preprocessrefpanel`,
`preprocessannot`, `preprocesspheno`, `sldp`.  Exact commands: `reference.sh`.

## Inputs (`data/sldp/`, paths in `sets.sh`)

| file | content |
|---|---|
| `data/ldsc/1000G.EUR.QC.<chr>.{bed,bim,fam,frq}` | reference panel: 489 Europeans (1000 Genomes Phase 3) |
| `ref/print_snps.txt` | HapMap3 variants: profiles and weights are computed for these |
| `<set>/ldblocks.bed` | approximately independent LD blocks (Berisa & Pickrell) of the set's chromosomes |
| `reg/1000G.EUR.QC.hm3_noMHC.<chr>.bim` | regression variants |
| `data/ldsc/eur_w_ld_chr/` | genome-wide LD Scores, read by `preprocesspheno` for the heritability |
| `<set>/sim.annot.<chr>.sannot.gz` | 20 signed annotations `SNP A1 A2 TF1 ... TF20` (sparse; 30% of the rows are given for the other allele, 10% on the other strand) |
| `<set>/sim.<k>.sumstats.gz`, k = 1..10 | GWAS summary statistics (`SNP A1 A2 N Z`) |
| `<set>/h2g.tsv` | heritability per trait as the published estimator computes it (see below) |

Genome-wide preprocessing takes the published tool about 30 minutes plus 6 per trait, so a
set is three or four chromosomes: **dev** = chromosomes 19-22 (125 LD blocks), **test** = chromosomes
16-18 (149 LD blocks).  Each has 20 annotations and 10 traits simulated on those chromosomes
(`suite/ldsc/sim/simulate_sldp.py`, commands in `setup/stage_ldsc_family.sh`): traits 1-7
have a directional effect of annotation TF1..TF7 respectively (7 true pairs), all other 193
annotation-trait pairs are null.

| | dev | test |
|---|---|---|
| signed correlation r_f of the true pairs | 0.07 | 0.06 |
| heritability on the chromosomes | 0.01-0.03 | 0.02-0.06 |
| GWAS sample size | 100,000-400,000 | 50,000-200,000 |
| causal variants (non-directional part) | 1% | 0.2% |
| annotation density | 0.2%-2% of variants | 0.5%-5% |

Three properties of the published code shape the runs (both `reference.sh` and `ours.sh`):
`preprocesspheno` writes a trait's `info` file only when chromosome 1 is among `--chroms`,
so chromosome 1 is listed (only its `.bim` is read: the LD-block file has no block on it);
`sldp` reads the annotation names from the chromosome-22 file, so the test set carries an
all-zero placeholder annotation for chromosome 22, preprocessed but not analysed; and SLDP
writes its intermediate files next to its inputs, so `sets.sh` links the inputs into
`OUTDIR/work` first.

**Heritability.**  SLDP's regression weights use a heritability
`h2g = max((mean chi2 - 1) / mean(N * L2) * M, 0.03)` (LD Score regression with the intercept
fixed at 1; `M` genome-wide).  `h2g.tsv` holds this value per trait (`make_h2g.py`).  The
published tool computes it itself; a tool whose default differs must be given it
(`fastsldp preprocesspheno --set-h2g`).  With traits simulated on four chromosomes and `M`
counted genome-wide the value is a per-variant scale, not the trait's heritability.

## Many traits (set `multi`)

24 traits against the same 20 signed annotations: chromosomes 19-22, the dev architecture
with a new seed, traits 1-12 with a directional effect of TF1..TF12 (12 true pairs, 468 null
pairs).  The trait-independent preprocessing is given to every tool in this set
(`data/sldp/multi/prep/`: the LD-block decompositions and the signed LD profiles, computed
once by the published tool; cost in `prep/prep.tsv`), so that the timed work is what grows
with the number of traits: `preprocesspheno` per trait and the regression with its sign-flip
test.  The published tool runs both once per trait.  Required output: the same rows as on
the other sets, in any number of `*.gwresults` files (`ours.sh` writes one,
`all.gwresults`).  Track A and Track B as on the other sets.

What makes fastStatGen's cost per trait fall: `fastsldp sldp --pss-chr a/ b/ c/ ...` reads
the signed LD profiles and decompositions once for all traits (the random stream is reset
to `--seed` for each trait, so p-values equal those of single-trait runs).
`preprocesspheno` is still one run per trait, because `--set-h2g` takes one value.

## Data formats

No native format: `fastsldp` reads and writes SLDP's own files (`.sannot.gz`, `<block>.R.npz`,
`.RV.gz`, `.pss.gz`), and the preprocessed reference panel is built inside the timed run by
both tools.

## Required outputs

`sim.<k>.gwresults` for k = 1..10: tab-separated, one row per annotation, columns
`pheno annot z p mu se(mu) h2g rf h2v/h2g h2v supp(v)/M` as written by `sldp --seed 0`
(`annot` = `TF<j>.R`; `p` is the empirical two-sided p-value from up to 1,000,000 sign
flips, `z` the corresponding z-score with the sign of the estimate).

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` writing the files above, every timed command
wrapped as `$TI <label> OUTDIR/perf.tsv -- <command>` (labels `refpanel`, `annot`,
`pheno.<k>`, `sldp.<k>` give the per-step totals).

## Scoring (`score.py`)

* **Track A (same output)**, with the heritability of `h2g.tsv` and `--seed 0`: `z`, `mu`,
  `se(mu)`, `h2g`, `rf`, `h2v/h2g`, `h2v`, `supp(v)/M` within 1e-6 relative; the empirical
  `p` equal (1e-9 relative), which requires the same random sign sequence as NumPy's
  `np.random.seed(0); np.random.binomial(1, 0.5, ...)`.
* **Track B (accuracy).**  Headline: `fpr_0.05` = fraction of the 193 null pairs with
  p < 0.05, `power_0.05` and `power_0.01` = fraction of the 7 true pairs with p below the
  threshold, `null_z_sd` = SD of z over the null pairs (1 when calibrated).  Also: FPR at
  0.01, Bonferroni power, mean z and sign of the true pairs.  The null pairs are not
  independent (20 annotations shared by 10 traits), and 7 true pairs make power coarse
  (steps of 0.14): differences of one pair are not meaningful.
* **Performance.**  Wall time, CPU time, peak memory against SLDP in the same job, in total
  and per step.

## Prior art the evaluator should know about

* No other implementation of SLDP was found.  fastStatGen's `fastsldp` reproduces SLDP's
  files (`suite/ldsc/README.md`, section 6): rank-n decompositions instead of full SVDs of
  each block, one genotype pass for all annotations, and a sign-flip routine that continues
  NumPy's Mersenne-Twister stream so that empirical p-values are identical for a given seed.
  **By default it does not reproduce SLDP**: `preprocesspheno` takes the heritability from
  a free-intercept LD Score regression instead of the estimator above (z-scores then
  correlate >= 0.9996 with SLDP's genome-wide; on this task's sets 0.99995, largest
  difference 0.05, same false-positive rate and power, but 1,399 of 1,600 cells outside the
  Track A tolerance); `ours.sh` passes `--set-h2g` to remove that difference.  `ours.sh` also skips the second decomposition (`--no-R2`), which only
  non-default regression weights read.
* `sldp` crashes with `UnboundLocalError` when no background annotation is given (fixed in
  the port's patch).
* Related methods answer a different question (unsigned enrichment: stratified LD Score
  regression, task 02) or need individual-level data.
