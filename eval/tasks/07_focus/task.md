# Task 07: gene-level fine-mapping of TWAS signals (FOCUS)

## Goal (plain language)

A TWAS (task 06) usually finds several significant genes next to each other, because the
predicted expression of neighbouring genes is correlated (they use correlated or the same
variants).  Fine-mapping asks which of them is likely to be causal.  FOCUS models the
vector of TWAS Z-scores of the genes of a region as z ~ N(R lambda, R), where R is the
correlation matrix of the genes' predicted expression and lambda is non-zero only for the
causal genes; every gene is causal a priori with a small probability.  It enumerates all
sets of up to three causal genes, computes how well each set explains z (a Bayes factor),
and reports for every gene its posterior inclusion probability (PIP: the probability that
the gene is in the causal set) and a 90% credible set of genes per region.  The cost is the
enumeration: with 40 genes in a region, 10,701 sets, each needing a small matrix
decomposition.

## Published method

FOCUS (Mancuso et al. 2019 *Nat Genet*) as implemented in pyfocus 0.803
(https://github.com/mancusolab/ma-focus), Python 3.9, numpy 1.23: `focus finemap GWAS REF DB
--chr C --locations 37:EUR --prior-prob gencode37` (defaults: `--max-genes 3`,
`--p-threshold 5e-8`, 90% credible sets; regions = the approximately independent LD blocks
shipped with FOCUS).  For the gene-level problems the same computation is run from its
inputs z, R and prior by `genelevel_pyfocus.py`, which follows
`pyfocus.finemap.calculate_pips` line by line and calls pyfocus's own `bayes_factor()`.

## Inputs (`data/twas/`)

**Part 1, real data (full pipeline: GWAS -> regions -> TWAS -> PIPs).**

| file | content |
|---|---|
| `gwas_imputed/PRAD.<set>.sumstats.gz` | prostate-cancer GWAS: `CHR SNP BP A1 A2 Z N` (dev: chromosomes 17, 22; test: 19, 20, 21) |
| `focus/CMC.EUR.db` | FOCUS weight database (sqlite) of the CommonMind brain RNA-seq panel: one prediction model per gene (5,419 genes) |
| `LDREF/1000G.EUR.<chr>.{bed,bim,fam}` | LD reference panel |

**Part 2, gene-level problems with known causal genes** (`focus/genelevel.<set>.npz`, numpy):

| array | content |
|---|---|
| `region` | region ids (`r000001`, ...) |
| `n_genes`, `offset` | number of gene models of each region and where its z-scores start in `z` |
| `z` | TWAS z-scores, concatenated over regions |
| `R` | correlation matrices of predicted expression, flattened (n x n per region) and concatenated in the same order |
| `prior_prob` | prior probability that a gene is causal, per region (as stated to the tool) |
| `max_genes` | 3 |

The correlation matrices are real: those of the 99 regions (2-24 gene models, median 7)
that FOCUS fine-maps in the prostate-cancer / CMC analysis of all 22 chromosomes.  For each
region and replicate, causal genes and z-scores were drawn from the FOCUS model
(`make_genelevel.py`).

| set | source regions | simulated regions | gene models | causal | scenarios |
|---|---|---|---|---|---|
| dev | 27 (chromosomes 12-18, 22) | 10,800 | 91,200 | 1,935 | `model`: each gene causal with the stated prior, effects N(0, 30) on the z scale |
| test | 72 (chromosomes 1-11, 19-21) | 14,400 | 107,400 | 5,407 | half `model`; half `dense`: genes causal with 3x the stated prior, effects N(0, 60): more causal genes than the tool is told, sometimes more than `max_genes` |

Scenario labels are in the truth only; regions of both scenarios are interleaved.

The GWAS files under `gwas_imputed/` are those of `gwas/` after summary-statistics imputation to
the variants of the LD reference panel (`falconer impute --min-r2 0 --min-typed 1`,
`setup/stage_twas_imputed.sh`; columns `SNP A1 A2 Z N CHR BP IMPUTED R2 LDSCORE`): every panel
variant that can be imputed has a Z-score, so neither the published tool nor a submission has
missing variants to deal with.  `gwas/` keeps the originals.

## Data formats

| | original (read by pyfocus) | native (read by `fasttwas focus`) |
|---|---|---|
| weights | FOCUS sqlite database `focus/CMC.EUR.db` (42 MB, whole panel; made from the FUSION panel by the rule of `focus import`: per gene the non-top1 model with the best cross-validated R2, zero weights dropped) | the packed FUSION panel `data/twas/native/CMC.<set>.npz` (14.7 MB dev, 17.8 MB test; all models of the genes of the set's chromosomes), the model-selection rule applied on the fly: no `focus import` step |
| one-time conversion | | `fasttwas.py convert` from the `.wgt.RDat` panel: 5.5 s (dev), 6.7 s (test), recorded in `data/twas/native/prep.tsv`, not part of the timed run |
| gene-level problems | `genelevel.<set>.npz` | the same file |

The published tool reads the original format; `ours.sh` the native one.  A submission may
use either (`panels/CMC.<set>.pos` + `.wgt.RDat` files are also available, see task 06).

## Required outputs

* `PRAD.focus.tsv`: FOCUS's output table for all chromosomes of the set (pyfocus's
  per-chromosome tables concatenated), columns `block ens_gene_id ens_tx_id mol_name tissue
  ref_name type chrom tx_start tx_stop block_genes trait inference_pop1 inter_z_pop1
  cv.R2_pop1 cv.R2.pval_pop1 ldregion_pop1 twas_z_pop1 pips_pop1 in_cred_set_pop1`; one row
  per gene model and one `NULL.MODEL` row per region.
* `genelevel.pips.tsv`: `region gene pip in_cred_set`; `gene` = 0-based index within the
  region, and one row with `gene` = -1 for the null model (no causal gene) of each region.
  The credible set is FOCUS's: rows (null model included) sorted by PIP, taken until their
  normalised cumulative sum reaches 0.9.

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` that writes the files above and wraps every
timed command as `$TI <label> OUTDIR/perf.tsv -- <command>`.

## Scoring (`score.py`)

* **Track A (same output).**  `PRAD.focus.tsv`: rows matched by (`block`, `ens_gene_id`,
  `mol_name`); text cells equal, numeric cells within one unit of the last printed digit
  (pyfocus prints TWAS z and PIPs with 3 significant digits); the database labels `tissue`
  and `ref_name` are not compared.  `genelevel.pips.tsv`: every PIP within 1e-6 and the
  same credible-set flags.
* **Track B (gene-level simulation).**  From `genelevel.pips.tsv` and the truth:
  * calibration: per PIP bin (<0.01, 0.01-0.1, 0.1-0.5, 0.5-0.9, >0.9) the fraction of genes
    that are causal against the mean PIP; `calibration_error` = mean over genes of
    |fraction causal - mean PIP| of their bin (0 = calibrated);
  * power: causal genes with PIP > 0.5 and > 0.9; false calls: non-causal genes with
    PIP > 0.5 and > 0.9;
  * also: causal genes inside the credible sets, credible-set size, per scenario.
  Missing gene models count as PIP 0.
* **Performance.**  Wall time, CPU time and peak memory against pyfocus in the same job.

## Many traits (set `multi`)

* **20 simulated GWAS** (`gwas_imputed/sim50.multi.<1-20>.sumstats.gz`, chromosomes 20-22; 17 of
  them have at least one genome-wide significant variant there) fine-mapped against the
  same database (`focus/CMC.EUR.db`; native `native/CMC.multi.npz`, 13.6 MB, converted in
  5.6 s) and LD reference.  Output: one table `sim50.<trait>.focus.tsv` per trait (pyfocus's
  three per-chromosome tables concatenated; empty when the trait has no significant region:
  traits 3, 6, 17).  pyfocus is run once per trait and chromosome (60 processes), `fasttwas
  focus` once per trait (20 processes): **it has no way to share work between traits** (its
  `:`-separated arguments are ancestries of one trait, not traits), so each run loads the
  panel and the LD reference again.
* **A larger gene-level problem set** (`focus/genelevel.multi.npz`): all 99 source regions x
  200 replicates = 19,800 problems, 153,000 gene models, 4,137 causal, scenario `model`,
  another seed.  Truth in `truth/multi/`, so this part has Track B.

Scoring as on the other sets (Track A on the 20 tables and the gene-level PIPs; Track B on
the gene-level problems only).

Recorded (exclusive node, pre-imputed GWAS): pyfocus 753 s, Falconer 83 s (9.1x; 12.6x on `test`,
20x on `dev`).  By part: the 20 traits 446 s vs 60 s (7.4x; the one real trait of `test` 7.9x);
gene-level 307 s vs 23 s (13.5x; 13.5x on `test`).  **The gain does not grow with the
number of traits**: both tools pay their whole per-trait cost again for every trait.  With
3.0 s per trait, most of Falconer's time is start-up and loading, which a multi-trait
mode (load panel and LD once, compute the gene-gene correlation matrix of a region once for
all traits that are significant there) would remove; that mode does not exist.

## Prior art the evaluator should know about

* No re-implementation of FOCUS was found (November 2026).  Different models for the same
  question: cTWAS (Zhao et al. 2024; variants and genes jointly), FOGS, GIFT.
* fastStatGen's `fasttwas focus` (`ours.sh`) is the same enumeration in C (a k x k Cholesky
  factorisation per gene set instead of an SVD) and reproduces pyfocus's table.  It has no
  thread option, so its 1- and 8-thread rows are the same computation.
* `fasttwas focus --finemap susie` (`FOCUS_MODE=susie ours.sh ...`) fits the same model with
  SuSiE over genes: up to 10 causal genes, cost linear in the number of genes.  In a
  simulation like the one here it was conservative (genes with PIP 0.5-0.9 causal 87% of the
  time), with fewer false calls and fewer causal genes above 0.5 than the enumeration
  (`twas/bench/results/focus_susie_vs_enumeration.md`): a Track B candidate, not better on
  these region sizes.
* Known behaviours of pyfocus: a region with a variant that is monomorphic in the reference
  panel aborts the whole chromosome; rows with exactly tied PIPs can come out in either
  order; the prior effect variance is set from the data of the region (z' R^+ z), divided by
  the number of genes in the set.
