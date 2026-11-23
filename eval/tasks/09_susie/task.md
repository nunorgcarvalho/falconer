# Task 09: statistical fine-mapping with SuSiE

## Goal (plain language)

A genome-wide association study (GWAS) reports, for every genetic variant, a z-score for
its association with a trait.  At an associated locus hundreds of neighbouring variants are
significant, because they are correlated with each other (linkage disequilibrium, LD), but
only one or a few are causal.  *Fine-mapping* asks which.  SuSiE ("sum of single effects")
models the association signal of a locus as a sum of up to `L` single causal effects and
returns, for each variant, a posterior inclusion probability (PIP: the probability that it
is one of the causal variants) and, for each detected effect, a *credible set*: a small set
of variants that contains the causal one with 95% probability.  The inputs are the z-scores
of the locus, the GWAS sample size, and the correlations between the variants, estimated
from a panel of genotyped individuals.

## Published method

`susieR` 2.0.0 (Wang et al. 2020, JRSS-B; Zou et al. 2022, PLoS Genet; McCreight et al.
2025; https://github.com/stephenslab/susieR, commit `4134b03`), one call per trait:

```r
R   <- cor(X)                                  # X: genotypes of the LD panel (n x p)
fit <- susie_rss(z, R, n = N, L = 10)          # every other argument at its default
fit$pip; fit$sets$cs; fit$sets$coverage; fit$sets$purity
```

The defaults that define the output: at most `L = 10` effects, residual variance fixed at
1, the prior variance of each effect estimated (`optim`), convergence when the ELBO
increases by less than 1e-4, credible sets at 95% coverage, kept when the smallest
absolute correlation between their variants is at least 0.5.  The exact script is
`ref_susie.R`; `ref_ld.R` builds `R`.

## Inputs (`data/finemap/<set>/`)

| file | content |
|---|---|
| `loci.tsv` | one row per locus: `locus`, `group`, `chr`, `bp_from`, `bp_to`, `n_variants`, `n_panel`, `n_traits` |
| `<locus>/geno.{bed,bim,fam}` | PLINK genotypes of the LD panel for the variants of the locus, in order (no missing calls) |
| `<locus>/zscores.tsv.gz` | `SNP`, then one column of z-scores per trait (`trait1` .. `trait8`); rows in `.bim` order |
| `<locus>/traits.tsv` | `trait`, `N` (GWAS sample size) |

Every locus is a window of 1,000, 2,000 or 5,000 consecutive common variants of the 1000
Genomes European panel with 8 simulated traits (0-5 causal variants each).  The LD matrix
is **not** given: it is defined as the Pearson correlation of the genotype columns of the
panel, and computing (or avoiding) it is part of the task.

| set | group | loci | LD panel |
|---|---|---|---|
| dev | `insample` | 12 (`chr6_001`-`006`, `chr11_001`-`006`; 4 each of 1,000 / 2,000 / 5,000 variants): 96 fits | the 489 individuals whose LD generated the z-scores |
| test | `insample` | 6 (`chr16_001`-`006`) | as dev |
| test | `refpanel` | 6 (`ref_chr3_001`-`006`) | a random half (244) of those individuals: LD from a reference panel, mismatched with the z-scores |
| test | `n3000` | 4 (`n3000_chr6_*`, `n3000_chr16_*`; 2,000 and 5,000 variants) | 3,000 individuals (more samples than variants in two loci) |

The test set has 16 loci, 128 fits.  `setup/stage_finemap.sh` documents the simulation.

## Many traits (set `multi`)

How the cost grows with the number of traits analysed against the same LD (molecular QTLs,
many GWAS, the inputs of an all-pairs colocalisation).  Same files and outputs as the other
sets; the genotypes are the 489 individuals whose LD generated the z-scores.

| group | locus | variants | traits |
|---|---|---|---|
| `t100` | `many_chr21_001` | 2,000 | 100 |
| `t100` | `many_chr21_002` | 5,000 | 100 |
| `t400` | `many_chr20_001` | 2,000 | 400 |

600 fits in 3 loci.  (The two chromosome 21 loci were simulated with 200 traits; the first
100 are used so that the published tool finishes in the 30-minute job limit.)  The published
tool fits one trait per `susie_rss` call, so its cost is proportional to the number of
traits.  fastStatGen fits all traits of a locus in one call: the genotypes are read and
standardised once, the traits advance in lock-step so that one pass over the genotype
factor serves every trait whose effect changed, and the per-trait single-effect regressions
run in parallel threads.  Track A, Track B and performance are scored as on the other sets
(`expected/multi/`).

## Data formats

The same LD information exists in two forms; only the first is stored.

| form | size per locus (p = 1,000 / 2,000 / 5,000 variants) | read by |
|---|---|---|
| panel genotypes, PLINK `.bed` (2 bits per genotype, `p * ceil(n / 4)` bytes) | n = 489: 0.12 / 0.25 / 0.62 MB; n = 244: 0.06 / 0.12 / 0.31 MB; n = 3,000: - / 1.5 / 3.8 MB | fastStatGen (`falconer.susie.susie_rss(z, X = genotypes)`: used as a factor of the LD matrix, which is never formed when n < p) |
| dense LD matrix, `p x p` doubles (`8 p^2` bytes) | 8 / 32 / 200 MB | susieR's `susie_rss(z, R, n)` |

All genotypes of both sets take 24 MB; the dense matrices would take 0.96 GB (dev) +
1.4 GB (test).  The published call needs the dense matrix, so `reference.sh` builds it from
the genotypes in a separate timed step (`ld.<group>`: read `.bed`, one BLAS cross-product,
write `p x p` doubles to scratch) and fits in a second one (`susie.<group>`: read the
matrix, 8 fits per locus).  `ours.sh` has the single step `susie.<group>`, which starts
from the `.bed`.  `score.json` reports the total and the two steps separately:
`performance.speedup_vs_reference` compares totals (both tools start from the genotypes);
`performance.steps.susie.speedup_vs_reference` leaves the published tool's LD step out,
i.e. it is the comparison in which the dense matrix is handed to susieR for free.

## Required outputs

For every locus, in the output directory:

* `<locus>.pip.tsv.gz`: tab-separated, `SNP` and one column per trait: the PIP of every
  variant (all variants, input order).
* `<locus>.cs.tsv`: one row per credible set: `locus`, `trait`, `cs` (a label, e.g. `L3` =
  third single effect; not compared), `size`, `coverage` (the posterior mass of the set),
  `min_abs_corr`, `mean_abs_corr`, `median_abs_corr` (purity), `variants` (comma-separated
  `SNP` identifiers).  Header only when a locus has no credible set.

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` that writes the files above into `OUTDIR` and
wraps every timed command as `$TI <label> OUTDIR/perf.tsv -- <command>`, with labels
`susie.<anything>` (and `ld.<anything>` for a separate LD step, if there is one); see
`ours.sh`.

## Scoring (`score.py`)

* **Track A (same output).**  (i) Every PIP within **1e-5** (absolute) of susieR's.
  (ii) For every fit the same number of credible sets, each one *identical* to one of
  susieR's or *equivalent* to it: the same variants after replacing each variant by its
  group of variants with identical genotypes in the LD panel (up to swapping the alleles).
  (iii) `coverage` and the three purity values of matched sets within 1e-5.
  Why these tolerances: susieR's prior-variance estimate comes from a one-dimensional
  optimiser with tolerance 1.5e-8 on a flat objective, so its own PIPs move by about 1e-7
  when the LD matrix changes in the 16th digit (another BLAS, another summation order);
  fastStatGen, which shares no code with susieR, differs from it by at most 1.4e-8 over the
  224 fits of both sets.  1e-5 leaves two orders of magnitude above that reproducibility for
  an independent implementation and is far below any difference that matters.  Why "equivalent": variants with identical
  genotypes have identical rows in the LD matrix and, mathematically, identical posterior
  weights; when the 95% boundary of a set falls inside such a group, rounding noise decides
  which members are listed (in susieR it depends on the BLAS).  The scorer reports the
  counts of identical / equivalent / different fits; only "different" fails.
* **Track B (same goal).**  Against the simulated causal variants (`truth/<set>/causal.tsv`),
  over all loci and traits of the set (`accuracy.all`, and per group in
  `accuracy.by_group`); the `headline`:
  * `cs_coverage`: fraction of reported credible sets that contain a causal variant
    (nominal: 0.95);
  * `cs_power`: fraction of causal variants that are in a credible set;
  * `pip50_power`: fraction of causal variants with PIP > 0.5;
  * `cs_mean_size`: mean number of variants per credible set (smaller is better at equal
    coverage);
  * `pip_calibration_error`: PIPs are binned at 0.01, 0.1, 0.5, 0.9; per bin the mean PIP
    is compared with the fraction of causal variants (`pip_bins`); the error is the
    variant-weighted mean absolute difference over the three bins with PIP >= 0.1;
  * `pip90_false_discoveries`: fraction of variants with PIP >= 0.9 that are not causal.

  A causal variant counts only as itself (not its perfect proxies).  The same numbers for
  susieR are in `expected/<set>/reference/score.json`.
* **Performance.**  Wall time, CPU time and peak memory against susieR in the same job
  (totals and the `ld` / `susie` steps, see "Data formats").

## Prior art the evaluator should know about

* susieR 2.0.0 is itself partly compiled and claims up to 5x over the CRAN releases
  (0.14.x), which have different defaults (iteration limit, tolerance, purity sampling):
  this task follows 2.0.0.  It also accepts the panel genotypes instead of `R`
  (`susie_rss(z, X = X, n = N)`); the reference here uses the standard `R` call.
* `pysusie` (omicverse/py-susie) is a NumPy port of susieR 0.14.2 (no speed claim).
* Other fine-mapping models, legitimate for Track B but not output-equivalent: FINEMAP,
  DAP-G, CARMA, SuSiE-inf / FINEMAP-inf (infinitesimal background), SparsePro / RSparsePro
  (variational, different hyper-parameter estimation), SuSiEx / SuShiE / mvSuSiE (multiple
  ancestries or traits; the 8 traits of a locus here share causal variants by design, so
  joint models can gain power).
* With LD from a mismatched panel (test group `refpanel`) SuSiE is known to report
  spurious, diffuse effects (Zou et al. 2022); susieR's own diagnostics for this
  (`R_mismatch`, `estimate_residual_variance`) are off by default.
