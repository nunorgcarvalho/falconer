# Task 10: colocalisation of two traits at a locus

## Goal (plain language)

Two traits (say a disease and the expression level of a gene) are both associated with
variants in the same region of the genome.  Is one causal variant behind both
associations, or do two different variants, correlated with each other through linkage
disequilibrium (LD), happen to lie close together?  *Colocalisation* answers with posterior
probabilities of five hypotheses: H0 no association; H1 / H2 only the first / second trait
has a causal variant; H3 both have one, but different; H4 both share one.  The classical
method assumes at most one causal variant per trait and needs only the z-scores.  With
several causal variants it is wrong in either direction, so the current method first
fine-maps each trait with SuSiE (task 09) and then tests every pair of credible sets, one
from each trait.

## Published method

`coloc` 6.0.3 (Giambartolomei et al. 2014, PLoS Genet; Wallace 2021, PLoS Genet;
https://github.com/chr1swallace/coloc, commit `27776b1`) with `susieR` 2.0.0.  For every
pair of traits (i, j) of a locus:

```r
D[[t]] <- list(beta = z / sqrt(N), varbeta = rep(1 / N, p), N = N, sdY = 1, type = "quant", snp = snp)
coloc.abf(D[[i]], D[[j]])                    # p1 = p2 = 1e-4, p12 = 1e-5
S[[t]] <- runsusie(c(D[[t]], list(LD = R)))  # = susie_rss(z, R, n = N, max_iter = 100), repeated with 100x the iterations until converged
coloc.susie(S[[i]], S[[j]])                  # p1 = p2 = 1e-4, p12 = 5e-6
```

`R = cor(X)` of the LD-panel genotypes; `runsusie` runs once per trait.  The exact script
is `ref_coloc.R`; `ref_ld.R` builds `R`.

## Inputs (`data/finemap/<set>/`)

The loci of task 09 (same files):

| file | content |
|---|---|
| `loci.tsv` | one row per locus: `locus`, `group`, `chr`, `bp_from`, `bp_to`, `n_variants`, `n_panel`, `n_traits` |
| `<locus>/geno.{bed,bim,fam}` | PLINK genotypes of the LD panel for the variants of the locus, in order (no missing calls) |
| `<locus>/zscores.tsv.gz` | `SNP`, then one column of z-scores per trait (`trait1` .. `trait8`) |
| `<locus>/traits.tsv` | `trait`, `N` (GWAS sample size) |

8 traits per locus, hence 28 trait pairs.  The traits of a locus draw their 0-5 causal
variants partly from a common pool, so some pairs share a causal variant, some have
different ones, and many have both shared and distinct ones.

| set | group | loci | trait pairs | LD panel |
|---|---|---|---|---|
| dev | `insample` | 12 (`chr6_*`, `chr11_*`; 1,000 / 2,000 / 5,000 variants) | 336 | the 489 individuals whose LD generated the z-scores |
| test | `insample` | 6 (`chr16_*`) | 168 | as dev |
| test | `refpanel` | 6 (`ref_chr3_*`) | 168 | a random half (244) of them: mismatched LD (matters for `coloc.susie` only) |
| test | `n3000` | 4 (`n3000_*`) | 112 | 3,000 individuals |

## Many traits (set `multi`)

All pairs of T = 100 traits at a locus: 4,950 trait pairs per locus, each with
`coloc.abf` and `coloc.susie`.

| group | locus | variants | traits | trait pairs |
|---|---|---|---|---|
| `t100` | `many_chr21_001` | 2,000 | 100 | 4,950 |
| `t100` | `many_chr21_002` | 5,000 | 100 | 4,950 |

(`data/finemap/multi` also holds the 400-trait locus of task 09; it is not part of this
task: 79,800 pairs would take the published tool hours.)  The published tool runs
`runsusie` once per trait (linear in T) and `coloc.abf` / `coloc.susie` once per pair
(quadratic in T); in the recorded run its 943 s split into 604 s
of `runsusie` (64%), 180 s of `coloc.abf` (19%) and 154 s of `coloc.susie` (16%).  fastStatGen fits the 100 traits in one call against the
genotype factor (as in task 09) and evaluates every credible-set pair of every trait pair
as one matrix product of the stacked per-effect Bayes factors.  Track A, Track B and
performance are scored as on the other sets (`expected/multi/`).

## Data formats

As in task 09: the LD information is stored once, as PLINK genotypes of the panel
(0.06-3.8 MB per locus), not as the dense `p x p` matrix (8 / 32 / 200 MB per locus for
1,000 / 2,000 / 5,000 variants) that `runsusie` takes.  fastStatGen reads the `.bed`
directly (`susie_rss(z, X = genotypes)`: no `p x p` matrix when n < p).  `reference.sh`
builds the dense matrix in a separate timed step `ld.<group>` and does everything else in
`coloc.<group>` (which reads the matrix from scratch space); `ours.sh` has the single step
`coloc.<group>` starting from the `.bed`.  `score.json` gives the totals
(`performance.speedup_vs_reference`: both tools start from the genotypes) and the steps
(`performance.steps.coloc.speedup_vs_reference`: the published tool is handed the dense
matrix for free).

## Required outputs

For every locus, in the output directory:

* `<locus>.coloc_abf.tsv`: one row per trait pair (28): `locus`, `trait1`, `trait2`
  (`trait1` before `trait2` in input order), `nsnps`, `PP.H0` .. `PP.H4`.
* `<locus>.coloc_susie.tsv`: one row per pair of credible sets of every trait pair in which
  both traits have at least one credible set: `locus`, `trait1`, `trait2`, `idx1`, `idx2`
  (the single-effect index of each set in its SuSiE fit, 1-based, as `sets$cs_index`),
  `hit1`, `hit2` (the variant with the largest Bayes factor of each effect), `nsnps`,
  `PP.H0` .. `PP.H4`.  Header only when there is no such pair.

## Interface of a submission

A directory with `run.sh SET OUTDIR THREADS` that writes the files above into `OUTDIR` and
wraps every timed command as `$TI <label> OUTDIR/perf.tsv -- <command>`, with labels
`coloc.<anything>` (and `ld.<anything>` for a separate LD step); see `ours.sh`.

## Scoring (`score.py`)

* **Track A (same output).**  `coloc_abf`: the same 28 rows per locus, `nsnps` equal and
  `PP.H0`-`PP.H4` within **1e-6** (absolute; the statistic is a closed-form function of the
  z-scores).  `coloc_susie`: the same rows (keyed by `trait1, trait2, idx1, idx2`), `nsnps`
  equal and `PP.H0`-`PP.H4` within **1e-5** (they inherit the reproducibility of the SuSiE
  fit, about 1e-7, see task 09; fastStatGen differs from coloc by at most 7.4e-9 over both
  sets).  `hit1` / `hit2` must be the same variant or one with
  identical genotypes in the LD panel (exactly tied Bayes factors; reported as identical /
  equivalent / different, only "different" fails).
* **Track B (same goal).**  Truth per trait pair (`truth/<set>/pairs.tsv`): `shared` (at
  least one causal variant in common, or two with identical genotypes), `distinct` (both
  traits have causal variants, none in common), `one`, `none`.  A hypothesis is *called*
  when its posterior probability exceeds 0.8; for `coloc_susie` a trait pair is called H4
  when any of its rows is, and H3 when a row is and none is H4.  For each of the two
  outputs (`abf_`, `susie_`), the `headline`:
  * `shared_called_H4`: fraction of truly shared pairs called H4 (power);
  * `distinct_called_H3`: fraction of truly distinct pairs called H3;
  * `not_shared_called_H4`: fraction of all pairs that are not shared (distinct, one, none)
    called H4 (false colocalisations).

  Per group in `accuracy.by_group`.  A submission with a single method writes the same
  calls into both files.
* **Performance.**  Wall time, CPU time and peak memory against coloc in the same job
  (totals and the `ld` / `coloc` steps, see "Data formats").

## Prior art the evaluator should know about

* Nearly all of the published tool's time is `runsusie` (SuSiE, task 09); `coloc.susie`
  itself loops over credible-set pairs in R.
* `gpu-coloc` (Jesse, Riet, Alasoo 2025) re-implements `coloc.bf_bf` in PyTorch, batched
  over signal pairs (the Bayes-factor stage only, not the fine-mapping).  `pycoloc`
  (omicverse/py-coloc) is a NumPy port of coloc 5.2.3.  Open Targets' gentropy has a
  PySpark coloc over overlapping credible sets with its own overlap filter (not
  output-equivalent).
* Other colocalisation models, legitimate for Track B: HyPrColoc (many traits at once,
  single causal variant), SharePro, moloc, fastENLOC, eCAVIAR, ColocBoost.  The 8 traits of
  a locus are simulated jointly, so multi-trait methods can use more than a pair at a time.
