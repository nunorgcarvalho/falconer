# falconer ldsc · falconer mesc · falconer sldp

Fast, low-memory, output-equivalent reimplementations of three summary-statistic
methods that share one computational core (LD between a SNP and its neighbours in a
reference panel, and block-jackknife regressions on the result):

| tool | reimplements | reference implementation compared against |
|---|---|---|
| `falconer ldsc` | LD Score regression: `--l2`, `--h2`, `--h2-cts`, `--rg` | [CBIIT/ldsc](https://github.com/CBIIT/ldsc) `main` @ 1f09cf0 (Python 3 port), and the original [bulik/ldsc](https://github.com/bulik/ldsc) |
| `falconer mesc` | MESC: expression scores from individual-level data or eQTL summary statistics, and `--h2med` | [douglasyao/mesc](https://github.com/douglasyao/mesc) (with its bundled PLINK 1.9 / GCTA calls) |
| `falconer sldp` | SLDP: `preprocessrefpanel`, `preprocessannot`, `preprocesspheno`, `sldp` | [yakirr/sldp](https://github.com/yakirr/sldp) (+ `gprim`, `ypy`), patched to run on Python 3 |

Same command-line flags and file formats.  `falconer ldsc` and `falconer sldp` reproduce the
original programs' numbers; `falconer mesc` reproduces MESC's regressions and summary-statistic
expression scores, and builds individual-level expression scores with the suite's shared
TWAS engine instead of emulating PLINK and GCTA (section 5). Nothing is tuned to a sample
size, SNP count, window, annotation count or heritability: every speed-up is either an
algebraic identity or a different order of doing the same arithmetic, and the test
suite runs the tools on inputs of very different shapes.

Requirements: Python ≥ 3.8, NumPy, pandas, SciPy and a C compiler (the single C file
`fastldsc/_kernel.c` is compiled on first use; without a compiler a pure-NumPy path is
used for LDSC). `falconer mesc` does not call PLINK or GCTA, and `falconer sldp` does not need `pysnptools`.
The tools import the suite's shared core (`../falconer`) and, for MESC's individual-level
expression scores, the TWAS weights engine (`../twas`).

---

## 1. The idea in plain language

**LD Scores.** The LD Score of a SNP is the sum of its squared correlations with all
SNPs within a window (1 cM by default). LDSC computes these correlations the obvious
way: unpack the genotypes of a 50-SNP chunk into floating-point numbers, standardise
them, and multiply by the standardised genotypes of every SNP in the window. With 10
million SNPs and a few thousand neighbours each, that is ~10¹³ floating-point
multiply–adds, plus one more matrix product per annotation column.

A genotype, however, is one of three numbers: 0, 1 or 2. The correlation between two
SNPs is fully determined by *counts* (how many individuals are 1/1, 1/2, 2/2, …), and
counts can be accumulated with small-integer arithmetic that modern CPUs do 32–64
genotypes at a time. `falconer ldsc` keeps genotypes as one byte each, computes the raw dot
product `Σ xᵢyᵢ` exactly in integers, and only converts the final *sum* to a
correlation (one multiply per SNP pair instead of one per individual per SNP pair).
The annotation-weighted sums are then accumulated in a second pass that touches only
non-zero annotation entries. The answer is the same number LDSC prints; the work is
several times smaller, fits in the CPU cache, and splits cleanly over cores.

**Regressions.** LDSC estimates heritability by regressing χ² on LD Scores and gets
standard errors by a block jackknife: drop each of 200 blocks of SNPs in turn and
refit. It already uses the right trick (compute `X'X` and `X'y` per block once, then
every leave-one-out fit is a small solve), but it first builds several full copies of
the SNP × annotation design matrix per trait (weighted, scaled, with an intercept), in
double precision, through pandas. `falconer ldsc` reads the reference files once, keeps one
shared matrix, and forms each block's cross-products directly from it. With many
traits, cell types or trait pairs, the reference panel is parsed once and the per-item
work runs in parallel.

**MESC** is LD Score regression with extra columns ("expression scores" – LD Scores
weighted by squared eQTL effect sizes). Building the expression scores from
individual-level data means, for every gene, a REML heritability estimate and a LASSO
fit of expression on cis-SNPs; MESC does this by writing files and launching PLINK
(three times) and GCTA (once) per gene. Those two per-gene estimates are exactly what a
TWAS weight panel contains, so `falconer mesc` hands the step to the suite's TWAS weights
engine: genotypes are read once per chromosome, REML needs one small eigen-decomposition
per gene, the LASSO is a coordinate descent in C, and the same pass leaves a weight
panel that can be used for TWAS. For gene-set analyses
MESC refits the whole regression per batch of gene sets; `falconer mesc` computes the shared
part of the normal equations once and "borders" it with each gene set's columns.

**SLDP** asks whether a *signed* annotation (e.g. predicted effect of each SNP on TF
binding) is correlated genome-wide with GWAS effect sizes. Its cost is in preprocessing:
an SVD of the LD matrix of each of ~1,700 independent LD blocks, the "signed LD
profile" `R v` of each annotation, and a weighted projection of each trait's summary
statistics. `falconer sldp` uses the fact that an LD matrix estimated from *n* individuals
has rank ≤ *n* (so only an *n × n* problem ever needs decomposing), reads the genotypes
of a chromosome once for all annotations instead of once per annotation file, and
draws the sign-flipping null distribution with a C routine that continues NumPy's own
random stream – so for a given `--seed` the empirical p-values are the same as SLDP's.

---

## 2. Headline results

All timings are wall-clock on one node of an HPC cluster (Intel Xeon, AVX-512; job
scripts in `bench/cluster/`, raw tables in `results/`), 1000 Genomes EUR reference
panel (489 individuals, 9,997,231 SNPs), `t1` = 1 thread, `t8` = 8 threads.

<!-- results:begin -->
**LD Score regression** (reference = CBIIT/ldsc; bulik/ldsc where noted)

| task | reference | fast, 1 thread | fast, 8 threads | speed-up (1t) | speed-up (8t) | peak memory | notes |
|---|---|---|---|---|---|---|---|
| `--l2`, 97 baselineLD annotations, genome | 5908 s | 946 s | 274 s | 6.2× | 22× | 8.1 GB → 3.0 GB | sum over 22 chromosomes |
| `--l2`, no annotation, genome | 3929 s | 555 s | 141 s | 7.1× | 28× | 0.7 GB → 0.5 GB | sum over 22 chromosomes |
| `--l2`, 20 cell-type annotations, chr22 | 834 s | 10.9 s | 6.7 s | 76× | 125× | 0.3 GB → 0.3 GB | reference: 20 runs; fast: one pass |
| `--h2`, baselineLD, 1 trait | 204 s | 43.6 s | n/a | 4.7× |  | 5.9 GB → 1.8 GB | median of 10 traits |
| `--h2`, 1 LD Score, 1 trait | 12.4 s | 5.5 s | n/a | 2.3× |  | 0.6 GB → 0.4 GB | median of 10 traits |
| `--h2`, baselineLD, 50 traits | 10182 s | 151 s | 39.0 s | 67× | 261× | 5.9 GB → 1.6 GB | reference: 50 × single run |
| `--h2`, 1 LD Score, 50 traits | 618 s | 42.6 s | 9.8 s | 15× | 63× | 0.6 GB → 0.4 GB | reference: 50 × single run |
| `--h2-cts`, baselineLD + 20 cell types | 161 s | 85.7 s | 28.5 s | 1.9× | 5.7× | 4.9 GB → 1.4 GB | reference: bulik/ldsc (CBIIT crashes) |
| `--rg`, 1 trait vs 49 | 237 s | 63.3 s | 25.1 s | 3.7× | 9.4× | 0.8 GB → 3.2 GB |  |
| `--rg`, all 1,225 pairs of 50 traits | 5920 s | 235 s | 36.1 s | 25× | 164× | 0.8 GB → 3.2 GB | reference: extrapolated from 49 pairs |

**LD Scores: PLINK 2 `--ld-score`** (b.1.4, AVX2 Intel build; wall time and peak memory)

| task | CBIIT/ldsc | PLINK 2, 1 thread | PLINK 2, 8 threads | falconer ldsc, 1 thread | falconer ldsc, 8 threads |
|---|---|---|---|---|---|
| genome, 97 baselineLD annotations; LDSC default window (falconer ldsc, CBIIT) vs exact window (PLINK 2) | 5908 s (8.1 GB) | 18510 s (1.2 GB) | 3700 s (1.1 GB) | 946 s (3.0 GB) | 274 s (3.2 GB) |
| genome, no annotation; LDSC default window (falconer ldsc, CBIIT) vs exact window (PLINK 2) | 3929 s (0.7 GB) | 2647 s (0.1 GB) | 606 s (0.1 GB) | 555 s (0.5 GB) | 141 s (0.5 GB) |
| chr22, 97 annotations; same output from both (exact window: falconer ldsc `--chunk-size 1`) | n/a | 204 s (0.2 GB) | 49.4 s (0.2 GB) | 95.7 s (0.8 GB) | 20.9 s (1.0 GB) |
| chr22, no annotation; same output from both (exact window: falconer ldsc `--chunk-size 1`) | n/a | 24.7 s (39 MB) | 6.1 s (41 MB) | 29.6 s (0.1 GB) | 5.8 s (0.2 GB) |

**MESC** (reference = douglasyao/mesc with PLINK 1.9 and its GCTA binary)

| task | reference | fast, 1 thread | fast, 8 threads | speed-up (1t) | speed-up (8t) | peak memory | notes |
|---|---|---|---|---|---|---|---|
| expression scores, individual-level, chromosomes 21 + 22 | 2357 s | 98.0 s | 31.6 s | 24× | 75× | 0.2 GB → 1.3 GB |  |
| expression scores, individual-level, all 22 chromosomes | 67265 s | n/a | 456 s (16 threads) | | 148× | 0.4 GB → 1.4 GB | 34,854 genes; fast: 16 threads for chr 1–20, 8 for chr 21–22 |
| expression scores, eQTL summary statistics | 6621 s | 100 s | 91.3 s | 66× | 72× | 0.5 GB → 2.6 GB | 34,854 genes |
| same, with 60 gene sets | 5600 s | 144 s | 96.5 s | 39× | 58× | 0.9 GB → 2.6 GB |  |
| `--h2med`, 5 expression-score bins, 3 traits | 233 s | 58.2 s | 38.8 s | 4.0× | 6.0× | 3.9 GB → 2.1 GB |  |
| `--h2med`, 60 gene sets (185 expression-score columns), 3 traits | 1524 s | 129 s | 79.7 s | 12× | 19× | 11.0 GB → 5.2 GB |  |

**SLDP** (reference = yakirr/sldp, patched for Python 3)

| task | reference | fast, 1 thread | fast, 8 threads | speed-up (1t) | speed-up (8t) | peak memory | notes |
|---|---|---|---|---|---|---|---|
| `preprocessrefpanel`, genome (1,693 LD blocks) | 1297 s | 490 s | 85.8 s | 2.6× | 15× | 1.3 GB → 1.2 GB | reference: sum over 22 chromosomes |
| `preprocessannot`, 20 annotations, genome | 666 s | 232 s | 49.6 s | 2.9× | 13× | 1.7 GB → 1.0 GB | reference: sum over 22 chromosomes |
| `preprocesspheno`, 1 trait | 302 s | 80.2 s | 20.4 s | 3.8× | 15× | 1.8 GB → 0.8 GB | median of 4 traits |
| `sldp`, 1 trait × 20 annotations | 78.6 s | 20.2 s | 11.8 s | 3.9× | 6.7× | 0.7 GB → 0.5 GB | median of 4 traits |
| `sldp`, 4 traits × 20 annotations | 312 s | 47.2 s | 32.6 s | 6.6× | 9.5× | 0.7 GB → 0.5 GB | fast: one run |
<!-- results:end -->

Notes on the tables. "Reference" timings are single-threaded (none of the reference
programs is multi-threaded; NumPy's BLAS was pinned to one thread for them, and to the
stated thread count for the fast tools). Rows marked *extrapolated* or *sum* are built
from the individually timed runs listed in `results/`. Many-trait rows compare one run
of the fast tool with the corresponding number of reference runs. Peak memory is the
largest resident set of any process in the row; in three rows the fast tool uses *more*
memory than the reference (MESC expression scores, many-trait `--rg`), because it keeps
a chromosome's genotypes, or all traits, in memory instead of re-reading files per gene
or per pair. `falconer mesc --compute-expscore-sumstat` is dominated by reading the 0.9 GB
eQTL file and writing the scores, so threads barely help there.

**Are the outputs the same?** Every benchmark above was also an equivalence test
(comparison scripts in `bench/`, logs in `results/`):

| | compared against the reference | result |
|---|---|---|
| LDSC `--l2` | 22 chromosomes × {97 annotations, none} × {1, 8 threads}; 20 cell-type annotations in one pass vs 20 runs | byte-identical `.l2.ldscore.gz`, `.l2.M`, `.l2.M_5_50` |
| LDSC `--h2` | 10 traits × {baselineLD, 1 LD Score} × {single run, 50-trait run with 1 and 8 workers} | log result lines identical; `.results`, `.cov`, `.delete`, `.part_delete` within 2 × 10⁻⁸ (relative) |
| LDSC `--rg` | 49 + 48 pairs, 1 and 8 workers; all 1,225 pairs | log result lines identical; all-pairs table identical for 1 and 8 workers and equal to the reference's printed values |
| LDSC `--h2-cts` | 20 cell types (vs bulik/ldsc), 1 and 8 workers | log result lines identical; `.cell_type_results.txt` within 10⁻¹² (relative) |
| MESC expression scores, summary statistics | 22 chromosomes, with and without 60 gene sets | every `.expscore.gz`, `.gannot.gz`, `.G`, `.ave_h2cis` byte-identical (176 files); `.hsq` identical except 1–2 values per ~8,000 on 4 chromosomes that differ by 1–2 × 10⁻⁵ (rounding of the last printed digit) |
| MESC expression scores, individual-level | chromosomes 1, 21, 22 for the scores; all 22 for the downstream h2med | not a reproduction by design (the suite's shared REML and LASSO replace GCTA and PLINK): h2cis correlates 0.9993–0.9995 and LASSO weights 0.995–0.998 with MESC's, and h2med estimated from the two sets of expression scores differs by ≤ 0.001 (0.1 SE) for three traits (section 5.4). An earlier version that emulated GCTA and PLINK exactly matched MESC's h2cis to 5 decimals for 97% of genes; it was removed in the suite unification |
| MESC `--h2med` | 3 traits × {5 bins; 60 gene sets = 185 columns} × {1, 8 threads}, same expression scores given to both | `.all.h2med`, `.categories.h2med` within 10⁻¹¹ (absolute; 10⁻¹³ without gene sets) |
| SLDP `preprocessrefpanel` | 1,693 LD blocks × (R, R2) | same truncation rank in every block; spectra within 2 × 10⁻¹⁴, reconstructed matrices within 1.5 × 10⁻¹⁴ (relative) |
| SLDP `preprocessannot`, `preprocesspheno` | 22 chromosomes × 20 annotations; 4 traits | `.RV.gz`, `.info` within 2 × 10⁻¹⁴; `.pss.gz`, `info` within 4 × 10⁻¹³ when given SLDP's own heritability (the default now uses an LD Score regression fit, section 6.3) |
| SLDP `sldp` | 4 traits × 20 annotations, and 2 traits × 18 annotations with 2 background annotations; whole pipeline fast vs whole pipeline reference | with SLDP's own heritability: `mu`, `se(mu)`, `rf`, `h2v` within 2 × 10⁻¹⁴, `z` and empirical `p` identical (same `--seed`); with the default LD Score regression heritability: z-scores correlate ≥ 0.9996 with the reference |


---

## 3. Usage

```bash
# LD Scores (same flags as ldsc.py; several annotation files in one pass)
falconer ldsc --bfile 1000G.EUR.QC.22 --l2 --ld-wind-cm 1 \
       --annot baselineLD.22.annot.gz --out baselineLD.22 --n-threads 8
falconer ldsc --bfile 1000G.EUR.QC.22 --l2 --ld-wind-cm 1 --thin-annot \
       --annot ct1.22.annot.gz,ct2.22.annot.gz,ct3.22.annot.gz --out ct1.22,ct2.22,ct3.22

# heritability / partitioned heritability / cell types / genetic correlation
falconer ldsc --h2 trait.sumstats.gz --ref-ld-chr baselineLD. --w-ld-chr weights. \
       --overlap-annot --frqfile-chr 1000G.EUR.QC. --out trait
falconer ldsc --h2 t1.sumstats.gz,t2.sumstats.gz,...   (or  --h2 @list.txt)  --out many
falconer ldsc --rg t1.sumstats.gz,t2.sumstats.gz,... --rg-all-pairs --out pairs

# MESC
falconer mesc --compute-expscore-indiv --expression-matrix expr.txt.gz \
       --exp-bfile panel.22 --geno-bfile 1000G.EUR.QC.22 --chr 22 --covariates covar.txt \
       --mesc-data /path/to/mesc/data --out tissue --seed 1
falconer mesc --compute-expscore-sumstat --eqtl-sumstat eqtl.txt --mesc-data ... --out tissue
falconer mesc --h2med trait.sumstats.gz --exp-chr tissue --mesc-data ... --out trait

# SLDP (config.json as in SLDP)
falconer sldp preprocessrefpanel --config config.json
falconer sldp preprocessannot    --config config.json --sannot-chr tf1. tf2. tf3.
falconer sldp preprocesspheno    --config config.json --sumstats-stem trait
falconer sldp sldp --config config.json --pss-chr trait.KG3.95/ --sannot-chr tf1. tf2. \
       --outfile-stem out --seed 0
```

`python tests/selfcheck.py` builds a small synthetic panel and checks the C paths
against the NumPy paths and against closed-form expectations (no external data needed).

---

## 4. LD Score regression

### 4.1 Where LDSC spends its time

| step | what LDSC does | cost |
|---|---|---|
| genotype decoding | `bitarray` → Python list → float64, per chunk of 50 SNPs | interpreter-bound |
| `r²` | `np.dot(A.T, B) / n` on standardised float64 genotypes | 8 bytes and one FP multiply–add per genotype pair |
| annotations | `np.dot(rfuncAB, annot[l_B:l_B+c])` and its transpose, dense | `O(pairs × annotations)` even though most annotation entries are 0 |
| output | `DataFrame.to_csv(float_format='%.3f')`, gzip | several minutes for baselineLD |
| regression input | `pd.read_csv` of 22 × (ldscore, weights, annot, frq) files, merges on SNP id | dominates `--h2` with baselineLD |
| regression | 3–4 full copies of the (SNPs × annotations) matrix per trait | memory (6 GB for baselineLD) |

### 4.2 What `falconer ldsc` does instead

**(a) Exact integer dot products.** Genotypes are stored as one byte (0/1/2, missing =
0 with a separate mask). Dot products of byte vectors are exact in 32-bit integers and
vectorise 32–64 lanes wide; with AVX-512 VNNI it is a single instruction per 64
genotypes:

```c
/* fastldsc/_kernel.c: one SNP x against four SNPs y0..y3, 64 individuals per step */
for (size_t k = 0; k < len; k += 64) {
    __m512i xv = _mm512_load_si512((const void *)(x + k));
    a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512((const void *)(y0 + k)));
    a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_load_si512((const void *)(y1 + k)));
    a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_load_si512((const void *)(y2 + k)));
    a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_load_si512((const void *)(y3 + k)));
}
```

AVX-512BW, AVX2 (`maddubs`), and portable C versions are selected at run time
(`__builtin_cpu_supports`); other CPUs (e.g. ARM) use the portable loop. Long
vectors are processed in 2,048-individual segments with the `y` block sized to stay in
L1, so the kernel scales to biobank-sized reference panels without falling out of
cache.

**(b) Correlation from the integer sum.** With per-SNP sums `S`, means `μ` and
`q = 1/sqrt(Σ(x−μ)²)` computed once, LDSC's bias-adjusted `r²` needs one multiply per
SNP *pair*:

```c
double x  = ((double)d[j] - mui * Sb[j]) * qi * qb[j];   /* r */
double sq = x * x;
r[j] = sq - (1.0 - sq) * idn;                            /* r^2 - (1 - r^2)/(n - 2) */
```

LDSC mean-imputes missing genotypes; that is also a closed form in integer sums
(`n·cov = x·y − μᵢT − μⱼU + μᵢμⱼN`, with `T`, `U`, `N` three more integer dot products
against the missingness masks), so panels with missing data are handled exactly and
only SNPs that actually have missing calls pay for it.

**(c) The same pair set as LDSC.** LDSC's window is not exactly "all SNPs within 1 cM":
it is defined by its chunked traversal (`--chunk-size`, default 50). `make_plan`
reproduces that traversal as a list of `(l_A, l_B, size)` steps, so the set of SNP
pairs – and therefore every LD Score – is identical for any `--ld-wind-*` and
`--chunk-size`:

```python
steps = [(0, lb, min(c0, b - lb)) for lb in range(0, b, c0)]      # the initial square
for l_B in range(b0, end, c):                                     # then chunk by chunk
    bb = int(block_sizes[l_B])        # ceil((l_B - block_left[l_B]) / c) * c
    steps.append((l_B - bb, l_B, c if l_B != md else m - md))
```

**(d) Sparse annotation accumulation.** For a chunk `B` and its left window `A`, LDSC
needs `R·annot[B]` (added to the scores of `A`) and `Rᵀ·annot[A]` (added to the scores
of `B`). Annotations are stored in CSR form; each product is a linear combination of
rows of `R` taken over the *non-zero* entries only, with eight vector accumulators kept
in registers. Cost is proportional to the number of non-zero annotation entries, not
`annotations × pairs`, and a binary annotation with no SNP in the window costs nothing.
Any number of annotation files can be processed in one pass over the genotypes
(`--annot a,b,c --out a,b,c`): the `r²` values, which are most of the work, are
shared.

**(e) Deterministic parallelism.** The plan is cut into ≤ 512 segments of equal work,
independent of the thread count; each thread owns a ring buffer of decoded genotypes,
and per-segment partial sums are merged in segment order. Results are bit-identical for
any `--n-threads`.

**(f) I/O.** A C parser reproduces pandas' number parsing bit for bit (same
`precise_xstrtod` digit accumulation, same NA tokens, short rows → NA), computes the
annotation overlap matrix while scanning, and a multi-threaded writer produces gzip
output with exactly pandas' `%.3f` rounding. `--cache-dir DIR` optionally keeps parsed
reference files in binary form for the next run.

**(g) Regression.** Per-block `X'X`, `X'y` are accumulated straight from the shared
reference matrix (one jackknife block of the weighted design exists at a time), and all
delete-one fits are solved in one batched call:

```python
def jknife_from_blocks(xty, xtx, separators):
    xty_tot, xtx_tot = xty.sum(axis=0), xtx.sum(axis=0)
    est = np.linalg.solve(xtx_tot, xty_tot).reshape((1, p))
    delete_values = np.linalg.solve(xtx_tot[None, :, :] - xtx,
                                    (xty_tot[None, :] - xty)[:, :, None])[:, :, 0]
```

For a single LD Score (the `--rg` and univariate `--h2` case) each IRWLS pass is one C
loop that accumulates five weighted sums per block. SNP ids are joined by hashing the
raw bytes of the id column rather than through pandas string objects.

### 4.3 Many traits / annotations / pairs

* `--h2 a,b,c` or `--h2 @file`: the reference panel (LD Scores, weights, annotation
  overlap, frequency files) is parsed once; traits are fitted by forked workers that
  share it copy-on-write. Output: the usual `<out>.<trait>.log/.results` per trait and
  one `<out>.h2_summary.tsv`.
* `--h2-cts`: the baseline model is read once; cell-type LD Scores are read and fitted
  in parallel.
* `--rg` with many traits: summary statistics are parsed once per trait, the per-trait
  `h2` fit is cached per SNP set and reused across pairs; `--rg-all-pairs` runs all
  `k(k−1)/2` pairs and writes long and matrix-form tables.
* `--l2` with many annotation files: one pass (see (d)).

Workers are forked processes rather than threads (the per-trait work is NumPy/pandas
code that holds the interpreter lock). GNU OpenMP cannot start a thread team in a child
forked after the parent has used OpenMP – the child waits forever for threads that do
not exist there – so each worker first switches the C kernel to single-team mode
(`fl_serial`).

### 4.4 Equivalence

* `--l2`: **byte-identical** `.l2.ldscore.gz`, `.l2.M`, `.l2.M_5_50` to CBIIT/ldsc for
  all 22 chromosomes × {97-annotation baselineLD, no annotation} × {1, 8 threads}; 19
  option combinations on a panel with missing genotypes (`--ld-wind-cm/-kb/-snps`,
  whole-chromosome window, `--chunk-size`, `--maf`, `--keep`, `--extract`,
  `--print-snps`, dense / integer / thin annotations, `--per-allele`, `--pq-exp`,
  `--cts-bin`) in `bench/test_l2_options.sh`, each also against the NumPy fallback. One known 1-ULP difference: `--pq-exp` `.M_5_50` under
  NumPy ≥ 2, because `np.power` itself changed between NumPy 1.21 and 2.x.
* `--h2`, `--rg`, `--h2-cts`: log result lines identical; `.results`, `.cov`,
  `.delete`, `.part_delete` agree to ≤ 2 × 10⁻⁸ relative (floating-point summation
  order). LDSC's error behaviour is mirrored (e.g. "Incompatible alleles" is raised,
  never silently dropped; same two-step estimation rules).

### 4.5 Problems found in the reference implementation

* CBIIT/ldsc crashes on `--keep`/`--extract` with `--l2` (pandas length error), on
  `--h2-cts` (`.loc[:, 1:]`), and turns any per-pair `--rg` error into a crash
  (`traceback.format_exc(ex)`); its `requirements.txt` pins are unsatisfiable (we used
  `environment3.yml`). `--h2-cts` was therefore validated against bulik/ldsc.

### 4.6 Comparison with PLINK 2 `--ld-score`

PLINK 2 (beta 1.4, 7 Nov 2026) has its own LD Score command, with the same estimator
(`r² − (1 − r²)/(n − 2)`), annotation support (`--ld-score-annot`) and multi-threading.
Two things came out of running it on the same panel (table in section 2,
`bench/cluster/plink2_l2.sh`, `bench/compare_plink2.py`, `results/compare_plink2.txt`):

* **It computes a slightly different statistic from `ldsc.py`'s default.** PLINK 2 sums
  over the exact window (every SNP within 1 cM). `ldsc.py` walks the chromosome in
  chunks of 50 SNPs and, as a side effect, includes SNPs somewhat beyond 1 cM
  (section 4.2 (c)). On chromosome 22, 97.7% of PLINK 2's LD Scores differ from
  `ldsc.py`'s by more than the printed precision (correlation 0.99998, differences up
  to ~100 for individual SNPs). With `--chunk-size 1`, LDSC's window is exact, and then
  PLINK 2 and `falconer ldsc` agree to the printed precision for all but 1 of 141,123 scores
  without annotations and 24 of 13.7 million with 97 annotations – an independent check
  of both programs. So PLINK 2 is the tool to compare with for *that* output, and it
  cannot reproduce published LD Scores (e.g. the baselineLD files), which were made
  with the default chunk size.
* **Speed and memory.** Genome-wide at equal thread counts, `falconer ldsc` (default LDSC
  output) is 4–5× faster than PLINK 2 without annotations (555 s vs 2,647 s on one
  thread) and 14–20× faster with the 97 baselineLD annotations (946 s vs 18,510 s);
  PLINK 2's annotated mode on one thread is slower than `ldsc.py` itself (5,908 s).
  Part of `falconer ldsc`'s advantage comes from the chunked traversal, which lets it batch
  SNPs against a shared window: when it is asked for the exact-window output instead
  (`--chunk-size 1`, chromosome 22), the two are about equally fast without annotations
  and `falconer ldsc` is ~2× faster with annotations. PLINK 2 needs much less memory: 40 MB
  without annotations and 1.2 GB with 97, against 0.5 GB / 3 GB for `falconer ldsc` and
  0.7 GB / 8 GB for `ldsc.py`. (PLINK 2 writes scores for every SNP, the LDSC runs only
  for the HapMap 3 `--print-snps` list; output is a small part of any of these times.)

PLINK 2's separately bundled `ldsc` regression utility and ldsc-rs were not benchmarked.

---

## 5. MESC

### 5.1 Expression scores from individual-level data (`--compute-expscore-indiv`)

For every gene MESC writes a phenotype file, runs `plink --make-bed` on the cis window,
`plink --make-grm-bin`, `gcta --reml`, `plink --lasso`, reads the results back and
deletes the files: four process launches and ~10 files per gene, 14–111 min per chromosome
in our benchmark.

A cis-heritability estimate and a set of LASSO eQTL weights per gene is what a TWAS weight
panel holds.  `falconer mesc` therefore does not have its own implementation of this step: it
calls the TWAS weights engine of this suite (`fasttwas.weights.run_batch`) with MESC's
settings – SNPs from the `--keep` list within ±500 kb of the gene coordinate, covariates as
fixed effects, every gene with h²cis > 0 kept – and turns the result into expression scores:

```python
recs = tw.run_batch(opt)                          # per gene: REML h2cis + lasso weights
...
w = gene['W'][:, gene['models'].index('lasso')]   # lasso weights (standardised genotypes)
bias = np.sqrt(h2 / np.sum(w ** 2))               # MESC's rescaling to the gene's h2cis
out = (snps, w, w * bias)                         # -> squared, summed per h2cis bin, LD-scored
```

* **REML** (`falconer.reml`): the cis kinship `K = XX'/p` is eigen-decomposed once; in that
  basis the restricted likelihood is a one-dimensional function of h² that costs O(n) to
  evaluate, maximised by a bracketed search and polished by Newton steps.  Standard errors
  are the conventional ones (inverse observed information); h² is estimated on [0, 1).
* **LASSO** (`falconer.penreg`): coordinate descent in C at the penalty PLINK derives from
  the heritability estimate and a null statistic, solved to convergence.  The null draws
  are seeded (`--seed`), so the result is reproducible.
* **Expression scores** are then LD Scores with the squared, rescaled weights as
  annotations, computed by the `falconer ldsc` kernel.
* The run also writes `<out>.<chr>.weights.{npz,pos,hsq.tsv}`: a TWAS weight panel that
  `falconer twas assoc`, `post` and `focus` read directly.

This is deliberately *not* a digit-for-digit reproduction of MESC's individual-level
output, which cannot be reproduced even by MESC (PLINK seeds its LASSO penalty from the
clock) and which inherits the behaviour of a modified GCTA binary (section 5.5).  An
earlier version of `falconer mesc` emulated both programs exactly; it was replaced so that the
suite has one REML and one LASSO.  How the two agree is quantified in section 5.4.

### 5.2 Expression scores from eQTL summary statistics (`--compute-expscore-sumstat`)

MESC walks through the eQTL file line by line in Python, builds a DataFrame per gene and
runs a full LDSC regression object on it. `falconer mesc` parses the file once, and each
gene's `h2cis` is the single-LD-Score fit of section 4.2 (g) (10 jackknife blocks, as
MESC).

With `--gene-sets`, each gene of a set is placed in the cis-heritability bin computed for
it.  (MESC pairs genes and bins in two different orders – see section 5.5 – so its
gene-set bins are effectively random thirds of the set; `falconer mesc` does not reproduce
that.)

### 5.3 Mediated heritability (`--h2med`), including gene sets

For gene-set analyses MESC refits the whole weighted regression – baseline LD Scores,
all expression-score bins, and the gene-set columns – for every batch of gene sets.
All of those models share the baseline columns and the regression weights (which
depend only on the baseline LD Scores). `falconer mesc` computes the per-block cross-products
of the shared columns once and, per gene set, only the border:

```python
zy, zx, zz = design.border(Z)        # Z'y, Z'[shared], Z'Z per jackknife block
# [ X'X  X'Z ]   the shared block X'X (and its per-block pieces) is reused;
# [ Z'X  Z'Z ]   each gene set adds a q-column border and a small solve per block
```

This is exact (the same normal equations), not a score-test approximation.

(`--exp-chr`, `--ref-ld-chr` etc. follow MESC's file-name rule in this mode – the
chromosome is appended after a `.` unless the prefix ends with one – which differs from
LDSC's.)

### 5.4 Agreement with MESC

* `--compute-expscore-sumstat` (without gene sets) and `--h2med` are deterministic and
  reproduce MESC's files (section 2; re-checked after the unification: all 88 expression
  score, gene annotation, `.G` and `.ave_h2cis` files of the 22 chromosomes are
  byte-identical to MESC's).  Bins are plain quantile bins; a gene lying exactly on a bin
  edge can fall in the neighbouring bin relative to MESC, whose (older) pandas computes
  the edges slightly differently.  With gene sets the bins differ by design (5.2).
* `--compute-expscore-indiv` uses the suite's REML and LASSO rather than MESC's GCTA and
  PLINK runs.  Against the original MESC on the same data (`results/compare_mesc_unified.txt`,
  chromosomes 1, 21, 22; 4,742 genes):
  * `h2cis` correlates 0.9993–0.9995 with MESC's; values differ in the third decimal
    (the kinship is standardised by the sample variance rather than by allele
    frequency), genes MESC estimates as negative are 0, and standard errors are the
    conventional ones (√2 times MESC's);
  * LASSO weights correlate 0.995–0.998; the converged lasso keeps fewer SNPs than
    PLINK's early-stopped descent (11,568 vs 13,937 non-zero weights on chromosome 1);
  * expression-score columns correlate 0.98–0.99 (0.89–0.9997 across bins on the
    smallest chromosome, where one gene changing bin matters);
  * **what matters downstream is unchanged**: mediated heritability estimated (by the
    same `--h2med`) from MESC's own expression scores and from these differs by at most
    0.001 – a tenth of a standard error – for all three simulated traits
    (0.1283 / 0.0758 / 0.0432 vs 0.1287 / 0.0766 / 0.0434; simulated truth 0.135 /
    0.077 / 0.048), with equal standard errors.
  Two runs of MESC itself differ in their LASSO weights (correlation 0.99999 on
  chromosome 21), so part of the difference is MESC's own run-to-run variation.

### 5.5 Problems found in the reference implementation

* The bundled `gcta_nr_robust` takes half Newton steps (its Hessian is twice the true
  one), so it converges linearly and stops up to ~10⁻⁴ short of the REML optimum, and
  it reports `(2H)⁻¹` as the sampling covariance: **the `h2cis` standard errors written
  by MESC are 1/√2 of the conventional ones.** It fails to converge for ~1.2% of genes.
  (None of this propagates to `h2med`, which uses only `h2cis` itself.)
* With `--gene-sets`, genes and their cis-heritability bins are paired in different
  orders (chromosome order for the bins, the iteration order of a Python 2 `set` for the
  genes), so the per-gene-set bins are effectively random thirds of the gene set rather
  than cis-heritability strata, and the result depends on Python 2's string hashing.
* The LASSO penalty is chosen by PLINK from clock-seeded permutations: expression
  scores from individual-level data are not reproducible between runs.

---

## 6. SLDP

### 6.1 `preprocessrefpanel`

For each LD block SLDP computes `svd(X_printᵀ)` *with full matrices* (an
`m_p × m_p` basis for `m_p` print SNPs) and a full SVD of the `m_p × m_p` matrix
`R2 = X_pᵀ(XXᵀ)X_p / n²`. Both have rank ≤ *n* (reference individuals), so:

```python
U, sv, Wt = np.linalg.svd(Xp, full_matrices=False)       # Xp: m_p x n
svs = sv ** 2 / n                                        # spectrum of R on print SNPs
K = Xt.T @ Xt                                            # n x n, all SNPs of the block
B = (Wt * sv[:, None]) @ K @ (Wt.T * sv[None, :]) / n ** 2
ev, Q = np.linalg.eigh(B)                                # R2 = U B U'
```

Same spectra, same truncation rule (`argmax(cumsum/sum >= 0.95)`), same files. Blocks
are independent and are processed by forked workers. `--no-R2` skips the second
decomposition, which only non-default `--weights` use.

### 6.2 `preprocessannot`

SLDP decodes every LD block's genotypes again for every annotation *file*.
`falconer sldp` takes any number of files, decodes each block once, and uses only SNPs
with a non-zero annotation value for `X v`:

```python
XV = panel.stdX(s + nz).T @ Vall[s + nz]          # n x (all annotations)
RV[pr] = panel.stdX(pr) @ XV / panel.n            # R v on the block's print SNPs
```

### 6.3 `preprocesspheno`, `sldp`

Same algebra on plain arrays instead of DataFrame slices; chromosomes in parallel;
several traits against one in-memory set of signed LD profiles (`--pss-chr a/ b/ c/`);
leave-one-chunk-out sums as total-minus-chunk; and the sign-flipping null:

```c
/* SLDP: s = (-1) ** np.random.binomial(1, 0.5, size=(T, k)); null = s.dot(q)
 * NumPy's legacy binomial(1, 0.5) consumes one 53-bit uniform U per draw and returns
 * U > 0.5, i.e. the top bit of the first of two Mersenne-Twister words. */
mt_fill(key, pos, W, 2 * k);                       /* continue NumPy's MT19937 state */
for (int64_t j = 0; j < k; j++) {
    const uint32_t w = W[2 * j];
    uint64_t one = w >> 31;
    if (__builtin_expect((w >> 5) == 67108864U, 0) && (W[2 * j + 1] >> 6) == 0) one = 0;  /* U == 0.5 */
    const uint64_t bits = qb[j] ^ (one << 63);     /* flip the sign bit of q[j] */
    double v;
    memcpy(&v, &bits, sizeof v);
    acc[j & 3] += v;
}
```

The generator state is read from and written back to `np.random`, so everything
downstream of a `--seed` is the same as in SLDP; the T × k sign matrix (800 MB per
100,000 draws at k = 1,000) is never materialised and each draw costs 1.7 ns instead
of 25 ns.

**Heritability for the regression weights.** SLDP sets its weights from
`(mean χ² − 1) / mean(N·ℓ)` – LD Score regression with the intercept fixed at 1, floored at
0.03.  `falconer sldp preprocesspheno` instead runs the suite's LD Score regression (free
intercept, two-step estimator) on the same SNPs, keeps the floor, and honours `--set-h2g`.
This changes the weights, and therefore the estimates, slightly when the intercept is not
1: on the four simulated traits the SLDP z-scores correlate 0.9996–0.99998 with the
original's (largest change 0.10, for the trait with intercept 1.17; the same annotations
are significant with the same z = 4.89).  Note that in these simulations, which contain no
confounding, the fixed-intercept estimate is the more accurate one (the fitted intercepts
of 1.02–1.17 come from the finite reference panel the summary statistics were simulated
from); the regression is not sensitive to the difference.

### 6.4 Problems found in the reference implementation

* The current `yakirr/sldp` master is part Python 2, part Python 3 and does not run
  under either without changes; `sldp` also crashes with `UnboundLocalError` whenever
  no `--background-sannot-chr` is given. `bench/patches/sldp_py3.patch` is the minimal
  patch used for the baseline (it changes no numerics).

---

## 7. Assumptions and limits

* **Reference panel in memory, one byte per genotype** for the SNPs of the current
  window only (a ring buffer), so memory is `O(window × n)` per thread plus the
  annotation matrix in sparse form; nothing depends on the panel's total size.
* Integer dot products are exact up to 2³¹/4 ≈ 5 × 10⁸ individuals per SNP pair.
* `r²` uses the same estimator as LDSC (`r² − (1−r²)/(n−2)`), including mean imputation
  of missing genotypes; outputs match LDSC's printed precision exactly but intermediate
  doubles are not bit-identical (different summation order), which is why regression
  outputs agree to ~10⁻⁸ rather than exactly.
* The fast table parser requires a regular delimited table with a header; anything
  else (quoted fields, ragged rows beyond pandas' short-row rule) falls back to pandas.
* Forked workers need `fork` (Linux/macOS); elsewhere the many-trait modes run
  serially.
* `falconer mesc` REML assumes the expression panel is small enough for one
  eigen-decomposition of size min(n, m) per gene (n individuals, m cis SNPs; ~25 ms at
  n = 489), as is the case for eQTL panels. `--h2med` takes one trait per run.
  It follows MESC in using PLINK's GRM formula and PLINK's allele-frequency rules.
* `falconer sldp` requires unique SNP ids within a chromosome (as SLDP effectively does) and
  implements the default test statistic (`--stat sum`) and the weights
  `Winv_ahat_h`, `Winv_ahat_hlN`, `Winv_ahat_I`; the experimental `--tell-me-stories`
  plots are not ported.

### Speed-ups that were deliberately *not* used (not broadly applicable)

| idea | why not |
|---|---|
| Bit-plane genotypes with `VPOPCNTDQ` (4 popcounts per pair) | 2–3× faster again for the dot products, but only on Ice Lake/Zen 4 and later; the byte kernel is within ~2× of it everywhere. A natural optional kernel. |
| Single-precision `r²`, thresholding small `r²`, banded/low-rank LD | Changes the LD Scores in the 3rd decimal; no longer "same output". |
| Larger `--chunk-size` | Faster in LDSC, but changes the pair set (and therefore the scores) – we keep LDSC's default and are faster at any chunk size. |
| Skipping annotation columns that are all-zero on a chromosome, sharing `r²` between runs with different MAF filters | Depends on the annotation set; the sparse accumulation already makes zero columns free. |
| Screening cell types / gene sets with a score test and refitting only the top hits | Approximate; the exact bordered solve is already cheap. |
| Fixing the regression weights across traits | Valid only for a common SNP set and similar heritability; LDSC's weights depend on each trait's `h2` estimate. |
| Skipping the null draws that set the LASSO penalty | Changes the estimator; the penalty rule is PLINK's, with seeded draws. |
| Decomposing the block Gram matrix by `eigh` instead of an SVD in SLDP | ~25% faster, but squares the condition number of exactly the quantity that is being truncated. |
| float32 SVD files for SLDP | Halves the dominant I/O, but changes a file format other tools read. |

---

## 8. Related software

| software | relation |
|---|---|
| [PLINK 2](https://www.cog-genomics.org/plink/2.0/) `--ld-score` | The most relevant competitor for LD Scores: multi-threaded, very low memory. Benchmarked in sections 2 and 4.6: it computes the exact-window statistic, which differs from `ldsc.py`'s default output. Its bundled `ldsc` regression utility was not benchmarked. |
| ldsc-rs (sharifhsn) | Rust reimplementation; defaults to a different chunk size (200) with a `--python-compat` mode; self-reported ~38× on `--l2`. Not benchmarked here. |
| bulik/ldsc (Python 2), CBIIT/ldsc (Python 3), pyldsc, ldscpp | Reference implementations / ports; CBIIT is our baseline. |
| [bigsnpr](https://github.com/privefl/bigsnpr) `snp_ldsc`, [GenomicSEM](https://github.com/GenomicSEM/GenomicSEM) `ldsc()`, [LDAK](https://dougspeed.com/), [HDL](https://github.com/zhenin/HDL), GCTA `--ld-score`, Hail `ld_score` | Related estimators or LD Score calculators with different definitions (window rule, no annotation support, different regression weights), so not drop-in replacements. |
| MESC, SLDP | We found no other implementations of either method to compare against. |

---

## 9. Layout and reproduction

```
falconer ldsc  falconer mesc  falconer sldp      command-line tools
fastldsc/_kernel.c                         all compiled code (one file, no dependencies)
fastldsc/{ldscore,regressions,sumstats,fastio}.py     LDSC
fastldsc/{mesc_exp,mesc_reg}.py            MESC
fastldsc/sldp.py                           SLDP
sim/simulate_sumstats.py                   many correlated traits with real LD
sim/simulate_mesc.py                       expression matrix, eQTL statistics, mediated traits
sim/simulate_sldp.py                       signed annotations and directional traits
bench/compare_{outputs,files,mesc,sldp}.py output comparison (reference vs fast)
bench/validate_fastio.py                   table parser against pandas
bench/test_l2_options.sh                   19 --l2 option combinations vs the reference
bench/timeit.py                            wall / CPU / peak-RSS logger used for every timing
bench/cluster/*.sh                         the SLURM job scripts that produced results/
bench/summarize.py [--readme]              results/*.tsv -> the tables of section 2
bench/patches/sldp_py3.patch               patch applied to the SLDP baseline
results/                                   raw timings and output-comparison logs
tests/selfcheck.py                         self-contained test (20 checks, no external data)
```

Simulations draw effect sizes on the real reference panel (so LD is realistic), with
MAF-dependent, sparse architectures and a range of heritabilities, sample sizes and
(for MESC) mediated fractions; none of their parameters is known to the tools.
