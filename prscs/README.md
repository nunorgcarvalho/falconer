# falconer prscs

> **Suite unification (Nov 2026).** The summary-statistics parser now uses the suite's
> shared allele-alignment code (`../falconer/sumstats.py`, policy `PRSCS`); its results are
> unchanged (identical output in randomised comparisons with the previous parser).  A SNP id
> that occurs more than once in the reference or the target `.bim` is now reported as an error.

A fast, lower-memory reimplementation of **PRS-CS** (Ge et al., *Nat Commun* 2019;
reference implementation [getian107/PRScs](https://github.com/getian107/PRScs) @ fbc9ec0)
that writes **the same output files, byte for byte, for a given `--seed`**: in every
one of the 311 files we compared with PRS-CS in the default mode, and by construction
with `--linalg=exact`.

Same command-line options, same input formats (summary statistics, `.bim`, the
`ldblk_*` HDF5 reference panels), same file names. The estimator is not changed: the
Gibbs sampler performs the reference implementation's update with the same
random-number stream; what is removed is the interpreter overhead around it, and what
is added is a better-blocked Cholesky factorisation and parallelism that cannot change
the result. Nothing is tuned to a sample size, SNP count, block size or heritability.

Two modes (section 7): the default uses its own blocked Cholesky routine, which rounds
differently from the library routine PRS-CS calls (the output was nevertheless
identical in every run); `--linalg=exact` makes the very LAPACK/BLAS calls PRS-CS
makes, so its output is PRS-CS's to the last bit by construction, at 1.7× the run time.

Requirements: Python ≥ 3.8, NumPy, SciPy, h5py (as PRS-CS) and a C compiler (the single
C file `fastprscs/_kernel.c` is compiled on first use). No other dependencies.

---

## 1. The idea in plain language

PRS-CS turns GWAS summary statistics into polygenic-score weights by a Markov chain
Monte Carlo sampler. The genome is cut into ~1,700 blocks of SNPs in LD with each
other; in each of 1,000 iterations and for each block the sampler

1. solves a linear system the size of the block (a Cholesky factorisation of "LD matrix
   plus a per-SNP shrinkage term", 500–1,500 SNPs on a side) and draws new effect sizes,
2. then draws a new shrinkage value for every SNP from a *generalised inverse Gaussian*
   distribution by a rejection sampler.

**Where the time goes.** Step 1 is done by an optimised linear-algebra library, but
around every call PRS-CS builds a fresh diagonal matrix, adds it to the LD block, has
SciPy check and copy the result twice, and multiplies the full matrix again for a
quadratic form. Step 2 is a Python loop that calls a Python function once per SNP per
iteration (a billion calls for a genome), ~20 µs each. On top of that, three Python
`sum()` calls walk over every SNP in every iteration, the summary-statistics file is
re-read twice per chromosome, and matching SNP names to LD blocks is quadratic in the
chromosome size. In our profile (section 4) 35–40% of an iteration is the Cholesky
call; the rest is overhead of this kind.

**What falconer prscs does.** The whole sampler runs in C, built so that the output is the
reference's own:

* *Same random numbers.* PRS-CS draws from NumPy's global generator. The C code
  continues that generator's internal state (Mersenne Twister) and contains exact
  copies of NumPy's normal and gamma algorithms, so the millionth random number is the
  same one PRS-CS would have used. At start-up it verifies on the machine at hand that
  its copies reproduce NumPy bit for bit, and otherwise lets NumPy draw them.
* *Same arithmetic where decisions are made.* The rejection sampler calls the C
  library's `exp`, `log`, `cosh`, `sinh` and `pow` exactly where the Python code calls
  `math.exp` etc., and sums are added in the same order.
* *The same linear system, factorised faster.* With everything else removed, the run
  time is the Cholesky factorisation, and the library routine PRS-CS calls for it is
  slow at these matrix sizes. By default `falconer prscs` factorises the same matrix with a
  better-blocked routine (same mathematics, last-digit differences in rounding);
  `--linalg=exact` instead calls the very LAPACK and BLAS routines SciPy and NumPy
  would call, on the same numbers, and only removes the copies around them.
* *Parallelism that cannot matter.* Within an iteration the blocks do not depend on each
  other once their random numbers have been set aside (in the original order), so they
  are solved on several threads; chromosomes, traits and `--phi` values are separate
  chains and share the same thread pool. The result is identical for any thread count.

The outcome (section 2), for a whole genome of 1.2 million SNPs with default settings:
PRS-CS needs 15–16 hours of single-threaded jobs. `falconer prscs` needs 3.2–3.7 hours on
one thread (4.3–4.6×), 36–40 minutes summed over 8-thread jobs (24–25×), and 19
minutes as one 16-thread process (47–51×). With `--linalg=exact` the figures are 2.5×,
16× and 25–33×: there, what is left on one thread is almost entirely the Cholesky
routine the reference also calls. Memory is lower as well (0.8 → 0.2 GB for a small
chromosome, 1.0 → 0.8 GB for chromosome 1, where the LD matrices themselves dominate).

---

## 2. Headline results

Wall-clock times on the nodes of an HPC cluster (Intel Xeon Gold 6230, AVX-512, on the
node we inspected; job scripts in `bench/cluster/`, raw table `results/timings.tsv`). LD reference: 1000
Genomes EUR, HapMap3 SNPs, in PRS-CS's format (section 9 describes the two panels
used). Default settings (`--phi` learnt from the data, 1,000 MCMC iterations) unless
stated; every run uses `--seed=1`.

<!-- results:begin -->
**One trait** (default settings: `--phi` auto, 1,000 iterations. PRS-CS = PRScs.py with one BLAS thread unless stated; "fast" = `falconer prscs` as it runs by default; speed-up over PRS-CS in brackets)

| task | PRS-CS | PRS-CS, 8 BLAS threads | fast, 1 thread | fast, 8 threads | `--linalg=exact`, 1 thread | `--linalg=exact`, 8 threads | peak memory (1 thread) | notes |
|---|---|---|---|---|---|---|---|---|
| whole genome, simulated trait (1.18M SNPs) | 57785 s |  | 13457 s (4.3×) | 2369 s (24×) | 22707 s (2.5×) | 3636 s (16×) | 1.0 GB → 0.8 GB | sum of 22 per-chromosome runs |
| whole genome, prostate cancer GWAS | 53027 s |  | 12415 s (4.3×) | 2155 s (25×) | 21912 s (2.4×) | 3434 s (15×) | 1.0 GB → 0.9 GB | sum of 21 per-chromosome runs; PRS-CS stops on chromosome 7 (section 8) |
| chromosome 1 (97,407 SNPs) | 5063 s | 3830 s | 1218 s (4.2×) | 187 s (27×) | 1763 s (2.9×) | 279 s (18×) | 1.0 GB → 0.8 GB |  |
| chromosome 22 (17,278 SNPs) | 786 s | 679 s | 186 s (4.2×) | 48.7 s (16×) | 308 s (2.5×) | 50.7 s (16×) | 0.8 GB → 0.2 GB |  |
| chromosome 22, six traits | 773 s |  | 162 s (4.8×) | 36.7 s (21×) | 294 s (2.6×) | 47.0 s (16×) | 0.8 GB → 0.2 GB | median over 6 simulated traits |
| chromosome 22, `--phi=1e-2` | 781 s |  | 167 s (4.7×) | 31.0 s (25×) | 303 s (2.6×) | 50.7 s (15×) | 0.8 GB → 0.2 GB | trait t1 |
| chromosome 22, `--phi=1e-4 --write_psi` | 775 s |  | 169 s (4.6×) | 36.0 s (22×) | 302 s (2.6×) | 48.1 s (16×) | 0.8 GB → 0.2 GB | trait t1 |
| chromosome 22, `--a=1.5 --b=1 --beta_std` | 783 s |  | 167 s (4.7×) | 30.2 s (26×) | 350 s (2.2×) | 49.1 s (16×) | 0.8 GB → 0.2 GB | trait t2 |
| chromosome 22, 600 iterations, `--write_pst` | 489 s |  | 105 s (4.6×) | 24.3 s (20×) | 185 s (2.6×) | 35.7 s (14×) | 0.8 GB → 0.3 GB | trait t3 |

**Many chains in one process** (chromosomes, traits and `--phi` values share one thread pool; PRS-CS = sum of the separate PRScs.py runs)

| task | PRS-CS | threads | fast | `--linalg=exact` | peak memory (fast) |
|---|---|---|---|---|---|
| whole genome in one run, simulated trait | 57785 s | 8 | 1820 s (32×) | 3396 s (17×) | 4.8 GB |
| whole genome in one run, simulated trait | 57785 s | 16 | 1140 s (51×) | 2345 s (25×) | 7.8 GB |
| whole genome in one run, prostate cancer GWAS | 53027 s (21 chromosomes) | 8 | 2286 s | 2849 s | 4.9 GB |
| chromosome 22, 6 traits × 3 values of phi (18 chains) in one run | 14293 s (18 runs) | 8 | 425 s (34×) | 684 s (21×) | 0.9 GB |
| chromosome 22, 6 traits × 3 values of phi (18 chains) in one run | 14293 s (18 runs) | 16 | 227 s (63×) | 348 s (41×) | 1.0 GB |

**Official PRS-CS panel** (`ldblk_1kg_eur`, 1,117,425 SNPs)

| task | PRS-CS | PRS-CS, 8 BLAS threads | fast, 1 thread | fast, 8 threads | `--linalg=exact`, 1 thread | `--linalg=exact`, 8 threads | peak memory (1 thread) | notes |
|---|---|---|---|---|---|---|---|---|
| whole genome, prostate cancer GWAS | 53525 s |  | 11612 s (4.6×) | 2158 s (25×) | 19881 s (2.7×) | 3265 s (16×) | 0.9 GB → 0.8 GB | sum of 22 per-chromosome runs |
| chromosome 1, simulated trait | 5937 s | 3260 s | 884 s (6.7×) | 154 s (38×) | 1579 s (3.8×) | 260 s (23×) | 0.9 GB → 0.8 GB |  |
| chromosome 22, simulated trait | 794 s | 1137 s | 150 s (5.3×) | 33.5 s (24×) | 265 s (3.0×) | 57.8 s (14×) | 0.8 GB → 0.3 GB |  |

| task | PRS-CS | threads | fast | `--linalg=exact` | peak memory (fast) |
|---|---|---|---|---|---|
| whole genome in one run, prostate cancer GWAS | 53525 s | 8 | 1810 s (30×) | 2943 s (18×) | 4.5 GB |
| whole genome in one run, prostate cancer GWAS | 53525 s | 16 | 1139 s (47×) | 1600 s (33×) | 7.1 GB |

**Threads** (one chromosome of the simulated trait; these runs were submitted together as one batch)

|  | mode | PRS-CS | PRS-CS, 8 BLAS threads | 1 thread | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|
| chromosome 22 (17,278 SNPs, 24 blocks) | fast | 754 s | 650 s | 169 s (4.5×) | 93.1 s (8.1×) | 65.8 s (11×) | 36.0 s (21×) | 35.3 s (21×) |
| chromosome 22 (17,278 SNPs, 24 blocks) | `--linalg=exact` | 754 s | 650 s | 301 s (2.5×) | 160 s (4.7×) | 83.6 s (9.0×) | 55.5 s (14×) | 48.8 s (15×) |
| chromosome 1 (97,407 SNPs, 133 blocks) | fast | 4300 s | 3452 s | 1128 s (3.8×) | 883 s (4.9×) | 285 s (15×) | 202 s (21×) | 121 s (35×) |
| chromosome 1 (97,407 SNPs, 133 blocks) | `--linalg=exact` | 4300 s | 3452 s | 2028 s (2.1×) | 1302 s (3.3×) | 546 s (7.9×) | 262 s (16×) | 150 s (29×) |
<!-- results:end -->

Notes on the tables.

* PRS-CS is single-threaded apart from its BLAS. "PRS-CS" columns are runs with one
  BLAS thread (the PRS-CS README's advice is to limit the thread count). Letting
  OpenBLAS use 8 threads changed PRS-CS's wall time by between −45% and +43% in our
  runs (six pairs, median −17%), for about eight times the CPU time.
* Whole-genome rows of the first table are sums over one job per chromosome, which is
  how PRS-CS is normally run; "in one run" rows are a single `falconer prscs` process.
* "fast" is `falconer prscs` as it runs by default; the `--linalg=exact` columns are the
  mode whose output is PRS-CS's by construction (section 7).
* The nodes were shared (mostly with our own jobs), and identical commands varied by
  up to ~30% between runs (e.g. 301–400 s for one-thread `--linalg=exact`
  chromosome-22 runs). Most reference and fast runs were submitted together, so the
  ratios are fair on average but individual cells are not precise to better than that;
  the default-mode rows for the option combinations and the whole-genome runs in one
  process were added later on a quieter cluster and are somewhat favoured by it. A label that was run more than
  once counts with its last run (`bench/summarize.py`); the thread-scaling table is a
  separate batch submitted on an otherwise idle allocation.
* Memory is the peak resident set (the same in both modes). With one thread
  `falconer prscs` needs the processed LD of the chromosome plus one block's work space
  (chromosome 22: 0.23 GB against PRS-CS's 0.79 GB; chromosome 1: 0.80 against 1.00
  GB). With 8 threads it uses more than at one thread (0.38 GB for chromosome 22, 1.10
  GB for chromosome 1: one work matrix per thread, and several blocks' SVDs at once),
  and a whole-genome process holds `--chrom_batch` chromosomes at a time (4.5–5.0 GB
  with 8 threads, 7.1–7.8 GB with 16).
* How many threads one chromosome can use depends on its largest LD block (section
  5.4): chromosome 22 stops gaining at ~8, chromosome 1 still gains at 16. Many chains
  in one process scale further.

**Are the outputs the same?** Every benchmark above was also an equivalence test
(`bench/compare.py`, log in `results/compare.txt`):

<!-- equivalence:begin -->
| | compared with PRS-CS (same `--seed`) | result |
|---|---|---|
| **Default mode.** One chromosome per run, 1 and 8 threads | simulated trait t1 on 22 chromosomes; prostate cancer on the 21 chromosomes PRS-CS completes; traits t2-t6 on chromosome 22 | **96 of 96 files byte-identical** (4,742,042 values) |
| Default mode. Option combinations (chromosome 22) | `--phi=1e-2`, `--phi=1e-4 --write_psi`, `--a=1.5 --b=1 --beta_std`, `--n_iter=600 --n_burnin=300 --thin=3 --write_pst` (100 posterior samples per SNP), 1 and 8 threads | **12 of 12 files byte-identical** (3,628,380 values) |
| Default mode. Thread counts | 1, 2, 4, 8 and 16 threads (chromosomes 1 and 22); 8 threads against 1 thread on all chromosomes | **32 of 32 files byte-identical** (1,750,357 values) |
| Default mode. Many chains in one process | 18 chains (6 traits × 3 values of φ) at 8 and 16 threads against 18 PRS-CS runs; all chromosomes of a trait in one process | **101 of 101 files byte-identical** (4,069,981 values) |
| Default mode. Official PRS-CS panel | prostate cancer on 22 chromosomes at 1 and 8 threads and in one process (8, 16 threads); simulated trait on chromosomes 1 and 22 | **92 of 92 files byte-identical** (4,643,320 values) |
| **`--linalg=exact`.** One chromosome per run, 1 and 8 threads | as for the default mode | **96 of 96 files byte-identical** (4,742,042 values) |
| `--linalg=exact`. Option combinations (chromosome 22) | the same, `--phi=1e-2` and `--phi=1e-4` for all six traits, `--seed=2`, `--seed=3` | **24 of 24 files byte-identical** (3,830,280 values) |
| `--linalg=exact`. Thread counts | 1, 2, 4, 8 and 16 threads (chromosomes 1 and 22) | **16 of 16 files byte-identical** (917,480 values) |
| `--linalg=exact`. Many chains in one process | as for the default mode | **101 of 101 files byte-identical** (4,069,981 values) |
| `--linalg=exact`. Official PRS-CS panel | as for the default mode | **92 of 92 files byte-identical** (4,643,320 values) |
| PRS-CS against itself: 4 or 8 BLAS threads vs 1 | chromosomes 1 and 22, both panels, two batches | **7 of 7 files byte-identical** (354,974 values) |
| PRS-CS against itself: other seeds | chromosome 22 of trait t1, seeds 1, 2, 3 | every value differs; correlation of the posterior effect sizes 0.82-0.85 |
<!-- equivalence:end -->

---

## 3. Usage

```bash
# exactly as PRScs.py
falconer prscs --ref_dir=/path/ldblk_1kg_eur --bim_prefix=/path/target \
       --sst_file=trait.txt --n_gwas=100000 --out_dir=/out/trait --chrom=22 --seed=1

# 8 threads; all 22 chromosomes in one process
falconer prscs --ref_dir=/path/ldblk_1kg_eur --bim_prefix=/path/target \
       --sst_file=trait.txt --n_gwas=100000 --out_dir=/out/trait --n_threads=8

# several traits and several values of phi in one run (inputs and LD read once)
falconer prscs --ref_dir=/path/ldblk_1kg_eur --bim_prefix=/path/target \
       --sst_file=a.txt,b.txt,c.txt --n_gwas=100000,50000,20000 \
       --out_dir=/out/a,/out/b,/out/c --phi=auto,1e-2,1e-4 --chrom=22 --n_threads=16

# PRS-CS's digits by construction rather than by observation (about 1.7x slower)
falconer prscs ... --seed=1 --linalg=exact
```

All PRS-CS options are accepted with their meaning and defaults (`--a`, `--b`, `--phi`,
`--n_iter`, `--n_burnin`, `--thin`, `--chrom`, `--beta_std`, `--write_psi`,
`--write_pst`, `--seed`). Additional options:

| option | meaning |
|---|---|
| `--n_threads=N` | threads (default 1); the output does not depend on it |
| `--sst_file=A,B --n_gwas=NA,NB --out_dir=OA,OB` | several traits in one run |
| `--phi=P1,P2,auto` | several global shrinkage values in one run |
| `--chrom_batch=K` | chromosomes sampled concurrently (default `N`); memory grows with `K` |
| `--linalg=exact` | PRS-CS's own LAPACK/BLAS calls: output identical by construction, ~1.7× slower than the default (section 7) |
| `--count_kept=TRUE` | divide posterior means by the number of samples actually kept (section 8) |
| `--svd_fallback=FALSE` | stop where PRS-CS stops with "SVD did not converge" (section 8) |
| `--stream=c\|numpy` | where normal/gamma variates are drawn (default: automatic, section 5.1) |

`python tests/selfcheck.py` builds a small synthetic LD panel, `.bim` and summary
statistics and compares every stage with the reference implementation's own code
(32 checks, 34 where the kernel's generators are bit-identical to NumPy's; no external data).

**From Python, without files** (`falconer.prscs`): for callers that already hold the LD
blocks and marginal effects as arrays, such as a simulator. The same sampler, the same
numbers for the same seed, and BLAS limited to one thread only while the kernel runs (the
caller's limits are restored afterwards):

```python
from falconer import prscs
with prscs.ld_from_blocks(blocks) as ld:                  # reusable across traits and replicates
    bm = prscs.standardized_marginal(beta=beta, se=se, n=N)   # beta/se/sqrt(N)
    res = prscs.fit(ld, bm, N, seed=1, maf=panel_freq)    # res.beta_std, res.beta_per_allele, res.phi_est, res.sigma_est
```

The blocks must be in the effects' SNP order and allele orientation; the module docstring
lists every convention. Tests: `python tests/api/test_prscs_api.py`.

---

## 4. Where PRS-CS spends its time

`bench/profile_ref.py` runs PRS-CS's statements under timers (chromosome 22, 17,278
SNPs in 24 LD blocks of median size 741; per iteration):

| step | PRS-CS statement | time | share |
|---|---|---|---|
| shrinkage update | `for jj in range(p): psi[jj] = gigrnd.gigrnd(...)` (Python rejection sampler, 23 µs per SNP) | 0.391 s | 47% |
| Cholesky | `linalg.cholesky(dinvt)` (LAPACK `dpotrf` plus SciPy's finite check, Fortran-order copy and zeroing of the other triangle) | 0.294 s | 35% |
| building the matrix | `ld_blk[kk] + np.diag(1.0/psi[...])` (two fresh m × m arrays per block) | 0.056 s | 7% |
| Python `sum()` | `sum(beta*beta_mrg)`, `sum(beta**2/psi)`, `sum(delta)` | 0.047 s | 6% |
| triangular solves | `linalg.solve_triangular` × 2 (each re-validates the factor) | 0.037 s | 4% |
| quadratic form | `np.dot(np.dot(beta.T, dinvt), beta)` | 0.014 s | 2% |
| **one iteration** | | **0.838 s** | |

and before the first iteration: 8.4 s to read the summary statistics (twice) for one
chromosome, 13.6 s for the LD blocks (mostly the SVD-based projection). (The split
between the Python loop and the Cholesky varies with the node: 40%/40% in another run.)

The same iteration in `falconer prscs` on one thread (same job, `results/profile_fast_chr22*.txt`):

| | block update | everything else (σ², δ, ψ, φ, random variates) | one iteration |
|---|---|---|---|
| default | 0.155 s | 0.010 s | **0.165 s** |
| `--linalg=exact` | 0.290 s (~90% inside `dpotrf`) | 0.010 s | **0.300 s** |

The whole shrinkage update costs 0.4 µs per SNP instead of 23.

`dpotrf` itself is not fast at these sizes: OpenBLAS's implementation recurses down to
32 × 32 blocks and reaches 15 GFlop/s on a 741 × 741 matrix on this machine, where its
matrix multiplication reaches ~40 (`bench/chol_bench.py`). That matters for section 7.

---

## 5. What falconer prscs does instead

### 5.1 The random stream, continued in C

PRS-CS seeds NumPy's legacy global generator (`random.seed(seed)`, once per
chromosome) and then draws, per iteration: one standard normal per SNP
(`random.randn`), one gamma variate for σ², one per SNP for δ, three uniforms per
proposal of the rejection sampler, and two gammas for φ. `falconer prscs` takes the
generator's state from NumPy and continues it:

```c
/* fastprscs/_kernel.c: NumPy's mt19937_next_double and legacy_gauss */
static inline double rng_double(rng_t *s) {
    int32_t a = mt_next(s) >> 5, b = mt_next(s) >> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
}

static double rng_gauss(rng_t *s) {
    if (s->has_gauss) {                       /* the polar method yields pairs: second value cached */
        const double temp = s->gauss;
        s->has_gauss = 0;
        s->gauss = 0.0;
        return temp;
    } else {
        double f, x1, x2, r2;
        do {
            x1 = 2.0 * rng_double(s) - 1.0;
            x2 = 2.0 * rng_double(s) - 1.0;
            r2 = x1 * x1 + x2 * x2;
        } while (r2 >= 1.0 || r2 == 0.0);
        f = sqrt(-2.0 * m_log(r2) / r2);
        s->gauss = f * x1;
        s->has_gauss = 1;
        return f * x2;
    }
}
```

(`rng_std_gamma` is NumPy's `legacy_standard_gamma`, Marsaglia–Tsang with the same
squeeze test.) Whether such a copy is bit-identical depends on how NumPy itself was
compiled: the official x86-64 wheels use plain IEEE arithmetic, but builds that allow
fused multiply-adds (Apple Silicon, some conda builds) round `x1*x1 + x2*x2`
differently. So `kernel.check()` draws ~55,000 uniforms, normals and gammas of several
shapes from a seeded `RandomState` and from the kernel and compares them, state
included, at start-up:

```python
for what, shape, n in plan:                      # fastprscs/kernel.py
    ref = (rs.random_sample(n) if what == 0 else rs.standard_normal(n) if what == 1
           else rs.standard_gamma(shape, n))
    L.fp_rng_fill(ctypes.byref(s), what, shape, n, dptr(out))
    ok = ok and bool(np.array_equal(ref, out))
```

If the check fails, the sampler runs in `--stream=numpy` mode: NumPy draws the normals
and gammas of each iteration (the number of draws does not depend on the state of the
chain, so they can be drawn in bulk in the original order), and the kernel only
continues the state for the uniforms of the rejection sampler. Both modes give
PRS-CS's stream; the test suite checks that they give identical files.

### 5.2 The GIG rejection sampler, with the C library's own functions

`gigrnd.py` is Devroye's (2014) sampler written with `math.exp`, `math.cosh`, … which
are the C library's functions. The port keeps every expression's association and calls
the same functions with the same arguments. Two things a C compiler would otherwise do
are prevented, because they change the last bit: evaluating `cosh(1.0)` at compile
time (correctly rounded, which the C library's result need not be), and rewriting
`pow(x, 2.0)` as `x*x`:

```c
/* Calls go through volatile pointers so that the compiler can neither evaluate them at
 * compile time nor rewrite them, and uses exactly what CPython's math module uses. */
static double (*volatile m_exp)(double) = exp;
static double (*volatile m_cosh)(double) = cosh;
static double (*volatile m_pow)(double, double) = pow;
...
    const double omega = sqrt(a * b);
    const double alpha = sqrt(m_pow(omega, two) + g->lam2) - lam;
    ...
    for (;;) {
        const double U = rng_double(s);
        const double V = rng_double(s);
        const double W = rng_double(s);
        if (U < c1) rnd = -sd + q * V;
        else if (U < c2) rnd = td - r * m_log(V);
        else rnd = -sd + p * m_log(V);

        double gv;
        if (rnd >= -sd && rnd <= td) gv = 1.0;
        else if (rnd > td) gv = m_exp(-eta - zeta * (rnd - t));
        else gv = m_exp(-theta + xi * (rnd + sv));
        ernd = m_exp(rnd);
        if (W * gv <= m_exp(-alpha * (m_cosh(rnd) - 1.0) - lam * (ernd - rnd - 1.0))) break;
    }
```

The file is compiled with `-ffp-contract=off` and without `-ffast-math` or `-march`.
Work that cannot change a value is skipped: `exp(t)` is evaluated once instead of
twice, `cosh(±1)`, `exp(±1)` are computed once per chain (at run time), and of the two
envelope terms `f1`, `f2` only the one that is used is evaluated. One draw costs
~0.4 µs instead of ~20 µs. The test suite compares 30,000 draws over 18 orders of
magnitude of the parameters, and the stream position afterwards, with `gigrnd.py`.

Only the rejection loop consumes random numbers. Everything before it (`alpha`, `t`,
`s`, `eta`, `zeta`, `theta`, `xi`, the mixture weights, and the two factors of the
back-transformation: more than half of the cost) depends on the SNP's `(delta, beta)`
alone, so the kernel computes these *set-ups* for all SNPs on all threads
(`gig_setup`), and then runs the loops in SNP order on one thread (`gig_sample`).

### 5.3 The block update with `--linalg=exact`: the same LAPACK calls without the copies

The block update exists in two forms. The default factorises with the blocked routine
of section 7. `--linalg=exact`, described here, is the form whose output is PRS-CS's by
construction; the default differs from it only in how the same matrix is factorised and
how the quadratic form is obtained.

```c
/* PRS-CS:   dinvt = ld_blk[kk] + np.diag(1.0/psi[idx_blk].T[0])
 *           dinvt_chol = linalg.cholesky(dinvt)                                  # dpotrf('U')
 *           beta_tmp = linalg.solve_triangular(dinvt_chol, beta_mrg[idx_blk], trans='T') \
 *                      + np.sqrt(sigma/n)*random.randn(len(idx_blk),1)           # dtrtrs('U','T')
 *           beta[idx_blk] = linalg.solve_triangular(dinvt_chol, beta_tmp, trans='N')   # dtrtrs('U','N')
 *           quad += np.dot(np.dot(beta[idx_blk].T, dinvt), beta[idx_blk])        # dgemv, ddot
 */
    for (int64_t j = 0; j < m; j++) F[j + j * m] = d0[j] + 1.0 / psi[j];   /* do_block(), error checks omitted */
    L_potrf(&U, &mi, F, &mi, &info);
    memcpy(t, bm, (size_t)m * sizeof(double));
    L_trtrs(&U, &T, &N, &mi, &one, F, &mi, t, &mi, &info);
    for (int64_t i = 0; i < m; i++) t[i] = t[i] + sc * z[i];
    L_trtrs(&U, &N, &N, &mi, &one, F, &mi, t, &mi, &info);
```

`L_potrf` and `L_trtrs` are not our code and not a library we link against: they are
the function pointers SciPy exports for its own LAPACK
(`scipy.linalg.cython_lapack.__pyx_capi__`), i.e. the routines `linalg.cholesky` and
`solve_triangular` end up in, and `dgemv`/`ddot` are looked up in the library that
NumPy's `np.dot` is linked to (they are different copies of OpenBLAS in the official
wheels):

```python
potrf = _capsule_ptr(cython_lapack.__pyx_capi__['dpotrf'])     # fastprscs/kernel.py (condensed)
trtrs = _capsule_ptr(cython_lapack.__pyx_capi__['dtrtrs'])
lib = ctypes.CDLL(numpy._core._multiarray_umath.__file__)       # dlsym searches its dependencies
gemv, dot = lib.scipy_cblas_dgemv64_, lib.scipy_cblas_ddot64_   # or cblas_dgemv, ... (seven spellings tried)
```

So the factor is the reference's factor to the last bit, provided the routine sees the
same numbers. Three details were needed for that:

* **Which triangle.** SciPy copies the C-ordered `dinvt` into Fortran order and
  `dpotrf('U')` reads its upper triangle. PRS-CS's LD blocks are *not* bit-symmetric
  (they are averaged with an SVD reconstruction, section 5.5), so the work matrix is
  filled from the transposed positions, in 32 × 32 tiles to stay in cache. Only the
  triangle is copied; the diagonal `D_jj + 1/ψ_j` is formed in place.
* **The quadratic form** `β'(D + Ψ⁻¹)β` needs the full matrix, in `np.dot`'s exact call
  (`cblas_dgemv(RowMajor, Trans)` then `cblas_ddot`). Instead of materialising
  `D + Ψ⁻¹`, the diagonal of the stored block is patched for the duration of the
  `dgemv` and restored (a per-block mutex makes this safe when several chains share the
  LD). `‖Uβ‖²` would give the same number mathematically in O(m), but not the same bits.
* **One BLAS thread.** OpenBLAS's threaded `dpotrf` is a different algorithm from its
  serial one. `falconer prscs` pins BLAS to one thread and parallelises over blocks itself.

`bench/blas_alignment.py` verifies the assumption underneath: these routines return
the same bits whatever the memory alignment of their arguments and whether or not
other threads are inside the library (PRS-CS allocates fresh arrays every iteration,
we reuse per-thread buffers).

Per block and iteration this leaves one triangle copy, `dpotrf`, two `dtrtrs`, one
`dgemv`: 97% of the kernel's time in this mode is inside those library calls, 85–90%
in `dpotrf`.

### 5.4 Threads: blocks within a chain, chains within a run

The normal variates of an iteration are consumed block by block in a fixed order and
their number does not depend on the chain's state, so they are drawn first; after that
the blocks are independent. Each block's quadratic form is stored and the sum is taken
in block order. Chains (one per chromosome × trait × φ) never interact. A pool of
threads therefore works through a queue of tasks, largest first: groups of blocks of
some chain, or chunks of 2,048 GIG set-ups of some chain. When the last task of a
chain's batch finishes, that thread runs the chain's next serial step (σ² and δ after
the blocks; the ψ rejection loops, φ, posterior accumulation and the next iteration's
normals after the set-ups) and queues the chain's next batch:

```c
if (P->qh != P->qt) {                                   /* worker(): fastprscs/_kernel.c */
    const item_t it = P->q[(P->qh++) % P->qcap];
    pthread_mutex_unlock(&P->mu);
    chain_t *c = P->chains[it.chain];
    run_task(c, it.task, &w);
    const int64_t left = __atomic_sub_fetch(&c->pending, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_lock(&P->mu);
    if (left == 0) {                                    /* this chain's serial phase is due */
        P->sq[(P->st++) % P->scap] = it.chain;
        pthread_cond_signal(&P->cv);
    }
    continue;
}
```

No arithmetic depends on which thread does what, so the output is the same for any
`--n_threads` (checked: 1, 2, 4, 8, 16 threads, and many chains in one pool).

Two things bound the speed-up of a *single* chromosome: a block's factorisation is one
task, so an iteration cannot be faster than its largest block (on chromosome 22 the
largest of 24 blocks, 1,197 SNPs, takes 11% of an iteration's block time, which caps
the useful thread count near 8; chromosome 1 with 133 blocks still gains at 16), and
the serial steps are ~1.5% of the single-thread time. With several chains in the pool
both limits disappear: other chains' tasks fill the gaps.

### 5.5 Inputs

*Parsing.* PRS-CS reads `snpinfo` and the `.bim` once per chromosome and the summary
statistics twice per chromosome, builds a set of 4 × (all SNPs in the file) allele
tuples, and locates each block's SNPs with `snp in list` (quadratic).
`fastprscs/parse.py` reads each file once per run, keeps only rows of the requested
chromosomes, and builds the intersection from the `.bim` side with dictionary lookups.
The matching rules are PRS-CS's, in its order (four allele orientations, no special
treatment of strand-ambiguous SNPs, positional columns, last duplicate wins);
`norm.ppf(p/2)` is evaluated as `scipy.special.ndtri` on the whole column, which is the
function `norm.ppf` calls. Alleles, flips, frequencies and standardised effects are
identical bit for bit for BETA/SE, BETA/P, OR/SE and OR/P files (test suite).

*LD blocks.* PRS-CS replaces every LD block by the average of itself and `V'SV` from
its SVD (which removes negative eigenvalues): an O(m³) step per block, 25–30 times the
cost of one Cholesky factorisation, done once. SciPy's SVD wrapper holds the
interpreter lock, so Python threads cannot share this work; the kernel does it on its
own threads with the same LAPACK routine (`dgesdd`, with the workspace size SciPy
requests) and the same BLAS call NumPy's `np.dot` makes:

```c
/* PRS-CS:   _, s, v = linalg.svd(ld_blk[blk])
 *           h = np.dot(v.T, np.dot(np.diag(s), v));  ld_blk[blk] = (ld_blk[blk]+h)/2      */
L_gesdd(&jobz, &mi, &mi, a, &mi, sv, u, &mi, vt, &mi, work, &lw, iwork, &info);
for (int64_t i = 0; i < m; i++)                      /* s[:, None] * v, C-ordered */
    for (int64_t j = 0; j < m; j++) a[i * m + j] = sv[i] * vt[i + j * m];
((gemm_c64_fn)L_gemm)(101, 111, 111, m, m, m, 1.0, vt, m, a, m, 0.0, u, m);     /* np.dot(v.T, .) */
for (size_t i = 0; i < mm; i++) ld[i] = (ld[i] + u[i]) / 2;
```

The blocks are bit-identical to `parse_ldblk`'s (checked on both panels,
`bench/compare_ld.py`). One change does not alter a value: PRS-CS forms
`np.dot(np.diag(s), v)`, a dense m³ matrix product whose terms are all exact zeros
except one; scaling the rows gives the same numbers. (The scaled matrix has to be
C-ordered like `np.dot`'s result: for a Fortran-ordered operand NumPy passes a
transposition flag to `dgemm`, and OpenBLAS's small-matrix kernels then round
differently. This was the one place where "same values, different memory layout"
changed the last bit.) Blocks are replaced in place, raw blocks are read and released
one at a time, and the SVD's temporaries are capped at twice the size of the finished
LD (at one thread: one block's worth), instead of holding the chromosome's raw and
processed blocks together.

---

## 6. Many traits, many values of φ, many chromosomes

Different traits and different φ have different shrinkage values ψ in every iteration,
so their Cholesky factors share nothing: there is no algebraic saving across chains,
and we did not find one that keeps the estimator (a factorisation of `D + Ψ⁻¹` cannot
be updated cheaply when all of Ψ changes). What a joint run does share:

* the inputs are read once, and the LD blocks are read and SVD-projected once per
  distinct set of matched SNPs (traits with the same SNPs, and all φ values of a trait,
  use the same blocks in memory);
* one thread pool for all chains, which removes the single-chain limits of section 5.4
  and the idle cores of a per-chromosome job array (chromosomes of similar size are
  grouped into batches of `--chrom_batch`).

Each chain is seeded exactly as a separate PRS-CS run would be, so a joint run writes
the files that the separate runs write (checked for 18 chains and for whole genomes,
section 2). In the benchmark, 6 traits × 3 values of φ on chromosome 22 took 227 s on
16 threads against 14,293 s for the 18 PRS-CS runs, and scaled from 8 to 16 threads
(425 → 227 s) where chromosome 22 alone does not.

---

## 7. The default block update: a faster Cholesky

With everything else removed, the run time *is* LAPACK's `dpotrf`, and the copy of
OpenBLAS that SciPy ships factors a 741 × 741 matrix at 15 GFlop/s. A right-looking
blocked factorisation that spends the same flops in large `dsyrk`/`dtrsm` calls of the
same library reaches 28:

```c
for (int k = 0; k < m; k += nb) {                         /* chol_lower(): nb = 64, LAPACK's default */
    int kb = m - k < nb + nb / 2 ? m - k : nb;
    double *Akk = A + k + (size_t)k * m;
    L_potrf(&Lo, &kb, Akk, &m, &info);                    /* diagonal block */
    int r = m - k - kb;
    if (r <= 0) break;
    double *P = Akk + kb, *Tr = A + (k + kb) + (size_t)(k + kb) * m;
    L_trsm(&R, &Lo, &T, &N, &r, &kb, &one, Akk, &m, P, &m);          /* panel below it */
    L_syrk(&Lo, &N, &r, &kb, &mone, P, &m, &one, Tr, &m);            /* rank-k update of the rest */
}
```

This is what `falconer prscs` does by default (`--linalg=fast`): the lower factor `L = U'`
of the same matrix, so the two triangular solves are `L x = b` and `L' x = t`, and the
quadratic form is `‖Uβ‖²`, O(m) instead of a matrix product. It is the same update in
exact arithmetic, with the same random numbers, but individual floating-point
operations round differently (relative differences of ~10⁻¹⁶ per operation).

What that does to the output, measured: **nothing, in every run we made.** All
311 output files written in the default mode (both whole-genome traits on
both panels at 1 and 8 threads and in one process, five more traits, the option
combinations, the 18-chain runs, the thread-scaling batch: 17.7 million
printed values) are byte-identical to PRS-CS's. The sampler turns out to be numerically
stable in this sense: perturbations in the 16th digit do not grow, and none of ~10¹⁰
accept/reject decisions of the rejection samplers fell the other way. The same is true
of PRS-CS itself when OpenBLAS is given 4 or 8 threads, which also changes the rounding
of its Cholesky factors.

It is an observation, not a guarantee. If one accept/reject comparison ever lands
within rounding error of its threshold, the chain continues with a different random
number for every later draw and ends as a different, equally valid realisation of the
same Markov chain (as different as another seed: correlation 0.82–0.85 on chromosome
22). **`--linalg=exact`** removes that possibility: it performs the block update with
PRS-CS's own LAPACK/BLAS calls (section 5.3), so the output is PRS-CS's by
construction, for about 1.7 times the run time. Use it when the output *must* be
PRS-CS's digits (for instance to reproduce a published score exactly); the default is
for every other case.

`bench/chol_bench.py` (GFlop/s, one thread, this machine):

| block size | `dpotrf('U')` (PRS-CS, `--linalg=exact`) | `dpotrf('L')` | blocked, nb = 64 (default) |
|---|---|---|---|
| 200 | 6.9 | 12.9 | 12.8 |
| 400 | 11.2 | 19.2 | 20.3 |
| 741 | 15.6 | 22.1 | 27.6 |
| 1,197 | 19.2 | 23.7 | 32.5 |
| 2,000 | 24.1 | 29.1 | 38.8 |
| 3,000 | 29.8 | 34.0 | 37.9 |

---

## 8. Problems found in the reference implementation

* **PRS-CS does not run on NumPy ≥ 2.5.** `gigrnd.gigrnd` and the output formatting
  convert 1-element arrays with `float()`, deprecated since NumPy 1.25 and now an
  error (`TypeError: only 0-dimensional arrays can be converted to Python scalars`).
  `bench/prscs_numpy25.patch` (four `.item()` calls, no numerical change) restores it;
  the benchmarks used NumPy 2.3.4, where the unpatched code still runs.
  `falconer prscs` is unaffected.
* **"SVD did not converge".** The SVD of the LD-block projection uses LAPACK's
  divide-and-conquer driver (`gesdd`), which fails on some of these rank-deficient
  matrices; PRS-CS then stops. It happened for the prostate-cancer trait on chromosome 7
  with panel (b) of section 9 (one block; not with the official panel, and not for the
  simulated traits, whose SNP sets differ slightly).
  `falconer prscs` reproduces the same failure in the same call, and by default recovers by
  repeating that block's SVD with `gesvd` (with a warning; `--svd_fallback=FALSE` stops
  like PRS-CS).
* **The posterior mean is divided by the wrong count for some `--thin`.** PRS-CS divides
  by `n_pst = int((n_iter-n_burnin)/thin)` but keeps the iterations `itr > n_burnin`
  with `itr % thin == 0`, which can be one more: `--n_iter=1000 --n_burnin=500 --thin=3`
  keeps 167 samples and divides by 166 (all effect sizes 0.6% too large), and with
  `--write_pst=TRUE` the same settings end in an `IndexError` after the whole chain has
  run. The defaults (1000/500/5) are not affected. `falconer prscs` reproduces the scaling
  (and raises the same error) by default; `--count_kept=TRUE` divides by, and stores,
  the number of samples actually kept.
* **What `--seed` does and does not pin down** (not a defect, but worth knowing). The
  digits depend on the BLAS code path, which is chosen by CPU type and thread count. In
  our runs this never showed: PRS-CS with 4 or 8 BLAS threads wrote the same files as
  with one, and so did `falconer prscs`'s differently rounded default mode (section 7). Different
  seeds, on the other hand, give substantially different weights with the default 1,000
  iterations: for chromosome 22 of trait t1 the per-SNP posterior means of three seeds
  correlate 0.82–0.85 with each other.
* Smaller things: `--ref_dir` with a trailing `/` crashes (the panel type is read from
  the directory's base name; accepted here); `--a` is printed with `%d` in the output
  file name, so `--a=1.5` and `--a=1` write to the same file (kept, for compatibility);
  SNPs are paired with LD rows by position, so a `snpinfo` whose order differs from the
  HDF5 blocks would silently misalign (we warn); a SNP present in `snpinfo` but in no
  block ends in a division by zero (we stop with a message).

---

## 9. Benchmark data

* **LD panels.** (a) The official `ldblk_1kg_eur` panel (1,117,425 HapMap3 SNPs, 503
  1000 Genomes EUR samples). (b) A panel built with `sim/build_ldref.py` in the same
  format from the 489-sample 1000 Genomes EUR HapMap3 genotypes distributed with
  FUSION, following PRS-CS's recipe (MAF > 1%, strand-ambiguous SNPs removed,
  Berisa–Pickrell EUR blocks from ldetect, `data/ldetect_EUR_fourier_ls-all.bed`):
  1,176,932 SNPs, 8.8 GB. Panel (b) was built before the official download was
  available on the benchmark cluster and carries the larger part of the benchmarks; the
  two have the same block structure (chromosome 22: 24 blocks of 262–1,146 SNPs in (a),
  287–1,197 in (b)), and the real trait was run genome-wide on both.
* **Simulated traits** (`sim/simulate_sumstats.py`): marginal effects with the panel's
  LD across each whole chromosome (`X'(Xb)/n + X'e/√(nN)`), sparse frequency-dependent
  architectures:

  | trait | h² | GWAS N | causal SNPs | file layout | SNPs missing |
  |---|---|---|---|---|---|
  | t1 | 0.5 | 100,000 | 1% | BETA, SE | – |
  | t2 | 0.2 | 50,000 | 10% | BETA, P | – |
  | t3 | 0.1 | 20,000 | 0.1% | OR, SE | – |
  | t4 | 0.5 | 500,000 | 0.1% | BETA, SE | 3% |
  | t5 | 0.3 | 200,000 | 100% | OR, P | 3% |
  | t6 | 0.05 | 10,000 | 1% | BETA, P | 10% |

  30% of the SNPs of every file have A1/A2 swapped relative to the `.bim`.
* **Real trait**: prostate cancer (Schumacher et al. 2018; N = 140,254), LDSC-munged
  summary statistics converted with `sim/ldsc_to_prscs.py`.

---

## 10. Assumptions and limits

* **What "identical" rests on.** With `--linalg=exact` the output is PRS-CS's by
  construction, where PRS-CS is run with the same NumPy/SciPy on the same kind of CPU
  with one BLAS thread (the digits of PRS-CS itself depend on the BLAS kernels, which
  OpenBLAS selects by CPU type; with 4 or 8 BLAS threads PRS-CS wrote the same files
  as with one in our runs). In the default mode identity is empirical (section 7):
  every file we compared, no proof. In both modes the start-up check reports when it
  cannot bind `np.dot`'s BLAS or reproduce NumPy's generators; in the first case
  `--linalg=exact` agrees to rounding only.
* The exact stream needs NumPy's legacy `RandomState` algorithms, which NumPy has
  frozen. Where NumPy is compiled with fused multiply-adds (Apple Silicon), the normal
  and gamma variates are drawn by NumPy itself (`--stream=numpy`): same output (the
  test suite compares it with PRS-CS's code on such a machine), but the chains then run
  one after another and each iteration is driven from Python, which scales worse with
  threads than the pool (about 2× on 8 threads for chromosome 22). All benchmarks here
  used the kernel's own stream.
* One BLAS thread is enforced (environment variables in the CLI; `threadpoolctl` or
  the library's own call when used as a module).
* Memory: the processed LD of the chromosomes being sampled (8 bytes per SNP pair
  within a block, as in PRS-CS), plus one work matrix of the largest block per thread.
  A whole-genome run in one process holds `--chrom_batch` chromosomes at a time.
* The number of threads one chromosome can use is limited by its largest LD block,
  which is a single task (section 5.4); many chains in one process are not.
* Without `--seed`, PRS-CS continues one random stream across chromosomes; `falconer prscs`
  seeds each chain from the operating system. With `--seed` both restart the stream on
  every chromosome.
* PRS-CSx (the multi-population sampler) is not implemented. Its block update and
  GIG step are the ones implemented here (with population-specific LD and a shared ψ);
  its different order of random draws would need its own driver.
* Uses POSIX threads (Linux, macOS); Windows is untested.

### Speed-ups that were deliberately *not* used

| idea | why not |
|---|---|
| A hand-written or vendor-specific Cholesky kernel (AVX-512 intrinsics, MKL) instead of the installed BLAS's `dsyrk`/`dtrsm` | Would tie the speed to one CPU family or library; the blocked routine uses whatever BLAS SciPy has and its block size is LAPACK's generic 64. |
| Low-rank structure of the LD blocks: with a 1000 Genomes panel (≈500 samples) every block larger than the panel has rank < 503, and a "diagonal + low rank" factorisation costs O(m r²) instead of O(m³/3) | Only helps blocks much larger than the reference sample size and does nothing for the UK Biobank panels. Not broadly applicable. |
| Single-precision or mixed-precision factorisation | Twice the throughput, but perturbs the chain at 10⁻⁷, nine orders of magnitude more than the default's rounding differences; the printed digits would change and chains would soon take different accept/reject decisions. |
| Skipping the SVD projection for blocks that are already positive semidefinite | Saves the start-up SVD (3% of a default run), but changes the LD matrices in the last bits and with them the output. |
| Vectorised (SIMD) `exp`/`cosh` for the rejection sampler, or a faster uniform generator | Vector math libraries differ from the scalar C library in the last bit; the stream must be NumPy's MT19937. |
| Parallelising the ψ update by giving each thread its own stream | Changes which random numbers each SNP sees: a different chain. |
| Fewer iterations, thinning, or early stopping tuned to the trait | Changes the estimator; convergence depends on N, h² and polygenicity. |
| Caching the SVD-projected LD blocks on disk | Would save the start-up of repeated runs with the same SNP set (2–3% of a default run) at the cost of a second multi-GB copy of the panel; within a run the blocks are already shared. |
| Tuning the Cholesky block size, thread grouping or batch size to the benchmark machine | The constants are generic (LAPACK's block size 64; tasks grouped to ≥ ~0.1 ms). |

---

## 11. Related software

Run times in this table are the figures each source reports, on its own hardware and
thread counts; they are not comparable across rows, and only the last column is ours.

| software | relation to PRS-CS | reported cost | benchmarked here? |
|---|---|---|---|
| [PRS-CS](https://github.com/getian107/PRScs) (Python) | the reference | README: no figure, "can be time-consuming"; ~35 min for chromosome 22 with 5 φ values ([Pain et al. 2021](https://journals.plos.org/plosgenetics/article?id=10.1371/journal.pgen.1009021)); 1.6–2.8 h genome-wide on 22 × 3 threads ([SDPR paper](https://journals.plos.org/plosgenetics/article?id=10.1371/journal.pgen.1009697), Table 2). Issues [#6](https://github.com/getian107/PRScs/issues/6), [#26](https://github.com/getian107/PRScs/issues/26): BLAS oversubscription makes parallel chromosomes 4–5× slower, which is why the README says to set `MKL_NUM_THREADS` etc. | yes (baseline) |
| [PolygenicRiskScores.jl](https://github.com/fauconab/PolygenicRiskScores.jl) ("PRS.jl", [Faucon et al. 2022](https://www.life-science-alliance.org/content/5/12/e202201382)) | the only other faster port of the same estimator we found: a Julia translation. Statistically equivalent, not output-identical (reported median squared difference of weights ~3 × 10⁻¹¹); no PRS-CSx | 5.5× faster than PRS-CS on average (3.8–6.4×) | no: needs the Julia runtime, which we did not install on the benchmark cluster. Its self-reported factor is close to our one-thread factor (4.3×, or 2.5× with `--linalg=exact`) |
| [PRS-CSx](https://github.com/getian107/PRScsx) | same sampler coupled across populations, same authors | 14.2 h per training set at 1M SNPs on 4 cores ([SBayesRC paper](https://www.nature.com/articles/s41588-024-01704-y), Table 1) | no (not implemented, section 10) |
| GenoPred, FinnGen CS-PRS pipeline and other pipelines | wrappers that call the original code | – | – |
| [LDpred2](https://privefl.github.io/bigsnpr/articles/LDpred2.html) (bigsnpr, R/C++) | different estimator (spike-and-slab Gibbs on a sparse LD matrix) | chromosome 22, one core: ~50 min vs ~35 min for PRS-CS (Pain et al.); 3.5–5.5 h genome-wide on 10 threads (SDPR paper) | partly (`bench/competitors/ldpred2_chr.R`, chromosome 22, trait t1, LD from the same 489 genotypes): LD matrix 7 s on 8 cores, LDpred2-inf 0.9 s. **LDpred2-auto did not produce estimates**: all 30 chains diverged on this input, so we report no time for it |
| lassosum / lassosum2 | different (penalised regression) | ~30 s for chromosome 22 (Pain et al.) | lassosum2 (bigsnpr), default grid, same LD matrix: 16 s on 8 cores for chromosome 22. Accuracy not evaluated |
| [SBayesR / SBayesRC](https://gctbhub.cloud.edu.au/software/gctb/) (GCTB, C++) | different (normal-mixture prior; SBayesRC adds annotations and low-rank LD) | SBayesR 0.5 h and 27 GB, SBayesRC 0.8 h and 4.8 GB at 1M SNPs on 4 cores (SBayesRC paper, Table 1) | no: needs the GCTB binary and its own LD matrices (5.6–22 GB) |
| [SDPR](https://github.com/eldronzhou/SDPR) (C++) | different (Dirichlet-process prior, MCMC) | ~10× faster than PRS-CS at the same threading (its Table 2) | no (binary + its own LD format) |
| [VIPRS](https://github.com/shz9/viprs) | different (variational spike-and-slab) | v0.1: under a minute and 0.8 GB for 1.1M SNPs on 8 threads ([Zabad et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12256920/)) | no |
| [PRS-Bridge](https://github.com/YuzhengDun1999/PRSBridge) | different (bridge prior) | 3.7× faster than PRS-CS per tuning setting on chromosome 22 ([Dun et al.](https://arxiv.org/abs/2401.15014)) | no |
| DBSLMM, MegaPRS (LDAK) | different (analytic / variational) | minutes genome-wide | no |

What this says about where a faster PRS-CS sits: variational and analytic methods
(VIPRS, MegaPRS, lassosum, DBSLMM) are one to two orders of magnitude cheaper than any
Gibbs sampler over dense LD blocks, and SBayesRC's low-rank LD is the structural idea
that would make such a sampler cheap. Those are different estimators with different
weights. `falconer prscs` is for the case where the PRS-CS weights themselves are wanted
(an established pipeline, a published score to be reproduced, a comparison in which
PRS-CS is one arm): it removes the cost that is not intrinsic to PRS-CS's algorithm
and keeps the output.

We found no C/C++, Rust, numba, GPU or JAX port of PRS-CS. Search and sources as of
November 2026; figures we could not trace to a table or figure are omitted.

---

## 12. Layout and reproduction

```
falconer prscs                     command-line tool (PRScs.py's options)
fastprscs/_kernel.c              the sampler: MT19937 + NumPy's legacy generators, GIG sampler,
                                 block update, thread pool (one C file, no link-time dependencies)
fastprscs/kernel.py              compiles/loads the kernel, hands over SciPy's LAPACK and NumPy's
                                 BLAS entry points, start-up bit-identity checks
fastprscs/parse.py               snpinfo / .bim / summary statistics (parse_genet.py's rules)
fastprscs/mcmc.py                LD blocks (read, flip, SVD projection), chains, output files
sim/build_ldref.py               LD panel in PRS-CS's format from PLINK files + LD block definitions
sim/simulate_sumstats.py         GWAS summary statistics with real LD, six architectures
sim/ldsc_to_prscs.py             LDSC-munged statistics -> PRS-CS layout
bench/profile_ref.py, profile_fast.py    where the time goes
bench/chol_bench.py              Cholesky throughput (dpotrf vs blocked)
bench/blas_alignment.py          are BLAS/LAPACK results alignment- and thread-independent?
bench/compare.py                 output comparison (byte identity, largest differences)
bench/compare_ld.py              processed LD blocks vs parse_genet.parse_ldblk on real data
bench/competitors/ldpred2_chr.R  LDpred2 / lassosum2 timing on the same chromosome
bench/timeit.py                  wall / CPU / peak-RSS logger used for every timing
bench/cluster/*.sh               the SLURM job scripts that produced results/
bench/summarize.py [--readme]    results/timings.tsv -> the timing tables of section 2
bench/summarize_compare.py [--readme]   results/compare.txt -> the equivalence table of section 2
bench/prscs_numpy25.patch        makes the reference run on NumPy >= 2.5 (no numerical change)
results/timings.tsv              every timed run: PRScs.py, and falconer prscs as committed here
results/timings_dev.tsv          falconer prscs runs of earlier development snapshots (not used in the tables)
results/compare.txt, compare_ld.txt     output and LD-block comparisons with PRS-CS
results/profile_ref_chr22.txt, profile_fast_chr22.txt (default), profile_fast_chr22_exact.txt,
        chol_bench.txt, blas_alignment.txt, selfcheck_cluster.txt, competitors_ldpred2_chr22.txt
tests/selfcheck.py               self-contained test (32-34 checks); tests/prscs_ref = PRS-CS's own
                                 modules (MIT licence) used as the oracle
```

To reproduce on a SLURM cluster: copy `bench/cluster/env.example.sh` to `$ROOT/env.sh`,
`bench/cluster/sync.sh`, then `ldref.sh` (or download the official panel), `sim.sh`,
`submit_ref.sh` (sections `main`, `chr22`, `extra`, `scal`, `official`) and
`submit_fast.sh` (`main`, `chr22`, `fla`, `fla2`, `multi`, `wg`, `scal`, `official`),
`profile.sh`, `compare_all.sh > results/compare.txt`, and
`python bench/summarize.py results --readme README.md`,
`python bench/summarize_compare.py --readme README.md`.

Software versions of the benchmark: Python 3.12.12, NumPy 2.3.4 (OpenBLAS 0.3.30),
SciPy 1.16.2 (OpenBLAS 0.3.29), h5py 3.16.0, GCC 13.3, PRS-CS @ fbc9ec0.
