# falconer — fast SuSiE fine-mapping and colocalization, for one trait or many

`falconer` is the suite's fine-mapping tool: faster, lower-memory implementations of

| method | reference implementation | here |
|---|---|---|
| SuSiE fine-mapping | `susieR` 2.0.0: `susie()`, `susie_ss()`, `susie_rss()` | same model, defaults and outputs |
| SuSiE colocalization | `coloc` 6.0.3: `runsusie()`, `coloc.susie()`, `coloc.bf_bf()` | same outputs, plus all pairs of many traits in one pass |

There is **one implementation with two front ends**:

| | what | for |
|---|---|---|
| `falconer/_susie.c`, `_vexp.h` | the C core (plain C, no R or Python headers): IBSS iterations, single-effect regression, credible-set purity | — |
| `falconer/susie.py`, `falconer/coloc.py` | **Python** front end (ctypes): `susie`, `susie_ss`, `susie_rss`, `get_cs`, `get_pip`; `coloc.abf`, `coloc.bf_bf`, `coloc.susie`, `coloc.susie_multi` | the rest of the suite (`falconer twas focus --finemap susie`, `falconer twas assoc --coloc_P`) and Python users |
| `finemap/finemap.py` | **command line**: summary statistics + PLINK reference panel -> credible sets, PIPs and colocalization for many loci and many traits | pipelines |
| `finemap/rpkg/` | **R package** (thin: argument handling in R, the same C core compiled through `src/glue.c`): drop-in `susie()`, `susie_rss()`, `runsusie()`, `coloc.susie()` ... | R users; a fit has the fields of a susieR fit, so `coloc`, susieR's plotting and downstream code use it unchanged |

The Python front end is checked against the R package, susieR and coloc
(`tests/check_finemap_vs_R.sh`: identical credible sets; PIPs within 2e-7 of susieR).
ColocBoost, which an earlier version of this package accelerated by patching the installed
`colocboost` R package, is no longer part of the suite (see the git history).

**Results in brief** (Intel Xeon Gold 6230, R 4.5.1 + OpenBLAS; real 1000 Genomes LD;
details in [Benchmarks](#benchmarks); measured through the R package unless stated):

* **SuSiE**: 9–21x faster than susieR 2.0.0 on one thread and 11–56x on eight, for
  1,000–20,000 variants (e.g. 20,000 variants: 66 s -> 3.1 s per fit on one thread,
  38 s -> 0.68 s on eight). Fitting the traits of a locus together adds another 1.2–3.5x:
  100 traits x 5,000 variants take 7.4 s on eight threads, against an estimated 14 min for
  susieR (112x). Peak memory at 20,000 variants: 14.8 GB -> 6.4 GB (the benchmark's own two
  copies of the 3.2 GB LD matrix; falconer adds megabytes).
* **Same answers**: in all 944 compared fits the iteration counts are identical, the
  credible sets are identical (892) or differ only by exchanging variants that are in
  perfect LD with each other (52), and PIPs agree to 1.9e-8 or better.
* **coloc + SuSiE**, all 28 trait pairs of 8 traits per locus: 8–17x as a drop-in,
  23–65x with the batched functions; posterior probabilities agree to 2.5e-9.
* **Python front end**: the same fits as the R package at the same or lower cost (5,000
  variants, one thread: susieR 4.8 s, R package 0.31 s, Python 0.31 s per fit; 0.25 s per
  trait with the traits of a locus in one call; 0.084 s with the reference genotypes as a
  factor of the LD matrix; 0.061 s per trait batched on eight threads). In all 144 fits the
  iteration counts and number of credible sets equal the R package's, and PIPs are within
  3.5e-9 of susieR ([results/python_frontend.md](results/python_frontend.md)).

Everything below was measured on real 1000 Genomes LD; the code has no constants tuned
to the simulations (see [Assumptions](#assumptions-and-scope)).

---------------------------------------------------------------------------------------

## The idea, without the algebra

**Fine-mapping (SuSiE).** SuSiE explains the association signal at a locus as a sum of
up to `L` (default 10) single causal effects. It cycles through the effects; for each
one it asks "given all the other effects, which variant is this one, and how big is it?".
To answer, it needs the association statistics *with the other effects removed*, and
removing an effect means multiplying the LD matrix (all pairs of variants) by a vector.
For 5,000 variants that product touches 25 million numbers, and it dominates the run
time.

The reference implementation does this product far more often than necessary:

* it multiplies once to *remove* an effect and again to *put it back* — with the same
  numbers it used the last time round;
* to measure progress (the "ELBO") after each cycle, it multiplies again for every
  effect;
* it does all of this even for effects that turned out to be nothing. Most loci have 1–3
  real signals, so 7–9 of the 10 effects are "nothing", and their vector is all zeros.

`falconer` keeps the result of each product, so an effect is removed by subtraction, the
progress measure needs no products at all, and an effect that is zero costs no product.
With 10 effects, susieR performs 31 full passes over the LD matrix per cycle; falconer
performs one per *non-null* effect — typically 1 to 3.

The second cost is choosing how big each effect could be (its prior variance), which
susieR does with a numerical search that evaluates a sum over all variants ~40 times per
effect, in interpreted R. falconer runs the *same* search (so it lands on the same value)
in compiled, vectorised code.

Third, falconer never copies or rescales the LD matrix (susieR makes several copies), and
when many traits are analysed at the same locus — molecular QTLs, many GWAS, all the
inputs of a colocalization — it advances all of them together, reading the LD matrix once
for all traits instead of once per trait.

**Colocalization (coloc + SuSiE).** After fine-mapping two traits, every credible set of
one is compared with every credible set of the other. The comparison only needs, for each
pair, "the sum over variants of (evidence in trait 1 × evidence in trait 2)". coloc
computes this one pair at a time in an R loop; falconer computes it for all pairs at once as
a single matrix product — which is what makes "all pairs of 200 traits" practical.

---------------------------------------------------------------------------------------

## Usage

Command line (summary statistics with columns `SNP A1 A2 Z [N]`, a PLINK reference panel;
`@` in `--bfile` stands for the chromosome):

```bash
# fine-map three traits at every locus of a list; loci in parallel
falconer susie --sumstats t1.sumstats.gz t2.sumstats.gz t3.sumstats.gz \
    --bfile 1000G.EUR.@ --loci loci.txt --threads 8 --out res        # -> res.cs.tsv, res.pip.tsv
# the same, plus colocalization of every pair of traits (coloc.susie and coloc.abf)
falconer coloc --sumstats gwas.sumstats.gz eqtl.sumstats.gz \
    --bfile 1000G.EUR.@ --chr 11 --from-bp 61000000 --to-bp 62000000 --out res   # -> + res.coloc.tsv
```

At each locus the SNPs shared by the panel and all traits are aligned to the panel's
alleles (`falconer.sumstats`; strand-ambiguous SNPs dropped unless `--keep-ambiguous`), all
traits are fitted together against the same LD, and with fewer reference samples than SNPs
the genotypes are used as a factor of the LD matrix, which is never formed.

Python:

```python
from falconer import susie, coloc
fit = susie.susie_rss(z, R, n=n)              # summary statistics + LD matrix
fit = susie.susie_rss(z, X=Xref, n=n)         # LD given as reference genotypes (n_ref < p)
fit = susie.susie(X, y)                       # individual-level data
fit.pip; fit.sets.cs; fit.sets.purity         # 0-based variant indices
fits = susie.susie_rss(Z, R, n=N)             # Z: p x T, N: length T -> list of T fits (one pass)
res = coloc.susie(fits[0], fits[1])           # every credible set of one against every one of the other
tab = coloc.susie_multi(fits)                 # all trait pairs: one row per (trait pair, set pair)
```

R (`R CMD INSTALL finemap/rpkg` from a checkout of the repository: the package compiles
`falconer/_susie.c`; `data.table` is the only hard dependency):

```r
library(falconer)

# --- fine-mapping: identical calls to susieR ---------------------------------------
fit <- susie_rss(z, R, n = n)                 # summary statistics + LD matrix
fit <- susie_rss(z, X = Xref, n = n)          # LD given as reference genotypes (n_ref < p)
fit <- susie(X, y)                            # individual-level data
fit$sets; fit$pip                             # as susieR;  susieR::susie_plot(fit, "PIP") works

# --- many traits at one locus (extension) --------------------------------------------
fits <- susie_rss(Z, R, n = N)                # Z: p x T matrix, N: length T  -> list of T fits
fits <- susie(X, Y)                           # Y: n x T matrix

# --- colocalization: identical calls to coloc ----------------------------------------
s1 <- runsusie(d1); s2 <- runsusie(d2)        # coloc-style datasets (beta, varbeta, N, snp, LD)
res <- coloc.susie(s1, s2)                    # same summary / results tables as coloc
# all pairs of T traits sharing an LD matrix (extension)
fits <- runsusie_multi(Z, LD, N)
all  <- coloc_susie_multi(fits)               # one row per (trait pair, credible-set pair)

# --- helpers ---------------------------------------------------------------------------
g <- read_plink_region("1000G.EUR.QC.6", chr = 6, from = 31e6, to = 32e6)   # $X, $bim, $fam
R <- ld_matrix(g$X)                           # = cor(g$X), one BLAS cross-product (~25x faster)
```

Threads: `nthreads=` argument / `OMP_NUM_THREADS` (R and Python); `--threads` (command
line: loci in parallel, or the kernel's threads for a single locus).

---------------------------------------------------------------------------------------

## What is done differently (with the code)

### 1. One LD product per *changed* effect, none for null effects — `falconer/_susie.c`

susieR 2.0 (sufficient-statistics path, `R/sufficient_stats_methods.R`):

```r
# compute_residuals.ss: remove effect l                      -> 1 product
XtXr_without_l <- model$XtXr - compute_Rv(data, model$alpha[l, ] * model$mu[l, ])
# update_fitted_values.ss: add it back                       -> 1 product
model$XtXr <- model$fitted_without_l + compute_Rv(data, model$alpha[l, ] * model$mu[l, ])
# get_ER2.ss (objective, every iteration)                    -> L + 1 products
per_slot_XB2 <- rowSums(compute_BR(data, B) * B);  ... compute_Rv(data, betabar)
```

i.e. `3L + 1` passes over the `p x p` matrix per iteration (`4L + 2` when the residual
variance is estimated), each `R %*% v` with R's `dgemv`. falconer keeps `C_l = XtX b_l`
for every effect:

```c
for (int j = 0; j < p; j++) {
    const double wo = f->XtXr[j] - Cl[j];   /* fitted values without effect l: a subtraction */
    const double r  = f->Xty[j] - wo;       /* residual statistics for the single-effect fit  */
    ...
}
...
/* after the single-effect regression: product only if the new effect is non-zero */
if (need[t] == 1) { Cl[j] = rb[j]; f->XtXr[j] = f->wo[j] + rb[j]; }   /* rb = XtX b_l (new) */
else              { Cl[j] = 0.0;   f->XtXr[j] = f->wo[j] + 0.0;   }   /* V_l = 0: no product */
```

and the expected residual sum of squares (for the ELBO and for the residual-variance
update) comes from the cache in `O(Lp)`:

```c
/* ER2 = y'y - 2 bbar'X'y + bbar'(XtX bbar) - sum_l b_l'(XtX b_l) + sum_l d'(alpha_l * mu2_l) */
xb2 += b * f->C[k];   ...   t2 += bb * f->XtXr[j];
```

The arithmetic is the same as susieR's (the subtracted product is the very product that
was added one iteration earlier). The individual-level path of susieR is similar (4
passes over `X` per effect, plus `L` for the objective); falconer uses the same engine
for it with `XtX v` evaluated as `X'(X v)` when `n < p`.

### 2. The same prior-variance search, compiled and vectorised — `falconer/_susie.c`, `falconer/_vexp.h`

susieR estimates each effect's prior variance with `optim(method = "Brent")` on
`[-30, 15]` (log scale): ~35–45 evaluations of
`log sum_j pi_j exp(lbf_j(V))`, each a handful of R vector operations over all variants.
falconer ports R's own Brent minimiser (`stats/src/optimize.c`, same tolerance
`sqrt(.Machine$double.eps)`), so the search visits the same points, and evaluates the
objective in one fused pass. With standardised predictors every variant has the same
`shat2`, so `lbf_j = c0 + k * betahat_j^2` and no per-variant logarithm is needed:

```c
/* all s_j equal: lbf_j = c0 + k bhat_j^2; log-sum-exp relative to an upper bound */
const double c0 = -0.5 * log(1.0 + V / s), k = 0.5 * V / (s * (V + s));
return log(fm_sumexp_lin(c->bh2, c->lpis, p, k, c->bh2max)) + c0 + k * c->bh2max + c->lpimax;
```

`fm_sumexp_lin` uses a vectorised `exp` (AVX-512 / AVX2 intrinsics with run-time
dispatch; portable C elsewhere), 1.8 ns per variant against 7 ns for libm on the
benchmark machine, accurate to 2.2e-16 relative:

```c
const __m512d kd = _mm512_roundscale_pd(_mm512_mul_pd(xc, il2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
__m512d r = _mm512_fnmadd_pd(kd, l2h, xc);  r = _mm512_fnmadd_pd(kd, l2l, r);   /* x - k ln2 */
__m512d q = _mm512_set1_pd(c[0]);
for (int j = 1; j < 14; j++) q = _mm512_fmadd_pd(q, r, _mm512_set1_pd(c[j]));    /* e^r       */
const __m512d e = _mm512_scalef_pd(q, kd);                                        /* * 2^k     */
```

### 3. The LD matrix is used in place — `falconer/susie.py`, `R/susie.R`

`susie_rss(z, R, n)` in susieR forms `XtX = (n-1) R`, then a standardised copy
`t((1/csd) * XtX) / csd`, with further temporaries on the way (4–5 `p x p` matrices at
peak; 3.2 GB each at p = 20,000). falconer represents `XtX = mult * G R G` with a scalar
and a diagonal and applies them to the *vectors*:

```c
if (g) for (int j = 0; j < pd; j++) s[j] = v[j] * g[j];      /* G v                */
tdots(op->A, pd, pd, S, T, W, op->nthreads);                 /* R (G v)            */
... o[j] = m * (w[j] * g[j]);                                /* mult * G (R G v)   */
```

The same holds for genotype input: centring and scaling of `X` are applied to vectors,
`X` itself is never copied. Peak memory is the caller's matrix plus `5 L p` doubles
per trait.

### 4. Credible-set purity without copying, with early exit — `fsg_purity_sym`

susieR computes the purity (min / mean / median |r|) of *every* candidate set,
including the diffuse ones that will be discarded, by extracting `XtX[cs, cs]` and
converting it to a correlation matrix (a 5,000-variant set means a 200 MB copy and
several passes). falconer reads the entries in place, in the same order of operations,
and — when the filter is the default `min_abs_corr` — stops at the first pair below the
threshold: such a set is dropped and its purity is never reported, so the output is
unchanged.

### 5. Tie-preserving products, and many traits in lock-step — `falconer/_susie.c`

Every element of `XtX v` is accumulated in one fixed order — eight partial sums, lane
`k mod 8` receiving its terms in increasing `k`, multiplications and additions never
fused — so two variants with identical LD rows get bit-identical results (why this
matters: "Ties" below). Two kernels implement exactly this order. With several threads,
one dot product per column, threads over columns:

```c
for (int j = j0; j < j1; j++) {                    /* column j of the LD matrix          */
    const double *a = A + (size_t)j * n;
    for (int t = 0; t < T; t++)                    /* ... against every trait's vector    */
        W[j + (size_t)t * m] = dot8(a, S + (size_t)t * n, n);
}
```

On one thread, a symmetric version that reads only the lower triangle (half the memory
traffic; 14 ms at p = 5,000 against 43 ms for R's `dgemv` and 9.5 ms for `dsymv`) and
produces the same bits:

```c
for (int j = 0; j < p; j++) {
    const double *col = A + (size_t)j * p;
    /* a_ij v_j into lane (j mod 8) of every row i > j */
    k_axpy(at + (size_t)(j & 7) * p + j + 1, col + j + 1, s[j], p - j - 1);
    /* row j: its eight lane sums hold the terms k < j; add k >= j from the same column */
    for (int k = 0; k < 8; k++) l8[k] = at[(size_t)k * p + j];
    k_lanes8(col, s, j, p, l8);
    W[j] = COMB8(l8);
}
```

(`k_axpy`, `k_lanes8`: SSE2 / AVX2 / AVX-512 variants of the same operations, chosen at
run time.) Results are therefore independent of the number of threads and of the BLAS
library.

Traits that share the LD matrix (or genotypes) run their iterations together: at each
(iteration, effect) step the single-effect regressions of all traits are independent
(OpenMP), and the products of all traits whose effect changed are computed in the same
pass over the matrix (the `t` loop above). Traits drop out as they converge. The fits
are the same as one-at-a-time fits.

### 6. All credible-set pairs as one matrix product — `falconer/coloc.py` (`pair_logsum`), `src/coloc.c`

`coloc.bf_bf` loops over pairs, building a data frame per pair. The only pair-specific
quantity is `log sum_k exp(bf1[i,k] + bf2[j,k])`; with row maxima `a_i`, `b_j`,

```c
/* S[i,j] = a_i + b_j + log( exp(A - a) %*% t(exp(B - b)) )[i,j]  -- one dgemm for all pairs */
F77_CALL(dgemm)("T", "N", &r1, &r2, &p, &one, EA, &p, EB, &p, &zero, S, &r1 FCONE FCONE);
...
if (s > 1e-200) S[i + j*r1] = ma[i] + mb[j] + log(s);
else            S[i + j*r1] = pair_exact(Ar + i*p, Br + j*p, p);   /* no common support: direct */
```

`PP.H0–H4` then follow from coloc's own formulas, vectorised over pairs.
`coloc_susie_multi()` stacks the credible sets of all traits and does all trait pairs in
the same product. `runsusie()` also avoids `LD[snp, snp]` (a full copy) when the matrix
is already in order.

---------------------------------------------------------------------------------------

## What "the same output" means here

**Fields.** A falconer fit has the same fields, in the same order, with the same names and
dimnames, as the susieR fit (`alpha, mu, mu2, V, KL, lbf, lbf_variable, sigma2, pi,
null_index, XtXr|Xr, converged, elbo, niter, X_column_scale_factors, intercept,
fitted, sets, pip`); coloc results are the same `data.table`s.

**Numbers.** Posterior quantities agree to about 1e-7 relative (PIPs to ~1e-9
absolute). This is not a tolerance chosen by falconer: it is the precision to which susieR
itself is defined. Its prior-variance estimate comes from Brent's method with tolerance
`sqrt(eps) = 1.5e-8` on a flat objective, and the point at which the search stops moves
by ~1e-7 when the inputs change in the 16th digit — e.g. between BLAS libraries, or
between batched and one-at-a-time fits in falconer. With prior-variance estimation off
(`estimate_prior_variance = FALSE`) or with the EM update, falconer and susieR agree to
1e-13 – 1e-15.

**Iterations.** The convergence test is "ELBO increased by less than `tol`". Once a fit
has stopped changing, the last ELBO difference is rounding noise of either sign, and
susieR only stops when it is non-negative; so occasionally one of the two runs one extra
iteration (with unchanged estimates). The benchmark tables report how often the
iteration count is identical.

**Ties (variants in perfect LD).** Two variants with identical genotypes have identical
rows in the LD matrix and — mathematically — identical posterior weights. A 95% credible
set whose boundary falls inside such a group contains *some* of its members. In susieR
the weights of the group differ in the last digits (BLAS rounds rows differently
depending on their position; e.g. `0.016782059727577743` vs `…681` in one of the
benchmark fits), and that noise decides which members are listed. falconer computes every
row with the same operation order (section 5 above, and a position-independent `exp`), so tied
variants get bit-identical weights and are listed by index, for any number of threads
(the single-thread and multi-thread product kernels are themselves bit-identical).
The tables below therefore report credible sets as *identical* or *equivalent* (same
sets up to exchanging variants that are in perfect LD, |r| = 1, with each other).

---------------------------------------------------------------------------------------

## Benchmarks

Machine: Intel Xeon Gold 6230 (2.1 GHz, AVX-512), R 4.5.1 with OpenBLAS 0.3.30; `threads`
is both `OPENBLAS_NUM_THREADS` (used by susieR / coloc) and
`OMP_NUM_THREADS` (falconer). Data: `sim/simulate_loci.R` — real genotypes of 489
1000 Genomes Europeans (windows of 1,000–20,000 consecutive common SNPs on chromosomes
6, 11, 12, 16, 21), 8 traits per locus (100 in the many-trait rows) with 0–5 causal
variants each (partly shared between traits), GWAS z-scores for N = 50k–500k with LD
equal to the panel LD, and an expression-like phenotype for the 489 individuals. Each
row compares the two packages fit by fit on identical inputs.

## SuSiE fine-mapping: falconer vs susieR 2.0.0

Seconds per fit (mean over fits); `batched` = all traits of a locus in one call, per trait.

| mode | threads | p | fits | susieR | falconer | speed-up | falconer batched | speed-up | identical CS | equivalent CS | same #iter | max PIP diff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rss | 1 | 1000 | 48 | 0.55 | 0.038 | 14.6x | 0.026 | 21.3x | 47 / 48 | 48 / 48 | 48 / 48 | 1.5e-09 |
| rss | 1 | 2000 | 48 | 1.37 | 0.098 | 14.0x | 0.068 | 20.3x | 46 / 48 | 48 / 48 | 48 / 48 | 4.0e-09 |
| rss | 1 | 5000 | 48 | 7.67 | 0.440 | 17.4x | 0.321 | 23.9x | 45 / 48 | 48 / 48 | 48 / 48 | 1.8e-09 |
| rss | 8 | 1000 | 48 | 0.37 | 0.027 | 13.9x | 0.017 | 21.6x | 47 / 48 | 48 / 48 | 48 / 48 | 1.5e-09 |
| rss | 8 | 2000 | 48 | 1.12 | 0.092 | 12.2x | 0.028 | 40.4x | 45 / 48 | 48 / 48 | 48 / 48 | 4.0e-09 |
| rss | 8 | 5000 | 48 | 6.74 | 0.206 | 32.8x | 0.093 | 72.5x | 45 / 48 | 48 / 48 | 48 / 48 | 1.8e-09 |
| rss, big | 1 | 10000 | 4 | 34.27 | 2.030 | 16.9x | 1.754 | 19.5x | 3 / 4 | 4 / 4 | 4 / 4 | 4.9e-09 |
| rss, big | 1 | 20000 | 4 | 66.47 | 3.126 | 21.3x | 1.532 | 43.4x | 4 / 4 | 4 / 4 | 4 / 4 | 4.1e-10 |
| rss, big | 8 | 10000 | 4 | 26.60 | 0.677 | 39.3x | 0.526 | 50.6x | 3 / 4 | 4 / 4 | 4 / 4 | 5.2e-09 |
| rss, big | 8 | 20000 | 4 | 38.03 | 0.677 | 56.2x | 0.414 | 91.9x | 4 / 4 | 4 / 4 | 4 / 4 | 4.1e-10 |
| rss, mismatched LD | 1 | 1000 | 48 | 0.61 | 0.042 | 14.7x | 0.034 | 17.9x | 46 / 48 | 48 / 48 | 48 / 48 | 1.3e-08 |
| rss, mismatched LD | 1 | 2000 | 48 | 2.06 | 0.208 | 9.9x | 0.157 | 13.1x | 39 / 48 | 48 / 48 | 48 / 48 | 1.7e-08 |
| rss, mismatched LD | 1 | 5000 | 48 | 15.27 | 1.635 | 9.3x | 1.255 | 12.2x | 43 / 48 | 48 / 48 | 48 / 48 | 9.4e-09 |
| rss, LD as genotype factor | 1 | 1000 | 48 | 0.69 | 0.034 | 20.3x | 0.028 | 24.8x | 48 / 48 | 48 / 48 | 48 / 48 | 2.5e-09 |
| rss, LD as genotype factor | 1 | 2000 | 48 | 1.23 | 0.070 | 17.6x | 0.059 | 20.9x | 45 / 48 | 48 / 48 | 48 / 48 | 3.5e-09 |
| rss, LD as genotype factor | 1 | 5000 | 48 | 3.66 | 0.183 | 20.0x | 0.148 | 24.8x | 45 / 48 | 48 / 48 | 48 / 48 | 1.8e-09 |
| individual-level | 1 | 1000 | 48 | 0.48 | 0.029 | 16.7x | 0.024 | 19.8x | 48 / 48 | 48 / 48 | 48 / 48 | 1.9e-08 |
| individual-level | 1 | 2000 | 48 | 1.02 | 0.064 | 15.8x | 0.055 | 18.4x | 45 / 48 | 48 / 48 | 48 / 48 | 6.6e-09 |
| individual-level | 1 | 5000 | 48 | 3.54 | 0.183 | 19.4x | 0.160 | 22.2x | 46 / 48 | 48 / 48 | 48 / 48 | 7.4e-09 |
| individual-level | 8 | 1000 | 48 | 0.53 | 0.029 | 17.8x | 0.023 | 22.6x | 48 / 48 | 48 / 48 | 48 / 48 | 1.9e-08 |
| individual-level | 8 | 2000 | 48 | 1.06 | 0.068 | 15.6x | 0.047 | 22.4x | 44 / 48 | 48 / 48 | 48 / 48 | 2.2e-09 |
| individual-level | 8 | 5000 | 48 | 2.91 | 0.179 | 16.2x | 0.105 | 27.7x | 46 / 48 | 48 / 48 | 48 / 48 | 5.6e-09 |
| rss, 100 traits per locus | 1 | 2000 | 16 | 2.00 | 0.161 | 12.4x | 0.079 | 25.4x | 14 / 16 | 16 / 16 | 16 / 16 | 1.0e-09 |
| rss, 100 traits per locus | 1 | 5000 | 16 | 10.78 | 0.618 | 17.4x | 0.382 | 28.2x | 16 / 16 | 16 / 16 | 16 / 16 | 1.7e-09 |
| rss, 100 traits per locus | 8 | 2000 | 16 | 1.63 | 0.150 | 10.9x | 0.024 | 66.6x | 14 / 16 | 16 / 16 | 16 / 16 | 1.2e-09 |
| rss, 100 traits per locus | 8 | 5000 | 16 | 8.28 | 0.260 | 31.8x | 0.074 | 111.6x | 16 / 16 | 16 / 16 | 16 / 16 | 1.7e-09 |

Matrix products per fit (p x p or n x p passes), `rss` mode: falconer mean 23.3 (median 8); susieR performs (3L+1) = 31 per iteration with L = 10, i.e. mean 133 over the same fits.

## SuSiE colocalization of all trait pairs at a locus: falconer vs coloc 6.0.3

8 traits per locus (28 trait pairs, up to 10 credible sets per trait). Seconds per locus.

| threads | p | loci | coloc: runsusie | coloc: coloc.susie | falconer drop-in (runsusie + coloc.susie) | speed-up | falconer batched (runsusie_multi + coloc_susie_multi) | speed-up | max abs PP diff | rows identical | rows equivalent |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1000 | 6 | 5.26 | 0.28 | 0.49 | 11.3x | 0.222 | 24.9x | 4.3e-10 | 1 / 6 | 6 / 6 |
| 1 | 2000 | 6 | 12.86 | 0.53 | 1.28 | 10.5x | 0.579 | 23.1x | 2.5e-09 | 2 / 6 | 6 / 6 |
| 1 | 5000 | 6 | 62.14 | 0.60 | 4.99 | 12.6x | 2.606 | 24.1x | 2.1e-09 | 2 / 6 | 6 / 6 |
| 8 | 1000 | 6 | 3.54 | 0.21 | 0.38 | 9.9x | 0.147 | 25.5x | 4.3e-10 | 1 / 6 | 6 / 6 |
| 8 | 2000 | 6 | 7.79 | 0.43 | 1.03 | 8.0x | 0.225 | 36.5x | 1.9e-09 | 1 / 6 | 6 / 6 |
| 8 | 5000 | 6 | 33.37 | 0.48 | 2.01 | 16.8x | 0.522 | 64.8x | 1.3e-09 | 3 / 6 | 6 / 6 |

### Python front end vs the R package and susieR (same job, same loci)

Seconds per fit (mean over 48 fits; one thread; `bench/export_loci.R` +
`bench/bench_python.py`). `batched` = the 8 traits of a locus in one call, per trait;
`factor` = `susie_rss(z, X = X, n)`; `indiv` = `susie(X, y)`.

| p | susieR `susie_rss` | R package | Python | R batched | Python batched | R factor | Python factor | R indiv | Python indiv | max PIP diff vs susieR |
|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 0.368 | 0.024 | 0.019 | 0.020 | 0.017 | 0.027 | 0.019 | 0.026 | 0.020 | 3.5e-09 |
| 2000 | 0.972 | 0.067 | 0.060 | 0.052 | 0.046 | 0.045 | 0.032 | 0.059 | 0.047 | 2.5e-09 |
| 5000 | 4.830 | 0.313 | 0.311 | 0.256 | 0.249 | 0.111 | 0.084 | 0.147 | 0.124 | 1.5e-09 |

With eight threads the Python fits take 0.020 / 0.067 / 0.126 s (one trait) and
0.013 / 0.018 / 0.061 s per trait batched. The two front ends run the same C; the small
differences are the argument handling and the copies each language makes on the way in and
out. (This job ran on an otherwise idle node, so the susieR and R-package times are lower
than in the tables above, which were measured on shared nodes; compare within a table.)

### Peak memory (`susie_rss`, 2 traits, one thread; whole R process)

| p | LD matrix | susieR peak RSS | falconer peak RSS | time, susieR | time, falconer |
|---|---|---|---|---|---|
| 5,000 | 0.2 GB | 1.21 GB | 0.52 GB | 5.5 s | 0.21 s |
| 20,000 | 3.2 GB | 14.8 GB | 6.4 GB | 75.8 s | 4.3 s |

Both processes include the benchmark harness, which builds the LD matrix from genotypes and
briefly holds two copies of it (6.4 GB at p = 20,000) — that, not the fit, is falconer's
peak. susieR adds a further ~8.4 GB (2.6 more copies of the matrix).

Reading the tables:

* **Where the gain comes from.** At p = 5,000 one `R %*% v` in R takes 43 ms on this
  machine; susieR does 31 of them per iteration (mean 133 per fit over the `rss` fits),
  falconer does a mean of 23 per fit (median 8) with a kernel that reads half of the matrix
  (14 ms). The rest is the prior-variance search (compiled, 1.8 ns per variant and
  evaluation, instead of several interpreted R vector passes) and the avoided copies.
* **Threads.** susieR benefits little from BLAS threads (matrix-vector products are
  memory-bound and R's own overhead is serial); falconer's products and single-effect
  regressions scale, so the ratio grows with threads and with p. Small loci (p = 1,000)
  are dominated by fixed R-level costs in both packages.
* **Batched fits** are the same fits (they agree with one-at-a-time fits to the optimiser's
  tolerance); the gain comes from reading the LD matrix once for all traits and from
  running the per-trait work in parallel. It is largest with many traits and threads
  (100 traits, 8 threads: 67–112x over susieR).
* **Identical vs equivalent credible sets.** 52 of 944 fits list a different member of a
  group of perfectly correlated variants at a set boundary (see "Ties"); in every such
  case set sizes, coverage and purity are the same. With 489 samples, roughly a third to
  three quarters of the variants in these windows are in perfect LD with another variant,
  so this is a demanding test.
* **Mismatched LD** (LD from half of the panel, z-scores from all of it): fits have more
  non-null, diffuse effects and take more iterations (mean 72 products per fit instead of
  23; 3 of 144 fits reach the 50-iteration limit, in both packages), so more products are
  genuinely needed and the gain is smaller (9.5x; 12x batched).
* **Timing noise.** Nodes were shared with other jobs; repeated runs of the same benchmark
  varied by up to ~25% in absolute time for both packages. Ratios below ~1.3x should not
  be read as differences.
* Not benchmarked here: susieR 0.14.x (CRAN), gpu-coloc (see Related software).

---------------------------------------------------------------------------------------

## Assumptions and scope

* **Model coverage.** The default Gaussian-prior SuSiE of susieR 2.0: `L`,
  `scaled_prior_variance`, `residual_variance` (+ bounds), `prior_weights`, `null_weight`,
  `standardize`, `intercept`, `estimate_residual_variance`, `estimate_prior_variance`,
  `estimate_prior_method` = `optim` / `EM` / `simple`, `check_null_threshold`, `prior_tol`,
  `model_init`, `coverage`, `min_abs_corr`, `median_abs_corr`, `n_purity`, `max_iter`,
  `tol`, `maf` filters, `z` / `bhat, shat` / `var_y` inputs, LD as matrix or as genotype
  factor. **Not implemented** (falconer stops with a message; use susieR): `refine`,
  `L_greedy`, NIG prior (`estimate_residual_method = "NIG"`), unmappable effects
  (SuSiE-inf / SuSiE-ash), `slot_prior`, `R_mismatch` / `R_finite` corrections, multi-panel
  LD mixtures, `convergence_method = "pip"`, `track_fit`, sparse / trend-filtering `X`.
* **Inputs.** Dense double-precision matrices. The LD matrix must be symmetric (checked
  once per call, one pass; `check_symmetric = FALSE` skips it).
* **Nothing is tuned to the benchmarks.** No constant depends on the number of variants,
  samples, traits, effect sizes or heritability. The only data-dependent switches are
  structural: (i) the "uniform variance" fast path when all `shat2` are equal (true for
  standardised predictors; otherwise the general path is used); (ii) `X'(Xv)` instead of
  a `p x p` matrix when the genotype factor has fewer rows than columns (as susieR does);
  (iii) `susie(X, y)` forms `X'X` once when `n >= p`.
* **Versions.** Outputs were matched against susieR 2.0.0 (GitHub `4134b03`), coloc 6.0.3
  (`27776b1`). susieR's CRAN releases (0.14.x) have
  different defaults (`max_iter`, `tol`, purity sampling); falconer follows 2.0.0.

## Efficiencies that are *not* applied by default (not broadly safe)

* **BLAS `dsymv` / `dgemm` products** (R package only: `options(falconer.fast_products = TRUE)`): on one
  thread `dsymv` takes 9.5 ms per product at p = 5,000 against 14 ms for falconer's
  tie-preserving kernel. It rounds identical rows differently depending on position, so exact ties
  between variants in perfect LD are broken arbitrarily (as in susieR), and results depend
  on the BLAS library and its thread count. Default: the tie-preserving kernel.
* **Dropping negligible entries of an effect before a product.** A converged effect is
  concentrated on a few variants, so `XtX b` could use only the columns with
  `|b_j| > 1e-8 max|b|` (often < 1% of them). The error is below susieR's own
  reproducibility, but it is an approximation, the gain disappears for diffuse / weak
  effects, and it is not exact — not implemented.
* **Single-precision or low-rank LD.** Halves (or more) memory traffic; changes results
  at the 1e-7 level and interacts with LD-mismatch diagnostics — not implemented.
* **Skipping the prior-variance search for null effects.** Most of the ~40 objective
  evaluations per effect are spent discovering that a null effect's optimum is at the
  lower bound. A certificate that the objective is below its value at zero everywhere
  would avoid the search, but no cheap exact certificate was found; the search is kept.

## Related software

Reviewed 2026-11-21. No existing drop-in, output-equivalent *faster* implementation of
`susie_rss` / `susie`, or of `runsusie` + `coloc.susie` end to end, was
found; the closest items are listed first. Entries marked (†) were not checked against a
primary source.

| software | what it is | relation to this work |
|---|---|---|
| **susieR 2.0.0** itself (McCreight et al., bioRxiv 2025, doi 10.1101/2025.11.25.690514) | already partly compiled (cpp11armadillo), claims "up to 5x" over 0.14.x for summary statistics; adds reference-genotype (`X`) input for RSS, SuSiE-inf / SuSiE-ash, `n_purity = "auto"` | **the baseline of every table here** (pinned commit `4134b03`) |
| pysusie (omicverse/py-susie, PyPI 0.1.0) | line-by-line NumPy port of susieR **0.14.2**; self-reported agreement ~1e-9–1e-11 | equivalence port, no speed claim; not benchmarked |
| pycoloc (omicverse/py-coloc, PyPI 0.1.0) | NumPy port of coloc 5.2.3 incl. `coloc_bf_bf` | equivalence port, no speed claim; not benchmarked |
| **gpu-coloc** (Jesse, Riet, Alasoo, bioRxiv 2025, doi 10.1101/2025.08.25.672103) | PyTorch re-implementation of `coloc.bf_bf` only, batched over signal pairs; claims ~1000x over `coloc.bf_bf` "also on CPUs" | same idea as `coloc_susie_multi` (all pairs as one tensor product) for the Bayes-factor stage; **the one head-to-head still worth running** — not done here (Python/PyTorch dependency) |
| Open Targets gentropy `Coloc` | PySpark coloc over overlapping credible sets, "based on" coloc with its own overlap filter | different pipeline, no equivalence claim |
| SuSiE-inf / FINEMAP-inf (Cui et al. 2024), gentropy `SUSIE_inf` | SuSiE with an infinitesimal component (Python) | different model |
| SuShiE (Lu et al. 2025) | multi-ancestry SuSiE in JAX | different model |
| SparsePro / RSparsePro† (Zhang et al. 2023) | variational fine-mapping "equivalent to IBSS" with different hyper-parameter estimation | different outputs |
| mvSuSiE / fSuSiE†, SuSiEx† | multi-trait, functional and cross-ancestry SuSiE | different models |
| FINEMAP†, DAP-G†, CARMA†, h2-D2† | other fine-mapping algorithms (Zou et al. 2022 Table 2: SuSiE-RSS 1.3 s, DAP-G 5.7 s, FINEMAP 16 s per ~1,000-SNP locus) | speed / accuracy comparators, not equivalence targets |
| HyPrColoc (Foley et al. 2021), SharePro (Zhang et al. 2024), moloc†, fastENLOC†, eCAVIAR† | other colocalization models (HyPrColoc: 100 traits in ~1 s under a single-causal-variant model) | different models |

## Reproducing

```bash
python3 finemap/tests/selfcheck.py            # simulated panel + sumstats through the command-line tool
R CMD INSTALL finemap/rpkg
Rscript finemap/tests/selfcheck.R             # R package against susieR / coloc (if installed)
tests/check_finemap_vs_R.sh [R library]       # Python front end against the R package, susieR, coloc
cd finemap
Rscript sim/simulate_loci.R --bfile 1000G.EUR.QC.6 --out loci --n-loci 6 --p 1000,2000,5000 --traits 8 --seed 6
Rscript bench/bench_susie.R --loci loci --out susie_rss.tsv --mode rss        # also: rss_ref, rss_factor, indiv
Rscript bench/bench_coloc.R --loci loci --out coloc.tsv
Rscript bench/summarize.R results_dir > results.md
Rscript bench/export_loci.R --loci loci --out loci_bin && python3 bench/bench_python.py loci_bin   # R vs Python timings
```

`bench/cluster/` has the SLURM wrappers used for the tables (each run uses a frozen
snapshot of the sources and its own installed copy of the package); `results/` has the
raw per-fit tables (`*.tsv`), the generated summary (`results.md`) and the per-process
wall time / peak memory (`process_timings.tsv`). `tests/selfcheck.R` passes on macOS
(arm64, Accelerate) and on the benchmark machine with 1 and 4 threads, including a check
that fits are bit-identical across thread counts.

Layout: `finemap.py` (command line); `rpkg/` (R package: `R/susie.R`, `R/cs.R`,
`R/coloc.R`, `R/plink.R`; `src/glue.c` = R bindings of `falconer/_susie.c`, `src/coloc.c`,
`src/bed.c`); the core and the Python front end are in `../falconer/` (`_susie.c`,
`_vexp.h`, `susie.py`, `coloc.py`); `sim/`, `bench/`, `tests/`, `results/`.
