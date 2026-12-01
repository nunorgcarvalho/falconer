# falconer pca

Principal components of individual genotypes: the leading eigenvectors of the genetic
relationship matrix, computed exactly or by a randomized block Krylov method, straight from
the 2-bit genotypes of a PLINK `.bed`.  The components are those of PLINK 2 `--pca` (the same
standardization and scaling) and of popstatgensim's native PCA (`cohort/pca.py`), which
this tool reproduces.

```bash
falconer pca --bfile geno --pcs 10 --threads 8 --out res
#  -> res.eigenvec   #FID IID PC1 .. PC10    eigenvectors (unit norm), one row per individual
#     res.eigenval   the 10 eigenvalues
falconer pca --bfile geno --pcs 20 --method exact --loadings --out res
#     res.eigenvec.var   CHR SNP BP A1 A2 PC1 .. PC20   SNP loadings
falconer pca --bfile geno --pcs 10 --method randomized --tol 1e-8 --keep unrelated.txt --out res
```

`--method auto` (the default) is exact when min(n, m) <= 3000 and randomized otherwise.
`--tol` is the randomized method's stopping rule (below), `--keep` restricts the individuals,
`--mmap` memory-maps the `.bed`.

From Python, without files:

```python
from falconer import pca
r = pca.pca(G, k=10)                     # G: (n, m) dosages, a geno.Bed, or (packed, n)
r.vectors, r.values, r.loadings          # (n, k), (k,), (m, k)
r.scores, r.explained, r.trace           # vectors * sqrt(values), values / trace, trace(K)
r.diagnostics                            # randomized: blocks, passes, residual, converged
Z = pca.Standardized(G)                  # the standardized matrix as an operator
Z.matvec(V), Z.rmatvec(U), Z.gram()      # Z V, Z'U, Z Z' from the packed genotypes
```

The definitions, conventions (counted allele, missing calls, signs) and arguments are in
the docstrings of `falconer/pca.py`.

## In plain words

With Z the genotypes standardized SNP by SNP, `(x - 2p) / sqrt(2p(1 - p))`, the genetic
relationship matrix is K = Z Z' / m.  Its leading eigenvectors are the axes along which the
individuals differ most, which in a structured sample are ancestry; they are the usual
covariates of a GWAS.  `values` are the eigenvalues of K (the variance along each axis),
`vectors` the individuals' coordinates scaled to unit length, `scores` the same coordinates
in units of K, and `loadings` the weight of each SNP in each axis.

Computing K costs n x n x m operations, too many for large samples; the leading
eigenvectors can instead be found from a few dozen products of Z with blocks of vectors,
each one pass over the genotypes.  That is the randomized method.

## Methods for large samples, and the choice made here

| method | used by | products with the genotypes | accuracy per pass |
|---|---|---|---|
| exact eigendecomposition of K | PLINK `--pca`, GCTA, smartpca, popstatgensim `"exact"` | builds K: n m min(n, m) | exact |
| randomized subspace (power) iteration, Halko, Martinsson and Tropp 2011 | FlashPCA (2014), popstatgensim `"randomized"` | blocks of k + p columns, 2 per iteration | error falls like (lambda_(k+p+1) / lambda_j)^(2q+1): slow when components are close to each other or to the bulk |
| randomized block Krylov (keep every iterate), Rokhlin, Szlam and Tygert 2009; Musco and Musco 2015 | FastPCA (Galinsky et al. 2016), PLINK 2 `--pca approx`, TeraPCA | blocks, 2 per iteration, plus one product with the whole Krylov basis | error falls exponentially in q sqrt(relative gap): far fewer passes for close components |
| implicitly restarted Lanczos / Arnoldi, one vector at a time | FlashPCA2 (Spectra), bigsnpr (RSpectra / IRLBA) | single vectors, 2 per step | best per product, but each product is a full pass for one vector |
| EM for probabilistic PCA with the Mailman algorithm | ProPCA (Agrawal et al. 2020) | blocks, 2 per EM step, each product sped up by tabulating the sums of groups of genotype rows | like subspace iteration |

Here: **randomized block Krylov with a Rayleigh-Ritz step after every block and a residual
stopping rule, on products computed with lookup tables in the spirit of ProPCA's Mailman.**
Why:

* **What a pass costs.** With the genotypes 2-bit packed, the cost of a product is reading
  and decoding the genotypes plus the arithmetic.  The kernel here (below) handles 8 columns
  in one vector register, so a block of 8 vectors costs about what one vector costs, and 16
  about twice as much.  Single-vector Lanczos (FlashPCA2, bigsnpr) would use 1/8 of each pass;
  block methods use all of it.
* **Accuracy per pass.** For the same number of passes, block Krylov is much more accurate
  than subspace iteration whenever components are close together, which is the usual case
  past the first few (sub-populations of similar size and divergence, and every component
  in the bulk).  On the benchmark below, popstatgensim's subspace iteration with its
  defaults (4 iterations, 10 passes) resolves the first component only; the components of
  the eight demes, close in eigenvalue, come out mixed (sines near 1).
* **No extra projection.** FastPCA projects the genotypes on the whole Krylov basis at the
  end (one product with (q + 1) x block columns).  Here the products K Q_j of every block are
  kept, so the Rayleigh-Ritz problem Q' K Q is formed without touching the genotypes; the
  only extra pass is for the loadings of the k components.  The same stored products give
  the residual ||K u - theta u|| of every Ritz pair after every block, for free.
* **A stated accuracy instead of a fixed iteration count.** The method stops when each of
  the k Ritz pairs has relative residual at most `tol` (default 1e-4).  Then each
  eigenvalue is within about tol^2 theta^2 / gap of the truth (in practice 1e-8 relative or
  better), and each eigenvector within an angle of about tol theta / gap.  Components that
  stand out of the bulk converge much faster than the bulk ones, which decide when it stops:
  asking for fewer components, or for components that all stand out, stops sooner.
* **Exact remains available** and is the better choice when min(n, m) is a few thousand.
  It builds the Gram matrix of the smaller side (Z Z', or Z'Z when there are fewer SNPs than
  individuals) with BLAS from decoded blocks, and takes only the k wanted eigenpairs
  (LAPACK dsyevr) rather than the full decomposition.

## What is done differently from the obvious implementation

| step | obvious | here |
|---|---|---|
| Z'U, Z V | decode each block of SNPs to floating point, standardize, multiply with BLAS | never decoded: Z'U = diag(1/sd) (D'U - 2p (1'U - M'U)) with D the dosages and M the missing calls; D'U is a sum, over pairs of genotypes, of one of 16 partial sums of two rows of U, tabulated per pass; each row of genotypes costs one table look-up and one vector addition per two genotypes, with the tables of a few positions and a block of rows' accumulators in the level-1 cache |
| Z V | a second decoding pass in the other orientation | the same kernel on an individual-major copy of the packed genotypes, made once per call (same size as the input, 4x4 2-bit transposes) |
| missing calls | imputed in the decoded matrix | a correction summed only over the rows that have missing calls |
| exact | full eigendecomposition of the n x n matrix | Gram matrix of the smaller side, dsyrk; only the k leading eigenpairs (dsyevr) |
| randomized | fixed number of power iterations | block Krylov, Rayleigh-Ritz after every block from stored products, residual stop |
| allele frequencies, trace | a pass over decoded genotypes | code counts per SNP (table of 16-bit counters per byte); trace(K) from the counts |
| threads | BLAS threads | OpenMP over rows of the genotypes (tables shared), BLAS for the small dense steps; AVX-512 / AVX2 builds picked at load time on x86-64 |

## Agreement and accuracy

`pca/bench/vs_popstatgensim.py`: a structured sample simulated by popstatgensim, founders
from a Balding-Nichols tree of two groups (F_ST 0.01 from the root) of four demes each
(0.004 below their group) plus 10% admixed founders, at m = 50,000 independent SNPs; k = 10
components, of which seven stand out of the bulk (one between the groups, six within them,
close together) and three are bulk components.

**popstatgensim's exact PCA** (n = 5,000): Falconer's exact result agrees to rounding.
Largest differences: eigenvalues 2.7e-15 relative, eigenvectors 2.0e-14 (absolute, signs
included: the sign conventions are the same), loadings 7.4e-15, trace 3.6e-16 relative.

**Accuracy against the exact result** (n = 5,000): the largest relative eigenvalue error,
and the sine of the angle between each component and the exact one (||u - v v'u||), for the
seven components that stand out and for the three bulk components:

| result | passes over the genotypes | eigenvalues, largest rel. error | sines, structured components | sines, bulk components |
|---|---|---|---|---|
| Falconer randomized, `tol` 1e-4 (default) | 68 | 6.3e-8 | <= 1e-13 | 4e-4 to 1.2e-3 |
| Falconer randomized, `tol` 1e-8 (stopped at 50 blocks, residual 5e-8) | 102 | 1.7e-14 | <= 7e-14 | <= 4e-7 |
| popstatgensim randomized, defaults (4 power iterations, 10 extra columns) | 10 | 0.12 | 9e-7 (the first), 0.02 to 0.05 (the six within groups) | about 1 |

The between-group component stands out far from everything else and every method finds it;
the six within-group components are close to each other (eigenvalues 5.78 to 5.62), which
subspace iteration with a fixed small number of iterations does not resolve, and block
Krylov does in a few blocks.  The bulk components (eigenvalues 1.712, 1.711, 1.708) are
nearly degenerate: they decide when the randomized method stops, and they are not
determined to more than a few digits by any method short of the exact one.

At n = 20,000 (the exact method not run; the reference is Falconer's randomized method at
`tol` 1e-10, 172 passes, which at n = 5,000 matches the exact result to 1e-14):

| result | passes | eigenvalues, largest rel. error | sines, structured components | sines, bulk components |
|---|---|---|---|---|
| Falconer randomized, default | 92 | 4.8e-8 | <= 6e-14 | 4e-4 to 1.2e-3 |
| Falconer randomized, k = 7 (the structured components only), default | 12 | 2.4e-10 | <= 1.6e-5 | |
| Falconer randomized, k = 7, `tol` 1e-8 | 18 | 1.6e-15 | <= 6.5e-10 | |
| popstatgensim randomized, defaults | 10 | 0.13 | 2e-8 (the first), 7e-4 to 1e-3 (within groups) | about 1 |

## Speed

Same samples, on a 4-core allocation (cores on both sockets) of a busy shared node, with
other jobs in the same allocation during parts of the runs, so the timings are rough
(repeat runs varied by up to 2x).  Seconds for the PCA call, genotypes in memory (packed for
Falconer, popstatgensim's genome store for popstatgensim), k = 10:

| n x m | method | popstatgensim | Falconer, 1 thread | Falconer, 4 threads |
|---|---|---|---|---|
| 5,000 x 50,000 | exact | 135 (4 threads) | | 119 (Gram 21, dsyevr 97 on the busy node; dsyevr alone 6 to 17) |
| 5,000 x 50,000 | randomized | 45 (10 passes) | 14 (68 passes) | 23 |
| 20,000 x 50,000 | randomized | 127 (10 passes) | 76 (92 passes) | 53 |
| 20,000 x 50,000 | randomized, k = 7 | | | 3.9 (12 passes) |

A pass over the genotypes (a product with 16 columns) took about 0.8 s on one thread at
20,000 x 50,000, against 12.7 s per pass for popstatgensim (decoded blocks and BLAS): the
randomized method converges to the stated accuracy while popstatgensim's stops after a fixed
10 passes, and is still faster.  Peak memory above the inputs: Falconer 0.22 GB (n = 5,000)
and 0.9 GB (n = 20,000: the individual-major copy of the genotypes, 0.25 GB, and the Krylov
basis, 2 x 720 vectors of n); popstatgensim 0.44 and 0.51 GB; exact at n = 5,000: 0.35 GB
against 1.15 GB.

**Scaling of the randomized method** (k = 10, default `tol`, 4 threads; subsets of the
n = 20,000 x m = 50,000 sample):

| n | m | blocks | passes | seconds | seconds per pass |
|---|---|---|---|---|---|
| 5,000 | 50,000 | 33 | 68 | 23.4 | 0.34 |
| 10,000 | 50,000 | 38 | 78 | 31.1 | 0.40 |
| 20,000 | 50,000 | 45 | 92 | 45.5 | 0.49 |
| 20,000 | 12,500 | 38 | 78 | 15.3 | 0.20 |
| 20,000 | 25,000 | 40 | 82 | 29.9 | 0.36 |

The work of a pass is proportional to n x m x block / 8 (one table look-up per two
genotypes per 8 columns); the measured time per pass grew more slowly than that here (part of
it is the fixed cost of the Python steps and the busy node).  The number of passes is set by
the gaps between the requested eigenvalues and the rest of the spectrum, not by n and m
directly: it grew slowly with n here (the bulk eigenvalues are closer together in a larger
sample) and is a dozen or two when all the requested components stand out of the bulk.
Memory grows as (n + m) x block for the products plus 2 x blocks x block x min(n, m) for
the basis.

**Exact or randomized.** The exact method costs n^2 m / 2 multiply-adds for the Gram matrix
(with BLAS) plus about 4/3 n^3 for the eigenvalues (with n <= m); at n = 5,000 that was about
30 s on this node against 14 to 23 s for the randomized method with three bulk components
requested, and the two cross near n = 3,000 (`auto`'s threshold).  The exact method is
always to rounding error, including the bulk components.

## Tests

```bash
python3 pca/tests/selfcheck.py       # the command (exact, randomized, --keep, --loadings) against a dense eigendecomposition
python3 tests/api/test_pca_api.py    # falconer.pca: the products against a dense standardized matrix, both methods, input forms, subsets
```

## Not implemented

Projection of new samples onto existing components (loadings are written, so `Z_new V /
sqrt(m values)` is one product away), LD pruning or the removal of long-range LD regions
(prune before), outlier removal (smartpca's iterations), `.pgen` / BGEN input.
