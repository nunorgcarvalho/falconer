# falconer pops

Polygenic priority scores (PoPS; Weeks et al. 2023, *Nat Genet*; published program
[`pops.py` v0.2](https://github.com/FinucaneLab/pops)) for one or many traits in one call,
with every chromosome left out in turn if asked.

```bash
# once: the gene x feature matrix in the suite's one-file layout (optional; the published layout is read too)
falconer pops munge --feature-mat-prefix pops_features --num-feature-chunks 12 --out features_native

falconer pops --gene-annot-path gene_annot.txt --features features_native \
              --magma-prefix magma/scz,magma/prad,magma/height \
              --control-features-path control.txt --loco --threads 8 --out-prefix out
#  -> out.<trait>.preds / .coefs / .marginals      the three files of pops.py, same columns
#     out.<trait>.loco.preds / .loco.coefs         each gene scored by the fit that did not see its chromosome
```

Options have the names of `pops.py` (dashes or underscores).  With one trait and no
`--names` the files are `<out>.preds` etc., as the published program writes them.

## In plain words

PoPS asks which properties of genes (expression in a tissue, membership of a pathway, ...:
tens of thousands of "features") go with a high gene-level association score from MAGMA,
and then scores every gene by its features.  It (1) keeps the features that are associated
with the MAGMA scores one at a time, (2) fits them jointly with a ridge penalty and
(3) predicts.  Because neighbouring genes share SNPs, their MAGMA scores are correlated;
all regressions account for that correlation ("whitening").

The published program handles the correlation with genes x genes matrices and repeats all
its work for every trait and for every chromosome one wants to leave out.  `falconer pops`
uses the fact that only neighbouring genes are correlated, reads the features once, and
gets every left-out chromosome from sums it already has.

## What the published program does (read from pops.py, not from the paper)

| step | published default |
|---|---|
| error covariance | gene-gene correlations of `.genes.raw`, block-diagonal by chromosome, plus `r I` with `r = abs(min(lambda_min, 0)) + 0.05 + 0.9 max(0, var(Z) - 1)` (`lambda_min` over chromosomes, `var(Z)` over all genes of the trait) |
| covariates | gene size, log size, density, log density, 1/MAC, log(1/MAC) and an intercept, projected out of Z by generalised least squares |
| genes used | all chromosomes of the gene annotation, minus the HLA region (chromosome 6, TSS 20-40 Mb), for the projection, the feature selection and the training |
| feature selection | marginal GLS regression of the projected Z on each feature (intercept projected out); kept if p < 0.05; control features always kept (unless constant) |
| model | ridge without intercept in the whitened space; penalty from `logspace(-2, 10, 25)` by exact leave-one-**gene**-out squared error (scikit-learn `RidgeCV`) |
| prediction | raw feature matrix x coefficients, for every gene of the matrix |

Two things differ from what one may expect from the paper:

* **There is no leave-one-chromosome-out mode.**  One call fits all chromosomes and scores
  all genes with that fit.  Leaving a chromosome out takes a separate run with the three
  `--*_chromosomes` options set to the other chromosomes, 22 runs per trait.  `--loco` here
  is defined as exactly those runs (the chromosome is removed from the covariate
  projection, the feature selection and the training; the error-covariance ridge, which
  pops.py always computes from all genes, is unchanged).
* **The penalty is not chosen across chromosomes** but by leave-one-gene-out error within
  each fit, in the whitened space.

## What is done differently (`../falconer/pops.py`)

**1. Banded whitening.**  MAGMA reports each gene's correlation with the preceding genes in
its neighbourhood only (48 on average in the schizophrenia example, at most 178), so the
covariance of a chromosome is banded and so is its Cholesky factor.  `L^-1 X` is a blocked
forward substitution inside that envelope:

```python
for i0, i1, f, Dinv, M in plan:                 # rows i0:i1; f = first column of their envelope
    Wb[i0:i1] = Dinv @ Bb[i0:i1] - M @ Wb[f:i0]   # Dinv = inv(L[i0:i1, i0:i1]), M = Dinv @ L[i0:i1, f:i0]
```

`O(genes x band x features)` instead of the dense `inv(L) @ X`, and the largest matrix
ever held is one chromosome (the published program builds several 17,000 x 17,000 arrays).
The factor is the same lower Cholesky factor as the published one; this matters because
the leave-one-gene-out errors are defined in that basis.

**2. Statistics as sums over chromosomes; one pass over the features.**  With whitened
features `X_w` and the whitened vectors `V = [1_w | Z_w of every trait | covariates_w]`,
all marginal statistics follow from per-chromosome `colsum(X_w^2)` and `X_w' V`: one matrix
product per block of features serves every trait that shares the whitening, and the
statistics of the fit without chromosome `c` are "total minus chromosome `c`" (the
covariate projection of a fold is linear in the same products).  Each stored block of
features is read once and whitened with the factor of every group of traits in turn; the
raw columns that some trait or fold selects are kept, and only those are whitened again
for the ridge fits (the published program reads the whole matrix twice per run).

**3. Ridge from one eigendecomposition of the smaller Gram matrix.**  With
`X'X = V diag(d) V'` and `Z = X V`, the leave-one-out residual of gene `i` at penalty `a`
is `(y_i - Z_i (Z'y / (d + a))) / (1 - sum_k Z_ik^2 / (d_k + a))`, so all 25 penalties cost
two matrix products after one symmetric eigendecomposition of a features x features matrix
(scikit-learn takes an SVD of the genes x features matrix).  If more features are selected
than there are genes the genes x genes kernel is used instead, as scikit-learn does.  For
left-out chromosomes the Gram matrix is the total minus the chromosome's block.

**4. Many traits.**  The MAGMA files, the annotation and each block of the feature matrix
are read once for all traits; the smallest eigenvalue of the correlation blocks is found
once per distinct set of correlations (by cheap positive-definiteness tests: a full
eigenvalue solve only for the block that holds the minimum).  With several threads the
feature blocks, then the traits (or, for one trait, its folds) run in forked worker
processes.  See the limit below on what traits can share.

**5. Allocator.**  On Linux the command asks glibc's malloc to keep freed memory in the
heap (`falconer.pops.keep_freed_memory`; `--default-malloc` turns it off).  The work arrays
are large and short-lived; with the default setting each one is new, untouched memory, and
on a node under memory pressure the page faults were measured at several times the cost of
the arithmetic.  The setting does not change any result.

## What traits can and cannot share

The published ridge on the error covariance depends on `var(Z)` of the trait, so two traits
whitened "by the same MAGMA correlations" still have different Cholesky factors unless
their `r` is equal, which in practice happens only when `var(Z) <= 1` for both.  Traits
are grouped by (genes, correlations, MAGMA covariates, `r`); under the published rule a
group is normally one trait: what traits share is the reading of the inputs and the
eigenvalue step, not the whitening, and one call for T traits is only modestly cheaper
than T calls (measured in the evaluation task).  `--error-cov-ridge R` (not the published behaviour) fixes `r` for every
trait; traits with the same MAGMA correlations then form one group, the features are
whitened once and the marginal statistics of all of them come from one matrix product.

## Measured

From the evaluation task (`eval/tasks/15_pops`): 18,383 genes, 4,084 features (a random
subset of the published PoPS feature set), published program and ours back to back in one
job on one node.  Outputs agree within the task's tolerance everywhere (largest relative
difference of a coefficient 1.1e-9; same features, same penalties).

| work | published | ours, 1 thread | ours, 8 threads |
|---|---|---|---|
| 4 traits, default fit + 3 left-out chromosomes each (`dev`) | 1007 s, 7.5 GB | 46 s, 1.5 GB | 20 s |
| the same on other features and traits (`test`) | 790 s, 7.4 GB | 36 s, 1.4 GB | 18 s |
| 16 traits, default fit (`multi`) | 983 s, 7.4 GB | 59 s, 2.2 GB | 20 s |
| 1 trait, all 22 chromosomes left out (shared node) | 1343 s, 7.3 GB | 50 s, 1.2 GB | 21 s |
| 16 traits, all 22 chromosomes left out | not run (16 x 22 runs) | | 90 s |

One call for 16 traits against 16 calls: 59 s against 93 s on one thread.  With a common
covariance ridge (`--error-cov-ridge`, not the published model): 39 s.

Not measured: the full feature set (57,742 features, 8.5 GB as float64; only the subsets
were staged).  The costs that grow with the number of features are the whitening pass
(linear; about 0.2 s per 1,000 features and trait on a cluster node) and the ridge fit
(cubic in the number of selected features: one eigendecomposition per fit).  Peak memory
is the raw columns that some trait selected plus the work arrays of one fit; it grows with
the number of selected features, not with the size of the matrix.

## Feature matrix layout

`falconer pops munge` writes `meta.json`, `rows.txt`, `cols.txt` and `X.f64`: the blocks of
features one after the other in one file, each genes x block in C order, float64 (the
published features have 17 significant digits; nothing is rounded).  It is the same data
as the published `.mat.<i>.npy` chunks; the published layout is not slow to read, and the
native one mainly avoids opening many files and is memory-mapped.  The measured difference
is in the evaluation task (`eval/tasks/15_pops/task.md`).

## Differences in behaviour

* Only the default model: MAGMA input and ridge.  `--y_path`, `--method lasso|linreg`,
  forward stepwise selection and `--save_matrix_files` are not implemented.
* Features are centred (arithmetic mean over the genes used) before whitening.  The GLS
  statistics and the ridge fit are unchanged by this in exact arithmetic (the whitened
  intercept is projected out); it removes a cancellation for features with a large mean.
  Predictions use the raw features, as published.
* `--feature_selection_max_num`: ties in p-value are broken by column order (pandas'
  unstable sort decides in the published program).
* The covariate regression uses the singular-value cut-off of scikit-learn >= 1.2
  (`max(n, k) x machine epsilon`); the pinned 2021 scikit-learn used LAPACK's default.
* Floating-point sums are taken in a different order: results agree with the published
  files to about 1e-9 relative (measured in the evaluation task), not bit for bit.

## Checks

`python3 pops/tests/selfcheck.py` (no external files): the command against a naive dense
implementation of the published algorithm, folds against direct runs, the leave-one-out
formula against refitting, both ridge branches, traits together or alone, 1 or several
processes, both layouts, shared whitening with a fixed ridge.
`python3 pops/bench/bench_kernels.py` times the two kernels against the published
operations on synthetic inputs.
