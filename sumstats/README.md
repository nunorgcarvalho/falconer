# falconer impute

Imputation of GWAS summary statistics from a reference panel: predict the Z-scores of
variants a study did not report from the ones it did, using the panel's LD.  Meant as a
one-time pre-processing step per trait, before any other `falconer` command.

```bash
falconer impute --sumstats t1.sumstats.gz t2.sumstats.gz --bfile 1000G.EUR.QC.@ --threads 8 --out imputed
#  -> imputed.t1.sumstats.gz, imputed.t2.sumstats.gz   (SNP A1 A2 Z N CHR BP IMPUTED R2 LDSCORE)
```

## In plain words

Nearby variants are inherited together, so their test statistics move together.  If a
study measured variants A and C but not B, and in a reference panel B is strongly
correlated with both, B's statistic can be predicted from A's and C's.  The published
programs do this by first computing and storing a correlation matrix for every stretch of
the genome, then reading it back and inverting the block of measured variants for each
study.  `falconer impute` skips the stored matrices: it works from the panel's genotypes
directly, does the expensive step once per stretch for all studies that measured the same
variants, and picks the smaller of two equivalent matrices to decompose.

## Method

The estimator is the conditional mean of a multivariate normal (Pasaniuc et al. 2014), with
RAISS's regularisation as the default and SSimp's as options:

| option | default | meaning | from |
|---|---|---|---|
| `--window`, `--buffer` | 500 kb, 125 kb | variants of a window are imputed from the measured variants of the window and the buffers | RAISS |
| `--ridge` | 0.1 | added to the diagonal of the measured-measured LD matrix | RAISS |
| `--eigen-threshold` | 0.1 | eigen-directions below this fraction of the largest eigenvalue are dropped | RAISS |
| `--min-typed`, `--min-r2` | 4, 0.6 | windows with fewer measured variants are skipped; imputed variants below the predicted r2 are not written | RAISS |
| `--shrink` | 0 | correlations multiplied by `1 - s`; `'2/sqrt(n)'` uses the panel size | SSimp |
| `--varying-n` | none | `dep` / `ind`: correct for measured variants with different sample sizes | SSimp |
| `--scale` | unit | imputed Z divided by `sqrt(R2)` with `N` = largest `N` in the window x `R2`; `raw` writes the conditional mean | SSimp (effective N), FUSION (unit variance) |

RAISS could not be installed where this was developed, so its exact behaviour (how its
eigenvalue threshold is scaled, its handling of LD blocks, its final rescaling) has not been
compared; the defaults follow its documentation.

## What makes it fast (`../falconer/impute.py`)

**1. No stored LD.**  With standardised panel genotypes `X` (rows = variants, `n` people),
`C = X X' / (n - 1)`, so every quantity is a product with `X`.

**2. The smaller Gram matrix.**  The decomposition of the measured-measured matrix
`C_oo = X_o X_o' / (n - 1)` is taken from `p_o x p_o` when few variants are measured, and
from the `n x n` matrix `X_o' X_o / (n - 1)` otherwise (same non-zero eigenvalues):

```python
if w_oo is not None or po <= n:
    s, V = sla.eigh((Xo @ Xo.T) / (n - 1))            # p_o x p_o
    A = ((Xm @ Xo.T) / (n - 1)) @ V                    # C_mo V
else:
    s0, U = sla.eigh((Xo.T @ Xo) / (n - 1))            # n x n: dense GWAS cost n^2 p_o, not p_o^3
    A = (Xm @ U) * np.sqrt(s0 / (n - 1))               # C_mo V without ever forming C_mo or V
```

**3. Everything in the eigenbasis, so traits are almost free.**  With `f = 1 / (s + ridge)`
on the kept directions, `mean = A (f * V' z)` and `R2 = (A * A) f`.  Neither `A` nor `f`
depends on the trait: for `T` traits `V' Z` is one product and the means one more.

```python
proj = self.Vt @ Z2                                    # r x T
mu = self.A @ (self.f[:, None] * proj)                 # p_m x T
```

**4. Traits grouped by what they measured.**  Within a window, traits with the same set of
measured variants share the decomposition; the genotypes are decoded once for all groups.

## Benchmark against RAISS

Evaluation task `eval/tasks/12_impute` (one exclusive node; 489-person 1000 Genomes panel;
20% of the studies' variants hidden as truth; RAISS 4.0.1 with its PLINK-computed LD):

| set | RAISS | `falconer impute`, 1 core | 8 cores | peak memory |
|---|---:|---:|---:|---:|
| 5 studies, chromosome 22 | 428 s | 16.6 s (26x) | 9.0 s (48x) | 1.9 GB -> 0.25 GB |
| 3 studies, chromosomes 21 and 10 | 1,621 s | 47.8 s (34x) | 25.2 s (64x) | 3.3 GB -> 0.50 GB |
| 16 studies, chromosome 22 | 1,269 s | 45.1 s (28x) | 26.2 s (49x) | 1.9 GB -> 0.36 GB |

The results are not RAISS's: RAISS keeps only LD pairs with r2 > 0.4 within its LD blocks,
`falconer impute` uses the full LD of the window.  At the same threshold (predicted r2 >=
0.6) it imputes 73-79% of the hidden variants against 17-18%, with a correlation to the
hidden Z of 0.970-0.979 on the variants both programs impute (RAISS 0.967-0.972) and
0.938-0.953 over all the variants it imputes; the slope of hidden on imputed Z is 1.01-1.02
(RAISS 0.95-0.98).  Sixteen studies measured at different variants cost 45 s in one call
against 81 s as sixteen calls.

## Assumptions and limits

* The panel must match the study's ancestry; `R2` is the quality predicted from the panel
  and is optimistic when it does not.
* Windows are fixed in base pairs; LD blocks are not used.
* `--varying-n` forces the `p_o x p_o` path and one decomposition per distinct vector of
  sample sizes, so it is slower for dense studies.
* Strand-ambiguous variants are dropped unless `--keep-ambiguous`.

## Tests

```bash
python3 sumstats/tests/selfcheck.py     # simulated panel + GWAS: against a dense reference, calibration
```
