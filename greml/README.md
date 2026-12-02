# falconer greml

> **Suite unification (Nov 2026).** With `--solver eigen` and one trait, the starting point
> is the optimum found by the suite's shared single-kinship REML (`../falconer/reml.py`, also
> used for cis-heritability in `falconer twas` and `falconer mesc`); falconer greml's own iteration then
> confirms it and supplies the standard errors.  Other solvers and modes are unchanged.

Fast REML estimation of variance components (SNP heritability, partitioned heritability,
genetic correlation) from individual-level data with **dense GRMs**, any number of
components, one or more traits, and fixed-effect covariates. It reads the same inputs and
writes the same output files as [MPH](https://github.com/jiang18/mph) (v0.55.1), which is
the baseline it was developed against, and adds:

* a faster path to the same REML estimates: 1.2–2.7× for one trait, 2.4–9.6× for two
  traits jointly and 2.1–2.6× for ten traits in one run, on the same node with the same
  BLAS (see [Benchmarks](#benchmarks)),
* about 4× less Monte-Carlo error in the estimates for the same number of random probes
  (0.026 vs 0.107 standard errors from the exact REML solution), an exact mode, and a
  self-reported Monte-Carlo error,
* many-trait modes (`--each_trait`, `--pairwise`, `--solver eigen`) that share the GRMs
  and everything computed from them across traits, including traits with different
  missing individuals,
* REML for **0/1 traits and censored survival times** (probit, logit, Cox) that does not
  have the bias of the usual PQL / Laplace mixed-model fits: the same AI-REML engine
  applied to a *marginal* working response, unbiased in population samples in every
  experiment — together with the explanation, and a demonstration, of why PQL and
  Laplace estimates of these heritabilities are biased towards zero
  ([Non-Gaussian outcomes](#non-gaussian-outcomes)). PQL (GMMAT/SAIGE-type) is available
  on the same engine.

Everything below was measured on simulated cohorts of 5k–100k individuals built from 1000
Genomes haplotypes (`sim/simulate_cohort.py`); nothing in the code is tuned to those
cohorts.

## In plain words

GREML asks how much of the variation in a trait is explained by how genetically similar
people are. The computer has to repeatedly "divide" by an n × n matrix `H` that mixes the
genetic-similarity matrices (GRMs) in the currently guessed proportions, and to measure
how strongly `H` responds to each proportion (a *trace*). For 40,000 people that matrix
has 1.6 billion entries, so every operation on it is expensive.

MPH already avoids the worst of it: instead of computing the traces exactly it throws
~100 random vectors at the matrix and averages. falconer greml keeps that idea and removes
work around it:

1. **Don't redo what doesn't change.** The random vectors never change, so the products
   "GRM × random vectors" are computed once, not at every iteration.
2. **Ask a cheaper question for the curvature.** To decide the next step MPH estimates a
   matrix of second derivatives with the random vectors (K GRMs × 100 vectors × a solve,
   every iteration). falconer greml uses the *average-information* matrix, which needs K + 1
   vectors instead of 100 × K.
3. **Make each random vector count for more.** For each vector we also compute two
   quantities whose true average we know exactly. Their observed deviation from that
   known average tells us how "unlucky" the vector was, and we subtract it. The answer is
   then about as accurate as if we had used ten to a few hundred times more plain vectors.
4. **Touch memory as little as possible.** GRMs stay in the compact triangular,
   single-precision form they have on disk; `H` is built in one sweep over all GRMs.
5. **When many traits share the same people, share everything that does not depend on
   the trait** — the file reading, the random-vector products, and (for one GRM) a single
   eigendecomposition after which each further trait or pair of traits costs milliseconds.
6. **For yes/no and time-to-event outcomes, do not predict each person's genetic value
   first.** The standard mixed-model approximations predict a genetic value for every
   person from a single yes/no (or one event time) and are then misled by the fact that
   one such outcome can never look "more variable than expected"; they report too little
   heritability unless there are far more people than independent SNPs. falconer greml instead
   turns each outcome into a number that says how surprising it is given the covariates
   alone, works out exactly how such numbers co-vary between people of given genetic
   similarity, and then runs the same REML as for a quantitative trait on them.

The estimates are the same REML estimates as MPH's up to the Monte-Carlo noise of the
random vectors, which is smaller in falconer greml (1–6% of a standard error, 7% at worst in
our runs) than in MPH (about 10%, 27% at worst).

## Usage

```bash
falconer greml --reml --grm_list grms.txt --phenotype_file phen.csv --trait height \
    --covariate_file covar.csv --covariate_names all --num_threads 16 --output_file out
```

Options and file formats are MPH's (`--grm_list`, `--binary_grm_file`, `--keep`,
`--trait a,b` for a joint multi-trait model, `--error_weight_names`, `--heritability`,
`--num_random_vectors`, `--seed`, `--tol`, ...), and so are the outputs
(`.mq.vc.csv`, `.mq.cor.csv`, `.mq.iter.csv`, `.mq.blue.csv`, `.mq.py.csv`). GCTA binary
GRMs are also read. Additional options:

| option | meaning |
|---|---|
| `--solver direct` | Cholesky + explicit inverse: exact traces and likelihood (add `--double` for double precision). Default for n·T ≤ 12,000. |
| `--solver chol` | Cholesky + stochastic traces. Default above that. |
| `--solver pcg` | no factorisation: preconditioned conjugate gradients. Lowest memory; fastest when the GRM spectrum is benign, and the only option when a factor does not fit. |
| `--solver eigen` | one GRM, no error weights: eigendecompose once, then every analysis on the same individuals is exact and O(n). |
| `--each_trait` | one univariate model per trait in `--trait`, GRMs read once. |
| `--pairwise` | one bivariate model per pair of traits. |
| `--common_individuals` | restrict the above to individuals with all traits observed, so that they share one set (required for sharing an eigendecomposition). |
| `--prevalence K` | 0/1 trait analysed linearly: also report liability-scale h² (Lee et al. 2011). With `--binary`: the sample is case–control with population prevalence K (REML remains biased under ascertainment, see below). |
| `--binary logit\|probit` | logistic / probit mixed model for a 0/1 trait; h² on the underlying (liability) scale. |
| `--cox_event COL` | Cox mixed model; `--trait` is the follow-up time, `COL` the event indicator. |
| `--estimator reml\|pql` | for the two options above: `reml` (default) = REML on the marginal working response; `pql` = penalised quasi-likelihood + AI-REML (GMMAT-equivalent null model, biased for h²). |
| `--init he\|mph` | start from exact Haseman–Elston estimates (default; replaced by an even genetic / residual split when they leave less than 10% residual variance) or MPH's `--heritability` split. |

Requirements: Python ≥ 3.9, numpy, scipy, pandas, a C compiler (the kernel
`fastgreml/_kernel.c` compiles itself on first use, with OpenMP where available).
`python3 tests/smoke_test.py` simulates a small cohort and checks every solver and mode
against the exact one (about a minute; passes on Linux/x86-64 with MKL and on macOS
without). **Install MKL** (`pip install mkl`)
or point `FASTGREML_MKL` at a `libmkl_rt.so`: see [BLAS matters](#6-blas-matters).

### From Python, without files

`falconer.greml` runs the same analysis on matrices in memory and returns every number
the program writes as one record (after `pip install -e .` at the repository root, or with
the root on `PYTHONPATH`):

```python
from falconer import greml
G = greml.GRMSet.from_arrays([K1, K2, K3], wt=snp_counts, n_threads=4)  # (n, n) arrays or packed triangles
res = greml.fit(G, y, X, grm_names=['common', 'lowfreq', 'rare'])     # X without an intercept: fit adds one
res.table()                           # Estimate('var[common]', est, se, 'var', 'common', ()), ..., ('h2', ...)
res.get('h2', 'rare'), res.get('enrichment', 'rare'), res.get('beta', 'intercept')
res.var, res.cov, res.pve, res.rg, res.beta, res.history, res.to_dict()

eig = greml.eigen(K)                  # one GRM, many phenotypes: decompose once,
greml.h2_eigen(y, X, eig=eig)         # then O(n^2) each (the suite's falconer.reml)
```

Every solver of `fit` runs the AI-REML iterations described below and reports standard
errors from the average-information matrix; `h2_eigen` (profile search and Newton steps)
reports the same kind by default (`se='ai'`, or `se='observed'`). Enrichment is reported
only for GRMs given with their SNP counts (`wt`) and none indefinite. The GRMs and, unless
`double=True`, the working matrix are single precision: see the docstring of `fit`.

The arithmetic after the fit lives in `fastgreml/analysis.py` (`summarize`) and serves
both; the output files only format it. Indefinite components (an offspring-parent cross
term) are fitted by `fit`, which only needs the total covariance to be positive definite;
`eigen` / `h2_eigen` refuse them. See the docstring of `falconer/greml.py`, and
`tests/api/test_greml_api.py`.

### Building the GRMs: `falconer grm` and `falconer.grm`

```bash
falconer grm --bfile geno --out grm/all --threads 16                          # GCTA files: .grm.bin/.grm.N.bin/.grm.id
falconer grm --bfile geno --out grm/ldms --maf-bins 0.01,0.05 --format mph    # one GRM per MAF class, + grm/ldms.grm_list.txt
falconer grm --bfile geno --out grm/loco --loco                               # grm/loco.loco<chr>.grm.*: chromosome <chr> left out
falconer greml --reml --grm_list grm/ldms.grm_list.txt --phenotype_file phen.csv --trait y --output_file out
```

```python
from falconer import grm, greml, geno
bed = geno.Bed('geno')                                     # or (packed, n), or an (n, m) dosage matrix
G = grm.build(bed, classes=annot_labels, n_threads=16)    # GRMSet: one GRM per class, wt = SNP counts
res = greml.fit(G, y, X)                                   # enrichments reported (wt are SNP counts)
Gc = grm.build(bed, loco=True)                             # {chromosome: GRMSet without it}
grm.write(G, 'grm/annot', format='mph')
```

`K = Z Z' / D`, `Z` the A1 dosages centred at `2p` and scaled by `[2p(1-p)]^(alpha/2)`,
`D = sum [2p(1-p)]^(1+alpha)` over the SNPs polymorphic among the individuals used (`D` = the
number of SNPs at the default `alpha = -1`); in-sample `p`, or given ones (`freq=`,
`--read-freq` with a PLINK `.afreq` / `.frq`, alleles aligned to the `.bim`).  Several classes of
SNPs (`classes=`, `--partition SNP CLASS`, `--maf-bins`: GCTA `--make-grm-part`, GREML-LDMS) and
leave-one-chromosome-out (`--loco`, from per-chromosome partial products of the same pass:
`K_-c = (S - S_c) / (D - D_c)`) come from one pass over the genotypes.  Each class is normalized
over its own SNPs, so the classes weighted by their SNP counts add up to the GRM of their union.

Missing calls: `--missing mean` (default) counts a missing call as `2p` (standardized value 0)
with one denominator for every pair, as popstatgensim, MPH's documentation and h2est assume (it
keeps the aggregation over classes exact); `--missing pairwise` is GCTA's convention, each pair
divided by the number of SNPs called in both (written to `.grm.N.bin`), at the cost of a second
product over the SNPs that have missing calls.  `--format mph` keeps each GRM's SNP count in the
file (the normalizer of an MPH `.grm.bin`), which `falconer greml` needs to report enrichments;
GCTA files are read with normalizer 1.

How it runs: SNPs are decoded straight from the 2-bit codes into float32 standardized values
through a four-entry table per SNP (`falconer/_grm.c`, OpenMP over SNPs), in blocks of about
128 MB; each block's product is formed with BLAS `sgemm` in column tiles of the lower triangle
and added into the packed triangle (2n² bytes per GRM: the layout `GRMSet` and MPH files use),
so no `n x n` matrix is ever held.  Accumulation is float32 across blocks, as GCTA and MPH
(`double=True` / `--double` accumulates in float64).

Agreement, on simulated data (`tests/api/test_grm_api.py`, `tests/grm_selfcheck.py`,
`bench/grm_vs_popstatgensim.py`):

| reference | setting | max \|difference\| |
|---|---|---|
| explicit NumPy computation | dense, `Bed`, `(packed, n)`; alpha -1, 0, -0.5; both missing modes; classes; LOCO; given frequencies; subsets of individuals | < 2e-6 (float32 rounding) |
| GCTA 1.95 `--make-grm` (400 individuals, 3,000 SNPs, 1% missing calls) | `--missing pairwise` | `.grm.bin` 4.2e-7; `.grm.N.bin` and `.grm.id` identical |
| MPH 0.55 `--make_grm` (same panel) | `--missing mean` | 4.9e-7 once missing calls are read as MPH reads them (as heterozygotes: MPH decodes code 01 as one copy); identical without missing calls |
| popstatgensim `grm` / `grm_partition` (2,000 individuals, 6,000 SNPs) | alpha -1 and 0, MAF classes, LOCO over 10 chromosomes | 3.3e-7 (1.2e-6 on a 17-SNP class) |
| popstatgensim `grm` (20,000 individuals, 50,000 SNPs) | alpha -1 | 3.3e-7 (256 rows and the full diagonal compared) |

Time and memory, 20,000 individuals (10,000 sibling pairs) x 50,000 SNPs, 4 threads, on a
shared node (`bench/grm_vs_popstatgensim.py`, `/usr/bin/time -v`):

| | one GRM | peak memory above the inputs | whole process |
|---|---|---|---|
| popstatgensim `grm` (float64 `n x n` accumulator) | 120.9 s | 10.0 GB | 14.1 GB |
| `falconer.grm.build` | 110.2 s | 1.15 GB | 3.0 GB |
| `falconer.grm.build`, two MAF classes | 101.7 s | 1.9 GB | |

The same panel written as a PLINK fileset, whole commands back to back (4 threads, reading
the .bed and writing the GCTA files included; `/usr/bin/time -v`):

| command | wall time | peak memory |
|---|---|---|
| GCTA 1.95 `--make-grm` | 176.6 s | 4.0 GB |
| MPH 0.55 `--make_grm` | 164.6 s | 3.6 GB |
| `falconer grm --missing pairwise` (GCTA's GRM, max \|difference\| 3.6e-7) | 59.9 s | 1.4 GB |

The node was shared with other jobs and the same Falconer computation took between 57 and
110 s across runs, so the times are indicative; the memory figures are not affected.
Against popstatgensim the arithmetic is the same (`n² m` single-precision multiply-adds through
BLAS, 99% of the time), so the time is about the same; what changes is memory: a GRM is accumulated in the
packed float32 triangle it is returned in (2n² bytes) instead of a float64 `n x n` matrix plus
a float32 product (12n² bytes), and leaving each of C chromosomes out costs C + 1 triangles
(popstatgensim: C + 1 float64 `n x n` matrices, 35 GB at this size with 10 chromosomes).

### Family and assortative-mating matrices: RDR and the DGRM

```bash
falconer grm --bfile fam --out grm/rdr --rdr                  # grm/rdr.{o,p,op}.grm.*: offspring with both parents (.fam PAT/MAT) in the fileset
falconer grm --bfile kids --out grm/rdr --rdr --parental-sum imp/run   # parental sums from a fam_impute.v1 fileset (falconer fam-impute --out imp/run)
falconer grm --bfile geno --out grm/am --dgrm                 # grm/am.grm.* and grm/am.dgrm.grm.* (between-chromosome DGRM), + grm_list
falconer grm --bfile geno --out grm/amg --dgrm genome_wide
falconer grm --bfile sim --out grm/ams --dgrm --dgrm-chrom-per-snp    # independent sites: every SNP its own chromosome
falconer greml --reml --grm_list grm/am.grm_list.txt --phenotype_file phen.csv --trait y --output_file out   # DGREML
```

```python
from falconer import grm, greml
R = grm.rdr(bed, mother_rows, father_rows)         # (n,) row indices into bed, -1 = unknown
R = grm.rdr(kids, mother_geno, father_geno)        # aligned genotypes: packed or dense (0-2, imputed allowed, NaN missing)
R = grm.rdr(kids, parental_sum=par_sum)            # aligned (n, m) parental sums, 0-4 scale (e.g. imputed)
R = grm.rdr(kids, parental_sum=(sums_mt, target_of))   # (m, t) sums per target + (n,) target of each row: full sibs share a column
D = grm.dgrm(bed, with_grm=True)                   # GRMSet [grm, dgrm]; method='genome_wide' for H = G G - (n/M) G
res = greml.fit(D, y, X)
```

**RDR** (Young et al. 2018; popstatgensim's `rdr_grms`): with the offspring standardized as
`Z_o = (x_o - 2p_o) / sqrt(2p_o(1-p_o))` and the parental sum `g = x_mother + x_father` as
`Z_p = (g - 4p_par) / sqrt(2p_par(1-p_par))`, over the `M` SNPs polymorphic in both,
`R_oo = Z_o Z_o' / M`, `R_pp = Z_p Z_p' / (2M)`, `R_op = (Z_o Z_p' + Z_p Z_o') / (2M)` (indefinite).
All three come from one pass: each block of SNPs is decoded once for the offspring and once
per parent, and the three products go into packed float32 triangles, the cross term as two
tile products into one triangle. Parents can be given as row indices into the same genotypes,
as aligned genotypes (packed or dense, of different kinds if needed), or as aligned parental
sums. The matrices depend on the parents only through `g`: a missing parental call counts as
`2p_par`, and an imputed pair given as mother = father = the expected mean parent (what snipar
returns when neither parent is observed) gives the right matrices. `fam_impute`'s parental sums
come in compactly: `parental_sum=(values_mt, target_of)` takes the SNP-major `(m, t)` array of
one column per target (full sibs share one; float32, a memmap, or uint16 fixed point) and the
target of each genotype row, and expands the targets to offspring block by block, so sibs are
never duplicated in memory or on disk. `falconer grm --rdr --parental-sum PREFIX` reads a
`fam_impute.v1` fileset that way: probands are aligned to the `.fam` by FID and IID, SNPs to the
`.bim` by ID (swapped A1/A2 use `4 - s`, other allele disagreements are refused), and the
result equals the in-memory and the dense computations.

**DGRM** (Zhang et al. 2025, DGREML): the between-chromosome matrix the paper recommends and
the authors' makeDGRM writes, `B = (S S - sum_c S_c S_c) / (n M^2)` scaled to mean diagonal
`1 - sum_c pi_c^2`, or the genome-wide `H = G G - (n/M) G` scaled to mean diagonal 1. makeDGRM
and popstatgensim compute one `n^3` product `S_c S_c` per chromosome, which is fine for 22
autosomes but grows linearly with the number of chromosomes (simulations with thousands of
chromosomes, or independent sites). Falconer uses `S_c S_c = Z_c (Z_c'Z_c) Z_c'` (cheaper when a
chromosome has fewer SNPs than a third of the sample, and batched over small chromosomes),
or, when `M` is small next to `n`, `Z (R - R_within) Z'` with no `n^3` term at all; the cost
then grows with the number of SNPs, not with the number of chromosomes. The derivation and
cost model are in [`docs/dgrm.md`](../docs/dgrm.md).

Agreement and time, on cohorts simulated with popstatgensim (children of unrelated founder
couples, sibling pairs, linked maps; `bench/family_grms_vs_refs.py`; 4 threads on a shared
node, so times are indicative; memory is the peak above the inputs of the call):

| matrix | panel | popstatgensim | makeDGRM | Falconer | max \|difference\| |
|---|---|---|---|---|---|
| RDR (three matrices) | 4,000 children, 20,000 sites | 12.0 s, 0.66 GB | | 4.7 s, 0.64 GB | 3.3e-7 (psgs) |
| RDR (three matrices) | 10,000 children, 20,000 sites | 96.5 s, 4.2 GB | | 41.2 s, 1.3 GB | 3.1e-7 (psgs) |
| DGRM between chromosomes | 4,000 children, 20,000 sites, 22 chromosomes | 21.2 s, 0.79 GB | 147.6 s (whole program) | 10.8 s, 0.52 GB | 2.2e-7 (psgs), 1.2e-7 (makeDGRM) |
| DGRM genome-wide | same | 2.7 s, 0.64 GB | | 3.6 s, 0.43 GB | 3.1e-7 (psgs) |
| DGRM between chromosomes | 2,000 children, 20,000 sites, 2,000 chromosomes | 816 s, 0.20 GB | about 25 min (estimated) | 3.4 s, 0.41 GB | 6.4e-8 (psgs) |
| DGRM between chromosomes | 4,000 children, 20,000 sites, 2,000 chromosomes | (about 2 h by its cost) | | 12.4 s, 0.55 GB | |
| DGRM between chromosomes | 4,000 children, 20,000 sites, one per chromosome | (refuses an unlinked map) | | 21.0 s, 0.68 GB | |
| DGRM between chromosomes | 10,000 children, 20,000 sites, 22 / 20,000 chromosomes | | | 81.0 / 86.3 s, 1.4 GB | |

The API tests (`tests/api/test_grm_family_api.py`) check every input form and both DGRM
strategies against the dense reference constructions to float32 rounding (< 2e-6), and
`tests/grm_selfcheck.py` checks the command's files against the API and, with
`MAKEDGRM=/path/to/makeDGRM`, against the authors' program (built from the Zenodo source).
The RDR products are single precision, as `grm.build`. The DGRM is computed in double
precision from float32-decoded genotypes, like makeDGRM and popstatgensim. Its genome-wide
form spends its time on the `n^2 M` product in float64, where popstatgensim uses float32,
hence the slightly longer time there.

## What is different from MPH, and why it is faster

MPH is already a careful implementation (Fisher scoring ≡ iterated MINQUE, one
single-precision Cholesky per iteration, stochastic traces, trust-region steps). Profiling
it at n = 20k–40k showed where its time goes: reading and unpacking the GRMs, one
Cholesky per iteration, and — dominating as K or the number of traits grows — the
stochastic Fisher matrix, which needs `G_i × (100 solved probes)` for every GRM at every
iteration. falconer greml keeps MPH's parameterisation, objective, trust-region logic and
convergence rule, and changes how each iteration's ingredients are obtained.

### 1. Average information instead of a stochastic Fisher matrix

The Fisher matrix `F_ij = ½ tr(P G_i P G_j)` costs K products of a GRM with 100 solved
probe vectors per iteration. The average-information matrix
`AI_ij = ½ (G_i Py)' P (G_j Py)` has the same expectation at the optimum and needs one
vector per parameter:

```python
# fastgreml/reml.py  (Model.average_information)
D[sg, col] = ev['GP'][i][:, k]            # G_i (P y): one packed mat-vec per GRM, already
...                                       # computed for the gradient
S  = sv.solve(D, tol=max(sv.tol, 1e-4))   # H^-1 D : K+1 right-hand sides, loose tolerance
PD = S - ev['SX'] @ (ev['Winv'] @ (ev['SX'].T @ D))
AI = 0.5 * (D.T @ PD)
```

Standard errors come from `AI⁻¹` (plus the Monte-Carlo variance of the gradient, see 3).

### 2. Probe products computed once; exact `tr(G_i G_j)` in one sweep

The gradient needs `tr(P G_i) ≈ mean_k z_k' P G_i z_k`. Writing it as
`(P z_k)' (G_i z_k)`, the second factor never changes, so `G_i Z` is computed once per
GRM (one `sgemm` pass over unpacked column tiles) and reused by every iteration, by every
trait on the same individuals, and by the preconditioner (5). The same pass yields
`G_i X` and `G_i y`, which together with the exact Gram matrix give an **exact**
Haseman–Elston starting point — typically within one or two REML iterations of the
optimum.

Two safeguards keep the number of factorisations down when that start is poor (found on a
structured cohort where Haseman–Elston put 97% of the variance on the genetic component
against a REML estimate of 74%: 9 factorisations where MPH needed 3, and a failure at the
boundary in `--each_trait` mode). (i) A moment estimate with less than 10% residual
variance is not used as it is: its split between the genetic components is kept and the
start is an even genetic / residual split. (ii) Trial steps are accepted on the actual
change of the log-likelihood, which is exact whenever `H` was factorised (MPH's test is a
gradient-based approximation), and a step may not remove more than 90% of a residual
variance, so no factorisation is spent on a point where `H` is singular. On that cohort
all 20 analyses then take 2–3 iterations (52 factorisations in total; MPH: 56 iterations).

`tr(G_i G_j)` for all pairs is one cache-blocked sweep (each column chunk stays in L2
while the K(K+1)/2 dot products are taken), i.e. the memory traffic of reading each GRM
once instead of K times:

```c
/* fastgreml/_kernel.c  (fg_gram) */
for (int64_t i0 = 0; i0 < len; i0 += CH) {            /* CH = 2048 entries of one column */
    for (int a = 0; a < K; a++) {
        const float *x = G[a] + off + i0;
        for (int b = 0; b <= a; b++) {
            const float *y = G[b] + off + i0;
            ... s0 += x[i] * y[i]; ...                 /* 4 accumulators, vectorised */
            A[a * K + b] += 2.0 * (s0 + s1 + s2 + s3);
```

### 3. Control variates: more accuracy from the same probes

For every probe we also evaluate two statistics that cost nothing extra and whose
expectations are known exactly: `z' G_i z` (mean `tr G_i`) and `z' H G_i z` (mean
`tr(H G_i)`, from the Gram matrix). Because `P` is close to a low-degree polynomial in
`H`, they are strongly correlated with the unknown `z' P G_i z`; regressing them out
removes most of the Monte-Carlo error. A further exact identity,
`Σ_p θ_p tr(P ∂H/∂θ_p) = nT − rank(X)`, removes one more component.

```python
# fastgreml/reml.py  (Model.evaluate)
Cc   = np.column_stack([ctrl0[p] - ctrl0[p].mean(), ctrl1[p] - ctrl1[p].mean()])
beta = np.linalg.lstsq(Cc, samples[p] - samples[p].mean(), rcond=None)[0]
err  = np.array([ctrl0[p].mean() - mu0[p], ctrl1[p].mean() - mu1[p]])   # known means
tr[p] -= beta @ err
...
tr *= self.dof / float(theta @ tr)        # sum_p theta_p tr(P dH_p) = nT - rank(X), exactly
```

The residual of that regression gives the Monte-Carlo SD of each trace; it is propagated
to the estimates, printed ("Monte-Carlo error of the estimates: x% of their standard
error") and added to the reported standard errors.

### 4. Packed single-precision kernels; `H` built in place

A GRM stays as its lower triangle in single precision (2n² bytes, the layout of an MPH
`.grm.bin`). BLAS has no threaded/vectorised routines for packed storage, so a small C
kernel provides the handful that REML needs: `H = Σ_k c_k G_k (+ diagonal)` in one sweep
written directly into (a block of) the matrix to be factorised, packed symmetric
mat-vecs, tile unpacking for `sgemm`, `Σ_ij A_ij G_ij`, subsetting.

```c
/* fastgreml/_kernel.c  (fg_lincomb_f): one destination column stays in cache while the
   K source columns stream through it */
for (int64_t j = 0; j < n; j++) {                 /* omp parallel for */
    float *h = H + j * ld + j;
    for (i = 0; i < len; i++) h[i]  = c0 * g0[i];
    for (k = 1; k < K; k++)   for (i = 0; i < len; i++) h[i] += c[k] * g[k][i];
    if (dadd) h[0] += dadd[j];
}
```

Files are read with parallel `pread` straight into the packed arrays (no n × n
intermediate), and `--each_trait` / `--pairwise` subset the in-memory GRMs instead of
re-reading them.

### 5. Three solvers behind one interface

* `direct` — `potrf` + `potri`; traces are exact (`Σ_ij (H⁻¹)_ij G_ij`). The reference.
* `chol` — `potrf`, then `potrs` for `[X, y, probes]`. When a new factorisation is
  expensive relative to solves (two-trait models, large n) the previous factor is kept and
  used as a CG preconditioner for the next `H` ("factor once, then refine"; consecutive
  `H` differ little, so 4–5 CG steps suffice). The choice is made at run time from the
  measured cost of the last factorisation and solve, not from a size threshold.
* `pcg` — no factorisation: all right-hand sides in one block CG (one `ssymm` per step,
  converged columns dropped), warm-started from the previous iteration. The
  preconditioner is block-Jacobi plus a randomised **Nyström** term built from the probe
  products already in memory (`A Z` is a free sketch of the range of the genetic
  covariance `A`), which deflates the large eigenvalues created by population structure:

```python
# fastgreml/reml.py  (PCGSolver._nystrom):  M = D + Y C^+ Y',  Y = A Z,  C = Z'A Z
lam, V = np.linalg.eigh(0.5 * (C + C.T));  keep = lam > 1e-5 * lam[-1]
Yt = Y @ (V[:, keep] / np.sqrt(lam[keep]))
DY = self._jacobi(Yt)
Sinv = np.linalg.inv(np.eye(Yt.shape[1]) + Yt.T @ DY)          # Woodbury, r x r
# apply:  Z = D^-1 R;  Z -= DY @ (Sinv @ (DY.T @ R))
```

  In the simulated cohorts this term saves only 10–15% of the CG products (see
  [limits](#assumptions-limits-and-what-is-not-general)).

### 6. BLAS matters

This is not an algorithmic gain, but it decided whether the Cholesky path was faster or
slower than MPH: with the OpenBLAS bundled in the scipy wheels, `spotrf` at n = 20k took
4.0 s and `spotrs` with 111 right-hand sides 1.2 s; MKL (which MPH links) takes 2.0 s and
0.16 s on the same node. `fastgreml/linalg.py` therefore calls MKL through `ctypes` when
it finds one and falls back to scipy otherwise. All benchmarks below use MKL for both
programs.

### 7. Two or more traits

The joint model has covariance `H = Σ_blocks E_gk ⊗ (θ_gk,1 G_1 + … + θ_gk,e R_gk)` with
T(T+1)/2 × (K+1) parameters (MPH's parameterisation and output). Everything above
carries over block-wise: the same probe products serve all blocks, cross-trait blocks are
written symmetric directly into the 2n × 2n matrix, and AI needs T(T+1)/2·(K+1)
right-hand sides where the stochastic Fisher matrix needs 100 × that many products. This
is where the gain over MPH is largest.

### 8. Many traits

* `--each_trait`: GRMs are read once and the probe products `G_i Z` and the Gram matrix
  are computed once **for all traits, whatever their missingness**. A trait with missing
  individuals is not analysed on gathered sub-GRMs (that would redo everything); it is
  fitted on the full matrices with those individuals masked out, which is algebraically
  the same model: with `W = diag(observed)`, `H⁻¹` on the observed set is
  `W (W A W + σ²I)⁻¹ W`, and what the trace estimator needs follows from the stored
  full-sample products and the few GRM columns of the missing individuals:

```python
# fastgreml/reml.py  (Model._derive):  G (W Z) = G Z - G[:, miss] Z[miss]
cols = [self.grms.columns(i, idx) for i in range(K)]         # n x (#missing) per GRM
GZ[i] -= cols[i] @ Zm
T1[i, j] += sum(cols[i] * cols[j]);  T2[i, j] += sum(cols[i][miss] * cols[j][miss])
...
self.S = b['S'] - 2.0 * T1 + T2      # tr(G_i G_j) of the sub-GRMs: all - 2 (all,miss) + (miss,miss)
```

  Per trait that leaves one streaming pass per GRM for `G_i [X, y]` and the iterations
  themselves. (Traits observed in < 80% of the loaded individuals fall back to
  subsetting, where the smaller factorisation wins.)
* `--pairwise`: all T(T−1)/2 bivariate models in one run.
* `--solver eigen` (one GRM, homoscedastic errors): rotate once by the eigenvectors of
  the GRM; `H` becomes block diagonal with one T × T block per eigenvalue, so solves,
  **exact** traces and the likelihood cost O(nT³) per iteration (the classical
  EMMA/FaST-LMM/GEMMA trick, here inside the same optimiser and for any T):

```python
# fastgreml/reml.py  (EigenSolver.factor)
M[:, g, k] = M[:, k, g] = c[0] * s + e * m.rmat[:, l]     # n small T x T matrices
self.Minv = np.linalg.inv(M);  self.logdet = np.sum(np.log(np.linalg.eigvalsh(M)))
```

  Missing data defeat it (each distinct set of individuals needs its own
  eigendecomposition), hence `--common_individuals`.

## Accuracy

"Exact" below is `--solver direct --double` (no random probes, double precision).

**Same optimum as MPH, with less Monte-Carlo noise.** Ten traits (h² 0.13–0.59), six
GRMs, n ≈ 19.4k, 100 probes each; difference from the exact REML estimate in units of
its standard error, over all 70 variance components (`bench/accuracy_table.py`):

| | RMS difference | largest difference | reported SE / exact SE |
|---|---|---|---|
| MPH | 0.107 | 0.27 | 1.006 |
| falconer greml `chol` | 0.026 | 0.073 | 1.0005 |
| falconer greml `pcg` | 0.026 | 0.073 | 1.0005 |

The standard errors agree as well, i.e. average information and MPH's stochastic Fisher
information give the same uncertainty here.

**What the control variates buy** (error of the trace-based gradient step in units of the
standard error, against exact traces; `bench/trace_accuracy.py`):

| cohort | probes | plain Hutchinson (as MPH) | + control variates |
|---|---|---|---|
| n = 4.8k, K = 10 | 100 | 0.06 | 0.003 |
| n = 19.4k, K = 10 | 100 | 0.075 | 0.013 |
| n = 19.4k, K = 10 | 20 | 0.149 | 0.028 |
| QTL-MAS pedigree (MPH example), n = 3k, K = 5 | 100 | 0.07 | 0.031 |

Twenty probes with control variates beat one hundred without. The run-time estimate of
this error printed by falconer greml (1.3–1.5% of an SE at n = 19k, h² ≈ 0.2; 4–6% at n = 39k,
h² = 0.63) agreed with the measured one where both were available.

**Internal consistency** (`tests/smoke_test.py`, and the same checks at n = 5k): single vs
double precision, masked `--each_trait` vs separate runs on subsets, `eigen` vs `direct`
(univariate and bivariate) all agree to 5–6 significant digits; `chol` and `pcg` agree
with each other to well within their Monte-Carlo error; starting from MPH's initial values
or from the Haseman–Elston estimate gives the same optimum.

**Against simulation truth** (n ≈ 19.4k, one GRM, 10 traits): REML h² estimates were
0.227, 0.126, 0.193, 0.446, 0.601, 0.428, 0.508, 0.327, 0.219, 0.494 (SE 0.017–0.018) for
simulated values 0.187, 0.134, 0.194, 0.420, 0.589, 0.414, 0.479, 0.323, 0.178, 0.466.
This checks the estimator, not the implementation: MPH gives the same numbers.

## Benchmarks

All runs: Xeon Gold 6230 (2.1 GHz) nodes, 16 threads, MKL for both programs, wall time of
the whole program including reading the GRMs (page cache warmed first), MPH v0.55.1 built
from source with `g++ -O3` + Eigen + MKL. Cohorts are simulated from 1000 Genomes EUR
haplotypes (~200k SNPs; covariates: intercept, sex, age, age², 5 PCs). Each row is MPH
and falconer greml run back to back on the same node (`bench/cluster/pair.sh`). The cluster
was shared, so two sets are shown: a node reserved exclusively (one run each) and
ordinary shared nodes (mean of two runs each, one run for the last row; earlier code
version, same algorithms).
Every number is in `results/timings.tsv`.

**n = 19,376, trait q1 (h² ≈ 0.22)** — seconds

| model | MPH | falconer greml `chol` | falconer greml `pcg` | | MPH | `chol` | `pcg` |
|---|---|---|---|---|---|---|---|
| | *exclusive node* | | | | *shared nodes* | | |
| 1 GRM | 11.4 | 6.2 | 4.2 | | 10.2 | 6.1 | 4.4 |
| 6 GRMs (LD/MAF bins) | 19.8 | 10.0 | 8.8 | | 16.6 | 9.1 | 7.6 |
| 10 GRMs (random SNP sets) | 21.5 | 12.4 | 11.0 | | 20.4 | 12.2 | 10.7 |
| 22 GRMs (chromosomes) | 55.1 | 44.6 | 42.1 | | 41.6 | 23.1 | 24.5 |
| 2 traits, 1 GRM | 104.4 | 23.1 | 13.4 | | 57.0 | 23.9 | 13.7 |
| 2 traits, 5 GRMs | 156.6 | 26.7 | 16.3 | | 165.0 | 46.2 | 22.9 |

In the 22-GRM row on the exclusive node the 17.6 GB of GRMs did not stay in the page
cache: reading them took 15–19 s of falconer greml's time there, 6 s on the shared node.
Single runs are not exact even on the reserved node: the first job there timed the
10-GRM model at 28.4 s (MPH), 14.0 s and 12.6 s; the table shows the later job, and the
1-GRM row is the mean of two runs.

**n = 38,759, trait q1 (h² ≈ 0.63)** — seconds, exclusive node

| model | MPH | falconer greml `chol` | falconer greml `pcg` |
|---|---|---|---|
| 1 GRM | 82.2 | 46.6 | 38.6 |
| 6 GRMs | 118.6 | 71.5 | 72.1 |
| 10 GRMs | 149.0 | 83.0 | 76.8 |
| 2 traits, 1 GRM | 507.2 | 162.2 | 158.5 |

**n = 96,981, 1 GRM, trait q1 (h² ≈ 0.52)**

| | seconds, exclusive node | peak memory | seconds, paired run on a shared node | peak memory |
|---|---|---|---|---|
| MPH | not run | | 949 | 55 GB |
| falconer greml `pcg` | 271 | 50 GB | 376 | 37 GB |
| falconer greml `chol` (one factorisation, later iterations refined by CG) | 379 | 72 GB | 455 | 56 GB |

The paired run (MPH, then `pcg`, then `chol`, back to back in one job) landed on a node
shared with other jobs, so its absolute times are inflated and only the ratios are
meaningful: 2.5× (`pcg`) and 2.1× (`chol`). The estimates agree: h² = 0.5253 (SE 0.0044)
from MPH, 0.5247 (SE 0.0043) from falconer greml; simulated 0.529. (MPH's GRM construction
for this cohort took a further 51 minutes.)

**Ten traits, 6 GRMs, n = 20,000 (each trait missing a different ~3% of individuals)** —
exclusive node

| | seconds |
|---|---|
| MPH, ten runs | 180 |
| falconer greml `--each_trait --solver chol` | 84 |
| falconer greml `--each_trait --solver pcg` | 69 |

**All 45 trait pairs, 1 GRM, n = 3,690 individuals with all ten traits** — 8 threads:
`--pairwise --solver eigen` 13 s (1.7 s of it the eigendecomposition) against 209 s for
`--pairwise --solver direct --double`, with estimates identical to 6 digits. Ten
univariate models on the same data: 3.9 s vs 10.4 s. (MPH was not run on this set.)

**Peak memory** (GB, n = 19,376 / 38,759): 1 GRM 2.9 (MPH), 2.5 (`chol`), 2.5 (`pcg`) /
10.3, 12.9, 9.0; 10 GRMs 8.9, 9.0, 9.0 / 34.9, 40.3, 35.0; 2 traits + 1 GRM 6.9, 10.7,
5.2 / 27.1, 24.8, 14.3. `pcg` never holds a factor; `chol` in multi-trait models holds
the factor and the blocks of `H` when it refines instead of refactorising.

**Where falconer greml's time goes** (n = 19,376, 10 GRMs, `chol`, 13.3 s on the exclusive
node in the first job): reading GRMs 3.4 s, `G_i ×` probes 2.0 s, `G_i × [X, y]` 1.8 s
(since reduced),
Gram 0.5 s, two factorisations 3.7 s, solves 0.3 s, traces and AI 1.2 s. For one trait
and a handful of GRMs at n ≤ 40k, reading the files and the Cholesky factorisations —
which MPH also pays — are most of the run, which is why the gain there is below 2×. The
gain grows where MPH's stochastic Fisher matrix dominates (more traits, more
parameters) and where work can be shared (many traits).

**What limits `pcg`.** Its cost is (CG iterations) × (one `ssymm` per iteration). On the
20k cohort a solve took 6–10 iterations; on the 40k cohort at h² = 0.63, 15–33, and
`pcg` lost its advantage over `chol`. See the limits section for why this cohort is
probably pessimistic.

## Non-Gaussian outcomes

`--binary probit|logit` (0/1 traits) and `--cox_event` (censored survival times, Cox
proportional hazards) estimate the variance components of `g ~ N(0, Σ τ_k G_k)` on the
link / log-hazard scale, and the heritability `τ/(τ + s)` on the underlying scale with
`s = 1` (probit: the liability scale), `π²/3` (logit), `π²/6` (Cox, as COXMM). Both
estimators are REML on the engine above; they differ in what is linearised:

* `--estimator reml` (default): REML on the **marginal** working response. No PQL bias:
  unbiased in population samples in every experiment below. For probit without covariates
  it coincides with linear REML followed by the liability transformation.
* `--estimator pql`: penalised quasi-likelihood + AI-REML, the algorithm of GMMAT / SAIGE /
  GATE null models. Reproduces GMMAT to 6 digits. **Biased towards zero for
  heritability** — in our cohorts of n = 5k–20k by a factor of 7–20 for 0/1 traits and by
  25–35% for survival.

### Why PQL (and Laplace) estimates are biased

*In plain words.* A dense GRM gives every person a genetic value of their own. For a
quantitative trait that is harmless, because the leftover noise variance is a free
parameter. A yes/no outcome has no free noise variance: a coin with success probability p
has variance p(1 − p) whatever happens, so one outcome per person can never show
"more variability than expected". PQL and Laplace approximations work by first predicting
each person's genetic value from the data and then asking how variable the predictions
are. With one 0/1 outcome (or one possibly censored event time) per predicted value, that
question has two sources of answers: (a) pairs of genetically similar people having
similar outcomes — the real signal; and (b) each person compared with themselves, which
for a single Bernoulli or single-event outcome always answers "nothing here". The
approximation treats (b) as evidence that τ = 0. Evidence (a) grows with the number of
pairs times the squared relatedness, n²/M_eff (M_eff: effective number of independent
SNPs, of the order of 50–60 thousand for common variants; about 55 thousand in our
simulated cohorts, judging by the REML standard errors); pseudo-evidence (b) grows with
n. PQL is therefore right only when n ≫ M_eff — many people per independent genetic
effect — and at n = 5k–20k one is far on the other side.

*The same statement in formulas.* The REML score of the PQL working model
(`H = W⁻¹ + τG`, dispersion fixed at 1) splits into

    ½ Σ_i G_ii [(Py)_i² − P_ii]   +   ½ Σ_{i≠j} G_ij [(Py)_i (Py)_j − P_ij]
          diagonal                              pairs

`bench/pql_mechanism.py` (dense numpy, n = 2,000) fits PQL and prints the two parts at the
solution. They cancel, but the pair part is still positive there — the pairs ask for a
larger τ — and the diagonal part holds it down:

| model | n/M | simulated τ | PQL τ̂ | score at the PQL solution: diagonal / pairs | Newton step asked for at the true τ: diagonal / pairs |
|---|---|---|---|---|---|
| probit | 10 | 1.10 | 0.97 | −56 / +56 | −1.03 / +0.92 |
| probit | 1 | 0.98 | 0.25 | −76 / +76 | −1.14 / +0.30 |
| probit | 0.1 | 0.99 | 0.044 | −17 / +17 | −1.20 / +0.04 |
| Cox | 10 | 0.66 | 0.65 | −7.8 / +7.8 | −0.06 / +0.05 |
| Cox | 1 | 0.59 | 0.48 | −7.4 / +7.4 | −0.03 / −0.02 |
| Cox | 0.1 | 0.60 | 0.36 | −6.2 / +6.2 | −0.06 / +0.02 |

(means of three replicates; `results/pql_mechanism.txt`). For the probit model the picture
is stark: at the true τ ≈ 1 the diagonal asks for a step of −1.0 to −1.2 — "set τ to
zero" — whatever n/M is, and the pairs push back by an amount proportional to n/M. For
Cox the pull of the diagonal is weaker and the split at the true τ is small and not
clear-cut; there the dependence of the final estimate on n/M, below, is the evidence.

With G = I (no pairs at all) the diagonal equation of a logistic model,
`Σ (y_i − μ̂_i)² = Σ W_i/(1 + τW_i)`, holds at τ = 0, and to first order in τ its left side
falls below its right side as τ grows: the diagonal alone has its root at τ = 0. Dropping
the diagonal part from the update does not rescue PQL (`pql_mechanism.py 2000 3 pairs`):
the predicted effects then fit each person's own outcome, and in our runs τ ran to the
upper bound for probit and overshot for Cox at n/M = 0.1 (0.67–1.09 for 0.6). The linear
model is immune because its residual variance is a free parameter and absorbs the
diagonal.

*The decisive experiment* (`bench/bias_vs_nm.py`): n = 10,000 fixed, GRM from M
independent SNPs, outcomes simulated exactly from the fitted model (covariates included),
h² on the underlying scale 0.50 (probit, 20% prevalence), 0.40 (logit), 0.33 (Cox, ≈55%
events). Mean estimated h² (REML: 20 traits per cell; PQL: the first 5 of them):

| n/M | probit, true 0.50: REML / PQL | logit, true 0.40: REML / PQL | Cox, true 0.33: REML / PQL |
|---|---|---|---|
| 10 | 0.503 / 0.441 | 0.393 / 0.346 | 0.338 / 0.332 |
| 2.5 | 0.505 / 0.277 | 0.400 / 0.228 | 0.321 / 0.303 |
| 0.625 | 0.496 / 0.124 | 0.415 / 0.121 | 0.321 / 0.259 |
| 0.156 | 0.515 / 0.042 | 0.413 / 0.049 | 0.332 / 0.203 |

(standard error of the REML means: 0.003–0.006 for n/M ≥ 2.5, 0.003–0.009 at 0.625,
0.008–0.019 at 0.156; Cox at the two smallest n/M has 60 traits;
`results/bias_vs_nm/summary.tsv`, `bench/glmm_summary.py`.)

The PQL bias is governed by n/M; REML on the marginal working response has none across a
64-fold range. The results on the realistic cohorts are consistent with this curve: at
n/M_eff ≈ 0.09 and 0.33, PQL recovered 5% and 14% of τ for probit and 64% and 76% for Cox
(table further down). Laplace-approximation software behaves the same way:

| n = 3,000, Cox, three traits each | simulated τ | COXMM (Laplace ML) | falconer greml PQL | falconer greml REML (SE) |
|---|---|---|---|---|
| M = 300 (n/M = 10) | 0.81, 0.90, 0.75 | 0.78, 1.01, 0.70 | 0.78, 1.00, 0.70 | 0.74 (0.12), 0.94 (0.17), 0.71 (0.12) |
| M = 30,000 (n/M = 0.1) | 0.80, 0.78, 0.82 | 0.30, 0.30, 0.37 | 0.40, 0.38, 0.49 | 1.17 (0.54), 0.76 (0.39), 1.93 (0.83) |

(`bench/coxmm_vs_nm.py`; COXMM 50–78 s per fit, falconer greml REML ≈ 5–6 s.) With ten individuals per
SNP all three agree with the truth; with ten SNPs per individual COXMM is 60% too low and
PQL 50%, while REML on the marginal working response is unbiased but — with n = 3,000 —
imprecise. This is consistent with COXMM and coxme having returned smaller values than
PQL on the 5k cohort earlier in the project (COXMM 0.058, 0.378, 0.236, 0.0001; coxme
0.0004 for the fourth; PQL 0.122, 0.573, 0.328, 0.047; simulated 0.169, 1.046, 0.204,
0.221).

### REML on the marginal working response (`fastgreml/marginal.py`)

*Idea.* Keep REML and its engine; change what the model is linearised around. PQL
linearises around predicted genetic values, which is where the bias comes from. The
marginal model — the genetic value integrated out — needs no predictions.

Let `p(o_i)` be the marginal density of individual i's outcome (genetic variance
`v_i = Σ_k τ_k G_k,ii`), `ψ_i = ∂ log p(o_i)/∂η_i` its score for a shift of the linear
predictor and `I_i = E[ψ_i²]` its information. For two individuals whose genetic values
have a small covariance `ρ_ij = Σ_k τ_k G_k,ij`, exactly to first order in `ρ_ij` **and
for any τ**,

    p(o_i, o_j) = p(o_i) p(o_j) [1 + ρ_ij ψ_i ψ_j]

so the working response `z_i = ψ_i / I_i` has, to that order,

    cov(z) = Σ_k τ_k G_k + diag(1/I_i − v_i)

which is a linear mixed model with the GRMs as they are and known heteroscedastic
residual variances `r_i = 1/I_i − v_i`. τ is estimated by REML in that model, with
every solver of the engine (`direct`, `chol`, `pcg`), stochastic traces and control
variates included. Four points make it work:

* **The diagonal must not inform τ**, and two provisions see to that. The residual scale
  is left free, `cov(z) = Σ τ_k G_k + θ_e diag(r)` (`θ_e` is reported; it is 1 when the
  marginal model fits: 0.99–1.01 in every run here). And the estimating function of each
  GRM component is the REML score with `B_k = offdiag(G_k)` in place of `G_k`,
  `½[(Pz)′B_k(Pz) − tr(P B_k)]`, with REML's weights `P` unchanged. The free scale alone
  is not enough: when the `r_i` differ between people, the squares `z_i²` still identify
  τ, with a weight that grows like M_eff/n and a variance that depends on the kurtosis of
  `z`; with the plain REML score the Cox standard errors were 35% too small at
  n/M = 0.16.
* **Fixed effects go through the REML projection**, as in the linear model. Nothing extra
  is needed for covariates that carry large eigenvalues of the GRMs (ancestry components).
* **`z` and `r` depend on τ** (through `v`), as PQL's working response does, so they are
  refreshed at every iteration and the iteration is run to its fixed point. For fixed
  `(z, r)` the solution is almost exactly proportional to `s + Στ` (exactly for the
  probit link, where `z` scales with `√(1 + v)`), so the update is made on the h² scale
  and typically converges in 3–6 iterations — each one evaluation of the linear engine.
* **Newton steps** use `J = ½ O′P F`, the off-diagonal analogue of the
  average-information matrix (`F_m = (∂H/∂θ_m) Pz` as in AI, `O_l` the same with
  `offdiag(G_l)`): one multi-right-hand-side solve, as for AI.

| model | ψ_i | I_i | marginal model |
|---|---|---|---|
| probit | `(y − m) φ(t)/(m(1 − m)√(1+v))`, `m = Φ(η/√(1+v))` | `φ²/(m(1 − m)(1+v))` | closed form. Without covariates `z` is a rescaling of `y`, and the estimator coincides with linear REML on the 0/1 trait followed by the liability transformation of Lee et al. (2011) (exactly so when the GRM diagonal is constant); with covariates it replaces that transformation by the exact one for each individual |
| logit | `(y − m) m′/(m(1 − m))`, `m(η) = E expit(η + g)` | `m′²/(m(1 − m))` | one-dimensional quadrature |
| case–control | the same with `P(y = 1 \| sampled) = m/(m + (1 − m) r)`, `r = K(1 − P)/(P(1 − K))` | `(m′/(m(1 − m)))² P(1 − P)` | known ratio of sampling probabilities; see the caveat below |
| Cox | `d − H·E[e^g \| outcome]`, `H = Λ0(t) e^η` | `E[ψ²]` over event *and* censoring time | `Λ0` by the marginal NPMLE (self-consistency iteration), `E[e^g \| ·]` by quadrature |

```python
# fastgreml/marginal.py, fit_reml(): one iteration
psi, info = family.scores(X, v)            # marginal fit given v = Σ τ_k diag(G_k)
z = psi / info                             # marginal working response
r = np.maximum(1.0 / info - v, 1e-8)       # its residual variance
model.set_data(z, r, offdiag=True)         # same Model object as the linear path and PQL
ev = model.evaluate(np.concatenate([tau, [th]]))     # estimating functions; dispersion th free
jac = model.jacobian_offdiag(ev)                      # ½ O'PF
step = np.linalg.solve(jac[free][:, free], ev['grad'][free])   # active set at zero
h = new[:K] / (s + gbar @ tau)                        # ... taken on the h² scale
tau = s * h / (1 - gbar @ h)
```

```python
# fastgreml/reml.py, evaluate(): what offdiag=True changes (stochastic solvers)
a_k = GZ[i] - dG[i][:, None] * Z                      # offdiag(G_i) z  from the stored G_i z
samples[p] = _coldot(PZ, a_k)                         # z'P B_i z  ->  tr(P B_i)
mu1[p] = theta[:K] @ (Sw[:, i] - (dG * wv) @ dG[i])   # exact mean of its control variate
q[i] = Py @ GP[i] - Py @ (dG[i] * Py)                 # (Py)' B_i (Py)
```

*Cox: the information needs the censoring distribution.* `I_i = E[ψ_i²]` runs over the
event time and over the censoring time, which is unobserved for people who had the event.
On the scale `H = Λ0(t)e^η` the law of the event time is the same for everyone with the
same `v`, so `Ī(H_c) = E[ψ² | censored at H_c]` is one tabulated function, and
`I_i = Σ_q p_q Ī(Λ0(c_q) e^{η_i})` with `(c_q, p_q)` the reverse Kaplan–Meier estimate of
the censoring distribution:

```python
# fastgreml/marginal.py, Cox._expected_information()
L, f, f2 = E[exp(-h u)], E[u exp(-h u)], E[u² exp(-h u)]   # on a grid h of H, u = e^g, by quadrature
psi_ev, psi_c = 1.0 - h * f2 / f, -h * f / L                # score of an event at h / of censoring at h
A = cumulative_trapezoid(psi_ev ** 2 * f, h)                # ∫_0^h ψ_event² dF
ibar = A + psi_c ** 2 * L                                   # E[ψ² | censoring at h]
info = sum(pq * np.interp(lq * ex, h, ibar) for lq, pq in censoring_distribution)
```

*Starting values* are the solution of the pair-moment equations
`Σ_{i≠j} G_k,ij ψ_i ψ_j = Σ_l τ_l Σ_{i≠j} G_k,ij G_l,ij I_i I_j` — the analogue of the
Haseman–Elston start of the linear model, from the same one-sweep Gram kernel with pair
weights `I_i I_j`. They are printed in the log as initial values and are not the estimate.

*Standard errors.* For the working-model solution: the sandwich `J⁻¹ V J⁻ᵀ` with `V`
the symmetric part of `J` (the GRM equations contain no squares `z_i²`, so this does not
rest on `z` being Gaussian), plus the Monte-Carlo term for stochastic solvers. Then the
reaction of the fixed point to an error of the working-model solution: `(I − ∂T)⁻¹ ∂τ/∂h`,
which is exact for probit and needs one more evaluation of the engine otherwise (how the
working-model solution moves when the working response is rebuilt at another τ).

### What was verified

**Unbiased over a 64-fold range of n/M** (the table above), with z = (estimate −
realised truth)/SE, 20 traits per cell (60 for Cox at the two smallest n/M):

| n/M | probit: mean, SD of z | logit | Cox |
|---|---|---|---|
| 10 | 0.06, 0.57 | −0.31, 0.72 | 0.24, 0.54 |
| 2.5 | 0.20, 0.71 | −0.13, 0.93 | −0.30, 1.13 |
| 0.625 | −0.13, 0.88 | 0.33, 1.01 | −0.23, 1.00 |
| 0.156 | 0.20, 1.08 | 0.14, 0.99 | 0.09, 1.28 |

(ideal: 0, 1); 95.3% of the 320 nominal 95% intervals covered the truth. Two deviations
are worth knowing. For n ≫ M the standard errors are conservative (z SD 0.5–0.7 at
n/M = 10): they are model-based, like every REML standard error, and include the variance
from the causal effects being a finite sample, which a comparison with the *realised*
genetic variance does not contain. For Cox at n/M ≈ 0.16 they look somewhat small: z SD
1.28 at n = 10,000, 1.11 at n = 5,000 and 1.00 at n = 2,500 (60, 60 and 40 traits; the
last two are local runs in `results/bias_vs_nm/local_*.tsv`), i.e. possibly up to 20%
too small in that corner.

**Realistic LD, ancestry covariates, one and six GRMs** (the simulated 5k and 20k cohorts;
ten binary and ten survival traits each; `results/nongaussian_vs_truth.txt`):

| cohort, model | PQL, 1 GRM: mean τ̂/τ | REML, 1 GRM: mean τ̂/τ; mean, SD of z | REML, 6 GRMs, total: mean τ̂/τ; mean, SD of z | 6 GRMs, per component (60 values): mean, SD of z |
|---|---|---|---|---|
| 5k, probit | 0.05 | 0.86; −0.36, 0.92 | 1.09; −0.03, 0.78 | 0.00, 0.62 |
| 5k, Cox | 0.64 | 1.14; −0.03, 1.06 | 1.44; 0.39, 0.71 | 0.19, 0.67 |
| 20k, probit | 0.14 | 1.35; 0.63, 0.71 | 1.34; 0.45, 0.84 | 0.22, 0.82 |
| 20k, Cox | 0.76 | 1.05; 0.43, 1.16 | 1.02; 0.16, 1.07 | 0.07, 0.94 |

z = (estimate − simulated)/SE is centred near zero with SD near 1, with ten traits per
row (so a mean z within ±0.6 is noise). The mean *ratios* are dominated by the traits
with the largest relative error — at 20k, two 5%-prevalence traits with small true τ
(0.40 ± 0.15 for 0.16, and 0.40 ± 0.14 for 0.22) — and, with six GRMs at 5k, by
components held at zero. For the ten probit traits at 20k the linear model with the
liability transformation gives h² within 0.016 of this estimator for every trait (and
the same standard errors), as it should for a population sample with modest covariate
effects; what separates both from the simulated values is the sampling error of the data
and the one-GRM misspecification that REML on the quantitative versions of these traits
shows too (6% high on average in this cohort). The dispersion `θ_e` was 0.997–1.008 in
all 100 fits, which took 3–11 iterations (4 or 5 for 77 of them).

20k cohort, Cox, simulated τ = 0.321, 0.085, 0.290, 0.794, 1.128, 0.266, 0.906, 0.550,
0.250, 0.489: REML 0.440, 0.056, 0.261, 0.987, 1.155, 0.219, 1.093, 0.511, 0.303, 0.549
(SE 0.03–0.12); PQL 0.323, 0.056, 0.212, 0.621, 0.673, 0.186, 0.576, 0.401, 0.226,
0.415.

**Case–control samples: REML is biased, this one included.** `bench/case_control.py`:
population of 200,000, prevalence 2%, all cases plus as many controls (n = 8,000,
M = 16,000, n/M = 0.5), liability-scale h², means of 10 samples (standard error ≤ 0.004):

| simulated h² | REML, marginal working response, `--prevalence 0.02` | linear REML + liability transformation (Lee et al. 2011) | PQL | REML ignoring the ascertainment |
|---|---|---|---|---|
| 0.25 | 0.234 | 0.213 | 0.151 | 0.54 |
| 0.50 | 0.403 | 0.385 | 0.259 | 0.95 |

Putting the sampling ratio into the marginal model removes the gross error of ignoring
ascertainment and does a little better than the liability transformation, but a downward
bias remains, as is known for REML on ascertained data (Golan et al. 2014). The reason is
the one that makes REML efficient: its weights `P` combine many individuals at once, and
in an ascertained sample the genetic values are no longer Gaussian, so that the covariance
of the working response given all genotypes is linear in the GRM for pairs but not beyond.
Accordingly the bias vanishes as n/M → 0, where REML uses pairs only, and grows with n/M
(prevalence 5%, n = 4,000, true 0.50, five samples each;
`results/case_control/local_*.tsv`):

| n/M | REML, marginal working response (SE of the mean) | linear REML + liability transformation |
|---|---|---|
| 0.125 | 0.501 (0.018) | 0.478 (0.017) |
| 0.5 | 0.447 (0.011) | 0.436 (0.013) |
| 4 | 0.332 (0.004) | 0.339 (0.006) |

The working model says so itself: its dispersion `θ_e` was 0.95–0.97 for the samples with
h² = 0.5 and 1.00 for every population sample. For strongly ascertained case–control
samples a moment estimator of the PCGC type is the right tool; the pair-moment values
that falconer greml prints as starting values are of that type and averaged 0.249 and 0.506 in
the experiment above, but they are not offered as estimates here.

**Implementation**: `tests/smoke_test.py` compares the engine (packed GRMs, scaled solves,
off-diagonal estimating functions, Jacobian) with the same equations written out with
dense matrices, for probit, logit with a sampling ratio, and Cox, with three GRMs: equal
to < 0.01 SE; and the `pcg` solver (stochastic traces) with `direct`: within 0.02 SE.

**PQL** (`--estimator pql`) is unchanged and remains the GMMAT-equivalent null model: on
three simulated traits (n = 5k) the direct solver reproduces `GMMAT::glmmkin` (REML, AI)
to 6 digits — τ = 0.0424892 vs 0.0424894 and 0.108932 vs 0.108933 with one GRM;
(0, 0, 0, 0.046234, 0.056667) vs (0, 0, 0, 0.046233, 0.056666) with five GRMs, three of
them on the boundary — and so do the fixed effects and their standard errors, in 6–15 s
against 14–141 s for GMMAT's fit alone (GMMAT was the CRAN build on R's default BLAS).
The PQL machinery (scaled solves `H⁻¹ = D(DAD + I)⁻¹D` for near-zero working weights,
the Breslow/Poisson working model for Cox, Anderson acceleration of the PQL fixed point,
an active set for components at zero) is described in `fastgreml/glmm.py`.

### Cost

Seconds for ten traits including reading the GRMs, 16 threads:

| | n ≈ 19.4k, 1 GRM: REML / PQL | n ≈ 19.4k, 6 GRMs: REML | n = 5k, 1 GRM: REML / PQL | n = 5k, 6 GRMs: REML / PQL |
|---|---|---|---|---|
| probit | 107 / 429 | 174 | 19 / 28 | 22 / 149 |
| logit | 169 / 254 | — | 56 / — | — |
| Cox | 199 / 409 | 293 | 67 / 32 | 82 / 129 |

Peak memory at n ≈ 19.4k: 4.3–4.5 GB (one GRM), 11.3–11.7 GB (six) — that of the linear
model with the `chol` solver. These runs shared the node with other jobs (and the 19.4k
PQL column is from a different, shared node earlier in the project), so they are
indicative, not a clean benchmark. In the n/M experiment (n = 10,000, `direct` solver):
9–10 s (probit), 15–16 s (logit), 18–20 s (Cox) per trait for REML against 17–27, 14–20
and 17–20 s for PQL. REML needs 3–6 evaluations of the engine where PQL needs 10–20, plus
one for the standard errors; for logit and Cox the per-individual quadrature of the
marginal model (161 nodes, threaded; for Cox repeated inside the baseline-hazard
iteration) costs about as much again, which is why Cox gains nothing over PQL at small n.
That part is plain numpy and has not been optimised.

### Limits

* **Unrelated individuals.** The covariance of the working response is exact to first
  order in `ρ_ij = Σ τ_k G_k,ij`; its relative error is of order `ρ_ij`, negligible for
  SNP-heritability in unrelated samples and not for close relatives (remove one of each
  pair with relatedness above ~0.05, as for GCTA). The model for τ itself is not
  expanded: it is exact for any h².
* **Case–control ascertainment** is not solved by REML (previous section): expect a
  downward bias that grows with n/M_eff, h² and the degree of over-sampling.
* **Standard errors** are conservative for n ≫ M_eff and may be up to ~20% too small for
  Cox at n ≈ M_eff/6 (above).
* **Variance components are constrained to be non-negative**, as in REML; with several
  small components in a small sample this biases their sum upwards (the 5k cohort with
  six GRMs).
* **Cox**: right censoring independent of the genetic value *and of the covariates* (the
  censoring distribution enters the information through a single reverse Kaplan–Meier
  estimate); no left truncation (delayed entry) and no time-varying covariates (COXMM
  handles start–stop data); ties by Breslow; outcome-dependent sampling is not handled.
* **Logit vs probit** differ only in the assumed distribution of the latent residual; for
  a liability-threshold disease use probit (its h² is the usual liability-scale h²). On
  the probit-generated traits of the 20k cohort the logit fit gave h² within 0.01–0.05
  of the probit fit.
* **One outcome at a time.** Genetic correlations between two binary or survival traits
  (or with a quantitative trait) are not implemented.

## Assumptions, limits, and what is not general

* **Dense GRMs in memory.** Memory is 2n² bytes per GRM plus the work matrix: 4(nT)² bytes
  for `direct`/`chol`, 4n² × T(T+1)/2 for `pcg`, plus n × probes × (K+1) × 4 bytes for the
  probe products. Sparse or low-rank GRMs would be better served by other algorithms.
* **Single precision** for GRMs, factorisations and CG (as MPH); accumulations and all
  small matrices are double. `--solver direct --double` is the all-double reference.
* **Stochastic traces** (`chol`, `pcg`) assume ≥ ~20 probes; the default is MPH's 100.
  The control variates rest on `P` being close to a low-degree polynomial in `H`; they
  are most effective when h² is low or moderate and the GRM spectrum is concentrated, and
  less so for highly related samples or h² near 1 (measured: 3% of an SE for a pedigree
  cohort, 4–6% at n = 39k with h² = 0.63, against 1–2% otherwise). The error is always
  estimated and reported, so a bad case is visible.
* **PCG iteration counts depend on the data.** Roughly 10 per solve for unrelated samples
  at h² ≈ 0.2, 20–33 in the 40k cohort at h² = 0.63. That cohort is a mosaic of ~500
  reference genomes, which puts hundreds of eigenvalues above the bulk of the GRM
  spectrum; real cohorts of unrelated individuals should be more benign, but this was
  not tested. `chol` is insensitive to the spectrum and is therefore the default.
* **AI vs Fisher information.** Both give Newton-type steps to the same optimum;
  standard errors can differ away from the model (AI uses the observed quadratic form).
  Over the 70 parameters of the ten-trait comparison they agreed to 0.6% on average.
* **`--solver eigen`** needs one GRM, no error weights, and identical individuals across
  analyses.
* **Not implemented:** MPH's `--save_memory`, prediction, sparse GRMs; for survival data, left truncation / start–stop records and
  outcome-dependent sampling. The limits of the binary / survival estimators are listed
  under [Non-Gaussian outcomes](#limits).
* **Efficiencies considered and not adopted because they are not general:** storing GRMs
  in half precision (halves memory traffic; statistically harmless for SNP GRMs of
  unrelated people but not for pedigree-like GRMs with a wide dynamic range); lowering
  the default probe count (control variates would allow ~30, but the right number
  depends on h² and relatedness); reusing one Cholesky factor across traits (only when
  traits have nearly identical variance ratios); choosing `pcg` automatically above a
  sample-size threshold (the break-even depends on the spectrum and on the BLAS).
* **Hardware specifics.** Timings are from 16 threads on Xeon Gold 6230 nodes shared with
  other jobs; the kernel is compiled for x86-64-v3 (AVX2) and falls back to generic
  flags elsewhere. Nothing depends on n, K, or h² being in a particular range.

## Related methods

Run here: **MPH** (Jiang et al.; stochastic-trace Fisher scoring; the baseline),
**GMMAT** `glmmkin` (Chen et al. 2016; PQL + AI-REML for GLMMs), **COXMM** (Laplace
marginal likelihood for the Cox mixed model), **coxme** (Therneau).

Not run, and why:

| method | relation | why not benchmarked |
|---|---|---|
| GCTA `--reml` (Yang et al. 2011) | exact AI-REML with explicit inverse, double precision; the reference implementation | algorithmically what `--solver direct --double` does; MPH's documentation reports MPH to be much faster for multi-component models (not verified here). Prebuilt binaries were not downloaded to the cluster in this project |
| LDAK | exact REML, many heritability models | same reason |
| BOLT-REML (Loh et al. 2015) | genotype-based Monte-Carlo AI-REML, no GRM formed; scales to 500k | different input (genotypes) and a different regime; the right tool when GRMs do not fit in memory |
| GEMMA, FaST-LMM, gaston, EMMA | eigendecomposition for one GRM | algorithmically what `--solver eigen` does |
| RHE-mc, HE regression | method-of-moments estimators for quantitative traits | much cheaper but statistically less efficient than REML; falconer greml's exact HE start is the multi-component HE estimate |
| PCGC regression (Golan et al. 2014), PCGC-s (Weissbrod et al. 2018) | moment (Haseman–Elston-type) estimator for liability-threshold case–control traits | not a REML method and not offered as an estimator here; falconer greml's starting values for binary / survival REML are the corresponding pair-moment solution. It is the method to use for strongly ascertained case–control samples, where every REML — this one included — is biased (see Non-Gaussian outcomes) |
| Lee et al. 2011 (GCTA `--reml --prevalence`) | linear REML on the 0/1 trait + liability transformation | `--binary probit` without covariates is exactly this; with covariates it uses each individual's own transformation |
| SAIGE, GATE, COXMEG | PQL null models with sparse/full GRM for association testing | same estimator family as `--estimator pql`; built for testing, not for h² |

## Repository layout

```
falconer greml            command-line program
falconer grm              GRM construction (makegrm.py; the core is ../falconer/grm.py, _grm.c)
fastgreml/_kernel.c     packed-storage kernels (OpenMP C)
fastgreml/kernel.py     ctypes loader, self-compiling
fastgreml/linalg.py     potrf / potri / potrs / symm / syevd through MKL or scipy
fastgreml/grm.py        GRM readers, GRMSet, DiagGRM
fastgreml/reml.py       solvers, model, trust-region AI-REML
fastgreml/marginal.py   REML on the marginal working response for probit / logit / Cox
fastgreml/glmm.py       PQL for logit / probit / Cox, Anderson acceleration
fastgreml/inout.py      MPH-compatible inputs and outputs
sim/simulate_cohort.py  cohort + phenotype simulator (quantitative, binary, survival)
tests/smoke_test.py     self-contained consistency check of all solvers and modes
tests/grm_selfcheck.py  falconer grm against falconer.grm (and GCTA when found)
bench/                  reference scripts (GMMAT, coxme, COXMM), trace-accuracy study,
                        experiments for binary / survival outcomes (pql_mechanism.py,
                        bias_vs_nm.py, case_control.py, coxmm_vs_nm.py, glmm_table.py)
bench/grm_vs_popstatgensim.py  falconer.grm against popstatgensim's native GRMs
bench/cluster/          SLURM job scripts used for every number in this README
results/                raw timing table and summary tables
```

## Reproducing

```bash
# 1. cohort: genotypes, covariates, 10 quantitative / binary / survival traits, truth
python3 sim/simulate_cohort.py --bfile-chr /path/1000G.EUR.QC. --n 20000 --n-snps 200000 --seed 2 --out s20k/s20k
# 2. GRMs with MPH (bench/cluster/mkgrm.sh), one per column of s20k.snp_info.csv
# 3. paired runs on one node (MPH, then falconer greml, page cache warmed):
bench/cluster/pair.sh s20k q1 g 16 2 chol pcg          # 10 GRMs, trait q1, 16 threads, 2 repeats
bench/cluster/pair.sh s20k q1,q2 g5 16 2 chol pcg      # bivariate, 5 GRMs
bench/cluster/many.sh s20k ld 16                       # 10 traits: 10 MPH runs vs --each_trait
bench/surv_refs.sh s5k 1 8                             # Cox PQL: falconer greml vs COXMM vs coxme
bench/bin_refs.sh s5k b1 all logit 8                   # logit PQL: falconer greml vs GMMAT
# 4. binary / survival heritability: why PQL is biased, and REML on the marginal working response
python3 bench/pql_mechanism.py                         # laptop, dense numpy: the PQL score split
python3 bench/bias_vs_nm.py --n 10000 --m 1000,4000,16000,64000 --reps 20 --pql-reps 5 \
        --threads 16 --work WORK --out bias.tsv       # bias of both estimators against n / M
python3 bench/case_control.py --npop 200000 --m 16000 --prev 0.02 --work WORK --out cc.tsv
bench/cluster/val_real.sh s20k                         # the cohort's ten binary and ten survival traits
python3 bench/glmm_table.py /path/to/s20k s20k         # ... against the simulation truth
```

The scripts contain the paths of the cluster they were run on (top of each file).
