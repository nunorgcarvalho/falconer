# falconer twas

> **Suite unification (Nov 2026).** `--fusion_compat` and `--engine exact` were removed:
> the unified engine is now the only one, and its REML and lasso / elastic-net solver live
> in the suite's shared core (`../falconer`), where `falconer mesc` and `falconer greml` use them too.
> Sections 5–6, the `--fusion_compat` / `--engine exact` rows of the tables and "The
> defects in isolation" below describe how that engine was validated against FUSION and
> the programs it calls; the exact re-implementations they refer to are in the git history
> (last present in commit `733a61d`).  The default behaviour described here is unchanged
> (weights, cross-validation and heritabilities are bit-identical before and after the
> move).  New since then: `assoc --coloc_P` is implemented (`falconer.coloc`), and
> `weights --extract` restricts the SNPs that may enter a window.

A fast re-implementation of the **FUSION** TWAS pipeline
([gusevlab/fusion_twas](https://github.com/gusevlab/fusion_twas)) and of **FOCUS / MA-FOCUS**
fine-mapping ([mancusolab/ma-focus](https://github.com/mancusolab/ma-focus)). It needs no
external program: plink, GCTA, GEMMA, glmnet and R are replaced by native code.

Output files of the TWAS test, the conditional analysis and fine-mapping agree with the
originals to within the rounding with which those tools print their numbers. For the weight
computation there are two engines. By default one **unified engine** fits all weight types
(top1, lasso, elastic net, BLUP, BSLMM) and the heritability gate together from shared
computations: the same models with the same accuracy, but not the same digits, and without
the defects found in the original tool chain (listed under
[Findings](#findings-about-the-original-tools)). `--fusion_compat` instead runs exact
re-implementations of the original programs and reproduces FUSION's numbers, defects
included; it is what the validation against FUSION uses and what the unified engine is
measured against.

| step | original | here |
|---|---|---|
| expression weights (heritability gate, top1 / lasso / elastic net / BLUP / BSLMM, cross-validation) | `FUSION.compute_weights.R` + plink + GCTA + GEMMA + glmnet | `falconer twas weights` |
| TWAS association test on GWAS summary statistics | `FUSION.assoc_test.R` | `falconer twas assoc` |
| joint / conditional analysis | `FUSION.post_process.R` | `falconer twas post` |
| TWAS fine-mapping, one or several ancestries | `focus finemap` (pyfocus 0.803) | `falconer twas focus` |
| one-time conversion of a weight panel (`.pos` + thousands of `.wgt.RDat`) | – | `falconer twas convert` |

Flags have the names of the originals. Plots and reports (`--report`, `--plot`) are not
implemented. Python 3 with numpy / scipy / pandas and a C compiler (the kernel
`fasttwas/_kernel.c` is compiled on first use); no R, plink, GCTA, GEMMA or glmnet.

## Results at a glance

Same machine class (Intel Xeon compute nodes), same inputs; "1 core"/"8 cores" are fasttwas.
Full tables, peak memory and the equivalence counts are under [Benchmarks](#benchmarks).

| step (data) | original | falconer twas, 1 core | falconer twas, 8 cores | output agreement |
|---|---:|---:|---:|---|
| **weights, unified engine (default)**, 440 genes, n = 400, covariates, lasso + top1 + enet, 5-fold CV | 4,376 s | 239 s (18×; with BLUP as a fourth model) | 38 s (115×) | same accuracy, not the same digits: cross-validated R² 0.2174 vs 0.2173 (enet), out-of-sample r² with the simulated truth 0.848 vs 0.845 (lasso), 0.841 vs 0.843 (enet) |
| weights, unified engine, all five models incl. BSLMM | ≈ 800 s per gene ¹ | 2,220 s for all 440 (≈ 7 s per gene with weights) | 316–458 s for all 440 | BSLMM out-of-sample r² 0.873 vs 0.855 with GEMMA-length chains (126 genes) |
| weights, `--fusion_compat`, lasso + top1 + enet | 4,376 s | 1,314 s (3.3×) | 153–176 s (25–29×) | same 313 genes pass the h² gate; h², SE, LRT P as printed; weights and CV statistics equal to ≤ 1e-12 relative |
| weights, `--fusion_compat`, all five models (BLUP and BSLMM through GEMMA), 6 genes | 4,833 s | 874 s (5.5×) | | weights of all five models and all CV statistics equal |
| BSLMM, `--fusion_compat`: one chain of 1.1 M iterations (n = 400) | GEMMA: 69–100 s | 5–13 s (≈ 10×) | 6 chains per gene in parallel | identical output with the same seed (36 of 36 chains) |
| **TWAS**, 5,419 genes × 1 trait, 22 chromosomes | 688 s | 31 s (22×) | 14 s (48×) | 97,502 of 97,542 cells identical, 40 differ by one unit of the last printed digit |
| TWAS, 5,419 genes × 50 traits | ≈ 45,000 s ² | | 96 s (≈ 470×) | traits compared: all cells within one printed unit ³ |
| **joint / conditional**, 22 chromosomes | 456 s | 26 s (17×) | | 1,132,146 of 1,132,148 cells identical ⁴ |
| **FOCUS**, 22 chromosomes | 464 s | 16 s (29×) | | all 874 rows identical |
| **MA-FOCUS**, two ancestries | 684 s | 30 s (23×) | | all 1,056 rows identical |

¹ no FUSION timing with all five models at this scale: with GEMMA in the loop FUSION
takes 7–32 min per gene (6 genes measured; `--fusion_compat` 0.5–9 min on one core, same
output). ² 904 s measured for one trait
× 50. ³ except one `BEST.GWAS.ID` where two SNPs have exactly the same |Z|. ⁴ one rounding tie
and one P-value of 3e-323 (a denormal number).

The whole chain was also run end to end on simulated data (expression in two ancestries →
weights → 20 GWAS → TWAS → conditional analysis → fine-mapping), FUSION/pyfocus on one side
and falconer twas on the other, each using only its own intermediate files: 617 weight files,
66 TWAS tables, 703 conditional-analysis files and both fine-mapping tables (775 and 578 rows)
agree (details below).

## The idea, without formulas

A TWAS has three parts. (1) In a reference study with genotypes and expression, learn for each
gene a recipe ("weights") that predicts its expression from nearby SNPs – several recipes are
tried (best single SNP, lasso, elastic net, BLUP) and scored by cross-validation, and genes
whose expression is not heritable are dropped. (2) For a GWAS, ask per gene whether the
predicted expression is associated with the trait; this needs only the GWAS summary statistics,
the weights and the correlations (LD) between the SNPs of the gene. (3) Sort out which of
several neighbouring significant genes carry independent signal (conditional analysis) and
which are likely causal (FOCUS).

None of the arithmetic is expensive. The original tools are slow for other reasons:

* **Everything is a file and a process.** To fit one gene, FUSION starts R, then plink five
  to ten times, GCTA, GEMMA and glmnet, passing genotypes and phenotypes through ~100
  temporary files. A TWAS re-reads and decompresses one R file per gene per chromosome per
  trait and re-parses the GWAS file 22 times.
* **Work that depends only on the genotypes is repeated per trait / per phenotype / per
  iteration.** The LD matrix of a gene is the same for every trait, but it is rebuilt, and a
  matrix inverse recomputed, for each one. GCTA inverts an n × n matrix at every REML
  iteration although one eigen-decomposition serves all of them.
* **Matrices are formed that are never needed.** The TWAS statistic needs the variance of the
  predicted expression, w'·LD·w. FUSION forms the p × p LD matrix; the same number is the
  variance of the n predicted values X·w.
* **Interpreted inner loops.** FOCUS enumerates up to tens of thousands of gene sets per
  region in Python, with an SVD for each.

* **One regression is run as five programs.** Best single SNP, lasso, elastic net, BLUP and
  BSLMM are the same regression of expression on the cis-SNPs with different shrinkage, and
  the heritability test and BLUP/BSLMM need the same decomposition of the same kinship
  matrix. FUSION runs a separate program for each, on every cross-validation fold; the
  elastic net alone is fitted 36 times per gene on 36 different penalty grids, and GEMMA's
  sampler rebuilds a matrix at each of a million iterations that changes by one row.

falconer twas keeps genotypes 2-bit packed in memory, decodes each cis window once, does every
genotype-only computation once and reuses it across traits, phenotypes, folds and iterations,
replaces the matrix identities that hide the redundancy, and moves the few genuinely
sequential loops (coordinate descent, gene-set enumeration, the BSLMM sampler) into C. For
the weights this is done twice. The default engine fits all models together: one kinship
decomposition serves the heritability test, BLUP and BSLMM; one solver on one penalty grid
with nested folds serves lasso and elastic net; and the BSLMM sampler updates its matrix
factorisation one row at a time. The compatibility engine answers a different question –
where the originals call a solver that stops at a loose tolerance (glmnet, plink's lasso, the
REML optimiser), "the same answer" means reproducing that solver's sequence of updates, not
just solving the same optimisation problem – so there those loops are ported update for update.

## Usage

```bash
# one-time: pack a FUSION panel (5,419 genes: 24 s) – every number is kept as the same float64
falconer twas convert --weights CMC.BRAIN.RNASEQ.pos --weights_dir WEIGHTS/ --out CMC.npz --threads 8

# TWAS: same flags as FUSION.assoc_test.R; --weights takes the .npz (or the original .pos)
falconer twas assoc --sumstats PRAD.sumstats.gz --weights CMC.npz \
    --ref_ld_chr LDREF/1000G.EUR. --out "PRAD.{chr}.dat" --threads 8          # all chromosomes
falconer twas assoc --sumstats t1.gz,t2.gz,...,t50.gz --out "t1.{chr}.dat,...,t50.{chr}.dat" ...   # many traits

# joint / conditional analysis: same flags as FUSION.post_process.R
falconer twas post --input "PRAD.{chr}.dat" --sumstats PRAD.sumstats.gz --weights CMC.npz \
    --ref_ld_chr LDREF/1000G.EUR. --chr 1,2,...,22 --out "PRAD.{chr}" --save_loci

# FOCUS / MA-FOCUS: same arguments as `focus finemap`; weights = FOCUS .db or a packed FUSION panel
falconer twas focus GWAS_EUR.gz:GWAS_AFR.gz LDREF/1000G.EUR.:LDREF/1000G.AFR. EUR.npz:AFR.npz \
    --locations 37:EUR-AFR --prior-prob gencode37 -o out
# one population, SuSiE over the genes of each region instead of enumerating gene sets
falconer twas focus GWAS.gz LDREF/1000G.EUR. PANEL.npz --locations 37:EUR --prior-prob gencode37 \
    --finemap susie -o out

# weights, FUSION-compatible call (one gene, cis genotypes already extracted)
falconer twas weights --bfile GENE --pheno GENE.pheno --covar covar.txt --out OUT/GENE \
    --models blup,lasso,top1,enet,bslmm --threads 8

# weights, batch mode: whole-chromosome genotypes + an expression matrix
#   "#chr start end id IID1 IID2 ..." (one row per phenotype; cis window = [start-W, end+W])
falconer twas weights --bfile "study.{chr}" --expr expr.bed.gz --covar covar.txt \
    --window 500000 --out PANEL --threads 8        # -> PANEL/<id>.wgt.RDat, PANEL.pos, PANEL.npz, PANEL.hsq.tsv
```

The `.wgt.RDat` files are ordinary R `save()` files with the objects FUSION writes
(`wgt.matrix`, `snps`, `cv.performance`, `hsq`, `hsq.pv`, `N.tot`) and can be used by the
original R scripts; `PANEL.npz` is the packed form for `assoc` / `post` / `focus`.

## What was slow, and what replaced it

### 1. Weight panels: one file instead of thousands (`panel.py`)

A FUSION panel is one gzip-compressed R serialisation per gene. `convert` reads them once
(with a small pure-Python reader of R's format, `rdata.py`) into one uncompressed `.npz`:
concatenated weight matrices with offset arrays, SNP and allele names as integer codes into
shared dictionaries, CV statistics and heritabilities as flat arrays. The panel then loads in a
fraction of a second, a gene is a slice, and nothing is decompressed or parsed per TWAS.

### 2. Association test (`assoc.py`)

**No p × p LD matrix for the test statistic.** With standardised reference genotypes X
(n × p) and LD = X'X/(n−1), the denominator of the TWAS Z-score is

```python
# FUSION:  cur.LD = t(X) %*% X / (n-1);  denom = t(w) %*% cur.LD %*% w        O(n p^2)
xw = X @ w                                  # predicted expression of the n reference individuals
denom = float(xw @ xw) / (n - 1)            #                                    O(n p)
```

**GWAS SNPs missing at a gene are not imputed here.** FUSION imputes the Z-scores of weight
SNPs that the GWAS does not report (ImpG with a 0.1 ridge) gene by gene, from the gene's own
SNPs. In this suite imputation is a pre-processing step, done once per GWAS with all the
SNPs of a region and for any number of traits together: `falconer impute` (see
`../sumstats/README.md`). `falconer twas assoc` and `falconer twas focus` therefore work with
the SNPs the GWAS reports:

```python
w_o = np.where(missing, 0.0, w)             # the predictor restricted to the reported SNPs
xw = w_o @ X
z_twas = (w_o @ z) / math.sqrt(float(xw @ xw) / (n - 1))
```

a gene that misses more than `--max_impute` (default 0.5) of its weight SNPs is skipped, as in
FUSION, and the log ends with a warning that recommends `falconer impute` when a GWAS has no
Z-score for more than 5% of the weight SNPs of the tested genes. Consequences: no p × p LD
matrix and no factorisation is ever needed in the association step; for a GWAS that reports
every weight SNP the tables are those of FUSION; where SNPs are missing the statistic differs
from FUSION's (which imputes inside the gene), see the note under Validation.

**Everything that does not depend on the trait is done once**: the GWAS files are parsed once
(not once per chromosome) and aligned to an integer index of the reference SNPs, the allele
QC between panel and reference is per gene, the genotype window is decoded and standardised
once and shared by all traits. Genes are distributed over forked worker processes
(copy-on-write, no pickling of the genotypes).

### 3. Joint / conditional analysis (`post.py`)

Same ingredients: panel and summary statistics are loaded once for all chromosomes, the
predicted expression of the reference individuals (needed for gene–gene correlations) comes
from the packed panel, and the per-locus conditional GWAS reuses the decoded window.

### 4. FOCUS / MA-FOCUS (`focus.py`, `_kernel.c`)

pyfocus enumerates all gene sets of size ≤ `--max-genes` in a region (with 40 genes and the
default 3: 10,701 sets, per population) and for each computes a Bayes factor from an SVD of
the k × k sub-matrix of the predicted-expression correlation. The enumeration is a C loop with
a k × k Cholesky factorisation on the stack; populations are multiplied inside the loop:

```c
for each set S (lexicographic, |S| <= kmax):
    for (j = 0; j < npop; j++)                       /* MA-FOCUS: product over ancestries  */
        set_bf(R + j*m*m, Z + j*m, m, idx, k, pc[j], L, y, &bf[j]);   /* Cholesky of I + c*R_SS */
    lbf = sum_j bf[j] + log prior(S);
    marginal = logaddexp(marginal, lbf);  for (g in S) pip[g] = logaddexp(pip[g], lbf);
```

The weights can come from a FOCUS sqlite database or directly from a packed FUSION panel
(applying the model-selection rule of `focus import`), so the import step is not needed.

**`--finemap susie` (optional, one population).** The same model — TWAS z-scores
`z ~ N(R λ, R)` with `R` the correlation of the genes' predicted expression and `λ` sparse —
fitted by the suite's SuSiE (`falconer.susie`, the code used for SNP fine-mapping) with the
genes as variables: up to `--susie-L` (10) causal genes instead of `--max-genes` (3), and a
cost linear in the number of gene models instead of cubic. A gene's prior probability is
`--prior-prob` overall, as in FOCUS (`prior_prob / L` per effect, the rest on "no gene").
The output table is the same, with an extra column `susie_cs_pop1` (SuSiE credible set).
It is not a replacement for the default
([bench/results/focus_susie_vs_enumeration.md](bench/results/focus_susie_vs_enumeration.md)):

* In 19,800 regions simulated under the FOCUS model on the real correlation matrices of
  the PRAD / CMC run (4,165 causal genes), the enumeration is the better calibrated and
  more powerful of the two: 2,233 causal genes with PIP > 0.5 against 2,083, and genes with
  PIP 0.5–0.9 are causal 70% of the time (mean PIP 0.70) against 87% (mean PIP 0.70) for
  SuSiE, which is conservative. SuSiE makes fewer false calls (52 non-causal genes with
  PIP > 0.5 against 167).
* On the real PRAD data the PIPs correlate 0.94; 51 genes have PIP > 0.5 in both modes, 18
  only with the enumeration, none only with SuSiE.
* Time: with the 6–24 gene models per region of a single-tissue panel the enumeration (in
  C) is as fast or faster. SuSiE's advantage appears with hundreds of models per region
  (200 models: 0.08 s against 0.004 s per region; the enumeration grows with the cube) or
  when more than three causal genes per region are plausible.

### 5. Weights: one engine for all weight types (`unified.py`, `reml.py`, `_kernel.c`)

`falconer twas weights` has two engines behind the same flags:

* **default – the unified engine.** All weight types are fitted together from shared
  computations. Same models, same (or slightly better) accuracy, *not* the same digits as the
  original programs.
* **`--fusion_compat` – exact re-implementations** of plink's lasso, glmnet, GEMMA and
  `gcta_nr_robust` as FUSION calls them ([section 6](#6-weights-the-exact-re-implementations-weightspy-remlpy-rrngpy-_kernelc)).
  It reproduces FUSION's output, defects included, and is the reference the unified engine is
  validated against (`--engine exact`: the same solvers without the defects).

**In words.** FUSION's five "methods" look like five programs, but they are one regression –
expression y on the standardised cis-genotypes X – with different shrinkage:

| model | what it is | FUSION runs | unified engine |
|---|---|---|---|
| top1 | largest marginal effect | R | `X @ y` |
| lasso | L1 penalty, set from h² and the largest null correlation | plink `--lasso` | coordinate descent, α = 1 |
| enet | L1 + L2 penalty, chosen by cross-validation | `cv.glmnet` | the same solver, α = 0.5 |
| blup | ridge penalty, chosen by REML | GEMMA `-bslmm 2` | eigenbasis of the kinship |
| bslmm | a few large effects + many small ones, averaged over a posterior | GEMMA `-bslmm 1` (MCMC) | the same eigenbasis + a blocked sampler |
| h² gate | REML likelihood-ratio test | GCTA | the same eigenbasis |

Each program reads its own copy of the genotypes, standardises them its own way, and is
restarted for every cross-validation fold. Fitted together they share almost everything:

**(a) One genotype matrix, one kinship.** X is decoded and standardised once per window;
a fold is an index array. K = XX'/p is formed once; the heritability gate, BLUP and BSLMM of
the full data use one eigen-decomposition of it, a fold uses the decomposition of a principal
sub-matrix of the same K. All phenotypes of a window (isoforms, conditions) share these.

**(b) REML as a one-dimensional search (`reml.profile`).** With V = σ²·(h·S + (1−h)·I) in
the eigenbasis, σ² and the fixed effects have closed forms for every h, so the restricted
likelihood is a function of h ∈ [0, 1) alone. A grid plus a bounded Brent search needs no
starting values and no step control, and each evaluation is O(n·c²). (The Newton iteration
that emulates `gcta_nr_robust` – start at Vg = 0, steps accepted only if they pass its
checks – is not scale-free: on this kinship it found no acceptable first step for a test
gene once the phenotype had unit variance, although the likelihood has an interior maximum
at h² = 0.35.)

```python
def parts(h):                                   # S = eigenvalues of K, yt = U'y, Xt = U'[1, covariates]
    d = 1.0 / (h * S + (1.0 - h))
    DX = Xt * d[:, None];  XDX = Xt.T @ DX
    b = solve(XDX, DX.T @ yt)                   # GLS fixed effects
    ypy = yt @ (d * yt) - (DX.T @ yt) @ b       # y'Py
    return 0.5 * (-log(d).sum() + slogdet(XDX)[1] + (n - c) * log(ypy)), ypy / (n - c), b
```

The same h gives the LRT of the gate, the BLUP `X'(K + I/λ)⁻¹(y − μ)/p` with λ = h/(1−h), and
the starting point of the BSLMM chain.

**(c) One coordinate-descent solver, one λ grid, nested folds.** FUSION fits the elastic net
with `cv.glmnet` 6 times per gene (5 folds + all data), each call fitting 6 paths on its own
random folds and its own λ sequence: 36 path fits, most of whose time goes to the tail of
the path (down to λ_max/10⁴ when n > p). Here the folds that choose λ *are* the outer folds
and every fit uses the same grid (50 values down to λ_max/100), so a training set is just the
set of folds it leaves out and fits are shared between the two levels of cross-validation:

```
fit leaving out   used for
{}                final weights
{f}               CV prediction of fold f  +  λ choice for the final weights      (5 fits)
{f, g}            λ choice for the fit that leaves out f (and the one leaving out g)   (10 fits)
```

16 path fits instead of 36, no interpolation between λ grids, and the same folds for every
phenotype. The lasso is the same solver at α = 1 with plink's penalty rule
(λ = median of the largest null correlation × √((1 − h² + 1/n)/n)), reached through a
6-step path; the null statistic is computed once per window.

**(d) BSLMM: the same posterior, a sampler whose steps are cheap (`ft_bslmm_block`).** GEMMA
proposes new values of (h, ρ, π) and a new set γ of "large-effect" SNPs together, and
therefore rebuilds and factorises the k × k system of the k SNPs in γ at every one of its
1.1 million iterations: O(n·k² + k³) each. The blocked sampler updates them in turn
(a "sweep"), which leaves the posterior unchanged but lets each update reuse what the others
did not touch:

| update | per sweep | what has to be recomputed | cost |
|---|---|---|---|
| (h, ρ) | 1 | weights 1/(1 + s_i σ_b²), Gram matrix G = X_γ'DX_γ, Cholesky | O(n·k² + k³) |
| π | 2 | Cholesky of I + σ_a²·G (G unchanged) | O(k³) |
| γ: add / delete / swap one SNP | ≥ 10 | one row of G and of the Cholesky factor | O(n·k + k²) |

Adding a SNP appends a row to the factor; deleting one is a sequence of Givens rotations,
and whether a deletion is accepted is known *before* anything is modified, from one
triangular solve:

```c
/* add SNP j:  g = X_g' D x_j,  new row l of L (L L' = I + sa2 G) by forward substitution */
for (a = 0; a < k; a++) { v = sa2 * g[a] - dot(L[a], l, a);  l[a] = v / L[a][a]; }
d2 = 1.0 + sa2 * g[k] - dot(l, l, k);                    /* new pivot                      */
un = (xty_j - dot(l, u, k)) / sqrt(d2);                  /* u = L^-1 X_g' D y gains 1 entry */
logdet += log(d2);  uu += un * un;                       /* -> log posterior of the proposal */

/* delete SNP c:  w = L^-1 e_c;  (O^-1)_cc = w'w,  b_c = w'u                                 */
logdet += log(dot(w, w));  uu -= (b_c * b_c) / dot(w, w);
```

Three more changes: the sparse effects enter the average as their conditional mean given
(γ, h, ρ, π) instead of one random draw (Rao-Blackwellisation: less noise per recorded
state); π moves with a step matched to the width of its conditional (≈ 1/√k; GEMMA's step of
at most 0.1 is sized for joint proposals and would need tens of thousands of updates to cross
the range); and the number of γ updates per sweep grows with the expected model size n_s·π,
because a model of k SNPs needs O(k) single-SNP updates to change appreciably. (That count is
set from π, which is fixed during the γ updates – setting it from the current model size
would make the number of steps depend on the state being updated and bias the chain; the
first version did exactly that and never visited large models.) The default chain is
1,000 + 5,000 sweeps. `bench/test_unified.py` checks every accepted update against a
from-scratch evaluation (largest difference of the log posterior: 5e-13) and compares the
posterior-mean predictions with chains of GEMMA's sampler at GEMMA's length
([results](#unified-engine-accuracy-and-speed)).

**Where the time goes** (29 genes, n = 400, 300–850 SNPs, one core, CPU seconds per gene):
top1 0.001, lasso 0.014, BLUP 0.05 (six eigen-decompositions, shared with the gate and
BSLMM), elastic net 0.39, BSLMM 0.95 median / 4.5 mean (a few genes with a diffuse
posterior over models of ~100 SNPs dominate).

**What is deliberately different from the original programs** (none of it tuned to data):

* BLUP and BSLMM are fitted to *standardised* genotypes, the scale on which FUSION applies
  all weights. GEMMA fits per-allele effects to centred genotypes, and FUSION multiplies
  those with standardised genotypes (see Findings).
* The gate uses K = XX'/p of the sample-standardised genotypes instead of plink's GRM
  (standardised by allele frequency): h² differs in the third decimal (mean +0.0015, at most
  0.009 on 29 genes; the same genes pass). h² is estimated on [0, 1): where GCTA reports a
  negative estimate, the estimate is 0 with P = 0.5, and the gene is skipped either way.
* Lasso: the lasso problem at plink's penalty is solved to convergence (plink stops its
  descent early) and the null statistic uses 400 draws once per window.
* Elastic net: one λ grid (50 values to λ_max/100) and nested folds as described; glmnet's
  folds are random per call. With `--crossval` below 3 a separate 5-fold partition chooses λ.
* BSLMM: chain length and sampler as described; SNPs are ranked for the proposal distribution
  by the likelihood ratio GEMMA intends (see Findings).
* Cross-validation folds are FUSION's (`set.seed(1); sample(N)`); the predictions of a fold
  are scaled as FUSION scales them (phenotype standardised within the training fold).

### 6. Weights: the exact re-implementations (`weights.py`, `reml.py`, `rrng.py`, `_kernel.c`)

Used by `--fusion_compat` and `--engine exact`.

**No processes, no files.** The cis window is decoded once from the packed `.bed`; folds are
index arrays; the heritability gate, the four models and five-fold cross-validation run in
memory. In batch mode all genes of a study run in one process (forked workers per window).

**REML in the eigenbasis of the GRM (`reml.py`).** GCTA factorises V = Vg·A + Ve·I at every
iteration and every trial step (O(n³), 30–100 times per gene). With A = U S U' computed once,
V⁻¹, P, the log-likelihood, its gradient, the AI matrix and the exact Hessian are sums over
the n eigenvalues, O(n·c²) per iteration for c fixed effects:

```python
d = 1.0 / (vg * S + ve)                              # V^-1 in the eigenbasis
DX = Xt * d[:, None];  W = inv(Xt.T @ DX)            # (X'V^-1 X)^-1, c x c
q = d * yt - DX @ (W @ (DX.T @ yt))                  # U'Py
logL = -0.5 * (sum(log|1/d|) + logdet(X'V^-1 X) + yt @ q)
```

The bundled `gcta_nr_robust` is not standard GCTA and does not run to the REML optimum; its
iteration was reverse-engineered from its log and is reproduced step by step (see "Findings").

**Elastic net = glmnet's coordinate descent, vectorised (`ft_elnet`).** `cv.glmnet` is 6 path
fits of 100 λ's each, and FUSION calls it 6 times per gene (5 folds + full data): 36 paths,
often > 10,000 coordinate-descent passes each because glmnet follows the path down to
λ_max/10⁴ when n > p. glmnet stops at a loose tolerance, so to obtain *its* coefficients the
passes are reproduced in the same order ("covariance" mode for < 500 SNPs, "naive" mode with
the strong rule otherwise, same warm starts, same stopping rule). What changes is the memory
layout: during the active-set passes the gradient of the active variables and their Gram
sub-matrix are kept compact and contiguous, so the inner update is a SIMD `axpy` instead of
glmnet's indexed gather:

```c
for (l = 0; l < nin; l++) {                 /* one pass over the active set               */
    k = ia[l];  gk = ga[l];
    nk = soft_threshold(gk + a[k]*xv[k], ab) / (xv[k] + dem);
    if (nk == a[k]) continue;
    d = nk - a[k];  a[k] = nk;  rsq += d * (2*gk - d*xv[k]);
    el_axpy_sub(ga, ca + l*p, d, nin);      /* ga[j] -= C[l][j] * d, contiguous, vectorised */
}
```

Element-wise updates are independent, so vectorising them does not change a single bit. The
36 fits of a gene are independent and run in a thread pool (`--threads`; the C kernel
releases the GIL). The fold assignment needs R's random numbers: `rrng.py` implements R's
Mersenne-Twister seeding and `sample()` (rejection sampling), so `set.seed(1); sample(N)` and
cv.glmnet's internal folds are identical to R's.

**Lasso = plink's coordinate descent (`ft_plink_cd`)**, ported loop for loop (same
standardisation, warm start from the marginal effects, 100 λ's, active-set rule and stopping
rule); with a given minimum λ the output is identical to plink's in all digits. plink chooses
that minimum λ from 1,000 random phenotypes with an *unseeded* generator, so FUSION's lasso
weights change from run to run; here the same Monte-Carlo procedure is seeded (`--seed`), or
λ can be fixed (`--lasso_lambda`).

**BLUP = GEMMA `-bslmm 2` in closed form**: centred genotypes, K = XX'/p, one
eigen-decomposition, GEMMA's REML search for the variance ratio (same grid, Brent and Newton
steps), effects (λ/p)·X'(λK + I)⁻¹y. Identical to GEMMA's output in all 7 printed digits.

**BSLMM = GEMMA `-bslmm 1`, the same Markov chain (`ft_bslmm`).** GEMMA's sampler is ported
proposal for proposal, together with the parts of GSL it draws from (MT19937, polar and
ziggurat normals, Marsaglia–Tsang gamma, Walker alias sampling), so that a chain started from
the same seed makes the same decisions: with `gemma -seed S` and `--seed S` the two outputs
are identical. A FUSION fit is 6 chains of 1.1 million iterations (GEMMA: 1.5–2 min each).
What makes the native chain several times faster without changing it:

* every iteration draws n normal variates for a random-effect sample that only feeds outputs
  FUSION never reads. Their values are not needed, only the position of the random stream
  after them; the polar method's accept/reject test is evaluated on the raw 32-bit integers,
  16 pairs at a time, with no logarithm or square root:

```c
uint32_t ax = |a - 2^31|, ay = |b - 2^31|;          /* x = (a - 2^31)/2^31 exactly        */
uint64_t q  = (uint64_t)ax*ax + (uint64_t)ay*ay;    /* x^2 + y^2 = q / 2^62               */
cnt += (q + 8192 < (1ULL << 62));                    /* accepted; pairs within rounding of */
bad |= ... ;                                         /* the circle are redone as GSL does  */
```

* log det(H) = Σ log(1 + s_i σ_b²) is taken as the logarithm of products of up to 64 terms
  (7 instead of 400 calls to `log`); the k × k matrix X_γ'H⁻¹X_γ is built from 8-lane dot
  products of the rotated genotypes, half of it (it is symmetric), with no allocation;
* the polygenic posterior mean is only formed for the 1,000 recorded iterations;
* the 6 chains of a gene run in parallel threads.

**Sharing across phenotypes.** Phenotypes with the same cis window and individuals (isoforms,
splice junctions, conditions) share genotype decoding and standardisation, the GRM and its
eigen-decomposition, GEMMA's per-fold kinship eigen-decompositions, plink's standardised
genotypes and the Monte-Carlo null for the lasso λ. Folds are the same for every phenotype
(they depend only on N).

## Equivalence: what "the same output" required

Agreement is checked with `bench/compare_tables.py` (cells equal as text, or numerically
within one unit of the last printed digit) and `bench/compare_weights.py` (objects of the
`.wgt.RDat` files). To get there the following behaviours of the originals are reproduced:

* R's `format()` of data frames (`rformat.py`: significant-digit selection, fixed vs
  scientific, common formatting per column, `NA` vs `NaN`), checked against R on 30,000 random
  vectors.
* R's `scale()`/`colMeans()`/`sum()` accumulate in 80-bit long double; the kernel does the
  same, which makes standardised genotypes (and e.g. all top1 weights) bit-identical on x86.
* plink (without `--keep-allele-order`) rewrites every fileset with A1 = minor allele, and
  prints phenotypes and effects with 6 significant digits using round-half-to-even on exact
  decimal ties (not `printf("%g")`). FUSION's weights are per plink's A1, and its models see
  the 6-digit phenotype.
* GCTA's `.hsq` file (6 decimals; P-value with 4 significant digits computed as
  0.5·(1 − cdf), hence 0 or a multiple of 2⁻⁵³ below ~1e-15), GEMMA's `%.6e` effects.
* glmnet 5.2 (`cv.glmnet`: each fold fits its own λ sequence, predictions are linearly
  interpolated to the master sequence, `lambda.min` is the largest λ at the minimum).
* with `--fusion_compat`, the defects of the tool chain listed below.

Things that cannot agree digit for digit, and how they are compared instead:

* **lasso with FUSION's default (random) minimum λ**: compared as weight correlation and CV R²
  (and exactly, via a plink wrapper that passes a fixed λ to both).
* **`--perm`** permutations are unseeded in FUSION.
* **BSLMM** is an MCMC whose seed FUSION leaves to GEMMA's clock; it is compared exactly by
  giving both the same seed (`gemma -seed`), and FUSION as a whole through a GEMMA wrapper
  that adds the seed.
* glmnet/Eigen sum dot products in SIMD lanes whose association order depends on the build;
  differences of 1 ulp in a gradient can in principle move a convergence decision. In all
  719 gene fits compared, the elastic-net weights agree with glmnet's to ≤ 1.1e-12 relative.

## Findings about the original tools

Found while matching outputs. The first group changes the numbers FUSION writes; falconer twas
does **not** reproduce these by default and does so only with `--fusion_compat` (which is
how the exact comparisons in this document were made). The effect of switching them off is
quantified under [Benchmarks](#the-defects-in-isolation---engine-exact-vs---fusion_compat).

**Defects of the weight computation (not reproduced by default)**

1. **`gcta_nr_robust` reports standard errors that are 1/√2 of the asymptotic ones, and
   stops short of the REML optimum.** Its "real Hessian" matrix is −2× the Hessian of the log
   likelihood while the gradient is that of the log likelihood, so each update is half a
   Newton step (linear convergence with ratio ½, stopped when the step is < 1e-4 relative),
   and the reported covariance matrix is the inverse of that matrix, i.e. half the inverse
   observed information. Example (n = 400): reported h² = 0.344139 (SE 0.053385); REML
   optimum 0.344168, SE 0.0755. Its LRT P-value is 0.5·(1 − cdf), which is 0 or a multiple of
   2⁻⁵³ below ~1e-15. *Default:* the REML optimum (one-dimensional search, Newton polish), SE
   from the inverse observed information, P from the survival function.
2. **Cross-validation of lasso / BLUP / BSLMM uses sign-flipped weights at some SNPs.** Each
   training fold is written with `plink --keep --make-bed`, which swaps A1/A2 of SNPs whose
   minor allele in the fold differs from the full sample; the effects estimated on that
   fileset are matched back by SNP name only. This lowers the cross-validated R² of BLUP in
   essentially every gene (by 0.001 on average, up to 0.02) and of the lasso in some, but not
   of enet and top1 (computed in R), so the model comparison that picks the model used in the
   TWAS is slightly biased against lasso/BLUP/BSLMM. *Default:* effects are aligned.
3. **GEMMA's BSLMM ranks SNPs with the wrong statistic.** `BSLMM::CopyFromParam` sets the
   search range of the variance ratio λ from the bounds of h (`l_min = cPar.h_min; l_max =
   cPar.h_max`, i.e. 0 and 1 instead of 1e-5 and 1e5). With a lower bound of 0 the search
   grid degenerates to NaN, and the single-SNP "maximum-likelihood ratio" that orders the
   SNPs for the initial model and the proposal distribution becomes the larger of the
   likelihoods at λ = 0 and λ = 1. The chain still targets the same posterior (the ranking
   only shapes the proposals), so results are statistically equivalent. *Default:* the
   maximum-likelihood ratio.
4. **Numbers pass through text files**: the models see the phenotype with 6 significant
   digits (plink's `.fam`), lasso effects have 6 and GEMMA effects 7 digits, h² 6 decimals.
   *Default:* full precision (weights change in the 6th digit).
5. **`--resid` + a monomorphic SNP** gives `NaN` genotypes (the second `scale()` is not
   followed by the zeroing step) and `NA` cross-validation. *Fixed in both modes.*
6. **BLUP and BSLMM weights are on a different scale from the genotypes they are applied
   to.** GEMMA is given the plink fileset and estimates per-allele effects of centred,
   unscaled genotypes; FUSION uses them as `wgt.matrix` and multiplies them – in its
   cross-validation and in the TWAS test – with *standardised* genotypes, like the weights
   of the other models (which are estimated on standardised genotypes). Relative to the
   fitted model this down-weights low-frequency SNPs by their standard deviation.
   `--fusion_compat` and `--engine exact` keep this convention; the unified engine fits
   BLUP and BSLMM to standardised genotypes, so model and use agree.

**Other observations**

7. **FUSION's lasso and BSLMM are not reproducible run to run**: plink sets the lasso's
   minimum λ from an unseeded Monte-Carlo draw (it varies by ~0.5%; weight vectors of two runs
   correlate > 0.999 but are not identical), and GEMMA seeds its chain from the clock.
   falconer twas seeds both (`--seed`).
8. **`--rn` overwrites the user's `--pheno` file** with the rank-normalised values, and
   `--covar` writes `<pheno>.resid` next to it: concurrent FUSION jobs sharing a phenotype
   file interfere. falconer twas writes neither.
9. **GEMMA writes to `./output/`** while FUSION reads next to `--tmp` (fusion_twas issue #19),
   so `blup`/`bslmm` yield no weights unless `output` is symlinked.
10. **BSLMM can be extremely slow for weakly heritable genes, and its posterior there has
   two regimes.** Besides the sparse models (a handful of SNPs) the posterior puts a few
   percent of its mass on diffuse models with ~100 SNPs of tiny effect each (a second way of
   writing a polygenic component). When GEMMA's chain wanders there, each iteration costs
   O(n·k²); and a chain visits that regime rarely but for long stretches, so the fraction of
   time spent there – and with it the weights – is the noisiest part of any finite chain
   (two GEMMA-length chains differ by 0.3–3% of the predicted values). The blocked sampler of
   the default engine makes those models cheap and crosses between the regimes faster.
11. **TWAS**: a weight file without `hsq` gets the heritability of the previous gene in
   FUSION's output (now `NA`; `FASTTWAS_FUSION_COMPAT=1` restores it); FUSION stops on GWAS
   files with empty fields.
12. **pyfocus** aborts the whole chromosome when a region contains a SNP that is monomorphic
   in one ancestry's reference panel (falconer twas reports the region and continues), and for
   MA-FOCUS pairs the models of the per-ancestry databases by model number, tissue and panel
   name rather than gene ID, so independently built databases silently share no genes
   (packed panels are paired by gene ID). Rows with exactly tied PIPs can come out in either
   order.

## Benchmarks

Environment: SLURM cluster, Intel Xeon Gold nodes (one job = the stated number of physical
cores), R 4.5.1 with glmnet 5.2, plink 1.90b7.11, FUSION's `gcta_nr_robust` (GCTA 1.21),
pyfocus 0.803 (Python 3.9, numpy 1.23), falconer twas on Python 3.12 / numpy 2.3 / scipy 1.16 / gcc.
BLAS is single-threaded everywhere. Times are wall-clock and summed over the runs of a row
(e.g. the 22 per-chromosome R processes of one trait); CPU = user + system.

Data. *Real*: the CMC brain RNA-seq panel distributed with FUSION (5,419 genes), FUSION's 1000
Genomes LD reference (EUR n = 489, AFR n = 600 for the second ancestry of MA-FOCUS), a
prostate-cancer GWAS (PRAD) and 50 simulated GWAS. *Simulated chain*: expression of 440 genes
(20 per chromosome) in 400 EUR and 500 AFR individuals with shared causal eQTLs, covariates
and missing genotypes; 20 GWAS per ancestry whose traits are mediated by 8 causal genes each.
FUSION baselines for weights use lasso + top1 + enet (no GEMMA available) and a plink wrapper
that fixes the lasso's minimum λ, so that every number can be compared.

### Timings

| benchmark | runs | wall (s) | CPU (s) | peak RSS (MB) |
|---|---:|---:|---:|---:|
| **Weights, 40 genes (EUR, n=400), lasso+top1+enet: FUSION.compute_weights.R** | 40 | 390.4 | 325.9 | 270 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights, one process per gene, 1 thread | 40 | 143.7 | 141.7 | 127 |
| **Weights, 40 genes, with covariates: FUSION** | 40 | 804.1 | 338.1 | 273 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights, one process per gene, 1 thread | 40 | 144.5 | 142.9 | 127 |
| **Weights, genome-wide simulation EUR (covariates, lasso+top1+enet): FUSION** | 440 | 4376.0 | 3945.8 | 280 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights --fusion_compat, batch mode, 8 processes | 1 | 176.4 | 1333.3 | 279 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights --fusion_compat, batch mode, 1 process | 1 | 1313.5 | 1304.8 | 188 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights --fusion_compat, 8 proc., blup+lasso+top1+enet | 1 | 283.2 | 1355.6 | 197 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights --fusion_compat, 8 proc., blup+lasso+top1 (no enet) | 1 | 23.9 | 167.0 | 304 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights, exact solvers without the defects (earlier default), 8 processes | 1 | 135.2 | 1021.8 | 284 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights --fusion_compat, 8 processes, in the same job as the unified 8-process rows | 1 | 153.0 | 1095.6 | 284 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights, unified engine (default), lasso+top1+enet, 8 processes | 1 | 38.2 | 259.3 | 280 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights, unified engine, blup+lasso+top1+enet, 8 processes | 1 | 38.6 | 276.3 | 284 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights, unified engine, blup+lasso+top1+enet, 1 process | 1 | 239.0 | 226.5 | 310 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights, unified engine, all five models (with BSLMM), 8 processes | 1 | 457.8 | 3380.3 | 288 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights, unified engine, all five models (with BSLMM), 1 process | 1 | 2220.3 | 2205.5 | 318 |
| **Weights, all five models (BLUP and BSLMM via GEMMA), 6 genes: FUSION** | 6 | 4832.8 | 6702.5 | 268 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights --fusion_compat, one process per gene, 1 thread | 6 | 874.4 | 869.8 | 138 |
| **Weights, genome-wide simulation AFR: FUSION** | 439 | 7860.0 | 7417.9 | 282 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas weights, batch mode, 8 processes | 1 | 344.9 | 2701.6 | 285 |
| **One-time panel conversion, CMC brain panel (5,419 .wgt.RDat), 8 threads** | 1 | 25.6 | 27.3 | 993 |
| **TWAS, CMC brain panel (5,419 genes), 1 trait (PRAD), 22 chr: FUSION.assoc_test.R** | 22 | 687.7 | 907.9 | 1482 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas assoc, packed panel, 1 process | 1 | 31.1 | 30.4 | 875 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas assoc, packed panel, 8 processes | 1 | 14.4 | 42.8 | 875 |
| **TWAS, CMC panel, 1 simulated trait, 22 chr: FUSION** | 22 | 904.1 | 1160.5 | 1621 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas assoc, 50 traits in one run, 8 processes | 1 | 95.7 | 444.8 | 2112 |
| **TWAS, simulated panel, 1 trait, 22 chr: FUSION** | 22 | 357.9 | 367.1 | 1539 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas assoc, 1 trait, 1 process | 1 | 9.2 | 8.9 | 638 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas assoc, 20 traits in one run, 8 processes | 1 | 33.7 | 102.6 | 1084 |
| **Joint/conditional, CMC panel, PRAD, 22 chr: FUSION.post_process.R** | 22 | 455.5 | 320.6 | 1978 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas post | 1 | 26.1 | 22.1 | 637 |
| **Joint/conditional, simulated panel, trait 1: FUSION** | 22 | 301.7 | 292.4 | 1861 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas post | 1 | 13.2 | 9.7 | 328 |
| **FOCUS, CMC panel, PRAD, 22 chr: pyfocus** | 22 | 463.6 | 438.8 | 417 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas focus, one process | 1 | 15.9 | 14.2 | 927 |
| **MA-FOCUS (EUR+AFR), CMC panel, 22 chr: pyfocus** | 22 | 684.0 | 703.8 | 568 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas focus, one process | 1 | 29.8 | 27.6 | 1458 |
| **FOCUS, simulated panel, trait 1: pyfocus** | 22 | 376.0 | 361.9 | 419 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas focus | 1 | 20.8 | 18.4 | 570 |
| **MA-FOCUS, simulated panels (EUR+AFR), trait 1: pyfocus** | 22 | 459.9 | 429.9 | 545 |
| &nbsp;&nbsp;&nbsp;↳ falconer twas focus | 1 | 29.1 | 24.6 | 1007 |

Notes.
* **Weights, `--fusion_compat`**: per gene, FUSION spends ~9–18 s (EUR n = 400 / AFR n = 500;
  lasso + top1 + enet); the exact engine ~3–6 CPU-s with the elastic net and ~0.4 CPU-s
  without it. Reproducing `cv.glmnet`'s numbers means running its ~36 × 10⁴ coordinate-descent
  passes per gene; the unified engine, which does not have to, needs ~0.8 CPU-s per gene for
  blup + lasso + top1 + enet together (see the next section).
* **BSLMM, `--fusion_compat`**: a GEMMA chain of 1.1 M iterations takes 69–100 s for models of
  a few SNPs (exact engine 5–13 s) and several minutes when the chain visits models with ~100
  SNPs (about a third of GEMMA's time there: both are then bound by the same dense linear
  algebra, for which the kernel calls scipy's `dsyrk`/`dpotrf`). FUSION runs 6 chains per
  gene. The unified engine's blocked sampler needs ~10 CPU-s per gene for all 6.
* **Many traits**: in `assoc` the first trait costs ~30 CPU-s and each further one ~9 CPU-s
  (parsing its file and the per-pattern solves); 50 traits take 96 s on 8 cores, against
  ~12.5 h of FUSION runs. Peak memory grows from 0.9 GB to 2.1 GB.
* **Many phenotypes per window** (`weights`): 96 phenotypes in 12 windows, blup + lasso + top1,
  1 core (laptop): 9.8 s with sharing of the genotype-only computations, 17.9 s without;
  identical output.
* FUSION's TWAS peak memory is 1.5–2 GB per chromosome process, falconer twas 0.9 GB for all
  chromosomes.

### Unified engine: accuracy and speed

The default engine is not meant to return FUSION's digits, so it is validated on what the
weights are for: prediction. Four comparisons on the simulated EUR study (440 phenotypes,
n = 400, 5 covariates; `bench/slurm/uni_eval.sh`, outputs in `bench/results/unified_eval.txt`).

**(1) Same genes, same cross-validated R².** 312 genes pass the heritability gate, against
313 in the exact mode (the one gene that differs has an LRT P-value at the threshold; h²
differs by +0.0018 on average because the kinship is standardised differently).
Mean cross-validated R² over the 312 genes (FUSION's folds and statistic):

| model | `--fusion_compat` (= FUSION) | unified | per-gene difference (min … max) | weight correlation, median (5th pct) |
|---|---:|---:|---|---|
| top1 | 0.1698 | 0.1698 | 0 | 1.0000 |
| lasso | 0.2126 | 0.2172 | −0.009 … +0.228 ¹ | 0.9999 (0.88) |
| enet | 0.2173 | 0.2174 | −0.054 … +0.028 | 0.997 (0.93) |
| blup | 0.1625 | 0.1680 | −0.019 … +0.167 ¹ | 0.970 (0.93) ² |

Against the exact solvers *without* the defects (`--engine exact`, all five models, the 126
genes whose GEMMA-length chains finished within the job's 90 minutes on 8 cores): lasso
0.2518 vs 0.2517 (unified), enet 0.2533 vs 0.2531, blup 0.1807 vs 0.1831, **bslmm 0.2549
vs 0.2635**.
¹ the gain is the fold sign-flip defect of FUSION's cross-validation (Findings 2), which the
unified engine does not have. ² BLUP/BSLMM weights are on the standardised-genotype scale
here and on the per-allele scale in FUSION (Findings 6), so they are not expected to be
proportional.

**(2) Accuracy against the truth, out of sample.** The simulation knows each gene's causal
effects. For the 89 individuals of the reference panel that were *not* in the expression
study, the table gives the mean squared correlation between the predicted expression (weights
× standardised genotypes, as FUSION applies them) and the true genetic value
(`bench/eval_truth.py`):

| weights from | genes | top1 | lasso | enet | blup | bslmm |
|---|---:|---:|---:|---:|---:|---:|
| `FUSION.compute_weights.R` (lasso penalty fixed) | 312 | 0.6861 | 0.8454 | 0.8427 | – | – |
| falconer twas `--fusion_compat` (Monte-Carlo lasso penalty) | 312 | 0.6861 | 0.8486 | 0.8427 | 0.6457 | – |
| **falconer twas, unified engine** | 312 | 0.6861 | 0.8484 | 0.8408 | 0.6611 | 0.8587 |
| falconer twas `--engine exact` (GEMMA-length chains) | 126 | 0.6892 | 0.8570 | 0.8537 | 0.6108 | 0.8551 |
| **falconer twas, unified engine**, same 126 genes | 126 | 0.6892 | 0.8570 | 0.8501 | 0.6241 | 0.8732 |

top1 and lasso are unchanged; the elastic net is within 0.2–0.4% (its penalty is chosen on
different folds; a twice finer λ grid changes nothing: cross-validated R² 0.1579 vs 0.1578
on the 40-gene set); BLUP and BSLMM are slightly *more* accurate, which is the effect of
fitting them on the scale on which the weights are used.

**(3) The blocked BSLMM sampler against GEMMA-length chains** (`bench/test_unified.py --long`,
6 genes; error = r.m.s. difference of the predicted values relative to their r.m.s., against
the mean of two chains of GEMMA's sampler with 100,000 + 1,000,000 iterations):

| gene (p SNPs; posterior) | default chain, 8 seeds: median / max | two GEMMA-length chains against each other | time per chain: blocked / GEMMA-length ³ |
|---|---|---|---|
| CPT1B (304; 3 SNPs) | 0.4% / 0.8% | 0.3% | 0.04 s / 1.1 s |
| H1F0 (420; 3–30 SNPs) | 1.2% / 8.7% | 0.8% | 0.23 s / 2.4 s |
| GP1BB (597; 3–5 SNPs) | 1.9% / 3.4% | 1.1% | 0.08 s / 3.2 s |
| TRABD (401; h² ≈ 0) | 3.1% / 15% | 1.2% | 0.08 s / 1.7 s |
| CHKB (298; 13–86 SNPs) | 4.8% / 11% | 2.8% | 1.6 s / 17 s |
| CACNA1I (413; 35–130 SNPs, polygenic) | 1.3% / 2.9% | 1.3% | 6.5 s / 78 s |

Every accepted update agrees with a from-scratch evaluation of the log posterior to 5e-13.
The Monte-Carlo error of the 6,000-sweep chain is 1–4× that of GEMMA's 1.1 million
iterations, and small against the differences between models; it is largest where there is
least signal. ³ laptop; the long chains here are GEMMA's sampler in this code base without
its unused draws, i.e. already several times faster than GEMMA itself (69–100 s per chain
for genes with a sparse posterior, on the cluster).

**(4) The TWAS itself.** The 20 simulated GWAS were tested with the weights of either engine
(`bench/compare_twas_runs.py`, `bench/results/unified_twas.txt`; lasso + top1 + enet in both;
6,198 gene-trait tests in common):

| | FUSION-exact weights | unified engine |
|---|---:|---:|
| TWAS Z, correlation between the two | | 0.985 (0.998 where the same model is selected, 82% of tests; median \|ΔZ\| 0.03) |
| truly causal gene-trait pairs tested / significant (Bonferroni) | 125 / 111 | 124 / 110 |
| mean χ² at the causal genes | 494 | 502 (504 with all five models) |

Most of the difference between the two Z-scores comes from genes where two models have
nearly the same cross-validated R² and the other one is selected, not from the weights of a
given model.

**Speed** (cluster, 8 processes; the first four rows ran back to back in one job on one node):

| 440 phenotypes, 312–313 with weights | models | wall (s) | CPU (s) |
|---|---|---:|---:|
| `FUSION.compute_weights.R` (22 jobs, summed) | lasso, top1, enet | 4,376 | 3,946 |
| falconer twas `--fusion_compat` | lasso, top1, enet | 153 | 1,096 |
| falconer twas, unified engine | lasso, top1, enet | 38 | 259 |
| falconer twas, unified engine | blup, lasso, top1, enet | 39 | 276 |
| falconer twas, unified engine | blup, lasso, top1, enet, bslmm | 458 ⁴ | 3,380 |
| falconer twas `--engine exact` (GEMMA-length chains) | all five | > 5,400 (127 genes done) | |
| FUSION with GEMMA | all five | ≈ 800 s *per gene* (6 genes measured) | |

Per gene the unified engine needs ~0.8 CPU-s for the four non-MCMC models (FUSION: ~10 s for
three) and ~10 CPU-s more for BSLMM (FUSION: ~13 min). ⁴ 316 s (2,205 CPU-s) on a second
node type; the BSLMM part is dense linear algebra through scipy's BLAS and varies more
between machines than the rest. One process: 239 s for blup + lasso + top1 + enet (the
exact engine: 1,314 s for lasso + top1 + enet), 2,220 s for all five models (on the second
node type).

### Equivalence

| what | reference | size | result |
|---|---|---|---|
| number formatting (`rformat.py`) | R 4.5.1 `format()` | 30,000 random vectors | no mismatch |
| GRM | plink `--make-grm-bin` | 40 genes, 3.2 M entries | bit-identical (float32) |
| CV folds | R `set.seed(1); sample(N)`, `cut()` | 2,800 (N, k) pairs | identical |
| REML: h², SE, logL, LRT, P, iterations | `gcta_nr_robust` | 680 runs (n = 120 and 400, ± covariates; 27 with rejected steps; failures; negative estimates) | all equal as printed; same runs fail |
| lasso kernel, given λ | `plink --lasso h2 λ` | 120 runs | every reported effect identical |
| lasso, Monte-Carlo λ | plink (unseeded) | 8 genes × 10 runs | mean λ ratio 1.0035 (run-to-run s.d. 0.3–0.9%) |
| BLUP | `gemma -bslmm 2` (GEMMA 0.98.5) | 30 runs (15 genes; all individuals and an 80% subset) | every effect identical in the 7 digits GEMMA prints (also within 2e-7 of `rrBLUP::mixed.solve`) |
| BSLMM, same seed | `gemma -bslmm 1 -seed S` | 36 chains (15 genes × {all, 80% subset}; 6 of full length, 30 of 110,000 iterations) | α, β, γ of every SNP identical: the two programs run the same chain |
| all five models through FUSION | FUSION + plink λ wrapper + GEMMA `-seed` wrapper | 6 genes | weights of bslmm, lasso and top1 identical, blup 1e-17, enet 2e-13; all cross-validation statistics equal (≤ 1e-13 relative) |
| random-number stream | libgsl 2.8 (mt19937, gaussian, ziggurat, gamma, discrete) | 190 draws, 5 seeds | same stream; 5 values differ in the last bit |
| weights, 40-gene simulation, ± covariates | `FUSION.compute_weights.R` | 29 + 31 genes pass the gate (same genes) | top1 bit-identical on x86; enet ≤ 2e-13; CV R² ≤ 1e-15, CV P ≤ 3e-13 (relative); lasso (random λ in FUSION): weight correlation ≥ 0.9997 |
| same, deterministic lasso | FUSION + λ wrapper | 29 + 31 genes | lasso weights identical; all CV statistics as above |
| `--rn`, `--rn --covar`, `--covar --resid`, `--hsq_set`, `--crossval 0`, `--crossval 3`, phenotype from `.fam` | FUSION + λ wrapper | 7 settings × 6 genes | all equal, same tolerances |
| weights, simulated chain, EUR / AFR | FUSION + λ wrapper | 313 / 304 genes (of 440; same genes) | enet ≤ 1.1e-12, lasso ≤ 3e-15, top1 ≤ 3e-16, CV P ≤ 1.1e-12 |
| TWAS, CMC panel, PRAD | `FUSION.assoc_test.R` | 23 tables (22 chr + MHC), 5,419 genes | 97,502 cells identical, 40 rounding ties, 0 beyond |
| TWAS, 2 of the 50 traits | FUSION | 44 tables, 10,764 rows | 193,740 identical, 11 ties, 1 `BEST.GWAS.ID` between two SNPs with equal \|Z\| |
| TWAS, simulated chain (each side on its own weights) | FUSION | 66 tables, 933 rows | 16,786 identical, 8 ties, 0 beyond |
| `--threads 8` vs 1 | falconer twas | 22 tables | byte-identical |
| conditional analysis, CMC panel, PRAD | `FUSION.post_process.R` | 97 files, 1.13 M cells | 1 tie, 1 P-value 3.0e-323 vs 2.5e-323 |
| conditional analysis, simulated chain, same TWAS tables as input | FUSION | 703 files, 2.15 M cells | 50 ties; 16 cells beyond, all P-values < 1e-322 |
| conditional analysis, simulated chain, each side on its own TWAS tables | FUSION | 703 files | 688 files agree; in the others a TWAS Z printed one unit apart (−1.266 / −1.267) moves the conditional Z of its locus in the 3rd decimal |
| FOCUS, CMC panel | pyfocus | 874 rows | identical |
| MA-FOCUS, CMC panel, EUR + AFR LD | pyfocus | 1,056 rows, 31,680 cells | identical (two rows with tied PIP in swapped order) |
| FOCUS, simulated chain | pyfocus | 775 rows | identical |
| MA-FOCUS, simulated chain (EUR + AFR weights, GWAS and LD) | pyfocus | 578 rows, 17,340 cells | identical, with the same databases and with the two packed panels used directly |

Raw comparison outputs are in `bench/results/`.

### The defects in isolation: `--engine exact` vs `--fusion_compat`

Same data, same solvers (simulated EUR study, 440 phenotypes, lasso + top1 + enet), with and
without the defects of the original tool chain (`bench/compare_modes.py`):

| | `--fusion_compat` (= FUSION) | `--engine exact` |
|---|---|---|
| genes passing the heritability gate | 313 | 313 (same genes) |
| h² | gcta_nr_robust's stopping point | REML optimum: +4.4e-5 on average, at most 8.7e-5 higher |
| SE of h² | half the inverse information | × 1.415 (1.4143–1.4203) |
| weights (top1, enet, lasso) | computed from 6-digit phenotypes, printed with 6–7 digits | relative difference ~1e-6 (median), ≤ 1.1e-4 |
| cross-validated R², top1 and enet | | unchanged |
| cross-validated R², lasso | sign-flipped SNPs in some folds | +0.0044 on average; −0.007 to **+0.227** per gene |
| cross-validated R², BLUP (40-gene set) | idem | +0.0013 on average; −0.004 to +0.021 |

The fold-level allele swap is therefore not cosmetic: for individual genes it removes most of
the lasso's cross-validated R², and with it the lasso from the model FUSION would select.

### Reproducing

`sim/simulate_expression.py` and `sim/simulate_gwas.py` generate the test data from any PLINK
reference panel (we used the FUSION 1000 Genomes LD reference, EUR and AFR): expression of
genes with random cis architectures (0–0.5 cis-h², 1 causal SNP to highly polygenic, 10% null
genes), covariates, 0.2% missing genotype calls, a random subset of the panel as "study"; a
second ancestry with the same causal eQTLs and correlated effects; and GWAS summary statistics
of traits mediated by the true genetic component of expression of a few genes plus a polygenic
background, with exactly the LD of the panel, per-trait missing SNPs and flipped alleles.
Nothing in falconer twas is tuned to these simulations; the real-data benchmarks use the CMC brain
RNA-seq panel distributed with FUSION and a prostate-cancer GWAS.

```bash
python3 sim/simulate_expression.py --bfile-chr LDREF/1000G.EUR. --glist glist-hg19 --chroms 1-22 \
    --n-genes 20 --keep-n 400 --seed 21 --out expr_eur
python3 sim/simulate_expression.py --bfile-chr LDREF/1000G.AFR. ... --shared-with expr_eur --out expr_afr
python3 sim/simulate_gwas.py --ref-chr LDREF/1000G.EUR. --expr-sim expr_eur --n-traits 20 --out gwas/eur
python3 sim/simulate_gwas.py --ref-chr LDREF/1000G.AFR. --expr-sim expr_afr --causal-from gwas/eur.truth.tsv --out gwas/afr

python3 bench/compare_weights.py FUSION_WEIGHTS_DIR FAST_WEIGHTS_DIR      # .wgt.RDat vs .wgt.RDat
python3 bench/compare_tables.py fusion.dat fast.dat --key ID --ignore PANEL,FILE
python3 bench/test_reml.py GCTA_DIR SIM_DIR         # REML vs gcta_nr_robust runs (bench/slurm/gcta_logs.sh)
python3 bench/test_lasso.py PLINK SIM_DIR TMP       # lasso kernel vs plink --lasso
python3 bench/test_gemma.py GEMMA SIM_DIR TMP [n] [seed] [--steps W,S]   # BLUP and BSLMM vs GEMMA
python3 bench/test_gslrng.py libgsl.so              # random-number stream vs GSL
python3 bench/test_blup.py BFILE PHENO [Rscript]    # BLUP vs dense formulas and rrBLUP
python3 bench/compare_modes.py RUN_A RUN_B          # two weight runs of the same data (e.g. --fusion_compat vs default):
                                                    #   gate, h2, CV R2 per model, weight correlations
python3 bench/eval_truth.py --truth SIM/truth_beta.tsv.gz --genes SIM/genes.tsv --bfile-chr LDREF/1000G.EUR. \
    --study-fam SIM/study.1.fam RUN_A [RUN_B ...]   # out-of-sample accuracy against the simulated truth
python3 bench/test_unified.py SIM_DIR [--long]      # unified engine: profile REML, incremental updates of the
                                                    #   blocked BSLMM sampler, its results vs GEMMA-length chains
python3 bench/test_weights_parts.py grm|cut ...     # GRM vs plink --make-grm-bin; folds vs R
python3 bench/test_rformat.py Rscript 30000         # number formatting vs R
```

`bench/slurm/` holds the job scripts that produced the tables (baselines, timing wrapper
`timeit.py`, the plink wrapper `plink_fixed_lambda.sh` for a deterministic FUSION lasso);
`bench/results/` the raw timing log and comparison outputs.

## Efficiencies that are not general

**Used by the default engine, because they change the digits but not the method** (they are
excluded from `--fusion_compat`, which has to return the original programs' numbers):

* *Stopping the elastic-net path at λ_max/100.* In glmnet > 80% of the time is spent below
  that, which cross-validation almost never selects.
* *One λ grid and nested folds for the elastic net* (16 path fits instead of 36), and solving
  the lasso at its final penalty instead of following plink's 100-step path.
* *One kinship for the heritability gate, BLUP and BSLMM.* plink's GRM (standardised by
  allele frequency, pairwise-complete) and GEMMA's kinship (centred, unscaled) are different
  matrices; reproducing both needs two families of eigen-decompositions.
* *A different Markov chain for BSLMM*: blocked updates, Rao-Blackwellised effects, 6,000
  sweeps. Same posterior, different (and far fewer) random numbers.

**Not used**, because they would only pay off for particular data or would change what is
estimated:

* **A cap on the BSLMM model size** below GEMMA's 300 SNPs would bound the cost of the genes
  with a diffuse posterior (the slowest 10% of genes take most of the BSLMM time), but it
  truncates the prior, and by how much that matters depends on n and the architecture.
* **Stopping a BSLMM chain when its running average has settled** would save most sweeps for
  strongly heritable, sparse genes, but the regime switches described under Findings make
  "settled" unreliable exactly for the genes where it matters; the chain length is fixed.
* **Variational or point-estimate approximations of BSLMM** are much faster still but are
  different estimators with different accuracy.
* **One Gram matrix for all folds.** X'X of a training fold is the full X'X minus the
  held-out part; with a few hundred SNPs the covariance-updating solver only ever forms the
  columns of active SNPs, so there is little to save. It would matter for very dense fits.
* **A Monte-Carlo lasso penalty shared across genes** (one random matrix per study instead of
  per window) saves a 400 × n × p product per window but correlates the noise across genes.

## Limitations and deviations

* BSLMM chain length: 1,000 burn-in + 5,000 recorded sweeps in the default engine; with
  `--fusion_compat` / `--engine exact` GEMMA's default as run by FUSION (100,000 burn-in +
  1,000,000 sampling steps, every 1,000th recorded). `--bslmm_steps` changes either.
* The default engine is validated for accuracy, not for digits: its weights correlate with
  those of the exact engine (0.94–1.0 depending on the model, see Benchmarks) but are not
  equal, and BSLMM weights carry Monte-Carlo error of a few percent of the predicted values.
  Use `--fusion_compat` where FUSION's numbers themselves are required.
* Individuals with a missing phenotype are dropped up front (FUSION handles them
  inconsistently across its steps).
* `--coloc_susie_P`, `--report`, `--plot`, `focus import`'s mygene.info lookup are not implemented
  (`--coloc_P` is: single-variant coloc from the suite's shared core).
* The alleles of the weights are ordered minor-first as in FUSION's output (plink's
  convention), in both engines.
* Genetic positions (`snps$V3`) read by R can differ from the correctly rounded double in the
  last bit (R's `strtod`); irrelevant for any result.
* GEMMA's and plink's code paths that FUSION does not use (covariates in plink's lasso,
  GEMMA's probit BSLMM, `-bslmm 3`) are not ported. The BLUP/BSLMM target is GEMMA 0.98.5.

## Related work

A literature and software search (November 2026) found **no output-equivalent
re-implementation or accelerated port of FUSION** (no Python/C++/GPU version of the weight
computation, association test or post-processing) and none of FOCUS; what exists are workflow
wrappers that still call the original scripts (e.g. jgockley62/TWAS, opain's
"Calculating-FUSION-TWAS-weights-pipeline", jinghuazhao/TWAS-pipeline) – so the baselines here
are the original tools themselves. No published per-gene or per-trait runtime of FUSION or
FOCUS was found to quote; a 2025 pipeline description gives "hours–days" and 50 GB per cell
type for FUSION weight computation.

Other TWAS frameworks answer the same questions with different models and outputs, and are
therefore not candidates for an output-equivalence comparison:

* **PrediXcan / S-PrediXcan (MetaXcan)** – Gamazon et al. 2015 *Nat Genet*; Barbeira et al.
  2018 *Nat Commun*: nested-CV elastic net only, sqlite weight DBs with pre-computed SNP
  covariances, no heritability gate or best-of-models selection (`pytwas` is a pure-Python
  port of MetaXcan, not of FUSION).
* **TIGAR** (Nagpal 2019 *AJHG*; Dirichlet-process regression), **UTMOST** (Hu 2019 *Nat
  Genet*) and **JTI** (Zhou 2020 *Nat Genet*) for cross-tissue weights, **MOSTWAS**
  (Bhattacharya 2021 *PLoS Genet*; distal eQTLs), **isoTWAS** (Bhattacharya 2023 *Nat Genet*;
  multivariate isoform models), **OTTERS** (Dai 2023 *Nat Commun*) and **SUMMIT** (Zhang 2022
  *Nat Commun*) which train from eQTL summary statistics.
* Multi-ancestry weights: **METRO** (Li 2022 *AJHG*), **MAGEPRO** (Akamatsu et al., medRxiv
  2024), **SuShiE** (Lu 2025 *Nat Genet*; JAX, exports FUSION-format weights from a different
  model).
* Fine-mapping: **FOCUS** (Mancuso 2019 *Nat Genet*) and **MA-FOCUS** (Lu 2022 *AJHG*), which
  are re-implemented here; **FOGS** (Wu & Pan 2020 *Hum Genet*), **cTWAS** (Zhao 2024 *Nat
  Genet*) and **GIFT** (Liu 2024 *Nat Genet*) use different models.

For the building blocks, faster general solvers exist but none returns the numbers of the
tool FUSION calls: **glmnet** (its C++ core glmnetpp is the only bit-compatible target, and
is what `ft_elnet` reproduces), **adelie** (Yang & Hastie 2024), biglasso, snpnet/BASIL, skglm
solve the same elastic-net problem with other paths and tolerances; plink 2 has no `--lasso`;
for single-GRM REML, the spectral trick used here is that of EMMA / FaST-LMM / GEMMA, and
GCTA, LDAK, MPH or BOLT-REML converge to the REML optimum, which the binary bundled with
FUSION does not reach (see "Findings"); **rrBLUP** solves GEMMA's ridge model and is used
here as an independent check.

## Licence

GPL-3.0, as FUSION, FOCUS/MA-FOCUS, plink, GEMMA and GSL, parts of whose algorithms are ported
here (glmnet: GPL-2; `fasttwas/_gausszig.h` holds the ziggurat tables of GSL). `fasttwas/data/` contains the LD-block and gene-annotation tables
of ma-focus.
