<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/falcon-dark.svg">
  <img src="docs/falcon.svg" alt="Falconer" width="130" align="right">
</picture>

# Falconer

Fast, lower-memory implementations of workhorse statistical-genetics methods, built on
one shared numerical core.

```bash
bin/falconer <command> [arguments]        # or: python3 -m falconer <command> ...
```

| command | method | replaces | directory |
|---|---|---|---|
| `falconer ldsc` | LD Score regression: LD Scores, heritability, partitioned heritability, cell types, genetic correlation | `ldsc.py` | `ldsc/` |
| `falconer mesc` | mediated expression score regression | MESC | `ldsc/` |
| `falconer sldp` | signed LD profile regression | SLDP | `ldsc/` |
| `falconer twas` | TWAS: `weights`, `assoc`, `post` (joint / conditional), `focus`, `convert` | FUSION, FOCUS | `twas/` |
| `falconer greml` | REML variance components on dense GRMs (quantitative, binary, survival; many traits) | MPH / GCTA GREML | `greml/` |
| `falconer grm` | genetic relationship matrices from a PLINK .bed: one or several classes of SNPs, leave-one-chromosome-out, in one pass; RDR's three matrices; the DGREML disequilibrium matrix (DGRM) | GCTA `--make-grm(-part)`, MPH `--make_grm`, makeDGRM; popstatgensim's native GRMs, `rdr_grms`, `dgrm` | `greml/` |
| `falconer susie` | SuSiE fine-mapping of summary statistics, many loci and traits | susieR | `finemap/` |
| `falconer coloc` | fine-mapping plus colocalization of every pair of traits (coloc.susie, coloc.abf) | coloc | `finemap/` |
| `falconer prscs` | PRS-CS polygenic scores | PRS-CS | `prscs/` |
| `falconer impute` | imputation of summary statistics from a reference panel (pre-processing; one or many traits) | RAISS, SSimp | `sumstats/` |
| `falconer smr` | SMR and HEIDI tests of eQTL summary data (BESD) against one or many GWAS | SMR | `smr/` |
| `falconer magma` | MAGMA gene analysis (SNP-wise mean) and competitive gene-set analysis of summary statistics, one or many traits | MAGMA | `magma/` |
| `falconer pops` | PoPS gene prioritisation from MAGMA gene results and a gene x feature matrix (one or many traits, leave-one-chromosome-out) | `pops.py` | `pops/` |
| `falconer gwas` | linear association of individual genotypes with one or many traits: population sample, within sibships, trios (direct and parental effects) | PLINK `--glm` (linear); popstatgensim's native GWAS | `gwas/` |
| `falconer pca` | principal components of individual genotypes: exact, or randomized block Krylov | PLINK 2 `--pca`, FastPCA; popstatgensim's native PCA | `pca/` |
| `falconer fam-impute` | imputation of non-genotyped parents' (and relatives') genotypes from genotyped family members: best-method selection, glaive, linear, snipar and allele-frequency methods; `fam_impute.v1` fileset or PLINK 2 `.pgen` output | snipar's `impute`; popstatgensim's native parental imputation | `fam_impute/` |

`falconer/` is the Python package: the shared core every command imports (usable directly:
`from falconer import susie, coloc, reml`) and the command dispatcher.  `finemap/rpkg` is an
R package of the same name (`library(falconer)`) with drop-in `susie_rss()`,
`coloc.susie()` ... over the same C core.  `eval/` is the evaluation framework that records
every command against the published tool it replaces.

## Benchmarks

Every command is recorded against the published program it replaces, back to back on one
exclusive node, on held-out data (`eval/`; all numbers, with accuracy against simulated
truth, in [`eval/results/summary.md`](eval/results/summary.md)).

![Speed-up and peak-memory ratio of Falconer against the published tools on the held-out sets](eval/results/performance_gains.png)

With many traits in one call, whatever does not depend on the trait is computed once:

![Speed-up on the held-out set and on the many-trait set, per task](eval/results/performance_gains_many_traits.png)

Where a result is not the published program's (TWAS weights, summary-statistics imputation,
the smallest MAGMA p-values) the task description under `eval/tasks/` says why.

**Summary statistics are imputed once, up front.**  No command imputes GWAS summary
statistics internally (FUSION and FOCUS do, gene by gene; the corresponding Falconer steps
use the variants the GWAS reports).  Every command that matches a GWAS to a reference
prints a warning when the GWAS covers too few of the variants it needs and recommends
`falconer impute`, which fills in the reference panel's variants for any number of traits
in one pass.

The name is for D. S. Falconer, whose *Introduction to Quantitative Genetics* defined much
of what these methods estimate.  (The suite was developed under the working name
fastStatGen; inside the tool directories some package names still carry the old `fast*`
prefix.)

Each tool directory has its own README (method, optimisations, benchmarks against the
original software), `bench/` and `tests/`.

## The shared core (`falconer/`)

The tools were first written independently, each reproducing an original program, and
several of them needed the same building blocks.  Those now exist once:

| module | what | used by |
|---|---|---|
| `reml.py` | REML for one variance component in the eigenbasis of the kinship (profile search + Newton polish, conventional standard errors, likelihood-ratio test) | `falconer twas` (heritability gate, BLUP), `falconer mesc` (expression cis-heritability, through the TWAS engine), `falconer greml --solver eigen` (single trait) |
| `penreg.py`, `_penreg.c` | lasso / elastic-net path by coordinate descent; the heritability-derived lasso penalty | `falconer twas` (lasso, elastic net), `falconer mesc` (LASSO eQTL weights, through the TWAS engine) |
| `sumstats.py` | summary-statistics reader and allele alignment (coding, strand, the four orientations, sign flips), with each tool's rule as a named policy (LDSC, FUSION, FOCUS, PRSCS) | `falconer ldsc`, `falconer sldp`, `falconer twas` (assoc, post, focus), `falconer prscs`, `falconer susie` / `falconer coloc` |
| `susie.py`, `_susie.c`, `_vexp.h` | SuSiE fine-mapping (individual-level data, sufficient statistics, summary statistics with an LD matrix or reference genotypes), many traits in lock-step; credible sets and purity. Plain C core with a Python front end; the R package compiles the same C | `falconer susie` / `falconer coloc`, `falconer twas focus --finemap susie`, the R package `finemap/rpkg` |
| `coloc.py` | colocalisation: single causal variant (approximate Bayes factors, H0–H4) and every pair of SuSiE credible sets, for two traits or all pairs of many | `falconer twas assoc --coloc_P`, `falconer coloc` |
| `geno.py`, `_geno.c` | PLINK .bed reader: genotypes stay 2-bit packed (in memory or memory-mapped) and are decoded, imputed and standardised only for the SNPs a computation uses | `falconer twas`, `falconer mesc`, `falconer sldp`, `falconer susie` / `falconer coloc`, `falconer prscs` simulations |
| `gwas.py`, `_gwas.c` | per-SNP least squares on packed genotypes without decoding them to a matrix (population, sib_difference, trio), many traits per pass; in memory as `falconer.gwas.assoc` | `falconer gwas` |
| `grm.py`, `_grm.c` | genetic relationship matrices from packed or dense genotypes: decoded through a per-SNP table into float32 blocks, BLAS products in tiles of the packed lower triangle, classes of SNPs and leave-one-chromosome-out in one pass; in memory as `falconer.grm.build`, which returns the GRMSet `falconer.greml` and `falconer.he` fit; `grm.rdr` (RDR's R_oo, R_pp, R_op in one pass, parents as rows, genotypes or imputed sums) and `grm.dgrm` (DGREML's DGRM at a cost that does not grow with the number of chromosomes; see `docs/dgrm.md`) | `falconer grm` |
| `rdr.py` | RDR fits (REML through `falconer.greml`, or Haseman-Elston through `falconer.he`) on `grm.rdr`'s matrices (or, by randomized HE, on `rdr.operators`; see `rdr_stream.py`) with PCs as fixed effects or as an extra variance component, reporting the direct component and the non-direct total, which includes the variance along the PCs beyond what the genetic components predict (`falconer.rdr.fit`; see its docstring) | Python API |
| `pca.py`, `_pca.c` | the standardized genotype matrix as an operator (Z V, Z'U from packed genotypes through nibble look-up tables) and principal components, exact or randomized block Krylov; in memory as `falconer.pca.pca` | `falconer pca` |
| `he_stream.py` | randomized Haseman-Elston regression straight from packed genotypes (no n x n matrix: exact y'Ky and traces, probe estimates of tr(K_a K_k) through `pca.Standardized`, jackknife over blocks of sites); a generic operator form, used by `rdr_stream`; in memory as `falconer.he.fit_streaming` | in-memory API |
| `he_cross.py` | Haseman-Elston regression of many traits at once: every trait's variance components and every pair's genetic and error covariances, genetic correlations and h2, each trait on its own sample (no common set unless asked), from dense GRMs or straight from packed genotypes (exact terms plus a probe estimate of tr(K P_a K P_b), batched to a memory budget); delete-one-block jackknife arrays over blocks of individuals (dense) or of SNPs (genotypes) give joint SEs of any function across pairs; fits of trait subsets on the same individuals merge into one. One trait reproduces `he.fit` and `he.fit_streaming`; without covariates it is the population cross-trait covariance of the PI's round-2 extension package (`falconer.he.fit_cross`, `falconer.he.fit_cross_streaming`, `falconer.he.merge_cross`; see the module docstring) | in-memory API |
| `he_pairs.py` | Haseman-Elston regression over a set of pairs: residualized phenotype products on any number of pair-level regressors (scipy.sparse matrices or pair-table columns) with an intercept, over all pairs, the pairs with a focal member, or a list; pairs with no stored regressor through closed forms (O(n + stored pairs)); Gaussian sandwich by probes and a delete-one-block jackknife over families on hash blocks shared with `relreg` / `sibreg`; in memory as `falconer.he.fit_pairs`; also `rdr.fit`'s route for sparse matrices | in-memory API |
| `rdr_stream.py` | randomized Haseman-Elston RDR straight from genotypes (R_oo, R_pp, R_op as operators: true parents through the packed-genotype operator on the [mothers; fathers] rows, parental sums dense in BLAS blocks; the same centering, scaling and PC accounting as `grm.rdr` + `rdr.fit`); in memory as `falconer.rdr.fit_streaming` and `falconer.rdr.operators` | in-memory API |
| `rdr_ibd.py` | RDR-IBD on haplotype-class pair tables (design D-0190): free coefficients on the observed classes mapped through a calibration (`fit_classes`), the Mendelian contrast with sibling regression (`fit_contrast`), and the genome-wide correlation of direct and population effects recomputed per jackknife replicate (`direct_population_correlation`) | in-memory API |
| `relreg.py`, `sibreg.py` | relative regression: the additive variance from how relative pairs' resemblance tracks their realized genome sharing (Haseman-Elston squared-difference, squared-sum and cross-product regressions with one intercept per stratum and relationship class, combined by precision; delete-one-block jackknife over families or areas), for any relationship class, with companion analyses of what else goes with sharing (random-number placebo, fits by stratum and their contrast, cluster fixed effects, sharing gaps); two or more traits (`fit_cross`: genetic covariances and correlations, with every regression's jackknife), several relationship types pooled by inverse variance with set-minus-reference differences (`fit_by_reltype`, `fit_cross_by_reltype`, `pool`), strata with any number of levels (`by_stratum`), gene-environment interaction: V_A changing along measured properties of the pair (`gxe`), and utilities (meta-analysis, ratio and correlation jackknives, expected SEs, connected families, block composites, within- and between-stratum slopes); `sibreg` is the full-sibling front end (sibling regression, the full-sibling rule, KING sharing from counts). Reproduces the PI's sibling-regression replication and extension packages (`falconer.relreg.fit`, `falconer.relreg.fit_cross`, `falconer.sibreg.fit`; see their docstrings) | Python API |
| `fam_impute/` (`_famimpute.c`), `ped_impute/` | family-based imputation of parental genotypes: the family graph, kinship and Henderson A^-1, the method registry and engine, the `fam_impute.v1` and `.pgen` sinks; pedImpute's pedigree types, KING adapter and fitted likelihood library (`library_data/*.json`) | `falconer fam-impute` |
| `threads.py`, `build.py`, `_vec.h` | BLAS pinning before forking workers; compile-on-first-use loader for C kernels; vector helpers | all Python tools |

Consequences worth knowing:

* **One gene-model computation serves TWAS and MESC.**  `falconer mesc --compute-expscore-indiv`
  no longer fits its own REML and LASSO per gene: it runs the TWAS weights engine and
  builds the expression scores from the result, and it leaves behind a weight panel
  (`<out>.<chr>.weights.npz`) that `falconer twas assoc / post / focus` can use directly.
* **The tools no longer reproduce the original programs digit for digit where that meant
  carrying a second implementation.**  The emulations of FUSION's and MESC's bundled GCTA
  binary (which stops short of the REML optimum and reports standard errors 1/√2 of the
  conventional ones) and of PLINK's `--lasso` (whose penalty is random) were removed, with
  `falconer twas --fusion_compat`.  Heritabilities are the REML optimum with conventional
  standard errors; the lasso is solved to convergence and is reproducible for a `--seed`.
  The validation of the removed emulations against the original programs is described in
  each tool's README and in the git history.
* **One SuSiE, in one language.**  Fine-mapping used to be an R package with its own C
  code.  The C is now plain C in the core, with a Python front end and command-line tool;
  the R package remains as a thin wrapper that compiles the same file, so R users keep
  drop-in `susie_rss()` / `coloc.susie()`.  This is what lets `falconer twas focus` offer SuSiE
  over genes (`--finemap susie`) and lets TWAS and fine-mapping share one coloc.
  ColocBoost was dropped from the suite.
* **Allele handling is one piece of code**, but each tool keeps the rule of the program it
  replaces (for example, PRS-CS keeps strand-ambiguous SNPs and LD Score regression does
  not), so results did not change.

## Requirements

Python ≥ 3.9 with NumPy, SciPy and pandas, and a C compiler (kernels are compiled on first
use); `h5py` for `falconer prscs`; R ≥ 4.1 only for the optional R package `finemap/rpkg`.  The tools are run from a
checkout of this repository (they locate `falconer/` relative to their own directory).

## Benchmark and evaluation scripts

The scripts under `*/bench/` and `eval/` record how every number in the READMEs was produced
on a SLURM cluster.  They contain no host names or site paths: locations come from
`FALCONER_WORK` (work directory), `FALCONER_REF` (public reference data: `1000G/`, `LDSC/`,
`TWAS/` ...), `FALCONER_SCRATCH` and `PLINK19`; for `eval/` put them in `eval/env/site.sh`
(a template is in `eval/env/site.example.sh`).

## Tests

```bash
bin/falconer --help                  # the commands
python3 ldsc/tests/selfcheck.py      # LD Scores, regressions, shared REML / lasso, SLDP pieces
python3 greml/tests/smoke_test.py    # all falconer greml solvers and modes agree
python3 greml/tests/grm_selfcheck.py # GRM command (GCTA / MPH files, classes, LOCO, RDR, DGRM) against the API (and GCTA, makeDGRM if found)
python3 prscs/tests/selfcheck.py     # sampler and parser against the PRS-CS reference code
python3 finemap/tests/selfcheck.py   # fine-mapping and colocalization tool on a simulated panel
python3 sumstats/tests/selfcheck.py  # summary-statistics imputation against a dense reference
python3 smr/tests/selfcheck.py       # SMR / HEIDI on a simulated panel: BESD round trip, many traits, causal vs linkage
python3 magma/tests/selfcheck.py     # MAGMA gene test, gene-gene correlations and gene sets against direct computation
python3 pops/tests/selfcheck.py      # PoPS: whitening, marginal statistics and ridge against direct computation and scikit-learn
python3 gwas/tests/selfcheck.py      # GWAS command (population, sibships, trios) against the API and explicit fits
python3 pca/tests/selfcheck.py       # PCA command (exact, randomized, --keep, loadings) against a dense eigendecomposition
tests/check_finemap_vs_R.sh RLIB     # Python SuSiE / coloc against the R package, susieR and coloc
tests/check_coloc_vs_R.sh RLIB       # coloc.abf against the R package coloc
```

## Icon

The falcon is "Falcon" by Sahiruddin from [Noun Project](https://thenounproject.com/icon/falcon-8159658/)
(CC BY 3.0); `docs/falcon-dark.svg` is the same drawing recoloured for dark backgrounds.
