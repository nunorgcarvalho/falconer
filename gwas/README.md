# falconer gwas

Linear association of individual genotypes with one or many quantitative traits, in a
population sample, within sibships, or in parent-offspring trios, in one pass over a PLINK
`.bed`.  The population design is the per-variant regression of PLINK 2 `--glm` (linear);
the within-family designs are the sibling-difference regression and the joint direct and
parental (non-transmitted) effect regression of trio studies.  The numbers are those of
popstatgensim's native GWAS (`cohort/gwas.py`), which this tool was written to reproduce.

```bash
falconer gwas --bfile geno --pheno pheno.txt --covar covar.txt --threads 8 --out res
#  -> res.<trait>.gwas.tsv   CHR SNP BP A1 A2 FREQ N_OBS BETA SE T P       one file per trait
falconer gwas --bfile geno --pheno pheno.txt --covar covar.txt --design sib_difference --out res
#     families are the .fam FIDs
falconer gwas --bfile geno --pheno pheno.txt --covar covar.txt --design trio --out res
#     parents are the .fam PID / MID; also BETA_PAR SE_PAR T_PAR P_PAR COV
```

Phenotype and covariate tables have a header starting `FID IID` (a leading `#` is ignored)
and are matched to the `.fam`; missing values are `NA`, `NaN`, `.` or `-9`.  `--pheno-name`
and `--covar-name` pick columns, `--keep` restricts the individuals, `--mmap` memory-maps
the `.bed`.

From Python, without files:

```python
from falconer import gwas, geno
r = gwas.assoc(G, Y, X)                       # G: (n, m) dosages, a geno.Bed, or (packed, n)
r.beta, r.se, r.t, r.p, r.freq, r.n_obs       # (m, k) per phenotype; (m,)
r = gwas.assoc(G, Y, X, design='sib_difference', family=fid)
r = gwas.assoc(G, Y, X, design='trio', mother=mo, father=fa)     # row indices into G, or
r.beta_parental, r.se_parental, r.cov                            # parental genotypes aligned with G
r.table(), r.get('lambda_gc', None, 'y1'), r.to_dict(), r.frame('y1', bim)
```

The model, the conventions (counted allele, missing calls, which individuals each design
uses, dropped covariates, undefined SNPs) and the arguments are in the docstrings of
`falconer/gwas.py`.

### Family-based designs with imputed parents: `falconer.fgwas`

`gwas.assoc` covers observed parents and sibling fixed effects.  For imputed parents (from
`falconer.fam_impute`), singletons, a sibship variance component, and the NT and robust group
estimators of Guan et al. (2025), use `falconer.fgwas` (one phenotype per call):

```python
from falconer import fgwas
d = fgwas.parents_from_fam_impute(res, n)          # a fam_impute result -> parental inputs
r = fgwas.fit(G, y, X_pcs, design='unified', family=sibship, **d)
r.beta, r.se, r.neff, r.alpha, r.beta_population
r.neff_dir, r.neff_dir_pred, r.neff_ntc, r.neff_pop, r.neff_dir_tan   # N_eff, trio units
fgwas.bias_summary(r.beta, r.se); fgwas.relative_neff(r_sibdiff, r)
```

Designs: population, sib_difference, trio, young, unified, nt, robust (Model 1 or 2).
Under population structure pass the PCs as covariates: they remove the unified estimator's
stratification bias, and a PC-mean linear imputation (`uaf_pc`) must not be used without them
(`fit` warns).  The N_eff columns compare the realized value (from the SE) with the
a-priori one from the imputation's theta_perp, and the log flags a gap above 10%
(`fam_impute/methods/neff.md`).  `gwas/bench/guan2025.py` replicates Guan et al.'s simulations with
popstatgensim; tests in `tests/api/test_fgwas_api.py`.

## In plain words

For every variant, the trait is regressed on the number of copies of one allele, together
with the covariates.  In a population sample the estimate mixes the direct effect of the
variant with everything that travels with it in the population (stratification, assortative
mating, the effects of relatives' genotypes through the environment they provide).  Within
families those confounders are shared by siblings, so comparing siblings (`sib_difference`:
the regression on the genotype after removing each family's mean) or adjusting for the
parents' genotypes (`trio`: the parents' genotype sum enters as a second regressor) leaves
the direct effect; in trios the parental coefficient estimates the "indirect" or
non-transmitted effect.

All the designs are ordinary least squares with nuisance terms that do not depend on the
variant (intercept or family indicators, covariates).  They are removed once, from the
traits and the covariates, after which each variant needs only a few sums over individuals.

## What is done differently from the obvious implementation

| step | obvious | here |
|---|---|---|
| nuisance terms | refit the full regression per variant | removed once (Frisch-Waugh-Lovell); per variant only `x'M x`, `x'M Y` (and the trio cross terms) |
| several traits | one pass per trait | one pass for all traits (one more column each) |
| genotypes | decode each block of variants to floating point, centre, multiply | never decoded to a matrix: the 2-bit code of each individual selects which of four running sums the individual's row of `[Q, M Y]` is added to; the counts, sums of squares and (trio) cross-products come from the code counts and code histograms, in integers when no call is missing |
| centring | centre the genotypes (within families) | not needed for the products: every column of `[Q, M Y]` already sums to zero within each family |
| threads | | OpenMP over tiles of 8 variants (each row of `[Q, M Y]` is read once per tile); AVX-512 / AVX2 builds picked at load time on x86-64 |

Memory is the genotypes as given (2 bits per call, or memory-mapped), `[Q, M Y]` and the
per-variant outputs.  Dense dosage matrices (which may hold non-integer, imputed dosages)
go through the obvious path in blocks, with BLAS.

## Agreement

**popstatgensim's native GWAS** (`gwas/bench/vs_popstatgensim.py`): a simulated cohort of
10,000 couples with two children each (n = 20,000 offspring in 10,000 sibships, their
parents genotyped), m = 50,000 sites on 10 chromosomes, 4 traits, 11 covariates (10 normal,
one 0/1).  Largest absolute difference over all sites and traits:

| design | beta | se | t | p | parental beta | parental se | cov |
|---|---|---|---|---|---|---|---|
| population | 2.5e-14 | 1.4e-16 | 1.1e-12 | 8.8e-13 | | | |
| sib_difference | 2.3e-15 | 4.0e-16 | 5.9e-14 | 3.4e-14 | | | |
| trio | 4.2e-15 | 6.5e-16 | 2.0e-13 | 8.6e-14 | 2.6e-14 | 5.2e-16 | 2.9e-17 |

Allele frequencies are identical.

The two programs report the same sites as undefined and use the same individuals (`n`)
and degrees of freedom.  popstatgensim reports no p-value; its p is computed here from its
`z = beta / se` with the same Student's t.  The largest relative differences (up to about
1e-7) are for estimates close to zero; standard errors agree to about 1e-14 relative.

**PLINK 2** `--glm` (v2.0.0-a.7.1, `hide-covar --covar-variance-standardize`) on the same
offspring, population design (`gwas/bench/vs_plink2.py`): BETA, SE, T and P agree to the six
significant digits PLINK 2 writes (largest relative difference 1.3e-6 for BETA, 1e-5 for P; SE and T identical as written), the allele
frequencies and call counts exactly.

## Speed

Same cohort, on one node of a shared cluster (Intel Xeon Platinum 8468; a 4-core
allocation whose cores sit on both sockets; the node was otherwise busy).  Seconds for the
association pass (genotypes in memory: packed for Falconer, popstatgensim's dense store for
popstatgensim), 4 traits:

| design | popstatgensim, 1 thread | popstatgensim, 4 threads | Falconer, 1 thread | Falconer, 4 threads | speed-up, 1 thread | speed-up, 4 threads |
|---|---|---|---|---|---|---|
| population | 14.2 | 12.8 | 3.5 | 1.1 | 4.0 | 11 |
| sib_difference | 20.9 | 26.6 | 4.8 | 1.6 | 4.4 | 17 |
| trio | 42.6 | 62.3 | 9.1 | 2.9 | 4.7 | 22 |

(popstatgensim's threads are its BLAS threads; on this allocation they did not help it.)

Peak memory of the whole process (`/usr/bin/time -v`): popstatgensim 6.1 GB, most of it the simulated genome
store; Falconer 0.84 GB, of which 0.75 GB are the three packed genotype matrices
(offspring, mothers, fathers).  Above the inputs, the association pass itself took
0.34-0.74 GB in popstatgensim (decoded blocks) and 9-15 MB in Falconer.

Against PLINK 2 (population design, the whole command from files, 4 traits):

| threads | PLINK 2 | falconer gwas | of which the pass over the genotypes |
|---|---|---|---|
| 1 | 5.8 s, 0.29 GB | 5.6 s, 0.37 GB | 3.0 s |
| 4 | 1.8 s, 0.30 GB | 3.4 s, 0.37 GB | 0.9 s |

The association pass is faster than PLINK 2's whole run; the rest of `falconer gwas` (Python
start-up, reading the tables, writing four 50,000-row tables) is not optimized.

## Tests

```bash
python3 gwas/tests/selfcheck.py       # the command (population, sibships, trios, --keep) against the API and explicit fits
python3 tests/api/test_gwas_api.py    # falconer.gwas: every design and input form, the kernel against NumPy, against explicit least squares
python3 tests/api/test_fgwas_api.py   # falconer.fgwas: designs against dense GLS / REML, Guan et al.'s theory, NT / robust, the snipar robust_est gap
```

## Not implemented

Binary traits (logistic regression, PLINK's `--glm` firth / logistic), mixed models
beyond `fgwas`'s sibship component (a sparse GRM as in snipar, leave-one-chromosome-out
polygenic adjustment as in BOLT-LMM or REGENIE), `.pgen` / BGEN input, and per-trait missing
individuals within one run (individuals missing any trait are dropped; run such traits
separately).
