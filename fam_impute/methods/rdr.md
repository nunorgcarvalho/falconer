# Imputed parents in RDR: who is left out

Relatedness disequilibrium regression (RDR; Young et al. 2018) fits a phenotype on three
relationship matrices built from the probands' genotypes and their parents' (`falconer.grm.rdr`):
$R_{oo}$, $R_{pp}$ and $R_{op}$, for the variance components $v_o$, $v_p$ and $2\,\mathrm{cov}$.
With imputed parents, Falconer's RDR path **leaves out probands whose imputation knows almost
nothing about their parents beyond their own genotype** (decision D-0065: "RDR shouldn't be done on
people with near-zero information about their parents"). This page says which probands those are,
why, and how to change it. Notation as in [overview.md](overview.md).

## The rule

A proband is used when some method imputed it and its target's
$$\theta^\perp=1-\frac{\tau^2}{\tau^2_{\rm self}}\ \ge\ \texttt{min\_theta\_perp}\quad(\text{default } 0.01),$$
the identifying accuracy every method reports (`theta_perp` in the result and in
`probands.tsv`). $\theta^\perp$ is 0 for a lone proband imputed from allele frequencies (`uaf_*`), 1
for a trio, and in between for everything relatives-based.

| what imputed the proband | $\theta^\perp$ | left out at 0.01 |
|---|---|---|
| `observed` (trio) | 1 | no |
| `snipar_rel`, `snipar` (sibships, one-parent families) | 0.2 and above | no |
| one genotyped full sib (BLUP) | 1/3 | no |
| one half sib, grandparent, aunt or uncle (BLUP) | 1/15 | no |
| one first cousin (BLUP) | 1/63 | no |
| relatives of degree 4 only (`lin_eq4`) | about 0.005 | yes |
| only genotyped children of the proband (glaive) | 0 | yes |
| `uaf_pop`, `uaf_pc` (no genotyped relative) | 0 | yes |
| `af_pop`, `af_pc` (not even the proband) | $-1$ | yes |

For one relative whose covariance with the mean parent is $c$ (in $\sigma^2$ units: 1/2 for a full
sib, 1/4 for a half sib, grandparent, aunt or uncle, 1/8 for a first cousin, 1/16 at degree 4),
$\theta^\perp=c^2/(1-c^2)$, for an outbred couple; several relatives add up. A proband's own
children say nothing about its parents that its genotype does not.
The `lin_*` rungs are strict (D-0154, [linear.md](linear.md)): `lin_eq3` and `lin_eq4` hold only
their own degree, so their $\theta^\perp$ are the small values above. A `lin_eq4` proband needs
about three unrelated degree-4 relatives to reach 0.01, and `min_theta_perp` leaves most out.

## Why $\theta^\perp$

Write the imputed mean parent as the part the proband's own genotype already predicts plus the
rest:
$$\hat T_i=\underbrace{\mathbb E[T_i\mid g_i]}_{\mu_T+\frac12(g_i-\mu)}+D_i,\qquad
  \mathrm{Var}(D_i)=\tau^2_{\rm self}-\tau^2=\theta^\perp\,\tau^2_{\rm self}.$$
The first part is collinear with the proband: on its own it makes $R_{pp}$ a multiple of
$R_{oo}$ (pooled frequencies; the model is not identified), or a copy of it plus a term in the span
of the PCs (the PC mean; with PCs as covariates the equations become nearly singular). Only $D_i$
separates $v_p$ from $v_o$, and $\theta^\perp$ is the share of the parental variance beyond the
proband that $D_i$ recovers. A proband with $\theta^\perp\approx0$ adds nothing to that separation,
but it adds its full weight to the fit, and with it any error of the mean model in its
untransmitted alleles (under population structure, the ancestry the frequencies miss). So it
brings bias and instability and no information.

The share of alleles imputed from relatives or IBD rather than frequencies would be a coarser
version of the same thing: it counts an allele read from a degree-4 relative as fully informative.
$\theta^\perp$ weighs each source by what it actually knows, is on one scale for every method
(closed form for the linear methods, the SNP average of the posterior variance for snipar and
snipar_rel; [best.md](best.md), "Accuracies on one scale"), and is already in every result and
fileset.

Every covered proband has a $\theta^\perp$: a block method run with `pcov=false` reports its
expected value ([profile.md](profile.md)). A proband with none (a fileset written before that)
is kept and counted: those methods cover only sibships and one-parent families, which are
informative. The rule reads $\theta^\perp$ alone. At a fixed $\theta^\perp$, the bias depends on how
much of the imputation rests on the mean model (the mean weight), but only when that mean is
pooled frequencies under population structure. There the fix is the PC mean (`best_pc`), not a
second threshold ([profile.md](profile.md), Results).

## Calibration of the default

The default, 0.01, is the user's choice (decision D-0137, 2026-12-11), lowered from BEN-2's 0.02
(D-0065) so that probands whose only relative is a first cousin ($\theta^\perp=1/63$) are kept. The
evidence is BEN-2's structured biobank-like samples (`pc_downstream.py --thresholds`), whose table
below has the 0.01 column. Two demes ($F_{ST}=0.05$), discrete (`bn05_sparse`, 2 seeds) or with
continuous admixture (`mig05_sparse`, 1 seed); 3%, 6% and 12% of the last three generations
genotyped; 4,000 probands; the RDR model's phenotypes ($v_o=0.4$, $v_p=0.1$, $2\,\mathrm{cov}=0$),
fitted with 10 PCs as covariates and the $R_{pp}+2P$ correction. The oracle (true parents) is
unbiased by construction.

**Expected Haseman-Elston bias in $v_p$** (exact given the genotypes), `bn05_sparse`:

| method | none | 0.01 | 0.02 | 0.05 |
|---|---|---|---|---|
| `best_pc` (every member on the PC mean) | $-0.079$ | $-0.018$ | $-0.008$ | $-0.007$ |
| `best` (allele level, pooled) | $-0.060$ | $-0.047$ | $-0.035$ | $-0.027$ |
| `best` with PCs given (lone probands on `uaf_pc`) | $-0.075$ | $-0.047$ | $-0.035$ | $-0.027$ |
| `best_proband` with PCs given | $-0.072$ | $-0.037$ | $-0.028$ | $-0.024$ |
| `glaive:mean=pc` | $-0.013$ | $-0.014$ | $-0.014$ | $-0.015$ |
| probands used (cascades) | 4,000 | 3,177 | 2,440 | 1,940 |

- The rule removes the bias the low-information probands bring: `best_pc` is within 0.01 of the
  oracle from 0.02 on. Without PCs it goes from $-0.27$ to $-0.04$ (0.02) and $-0.005$ (0.05).
- What is left in the pooled cascades ($-0.03$) is their members' pooled-frequency deflation, not
  an information effect (glaive on its own is unchanged by the rule).
- Above 0.01, `best` with and without PCs are the same fit: the `uaf_pc` probands are exactly the
  ones left out.
- In `mig05_sparse` every method is within 0.01 of the truth with PCs at every threshold, without
  stratification. With ancestry stratification the 10 PCs do not capture continuous admixture and
  the oracle itself is off by $+0.93$; that is not an imputation question.

**REML** (`falconer.greml.fit`, 2,000 probands, 10 phenotype draws per seed, no stratification):

- Fits that did not converge or did not finish in 60 s, out of 20 (`bn05_sparse`, without / with
  PCs): `best` 8 / 3 with no rule and 3 / 2 at 0.02; `best` with PCs given 7 / 6 and 3 / 2;
  `best_pc` 10 / 7 and 0 / 0; `best_proband` with PCs 9 / 5 and 3 / 3; the oracle 0 / 0. In
  `mig05_sparse` the failures go from up to 2 of 10 to at most 1 (the oracle's: 3 and 2).
- The spread of REML's $v_p$ stays wide at this size: SD 0.37 to 0.45 for the cascades at 0.02
  against 0.18 for the oracle in `bn05_sparse` (0.24 to 0.35 against 0.14 in `mig05_sparse`), and
  about half the `bn05_sparse` draws are negative (the oracle's 20%). Imputed parents carry less
  information about $v_p$ than true ones, so a larger spread is expected; 2,000 probands is too
  few to tell a residual instability from that. At 0.05 the SD drops to 0.27 to 0.33 and the means
  drift slightly lower.

**Why BEN-2 chose 0.02 and not more (now 0.01, D-0137).** At 0.02 the rule removes the groups with essentially no information
(no genotyped relative, degree-4 relatives only, only the proband's own children, a single
first cousin), brings the expected bias of the PC-aware cascade to the oracle's, and removes most
failed REML fits. Going to 0.05 also removes probands whose only relative is one aunt, uncle,
half sib or grandparent ($\theta^\perp=1/15$); it gains under 0.01 in bias and loses about a
fifth more of a sparse sample.

**How many are left out** (all probands with a known parent, medium size; from the plans, before genotypes):

| design | 0.01 | 0.02 | 0.05 |
|---|---|---|---|
| random mating, two demes, admixed (about 18,500 probands, 20-60% sampled) | 1% | 2.5-2.8% | 6% |
| dense cohort (10%, 50%, 100% sampled) | 0.2% | 0.6% | 1.4% |
| sparse biobank-like (3%, 6%, 12% sampled; about 13,400 probands) | 21% | 38-40% | 51-52% |

In the sparse samples at 0.02 the probands left out are about half glaive's (a single cousin, or
only their own children), a third with degree-4 relatives only and a sixth with no genotyped
relative.

## Using it

- **Python, in memory.** `res.rdr_args()` gives `grm.rdr` the kept probands; the counts and
  reasons go to `log=` and `res.diagnostics['rdr_filter']`. `res.rdr_filter(t)` returns the mask
  and the summary without building anything; `rdr_information(theta_perp, source, t)` is the rule
  itself. `min_theta_perp=None` keeps every imputed proband. When nothing is left, `rdr_args`
  raises and says so.
- **A fileset.** `rdr_inputs(prefix, fam, bim, min_theta_perp=...)` returns the kept `rows` and an
  `excluded` summary (with the rows left out).
- **Command line.** `falconer grm --rdr --parental-sum PREFIX` applies the default and logs the
  count by method; the probands left out are listed in `<out>.rdr_excluded.tsv` (FID, IID, source,
  theta_perp). `--min-theta-perp T` changes the threshold, `--all-probands` keeps everyone.
  `falconer fam-impute` logs, after imputing, how many probands RDR will leave out.
- `falconer.grm.rdr` itself takes whatever parental sums and rows it is given; the rule lives in
  the fam_impute hand-offs above.

## SNP set, and negative $\theta^\perp$

A block method's $\tau^2$ (snipar, `snipar_rel`) is the realized posterior variance of the mean
parent averaged over the SNPs in $\sigma^2=2p(1-p)$ units: the same standardized ($\alpha=-1$)
weighting as $R_{pp}$'s diagonal, which is what RDR sees, so $\theta^\perp$ keeps that definition.
Two things follow.

- **Rounding.** A proband whose family adds nothing (an MZ-twin sibship: snipar reads the twins
  as an IBD2 pair and imputes from one child) has $\tau^2=\tau^2_{\rm self}=1/4$ exactly. The
  scale is taken at the frequency the posterior used (the core's float32 for snipar, the double
  for `snipar_rel`); before that fix, float32 rounding of $1-p$ at near-monomorphic SNPs put such
  snipar probands at $\theta^\perp\approx-10^{-6}$. Values in $[-10^{-6},0)$
  (`neff.THETA_PERP_TOL`) are rounding and are set to 0 where they are produced.
- **Ultra-rare SNPs.** Under a relatives' prior (`snipar_rel`) a latent parent's genotype can be
  *more* uncertain than Hardy-Weinberg at a rare allele a relative carries (about a 1/3 carrier
  where HWE says about $p$). Bayes allows a realized posterior variance above the prior's, and in
  $\sigma^2$ units one such cell at minor allele frequency $2.5\times10^{-5}$ weighs about 1100:
  in the imputation-ladder pilot (20,036 people, 10,000 simulated sites, no MAF floor) it moved
  one duo from $\theta^\perp\approx0.53$ to $-0.012$. Over the pilot's 1,847 `snipar_rel`
  probands, dropping the cells below MAF $10^{-3}$ changes $\theta^\perp$ with SD 0.015 per
  proband (about 0.019 per family), mean +0.0025; 1% of probands drop by more than 0.039, the
  largest by 0.55. With a floor of $10^{-2}$: SD 0.016, mean +0.005, 0.9% drop by more than 0.039.
  Plain snipar (HWE prior) has no such tail (SD 0.0014 and 0.0022). The same cell inflates that
  family's $R_{pp}$ diagonal: the tail belongs to the SNP set, not to $\theta^\perp$.

**Use the GRM's SNP set.** $\theta^\perp$ and $\tau^2$ are computed over the imputation's `sites`,
the SNPs `rdr_args` hands to `grm.rdr`. Impute with the MAF floor the GRM would use,
`fi.impute(..., min_maf=0.01)` (or pass `sites=`), and give `grm.rdr` the genotypes of
`res.sites`. With a floor of $10^{-3}$ or $10^{-2}$ the pilot has no negative $\theta^\perp$; the
mean is 0.0025 or 0.005 lower (common SNPs carry slightly less information each).

**What happens to a negative value.** Nothing raises. The engine logs and warns with the count
(`diagnostics['theta_perp']`: `n_rounding_clipped`, `n_negative`, `min_negative`);
`rdr_information` counts them (`n_negative`), leaves them out with any threshold above 0, and
warns when it keeps them (`min_theta_perp=None`); `neff.neff_rdr` counts them as 0, with a
warning and `n_negative` in its result. The direct-effect N_eff formulas still refuse
$\theta^\perp<0$ (condition C2: `af_*` gives $-1$); fgwas leaves those rows out of its a-priori
prediction.

## Fitting with PCs: the non-direct total

In RDR, $v_p$ and the cross-term coefficient $c_{op}=2\,\mathrm{cov}$ are a catch-all for
everything that is not a direct effect, population stratification included. Stratification that
lands there is by design; stratification that leaks into $v_o$ is the problem. `falconer.rdr.fit`
fits the three matrices (REML or HE) with PCs as fixed effects and returns their variance to the
non-direct side:
$$v_{\rm nondirect}=v_p+c_{op}+\texttt{pc\_var},\qquad v_{\rm direct}=v_o,$$
where `pc_var` $=\hat\beta'S\hat\beta-\mathrm{tr}(S\,\widehat{\mathrm{Cov}}(\hat\beta))$ is the
variance along the PCs beyond what the fitted genetic components already predict there (the raw
sample variance of the fitted PC values, `pc_var_raw`, counts the genetic part twice). `pcs` takes
any PC matrix, the probands' own or their parents'. See the module docstring for the estimator,
its standard error and the caveat (direct effects aligned with the PCs beyond what $R_{oo}$
predicts count as non-direct).

    from falconer import grm, rdr
    G = grm.rdr(geno, **res.rdr_args())        # the information rule applies as above
    fit = rdr.fit(G, y[rows], pcs[rows])       # rows = res.rdr_args()['rows']
    fit.v_direct, fit.v_nondirect, fit.pc_var

Without PCs, an environment that follows ancestry does go into $v_p$ under HE, but scaled up
many times: $v_p$ is a coefficient on $R_{pp}$, whose between-ancestry signal is small. On BEN-2's
two-deme population an environmental variance of 0.05 raised HE's $v_p$ by 0.59. With PCs as
fixed effects and `pc_var` added back, the expected HE non-direct total of the true parents is
0.150 against a truth of 0.15. Fitting the PCs as an extra random component instead
(`pc_effect='random'`) does not do the same thing (see the docstring). Results:
`notes/fam_impute/RDR_nondirect_results.md` in thesisMgr.

### Parental PCs, and both PC sets

The environment and the population structure a proband inherits follow the parents' ancestry,
which the proband's own PCs measure with Mendelian segregation noise added. Following Sotoudeh
et al. (2026, PNAS), `rdr.parental_pcs` projects the mid-parent genotype (the parental sum / 2,
true or imputed) onto the probands' PC axes. These parental PCs can be passed as `pcs`. Passing
the probands' own PCs as well, as `direct_pcs`, fits both sets. Given the parental PCs, the
probands' PCs vary only by segregation, so their effects are direct:

    pres = pca.pca(geno, k, individuals=fit_rows)
    P = rdr.parental_pcs(pres, par_sum[rows])  # par_sum: res.par_sum, the parental sum per proband
    C = pres.project(dosages[rows])
    fit = rdr.fit(G, y[rows], P, direct_pcs=C)
    fit.v_direct      # v_o + pc_direct
    fit.v_nondirect   # v_p + c_op + pc_var, with pc_var = pc_parental + pc_cross

How the variance along the PCs is split (decisions D-0071 and D-0077, the user, 2026-12-08):

- `pc_direct` $= b^2\mathrm{Var}(C)$, with $b$ the effects of $C$ given $P$, goes to the direct
  total. It scales the within-family effect by the whole variance of $C$, as $v_o$ scales the
  direct effects by $R_{oo}$. It is noise-corrected and not clipped, so it can be negative.
- `pc_parental` (the parental PCs alone) and `pc_cross` (the cross term) go to the non-direct
  total.
- The deviation parts `pc_seg_*` (with $D = C - P$: $b^2\mathrm{Var}(D)$, $(a+b)^2\mathrm{Var}(P)$
  and the rest) are reported alongside as a secondary quantity.
- Every part, and their sum `pc_total`, has a standard error; `pc_split_corr` is the correlation
  of the `pc_direct` and `pc_var` estimates.
- `min_segregation` is off by default. It is a diagnostic that leaves out the probands' PCs with
  less than that share of their variance left given the parental PCs.

Where a PC hardly varies within families (the PC separating two discrete demes: 0.05% of its
variance is segregation), `pc_direct` has a sampling SD of about 0.35 (HE) to 0.6 (REML, 4000
probands) against a total of 0.5, and is almost perfectly negatively correlated with `pc_var`
($-0.997$). This is the expected consequence of the data structure, not a failure, and
`pc_total` stays precise (SD under 0.05). The estimate is unbiased but skewed (a scaled
$\chi^2_1$ less its mean), so most draws fall below the truth and a few far above.

On BEN-2's populations (expected HE; environment of variance 0.05 along ancestry in P1, a direct
effect of variance 0.05 along ancestry in P2):

- **Continuous admixture (mig05), P1.** Proband PCs leak +0.52 of the environment into direct
  with a single 1-Morgan chromosome, and +0.11 with 10 chromosomes. Parental PCs and both sets
  are within 0.01, for true and every imputed parent.
- **mig05, P2.** Proband PCs move all of the direct signal along ancestry to non-direct
  (-0.05 / +0.05). Parental PCs alone break down under HE (+1.51 / -0.75 with true parents, one
  chromosome; +0.07 / -0.02 with ten). Both sets recover it (within 0.012 for every method).
- **Discrete demes (bn05).** Any PC set removes the environment with true parents, and both sets
  also keep the direct signal along ancestry. With imputed parents from a pooled mean (`best`),
  the imputed parental PCs are shrunk ancestry, the gap $C - \hat P$ follows ancestry, and both
  sets put the whole environment into direct (+0.055). Proband PCs alone leak nothing there.
  PC-aware imputation (`best_pc`, `glaive[pc]`) cuts the leak to +0.00 to +0.03 (before a
  projection fix; current numbers in the next section).

Recommendation: fit both sets, with PC-aware imputed parents. Under discrete demes with imputed
parents, also report the proband-PC fit, which cannot leak but moves direct signal along ancestry
to non-direct. Results: `notes/fam_impute/RDR_parental_pc_results.md` in thesisMgr.

### Imputed parental PCs: the remaining leak, and the within-family option

With imputed parents the gap $C-\hat P=(C-P)+e$ also holds the imputation error $e=P-\hat P$.
Where the imputation's mean model misses part of the parents' ancestry, $e$ follows ancestry, the
effects of $C$ given $\hat P$ pick up part of an environment that follows ancestry, and
`pc_direct` counts it as direct (the "leak"). Benchmark (task-20261208-034651, BEN-2, 8,000
probands, 50 draws per cell; `notes/fam_impute/RDR_pc_error_correction.md` in thesisMgr), leak in
`pc_direct` from an environment along ancestry (P1) and from the same with a direct effect along
ancestry (P3), plain fit:

| imputation | two demes (`bn05`) | sparse two demes (`bn05_sparse`) | continuous admixture (`mig05`, 1 and 10 chromosomes) |
|---|---|---|---|
| true parents | 0.000 / 0.000 | 0.000 / $-0.002$ | 0.000 / within 0.003 |
| `glaive[pc]` | 0.000 / +0.008 | 0.000 / $-0.002$ | 0.000 / within 0.004 |
| `best_pc` | +0.002 / +0.023 | **+0.030 / +0.108** | 0.000 / within 0.003 |
| `best` (pooled frequencies) | +0.048 / +0.144 | +0.049 / +0.147 | 0.000 / $-0.002$ (1 chromosome); +0.007 / +0.043 (10) |

So **with PC-aware imputation nothing is corrected by default** (decision D-0111): `glaive[pc]` is
unbiased in every cell. The one known residual is **`best_pc` in sparse pedigrees** (+0.030 in P1,
+0.108 in P3, and +0.023 in P3 in the dense two-deme population): there many members fall back on
the PC mean with few relatives, and the PC mean does not carry all of a parent's position along a
discrete-deme axis. Pooled-frequency imputation (`best`) leaks wherever the population is
structured and should not be used with PCs. Corrections built from the imputation's reported
error (D-0083) or from Mendel's moments (D-0085), and a calibration of $e$ on masked trios, were
benchmarked and dropped: the reported per-SNP error is calibrated but along the ancestry PC it
is 0.002 to 0.47 of the actual error variance, and both corrections added leaks where the plain fit had none.

**The within-family option (`pc_within_family`, the within_n estimator; opt-in).** For imputation
that may miss ancestry (pooled frequencies, sparse pedigrees), `rdr.fit(..., pc_within_family=wf)`
takes the direct PC effects from exact within-family variation only:

    pp = rdr.proband_pcs(geno, fam, rows, k)                   # PCA without probands (D-0105)
    P = rdr.parental_pcs(pp.pca, par_sum)                      # parental PCs on the same axes
    wf = rdr.pc_within_family_units(fam, rows, exact=(tau2 == 0), fit_rows=pp)
    fit = rdr.fit(G, y, P, direct_pcs=pp.scores, pc_within_family=wf)

Per proband, $D_w=C-\hat P$ if both its parents are genotyped (exact parental PCs), $D_w=C-\bar
C_s$ (the deviation from its sibship's mean) if it is in a sibship of at least two such probands
without exact parents, and $D_w=0$ otherwise. The fit is on $[\hat P, D_w, N]$ with the nuisance
column $N=C-\hat P-D_w$, which keeps the span of $[\hat P, C]$ so the probands' own ancestry is
still absorbed; $N$'s coefficients are discarded. The direct effect $b$ is $D_w$'s coefficient
and the parental one $a$ is $\hat P$'s less $b$; the parts of the PC variance (`pc_direct`,
`pc_var`, `pc_seg_*`) then use Mendel's moments, $\mathrm{Var}(P)=\mathrm{Cov}(P,C)=
\mathrm{Var}(C)-V_D$, with the segregation variance $V_D$ pooled from the sibship deviations and
the exact probands' $DD'$. Following D-0105, only rows neither in the PC fit set nor with a
descendant in it count as units (`pc_within_family_units(..., fit_rows=)`; with `proband_pcs` every
proband qualifies). The standard errors are those of the mapped coefficients plus the sampling
variance of $V_D$. With fewer than `min_units` (default 20) degrees of freedom behind $V_D$
(exact probands plus sibship members less one per sibship), `fit` raises an error instead of
falling back; when every proband has exact parents it is exactly the plain fit.

In the benchmark it removed every leak (within 0.003 of zero, every cell and imputation) with no
direct bias beyond the imputation's own, at a cost in precision: the SD of `pc_direct` was 1.1-1.2
times the plain fit's under continuous admixture and 1 to 5 (absolute) under discrete demes, where
`pc_direct` is weakly identified anyway (true parents 0.26-0.42). Its standard errors were
conservative (1.2-1.4 times the SD). Units behind it there: 580-840 exact trios and 1,300-1,500
sib pairs in the dense populations, 15-34 trios and about 430 pairs in the sparse one.

### When `pc_direct` is poorly identified: the flag

With PC-aware imputation (the default `best` when PCs are given, D-0115) the sparse two-deme
pedigree has no leak, but `pc_direct` is nearly unidentified there: most probands are lone children
imputed by `glaive[pc]`, whose imputed parental PCs are a function of their own PCs, so given the
parental PCs almost nothing within families varies in the probands' PCs (the `snipar_rel` rows and
the few trios and sibships are all that is left; the `glaive[pc]` rows alone give an SD of 293).
In `bn05_sparse` the SD of `pc_direct` over 50 phenotype draws is 1.83 (0.09 with pooled
frequencies, which leak instead) and its expected value sits at about $-0.05$ direct / $+0.05$
non-direct in every phenotype (task-20261209-024940). `rdr.fit` therefore checks, whenever it is
given `direct_pcs`, how well `pc_direct` is identified, and says so.

**The rule.** The noise floor of the standard error of `pc_direct` is the SE it would have if the
probands' own PCs had no direct effect, $\sqrt{2\,\mathrm{tr}(M\Sigma M\Sigma)}$ (the null term of
the variance of a quadratic form; $M$ the probands' PC covariance in the direct columns, $\Sigma$
the covariance of the fitted PC effects). It depends on the design and the fitted variance
components but not on the estimated effect, so it hardly moves between phenotype draws (within
15% in the cells below; the reported SE of single draws ranges over a factor of 4). `pc_direct`
is **poorly identified when the floor exceeds the total variance** of the fit (the variance
components plus the PC variance: about 1 for a standardized phenotype), that is, when a direct PC
effect as large as the whole phenotypic variance would lie within one standard error of zero
(`rdr.PC_DIRECT_MAX_SE_RATIO = 1`; `rdr.pc_direct_identification(..., max_ratio=)`). It is a
standard-error rule and not the within-family share: the share (`within_family_share`, variance of
the probands' PCs left after regressing on the parental PCs) is 1e-4 to 5e-4 for the deme PC in
every discrete-deme cell, true parents included, and is raised by imputation error where the
imputation leaks (0.024 for pooled `best` in `bn05_sparse`), so it does not separate the cases;
it is reported in the diagnostic for reference.

**What it flags** (BEN-2, 8,000 probands, 50 draws, expected HE, P1; floor in variance units, total
about 1; the draw range of the floor in brackets; task-20261209-044440):

| cell | parents | floor of the SE of `pc_direct` | flag |
|---|---|---|---|
| `bn05` | true | 0.40 [0.38, 0.42] | no |
| `bn05` | `best[pc]` | 0.62 [0.58, 0.65] | no |
| `bn05_sparse` | true | 0.39 [0.37, 0.40] | no |
| `bn05_sparse` | `best[pc]` | **2.34 [2.07, 2.65]** | **yes** (every draw) |
| `bn05_sparse` | pooled `best` | 0.037 | no (it leaks instead: use PC-aware imputation) |
| `mig05` | true, `best[pc]` | 0.009, 0.010 | no |
| `mig05`, 10 chromosomes | true, `best[pc]` | 0.006, 0.008 | no |

The discrete-deme PC is weakly identified even with true parents (floor about 0.4), which is the
expected consequence of the data structure described above and is not flagged; the flag marks the
case beyond that, where the design has lost most of what the true parents had (about 6 times the
true-parent floor).

**What it does.** Nothing changes in the estimates, defaults or the fit. When flagged, `fit` records
`res.diagnostics['pc_direct_identification']` (`poorly_identified`, `se_floor`, `se`, `total`,
`ratio`, `max_ratio`, `pc_direct`, `within_family_share`, `message`; it is also stored, with
`poorly_identified` false, when not flagged), appends the message to `res.messages`, writes it to
the `log=` callable, and, without a `log`, issues a `RuntimeWarning`. The message says what is
poorly identified (the split of the PC variance into direct and non-direct), why (given the
parental PCs almost nothing within families varies in the probands' PCs), and what to do:

> pc_direct is poorly identified: its standard error cannot be below X (R x the total variance T;
> reported se S) even if the direct PC effect were zero. Given the parental PCs, almost nothing
> within the families varies in the probands' PCs (typical of sparse pedigrees, where most
> probands are lone children whose imputed parents follow their own PCs, and of discrete-deme PCs
> in small samples), so the split of the PC variance into direct and non-direct is not informative,
> although pc_total and the genetic components are. Treat pc_direct as uninformative and report the
> PC part unsplit (pc_total), or use pc_within_family where there are enough exact trios or
> sibships.

In practice: report the PC part unsplit (`pc_total`; `v_direct - pc_direct` and
`v_nondirect - pc_var` are the fit's genetic parts), use `pc_within_family` where exact trios or
sibships exist (in `bn05_sparse` it does not help: 15 to 34 trios, SD 5), or treat `pc_direct` as
uninformative. Tests: `tests/api/test_rdr_api.py` (`test_pc_direct_identification_flag`,
`test_pc_direct_flag_discrete_demes`). Bench: `fam_impute/bench/pc_error_check.py --dump-draws`.

## Code

`falconer/fam_impute/_result.py` (`RDR_MIN_THETA_PERP`, `rdr_information`,
`FamImputeResult.rdr_filter`, `rdr_args`), `_sink.py` (`rdr_inputs`), `greml/makegrm.py` (the
CLI); negative $\theta^\perp$: `_engine.py` (`_block_accuracy`, `min_maf`), `neff.py`
(`clip_theta_perp`). Tests: `tests/api/test_fam_impute_rdr.py` (`test_information_rule`),
`test_fam_impute_theta_perp_sign.py` (MZ-only sibship, the ultra-rare duo, `min_maf`); the PC fit in `falconer/rdr.py`,
tested in `tests/api/test_rdr_api.py` (also the identification flag), `test_rdr_pcfit.py` and `test_rdr_within.py` (`pc_within_family`). The calibration:
`fam_impute/bench/pc_downstream.py --thresholds`.
