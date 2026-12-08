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
$$\theta^\perp=1-\frac{\tau^2}{\tau^2_{\rm self}}\ \ge\ \texttt{min\_theta\_perp}\quad(\text{default } 0.02),$$
the identifying accuracy every method reports (`theta_perp` in the result and in
`probands.tsv`). $\theta^\perp$ is 0 for a lone proband imputed from allele frequencies (`uaf_*`), 1
for a trio, and in between for everything relatives-based.

| what imputed the proband | $\theta^\perp$ | left out at 0.02 |
|---|---|---|
| `observed` (trio) | 1 | no |
| `snipar_lin`, `snipar` (sibships, one-parent families) | 0.2 and above | no |
| one genotyped full sib (BLUP) | 1/3 | no |
| one half sib, grandparent, aunt or uncle (BLUP) | 1/15 | no |
| one first cousin (BLUP) | 1/63 | yes |
| relatives of degree 4 only (`lin_eq4`) | about 0.005 | yes |
| only genotyped children of the proband (glaive) | 0 | yes |
| `uaf_pop`, `uaf_pc` (no genotyped relative) | 0 | yes |
| `af_pop`, `af_pc` (not even the proband) | $-1$ | yes |

For one relative whose covariance with the mean parent is $c$ (in $\sigma^2$ units: 1/2 for a full
sib, 1/4 for a half sib, grandparent, aunt or uncle, 1/8 for a first cousin, 1/16 at degree 4),
$\theta^\perp=c^2/(1-c^2)$, for an outbred couple; several relatives add up. A proband's own
children say nothing about its parents that its genotype does not.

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
snipar_lin; [best.md](best.md), "Accuracies on one scale"), and is already in every result and
fileset.

Every covered proband has a $\theta^\perp$: a block method run with `pcov=false` reports its
expected value ([profile.md](profile.md)). A proband with none (a fileset written before that)
is kept and counted: those methods cover only sibships and one-parent families, which are
informative. The rule reads $\theta^\perp$ alone. At a fixed $\theta^\perp$, the bias depends on how
much of the imputation rests on the mean model (the mean weight), but only when that mean is
pooled frequencies under population structure. There the fix is the PC mean (`best_pc`), not a
second threshold ([profile.md](profile.md), Results).

## Calibration of the default

The default, 0.02, comes from BEN-2's structured biobank-like samples (`pc_downstream.py
--thresholds`; decision D-0065). Two demes ($F_{ST}=0.05$), discrete (`bn05_sparse`, 2 seeds) or with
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

**Why 0.02 and not more.** At 0.02 the rule removes the groups with essentially no information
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
  PC-aware imputation (`best_pc`, `glaive[pc]`) cuts the leak to +0.00 to +0.03.

Recommendation: fit both sets, with PC-aware imputed parents. Under discrete demes with imputed
parents, also report the proband-PC fit, which cannot leak but moves direct signal along ancestry
to non-direct. Results: `notes/fam_impute/RDR_parental_pc_results.md` in thesisMgr.

## Code

`falconer/fam_impute/_result.py` (`RDR_MIN_THETA_PERP`, `rdr_information`,
`FamImputeResult.rdr_filter`, `rdr_args`), `_sink.py` (`rdr_inputs`), `greml/makegrm.py` (the
CLI). Tests: `tests/api/test_fam_impute_rdr.py` (`test_information_rule`). The calibration:
`fam_impute/bench/pc_downstream.py --thresholds`.
