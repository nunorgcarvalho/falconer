# Imputed genetic values

Notation as in [overview.md](overview.md).

For effects $\beta\in\mathbb R^{m\times k}$ ($k$ traits or scores), the imputed parental genetic value
of a target is
$$\widehat{\mathrm{GV}}=\sum_j\beta_j\,\hat S_j ,$$
with $\hat S$ the stored parental sum on 0..4. So $\widehat{\mathrm{GV}}$ estimates
$\mathrm{GV}_m+\mathrm{GV}_f$; halve it for the mean parent.

## Streaming, for any method

`impute(..., betas=B, store=False)` adds $\hat S_{\rm block}^\top B_{\rm block}$ to a (targets, $k$)
accumulator after every SNP block and never forms the $(n,m)$ matrix. It works for every method,
snipar included. With `store=True` the parental sums are kept as well.

## The PGS shortcut, for linear methods

A linear method has $\hat T_j=\mu_{Tj}+\sum_\ell W_{t\ell}(g_{\ell j}-\mu_{\ell j})$ with SNP-independent
$W$. Summing over SNPs with weights $\beta_j$,
$$\widehat{\mathrm{GV}}_t=s\Big[\mu^{\rm GV}_t+\sum_\ell W_{t\ell}\big(\mathrm{PGS}_\ell-\mu^{\rm GV}_\ell\big)\Big],
  \qquad \mathrm{PGS}_\ell=\sum_j\beta_j g_{\ell j},\quad \mu^{\rm GV}_\ell=\sum_j\beta_j\mu_{\ell j},$$
with $s=2$ the plan's scale. **The imputed parental genetic value is the same weighted combination
of the relatives' polygenic scores.** Cost: one PGS pass over the genotypes (missing calls filled
with $2p$), then $O(\mathrm{nnz}(W)\,k)$, with no per-SNP imputation. `genetic_values(plan, pgs=pgs(geno,
betas, freq=...))` does this; it equals streaming up to rounding (spot-checked on glaive).
Equal-weight `lin_*` renormalizes per SNP, so it is not linear in the scores; the shortcut
refuses it unless `approximate=True`, which is exact when no member's call is missing.

## Error variance

With the causal loci in linkage equilibrium and the kinship model,
$$\mathrm{Var}\big(\mathrm{GV}_t-\widehat{\mathrm{GV}}_t\big)=s^2\,\tau^2_t\,V_G,\qquad V_G=\sum_j\beta_j^2\,2p_j(1-p_j),$$
where $\tau^2_t$ is the plan's posterior variance of the mean parent in $\sigma^2$ units (it does not
depend on the SNP) and $s^2=4$ puts it on the parental-sum scale. It is reported as `gv_var`
(spot-checked: `gv_var` $=4\tau^2V_G$). With LD among causal loci, pass `vg=`$\beta^\top\Sigma\beta$.
snipar and snipar_rel have no closed form; with their posterior variance on (`pcov`, the
default) `gv_var` is the per-cell sum $\sum_j\beta_j^2V_{tj}$, $V_{tj}$ the posterior variance of
the parental sum at SNP $j$ (a NaN cell at a cascade fallback's $\tau^2$ or the prior), under the
same linkage-equilibrium assumption; with `pcov=false` it is NaN.

**What it assumes.** Linkage equilibrium among causal loci and the kinship model's covariances.

## The assortative-mating caveat

Under assortative mating, relatives' genetic values are no longer correlated as $2\phi V_G$, because
assortative mating induces LD among causal loci; both the weights and `gv_var` are then off.
Per-locus moments barely change, so per-SNP imputation is nearly unaffected, but aggregates are.
The planned assortative-mating-aware method is a BLUP at the genetic-value level,
$$\widehat{\mathrm{GV}}_t=\mu+C_{t,A}\,C_{AA}^{-1}(\mathrm{PGS}_A-\mu_A),$$
with covariances $C$ from popstatgensim's `theory.relatives.predicted_cov`. It is the code above
with a different covariance; it is not built yet.

## Code

`falconer/fam_impute/_gv.py` (`GVAccumulator`, `pgs`, `genetic_values`, `gv_moments`);
`_engine.py` (`impute(..., betas=, store=)`). Tests: `tests/api/test_fam_impute_gv.py`.
