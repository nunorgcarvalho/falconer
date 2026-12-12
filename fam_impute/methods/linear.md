# The `lin` family: `lin_FS`, `lin_eqK`, `lin_leqK`

Notation as in [overview.md](overview.md); everything in $\sigma^2$ units, outbred unless said
otherwise.

`lin_*` imputes the mean parent from relatives of one class: full sibs (`lin_FS`), relatives of
degree exactly $K$ (`lin_eqK`, $K=2,3,4$), or full sibs and relatives of degree $2..K$
(`lin_leqK`, $K=1,\dots,4$). Each key takes
`weights=blup` (the default) or `weights=equal` (h2est's `lin`). The weights mode is part of the
label (`lin_eq2[blup]`, `lin_eq2[equal]`), so a number labeled `lin_FS` is never mistaken for
h2est's. BLUP keys also take `mean=pc` (label `lin_eq2[blup,pc]`): the same weights applied to
genotypes centered at the PC mean ([frequency.md](frequency.md)), as `glaive:mean=pc`; the run must
have the PC mean. `best`'s PC form uses it (D-0115, [best.md](best.md)).

**What it assumes.** The kinship model of the pedigree (or of pedImpute's moment tables), and
for BLUP weights the best linear predictor; equal weights assume nothing about covariances,
which is their weakness.

## Selection and conditioning sets

Degrees come from kinship, $d=\mathrm{round}(-\log_2\phi-1)$, or from a pair table. **The rungs
are strict** (D-0154, amending D-0048 M1/M3): each key conditions on the proband and one relative
class, nothing else, and both weights modes use the same set, one target per proband.

| key | set (the proband plus its genotyped ...) |
|---|---|
| `lin_FS` | full sibs |
| `lin_eqK`, $K=2,3,4$ | relatives of degree exactly $K$ (no sib and no parent, which are degree 1) |
| `lin_leqK` | full sibs, and relatives of degree $2..K$ (`lin_leq1` is `lin_FS`) |

- **A genotyped parent is never a member**, in either mode: it is observed data, a different rung
  (`observed`, and in a one-parent family `snipar`/`snipar_rel` or glaive). The plan's parent
  `status` is 1 (imputed) for lin.
- **Nor is the proband's offspring, and there is no `lin_eq1`.** The degree-1 relatives are the
  parents, the full sibs and the offspring. Without inbreeding a child of the proband is
  $g_c=\tfrac12g_i+\tfrac12g_{\rm mate}+$ Mendelian sampling, and neither the mate nor the
  sampling is correlated with the proband's parents, so given $g_i$ the child carries nothing more
  about $T$ (its BLUP weight is exactly 0: $s_c=\tfrac12s_i$ and $K_{ci}=\tfrac12$). Parents
  being another rung, the full sibs are the only informative degree-1 relatives, so `lin_FS` is
  what `lin_eq1` would have been, and `lin_leqK` takes the full sibs as its degree-1 part. (h2est's
  `lin_eq1` and `lin_leqK` also average the offspring; equal-weight `lin_leqK` no longer
  reproduces them where a proband has a genotyped child.)
- **Siblings can carry different imputed parents**, because their sets differ (for $K\ge2$ each
  sib's set holds itself but not its sibs). The result's `target` column has one target per
  proband in both modes.
- Why strict: the imputation ladder attributes information to one relative class per rung. The
  per-couple BLUP lin it replaces conditioned on the whole sibship and any genotyped parents in
  every rung, so `lin_eq3` was in effect glaive restricted to sibs plus cousins. glaive keeps the
  BLUP over all classes.
- An MZ twin group is one node, one column of $K_{AA}$; its genotype is the mean of its called
  members' ([gaussian.md](gaussian.md#mz-twins)).

**Coverage** is read from the strict set: at least one genotyped member besides the proband, and
for BLUP weights both parents defined in the graph (a latent parent counts). So `lin_FS` needs a
genotyped sib, and **a child whose only genotyped relative is a parent is not covered** by
`lin_leq1` (it was, with BLUP weights, before D-0154; `lin_eq1`, which also covered it, is gone);
glaive and snipar cover those families. A proband whose only genotyped relatives are its own
children is not covered by any `lin_*` key either. The h2est tokens (`FS`, `deg_eqK`, `deg_leqK`) remain the methods' `requires`, but a
token can hold through a parent alone, so `covers` is the stricter test.

## Equal weights (h2est's `lin`)

For a proband with set $A$ (itself included) and $o_{\ell j}=1$ when $\ell$ is called at SNP $j$,
$$\hat T_j=\frac{\sum_{\ell\in A}g_{\ell j}\,o_{\ell j}}{\sum_{\ell\in A}o_{\ell j}},\qquad
  \hat T_j=2p_j\ \text{ when no member is called.}$$
This is the only method that renormalizes per SNP (plan mode `'renormalized'`). It averages
genotypes, which estimate $T$ only in expectation: each relative's genotype is treated as an
unbiased measurement of the mean parent.

The reported accuracies are those of the complete-data estimator $\hat T=w^\top g_A$ with
$w_\ell=1/|A|$:
$$\tau^2=\mathrm{Var}(T)-2w^\top s+w^\top K_{AA}w,$$
its **mean squared error**. So $\theta=1-\tau^2/\mathrm{Var}(T)$ is not a squared correlation and can
be near zero. For $N$ full sibs in total:

- $\mathrm{Cov}(T,\hat T)=\tfrac12$ and $\mathrm{Var}(\hat T)=\frac{N+1}{2N}$, so the slope of $T$ on $\hat T$ is
  $\frac N{N+1}$ (not 1: classical-type error);
- $r^2=\frac N{N+1}$, the same correlation as the BLUP's;
- the MSE is $\frac1{2N}$. For $N=1$ that is $\mathrm{Var}(T)$, twice the BLUP's $\tfrac14$.

For one relative of degree $d\ge2$, averaging it with the proband is **worse than the proband
alone**: with $c=2^{-d}$ and $n$ mutually unrelated non-descendant relatives,
$$r^2_{\rm equal}=\frac{2(\tfrac12+nc)^2}{n+1+2nc},$$
which is 0.45, 0.35 and 0.30 for $d=2,3,4$ with $n=1$, against 0.50 for `uaf_pop`. The relative is
over-weighted relative to its covariance with $T$. Equal-weight `lin_eqK` and `lin_leqK` for $K\ge2$
are kept only to reproduce h2est and as benchmark baselines.

## BLUP weights (default)

For a proband with strict set $A$, $T$ its parents' mean, $K_{AA}=2\Phi_{AA}$ from the
pedigree kinship and $s_\ell=\mathrm{Cov}(T,g_\ell)=\phi_{m\ell}+\phi_{f\ell}$ from the proband's
parents (a latent parent included):
$$w=K_{AA}^{-1}s,\qquad \hat T=\mu_T+w^\top(g_A-\mu_A),\qquad \tau^2=\mathrm{Var}(T)-s^\top w .$$
$\theta$ and $\theta^\perp$ follow from [overview.md](overview.md). The estimate is a BLUP, so its
error is Berkson (slope 1).

- **A descendant of a member** other than the proband (a cousin's child in `lin_eq4` next to
  the cousin) is weighted by the solve like anyone else; zero weights are pruned from $W$.
- $\theta^\perp$, $\tau^2$, `n_relatives` and `eff_n_relatives` are those of the strict set, and the
  information split (`info_split`, [profile.md](profile.md)) puts a single class in its own column
  (`lin_FS` nuclear, `lin_eq2` degree 2, ...); `lin_leqK` takes nested solves.
- **N_eff** ([neff.md](neff.md)): the $r=0$ headline (pooled Model 1) uses each proband's
  marginal $\theta^\perp$ and is exact for any targets. The rows with sibling residual correlation
  $r\ne0$ take families from the targets, so sibs with their own per-proband targets count as
  separate families; their imputations are correlated, not shared, and that correlation is not
  modeled (an approximation, as for equal weights).
- **RDR** ([rdr.md](rdr.md)): the strict sets of `lin_eq3` and `lin_eq4` carry little
  information (one first cousin $1/63$, one degree-4 relative $1/255$), so with the default
  `min_theta_perp` of 0.01 most `lin_eq4` probands, and any with weak `lin_eq3` sets, are left out.
- **The non-descendant shortcut.** For a relative $\ell$ that is neither a descendant of the
  proband $i$ nor its parent, $\phi_{i\ell}=\tfrac12(\phi_{m\ell}+\phi_{f\ell})$, so
  $s_\ell=2\phi_{i\ell}=K_{i\ell}$. The BLUP over such a set therefore needs only kinship among
  the set, never the relationship types to the latent parents. A child of the couple has
  $s=\tfrac12$. This is what makes pair-table input usable ([pedimpute_input.md](pedimpute_input.md)).

### Closed forms (the design's Table A1)

| relative set (plus the proband) | BLUP weights | $\theta$ | $\theta^\perp$ | equal-weight $r^2$ |
|---|---|---|---|---|
| none | $\tfrac12$ | $\tfrac12$ | 0 | 0.50 (uaf) |
| $N$ genotyped full sibs in total | $\frac1{N+1}$ each | $\frac N{N+1}$ | $\frac{N-1}{N+1}$ | $\frac N{N+1}$, slope $\frac N{N+1}$ |
| $n$ mutually unrelated non-descendants of degree $d$, $c=2^{-d}$ | $w_i=\frac{1/2-nc^2}{1-nc^2}$, $w_\ell=\frac{c}{2(1-nc^2)}$ | $\frac{1/2}{1-nc^2}$ | $\frac{nc^2}{1-nc^2}$ | $\frac{2(1/2+nc)^2}{n+1+2nc}$ |
| one relative, $d=2,3,4$ | $(\tfrac7{15},\tfrac2{15})$, $(\tfrac{31}{63},\tfrac4{63})$, $(\tfrac{127}{255},\tfrac8{255})$ | 0.533, 0.508, 0.502 | $\tfrac1{15},\tfrac1{63},\tfrac1{255}$ | 0.45, 0.35, 0.30 |

So each non-descendant relative of degree $d$ adds $\theta^\perp=1/(4^d-1)$ on its own: a
4th-degree relative adds about 1/255, and `lin_eq4` matters only with many such relatives.
With related relatives (two aunts who are sisters) BLUP down-weights the redundancy through
$K_{AA}$; equal weights cannot.

### The odds identity

For one proband $i$ whose relatives are neither its descendants nor its parents, $K_{ii}=1$ and
the shortcut gives $s=Ke_i-\tfrac12e_i$. Then
$$w=K^{-1}s=e_i-\tfrac12K^{-1}e_i,\qquad
  \tau^2=\tfrac12-s^\top w=\tfrac12-\tfrac14(K^{-1})_{ii},$$
$$\theta^\perp=1-\frac{\tau^2}{1/4}=(K^{-1})_{ii}-1=\frac{R_i^2}{1-R_i^2},$$
using $(K^{-1})_{ii}=1/(1-R_i^2)$, with $R_i^2$ the squared multiple correlation of the proband's
genotype with its relatives' genotypes. In words, $\theta^\perp$ is the odds that the relatives
predict the proband. The rows of Table A1 are special cases. Validity requires
$(K^{-1})_{ii}\le2$, Mendel's bound: relatives can explain at most half of the proband's genotype
variance. With a pedigree this always holds. Realized mode uses realized kinship only between
genotyped full sibs, with its own bound and repairs ([pedimpute_input.md](pedimpute_input.md)).

## Soft membership from pair probabilities

With pedImpute's pair table (`FamilyGraph.from_structure`), a relative's membership in the class is
its probability $P_\ell$ of a type in the class (degree exactly $K$; full sib or degree $2..K$; or full sib; for equal
weights without the mass of "$\ell$ is $i$'s parent"):

- equal weights: $\hat T=\sum_{\ell\in A}P_\ell g_\ell o_\ell/\sum_{\ell\in A}P_\ell o_\ell$, with $P_i=1$;
- BLUP weights: every relative of the proband with $P_\ell>0$ (without the parent mass) enters,
  and the uncertainty is carried by the expected kinship. `lin_FS` with BLUP weights uses the
  couple's children (hard membership).

## Repairs by cause

With a pedigree $K_{AA}$ is positive semidefinite and no repair happens. With kinship from pair
types, inconsistent degrees (A-B and B-C full sibs, A-C unrelated) can make it indefinite.
`blup_solve` checks every target and reports counts by cause in `diagnostics['repairs']` (and the
first target ids in `repair_targets`):

- `nonfinite`: a kinship entry is not finite; the target gets zero weights (frequency only);
- `indefinite`: a negative eigenvalue; eigenvalues are clipped at 0 and the pseudo-inverse used;
- `singular`: a zero eigenvalue (redundant members); pseudo-inverse, exact when $s$ is in the range;
- `tau2_clipped`: $s^\top w>\mathrm{Var}(T)$ after repair; $\tau^2$ set to 0.

With pedImpute input the counts should be zero, so a nonzero count is a bug report.
In realized mode the counts also include `mendel_bound` and `ill_conditioned`, the repairs of
noisy realized moments ([pedimpute_input.md](pedimpute_input.md#realized-kinship-kinshiprealized)).

## `lin_*` in `best`

`best` lists `lin_FS`, `lin_eq2`, `lin_eq3`, `lin_eq4` after `glaive`. Once glaive is in the
cascade it covers every proband that `lin_*` would (any genotyped relative within degree 3),
so those entries never fire. They are there for runs without glaive: a pair table with no usable
pedigree, or `best` configured without it ([best.md](best.md)).

## Code

`falconer/fam_impute/methods/lin.py`: `Lin` (keys, `covers`, `_plan_equal`, `_plan_blup`,
`_info_split`), `_class_rule` (the one definition of a key's class), `_strict_sets`,
`_solve_sets`, `blup_solve`, `REPAIR_CAUSES`. Soft membership and the
realized mode are in `_structure.py` (`soft_equal_plan`, `soft_relatives`, `realized_set_solve`).
Tests: `tests/api/test_fam_impute_lin.py` (Table A1 from the solver, from pedigrees and by
Mendelian simulation; the $(K^{-1})_{ii}$ identity; the strict sets of D-0154).
