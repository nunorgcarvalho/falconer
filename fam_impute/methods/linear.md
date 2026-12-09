# The `lin` family: `lin_FS`, `lin_eqK`, `lin_leqK`

Notation as in [overview.md](overview.md); everything in $\sigma^2$ units, outbred unless said
otherwise.

`lin_*` imputes the mean parent from relatives of one class: full sibs (`lin_FS`), relatives of
degree exactly $K$ (`lin_eqK`), or of degree $1..K$ (`lin_leqK`), for $K=1,\dots,4$. Each key takes
`weights=blup` (the default) or `weights=equal` (h2est's `lin`). The weights mode is part of the
label (`lin_eq2[blup]`, `lin_eq2[equal]`), so a number labeled `lin_FS` is never mistaken for
h2est's. BLUP keys also take `mean=pc` (label `lin_eq2[blup,pc]`): the same weights applied to
genotypes centered at the PC mean ([frequency.md](frequency.md)), as `glaive:mean=pc`; the run must
have the PC mean. `best`'s PC form uses it (D-0115, [best.md](best.md)).

**What it assumes.** The kinship model of the pedigree (or of pedImpute's moment tables), and
for BLUP weights the best linear predictor; equal weights assume nothing about covariances,
which is their weakness.

## Selection and conditioning sets

Degrees come from kinship, $d=\mathrm{round}(-\log_2\phi-1)$, or from a pair table. The two
weights modes use different sets:

| weights | target | `lin_FS` set | `lin_eqK` / `lin_leqK` set | a genotyped parent |
|---|---|---|---|---|
| `equal` (h2est) | one per proband | the proband and its genotyped full sibs | the proband and its genotyped relatives of degree exactly $K$ (or $1..K$) | excluded |
| `blup` (default) | one per couple | all genotyped children of the couple | all genotyped children of the couple, plus genotyped relatives of degree exactly $K$ (or $1..K$) of any of them | included as an observation |

- **With equal weights, siblings can carry different imputed parents**, because their averaging
  sets differ (for $K\ge2$). The result's `target` column then has one target per proband.
- **With BLUP weights** a couple has one target. The couple's genotyped children always enter,
  since dropping the most informative relatives never helps, so `eqK` and `leqK` name the
  *further* relatives. `lin_leqK` with BLUP weights is glaive with a degree cap.
- An MZ twin group is one node, one column of $K_{AA}$; its genotype is the mean of its called
  members' ([gaussian.md](gaussian.md#mz-twins)).

**Coverage** follows h2est's tokens. BLUP: the key's token (`FS`: another genotyped child of the
couple; `deg_eqK`; `deg_leqK`) holds for the proband, and both parents are defined in the graph
(a latent parent counts). Equal: at least one genotyped member of the class besides the proband
and its parents. So `lin_FS` needs a genotyped sib in both modes, and a lone genotyped parent does
not make a proband eligible for equal weights.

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

For a couple target with set $A$, $K_{AA}=2\Phi_{AA}$ and
$s_\ell=\mathrm{Cov}(T,g_\ell)=\phi_{m\ell}+\phi_{f\ell}$ read from the pedigree (a latent parent
included):
$$w=K_{AA}^{-1}s,\qquad \hat T=\mu_T+w^\top(g_A-\mu_A),\qquad \tau^2=\mathrm{Var}(T)-s^\top w .$$
$\theta$ and $\theta^\perp$ follow from [overview.md](overview.md). The estimate is a BLUP, so its
error is Berkson (slope 1).

- **A genotyped parent** has $s=\phi_{pp}+\phi_{pp'}=\tfrac12$ (outbred, unrelated mates), so in a
  one-parent family the solve returns $\hat T=\tfrac12G_p+\tfrac12\hat G_{p'}$ with no special
  case, and that parent's `status` is 0 (observed).
- **A descendant of a genotyped child** gets zero weight: given the child, it carries no further
  information about the child's parents (an implementation-time note; it is what the solve
  returns).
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
its probability $P_\ell$ of a type in the class (degree exactly $K$, $1..K$, or full sib; for equal
weights without the mass of "$\ell$ is $i$'s parent"):

- equal weights: $\hat T=\sum_{\ell\in A}P_\ell g_\ell o_\ell/\sum_{\ell\in A}P_\ell o_\ell$, with $P_i=1$;
- BLUP weights: every relative of any of the couple's genotyped children with $P_\ell>0$ enters,
  and the uncertainty is carried by the expected kinship.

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
cascade it covers every proband that BLUP `lin_*` would (any genotyped relative within degree 3),
so those entries never fire. They are there for runs without glaive: a pair table with no usable
pedigree, or `best` configured without it ([best.md](best.md)).

## Code

`falconer/fam_impute/methods/lin.py`: `Lin` (keys, `covers`, `_plan_equal`, `_plan_blup`),
`_equal_sets`, `_blup_sets`, `_solve_sets`, `blup_solve`, `REPAIR_CAUSES`. Soft membership and the
realized mode are in `_structure.py` (`soft_equal_plan`, `soft_relatives`, `realized_set_solve`).
Tests: `tests/api/test_fam_impute_lin.py` (Table A1 from the solver, from pedigrees and by
Mendelian simulation; the $(K^{-1})_{ii}$ identity).
