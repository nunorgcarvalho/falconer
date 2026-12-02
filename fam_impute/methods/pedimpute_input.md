# Input from pedImpute: expected and realized kinship, mixtures, soft membership

Notation as in [overview.md](overview.md); $\sigma^2$ units. Bars denote expectations over
pedImpute's posterior on pedigrees.

pedImpute (`falconer.ped_impute`) infers pedigrees from relatedness data and hands fam_impute a
`FamilyStructure` (`PedImputeResult.for_fam_impute()`), indexed by genotype row. fam_impute reads
it through `FamilyGraph.from_structure(fs, iids=..., realized=...)`. There is one object, owned
by pedImpute; fam_impute does not redefine its tables.

| part of `FamilyStructure` | content | used for |
|---|---|---|
| skeleton | `family`, `mother_row`, `father_row`, `twin_of` | observed, snipar, uaf, coverage, MZ collapse |
| pair table | `id1 id2 type orientation p` | soft membership in `lin_*`; realized kinship |
| pedigree sets | weighted pedigrees per block | mixtures, node targets, per-SNP mixture variance |
| `couples` | $\overline{\phi_{MM}},\overline{\phi_{FF}},\overline{\phi_{MF}}$ per couple | $\overline{\mathrm{Var}(T)}$ |
| `proband_couple` | row to couple | target rows |
| `couple_relative` | $\overline{\phi_{M\ell}},\overline{\phi_{F\ell}}$ per couple and genotyped row (a sampled parent listed for her own couple) | $\bar s$ |
| `couple_couple` | the $2\times2$ kinship between two couples' parents | off-diagonal $P$ |
| `kinship_expected` | $\bar\phi$ among genotyped rows of a component | $\bar K$ |

The resulting `StructureGraph` is a `FamilyGraph` over the skeleton (a latent parent node for
each parent slot that is not genotyped) whose kinship queries are answered by the tables. So
`lin_*`, glaive's grouping and the coverage tokens run unchanged on it. There is no single
pedigree, so the precision form is not available.

**What this path assumes.** The kinship model, with pedImpute's posterior moments in place of
one pedigree's. The predictor is the best linear predictor under pedigree uncertainty; it does
not update the pedigree weights from the locus being imputed (pedImpute's posteriors already use
genome-wide data).

## Expected kinship (default, `kinship='expected'`)

For a couple target with conditioning set $O$ (the genotyped rows of its group, as in glaive):
$$\bar K=2\bar\Phi_{OO},\qquad \bar s_\ell=\overline{\phi_{\ell M}}+\overline{\phi_{\ell F}},\qquad
  \bar M_{tt'}=\tfrac12\big(\overline{\phi_{MM'}}+\overline{\phi_{MF'}}+\overline{\phi_{FM'}}+\overline{\phi_{FF'}}\big),$$
$$\hat T=\mu_T+\bar s^\top\bar K^{-1}(g_O-\mu_O),\qquad P=\bar M-\bar S\bar K^{-1}\bar S^\top .$$
No loop over pedigrees is needed. On the tables of one known pedigree
(`FamilyStructure.from_pedigree`) it is exactly glaive on that pedigree (the parity test).

**Why no loop is needed.** If the pedigree is $k$ with probability $\pi_k$ and $K$ is fixed, the
expected error variance of the single predictor $\bar s^\top K^{-1}g$ is
$$\sum_k\pi_k\Big[V_k-s_k^\top K^{-1}s_k+(s_k-\bar s)^\top K^{-1}(s_k-\bar s)\Big]=\bar V-\bar s^\top K^{-1}\bar s,$$
the first term being pedigree $k$'s own BLUP error and the second the cost of using $\bar s$ instead
of $s_k$ (spot-checked numerically). The joint second-moment matrix is positive semidefinite within
a block by construction, but relatives known only by degree make it approximate across blocks.
So a **Schur check** runs per target, and repairs are counted by cause (`nonfinite`,
`indefinite`, `singular`, `tau2_clipped`, as in [linear.md](linear.md#repairs-by-cause)).

## Realized kinship (`kinship='realized'`)

With realized kinship among genotyped rows (`from_structure(fs, realized=...)`, a table or a
matrix of $\phi$), realized values are used **only where the target's covariances stay known:
between genotyped full sibs** (decision D-0054, after BEN-1's benchmark):

- for each pair of genotyped full sibs $i,j$ of the skeleton (two children of one couple, a
  latent parent included) in the conditioning set, the realized deviation
  $\delta_{ij}=K^{\rm real}_{ij}-\bar K_{ij}$ is read as the covariance of their Mendelian
  sampling terms;
- it reaches every member that descends from a sib through the skeleton's gene flow $L$
  ($L_{ax}$ is the expected share of $x$'s genome in $a$: $(\tfrac12)^{\rm generations}$ summed
  over descent paths, $L_{xx}=1$). With $\Delta$ the matrix of the $\delta_{ij}$,
  $$K=\bar K+L\Delta L^\top,\qquad s_t=\bar s_t+\tfrac12(L_{M_t}+L_{F_t})\Delta L^\top,\qquad
    M_{tt'}=\bar M_{tt'}+\tfrac14(L_{M_t}+L_{F_t})\Delta(L_{M_{t'}}+L_{F_{t'}})^\top,$$
  where $M_t,F_t$ are the target's parent slots (a latent slot has no ancestors in the
  skeleton, so only a genotyped parent carries a deviation into $s$);
- every other moment keeps its expected value, and a couple with **both parents genotyped** is
  observed exactly: $\hat T=\tfrac12(g_M+g_F)$ with $\tau^2=0$, its moments read off the $K$ used.

A sib pair the realized input does not list has $\delta=0$ (`realized_missing_pairs`);
`realized_descendants` counts the members that receive a deviation of their ancestors' sib
pairs. A target whose set holds no pair of genotyped full sibs is solved exactly as in expected
mode. For example, a genotyped mother's realized sharing with her sister moves the kinship of the
mother's children with the aunt, and $s$ of the aunt, by half of it; given the mother, the aunt
still carries no information about $T$, as with the true moments.

**Why only sibs.** A child of the couple has $s_c=\mathrm{Cov}(T,g_c)=\tfrac12$ in every
realization, since it carries one allele of each parent. So the realized sharing within a sibship
enters with known moments, and the realized BLUP of a sibship is calibrated. For any other
relative $\ell$, $s_\ell=\phi_{M\ell}+\phi_{F\ell}$ needs the parents' realized kinship, which the data
do not give: a child's realized $K_{c\ell}=s_\ell+\mathrm{Cov}(m_c,g_\ell)$ also carries the child's
own transmission $m_c$. The first design used $s_\ell=\mathrm{mean}_c\,K^{\rm real}_{c\ell}$ (the
identity $\phi_{M\ell}+\phi_{F\ell}=2\phi_{c\ell}$ holds only in expectation) and with it realized mode
was worse than expected mode even on the true pedigree. On BEN-1's S5 (small, one seed), for
targets without two genotyped parents, MSE/Var(T) was 0.343 in expected mode, 0.411 with the rule,
and 0.315 with the realized $K$ and the true $s$. Shrinking the rule's deviation by the best
constant still gave 0.356, because $K^{-1}$ amplifies any error in $s$, and a relative's realized
row of $K$ with its expected $s$ is no better.

For $N$ genotyped full sibs alone ($K=K^{\rm real}_{CC}$, $s=\tfrac12\mathbf 1$),
$$w=\tfrac12K^{-1}\mathbf 1,\qquad \tau^2=\tfrac12-\tfrac14\,\mathbf 1^\top K^{-1}\mathbf 1 .$$

**Mendel's bound and its repair.** Relatives can explain at most half of a child's genotype
variance; for a sibship alone this is $\mathbf 1^\top K^{-1}\mathbf 1\le2$ (for two sibs, a realized
sharing $k\ge0$). Noisy realized kinship can break it. A group whose realized moments fail (a $K$
that is not positive definite, or $\tau^2_t<0$ for a target) is shrunk toward its expected
moments, $\Delta\to\alpha\Delta$, i.e.
$$K(\alpha)=\bar K+\alpha(K^{\rm real}-\bar K)$$
with $s$ and $M$ alike, at the largest $\alpha\in[0,1]$ that passes (bisection). The repair cause
is `mendel_bound`, and `realized_alpha_min` reports the smallest $\alpha$ used. Shrinking toward
the expected moments, rather than toward 0, keeps sibships valid: siblings' $s=\tfrac12$ is fixed,
so zeroing their mutual kinship could itself break the bound.

**Conditioning guard** (cause `ill_conditioned`). When $K^{\rm real}$ is not positive definite,
$K(\alpha)$ turns singular at some $\alpha_s\le1$, and the largest $\alpha$ that passes the Mendel
bound lies just below it: $\tau^2=0$ there, and the weights along the vanishing direction grow
like $\sqrt{V_T/\lambda_{\min}}$ (in a group, also for targets whose own $\tau^2$ looks normal).
BEN-1 saw sums of $|w|$ up to about 115. Since $\tau^2_t\ge0$ means $w_t^\top K(\alpha)w_t\le V_t$
(the estimate varies no more than the target), the guard asks the same under the expected kinship,
$w_t^\top\bar Kw_t\le V_t$, for every target not observed exactly, and lowers $\alpha$ further when
needed. It has no tuning constant, always holds at $\alpha=0$, and never acts in expected mode. For
two sibs it caps the usable realized sharing from below at $\sqrt{3/2}-1\approx0.22$, which binds
only on a short genome.

**Benchmark** (BEN-1's S5, `rm` small, seeds 1-3, pooled MSE/Var(T), realized vs expected).
True pedigree: glaive 0.273 vs 0.278, `lin_eq2[blup]` 0.275 vs 0.281, `lin_FS[blup]` 0.227 vs
0.238, `best` 0.2505 vs 0.2506. Spurious cousin links: glaive 0.297 vs 0.300 (before this rule
and the guard, $1.2\times10^4$; `lin_eq2[blup]` $1.9\times10^5$). Parent-offspring pairs recorded
as sibs: glaive 0.297 vs 0.299. The largest sum of $|w|$ is 1.17 on the true pedigree (expected
mode 1.18). A recorded "full-sib" pair that is in fact unrelated (realized sharing near 0) is read
as realized variation and can still give a poor target (one target, sum $|w|\approx3$, on the
cousin-error pedigree): detecting such pedigree errors is pedImpute's job.

## Soft pair membership in `lin_*`

With the pair table, a relative belongs to a lin class with probability $P_\ell$ (the mass of the
class's types). Equal weights use $\hat T=\sum P_\ell g_\ell o_\ell/\sum P_\ell o_\ell$; BLUP weights let
every relative with $P_\ell>0$ enter through the expected kinship. Details in
[linear.md](linear.md#soft-membership-from-pair-probabilities).

## Pedigree sets: other targets and per-SNP variance

With pedigree sets (`fs.pedigrees`, `fs.pedigree_weights`, and `iids`), `fam.ensemble` is a
`FamilyEnsemble` with one component per block. `fam_impute.plan(fam.ensemble, 'glaive')` gives
the mixture $W_{\rm mix}=\sum_k\pi_kW_k$ ([gaussian.md](gaussian.md#mixtures-over-pedigrees)), and
`_structure.mixture_variance` the per-SNP mixture variance
$$\tau^2_{\rm mix}=\sum_k\pi_k\tau^2_k\sigma_j^2+\sum_k\pi_k(\hat t_k-\bar t)^2 ,$$
which needs each $W_k$ applied, so it is off by default. Node targets (grandparents, missing sibs)
need a pedigree, so they go through this path.

## Unoriented couples

When the data cannot tell which parent is the mother, the result's `oriented` column is False and
per-parent values hold `parent_a`/`parent_b`. `par_sum` is unaffected.

## Code

`falconer/fam_impute/_structure.py`: `from_structure`, `StructureGraph` (`table_couple`, `cross`,
`couple_var`, `couple_cov`), `structure_plan` (the moment path, both kinship modes),
`realized_set_solve` (realized mode for `lin_*`), `soft_relatives`, `soft_equal_plan`,
`mixture_variance`. Tests: `tests/api/test_fam_impute_structure.py`.
