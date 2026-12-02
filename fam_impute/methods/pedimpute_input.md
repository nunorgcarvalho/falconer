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
matrix of $\phi$), realized values are used on **both** sides, so that $K$ and $s$ are coherent:

- $K=2\Phi^{\rm real}_{OO}$, except that a parent-offspring pair of the skeleton keeps its expected
  kinship $\tfrac12$: a child carries exactly one allele of each parent at every locus, so any
  difference in the input is estimation noise (otherwise a trio would lose $\tau^2=0$);
- a child of the couple, or a genotyped parent, keeps its expected covariance ($\tfrac12$ outbred);
- any other $\ell$ that is not a descendant of a genotyped child $c$ gets
  $s_\ell=\mathrm{mean}_c\,K^{\rm real}_{c\ell}$, by the identity $\phi_{M\ell}+\phi_{F\ell}=2\phi_{c\ell}$
  ([linear.md](linear.md#blup-weights-default));
- a descendant of every child keeps its expected $\bar s_\ell$ (counted in
  `realized_descendants`);
- a couple with **both parents genotyped** is observed exactly: $\hat T=\tfrac12(g_M+g_F)$ with
  $\tau^2=0$, its moments read off the parents' realized rows.

A pair the realized input does not list keeps its expected value (`realized_missing_pairs`).
The last three bullets' exact-parent rules are implementation-time refinements of the design.

For one proband with relatives that are neither its descendants nor its parents this gives the
closed forms of [linear.md](linear.md#the-odds-identity):
$$w=e_i-\tfrac12K^{-1}e_i,\qquad \tau^2=\tfrac12-\tfrac14(K^{-1})_{ii},\qquad
  \theta^\perp=(K^{-1})_{ii}-1=\frac{R_i^2}{1-R_i^2}$$
(spot-checked against the code with a perturbed realized $K$).

**Mendel's bound and its repair.** The forms are valid while $(K^{-1})_{ii}\le2$: relatives can
explain at most half of the proband's genotype variance. Noisy realized kinship can break this.
A group whose realized moments fail (a $K$ that is not positive definite, or $\tau^2_t<0$ for a
target) is shrunk toward its expected moments,
$$K(\alpha)=\bar K+\alpha(K^{\rm real}-\bar K),$$
with $s(\alpha)$ from the same rules, at the largest $\alpha\in[0,1]$ that passes (bisection). The
repair cause is `mendel_bound`, and `realized_alpha_min` reports the smallest $\alpha$ used.
Shrinking toward the expected moments, rather than toward 0 as the design first proposed, keeps
sibships valid: siblings' $s=\tfrac12$ is fixed, so zeroing their mutual kinship could itself break
the bound (an implementation-time refinement).

The benchmark compares the two modes.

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
