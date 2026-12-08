# `glaive`: the conditional-Gaussian engine

Notation as in [overview.md](overview.md); $\sigma^2$ units unless said otherwise.

`glaive` imputes the mean parent of each proband from every genotyped relative in its
pedigree, within a degree cap (default 3), as the conditional expectation under the kinship
model. It is a port of the user's glaive package, which stays frozen as h2est's tool and as the
parity oracle. It has two solver forms on the same pedigree, which give the same answer, and
it also imputes any latent pedigree node.

**What it assumes.** The kinship model: genotypes in a pedigree jointly Gaussian with
$\mathrm{Cov}(g_a,g_b)=2\phi_{ab}\sigma^2$, random mating, a known pedigree (or pedImpute's
moments of one, [pedimpute_input.md](pedimpute_input.md)), one locus at a time with no use of
local IBD, and a pooled covariance even under the PC mean. The weights do not depend on the SNP,
so glaive is a linear method: one sparse $W$ per run.

## Targets and the kinship model

For a group of targets and the set $O$ of genotyped nodes they condition on,
$$K=2\Phi_{OO},\qquad S_t=\Phi_{a_t,O}+\Phi_{b_t,O}=\mathrm{Cov}(T_t,g_O),\qquad
  M_{tt'}=\tfrac12(\phi_{aa'}+\phi_{ab'}+\phi_{ba'}+\phi_{bb'}),$$
where $(a_t,b_t)$ are target $t$'s parents. A proband whose two parents are nodes of the graph
targets its couple, shared by full sibs.

**Phantom parents.** A proband with an unknown parent (-1 in the graph) gets its own target,
with a *phantom* parent: a founder whose only child is the proband. Its kinship with any node
$x$ is $\phi(\text{phantom},x)=L_{xi}/4$, with $L$ Henderson's gene-flow matrix (below) and $i$ the
proband. Adding the phantom leaves the law of every other node unchanged, so the result equals
the same pedigree with an explicit latent founder in that slot (spot-checked).

## Covariance form

The conditional expectation and the posterior covariance are
$$B=SK^{-1},\qquad \hat T=\mu_T+B(g_O-\mu_O),\qquad P=M-BS^\top .$$
Per target, $\tau^2=P_{tt}$, $\theta=1-\tau^2/\mathrm{Var}(T)$ and $\theta^\perp=1-\tau^2/\tau^2_{\rm self}$ with
$\tau^2_{\rm self}=\mathrm{Var}(T)-s_i^2/(2\phi_{ii})$ from the representative child $i$ alone ($\tfrac14$
outbred, so $\theta^\perp=2\theta-1$).

**Groups.** What is solved jointly:

- `degree=None`: the connected component of the pedigree (every genotyped node in it);
- `degree=K` (default 3): the connected components of genotyped nodes linked by relationships of
  degree at most $K$. Targets of a group share one conditioning set, so their block of $P$ is exact.

Groups of equal size are solved in batches, and each group's $B$ is scattered into the global
sparse $W$. A group with more than `max_component` (default 2,000) genotyped nodes is not solved
jointly: each target is solved on its own neighborhood (see [dense_cohorts.md](dense_cohorts.md)).

**Coverage.** A proband with at least one genotyped relative within the cap (any, with
`degree=none`). A proband with no relatives is left to `uaf_pop`, whose estimate is the same
lone-proband BLUP. A proband whose only relatives are its descendants is covered with
$\theta^\perp=0$ (an implementation-time refinement): descendants add nothing about the parents
beyond the proband.

**The $\theta^\perp$ decomposition** (glaive's sidecar). For the representative child $i$, every other
observed node gets a degree and, when the pedigree makes it certain, a type: FS, par, offspring,
avuncular, grandparent, half_sib, first_cousin. The $\theta^\perp$ of a class is that of the BLUP from
the child $i$ plus the class's nodes, clipped to $[0,1]$, plus degree classes `deg_eqK`/`deg_leqK` up to 4.
`plan.theta_perp_by` holds it; `plan.classes` names the classes that contributed. Only the
covariance form computes it.

## Precision form (`glaive:form=precision`)

It is an option, not part of the default method lists (the benchmark's default set runs it at the
small size only: it did not finish one call in 4 hours at the medium size, BEN-2 F4). `impute_nodes`
still uses it.

For pedigrees known as a whole: simulated truth, registry pedigrees, the MAP pedigrees of sparse
cohorts, and every arbitrary-node target. In $\sigma$ units the centered genotypes $x$ have
$\mathrm{Var}(x)=A=2\Phi$, and Henderson's inverse is sparse:
$$A=LDL^\top,\qquad Q=A^{-1}=(I-\Pi)^\top D^{-1}(I-\Pi),$$
with $\Pi$ holding $\tfrac12$ at (child, parent) for each known parent, $L=(I-\Pi)^{-1}$ ($L_{ij}$
the expected fraction of $i$'s genome from ancestor $j$), and $D_i$ the Mendelian sampling variance:
$$D_i=\begin{cases}1 & \text{founder}\\ \tfrac34-\tfrac14F_p & \text{one known parent } p\\
  \tfrac12-\tfrac14(F_m+F_f) & \text{both parents known.}\end{cases}$$
Inbreeding comes from Meuwissen and Luo: $F_i=A_{ii}-1=\sum_jL_{ij}^2D_j-1$, evaluated one depth
level at a time. $Q$ links each node to its parents, its children, and its mates with a common
child.

Partitioning nodes into latent $L$ (ungenotyped, masked, or phantom) and observed $O$:
$$\mathbb E[x_L\mid x_O]=-Q_{LL}^{-1}Q_{LO}\,x_O,\qquad \mathrm{Var}(x_L\mid x_O)=Q_{LL}^{-1}=Z .$$
These equal $A_{LO}A_{OO}^{-1}x_O$ and $A_{LL}-A_{LO}A_{OO}^{-1}A_{OL}$, the covariance form on the
whole component; the two forms give the same weights and $\tau^2$ (a unit test, and spot-checked).
$Q_{LL}$ is block diagonal over the components of latent nodes linked through latent nodes, so
$P$ is exactly zero between them.

**Factorization.** Components are batched (at most `MAX_BATCH` = 4,000 latent nodes per batch)
and each batch is factored once with SuperLU (`scipy.sparse.linalg.splu`, symmetric
fill-reducing ordering, no pivoting) as $LDL^\top$. A SNP block is then a sparse product plus
triangular solves: linear in pedigree size. The weights of latent nodes $S$ are
$B_S=-Z_{S,:}Q_{LO}$, nonzero only on the observed boundary of each latent component, so $W$ is
sparse. CHOLMOD is not used; the design allowed SuperLU plus a NumPy selected inverse, and that
is what was built (an implementation-time choice).

**Posterior variances by selected inverse** (Takahashi). The entries needed, each node's $Z_{vv}$
and a couple's $Z_{mm},Z_{ff},Z_{mf}$, lie on the sparsity pattern of the factor, because mates
with a child are adjacent in $Q$. For columns $j$ from last to first, with $\mathcal S_j$ the
strictly lower pattern of column $j$ and $\ell=L_{\mathcal S_j,j}$,
$$Z_{\mathcal S_j,j}=-Z_{\mathcal S_j\mathcal S_j}\,\ell,\qquad Z_{jj}=1/d_j-\ell^\top Z_{\mathcal S_j,j},$$
which return exactly the entries of $Z$ on the pattern at about the cost of the factorization
(spot-checked against a dense inverse). Off-pattern entries (two parents of different couples, for
$P$ over targets) come from solves with one right-hand side per wanted column. Then
$\tau^2_T=\tfrac14(Z_{mm}+Z_{ff}+2Z_{mf})$.

**Limits.** Expected kinship on a pedigree only: not on a `FamilyEnsemble` or a
`from_structure` graph, since moment tables have no $A^{-1}$. A giant component with many loops
makes $W$ dense: in the FI-3b scale test, a closed population of size 10 × 3,000 gave 12.6 GB of $W$
for 10,000 targets. Such cohorts belong on the neighborhood path ([dense_cohorts.md](dense_cohorts.md)).

## MZ twins

A twin group is **one node** in both forms and in `lin_*`: its kinship is that of one person, and
its genotype is the mean of the group's *called* members' genotypes at each SNP (the mean model's
$2p$ only when none is called). Without the collapse, the twins would be read as full sibs
(kinship $\tfrac14$ instead of $\tfrac12$) and every relative of the pair would be mis-weighted.
The result equals the same pedigree with one twin removed when both twins are called, and also
when one twin is missing (it then equals the pedigree with only the called twin).

**How the engine applies it.** A plan's weights split the node's weight $w$ equally over its
rows, which is right when all members are called. At a SNP the engine instead adds the group's
whole weight $w$ times the mean of its called members' values, or nothing (centered mode: the fill
$2p$) when none is called, and drops the group's entries from the plain sum
(`_plan.attach_mz`, `mz_add`; the fused C kernel does the same per SNP, bit for bit equal to the
NumPy path). In renormalized (equal-weight) mode a group with at least one called member adds $w$
to the called weight, one with none adds nothing. The `filled_cells` count treats a group as
filled only when no member is called. Non-MZ plans are untouched.

**Limit.** A mean model that applies the weights itself (`MeanModel.apply_centered`, the
`mean='pc'` model) still uses the equal split with a $\mu$ fill for a missing twin, so with one
twin missing its node is $\tfrac12(g_{\rm called}+\mu)$ there.

## Augmented pedigrees from pair types

`FamilyGraph.from_pairs` builds a pedigree from a pair table (glaive's builder, ported): full sibs
form sibships, each with a latent couple; directed parent pairs fill a parent slot; other
relationships are wired through latent ancestors, in order of degree, only between families not
yet connected. Degree classes follow a symmetric convention: degree $2k$ shares one latent
ancestor $k$ generations up, degree $2k+1$ a latent couple $k+1$ generations up. Nodes created by
this convention are marked `assumed`, and relationship types through them count by degree only in
the $\theta^\perp$ decomposition. Undirected parent-offspring pairs are not used.

Refinement against glaive: degree 4 is wired as half first cousins (kinship $1/32$), as the
degree says; glaive wired it as half sibs ($1/8$).

## Mixtures over pedigrees

`FamilyGraph.from_ensemble([(graph_k, weight_k)])` holds alternative pedigrees. glaive mixes them:
with weights $\pi_k$, each member gives BLUP weights $w_k$ (one target per proband, since sibships may differ), and
$$w=\sum_k\pi_kw_k,\qquad P=\sum_k\pi_k\big[M_k-wS_k^\top-S_kw^\top+wK_kw^\top\big],$$
the exact error covariance of $w$ averaged over which pedigree is true. Other methods see the MAP
member. The moment-table path for pedImpute's output is in [pedimpute_input.md](pedimpute_input.md).

## Missing calls and the mean

Missing calls are centered to 0 inside the operator (filled with $\mu$). This is unbiased but not
the exact BLUP given the called subset. The plan is on centered genotypes, so any mean model works:
`glaive:mean=pc` (the former glaive_PC) applies the same weights to $g-\mu_{\ell j}$ under the PC mean
([frequency.md](frequency.md)). The population mean is the default and `best`'s setting. glaive's
own corridor notes caution that the PC mean may reintroduce bias there; that is a benchmark
question.

## Arbitrary nodes

`impute_nodes(geno, fam, nodes, method='glaive', mask=...)` imputes any pedigree node, latent or a
genotyped node masked for validation, and returns a `NodeImputeResult` (dosage on 0..2, $\tau^2$,
$\theta=1-\tau^2/\mathrm{Var}(G_v)$). For node $v$, $s_\ell=2\phi_{v\ell}$ and $\mathrm{Var}(G_v)=2\phi_{vv}$; the
precision form imputes every latent node in one solve. A mean parent is the functional
$a=(\tfrac12,\tfrac12)$ of two node targets with variance $a^\top Pa$. Per-parent estimates differ only
with side-specific information (a maternal aunt, a genotyped grandparent). `node_plan` gives
$\tau^2$ and $\theta$ without genotypes.

## Code

`falconer/fam_impute/methods/gaussian.py` (`Glaive`, its options `degree`, `mean`, `form`,
`max_component`, `decompose`); `_gaussian.py` (`covariance_plan`, `GaussianPlan`, `classify`,
`targets_of`); `_precision.py` (`precision_plan`, `PrecisionSystem`, `selected_inverse`,
`impute_nodes`, `node_plan`); `_kinship.py` (`Henderson`, `inbreeding`, `mendelian_variance`,
`a_inverse`); `_augment.py` (`from_pairs`); `_ensemble.py` (`mixture_plan`); `_family.py` (MZ
collapse); `_plan.py` (`node_entries`).
