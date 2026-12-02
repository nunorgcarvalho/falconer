# Dense cohorts: capped neighborhoods

*This path is being finished (task FI-7); this page is a pointer. The full specification is
section 8.6 of the design (`notes/fam_impute/fam_impute_design.md`).*

In cohorts with many relatives (FinnGen, Estonia) pedigree components percolate, and pedImpute
hands over pedigree sets per block or window that need not agree, plus the moment tables. There
is no single pedigree for the precision form, and a joint solve over a giant component is too
large. The scalable solve is **local**.

**Per target $t$**, the conditioning set $A_t$ is its couple's genotyped children and genotyped
parents, plus the genotyped relatives within the degree cap of any child, **capped at
`max_relatives` members** that keep the highest $\bar s_\ell=\mathrm{Cov}(T_t,g_\ell)$ (parents and
children have the largest, so they are dropped last). The predictor is the best linear predictor
for that set:
$$w_t=\bar K_{A_tA_t}^{-1}\bar s_t^{(A_t)},\qquad \tau^2_t=\bar V_t-w_t^\top\bar s_t^{(A_t)} .$$
This is glaive's covariance form on a neighborhood, or BLUP `lin_leqK` on the moment tables. Cost
is linear in the number of targets, with no global pedigree.

**Two conditioning sets.** Two nearby targets solved on different sets have correlated errors,
which the single-set $M-SK^{-1}S^\top$ does not give. With
$s_{t'}^{(A_t)}=\mathrm{Cov}(T_{t'},g_{A_t})$ and $M_{tt'}=\mathrm{Cov}(T_t,T_{t'})$,
$$P_{tt'}=M_{tt'}-w_t^\top s_{t'}^{(A_t)}-w_{t'}^\top s_t^{(A_{t'})}+w_t^\top\bar K_{A_tA_{t'}}\,w_{t'} .$$
With $A_t=A_{t'}$ it reduces to the single-set formula, and with $t=t'$ to $\tau^2_t$. It is evaluated
only for pairs within one component and within the degree cap, which keeps $P$ sparse.

**When it is used.** A glaive group (or a moment-table group) with more than `max_component`
(default 2,000) genotyped nodes is solved this way; smaller groups are solved jointly, and a
whole-pedigree input can use the precision form ([gaussian.md](gaussian.md)). The choice is
recorded per group in `diagnostics`.

**What it assumes.** As glaive, plus the truncation: relatives beyond the cap are ignored, and
target pairs beyond the degree cap are taken as uncorrelated.

## Code

The cap and the two-set covariance arrive with FI-7: `max_relatives` on
`_structure.structure_plan` and `_gaussian.covariance_plan` (key option
`glaive:max_relatives=N`), and a new module `_neighborhood.py`. Until that merges, oversized groups
are solved per target without a cap and report `diagnostics['pcov_offdiag_omitted']`.
