# `snipar` (wrapper)

snipar is the standard tool for parental genotype imputation. fam_impute does not
re-implement it: the `snipar` method calls the in-memory API of a fork of snipar and maps its
output to a `FamImputeResult`. For the model itself, read the paper and the docs:

- A. I. Young, S. M. Nehzati, S. Benonisdottir, et al. *Mendelian imputation of parental genotypes
  improves estimates of direct genetic effects.* Nature Genetics 54, 897–905 (2022).
- Documentation: <https://snipar.readthedocs.io>.

## What snipar does, in one paragraph

For a sibship with no genotyped parent, snipar infers the identity-by-descent (IBD) state of each
sib pair along the genome with an HMM (or takes it from given segments). Where two sibs share no
allele IBD, their genotypes reveal all four parental alleles; where they share one, three are
observed and one is not; where they share two, two are not. Unobserved alleles are imputed at the
allele frequency, so the imputed parental sum is the observed parental alleles plus $f$ per
unobserved one, in expectation over the unknown phase. With one genotyped parent, Mendel's rules
and IBD give the missing parent's expected genotype. Phased haplotypes, when given, sharpen the
IBD inference. The result is the conditional expectation of the parents' genotypes given the
family's genotypes, IBD and Hardy-Weinberg proportions at frequency $f$; it is nonlinear in the
genotypes.

**What it assumes.** Mendelian transmission, Hardy-Weinberg proportions for unobserved alleles
at one frequency per family (the pooled frequency here), and full-sib IBD as the only use of
relatedness. Relatives beyond the nuclear family are not used.

## How the wrapper maps to `FamImputeResult`

The fork's `snipar.imputation.arrays.impute_arrays` returns, per **family**, the rows of its
genotyped offspring, the row of its genotyped parent (or none), and $h$ = `imputed_par_gts` on the
per-parent 0..2 scale. The wrapper:

- makes **one target per family** (couple `c<couple>`), shared by every proband in `offspring[f]`;
- converts $h$ to the parental sum $S$ on 0..4, **per SNP**:

| family | at this SNP | $h$ is | stored $S$ |
|---|---|---|---|
| no parent genotyped | | the mean parent $\mathbb E[T]$ | $2h$ |
| one parent genotyped | her call present | the missing parent's expected genotype | $g_p+h$ |
| one parent genotyped | **her call missing** | the mean parent $\mathbb E[T]$ again | $2h$ |

  The third row is the **one-parent missing-call semantics**: where the genotyped parent's call is
  missing, snipar's core falls back to the offspring-only branch and returns the expected *mean*
  parent, not the missing parent. Adding $g_p$ there would be wrong, so the wrapper switches on the
  parent's missingness at each SNP. This was read from the core's source and confirmed by tests
  on the fork (`test_single_parent_missing_call_returns_the_mean_parent` and
  `test_wrapper_switches_to_the_mean_parent_where_the_parent_call_is_missing`). h2est's
  converter mishandles these cells.
- with `per_parent=True`, gives the genotyped parent her own call ($h$ where it is missing) and the
  other parent $h$; with no genotyped parent both are $h$;
- leaves SNPs NaN where the core does not impute (no IBD information and backup off, the default:
  `snipar:backup=true` turns it on). In `best_proband` the next method fills them
  ([best.md](best.md));
- reports $\tau^2$ as the SNP average of the per-cell posterior variance ($P_{tt}$, below) and
  $\theta=1-\tau^2/\mathrm{Var}(T)$, $\theta^\perp=1-\tau^2/\tau^2_{\rm self}$ from it, as a linear
  method reports them (no closed form: the engine fills them after the pass; with
  `pcov=false`, their expected values for the family's configuration, [profile.md](profile.md)), and the core's per-SNP statistics (`ratio_ibd0`, Mendelian error ratio, and
  others) in `diagnostics`;
- reports each target's **posterior variance** in `pcov` (below; `snipar:pcov=false` skips it).

Dosages count Falconer's A1 allele going in and coming out, so no allele flip is needed.

**Coverage**, per proband with both parents in the graph: one parent genotyped (the other latent),
or no parent genotyped and at least two genotyped full sibs. A family with more than one genotyped
child needs IBD (`ibd=` segments, or `'infer'` with `cm=`). Trios and lone children without a
genotyped parent are not covered; snipar omits those families, and they go to `observed` and to
the cascade's fallbacks. An MZ twin group counts as one child.

**Install.** The method needs `snipar.imputation.arrays`, which exists only in the fork:
`pip install "snipar @ git+https://github.com/nunorgcarvalho/snipar@arrays"`. The import is lazy
and the error names the fork.

## Posterior variance (`pcov`)

**Why.** RDR builds the parental relatedness matrix $R_{pp}$ from the imputed parental sums
$\hat S$. Write $Z_j=(S_j-4p_j)/\sigma_j$ for the standardized true sum at SNP $j$ (with
$\sigma_j^2=2p_j(1-p_j)$), $\hat Z_j$ the same with $\hat S$, and
$R_{pp}=\frac1{2M}\sum_j Z_jZ_j^\top$. Full sibs share one target, so their entry of $\hat R_{pp}$
is $\frac1{2M}\sum_j\hat Z_{tj}^2$, while the truth is $\frac1{2M}\sum_j Z_{tj}^2$. When $\hat S$ is
a posterior mean, $\mathbb E[Z_{tj}^2\mid D]=\hat Z_{tj}^2+\mathrm{Var}(S_{tj}\mid D)/\sigma_j^2$, so
$$\mathbb E[R_{pp}\mid D]=\hat R_{pp}+2P,\qquad P_{tt}=\frac1M\sum_j\frac{\mathrm{Var}(T_{tj}\mid D)}{\sigma_j^2},$$
with $T=S/2$ the mean parent: $P$ is the posterior variance of the mean parent in
$\sigma^2$ units, **averaged over SNPs**, the same scale as the BLUP methods' `pcov`. Without
it, the entries of full sibs in $\hat R_{pp}$ are too small by $2P$ (about 0.15 for snipar's
targets); the effect on RDR's estimates is measured below.

**What snipar computes, per family and SNP.** Read from the core (`impute_from_sibs.pyx`), every
branch has the same shape: a list of $K$ sib pairs is chosen by IBD state (the IBD0 pairs if
any, else the IBD1 pairs, else the IBD2 pairs, a sib whose partner's call is missing counting
as an IBD2 pair with itself), and the value is the average of the pairs' estimates,
$$\hat S=\frac1K\sum_{k=1}^K\hat S_k,\qquad \hat S_k=\mathbb E[S\mid D_k],$$
where $D_k$ is the pair's two genotypes, the genotyped parent's call (one-parent families,
where $S=g_p+M$ and the target is the missing parent $M$), the pair's IBD state, and in phased
mode which haplotypes the pair shares. Each $\hat S_k$ is an **exact posterior mean** under
snipar's model: the unobserved parental alleles are independent Bernoulli($f$), $f$ the
family's frequency, and the inheritance patterns consistent with the IBD state are equally
likely. The backup (no IBD information) is the posterior given all the children's genotypes,
which are independent given the parents.

**The pair posterior, by enumeration.** For a pair with no genotyped parent, sum over the
parental alleles $x\in\{0,1\}^4$ (prior $\prod f^{x_i}(1-f)^{1-x_i}$) and the inheritance patterns
$(a_1,b_1,a_2,b_2)$ with $[a_1=a_2]+[b_1=b_2]$ equal to the IBD state; a term counts when it
reproduces the two genotypes. Then $\mathbb E[S^r\mid D_k]=\sum S^r w/\sum w$ for $r=1,2$, and
every sum is a polynomial in $f$ of degree at most 4, tabulated once per (state, genotypes).
One-parent pairs enumerate the missing parent's two alleles and the genotyped parent's two
orders. The closed forms that come out (all checked by the tests):

| no parent genotyped | $\hat S_k$ | $\mathrm{Var}(S\mid D_k)$ |
|---|---|---|
| IBD0 | $g_1+g_2$ | 0 |
| IBD1, $\{g_1,g_2\}\neq\{1,1\}$ | three observed alleles $+f$ | $f(1-f)$ |
| IBD1, $g_1=g_2=1$ | $1+2f$ | $2f(1-f)$: the unobserved allele, and which allele is shared |
| IBD2 | $g+2f$ | $2f(1-f)$ |
| phased IBD1 (haplotypes resolve the shared allele) | three alleles $+f$ | $f(1-f)$ |

With one parent genotyped, IBD0 gives $M=g_1+g_2-g_p$ exactly; the IBD1, IBD2 and phased
cases leave one of the missing parent's alleles unobserved and sometimes which allele the
genotyped parent transmitted, and the enumeration gives both parts.

**Several pairs.** With $\bar V=\frac1K\sum_k\mathrm{Var}(S\mid D_k)$ and the spread
$D=\frac1K\sum_k(\hat S_k-\hat S)^2$, two identities hold in expectation:
$\mathbb E(S-\hat S)^2=\bar V-D$ (the error variance) and
$\mathrm{Var}(S)-\mathrm{Var}(\hat S)=\bar V+D$ (what $\hat R_{pp}$ misses). With true IBD and no
genotyping error $D=0$: if no pair is IBD0 and both alleles of one parent appear among the
children, every child carries the same allele of the other parent (two children that differ
at both parents would be IBD0), so at most three parental alleles appear, and every pair of
the list observes the same ones. Then $\bar V$ is the posterior variance of
$\hat S$ and both identities agree. The wrapper reports $\bar V$ (and the mean $D$ in
`diagnostics['snipar']['pcov']['spread_mean']`; it is 0 in every test with true IBD).

**From cells to `pcov`.** `falconer/fam_impute/_snipar_pcov.py` recomputes the core's value and
$\bar V$ for every family and SNP of a block, following the core's branches line by line
(Mendelian checks, missing calls, the phased haplotype-IBD window, `mate_freqs`, the float32
frequencies). The wrapper checks that the recomputed value equals the core's in every cell
(`mismatch_cells`, 0 in all tests; a mismatched cell would take its posterior mean squared
error) and accumulates, per target,
$$P_{tt}=\frac1n\Big(\sum_{j\ \mathrm{imputed}}\frac{\bar V_{tj}}{4\sigma_j^2}+\tfrac12\,n^{\mathrm{NaN}}_t\Big),$$
over the $n$ valid SNPs, with $\sigma_j^2$ from the run's mean frequency. A SNP snipar leaves
NaN counts at the prior $\mathrm{Var}(T)=\tfrac12$, which is what `grm.rdr` implies when it
treats a missing sum as its mean. In a cascade (`best_proband`), a family whose NaN SNPs a
fallback (glaive) filled takes the fallback's posterior variance on those SNPs instead (engine
`_assemble_pcov`).

**Genetic values.** With `betas=` and `pcov` on, `gv_var` is the per-cell sum
$\sum_j\beta_j^2\bar V_{tj}$ (parental-sum scale; a NaN cell at the prior $4\sigma_j^2\cdot\tfrac12$
or a fallback's $\tau^2$), assuming linkage equilibrium among the causal SNPs, as for linear
methods ([genetic_values.md](genetic_values.md)).

**With relatives.** [snipar_lin.md](snipar_lin.md) keeps this likelihood and replaces the
Hardy-Weinberg prior with one from the latent parents' other genotyped relatives.

**Between targets.** snipar imputes each family on its own data, so `pcov` has no
off-diagonal entries between snipar targets. That is accurate for the posterior (error)
covariance: two families whose latent parents are related have error covariance about
$\tfrac12\sum_{X,Y}\phi_{XY}u_Xu_Y$ ($X$, $Y$ their latent parents, $u$ the share of a parent's
alleles left unobserved, about $2P$ for a no-parent family and $4P$ for the missing parent of a
one-parent family), which is small: at most 0.008 even for families whose parents are full
sibs, against a diagonal of 0.12 (medium benchmark below). What $\hat R_{pp}$ misses for such a
pair, $\mathrm{Cov}(T_t,T_u)-\mathrm{Cov}(\hat T_t,\hat T_u)\approx\tfrac12\sum\phi_{XY}
\big(1-(1-u_X)(1-u_Y)\big)$, is several times larger (0.047 for cousins' families), because the
cross terms $\mathrm{Cov}(\hat T_t,T_u-\hat T_u)$ do not vanish when each family is imputed
without the other's data. This holds for every per-family estimator (`lin_FS` with BLUP weights
included) and is not a posterior covariance, so it is not in `pcov`; its effect on RDR is
below.

**Backup in the core.** Earlier builds of the fork added $(g_{p1}+g_{p2})/2$ in C integer
division in the backup imputation of a family with no genotyped parent, which floored the value
below the posterior mean. This is fixed in the fork (pinned at commit `30dcacee`), so the core's
backup value is the exact posterior mean and $\bar V$ is the plain posterior variance. It
matters only with backup on (`snipar:backup=true`, and `snipar_pc`, where backup is the default)
at SNPs without IBD information.

**One-parent phased IBD1 in the core.** In the one-parent phased IBD1 branch, when the allele the
two siblings share is the missing parent's, earlier builds read sibling 2's haplotype at the index
of sibling 1's shared haplotype. That is the shared allele only when both siblings carry it at the
same haplotype index, which is not the case in about half the pairs when the haplotype labels have
no parent of origin (statistical phasing). This is fixed in the fork (pinned at commit `460b8847`):
the core reads sibling 2's haplotype at sibling 2's shared index, and `core_hap_read` in
`_snipar_lik.py` defaults to False accordingly (True reproduces the earlier read).

**Checks.** On the tests' simulated families with true IBD (`test_pcov_matches_realized_errors`;
unphased, phased, 3% missing calls), the mean realized squared error of the mean parent over
the reported $P$ is between 0.998 and 1.002, and family by family the two correlate at 0.97 to
0.98; the recomputed values equal the core's in every cell (`test_posterior_reproduces_the_core`).

On the benchmark's medium populations (`fam_impute/bench`, random mating, 18,500 probands,
20,000 SNPs, true IBD, 3 replicates):

- realized over reported $P$ is 0.999 to 1.001 in every configuration (one parent 0.095, one
  sib 0.136, two or more sibs 0.060), 1.005 for `best` overall;
- for pairs of probands sharing a target, $2P$ equals the realized loss of $R_{pp}$ (0.145 against
  0.146), so the correction equals the oracle correction of those pairs;
- Haseman-Elston RDR bias in expectation (the fit with $y_iy_k$ replaced by its expectation
  under the simulated components $(v_o,v_p,2c)=(0.4,0.1,0)$, so no phenotype noise; the
  replicates agree to 0.001):

| sums | uncorrected | $R_{pp}+2P$ |
|---|---|---|
| `lin_FS` (BLUP) | $-0.022,\ -0.017,\ +0.040$ | $-0.007,\ -0.013,\ +0.019$ |
| glaive | $-0.015,\ -0.008,\ +0.022$ | $-0.003,\ -0.004,\ +0.005$ |
| snipar | $0.000,\ +0.001,\ +0.010$ | $-0.001,\ -0.004,\ +0.009$ |
| `best` | $-0.003,\ +0.002,\ +0.009$ | $-0.002,\ -0.002,\ +0.007$ |

  What remains after the correction is the cross-family part: with the true $R_{pp}$ the bias is
  0 for every method. The phenotype-based differences from the oracle fit, the measure of the
  first benchmark, vary by $\pm0.1$ between replicates at this size (`lin_FS` $v_p$: $+0.15$,
  $+0.04$, $-0.12$), so they cannot show biases of this size.

## Code

`falconer/fam_impute/methods/snipar.py` (`Snipar.prepare`, `impute_block`, `_classify`,
`_pcov_block`); `falconer/fam_impute/_snipar_pcov.py` (the posterior variance).
Tests: `tests/api/test_fam_impute_snipar.py`. PC-aware frequencies are
[snipar_pc.md](snipar_pc.md).
