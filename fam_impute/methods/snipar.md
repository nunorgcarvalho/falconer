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
  `snipar:backup=true` turns it on). In `best` the next method fills them ([best.md](best.md));
- reports $\theta$, $\theta^\perp$ and $\tau^2$ as NaN (no closed form), and the core's per-SNP statistics
  (`ratio_ibd0`, Mendelian error ratio, and others) in `diagnostics`.

Dosages count Falconer's A1 allele going in and coming out, so no allele flip is needed.

**Coverage**, per proband with both parents in the graph: one parent genotyped (the other latent),
or no parent genotyped and at least two genotyped full sibs. A family with more than one genotyped
child needs IBD (`ibd=` segments, or `'infer'` with `cm=`). Trios and lone children without a
genotyped parent are not covered; snipar omits those families, and they go to `observed` and to
the cascade's fallbacks. An MZ twin group counts as one child.

**Install.** The method needs `snipar.imputation.arrays`, which exists only in the fork:
`pip install "snipar @ git+https://github.com/nunorgcarvalho/snipar@arrays"`. The import is lazy
and the error names the fork.

## Code

`falconer/fam_impute/methods/snipar.py` (`Snipar.prepare`, `impute_block`, `_classify`).
Tests: `tests/api/test_fam_impute_snipar.py`. PC-aware frequencies are
[snipar_pc.md](snipar_pc.md).
