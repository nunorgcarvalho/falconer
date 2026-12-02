# `observed` and the $2p$ fill

Notation as in [overview.md](overview.md).

## The method

When both parents of a proband are genotyped there is nothing to impute:
$$\hat S_i=\tilde G_m+\tilde G_f,$$
where $\tilde G$ is the parent's dosage with a missing call replaced by its expected value
$\mu=2p$. Full sibs share one target (their couple). It covers a proband when both parents
are genotyped (coverage token `trio`).

Accuracy: $\theta=\theta^\perp=1$ and $\tau^2=0$. These describe the complete-data estimate. At
a SNP where a parent's call is missing, the cell carries that parent's prior uncertainty
instead; the engine counts such target cells in `result.diagnostics['filled_cells']`.

An MZ twin group used as a parent is one node whose genotype is the mean of its called
members' ([gaussian.md](gaussian.md#mz-twins)).

**What it assumes.** Nothing beyond the fill rule below.

## The fill rule: $2p$, never $p$

A missing call is replaced by its expected dosage
$$\mathbb E[g_{\ell j}]=\mu_{\ell j}=2p_j \quad(\text{or the PC mean } 2f_{\ell j}),$$
never by the allele frequency $p_j$. Filling with $p$ is a factor-of-two error in the
dosage scale, a bias that shows up wherever calls are missing (h2est filled with $p$ for
observed parents and in `lin`'s fallback when no member was called).
The rule is the same as Falconer's mean imputation elsewhere.

Every linear method applies $\hat T=\mu_T+W(g-\mu)$. In centered form a missing call is
$g-\mu=0$, so it is filled with $\mu$ automatically: the engine decodes centered genotypes with
a lookup table whose missing entry is 0 (`_fill.decode_luts(..., 'centered')`). Consequences:

- `uaf_pop`: a missing proband call gives $\hat T=2p$, so $\hat S=4p$.
- `glaive` and BLUP `lin_*`: a missing relative contributes nothing. This is unbiased but not the
  exact BLUP given the called subset, which would re-solve per missingness pattern. The
  benchmark measures the loss.
- Equal-weight `lin_*` is the exception: it renormalizes over the members called at each SNP,
  and returns $2p$ only when no member is called ([linear.md](linear.md)).

## Code

`falconer/fam_impute/methods/observed.py` (`Observed.plan`: weight $\tfrac12$ on each parent's
genotype rows, `count_filled=True`); `falconer/fam_impute/_fill.py` (`expected`,
`decode_luts`).
