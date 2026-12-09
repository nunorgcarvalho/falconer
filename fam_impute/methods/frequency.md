# Frequency methods and the PC mean: `af_pop`, `uaf_pop`, `af_pc`, `uaf_pc`

Notation as in [overview.md](overview.md). Everything is in $\sigma^2$ units.

## `af_*`: the floor

$$\hat T=\mu_T,\qquad \hat S=4\hat p\ \ (\text{or } 2\mu_T \text{ under the PC mean}).$$
The estimate ignores every genotype: $\theta=0$, $\tau^2=\mathrm{Var}(T)$. It is the reference
floor of the benchmark and the last fallback of `best`. `af_pop` has one target shared by all
probands; `af_pc` one per proband.

## `uaf_*`: the lone-proband BLUP

With only the proband's genotype, $\mathrm{Cov}(T,g_i)=\tfrac12$ and $\mathrm{Var}(g_i)=1$
(outbred), so the BLUP weight is $\tfrac12$:
$$\hat T_i=2\hat p+\tfrac12(g_i-2\hat p)=\tfrac12g_i+\hat p,\qquad \hat S_i=g_i+2\hat p .$$
"uaf" is the untransmitted allele frequency: the proband carries one allele of each parent, and
each parent's other allele is imputed at the population frequency. Then $\tau^2=\tfrac14(1+F)$
for a proband with inbreeding $F$ ($\tfrac14$ outbred), $\theta=\tfrac12$ and $\theta^\perp=0$
by definition. A missing proband call contributes its expectation, so $\hat S=4\hat p$ there.
`glaive` gives exactly this estimate to a proband with no relatives, which is why the cascade can
leave lone probands to `uaf_pop`.

**What it assumes.** An outbred couple, random mating, and the mean model's frequency for the
untransmitted alleles. popstatgensim's `"freq"` parental imputation is `uaf_pop`.

## The PC mean model

Under population structure the expected dosage depends on ancestry. The PC mean model gives each
person (and each latent node) an ancestry-specific frequency $f_{\ell j}$ from a per-variant
regression on principal components, $\mu_{\ell j}=2f_{\ell j}$. `uaf_pc`, `af_pc`, `glaive:mean=pc`
and `snipar_pc` use it.

1. **PCs from unrelated people, projected onto everyone.** The fit set is the unrelated subset:
   every row outside the family graph, plus one genotyped member per pedigree component (or a
   given `unrelated=`). PCs are computed on it (`falconer.pca`) and every other row is
   *projected* with the fit set's frequencies and loadings. Fitting PCs in a sample full of
   relatives lets the top PCs load on families; projection avoids that. Given `pcs=` are used as
   they are.
2. **Frequencies fit on the fit set.** For each variant, $y=g/2$ is regressed on the design
   $d_\ell=(1,a_{\ell1},\dots,a_{\ell K})$ by OLS, giving $\hat p_{\ell j}=d_\ell^\top B_j$. **A missing
   call is never counted as 0** (snipar's `estimate_f` does that, biasing every frequency down by
   about the missingness rate). The default `missing='fill'` fills a missing response with the
   variant's mean called frequency $\bar p_j$ (unbiased under missing at random, with slightly
   attenuated slopes); `missing='mask'` is the exact masked OLS, for missingness that tracks
   ancestry or batch.
3. **Shrinkage and bounds.** With $R_j^2$ the variant's fit $R^2$ and $n$ its number of fitted
   individuals,
   $$\lambda_j=\max\!\Big(0,\ 1-\frac{K/n}{R_j^2}\Big),\qquad
     \tilde p_{\ell j}=\bar p_j+\lambda_j(\hat p_{\ell j}-\bar p_j),$$
   then $f_{\ell j}=\mathrm{clip}(\tilde p_{\ell j},\epsilon,1-\epsilon)$ with
   $\epsilon=1/(4n_{\rm fit})$, so no unobserved allele is ever certain. $K/n$ is the $R^2$ that
   noise alone would produce, so a variant whose PCs explain no more than that is pooled. The
   shrunk frequency is still linear in the design row: $\tilde p_{\ell j}=d_\ell^\top C_j$ with
   $C_j=\lambda_jB_j+(1-\lambda_j)\bar p_je_0$.
4. **$K$ by cross-validation.** With `n_pcs=None`, $K$ from 0 up to `max_pcs` is the one that minimizes the
   held-out squared error of the shrunk predictions on projected held-out unrelateds, weighted by
   $1/(\bar p(1-\bar p))$. $K=0$ is the pooled mean. A projected score sums over every variant,
   so a held-out genotype would otherwise enter its own prediction through its score, a gain of
   about $K/m$ for every added PC whatever the PC captures. The evaluated variants are therefore
   split into 20 contiguous groups, and each group is predicted from held-out scores projected
   without it (rescaled by $1/(1-\sum_{j\in\text{group}}v_{jk}^2)$ per PC, $v$ the unit-norm
   loadings). Given PCs (`pcs=`) are used as they are. In a small closed population the PCs
   capture family structure at every scale, and a large $K$ is then expected; the curve and the
   held-out count are in `diagnostics['cv']` and `diagnostics['cv_info']`.
5. **The covariance stays pooled.** Only the mean is ancestry-specific. $W$ is built from the
   pooled kinship model and applied to $g-\mu_{\ell j}$. This is a deliberate approximation: with
   an ancestry-specific mean the genotype variance is ancestry-specific too.

### A latent parent's ancestry

A latent parent has no genotype, so its score must be predicted. Per PC, a couple's scores
$a_m,a_f$ have mean $\mu$, variance $V$ and correlation $r$, and a child's score is
$a_o=\tfrac12(a_m+a_f)+e$ with $\mathrm{Var}(e)=s^2$ (segregation plus projection noise). With
$u=\tfrac12(1+r)V$, $n$ genotyped children of mean score $\bar a_o$, and the genotyped mate's
score $a_p$ when there is one:
$$\text{no parent genotyped:}\quad \mathbb E[a_{\rm mis}\mid\bar a_o]=\mu+\frac{u}{u+s^2/n}(\bar a_o-\mu),$$
$$\text{one parent genotyped:}\quad \mathbb E[a_{\rm mis}\mid\bar a_o,a_p]=\mu+
  \begin{pmatrix}u & rV\end{pmatrix}
  \begin{pmatrix}u+s^2/n & u\\ u & V\end{pmatrix}^{-1}
  \begin{pmatrix}\bar a_o-\mu\\ a_p-\mu\end{pmatrix}.$$
As $s^2\to0$ these tend to $\bar a_o$ and to $2\bar a_o-a_p$ (the formula snipar uses on
frequencies). With noisy scores the unshrunk $2\bar a_o-a_p$ amplifies the noise about fivefold,
which is why the shrunk form is used. The latent parent's frequency is the model at that score.

$\mu$ and $V$ come from the fit set; $r$ from genotyped couples (clipped to $[-0.5,0.95]$; 0 with
fewer than 10 couples); $s^2$ from the pooled within-sibship variance of full sibs
($\mathrm{Var}(a_{o1}-a_{o2})=2s^2$), else from trios, else, an
implementation-time refinement, from the Mendelian segregation variance of a projected score
under linkage equilibrium, $s^2=1/(2m_{\rm poly})$ ($m_{\rm poly}$ the number of polymorphic
PCA SNPs). With given `pcs=` the scale is unknown and $s^2$ is taken as about 0.

### `af_pc` and `uaf_pc`

`af_pc` and `uaf_pc` are
$$\hat T=\mu_T\qquad\text{and}\qquad \hat T=\mu_T+\tfrac12(g_i-\mu_i)$$
with $\mu_i=2f_i$ the proband's own expected dosage and $\mu_T=2f_{\rm lat}$, where $f_{\rm lat}$ is
the frequency at the ancestry of a latent parent of **the proband alone** (the no-parent model
with $n=1$). Both are strictly lone-proband methods: a genotyped parent's genotype and score are
not used (an implementation-time refinement). So `uaf_pc` $=$ `af_pc` $+\tfrac12(g_i-\mu_i)$, as
`uaf_pop` $=$ `af_pop` $+\tfrac12(g_i-2p)$. Accuracies are those of the pooled covariance.

### Applying the PC mean without an $(n,m)$ matrix

A linear plan stores $\hat T=\mu_T+W(g-\mu)$ with $\mu_{\ell j}=2d_\ell^\top C_j$. Where no frequency
hits a bound,
$$\mu_T-W\mu=(D_m+D_f-2WX)\,C ,$$
with $X$ the design rows $W$ reads and $D_m,D_f$ the targets' parents' designs, a
$t\times(K+1)$ matrix computed once. A block is then that product, $Wg$ with missing calls as 0,
and a sparse correction for the missing entries. Variants where a bound may bind take an exact
path on a block of rows by variants.

## Why the per-SNP gain is small, and where it is not

These numbers are from the design's synthetic checks (its Appendix A, Tables A2 and A3); they were
not re-run here.

- **The per-SNP ceiling is about $F_{ST}$.** An unobserved allele has error variance $p(1-p)$ with the
  pooled frequency and $p(1-p)(1-F_{ST})$ with the true ancestry-specific one. In a two-deme check a
  perfect deme frequency lowers per-SNP MSE by 0.6% at $F=0.005$ (roughly within Europe) and 5% at
  $F=0.05$.
- **Noisy fits can use up that margin** at small sizes: with true scores and $n_{\rm fit}=1{,}000$
  per-SNP MSE is 2.6% above pooled; at $20{,}000$ it is 0.15% above the ceiling. Projected scores
  from only 2,000 SNPs keep it about 1.5% above the ceiling at both sizes. With genome-wide scores
  and large fit sets both noises are likely negligible.
- **The gain is in aggregates.** Ancestry deviations $p_{ij}-p_j$ are correlated across SNPs, so a
  genetic value imputed with pooled frequencies carries an ancestry-correlated error, of mean
  difference $\sum_j\beta_j(p_{1j}-p_{0j})$ between two ancestry groups (SD about
  $\sqrt{2F\,\overline{p(1-p)}}$ over random effects with $\sum\beta_j^2=1$). PC frequencies remove it
  in expectation. So the PC methods should be judged on genetic-value and ancestry-stratified bias,
  not on per-SNP correlation.

## Code

`falconer/fam_impute/methods/freq.py` (`af_pop`, `uaf_pop`), `methods/freq_pc.py` (`af_pc`,
`uaf_pc`), `_freq.py` (`MeanModel.pop`, `.given`), `_pcfreq.py` (`PCMeanModel.fit`,
`_fit_block`, `cond_mean_no_parent`, `cond_mean_one_parent`, `estimate_score_model`,
`latent_scores`, `apply_centered`), `_plan.py` (`parent_moments`).
