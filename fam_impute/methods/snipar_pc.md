# `snipar_pc`: snipar on PC-aware frequencies, and the PC mean

Notation as in [overview.md](overview.md). The PC frequency model itself is in
[frequency.md](frequency.md#the-pc-mean-model); the snipar model in [snipar.md](snipar.md).

`snipar_pc` is snipar's core fed with ancestry-specific frequencies from the PC mean model, with
the backup imputation on. It replaces an earlier `snipar_PC` in h2est that "did not work". This
page says where frequencies enter snipar, why the earlier version likely failed, what is built
now, and how to tell whether it works.

**What it assumes.** As snipar, with each person's frequency taken from the shrunk PC
regression, and a latent parent's from the shrunk ancestry model. The PC mean model assumes
ancestry is captured by a few PCs and enters the mean linearly.

## Where frequencies enter snipar

snipar already takes per-individual frequencies. In its core they enter only through unobserved
parental alleles and the backup prior:

- **IBD1** in a sib pair: one unobserved parental allele, contributing $f/2$ to $T$;
- **IBD2**, or a lone child: two unobserved alleles, contributing $f$;
- **IBD0**: nothing;
- **no IBD information at a SNP**: NaN, or with backup the posterior under HWE($f$);
- **one genotyped parent**: the missing parent's frequency is
  $f_{\rm mis}=\mathrm{clip}(2\bar f_o-f_p)$, with $\bar f_o$ the children's mean and $f_p$ the parent's.

The family's $f$ is the mean of its genotyped children's frequencies.

## Why the earlier version likely failed

The evidence is the design's synthetic checks (its Appendix A, Tables A2 and A3), summarized in
[frequency.md](frequency.md#why-the-per-snp-gain-is-small-and-where-it-is-not).

1. **The per-SNP ceiling is tiny**: about $F_{ST}$ of an unobserved allele's error variance (0.6% of
   MSE at $F=0.005$, 5% at $F=0.05$, from a perfect deme frequency). Supported.
2. **Noisy fitted frequencies can exceed that ceiling** with few fit individuals or scores from few
   SNPs. Unverified at realistic sizes, where both noises look negligible.
3. **The gain is in aggregates, and it was likely measured per SNP.** Pooled frequencies leave an
   ancestry-correlated error in imputed genetic values; PC frequencies remove it in expectation.
   Supported by the checks; this is the main reason to keep the method.
4. **snipar's `estimate_f` codes missing calls as 0**, biasing every frequency down and letting PCs
   pick up batch or ancestry-related missingness. A fact of the code.
5. **The one-parent formula $2\bar f_o-f_p$ amplifies score noise.** Its coefficient noise is about
   that of one person, but the noise in the scores (segregation and projection) is amplified about
   fivefold at $2\bar a_o-a_p$. It also assumes the children's ancestry is exactly the parents' mean.
6. **Leakage**: PCs computed in a sample with many relatives can load on families. snipar's
   `--pcs` path does not prevent it.

## The formulation

- **Frequencies** come from the PC mean model: PCs on unrelated people, projected onto everyone;
  OLS fits with missing calls never counted as 0; per-variant shrinkage and bounds
  ([frequency.md](frequency.md#the-pc-mean-model)). Each genotyped row gets its own $f_i$.
- **One-parent families**: the missing parent's frequency is the model evaluated at the latent
  mate's **shrunk** ancestry score (the one-parent formula of
  [frequency.md](frequency.md#a-latent-parents-ancestry)). It reaches the core through the fork's
  `mate_freqs` argument (indexed by the genotyped parent's row), which replaces
  $\mathrm{clip}(2\bar f_o-f_p)$.
- **No-parent families**: the children's frequencies are replaced by the latent parents'
  $\tfrac12(f_m+f_f)$ at their shrunk scores (the no-parent formula), so the core's family mean is that
  value (an implementation-time refinement).
- **Backup on** (`use_backup=True`; `snipar_pc:backup=false` turns it off): SNPs without IBD
  information get the HWE($f$) posterior instead of NaN.
- **The covariance stays pooled**, as everywhere under the PC mean.

With a PC model of $K=0$ (pooled frequencies) and backup off, `snipar_pc` equals `snipar` up to float
rounding (a test).

## How it is judged

On structured simulations ($F$ of 0.005 and 0.05, and admixture if the simulator supports it),
against `snipar`:

- judged on **genetic-value and ancestry-stratified bias**, and on downstream RDR and direct-effect
  bias; per-SNP accuracy is reported but not used to judge;
- it works if the ancestry-correlated genetic-value bias of `snipar` is gone, with per-SNP
  accuracy neutral in a homogeneous population and slightly better under strong structure. If even
  the aggregate bias does not improve, this page will say so.

## Code

`falconer/fam_impute/methods/snipar.py` (`SniparPC.prepare`, `SniparPC._freq_arrays`);
`_pcfreq.py` (`PCMeanModel.freq_block`, `node_design`, `mate_design`, `latent_scores`).
