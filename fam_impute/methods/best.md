# `best` and `best_proband`: the cascades

`best` works at the **allele level** (decision D-0062, task HB-3): within each SNP, the parental
alleles the genotyped children reveal come from snipar exactly; the alleles they do not reveal
(an IBD2 locus, a one-child family, no usable IBD) come from the next most accurate source,
glaive's relatives-only prediction; with no genotyped relative, from allele frequencies (pooled;
PC-aware only once validated, D-0058). `snipar_rel` does exactly this, jointly, through one
posterior ([snipar_rel.md](snipar_rel.md)). So `best` is

```
observed, snipar_rel, glaive, lin_FS, lin_eq2, lin_eq3, lin_eq4, uaf_pc, uaf_pop, af_pc, af_pop
```

and the earlier proband-level cascade (h2est's `best`, with glaive in place of h2est's Gaussian
step) is kept as **`best_proband`** for comparison until the HB-4 benchmark:

```
observed, snipar, glaive, lin_FS, lin_eq2, lin_eq3, lin_eq4, uaf_pc, uaf_pop, af_pc, af_pop
```

Any list of keys passed as `method=[...]` is a cascade too; `register_cascade` names one.

**The default (D-0112).** `best` is the default of `fam_impute.impute` (`method='best'`; it was
`'observed'` until D-0112) and of the `falconer fam-impute` command. Its imputing slot for
sibships and one-parent families is `snipar_rel` with `prior='auto'`, which is the exact
Mendelian prior on every pedigree (`from_pedigree`, `from_parents`, `from_table`, `from_pairs`)
and the linear prior on moment tables and ensembles, where the Mendelian one is not defined. The
transmission method is to take this slot once its readout (TM-3) is built and wins the benchmark.
`best` keeps the pooled frequency for `snipar_rel` and glaive; their PC-mean forms
(`snipar_rel:mean=pc`, `glaive:mean=pc`) are opt-in.

**What it assumes.** Nothing of its own: each proband's estimate carries the assumptions of the
method that served it, and `source` says which.

## What changed with the allele-level `best`

| | `best_proband` | `best` |
|---|---|---|
| sibships and one-parent families (with IBD) | snipar: unrevealed alleles at the frequency | snipar_rel: unrevealed alleles from the relatives' prior (the exact Mendelian prior when a pedigree is given, the linear (Gaussian) message for moment tables and ensembles), given the revealed ones |
| SNPs without IBD information | NaN in snipar, filled by glaive (`snipar+glaive`) | snipar_rel's backup: the exact single-locus posterior given the children and the relatives |
| a proband's estimator | snipar, or snipar and glaive mixed SNP by SNP | one estimator and one posterior variance per covered couple |
| couples without genotyped relatives | snipar | the same values (snipar_rel equals snipar with backup there) |

Lone children with no genotyped parent stay with glaive in both (the Gaussian prior gains
nothing over glaive for them; design 6.2).

## How a proband is assigned

- **Coverage is decided once, from the graph alone** (`covers()`, the coverage tokens of
  [overview.md](overview.md)), before any genotype is read. `source` records the method with its
  weights mode (`lin_eq2[blup]`); a proband nothing covers is NaN with `source == ''`.
- **snipar_rel covers what snipar covers**: a one-parent family, and two or more genotyped sibs
  with no genotyped parent when the run gives IBD (`ibd=` segments or `'infer'`). Without IBD, a
  family with several genotyped children goes to glaive.
- **One-parent families keep the observed parent.** snipar_rel returns the genotyped parent's
  call plus the missing parent's posterior mean; where it does not cover the family (a sibship
  without IBD), glaive's BLUP conditions on the genotyped parent exactly. Either way the parent's
  `parent_status` is 0.
- **A block method's NaN SNPs are filled per SNP by the next covering method.** With snipar_rel's
  backup on this happens only at a Mendelian-inconsistent cell; in `best_proband` it is every
  SNP where snipar has no IBD information. Such a proband mixes two estimators: its `source`
  reads `snipar_rel+glaive` (or `snipar+glaive`); its `pcov` averages the two posterior variances
  over the SNPs (the block method's where it imputed, the fallback's where it filled;
  [snipar.md](snipar.md), "Posterior variance"), and its `tau2`, `theta` and `theta_perp` follow
  from that average. The number of filled cells is `diagnostics['cascade_fill']`.
- **snipar_rel's defaults** (user decisions after HB-4): $\kappa=0.7$ (calibrated, accuracy flat
  against 0.8) and `missing='fill'` (relatives' missing calls are the mean, as in glaive; same
  accuracy and calibration as `'exact'`, 25-85% faster). Both stay options.
- **snipar_rel and snipar need the fork.** Without `snipar.imputation.arrays` installed, the
  cascade skips them with a note.

## Accuracies on one scale

Every target of `best` reports `tau2` (the posterior variance of the mean parent, $\sigma^2$
units), `theta` $=1-\tau^2/\mathrm{Var}(T)$ and `theta_perp` $=1-\tau^2/\tau^2_{\rm self}$
(information beyond the proband's own genotype), whatever method served it: closed form for the
linear methods, the SNP average of the per-cell posterior variance for snipar_rel (and snipar).
`theta_perp` near 0 means the imputation knows little about the parents beyond what the proband's
genotype already says (the frequency-only fallbacks); this is the per-proband measure the RDR
information rule reads: RDR leaves out probands below 0.02 by default ([rdr.md](rdr.md)).

## The mean model inside `best`

- snipar_rel, glaive and `lin_*` run on the **population mean**, a settled choice until the
  structured benchmark says otherwise. `best_proband`'s snipar uses the pooled frequency with
  backup off (D-0048 5).
- The PC mean is built **only when the run asks for it** (`pcs=` or `mean='pc'`). Then `uaf_pc` and
  `af_pc` serve the lone probands with ancestry-specific means, and every member without the `pcs`
  token reads the pooled frequency of the same PC model. Without it, `uaf_pc` and `af_pc` are
  skipped and `uaf_pop`/`af_pop` serve the lone probands. (Implementation-time refinements of the
  design.)

## Entries that rarely fire

- **`lin_*` after glaive.** glaive covers every proband with a genotyped relative within degree 3,
  which includes everything BLUP `lin_*` would cover, so those entries never fire when glaive is
  present. They are kept for runs without glaive: a pair table with no usable pedigree, or a
  cascade configured without it.
- **`uaf_pop` after glaive** serves lone probands; its estimate is the same lone-proband BLUP glaive
  would give ([frequency.md](frequency.md)).

## Code

`falconer/fam_impute/methods/best.py` (`BEST`, `BEST_PROBAND`, `register_cascade(...,
pcs_on_request=True)`); `_registry.py` (`Cascade`, `register_cascade`, coverage tokens);
`_engine.py` (cascade selection, the per-SNP fill, `_block_accuracy`). Tests:
`tests/api/test_fam_impute_best.py` (`best_proband`), `tests/api/test_fam_impute_snipar_rel.py`
(`best`).
