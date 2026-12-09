# `best` and `best_proband`: the cascades

`best` works at the **allele level** (decision D-0062, task HB-3): within each SNP, the parental
alleles the genotyped children reveal come from snipar exactly; the alleles they do not reveal
(an IBD2 locus, a one-child family, no usable IBD) come from the next most accurate source,
glaive's relatives-only prediction; with no genotyped relative, from allele frequencies. When
the run has PCs every one of these sources is ancestry-specific (D-0115, "PCs given" below). `snipar_rel` does exactly this, jointly, through one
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
When the run has PCs, `best` is its PC form (D-0115, next section).

## PCs given: the PC form (D-0115)

**What "PCs given" means.** The run has a PC mean: `impute(..., pcs=scores)` (one row per
genotype row; the engine builds the PC mean from them), `mean='pc'` (the engine computes PCs
itself, because it was asked to), or `mean=MeanModel.pc(...)`. On the command line,
`falconer fam-impute --pcs pcs.txt` or `--mean pc`. Without any of these no PCs are fitted and
`best` is the population-mean list above, exactly as before D-0115.

**The PC form.** With PCs given, `best` runs

```
observed, snipar_rel:mean=pc, glaive:mean=pc, lin_FS:mean=pc, lin_eq2:mean=pc, lin_eq3:mean=pc,
lin_eq4:mean=pc, uaf_pc, uaf_pop, af_pc, af_pop
```

so every estimate centers at an ancestry-specific mean: snipar_rel at each person's PC-mean
frequency, its Mendelian prior's latent founders at their descendants' ancestry
([snipar_rel.md](snipar_rel.md)); glaive and `lin_*` with their pooled-kinship weights applied to
genotypes centered at the PC mean ([frequency.md](frequency.md)); the lone probands at `uaf_pc`.
Sources read `snipar_rel[pc]`, `glaive[pc]`, `lin_eq4[blup,pc]`, and
`result.options['cascade_mean']` is `'pc'` (`'pop'` for the population-mean form).

**Why.** Pooled frequencies leave an error in the imputed parents along the ancestry axis, and
RDR's both-set fit then puts part of an ancestry-linked environment into the direct PC effect
(+0.04 to +0.14 in the benches); the PC form removes that leak at no imputation-accuracy cost
(D-0111, D-0115; "Measured" below).

**Opt-out and opt-in.** `method='best:mean=pop'` (`--method best:mean=pop`) keeps the
population-mean members under a PC mean (the PC mean then serves only `uaf_pc` and `af_pc`,
the behavior before D-0115). `best:mean=pc` asks for the PC form and makes the engine build the
PC mean if the run has none; with given frequencies (`freq=`, `mean='given'` or `'pop'`) it is an
error. `best:mean=auto` is the default.

**Not on ensembles.** The PC forms of glaive and snipar_rel are not defined on a
`FamilyEnsemble`; there `best` keeps its population-mean members, with a log note.

`best_proband` has no PC form.

**Measured** (`fam_impute/bench/pc_error_check.py --by-source`, 8000 probands, 50 phenotype
draws, RDR with no parental-PC correction; leak = the ancestry-linked environment that reaches
the direct PC effect, P1 - P0 and P3 - P2, truth 0; err = per-SNP error of the imputed mean parent,
$\sigma^2$ units; SD = SD of the direct PC effect over draws):

| cell | `best` (no PCs) leak | PC form leak | PC form err (no PCs) | SD no PCs / PC form |
|---|---|---|---|---|
| bn05 | +0.047 / +0.144 | +0.000 / -0.005 | 0.1094 (0.1106) | 0.095 / 0.46 |
| bn05, sparse pedigree | +0.049 / +0.147 | +0.001 / -0.013 | 0.1868 (0.1919) | 0.087 / 1.8 |
| mig05 | +0.000 / -0.002 | +0.000 / -0.006 | 0.1119 (0.1118) | 0.013 / 0.014 |
| mig05, 10 chromosomes | +0.007 / +0.043 | +0.000 / -0.003 | 0.1116 (0.1118) | 0.015 / 0.011 |

Per-SNP calibration (realized over reported error) is 0.98-1.00 everywhere. The `lin_*` slots
matter even though they serve a few probands (4-15 of 8000): on the pooled mean their imputed
parents sit far off along the ancestry axis, and they carried the whole leak left in a cascade
with only snipar_rel and glaive on the PC mean (+0.025 / +0.095 in the sparse pedigree). The
price of the PC form is noise in the direct PC effect where little identifies it (the sparse
pedigree: mostly lone children imputed by glaive), and there an expected offset of about -0.05 in
the direct variance (+0.05 non-direct), which glaive on the PC mean shows alone too.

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

- Without PCs, snipar_rel, glaive and `lin_*` run on the **population mean**; `uaf_pc` and `af_pc`
  are skipped and `uaf_pop`/`af_pop` serve the lone probands.
- The PC mean is built **only when the run asks for it** (`pcs=`, `mean='pc'`, a `MeanModel.pc`,
  or `best:mean=pc`). Then `best` runs its PC form (above). In a cascade under a PC mean, every
  member without the `pcs` token (in `best:mean=pop`, all but `uaf_pc` and `af_pc`) reads the
  pooled frequency of the same PC model.
- `best_proband`'s snipar uses the pooled frequency with backup off (D-0048 5).

## Entries that rarely fire

- **`lin_*` after glaive.** glaive covers every proband with a genotyped relative within degree 3,
  which includes everything BLUP `lin_*` would cover, so those entries never fire when glaive is
  present. They are kept for runs without glaive: a pair table with no usable pedigree, or a
  cascade configured without it.
- **`uaf_pop` after glaive** serves lone probands; its estimate is the same lone-proband BLUP glaive
  would give ([frequency.md](frequency.md)).

## Code

`falconer/fam_impute/methods/best.py` (`BEST`, `BEST_PC_FORM`, `BEST_PROBAND`,
`register_cascade(..., pcs_on_request=True, pc_keys=...)`); `_registry.py` (`Cascade.for_mean`,
the switch to the PC form); `_registry.py` (`Cascade`, `register_cascade`, coverage tokens);
`_engine.py` (cascade selection, the per-SNP fill, `_block_accuracy`). Tests:
`tests/api/test_fam_impute_best.py` (`best_proband`), `tests/api/test_fam_impute_snipar_rel.py`
(`best`, its PC form and the opt-out).
