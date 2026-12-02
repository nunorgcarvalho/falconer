# `best`: the cascade

`best` gives each proband the first method, in a fixed order, that covers it. It reproduces
h2est's `best`, with glaive in place of h2est's Gaussian step:

```
observed, snipar, glaive, lin_FS, lin_eq2, lin_eq3, lin_eq4, uaf_pc, uaf_pop, af_pc, af_pop
```

Any list of keys passed as `method=[...]` is a cascade too; `register_cascade` names one.

**What it assumes.** Nothing of its own: each proband's estimate carries the assumptions of the
method that served it, and `source` says which. Accuracies are therefore not comparable across
probands without reading `source`.

## How a proband is assigned

- **Coverage is decided once, from the graph alone** (`covers()`, the coverage tokens of
  [overview.md](overview.md)), before any genotype is read. `source` records the method with its
  weights mode (`lin_eq2[blup]`); a proband nothing covers is NaN with `source == ''`.
- **One-parent families keep the observed parent.** snipar returns the genotyped parent's call
  plus the missing parent's expected genotype; where snipar does not cover the family (a sibship
  without IBD), glaive's BLUP conditions on the genotyped parent exactly. Either way the parent's
  `parent_status` is 0.
- **snipar's NaN SNPs are filled per SNP by the next covering method.** Without backup snipar
  leaves SNPs NaN where IBD is uninformative. The cascade fills those cells from the next method
  that covers the proband (typically glaive), so `par_sum` is complete for RDR. Such a proband mixes
  two estimators: its `source` reads `snipar+glaive` and its `theta` is NaN; its `pcov` averages
  the two posterior variances over the SNPs (snipar's where snipar imputed, the fallback's where
  it filled; [snipar.md](snipar.md), "Posterior variance"). The number
  of filled cells is `diagnostics['cascade_fill']`.
- **snipar needs the fork.** Without `snipar.imputation.arrays` installed, `best` skips snipar with
  a note.

## The mean model inside `best`

- glaive and `lin_*` run on the **population mean**, a settled choice until the structured
  benchmark says otherwise, and snipar on the pooled frequency with backup off.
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

Whether snipar should come before glaive is not settled: the benchmark reports it per
configuration.

## Code

`falconer/fam_impute/methods/best.py` (`BEST`, `register_cascade('best', ..., pcs_on_request=True)`);
`_registry.py` (`Cascade`, `register_cascade`, coverage tokens); `_engine.py` (cascade selection
and the per-SNP fill). Tests: `tests/api/test_fam_impute_best.py`.
