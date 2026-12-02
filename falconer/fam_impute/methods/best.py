"""`best`: the cascade of design 5.8 (task FI-8), h2est's order.

    observed, snipar, glaive, lin_FS, lin_eq2, lin_eq3, lin_eq4, uaf_pc, uaf_pop, af_pc, af_pop

Each proband takes the first method that covers it; `source` records the method with its
weights mode.  Rules that make it a cascade and not just a list:

* **Population mean for the relatives-based methods.**  glaive and the `lin_*` methods use the
  population mean (decision D-0048 3: glaive on the population mean until the structured
  benchmark says otherwise); `snipar` uses the pooled frequency with backup off (D-0048 5).
  The PC mean enters only through `uaf_pc` and `af_pc`, the lone-proband fallbacks, and only
  when the run asks for it (`pcs=` or `mean='pc'`): without it those two are skipped and
  `uaf_pop` / `af_pop` serve the lone probands.  With the PC mean present, the population-mean
  methods read the pooled frequency of the same model (`PCMeanModel.pooled`).
* **One-parent families keep the observed parent.**  snipar returns the genotyped parent's
  call plus the missing parent's expected genotype; where snipar does not cover the family
  (a sibship without IBD) glaive's BLUP conditions on the genotyped parent exactly, so the
  other parent is imputed by the first covering of the two.
* **snipar's NaN SNPs are filled per SNP by the next covering method** (typically glaive), so
  the parental sum is complete for RDR.  A proband with any filled SNP mixes two estimators:
  its `source` reads `snipar+glaive`, its theta is NaN, and its pcov is the SNP average of
  the two methods' posterior variances.  The count of filled
  SNP cells is in `result.diagnostics['cascade_fill']`.
* **The `lin_*` entries after glaive** never fire when glaive covers everything they would
  (glaive's BLUP covers every proband with a genotyped relative within degree 3).  They are
  here for runs without glaive (a pair table with no usable pedigree, or `best` configured
  without it).
* **snipar needs the fork** (`snipar.imputation.arrays`); when it is not installed `best`
  skips snipar with a note.
"""
from .._registry import register_cascade

BEST = ['observed', 'snipar', 'glaive', 'lin_FS', 'lin_eq2', 'lin_eq3', 'lin_eq4', 'uaf_pc',
        'uaf_pop', 'af_pc', 'af_pop']

register_cascade('best', BEST, pcs_on_request=True)
