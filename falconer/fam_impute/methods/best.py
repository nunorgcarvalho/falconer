"""`best`: the allele-level cascade (decision D-0062; task HB-3), and `best_proband`, the earlier
proband-level cascade of design 5.8 (task FI-8, h2est's order), kept for comparison until the
HB-4 benchmark.

    best          observed, snipar_rel, glaive, lin_FS, lin_eq2, lin_eq3, lin_eq4, uaf_pc,
                  uaf_pop, af_pc, af_pop
    best_proband  observed, snipar, glaive, lin_FS, lin_eq2, lin_eq3, lin_eq4, uaf_pc,
                  uaf_pop, af_pc, af_pop

`best` is the default method of `impute` (D-0112).  Each proband takes the first method that
covers it; `source` records the method with its weights mode.  What makes `best` allele-level is `snipar_rel` (methods/snipar_rel.py): within
each SNP, the parental alleles the genotyped children reveal come from snipar's likelihood
exactly, the ones they do not reveal (an IBD2 locus, a one-child family, no usable IBD) from the
relatives' prior (glaive's relatives-only prediction), and with no genotyped relative from the
allele frequency, all through one posterior.  Its backup is on, so a covered proband has one
estimator and one posterior variance at every SNP.  Rules that make it a cascade and not just a
list:

* **The mean model (D-0115).**  Without PCs, snipar_rel, glaive and the `lin_*` methods use the
  population mean, `uaf_pc` and `af_pc` are skipped and `uaf_pop` / `af_pop` serve the lone
  probands.  When the run has a PC mean (`pcs=`, `mean='pc'` or a `MeanModel.pc`; never fitted
  unless asked for), `best` runs its PC form `BEST_PC_FORM`: snipar_rel, glaive and every
  `lin_*` on the PC mean (`:mean=pc`), uaf_pc for the lone probands (`Cascade.for_mean`;
  not on a FamilyEnsemble, where the PC forms are undefined).  `best:mean=pop` opts out (the
  population-mean members, reading the pooled frequency of the same PC model,
  `PCMeanModel.pooled`); `best:mean=pc` asks for the PC form and the PC mean.
  `best_proband`'s snipar uses the pooled frequency with backup off (D-0048 5) and has no PC
  form.
* **Coverage.**  snipar_rel covers what snipar covers: a one-parent family, and two or more
  genotyped sibs with no genotyped parent when the run gives IBD.  glaive serves the rest with a
  genotyped relative, lone children with no genotyped parent included.
* **One-parent families keep the observed parent.**  snipar_rel returns the genotyped parent's
  call plus the missing parent's posterior mean; where it does not cover the family (a sibship
  without IBD) glaive's BLUP conditions on the genotyped parent exactly.
* **A block method's NaN SNPs are filled per SNP by the next covering method** (typically
  glaive), so the parental sum is complete for RDR.  With snipar_rel's backup on that happens
  only at a Mendelian-inconsistent cell; in `best_proband` it is every SNP without IBD.  A
  proband with any filled SNP mixes two estimators: its `source` reads `snipar_rel+glaive` (or
  `snipar+glaive`), and its pcov, tau2, theta and theta_perp come from the SNP average of the
  two methods' posterior variances.  The count of filled SNP cells is in
  `result.diagnostics['cascade_fill']`.
* **The `lin_*` entries after glaive** never fire when glaive covers everything they would
  (glaive's BLUP covers every proband with a genotyped relative within degree 3).  They are
  here for runs without glaive (a pair table with no usable pedigree, or a cascade configured
  without it).
* **snipar_rel and snipar need the fork** (`snipar.imputation.arrays`); when it is not
  installed the cascade skips them with a note.
"""
from .._registry import register_cascade

BEST = ['observed', 'snipar_rel', 'glaive', 'lin_FS', 'lin_eq2', 'lin_eq3', 'lin_eq4', 'uaf_pc',
        'uaf_pop', 'af_pc', 'af_pop']
BEST_PROBAND = ['observed', 'snipar', 'glaive', 'lin_FS', 'lin_eq2', 'lin_eq3', 'lin_eq4',
                'uaf_pc', 'uaf_pop', 'af_pc', 'af_pop']

# the PC form of `best` (D-0115): every relatives-based member on the PC mean; the run uses it
# when it has a PC mean (`Cascade.for_mean`), `best:mean=pop` opts out
BEST_PC_FORM = ['observed', 'snipar_rel:mean=pc', 'glaive:mean=pc', 'lin_FS:mean=pc',
                'lin_eq2:mean=pc', 'lin_eq3:mean=pc', 'lin_eq4:mean=pc', 'uaf_pc', 'uaf_pop',
                'af_pc', 'af_pop']

register_cascade('best', BEST, pcs_on_request=True, pc_keys=BEST_PC_FORM)
register_cascade('best_proband', BEST_PROBAND, pcs_on_request=True)
