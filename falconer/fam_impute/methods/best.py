"""`best`: transmission first, then the allele-level cascade (decisions D-0167, D-0062; tasks
HB-3, TM-5), and `best_proband`, the earlier proband-level cascade of design 5.8 (task FI-8,
h2est's order), kept for comparison.

    best          observed, transmission, snipar_rel, glaive, lin_FS, lin_eq2, lin_eq3, lin_eq4,
                  uaf_pc, uaf_pop, af_pc, af_pop
    best_proband  observed, snipar, glaive, lin_FS, lin_eq2, lin_eq3, lin_eq4, uaf_pc,
                  uaf_pop, af_pc, af_pop

`best` is the default method of `impute`.  Each proband takes the first method that covers it;
`source` records the method (with its weights mode).

**Transmission first (D-0167).**  Whenever the run has a pedigree and haplotype IBD segments in
cM with a genetic map (`ibd=` a segment table or `SegmentIndex`, `chrom=`, `cm=`), every proband
with both parents in the pedigree, at least one of them latent, and a genotyped relative takes
`transmission` (methods/transmission.py, explainer transmission.md): it is the relatives-based
method of record, snipar's and snipar_rel's configurations included.  It runs with its own
defaults: the phased reading of the segments (D-0159), and the kinship tilt of the relatives
outside its window off for now, on once the rare-SNP fix lands (D-0168; `best:tilt=true` turns
it on), with tempering kappa 1 (D-0165).  The cascade after it is fallback only:

* **No pedigree or no segments.**  The run lacks IBD, gives snipar's IBD states in bp or
  `ibd='infer'`, has no `cm=`, gives segments without haplotype indices (the phased reading needs
  them), or the pedigree is a FamilyEnsemble: transmission is skipped (`Method.unavailable`, a
  note in `messages`, the reason in `diagnostics['cascade_skipped']`) and the cascade below runs
  as before.  A proband whose parents are not in the pedigree (a pair table) is not covered.
* **Lone children with no genotyped relative** go to uaf_pc / uaf_pop
  (`transmission:require_relative=true`, the member key of `best`).
* **Stage-B cap fallbacks** stay inside transmission (its exact chain, then the lumped chain,
  then the cap `fallback_degree`, then the single-locus readout, which is snipar_rel with the
  exact Mendelian prior, then snipar on the nuclear family); the cells none of them reads are
  filled per SNP by the next covering method (glaive; snipar_rel when the run's IBD is states),
  and `source` reads 'transmission+glaive' for those probands.

The two transmission options pass through: `best:tilt=true` and `best:tilt_kappa=0.5` set them on
the transmission member (`register_cascade(..., passthrough=...)`); their defaults are the
method's.  They combine with `mean=` (`'best:mean=pop,tilt=true'`).

**Provenance.**  `result.source` names the method of each proband ('observed',
'transmission', 'transmission+glaive', 'snipar_rel', 'uaf_pop', ...) and
`result.diagnostics['n_probands']` counts them.  For the transmission probands
`result.transmission['path']` (one entry per proband of the result, '' for the others) says
which part of transmission read their cells ('chain', 'fallback', 'chain+fallback'), and
`result.transmission['targets']` is the per-couple table behind it (chromosomes traced, lumped,
at the fallback cap, without a map; SNP cells from the chain, from each single-locus readout,
left NaN).  `diagnostics['cascade_skipped']` gives each member the run skipped and why.

The rules of the cascade after transmission (it serves the whole run when transmission is
skipped):

* **The mean model (D-0115).**  Without PCs, snipar_rel, glaive and the `lin_*` methods use the
  population mean, `uaf_pc` and `af_pc` are skipped and `uaf_pop` / `af_pop` serve the lone
  probands.  When the run has a PC mean (`pcs=`, `mean='pc'` or a `MeanModel.pc`; never fitted
  unless asked for), `best` runs its PC form `BEST_PC_FORM`: snipar_rel, glaive and every
  `lin_*` on the PC mean (`:mean=pc`), uaf_pc for the lone probands (`Cascade.for_mean`;
  not on a FamilyEnsemble, where the PC forms are undefined).  Transmission reads pooled
  frequencies in both forms (`PCMeanModel.pooled`).  `best:mean=pop` opts out (the
  population-mean members, reading the pooled frequency of the same PC model);
  `best:mean=pc` asks for the PC form and the PC mean.  `best_proband`'s snipar uses the pooled
  frequency with backup off (D-0048 5) and has no PC form.
* **snipar_rel** (methods/snipar_rel.py) covers what snipar covers: a one-parent family, and two
  or more genotyped sibs with no genotyped parent when the run gives IBD states.  Within each SNP
  the parental alleles the genotyped children reveal come from snipar's likelihood exactly, the
  ones they do not reveal from the relatives' prior (glaive's relatives-only prediction), and
  with no genotyped relative from the allele frequency, all through one posterior.  It reads IBD
  states in bp only: with segments in cM it is skipped.
* **glaive** serves the rest with a genotyped relative, lone children with no genotyped parent
  included.  One-parent families keep the observed parent: snipar_rel returns the genotyped
  parent's call plus the missing parent's posterior mean, and glaive's BLUP conditions on the
  genotyped parent exactly.
* **A block method's NaN SNPs are filled per SNP by the next covering method**, so the parental
  sum is complete for RDR.  A proband with any filled SNP mixes two estimators: its `source`
  reads 'transmission+glaive' (or 'snipar_rel+glaive', 'snipar+glaive'), and its pcov, tau2,
  theta and theta_perp come from the SNP average of the two methods' posterior variances.  The
  count of filled SNP cells is in `result.diagnostics['cascade_fill']`.
* **The `lin_*` entries after glaive** never fire when glaive covers everything they would
  (glaive's BLUP covers every proband with a genotyped relative within degree 3).  They are
  here for runs without glaive (a pair table with no usable pedigree, or a cascade configured
  without it).
* **snipar_rel and snipar need the fork** (`snipar.imputation.arrays`); when it is not
  installed the cascade skips them with a note.
"""
from .._registry import register_cascade

# the transmission member of `best` (D-0167): lone children with no genotyped relative are left
# to the frequency methods
TRANSMISSION = 'transmission:require_relative=true'

BEST = ['observed', TRANSMISSION, 'snipar_rel', 'glaive', 'lin_FS', 'lin_eq2', 'lin_eq3',
        'lin_eq4', 'uaf_pc', 'uaf_pop', 'af_pc', 'af_pop']
BEST_PROBAND = ['observed', 'snipar', 'glaive', 'lin_FS', 'lin_eq2', 'lin_eq3', 'lin_eq4',
                'uaf_pc', 'uaf_pop', 'af_pc', 'af_pop']

# the PC form of `best` (D-0115): every relatives-based member of the fallback cascade on the PC
# mean; the run uses it when it has a PC mean (`Cascade.for_mean`), `best:mean=pop` opts out.
# Transmission reads pooled frequencies in both forms
BEST_PC_FORM = ['observed', TRANSMISSION, 'snipar_rel:mean=pc', 'glaive:mean=pc',
                'lin_FS:mean=pc', 'lin_eq2:mean=pc', 'lin_eq3:mean=pc', 'lin_eq4:mean=pc',
                'uaf_pc', 'uaf_pop', 'af_pc', 'af_pop']

# options of `best` handed to its transmission member (D-0167); defaults are the method's
BEST_PASSTHROUGH = {'tilt': 'transmission', 'tilt_kappa': 'transmission'}

register_cascade('best', BEST, pcs_on_request=True, pc_keys=BEST_PC_FORM,
                 passthrough=BEST_PASSTHROUGH)
register_cascade('best_proband', BEST_PROBAND, pcs_on_request=True)
