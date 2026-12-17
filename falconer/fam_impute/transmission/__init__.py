"""transmission: family imputation from transmission states (design
notes/fam_impute/descent_design.md; the method is named after the transmission states of the
relative-covariance writeup, D-0076).

TM-1, the pedigree compiler (`_compile`, `_window`):
  * `compile_pedigree`: a (sub)pedigree reduced to its tracked two-valued states (meioses,
    label states, orientation bits; design 3.1 and 3.3) -> `CompiledPedigree`, which holds the
    state-to-partition function (`partition`, `pairs`), the lazy enumeration of compatible
    sets (`iter_compatible`, `compatible`, `closure`) and the chain's events (`events`,
    `transitions`).  No rates, priors or map values: stage B (TM-2) supplies the numbers.
  * `couple_window`, `ShapeCache`: a couple's window at a degree cap, compiled once per
    pedigree shape.

TM-2, stage B: the chain over transmission states (design 4.5.2):
  * `SexMaps`, `PiecewiseMap`: female and male maps as functions of the sex-averaged map
    (from popstatgensim genome maps; no rates compiled in); `LabelModel`: label states, origin
    priors and evidence, switch-error maps (presets 'unphased', 'phased', 'origin');
    `resolve_labels`, `SWITCH_PER_CM`: stage B reads segments phased by default (D-0159),
    with the J-3 census's switch rate, and `labels='unphased'` on request.
  * `StateSpace`: the state set behind one interface (packed bits, vectorized consistency
    check, closure from live states, configurations); `LimitExceeded`.  Its search is
    memoized and resumable (`_search`) and its move checks incremental (`_moves`), exactly
    (D-0110: the same states and the same step counts, in algorithm steps).
  * `Track`, `build_track`: a chromosome's intervals from a SegmentIndex (points, or merged
    windows within a tolerance); `RegionMask`, `read_region_mask`: masked regions (design
    `J3_soft_evidence_design.md` section 11), unobserved, crossed as merged windows; calls
    reaching into them follow `MASK_RULES` (default 'piece', D-0164; `mask_calls` on a table).
  * `ChainSpec`, `ChainOptions`, `run_chain` -> `ChainResult`: rooted two-way forward-backward
    with pruning; log Z per chromosome is a complete density, comparable between pedigrees
    unless restarts occurred (reported); `ChainError`.  Impossible intervals are found
    lazily by default (`ChainOptions.probes`).
  * `trace_pedigree`, `trace_window`, `trace_couple` -> `ChromTrace`, `CoupleTrace`: the
    transmission map of a couple at degree cap 3 with fallback to 2 per chromosome (D-0086) or
    per couple, or an over-limit status instead of a fallback.

TM-2b, the chain over copy configurations (`_lumped`, design 4.5.3, D-0106):
  * `run_chain(..., chain='lumped')`: the same chain with the states of each copy
    configuration lumped into one class; `trace_couple` runs it on a chromosome where the
    exact chain reaches a limit, before the fallback to cap 2 (`lumped=True`).  Its log Z is
    not for comparing pedigrees; `trace_pedigree` stays on the exact chain unless asked.

TM-3, stage C: the per-SNP readout (`_readout`; design 4.1, 3.3, 6.2):
  * `read_configs`: configurations with per-SNP weights -> `Readout` (per target the genotype's
    mean and variance; the couple's parental sum, margins and covariance; per proband the four
    parental alleles, transmitted and untransmitted), by variable elimination on the
    founder-allele graph, with phase weights, missing calls and a per-call genotyping-error
    rate (`ERROR_RATE`, D-0076 item 7);
  * `read_chrom`, `chrom_weights`: the same on a `ChromTrace`, site weights interpolated to
    the SNPs;
  * `single_locus_weights`: the single-locus prior as configuration weights (no linkage), the
    readout of spans with no map and, with only the children's IBD, `snipar_lin`'s exact
    Mendelian prior.

J-3, soft evidence for called segments (`_soft`, design `J3_soft_evidence_design.md`):
  * `SoftModel`: the error model of called segments (shifted ends, truncations, false or
    background runs, gaps, missed segments); `ChainOptions(soft=SoftModel(...))` runs the chain on
    edited observations, restarting only where the data contradict the pedigree beyond it.

RDR-IBD (`_carriers`, design `rdr_ibd_design.md` 2.1 to 2.4): the readout of a `ChromTrace`
for the mate pairs of its window:
  * `read_ibd(ct, pairs)` -> (`CarrierMap`, `WindowKinship`): per role (a proband's mother or
    father allele, transmitted or untransmitted to her) the posterior that each genotyped
    haplotype (person, caller index) is its designated carrier, and the uncovered posterior;
    the within-window IBD between members and roles, integrated over the chain's intervals;
  * `pair_targets` (the latent parents of the other mate pairs of a couple's window, to pass as
    `trace_couple(extra_targets=...)`, design 2.4), `couple_pairs` (the mate pairs of a couple's
    trace for `read_ibd`), `CarrierIndex` (lookup by person, index, chromosome, position).

TM-4b, the kinship tilt (`_tilt`, design 4.3 and 11.6, D-0082): genotyped relatives the chain
does not trace enter stage C through a single-locus Gaussian message on the couple's genotypes:
  * `TiltInput` (per couple: tier-3 relatives and their expected kinships, from a pedigree's
    kinship or from posteriors over relationship and side, `kinship_from_degrees`),
    `tier3_relatives`; `kinship_tilt` -> `KinshipTilt`, whose `log_factor` is
    `read_configs(..., parent_tilt=)`.  With nothing traced it is `snipar_rel`'s linear prior.

TM-4, the fam_impute block method `transmission` (`methods/transmission.py`, explainer
`fam_impute/methods/transmission.md`): stage B per couple, stage C per block, the fallbacks and
the outputs of design 6.2.  It changes no default (`best` does not use it yet)."""
from ._compile import (compile_pedigree, CompiledPedigree, Partition, PairObservation,  # noqa: F401
                       CompatibleSet, Event, KIND_MEIOSIS, KIND_LABEL, KIND_ORIENTATION,
                       KIND_LINK, KIND_SIDE, KIND_NAMES, LinkInput)
from ._links import PairLaw, LinkLaw  # noqa: F401,E402
from ._window import couple_window, ShapeCache  # noqa: F401
from ._maps import PiecewiseMap, SexMaps, LabelModel, SWITCH_PER_CM, resolve_labels  # noqa: F401,E402
from ._states import StateSpace, LimitExceeded  # noqa: F401,E402
from ._track import (Track, build_track, POINT, WINDOW, MASKED, RegionMask,  # noqa: F401,E402
                     read_region_mask, mask_calls, MASK_RULES)
from ._chain import (ChainOptions, ChainSpec, ChainResult, ChainError, run_chain,  # noqa: F401,E402
                     prepare_track, Prepared)
from ._trace import (ChromTrace, CoupleTrace, trace_pedigree, trace_window,  # noqa: F401,E402
                     trace_couple, pedigree_cycle_rank, window_complexity,
                     transmission_preset, STATIC_ROUTE_DEFAULTS)
from ._soft import SoftModel  # noqa: F401,E402
from ._readout import (Readout, read_configs, read_chrom, chrom_weights,  # noqa: F401,E402
                       single_locus_weights, parse_config, ERROR_RATE, masked_snps)
from ._carriers import (read_ibd, read_carriers, window_kinship, couple_pairs,  # noqa: F401,E402
                        pair_targets, CarrierMap, WindowKinship, CarrierIndex, MatePair, ROLES)
from ._tilt import (TiltInput, KinshipTilt, kinship_tilt, kinship_from_degrees,  # noqa: F401,E402
                    tier3_relatives, KAPPA_TILT, TILT_MAF_FLOOR)
