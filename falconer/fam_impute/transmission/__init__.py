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
Not yet a fam_impute method: nothing here is registered or changes a default."""
from ._compile import (compile_pedigree, CompiledPedigree, Partition, PairObservation,  # noqa: F401
                       CompatibleSet, Event, KIND_MEIOSIS, KIND_LABEL, KIND_ORIENTATION,
                       KIND_NAMES)
from ._window import couple_window, ShapeCache  # noqa: F401
