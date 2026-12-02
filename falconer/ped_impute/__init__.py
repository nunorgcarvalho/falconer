"""pedImpute: relationship types and pedigrees from pair evidence (design:
notes/fam_impute/pedImpute_design.md).

So far: `types` (relationship types, degree, kinship, reversal), `schema` (the tables and
their validation), `slots` (pedigree hypotheses as slot partitions; pair types and kinship
read from them), `result` (the result records; `FamilyStructure.from_pedigree`), `library`
(the likelihood library), and layer 1: `priors` (defaults with sources, the counts N_R),
`ages` (the birth-year model, pair form), `pairs` (pair posteriors, `infer_pairs`) and
`learn` (the EM over the sample's own parameters); layer 2 `skeleton`, layer 3 `search`, and
`outputs` (the result and the fam_impute hand-over built from the layers).  `infer`, the public
entry point, comes later."""
from . import types, schema, slots, result, priors, ages, pairs, learn  # noqa: F401
from . import skeleton, search, outputs  # noqa: F401
from .result import PedImputeResult, FamilyStructure  # noqa: F401
