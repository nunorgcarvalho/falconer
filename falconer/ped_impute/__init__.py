"""pedImpute: relationship types and pedigrees from pair evidence (design:
notes/fam_impute/pedImpute_design.md).

So far: `types` (relationship types, degree, kinship, reversal), `schema` (the tables and
their validation), `slots` (pedigree hypotheses as slot partitions; pair types and kinship
read from them) and `result` (the result records; `FamilyStructure.from_pedigree`).
`infer`, the public entry point, comes with the inference layers."""
from . import types, schema, slots, result  # noqa: F401
from .result import PedImputeResult, FamilyStructure  # noqa: F401
