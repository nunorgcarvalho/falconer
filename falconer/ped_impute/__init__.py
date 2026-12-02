"""pedImpute: relationship types and pedigrees from pair evidence (design:
notes/fam_impute/pedImpute_design.md).

So far: `types` (relationship types, degree, kinship, reversal), `schema` (the tables and
their validation) and `result` (the result records).  `infer`, the public entry point, comes
with the inference layers."""
from . import types, schema, result  # noqa: F401
from .result import PedImputeResult, FamilyStructure  # noqa: F401
