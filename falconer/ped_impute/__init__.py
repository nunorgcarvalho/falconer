"""pedImpute: relationship types and pedigrees from pair evidence (design:
notes/fam_impute/pedImpute_design.md).

So far: `types` (relationship types, degree, kinship, reversal), `schema` (the tables and
their validation), `slots` (pedigree hypotheses as slot partitions; pair types and kinship
read from them), `result` (the result records; `FamilyStructure.from_pedigree`), `library`
(the likelihood library), and layer 1: `priors` (defaults with sources, the counts N_R),
`ages` (the birth-year model, pair form), `pairs` (pair posteriors, `infer_pairs`) and
`learn` (the EM over the sample's own parameters); layer 2 `skeleton`, layer 3 `search`, and
`outputs` (the result and the fam_impute hand-over built from the layers).  `infer`, the public
entry point, comes later.

Defaults settled 2026-12-07 (notes/fam_impute/pedImpute_density.md): layer 3 is
`multiway.infer_pedigrees` in mode 'rescore', run through the dense driver
(`dense.infer_pedigrees_dense`) for every cohort; the reported pair marginals are blended with layer 1,
half layer 3 and half layer 1 (`search.DEFAULT_PAIRWISE_WEIGHT`), the pure layer-3 ones kept beside them, and the pairwise
moment table `kinship_expected` follows the same blend (`pairwise_weight=` of `outputs.assemble`; the tables
of latent couples stay pedigree-only);
and R3, the mean number of relatives through the third degree per person
(`density.density`), is the headline density measure (sparse below about 1, dense above
about 2)."""
from . import types, schema, slots, result, priors, ages, pairs, learn  # noqa: F401
from . import skeleton, search, outputs  # noqa: F401
from .result import PedImputeResult, FamilyStructure  # noqa: F401

_EVAL_LAZY = frozenset(('plots', 'plot_pedigree', 'validate'))


def __getattr__(name):
    if name in _EVAL_LAZY:
        import importlib
        return importlib.import_module(f'.eval.{name}', __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
