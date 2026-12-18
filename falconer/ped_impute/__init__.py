"""pedImpute: relationship types and pedigrees from pair evidence (design:
notes/fam_impute/pedImpute_design.md).

Core modules: `types` (relationship types, degree, kinship, reversal), `schema` (the tables
and their validation), `slots` (pedigree hypotheses as slot partitions; pair types and kinship
read from them), `result` (the result records; `FamilyStructure.from_pedigree`), `library`
(the likelihood library and `CountGammaModel`), layer 1 (`priors`, `ages`, `pairs`, `learn`),
layer 2 (`skeleton`), layer 3 (`search`, `multiway`, `dense`, `mates`), and `outputs` (the
result and the `fam_impute` hand-over built from the layers).  Offline evaluation, plotting,
and calibration helpers live in `falconer.ped_impute.eval`.

Public entry point: `infer(inp, ...)` runs Layer 1 (`pairs.infer_pairs`) → Layer 2
(`skeleton.build`) → Layer 3 (`multiway.infer_pedigrees`, mode `'rescore'`, dense driver) →
`outputs.assemble` and returns a validated `PedImputeResult`.
"""
from . import types, schema, slots, result, priors, ages, pairs, learn  # noqa: F401
from . import skeleton, search, outputs  # noqa: F401
from .result import PedImputeResult, FamilyStructure  # noqa: F401

__all__ = ['infer', 'PedImputeResult', 'FamilyStructure', 'types', 'schema', 'slots', 'result',
           'priors', 'ages', 'pairs', 'learn', 'skeleton', 'search', 'outputs']


def infer(inp, *, profile=None, d_max=None, learn=True, params=None, library=None,
          min_kinship=pairs.MIN_KINSHIP_DEFAULT, use_multiway=True, multiway_params=None,
          mates=None, mate_params=None, driver='dense', pairwise_weight=None,
          stratified=False, verbose=False, pair_kw=None, skeleton_kw=None, layer3_kw=None,
          assemble_kw=None):
    """Run the full pedImpute pipeline on a `schema.PedInput` (or dict of input tables):
    Layer 1 (`pairs.infer_pairs`) → Layer 2 (`skeleton.build`) → Layer 3
    (`multiway.infer_pedigrees`) → `outputs.assemble`.

    Parameters
    ----------
    inp : schema.PedInput or dict
        Input tables (`individuals`, `pair_summary`, `profiles`, and optionally `segments`,
        `universe`, `known_links`, `mates`).
    profile, d_max, learn, params, library, min_kinship :
        Forwarded to `pairs.infer_pairs` (Layer 1).
    use_multiway : bool
        When True (default) and `inp.segments` is present, build `multiway.Multiway` from
        `inp.segments` and pass it to Layer 3.
    multiway_params : multiway.MultiwayParams, optional
        Parameters for `multiway.Multiway`.
    mates : mates.MateEvidence or bool or None
        None (default): build `mates.MateEvidence.from_input(inp, params=mate_params)` when
        `inp.mates` is present.  False: disable mate terms even if `inp.mates` is present.
    mate_params : mates.MateParams, optional
        Parameters for `mates.MateEvidence.from_input`.
    driver : {'dense', 'plain'}
        Layer-3 driver (default `'dense'`, the settled pedImpute default).
    pairwise_weight : float, optional
        Weight of Layer 1 in reported pair marginals and `kinship_expected` (forwarded to
        `outputs.assemble`; default `search.DEFAULT_PAIRWISE_WEIGHT` = 0.5).
    stratified : bool
        Enable source-stratified calibration in `outputs.assemble` (default False).
    verbose : bool
        Print Layer-1 and Layer-3 progress.
    pair_kw, skeleton_kw, layer3_kw, assemble_kw : dict, optional
        Additional keyword arguments forwarded to `pairs.infer_pairs`, `skeleton.build`,
        `multiway.infer_pedigrees`, and `outputs.assemble` respectively.

    Returns
    -------
    PedImputeResult
        Validated result containing pair posteriors, skeleton, pedigrees, `FamilyStructure`
        moments, and diagnostics.
    """
    from . import mates as Mt
    from . import multiway as MW
    from . import segments as Seg

    inp = inp if isinstance(inp, schema.PedInput) else schema.PedInput(**inp)
    inp = inp.validate()

    # Layer 1: pair posteriors
    pkw = dict(pair_kw or {})
    res = pairs.infer_pairs(
        inp, profile=profile, d_max=d_max, learn=learn, params=params, library=library,
        min_kinship=min_kinship, verbose=verbose, **pkw)

    # Layer 2: first-degree skeleton and blocks
    L2 = skeleton.build(res, inp.individuals, **(skeleton_kw or {}))

    # Optional multi-way segment evidence and mate evidence
    mw = None
    if use_multiway and inp.segments is not None and len(inp.segments['id1']):
        idx = Seg.SegmentIndex(inp.segments)
        min_cm = res.data.profile.min_cm
        mw = MW.Multiway(idx, inp.individuals['iid'], params=multiway_params,
                         min_cm=0.0 if min_cm is None else min_cm)

    if mates is False:
        mate_ev = None
    elif mates is None:
        mate_ev = Mt.MateEvidence.from_input(inp, params=mate_params) \
            if inp.mates is not None else None
    else:
        mate_ev = mates

    # Layer 3: pedigree search + multi-way rescoring
    l3kw = dict(layer3_kw or {})
    L3 = MW.infer_pedigrees(L2, res, mw, driver=driver, mates=mate_ev, verbose=verbose, **l3kw)

    # Assemble validated PedImputeResult
    akw = dict(assemble_kw or {})
    if pairwise_weight is not None:
        akw.setdefault('pairwise_weight', pairwise_weight)
    if stratified:
        akw.setdefault('stratified', True)
    return outputs.assemble(res, L2, L3, individuals=inp.individuals, mates=mate_ev, **akw)


_EVAL_LAZY = frozenset(('plots', 'plot_pedigree', 'validate'))


def __getattr__(name):
    if name in _EVAL_LAZY:
        import importlib
        return importlib.import_module(f'.eval.{name}', __name__)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
