r"""Inputs for fam_impute's links from pairs pedImpute knows only by degree (an export, not new
inference; notes/fam_impute/descent_design.md section 3.4.2, "Inputs for a pair pedImpute knows
only by degree").

fam_impute joins window founders related outside its window by *links*, whose law needs the
number of meioses on each outside path.  For a listed pair that pedImpute does not place in a
pedigree (a cousin-level pair the dense driver left to layer 1, `fallback`; a pair whose class
is a degree class, `degree`; or the distant class 'DS', `distant`), pedImpute knows only a
distribution over classes and, within a class, over the member types $(u, v, a)$: $u$ and $v$
meioses up from each person to $a$ common ancestors.  `link_inputs` exports, per such pair:

1. the two people;
2. ``p_prior``: a prior over member types that does not use the pair's own segments, the
   cohort's fitted class proportions among listed pairs (rates and enrichments times
   $N_R\,g_R(\Delta)$ times the probability of being listed, `learn._log_listed`), times the
   within-class weights: for a degree class $N_m\,g_m(\Delta)$ over `priors.degree_members`
   (`priors.n_relatives`, ages with unknown sexes along the path, as
   `pairs.member_log_weights`), for 'DS' the fitted degree shares $v_d$ times
   $N_m / N_d$ (`distant.degree_weights`) times $g_m(\Delta)$;
3. ``p_plugin``: the layer-1 posterior over classes, split within each class by the same
   weights.  **Plug-in only**: the link's rates score the same segments the posterior came
   from, so it may choose a single number of meioses for imputation but must never enter where
   the link's likelihood compares pedigrees (use ``p_prior`` there);
4. the method flag.

pedImpute has nothing on the side of the family: a link built from these inputs takes its
values uniform over sides a priori.

Public names: link_inputs, METHOD_FLAGS.
"""
import math

import numpy as np
from scipy import special

from . import ages as A
from . import distant as Di
from . import priors as P
from . import types as T

__all__ = ['link_inputs', 'METHOD_FLAGS']

#: Method flags of the exported pairs.
METHOD_FLAGS = ('fallback', 'degree', 'distant')
_FALLBACK_CODE = 3                      # dense.METHODS.index('fallback')


def _uva(code):
    try:
        return T.parse_code(code)
    except ValueError:
        t = T.get_type(code)
        return int(t.u), int(t.v), int(t.a)


def _norm_log(x):
    z = special.logsumexp(x, axis=1, keepdims=True)
    bad = ~np.isfinite(z[:, 0])
    out = x - np.where(bad[:, None], 0.0, z)
    if bad.any():
        out[bad] = -math.log(x.shape[1])
    return out


def _age_logw(pd, rows, members, ages):
    """(len(rows), M) log $g_m(\\Delta)$ with unknown sexes (0 when the cohort has no ages)."""
    out = np.zeros((rows.size, len(members)))
    if not pd.ages_known:
        return out
    unk = np.full(rows.size, -1, dtype=np.int8)
    for k, m in enumerate(members):
        g = ages.log_density_pairs(m, pd.b1[rows], pd.b2[rows], unk, unk, pd.extra_var[rows],
                                   pd.hist)
        out[:, k] = np.where(np.isfinite(g), g, -np.inf)
    return out


def _distant_degrees(sp):
    """(degrees, fitted shares v_d) of the class 'DS', or None."""
    if sp.distant is not None:
        return list(sp.distant.degrees), np.asarray(sp.distant.weights, float)
    bg = sp.background
    if bg is not None and bg.split and bg.distant:
        deg = [d for d, _ in bg.distant]
        w = np.asarray(bg.weights[:len(deg)], float)   # the last weight is the free component
        return deg, w
    return None


def _class_members(code, pd, rows, sp, ages):
    """(members, (len(rows), M) log weights normalized within the class) of one column."""
    if code == T.UNRELATED:
        return [T.UNRELATED], np.zeros((rows.size, 1))
    if code == T.DISTANT:
        dd = _distant_degrees(sp)
        if dd is None:
            return [T.DISTANT], np.zeros((rows.size, 1))
        mem, base = [], []
        for d, v in zip(*dd):
            for m, w in Di.degree_weights(d, sp.family)[0]:
                mem.append(m)
                base.append(math.log(max(v, 1e-300)) + math.log(w))
        lw = np.asarray(base)[None, :] + _age_logw(pd, rows, mem, ages)
        return mem, _norm_log(lw)
    if T.is_degree_class(code):
        mem = P.degree_members(T.get_type(code).degree)
        base = np.array([math.log(P.n_relatives(m, sp.family)) for m in mem])
        lw = base[None, :] + _age_logw(pd, rows, mem, ages)
        return mem, _norm_log(lw)
    return [code], np.zeros((rows.size, 1))


def link_inputs(res, layer3=None, rows=None, min_p=1e-4):
    """The link inputs of the listed pairs pedImpute does not place (module notes).

    Parameters
    ----------
    res : pairs.PairResult
        Layer 1.
    layer3 : dense.DenseLayer3, optional
        Its `method` marks the cousin-level pairs left to layer 1 ('fallback').
    rows : int array, optional
        Rows of `res` to export; default every row flagged 'fallback', or whose most probable
        layer-1 class is a degree class ('degree') or 'DS' ('distant').
    min_p : float
        Member rows with both probabilities below this are summed into one 'other' row per
        pair.

    Returns
    -------
    dict of two tables (dicts of arrays):
        'pairs'    id1, id2, row (of `res`), method (a `METHOD_FLAGS` value, '' for a row
                   given in `rows` that has none), source (the dense driver's method name,
                   '' without layer 3)
        'members'  id1, id2, code ('u{u}v{v}a{a}', 'UN', or 'other'), u, v, a (-1 for 'UN'
                   and 'other'), p_prior, p_plugin (plug-in only; see the module notes)
    """
    from . import learn as Le
    from . import dense as Dn
    pd, codes, sp = res.data, list(res.codes), res.params
    n = res.post.shape[0]
    top = np.asarray(codes, dtype=object)[res.post.argmax(axis=1)]
    flag = np.full(n, '', dtype=object)
    flag[[T.is_degree_class(c) for c in top]] = 'degree'
    flag[top == T.DISTANT] = 'distant'
    source = np.full(n, '', dtype=object)
    meth = None if layer3 is None else getattr(layer3, 'method', None)
    if meth is not None:
        meth = np.asarray(meth)
        source = np.asarray(Dn.METHODS, dtype=object)[meth]
        flag[meth == _FALLBACK_CODE] = 'fallback'
    rows = np.flatnonzero(flag != '') if rows is None else np.asarray(rows, dtype=np.int64)
    ages = A.Ages(sp.ages, sp.family)
    lpc = _norm_log(res.logprior[rows] + Le._log_listed(pd, codes, res.library, sp)[None, :])
    post = res.post[rows]
    acc_prior, acc_plug = {}, {}
    for q, c in enumerate(codes):
        mem, lw = _class_members(c, pd, rows, sp, ages)
        w = np.exp(lw)
        for k, m in enumerate(mem):
            acc_prior[m] = acc_prior.get(m, 0.0) + np.exp(lpc[:, q]) * w[:, k]
            acc_plug[m] = acc_plug.get(m, 0.0) + post[:, q] * w[:, k]
    mem = list(acc_prior)
    Pp = np.array([acc_prior[m] for m in mem]).T if mem else np.zeros((rows.size, 0))
    Pl = np.array([acc_plug[m] for m in mem]).T if mem else np.zeros((rows.size, 0))
    uva = np.array([(-1, -1, -1) if m in (T.UNRELATED, T.DISTANT) else _uva(m) for m in mem],
                   dtype=np.int64).reshape(-1, 3)
    keep = (Pp >= min_p) | (Pl >= min_p)
    r, k = np.nonzero(keep)
    rest_p = np.maximum(1.0 - (Pp * keep).sum(axis=1), 0.0)
    rest_l = np.maximum(1.0 - (Pl * keep).sum(axis=1), 0.0)
    ri = np.r_[r, np.arange(rows.size)]
    order = np.lexsort((np.r_[k, np.full(rows.size, len(mem))], ri))
    code = np.r_[np.asarray(mem, dtype=object)[k], np.full(rows.size, 'other', dtype=object)]
    U = np.r_[uva[k], np.full((rows.size, 3), -1, dtype=np.int64)]
    members = {'id1': pd.id1[rows][ri][order], 'id2': pd.id2[rows][ri][order],
               'code': code[order].astype(str),
               'u': U[order, 0], 'v': U[order, 1], 'a': U[order, 2],
               'p_prior': np.r_[Pp[r, k], rest_p][order],
               'p_plugin': np.r_[Pl[r, k], rest_l][order]}
    pairs = {'id1': pd.id1[rows], 'id2': pd.id2[rows], 'row': rows,
             'method': flag[rows].astype(str), 'source': source[rows].astype(str)}
    return {'pairs': pairs, 'members': members}
