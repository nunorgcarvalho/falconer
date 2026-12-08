#!/usr/bin/env python3
"""falconer.ped_impute.link_export: the inputs of fam_impute's links for pairs pedImpute knows
only by degree (descent_design.md 3.4.2).  The prior over member types (u, v, a) is a
distribution per pair that does not depend on the pair's own evidence, the plug-in column is
the layer-1 posterior split within classes, and the method flags follow layer 1 and the dense
driver.

    python3 tests/api/test_ped_impute_link_export.py        (or: pytest tests/api)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from falconer.ped_impute import dense as Dn, link_export as X, pairs as Pa  # noqa: E402
from falconer.ped_impute import types as T  # noqa: E402
import test_ped_impute_distant as TD  # noqa: E402
import test_ped_impute_dense as TDn  # noqa: E402


def _sums(t, col):
    key = np.char.add(np.char.add(t['id1'].astype(str), '|'), t['id2'].astype(str))
    u, inv = np.unique(key, return_inverse=True)
    return np.bincount(inv, weights=t[col], minlength=u.size)


def test_distant_and_degree_pairs():
    rng = np.random.default_rng(11)
    inp, tr = TD._king_input(rng)
    res = Pa.infer_pairs(inp, d_max=4, n_iter=15)
    out = X.link_inputs(res)
    pr, mb = out['pairs'], out['members']
    assert pr['id1'].size > 0
    assert set(pr['method'].tolist()) <= set(X.METHOD_FLAGS)
    top = np.asarray(res.codes)[res.post.argmax(axis=1)]
    assert set(pr['row'].tolist()) == set(np.flatnonzero(
        (top == T.DISTANT) | np.array([T.is_degree_class(c) for c in top])).tolist())
    np.testing.assert_allclose(_sums(mb, 'p_prior'), 1.0, atol=1e-9)
    np.testing.assert_allclose(_sums(mb, 'p_plugin'), 1.0, atol=1e-9)
    # members are types of degree 5 to D_distant (the class 'DS', collateral) or explicit,
    # degree-class or 'UN' codes
    rel = mb['u'] >= 0
    deg = mb['u'][rel] + mb['v'][rel] - (mb['a'][rel] - 1)
    assert deg.max() <= res.d_distant
    dist = pr['method'] == 'distant'
    assert dist.any()
    # the prior does not see the pair's evidence: no birth years here, so it is the same for
    # every exported pair, while the plug-in column follows the posterior
    k1 = (mb['id1'] == pr['id1'][0]) & (mb['id2'] == pr['id2'][0])
    for q in range(1, min(pr['id1'].size, 20)):
        kq = (mb['id1'] == pr['id1'][q]) & (mb['id2'] == pr['id2'][q])
        a = dict(zip(mb['code'][k1], mb['p_prior'][k1]))
        b = dict(zip(mb['code'][kq], mb['p_prior'][kq]))
        for c in set(a) & set(b) - {'other'}:
            assert abs(a[c] - b[c]) < 1e-12
    assert np.abs(mb['p_prior'] - mb['p_plugin']).max() > 0.05


def test_rows_and_fallback_flag():
    res, L2, _ = TDn._cousins()
    D3 = Dn.infer_pedigrees_dense(L2, res, max_people=2, max_uncertain=1)
    out = X.link_inputs(res, D3)
    fb = np.flatnonzero(D3.method == 3)
    got = out['pairs']['row'][out['pairs']['method'] == 'fallback']
    assert set(got.tolist()) == set(fb.tolist())
    assert set(out['pairs']['source'].tolist()) <= set(Dn.METHODS)
    # explicit rows: every listed pair, each prior a distribution
    allr = X.link_inputs(res, D3, rows=np.arange(res.post.shape[0]))
    np.testing.assert_allclose(_sums(allr['members'], 'p_prior'), 1.0, atol=1e-9)
    np.testing.assert_allclose(_sums(allr['members'], 'p_plugin'), 1.0, atol=1e-9)
    assert allr['pairs']['id1'].size == res.post.shape[0]


if __name__ == '__main__':
    test_distant_and_degree_pairs()
    test_rows_and_fallback_flag()
    print('ok')
