"""pedImpute layer 3 for dense cohorts (falconer.ped_impute.dense): blocks within budget are
searched as before; a window covering a whole block reproduces its exact search; the cousin
fallback and decimation run and leave valid posteriors.  Cases are the hand-made ones of
test_ped_impute_search.py."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from falconer.ped_impute import dense as Dn, search as Se  # noqa: E402
import test_ped_impute_search as TS  # noqa: E402

NAN = np.nan


def _cousins():
    # 0 a first cousin of 1 and of 2; 1 and 2 half siblings (as test_implied_type_is_refined)
    return TS.case([1, 0, 1], [1960, 1958, 1957],
                   [(0, 1, '1C'), (0, 2, '1C'),
                    (1, 2, {'ibd1': 0.4, 'ibd2': 0.0016, 'n_seg_merged': 36})])


def _aunt():
    # 1 is 0's mother; 2 a second-degree relative of 0 and a full sibling of 1 (an aunt); 3 a
    # second-degree relative of 0 with no row to the others
    return TS.case([1, 0, 0, 1], [1990, 1962, NAN, NAN],
                   [(0, 1, TS.PAR), (0, 2, TS.SECOND), (1, 2, TS.FS_NOSEG),
                    (0, 3, TS.SECOND)])


def test_within_budget_equals_infer_pedigrees():
    for res, L2, b in (_cousins(), _aunt()):
        L3 = Se.infer_pedigrees(L2, res)
        D3 = Dn.infer_pedigrees_dense(L2, res)
        np.testing.assert_allclose(D3.post, L3.post, atol=1e-12)
        assert set(D3.method_counts()) == set(Dn.METHODS)
        assert D3.method_counts()['window'] == 0 and D3.method_counts()['fallback'] == 0
        assert D3.rounds[0]['over_budget'] == 0


def test_window_covering_the_block_reproduces_the_search():
    for res, L2, b in (_cousins(), _aunt()):
        n = L2.blocks[b].reps.size
        L3 = Se.infer_pedigrees(L2, res, delta=np.inf, beam=None, max_expand=None, max_work=None)
        # exhaustive search: disable expansion, work, and safety wall-clock caps
        D3 = Dn.infer_pedigrees_dense(L2, res, max_people=1, window_people=n,
                                      cousin_fallback=False, delta=np.inf, beam=None,
                                      window_max_expand=None, window_max_work=None,
                                      window_time_limit=None)
        unc = L2.blocks[b].uncertain
        assert (D3.method[unc] == 2).all()
        np.testing.assert_allclose(D3.post[unc], L3.post[unc], atol=1e-9)


def test_small_windows_give_valid_posteriors():
    res, L2, b = _aunt()
    D3 = Dn.infer_pedigrees_dense(L2, res, max_people=1, window_people=2,
                                  cousin_fallback=False)
    unc = L2.blocks[b].uncertain
    assert (D3.method[unc] == 2).all()
    np.testing.assert_allclose(D3.post.sum(axis=1), 1.0, atol=1e-9)
    assert D3.summary()['n_windows'] >= 1
    # the two-person window of 0 and 2 leaves out the mother (1), but the restricted skeleton
    # keeps 0's mother slot as a latent person whose parents are 2's: the aunt is still found
    full = Se.infer_pedigrees(L2, res)
    assert TS.p_of(res, res.post, 0, 2, TS.AV) < 0.8
    assert TS.p_of(res, full.post, 0, 2, TS.AV) > 0.999
    assert TS.p_of(res, D3.post, 0, 2, TS.AV) > 0.999


def test_cousin_fallback_splits_the_block():
    res, L2, b = _cousins()
    D3 = Dn.infer_pedigrees_dense(L2, res, max_people=2, max_uncertain=1)
    fb = np.flatnonzero(D3.method == 3)
    st = D3.rounds[0]
    assert st['over_budget'] == 1 and st['fallback_pairs'] == fb.size
    # the cousin pairs keep layer 1; the half-sibling pair is searched in its own piece
    r12, _ = TS.row_of(res, 1, 2)
    assert fb.size >= 1
    if fb.size:
        np.testing.assert_allclose(D3.post[fb], res.post[fb])
        assert r12 not in fb.tolist()
    assert D3.method[r12] in (1, 2)


def test_reblock_without_uncertain_pairs():
    res, L2, b = _aunt()
    L2b = L2.reblock([])
    assert L2b.uncertain.size == 0
    assert all(blk.uncertain.size == 0 for blk in L2b.blocks)
    assert L2b.reblock(L2.uncertain).blocks[L2.block_of[0]].uncertain.tolist() == \
        L2.blocks[b].uncertain.tolist()


def test_decimation_rounds_run():
    res, L2, b = _aunt()
    D3 = Dn.infer_pedigrees_dense(L2, res, max_people=1, window_people=3,
                                  cousin_fallback=False, rounds=3)
    assert 1 <= len(D3.rounds) <= 3
    np.testing.assert_allclose(D3.post.sum(axis=1), 1.0, atol=1e-9)
    t = D3.components_table()
    assert len(t['block']) == len(D3.blocks)


def test_flat_fallback_evidence_does_not_steer_the_search():
    # 0-1 and 1-2 half-sibling-like pairs (searched), 0-2 a cousin-level pair inside the same
    # piece, in two versions: with flat evidence the searched pairs' answers do not depend on
    # it, with its evidence kept they do
    hs = {'ibd1': 0.4, 'ibd2': 0.0016, 'n_seg_merged': 36}
    c1 = TS._lib().mean('1C')
    c2 = dict(c1, ibd1=c1['ibd1'] * 0.8, n_seg_merged=c1['n_seg_merged'] - 4)
    out = {}
    for name, cc in (('a', c1), ('b', c2)):
        res, L2, b = TS.case([1, 0, 1], [1960, 1958, 1957],
                             [(0, 1, hs), (1, 2, hs), (0, 2, cc)])
        r01, _ = TS.row_of(res, 0, 1)
        r02, _ = TS.row_of(res, 0, 2)
        for ev in ('flat', 'keep'):
            D3 = Dn.infer_pedigrees_dense(L2, res, max_people=3, max_uncertain=2,
                                          fallback_evidence=ev, delta=np.inf, beam=None)
            assert D3.method[r02] == 3 and D3.method[r01] == 1
            out[(name, ev)] = D3.post[r01]
    np.testing.assert_allclose(out[('a', 'flat')], out[('b', 'flat')], atol=1e-9)
    assert np.abs(out[('a', 'keep')] - out[('b', 'keep')]).max() > 1e-6
