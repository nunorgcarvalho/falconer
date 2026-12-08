#!/usr/bin/env python3
"""falconer.ped_impute: layer 3's score in parts, canonical keys and the external genetic
scorer (task J-1; `search.Hypothesis`, `keys`, `scorers`).

On the hand-made blocks of test_ped_impute_search.py and the multi-way ones of
test_ped_impute_multiway_search.py: the score is the sum of its parts (prior, ages, the
per-pair genetic terms, extra) for the search, the enumeration and the rescoring; a key is
the same for mirror images and for any order of the people, and a window key only sees the
window; an external scorer that returns the composite terms gives the composite weights back,
one that returns a constant leaves the prior and the ages, and a candidate it leaves out is an
error.

    python3 tests/api/test_ped_impute_scorers.py        (or: pytest tests/api)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer.ped_impute import keys as K, multiway as MW, pairs as Pa, schema as S  # noqa: E402
from falconer.ped_impute import scorers as Sc, search as Se, skeleton as Sk  # noqa: E402

import test_ped_impute_multiway_search as TMS  # noqa: E402
import test_ped_impute_search as TS  # noqa: E402

NAN = np.nan


def _four():
    return TS.case([1, 0, 1, 0], [1990, 1992, 1965, 1975],
                   [(0, 1, TS.FS), (0, 2, TS.SECOND), (1, 2, TS.SECOND), (2, 3, 'u1v2a2')])


def _cases():
    yield 'two second-degree relatives', TS.case([1, 0, 1], [1990, 1960, 1962],
                                                 [(0, 1, TS.SECOND), (0, 2, TS.SECOND)])
    yield 'four people', _four()
    yield 'sibship and a relative', TS.case([1, 0, 1, 0], [1990, 1992, 1994, 1962],
                                            [(0, 1, TS.FS), (0, 2, TS.FS), (1, 2, TS.FS),
                                             (0, 3, TS.SECOND), (1, 3, TS.SECOND),
                                             (2, 3, TS.SECOND)])


def _parts_hold(br, tol=1e-9):
    for h in br.hypotheses:
        pt = h.pair_terms
        assert pt is not None and all(a < b for a, b in pt)
        assert abs(h.evidence - h.genetic()) < tol
        assert abs(h.log_score - h.parts().total()) < tol
        assert abs(h.log_score - (h.structure + h.ages + h.evidence + h.extra)) < tol
        assert h.ids == br.ids


# ---- the score in parts --------------------------------------------------------------------

def test_the_score_is_the_sum_of_its_parts():
    for name, (res, L2, b) in _cases():
        for br in (Se.search_block(L2, res, b, delta=np.inf, beam=None),
                   Se.enumerate_block(L2, res, b),
                   Se.search_block(L2, res, b)):
            _parts_hold(br)
            assert br.scorer == 'composite'
            assert all(h.extra == 0.0 and h.external is None for h in br.hypotheses)


def test_parts_with_the_multiway_terms():
    """The terms are the extra: in the search (`X + W`) and in the rescoring."""
    for name, case in TMS._cases():
        res, L2, b, mw = case
        ev = mw.block(L2, b)
        got = Se.search_block(L2, res, b, evidence=ev, delta=np.inf, beam=None)
        _parts_hold(got)
        assert any(abs(h.extra) > 0 for h in got.hypotheses), name
        for h in got.hypotheses:        # the pairwise score is everything but the extra
            assert abs(h.log_score_pairwise - (h.log_score - h.extra)) < 1e-9, name
        en = Se.enumerate_block(L2, res, b)
        ref = MW.rescore_block(L2, res, en, ev, prepare=False, delta=np.inf)
        _parts_hold(ref)
        for h in ref.hypotheses:
            assert abs(h.log_score_pairwise - (h.log_score - h.extra)) < 1e-9, name


def test_pair_terms_are_relative_to_the_skeleton():
    res, L2, b = _four()
    br = Se.search_block(L2, res, b, delta=np.inf, beam=None)
    M = Se._Model(L2, res, b, Se._block_rows(L2, res)[b])
    # the hypothesis that decides nothing keeps the skeleton: every pair term is 0
    sk = M.pair_terms(M.skeleton_rel())
    assert sk == {}
    assert any(h.pair_terms for h in br.hypotheses)


# ---- canonical keys ------------------------------------------------------------------------

def test_keys_identify_pedigrees_up_to_mirror_images():
    for name, (res, L2, b) in _cases():
        br = Se.search_block(L2, res, b, delta=np.inf, beam=None)
        keys = [h.key() for h in br.hypotheses]
        assert len(set(keys)) == len(keys), name
        for h in br.hypotheses:
            P = h.partition
            # every mirror image of the hypothesis has its key
            for Q in Se._images(P, P.mirror_groups())[0]:
                assert K.pedigree_key(Q, h.ids) == h.key(), name


def _permuted(case_args, perm):
    """The same case with the individuals table in another order (person i of the case
    sits at row perm[i]); the pair rows name people by id, so only the numbering changes."""
    sex, year, pairs = case_args
    inp = TS.make_input(sex, year, pairs)
    ind = inp.individuals
    order = np.asarray(perm)
    ind2 = {k: np.asarray(v)[order] for k, v in ind.items()}
    inp2 = S.PedInput(individuals=ind2, pair_summary=inp.pair_summary,
                      profiles=inp.profiles, universe={'iid': ind2['iid']}).validate()
    res = Pa.infer_pairs(inp2, learn=False)
    L2 = Sk.build(res, inp2.individuals)
    return res, L2, int(L2.block_of[int(np.flatnonzero(order == 0)[0])])


def test_keys_do_not_depend_on_the_order_of_the_people():
    args = ([1, 0, 1, 0], [1990, 1992, 1965, 1975],
            [(0, 1, TS.FS), (0, 2, TS.SECOND), (1, 2, TS.SECOND), (2, 3, 'u1v2a2')])
    res, L2, b = TS.case(*args)
    a = Se.search_block(L2, res, b, delta=np.inf, beam=None)
    rng = np.random.default_rng(3)
    n = 44                                    # 4 people and the 40 extra of `make_input`
    for _ in range(2):
        perm = rng.permutation(n)
        res2, L22, b2 = _permuted(args, perm)
        c = Se.search_block(L22, res2, b2, delta=np.inf, beam=None)
        assert sorted(c.ids) == sorted(a.ids)
        # the block's people are listed in another order, yet the keys and scores agree
        ka = {h.key(): h.log_score for h in a.hypotheses}
        kc = {h.key(): h.log_score for h in c.hypotheses}
        assert set(ka) == set(kc)
        # (the age integral is summed in another order: agreement to quadrature precision)
        assert max(abs(ka[k] - kc[k]) for k in ka) < 1e-6


def test_window_keys_see_only_the_window():
    res, L2, b = _four()
    br = Se.search_block(L2, res, b, delta=np.inf, beam=None)
    full = {h.key() for h in br.hypotheses}
    win = {}
    for h in br.hypotheses:
        win.setdefault(h.key(people=[0, 1]), []).append(h)
    assert len(win) < len(full)               # hypotheses that differ outside {0, 1} merge
    for hs in win.values():                   # and share what the window shows: the pair's type
        assert len({h.types.get((0, 1)) for h in hs}) == 1
    assert len({h.key(people=[0, 1, 2, 3]) for h in br.hypotheses}) == len(full)
    # the id order decides, not the order given
    h = br.hypotheses[0]
    assert h.key(people=[1, 0]) == h.key(people=[0, 1])
    with pytest.raises(ValueError):
        K.pedigree_key(h.partition, ['a', 'a', 'b', 'c'])


def test_keys_need_a_partition():
    res, L2, b = _four()
    br = Se.search_block(L2, res, b)
    br.hypotheses[0].partition = None
    with pytest.raises(ValueError):
        br.hypotheses[0].key()


# ---- the external scorer -------------------------------------------------------------------

def _same(a, b, tol=1e-10):
    assert [h.key() for h in a.hypotheses] == [h.key() for h in b.hypotheses]
    for h, g in zip(a.hypotheses, b.hypotheses):
        assert abs(h.p - g.p) < tol and abs(h.log_score - g.log_score) < 1e-9
    for r in a.pair_post:
        assert np.allclose(a.pair_post[r], b.pair_post[r], atol=tol)
    assert abs(a.residual - b.residual) < tol


def test_an_external_scorer_that_returns_the_composite_terms_changes_nothing():
    for name, (res, L2, b) in _cases():
        br = Se.search_block(L2, res, b)
        n = len(br.ids)
        allpairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for covered in (None, allpairs[:2], allpairs, [(0, 1)]):
            cov = None if covered is None else frozenset(covered)
            sc = Sc.ExternalScorer(lambda h, c=cov: h.genetic(c), covered=covered)
            out = Sc.rescore_genetic(L2, res, br, sc, delta=Se.DEFAULT_DELTA)
            _same(br, out)
            assert out.scorer == 'external'
            assert out.stats['external_scored'] == len(br.hypotheses)
            assert out.stats['composite_residual'] == br.residual
            for h in out.hypotheses:
                assert abs(h.log_score - h.parts().total()) < 1e-9
            assert br.scorer == 'composite' and all(h.external is None
                                                    for h in br.hypotheses)


def test_a_constant_scorer_leaves_the_prior_and_the_ages():
    res, L2, b = _four()
    br = Se.search_block(L2, res, b, delta=np.inf, beam=None)
    out = Sc.rescore_genetic(L2, res, br, Sc.ExternalScorer(lambda h: 7.0), delta=np.inf)
    lp = np.array([h.structure + h.ages for h in out.hypotheses])
    p = np.exp(lp - lp.max())
    p /= p.sum()
    assert np.allclose([h.p for h in out.hypotheses], p, atol=1e-12)
    assert all(abs(h.log_score - (h.structure + h.ages + 7.0)) < 1e-9 for h in out.hypotheses)
    # the covered pairs only: the others keep their composite terms
    sc = Sc.ExternalScorer(lambda h: 7.0, covered=[(0, 1)])
    out = Sc.rescore_genetic(L2, res, br, sc, delta=np.inf)
    for h in out.hypotheses:
        want = h.structure + h.ages + 7.0 + h.genetic() - h.genetic({(0, 1)})
        assert abs(h.log_score - want) < 1e-9


def test_a_mapping_of_window_keys_scores_the_candidates_of_a_window_once():
    res, L2, b = _four()
    br = Se.search_block(L2, res, b, delta=np.inf, beam=None)
    win = (0, 1)
    table = {}
    for h in br.hypotheses:
        table[h.key(people=win)] = float(h.genetic({(0, 1)}))
    assert len(table) < len(br.hypotheses)
    sc = Sc.ExternalScorer(table, window=win, covered=[(0, 1)])
    out = Sc.rescore_genetic(L2, res, br, sc, delta=np.inf)
    ref = Sc.rescore_genetic(L2, res, br,
                             Sc.ExternalScorer(lambda h: h.genetic({(0, 1)}),
                                               covered=[(0, 1)]), delta=np.inf)
    _same(out, ref)
    # the default covered pairs are those among the window's people
    assert Sc.ExternalScorer(table, window=win).covered_pairs(4) == {(0, 1)}
    assert len(Sc.ExternalScorer(table).covered_pairs(4)) == 6


def test_every_candidate_must_be_scored():
    res, L2, b = _four()
    br = Se.search_block(L2, res, b)
    with pytest.raises(ValueError):
        Sc.rescore_genetic(L2, res, br, Sc.ExternalScorer({}, window=(0, 1)))
    with pytest.raises(ValueError):
        Sc.rescore_genetic(L2, res, br, Sc.ExternalScorer(lambda h: None))
    assert Sc.rescore_genetic(L2, res, br, None) is br
    assert Sc.rescore_genetic(L2, res, br, 'composite') is br


def test_a_scorer_moves_the_weights_and_the_marginals():
    res, L2, b = _four()
    br = Se.search_block(L2, res, b, delta=np.inf, beam=None)
    # reward the hypothesis that makes (2, 3) unrelated by 6 nats over the composite score
    sc = Sc.ExternalScorer(lambda h: h.genetic() + (6.0 if (2, 3) not in h.types else 0.0))
    out = Sc.rescore_genetic(L2, res, br, sc, delta=np.inf)
    r = TS.row_of(res, 2, 3)[0]
    u = res.codes.index('UN')

    def dist(x):
        return float(x.pair_post[r][[res.codes.index(c) for c in res.codes
                                      if c in ('UN', 'DS') or c.startswith('deg')]].sum())
    assert dist(out) > dist(br)
    assert abs(sum(h.p for h in out.hypotheses) - 1.0) < 1e-12


def test_infer_pedigrees_with_a_scorer_and_apply_scorers_agree():
    res, L2, b = _four()
    base = Se.infer_pedigrees(L2, res, delta=np.inf, beam=None)
    hs = base.blocks[b].hypotheses
    # reward the least likely pedigree whose pair types differ from the best one's
    low = min((h for h in hs if h.types != hs[0].types), key=lambda h: h.p).key()
    mk = lambda: Sc.ExternalScorer(lambda h: h.genetic() + (60.0 if h.key() == low else 0.0))
    via_hook = Se.infer_pedigrees(L2, res, delta=np.inf, beam=None, scorer={b: mk()})
    via_apply = Sc.apply_scorers(base, {b: mk()}, delta=np.inf)
    np.testing.assert_allclose(via_hook.post, via_apply.post, atol=1e-12)
    assert via_hook.params['scorer'] == 'external' and base.params['scorer'] == 'composite'
    assert via_hook.blocks[b].scorer == 'external'
    assert not np.allclose(via_hook.post, base.post)
    # a callable chooses per block; returning None keeps the composite score
    none = Se.infer_pedigrees(L2, res, delta=np.inf, beam=None, scorer=lambda blk, br: None)
    np.testing.assert_allclose(none.post, base.post, atol=1e-15)
    assert none.blocks[b].scorer == 'composite'
    # the original is untouched
    assert base.blocks[b].scorer == 'composite'


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
