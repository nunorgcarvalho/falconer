#!/usr/bin/env python3
"""falconer.ped_impute: the multi-way and phase terms inside the pedigree search
(`search.search_block` with `evidence`, `multiway.infer_pedigrees` mode 'search').

On hand-made blocks: the search with the terms keeps exactly the pedigrees, and gives exactly
the posterior, of every pedigree enumerated and re-scored by the same terms with the same
candidate relatives (all pedigrees kept and at the default window; exact phase and switch
errors); each kept pedigree carries the rescoring's term values; zero weights give the
pairwise search back; a pedigree that a narrow pairwise search prunes but the segments favor is
found; the candidate rule of `BlockEvidence.prepare_search`.  The check on popstatgensim
cohorts is `ped_impute/sim/check_multiway.py` (variants 'search' and 'rescore_spacecand').

    python3 tests/api/test_ped_impute_multiway_search.py        (or: pytest tests/api)
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer.ped_impute import multiway as MW, search as Se  # noqa: E402

import test_ped_impute_hapscore as TH  # noqa: E402
import test_ped_impute_multiway as TM  # noqa: E402

NAN = np.nan


def _rich_case(switch_per_cm=0.0):
    """Full siblings 0 and 1 and two second-degree relatives 2 and 3 of both (types open),
    phased: 2 shares with the sibs on their haplotype 0, 3 on their haplotype 1."""
    seg = []
    for c in range(1, 11):
        seg += [(2, 0, 0, 0, c, 0.0, 50.0), (2, 1, 0, 0, c, 25.0, 75.0),
                (3, 0, 0, 1, c, 60.0, 110.0), (3, 1, 0, 1, c, 80.0, 130.0)]
    pairs = [(0, 1, TM.FS_NOSEG), (0, 2, TM.SECOND), (1, 2, TM.SECOND), (0, 3, TM.SECOND),
             (1, 3, TM.SECOND)]
    res, L2, b, mw = TM.make_case([1, 0, 1, 0], [1990, 1992, NAN, NAN], pairs, seg)
    if switch_per_cm:
        mw.params = MW.MultiwayParams(switch_per_cm=switch_per_cm)
    return res, L2, b, mw


def _cases():
    yield 'two relatives, one haplotype', TM._two_relatives(0)
    yield 'two relatives, two haplotypes', TM._two_relatives(1)
    yield 'unphased overlap', TM._two_relatives(0, unphased=True, overlap=True)
    yield 'sibship, aunt', TM._sibship_case(0.125)
    yield 'sibship, grandparent', TM._sibship_case(0.25)
    yield 'half-sibling', TH._hs_or_gp_case('one')
    yield 'grandparent', TH._hs_or_gp_case('mix')
    yield 'sibship and two relatives', _rich_case()
    yield 'sibship and two relatives, switch errors', _rich_case(0.01)


def _compare(res, L2, b, mw, delta):
    ev = mw.block(L2, b)
    got = Se.search_block(L2, res, b, evidence=ev, delta=delta, beam=None)
    en = Se.enumerate_block(L2, res, b)
    ref = MW.rescore_block(L2, res, en, ev, prepare=False, delta=delta)
    return got, ref


@pytest.mark.parametrize('delta', [np.inf, Se.DEFAULT_DELTA])
def test_search_with_terms_equals_the_rescored_enumeration(delta):
    for name, case in _cases():
        got, ref = _compare(*case, delta)
        kg = {h.partition.canonical_key(): h for h in got.hypotheses}
        kr = {h.partition.canonical_key(): h for h in ref.hypotheses}
        assert set(kg) == set(kr), name
        for k, h in kr.items():
            assert abs(kg[k].p - h.p) < 1e-9, name
            # the same term values, read incrementally by the search and from scratch here
            for t, v in h.multiway.items():
                assert abs(kg[k].multiway[t] - v) < 1e-9, (name, t)
            assert abs((kg[k].log_score - kg[k].log_score_pairwise) -
                       (h.log_score - h.log_score_pairwise)) < 1e-9, name
        for r, p in ref.pair_post_kept.items():
            assert np.allclose(got.pair_post_kept[r], p, atol=1e-9), name


def test_zero_weights_give_the_pairwise_search():
    res, L2, b, mw = _rich_case()
    base = Se.search_block(L2, res, b)
    off = {t: 0.0 for t in MW.TERMS}
    got = Se.search_block(L2, res, b, evidence=mw.block(L2, b), weights=off)
    assert got.n_pedigrees == base.n_pedigrees
    for r, p in base.pair_post.items():
        assert np.allclose(got.pair_post[r], p, atol=1e-12)
    assert abs(got.residual - base.residual) < 1e-12


def test_search_finds_what_a_narrow_pairwise_search_prunes():
    """Two second-degree relatives of person 0 sharing on one haplotype of 0: the pairs alone
    put them on two sides, so a narrow pairwise search keeps no one-side pedigree for the
    terms to re-score; with the terms in the search the one-side pedigrees win."""
    res, L2, b, mw = TM._two_relatives(0)
    for D in (0.5, 1.0):
        narrow = Se.search_block(L2, res, b, delta=D)
        resc = MW.rescore_block(L2, res, narrow, mw.block(L2, b), delta=D)
        srch = Se.search_block(L2, res, b, delta=D, evidence=mw.block(L2, b))
        assert MW.side_probabilities(resc, 0, 1, 2)[0] < 1e-6
        assert MW.side_probabilities(srch, 0, 1, 2)[0] > 0.999
    # and infer_pedigrees does the same in mode 'search'
    l3 = MW.infer_pedigrees(L2, res, mw, blocks=[b], delta=1.0, switch_per_cm=0.0,
                            mode='search')
    assert l3.params['mode'] == 'search'
    assert MW.side_probabilities(l3.blocks[b], 0, 1, 2)[0] > 0.999
    # the default is 'rescore'
    old = MW.infer_pedigrees(L2, res, mw, blocks=[b], delta=1.0, search_delta=1.0,
                             switch_per_cm=0.0)
    assert old.params['mode'] == 'rescore'
    assert MW.side_probabilities(old.blocks[b], 0, 1, 2)[0] < 1e-6
    with pytest.raises(ValueError):
        MW.infer_pedigrees(L2, res, mw, blocks=[b], mode='other')


def test_candidates_come_from_the_search_space():
    """A relative is a candidate of focal person a when an uncertain pair can make it sided
    from a (a half-sibling, a grandchild's grandparent, a niece's aunt), not when every
    candidate type is unsided from a (a grandparent is not sided from its own view)."""
    assert MW.sided_code('u1v1a1') and MW.sided_code('u2v0a1') and MW.sided_code('u2v1a2')
    assert not MW.sided_code('u0v2a1') and not MW.sided_code('u1v2a2')
    assert not MW.sided_code('u1v1a2') and not MW.sided_code('u2v2a4')
    res, L2, b, mw = TM._two_relatives(0)
    ev = mw.block(L2, b)
    Se.search_block(L2, res, b, evidence=ev)
    assert ev.candidates(0) == [1, 2]
    # 1 and 2 share nothing with each other: they are no one's candidates there
    assert 2 not in ev.candidates(1) and 1 not in ev.candidates(2)



def test_enumeration_counts_combinations_exactly():
    """`enumerate_block` refuses a block over max_combos, and counts with exact integers: a
    numpy int64 product of 21 uncertain pairs' options wraps around (as it did on a cohort
    block) and slipped under the limit."""
    res, L2, b, mw = _rich_case()
    with pytest.raises(ValueError):
        Se.enumerate_block(L2, res, b, max_combos=1)
    opts = [30] * 14                              # 30 ** 14 > 2 ** 63
    assert int(np.prod(opts)) != math.prod(opts) > 2 ** 63

if __name__ == '__main__':
    for d in (np.inf, Se.DEFAULT_DELTA):
        test_search_with_terms_equals_the_rescored_enumeration(d)
        print('ok test_search_with_terms_equals_the_rescored_enumeration', d)
    for name, f in list(globals().items()):
        if name.startswith('test_') and name != \
                'test_search_with_terms_equals_the_rescored_enumeration':
            f()
            print('ok', name)
