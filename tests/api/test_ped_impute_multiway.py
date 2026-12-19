#!/usr/bin/env python3
"""falconer.ped_impute segment-level multi-way evidence (segments.py, multiway.py; task C2):
segment geometry and pair summaries (against popstatgensim's exact writers in
tests/api/data/c4), sides and lines read from a partition, the three terms on small hand-made
blocks (two relatives placed on one side or on two by phase; the overlap test; an aunt against
a grandparent from a sibship), re-weighting without evidence reproducing the search, and the
switch-rate estimate.  The check on popstatgensim cohorts is `ped_impute/sim/check_multiway.py`.

    python3 tests/api/test_ped_impute_multiway.py        (or: pytest tests/api)
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from falconer.ped_impute import library as Lb, multiway as MW, pairs as Pa  # noqa: E402
from falconer.ped_impute import schema as S, search as Se, segments as G  # noqa: E402
from falconer.ped_impute import skeleton as Sk, slots as Sl  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'c4')
NAN = np.nan
PROFILE = S.EvidenceProfile(tool='simulated', mode='exact', min_cm=3.0, map='sex-averaged',
                            inclusion_rule='n_seg_merged>=1')
SECOND = {'ibd1': 0.5, 'ibd2': 0.0016, 'n_seg_merged': NAN}       # HS, GP or AV
FS_NOSEG = {'ibd1': 0.5, 'ibd2': 0.25, 'n_seg_merged': NAN}
AV, GP, HS = 'u2v1a2', 'u2v0a1', 'u1v1a1'


def _c4_segments():
    t = pd.read_csv(os.path.join(DATA, 'exact.segments.tsv'), sep='\t',
                    dtype={'id1': str, 'id2': str, 'chrom': str})
    tab = {c: t[c].to_numpy() for c in ('id1', 'id2', 'chrom', 'start_cm', 'end_cm',
                                        'start_bp', 'end_bp')}
    tab['hap1'] = t.hap1.to_numpy() - 1
    tab['hap2'] = t.hap2.to_numpy() - 1
    m = pd.read_csv(os.path.join(DATA, 'map.plink'), sep=r'\s+', header=None)
    return tab, m


# ---- segments ----------------------------------------------------------------------------

def test_interval_geometry():
    u = G.union([1, 1, 1, 2], [0.0, 5.0, 20.0, 0.0], [10.0, 12.0, 30.0, 4.0])
    assert u[0].tolist() == [1, 1, 2] and u[1].tolist() == [0, 20, 0] and \
        u[2].tolist() == [12, 30, 4]
    assert G.length(u) == 26.0
    v = G.union([1, 2], [8.0, 1.0], [25.0, 2.0])
    w = G.intersect(u, v)
    assert G.length(w) == 4 + 5 + 1


def test_summaries_match_the_simulator():
    """ibd1 and ibd2 from haplotype segments equal popstatgensim's state-level segments, with
    the true phase and with phase randomized (flips and switch errors keep the states)."""
    tab, m = _c4_segments()
    genome = float(m.groupby(0)[2].max().sum())
    st = pd.read_csv(os.path.join(DATA, 'exact.states.tsv'), sep='\t',
                     dtype={'id1': str, 'id2': str, 'chrom': str})
    st['len'] = st.end_cm - st.start_cm
    want = st.groupby(['id1', 'id2', 'ibd_type'])['len'].sum().unstack(fill_value=0)
    chrom_cm = {str(c): float(x) + 1.0 for c, x in m.groupby(0)[2].max().items()}
    for t in (tab, G.randomize_phase(tab, seed=3),
              G.randomize_phase(tab, seed=4, switch_per_cm=0.02, chrom_cm=chrom_cm)):
        got = pd.DataFrame(G.summarize_pairs(t, genome)).set_index(['id1', 'id2'])
        j = got.join(want, how='inner')
        assert len(j) == len(got) == len(want)
        assert np.abs(j.ibd1 * genome - j[1]).max() < 1e-9
        assert np.abs(j.ibd2 * genome - j[2]).max() < 1e-9


def test_index_orientation_and_phase_randomization():
    tab, _ = _c4_segments()
    idx = G.SegmentIndex(tab)
    assert idx.phased and idx.n == len(tab['id1'])
    a, b = tab['id1'][0], tab['id2'][0]
    p, q = idx.pair(a, b), idx.pair(b, a)
    assert p.n == q.n > 0 and (p.hap_x == q.hap_y).all() and (p.hap_y == q.hap_x).all()
    assert G.length(idx.coverage(a, b)) == G.length(idx.coverage(b, a)) > 0
    # the true phase is the parent of origin; randomized, each person's index on a chromosome
    # is flipped as a whole: within a pair and chromosome the pattern is kept up to the flip
    r = G.randomize_phase(tab, seed=1)
    ri = G.SegmentIndex(r)
    flips = []
    for x in np.unique(tab['id1'])[:10]:
        for y in np.unique(tab['id2'])[:10]:
            p0, p1 = idx.pair(x, y), ri.pair(x, y)
            for c in np.unique(p0.chrom):
                k0, k1 = p0.chrom == c, p1.chrom == c
                d = p0.hap_x[k0] ^ p1.hap_x[k1]
                assert (d == d[0]).all()
                flips.append(d[0])
    assert 0 < np.mean(flips) < 1


def test_switch_rate_estimate():
    """Parent-offspring segments cover the child's chromosome on one haplotype; switch
    errors split them and flip the index, and the estimate counts the flips."""
    L = 200.0
    n = 40
    tab = {'id1': [], 'id2': [], 'hap1': [], 'hap2': [], 'chrom': [], 'start_cm': [],
           'end_cm': []}
    for k in range(n):
        for c in range(1, 6):
            tab['id1'].append('c%02d' % k), tab['id2'].append('p%02d' % k)
            tab['hap1'].append(0), tab['hap2'].append(1), tab['chrom'].append(str(c))
            tab['start_cm'].append(0.0), tab['end_cm'].append(L)
    tab = {k: np.array(v) for k, v in tab.items()}
    chrom_cm = {str(c): L for c in range(1, 6)}
    r = G.randomize_phase(tab, seed=2, switch_per_cm=0.01, chrom_cm=chrom_cm, min_cm=0.0)
    idx = G.SegmentIndex(r)
    rate, ch, span = MW.estimate_switch_rate(idx, [('c%02d' % k, 'p%02d' % k) for k in range(n)],
                                             min_cm=0.0)
    # both people's switches split the segment, only the child's flip its index
    assert 0.006 < rate < 0.014 and ch > 50


# ---- sides and lines -----------------------------------------------------------------------

def test_sides_and_lines_from_a_pedigree():
    # nodes: 0 grandmother, 1 grandfather, 2 P (their daughter), 3 A (P's sister), 4 Q,
    # 5 s1 and 6 s2 (children of P and Q), 7 A's husband, 8 C (A's child), 9 R, 10 J (child
    # of P and R), 11 another man, 12 Z (child of 0 and 11), 13 another woman, 14 Y (child of
    # 13 and 1)
    mo = np.array([-1, -1, 0, 0, -1, 2, 2, -1, 3, -1, 2, -1, 0, -1, 13])
    fa = np.array([-1, -1, 1, 1, -1, 4, 4, -1, 7, -1, 9, -1, 11, -1, 1])
    rows = [5, 6, 3, 0, 10, 8, 2, 12, 14]          # s1 s2 A GM J C P Z Y
    P = Sl.Partition.from_parents(mo, fa, rows)
    st = MW.Structure(P)
    s1, s2, A, GM, J, C, Pp, Z, Y = range(9)
    m1 = int(st.mother[s1])
    for x in (A, GM, J, C, Pp, Z, Y):
        assert st.side[(s1, x)] == m1, x
    assert st.side[(s1, s2)] == -1                 # full sibling: both parents
    assert st.side[(A, s1)] == -1                  # a niece is not sided from the aunt
    assert st.side[(Pp, s1)] == -1                 # a child is not sided
    assert st.side[(J, s1)] == int(st.mother[J])   # half-sibling through the mother
    assert st.rel[(s1, A)] == AV and st.rel[(s1, J)] == HS and st.rel[(s1, GM)] == GP
    assert st.nested(s1, A, J) and st.nested(s1, Z, A) and st.nested(s1, Y, A)
    assert not st.nested(s1, Z, Y)                 # half-aunts through either grandparent
    assert sorted(MW.sibships(P)) == [[s1, s2], [A, Pp]]   # A and P are sisters


# ---- small blocks ----------------------------------------------------------------------------

def _lib():
    return Lb.load(PROFILE)


def make_case(sex, year, pairs, seg, n_extra=40, seed=0):
    """(layer-1 result, layer 2, block of person 0, Multiway) for hand-made pairs and a
    hand-made segments table over the people 0.. (ids 'p00', ...)."""
    rng = np.random.default_rng(seed)
    n = len(sex)
    ids = np.array(['p%02d' % i for i in range(n + n_extra)])
    sex = list(sex) + rng.integers(0, 2, n_extra).tolist()
    year = list(year) + rng.integers(1930, 2000, n_extra).astype(float).tolist()
    st = {'ibd1': [], 'ibd2': []}
    a, b = [], []
    for i, j, c in pairs:
        m = _lib().mean(c) if isinstance(c, str) else c
        a.append(ids[min(i, j)])
        b.append(ids[max(i, j)])
        for k in st:
            st[k].append(m[k])
    ps = {'id1': np.array(a), 'id2': np.array(b), 'profile': np.full(len(a), 'segments'),
          'ibd1': np.array(st['ibd1']), 'ibd2': np.array(st['ibd2'])}
    ind = {'iid': ids, 'sex': S.sex_int8_to_names(np.array(sex, np.int8)),
           'birth_year': np.array(year, float)}
    inp = S.PedInput(individuals=ind, pair_summary=ps, profiles={'segments': PROFILE},
                     universe={'iid': ids}).validate()
    res = Pa.infer_pairs(inp, learn=False)
    L2 = Sk.build(res, inp.individuals)
    tab = {'id1': [], 'id2': [], 'hap1': [], 'hap2': [], 'chrom': [], 'start_cm': [],
           'end_cm': []}
    for i, j, h1, h2, c, s0, e0 in seg:
        tab['id1'].append(ids[i]), tab['id2'].append(ids[j]), tab['hap1'].append(h1)
        tab['hap2'].append(h2), tab['chrom'].append(str(c)), tab['start_cm'].append(s0)
        tab['end_cm'].append(e0)
    tab = {k: np.array(v) for k, v in tab.items()}
    mw = MW.Multiway(G.SegmentIndex(tab), ids, MW.MultiwayParams(), min_cm=3.0)
    return res, L2, int(L2.block_of[0]), mw


def _two_relatives(hap2, unphased=False, overlap=False):
    """Person 0 and two second-degree relatives 1 and 2 that are not related to each other;
    1 shares with 0 on 0's haplotype 0 of chromosomes 1..10, 2 on hap2."""
    seg = []
    for c in range(1, 11):
        h1, h2 = (-1, -1) if unphased else (0, hap2)
        seg.append((0, 1, h1, 0 if not unphased else -1, c, 10.0, 60.0))
        s2 = (30.0, 90.0) if overlap else (70.0, 120.0)
        seg.append((0, 2, h2, 0 if not unphased else -1, c) + s2)
    return make_case([1, 0, 1], [1990, NAN, NAN], [(0, 1, SECOND), (0, 2, SECOND)], seg)


def test_phase_places_two_relatives_on_one_side_or_two():
    for hap2, want in ((0, 0), (1, 1)):          # same haplotype -> same side, else not
        res, L2, b, mw = _two_relatives(hap2)
        wide = Se.search_block(L2, res, b, delta=MW.DEFAULT_SEARCH_DELTA)
        base = MW.rescore_block(L2, res, wide, None)
        ev = mw.block(L2, b)
        got = MW.rescore_block(L2, res, wide, ev)
        p0 = MW.side_probabilities(base, 0, 1, 2)
        p1 = MW.side_probabilities(got, 0, 1, 2)
        # the pairs alone favor two sides (one side needs half relatives or a grandparent
        # couple); phase decides
        assert p0[1] > 0.9 and p0[0] < 0.1
        assert p1[want] > 0.999, (hap2, p0, p1)
        assert all('side' in h.multiway for h in got.hypotheses)


def test_overlap_rules_out_disjoint_lines_on_one_side():
    """Unphased: two relatives whose sharing with 0 overlaps cannot reach 0 through one parent
    by two disjoint lines (Bonsai's test)."""
    res, L2, b, mw = _two_relatives(0, unphased=True, overlap=True)
    assert not mw.phased
    wide = Se.search_block(L2, res, b, delta=MW.DEFAULT_SEARCH_DELTA)
    ev = mw.block(L2, b)

    def disjoint_same(br):
        p = 0.0
        for h in br.hypotheses:
            st = MW.Structure(h.partition)
            s1, s2 = st.side.get((0, 1), -1), st.side.get((0, 2), -1)
            if s1 >= 0 and s1 == s2 and not st.nested(0, 1, 2):
                p += h.p
        return p
    base = MW.rescore_block(L2, res, wide, None)
    got = MW.rescore_block(L2, res, wide, ev)
    assert disjoint_same(base) > 0.01
    assert disjoint_same(got) < 0.05 * disjoint_same(base)
    # without an overlap the test says nothing
    res, L2, b, mw = _two_relatives(0, unphased=True, overlap=False)
    wide = Se.search_block(L2, res, b, delta=MW.DEFAULT_SEARCH_DELTA)
    got = MW.rescore_block(L2, res, wide, mw.block(L2, b))
    base = MW.rescore_block(L2, res, wide, None)
    assert abs(disjoint_same(got) - disjoint_same(base)) < 1e-9


def _sibship_case(shift):
    """Full siblings 0 and 1 and a second-degree relative 2 of both (type open): 2's sharing
    with each sibling covers half the genome, overlapping by 0.5 - shift of it (psi = 4 (0.5
    - shift))."""
    mw0 = MW.SibshipLibrary.load(3.0)
    Gcm = mw0.genome_cm
    seg = [(2, 0, -1, -1, 1, 0.0, 0.5 * Gcm), (2, 1, -1, -1, 1, shift * Gcm, (0.5 + shift) * Gcm)]
    return make_case([1, 0, 1], [1990, 1992, NAN],
                     [(0, 1, FS_NOSEG), (0, 2, SECOND), (1, 2, SECOND)], seg)


def test_sibship_tells_an_aunt_from_a_grandparent():
    for shift, av in ((0.125, True), (0.25, False)):      # psi 1.5 (aunt) or 1 (grandparent)
        res, L2, b, mw = _sibship_case(shift)
        wide = Se.search_block(L2, res, b, delta=MW.DEFAULT_SEARCH_DELTA)
        base = MW.rescore_block(L2, res, wide, None)
        got = MW.rescore_block(L2, res, wide, mw.block(L2, b))
        r = int(np.flatnonzero(((res.data.row1 == 0) & (res.data.row2 == 2)) |
                               ((res.data.row1 == 2) & (res.data.row2 == 0)))[0])
        fwd = res.data.row1[r] == 0
        code = AV if fwd else 'u1v2a2'
        k = res.codes.index(code)
        p0, p1 = base.pair_post[r][k], got.pair_post[r][k]
        assert 0.05 < p0 < 0.95
        if av:
            assert p1 > 0.95, (p0, p1)
        else:
            assert p1 < 0.05, (p0, p1)
        # the degree is the pairs' business: second-degree mass unchanged
        from falconer.ped_impute import types as T
        d2 = [q for q, c in enumerate(res.codes) if T.get_type(c).degree == 2]
        assert abs(base.pair_post[r][d2].sum() - got.pair_post[r][d2].sum()) < 1e-3


def test_library_terms():
    lib = MW.SibshipLibrary.load(3.0)
    for k in (2, 3, 6, 9):
        # against the mixture of the degree's four types, at most log 4 can be gained
        assert math.log(4) >= lib.term(AV, k, 1.5) > 1.3 and lib.term(GP, k, 1.5) < -3
        assert lib.term(GP, k, 1.0) > 0 and lib.term(AV, k, 1.0) < -5
        # third degree: every type predicts psi near 2, so the term is small
        assert abs(lib.term('u2v2a2', k, 2.0)) < 0.5
    assert lib.term('u2v2a4', 3, 1.2) == 0.0          # not in the library: no information
    assert np.isnan(MW.sibship_psi([G._empty(), G._empty()], 100.0)[0])


def test_no_evidence_reproduces_the_search():
    res, L2, b, mw = _two_relatives(0)
    br = Se.search_block(L2, res, b)
    again = MW.rescore_block(L2, res, br, None)
    assert again.n_pedigrees == br.n_pedigrees
    for r in br.pair_post:
        assert np.allclose(again.pair_post[r], br.pair_post[r], atol=1e-12)
    assert abs(again.residual - br.residual) < 1e-12
    l3 = MW.infer_pedigrees(L2, res, None, blocks=[b], search_delta=Se.DEFAULT_DELTA)
    assert np.allclose(l3.post[list(br.pair_post)], np.array(list(br.pair_post.values())))


def test_side_model_counts_concordant_chromosomes():
    # two relatives on one haplotype of a chromosome: log 2 minus the segment-error cost
    e = 0.01
    st1, en1 = np.array([10.0]), np.array([10.0])
    st2, en2 = np.array([10.0, 50.0]), np.array([10.0, 50.0])
    st_far, en_far = np.array([10.0, 400.0]), np.array([10.0, 400.0])
    same2 = np.array([True, False])
    one = float(MW._forward(st1, en1, np.array([[0]]), np.array([True]), e, 0.0, 0.0, 0.01, 0.0)[0])
    both = float(MW._forward(st2, en2, np.array([[0, 0]]), same2, e, 0.0, 0.0, 0.01, 0.0)[0])
    assert abs((both - 2 * one) - math.log(2 * ((1 - e) ** 2 + e ** 2))) < 1e-12
    # with switch errors the information decays with distance
    near = float(MW._forward(st2, en2, np.array([[0, 0]]), same2, e, 0.01, 0.01, 0.02, 0.0)[0]) - 2 * one
    far = float(MW._forward(st_far, en_far, np.array([[0, 0]]), same2, e, 0.01, 0.01, 0.02, 0.0)[0]) - 2 * one
    assert 0 < far < near < math.log(2)
    # retired 'search' mode raises ValueError; sided_code checks
    assert MW.sided_code('u1v1a1') and MW.sided_code('u2v0a1') and not MW.sided_code('u0v2a1')
    res, L2, b, mw = _two_relatives(0)
    try:
        MW.infer_pedigrees(L2, res, mw, blocks=[b], mode='search')
        raise AssertionError('expected ValueError')
    except ValueError:
        pass


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)


def test_block_cut_scores_glued_pedigrees_with_the_set_level_terms():
    """Person 0 and two unrelated second-degree relatives, split at 0 by
    `dense.solve_block_cut`: the side term, which needs both relatives at once, is in the
    glued pedigrees' scores, which equal those of the block searched whole (`rescore_block`),
    pedigree by pedigree, and phase places the two relatives as it does there."""
    for hap2, want in ((0, 0), (1, 1)):
        res, L2, b, mw = _two_relatives(hap2)
        kw = dict(delta=MW.DEFAULT_SEARCH_DELTA, switch_per_cm=0.0)
        L3x = MW.infer_pedigrees(L2, res, mw, **kw)
        L3b = MW.infer_pedigrees(L2, res, mw, dense_kw={
            'max_people': 2, 'max_uncertain': 10, 'cousin_fallback': False,
            'block_cut': True}, **kw)
        brx, brb = L3x.blocks[b], L3b.blocks[b]
        assert brb.stats.get('block_cut') and not brx.stats.get('block_cut')
        ex = {h.partition.canonical_key(): h.log_score for h in brx.hypotheses}
        for h in brb.hypotheses:
            k = h.partition.canonical_key()
            assert k in ex and abs(h.log_score - ex[k]) < 1e-6, (hap2, h.log_score, ex.get(k))
            assert 'side' in h.multiway
        assert MW.side_probabilities(brb, 0, 1, 2)[want] > 0.999
