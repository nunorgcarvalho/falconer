#!/usr/bin/env python3
"""falconer.ped_impute mates and in-laws layer (`mates`; docs/ped_impute_mates.md).

Checks:
  * the likelihood ratio and absence term have the closed forms of the module notes;
  * co-parent pairs are read off a partition, latent children included;
  * layer 3: two mates both second-degree to a person (grandparent couple or relatives on two
    sides): the listed link multiplies the odds of the co-parent pedigrees by exactly Lambda,
    a missing link of two listable people by 1 - recall, and nothing for unlistable people;
    in mode 'search' and with the dense driver as well;
  * the match-pattern option: patterns from the key columns, and a missing link moves the odds
    by exactly LR(pattern), nothing for an unknown key, and the pattern ratio of a listed pair
    with pattern_listed;
  * without a mates table every output is unchanged (bit-identical);
  * outputs: mate_pairs, mate_offspring, inlaws (named classes, two-edge paths, mates outside
    the cohort) and networks validate and have the expected rows and probabilities;
  * a pair layer 1 calls relatives is marked 'related' and left out of the term;
  * a windowed block's co-parents through a latent child reach `window_coparents`,
    `mates.coparent_posteriors` and `mate_pairs` with the window's marginal.
Simulated data only.

    python3 tests/api/test_ped_impute_mates.py        (or: pytest tests/api)
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import test_ped_impute_search as TP  # noqa: E402
from falconer.ped_impute import mates as Mt, multiway as MW, outputs as O  # noqa: E402
from falconer.ped_impute import schema as S, search as Se, slots as Sl  # noqa: E402

NAN = np.nan
PAR, FS = TP.PAR, TP.FS
# 0 a person born 1990; 1 (male) and 2 (female), born around 1940, each second-degree to 0
GP_CASE = ([0, 1, 0], [1990, 1940, 1942], [(0, 1, TP.SECOND), (0, 2, TP.SECOND)])


def _mates_table(pairs, p=0.95):
    a = np.array([min(x, y) for x, y in pairs])
    b = np.array([max(x, y) for x, y in pairs])
    return {'id1': a, 'id2': b, 'p_mate': np.full(a.size, p)}


def _gp(listed=True, listable=False, params=None, keys=None, **kw):
    inp = TP.make_input(*GP_CASE, n_extra=30)
    ids = inp.individuals['iid']
    res = TP.Pa.infer_pairs(inp, learn=False)
    L2 = TP.Sk.build(res, inp.individuals)
    me = None
    if listed is not None:
        mt = _mates_table([(ids[1], ids[2])] if listed else [(ids[3], ids[4])])
        lab = np.full(ids.size, bool(listable))
        me = Mt.MateEvidence(ids, mt, lab, params, keys)
    kw.setdefault('delta', MW.DEFAULT_SEARCH_DELTA)       # exact odds: nothing trimmed
    L3 = MW.infer_pedigrees(L2, res, None, mates=me, **kw)
    return inp, res, L2, L3, me


def _p_co(L2, L3, i=1, j=2):
    b = int(L2.block_of[0])
    br = L3.blocks[b]
    reps = list(L2.blocks[b].reps)
    key = (reps.index(i), reps.index(j))
    return sum(h.p for h in br.hypotheses if tuple(sorted(key)) in Mt.coparent_pairs(h.partition))


def _odds(p):
    return p / (1 - p)


def test_closed_forms():
    m = Mt.MateParams()
    r = m.q / ((1 - m.q) * m.eps)
    assert abs(float(m.log_lr(0.95)) - math.log(0.05 + 0.95 * r)) < 1e-12
    assert abs(float(m.log_lr(1.0)) - math.log(r)) < 1e-12
    assert abs(m.log_absence() - math.log(0.4)) < 1e-12
    assert Mt.MateParams(absence=False).log_absence() == 0.0
    assert 5.0 < float(m.log_lr(0.95)) < 5.2


def test_coparent_pairs_include_latent_children():
    # 0's mother's parents are people 1 (female) and 2 (male): co-parents through a latent class
    P = Sl.Partition(3, np.array([0, 0, 1], np.int8), np.full(3, NAN))
    P.identify(P.slot(0, 'MM'), P.slot(1, ''))
    P.identify(P.slot(0, 'MF'), P.slot(2, ''))
    assert Mt.coparent_pairs(P) == {(1, 2)}
    Q = Sl.Partition(3, np.array([0, 0, 1], np.int8), np.full(3, NAN))
    Q.identify(Q.slot(0, 'MM'), Q.slot(1, ''))
    Q.identify(Q.slot(0, 'FF'), Q.slot(2, ''))
    assert Mt.coparent_pairs(Q) == set()


def test_listed_link_multiplies_coparent_odds():
    _, _, L2, L0, _ = _gp(listed=None)
    p0 = _p_co(L2, L0)
    assert 0.05 < p0 < 0.95
    _, _, L2b, L1, me = _gp(listed=True)
    p1 = _p_co(L2b, L1)
    lam = float(me.params.log_lr(0.95))
    assert abs(math.log(_odds(p1)) - math.log(_odds(p0)) - lam) < 1e-4
    assert p1 > 0.95


def test_absence_term_only_for_listable_people():
    # the binary absence term (the option since D-0228 made 'pattern' the default)
    binary = Mt.MateParams(absence_model='binary')
    _, _, L2, L0, _ = _gp(listed=None)
    p0 = _p_co(L2, L0)
    _, _, L2a, La, _ = _gp(listed=False, listable=True, params=binary)
    pa = _p_co(L2a, La)
    assert abs(math.log(_odds(pa)) - math.log(_odds(p0)) - math.log(0.4)) < 1e-4
    _, _, L2b, Lb, _ = _gp(listed=False, listable=False, params=binary)
    assert abs(_p_co(L2b, Lb) - p0) < 1e-12
    for r in (0.4, 0.5):
        _, _, L2c, Lc, _ = _gp(listed=False, listable=True,
                               params=Mt.MateParams(recall=r, absence_model='binary'))
        pc = _p_co(L2c, Lc)
        assert abs(math.log(_odds(pc)) - math.log(_odds(p0)) - math.log(1 - r)) < 1e-4


def _keys(n, home1, home2, date1, date2, area=('a', 'a'), center=('c', 'c')):
    k = {c: np.array(['u%d' % i for i in range(n)], dtype=object)
         for c in ('mate_home', 'mate_area', 'mate_center', 'mate_date')}
    for c, (v1, v2) in (('mate_home', (home1, home2)), ('mate_date', (date1, date2)),
                        ('mate_area', area), ('mate_center', center)):
        k[c][1], k[c][2] = v1, v2
    return k


def test_pair_pattern():
    k = _keys(3, 'h', 'h', 'd', 'd')
    f = lambda k: Mt.pair_pattern(k['mate_home'], k['mate_area'], k['mate_center'],  # noqa: E731
                                  k['mate_date'], 1, 2)
    assert f(k) == 'same_day'
    assert f(_keys(3, 'h', 'h', 'd', 'e')) == 'same_home'
    assert f(_keys(3, 'h', 'h', 'd', 'd', area=('a', 'b'))) == 'same_cell'
    assert f(_keys(3, 'h', 'h', 'd', 'e', center=('c', 'x'))) == 'same_cell'
    assert f(_keys(3, 'h', 'g', 'd', 'd')) == 'apart'
    assert f(_keys(3, '', 'g', 'd', 'd')) is None
    assert f(_keys(3, 'h', 'h', 'd', '')) is None
    try:
        Mt.MateParams(absence_model='other')
    except ValueError:
        pass
    else:
        raise AssertionError('bad absence_model accepted')
    try:
        Mt.MateParams(absence_model='pattern', pattern_log_lr={'apart': -1.0})
    except ValueError:
        pass
    else:
        raise AssertionError('incomplete pattern_log_lr accepted')
    assert set(Mt.PATTERN_LOG_LR) == set(Mt.PATTERNS)


def test_pattern_absence_term():
    _, _, L2, L0, _ = _gp(listed=None)
    p0 = _p_co(L2, L0)
    n = L2.block_of.size
    prm = Mt.MateParams(absence_model='pattern')
    for home2, date2, pat in (('h', 'd', 'same_day'), ('h', 'e', 'same_home'),
                              ('g', 'd', 'apart')):
        _, _, L2a, La, _ = _gp(listed=False, listable=True, params=prm,
                               keys=_keys(n, 'h', home2, 'd', date2))
        d = math.log(_odds(_p_co(L2a, La))) - math.log(_odds(p0))
        assert abs(d - Mt.PATTERN_LOG_LR[pat]) < 1e-4, pat
    # an unknown key, or no keys at all: no term
    for keys in (_keys(n, '', 'h', 'd', 'd'), None):
        _, _, L2b, Lb, _ = _gp(listed=False, listable=True, params=prm, keys=keys)
        assert abs(_p_co(L2b, Lb) - p0) < 1e-12
    # unlistable people: no term whatever the keys
    _, _, L2c, Lc, _ = _gp(listed=False, listable=False, params=prm,
                           keys=_keys(n, 'h', 'h', 'd', 'e'))
    assert abs(_p_co(L2c, Lc) - p0) < 1e-12
    # a listed pair keeps log Lambda, or takes the 'listed' ratio with pattern_listed
    _, _, L2d, Ld, me = _gp(listed=True, params=prm, keys=_keys(n, 'h', 'h', 'd', 'd'))
    d = math.log(_odds(_p_co(L2d, Ld))) - math.log(_odds(p0))
    assert abs(d - float(me.params.log_lr(0.95))) < 1e-4
    prm2 = Mt.MateParams(absence_model='pattern', pattern_listed=True)
    _, _, L2e, Le, _ = _gp(listed=True, params=prm2)
    d = math.log(_odds(_p_co(L2e, Le))) - math.log(_odds(p0))
    assert abs(d - Mt.PATTERN_LOG_LR['listed']) < 1e-4


def test_plain_driver():
    kw = {'driver': 'plain'}
    _, _, L2, L0, _ = _gp(listed=None, **kw)
    _, _, L2b, L1, me = _gp(listed=True, **kw)
    d = math.log(_odds(_p_co(L2b, L1))) - math.log(_odds(_p_co(L2, L0)))
    assert abs(d - float(me.params.log_lr(0.95))) < 1e-4, kw


def test_no_mates_is_unchanged():
    inp = TP.make_input(*GP_CASE, n_extra=30)
    res = TP.Pa.infer_pairs(inp, learn=False)
    L2 = TP.Sk.build(res, inp.individuals)
    a = O.assemble(res, L2, MW.infer_pedigrees(L2, res, None), individuals=inp.individuals)
    b = O.assemble(res, L2, MW.infer_pedigrees(L2, res, None, mates=None),
                   individuals=inp.individuals)
    for k in a.pairs:
        assert np.array_equal(a.pairs[k], b.pairs[k])
    assert np.array_equal(a.pedigree_weights['p'], b.pedigree_weights['p'])
    assert a.inlaws is None and a.mate_pairs is None


def test_windowed_latent_coparents_reach_the_outputs():
    """A block over budget is windowed: its pedigree tables hold only the skeleton, so the
    grandparent couple (co-parents through a latent child) reads 0 there; the window's
    co-parent marginal reaches `window_coparents` and `mate_pairs.p_coparent`, and equals the
    exact search's when the window holds the whole block."""
    inp, res, L2, L3x, me = _gp(listed=True)
    p_exact = _p_co(L2, L3x)
    ids = inp.individuals['iid']
    dkw = {'max_people': 2, 'window_people': 3, 'cousin_fallback': False, 'block_cut': False}
    L3w = MW.infer_pedigrees(L2, res, None, mates=me, delta=MW.DEFAULT_SEARCH_DELTA,
                             dense_kw=dkw)
    assert L3w.windows and not L3w.blocks
    assert L3w.coparent_summary['n_pairs'] >= 1
    v = L3w.coparents[(1, 2)]
    assert abs(v['p'] - p_exact) < 1e-9 and abs(v['p_latent'] - p_exact) < 1e-9
    assert v['n_windows'] >= 1 and v['p_min'] <= v['p'] <= v['p_max']
    r = O.assemble(res, L2, L3w, individuals=inp.individuals, mates=me)
    r.validate()
    cop, _ = Mt._pedigree_coparents(r)
    b = int(L2.block_of[1])
    a_, c_ = sorted((ids[1], ids[2]))
    assert cop.get((b, a_, c_), 0.0) == 0.0               # the skeleton has no such couple
    w = r.window_coparents
    k = (w['id1'] == a_) & (w['id2'] == c_)
    assert k.sum() == 1 and abs(w['p'][k][0] - p_exact) < 1e-9
    post, src = Mt.coparent_posteriors(r)
    assert abs(post[(b, a_, c_)] - p_exact) < 1e-9 and src[(b, a_, c_)] == 'windows'
    mp = r.mate_pairs
    k = (mp['id1'] == a_) & (mp['id2'] == c_) & (mp['source'] == 'listed')
    assert abs(mp['p_coparent'][k][0] - p_exact) < 1e-9
    assert r.diagnostics['mates']['n_listed_coparent_from_windows'] == 1
    # searched exactly, the pedigree tables are used as they are and no window table is made
    rx = O.assemble(res, L2, L3x, individuals=inp.individuals, mates=me)
    assert rx.window_coparents is None
    post, src = Mt.coparent_posteriors(rx)
    assert abs(post[(b, a_, c_)] - p_exact) < 1e-9 and src[(b, a_, c_)] == 'pedigrees'
    # with the block-cut decomposition (the default) the block is cut at the grandchild, not
    # windowed: the glued full-block pedigrees carry the couple, read from the pedigree tables
    L3c = MW.infer_pedigrees(L2, res, None, mates=me, delta=MW.DEFAULT_SEARCH_DELTA,
                             dense_kw={'max_people': 2, 'cousin_fallback': False})
    assert not L3c.windows
    rc = O.assemble(res, L2, L3c, individuals=inp.individuals, mates=me)
    assert rc.window_coparents is None
    post, src = Mt.coparent_posteriors(rc)
    assert post[(b, a_, c_)] > 0.5 and src[(b, a_, c_)] == 'pedigrees'


# ---- outputs ----------------------------------------------------------------------------------

# 0, 1 full sibs; 2 their father; 3 mate of 1; 4 mate of 0; 'zz_out' (outside) mate of 2
FAM = ([1, 0, 1, 1, 0], [1975, 1978, 1948, 1976, 1974],
       [(0, 1, FS), (0, 2, 'u0v1a1'), (1, 2, 'u0v1a1')])


def _fam_result():
    inp = TP.make_input(*FAM, n_extra=20)
    ids = inp.individuals['iid']
    res = TP.Pa.infer_pairs(inp, learn=False)
    L2 = TP.Sk.build(res, inp.individuals)
    mt = _mates_table([(ids[1], ids[3]), (ids[0], ids[4]), (ids[2], 'zz_out')])
    me = Mt.MateEvidence(ids, mt, np.ones(ids.size, bool))
    L3 = MW.infer_pedigrees(L2, res, None, mates=me)
    r = O.assemble(res, L2, L3, individuals=inp.individuals, mates=me)
    return ids, r


def _rows(t, i, j):
    a, b = (i, j) if i < j else (j, i)
    k = (t['id1'] == a) & (t['id2'] == b)
    return {(c, p): x for c, p, x in zip(t['class'][k], t['path'][k], t['p'][k])}


def test_outputs_classes():
    ids, r = _fam_result()
    r.validate()
    mp = r.mate_pairs
    assert set(mp['status'].tolist()) == {'ok', 'outside'}
    assert (mp['source'] == 'listed').sum() == 3
    il = r.inlaws
    # 3 is a sibling-in-law of 0 (3's mate's full sib) with probability about 0.95 x P(FS)
    rows = _rows(il, ids[3], ids[0])
    assert any(c == 'sibling_in_law' for c, _ in rows)
    assert 0.9 < max(rows.values()) <= 0.95 + 1e-9
    # 2 is 3's parent-in-law: the row starts at the smaller id (2), so it reads child_in_law
    assert ids[2] < ids[3]
    assert any(c == 'child_in_law' for c, _ in _rows(il, ids[3], ids[2]))
    # the outside mate is a step-parent of 0 and 1
    st = _rows(il, ids[0], 'zz_out')
    assert any(c in ('step_parent', 'step_child') for c, _ in st)
    # 3 and 4 (the two siblings' mates) are joined by two mate edges through the sibs
    two = _rows(il, ids[3], ids[4])
    assert any(c == 'co_sibling_in_law' for c, _ in two)
    assert (il['n_mate_edges'][il['class'] == 'co_sibling_in_law'] == 2).all()
    # the outside mate and 4: two edges through 2's offspring (affinal_2edge), labeled
    assert set(il['class']) >= {'sibling_in_law', 'child_in_law', 'co_sibling_in_law', 'affinal_2edge'}
    # networks: the family, both mates and the outside mate in one network
    net = r.networks
    k = dict(zip(net['iid'].tolist(), net['network'].tolist()))
    assert len({k[ids[0]], k[ids[3]], k[ids[4]], k['zz_out']}) == 1
    assert int(net['n_mate_edges'][net['iid'] == ids[0]][0]) == 3
    # mate_offspring: 0 and 1 are 2's offspring, not the outside mate's (unknown: marginals)
    mo = r.mate_offspring
    assert set(mo['offspring'].tolist()) >= {ids[0], ids[1]}
    assert r.diagnostics['mates']['n_listed'] == 3


def test_related_pair_is_left_out():
    inp = TP.make_input(*GP_CASE, n_extra=30)
    ids = inp.individuals['iid']
    res = TP.Pa.infer_pairs(inp, learn=False)
    L2 = TP.Sk.build(res, inp.individuals)
    me = Mt.MateEvidence(ids, _mates_table([(ids[0], ids[1])]), None).prepare(L2, res)
    assert me.status[0] == 'related' and me.lam == {}


def test_genetic_coparents_become_edges():
    # trio: 0 the offspring of 1 (female) and 2 (male); no mates listed
    inp = TP.make_input([0, 0, 1], [1980, 1950, 1948], [(0, 1, PAR), (0, 2, PAR)], n_extra=20)
    ids = inp.individuals['iid']
    res = TP.Pa.infer_pairs(inp, learn=False)
    L2 = TP.Sk.build(res, inp.individuals)
    me = Mt.MateEvidence(ids, _mates_table([(ids[5], ids[6])]), None)
    L3 = MW.infer_pedigrees(L2, res, None, mates=me)
    r = O.assemble(res, L2, L3, individuals=inp.individuals, mates=me)
    mp = r.mate_pairs
    g = mp['source'] == 'genetic'
    assert g.sum() == 1 and mp['p_coparent'][g][0] > 0.99
    mo = r.mate_offspring
    k = mo['source'] == 'genetic'
    assert mo['offspring'][k].tolist() == [ids[0]] and mo['p_both'][k][0] > 0.99


def main():
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)


if __name__ == '__main__':
    main()


def test_block_cut_scores_glued_pedigrees_with_the_mate_terms():
    """A block split by `dense.solve_block_cut` at the grandchild (a cut vertex between the
    two grandparent pieces): the glued pedigrees carry the whole block's mate terms, so their
    log scores equal those of the block searched whole, pedigree by pedigree, and the
    co-parent pedigree keeps its weight."""
    inp, res, L2, L3x, me = _gp(listed=True)
    dkw = {'max_people': 2, 'max_uncertain': 10, 'cousin_fallback': False, 'block_cut': True}
    L3b = MW.infer_pedigrees(L2, res, None, mates=me, delta=MW.DEFAULT_SEARCH_DELTA,
                             dense_kw=dkw)
    b = int(L2.block_of[0])
    brb, brx = L3b.blocks[b], L3x.blocks[b]
    assert brb.stats.get('block_cut') and brb.stats['n_pieces'] == 2
    ex = {h.partition.canonical_key(): h.log_score for h in brx.hypotheses}
    assert brb.hypotheses[0].partition.canonical_key() == brx.hypotheses[0].partition.canonical_key()
    for h in brb.hypotheses:
        k = h.partition.canonical_key()
        assert k in ex and abs(h.log_score - ex[k]) < 1e-6
        assert 'mates' in h.multiway
    assert abs(_p_co(L2, L3b) - _p_co(L2, L3x)) < 0.01
