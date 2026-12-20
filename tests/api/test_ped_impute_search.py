#!/usr/bin/env python3
"""falconer.ped_impute layer 3 (search.py) and the joint birth-year model: the fixed small
cases of design section 9, the search against an independent enumeration, pair types on a
quotient, and the output tables.  Pair evidence is hand-made from the `segments` library's
means (second-degree pairs without a segment count, so their type is open); layer 1 runs with
the default sample values.  The check on popstatgensim cohorts is
`ped_impute/sim/check_search.py`.

    python3 tests/api/test_ped_impute_search.py        (or: pytest tests/api)
"""
import itertools
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.ped_impute import ages as A, library as Lb, pairs as Pa  # noqa: E402
from falconer.ped_impute import schema as S, search as Se, skeleton as Sk  # noqa: E402
from falconer.ped_impute import slots as Sl  # noqa: E402

NAN = np.nan
PROFILE = S.EvidenceProfile(tool='simulated', mode='exact', min_cm=3.0, map='sex-averaged',
                            inclusion_rule='n_seg_merged>=1')
SECOND = {'ibd1': 0.5, 'ibd2': 0.0016, 'n_seg_merged': NAN}       # HS, GP or AV
THIRD = {'ibd1': 0.25, 'ibd2': 0.0016, 'n_seg_merged': NAN}
FS_NOSEG = {'ibd1': 0.5, 'ibd2': 0.25, 'n_seg_merged': NAN}
PO_NOSEG = {'ibd1': 1.0, 'ibd2': 0.0016, 'n_seg_merged': NAN}
_LIB = {}


def _lib():
    if 'lib' not in _LIB:
        _LIB['lib'] = Lb.load(PROFILE)
    return _LIB['lib']


def make_input(sex, year, pairs, n_extra=40, seed=0, cohort_years=True):
    """A PedInput: the people of the case, then n_extra unrelated people with birth years
    (the cohort's distribution h), and the listed pairs with statistics at the library's
    means of a type, or as given."""
    rng = np.random.default_rng(seed)
    n = len(sex)
    ids = np.array(['p%02d' % i for i in range(n + n_extra)])
    sex = list(sex) + rng.integers(0, 2, n_extra).tolist()
    year = list(year) + rng.integers(1930, 2000, n_extra).astype(float).tolist()
    if not cohort_years:                          # nobody in the cohort has a birth year
        year = [NAN] * len(year)
    st = {'ibd1': [], 'ibd2': [], 'n_seg_merged': []}
    a, b = [], []
    for i, j, c in pairs:
        m = _lib().mean(c) if isinstance(c, str) else c
        a.append(ids[min(i, j)])                  # canonical pairs (statistics symmetric)
        b.append(ids[max(i, j)])
        for k in st:
            st[k].append(m[k])
    ps = {'id1': np.array(a), 'id2': np.array(b), 'profile': np.full(len(a), 'segments'),
          'ibd1': np.array(st['ibd1']), 'ibd2': np.array(st['ibd2'])}
    nseg = np.array(st['n_seg_merged'], float)
    if not np.isnan(nseg).any():
        ps['n_seg_merged'] = np.rint(nseg).astype(np.int64)
    ind = {'iid': ids, 'sex': S.sex_int8_to_names(np.array(sex, np.int8)),
           'birth_year': np.array(year, float)}
    return S.PedInput(individuals=ind, pair_summary=ps, profiles={'segments': PROFILE},
                      universe={'iid': ids}).validate()


def case(sex, year, pairs, **kw):
    """(layer-1 result, layer 2, block id of person 0)."""
    inp = make_input(sex, year, pairs, **kw)
    res = Pa.infer_pairs(inp, learn=False)
    L2 = Sk.build(res, inp.individuals)
    return res, L2, int(L2.block_of[0])


def row_of(res, i, j):
    """(layer-1 row of the pair (i, j), True when the row reads it from i's side)."""
    r1, r2 = res.data.row1, res.data.row2
    k = np.flatnonzero(((r1 == i) & (r2 == j)) | ((r1 == j) & (r2 == i)))
    assert k.size == 1
    return int(k[0]), bool(r1[k[0]] == i)


def p_of(res, post, i, j, code):
    """Probability of `code` (j is i's ...) for the pair (i, j) in a posterior row."""
    from falconer.ped_impute import types as T
    r, fwd = row_of(res, i, j)
    return float(post[r][res.codes.index(code if fwd else T.reverse(code))])


PAR, FS, HS, GP, AV = 'u1v0a1', 'u1v1a2', 'u1v1a1', 'u2v0a1', 'u2v1a2'
N_FOUR = 14          # pedigrees of the four-person case (enumeration)


# ---- one pair: layer 3 reproduces layer 1 ---------------------------------------------------

def test_two_people_reproduce_layer1():
    res, L2, b = case([1, 0], [1980, 1950], [(0, 1, SECOND)])
    br = Se.search_block(L2, res, b, eps_cand=0.0, delta=np.inf)
    r = row_of(res, 0, 1)[0]
    # identical up to layer 1's renormalization of the parent-offspring gap (none here)
    assert np.allclose(br.pair_post[r], res.post[r], atol=1e-9)
    assert br.residual == 0.0 and not br.approximate
    # with a parent-offspring pair the truncation at the minimum parental age differs by
    # P(gap >= 13 years), under one percent (a gap of at least 26 years, since the
    # partition's age rule also bounds a grandparent's gap from below and layer 1's does not)
    res, L2, b = case([1, 0], [1980, 1950], [(0, 1, {'ibd1': 0.75, 'ibd2': 0.0016,
                                                      'n_seg_merged': NAN})])
    br = Se.search_block(L2, res, b, eps_cand=0.0, delta=np.inf)
    r = row_of(res, 0, 1)[0]
    assert np.abs(br.pair_post[r] - res.post[r]).max() < 0.01



def test_symmetric_structures_count_distinct_mirror_images():
    """Double first cousins have two mirror groups whose joint flip gives the same pedigree
    (2 distinct images, not 4): two people between first and double first cousins, in a
    cohort without birth years, get layer 1's posterior (the age term is the number of
    distinct images, log 2 for both types), with no $\\log 2$ excess for the double cousins."""
    x = {'ibd1': 0.32, 'ibd2': 0.035, 'n_seg_merged': NAN}
    res, L2, b = case([1, 0], [NAN, NAN], [(0, 1, x)], cohort_years=False)
    br = Se.search_block(L2, res, b, eps_cand=0.0, delta=np.inf)
    r = row_of(res, 0, 1)[0]
    assert p_of(res, res.post, 0, 1, 'u2v2a4') > 0.1 and p_of(res, res.post, 0, 1, 'u2v2a2') > 0.01
    assert np.allclose(br.pair_post[r], res.post[r], atol=1e-9)
    for h in br.hypotheses:
        if h.types.get((0, 1)) in ('u2v2a4', 'u2v2a2'):
            assert abs(h.ages - np.log(h.partition.multiplicity())) < 1e-12



def test_early_stop_keeps_the_greedy_seed():
    """The greedy seed sets the pruning floor; a search stopped early (`max_expand`, `beam`)
    after completing only worse pedigrees still keeps it, so the best kept pedigree scores at
    least the seed's."""
    res, L2, b = case([0, 1, 1, 0, 0], [1945, 1953, 1986, 1994, 1973],
                      [(0, 2, FS_NOSEG), (0, 3, SECOND), (1, 2, FS_NOSEG), (1, 3, FS_NOSEG),
                       (2, 4, SECOND)], n_extra=10)
    M = Se._Model(L2, res, b, Se._block_rows(L2, res).get(b, []))
    S_ = Se._Search(M)
    seed = Se._greedy_seed(S_, S_.finish(S_.root()), len(M.unc))
    br = Se.search_block(L2, res, b, max_expand=7, beam=2)
    assert br.approximate
    assert br.hypotheses[0].log_score >= seed.score - 1e-9
    assert seed.key in {h.partition.canonical_key() for h in br.hypotheses}


# ---- the fixed small cases of design section 9 -----------------------------------------------

def test_trio_orients_parent_offspring_without_ages():
    # 0 is the child of 1 (female) and 2 (male); no birth years for the trio
    res, L2, b = case([1, 0, 1], [NAN] * 3, [(0, 1, PAR), (0, 2, PAR)])
    for j in (1, 2):
        assert abs(p_of(res, res.post, 0, j, PAR) - 0.5) < 0.05       # pairwise: either way
    br = Se.search_block(L2, res, b)
    for j in (1, 2):
        assert p_of(res, br.pair_post, 0, j, PAR) > 0.999
    assert br.hypotheses[0].types == {(0, 1): PAR, (0, 2): PAR}


def test_cohort_without_birth_years_has_no_age_term():
    # the trio, in a cohort where nobody has a birth year: layer 3 orients parent-offspring from
    # the relatives alone, and every hypothesis's age term is the mirror-image multiplicity only
    # (the placeholder cohort distribution would otherwise pin the missing years together)
    res, L2, b = case([1, 0, 1], [NAN] * 3, [(0, 1, PAR), (0, 2, PAR)], cohort_years=False)
    assert not res.data.ages_known
    br = Se.search_block(L2, res, b)
    for j in (1, 2):
        assert p_of(res, br.pair_post, 0, j, PAR) > 0.999
    assert br.hypotheses[0].types == {(0, 1): PAR, (0, 2): PAR}
    for h in br.hypotheses:
        k = math.log2(math.exp(h.ages))
        assert abs(k - round(k)) < 1e-9 and round(k) >= 0, h.ages      # log of 2**k, no density
    # and with years in the cohort, the scores of the same case differ only through the ages
    res2, L22, b2 = case([1, 0, 1], [NAN] * 3, [(0, 1, PAR), (0, 2, PAR)])
    assert res2.data.ages_known
    br2 = Se.search_block(L22, res2, b2)
    assert br2.hypotheses[0].types == br.hypotheses[0].types


def test_second_degree_resolved_by_sampled_parent():
    # 1 is 0's mother; 2 is a second-degree relative of 0 and a full sibling of 1: an aunt
    res, L2, b = case([1, 0, 0], [1990, 1962, NAN],
                      [(0, 1, PAR), (0, 2, SECOND), (1, 2, FS_NOSEG)])
    assert p_of(res, res.post, 0, 2, AV) < 0.8
    br = Se.search_block(L2, res, b)
    assert p_of(res, br.pair_post, 0, 2, AV) > 0.999


def test_implied_relationship_with_no_row_is_rejected():
    # 1 is 0's mother; 2 is a second-degree relative of 0 with no row to 1.  On the mother's
    # side 2 would be 1's sibling, parent or child, a pair that is always listed: rejected,
    # so 2 is on the father's side in every kept pedigree
    res, L2, b = case([1, 0, 0], [1990, 1962, NAN], [(0, 1, PAR), (0, 2, SECOND)])
    br = Se.search_block(L2, res, b, delta=np.inf, beam=None)
    mass_mother_side = sum(h.p for h in br.hypotheses if (1, 2) in h.types)
    # the library's listing probability of a close pair is about 1 - 3e-5 (a floor from its
    # finite simulations), so the absent-pair term is about log(3e-5) per pair
    assert mass_mother_side < 1e-4
    assert len(br.hypotheses) > 3                 # the mother's side was there to be rejected
    assert sum(h.p for h in br.hypotheses if h.types.get((0, 2)) in (AV, GP, HS)) > 0.999


def test_relatives_on_opposite_sides():
    # 1 and 2 are second-degree relatives of 0 and unrelated to each other (no row)
    res, L2, b = case([1, 0, 1], [1990, NAN, NAN], [(0, 1, SECOND), (0, 2, SECOND)])
    br = Se.search_block(L2, res, b)
    assert all((1, 2) not in h.types for h in br.hypotheses)
    # in the best pedigree (both aunts or uncles) they hang from different parents of 0
    h = br.hypotheses[0]
    assert h.types[(0, 1)] == AV and h.types[(0, 2)] == AV
    P = h.partition
    q = P.quotient()
    side = []
    for j in (1, 2):
        mj = q.mother[q.node_of_row[j]]
        side.append([p for p in ('M', 'F') if q.mother[q.cls[P.slot(0, p)]] == mj])
    assert side[0] and side[1] and side[0] != side[1]


def _all_pairs(n):
    return [(a, b) for a in range(n) for b in range(a + 1, n)]


def _types_of(M, P):
    """{(a, b): type-space code} of every pair, from `Partition.pair_type`."""
    return {k: (P.pair_type(k[0], k[1], M.d_max) if P.relationship(*k)[0] != Se._CX else Se._CX)
            for k in _all_pairs(M.n)}


def _replay(M, H, types, roots):
    """(sum of generator priors, number of generators) of hypothesis H by the search order,
    or None when the search cannot reach H."""
    qh = H.quotient()
    st = None
    for R in roots:
        qr = R.quotient()
        pair = np.unique(qr.cls * qh.n_classes + qh.cls)
        if np.unique(pair // qh.n_classes).size == qr.n_classes:
            st = R
            break
    if st is None:
        return None
    G, ngen = 0.0, 0
    decided = []
    for t, d in enumerate(M.unc):
        key = d['key']
        ht = types[key]
        cur = st.pair_type(key[0], key[1], M.d_max) \
            if st.relationship(*key)[0] != Se._CX else Se._CX
        if cur != Se._UN and ht == cur:
            decided.append(('i', cur))
        elif cur != Se._UN and (ht not in M.cand_set[t] or cur == Se._CX):
            return None
        elif ht in M.cand_set[t]:
            var = [v for v in st.generators(key[0], key[1], ht)
                   if all(H.same(s, u) for s, u in v)]
            ok = None
            for v in var:
                P2 = st.with_identified(v)
                if P2 is not None and P2.pair_type(key[0], key[1], M.d_max) == ht:
                    ok = P2
                    break
            if ok is None:
                return None
            st = ok
            G += M.gen_prior(t, ht)
            ngen += 1
            decided.append(('x', ht))
        else:
            decided.append(('d', None))
        for u, (kind, c) in enumerate(decided):
            k2 = M.unc[u]['key']
            now = st.pair_type(k2[0], k2[1], M.d_max) \
                if st.relationship(*k2)[0] != Se._CX else Se._CX
            if kind == 'd':
                if now in M.cand_set[u]:
                    return None
            elif now != c:
                return None
    if st.canonical_key() != H.canonical_key():
        return None
    return G, ngen


def enumerate_block(L2, res, b, *, rows=None, eps_cand=Se.DEFAULT_EPS_CAND,
                    cand_floor=Se.CAND_FLOOR, temperature=1.0, max_combos=200000,
                    birth_year_sd=None, depth=Sl.DEFAULT_DEPTH, min_gap=Sl.DEFAULT_MIN_GAP):
    """Test-only brute-force enumeration oracle matching `search.search_block`."""
    t0 = time.perf_counter()
    if rows is None:
        rows = Se._block_rows(L2, res).get(b, [])
    M = Se._Model(L2, res, b, rows, temperature=temperature, eps_cand=eps_cand,
                  cand_floor=cand_floor, depth=depth, min_gap=min_gap,
                  birth_year_sd=birth_year_sd)
    roots, _ = Se._images(M.P0, M.P0.mirror_groups())
    opts = []
    for t, d in enumerate(M.unc):
        a, c = d['key']
        o = [None]
        for code in d['cand']:
            o.extend((code, k) for k in range(len(M.P0.generators(a, c, code))))
        opts.append(o)
    total = len(roots) * math.prod(len(o) for o in opts)
    if total > max_combos:
        raise ValueError('%d combinations (max_combos %d)' % (total, max_combos))
    root_types = _types_of(M, M.P0)
    root_cx = {k for k, c in root_types.items() if c == Se._CX}
    E0 = sum(M.delta(k, c) for k, c in root_types.items() if c != Se._UN)
    found = {}
    for R in roots:
        for combo in itertools.product(*opts):
            idents = []
            for t, ch in enumerate(combo):
                if ch is not None:
                    a, c = M.unc[t]['key']
                    idents.extend(R.generators(a, c, ch[0])[ch[1]])
            P = R.with_identified(idents) if idents else R
            if P is None:
                continue
            masks, group = Se._mirror_info(P)
            key = P.canonical_key(masks)
            if key in found:
                continue
            found[key] = None
            types = _types_of(M, P)
            if any(c == Se._CX and k not in root_cx for k, c in types.items()):
                continue
            G = _replay(M, P, types, roots)
            if G is None:
                continue
            found[key] = (P, types, G[0], G[1], masks, group)
    completes = []
    for key, v in found.items():
        if v is None:
            continue
        P, types, G, ngen, masks, group = v
        q = P.quotient()
        E = sum(M.delta(k, c) for k, c in types.items() if c != Se._UN) - E0
        rel_raw = {k: P.relationship(*k)[0] for k in _all_pairs(M.n)}
        rel_raw = {k: c for k, c in rel_raw.items() if c != Se._UN}
        ages = {comp: M.age_component(q, comp, group)
                for comp in Se._components(rel_raw, range(M.n))}
        # a hypothesis is weighed by its distinct mirror images: the age term sums over the
        # 2^k flips of the k groups, so divide by 2^k / multiplicity
        log_stab = len(masks) * math.log(2.0) - math.log(P.multiplicity())
        st = Se._State(P=P, depth=len(M.unc), rel=rel_raw, E=E, G=G, ages=ages,
                       n_groups=len(masks), decided=(), key=key, n_gen=ngen,
                       log_stab=log_stab)
        st.score = st.E + st.G + st.A
        completes.append(st)
    stats = {'n_people': M.n, 'n_uncertain': len(M.unc), 'combinations': total,
             'complete': len(completes), 'seconds': time.perf_counter() - t0}
    return Se._assemble(M, completes, -np.inf, False, stats, np.inf)


def test_implied_type_is_refined():
    # 0 is a first cousin of 1 and of 2 (certain), and 1 and 2 are half siblings (less
    # certain, so decided last).  After the two cousin pairs, 1 and 2 share grandparents and
    # are implied first cousins; their parents must still be able to merge
    res, L2, b = case([1, 0, 1], [1960, 1958, 1957],
                      [(0, 1, '1C'), (0, 2, '1C'),
                       (1, 2, {'ibd1': 0.4, 'ibd2': 0.0016, 'n_seg_merged': 36})])
    M = Se._Model(L2, res, b, Se._block_rows(L2, res)[b])
    assert M.unc[-1]['key'] == (1, 2)
    br = Se.search_block(L2, res, b, delta=np.inf, beam=None)
    assert p_of(res, br.pair_post, 1, 2, HS) > 0.9
    en = enumerate_block(L2, res, b)
    assert {h.partition.canonical_key() for h in en.hypotheses} == \
        {h.partition.canonical_key() for h in br.hypotheses}


def _bound_cases():
    return [
        ([1, 0, 1], [1990, 1960, 1962], [(0, 1, SECOND), (0, 2, SECOND)]),
        ([1, 0, 1, 0], [1990, 1992, 1965, 1975],
         [(0, 1, FS), (0, 2, SECOND), (1, 2, SECOND), (2, 3, 'u1v2a2')]),
        ([1, 0, 1], [1960, 1958, 1957],
         [(0, 1, '1C'), (0, 2, '1C'), (1, 2, {'ibd1': 0.4, 'ibd2': 0.0016,
                                               'n_seg_merged': 36})]),
        ([1, 0, 0], [1990, 1962, NAN], [(0, 1, PAR), (0, 2, SECOND), (1, 2, FS_NOSEG)]),
    ]


def test_bound_covers_every_completion():
    """Admissibility, the joint ages aside (the bound leaves them out, so both sides are
    compared without them): for every complete pedigree of an exhaustive search and every
    depth, some state that made its decisions up to that depth has a bound at least its
    score; and every type a pair takes in a child is reachable from its type in the parent
    (`_Model.reachable`)."""
    for sex, year, pairs in _bound_cases():
        res, L2, b = case(sex, year, pairs)
        log, bad = [], []
        fin, child = Se._Search.finish, Se._Search.child

        def rec(self, st):
            fin(self, st)
            log.append((st.decided, st.bound - st.A, st.score - st.A))
            return st

        def chk(self, st, *a, **k):
            c = child(self, st, *a, **k)
            if c is not None:
                M = self.M
                for key in set(st.rel) | set(c.rel):
                    o = M.mapped(st.rel.get(key, Se._UN))
                    n_ = M.mapped(c.rel.get(key, Se._UN))
                    if o != n_ and n_ not in M.reachable(o):
                        bad.append((o, n_))
            return c
        Se._Search.finish, Se._Search.child = rec, chk
        try:
            Se.search_block(L2, res, b, delta=np.inf, beam=None)
        finally:
            Se._Search.finish, Se._Search.child = fin, child
        assert not bad, bad
        U = max(len(d) for d, _, _ in log)
        for dec, _, sc in [x for x in log if len(x[0]) == U]:
            for dd in range(U):
                assert max(bd for d, bd, _ in log if d == dec[:dd]) >= sc - 1e-9


def test_search_equals_enumeration():
    cases = [
        ([1, 0], [1980, 1950], [(0, 1, SECOND)], 0.0),
        ([1, 0, 1], [NAN] * 3, [(0, 1, PAR), (0, 2, PAR)], 0.0),
        ([1, 0, 1], [1990, 1960, 1962], [(0, 1, SECOND), (0, 2, SECOND)], 0.0),
        ([-1, -1, -1], [1990, 1960, 1962], [(0, 1, SECOND), (0, 2, SECOND)], 0.0),
        ([1, 0, 1, 0], [1990, 1992, 1965, 1975],
         [(0, 1, FS), (0, 2, SECOND), (1, 2, SECOND), (2, 3, 'u1v2a2')], 1e-3),
    ]
    for sex, year, pairs, eps in cases:
        res, L2, b = case(sex, year, pairs)
        ex = Se.search_block(L2, res, b, delta=np.inf, beam=None, eps_cand=eps)
        en = enumerate_block(L2, res, b, eps_cand=eps)
        a = {h.partition.canonical_key(): h.log_score for h in ex.hypotheses}
        c = {h.partition.canonical_key(): h.log_score for h in en.hypotheses}
        assert set(a) == set(c), (len(a), len(c))
        assert max(abs(a[k] - c[k]) for k in a) < 1e-8
        for r in en.pair_post:
            assert np.allclose(ex.pair_post_kept[r], en.pair_post_kept[r], atol=1e-10)
        # the default search keeps what matters: its marginals are within the residual
        de = Se.search_block(L2, res, b, eps_cand=eps)
        dev = max(np.abs(de.pair_post_kept[r] - en.pair_post_kept[r]).max() for r in en.pair_post)
        assert dev <= de.residual + 1e-9


def test_residual_close_to_the_missing_mass():
    """A sibship of three and a second-degree relative of all three: the default search
    keeps the enumeration's best pedigree, and its residual covers the mass the enumeration
    holds outside the kept pedigrees without overshooting it (with each discarded state's
    mass summed over every combination of candidate types, uncapped, the residual came out
    14 times the missing mass)."""
    res, L2, b = case([1, 0, 1, 0], [1990, 1992, 1994, 1962],
                      [(0, 1, FS), (0, 2, FS), (1, 2, FS), (0, 3, SECOND), (1, 3, SECOND),
                       (2, 3, SECOND)])
    de = Se.search_block(L2, res, b)
    en = enumerate_block(L2, res, b)
    kept = {h.partition.canonical_key() for h in de.hypotheses}
    best = max(en.hypotheses, key=lambda h: h.log_score)
    assert best.partition.canonical_key() in kept
    miss = sum(h.p for h in en.hypotheses if h.partition.canonical_key() not in kept)
    assert miss > 0
    assert miss - 1e-9 <= de.residual <= 2 * miss, (de.residual, miss)


def test_enumeration_counts_on_three_and_four_people():
    # every hypothesis of three people with two open pairs, sexes unknown or known
    res, L2, b = case([-1, -1, -1], [1990, 1960, 1962], [(0, 1, SECOND), (0, 2, SECOND)])
    en = enumerate_block(L2, res, b, eps_cand=0.0)
    assert len(en.hypotheses) == 179
    res, L2, b = case([1, 0, 1], [1990, 1960, 1962], [(0, 1, SECOND), (0, 2, SECOND)])
    assert len(enumerate_block(L2, res, b, eps_cand=0.0).hypotheses) == 179
    # four people (a fixed full-sib pair, an aunt or uncle of both, and that person's
    # niece or nephew): candidates holding 1 - 1e-3 of the mass, closed over degrees
    res, L2, b = case([1, 0, 1, 0], [1990, 1992, 1965, 1975],
                      [(0, 1, FS), (0, 2, SECOND), (1, 2, SECOND), (2, 3, 'u1v2a2')])
    en4 = enumerate_block(L2, res, b)
    assert len(en4.hypotheses) == N_FOUR
    # score is sum of parts
    for h in en4.hypotheses:
        assert abs(h.evidence - h.genetic()) < 1e-9
        assert abs(h.log_score - (h.structure + h.ages + h.evidence + h.extra)) < 1e-9
    try:
        enumerate_block(L2, res, b, max_combos=1)
        raise AssertionError('expected ValueError')
    except ValueError:
        pass


# ---- pieces -----------------------------------------------------------------------------

def _rand_partition(rng, n=5):
    sex = rng.integers(-1, 2, n)
    P = Sl.Partition(n, sex)
    codes = ['u1v0a1', 'u0v1a1', 'u1v1a2', 'u1v1a1', 'u2v0a1', 'u2v1a2', 'u2v2a2',
             'u2v1a1', 'u3v1a2', 'u3v0a1', 'u2v2a4', 'u1v2a2']
    for _ in range(rng.integers(1, 5)):
        i, j = rng.choice(n, 2, replace=False)
        var = P.generators(i, j, codes[rng.integers(len(codes))])
        Q = P.with_identified(var[rng.integers(len(var))])
        if Q is not None:
            P = Q
    return P


def test_typer_matches_partition_relationship():
    rng = np.random.default_rng(3)
    for _ in range(60):
        P = _rand_partition(rng)
        q = P.quotient()
        ty = Se._Typer(q)
        for i in range(P.n):
            for j in range(P.n):
                if i != j:
                    assert ty.relationship(q.node_of_row[i], q.node_of_row[j]) == \
                        P.relationship(i, j)[0]


def test_joint_ages_match_the_pair_form():
    ap = A.AgeParams.default()
    ag = A.Ages(ap)

    def joint(P, years):
        q = P.quotient()
        masks = P.mirror_groups()
        group = np.full(q.n_classes, -1)
        for g, mk in enumerate(masks):
            ch = np.flatnonzero(mk)
            group[q.mother[ch]] = g
            group[q.father[ch]] = g
        lr, k = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, years, ap,
                                    group=group)
        return lr + (len(masks) - k) * math.log(2.0), P.multiplicity()

    # full siblings, a grandmother through either parent, first cousins: the pair form
    # times the number of mirror images
    P = Sl.Partition(2, [1, 0])
    P.identify_all([(P.slot(0, 'M'), P.slot(1, 'M')), (P.slot(0, 'F'), P.slot(1, 'F'))])
    lr, m = joint(P, [1980.0, 1983.0])
    assert abs(lr - math.log(m) - ag.log_density('FS', [3.0])[0]) < 1e-7
    P = Sl.Partition(2, [1, 0])
    P.identify(P.slot(0, 'MM'), P.slot(1))
    lr, m = joint(P, [1980.0, 1920.0])
    assert m == 2 and abs(lr - math.log(2) - ag.log_density('GP', [-60.0], 1, 0)[0]) < 1e-7
    P = Sl.Partition(2, [1, 0])
    P.identify_all([(P.slot(0, 'MM'), P.slot(1, 'MM')), (P.slot(0, 'MF'), P.slot(1, 'MF'))])
    lr, m = joint(P, [1980.0, 1975.0])
    assert m == 4 and abs(lr - math.log(4) - ag.log_density('1C', [-5.0])[0]) < 1e-7
    # three full siblings: the density of their differences with a flat common center
    P = Sl.Partition(3, [1, 0, 1])
    P.identify_all([(P.slot(0, 'M'), P.slot(k, 'M')) for k in (1, 2)] +
                   [(P.slot(0, 'F'), P.slot(k, 'F')) for k in (1, 2)])
    y = np.array([1980.0, 1983.0, 1987.0])
    lr, _ = joint(P, y)
    s2 = ap.sd_spacing ** 2 + ap.rounding_var / 2
    want = (-0.5 * ((y - y.mean()) ** 2).sum() / s2 - (3 - 1) / 2 * math.log(2 * math.pi * s2)
            - 0.5 * math.log(3))
    assert abs(lr - want) < 1e-7


def test_max_expand_sets_approximate_well_below_time_limit():
    """Hitting max_expand flags the block approximate and records hit_max_expand=True
    with hit_time_limit=False even when elapsed wall time is far below time_limit;
    max_expand=None disables the expansion cap."""
    res, L2, b = case([0, 1, 1, 0, 0], [1945, 1953, 1986, 1994, 1973],
                      [(0, 2, FS_NOSEG), (0, 3, SECOND), (1, 2, FS_NOSEG), (1, 3, FS_NOSEG),
                       (2, 4, SECOND)], n_extra=10)
    br = Se.search_block(L2, res, b, max_expand=5, time_limit=300.0)
    assert br.approximate is True
    assert br.stats['expanded'] == 5
    assert br.stats['hit_max_expand'] is True
    assert br.stats['hit_time_limit'] is False
    assert br.stats['seconds'] < 30.0
    br_unlim = Se.search_block(L2, res, b, max_expand=None, time_limit=300.0)
    assert br_unlim.approximate is False
    assert br_unlim.stats['hit_max_expand'] is False
    assert br_unlim.stats['hit_time_limit'] is False
    assert br_unlim.stats['expanded'] > 5


def test_infer_pedigrees_tables():
    inp = make_input([1, 0, 1, 0, 1], [1990, 1962, NAN, 1985, 1960],
                     [(0, 1, PAR), (0, 2, SECOND), (3, 4, PAR), (3, 0, THIRD)])
    res = Pa.infer_pairs(inp, learn=False)
    L2 = Sk.build(res, inp.individuals)
    L3 = Se.infer_pedigrees(L2, res)
    assert L3.post.shape == res.post.shape
    assert np.allclose(L3.post.sum(axis=1), 1.0)
    assert L3.searched.any()
    t = L3.blocks_table()
    assert (t['residual'] >= 0).all() and (t['residual'] <= 1).all()
    c = L3.components_table()
    assert (c['n_pedigrees'] >= 1).all()
    p = L3.pairs_table()
    assert set(np.unique(p['id1'])) <= set(inp.individuals['iid'])
    s = L3.summary()
    assert s['n_blocks'] == len(L3.blocks)


if __name__ == '__main__':
    import inspect
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and inspect.isfunction(f):
            f()
            print('ok', name)
