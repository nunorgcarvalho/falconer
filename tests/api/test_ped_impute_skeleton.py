"""pedImpute layer 2 (skeleton.py): fixing near-certain links, the skeleton, conflicts,
components and blocks, on hand-made layer-1 posteriors (no genetics)."""
import numpy as np
import pytest

from falconer.ped_impute import skeleton as Sk
from falconer.ped_impute import slots as Sl
from falconer.ped_impute import types as T

PAR, CHI, FS, TW = 'u1v0a1', 'u0v1a1', 'u1v1a2', 'u0v0a1'
CODES = [TW, PAR, CHI, FS, 'u1v1a1', 'u2v0a1', 'u0v2a1', 'u2v1a2', 'u1v2a2', 'u2v2a2', 'UN']


class _Data:
    def __init__(self, r1, r2, ids):
        self.row1, self.row2 = np.asarray(r1), np.asarray(r2)
        self.id1, self.id2 = ids[self.row1], ids[self.row2]
        self.n = len(r1)


class _Res:
    """A stand-in for pairs.PairResult: listed pairs and their posteriors."""
    def __init__(self, n, pairs, unlisted_p=0.0):
        self.codes = CODES
        ids = np.array(['p%02d' % i for i in range(n)])
        self.data = _Data([a for a, b, _ in pairs], [b for a, b, _ in pairs], ids)
        post = np.zeros((len(pairs), len(CODES)))
        for k, (a, b, d) in enumerate(pairs):
            rest = 1.0 - sum(d.values())
            for c, v in d.items():
                post[k, CODES.index(c)] = v
            post[k, CODES.index('UN')] = rest
        self.post = post
        self._unlisted = unlisted_p

    def absent_logp(self, code, rule=None):
        return -50.0 if code in (PAR, CHI, FS, TW) else 0.0


def indiv(n, sex=None, year=None):
    s = np.full(n, 'unknown') if sex is None else np.array(
        ['female' if x == 0 else 'male' if x == 1 else 'unknown' for x in sex])
    return {'iid': np.array(['p%02d' % i for i in range(n)]), 'sex': s,
            'birth_year': np.full(n, np.nan) if year is None else np.asarray(year, float)}


def one(c, p=1.0):
    return {c: p}


def test_nuclear_family_with_sampled_parents():
    # rows 0 mother, 1 father, 2 and 3 children; all pairs certain
    pairs = [(2, 0, one(PAR)), (2, 1, one(PAR)), (3, 0, one(PAR)), (3, 1, one(PAR)),
             (2, 3, one(FS)), (0, 1, {'UN': 1.0})]
    res = _Res(4, pairs)
    L = Sk.build(res, indiv(4, sex=[0, 1, 0, 1], year=[1950, 1948, 1980, 1983]))
    sk = L.skeleton
    assert sk['mother_row'].tolist() == [-1, -1, 0, 0]
    assert sk['father_row'].tolist() == [-1, -1, 1, 1]
    assert sk['family'].tolist() == [-1, -1, 0, 0]
    assert len(L.conflicts['kind']) == 0 and L.n_unoriented == 0
    assert len(L.blocks) == 1 and 'trivial' in L.blocks[0].flags
    assert L.blocks[0].rows.tolist() == [0, 1, 2, 3]
    Sk_t = L.skeleton_table()
    assert Sk_t['family'].shape == (4,)
    L.blocks_table(), L.components_table()


def test_sibship_with_latent_parents_and_one_sampled_parent():
    # 0 father of 1; 1 and 2 full sibs, 3 is 1's half sibling-ish uncertain pair
    pairs = [(1, 0, one(PAR)), (1, 2, one(FS)), (2, 0, {PAR: 0.5, 'UN': 0.5}),
             (1, 3, {'u1v1a1': 0.6, FS: 0.3, 'UN': 0.1})]
    L = Sk.build(_Res(4, pairs), indiv(4, sex=[1, 0, 1, 0], year=[1950, 1980, 1982, 1981]))
    sk = L.skeleton
    # 0 is 1's father, hence also 2's (full sibs share the parent slots)
    assert sk['father_row'].tolist() == [-1, 0, 0, -1]
    assert sk['mother_row'].tolist() == [-1, -1, -1, -1]
    assert sk['family'].tolist() == [-1, 0, 0, -1]
    # the uncertain pair 1-3 puts 3 in the block; pair 2-0 is implied but its posterior is 0.5
    b = L.block_of
    assert b[3] == b[1] == b[0] and b[1] >= 0
    unc = set(L.uncertain.tolist())
    assert 2 in unc and 3 in unc and 0 not in unc


def test_transitivity_conflict_is_reported_not_forced():
    # 0-1 FS and 1-2 FS are certain, 0-2 is certainly not FS (it is unlisted as FS: 0.0)
    pairs = [(0, 1, one(FS, 0.99999)), (1, 2, one(FS, 0.99998)),
             (0, 2, {'u1v1a1': 1.0})]
    L = Sk.build(_Res(3, pairs), indiv(3))
    kinds = L.conflicts['kind'].tolist()
    assert kinds == ['FS'] and L.conflicts['reason'].tolist() == ['implied_pair']
    assert L.conflicts['pair'][0] == 1                 # the weaker link is the one refused
    assert L.conflicts['other'][0] == 2
    assert L.skeleton['family'].tolist() == [0, 0, -1]
    assert 'conflict' in L.blocks[0].flags
    t = L.conflicts_table()
    assert t['id1'][0] == 'p01' and t['other_id1'][0] == 'p00'


def test_unlisted_implied_pair_is_a_conflict():
    # 0-1 FS, 1-2 FS, and 0-2 is not listed (a full-sib pair always shares segments)
    pairs = [(0, 1, one(FS, 0.99999)), (1, 2, one(FS, 0.99998))]
    L = Sk.build(_Res(3, pairs), indiv(3))
    assert L.conflicts['reason'].tolist() == ['implied_pair'] and L.conflicts['other'][0] == -1


def test_sex_and_age_conflicts():
    # a father who is female; and a parent younger than the child
    pairs = [(1, 0, one(PAR)), (3, 2, one(PAR)), (3, 4, one(PAR))]
    L = Sk.build(_Res(5, pairs), indiv(5, sex=[0, 1, 1, 0, 1], year=[1950, 1980, 1990, 1980, 1990]))
    # row 0 (female) as parent of 1 is fine; 2 (born 1990) as parent of 3 (1980) is an age conflict
    assert L.conflicts['reason'].tolist() == ['age', 'age']
    assert L.skeleton['mother_row'][1] == 0


def test_two_mothers_conflict_by_sex():
    pairs = [(2, 0, one(PAR)), (2, 1, one(PAR))]
    L = Sk.build(_Res(3, pairs), indiv(3, sex=[0, 0, 1]))
    assert L.conflicts['reason'].tolist() == ['sex']


def test_unknown_sex_parents_take_distinct_slots():
    pairs = [(2, 0, one(PAR)), (2, 1, one(PAR))]
    L = Sk.build(_Res(3, pairs), indiv(3))
    sk = L.skeleton
    assert sorted([sk['mother_row'][2], sk['father_row'][2]]) == [0, 1]
    assert L.n_unoriented >= 1 and len(L.conflicts['kind']) == 0


def test_direction_left_open_is_uncertain():
    pairs = [(0, 1, {PAR: 0.5, CHI: 0.5})]
    L = Sk.build(_Res(2, pairs), indiv(2))
    assert (L.skeleton['mother_row'] == -1).all() and L.uncertain.tolist() == [0]
    assert L.block_of.tolist() == [0, 0] and 'trivial' not in L.blocks[0].flags


def test_twins_are_merged():
    # 0 and 1 are twins; 2 is the child of 0, hence of 1 too; 3 a full sib of 1 (hence of 0)
    pairs = [(0, 1, one(TW)), (2, 0, one(PAR)), (1, 3, one(FS)), (2, 3, {'u2v1a2': 1.0})]
    L = Sk.build(_Res(4, pairs), indiv(4, sex=[0, 0, 1, 1], year=[1950, 1950, 1975, 1953]))
    sk = L.skeleton
    assert L.rep.tolist() == [0, 0, 2, 3]
    assert sk['twin_of'].tolist() == [1, 0, -1, -1]
    assert sk['mother_row'].tolist() == [-1, -1, 0, -1]


def test_components_and_blocks_are_separate_for_separate_families():
    pairs = [(0, 1, one(FS)), (2, 3, one(FS)), (1, 2, {'u2v2a2': 0.2, 'UN': 0.8}),
             (4, 5, {'UN': 1.0})]
    L = Sk.build(_Res(7, pairs), indiv(7))
    assert L.component[0] == L.component[3] and L.component[4] != L.component[5]
    assert L.component[6] != L.component[0]
    assert L.block_of[0] == L.block_of[3] >= 0              # joined by the uncertain pair 1-2
    assert L.block_of[4] == -1 and L.block_of[6] == -1
    assert len(L.blocks) == 1 and L.blocks[0].uncertain.tolist() == [2]


def test_block_partition_roundtrip():
    pairs = [(2, 0, one(PAR)), (2, 1, one(PAR)), (3, 2, one(PAR)), (3, 4, {'u1v1a1': 0.5, FS: 0.5})]
    L = Sk.build(_Res(5, pairs), indiv(5, sex=[0, 1, 0, 1, 0], year=[1930, 1930, 1955, 1980, 1980]))
    P, reps = L.block_partition(0)
    assert reps.tolist() == [0, 1, 2, 3, 4]
    q = P.quotient()
    assert q.row[q.mother[q.node_of_row[2]]] == 0 and q.row[q.father[q.node_of_row[2]]] == 1
    assert P.pair_type(3, 0) == 'u2v0a1'
    assert P.pair_type(2, 3) == 'u0v1a1'


def test_random_pedigree_skeleton_is_exact_with_certain_first_degree_links():
    """Families of a known pedigree (sampled parents for some), every first-degree pair
    certain and every other related pair uncertain: the skeleton equals the truth."""
    rng = np.random.default_rng(3)
    rows, pairs, mom, dad, sexs, years = 0, [], {}, {}, [], []
    fam_of = {}
    for f in range(40):
        has_m, has_f = rng.random(2) < 0.5
        base = rows
        members = []
        if has_m:
            members.append(('m', 1940.0))
        if has_f:
            members.append(('f', 1938.0))
        k = int(rng.integers(1, 5))
        members += [('c', 1965.0 + 2 * j) for j in range(k)]
        ids = list(range(rows, rows + len(members)))
        rows += len(members)
        sexs += [0 if t == 'm' else 1 if t == 'f' else int(rng.integers(0, 2)) for t, _ in members]
        years += [y for _, y in members]
        kids = [i for i, (t, _) in zip(ids, members) if t == 'c']
        par = [(i, t) for i, (t, _) in zip(ids, members) if t != 'c']
        for c in kids:
            for p, t in par:
                pairs.append((c, p, one(PAR)))
                (mom if t == 'm' else dad)[c] = p
        for a in range(len(kids)):
            for b in range(a + 1, len(kids)):
                pairs.append((kids[a], kids[b], one(FS)))
        fam_of.update({c: f for c in kids})
        if len(par) == 2:
            pairs.append((par[0][0], par[1][0], {'UN': 1.0}))
    # one uncertain cousin-like pair between two families
    pairs.append((2, rows - 1, {'u2v2a2': 0.3, 'UN': 0.7}))
    L = Sk.build(_Res(rows, pairs), indiv(rows, sex=sexs, year=years))
    sk = L.skeleton
    for i in range(rows):
        assert sk['mother_row'][i] == mom.get(i, -1)
        assert sk['father_row'][i] == dad.get(i, -1)
    assert len(L.conflicts['kind']) == 0
    for i in range(rows):
        sibs = [j for j in fam_of if fam_of[j] == fam_of.get(i, -2) and j != i]
        mine = [j for j in range(rows) if sk['family'][j] == sk['family'][i] >= 0 and j != i]
        assert sorted(mine) == sorted(sibs)
