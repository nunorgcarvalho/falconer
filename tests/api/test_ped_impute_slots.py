#!/usr/bin/env python3
"""falconer.ped_impute.slots and FamilyStructure.from_pedigree: the slot partition against
brute-force enumeration of every set partition of the slots of three and four people (validity,
closure, typing, kinship, mirror images), the generators of every type, the constraints, and,
on simulated pedigrees, pair types against popstatgensim's Pedigree.relate and kinship and the
hand-over tables against popstatgensim's pedigree kinship.  The popstatgensim checks need a
popstatgensim with population.pedigree on the path (PYTHONPATH=<popstatgensim>/src) and are
skipped otherwise.  --slow adds the full depth-2 enumeration (about 90 s).

    python3 tests/api/test_ped_impute_slots.py [--slow]       (or: pytest tests/api)
"""
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.ped_impute import slots as SL, types as T, schema as S  # noqa: E402
from falconer.ped_impute.result import FamilyStructure, moment_tables  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def psgs_pedigree():
    try:
        from popstatgensim.population.pedigree import Pedigree
    except ImportError:
        print('     (popstatgensim with population.pedigree not on the path: skipped)')
        return None
    return Pedigree


# ---- independent references -----------------------------------------------------------------

def phi_recursive(m, f, a, b, memo=None):
    """Kinship by the classical recursion (expand the later-numbered person; nodes are
    numbered so that parents come before children)."""
    memo = {} if memo is None else memo
    if a < 0 or b < 0:
        return 0.0
    if a == b:
        return 0.5 * (1 + phi_recursive(m, f, m[a], f[a], memo)) if m[a] >= 0 and f[a] >= 0 else 0.5
    if a < b:
        a, b = b, a
    if (a, b) not in memo:
        memo[(a, b)] = 0.5 * (phi_recursive(m, f, m[a], b, memo) + phi_recursive(m, f, f[a], b, memo))
    return memo[(a, b)]


def wright_type(m, f, i, j):
    """Type of (i, j) from the Wright paths alone: every pair of upward routes that meet only at
    their top.  One path (u, v) -> (u, v, 1); two paths (u, v) through a couple -> (u, v, 2);
    two such couples at (2, 2) -> DFC; none -> UN; anything else CX."""
    if i == j:
        return 'u0v0a1'

    def routes(x):
        out, front = [[x]], [[x]]
        while front:
            nxt = []
            for r in front:
                for p in (m[r[-1]], f[r[-1]]):
                    if p >= 0:
                        nxt.append(r + [p])
            out += nxt
            front = nxt
        return out

    paths = [(ri, rj) for ri in routes(i) for rj in routes(j)
             if ri[-1] == rj[-1] and set(ri[:-1]).isdisjoint(rj[:-1])]
    if not paths:
        return 'UN'
    lens = {(len(ri) - 1, len(rj) - 1) for ri, rj in paths}
    if len(lens) != 1:
        return 'CX'
    u, v = lens.pop()
    if len(paths) == 1:
        return T.type_code(u, v, 1)
    groups = {}
    for ri, rj in paths:
        groups.setdefault((tuple(ri[:-1]), tuple(rj[:-1])), []).append(ri[-1])
    if u < 1 or v < 1 or any(len(g) != 2 for g in groups.values()):
        return 'CX'
    for (ci, _), tops in groups.items():
        if {m[ci[-1]], f[ci[-1]]} != set(tops):
            return 'CX'
    if len(groups) == 1:
        return T.type_code(u, v, 2)
    if len(groups) == 2 and (u, v) == (2, 2):
        (ci, cj), (di, dj) = groups
        if ci[-1] != di[-1] and cj[-1] != dj[-1]:        # through both parents on each side
            return 'u2v2a4'
    return 'CX'


def set_partitions(items):
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in set_partitions(rest):
        yield [[first]] + p
        for k in range(len(p)):
            yield p[:k] + [[first] + p[k]] + p[k + 1:]


def bf_check(labels, n, depth, sex, by, gap):
    """Independent validity of a labeling of the slots (closure, sampled, sex, cycles, ages)."""
    Sn = SL.n_slots(depth)
    lab = np.asarray(labels)
    if len({lab[i * Sn] for i in range(n)}) < n:
        return False
    sx = {}
    for s in range(n * Sn):
        k = s % Sn
        r = sex[s // Sn] if k == 0 else (0 if k % 2 == 1 else 1)
        if r >= 0 and sx.setdefault(lab[s], r) != r:
            return False
    par = {}
    for s in range(n * Sn):
        k = s % Sn
        if SL.slot_depth(k) < depth:
            base = s - k
            pm = (lab[base + 2 * k + 1], lab[base + 2 * k + 2])
            if par.setdefault(lab[s], pm) != pm:
                return False
    # cycles, and the longest path between any two classes
    nodes = sorted(set(lab.tolist()))
    longest = {}

    def up(x, seen):
        if x in seen:
            raise RecursionError
        if x not in longest:
            d = {x: 0}
            for p in par.get(x, ()):
                for y, L in up(p, seen | {x}).items():
                    d[y] = max(d.get(y, -1), L + 1)
            longest[x] = d
        return longest[x]

    try:
        for x in nodes:
            up(x, frozenset())
    except RecursionError:
        return False
    for a in range(n):
        for b in range(n):
            if a != b and not np.isnan(by[a]) and not np.isnan(by[b]):
                L = longest[lab[a * Sn]].get(lab[b * Sn])
                if L is not None and by[b] > by[a] - L * gap:
                    return False
    return True


def bf_quotient(labels, n, depth):
    """Parent arrays of the classes of a labeling, numbered so parents come first."""
    Sn = SL.n_slots(depth)
    lab = np.asarray(labels)
    par = {}
    for s in range(n * Sn):
        k = s % Sn
        if SL.slot_depth(k) < depth:
            par[lab[s]] = (lab[s - k + 2 * k + 1], lab[s - k + 2 * k + 2])
    order, seen = [], set()

    def visit(x):
        if x in seen:
            return
        seen.add(x)
        for p in par.get(x, ()):
            visit(p)
        order.append(x)

    for x in sorted(set(lab.tolist())):
        visit(x)
    idx = {x: k for k, x in enumerate(order)}
    m = [idx[par[x][0]] if x in par else -1 for x in order]
    f = [idx[par[x][1]] if x in par else -1 for x in order]
    return m, f, [idx[lab[i * Sn]] for i in range(n)]


def run_bruteforce(n, depth, sex, by, groups):
    """Every set partition of the slots (enumerated within each group of slots, the product
    taken; slots in no group stay alone) against the partition.  Returns the valid
    labelings."""
    P0 = SL.Partition(n, sex, by, depth=depth)
    Sn = P0.S
    valid = []
    n_seen = 0
    alone = [[s] for s in sorted(set(range(n * Sn)) - {s for g in groups for s in g})]
    for parts in itertools.product(*(list(set_partitions(g)) for g in groups)):
        blocks = [b for p in parts for b in p] + alone
        lab = np.empty(n * Sn, dtype=np.int64)
        for c, b in enumerate(blocks):
            lab[b] = c
        n_seen += 1
        ok = bf_check(lab, n, depth, sex, by, P0.min_gap)
        P = P0.with_identified([(b[0], x) for b in blocks for x in b[1:]])
        same = P is not None and P.key() == SL._rgs_key(lab)
        assert ok == same, (n, depth, blocks, ok, P is not None)
        if ok:
            valid.append((lab, P))
    return valid, n_seen


def check_valid_set(n, depth, valid):
    """Typing and kinship of every valid hypothesis against the independent references, and
    the mirror images: equal canonical keys exactly within an orbit, orbit size =
    multiplicity, identical pair types and kinship within an orbit."""
    by_key = {}
    keys = {P.key() for _, P in valid}
    for lab, P in valid:
        m, f, node = bf_quotient(lab, n, depth)
        K = P.kinship_matrix()
        types = P.pair_types()
        for i in range(n):
            for j in range(n):
                assert types[i, j] == SL.to_type_space(wright_type(m, f, node[i], node[j])), \
                    (lab.tolist(), i, j, types[i, j])
                assert K[i, j] == phi_recursive(m, f, node[i], node[j])
        ck = P.canonical_key()
        assert ck in keys and P.canonical().key() == ck
        by_key.setdefault(ck, []).append((P, types, K))
    for ck, members in by_key.items():
        for P, types, K in members:
            assert P.multiplicity() == len(members), (len(members), P.multiplicity())
            assert (types == members[0][1]).all() and np.array_equal(K, members[0][2])
    return len(by_key)


# ---- slots and generators -------------------------------------------------------------------

def test_slot_paths():
    assert SL.n_slots(3) == 15 and SL.n_slots(1) == 3
    for k in range(SL.n_slots(4)):
        assert SL.path_index(SL.slot_path(k)) == k
        assert SL.slot_depth(k) == len(SL.slot_path(k))
    assert SL.slot_path(1) == 'M' and SL.slot_path(2) == 'F' and SL.path_index('FM') == 5
    P = SL.Partition(2, depth=2)
    assert P.slot(1, 'MF') == 1 * 7 + 4 and P.slot_name(11) == (1, 'MF')
    assert raises(ValueError, P.slot, 0, 'MMM') and raises(ValueError, SL.path_index, 'MX')


# (relative's sex, number of valid variants, multiplicity) for j the given type of i (i female)
GEN_CASES = {
    'PAR': (0, 1, 1), 'CHI': (1, 1, 1), 'FS': (1, 1, 1), 'HS': (1, 2, 2), 'GP': (1, 2, 2),
    'GC': (0, 2, 2), 'AV': (0, 2, 2), 'NN': (1, 2, 2), 'DFC': (0, 2, 2), '1C': (1, 4, 4),
    'HAV': (0, 4, 4), 'HNN': (1, 4, 4), 'GAV': (1, 4, 4), 'GNN': (0, 4, 4), 'GGP': (0, 4, 4),
    'GGC': (1, 4, 4),
}


def test_generators_every_type():
    for lab, (sj, n_ok, mult) in GEN_CASES.items():
        code = T.get_type(lab).code
        P = SL.Partition(2, sex=[0, sj])
        oks = [Q for Q in (P.with_identified(v) for v in P.generators(0, 1, code)) if Q is not None]
        assert len(oks) == n_ok, (lab, len(oks))
        keys = set()
        for Q in oks:
            c, o = Q.relationship(0, 1)
            assert c == code and Q.relationship(1, 0)[0] == T.reverse(code), (lab, c)
            t = T.get_type(code)
            assert len(o) == (t.u if t.a == 1 else (t.u - 1 if t.a == 2 else 0))
            assert Q.kinship(0, 1) == T.kinship(code) and Q.kinship(0, 0) == 0.5
            assert Q.multiplicity() == mult, (lab, Q.multiplicity())
            keys.add(Q.canonical_key())
        # the variants are mirror images of one another unless a sampled sex orients them
        assert len(keys) == n_ok // mult, (lab, len(keys))
    P = SL.Partition(2)
    for bad in ('TW', 'deg4', 'UN', 'CX'):
        assert raises(ValueError, P.generators, 0, 1, bad)
    assert raises(ValueError, SL.Partition(2, depth=2).generators, 0, 1, 'GGP')


def test_closure_and_implied_pairs():
    # X (2) is A's (0) aunt; A has a full sibling B (1): X is B's aunt too (design 2.1)
    P = SL.Partition(3, sex=[0, 1, 0])
    P.identify_all(P.generators(0, 1, 'FS')[0])
    P.identify_all(P.generators(0, 2, 'AV')[0])
    assert P.pair_type(1, 2) == 'u2v1a2' and P.pair_type(2, 1) == 'u1v2a2'
    assert P.same(P.slot(1, 'MM'), P.slot(2, 'M')) and P.same(P.slot(1, 'MF'), P.slot(2, 'F'))
    # identifying a person with a mother slot pulls in her parents (closure)
    P = SL.Partition(2, sex=[0, 0])
    P.identify(P.slot(1), P.slot(0, 'M'))
    assert P.same(P.slot(1, 'M'), P.slot(0, 'MM')) and P.same(P.slot(1, 'FF'), P.slot(0, 'MFF'))
    assert P.pair_type(0, 1) == 'u1v0a1' and P.relationship(0, 1) == ('u1v0a1', 'm')


def test_constraints():
    P = SL.Partition(3, sex=[0, 1, -1], birth_year=[2000, 1980, np.nan])
    key = P.key()
    for pairs, reason in (([(P.slot(1), P.slot(0, 'M'))], 'sex'),           # a man as mother
                          ([(P.slot(1), P.slot(0))], 'sampled'),            # two people as one
                          ([(P.slot(0), P.slot(0, 'MM'))], 'cycle')):       # her own grandmother
        try:
            P.identify_all(pairs)
            raise AssertionError('no conflict for %s' % reason)
        except SL.PartitionConflict as e:
            assert e.reason == reason, (e.reason, reason)
        assert P.key() == key                         # unchanged after the conflict
        assert P.with_identified(pairs) is None
    # ages: a father 20 years older is fine, a grandfather 20 years older is not (2 x 13)
    assert P.with_identified([(P.slot(1), P.slot(0, 'F'))]) is not None
    try:
        P.identify(P.slot(1), P.slot(0, 'MF'))
        raise AssertionError('no age conflict')
    except SL.PartitionConflict as e:
        assert e.reason == 'age'
    Q = SL.Partition(3, sex=[0, 1, -1], birth_year=[2000, 1980, np.nan], min_gap=10)
    assert Q.with_identified([(Q.slot(1), Q.slot(0, 'MF'))]) is not None
    # an unknown-sex person takes the sex of the slot
    R = P.with_identified([(P.slot(2), P.slot(0, 'F'))])
    assert R.quotient().sex[R.quotient().node_of_row[2]] == 1
    assert R.with_identified([(R.slot(2), R.slot(1, 'M'))]) is None
    assert raises(ValueError, SL.Partition, 2, sex=[0, 2])


def test_orientation():
    # maternal and paternal half-siblings are mirror images while their parents are latent
    P = SL.Partition(2, sex=[0, 1])
    a, b = (P.with_identified(v) for v in P.generators(0, 1, 'HS'))
    assert a.key() != b.key() and a.canonical_key() == b.canonical_key()
    assert a.multiplicity() == 2 and not any(c.oriented for c in a.couples())
    # a sampled mother of known sex orients her couples
    P = SL.Partition(3, sex=[0, 1, 0])
    P.identify(P.slot(2), P.slot(0, 'M'))
    assert all(c.oriented for c in P.couples() if P.quotient().node_of_row[0] in c.children)
    a, b = (P.with_identified(v) for v in P.generators(0, 1, 'HS'))
    assert a.canonical_key() != b.canonical_key() and a.multiplicity() == 1
    # orient(): side evidence pins a latent couple
    P = SL.Partition(2, sex=[0, 1])
    a = P.with_identified(P.generators(0, 1, 'HS')[0])
    assert a.copy().orient(a.slot(0, 'M')).multiplicity() == 1 and a.multiplicity() == 2
    # a symmetric hypothesis (full siblings) has one image
    fs = P.with_identified(P.generators(0, 1, 'FS')[0])
    assert fs.multiplicity() == 1 and fs.mirror_groups() == []
    cps = [c for c in fs.couples() if set(c.children) & set(fs.quotient().node_of_row)]
    assert len(cps) == 1 and set(cps[0].children) == set(fs.quotient().node_of_row) \
        and not cps[0].oriented


def test_names_and_pedigree_table():
    P = SL.Partition(3, sex=[0, 1, 0])
    P.identify_all(P.generators(0, 1, 'FS')[0])
    P.identify_all(P.generators(0, 2, 'HAV')[0])
    names = P.names(['b', 'a', 'c'])
    q = P.quotient()
    # the shared mother is named from the lowest-sorting person ('a'), others likewise
    assert names[q.cls[P.slot(0, 'M')]] == '~a.M'
    assert names[q.cls[P.slot(0, 'MM')]] == '~a.MM' == names[q.cls[P.slot(2, 'M')]]
    assert names[q.node_of_row[2]] == 'c'
    t = P.pedigree_table(['b', 'a', 'c'])
    assert t['sampled'].sum() == 3 and set(t['iid'][~t['sampled']]) == \
        {'~a.M', '~a.F', '~a.MM', '~c.F'}
    row = {x: k for k, x in enumerate(t['iid'])}
    assert t['mother'][row['c']] == '~a.MM' and t['mother'][row['~a.M']] == '~a.MM'
    assert t['father'][row['~a.M']] == '' and t['sex'][row['~a.F']] == 'male'
    assert len(P.pedigree_table(latent='all')['iid']) == q.n_classes


# ---- brute force ------------------------------------------------------------------------------

def test_bruteforce_three_people():
    # every set partition of the 9 slots of three people at depth 1 (21147 of them), with an
    # unknown sex and birth years that rule some placements out
    n, depth = 3, 1
    sex = np.array([0, 1, -1], dtype=np.int8)
    by = np.array([1990.0, 1960.0, np.nan])
    valid, seen = run_bruteforce(n, depth, sex, by, [list(range(n * SL.n_slots(depth)))])
    assert seen == 21147
    n_orbits = check_valid_set(n, depth, valid)
    assert len(valid) > 50 and n_orbits < len(valid)


def test_bruteforce_four_people():
    # four people at depth 1: female slots and male slots enumerated separately (a partition
    # mixing them breaks the sex constraint at once), every pair of partitions checked
    n, depth = 4, 1
    sex = np.array([0, 1, 0, 1], dtype=np.int8)
    by = np.full(n, np.nan)
    Sn = SL.n_slots(depth)
    fem = [i * Sn + 1 for i in range(n)] + [i * Sn for i in range(n) if sex[i] == 0]
    mal = [i * Sn + 2 for i in range(n)] + [i * Sn for i in range(n) if sex[i] == 1]
    valid, seen = run_bruteforce(n, depth, sex, by, [sorted(fem), sorted(mal)])
    assert seen == 203 * 203
    n_orbits = check_valid_set(n, depth, valid)
    assert len(valid) > 500 and n_orbits < len(valid)


def bruteforce_depth_two(full):
    # two people at depth 2: grandparents enter, so closure acts (M(i) ~ M(j) pulls in their
    # parents) and mirror images nest.  full=False holds the two people's own slots apart
    # (41209 labelings, for the test suite); full=True also places each person in the other's
    # ancestor slots (840420 labelings, about 90 s: python3 tests/api/test_ped_impute_slots.py
    # --slow)
    n, depth = 2, 2
    sex = np.array([0, 0], dtype=np.int8)
    by = np.full(n, np.nan)
    Sn = SL.n_slots(depth)
    fem = [i * Sn + k for i in range(n) for k in ((0, 1, 3, 5) if full else (1, 3, 5))]
    mal = [i * Sn + k for i in range(n) for k in (2, 4, 6)]
    valid, seen = run_bruteforce(n, depth, sex, by, [fem, mal])
    assert seen == (4140 if full else 203) * 203
    n_orbits = check_valid_set(n, depth, valid)
    assert n_orbits < len(valid)


def test_bruteforce_two_people_depth_two():
    bruteforce_depth_two(False)


# ---- kinship and typing on parent arrays ----------------------------------------------------

def simulate(seed, n_gen=4, n0=40, p_new=0.3, p_second=0.25, mean_kids=2.2):
    """A random multi-generation pedigree: couples formed at random within each generation
    and with unrelated newcomers (p_new), some remarriages (half-siblings), Poisson
    sibships.  Small p_new gives much consanguinity."""
    rng = np.random.default_rng(seed)
    mother, father, sex, gen = [], [], [], []

    def add(g, m=-1, f=-1):
        mother.append(m)
        father.append(f)
        gen.append(g)
        sex.append(int(rng.integers(0, 2)))
        return len(gen) - 1

    layer = [add(0) for _ in range(n0)]
    for g in range(1, n_gen):
        pool = layer + [add(g - 1) for _ in range(int(p_new * len(layer)))]
        fem = [x for x in pool if sex[x] == 0]
        mal = [x for x in pool if sex[x] == 1]
        rng.shuffle(fem)
        rng.shuffle(mal)
        k = min(len(fem), len(mal))
        couples = set(zip(fem[:k], mal[:k]))
        for _ in range(int(p_second * k)):
            couples.add((int(rng.choice(fem)), int(rng.choice(mal))))
        nxt = []
        for mo, fa in sorted(couples):
            for _ in range(rng.poisson(mean_kids)):
                nxt.append(add(g, mo, fa))
        layer = nxt
    return (np.array(mother), np.array(father), np.array(sex, dtype=np.int8), np.array(gen))


def test_kinship_against_recursion():
    for seed, p_new in ((11, 0.05), (12, 0.4)):
        m, f, sex, gen = simulate(seed, n_gen=5, n0=16, p_new=p_new)
        nodes = np.arange(m.size)
        rng = np.random.default_rng(seed)
        a, b = rng.choice(nodes, 300), rng.choice(nodes, 300)
        memo = {}
        ref = np.array([phi_recursive(m.tolist(), f.tolist(), x, y, memo) for x, y in zip(a, b)])
        assert np.abs(SL.kinship_pairs(m, f, a, b) - ref).max() < 1e-12
        sel = rng.choice(nodes, 40, replace=False)
        K = SL.kinship_matrix(m, f, sel).toarray()
        ref = np.array([[phi_recursive(m.tolist(), f.tolist(), x, y, memo) for y in sel]
                        for x in sel])
        assert np.abs(K - ref).max() < 1e-12
        F = SL.inbreeding(m, f, sel)
        assert np.abs(F - (2 * np.diag(ref) - 1)).max() < 1e-12
        if p_new < 0.1:
            assert (F > 0).any()
        dense_max = SL._DENSE_MAX                   # the sparse path of large pedigrees too
        try:
            SL._DENSE_MAX = 0
            assert np.abs(SL.kinship_matrix(m, f, sel).toarray() - ref).max() < 1e-12
            assert np.abs(SL.inbreeding(m, f, sel) - F).max() < 1e-12
        finally:
            SL._DENSE_MAX = dense_max
    assert raises(ValueError, SL.kinship_pairs, [1, 0], [-1, -1], [0], [1])     # a cycle


def test_typing_against_wright_paths():
    # the slot partition of a known pedigree types every pair as the Wright paths do, and as
    # the parent arrays do directly
    for seed, p_new in ((21, 0.05), (22, 0.4)):
        m, f, sex, gen = simulate(seed, n_gen=4, n0=14, p_new=p_new)
        rows = np.flatnonzero(gen >= 1)
        P = SL.Partition.from_parents(m, f, rows, sex=sex, depth=3)
        types = P.pair_types()
        ml, fl = m.tolist(), f.tolist()
        seen = set()
        for i in range(rows.size):
            for j in range(rows.size):
                w = wright_type(ml, fl, rows[i], rows[j])
                assert types[i, j] == SL.to_type_space(w), (i, j, types[i, j], w)
                assert SL.relationship(m, f, rows[i], rows[j])[0] == w
                seen.add(w)
        assert {'u1v1a2', 'u1v1a1', 'u2v2a2', 'UN'} <= seen
        assert np.abs(P.kinship_matrix() - SL.kinship_matrix(m, f, rows).toarray()).max() < 1e-12


# ---- popstatgensim -----------------------------------------------------------------------------

def relate_type(ped, a, b):
    """The type popstatgensim's relate implies: its blood paths (lineal, or one mating chain
    of one couple (N_mu 1) or through one shared parent (N_mu 2), both ends descending),
    distinct by their people; one gives (u, v, a), two first-cousin paths through different
    couples give DFC, more are complex."""
    r = ped.relate(a, b, max_depth=4, max_mating=2)
    found = {}
    for p in r.paths:
        mc = p.signature.mating_chains
        if not mc:
            s = p.steps_a
            found[((s, 0, 1) if s > 0 else (0, -s, 1), frozenset(p.nodes))] = 1
        elif len(mc) == 1 and mc[0][1] == 2 and mc[0][0] in (1, 2):
            found[((abs(p.steps_a), abs(p.steps_b), 2 if mc[0][0] == 1 else 1),
                   frozenset(p.nodes))] = 1
    keys = list(found)
    if not keys:
        return 'UN'
    if len(keys) == 1:
        return T.type_code(*keys[0][0])
    if (len(keys) == 2 and all(k[0] == (2, 2, 2) for k in keys)
            and keys[0][1] & keys[1][1] == {a, b}):
        return 'u2v2a4'
    return 'CX'


def test_typing_and_kinship_against_popstatgensim():
    Pedigree = psgs_pedigree()
    if Pedigree is None:
        return
    seen = set()
    for seed, p_new in ((1, 0.3), (2, 0.05)):
        m, f, sex, gen = simulate(seed, p_new=p_new)
        ped = Pedigree(m, f, gen, sex=sex)
        rng = np.random.default_rng(seed + 100)
        cand = np.flatnonzero(gen >= 1)
        rows = np.sort(rng.choice(cand, int(0.7 * cand.size), replace=False))
        P = SL.Partition.from_parents(m, f, rows, sex=sex, depth=3)
        Kp = ped.kinship_matrix(rows).toarray()
        assert np.abs(P.kinship_matrix() - Kp).max() < 1e-12
        iu = np.triu_indices(rows.size, 1)
        rel = np.flatnonzero(Kp[iu] > 0)
        unr = rng.choice(np.flatnonzero(Kp[iu] == 0), 100, replace=False)
        for x in np.concatenate([rel, unr]):
            i, j = iu[0][x], iu[1][x]
            mine = P.relationship(i, j)[0]
            assert mine == relate_type(ped, int(rows[i]), int(rows[j])), (seed, i, j, mine)
            seen.add(mine)
    assert {'u1v1a2', 'u1v1a1', 'u1v2a2', 'u2v2a2', 'u2v2a4', 'u3v3a2', 'CX', 'UN'} <= seen


def test_from_pedigree_against_popstatgensim():
    Pedigree = psgs_pedigree()
    if Pedigree is None:
        return
    for seed, p_new, base in ((5, 0.3, 2), (6, 0.05, None)):
        m, f, sex, gen = simulate(seed, n_gen=6, n0=30, p_new=p_new)
        rng = np.random.default_rng(seed)
        cand = np.flatnonzero(gen >= 3)
        rows = rng.permutation(rng.choice(cand, int(0.6 * cand.size), replace=False))
        fs = FamilyStructure.from_pedigree(Pedigree(m, f, gen, sex=sex), rows,
                                           base_generation=base)
        # the same pedigree with from_pedigree's latent founders for missing parents
        mt, ft = m.copy(), f.copy()
        if base is not None:
            mt[gen <= base] = -1
            ft[gen <= base] = -1
        pm, pf = mt[rows].copy(), ft[rows].copy()
        im, jf = np.flatnonzero(pm < 0), np.flatnonzero(pf < 0)
        pm[im] = m.size + np.arange(im.size)
        pf[jf] = m.size + im.size + np.arange(jf.size)
        k = im.size + jf.size
        mx, fx = np.concatenate([m, np.full(k, -1)]), np.concatenate([f, np.full(k, -1)])
        mx[rows], fx[rows] = pm, pf
        gx = np.concatenate([gen, gen[rows[im]] - 1, gen[rows[jf]] - 1])
        sx = np.concatenate([sex, np.zeros(im.size, np.int8), np.ones(jf.size, np.int8)])
        ped = Pedigree(mx, fx, gx, sex=sx)
        assert k > 0 and np.array_equal(fs.sex, sex[rows])

        def kin(a, b):
            return ped.kinship(a, b, base_generation=base)

        row_of = {int(x): r for r, x in enumerate(rows)}
        assert np.array_equal(fs.mother_row, [row_of.get(int(x), -1) for x in pm])
        assert np.array_equal(fs.father_row, [row_of.get(int(x), -1) for x in pf])
        pc = fs.proband_couple
        assert np.array_equal(pc['row'], np.arange(rows.size))
        C = len(fs.couples['couple_id'])
        cm, cf = np.full(C, -1), np.full(C, -1)
        cm[pc['couple_id']], cf[pc['couple_id']] = pm[pc['row']], pf[pc['row']]
        assert np.array_equal(fs.family, pc['couple_id'])
        c = fs.couples
        assert np.array_equal(c['phi_mm'], kin(cm, cm)) and np.array_equal(c['phi_ff'], kin(cf, cf))
        assert np.array_equal(c['phi_mf'], kin(cm, cf)) and c['oriented'].all()
        # kinship_expected: the diagonal and every nonzero pair, nothing else
        K = ped.kinship_matrix(rows, base_generation=base).toarray()
        ke = fs.kinship_expected
        G = np.zeros_like(K)
        G[ke['row1'], ke['row2']] = ke['phi']
        assert np.array_equal(np.triu(G), np.triu(K))
        assert np.array_equal(np.sort(ke['row1'] * rows.size + ke['row2']),
                              np.flatnonzero(np.triu(K + np.eye(rows.size)).ravel()))
        # couple_relative: every (couple, row) with kinship to either parent, exactly
        PM = kin(np.repeat(cm, rows.size), np.tile(rows, C)).reshape(C, -1)
        PF = kin(np.repeat(cf, rows.size), np.tile(rows, C)).reshape(C, -1)
        cr = fs.couple_relative
        listed = np.zeros(PM.shape, dtype=bool)
        listed[cr['couple_id'], cr['genotyped_row']] = True
        assert np.array_equal(listed, (PM > 0) | (PF > 0))
        assert np.array_equal(cr['phi_mother'], PM[cr['couple_id'], cr['genotyped_row']])
        assert np.array_equal(cr['phi_father'], PF[cr['couple_id'], cr['genotyped_row']])
        # a genotyped mother is a relative of her own couple, with her self-kinship
        gm = np.flatnonzero(fs.mother_row >= 0)
        assert gm.size
        for r in gm[:20]:
            cid = fs.family[r]
            sel = (cr['couple_id'] == cid) & (cr['genotyped_row'] == fs.mother_row[r])
            assert sel.sum() == 1 and cr['phi_mother'][sel][0] == c['phi_mm'][cid]
            assert cr['phi_father'][sel][0] == c['phi_mf'][cid]
        # couple_couple: every pair c1 < c2 with any kinship between their parents
        i1, i2 = np.triu_indices(C, 1)
        vals = {'phi_mm': kin(cm[i1], cm[i2]), 'phi_mf': kin(cm[i1], cf[i2]),
                'phi_fm': kin(cf[i1], cm[i2]), 'phi_ff': kin(cf[i1], cf[i2])}
        nz = np.flatnonzero(sum(v > 0 for v in vals.values()))
        cc = fs.couple_couple
        assert np.array_equal(cc['couple_id1'], i1[nz]) and np.array_equal(cc['couple_id2'], i2[nz])
        for name, v in vals.items():
            assert np.array_equal(cc[name], v[nz])


# ---- from_pedigree without popstatgensim -----------------------------------------------------

def test_from_pedigree_small():
    # grandparents 0, 1; their children 2 (f) and 3 (m); 2 x 4 -> 5, 6 (full sibs);
    # 3 x 7 -> 8; 2 x 9 -> 10 (half sib of 5 and 6).  Genotyped rows: 5, 6, 10, 8, 2
    m = [-1, -1, 0, 0, -1, 2, 2, -1, 7, -1, 2]
    f = [-1, -1, 1, 1, -1, 4, 4, -1, 3, -1, 9]
    sex = [0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0]
    rows = np.array([5, 6, 10, 8, 2])
    fs = FamilyStructure.from_pedigree({'mother': m, 'father': f, 'sex': sex}, rows)
    assert np.array_equal(fs.family, [0, 0, 1, 2, 3])
    assert np.array_equal(fs.mother_row, [4, 4, 4, -1, -1])
    assert np.array_equal(fs.father_row, [-1, -1, -1, -1, -1])
    assert fs.sex.dtype == np.int8 and np.array_equal(fs.sex, [0, 1, 0, 1, 0])
    cr = {(c, r): (pm, pf) for c, r, pm, pf in zip(*(fs.couple_relative[k] for k in (
        'couple_id', 'genotyped_row', 'phi_mother', 'phi_father')))}
    assert cr[(0, 0)] == (0.25, 0.25) and cr[(0, 2)] == (0.25, 0.0)     # half sib: mother only
    assert cr[(0, 4)] == (0.5, 0.0)                    # the genotyped mother, her own couple
    assert cr[(0, 3)] == (0.125, 0.0)                  # cousin 8 is the mother's nephew
    assert cr[(2, 4)] == (0.0, 0.25)                   # 8's father is 2's brother
    assert cr[(3, 4)] == (0.25, 0.25)                  # 2 is a child of couple (0, 1)
    assert (3, 0) in cr and cr[(3, 0)] == (0.125, 0.125)   # grandparents of 5
    cc = {(a, b): tuple(x) for a, b, *x in zip(*(fs.couple_couple[k] for k in (
        'couple_id1', 'couple_id2', 'phi_mm', 'phi_mf', 'phi_fm', 'phi_ff')))}
    assert cc[(0, 1)] == (0.5, 0.0, 0.0, 0.0)          # half sibs share their mother
    assert cc[(0, 2)] == (0.0, 0.25, 0.0, 0.0)         # sister and brother
    assert cc[(0, 3)] == (0.25, 0.25, 0.0, 0.0)        # mother 2 is a child of couple 3
    assert (1, 2) in cc and (2, 3) in cc
    ke = {(a, b): p for a, b, p in zip(*(fs.kinship_expected[k] for k in ('row1', 'row2', 'phi')))}
    assert ke[(0, 1)] == 0.25 and ke[(0, 2)] == 0.125 and ke[(0, 3)] == 0.0625
    assert ke[(0, 4)] == 0.25 and all(ke[(r, r)] == 0.5 for r in range(5))
    assert len(fs.couples['couple_id']) == 4 and (fs.couples['phi_mf'] == 0).all()
    # a founder's missing parents are latent founders of that row alone
    fs2 = FamilyStructure.from_pedigree({'mother': m, 'father': f}, [4, 7])
    assert np.array_equal(fs2.family, [0, 1]) and (fs2.sex == -1).all()
    assert len(fs2.couple_couple['couple_id1']) == 0
    assert raises(ValueError, FamilyStructure.from_pedigree, {'mother': m, 'father': f}, [5, 5])
    assert raises(ValueError, FamilyStructure.from_pedigree, {'mother': m, 'father': f}, [5],
                  base_generation=1)


def test_moment_tables_of_a_partition():
    # the tables of a hypothesis, computed on its quotient: aunt X of full sibs A, B
    P = SL.Partition(3, sex=[0, 1, 0])
    P.identify_all(P.generators(0, 1, 'FS')[0])
    P.identify_all(P.generators(0, 2, 'AV')[0])
    q = P.quotient()
    M, F = q.mother[q.node_of_row[0]], q.father[q.node_of_row[0]]
    t = moment_tables(q.mother, q.father, q.node_of_row, [M], [F],
                      row_couple=[0, 0, -1], couple_oriented=[False])
    cr = t['couple_relative']
    assert np.array_equal(cr['genotyped_row'], [0, 1, 2])
    assert np.array_equal(cr['phi_mother'], [0.25, 0.25, 0.25])      # X is M's full sister
    assert np.array_equal(cr['phi_father'], [0.25, 0.25, 0.0])
    assert np.array_equal(t['proband_couple']['row'], [0, 1]) and not t['couples']['oriented'][0]
    for name in ('couples', 'proband_couple', 'couple_relative', 'couple_couple',
                 'kinship_expected'):
        S.validate_table(name, t[name])


if __name__ == '__main__':
    if '--slow' in sys.argv:
        bruteforce_depth_two(True)
        print('ok   bruteforce_depth_two(full=True)')
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
