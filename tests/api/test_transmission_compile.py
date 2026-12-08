#!/usr/bin/env python3
"""falconer.fam_impute.transmission, the pedigree compiler (TM-1; design
notes/fam_impute/descent_design.md sections 3.1 and 3.3).

Checks, by brute force over every state of small pedigrees (the prototype's families, a
first-cousin loop with an inbred child, an unoriented founder couple, a latent parent with two
unoriented partners, labeled and unlabeled people mixed, a labeled founder, a missing parent,
barren relatives):
  * the reductions are exact: the full model (every meiosis tracked, a label state for every
    labeled person) maps onto the compiled states, every compiled state has the same number of
    preimages, and the joint partition (observed people and targets) and the pair summary agree
    state by state;
  * the events are the reductions of single flips: a crossover in any meiosis or a label switch
    in the full model moves the compiled state by exactly its event's mask;
  * the lazy enumeration equals brute-force filtering of all compiled states, for partitions,
    pair summaries with and without self entries, and with fixed bits;
  * `closure` is the part of the compatible set reachable by single events; `transitions`
    lists exactly the single-event moves;
  * orientation bits change no partition and carry the event and label metadata;
  * the shape cache shares a compiled object between relabeled copies of one pedigree, and the
    window of a couple follows the degree cap;
  * with popstatgensim on the path, the simulator's own transmitted strands map to compiled
    states whose partitions equal the partition of its founder-haplotype origins.
Simulated data only.

    python3 tests/api/test_transmission_compile.py        (or: pytest tests/api)
"""
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.fam_impute import transmission as T  # noqa: E402
from falconer.fam_impute import FamilyGraph  # noqa: E402


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


# ---- pedigrees ----------------------------------------------------------------------------------

class Ped:
    """A pedigree built in topological order: add(mother, father, sex, genotyped, labeled)."""

    def __init__(self):
        self.mo, self.fa, self.sex, self.gen, self.lab = [], [], [], [], []

    def add(self, mo=-1, fa=-1, sex=0, geno=False, lab=False):
        self.mo.append(mo)
        self.fa.append(fa)
        self.sex.append(sex)
        self.gen.append(bool(geno))
        self.lab.append(bool(lab and geno))
        return len(self.mo) - 1

    def args(self):
        return dict(mother=np.array(self.mo), father=np.array(self.fa),
                    genotyped=np.array(self.gen), labeled=np.array(self.lab),
                    sex=np.array(self.sex, np.int8))


def proto(nkids=2, mat='none', pat='none', father_geno=False, halfsib=False, lab=False):
    """The prototype's families (descent_sim.build): relatives per side none, aunt, aunt2, gp,
    gp1, cousin, aunt_cousin.  Returns (Ped, targets)."""
    P = Ped()
    par = {}
    for side, rel, sex in (('M', mat, 0), ('F', pat, 1)):
        g = father_geno and side == 'F'
        if rel == 'none':
            par[side] = P.add(sex=sex, geno=g, lab=lab)
            continue
        gm = P.add(sex=0, geno=rel in ('gp', 'gp1'), lab=lab)
        gf = P.add(sex=1, geno=rel == 'gp', lab=lab)
        par[side] = P.add(gm, gf, sex, g, lab)
        for _ in range({'aunt': 1, 'aunt2': 2}.get(rel, 0)):
            P.add(gm, gf, 0, True, lab)
        if rel in ('cousin', 'aunt_cousin'):
            la = P.add(gm, gf, 0, rel == 'aunt_cousin', lab)
            sp = P.add(sex=1)
            P.add(la, sp, 0, True, lab)
    for c in range(nkids):
        P.add(par['M'], par['F'], c % 2, True, lab)
    if halfsib:
        of = P.add(sex=1)
        P.add(par['M'], of, 0, True, lab)
    tg = [par[s] for s in 'MF' if not P.gen[par[s]]]
    return P, tg


# ---- the full model, independently -------------------------------------------------------------

class Full:
    """Every meiosis tracked, a label state for every labeled person (founders included)."""

    def __init__(self, P, targets):
        self.P = P
        n = len(P.mo)
        self.n = n
        self.mei = [(v, u) for v in range(n) for u, p in ((0, P.mo[v]), (1, P.fa[v])) if p >= 0]
        self.mbit = {m: k for k, m in enumerate(self.mei)}
        self.lpeople = [v for v in range(n) if P.lab[v]]
        self.sbit = {v: len(self.mei) + k for k, v in enumerate(self.lpeople)}
        self.nb = len(self.mei) + len(self.lpeople)
        self.obs = [v for v in range(n) if P.gen[v]]
        self.targets = list(targets)

    def alleles(self, S):
        P, al, nid = self.P, [], 0
        for v in range(self.n):
            a = []
            for u, p in ((0, P.mo[v]), (1, P.fa[v])):
                if p < 0:
                    a.append(('f', v, u))
                else:
                    a.append(al[p][(S >> self.mbit[(v, u)]) & 1])
            al.append(a)
        return al

    def sigma(self, S, v):
        return (S >> self.sbit[v]) & 1

    def ids(self, S, al, v):
        if self.P.lab[v]:
            return (al[v][0], al[v][1]) if self.sigma(S, v) else (al[v][1], al[v][0])
        return tuple(al[v])

    def partition(self, S, targets=False):
        al = self.alleles(S)
        cls = {}
        for j, v in enumerate(self.obs):
            h = self.ids(S, al, v)
            if self.P.lab[v]:
                cls.setdefault(h[0], []).append(2 * j)
                cls.setdefault(h[1], []).append(2 * j + 1)
            else:
                cls.setdefault(h[0], []).append(2 * j)
                cls.setdefault(h[1], []).append(2 * j)
        if targets:
            for t, v in enumerate(self.targets):
                ex = self.P.mo[v] < 0 and self.P.fa[v] < 0
                for u in (0, 1):
                    cls.setdefault(al[v][u], []).append(2 * len(self.obs) + 2 * t
                                                        + (0 if ex else u))
        return T.Partition(tuple(sorted(tuple(sorted(c)) for c in cls.values())))

    def pairs(self, S, self_ibd=False):
        al = self.alleles(S)
        ids = [self.ids(S, al, v) for v in self.obs]
        lab = [self.P.lab[v] for v in self.obs]
        codes = []
        for a, b in itertools.combinations(range(len(self.obs)), 2):
            A, B = ids[a], ids[b]
            if lab[a] and lab[b]:
                c = sum((A[x] == B[y]) << (2 * x + y) for x in (0, 1) for y in (0, 1))
            elif lab[a] or lab[b]:
                L, U = (A, B) if lab[a] else (B, A)
                c = sum(U.count(L[x]) * 3 ** x for x in (0, 1))
            else:
                c = sum(min(A.count(z), B.count(z)) for z in set(A))
            codes.append(c)
        return T.PairObservation(tuple(codes),
                                 tuple(int(i[0] == i[1]) for i in ids) if self_ibd else None)

    def reduce(self, cp, S, o=0):
        """The compiled state of a full state (orientation bits set to o)."""
        nodes = cp.nodes.tolist()
        pin_of = {p: (c, u) for c, u, p in cp.pinned}
        out = 0
        for b in range(cp.B):
            k = int(cp.bit_kind[b])
            if k == T.KIND_MEIOSIS:
                c, u, p = int(cp.bit_person[b]), int(cp.bit_side[b]), int(cp.bit_parent[b])
                s = (S >> self.mbit[(nodes[c], u)]) & 1
                founder = cp.mother[p] < 0 and cp.father[p] < 0
                if founder and p in pin_of:
                    c0, u0 = pin_of[p]
                    s ^= (S >> self.mbit[(nodes[c0], u0)]) & 1
                elif founder and cp.labeled[p]:
                    s ^= 1 - self.sigma(S, nodes[p])
                out |= s << b
            elif k == T.KIND_LABEL:
                out |= self.sigma(S, nodes[int(cp.bit_person[b])]) << b
            else:
                out |= o << b
        return out


def compile_for(P, targets, **kw):
    a = P.args()
    return T.compile_pedigree(a['mother'], a['father'], genotyped=a['genotyped'],
                              labeled=a['labeled'], sex=a['sex'], targets=targets, **kw)


def local_targets_ok(cp, F):
    assert [int(cp.nodes[t]) for t in cp.targets] == sorted(F.targets)


# ---- brute-force checks ------------------------------------------------------------------------

def check_reduction(P, targets, max_full=16, **kw):
    """Partitions, pairs and preimage counts of the compiled states against the full model,
    and events against single flips.  Returns the compiled pedigree."""
    cp = compile_for(P, targets, **kw)
    F = Full(P, sorted(targets))
    local_targets_ok(cp, F)
    assert F.nb <= max_full, F.nb
    pre = np.zeros(1 << cp.B, dtype=np.int64)
    ev_of = {}
    for e in cp.events:
        key = ('m', int(cp.nodes[e.person]), e.side) if e.kind == T.KIND_MEIOSIS \
            else ('l', int(cp.nodes[e.person]))
        ev_of.setdefault(key, []).append(e.mask)
    silent = {('m', int(cp.nodes[c]), u) for c, u, p in cp.silent}
    flips = [(('m',) + m, 1 << F.mbit[m]) for m in F.mei] + \
            [(('l', v), 1 << F.sbit[v]) for v in F.lpeople]
    lab_founders = {int(cp.nodes[v]) for v in range(cp.n)
                    if cp.labeled[v] and cp.mother[v] < 0 and cp.father[v] < 0}
    kept = set(cp.nodes.tolist())
    for S in range(1 << F.nb):
        s = F.reduce(cp, S)
        pre[s] += 1
        assert cp.partition(s, targets=True) == F.partition(S, targets=True)
        assert cp.pairs(s, self_ibd=True) == F.pairs(S, self_ibd=True)
        for key, fm in flips:
            d = F.reduce(cp, S ^ fm) ^ s
            if key[1] not in kept:
                want = [0]                            # a pruned (barren) node's meiosis
            elif key[0] == 'l' and key[1] in lab_founders:
                want = ev_of.get(key, [0])            # all her meioses (none: nothing)
            elif key in silent:
                want = [0]
            else:
                want = ev_of[key]
            assert len(want) == 1 and d == want[0], (key, d, want)
    # each compiled state (orientation bits 0) stands for the same number of full states
    om = sum(1 << b for b in cp._orient_bits)
    hit = pre[[s for s in range(1 << cp.B) if not s & om]]
    assert (hit == hit[0]).all() and hit[0] == 1 << (F.nb - cp.B + len(cp._orient_bits))
    assert pre.sum() == hit.sum()
    return cp


def check_enumeration(cp, rng, n_fixed_trials=3):
    """Lazy enumeration against brute-force filtering, for all observation kinds."""
    states = list(range(1 << cp.B))
    for kind in ('partition', 'pairs', 'pairs_self'):
        if kind == 'partition':
            obs = [cp.partition(s) for s in states]
        else:
            obs = [cp.pairs(s, self_ibd=kind == 'pairs_self') for s in states]
        groups = {}
        for s, o in zip(states, obs):
            groups.setdefault(o, []).append(s)
        for o, want in groups.items():
            got = list(cp.iter_compatible(o))
            assert sorted(got) == want, kind
            cs = cp.compatible(o, cap=max(1, len(want) - 1))
            assert cs.complete == (len(want) <= max(1, len(want) - 1))
            assert cs.stopped == (None if cs.complete else 'cap')
            # the work limit: a prefix of the depth-first order, flagged when it stops early
            for m in (0, 1, 3):
                cs = cp.compatible(o, max_steps=m)
                assert cs.states == got[:len(cs.states)]
                assert cs.complete == (cs.stopped is None)
                assert list(cp.iter_compatible(o, max_steps=m)) == cs.states
            if len(want) < 64:
                assert cp.compatible(o, max_steps=10 ** 9).states == got
        # fixed bits
        for _ in range(n_fixed_trials):
            if not cp.B:
                break
            bits = rng.choice(cp.B, size=min(cp.B, 2), replace=False).tolist()
            fx = {int(b): int(rng.integers(2)) for b in bits}
            o = obs[int(rng.integers(len(states)))]
            want = [s for s in groups[o] if all(((s >> b) & 1) == v for b, v in fx.items())]
            assert sorted(cp.iter_compatible(o, fixed=fx)) == want
    return groups


def check_closure(cp, groups, rng, trials=5):
    """closure() is the reachable part of the compatible set under single events."""
    keys = list(groups)
    for _ in range(trials):
        o = keys[int(rng.integers(len(keys)))]
        C = set(groups[o])
        seed = groups[o][int(rng.integers(len(C)))]
        reach, stack = {seed}, [seed]
        while stack:
            s = stack.pop()
            for e in cp.events:
                t = s ^ e.mask
                if t in C and t not in reach:
                    reach.add(t)
                    stack.append(t)
        got = cp.closure([seed], o)
        assert got.complete and set(got.states) == reach and len(got.states) == len(reach)
        src, dst, ev = cp.transitions(sorted(C))
        St = sorted(C)
        n_moves = sum(1 for s in St for e in cp.events if (s ^ e.mask) in C)
        assert src.size == n_moves
        for i, j, k in zip(src, dst, ev):
            assert St[j] == St[i] ^ cp.events[k].mask


# ---- tests ------------------------------------------------------------------------------------

def test_prototype_families():
    rng = np.random.default_rng(1)
    expect_B = {}
    for kw, lab, b in [(dict(nkids=2), False, 2), (dict(nkids=2), True, 4),
                       (dict(nkids=2, mat='aunt', pat='aunt'), False, 8),
                       (dict(nkids=2, mat='aunt'), True, 8),
                       (dict(nkids=2, mat='gp', pat='gp'), False, 4),
                       (dict(nkids=2, mat='gp1'), True, 6),
                       (dict(nkids=2, halfsib=True), True, 6),
                       (dict(nkids=1, mat='aunt', father_geno=True), True, 6),
                       (dict(nkids=1, mat='gp', father_geno=True), False, 1),
                       (dict(nkids=2, mat='cousin'), False, 6),
                       (dict(nkids=2, mat='aunt_cousin'), True, 10),
                       (dict(nkids=3, mat='aunt'), False, 7)]:
        P, tg = proto(lab=lab, **kw)
        cp = check_reduction(P, tg)
        assert cp.B == b, (kw, lab, cp.B, b)
        groups = check_enumeration(cp, rng)
        check_closure(cp, groups, rng)
        expect_B[str(kw) + str(lab)] = cp.B
    # the design's examples (3.1): a sibship of n with latent parents has 2(n-1) states
    for nk in (1, 2, 3, 4):
        P, tg = proto(nkids=nk)
        assert compile_for(P, tg).B == 2 * (nk - 1)
    # the compatible sets of the prototype's "aunt on each side" family (design table 7.2:
    # unphased mean 11.0, max 16): exact, from all states
    P, tg = proto(nkids=2, mat='aunt', pat='aunt')
    cp = compile_for(P, tg)
    sizes = {}
    for s in range(1 << cp.B):
        o = cp.pairs(s)
        sizes[o] = sizes.get(o, 0) + 1
    tot = sum(v * v for v in sizes.values()) / float(1 << cp.B)
    assert abs(tot - 11.0) < 1e-12 and max(sizes.values()) == 16


def test_loop_and_inbreeding():
    """First cousins (latent) with a genotyped child, her genotyped sib, a genotyped
    grandparent and a genotyped aunt: a loop, and a child whose two alleles can be IBD."""
    rng = np.random.default_rng(2)
    P = Ped()
    gm = P.add(sex=0, geno=True)
    gf = P.add(sex=1)
    a1 = P.add(gm, gf, 0)
    a2 = P.add(gm, gf, 1)
    s1 = P.add(sex=1)
    s2 = P.add(sex=0)
    m = P.add(a1, s1, 0)
    f = P.add(s2, a2, 1)
    P.add(m, f, 0, True)
    P.add(m, f, 1, True)
    cp = check_reduction(P, [m, f])
    groups = check_enumeration(cp, rng)
    check_closure(cp, groups, rng)
    # some state makes a child autozygous, and self entries then narrow the compatible set
    auto = [s for s in range(1 << cp.B) if any(cp.pairs(s, self_ibd=True).self_ibd)]
    assert auto
    o = cp.pairs(auto[0])
    o_self = cp.pairs(auto[0], self_ibd=True)
    assert len(cp.compatible(o_self)) < len(cp.compatible(o))
    # the same with labels
    P.lab = [g for g in P.gen]
    cp = check_reduction(P, [m, f])
    check_enumeration(cp, rng)


def test_unoriented_couples():
    rng = np.random.default_rng(3)
    # a latent founder couple of unknown orientation with three genotyped children, labeled,
    # and a genotyped aunt of the graph mother
    P = Ped()
    gm = P.add(sex=0)
    gf = P.add(sex=1)
    mo = P.add(gm, gf, 0)
    P.add(gm, gf, 0, True, True)
    fa = P.add(sex=1)
    kids = [P.add(mo, fa, 0, True, True) for _ in range(2)]
    cp = check_reduction(P, [mo, fa], unoriented=[(mo, fa)])
    assert cp.counts()['orientation'] == 1
    ob = cp._orient_bits[0]
    # the orientation bit is constant (no event) and changes no partition
    assert all(not (e.mask >> ob) & 1 for e in cp.events)
    for s in range(1 << cp.B):
        assert cp.partition(s ^ (1 << ob), targets=True) == cp.partition(s, targets=True)
    # meioses out of the couple's members carry the bit; meioses into them do not
    loc = {int(v): i for i, v in enumerate(cp.nodes)}
    for e in cp.events:
        if e.kind == T.KIND_MEIOSIS:
            assert (e.orient == ob) == (e.parent in (loc[mo], loc[fa]))
    # the children's label states are read against the couple's orientation
    for k in kids:
        assert cp.label_orientation[cp.label_bit[loc[k]]] == ob
    groups = check_enumeration(cp, rng)
    check_closure(cp, groups, rng)
    # every compatible set holds both orientations, unless the bit is fixed
    o = cp.partition(5)
    full = cp.compatible(o).states
    half = cp.compatible(o, fixed={ob: 0}).states
    assert len(full) == 2 * len(half)
    # 'exchangeable': no bit, and the same partitions
    cx = compile_for(P, [mo, fa], unoriented=[(mo, fa)], orientation='exchangeable')
    assert cx.B == cp.B - 1 and cx.counts()['orientation'] == 0
    # a latent parent with two partners, both couples unoriented: one group, one bit
    P = Ped()
    m = P.add(sex=0)
    f1 = P.add(sex=1)
    f2 = P.add(sex=1)
    c1 = [P.add(m, f1, 0, True) for _ in range(2)]
    c2 = P.add(m, f2, 1, True)
    cp = check_reduction(P, [m, f1, f2], unoriented=[(m, f1), (m, f2)])
    assert cp.counts()['orientation'] == 1 and len(cp.orientation_groups) == 1
    assert c1 and c2
    # two unrelated unoriented couples: two bits
    P2 = Ped()
    for _ in range(2):
        a = P2.add(sex=0)
        b = P2.add(sex=1)
        P2.add(a, b, 0, True)
        P2.add(a, b, 0, True)
    cp2 = compile_for(P2, [0, 1, 4, 5], unoriented=[(0, 1), (4, 5)])
    assert cp2.counts()['orientation'] == 2


def test_mixed_labels_founders_missing_parent():
    rng = np.random.default_rng(4)
    # mixed: labeled children, an unlabeled aunt, a labeled genotyped grandmother (founder),
    # a father with a missing parent (one side a fresh founder allele)
    P = Ped()
    gm = P.add(sex=0, geno=True, lab=True)
    gf = P.add(sex=1)
    mo = P.add(gm, gf, 0)
    P.add(gm, gf, 0, True, False)
    pgm = P.add(sex=0)
    fa = P.add(pgm, -1, 1)
    P.add(mo, fa, 0, True, True)
    P.add(mo, fa, 1, True, False)
    cp = check_reduction(P, [mo, fa])
    # the labeled founder: no pin, no label state; a label switch flips both her meioses
    loc = {int(v): i for i, v in enumerate(cp.nodes)}
    assert loc[gm] not in cp.label_bit
    sw = [e for e in cp.events if e.kind == T.KIND_LABEL and e.person == loc[gm]]
    assert len(sw) == 1 and bin(sw[0].mask).count('1') == 2
    groups = check_enumeration(cp, rng)
    check_closure(cp, groups, rng)
    # a mixed pair: the class of haplotype 1 of a labeled child can hold an unlabeled allele
    mixed = False
    j_lab = [j for j, v in enumerate(cp.observed) if cp.labeled[v]]
    j_unl = [j for j, v in enumerate(cp.observed) if not cp.labeled[v]]
    for s in range(1 << cp.B):
        for c in cp.partition(s).classes:
            if any(x // 2 in j_lab for x in c) and any(x // 2 in j_unl for x in c):
                mixed = True
    assert mixed


def test_pruning_and_targets():
    # a latent great-aunt line without genotyped descendants is dropped; targets kept
    P = Ped()
    gm = P.add(sex=0)
    gf = P.add(sex=1)
    mo = P.add(gm, gf, 0)
    au = P.add(gm, gf, 0)                 # latent aunt, no genotyped descendant: barren
    sp = P.add(sex=1)
    P.add(au, sp, 0)                      # her latent child
    fa = P.add(sex=1)
    P.add(mo, fa, 0, True)
    P.add(mo, fa, 0, True)
    cp = compile_for(P, [mo, fa])
    assert au not in cp.nodes.tolist() and sp not in cp.nodes.tolist()
    cp_all = compile_for(P, [mo, fa], prune=False)
    assert cp_all.n == len(P.mo) and cp_all.B > cp.B
    # the latent aunt as a target is kept
    cp_t = compile_for(P, [mo, fa, au])
    assert au in cp_t.nodes.tolist()
    check_reduction(P, [mo, fa, au])
    # default targets: the latent parents of genotyped people
    a = P.args()
    cd = T.compile_pedigree(a['mother'], a['father'], genotyped=a['genotyped'])
    assert sorted(cd.nodes[cd.targets].tolist()) == [mo, fa]


def test_validation():
    mo, fa = np.array([-1, -1, 0]), np.array([-1, -1, 1])
    g = np.array([False, False, True])
    assert raises(ValueError, T.compile_pedigree, mo, fa, genotyped=g[:2])
    assert raises(ValueError, T.compile_pedigree, mo, fa, genotyped=g,
                  labeled=np.array([True, False, False]))
    assert raises(ValueError, T.compile_pedigree, mo, fa, genotyped=g, targets=[2])
    assert raises(ValueError, T.compile_pedigree, np.array([2, -1, 0]), np.array([1, -1, 1]),
                  genotyped=g)                                        # a cycle
    assert raises(ValueError, T.compile_pedigree, mo, fa, genotyped=g, orientation='x')
    cp = T.compile_pedigree(mo, fa, genotyped=g)
    assert cp.B == 0 and cp.pairs(0).codes == () and len(cp.compatible(cp.partition(0))) == 1
    assert raises(ValueError, cp.compatible, T.PairObservation((1,)))
    assert raises(ValueError, cp.compatible, T.Partition(((0, 0, 2),)))
    assert raises(TypeError, cp.compatible, ((0, 0),))
    assert raises(ValueError, cp.compatible, cp.partition(0), fixed={3: 1})


def test_shape_cache_and_window():
    rng = np.random.default_rng(5)
    P, tg = proto(nkids=2, mat='aunt', pat='gp')
    a = P.args()
    cache = T.ShapeCache()
    cp1, ord1 = cache.get(a['mother'], a['father'], genotyped=a['genotyped'], sex=a['sex'],
                          targets=tg)
    # a relabeled copy (reverse topological numbering is still a valid input)
    n = len(P.mo)
    perm = rng.permutation(n)                  # new index of old node i is perm[i]
    mo2 = np.full(n, -1)
    fa2 = np.full(n, -1)
    for i in range(n):
        mo2[perm[i]] = perm[P.mo[i]] if P.mo[i] >= 0 else -1
        fa2[perm[i]] = perm[P.fa[i]] if P.fa[i] >= 0 else -1
    g2 = np.zeros(n, bool)
    g2[perm] = a['genotyped']
    s2 = np.zeros(n, np.int8)
    s2[perm] = a['sex']
    cp2, ord2 = cache.get(mo2, fa2, genotyped=g2, sex=s2, targets=perm[tg])
    assert cp2 is cp1 and len(cache) == 1 and cache.hits == 1
    # the maps send the same compiled node to the same person
    inv = np.argsort(perm)
    assert (inv[ord2[cp1.nodes]] == ord1[cp1.nodes]).all()
    # a FamilyGraph: grandparents genotyped, an aunt with a genotyped child and grandchild
    P = Ped()
    gm = P.add(sex=0, geno=True)
    gf = P.add(sex=1, geno=True)
    mo = P.add(gm, gf, 0)
    au = P.add(gm, gf, 0, True)
    sp = P.add(sex=1)
    co = P.add(au, sp, 0, True)              # first cousin of the children (degree 3)
    sp2 = P.add(sex=1)
    P.add(co, sp2, 0, True)                  # the cousin's child (degree 4)
    fa = P.add(sex=1)
    k1 = P.add(mo, fa, 0, True)
    P.add(mo, fa, 1, True)
    a = P.args()
    row = np.where(a['genotyped'], np.cumsum(a['genotyped']) - 1, -1)
    fam = FamilyGraph.from_pedigree(a['mother'], a['father'], row, sex=a['sex'])
    cps = fam.couples()
    c = [i for i in range(cps.n) if cps.mother[i] == mo][0]
    sizes = {}
    for d in (1, 2, 3, 4):
        w = T.couple_window(fam, c, d)
        sizes[d] = int(w['genotyped'].sum())
        assert sorted(w['nodes'][w['targets']].tolist()) == [mo, fa]
        cp = T.compile_pedigree(w['mother'], w['father'], genotyped=w['genotyped'],
                                sex=w['sex'], targets=w['targets'])
        assert cp.B >= 2
    # children (2) at 1; + grandparents and aunt at 2; + cousin at 3; + her child at 4
    assert sizes == {1: 2, 2: 5, 3: 6, 4: 7}, sizes
    assert T.couple_window(fam, [i for i in range(cps.n) if cps.mother[i] == au][0], 2) \
        is not None
    assert k1 >= 0


def _psgs_pop(seed):
    try:
        import popstatgensim as psg
    except Exception:
        return None
    gm = psg.GenomeMap.uniform(400, n_chrom=1, morgans=1.0)
    pop = psg.Population(genome=gm, founders=psg.founders.Independent(n=30),
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=seed)
    pop.run(2)
    return pop


def test_popstatgensim_truth():
    """The simulator's transmitted strands, reduced to compiled states, give the partition of
    its own founder-haplotype origins (the whole pedigree from generation 0, so the window's
    founders are the simulator's founders)."""
    pop = _psgs_pop(11)
    if pop is None:
        print('     (popstatgensim not on the path: skipped)')
        return
    ind = pop.individuals
    mo_all, fa_all = np.asarray(ind.mother), np.asarray(ind.father)
    gen = np.asarray(ind.generation)
    G = int(gen.max())
    rng = np.random.default_rng(0)
    sites = np.sort(rng.choice(400, 25, replace=False))
    last = np.flatnonzero(gen == G)
    checked = 0
    for proband in last[:40].tolist():
        # the family: the proband's grandparents' descendants within the pedigree, small
        m, f = int(mo_all[proband]), int(fa_all[proband])
        anc = {m, f} | {int(x) for x in (mo_all[m], fa_all[m], mo_all[f], fa_all[f]) if x >= 0}
        fam_nodes = sorted(set(anc) | {int(v) for v in np.flatnonzero(
            np.isin(mo_all, list(anc)) | np.isin(fa_all, list(anc)))})
        fam_nodes = [v for v in fam_nodes if gen[v] >= G - 2][:14]
        idx = {v: i for i, v in enumerate(fam_nodes)}
        mo = np.array([idx.get(int(mo_all[v]), -1) for v in fam_nodes])
        fa = np.array([idx.get(int(fa_all[v]), -1) for v in fam_nodes])
        # only people whose parents are both in the family or both outside: the generation-0
        # founders, and their descendants (whose origins are then the founders' haplotypes)
        if np.any((mo >= 0) != (fa >= 0)):
            continue
        founders = [v for v, a in zip(fam_nodes, mo) if a < 0]
        if any(gen[v] != 0 for v in founders):
            continue
        g = np.array([gen[v] == G for v in fam_nodes])
        lab = g.copy()
        if g.sum() < 2:
            continue
        tg = [idx[m], idx[f]]
        cp = T.compile_pedigree(mo, fa, genotyped=g, labeled=lab, targets=tg)
        nf = [v for v in fam_nodes if mo_all[v] >= 0]
        st = pop.genome.transmitted_strands(np.array(nf), sites)          # (k, 2, m)
        org = pop.genome.origin(np.array(fam_nodes), sites)              # (n, 2, m)
        Fm = Full(type('P', (), dict(mo=mo.tolist(), fa=fa.tolist(), gen=g.tolist(),
                                     lab=lab.tolist()))(), tg)
        for k in range(sites.size):
            S = 0
            for r, v in enumerate(nf):
                for u in (0, 1):
                    S |= int(st[r, u, k]) << Fm.mbit[(idx[v], u)]
            for v in Fm.lpeople:
                S |= 1 << Fm.sbit[v]                 # labels = the simulator's sides
            s = Fm.reduce(cp, S)
            cls = {}
            for j, v in enumerate(cp.nodes[cp.observed].tolist()):
                for u in (0, 1):
                    cls.setdefault(int(org[v, u, k]), []).append(2 * j + u)
            want = T.Partition(tuple(sorted(tuple(sorted(c)) for c in cls.values())))
            assert cp.partition(s) == want
            assert s in cp.compatible(want).states
            checked += 1
    assert checked > 0


if __name__ == '__main__':
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_')]
    for name, fn in tests:
        fn()
        print('ok', name)
