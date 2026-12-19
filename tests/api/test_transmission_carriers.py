#!/usr/bin/env python3
"""falconer.fam_impute.transmission: the RDR-IBD readout of stage B, the carrier map and the
within-window kinship (`_carriers`; design notes/fam_impute/rdr_ibd_design.md 2.1 to 2.4, 3).

Simulated families of the prototype (`test_transmission_compile.proto`): a path of compiled
states (true transmissions), its exact segments, stage B without pruning, then `read_ibd`.
Checks:
  * pointwise against the truth at the midpoint of every interval, wherever the data identify
    the quantity: the designated carriers of each proband's transmitted alleles, and of her
    untransmitted ones in sibships of two and three without a parent, with a genotyped father,
    and with a half sibling (summed over the two parents when the couple's orientation is not
    identified; per parent with the parent of origin known or a genotyped parent);
  * the integrated within-window IBD of every identified group of units (genotyped members,
    each proband's transmitted and untransmitted pairs, the latent parents together) equals
    the truth's integral over the chain's intervals;
  * where the data do not identify the truth (an aunt's or a cousin's share of the proband's
    untransmitted alleles; the kinship between the latent parents of two mate pairs, design
    2.4), the posterior is calibrated: its mean over replicates equals the truth's mean;
  * the covered shares of the untransmitted alleles match the table of design section 3;
  * the lumped chain (TM-2b) gives the same readout as the exact chain on identified
    quantities; unlabeled people's caller indices are resolved from the window's segments where
    they are determined and split otherwise; the lookup by (person, haplotype index,
    chromosome, position) of `CarrierIndex`; the long table.
Simulated data only.

    python3 tests/api/test_transmission_carriers.py        (or: pytest tests/api)
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer.fam_impute.transmission import (read_ibd, read_carriers, CarrierIndex,  # noqa: E402
                                              MatePair)
from falconer.fam_impute.transmission._maps import SexMaps, LabelModel  # noqa: E402
from falconer.fam_impute.transmission._chain import ChainOptions  # noqa: E402
from falconer.fam_impute.transmission._trace import trace_pedigree  # noqa: E402
from falconer.ped_impute.segments import SegmentIndex  # noqa: E402

_spec = importlib.util.spec_from_file_location('tm2_tests_c',
                                               os.path.join(HERE, 'test_transmission_chain.py'))
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)

TOL = 1e-8


# ---- simulated families and their truth ---------------------------------------------------------

class Sim:
    """A prototype family through stage B, with its true transmissions."""

    def __init__(self, kw, level='phased', L=150.0, seed=0, extra_targets=(), lumped=False,
                 ratio=1.0):
        phased = level != 'unphased'
        P, tg = tc.proto(lab=phased, **kw)
        self.P = P
        n = len(P.mo)
        cp = tc.compiled(P, list(tg) + list(extra_targets), phased)
        fixed = {b: 1 for b in cp.label_bit.values()} if level == 'origin' else None
        spec = tc.make_spec(cp, L=L, ratio=ratio, fixed=fixed)
        sp = spec.sp
        rng = np.random.default_rng(seed)
        pts = tc.simulate_path(spec, L, rng)
        gid = ['n%d' % v for v in range(n)]
        self.gid = gid
        self.ids = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
        seg = tc.segments_from_path(sp, self.ids, pts, L, phased=True)
        self.segments = SegmentIndex(seg)
        maps = SexMaps.uniform({'1': L}, ratio)
        labels = LabelModel.preset(level, self.ids, switch_per_cm=0.0)
        self.ct = trace_pedigree(cp, gid, self.segments, maps, labels,
                                 opts=ChainOptions(prune=0.0),
                                 lumped='always' if lumped else False)['1']
        assert self.ct.status == 'ok', self.ct.reason
        self.L = L
        self.xs = np.array([p for p, _ in pts])
        Pk = sp.pack_ints([s for _, s in pts])
        self.F = sp.founder_ids(Pk)                    # (pieces, compiled, 2): maternal, paternal
        self.H = sp.observed_ids(Pk)                   # (pieces, observed, 2): caller index order
        self.comp = {gid[int(cp.nodes[v])]: v for v in range(cp.nodes.size)}
        self.obs = {pid: j for j, pid in enumerate(self.ids)}

    def kids(self, mother, father):
        P = self.P
        return [self.gid[v] for v in range(len(P.mo))
                if P.gen[v] and self.gid[P.mo[v]] == mother and
                (father is None or self.gid[P.fa[v]] == father)]

    def piece(self, x):
        return int(np.searchsorted(self.xs, x, side='right') - 1)

    def parent_of(self, pid, par):
        v = int(pid[1:])
        return self.gid[(self.P.mo if par == 0 else self.P.fa)[v]]

    def role_founder(self, i, proband, par, transmitted):
        """The founder allele of a role at piece i (no inbreeding in these families)."""
        f = int(self.F[i, self.comp[proband], par])
        if transmitted:
            return f
        a, b = self.F[i, self.comp[self.parent_of(proband, par)]].tolist()
        return b if a == f else a

    def carrier(self, i, f, rank):
        """The designated carrier of founder allele f at piece i: (person, index) or None."""
        hold = [(rank[pid], h, pid) for pid, j in self.obs.items() for h in (0, 1)
                if self.H[i, j, h] == f]
        if not hold:
            return None
        _, h, pid = min(hold)
        return (pid, h)

    def member_founders(self, i, pid):
        return self.F[i, self.comp[pid]].tolist()


def _rank(order):
    return {p: k for k, p in enumerate(order)}


def _post_vector(cm, roles, x):
    """{(person, index) or 'unc': posterior mass} summed over roles at position x."""
    out = {}
    for r in roles:
        c, q = cm.carriers_of(r, [x])
        for h, v in zip(c.tolist(), q[0].tolist()):
            k = (str(cm.carrier_person[h]), int(cm.carrier_hap[h]))
            out[k] = out.get(k, 0.0) + v
        out['unc'] = out.get('unc', 0.0) + float(cm.interp(cm.uncovered[:, r], [x])[0])
    return {k: v for k, v in out.items() if abs(v) > 1e-12}


def _true_vector(sim, cm, roles, x, rank):
    i = sim.piece(x)
    out = {}
    for r in roles:
        f = sim.role_founder(i, cm.role_proband[r], int(cm.role_parent[r]),
                             bool(cm.role_transmitted[r]))
        k = sim.carrier(i, f, rank)
        k = 'unc' if k is None else k
        out[k] = out.get(k, 0.0) + 1.0
    return out


def _same(a, b, tol=1e-6):
    keys = set(a) | set(b)
    return all(abs(a.get(k, 0.0) - b.get(k, 0.0)) <= tol for k in keys)


def _midpoints(ct):
    st = np.unique(np.asarray(ct.interval_start))
    en = np.unique(np.asarray(ct.interval_end))
    return 0.5 * (st + en)


def _role_sets(cm, per_parent):
    """Sets of roles whose carriers the data identify: per proband the transmitted and the
    untransmitted pair, or each role alone (per_parent)."""
    out = []
    for p in range(len(cm.pairs)):
        for j in cm.pairs[p].probands:
            rr = cm.roles_of(j, p)
            if per_parent:
                out += [[r] for r in rr]
            else:
                out += [[rr[0], rr[2]], [rr[1], rr[3]]]
    return out


def check_carriers(sim, cm, rank, sets):
    for x in _midpoints(sim.ct):
        for rs in sets:
            pv = _post_vector(cm, rs, x)
            tv = _true_vector(sim, cm, rs, x, rank)
            assert _same(pv, tv), (x, [cm.role_name(r) for r in rs], pv, tv)


def _true_ibd(sim, wk):
    """The truth's integral of the IBD allele-pair counts between units, over the intervals."""
    U = len(wk.units)
    out = np.zeros((U, U))
    st = np.asarray(sim.ct.interval_start)
    en = np.asarray(sim.ct.interval_end)
    ivs = sorted(set(zip(st.tolist(), en.tolist())))
    edges = np.r_[sim.xs, sim.L]
    for a, b in ivs:
        for i in range(sim.xs.size):
            lo, hi = max(a, edges[i]), min(b, edges[i + 1])
            if hi <= lo:
                continue
            al = []
            for kind, pid, r in wk.units:
                if kind == 'member':
                    al.append(sim.member_founders(i, pid))
                else:
                    al.append([sim.role_founder(i, pid, int(wk.role_parent[r]),
                                                bool(wk.role_transmitted[r]))])
            for u in range(U):
                for v in range(U):
                    out[u, v] += (hi - lo) * sum(x == y for x in al[u] for y in al[v])
    return out


def _groups(wk, latent, per_parent):
    """Rows of a 0/1 matrix over units: groups whose IBD the data identify."""
    U = len(wk.units)
    rows = []

    def row(units):
        g = np.zeros(U)
        g[list(units)] = 1.0
        rows.append(g)
    for e, (kind, pid, _) in enumerate(wk.units):
        if kind == 'member' and pid not in latent:
            row([e])
    if per_parent:
        for e, (kind, pid, _) in enumerate(wk.units):
            if kind == 'member' and pid in latent:
                row([e])
    elif latent:
        row([wk.member(p) for p in latent])
    for p in range(len(wk.pairs)):
        for j in wk.pairs[p].probands:
            rr = [wk.role_unit(r) for r in wk.roles_of(j, p)]
            if per_parent:
                for u in rr:
                    row([u])
            else:
                row([rr[0], rr[2]])
                row([rr[1], rr[3]])
    return np.array(rows)


def check_kinship(sim, wk, latent, per_parent):
    G = _groups(wk, latent, per_parent)
    post = G @ wk.ibd @ G.T
    true = G @ _true_ibd(sim, wk) @ G.T
    assert np.allclose(post, true, atol=1e-6 * sim.L), np.abs(post - true).max()
    # self-kinship of every member is (1 + F) / 2 = 1/2 here
    for e in wk.entities:
        assert abs(wk.kinship(e, e) - 0.5) < 1e-9


# ---- identified cases: pointwise and integrated exactness ---------------------------------------

def _case(kw, pairs_of, per_parent, level='phased', seeds=(0, 1, 2), L=150.0, **sk):
    for seed in seeds:
        sim = Sim(kw, level=level, L=L, seed=seed, **sk)
        pairs = pairs_of(sim)
        order = [j for p in pairs for j in p[2]] + sorted(sim.ids)
        cm, wk = read_ibd(sim.ct, pairs, order=order, segments=sim.segments)
        rank = _rank(list(dict.fromkeys(order)))
        check_carriers(sim, cm, rank, _role_sets(cm, per_parent))
        check_kinship(sim, wk, [e for e in wk.entities if e not in sim.obs], per_parent)
        # per site and role: carriers plus uncovered sum to 1
        for r in range(cm.n_roles):
            tot = cm.q[:, cm.col_role == r].sum(1) + cm.uncovered[:, r]
            assert np.allclose(tot, 1.0)
        assert not cm.unresolved.any()
        check_untransmitted_count(sim, cm, rank)


def check_untransmitted_count(sim, cm, rank):
    """The number of a proband's untransmitted alleles with a carrier, summed over the parents,
    is identified in every case here: its posterior is the truth's at every midpoint."""
    for x in _midpoints(sim.ct):
        i = sim.piece(x)
        for p, mp in enumerate(cm.pairs):
            for j in mp.probands:
                d = cm.untransmitted_covered(j, p, [x])[0]
                k = sum(sim.carrier(i, sim.role_founder(i, j, par, False), rank) is not None
                        for par in (0, 1))
                assert abs(d[k] - 1.0) < 1e-6 and np.all(d > -1e-9), (x, j, d, k)


def test_sibships_without_parent():
    """Two and three siblings, both parents latent: the couple's orientation is not
    identified, so parent sums are compared."""
    for nk in (2, 3):
        _case(dict(nkids=nk), lambda s: [('n0', 'n1', tuple(s.kids('n0', 'n1')))],
              False)


def test_sibships_parent_of_origin_known():
    """With the parent of origin known (labels fixed), each parent's roles are identified."""
    for nk in (2, 3):
        _case(dict(nkids=nk), lambda s: [('n0', 'n1', tuple(s.kids('n0', 'n1')))],
              True, level='origin')


def test_sibships_with_genotyped_father():
    """A genotyped father: every role is identified, and his own alleles carry his
    untransmitted ones."""
    for nk in (1, 2, 3):
        _case(dict(nkids=nk, father_geno=True),
              lambda s: [('n0', 'n1', tuple(s.kids('n0', 'n1')))], True)


def test_half_siblings():
    """Full siblings and a half sibling through the mother; the half sibling's father is a
    latent founder with one child (None).  The mother is identified by the half sibling's
    sharing only where it shares, so parent sums are compared, plus the half sibling's pair
    per role."""
    for nk in (1, 2):
        def pairs(s):
            hs = [k for k in s.kids('n0', None) if k not in s.kids('n0', 'n1')]
            return [('n0', 'n1', tuple(s.kids('n0', 'n1'))), ('n0', None, tuple(hs))]
        _case(dict(nkids=nk, halfsib=True), pairs, False)


# ---- the lumped chain ---------------------------------------------------------------------------

def test_lumped_chain_same_readout():
    """The chain over copy configurations (TM-2b): the identified quantities equal the truth
    as with the exact chain (sibships, a genotyped father, an aunt's sharing with the
    probands' transmitted alleles).  What the data leave open (an aunt's share of the
    untransmitted alleles) differs between the chains replicate by replicate; both are
    calibrated (`test_calibration_aunt_and_cousin`)."""
    def nuclear(s):
        mo = 'n%d' % s.P.mo[int(s.ids[-1][1:])]
        fa = 'n%d' % s.P.fa[int(s.ids[-1][1:])]
        return [(mo, fa, tuple(s.kids(mo, fa)))]
    _case(dict(nkids=3), nuclear, False, lumped=True, seeds=(0, 1))
    _case(dict(nkids=2, father_geno=True), nuclear, True, lumped=True, seeds=(0, 1))
    for seed in (0, 1):
        ex = Sim(dict(nkids=2, mat='aunt'), seed=seed)
        lu = Sim(dict(nkids=2, mat='aunt'), seed=seed, lumped=True)
        assert lu.ct.chain == 'lumped' and np.allclose(ex.ct.pos, lu.ct.pos)
        pairs = nuclear(ex)
        a, b = read_ibd(ex.ct, pairs)[1], read_ibd(lu.ct, pairs)[1]
        units = [a.member(p) for p in ex.ids] + \
            [a.role_unit(r) for j in pairs[0][2] for r in np.array(a.roles_of(j))[[0, 2]]]
        G = np.zeros((len(units), len(a.units)))
        G[np.arange(len(units)), units] = 1.0
        for wk in (a, b):
            assert np.allclose(G @ wk.ibd @ G.T, G @ _true_ibd(ex, wk) @ G.T, atol=1e-6 * ex.L)


# ---- what the data do not identify: calibration -------------------------------------------------

def _interval_mean(sim, fn):
    """The truth's mean of fn(piece) over the chain's intervals."""
    st = np.asarray(sim.ct.interval_start)
    en = np.asarray(sim.ct.interval_end)
    edges = np.r_[sim.xs, sim.L]
    tot = val = 0.0
    for a, b in sorted(set(zip(st.tolist(), en.tolist()))):
        for i in range(sim.xs.size):
            lo, hi = max(a, edges[i]), min(b, edges[i + 1])
            if hi > lo:
                tot += hi - lo
                val += (hi - lo) * fn(i)
    return val / tot


def _window_case(kind, seed, L, lumped=False):
    """(sim, pairs, the other relative): an aunt (the mother's genotyped sister) or a cousin
    (the genotyped child of the mother's latent sister, made a target with her mate pair)."""
    if kind == 'aunt':
        s = Sim(dict(nkids=1, mat='aunt'), seed=seed, L=L, lumped=lumped)
        return s, [('n2', 'n4', tuple(s.kids('n2', 'n4')))], 'n3'
    s = Sim(dict(nkids=1, mat='cousin'), seed=seed, L=L, lumped=lumped, extra_targets=[3])
    return s, [('n2', 'n6', tuple(s.kids('n2', 'n6'))), ('n3', None, ('n5',))], 'n5'


def _calibration(kind, lumped, R=12, L=600.0):
    rows = []
    for seed in range(R):
        s, pairs, other = _window_case(kind, seed, L, lumped)
        cm, wk = read_ibd(s.ct, pairs)
        tr = _true_ibd(s, wk)
        j = pairs[0][2][0]
        rr = [wk.role_unit(r) for r in wk.roles_of(j, 0)]
        eo, em = wk.member(other), wk.member('n2')
        q = [([eo], [em]), ([rr[1]], [eo]), ([rr[1], rr[3]], [eo]), ([rr[0]], [eo])]
        if kind == 'cousin':
            q.append(([em], [wk.member('n3')]))               # two mate pairs' parents (2.4)
        row = [(wk.ibd[np.ix_(A, B)].sum() - tr[np.ix_(A, B)].sum()) / wk.length for A, B in q]
        # covered share of the mother's untransmitted allele: posterior and truth
        r_mu = cm.roles_of(j, 0)[1]
        rank = _rank([j] + sorted(s.ids))
        true_cov = _interval_mean(s, lambda i: s.carrier(i, s.role_founder(i, j, 0, False),
                                                         rank) is not None)
        row.append(cm.covered_share(r_mu) - true_cov)
        rows.append(row)
    d = np.array(rows)
    return d.mean(0), d.std(0, ddof=1) / np.sqrt(R)


def test_calibration_aunt_and_cousin():
    """An aunt and a cousin on the mother's side: whether they carry the mother's
    untransmitted allele is not identified (design 3), nor the kinship between the mother and
    her latent sister (two mate pairs as targets, design 2.4).  The posterior mean over
    replicates equals the truth's, for the exact and the lumped chain."""
    for kind in ('aunt', 'cousin'):
        for lumped in (False, True):
            mean, se = _calibration(kind, lumped)
            assert np.all(np.abs(mean) <= 4.0 * se + 0.02), (kind, lumped, mean, se)


# ---- covered shares: design section 3 -----------------------------------------------------------

def _shares(kw, pairs_of, roles, R=8, L=600.0, **sk):
    out = []
    for seed in range(R):
        s = Sim(kw, seed=seed, L=L, **sk)
        cm = read_carriers(s.ct, pairs_of(s))
        out.append([cm.covered_share(cm.role(*r)) for r in roles])
    a = np.array(out)
    return a.mean(0), a.std(0, ddof=1) / np.sqrt(R)


def test_covered_shares_table():
    """Covered share of the proband's untransmitted alleles (design section 3): s full siblings
    1 - 2^-s of each parent's, a genotyped parent all of hers, a half sibling through the
    mother 1/2 of the mother's, the mother's sister 1/2, a first cousin through her 1/4, and
    nothing on a side without relatives."""
    nuc = lambda s: [('n0', 'n1', tuple(s.kids('n0', 'n1')))]  # noqa: E731
    cases = [
        (dict(nkids=2), nuc, [('n2', 'mother', False), ('n2', 'father', False)], [0.5, 0.5]),
        (dict(nkids=3), nuc, [('n2', 'mother', False), ('n2', 'father', False)], [0.75, 0.75]),
        (dict(nkids=1, father_geno=True), nuc,
         [('n2', 'mother', False), ('n2', 'father', False)], [0.0, 1.0]),
        (dict(nkids=1, halfsib=True),
         lambda s: [('n0', 'n1', ('n2',)), ('n0', None, ('n4',))],
         [('n2', 'mother', False), ('n2', 'father', False)], [0.5, 0.0]),
        (dict(nkids=1, mat='aunt'), lambda s: [('n2', 'n4', ('n5',))],
         [('n5', 'mother', False), ('n5', 'father', False)], [0.5, 0.0]),
        (dict(nkids=1, mat='cousin'), lambda s: [('n2', 'n6', ('n7',))],
         [('n7', 'mother', False), ('n7', 'father', False)], [0.25, 0.0]),
    ]
    for kw, pairs_of, roles, want in cases:
        mean, se = _shares(kw, pairs_of, roles)
        assert np.all(np.abs(mean - want) <= np.maximum(4.0 * se, 0.03)), (kw, mean, se, want)


def test_parental_sum_coverage_one_sibling():
    """Two full siblings, both parents latent: per position exactly the IBD0 stretches cover
    both untransmitted alleles and the IBD1 stretches one of them, whichever parent it is.  The
    expected number covered over the two parents is 2 x 1/4 + 1/2 = 1 (a share 1/2), and it is
    known: P(count) is 0 or 1 everywhere, so the certain share counted on the parental sum is
    1/2 too (1/4 from IBD0, 1/4 from IBD1), while each parent's role alone is certain only on
    the IBD0 stretches and where the side is resolved."""
    nuc = lambda s: [('n0', 'n1', tuple(s.kids('n0', 'n1')))]  # noqa: E731
    out = []
    for seed in range(8):
        s = Sim(dict(nkids=2), seed=seed, L=600.0)
        cm = read_carriers(s.ct, nuc(s))
        j = s.kids('n0', 'n1')[0]
        d = cm.untransmitted_covered(j, 0)
        exp, _ = cm._integral(d[:, 1] + 2.0 * d[:, 2])
        cert, length = cm._integral((d[:, 1] + d[:, 2] >= 0.99) + 1.0 * (d[:, 2] >= 0.99))
        r0, r1 = cm.roles_of(j, 0)[1::2]
        role, _ = cm._integral((cm.uncovered[:, r0] <= 0.01) + 1.0 * (cm.uncovered[:, r1] <= 0.01))
        assert np.all((d < 1e-6) | (d > 1 - 1e-6))           # the count is known everywhere
        out.append([exp / (2 * length), cert / (2 * length), role / (2 * length)])
    a = np.array(out)
    m, se = a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a))
    assert np.allclose(a[:, 0], a[:, 1], atol=1e-9)           # certain = expected
    assert abs(m[1] - 0.5) <= max(4.0 * se[1], 0.03), (m, se)
    assert np.all(a[:, 2] < a[:, 1] - 0.05), a                # the per-role figure falls short


def _tc_vectors(sim, cm, j, x, rank, joint):
    """{(person, index): mass} of proband j's transmitted roles summed over the two parents,
    each weighted by its parent's untransmitted allele having a carrier: the posterior
    (`q_covered` if joint, else q times the partner's coverage) and the truth."""
    i = sim.piece(x)
    post, true = {}, {}
    for r in cm.roles_of(j, 0)[0::2]:
        u = r ^ 1
        cols = np.flatnonzero(cm.col_role == r)
        q = cm.interp((cm.q_covered if joint else cm.q)[:, cols], [x])[0]
        if not joint:
            q = q * (1.0 - cm.interp(cm.uncovered[:, u], [x])[0])
        for c, v in zip(cols.tolist(), q.tolist()):
            h = cm.col_carrier[c]
            k = (str(cm.carrier_person[h]), int(cm.carrier_hap[h]))
            post[k] = post.get(k, 0.0) + v
        par = int(cm.role_parent[r])
        if sim.carrier(i, sim.role_founder(i, j, par, False), rank) is not None:
            k = sim.carrier(i, sim.role_founder(i, j, par, True), rank)
            true[k] = true.get(k, 0.0) + 1.0
    return post, true


def test_transmitted_weighted_by_coverage_is_the_joint():
    """q_covered is the joint posterior of a transmitted role's carrier and its parent's
    untransmitted allele being covered (audit B4 #1).  Two full siblings, both parents latent:
    summed over the parents it equals the truth at every midpoint; on the IBD1 stretches whose
    side is unresolved the product of the marginals puts 1/2 on the shared haplotype (truth 0)
    and 1/2 on the unshared one (truth 1)."""
    nuc = lambda s: [('n0', 'n1', tuple(s.kids('n0', 'n1')))]  # noqa: E731
    wrong = 0
    for seed in range(4):
        s = Sim(dict(nkids=2), seed=seed, L=600.0)
        pairs = nuc(s)
        order = list(pairs[0][2]) + sorted(s.ids)
        cm = read_carriers(s.ct, pairs, order=order, segments=s.segments)
        assert cm.q_covered is not None and cm.q_covered.shape == cm.q.shape
        assert np.all(cm.q_covered <= cm.q + 1e-12) and np.all(cm.q_covered >= -1e-12)
        rank = _rank(list(dict.fromkeys(order)))
        for x in _midpoints(s.ct):
            for j in pairs[0][2]:
                post, true = _tc_vectors(s, cm, j, x, rank, True)
                assert _same(post, true), (seed, x, j, post, true)
                prod, _ = _tc_vectors(s, cm, j, x, rank, False)
                wrong += not _same(prod, true)
        # carried through compact() and only_pairs()
        cc = cm.compact()
        assert cc.q_covered.shape == cc.q.shape
        assert cm.only_pairs([0]).q_covered.shape == cm.q.shape
    assert wrong > 0, 'no unresolved IBD1 stretch in the cases'


# ---- unlabeled people: caller indices from the window's segments --------------------------------

def test_unlabeled_indices_from_segments():
    """Stage B unphased (nobody labeled), segments with haplotype indices: the carriers' caller
    indices are read off the segments where they are determined (parent sums equal the truth
    with the indices), and split 1/2 and 1/2 where not (two siblings IBD0 or IBD2), which the
    sums over the parents do not see.  Without segments every carrier with two distinct classes
    is split."""
    for nk in (2, 3):
        nuc = lambda s: [('n0', 'n1', tuple(s.kids('n0', 'n1')))]  # noqa: E731
        some = 0.0
        for seed in (0, 1, 2):
            sim = Sim(dict(nkids=nk), level='unphased', seed=seed)
            pairs = nuc(sim)
            order = list(pairs[0][2]) + sorted(sim.ids)
            cm, wk = read_ibd(sim.ct, pairs, order=order, segments=sim.segments)
            check_carriers(sim, cm, _rank(list(dict.fromkeys(order))), _role_sets(cm, False))
            check_kinship(sim, wk, ['n0', 'n1'], False)
            some += cm.unresolved.sum()
            assert cm.unresolved.sum() < cm.q.sum()             # most of it is resolved
            bare = read_carriers(sim.ct, pairs, order=order)
            assert bare.unresolved.sum() > cm.unresolved.sum()
        if nk == 2:
            assert some > 0


# ---- the vectorized path equals the per-configuration path -------------------------------------

def _as_dict(cm):
    t = cm.table()
    return {(int(k), p + ':' + q + (':T' if tr else ':U'), str(c), int(h)): float(v)
            for k, p, q, tr, c, h, v in zip(t['site'], t['proband'], t['parent'],
                                            t['transmitted'], t['person'], t['hap'], t['q'])}


def test_vectorized_equals_per_configuration():
    """`read_ibd`'s vectorized path and its per-configuration reference give the same carrier
    maps (columns, uncovered, unresolved) and kinships, on windows with side-coded people
    (short chromosomes: no sharing), a genotyped parent, half siblings, aunts and cousins with
    a second mate pair as targets, exact and lumped chains."""
    cases = [(dict(nkids=3), lambda s: [('n0', 'n1', tuple(s.kids('n0', 'n1')))], ()),
             (dict(nkids=2, father_geno=True),
              lambda s: [('n0', 'n1', tuple(s.kids('n0', 'n1')))], ()),
             (dict(nkids=2, halfsib=True),
              lambda s: [('n0', 'n1', tuple(s.kids('n0', 'n1'))), ('n0', None, ('n5',))], ()),
             (dict(nkids=2, mat='aunt'), lambda s: [('n2', 'n4', tuple(s.kids('n2', 'n4')))], ()),
             (dict(nkids=2, mat='cousin'),
              lambda s: [('n2', 'n6', tuple(s.kids('n2', 'n6'))), ('n3', None, ('n5',))], [3])]
    side = 0
    for kw, pairs_of, extra in cases:
        for L, seed, lumped in ((150.0, 0, False), (8.0, 1, False), (8.0, 2, False),
                                (150.0, 3, True)):
            s = Sim(kw, seed=seed, L=L, extra_targets=extra, lumped=lumped)
            side += len(s.ct.side_coded)
            pairs = pairs_of(s)
            a = read_ibd(s.ct, pairs, compact=False)
            b = read_ibd(s.ct, pairs, compact=False, fast=False)
            assert a[0].diagnostics['vectorized'] and not b[0].diagnostics['vectorized']
            da, db = _as_dict(a[0]), _as_dict(b[0])
            assert set(da) == set(db) and all(abs(da[k] - db[k]) < 1e-12 for k in da)
            assert np.allclose(a[0].unresolved, b[0].unresolved, atol=1e-12)
            assert np.allclose(a[0].uncovered_both, b[0].uncovered_both, atol=1e-12)
            assert np.array_equal(a[0].col_role, b[0].col_role)
            assert np.array_equal(a[0].col_carrier, b[0].col_carrier)
            assert np.allclose(a[0].q_covered, b[0].q_covered, atol=1e-12)
            assert np.allclose(a[1].ibd, b[1].ibd, atol=1e-9)
            # the kinship per site integrates to the kinship
            c = read_ibd(s.ct, pairs, carriers=False, kinship_sites=True)[1]
            tot = np.zeros_like(c.ibd)
            for q in np.unique(c.interval):
                k = np.flatnonzero(c.interval == q)
                d = np.diff(c.pos[k])
                tot += np.tensordot(0.5 * d, c.site[k[:-1]] + c.site[k[1:]], axes=1)
            assert np.allclose(tot, c.ibd, atol=1e-9)
    assert side > 0, 'no side-coded person in the cases'


# ---- the couple's trace, mate pairs as targets, the lookup --------------------------------------

def _graph(P):
    from falconer.fam_impute import FamilyGraph
    a = P.args()
    n = len(P.mo)
    row = np.full(n, -1)
    gen = a['genotyped']
    row[np.flatnonzero(gen)] = np.arange(int(gen.sum()))
    return FamilyGraph(a['mother'], a['father'], row, sex=a['sex']), \
        np.array(['n%d' % i for i in range(n)])


def test_trace_couple_pairs_and_lookup():
    """Through `trace_couple`: `couple_pairs` gives the couple and, once the mother's latent
    sister is a target (extra_targets), her mate pair with the cousin (her mate is summed out
    of the window: None); without it that pair is left out.  `CarrierIndex.lookup` returns
    what `carried_by` does; the long table holds every nonzero entry; a member without calls
    is never a carrier."""
    from falconer.fam_impute.transmission import trace_couple, couple_pairs
    sim = Sim(dict(nkids=2, mat='cousin'), seed=3, L=200.0)
    fam, ids = _graph(sim.P)
    cps = fam.couples()
    c = int(np.flatnonzero((cps.mother == 2) & (cps.father == 6))[0])
    maps = SexMaps.uniform({'1': 200.0}, 1.0)
    opts = ChainOptions(prune=0.0)
    t0 = trace_couple(fam, c, sim.segments, maps, ids=ids, opts=opts).chroms['1']
    p0 = couple_pairs(fam, c, t0, ids)
    assert p0 == [MatePair('n2', 'n6', ('n7', 'n8'))]
    from falconer.fam_impute.transmission import pair_targets
    assert pair_targets(fam, c).tolist() == [3]
    t1 = trace_couple(fam, c, sim.segments, maps, ids=ids, opts=opts,
                      extra_targets=pair_targets(fam, c)).chroms['1']
    p1 = couple_pairs(fam, c, t1, ids)
    assert p1 == [MatePair('n2', 'n6', ('n7', 'n8')), MatePair('n3', None, ('n5',))]
    cm, wk = read_ibd(t1, p1)
    assert 0.0 < wk.kinship('n2', 'n3') < 0.5
    own, _ = read_ibd(t1, p1, carrier_pairs=[0], kinship=False)
    assert set(own.role_pair.tolist()) == {0} and own.n_roles == 8
    x = np.linspace(0, 200, 21)
    for r in range(own.n_roles):
        r2 = cm.role(own.role_proband[r], int(own.role_parent[r]), bool(own.role_transmitted[r]))
        c1, q1 = own.carriers_of(r, x)
        c2, q2 = cm.carriers_of(r2, x)
        d1 = {(own.carrier_person[h], own.carrier_hap[h]): v for h, v in zip(c1, q1.T)}
        d2 = {(cm.carrier_person[h], cm.carrier_hap[h]): v for h, v in zip(c2, q2.T)}
        assert set(d1) == set(d2) and all(np.allclose(d1[k], d2[k]) for k in d1)
    # the cousin's father-side alleles: transmitted carried by her, untransmitted by no one
    r = cm.role('n5', 'father', False)
    assert np.allclose(cm.uncovered[:, r], 1.0)
    r = cm.role('n5', 'father', True)
    c_, q = cm.carriers_of(r)
    assert set(cm.carrier_person[c_]) == {'n5'} and np.allclose(q.sum(1), 1.0)
    # the lookup
    idx = CarrierIndex({'cousins': cm})
    x = np.linspace(0.0, 200.0, 41)
    for pid, h in zip(cm.carrier_person.tolist(), cm.carrier_hap.tolist()):
        (name, roles, q), = idx.lookup(pid, h, '1', x)
        r2, q2 = cm.carried_by(pid, h, x)
        assert name == 'cousins' and np.array_equal(roles, r2) and np.allclose(q, q2)
    assert idx.lookup('n5', 0, '2', x) == [] and idx.lookup('nobody', 0, '1', x) == []
    tab = cm.table()
    assert tab['q'].size == int((cm.q > 0).sum() + (cm.uncovered > 0).sum())
    for r in range(cm.n_roles):
        tot = np.bincount(tab['site'][tab['proband'] + ':' + tab['parent'] +
                                      np.where(tab['transmitted'], 'T', 'U') ==
                                      cm.role_proband[r] + ':' +
                                      ('mother' if cm.role_parent[r] == 0 else 'father') +
                                      ('T' if cm.role_transmitted[r] else 'U')],
                          weights=None, minlength=cm.pos.size)
        assert tot.min() >= 1
    # a member without calls is never a carrier
    s2 = Sim(dict(nkids=2, mat='aunt'), seed=4, L=200.0)
    fam2, ids2 = _graph(s2.P)
    cps2 = fam2.couples()
    c2 = int(np.flatnonzero((cps2.mother == 2) & (cps2.father == 4))[0])
    called = [x for x in s2.ids if x != 'n3']
    t2 = trace_couple(fam2, c2, s2.segments, maps, ids=ids2, opts=opts, called=called).chroms['1']
    cm2 = read_carriers(t2, couple_pairs(fam2, c2, t2, ids2))
    assert 'n3' not in set(cm2.carrier_person.tolist())


def _couple_pairs_scan(fam, couple, ct, ids, window):
    """`couple_pairs` as it was: every couple of the graph visited."""
    from falconer.fam_impute.transmission._readout import parse_config
    cs = parse_config(ct.keys[0])
    members = set(cs.obs) | set(cs.targets)
    cp = fam.couples()
    gen = np.asarray(fam.genotyped, bool)
    wnodes = set(np.asarray(window['nodes']).tolist()) if window is not None else set()

    def pair(c, strict):
        kids = cp.children_of(c)
        pr = tuple(str(ids[v]) for v in kids[gen[kids]].tolist() if str(ids[v]) in cs.obs)
        if not pr:
            return None
        par = []
        for v in (int(cp.mother[c]), int(cp.father[c])):
            pid = str(ids[v])
            if pid in members:
                par.append(pid)
            elif v in wnodes:
                if strict:
                    raise ValueError('strict')
                return None
            else:
                par.append(None)
        if par[0] is None and par[1] is None:
            return None
        return MatePair(par[0], par[1], pr)
    out = [pair(int(couple), True)]
    out += [pair(c, False) for c in range(cp.mother.size) if c != int(couple)]
    return [p for p in out if p is not None]


def _pair_targets_scan(fam, couple, window):
    """`pair_targets` as it was: every couple of the graph visited."""
    if window is None:
        return np.zeros(0, np.int64)
    nodes = np.asarray(window['nodes'])
    gen = np.asarray(window['genotyped'], bool)
    inwin, latent = set(nodes.tolist()), set(nodes[~gen].tolist())
    cp = fam.couples()
    fgen = np.asarray(fam.genotyped, bool)
    out = set()
    for c in range(cp.mother.size):
        kids = cp.children_of(c).tolist()
        if c != int(couple) and any(int(k) in inwin and fgen[k] for k in kids):
            out |= {v for v in (int(cp.mother[c]), int(cp.father[c])) if v in latent}
    out -= {int(cp.mother[int(couple)]), int(cp.father[int(couple)])}
    return np.array(sorted(out), np.int64)


def test_couple_pairs_and_targets_equal_the_full_scan():
    """`couple_pairs` and `pair_targets` visit only the couples of the window's (members')
    genotyped children; the result equals the scan over every couple of the graph, for every
    couple as the focal one and every degree."""
    from falconer.fam_impute.transmission import trace_couple, couple_pairs, pair_targets
    from falconer.fam_impute.transmission._window import couple_window
    for kw, seed in ((dict(nkids=2, mat='cousin'), 3), (dict(nkids=2, mat='aunt'), 4),
                     (dict(nkids=1, halfsib=True), 5)):
        sim = Sim(kw, seed=seed, L=100.0)
        fam, ids = _graph(sim.P)
        cps = fam.couples()
        maps = SexMaps.uniform({'1': 100.0}, 1.0)
        n_checked = 0
        for c in range(cps.mother.size):
            for d in (1, 2, 3):
                w = couple_window(fam, c, d)
                want = _pair_targets_scan(fam, c, w)
                assert np.array_equal(pair_targets(fam, c, d, window=w), want)
                assert np.array_equal(pair_targets(fam, c, d), want)
            if couple_window(fam, c, 3) is None:
                continue
            ct = trace_couple(fam, c, sim.segments, maps, ids=ids, opts=ChainOptions(prune=0.0),
                              extra_targets=pair_targets(fam, c)).chroms['1']
            if ct.status != 'ok':
                continue
            for c2 in range(cps.mother.size):            # every couple as the focal one
                w = couple_window(fam, c2, 3)
                try:
                    want = _couple_pairs_scan(fam, c2, ct, ids, w)
                except ValueError:
                    with pytest.raises(ValueError):
                        couple_pairs(fam, c2, ct, ids, window=w)
                    continue
                assert couple_pairs(fam, c2, ct, ids, window=w) == want
                n_checked += 1
        assert n_checked > 0


def test_read_ibd_skips_lazy_keys():
    """When `ct._cfg_table` is present, `couple_pairs` and `read_ibd` avoid materializing
    `ct.keys` (`to_keys()`), while producing identical carriers and kinships to `fast=False`."""
    from falconer.fam_impute.transmission import _kernel, trace_couple, couple_pairs
    if not _kernel.active():
        return
    sim = Sim(dict(nkids=2, mat='cousin'), seed=7, L=120.0)
    fam, ids = _graph(sim.P)
    cps = fam.couples()
    c = int(np.flatnonzero((cps.mother == 2) & (cps.father == 6))[0])
    maps = SexMaps.uniform({'1': 120.0}, 1.0)
    ct = trace_couple(fam, c, sim.segments, maps, ids=ids,
                      opts=ChainOptions(prune=1e-6)).chroms['1']
    assert getattr(ct, '_cfg_table', None) is not None
    assert ct.__dict__.get('_keys') is None
    pairs = couple_pairs(fam, c, ct, ids)
    assert ct.__dict__.get('_keys') is None
    cm_fast, wk_fast = read_ibd(ct, pairs, compact=False)
    assert ct.__dict__.get('_keys') is None
    cm_slow, wk_slow = read_ibd(ct, pairs, compact=False, fast=False)
    assert ct.__dict__.get('_keys') is None
    # Materialize keys and force legacy string-key path (_cfg_table=None) to check bit parity
    _ = ct.keys
    assert ct.__dict__.get('_keys') is not None
    ct.__dict__['_cfg_table'] = None
    cm_ref, wk_ref = read_ibd(ct, pairs, compact=False, fast=False)
    for cm_cur, wk_cur in ((cm_fast, wk_fast), (cm_slow, wk_slow)):
        da, db = _as_dict(cm_cur), _as_dict(cm_ref)
        assert set(da) == set(db) and all(abs(da[k] - db[k]) < 1e-12 for k in da)
        assert np.allclose(cm_cur.unresolved, cm_ref.unresolved, atol=1e-12)
        assert np.allclose(cm_cur.uncovered_both, cm_ref.uncovered_both, atol=1e-12)
        assert np.allclose(wk_cur.ibd, wk_ref.ibd, atol=1e-12)


if __name__ == '__main__':
    import inspect
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and inspect.isfunction(fn):
            fn()
            print('ok', name)
