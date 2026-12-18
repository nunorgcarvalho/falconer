#!/usr/bin/env python3
"""Exact-equivalence tests between C kernels (_ped_slots.c, _ped_segments.c, _ped_ages.c) and
their pure-Python fallbacks (FSG_NO_KERNEL=1), plus >MAX_EXACT_GROUPS exact canonicalization,
multi-word bitmask typing (C > 64), compact CSR SegmentIndex, LRU _cov bound, scaled
probability-space HMM _forward, and PED-A4 MAX_EXACT_IMAGES=4 accuracy.
"""
import contextlib
import itertools
import math

import numpy as np
import pytest

from falconer.ped_impute import ages as A
from falconer.ped_impute import library as Lb
from falconer.ped_impute import multiway as Mw
from falconer.ped_impute import pairs as Pa
from falconer.ped_impute import schema as S
from falconer.ped_impute import search as Se
from falconer.ped_impute import segments as Seg
from falconer.ped_impute import skeleton as Sk
from falconer.ped_impute import slots as Sl
from falconer.ped_impute import types as T


@contextlib.contextmanager
def _no_kernel():
    """Temporarily disable all ped_impute C kernels in-process to compare C vs pure-Python."""
    s_lib, s_tr = Sl._SLOTS_LIB, Sl._SLOTS_TRIED
    g_lib, g_tr = Seg._SEG_LIB, Seg._SEG_TRIED
    a_lib, a_tr = A._AGES_LIB, A._AGES_TRIED
    Sl._SLOTS_LIB, Sl._SLOTS_TRIED = None, True
    Seg._SEG_LIB, Seg._SEG_TRIED = None, True
    A._AGES_LIB, A._AGES_TRIED = None, True
    try:
        yield
    finally:
        Sl._SLOTS_LIB, Sl._SLOTS_TRIED = s_lib, s_tr
        Seg._SEG_LIB, Seg._SEG_TRIED = g_lib, g_tr
        A._AGES_LIB, A._AGES_TRIED = a_lib, a_tr


def _random_partition(rng, n, depth=3, n_merges=5, sex_probs=(0.5, 0.25, 0.25),
                      with_ages=False):
    sex = rng.choice([-1, 0, 1], size=n, p=sex_probs).astype(np.int8)
    by = rng.integers(1930, 2005, size=n).astype(float) if with_ages else None
    if with_ages and n >= 3:
        by[rng.integers(0, n)] = np.nan
    P = Sl.Partition(n, sex=sex, birth_year=by, depth=depth)
    codes = ['u1v0a1', 'u0v1a1', 'u1v1a2', 'u1v1a1', 'u2v0a1', 'u2v1a2',
             'u2v2a2', 'u2v1a1', 'u3v1a2', 'u2v2a4']
    if depth < 3:
        codes = [c for c in codes if max(T.parse_code(c)[:2]) <= depth]
    for _ in range(n_merges):
        i, j = rng.choice(n, 2, replace=False)
        code = codes[int(rng.integers(len(codes)))]
        variants = P.generators(int(i), int(j), code)
        Q = P.with_identified(variants[int(rng.integers(len(variants)))])
        if Q is not None:
            P = Q
    return P


# ---- _ped_slots.c exact equivalence ----------------------------------------------------------

def test_slots_identify_conflicts_and_quotient_match_python():
    rng = np.random.default_rng(101)
    for trial in range(30):
        n = int(rng.integers(2, 9))
        depth = 2 if trial % 4 == 0 else 3
        sex = rng.choice([-1, 0, 1], size=n).astype(np.int8)
        by = rng.integers(1940, 2005, size=n).astype(float)
        if trial % 2 == 0:
            by[0] = np.nan
        P_c = Sl.Partition(n, sex=sex, birth_year=by, depth=depth)
        with _no_kernel():
            P_py = Sl.Partition(n, sex=sex, birth_year=by, depth=depth)
        codes = ['u1v0a1', 'u0v1a1', 'u1v1a2', 'u1v1a1', 'u2v0a1', 'u2v1a2', 'u2v2a2']
        for _ in range(10):
            i, j = rng.choice(n, 2, replace=False)
            code = codes[int(rng.integers(len(codes)))]
            v = P_c.generators(int(i), int(j), code)[0]
            Q_c = P_c.with_identified(v)
            with _no_kernel():
                Q_py = P_py.with_identified(v)
            assert (Q_c is None) == (Q_py is None)
            if Q_c is None:
                # Verify identify_all raises the exact same PartitionConflict reason
                r_c = r_py = None
                try:
                    P_c.identify_all(v)
                except Sl.PartitionConflict as e:
                    r_c = e.reason
                with _no_kernel():
                    try:
                        P_py.identify_all(v)
                    except Sl.PartitionConflict as e:
                        r_py = e.reason
                assert r_c == r_py
            else:
                qc, qp = Q_c.quotient(), Q_py.quotient()
                assert np.array_equal(qc.cls, qp.cls)
                assert np.array_equal(qc.mother, qp.mother)
                assert np.array_equal(qc.father, qp.father)
                assert np.array_equal(qc.sex, qp.sex)
                assert np.array_equal(qc.row, qp.row)
                assert np.array_equal(qc.pinned, qp.pinned)
                assert np.array_equal(qc.level, qp.level)
                assert np.array_equal(qc.node_of_row, qp.node_of_row)
                P_c, P_py = Q_c, Q_py

    # Edge cases: n = 0, out-of-range slot raises IndexError in both modes
    P0 = Sl.Partition(0)
    assert P0.quotient().n_classes == 0 and P0.canonical_key() == b''
    P2 = Sl.Partition(2)
    with pytest.raises(IndexError):
        P2.with_identified([(0, P2.n_slots)])
    with _no_kernel():
        with pytest.raises(IndexError):
            P2.with_identified([(0, P2.n_slots)])


def test_bitmask_typer_matches_python_small_and_multiword():
    """Verify _BitmaskTyper (both W == 1 for C <= 64 and W >= 2 for C > 64) matches pure-Python
    slots.relationship and _Typer on relationship, orient, lines, descendants, ancestors, and
    child_affected_rels."""
    rng = np.random.default_rng(202)
    saw_small = saw_multi = False
    for n, merges in ((5, 6), (7, 10), (12, 14), (16, 18)):
        P = _random_partition(rng, n, depth=3, n_merges=merges)
        q = P.quotient()
        if q.n_classes <= 64:
            saw_small = True
        else:
            saw_multi = True
        ty_c = Se._Typer(q)
        with _no_kernel():
            ty_py = Se._Typer(q)
        nd = q.node_of_row.tolist()

        # all_pairs exact match
        ap_c = ty_c.all_pairs(q.node_of_row)
        ap_py = ty_py.all_pairs(q.node_of_row)
        assert ap_c == ap_py

        # relationship, orient, lines, is_ancestor_or_self
        for i in range(n):
            for j in range(n):
                c_rel, c_ori = P.relationship(i, j)
                with _no_kernel():
                    p_rel, p_ori = Sl.relationship(q.mother, q.father, nd[i], nd[j])
                assert (c_rel, c_ori) == (p_rel, p_ori)
                assert ty_c.relationship(nd[i], nd[j]) == ty_py.relationship(nd[i], nd[j])
                assert ty_c.lines(nd[i], nd[j]) == ty_py.lines(nd[i], nd[j])
                assert ty_c.is_ancestor_or_self(nd[i], nd[j]) == ty_py.is_ancestor_or_self(nd[i], nd[j])

        # descendants / ancestors
        for c in range(0, q.n_classes, max(1, q.n_classes // 15)):
            assert ty_c.descendants(c) == ty_py.descendants(c)
            assert ty_c.ancestors(c) == set(ty_py.routes(c))

        # child_affected_rels against Python reference after one more valid identification
        if Sl._slots_lib() is not None:
            for code in ('u1v1a1', 'u2v2a2', 'u2v1a2'):
                P2 = P.with_identified(P.generators(0, n - 1, code)[0])
                if P2 is not None:
                    q2 = P2.quotient()
                    ty2_c = Se._Typer(q2)
                    aff_c, rels_c = ty2_c.child_affected_rels(q.cls, q2.node_of_row)
                    with _no_kernel():
                        ty2_py = Se._Typer(q2)
                    C0 = q.n_classes
                    pair = np.unique(q2.cls.astype(np.int64) * C0 + q.cls)
                    cnt = np.bincount(pair // C0, minlength=q2.n_classes)
                    merged = np.flatnonzero(cnt > 1).tolist()
                    aff = set()
                    for x in merged:
                        aff |= ty2_py.descendants(x)
                    nd2 = q2.node_of_row.tolist()
                    row_of = {nd_: a for a, nd_ in enumerate(nd2)}
                    aff_py = sorted(row_of[x] for x in aff if x in row_of)
                    assert aff_c == aff_py
                    done = set()
                    ref_rels = {}
                    for a in aff_py:
                        near = set()
                        for x in ty2_py.routes(nd2[a]):
                            near |= ty2_py.descendants(x)
                        for x in near:
                            b = row_of.get(x)
                            if b is None or b == a:
                                continue
                            k = (min(a, b), max(a, b))
                            if k not in done:
                                done.add(k)
                                ref_rels[k] = ty2_py.relationship(nd2[k[0]], nd2[k[1]])
                    assert {(a, b): code_ for a, b, code_ in rels_c} == ref_rels
                    break

    assert saw_small and saw_multi


def test_exact_canonical_key_beyond_max_exact_groups_single_component():
    """Single connected component with 16 unoriented mirror groups (2^16 = 65,536 mirror images >
    MAX_EXACT_GROUPS=12): both C kernel and FSG_NO_KERNEL=1 Python fallback must return the
    EXACT same canonical key for every random mirror image in milliseconds."""
    rng = np.random.default_rng(303)
    k_grp = 16
    P = Sl.Partition(k_grp, sex=np.full(k_grp, -1, dtype=np.int8))
    for i in range(k_grp - 1):
        s1 = 'M' if i % 2 == 0 else 'F'
        s2 = 'F' if i % 2 == 0 else 'M'
        P.identify_all([(P.slot(i, s1 + 'M'), P.slot(i + 1, s2 + 'M')),
                        (P.slot(i, s1 + 'F'), P.slot(i + 1, s2 + 'F'))])
    masks_c = P.mirror_groups()
    assert len(masks_c) == k_grp > Sl.MAX_EXACT_GROUPS
    # Verify all groups lie in a single connected component
    comp_of = P._quotient_components()
    assert len({comp_of[int(np.flatnonzero(mk)[0])] for mk in masks_c}) == 1

    ck_c = P.canonical_key()
    with _no_kernel():
        masks_py = P.mirror_groups()
        assert len(masks_py) == len(masks_c)
        ck_py = P.canonical_key()
    assert ck_c == ck_py

    # 15 random mirror flips of P must all produce the exact same canonical_key in both C & Py
    q = P.quotient()
    for _ in range(15):
        bits = rng.integers(0, 2, size=k_grp)
        flip = np.zeros(q.n_classes, dtype=bool)
        for b, mk in zip(bits, masks_c):
            if b:
                flip ^= mk
        P_mir = P._from_classes(P._image(flip), q.pinned)
        assert P_mir.canonical_key() == ck_c
        with _no_kernel():
            assert P_mir.canonical_key() == ck_c

    # Also verify C vs Python canonicalization with permuted people_order & subset
    if Sl._slots_lib() is not None:
        order = rng.permutation(k_grp).astype(np.int64)
        cg = np.full(q.n_classes, -1, dtype=np.int32)
        for g, mk in enumerate(masks_c):
            cg[mk] = g
        _, pk_c = P._canonical_flip_and_key_c(cg, len(masks_c), people_order=order, want_key=True)
        sub = np.sort(rng.choice(k_grp, 7, replace=False)).astype(np.int64)
        _, pks_c = P._canonical_flip_and_key_c(cg, len(masks_c), people_order=sub, want_key=True)
        with _no_kernel():
            f_full = P._component_canonical_flip(masks=masks_c, people_order=order)
            assert Sl._rgs_key(P._image_people(f_full, order)) == pk_c
            f_sub = P._component_canonical_flip(masks=masks_c, people_order=sub)
            assert Sl._rgs_key(P._image_people(f_sub, sub)) == pks_c


# ---- _ped_segments.c & compact SegmentIndex exact equivalence --------------------------------

def test_interval_ops_and_ibd2_c_vs_python():
    rng = np.random.default_rng(404)
    for _ in range(60):
        na = int(rng.integers(0, 30))
        nb = int(rng.integers(0, 30))
        ca = rng.integers(0, 5, size=na, dtype=np.int64)
        sa = rng.uniform(0.0, 100.0, size=na)
        ea = sa + rng.uniform(0.5, 20.0, size=na)
        # Include exact touching intervals
        if na >= 4:
            ca[1] = ca[0]
            sa[1] = ea[0]
            ea[1] = sa[1] + 5.0
        cb = rng.integers(0, 5, size=nb, dtype=np.int64)
        sb = rng.uniform(0.0, 100.0, size=nb)
        eb = sb + rng.uniform(0.5, 20.0, size=nb)

        ua_c = Seg.union(ca, sa, ea)
        ub_c = Seg.union(cb, sb, eb)
        int_c = Seg.intersect(ua_c, ub_c)
        sub_c = Seg.subtract(ua_c, ub_c)
        with _no_kernel():
            ua_p = Seg.union(ca, sa, ea)
            ub_p = Seg.union(cb, sb, eb)
            int_p = Seg.intersect(ua_p, ub_p)
            sub_p = Seg.subtract(ua_p, ub_p)
        for g, p in ((ua_c, ua_p), (ub_c, ub_p), (int_c, int_p), (sub_c, sub_p)):
            for x, y in zip(g, p):
                assert np.array_equal(x, y)

        # Phased _ibd2 C vs Python vs naive O(m^2) reference
        if na > 0:
            o = np.lexsort((sa, ca))
            h1 = rng.integers(0, 2, size=na, dtype=np.int8)
            h2 = rng.integers(0, 2, size=na, dtype=np.int8)
            ps = Seg.PairSegments(ca[o].astype(np.int8), sa[o], ea[o], h1, h2)
            d2_c = Seg._ibd2(ps)
            with _no_kernel():
                d2_p = Seg._ibd2(ps)
            # Naive O(m^2) reference
            two = []
            for i in range(na):
                for j in range(i + 1, na):
                    if ps.chrom[j] != ps.chrom[i] or ps.start[j] >= ps.end[i]:
                        break
                    if ps.hap_x[i] != ps.hap_x[j] and ps.hap_y[i] != ps.hap_y[j]:
                        lo = max(float(ps.start[i]), float(ps.start[j]))
                        hi = min(float(ps.end[i]), float(ps.end[j]))
                        if hi > lo:
                            two.append((int(ps.chrom[i]), lo, hi))
            d2_ref = Seg.union(*map(np.array, zip(*two))) if two else Seg._empty()
            for x, y, z in zip(d2_c, d2_p, d2_ref):
                assert np.array_equal(x, y)
                assert np.allclose(x, z, atol=1e-13, rtol=1e-13)


def test_compact_segment_index_and_summarize_pairs_c_vs_python():
    rng = np.random.default_rng(505)
    n_people = 40
    ids = np.array([f'id_{i:03d}' for i in range(n_people)], dtype=str)
    N = 1500
    p1 = rng.integers(0, n_people, size=N)
    p2 = (p1 + rng.integers(1, n_people, size=N)) % n_people
    s = rng.uniform(0.0, 150.0, size=N)
    e = s + rng.uniform(1.0, 25.0, size=N)
    ch = rng.integers(1, 23, size=N).astype(str)

    # Phased table
    tab_ph = {
        'id1': ids[p1], 'id2': ids[p2], 'chrom': ch,
        'start_cm': s, 'end_cm': e,
        'hap1': rng.integers(0, 2, size=N, dtype=np.int64),
        'hap2': rng.integers(0, 2, size=N, dtype=np.int64),
    }
    idx = Seg.SegmentIndex(tab_ph, cov_cache=5)
    assert idx._c.dtype == np.int8
    assert idx._h1.dtype == np.int8 and idx._h2.dtype == np.int8
    assert idx._t.dtype == np.int8 and idx._t.size == idx.n   # kept phased (fam_impute reads it)
    assert idx._s.dtype == np.float64 and idx._e.dtype == np.float64
    assert '_key_cache' not in idx.__dict__                    # the pair key is built lazily
    k = idx._key
    assert k.size == idx.n and (np.diff(k) >= 0).all()

    # Verify bounded LRU _cov cache
    for i in range(12):
        idx.coverage(ids[i], ids[(i + 1) % n_people])
    assert len(idx._cov) <= 5

    # Verify float32 optional mode
    idx32 = Seg.SegmentIndex(tab_ph, cm_dtype=np.float32)
    assert idx32._s.dtype == np.float32 and idx32._e.dtype == np.float32

    # Verify >127 chroms upgrades to int16 automatically
    tab_ch = dict(tab_ph, chrom=rng.integers(0, 150, size=N).astype(str))
    idx_ch = Seg.SegmentIndex(tab_ch)
    assert idx_ch._c.dtype == np.int16

    # Verify pair/has/coverage C vs Python
    for i in range(25):
        a, b = str(ids[p1[i]]), str(ids[p2[i]])
        pc = idx.pair(a, b)
        with _no_kernel():
            pp = idx.pair(a, b)
        assert pc.n == pp.n
        assert np.array_equal(pc.chrom, pp.chrom)
        assert np.array_equal(pc.start, pp.start)
        assert np.array_equal(pc.end, pp.end)
        assert np.array_equal(pc.hap_x, pp.hap_x)
        assert np.array_equal(pc.hap_y, pp.hap_y)

    # Unphased table with ibd_type in {1, 2}
    tab_un = {
        'id1': ids[p1], 'id2': ids[p2], 'chrom': ch,
        'start_cm': s, 'end_cm': e,
        'hap1': np.full(N, -1, dtype=np.int64),
        'hap2': np.full(N, -1, dtype=np.int64),
        'ibd_type': rng.choice([1, 2], size=N, p=[0.8, 0.2]).astype(np.int64),
    }

    for tab in (tab_ph, tab_un):
        for kw in ({}, Seg.CRUDE_ADAPTER, {'min_cm': 5.0, 'merge_gap_cm': 2.0}):
            sp_c = Seg.summarize_pairs(tab, 3500.0, **kw)
            with _no_kernel():
                sp_p = Seg.summarize_pairs(tab, 3500.0, **kw)
            assert np.array_equal(sp_c['id1'], sp_p['id1'])
            assert np.array_equal(sp_c['id2'], sp_p['id2'])
            assert np.array_equal(sp_c['n_seg_merged'], sp_p['n_seg_merged'])
            assert np.allclose(sp_c['ibd1'], sp_p['ibd1'], atol=1e-13, rtol=1e-13)
            assert np.allclose(sp_c['ibd2'], sp_p['ibd2'], atol=1e-13, rtol=1e-13)


def test_hmm_forward_scaled_c_vs_logspace_python():
    """Verify scaled probability-space C _forward matches log-space Python _forward across
    short/long sequences (including M > 512 and lazy renormalization), zero/nonzero rates,
    and abutting same-relative boundaries."""
    rng = np.random.default_rng(606)
    for M, R in ((1, 1), (5, 8), (60, 32), (600, 16)):
        st = np.sort(rng.uniform(0.0, 250.0, size=M))
        en = st + rng.uniform(0.5, 12.0, size=M)
        if M >= 5:
            st[2] = en[1] + 0.1  # abutting within tol
        same = rng.integers(0, 2, size=M).astype(bool)
        same[0] = True
        if M >= 5:
            same[2] = True
        O = rng.integers(0, 2, size=(R, M), dtype=np.int64)
        for seg_err in (0.01, 0.05):
            for rate_gap, rate_in in ((0.0, 0.0), (0.01, 0.01), (0.02, 0.015), (0.01, 0.0)):
                bw = rate_gap + 0.01
                vc = Mw._forward(st, en, O, same, seg_err, rate_gap, rate_in, bw, 1.0)
                with _no_kernel():
                    vp = Mw._forward(st, en, O, same, seg_err, rate_gap, rate_in, bw, 1.0)
                assert np.allclose(vc, vp, atol=1e-11, rtol=1e-12), (
                    M, R, seg_err, rate_gap, rate_in, np.max(np.abs(vc - vp))
                )


def test_end_to_end_search_and_multiway_c_vs_python():
    """End-to-end Layer 3 search_block + rescore_block must produce identical pedigrees, log
    scores, posteriors, and residuals between C and FSG_NO_KERNEL=1."""
    try:
        from tests.api import test_ped_impute_multiway as TM
    except ImportError:
        import test_ped_impute_multiway as TM

    seg = []
    for c in range(1, 11):
        seg += [(2, 0, 0, 0, c, 0.0, 50.0), (2, 1, 0, 0, c, 25.0, 75.0),
                (3, 0, 0, 1, c, 60.0, 110.0), (3, 1, 0, 1, c, 80.0, 130.0)]
    pairs = [(0, 1, TM.FS_NOSEG), (0, 2, TM.SECOND), (1, 2, TM.SECOND), (0, 3, TM.SECOND),
             (1, 3, TM.SECOND)]
    res, L2, b, mw = TM.make_case([1, 0, 1, 0], [1990, 1992, np.nan, np.nan], pairs, seg)
    mw.params = Mw.MultiwayParams(switch_per_cm=0.01)

    br_c = Se.search_block(L2, res, b)
    rs_c = Mw.rescore_block(L2, res, br_c, mw.block(L2, b))

    with _no_kernel():
        br_p = Se.search_block(L2, res, b)
        rs_p = Mw.rescore_block(L2, res, br_p, mw.block(L2, b))

    for a, c in ((br_c, br_p), (rs_c, rs_p)):
        ka = {h.partition.canonical_key(): h for h in a.hypotheses}
        kc = {h.partition.canonical_key(): h for h in c.hypotheses}
        assert set(ka) == set(kc)
        for k in ka:
            assert math.isclose(ka[k].log_score, kc[k].log_score, abs_tol=1e-10, rel_tol=1e-12)
            assert math.isclose(ka[k].p, kc[k].p, abs_tol=1e-10, rel_tol=1e-12)
        assert math.isclose(a.residual, c.residual, abs_tol=1e-11)
        for r in a.pair_post:
            assert np.allclose(a.pair_post[r], c.pair_post[r], atol=1e-11)


# ---- _ped_ages.c exact equivalence & PED-A4 MAX_EXACT_IMAGES = 4 -----------------------------

def _chain_partition(n, depth=3):
    P = Sl.Partition(n, sex=np.full(n, -1, dtype=np.int8), depth=depth)
    for i in range(n - 1):
        s1 = 'M' if i % 2 == 0 else 'F'
        s2 = 'F' if i % 2 == 0 else 'M'
        P.identify_all([(P.slot(i, s1 + 'M'), P.slot(i + 1, s2 + 'M')),
                        (P.slot(i, s1 + 'F'), P.slot(i + 1, s2 + 'F'))])
    return P


def test_ages_c_kernel_exact_parity_and_edge_cases():
    """Verify _ped_ages.c matches pure-Python fallback (FSG_NO_KERNEL=1) to <= 1e-12 relative
    error across k_g = 0..10 (uncapped exact and max_exact=4), missing years, custom/scalar/None
    obs_var, None group, duplicate person nodes (MZ twins), heap path (nc > 256), ValueError
    handling, and component_signature bijection."""
    rng = np.random.default_rng(707)
    ap = A.AgeParams.default()
    sig_c_to_py = {}
    sig_py_to_c = {}

    for trial in range(80):
        n = int(rng.integers(2, 11))
        P = _random_partition(rng, n, depth=3, n_merges=int(rng.integers(1, 12)),
                              sex_probs=(0.8, 0.1, 0.1))
        q = P.quotient()
        _, grp = Se._mirror_info(P)
        if trial % 8 == 0:
            grp = None
        yrs = rng.integers(1930, 2005, size=n).astype(float)
        if trial % 4 == 0:
            yrs[rng.integers(0, n)] = np.nan
        if trial % 5 == 0:
            ov = rng.uniform(0.05, 1.5, size=n)
        elif trial % 5 == 1:
            ov = 0.25
        else:
            ov = None
        nodes = q.node_of_row
        if trial % 13 == 0 and n >= 2:
            # Duplicate person class (MZ twins sharing one class)
            nodes = np.concatenate([nodes, nodes[:1]])
            yrs = np.concatenate([yrs, yrs[:1]])
            if isinstance(ov, np.ndarray):
                ov = np.concatenate([ov, ov[:1]])

        # component_signature collision-free bijection between C and Python
        sc = A.component_signature(q.mother, q.father, q.sex, nodes, grp)
        with _no_kernel():
            sp = A.component_signature(q.mother, q.father, q.sex, nodes, grp)
        if sc in sig_c_to_py:
            assert sig_c_to_py[sc] == sp
        else:
            sig_c_to_py[sc] = sp
        if sp in sig_py_to_c:
            assert sig_py_to_c[sp] == sc
        else:
            sig_py_to_c[sp] = sc

        for me in (None, A.MAX_EXACT_IMAGES, 0):
            vc, kgc = A.joint_log_density(
                q.mother, q.father, q.sex, nodes, yrs, ap,
                obs_var=ov, h_mean=1965.0, h_var=400.0, group=grp, max_exact=me,
            )
            with _no_kernel():
                vp, kgp = A.joint_log_density(
                    q.mother, q.father, q.sex, nodes, yrs, ap,
                    obs_var=ov, h_mean=1965.0, h_var=400.0, group=grp, max_exact=me,
                )
            assert kgc == kgp
            assert math.isclose(vc, vp, abs_tol=1e-12, rel_tol=1e-12), (trial, me, kgc, vc, vp)

    # Heap-allocation path (nc > 256) and large group IDs (> nc)
    P_big = Sl.Partition(22, sex=np.full(22, -1, dtype=np.int8), depth=3)
    for i in range(0, 20, 2):
        P_big.identify_all([(P_big.slot(i, 'MM'), P_big.slot(i + 1, 'MM')),
                            (P_big.slot(i, 'MF'), P_big.slot(i + 1, 'MF'))])
    qb = P_big.quotient()
    assert qb.n_classes > 256
    _, grpb = Se._mirror_info(P_big)
    grpb_hi = np.where(grpb >= 0, grpb + 1000, -1)
    yrs_b = rng.integers(1940, 2000, size=22).astype(float)
    for g_use in (grpb, grpb_hi):
        vc, kgc = A.joint_log_density(qb.mother, qb.father, qb.sex, qb.node_of_row, yrs_b, ap,
                                      group=g_use)
        with _no_kernel():
            vp, kgp = A.joint_log_density(qb.mother, qb.father, qb.sex, qb.node_of_row, yrs_b, ap,
                                          group=g_use)
        assert kgc == kgp
        assert math.isclose(vc, vp, abs_tol=1e-11, rel_tol=1e-12)
        sc = A.component_signature(qb.mother, qb.father, qb.sex, qb.node_of_row, g_use)
        assert sc is not None

    # Missing year without h_mean/h_var raises ValueError in both C and Python
    P2 = Sl.Partition(2, [1, 0])
    q2 = P2.quotient()
    with pytest.raises(ValueError):
        A.joint_log_density(q2.mother, q2.father, q2.sex, q2.node_of_row, [1980.0, np.nan], ap)
    with _no_kernel():
        with pytest.raises(ValueError):
            A.joint_log_density(q2.mother, q2.father, q2.sex, q2.node_of_row, [1980.0, np.nan], ap)


def test_ages_max_exact_images_4_accuracy():
    """Verify PED-A4 MAX_EXACT_IMAGES = 4: exact 0.0 difference for k_g <= 4, and < 0.02 nat
    log-density error across multi-generation blocks with k_g = 5..10."""
    assert A.MAX_EXACT_IMAGES == 4
    rng = np.random.default_rng(808)
    ap = A.AgeParams.default()

    # Exact 0.0 for k_g <= 4
    for n in (2, 3, 4):
        P = _chain_partition(n, depth=3)
        q = P.quotient()
        _, grp = Se._mirror_info(P)
        yrs = np.linspace(1945.0, 1985.0, n)
        v_def, kg = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, ap,
                                        group=grp)
        v_ex, kg2 = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, ap,
                                        group=grp, max_exact=None)
        assert kg == kg2 <= 4
        assert v_def == v_ex

    # Bounded approximation < 0.02 nat for k_g = 5..10 on chains & random multi-gen blocks
    seen_kg = set()
    for n in range(6, 11):
        P = _chain_partition(n, depth=3)
        q = P.quotient()
        _, grp = Se._mirror_info(P)
        for yrs in (np.linspace(1940.0, 1990.0, n),
                    np.linspace(1920.0, 2000.0, n),
                    rng.integers(1935, 2000, size=n).astype(float)):
            v_def, kg = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, ap,
                                            group=grp)
            v_ex, _ = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, ap,
                                          group=grp, max_exact=None)
            assert abs(v_def - v_ex) < 0.02, (n, kg, v_def, v_ex, abs(v_def - v_ex))
            seen_kg.add(kg)
    for trial in range(60):
        n = int(rng.integers(6, 11))
        P = _random_partition(rng, n, depth=3, n_merges=int(rng.integers(5, 14)),
                              sex_probs=(0.85, 0.075, 0.075))
        q = P.quotient()
        _, grp = Se._mirror_info(P)
        yrs = rng.integers(1930, 2000, size=n).astype(float)
        v_def, kg = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, ap,
                                        group=grp)
        if 5 <= kg <= 10:
            v_ex, _ = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, ap,
                                          group=grp, max_exact=None)
            assert abs(v_def - v_ex) < 0.02, (trial, kg, v_def, v_ex, abs(v_def - v_ex))
            seen_kg.add(kg)
    assert {5, 6, 7, 8, 9, 10}.issubset(seen_kg)
