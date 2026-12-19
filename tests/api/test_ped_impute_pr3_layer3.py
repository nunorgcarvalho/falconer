"""Unit tests for PR 3 exact Layer 3 optimizations (L3-3, L3-4, absent_logp cache, C flip, C HMM chroms)."""
import ctypes
import math
import pickle

import numpy as np
import pytest

from falconer.ped_impute import ages as A
from falconer.ped_impute import multiway as MW
from falconer.ped_impute import pairs as Pa
from falconer.ped_impute import schema as S
from falconer.ped_impute import search as Se
from falconer.ped_impute import segments as G
from falconer.ped_impute import skeleton as Sk
from falconer.ped_impute import slots as Sl
from falconer.ped_impute import types as T


def _make_synthetic_block(seed=20261219, n=6, skewed=True):
    """Build a small valid (res, L2, b, rows) test block with uncertain pairs and ages."""
    rng = np.random.default_rng(seed)
    iids = np.array([f'p{i}' for i in range(n)])
    sex = rng.choice(['female', 'male', 'unknown'], size=n, p=[0.35, 0.35, 0.30])
    by = 1955.0 + rng.uniform(0.0, 28.0, size=n)
    ind = {'iid': iids, 'sex': sex, 'birth_year': by}
    # Pair summaries spanning deg1..deg4 to create uncertain pairs
    rows_id1, rows_id2, ibd1, ibd2, nseg = [], [], [], [], []
    pairs_spec = [
        (0, 1, 0.49, 0.24, 52),  # FS
        (0, 2, 0.26, 0.00, 30),  # deg2 uncertain (HS/AV/GP)
        (1, 2, 0.24, 0.00, 28),  # deg2 uncertain
        (2, 3, 0.13, 0.00, 18),  # deg3 uncertain (1C/HAV)
        (0, 3, 0.12, 0.00, 16),  # deg3 uncertain
        (3, 4, 0.25, 0.00, 29),  # deg2 uncertain
        (4, 5, 0.13, 0.00, 17),  # deg3 uncertain
        (1, 4, 0.06, 0.00, 10),  # deg4
    ]
    for i, j, k1, k2, ns in pairs_spec:
        if i < n and j < n:
            rows_id1.append(iids[i])
            rows_id2.append(iids[j])
            ibd1.append(k1)
            ibd2.append(k2)
            nseg.append(ns)
    ps = {
        'id1': np.array(rows_id1),
        'id2': np.array(rows_id2),
        'profile': np.full(len(rows_id1), 'hapibd_segments'),
        'ibd1': np.array(ibd1, dtype=float),
        'ibd2': np.array(ibd2, dtype=float),
        'n_seg_merged': np.array(nseg, dtype=float),
    }
    prof = S.EvidenceProfile(tool='hap-ibd', mode='segments', min_cm=4.0,
                             inclusion_rule='haplotype segments of at least 4 cM')
    inp = S.PedInput(individuals=ind, profiles={'hapibd_segments': prof},
                     universe={'iid': iids}, pair_summary=ps).validate()
    age_params = {'mean_mother': 28.0, 'mean_father': 30.9, 'sd_interval': 4.5, 'sd_spacing': 3.5}
    if skewed:
        age_params.update({'late_weight': 0.21662, 'late_shift': 9.2477})
    res = Pa.infer_pairs(inp, params={'ages': age_params}, learn=False)
    L2 = Sk.build(res, inp.individuals)
    rows_by = Se._block_rows(L2, res)
    b = max(range(len(L2.blocks)), key=lambda idx: L2.blocks[idx].reps.size)
    return res, L2, b, rows_by.get(b, [])


# ---- L3-4: Gray-code _ped_ages.c exact & bounded parity -------------------------------------

def test_l3_4_gray_code_ped_ages_exact_and_bounded_parity():
    assert A._ages_lib() is not None
    ap_skew = A.AgeParams(mean_mother=28.0, mean_father=30.94, sd_interval=4.5, sd_spacing=3.5,
                          late_weight=0.21662, late_shift=9.2477)
    ap_gauss = A.AgeParams(mean_mother=28.0, mean_father=30.94, sd_interval=4.5, sd_spacing=3.5)

    # Exact 2^{n_bits} loop (including n_bits=10..12 hitting step >= 1024 periodic refresh)
    # and bounded 2^K loop (including K=12 hitting step >= 256 periodic refresh)
    specs = [
        (4, 3, 201, ap_skew, 4, 8),
        (6, 5, 202, ap_skew, 4, 8),
        (8, 7, 203, ap_skew, 4, 8),
        (10, 9, 103, ap_skew, 4, 8),   # bounded K=12, nB>0
        (10, 9, 103, ap_skew, 0, 0),   # bounded K=0 edge case
        (10, 9, 103, ap_gauss, 4, 8),  # Gaussian bounded
        (8, 6, 204, ap_skew, 4, 8),    # exact loop with skew
    ]
    for n, n_merges, seed, ap, me, mep in specs:
        r = np.random.default_rng(seed)
        sex = np.full(n, -1, dtype=np.int8)
        yrs = 1950.0 + r.uniform(0.0, 28.0, size=n)
        P = Sl.Partition(n, sex=sex, birth_year=yrs, depth=3)
        codes = ['u1v1a2', 'u1v1a1', 'u2v2a2', 'u2v1a2', 'u1v2a1']
        for _ in range(n_merges):
            i, j = r.choice(n, 2, replace=False)
            c = codes[int(r.integers(len(codes)))]
            vs = P.generators(int(i), int(j), c)
            Q = P.with_identified(vs[int(r.integers(len(vs)))])
            if Q is not None:
                P = Q
        q = P.quotient()
        _, pg, _ = P._mirror_info_c()
        pg = pg.astype(np.int64)
        obs_var = np.full(n, 0.1)
        vc = A.joint_log_density(
            q.mother, q.father, q.sex, q.node_of_row, yrs, ap,
            obs_var=obs_var, h_mean=1965.0, h_var=64.0, group=pg,
            max_exact=me, max_exact_parts=mep,
        )
        old_lib = A._AGES_LIB
        A._AGES_LIB = None
        try:
            vpy = A.joint_log_density(
                q.mother, q.father, q.sex, q.node_of_row, yrs, ap,
                obs_var=obs_var, h_mean=1965.0, h_var=64.0, group=pg,
                max_exact=me, max_exact_parts=mep,
            )
        finally:
            A._AGES_LIB = old_lib
        assert vc[1] == vpy[1]
        assert abs(vc[0] - vpy[0]) <= 1e-11


# ---- Cohort-level PairResult.absent_logp cache ----------------------------------------------

def test_l3_3_absent_logp_cohort_cache():
    res, _, _, _ = _make_synthetic_block(seed=1001, n=4)
    calls = {'n': 0}
    orig = res.library.p_included

    def spy(*args, **kwargs):
        calls['n'] += 1
        return orig(*args, **kwargs)

    res.library.p_included = spy
    try:
        v1 = res.absent_logp('u2v2a2')
        v2 = res.absent_logp('u2v2a2')
        assert v1 == v2
        assert calls['n'] == 1
        # Mutating nuisance dict must invalidate cache key cleanly
        orig_nu = dict(res.params.nuisance)
        res.params.nuisance['caller_gap_rate'] = orig_nu.get('caller_gap_rate', 0.3) + 0.05
        v3 = res.absent_logp('u2v2a2')
        assert calls['n'] == 2
        res.params.nuisance = orig_nu
        assert res.absent_logp('u2v2a2') == v1
        assert calls['n'] == 2
    finally:
        res.library.p_included = orig


# ---- Cached .ctypes.data pointers on Partition & Quotient -----------------------------------

def test_l3_3_cached_ctypes_pointers_and_invalidation():
    P = Sl.Partition(4, sex=np.array([0, 1, -1, -1], dtype=np.int8),
                     birth_year=np.array([1960.0, 1962.0, 1985.0, 1988.0]), depth=3)
    ptrs1 = P._p_ptrs()
    assert ptrs1 == (
        P._parent.ctypes.data, P._size.ctypes.data, P._csex.ctypes.data,
        P._row.ctypes.data, P._up.ctypes.data, P._pin.ctypes.data,
        P.sex.ctypes.data, P.birth_year.ctypes.data,
    )
    assert P._p_ptrs() is ptrs1

    P_copy = P.copy()
    assert P_copy._cptrs is None
    assert P_copy._p_ptrs()[0] == P_copy._parent.ctypes.data
    assert P_copy._p_ptrs()[0] != ptrs1[0]

    P2 = P.with_identified(P.generators(0, 1, 'u1v1a2')[0])
    assert P2 is not None
    assert P2._cptrs is None
    assert P2._p_ptrs()[0] == P2._parent.ctypes.data

    q2 = P2.quotient()
    qptrs = q2._c_ptrs()
    assert qptrs == (
        q2.cls.ctypes.data, q2.mother.ctypes.data, q2.father.ctypes.data,
        q2.row.ctypes.data, q2._qpin_u8.ctypes.data, q2.node_of_row.ctypes.data,
    )
    assert q2._c_ptrs() is qptrs

    Pu = pickle.loads(pickle.dumps(P2, protocol=pickle.HIGHEST_PROTOCOL))
    assert Pu._cptrs is None
    assert Pu._p_ptrs()[0] == Pu._parent.ctypes.data


# ---- Flat integer-indexed delta_table parity ------------------------------------------------

def test_l3_3_flat_delta_table_parity():
    res, L2, b, rows = _make_synthetic_block(seed=1002, n=5)
    M = Se._Model(L2, res, b, rows)
    for a in range(M.n):
        for c in range(a + 1, M.n):
            key = (a, c)
            for code in [T.UNRELATED, T.COMPLEX] + list(M.codes):
                got = M.delta(key, code)
                cid = M._cid[code]
                got_idx = M.delta_by_idx(a, c, cid)
                assert got == got_idx
                if code in (T.UNRELATED, T.COMPLEX):
                    ref = 0.0
                elif key in M.ell:
                    ref = float(M.ell[key][M.col[code]] - M.ellD[key])
                else:
                    ref = float(res.absent_logp(code)) / M.T
                assert got == pytest.approx(ref, abs=1e-13)
            # Raw-to-type-space mapped_cid check (including higher-degree raw code -> deg4)
            for raw in ('UN', 'CX', 'u1v1a2', 'u2v2a2', 'u3v2a2'):
                m_code, cid = M.mapped_cid(raw)
                assert m_code == M.mapped(raw)
                assert M.delta_by_idx(a, c, cid) == M.delta(key, m_code)


# ---- Lazy masks & C ped_apply_flip exact parity ---------------------------------------------

def test_l3_3_lazy_masks_and_ped_apply_flip_parity():
    assert Sl._slots_lib() is not None
    rng = np.random.default_rng(20261219)
    codes = ['u1v1a1', 'u1v1a2', 'u2v2a2', 'u2v2a4', 'u2v1a2', 'u1v2a1']
    for _ in range(40):
        n = int(rng.integers(2, 8))
        sex = rng.choice([-1, 0, 1], size=n, p=[0.6, 0.2, 0.2]).astype(np.int8)
        by = 1950.0 + rng.uniform(0.0, 25.0, size=n)
        P = Sl.Partition(n, sex=sex, birth_year=by, depth=3)
        for _ in range(int(rng.integers(1, 5))):
            i, j = rng.choice(n, 2, replace=False)
            c = codes[int(rng.integers(len(codes)))]
            vs = P.generators(int(i), int(j), c)
            Q = P.with_identified(vs[int(rng.integers(len(vs)))])
            if Q is not None:
                P = Q
        ck_eager, masks_eager, pg_eager = P._mirror_and_canon_c(want_mult=False, lazy_masks=False)
        ck_lazy, compact_lazy, pg_lazy = P._mirror_and_canon_c(want_mult=False, lazy_masks=True)
        assert ck_lazy == ck_eager
        assert np.array_equal(pg_lazy, pg_eager)
        assert compact_lazy[1] == len(masks_eager)

        # Compare _images with lazy masks + C ped_apply_flip vs eager masks + Python _from_classes
        people = (0, 1) if n >= 2 else None
        imgs_c, cut_c = Se._images(P, compact_lazy, people, Se.MAX_IMAGE_GROUPS)
        old_lib = Sl._SLOTS_LIB
        Sl._SLOTS_LIB = None
        try:
            imgs_py, cut_py = Se._images(P, masks_eager, people, Se.MAX_IMAGE_GROUPS)
        finally:
            Sl._SLOTS_LIB = old_lib
        assert cut_c == cut_py
        assert len(imgs_c) == len(imgs_py)
        for pc, ppy in zip(imgs_c, imgs_py):
            assert pc.key() == ppy.key()
            assert np.array_equal(pc._parent, ppy._parent)
            assert np.array_equal(pc._size, ppy._size)
            assert np.array_equal(pc._csex, ppy._csex)
            assert np.array_equal(pc._row, ppy._row)
            assert np.array_equal(pc._up, ppy._up)
            assert np.array_equal(pc._pin, ppy._pin)
            qc, qpy = pc.quotient(), ppy.quotient()
            assert np.array_equal(qc.cls, qpy.cls)
            assert np.array_equal(qc.mother, qpy.mother)
            assert np.array_equal(qc.father, qpy.father)
            assert np.array_equal(qc.level, qpy.level)


# ---- Fused C probe exact search parity vs Python path ---------------------------------------

def test_l3_3_fused_c_probe_exact_search_parity():
    assert Sl._slots_lib() is not None
    for seed, skewed in [(3001, True), (3002, False)]:
        res, L2, b, rows = _make_synthetic_block(seed=seed, n=6, skewed=skewed)
        br_c = Se.search_block(L2, res, b, rows=rows, delta=math.log(1e4))
        old_lib = Sl._SLOTS_LIB
        Sl._SLOTS_LIB = None
        try:
            br_py = Se.search_block(L2, res, b, rows=rows, delta=math.log(1e4))
        finally:
            Sl._SLOTS_LIB = old_lib

        assert br_c.approximate == br_py.approximate
        assert br_c.residual == pytest.approx(br_py.residual, abs=1e-12)
        assert len(br_c.hypotheses) == len(br_py.hypotheses)
        assert br_c.stats['expanded'] == br_py.stats['expanded']
        assert br_c.stats['complete'] == br_py.stats['complete']
        # Match hypotheses by canonical key
        hc = {h.partition.canonical_key(): h for h in br_c.hypotheses}
        hp = {h.partition.canonical_key(): h for h in br_py.hypotheses}
        assert set(hc) == set(hp)
        for k in hc:
            assert hc[k].log_score == pytest.approx(hp[k].log_score, abs=1e-11)
            assert hc[k].p == pytest.approx(hp[k].p, abs=1e-11)
            assert hc[k].evidence == pytest.approx(hp[k].evidence, abs=1e-11)
            assert hc[k].structure == pytest.approx(hp[k].structure, abs=1e-11)
            assert hc[k].ages == pytest.approx(hp[k].ages, abs=1e-11)
        assert set(br_c.pair_post) == set(br_py.pair_post)
        for r in br_c.pair_post:
            assert np.allclose(br_c.pair_post[r], br_py.pair_post[r], atol=1e-12)


# ---- Chromosome-batched C HMM forward parity ------------------------------------------------

def test_l3_hmm_forward_chroms_parity():
    lib = G._seg_lib()
    assert lib is not None
    rng = np.random.default_rng(20261219)
    # Build multi-chromosome sorted segments with abutting (gap <= tol), gapped, and single-seg chroms
    ch_l, st_l, en_l, h_l = [], [], [], []
    for ch in (1, 2, 5, 9, 14, 22):
        n_s = 1 if ch == 5 else int(rng.integers(2, 12))
        pos = 1.0
        for _ in range(n_s):
            length = float(rng.uniform(4.0, 25.0))
            ch_l.append(ch)
            st_l.append(pos)
            en_l.append(pos + length)
            h_l.append(int(rng.integers(0, 2)))
            gap = float(rng.uniform(-0.1, 0.4)) if rng.random() < 0.4 else float(rng.uniform(1.0, 40.0))
            pos = pos + length + gap
    c = np.ascontiguousarray(ch_l, dtype=np.int64)
    st = np.ascontiguousarray(st_l, dtype=np.float64)
    en = np.ascontiguousarray(en_l, dtype=np.float64)
    h = np.ascontiguousarray(h_l, dtype=np.int8)

    seg_err, rate_gap, rate_in, bw, tol = 0.01, 0.0033, 0.0033, 0.004, 0.5
    m = c.size
    out_ch = np.empty(m, dtype=np.int64)
    out_ll = np.empty(m, dtype=np.float64)
    nch = ctypes.c_int64(0)
    rc = lib.ped_hmm_forward_chroms(
        m, c.ctypes.data, st.ctypes.data, en.ctypes.data, h.ctypes.data,
        seg_err, rate_gap, rate_in, bw, tol,
        out_ch.ctypes.data, out_ll.ctypes.data, ctypes.byref(nch),
    )
    assert rc == 0
    got = dict(zip(out_ch[:nch.value].tolist(), out_ll[:nch.value].tolist()))

    # Compare against Python _forward (no C kernel) and per-chrom ped_hmm_forward
    old_lib = G._SEG_LIB
    G._SEG_LIB = None
    try:
        ref_py = {}
        for ch in np.unique(c).tolist():
            k = c == ch
            ref_py[ch] = float(MW._forward(st[k], en[k], h[k][None, :], np.ones(int(k.sum()), bool),
                                           seg_err, rate_gap, rate_in, bw, tol)[0])
    finally:
        G._SEG_LIB = old_lib
    ref_c = {}
    for ch in np.unique(c).tolist():
        k = c == ch
        ref_c[ch] = float(MW._forward(st[k], en[k], h[k][None, :], np.ones(int(k.sum()), bool),
                                      seg_err, rate_gap, rate_in, bw, tol)[0])

    assert set(got) == set(ref_py) == set(ref_c)
    for ch in got:
        assert got[ch] == pytest.approx(ref_py[ch], abs=1e-12)
        assert got[ch] == pytest.approx(ref_c[ch], abs=1e-13)
