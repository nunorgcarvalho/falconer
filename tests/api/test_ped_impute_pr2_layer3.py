"""Unit tests for PR 2 exact Layer 3 & outputs.assemble optimizations (L3-1, L3-2, L3-5, A-1)."""
import math
import pickle

import numpy as np
import pytest
from scipy import special

from falconer.ped_impute import dense as Dn
from falconer.ped_impute import outputs as O
from falconer.ped_impute import pairs as Pa
from falconer.ped_impute import schema as S
from falconer.ped_impute import search as Se
from falconer.ped_impute import skeleton as Sk
from falconer.ped_impute import slots as Sl
from falconer.ped_impute import types as T


# ---- L3-1: _lse1d ---------------------------------------------------------------------------

def test_l3_1_lse1d_edge_cases_and_random():
    assert Se._lse1d([]) == -math.inf
    assert Se._lse1d(np.array([], dtype=float)) == -math.inf
    assert Se._lse1d([3.5]) == 3.5
    assert Se._lse1d(np.array([-math.inf])) == -math.inf
    assert Se._lse1d([-math.inf, -math.inf]) == -math.inf
    assert Se._lse1d(np.full(100, -math.inf)) == -math.inf
    assert Se._lse1d([1.0, math.inf, -5.0]) == math.inf
    assert Se._lse1d(np.array([1.0] * 70 + [math.inf])) == math.inf
    assert math.isnan(Se._lse1d([1.0, math.nan, 2.0]))
    assert math.isnan(Se._lse1d([math.inf, math.nan]))
    assert math.isnan(Se._lse1d(np.array([1.0] * 70 + [math.nan])))

    rng = np.random.default_rng(12345)
    for n in (1, 2, 3, 5, 16, 64, 65, 150):
        for scale in (1.0, 500.0):
            x = rng.normal(0.0, scale, size=n)
            if n >= 3:
                x[0] = -math.inf
            ref = float(special.logsumexp(x))
            assert Se._lse1d(x) == pytest.approx(ref, rel=0.0, abs=1e-12)
            assert Se._lse1d(x.tolist()) == pytest.approx(ref, rel=0.0, abs=1e-12)
    # 2-D array (e.g. joint edge belief in dense.py)
    mat = rng.normal(-20.0, 5.0, size=(6, 7))
    assert Se._lse1d(mat) == pytest.approx(float(special.logsumexp(mat)), rel=0.0, abs=1e-12)


# ---- L3-2: C ped_multiplicity vs Python reference -------------------------------------------

def test_l3_2_c_ped_multiplicity_matches_python():
    assert Sl._slots_lib() is not None
    rng = np.random.default_rng(20261219)
    codes = ['u1v0a1', 'u0v1a1', 'u1v1a2', 'u1v1a1', 'u2v0a1', 'u2v1a2',
             'u2v2a2', 'u2v2a4', 'u2v1a1', 'u3v1a2']
    for _ in range(100):
        n = int(rng.integers(2, 10))
        sex = rng.choice([-1, 0, 1], size=n, p=[0.6, 0.2, 0.2]).astype(np.int8)
        P = Sl.Partition(n, sex=sex, depth=3)
        for _ in range(int(rng.integers(1, 6))):
            i, j = rng.choice(n, 2, replace=False)
            c = codes[int(rng.integers(len(codes)))]
            vs = P.generators(int(i), int(j), c)
            Q = P.with_identified(vs[int(rng.integers(len(vs)))])
            if Q is not None:
                P = Q
        mc = P.multiplicity()
        mp = P._multiplicity_py()
        assert mc == mp
        ck, masks, pg, mm = P._mirror_and_canon_c(want_mult=True)
        assert mm == mc
        assert ck == P.canonical_key()

    # Double first cousins: 2 unoriented mirror groups, only 2 distinct images (stabilizer = log 2)
    P_dfc = Sl.Partition(2, sex=np.array([-1, -1], dtype=np.int8), depth=3)
    P_dfc = P_dfc.with_identified(P_dfc.generators(0, 1, 'u2v2a4')[0])
    ck, masks, _, mult = Se._mirror_and_canon_mult(P_dfc)
    assert len(masks) == 2 and mult == 2 and P_dfc.multiplicity() == 2
    assert P_dfc._multiplicity_py() == 2

    # uint64 overflow fallback: 70 independent unoriented half-sib pairs -> 2**70
    P_big = Sl.Partition(140, sex=np.full(140, -1, dtype=np.int8), depth=2)
    for k in range(70):
        P_big = P_big.with_identified(P_big.generators(2 * k, 2 * k + 1, 'u1v1a1')[0])
    assert P_big.multiplicity() == 2 ** 70 == P_big._multiplicity_py()


# ---- L3-5: Compact Partition pickle & two-tier IPC chunking ---------------------------------

def test_l3_5_partition_pickle_roundtrip():
    for n in (0, 2, 6):
        sex = np.array([(i % 3) - 1 for i in range(n)], dtype=np.int8)
        for by in (None, np.array([1960.0 + 4.0 * i for i in range(n)])):
            P = Sl.Partition(n, sex=sex, birth_year=by, depth=3)
            if n >= 2:
                P = P.with_identified(P.generators(0, 1, 'u1v1a1')[0])
            if n >= 4:
                P = P.with_identified(P.generators(2, 3, 'u2v2a2')[0])
                P.orient(P.slot(2, 'M'))
            _ = P.quotient()
            k0 = P.canonical_key()
            m0 = P.multiplicity()
            # Non-canonical roundtrip: _canon cleared
            Pu = pickle.loads(pickle.dumps(P, protocol=pickle.HIGHEST_PROTOCOL))
            assert Pu._canon is None or (P._canon is P and Pu._canon is Pu)
            assert Pu.key() == P.key()
            assert Pu.canonical_key() == k0
            assert Pu.multiplicity() == m0
            assert np.array_equal(Pu.sex, P.sex)
            assert np.array_equal(Pu.birth_year, P.birth_year, equal_nan=True)
            assert np.array_equal(Pu.quotient().pinned, P.quotient().pinned)
            # Canonical roundtrip: _canon self-reference preserved
            Pc = P.canonical()
            assert Pc._canon is Pc
            blob = pickle.dumps(Pc, protocol=pickle.HIGHEST_PROTOCOL)
            Pcu = pickle.loads(blob)
            assert Pcu._canon is Pcu
            assert Pcu.key() == Pc.key()
            assert Pcu.canonical_key() == k0
            if n == 6 and by is not None:
                assert len(blob) < 2500
            # Arrays remain writable after unpickling
            if n >= 2:
                assert Pu._parent.flags.writeable
                assert Pu._pin.flags.writeable


def _build_multi_block_cohort(n_blocks=70):
    """Build a synthetic cohort with `n_blocks` independent 3-person blocks."""
    n = n_blocks * 3
    ids = np.array(['i%04d' % k for k in range(n)], dtype=str)
    sex = np.array([k % 2 for k in range(n)], dtype=np.int8)
    by = np.array([1960.0 + (k % 3) * 10.0 for k in range(n)], dtype=float)
    id1, id2, ibd1, ibd2, nseg = [], [], [], [], []
    for b in range(n_blocks):
        a = 3 * b
        # a-a+1 FS (certain), a-a+2 and a+1-a+2 deg2 (uncertain)
        for u, v, i1, i2, ns in (
            (a, a + 1, 0.50, 0.25, 44.0),
            (a, a + 2, 0.50, 0.001, 28.0),
            (a + 1, a + 2, 0.50, 0.001, 28.0),
        ):
            id1.append(ids[u])
            id2.append(ids[v])
            ibd1.append(i1)
            ibd2.append(i2)
            nseg.append(ns)
    ps = {
        'id1': np.array(id1, dtype=str),
        'id2': np.array(id2, dtype=str),
        'ibd1': np.array(ibd1, dtype=float),
        'ibd2': np.array(ibd2, dtype=float),
        'n_seg_merged': np.array(nseg, dtype=float),
        'profile': np.array(['segments'] * len(id1), dtype=str),
    }
    prof = S.EvidenceProfile(tool='hap-ibd', mode='segments', min_cm=4.0,
                             map='popstatgensim human_like (sex-averaged)',
                             inclusion_rule='haplotype segments of at least 4 cM')
    ind = {'iid': ids, 'sex': S.sex_int8_to_names(sex), 'birth_year': by}
    inp = S.PedInput(individuals=ind, profiles={'segments': prof},
                     universe={'iid': ids}, pair_summary=ps).validate()
    res = Pa.infer_pairs(inp, min_kinship=None, n_iter=10)
    L2 = Sk.build(res, inp.individuals)
    return inp, res, L2


# ---- A-1: Worker canonicalization, parallel assemble, and fast pairs validation -------------

def test_a1_worker_canonicalization_two_tier_and_parallel_assemble():
    inp, res, L2 = _build_multi_block_cohort(n_blocks=70)
    L3_p1 = Dn.infer_pedigrees_dense(L2, res, procs=1, density=False)
    L3_p2 = Dn.infer_pedigrees_dense(L2, res, procs=2, density=False)

    # Every kept hypothesis partition returned by dense workers is already canonical
    for br in L3_p2.blocks.values():
        for h in br.hypotheses:
            assert h.partition._canon is h.partition
            assert h.partition.key() == h.partition.canonical_key()

    # Exact parity between procs=1 and two-tier procs=2
    assert np.array_equal(L3_p1.searched, L3_p2.searched)
    assert np.allclose(L3_p1.post, L3_p2.post, rtol=0.0, atol=1e-14)
    assert L3_p2.params['procs'] == 2

    # Parallel assemble (procs=2) matches serial assemble (procs=1) bit-for-bit
    r1 = O.assemble(res, L2, L3_p2, individuals=inp.individuals, density=False, procs=1)
    r2 = O.assemble(res, L2, L3_p2, individuals=inp.individuals, density=False, procs=2)
    r1.validate()
    r2.validate()
    for tab_name in ('pairs', 'pedigrees', 'pedigree_weights', 'blocks', 'components', 'latent'):
        t1, t2 = getattr(r1, tab_name), getattr(r2, tab_name)
        for col in t1:
            if t1[col].dtype.kind == 'f':
                assert np.allclose(t1[col], t2[col], rtol=0.0, atol=1e-15, equal_nan=True)
            else:
                assert np.array_equal(t1[col], t2[col])
    for mname in r1.moments:
        m1, m2 = r1.moments[mname], r2.moments[mname]
        for col in m1:
            if m1[col].dtype.kind == 'f':
                assert np.allclose(m1[col], m2[col], rtol=0.0, atol=1e-15, equal_nan=True)
            else:
                assert np.array_equal(m1[col], m2[col])


def test_a1_schema_grouped_pairs_uniqueness_edge_cases():
    # Build >= 64 rows to exercise grouped-prefix fast path in schema._has_duplicate_keys
    n_pairs = 40
    id1, id2, ty, ori, p = [], [], [], [], []
    # Unsorted pair order, mixed run lengths (2 and 3)
    for k in reversed(range(n_pairs)):
        a, b = f'a{k:03d}', f'b{k:03d}'
        if k % 2 == 0:
            id1.extend([a, a])
            id2.extend([b, b])
            ty.extend(['u1v1a2', 'other'])
            ori.extend(['', ''])
            p.extend([0.8, 0.2])
        else:
            id1.extend([a, a, a])
            id2.extend([b, b, b])
            ty.extend(['u1v1a1', 'u2v1a2', 'other'])
            ori.extend(['', '', ''])
            p.extend([0.5, 0.3, 0.2])
    base = {
        'id1': np.array(id1, dtype=str),
        'id2': np.array(id2, dtype=str),
        'type': np.array(ty, dtype=str),
        'orientation': np.array(ori, dtype=str),
        'p': np.array(p, dtype=float),
        'p_pairwise': np.array(p, dtype=float),
    }
    v = S.validate_table('pairs', base)
    assert len(v['p']) == len(p)

    # Duplicate inside a length-2 run (k=38 is at indices 3, 4)
    dup2 = {k: arr.copy() for k, arr in base.items()}
    dup2['type'][3] = dup2['type'][4]
    with pytest.raises(S.SchemaError, match='duplicate rows'):
        S.validate_table('pairs', dup2)

    # Duplicate inside a length-3 run (k=39 is at indices 0, 1, 2; non-adjacent)
    dup3 = {k: arr.copy() for k, arr in base.items()}
    dup3['type'][2] = dup3['type'][0]
    with pytest.raises(S.SchemaError, match='duplicate rows'):
        S.validate_table('pairs', dup3)

    # Non-contiguous interleaved duplicate (id1, id2, type, orientation) -> fallback catches it
    inter = {k: np.concatenate([arr, arr[:1]]) for k, arr in base.items()}
    with pytest.raises(S.SchemaError, match='duplicate rows'):
        S.validate_table('pairs', inter)

    # Same (id1, id2, type) with distinct orientations is valid
    diff_ori = {k: arr.copy() for k, arr in base.items()}
    diff_ori['type'][2] = diff_ori['type'][0]
    diff_ori['orientation'] = np.array(ori, dtype='<U2')
    diff_ori['orientation'][0] = 'm'
    diff_ori['orientation'][2] = 'f'
    S.validate_table('pairs', diff_ori)
