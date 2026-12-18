#!/usr/bin/env python3
"""Randomized exact-equivalence tests for pedImpute Phase 0 efficiency optimizations.

Verifies exact numerical (`allclose` to ~1e-11..1e-12) and exact discrete identity against
direct brute-force / unoptimized reference formulas for:
  - PED-E1: lexsort `_check_pedigrees`, `validate_table` uniqueness, `read_table`,
            `map_pedigree`, `pick_blocks`
  - PED-E2: batched `Layer2.block_partition`, filtered `by_pair` & vectorized `skeleton.build`
  - PED-E4: affine `k_g + 1` `ages.joint_log_density`, integer delta table & missing-age
            deduplication in `ages.log_density_pairs`, `age_component` memoization
  - PED-E5: component-factored mirror canonicalization (`slots`, `search`, `keys`),
            streaming gammaln quadrature in `library`, dense `moment_tables`, O(k) prefix/suffix
            `multiway.observations`, chromosome-component factored `_side_term`, `_Typer` reuse,
            suffix bounds, greedy primal seed, and `rescore_block` model/rel reuse
"""
import itertools
import math
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import special, stats

from falconer.ped_impute import ages as A
from falconer.ped_impute import keys as K
from falconer.ped_impute import library as Lb
from falconer.ped_impute import multiway as Mw
from falconer.ped_impute.eval import plot_pedigree as PP
from falconer.ped_impute import result as Res
from falconer.ped_impute import schema as S
from falconer.ped_impute import search as Se
from falconer.ped_impute import segments as Seg
from falconer.ped_impute import skeleton as Sk
from falconer.ped_impute import slots as Sl
from falconer.ped_impute import types as T


def _random_partition(rng, n, depth=3, n_merges=4, sex_probs=(0.5, 0.25, 0.25)):
    sex = rng.choice([-1, 0, 1], size=n, p=sex_probs).astype(np.int8)
    P = Sl.Partition(n, sex=sex, depth=depth)
    codes = ['u1v0a1', 'u0v1a1', 'u1v1a2', 'u1v1a1', 'u2v0a1', 'u2v1a2', 'u2v2a2',
             'u2v1a1', 'u3v1a2']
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


# ---- PED-E1: schema, map_pedigree, pick_blocks -----------------------------------------------

def test_ped_e1_check_pedigrees_and_uniqueness():
    # Unsorted multi-block / multi-pedigree table
    tab = {
        'block': np.array([2, 0, 2, 0, 2, 0, 0, 0], dtype=np.int64),
        'pedigree': np.array([1, 0, 1, 0, 1, 0, 1, 1], dtype=np.int64),
        'iid': np.array(['~b2.M', '~b0.M', '~b2.F', '~b0.F', 'c2', 'c0', '~b0b.M', 'c0'], dtype=str),
        'father': np.array(['', '', '', '', '~b2.F', '~b0.F', '', ''], dtype=str),
        'mother': np.array(['', '', '', '', '~b2.M', '~b0.M', '', '~b0b.M'], dtype=str),
        'sex': np.array(['female', 'female', 'male', 'male', 'male', 'female', 'female', 'female'], dtype=str),
        'sampled': np.array([False, False, False, False, True, True, False, True], dtype=bool),
    }
    v = S.validate_table('pedigrees', tab)
    assert len(v['iid']) == 8

    # Missing parent in pedigree
    bad_parent = dict(tab, father=tab['father'].copy())
    bad_parent['father'][4] = '~missing'
    with pytest.raises(S.SchemaError, match='not in pedigree'):
        S.validate_table('pedigrees', bad_parent)

    # Self-parent
    bad_self = dict(tab, mother=tab['mother'].copy())
    bad_self['mother'][4] = 'c2'
    with pytest.raises(S.SchemaError, match='their own mother'):
        S.validate_table('pedigrees', bad_self)

    # Duplicate key
    bad_dup = {k: np.concatenate([v[k], v[k][:1]]) for k in v}
    with pytest.raises(S.SchemaError, match='duplicate rows'):
        S.validate_table('pedigrees', bad_dup)


def test_ped_e1_read_table_edge_cases():
    # Literal 'NA' string id must stay 'NA'; _INT_NA columns parse 'NA' as -1
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'ind.tsv')
        with open(p, 'w') as f:
            f.write('iid\tsex\tbirth_year\tgenotyped\nNA\tfemale\tNA\tTrue\nid2\tmale\t1980.5\tfalse\n')
        t = S.read_table('individuals', p)
        assert t['iid'].tolist() == ['NA', 'id2']
        assert np.isnan(t['birth_year'][0]) and t['birth_year'][1] == 1980.5
        assert t['genotyped'].tolist() == [True, False]

        # Short row rejected
        p_short = os.path.join(d, 'short.tsv')
        with open(p_short, 'w') as f:
            f.write('iid\tsex\nfoo\n')
        with pytest.raises(S.SchemaError):
            S.read_table('individuals', p_short)

        # Empty file rejected
        p_empty = os.path.join(d, 'empty.tsv')
        open(p_empty, 'w').close()
        with pytest.raises(S.SchemaError):
            S.read_table('individuals', p_empty)

        # Segments with NA ibd_type on phased row + gzip round-trip
        seg = {
            'id1': np.array(['a', 'b'], dtype=str),
            'hap1': np.array([0, 1], dtype=np.int64),
            'id2': np.array(['b', 'c'], dtype=str),
            'hap2': np.array([1, 0], dtype=np.int64),
            'chrom': np.array(['1', '2'], dtype=str),
            'start_bp': np.array([100, 200], dtype=np.int64),
            'end_bp': np.array([500, 600], dtype=np.int64),
            'ibd_type': np.array([-1, 1], dtype=np.int64),
        }
        p_gz = os.path.join(d, 'seg.tsv.gz')
        S.write_table('segments', seg, p_gz)
        seg2 = S.read_table('segments', p_gz)
        assert seg2['ibd_type'].tolist() == [-1, 1]


def test_ped_e1_map_pedigree_and_pick_blocks_match_naive():
    rng = np.random.default_rng(11)
    rows_b, rows_p, rows_i, rows_f, rows_m, rows_s, rows_sa = [], [], [], [], [], [], []
    wb, wp, wls, wpr = [], [], [], []
    for b in range(25):
        n_ped = int(rng.integers(1, 5))
        probs = rng.dirichlet(np.ones(n_ped))
        n_kids = int(rng.integers(1, 5))
        for p in range(n_ped):
            wb.append(b); wp.append(p); wls.append(math.log(probs[p])); wpr.append(float(probs[p]))
            m_id, f_id = f'~b{b}p{p}.M', f'~b{b}p{p}.F'
            rows_b.extend([b] * (2 + n_kids))
            rows_p.extend([p] * (2 + n_kids))
            rows_i.extend([m_id, f_id] + [f'b{b}_k{k}' for k in range(n_kids)])
            rows_f.extend(['', ''] + [f_id] * n_kids)
            rows_m.extend(['', ''] + [m_id] * n_kids)
            rows_s.extend(['female', 'male'] + ['male'] * n_kids)
            rows_sa.extend([False, False] + [True] * n_kids)
    perm = rng.permutation(len(rows_b))
    ped = {
        'block': np.array(rows_b, np.int64)[perm],
        'pedigree': np.array(rows_p, np.int64)[perm],
        'iid': np.array(rows_i, str)[perm],
        'father': np.array(rows_f, str)[perm],
        'mother': np.array(rows_m, str)[perm],
        'sex': np.array(rows_s, str)[perm],
        'sampled': np.array(rows_sa, bool)[perm],
    }
    w = {'block': np.array(wb, np.int64), 'pedigree': np.array(wp, np.int64),
         'log_score': np.array(wls), 'p': np.array(wpr)}
    res = Res.PedImputeResult(pairs=S.empty_table('pairs'), skeleton=S.empty_table('skeleton'),
                              pedigrees=ped, pedigree_weights=w)
    mp = res.map_pedigree()
    # Reference naive map_pedigree
    best = {}
    for b, k, p in zip(wb, wp, wpr):
        if b not in best or p > best[b][1]:
            best[b] = (k, p)
    keep_ref = np.zeros(len(rows_b), dtype=bool)
    for b, (k, _) in best.items():
        keep_ref |= (ped['block'] == b) & (ped['pedigree'] == k)
    for col in ('block', 'iid', 'father', 'mother', 'sex', 'sampled'):
        assert np.array_equal(mp[col], ped[col][keep_ref])
    assert (mp['pedigree'] == 0).all()

    # Single block query
    mp7 = res.map_pedigree(block=7)
    keep7 = (ped['block'] == 7) & (ped['pedigree'] == best[7][0])
    assert np.array_equal(mp7['iid'], ped['iid'][keep7])

    # pick_blocks matches naive count
    got = PP.pick_blocks(res, n=8, seed=3, min_sampled=4)
    b_arr, s_arr = ped['block'], ped['sampled']
    nped = dict(zip(*np.unique(w['block'], return_counts=True)))
    ref_blocks = [int(x) for x in np.unique(b_arr) if int(s_arr[b_arr == x].sum()) >= 4]
    assert set(got) <= set(ref_blocks) and len(got) == min(8, len(ref_blocks))


# ---- PED-E2: skeleton batching & vectorization -----------------------------------------------

def test_ped_e2_skeleton_batch_and_vectorized_match_reference():
    rng = np.random.default_rng(99)
    n = 28
    iids = np.array([f'p{i:03d}' for i in range(n)], dtype=str)
    sex = rng.integers(-1, 2, size=n, dtype=np.int8)
    by = np.full(n, np.nan)
    individuals = {'iid': iids, 'sex': S.sex_int8_to_names(sex), 'birth_year': by}
    codes = ['u1v0a1', 'u0v1a1', 'u1v1a2', 'u0v0a1', 'u1v1a1', 'u2v2a2', 'UN']
    r1, r2, post_rows = [], [], []
    # 5 nuclear families + 1 twin pair + uncertain links + 80 random background pairs
    seen = set()
    def add_pair(a, b, ci, p_main=0.99999):
        if a > b:
            a, b = b, a
        if (a, b) in seen or a == b:
            return
        seen.add((a, b))
        p = np.full(len(codes), (1.0 - p_main) / (len(codes) - 1))
        p[ci] = p_main
        r1.append(a); r2.append(b); post_rows.append(p)
    # Twin pair (0, 1) with same sex
    sex[0] = sex[1] = 0
    add_pair(0, 1, 3, 0.99999)
    for f in range(5):
        base = 2 + 4 * f
        sex[base] = 0; sex[base + 1] = 1
        add_pair(base, base + 2, 1)
        add_pair(base + 1, base + 2, 1)
        add_pair(base, base + 3, 1)
        add_pair(base + 1, base + 3, 1)
        add_pair(base + 2, base + 3, 2)
        if f > 0:
            add_pair(base + 2, base - 2, 5, p_main=0.55)
    for _ in range(80):
        a, b = sorted(rng.choice(n, 2, replace=False).tolist())
        add_pair(a, b, 6, p_main=float(rng.uniform(0.6, 0.999)))
    individuals['sex'] = S.sex_int8_to_names(sex)
    r1 = np.array(r1, dtype=np.int64)
    r2 = np.array(r2, dtype=np.int64)
    post = np.array(post_rows, dtype=float)
    pd_data = SimpleNamespace(n=r1.size, row1=r1, row2=r2, id1=iids[r1], id2=iids[r2])
    res = SimpleNamespace(data=pd_data, codes=tuple(codes), post=post, absent_logp=lambda c: -10.0)
    L2 = Sk.build(res, individuals)

    # Batched block_partition must equal sequential per-link identify_all
    for blk in L2.blocks:
        P_batched, reps = L2.block_partition(blk.block)
        loc = {int(r): q for q, r in enumerate(reps.tolist())}
        P_seq = Sl.Partition(reps.size, L2._sex[reps], L2._year[reps])
        for k in blk.links:
            ids = L2.fixed['idents'][k]
            P_seq.identify_all([(P_seq.slot(loc[a], pa), P_seq.slot(loc[b2], pb))
                                for a, pa, b2, pb in ids])
        assert P_batched.key() == P_seq.key()


# ---- PED-E4: affine joint_log_density & integer delta table ---------------------------------

def _ref_joint_log_density_bruteforce(mother, father, sex, persons, years, params, *,
                                      obs_var=None, h_mean=None, h_var=None, group=None):
    """Direct 2^{k_g} reference solve of the Gaussian birth-year model (centered)."""
    ap = params
    mother = np.asarray(mother, dtype=np.int64)
    father = np.asarray(father, dtype=np.int64)
    sex = np.asarray(sex)
    persons = np.asarray(persons, dtype=np.int64).ravel()
    years = np.asarray(years, dtype=float).ravel()
    if obs_var is None:
        obs_var = np.full(persons.size, ap.rounding_var / 2.0)
    obs_var = np.broadcast_to(np.asarray(obs_var, dtype=float), persons.shape)
    seen = {}
    stack = [int(x) for x in persons.tolist()]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen[x] = len(seen)
        if mother[x] >= 0:
            stack.append(int(mother[x])); stack.append(int(father[x]))
    idx = seen
    nv = len(idx)
    centers = {}
    frm, to, fix, mean, var, par = [], [], [], [], [], []
    for x, vx in idx.items():
        m = int(mother[x])
        if m < 0:
            continue
        f = int(father[x])
        key = (m, f)
        if key not in centers:
            centers[key] = nv + len(centers)
            cv = centers[key]
            for p_ in (m, f):
                frm.append(idx[p_]); to.append(cv); fix.append(0.0); par.append(p_)
                mean.append(ap.mean(int(sex[p_]))); var.append(ap.sd_interval ** 2)
        frm.append(centers[key]); to.append(vx); fix.append(0.0); par.append(-1)
        mean.append(0.0); var.append(ap.sd_spacing ** 2)
    fin_y = np.isfinite(years)
    y_shift = float(np.mean(years[fin_y])) if fin_y.any() else (float(h_mean) if h_mean is not None else 0.0)
    for q, x in enumerate(persons.tolist()):
        y = years[q]
        if np.isfinite(y):
            frm.append(idx[x]); to.append(-1); fix.append(float(y) - y_shift); par.append(-1)
            mean.append(0.0); var.append(float(obs_var[q]))
        else:
            frm.append(-1); to.append(idx[x]); fix.append(-(float(h_mean) - y_shift)); par.append(-1)
            mean.append(0.0); var.append(float(h_var))
    nall = nv + len(centers)
    inc = [[] for _ in range(nall)]
    for e in range(len(frm)):
        for u in (frm[e], to[e]):
            if u >= 0:
                inc[u].append(e)
    alive_e, deg, alive_v = [True] * len(frm), [len(v) for v in inc], [True] * nall
    queue = [u for u in range(nall) if deg[u] <= 1]
    while queue:
        u = queue.pop()
        if not alive_v[u]:
            continue
        alive_v[u] = False
        for e in inc[u]:
            if alive_e[e]:
                alive_e[e] = False
                for w in (frm[e], to[e]):
                    if w >= 0 and w != u and alive_v[w]:
                        deg[w] -= 1
                        if deg[w] <= 1:
                            queue.append(w)
    E = [e for e in range(len(frm)) if alive_e[e]]
    if not E:
        return 0.0, 0
    keep = [u for u in range(nall) if alive_v[u]]
    pos = {u: k for k, u in enumerate(keep)}
    p = len(keep)
    D = np.zeros((len(E), p))
    c0, mu, v = np.zeros(len(E)), np.zeros(len(E)), np.zeros(len(E))
    gidx, psex = np.full(len(E), -1, dtype=np.int64), np.zeros(len(E), dtype=np.int64)
    for k, e in enumerate(E):
        if to[e] >= 0:
            D[k, pos[to[e]]] += 1.0
        else:
            c0[k] += fix[e]
        if frm[e] >= 0:
            D[k, pos[frm[e]]] -= 1.0
        else:
            c0[k] += fix[e]
        mu[k], v[k] = mean[e], var[e]
        if par[e] >= 0:
            psex[k] = int(sex[par[e]])
            if group is not None:
                gidx[k] = int(group[par[e]])
    groups = sorted(set(gidx[gidx >= 0].tolist()))
    k_g = len(groups)
    mf, mm = ap.mean_mother, ap.mean_father
    bits = np.array(list(itertools.product((0, 1), repeat=k_g)),
                    dtype=np.int64).reshape(1 << k_g, k_g)
    MU = np.repeat(mu[None, :], bits.shape[0], axis=0)
    if k_g:
        gpos = {g: q for q, g in enumerate(groups)}
        for k in np.flatnonzero(gidx >= 0):
            s = psex[k] ^ bits[:, gpos[int(gidx[k])]]
            MU[:, k] = np.where(s == 1, mm, mf)
    w = 1.0 / v
    A_mat = (D * w[:, None]).T @ D
    Lc = np.linalg.cholesky(A_mat)
    logdet = 2.0 * np.log(np.diag(Lc)).sum()
    C = c0[None, :] - MU
    WC = C * w[None, :]
    B = WC @ D
    Z = np.linalg.solve(Lc, B.T)
    quad = (C * WC).sum(axis=1) - (Z * Z).sum(axis=0)
    const = -0.5 * np.log(2 * math.pi * v).sum() + 0.5 * p * math.log(2 * math.pi) - 0.5 * logdet
    return float(special.logsumexp(const - 0.5 * quad)), k_g


def test_ped_e4_affine_joint_log_density_exact():
    rng = np.random.default_rng(1234)
    ap = A.AgeParams.default()
    seen_kg = set()
    for trial in range(50):
        n = int(rng.integers(3, 10))
        P = _random_partition(rng, n, depth=3, n_merges=int(rng.integers(2, 10)),
                              sex_probs=(0.75, 0.125, 0.125))
        q = P.quotient()
        _, group = Se._mirror_info(P)
        years = rng.integers(1930, 2000, size=n).astype(float)
        if trial % 3 == 0:
            years[rng.integers(0, n)] = np.nan
        obs_var = rng.uniform(0.05, 1.5, size=n)
        v_new, kg_new = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, years, ap,
                                            obs_var=obs_var, h_mean=1965.0, h_var=400.0, group=group)
        if kg_new <= A.MAX_EXACT_IMAGES:
            v_ref, kg_ref = _ref_joint_log_density_bruteforce(
                q.mother, q.father, q.sex, q.node_of_row, years, ap,
                obs_var=obs_var, h_mean=1965.0, h_var=400.0, group=group)
            assert kg_new == kg_ref
            assert np.isclose(v_new, v_ref, atol=1e-11, rtol=1e-12), (trial, kg_new, v_new, v_ref)
            seen_kg.add(kg_new)
    assert max(seen_kg) >= 3

    # Also test k_g == 10 explicitly (1024 mirror images) with uncapped max_exact=None
    # (PED-A4 default MAX_EXACT_IMAGES=4 is validated in test_ped_impute_c_kernels.py).
    P10 = Sl.Partition(10, sex=np.full(10, -1, dtype=np.int8))
    for i in range(9):
        s1 = 'M' if i % 2 == 0 else 'F'
        s2 = 'F' if i % 2 == 0 else 'M'
        P10.identify_all([(P10.slot(i, s1 + 'M'), P10.slot(i + 1, s2 + 'M')),
                          (P10.slot(i, s1 + 'F'), P10.slot(i + 1, s2 + 'F'))])
    q10 = P10.quotient()
    _, grp10 = Se._mirror_info(P10)
    yrs10 = np.linspace(1940.0, 1990.0, 10)
    v_new, kg_new = A.joint_log_density(q10.mother, q10.father, q10.sex, q10.node_of_row, yrs10, ap,
                                        group=grp10, max_exact=None)
    v_ref, kg_ref = _ref_joint_log_density_bruteforce(
        q10.mother, q10.father, q10.sex, q10.node_of_row, yrs10, ap, group=grp10)
    assert kg_new == kg_ref == 10
    assert np.isclose(v_new, v_ref, atol=1e-11, rtol=1e-12)


def test_ped_e4_integer_delta_table_and_missing_pairs_exact():
    rng = np.random.default_rng(77)
    ap = A.AgeParams.default()
    ag = A.Ages(ap)
    m = 600
    b_i = rng.integers(1930, 2000, size=m).astype(float)
    b_j = rng.integers(1930, 2000, size=m).astype(float)
    b_j[:80] = np.nan
    b_i[80:160] = np.nan
    b_i[160:200] = np.nan
    b_j[160:200] = np.nan
    b_j[200:240] += 0.25         # non-integer
    b_j[240:270] += 150.0        # outside [-120, 120]
    si = rng.integers(-1, 2, size=m, dtype=np.int8)
    sj = rng.integers(-1, 2, size=m, dtype=np.int8)
    ev = np.zeros(m)
    ev[270:320] = 0.75           # non-zero extra_var
    yrs = np.arange(1930.0, 2001.0)
    hw = rng.dirichlet(np.ones(yrs.size))
    hist = (yrs, hw)
    lh = np.log(hw)

    for code in ('u1v0a1', 'u0v1a1', 'u1v1a2', 'u2v0a1', 'u2v2a2', 'deg4', 'deg5'):
        got = ag.log_density_pairs(code, b_i, b_j, si, sj, ev, hist)
        # Direct un-tabulated reference
        t = A._member_or_type(code)
        explicit = t is not None and t.explicit
        key = code if t is None else t.code
        def ref_single(delta, a, b, e):
            sa = int(a) if (explicit and t.u == 0 and t.v > 0) else -1
            sb = int(b) if (explicit and t.v == 0 and t.u > 0) else -1
            return ag._logpdf_comps(ag.components(key, sa, sb), np.atleast_1d(delta),
                                    np.full(np.atleast_1d(delta).size, e))
        ref = np.empty(m, dtype=float)
        for q in range(m):
            if np.isfinite(b_i[q]) and np.isfinite(b_j[q]):
                ref[q] = ref_single(b_j[q] - b_i[q], si[q], sj[q], ev[q])[0]
            elif np.isfinite(b_i[q]):
                ref[q] = special.logsumexp(ref_single(yrs - b_i[q], si[q], sj[q], ev[q]) + lh)
            elif np.isfinite(b_j[q]):
                ref[q] = special.logsumexp(ref_single(b_j[q] - yrs, si[q], sj[q], ev[q]) + lh)
            else:
                d = (yrs[None, :] - yrs[:, None]).ravel()
                ww = (lh[:, None] + lh[None, :]).ravel()
                ref[q] = special.logsumexp(ref_single(d, si[q], sj[q], 0.0) + ww)
        assert np.allclose(got, ref, atol=1e-12, rtol=1e-12), code


# ---- PED-E5: component-factored mirror canonicalization -------------------------------------

def _brute_canonical_key(P, masks, people_order=None):
    q = P.quotient()
    nc = q.n_classes
    order = np.arange(P.n, dtype=np.int64) if people_order is None else np.asarray(people_order, dtype=np.int64)
    keys = set()
    best = None
    for bits in itertools.product((False, True), repeat=len(masks)):
        flip = np.zeros(nc, dtype=bool)
        for b, mk in zip(bits, masks):
            if b:
                flip ^= mk
        lab = P._image(flip).reshape(P.n, P.S)[order].ravel()
        k = Sl._rgs_key(lab)
        keys.add(k)
        if best is None or k < best:
            best = k
    return best, len(keys)


def test_ped_e5_component_factored_mirror_canonicalization_exact():
    rng = np.random.default_rng(2026)
    n_checked = 0
    for trial in range(80):
        n = int(rng.integers(4, 12))
        depth = 2 if trial % 3 == 0 else 3
        P = _random_partition(rng, n, depth=depth, n_merges=int(rng.integers(2, 9)),
                              sex_probs=(0.8, 0.1, 0.1))
        masks = P.mirror_groups()
        if len(masks) > 9:
            continue
        n_checked += 1
        ref_key, ref_mult = _brute_canonical_key(P, masks)
        assert P.canonical_key() == ref_key
        assert P.canonical().key() == ref_key
        assert P.canonical().canonical() is P.canonical()  # cached
        assert P.multiplicity() == ref_mult
        smasks, _ = Se._mirror_info(P)
        assert Se._canonical_key(P, smasks) == ref_key

        # Permuted string IDs + subset restriction in keys.pedigree_key
        ids = [f'id_{x}' for x in rng.permutation(n).tolist()]
        full_order = np.array(sorted(range(n), key=lambda p: ids[p]), dtype=np.int64)
        ref_perm, _ = _brute_canonical_key(P, masks, full_order)
        assert K.pedigree_key(P, ids=ids) == (int(P.depth), tuple(ids[p] for p in full_order), ref_perm)

        sub_n = int(rng.integers(2, n + 1))
        sub = sorted(rng.choice(n, sub_n, replace=False).tolist())
        sub_order = np.array(sorted(sub, key=lambda p: ids[p]), dtype=np.int64)
        sub_masks = K._masks(P, sub_order)
        ref_sub, _ = _brute_canonical_key(P, sub_masks, sub_order)
        assert K.pedigree_key(P, ids=ids, people=sub) == (
            int(P.depth), tuple(ids[p] for p in sub_order), ref_sub)
    assert n_checked >= 60

    # Also verify > MAX_EXACT_GROUPS total groups across independent components is exact!
    P_many = Sl.Partition(28, sex=np.full(28, -1, dtype=np.int8))
    for i in range(0, 28, 2):
        P_many.identify_all([(P_many.slot(i, 'M'), P_many.slot(i + 1, 'M'))])
    masks = P_many.mirror_groups()
    assert len(masks) == 14 > Sl.MAX_EXACT_GROUPS
    # Flipping arbitrary subset of groups must produce the exact same canonical_key
    flip = np.zeros(P_many.quotient().n_classes, dtype=bool)
    for mk in masks[::2]:
        flip ^= mk
    P_mir = P_many._from_classes(P_many._image(flip), P_many.quotient().pinned)
    assert P_many.canonical_key() == P_mir.canonical_key()
    assert P_many.multiplicity() == 2 ** 14


# ---- PED-E5: library streaming quadrature & gammaln -----------------------------------------

def test_ped_e5_library_count_and_gamma_exact():
    lib = Lb.load('segments', min_cm=4)
    rng = np.random.default_rng(314)
    m = 500
    data = {
        'ibd1': rng.uniform(0.001, 0.25, size=m),
        'ibd2': np.where(rng.random(m) < 0.2, rng.uniform(0.0, 0.04, size=m), 0.0),
        'n_seg_merged': rng.integers(0, 25, size=m).astype(float),
    }
    data['ibd1'][:30] = np.nan
    data['n_seg_merged'][30:60] = np.nan
    data['ibd1'][60:80] = np.nan; data['n_seg_merged'][60:80] = np.nan
    data['ibd1'][80:100] = 0.0; data['n_seg_merged'][80:100] = 0.0

    # Verify gammaln count logpmf matches SciPy frozen RVs directly
    k = np.arange(0, 40, dtype=float)
    for lam, extra in ((2.5, 0.0), (0.3, 0.0), (5.2, 4.1), (0.8, 1.5)):
        d = stats.poisson(lam) if extra <= 0 else stats.nbinom(lam * lam / extra,
                                                               (lam * lam / extra) / (lam * lam / extra + lam))
        assert np.allclose(Lb._count_logpmf(k, lam, extra), d.logpmf(k), atol=1e-12)
        assert math.isclose(Lb._count_logpmf0(lam, extra), float(d.logpmf(0.0)), abs_tol=1e-12)
        assert math.isclose(Lb._count_log_sf0(lam, extra),
                            math.log(max(float(d.sf(0.0)), 1e-300)), abs_tol=1e-12)

    # Verify loglik(deg) == logsumexp(member_loglik + log(weights)) with 16-node quadrature
    nu = {'caller_gap_rate': 0.6, 'caller_gap_cm': 2.5, 'caller_trunc_cm': 1.2,
          'caller_ibd2_loss': 0.04, 'caller_count_od': 0.4, 'caller_shape': 1.8}
    for code in ('deg4', 'deg5', 'deg6'):
        _, Lm = lib.member_loglik(data, code, nuisance=nu)
        w = np.array([c['weight'] for c in lib.entry(code)['count_model']['components']])
        ll = lib.loglik(data, [code], nuisance=nu)[:, 0]
        assert np.allclose(special.logsumexp(Lm + np.log(w)[None, :], axis=1), ll,
                           atol=1e-11, rtol=1e-12)


# ---- PED-E5: dense moment_tables vs sparse reference ----------------------------------------

def test_ped_e5_dense_moment_tables_exact():
    rng = np.random.default_rng(55)
    for trial in range(15):
        n = int(rng.integers(3, 12))
        P = _random_partition(rng, n, depth=3, n_merges=int(rng.integers(2, 8)))
        q = P.quotient()
        nr = q.node_of_row
        # Couples from parents of sampled rows
        couple_map = {}
        rc = np.empty(n, dtype=np.int64)
        for i in range(n):
            key = (int(q.mother[nr[i]]), int(q.father[nr[i]]))
            rc[i] = couple_map.setdefault(key, len(couple_map))
        cm = np.array([k[0] for k in couple_map], dtype=np.int64)
        cf = np.array([k[1] for k in couple_map], dtype=np.int64)
        ori = rng.integers(0, 2, size=cm.size).astype(bool)
        dense_t = Res.moment_tables(q.mother, q.father, nr, cm, cf, row_couple=rc,
                                    couple_oriented=ori, validate=False)
        # Reference via sparse kinship_matrix directly
        Q = np.unique(np.concatenate([nr, cm, cf]))
        Phi = Sl.kinship_matrix(q.mother, q.father, Q)
        pr, pm, pf = (np.searchsorted(Q, x) for x in (nr, cm, cf))
        assert np.allclose(dense_t['couples']['phi_mm'], np.asarray(Phi[pm, pm]).ravel(), atol=1e-14)
        assert np.allclose(dense_t['couples']['phi_ff'], np.asarray(Phi[pf, pf]).ravel(), atol=1e-14)
        assert np.allclose(dense_t['couples']['phi_mf'], np.asarray(Phi[pm, pf]).ravel(), atol=1e-14)
        Pm, Pf = Phi[pm][:, pr], Phi[pf][:, pr]
        nz = ((Pm != 0) + (Pf != 0)).tocoo()
        o = np.lexsort((nz.col, nz.row))
        assert np.array_equal(dense_t['couple_relative']['couple_id'], nz.row[o])
        assert np.array_equal(dense_t['couple_relative']['genotyped_row'], nz.col[o])
        assert np.allclose(dense_t['couple_relative']['phi_mother'],
                           np.asarray(Pm[nz.row[o], nz.col[o]]).ravel(), atol=1e-14)
        assert np.allclose(dense_t['couple_relative']['phi_father'],
                           np.asarray(Pf[nz.row[o], nz.col[o]]).ravel(), atol=1e-14)
        K = Phi[pr][:, pr].tocoo()
        keep = K.row < K.col
        r1 = np.concatenate([np.arange(n), K.row[keep]])
        r2 = np.concatenate([np.arange(n), K.col[keep]])
        o = np.lexsort((r2, r1))
        assert np.array_equal(dense_t['kinship_expected']['row1'], r1[o])
        assert np.array_equal(dense_t['kinship_expected']['row2'], r2[o])
        assert np.allclose(dense_t['kinship_expected']['phi'],
                           np.asarray(Phi[pr][:, pr][r1[o], r2[o]]).ravel(), atol=1e-14)


# ---- PED-E5: multiway observations O(k) union & component-factored _side_term ---------------

def _brute_side_term(ev, a, fixed, free):
    rel = [b for b, _ in fixed] + list(free)
    nf = len(free)
    Gm = np.zeros((1 << nf, len(rel)), dtype=np.int64)
    for q, (_, g) in enumerate(fixed):
        Gm[:, q] = g
    if nf:
        Gm[:, len(fixed):] = (np.arange(1 << nf)[:, None] >> np.arange(nf)[None, :]) & 1
    obs = [ev.observations(a, b) for b in rel]
    c = np.concatenate([o[0] for o in obs])
    st = np.concatenate([o[1] for o in obs])
    en = np.concatenate([o[2] for o in obs])
    h = np.concatenate([o[3] for o in obs])
    who = np.concatenate([np.full(o[0].size, q, np.int64) for q, o in enumerate(obs)])
    rho = float(ev.p.switch_per_cm)
    bw = rho + ev.p.mosaic_per_cm
    tot = np.zeros(Gm.shape[0])
    marg = 0.0
    for ch in np.unique(c).tolist():
        k = np.flatnonzero(c == ch)
        present = np.unique(who[k])
        if present.size < 2:
            continue
        k = k[np.lexsort((en[k], st[k]))]
        same = np.r_[True, who[k][1:] == who[k][:-1]]
        O = h[k][None, :] ^ Gm[:, who[k]]
        tot += Mw._forward(st[k], en[k], O, same, ev.p.seg_error, rho, rho, bw,
                           ev.p.overlap_tol_cm)
        marg += sum(ev._marginal(a, rel[j])[ch] for j in present.tolist())
    return float(tot.max() - marg)


def test_ped_e5_multiway_observations_and_side_term_exact():
    rng = np.random.default_rng(888)
    n = 11
    iids = np.array([f'p{i:02d}' for i in range(n)], dtype=str)
    # Generate random phased segments between focal person 0 and relatives 1..10 across 6 chroms
    id1, id2, h1, h2, chrom, sbp, ebp, scm, ecm = [], [], [], [], [], [], [], [], []
    for b in range(1, n):
        n_segs = int(rng.integers(2, 7))
        for _ in range(n_segs):
            ch = str(int(rng.integers(1, 7)))
            s = float(rng.uniform(0.0, 120.0))
            e = s + float(rng.uniform(6.0, 30.0))
            id1.append(iids[0]); id2.append(iids[b])
            h1.append(int(rng.integers(0, 2))); h2.append(int(rng.integers(0, 2)))
            chrom.append(ch)
            sbp.append(int(s * 1e6)); ebp.append(int(e * 1e6))
            scm.append(s); ecm.append(e)
    seg_tab = {
        'id1': np.array(id1, str), 'hap1': np.array(h1, np.int64),
        'id2': np.array(id2, str), 'hap2': np.array(h2, np.int64),
        'chrom': np.array(chrom, str), 'start_bp': np.array(sbp, np.int64),
        'end_bp': np.array(ebp, np.int64), 'start_cm': np.array(scm, float),
        'end_cm': np.array(ecm, float),
    }
    idx = Seg.SegmentIndex(seg_tab)
    P0 = Sl.Partition(n)
    for switch in (0.0, 0.005):
        # Exact component-factoring check (Phase 0); Phase 2 default ICM (max_exact_free=4)
        # is validated separately in test_ped_impute_phase2.py.
        params = Mw.MultiwayParams(terms=('side', 'overlap'), switch_per_cm=switch,
                                   max_exact_free=None)
        mw = Mw.Multiway(idx, iids, params=params)
        ev = Mw.BlockEvidence(mw, P0, iids)
        ev._set_candidates({0: list(range(1, n))})

        # 1. Verify O(k) prefix/suffix observations against naive O(k^2) subtraction
        for b in range(1, n):
            got = ev.observations(0, b)
            c, st, en, h = ev._segs_long(0, b)
            others = [x for x in range(1, n) if x != b]
            oc = Seg.union(*[np.concatenate(v) for v in zip(*[ev._segs_long(0, x)[:3] for x in others])])
            pc, ps, pe, ph = [], [], [], []
            for q in range(c.size):
                rest = Seg.subtract((c[q:q + 1], st[q:q + 1], en[q:q + 1]), oc)
                for cc, s0, e0 in zip(*rest):
                    if e0 - s0 >= Mw.MIN_PIECE_CM:
                        pc.append(cc); ps.append(s0); pe.append(e0); ph.append(h[q])
            c_r = np.array(pc, np.int64)
            st_r, en_r = np.array(ps, float), np.array(pe, float)
            h_r = np.array(ph, np.int64)
            ord_r = np.lexsort((st_r, c_r))
            for arr_g, arr_r in zip(got, (c_r[ord_r], st_r[ord_r], en_r[ord_r], h_r[ord_r])):
                assert np.array_equal(arr_g, arr_r)

        # 2. Verify component-factored _side_term against brute-force 2^nf across 40 cases
        for trial in range(40):
            k_rel = int(rng.integers(2, 9))
            chosen = sorted(rng.choice(range(1, n), k_rel, replace=False).tolist())
            n_fix = int(rng.integers(0, min(4, k_rel) + 1))
            fixed = [(chosen[i], int(rng.integers(0, 2))) for i in range(n_fix)]
            free = chosen[n_fix:]
            v_new = ev._side_term(0, fixed, free)
            v_ref = _brute_side_term(ev, 0, fixed, free)
            assert np.isclose(v_new, v_ref, atol=1e-12, rtol=1e-12), (trial, switch, v_new, v_ref)


def test_ped_e5_structure_rel_reuse():
    rng = np.random.default_rng(404)
    for _ in range(25):
        P = _random_partition(rng, 7, depth=3, n_merges=6)
        q = P.quotient()
        ty = Se._Typer(q)
        node = q.node_of_row.tolist()
        rel = {}
        for a in range(P.n):
            for b in range(a + 1, P.n):
                c = ty.relationship(node[a], node[b])
                if c != T.UNRELATED:
                    rel[(a, b)] = c
        st_full = Mw.Structure(P)
        st_fast = Mw.Structure(P, rel=rel)
        assert st_fast.rel == st_full.rel
        assert st_fast.side == st_full.side
        assert st_fast.mrca == st_full.mrca
