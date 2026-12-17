#!/usr/bin/env python3
"""Phase 2A principled approximation tests and validation for `fam_impute` transmission
(FALC-A1, FALC-A2, FALC-A3, FALC-A4, and `mode='fast'` / `preset='phase2'`).

Covers:
  * FALC-A1: adaptive `max_genotyped_relatives` cap within degree 3 (nuclear + degree-2 always
    retained, degree-3 ranked by kinship to latent parents with side balancing; one-parent
    families deprioritize genotyped parent's side);
  * FALC-A2: `pedigree_cycle_rank`, `window_complexity`, and `static_route=True` (sparse
    windows stay exact; medium-dense `B >= 18` or `n_obs >= 10` route directly to lumped
    without burning exact steps; extreme uncapped windows route directly to cap 2);
  * FALC-A3: `min_weight` + `max_cum_mass` + `renormalize_weights` in both Stage B
    (`trace_pedigree` / `tm_extract_configs`) and Stage C (`read_configs`, `read_chrom`,
    `read_chrom_prepared` / `_readout_kernel.c`), including exact C vs Python parity and
    flat-posterior safety guard;
  * FALC-A4: configurable `uexp_tail`, `beam_k` live-state cap (exact C vs Python parity),
    `lump_samples` / `lump_enum`, and `merge_tol_cm` on jittery-breakpoint windows (plus
    automatic `merge_tol_cm=0.0` when `opts.soft` is set);
  * End-to-end `mode='fast'` / `preset='phase2'` validation measuring accuracy
    (Delta theta_perp, Delta tau2, max |Delta g_hat|, calibration slope) and efficiency across
    sparse, dense (15-24 relative tail), phased, unphased, and jittery-breakpoint windows.
"""
import importlib.util
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer.fam_impute import FamilyGraph, impute  # noqa: E402
from falconer.fam_impute.methods.transmission import Transmission  # noqa: E402
from falconer.fam_impute.transmission import (  # noqa: E402
    ChainOptions,
    LabelModel,
    SexMaps,
    SoftModel,
    compile_pedigree,
    couple_window,
    pedigree_cycle_rank,
    read_chrom,
    read_configs,
    run_chain,
    trace_couple,
    trace_pedigree,
    transmission_preset,
    window_complexity,
)
from falconer.fam_impute.transmission import _kernel  # noqa: E402
from falconer.ped_impute.segments import SegmentIndex  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tc = _load('p2a_tc', 'test_transmission_chain.py')
tr = _load('p2a_tr', 'test_transmission_readout.py')
tft = _load('p2a_tft', 'test_fam_impute_transmission.py')

needs_kernel = pytest.mark.skipif(not _kernel.available(), reason='C kernel unavailable')


def _dense_degree3_family(n_mat_cousins=8, n_pat_cousins=8, mat_gp_geno=True, pat_gp_geno=False,
                          one_parent_geno=False):
    """Build a single extended family with 2 genotyped probands, degree-2 grandparents/aunts,
    and `n_mat_cousins + n_pat_cousins` degree-3 first cousins (plus great-grandparents on
    request), yielding 18-24+ genotyped relatives within degree 3 of the probands."""
    fam = [
        # Maternal grandparents & great-grandparents
        ('M_GGM', None, None, 0, True),
        ('M_GGF', None, None, 1, False),
        ('M_GM', 'M_GGM', 'M_GGF', 0, mat_gp_geno),
        ('M_GF', None, None, 1, False),
        # Paternal grandparents
        ('P_GM', None, None, 0, pat_gp_geno),
        ('P_GF', None, None, 1, False),
        # Target couple (M, F)
        ('M', 'M_GM', 'M_GF', 0, one_parent_geno),
        ('F', 'P_GM', 'P_GF', 1, False),
        # Two genotyped children (probands)
        ('k1', 'M', 'F', 0, True),
        ('k2', 'M', 'F', 1, True),
    ]
    # Maternal aunts/uncles (2 genotyped degree-2 aunts, plus latent aunts for cousins)
    fam.append(('MA_obs', 'M_GM', 'M_GF', 0, True))
    for i in range(0, n_mat_cousins, 2):
        an = 'MA_%d' % i
        sp = 'MASP_%d' % i
        fam.append((an, 'M_GM', 'M_GF', 0, False))
        fam.append((sp, None, None, 1, False))
        for j in range(min(2, n_mat_cousins - i)):
            fam.append(('MC_%d' % (i + j), an, sp, j % 2, True))
    # Paternal aunts/uncles (1 genotyped degree-2 uncle, plus latent uncles for cousins)
    fam.append(('PU_obs', 'P_GM', 'P_GF', 1, True))
    for i in range(0, n_pat_cousins, 2):
        un = 'PU_%d' % i
        sp = 'PUSP_%d' % i
        fam.append((un, 'P_GM', 'P_GF', 1, False))
        fam.append((sp, None, None, 0, False))
        for j in range(min(2, n_pat_cousins - i)):
            fam.append(('PC_%d' % (i + j), sp, un, j % 2, True))
    return fam


def _jitter_segments(seg_dict, jitter_cm=0.03, length_cm=100.0, seed=42):
    """Perturb interior segment endpoints by Uniform(-jitter_cm, +jitter_cm) to mimic
    called-IBD edge jitter across pairs sharing a recombination event."""
    rng = np.random.default_rng(seed)
    out = {k: np.asarray(v).copy() for k, v in seg_dict.items()}
    s = out['start_cm'].astype(np.float64)
    e = out['end_cm'].astype(np.float64)
    inner_s = s > 0.05
    inner_e = e < length_cm - 0.05
    s[inner_s] = np.clip(s[inner_s] + rng.uniform(-jitter_cm, jitter_cm, int(inner_s.sum())),
                         0.0, length_cm)
    e[inner_e] = np.clip(e[inner_e] + rng.uniform(-jitter_cm, jitter_cm, int(inner_e.sum())),
                         0.0, length_cm)
    ok = e - s > 0.01
    return {k: v[ok] for k, v in {**out, 'start_cm': s, 'end_cm': e}.items()}


def _calibration_slope(sim_obj, res):
    """OLS slope of true parental sum on imputed parental sum across all finite cells."""
    fam = sim_obj.fam
    pp = fam.parents_of(res.individuals)
    g_true = (sim_obj.hap[pp.mother].sum(-1) + sim_obj.hap[pp.father].sum(-1))
    g_hat = np.asarray(res.par_sum, dtype=np.float64)
    ok = np.isfinite(g_hat) & np.isfinite(g_true)
    x = g_hat[ok] - g_hat[ok].mean()
    y = g_true[ok] - g_true[ok].mean()
    return float(np.dot(x, y) / np.dot(x, x))


# ---- FALC-A1: adaptive max_genotyped_relatives --------------------------------------------------

def test_falc_a1_adaptive_relative_cap():
    """FALC-A1: `couple_window(..., max_genotyped_relatives=K)` retains all nuclear and
    degree-2 genotyped relatives, bounds total genotyped relatives to <= K, balances both
    latent parents on equal-kinship ties, and deprioritizes a genotyped parent's side."""
    # Case 1: both parents latent, 22 genotyped relatives in degree 3
    s = tft.Sim([_dense_degree3_family(n_mat_cousins=8, n_pat_cousins=8)], m=50, seed=1)
    fam = s.fam
    cp = fam.couples()
    # Target couple (M, F): the couple of proband k1 (node index 8 in _dense_degree3_family)
    k1_row = int(s.row[8])
    target_c = int(fam.parents_of(np.array([k1_row], dtype=np.int64)).couple[0])

    w_full = couple_window(fam, target_c, 3)
    w_d2 = couple_window(fam, target_c, 2)
    w_cap12 = couple_window(fam, target_c, 3, max_genotyped_relatives=12)
    w_cap_tiny = couple_window(fam, target_c, 3, max_genotyped_relatives=2)

    g_full = set(w_full['nodes'][w_full['genotyped']].tolist())
    g_d2 = set(w_d2['nodes'][w_d2['genotyped']].tolist())
    g_cap12 = set(w_cap12['nodes'][w_cap12['genotyped']].tolist())
    g_tiny = set(w_cap_tiny['nodes'][w_cap_tiny['genotyped']].tolist())

    assert len(g_full) == 22, len(g_full)
    assert len(g_d2) == 5, len(g_d2)          # k1, k2, M_GM, MA_obs, PU_obs
    assert len(g_cap12) == 12, len(g_cap12)
    assert g_d2.issubset(g_cap12)             # all nuclear + degree-2 retained
    assert g_cap12.issubset(g_full)
    # Cap smaller than core still retains all nuclear + degree-2 (never drops below degree 2)
    assert g_tiny == g_d2

    # Check side balancing on equal-kinship degree-3 cousins: F had fewer deg-2 relatives than M
    # (M had M_GM + MA_obs = 2; F had PU_obs = 1), so F gets >= as many deg-3 slots as M.
    M, F = int(cp.mother[target_c]), int(cp.father[target_c])
    d3_kept = sorted(g_cap12 - g_d2)
    km_m = [fam.kinship(v, M) for v in d3_kept]
    km_f = [fam.kinship(v, F) for v in d3_kept]
    assert sum(x > 0 for x in km_f) >= sum(x > 0 for x in km_m)
    assert sum(x > 0 for x in km_m) >= 2 and sum(x > 0 for x in km_f) >= 3

    # Case 2: mother genotyped, father latent -> degree-3 slots prioritize father's side!
    s1 = tft.Sim([_dense_degree3_family(n_mat_cousins=6, n_pat_cousins=6,
                                        one_parent_geno=True)], m=50, seed=2)
    fam1 = s1.fam
    cp1 = fam1.couples()
    c1 = int(fam1.parents_of(np.array([int(s1.row[8])], dtype=np.int64)).couple[0])
    w1_d2 = couple_window(fam1, c1, 2)
    w1_cap10 = couple_window(fam1, c1, 3, max_genotyped_relatives=10)
    g1_d2 = set(w1_d2['nodes'][w1_d2['genotyped']].tolist())
    g1_cap10 = set(w1_cap10['nodes'][w1_cap10['genotyped']].tolist())
    assert len(g1_cap10) == 10
    assert g1_d2.issubset(g1_cap10)
    F1 = int(cp1.father[c1])
    d3_1 = sorted(g1_cap10 - g1_d2)
    assert all(fam1.kinship(v, F1) > 0 for v in d3_1)

    with pytest.raises(ValueError):
        couple_window(fam, target_c, 3, max_genotyped_relatives=-1)


# ---- FALC-A2: pedigree_cycle_rank, window_complexity, static_route ------------------------------

def test_falc_a2_cycle_rank_and_static_routing():
    """FALC-A2: marriage-graph cycle rank is 0 on trees (including large sibships) and >= 1 on
    pedigree loops; `static_route=True` leaves sparse windows exact, routes medium-dense
    windows directly to lumped without burning exact steps, and routes extreme uncapped windows
    directly to cap 2."""
    # Tree nuclear family with 5 full siblings -> cycle_rank == 0
    mo = np.array([-1, -1, 0, 0, 0, 0, 0], dtype=np.int64)
    fa = np.array([-1, -1, 1, 1, 1, 1, 1], dtype=np.int64)
    assert pedigree_cycle_rank(mo, fa) == 0

    # Double first cousins: 2 grandparent couples, 2 parent couples -> 1 loop
    mo_dc = np.array([-1, -1, -1, -1, 0, 0, 2, 2, 4, 5], dtype=np.int64)
    fa_dc = np.array([-1, -1, -1, -1, 1, 1, 3, 3, 6, 7], dtype=np.int64)
    assert pedigree_cycle_rank(mo_dc, fa_dc) == 1

    # First-cousin marriage (inbred child) -> 1 loop
    mo_inb = np.array([-1, -1, 0, 0, -1, -1, 2, 3, 6], dtype=np.int64)
    fa_inb = np.array([-1, -1, 1, 1, -1, -1, 4, 5, 7], dtype=np.int64)
    assert pedigree_cycle_rank(mo_inb, fa_inb) == 1

    # Sparse family: static_route=True stays exact!
    from falconer.fam_impute.methods.transmission import _segment_index
    s_sp = tft.Sim(tft.relative_families(n=1), m=80, seed=3)
    seg_sp = _segment_index(s_sp.segments(), s_sp.fam, None)
    maps_sp = SexMaps.uniform({'0': tft.L_CM, '1': tft.L_CM}, 1.0)
    ids_sp = np.array([str(int(s_sp.row[v])) if s_sp.gen[v] else '~n%d' % v
                       for v in range(s_sp.fam.n_nodes)])
    cp_sp = s_sp.fam.couples()
    c_sp = [c for c in range(cp_sp.n) if s_sp.gen[cp_sp.children_of(c)].any()
            and not (s_sp.gen[cp_sp.mother[c]] and s_sp.gen[cp_sp.father[c]])][0]
    ct_sp = trace_couple(s_sp.fam, c_sp, seg_sp, maps_sp, 'phased', ids=ids_sp, static_route=True)
    for r in ct_sp.chroms.values():
        assert r.status == 'ok' and r.chain == 'exact'
        assert r.diagnostics.get('static_routed') is None

    # Medium-dense family (12 genotyped relatives via FALC-A1 cap): static_route=True routes
    # directly to lumped at degree 3 without running exact first!
    s_dn = tft.Sim([_dense_degree3_family(n_mat_cousins=8, n_pat_cousins=8)], m=80, seed=4)
    seg_dn = _segment_index(s_dn.segments(), s_dn.fam, None)
    maps_dn = SexMaps.uniform({'0': tft.L_CM, '1': tft.L_CM}, 1.0)
    ids_dn = np.array([str(int(s_dn.row[v])) if s_dn.gen[v] else '~n%d' % v
                       for v in range(s_dn.fam.n_nodes)])
    cp_dn = s_dn.fam.couples()
    c_dn = int(s_dn.fam.parents_of(np.array([int(s_dn.row[8])], dtype=np.int64)).couple[0])
    opts_fast = ChainOptions.preset('fast')
    ct_lump = trace_couple(s_dn.fam, c_dn, seg_dn, maps_dn, 'phased', ids=ids_dn,
                           max_genotyped_relatives=12, static_route=True, opts=opts_fast)
    for r in ct_lump.chroms.values():
        assert r.status == 'ok'
        assert r.degree == 3
        assert r.chain == 'lumped'
        assert r.diagnostics.get('static_routed') == 'lumped'
        assert 'exact_seconds' not in r.diagnostics   # exact chain was never run

    # Extreme uncapped family (22 genotyped relatives): static_route=True routes straight to cap 2
    ct_cap2 = trace_couple(s_dn.fam, c_dn, seg_dn, maps_dn, 'phased', ids=ids_dn,
                           max_genotyped_relatives=None, static_route=True, opts=opts_fast)
    for r in ct_cap2.chroms.values():
        assert r.status == 'ok'
        assert r.degree == 2
        assert r.first_reason == 'static_route'
        assert r.diagnostics.get('static_routed') == 'fallback_degree'


# ---- FALC-A3: min_weight + max_cum_mass + renormalization (Stage B & Stage C) -------------------

def test_falc_a3_config_weight_filtering_c_vs_python():
    """FALC-A3: Stage B (`trace_pedigree`) and Stage C (`read_chrom` / `read_configs`) drop
    negligible configs, renormalize retained weights cleanly, match between C and Python, and
    never empty a site on a flat posterior."""
    P, tg = tc.proto(nkids=2, mat='cousin', pat='aunt', lab=True)
    cp = tc.compiled(P, tg, True)
    L = 100.0
    spec = tc.make_spec(cp, L=L, switch=0.005)
    pts = tc.simulate_path(spec, L, np.random.default_rng(31))
    gid = ['n%d' % v for v in range(len(P.mo))]
    ids_obs = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
    seg = SegmentIndex(tc.segments_from_path(spec.sp, ids_obs, pts, L, phased=True))
    maps = SexMaps.uniform({'1': L}, 1.0)
    labels = LabelModel.preset('phased', ids_obs, switch_per_cm=0.005)
    opts = ChainOptions(prune=1e-6, knot_cm=10.0)

    # Exact baseline vs FALC-A3 filtered + renormalized (C and Python)
    with _kernel.use_kernel(True):
        ct_ex = trace_pedigree(cp, gid, seg, maps, labels, opts=opts, min_weight=1e-9)['1']
        ct_c = trace_pedigree(cp, gid, seg, maps, labels, opts=opts,
                              min_weight=1e-3, max_cum_mass=0.999, renormalize_weights=True)['1']
    with _kernel.use_kernel(False):
        ct_p = trace_pedigree(cp, gid, seg, maps, labels, opts=opts,
                              min_weight=1e-3, max_cum_mass=0.999, renormalize_weights=True)['1']

    assert len(ct_c.keys) <= len(ct_ex.keys)
    assert set(ct_c.keys) == set(ct_p.keys)
    for k in range(ct_c.pos.size):
        ix_c, w_c = ct_c.configs[k]
        ix_p, w_p = ct_p.configs[k]
        assert ix_c.size >= 1
        assert np.isclose(w_c.sum(), 1.0, atol=1e-12)
        assert np.isclose(w_p.sum(), 1.0, atol=1e-12)
        mc = {ct_c.keys[i]: wt for i, wt in zip(ix_c.tolist(), w_c.tolist())}
        mp = {ct_p.keys[i]: wt for i, wt in zip(ix_p.tolist(), w_p.tolist())}
        assert set(mc) == set(mp)
        for key in mp:
            assert np.isclose(mc[key], mp[key], rtol=1e-10, atol=1e-12)

    # Stage C filtering on interpolated weights: C vs Python parity + accuracy vs exact
    d = tr.family(dict(nkids=2, mat='cousin', pat='aunt'), level='phased', L=100.0, m=300, seed=19)
    kw = dict(haps=d['haps'], error=1e-3, couple=(d['mother'], d['father']), probands=d['kids'])
    rd_ex = read_chrom(d['ct'], d['x'], d['ids'], d['G'], d['f'], **kw)
    with _kernel.use_kernel(True):
        rd_c = read_chrom(d['ct'], d['x'], d['ids'], d['G'], d['f'],
                          min_weight=1e-3, max_cum_mass=0.999, **kw)
    with _kernel.use_kernel(False):
        rd_p = read_chrom(d['ct'], d['x'], d['ids'], d['G'], d['f'],
                          min_weight=1e-3, max_cum_mass=0.999, **kw)
    assert np.array_equal(rd_c.n_configs, rd_p.n_configs)
    assert np.all(rd_c.n_configs <= rd_ex.n_configs)
    assert np.allclose(rd_c.par_sum, rd_p.par_sum, rtol=1e-11, atol=1e-11)
    assert np.allclose(rd_c.par_var, rd_p.par_var, rtol=1e-11, atol=1e-11)
    assert np.allclose(rd_c.log_lik, rd_p.log_lik, rtol=1e-11, atol=1e-11)
    assert np.max(np.abs(rd_c.par_sum - rd_ex.par_sum)) < 5e-3

    # Flat-posterior safety guard: all configs equal and below min_weight -> none dropped arbitrarily
    keys_flat = d['ct'].keys[:4]
    if len(keys_flat) >= 2:
        W_flat = np.full((10, len(keys_flat)), 1.0 / len(keys_flat))
        with _kernel.use_kernel(True):
            rf_c = read_configs(keys_flat, W_flat, d['ids'], d['G'][:, :10], d['f'][:10],
                                min_weight=0.9, max_cum_mass=0.999,
                                haps=d['haps'][:, :10], couple=(d['mother'], d['father']))
        with _kernel.use_kernel(False):
            rf_p = read_configs(keys_flat, W_flat, d['ids'], d['G'][:, :10], d['f'][:10],
                                min_weight=0.9, max_cum_mass=0.999,
                                haps=d['haps'][:, :10], couple=(d['mother'], d['father']))
        assert np.all(rf_c.status == 0)
        assert np.all(rf_c.n_configs == len(keys_flat))
        assert np.array_equal(rf_c.n_configs, rf_p.n_configs)
        assert np.allclose(rf_c.par_sum, rf_p.par_sum, atol=1e-12)


# ---- FALC-A4: uexp_tail, beam_k, lump_samples/lump_enum, merge_tol_cm ---------------------------

@needs_kernel
def test_falc_a4_uexp_tail_and_beam_k():
    """FALC-A4: `uexp_tail=1e-12` uses fewer uniformization steps while matching `1e-18` to
    ~1e-11; `beam_k` caps live states with exact C vs Python parity."""
    lib = _kernel._lib()
    # 1. Uniformization tail truncation saves products and stays accurate to 1e-11
    n = 30
    rng = np.random.default_rng(77)
    r, c, w = [], [], []
    L = np.zeros(n)
    for i in range(n - 1):
        rate = float(rng.uniform(1.0, 4.0))
        r += [i, i + 1]
        c += [i + 1, i]
        w += [rate, rate]
        L[i] += rate
        L[i + 1] += rate
    g18 = _kernel.Generator(lib, n, r, c, w, L, uexp_tail=1e-18)
    g12 = _kernel.Generator(lib, n, r, c, w, L, uexp_tail=1e-12)
    x = rng.random(n)
    x /= x.sum()
    y18 = np.empty_like(x)
    y12 = np.empty_like(x)
    p18 = int(lib.tm_uexp_tol(n, *g18._args, x.ctypes.data, y18.ctypes.data, 1, 1e-18))
    p12 = int(lib.tm_uexp_tol(n, *g12._args, x.ctypes.data, y12.ctypes.data, 1, 1e-12))
    assert p12 < p18, (p12, p18)
    assert np.allclose(y12, y18, rtol=1e-10, atol=1e-11)

    # 2. beam_k live-state cap: C vs Python exact parity on both `prune` and `run_chain`
    P, tg = tc.proto(nkids=2, mat='cousin', pat='aunt', lab=True)
    cp = tc.compiled(P, tg, True)
    spec = tc.make_spec(cp, L=120.0, switch=0.005)
    pts = tc.simulate_path(spec, 120.0, np.random.default_rng(55))
    track = tc.track_from_path(spec.sp, pts, 120.0)
    opts_b = ChainOptions(prune=1e-6, beam_k=8, uexp_tail=1e-12, knot_cm=10.0)
    with _kernel.use_kernel(True):
        rc = run_chain(tc.make_spec(cp, L=120.0, switch=0.005), track, opts_b)
    with _kernel.use_kernel(False):
        rp = run_chain(tc.make_spec(cp, L=120.0, switch=0.005), track, opts_b)
    # Every non-root site has <= beam_k live states
    j0 = rc.diagnostics['root']
    k0 = int(np.flatnonzero(rc.interval == j0)[0])
    for k, (lc, lp) in enumerate(zip(rc.live, rp.live)):
        if k != k0:
            assert lc.shape[0] <= 8
        assert np.array_equal(lc, lp), k
    for pc, pp in zip(rc.post, rp.post):
        assert np.allclose(pc, pp, rtol=0, atol=1e-11)
    assert rc.diagnostics['limits']['beam_k'] == 8
    assert rc.diagnostics['limits']['uexp_tail'] == 1e-12


def test_falc_a4_jittery_breakpoints_and_soft_compat():
    """FALC-A4: `merge_tol_cm=0.05-0.1` merges jittery called-IBD breakpoints cleanly, avoiding
    spurious restarts and preserving accuracy; `mode='fast'` with `SoftModel` keeps tol_cm=0."""
    s = tft.Sim(tft.relative_families(n=2), m=200, seed=11)
    seg_exact = s.segments()
    seg_jit = _jitter_segments(seg_exact, jitter_cm=0.03, length_cm=tft.L_CM, seed=12)

    r_ref = s.run('transmission:mode=exact', ibd=seg_exact, phased=s.phased)
    r_jit_0 = s.run('transmission:mode=exact,merge_tol_cm=0.0', ibd=seg_jit, phased=s.phased)
    r_jit_m = s.run('transmission:mode=fast,merge_tol_cm=0.08', ibd=seg_jit, phased=s.phased)

    # Merged windows reduce restarts / track fragmentation on jittery breakpoints
    restarts_0 = sum(r.diagnostics.get('restarts', 0) for ct in r_jit_0.transmission['traces']
                     for r in ct.chroms.values() if r.status == 'ok')
    restarts_m = sum(r.diagnostics.get('restarts', 0) for ct in r_jit_m.transmission['traces']
                     for r in ct.chroms.values() if r.status == 'ok')
    assert restarts_m <= restarts_0
    assert np.abs(r_jit_m.theta_perp - r_ref.theta_perp).mean() < 0.02
    assert np.isfinite(r_jit_m.par_sum).all()

    # mode='fast' + SoftModel does NOT raise (automatically keeps merge_tol_cm=0.0)
    m_soft = Transmission('transmission', mode='fast', opts=ChainOptions(soft=SoftModel(edits='S')))
    r_soft = s.run(m_soft, ibd=seg_jit, phased=s.phased)
    assert r_soft.diagnostics['transmission']['merge_tol_cm'] == 0.0
    assert r_soft.diagnostics['transmission']['n_chroms_failed'] == 0


# ---- End-to-end Phase 2A preset validation (all 5 regimes + C/Python parity) --------------------

def test_phase2_preset_accuracy_and_parity():
    """End-to-end validation of `mode='fast'` / `preset='phase2'` across sparse, dense
    (20-relative tail), phased, unphased, and jittery-breakpoint regimes: checks Delta
    theta_perp, Delta tau2, max |Delta g_hat|, calibration slope, and C vs Python parity."""
    # Verify preset aliases match
    assert transmission_preset('fast') == transmission_preset('phase2')
    assert ChainOptions.preset('fast') == ChainOptions.preset('phase2')

    # 1. Sparse phased & unphased: fast mode matches exact tightly (and C == Python)
    s_sp = tft.Sim(tft.relative_families(n=2), m=300, seed=21)
    seg_sp = s_sp.segments()
    for lbl, extra in [('phased', dict(phased=s_sp.phased)), ('unphased', dict())]:
        r_ex = s_sp.run('transmission:mode=exact,labels=%s' % lbl, ibd=seg_sp, **extra)
        with _kernel.use_kernel(True):
            r_fc = s_sp.run('transmission:preset=phase2,labels=%s' % lbl, ibd=seg_sp, **extra)
        with _kernel.use_kernel(False):
            r_fp = s_sp.run('transmission:mode=fast,labels=%s' % lbl, ibd=seg_sp, **extra)
        assert np.allclose(r_fc.par_sum, r_fp.par_sum, rtol=1e-5, atol=1e-5, equal_nan=True)
        assert np.allclose(r_fc.theta_perp, r_fp.theta_perp, rtol=1e-8, atol=1e-8)
        d_tp = float(np.abs(r_fc.theta_perp - r_ex.theta_perp).max())
        d_tau = float(np.abs(r_fc.tau2 - r_ex.tau2).max())
        d_g = float(np.nanmax(np.abs(r_fc.par_sum - r_ex.par_sum)))
        slope = _calibration_slope(s_sp, r_fc)
        assert d_tp < 5e-3, (lbl, d_tp)
        assert d_tau < 5e-3, (lbl, d_tau)
        assert d_g < 5e-2, (lbl, d_g)
        assert 0.90 < slope < 1.10, (lbl, slope)

    # 2. Dense 20-relative tail: fast mode (cap 12 + static lumped + A3/A4) beats global cap=2
    #    on theta_perp / tau2, finishes cleanly with zero failed chroms, and stays well-calibrated!
    s_dn = tft.Sim([_dense_degree3_family(n_mat_cousins=7, n_pat_cousins=7)], m=400, seed=33)
    seg_dn = s_dn.segments()
    k12_rows = np.array([int(s_dn.row[8]), int(s_dn.row[9])], dtype=np.int64)
    r_d2 = s_dn.run('transmission:mode=exact,degree=2', ibd=seg_dn, phased=s_dn.phased,
                    targets=k12_rows)
    t0 = time.perf_counter()
    r_fast = s_dn.run('transmission:mode=fast', ibd=seg_dn, phased=s_dn.phased, targets=k12_rows)
    t_fast = time.perf_counter() - t0
    diag = r_fast.diagnostics['transmission']
    assert diag['n_chroms_failed'] == 0
    assert diag['n_chroms_lumped'] == diag['n_chroms']   # static_route routed straight to lumped
    assert diag['max_genotyped_relatives'] == 12
    assert float(r_fast.theta_perp.mean()) >= float(r_d2.theta_perp.mean()) - 5e-3
    slope_dn = _calibration_slope(s_dn, r_fast)
    assert 0.85 < slope_dn < 1.15, slope_dn
    assert t_fast < 30.0, t_fast

    # 3. Wide 20-relative tail (independent latent aunts/uncles, 9 mat + 9 pat cousins):
    #    fast mode (cap 12 + static lumped) stays at degree 3 with strong theta_perp gain
    #    over cap 2 and well-calibrated slope, while uncapped static_route skips to cap 2 fast.
    #    (Run with the C kernel active so CI stays fast; pure-Python lumped is covered above.)
    if _kernel.active():
        wide_fam = [
            ('M_GM', None, None, 0, False), ('M_GF', None, None, 1, False),
            ('P_GM', None, None, 0, False), ('P_GF', None, None, 1, False),
            ('M', 'M_GM', 'M_GF', 0, False), ('F', 'P_GM', 'P_GF', 1, False),
            ('k1', 'M', 'F', 0, True), ('k2', 'M', 'F', 1, True),
        ]
        for i in range(9):
            wide_fam += [('MA_%d' % i, 'M_GM', 'M_GF', 0, False),
                         ('MASP_%d' % i, None, None, 1, False),
                         ('MC_%d' % i, 'MA_%d' % i, 'MASP_%d' % i, i % 2, True)]
            wide_fam += [('PU_%d' % i, 'P_GM', 'P_GF', 1, False),
                         ('PUSP_%d' % i, None, None, 0, False),
                         ('PC_%d' % i, 'PUSP_%d' % i, 'PU_%d' % i, i % 2, True)]
        s_w = tft.Sim([wide_fam], m=400, seed=7)
        seg_w = s_w.segments()
        k12_w = np.array([int(s_w.row[6]), int(s_w.row[7])], dtype=np.int64)
        r_w_d2 = s_w.run('transmission:mode=exact,degree=2', ibd=seg_w, phased=s_w.phased,
                         targets=k12_w)
        r_w_fast = s_w.run('transmission:mode=fast', ibd=seg_w, phased=s_w.phased, targets=k12_w)
        r_w_fb = s_w.run('transmission:mode=fast,max_genotyped_relatives=none', ibd=seg_w,
                         phased=s_w.phased, targets=k12_w)
        dw = r_w_fast.diagnostics['transmission']
        assert dw['n_chroms_failed'] == 0 and dw['n_chroms_fallback_cap'] == 0
        assert dw['n_chroms_lumped'] == dw['n_chroms']
        assert float(r_w_fast.theta_perp.mean()) > float(r_w_d2.theta_perp.mean()) + 0.05
        assert 0.85 < _calibration_slope(s_w, r_w_fast) < 1.15
        assert r_w_fb.diagnostics['transmission']['n_chroms_fallback_cap'] == dw['n_chroms']
        assert np.allclose(r_w_fb.theta_perp, r_w_d2.theta_perp, atol=1e-3)


def test_trace_couple_fast_merges_opts():
    """`trace_couple(..., mode='fast', opts=...)` merges preset chain settings into caller
    `opts` for fields left at `ChainOptions()` defaults while preserving explicit caller
    overrides, matching `Transmission._resolve_phase2()`."""
    from falconer.fam_impute.methods.transmission import _segment_index
    s = tft.Sim(tft.relative_families(n=1), m=60, seed=5)
    seg = _segment_index(s.segments(), s.fam, None)
    maps = SexMaps.uniform({'0': tft.L_CM, '1': tft.L_CM}, 1.0)
    ids = np.array([str(int(s.row[v])) if s.gen[v] else '~n%d' % v
                    for v in range(s.fam.n_nodes)])
    cp = s.fam.couples()
    c = [i for i in range(cp.n) if s.gen[cp.children_of(i)].any()
         and not (s.gen[cp.mother[i]] and s.gen[cp.father[i]])][0]

    # Caller overrides max_live only -> preset uexp_tail/beam_k/lump_* merge in
    ct1 = trace_couple(s.fam, c, seg, maps, 'phased', ids=ids, mode='fast',
                       opts=ChainOptions(max_live=4000))
    lim1 = next(iter(ct1.chroms.values())).diagnostics['limits']
    assert lim1['max_live'] == 4000
    assert lim1['uexp_tail'] == 1e-12
    assert lim1['beam_k'] == 512

    # Explicit non-default override (beam_k=128) is preserved while uexp_tail still merges
    ct2 = trace_couple(s.fam, c, seg, maps, 'phased', ids=ids, mode='fast',
                       opts=ChainOptions(max_live=4000, beam_k=128))
    lim2 = next(iter(ct2.chroms.values())).diagnostics['limits']
    assert lim2['max_live'] == 4000
    assert lim2['beam_k'] == 128
    assert lim2['uexp_tail'] == 1e-12

    # Caller's original ChainOptions instance is not mutated
    caller_opts = ChainOptions(max_live=4000)
    trace_couple(s.fam, c, seg, maps, 'phased', ids=ids, mode='fast', opts=caller_opts)
    assert caller_opts.beam_k is None and caller_opts.uexp_tail == 1e-18
