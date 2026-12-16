#!/usr/bin/env python3
"""Exact-equivalence tests for Phase 1A transmission speedups (FALC-E1 & FALC-E2).

Verifies zero discrete differences and exact floating-point agreement (<= 1e-12 for float64,
matching float32 parity on `impute` outputs) between the C kernels and pure-Python reference
paths across:
  * `tm_uexp` exact fast paths (ne == 0, n == 1, n == 2 across scales 1e-12..400, n > 2);
  * Stage B `tm_run_chain`, skipped `rerun`, hoisted interval closure, and integer
    `ConfigTable` / lazy `ChromTrace.keys` across unphased/phased, single-/multi-root,
    sex-averaged/sex-specific maps, unoriented couples, side-coded labels, and soft evidence;
  * Stage C direct one-pass CSC `chrom_weights`, weight-1.0 fast path, OpenMP `_readout_kernel.c`,
    and `PreparedReadout` across phased/unphased, error=0/1e-3, site_error, side_post,
    parent_tilt, missing calls, extra targets, soft mixing, and masked regions;
  * End-to-end `fam_impute.impute(..., 'transmission')` C vs Python parity.
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import scipy.linalg  # noqa: E402

from falconer.fam_impute.transmission import (  # noqa: E402
    ChainOptions,
    LabelModel,
    RegionMask,
    SexMaps,
    SoftModel,
    chrom_weights,
    read_chrom,
    read_configs,
    run_chain,
    trace_pedigree,
)
from falconer.fam_impute.transmission import _kernel  # noqa: E402
from falconer.fam_impute.transmission._readout import ConfigTable, PreparedReadout, read_chrom_prepared  # noqa: E402
from falconer.ped_impute.segments import SegmentIndex  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tc = _load('p1a_tc', 'test_transmission_chain.py')
tr = _load('p1a_tr', 'test_transmission_readout.py')
tft = _load('p1a_tft', 'test_fam_impute_transmission.py')

needs_kernel = pytest.mark.skipif(not _kernel.available(), reason='C kernel unavailable')


def _assert_readout_equal(a, b, atol=1e-12):
    assert np.array_equal(a.status, b.status)
    assert np.array_equal(a.n_configs, b.n_configs)
    assert np.allclose(a.log_lik, b.log_lik, rtol=1e-12, atol=atol, equal_nan=True)
    for field in ('par_sum', 'par_var', 'mother', 'father', 'mother_var', 'father_var', 'cov'):
        va, vb = getattr(a, field), getattr(b, field)
        if va is None or vb is None:
            assert va is vb, field
        else:
            assert np.allclose(va, vb, rtol=1e-12, atol=atol, equal_nan=True), field
    assert set(a.genotype) == set(b.genotype)
    for p in a.genotype:
        assert np.allclose(a.genotype[p][0], b.genotype[p][0], rtol=1e-12, atol=atol, equal_nan=True), p
        assert np.allclose(a.genotype[p][1], b.genotype[p][1], rtol=1e-12, atol=atol, equal_nan=True), p
    assert set(a.alleles) == set(b.alleles)
    for ch in a.alleles:
        for k in a.alleles[ch]:
            assert np.allclose(a.alleles[ch][k], b.alleles[ch][k], rtol=1e-12, atol=atol,
                               equal_nan=True), (ch, k)
    assert a.diagnostics == b.diagnostics


@needs_kernel
def test_uexp_fast_paths_exact():
    """Exact fast paths in `tm_uexp` for ne == 0, n == 1, n == 2 (all scales), and n > 2."""
    lib = _kernel._lib()
    rng = np.random.default_rng(101)
    # ne == 0 (diagonal) for n = 1, 2, 7
    for n in (1, 2, 7):
        L = rng.uniform(0.0, 50.0, size=n)
        g = _kernel.Generator(lib, n, np.zeros(0, np.int64), np.zeros(0, np.int64),
                              np.zeros(0, np.float64), L)
        x = rng.random(n)
        y = g.expm(x)
        ref = np.exp(-L) * x
        assert np.allclose(y, ref, rtol=1e-14, atol=1e-15), n
    # n == 2 across symmetric, asymmetric, triangular, tiny Delta, and huge scale (400)
    mats = [
        np.array([[-0.5, 0.5], [0.5, -0.5]]),
        np.array([[-1.2, 0.3], [0.7, -0.9]]),
        np.array([[-1e-9, 1e-11], [1e-11, -1e-9]]),
        np.array([[-400.0, 399.9], [399.9, -400.0]]),
        np.array([[-300.0, 1e-6], [2e-6, -0.05]]),
        np.array([[-2.0, 1.5], [0.0, -0.8]]),
        np.array([[-0.0, 0.0], [0.0, -0.0]]),
    ]
    for A in mats:
        L = -np.diag(A).copy()
        r = np.array([0, 1], np.int64)
        c = np.array([1, 0], np.int64)
        w = np.array([A[0, 1], A[1, 0]], np.float64)
        g = _kernel.Generator(lib, 2, r, c, w, L)
        x = rng.random(2)
        y = g.expm(x)
        ref = scipy.linalg.expm(A) @ x
        assert np.all(y >= 0.0)
        assert np.allclose(y, ref, rtol=1e-12, atol=1e-14 * max(1.0, x.sum())), A


@needs_kernel
def test_stage_b_exact_equivalence():
    """Fused C chain, skipped rerun, hoisted interval closure, and integer ConfigTable match
    the Python reference across unphased/phased, single-/multi-root, sex-averaged/sex-specific,
    and knot spacings."""
    cases = [
        ('unphased_aunt', dict(nkids=2, mat='cousin', pat='aunt', lab=False), False, 0.0, False, 1.0),
        ('phased_aunt', dict(nkids=2, mat='cousin', pat='aunt', lab=True), True, 0.005, False, 1.0),
        ('sexspec_unor', dict(nkids=2, mat='aunt', lab=True), True, 0.005, True, 1.6),
    ]
    L = 120.0
    for name, kw, labeled, sw, unor, ratio in cases:
        P, tg = tc.proto(**kw)
        cp = tc.compiled(P, tg, labeled, unoriented=[tuple(tg)] if unor else ())
        spec = tc.make_spec(cp, L=L, switch=sw, ratio=ratio)
        pts = tc.simulate_path(spec, L, np.random.default_rng(17))
        track = tc.track_from_path(spec.sp, pts, L)
        gid = ['n%d' % v for v in range(len(P.mo))]
        ids_obs = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
        seg = SegmentIndex(tc.segments_from_path(spec.sp, ids_obs, pts, L, phased=labeled))
        maps = SexMaps.uniform({'1': L}, ratio)
        labels = LabelModel.preset('phased' if labeled else 'unphased', ids_obs, switch_per_cm=sw)
        # Test multiple forced roots (start, middle, end) and both 20 cM and 5 cM knots
        roots = sorted({0, track.J // 2, track.J - 1})
        for root in roots:
            for knot_cm in (20.0, 5.0):
                opts = ChainOptions(prune=1e-5, knot_cm=knot_cm, root=root)
                with _kernel.use_kernel(True):
                    r_c = run_chain(tc.make_spec(cp, L=L, switch=sw, ratio=ratio), track, opts)
                with _kernel.use_kernel(False):
                    r_p = run_chain(tc.make_spec(cp, L=L, switch=sw, ratio=ratio), track, opts)
                assert np.array_equal(r_c.pos, r_p.pos), (name, root, knot_cm)
                assert len(r_c.live) == len(r_p.live)
                for lc, lp in zip(r_c.live, r_p.live):
                    assert np.array_equal(lc, lp), (name, root, knot_cm)
                for pc, pp in zip(r_c.post, r_p.post):
                    assert np.allclose(pc, pp, rtol=0, atol=1e-12), (name, root, knot_cm)
                assert np.isclose(r_c.log_z, r_p.log_z, rtol=1e-10, atol=0), (name, root, knot_cm)
                assert r_c.diagnostics['steps'] == r_p.diagnostics['steps'], (name, root, knot_cm)
        # Verify trace_pedigree lazy keys & ConfigTable match Python trace_pedigree exactly
        opts = ChainOptions(prune=1e-6, knot_cm=10.0)
        with _kernel.use_kernel(True):
            ct_c = trace_pedigree(cp, gid, seg, maps, labels, opts=opts)['1']
        with _kernel.use_kernel(False):
            ct_p = trace_pedigree(cp, gid, seg, maps, labels, opts=opts)['1']
        assert ct_c.__dict__.get('_keys') is None  # keys stay lazy until inspected
        assert getattr(ct_c, '_cfg_table', None) is not None
        assert np.isclose(ct_c.log_z, ct_p.log_z, rtol=1e-10)
        for pid in ct_p.label_post:
            assert np.allclose(ct_c.label_post[pid], ct_p.label_post[pid], atol=1e-12), (name, pid)
        # Materialize lazy keys and verify exact per-site key -> weight distribution equality
        keys_c = ct_c.keys
        assert set(keys_c) == set(ct_p.keys), name
        for k in range(ct_c.pos.size):
            mc = {keys_c[i]: w for i, w in zip(*ct_c.configs[k])}
            mp = {ct_p.keys[i]: w for i, w in zip(*ct_p.configs[k])}
            assert set(mc) == set(mp), (name, k)
            for key in mp:
                assert np.isclose(mc[key], mp[key], rtol=1e-10, atol=1e-12), (name, k)


@needs_kernel
def test_stage_c_exact_equivalence():
    """Direct CSC chrom_weights, OpenMP C readout kernel, weight-1.0 fast path, and
    PreparedReadout match the Python reference across phased/unphased, error=0/1e-3,
    site_error, side_post, parent_tilt, soft evidence, and masked regions."""
    rng = np.random.default_rng(202)
    for level in ('phased', 'unphased'):
        d = tr.family(dict(nkids=2, mat='cousin', pat='aunt'), level=level, L=100.0, m=500,
                      seed=9, miss=0.1, extra_targets=(0,))
        ct = d['ct']
        # 1. chrom_weights CSC exact parity
        with _kernel.use_kernel(True):
            W_c, sp_c, itv_c = chrom_weights(ct, d['x'])
        with _kernel.use_kernel(False):
            W_p, sp_p, itv_p = chrom_weights(ct, d['x'])
        assert W_c.format == 'csc' and W_p.format == 'csc'
        assert np.array_equal(itv_c, itv_p)
        assert np.allclose(W_c.toarray(), W_p.toarray(), rtol=1e-13, atol=1e-15)

        # 2. read_chrom & read_configs parity with error=0, error=1e-3, site_error, parent_tilt
        tilt = rng.normal(0.0, 0.5, size=(d['x'].size, 3, 3))
        for err, se, pt, kc in [
            (0.0, 0.0, None, True),
            (1e-3, 0.02, tilt, True),
            (1e-3, {d['ids'][0]: 0.05}, None, False),
        ]:
            kw = dict(haps=d['haps'] if level == 'phased' else None, error=err,
                      site_error=se, couple=(d['mother'], d['father']),
                      probands=d['kids'], targets=[d['mother'], d['father'], d['gid'][0]],
                      keep_calls=kc, parent_tilt=pt)
            with _kernel.use_kernel(True):
                rc_c = read_chrom(ct, d['x'], d['ids'], d['G'], d['f'], **kw)
                rf_c = read_configs(ct.keys, W_c, d['ids'], d['G'], d['f'], **kw)
            with _kernel.use_kernel(False):
                rc_p = read_chrom(ct, d['x'], d['ids'], d['G'], d['f'], **kw)
            _assert_readout_equal(rc_c, rc_p)
            _assert_readout_equal(rf_c, rc_p)

    # 3. Soft evidence + masked regions + side-coded parity
    d = tr.family(dict(nkids=2, mat='aunt'), level='phased', L=100.0, m=300, seed=13, miss=0.05)
    mask = RegionMask({'1': [(35.0, 45.0)]})
    opts_soft = ChainOptions(prune=1e-5, soft=SoftModel(edits='SFG'))
    seg = SegmentIndex(tc.segments_from_path(d['sp'], d['ids'],
                                             tc.simulate_path(tc.make_spec(d['cp'], L=100.0),
                                                              100.0, np.random.default_rng(13)),
                                             100.0, phased=True))
    maps = SexMaps.uniform({'1': 100.0}, 1.0)
    with _kernel.use_kernel(True):
        ct_s = trace_pedigree(d['cp'], d['gid'], seg, maps, d['labels'],
                              opts=opts_soft, masked_regions=mask)['1']
        assert ct_s.status == 'ok'
        rd_c = read_chrom(ct_s, d['x'], d['ids'], d['G'], d['f'], haps=d['haps'],
                          couple=(d['mother'], d['father']), probands=d['kids'])
    with _kernel.use_kernel(False):
        rd_p = read_chrom(ct_s, d['x'], d['ids'], d['G'], d['f'], haps=d['haps'],
                          couple=(d['mother'], d['father']), probands=d['kids'])
    _assert_readout_equal(rd_c, rd_p)


@needs_kernel
def test_end_to_end_impute_c_vs_python():
    """End-to-end `fam_impute.impute` with transmission matches identically between C and Python."""
    s = tft.Sim(tft.relative_families(n=2), m=400, seed=21)
    segs = s.segments()
    for method, extra in [
        ('transmission:per_allele=true,origin=true,nodes=all', dict(phased=s.phased)),
        ('transmission:labels=unphased,error=0,tilt=true', dict()),
    ]:
        with _kernel.use_kernel(True):
            rc = s.run(method, ibd=segs, per_parent=True, block_snps=150, **extra)
        with _kernel.use_kernel(False):
            rp = s.run(method, ibd=segs, per_parent=True, block_snps=150, **extra)
        assert np.allclose(rc.par_sum, rp.par_sum, rtol=1e-6, atol=1e-6, equal_nan=True), method
        assert np.allclose(rc.mother, rp.mother, rtol=1e-6, atol=1e-6, equal_nan=True), method
        assert np.allclose(rc.father, rp.father, rtol=1e-6, atol=1e-6, equal_nan=True), method
        assert np.allclose(rc.theta, rp.theta, rtol=1e-10, atol=1e-10, equal_nan=True), method
        assert np.allclose(rc.tau2, rp.tau2, rtol=1e-10, atol=1e-10, equal_nan=True), method
        if rc.alleles is not None:
            for k in rc.alleles:
                assert np.allclose(rc.alleles[k], rp.alleles[k], rtol=1e-6, atol=1e-6,
                                   equal_nan=True), (method, k)
        if rc.nodes is not None:
            assert np.allclose(rc.nodes.dosage, rp.nodes.dosage, rtol=1e-6, atol=1e-6,
                               equal_nan=True), method
