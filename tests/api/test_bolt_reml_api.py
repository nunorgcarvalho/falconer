#!/usr/bin/env python3
"""Comprehensive exact-equivalence tests for Phase 1D GREML / REML upgrades:

1. Phase 0 exact trap fixes:
   - `mask=` in `falconer.greml.fit` (no `G.subset` copy on missing phenotypes, preserves `share=`)
   - `psd=True` tagging & `grm.build(..., missing='mean')` auto-detection (skips 60-step Lanczos)
   - `G_i Q` caching across traits sharing identical covariates `Q`
   - `choose_solver` thresholds ('direct' <= 12k, 'chol' <= 45k, 'pcg' > 45k or matrix-free)
2. Packed-GRM `PCGSolver` without dense `4n^2` `self.Hb` (`fg_unpack_lincomb_tile` + `fg_lincomb_symv_f`)
3. Exact Matrix-Free BOLT-REML (`BedGRM` + `greml.fit_bed`, K=1 & K=2-3 disjoint SNP partitions,
   float32/float64, missing genotypes, covariates, enrichment, bivariate, disk `.bed` mmap)
4. Exact Deflated Multi-Shift CG (`greml.fit_multishift`, K=1 multi-trait T=15-20 on structured
   cohorts, packed GRMSet & matrix-free BedGRM, exact & approximate `pcs=`, extreme h2 adaptive
   extension, missingness grouping, liability scale, and `fit(..., solver='multishift')`).
"""
import math
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from falconer import geno, grm, greml  # noqa: E402
from falconer._tools import import_tool  # noqa: E402

_CACHE = {}


def _sim_cohort(key='main', n=800, m=2400, seed=42, structured=False, miss_rate=0.01):
    if key in _CACHE:
        return _CACHE[key]
    rng = np.random.default_rng(seed)
    if structured:
        # 3 subpopulations -> large leading GRM eigenvalues (strong test for PC deflation)
        sizes = [n // 3, n // 3, n - 2 * (n // 3)]
        pop = np.repeat([0, 1, 2], sizes)
        f_base = rng.uniform(0.1, 0.5, m)
        f_pop = np.clip(f_base[None, :] + rng.normal(0, 0.08, (3, m)), 0.03, 0.97)
        G = rng.binomial(2, f_pop[pop]).astype(np.float64)
    else:
        f = rng.uniform(0.05, 0.5, m)
        G = rng.binomial(2, f, (n, m)).astype(np.float64)
    if miss_rate > 0:
        G[rng.random((n, m)) < miss_rate] = np.nan
    bed = geno.Bed.from_dosage(G)
    p = np.nanmean(G, axis=0) / 2.0
    v = 2.0 * p * (1.0 - p)
    Z = np.where(np.isnan(G), 2.0 * p, G)
    Z = (Z - 2.0 * p) / np.sqrt(v)
    X = rng.normal(size=(n, 4))
    cls3 = np.arange(m) % 3
    y_k1 = Z @ rng.normal(0, np.sqrt(0.45 / m), m) + 0.3 * X[:, 0] + rng.normal(0, np.sqrt(0.55), n)
    m0, m1, m2 = int((cls3 == 0).sum()), int((cls3 == 1).sum()), int((cls3 == 2).sum())
    y_k3 = (Z[:, cls3 == 0] @ rng.normal(0, np.sqrt(0.20 / m0), m0)
            + Z[:, cls3 == 1] @ rng.normal(0, np.sqrt(0.15 / m1), m1)
            + Z[:, cls3 == 2] @ rng.normal(0, np.sqrt(0.10 / m2), m2)
            + 0.25 * X[:, 1] + rng.normal(0, np.sqrt(0.55), n))
    g1 = grm.build(bed, n_threads=1)
    g3 = grm.build(bed, classes=cls3, n_threads=1)
    d = dict(n=n, m=m, G=G, Z=Z, bed=bed, X=X, cls3=cls3, y_k1=y_k1, y_k3=y_k3, g1=g1, g3=g3)
    _CACHE[key] = d
    return d


# ---------------------------------------------------------------------------------------
# 1. Phase 0 exact trap fixes
# ---------------------------------------------------------------------------------------
def test_choose_solver_thresholds():
    analysis = import_tool('fastgreml', 'analysis')
    assert analysis.choose_solver('auto', 5000, 1) == 'direct'
    assert analysis.choose_solver('auto', 12000, 1) == 'direct'
    assert analysis.choose_solver('auto', 12001, 1) == 'chol'
    assert analysis.choose_solver('auto', 45000, 1) == 'chol'
    assert analysis.choose_solver('auto', 45001, 1) == 'pcg'
    assert analysis.choose_solver('auto', 100000, 1) == 'pcg'
    assert analysis.choose_solver('auto', 25000, 2) == 'pcg'
    assert analysis.choose_solver('auto', 500, 1, matrix_free=True) == 'pcg'
    assert analysis.choose_solver('direct', 100000, 1) == 'direct'


def test_mask_avoids_subset_and_preserves_share():
    d = _sim_cohort()
    g3, X = d['g3'], d['X']
    rng = np.random.default_rng(10)
    y1 = d['y_k3'].copy()
    y2 = d['y_k3'] + rng.normal(0, 0.3, d['n'])
    y1[rng.choice(d['n'], 30, replace=False)] = np.nan
    y2[rng.choice(d['n'], 40, replace=False)] = np.nan

    # Reference via explicit subsetting (mask=False)
    ref1 = greml.fit(g3, y1, X, solver='direct', double=True, mask=False, n_threads=1)
    ref2 = greml.fit(g3, y2, X, solver='direct', double=True, mask=False, n_threads=1)
    assert not ref1.diagnostics['masked']

    # Verify mask=True NEVER calls G.subset and produces identical REML estimates
    orig_subset = g3.subset
    subset_calls = [0]

    def spy_subset(idx):
        subset_calls[0] += 1
        return orig_subset(idx)

    g3.subset = spy_subset
    try:
        m1 = greml.fit(g3, y1, X, solver='direct', double=True, mask=True, n_threads=1)
        assert subset_calls[0] == 0
        assert m1.diagnostics['masked'] is True
        assert m1.n == ref1.n and np.array_equal(m1.individuals, ref1.individuals)
        assert np.allclose(m1.var, ref1.var, rtol=1e-6)
        assert np.allclose(m1.var_se, ref1.var_se, rtol=1e-5)
        assert np.allclose(m1.beta, ref1.beta, rtol=1e-6)
        assert np.allclose(m1.Py, ref1.Py, rtol=1e-5)

        # share= with different missingness automatically masks without subsetting and reuses _base
        p1 = greml.fit(g3, y1, X, solver='pcg', n_probes=60, seed=0, mask=True, n_threads=1)
        p2 = greml.fit(g3, y2, X, solver='pcg', n_probes=60, seed=0, share=p1, n_threads=1)
        assert subset_calls[0] == 0
        assert p2.diagnostics['masked'] is True
        assert p2.model._base is p1.model._base
        assert np.all(np.abs(p2.var - ref2.var) / ref2.var_se < 0.2)

        # Explicit boolean array mask
        keep = np.ones(d['n'], dtype=bool)
        keep[:50] = False
        mb = greml.fit(g3, d['y_k3'], X, solver='direct', double=True, mask=keep, n_threads=1)
        assert subset_calls[0] == 0 and mb.n == d['n'] - 50 and mb.diagnostics['masked'] is True
        ref_b = greml.fit(orig_subset(np.flatnonzero(keep)), d['y_k3'][keep], X[keep],
                          solver='direct', double=True, n_threads=1)
        assert np.allclose(mb.var, ref_b.var, rtol=1e-6)
    finally:
        g3.subset = orig_subset


def test_psd_tagging_skips_lanczos_indefinite_check():
    d = _sim_cohort()
    orig_indef = greml._indefinite
    calls = [0]

    def spy_indef(G, k, *a, **kw):
        calls[0] += 1
        return orig_indef(G, k, *a, **kw)

    greml._indefinite = spy_indef
    try:
        # 1. grm.build(..., missing='mean') is auto-detected PSD -> 0 Lanczos calls
        r_build = greml.fit(d['g3'], d['y_k3'], d['X'], solver='direct', n_threads=1)
        assert calls[0] == 0 and r_build.diagnostics['indefinite_grms'] == []
        assert np.all(np.isfinite(r_build.enrichment[:3]))

        # 2. GRMSet.from_arrays(..., wt=..., psd=True) -> 0 Lanczos calls
        Gs_psd = greml.GRMSet.from_arrays(d['g3'].G, wt=d['g3'].wt, psd=True, n_threads=1)
        r_psd = greml.fit(Gs_psd, d['y_k3'], d['X'], solver='direct', n_threads=1)
        assert calls[0] == 0 and r_psd.diagnostics['indefinite_grms'] == []

        # 3. Untagged GRMSet.from_arrays(..., wt=...) -> runs Lanczos (3 calls)
        Gs_unk = greml.GRMSet.from_arrays(d['g3'].G, wt=d['g3'].wt, n_threads=1)
        r_unk = greml.fit(Gs_unk, d['y_k3'], d['X'], solver='direct', n_threads=1)
        assert calls[0] == 3 and r_unk.diagnostics['indefinite_grms'] == []
        assert np.allclose(r_psd.enrichment[:3], r_unk.enrichment[:3], rtol=1e-12)

        # 4. BedGRM is always PSD -> 0 Lanczos calls
        calls[0] = 0
        r_bed = greml.fit_bed(d['bed'], d['y_k3'], d['X'], classes=d['cls3'], n_probes=50, n_threads=1)
        assert calls[0] == 0 and r_bed.diagnostics['indefinite_grms'] == []
        assert np.all(np.isfinite(r_bed.enrichment[:3]))
    finally:
        greml._indefinite = orig_indef


def test_gq_cache_across_shared_covariates():
    d = _sim_cohort()
    rng = np.random.default_rng(21)
    y1 = d['y_k3']
    y2 = d['y_k3'] + rng.normal(0, 0.4, d['n'])
    X2 = rng.normal(size=(d['n'], 4))

    r1 = greml.fit(d['g3'], y1, d['X'], solver='pcg', n_probes=40, seed=0, n_threads=1)
    assert not r1.model.gq_cache_hit

    # Same covariates Q -> cache hit!
    r2 = greml.fit(d['g3'], y2, d['X'], solver='pcg', n_probes=40, seed=0, share=r1, n_threads=1)
    assert r2.model.gq_cache_hit
    r2_fresh = greml.fit(d['g3'], y2, d['X'], solver='pcg', n_probes=40, seed=0, n_threads=1)
    assert np.allclose(r2.var, r2_fresh.var, rtol=1e-6)
    assert np.allclose(r2.var_se, r2_fresh.var_se, rtol=1e-6)

    # Different covariates -> cache miss and still exact!
    r3 = greml.fit(d['g3'], y2, X2, solver='pcg', n_probes=40, seed=0, share=r1, n_threads=1)
    assert not r3.model.gq_cache_hit
    r3_fresh = greml.fit(d['g3'], y2, X2, solver='pcg', n_probes=40, seed=0, n_threads=1)
    assert np.allclose(r3.var, r3_fresh.var, rtol=1e-6)


# ---------------------------------------------------------------------------------------
# 2. Packed-GRM PCGSolver (no dense self.Hb)
# ---------------------------------------------------------------------------------------
def test_packed_lincomb_matvec_and_no_hb():
    d = _sim_cohort()
    g3 = d['g3']
    n = d['n']
    rng = np.random.default_rng(33)
    coef = np.array([0.25, 0.15, -0.05])
    dadd = rng.uniform(0.3, 0.8, n)
    scale = rng.uniform(0.5, 1.5, n)

    # Build exact dense reference H
    H_plain = np.empty((n, n), dtype=np.float64, order='F')
    g3.lincomb(coef, H_plain, dadd=dadd, full=True)
    H_scaled = np.empty((n, n), dtype=np.float64, order='F')
    g3.lincomb(coef, H_scaled, dadd=dadd, full=True, scale=scale)

    # Test both small b (fg_lincomb_symv_f) and large b (fg_unpack_lincomb_tile + sgemm)
    for b in (1, 3, 4, 5, 25):
        V = rng.standard_normal((n, b)).astype(np.float32)
        Y_plain = g3.lincomb_matvec(coef, V, dadd=dadd)
        assert np.allclose(Y_plain, H_plain @ V, rtol=1e-5, atol=1e-4), f'plain mismatch b={b}'
        Y_sc = g3.lincomb_matvec(coef, V, dadd=dadd, scale=scale)
        assert np.allclose(Y_sc, H_scaled @ V, rtol=1e-5, atol=1e-4), f'scaled mismatch b={b}'

    # Verify fg_symv on multi-vector inputs
    V20 = rng.standard_normal((n, 20))
    G0 = np.empty((n, n), dtype=np.float64, order='F')
    g3.lincomb([1.0, 0.0, 0.0], G0, full=True)
    assert np.allclose(g3.symv(0, V20), G0 @ V20, rtol=1e-5, atol=1e-5)

    # Verify PCGSolver never allocates self.Hb (univariate and bivariate)
    reml_mod = import_tool('fastgreml', 'reml')
    from scipy.linalg import qr
    X1 = np.column_stack([np.ones(n), d['X']])
    Q, _ = qr(X1, mode='economic')
    ys1 = ((d['y_k3'] - d['y_k3'].mean()) / d['y_k3'].std())[:, None]
    m1 = reml_mod.Model(g3, ys1, Q, n_probes=60, seed=0, solver='pcg', log=lambda *a: None)
    th0 = m1.he_init()
    m1.fit(th0, max_iter=15, tol=0.01)
    assert m1.solver.Hb is None

    ys2 = np.column_stack([
        (d['y_k3'] - d['y_k3'].mean()) / d['y_k3'].std(),
        (d['y_k1'] - d['y_k1'].mean()) / d['y_k1'].std(),
    ])
    m2 = reml_mod.Model(g3, ys2, Q, n_probes=60, seed=0, solver='pcg', log=lambda *a: None)
    m2.fit(m2.he_init(), max_iter=15, tol=0.01)
    assert m2.solver.Hb is None


# ---------------------------------------------------------------------------------------
# 3. Exact Matrix-Free BOLT-REML (BedGRM + fit_bed)
# ---------------------------------------------------------------------------------------
def test_bolt_reml_k1_and_k3_exact_equivalence():
    d = _sim_cohort()
    # K = 1
    ref1 = greml.fit(d['g1'], d['y_k1'], d['X'], solver='direct', double=True, n_threads=1)
    for prec in ('float32', 'float64'):
        r = greml.fit_bed(d['bed'], d['y_k1'], d['X'], precision=prec, n_probes=100, seed=0, n_threads=1)
        assert r.converged and r.solver == 'pcg'
        dz = np.abs(r.var - ref1.var) / ref1.var_se
        assert np.all(dz < 3.5 * r.mc_rel + 0.02), (prec, dz, r.mc_rel)
        assert np.max(np.abs(r.var_se / ref1.var_se - 1.0)) < 0.05
        assert np.max(np.abs(r.beta - ref1.beta) / ref1.beta_se) < 0.05

    # K = 3 disjoint SNP partitions (array labels AND dict of boolean masks)
    ref3 = greml.fit(d['g3'], d['y_k3'], d['X'], solver='direct', double=True, n_threads=1)
    cls_dict = {'p0': d['cls3'] == 0, 'p1': d['cls3'] == 1, 'p2': d['cls3'] == 2}
    r3_lbl = greml.fit_bed(d['bed'], d['y_k3'], d['X'], classes=d['cls3'], precision='float32',
                           n_probes=100, seed=0, n_threads=1)
    r3_dic = greml.fit_bed(d['bed'], d['y_k3'], d['X'], classes=cls_dict, precision='float64',
                           n_probes=100, seed=0, n_threads=1)
    assert r3_lbl.converged and r3_dic.converged
    assert r3_dic.components == ['p0', 'p1', 'p2']
    dz3 = np.abs(r3_lbl.var - ref3.var) / ref3.var_se
    assert np.all(dz3 < 3.5 * r3_lbl.mc_rel + 0.03), (dz3, r3_lbl.mc_rel)
    assert np.max(np.abs(r3_lbl.var - r3_dic.var) / ref3.var_se) < 1e-4
    assert np.max(np.abs(r3_lbl.h2 - ref3.h2) / ref3.h2_se) < 0.15
    assert np.all(np.isfinite(r3_lbl.enrichment[:3]))
    assert np.max(np.abs(r3_lbl.enrichment[:3] - ref3.enrichment[:3]) / ref3.enrichment_se[:3]) < 0.15


def test_bolt_reml_bivariate_mmap_alpha_and_mask():
    d = _sim_cohort()
    # Bivariate matrix-free BOLT-REML (T = 2, K = 1)
    Y2 = np.column_stack([d['y_k1'], 0.6 * d['y_k1'] + 0.8 * d['y_k3']])
    ref_biv = greml.fit(d['g1'], Y2, d['X'], solver='direct', double=True, n_threads=1)
    r_biv = greml.fit_bed(d['bed'], Y2, d['X'], n_probes=100, seed=0, n_threads=1)
    assert r_biv.converged
    dz = np.abs(r_biv.var - ref_biv.var) / ref_biv.var_se
    assert np.all(dz < 0.25), dz
    assert abs(r_biv.rg[0, 1, 0] - ref_biv.rg[0, 1, 0]) < 0.25 * ref_biv.rg_se[0, 1, 0]

    # Non-default alpha (-0.25) and subset rows
    rows = np.arange(0, d['n'], 2)
    g_alpha = grm.build(d['bed'], alpha=-0.25, rows=rows, n_threads=1)
    b_alpha = greml.BedGRM(d['bed'], alpha=-0.25, rows=rows, precision='float64', n_threads=1)
    assert np.allclose(b_alpha.diag(0), g_alpha.diag(0), rtol=1e-5)
    v = np.random.default_rng(5).standard_normal((len(rows), 6))
    assert np.allclose(b_alpha.symv(0, v), g_alpha.symv(0, v), rtol=1e-5, atol=1e-5)

    # Disk PLINK .bed/.bim/.fam (memory-mapped) + missing phenotypes + share=
    work = tempfile.mkdtemp(prefix='bolt_reml_bed_')
    try:
        pfx = os.path.join(work, 'sim')
        with open(pfx + '.bed', 'wb') as o:
            o.write(b'\x6c\x1b\x01' + d['bed'].packed.tobytes())
        d['bed'].bim.to_csv(pfx + '.bim', sep='\t', header=False, index=False)
        d['bed'].fam.to_csv(pfx + '.fam', sep=' ', header=False, index=False)
        bg = greml.BedGRM(pfx, precision='float32', n_threads=1)
        ym = d['y_k1'].copy()
        ym[:25] = np.nan
        r_m1 = greml.fit(bg, ym, d['X'], mask=True, n_probes=60, seed=0, n_threads=1)
        ym2 = d['y_k3'].copy()
        ym2[25:55] = np.nan
        r_m2 = greml.fit(bg, ym2, d['X'], share=r_m1, n_probes=60, seed=0, n_threads=1)
        assert r_m1.diagnostics['masked'] and r_m2.diagnostics['masked']
        assert r_m2.model._base is r_m1.model._base
        ref_m2 = greml.fit(d['g1'], ym2, d['X'], solver='direct', double=True, n_threads=1)
        assert abs(r_m2.h2[0] - ref_m2.h2[0]) < 0.2 * ref_m2.h2_se[0]
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------------------
# 4. Exact Deflated Multi-Shift CG for K = 1 Multi-Trait REML
# ---------------------------------------------------------------------------------------
def test_multishift_multitrait_structured_cohort():
    d = _sim_cohort(key='struct', n=800, m=2000, seed=123, structured=True, miss_rate=0.01)
    rng = np.random.default_rng(99)
    T = 15
    true_h2 = np.linspace(0.15, 0.80, T)
    Y = np.column_stack([
        d['Z'] @ rng.normal(0, np.sqrt(h / d['m']), d['m'])
        + 0.3 * d['X'][:, 0] + rng.normal(0, np.sqrt(1.0 - h), d['n'])
        for h in true_h2
    ])
    refs = [greml.fit(d['g1'], Y[:, j], d['X'], solver='direct', double=True, n_threads=1) for j in range(T)]

    # Packed GRMSet
    ms_grm = greml.fit_multishift(d['g1'], Y, d['X'], n_pcs=15, n_probes=100, seed=0, n_threads=1)
    # Matrix-free BedGRM (float32 and float64)
    bg32 = greml.BedGRM(d['bed'], precision='float32', n_threads=1)
    bg64 = greml.BedGRM(d['bed'], precision='float64', n_threads=1)
    ms_b32 = greml.fit_multishift(bg32, Y, d['X'], n_pcs=15, n_probes=100, seed=0, n_threads=1)
    ms_b64 = greml.fit_multishift(bg64, Y, d['X'], n_pcs=15, n_probes=100, seed=0, n_threads=1)

    assert len(ms_grm) == T and len(ms_b32) == T and len(ms_b64) == T
    for label, res_list in (('grm', ms_grm), ('bed32', ms_b32), ('bed64', ms_b64)):
        for j in range(T):
            r, ref = res_list[j], refs[j]
            assert r.converged and r.solver == 'multishift'
            assert r.diagnostics['shared_traits'] == T and r.diagnostics['n_pcs'] == 15
            dz = np.abs(r.var - ref.var) / ref.var_se
            assert np.all(dz < 3.5 * r.mc_rel + 0.03), (label, j, dz, r.mc_rel)
            assert abs(r.h2[0] - ref.h2[0]) < 0.12 * ref.h2_se[0], (label, j, r.h2[0], ref.h2[0])
            assert abs(r.h2_se[0] / ref.h2_se[0] - 1.0) < 0.03, (label, j, r.h2_se[0], ref.h2_se[0])
            assert np.max(np.abs(r.beta - ref.beta) / ref.beta_se) < 0.03
            assert np.max(np.abs(r.Py - ref.Py)) < 0.05 * np.max(np.abs(ref.Py))
    # float32 and float64 BedGRM multi-shift agree tightly
    for j in range(T):
        assert abs(ms_b32[j].h2[0] - ms_b64[j].h2[0]) < 1e-4


def test_multishift_pcs_exact_and_approx_plus_extreme_h2_and_missing():
    d = _sim_cohort(key='struct', n=800, m=2000, seed=123, structured=True, miss_rate=0.01)
    n = d['n']
    rng = np.random.default_rng(77)

    # 1. User-supplied exact eigenvectors vs deliberately approximate random U_s (E != 0!)
    G_dense = np.empty((n, n), dtype=np.float64, order='F')
    d['g1'].lincomb([1.0], G_dense, full=True)
    evals, evecs = np.linalg.eigh(G_dense)
    U_exact = evecs[:, -12:]
    U_approx = rng.standard_normal((n, 12))          # completely non-eigenvector basis!

    y = d['y_k1']
    ref = greml.fit(d['g1'], y, d['X'], solver='direct', double=True, n_threads=1)
    r_ex = greml.fit_multishift(d['g1'], y, d['X'], pcs=(U_exact, evals[-12:]), n_probes=100, seed=0, n_threads=1)
    r_ap = greml.fit_multishift(d['g1'], y, d['X'], pcs=U_approx, n_probes=100, seed=0, n_threads=1)
    r_fit = greml.fit(d['g1'], y, d['X'], solver='multishift', n_probes=100, seed=0, n_threads=1)
    for lab, r in (('exact_pcs', r_ex), ('approx_pcs', r_ap), ('fit_dispatch', r_fit)):
        assert isinstance(r, greml.GremlResult) and r.converged
        assert abs(r.h2[0] - ref.h2[0]) < 0.15 * ref.h2_se[0], (lab, r.h2[0], ref.h2[0])
        assert abs(r.h2_se[0] / ref.h2_se[0] - 1.0) < 0.03, (lab, r.h2_se[0], ref.h2_se[0])

    # 2. Extreme high h2 (~0.97 -> lam ~ 0.03 < default lam_min=0.05) triggers adaptive Krylov extension
    y_hi = d['Z'] @ rng.normal(0, np.sqrt(0.97 / d['m']), d['m']) + rng.normal(0, np.sqrt(0.03), n)
    ref_hi = greml.fit(d['g1'], y_hi, d['X'], solver='direct', double=True, n_threads=1)
    r_hi = greml.fit_multishift(d['g1'], y_hi, d['X'], n_pcs=15, lam_min=0.10, n_probes=100, seed=0, n_threads=1)
    assert r_hi.converged
    assert abs(r_hi.h2[0] - ref_hi.h2[0]) < 0.2 * ref_hi.h2_se[0], (r_hi.h2[0], ref_hi.h2[0])

    # 3. Missingness grouping + liability-scale prevalence
    y_bin = (y > np.quantile(y, 0.7)).astype(float)
    Y_miss = np.column_stack([y.copy(), y_bin.copy(), (y + rng.normal(0, 0.5, n))])
    Y_miss[:20, 0] = np.nan
    Y_miss[:20, 2] = np.nan        # traits 0 and 2 share the same mask -> 1 Krylov group!
    res_m = greml.fit_multishift(d['bed'], Y_miss, d['X'], prevalence=[None, 0.1, None],
                                 n_pcs=10, n_probes=60, seed=0, n_threads=1)
    assert res_m[0].n == n - 20 and res_m[2].n == n - 20 and res_m[1].n == n
    assert res_m[0].diagnostics['shared_traits'] == 2 and res_m[1].diagnostics['shared_traits'] == 1
    assert math.isfinite(res_m[1].h2_liab[0, 1]) and res_m[0].h2_liab is None


if __name__ == '__main__':
    import time
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        t0 = time.time()
        fn()
        print('%-52s ok  (%.1f s)' % (name, time.time() - t0))
    print('\n%d / %d passed' % (len(tests), len(tests)))
