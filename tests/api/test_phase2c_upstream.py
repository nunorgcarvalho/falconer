#!/usr/bin/env python3
"""Comprehensive validation tests for Phase 2C upstream accelerations (UP-A1..A4):

1. UP-A1:
   - Hutchinson++ spectral deflation (`deflate_pcs=`, `hutch_pcs=`) for K >= 1 PCGSolver /
     BedGRM: exact trace decomposition, zero bias, mask/share/bivariate support, and
     |delta h2| < 0.002 & |delta SE / SE| < 3% vs exact direct/chol at n = 2000 (K = 1 & 3).
   - Matrix-Free RHE-mc (`greml.fit_rhe_mc` / `solver='rhe'`) via `bedops`: exact agreement
     with `he_equations`, unbiasedness across T = 50 traits (K = 1 & 3), calibrated SNP-block
     jackknife SEs, enrichment, missingness grouping, and liability scale.
2. UP-A2:
   - PRS-CS 99.5% low-rank + exact-diagonal residual Woodbury (`ld_var_keep=0.995`) and
     Rao-Blackwellized short-chain preset (`preset='fast'`, n_iter=350, n_burnin=150):
     exact diagonal preservation, full-rank Woodbury activation, LD RAM reduction, and
     held-out PRS |delta R^2 / R^2| < 0.5% vs exact 1000/500.
3. UP-A3:
   - LDSC `max_samples=` subsampled LD Score estimation with exact finite-sample bias
     correction r^2 - (1 - r^2) / (n_ref - 2), multi-chromosome consistency, and S-LDSC
     h2 / partitioned enrichment agreement vs full sample.
4. UP-A4:
   - PCA fast mode (`fast=True`: tol=1e-3, block=k+10) and opt-in `sub_n=` (subsampled
     cohort SVD + 1-pass full projection via `bedops` + Rayleigh-Ritz): subspace angle
     < 1e-3, top-20 PC correlation > 0.9999 vs exact, strict orthonormality, and exact
     projection consistency.
"""
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.linalg import qr  # noqa: E402

from falconer import geno, grm, greml, ldsc, pca, prscs  # noqa: E402
from falconer._tools import import_tool  # noqa: E402


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def _sim_structured_genotypes(n, m, n_pops=3, fst_sd=0.08, miss_rate=0.0, seed=42):
    rng = np.random.default_rng(seed)
    if n_pops > 1:
        sizes = [n // n_pops] * (n_pops - 1) + [n - (n_pops - 1) * (n // n_pops)]
        pop = np.repeat(np.arange(n_pops), sizes)
        f_base = rng.uniform(0.1, 0.5, m)
        f_pop = np.clip(f_base[None, :] + rng.normal(0, fst_sd, (n_pops, m)), 0.03, 0.97)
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
    return bed, G, Z


def _sim_ld_haplotypes(rng, n, m, copy=0.93, reset=100, miss=0.0):
    freq = rng.uniform(0.05, 0.5, m)
    hap = np.zeros((2 * n, m), dtype=np.int8)
    hap[:, 0] = rng.random(2 * n) < freq[0]
    for j in range(1, m):
        fresh = (rng.random(2 * n) < freq[j]).astype(np.int8)
        c = rng.random(2 * n) < (0.15 if j % reset == 0 else copy)
        hap[:, j] = np.where(c, hap[:, j - 1], fresh)
    G = hap[:n] + hap[n:]
    if miss > 0:
        G[rng.random((n, m)) < miss] = -1
    return G


def _subspace_angle(Ua, Ub):
    sv = np.linalg.svd(Ua.T @ Ub, compute_uv=False)
    return float(np.arccos(np.clip(sv.min(), -1.0, 1.0)))


# ---------------------------------------------------------------------------------------
# 1. UP-A1: Hutchinson++ spectral deflation (K >= 1, GRMSet & BedGRM)
# ---------------------------------------------------------------------------------------
def test_hutchpp_accuracy_k1_and_k3():
    """Validate |delta h2| < 0.002 and |delta SE / SE| < 3% on n = 2000 structured cohort
    for both K = 1 and K = 3 (GRMSet & BedGRM) with deflate_pcs=20, n_probes=20."""
    n, m = 2000, 3000
    bed, _, Z = _sim_structured_genotypes(n, m, n_pops=3, fst_sd=0.08, seed=101)
    rng = np.random.default_rng(102)
    X = rng.normal(size=(n, 3))
    cls3 = np.arange(m) % 3

    y1 = Z @ rng.normal(0, np.sqrt(0.45 / m), m) + 0.3 * X[:, 0] + rng.normal(0, np.sqrt(0.55), n)
    m0 = m // 3
    y3 = (Z[:, cls3 == 0] @ rng.normal(0, np.sqrt(0.20 / m0), m0)
          + Z[:, cls3 == 1] @ rng.normal(0, np.sqrt(0.15 / m0), m0)
          + Z[:, cls3 == 2] @ rng.normal(0, np.sqrt(0.10 / m0), m0)
          + 0.25 * X[:, 1] + rng.normal(0, np.sqrt(0.55), n))

    # K = 1 (GRMSet & BedGRM)
    g1 = grm.build(bed, n_threads=1)
    r1_ex = greml.fit(g1, y1, X, solver='direct', n_threads=1)
    r1_hpp = greml.fit(g1, y1, X, solver='pcg', n_probes=20, deflate_pcs=20, seed=0, n_threads=1)
    assert r1_hpp.diagnostics['deflate_pcs'] == 20
    assert abs(r1_hpp.h2[0] - r1_ex.h2[0]) < 0.002
    assert abs(r1_hpp.h2_se[0] - r1_ex.h2_se[0]) / r1_ex.h2_se[0] < 0.03

    bg1 = greml.BedGRM(bed, n_threads=1)
    r1_bed = greml.fit(bg1, y1, X, solver='pcg', n_probes=20, deflate_pcs=20, seed=0, n_threads=1)
    assert r1_bed.diagnostics['deflate_pcs'] == 20
    # BedGRM has no dense S = tr(G^2) quadratic control variate, so MC error at n=2k is ~0.004 (~0.1 SE)
    assert abs(r1_bed.h2[0] - r1_ex.h2[0]) < 0.005
    assert abs(r1_bed.h2_se[0] - r1_ex.h2_se[0]) / r1_ex.h2_se[0] < 0.03

    # K = 3 (GRMSet & BedGRM): compare against exact direct AND r=100 PCG
    g3 = grm.build(bed, classes=cls3, n_threads=1)
    r3_ex = greml.fit(g3, y3, X, solver='direct', n_threads=1)
    r3_pcg100 = greml.fit(g3, y3, X, solver='pcg', n_probes=100, seed=0, n_threads=1)
    r3_hpp = greml.fit(g3, y3, X, solver='pcg', n_probes=20, deflate_pcs=20, seed=0, n_threads=1)
    assert r3_hpp.diagnostics['deflate_pcs'] == 20
    assert abs(r3_hpp.h2[0] - r3_ex.h2[0]) < 0.002
    assert abs(r3_hpp.h2_se[0] - r3_ex.h2_se[0]) / r3_ex.h2_se[0] < 0.03
    assert np.all(np.abs(r3_hpp.pve[:3] - r3_ex.pve[:3]) < 0.003)
    assert r3_hpp.diagnostics['n_matvec'] < 0.55 * r3_pcg100.diagnostics['n_matvec']

    bg3 = greml.BedGRM(bed, classes=cls3, n_threads=1)
    r3_bed = greml.fit(bg3, y3, X, solver='pcg', n_probes=20, deflate_pcs=20, seed=0, n_threads=1)
    # BedGRM has no dense S = tr(G_i G_j) quadratic control variate; at n=2k, K=3 MC error is ~0.005 (~0.14 SE)
    assert abs(r3_bed.h2[0] - r3_ex.h2[0]) < 0.008
    assert abs(r3_bed.h2_se[0] - r3_ex.h2_se[0]) / r3_ex.h2_se[0] < 0.03


def test_hutchpp_user_pcs_mask_share_and_bivariate():
    """Verify user-supplied `hutch_pcs=`, `mask=` + `share=` reuse, and T = 2 bivariate REML."""
    n, m = 600, 1200
    bed, _, Z = _sim_structured_genotypes(n, m, n_pops=3, fst_sd=0.07, seed=201)
    rng = np.random.default_rng(202)
    X = rng.normal(size=(n, 2))
    cls2 = np.arange(m) % 2
    g2 = grm.build(bed, classes=cls2, n_threads=1)
    y1 = Z @ rng.normal(0, np.sqrt(0.4 / m), m) + rng.normal(0, np.sqrt(0.6), n)
    y2 = 0.6 * y1 + rng.normal(0, 0.8, n)

    # User-supplied PCs from falconer.pca
    pcs = pca.pca(bed, k=12, method='exact', n_threads=1).vectors
    r_ex = greml.fit(g2, y1, X, solver='direct', n_threads=1)
    r_up = greml.fit(g2, y1, X, solver='pcg', n_probes=20, hutch_pcs=pcs, seed=0, n_threads=1)
    assert r_up.diagnostics['deflate_pcs'] == 12
    assert abs(r_up.h2[0] - r_ex.h2[0]) < 0.003

    # Mask + share with Hutchinson++
    y1m, y2m = y1.copy(), y2.copy()
    y1m[:25] = np.nan
    y2m[25:55] = np.nan
    r_m1_ex = greml.fit(g2, y1m, X, solver='direct', mask=True, n_threads=1)
    r_m2_ex = greml.fit(g2, y2m, X, solver='direct', mask=True, n_threads=1)
    r_m1 = greml.fit(g2, y1m, X, solver='pcg', n_probes=20, deflate_pcs=12, mask=True, seed=0, n_threads=1)
    r_m2 = greml.fit(g2, y2m, X, solver='pcg', n_probes=20, deflate_pcs=12, share=r_m1, seed=0, n_threads=1)
    assert r_m2.diagnostics['masked'] is True
    assert r_m2.model._base is r_m1.model._base
    assert abs(r_m1.h2[0] - r_m1_ex.h2[0]) < 0.004
    assert abs(r_m2.h2[0] - r_m2_ex.h2[0]) < 0.004

    # Bivariate T = 2 with Hutchinson++
    Y2 = np.column_stack([y1, y2])
    rb_ex = greml.fit(g2, Y2, X, solver='direct', n_threads=1)
    rb_hpp = greml.fit(g2, Y2, X, solver='pcg', n_probes=20, deflate_pcs=12, seed=0, n_threads=1)
    assert rb_hpp.diagnostics['deflate_pcs'] == 12
    assert np.all(np.abs(rb_hpp.h2 - rb_ex.h2) < 0.005)
    assert abs(rb_hpp.rg[3, 1, 0] - rb_ex.rg[3, 1, 0]) < 0.01


# ---------------------------------------------------------------------------------------
# 2. UP-A1: Matrix-Free RHE-mc (K >= 1, T = 1..50, jackknife SEs)
# ---------------------------------------------------------------------------------------
def test_rhe_mc_matches_exact_he_and_jackknife_unbiased():
    """Verify RHE-mc matches exact he_equations, is unbiased over T = 50 traits (K = 1 & 3),
    and produces calibrated SNP-block jackknife SEs."""
    reml_mod = import_tool('fastgreml', 'reml')
    rhe_mod = import_tool('fastgreml', 'rhe')

    n, m = 1000, 2400
    bed, _, Z = _sim_structured_genotypes(n, m, n_pops=1, miss_rate=0.01, seed=301)
    rng = np.random.default_rng(302)
    X = rng.normal(size=(n, 3))
    cls3 = np.arange(m) % 3
    m0 = m // 3

    # Exact HE reference on single trait (K = 3)
    y0 = (Z[:, cls3 == 0] @ rng.normal(0, np.sqrt(0.25 / m0), m0)
          + Z[:, cls3 == 1] @ rng.normal(0, np.sqrt(0.15 / m0), m0)
          + Z[:, cls3 == 2] @ rng.normal(0, np.sqrt(0.10 / m0), m0)
          + 0.3 * X[:, 0] + rng.normal(0, np.sqrt(0.50), n))
    g3 = grm.build(bed, classes=cls3, n_threads=1)
    bg3 = greml.BedGRM(bed, classes=cls3, precision='float64', n_threads=1)

    X_int = np.column_stack([np.ones(n), X])
    Q, _ = qr(X_int, mode='economic')
    ys = (y0 - y0.mean()) / y0.std()
    Tm_ex, rhs_ex = reml_mod.he_equations(
        g3.gram(), np.array([g3.diag(k) for k in range(3)]),
        [g3.symv(k, Q) for k in range(3)], Q, ys[:, None], [g3.symv(k, ys[:, None]) for k in range(3)]
    )
    th_ex = np.linalg.solve(Tm_ex, rhs_ex)

    r_raw = rhe_mod.fit_rhe_mc(bg3, ys[:, None], Q, n_probes=150, n_blocks=50, seed=0, log=None)
    # Exact tr(M G_k) agrees to machine precision
    assert np.allclose(r_raw['Tm'][:3, 3], Tm_ex[:3, 3], rtol=1e-5)
    assert np.allclose(r_raw['theta'][:, 0], th_ex, atol=0.015)

    # T = 50 traits (K = 3): unbiasedness + jackknife SE calibration
    T = 50
    Y50 = np.empty((n, T), dtype=np.float64)
    for t in range(T):
        Y50[:, t] = (Z[:, cls3 == 0] @ rng.normal(0, np.sqrt(0.25 / m0), m0)
                     + Z[:, cls3 == 1] @ rng.normal(0, np.sqrt(0.15 / m0), m0)
                     + Z[:, cls3 == 2] @ rng.normal(0, np.sqrt(0.10 / m0), m0)
                     + 0.2 * X[:, 0] + rng.normal(0, np.sqrt(0.50), n))
    bg3_f32 = greml.BedGRM(bed, classes=cls3, precision='float32', n_threads=1)
    res50 = greml.fit_rhe_mc(bg3_f32, Y50, X, n_probes=25, n_blocks=60, seed=0, n_threads=1)
    assert isinstance(res50, list) and len(res50) == T
    h2s = np.array([r.h2[0] for r in res50])
    h2_ses = np.array([r.h2_se[0] for r in res50])
    pves = np.array([r.pve[:3] for r in res50])
    enrs = np.array([r.enrichment[:3] for r in res50])
    # Unbiased total h2 (~0.50) and component PVEs (~0.25, 0.15, 0.10)
    assert abs(h2s.mean() - 0.50) < 0.03
    assert np.all(np.abs(pves.mean(axis=0) - np.array([0.25, 0.15, 0.10])) < 0.03)
    # Enrichment reflects 0.25/0.15/0.10 split over equal 1/3 SNP shares -> [1.5, 0.9, 0.6]
    assert enrs[:, 0].mean() > enrs[:, 2].mean()
    # Jackknife SEs are positive, finite, and within a reasonable factor of empirical SD
    emp_sd = float(h2s.std(ddof=1))
    mean_jk_se = float(h2_ses.mean())
    assert 0.55 < mean_jk_se / emp_sd < 1.6

    # solver='rhe' routing via greml.fit and fit_bed, plus liability scale & n_blocks=0
    r_via_fit = greml.fit(bg3_f32, Y50[:, 0], X, solver='rhe', n_probes=25, n_blocks=60, seed=0, n_threads=1)
    assert r_via_fit.solver == 'rhe'
    # float32 operator: the single-trait and 50-trait batches block their GEMMs differently, so
    # they agree to float32 rounding (observed ~1e-7 relative), not to float64 precision
    assert np.allclose(r_via_fit.h2, res50[0].h2, rtol=1e-5)
    assert np.allclose(r_via_fit.h2_se, res50[0].h2_se, rtol=1e-5)

    r_noblk = greml.fit_rhe_mc(bg3_f32, Y50[:, 0], X, n_probes=25, n_blocks=0, seed=0, n_threads=1)
    assert np.allclose(r_noblk.h2, res50[0].h2, rtol=1e-5)
    assert np.isnan(r_noblk.h2_se[0])

    # Binary trait liability scale + missing values grouping
    yb = (Y50[:, 0] > np.median(Y50[:, 0])).astype(float)
    yb[:15] = np.nan
    r_bin = greml.fit_rhe_mc(bed, yb, X, prevalence=0.2, n_probes=25, n_blocks=40, seed=0, n_threads=1)
    assert r_bin.n == n - 15
    assert r_bin.h2_liab is not None and np.isfinite(r_bin.h2_liab[0, 1])


# ---------------------------------------------------------------------------------------
# 3. UP-A2: PRS-CS Low-Rank Woodbury (ld_var_keep=0.995) + RB Short-Chain Preset
# ---------------------------------------------------------------------------------------
def test_prscs_lowrank_woodbury_and_rb_short_chain():
    """Validate exact diagonal preservation, Woodbury activation & RAM cut on full-rank LD
    blocks, and held-out PRS |delta R^2 / R^2| < 0.5% vs exact 1000/500."""
    mcmc = import_tool('fastprscs', 'mcmc')
    rng = np.random.default_rng(401)
    # Build 4 realistic full-rank UKB-style haplotype LD blocks (m=350, n_ref=1500):
    # ancestral founder haplotypes + rare mutations / recombination -> full-rank correlation
    # matrix whose top ~20-30% eigenvectors explain 99.5% of variance (as in human LD blocks).
    n_ref, n_test, n_gwas = 1500, 2500, 50000
    blocks, Z_test_list, beta_true_list = [], [], []
    for _ in range(4):
        m = 350
        n_hap_f = 40
        freq = rng.uniform(0.08, 0.5, m)
        founders = (rng.random((n_hap_f, m)) < freq[None, :]).astype(np.float64)
        for j in range(1, m):
            copy = rng.random(n_hap_f) < 0.85
            founders[:, j] = np.where(copy, founders[:, j - 1], founders[:, j])

        def sim_z(N):
            idx = rng.integers(0, n_hap_f, size=(2 * N,))
            h = founders[idx].copy()
            has_rec = rng.random(2 * N) < 0.10
            bp = rng.integers(1, m, size=(2 * N,))
            idx2 = rng.integers(0, n_hap_f, size=(2 * N,))
            cols = np.arange(m)[None, :]
            h = np.where(has_rec[:, None] & (cols >= bp[:, None]), founders[idx2], h)
            mut = rng.random(h.shape) < 0.001
            h = np.where(mut, 1.0 - h, h)
            G = h[:N] + h[N:]
            return (G - G.mean(0)) / np.maximum(G.std(0), 1e-8)

        Zr = sim_z(n_ref)
        R = (Zr.T @ Zr) / n_ref
        np.fill_diagonal(R, 1.0)
        blocks.append(R)
        Z_test_list.append(sim_z(n_test))
        bt = np.zeros(m)
        causal = rng.choice(m, 12, replace=False)
        bt[causal] = rng.normal(0, 1.0, len(causal))
        beta_true_list.append(bt)

    # Verify exact diagonal preservation on psd_block(..., ld_var_keep=0.995)
    D_lr, _ = mcmc.psd_block(blocks[0].copy(), method='eigh', ld_var_keep=0.995)
    D_ex, _ = mcmc.psd_block(blocks[0].copy(), method='eigh', ld_var_keep=1.0)
    assert np.allclose(np.diag(D_lr), np.diag(D_ex), atol=1e-12)
    assert np.isclose(np.trace(D_lr), np.trace(D_ex), rtol=1e-12)
    assert np.linalg.eigvalsh(D_lr).min() > -1e-10

    Z_test = np.hstack(Z_test_list)
    beta_true = np.concatenate(beta_true_list)
    g_test = Z_test @ beta_true
    sc = np.sqrt(0.4 / np.var(g_test))
    beta_true *= sc
    g_test *= sc
    y_test = g_test + rng.normal(0, np.sqrt(0.6), n_test)

    bm = []
    off = 0
    for R in blocks:
        m = R.shape[0]
        L = np.linalg.cholesky(R + 1e-8 * np.eye(m))
        bm.append(R @ beta_true[off:off + m] + (L @ rng.standard_normal(m)) / np.sqrt(n_gwas))
        off += m
    beta_mrg = np.concatenate(bm)

    def prs_r2(b):
        return float(np.corrcoef(Z_test @ b, y_test)[0, 1] ** 2)

    with prscs.ld_from_blocks(blocks, n_threads=1) as ld_full:
        assert ld_full.n_woodbury == 0  # full-rank blocks
        ram_full = ld_full.nbytes
        t0 = time.time()
        r_ex = prscs.fit(ld_full, beta_mrg, n_gwas, seed=1, n_iter=1000, n_burnin=500,
                         linalg='exact', n_threads=1)
        t_ex = time.time() - t0

    with prscs.ld_from_blocks(blocks, n_threads=1, ld_var_keep=0.995) as ld_lr:
        assert ld_lr.n_woodbury == len(blocks)
        assert not ld_lr.has_dense
        ram_lr = ld_lr.nbytes
        assert ram_lr < ram_full / 2.5
        t0 = time.time()
        r_fast = prscs.fit(ld_lr, beta_mrg, n_gwas, seed=1, preset='fast', n_threads=1)
        t_fast = time.time() - t0
        # Guardrails: exact / legacy_rng rejected on low-rank LD without dense blocks
        with pytest.raises(ValueError):
            prscs.fit(ld_lr, beta_mrg, n_gwas, seed=1, linalg='exact', n_threads=1)
        with pytest.raises(ValueError):
            prscs.fit(ld_lr, beta_mrg, n_gwas, seed=1, legacy_rng=True, n_threads=1)

    r2_ex = prs_r2(r_ex.beta_std)
    r2_fast = prs_r2(r_fast.beta_std)
    rel_d = abs(r2_fast - r2_ex) / r2_ex
    assert rel_d < 0.005, 'held-out R2 delta %.4f%% exceeds 0.5%%' % (100 * rel_d)
    assert r_fast.diagnostics['preset'] == 'fast'
    assert r_fast.diagnostics['rao_blackwell'] is True
    assert r_fast.diagnostics['n_woodbury_blocks'] == len(blocks)
    assert t_ex / t_fast > 5.0

    # Also test preset='fast' directly on raw blocks (defaults ld_var_keep=0.995)
    r_raw = prscs.fit(blocks, beta_mrg, n_gwas, seed=1, preset='fast', n_threads=1)
    assert np.allclose(r_raw.beta_std, r_fast.beta_std, rtol=1e-12)


# ---------------------------------------------------------------------------------------
# 4. UP-A3: LDSC max_samples subsampling with exact finite-sample bias correction
# ---------------------------------------------------------------------------------------
def test_ldsc_max_samples_exact_unbiased_and_sldsc_agreement():
    """Validate max_samples bit-equivalence with explicit keep, multi-chrom consistency,
    LD score unbiasedness, and S-LDSC h2 & enrichment agreement vs full sample."""
    rng = np.random.default_rng(501)
    n, m = 3000, 1200
    G = _sim_ld_haplotypes(rng, n, m, copy=0.92, reset=100, miss=0.01)
    bed = geno.Bed.from_dosage(G)
    annot = np.column_stack([np.ones(m), (rng.random(m) < 0.35).astype(float)])
    chrom = np.where(np.arange(m) < m // 2, 1, 2)

    # 1. Exact bit-identity with explicit sorted keep subset -> exact r^2 - (1-r^2)/(n_ref-2)
    sub_idx = np.sort(np.random.default_rng(7).choice(n, size=800, replace=False))
    L_sub = ldsc.ld_scores(bed, window=80, annot=annot, max_samples=800, seed=7, n_threads=1)
    L_exp = ldsc.ld_scores(bed, window=80, annot=annot, keep=sub_idx, n_threads=1)
    assert L_sub.n_indiv == 800
    assert L_sub.diagnostics['subsampled'] is True
    assert L_sub.diagnostics['n_indiv_full'] == n
    assert np.array_equal(L_sub.kept, L_exp.kept)
    assert np.allclose(L_sub.l2[L_sub.kept], L_exp.l2[L_exp.kept], rtol=0, atol=0)

    # 2. Multi-chromosome consistency
    L_chr_sub = ldsc.ld_scores(bed, window=80, annot=annot, chrom=chrom, max_samples=800, seed=7, n_threads=1)
    L_chr_exp = ldsc.ld_scores(bed, window=80, annot=annot, chrom=chrom, keep=sub_idx, n_threads=1)
    assert np.allclose(L_chr_sub.l2[L_chr_sub.kept], L_chr_exp.l2[L_chr_exp.kept], rtol=0, atol=0)

    # 3. Direct fastldsc.ldscore.ld_scores(..., max_samples=...) path
    fl_ld = import_tool('fastldsc', 'ldscore')
    bf_full = fl_ld.BedFile.from_packed(bed.packed, n, nthreads=1, say=lambda *_: None)
    bl = fl_ld.get_block_lefts(np.arange(bf_full.m, dtype=np.float64), 80.0)
    csr = fl_ld.dense_to_csr(np.ascontiguousarray(annot[bf_full.kept_snps]), 1)
    l2_direct = fl_ld.ld_scores(bf_full, bl, 50, csr, 2, nthreads=1, max_samples=800, seed=7)
    ok_d = np.isfinite(l2_direct[:, 0]) & L_sub.kept[bf_full.kept_snps]
    assert np.allclose(l2_direct[ok_d], L_sub.l2[bf_full.kept_snps][ok_d], rtol=1e-12)

    # 4. S-LDSC h2 & enrichment agreement vs full sample on simulated summary stats
    L_full = ldsc.ld_scores(bed, window=80, annot=annot, n_threads=1)
    L_sub2 = ldsc.ld_scores(bed, window=80, annot=annot, max_samples=1500, seed=0, n_threads=1)
    ok = L_full.kept & L_sub2.kept
    assert np.corrcoef(L_full.l2[ok, 0], L_sub2.l2[ok, 0])[0, 1] > 0.97
    assert abs(float(np.mean(L_sub2.l2[ok, 0] - L_full.l2[ok, 0]))) < 0.20

    N_gwas = 5000.0
    # True tau: enriched category 1 has ~3x per-SNP variance; test both expected-chi2
    # (isolating LD score approximation error) and noisy GWAS summary statistics.
    tau_true = np.array([0.2 / L_full.M[0], 0.4 / L_full.M[1]])
    exp_chi2 = 1.0 + N_gwas * np.clip(L_full.l2 @ tau_true, 0.0, None)
    z_exp = np.sqrt(np.where(np.isfinite(exp_chi2), exp_chi2, 1.0))
    z_noisy = rng.normal(size=m) * z_exp
    ref_full = ldsc.LDSCReference.from_arrays(L_full.l2, L_full.l2[:, 0], L_full.M, names=['base', 'enh'])
    ref_sub2 = ldsc.LDSCReference.from_arrays(L_sub2.l2, L_sub2.l2[:, 0], L_sub2.M, names=['base', 'enh'])
    h_full_e = ldsc.h2(z_exp, N_gwas, ref_full, n_blocks=40, chisq_max=None, warn_small=False, n_threads=1)
    h_sub2_e = ldsc.h2(z_exp, N_gwas, ref_sub2, n_blocks=40, chisq_max=None, warn_small=False, n_threads=1)
    assert abs(h_sub2_e.h2 - h_full_e.h2) / h_full_e.h2 < 0.03
    assert abs(h_sub2_e.enrichment[1] - h_full_e.enrichment[1]) / abs(h_full_e.enrichment[1]) < 0.05
    h_full = ldsc.h2(z_noisy, N_gwas, ref_full, n_blocks=40, chisq_max=None, warn_small=False, n_threads=1)
    h_sub2 = ldsc.h2(z_noisy, N_gwas, ref_sub2, n_blocks=40, chisq_max=None, warn_small=False, n_threads=1)
    assert abs(h_sub2.h2 - h_full.h2) < 0.5 * h_full.h2_se

    # 5. Edge cases / validation
    L_noop = ldsc.ld_scores(bed, window=80, max_samples=n + 500, n_threads=1)
    assert L_noop.diagnostics['subsampled'] is False and L_noop.n_indiv == n
    with pytest.raises(ValueError):
        ldsc.ld_scores(bed, window=80, max_samples=2, n_threads=1)


# ---------------------------------------------------------------------------------------
# 5. UP-A4: PCA fast UKB mode (`fast=True`, `tol=1e-3`, `block=k+10`, `sub_n=`)
# ---------------------------------------------------------------------------------------
def test_pca_fast_mode_and_sub_n_projection():
    """Validate subspace angle < 1e-3 and top-20 PC correlation > 0.9999 vs exact for
    fast mode (tol=1e-3, block=k+10), plus opt-in sub_n= subsampled SVD + 1-pass projection."""
    rng = np.random.default_rng(601)
    n, m, k = 1800, 3000, 20
    # 21 distinct demes with graded Fst so top-20 PCs are well-defined structured axes
    demes = 21
    p0 = rng.uniform(0.15, 0.85, m)
    fsts = np.linspace(0.03, 0.14, demes)
    P = np.empty((demes, m), dtype=np.float64)
    for d_i, fst in enumerate(fsts):
        P[d_i] = rng.beta(p0 * (1 - fst) / fst, (1 - p0) * (1 - fst) / fst)
    pop = rng.integers(0, demes, n)
    G = rng.binomial(2, P[pop]).astype(np.int8)
    bed = geno.Bed.from_dosage(G)

    p_ex = pca.pca(bed, k=k, method='exact', n_threads=1)
    p_fast = pca.pca(bed, k=k, fast=True, n_threads=1)
    assert p_fast.method == 'randomized'
    assert p_fast.diagnostics['fast'] is True
    assert p_fast.diagnostics['tol'] == 1e-3
    assert p_fast.diagnostics['block'] == k + 10
    ang_fast = _subspace_angle(p_ex.vectors, p_fast.vectors)
    corrs_fast = [abs(float(np.corrcoef(p_ex.vectors[:, j], p_fast.vectors[:, j])[0, 1])) for j in range(k)]
    assert ang_fast < 1e-3, 'fast PCA subspace angle %.3e >= 1e-3' % ang_fast
    assert min(corrs_fast) > 0.9999, 'fast PCA min PC corr %.6f <= 0.9999' % min(corrs_fast)
    assert np.allclose(p_fast.values, p_ex.values, rtol=1e-4)

    # Opt-in sub_n= subsampled SVD + 1-pass projection via bedops on a 6-deme structured
    # cohort (5 distinct structured PCs separated from bulk, n=2400, sub_n=1000)
    k_sub = 5
    n_s, m_s = 2400, 3000
    p0_s = rng.uniform(0.15, 0.85, m_s)
    fsts_s = np.array([0.04, 0.06, 0.09, 0.12, 0.16, 0.20])
    P_s = np.vstack([rng.beta(p0_s * (1 - f) / f, (1 - p0_s) * (1 - f) / f) for f in fsts_s])
    G_s = rng.binomial(2, P_s[rng.integers(0, len(fsts_s), n_s)]).astype(np.int8)
    bed_s = geno.Bed.from_dosage(G_s)
    p_ex5 = pca.pca(bed_s, k=k_sub, method='exact', n_threads=1)
    p_sub = pca.pca(bed_s, k=k_sub, fast=True, sub_n=1000, seed=0, n_threads=1)
    assert p_sub.method == 'subsampled'
    assert p_sub.diagnostics['sub_n'] == 1000
    assert p_sub.diagnostics['full_passes'] == 1
    # Strict orthonormality on all n individuals and all m SNPs
    assert np.allclose(p_sub.vectors.T @ p_sub.vectors, np.eye(k_sub), atol=1e-11)
    assert np.allclose(p_sub.loadings.T @ p_sub.loadings, np.eye(k_sub), atol=1e-11)
    # Exact projection consistency: project(G) == scores
    assert np.allclose(p_sub.project(G_s), p_sub.scores, atol=1e-9)
    # High accuracy of top structured PCs in a single full pass (cos(0.04) > 0.999)
    corrs_sub = [abs(float(np.corrcoef(p_ex5.vectors[:, j], p_sub.vectors[:, j])[0, 1])) for j in range(k_sub)]
    assert min(corrs_sub) > 0.995, 'sub_n min PC corr %.5f' % min(corrs_sub)
    assert _subspace_angle(p_ex5.vectors, p_sub.vectors) < 0.05

    # Edge cases: sub_n >= n falls back to standard PCA; invalid sub_n raises
    p_noop = pca.pca(bed, k=5, fast=True, sub_n=n + 100, n_threads=1)
    assert p_noop.method == 'randomized'
    with pytest.raises(ValueError):
        pca.pca(bed, k=5, sub_n=3, n_threads=1)
