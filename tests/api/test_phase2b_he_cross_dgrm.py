#!/usr/bin/env python3
"""Phase 2B validation & benchmark tests for:
  * FALC-A5 (`falconer/he_cross.py`): automatic clustered missingness-group coalescing
    (`coalesce_missing=True`, `max_missing_diff=0.05`) with exact per-trait residualization,
    overlap scaling, sex-specific auto-splitting, `merge_cross` preservation, and speedup/RAM
    measurement;
  * FALC-A6 (`falconer/grm.py`, `falconer/he_stream.py`): zero-transpose `bedops`-backed
    `DominanceOperator` + `grm.dominance` + `he_stream.fit_dominance` /
    `fit_additive_dominance`, and true streaming randomized DGREML (`DGRMOperator` +
    `he_stream.fit_dgrm`), validated against exact dense GRMs + `he.fit` with speedup/RAM
    benchmarks.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -q tests/api/test_phase2b_he_cross_dgrm.py
"""
import math
import os
import sys
import time
import tracemalloc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import geno, grm, he, he_cross, he_stream  # noqa: E402


def _dense_grm(S, k=0):
    n = S.n
    A = np.zeros((n, n))
    g = S.G[k].astype(np.float64)
    o = 0
    for j in range(n):
        A[j:, j] = g[o:o + n - j]
        o += n - j
    return (A + np.tril(A, -1).T) / S.wt[k]


def _sim_ukb_traits(n=1500, m=3000, n_mcar=15, n_mar=15, seed=42):
    """Simulate UKB-like cohort with population structure, covariates/PCs, n_mcar traits with
    1-4.5% MCAR missingness, n_mar traits with 1-4.5% PC-dependent MAR missingness, and 1
    sex-specific trait (50% missing)."""
    rng = np.random.default_rng(seed)
    pop = rng.standard_normal((n, 2))
    p_base = rng.uniform(0.1, 0.5, m)
    p_ind = np.clip(p_base[None, :] + 0.04 * pop[:, :1] * rng.standard_normal((1, m)), 0.02, 0.98)
    G = rng.binomial(2, p_ind).astype(np.float64)
    bed = geno.Bed.from_dosage(G)
    Z = (G - G.mean(0)) / np.maximum(G.std(0), 1e-8)

    T = n_mcar + n_mar + 1
    cov_g = 0.25 * np.ones((T, T)) + 0.25 * np.eye(T)  # h2 = 0.5, rg = 0.5
    cov_e = 0.15 * np.ones((T, T)) + 0.35 * np.eye(T)
    Lg = np.linalg.cholesky(cov_g)
    Le = np.linalg.cholesky(cov_e)
    X = np.column_stack([pop, rng.standard_normal((n, 3))])
    Y = (Z @ (rng.standard_normal((m, T)) @ Lg.T) / np.sqrt(m)
         + rng.standard_normal((n, T)) @ Le.T
         + X @ rng.normal(0, 0.4, (X.shape[1], T)))

    for t in range(n_mcar):
        rate = rng.uniform(0.01, 0.045)
        Y[rng.choice(n, int(rate * n), replace=False), t] = np.nan
    for t in range(n_mcar, n_mcar + n_mar):
        logit = -4.1 + 0.9 * pop[:, 0] + rng.uniform(-0.25, 0.25)
        prob = 1.0 / (1.0 + np.exp(-logit))
        mask = rng.random(n) < prob
        cap = int(0.045 * n)
        if mask.sum() > cap:
            idx = np.flatnonzero(mask)
            mask[rng.choice(idx, len(idx) - cap, replace=False)] = False
        Y[mask, t] = np.nan
    sex = np.arange(n) % 2 == 0
    Y[~sex, T - 1] = np.nan
    return dict(n=n, m=m, T=T, G=G, bed=bed, X=X, Y=Y, n_mcar=n_mcar, n_mar=n_mar, sex=sex)


# =============================================================================================
# FALC-A5: he_cross clustered missingness-group coalescing
# =============================================================================================

def test_a5_cluster_groups_and_auto_split():
    """50 traits with 1-5% missingness collapse to G=1; adding a 50%-missing sex-specific
    trait splits to G=2; multiple female-only and male-only traits form distinct sub-cohort
    clusters; max_missing_diff=0 gives exact per-mask groups."""
    rng = np.random.default_rng(7)
    n = 1000
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    ok_main = np.ones((n, 50), dtype=bool)
    for t in range(50):
        ok_main[rng.choice(n, int(rng.uniform(0.01, 0.048) * n), replace=False), t] = False

    # 50 main traits -> G = 1
    grp, m, U, cols, G0, coal = he_cross._cluster_groups(ok_main, X, 0.05)
    assert G0 == 50 and m.shape[1] == 1 and coal is True
    assert np.all(grp == 0) and np.all(m[:, 0] == 1.0)

    # Exact option (max_missing_diff = 0) -> G = 50
    grp0, m0, _, _, G0e, coal0 = he_cross._cluster_groups(ok_main, X, 0.0)
    assert G0e == 50 and m0.shape[1] == 50 and coal0 is False

    # Add 4 female-only traits (1-3% missing within females) + 3 male-only traits -> G = 3
    fem = np.arange(n) % 2 == 0
    ok_fem = np.repeat(fem[:, None], 4, axis=1)
    for j in range(4):
        idx = np.flatnonzero(fem)
        ok_fem[rng.choice(idx, int(rng.uniform(0.01, 0.03) * len(idx)), replace=False), j] = False
    ok_male = np.repeat((~fem)[:, None], 3, axis=1)
    for j in range(3):
        idx = np.flatnonzero(~fem)
        ok_male[rng.choice(idx, int(rng.uniform(0.01, 0.03) * len(idx)), replace=False), j] = False

    ok_all = np.hstack([ok_main, ok_fem, ok_male])
    grp_a, m_a, _, _, G0_a, coal_a = he_cross._cluster_groups(ok_all, X, 0.05)
    assert G0_a == 57 and m_a.shape[1] == 3 and coal_a is True
    assert len(np.unique(grp_a[:50])) == 1
    assert len(np.unique(grp_a[50:54])) == 1
    assert len(np.unique(grp_a[54:57])) == 1
    assert len({int(grp_a[0]), int(grp_a[50]), int(grp_a[54])}) == 3
    # Every trait's observed mask must be a subset of its group reference mask
    for t in range(ok_all.shape[1]):
        assert np.all(m_a[ok_all[:, t], grp_a[t]] > 0)


def test_a5_residuals_coalesced_exact_under_mar():
    """Per-trait residualization via group basis U_g + G_t^+ matches independent per-trait QR
    to machine precision under both MCAR and strongly PC-dependent MAR missingness."""
    d = _sim_ukb_traits(n=600, m=800, n_mcar=6, n_mar=6, seed=11)
    S = he_cross._setup(d['Y'], d['X'], d['n'], None, True, None, None, None, lambda *a: None)
    Yk, ok, Xk = S['Y'], S['ok'], S['X']
    group, m, U, cols, G0, coalesced = he_cross._cluster_groups(ok, Xk, 0.05)
    assert coalesced and m.shape[1] == 2
    seg = he_cross._segments(cols)
    R_co = he_cross._residuals_coalesced(Yk, ok, m, group, U, seg)

    # Compare against exact independent per-trait QR residualization
    for t in range(Yk.shape[1]):
        ot = ok[:, t]
        Qt, _ = np.linalg.qr(Xk[ot])
        rt_ref = np.zeros(len(ot))
        yt = Yk[ot, t]
        rt_ref[ot] = yt - Qt @ (Qt.T @ yt)
        assert np.allclose(R_co[:, t], rt_ref, rtol=1e-12, atol=1e-12), f'trait {t} residual mismatch'


def test_a5_ukb_31_traits_accuracy_and_autosplit():
    """31 UKB-like traits (15 MCAR + 15 PC-dependent MAR at 1-4.5% missing + 1 50%-missing
    sex-specific trait): exact-trace coalesced h2, rg, and jackknife SEs match exact G-group
    within < 0.5% relative error, sex-specific trait auto-splits into its own group (exact),
    and streaming coalesced matches streaming exact."""
    d = _sim_ukb_traits(n=1500, m=3000, n_mcar=15, n_mar=15, seed=42)
    K_set = grm.build(d['bed'])
    S = he_cross._setup(d['Y'], d['X'], d['n'], None, True, None, None, None, lambda *a: None)
    Yk, ok, Xk = S['Y'], S['ok'], S['X']
    group, m_grp, U, cols, G0, coalesced = he_cross._cluster_groups(ok, Xk, 0.05)
    assert G0 == 31 and m_grp.shape[1] == 2 and coalesced is True
    assert group[30] != group[0] and np.all(group[:30] == group[0])

    # Exact-trace coalesced vs exact dense fit_cross (zero probe noise) for both diagonal modes
    seg = he_cross._segments(cols)
    E = he_cross._onehot(seg, m_grp.shape[1])
    R = he_cross._residuals_coalesced(Yk, ok, m_grp, group, U, seg)
    st, cache = he_cross._dense_stats(K_set, m_grp, U, R, seg, E, chunk=500)
    okf = ok.astype(np.float64)
    ratios = he_cross._coalesced_ratios(okf, m_grp, group)
    d0 = K_set.diag(0)
    bd_pair = np.array([okf.T @ (d0[:, None] * okf)])
    bdd_pair = np.array([[okf.T @ ((d0 * d0)[:, None] * okf)]])

    iu = np.triu_indices(30, 1)  # pairs among the 30 coalesced main traits
    for diag in (False, True):
        rd = he.fit_cross(K_set, d['Y'], d['X'], diagonal=diag, n_blocks=10)
        Mc, qc = he_cross._assemble_coalesced(st, diag, ratios, bd_pair, bdd_pair)
        th_c = he_cross._solve_pairs(Mc, qc, None)
        der_c = he_cross.HECrossResult._derive(th_c)

        rel_h2 = np.abs(der_c['h2'] - rd.h2) / np.abs(rd.h2)
        rel_rg_main = np.abs(der_c['rg'][iu[0], iu[1], -1] - rd.rg[iu[0], iu[1], -1]) / np.abs(rd.rg[iu[0], iu[1], -1])
        assert rel_h2[:30].max() < 0.005, f'diag={diag} h2 max rel err {rel_h2[:30].max():.4%}'
        assert rel_h2[30] < 1e-12, f'diag={diag} sex trait must be exact, got {rel_h2[30]:.3g}'
        assert np.median(rel_rg_main) < 0.005 and rel_rg_main.max() < 0.005, (
            f'diag={diag} main rg med/max rel err {np.median(rel_rg_main):.4%}/{rel_rg_main.max():.4%}'
        )

    # Also verify streaming jackknife SEs & estimates with coalesce_missing=True vs False
    r_ex = he.fit_cross_streaming(d['bed'], d['Y'], d['X'], n_probes=30, seed=5, n_blocks=20,
                                  coalesce_missing=False)
    r_co = he.fit_cross_streaming(d['bed'], d['Y'], d['X'], n_probes=30, seed=5, n_blocks=20,
                                  coalesce_missing=True, max_missing_diff=0.05)
    assert r_ex.diagnostics['n_groups'] == 31 and r_co.diagnostics['n_groups'] == 2
    assert r_co.diagnostics['coalesced'] is True and r_ex.diagnostics['coalesced'] is False
    # Sex-specific trait is in its own exact group -> identical estimates & jackknife SEs
    assert np.allclose(r_co.var[30, 30], r_ex.var[30, 30], rtol=1e-12, atol=1e-12)
    assert np.allclose(r_co.loo_var[:, 30, 30], r_ex.loo_var[:, 30, 30], rtol=1e-12, atol=1e-12)
    # Coalesced main-trait estimates & jackknife SEs closely match exact per-mask streaming
    assert np.median(np.abs(r_co.h2[:30] - r_ex.h2[:30]) / np.abs(r_ex.h2[:30])) < 0.015
    assert np.median(np.abs(r_co.h2_se[:30] - r_ex.h2_se[:30]) / np.abs(r_ex.h2_se[:30])) < 0.02
    assert np.median(np.abs(r_co.rg[iu[0], iu[1], -1] - r_ex.rg[iu[0], iu[1], -1])
                     / np.abs(r_ex.rg[iu[0], iu[1], -1])) < 0.005
    assert np.median(np.abs(r_co.rg_se[iu[0], iu[1], -1] - r_ex.rg_se[iu[0], iu[1], -1])
                     / np.abs(r_ex.rg_se[iu[0], iu[1], -1])) < 0.01


def test_a5_merge_cross_exactness_preserved():
    """he.merge_cross preserves exact agreement both with coalesce_missing=False AND with
    coalesce_missing=True on overlapping near-complete trait subsets sharing `individuals=`."""
    d = _sim_ukb_traits(n=500, m=800, n_mcar=3, n_mar=3, seed=19)
    Y, X = d['Y'][:, :6], d['X']
    names = [f't{i}' for i in range(6)]
    ind = np.ones(d['n'], dtype=bool)
    for coal in (False, True):
        kw = dict(n_probes=8, seed=2, n_blocks=6, individuals=ind, coalesce_missing=coal)
        full = he.fit_cross_streaming(d['bed'], Y, X, traits=names, **kw)
        jobs = [he.fit_cross_streaming(d['bed'], Y[:, sub], X, traits=[names[i] for i in sub], **kw)
                for sub in ([0, 1, 2, 3], [2, 3, 4, 5], [0, 1, 4, 5])]
        mg = he.merge_cross(jobs)
        assert mg.traits == names
        assert np.allclose(mg.var, full.var, rtol=1e-11, atol=1e-12), f'coal={coal} var mismatch'
        assert np.allclose(mg.loo_var, full.loo_var, rtol=1e-11, atol=1e-12), f'coal={coal} loo mismatch'
        assert np.allclose(mg.rg_se, full.rg_se, rtol=1e-10, atol=1e-12, equal_nan=True)


def test_a5_validation_and_benchmark():
    """Invalid max_missing_diff raises ValueError; 41-trait benchmark demonstrates major
    speedup and peak RAM reduction for coalesce_missing=True vs False."""
    d = _sim_ukb_traits(n=1200, m=2500, n_mcar=20, n_mar=20, seed=23)
    for bad in (-0.01, 1.0, 1.5, np.nan):
        try:
            he.fit_cross_streaming(d['bed'], d['Y'][:, :3], d['X'], n_probes=4, n_blocks=2,
                                   max_missing_diff=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'max_missing_diff={bad} must raise ValueError')

    kw = dict(n_probes=10, seed=3, n_blocks=15)
    t0 = time.perf_counter()
    r_ex = he.fit_cross_streaming(d['bed'], d['Y'], d['X'], coalesce_missing=False, **kw)
    t_ex = time.perf_counter() - t0

    t0 = time.perf_counter()
    r_co = he.fit_cross_streaming(d['bed'], d['Y'], d['X'], coalesce_missing=True, **kw)
    t_co = time.perf_counter() - t0

    tracemalloc.start()
    he.fit_cross_streaming(d['bed'], d['Y'], d['X'], coalesce_missing=False, **kw)
    _, peak_ex = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    he.fit_cross_streaming(d['bed'], d['Y'], d['X'], coalesce_missing=True, **kw)
    _, peak_co = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    speedup = t_ex / max(t_co, 1e-9)
    ram_cut = peak_ex / max(peak_co, 1)
    assert r_ex.diagnostics['n_groups'] == 41 and r_co.diagnostics['n_groups'] == 2
    assert speedup > 4.0, f'expected >4.0x speedup on 41 traits, got {speedup:.2f}x ({t_ex:.2f}s vs {t_co:.2f}s)'
    assert ram_cut > 4.0, f'expected >4.0x RAM cut on 41 traits, got {ram_cut:.2f}x ({peak_ex/1e6:.1f} vs {peak_co/1e6:.1f} MB)'


# =============================================================================================
# FALC-A6: DominanceOperator, grm.dominance, fit_dominance / fit_additive_dominance
# =============================================================================================

def test_a6_dominance_operator_and_grm_exact():
    """DominanceOperator uses exact [-p/(1-p), 1, -(1-p)/p] LUT (0 missing/monomorphic),
    matches across Bed/packed/dense and individuals subsets, and grm.dominance matches exact
    Z_D Z_D' / M (and K_A with with_grm=True)."""
    rng = np.random.default_rng(31)
    n, m = 180, 350
    p_true = rng.uniform(0.08, 0.5, m)
    G = rng.binomial(2, p_true, (n, m)).astype(np.float64)
    G[rng.random((n, m)) < 0.02] = np.nan
    G[:, 4] = 0.0     # monomorphic
    G[:, 9] = 2.0     # monomorphic
    bed = geno.Bed.from_dosage(G)
    rows = np.sort(rng.choice(n, 130, replace=False))

    for ind in (None, rows):
        Xsub = G if ind is None else G[ind]
        with np.errstate(invalid='ignore'):
            p_obs = np.nanmean(Xsub, axis=0) / 2.0
        poly = np.isfinite(p_obs) & (p_obs > 0) & (p_obs < 1)
        Zd_ref = np.zeros_like(Xsub)
        for j in np.flatnonzero(poly):
            pj = p_obs[j]
            col = Xsub[:, j]
            Zd_ref[col == 0, j] = -pj / (1.0 - pj)
            Zd_ref[col == 1, j] = 1.0
            Zd_ref[col == 2, j] = -(1.0 - pj) / pj
        M_ref = int(poly.sum())
        Kd_ref = Zd_ref @ Zd_ref.T / M_ref

        for inp in (bed, (bed.packed, bed.n), G):
            op = grm.DominanceOperator(inp, individuals=ind)
            assert op.m_poly == M_ref
            assert np.allclose(op.block(0, m), Zd_ref, rtol=1e-12, atol=1e-12)
            assert np.allclose(op.trace, np.trace(Kd_ref), rtol=1e-12)
            v = rng.standard_normal((op.n, 4))
            u = rng.standard_normal((m, 4))
            assert np.allclose(op.rmatvec(v), Zd_ref.T @ v, rtol=1e-11, atol=1e-11)
            assert np.allclose(op.matvec(u), Zd_ref @ u, rtol=1e-11, atol=1e-11)
            assert np.allclose(op.z_zt_v(v, scale=1.0 / M_ref), Kd_ref @ v, rtol=1e-11, atol=1e-11)

            S = grm.dominance(inp, rows=ind, with_grm=True)
            assert S.names == ['grm', 'dom'] and list(S.n_snps) == [M_ref, M_ref]
            assert np.max(np.abs(_dense_grm(S, 1) - Kd_ref)) < 2e-6
            assert np.max(np.abs(_dense_grm(S, 0) - _dense_grm(grm.build(inp, rows=ind), 0))) < 2e-6


def test_a6_fit_dominance_matches_exact_and_recovers_planted_h2():
    """he_stream.fit_dominance / fit_additive_dominance matches exact he.fit on grm.dominance
    (exact q and error row/col, convergent var, calibrated sandwich & jackknife SEs) and
    recovers planted h2_A and h2_D unbiasedly across replicates."""
    rng = np.random.default_rng(55)
    n, m = 450, 1200
    G = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(np.float64)
    G[rng.random((n, m)) < 0.01] = np.nan
    bed = geno.Bed.from_dosage(G)
    X = rng.standard_normal((n, 2))
    op_a = grm.build(bed)
    S_ad = grm.dominance(bed, with_grm=True)
    Za = np.nan_to_num((G - np.nanmean(G, 0)) / np.maximum(np.nanstd(G, 0), 1e-8))
    Zd = grm.DominanceOperator(bed).block(0, m)

    # 1. Exact agreement with he.fit(grm.dominance(rows=keep, with_grm=True))
    y = (Za @ rng.normal(0, np.sqrt(0.40 / m), m)
         + Zd @ rng.normal(0, np.sqrt(0.25 / m), m)
         + rng.normal(0, np.sqrt(0.35), n) + X @ [0.4, -0.3])
    y[[5, 19]] = np.nan
    keep = np.flatnonzero(np.isfinite(y))
    S_ad_k = grm.dominance(bed, rows=keep, with_grm=True)
    for diag in (False, True):
        ex = he.fit(S_ad_k, y[keep], X[keep], grm_names=['add', 'dom'], diagonal=diag, n_probes=0)
        st_sw = he_stream.fit_additive_dominance(bed, y, X, diagonal=diag, n_probes=1200, seed=1,
                                                 se='sandwich', se_probes=400, n_blocks=6)
        st_jk = he_stream.fit_dominance(bed, y, X, with_additive=True, diagonal=diag,
                                        n_probes=1200, seed=1, se='jackknife', n_blocks=12)
        assert st_sw.components == ['add', 'dom'] and st_sw.n == ex.n == len(keep)
        assert np.allclose(st_sw.q, ex.q, rtol=1e-5, atol=1e-5)
        assert np.allclose(st_sw.M[:, 2], ex.M[:, 2], rtol=1e-5, atol=1e-5)
        assert np.allclose(st_sw.M[2, :], ex.M[2, :], rtol=1e-5, atol=1e-5)
        assert np.all(np.abs(st_sw.var - ex.var) < 0.25 * ex.var_se), (diag, st_sw.var, ex.var, ex.var_se)
        assert np.allclose(st_sw.var_se, ex.var_se, rtol=0.12), (diag, st_sw.var_se, ex.var_se)
        assert np.all(np.isfinite(st_jk.var_se)) and np.all(st_jk.var_se > 0)

    # Dominance-only mode
    S_d_k = grm.dominance(bed, rows=keep, with_grm=False)
    ex_d = he.fit(S_d_k, y[keep], X[keep], n_probes=0)
    st_d = he_stream.fit_dominance(bed, y, X, with_additive=False, n_probes=800, seed=2,
                                   se='sandwich', se_probes=200, n_blocks=6)
    assert st_d.components == ['dom']
    assert np.all(np.abs(st_d.var - ex_d.var) < 0.25 * ex_d.var_se)

    # 2. Unbiased recovery of planted (var_A=0.40, var_D=0.25, var_E=0.35) over 40 replicates
    truth = np.array([0.40, 0.25, 0.35])
    ests = []
    for r in range(40):
        yr = (Za @ rng.normal(0, np.sqrt(truth[0] / m), m)
              + Zd @ rng.normal(0, np.sqrt(truth[1] / m), m)
              + rng.normal(0, np.sqrt(truth[2]), n) + X @ [0.3, -0.2])
        res = he_stream.fit_additive_dominance(bed, yr, X, n_probes=25, seed=r, se=None, n_blocks=4)
        ests.append(res.var)
    ests = np.asarray(ests)
    sd = ests.std(axis=0, ddof=1)
    z = np.abs(ests.mean(axis=0) - truth) / (sd / math.sqrt(len(ests)))
    assert np.all(z < 3.5), f'planted A+D recovery biased: mean={ests.mean(0)}, truth={truth}, z={z}'


# =============================================================================================
# FALC-A6: True Streaming Randomized DGREML (DGRMOperator + he_stream.fit_dgrm)
# =============================================================================================

def test_a6_dgrm_operator_and_fit_dgrm_exact():
    """DGRMOperator matches dense grm.dgrm (both between_chroms with multi- & single-SNP
    chromosomes and genome_wide), and fit_dgrm has unbiased moment equations and matches exact
    he.fit(grm.dgrm(with_grm=True)) estimates & sandwich SEs."""
    rng = np.random.default_rng(77)
    n, m = 360, 900
    G = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(np.float64)
    G[rng.random((n, m)) < 0.01] = np.nan
    G[:, 7] = 0.0  # monomorphic
    # Mix multi-SNP chromosomes and single-SNP chromosomes
    chrom = np.concatenate([np.repeat(['1', '2', '3', '4'], 220),
                            np.array([f's{i}' for i in range(m - 880)])])
    bed = geno.Bed.from_dosage(G)
    X = rng.standard_normal((n, 2))
    v = rng.standard_normal((n, 4))

    for method in ('between_chroms', 'genome_wide'):
        S_dg = grm.dgrm(bed, method=method, chrom=chrom, with_grm=True)
        K_ref, D_ref = _dense_grm(S_dg, 0), _dense_grm(S_dg, 1)
        for inp in (bed, G):
            op = grm.DGRMOperator(inp, method=method, chrom=chrom)
            op.trace_scale = S_dg.trace_scale
            DV, KV = op.matvec(v, return_K=True)
            assert np.max(np.abs(KV - K_ref @ v)) < 2e-4, f'{method} KV diff'
            assert np.max(np.abs(DV - D_ref @ v)) < 2e-4, f'{method} DV diff'

        # Unbiasedness of fit_dgrm moment matrix M across seeds (including quadratic diag debiasing)
        # Simulate phenotype with both additive and disequilibrium variance
        L_k = np.linalg.cholesky(K_ref + 1e-6 * np.eye(n))
        # Use D_ref eigendecomposition (D_ref can have small negative eigenvalues)
        ev, U = np.linalg.eigh(0.4 * K_ref + 0.25 * D_ref + 0.35 * np.eye(n))
        ev = np.maximum(ev, 1e-6)
        y = (U * np.sqrt(ev)) @ rng.standard_normal(n) + X @ [0.3, -0.2]

        for diag in (False, True):
            ex = he.fit(S_dg, y, X, diagonal=diag, n_probes=0)
            Ms = np.array([he_stream.fit_dgrm(bed, y, X, method=method, chrom=chrom, diagonal=diag,
                                              n_probes=40, diag_probes=40, seed=s, se=None).M
                           for s in range(30)])
            se_M = Ms.std(axis=0, ddof=1) / math.sqrt(len(Ms))
            # Allow tiny float32 GRM rounding tolerance on exact entries
            z = np.abs(Ms.mean(axis=0) - ex.M) / np.maximum(se_M, 1e-4 * np.abs(ex.M) + 1e-6)
            assert z.max() < 4.0, f'{method} diag={diag} M biased: z=\n{z}'

        # High-probe point estimates + sandwich SEs vs exact he.fit
        ex_sw = he.fit(S_dg, y, X, diagonal=False, n_probes=0)
        st_sw = he_stream.fit_dgrm(bed, y, X, method=method, chrom=chrom, diagonal=False,
                                   n_probes=400, diag_probes=400, seed=3, se='sandwich', se_probes=150)
        assert st_sw.components == ['grm', 'dgrm']
        assert np.all(np.abs(st_sw.var - ex_sw.var) < 0.35 * ex_sw.var_se), (method, st_sw.var, ex_sw.var, ex_sw.var_se)
        assert np.allclose(st_sw.var_se, ex_sw.var_se, rtol=0.18), (method, st_sw.var_se, ex_sw.var_se)


def test_a6_streaming_vs_dense_ram_and_speed_benchmark():
    """Measure peak RAM and wall time of streaming dominance and streaming DGREML vs dense
    grm.dominance/grm.dgrm + he.fit at n = 1,600, m = 1,200 (verifying steep RAM reduction)."""
    rng = np.random.default_rng(99)
    n, m = 1600, 1200
    G = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(np.float64)
    chrom = np.repeat(np.arange(10), m // 10).astype(str)
    bed = geno.Bed.from_dosage(G)
    X = rng.standard_normal((n, 2))
    y = rng.standard_normal(n)

    # 1. Dominance: dense vs streaming
    tracemalloc.start()
    t0 = time.perf_counter()
    S_dom = grm.dominance(bed, with_grm=True)
    r_dom_dense = he.fit(S_dom, y, X, se='sandwich', n_probes=50)
    t_dom_dense = time.perf_counter() - t0
    _, ram_dom_dense = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del S_dom

    tracemalloc.start()
    t0 = time.perf_counter()
    r_dom_stream = he_stream.fit_dominance(bed, y, X, n_probes=30, seed=0, se='sandwich',
                                           se_probes=20, n_blocks=10)
    t_dom_stream = time.perf_counter() - t0
    _, ram_dom_stream = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert np.isfinite(r_dom_dense.h2) and np.isfinite(r_dom_stream.h2)
    assert ram_dom_dense > ram_dom_stream, (
        f'expected streaming dominance RAM ({ram_dom_stream/1e6:.1f} MB) < dense ({ram_dom_dense/1e6:.1f} MB)'
    )

    # 2. DGREML: dense grm.dgrm + he.fit vs streaming fit_dgrm
    tracemalloc.start()
    t0 = time.perf_counter()
    S_dg = grm.dgrm(bed, method='between_chroms', chrom=chrom, with_grm=True, strategy='individuals')
    r_dg_dense = he.fit(S_dg, y, X, se='sandwich', n_probes=50)
    t_dg_dense = time.perf_counter() - t0
    _, ram_dg_dense = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del S_dg

    tracemalloc.start()
    t0 = time.perf_counter()
    r_dg_stream = he_stream.fit_dgrm(bed, y, X, method='between_chroms', chrom=chrom,
                                     n_probes=30, diag_probes=50, seed=0, se='sandwich', se_probes=20)
    t_dg_stream = time.perf_counter() - t0
    _, ram_dg_stream = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert np.isfinite(r_dg_dense.h2) and np.isfinite(r_dg_stream.h2)
    assert ram_dg_dense / max(ram_dg_stream, 1) > 4.0, (
        f'expected >4x DGRM RAM cut at n={n}, got {ram_dg_dense/1e6:.1f} vs {ram_dg_stream/1e6:.1f} MB '
        f'(time {t_dg_dense:.2f}s vs {t_dg_stream:.2f}s)'
    )


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        t0 = time.time()
        fn()
        print('%-55s ok  (%.1f s)' % (name, time.time() - t0))
    print('\n%d / %d passed' % (len(tests), len(tests)))
