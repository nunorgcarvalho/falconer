#!/usr/bin/env python3
"""Exact numerical equivalence and thread-safety tests for Phase 0 optimizations:
  * FALC-E3: fgwas lazy streaming parental targets (_TargetArray / (values_mt, target_of)),
             uint16 FixedPointView support, and closed-form _solve_batch for k <= 3;
  * FALC-E4: he_cross single-pass grams and cached vs recomputed Pass 3 SXW_b;
  * FALC-E5: relreg fit_cross mask caching, gxe split _block_xtx/_block_xtz, and block-Gram
             jackknives in cluster_fixed_effects, flag_bias, held_fixed_regression, flag_gap;
  * FALC-E6: _pcfreq.unrelated_rows batching, grm._TargetSum float32 decode,
             rdr_stream._Decoded thread-safe instance cache, and _famimpute.c filled counts.
"""
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import tracemalloc
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import falconer.fam_impute as fi  # noqa: E402
from falconer import fgwas, grm, he, rdr, rdr_stream, relreg  # noqa: E402
from falconer.fam_impute import _kernel, _pcfreq, _sink  # noqa: E402


def _close(a, b, what, rtol=1e-10, atol=1e-12):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, f'{what}: shape mismatch {a.shape} vs {b.shape}'
    assert np.array_equal(np.isnan(a), np.isnan(b)), f'{what}: NaN mask mismatch'
    ok = ~np.isnan(a)
    if ok.any():
        assert np.allclose(a[ok], b[ok], rtol=rtol, atol=atol), (
            f'{what}: max abs diff {np.max(np.abs(a[ok] - b[ok])):.3g}'
        )


# ---------------------------------------------------------------------------------------------
# FALC-E3: fgwas lazy streaming targets & closed-form 1x1/2x2/3x3 solve
# ---------------------------------------------------------------------------------------------

def test_fgwas_lazy_vs_dense_par_sum_and_u16():
    rng = np.random.default_rng(101)
    nf, m = 50, 24
    f = rng.uniform(0.1, 0.5, m)
    gp = rng.binomial(2, f, (nf, m))
    gm = rng.binomial(2, f, (nf, m))
    n_sib = 2 * nf
    n_sing = 30
    fam_sib = np.repeat(np.arange(nf), 2)
    G_sib = (rng.binomial(1, gp[fam_sib] / 2.0) + rng.binomial(1, gm[fam_sib] / 2.0)).astype(np.float64)
    G_sing = rng.binomial(2, f, (n_sing, m)).astype(np.float64)
    G = np.vstack([G_sib, G_sing])
    G[rng.random(G.shape) < 0.02] = np.nan
    n = G.shape[0]
    fam = np.r_[fam_sib, np.full(n_sing, -1)]
    C = rng.standard_normal((n, 2))
    y = 0.25 * np.nan_to_num(G[:, 0]) + rng.standard_normal(n)

    tps = (gp + gm).astype(np.float32)
    tps[3, 5] = np.nan
    tps_u16 = _sink.FixedPointView(_sink.encode_u16(tps.T))
    # Mix observed and uaf_pop sources
    src = np.where(fam_sib < nf // 2, 'observed', 'uaf_pop')
    st = np.repeat(np.where(fam_sib < nf // 2, 0, 1)[:, None], 2, axis=1).astype(np.int8)
    tp_tgt = np.where(np.arange(nf) < nf // 2, 1.0, 0.0)

    for label, target_arr in (('float32', tps), ('uint16', tps_u16)):
        res = fi.FamImputeResult(
            method='best',
            individuals=np.arange(n_sib, dtype=np.int64),
            sites=np.arange(m, dtype=np.int64),
            target=fam_sib.astype(np.int64),
            target_par_sum=target_arr,
            parent_status=st,
            mother_row=np.full(n_sib, -1, dtype=np.int64),
            father_row=np.full(n_sib, -1, dtype=np.int64),
            source=src,
            theta=tp_tgt,
            theta_perp=tp_tgt,
            tau2=1.0 - tp_tgt,
            n_rows=n,
        )
        lazy_out = fgwas.parents_from_fam_impute(res, n)
        dense_out = fgwas.parents_from_fam_impute(res, n, dense=True)
        assert isinstance(lazy_out['par_sum'], fgwas._TargetArray)
        assert isinstance(dense_out['par_sum'], np.ndarray)
        assert lazy_out['par_sum'].shape == dense_out['par_sum'].shape
        _close(lazy_out['par_sum'].copy(), dense_out['par_sum'], f'{label} copy')
        _close(lazy_out['par_sum'][5, 2:9], dense_out['par_sum'][5, 2:9], f'{label} row-slice')
        _close(lazy_out['par_sum'][np.array([0, 10, n - 1]), 3:11],
               dense_out['par_sum'][np.array([0, 10, n - 1]), 3:11], f'{label} fancy-slice')
        assert np.array_equal(lazy_out['par_sum'].has_any_finite(), np.isfinite(dense_out['par_sum']).any(axis=1))

        kw_lazy = {k: v for k, v in lazy_out.items() if v is not None}
        kw_dense = {k: v for k, v in dense_out.items() if v is not None}
        for design in ('unified', 'young', 'trio'):
            for vc in ('ols', 'sibship'):
                rl = fgwas.fit(G, y, C, design=design, family=fam, varcomp=vc, block_snps=7, **kw_lazy)
                rd = fgwas.fit(G, y, C, design=design, family=fam, varcomp=vc, block_snps=7, **kw_dense)
                _close(rl.coef, rd.coef, f'{label}/{design}/{vc} coef')
                _close(rl.cov, rd.cov, f'{label}/{design}/{vc} cov')
                _close(rl.beta, rd.beta, f'{label}/{design}/{vc} beta')
                _close(rl.se, rd.se, f'{label}/{design}/{vc} se')

        # Passing raw (values_mt, target_of) 2-tuple directly without parent_status
        tup = (lazy_out['par_sum'].values_mt, lazy_out['par_sum'].target_of)
        rt = fgwas.fit(G, y, C, design='unified', par_sum=tup, family=fam, block_snps=7)
        rd2 = fgwas.fit(G, y, C, design='unified', par_sum=dense_out['par_sum'], family=fam, block_snps=7)
        _close(rt.coef, rd2.coef, f'{label} tuple coef')
        _close(rt.cov, rd2.cov, f'{label} tuple cov')


def test_fgwas_lazy_per_parent_model1_and_model2():
    rng = np.random.default_rng(102)
    nf, m = 40, 18
    f = rng.uniform(0.15, 0.5, m)
    gp = rng.binomial(2, f, (nf, m)).astype(np.float32)
    gm = rng.binomial(2, f, (nf, m)).astype(np.float32)
    n_sib = 2 * nf
    n_sing = 20
    fam_sib = np.repeat(np.arange(nf), 2)
    G = np.vstack([
        rng.binomial(1, gp[fam_sib] / 2.0) + rng.binomial(1, gm[fam_sib] / 2.0),
        rng.binomial(2, f, (n_sing, m)),
    ]).astype(np.float64)
    n = G.shape[0]
    fam = np.r_[fam_sib, np.full(n_sing, -1)]
    y = rng.standard_normal(n)
    gm[2, 4] = np.nan
    gp[5, 1] = np.nan
    res = fi.FamImputeResult(
        method='observed',
        individuals=np.arange(n_sib, dtype=np.int64),
        sites=np.arange(m, dtype=np.int64),
        target=fam_sib.astype(np.int64),
        target_par_sum=(gp + gm).astype(np.float32),
        target_mother=gm,
        target_father=gp,
        parent_status=np.zeros((n_sib, 2), dtype=np.int8),
        mother_row=np.full(n_sib, -1, dtype=np.int64),
        father_row=np.full(n_sib, -1, dtype=np.int64),
        source=np.full(n_sib, 'observed'),
        theta=np.ones(nf),
        theta_perp=np.ones(nf),
        tau2=np.zeros(nf),
        n_rows=n,
    )
    lazy_out = fgwas.parents_from_fam_impute(res, n)
    dense_out = fgwas.parents_from_fam_impute(res, n, dense=True)
    for parsum in (True, False):
        kw_l = {k: v for k, v in lazy_out.items() if k != 'par_sum' and v is not None}
        kw_d = {k: v for k, v in dense_out.items() if k != 'par_sum' and v is not None}
        rl = fgwas.fit(G, y, design='unified', family=fam, parsum=parsum, block_snps=6, **kw_l)
        rd = fgwas.fit(G, y, design='unified', family=fam, parsum=parsum, block_snps=6, **kw_d)
        _close(rl.coef, rd.coef, f'per_parent parsum={parsum} coef')
        _close(rl.cov, rd.cov, f'per_parent parsum={parsum} cov')


def test_fgwas_lazy_memory_does_not_expand():
    rng = np.random.default_rng(103)
    nf, m = 500, 1000
    n = 4000
    tps = rng.uniform(0, 4, (nf, m)).astype(np.float32)
    target = np.arange(2 * nf) % nf
    res = fi.FamImputeResult(
        method='observed',
        individuals=np.arange(2 * nf, dtype=np.int64),
        sites=np.arange(m, dtype=np.int64),
        target=target.astype(np.int64),
        target_par_sum=tps,
        parent_status=np.zeros((2 * nf, 2), dtype=np.int8),
        mother_row=np.full(2 * nf, -1, dtype=np.int64),
        father_row=np.full(2 * nf, -1, dtype=np.int64),
        source=np.full(2 * nf, 'observed'),
        theta=np.ones(nf),
        theta_perp=np.ones(nf),
        tau2=np.zeros(nf),
        n_rows=n,
    )
    # Dense expansion would be n * m * 4 = 16 MB; lazy adapt should be << 1 MB.
    tracemalloc.start()
    out = fgwas.parents_from_fam_impute(res, n)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert isinstance(out['par_sum'], fgwas._TargetArray)
    assert peak < 2_000_000, f'lazy parents_from_fam_impute allocated {peak} bytes'


def test_fgwas_solve_batch_closed_form_matches_linalg():
    rng = np.random.default_rng(104)
    w = 60
    for k in (1, 2, 3, 4):
        A = rng.standard_normal((w, 10, k))
        S = np.einsum('wji,wjk->wik', A, A)
        t = rng.standard_normal((w, k))
        # Inject edge cases: singular, zero diagonal, NaN
        S[0] = 0.0
        if k >= 2:
            S[1, :, 1] = S[1, :, 0]
            S[1, 1, :] = S[1, 0, :]
        S[2, 0, 0] = np.nan
        cf, iv = fgwas._solve_batch(S, t)

        # Reference via np.linalg.det / np.linalg.inv
        cf_ref = np.full((w, k), np.nan)
        iv_ref = np.full((w, k, k), np.nan)
        diag = np.einsum('wii->wi', S)
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            det = np.linalg.det(S)
            good = np.all(diag > 0, axis=1) & np.isfinite(det) & (
                det > fgwas._DET_TOL * np.prod(np.where(diag > 0, diag, 1.0), axis=1)
            )
        if good.any():
            Si = np.linalg.inv(S[good])
            iv_ref[good] = Si
            cf_ref[good] = np.einsum('wij,wj->wi', Si, t[good])
        _close(cf, cf_ref, f'_solve_batch k={k} coef', rtol=1e-11, atol=1e-12)
        _close(iv, iv_ref, f'_solve_batch k={k} inv', rtol=1e-11, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# FALC-E4: he_cross cached SXW_b vs recomputed Pass 3
# ---------------------------------------------------------------------------------------------

def test_he_cross_cached_vs_recomputed_exact():
    rng = np.random.default_rng(105)
    n, m = 200, 600
    G1 = rng.binomial(2, rng.uniform(0.1, 0.5, 350), (n, 350)).astype(np.float64)
    G2 = rng.binomial(2, rng.uniform(0.1, 0.5, 250), (n, 250)).astype(np.float64)
    X = rng.standard_normal((n, 2))
    Y = rng.standard_normal((n, 4))
    Y[:20, 0] = np.nan
    Y[10:35, 1] = np.nan
    Y[30:50, 2] = np.nan
    for diagonal in (False, True):
        kw = dict(diagonal=diagonal, n_probes=8, seed=2, n_blocks=6, store_dtype=np.float64)
        cached = he.fit_cross_streaming([G1, G2], Y, X, max_memory_gb=10.0, **kw)
        assert cached.diagnostics['stored'] is True
        # Tight budget that fits projections + 1 batch but NOT (nb, K, n, nW) cache
        tight = cached.diagnostics['memory_gb'] * 1.02
        recomp = he.fit_cross_streaming([G1, G2], Y, X, max_memory_gb=tight, **kw)
        assert recomp.diagnostics['stored'] is False
        _close(cached.var, recomp.var, f'he_cross diag={diagonal} var', rtol=1e-12, atol=1e-13)
        _close(cached.loo_var, recomp.loo_var, f'he_cross diag={diagonal} loo', rtol=1e-12, atol=1e-13)
        _close(cached.var_se, recomp.var_se, f'he_cross diag={diagonal} se', rtol=1e-12, atol=1e-13)


# ---------------------------------------------------------------------------------------------
# FALC-E5: relreg exact equivalence vs naive references
# ---------------------------------------------------------------------------------------------

def test_relreg_cluster_fixed_effects_exact_vs_naive():
    rng = np.random.default_rng(106)
    n = 1500
    pi = rng.normal(0.5, 0.04, n)
    fam = np.repeat(np.arange(n // 2), 2)
    clu = np.array([f'c{i}' for i in rng.integers(0, 60, n)], dtype=object)
    strata = np.array(['a', 'b'])[rng.integers(0, 2, n)]
    y1 = rng.standard_normal((n, 2))
    y2 = rng.standard_normal((n, 2))

    got = relreg.cluster_fixed_effects(pi, clu, y1, y2, fam, strata=strata, n_blocks=25, min_pairs=50)

    # Naive reference matching the pre-optimization implementation verbatim
    prods = relreg._mean_products(y1, y2, n)
    ok = np.isfinite(pi) & np.isfinite(prods)
    grp = relreg._grp(strata, ok)
    zc = np.asarray(clu, dtype=object)[ok].astype(str)
    x, z = relreg.center(pi[ok], grp), relreg.center(prods[ok], grp)
    code = np.unique(zc, return_inverse=True)[1]

    def stats(keep):
        xk, zk, ck = x[keep], z[keep], code[keep]
        xx = float(((xk - xk.mean()) ** 2).sum())
        if len(xk) < 50 or xx <= 0:
            return np.full(4, np.nan)
        plain = float(((xk - xk.mean()) * (zk - zk.mean())).sum() / xx)
        cnt = np.bincount(ck, minlength=code.max() + 1).astype(float)
        mx, mz = (np.bincount(ck, weights=v, minlength=code.max() + 1) / np.where(cnt > 0, cnt, 1.0)
                  for v in (xk, zk))
        xi, zi = xk - mx[ck], zk - mz[ck]
        inside = float((xi * zi).sum() / (xi ** 2).sum()) if (xi ** 2).sum() > 0 else np.nan
        bx, bz = mx - xk.mean(), mz - zk.mean()
        across = float((cnt * bx * bz).sum() / (cnt * bx ** 2).sum()) if (cnt * bx ** 2).sum() > 0 else np.nan
        return np.array([plain, inside, across, inside - plain])

    full_ref = stats(np.ones(len(x), dtype=bool))
    zip_block = relreg.assign_blocks(zc, n_blocks=25)
    loo_ref = np.array([stats(zip_block != b) for b in range(25)])
    fam_block = relreg.assign_blocks(np.asarray(fam, dtype=object)[ok], n_blocks=25)
    loo_f_ref = np.array([stats(fam_block != b)[0] for b in range(25)])

    _close(got.extra['loo'], loo_ref, 'cfe loo', rtol=1e-11, atol=1e-12)
    _close(got.extra['loo_family'], loo_f_ref, 'cfe loo_family', rtol=1e-11, atol=1e-12)
    for k, name in enumerate(relreg._FIXED_NAMES):
        _close(got.get(name).estimate, full_ref[k], f'cfe {name}', rtol=1e-11, atol=1e-12)
    _close(got.get('se_family_jackknife').estimate, relreg.jackknife_se(loo_f_ref),
           'cfe se_family', rtol=1e-11, atol=1e-12)


def test_relreg_flag_bias_exact_vs_naive():
    rng = np.random.default_rng(107)
    n = 1200
    pi = rng.normal(0.5, 0.04, n)
    fam = np.repeat(np.arange(n // 2), 2)
    strata = np.array(['s0', 's1'])[rng.integers(0, 2, n)]
    flag = rng.integers(0, 2, n).astype(float)
    y1 = rng.standard_normal((n, 2))
    y2 = rng.standard_normal((n, 2))

    got = relreg.flag_bias(pi, flag, y1, y2, fam, strata=strata, n_blocks=20, min_pairs=50)

    prods = relreg._mean_products(y1, y2, n)
    ok = np.isfinite(pi) & np.isfinite(flag) & np.isfinite(prods)
    grp = relreg._grp(strata, ok)
    x, s, z = relreg.center(pi[ok], grp), relreg.center(flag[ok], grp), relreg.center(prods[ok], grp)
    kind = flag[ok] == 1
    inside = np.array([f'{g}|{k}' for g, k in zip(grp, kind)], dtype=object)
    xw, zw = relreg.center(pi[ok], inside), relreg.center(prods[ok], inside)
    block = relreg.assign_blocks(np.asarray(fam, dtype=object)[ok], n_blocks=20)

    def stats(keep):
        xx = float((x[keep] ** 2).sum())
        gamma, pooled = float((x[keep] * s[keep]).sum() / xx), float((x[keep] * z[keep]).sum() / xx)
        adjusted, delta = (float(v) for v in np.linalg.lstsq(
            np.column_stack([x[keep], s[keep]]), z[keep], rcond=None)[0])
        within = []
        for which in (kind, ~kind):
            use = keep & which
            v = float((xw[use] ** 2).sum())
            within.append(float((xw[use] * zw[use]).sum() / v) if use.sum() >= 50 and v > 0 else np.nan)
        return np.array([gamma, delta, gamma * delta, pooled, adjusted, within[0], within[1], within[0] - within[1]])

    full_ref = stats(np.ones(len(x), dtype=bool))
    loo_ref = np.array([stats(block != b) for b in range(20)])
    _close(got.extra['loo'], loo_ref, 'flag_bias loo', rtol=1e-11, atol=1e-12)
    for k, name in enumerate(relreg._BIAS_NAMES):
        _close(got.get(name).estimate, full_ref[k], f'flag_bias {name}', rtol=1e-11, atol=1e-12)


def test_relreg_held_fixed_and_flag_gap_exact_vs_naive():
    rng = np.random.default_rng(108)
    n = 1200
    pi = rng.normal(0.5, 0.04, n)
    fam = np.repeat(np.arange(n // 2), 2)
    strata = np.array(['s0', 's1'])[rng.integers(0, 2, n)]
    cov = rng.standard_normal(n)
    y1 = rng.standard_normal((n, 2))
    y2 = rng.standard_normal((n, 2))

    got = relreg.held_fixed_regression(pi, y1, y2, cov, fam, strata=strata, n_blocks=20, min_pairs=50)
    diffs = ((y1 - y2) ** 2).mean(axis=1)
    prods = (y1 * y2).mean(axis=1)
    x, k = relreg.center(pi, strata), relreg.center(cov, strata)
    block_d = relreg.assign_blocks(np.asarray(fam, dtype=object), n_blocks=20)
    for key, target, sc in (('var_a_sq_diff_held_fixed', diffs, -0.5),
                            ('var_a_cross_product_held_fixed', prods, 1.0)):
        zz = relreg.center(target, strata)
        ref_est, ref_se = relreg.jackknife_statistic(
            lambda use: float(sc * np.linalg.lstsq(np.column_stack([x[use], k[use]]), zz[use], rcond=None)[0][0])
            if use.sum() >= 50 else np.nan,
            block_d, 20,
        )
        _close(got.get(key).estimate, ref_est, f'held_fixed {key} est', rtol=1e-11, atol=1e-12)
        _close(got.get(key).se, ref_se, f'held_fixed {key} se', rtol=1e-11, atol=1e-12)

    # flag_gap: hold=None, 1D hold, 2D hold, and collinear hold
    flag = rng.integers(0, 2, n).astype(float)
    flag[:10] = 2.0  # ignored non-0/1 value
    y = rng.standard_normal(n)
    y[10:20] = np.nan
    for hold in (None, cov, np.column_stack([cov, pi]), np.column_stack([cov, 2.0 * cov])):
        est, se = relreg.flag_gap(flag, y, block_d, n_blocks=20, min_side=50, hold=hold)
        base = np.isfinite(flag) & np.isfinite(y)
        h_arr = None if hold is None else np.asarray(hold, dtype=float).reshape(n, -1)
        if h_arr is not None:
            base &= np.isfinite(h_arr).all(axis=1)
        ref_e, ref_s = relreg.jackknife_statistic(
            lambda keep: relreg._flag_gap_value(flag, y, keep & base, 50, h_arr),
            block_d, 20,
        )
        _close(est, ref_e, f'flag_gap est hold={None if hold is None else h_arr.shape}', rtol=1e-10, atol=1e-11)
        _close(se, ref_s, f'flag_gap se hold={None if hold is None else h_arr.shape}', rtol=1e-10, atol=1e-11)


def test_relreg_fit_cross_mask_cache_and_gxe_split():
    rng = np.random.default_rng(109)
    n, T = 1000, 5
    pi = rng.normal(0.5, 0.04, n)
    fam = np.repeat(np.arange(n // 2), 2)
    strata = np.array(['a', 'b'])[rng.integers(0, 2, n)]
    y1 = rng.standard_normal((n, T))
    y2 = rng.standard_normal((n, T))
    # Traits 0,1 share full mask; traits 2,3 share one missing mask; trait 4 has its own mask
    y1[:40, 2:4] = np.nan
    y2[30:90, 4] = np.nan
    for variances in ('own', 'common'):
        cr = relreg.fit_cross(pi, y1, y2, family=fam, strata=strata, n_blocks=20,
                              min_pairs=50, variances=variances)
        for i in range(T):
            one = relreg.fit(pi, y1[:, i], y2[:, i], family=fam, strata=strata, n_blocks=20, min_pairs=50)
            _close(cr.cov_a[i, i], one.var_a[0], f'fit_cross/{variances} diag {i}', rtol=1e-12, atol=1e-13)
            _close(cr.loo_cov_a[i, i], one.loo_var_a[0], f'fit_cross/{variances} loo {i}', rtol=1e-12, atol=1e-13)

    # gxe split _block_xtx/_block_xtz equivalence + collinear moderator handling
    X = rng.standard_normal((n, 4))
    z = rng.standard_normal(n)
    blk = relreg.assign_blocks(fam, n_blocks=20)
    g1, h1 = relreg._block_gram(X, z, blk, 20)
    _close(g1, relreg._block_xtx(X, blk, 20), '_block_xtx')
    _close(h1, relreg._block_xtz(X, z, blk, 20), '_block_xtz')
    m1 = rng.standard_normal(n)
    res_col = relreg.gxe(pi, y1[:, :1], y2[:, :1], {'a': m1, 'b': 2.0 * m1},
                         family=fam, strata=strata, n_blocks=20, min_pairs=50)
    assert np.all(np.isnan(res_col.var_a))


# ---------------------------------------------------------------------------------------------
# FALC-E6: _pcfreq, grm._TargetSum, rdr_stream._Decoded, _famimpute.c
# ---------------------------------------------------------------------------------------------

def test_pcfreq_unrelated_rows_matches_single_node_loop():
    # 3-generation pedigree with multiple children and outside rows
    n_f = 60
    # gen 0: 0..2*n_f-1, gen 1: 2*n_f..4*n_f-1, gen 2: 4*n_f..6*n_f-1, outside: +10
    n_in = 6 * n_f
    n_tot = n_in + 10
    mo = np.full(n_in, -1, dtype=np.int64)
    fa = np.full(n_in, -1, dtype=np.int64)
    for i in range(n_f):
        # couple (2i, 2i+1) has 2 kids in gen 1
        for c in (0, 1):
            child = 2 * n_f + 2 * i + c
            mo[child] = 2 * i
            fa[child] = 2 * i + 1
    for i in range(n_f):
        # couple in gen 1 has 2 kids in gen 2
        m_id = 2 * n_f + 2 * i
        f_id = 2 * n_f + (2 * ((i + 1) % n_f) + 1)
        for c in (0, 1):
            child = 4 * n_f + 2 * i + c
            mo[child] = m_id
            fa[child] = f_id
    fg = fi.FamilyGraph.from_parents(mo, fa, probands=np.arange(4 * n_f, 6 * n_f))

    def _ref_unrelated(fam, n_rows, max_degree, exclude=None):
        outside = np.flatnonzero(fam.row_node[:n_rows] < 0) if fam.row_node.size else np.arange(n_rows)
        outside = np.union1d(outside, np.arange(fam.n_rows, n_rows))
        exn = None
        if exclude is not None:
            ex = _pcfreq.excluded_rows(fam, exclude, n_rows)
            outside = outside[~ex[outside]]
            exn = np.zeros(fam.n_nodes, dtype=bool)
            gr = np.flatnonzero(ex[:fam.n_rows])
            nn = fam.row_node[gr]
            exn[nn[nn >= 0]] = True
        gen = np.flatnonzero(fam.genotyped)
        if exn is not None:
            gen = gen[~exn[gen]]
        order = gen[np.lexsort((fam.row[gen], fam.depth[gen]))]
        free = np.zeros(fam.n_nodes, dtype=bool)
        free[gen] = True
        chosen = []
        for v in order:
            if not free[v]:
                continue
            chosen.append(v)
            free[v] = False
            rel = fam.relatives([v], int(max_degree), min_degree=0, genotyped_only=True)
            free[rel.nodes] = False
        keep = fam.row[np.asarray(chosen, dtype=np.int64)]
        return np.unique(np.concatenate([outside, keep])).astype(np.int64)

    for deg in (1, 2, 3):
        for ex in (None, np.arange(0, n_f, 3)):
            got = _pcfreq.unrelated_rows(fg, n_tot, max_degree=deg, exclude=ex)
            ref = _ref_unrelated(fg, n_tot, max_degree=deg, exclude=ex)
            assert np.array_equal(got, ref), f'unrelated_rows deg={deg} ex={ex is not None}'


def test_grm_targetsum_decode_float32_and_u16():
    rng = np.random.default_rng(110)
    m, t = 80, 30
    v = rng.uniform(0.0, 4.0, (m, t)).astype(np.float32)
    v[rng.random(v.shape) < 0.05] = np.nan
    tof = np.r_[np.arange(t), np.arange(t)]
    lut = np.column_stack([rng.uniform(0.5, 3.5, m), rng.uniform(0.5, 2.0, m), np.zeros(m)])
    cols = np.arange(m, dtype=np.int64)

    for label, vals in (('f32', v), ('u16', _sink.encode_u16(v))):
        ts = grm._TargetSum(vals, tof)
        out = np.empty((m, len(tof)), dtype=np.float32)
        ts.decode(None, cols, lut, out, 1)
        # Float64 reference
        dec = _sink.decode_u16(vals) if vals.dtype == np.uint16 else vals
        X64 = dec[:, tof].astype(np.float64)
        miss = ~(X64 >= 0)
        ref = ((X64 - lut[:, 0:1]) * lut[:, 1:2]).astype(np.float32)
        ref[miss] = 0.0
        _close(out, ref, f'TargetSum.decode {label}', rtol=1e-6, atol=1e-6)


def test_rdr_stream_decoded_thread_safe_and_instance_scoped():
    assert not hasattr(rdr_stream._Decoded, '_held'), '_Decoded._held global must be removed'
    rng = np.random.default_rng(111)
    n, m = 120, 240
    G1 = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(np.float64)
    G2 = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(np.float64)
    S1 = np.clip(G1 + rng.normal(1.0, 0.3, (n, m)), 0.0, 4.0)
    S2 = np.clip(G2 + rng.normal(1.0, 0.3, (n, m)), 0.0, 4.0)
    y1, y2 = rng.standard_normal(n), rng.standard_normal(n)
    ops1 = rdr.operators(G1, parental_sum=S1, n_blocks=4)
    ops2 = rdr.operators(G2, parental_sum=S2, n_blocks=4)
    assert ops1._cache is not ops2._cache

    ref1 = rdr_stream._he_fit(ops1, y1, n_probes=8, seed=1, se=None)
    ref2 = rdr_stream._he_fit(ops2, y2, n_probes=8, seed=2, se=None)

    def run(ops, y, seed):
        return rdr_stream._he_fit(ops, y, n_probes=8, seed=seed, se=None)

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run, ops1, y1, 1), ex.submit(run, ops2, y2, 2),
                ex.submit(run, ops1, y1, 1), ex.submit(run, ops2, y2, 2)]
        res = [f.result() for f in futs]
    _close(res[0].var, ref1.var, 'thread ops1 a')
    _close(res[2].var, ref1.var, 'thread ops1 b')
    _close(res[1].var, ref2.var, 'thread ops2 a')
    _close(res[3].var, ref2.var, 'thread ops2 b')


def test_famimpute_c_filled_multithreaded_exact():
    lib = _kernel._lib()
    if lib is None:
        return
    from falconer import build as _build
    rng = np.random.default_rng(112)
    n, m = 400, 300
    G = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(np.float64)
    G[rng.random(G.shape) < 0.08] = np.nan
    # Pack SNP-major .bed body
    code = np.where(np.isnan(G), 1, np.where(G == 2, 0, np.where(G == 1, 2, 3))).astype(np.uint8)
    bps = (n + 3) // 4
    pad = np.full((m, 4 * bps), 3, np.uint8)
    pad[:, :n] = code.T
    packed = (pad[:, 0::4] | (pad[:, 1::4] << 2) | (pad[:, 2::4] << 4) | (pad[:, 3::4] << 6)).astype(np.uint8)

    # End-to-end impute: bit-identical across n_threads=1,2,4 and NumPy fallback
    nf = 80
    mo = np.full(n, -1, dtype=np.int64)
    fa = np.full(n, -1, dtype=np.int64)
    for i in range(nf):
        for c in (0, 1, 2):
            ch = 2 * nf + 3 * i + c
            mo[ch] = 2 * i
            fa[ch] = 2 * i + 1
    probands = np.arange(2 * nf, 2 * nf + 3 * nf, dtype=np.int64)
    fg = fi.FamilyGraph.from_parents(mo, fa, probands=probands)
    with _kernel.use_fused(False):
        r_np = fi.impute((packed, n), fg, 'glaive', n_threads=1)
    r1 = fi.impute((packed, n), fg, 'glaive', n_threads=1)
    assert np.array_equal(r1.target_par_sum, r_np.target_par_sum)
    for nt in (2, 4):
        rn = fi.impute((packed, n), fg, 'glaive', n_threads=nt)
        assert np.array_equal(rn.target_par_sum, r1.target_par_sum), f'par_sum diff nt={nt}'
        for k in ('missing_filled', 'cascade_filled', 'n_filled'):
            if k in r1.diagnostics:
                assert rn.diagnostics[k] == r1.diagnostics[k]

    # Direct kernel test with non-null filled (small t=5 cache-line edge case and t=320)
    for t in (5, 320):
        nnz_per = 4
        indptr = np.arange(0, (t + 1) * nnz_per, nnz_per, dtype=np.int64)
        nzrow = rng.integers(0, n, size=t * nnz_per, dtype=np.int64)
        data = rng.uniform(0.1, 0.5, size=t * nnz_per).astype(np.float32)
        gptr = np.zeros(t + 1, dtype=np.int64)
        gmptr = np.zeros(1, dtype=np.int64)
        gmem = np.zeros(1, dtype=np.int64)
        gw = np.zeros(1, dtype=np.float32)
        cols = np.arange(m, dtype=np.int64)
        mu = rng.uniform(0.2, 1.8, size=m).astype(np.float32)
        lut = np.column_stack([2.0 - mu, np.zeros(m, np.float32), 1.0 - mu, -mu]).astype(np.float32)
        scale = np.full(t, 2.0, dtype=np.float32)
        tcols = np.arange(t, dtype=np.int64)
        base_filled = rng.integers(0, 10, size=t, dtype=np.int64)

        Y1 = np.empty((m, t), dtype=np.float32)
        f1 = base_filled.copy()
        lib.fsg_fi_apply_centered(
            _build.ptr(packed), bps, _build.ptr(cols), m, _build.ptr(indptr), _build.ptr(nzrow),
            _build.ptr(data), t, _build.ptr(gptr), _build.ptr(gmptr), _build.ptr(gmem), _build.ptr(gw),
            _build.ptr(lut), _build.ptr(mu), _build.ptr(scale), _build.ptr(tcols),
            _build.ptr(Y1), t, _build.ptr(f1), 1,
        )
        assert (f1 > base_filled).any(), 'expected missing calls to increment filled'
        for nt in (2, 4):
            Yn = np.empty((m, t), dtype=np.float32)
            fn = base_filled.copy()
            lib.fsg_fi_apply_centered(
                _build.ptr(packed), bps, _build.ptr(cols), m, _build.ptr(indptr), _build.ptr(nzrow),
                _build.ptr(data), t, _build.ptr(gptr), _build.ptr(gmptr), _build.ptr(gmem), _build.ptr(gw),
                _build.ptr(lut), _build.ptr(mu), _build.ptr(scale), _build.ptr(tcols),
                _build.ptr(Yn), t, _build.ptr(fn), nt,
            )
            assert np.array_equal(Yn, Y1), f'direct kernel Y mismatch t={t} nt={nt}'
            assert np.array_equal(fn, f1), f'direct kernel filled mismatch t={t} nt={nt}'
