#!/usr/bin/env python3
"""falconer.rdr: RDR fits that return the variance explained by PCs to the non-direct total.

Checks (simulated data only):
  * HE with PCs as fixed effects: pc_var equals (y'H_c y - tr(H_c V))/n computed densely, with V
    the fitted covariance and H_c the projection on the centered PCs; with other covariates it
    equals the dense OLS formula; the variance components equal he.fit's;
  * REML with PCs as fixed effects: the PC effects and their covariance equal the dense GLS
    ones at the fitted covariance, and pc_var follows from them;
  * without PCs, v_nondirect = v_p + v_op and pc_var = 0;
  * PCs as a random effect: the PC kernel is centered with unit mean diagonal, and its variance
    component is pc_var and part of v_nondirect;
  * in expectation over phenotype draws (HE, two demes, an environment that follows ancestry),
    pc_var recovers the environmental variance and is about zero without it, while pc_var_raw
    also holds genetic variance along the PCs;
  * direct_pcs (the probands' own PCs next to parental ones): the split into pc_direct and
    pc_var adds up to the total, HE's pc_direct is the dense formula, and over draws a direct
    effect along ancestry lands in pc_direct while an environment of the parents' ancestry
    lands in pc_var; parental_pcs projects the mid-parent genotypes;
  * fixed_effect_variance on a hand example, and its standard error calibrated over draws;
    input errors.

    python3 tests/api/test_rdr_api.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import he, rdr  # noqa: E402


def _structured(n, m, seed, fst=0.1):
    """RDR matrices of a two-deme sample (offspring and true parents), standardized as
    falconer.grm.rdr, with the standardized genotypes and the deme labels."""
    rng = np.random.default_rng(seed)
    deme = (np.arange(n) % 2).astype(float)
    p0 = rng.uniform(0.1, 0.9, m)
    d = rng.normal(0, np.sqrt(fst * p0 * (1 - p0)), m)
    p = np.clip(p0[None, :] + np.where(deme[:, None] > 0, d, -d), 0.02, 0.98)
    mo = rng.binomial(2, p).astype(float)
    fa = rng.binomial(2, p).astype(float)
    xo = rng.binomial(1, mo / 2) + rng.binomial(1, fa / 2)
    g = mo + fa
    po, pp = xo.mean(0) / 2, g.mean(0) / 4
    Zo = (xo - 2 * po) / np.sqrt(2 * po * (1 - po))
    Zp = (g - 4 * pp) / np.sqrt(2 * pp * (1 - pp))
    Ks = [Zo @ Zo.T / m, Zp @ Zp.T / (2 * m), (Zo @ Zp.T + Zp @ Zo.T) / (2 * m)]
    return Ks, Zo, Zp, deme


def _pcs(Zo, k):
    U, s, _ = np.linalg.svd(Zo - Zo.mean(0), full_matrices=False)
    return U[:, :k] * s[:k]


def _hat_c(C):
    Cc = C - C.mean(0)
    return Cc @ np.linalg.pinv(Cc)


def _draw(Zo, Zp, deme, rng, theta=(0.4, 0.1), s=0.0, ve=0.5):
    n, m = Zo.shape
    y = Zo @ rng.normal(0, np.sqrt(theta[0] / m), m) + Zp @ rng.normal(0, np.sqrt(theta[1] / (2 * m)), m)
    a = (deme - deme.mean()) / deme.std()
    return y + np.sqrt(s) * a + rng.normal(0, np.sqrt(ve - s), n)


def test_he_fixed_matches_dense():
    n = 300
    Ks, Zo, Zp, deme = _structured(n, 400, 1)
    rng = np.random.default_rng(2)
    y = _draw(Zo, Zp, deme, rng, s=0.05)
    C = _pcs(Zo, 4)
    r = rdr.fit(Ks, y, C, method='he')
    ref = he.fit(Ks, y, C)
    np.testing.assert_allclose(r.var, ref.var, rtol=1e-6, atol=1e-8)
    V = sum(r.var[k] * Ks[k] for k in range(3)) + r.var[3] * np.eye(n)
    H = _hat_c(C)
    want = (y @ H @ y - np.trace(H @ V)) / n
    assert abs(r.pc_var - want) < 1e-5 * max(1.0, abs(want)), (r.pc_var, want)
    assert abs(r.pc_var_raw - y @ H @ y / n) < 1e-6
    assert abs(r.v_nondirect - (r.var[1] + r.var[2] + r.pc_var)) < 1e-10
    assert r.v_direct == r.var[0]
    assert r.get('pc_var').estimate == r.pc_var and np.isfinite(r.pc_var_se) and r.pc_var_se > 0
    assert r.components == ['o', 'p', 'op'] and r.direct == ['o'] and r.nondirect == ['p', 'op']
    # other covariates: the dense OLS formula
    X = np.column_stack([rng.standard_normal(n), deme + rng.standard_normal(n)])
    r2 = rdr.fit(Ks, y, C, X, method='he')
    A = np.column_stack([np.ones(n), X, C])
    Ai = np.linalg.inv(A.T @ A)
    b = Ai @ A.T @ y
    V2 = sum(r2.var[k] * Ks[k] for k in range(3)) + r2.var[3] * np.eye(n)
    Sb = (Ai @ A.T @ V2 @ A @ Ai)[3:, 3:]
    Cc = C - C.mean(0)
    S = Cc.T @ Cc / n
    want2 = b[3:] @ S @ b[3:] - np.trace(S @ Sb)
    assert abs(r2.pc_var - want2) < 1e-5 * max(1.0, abs(want2)), (r2.pc_var, want2)
    np.testing.assert_allclose(r2.var, he.fit(Ks, y, np.column_stack([X, C])).var, rtol=1e-6, atol=1e-8)


def test_reml_fixed_matches_gls():
    n = 300
    Ks, Zo, Zp, deme = _structured(n, 400, 3)
    rng = np.random.default_rng(4)
    y = _draw(Zo, Zp, deme, rng, s=0.05)
    C = _pcs(Zo, 3)
    r = rdr.fit(Ks, y, C, method='reml', solver='direct', double=True)
    V = sum(r.var[k] * Ks[k] for k in range(3)) + r.var[3] * np.eye(n)
    A = np.column_stack([np.ones(n), C])
    Vi = np.linalg.inv(V)
    W = np.linalg.inv(A.T @ Vi @ A)
    b = W @ A.T @ Vi @ y
    np.testing.assert_allclose(r.pc_beta, b[1:], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(r.pc_beta_cov, W[1:, 1:], rtol=1e-3, atol=1e-8)
    want = rdr.fixed_effect_variance(C, b[1:], W[1:, 1:])[0]
    assert abs(r.pc_var - want) < 1e-3 * max(1e-2, abs(want)), (r.pc_var, want)
    assert abs(r.v_nondirect - (r.var[1] + r.var[2] + r.pc_var)) < 1e-10


def test_without_pcs():
    n = 200
    Ks, Zo, Zp, deme = _structured(n, 300, 5)
    y = _draw(Zo, Zp, deme, np.random.default_rng(6))
    for method in ('he', 'reml'):
        r = rdr.fit(Ks, y, None, method=method)
        assert r.pc_var == 0.0 and r.pc_var_raw == 0.0 and r.n_pcs == 0
        assert abs(r.v_nondirect - (r.var[1] + r.var[2])) < 1e-12
        se = np.sqrt(r.fit.cov[1, 1] + r.fit.cov[2, 2] + 2 * r.fit.cov[1, 2])
        assert abs(r.v_nondirect_se - se) < 1e-10


def test_random_pc_component():
    n = 300
    Ks, Zo, Zp, deme = _structured(n, 400, 7)
    y = _draw(Zo, Zp, deme, np.random.default_rng(8), s=0.05)
    C = _pcs(Zo, 4)
    for method in ('he', 'reml'):
        r = rdr.fit(Ks, y, C, method=method, pc_effect='random')
        assert r.fit.components == ['o', 'p', 'op', 'pc']
        assert abs(r.pc_var - r.fit.var[3]) < 1e-12 and np.isnan(r.pc_var_raw)
        assert abs(r.v_nondirect - (r.fit.var[1] + r.fit.var[2] + r.fit.var[3])) < 1e-10
        assert len(r.var) == 4 and abs(r.var[3] - r.fit.var[4]) < 1e-12
    Kpc = _hat_c(C) * (n / 4)
    assert abs(np.trace(Kpc) / n - 1) < 1e-10 and np.abs(Kpc.sum(1)).max() < 1e-8
    # missing values: rows dropped consistently
    y2 = y.copy()
    y2[:5] = np.nan
    r = rdr.fit(Ks, y2, C, method='he', pc_effect='random')
    assert r.n == n - 5 and np.array_equal(r.individuals, np.arange(5, n))


def test_expectation_recovers_environment():
    """Over phenotype draws, HE's pc_var averages to the ancestry environment's variance
    (and to ~0 without it); pc_var_raw is larger by the genetic variance along the PCs."""
    n, D = 400, 150
    Ks, Zo, Zp, deme = _structured(n, 500, 9, fst=0.15)
    C = _pcs(Zo, 2)
    rng = np.random.default_rng(10)
    out = {}
    for s in (0.0, 0.1):
        pv, raw, vo, nd = [], [], [], []
        for _ in range(D):
            r = rdr.fit(Ks, _draw(Zo, Zp, deme, rng, s=s), C, method='he')
            pv.append(r.pc_var)
            raw.append(r.pc_var_raw)
            vo.append(r.v_direct)
            nd.append(r.v_nondirect)
        out[s] = [np.mean(x) for x in (pv, raw, vo, nd)] + [np.std(pv) / np.sqrt(D)]
    m0, raw0, _, _, se0 = out[0.0]
    m1, raw1, _, nd1, se1 = out[0.1]
    assert abs(m0) < 4 * se0 + 0.005, out
    assert abs(m1 - 0.1) < 4 * se1 + 0.01, out
    assert raw0 > m0 + 0.02 and raw1 > m1 + 0.02, out   # genetic variance along the PCs


def _admixed(n, m, seed, fst=0.2):
    """RDR matrices of an admixed sample: each parent has its own ancestry share q in (0, 1)
    between two source populations, so the probands' PC positions vary within families
    (segregation).  Returns the matrices, the PC axes' scores of the probands and of the
    mid-parents (on the probands' axes and standardization), a direct ancestry score of the
    probands (their genotypes on the allele-frequency difference) and the parents' mean q."""
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.2, 0.8, m)
    d = rng.normal(0, np.sqrt(fst * p0 * (1 - p0)), m)
    pa, pb = np.clip(p0 + d, 0.02, 0.98), np.clip(p0 - d, 0.02, 0.98)
    qm, qf = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    mo = rng.binomial(2, qm[:, None] * pa + (1 - qm[:, None]) * pb).astype(float)
    fa = rng.binomial(2, qf[:, None] * pa + (1 - qf[:, None]) * pb).astype(float)
    xo = (rng.binomial(1, mo / 2) + rng.binomial(1, fa / 2)).astype(float)
    g = mo + fa
    po, pp = xo.mean(0) / 2, g.mean(0) / 4
    sd = np.sqrt(2 * po * (1 - po))
    Zo = (xo - 2 * po) / sd
    Zp = (g - 4 * pp) / np.sqrt(2 * pp * (1 - pp))
    Ks = [Zo @ Zo.T / m, Zp @ Zp.T / (2 * m), (Zo @ Zp.T + Zp @ Zo.T) / (2 * m)]
    _, _, Vt = np.linalg.svd(Zo - Zo.mean(0), full_matrices=False)
    L = Vt.T / np.sqrt(m)
    pro, mid = Zo @ L, ((g / 2 - 2 * po) / sd) @ L
    u = Zo @ (pa - pb)
    return Ks, Zo, Zp, pro, mid, (u - u.mean()) / u.std(), (qm + qf) / 2


def test_direct_pcs_dense():
    """With direct_pcs, the PC variance splits into pc_direct (the probands' PCs alone) and
    pc_var (the rest), which add up to the total of a fit with all the PC columns as pcs; HE's
    pc_direct is the dense OLS formula; v_direct and v_nondirect take the two parts."""
    n = 300
    Ks, Zo, Zp, pro, mid, u, q = _admixed(n, 400, 21)
    rng = np.random.default_rng(22)
    y = (Zo @ rng.normal(0, np.sqrt(0.4 / 400), 400) + 0.3 * u + 0.25 * (q - q.mean()) / q.std()
         + rng.normal(0, 0.7, n))
    C, D = mid[:, :3], pro[:, :3]
    for method, kw in (('he', {}), ('reml', dict(solver='direct', double=True))):
        r = rdr.fit(Ks, y, C, direct_pcs=D, method=method, **kw)
        t = rdr.fit(Ks, y, np.column_stack([C, D]), method=method, **kw)
        np.testing.assert_allclose(r.var, t.var, rtol=1e-6, atol=1e-8)
        assert abs(r.pc_direct + r.pc_var - t.pc_var) < 1e-6 * max(1.0, abs(t.pc_var)), method
        assert abs(r.v_direct - (r.var[0] + r.pc_direct)) < 1e-12
        assert abs(r.v_nondirect - (r.var[1] + r.var[2] + r.pc_var)) < 1e-12
        assert r.n_direct_pcs == 3 and r.n_pcs == 3 and r.pc_direct_se > 0
        assert r.get('pc_direct').estimate == r.pc_direct
        if method == 'he':
            A = np.column_stack([np.ones(n), C, D])
            Ai = np.linalg.inv(A.T @ A)
            b = Ai @ A.T @ y
            V = sum(r.var[k] * Ks[k] for k in range(3)) + r.var[3] * np.eye(n)
            Sb = (Ai @ A.T @ V @ A @ Ai)[4:, 4:]
            Dc = D - D.mean(0)
            S = Dc.T @ Dc / n
            want = b[4:] @ S @ b[4:] - np.trace(S @ Sb)
            assert abs(r.pc_direct - want) < 1e-6 * max(1.0, abs(want)), (r.pc_direct, want)


def test_direct_pcs_expectation():
    """Over phenotype draws (HE, admixed sample): a direct effect along ancestry (the probands'
    genotypes on the allele-frequency difference) is returned to the direct total through
    pc_direct, while an environment of the parents' ancestry goes to pc_var, not pc_direct."""
    n, m, D = 400, 400, 120
    Ks, Zo, Zp, pro, mid, u, q = _admixed(n, m, 23)
    a = (q - q.mean()) / q.std()
    C, Dp = mid[:, :2], pro[:, :2]
    rng = np.random.default_rng(24)
    out = {}
    for lab, sd, se_ in (('direct', 0.05, 0.0), ('env', 0.0, 0.05)):
        pd_, pv = [], []
        for _ in range(D):
            y = (Zo @ rng.normal(0, np.sqrt(0.4 / m), m) + Zp @ rng.normal(0, np.sqrt(0.1 / (2 * m)), m)
                 + np.sqrt(sd) * u + np.sqrt(se_) * a + rng.normal(0, np.sqrt(0.5 - sd - se_), n))
            r = rdr.fit(Ks, y, C, direct_pcs=Dp, method='he')
            pd_.append(r.pc_direct)
            pv.append(r.pc_var)
        out[lab] = (np.mean(pd_), np.std(pd_) / np.sqrt(D), np.mean(pv), np.std(pv) / np.sqrt(D))
    md, sed, mv, sev = out['direct']
    assert abs(md - 0.05) < 4 * sed + 0.01 and abs(mv) < 4 * sev + 0.01, out
    md, sed, mv, sev = out['env']
    assert abs(md) < 4 * sed + 0.01 and abs(mv - 0.05) < 4 * sev + 0.01, out


def test_pc_direct_identification_flag():
    """pc_direct's identification flag (diagnostics['pc_direct_identification']): the noise floor of
    its standard error against the total variance.  Not flagged with exact parents in an admixed
    sample; flagged when the parental PCs are (nearly) a function of the probands' own, as for
    lone probands with imputed parents; the flag changes no estimate; the message goes to the log
    (and to a RuntimeWarning when there is no log)."""
    import warnings
    n, m = 400, 400
    Ks, Zo, Zp, pro, mid, u, q = _admixed(n, m, 41)
    y = _draw(Zo, Zp, (q > 0.5).astype(float), np.random.default_rng(42))
    C, D = mid[:, :2], pro[:, :2]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        ok = rdr.fit(Ks, y, C, direct_pcs=D, method='he')
    ident = ok.diagnostics['pc_direct_identification']
    assert not ident['poorly_identified'] and ident['message'] is None
    assert 0 < ident['se_floor'] <= ident['se'] * 1.0001 and ident['ratio'] < 1.0
    assert len(ident['within_family_share']) == 2 and ident['total'] > 0
    # parental PCs that are a function of the probands' own (lone probands, imputed parents)
    rng = np.random.default_rng(43)
    Pl = 0.5 * D + 1e-4 * D.std(0) * rng.standard_normal(D.shape)
    msgs = []
    bad = rdr.fit(Ks, y, Pl, direct_pcs=D, method='he', log=msgs.append)
    ib = bad.diagnostics['pc_direct_identification']
    assert ib['poorly_identified'] and ib['ratio'] > 1.0 and ib['se_floor'] > ib['max_ratio'] * ib['total']
    assert ib['message'] in msgs and ib['message'] in bad.messages
    assert 'pc_total' in ib['message'] and 'pc_within_family' in ib['message']
    assert max(ib['within_family_share']) < 1e-4, ib['within_family_share']
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        rdr.fit(Ks, y, Pl, direct_pcs=D, method='he')
    assert any(issubclass(x.category, RuntimeWarning) and 'poorly identified' in str(x.message) for x in w)
    # the threshold and the helper itself; the estimate does not depend on the flag
    M = np.diag([0.5, 0.5])
    Sig = np.diag([0.2, 0.2]) ** 2
    lo = rdr.pc_direct_identification(M, Sig, 1.0, 0.0, 0.1)
    hi = rdr.pc_direct_identification(M, Sig, 1.0, 0.0, 0.1, max_ratio=0.01)
    assert abs(lo['se_floor'] - np.sqrt(2 * 2 * (0.5 * 0.04) ** 2)) < 1e-12
    assert not lo['poorly_identified'] and hi['poorly_identified']
    pc_total = bad.pc_total
    again = rdr.fit(Ks, y, Pl, direct_pcs=D, method='he', log=lambda *a: None)
    assert again.pc_total == pc_total and again.pc_direct == bad.pc_direct


def test_pc_direct_flag_discrete_demes():
    """Two discrete demes, small sample: the deme PC hardly varies within families, pc_direct
    is flagged (one message in the log)."""
    n, m = 300, 400
    rng = np.random.default_rng(31)
    deme = (np.arange(n) % 2).astype(float)
    p0 = rng.uniform(0.2, 0.8, m)
    d = rng.normal(0, np.sqrt(0.1 * p0 * (1 - p0)), m)
    p = np.clip(p0[None, :] + np.where(deme[:, None] > 0, d, -d), 0.02, 0.98)
    mo, fa = rng.binomial(2, p).astype(float), rng.binomial(2, p).astype(float)
    xo = (rng.binomial(1, mo / 2) + rng.binomial(1, fa / 2)).astype(float)
    po = xo.mean(0) / 2
    sd = np.sqrt(2 * po * (1 - po))
    Zo = (xo - 2 * po) / sd
    _, _, Vt = np.linalg.svd(Zo - Zo.mean(0), full_matrices=False)
    L = Vt[:2].T / np.sqrt(m)
    pro, mid = Zo @ L, (((mo + fa) / 2 - 2 * po) / sd) @ L
    Ks, _, _, _ = _structured(n, m, 32)
    y = rng.standard_normal(n) + deme
    msgs = []
    r = rdr.fit(Ks, y, mid, direct_pcs=pro, method='he', log=msgs.append)
    ident = r.diagnostics['pc_direct_identification']
    assert ident['poorly_identified'] and ident['se_floor'] <= ident['se'] * 1.0001
    assert sum('poorly identified' in x for x in msgs) == 1


def test_min_segregation():
    """The diagnostic option min_segregation (off by default): a proband PC that hardly varies
    within families (two discrete demes: the deme PC) is left out of direct_pcs, its variance
    staying parental; admixed PCs are kept."""
    n, m = 300, 400
    rng = np.random.default_rng(31)
    deme = (np.arange(n) % 2).astype(float)
    p0 = rng.uniform(0.2, 0.8, m)
    d = rng.normal(0, np.sqrt(0.1 * p0 * (1 - p0)), m)
    p = np.clip(p0[None, :] + np.where(deme[:, None] > 0, d, -d), 0.02, 0.98)
    mo, fa = rng.binomial(2, p).astype(float), rng.binomial(2, p).astype(float)
    xo = (rng.binomial(1, mo / 2) + rng.binomial(1, fa / 2)).astype(float)
    po = xo.mean(0) / 2
    sd = np.sqrt(2 * po * (1 - po))
    Zo = (xo - 2 * po) / sd
    _, _, Vt = np.linalg.svd(Zo - Zo.mean(0), full_matrices=False)
    L = Vt[:2].T / np.sqrt(m)
    pro, mid = Zo @ L, (((mo + fa) / 2 - 2 * po) / sd) @ L
    share = rdr.within_family_share(pro, mid)
    assert share[0] < 0.01 and share[1] > 0.1, share
    Ks, _, _, _ = _structured(n, m, 32)
    y = rng.standard_normal(n) + deme
    r = rdr.fit(Ks, y, mid, direct_pcs=pro, method='he', min_segregation=0.01)
    assert r.n_direct_pcs == 1 and any('left out' in x for x in r.messages), r.messages
    # the second probands' column is the second PC axis: the deviation parts still pair it
    assert np.isfinite(r.pc_seg_direct)
    r0 = rdr.fit(Ks, y, mid, direct_pcs=pro, method='he')
    assert r0.n_direct_pcs == 2
    # unidentified, not cut off: the deme PC's direct part has a large standard error, and it
    # is strongly negatively correlated with the non-direct part
    assert r0.pc_direct_se > 5 * r0.pc_seg_direct_se, (r0.pc_direct_se, r0.pc_seg_direct_se)
    assert r0.pc_split_corr < -0.5, r0.pc_split_corr
    _, _, _, pro2, mid2, _, _ = _admixed(300, 300, 33)
    assert (rdr.within_family_share(pro2[:, :2], mid2[:, :2]) > 0.01).all()


def test_deviation_parts():
    """The deviation parametrization (pc_seg_*) equals the fit with the probands' PCs replaced
    by C - P (same column space, so the same total), its parts add up to pc_total, and every part
    has a standard error."""
    Ks, _, _, pro, mid, _, _ = _admixed(300, 300, 41)
    rng = np.random.default_rng(42)
    y = rng.standard_normal(300) + 2 * mid[:, 0] + pro[:, 1]
    for method in ('he', 'reml'):
        r = rdr.fit(Ks, y, mid[:, :2], direct_pcs=pro[:, :2], method=method)
        r2 = rdr.fit(Ks, y, mid[:, :2], direct_pcs=pro[:, :2] - mid[:, :2], method=method)
        np.testing.assert_allclose(r.pc_total, r2.pc_total, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(r.pc_seg_direct, r2.pc_direct, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(r.pc_seg_parental, r2.pc_parental, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(r.pc_seg_cross, r2.pc_cross, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(r.pc_seg_direct_se, r2.pc_direct_se, rtol=1e-5, atol=1e-8)
        np.testing.assert_allclose(r.pc_seg_direct + r.pc_seg_parental + r.pc_seg_cross,
                                   r.pc_total, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(r.pc_var + r.pc_direct, r.pc_total, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(r.pc_parental + r.pc_cross, r.pc_var, rtol=1e-9, atol=1e-12)
        # (a standard error is 0 where the fitted covariance of the effects is indefinite, as
        # with HE's negative components on this small sample)
        for nm in ('pc_parental_se', 'pc_cross_se', 'pc_total_se', 'pc_seg_direct_se',
                   'pc_seg_parental_se', 'pc_seg_cross_se'):
            assert np.isfinite(getattr(r, nm)) and getattr(r, nm) >= 0, nm
        assert r.pc_seg_direct_se > 0 and r.pc_direct_se > 0
        assert 'pc_seg_direct' in [e.name for e in r.table()]
    # more probands' columns than parental ones: no pairing, no deviation parts
    r3 = rdr.fit(Ks, y, mid[:, :1], direct_pcs=pro[:, :2], method='he')
    assert np.isnan(r3.pc_seg_direct) and np.isfinite(r3.pc_direct)


def test_parental_pcs():
    """parental_pcs projects the parental sum / 2 onto the PCA's components."""
    from falconer import pca
    rng = np.random.default_rng(25)
    G = rng.binomial(2, rng.uniform(0.1, 0.9, 300), (120, 300)).astype(float)
    r = pca.pca(G, 3, 'exact')
    S = G[:40] + G[40:80]
    np.testing.assert_allclose(rdr.parental_pcs(r, S), r.project(S / 2), atol=1e-12)
    np.testing.assert_allclose(rdr.parental_pcs(r, S), (r.scores[:40] + r.scores[40:80]) / 2, atol=1e-9)


def test_parental_pcs_negative_rounding():
    """An imputed parental sum is an expectation: rounding that leaves an exact 0 just below 0
    must not turn the cell into a missing one (mean-imputed by PCAResult.project's default),
    and a negative linear prediction is projected as it is (linearity); only NaN is missing."""
    from falconer import pca
    rng = np.random.default_rng(26)
    G = rng.binomial(2, rng.uniform(0.05, 0.5, 300), (120, 300)).astype(float)
    r = pca.pca(G, 3, 'exact')
    S = G[:40] + G[40:80]
    noisy = np.where(S == 0, -1e-7, S)                    # float rounding of exact zeros
    assert (noisy < 0).sum() > 100
    np.testing.assert_allclose(rdr.parental_pcs(r, noisy), rdr.parental_pcs(r, S), atol=1e-8)
    # the default projection would mean-impute those cells: a visible error
    assert np.abs(r.project(noisy / 2) - rdr.parental_pcs(r, S)).max() > 1e-3
    # linear in the sum, negative values included
    A = S - 0.3
    np.testing.assert_allclose(rdr.parental_pcs(r, A),
                               rdr.parental_pcs(r, S) - r.project(np.full((1, 300), 0.15),
                                                                  negative_missing=False)
                               + r.project(np.zeros((1, 300)), negative_missing=False), atol=1e-9)
    # NaN is still missing: the cell contributes 0 (the fit mean)
    Sn = S.copy()
    Sn[0, 5] = np.nan
    Sm = S.copy()
    Sm[0, 5] = 2.0 * 2.0 * r.freq[5]                      # parental sum at the fit mean
    np.testing.assert_allclose(rdr.parental_pcs(r, Sn), rdr.parental_pcs(r, Sm), atol=1e-12)


def test_fixed_effect_variance_hand():
    C = np.array([[0.0], [1.0], [2.0], [3.0]])
    est, se, raw = rdr.fixed_effect_variance(C, [2.0], [[0.25]])
    S = 1.25                                    # population variance of 0..3
    assert abs(raw - 4 * S) < 1e-12 and abs(est - (4 * S - 0.25 * S)) < 1e-12
    noise = (S * 0.25) ** 2                     # tr(S Sig S Sig)
    signal = 2 * S * 0.25 * S * 2 - noise       # b'S Sig S b, estimated without bias
    assert abs(se - np.sqrt(4 * signal + 2 * noise)) < 1e-12


def test_fixed_effect_variance_se_calibrated():
    """Over draws of beta-hat ~ N(beta, Sig): at beta = 0 the median standard error is the
    sampling SD (the plug-in was sqrt(3) times too large there); with a clear signal the
    root-mean-square standard error is the sampling SD."""
    rng = np.random.default_rng(3)
    C = rng.standard_normal((400, 3)) @ np.diag([1.0, 0.5, 0.2])
    Cc = C - C.mean(axis=0)
    S = Cc.T @ Cc / len(C)
    Sig = np.diag([0.04, 0.09, 0.25])
    for beta, stat in ((np.zeros(3), np.median), (np.array([1.0, 0.5, 0.3]),
                                                  lambda x: np.sqrt(np.mean(x ** 2)))):
        sd = np.sqrt(4 * beta @ S @ Sig @ S @ beta + 2 * np.trace(S @ Sig @ S @ Sig))
        b = beta + rng.multivariate_normal(np.zeros(3), Sig, size=4000)
        out = np.array([rdr.fixed_effect_variance(C, bi, Sig) for bi in b])
        assert abs(out[:, 0].std() / sd - 1) < 0.06
        assert abs(stat(out[:, 1]) / sd - 1) < 0.06, (stat(out[:, 1]), sd)


def test_errors():
    n = 60
    Ks, Zo, Zp, deme = _structured(n, 100, 11)
    y = _draw(Zo, Zp, deme, np.random.default_rng(12))
    for kw in (dict(method='ml'), dict(pc_effect='both'), dict(direct=(0,), nondirect=(0, 1))):
        try:
            rdr.fit(Ks, y, _pcs(Zo, 2), **kw)
        except ValueError:
            pass
        else:
            raise AssertionError('no error for %s' % kw)
    try:
        rdr.fit(Ks, y, np.zeros((n - 1, 2)))
    except ValueError:
        pass
    else:
        raise AssertionError('no error for misaligned pcs')
    C = _pcs(Zo, 2)
    for args, kw in (((None,), dict(direct_pcs=C)), ((C,), dict(direct_pcs=C[:-1])),
                     ((C,), dict(direct_pcs=C, pc_effect='random'))):
        try:
            rdr.fit(Ks, y, *args, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError('no error for direct_pcs %s' % sorted(kw))


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)


def _sparse_lr_toy(n=80, seed=7):
    """Three sparse components with a low-rank part on their unstored pairs, their dense
    equivalents, PCs and a phenotype."""
    import scipy.sparse as sps
    rng = np.random.default_rng(seed)
    ii, xx = np.triu_indices(n, 1)
    sparse, dense, lr = [], [], []
    for k in range(3):
        st = rng.random(ii.size) < 0.15
        v = rng.normal(0.3, 0.2, int(st.sum()))
        U, V = rng.uniform(0.0, 0.3, (n, 1)), rng.uniform(0.0, 0.3, (n, 1))
        S = sps.coo_matrix((np.r_[v, v, np.ones(n)], (np.r_[ii[st], xx[st], np.arange(n)],
                                                      np.r_[xx[st], ii[st], np.arange(n)])),
                           shape=(n, n)).tocsr()
        F = 0.5 * (U @ V.T + V @ U.T)
        D = np.where(S.toarray() != 0, S.toarray(), F)
        np.fill_diagonal(D, 1.0)
        sparse.append(S)
        dense.append(D)
        lr.append((U, V))
    C = rng.normal(size=(n, 2))
    y = rng.normal(size=n) + C @ np.array([0.5, -0.3])
    return sparse, dense, lr, C, y


def test_sparse_missing_rows_subset_the_pair_sets():
    """rdr.fit on sparse matrices with a missing phenotype: pairs (focal mask or (i, x)),
    exclude_within and exclude_pairs follow the rows used, as a fit on those rows alone."""
    import scipy.sparse as sps
    sparse, dense, lr, C, y = _sparse_lr_toy(n=60, seed=3)
    n = y.size
    y = y.copy()
    y[0] = np.nan
    used = np.arange(1, n)
    sub = [S[used][:, used] for S in sparse]
    rng = np.random.default_rng(1)
    focal = rng.random(n) < 0.6
    fam = np.arange(n) // 3
    ex = (np.array([1, 4, 0]), np.array([2, 7, 5]))           # pair (0, 5) has a dropped member
    a = rdr.fit(sparse, y, method='he', pairs=focal, exclude_within=fam, exclude_pairs=ex,
                groups=fam)
    b = rdr.fit(sub, y[used], method='he', pairs=focal[used], exclude_within=fam[used],
                exclude_pairs=(np.array([0, 3]), np.array([1, 6])), groups=fam[used])
    np.testing.assert_allclose(a.var, b.var, rtol=1e-10)
    np.testing.assert_allclose(a.var_se, b.var_se, rtol=1e-10)
    pi, px = np.triu_indices(30, 1)                       # pairs of the first 30 rows
    a = rdr.fit(sparse, y, method='he', pairs=(pi, px))
    k = pi > 0                                              # row 0 has no phenotype
    b = rdr.fit(sub, y[used], method='he', pairs=(pi[k] - 1, px[k] - 1))
    np.testing.assert_allclose(a.var, b.var, rtol=1e-10)


def test_sparse_low_rank_pc_effects_match_dense():
    """rdr.fit on sparse matrices with a low-rank part and PCs: the PC effects' covariance (and
    so pc_var's standard error) uses the whole matrices, low-rank part included, as the same
    matrices stored densely do."""
    import scipy.sparse as sps
    sparse, dense, lr, C, y = _sparse_lr_toy()
    a = rdr.fit(sparse, y, pcs=C, method='he', low_rank=lr)
    b = rdr.fit([sps.csr_matrix(D) for D in dense], y, pcs=C, method='he')
    np.testing.assert_allclose(a.var, b.var, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(a.pc_var, b.pc_var, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(a.pc_var_se, b.pc_var_se, rtol=1e-8, atol=1e-10)


def test_ols_pc_effects_keeps_small_scale_independent_columns():
    """The PC columns kept by the sparse fit's OLS step: an exact duplicate of an earlier column
    is dropped, an independent column is kept however small its scale against the others
    (the tolerance is relative to each column's own norm)."""
    import scipy.sparse as sps
    from falconer.he_pairs import SparseGRMs
    rng = np.random.default_rng(2)
    n = 50
    G = SparseGRMs([sps.identity(n, format='csr')])
    X = 1e3 * rng.normal(size=(n, 1))
    pc = rng.normal(size=n)
    C = np.column_stack([pc, pc, 1e-9 * rng.normal(size=n)])   # duplicate, then tiny scale
    y = rng.normal(size=n)
    beta, cov, cols = rdr._ols_pc_effects(G, y, X, C, np.array([0.5, 0.5]), 1)
    assert cols.tolist() == [0, 2]
    assert beta.shape == (2,) and cov.shape == (2, 2)
