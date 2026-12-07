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
  * fixed_effect_variance on a hand example; input errors.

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


def test_fixed_effect_variance_hand():
    C = np.array([[0.0], [1.0], [2.0], [3.0]])
    est, se, raw = rdr.fixed_effect_variance(C, [2.0], [[0.25]])
    S = 1.25                                    # population variance of 0..3
    assert abs(raw - 4 * S) < 1e-12 and abs(est - (4 * S - 0.25 * S)) < 1e-12
    assert abs(se - np.sqrt(4 * 2 * S * 0.25 * S * 2 + 2 * (S * 0.25) ** 2)) < 1e-12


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


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)
