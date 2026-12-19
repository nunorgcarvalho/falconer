#!/usr/bin/env python3
"""REML fixes from the math audit (falconer.reml, fastgreml.reml and fastgreml.analysis).

  * falconer.reml: V must be positive definite and the components non-negative.  At true
    h2 = 1 on a rank-deficient kinship the Newton polish used to accept an indefinite V
    (ve < 0, h2 > 1), whose |V|-based likelihood looked larger.
  * delta-method SEs at the null: h2 at vg = 0 (falconer.reml) and r at a zero covariance
    (fastgreml.analysis._rg) use the unfactored gradient and are finite.
  * stochastic traces: the Monte-Carlo covariance of the gradient keeps the probe
    correlations and the dof rescaling, which makes it rank 1 for one GRM
    (theta' d tr = 0).
  * weighted mode with a BedGRM and control variates no longer crashes.

    python3 tests/api/test_audit_reml_fixes.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import geno, greml, reml  # noqa: E402
from falconer._tools import import_tool  # noqa: E402


def test_reml_positive_definite_at_h2_one():
    bad = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n, m = 30, 25
        G = rng.binomial(2, 0.5, (m, n)).astype(float)
        G = (G - G.mean(1, keepdims=True)) / G.std(1, keepdims=True).clip(1e-9)
        A = reml.kinship(G)
        y = G.T @ (rng.normal(size=m) * np.sqrt(1.0 / m))
        r = reml.reml(A, y)
        bad += (r['ve'] <= 0) or (r['hsq'] > 1) or (r['vg'] < 0)
    assert bad == 0, bad


def test_reml_h2_se_at_boundary():
    rng = np.random.default_rng(0)
    n, m = 300, 500
    Z = rng.standard_normal((n, m))
    K = Z @ Z.T / m
    for seed in range(20):
        r = reml.reml(K, np.random.default_rng(100 + seed).standard_normal(n))
        if r['vg'] == 0:
            break
    assert r['vg'] == 0
    assert np.isfinite(r['hsq_se'])
    assert abs(r['hsq_se'] - np.sqrt(r['cov'][0, 0]) / r['vp']) < 1e-12
    # away from the boundary it equals the factored form
    y = Z @ rng.normal(0, np.sqrt(0.5 / m), m) + rng.normal(0, np.sqrt(0.5), n)
    r = reml.reml(K, y)
    Vm, vg, vp = r['cov'], r['vg'], r['vp']
    old = r['hsq'] ** 2 * (Vm[0, 0] / vg ** 2 + Vm.sum() / vp ** 2 - 2 * (Vm[0, 0] + Vm[0, 1]) / (vg * vp))
    assert abs(r['hsq_se'] - np.sqrt(old)) < 1e-10


def test_rg_se_at_zero_covariance():
    analysis = import_tool('fastgreml', 'analysis')
    rng = np.random.default_rng(1)
    A = rng.standard_normal((3, 3))
    S = A @ A.T * 0.01                       # sampling covariance of (x1, x2, x12)
    args = lambda x12: (0.5, 0.7, x12, S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2])  # noqa: E731
    r, se = analysis._rg(*args(0.0))
    assert r == 0 and abs(se - np.sqrt(S[2, 2] / 0.35)) < 1e-12
    x12 = 0.2
    r, se = analysis._rg(*args(x12))
    g = np.array([-r / (2 * 0.5), -r / (2 * 0.7), 1 / np.sqrt(0.35)])
    assert abs(se - np.sqrt(g @ S @ g)) < 1e-12


def test_mc_covariance_rank_one_after_dof_rescaling():
    rml = import_tool('fastgreml', 'reml')
    seen = []
    orig = rml.Model.evaluate

    def spy(self, theta, *a, **k):
        ev = orig(self, theta, *a, **k)
        seen.append((np.array(theta, dtype=float), ev))
        return ev
    rng = np.random.default_rng(0)
    n, m = 300, 600
    G = rng.binomial(2, 0.3, (n, m)).astype(float)
    Z = (G - G.mean(0)) / G.std(0)
    K = Z @ Z.T / m
    y = Z @ (rng.normal(size=m) * np.sqrt(0.5 / m)) + rng.normal(size=n) * np.sqrt(0.5)
    rml.Model.evaluate = spy
    try:
        res = greml.fit([K], y, solver='pcg', n_probes=20, seed=0)
    finally:
        rml.Model.evaluate = orig
    theta, ev = seen[-1]
    C = ev['grad_mc_cov']
    assert C.shape == (2, 2)
    assert np.allclose(np.sqrt(np.diag(C)), ev['grad_mc_sd'])
    # theta' C theta = 0 (exactly, up to rounding) and the two errors are perfectly anticorrelated
    assert abs(theta @ C @ theta) < 1e-8 * (np.abs(theta) @ np.sqrt(np.diag(C))) ** 2
    assert C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]) < -0.999
    assert np.all(np.isfinite(res.mc_rel)) and np.all(res.mc_rel > 0)


def test_weighted_bedgrm_control_variates():
    rml = import_tool('fastgreml', 'reml')
    rng = np.random.default_rng(0)
    n, m = 200, 400
    G = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(float)
    bg = greml.BedGRM(geno.Bed.from_dosage(G), precision='float64', n_threads=1)
    y = rng.standard_normal(n)
    Q = np.ones((n, 1)) / np.sqrt(n)
    mod = rml.Model(bg, y[:, None], Q, n_probes=20, seed=0, control_variates=True, log=lambda *a: None)
    mod.set_data(y, rng.uniform(0.5, 2.0, n))
    ev = mod.evaluate(np.array([0.3, 1.0]))
    assert np.all(np.isfinite(ev['grad'])) and np.all(np.isfinite(ev['grad_mc_cov']))


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
