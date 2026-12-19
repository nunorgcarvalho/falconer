#!/usr/bin/env python3
"""Exactly dependent covariate columns: every orthonormal covariate basis must span the
column space of the covariates.

An unpivoted QR followed by Q[:, |diag R| > tol] loses part of an independent column that
follows a dependent one (for [1, 1, x] about 6% of x stays unprojected).  The sites now
select the independent columns and re-factor them (falconer._linalg, fastgreml.linalg).

    python3 tests/api/test_audit_rank_qr.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402


def _dependent_design(n=50, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    return np.column_stack([np.ones(n), np.ones(n), x]), x


def _resid(Q, x):
    return np.linalg.norm(x - Q @ (Q.T @ x)) / np.linalg.norm(x)


def test_helpers():
    from falconer._linalg import orthonormal_basis
    from falconer._tools import import_tool
    fl = import_tool('fastgreml', 'linalg')
    A, x = _dependent_design()
    for f in (orthonormal_basis, fl.orthonormal_basis):
        Q, R, keep = f(A)
        assert keep.tolist() == [True, False, True]
        assert _resid(Q, x) < 1e-12
        assert np.allclose(Q @ R, A[:, keep])


def test_he_cross_bases():
    from falconer import he_cross
    A, x = _dependent_design()
    U, cols = he_cross._build_bases(np.ones((A.shape[0], 1)), A)
    assert cols == [2]
    assert _resid(U, x) < 1e-12


def test_fgwas_reml_sibship():
    from falconer import fgwas
    rng = np.random.default_rng(1)
    sizes = rng.integers(1, 4, size=60)
    starts = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    n = int(starts[-1])
    x = rng.standard_normal(n)
    y = 0.8 * x + np.repeat(rng.standard_normal(sizes.size), sizes) + rng.standard_normal(n)
    ref = fgwas.reml_sibship(y, np.column_stack([np.ones(n), x]), starts)
    dup = fgwas.reml_sibship(y, np.column_stack([np.ones(n), np.ones(n), x]), starts)
    assert abs(ref['h'] - dup['h']) < 1e-6
    assert abs(ref['loglik'] - dup['loglik']) < 1e-6


def test_fastgreml_pc_bases():
    from falconer._tools import import_tool
    multishift = import_tool('fastgreml', 'multishift')
    reml = import_tool('fastgreml', 'reml')
    A, x = _dependent_design()
    Q = multishift._orthonormalize_pcs(A, A.shape[0])
    assert Q.shape[1] == 2 and _resid(Q, x) < 1e-12
    Q = reml._orthonormalize_hutch_pcs(A, A.shape[0], 10)
    assert Q.shape[1] == 2 and _resid(Q, x) < 1e-12


def test_rdr_ols_pc_effects_columns():
    """rdr._ols_pc_effects keeps the independent PC columns (a dependent one, and a small-scale
    independent one, as the plain |diag R| test of the unpivoted QR did) and its effects are the
    OLS ones on [1, X, kept PCs]."""
    from falconer.rdr import _ols_pc_effects

    class Dense:
        K, names = 1, ['g']

        def __init__(self, Kmat):
            self.Kmat = Kmat

        def symv(self, k, A):
            return self.Kmat @ A

    rng = np.random.default_rng(1)
    n = 80
    X = rng.standard_normal((n, 1))
    C = rng.standard_normal((n, 4))
    C[:, 2] = 2 * C[:, 0] - C[:, 1]          # dependent on the earlier PCs
    C[:, 3] *= 1e-8                          # small scale, independent
    y = rng.standard_normal(n)
    var = np.array([0.4, 0.6])
    beta, cov, kept = _ols_pc_effects(Dense(np.eye(n)), y, X, C, var, 1)
    assert list(kept) == [0, 1, 3]
    A = np.column_stack([np.ones(n), X, C[:, [0, 1, 3]]])
    ref = np.linalg.lstsq(A, y, rcond=None)[0][2:]
    np.testing.assert_allclose(beta, ref, rtol=1e-6, atol=1e-8 * 1e0)
    assert cov.shape == (3, 3) and np.all(np.isfinite(cov))


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
