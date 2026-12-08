#!/usr/bin/env python3
"""The dense Haseman-Elston equations of the PC-aware downstream benchmark
(fam_impute/bench/pc_downstream.py, task BEN-2).

Checks:
  * the estimate from `HEEquations` on one phenotype equals `falconer.he.fit` (diagonal=False)
    on the same matrices, with only the intercept and with covariates, for a positive
    semi-definite set and for RDR's indefinite cross term;
  * the expected estimate is exact: with the fitted matrices equal to the true ones it returns
    the true variance components (M^-1 E[q] = theta), with and without covariates;
  * the rank-one term of the stratified phenotype equals q of that vector;
  * the PC variance parts of a phenotype draw (pc_direct with the probands' own PCs next to
    parental ones, the rest, the total) equal falconer.rdr.fit's (HE), and the expected form
    with Sigma = y y' gives the same values.
Simulated data only.

    python3 tests/api/test_fam_impute_pc_downstream.py        (or: pytest tests/api)
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
BENCH = os.path.join(ROOT, 'fam_impute', 'bench')
if BENCH not in sys.path:
    sys.path.insert(0, BENCH)

import numpy as np  # noqa: E402

_spec = importlib.util.spec_from_file_location('fam_impute_pc_downstream',
                                               os.path.join(BENCH, 'pc_downstream.py'))
pcd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pcd)


def _rdr_like(n, m, seed):
    """Three RDR-style matrices from random offspring and parental standardized genotypes."""
    rng = np.random.default_rng(seed)
    Zo = rng.standard_normal((n, m))
    Zp = 0.5 * Zo + rng.standard_normal((n, m))
    return [Zo @ Zo.T / m, Zp @ Zp.T / (2 * m), (Zo @ Zp.T + Zp @ Zo.T) / (2 * m)]


def test_equations_equal_he_fit():
    from falconer import he
    n = 150
    Ks = _rdr_like(n, 60, 1)
    rng = np.random.default_rng(2)
    y = rng.standard_normal(n)
    C = rng.standard_normal((n, 3))
    for X in (None, C):
        for KK in (Ks[:2], Ks):
            eq = pcd.HEEquations(KK, pcd._basis(n, X))
            ours = eq.solve(eq.q(y[:, None])[:, 0])
            ref = he.fit([K.astype(np.float64) for K in KK], y, X, diagonal=False)
            np.testing.assert_allclose(ours, np.asarray(ref.var, dtype=np.float64),
                                       rtol=1e-6, atol=1e-8)


def test_expected_estimate_is_exact_for_the_true_matrices():
    n = 120
    Ks = _rdr_like(n, 50, 3)
    theta = np.array([0.4, 0.1, 0.03])
    C = np.random.default_rng(4).standard_normal((n, 2))
    for X in (None, C):
        eq = pcd.HEEquations(Ks, pcd._basis(n, X))
        Eq = sum(theta[c] * eq.tr_all(Ks[c]) for c in range(3)) + 0.5 * eq.M[:, -1]
        np.testing.assert_allclose(eq.solve(Eq), np.r_[theta, 0.5], atol=1e-10)
        # tr_all of K_k is column k of M
        np.testing.assert_allclose(eq.tr_all(Ks[1]), eq.M[:, 1], rtol=1e-12)


def test_rank_one_term():
    n = 80
    Ks = _rdr_like(n, 30, 5)
    a = np.random.default_rng(6).standard_normal(n)
    eq = pcd.HEEquations(Ks, pcd._basis(n, None))
    np.testing.assert_allclose(eq.q_rank1(a), eq.q(a[:, None])[:, 0])
    # equals the trace form tr(P A P a a')
    np.testing.assert_allclose(eq.q_rank1(a)[:3], [eq.tr(k, np.outer(a, a)) for k in range(3)])


def test_pc_parts_match_rdr_fit():
    from falconer import rdr
    n = 200
    Ks = _rdr_like(n, 80, 7)
    rng = np.random.default_rng(8)
    pro = rng.standard_normal((n, 3))
    par = 0.8 * pro + 0.6 * rng.standard_normal((n, 3))
    y = rng.standard_normal(n) + 0.3 * pro[:, 0]
    for covar in ('pcs2', 'ppcs', 'both'):
        C, isdir, pair = pcd._design(covar, 3, pro, par)
        eq = pcd.HEEquations(Ks, pcd._basis(n, C))
        th = eq.solve(eq.q(y[:, None])[:, 0])
        Lt, Sx, Ms, trK, LL = pcd._pc_terms(C, isdir, Ks, pair)
        PV, RAW = pcd._pc_draws(Lt, Sx, Ms, trK, y[:, None], th[:, None])
        if covar == 'both':
            r = rdr.fit(Ks, y, C[:, ~isdir], direct_pcs=C[:, isdir], method='he', diagonal=False)
        else:
            r = rdr.fit(Ks, y, C, method='he', diagonal=False)
        np.testing.assert_allclose(r.var, th, rtol=1e-6, atol=1e-8)
        assert abs(PV['dir'][0] - r.pc_direct) < 1e-8 and abs(PV['nd'][0] - r.pc_var) < 1e-8, covar
        assert abs(PV['tot'][0] - PV['dir'][0] - PV['nd'][0]) < 1e-10
        assert abs(PV['par'][0] + PV['cross'][0] - PV['nd'][0]) < 1e-10
        assert abs(PV['par'][0] - r.pc_parental) < 1e-8 and abs(PV['cross'][0] - r.pc_cross) < 1e-8
        assert abs(RAW[0] - r.pc_var_raw) < 1e-8
        if covar == 'both':
            # the deviation parts (probands' PCs as C - P) of the bench and of falconer.rdr
            assert pair.tolist() == [-1, -1, -1, 0, 1, 2]
            for k_, nm in (('sdir', 'pc_seg_direct'), ('spar', 'pc_seg_parental'),
                           ('scross', 'pc_seg_cross')):
                assert abs(PV[k_][0] - getattr(r, nm)) < 1e-8, (k_, PV[k_][0], getattr(r, nm))
            assert abs(PV['sdir'][0] + PV['spar'][0] + PV['scross'][0] - PV['tot'][0]) < 1e-10
        else:
            assert pair is None and 'sdir' not in PV
        # the expected form at Sigma = y y'
        LSL = np.outer(Lt.T @ y, Lt.T @ y)
        assert abs(np.trace(Ms['dir'] @ LSL) - trK['dir'] @ th - PV['dir'][0]) < 1e-10
    assert pcd._pc_set('none', 10) is None and pcd._pc_set('both20', 10) == ('both', 20)
    assert pcd._pc_set('bothms5', 10) == ('bothms', 5)


if __name__ == '__main__':
    test_pc_parts_match_rdr_fit()
    test_equations_equal_he_fit()
    test_expected_estimate_is_exact_for_the_true_matrices()
    test_rank_one_term()
    print('ok')
