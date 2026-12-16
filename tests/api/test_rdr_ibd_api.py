"""falconer.rdr_ibd: the haplotype-class estimators of RDR-IBD, and rdr.fit with RDR-IBD
matrices and extra components, on genotype-free simulations with known coefficients
(tests/api/_rdr_ibd_sim.py).  The replicate calibration of the standard errors is in the
docstring of falconer/rdr_ibd.py; here one seeded draw per check."""
import os
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from falconer import he, rdr, rdr_ibd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _rdr_ibd_sim as S  # noqa: E402


@pytest.fixture(scope='module')
def sim():
    rng = np.random.default_rng(11)
    s = S.simulate(rng, n_families=450, n_loci=30, rho=0.5, pool=40)
    s['y'] = S.draw(s, rng)
    return s


def test_constants():
    v = np.array([0.4, 0.1, 0.15])
    th = rdr_ibd.theta_from_v(*v)
    np.testing.assert_allclose(th, [(2 * 0.4 + 2 * 0.1 + 0.15) / 4, (0.1 + 0.15) / 4, 0.15 / 4])
    np.testing.assert_allclose(rdr_ibd.v_from_theta(th), v)
    np.testing.assert_allclose(rdr_ibd.THETA_TO_V @ rdr_ibd.V_TO_THETA, np.eye(3), atol=1e-15)
    # per-allele effects: theta = c ((b + g)^2, g (b + g), g^2) and v = c (2 b^2, 4 b g, 4 g^2)
    b, g, c = 0.7, -0.3, 1.3
    np.testing.assert_allclose(rdr_ibd.theta_from_v(2 * c * b * b, 4 * c * b * g, 4 * c * g * g),
                               [c * (b + g) ** 2, c * g * (b + g), c * g * g])


def test_classes_are_young_matrices(sim):
    """v_o R_oo + v_op R_op + v_p R_pp equals the class form, with unit diagonals."""
    R_oo, R_pp, R_op = sim['R']
    v = sim['v']
    th = sim['theta']
    t = sim['all_pairs']
    lhs = (v[0] * R_oo + v[1] * R_op + v[2] * R_pp)[t['i'], t['x']]
    rhs = t['S'] @ th
    np.testing.assert_allclose(lhs, rhs, atol=1e-12)
    # unit diagonal up to autozygosity (background IBD of the parents' haplotypes, about k0)
    for M in (R_oo, R_pp, R_op):
        assert abs(np.diag(M).mean() - 1.0) < 0.05


def test_fit_classes_true_classes(sim):
    tt = dict(sim['table'])
    tt.update(sim['true'])
    res = rdr_ibd.fit_classes(tt, sim['y'], sibship=sim['sibship'], n_blocks=40, n_probes=50,
                              exclude_within=False)                  # keep the siblings
    z = (res.v - sim['v']) / res.v_se
    assert np.all(np.abs(z) < 4), (res.v, res.v_se)
    assert res.get('var', 'sib').se > 0 and np.isfinite(res.var_e)
    rd = rdr_ibd.fit_classes(tt, sim['y'], sibship=sim['sibship'], n_blocks=40, n_probes=50)
    assert rd.extra == [] and rd.n_pairs < res.n_pairs and rd.combine == 'ols'   # default: sibships out
    assert np.all(np.abs((rd.v - sim['v']) / rd.v_se) < 4), (rd.v, rd.v_se)
    assert res.overid_df == 1 and np.isfinite(res.overid_stat)
    np.testing.assert_allclose(res.v, rdr_ibd.v_from_theta(res.theta))
    # jackknife standard errors; with OLS weights the estimates do not depend on the SE method
    ro = rdr_ibd.fit_classes(tt, sim['y'], sibship=sim['sibship'], n_blocks=40, combine='ols', n_probes=20)
    rj = rdr_ibd.fit_classes(tt, sim['y'], sibship=sim['sibship'], n_blocks=40, combine='ols', se='jackknife')
    np.testing.assert_allclose(rj.v, ro.v, rtol=1e-10)
    assert np.all(rj.v_se > 0)


def test_fit_classes_observed_identity_calibration(sim):
    """Unlinked loci, one deme: the unobserved parts are independent of the observed classes,
    so the identity calibration holds under partial coverage too."""
    res = rdr_ibd.fit_classes(sim['table'], sim['y'], coverage=sim['coverage'], sibship=sim['sibship'],
                              n_blocks=40, n_probes=50)
    assert res.n_pairs < sim['n'] * (sim['n'] - 1) / 2
    assert np.all(np.abs((res.v - sim['v']) / res.v_se) < 4), (res.v, res.v_se)


def test_fit_classes_calibration_map(sim):
    """A supplied calibration enters as b = L theta: scaling a column by 2 and its row of L by
    2 leaves theta unchanged."""
    tt = dict(sim['table'])
    tt.update(sim['true'])
    r0 = rdr_ibd.fit_classes(tt, sim['y'], sibship=sim['sibship'], n_blocks=40, combine='ols', n_probes=20)
    t2 = dict(tt)
    t2['D_UU'] = 2 * tt['D_UU']
    L = rdr_ibd.IDENTITY_CALIBRATION.copy()
    L[3] *= 0.5
    r1 = rdr_ibd.fit_classes(t2, sim['y'], sibship=sim['sibship'], calibration=L, n_blocks=40, combine='ols',
                             n_probes=20, diag={'D_UU': 4.0})
    np.testing.assert_allclose(r1.theta, r0.theta, rtol=1e-8)
    np.testing.assert_allclose(r1.theta_se, r0.theta_se, rtol=1e-6)
    B = r0.fit.n_blocks
    Lloo = np.repeat(rdr_ibd.IDENTITY_CALIBRATION[None], B, axis=0)
    r2 = rdr_ibd.fit_classes(tt, sim['y'], sibship=sim['sibship'], calibration_loo=Lloo, n_blocks=40, combine='ols')
    assert r2.se_method == 'jackknife'
    np.testing.assert_allclose(r2.theta, r0.theta, rtol=1e-8)
    with pytest.raises(ValueError, match='rank'):
        rdr_ibd.fit_classes(tt, sim['y'], calibration=np.zeros((4, 3)))


def test_fit_contrast(sim):
    res = rdr_ibd.fit_contrast(sim['table'], sim['y'], coverage=sim['coverage'], sibship=sim['sibship'],
                               n_blocks=40)
    truth = sim['theta'][0] - sim['theta'][1]
    assert abs(res.slope - truth) < 4 * res.slope_se
    assert abs(res.contrast - (2 * sim['v'][0] + sim['v'][1])) < 4 * res.contrast_se
    assert abs(res.v_op - sim['v'][1]) < 4 * res.v_op_se
    assert res.n_sib_pairs > 200
    np.testing.assert_allclose(res.loo_v_op, 4 * res.loo_slope - 2 * res.loo_v_o)
    # the sibling regression is falconer.sibreg's, on the same blocks
    from falconer.relreg import assign_blocks
    np.testing.assert_array_equal(res.fit.block, assign_blocks(sim['sibship'][res.fit.individuals], n_blocks=40))
    assert res.sib.n_blocks == res.fit.n_blocks
    rs = rdr_ibd.fit_contrast(sim['table'], sim['y'], coverage=sim['coverage'], sibship=sim['sibship'],
                              n_blocks=40, se='sandwich', n_probes=50)
    assert rs.slope == pytest.approx(res.slope) and rs.slope_se > 0


def test_one_side_per_pair():
    """With both members covered, the average of the two contrasts is biased (slope 4/3 of
    theta_TT - theta_x for one segment per position); one side is not."""
    rng = np.random.default_rng(5)
    # one IBD segment: i's parental haplotype a with x's parental haplotype c; i receives a when
    # s_i = 1, x receives c when s_x = 1 (independent coin tosses)
    m = 200000
    si, sx = rng.choice([-1, 1], m), rng.choice([-1, 1], m)
    ti, tx = si == 1, sx == 1
    D_TT, D_UT, D_TU, D_UU = (ti & tx) * 1.0, (~ti & tx) * 1.0, (ti & ~tx) * 1.0, (~ti & ~tx) * 1.0
    th = np.array([0.3, 0.07, 0.04])
    Ey = th[0] * D_TT + th[1] * (D_UT + D_TU) + th[2] * D_UU
    ci = D_TT - D_UT                                # contrast from i's side
    cx = D_TT - D_TU                                # from x's side

    def slope(z):
        return np.cov(Ey, z)[0, 1] / np.var(z, ddof=1)
    assert slope(ci / 2) == pytest.approx(th[0] - th[1], rel=1e-2)
    assert slope((ci + cx) / 4) == pytest.approx(4 / 3 * (th[0] - th[1]), rel=1e-2)


def test_direct_population_correlation(sim):
    c = rdr_ibd.fit_contrast(sim['table'], sim['y'], coverage=sim['coverage'], sibship=sim['sibship'], n_blocks=40)
    Rs = [sp.csr_matrix(R) for R in sim['R']] + [sp.csr_matrix(sim['S'])]
    fr = rdr.fit(Rs, sim['y'], method='he', grm_names=['o', 'p', 'op', 'sib'], nondirect=(1, 2),
                 groups=sim['sibship'], blocks='hash', n_blocks=40, n_probes=30)
    cr = rdr_ibd.direct_population_correlation(c, fr)
    vo, cc, vp = c.v_o, c.contrast, fr.var[1]
    assert cr.r == pytest.approx(cc / np.sqrt(2 * vo * (2 * cc - 2 * vo + vp)))
    assert np.isfinite(cr.r_se) and np.isfinite(cr.r_bias) and np.isfinite(cr.r_bias_jackknife)
    assert cr.r_bias_corrected == pytest.approx(cr.r - cr.r_bias)
    # r_bias = 1/2 tr(H S): H by wider differences, S the joint jackknife covariance
    f = lambda x: x[1] / np.sqrt(2 * x[0] * (2 * x[1] - 2 * x[0] + x[2]))
    x0 = np.array([vo, cc, vp])
    L = np.column_stack([c.loo_v_o, 4 * c.loo_slope, fr.fit.loo[:, 1]])
    S = (len(L) - 1) / len(L) * (L - L.mean(0)).T @ (L - L.mean(0))
    h = 1e-3 * np.abs(x0)
    H = np.array([[(f(x0 + h[a] * np.eye(3)[a] + h[b] * np.eye(3)[b]) - f(x0 + h[a] * np.eye(3)[a] - h[b] * np.eye(3)[b])
                    - f(x0 - h[a] * np.eye(3)[a] + h[b] * np.eye(3)[b]) + f(x0 - h[a] * np.eye(3)[a] - h[b] * np.eye(3)[b]))
                   / (4 * h[a] * h[b]) for b in range(3)] for a in range(3)])
    assert cr.r_bias == pytest.approx(0.5 * np.sum(H * S), rel=1e-3)
    assert cr.v_op == pytest.approx(c.v_op)
    # the same with the filled fit given as the HEPairsResult and as a class fit
    assert rdr_ibd.direct_population_correlation(c, fr.fit).r == pytest.approx(cr.r)
    fc = rdr_ibd.fit_classes(dict(sim['table'], **sim['true']), sim['y'], sibship=sim['sibship'], n_blocks=40,
                             n_probes=20)
    assert np.isfinite(rdr_ibd.direct_population_correlation(c, fc).r)
    bad = rdr.fit(Rs, sim['y'], method='he', grm_names=['o', 'p', 'op', 'sib'], groups=sim['sibship'],
                  blocks='hash', n_blocks=30, n_probes=10)
    with pytest.raises(ValueError, match='blocks'):
        rdr_ibd.direct_population_correlation(c, bad)


def test_rdr_fit_extra_components(sim):
    """rdr.fit with the three RDR-IBD matrices and a sibling component: dense REML, dense HE and
    sparse HE return every component with a standard error."""
    R_oo, R_pp, R_op = sim['R']
    keep = np.arange(500)
    Ks = [M[np.ix_(keep, keep)] for M in (R_oo, R_pp, R_op, sim['S'])]
    y = sim['y'][keep]
    names = ['o', 'p', 'op', 'sib']
    out = {}
    for method in ('reml', 'he'):
        r = rdr.fit(Ks, y, method=method, grm_names=names)
        assert r.components == names and r.nondirect == ['p', 'op'] and r.environment == ['sib']
        assert r.v_environment == pytest.approx(r.var[3]) and r.get('v_environment').se > 0
        alt = rdr.fit(Ks, y, method=method, grm_names=names, nondirect=(1, 2, 3))
        assert alt.environment == [] and alt.v_nondirect == pytest.approx(alt.var[1] + alt.var[2] + alt.var[3])
        assert len(r.var) == 5 and np.all(np.isfinite(r.var_se)) and np.all(r.var_se > 0)
        assert r.get('var', 'sib').se > 0
        assert r.v_nondirect == pytest.approx(r.var[1] + r.var[2])
        out[method] = r
    rs = rdr.fit([sp.csr_matrix(K) for K in Ks], y, method='he', grm_names=names)
    assert isinstance(rs.fit, he.HEPairsResult)
    # the same equations (he.fit stores the matrices in single precision; nearly collinear here)
    assert np.all(np.abs(rs.var - out['he'].var) < 0.01 * out['he'].var_se)
    with pytest.raises(ValueError, match="method='he'"):
        rdr.fit([sp.csr_matrix(K) for K in Ks], y, method='reml')


def test_window_pairs_left_out():
    """With a `window` column, pairs related inside a traced window leave both estimators' pair
    sets; max_window=None keeps them; a giant family labelling falls back to sibships."""
    rng = np.random.default_rng(5)
    n = 300
    ii, xx = np.triu_indices(n, 1)
    keep = (rng.random(ii.size) < 0.05) | (ii // 2 == xx // 2)
    i, x = ii[keep], xx[keep]
    P = i.size
    tab = {'i': i, 'x': x, 'D_TT': rng.random(P) * 0.1, 'D_UT': rng.random(P) * 0.05,
           'D_TU': rng.random(P) * 0.05, 'D_UU': rng.random(P) * 0.02,
           'C_i': rng.normal(0, 0.01, P), 'C_x': rng.normal(0, 0.01, P),
           'window': np.where(rng.random(P) < 0.1, 1.0, 0.0)}
    sib = np.arange(n) // 2
    ss = sib[i] == sib[x]
    tab['D_TT'][ss] = rng.normal(1.0, 0.1, int(ss.sum()))
    y = rng.normal(size=n)
    cov = np.ones(n)
    a = rdr_ibd.fit_classes(tab, y, coverage=cov, sibship=sib)
    b = rdr_ibd.fit_classes(tab, y, coverage=cov, sibship=sib, max_window=None)
    nw = int(((tab['window'] > 0) & (sib[i] != sib[x])).sum())
    assert b.n_pairs - a.n_pairs == nw > 0
    giant = np.zeros(n, dtype=int)
    c = rdr_ibd.fit_contrast(tab, y, coverage=cov, sibship=sib, family=giant, min_sib_pairs=5,
                             n_blocks=20)
    d = rdr_ibd.fit_contrast(tab, y, coverage=cov, sibship=sib, min_sib_pairs=5, n_blocks=20)
    assert np.isclose(c.slope, d.slope) and c.n_blocks == d.n_blocks
    e = rdr_ibd.fit_contrast(tab, y, coverage=cov, sibship=sib, min_sib_pairs=5, n_blocks=20,
                             max_window=None)
    assert e.n_pairs - d.n_pairs == nw
