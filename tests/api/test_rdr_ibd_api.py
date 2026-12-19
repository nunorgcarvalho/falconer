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


def test_contrast_linkage_kappa(sim):
    """kappa = Cov(D_TT, C) / Var(C) - 1 over the contrast's pairs (the linkage term of the module
    notes): about 0 with unlinked loci (the genotype-free simulation); with an uncovered stretch
    whose transmission follows the covered one (one segment of x with i's parental haplotypes,
    a share k of it uncovered), kappa = k and the slope is (theta_TT - theta_x) (1 + kappa)."""
    res = rdr_ibd.fit_contrast(sim['table'], sim['y'], coverage=sim['coverage'], sibship=sim['sibship'],
                               n_blocks=40)
    assert abs(res.kappa) < 0.02 and res.linkage == 'none' and np.isnan(res.kappa_ibs)
    # linkage=True ('obs') divides the slope (and its SE and delete-one values) by 1 + kappa
    rl = rdr_ibd.fit_contrast(sim['table'], sim['y'], coverage=sim['coverage'], sibship=sim['sibship'],
                              n_blocks=40, linkage=True)
    assert rl.linkage == 'obs' and rl.kappa == res.kappa
    # every version is reported, whichever is used: the bracket (none, obs) without a grm
    for r_ in (res, rl):
        assert set(r_.versions) == {'none', 'obs'}
        assert r_.versions['none']['contrast'] == pytest.approx(res.contrast, rel=1e-12)
        assert r_.versions['obs']['contrast'] == pytest.approx(rl.contrast, rel=1e-12)
        assert r_.versions['obs']['v_op'] == pytest.approx(rl.v_op, rel=1e-12)
    assert rl.slope == pytest.approx(res.slope / (1 + res.kappa), rel=1e-12)
    assert rl.slope_se == pytest.approx(res.slope_se / (1 + res.kappa), rel=1e-12)
    np.testing.assert_allclose(rl.loo_slope, res.loo_slope / (1 + res.kappa), rtol=1e-12)
    assert rl.v_op == pytest.approx(4 * rl.slope - 2 * rl.v_o, rel=1e-12)
    rng = np.random.default_rng(7)
    m, k = 200000, 0.4
    si = rng.choice([-1, 1], m)
    ti = si == 1
    tx = np.ones(m, bool)
    # the covered part of the segment (length 1) and its uncovered continuation (length k), the
    # same transmission: D_TT holds both, D_UT only the covered part
    D_TT = (ti & tx) * (1.0 + k)
    D_UT = (~ti & tx) * 1.0
    D_UT_true = (~ti & tx) * (1.0 + k)
    th = np.array([0.3, 0.07, 0.04])
    Ey = th[0] * D_TT + th[1] * D_UT_true
    c = (D_TT / (1.0 + k) - D_UT) / 2                # C_i: the covered part only
    i, x = np.arange(m), np.arange(m, 2 * m)
    f = np.ones(2 * m, bool)
    kap = rdr_ibd._linkage_kappa(i, x, c, D_TT, f, np.arange(2 * m), {}, None, m, 2 * m)
    assert kap == pytest.approx(k, rel=1e-2)
    slope = np.cov(Ey, c)[0, 1] / np.var(c, ddof=1)
    assert slope == pytest.approx((th[0] - th[1]) * (1 + kap), rel=1e-2)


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


def test_kept_sibships_survive_max_window():
    """Finding F3: full siblings are window pairs.  exclude_within=False keeps them under the
    default max_window=0 (only the other window pairs leave), so the 'sib' component has its
    pairs; and fit_pairs names a component that the exclusions leave with no pair."""
    from falconer.he_pairs import fit_pairs, group_matrix
    rng = np.random.default_rng(6)
    n = 300
    ii, xx = np.triu_indices(n, 1)
    sib = np.arange(n) // 2
    keep = (rng.random(ii.size) < 0.05) | (sib[ii] == sib[xx])
    i, x = ii[keep], xx[keep]
    P = i.size
    ss = sib[i] == sib[x]
    tab = {'i': i, 'x': x, 'D_TT': rng.random(P) * 0.1, 'D_UT': rng.random(P) * 0.05,
           'D_TU': rng.random(P) * 0.05, 'D_UU': rng.random(P) * 0.02,
           'window': np.where(ss | (rng.random(P) < 0.1), 1.0, 0.0)}     # every sibling pair
    tab['D_TT'][ss] = rng.normal(1.0, 0.1, int(ss.sum()))
    y = rng.normal(size=n)
    cov = np.ones(n)
    a = rdr_ibd.fit_classes(tab, y, coverage=cov, sibship=sib, exclude_within=False)
    b = rdr_ibd.fit_classes(tab, y, coverage=cov, sibship=sib, exclude_within=False, max_window=None)
    nw = int(((tab['window'] > 0) & ~ss).sum())
    assert b.n_pairs - a.n_pairs == nw > 0
    assert np.all(np.isfinite(a.coef)) and np.all(np.isfinite(a.extra_var))
    c = rdr_ibd.fit_classes(tab, y, coverage=cov, sibship=sib)          # sibships left out
    assert a.n_pairs - c.n_pairs == int(ss.sum())
    # the sibling component with every sibling pair excluded: a clear error
    regs = {'D_TT': (i, x, tab['D_TT']), 'sib': group_matrix(sib)}
    with pytest.raises(ValueError, match='no pair of the set has a nonzero value of sib'):
        fit_pairs(regs, y, pairs=np.ones(n, bool), exclude_pairs=(i[ss], x[ss]))


# ---- several phenotypes per fit ---------------------------------------------------------------

def _close(a, b, rtol=1e-9):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    fb = b[np.isfinite(b)]
    if b.size:
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-13 * max(1.0, float(np.max(np.abs(fb), initial=0.0))))


@pytest.fixture(scope='module')
def ymulti(sim):
    rng = np.random.default_rng(21)
    Y = np.column_stack([S.draw(sim, rng) for _ in range(3)])
    Y[[4, 17]] = np.nan                                      # one missingness pattern
    return Y


def test_multi_fit_classes(sim, ymulti):
    """fit_classes with (n, T): each result equals its column's own fit (sandwich and jackknife,
    sibships out and kept, a calibration with delete-one values)."""
    tt = dict(sim['table'])
    L = S.oracle_calibration(sim, sim['coverage'] >= 0.5, exclude=sim['sibship'])
    for kw in (dict(n_probes=30), dict(se='jackknife'), dict(exclude_within=False, n_probes=20),
               dict(calibration=L, combine='gls', n_probes=20)):
        out = rdr_ibd.fit_classes(tt, ymulti, coverage=sim['coverage'], sibship=sim['sibship'], n_blocks=30,
                                  **kw)
        assert len(out) == ymulti.shape[1]
        for t, r in enumerate(out):
            one = rdr_ibd.fit_classes(tt, ymulti[:, t], coverage=sim['coverage'], sibship=sim['sibship'],
                                      n_blocks=30, **kw)
            for a in ('coef', 'coef_se', 'theta', 'theta_se', 'v', 'v_se', 'v_cov', 'extra_var', 'loo_v'):
                _close(getattr(r, a), getattr(one, a))
            _close(r.var_e, one.var_e)
            _close(r.overid_stat, one.overid_stat)


def test_multi_fit_contrast_and_correlation(sim, ymulti):
    """fit_contrast and rdr.fit (sparse, HE) with (n, T), and direct_population_correlation on the
    lists: each equals the fits of its column alone."""
    Rs = [sp.csr_matrix(R) for R in sim['R']] + [sp.csr_matrix(sim['S'])]
    kw = dict(method='he', grm_names=['o', 'p', 'op', 'sib'], nondirect=(1, 2), groups=sim['sibship'],
              blocks='hash', n_blocks=30, n_probes=20)
    for se in ('jackknife', 'sandwich'):
        cs = rdr_ibd.fit_contrast(sim['table'], ymulti, coverage=sim['coverage'], sibship=sim['sibship'],
                                  n_blocks=30, se=se, n_probes=20)
        for t, c in enumerate(cs):
            one = rdr_ibd.fit_contrast(sim['table'], ymulti[:, t], coverage=sim['coverage'],
                                       sibship=sim['sibship'], n_blocks=30, se=se, n_probes=20)
            for a in ('slope', 'slope_se', 'v_o', 'v_o_se', 'v_op', 'v_op_se', 'corr_slope_vo', 'loo_v_op'):
                _close(getattr(c, a), getattr(one, a))
            assert c.n_sib_pairs == one.n_sib_pairs
    fs = rdr.fit(Rs, ymulti, **kw)
    assert len(fs) == ymulti.shape[1]
    for t, f in enumerate(fs):
        one = rdr.fit(Rs, ymulti[:, t], **kw)
        for a in ('var', 'var_se', 'v_direct', 'v_direct_se', 'v_nondirect', 'v_nondirect_se',
                  'v_environment'):
            _close(getattr(f, a), getattr(one, a))
        _close(f.fit.loo, one.fit.loo)
        np.testing.assert_array_equal(f.individuals, one.individuals)
    rs = rdr_ibd.direct_population_correlation(cs, fs)
    for t, r in enumerate(rs):
        one = rdr_ibd.direct_population_correlation(cs[t], fs[t])
        _close([r.r, r.r_se, r.r_bias], [one.r, one.r_se, one.r_bias])
    with pytest.raises(ValueError, match='list'):
        rdr_ibd.direct_population_correlation(cs, fs[0])


def test_multi_rdr_fit_dense_and_pcs(sim, ymulti):
    """rdr.fit with (n, T) on dense matrices (one fit per column) and on sparse matrices with
    PCs as fixed effects (shared moments, PC parts per column)."""
    keep = np.arange(400)
    Ks = [M[np.ix_(keep, keep)] for M in sim['R']]
    Y = ymulti[keep]
    pcs = np.random.default_rng(3).normal(size=(len(keep), 2))
    out = rdr.fit(Ks, Y, method='he')
    for t, r in enumerate(out):
        _close(r.var, rdr.fit(Ks, Y[:, t], method='he').var)
    Ss = [sp.csr_matrix(K) for K in Ks]
    out = rdr.fit(Ss, Y, pcs, method='he', n_probes=20)
    for t, r in enumerate(out):
        one = rdr.fit(Ss, Y[:, t], pcs, method='he', n_probes=20)
        for a in ('var', 'var_se', 'pc_var', 'pc_var_se', 'v_nondirect', 'v_nondirect_se'):
            _close(getattr(r, a), getattr(one, a))
    Y2 = Y.copy()
    Y2[0, 1] = np.nan
    with pytest.raises(ValueError, match='missingness'):
        rdr.fit(Ss, Y2, method='he')


def test_overid_calibrated_under_ols_combine():
    """The over-identification statistic is Hansen's J on the GLS residual, chi^2_{C-3} under
    the model whatever `combine` is: with correlated coefficient errors S_b (C = 4, df = 1) its
    mean is 1 and it rejects about 5% at 5% under combine='ols' as under 'gls' (the OLS
    residual weighted by S_b^+ is not chi^2: mean well above 1)."""
    from types import SimpleNamespace
    rng = np.random.default_rng(5)
    C = 4
    A = rng.normal(size=(C, C)) + 1.5 * rng.normal(size=(C, 1))
    Sb = A @ A.T / C
    Lc = rdr_ibd.IDENTITY_CALIBRATION
    theta = np.array([0.3, 0.1, 0.05])
    ch = np.linalg.cholesky(Sb)
    nest = C + 2
    cov = np.eye(nest)
    cov[:C, :C] = Sb
    stats = {'ols': [], 'gls': []}
    for _ in range(3000):
        b = Lc @ theta + ch @ rng.normal(size=C)
        res = SimpleNamespace(estimates=np.r_[b, 0.5, 1.0], estimates_cov=cov,
                              diagnostics={'mean_diag': np.zeros(C)}, loo=np.zeros((2, nest)),
                              n_blocks=2, n=100, n_pairs=1000, messages=[])
        for comb in stats:
            r = rdr_ibd._class_result(res, list(rdr_ibd.CLASS_COLUMNS), [], Lc, None, comb, 0.0,
                                      'sandwich', 0.0)
            stats[comb].append((r.overid_stat, r.overid_p))
    for comb, v in stats.items():
        v = np.array(v)
        assert abs(v[:, 0].mean() - 1) < 0.1, comb
        assert abs((v[:, 1] < 0.05).mean() - 0.05) < 0.015, comb
    # theta under combine='ols' is still the OLS map of b (the statistic changed, not theta)
    r = rdr_ibd._class_result(res, list(rdr_ibd.CLASS_COLUMNS), [], Lc, None, 'ols', 0.0,
                              'sandwich', 0.0)
    H = np.linalg.solve(Lc.T @ Lc, Lc.T)
    np.testing.assert_allclose(r.theta, H @ res.estimates[:C])


def test_contrast_kappa_ibs(sim):
    """kappa_ibs = Cov(2 grm, C) / Var(C) - 1 over the contrast's pairs: with 2 grm = D_TT exactly
    it equals kappa (the pairs the table does not list have D_TT = 0 in both), and a constant
    added to the grm (its centering) does not change it.  grm= makes it the default divisor."""
    n = sim['n']
    tab = sim['table']
    Dtt = np.zeros((n, n))
    Dtt[tab['i'], tab['x']] = tab['D_TT']
    Dtt += Dtt.T
    np.fill_diagonal(Dtt, 2.0)
    kw = dict(coverage=sim['coverage'], sibship=sim['sibship'], n_blocks=40)
    r0 = rdr_ibd.fit_contrast(tab, sim['y'], **kw)
    for shift in (0.0, -0.013):
        g = Dtt / 2 + shift
        r1 = rdr_ibd.fit_contrast(tab, sim['y'], grm=g, **kw)
        assert r1.kappa_ibs == pytest.approx(r0.kappa, abs=1e-10)
        assert r1.linkage == 'ibs' and set(r1.versions) == {'none', 'obs', 'ibs'}
        assert r1.slope == pytest.approx(r0.slope / (1 + r1.kappa_ibs), rel=1e-10)
    # the set sum over every pair of the set (focal member, different families, window pairs out)
    from falconer.he_pairs import _labels_codes
    rng = np.random.default_rng(2)
    A = rng.normal(size=(n, n))
    A = A + A.T
    f = rng.random(n) < 0.4
    fc, _ = _labels_codes(sim['sibship'], n, 'family')
    ex = (np.array([0, 1, 2]), np.array([5, 9, 40]))
    iu, xu = np.triu_indices(n, 1)
    m = (f[iu] | f[xu]) & (fc[iu] != fc[xu])
    exm = np.zeros((n, n), bool)
    exm[ex[0], ex[1]] = exm[ex[1], ex[0]] = True
    m &= ~exm[iu, xu]
    assert rdr_ibd._set_pairs_sum(A, f, fc, ex, n) == pytest.approx(A[iu, xu][m].sum(), rel=1e-10)
    r_none = rdr_ibd.fit_contrast(tab, sim['y'], grm=Dtt / 2, linkage=False, **kw)
    assert r_none.linkage == 'none' and r_none.slope == pytest.approx(r0.slope, rel=1e-12)
    with pytest.raises(ValueError, match='grm'):
        rdr_ibd.fit_contrast(tab, sim['y'], linkage='ibs', **kw)


class _OracleMap(object):
    """A stand-in for rdr_ibd_grm.ClassMap whose 'fill' is the true class sums (every pair with
    a nonzero class is listed in the simulation's table): fit_classes' HE map then gives
    E[b] = L_HE theta exactly."""

    def __init__(self, sim):
        from falconer.rdr_ibd_grm import FillCalibration
        self.sim = sim
        self.uu = 'pooled'
        self.calibration = FillCalibration(mu=0.0, tau2=0.0, sigma2=1.0, slope=0, w_full=0, w_one=0, w_none=0)

    @property
    def n(self):
        return self.sim['n']

    def params(self):
        return np.array([np.nan] * 4)

    def targets(self, params=None, suffix=''):
        tab, tr = self.sim['table'], self.sim['true']
        S = (tr['D_TT'], tr['D_UT'] + tr['D_TU'], tr['D_UU'])
        names = ['S_TT' + suffix, 'S_x' + suffix, 'S_UU' + suffix]
        t = {nm: (tab['i'], tab['x'], v) for nm, v in zip(names, S)}
        return t, {nm: None for nm in names}, dict(zip(names, (2.0, 0.0, 2.0)))


def _expected_theta(sim, res, Sigma, X=None, focal=None, exclude=None):
    """theta through res's map of the expected moments E[q] = tr(P A P Sigma) of the same fit."""
    from falconer.he_pairs import fit_pairs
    tab = sim['table']
    regs = {c: (tab['i'], tab['x'], np.asarray(tab[c], float)) for c in rdr_ibd.CLASS_COLUMNS}
    r = fit_pairs(regs, sim['y'], X, pairs=focal, exclude_within=exclude, groups=sim['sibship'],
                  diag={'D_TT': 2.0, 'D_UT': 0.0, 'D_TU': 0.0, 'D_UU': 2.0}, n_blocks=40, se='jackknife',
                  targets={'Sigma': Sigma})
    Eb = np.linalg.solve(r.M, r.target_M[:, 0])[:4]
    L = res.calibration
    return np.linalg.solve(L.T @ L, L.T @ Eb)


def test_fit_classes_he_map_is_exact_in_expectation(sim):
    """With the true sums as the 'fill', the HE map (the class block of M^-1 T from fit_classes'
    own moment equations, every fitted column included) recovers theta exactly from the expected
    moments, under partial coverage and with a focal set; the identity map does not."""
    from falconer import rdr_ibd_grm as G
    # the sibship pairs are left out of the set; the self-values are the model's (2, 0, 2) plus var_e
    Sigma = sim['Sigma'] - sim['v_sib'] * sim['S']
    np.fill_diagonal(Sigma, 2 * sim['theta'][0] + 2 * sim['theta'][2] + 0.5)
    foc = sim['coverage'] >= 0.3
    kw = dict(coverage=sim['coverage'], min_coverage=0.3, sibship=sim['sibship'], n_blocks=40, n_probes=20)
    rh = rdr_ibd.fit_classes(sim['table'], sim['y'], calibration=_OracleMap(sim), map_se=False, **kw)
    assert rh.map_kind == 'he' and rh.L_he.shape == (4, 3)
    th = _expected_theta(sim, rh, Sigma, focal=foc, exclude=sim['sibship'])
    np.testing.assert_allclose(th, sim['theta'], rtol=1e-8, atol=1e-10)
    ri = rdr_ibd.fit_classes(sim['table'], sim['y'], **kw)
    thi = _expected_theta(sim, ri, Sigma, focal=foc, exclude=sim['sibship'])
    assert np.abs(rdr_ibd.v_from_theta(thi) - sim['v']).max() > 1e-3
    # with covariates: the map changes with the projection, and stays exact
    X = np.random.default_rng(5).normal(size=(sim['n'], 2))
    rx = rdr_ibd.fit_classes(sim['table'], sim['y'], X, calibration=_OracleMap(sim), map_se=False, **kw)
    np.testing.assert_allclose(_expected_theta(sim, rx, Sigma, X=X, focal=foc, exclude=sim['sibship']),
                               sim['theta'], rtol=1e-8, atol=1e-10)


def test_fit_classes_threshold_term_is_exact_in_expectation(sim):
    """A covariance V^m + Z [1, 2, 1] theta (Z the short IBD, the same for every haplotype pair of
    two families) is recovered exactly by L_HE + q [1, 2, 1] with grm = (Z + D_TT) / 2, and is
    biased without the threshold term."""
    n = sim['n']
    rng = np.random.default_rng(9)
    F = rng.normal(size=(n, 3)) * 0.06
    Z = F @ F.T
    np.fill_diagonal(Z, 0.0)
    tab = sim['table']
    Dtt = np.zeros((n, n))
    Dtt[tab['i'], tab['x']] = tab['D_TT']
    Dtt += Dtt.T
    grm = (Z + Dtt) / 2
    np.fill_diagonal(grm, 1.0)
    Sigma = sim['Sigma'] - sim['v_sib'] * sim['S'] + Z * float(np.array([1.0, 2.0, 1.0]) @ sim['theta'])
    np.fill_diagonal(Sigma, 2 * sim['theta'][0] + 2 * sim['theta'][2] + 0.5)
    foc = sim['coverage'] >= 0.3
    kw = dict(coverage=sim['coverage'], min_coverage=0.3, sibship=sim['sibship'], n_blocks=40, n_probes=20,
              map_se=False)
    rq = rdr_ibd.fit_classes(tab, sim['y'], calibration=_OracleMap(sim), grm=grm, **kw)
    assert rq.map_kind == 'he+threshold' and np.all(rq.threshold_q_se > 0)
    np.testing.assert_allclose(rq.calibration, rq.L_he + np.outer(rq.threshold_q, [1.0, 2.0, 1.0]))
    np.testing.assert_allclose(_expected_theta(sim, rq, Sigma, focal=foc, exclude=sim['sibship']), sim['theta'],
                               rtol=1e-8, atol=1e-10)
    rh = rdr_ibd.fit_classes(tab, sim['y'], calibration=_OracleMap(sim), **kw)
    th = _expected_theta(sim, rh, Sigma, focal=foc, exclude=sim['sibship'])
    assert np.abs(rdr_ibd.v_from_theta(th) - sim['v']).max() > 1e-3
    with pytest.raises(ValueError, match='ClassMap'):
        rdr_ibd.fit_classes(tab, sim['y'], grm=grm, **{k: v for k, v in kw.items() if k != 'map_se'})


def test_fit_classes_threshold_lambda_is_exact_in_expectation(sim):
    """A covariance (1 + lam) V^m + Z' [1, 2, 1] theta, with 2 grm = Z' + (1 + lam) D_TT (the short
    IBD's slope lam on the long IBD), is recovered exactly by (1 + lam) L_HE + q' [1, 2, 1] with
    fit_classes(lam=), and lam's SE widens the SEs."""
    n = sim['n']
    lam = 0.03
    rng = np.random.default_rng(11)
    F = rng.normal(size=(n, 3)) * 0.06
    Z = F @ F.T
    np.fill_diagonal(Z, 0.0)
    tab = sim['table']
    Dtt = np.zeros((n, n))
    Dtt[tab['i'], tab['x']] = tab['D_TT']
    Dtt += Dtt.T
    grm = (Z + (1 + lam) * Dtt) / 2
    np.fill_diagonal(grm, 1.0)
    Sigma = (1 + lam) * (sim['Sigma'] - sim['v_sib'] * sim['S']) \
        + Z * float(np.array([1.0, 2.0, 1.0]) @ sim['theta'])
    np.fill_diagonal(Sigma, 2 * sim['theta'][0] + 2 * sim['theta'][2] + 0.5)
    foc = sim['coverage'] >= 0.3
    kw = dict(coverage=sim['coverage'], min_coverage=0.3, sibship=sim['sibship'], n_blocks=40, n_probes=20,
              map_se=False)
    rl = rdr_ibd.fit_classes(tab, sim['y'], calibration=_OracleMap(sim), grm=grm, lam=lam, **kw)
    np.testing.assert_allclose(rl.calibration, (1 + lam) * rl.L_he + np.outer(rl.threshold_q, [1.0, 2.0, 1.0]))
    assert rl.threshold_lambda == lam and rl.threshold_lambda_se == 0
    np.testing.assert_allclose(_expected_theta(sim, rl, Sigma, focal=foc, exclude=sim['sibship']), sim['theta'],
                               rtol=1e-8, atol=1e-10)
    r0 = rdr_ibd.fit_classes(tab, sim['y'], calibration=_OracleMap(sim), grm=grm, **kw)
    th0 = _expected_theta(sim, r0, Sigma, focal=foc, exclude=sim['sibship'])
    assert np.abs(rdr_ibd.v_from_theta(th0) - sim['v']).max() > 1e-3
    rs = rdr_ibd.fit_classes(tab, sim['y'], calibration=_OracleMap(sim), grm=grm, lam=(lam, 0.05), **kw)
    np.testing.assert_allclose(rs.theta, rl.theta, rtol=1e-12)
    assert np.all(rs.v_se >= rl.v_se - 1e-12) and np.any(rs.v_se > rl.v_se + 1e-6)
    kw['map_se'] = True                                  # the map's own deletions, with lam

    class _Finite(_OracleMap):                           # finite parameters: the derivative targets run
        def params(self):
            return np.array([1.0, 1.0, 1.0, np.nan])
    rm = rdr_ibd.fit_classes(tab, sim['y'], calibration=_Finite(sim), grm=grm, lam=(lam, 0.05), **kw)
    np.testing.assert_allclose(rm.theta, rl.theta, rtol=1e-10)
    assert np.all(np.isfinite(rm.v_se))


def test_linkage_kappa(sim):
    """linkage_kappa equals fit_contrast's kappa_ibs over every pair, and over a subset of
    chosen sides it is the slope over those pairs plus the C = 0 background (brute force)."""
    n = sim['n']
    tab = sim['table']
    rng = np.random.default_rng(5)
    F = rng.normal(size=(n, 4)) * 0.05
    Dtt = np.zeros((n, n))
    Dtt[tab['i'], tab['x']] = tab['D_TT']
    Dtt += Dtt.T
    g = (F @ F.T + 1.02 * Dtt) / 2
    np.fill_diagonal(g, 1.0)
    kw = dict(coverage=sim['coverage'], sibship=sim['sibship'], n_blocks=40)
    rc = rdr_ibd.fit_contrast(tab, sim['y'], grm=g, **kw)
    k = rdr_ibd.linkage_kappa(tab, g, **kw)
    assert k['kappa'] == pytest.approx(rc.kappa_ibs, rel=1e-9, abs=1e-12) and k['se'] > 0
    people = rng.random(n) < 0.5
    kp = rdr_ibd.linkage_kappa(tab, g, people=people, **kw)
    from falconer.he_pairs import _labels_codes
    fc, _ = _labels_codes(sim['sibship'], n, 'family')
    f = sim['coverage'] >= 0.5
    cov_ = sim['coverage']
    iu, xu = np.triu_indices(n, 1)
    C = np.zeros((n, n))
    ti, tx = np.asarray(tab['i']), np.asarray(tab['x'])
    side = cov_[ti] >= cov_[tx]
    cv = np.where(side, tab['C_i'], tab['C_x']) / 2.0
    C[ti, tx] = C[tx, ti] = cv
    P = np.zeros((n, n), bool)
    P[ti, tx] = P[tx, ti] = people[np.where(side, ti, tx)]
    m = (f[iu] | f[xu]) & (fc[iu] != fc[xu])
    if 'window' in tab:
        W = np.zeros((n, n), bool)
        W[ti, tx] = W[tx, ti] = np.asarray(tab['window']) > 0
        m &= ~W[iu, xu]
    cc = C[iu, xu]
    m &= (cc == 0) | P[iu, xu]
    cc, rr = cc[m], 2 * g[iu, xu][m]
    want = np.cov(cc, rr, bias=True)[0, 1] / np.var(cc) - 1
    assert kp['kappa'] == pytest.approx(want, rel=1e-9) and 0 < kp['n_pairs'] < k['n_pairs']


def test_constrained_vp(sim):
    """v_p from the class fit with v_o, v_op fixed at the contrast's: exact when the class
    coefficients agree with them (spare equations 0), the plugged-in values' variance carried
    over, and on a simulated draw unbiased within its SE."""
    from types import SimpleNamespace
    v = np.array([0.4, 0.1, 0.15])
    B = 30
    rng = np.random.default_rng(1)
    lt = rdr_ibd.V_TO_THETA @ v + 0.01 * rng.normal(size=(B, 3))
    lv = v[:2] + 0.01 * rng.normal(size=(B, 2))
    cls = SimpleNamespace(theta=rdr_ibd.V_TO_THETA @ v, theta_cov=np.diag([1e-4, 2e-4, 3e-4]), loo_theta=lt)
    con = SimpleNamespace(v_o=v[0], v_op=v[1], v_o_se=0.02, v_op_se=0.03, loo_v_o=lv[:, 0], loo_v_op=lv[:, 1])
    r = rdr_ibd.constrained_vp(cls, con)
    assert r.combine == 'ols'                            # OLS by default ([M52-design])
    assert np.isnan(r.overid_stat) and r.overid_df == 0  # no class coefficients to test
    r = rdr_ibd.constrained_vp(cls, con, combine='gls_own')
    assert r.v[2] == pytest.approx(v[2], abs=1e-12) and np.allclose(r.spare, 0, atol=1e-12)
    assert r.check_stat == pytest.approx(0, abs=1e-10) and r.check_df == 2
    assert r.v_se[0] == pytest.approx(0.02) and r.v_se[1] == pytest.approx(0.03)
    assert r.cross_covariance == 'jackknife' and np.isfinite(r.v_p_se_jackknife)
    ro = rdr_ibd.constrained_vp(cls, con, combine='ols', cross=False)
    assert ro.v[2] == pytest.approx(v[2], abs=1e-12) and ro.cross_covariance == 'none'
    # strongly correlated delete-one values with SEs of another scale: the covariance stays PSD
    lv2 = np.column_stack([lv[:, 0], 2 * v[0] - lv[:, 0] + 1e-4 * rng.normal(size=B)])
    con2 = SimpleNamespace(v_o=v[0], v_op=v[1], v_o_se=0.3, v_op_se=0.7, loo_v_o=lv2[:, 0], loo_v_op=lv2[:, 1])
    r2 = rdr_ibd.constrained_vp(cls, con2, combine='gls_own')
    assert np.linalg.eigvalsh(r2.v_cov).min() > -1e-12
    assert r2.v_cov[0, 1] == pytest.approx(-0.3 * 0.7, rel=1e-3)
    # a simulated draw: the class fit (true classes) and the contrast on the same blocks
    tt = dict(sim['table'])
    tt.update(sim['true'])
    rc = rdr_ibd.fit_classes(tt, sim['y'], sibship=sim['sibship'], n_blocks=40, n_probes=50)
    rt = rdr_ibd.fit_contrast(sim['table'], sim['y'], coverage=sim['coverage'], sibship=sim['sibship'],
                              n_blocks=40)
    rr = rdr_ibd.constrained_vp(rc, rt)
    assert abs(rr.v[2] - sim['v'][2]) < 4 * rr.v_se[2] and rr.v_se[2] > 0
    assert np.isfinite(rr.check_p) and rr.get('var', 'p').estimate == rr.v[2]
    # the overidentification statistic on the four class coefficients: 3 spare equations
    assert rr.overid_df == 3 and 0 <= rr.overid_p <= 1 and rr.overid_resid.shape == (4,)
    assert abs(rr.overid_v_p - sim['v'][2]) < 4 * rr.overid_v_p_se
    rg = rdr_ibd.constrained_vp(rc, rt, combine='gls_own')
    assert rg.overid_stat == pytest.approx(rr.overid_stat, rel=1e-12)   # the same whatever combine


def test_constrained_vp_overid():
    """The overidentification statistic of the constrained solve, on the class coefficients:
    0 when b = L theta(v) holds exactly with the plugged-in v_o, v_op; Delta' Omega^-1 Delta with
    C - 1 df otherwise, its v_p the GLS solve on b; and a misfit of the map Delta L moves v_p by
    -w' Delta / w' l_p."""
    from types import SimpleNamespace
    from scipy.stats import chi2
    rng = np.random.default_rng(3)
    v = np.array([0.4, 0.14, 0.1])
    th = rdr_ibd.V_TO_THETA @ v
    L = np.array([[1.2, 0.92, 0.56], [0.18, 1.8, 0.45], [0.19, 1.84, 0.48], [0.13, 0.35, 1.15]])
    B, C = 40, 4
    A = rng.normal(size=(C, C))
    Sb = 1e-5 * (A @ A.T + C * np.eye(C))
    loo = L @ th + 1e-3 * rng.normal(size=(B, C))
    lv = v[:2] + 0.01 * rng.normal(size=(B, 2))

    def classes(b):
        H = np.linalg.solve(L.T @ L, L.T)
        fit = SimpleNamespace(estimates=np.r_[b, 0.5, 1.0], estimates_cov=np.pad(Sb, (0, 2)),
                              loo=np.column_stack([loo, np.full((B, 2), 0.5)]))
        return SimpleNamespace(theta=H @ b, theta_cov=H @ Sb @ H.T, loo_theta=loo @ H.T, calibration=L,
                               fit=fit, k0=0.0, se_method='sandwich', map_loo=None, map_dlam=None,
                               v_cov_map=None, threshold_lambda_se=0.0)
    con = SimpleNamespace(v_o=v[0], v_op=v[1], v_o_se=0.02, v_op_se=0.03, loo_v_o=lv[:, 0], loo_v_op=lv[:, 1])
    r = rdr_ibd.constrained_vp(classes(L @ th), con)
    assert r.overid_df == 3 and r.overid_stat == pytest.approx(0, abs=1e-10)
    assert r.overid_v_p == pytest.approx(v[2], abs=1e-12) and r.v[2] == pytest.approx(v[2], abs=1e-12)
    # a fixed misfit: b = L theta - Delta
    Delta = np.array([0.0087, 0.0091, 0.0093, -0.0040])
    for cb in ('ols', 'gls_own', None):
        rc = classes(L @ th - Delta)
        rm = rdr_ibd.constrained_vp(rc, con, cross=False, **({} if cb is None else dict(combine=cb)))
        Om = rm.overid_cov
        lp = L @ rdr_ibd.V_TO_THETA[:, 2]
        w = np.linalg.solve(Om, lp)
        assert rm.overid_v_p - v[2] == pytest.approx(-(w @ Delta) / (w @ lp), rel=1e-8)
        res = Delta - lp * (w @ Delta) / (w @ lp)
        assert rm.overid_stat == pytest.approx(res @ np.linalg.solve(Om, res), rel=1e-8)
        assert rm.overid_p == pytest.approx(chi2.sf(rm.overid_stat, 3), rel=1e-10)
        # the theta-space solve: v_p off by -a' H Delta, a the weights on theta
        H = np.linalg.solve(L.T @ L, L.T)
        if (cb or 'ols') == 'ols':
            g = rdr_ibd.V_TO_THETA[:, 2]
            assert rm.v[2] - v[2] == pytest.approx(-(g @ H @ Delta) / (g @ g), rel=1e-8)
    # phenotype-independent weights: GLS needs weight_cov; v_p moves by -a' H Delta with
    # a = W g / g' W g, W its inverse; a given overid_cov is used and the own one is kept
    rc = classes(L @ th - Delta)
    with pytest.raises(ValueError, match='weight_cov'):
        rdr_ibd.constrained_vp(rc, con, combine='gls')
    r0 = rdr_ibd.constrained_vp(rc, con, cross=False)
    Wc = r0.theta_resid_cov * 1.3 + 1e-6 * np.eye(3)
    Oc = r0.overid_cov_own * 0.5
    rw = rdr_ibd.constrained_vp(rc, con, cross=False, combine='gls', weight_cov=Wc, overid_cov=Oc)
    g = rdr_ibd.V_TO_THETA[:, 2]
    a = np.linalg.solve(Wc, g) / (g @ np.linalg.solve(Wc, g))
    assert rw.v[2] - v[2] == pytest.approx(-(a @ H @ Delta), rel=1e-8)
    assert rw.overid_omega == 'given' and np.allclose(rw.overid_cov, Oc)
    assert np.allclose(rw.overid_cov_own, r0.overid_cov_own)
    assert rw.overid_stat == pytest.approx(2 * r0.overid_stat, rel=1e-8)     # Omega halved
    wc, oc = rdr_ibd.constrained_weights([r0, rw])
    assert np.allclose(wc, r0.theta_resid_cov) and np.allclose(oc, r0.overid_cov_own)


def _masked_fill_of(sim, g=None, seed=0):
    """A rdr_ibd_grm.MaskedFill on the simulation's table with given (default random) g."""
    from falconer import rdr_ibd_grm as G
    tab = sim['table']
    i, x = np.asarray(tab['i'], np.int64), np.asarray(tab['x'], np.int64)
    c = np.asarray(sim['coverage'], float)
    D = np.stack([np.asarray(tab[k], float) for k in rdr_ibd.CLASS_COLUMNS], 1)
    e = np.stack([c[i], c[x], c[i] * c[x]], 1)
    names = ['%s|%s:%s' % (t, p, r) for t in ('x', 'UU') for p in G._PATTERNS for r in G._PATTERN_RATES[p]]
    if g is None:
        g = np.random.default_rng(seed).uniform(0.0, 0.5, len(names))
        for k, nm in enumerate(names):
            if nm.endswith(':1'):
                g[k] = 0.002 * (1 + k % 3)
    return G.MaskedFill(i=i, x=x, D=D, e=e, coverage=c, min_coverage=0.3, names=names, g=np.asarray(g, float),
                        g_se=np.zeros(len(names)), g_cov=np.zeros((len(names), len(names))))


def test_masked_fill_low_rank_and_exactness(sim):
    """The coverage-masked fill: its low-rank part is the fill of a pair without IBD (rates 0,
    the mean terms alone); and with V = sum_k theta_k S_k^fill the HE map built from it recovers
    theta exactly from the expected moments (the map interface of a ClassMap).  With delete-one
    values of g the map's SE carries them."""
    mf = _masked_fill_of(sim)
    n = sim['n']
    S = mf.sums()
    lr = mf.low_rank()
    I, X = np.triu_indices(n, 1)
    # the fill of every pair: listed from sums(), the rest from a fill of zero classes
    c = mf.coverage
    z = type(mf)(i=I, x=X, D=np.zeros((I.size, 4)), e=np.stack([c[I], c[X], c[I] * c[X]], 1), coverage=c,
                 min_coverage=mf.min_coverage, names=mf.names, g=mf.g, g_se=mf.g_se, g_cov=mf.g_cov)
    Z = z.sums()
    for k in (1, 2):
        U, V = lr[k]
        val = (U[I] * V[X]).sum(1)
        np.testing.assert_allclose(val, Z[:, k], rtol=1e-10, atol=1e-14)
    full = []
    for k, d in zip(range(3), (2.0, 0.0, 2.0)):
        M = np.zeros((n, n))
        M[I, X] = Z[:, k]
        M[mf.i, mf.x] = S[:, k]
        M = M + M.T
        np.fill_diagonal(M, d)
        full.append(M)
    th = sim['theta']
    Sigma = th[0] * full[0] + th[1] * full[1] + th[2] * full[2]
    np.fill_diagonal(Sigma, 2 * th[0] + 2 * th[2] + 0.5)
    foc = sim['coverage'] >= 0.3
    kw = dict(coverage=sim['coverage'], min_coverage=0.3, sibship=sim['sibship'], n_blocks=40, n_probes=20)
    rh = rdr_ibd.fit_classes(sim['table'], sim['y'], calibration=mf, map_se=False, **kw)
    assert rh.map_kind == 'he'
    np.testing.assert_allclose(_expected_theta(sim, rh, Sigma, focal=foc, exclude=sim['sibship']), th,
                               rtol=1e-8, atol=1e-10)
    # g's uncertainty enters the map's SE through its delete-one-block values
    B = rh.diagnostics['n_blocks']
    mf.g_loo = mf.g + 0.05 * np.random.default_rng(2).normal(size=(B, mf.g.size))
    r1 = rdr_ibd.fit_classes(sim['table'], sim['y'], calibration=mf, **kw)
    mf.g_loo = np.repeat(mf.g[None], B, axis=0)
    r0 = rdr_ibd.fit_classes(sim['table'], sim['y'], calibration=mf, **kw)
    np.testing.assert_allclose(r1.v, r0.v, rtol=1e-10)
    assert r1.diagnostics['map_calibration_blocks'] == B
    assert np.all(np.diag(r1.v_cov_map) > np.diag(r0.v_cov_map))
