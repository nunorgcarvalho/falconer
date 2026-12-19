#!/usr/bin/env python3
"""falconer.fam_impute.neff: effective sample sizes for family designs with imputed parents
(design: notes/fam_impute/neff_design.md; reporting decision D-0084).  Simulated data only.

Checks:
  * the per-proband closed forms and the Lemma (Omega~ from pcov: lone proband 0, trio I - J/4);
  * Young et al. 2022, Supplementary Note Table 6 and eq. 64: the sampling variances of delta and
    alpha (and their covariance) for n sib pairs with residual correlation r, all four rows, over
    a grid of r and f, to machine precision;
  * Guan et al. 2025, Supplementary Note 2.1.1 (sib pairs + singletons: the closed form at r = 0
    with phased IBD, and the general matrix expression for any r and v) and 2.1.2 (parent-
    offspring pairs + singletons: Model 2 and Model 1 branches with the alpha_p^2 inflation term,
    Var(theta_hat_0) matrices), and SN 2.2 (duos: Model 1 2/3 vs Model 2 1/2);
  * the pilots of neff_design.md section 7 (notes/fam_impute/neff_sim): every a-priori ("pred")
    value of gwas_neff_pilot.tsv and rdr_neff_pilot.tsv;
  * a small Monte Carlo of the tier-B ("design") check: the realized GLS Gram matrices of
    simulated families and RDR's realized off-diagonal products match the closed forms;
  * the calibration statistic (calibrated methods pass, miscalibrated ones are flagged), the
    unit conversions, the genome-wide summaries and the section-6 table.

    python3 tests/api/test_fam_impute_neff.py        (or: pytest tests/api)
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.fam_impute import neff as ne  # noqa: E402

nan = math.nan
O = ne.OMEGA


def close(a, b, rtol=1e-12, atol=0.0):
    return np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)


# --------------------------------------------------------------------------
# per proband
# --------------------------------------------------------------------------
def test_closed_forms():
    # neff_design.md 2.2 configuration table: theta_perp -> nu
    assert close(ne.nu(1.0), 1.0)
    assert close(ne.nu(0.5), 2 / 3)
    assert close(ne.nu(1 / 15), 1 / 8)          # one half sib, aunt, uncle or grandparent (BLUP)
    assert close(ne.nu(1 / 63), 1 / 32)         # one first cousin (BLUP)
    assert close(ne.nu(0.0), 0.0)
    for n in range(1, 7):                       # n full sibs, linear BLUP: nu = (n-1)/n
        assert close(ne.nu(ne.theta_perp_linear_sibship(n)), (n - 1) / n)
    f = np.linspace(0.01, 0.5, 11)              # unphased IBD sib pair, per SNP
    assert close(ne.nu(ne.theta_perp_ibd_unphased(f)), (2 - f * (1 - f)) / (3 - f * (1 - f) / 2))
    # nu falls from 0.667 near f = 0 to 0.609 at f = 0.5 (neff_design.md 5)
    assert round(float(ne.nu(ne.theta_perp_ibd_unphased(0.5))), 3) == 0.609
    # Young et al.'s v: theta_perp = 2v - 1, nu = 2 - 1/v
    v = np.array([2 / 3, 0.75, 0.9, 1.0])
    assert close(ne.theta_perp_from_theta(v), 2 * v - 1)
    assert close(ne.theta_from_theta_perp(ne.theta_perp_from_theta(v)), v)
    assert close(ne.nu(ne.theta_perp_from_theta(v)), 2 - 1 / v)
    # theta_perp of the named configurations
    tp = {k: ne.theta_perp_from_omega(o) for k, o in O.items()}
    assert close([tp['trio'], tp['duo_mother_observed'], tp['duo_father_observed'],
                  tp['sib_ibd_phased'], tp['halfsib_maternal_blup'], tp['single']],
                 [1, 0.5, 0.5, 0.5, 1 / 15, 0])
    assert close(ne.theta_perp_from_omega(ne.omega_linear_sibship(2)), 1 / 3)
    # phased-IBD sibs: Omega~ = J_2 / 8; the parent-of-origin variant keeps the same theta_perp
    one = np.ones(2)
    assert close(O['sib_ibd_phased'], np.full((2, 2), 0.125))
    for k in ('sib_ibd_phased', 'sib_ibd_phased_po'):
        assert close(one @ O[k] @ one, ne.theta_perp_from_omega(O[k])) and close(tp[k], 0.5)


def test_lemma_omega_from_pcov():
    lone = np.array([[0.75, -0.25], [-0.25, 0.75]])
    assert close(ne.omega_from_pcov(lone), np.zeros((2, 2)), atol=1e-15)
    assert close(ne.omega_from_pcov(np.zeros((2, 2))), O['trio'])
    assert close(ne.theta_perp_from_omega(ne.omega_from_pcov(np.zeros((3, 2, 2)))), np.ones(3))
    # duo, father from phase: P~ = diag(1/2, 0)
    assert close(ne.omega_from_pcov(np.diag([0.5, 0.0])), O['duo_mother_observed'])


# --------------------------------------------------------------------------
# Young et al. 2022, SN Table 6 and eq. 64
# --------------------------------------------------------------------------
def _young_table6(r, f):
    """Rows of SN Table 6: (v, Var(delta) factor, Var(alpha) factor); factors multiply
    sigma^2 / (n f (1 - f)) for n sib pairs."""
    h = f * (1 - f)
    return {
        'no imputation': (2 / 3, 1 - r, 3 / 8 * (2 - r)),
        'IBD and unphased': (3 / 4 - h / 8,
                             (1 - r * r) * (3 - h / 2) / (2 * (2 + r - (1 - r / 2) * h)),
                             (1 + r) * (2 - r) / (2 * (2 + r - (1 - r / 2) * h))),
        'IBD and phased': (3 / 4, 3 * (1 - r * r) / (2 * (2 + r)), (1 + r) * (2 - r) / (2 * (2 + r))),
        'complete data': (1.0, (1 - r * r) / 2, (1 + r) * (2 - r) / 8),
    }


def test_young2022_table6():
    n = 1000                                     # sib pairs
    for r in (0.0, 0.1, 0.3, 0.5, 0.8, -0.2):
        for f in (0.05, 0.2, 0.35, 0.5):
            for name, (v, fd, fa) in _young_table6(r, f).items():
                tp = ne.theta_perp_from_theta(v)
                res = ne.neff_direct([tp], family_size=[2], count=[n], r=r)
                # our variances are in sigma^2 / V units, V = 2 f (1 - f): factor = n var / 2
                assert close(n * res['var_delta'] / 2, fd), (name, r, f)
                assert close(n * res['var_alpha'] / 2, fa), (name, r, f)
                # eq. 64 off-diagonal: -2(1 - r)(1 + r) / (8 [(2 - r) v + r - 1])
                cov = -(1 - r * r) / (4 * ((2 - r) * v + r - 1))
                assert close(n * res['cov_delta_alpha'] / 2, cov), (name, r, f)
                # N_eff per individual (2n of them) = 1 / (2 * factor)
                assert close(res['neff_per_proband'], 1 / (2 * fd))
            # 'no imputation' is the linear sibship imputation and equals sib differences
            sd = ne.neff_direct([1 / 3], family_size=[2], count=[n], r=r, estimator='sibdiff')
            lin = ne.neff_direct([1 / 3], family_size=[2], count=[n], r=r)
            assert close(sd['delta'], lin['delta']) and close(sd['var_delta'] * n / 2, 1 - r)
            assert close(ne.neff_sibdiff([2] * n, r=r), sd['delta'])
    # neff_design.md 2.4: phased sib pairs give (2 + r) / (3 (1 - r^2)) per individual; a
    # sibship with both parents genotyped counts 1 / (1 - r^2) per sib
    for r in (0.0, 0.3, 0.6):
        assert close(ne.neff_direct([0.5], family_size=[2], count=[500], r=r)['neff_per_proband'],
                     (2 + r) / (3 * (1 - r * r)))
        assert close(ne.neff_direct([1.0], family_size=[2], count=[500], r=r)['neff_per_proband'],
                     1 / (1 - r * r))
    # "up to one third over sib differences" (r = 0): 2/3 against 1/2
    ph = ne.neff_direct([0.5], family_size=[2], count=[500])['delta']
    assert close(ph / ne.neff_sibdiff([2] * 500), 4 / 3)


def test_sibship_gls_matches_brute_force():
    """The exchangeable-GLS sibship information (closed-form weights) equals the explicit
    sum_ab Sigma^-1_ab E[x_a x_b'] for sibships of 3 and 4, Model 1 and Model 2."""
    rng = np.random.default_rng(3)
    for n in (3, 4):
        for r in (0.0, 0.25, -0.2):
            u, b = rng.uniform(0, 1, 2)          # a valid P~: between a trio's and a lone proband's
            P = u * np.array([[0.75, -0.25], [-0.25, 0.75]]) + (1 - u) * np.diag([b, 1 - b]) / 2
            om = ne.omega_from_pcov(P)
            Si = np.linalg.inv(np.full((n, n), r) + (1 - r) * np.eye(n))
            vh = om + 0.25
            E = np.zeros((3, 3))
            for a in range(n):
                for b in range(n):
                    gg = 1.0 if a == b else 0.5
                    E += Si[a, b] * np.array([[gg, .5, .5], [.5, vh[0, 0], vh[0, 1]],
                                              [.5, vh[1, 0], vh[1, 1]]])
            T = np.array([[1, 0, 0], [0, 1, 1]], float)
            E1 = T @ E @ T.T
            res2 = ne.neff_direct(omega=[om], family_size=[n], r=r, model='m2')
            res1 = ne.neff_direct(omega=[om], family_size=[n], r=r, model='m1')
            assert close(res2['cov'], np.linalg.inv(E), rtol=1e-10)
            assert close(res1['cov'], np.linalg.inv(E1), rtol=1e-10)
    # neff_design.md 2.2: at r = 0 sibships need no special treatment
    a = ne.neff_direct([0.4], family_size=[3], count=[100])
    b = ne.pooled_m1(300, 300 * 0.4)
    assert close(a['delta'], b['delta']) and close(a['alpha'], b['alpha'])


def test_own_fill_members_brute_force():
    """Sibships whose members carry their own linear fill g/2 + f (n_own): the closed form equals
    the explicit sum_ab Sigma^-1_ab E[x_a x_b'] with x_b = L g_b for an own member (L = (1, 1/2,
    1/2)), Cov(g_a, g_b) = V/2 between sibs and Cov(h_hat_k, g_b) = ((Omega~ + J/4) 1)_k / 2
    between the shared imputation and an own member; at r = 0 own members are singletons at
    theta_perp 0 (neff_design.md 2.2); a sibship of own members only informs delta + alpha."""
    rng = np.random.default_rng(4)
    L = np.array([1.0, 0.5, 0.5])
    for n in (2, 3, 4):
        for o in range(n + 1):
            for r in (0.0, 0.3, -0.2):
                u, b = rng.uniform(0, 1, 2)
                P = u * np.array([[0.75, -0.25], [-0.25, 0.75]]) + (1 - u) * np.diag([b, 1 - b]) / 2
                om = ne.omega_from_pcov(P)
                vh = om + 0.25
                q = np.r_[0.5, 0.5 * vh.sum(axis=1)]
                Si = np.linalg.inv(np.full((n, n), r) + (1 - r) * np.eye(n))
                own = np.arange(n) >= n - o
                E = np.zeros((3, 3))
                for a in range(n):
                    for c in range(n):
                        gg = 1.0 if a == c else 0.5
                        if not own[a] and not own[c]:
                            C = np.array([[gg, .5, .5], [.5, vh[0, 0], vh[0, 1]],
                                          [.5, vh[1, 0], vh[1, 1]]])
                        elif own[a] and own[c]:
                            C = gg * np.outer(L, L)
                        elif own[c]:
                            C = np.outer(q, L)
                        else:
                            C = np.outer(L, q)
                        E += Si[a, c] * C
                T = np.array([[1, 0, 0], [0, 1, 1]], float)
                E1 = T @ E @ T.T
                tp = float(om.sum())
                got2 = ne._family_info(np.array([tp]), om[None], np.array([float(n)]), np.ones(1),
                                       np.ones(1), r, 'm2', np.array([float(o)]))[0]
                got1 = ne._family_info(np.array([tp]), None, np.array([float(n)]), np.ones(1),
                                       np.ones(1), r, 'm1', np.array([float(o)]))[0]
                assert close(got2, E, rtol=1e-10, atol=1e-12), (n, o, r)
                assert close(got1, E1, rtol=1e-10, atol=1e-12), (n, o, r)
    # r = 0: own members are exactly singletons with theta_perp 0
    a = ne.neff_direct([0.5, 0.0], family_size=[2, 3], count=[500, 200], n_own=[0, 3])
    b = ne.neff_direct([0.5, 0.0], family_size=[2, 1], count=[500, 600])
    assert close(a['delta'], b['delta']) and close(a['Theta'], b['Theta'])
    # r > 0: an own-only sibship gives no within-family information on delta (rank one), so it
    # predicts less than the shared-imputation model at theta_perp 0
    a = ne.neff_direct([0.5, 0.0], family_size=[2, 3], count=[500, 200], n_own=[0, 3], r=0.4)
    b = ne.neff_direct([0.5, 0.0], family_size=[2, 3], count=[500, 200], r=0.4)
    assert a['delta'] < 0.95 * b['delta']
    E = ne._family_info(np.zeros(1), None, np.array([3.0]), np.ones(1), np.ones(1), 0.4, 'm1',
                        np.array([3.0]))[0]
    assert abs(np.linalg.det(E)) < 1e-12 and close(E, E[0, 0] * np.ones((2, 2)))
    assert ne.neff_direct([0.0], family_size=[3], n_own=[3], r=0.4)['delta'] == 0.0
    try:
        ne.neff_direct([0.5], family_size=[2], n_own=[3])
    except ValueError:
        pass
    else:
        raise AssertionError('n_own > family_size accepted')


# --------------------------------------------------------------------------
# Guan et al. 2025, SN 2.1-2.2
# --------------------------------------------------------------------------
def _guan_211_var_delta(n0, n1, r, v, f, s2=1.0):
    """Guan SN 2.1.1, general case: Var(delta_hat) from n0 sib pairs (Young's eq. 64 matrix) and
    n1 singletons (information 2 n1 f(1-f)/s2 [1 1]'[1 1]), and Var(delta_hat_0) from the pairs
    alone."""
    h = f * (1 - f)
    C0 = s2 * (1 + r) / (8 * ((2 - r) * v + r - 1) * n0 * h) * np.array(
        [[4 * v * (1 - r), -2 * (1 - r)], [-2 * (1 - r), 2 - r]])
    I1 = 2 * n1 * h / s2 * np.ones((2, 2))
    C = np.linalg.inv(np.linalg.inv(C0) + I1)
    return C[0, 0], C0[0, 0]


def test_guan2025_sn211_sib_pairs_and_singletons():
    # closed form at r = 0, phased IBD: N_eff = 2 n0 (2 n0 + n1) / (3 n0 + n1) and the relative
    # effective sample size 1 + n1 / (6 n0 + 2 n1), -> 3/2 as n1 / n0 -> inf
    for n0, n1 in ((24996, 24995), (1500, 1500), (1000, 0), (100, 5000), (2000, 2000)):
        both = ne.neff_direct([0.5, 0.0], family_size=[2, 1], count=[n0, n1])
        pairs = ne.neff_direct([0.5], family_size=[2], count=[n0])
        assert close(both['delta'], 2 * n0 * (2 * n0 + n1) / (3 * n0 + n1))
        assert close(both['delta'] / pairs['delta'], 1 + n1 / (6 * n0 + 2 * n1))
        # Var(delta_hat) = sigma^2 (3 n0 + n1) / (n0 f(1-f) (2 n1 + 4 n0)), ours in sigma^2/V units
        assert close(both['var_delta'], 2 * (3 * n0 + n1) / (n0 * (2 * n1 + 4 * n0)))
    assert close(ne.neff_direct([0.5, 0.0], family_size=[2, 1], count=[1, 1e7])['delta']
                 / ne.neff_direct([0.5], family_size=[2], count=[1])['delta'], 1.5, rtol=1e-6)
    # general case (any r, phased or unphased v): Guan's matrix expression, numerically
    for r in (0.0, 0.2, 0.389, 0.674):
        for f in (0.1, 0.3, 0.5):
            for v in (0.75, 0.75 - f * (1 - f) / 8):
                for n0, n1 in ((24996, 24995), (1500, 3000)):
                    vd, vd0 = _guan_211_var_delta(n0, n1, r, v, f)
                    tp = ne.theta_perp_from_theta(v)
                    both = ne.neff_direct([tp, 0.0], family_size=[2, 1], count=[n0, n1], r=r)
                    pairs = ne.neff_direct([tp], family_size=[2], count=[n0], r=r)
                    V = 2 * f * (1 - f)
                    assert close(both['var_delta'] / V, vd, rtol=1e-10)
                    assert close(pairs['var_delta'] / V, vd0, rtol=1e-10)
                    assert close(both['delta'] / pairs['delta'], vd0 / vd, rtol=1e-10)


def test_guan2025_sn212_duos_and_singletons():
    P_duo = np.diag([0.5, 0.0])                  # father from phase, mother observed (V units)
    om_duo = ne.omega_from_pcov(P_duo)
    om_single = ne.omega_from_pcov(np.array([[0.75, -0.25], [-0.25, 0.75]]))
    M2 = np.array([[2, -1, -2], [-1, 1, 1], [-2, 1, 3]], float)
    # Guan's printed Var(theta_hat_0) (from Young et al. 2022 SN 5.3) gives the NTC of the
    # *observed* parent variance 1 and the imputed parent's 3, but labels them (alpha_p, alpha_m)
    # while the text imputes the father.  With the father imputed from phase, alpha_p is reached
    # only through the transmitted paternal allele, so Var(alpha_p) = 3 sigma^2 / (n0 f(1-f)):
    # ours in the order (delta, alpha_p, alpha_m) equals their matrix with the two NTCs swapped.
    # The relative effective sample sizes are unaffected (the singletons' [1, 1/2, 1/2] is
    # symmetric in the parents).
    swap = [0, 2, 1]
    for f in (0.1, 0.3, 0.5):
        h = f * (1 - f)
        for alpha_p in (0.0, 0.05, 0.3, 1.0):
            # sigma^2 = 1; the duos' residual variance carries alpha' P alpha = f(1-f) alpha_p^2
            s2 = 1.0 + ne.residual_inflation((alpha_p, 0.2), P_duo, f)
            a = alpha_p ** 2 * h
            assert close(s2, 1 + a)
            for n0, n1 in ((1500, 1500), (3000, 700), (100, 10000)):
                # Model 2: Var(theta_hat_0) = (sigma^2 + f(1-f) alpha_p^2) / (n0 f(1-f)) M2
                d0 = ne.neff_direct(omega=[om_duo], count=[n0], sigma2=[s2], model='m2')
                assert close(d0['cov'][np.ix_(swap, swap)] / (2 * h), (1 + a) / (n0 * h) * M2,
                             rtol=1e-10)
                fo = ne.neff_direct(omega=[O['duo_father_observed']], count=[n0], model='m2')
                assert close(fo['cov'] / (2 * h), 1 / (n0 * h) * M2, rtol=1e-10)
                d = ne.neff_direct(omega=[om_duo, om_single], count=[n0, n1], sigma2=[s2, 1.0],
                                   model='m2')
                assert close(d['delta'] / d0['delta'],
                             1 + (n1 + a * n1) / (3 * n1 + 4 * n0 + 3 * a * n1), rtol=1e-10)
                # Model 1: Var(delta_hat_0) = (3/2)(sigma^2 + f(1-f) alpha_p^2) / (n0 f(1-f))
                e0 = ne.neff_direct([0.5], count=[n0], sigma2=[s2])
                assert close(e0['var_delta'] / (2 * h), 1.5 * (1 + a) / (n0 * h), rtol=1e-10)
                e = ne.neff_direct([0.5, 0.0], count=[n0, n1], sigma2=[s2, 1.0])
                assert close(e['delta'] / e0['delta'],
                             1 + (n1 + a * n1) / (2 * n1 + 3 * n0 + 2 * a * n1), rtol=1e-10)
                if alpha_p == 0.0:     # their approximations with alpha_p^2 ~ 0
                    assert close(d['delta'] / d0['delta'], 1 + n1 / (3 * n1 + 4 * n0))
                    assert close(e['delta'] / e0['delta'], 1 + n1 / (2 * n1 + 3 * n0))
    # SN 2.2: duos, Model 1 gives 2/3 per proband, Model 2 1/2
    assert close(ne.neff_direct([0.5], count=[10])['neff_per_proband'], 2 / 3)
    assert close(ne.neff_direct(omega=[om_duo], count=[10], model='m2')['neff_per_proband'], 0.5)


# --------------------------------------------------------------------------
# general identities
# --------------------------------------------------------------------------
def test_pooled_identities():
    rng = np.random.default_rng(1)
    # random calibrated imputations: P~ between 0 (trio) and the lone proband's
    lone = np.array([[0.75, -0.25], [-0.25, 0.75]])
    u = rng.uniform(0, 1, 400)
    b = rng.uniform(0, 1, 400)[:, None, None]
    P = u[:, None, None] * lone + (1 - u[:, None, None]) * b * np.diag([0.5, 0.0])[None]
    om = ne.omega_from_pcov(P)
    tp = ne.theta_perp_from_omega(om)
    N, T = tp.size, tp.sum()
    d = ne.neff_direct(tp)
    p1 = ne.pooled_m1(N, T)
    for k in ('delta', 'alpha', 'beta', 'var_delta', 'var_alpha', 'var_beta', 'cov_delta_alpha'):
        assert close(d[k], p1[k], rtol=1e-9), k
    assert close(d['delta'], 2 * N * T / (N + T)) and close(d['alpha'], T) and close(d['beta'], N)
    assert close(d['cov_delta_alpha'], -d['var_alpha'])          # Cov(delta, alpha) = -Var(alpha)
    d2 = ne.neff_direct(omega=om, model='m2')
    p2 = ne.pooled_m2(N, om.sum(0))
    p2b = ne.pooled_m2(N, np.array([om[:, 0, 0].sum(), om[:, 0, 1].sum(), om[:, 1, 1].sum()]))
    for k in ('delta', 'alpha', 'beta', 'var_delta', 'var_alpha'):
        assert close(d2[k], p2[k], rtol=1e-9) and close(p2[k], p2b[k]), k
    assert d2['delta'] <= d['delta'] + 1e-9                         # Model 2 never more precise
    # stratified per proband = sum nu <= pooled (concavity; the gap is Guan's unified gain)
    st = ne.neff_direct(tp, estimator='stratified')
    assert close(st['delta'], ne.neff_stratified_sum(tp), rtol=1e-9)
    assert close(st['delta'], ne.nu(tp).sum(), rtol=1e-9) and st['delta'] <= d['delta']
    # vectorized over SNPs
    Tj = rng.uniform(0, 300, 7)
    v = ne.pooled_m1(1000, Tj)
    assert v['delta'].shape == (7,) and close(v['delta'], 2000 * Tj / (1000 + Tj))
    oms = rng.uniform(0.1, 0.2, (5, 1, 1)) * np.eye(2)[None] * 100
    assert ne.pooled_m2(1000, oms)['delta'].shape == (5,)
    # NaN rows (nothing imputed) are dropped
    dn = ne.neff_direct(np.r_[tp, nan])
    assert dn['n_dropped'] == 1 and close(dn['delta'], d['delta'])
    # not estimable: singletons only (Model 1), half sibs only (Model 2)
    s = ne.neff_direct([0.0], count=[100])
    assert s['delta'] == 0 and not s['estimable']['delta'] and close(s['beta'], 100)
    assert s['var_delta'] == math.inf and not ne.pooled_m1(100, 0.0)['estimable']
    hs = ne.neff_direct(omega=[O['halfsib_maternal_blup']], count=[2000], model='m2')
    assert hs['delta'] == 0 and not hs['estimable']['delta']
    assert not ne.pooled_m2(2000, 2000 * O['halfsib_maternal_blup'])['estimable']
    # linear sibships: Model 2 identifies delta and the average NTC, not alpha_p, alpha_m apart
    ls = ne.neff_direct(omega=[ne.omega_linear_sibship(2)], family_size=[2], count=[500], model='m2')
    assert ls['estimable']['delta'] and ls['estimable']['alpha'] and close(ls['neff_per_proband'], 0.5)
    # pooled with trios, half sibs contribute under Model 2
    mix = ne.neff_direct(omega=[O['trio'], O['halfsib_maternal_blup']], count=[100, 2000], model='m2')
    assert mix['delta'] > ne.neff_direct(omega=[O['trio']], count=[100], model='m2')['delta']
    for fn in (ne.neff_direct, ne.neff_stratified_sum):   # af_* (C2 fails)
        try:
            fn([0.5, -1.0])
        except ValueError:
            pass
        else:
            raise AssertionError('theta_perp < 0 must raise')
    # RDR counts a negative theta_perp as 0, with a warning (methods/rdr.md, "SNP set")
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        r = ne.neff_rdr([0.5, -1.0])
    assert r['n_negative'] == 1 and close(r['Theta'], 0.5) and any(
        issubclass(x.category, RuntimeWarning) for x in w)
    assert close(ne.neff_direct([0.5, -1e-9])['Theta'], 0.5)          # rounding is clipped
    try:
        ne.neff_direct([0.5], model='m2')
    except ValueError:
        pass
    else:
        raise AssertionError('m2 without omega must raise')
    try:
        ne.neff_direct([0.5], family_size=[3], r=-0.6)
    except ValueError:
        pass
    else:
        raise AssertionError('r outside (-1/(n-1), 1) must raise')


# --------------------------------------------------------------------------
# the pilots (neff_design.md section 7)
# --------------------------------------------------------------------------
# gwas_neff_pilot.tsv (identical in all three seeds): cohort, model, r, phenotyped, neff_pred
GWAS_PILOT_PRED = [
    ('trio', 'M1', 0.0, 2000, 2000.0), ('trio', 'M2', 0.0, 2000, 2000.0),
    ('trio', 'strat', 0.0, 2000, 2000.0), ('duo', 'M1', 0.0, 2000, 1333.3),
    ('duo', 'M2', 0.0, 2000, 1000.0), ('duo', 'strat', 0.0, 2000, 1333.3),
    ('sib_ibd', 'M1', 0.0, 4000, 2666.7), ('sib_ibd', 'M2', 0.0, 4000, 2666.7),
    ('sib_ibd', 'strat', 0.0, 4000, 2666.7), ('sib_ibd', 'sibdiff', 0.0, 4000, 2000.0),
    ('sib_lin', 'M1', 0.0, 4000, 2000.0), ('sib_lin', 'M2', 0.0, 4000, 2000.0),
    ('sib_lin', 'strat', 0.0, 4000, 2000.0), ('sib_lin', 'sibdiff', 0.0, 4000, 2000.0),
    ('halfsib', 'M1', 0.0, 2000, 250.0), ('halfsib', 'M2', 0.0, 2000, nan),
    ('halfsib', 'strat', 0.0, 2000, 250.0), ('sib_ibd+single', 'M1', 0.0, 6000, 3000.0),
    ('sib_ibd+single', 'M2', 0.0, 6000, 3000.0), ('sib_ibd+single', 'strat', 0.0, 6000, 2666.7),
    ('sib_ibd+single', 'sibdiff', 0.0, 6000, 2000.0), ('halfsib+single', 'M1', 0.0, 4000, 258.1),
    ('halfsib+single', 'M2', 0.0, 4000, nan), ('halfsib+single', 'strat', 0.0, 4000, 250.0),
    ('all', 'M1', 0.0, 16000, 9210.7), ('all', 'M2', 0.0, 16000, 9089.8),
    ('all', 'strat', 0.0, 16000, 8250.0), ('all', 'sibdiff', 0.0, 16000, 4000.0),
    ('trio', 'M1', 0.3, 2000, 2000.0), ('trio', 'M2', 0.3, 2000, 2000.0),
    ('trio', 'strat', 0.3, 2000, 2000.0), ('duo', 'M1', 0.3, 2000, 1333.3),
    ('duo', 'M2', 0.3, 2000, 1000.0), ('duo', 'strat', 0.3, 2000, 1333.3),
    ('sib_ibd', 'M1', 0.3, 4000, 3370.0), ('sib_ibd', 'M2', 0.3, 4000, 3370.0),
    ('sib_ibd', 'strat', 0.3, 4000, 3370.0), ('sib_ibd', 'sibdiff', 0.3, 4000, 2857.1),
    ('sib_lin', 'M1', 0.3, 4000, 2857.1), ('sib_lin', 'M2', 0.3, 4000, 2857.1),
    ('sib_lin', 'strat', 0.3, 4000, 2857.1), ('sib_lin', 'sibdiff', 0.3, 4000, 2857.1),
    ('halfsib', 'M1', 0.3, 2000, 250.0), ('halfsib', 'M2', 0.3, 2000, nan),
    ('halfsib', 'strat', 0.3, 2000, 250.0), ('sib_ibd+single', 'M1', 0.3, 6000, 3680.0),
    ('sib_ibd+single', 'M2', 0.3, 6000, 3680.0), ('sib_ibd+single', 'strat', 0.3, 6000, 3370.0),
    ('sib_ibd+single', 'sibdiff', 0.3, 6000, 2857.1), ('halfsib+single', 'M1', 0.3, 4000, 258.1),
    ('halfsib+single', 'M2', 0.3, 4000, nan), ('halfsib+single', 'strat', 0.3, 4000, 250.0),
    ('all', 'M1', 0.3, 16000, 10761.8), ('all', 'M2', 0.3, 16000, 10626.7),
    ('all', 'strat', 0.3, 16000, 9810.4), ('all', 'sibdiff', 0.3, 16000, 5714.3),
]
PILOT_TYPES = {      # pilot type -> (Omega~, phenotyped sibs); the pilot's sib_ibd matrix is _po
    'trio': (O['trio'], 1), 'duo': (O['duo_mother_observed'], 1),
    'sib_ibd': (O['sib_ibd_phased_po'], 2), 'sib_lin': (ne.omega_linear_sibship(2), 2),
    'single': (O['single'], 1), 'halfsib': (O['halfsib_maternal_blup'], 1),
}
PILOT_COHORTS = {
    'trio': ['trio'], 'duo': ['duo'], 'sib_ibd': ['sib_ibd'], 'sib_lin': ['sib_lin'],
    'halfsib': ['halfsib'], 'sib_ibd+single': ['sib_ibd', 'single'],
    'halfsib+single': ['halfsib', 'single'],
    'all': ['trio', 'duo', 'sib_ibd', 'sib_lin', 'single', 'halfsib'],
}


def test_gwas_pilot_predictions():
    K = 2000
    for cohort, model, r, npheno, pred in GWAS_PILOT_PRED:
        types = PILOT_COHORTS[cohort]
        om = np.array([PILOT_TYPES[t][0] for t in types])
        n = [PILOT_TYPES[t][1] for t in types]
        kw = dict(omega=om, family_size=n, count=K, r=r)
        if model == 'sibdiff':
            res = ne.neff_direct(estimator='sibdiff', **kw)
        elif model == 'strat':
            res = ne.neff_direct(estimator='stratified', **kw)
        else:
            res = ne.neff_direct(model=model.lower(), **kw)
        assert res['N'] == npheno or model == 'sibdiff'
        if math.isnan(pred):                     # the pilot printed nan: not estimable
            assert res['delta'] == 0 and not res['estimable']['delta'], (cohort, model, r)
        else:
            assert round(res['delta'], 1) == pred, (cohort, model, r, res['delta'], pred)
    # 'all six types': Theta = 6,467 of 16,000, 2 N Theta / (N + Theta) = 9,211 (section 7.1)
    om = np.array([PILOT_TYPES[t][0] for t in PILOT_COHORTS['all']])
    res = ne.neff_direct(omega=om, family_size=[PILOT_TYPES[t][1] for t in PILOT_COHORTS['all']],
                         count=K)
    assert round(res['Theta']) == 6467 and round(res['delta']) == 9211


# rdr_neff_pilot.tsv, null rows: composition, N, ncomp, component, var_pred (M = 6,000), neff_pred
RDR_PILOT_PRED = [
    ('trio', 3000, 3, 'v_o', 0.005335, 3000), ('trio', 3000, 3, 'v_p', 0.005335, 3000),
    ('trio', 3000, 3, 'c', 0.008003, 3000), ('trio', 3000, 2, 'v_o', 0.001778, 3000),
    ('trio', 3000, 2, 'v_p', 0.001778, 3000), ('sib_ibd', 3000, 3, 'v_o', 0.012, 2000),
    ('sib_ibd', 3000, 3, 'v_p', 0.02134, 1500), ('sib_ibd', 3000, 3, 'c', 0.02668, 1643),
    ('sib_ibd', 3000, 2, 'v_o', 0.002401, 2582), ('sib_ibd', 3000, 2, 'v_p', 0.004268, 1937),
    ('sib_lin', 3000, 3, 'v_o', 0.02134, 1500), ('sib_lin', 3000, 3, 'v_p', 0.04802, 1000),
    ('sib_lin', 3000, 3, 'c', 0.05602, 1134), ('sib_lin', 3000, 2, 'v_o', 0.003049, 2291),
    ('sib_lin', 3000, 2, 'v_p', 0.006859, 1528), ('halfsib', 3000, 3, 'v_o', 0.3414, 375),
    ('halfsib', 3000, 3, 'v_p', 1.2, 200), ('halfsib', 3000, 3, 'c', 1.24, 241),
    ('halfsib', 3000, 2, 'v_o', 0.01101, 1206), ('halfsib', 3000, 2, 'v_p', 0.03872, 643),
    ('biobank_mix', 3000, 3, 'v_o', 0.02788, 1313), ('biobank_mix', 3000, 3, 'v_p', 0.06808, 840),
    ('biobank_mix', 3000, 3, 'c', 0.0776, 964), ('biobank_mix', 3000, 2, 'v_o', 0.003423, 2162),
    ('biobank_mix', 3000, 2, 'v_p', 0.008357, 1384),
    ('biobank_mix_rule', 2100, 3, 'v_o', 0.03335, 1200),
    ('biobank_mix_rule', 2100, 3, 'v_p', 0.06808, 840),
    ('biobank_mix_rule', 2100, 3, 'c', 0.08169, 939),
    ('biobank_mix_rule', 2100, 2, 'v_o', 0.005558, 1697),
    ('biobank_mix_rule', 2100, 2, 'v_p', 0.01134, 1188),
]
RDR_TP = {'trio': 1.0, 'sib_ibd': 0.5, 'sib_lin': 1 / 3, 'halfsib': 1 / 15, 'single': 0.0}
RDR_COMPS = {
    'trio': {'trio': 1.0}, 'sib_ibd': {'sib_ibd': 1.0}, 'sib_lin': {'sib_lin': 1.0},
    'halfsib': {'halfsib': 1.0},
    'biobank_mix': {'trio': .1, 'sib_ibd': .2, 'sib_lin': .2, 'halfsib': .2, 'single': .3},
    'biobank_mix_rule': {'trio': .1, 'sib_ibd': .2, 'sib_lin': .2, 'halfsib': .2},
}


def test_rdr_pilot_predictions():
    M, Nbase = 6000, 3000
    for comp, N, ncomp, name, var, nf in RDR_PILOT_PRED:
        tp = np.concatenate([np.full(int(round(fr * Nbase)), RDR_TP[t])
                             for t, fr in RDR_COMPS[comp].items()])
        res = ne.neff_rdr(tp, ncomp=ncomp, M=M)
        assert res['N'] == N
        assert float('%.4g' % res[name]['var']) == var, (comp, ncomp, name, res[name]['var'], var)
        assert round(res[name]['neff']) == nf, (comp, ncomp, name, res[name]['neff'], nf)
    # the information rule (D-0065) drops the lone probands without losing v_p (3 components)
    full = np.r_[np.ones(300), np.full(600, .5), np.full(600, 1 / 3), np.full(600, 1 / 15), np.zeros(900)]
    assert close(ne.neff_rdr(full)['v_p']['neff'], ne.neff_rdr(full[full >= 0.02])['v_p']['neff'])


def test_rdr_closed_forms():
    rng = np.random.default_rng(5)
    tp = rng.uniform(0, 1, 500)
    T, S2 = tp.sum(), (tp ** 2).sum()
    res = ne.neff_rdr(tp)
    Ne = res['v_p']['neff']
    assert close(Ne * (Ne - 1), T * T - S2, rtol=1e-9)              # exact under the null
    N, _, (i1, i2, i3) = ne.rdr_he_information(tp)
    assert close([res['v_o']['var'], res['v_p']['var'], res['c']['var']],
                 [1 / i1 + 4 / i2 + 1 / i3, 4 / i3, 4 / i2 + 4 / i3], rtol=1e-9)
    r2 = ne.neff_rdr(tp, ncomp=2)
    assert close([r2['v_o']['var'], r2['v_p']['var']], [1 / i1 + 1 / (i2 + i3), 4 / (i2 + i3)], rtol=1e-9)
    # two components, Theta << N: N_eff(v_p) ~ sqrt(2/3 N Theta)
    small = np.r_[np.full(100, 1.0), np.zeros(99900)]
    assert close(ne.neff_rdr(small, ncomp=2)['v_p']['neff'], math.sqrt(2 / 3 * 1e5 * 100), rtol=0.01)
    # counts = expanded vector; lone probands only: v_p and c not estimable
    assert close(ne.neff_rdr([1.0, 0.5], count=[10, 20])['v_p']['neff'],
                 ne.neff_rdr(np.r_[np.ones(10), np.full(20, .5)])['v_p']['neff'])
    lone = ne.neff_rdr(np.zeros(50))
    assert lone['v_p']['neff'] == 0 and not lone['v_p']['estimable'] and not lone['c']['estimable']
    assert not ne.neff_rdr(np.zeros(50), ncomp=2)['v_o']['estimable']      # only v_o + v_p/2


# --------------------------------------------------------------------------
# Monte Carlo: tier B (realized design) against the closed forms
# --------------------------------------------------------------------------
def _simulate(t, K, f, rng):
    """(g (K, n, M), h_p, h_m (K, M)) for one pilot family type; exact conditional expectations
    (as notes/fam_impute/neff_sim/gwas_neff_pilot.py)."""
    M = f.size
    hap = lambda: (rng.random((K, 2, M)) < f).astype(np.int8)   # noqa: E731
    fa, mo = hap(), hap()
    n = PILOT_TYPES[t][1]
    pi = rng.integers(0, 2, size=(K, n, M))
    mi = rng.integers(0, 2, size=(K, n, M))
    kk = np.arange(K)[:, None, None]
    jj = np.arange(M)[None, None, :]
    pa, ma = fa[kk, pi, jj], mo[kk, mi, jj]
    g = (pa + ma).astype(np.float64)
    if t == 'trio':
        hp, hm = fa.sum(1).astype(float), mo.sum(1).astype(float)
    elif t == 'duo':
        hp, hm = pa[:, 0] + f, mo.sum(1).astype(float)
    elif t == 'sib_ibd':
        def read(par, idx, al):
            return np.where(idx[:, 0] == idx[:, 1], al[:, 0] + f, par.sum(1))
        hp, hm = read(fa, pi, pa), read(mo, mi, ma)
    elif t == 'sib_lin':
        hp = hm = 2 * f + (g.sum(1) - 4 * f) / 3.0
    elif t == 'single':
        hp = hm = (g[:, 0] + 2 * f) / 2.0
    elif t == 'halfsib':
        fa2 = hap()
        hi = rng.integers(0, 2, size=(K, M))
        mi2 = rng.integers(0, 2, size=(K, M))
        ik, jm = np.arange(K)[:, None], np.arange(M)[None, :]
        gh = (fa2[ik, hi, jm] + mo[ik, mi2, jm]).astype(float)
        ci, ch = g[:, 0] - 2 * f, gh - 2 * f
        hm = 2 * f + 0.4 * (ci + ch)
        hp = 2 * f + (8 / 15) * ci - (2 / 15) * ch
    return g, np.asarray(hp, float), np.asarray(hm, float)


def test_gwas_design_monte_carlo():
    """Realized GLS Gram matrices (true-mean centered) of simulated families: the per-SNP
    design variance of delta_hat, averaged over SNPs, matches neff_direct within 1.5%; the
    empirical theta_perp matches the reported one (calibration within 5%)."""
    rng = np.random.default_rng(11)
    K, M = 1500, 120
    f = rng.uniform(0.05, 0.5, M)
    V = 2 * f * (1 - f)
    types = PILOT_COHORTS['all']
    sims = {t: _simulate(t, K, f, rng) for t in types}
    emp, rep, lab = [], [], []
    for t in types:
        g, hp, hm = sims[t]
        emp.append(ne.theta_perp_empirical(g[:, 0], hp + hm, f))
        rep.append(np.full(K, ne.theta_perp_from_omega(PILOT_TYPES[t][0])))
        lab += [t] * K
    cal = ne.calibration(np.concatenate(emp), np.concatenate(rep), groups=lab)
    assert not any(c['flag'] for c in cal.values()), cal
    for t in ('trio', 'duo', 'sib_ibd', 'sib_lin', 'halfsib'):
        assert abs(cal[t]['ratio'] - 1) < 0.03, (t, cal[t])
    for r in (0.0, 0.3):
        for model in ('m1', 'm2'):
            G = 0.0
            for t in types:
                g, hp, hm = sims[t]
                n = PILOT_TYPES[t][1]
                cg = g - 2 * f
                par = [hp + hm - 4 * f] if model == 'm1' else [hp - 2 * f, hm - 2 * f]
                if n == 1:
                    X = np.stack([cg[:, 0]] + par, -1)                       # (K, M, p)
                else:                                                         # GLS whitening
                    d = np.stack([(cg[:, 0] - cg[:, 1]) / np.sqrt(2 * (1 - r))]
                                 + [0 * p for p in par], -1)
                    s = np.stack([(cg[:, 0] + cg[:, 1]) / np.sqrt(2 * (1 + r))]
                                 + [2 * p / np.sqrt(2 * (1 + r)) for p in par], -1)
                    X = np.concatenate([d, s], 0)
                G = G + np.einsum('kmp,kmq->mpq', X, X)
            G = G / V[:, None, None]
            var_d = np.linalg.inv(G)[:, 0, 0]                                 # sigma2 / V units
            design = 2 / var_d.mean()                                         # harmonic mean
            om = np.array([PILOT_TYPES[t][0] for t in types])
            pred = ne.neff_direct(omega=om, family_size=[PILOT_TYPES[t][1] for t in types],
                                  count=K, r=r, model=model)['delta']
            assert abs(design / pred - 1) < 0.015, (r, model, design, pred)
    # a miscalibrated method is flagged: singletons imputed with frequencies off by 0.1, duos
    # whose parental sums carry extra noise
    g, hp, hm = sims['single']
    fw = np.clip(f + 0.1, 0, 0.95)
    e1 = ne.theta_perp_empirical(g[:, 0], g[:, 0] + 2 * fw, f)
    g2, hp2, hm2 = sims['duo']
    e2 = ne.theta_perp_empirical(g2[:, 0], hp2 + hm2 + rng.normal(0, np.sqrt(0.3 * V), (K, M)), f)
    cal = ne.calibration(np.r_[e1, e2], np.r_[np.zeros(K), np.full(K, 0.5)],
                         groups=['single'] * K + ['duo'] * K)
    assert cal['single']['flag'] and math.isnan(cal['single']['ratio'])
    assert cal['duo']['flag'] and cal['duo']['ratio'] > 1.4


def test_rdr_design_monte_carlo():
    """RDR's realized off-diagonal Frobenius products (falconer.grm.rdr normalization) give the
    design variance under the null; it matches neff_rdr's closed form within 3%."""
    rng = np.random.default_rng(21)
    M = 2000
    f = rng.uniform(0.05, 0.5, M)
    V = 2 * f * (1 - f)
    mix = {'trio': 60, 'sib_ibd': 120, 'sib_lin': 120, 'halfsib': 120, 'single': 180}
    gs, Ss, tps = [], [], []
    for t, K in mix.items():
        g, hp, hm = _simulate(t, K, f, rng)
        gs.append(g[:, 0])
        Ss.append(hp + hm)
        tps.append(np.full(K, RDR_TP[t]))
    g, S, tp = np.concatenate(gs), np.concatenate(Ss), np.concatenate(tps)
    Zo = (g - 2 * f) / np.sqrt(V)
    Zp = (S - 4 * f) / np.sqrt(V)
    R = [Zo @ Zo.T / M, Zp @ Zp.T / (2 * M), (Zo @ Zp.T + Zp @ Zo.T) / (2 * M)]
    off = ~np.eye(g.shape[0], dtype=bool)
    XtX = np.array([[0.5 * (a[off] * b[off]).sum() for b in R] for a in R])
    for ncomp in (3, 2):
        idx = list(range(ncomp))
        design = np.diag(np.linalg.inv(XtX[np.ix_(idx, idx)]))
        res = ne.neff_rdr(tp, ncomp=ncomp, M=M)
        pred = np.array([res[c]['var'] for c in ne.RDR_COMPONENTS[:ncomp]])
        assert np.all(np.abs(design / pred - 1) < 0.03), (ncomp, design, pred)


# --------------------------------------------------------------------------
# units, summaries, the table, the log line
# --------------------------------------------------------------------------
def test_units():
    assert close(ne.to_tan(1.0, 'delta'), 0.5) and close(ne.to_tan(1.0, 'alpha'), 1.0)
    assert close(ne.to_tan(1.0, 'beta', sigma2_y=1.0, sigma2_eps=0.8), 1.25)
    x = np.array([100.0, 2500.0])
    for tg in ('delta', 'alpha', 'beta'):
        assert close(ne.from_tan(ne.to_tan(x, tg, 1.3, 0.9), tg, 1.3, 0.9), x)
        f = np.array([0.1, 0.4])
        se = ne.predicted_se(x, f, 0.7, tg)
        assert close(ne.neff_from_se(se, f, 0.7, tg), x)
    # a trio cohort of N: Var(delta) = 2 sigma2 / (N V) -> N_eff N
    f, N = 0.3, 5000
    se = math.sqrt(2 / (N * 2 * f * (1 - f)))
    assert close(ne.neff_from_se(se, f, 1.0), N)
    assert close(ne.residual_inflation(0.1, np.diag([0.5, 0.0]), 0.25), 0.25 * 0.75 * 0.01)
    try:
        ne.to_tan(1.0, 'gamma')
    except ValueError:
        pass
    else:
        raise AssertionError('unknown target must raise')


def test_summaries_table_logline():
    s = ne.summarize([100.0, 200.0, 400.0, nan, -1.0])
    assert s['n_snps'] == 3 and s['n_skipped'] == 2 and s['median'] == 200.0
    assert close(s['harmonic_mean'], 3 / (1 / 100 + 1 / 200 + 1 / 400))
    assert ne.summarize([0.0, 10.0])['harmonic_mean'] == 0.0
    assert math.isnan(ne.summarize([nan])['median'])
    om = np.array([PILOT_TYPES[t][0] for t in PILOT_COHORTS['all']])
    n = [PILOT_TYPES[t][1] for t in PILOT_COHORTS['all']]
    rows = ne.neff_table(omega=om, family_size=n, count=2000)
    keys = {'estimator', 'target', 'N', 'Theta', 'neff', 'neff_per_proband', 'r', 'estimable', 'exact'}
    assert all(set(rw) == keys for rw in rows)
    get = {(rw['estimator'], rw['target']): rw for rw in rows}
    assert round(get[('pooled_m1', 'delta')]['neff'], 1) == 9210.7
    assert close(get[('pooled_m1', 'alpha')]['neff'], get[('pooled_m1', 'alpha')]['Theta'])
    assert round(get[('pooled_m2', 'delta')]['neff'], 1) == 9089.8
    assert get[('stratified', 'delta')]['neff'] == 8250.0
    assert get[('sibdiff', 'delta')]['neff'] == 4000.0
    assert ('rdr_3comp', 'rdr_vp') in get and ('rdr_2comp', 'rdr_vo') in get
    assert not get[('rdr_3comp', 'rdr_vp')]['exact']            # sibships among the probands
    rdr_only = {(rw['estimator'], rw['target']): rw for rw in ne.neff_table(np.r_[np.ones(10), np.zeros(5)])}
    assert rdr_only[('rdr_3comp', 'rdr_vp')]['exact'] and ('sibdiff', 'delta') not in rdr_only
    line = ne.log_line(ne.pooled_m1(16000, 6466.67), pred=9210.7)
    assert line.startswith('N_eff (trio units) direct 9,211 [pred 9,211] NTC 6,467 population 16,000')
    assert line.endswith('per proband 0.576')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
