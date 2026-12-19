#!/usr/bin/env python3
"""falconer.he: Haseman-Elston regression against a dense brute-force reference, against
falconer.greml.fit, on indefinite matrices, and the calibration of its standard errors.

    python3 tests/api/test_he_api.py        (or: pytest tests/api)

Everything runs single-threaded.  The relationship matrices are held in single precision
(GRMSet), so the dense references use the same single-precision values."""
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import greml, he  # noqa: E402


def close(a, b, rtol, what, atol=0.0):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not np.allclose(a, b, rtol=rtol, atol=atol):
        raise AssertionError('%s: %s vs %s (max abs diff %.3g)' % (what, a, b, np.max(np.abs(a - b))))


def genotypes(rng, n, m):
    f = rng.uniform(0.05, 0.5, m)
    Z = rng.binomial(2, f, (n, m)).astype(np.float64)
    Z -= Z.mean(axis=0)
    sd = Z.std(axis=0)
    return Z[:, sd > 0] / sd[sd > 0]


def phenotype(rng, Zs, vgs, ve):
    y = rng.normal(0.0, math.sqrt(ve), Zs[0].shape[0])
    for Z, vg in zip(Zs, vgs):
        y += Z @ rng.normal(0.0, math.sqrt(vg / Z.shape[1]), Z.shape[1])
    return y


def single(K):
    """K as the GRMSet holds it (single precision), back in double."""
    return np.asarray(K, dtype=np.float32).astype(np.float64)


_DATA = {}


def small():
    """Two GRMs, two covariates, n = 90."""
    if 'small' not in _DATA:
        rng = np.random.default_rng(21)
        n = 90
        Z = genotypes(rng, n, 300)
        Za, Zb = Z[:, :150], Z[:, 150:]
        C = rng.standard_normal((n, 2))
        y = phenotype(rng, [Za, Zb], [0.4, 0.2], 0.4) + 1.0 + C @ [0.5, -0.3]
        _DATA['small'] = (Za @ Za.T / Za.shape[1], Zb @ Zb.T / Zb.shape[1], y, C)
    return _DATA['small']


def reference(y, Ks, C, diagonal, block=None):
    """Dense O(n^2)-per-pair reference: estimates [var, h2_k, h2], the exact Gaussian
    sandwich covariance of var, and (with block) delete-a-block jackknife SEs."""
    n = len(y)
    C1 = np.ones((n, 1)) if C is None else np.column_stack([np.ones(n), C])
    Q, _ = np.linalg.qr(C1)
    P = np.eye(n) - Q @ Q.T
    r = P @ y
    tests = [K if diagonal else K - np.diag(np.diag(K)) for K in Ks] + [np.eye(n)]
    models = list(Ks) + [np.eye(n)]
    Wq = [np.outer(r, r) * A for A in tests]
    WM = [[(P @ A @ P) * B for B in models] for A in tests]

    def solve(keep):
        sel = np.ix_(keep, keep)
        q = np.array([W[sel].sum() for W in Wq])
        M = np.array([[W[sel].sum() for W in row] for row in WM])
        th = np.linalg.solve(M, q)
        return np.concatenate([th, th[:-1] / th.sum(), [th[:-1].sum() / th.sum()]]), M

    est, M = solve(np.ones(n, bool))
    th = est[:len(Ks) + 1]
    V = sum(t * B for t, B in zip(th, models))
    Cq = np.array([[2 * np.trace(P @ A @ P @ V @ P @ B @ P @ V) for B in tests] for A in tests])
    Mi = np.linalg.inv(M)
    out = dict(est=est, cov=Mi @ Cq @ Mi.T)
    if block is not None:
        B = block.max() + 1
        jk = np.array([solve(block != b)[0] for b in range(B)])
        out['jk_se'] = np.sqrt((B - 1) / B * ((jk - jk.mean(0)) ** 2).sum(0))
    return out


def he_vector(r):
    K = len(r.components)
    return np.concatenate([r.var, r.pve[:K], [r.h2]])


def he_se_vector(r):
    K = len(r.components)
    return np.concatenate([r.var_se, r.pve_se[:K], [r.h2_se]])


def he_raw_se_vector(r):
    """he_se_vector from the plain delete-one-block values (before the cross-block pair
    correction), which the dense reference computes."""
    from falconer.he import _shares
    from falconer._he_core import jackknife_cov
    K = len(r.components)
    jk = r.jackknife_raw
    sd = lambda L: np.sqrt(np.diag(jackknife_cov(L)))
    return np.concatenate([sd(jk), sd(_shares(jk))[:K], [sd(_shares(jk))[K + 1]]])


# ---------------------------------------------------------------------------------------
def test_matches_dense_reference():
    """Estimates and jackknife SEs, both variants, with and without covariates, small row
    chunks; the blocks are contiguous in the input order."""
    Ka, Kb, y, C = small()
    n = len(y)
    block = np.arange(n) * 9 // n
    for diagonal in (False, True):
        for C_ in (None, C):
            r = he.fit([Ka, Kb], y, C_, grm_names=['a', 'b'], diagonal=diagonal, se='jackknife',
                       n_blocks=9, chunk_rows=17)
            ref = reference(y, [single(Ka), single(Kb)], C_, diagonal, block)
            what = 'diagonal=%s, covariates=%s' % (diagonal, C_ is not None)
            close(he_vector(r), ref['est'], 1e-5, what + ': estimates')
            close(he_raw_se_vector(r), ref['jk_se'], 1e-4, what + ': jackknife SEs')
            assert r.n_blocks == 9 and r.jackknife.shape == (9, 3) and r.diagonal is diagonal
            assert r.diagnostics['n_covariates'] == (1 if C_ is None else 3)
            close(r.pve.sum(), 1.0, 1e-12, 'shares sum to one')


def test_sandwich_matches_dense_reference():
    """cov(theta) = M^-1 cov(q) M^-T with cov(q_a, q_b) = 2 tr(P A_a P V P A_b P V); h2 SEs
    by the delta method."""
    Ka, Kb, y, C = small()
    for diagonal in (False, True):
        r = he.fit([Ka, Kb], y, C, grm_names=['a', 'b'], diagonal=diagonal, chunk_rows=23, n_probes=0)
        ref = reference(y, [single(Ka), single(Kb)], C, diagonal)
        close(he_vector(r), ref['est'], 1e-5, 'estimates')
        close(r.cov, ref['cov'], 1e-4, 'sandwich covariance', atol=1e-8)
        close(r.var_se, np.sqrt(np.diag(ref['cov'])), 1e-4, 'sandwich SEs')
        th = r.var
        tot = th.sum()
        g = np.array([1 / tot - th[0] / tot ** 2, -th[0] / tot ** 2, -th[0] / tot ** 2])
        close(r.pve_se[0], math.sqrt(g @ r.cov @ g), 1e-10, 'delta method for h2[a]')
        g = np.array([1 / tot - (th[0] + th[1]) / tot ** 2] * 2 + [-(th[0] + th[1]) / tot ** 2])
        close(r.h2_se, math.sqrt(g @ r.cov @ g), 1e-10, 'delta method for h2')
        assert r.se_method == 'sandwich' and r.n_blocks == 0 and r.jackknife is None
        assert r.se_probes == 0 and r.se_seed is None



def test_sandwich_from_probes():
    """n_probes=B estimates the traces of the sandwich from B random probes: unbiased for the
    exact covariance (mean over seeds within Monte Carlo error), reproducible from the recorded
    seed whatever the probe batches.  The default is 200 probes from the fixed seed 0, so
    repeated fits agree; n_probes=0 gives the exact traces."""
    Ka, Kb, y, C = small()
    for diagonal in (False, True):
        ex = he.fit([Ka, Kb], y, C, diagonal=diagonal, n_probes=0)
        assert ex.se_probes == 0 and ex.se_seed is None and 'exact sandwich' in ' '.join(ex.messages)
        covs = np.array([he.fit([Ka, Kb], y, C, diagonal=diagonal, n_probes=50, seed=s).cov
                         for s in range(100)])
        z = (covs.mean(axis=0) - ex.cov) / (covs.std(axis=0, ddof=1) / math.sqrt(len(covs)))
        assert np.max(np.abs(z)) < 4.5, z
        r = he.fit([Ka, Kb], y, C, diagonal=diagonal, n_probes=1000, seed=3)
        close(r.var_se, ex.var_se, 0.03, 'diagonal=%s: SEs from 1000 probes' % diagonal)
        close(r.var, ex.var, 1e-12, 'probes leave the estimates alone')
        assert r.se_method == 'sandwich' and r.se_probes == 1000 and r.se_seed == 3
    r = he.fit([Ka, Kb], y, C)                            # the default
    assert r.se_probes == 200 and r.se_seed == 0
    assert 'sandwich from 200 random probes (seed 0)' in ' '.join(r.messages)
    close(he.fit([Ka, Kb], y, C).cov, r.cov, 1e-12, 'repeated default fits, same covariance')
    close(he.fit([Ka, Kb], y, C, n_probes=200, seed=0).cov, r.cov, 1e-12, 'default = 200 probes, seed 0')
    assert he.fit([Ka, Kb], y, C, seed=5).se_seed == 5
    jk = he.fit([Ka, Kb], y, C, se='jackknife', n_blocks=9)
    assert jk.se_probes == 0 and jk.se_seed is None
    # The GRM products run in single precision and their rounding depends on the width of
    # the block (about 1e-7 relative), so batch invariance is checked against the scale of
    # the covariance; other probes (another seed) move it by orders of magnitude more.
    ref = he.fit([Ka, Kb], y, C, n_probes=7, seed=11).cov
    scale = np.max(np.abs(ref))
    other = he.fit([Ka, Kb], y, C, n_probes=7, seed=12).cov
    assert np.max(np.abs(other - ref)) > 1e-2 * scale, 'another seed should give other probes'
    saved = he._CHUNK_DOUBLES
    try:
        he._CHUNK_DOUBLES = 90                            # one probe per batch
        close(he.fit([Ka, Kb], y, C, n_probes=7, seed=11).cov, ref, 0.0,
              'probes do not depend on the batch size', atol=1e-6 * scale)
    finally:
        he._CHUNK_DOUBLES = saved
    for kw, msg in ((dict(n_probes=-1), 'non-negative integer'), (dict(n_probes=2.5), 'non-negative integer'),
                    (dict(n_probes=True), 'non-negative integer'), (dict(n_probes=None), 'non-negative integer'),
                    (dict(seed=None), 'seed must be an integer'), (dict(seed=1.5), 'seed must be an integer')):
        try:
            he.fit([Ka, Kb], y, C, **kw)
        except ValueError as e:
            assert msg in str(e), (kw, e)
        else:
            raise AssertionError('no error for %s' % kw)

def test_names_and_views():
    Ka, Kb, y, C = small()
    r = he.fit([Ka, Kb], y, C, grm_names=['snp', 'pedigree'])
    assert [e.name for e in r.table()] == ['var[snp]', 'var[pedigree]', 'var_e', 'h2[snp]', 'h2[pedigree]', 'h2']
    assert r.get('var', 'snp').estimate == r.var[0]
    assert r.get('var_e').se == r.var_se[2]
    assert r.get('h2', 'pedigree').estimate == r.pve[1]
    assert r.get('h2').estimate == r.h2
    d = r.to_dict()
    json.dumps(d)
    assert d['estimate.h2[snp]'] == r.pve[0] and 'individuals' not in d
    assert r.covariates == ['intercept', 'x1', 'x2']
    assert any('Haseman-Elston' in m for m in r.messages)
    lines = []
    he.fit([Ka], y, log=lines.append)
    assert lines and lines[0].startswith('Haseman-Elston')


def test_groups_stay_in_one_block():
    Ka, _, y, _ = small()
    n = len(y)
    rng = np.random.default_rng(0)
    groups = rng.permutation(np.repeat(np.arange(n // 3), 3))       # families of three, shuffled
    r = he.fit([Ka], y, se='jackknife', groups=groups, n_blocks=10)
    _, code = np.unique(groups, return_inverse=True)
    block = code * 10 // (n // 3)
    ref = reference(y, [single(Ka)], None, False, block)
    close(he_vector(r), ref['est'], 1e-5, 'estimates')
    close(he_raw_se_vector(r), ref['jk_se'], 1e-4, 'jackknife SEs over groups')
    close(r.individuals, np.arange(n), 0, 'individuals in input order')


def test_single_grm_is_classic_cross_product_regression():
    """One GRM, intercept only: var is the no-intercept regression of r_i r_j on K_ij over
    pairs i < j, up to the O(1/n) projection correction."""
    Ka, _, y, _ = small()
    r = he.fit([Ka], y)
    yc = y - y.mean()
    iu = np.triu_indices(len(y), 1)
    x, z = Ka[iu], np.outer(yc, yc)[iu]
    slope = (x @ z) / (x @ x)
    assert abs(r.var[0] - slope) < 0.1 * r.var_se[0], (r.var[0], slope)


def test_inputs_missing_values_and_validation():
    Ka, Kb, y, C = small()
    n = len(y)
    # a GRMSet (with normalisers) is the same as the arrays it holds
    G = greml.GRMSet.from_arrays([2.0 * Ka, 4.0 * Kb], wt=[2.0, 4.0], names=['a', 'b'], n_threads=1)
    r1 = he.fit(G, y, C)
    r2 = he.fit([Ka, Kb], y, C, grm_names=['a', 'b'])
    close(r1.var, r2.var, 1e-6, 'GRMSet with normalisers')
    assert r1.components == ['a', 'b']
    close(he.fit(Ka, y).var, he.fit([Ka], y).var, 0, 'one array')
    # dependent covariates are dropped
    r3 = he.fit([Ka, Kb], y, np.column_stack([C, C[:, 0] - C[:, 1]]), grm_names=['a', 'b'])
    close(r3.var, r2.var, 1e-8, 'dependent covariate')
    assert r3.diagnostics['n_covariates'] == 3
    # missing values: the same as the complete-case analysis
    y2 = y.copy()
    y2[[3, 50]] = np.nan
    C2 = C.copy()
    C2[7, 1] = np.nan
    keep = np.isfinite(y2) & np.isfinite(C2[:, 1])
    for se in ('sandwich', 'jackknife'):
        r = he.fit([Ka, Kb], y2, C2, se=se, n_blocks=12)
        rr = he.fit([Ka[np.ix_(keep, keep)], Kb[np.ix_(keep, keep)]], y[keep], C[keep], se=se, n_blocks=12)
        close(r.var, rr.var, 1e-12, 'missing values (%s)' % se)
        close(r.var_se, rr.var_se, 1e-10, 'missing values, SEs (%s)' % se)
        assert r.n == n - 3 and list(r.individuals) == list(np.flatnonzero(keep))
        assert 'individuals' in r.messages[0]
    for bad, what in (
            (lambda: he.fit([Ka], np.column_stack([y, y])), 'one phenotype'),
            (lambda: he.fit([Ka], y[:-1]), 'one value per individual'),
            (lambda: he.fit([Ka], y, se='ols'), "'sandwich' or 'jackknife'"),
            (lambda: he.fit([Ka], y, groups=np.arange(n)), 'jackknife'),
            (lambda: he.fit([Ka], y, se='jackknife', groups=np.zeros(n)), 'two jackknife units'),
            (lambda: he.fit([Ka, Kb], y, grm_names=['a']), 'name each GRM'),
            (lambda: he.fit([Ka, Kb], y, grm_names=['a', 'a']), 'distinct')):
        try:
            bad()
        except ValueError as e:
            assert what in str(e), (what, str(e))
        else:
            raise AssertionError('accepted: ' + what)


def test_indefinite_matrices():
    """Relatedness-disequilibrium-style cross term R + R' (indefinite) next to a GRM: the
    estimates match the dense reference and the sandwich is the exact formula."""
    rng = np.random.default_rng(31)
    n = 120
    Z = genotypes(rng, n, 400)
    K = Z @ Z.T / Z.shape[1]
    Zp = genotypes(rng, n, 400)
    R = Z @ Zp.T / Z.shape[1]
    X = R + R.T
    assert np.linalg.eigvalsh(X).min() < -0.1                       # indefinite
    y = phenotype(rng, [Z], [0.5], 0.5)
    for diagonal in (False, True):
        r = he.fit([K, X], y, grm_names=['snp', 'cross'], diagonal=diagonal, n_probes=0)
        ref = reference(y, [single(K), single(X)], None, diagonal, np.arange(n) * 8 // n)
        close(he_vector(r), ref['est'], 1e-5, 'indefinite: estimates')
        close(r.cov, ref['cov'], 1e-4, 'indefinite: sandwich', atol=1e-8)
        rj = he.fit([K, X], y, grm_names=['snp', 'cross'], diagonal=diagonal, se='jackknife', n_blocks=8)
        close(he_raw_se_vector(rj), ref['jk_se'], 1e-4, 'indefinite: jackknife')


def test_agrees_with_greml():
    """One GRM, n = 800: HE and REML agree within errors, and HE is the less efficient."""
    rng = np.random.default_rng(23)
    Z = genotypes(rng, 800, 1600)
    K = Z @ Z.T / Z.shape[1]
    C = rng.standard_normal((800, 2))
    y = phenotype(rng, [Z], [0.5], 0.5) + C @ [1.0, -0.5]
    G = greml.GRMSet.from_arrays([K], names=['snp'], n_threads=1)
    a = he.fit(G, y, C)
    b = greml.fit(G, y, C, solver='direct', n_threads=1)
    for i in range(2):
        assert abs(a.var[i] - b.var[i]) < 4 * a.var_se[i], (i, a.var[i], b.var[i], a.var_se[i])
    assert abs(a.h2 - b.h2[0]) < 4 * a.h2_se
    assert a.var_se[0] > b.var_se[0]
    assert a.get('h2', 'snp').estimate == a.h2                         # one GRM: h2[snp] = h2


def test_standard_errors_are_calibrated():
    """Over replicate phenotypes on one GRM (n = 500, m = 1000, h2 = 0.5): the mean sandwich
    SE matches the SD of the estimates; the jackknife over individuals is conservative
    (documented), never small.  The SD of 300 estimates is known to about 4%; 20% is five
    of its standard errors."""
    rng = np.random.default_rng(29)
    n, R = 500, 300
    Z = genotypes(rng, n, 1000)
    G = greml.GRMSet.from_arrays([Z @ Z.T / Z.shape[1]], names=['snp'], n_threads=1)
    est, se_sw, se_jk = [], [], []
    for _ in range(R):
        y = phenotype(rng, [Z], [0.5], 0.5)
        r = he.fit(G, y)
        est.append(r.var[0])
        se_sw.append(r.var_se[0])
        se_jk.append(he.fit(G, y, se='jackknife', n_blocks=50).var_se[0])
    est = np.array(est)
    sd = est.std(ddof=1)
    ratio_sw, ratio_jk = np.mean(se_sw) / sd, np.mean(se_jk) / sd
    print('    mean SE / SD of estimates: sandwich %.3f, jackknife %.3f; mean estimate %.4f (SD %.4f)'
          % (ratio_sw, ratio_jk, est.mean(), sd))
    assert abs(ratio_sw - 1.0) < 0.2, ratio_sw
    assert ratio_jk > 0.8, ratio_jk
    assert abs(est.mean() - 0.5) < 5 * sd / math.sqrt(R)


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        t0 = time.time()
        fn()
        print('%-50s ok  (%.1f s)' % (name, time.time() - t0))
    print('\n%d / %d passed' % (len(tests), len(tests)))


def test_jackknife_counts_cross_block_pairs_once():
    """Unrelated people with a GRM (pair-level noise dominates): over phenotypes the plain
    delete-one-block jackknife overstates the empirical SD (about 1.4 times); the corrected
    one (the default) is close to it."""
    rng = np.random.default_rng(3)
    n, m, T = 400, 1500, 40
    Z = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(float)
    Z = (Z - Z.mean(0)) / Z.std(0)
    G = Z @ Z.T / m
    out = [he.fit([G], Z @ rng.normal(0, np.sqrt(0.5 / m), m) + rng.normal(0, np.sqrt(0.5), n),
                  se='jackknife', groups=np.arange(n), n_blocks=50) for _ in range(T)]
    sd = np.array([r.var[:2] for r in out]).std(0, ddof=1)
    jk = np.mean([np.sqrt(np.diag(r.cov)[:2]) for r in out], 0) / sd
    raw = np.mean([np.sqrt(np.diag(r.cov_jackknife_raw)[:2]) for r in out], 0) / sd
    assert np.all(raw > 1.25), raw
    assert np.all(np.abs(jk - 1) < 0.2), jk
    r = out[0]
    jc = lambda L: (len(L) - 1) / len(L) * (L - L.mean(0)).T @ (L - L.mean(0))
    np.testing.assert_allclose(jc(r.jackknife), r.cov, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(jc(r.jackknife_raw), r.cov_jackknife_raw, rtol=1e-8, atol=1e-12)
