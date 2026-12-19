#!/usr/bin/env python3
"""falconer.he.fit_cross, fit_cross_streaming and merge_cross: Haseman-Elston regression of
several traits at once (genetic variances, covariances and correlations of every pair).

    python3 tests/api/test_he_cross_api.py        (or: pytest tests/api)

Checks (simulated data only):
  * one trait is he.fit (estimates and delete-one-block values; he.fit holds the GRM in single
    precision) and he.fit_streaming (to rounding, with the same probes); each trait of a
    multi-trait fit has its own he.fit estimates;
  * the equations of several traits with different samples, covariates and two GRMs agree with
    their explicit n x n form, for the full sample and every deleted block;
  * from genotypes: every term but the probe trace is exact, the probe trace is unbiased,
    column batches, single-precision storage and threads change nothing beyond rounding;
  * merge_cross recovers a joint fit from fits of trait subsets (streaming and dense);
  * equivalence with the PI's round-2 extension package (population_cross_covariance; not in
    this repository, see data/README_relreg_reference.md): golden values always, live when
    $FALCONER_SIBREG_REF_ROUND2 is set;
  * planted genetic covariances: unbiased estimates and jackknife SEs close to the SD over
    replicates (blocks of SNPs from genotypes; blocks of individuals from a dense GRM, which
    overstate it somewhat in unrelated samples, as for he.fit);
  * agreement with multi-trait REML (greml.fit) within sampling error;
  * the result API and input errors.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import _relreg_reference as ref_  # noqa: E402
from falconer import he, pca  # noqa: E402

ROUND = 2
_DATA = {}


def close(a, b, rtol, what, atol=0.0):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
        raise AssertionError('%s: max abs diff %.3g (shapes %s, %s)'
                             % (what, np.nanmax(np.abs(a - b)) if a.shape == b.shape else np.nan, a.shape, b.shape))


def pack(G):
    """(n, m) dosages (NaN missing) -> (m, ceil(n/4)) .bed body counting A1 (2 -> 00)."""
    n, m = G.shape
    code = np.where(np.isnan(G), 1, np.where(G == 2, 0, np.where(G == 1, 2, 3))).astype(np.uint8)
    bps = (n + 3) // 4
    pad = np.full((m, 4 * bps), 3, np.uint8)
    pad[:, :n] = code.T
    return (pad[:, 0::4] | (pad[:, 1::4] << 2) | (pad[:, 2::4] << 4) | (pad[:, 3::4] << 6)).astype(np.uint8)


def grm(geno, keep, n):
    """The (n, n) GRM Z Z' / m of pca.Standardized on the rows keep (zero elsewhere): the
    matrix fit_cross_streaming works with."""
    Z = pca.Standardized(geno, individuals=keep)
    D = Z.block(0, Z.m)
    K = np.zeros((n, n))
    K[np.ix_(keep, keep)] = D @ D.T / Z.m_poly
    return K


def data():
    """n = 300 individuals, two SNP sets (700 and 500 sites, 1% missing calls), two
    covariates and three traits, each with its own missing values (and three people with
    none)."""
    if 'd' not in _DATA:
        rng = np.random.default_rng(17)
        n = 300
        G = rng.binomial(2, rng.uniform(0.05, 0.5, 1200), (n, 1200)).astype(np.float64)
        G[rng.random(G.shape) < 0.01] = np.nan
        Ga, Gb = G[:, :700], G[:, 700:]
        Zs = np.nan_to_num((G - np.nanmean(G, axis=0)) / np.nanstd(G, axis=0))
        X = rng.standard_normal((n, 2))
        g = Zs @ rng.standard_normal((1200, 3)) @ np.array([[1, .5, 0], [0, 1, .4], [0, 0, 1]]) / np.sqrt(1200)
        Y = g + rng.standard_normal((n, 3)) + X @ [[0.3, 0.1, 0], [0, 0.2, 0.5]]
        Y[rng.random((n, 3)) < np.array([0.05, 0.15, 0.25])] = np.nan
        Y[:3] = np.nan
        keep = np.flatnonzero(np.isfinite(Y).any(axis=1))
        ga, gb = (pack(Ga), n), (pack(Gb), n)
        _DATA['d'] = dict(n=n, G=G, ga=ga, gb=gb, g=(pack(G), n), X=X, Y=Y, keep=keep,
                          Ka=grm(ga, keep, n), Kb=grm(gb, keep, n), K=grm((pack(G), n), keep, n))
    return _DATA['d']


# ---------------------------------------------------------------------------------------------
# one trait: the single-trait fits
# ---------------------------------------------------------------------------------------------

def test_one_trait_is_he_fit():
    """One trait: estimates and delete-one-block values of he.fit (se='jackknife'), both
    diagonals, two GRMs; every trait of a three-trait fit has its own he.fit estimates."""
    d = data()
    for diagonal in (False, True):
        for t in range(3):
            y = d['Y'][:, t]
            ex = he.fit([d['Ka'], d['Kb']], y, d['X'], diagonal=diagonal, se='jackknife', n_blocks=12)
            cr = he.fit_cross([d['Ka'], d['Kb']], y, d['X'], diagonal=diagonal, n_blocks=12)
            close(cr.var[0, 0], ex.var, 1e-5, 'var, trait %d' % t, atol=1e-7)
            close(cr.loo_var[:, 0, 0], ex.jackknife_raw, 1e-5, 'jackknife, trait %d' % t, atol=1e-7)
            close(cr.var_se[0, 0], np.sqrt(np.diag(ex.cov_jackknife_raw)), 1e-5, 'se, trait %d' % t, atol=1e-7)
        many = he.fit_cross([d['Ka'], d['Kb']], d['Y'], d['X'], diagonal=diagonal, n_blocks=12)
        for t in range(3):
            ex = he.fit([d['Ka'], d['Kb']], d['Y'][:, t], d['X'], diagonal=diagonal, se='jackknife', n_blocks=4)
            close(many.var[t, t], ex.var, 1e-5, 'var of trait %d in the joint fit' % t, atol=1e-7)


def test_streaming_jackknife_centered_on_the_full_estimate():
    """Two traits from genotypes: the SNP-block delete-one-block values of every variance and
    covariance average to the full estimate (deleting the block from the model side as well
    shrank them by (B - 1) / B)."""
    rng = np.random.default_rng(3)
    n, m = 1500, 2000
    G = rng.binomial(2, 0.3, (n, m)).astype(np.float64)
    Z = (G - G.mean(0)) / G.std(0)
    b1 = rng.standard_normal(m) * np.sqrt(0.5 / m)
    b2 = 0.6 * b1 + rng.standard_normal(m) * np.sqrt(0.32 / m)
    Y = np.column_stack([Z @ b1, Z @ b2]) + rng.standard_normal((n, 2)) * np.sqrt(0.5)
    r = he.fit_cross_streaming(G, Y, None, n_blocks=20, n_probes=30, seed=0)
    ratio = r.loo_var[..., 0].mean(axis=0) / r.var[..., 0]
    assert np.all(np.abs(ratio - 1.0) < 0.02), ratio


def test_one_trait_is_he_fit_streaming():
    """One trait from genotypes: he.fit_streaming's estimates and SNP-block jackknife, to
    rounding (same probes, same blocks)."""
    d = data()
    for diagonal in (False, True):
        y = d['Y'][:, 1]
        kw = dict(diagonal=diagonal, n_probes=12, seed=4, n_blocks=6)
        ex = he.fit_streaming([d['ga'], d['gb']], y, d['X'], **kw)
        cr = he.fit_cross_streaming([d['ga'], d['gb']], y, d['X'], **kw)
        close(cr.var[0, 0], ex.var, 1e-10, 'var', atol=1e-12)
        close(cr.loo_var[:, 0, 0], ex.jackknife, 1e-10, 'jackknife', atol=1e-12)
        assert cr.block_unit == 'sites' and cr.n_probes == 12 and cr.seed == 4


# ---------------------------------------------------------------------------------------------
# several traits: the equations
# ---------------------------------------------------------------------------------------------

def _explicit(Ks, Y, X, blocks, diagonal):
    """The estimator in its explicit n x n form: for traits a, b with projections P_a, P_b,
    M[a, l] = tr(P_a A_k P_b Dw K_l Dw), M[a, e] = sum_i w_i (P_a A_k P_b)_ii, q = (w r_a)' A_k
    (w r_b), for the full sample (w = 1) and each block deleted (w = 0 on the block)."""
    keep = np.flatnonzero(np.isfinite(Y).any(axis=1))
    Ks = [K[np.ix_(keep, keep)] for K in Ks]
    Y, X, blocks = Y[keep], np.column_stack([np.ones(len(keep)), X[keep]]), blocks[keep]
    n, T, K = len(keep), Y.shape[1], len(Ks)
    P, r = [], []
    for t in range(T):
        o = np.isfinite(Y[:, t])
        Q, _ = np.linalg.qr(X[o])
        U = np.zeros((n, Q.shape[1]))
        U[o] = Q
        Pt = np.diag(o * 1.0) - U @ U.T
        P.append(Pt)
        r.append(Pt @ np.where(o, Y[:, t], 0.0))
    A = [Kk if diagonal else Kk - np.diag(np.diag(Kk)) for Kk in Ks] + [np.eye(n)]

    def solve(w):
        out = np.zeros((T, T, K + 1))
        for a in range(T):
            for b in range(T):
                M, q = np.zeros((K + 1, K + 1)), np.zeros(K + 1)
                for i in range(K + 1):
                    PAP = P[a] @ A[i] @ P[b]
                    for l in range(K):
                        M[i, l] = np.sum(PAP * (w[:, None] * Ks[l] * w[None, :]))
                    M[i, K] = np.sum(w * np.diag(PAP))
                    q[i] = (w * r[a]) @ A[i] @ (w * r[b])
                out[a, b] = np.linalg.solve(M, q)
        return out

    labels = np.unique(blocks)
    return solve(np.ones(n)), np.array([solve((blocks != b) * 1.0) for b in labels])


def test_equations_match_explicit_form():
    """Three traits with different samples, covariates and two GRMs: estimates and every
    delete-one-block estimate equal the explicit n x n computation."""
    d = data()
    blocks = np.random.default_rng(3).integers(0, 5, d['n'])
    for diagonal in (False, True):
        th, loo = _explicit([d['Ka'], d['Kb']], d['Y'], d['X'], blocks, diagonal)
        cr = he.fit_cross([d['Ka'], d['Kb']], d['Y'], d['X'], diagonal=diagonal, blocks=blocks)
        scale = np.abs(th).max()
        close(cr.var, th, 1e-5, 'var (diagonal=%s)' % diagonal, atol=1e-6 * scale)
        close(cr.loo_var, loo, 1e-5, 'loo (diagonal=%s)' % diagonal, atol=1e-6 * scale)
        assert cr.M.shape[0] == 3 and list(cr.group) == [0, 1, 2]


def test_streaming_exact_parts():
    """From genotypes, every term of the equations but the probe trace tr(K_k P_a K_l P_b)
    equals the dense computation on the same GRMs (two components, three sample groups)."""
    d = data()
    for diagonal in (False, True):
        ex = he.fit_cross([d['Ka'], d['Kb']], d['Y'], d['X'], diagonal=diagonal)
        st = he.fit_cross_streaming([d['ga'], d['gb']], d['Y'], d['X'], diagonal=diagonal, n_probes=5,
                                    n_blocks=4)
        mask = np.ones(ex.M.shape, dtype=bool)
        mask[..., :2, :2] = False
        close(st.M[mask], ex.M[mask], 1e-6, 'exact terms of M', atol=1e-6 * np.abs(ex.M).max())
        close(st.q, ex.q, 1e-6, 'q', atol=1e-6 * np.abs(ex.q).max())
        assert np.array_equal(st.n, ex.n) and np.array_equal(st.n_pairs, ex.n_pairs)


def test_streaming_trace_unbiased():
    """The probe trace averages to the exact trace over seeds (all sample-group pairs, both
    components and their cross terms)."""
    d = data()
    ex = he.fit_cross([d['Ka'], d['Kb']], d['Y'], d['X'])
    R = 40
    Ms = np.array([he.fit_cross_streaming([d['ga'], d['gb']], d['Y'], d['X'], n_probes=4, seed=s,
                                          n_blocks=2).M[..., :2, :2] for s in range(R)])
    z = np.abs(Ms.mean(axis=0) - ex.M[..., :2, :2]) / (Ms.std(axis=0) / np.sqrt(R))
    assert z.max() < 4.5, z.max()


def test_batches_precision_threads():
    """Column batches, single-precision projections and threads change nothing beyond
    rounding; a budget too small for one sample group raises."""
    d = data()
    kw = dict(n_probes=6, seed=1, n_blocks=5)
    one = he.fit_cross_streaming(d['g'], d['Y'], d['X'], store_dtype=np.float64, **kw)
    assert one.diagnostics['n_batches'] == 1 and one.diagnostics['store_dtype'] == 'float64'
    need = one.diagnostics['memory_gb']
    for f in np.linspace(0.98, 0.4, 30):
        many = he.fit_cross_streaming(d['g'], d['Y'], d['X'], store_dtype=np.float64, max_memory_gb=need * f, **kw)
        if many.diagnostics['n_batches'] == 3:
            break
    assert many.diagnostics['n_batches'] == 3
    close(many.var, one.var, 1e-12, 'batched var', atol=1e-13)
    close(many.loo_var, one.loo_var, 1e-12, 'batched loo', atol=1e-13)
    single = he.fit_cross_streaming(d['g'], d['Y'], d['X'], store_dtype=np.float32, **kw)
    close(single.var, one.var, 1e-5, 'single precision', atol=1e-6)
    threads = he.fit_cross_streaming(d['g'], d['Y'], d['X'], n_threads=2, **kw)
    close(threads.var, one.var, 1e-10, 'two threads', atol=1e-12)
    try:
        he.fit_cross_streaming(d['g'], d['Y'], d['X'], max_memory_gb=need * 0.05, **kw)
    except ValueError as e:
        assert 'max_memory_gb' in str(e)
    else:
        raise AssertionError('a tiny budget must raise')


def test_merge_cross():
    """Fits of trait subsets on the same individuals merge into the joint fit (estimates,
    delete-one-block values, SEs); mismatched fits are refused; pairs in no fit are NaN."""
    d = data()
    Y, X = d['Y'], d['X']
    ind = np.isfinite(Y).any(axis=1)
    names = ['y1', 'y2', 'y3']
    kw = dict(n_probes=6, seed=3, n_blocks=5, individuals=ind)
    full = he.fit_cross_streaming(d['g'], Y, X, **kw)
    jobs = [he.fit_cross_streaming(d['g'], Y[:, c], X, traits=[names[i] for i in c], **kw)
            for c in ([0, 1], [1, 2], [2, 0])]
    mg = he.merge_cross(jobs)
    assert mg.traits == ['y1', 'y2', 'y3']
    close(mg.var, full.var, 1e-12, 'merged var', atol=1e-13)
    close(mg.loo_var, full.loo_var, 1e-12, 'merged loo', atol=1e-13)
    close(mg.rg_se, full.rg_se, 1e-10, 'merged rg se', atol=1e-12)
    close(mg.M[mg.group[:, None], mg.group[None, :]], full.M[full.group[:, None], full.group[None, :]], 1e-12,
          'merged M', atol=1e-12)
    part = he.merge_cross(jobs[:1] + jobs[2:])
    assert np.all(np.isnan(part.var[1, 2])) and '1 trait pairs were in no fit' in part.messages[-1]
    dense = [he.fit_cross([d['K']], Y[:, c], X, traits=[names[i] for i in c], individuals=ind, n_blocks=7)
             for c in ([0, 1], [0, 2], [1, 2])]
    joint = he.fit_cross([d['K']], Y, X, individuals=ind, n_blocks=7)
    close(he.merge_cross(dense).loo_var, joint.loo_var, 1e-12, 'dense merge', atol=1e-13)
    other = he.fit_cross_streaming(d['g'], Y[:, :2], X, traits=names[:2], n_probes=6, seed=3, n_blocks=5)
    for bad in ([jobs[0], other], [jobs[0], he.fit_cross_streaming(d['g'], Y[:, :2], X, traits=names[:2],
                                                                     n_probes=6, seed=4, n_blocks=5,
                                                                     individuals=ind)]):
        try:
            he.merge_cross(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('mismatched fits must be refused')


def test_sample_options():
    """sample='common' is the fit on the complete cases; a sample mask restricts every trait;
    individuals= adds people without traits and changes no estimate (dense)."""
    d = data()
    Y, X, K = d['Y'], d['X'], d['K']
    cc = np.isfinite(Y).all(axis=1)
    com = he.fit_cross([K], Y, X, sample='common')
    sub = he.fit_cross([K[np.ix_(cc, cc)]], Y[cc], X[cc])
    close(com.var, sub.var, 1e-10, "sample='common'", atol=1e-12)
    assert np.all(com.n == cc.sum()) and com.M.shape[0] == 1
    half = np.arange(d['n']) % 2 == 0
    msk = he.fit_cross([K], Y, X, sample=half)
    assert np.all(msk.n == (np.isfinite(Y) & half[:, None]).sum(axis=0))
    wide = he.fit_cross([K], Y, X, individuals=np.ones(d['n'], dtype=bool))
    base = he.fit_cross([K], Y, X)
    close(wide.var, base.var, 1e-10, 'individuals= without traits', atol=1e-12)
    assert len(wide.individuals) == d['n'] and len(base.individuals) == len(d['keep'])


def test_regression_through_origin_form():
    """Without covariates or intercept, diagonal=False: the genetic covariance of a pair is
    sum_{i != j} y_a,i K_ij y_b,j / sum_{i != j} K_ij^2 over the people with a (i) and b (j)."""
    d = data()
    K = d['K']
    Y = d['Y']
    cr = he.fit_cross([K], Y, None, add_intercept=False)
    K0 = K - np.diag(np.diag(K))
    Y0, O = np.nan_to_num(Y), np.isfinite(Y) * 1.0
    close(cr.var[..., 0], (Y0.T @ K0 @ Y0) / (O.T @ (K0 ** 2) @ O), 1e-5, 'ratio form', atol=1e-8)


# ---------------------------------------------------------------------------------------------
# equivalence with the round-2 package: CASES = {package function: (ours, ref)}
# ---------------------------------------------------------------------------------------------

def _package_inputs():
    """700 people, a random relatedness matrix and three standardized traits with about 20%
    missing values each; 25 random blocks of people (as the package draws them, seed 4)."""
    if 'pkg' not in _DATA:
        rng = np.random.default_rng(11)
        n, m = 700, 900
        Z = rng.standard_normal((n, m))
        K = Z @ Z.T / m
        Y = rng.standard_normal((n, 3))
        Y[rng.random((n, 3)) < 0.2] = np.nan
        _DATA['pkg'] = dict(K=K, Y=Y, n_blocks=25, seed=4,
                            blocks=np.random.default_rng(4).permutation(n) % 25)
    return _DATA['pkg']


def ours_population_cross_covariance():
    p = _package_inputs()
    r = he.fit_cross([p['K']], p['Y'], None, add_intercept=False, blocks=p['blocks'])
    return dict(estimate=r.var[..., 0], se=r.var_se[..., 0], loo=r.loo_var[..., 0], people=r.n,
                r_within=r.q[..., -1] / r.n_pairs)


def ref_population_cross_covariance(pkg):
    p = _package_inputs()
    out = pkg.RR.population_cross_covariance(p['K'], p['Y'], n_blocks=p['n_blocks'], seed=p['seed'])
    return {k: out[k] for k in ('estimate', 'se', 'loo', 'people', 'r_within')}


CASES = {name[len('ours_'):]: (fn, globals()['ref_' + name[len('ours_'):]])
         for name, fn in list(globals().items()) if name.startswith('ours_')}
# the package computes in single precision
ref_.make_tests(globals(), CASES, round=ROUND, tolerances={c: (1e-5, 1e-7) for c in CASES})


# ---------------------------------------------------------------------------------------------
# planted genetic covariances, and REML
# ---------------------------------------------------------------------------------------------

def _replicates(R, n=500, m=1500, seed=8):
    """R phenotype replicates of two traits on fixed genotypes (new SNP effects and errors
    each time): V_g = [[.5, .27], [.27, .4]], V_e = [[.5, .2], [.2, .6]], 10% and 30% missing,
    two covariates.  Yields (Y, truth)."""
    rng = np.random.default_rng(seed)
    G = rng.binomial(2, rng.uniform(0.05, 0.5, m), (n, m)).astype(np.float64)
    Z = (G - G.mean(axis=0)) / G.std(axis=0)
    X = rng.standard_normal((n, 2))
    Vg = np.array([[0.5, 0.27], [0.27, 0.4]])
    Ve = np.array([[0.5, 0.2], [0.2, 0.6]])
    Lg, Le = np.linalg.cholesky(Vg), np.linalg.cholesky(Ve)
    miss = rng.random((n, 2)) < np.array([0.1, 0.3])
    reps = []
    for _ in range(R):
        Y = Z @ (rng.standard_normal((m, 2)) @ Lg.T) / np.sqrt(m) + rng.standard_normal((n, 2)) @ Le.T
        Y += X @ [[0.2, 0.1], [0.0, 0.3]]
        Y[miss] = np.nan
        reps.append(Y)
    truth = np.array([Vg[0, 0], Vg[1, 1], Vg[0, 1], Ve[0, 1]])
    return G, Z @ Z.T / m, X, reps, truth


def _pick(r):
    return np.r_[r.var[0, 0, 0], r.var[1, 1, 0], r.var[0, 1, 0], r.var[0, 1, 1]], \
        np.r_[r.var_se[0, 0, 0], r.var_se[1, 1, 0], r.var_se[0, 1, 0], r.var_se[0, 1, 1]]


def test_planted_covariances():
    """Over 60 replicates: unbiased genetic variances and covariance and error covariance;
    from genotypes, SNP-block jackknife SEs within about 25% of the SD of the estimates; from
    the dense GRM, individual-block SEs at least that SD and at most about 1.7 times it."""
    G, K, X, reps, truth = _replicates(60)
    g = (pack(G), G.shape[0])
    for kind in ('streaming', 'dense'):
        est, se = [], []
        for i, Y in enumerate(reps):
            if kind == 'streaming':
                r = he.fit_cross_streaming(g, Y, X, n_probes=10, seed=i, n_blocks=40)
            else:
                r = he.fit_cross([K], Y, X, n_blocks=40)
            e, s = _pick(r)
            est.append(e)
            se.append(s)
        est, se = np.array(est), np.array(se)
        sd = est.std(axis=0, ddof=1)
        z = (est.mean(axis=0) - truth) / (sd / np.sqrt(len(reps)))
        assert np.all(np.abs(z) < 3.5), (kind, z)
        ratio = se.mean(axis=0) / sd
        lo, hi = (0.75, 1.3) if kind == 'streaming' else (0.9, 1.7)
        assert np.all((ratio > lo) & (ratio < hi)), (kind, ratio)


def test_agrees_with_greml():
    """Two traits with different samples: genetic and error (co)variances within sampling
    error of multi-trait REML on the same GRM."""
    from falconer import greml
    G, K, X, reps, truth = _replicates(1, n=800, m=2000, seed=21)
    Y = reps[0]
    g = greml.fit([K], Y, X, traits=['a', 'b'])
    h = he.fit_cross([K], Y, X, traits=['a', 'b'], n_blocks=40)
    for param, lab, ts in (('var', '1', ('a',)), ('var', '1', ('b',)), ('cov', '1', ('a', 'b')),
                           ('var_e', None, ('a',)), ('cov_e', None, ('a', 'b'))):
        ge = g.get(param, lab, ts)
        he_ = h.get(param, None if lab is None else 'grm1', ts)
        assert abs(he_.estimate - ge.estimate) < 3 * he_.se, (param, ts, he_.estimate, ge.estimate, he_.se)


# ---------------------------------------------------------------------------------------------
# result API and input errors
# ---------------------------------------------------------------------------------------------

def test_result_api():
    """Symmetric arrays, NaN correlations on the diagonal, derived quantities, table/get/loo,
    jackknife_cov and to_dict."""
    d = data()
    r = he.fit_cross([d['Ka'], d['Kb']], d['Y'], d['X'], traits=['a', 'b', 'c'], grm_names=['A', 'B'], n_blocks=10)
    for arr in (r.var, r.var_se, r.cov_g, r.rg_se):
        assert np.array_equal(arr, np.swapaxes(arr, 0, 1), equal_nan=True)
    assert np.all(np.isnan(r.rg[[0, 1, 2], [0, 1, 2]]))
    close(r.cov_g, r.var[..., :2].sum(axis=-1), 1e-14, 'cov_g')
    close(r.rg[0, 1, 3], r.cov_g[0, 1] / np.sqrt(r.cov_g[0, 0] * r.cov_g[1, 1]), 1e-12, 'rg_g')
    close(r.h2, r.pve[:, :2].sum(axis=1), 1e-12, 'h2')
    e = r.get('rg_g', None, ('a', 'b'))
    close(e.estimate, r.rg[0, 1, 3], 1e-14, 'get')
    close(e.se, r.rg_se[0, 1, 3], 1e-14, 'get se')
    keys = [('rg_g', None, ('a', 'b')), ('h2', None, ('c',)), ('cov', 'B', ('b', 'c'))]
    C = r.jackknife_cov(keys)
    close(np.sqrt(np.diag(C)), [r.rg_se[0, 1, 3], r.h2_se[2], r.var_se[1, 2, 1]], 1e-10, 'jackknife_cov')
    close(r.loo(('rg_g', None, ('b', 'a'))), r.loo('rg_g(a,b)'), 1e-14, 'loo by name or key')
    dd = r.to_dict()
    assert 'loo_var' not in dd and 'M' not in dd
    names = [x.name for x in r.table()]
    assert len(names) == len(set(names)) == 3 * 3 + 3 * 4 + 3 * 3 + 3 * 4


def test_validation():
    d = data()
    Y, X, K = d['Y'], d['X'], d['K']
    bad = [
        lambda: he.fit_cross([K], Y[:-1], X),
        lambda: he.fit_cross([K], Y, X, traits=['a', 'a', 'b']),
        lambda: he.fit_cross([K], Y, X, sample='everyone'),
        lambda: he.fit_cross([K], Y, X, individuals=np.ones(d['n'])),
        lambda: he.fit_cross([K], Y, X, blocks=np.zeros(d['n'])),
        lambda: he.fit_cross_streaming(d['g'], Y, X, n_blocks=1),
        lambda: he.fit_cross_streaming(d['g'], Y, X, n_probes=0),
        lambda: he.fit_cross_streaming([d['ga'], (d['gb'][0][:, :10], 40)], Y, X),
        lambda: he.merge_cross([]),
    ]
    for i, f in enumerate(bad):
        try:
            f()
        except ValueError:
            continue
        raise AssertionError('case %d must raise ValueError' % i)


if __name__ == '__main__':
    ref_.run_as_script(globals())
