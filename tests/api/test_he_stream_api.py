#!/usr/bin/env python3
"""falconer.he.fit_streaming: randomized Haseman-Elston regression from genotypes, against
falconer.he.fit on the GRM built from the same genotypes.

    python3 tests/api/test_he_stream_api.py        (or: pytest tests/api)

The parts of the moment equations that are computed exactly (y'Ky, traces, diagonals,
covariate terms) must agree with he.fit to single precision (he.fit holds the GRM in single
precision); the probe traces must be unbiased; estimates must approach the exact ones as
probes are added.  Everything runs single-threaded on simulated genotypes."""
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import he, pca  # noqa: E402
from falconer.he_stream import _streaming_fit  # noqa: E402


def close(a, b, rtol, what, atol=0.0):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not np.allclose(a, b, rtol=rtol, atol=atol):
        raise AssertionError('%s: %s vs %s (max abs diff %.3g)' % (what, a, b, np.max(np.abs(a - b))))


def pack(G):
    """(n, m) dosages (NaN missing) -> (m, ceil(n/4)) .bed body counting A1 (2 -> 00)."""
    n, m = G.shape
    code = np.where(np.isnan(G), 1, np.where(G == 2, 0, np.where(G == 1, 2, 3))).astype(np.uint8)
    bps = (n + 3) // 4
    pad = np.full((m, 4 * bps), 3, np.uint8)
    pad[:, :n] = code.T
    return (pad[:, 0::4] | (pad[:, 1::4] << 2) | (pad[:, 2::4] << 4) | (pad[:, 3::4] << 6)).astype(np.uint8)


def grm(geno, keep=None):
    """The dense GRM Z Z' / m of pca.Standardized (the matrix fit_streaming works with)."""
    Z = pca.Standardized(geno, individuals=keep)
    D = Z.block(0, Z.m)
    return D @ D.T / Z.m_poly, D


_DATA = {}


def data():
    """n = 240 individuals, two SNP sets (600 and 400 sites) with 1% missing calls, two
    covariates and a phenotype with two missing values."""
    if 'd' not in _DATA:
        rng = np.random.default_rng(5)
        n = 240
        G = rng.binomial(2, rng.uniform(0.05, 0.5, 1000), (n, 1000)).astype(np.float64)
        G[rng.random(G.shape) < 0.01] = np.nan
        Ga, Gb = G[:, :600], G[:, 600:]
        C = rng.standard_normal((n, 2))
        Da = np.nan_to_num(Ga - np.nanmean(Ga, axis=0))
        Db = np.nan_to_num(Gb - np.nanmean(Gb, axis=0))
        y = Da @ rng.normal(0, 0.03, 600) + Db @ rng.normal(0, 0.02, 400) + rng.standard_normal(n) + C @ [0.5, -0.3]
        y[[3, 77]] = np.nan
        _DATA['d'] = ((pack(Ga), n), (pack(Gb), n), Ga, y, C)
    return _DATA['d']


# ---------------------------------------------------------------------------------------
def test_exact_parts_match_he_fit():
    """Every entry of the equations except the probe traces tr(P K_a P K_k) equals he.fit's
    (both variants, one and two components, with covariates, two individuals dropped)."""
    ga, gb, _, y, C = data()
    keep = np.flatnonzero(np.isfinite(y))
    Ka, _ = grm(ga, keep)
    Kb, _ = grm(gb, keep)
    for diagonal in (False, True):
        for genos, Ks in (([ga], [Ka]), ([ga, gb], [Ka, Kb])):
            K = len(Ks)
            Kfull = [np.zeros((len(y), len(y))) for _ in Ks]
            for Kf, Kk in zip(Kfull, Ks):
                Kf[np.ix_(keep, keep)] = Kk
            ex = he.fit(Kfull, np.where(np.isfinite(y), y, np.nan), C, diagonal=diagonal, se='jackknife')
            st = he.fit_streaming(genos, y, C, diagonal=diagonal, n_probes=8, n_blocks=7)
            what = 'diagonal=%s, K=%d' % (diagonal, K)
            assert st.n == ex.n == len(keep)
            close(st.q, ex.q, 1e-5, what + ': q', atol=1e-6 * abs(ex.q).max())
            close(st.M[:, K], ex.M[:, K], 1e-5, what + ': error column of M')
            close(st.M[K, :], ex.M[K, :], 1e-5, what + ': error row of M')
            if not diagonal:
                # M[a, k] = tr(P K_a P K_k) - sum_i d_a,i (P K_k P)_ii; the exact part is the
                # same in both, the probe trace differs by Monte Carlo noise only
                assert np.all(np.abs(st.M[:K, :K] - ex.M[:K, :K]) < 0.2 * np.abs(ex.M[:K, :K]).max())
            np.testing.assert_array_equal(st.individuals, keep)


def test_probe_traces_are_unbiased():
    """Over seeds the mean of the randomized M equals the exact M; its spread falls as
    1/sqrt(n_probes)."""
    ga, _, _, y, C = data()
    keep = np.flatnonzero(np.isfinite(y))
    Ka, _ = grm(ga, keep)
    ex = he.fit([Ka], y[keep], C[keep])
    sd = {}
    for B in (10, 40):
        M = np.array([he.fit_streaming(ga, y, C, n_probes=B, seed=s, se=None, n_blocks=3).M[0, 0]
                      for s in range(150)])
        sd[B] = M.std(ddof=1)
        assert abs(M.mean() - ex.M[0, 0]) < 4 * sd[B] / math.sqrt(len(M)), (B, M.mean(), ex.M[0, 0])
    assert 1.4 < sd[10] / sd[40] < 2.8, sd


def test_many_probes_approach_exact():
    ga, gb, _, y, C = data()
    keep = np.flatnonzero(np.isfinite(y))
    Ka, _ = grm(ga, keep)
    Kb, _ = grm(gb, keep)
    ex = he.fit([Ka, Kb], y[keep], C[keep])
    st = he.fit_streaming([ga, gb], y, C, n_probes=3000, seed=1, se=None, n_blocks=2)
    assert np.all(np.abs(st.var - ex.var) < 0.25 * ex.var_se), (st.var, ex.var, ex.var_se)
    assert st.se_method == 'none' and np.all(np.isnan(st.var_se)) and st.jackknife is None


def test_inputs_agree_and_jackknife_modes():
    """Packed and dense genotypes give the same fit; the stored and the recomputed jackknife
    are identical; a seed reproduces the fit, another seed changes it."""
    ga, _, Ga, y, C = data()
    r1 = he.fit_streaming(ga, y, C, n_probes=16, seed=3, n_blocks=9)
    r2 = he.fit_streaming(np.where(np.isnan(Ga), -9.0, Ga), y, C, n_probes=16, seed=3, n_blocks=9)
    r3 = he.fit_streaming(ga, y, C, n_probes=16, seed=3, n_blocks=9, max_memory_gb=0)
    r4 = he.fit_streaming(ga, y, C, n_probes=16, seed=4, n_blocks=9)
    close(r1.var, r2.var, 1e-12, 'packed vs dense')
    close(r1.jackknife, r2.jackknife, 1e-10, 'packed vs dense jackknife')
    np.testing.assert_array_equal(r1.jackknife, r3.jackknife)
    assert r1.diagnostics['jackknife_stored'] and not r3.diagnostics['jackknife_stored']
    assert not np.allclose(r1.var, r4.var)
    assert r1.n_probes == 16 and r1.seed == 3 and r1.n_blocks == 9 and r1.jackknife.shape == (9, 2)
    assert r1.se_method == 'jackknife' and r1.n_sites == [int(pca.Standardized(ga).m_poly)]
    assert np.all(np.isfinite(r1.var_se)) and np.all(r1.var_se > 0)
    close(r1.pve.sum(), 1.0, 1e-12, 'shares sum to one')


def test_jackknife_deletes_sites_from_the_test_matrices_only():
    """A deleted block of sites leaves the test matrices A_k (and r' A_k r) but not the model's
    K_k: y still carries the genetic variance of every site.  Each delete-one-block estimate
    solves the equations with A_k^(-b) built from the other blocks and the full K_k, with the
    fit's own probes; and the delete-one-block estimates average to the full estimate (the old
    both-sided deletion shrank V_g by (J - 1) / J)."""
    rng = np.random.default_rng(11)
    n, m, nb, B = 120, 240, 4, 12
    G = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(np.float64)
    edges = np.linspace(0, m, nb + 1).round().astype(int)
    ops = [[pca.Standardized(G[:, edges[b]:edges[b + 1]]) for b in range(nb)]]
    Zb = [o.block(0, o.m) for o in ops[0]]
    cb = np.array([float(o.polymorphic.sum()) for o in ops[0]])
    Kfull = sum(z @ z.T for z in Zb) / cb.sum()
    comps = [dict(terms=[(0, 0, 1.0)])]
    y = rng.standard_normal(n)
    X = np.column_stack([np.ones(n), rng.standard_normal(n)])
    Q, _ = np.linalg.qr(X)
    P = np.eye(n) - Q @ Q.T
    r = P @ y
    Zp = np.random.default_rng(5).integers(0, 2, size=(n, B)).astype(np.float64) * 2.0 - 1.0
    W = Zp - Q @ (Q.T @ Zp)
    for diagonal in (False, True):
        o = _streaming_fit(ops, comps, Q, y, diagonal=diagonal, n_probes=B, seed=5, jackknife=True)
        for b in range(nb):
            Kd = sum(z @ z.T for i, z in enumerate(Zb) if i != b) / (cb.sum() - cb[b])
            A = Kd if diagonal else Kd - np.diag(np.diag(Kd))
            # tr(P A P K) as in the fit: the probe estimate w' K^(-b) P K w / B, less the
            # diagonal part tr(D^(-b) P K P) exactly
            tkk = float(np.sum((Kd @ W) * (P @ Kfull @ W))) / B
            if not diagonal:
                tkk -= float(np.diag(Kd) @ np.diag(P @ Kfull @ P))
            Mb = np.array([[tkk, np.trace(P @ A @ P)],
                           [np.trace(P @ Kfull), n - Q.shape[1]]])
            qb = np.array([r @ A @ r, r @ r])
            close(o['jk'][b], np.linalg.solve(Mb, qb), 1e-9, 'delete-one-block estimate %d' % b)
    # the delete-one-block estimates are centered on the full estimate
    Gm = rng.binomial(2, 0.3, (1500, 2000)).astype(np.float64)
    Zs = (Gm - Gm.mean(0)) / Gm.std(0)
    ys = Zs @ (rng.standard_normal(2000) * math.sqrt(0.5 / 2000)) + rng.standard_normal(1500) * math.sqrt(0.5)
    res = he.fit_streaming(Gm, ys, None, n_blocks=20, n_probes=30, seed=0)
    ratio = res.jackknife.mean(axis=0) / res.var
    assert np.all(np.abs(ratio - 1.0) < 0.01), ratio


def test_cross_term_component():
    """The generic engine with an RDR-like cross matrix (Z_o Z_p' + Z_p Z_o') / m, whose trace
    is not n: exact parts equal dense references; the probe traces are unbiased."""
    rng = np.random.default_rng(9)
    n, m = 150, 300
    Go = rng.binomial(2, 0.3, (n, m)).astype(np.float64)
    Gp = np.clip(Go + rng.binomial(1, 0.3, (n, m)) - rng.binomial(1, 0.3, (n, m)), 0, 2).astype(np.float64)
    nb = 3
    edges = np.linspace(0, m, nb + 1).round().astype(int)
    ops = [[pca.Standardized(G[:, edges[b]:edges[b + 1]]) for b in range(nb)] for G in (Go, Gp)]
    Zo = np.hstack([o.block(0, o.m) for o in ops[0]])
    Zp = np.hstack([o.block(0, o.m) for o in ops[1]])
    poly = np.hstack([o.polymorphic & p.polymorphic for o, p in zip(*ops)])
    mm = float(poly.sum())
    Ks = [Zo @ Zo.T / mm, Zp @ Zp.T / mm, (Zo @ Zp.T + Zp @ Zo.T) / mm]
    assert abs(np.trace(Ks[2]) - n) > 0.05 * n                    # the trace is not n
    comps = [dict(terms=[(0, 0, 1.0)]), dict(terms=[(1, 1, 1.0)]), dict(terms=[(0, 1, 1.0), (1, 0, 1.0)])]
    y = rng.standard_normal(n)
    X = np.column_stack([np.ones(n), rng.standard_normal(n)])
    Q, _ = np.linalg.qr(X)
    P = np.eye(n) - Q @ Q.T
    r = P @ y
    for diagonal in (False, True):
        A = [K if diagonal else K - np.diag(np.diag(K)) for K in Ks] + [np.eye(n)]
        B_ = Ks + [np.eye(n)]
        Mx = np.array([[np.trace(P @ a @ P @ b) for b in B_] for a in A])
        qx = np.array([r @ a @ r for a in A])
        runs = [_streaming_fit(ops, comps, Q, y, diagonal=diagonal, n_probes=20, seed=s, jackknife=(s == 0))
                for s in range(120)]
        o = runs[0]
        close(o['q'], qx, 1e-10, 'cross: q', atol=1e-10)
        close(o['M'][:, 3], Mx[:, 3], 1e-10, 'cross: error column')
        close(o['M'][3, :], Mx[3, :], 1e-10, 'cross: error row')
        Ms = np.array([z['M'] for z in runs])
        sd = Ms.std(axis=0, ddof=1) / math.sqrt(len(runs))
        assert np.all(np.abs(Ms.mean(axis=0) - Mx) <= 4 * sd + 1e-9), (Ms.mean(axis=0) - Mx) / (sd + 1e-12)
        assert o['jk'].shape == (nb, 4) and np.all(np.isfinite(o['jk']))


def test_validation():
    ga, gb, Ga, y, C = data()
    for kw, msg in ((dict(se='bootstrap'), 'se must be'), (dict(n_probes=0), 'n_probes'),
                    (dict(n_blocks=1), 'n_blocks'), (dict(n_blocks=10 ** 6), 'n_blocks'),
                    (dict(grm_names=['a', 'b']), 'grm_names')):
        try:
            he.fit_streaming(ga, y, C, **kw)
        except ValueError as e:
            assert msg in str(e), (kw, e)
        else:
            raise AssertionError('no error for %s' % kw)
    for args, msg in (((ga, y[:-1], C), 'y must be'), (([ga, (gb[0], 239)], y, C), 'same individuals'),
                      ((ga, y, C[:-1]), 'X must have'), ((ga, y, None), None)):
        try:
            r = he.fit_streaming(*args, n_probes=4, n_blocks=2)
        except ValueError as e:
            assert msg is not None and msg in str(e), (msg, e)
        else:
            assert msg is None and r.covariates == ['intercept']
    r = he.fit_streaming([ga, gb], y, C, grm_names=['a', 'b'], covariate_names=['c1', 'c2'], n_probes=4, n_blocks=2)
    assert r.components == ['a', 'b'] and r.covariates == ['intercept', 'c1', 'c2']
    assert isinstance(r, he.HEResult) and r.get('h2', 'a').estimate == r.pve[0]
    d = r.to_dict()
    assert d['n_probes'] == 4 and d['seed'] == 0
    assert any('2 of 240' in s for s in r.messages) or any('238 of 240' in s for s in r.messages)


def test_sandwich_approaches_exact_sandwich():
    """se='sandwich': with many probes the randomized sandwich gives he.fit's exact-trace
    sandwich standard errors (both variants, two components, covariates); the Monte Carlo
    share of the variance is small and shrinks with the probes."""
    ga, gb, _, y, C = data()
    keep = np.flatnonzero(np.isfinite(y))
    Ks = [grm(ga, keep)[0], grm(gb, keep)[0]]
    Kfull = [np.zeros((len(y), len(y))) for _ in Ks]
    for Kf, Kk in zip(Kfull, Ks):
        Kf[np.ix_(keep, keep)] = Kk
    for diagonal in (False, True):
        ex = he.fit(Kfull, y, C, diagonal=diagonal, n_probes=0)
        st = he.fit_streaming([ga, gb], y, C, diagonal=diagonal, n_probes=3000, seed=2,
                              se='sandwich', n_blocks=4, se_probes=3000)
        what = 'diagonal=%s' % diagonal
        assert st.se_method == 'sandwich' and st.se_probes == 3000 and st.se_seed == 2, what
        assert st.jackknife is None and st.n_blocks == 0, what
        close(st.var_se, ex.var_se, 0.04, what + ': sandwich se')
        close(st.pve_se, ex.pve_se, 0.05, what + ': share se', atol=1e-4)
        mc = np.asarray(st.diagnostics['se_mc_share'])
        assert np.all(mc >= 0) and np.all(mc < 0.01), (what, mc)
        few = he.fit_streaming([ga, gb], y, C, diagonal=diagonal, n_probes=30, seed=2,
                               se='sandwich', n_blocks=4)
        assert np.all(np.asarray(few.diagnostics['se_mc_share']) > mc), what
        assert np.all(np.isfinite(few.var_se)) and few.se_probes == 20, what   # the default
        close(few.var_se, ex.var_se, 0.25, what + ': 30 probes, 20 for the sandwich')


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        t0 = time.time()
        fn()
        print('%-50s ok  (%.1f s)' % (name, time.time() - t0))
    print('\n%d / %d passed' % (len(tests), len(tests)))
