#!/usr/bin/env python3
"""falconer.pca: the kernel's products against a dense standardized matrix, the exact and
randomized methods against a dense eigendecomposition, the input forms, subsets of
individuals, and the record views.

    python3 tests/api/test_pca_api.py        (or: pytest tests/api)
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import geno, pca  # noqa: E402


def standardized(G, rows=None):
    """Dense reference: (x - 2p) / sqrt(2p(1-p)), missing 0, monomorphic (or heterozygous in
    every individual) 0; and m_poly."""
    X = (G if rows is None else G[rows]).astype(np.float64)
    X[~(X >= 0)] = np.nan
    p = np.nanmean(X, axis=0) / 2
    ok = (p > 0) & (p < 1) & (np.nansum((X - 2 * p) ** 2, axis=0) > 1e-8)
    Z = np.where(ok, (X - 2 * p) / np.sqrt(np.where(ok, 2 * p * (1 - p), 1.0)), 0.0)
    Z[np.isnan(Z)] = 0.0
    return Z, int(ok.sum())


def structured(n=600, m=1500, demes=4, fst=0.03, miss=0.01, seed=2):
    """Balding-Nichols demes (demes - 1 components stand out), a few missing calls, two
    monomorphic SNPs."""
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.05, 0.95, m)
    P = rng.beta(p0 * (1 - fst) / fst, (1 - p0) * (1 - fst) / fst, (demes, m))
    G = rng.binomial(2, P[rng.integers(0, demes, n)]).astype(np.int8)
    G[:, 3], G[:, 11] = 0, 2
    G[rng.random(G.shape) < miss] = -1
    return G


def reference(G, k, rows=None):
    Z, mp = standardized(G, rows)
    ev, U = np.linalg.eigh(Z @ Z.T / mp)
    return Z, mp, ev[::-1][:k], U[:, ::-1][:, :k], float(np.sum(ev))


def same_vectors(A, B, what, atol):
    """Columns equal up to sign (and the sign convention: largest |entry| positive in A)."""
    for j in range(A.shape[1]):
        i = np.argmax(np.abs(A[:, j]))
        assert A[i, j] > 0, '%s: sign convention, column %d' % (what, j)
        s = np.sign(A[:, j] @ B[:, j])
        d = np.max(np.abs(A[:, j] - s * B[:, j]))
        assert d < atol, '%s: column %d differs by %.3g' % (what, j, d)


def test_products_against_dense():
    rng = np.random.default_rng(3)
    for n, m in ((203, 517), (517, 203), (64, 64), (5, 9)):
        G = rng.binomial(2, rng.uniform(0.02, 0.98, m), (n, m)).astype(np.int8)
        G[:, 2] = 2
        G[rng.random((n, m)) < 0.02] = -1
        bed = geno.Bed.from_dosage(G)
        for rows in (None, rng.permutation(n)[:max(2, n // 2)], np.r_[np.arange(4), np.arange(3)]):
            Zr, mp = standardized(G, rows)
            for g in (bed, (bed.packed, n), G.astype(np.float64)):
                Z = pca.Standardized(g, individuals=rows, n_threads=2)
                assert Z.kernel == (not isinstance(g, np.ndarray))
                assert Z.pt is None
                assert Z.m_poly == mp and np.isclose(Z.trace, np.sum(Zr ** 2) / mp)
                for l in (1, 7, 16, 21):
                    U, V = rng.standard_normal((Z.n, l)), rng.standard_normal((m, l))
                    assert np.allclose(Z.rmatvec(U), Zr.T @ U, atol=1e-10)
                    assert np.allclose(Z.matvec(V), Zr @ V, atol=1e-10)
                    zzt, w_out = Z.z_zt_v(U, scale=1.0 / mp, return_zt_v=True)
                    assert np.allclose(w_out, Zr.T @ U, atol=1e-10)
                    assert np.allclose(zzt, (Zr @ (Zr.T @ U)) / mp, atol=1e-9)
                assert np.allclose(Z.matvec(V[:, 0]), Zr @ V[:, 0], atol=1e-10)
                assert np.allclose(Z.z_zt_v(U[:, 0]), Zr @ (Zr.T @ U[:, 0]), atol=1e-9)
                assert np.allclose(np.tril(Z.gram('n')), np.tril(Zr @ Zr.T), atol=1e-9)
                if Z.kernel:
                    assert np.allclose(np.tril(Z.gram('m')), np.tril(Zr.T @ Zr), atol=1e-9)
                assert np.allclose(Z.block(1, min(m, 40)), Zr[:, 1:min(m, 40)])


def test_exact_against_eigh():
    k = 5
    for n, m in ((300, 900), (700, 250)):              # Gram of the individuals, then of the SNPs
        G = structured(n, m)
        Zr, mp, ev, U, tr = reference(G, k)
        for g in (geno.Bed.from_dosage(G), G.astype(np.float64)):
            r = pca.pca(g, k, 'exact', n_threads=2)
            assert r.method == 'exact' and r.n == n and r.n_sites == mp
            assert np.allclose(r.values, ev, rtol=1e-12, atol=0)
            assert np.isclose(r.trace, tr, rtol=1e-12)
            same_vectors(r.vectors, U, 'exact vectors', 1e-9)
            L = Zr.T @ r.vectors / np.sqrt(r.values * mp)
            assert np.allclose(r.loadings, L, atol=1e-10)
            assert np.allclose(r.scores, r.vectors * np.sqrt(r.values))
            assert np.allclose(r.explained, r.values / r.trace)


def test_randomized_against_exact():
    G = structured(900, 2500, demes=5)
    bed = geno.Bed.from_dosage(G)
    ex = pca.pca(bed, 4, 'exact')
    r = pca.pca(bed, 4, 'randomized', tol=1e-8)
    d = r.diagnostics
    assert r.method == 'randomized' and d['converged'] and d['residual'] <= 1e-8
    assert d['passes'] == 2 * d['blocks'] + 2 and d['block'] == 8
    assert np.allclose(r.values, ex.values, rtol=1e-12, atol=0)
    same_vectors(r.vectors, ex.vectors, 'randomized vectors', 1e-7)
    assert np.allclose(r.loadings, ex.loadings, atol=1e-7)          # signs follow the vectors
    # same seed, same result; another seed agrees to the tolerance
    r2 = pca.pca(bed, 4, 'randomized', tol=1e-8)
    assert np.array_equal(r.vectors, r2.vectors)
    r3 = pca.pca(bed, 4, 'randomized', tol=1e-8, seed=5, block=16, n_threads=3)
    assert np.allclose(r3.values, ex.values, rtol=1e-12, atol=0)
    # the components beyond the structure (the bulk) converge too, more slowly
    r4 = pca.pca(bed, 8, 'randomized', tol=1e-6)
    assert r4.diagnostics['converged']
    assert np.allclose(r4.values, pca.pca(bed, 8, 'exact').values, rtol=1e-9, atol=0)
    # fewer SNPs than individuals: the Krylov basis is on the SNP side
    G2 = structured(800, 300, demes=3)
    e2, r5 = pca.pca(G2.astype(float), 3, 'exact'), pca.pca(geno.Bed.from_dosage(G2), 3, 'randomized', tol=1e-9)
    assert r5.diagnostics['side'] == 'm' and np.allclose(r5.values, e2.values, rtol=1e-12, atol=0)
    same_vectors(r5.vectors, e2.vectors, 'randomized, SNP side', 1e-7)


def test_individuals_and_fallback():
    G = structured(400, 800)
    bed = geno.Bed.from_dosage(G)
    rows = np.random.default_rng(1).permutation(400)[:250]
    a = pca.pca(bed, 3, 'exact', individuals=rows)
    b = pca.pca(G[rows].astype(float), 3, 'exact')
    assert np.array_equal(a.individuals, rows)
    assert np.allclose(a.values, b.values, rtol=1e-12) and np.allclose(a.vectors, b.vectors, atol=1e-10)
    mask = np.zeros(400, dtype=bool)
    mask[rows] = True
    c = pca.pca(bed, 3, 'randomized', individuals=mask, tol=1e-9)
    assert np.array_equal(c.individuals, np.sort(rows))
    assert np.allclose(c.values, a.values, rtol=1e-10)
    # packed genotypes without the C kernel: the NumPy path
    lib = pca._lib
    pca._lib = lambda: None
    try:
        Z = pca.Standardized(bed)
        assert not Z.kernel
        d = pca.pca(bed, 3, 'randomized', tol=1e-9)
        assert not d.diagnostics['kernel']
    finally:
        pca._lib = lib
    e = pca.pca(bed, 3, 'randomized', tol=1e-9)
    assert np.allclose(d.values, e.values, rtol=1e-10) and np.allclose(d.vectors, e.vectors, atol=1e-7)


def test_project():
    """Projecting the rows used reproduces their scores (missing calls included); a new row
    is standardized by the fit's frequencies; mid-parent dosages project to the parents' mean."""
    G = structured(300, 700)
    rows = np.arange(0, 300, 2)
    r = pca.pca(geno.Bed.from_dosage(G), 4, 'exact', individuals=rows)
    assert np.allclose(r.project(G[rows]), r.scores, atol=1e-9)
    _, mp = standardized(G, rows)
    X = G.astype(np.float64)
    X[X < 0] = np.nan
    new = X[1::2][:20]
    p = r.freq
    ok = (r.n_obs > 0) & (p > 0) & (p < 1)
    Zn = np.where(ok, (new - 2 * p) / np.sqrt(np.where(ok, 2 * p * (1 - p), 1.0)), 0.0)
    Zn[np.isnan(Zn)] = 0.0
    assert np.allclose(r.project(new), Zn @ r.loadings / np.sqrt(mp), atol=1e-9)
    a, b = np.where(np.isnan(X[1]), 2 * p, X[1]), np.where(np.isnan(X[3]), 2 * p, X[3])
    assert np.allclose(r.project((a + b) / 2), (r.project(a) + r.project(b)) / 2, atol=1e-9)
    assert r.project(X[5]).shape == (1, 4)
    # a negative value is a missing code by default (the fit mean); negative_missing=False
    # projects it as a dosage
    Xn = X[:3].astype(float).copy()
    Xn[:, 0] = -0.5
    Xm = X[:3].astype(float).copy()
    Xm[:, 0] = 2.0 * r.freq[0]
    assert np.allclose(r.project(Xn), r.project(Xm), atol=1e-12)
    Xz = X[:3].astype(float).copy()
    Xz[:, 0] = 0.0
    assert ok[0]
    lin = r.project(Xz, negative_missing=False) - r.project(Xn, negative_missing=False)
    want = 0.5 / np.sqrt(2 * p[0] * (1 - p[0])) * r.loadings[0] / np.sqrt(mp)
    assert np.allclose(lin, np.tile(want, (3, 1)), atol=1e-12)
    assert not np.allclose(r.project(Xn, negative_missing=False), r.project(Xm), atol=1e-9)
    try:
        r.project(X[:, :10])
    except ValueError:
        pass
    else:
        raise AssertionError('no error for the wrong number of SNPs')


def test_views_and_errors():
    G = structured(200, 400)
    r = pca.pca(G, 3, 'auto')
    assert r.method == 'exact' and r.k == 3
    names = [e.name for e in r.table()]
    assert names == ['eigenvalue[PC1]', 'explained[PC1]', 'eigenvalue[PC2]', 'explained[PC2]',
                     'eigenvalue[PC3]', 'explained[PC3]'], names
    assert np.isclose(r.get('explained', 'PC2').estimate, r.values[1] / r.trace)
    dct = r.to_dict()
    assert dct['method'] == 'exact' and 'vectors' not in dct and 'estimate.eigenvalue[PC1]' in dct
    f = r.frame(geno._placeholder_fam(200))
    assert list(f.columns) == ['FID', 'IID', 'PC1', 'PC2', 'PC3']
    assert np.allclose(r.frame(scores=True)['PC2'], r.scores[:, 1])
    bad = [dict(k=0), dict(k=201), dict(method='nope')]
    for kw in bad:
        try:
            pca.pca(G, **kw)
        except ValueError:
            continue
        raise AssertionError('no error for %s' % kw)
    try:
        pca.pca(np.zeros((10, 5)), 1)
    except ValueError:
        pass
    else:
        raise AssertionError('no error without polymorphic SNPs')


def test_fsg_pca_gtu_fused_missing():
    """Direct test of _pca.c fsg_pca_gtu fused missing-call accumulation (no 2x rescan)."""
    lib = pca._lib()
    if lib is None:
        return
    from falconer import build
    rng = np.random.default_rng(19)
    n, m = 95, 130
    G = rng.binomial(2, rng.uniform(0.1, 0.9, m), (n, m)).astype(np.int8)
    G[rng.random((n, m)) < 0.08] = -1
    bed = geno.Bed.from_dosage(G)
    bps = bed.packed.shape[1]
    for l in (8, 16, 24):
        U = np.zeros((4 * bps, l), dtype=np.float64)
        Um = np.zeros((4 * bps, l), dtype=np.float64)
        U[:n] = rng.standard_normal((n, l))
        Um[:n] = rng.standard_normal((n, l))
        nmiss = np.ascontiguousarray((G < 0).sum(axis=0), dtype=np.int64)
        out_G = np.empty((m, l), dtype=np.float64)
        out_M = np.empty((m, l), dtype=np.float64)
        lib.fsg_pca_gtu(build.ptr(bed.packed), bps, m, build.ptr(U), build.ptr(Um), l,
                        build.ptr(nmiss), build.ptr(out_G), build.ptr(out_M), 2)
        D_ref = np.where(G >= 0, G.astype(np.float64), 0.0)
        M_ref = (G < 0).astype(np.float64)
        assert np.allclose(out_G, D_ref.T @ U[:n], atol=1e-10)
        assert np.allclose(out_M, M_ref.T @ Um[:n], atol=1e-10)


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        t0 = time.time()
        fn()
        print('%-50s ok  (%.1f s)' % (name, time.time() - t0))
    print('\n%d / %d passed' % (len(tests), len(tests)))
