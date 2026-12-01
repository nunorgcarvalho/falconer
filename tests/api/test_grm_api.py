#!/usr/bin/env python3
"""falconer.grm: every option against an explicit dense computation, the genotype input forms
and the NumPy fallback against the kernel, the files against the GRM readers of falconer
greml, and the result as input to greml.fit / he.fit.

    python3 tests/api/test_grm_api.py        (or: pytest tests/api)
"""
import os
import sys
import tempfile
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import geno, grm  # noqa: E402
from falconer._tools import import_tool  # noqa: E402

TOL = 2e-6                      # float32 GRMs with diagonals near 1


_DATA = {}


def data():
    """150 individuals, 400 SNPs on three chromosomes; a few missing calls, one SNP
    monomorphic, one with every call missing but one, a few related pairs."""
    if not _DATA:
        rng = np.random.default_rng(11)
        n, m = 150, 400
        f = rng.uniform(0.02, 0.5, m)
        G = rng.binomial(2, f, (n, m)).astype(np.float64)
        G[100:120] = G[80:100]                          # duplicates: related pairs
        G[rng.random((n, m)) < 0.02] = np.nan
        G[:, 7] = 0.0
        G[:, 9] = np.nan
        G[0, 9] = 2.0
        chrom = np.repeat(['1', '2', '5'], [150, 150, 100])
        _DATA.update(G=G, chrom=chrom, bed=geno.Bed.from_dosage(G))
    return _DATA


def dense(S, k=0):
    """GRM k of a GRMSet as a dense (n, n) double matrix (normalized)."""
    n = S.n
    A = np.zeros((n, n))
    g = S.G[k].astype(np.float64)
    o = 0
    for j in range(n):
        A[j:, j] = g[o:o + n - j]
        o += n - j
    return (A + np.tril(A, -1).T) / S.wt[k]


def reference(G, alpha=-1.0, pairwise=False, snps=None, rows=None, freq=None):
    """K and the number of SNPs, computed directly."""
    X = G if rows is None else G[rows]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)               # a SNP with no call
        p = np.nanmean(X, axis=0) / 2 if freq is None else np.asarray(freq, dtype=np.float64)
    sel = np.ones(G.shape[1], dtype=bool) if snps is None else np.asarray(snps, dtype=bool)
    v = 2 * p * (1 - p)
    sel &= np.isfinite(v) & (v > 0)
    X, p, v = X[:, sel], p[sel], v[sel]
    miss = np.isnan(X)
    Z = np.where(miss, 0.0, (X - 2 * p) * v ** (alpha / 2))
    w = v ** (1 + alpha)
    S = Z @ Z.T
    if pairwise:
        O = (~miss) * np.sqrt(w)
        return S / (O @ O.T), int(sel.sum())
    return S / w.sum(), int(sel.sum())


def close(A, B, what, tol=TOL):
    d = np.max(np.abs(A - B))
    if not d < tol:
        raise AssertionError('%s: max abs diff %.3g' % (what, d))


def test_inputs_and_options():
    d = data()
    G, bed = d['G'], d['bed']
    for inp, nm in ((G, 'dense'), (bed, 'Bed'), ((bed.packed, bed.n), 'packed')):
        for alpha in (-1.0, 0.0, -0.5):
            for missing in ('mean', 'pairwise'):
                S = grm.build(inp, alpha=alpha, missing=missing)
                R, m = reference(G, alpha, missing == 'pairwise')
                close(dense(S), R, '%s alpha=%g %s' % (nm, alpha, missing))
                assert S.n_snps[0] == m == 398 and S.K == 1 and S.names == ['grm']
                if alpha == -1.0:
                    assert S.wt[0] == m
    S = grm.build(bed, double=True, block_snps=37)
    close(dense(S), reference(G)[0], 'double, odd blocks')


def test_classes_rows_freq():
    d = data()
    G, bed = d['G'], d['bed']
    rng = np.random.default_rng(2)
    lab = rng.choice(['a', 'b', 'c', ''], G.shape[1])
    S = grm.build(bed, classes=lab, class_names=['c', 'a', 'b'], missing='pairwise')
    assert S.names == ['c', 'a', 'b']
    for k, c in enumerate(S.names):
        R, m = reference(G, pairwise=True, snps=lab == c)
        close(dense(S, k), R, 'class %s' % c)
        assert S.n_snps[k] == m
    masks = {'x': lab == 'a', 'y': lab == 'b'}
    S2 = grm.build(G, classes=masks)
    close(dense(S2, 1), reference(G, snps=lab == 'b')[0], 'dict of masks')
    S3 = grm.build(G, classes=lab == 'a')
    close(dense(S3), reference(G, snps=lab == 'a')[0], 'boolean mask')
    # the classes, weighted by their SNP counts, add up to the GRM of their union
    S4 = grm.build(G, classes=np.where(lab == '', 'a', lab))
    tot = sum(S4.wt[k] * dense(S4, k) for k in range(S4.K)) / S4.wt.sum()
    close(tot, dense(grm.build(G)), 'aggregation')
    rows = rng.permutation(G.shape[0])[:90]
    S5 = grm.build(bed, rows=rows, missing='pairwise')
    close(dense(S5), reference(G, pairwise=True, rows=rows)[0], 'rows')
    assert np.array_equal(S5.individuals, rows) and S5.ids == [str(i) for i in rows]
    fr = rng.uniform(0.1, 0.9, G.shape[1])
    S6 = grm.build(bed, freq=fr, rows=rows)
    close(dense(S6), reference(G, rows=rows, freq=fr)[0], 'external freq')
    try:
        grm.build(G, classes={'x': lab == 'a', 'y': (lab == 'a') | (lab == 'b')})
    except ValueError:
        pass
    else:
        raise AssertionError('overlapping classes accepted')


def test_loco():
    d = data()
    G, chrom, bed = d['G'], d['chrom'], d['bed']
    lab = np.where(np.arange(G.shape[1]) % 3 == 0, 'u', 'v')
    L = grm.build(bed, classes=lab, loco=True, chrom=chrom, missing='pairwise')
    assert list(L) == ['1', '2', '5']
    for c, S in L.items():
        for k, nm in enumerate(S.names):
            R, m = reference(G, pairwise=True, snps=(lab == nm) & (chrom != c))
            close(dense(S, k), R, 'loco %s %s' % (c, nm))
            assert S.n_snps[k] == m
    bim = geno._placeholder_bim(G.shape[1])
    bim['CHR'] = chrom
    L2 = grm.build(geno.Bed.from_dosage(G, bim=bim), loco=True)       # chromosomes from the .bim
    close(dense(L2['2']), reference(G, snps=chrom != '2')[0], 'loco from bim')
    try:
        grm.build(G, loco=True)
    except ValueError:
        pass
    else:
        raise AssertionError('loco without chromosomes accepted')


def test_fallback_matches_kernel():
    d = data()
    lib = grm._lib
    try:
        grm._lib = lambda: None
        L0 = grm.build(d['bed'], loco=True, chrom=d['chrom'], missing='pairwise', block_snps=50)
    finally:
        grm._lib = lib
    L1 = grm.build(d['bed'], loco=True, chrom=d['chrom'], missing='pairwise', block_snps=50)
    for c in L0:
        close(dense(L0[c]), dense(L1[c]), 'NumPy path, loco %s' % c, tol=1e-6)


def test_files():
    d = data()
    GRMSet = import_tool('fastgreml', 'grm').GRMSet
    lab = np.where(np.arange(d['G'].shape[1]) % 2 == 0, 'even', 'odd')
    S = grm.build(d['bed'], classes=lab, missing='pairwise')
    ids = ['i%d' % i for i in range(S.n)]
    with tempfile.TemporaryDirectory() as tmp:
        for fmt in ('gcta', 'mph'):
            pf = grm.write(S, os.path.join(tmp, fmt), format=fmt, fid=['f%d' % i for i in range(S.n)], iid=ids)
            assert pf == [os.path.join(tmp, fmt + '.even'), os.path.join(tmp, fmt + '.odd')]
            R = GRMSet(pf, ids[::-1], 1, log=lambda *a: None)          # read back, reordered
            for k in range(2):
                close(dense(R, k)[::-1, ::-1], dense(S, k), '%s round trip' % fmt)
            if fmt == 'mph':
                assert np.array_equal(R.wt, S.wt) and R.wt_given
            else:
                N = np.fromfile(pf[0] + '.grm.N.bin', dtype=np.float32)
                X = d['G'][:, lab == 'even']
                p = np.nanmean(X, axis=0)
                O = (~np.isnan(X[:, (p > 0) & (p < 2)])).astype(np.float64)
                assert np.array_equal(N, (O @ O.T)[np.tril_indices(S.n)].astype(np.float32))   # GCTA's row order
                with open(pf[0] + '.grm.id') as f:
                    assert f.readline().split() == ['f0', 'i0']
        assert not [x for x in os.listdir(tmp) if '.tmp.' in x]


def test_fit_on_result():
    from falconer import greml, he
    rng = np.random.default_rng(4)
    n, m = 400, 1500
    G = rng.binomial(2, rng.uniform(0.05, 0.5, m), (n, m)).astype(np.float64)
    Z = (G - G.mean(0)) / G.std(0)
    y = Z @ rng.normal(0, np.sqrt(0.5 / m), m) + rng.normal(0, np.sqrt(0.5), n)
    S = grm.build(G, classes=np.arange(m) % 2)
    r = greml.fit(S, y, solver='direct')
    assert np.isfinite(r.get('h2').estimate) and np.isfinite(r.get('enrichment', '1').estimate)
    h = he.fit(S, y)
    assert np.isfinite(h.get('h2').estimate)


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        t0 = time.time()
        fn()
        print('%-50s ok  (%.1f s)' % (name, time.time() - t0))
    print('\n%d / %d passed' % (len(tests), len(tests)))
