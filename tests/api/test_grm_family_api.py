#!/usr/bin/env python3
"""falconer.grm.rdr and falconer.grm.dgrm against explicit dense computations: RDR's three
matrices for every way of giving the parents (row indices, aligned packed or dense genotypes,
imputed dosages, parental sums), with missing calls; the DGRM (between-chromosome and
genome-wide) against the construction of the authors' makeDGRM (S S - sum_c S_c S_c) for
every strategy, with few and with many chromosomes; and both as input to greml.fit / he.fit.

    python3 tests/api/test_grm_family_api.py        (or: pytest tests/api)
"""
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import geno, grm  # noqa: E402

TOL = 2e-6


def dense(S, k=0):
    n = S.n
    A = np.zeros((n, n))
    g = S.G[k].astype(np.float64)
    o = 0
    for j in range(n):
        A[j:, j] = g[o:o + n - j]
        o += n - j
    return (A + np.tril(A, -1).T) / S.wt[k]


def close(A, B, what, tol=TOL):
    d = np.max(np.abs(A - B))
    if not d < tol:
        raise AssertionError('%s: max abs diff %.3g' % (what, d))


_FAM = {}


def families():
    """60 founder couples, 3 children each, 500 SNPs; 1% missing calls in everyone."""
    if not _FAM:
        rng = np.random.default_rng(21)
        c, k, m = 60, 3, 500
        P = rng.binomial(2, rng.uniform(0.05, 0.95, m), (2 * c, m)).astype(np.float64)
        mo = np.repeat(np.arange(c), k)
        fa = mo + c
        C = (rng.binomial(1, P[mo] / 2) + rng.binomial(1, P[fa] / 2)).astype(np.float64)
        Pm = P.copy()
        Pm[rng.random(P.shape) < 0.01] = np.nan
        C[rng.random(C.shape) < 0.01] = np.nan
        _FAM.update(P=Pm, C=C, mo=mo, fa=fa)
    return _FAM


def rdr_reference(C, Xm, Xf=None, freq=None):
    """R_oo, R_pp, R_op with a missing parental call counted as 2 p_par (Xf None: Xm is the
    parental sum, missing counted as 4 p_par)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        po = np.nanmean(C, axis=0) / 2
        if Xf is None:
            pp = np.nanmean(Xm, axis=0) / 4
        else:
            pp = (np.nansum(Xm, 0) + np.nansum(Xf, 0)) / (2 * ((~np.isnan(Xm)).sum(0) + (~np.isnan(Xf)).sum(0)))
    if freq is not None:
        po = pp = freq
    u = (po > 0) & (po < 1) & (pp > 0) & (pp < 1)
    M = u.sum()
    so, sp = 1 / np.sqrt(2 * po[u] * (1 - po[u])), 1 / np.sqrt(2 * pp[u] * (1 - pp[u]))
    Zo = np.nan_to_num((C[:, u] - 2 * po[u]) * so)
    if Xf is None:
        Zp = np.nan_to_num((Xm[:, u] - 4 * pp[u]) * sp)
    else:
        Zp = np.nan_to_num((Xm[:, u] - 2 * pp[u]) * sp) + np.nan_to_num((Xf[:, u] - 2 * pp[u]) * sp)
    return [Zo @ Zo.T / M, Zp @ Zp.T / (2 * M), (Zo @ Zp.T + Zp @ Zo.T) / (2 * M)], M


def check_rdr(S, R, M, what):
    assert S.names == ['o', 'p', 'op'] and list(S.n_snps) == [M] * 3 and not S.wt_given
    for k in range(3):
        # the cross term (k = 2) is built by an identity with single-precision rounding amplified
        # by the subtraction: tolerance on the matrix's scale (max abs entry), not elementwise
        tol = TOL * max(1.0, np.max(np.abs(R[k]))) if k == 2 else TOL
        close(dense(S, k), R[k], '%s %s' % (what, S.names[k]), tol)


def test_rdr_parent_forms():
    d = families()
    P, C, mo, fa = d['P'], d['C'], d['mo'], d['fa']
    R, M = rdr_reference(C, P[mo], P[fa])
    bed_c, bed_m, bed_f = (geno.Bed.from_dosage(x) for x in (C, P[mo], P[fa]))
    check_rdr(grm.rdr(C, P[mo], P[fa]), R, M, 'dense pairs')
    check_rdr(grm.rdr(bed_c, bed_m, bed_f, block_snps=33), R, M, 'packed pairs')
    check_rdr(grm.rdr((bed_c.packed, bed_c.n), P[mo], bed_f), R, M, 'packed offspring, mixed parents')
    allG = np.vstack([P, C])
    n0 = len(P)
    mi = np.r_[np.full(n0, -1), mo].astype(np.int64)
    fi = np.r_[np.full(n0, -1), fa].astype(np.int64)
    for inp, nm in ((allG, 'dense'), (geno.Bed.from_dosage(allG), 'Bed')):
        S = grm.rdr(inp, mi, fi)
        check_rdr(S, R, M, 'row indices (%s)' % nm)
        assert np.array_equal(S.individuals, np.arange(n0, len(allG)))
    # parental sums (0-4 scale, NaN = missing)
    g = P[mo] + P[fa]
    Rs, Ms = rdr_reference(C, g)
    check_rdr(grm.rdr(C, parental_sum=g), Rs, Ms, 'parental sums')
    # a subset of the offspring, external frequencies
    rows = np.arange(0, len(C), 2)
    f = np.random.default_rng(3).uniform(0.1, 0.9, C.shape[1])
    Rr, Mr = rdr_reference(C[rows], P[mo][rows], P[fa][rows], freq=f)
    check_rdr(grm.rdr(bed_c, bed_m, bed_f, rows=rows, freq=f), Rr, Mr, 'rows, freq')
    check_rdr(grm.rdr(allG, mi, fi, rows=n0 + rows, freq=f), Rr, Mr, 'row indices, rows, freq')


def test_rdr_cross_identity_vs_general():
    """The default cross term, (Zo+Zp)'(Zo+Zp) - Zo'Zo - Zp'Zp, against the general products
    (cross_exact=True): same o and p matrices bit for bit up to accumulation order, and the
    cross matrix within single-precision rounding, 2e-6 of the scale of the three matrices (max
    abs entry over them; the cross matrix alone can be near zero for unrelated sets; never
    elementwise relative, since entries near zero have no relative accuracy).  Small blocks
    make several accumulation steps; the second comparison is on a larger simulated set."""
    d = families()
    P, C, mo, fa = d['P'], d['C'], d['mo'], d['fa']
    rng = np.random.default_rng(8)
    Cb = rng.binomial(2, rng.uniform(0.05, 0.95, 4000), (300, 4000)).astype(np.float64)
    Gb = rng.binomial(4, rng.uniform(0.05, 0.95, 4000), (300, 4000)).astype(np.float64)
    for nm, args in (('families', (C,)), ('large', (Cb,))):
        kw = dict(parental_sum=(P[mo] + P[fa]) if nm == 'families' else Gb, block_snps=64)
        A = grm.rdr(*args, **kw)
        B = grm.rdr(*args, cross_exact=True, **kw)
        scale = max(np.max(np.abs(dense(B, k))) for k in range(3))     # the matrices' own scale
        for k in range(3):
            X, Y = dense(A, k), dense(B, k)
            rel = np.max(np.abs(X - Y)) / scale
            assert rel < 2e-6, '%s %s: max abs diff / max abs entry = %.3g' % (nm, A.names[k], rel)
        for k in (0, 1):      # o and p do not involve the identity: identical
            assert np.array_equal(A.G[k], B.G[k])


def test_rdr_imputed_dosages():
    """Non-integer parental dosages; the matrices depend on the parents only through the sum
    (mother = father = the expected mean parent gives the same matrices as the sum)."""
    d = families()
    rng = np.random.default_rng(5)
    C = np.nan_to_num(d['C'], nan=1.0)
    g = np.clip(np.nan_to_num(d['P'][d['mo']] + d['P'][d['fa']], nan=2.0) + rng.normal(0, 0.3, C.shape), 0, 4)
    a = rng.uniform(0.2, 0.8, C.shape)
    S_sum = grm.rdr(C, parental_sum=g)
    R, M = rdr_reference(C, g)
    check_rdr(S_sum, R, M, 'imputed sums')
    check_rdr(grm.rdr(C, g / 2, g / 2), R, M, 'mother = father = mean parent')
    check_rdr(grm.rdr(C, a * g, (1 - a) * g), R, M, 'any split of the sum')


def test_rdr_errors():
    d = families()
    C, P, mo, fa = d['C'], d['P'], d['mo'], d['fa']
    for kw, msg in ((dict(mother=P[mo], father=P[fa], parental_sum=P[mo]), 'not both'),
                    (dict(mother=P[mo]), 'needs'),
                    (dict(mother=mo, father=P[fa]), 'both be row indices'),
                    (dict(parental_sum=P[mo][:, :10]), 'shape'),
                    (dict(mother=P[mo][:-1], father=P[fa][:-1]), 'shape')):
        try:
            grm.rdr(C, **kw)
        except ValueError as e:
            assert msg in str(e), str(e)
        else:
            raise AssertionError('no error for %s' % msg)


def dgrm_reference(X, chrom, method, rows=None, freq=None):
    """makeDGRM's construction (S S - sum_c S_c S_c, one n^3 product per chromosome) and the
    paper's genome-wide H = K K - (n / M) K; and the GRM."""
    X = X if rows is None else X[rows]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        p = np.nanmean(X, axis=0) / 2 if freq is None else freq
    v = 2 * p * (1 - p)
    u = np.isfinite(v) & (v > 0)
    Z = np.nan_to_num((X[:, u] - 2 * p[u]) / np.sqrt(v[u]))
    ch = np.asarray(chrom).astype(str)[u]
    n, M = Z.shape
    S = Z @ Z.T
    if method == 'genome_wide':
        K = S / M
        H = K @ K - (n / M) * K
        return H / (np.trace(H) / n), K
    W = np.zeros((n, n))
    pis = []
    for c in dict.fromkeys(ch):
        Zc = Z[:, ch == c]
        Sc = Zc @ Zc.T
        W += Sc @ Sc
        pis.append(Zc.shape[1] / M)
    B = (S @ S - W) / (n * M * M)
    return (1 - np.sum(np.square(pis))) * B / (np.trace(B) / n), S / M


def test_dgrm_strategies():
    rng = np.random.default_rng(7)
    for n, m, nchrom in ((120, 360, 3), (120, 150, 50), (50, 200, 200)):
        X = rng.binomial(2, rng.uniform(0.05, 0.5, m), (n, m)).astype(np.float64)
        X[rng.random(X.shape) < 0.01] = np.nan
        X[:, 3] = 0.0                                         # monomorphic: left out
        mu = np.nanmean(X, axis=0)
        M = int(((mu > 0) & (mu < 2)).sum())
        chrom = (np.sort(rng.integers(0, nchrom, m)) if nchrom < m else np.arange(m)).astype(str)
        bed = geno.Bed.from_dosage(X)
        for method in grm.DGRM_METHODS:
            D0, K0 = dgrm_reference(X, chrom, method)
            for strategy, within in (('snps', 'auto'), ('individuals', 'square'),
                                     ('individuals', 'lowrank'), ('auto', 'auto')):
                for inp in (X, bed):
                    S = grm.dgrm(inp, method=method, chrom=chrom, strategy=strategy, within=within,
                                 with_grm=True, block_snps=29)
                    what = '%s n=%d m=%d chrom=%d %s/%s' % (method, n, m, nchrom, strategy, within)
                    close(dense(S, 1), D0, what)
                    close(dense(S, 0), K0, what + ' (GRM)')
                    assert S.names == ['grm', 'dgrm'] and S.n_snps[0] == M < m and not S.wt_given
            if method == 'between_chroms':
                share = 1 - np.sum(np.square(S.chrom_snps / S.chrom_snps.sum()))
                assert abs(np.trace(dense(S, 1)) / n - share) < 1e-5


def test_dgrm_rows_freq_fallback():
    rng = np.random.default_rng(8)
    n, m = 140, 300
    X = rng.binomial(2, rng.uniform(0.05, 0.5, m), (n, m)).astype(np.float64)
    X[rng.random(X.shape) < 0.01] = np.nan
    chrom = np.repeat(['2', '7', '11'], 100)
    rows = np.sort(rng.choice(n, 90, replace=False))
    f = rng.uniform(0.05, 0.5, m)
    bed = geno.Bed.from_dosage(X)
    S = grm.dgrm(bed, chrom=chrom, rows=rows, freq=f)
    close(dense(S), dgrm_reference(X, chrom, 'between_chroms', rows=rows, freq=f)[0], 'rows, freq')
    assert S.chrom_order == ['2', '7', '11'] and np.array_equal(S.individuals, rows)
    lib = grm._lib
    try:
        grm._lib = lambda: None
        S0 = grm.dgrm(bed, chrom=chrom, strategy='individuals', within='lowrank')
    finally:
        grm._lib = lib
    close(dense(S0), dgrm_reference(X, chrom, 'between_chroms')[0], 'NumPy decoding path')
    try:
        grm.dgrm(X, chrom=np.full(m, '1'))
    except ValueError as e:
        assert 'two chromosomes' in str(e)
    else:
        raise AssertionError('one chromosome accepted')


def test_fit_on_results():
    from falconer import greml, he
    rng = np.random.default_rng(9)
    n, m = 400, 1200
    X = rng.binomial(2, rng.uniform(0.05, 0.5, m), (n, m)).astype(np.float64)
    Z = (X - X.mean(0)) / X.std(0)
    y = Z @ rng.normal(0, np.sqrt(0.5 / m), m) + rng.normal(0, np.sqrt(0.5), n)
    S = grm.dgrm(X, chrom=np.repeat(np.arange(10), m // 10), with_grm=True)
    r = greml.fit(S, y, solver='direct')
    assert np.isfinite(r.get('h2').estimate)
    assert np.isfinite(he.fit(S, y).get('h2').estimate)
    d = families()
    C = np.nan_to_num(d['C'], nan=1.0)
    g = np.nan_to_num(d['P'][d['mo']] + d['P'][d['fa']], nan=2.0)
    R = grm.rdr(C, parental_sum=g)
    yr = rng.normal(size=R.n)
    assert np.isfinite(he.fit(R, yr).get('h2').estimate)


def test_rdr_target_sum_c_and_grm_oo_reuse():
    """`_TargetSum` OpenMP C helpers (float32, uint16, identity tc, custom block reader),
    multi-tile ssyrk+sgemm, and `grm_oo` reuse match the dense reference within float32/64 tol."""
    d = families()
    P, C, mo, fa = d['P'], d['C'], d['mo'], d['fa']
    n, m = C.shape
    c = len(P) // 2
    bed_c = geno.Bed.from_dosage(C)
    # Target-indexed parental sums (m, c): 3 full sibs share each target column
    g_target_f64 = (P[:c] + P[c:]).T                                  # (m, c)
    g_target_f32 = np.ascontiguousarray(g_target_f64, dtype=np.float32)
    tof = mo.astype(np.int64)
    g_dense = g_target_f32[:, tof].T.astype(np.float64)               # (n, m)
    R_ref, M_ref = rdr_reference(C, g_dense)

    # 1. float32 shared targets + multi-tile ssyrk/sgemm (force small tile T=64)
    old_tile = grm._TILE_BYTES
    try:
        grm._TILE_BYTES = 1
        S_f32 = grm.rdr(bed_c, parental_sum=(g_target_f32, tof), block_snps=64)
        S_f32_d = grm.rdr(bed_c, parental_sum=(g_target_f32, tof), block_snps=64, double=True)
    finally:
        grm._TILE_BYTES = old_tile
    check_rdr(S_f32, R_ref, M_ref, 'TargetSum float32 multi-tile')
    check_rdr(S_f32_d, R_ref, M_ref, 'TargetSum float32 double multi-tile')

    # 2. Identity target_of = np.arange(n) (e.g. true_args)
    g_id_f32 = np.ascontiguousarray(g_dense.T, dtype=np.float32)      # (m, n)
    S_id = grm.rdr(bed_c, parental_sum=(g_id_f32, np.arange(n, dtype=np.int64)), block_snps=80)
    check_rdr(S_id, R_ref, M_ref, 'TargetSum identity tc')

    # 3. uint16 fixed-point target sums with missing values (65535)
    scale = grm._TargetSum._U16_SCALE
    u16 = np.full(g_target_f32.shape, 65535, dtype=np.uint16)
    ok = np.isfinite(g_target_f32) & (g_target_f32 >= 0)
    u16[ok] = np.rint(np.clip(g_target_f32[ok], 0.0, 4.0) * scale).astype(np.uint16)
    g_u16_dense = np.where(u16 == 65535, np.nan, u16.astype(np.float32) / np.float32(scale))[:, tof].T.astype(np.float64)
    R_u16, M_u16 = rdr_reference(C, g_u16_dense)
    S_u16 = grm.rdr(bed_c, parental_sum=(u16, tof), block_snps=77)
    check_rdr(S_u16, R_u16, M_u16, 'TargetSum uint16')

    # 4. Custom `.block(cols)` reader
    class _BlockReader:
        def __init__(self, arr):
            self._a = arr
            self.shape = arr.shape

        def block(self, cols):
            return self._a[cols]

    S_blk = grm.rdr(bed_c, parental_sum=(_BlockReader(g_target_f32), tof), block_snps=64)
    check_rdr(S_blk, R_ref, M_ref, 'TargetSum block reader')

    # 5. grm_oo reuse (both cross_exact=False and cross_exact=True, plus grm.build input)
    for ce in (False, True):
        S_re = grm.rdr(bed_c, parental_sum=(g_id_f32, np.arange(n, dtype=np.int64)),
                       block_snps=64, cross_exact=ce, grm_oo=S_f32)
        check_rdr(S_re, R_ref, M_ref, 'grm_oo reuse cross_exact=%s' % ce)
        assert np.array_equal(S_re.G[0], S_f32.G[0])
        assert any('reusing precomputed R_oo' in msg for msg in S_re.messages)

    # Safe fallback when polymorphic SNP set differs (make SNP 0 monomorphic in parents)
    g_mono = g_target_f32.copy()
    g_mono[0, :] = 0.0
    S_fb = grm.rdr(bed_c, parental_sum=(g_mono, tof), grm_oo=S_f32)
    assert any('computing R_oo' in msg for msg in S_fb.messages)
    R_mono, M_mono = rdr_reference(C, g_mono[:, tof].T.astype(np.float64))
    check_rdr(S_fb, R_mono, M_mono, 'grm_oo SNP-set mismatch fallback')

    # Mismatched n raises ValueError
    try:
        grm.rdr(bed_c, parental_sum=(g_target_f32, tof), rows=np.arange(n - 2), grm_oo=S_f32)
    except ValueError as e:
        assert 'grm_oo' in str(e)
    else:
        raise AssertionError('mismatched grm_oo n must raise ValueError')


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        t0 = time.time()
        fn()
        print('%-50s ok  (%.1f s)' % (name, time.time() - t0))
    print('\n%d / %d passed' % (len(tests), len(tests)))
