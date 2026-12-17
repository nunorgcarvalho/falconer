#!/usr/bin/env python3
"""Unit tests for falconer._lapack and falconer.bedops (both C kernel and FSG_NO_KERNEL=1)."""
import ctypes
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer import _lapack, bedops, geno  # noqa: E402


def _make_geno(n, m, miss=0.05, seed=7):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, m)
    G = rng.binomial(2, p, size=(n, m)).astype(np.int8)
    if m > 2:
        G[:, 1] = 2  # monomorphic
    if miss > 0:
        G[rng.random((n, m)) < miss] = -1
    bed = geno.Bed.from_dosage(G)
    return G, bed.packed, n


def _dense_from_lut(G, rows, cols, lut):
    X = G if rows is None else G[rows]
    if cols is not None:
        X = X[:, cols]
    codes = np.where(X == 2, 0, np.where(X == 1, 2, np.where(X == 0, 3, 1)))
    if lut is None:
        raw = np.array([2.0, 0.0, 1.0, 0.0])
        return raw[codes]
    out = np.empty(codes.shape, dtype=np.float64)
    for j in range(codes.shape[1]):
        out[:, j] = lut[j, codes[:, j]]
    return out


# --------------------------------------------------------------------------
# _lapack tests
# --------------------------------------------------------------------------
def test_lapack_c_pointers_and_wrappers():
    name = _lapack.load()
    assert isinstance(name, str) and len(name) > 0
    ptrs = _lapack.c_pointers()
    assert set(ptrs.keys()) == set(_lapack.CORE_ROUTINES)
    for nm, addr in ptrs.items():
        assert isinstance(addr, int) and addr > 0, (nm, addr)
        assert _lapack.c_ptr(nm).value == addr

    rng = np.random.default_rng(11)
    for dt, atol in ((np.float64, 1e-11), (np.float32, 1e-4)):
        A = rng.standard_normal((12, 8)).astype(dt)
        B = rng.standard_normal((8, 7)).astype(dt)
        Af = np.asfortranarray(A)
        Bf = np.asfortranarray(B)

        # gemm
        C = _lapack.gemm(Af, Bf)
        assert np.allclose(C, A @ B, atol=atol)
        C2 = _lapack.gemm(Af, np.asfortranarray(A), transa='T', transb='N')
        assert np.allclose(C2, A.T @ A, atol=atol)

        # syrk
        S = _lapack.syrk(Af, trans='T', lower=True)
        Sref = A.T @ A
        assert np.allclose(np.tril(S), np.tril(Sref), atol=atol)

        # symm
        M = Sref + np.eye(8, dtype=dt) * 2.0
        Mf = np.asfortranarray(M)
        Y = _lapack.symm(Mf, Bf, lower=True)
        assert np.allclose(Y, M @ B, atol=atol)

        # potrf + potrs + trsm + potri
        Lf = Mf.copy(order='F')
        info = _lapack.potrf(Lf, lower=True)
        assert info == 0
        L = np.tril(Lf)
        assert np.allclose(L @ L.T, M, atol=atol)

        X = _lapack.potrs(Lf, Bf, lower=True)
        assert np.allclose(M @ X, B, atol=atol)

        Z = _lapack.trsm(Lf, Bf, side='L', lower=True, transa='N')
        assert np.allclose(L @ Z, B, atol=atol)

        Inv = Lf.copy(order='F')
        assert _lapack.potri(Inv, lower=True) == 0
        Inv_full = np.tril(Inv) + np.tril(Inv, -1).T
        assert np.allclose(Inv_full @ M, np.eye(8, dtype=dt), atol=atol)

        # syevd
        Ef = Mf.copy(order='F')
        w = _lapack.syevd(Ef, lower=True)
        w_ref, _ = np.linalg.eigh(M)
        assert np.allclose(w, w_ref, atol=atol)
        assert np.allclose(Ef @ np.diag(w) @ Ef.T, M, atol=atol)


def test_lapack_direct_c_pointer_call():
    """Call dgemm / sgemm directly through the exported LP64 Fortran C pointers."""
    dgemm_t = ctypes.CFUNCTYPE(
        None,
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
    )
    fn = dgemm_t(_lapack.get_ptr('dgemm'))
    A = np.asfortranarray(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64))
    B = np.asfortranarray(np.array([[2.0, -1.0], [0.5, 3.0], [1.0, 2.0]], dtype=np.float64))
    C = np.zeros((2, 2), dtype=np.float64, order='F')
    m, n, k = ctypes.c_int(2), ctypes.c_int(2), ctypes.c_int(3)
    alpha, beta = ctypes.c_double(1.0), ctypes.c_double(0.0)
    fn(b'N', b'N', ctypes.byref(m), ctypes.byref(n), ctypes.byref(k),
       ctypes.byref(alpha), A.ctypes.data, ctypes.byref(m),
       B.ctypes.data, ctypes.byref(k),
       ctypes.byref(beta), C.ctypes.data, ctypes.byref(m))
    assert np.allclose(C, A @ B, atol=1e-13)


# --------------------------------------------------------------------------
# bedops tests
# --------------------------------------------------------------------------
@pytest.mark.parametrize('n,m', [(137, 83), (4205, 75), (7, 11)])
def test_bedops_counts_decode_missing(n, m):
    G, packed, n_all = _make_geno(n, m, miss=0.04, seed=100 + n)
    rng = np.random.default_rng(200 + n)
    lut = rng.standard_normal((m, 4))
    lut[:, 1] = 0.0
    if m > 1:
        lut[1, :] = 0.0  # all-zero row fast path

    row_cases = [
        None,
        rng.permutation(n_all)[:max(2, n_all // 2)],
        np.r_[np.arange(min(5, n_all)), np.arange(min(3, n_all))],  # duplicates
    ]
    col_cases = [None, rng.permutation(m)[:max(2, m // 2)]]

    for rows in row_cases:
        for cols in col_cases:
            p = m if cols is None else len(cols)
            lut_c = lut if cols is None else lut[cols]
            cnt = bedops.counts(packed, n_all, rows=rows, cols=cols, n_threads=2)
            X_raw = _dense_from_lut(G, rows, cols, None)
            Gsub = G if rows is None else G[rows]
            if cols is not None:
                Gsub = Gsub[:, cols]
            assert np.array_equal(cnt[:, 0], (Gsub == 2).sum(axis=0))
            assert np.array_equal(cnt[:, 1], (Gsub < 0).sum(axis=0))
            assert np.array_equal(cnt[:, 2], (Gsub == 1).sum(axis=0))
            assert np.array_equal(cnt[:, 3], (Gsub == 0).sum(axis=0))

            # decode raw & lut, both orders and dtypes
            D_snp = bedops.decode(packed, n_all, rows=rows, cols=cols, lut=None, order='snp', n_threads=2)
            assert np.allclose(D_snp, X_raw.T)
            X_lut = _dense_from_lut(G, rows, cols, lut_c)
            D_ind = bedops.decode(packed, n_all, rows=rows, cols=cols, lut=lut_c, order='ind', n_threads=2)
            assert np.allclose(D_ind, X_lut)
            D_f32 = bedops.decode(packed, n_all, rows=rows, cols=cols, lut=lut_c,
                                  dtype=np.float32, order='snp', n_threads=2)
            assert np.allclose(D_f32, X_lut.T.astype(np.float32), atol=1e-6)

            # missing_csr & missing_sum
            offs, idxs = bedops.missing_csr(packed, n_all, rows=rows, cols=cols, n_threads=2)
            assert offs[0] == 0 and offs[-1] == cnt[:, 1].sum()
            for j in range(p):
                want = np.flatnonzero(Gsub[:, j] < 0)
                assert np.array_equal(idxs[offs[j]:offs[j + 1]], want)
            n_cur = n_all if rows is None else len(rows)
            V = rng.standard_normal((n_cur, 6))
            ms = bedops.missing_sum(packed, n_all, V, rows=rows, cols=cols, n_miss=cnt[:, 1], n_threads=2)
            ms_ref = (Gsub < 0).astype(np.float64).T @ V
            assert np.allclose(ms, ms_ref, atol=1e-11)


@pytest.mark.parametrize('n,m', [(193, 140), (4301, 135)])
def test_bedops_gemm_operators(n, m):
    G, packed, n_all = _make_geno(n, m, miss=0.03, seed=300 + n)
    rng = np.random.default_rng(400 + n)
    lut = rng.standard_normal((m, 4))
    lut[:, 1] = 0.0
    weights = rng.uniform(0.5, 2.0, m)

    for rows in (None, rng.permutation(n_all)[:max(5, n_all // 3)]):
        n_cur = n_all if rows is None else len(rows)
        for cols in (None, rng.permutation(m)[:71]):
            p = m if cols is None else len(cols)
            lut_c = lut if cols is None else lut[cols]
            w_c = weights if cols is None else weights[cols]
            Z = _dense_from_lut(G, rows, cols, lut_c)
            V = rng.standard_normal((n_cur, 11))
            U = rng.standard_normal((p, 11))

            # float64 exact
            for nt in (1, 2):
                ztv = bedops.zt_v(packed, n_all, V, rows=rows, cols=cols, lut=lut_c,
                                  precision='float64', n_threads=nt)
                assert np.allclose(ztv, Z.T @ V, atol=1e-10)

                zu = bedops.z_u(packed, n_all, U, rows=rows, cols=cols, lut=lut_c,
                                precision='float64', n_threads=nt)
                assert np.allclose(zu, Z @ U, atol=1e-10)

                # beta accumulation
                init = rng.standard_normal((n_cur, 11))
                zu_b = bedops.z_u(packed, n_all, U, rows=rows, cols=cols, lut=lut_c,
                                  precision='float64', beta=0.5, out=init.copy(), n_threads=nt)
                assert np.allclose(zu_b, 0.5 * init + Z @ U, atol=1e-10)

                # fused z_zt_v with weights, scale, beta, return_zt_v
                zztv, w_out = bedops.z_zt_v(packed, n_all, V, rows=rows, cols=cols, lut=lut_c,
                                            weights=w_c, scale=1.0 / p, precision='float64',
                                            beta=0.25, out=init.copy(), return_zt_v=True, n_threads=nt)
                ref_w = Z.T @ V
                ref_zztv = 0.25 * init + (1.0 / p) * (Z @ (w_c[:, None] * ref_w))
                assert np.allclose(w_out, ref_w, atol=1e-10)
                assert np.allclose(zztv, ref_zztv, atol=1e-9)

            # float32 block-GEMM with float64 tile accumulation
            ztv32 = bedops.zt_v(packed, n_all, V, rows=rows, cols=cols, lut=lut_c,
                                precision='float32', n_threads=2)
            assert np.allclose(ztv32, Z.T @ V, rtol=1e-4, atol=1e-3)

            zu32 = bedops.z_u(packed, n_all, U, rows=rows, cols=cols, lut=lut_c,
                              precision='float32', n_threads=2)
            assert np.allclose(zu32, Z @ U, rtol=1e-4, atol=1e-3)

            zztv32 = bedops.z_zt_v(packed, n_all, V, rows=rows, cols=cols, lut=lut_c,
                                   weights=w_c, scale=1.0 / p, precision='float32', n_threads=2)
            assert np.allclose(zztv32, (1.0 / p) * (Z @ (w_c[:, None] * (Z.T @ V))), rtol=1e-4, atol=1e-3)


def test_bedops_1d_vectors_and_partitions():
    """Verify 1-D vector inputs and disjoint SNP partition summation (BOLT-REML pattern)."""
    G, packed, n_all = _make_geno(300, 120, miss=0.02, seed=55)
    rng = np.random.default_rng(56)
    lut = rng.standard_normal((120, 4))
    lut[:, 1] = 0.0
    Z = _dense_from_lut(G, None, None, lut)
    v = rng.standard_normal(300)

    part1 = np.arange(0, 50, dtype=np.int64)
    part2 = np.arange(50, 120, dtype=np.int64)
    out = bedops.z_zt_v(packed, n_all, v, cols=part1, lut=lut[part1], scale=0.3 / 50)
    out = bedops.z_zt_v(packed, n_all, v, cols=part2, lut=lut[part2], scale=0.7 / 70, beta=1.0, out=out)
    ref = (0.3 / 50) * (Z[:, part1] @ (Z[:, part1].T @ v)) + (0.7 / 70) * (Z[:, part2] @ (Z[:, part2].T @ v))
    assert out.shape == (300,)
    assert np.allclose(out, ref, atol=1e-10)
