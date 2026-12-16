"""Unified matrix-free 2-bit PLINK `.bed` operators backed by `falconer/_bedops.c`.

Operates directly on SNP-major 2-bit packed `.bed` arrays `(m, ceil(n_all / 4))` uint8
with zero individual-major transposition:

    counts         fast LUT 2-bit code counts per SNP (00, 01=missing, 10, 11)
    decode         fast LUT decode into (p, n) or (n, p) float64/float32 blocks
    missing_csr    SWAR 64-bit sparse CSR missing-genotype index lists
    missing_sum    SWAR 64-bit sum of rows of V at missing calls per SNP
    zt_v           individual-tiled (IB = 4096) Z^T V
    z_u            individual-tiled (IB = 4096) Z U
    z_zt_v         fused single-pass sum_b Z_b diag(w_b) (Z_b^T V) directly from
                   SNP-major `.bed` bytes (powers zero-transpose PCA and BOLT-REML)

Every entry point supports arbitrary individual subsets/permutations (`rows`),
arbitrary SNP subsets (`cols` or contiguous `col0, p`), per-SNP 4-entry code LUTs
(`lut`, or `None` for raw dosages `{2, 0, 1, 0}`), `precision='float64'` (exact)
or `'float32'` (float32 block-GEMM with float64 accumulation across tiles), and
a pure-NumPy fallback when `FSG_NO_KERNEL=1`.
"""
import ctypes
import os

import numpy as np

from . import _lapack, build
from .threads import available_cpus, blas_threads

__all__ = [
    'available',
    'counts',
    'decode',
    'missing_csr',
    'missing_sum',
    'zt_v',
    'z_u',
    'z_zt_v',
]

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_bedops.c')

# Static NumPy fallback LUT: 00 -> 2, 01 -> 0 (missing), 10 -> 1, 11 -> 0
_RAW_LUT_F64 = np.empty((256, 4), dtype=np.float64)
_CODE_LUT = np.empty((256, 4), dtype=np.uint8)
for _b in range(256):
    for _k in range(4):
        _c = (_b >> (2 * _k)) & 3
        _CODE_LUT[_b, _k] = _c
        _RAW_LUT_F64[_b, _k] = (2.0, 0.0, 1.0, 0.0)[_c]


def _lib():
    lib = build.load(_SRC, openmp=True)
    if lib is not None and not getattr(lib, '_fsg_ready', False):
        p, i64, ci, dbl = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_double
        lib.fsg_bed_set_blas.argtypes = [p, p]
        lib.fsg_bed_set_blas.restype = None
        lib.fsg_bed_counts.argtypes = [p, i64, p, i64, p, i64, i64, p, ci]
        lib.fsg_bed_counts.restype = None
        lib.fsg_bed_decode_f64.argtypes = [p, i64, p, i64, p, i64, i64, p, p, i64, ci]
        lib.fsg_bed_decode_f64.restype = None
        lib.fsg_bed_decode_f32.argtypes = [p, i64, p, i64, p, i64, i64, p, p, i64, ci]
        lib.fsg_bed_decode_f32.restype = None
        lib.fsg_bed_decode_cols_f64.argtypes = [p, i64, p, i64, p, i64, i64, p, p, i64, ci]
        lib.fsg_bed_decode_cols_f64.restype = None
        lib.fsg_bed_missing_indices.argtypes = [p, i64, p, i64, p, i64, i64, p, p, ci]
        lib.fsg_bed_missing_indices.restype = None
        lib.fsg_bed_missing_sum_f64.argtypes = [p, i64, p, i64, p, i64, i64, p, p, i64, p, ci]
        lib.fsg_bed_missing_sum_f64.restype = None
        lib.fsg_bed_zt_v_f64.argtypes = [p, i64, p, i64, p, i64, i64, p, p, i64, p, ci]
        lib.fsg_bed_zt_v_f64.restype = None
        lib.fsg_bed_zt_v_f32.argtypes = [p, i64, p, i64, p, i64, i64, p, p, i64, p, ci]
        lib.fsg_bed_zt_v_f32.restype = None
        lib.fsg_bed_z_u_f64.argtypes = [p, i64, p, i64, p, i64, i64, p, p, i64, dbl, p, ci]
        lib.fsg_bed_z_u_f64.restype = None
        lib.fsg_bed_z_u_f32.argtypes = [p, i64, p, i64, p, i64, i64, p, p, i64, dbl, p, ci]
        lib.fsg_bed_z_u_f32.restype = None
        lib.fsg_bed_z_zt_v_f64.argtypes = [p, i64, p, i64, p, i64, i64, p, p, dbl, p, i64, dbl, p, p, ci]
        lib.fsg_bed_z_zt_v_f64.restype = None
        lib.fsg_bed_z_zt_v_f32.argtypes = [p, i64, p, i64, p, i64, i64, p, p, dbl, p, i64, dbl, p, p, ci]
        lib.fsg_bed_z_zt_v_f32.restype = None
        try:
            lib.fsg_bed_set_blas(_lapack.c_ptr('sgemm'), _lapack.c_ptr('dgemm'))
        except Exception:
            pass
        lib._fsg_ready = True
    return lib


def available():
    """True when the compiled `_bedops.c` kernel is available."""
    return _lib() is not None


def _norm_packed(packed, n_all):
    packed = np.ascontiguousarray(packed, dtype=np.uint8)
    n_all = int(n_all)
    bps = (n_all + 3) // 4
    if packed.ndim != 2 or packed.shape[1] != bps:
        raise ValueError('packed must have shape (m, %d), got %s' % (bps, packed.shape))
    return packed, n_all, bps


def _norm_rows(rows, n_all):
    if rows is None:
        return None, n_all
    r = np.ascontiguousarray(rows, dtype=np.int64).reshape(-1)
    return r, int(len(r))


def _norm_cols(cols, col0, p, m):
    if cols is not None:
        c = np.ascontiguousarray(cols, dtype=np.int64).reshape(-1)
        return c, 0, int(len(c))
    col0 = int(col0)
    p = m - col0 if p is None else int(p)
    if col0 < 0 or p < 0 or col0 + p > m:
        raise ValueError('invalid SNP range col0=%d, p=%d for m=%d' % (col0, p, m))
    return None, col0, p


def _norm_lut(lut, p, dtype):
    if lut is None:
        return None
    a = np.ascontiguousarray(lut, dtype=dtype)
    if a.shape != (p, 4):
        raise ValueError('lut must have shape (%d, 4), got %s' % (p, a.shape))
    return a


def _norm_threads(n_threads):
    return int(n_threads) if n_threads else available_cpus()


def _np_codes(packed, n_all, rows, cols, col0, p):
    sl = packed[cols] if cols is not None else packed[col0:col0 + p]
    codes = _CODE_LUT[sl].reshape(p, -1)[:, :n_all]
    return codes if rows is None else codes[:, rows]


def _np_decode(packed, n_all, rows, cols, col0, p, lut, dtype):
    if lut is None:
        sl = packed[cols] if cols is not None else packed[col0:col0 + p]
        X = _RAW_LUT_F64[sl].reshape(p, -1)[:, :n_all]
        if rows is not None:
            X = X[:, rows]
        return np.ascontiguousarray(X, dtype=dtype)
    codes = _np_codes(packed, n_all, rows, cols, col0, p)
    return np.ascontiguousarray(np.take_along_axis(lut, codes, axis=1), dtype=dtype)


def counts(packed, n_all, rows=None, cols=None, col0=0, p=None, n_threads=1):
    """(p, 4) int64 counts of 2-bit codes (00, 01=missing, 10, 11) per SNP."""
    packed, n_all, bps = _norm_packed(packed, n_all)
    rows, n = _norm_rows(rows, n_all)
    cols, col0, p = _norm_cols(cols, col0, p, packed.shape[0])
    out = np.zeros((p, 4), dtype=np.int64)
    if p == 0 or n == 0:
        return out
    lib = _lib()
    if lib is not None:
        nt = _norm_threads(n_threads)
        lib.fsg_bed_counts(build.ptr(packed), bps, build.ptr(rows), n,
                           build.ptr(cols), col0, p, build.ptr(out), nt)
        return out
    codes = _np_codes(packed, n_all, rows, cols, col0, p)
    for c in range(4):
        out[:, c] = (codes == c).sum(axis=1)
    return out


def decode(packed, n_all, rows=None, cols=None, col0=0, p=None, lut=None,
           dtype=np.float64, order='snp', n_threads=1):
    """Decode SNPs through `lut` (or raw dosages {2, 0, 1, 0} when lut is None).
    order='snp' returns (p, n); order='ind' returns (n, p)."""
    packed, n_all, bps = _norm_packed(packed, n_all)
    rows, n = _norm_rows(rows, n_all)
    cols, col0, p = _norm_cols(cols, col0, p, packed.shape[0])
    dt = np.dtype(dtype)
    if dt not in (np.float64, np.float32):
        raise ValueError('dtype must be float64 or float32')
    if order not in ('snp', 'ind'):
        raise ValueError("order must be 'snp' or 'ind'")
    lut_arr = _norm_lut(lut, p, dt)
    lib = _lib()
    if lib is not None:
        nt = _norm_threads(n_threads)
        if order == 'snp':
            out = np.empty((p, n), dtype=dt)
            fn = lib.fsg_bed_decode_f64 if dt == np.float64 else lib.fsg_bed_decode_f32
            fn(build.ptr(packed), bps, build.ptr(rows), n, build.ptr(cols), col0, p,
               build.ptr(lut_arr), build.ptr(out), n, nt)
            return out
        if dt == np.float64:
            out = np.empty((n, p), dtype=np.float64)
            lib.fsg_bed_decode_cols_f64(build.ptr(packed), bps, build.ptr(rows), n,
                                        build.ptr(cols), col0, p, build.ptr(lut_arr),
                                        build.ptr(out), p, nt)
            return out
        tmp = np.empty((p, n), dtype=np.float32)
        lib.fsg_bed_decode_f32(build.ptr(packed), bps, build.ptr(rows), n,
                               build.ptr(cols), col0, p, build.ptr(lut_arr),
                               build.ptr(tmp), n, nt)
        return np.ascontiguousarray(tmp.T)
    X = _np_decode(packed, n_all, rows, cols, col0, p, lut_arr, dt)
    return X if order == 'snp' else np.ascontiguousarray(X.T)


def missing_csr(packed, n_all, rows=None, cols=None, col0=0, p=None, n_miss=None, n_threads=1):
    """Sparse CSR representation (offsets (p+1,) int64, indices (nnz,) int32) of missing
    genotype calls (code 01) for each SNP over `rows` (indices in 0..n-1)."""
    packed, n_all, bps = _norm_packed(packed, n_all)
    rows, n = _norm_rows(rows, n_all)
    cols, col0, p = _norm_cols(cols, col0, p, packed.shape[0])
    if n_miss is None:
        n_miss = counts(packed, n_all, rows=rows, cols=cols, col0=col0, p=p, n_threads=n_threads)[:, 1]
    else:
        n_miss = np.asarray(n_miss, dtype=np.int64).reshape(-1)
    offsets = np.empty(p + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(n_miss, out=offsets[1:])
    nnz = int(offsets[-1])
    indices = np.empty(nnz, dtype=np.int32)
    if nnz == 0:
        return offsets, indices
    lib = _lib()
    if lib is not None:
        nt = _norm_threads(n_threads)
        lib.fsg_bed_missing_indices(build.ptr(packed), bps, build.ptr(rows), n,
                                    build.ptr(cols), col0, p, build.ptr(offsets),
                                    build.ptr(indices), nt)
        return offsets, indices
    codes = _np_codes(packed, n_all, rows, cols, col0, p)
    for k in range(p):
        lo, hi = offsets[k], offsets[k + 1]
        if hi > lo:
            indices[lo:hi] = np.flatnonzero(codes[k] == 1).astype(np.int32)
    return offsets, indices


def missing_sum(packed, n_all, V, rows=None, cols=None, col0=0, p=None, n_miss=None, n_threads=1):
    """(p, L) float64: row k is the sum of V[i, :] over missing genotype calls i at SNP k."""
    packed, n_all, bps = _norm_packed(packed, n_all)
    rows, n = _norm_rows(rows, n_all)
    cols, col0, p = _norm_cols(cols, col0, p, packed.shape[0])
    V = np.ascontiguousarray(V, dtype=np.float64)
    vec = V.ndim == 1
    V2 = V[:, None] if vec else V
    if V2.ndim != 2 or V2.shape[0] != n:
        raise ValueError('V must have %d rows, got shape %s' % (n, V.shape))
    L = V2.shape[1]
    out = np.zeros((p, L), dtype=np.float64)
    if p == 0 or n == 0 or L == 0:
        return out[:, 0] if vec else out
    nm = None if n_miss is None else np.ascontiguousarray(n_miss, dtype=np.int64).reshape(-1)
    lib = _lib()
    if lib is not None:
        nt = _norm_threads(n_threads)
        lib.fsg_bed_missing_sum_f64(build.ptr(packed), bps, build.ptr(rows), n,
                                    build.ptr(cols), col0, p, build.ptr(nm),
                                    build.ptr(V2), L, build.ptr(out), nt)
        return out[:, 0] if vec else out
    codes = _np_codes(packed, n_all, rows, cols, col0, p)
    miss = (codes == 1)
    for k in range(p):
        if nm is not None and nm[k] == 0:
            continue
        idx = np.flatnonzero(miss[k])
        if idx.size:
            out[k] = V2[idx].sum(axis=0)
    return out[:, 0] if vec else out


def zt_v(packed, n_all, V, rows=None, cols=None, col0=0, p=None, lut=None,
         precision='float64', n_threads=1):
    """Z^T V -> (p,) or (p, L) float64 for V (n,) or (n, L)."""
    packed, n_all, bps = _norm_packed(packed, n_all)
    rows, n = _norm_rows(rows, n_all)
    cols, col0, p = _norm_cols(cols, col0, p, packed.shape[0])
    V = np.ascontiguousarray(V, dtype=np.float64)
    vec = V.ndim == 1
    V2 = V[:, None] if vec else V
    if V2.ndim != 2 or V2.shape[0] != n:
        raise ValueError('V must have %d rows, got shape %s' % (n, V.shape))
    L = V2.shape[1]
    out = np.zeros((p, L), dtype=np.float64)
    if p == 0 or n == 0 or L == 0:
        return out[:, 0] if vec else out
    if precision not in ('float64', 'float32'):
        raise ValueError("precision must be 'float64' or 'float32'")
    dt = np.float64 if precision == 'float64' else np.float32
    lut_arr = _norm_lut(lut, p, dt)
    lib = _lib()
    if lib is not None:
        nt = _norm_threads(n_threads)
        fn = lib.fsg_bed_zt_v_f64 if precision == 'float64' else lib.fsg_bed_zt_v_f32
        # Serial BLAS inside OpenMP threads avoids thread oversubscription.
        with blas_threads(1 if nt > 1 else None):
            fn(build.ptr(packed), bps, build.ptr(rows), n, build.ptr(cols), col0, p,
               build.ptr(lut_arr), build.ptr(V2), L, build.ptr(out), nt)
        return out[:, 0] if vec else out
    # NumPy fallback in SNP blocks
    blk = max(16, min(p, (1 << 23) // max(1, n)))
    for s0 in range(0, p, blk):
        s1 = min(p, s0 + blk)
        csub = None if cols is None else cols[s0:s1]
        lsub = None if lut_arr is None else lut_arr[s0:s1]
        X = _np_decode(packed, n_all, rows, csub, col0 + s0, s1 - s0, lsub, dt)
        if precision == 'float32':
            out[s0:s1] = (X @ V2.astype(np.float32)).astype(np.float64)
        else:
            out[s0:s1] = X @ V2
    return out[:, 0] if vec else out


def z_u(packed, n_all, U, rows=None, cols=None, col0=0, p=None, lut=None,
        precision='float64', beta=0.0, out=None, n_threads=1):
    """beta * out + Z U -> (n,) or (n, L) float64 for U (p,) or (p, L)."""
    packed, n_all, bps = _norm_packed(packed, n_all)
    rows, n = _norm_rows(rows, n_all)
    cols, col0, p = _norm_cols(cols, col0, p, packed.shape[0])
    U = np.ascontiguousarray(U, dtype=np.float64)
    vec = U.ndim == 1
    U2 = U[:, None] if vec else U
    if U2.ndim != 2 or U2.shape[0] != p:
        raise ValueError('U must have %d rows, got shape %s' % (p, U.shape))
    L = U2.shape[1]
    if out is None:
        out2 = np.zeros((n, L), dtype=np.float64)
        beta = 0.0
    else:
        out2 = np.ascontiguousarray(out, dtype=np.float64).reshape(n, L)
    if n == 0 or L == 0:
        return out2[:, 0] if vec else out2
    if p == 0:
        if beta == 0.0:
            out2.fill(0.0)
        elif beta != 1.0:
            out2 *= beta
        return out2[:, 0] if vec else out2
    if precision not in ('float64', 'float32'):
        raise ValueError("precision must be 'float64' or 'float32'")
    dt = np.float64 if precision == 'float64' else np.float32
    lut_arr = _norm_lut(lut, p, dt)
    lib = _lib()
    if lib is not None:
        nt = _norm_threads(n_threads)
        fn = lib.fsg_bed_z_u_f64 if precision == 'float64' else lib.fsg_bed_z_u_f32
        with blas_threads(1 if nt > 1 else None):
            fn(build.ptr(packed), bps, build.ptr(rows), n, build.ptr(cols), col0, p,
               build.ptr(lut_arr), build.ptr(U2), L, float(beta), build.ptr(out2), nt)
        return out2[:, 0] if vec else out2
    if beta == 0.0:
        out2.fill(0.0)
    elif beta != 1.0:
        out2 *= beta
    blk = max(16, min(p, (1 << 23) // max(1, n)))
    for s0 in range(0, p, blk):
        s1 = min(p, s0 + blk)
        csub = None if cols is None else cols[s0:s1]
        lsub = None if lut_arr is None else lut_arr[s0:s1]
        X = _np_decode(packed, n_all, rows, csub, col0 + s0, s1 - s0, lsub, dt)
        if precision == 'float32':
            out2 += (X.T @ U2[s0:s1].astype(np.float32)).astype(np.float64)
        else:
            out2 += X.T @ U2[s0:s1]
    return out2[:, 0] if vec else out2


def z_zt_v(packed, n_all, V, rows=None, cols=None, col0=0, p=None, lut=None,
           weights=None, scale=1.0, precision='float64', beta=0.0, out=None,
           return_zt_v=False, n_threads=1):
    """Fused single-pass SNP-major operator:
        out = beta * out + scale * sum_b Z_b diag(w_b) (Z_b^T V)
    Directly from 2-bit `.bed` bytes without transposing to individual-major layout.
    Suitable for zero-transpose PCA (K Q = Z (Z^T Q) / m) and BOLT-REML partitions."""
    packed, n_all, bps = _norm_packed(packed, n_all)
    rows, n = _norm_rows(rows, n_all)
    cols, col0, p = _norm_cols(cols, col0, p, packed.shape[0])
    V = np.ascontiguousarray(V, dtype=np.float64)
    vec = V.ndim == 1
    V2 = V[:, None] if vec else V
    if V2.ndim != 2 or V2.shape[0] != n:
        raise ValueError('V must have %d rows, got shape %s' % (n, V.shape))
    L = V2.shape[1]
    if out is None:
        out2 = np.zeros((n, L), dtype=np.float64)
        beta = 0.0
    else:
        out2 = np.ascontiguousarray(out, dtype=np.float64).reshape(n, L)
    W_out = np.zeros((p, L), dtype=np.float64) if return_zt_v else None
    if n == 0 or L == 0:
        res = out2[:, 0] if vec else out2
        return (res, W_out[:, 0] if vec else W_out) if return_zt_v else res
    if p == 0:
        if beta == 0.0:
            out2.fill(0.0)
        elif beta != 1.0:
            out2 *= beta
        res = out2[:, 0] if vec else out2
        return (res, W_out[:, 0] if vec else W_out) if return_zt_v else res
    if precision not in ('float64', 'float32'):
        raise ValueError("precision must be 'float64' or 'float32'")
    dt = np.float64 if precision == 'float64' else np.float32
    lut_arr = _norm_lut(lut, p, dt)
    w_arr = None
    if weights is not None:
        w_arr = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
        if w_arr.shape != (p,):
            raise ValueError('weights must have length %d, got %s' % (p, w_arr.shape))
    lib = _lib()
    if lib is not None:
        nt = _norm_threads(n_threads)
        fn = lib.fsg_bed_z_zt_v_f64 if precision == 'float64' else lib.fsg_bed_z_zt_v_f32
        with blas_threads(1 if nt > 1 else None):
            fn(build.ptr(packed), bps, build.ptr(rows), n, build.ptr(cols), col0, p,
               build.ptr(lut_arr), build.ptr(w_arr), float(scale),
               build.ptr(V2), L, float(beta), build.ptr(out2), build.ptr(W_out), nt)
        res = out2[:, 0] if vec else out2
        return (res, W_out[:, 0] if vec else W_out) if return_zt_v else res
    if beta == 0.0:
        out2.fill(0.0)
    elif beta != 1.0:
        out2 *= beta
    blk = max(16, min(p, (1 << 23) // max(1, n)))
    for s0 in range(0, p, blk):
        s1 = min(p, s0 + blk)
        csub = None if cols is None else cols[s0:s1]
        lsub = None if lut_arr is None else lut_arr[s0:s1]
        X = _np_decode(packed, n_all, rows, csub, col0 + s0, s1 - s0, lsub, dt)
        if precision == 'float32':
            W = (X @ V2.astype(np.float32)).astype(np.float64)
        else:
            W = X @ V2
        if return_zt_v:
            W_out[s0:s1] = W
        Ws = W * (scale * w_arr[s0:s1, None]) if w_arr is not None else W * float(scale)
        if precision == 'float32':
            out2 += (X.T @ Ws.astype(np.float32)).astype(np.float64)
        else:
            out2 += X.T @ Ws
    res = out2[:, 0] if vec else out2
    return (res, W_out[:, 0] if vec else W_out) if return_zt_v else res
