"""
The four dense LAPACK/BLAS-3 calls the solvers spend their time in (Cholesky, its
inverse, triangular solves, symmetric products), on Fortran-ordered numpy arrays.

They go through Intel MKL when a libmkl_rt can be found, and through scipy's LAPACK
(usually OpenBLAS) otherwise.  This matters: on AVX-512 Xeons MKL's spotrf is ~2x and its
spotrs ~7x faster than the OpenBLAS bundled with the scipy wheels, and MPH itself is
linked against MKL.  `pip install mkl` is enough; set FASTGREML_MKL=/path/libmkl_rt.so
to point at a specific library or FASTGREML_MKL=0 to force scipy.
"""
import ctypes
import ctypes.util
import glob
import os
import site
import sys

import numpy as np
from scipy.linalg import blas as _blas, lapack as _lapack

_mkl = None
_tried = False
name = 'scipy'
_ci = ctypes.c_int


def _candidates():
    env = os.environ.get('FASTGREML_MKL', '')
    if env.lower() in ('0', 'off', 'no', 'false'):
        return []
    out = [env] if env else []
    dirs = [os.path.join(sys.prefix, 'lib'), os.path.join(sys.base_prefix, 'lib')]
    try:
        dirs.append(os.path.join(site.getuserbase(), 'lib'))
    except Exception:
        pass
    root = os.environ.get('MKLROOT')
    if root:
        dirs += [os.path.join(root, 'lib'), os.path.join(root, 'lib', 'intel64')]
    for d in dirs:
        out += sorted(glob.glob(os.path.join(d, 'libmkl_rt.so*')), reverse=True)
        out += glob.glob(os.path.join(d, 'libmkl_rt*.dylib'))
    f = ctypes.util.find_library('mkl_rt')
    if f:
        out.append(f)
    return out


def _selftest(lib):
    a = np.asfortranarray(np.array([[4, 0, 0], [2, 5, 0], [1, 3, 6]], dtype=np.float32))
    n, info = _ci(3), _ci(1)
    lib.spotrf_(b'L', ctypes.byref(n), a.ctypes.data_as(ctypes.c_void_p), ctypes.byref(n),
                ctypes.byref(info))
    return info.value == 0 and abs(float(a[0, 0]) - 2.0) < 1e-6 and abs(float(a[1, 0]) - 1.0) < 1e-6


def load():
    '''Find and initialise MKL (once).  Returns the backend name.'''
    global _mkl, _tried, name
    if _tried:
        return name
    _tried = True
    # the compute kernel uses GNU OpenMP; make MKL share that runtime instead of bringing
    # a second one (libiomp5) into the process
    os.environ.setdefault('MKL_THREADING_LAYER', 'GNU')
    os.environ.setdefault('MKL_INTERFACE_LAYER', 'LP64')
    for path in _candidates():
        try:
            lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            if _selftest(lib):
                _mkl, name = lib, 'MKL (%s)' % path
                break
        except (OSError, AttributeError):
            continue
    return name


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _check(A):
    if not (A.flags.f_contiguous and A.dtype in (np.float32, np.float64)):
        raise ValueError('expected a Fortran-ordered float32/float64 array')
    return 's' if A.dtype == np.float32 else 'd'


def potrf(A):
    '''Cholesky factor of the lower triangle of A, in place.  Returns LAPACK info.'''
    p = _check(A)
    if _mkl is not None:
        n, info = _ci(A.shape[0]), _ci(0)
        getattr(_mkl, p + 'potrf_')(b'L', ctypes.byref(n), _p(A), ctypes.byref(n), ctypes.byref(info))
        return info.value
    L, info = getattr(_lapack, p + 'potrf')(A, lower=1, overwrite_a=1)
    if info == 0 and not np.shares_memory(L, A):
        A[...] = L
    return info


def potri(A):
    '''Inverse (lower triangle) from the Cholesky factor held in A, in place.'''
    p = _check(A)
    if _mkl is not None:
        n, info = _ci(A.shape[0]), _ci(0)
        getattr(_mkl, p + 'potri_')(b'L', ctypes.byref(n), _p(A), ctypes.byref(n), ctypes.byref(info))
        return info.value
    inv, info = getattr(_lapack, p + 'potri')(A, lower=1, overwrite_c=1)
    if info == 0 and not np.shares_memory(inv, A):
        A[...] = inv
    return info


def potrs(L, B):
    '''Solve (L L') X = B for a Cholesky factor L (lower); B is not modified.'''
    p = _check(L)
    X = np.array(B, dtype=L.dtype, order='F', copy=True, ndmin=2)
    if B.ndim == 1:
        X = np.asfortranarray(X.T)
    if _mkl is not None:
        n, nrhs, info = _ci(L.shape[0]), _ci(X.shape[1]), _ci(0)
        getattr(_mkl, p + 'potrs_')(b'L', ctypes.byref(n), ctypes.byref(nrhs), _p(L), ctypes.byref(n),
                                    _p(X), ctypes.byref(n), ctypes.byref(info))
        if info.value != 0:
            raise np.linalg.LinAlgError('potrs failed')
        return X
    X, info = getattr(_lapack, p + 'potrs')(L, X, lower=1, overwrite_b=1)
    if info != 0:
        raise np.linalg.LinAlgError('potrs failed')
    return np.asfortranarray(X)


def symm(A, B):
    '''A @ B for a symmetric A given by its lower triangle.'''
    p = _check(A)
    B = np.asfortranarray(B, dtype=A.dtype)
    if B.ndim == 1:
        B = np.asfortranarray(B[:, None])
    if _mkl is not None:
        C = np.empty(B.shape, dtype=A.dtype, order='F')
        m, n = _ci(B.shape[0]), _ci(B.shape[1])
        ft = ctypes.c_float if p == 's' else ctypes.c_double
        one, zero = ft(1.0), ft(0.0)
        getattr(_mkl, p + 'symm_')(b'L', b'L', ctypes.byref(m), ctypes.byref(n), ctypes.byref(one),
                                   _p(A), ctypes.byref(m), _p(B), ctypes.byref(m), ctypes.byref(zero),
                                   _p(C), ctypes.byref(m))
        return C
    return getattr(_blas, p + 'symm')(1.0, A, B, lower=1)


def gemm(A, B, alpha=1.0, beta=0.0, C=None, transa='N', transb='N'):
    '''C <- alpha op(A) op(B) + beta C on column-major float32/float64 arrays (including
    row-sliced Fortran views with stride[0] == itemsize and leading dimension ld >= rows).'''
    p = 's' if A.dtype == np.float32 else 'd'
    ta, tb = transa.upper(), transb.upper()
    m = A.shape[0] if ta == 'N' else A.shape[1]
    k = A.shape[1] if ta == 'N' else A.shape[0]
    n = B.shape[1] if tb == 'N' else B.shape[0]
    if C is None:
        C = np.zeros((m, n), dtype=A.dtype, order='F')
        beta = 0.0
    if _mkl is not None and (A.strides[0] == A.itemsize and B.strides[0] == B.itemsize
                             and C.strides[0] == C.itemsize):
        lda = max(A.shape[0], A.strides[1] // A.itemsize)
        ldb = max(B.shape[0], B.strides[1] // B.itemsize)
        ldc = max(C.shape[0], C.strides[1] // C.itemsize)
        mi, ni, ki = _ci(m), _ci(n), _ci(k)
        ldai, ldbi, ldci = _ci(lda), _ci(ldb), _ci(ldc)
        ft = ctypes.c_float if p == 's' else ctypes.c_double
        av, bv = ft(alpha), ft(beta)
        getattr(_mkl, p + 'gemm_')(ta.encode('ascii'), tb.encode('ascii'),
                                   ctypes.byref(mi), ctypes.byref(ni), ctypes.byref(ki),
                                   ctypes.byref(av), _p(A), ctypes.byref(ldai),
                                   _p(B), ctypes.byref(ldbi),
                                   ctypes.byref(bv), _p(C), ctypes.byref(ldci))
        return C
    opA = A if ta == 'N' else A.T
    opB = B if tb == 'N' else B.T
    if beta == 0.0:
        np.matmul(opA, opB, out=C)
        if alpha != 1.0:
            C *= alpha
    else:
        if beta != 1.0:
            C *= beta
        C += (alpha * (opA @ opB)) if alpha != 1.0 else (opA @ opB)
    return C


def syevd(A):
    '''Eigendecomposition of the symmetric matrix whose lower triangle is in A (Fortran
    order); A is overwritten by the eigenvectors.  Returns the eigenvalues (ascending).'''
    p = _check(A)
    n = A.shape[0]
    if _mkl is not None:
        w = np.empty(n, dtype=A.dtype)
        nn, info, m1 = _ci(n), _ci(0), _ci(-1)
        wq, iq = np.empty(1, dtype=A.dtype), np.empty(1, dtype=np.int32)
        f = getattr(_mkl, p + 'syevd_')
        f(b'V', b'L', ctypes.byref(nn), _p(A), ctypes.byref(nn), _p(w), _p(wq), ctypes.byref(m1),
          _p(iq), ctypes.byref(m1), ctypes.byref(info))
        lwork = max(int(wq[0]) + 1, 1 + 6 * n + 2 * n * n)
        liwork = max(int(iq[0]), 3 + 5 * n)
        if lwork < 2 ** 31:                       # LP64 interface: workspace length is an int
            work, iwork = np.empty(lwork, dtype=A.dtype), np.empty(liwork, dtype=np.int32)
            lw, li = _ci(lwork), _ci(liwork)
            f(b'V', b'L', ctypes.byref(nn), _p(A), ctypes.byref(nn), _p(w), _p(work), ctypes.byref(lw),
              _p(iwork), ctypes.byref(li), ctypes.byref(info))
            if info.value != 0:
                raise np.linalg.LinAlgError('syevd failed (info = %d)' % info.value)
            return w
    from scipy.linalg import eigh
    # only the lower triangle of A is defined: do not let scipy scan the rest for NaNs
    w, V = eigh(A, lower=True, overwrite_a=True, driver='evd' if n < 32000 else 'evr', check_finite=False)
    A[...] = V
    return w


def independent_columns(A, rtol=1e-10):
    """Boolean mask of the columns of A that are linearly independent of the kept columns
    before them (|R_jj| > rtol * ||a_j|| in the unpivoted QR).  Re-factor A[:, mask]: the
    Q columns of a rank-deficient factorization at kept positions need not span col(A).
    Same as falconer._linalg.independent_columns (fastgreml is a standalone package)."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] == 0:
        return np.zeros(A.shape[1] if A.ndim == 2 else 0, dtype=bool)
    k = min(A.shape)
    R = np.linalg.qr(A, mode='r')
    d = np.zeros(A.shape[1])
    d[:k] = np.abs(np.diag(R))[:k]
    norms = np.linalg.norm(A, axis=0)
    return (norms > 0) & (d > rtol * norms)


def orthonormal_basis(A, rtol=1e-10):
    """(Q, R, keep): orthonormal basis of col(A) from its independent columns, with
    A[:, keep] = Q R."""
    A = np.asarray(A, dtype=np.float64)
    keep = independent_columns(A, rtol)
    if not keep.any():
        return np.zeros((A.shape[0], 0)), np.zeros((0, 0)), keep
    Q, R = np.linalg.qr(A[:, keep])
    return Q, R, keep
