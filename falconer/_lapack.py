"""Unified BLAS / LAPACK dispatcher and C function pointer loader for falconer.

Prefers Intel MKL (`libmkl_rt`) when available and self-tested, and falls back
gracefully to SciPy's `cython_blas` / `cython_lapack` (typically OpenBLAS).

Exposes two layers on top of the same LP64 Fortran-ABI backend:
1. Raw C function pointers (`get_ptr`, `c_ptr`, `c_pointers`) for C kernels
   (`_bedops.c`, `_gwas.c`, `_pca.c`, etc.): `spotrf`, `dpotrf`, `strsm`,
   `dtrsm`, `sgemm`, `dgemm`, `ssyrk`, `dsyrk`, `ssyevd`, `dsyevd` (plus
   `spotri`, `dpotri`, `spotrs`, `dpotrs`, `ssymm`, `dsymm`, `strtrs`,
   `dtrtrs`, `sgemv`, `dgemv`, `sdot`, `ddot`).
2. Python wrappers (`potrf`, `potri`, `potrs`, `trsm`, `gemm`, `syrk`, `symm`,
   `syevd`) operating on Fortran-ordered `float32` / `float64` NumPy arrays.

Environment variables:
- `FALCONER_MKL=0` (or `FASTGREML_MKL=0`): disable MKL discovery and force SciPy.
- `FALCONER_MKL=/path/to/libmkl_rt.so` (or `FASTGREML_MKL=...`): try that library first.
"""
import ctypes
import ctypes.util
import glob
import os
import site
import sys

import numpy as np

__all__ = [
    'CORE_ROUTINES',
    'load',
    'backend',
    'has_mkl',
    'get_ptr',
    'c_ptr',
    'c_pointers',
    'potrf',
    'potri',
    'potrs',
    'trsm',
    'gemm',
    'syrk',
    'symm',
    'syevd',
]

CORE_ROUTINES = (
    'spotrf', 'dpotrf',
    'strsm', 'dtrsm',
    'sgemm', 'dgemm',
    'ssyrk', 'dsyrk',
    'ssyevd', 'dsyevd',
)

_BLAS_ROUTINES = (
    'sgemm', 'dgemm',
    'strsm', 'dtrsm',
    'ssyrk', 'dsyrk',
    'ssymm', 'dsymm',
    'sgemv', 'dgemv',
    'sdot', 'ddot',
)

_LAPACK_ROUTINES = (
    'spotrf', 'dpotrf',
    'spotri', 'dpotri',
    'spotrs', 'dpotrs',
    'ssyevd', 'dsyevd',
    'strtrs', 'dtrtrs',
)

_ci = ctypes.c_int
_mkl = None
_tried = False
_backend_name = 'scipy'
_ptrs = {}
_keepalive = []


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def _capsule_ptr(cap):
    api = ctypes.pythonapi
    api.PyCapsule_GetName.restype = ctypes.c_char_p
    api.PyCapsule_GetName.argtypes = [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    name = api.PyCapsule_GetName(cap)
    ptr = api.PyCapsule_GetPointer(cap, name)
    if not ptr:
        raise RuntimeError('null PyCapsule pointer for %r' % (name,))
    return int(ptr)


def _mkl_candidates():
    env = os.environ.get('FALCONER_MKL', os.environ.get('FASTGREML_MKL', ''))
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
    found = ctypes.util.find_library('mkl_rt')
    if found:
        out.append(found)
    return out


def _selftest_mkl(lib):
    # Verify LP64 Fortran ABI on spotrf_ and sgemm_ before accepting MKL.
    a = np.asfortranarray(np.array([[4, 0, 0], [2, 5, 0], [1, 3, 6]], dtype=np.float32))
    n, info = _ci(3), _ci(1)
    lib.spotrf_(b'L', ctypes.byref(n), _p(a), ctypes.byref(n), ctypes.byref(info))
    if not (info.value == 0 and abs(float(a[0, 0]) - 2.0) < 1e-6 and abs(float(a[1, 0]) - 1.0) < 1e-6):
        return False
    x = np.asfortranarray(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    y = np.asfortranarray(np.array([[2.0, 0.0], [1.0, 2.0]], dtype=np.float32))
    z = np.zeros((2, 2), dtype=np.float32, order='F')
    m2 = _ci(2)
    one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
    lib.sgemm_(b'N', b'N', ctypes.byref(m2), ctypes.byref(m2), ctypes.byref(m2),
               ctypes.byref(one), _p(x), ctypes.byref(m2), _p(y), ctypes.byref(m2),
               ctypes.byref(zero), _p(z), ctypes.byref(m2))
    return bool(np.allclose(z, x @ y, atol=1e-5))


def _populate_ptrs():
    _ptrs.clear()
    _keepalive.clear()
    all_names = _BLAS_ROUTINES + _LAPACK_ROUTINES
    if _mkl is not None:
        _keepalive.append(_mkl)
        for nm in all_names:
            fn = getattr(_mkl, nm + '_', None)
            if fn is not None:
                _ptrs[nm] = int(ctypes.cast(fn, ctypes.c_void_p).value)
    # Fill any remaining routines (or all of them when MKL is absent) from SciPy.
    from scipy.linalg import cython_blas, cython_lapack
    _keepalive.extend([cython_blas, cython_lapack])
    for nm in _BLAS_ROUTINES:
        if nm not in _ptrs and nm in cython_blas.__pyx_capi__:
            _ptrs[nm] = _capsule_ptr(cython_blas.__pyx_capi__[nm])
    for nm in _LAPACK_ROUTINES:
        if nm not in _ptrs and nm in cython_lapack.__pyx_capi__:
            _ptrs[nm] = _capsule_ptr(cython_lapack.__pyx_capi__[nm])


def load(force=False):
    """Discover and initialize the BLAS/LAPACK backend once. Returns backend name."""
    global _mkl, _tried, _backend_name
    if _tried and not force:
        return _backend_name
    _tried = True
    _mkl = None
    _backend_name = 'scipy'
    # Share GNU OpenMP runtime with compiled C kernels rather than loading libiomp5.
    os.environ.setdefault('MKL_THREADING_LAYER', 'GNU')
    os.environ.setdefault('MKL_INTERFACE_LAYER', 'LP64')
    for path in _mkl_candidates():
        try:
            lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            if _selftest_mkl(lib):
                _mkl = lib
                _backend_name = 'MKL (%s)' % path
                break
        except (OSError, AttributeError):
            continue
    _populate_ptrs()
    return _backend_name


def backend():
    """Name of the active backend ('MKL (...)' or 'scipy')."""
    load()
    return _backend_name


def has_mkl():
    """True when Intel MKL is loaded and active."""
    load()
    return _mkl is not None


def get_ptr(name):
    """Integer C function pointer (Fortran LP64 ABI) for a BLAS/LAPACK routine."""
    load()
    if name not in _ptrs:
        raise KeyError('unknown or unavailable BLAS/LAPACK routine: %r' % (name,))
    return _ptrs[name]


def c_ptr(name):
    """ctypes.c_void_p wrapping the Fortran LP64 ABI C pointer for `name`."""
    return ctypes.c_void_p(get_ptr(name))


def c_pointers(names=CORE_ROUTINES):
    """Dict mapping each routine name in `names` to its integer C function pointer."""
    load()
    return {nm: get_ptr(nm) for nm in names}


def _check_f(A, name='A'):
    if not (isinstance(A, np.ndarray) and A.ndim == 2 and A.flags.f_contiguous
            and A.dtype in (np.float32, np.float64)):
        raise ValueError('%s must be a 2-D Fortran-ordered float32 or float64 array' % name)
    return 's' if A.dtype == np.float32 else 'd'


def _uplo(lower):
    return b'L' if lower else b'U'


def _trans_b(t):
    t = str(t).upper()
    if t not in ('N', 'T', 'C'):
        raise ValueError('trans must be N, T, or C, got %r' % (t,))
    return t.encode('ascii')


def potrf(A, lower=True):
    """Cholesky factorization of the lower (or upper) triangle of A, in place. Returns info."""
    load()
    p = _check_f(A)
    if A.shape[0] != A.shape[1]:
        raise ValueError('potrf requires a square matrix, got %s' % (A.shape,))
    if _mkl is not None:
        n, info = _ci(A.shape[0]), _ci(0)
        getattr(_mkl, p + 'potrf_')(_uplo(lower), ctypes.byref(n), _p(A), ctypes.byref(n),
                                    ctypes.byref(info))
        return info.value
    from scipy.linalg import lapack as _lapack
    L, info = getattr(_lapack, p + 'potrf')(A, lower=int(bool(lower)), overwrite_a=1)
    if info == 0 and not np.shares_memory(L, A):
        A[...] = L
    return int(info)


def potri(A, lower=True):
    """Symmetric inverse from Cholesky factor held in A, in place. Returns info."""
    load()
    p = _check_f(A)
    if A.shape[0] != A.shape[1]:
        raise ValueError('potri requires a square matrix, got %s' % (A.shape,))
    if _mkl is not None:
        n, info = _ci(A.shape[0]), _ci(0)
        getattr(_mkl, p + 'potri_')(_uplo(lower), ctypes.byref(n), _p(A), ctypes.byref(n),
                                    ctypes.byref(info))
        return info.value
    from scipy.linalg import lapack as _lapack
    inv, info = getattr(_lapack, p + 'potri')(A, lower=int(bool(lower)), overwrite_c=1)
    if info == 0 and not np.shares_memory(inv, A):
        A[...] = inv
    return int(info)


def potrs(L, B, lower=True):
    """Solve (L L') X = B (lower=True) or (U' U) X = B (lower=False); B is not modified."""
    load()
    p = _check_f(L, 'L')
    X = np.array(B, dtype=L.dtype, order='F', copy=True, ndmin=2)
    if np.ndim(B) == 1:
        X = np.asfortranarray(X.T)
    if _mkl is not None:
        n, nrhs, info = _ci(L.shape[0]), _ci(X.shape[1]), _ci(0)
        getattr(_mkl, p + 'potrs_')(_uplo(lower), ctypes.byref(n), ctypes.byref(nrhs),
                                    _p(L), ctypes.byref(n), _p(X), ctypes.byref(n),
                                    ctypes.byref(info))
        if info.value != 0:
            raise np.linalg.LinAlgError('potrs failed (info = %d)' % info.value)
        return X
    from scipy.linalg import lapack as _lapack
    X, info = getattr(_lapack, p + 'potrs')(L, X, lower=int(bool(lower)), overwrite_b=1)
    if info != 0:
        raise np.linalg.LinAlgError('potrs failed (info = %d)' % info)
    return np.asfortranarray(X)


def trsm(A, B, side='L', lower=True, transa='N', diag='N', alpha=1.0, overwrite_b=False):
    """Solve op(A) X = alpha B (side='L') or X op(A) = alpha B (side='R') for triangular A."""
    load()
    p = _check_f(A, 'A')
    side_u = str(side).upper()
    diag_u = str(diag).upper()
    if side_u not in ('L', 'R'):
        raise ValueError("side must be 'L' or 'R'")
    if diag_u not in ('N', 'U'):
        raise ValueError("diag must be 'N' or 'U'")
    if overwrite_b and isinstance(B, np.ndarray) and B.ndim == 2 and B.flags.f_contiguous and B.dtype == A.dtype:
        X = B
    else:
        X = np.array(B, dtype=A.dtype, order='F', copy=True, ndmin=2)
        if np.ndim(B) == 1:
            X = np.asfortranarray(X.T)
    if _mkl is not None:
        m, n = _ci(X.shape[0]), _ci(X.shape[1])
        lda = _ci(A.shape[0])
        ft = ctypes.c_float if p == 's' else ctypes.c_double
        a_val = ft(alpha)
        getattr(_mkl, p + 'trsm_')(
            side_u.encode('ascii'), _uplo(lower), _trans_b(transa), diag_u.encode('ascii'),
            ctypes.byref(m), ctypes.byref(n), ctypes.byref(a_val),
            _p(A), ctypes.byref(lda), _p(X), ctypes.byref(m),
        )
        return X
    from scipy.linalg import blas as _blas
    ta = {'N': 0, 'T': 1, 'C': 2}[str(transa).upper()]
    res = getattr(_blas, p + 'trsm')(
        alpha, A, X, side=int(side_u == 'R'), lower=int(bool(lower)),
        trans_a=ta, diag=int(diag_u == 'U'), overwrite_b=1,
    )
    if overwrite_b and not np.shares_memory(res, X):
        X[...] = res
        return X
    return np.asfortranarray(res)


def gemm(A, B, alpha=1.0, beta=0.0, C=None, transa='N', transb='N', overwrite_c=False):
    """C <- alpha op(A) op(B) + beta C on Fortran-ordered float32/float64 matrices."""
    load()
    p = _check_f(A, 'A')
    if _check_f(B, 'B') != p:
        raise ValueError('A and B must have the same dtype')
    ta, tb = str(transa).upper(), str(transb).upper()
    m = A.shape[0] if ta == 'N' else A.shape[1]
    k = A.shape[1] if ta == 'N' else A.shape[0]
    kb = B.shape[0] if tb == 'N' else B.shape[1]
    n = B.shape[1] if tb == 'N' else B.shape[0]
    if k != kb:
        raise ValueError('inner dimensions do not match: %d vs %d' % (k, kb))
    if C is None:
        out = np.zeros((m, n), dtype=A.dtype, order='F')
        beta = 0.0
    else:
        if _check_f(C, 'C') != p or C.shape != (m, n):
            raise ValueError('C must be Fortran-ordered (%d, %d) %s' % (m, n, A.dtype))
        out = C if overwrite_c else C.copy(order='F')
    if _mkl is not None:
        mi, ni, ki = _ci(m), _ci(n), _ci(k)
        lda, ldb, ldc = _ci(A.shape[0]), _ci(B.shape[0]), _ci(out.shape[0])
        ft = ctypes.c_float if p == 's' else ctypes.c_double
        av, bv = ft(alpha), ft(beta)
        getattr(_mkl, p + 'gemm_')(
            _trans_b(ta), _trans_b(tb),
            ctypes.byref(mi), ctypes.byref(ni), ctypes.byref(ki),
            ctypes.byref(av), _p(A), ctypes.byref(lda),
            _p(B), ctypes.byref(ldb),
            ctypes.byref(bv), _p(out), ctypes.byref(ldc),
        )
        return out
    from scipy.linalg import blas as _blas
    tmap = {'N': 0, 'T': 1, 'C': 2}
    res = getattr(_blas, p + 'gemm')(
        alpha, A, B, beta=beta, c=out,
        trans_a=tmap[ta], trans_b=tmap[tb], overwrite_c=1,
    )
    if C is not None and overwrite_c and not np.shares_memory(res, out):
        out[...] = res
        return out
    return np.asfortranarray(res)


def syrk(A, alpha=1.0, beta=0.0, C=None, lower=True, trans='N', overwrite_c=False):
    """Symmetric rank-k update: C <- alpha A A' + beta C (trans='N') or alpha A' A + beta C."""
    load()
    p = _check_f(A, 'A')
    tr = str(trans).upper()
    if tr not in ('N', 'T', 'C'):
        raise ValueError('trans must be N, T, or C')
    n = A.shape[0] if tr == 'N' else A.shape[1]
    k = A.shape[1] if tr == 'N' else A.shape[0]
    if C is None:
        out = np.zeros((n, n), dtype=A.dtype, order='F')
        beta = 0.0
    else:
        if _check_f(C, 'C') != p or C.shape != (n, n):
            raise ValueError('C must be Fortran-ordered (%d, %d) %s' % (n, n, A.dtype))
        out = C if overwrite_c else C.copy(order='F')
    if _mkl is not None:
        ni, ki, lda, ldc = _ci(n), _ci(k), _ci(A.shape[0]), _ci(out.shape[0])
        ft = ctypes.c_float if p == 's' else ctypes.c_double
        av, bv = ft(alpha), ft(beta)
        getattr(_mkl, p + 'syrk_')(
            _uplo(lower), _trans_b(tr), ctypes.byref(ni), ctypes.byref(ki),
            ctypes.byref(av), _p(A), ctypes.byref(lda),
            ctypes.byref(bv), _p(out), ctypes.byref(ldc),
        )
        return out
    from scipy.linalg import blas as _blas
    res = getattr(_blas, p + 'syrk')(
        alpha, A, beta=beta, c=out, trans=int(tr != 'N'),
        lower=int(bool(lower)), overwrite_c=1,
    )
    if C is not None and overwrite_c and not np.shares_memory(res, out):
        out[...] = res
        return out
    return np.asfortranarray(res)


def symm(A, B, lower=True, alpha=1.0):
    """alpha * A @ B for symmetric A given by its lower (or upper) triangle."""
    load()
    p = _check_f(A, 'A')
    B = np.asfortranarray(B, dtype=A.dtype)
    if B.ndim == 1:
        B = np.asfortranarray(B[:, None])
    if _mkl is not None:
        C = np.empty(B.shape, dtype=A.dtype, order='F')
        m, n = _ci(B.shape[0]), _ci(B.shape[1])
        ft = ctypes.c_float if p == 's' else ctypes.c_double
        av, zero = ft(alpha), ft(0.0)
        getattr(_mkl, p + 'symm_')(
            b'L', _uplo(lower), ctypes.byref(m), ctypes.byref(n), ctypes.byref(av),
            _p(A), ctypes.byref(m), _p(B), ctypes.byref(m), ctypes.byref(zero),
            _p(C), ctypes.byref(m),
        )
        return C
    from scipy.linalg import blas as _blas
    return np.asfortranarray(getattr(_blas, p + 'symm')(alpha, A, B, lower=int(bool(lower))))


def syevd(A, lower=True):
    """Symmetric eigendecomposition of A (lower/upper triangle); overwrites A with eigenvectors.
    Returns ascending eigenvalues."""
    load()
    p = _check_f(A, 'A')
    if A.shape[0] != A.shape[1]:
        raise ValueError('syevd requires a square matrix, got %s' % (A.shape,))
    n = A.shape[0]
    if _mkl is not None:
        w = np.empty(n, dtype=A.dtype)
        nn, info, m1 = _ci(n), _ci(0), _ci(-1)
        wq, iq = np.empty(1, dtype=A.dtype), np.empty(1, dtype=np.int32)
        f = getattr(_mkl, p + 'syevd_')
        uplo = _uplo(lower)
        f(b'V', uplo, ctypes.byref(nn), _p(A), ctypes.byref(nn), _p(w),
          _p(wq), ctypes.byref(m1), _p(iq), ctypes.byref(m1), ctypes.byref(info))
        lwork = max(int(wq[0]) + 1, 1 + 6 * n + 2 * n * n)
        liwork = max(int(iq[0]), 3 + 5 * n)
        if lwork < (1 << 31):
            work = np.empty(lwork, dtype=A.dtype)
            iwork = np.empty(liwork, dtype=np.int32)
            lw, li = _ci(lwork), _ci(liwork)
            f(b'V', uplo, ctypes.byref(nn), _p(A), ctypes.byref(nn), _p(w),
              _p(work), ctypes.byref(lw), _p(iwork), ctypes.byref(li), ctypes.byref(info))
            if info.value != 0:
                raise np.linalg.LinAlgError('syevd failed (info = %d)' % info.value)
            return w
    from scipy.linalg import eigh
    w, V = eigh(A, lower=bool(lower), overwrite_a=True,
                driver='evd' if n < 32000 else 'evr', check_finite=False)
    A[...] = V
    return w
