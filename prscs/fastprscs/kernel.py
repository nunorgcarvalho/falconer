"""
Loader for the C kernel (compiled on first use) and the glue that makes its arithmetic the
reference implementation's:

* BLAS / LAPACK: the kernel calls dpotrf / dtrtrs through the function pointers SciPy
  exports (scipy.linalg.cython_lapack) - the routines scipy.linalg.cholesky and
  solve_triangular end up in - and dgemv / ddot of the library NumPy's np.dot uses.
* random numbers: `check()` verifies on this machine that the kernel's copies of NumPy's
  legacy normal and gamma generators reproduce NumPy bit for bit; if they do not (NumPy
  built with fused multiply-adds, say) the sampler falls back to drawing them with NumPy.
"""
import contextlib
import ctypes
import glob
import hashlib
import os
import subprocess
import sys
import sysconfig
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, '_kernel.c')

c_double_p = ctypes.POINTER(ctypes.c_double)
c_int64_p = ctypes.POINTER(ctypes.c_int64)
c_uint32_p = ctypes.POINTER(ctypes.c_uint32)
c_int32_p = ctypes.POINTER(ctypes.c_int32)

_lib = None
status = {}


class RngState(ctypes.Structure):
    _fields_ = [('key', ctypes.c_uint32 * 624), ('pos', ctypes.c_int32),
                ('has_gauss', ctypes.c_int32), ('gauss', ctypes.c_double)]


_OPENBLAS = None


def _openblas_libs():
    """[(file name, get_num_threads or None, set_num_threads)] of the OpenBLAS copies bundled
    with NumPy and SciPy (found once per process)."""
    global _OPENBLAS
    if _OPENBLAS is None:
        import scipy
        found = []
        for mod in (np, scipy):
            base = os.path.dirname(os.path.dirname(os.path.abspath(mod.__file__)))
            libs = glob.glob(os.path.join(base, mod.__name__ + '.libs', '*openblas*')) + \
                glob.glob(os.path.join(base, mod.__name__, '.dylibs', '*openblas*'))
            for path in libs:
                try:
                    lib = ctypes.CDLL(path)
                except OSError:
                    continue
                for name in ('scipy_openblas_set_num_threads64_', 'scipy_openblas_set_num_threads',
                             'openblas_set_num_threads64_', 'openblas_set_num_threads'):
                    if hasattr(lib, name):
                        get = name.replace('set_num_threads', 'get_num_threads')
                        found.append((os.path.basename(path), getattr(lib, get, None), getattr(lib, name)))
                        break
        _OPENBLAS = found
    return _OPENBLAS


def limit_blas_threads():
    """One BLAS thread for the rest of the process (what the kernel used to do on loading).
    The kernel no longer calls this: it uses the scoped `serial_blas()` around each call."""
    done = []
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(1, user_api='blas')
        done.append('threadpoolctl')
    except Exception:
        pass
    for name, _, set_n in _openblas_libs():
        set_n(ctypes.c_int(1))
        done.append(name)
    return done


@contextlib.contextmanager
def serial_blas():
    """One BLAS thread for the duration of a `with` block; the previous limits are restored
    on exit (also on an exception).

    The kernel parallelizes over blocks and chains itself, and PRS-CS's numbers are only
    reproducible for a fixed BLAS thread count (OpenBLAS's threaded dpotrf rounds differently
    from its serial one), so every call that reaches BLAS or LAPACK (`check`, the SVD
    projection of the LD blocks, the sampler) runs inside this.  Scoping it, rather than
    limiting the process once, leaves the BLAS of a program that embeds the sampler as it was.
    The command-line tool sets *_NUM_THREADS=1 before NumPy loads, so there it changes
    nothing.  Uses threadpoolctl when it is installed, and sets the OpenBLAS bundled with
    NumPy and SciPy directly in any case.  Not thread-safe: BLAS limits are process-wide."""
    done = []
    restore = []
    with contextlib.ExitStack() as stack:
        try:
            import threadpoolctl
            stack.enter_context(threadpoolctl.threadpool_limits(1, user_api='blas'))
            done.append('threadpoolctl')
        except Exception:
            pass
        try:
            for name, get_n, set_n in _openblas_libs():
                if get_n is None:                # cannot be restored: leave it alone
                    continue
                restore.append((set_n, int(get_n())))
                set_n(ctypes.c_int(1))
                done.append(name)
            status.setdefault('blas_threads', list(done))
            yield done
        finally:
            for set_n, old in reversed(restore):
                set_n(ctypes.c_int(max(1, old)))


def _capsule_ptr(cap):
    api = ctypes.pythonapi
    api.PyCapsule_GetName.restype = ctypes.c_char_p
    api.PyCapsule_GetName.argtypes = [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return api.PyCapsule_GetPointer(cap, api.PyCapsule_GetName(cap))


def _numpy_cblas():
    """(dgemv, ddot, mode, name, handle) of the CBLAS that NumPy's np.dot is linked to.

    dlsym() on the handle of NumPy's own extension module searches that module's dependencies,
    which finds the right library whether it is the OpenBLAS bundled in a wheel
    (scipy_cblas_dgemv64_), conda's libcblas, Accelerate or a system BLAS."""
    try:
        import numpy._core._multiarray_umath as mm
    except ImportError:
        import numpy.core._multiarray_umath as mm
    try:
        lib = ctypes.CDLL(mm.__file__)
    except OSError:
        return None
    for gemv, dot, gemm, mode in (
            ('scipy_cblas_dgemv64_', 'scipy_cblas_ddot64_', 'scipy_cblas_dgemm64_', 1),
            ('cblas_dgemv64_', 'cblas_ddot64_', 'cblas_dgemm64_', 1),
            ('cblas_dgemv$NEWLAPACK$ILP64', 'cblas_ddot$NEWLAPACK$ILP64', 'cblas_dgemm$NEWLAPACK$ILP64', 1),
            ('cblas_dgemv_64', 'cblas_ddot_64', 'cblas_dgemm_64', 1),
            ('scipy_cblas_dgemv', 'scipy_cblas_ddot', 'scipy_cblas_dgemm', 2),
            ('cblas_dgemv$NEWLAPACK', 'cblas_ddot$NEWLAPACK', 'cblas_dgemm$NEWLAPACK', 2),
            ('cblas_dgemv', 'cblas_ddot', 'cblas_dgemm', 2)):
        try:
            g, d, mm_ = getattr(lib, gemv), getattr(lib, dot), getattr(lib, gemm)
        except AttributeError:
            continue
        return (ctypes.cast(g, ctypes.c_void_p).value, ctypes.cast(d, ctypes.c_void_p).value,
                mode, gemv, lib, ctypes.cast(mm_, ctypes.c_void_p).value)
    return None


def _compile():
    cc = os.environ.get('CC') or sysconfig.get_config_var('CC') or 'cc'
    cc = cc.split()[0]
    with open(_SRC, 'rb') as f:
        tag = hashlib.sha1(f.read() + sys.platform.encode()).hexdigest()[:12]
    ext = '.dylib' if sys.platform == 'darwin' else '.so'
    for d in (_HERE, os.path.join(tempfile.gettempdir(), 'fastprscs-' + str(os.getuid()))):
        so = os.path.join(d, '_kernel-%s%s' % (tag, ext))
        if os.path.exists(so):
            return so
        try:
            os.makedirs(d, exist_ok=True)
            tmp = so + '.%d.tmp' % os.getpid()
            # -ffp-contract=off and no -ffast-math / -march: IEEE arithmetic in source order
            cmd = [cc, '-O3', '-fPIC', '-shared', '-ffp-contract=off', '-fno-fast-math', '-pthread',
                   _SRC, '-o', tmp, '-lm']
            subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            os.replace(tmp, so)
            return so
        except (OSError, subprocess.CalledProcessError):
            continue
    raise RuntimeError('fastprscs: could not compile %s (a C compiler is required; set CC)' % _SRC)


def lib():
    global _lib
    if _lib is not None:
        return _lib
    L = ctypes.CDLL(_compile())
    vp, i64, dbl, cint = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_int
    L.fp_set_lapack.argtypes = [vp, vp, vp, vp, cint]
    L.fp_set_fast_la.argtypes = [vp, vp, vp, vp, vp, vp]
    L.fp_rng_fill.argtypes = [ctypes.POINTER(RngState), cint, dbl, i64, c_double_p]
    L.fp_gig_fill.argtypes = [ctypes.POINTER(RngState), dbl, c_double_p, c_double_p, i64, c_double_p]
    L.fp_gig_p05_fill.argtypes = [ctypes.c_uint64, c_double_p, c_double_p, i64, c_double_p]
    L.fp_ld_new.restype = vp
    L.fp_ld_new.argtypes = [i64, c_double_p]
    L.fp_ld_new_ex.restype = vp
    L.fp_ld_new_ex.argtypes = [i64, c_double_p, vp, i64, cint]
    L.fp_ld_new_lr.restype = vp
    L.fp_ld_new_lr.argtypes = [i64, c_double_p, vp, vp, i64, cint]
    L.fp_ld_free.argtypes = [vp]
    L.fp_chain_new.restype = vp
    L.fp_chain_new.argtypes = [i64, i64, c_int64_p, ctypes.POINTER(vp), c_double_p,
                               dbl, dbl, dbl, cint, dbl, i64, i64, i64, dbl, i64,
                               c_uint32_p, cint, cint, dbl, c_double_p, c_double_p, c_double_p]
    L.fp_chain_free.argtypes = [vp]
    L.fp_chain_ptr.restype = c_double_p
    L.fp_chain_ptr.argtypes = [vp, cint]
    L.fp_chain_get.argtypes = [vp, c_double_p]
    L.fp_chain_rng.argtypes = [vp, cint, c_uint32_p, c_int32_p]
    L.fp_chain_set.argtypes = [vp, cint, dbl]
    L.fp_run.restype = cint
    L.fp_run.argtypes = [ctypes.POINTER(vp), i64, cint]
    L.fp_step_blocks.restype = cint
    L.fp_step_blocks.argtypes = [vp, cint]
    L.fp_step_a.argtypes = [vp]
    L.fp_step_b.argtypes = [vp]

    from scipy.linalg import cython_blas, cython_lapack
    potrf = _capsule_ptr(cython_lapack.__pyx_capi__['dpotrf'])
    trtrs = _capsule_ptr(cython_lapack.__pyx_capi__['dtrtrs'])
    L.fp_set_blas3.argtypes = [vp, vp]
    L.fp_set_blas3(_capsule_ptr(cython_blas.__pyx_capi__['dtrsm']), _capsule_ptr(cython_blas.__pyx_capi__['dsyrk']))
    L.fp_bench_chol.restype = dbl
    L.fp_bench_chol.argtypes = [cint, c_double_p, c_double_p, cint, cint, cint]
    nb = _numpy_cblas()
    L.fp_set_psd.argtypes = [vp, vp, cint]
    L.fp_psd_blocks.argtypes = [i64, ctypes.POINTER(c_double_p), c_int64_p, c_int64_p, c_int32_p, cint, dbl]
    L.fp_psd_eigh_blocks.argtypes = [i64, ctypes.POINTER(c_double_p), c_int64_p, ctypes.POINTER(vp),
                                     c_int64_p, c_int32_p, cint, dbl]
    L.fp_psd_eigh_blocks_lr.argtypes = [i64, ctypes.POINTER(c_double_p), c_int64_p, ctypes.POINTER(vp),
                                        ctypes.POINTER(vp), c_int64_p, c_int32_p, cint, dbl, dbl, cint]
    L.fp_set_fast_la(
        _capsule_ptr(cython_lapack.__pyx_capi__['spotrf']),
        _capsule_ptr(cython_lapack.__pyx_capi__['strtrs']),
        _capsule_ptr(cython_blas.__pyx_capi__['strsm']),
        _capsule_ptr(cython_blas.__pyx_capi__['ssyrk']),
        _capsule_ptr(cython_lapack.__pyx_capi__['dsyevd']),
        _capsule_ptr(cython_blas.__pyx_capi__['dgemv']),
    )
    status['psd_eigh_c'] = True
    status['fast_f32'] = True
    status['psd_c'] = False
    if nb is not None:
        from scipy.linalg import lapack as _lp
        if not getattr(_lp, 'HAS_ILP64', False):      # scipy.linalg.svd then calls the LP64 dgesdd we bind
            L.fp_set_psd(_capsule_ptr(cython_lapack.__pyx_capi__['dgesdd']), nb[5], nb[2])
            status['psd_c'] = True
    if nb is not None:
        L.fp_set_lapack(potrf, trtrs, nb[0], nb[1], nb[2])
        status['dot_blas'] = "NumPy's CBLAS (%s)" % nb[3]
        L._keep = nb[4]
    else:
        L.fp_set_lapack(potrf, trtrs, _capsule_ptr(cython_blas.__pyx_capi__['dgemv']),
                        _capsule_ptr(cython_blas.__pyx_capi__['ddot']), 0)
        status['dot_blas'] = "SciPy's BLAS"
    _lib = L
    return L


def dptr(a):
    return a.ctypes.data_as(c_double_p)


def rng_state(rs):
    """ctypes copy of a RandomState's MT19937 state."""
    st = rs.get_state(legacy=True)
    s = RngState()
    ctypes.memmove(s.key, np.ascontiguousarray(st[1], dtype=np.uint32).ctypes.data, 624 * 4)
    s.pos, s.has_gauss, s.gauss = int(st[2]), int(st[3]), float(st[4])
    return s


def check(force=False):
    """Does the kernel reproduce NumPy's legacy stream, and np.dot's quadratic form, bit for bit
    on this machine?  -> dict(rng_exact, quad_exact).  Cheap (a few ms); run once per process."""
    if 'rng_exact' in status and not force:
        return status
    L = lib()
    with serial_blas():
        return _check(L)


def _check(L):
    ok = True
    rs = np.random.RandomState(20190416)
    s = rng_state(rs)
    plan = [(0, 0.0, 2001), (1, 0.0, 20001), (2, 1.5, 20000), (1, 0.0, 3), (2, 250000.5, 2000),
            (2, 1.0, 2000), (2, 0.6, 4000), (2, 100.25, 2000), (0, 0.0, 7), (1, 0.0, 10)]
    for what, shape, n in plan:
        ref = (rs.random_sample(n) if what == 0 else rs.standard_normal(n) if what == 1
               else rs.standard_gamma(shape, n))
        out = np.empty(n)
        L.fp_rng_fill(ctypes.byref(s), what, shape, n, dptr(out))
        ok = ok and bool(np.array_equal(ref, out))
    st = rs.get_state(legacy=True)
    ok = ok and int(st[2]) == s.pos and bool(np.array_equal(st[1], np.frombuffer(s.key, dtype=np.uint32)))
    status['rng_exact'] = ok

    # beta' (D + diag) beta through the kernel's dgemv/ddot against np.dot(np.dot(b.T, A), b)
    rr = np.random.RandomState(7)
    okq = True
    for m in (2, 3, 5, 8, 17, 33, 64, 100, 257, 700):
        A = rr.standard_normal((m, m))
        b = rr.standard_normal((m, 1))
        ref = float(np.dot(np.dot(b.T, A), b)[0, 0])
        got = _quad(L, A, b)
        okq = okq and (ref == got)
    status['quad_exact'] = okq
    return status


def _quad(L, A, b):
    """The kernel's quadratic form for a plain matrix (test helper): one block, psi = inf."""
    m = A.shape[0]
    A = np.ascontiguousarray(A, dtype=np.float64)
    y = np.empty(m)
    bb = np.ascontiguousarray(b[:, 0])
    L.fp_test_quad.restype = ctypes.c_double
    L.fp_test_quad.argtypes = [ctypes.c_int64, c_double_p, c_double_p, c_double_p]
    return float(L.fp_test_quad(m, dptr(A), dptr(bb), dptr(y)))
