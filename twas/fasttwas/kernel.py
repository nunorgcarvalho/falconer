"""ctypes loader for the C kernel (_kernel.c), compiled on first use with the system C
compiler.  Every caller has a NumPy fallback, so the package also works without one."""
import ctypes
import os
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, '_kernel.c')
_LIB = os.path.join(_HERE, '_kernel.so')
_lib = None
_err = None


def _compile():
    cc = os.environ.get('CC', 'cc')
    fd, tmp = tempfile.mkstemp(suffix='.so', dir=_HERE)
    os.close(fd)
    last = None
    for extra in (['-fopenmp'], []):
        try:
            subprocess.run([cc, '-O3', '-ffp-contract=off'] + extra + ['-fPIC', '-shared', '-std=gnu11', _SRC, '-o', tmp, '-lm'],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            os.replace(tmp, _LIB)
            return
        except (OSError, subprocess.CalledProcessError) as e:
            last = e
    if os.path.exists(tmp):
        os.remove(tmp)
    raise RuntimeError('could not compile %s: %s' % (_SRC, getattr(last, 'stderr', last)))


def load():
    global _lib, _err
    if _lib is not None or _err is not None:
        return _lib
    if os.environ.get('FASTTWAS_NO_KERNEL'):
        _err = 'disabled'
        return None
    try:
        if (not os.path.exists(_LIB)) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
            _compile()
        lib = ctypes.CDLL(_LIB)
    except Exception as e:  # noqa
        _err = str(e)
        sys.stderr.write('fasttwas: C kernel unavailable (%s); using NumPy fallback.\n' % _err)
        return None
    p, i64, ci, d = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_double
    lib.ft_max_threads.restype = ci
    _register(lib, p, i64, ci, d)
    _set_lapack(lib)
    _lib = lib
    return lib


def _set_lapack(lib):
    """hand scipy's dsyrk / dpotrf to the kernel (used by the BSLMM sampler for large models)"""
    if not hasattr(lib, 'ft_set_lapack'):
        return
    try:
        from scipy.linalg import cython_blas, cython_lapack
        get_name = ctypes.pythonapi.PyCapsule_GetName
        get_name.restype, get_name.argtypes = ctypes.c_char_p, [ctypes.py_object]
        get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
        get_ptr.restype, get_ptr.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
        caps = (cython_blas.__pyx_capi__['dsyrk'], cython_lapack.__pyx_capi__['dpotrf'])
        lib.ft_set_lapack(*[ctypes.c_void_p(get_ptr(c, get_name(c))) for c in caps])
    except Exception:  # noqa
        pass


def _register(lib, p, i64, ci, d):
    """argtypes of the optional kernels (present in newer builds of _kernel.c)."""
    for name, args, res in _SIGS:
        if hasattr(lib, name):
            f = getattr(lib, name)
            f.argtypes = [dict(p=p, i=i64, c=ci, d=d)[a] for a in args]
            f.restype = dict(p=p, i=i64, c=ci, d=d, v=None)[res]


_SIGS = [('ft_focus_pips', 'iipppdcpp', 'c'),
         ('ft_gemma_lr', 'iipppppc', 'v'),
         ('ft_bslmm_block', 'iipppddpiiiiiiipppppc', 'c'),
         ('ft_set_lapack', 'pp', 'v'),
         ('ft_grng_test', 'ip', 'v')]


def ptr(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)
