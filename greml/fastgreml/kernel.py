"""ctypes loader for _kernel.c (compiled on first use with plain `cc -O3 -fopenmp`)."""
import ctypes
import os
import subprocess
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, '_kernel.c')
_LIB = os.path.join(_HERE, '_kernel.so')
_lib = None


def _compile():
    cc = os.environ.get('CC', 'cc')
    fd, tmp = tempfile.mkstemp(suffix='.so', dir=_HERE)
    os.close(fd)
    last = None
    for extra in (['-fopenmp'], []):
        try:
            subprocess.run([cc, '-O3', '-march=x86-64-v3', '-fPIC', '-shared', '-std=gnu11'] + extra +
                           [_SRC, '-o', tmp, '-lm'], check=True, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE)
            os.replace(tmp, _LIB)
            return
        except (OSError, subprocess.CalledProcessError) as e:
            last = e
            try:  # e.g. non-x86: retry without the ISA flag
                subprocess.run([cc, '-O3', '-fPIC', '-shared', '-std=gnu11'] + extra +
                               [_SRC, '-o', tmp, '-lm'], check=True, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
                os.replace(tmp, _LIB)
                return
            except (OSError, subprocess.CalledProcessError) as e2:
                last = e2
    if os.path.exists(tmp):
        os.remove(tmp)
    raise RuntimeError('could not compile %s: %s' % (_SRC, last))


def load():
    global _lib
    if _lib is not None:
        return _lib
    if (not os.path.exists(_LIB)) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
        _compile()
    lib = ctypes.CDLL(_LIB)
    p, i64, dbl, ci = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_int
    lib.fg_max_threads.restype = ci
    for f in (lib.fg_lincomb_f, lib.fg_lincomb_d):
        f.argtypes = [p, p, ci, i64, p, i64, ci, p, p, ci]
    lib.fg_lincomb_multi_f.argtypes = [p, p, ci, i64, p, ci, p, ci]
    lib.fg_symv.argtypes = [p, i64, p, ci, dbl, p, ci]
    lib.fg_symv.restype = ci
    lib.fg_unpack_tile.argtypes = [p, i64, i64, i64, p, ci]
    lib.fg_unpack_lincomb_tile.argtypes = [p, p, ci, i64, i64, i64, p, p, ci]
    lib.fg_lincomb_symv_f.argtypes = [p, p, ci, i64, p, ci, p, p, p, ci]
    lib.fg_lincomb_symv_f.restype = ci
    for f in (lib.fg_trdot_f, lib.fg_trdot_d):
        f.argtypes = [p, i64, p, i64, ci]
        f.restype = dbl
    for f in (lib.fg_trdot_gen_f, lib.fg_trdot_gen_d):
        f.argtypes = [p, i64, p, i64, ci]
        f.restype = dbl
    lib.fg_diag.argtypes = [p, i64, dbl, p]
    lib.fg_subset.argtypes = [p, i64, p, i64, p, ci]
    lib.fg_cols.argtypes = [p, i64, p, i64, p, ci]
    lib.fg_gram.argtypes = [p, ci, i64, p, ci, p, ci]
    lib.fg_gram.restype = ci
    _lib = lib
    return lib


def ptr(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


def ptr_array(arrays):
    '''C array of pointers to the given NumPy arrays.'''
    arr = (ctypes.c_void_p * len(arrays))(*[a.ctypes.data for a in arrays])
    return arr
