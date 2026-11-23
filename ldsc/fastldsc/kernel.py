"""
ctypes loader for the C compute kernel (_kernel.c).

The shared library is compiled on first use (plain `cc -O3 -fopenmp`, no
-march flags: instruction-set selection happens at run time inside the
library), so the same build works on every node of a heterogeneous cluster.
If no C compiler is available everything still works through the (slower,
numerically equivalent) NumPy fallback in ldscore.py.
"""
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, '_kernel.c')
_LIB = os.path.join(_HERE, '_kernel.so')
_lib = None
_err = None


def _compile():
    cc = os.environ.get('CC', 'cc')
    fd, tmp = tempfile.mkstemp(suffix='.so', dir=_HERE)
    os.close(fd)
    base = [cc, '-O3', '-fPIC', '-shared', '-std=gnu11', _SRC, '-o', tmp, '-lm']
    last = None
    for extra in (['-fopenmp'], []):  # fall back to a serial build (e.g. Apple clang)
        try:
            subprocess.run(base[:2] + extra + base[2:], check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            os.replace(tmp, _LIB)
            return
        except (OSError, subprocess.CalledProcessError) as e:
            last = e
    if os.path.exists(tmp):
        os.remove(tmp)
    msg = getattr(last, 'stderr', b'') or b''
    raise RuntimeError('could not compile %s: %s %s' % (_SRC, last, msg.decode()[-2000:]))


def load():
    """Return the ctypes library, or None if it cannot be built/loaded."""
    global _lib, _err
    if _lib is not None or _err is not None:
        return _lib
    if os.environ.get('FASTLDSC_NO_KERNEL'):
        _err = 'disabled by FASTLDSC_NO_KERNEL'
        return None
    try:
        if (not os.path.exists(_LIB)) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
            _compile()
        lib = ctypes.CDLL(_LIB)
    except Exception as e:  # noqa
        _err = str(e)
        sys.stderr.write('fastldsc: C kernel unavailable (%s); using NumPy fallback.\n' % _err)
        return None
    p = ctypes.c_void_p
    i64 = ctypes.c_int64
    lib.fl_dot_name.restype = ctypes.c_char_p
    lib.fl_force_dot.argtypes = [ctypes.c_int]
    lib.fl_fp_name.restype = ctypes.c_char_p
    lib.fl_force_fp.argtypes = [ctypes.c_int]
    lib.fl_max_threads.restype = ctypes.c_int
    lib.fl_bed_counts.argtypes = [p, i64, i64, i64, p, i64, p, ctypes.c_int]
    lib.fl_bed_counts.restype = ctypes.c_int
    lib.fl_block_lefts.argtypes = [p, i64, ctypes.c_double, p]
    lib.fl_ld_scores.argtypes = [p, i64, i64, p, i64, p, i64, p, p, i64, p, p, p, i64, p,
                                 ctypes.c_int]
    lib.fl_ld_scores.restype = ctypes.c_int
    lib.fl_format_rows.argtypes = [p, p, p, i64, i64, p, i64, p, i64, p]
    lib.fl_format_rows.restype = i64
    lib.fl_table_rows.argtypes = [p, i64, ctypes.c_int]
    lib.fl_table_rows.restype = i64
    lib.fl_table_advance.argtypes = [p, i64, i64]
    lib.fl_table_advance.restype = i64
    lib.fl_table_parse.argtypes = [p, i64, i64, i64, ctypes.c_int, p, p, i64, p, i64, p, p,
                                   i64, p, p, ctypes.c_int]
    lib.fl_table_parse.restype = ctypes.c_int
    lib.fl_copy_strings.argtypes = [p, p, p, i64, i64, i64, p]
    lib.fl_annot_gram.argtypes = [p, i64, i64, ctypes.c_int, p, i64, p, i64, p, p]
    lib.fl_annot_gram.restype = ctypes.c_int
    for f in (lib.fl_csr_f64, lib.fl_csr_i64):
        f.argtypes = [p, i64, i64, p, p, p, ctypes.c_int]
        f.restype = i64
    dbl = ctypes.c_double
    lib.fl_reg_pass.argtypes = [i64, p, p, p, p, p, p, p, ctypes.c_int, p, ctypes.c_int, dbl, i64,
                                p, p, p]
    lib.fl_reg_pass.restype = ctypes.c_int
    lib.fl_reg_prep.argtypes = [i64, p, p, p, p, p, p, ctypes.c_int, dbl, p]
    lib.fl_pair_merge.argtypes = [p, i64, p, p, p, p, p, i64, p, p, p, p, p, p, p, ctypes.c_int,
                                  p, p, p, p, p, p]
    lib.fl_pair_merge.restype = i64
    lib.fl_snpmap_new.argtypes = [p, i64, i64]
    lib.fl_snpmap_new.restype = ctypes.c_void_p
    lib.fl_snpmap_free.argtypes = [p]
    lib.fl_snpmap_lookup.argtypes = [p, p, p, p, i64, i64, p]
    lib.fl_str_dups.argtypes = [p, p, p, i64, i64, p, p]
    lib.fl_str_dups.restype = i64
    lib.fl_set_decimals.argtypes = [ctypes.c_int]
    lib.fl_signflip.argtypes = [p, p, p, i64, i64, p]
    lib.fl_serial.argtypes = [ctypes.c_int]
    _lib = lib
    return lib


def ptr(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


def dot_name():
    lib = load()
    if lib is None:
        return 'numpy'
    return lib.fl_dot_name().decode() + ' / ' + lib.fl_fp_name().decode()


def max_threads():
    lib = load()
    return lib.fl_max_threads() if lib is not None else 1
