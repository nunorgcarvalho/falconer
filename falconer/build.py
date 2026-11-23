"""Compile-on-first-use loader for the suite's C kernels (ctypes).

    lib = build.load('/path/to/_kernel.c')          # None if no compiler is available

The shared object is written next to the source (atomically: built under a temporary name
and renamed, so a process that has the old library mapped is never disturbed) and rebuilt
when the source is newer.  `FSG_NO_KERNEL=1` disables all kernels (pure NumPy fallbacks).
"""
import ctypes
import os
import subprocess
import sys
import tempfile

_cache = {}


def _compile(src, lib, flags, openmp):
    cc = os.environ.get('CC', 'cc')
    fd, tmp = tempfile.mkstemp(suffix='.so', dir=os.path.dirname(lib))
    os.close(fd)
    last = None
    for extra in ((['-fopenmp'], []) if openmp else ([],)):
        try:
            subprocess.run([cc] + list(flags) + extra + ['-fPIC', '-shared', '-std=gnu11', src, '-o', tmp, '-lm'],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            os.replace(tmp, lib)
            return
        except (OSError, subprocess.CalledProcessError) as e:
            last = e
    if os.path.exists(tmp):
        os.remove(tmp)
    raise RuntimeError('could not compile %s: %s' % (src, getattr(last, 'stderr', last)))


def load(src, flags=('-O3', '-ffp-contract=off'), openmp=False, quiet=False):
    """ctypes.CDLL for the C source file `src`, or None when it cannot be built / loaded."""
    src = os.path.abspath(src)
    if src in _cache:
        return _cache[src]
    lib = None
    if not os.environ.get('FSG_NO_KERNEL'):
        path = os.path.splitext(src)[0] + '.so'
        try:
            if (not os.path.exists(path)) or os.path.getmtime(path) < os.path.getmtime(src):
                _compile(src, path, flags, openmp)
            lib = ctypes.CDLL(path)
        except Exception as e:  # noqa
            if not quiet:
                sys.stderr.write('falconer: C kernel %s unavailable (%s).\n' % (os.path.basename(src), e))
            lib = None
    _cache[src] = lib
    return lib


def ptr(a):
    """pointer to the data of a NumPy array (None stays NULL)"""
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)
