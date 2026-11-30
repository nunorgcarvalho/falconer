"""Thread settings shared by the suite's command-line tools.

Tools that parallelise over genes / traits / blocks with forked worker processes must keep
the BLAS library single-threaded: a multi-threaded BLAS (OpenBLAS, MKL, Apple Accelerate)
that has started its thread pool in the parent leaves forked children waiting for threads
that do not exist there.  Call `pin_blas()` before NumPy is first imported.

Code that calls the suite's functions from inside another program (where NumPy is already
loaded) uses `blas_threads(n)` instead, a context manager that limits and then restores.
"""
import contextlib
import os
import sys
import warnings

_VARS = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'FLEXIBLAS_NUM_THREADS',
         'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


def pin_blas(n=1, omp=True):
    """Limit BLAS (and, unless omp=False, OpenMP) to n threads.  Returns False when NumPy
    was already imported, in which case the limits may not take effect."""
    late = 'numpy' in sys.modules
    for v in _VARS:
        if v == 'OMP_NUM_THREADS' and not omp:
            continue
        os.environ[v] = str(int(n))
    return not late


_warned = False


@contextlib.contextmanager
def blas_threads(n):
    """Scope the number of BLAS threads to `n` for the duration of a `with` block, and
    restore the previous limits on exit (also on an exception).

    This is the in-process counterpart of `pin_blas`, for callers that embed the suite's
    functions (environment variables have no effect once NumPy is loaded).  It uses
    threadpoolctl when that is installed; otherwise it does nothing and warns once.
    n=None leaves the limits unchanged.  Yields the threadpoolctl controller, or None."""
    global _warned
    if n is None:
        yield None
        return
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        if not _warned:
            warnings.warn('threadpoolctl is not installed: BLAS thread limits are not applied '
                          '(pip install threadpoolctl)', RuntimeWarning, stacklevel=3)
            _warned = True
        yield None
        return
    with threadpool_limits(limits=max(1, int(n)), user_api='blas') as ctl:
        yield ctl


def available_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1
