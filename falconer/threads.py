"""Thread settings shared by the suite's command-line tools.

Tools that parallelise over genes / traits / blocks with forked worker processes must keep
the BLAS library single-threaded: a multi-threaded BLAS (OpenBLAS, MKL, Apple Accelerate)
that has started its thread pool in the parent leaves forked children waiting for threads
that do not exist there.  Call `pin_blas()` before NumPy is first imported.
"""
import os
import sys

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


def available_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1
