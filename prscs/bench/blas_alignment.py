#!/usr/bin/env python3
"""
Do the BLAS / LAPACK routines PRS-CS relies on return the same bits whatever the memory
alignment of their arguments, and whether or not other threads are inside the library?

PRS-CS allocates fresh arrays in every iteration, fastprscs reuses per-thread buffers, so the
two present different alignments to the same routines.  If a routine's rounding depended on
alignment, "bit-identical to PRS-CS" would hold only by luck.  This script calls each routine
on copies of the same data placed at 8 offsets (0..56 bytes from a 64-byte boundary) and
reports the number of distinct results.

    OPENBLAS_NUM_THREADS=1 python bench/blas_alignment.py
"""
import os
import sys
import threading

import numpy as np
from scipy import linalg


def at(a, off, order='C'):
    """Copy of `a` whose data pointer is `off` doubles past a 64-byte boundary."""
    a = np.asarray(a, dtype=np.float64)
    buf = np.empty(a.size + 16)
    base = (buf.ctypes.data // 8) % 8
    s = (off - base) % 8
    out = buf[s:s + a.size].reshape(a.shape, order=order)
    out[...] = a
    return out


def distinct(fn, sizes, label):
    worst = 1
    for m in sizes:
        rr = np.random.RandomState(m)
        X = rr.standard_normal((m + 20, m))
        R = np.corrcoef(X, rowvar=False) if m > 1 else np.ones((1, 1))
        b = rr.standard_normal((m, 1))
        res = set()
        for off in range(8):
            res.add(fn(R, b, off, m))
        worst = max(worst, len(res))
    print('%-58s %s' % (label, 'alignment-independent' if worst == 1 else 'UP TO %d DISTINCT RESULTS' % worst))
    return worst == 1


def f_chol(R, b, off, m):
    A = at(R + np.eye(m), off, 'F')
    c, info = linalg.lapack.dpotrf(A, lower=0, overwrite_a=1, clean=0)
    return np.triu(c).tobytes()


def f_trtrs(R, b, off, m):
    c = np.asfortranarray(linalg.cholesky(R + np.eye(m)))
    x1, _ = linalg.lapack.dtrtrs(at(c, off, 'F'), at(b, (off * 3) % 8, 'F'), lower=0, trans=1)
    x2, _ = linalg.lapack.dtrtrs(at(c, off, 'F'), at(b, (off * 5) % 8, 'F'), lower=0, trans=0)
    return x1.tobytes() + x2.tobytes()


def f_quad(R, b, off, m):
    A = at(R, off)
    bb = at(b, (off * 3) % 8)
    return np.dot(np.dot(bb.T, A), bb).tobytes()


def f_svd(R, b, off, m):
    A = at(R, off)
    _, s, v = linalg.svd(A)
    return s.tobytes() + v.tobytes()


def f_gemm(R, b, off, m):
    v = at(R, off)
    return np.dot(v.T, at(b[:, 0][:, None] * R, (off * 3) % 8)).tobytes()


def main():
    sizes = (1, 2, 3, 7, 16, 33, 64, 100, 129, 257, 500, 801)
    ok = True
    ok &= distinct(f_chol, sizes, 'dpotrf (scipy.linalg.cholesky)')
    ok &= distinct(f_trtrs, sizes, 'dtrtrs (scipy.linalg.solve_triangular)')
    ok &= distinct(f_quad, sizes, 'dgemv + ddot (np.dot(np.dot(b.T, A), b))')
    ok &= distinct(f_gemm, sizes, 'dgemm (np.dot(v.T, s*v))')
    ok &= distinct(f_svd, sizes, 'dgesdd (scipy.linalg.svd)')

    # the same SVD while other threads are inside the library
    rr = np.random.RandomState(5)
    mats = [np.corrcoef(rr.standard_normal((m + 20, m)), rowvar=False) for m in (90, 210, 150, 64, 300, 33)]
    serial = [linalg.svd(a)[2].tobytes() for a in mats]
    out = [None] * len(mats)

    def work(i):
        out[i] = linalg.svd(mats[i])[2].tobytes()
    for rep in range(5):
        th = [threading.Thread(target=work, args=(i,)) for i in range(len(mats))]
        [t.start() for t in th]
        [t.join() for t in th]
        same = out == serial
        if not same:
            break
    print('%-58s %s' % ('dgesdd from 6 threads at once vs serially', 'identical' if same else 'DIFFERENT'))
    sys.exit(0 if ok and same else 1)


if __name__ == '__main__':
    main()
