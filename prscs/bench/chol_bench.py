#!/usr/bin/env python3
"""Cholesky throughput at PRS-CS block sizes: LAPACK dpotrf('U') (what scipy.linalg.cholesky
calls, and what fastprscs calls by default), dpotrf('L'), and the blocked factorisation used
by --linalg=fast, for several block sizes.

    python bench/chol_bench.py [m ...]
"""
import os
import sys

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np                       # noqa: E402
from fastprscs import kernel             # noqa: E402

L = kernel.lib()
sizes = [int(x) for x in sys.argv[1:]] or [100, 200, 400, 741, 1197, 2000, 3000]
nbs = (64, 96, 128, 192, 256)
print('%6s %12s %12s ' % ('m', "dpotrf('U')", "dpotrf('L')") + ' '.join('%10s' % ('nb=%d' % nb) for nb in nbs) + '   (GFlop/s, m^3/3 flops)')
for m in sizes:
    rr = np.random.RandomState(m)
    X = rr.standard_normal((m + 50, m))
    A = np.asfortranarray(X.T @ X / (m + 50) + np.eye(m))
    W = np.empty_like(A)
    reps = max(3, int(4e9 / m ** 3))
    row = []
    for variant, nb in [(0, 0), (1, 0)] + [(2, nb) for nb in nbs]:
        t = L.fp_bench_chol(m, kernel.dptr(A), kernel.dptr(W), reps, variant, nb)
        row.append(m ** 3 / 3.0 / t / 1e9)
    print('%6d %12.1f %12.1f ' % (m, row[0], row[1]) + ' '.join('%10.1f' % x for x in row[2:]))
