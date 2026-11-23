#!/usr/bin/env python3
"""Micro-benchmark of the LD Score kernel on one chromosome: ns per SNP pair for each
SIMD dot-product variant, with and without annotations.
usage: kernel_micro.py BFILE [ANNOT.gz] [THREADS]"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fastldsc import kernel, ldscore as L  # noqa: E402

bfile = sys.argv[1]
annot = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != '-' else None
thr = int(sys.argv[3]) if len(sys.argv) > 3 else 1
bim = L.PlinkBIMFile(bfile + '.bim')
fam = L.PlinkFAMFile(bfile + '.fam')
g = L.BedFile(bfile + '.bed', fam.n, bim.n, nthreads=thr)
bl = L.get_block_lefts(bim.df['CM'].values[g.kept_snps], 1.0)
plan = L.make_plan(bl, 50, g.m)
npairs = float(((plan[:, 1] - plan[:, 0]) * plan[:, 2]).sum() + (plan[:, 2] * (plan[:, 2] + 1) // 2).sum())
print('SNPs %d, n %d, pairs %.3g' % (g.m, g.n, npairs))
ones = (np.arange(g.m + 1, dtype=np.int64), np.zeros(g.m, dtype=np.int32), np.ones(g.m))
cases = [('no annot', ones, 1)]
if annot:
    a = pd.read_csv(annot, sep=r'\s+').iloc[:, 4:].values[g.kept_snps]
    cases.append(('%d annot' % a.shape[1], L.dense_to_csr(a), a.shape[1]))
lib = kernel.load()
for name, csr, na in cases:
    for lvl, fp in ((3, 2), (3, 1), (1, 1), (0, 0)):
        if (lvl, fp) == (0, 0) and na > 1:
            continue
        lib.fl_force_dot(lvl)
        lib.fl_force_fp(fp)
        t = time.time()
        L.ld_scores(g, bl, 50, csr, na, nthreads=thr)
        dt = time.time() - t
        print('%-10s dot=%-22s threads=%d  %.2f s  %.1f ns/pair' % (name, kernel.dot_name(), thr, dt, dt / npairs * 1e9))
        if hasattr(lib, 'fl_prof'):
            pr = np.zeros(8, dtype=np.uint64)
            lib.fl_prof(kernel.ptr(pr))
            print('   cycles/pair: dot %.1f, r2 %.1f, right %.1f, left %.1f' % tuple(pr[:4] / npairs))
