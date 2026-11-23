import sys, time, numpy as np
import os
sys.path.insert(0, os.environ["FALCONER_WORK"] + "/greml")
from fastgreml.grm import GRMSet, read_ids
W = os.environ["FALCONER_SCRATCH"] + "/greml/s20k/grm/"
names = [W + "g%d" % i for i in range(1, 7)]
ids = read_ids(names[0])[0]
for nt in (16, 8, 4, 1):
    t = time.time(); g = GRMSet(names, ids, nthreads=nt, log=lambda *a: None); tl = time.time() - t
    n = g.n; gb = len(names) * n * (n + 1) / 2 * 4 / 1e9
    H = np.empty((n, n), dtype=np.float32, order="F")
    c = np.ones(g.K)
    t = time.time(); g.lincomb(c, H); t1 = time.time() - t
    t = time.time(); g.lincomb(c, H); t2 = time.time() - t
    x = np.random.default_rng(0).standard_normal((n, 1))
    t = time.time(); y = g.symv(0, x); t3 = time.time() - t
    V = np.random.default_rng(0).standard_normal((n, 110)).astype(np.float32)
    t = time.time(); Y = g.gemm(0, V); t4 = time.time() - t
    t = time.time(); S = g.gram(); t5 = time.time() - t
    print("threads %2d: load %.1fs (%.2f GB/s) | lincomb first %.2fs, again %.2fs (%.1f GB/s read) | symv 1 GRM %.3fs (%.1f GB/s) | gemm 110 cols 1 GRM %.2fs | gram %.2fs" % (
        nt, tl, gb / tl, t1, t2, gb / t2, t3, gb / len(names) / t3, t4, t5), flush=True)
    del g, H
