#!/usr/bin/env python3
"""Time fastprscs's phases for one chromosome (set-up, block phase, serial sampling phase).

    python bench/profile_fast.py REF_DIR BIM_PREFIX SST_FILE N_GWAS CHROM [N_ITER] [THREADS] [exact|fast]
"""
import os
import sys
import time

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np                                   # noqa: E402
from fastprscs import kernel, mcmc, parse            # noqa: E402

ref_dir, bimp, sstf, n, chrom = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
n_iter = int(sys.argv[6]) if len(sys.argv) > 6 else 20
nthr = int(sys.argv[7]) if len(sys.argv) > 7 else 1
L = kernel.lib()
print(kernel.check())
T = {}
t0 = time.time(); ref = parse.Reference(ref_dir); T['parse snpinfo (genome)'] = time.time() - t0
t0 = time.time(); bim = parse.Bim(bimp); T['parse bim (genome)'] = time.time() - t0
t0 = time.time(); sst = parse.Sumstats(sstf); T['parse sumstats (genome)'] = time.time() - t0
t0 = time.time(); sd = parse.parse_sumstats(ref, bim, sst, n, chrom); T['match SNPs (chromosome)'] = time.time() - t0
t0 = time.time(); ld = mcmc.LDReader(ref).load(chrom, sd, nthr); T['LD blocks: read + SVD projection'] = time.time() - t0
la = sys.argv[8] if len(sys.argv) > 8 else 'exact'
ch = mcmc.Chain(ld, sd['BETA'], n, n_iter=n_iter, n_burnin=0, thin=1, seed=1, linalg=la)
rs, h, p = ch.rs, ch.h, ch.p
z, gd = ch._view(3, p), ch._view(4, p)
import ctypes                                        # noqa: E402
key = np.zeros(624, dtype=np.uint32); st2 = (ctypes.c_int32 * 2)()
tb = ta = tr = 0.0
for itr in range(n_iter):
    t0 = time.time()
    z[:] = rs.standard_normal(p)
    tr += time.time() - t0
    t0 = time.time(); L.fp_step_blocks(h, nthr); tb += time.time() - t0
    t0 = time.time()
    L.fp_chain_set(h, 0, float(rs.standard_gamma((n + p) / 2.0)))
    gd[:] = rs.standard_gamma(1.5, p)
    st = rs.get_state(legacy=True); key[:] = st[1]; st2[0] = int(st[2])
    tr += time.time() - t0
    t0 = time.time()
    L.fp_chain_rng(h, 1, key.ctypes.data_as(kernel.c_uint32_p), st2)
    L.fp_step_a(h)
    L.fp_chain_rng(h, 0, key.ctypes.data_as(kernel.c_uint32_p), st2)
    ta += time.time() - t0
    rs.set_state(('MT19937', key, int(st2[0]), st[3], st[4]))
    L.fp_chain_set(h, 1, float(rs.standard_gamma(1.0))); L.fp_chain_set(h, 2, float(rs.standard_gamma(p * 0.5 + 0.5)))
    L.fp_step_b(h)
info = ch.collect()
m = np.diff(ld.bs)
print('chromosome %d: %d SNPs, %d blocks (median %d, max %d SNPs), %d thread(s)' % (chrom, p, len(m), np.median(m), m.max(), nthr))
for k, v in T.items():
    print('%-36s %10.2f' % (k, v))
tot = (tb + ta + tr) / n_iter
for k, v in (('blocks (Cholesky, solves; %s)' % la, tb), ('sigma, delta, psi (GIG)', ta), ('normal + gamma variates', tr)):
    print('%-36s %10.4f %14.1f   (%.0f%% of an iteration)' % (k, v / n_iter, 1000 * v / n_iter, 100 * v / n_iter / tot))
print('GIG: %.3f proposals per draw; %.0f ns per SNP per iteration' % (info['gig_trials'] / max(info['gig_draws'], 1), 1e9 * ta / n_iter / p))
print('set-up %.1f s; one iteration %.3f s; default run (1000 iterations) ~ %.0f s' % (sum(T.values()), tot, sum(T.values()) + 1000 * tot))
