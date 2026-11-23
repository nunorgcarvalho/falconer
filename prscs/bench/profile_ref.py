#!/usr/bin/env python3
"""Where does the reference implementation spend its time?  Runs PRScs.py's steps for one
chromosome with a few MCMC iterations under timers and prints a breakdown.

    python bench/profile_ref.py PRSCS_DIR REF_DIR BIM_PREFIX SST_FILE N_GWAS CHROM [N_ITER]
"""
import sys
import time
import warnings

warnings.simplefilter('ignore')
sys.path.insert(0, sys.argv[1])
import numpy as np            # noqa: E402
from scipy import linalg      # noqa: E402

import gigrnd                 # noqa: E402
import parse_genet            # noqa: E402

ref_dir, bim, sst, n, chrom = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
n_iter = int(sys.argv[7]) if len(sys.argv) > 7 else 20
T = {}


def tic(name, t0):
    T[name] = T.get(name, 0.0) + time.time() - t0


t0 = time.time(); ref_dict = parse_genet.parse_ref(ref_dir + '/snpinfo_1kg_hm3', chrom); tic('parse_ref', t0)
t0 = time.time(); vld = parse_genet.parse_bim(bim, chrom); tic('parse_bim', t0)
t0 = time.time(); sst_dict = parse_genet.parse_sumstats(ref_dict, vld, sst, n); tic('parse_sumstats', t0)
t0 = time.time(); ld_blk, blk_size = parse_genet.parse_ldblk(ref_dir, sst_dict, chrom); tic('parse_ldblk', t0)

# mcmc_gtb.mcmc with timers (same statements)
np.random.seed(1)
random = np.random
beta_mrg = np.array(sst_dict['BETA'], ndmin=2).T
p = len(sst_dict['SNP'])
beta = np.zeros((p, 1)); psi = np.ones((p, 1)); sigma = 1.0; phi = 1.0
a, b = 1, 0.5
for itr in range(1, n_iter + 1):
    mm = 0; quad = 0.0
    for kk in range(len(ld_blk)):
        if blk_size[kk] == 0:
            continue
        idx_blk = range(mm, mm + blk_size[kk])
        t0 = time.time(); dinvt = ld_blk[kk] + np.diag(1.0 / psi[idx_blk].T[0]); tic('mcmc: ld + diag', t0)
        t0 = time.time(); dinvt_chol = linalg.cholesky(dinvt); tic('mcmc: cholesky', t0)
        t0 = time.time()
        beta_tmp = linalg.solve_triangular(dinvt_chol, beta_mrg[idx_blk], trans='T') + np.sqrt(sigma / n) * random.randn(len(idx_blk), 1)
        beta[idx_blk] = linalg.solve_triangular(dinvt_chol, beta_tmp, trans='N')
        tic('mcmc: triangular solves', t0)
        t0 = time.time(); quad += np.dot(np.dot(beta[idx_blk].T, dinvt), beta[idx_blk]); tic('mcmc: quadratic form', t0)
        mm += blk_size[kk]
    t0 = time.time()
    err = max(n / 2.0 * (1.0 - 2.0 * sum(beta * beta_mrg) + quad), n / 2.0 * sum(beta ** 2 / psi))
    sigma = 1.0 / random.gamma((n + p) / 2.0, 1.0 / err)
    delta = random.gamma(a + b, 1.0 / (psi + phi))
    tic('mcmc: sigma, delta (python sum)', t0)
    t0 = time.time()
    for jj in range(p):
        psi[jj] = gigrnd.gigrnd(a - 0.5, 2.0 * delta[jj], n * beta[jj] ** 2 / sigma)
    psi[psi > 1] = 1.0
    tic('mcmc: psi (gigrnd loop)', t0)
    t0 = time.time()
    w = random.gamma(1.0, 1.0 / (phi + 1.0))
    phi = random.gamma(p * b + 0.5, 1.0 / (sum(delta) + w))
    tic('mcmc: phi', t0)

m = np.array([x for x in blk_size if x > 0])
print('chromosome %d: %d SNPs, %d blocks (median %d, max %d SNPs)' % (chrom, p, len(m), np.median(m), m.max()))
tot_setup = sum(v for k, v in T.items() if not k.startswith('mcmc'))
tot_iter = sum(v for k, v in T.items() if k.startswith('mcmc')) / n_iter
print('%-36s %10s %14s' % ('step', 'seconds', 'per 1000 iter'))
for k, v in T.items():
    if k.startswith('mcmc'):
        print('%-36s %10.4f %14.1f   (%.0f%% of an iteration)' % (k, v / n_iter, 1000 * v / n_iter, 100 * v / n_iter / tot_iter))
    else:
        print('%-36s %10.2f' % (k, v))
print('set-up %.1f s; one iteration %.3f s; default run (1000 iterations) ~ %.0f s' % (tot_setup, tot_iter, tot_setup + 1000 * tot_iter))
