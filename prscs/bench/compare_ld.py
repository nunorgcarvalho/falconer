#!/usr/bin/env python3
"""Are fastprscs's processed LD blocks bit-identical to PRS-CS's (parse_genet.parse_ldblk) on
real data?  Also times the two.

    python bench/compare_ld.py PRSCS_DIR REF_DIR BIM_PREFIX SST_FILE N_GWAS CHROM [THREADS]
"""
import os
import sys
import time
import warnings

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_v] = '1'
warnings.simplefilter('ignore')
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np                              # noqa: E402
import parse_genet                              # noqa: E402
from fastprscs import kernel, mcmc, parse       # noqa: E402

ref_dir, bimp, sstf, n, chrom = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
nthr = int(sys.argv[7]) if len(sys.argv) > 7 else 8
kernel.lib()
print(kernel.check())
tag = parse.ref_tag(ref_dir)
devnull = open(os.devnull, 'w')
out = sys.stdout
sys.stdout = devnull
t0 = time.time()
rd = parse_genet.parse_ref(ref_dir + '/snpinfo_%s_hm3' % tag, chrom)
vd = parse_genet.parse_bim(bimp, chrom)
sd = parse_genet.parse_sumstats(rd, vd, sstf, n)
t1 = time.time()
ld_blk, blk_size = parse_genet.parse_ldblk(ref_dir, sd, chrom)
t2 = time.time()
sys.stdout = out
print('PRS-CS: parse %.1f s, parse_ldblk %.1f s (%d SNPs, %d blocks)' % (t1 - t0, t2 - t1, len(sd['SNP']), sum(1 for b in blk_size if b)))
ref = parse.Reference(ref_dir, [chrom])
bim = parse.Bim(bimp, [chrom])
t0 = time.time()
sst = parse.Sumstats(sstf, keep_ids=set(ref.get(chrom)['SNP']))
mine = parse.parse_sumstats(ref, bim, sst, n, chrom)
t1 = time.time()
same = all(list(sd[f]) == list(mine[f]) for f in ('SNP', 'A1', 'A2', 'FLP', 'BP')) and \
    np.array_equal(np.array(sd['BETA'], dtype=float), np.array(mine['BETA'], dtype=float)) and \
    np.array_equal(np.array(sd['MAF'], dtype=float), np.array(mine['MAF'], dtype=float))
print('fastprscs: parse %.1f s; SNPs, alleles, flips, frequencies, standardised effects identical: %s' % (t1 - t0, same))
reader = mcmc.LDReader(ref)
want = [b for b in ld_blk if b.size]
ok = same
for label, kw in (('kernel, 1 thread', dict(n_threads=1)), ('kernel, %d threads' % nthr, dict(n_threads=nthr)),
                  ('SciPy calls', dict(n_threads=1, use_kernel=False))):
    t0 = time.time()
    ld = reader.load(chrom, mine, **kw)
    dt = time.time() - t0
    eq = len(want) == len(ld.blocks) and all(np.array_equal(x, y) for x, y in zip(want, ld.blocks))
    ok = ok and eq
    print('fastprscs LD blocks (%s): %.1f s; bit-identical to parse_ldblk: %s (%d blocks, %d matrix entries)'
          % (label, dt, eq, len(ld.blocks), sum(b.size for b in ld.blocks)))
    ld.close()
sys.exit(0 if ok else 1)
