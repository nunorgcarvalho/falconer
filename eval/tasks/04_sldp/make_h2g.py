#!/usr/bin/env python3
"""The heritability SLDP's preprocesspheno.py uses for its regression weights, for each trait:

    h2g = max( (mean chi2 - 1) / mean(N * L2) * M , 0.03 )

over the summary-statistic SNPs that are in --print-snps (rows with missing Z or N dropped),
with L2 the univariate LD Score of the SNP (missing for SNPs without one: pandas means skip
them) and M the genome-wide sum of the .l2.M_5_50 files.  Written with 17 significant digits
so that `--set-h2g` reproduces the published tool's weights."""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--sumstats', required=True, help='prefix: <prefix>.<k>.sumstats.gz')
ap.add_argument('--n-traits', type=int, required=True)
ap.add_argument('--print-snps', required=True)
ap.add_argument('--ldscores-chr', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
ps = pd.read_csv(a.print_snps, header=None, names=['SNP'])
ld = pd.concat([pd.read_csv(a.ldscores_chr + str(c) + '.l2.ldscore.gz', sep=r'\s+') for c in range(1, 23)], axis=0)
M = sum(int(next(open(a.ldscores_chr + str(c) + '.l2.M_5_50'))) for c in range(1, 23))
rows = []
for k in range(1, a.n_traits + 1):
    ss = pd.read_csv('%s.%d.sumstats.gz' % (a.sumstats, k), sep='\t')
    ss = ss[ss.Z.notnull() & ss.N.notnull()]
    ss = pd.merge(ss, ps[['SNP']], on='SNP', how='inner')
    ssld = pd.merge(ss, ld, on='SNP', how='left')
    meanchi2 = (ssld.Z ** 2).mean()
    est = (meanchi2 - 1) / (ssld.N * ssld.L2).mean() * M
    rows.append(('sim.%d' % k, repr(float(max(est, 0.03))), meanchi2, len(ssld)))
pd.DataFrame(rows, columns=['trait', 'h2g', 'mean_chi2', 'n_snps']).to_csv(a.out, sep='\t', index=False)
print(open(a.out).read())
