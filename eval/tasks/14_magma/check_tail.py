#!/usr/bin/env python3
"""Independent check of gene p-values on which the published program and a submission disagree
(task 14).  For each gene (single-block genes only) the eigenvalues of the panel LD of its SNPs
and the statistic are recomputed, and the tail probability is evaluated three ways:

  kernel       falconer's quadrature (falconer/_magma.c)
  sampling     importance sampling: 4e6 draws of the weighted chi-square sum under exponential
               tilting to the observed statistic (unbiased; its standard error is printed)
  convolution  for genes with two retained eigenvalues: one-dimensional numerical convolution

usage: check_tail.py --suite REPO --bfile PANEL --annot X.genes.annot --sumstats T.sumstats.gz
                     --reference REF.genes.out --submission SUB.genes.out [--top 12]
Prints the genes with the largest relative difference among reference p-values >= --min-p.
"""
import argparse
import sys

import numpy as np
import pandas as pd
from scipy import integrate, stats

ap = argparse.ArgumentParser()
ap.add_argument('--suite', required=True)
ap.add_argument('--bfile', required=True)
ap.add_argument('--annot', required=True)
ap.add_argument('--sumstats', required=True)
ap.add_argument('--reference', required=True)
ap.add_argument('--submission', required=True)
ap.add_argument('--top', type=int, default=12)
ap.add_argument('--min-p', type=float, default=1e-8)
a = ap.parse_args()
sys.path.insert(0, a.suite)
from falconer import geno, magma as M  # noqa: E402

r = pd.read_csv(a.reference, sep=r'\s+', dtype={'GENE': str}).set_index('GENE')
s = pd.read_csv(a.submission, sep=r'\s+', dtype={'GENE': str}).set_index('GENE').reindex(r.index)
rel = (np.abs(s.P - r.P) / r.P).where(r.P >= a.min_p, 0.0).sort_values(ascending=False)
bed = geno.Bed(a.bfile, mmap=True)
col = pd.Series(np.arange(bed.m), index=bed.bim.SNP.values)
ss = pd.read_csv(a.sumstats, sep=r'\s+', usecols=['SNP', 'Z'], dtype={'SNP': str}).drop_duplicates('SNP', keep=False).set_index('SNP').Z
ann = {g[0]: g[4] for g in M.read_annot(a.annot)}
rng = np.random.default_rng(1)
print('gene\tnsnps\tcomponents\treference\tsubmission\tkernel\tsampling\tsampling_se\tconvolution')
for g in rel.index[:a.top]:
    snps = [x for x in ann[g] if x in col.index and x in ss.index]
    cols = np.sort(col.loc[snps].values)
    keep, mac, miss = M.panel_qc(bed, cols)
    cols, miss = cols[keep], miss[keep]
    if len(cols) > max(min(bed.n // 2, 1000), 1):
        continue
    X = M._decode(bed, cols, miss)
    R = X @ X.T
    np.fill_diagonal(R, 1.0)
    ev = np.linalg.eigvalsh(R)
    lam = ev[ev > M.EIGEN_THRESH * ev[ev > 0].sum() / len(cols)]
    q = float((ss.reindex(bed.bim.SNP.values[cols]).values ** 2).sum())
    pk = M.wchisq_sf(lam, q) if len(lam) > 1 else stats.chi2.sf(q / lam[0], 1)
    # exponential tilting: under the tilted law the components are lam_i / (1 - 2 lam_i t) chi2_1 and
    # P(Q > q) = E[ exp(K(t) - t Q) 1(Q > q) ], with t the saddle point (the mean of Q is then q)
    lo, hi = 0.0, 0.5 / lam.max()
    for _ in range(200):
        t = 0.5 * (lo + hi)
        if (lam / (1 - 2 * lam * t)).sum() > q:
            hi = t
        else:
            lo = t
    K = -0.5 * np.log(1 - 2 * lam * t).sum()
    w = []
    for _ in range(8):
        Q = (rng.standard_normal((500000, len(lam))) ** 2) @ (lam / (1 - 2 * lam * t))
        w.append(np.where(Q > q, np.exp(K - t * Q), 0.0))
    w = np.concatenate(w)
    conv = ''
    if len(lam) == 2:
        l2, l1 = lam
        y0 = np.sqrt(q / l2)
        f = lambda y: stats.norm.pdf(y) * stats.chi2.sf(max(q - l2 * y * y, 0.0) / l1, 1)        # noqa: E731
        conv = '%.5g' % (2.0 * (integrate.quad(f, 0.0, min(y0, 40.0), epsabs=0, epsrel=1e-11, limit=1000)[0] + stats.norm.sf(y0)))
    print('%s\t%d\t%d\t%.5g\t%.5g\t%.5g\t%.5g\t%.2g\t%s' % (g, len(cols), len(lam), r.P[g], s.P[g], pk, w.mean(), w.std() / np.sqrt(len(w)), conv))
