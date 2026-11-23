#!/usr/bin/env python3
"""Simulate one set of task 11: GWAS summary statistics on real genotypes, and held-out individuals.

    simulate.py SET --ref-dir ldblk_1kg_eur --bfile-chr /path/1000G.EUR. --data DATADIR --truth TRUTHDIR

Region: the SNPs of the 489-sample 1000 Genomes EUR genotypes (HapMap3) between the first and the
last position of the chosen LD blocks of the official PRS-CS panel.  With X the standardised
genotypes (n_ref x m) and b the causal effects (sparse, variance proportional to [2f(1-f)]^(1+alpha),
alpha = -0.25, scaled so that var(X b) = h2), the marginal effects are

    X'(X b)/n_ref + X'e/sqrt(n_ref N),  e ~ N(0, I)      (mean R b, covariance R/N, R = LD of the genotypes)

which is the model of suite/prscs/sim/simulate_sumstats.py (the existing benchmark), restricted to a
region.  30% of the SNPs of every file have A1/A2 swapped relative to the .bim.

Held-out individuals: n_target mosaics of the same 489 people (every 0.5-cM segment copied from a
donor drawn uniformly at random: the scheme of suite/greml/sim/simulate_cohort.py without the
ancestry cline).  Their true genetic value is g = X_target b, X_target standardised with the
allele frequencies of the 489.  They are used only for scoring.
"""
import argparse
import os
import sys

import h5py
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design  # noqa: E402

ALPHA = -0.25
HEAD = {'BETA_SE': 'SNP\tA1\tA2\tBETA\tSE\n', 'BETA_P': 'SNP\tA1\tA2\tBETA\tP\n',
        'OR_SE': 'SNP\tA1\tA2\tOR\tSE\n', 'OR_P': 'SNP\tA1\tA2\tOR\tP\n'}


def read_bed(prefix, keep):
    """dosage of A1 (.bim column 5) for the SNPs `keep` (indices): n x len(keep) float32, missing = nan"""
    n = sum(1 for _ in open(prefix + '.fam'))
    m = sum(1 for _ in open(prefix + '.bim'))
    bps = (n + 3) // 4
    raw = np.fromfile(prefix + '.bed', dtype=np.uint8)
    assert raw[0] == 0x6c and raw[1] == 0x1b and raw[2] == 1 and len(raw) == 3 + bps * m
    b = raw[3:].reshape(m, bps)[keep]
    codes = np.empty((len(keep), bps * 4), dtype=np.uint8)
    for k in range(4):
        codes[:, k::4] = (b >> (2 * k)) & 3
    return np.array([2, np.nan, 1, 0], dtype=np.float32)[codes[:, :n]].T


ap = argparse.ArgumentParser()
ap.add_argument('set')
ap.add_argument('--ref-dir', required=True)
ap.add_argument('--bfile-chr', required=True)
ap.add_argument('--data', required=True)
ap.add_argument('--truth', required=True)
a = ap.parse_args()
S, traits = design.SETS[a.set], design.TRAITS[a.set]
c = S['chrom']
os.makedirs(a.data, exist_ok=True)
os.makedirs(a.truth, exist_ok=True)

# region
snps = []
with h5py.File(os.path.join(a.ref_dir, 'ldblk_1kg_chr%d.hdf5' % c), 'r') as f:
    for k in range(S['blocks'][0], S['blocks'][1] + 1):
        snps += [s.decode() for s in f['blk_%d' % k]['snplist'][()]]
bp = {}
for ln in open(os.path.join(a.ref_dir, 'snpinfo_1kg_hm3')):
    t = ln.split()
    if t[0] == str(c):
        bp[t[1]] = int(t[2])
lo, hi = min(bp[s] for s in snps), max(bp[s] for s in snps)
bim = [ln.split() for ln in open(a.bfile_chr + '%d.bim' % c)]
keep = np.array([j for j, b in enumerate(bim) if lo <= int(b[3]) <= hi])
bim = [bim[j] for j in keep]
G = read_bed(a.bfile_chr + str(c), keep)
n, m = G.shape
print('%s: chr%d blocks %d-%d, %d panel SNPs, bp %d-%d, %d genotyped SNPs (%d in the panel), %d reference individuals'
      % (a.set, c, S['blocks'][0], S['blocks'][1], len(snps), lo, hi, m, len(set(snps) & set(b[1] for b in bim)), n))
miss = np.isnan(G)
mu = np.where(miss, 0, G).sum(axis=0) / (n - miss.sum(axis=0))
X = np.where(miss, mu, G) - mu
frq = np.clip(mu / 2.0, 1e-4, 1 - 1e-4).astype(np.float64)
sd = np.sqrt((X.astype(np.float64) ** 2).sum(axis=0) / n)
sd[sd == 0] = 1.0
X = (X / sd).astype(np.float32)
het = 2 * frq * (1 - frq)

# held-out individuals: mosaics of the reference individuals
rs = np.random.RandomState([S['seed'], 999])
cm = np.array([float(b[2]) for b in bim])
seg = np.unique(np.floor((cm - cm.min()) / 0.5).astype(int), return_inverse=True)[1]
donors = rs.randint(0, n, size=(S['n_target'], seg.max() + 1))
Gi = np.where(miss, np.round(mu), G).astype(np.int8)              # (the panel has no missing genotypes)
dos = Gi[donors[:, seg], np.arange(m)[None, :]]                   # n_target x m
Xt = ((dos - mu) / sd).astype(np.float32)

with open(os.path.join(a.data, 'target.bim'), 'w') as f:
    for b in bim:
        f.write('\t'.join(b) + '\n')
gt = np.zeros((S['n_target'], len(traits)))
with open(os.path.join(a.data, 'traits.tsv'), 'w') as fd, open(os.path.join(a.truth, 'traits.tsv'), 'w') as ft, \
        open(os.path.join(a.truth, 'effects.tsv'), 'w') as fe:
    fd.write('trait\tchrom\tn_gwas\tsumstats\n')
    ft.write('trait\tchrom\tn_gwas\th2_region\tfrac_causal\tn_causal\tlayout\tfrac_missing\tvar_g_target\n')
    fe.write('trait\tSNP\tA1\tb_std\n')
    for ti, (name, h2, N, pc, layout, fmiss) in enumerate(traits):
        rs = np.random.RandomState([S['seed'], c, ti])
        causal = rs.random_sample(m) < pc
        if not causal.any():
            causal[rs.randint(m)] = True
        b = np.where(causal, rs.standard_normal(m) * het ** ((1 + ALPHA) / 2), 0.0)
        g = X @ b.astype(np.float32)
        b *= np.sqrt(h2 / float(np.var(g)))
        g = X @ b.astype(np.float32)
        marg = (X.T @ g).astype(np.float64) / n + \
            (X.T @ rs.standard_normal(n).astype(np.float32)).astype(np.float64) / np.sqrt(float(n) * N)
        se = 1.0 / np.sqrt(N * het)
        beta = marg * np.sqrt(N) * se                      # per-allele effect of A1
        keepj = rs.random_sample(m) >= fmiss
        swap = rs.random_sample(m) < 0.3
        pval = 2 * stats.norm.sf(np.abs(beta / se))
        with open(os.path.join(a.data, name + '.txt'), 'w') as f:
            f.write(HEAD[layout])
            for j in np.flatnonzero(keepj):
                a1, a2, bj = bim[j][4], bim[j][5], beta[j]
                if swap[j]:
                    a1, a2, bj = a2, a1, -bj
                eff = bj if layout.startswith('BETA') else np.exp(bj)
                unc = se[j] if layout.endswith('SE') else pval[j]
                f.write('%s\t%s\t%s\t%.6g\t%.6g\n' % (bim[j][1], a1, a2, eff, unc))
        gt[:, ti] = Xt @ b.astype(np.float32)
        for j in np.flatnonzero(causal):
            fe.write('%s\t%s\t%s\t%.6g\n' % (name, bim[j][1], bim[j][4], b[j]))
        fd.write('%s\t%d\t%d\t%s.txt\n' % (name, c, N, name))
        ft.write('%s\t%d\t%d\t%g\t%g\t%d\t%s\t%g\t%.6g\n' % (name, c, N, h2, pc, causal.sum(), layout, fmiss, np.var(gt[:, ti])))
        print('%s: h2 %.4g, N %d, %d causal SNPs, var(g) in the held-out individuals %.4g' % (name, h2, N, causal.sum(), np.var(gt[:, ti])))
np.savez_compressed(os.path.join(a.truth, 'target.npz'), dos=dos, snp=np.array([b[1] for b in bim]),
                    a1=np.array([b[4] for b in bim]), a2=np.array([b[5] for b in bim]),
                    g=gt, traits=np.array([t[0] for t in traits]))
