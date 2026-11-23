#!/usr/bin/env python3
"""
GWAS summary statistics with real LD, in PRS-CS's input formats.

For each chromosome the standardised genotypes X (n_ref x m) of a reference panel are used
both for the signal and for the sampling noise:

    marginal effect  =  X'(X b)/n_ref  +  X' e / sqrt(n_ref N),   e ~ N(0, I)

so that the marginal effects have mean R b and covariance R / N with R the panel's LD across
the whole chromosome (not only within LD blocks).  Causal effects are sparse and
frequency-dependent: a fraction `pcausal` of SNPs is causal with standardised effect variance
proportional to [2f(1-f)]^(1+alpha), scaled so that the trait has heritability `h2`.

Traits differ in heritability, GWAS sample size, polygenicity, file layout (BETA+SE, BETA+P,
OR+SE, OR+P), in which alleles are reported first, and in which SNPs are missing; none of
these numbers is known to PRS-CS or fastprscs.

    python sim/simulate_sumstats.py --bfile-chr /path/1000G.EUR. --out-dir sims [--traits spec.tsv]
"""
import argparse
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_ldref import read_bed  # noqa: E402

# name, h2, N, fraction causal, layout, fraction of SNPs missing from the file
DEFAULT = [
    ('t1', 0.50, 100000, 0.010, 'BETA_SE', 0.00),
    ('t2', 0.20, 50000, 0.100, 'BETA_P', 0.00),
    ('t3', 0.10, 20000, 0.001, 'OR_SE', 0.00),
    ('t4', 0.50, 500000, 0.001, 'BETA_SE', 0.03),
    ('t5', 0.30, 200000, 1.000, 'OR_P', 0.03),
    ('t6', 0.05, 10000, 0.010, 'BETA_P', 0.10),
]
HEAD = {'BETA_SE': 'SNP\tA1\tA2\tBETA\tSE\n', 'BETA_P': 'SNP\tA1\tA2\tBETA\tP\n',
        'OR_SE': 'SNP\tA1\tA2\tOR\tSE\n', 'OR_P': 'SNP\tA1\tA2\tOR\tP\n'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bfile-chr', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--traits', help='TSV: name h2 N pcausal layout missing (default: six built-in traits)')
    ap.add_argument('--chrom', default=','.join(str(c) for c in range(1, 23)))
    ap.add_argument('--alpha', type=float, default=-0.25)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    traits = DEFAULT
    if a.traits:
        traits = [(t[0], float(t[1]), int(t[2]), float(t[3]), t[4], float(t[5]))
                  for t in (l.split() for l in open(a.traits)) if t and not t[0].startswith('#')]
    chroms = [int(c) for c in a.chrom.split(',')]
    os.makedirs(a.out_dir, exist_ok=True)
    out = {t[0]: open(os.path.join(a.out_dir, t[0] + '.txt'), 'w') for t in traits}
    truth = {t[0]: open(os.path.join(a.out_dir, t[0] + '.truth.txt'), 'w') for t in traits}
    for t in traits:
        out[t[0]].write(HEAD[t[4]])
    bim_all = open(os.path.join(a.out_dir, 'target.bim'), 'w')
    m_tot = sum(sum(1 for _ in open(a.bfile_chr + '%d.bim' % c)) for c in range(1, 23)
                if os.path.exists(a.bfile_chr + '%d.bim' % c))
    for c in chroms:
        G, bim = read_bed(a.bfile_chr + str(c))
        n, m = G.shape
        for b in bim:
            bim_all.write('\t'.join(b) + '\n')
        X = G.astype(np.float32)
        miss = X < 0
        mu = np.where(miss, 0, X).sum(axis=0) / (n - miss.sum(axis=0))
        X = np.where(miss, mu, X)
        frq = np.clip(mu / 2.0, 1e-4, 1 - 1e-4).astype(np.float64)
        X -= mu
        sd = np.sqrt((X.astype(np.float64) ** 2).sum(axis=0) / n)
        sd[sd == 0] = 1.0
        X /= sd.astype(np.float32)
        het = 2 * frq * (1 - frq)
        for ti, (name, h2, N, pc, layout, fmiss) in enumerate(traits):
            rs = np.random.RandomState([a.seed, c, ti])
            causal = rs.random_sample(m) < pc
            b = np.where(causal, rs.standard_normal(m) * het ** ((1 + a.alpha) / 2), 0.0)
            g = X @ b.astype(np.float32)
            vg = float(np.var(g))
            if vg > 0:
                b *= np.sqrt(h2 * m / m_tot / vg)
                g *= np.sqrt(h2 * m / m_tot / vg)
            marg = (X.T @ g).astype(np.float64) / n + \
                (X.T @ rs.standard_normal(n).astype(np.float32)).astype(np.float64) / np.sqrt(float(n) * N)
            se = 1.0 / np.sqrt(N * het)
            beta = marg * np.sqrt(N) * se                      # per-allele effect of A1
            keep = rs.random_sample(m) >= fmiss
            swap = rs.random_sample(m) < 0.3
            pval = 2 * stats.norm.sf(np.abs(beta / se))
            f, ft = out[name], truth[name]
            for j in np.flatnonzero(keep):
                a1, a2, bj = bim[j][4], bim[j][5], beta[j]
                if swap[j]:
                    a1, a2, bj = a2, a1, -bj
                eff = bj if layout.startswith('BETA') else np.exp(bj)
                unc = se[j] if layout.endswith('SE') else pval[j]
                f.write('%s\t%s\t%s\t%.6g\t%.6g\n' % (bim[j][1], a1, a2, eff, unc))
            for j in np.flatnonzero(causal):
                ft.write('%d\t%s\t%s\t%.6g\n' % (c, bim[j][1], bim[j][4], b[j]))
        sys.stderr.write('chr%d: %d SNPs\n' % (c, m))
    for f in list(out.values()) + list(truth.values()) + [bim_all]:
        f.close()


if __name__ == '__main__':
    main()
