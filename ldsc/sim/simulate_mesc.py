#!/usr/bin/env python3
"""
Simulate the inputs of MESC (mediated expression score regression) from a real
reference panel:

  * an expression matrix for the panel's individuals, with a realistic cis-eQTL
    architecture (a fraction of genes with zero cis-heritability, the rest with a
    skewed h2cis distribution and 1-5 causal cis-eQTLs each);
  * cis-eQTL summary statistics computed from that expression matrix;
  * GWAS summary statistics for a trait whose heritability is partly mediated by the
    simulated expression (known h2med), with realistic LD (same scheme as
    simulate_sumstats.py), written in LDSC .sumstats format.

Mediated effects: alpha_g ~ N(0, tau) for a random fraction of genes, with tau scaled so
that sum_g alpha_g^2 h2cis_g = h2med; the per-SNP mediated effect is sum_g alpha_g w_g
(w_g = cis-eQTL effects).  Direct effects are polygenic on all reference SNPs.

Outputs (OUT = --out):
  OUT.expression.txt.gz   GENE CHR GENE_COORD <one column per individual>
  OUT.eqtl.txt            GENE GENE_LOC SNP CHROM BP N Z   (sorted by chromosome, gene)
  OUT.covar               FID IID C1 C2 (expression covariates; included in the expression)
  OUT.<k>.sumstats.gz     GWAS traits k = 1..--n-traits
  OUT.truth_genes.tsv, OUT.truth_traits.tsv
"""
import argparse
import gzip
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fastldsc import ldscore as L  # noqa: E402

COMP = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bfile-chr', required=True)
    ap.add_argument('--gene-coords', required=True, help='Chr Start Gene_symbol ENSG_ID (MESC data/gene_coords.txt)')
    ap.add_argument('--hm3', required=True, help='SNPs usable as eQTLs / written to sumstats')
    ap.add_argument('--chroms', default='1-22')
    ap.add_argument('--n-traits', type=int, default=3)
    ap.add_argument('--h2', default='0.2,0.5')
    ap.add_argument('--prop-med', default='0.05,0.4', help='range of h2med / h2')
    ap.add_argument('--n', default='50000,300000')
    ap.add_argument('--frac-zero-h2cis', type=float, default=0.25)
    ap.add_argument('--frac-causal-genes', type=float, default=0.2)
    ap.add_argument('--p-causal', type=float, default=0.005)
    ap.add_argument('--block-cm', type=float, default=2.0)
    ap.add_argument('--window', type=float, default=5e5)
    ap.add_argument('--max-genes-per-chr', type=int, default=0, help='0 = all')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    lo, hi = a.chroms.split('-') if '-' in a.chroms else (a.chroms, a.chroms)
    chroms = list(range(int(lo), int(hi) + 1))
    T = a.n_traits
    rr = lambda spec, size: rng.uniform(*[float(v) for v in spec.split(',')], size)  # noqa: E731
    h2 = rr(a.h2, T)
    pmed = rr(a.prop_med, T)
    Ns = np.round(np.exp(rng.uniform(*np.log([float(v) for v in a.n.split(',')]), T)))
    genes = pd.read_csv(a.gene_coords, sep=r'\s+')
    genes = genes[genes['Chr'].astype(str).isin([str(c) for c in chroms])].copy()
    genes['Chr'] = genes['Chr'].astype(int)
    genes = genes.drop_duplicates('ENSG_ID')
    hm3 = pd.Index(pd.read_csv(a.hm3, header=None)[0].astype(str))
    t0 = time.time()

    # ---- pass 1: expression, eQTL statistics, per-SNP mediated effects (unscaled) ----
    fam = L.PlinkFAMFile(a.bfile_chr + str(chroms[0]) + '.fam')
    n = fam.n
    iid = fam.df['IID'].astype(str).values
    covar = rng.normal(size=(n, 2))
    fam_full = pd.read_csv(a.bfile_chr + str(chroms[0]) + '.fam', sep=r'\s+', header=None)
    pd.DataFrame({'FID': fam_full[0], 'IID': fam_full[1], 'C1': covar[:, 0], 'C2': covar[:, 1]}).to_csv(
        a.out + '.covar', sep='\t', index=False, float_format='%.6f')
    fexp = gzip.open(a.out + '.expression.txt.gz', 'wt', compresslevel=4)
    fexp.write('GENE\tCHR\tGENE_COORD\t' + '\t'.join(iid) + '\n')
    feq = open(a.out + '.eqtl.txt', 'w')
    feq.write('GENE\tGENE_LOC\tSNP\tCHROM\tBP\tN\tZ\n')
    truth = []
    med = {}       # chrom -> (T x m_all) mediated effect accumulators (before scaling)
    medvar = np.zeros(T)
    geno = {}
    for chrom in chroms:
        bfile = a.bfile_chr + str(chrom)
        bim = L.PlinkBIMFile(bfile + '.bim')
        g = L.BedFile(bfile + '.bed', n, bim.n)
        kept = g.kept_snps
        snp = bim.df['SNP'].values[kept].astype(str)
        bp = bim.df['BP'].values[kept]
        is_hm3 = hm3.get_indexer(snp) >= 0
        hidx = np.nonzero(is_hm3)[0]
        Xh = np.empty((n, len(hidx)), dtype=np.float32)
        for s0 in range(0, len(hidx), 4096):       # standardised HM3 genotypes of the chromosome
            cols = hidx[s0:s0 + 4096]
            G = g.unpack(kept[cols]).astype(np.float32).T
            G[G == 9] = np.nan
            mu = np.nanmean(G, axis=0)
            G = np.where(np.isnan(G), mu, G) - mu
            sd = G.std(axis=0)
            sd[sd == 0] = 1
            Xh[:, s0:s0 + 4096] = G / sd
        hbp, hsnp = bp[hidx], snp[hidx]
        m_all = g.m
        acc = np.zeros((T, m_all), dtype=np.float64)
        gl = genes[genes['Chr'] == chrom].sort_values('Start')
        if a.max_genes_per_chr:
            gl = gl.iloc[np.sort(rng.choice(len(gl), min(len(gl), a.max_genes_per_chr), replace=False))]
        for _, row in gl.iterrows():
            lo_, hi_ = np.searchsorted(hbp, row['Start'] - a.window), np.searchsorted(hbp, row['Start'] + a.window, 'right')
            mc = hi_ - lo_
            if mc < 30:
                continue
            Xc = Xh[:, lo_:hi_]
            h2c = 0.0 if rng.random() < a.frac_zero_h2cis else min(0.8, rng.beta(1.0, 5.0))
            k = min(mc, 1 + rng.poisson(1.5))
            w = np.zeros(mc)
            if h2c > 0:
                cs = rng.choice(mc, k, replace=False)
                w[cs] = rng.normal(size=k)
                gv = Xc @ w
                w *= np.sqrt(h2c) / gv.std()
            gv = Xc @ w
            e = gv + np.sqrt(1 - h2c) * rng.normal(size=n) + covar @ rng.normal(size=2) * 0.3
            fexp.write('%s\t%d\t%d\t' % (row['ENSG_ID'], chrom, row['Start']) +
                       '\t'.join('%.5f' % v for v in e) + '\n')
            # marginal cis-eQTL statistics (covariates regressed out)
            A = np.c_[np.ones(n), covar]
            er = e - A @ np.linalg.lstsq(A, e, rcond=None)[0]
            er = (er - er.mean()) / er.std()
            z = (Xc.T @ er) / np.sqrt(n)
            for j in range(mc):
                feq.write('%s\t%d\t%s\t%d\t%d\t%d\t%.4f\n' % (row['ENSG_ID'], row['Start'], hsnp[lo_ + j],
                                                              chrom, hbp[lo_ + j], n, z[j]))
            causal = rng.random() < a.frac_causal_genes
            alpha = rng.normal(size=T) * causal
            if h2c > 0 and causal:
                acc[:, hidx[lo_:hi_]] += alpha[:, None] * w[None, :]
                medvar += alpha ** 2 * h2c
            truth.append((row['ENSG_ID'], chrom, row['Start'], mc, h2c, k if h2c > 0 else 0, causal))
        med[chrom] = acc
        geno[chrom] = (g, bim, kept, snp, is_hm3)
        print('chr%d: %d genes simulated (%.0fs)' % (chrom, sum(1 for t_ in truth if t_[1] == chrom),
                                                    time.time() - t0), flush=True)
    fexp.close()
    feq.close()
    pd.DataFrame(truth, columns=['Gene', 'Chrom', 'Coord', 'n_cis_snps', 'h2cis', 'n_eqtl', 'trait_causal']).to_csv(
        a.out + '.truth_genes.tsv', sep='\t', index=False)

    # ---- pass 2: GWAS statistics ----
    h2med = h2 * pmed
    sc_med = np.sqrt(h2med / np.maximum(medvar, 1e-30))
    tot_w = sum(float(np.power(2 * geno[c][0].maf * (1 - geno[c][0].maf), 0.62).sum()) for c in chroms)
    files = [gzip.open('%s.%d.sumstats.gz' % (a.out, t + 1), 'wt', compresslevel=4) for t in range(T)]
    for f in files:
        f.write('SNP\tA1\tA2\tN\tZ\n')
    for chrom in chroms:
        g, bim, kept, snp, is_hm3 = geno[chrom]
        m = g.m
        wv = np.power(2 * g.maf * (1 - g.maf), 0.62)
        cm = bim.df['CM'].values[kept]
        blk = np.floor((cm - cm.min()) / a.block_cm).astype(int)
        starts = np.concatenate(([0], np.nonzero(np.diff(blk))[0] + 1, [m]))
        a1 = bim.df['A1'].values[kept].astype(str)
        a2 = bim.df['A2'].values[kept].astype(str)
        okal = np.array([(x in COMP) and (y in COMP) and x != y and COMP[x] != y for x, y in zip(a1, a2)])
        sel = np.nonzero(is_hm3 & okal)[0]
        Z = np.zeros((len(sel), T))
        for b in range(len(starts) - 1):
            lo_, hi_ = starts[b], starts[b + 1]
            X = g.standardized(lo_, hi_).astype(np.float32)
            mb = hi_ - lo_
            direct = rng.normal(size=(mb, T)) * (rng.random(mb) < a.p_causal)[:, None] * \
                np.sqrt(wv[lo_:hi_, None] / a.p_causal / tot_w * (h2 - h2med)[None, :])
            beta = direct + (med[chrom][:, lo_:hi_] * sc_med[:, None]).T
            v = (X @ beta.astype(np.float32)) * (np.sqrt(Ns) / n).astype(np.float32) + \
                (rng.normal(size=(n, T)) / np.sqrt(n)).astype(np.float32)
            k0, k1 = np.searchsorted(sel, lo_), np.searchsorted(sel, hi_)
            if k1 > k0:
                Z[k0:k1] = X[:, sel[k0:k1] - lo_].T @ v
        for t in range(T):
            pd.DataFrame({'SNP': snp[sel], 'A1': a1[sel], 'A2': a2[sel], 'N': '%.3f' % Ns[t],
                          'Z': ['%.3f' % v for v in Z[:, t]]}).to_csv(files[t], sep='\t', index=False, header=False)
        print('chr%d: GWAS statistics written (%.0fs)' % (chrom, time.time() - t0), flush=True)
    for f in files:
        f.close()
    pd.DataFrame({'trait': np.arange(1, T + 1), 'file': ['%s.%d.sumstats.gz' % (a.out, t + 1) for t in range(T)],
                  'h2': h2, 'h2med': h2med, 'N': Ns}).to_csv(a.out + '.truth_traits.tsv', sep='\t', index=False)
    print('done in %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
