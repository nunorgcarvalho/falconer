#!/usr/bin/env python3
"""
Simulate a realistic eQTL reference study from real genotypes, as input for weight
computation (FUSION.compute_weights.R / `fasttwas.py weights`).

For every selected gene the cis window is [start - W, end + W]; expression is

    expr = covariates * gamma  +  X_cis * beta  +  noise

with a random genetic architecture per gene (number of causal SNPs from one to highly
polygenic, cis-h2 from 0 to 0.5), covariates explaining ~20% of the variance, and an
arbitrary measurement scale.  The "study" genotypes are a random subset of the samples
of the input panel with a small fraction of genotype calls set to missing, so the
missing-data and monomorphic-SNP code paths of every tool are exercised.

Output (in --out):
    study.<chr>.{bed,bim,fam}      study genotypes (per chromosome)
    covar.txt                      FID IID C1..Ck (header), PLINK covariate format
    expr.bed.gz                    #chr start end gene_id <sample columns>  (batch input)
    genes/<gene>.{bed,bim,fam}     cis genotypes of one gene   (per-gene FUSION input)
    genes/<gene>.pheno             FID IID expression
    genes.tsv                      gene chr start end nsnp h2 ncausal (truth)
    truth_beta.tsv.gz              gene SNP A1 beta   (per-allele effect on std. expression)

With --shared-with OTHER_OUT the causal SNPs and (correlated) effects of the genes are
taken from another simulation (another ancestry): rho = --effect-corr.
"""
import argparse
import gzip
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fasttwas import plinkio  # noqa: E402
from fasttwas.bedwrite import pack, unpack, write_packed as write_bed  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bfile-chr', required=True, help='PLINK prefix; chromosome number is appended')
    ap.add_argument('--glist', required=True, help='gene list: chr start end name (hg19)')
    ap.add_argument('--chroms', default='22')
    ap.add_argument('--n-genes', type=int, default=40, help='genes per chromosome')
    ap.add_argument('--window', type=int, default=500000)
    ap.add_argument('--keep-n', type=int, default=0, help='random subset of samples (0 = all)')
    ap.add_argument('--miss', type=float, default=0.002, help='fraction of genotype calls set missing')
    ap.add_argument('--n-covar', type=int, default=5)
    ap.add_argument('--min-snps', type=int, default=50)
    ap.add_argument('--max-snps', type=int, default=0, help='skip genes with more cis SNPs (0 = no limit)')
    ap.add_argument('--shared-with', default=None)
    ap.add_argument('--effect-corr', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.join(a.out, 'genes'), exist_ok=True)
    chroms = []
    for part in a.chroms.split(','):
        lo, hi = (part.split('-') + [part])[:2]
        chroms += list(range(int(lo), int(hi) + 1))
    glist = pd.read_csv(a.glist, sep=r'\s+', header=None, names=['chr', 'start', 'end', 'gene'],
                        dtype={'chr': str})
    shared = None
    if a.shared_with:
        shared = pd.read_csv(os.path.join(a.shared_with, 'truth_beta.tsv.gz'), sep='\t')
        sg = pd.read_csv(os.path.join(a.shared_with, 'genes.tsv'), sep='\t')
        shared_h2 = dict(zip(sg.gene, sg.h2))
        shared = {g: d for g, d in shared.groupby('gene')}

    fam0 = plinkio.read_fam(a.bfile_chr + str(chroms[0]))
    n_all = len(fam0)
    keep = np.sort(rng.choice(n_all, a.keep_n, replace=False)) if a.keep_n and a.keep_n < n_all \
        else np.arange(n_all)
    n = len(keep)
    fam = fam0.iloc[keep].reset_index(drop=True).copy()
    fam['PHENO'] = -9
    # covariates: continuous "PCs"/technical factors, one binary, one age-like
    C = rng.normal(size=(n, a.n_covar))
    if a.n_covar >= 2:
        C[:, -1] = rng.integers(0, 2, n)
        C[:, -2] = np.round(rng.uniform(20, 80, n))
    cov = pd.DataFrame(C, columns=['C%d' % (k + 1) for k in range(a.n_covar)])
    cov.insert(0, 'IID', fam.IID.values)
    cov.insert(0, 'FID', fam.FID.values)
    cov.to_csv(os.path.join(a.out, 'covar.txt'), sep=' ', index=False, float_format='%.6g')
    Cs = (C - C.mean(0)) / C.std(0)

    truth, betas, expr_rows = [], [], []
    for chrom in chroms:
        bed = plinkio.Bed(a.bfile_chr + str(chrom))
        codes = unpack(bed.packed, bed.n)[:, keep]
        if a.miss > 0:
            codes[rng.random(codes.shape) < a.miss] = 1
        packed = pack(codes)
        write_bed(os.path.join(a.out, 'study.%d' % chrom), packed, bed.bim, fam)
        bp = bed.bim.BP.values
        g = glist[glist.chr == str(chrom)].drop_duplicates('gene')
        if shared is not None:
            g = g[g.gene.isin(shared)]
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 30)))
        done = 0
        for row in g.itertuples():
            if done >= a.n_genes:
                break
            lo, hi = np.searchsorted(bp, [row.start - a.window, row.end + a.window + 1])
            m = hi - lo
            if m < a.min_snps or (a.max_snps and m > a.max_snps):
                continue
            cg = codes[lo:hi]
            X = np.array([2.0, np.nan, 1.0, 0.0])[cg]                     # (m, n) A1 dosage
            mu = np.nanmean(X, axis=1)
            X = np.where(np.isnan(X), mu[:, None], X) - mu[:, None]
            sd = X.std(axis=1)
            poly = np.nonzero(sd > 0)[0]
            if len(poly) < a.min_snps:
                continue
            if shared is not None:
                d = shared[row.gene]
                idx = pd.Index(bed.bim.SNP.values[lo:hi]).get_indexer(d.SNP.values)
                ok = (idx >= 0)
                ok[ok] &= sd[idx[ok]] > 0
                causal = idx[ok]
                b0 = d.beta.values[ok]
                h2 = shared_h2[row.gene] * rng.uniform(0.6, 1.4)
                if len(causal) == 0:
                    h2, eff = 0.0, np.zeros(0)
                else:
                    sc = b0.std() if len(b0) > 1 and b0.std() > 0 else max(abs(b0).max(), 1e-12)
                    eff = a.effect_corr * b0 / sc + np.sqrt(1 - a.effect_corr ** 2) * rng.normal(size=len(b0))
            else:
                u = rng.random()
                h2 = 0.0 if u < 0.1 else (rng.uniform(0.02, 0.1) if u < 0.4 else rng.uniform(0.1, 0.5))
                k = rng.choice([1, 1, 2, 3, 5, 10, max(1, len(poly) // 3)])
                causal = np.sort(rng.choice(poly, min(k, len(poly)), replace=False))
                eff = rng.normal(size=len(causal))
            h2 = min(h2, 0.9)
            gv = (eff / sd[causal]) @ X[causal] if len(causal) else np.zeros(n)
            if h2 > 0 and gv.std() > 0:
                scale_g = np.sqrt(h2) / gv.std()
            else:
                scale_g, h2 = 0.0, 0.0
            gv = gv * scale_g
            noise = rng.normal(size=n) * np.sqrt(1 - h2)
            gam = rng.normal(size=a.n_covar)
            cv = Cs @ gam
            cv = cv / cv.std() * np.sqrt(0.25)                            # 20% of total variance
            y = 5.0 + 2.0 * (gv + noise + cv)
            name = row.gene
            sub = bed.bim.iloc[lo:hi]
            write_bed(os.path.join(a.out, 'genes', name), packed[lo:hi], sub, fam)
            ph = fam[['FID', 'IID']].copy()
            ph['Y'] = ['%.6f' % v for v in y]
            ph.to_csv(os.path.join(a.out, 'genes', name + '.pheno'), sep=' ', header=False, index=False)
            expr_rows.append([str(chrom), row.start, row.end, name] + ['%.6f' % v for v in y])
            truth.append((name, chrom, row.start, row.end, m, h2, len(causal)))
            for j, e in zip(causal, eff):
                betas.append((name, sub.SNP.values[j], sub.A1.values[j], e / sd[j] * scale_g))
            done += 1
        print('chr%d: %d genes' % (chrom, done), flush=True)
    pd.DataFrame(truth, columns=['gene', 'chr', 'start', 'end', 'nsnp', 'h2', 'ncausal']).to_csv(
        os.path.join(a.out, 'genes.tsv'), sep='\t', index=False)
    pd.DataFrame(betas, columns=['gene', 'SNP', 'A1', 'beta']).to_csv(
        os.path.join(a.out, 'truth_beta.tsv.gz'), sep='\t', index=False)
    with gzip.open(os.path.join(a.out, 'expr.bed.gz'), 'wt') as f:
        f.write('#chr\tstart\tend\tgene_id\t' + '\t'.join(fam.IID.astype(str)) + '\n')
        for r in expr_rows:
            f.write('\t'.join(str(v) for v in r) + '\n')


if __name__ == '__main__':
    main()
