#!/usr/bin/env python3
"""
Simulate GWAS summary statistics for many (genetically correlated) traits from a real
reference panel, with realistic LD and realistic messiness of the files.

Model (per trait t, on standardised genotypes X of the reference panel, n individuals):

    beta_t  ~ sparse, MAF- and annotation-dependent effects, correlated across traits
    z_t     = sqrt(N_t) * (X'X/n) beta_t  +  X' e_t / sqrt(n),      e_t ~ N(0, I_n)

i.e. marginal association statistics of a GWAS of size N_t whose LD is exactly the LD
of the panel (computed block by block, blocks of --block-cm centiMorgans), plus noise
with the correct LD-induced correlation.  Noise is correlated between traits
(--overlap-corr) to mimic sample overlap, which gives non-zero cross-trait intercepts.

Genetic architecture knobs (all drawn per trait from the ranges given, so that the set
of traits spans different h2 / N / polygenicity):
    --h2 LO,HI          SNP heritability
    --n LO,HI           GWAS sample size
    --p-causal LO,HI    fraction of reference SNPs that are causal (log-uniform)
    --alpha A           per-allele effect variance ~ [2p(1-p)]^A  (LDAK/"alpha" model)
    --enrich NAME:FOLD  annotation columns (from --annot-chr) with FOLD-times larger
                        per-SNP heritability
    --rg-factors K      traits load on K shared genetic factors -> a block rg structure

File realism: only the SNPs in --print-snps are written (as after munge_sumstats.py
--merge-alleles); per-trait random missing SNPs; per-SNP N varies; for a fraction of
SNPs the allele order (and, for some, the strand) is flipped with the Z sign changed
accordingly; a few rows carry missing values; strand-ambiguous SNPs are dropped (as
munge_sumstats.py does).

Output: OUT.<k>.sumstats.gz (SNP A1 A2 N Z), OUT.truth.tsv, OUT.truth_rg.tsv,
OUT.truth_intercepts.tsv, OUT.traits.txt (list of the files).

The simulated effects use ALL reference SNPs; LD is in-sample LD of a few hundred
individuals, so sum r^2 includes sampling noise that LD Scores (bias-corrected, 1 cM
window) do not: expect LDSC intercepts slightly above their nominal values and h2
slightly below truth.  The purpose is realistic inputs for equivalence/benchmark
testing, not a calibration study.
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


def rng_range(rng, spec, size, log=False):
    lo, hi = [float(v) for v in spec.split(',')] if ',' in spec else (float(spec), float(spec))
    if log:
        return np.exp(rng.uniform(np.log(lo), np.log(hi), size))
    return rng.uniform(lo, hi, size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bfile-chr', required=True, help='PLINK prefix; chromosome number is appended')
    ap.add_argument('--annot-chr', default=None, help='annot prefix (PREFIX<chr>.annot.gz) for --enrich')
    ap.add_argument('--print-snps', required=True, help='SNPs to write (one id per line)')
    ap.add_argument('--chroms', default='1-22')
    ap.add_argument('--n-traits', type=int, default=10)
    ap.add_argument('--h2', default='0.05,0.6')
    ap.add_argument('--n', default='30000,500000')
    ap.add_argument('--p-causal', default='0.0005,0.05')
    ap.add_argument('--alpha', type=float, default=-0.38)
    ap.add_argument('--enrich', default='', help='e.g. Coding_UCSC:8,Conserved_LindbladToh:6')
    ap.add_argument('--rg-factors', type=int, default=3)
    ap.add_argument('--overlap-corr', default='0,0.3',
                    help='range of the cross-trait noise correlation (sample overlap x phenotypic r)')
    ap.add_argument('--block-cm', type=float, default=2.0)
    ap.add_argument('--miss', default='0,0.05', help='range of the per-trait fraction of missing SNPs')
    ap.add_argument('--flip', type=float, default=0.3, help='fraction of traits with flipped alleles')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    T = a.n_traits
    lo, hi = a.chroms.split('-') if '-' in a.chroms else (a.chroms, a.chroms)
    chroms = list(range(int(lo), int(hi) + 1))

    # ---- trait parameters ----
    h2 = rng_range(rng, a.h2, T)
    Ns = np.round(rng_range(rng, a.n, T, log=True))
    pc = rng_range(rng, a.p_causal, T, log=True)
    K = max(1, a.rg_factors)
    load = rng.normal(size=(T, K)) * (rng.random((T, K)) < 0.6)   # sparse loadings
    uniq = rng.uniform(0.3, 1.0, T)
    Sg = load @ load.T + np.diag(uniq)
    d = np.sqrt(np.diag(Sg))
    Rg = Sg / np.outer(d, d)
    Lg = np.linalg.cholesky(Rg + 1e-10 * np.eye(T))
    # noise correlation (sample overlap): one-factor structure, positive definite
    lam = np.sqrt(rng_range(rng, a.overlap_corr, T))
    Ce = np.outer(lam, lam)
    np.fill_diagonal(Ce, 1.0)
    Le = np.linalg.cholesky(Ce + 1e-10 * np.eye(T))
    enrich = {}
    for item in filter(None, a.enrich.split(',')):
        nm, fold = item.split(':')
        enrich[nm] = float(fold)

    keep_ids = pd.Index(pd.read_csv(a.print_snps, header=None)[0].astype(str))
    t0 = time.time()

    # ---- pass 0: per-SNP variance weights (needs only allele frequencies) ----
    weights, tot_c = {}, 0.0
    for chrom in chroms:
        bfile = a.bfile_chr + str(chrom)
        bim = L.PlinkBIMFile(bfile + '.bim')
        fam = L.PlinkFAMFile(bfile + '.fam')
        geno = L.BedFile(bfile + '.bed', fam.n, bim.n)
        maf = geno.maf
        w = np.power(2 * maf * (1 - maf), 1.0 + a.alpha)   # variance of a standardised effect
        if enrich:
            ann = pd.read_csv(a.annot_chr + str(chrom) + '.annot.gz', sep=r'\s+',
                              usecols=['SNP'] + list(enrich))
            if not (ann.SNP.values == bim.df.SNP.values).all():
                raise ValueError('annot and bim SNPs differ')
            mult = np.ones(len(ann))
            for nm, fold in enrich.items():
                mult *= np.where(ann[nm].values > 0, fold, 1.0)
            w = w * mult[geno.kept_snps]
        weights[chrom] = w
        tot_c += float(w.sum())
    scale = np.sqrt(h2 / tot_c)                 # so that sum_j var(beta_j) = h2

    # ---- pass 1: effects and association statistics, block by block ----
    files = [gzip.open('%s.%d.sumstats.gz' % (a.out, t + 1), 'wt', compresslevel=4) for t in range(T)]
    for f in files:
        f.write('SNP\tA1\tA2\tN\tZ\n')
    miss = rng_range(rng, a.miss, T)
    flip_trait = rng.random(T) < a.flip
    sqrtN = np.sqrt(Ns)
    for chrom in chroms:
        bfile = a.bfile_chr + str(chrom)
        bim = L.PlinkBIMFile(bfile + '.bim')
        fam = L.PlinkFAMFile(bfile + '.fam')
        geno = L.BedFile(bfile + '.bed', fam.n, bim.n)
        kept, m, n = geno.kept_snps, geno.m, geno.n
        w = weights[chrom]
        cm = bim.df['CM'].values[kept]
        blk = np.floor((cm - cm.min()) / a.block_cm).astype(int)
        starts = np.concatenate(([0], np.nonzero(np.diff(blk))[0] + 1, [m]))
        snp = bim.df['SNP'].values[kept].astype(str)
        a1_all = bim.df['A1'].values[kept].astype(str)
        a2_all = bim.df['A2'].values[kept].astype(str)
        # as munge_sumstats.py: only A/C/G/T SNPs that are not strand ambiguous
        okal = np.array([(x in COMP) and (y in COMP) and x != y and COMP[x] != y
                         for x, y in zip(a1_all, a2_all)])
        sel = np.nonzero((keep_ids.get_indexer(snp) >= 0) & okal)[0]
        A1, A2 = a1_all[sel], a2_all[sel]
        snp = snp[sel]
        Zc = np.zeros((len(sel), T), dtype=np.float64)
        for b in range(len(starts) - 1):
            lo_, hi_ = starts[b], starts[b + 1]
            mb = hi_ - lo_
            X = geno.standardized(lo_, hi_).astype(np.float32)        # n x mb
            base = (rng.normal(size=(mb, T)) @ Lg.T)                  # correlated across traits
            u = rng.random(mb)
            beta = base * np.sqrt(w[lo_:hi_, None] / pc[None, :]) * (u[:, None] < pc[None, :])
            beta *= scale[None, :]                                    # nested causal sets
            e = rng.normal(size=(n, T)) @ Le.T                        # noise, correlated across traits
            v = (X @ beta.astype(np.float32)) * (sqrtN / n).astype(np.float32) + \
                (e / np.sqrt(n)).astype(np.float32)
            k0, k1 = np.searchsorted(sel, lo_), np.searchsorted(sel, hi_)
            if k1 > k0:
                Zc[k0:k1] = X[:, sel[k0:k1] - lo_].T @ v
        ns = len(sel)
        for t in range(T):
            z = Zc[:, t].copy()
            a1, a2 = A1.copy(), A2.copy()
            if flip_trait[t]:
                fl = rng.random(ns) < 0.5
                a1[fl], a2[fl] = A2[fl], A1[fl]
                z[fl] = -z[fl]
                st = rng.random(ns) < 0.1      # report some SNPs on the other strand
                a1[st] = [COMP.get(x, x) for x in a1[st]]
                a2[st] = [COMP.get(x, x) for x in a2[st]]
            nn = np.full(ns, Ns[t])
            low = rng.random(ns) < 0.2
            nn[low] = np.round(Ns[t] * rng.uniform(0.7, 1.0, int(low.sum())))
            keep = rng.random(ns) >= miss[t]
            na = rng.random(ns) < 0.002        # rows present but empty, as munge writes them
            df = pd.DataFrame({'SNP': snp, 'A1': a1, 'A2': a2,
                               'N': ['%.3f' % v for v in nn], 'Z': ['%.3f' % v for v in z]})
            df.loc[na, ['A1', 'A2', 'N', 'Z']] = ''
            df[keep].to_csv(files[t], sep='\t', index=False, header=False)
        print('chr%d: %d SNPs, %d blocks, %d written (%.0fs)' % (
            chrom, m, len(starts) - 1, ns, time.time() - t0), flush=True)
    for f in files:
        f.close()

    names = ['%s.%d.sumstats.gz' % (a.out, t + 1) for t in range(T)]
    with open(a.out + '.traits.txt', 'w') as f:
        f.write('\n'.join(names) + '\n')
    pd.DataFrame({'trait': np.arange(1, T + 1), 'file': names, 'h2': h2, 'N': Ns, 'p_causal': pc,
                  'frac_missing': miss, 'alleles_flipped': flip_trait}).to_csv(
        a.out + '.truth.tsv', sep='\t', index=False)
    pd.DataFrame(Rg).to_csv(a.out + '.truth_rg.tsv', sep='\t', index=False, header=False)
    pd.DataFrame(Ce).to_csv(a.out + '.truth_intercepts.tsv', sep='\t', index=False, header=False)
    print('done: %d traits in %.0fs' % (T, time.time() - t0))


if __name__ == '__main__':
    main()
