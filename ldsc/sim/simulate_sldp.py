#!/usr/bin/env python3
"""
Simulate inputs for signed LD profile (SLDP) regression from a real reference panel:

  * K signed annotations ("TF binding effect predictions"): sparse, signed, continuous
    values at a small fraction of SNPs clustered in short segments; written per
    chromosome as PREFIX<chr>.sannot.gz (SNP A1 A2 + one column per annotation), with a
    fraction of rows reported on the opposite allele / strand (sign flipped accordingly)
    to exercise allele reconciliation;
  * GWAS summary statistics for T traits with realistic LD (as simulate_sumstats.py), in
    which the first --n-directional traits have a genome-wide directional effect of
    one annotation: beta = mu * v + polygenic effects, with signed correlation
    r_f = corr(beta, v) set by --rf.

Outputs: OUT.annot.<chr>.sannot.gz, OUT.<t>.sumstats.gz, OUT.truth.tsv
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
    ap.add_argument('--print-snps', required=True)
    ap.add_argument('--chroms', default='1-22')
    ap.add_argument('--n-annots', type=int, default=20)
    ap.add_argument('--annot-density', default='0.002,0.02')
    ap.add_argument('--n-traits', type=int, default=4)
    ap.add_argument('--n-directional', type=int, default=2)
    ap.add_argument('--rf', type=float, default=0.05, help='signed correlation between effects and the annotation')
    ap.add_argument('--h2', default='0.2,0.5')
    ap.add_argument('--n', default='100000,400000')
    ap.add_argument('--p-causal', type=float, default=0.01)
    ap.add_argument('--block-cm', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    lo, hi = a.chroms.split('-') if '-' in a.chroms else (a.chroms, a.chroms)
    chroms = list(range(int(lo), int(hi) + 1))
    K, T = a.n_annots, a.n_traits
    dens = np.exp(rng.uniform(*np.log([float(v) for v in a.annot_density.split(',')]), K))
    h2 = rng.uniform(*[float(v) for v in a.h2.split(',')], T)
    Ns = np.round(np.exp(rng.uniform(*np.log([float(v) for v in a.n.split(',')]), T)))
    keep_ids = pd.Index(pd.read_csv(a.print_snps, header=None)[0].astype(str))
    t0 = time.time()

    # ---- pass 0: annotations (kept in memory) and normalisers ----
    ann, info = {}, {}
    sq = np.zeros(K)
    tot_w = 0.0
    for chrom in chroms:
        bfile = a.bfile_chr + str(chrom)
        bim = L.PlinkBIMFile(bfile + '.bim')
        fam = L.PlinkFAMFile(bfile + '.fam')
        geno = L.BedFile(bfile + '.bed', fam.n, bim.n)
        if geno.m != bim.n:
            raise ValueError('reference panel has monomorphic SNPs; filter them first')
        m = geno.m
        V = np.zeros((m, K), dtype=np.float32)
        for k in range(K):
            nseg = max(1, int(dens[k] * m / 8))
            st = rng.integers(0, m, nseg)
            ln = 1 + rng.poisson(7, nseg)
            for s_, l_ in zip(st, ln):
                V[s_:s_ + l_, k] = rng.normal(size=min(l_, m - s_))
        ann[chrom] = V
        sq += (V.astype(np.float64) ** 2).sum(axis=0)
        w = np.power(2 * geno.maf * (1 - geno.maf), 0.62)
        tot_w += float(w.sum())
        info[chrom] = (geno, bim, w)
        # write the signed annotation, with allele flips for a subset of rows
        a1 = bim.df['A1'].values.astype(str).copy()
        a2 = bim.df['A2'].values.astype(str).copy()
        Vw = V.astype(np.float64).copy()
        fl = rng.random(m) < 0.3
        a1[fl], a2[fl] = bim.df['A2'].values.astype(str)[fl], bim.df['A1'].values.astype(str)[fl]
        Vw[fl] *= -1
        st_ = rng.random(m) < 0.1
        a1[st_] = [COMP.get(x, x) for x in a1[st_]]
        a2[st_] = [COMP.get(x, x) for x in a2[st_]]
        df = pd.DataFrame({'SNP': bim.df['SNP'].values, 'A1': a1, 'A2': a2})
        for k in range(K):
            df['TF%d' % (k + 1)] = np.round(Vw[:, k], 5)
        df.to_csv('%s.annot.%d.sannot.gz' % (a.out, chrom), sep='\t', index=False, compression='gzip')
        print('chr%d: annotations written (%.0fs)' % (chrom, time.time() - t0), flush=True)

    # directional component: beta = mu * v with mu^2 |v|^2 = rf^2 h2
    which = np.array([t % K for t in range(T)])
    mu = np.where(np.arange(T) < a.n_directional, a.rf * np.sqrt(h2 / sq[which]), 0.0)
    files = [gzip.open('%s.%d.sumstats.gz' % (a.out, t + 1), 'wt', compresslevel=4) for t in range(T)]
    for f in files:
        f.write('SNP\tA1\tA2\tN\tZ\n')
    for chrom in chroms:
        geno, bim, w = info[chrom]
        m, n = geno.m, geno.n
        V = ann[chrom]
        cm = bim.df['CM'].values
        blk = np.floor((cm - cm.min()) / a.block_cm).astype(int)
        starts = np.concatenate(([0], np.nonzero(np.diff(blk))[0] + 1, [m]))
        snp = bim.df['SNP'].values.astype(str)
        A1 = bim.df['A1'].values.astype(str)
        A2 = bim.df['A2'].values.astype(str)
        okal = np.array([(x in COMP) and (y in COMP) and x != y and COMP[x] != y for x, y in zip(A1, A2)])
        sel = np.nonzero((keep_ids.get_indexer(snp) >= 0) & okal)[0]
        Z = np.zeros((len(sel), T))
        for b in range(len(starts) - 1):
            lo_, hi_ = starts[b], starts[b + 1]
            mb = hi_ - lo_
            # standardised count of A1 (the .bed stores A2 counts): sign matters here
            X = -geno.standardized(lo_, hi_).astype(np.float32)
            poly = rng.normal(size=(mb, T)) * (rng.random(mb) < a.p_causal)[:, None] * \
                np.sqrt(w[lo_:hi_, None] / a.p_causal / tot_w * (h2 * (1 - a.rf ** 2 * (mu != 0)))[None, :])
            beta = poly + V[lo_:hi_][:, which].astype(np.float64) * mu[None, :]
            v = (X @ beta.astype(np.float32)) * (np.sqrt(Ns) / n).astype(np.float32) + \
                (rng.normal(size=(n, T)) / np.sqrt(n)).astype(np.float32)
            k0, k1 = np.searchsorted(sel, lo_), np.searchsorted(sel, hi_)
            if k1 > k0:
                Z[k0:k1] = X[:, sel[k0:k1] - lo_].T @ v
        for t in range(T):
            pd.DataFrame({'SNP': snp[sel], 'A1': A1[sel], 'A2': A2[sel], 'N': '%.3f' % Ns[t],
                          'Z': ['%.3f' % v for v in Z[:, t]]}).to_csv(files[t], sep='\t', index=False, header=False)
        print('chr%d: GWAS statistics written (%.0fs)' % (chrom, time.time() - t0), flush=True)
    for f in files:
        f.close()
    pd.DataFrame({'trait': np.arange(1, T + 1), 'h2': h2, 'N': Ns,
                  'directional_annot': ['TF%d' % (which[t] + 1) if mu[t] != 0 else 'none' for t in range(T)],
                  'rf': np.where(mu != 0, a.rf, 0.0)}).to_csv(a.out + '.truth.tsv', sep='\t', index=False)
    print('done in %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
