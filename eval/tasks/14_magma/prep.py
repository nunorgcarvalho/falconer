#!/usr/bin/env python3
"""Helpers of task 14 (MAGMA) that prepare inputs; none of them is timed.

  prep.py sets  --gmt ReactomePathways.gmt --gene-loc NCBI37.3.gene.loc --out reactome.sets [--min 10 --max 500]
        Reactome pathways (gene symbols) -> MAGMA --set-annot format: one line per set, the set
        name (the Reactome stable identifier) followed by Entrez gene ids.  Symbols are mapped
        through the gene-location file; sets with fewer than --min or more than --max mapped
        genes are left out.  <out>.names.tsv keeps identifier, pathway name and size.
        With --chr only genes on these chromosomes are counted and written; --random K adds K
        sets RANDOM_0001.. of genes drawn at random (sizes drawn from the written pathways).
  prep.py pval  --sumstats x.sumstats.gz --out x.pval
        Suite format (SNP A1 A2 Z N) -> MAGMA p-value file "SNP P N" (P two-sided from Z, printed
        with 12 significant digits; rows whose P underflows are written with P = 1e-300).
"""
import argparse
import math
import sys

import numpy as np
import pandas as pd


def sets(a):
    loc = pd.read_csv(a.gene_loc, sep=r'\s+', header=None, dtype=str)
    if a.chr:
        loc = loc[loc[1].isin(a.chr)]
    sym = dict(zip(loc[5], loc[0]))
    n_in = n_out = 0
    sizes = []
    with open(a.out, 'w') as fo, open(a.out + '.names.tsv', 'w') as fn:
        fn.write('SET\tNAME\tGENES_LISTED\tGENES_MAPPED\n')
        for line in open(a.gmt):
            f = line.rstrip('\n').split('\t')
            if len(f) < 3:
                continue
            n_in += 1
            ids = sorted({sym[g] for g in f[2:] if g in sym}, key=int)
            if not (a.min <= len(ids) <= a.max):
                continue
            n_out += 1
            sizes.append(len(ids))
            fo.write(f[1] + ' ' + ' '.join(ids) + '\n')
            fn.write('%s\t%s\t%d\t%d\n' % (f[1], f[0], len(f) - 2, len(ids)))
        rng = np.random.default_rng(a.seed)
        allg = loc[0].values
        for k in range(a.random):
            ids = sorted(rng.choice(allg, size=int(rng.choice(sizes)), replace=False), key=int)
            fo.write('RANDOM_%04d ' % (k + 1) + ' '.join(ids) + '\n')
            fn.write('RANDOM_%04d\trandom genes\t%d\t%d\n' % (k + 1, len(ids), len(ids)))
    print('%d pathways read, %d with %d-%d mapped genes written to %s' % (n_in, n_out, a.min, a.max, a.out))


def pval(a):
    d = pd.read_csv(a.sumstats, sep=r'\s+', usecols=['SNP', 'Z', 'N'], dtype={'SNP': str})
    d = d[np.isfinite(d.Z.values.astype(float))]
    from scipy.special import erfc
    p = erfc(np.abs(d.Z.values.astype(float)) / math.sqrt(2.0))
    p = np.maximum(p, 1e-300)
    with open(a.out, 'w') as f:
        f.write('SNP P N\n')
        for s, x, n in zip(d.SNP.values, p, d.N.values):
            f.write('%s %.12g %d\n' % (s, x, int(round(float(n)))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sets')
    s.add_argument('--gmt', required=True)
    s.add_argument('--gene-loc', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--min', type=int, default=10)
    s.add_argument('--max', type=int, default=500)
    s.add_argument('--chr', nargs='+', default=None)
    s.add_argument('--random', type=int, default=0)
    s.add_argument('--seed', type=int, default=1)
    s = sub.add_parser('pval')
    s.add_argument('--sumstats', required=True)
    s.add_argument('--out', required=True)
    a = ap.parse_args()
    {'sets': sets, 'pval': pval}[a.cmd](a)
