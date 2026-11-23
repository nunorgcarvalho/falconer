#!/usr/bin/env python3
"""Stage one set of the imputation task: restrict each GWAS to the set's chromosomes, hide a
random part of its SNPs, and keep the hidden Z-scores as truth.

usage: make_masked.py --bfile PANEL.@ --chr 22 [21 ...] --hide 0.2 --seed 1 --data DIR --truth DIR \\
                      NAME=SUMSTATS [NAME=SUMSTATS ...]

Only SNPs that are in the panel with matching, non-ambiguous alleles can be hidden (others
stay in the input: a tool is free to use or drop them).  The same SNPs are hidden for
every trait that has them, as when all traits come from one genotyping platform.
DIR/<name>.sumstats.gz   input: SNP A1 A2 Z N (the file's own alleles)
TRUTH/<name>.tsv         hidden SNPs: SNP CHR BP A1 A2 Z N, alleles and sign as in the panel
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--bfile', required=True)
ap.add_argument('--chr', nargs='+', required=True)
ap.add_argument('--hide', type=float, default=0.2)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--data', required=True)
ap.add_argument('--truth', required=True)
ap.add_argument('--suite', required=True, help='repository root (for falconer.sumstats)')
ap.add_argument('traits', nargs='+')
a = ap.parse_args()
sys.path.insert(0, a.suite)
from falconer import sumstats as gss  # noqa: E402

os.makedirs(a.data, exist_ok=True)
os.makedirs(a.truth, exist_ok=True)
bim = pd.concat([pd.read_csv(a.bfile.replace('@', c) + '.bim', sep=r'\s+', header=None,
                             names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'], dtype={'CHR': str, 'SNP': str})
                 for c in a.chr]).drop_duplicates('SNP').set_index('SNP')
rng = np.random.default_rng(a.seed)
hidden = pd.Series(rng.random(len(bim)) < a.hide, index=bim.index)       # one draw per panel SNP
pol = gss.LDSC
for spec in a.traits:
    name, path = spec.split('=', 1)
    d = gss.read(path, required=('SNP', 'A1', 'A2', 'Z'), optional=('N',)).drop_duplicates('SNP')
    d = d[d.SNP.isin(bim.index)]
    b = bim.loc[d.SNP.values]
    keep, flip = pol.align(pol.encode(d.A1.values), pol.encode(d.A2.values), pol.encode(b.A1.values), pol.encode(b.A2.values))
    hide = keep & hidden.loc[d.SNP.values].values & np.isfinite(d.Z.values.astype(float))
    d[~hide][['SNP', 'A1', 'A2', 'Z', 'N']].to_csv(os.path.join(a.data, name + '.sumstats.gz'), sep='\t', index=False)
    t = pd.DataFrame({'SNP': d.SNP.values[hide], 'CHR': b.CHR.values[hide], 'BP': b.BP.values[hide],
                      'A1': b.A1.values[hide], 'A2': b.A2.values[hide],
                      'Z': np.where(flip, -d.Z.values.astype(float), d.Z.values.astype(float))[hide], 'N': d.N.values[hide]})
    t.to_csv(os.path.join(a.truth, name + '.tsv'), sep='\t', index=False)
    print('%s: %d SNPs on chr %s in the panel, %d hidden, %d left as input' % (name, len(d), ','.join(a.chr), hide.sum(), (~hide).sum()))
