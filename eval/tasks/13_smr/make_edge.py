#!/usr/bin/env python3
"""Inputs for edge_cases.sh: the multi set's panel with missing genotype calls and one of its
GWAS with the irregularities of real files.

usage: make_edge.py --suite REPO --data DATA/smr/multi --out DATA/smr/edge [--seed 5]

  ref.{bed,bim,fam}  the panel with 1% of the calls set to missing
  messy.ma           trait sim1 with: wrong frequencies (3% of the SNPs, off by 0.25 to 0.5),
                     alleles that match nothing (1%), lower-case alleles (20%), standard error
                     NA (0.5%), effect NA (0.5%), frequency NA (10%), a duplicated SNP and SNPs
                     that are in no other file
  nofreq.ma          the same trait with every frequency NA
  badfreq.ma         ... with 8% wrong frequencies (the program stops: more than 5% fail)
"""
import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--suite', required=True)
ap.add_argument('--data', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=5)
a = ap.parse_args()
sys.path.insert(0, a.suite)
from falconer import geno  # noqa: E402

rng = np.random.default_rng(a.seed)
os.makedirs(a.out, exist_ok=True)
bed = geno.Bed(os.path.join(a.data, 'ref'))
pk = np.array(bed.packed)                      # m x bytes; 2 bits per call, code 1 = missing
for k in range(4):
    hit = rng.random(pk.shape) < 0.01
    if k >= (bed.n - 1) % 4 + 1:
        hit[:, -1] = False                     # padding bits of the last byte stay 0
    pk = np.where(hit, (pk & ~np.uint8(3 << (2 * k))) | np.uint8(1 << (2 * k)), pk).astype(np.uint8)
with open(os.path.join(a.out, 'ref.bed'), 'wb') as f:
    f.write(bytes([0x6c, 0x1b, 1]))
    f.write(pk.tobytes())
for e in ('bim', 'fam'):
    shutil.copy(os.path.join(a.data, 'ref.' + e), os.path.join(a.out, 'ref.' + e))
d = pd.read_csv(os.path.join(a.data, 'gwas', 'sim1.ma'), sep='\t', dtype={'SNP': str, 'A1': str, 'A2': str})
n = len(d)


def write(tab, name):
    tab.to_csv(os.path.join(a.out, name), sep='\t', index=False, na_rep='NA', float_format='%.8g')


def wrong_freq(tab, frac):
    u = rng.random(n) < frac
    tab.loc[u, 'freq'] = np.clip(tab.loc[u, 'freq'] + rng.choice([-1, 1], u.sum()) * rng.uniform(0.25, 0.5, u.sum()), 0.001, 0.999)
    return tab


m = wrong_freq(d.copy(), 0.03)
u = rng.random(n) < 0.01
m.loc[u, 'A1'] = 'CCT'
u = rng.random(n) < 0.2
m.loc[u, 'A1'], m.loc[u, 'A2'] = m.loc[u, 'A1'].str.lower(), m.loc[u, 'A2'].str.lower()
m.loc[rng.random(n) < 0.005, 'se'] = np.nan
m.loc[rng.random(n) < 0.005, 'b'] = np.nan
m.loc[rng.random(n) < 0.10, 'freq'] = np.nan
extra = m.iloc[:50].assign(SNP=['rsNEW%d' % i for i in range(50)])
write(pd.concat([m.iloc[:1000], m.iloc[[500]], extra, m.iloc[1000:]]), 'messy.ma')
write(d.assign(freq=np.nan), 'nofreq.ma')
write(wrong_freq(d.copy(), 0.08), 'badfreq.ma')
print('edge inputs written to', a.out)
