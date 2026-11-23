#!/usr/bin/env python3
"""Convert a GWAS in the suite's format (SNP A1 A2 Z N) to SMR's .ma format
(SNP A1 A2 freq b se p n), which needs per-allele effects and the allele frequency.

usage: make_ma.py --suite REPO --bfile PANEL(@) --sumstats IN --out OUT.ma [--chr 9 10 ...]

The frequency of A1 is taken from the panel; b = Z / sqrt(2 f (1 - f) (N + Z^2)), se = b / Z
(the effect on a trait of unit variance; SMR's documentation gives the same formula).
SNPs that are not in the panel with the same pair of alleles (either order, no strand
flips), or are monomorphic there, are left out: the published program needs every SNP in
the panel anyway.
"""
import argparse
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--suite', required=True)
ap.add_argument('--bfile', required=True)
ap.add_argument('--chr', nargs='+', default=None)
ap.add_argument('--sumstats', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
sys.path.insert(0, a.suite)
from falconer import smr as S, sumstats as gss  # noqa: E402

panel = S.Panel(a.bfile, a.chr)
d = gss.read(a.sumstats, required=('SNP', 'A1', 'A2', 'Z', 'N')).drop_duplicates('SNP')
d = d[np.isfinite(d.Z.values.astype(float))]
row = pd.Index(panel.snp).get_indexer(d.SNP.values)
d, row = d[row >= 0], row[row >= 0]
a1, a2 = d.A1.str.upper().values, d.A2.str.upper().values
same = (a1 == panel.a1[row]) & (a2 == panel.a2[row])
swap = (a1 == panel.a2[row]) & (a2 == panel.a1[row])
f = panel.a1_freq(row)
f = np.where(swap, 1.0 - f, f)
ok = (same | swap) & (f > 0) & (f < 1)
z, n = d.Z.values.astype(float), d.N.values.astype(float)
b, se = S.per_allele(z, n, f)
out = pd.DataFrame({'SNP': d.SNP.values, 'A1': a1, 'A2': a2, 'freq': np.round(f, 6), 'b': b, 'se': se,
                    'p': S.pchisq1(z * z), 'n': n.astype(int)})[ok]
out.to_csv(a.out, sep='\t', index=False, float_format='%.8g')
print('%s: %d SNPs written to %s (%d of the file not in the panel or monomorphic)' % (a.sumstats, len(out), a.out, len(z) - int(ok.sum())))
