#!/usr/bin/env python3
"""LDSC-munged summary statistics (SNP A1 A2 N Z, gzipped) -> PRS-CS layout (SNP A1 A2 BETA SE).

BETA = Z and SE = 1, so that PRS-CS's standardised effect BETA/SE/sqrt(N) is Z/sqrt(N).
Prints the median N, to be given as --n_gwas."""
import gzip
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
ns = []
with gzip.open(src, 'rt') as f, open(dst, 'w') as out:
    h = f.readline().split()
    i = {k: h.index(k) for k in ('SNP', 'A1', 'A2', 'N', 'Z')}
    out.write('SNP\tA1\tA2\tBETA\tSE\n')
    for line in f:
        t = line.split()
        if len(t) < len(h) or t[i['Z']] in ('', 'NA', 'nan'):
            continue
        out.write('%s\t%s\t%s\t%s\t1\n' % (t[i['SNP']], t[i['A1']], t[i['A2']], t[i['Z']]))
        ns.append(float(t[i['N']]))
print(int(np.median(ns)))
