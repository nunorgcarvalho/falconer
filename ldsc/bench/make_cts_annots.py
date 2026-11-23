#!/usr/bin/env python3
"""Make K synthetic 'cell type' annotations (random genomic segments, like peak sets)
for one chromosome, in LDSC .annot.gz format.

usage: make_cts_annots.py BIM OUT_PREFIX K [SEED]
writes OUT_PREFIX<k>.<chr>.annot.gz for k = 1..K  (columns CHR BP SNP CM ANNOT)
Segment length ~ exponential (mean 5 kb); each annotation covers a random 1-10% of the
chromosome, so the files look like binarised ChIP/ATAC peak annotations.
"""
import sys

import numpy as np
import pandas as pd

bim_file, out, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
bim = pd.read_csv(bim_file, sep=r'\s+', header=None, names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'])
chrom = bim.CHR.iloc[0]
rng = np.random.default_rng(seed * 1000 + int(chrom))
bp = bim.BP.values
lo, hi = bp.min(), bp.max()
for k in range(1, K + 1):
    cover = rng.uniform(0.01, 0.10)
    nseg = int(cover * (hi - lo) / 5000)
    start = rng.uniform(lo, hi, nseg)
    length = rng.exponential(5000, nseg)
    order = np.argsort(start)
    start, end = start[order], (start + length)[order]
    # a SNP is annotated if it falls in any segment
    idx = np.searchsorted(start, bp, side='right') - 1
    cummax_end = np.maximum.accumulate(end)
    ann = (idx >= 0) & (bp <= cummax_end[np.maximum(idx, 0)])
    df = bim[['CHR', 'BP', 'SNP', 'CM']].copy()
    df['CT%d' % k] = ann.astype(int)
    df.to_csv('%s%d.%s.annot.gz' % (out, k, chrom), sep='\t', index=False, compression='gzip')
