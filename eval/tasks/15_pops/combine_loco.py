#!/usr/bin/env python3
"""Leave-one-chromosome-out scores from the published program's per-chromosome runs (untimed helper).

    combine_loco.py GENE_ANNOT OUTDIR "TRAITS" "CHROMOSOMES"

Reads OUTDIR/pops.<trait>.loco_chr<c>.preds and writes OUTDIR/pops.<trait>.loco.preds (ENSGID, CHR, PoPS_Score, Y,
Y_proj): each gene of chromosome c takes its score and projected Z from the run that left c out; genes of other
chromosomes are left empty.  Same columns as `falconer pops --loco-chr`."""
import sys

import numpy as np
import pandas as pd

annot, out, traits, chroms = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4].split()
chrom = pd.read_csv(annot, sep=r'\s+', dtype={'CHR': str}).set_index('ENSGID').CHR
for t in traits:
    res = None
    for c in chroms:
        p = pd.read_csv('%s/pops.%s.loco_chr%s.preds' % (out, t, c), sep='\t')
        if res is None:
            res = pd.DataFrame({'ENSGID': p.ENSGID, 'CHR': chrom.reindex(p.ENSGID).values, 'PoPS_Score': np.nan, 'Y': p.Y,
                                'Y_proj': np.nan})
        m = (res.CHR == c).values
        res.loc[m, 'PoPS_Score'] = p.PoPS_Score.values[m]
        res.loc[m, 'Y_proj'] = p.Y_proj.values[m]
    res.to_csv('%s/pops.%s.loco.preds' % (out, t), sep='\t', index=False)
