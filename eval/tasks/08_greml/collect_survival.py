#!/usr/bin/env python3
"""Gather the frailty-variance estimates of one run into OUTDIR/estimates.tsv (group, trait, tau, se).
usage: collect_survival.py coxmm|fastgreml DATADIR OUTDIR"""
import os
import sys

import pandas as pd

kind, data, out = sys.argv[1:4]
rows = []
for g in open(os.path.join(data, 'groups.txt')).read().split():
    for t in open(os.path.join(data, g, 'traits.txt')).read().split():
        tau = se = float('nan')
        if kind == 'coxmm':
            p = os.path.join(out, '%s.%s.coxmm.txt' % (g, t))
            if os.path.exists(p) and os.path.getsize(p):
                tau = float(pd.read_csv(p, sep=r'\s+').sigma2g.iloc[0])
        else:
            p = os.path.join(out, '%s.%s.glmm.vc.csv' % (g, t))
            if os.path.exists(p):
                v = pd.read_csv(p)
                tau, se = float(v.tau.iloc[0]), float(v.se.iloc[0])
        rows.append((g, t, tau, se))
pd.DataFrame(rows, columns=['group', 'trait', 'tau', 'se']).to_csv(os.path.join(out, 'estimates.tsv'), sep='\t',
                                                                    index=False, float_format='%.8g', na_rep='NA')
