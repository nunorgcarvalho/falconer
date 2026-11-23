#!/usr/bin/env python3
"""Compare two fasttwas weight runs of the same data (e.g. --fusion_compat vs default):
heritability gate, h2 and its SE, per-model weight differences and CV R2 changes.

usage: compare_modes.py RUN_A RUN_B      (the --out prefixes of batch runs: RUN.hsq.tsv and RUN/<id>.wgt.RDat)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fasttwas import rdata  # noqa: E402
from fasttwas.panel import _num  # noqa: E402

A, B = sys.argv[1].rstrip('/'), sys.argv[2].rstrip('/')
if os.path.exists(A + '.hsq.tsv') and os.path.exists(B + '.hsq.tsv'):
    a = pd.read_csv(A + '.hsq.tsv', sep='\t').set_index('ID')
    b = pd.read_csv(B + '.hsq.tsv', sep='\t').set_index('ID').reindex(a.index)
    oka, okb = a.STATUS == 'ok', b.STATUS == 'ok'
    print('phenotypes %d; pass the heritability gate: A %d, B %d, both %d' % (len(a), oka.sum(), okb.sum(), (oka & okb).sum()))
    both = oka & okb
    d = (b.HSQ - a.HSQ)[both]
    print('h2 (B - A): mean %+.2e, max |diff| %.2e;  SE ratio B/A: median %.4f (min %.4f, max %.4f)' % (
        d.mean(), d.abs().max(), (b['HSQ.SE'] / a['HSQ.SE'])[both].median(), (b['HSQ.SE'] / a['HSQ.SE'])[both].min(),
        (b['HSQ.SE'] / a['HSQ.SE'])[both].max()))
res = {}
for f in sorted(glob.glob(os.path.join(A, '*.wgt.RDat'))):
    g = os.path.basename(f)
    if not os.path.exists(os.path.join(B, g)):
        continue
    x, y = rdata.load(f), rdata.load(os.path.join(B, g))
    Wx, Wy = _num(x['wgt.matrix']), _num(y['wgt.matrix'])
    cx, cy = _num(x['cv.performance']), _num(y['cv.performance'])
    for k, m in enumerate(x['wgt.matrix'].colnames):
        if m not in list(y['wgt.matrix'].colnames):
            continue
        k2 = list(y['wgt.matrix'].colnames).index(m)
        u, v = np.nan_to_num(Wx[:, k]), np.nan_to_num(Wy[:, k2])
        rel = np.abs(u - v).max() / max(np.abs(u).max(), 1e-300)
        cor = np.corrcoef(u, v)[0, 1] if u.std() > 0 and v.std() > 0 else (1.0 if np.array_equal(u, v) else np.nan)
        res.setdefault(m, []).append((rel, cor, cy[0, k2] - cx[0, k], cx[0, k], cy[0, k2]))
print('model   genes  mean CV R2 A / B     B - A (mean / min / max)        weight correlation (median / 5th pct / min)   max rel. weight diff (median)')
for m, v in res.items():
    v = np.array(v, dtype=float)
    print('%-6s %6d  %.4f / %.4f      %+.5f / %+.5f / %+.5f      %.6f / %.6f / %.6f                    %.1e' % (
        m, len(v), np.nanmean(v[:, 3]), np.nanmean(v[:, 4]), np.nanmean(v[:, 2]), np.nanmin(v[:, 2]), np.nanmax(v[:, 2]),
        np.nanmedian(v[:, 1]), np.nanpercentile(v[:, 1], 5), np.nanmin(v[:, 1]), np.nanmedian(v[:, 0])))
