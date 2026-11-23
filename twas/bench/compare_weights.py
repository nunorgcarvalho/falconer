#!/usr/bin/env python3
"""Compare two sets of FUSION weight files (<dir>/<gene>.wgt.RDat).

usage: compare_weights.py REF_DIR TEST_DIR [--rtol 1e-6] [--stochastic lasso,bslmm] [--list genes.tsv]

Deterministic models must agree to --rtol (relative to the largest |weight| of the model);
for the models listed in --stochastic (their fit involves an unseeded random draw in
FUSION itself) the correlation of the weight vectors and the difference in cross-validated
R2 are reported instead.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fasttwas import rdata  # noqa: E402
from fasttwas.panel import _num  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('ref')
ap.add_argument('test')
ap.add_argument('--rtol', type=float, default=1e-6)
ap.add_argument('--stochastic', default='lasso,bslmm')
ap.add_argument('--verbose', action='store_true')
a = ap.parse_args()
stoch = set(a.stochastic.split(','))
ref = {os.path.basename(f)[:-9]: f for f in glob.glob(os.path.join(a.ref, '*.wgt.RDat'))}
tst = {os.path.basename(f)[:-9]: f for f in glob.glob(os.path.join(a.test, '*.wgt.RDat'))}
only_r = sorted(set(ref) - set(tst))
only_t = sorted(set(tst) - set(ref))
print('genes: %d in both, %d only in REF %s, %d only in TEST %s' % (
    len(set(ref) & set(tst)), len(only_r), only_r[:5], len(only_t), only_t[:5]))
worst = {}
nbad = 0
stats = {}
for g in sorted(set(ref) & set(tst)):
    r, t = rdata.load(ref[g]), rdata.load(tst[g])
    msgs = []
    wr, wt = r['wgt.matrix'], t['wgt.matrix']
    Wr = _num(wr).reshape(wr.shape[0], -1)
    Wt = _num(wt).reshape(wt.shape[0], -1)
    if list(wr.colnames) != list(wt.colnames) or list(wr.rownames) != list(wt.rownames):
        msgs.append('dimnames differ')
    else:
        for k, m in enumerate(wr.colnames):
            x, y = Wr[:, k], Wt[:, k]
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                msgs.append('%s: NA pattern differs' % m)
                continue
            x, y = np.nan_to_num(x), np.nan_to_num(y)
            sc = max(np.abs(x).max(), 1e-300)
            d = np.abs(x - y).max() / sc
            if m in stoch:
                cc = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else float(np.array_equal(x, y))
                stats.setdefault(m + ' weight correlation', []).append(cc)
                stats.setdefault(m + ' nonzero REF/TEST', []).append(((x != 0).sum(), (y != 0).sum()))
            else:
                worst[m] = max(worst.get(m, 0.0), d)
                if d > a.rtol:
                    msgs.append('%s: max rel diff %.3g' % (m, d))
    cr, ct = _num(r['cv.performance']), _num(t['cv.performance'])
    cols = list(r['cv.performance'].colnames)
    for k, m in enumerate(cols):
        for row, nm in enumerate(('rsq', 'pval')):
            x, y = cr[row, k], ct[row, k]
            if np.isnan(x) != np.isnan(y):
                msgs.append('cv %s %s: NA differs' % (m, nm))
                continue
            if np.isnan(x):
                continue
            if m in stoch:
                if nm == 'rsq':
                    stats.setdefault(m + ' cv R2 difference (TEST-REF)', []).append(y - x)
                continue
            d = abs(x - y) / max(abs(x), 1e-300) if nm == 'pval' else abs(x - y)
            worst['cv.' + nm] = max(worst.get('cv.' + nm, 0.0), d)
            if d > max(a.rtol, 1e-7) * (100 if nm == 'pval' else 1):
                msgs.append('cv %s %s: %g vs %g' % (m, nm, x, y))
    hr, ht = _num(r['hsq']).ravel(), _num(t['hsq']).ravel()
    if len(hr) != len(ht) or np.abs(hr - ht).max() > 1.5e-6:
        msgs.append('hsq %s vs %s' % (hr, ht))
    pr, pt = float(_num(r['hsq.pv']).ravel()[0]), float(_num(t['hsq.pv']).ravel()[0])
    if not (np.isnan(pr) and np.isnan(pt)) and abs(pr - pt) > max(2e-15, 2e-3 * abs(pr)):
        msgs.append('hsq.pv %g vs %g' % (pr, pt))
    if float(np.asarray(r['N.tot']).ravel()[0]) != float(np.asarray(t['N.tot']).ravel()[0]):
        msgs.append('N.tot differs')
    sr, st = r['snps'], t['snps']
    for c in range(6):
        if [str(v) for v in sr.column(c)] != [str(v) for v in st.column(c)]:
            xs, ys = np.array(sr.column(c)), np.array(st.column(c))
            try:
                if np.allclose(xs.astype(float), ys.astype(float), rtol=1e-12, atol=0):
                    continue
            except (TypeError, ValueError):
                pass
            msgs.append('snps column %d differs' % (c + 1))
    if msgs:
        nbad += 1
        print('%s: %s' % (g, '; '.join(msgs)))
    elif a.verbose:
        print('%s: ok' % g)
print('deterministic parts: %d genes with differences beyond tolerance (rtol %g)' % (nbad, a.rtol))
for k, v in sorted(worst.items()):
    print('  worst %-10s %.3g' % (k, v))
for k, v in sorted(stats.items()):
    if 'nonzero' in k:
        v = np.array(v, dtype=float)
        print('  %-36s mean %.1f / %.1f' % (k, v[:, 0].mean(), v[:, 1].mean()))
    else:
        v = np.array(v, dtype=float)
        print('  %-36s median %.4f  mean %.4f  min %.4f  max %.4f  (n=%d)' % (k, np.median(v), v.mean(), v.min(), v.max(), len(v)))
