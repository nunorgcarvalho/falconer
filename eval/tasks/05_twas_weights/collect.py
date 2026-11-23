#!/usr/bin/env python3
"""FUSION-format weight files -> the two tables task 05 scores.

    collect.py WGT_DIR OUT_PREFIX GENES.tsv
    WGT_DIR/<gene>.wgt.RDat   (R objects wgt.matrix, snps, cv.performance, hsq, hsq.pv)
    heritabilities of genes without weights are taken from WGT_DIR/<gene>.hsq (FUSION
    --save_hsq) or WGT_DIR.hsq.tsv (`fasttwas weights` batch mode)

    OUT_PREFIX.weights.tsv.gz  gene SNP A1 A2 <one column per model>
    OUT_PREFIX.summary.tsv     gene has_weights hsq hsq_se hsq_pv cv_r2_<model> cv_pv_<model>
"""
import os
import sys

import numpy as np
import pandas as pd

EVAL = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(EVAL, 'suite', 'twas'))
from fasttwas import rdata  # noqa: E402
from fasttwas.panel import _num  # noqa: E402

wdir, out, genes = sys.argv[1].rstrip('/'), sys.argv[2], sys.argv[3]
ids = list(pd.read_csv(genes, sep='\t').gene)
hsq_tab = {}
if os.path.exists(wdir + '.hsq.tsv'):
    t = pd.read_csv(wdir + '.hsq.tsv', sep='\t')
    hsq_tab = {i: (h, s, p) for i, h, s, p in zip(t['ID'], t['HSQ'], t['HSQ.SE'], t['HSQ.PV'])}
W, S = [], []
for g in ids:
    row = dict(gene=g, has_weights=0, hsq=np.nan, hsq_se=np.nan, hsq_pv=np.nan)
    f = os.path.join(wdir, g + '.wgt.RDat')
    if os.path.exists(f):
        d = rdata.load(f)
        wm = d['wgt.matrix']
        M = _num(wm).reshape(wm.shape[0], -1)
        snps = list(d['snps'].values())
        tab = pd.DataFrame({'gene': g, 'SNP': np.asarray(snps[1]).astype(str), 'A1': np.asarray(snps[4]).astype(str),
                            'A2': np.asarray(snps[5]).astype(str)})
        for k, m in enumerate(wm.colnames):
            tab[m] = np.nan_to_num(M[:, k])
        W.append(tab)
        cv = d.get('cv.performance')
        if cv is not None:
            C = _num(cv).reshape(cv.shape[0], -1)
            for k, m in enumerate(cv.colnames):
                row['cv_r2_' + m], row['cv_pv_' + m] = C[0, k], C[1, k]
        h = np.atleast_1d(_num(d['hsq'])).astype(float)
        row.update(has_weights=1, hsq=h[0], hsq_se=h[1] if len(h) > 1 else np.nan,
                   hsq_pv=float(np.atleast_1d(_num(d['hsq.pv']))[0]))
    elif g in hsq_tab:
        row['hsq'], row['hsq_se'], row['hsq_pv'] = hsq_tab[g]
    elif os.path.exists(os.path.join(wdir, g + '.hsq')):
        v = open(os.path.join(wdir, g + '.hsq')).read().split()
        if len(v) >= 4:
            row['hsq'], row['hsq_se'], row['hsq_pv'] = [float(x) if x not in ('NA', 'nan') else np.nan for x in v[1:4]]
    S.append(row)
S = pd.DataFrame(S)
S.to_csv(out + '.summary.tsv', sep='\t', index=False, na_rep='NA')
W = pd.concat(W) if W else pd.DataFrame(columns=['gene', 'SNP', 'A1', 'A2'])
W.to_csv(out + '.weights.tsv.gz', sep='\t', index=False, float_format='%.10g')
print('%s: %d genes, %d with weights, %d SNP rows' % (out, len(S), S.has_weights.sum(), len(W)))
