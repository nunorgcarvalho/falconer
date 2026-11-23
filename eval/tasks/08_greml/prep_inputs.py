#!/usr/bin/env python3
"""Turn one simulated cohort (greml/sim/simulate_cohort.py output PREFIX.*) into the task's
inputs and its truth.   usage: prep_inputs.py PREFIX DATADIR TRUTHDIR [complete]
"complete" (set multi): individuals with any trait missing are set missing for every trait, so that all
analyses (and both tools) use the same individuals; truth is then computed on those individuals and
truth_rg.tsv gets the realised genetic correlation of every pair of traits.

DATADIR gets   phen.csv / covar.csv      (quantitative traits only; comma separated, IID first, missing = empty)
               traits.txt, snp_info.csv  (snp, all, func, nonfunc: 1 = SNP belongs to the component)
TRUTHDIR gets  truth.tsv  (model, trait, component, realised variance and share of phenotypic variance)
"""
import sys

import numpy as np
import pandas as pd

pre, data, truth = sys.argv[1:4]
ph = pd.read_csv(pre + '.phen.csv', dtype={'IID': str})
q = [c for c in ph.columns if c.startswith('q')]
ph = ph[['IID'] + q]
complete = len(sys.argv) > 4 and sys.argv[4] == 'complete'
keep = ph[q].notna().all(axis=1).values if complete else np.ones(len(ph), dtype=bool)
if complete:
    ph.loc[~keep, q] = np.nan
ph.to_csv(data + '/phen.csv', index=False)                       # missing = empty
cv = pd.read_csv(pre + '.covar.csv', dtype={'IID': str})
cv.to_csv(data + '/covar.csv', index=False)
open(data + '/traits.txt', 'w').write('\n'.join(q) + '\n')
info = pd.read_csv(pre + '.snp_info.csv', usecols=['snp', 'ld2', 'ld4', 'ld6'])
func = info[['ld2', 'ld4', 'ld6']].notna().any(axis=1)
pd.DataFrame({'snp': info.snp, 'all': 1, 'func': np.where(func, '1', ''), 'nonfunc': np.where(func, '', '1')}).to_csv(
    data + '/snp_info.csv', index=False)

tr = pd.read_csv(pre + '.truth.tsv', sep='\t')
gv = np.load(pre + '.gv.npz')
rows = []
for t in range(len(tr)):
    r = tr.iloc[t]
    name, u2 = 'q%d' % r.trait, r.unit_sd ** 2
    vg = float(np.var(gv['all'][keep, t]))
    vp = vg + r.var_e                        # phenotypic variance given the covariates (trait units / unit_sd^2)
    gf = (gv['ld2'][:, t] + gv['ld4'][:, t] + gv['ld6'][:, t])[keep]
    gn = (gv['ld1'][:, t] + gv['ld3'][:, t] + gv['ld5'][:, t])[keep]
    comp = {'one': [('all', vg)], 'two': [('func', np.var(gf)), ('nonfunc', np.var(gn))]}
    for model, cs in comp.items():
        for c, v in cs:
            rows.append((model, name, c, v * u2, v / vp))
        rows.append((model, name, 'e', r.var_e * u2, r.var_e / vp))
        rows.append((model, name, 'h2', np.nan, vg / vp))
pd.DataFrame(rows, columns=['model', 'trait', 'component', 'variance', 'share']).to_csv(
    truth + '/truth.tsv', sep='\t', index=False, float_format='%.6g')
tr[['trait', 'h2_target', 'p_causal', 'func_enrichment', 'var_g', 'var_e', 'unit_sd']].to_csv(
    truth + '/architecture.tsv', sep='\t', index=False, float_format='%.6g')
if complete:
    g = gv['all'][keep]
    c = np.corrcoef(g.T)
    with open(truth + '/truth_rg.tsv', 'w') as f:
        f.write('trait_x\ttrait_y\trg\n')
        for i in range(len(tr)):
            for j in range(i + 1, len(tr)):
                f.write('q%d\tq%d\t%.6g\n' % (i + 1, j + 1, c[i, j]))
    print('complete cases: %d of %d' % (keep.sum(), len(keep)))
