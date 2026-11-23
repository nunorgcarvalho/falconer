#!/usr/bin/env python3
"""Summaries of the binary / survival experiments, as quoted in the README.
usage: glmm_summary.py RESULTS_DIR      (the repository's results/ directory)"""
import glob
import os
import sys

import numpy as np
import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

# ---- bias against n / M ----
B = os.path.join(R, 'bias_vs_nm')
reml = pd.concat([pd.read_csv(f, sep='\t') for f in sorted(glob.glob(os.path.join(B, 'reml*.tsv')))])
pql = pd.concat([pd.read_csv(f, sep='\t') for f in sorted(glob.glob(os.path.join(B, 'res.*.tsv')))])
d = pd.concat([reml[reml.estimator == 'reml'], pql[pql.estimator == 'pql']])
d['z'] = (d.h2 - d.h2_true) / d.h2_se
s = d.groupby(['M', 'model', 'estimator'], sort=False).agg(
    traits=('h2', 'size'), h2_true=('h2_true', 'mean'), h2_mean=('h2', 'mean'), h2_sd=('h2', 'std'),
    h2_se_mean=('h2_se', 'mean'), z_mean=('z', 'mean'), z_sd=('z', 'std'), tau_true=('tau_true', 'mean'),
    tau_mean=('tau', 'mean'), seconds_per_trait=('seconds', 'mean')).reset_index()
s.insert(1, 'n_over_M', d.n.iloc[0] / s.M)
s['h2_sem'] = s.h2_sd / np.sqrt(s.traits)
s = s.sort_values(['M', 'model', 'estimator'])
s.to_csv(os.path.join(B, 'summary.tsv'), sep='\t', index=False, float_format='%.4g')
print('== bias against n/M: mean h2 (REML / PQL), then REML z = (h2 - truth) / SE: mean, SD [traits]')
for M in sorted(s.M.unique()):
    row, cal = ['%.3g' % (d.n.iloc[0] / M)], []
    for model in ('probit', 'logit', 'cox'):
        x = s[(s.M == M) & (s.model == model)].set_index('estimator')
        row.append('%.3f / %.3f' % (x.h2_mean['reml'], x.h2_mean['pql']))
        cal.append('%.2f, %.2f [%d]' % (x.z_mean['reml'], x.z_sd['reml'], x.traits['reml']))
    print('| ' + ' | '.join(row) + ' |      | ' + ' | '.join(cal) + ' |')
r = d[d.estimator == 'reml']
print('REML: sem of mean h2 by M:', s[s.estimator == 'reml'].groupby('M').h2_sem.agg(['min', 'max']).round(4).to_dict('index'))
print('REML: coverage of nominal 95%% intervals: %.3f of %d' % ((np.abs(r.z) < 1.96).mean(), len(r)),
      r.groupby('M').z.apply(lambda z: round(float((np.abs(z) < 1.96).mean()), 3)).to_dict())
print('seconds per trait:', s.groupby(['model', 'estimator']).seconds_per_trait.agg(['min', 'max']).round(1).to_dict('index'))

# ---- case-control ----
print('\n== case-control')
for f in sorted(glob.glob(os.path.join(R, 'case_control', '*.tsv'))):
    if f.endswith('summary.tsv'):
        continue
    c = pd.read_csv(f, sep='\t')
    g = c.groupby(['h2_true', 'method'], sort=False).agg(n=('h2', 'size'), mean=('h2', 'mean'), sd=('h2', 'std'), se=('se', 'mean'))
    g['sem'] = g.sd / np.sqrt(g.n)
    print(os.path.basename(f), 'n = %d, M = %d, prevalence %g' % (c.n.iloc[0], c.M.iloc[0], c.prevalence.iloc[0]))
    print(g.round(4).to_string())

# ---- COXMM ----
print('\n== COXMM')
for f in sorted(glob.glob(os.path.join(R, 'coxmm_vs_nm', '*.tsv'))):
    print(pd.read_csv(f, sep='\t').round(3).to_string(index=False))
