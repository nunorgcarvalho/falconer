#!/usr/bin/env python3
"""Gene-level fine-mapping against simulated truth: `fasttwas focus` with the FOCUS
enumeration and with --finemap susie, on GWAS simulated from known causal genes
(sim/simulate_gwas.py).

usage: eval_focus_truth.py --truth SIM/eur.truth.tsv LABEL=PATTERN [LABEL=PATTERN ...]
       (PATTERN: path of the .focus.tsv files with {trait} for the trait number)
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--truth', required=True)
ap.add_argument('runs', nargs='+')
a = ap.parse_args()
truth = pd.read_csv(a.truth, sep='\t')
causal = {t: set(g.gene) for t, g in truth.groupby('trait')}
tabs = {}
print('| run | traits | regions | genes | causal genes in tested regions | mean PIP causal | causal PIP > 0.5 | causal PIP > 0.9 '
      '| causal in 90% set | mean PIP non-causal | non-causal PIP > 0.5 | non-causal PIP > 0.9 | sum PIP / causal | genes per 90% set |')
print('|---' * 14 + '|')
for spec in a.runs:
    label, pattern = spec.split('=', 1)
    frames = []
    for t in sorted(causal):
        path = pattern.replace('{trait}', str(t))
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            continue
        d = pd.read_csv(path, sep='\t')
        d = d[d.ens_gene_id != 'NULL.MODEL'].copy()
        d['trait_no'] = t
        d['causal'] = d.mol_name.isin(causal[t])
        frames.append(d)
    d = pd.concat(frames)
    tabs[label] = d.set_index(['trait_no', 'block', 'mol_name', 'tissue'])['pips_pop1']
    c, nc = d[d.causal], d[~d.causal]
    nreg = d.groupby(['trait_no', 'block']).ngroups
    print('| %s | %d | %d | %d | %d | %.3f | %d | %d | %d | %.4f | %d | %d | %.2f | %.2f |' % (
        label, d.trait_no.nunique(), nreg, len(d), len(c), c.pips_pop1.mean(), (c.pips_pop1 > 0.5).sum(),
        (c.pips_pop1 > 0.9).sum(), c.in_cred_set_pop1.sum(), nc.pips_pop1.mean(), (nc.pips_pop1 > 0.5).sum(),
        (nc.pips_pop1 > 0.9).sum(), d.pips_pop1.sum() / max(len(c), 1), d.in_cred_set_pop1.sum() / nreg))
labels = list(tabs)
for i in range(len(labels)):
    for j in range(i + 1, len(labels)):
        x, y = tabs[labels[i]], tabs[labels[j]]
        x, y = x[~x.index.duplicated()], y[~y.index.duplicated()]
        k = x.index.intersection(y.index)
        x, y = x.loc[k].values, y.loc[k].values
        print('\n%s vs %s: %d gene models in both; PIP correlation %.4f, mean |difference| %.4f, max %.3f; '
              'PIP > 0.5 in both %d, only %s %d, only %s %d' % (
                  labels[i], labels[j], len(k), np.corrcoef(x, y)[0, 1], np.abs(x - y).mean(), np.abs(x - y).max(),
                  ((x > 0.5) & (y > 0.5)).sum(), labels[i], ((x > 0.5) & (y <= 0.5)).sum(), labels[j], ((x <= 0.5) & (y > 0.5)).sum()))
