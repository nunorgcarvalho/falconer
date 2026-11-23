#!/usr/bin/env python3
"""Binary / survival estimates of a simulated cohort (bench/cluster/glmm_real.sh) against
the simulation truth.   usage: glmm_table.py WORKDIR TAG
Truth: probit scale tau = var(g) / var(e) of the liability; Cox tau = variance of the
genetic part of the log-hazard; per GRM component, the realised variance of that
component's genetic value on the same scale."""
import os
import sys

import numpy as np
import pandas as pd

W, TAG = sys.argv[1], sys.argv[2]
truth = pd.read_csv(os.path.join(W, TAG + '.truth.tsv'), sep='\t').set_index('trait')
O = os.path.join(W, 'out')
B = ['b%d' % i for i in range(1, 11)]
T = ['t%d' % i for i in range(1, 11)]
LD = ['ld%d' % k for k in range(1, 7)]


def read(setname, traits, label, t):
    f = os.path.join(O, 'fast.%s.%s.%s.%s.glmm.vc.csv' % (setname, '_'.join(traits), label, t))
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    d['vc_name'] = [os.path.basename(str(v)) for v in d.vc_name]
    return d.set_index('vc_name')


def scale(model, i):
    r = truth.loc[i]
    return 1.0 / r.var_e if model == 'probit' else r.frailty_var / r.var_g


for model, traits in (('probit', B), ('cox', T)):
    s = 1.0 if model == 'probit' else np.pi ** 2 / 6
    print('# %s: %s, total variance component (tau) and h2 = tau / (tau + %.3f)' % (TAG, model, s))
    print('trait\t%s\ttau_true\th2_true\treml_tau\treml_se\treml_h2\treml_h2_se\treml6_tau\treml6_se\tpql_tau\tpql_se\tpql_h2\tpql6_tau' % (
        'prevalence' if model == 'probit' else 'event_rate'))
    acc = []
    for i, t in enumerate(traits, 1):
        tt = truth.loc[i].var_g * scale(model, i)
        row = [t, '%.2f' % (truth.loc[i].prevalence if model == 'probit' else truth.loc[i].event_rate),
               '%.3f' % tt, '%.3f' % (tt / (tt + s))]
        vals = {}
        for key, setname, label in (('reml', 'all', model + '_reml'), ('reml6', 'ld', model + '_reml'),
                                    ('pql', 'all', model + '_pql'), ('pql_old', 'all', model), ('pql6', 'ld', model + '_pql')):
            vals[key] = read(setname, traits, label, t)
        if vals['pql'] is None:
            vals['pql'] = vals['pql_old']
        for key, cols in (('reml', ('total', 'h2')), ('reml6', ('total',)), ('pql', ('total', 'h2v')), ('pql6', ('totalv',))):
            d = vals[key]
            for c in cols:
                if d is None:
                    row += ['NA'] * (1 if c.endswith('v') else 2)
                elif c.startswith('total'):
                    row += ['%.3f' % d.tau['total']] + ([] if c.endswith('v') else ['%.3f' % d.se['total']])
                else:
                    hrow = d[d.index.str.startswith('h2_')].iloc[0]
                    row += ['%.3f' % hrow.tau] + ([] if c.endswith('v') else ['%.3f' % hrow.se])
        print('\t'.join(row))
        for key in ('reml', 'reml6', 'pql', 'pql6'):
            if vals[key] is not None:
                acc.append((key, vals[key].tau['total'] / tt, (vals[key].tau['total'] - tt) / max(vals[key].se['total'], 1e-12)))
    a = pd.DataFrame(acc, columns=['est', 'ratio', 'z'])
    for key, g in a.groupby('est', sort=False):
        print('# %s: mean estimate / truth = %.3f; (estimate - truth) / SE: mean %.2f, SD %.2f' % (
            key, g.ratio.mean(), g.z.mean(), g.z.std()))
    # per-component estimates with six GRMs
    rows = []
    for i, t in enumerate(traits, 1):
        for key, label in (('reml', model + '_reml'), ('pql', model + '_pql')):
            d = read('ld', traits, label, t)
            if d is None:
                continue
            for c in LD:
                rows.append((key, t, c, truth.loc[i]['varg_' + c] * scale(model, i), d.tau[c], d.se[c]))
    if rows:
        r = pd.DataFrame(rows, columns=['est', 'trait', 'comp', 'true', 'tau', 'se'])
        print('# six GRMs, per component (10 traits x 6 components):')
        for key, g in r.groupby('est', sort=False):
            z = (g.tau - g['true']) / g.se
            print('#   %s: sum of estimates / sum of truth = %.3f; regression slope of estimate on truth = %.3f; '
                  'z = (estimate - truth) / SE: mean %.2f, SD %.2f' % (
                      key, g.tau.sum() / g['true'].sum(), np.polyfit(g['true'], g.tau, 1)[0], z.mean(), z.std()))
    print()
