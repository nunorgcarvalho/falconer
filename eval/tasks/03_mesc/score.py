#!/usr/bin/env python3
"""Task 03 (MESC: expression scores and mediated heritability).

Track A: the mediated-heritability regression from the fixed expression scores
(fixed.sim.<k>.{all,categories}.h2med) against MESC's.  The expression scores a tool builds
itself are compared with MESC's for information only (MESC's own are not reproducible).
Track B: bias / error of the mediated heritability and of its proportion, estimated from the
tool's own expression scores (own.sim.<k>.all.h2med), against the simulation truth."""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

a = E.args('03_mesc')
C = {'dev': 22, 'test': 21, 'multi': 22}[a.set]
traits = ['sim.%d' % k for k in range(1, 201 if a.set == 'multi' else 21)]
OWN = 'fixed' if a.set == 'multi' else 'own'      # multi: regression step only, from the fixed expression scores


def rd(d, name):
    p = os.path.join(d, name)
    return pd.read_csv(p, sep='\t') if os.path.exists(p) else None


def h2med(d, which):
    """trait -> (h2med, se, proportion, se, h2) from <which>.<trait>.all.h2med"""
    rows = []
    for t in traits:
        x = rd(d, '%s.%s.all.h2med' % (which, t))
        if x is None:
            continue
        x = x.set_index('Quantity')
        rows.append((t, x.loc['h2med', 'Estimate'], x.loc['h2med', 'SE(Estimate)'],
                     x.loc['h2med', 'Estimate_over_h2'], x.loc['h2med', 'SE(Estimate_over_h2)'], x.loc['h2', 'Estimate']))
    return pd.DataFrame(rows, columns=['trait', 'h2med', 'se', 'prop', 'prop_se', 'h2']).set_index('trait')


# ---- Track A: regression step from the fixed expression scores ----
checks = {}
for t in traits:
    for ext, key in (('all.h2med', 'Quantity'), ('categories.h2med', 'Gene_category')):
        name = 'fixed.%s.%s' % (t, ext)
        r, s = rd(a.reference, name), rd(a.submission, name)
        if r is None:
            continue
        checks[name] = {'pass': False, 'error': 'missing'} if s is None else E.compare_tables(r, s, key, rtol=1e-6, atol=1e-9)
eq = E.merge_checks(checks)
eq['files'] = {'files_compared': len(checks), 'files_failed': [k for k, v in checks.items() if not v.get('pass')],
               'max_abs_diff': max([v.get('max_abs_diff', 0.0) for v in checks.values()] or [0.0]),
               'max_rel_diff': max([v.get('max_rel_diff', 0.0) for v in checks.values()] or [0.0])}

# ---- information: own expression scores against MESC's (not part of the pass criterion) ----
info = {}
rh, sh = rd(a.reference, 'own.%d.hsq' % C), rd(a.submission, 'own.%d.hsq' % C)
if rh is not None and sh is not None:
    m = rh.merge(sh, on='Gene', suffixes=('_ref', '_sub'))
    x = m.h2cis_ref.clip(lower=0).values.astype(float)
    y = pd.to_numeric(m.h2cis_sub, errors='coerce').clip(lower=0).values
    ok = np.isfinite(x) & np.isfinite(y)
    info['hsq'] = dict(genes_reference=int(len(rh)), genes_submission=int(len(sh)), genes_common=int(len(m)),
                       h2cis_correlation=float(np.corrcoef(x[ok], y[ok])[0, 1]),
                       h2cis_max_abs_diff=float(np.abs(x[ok] - y[ok]).max()),
                       h2cis_within_0p01=float((np.abs(x[ok] - y[ok]) <= 0.01).mean()))
try:
    re_, se_ = [pd.read_csv(os.path.join(d, 'own.%d.expscore.gz' % C), sep='\t') for d in (a.reference, a.submission)]
    cols = [c for c in re_.columns[3:] if c in se_.columns]
    m = re_.merge(se_, on='SNP', suffixes=('_ref', '_sub'))
    info['expscore'] = dict(snps_reference=int(len(re_)), snps_common=int(len(m)),
                            column_correlation={c: float(np.corrcoef(m[c + '_ref'], m[c + '_sub'])[0, 1]) for c in cols})
    for ext in ('G', 'ave_h2cis'):
        info[ext] = {w: open(os.path.join(d, 'own.%d.%s' % (C, ext))).read().split()
                     for w, d in (('reference', a.reference), ('submission', a.submission))}
except (OSError, ValueError) as e:
    info['expscore'] = {'error': str(e)}
ro, so = h2med(a.reference, OWN), h2med(a.submission, OWN)
common = ro.index.intersection(so.index)
if len(common):
    d = (so.loc[common, 'h2med'] - ro.loc[common, 'h2med']) / ro.loc[common, 'se']
    info['own_h2med_vs_reference'] = dict(traits=int(len(common)), max_abs_diff_in_reference_se=float(d.abs().max()),
                                          mean_abs_diff_in_reference_se=float(d.abs().mean()),
                                          correlation=float(np.corrcoef(so.loc[common, 'h2med'], ro.loc[common, 'h2med'])[0, 1]))
eq['own_expression_scores_vs_reference_informational'] = info

# ---- Track B ----
acc = None
tp = os.path.join(a.task_dir, 'truth', a.set, 'sim.truth_traits.tsv')
if os.path.exists(tp) and len(so):
    tr = pd.read_csv(tp, sep='\t')
    tr.index = ['sim.%d' % k for k in tr.trait]
    tr = tr.loc[so.index]
    e, ep = so.h2med - tr.h2med, so.prop - tr.h2med / tr.h2
    ok = np.isfinite(e.values) & np.isfinite(ep.values)
    e, ep, s = e[ok], ep[ok], so[ok]
    acc = dict(traits=int(ok.sum()), traits_not_estimated=int(len(traits) - ok.sum()),
               h2med_true_mean=float(tr.h2med[ok].mean()), h2med_mean=float(s.h2med.mean()),
               h2med_bias=float(e.mean()), h2med_relative_bias=float(e.mean() / tr.h2med[ok].mean()),
               h2med_rmse=float(np.sqrt((e ** 2).mean())), h2med_mean_se=float(s.se.mean()),
               h2med_sd_error=float(e.std(ddof=1)), h2med_coverage95=float((e.abs() <= 1.96 * s.se).mean()),
               h2med_correlation_with_truth=float(np.corrcoef(s.h2med, tr.h2med[ok])[0, 1]),
               prop_true_mean=float((tr.h2med / tr.h2)[ok].mean()), prop_mean=float(s.prop.mean()),
               prop_bias=float(ep.mean()), prop_rmse=float(np.sqrt((ep ** 2).mean())),
               prop_coverage95=float((ep.abs() <= 1.96 * s.prop_se).mean()),
               h2_relative_bias=float((s.h2 - tr.h2[ok]).mean() / tr.h2[ok].mean()))
    acc['headline'] = {'h2med_rel_bias': acc['h2med_relative_bias'], 'h2med_rmse': acc['h2med_rmse'],
                       'prop_bias': acc['prop_bias'], 'prop_rmse': acc['prop_rmse']}
E.finish(a, equivalence=eq, accuracy=acc, steps=lambda label: '.'.join(label.split('.')[:2]) if label.startswith('h2med') else 'expscore',
         notes='Track A pass = h2med from the fixed expression scores; expression scores from individual-level data '
               'are compared for information only (MESC itself does not reproduce them between runs).')
