#!/usr/bin/env python3
"""HB-5 tables: snipar_rel's exact relatives' prior (`prior='mendelian'`) against the Gaussian prior
at kappa 0.7 and snipar with backup, from the rows files of `vs_popstatgensim.py run` (task
HB-5; simulated data only).  Prints markdown tables (means over seeds; pooled MSE over
populations and seeds, weighted by probands).

    python3 fam_impute/bench/hb5_report.py --work W [--dirs small,medium] [--size small]
"""
import argparse

import numpy as np
import pandas as pd

from hb4_report import NUC, load, md, pooled_mse, section, val

SNP, GAU, PEEL = 'snipar[backup]', 'snipar_rel[k0.70]', 'snipar_rel[mendelian]'
PH = ('snipar[phased]', 'snipar_rel[k0.70_phased]', 'snipar_rel[mendelian_phased]')


def class_table(base, methods, pops=None):
    """Per relative class: probands, the messages' R^2, theta of each method, the share of
    snipar's error each prior removes, the design's prediction, and realized over reported
    posterior variance."""
    sn, ga, pe = methods
    rel = ['rel:all|any'] + ['rel:%s|any' % n for n in NUC] + sorted(
        g for g in set(base.cls) if g.startswith('rel:') and not g.endswith('|any')
        and not g.endswith('none') and not g.startswith('rel:all'))
    P = pooled_mse(base, list(methods), rel, pops=pops)
    cl = val(base, method='classes')
    if pops is not None:
        cl = cl[cl['pop'].isin(pops)]
    pred = cl[cl.metric == 'pred_removed'].groupby('cls').value.mean()
    r2m = cl[cl.metric == 'r2_msg_mean'].groupby('cls').value.mean()
    rows = []
    for g in rel:
        try:
            ms, mg, mp = (P.loc[(m, g), 'mse'] for m in methods)
        except KeyError:
            continue
        ratio = {m: P.loc[(m, g), 'pcov_realized'] / P.loc[(m, g), 'pcov_reported']
                 for m in methods}
        rows.append({'cls': g[4:], 'n': P.loc[(pe, g), 'n'], 'R2': r2m.get(g, np.nan),
                     'snipar': 1 - 2 * ms, 'linear': 1 - 2 * mg, 'mendelian': 1 - 2 * mp,
                     'removed linear': 1 - mg / ms, 'removed mendelian': 1 - mp / ms,
                     'predicted': pred.get(g, np.nan), 'calib. snipar': ratio[sn],
                     'calib. linear': ratio[ga], 'calib. mendelian': ratio[pe]})
    return pd.DataFrame(rows).set_index('cls') if rows else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--dirs', default='small')
    ap.add_argument('--size', default=None)
    a = ap.parse_args()
    df = load(a.work, a.dirs.split(','))
    if a.size:
        df = df[df['size'] == a.size]
    base = val(df, variant='base')
    nseed = base.groupby('pop').seed.nunique()
    print('# HB-5 tables (%s; seeds per population: %s)'
          % (','.join(sorted(df['size'].unique())),
             ', '.join('%s %d' % kv for kv in nseed.items())))

    for pops, lab in ((None, 'all populations'), (['rm'], 'rm only')):
        t = class_table(base, (SNP, GAU, PEEL), pops)
        if not t.empty:
            section('Exact against Gaussian prior by relative class, %s (unphased)' % lab)
            print(md(t))
    t = class_table(base, PH, None)
    if not t.empty:
        section('The same, phased input, all populations')
        print(md(t))

    section('theta and calibration by population (snipar-covered probands with relatives)')
    ms = [SNP, GAU, PEEL] + list(PH)
    s = val(base, method=ms, cls=['rel:all|any', 'all'])
    s = s[s.metric.isin(['theta_mse', 'pcov_ratio'])]
    t = s.pivot_table(index=['pop', 'method'], columns=['cls', 'metric'], values='value',
                      aggfunc='mean')
    print(md(t))

    section('RDR: expected bias given the genotypes, without and with the R_pp + 2P correction; '
            'cross-family covariance missed (cousins\' nuclear families)')
    mets = ['rdr_v_p_exp_bias', 'rdr_v_p_corr_exp_bias', 'rdr_c_op_exp_bias',
            'rdr_c_op_corr_exp_bias', 'xfam_true', 'xfam_missed']
    s = val(base, cls='all', method=[SNP, GAU, PEEL])
    s = s[s.metric.isin(mets)]
    if not s.empty:
        t = s.pivot_table(index=['pop', 'method'], columns='metric', values='value',
                          aggfunc='mean')
        print(md(t[[m for m in mets if m in t.columns]]))

    section('Cost: seconds per call (mean over seeds) and peak extra memory (GB)')
    cols = [SNP, GAU, PEEL] + list(PH)
    s = val(df, cls='all', metric='seconds')
    t = s.pivot_table(index=['size', 'pop'], columns='method', values='value', aggfunc='mean')
    t = t[[c for c in cols if c in t.columns]]
    if GAU in t.columns and PEEL in t.columns:
        t['mendelian / linear'] = t[PEEL] / t[GAU]
    print(md(t, '%.2f'))
    s = val(df, cls='all', metric='peak_extra_bytes')
    t = s.pivot_table(index=['size', 'pop'], columns='method', values='value', aggfunc='max')
    print()
    print(md(t[[c for c in cols if c in t.columns]] / 2 ** 30, '%.2f'))

    section('The exact prior\'s counts per run (mean over seeds)')
    d = df[df.metric.str.startswith('mendelian_') & df.method.isin([PEEL, PH[2]])]
    if not d.empty:
        t = d.pivot_table(index=['size', 'pop', 'method'], columns='metric', values='value',
                          aggfunc='mean')
        print(md(t, '%.1f'))


if __name__ == '__main__':
    main()
