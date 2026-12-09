#!/usr/bin/env python3
"""HB-4 tables: snipar_rel and the allele-level `best` against snipar, glaive and
`best_proband`, from the rows files of `vs_popstatgensim.py run` (task HB-4; simulated data
only).  Prints markdown tables (means over seeds; the seed count in brackets where it varies).

    python3 fam_impute/bench/hb4_report.py --work W [--dirs small,medium] > tables.md
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

MAIN = ['uaf_pop', 'glaive', 'snipar[backup]', 'snipar_rel', 'best_proband', 'best']
NUC = ('parent', 'sibs2+', 'sib1')
SIDE = ('2gp', 'gp', '2aunt', 'aunt', 'cousin', 'other', 'none')


def load(work, dirs):
    fs = []
    for d in dirs:
        fs += glob.glob(os.path.join(work, d, 'rows_*.csv'))
    if not fs:
        raise SystemExit('no rows files under %s/{%s}' % (work, ','.join(dirs)))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df['cls'] = df['cls'].astype(str)
    df['key'] = df['key'].fillna('').astype(str)
    return reaggregate(df)


AGG_METRICS = ('mse', 'pcov_realized', 'pcov_reported', 'pred_removed', 'r2_msg_mean')


def reaggregate(df):
    """Rebuild the 'rel:<nuclear>|any' / '|none' and 'rel:all|...' groups from the leaf classes
    (weights: probands), so that a one-parent family whose missing parent has no relatives
    ('<nuclear>|none:missing') counts as 'none' (the rows of 9fedb78-1788a67 counted it as
    'any').  Recomputes n_probands, mse, theta_mse, pcov_realized, pcov_reported, pcov_ratio,
    pred_removed and r2_msg_mean of those groups."""
    rel = df.cls.str.startswith('rel:')
    agg = rel & (df.cls.str.endswith('|any') | df.cls.str.startswith('rel:all|') |
                 df.cls.isin(['rel:%s|none' % n for n in NUC]))
    leaf = df[rel & ~agg].copy()
    leaf['nuc'] = leaf.cls.str[4:].str.partition('|')[0]
    leaf['none'] = leaf.cls.str.partition('|')[2].str.startswith('none')
    key = ['scenario', 'pop', 'variant', 'size', 'seed', 'method', 'key']
    w = leaf[leaf.metric == 'n_probands'].set_index(key + ['cls'])['value'].rename('w')
    out = []
    for nuc_sel, lab in ([(n, n) for n in NUC] + [(None, 'all')]):
        for none in (False, True):
            sub = leaf[(leaf.none == none) & ((leaf.nuc == nuc_sel) if nuc_sel else True)]
            name = 'rel:%s|%s' % (lab, 'none' if none else 'any')
            ww = w[w.index.get_level_values('cls').isin(sub.cls.unique())]
            n = ww.groupby(level=key).sum()
            rows = [n.rename('value').reset_index().assign(metric='n_probands')]
            vals = {}
            for met in AGG_METRICS:
                v = sub[sub.metric == met].set_index(key + ['cls'])['value']
                j = pd.concat([v.rename('v'), ww], axis=1, join='inner').dropna()
                if j.empty:
                    continue
                j['vw'] = j.v * j.w
                g = j.groupby(level=key)
                vals[met] = g.vw.sum() / g.w.sum()
                rows.append(vals[met].rename('value').reset_index().assign(metric=met))
            if 'mse' in vals:
                rows.append((1 - 2 * vals['mse']).rename('value').reset_index()
                            .assign(metric='theta_mse'))
            if 'pcov_realized' in vals and 'pcov_reported' in vals:
                r = (vals['pcov_realized'] / vals['pcov_reported']).dropna()
                rows.append(r.rename('value').reset_index().assign(metric='pcov_ratio'))
            o = pd.concat(rows, ignore_index=True)
            o['cls'] = name
            out.append(o)
    return pd.concat([df[~agg]] + out, ignore_index=True)


def md(t, fmt='%.3f'):
    """A DataFrame as a markdown table."""
    cols = [str(c) if not isinstance(c, tuple) else ' '.join(str(x) for x in c) for c in t.columns]
    out = ['| %s | %s |' % (t.index.name or '', ' | '.join(cols)),
           '|' + '---|' * (len(cols) + 1)]
    for i, r in t.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, str):
                cells.append(v)
            elif v is None or (isinstance(v, float) and not np.isfinite(v)):
                cells.append('')
            elif float(v).is_integer() and abs(v) >= 2:
                cells.append('%d' % v)
            else:
                cells.append(fmt % v)
        out.append('| %s | %s |' % (i if not isinstance(i, tuple) else ' '.join(map(str, i)),
                                    ' | '.join(cells)))
    return '\n'.join(out)


def val(df, **kw):
    s = df
    for k, v in kw.items():
        s = s[s[k].isin(v) if isinstance(v, (list, tuple, set)) else s[k] == v]
    return s


def mean_over_seeds(df, index, columns, metric):
    s = df[df.metric == metric]
    return s.pivot_table(index=index, columns=columns, values='value', aggfunc='mean')


def pooled_mse(df, methods, groups, pops=None, variant='base'):
    """Sum over seeds and populations of mse x cells, per method and group: the pooled MSE
    (the 'mse' metric is a per-cell mean; weight by n_probands x snp_coverage proxy = N cells
    is not stored, so weight by n_probands)."""
    s = val(df, variant=variant)
    if pops is not None:
        s = s[s['pop'].isin(pops)]
    s = s[s.method.isin(methods) & s.cls.isin(groups)]
    w = s[s.metric == 'n_probands'].set_index(['pop', 'seed', 'method', 'cls'])['value']
    out = {}
    for met in ('mse', 'pcov_realized', 'pcov_reported'):
        v = s[s.metric == met].set_index(['pop', 'seed', 'method', 'cls'])['value']
        j = pd.concat([v.rename('v'), w.rename('w')], axis=1).dropna()
        j['vw'] = j.v * j.w
        g = j.groupby(level=['method', 'cls'])
        out[met] = g.vw.sum() / g.w.sum()
    out['n'] = w.groupby(level=['method', 'cls']).sum()
    return pd.DataFrame(out)


def section(title):
    print('\n## %s\n' % title)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--dirs', default='small')
    ap.add_argument('--size', default=None)
    a = ap.parse_args()
    df = load(a.work, a.dirs.split(','))
    if a.size:
        df = df[df['size'] == a.size]
    pops = sorted(df['pop'].unique())
    base = val(df, variant='base')
    nseed = base.groupby('pop').seed.nunique()
    print('# HB-4 tables (%s; seeds per population: %s)'
          % (','.join(sorted(df['size'].unique())), ', '.join('%s %d' % kv for kv in nseed.items())))

    # 1. relative availability
    section('Relative availability of snipar-covered probands (share of each nuclear class)')
    c = val(base, method='classes', metric='n_probands')
    c = c[c.cls.str.startswith('rel:')]
    t = c.pivot_table(index='cls', columns='pop', values='value', aggfunc='mean')
    keep = [i for i in t.index if not i.endswith('|any') and not i.startswith('rel:all')]
    tt = t.loc[keep]
    for nuc in NUC:
        tot = t.loc[[i for i in keep if i.startswith('rel:%s|' % nuc)]].sum()
        for i in tt.index:
            if i.startswith('rel:%s|' % nuc):
                tt.loc[i] = t.loc[i] / tot.replace(0, np.nan)
    print(md(tt, '%.2f'))
    print('\nProbands per seed with any relative / none:')
    print(md(t.loc[[i for i in t.index if i.startswith('rel:all|')]], '%.0f'))

    # 2. accuracy by nuclear class and relatives
    section('theta (1 - MSE/Var(T)) by nuclear class, families with and without relatives')
    groups = ['all'] + ['rel:%s|any' % n for n in NUC] + ['rel:%s|none' % n for n in NUC] + \
             ['rel:all|any']
    th = mean_over_seeds(val(base, method=MAIN), ['pop', 'method'], 'cls', 'theta_mse')
    th = th[[g for g in groups if g in th.columns]]
    print(md(th))

    # 3. per relative class: predicted vs realized removal, calibration (pooled over pops)
    for pp_, lab in ((None, 'all populations'), (['rm'], 'rm only')):
        section('snipar_rel against snipar (with backup) by relative class, %s' % lab)
        rel = sorted(set(base.cls[base.cls.str.startswith('rel:')]) - {'rel:all|none'})
        P = pooled_mse(base, ['snipar[backup]', 'snipar_rel', 'glaive'], rel, pops=pp_)
        cl = val(base, method='classes')
        if pp_ is not None:
            cl = cl[cl['pop'].isin(pp_)]
        pred = cl[cl.metric == 'pred_removed'].groupby('cls').value.mean()
        r2m = cl[cl.metric == 'r2_msg_mean'].groupby('cls').value.mean()
        rows = []
        for g in rel:
            try:
                ms, ml = P.loc[('snipar[backup]', g), 'mse'], P.loc[('snipar_rel', g), 'mse']
            except KeyError:
                continue
            gl = P['mse'].get(('glaive', g), np.nan)
            rows.append(dict(cls=g[4:], n=P.loc[('snipar_rel', g), 'n'], R2=r2m.get(g, np.nan),
                             theta_snipar=1 - 2 * ms, theta_glaive=1 - 2 * gl,
                             theta_lin=1 - 2 * ml, removed=1 - ml / ms,
                             predicted=pred.get(g, np.nan),
                             ratio_lin=P.loc[('snipar_rel', g), 'pcov_realized']
                             / P.loc[('snipar_rel', g), 'pcov_reported'],
                             ratio_snipar=P.loc[('snipar[backup]', g), 'pcov_realized']
                             / P.loc[('snipar[backup]', g), 'pcov_reported']))
        t = pd.DataFrame(rows).set_index('cls')
        print(md(t))

    # 4. best vs best_proband
    section('best (allele-level) against best_proband (proband-level), all probands')
    mets = ['theta_mse', 'theta_perp_realized', 'r2', 'pcov_ratio', 'slope']
    s = val(base, method=['best', 'best_proband', 'snipar_rel', 'snipar[backup]'], cls='all')
    t = s[s.metric.isin(mets)].pivot_table(index=['pop', 'method'], columns='metric',
                                           values='value', aggfunc='mean')
    print(md(t[[m for m in mets if m in t.columns]]))
    src = base[base.cls.str.startswith('source:') & base.method.isin(['best', 'best_proband'])]
    print('\nSources (probands per seed, mean):')
    print(md(src.pivot_table(index=['pop', 'cls'], columns='method', values='value',
                             aggfunc='mean'), '%.0f'))

    # 5. RDR
    section('RDR: expected bias of Haseman-Elston given the genotypes (method), without and '
            'with the R_pp + 2P correction')
    mets = ['rdr_v_p_exp_bias', 'rdr_v_p_corr_exp_bias', 'rdr_c_op_exp_bias',
            'rdr_c_op_corr_exp_bias', 'rdr_v_o_exp_bias', 'rdr_v_o_corr_exp_bias', 'rdr_n']
    s = val(base, cls='all')
    s = s[s.metric.isin(mets)]
    t = s.pivot_table(index=['pop', 'method'], columns='metric', values='value', aggfunc='mean')
    print(md(t[[m for m in mets if m in t.columns]]))
    sd = s.pivot_table(index=['pop', 'method'], columns='metric', values='value', aggfunc='std')
    print('\nSD over seeds:')
    print(md(sd[[m for m in mets[:4] if m in sd.columns]]))

    # 6. cross-family
    section('Cross-family term on cousins\' nuclear families (sigma^2 units, mean parent)')
    mets = ['xfam_true', 'xfam_imputed', 'xfam_missed', 'xfam_errcov', 'xfam_n_pairs']
    s = val(base, cls='all')
    s = s[s.metric.isin(mets)]
    t = s.pivot_table(index=['pop', 'method'], columns='metric', values='value', aggfunc='mean')
    print(md(t[[m for m in mets if m in t.columns]]))

    # 7. kappa
    ks = sorted(m for m in base.method.unique() if m.startswith('snipar_rel[k'))
    if ks:
        section('kappa: realized over reported posterior variance (pcov) and theta, by '
                'relative class, pooled over populations')
        kap = {'snipar_rel': 0.8}
        kap.update({m: float(m[len('snipar_rel[k'):-1]) for m in ks})
        rel = ['rel:all|any'] + ['rel:%s|any' % n for n in NUC] + sorted(
            g for g in set(base.cls) if g.startswith('rel:') and not g.endswith('|any')
            and not g.endswith('none') and not g.startswith('rel:all'))
        P = pooled_mse(base, list(kap), rel)
        P['ratio'] = P.pcov_realized / P.pcov_reported
        P['theta'] = 1 - 2 * P.mse
        r = P.reset_index()
        r['kappa'] = r.method.map(kap)
        for met in ('ratio', 'theta'):
            print('\n%s:' % met)
            t = r.pivot_table(index='cls', columns='kappa', values=met)
            t = t.loc[[g for g in rel if g in t.index]]
            t.insert(0, 'n', r[r.method == 'snipar_rel'].set_index('cls').n.reindex(t.index))
            print(md(t))
        for pop in pops:
            P = pooled_mse(base, list(kap), ['rel:all|any'], pops=[pop])
            if P.empty:
                continue
            P['ratio'] = P.pcov_realized / P.pcov_reported
            r = P.reset_index()
            r['kappa'] = r.method.map(kap)
            print('\n%s, rel:all|any ratio by kappa: %s' % (pop, ', '.join(
                '%.1f: %.3f' % (k, v) for k, v in sorted(zip(r.kappa, r.ratio)))))

    # 8. missing calls
    mv = df[df.variant.str.startswith('miss')]
    if not mv.empty:
        section('Missing calls: snipar_rel with missing=exact (default) against fill')
        mets = ['theta_mse', 'pcov_ratio', 'pcov_ratio_covered', 'snp_coverage', 'seconds']
        s = mv[mv.method.isin(['snipar[backup]', 'snipar_rel', 'snipar_rel[fill]', 'glaive',
                               'best', 'best_proband']) & (mv.cls == 'all')]
        s = pd.concat([s, val(base, pop='rm', cls='all', method=['snipar_rel', 'snipar[backup]'])])
        t = s[s.metric.isin(mets)].pivot_table(index=['variant', 'method'], columns='metric',
                                               values='value', aggfunc='mean')
        print(md(t[[m for m in mets if m in t.columns]]))

    # 9. phased, inferred IBD
    section('Phased input and inferred IBD (snipar\'s HMM), all snipar-covered probands')
    ms = ['snipar[backup]', 'snipar_rel', 'snipar[phased]', 'snipar_rel[phased]',
          'snipar[infer]', 'snipar_rel[infer]']
    s = val(base, method=ms, cls=['rel:all|any', 'rel:all|none'])
    s = s[s.metric.isin(['theta_mse', 'pcov_ratio'])]
    t = s.pivot_table(index=['pop', 'method'], columns=['cls', 'metric'], values='value',
                      aggfunc='mean')
    print(md(t))

    # 10. structure and AM
    section('Structure (ancestry bias) and assortative mating (genetic values)')
    mets = ['anc_bias_snp', 'gv_slope_trait', 'gv_var_ratio_trait', 'gv_r2_trait',
            'gv_deme_gap_rms_net']
    s = val(base, cls='all', method=MAIN)
    s = s[s.metric.isin(mets)]
    t = s.pivot_table(index=['pop', 'method'], columns='metric', values='value', aggfunc='mean')
    print(md(t[[m for m in mets if m in t.columns]]))

    # 11. cost
    section('Cost: seconds per call (mean over seeds) and peak extra memory (GB)')
    s = val(df, cls='all', metric='seconds')
    t = s.pivot_table(index=['size', 'pop', 'variant'], columns='method', values='value',
                      aggfunc='mean')
    cols = [m for m in ['glaive', 'snipar', 'snipar[backup]', 'snipar_rel', 'snipar_rel[fill]',
                        'snipar[phased]', 'snipar_rel[phased]', 'snipar[infer]',
                        'snipar_rel[infer]', 'best_proband', 'best'] if m in t.columns]
    print(md(t[cols], '%.1f'))
    s = val(df, cls='all', metric='peak_extra_bytes')
    t = s.pivot_table(index=['size', 'pop'], columns='method', values='value', aggfunc='max')
    print()
    print(md(t[[c for c in cols if c in t.columns]] / 2 ** 30, '%.2f'))
    dg = val(base, metric='mismatch_cells')
    if not dg.empty:
        print('\nsnipar_rel cells differing from the core where a couple has no relatives '
              '(should be 0): max %g' % dg.value.max())


if __name__ == '__main__':
    main()
