#!/usr/bin/env python3
r"""Tables of the RDR information-threshold sweep (decision D-0065): `pc_downstream.py run
--thresholds ...` outputs in a directory, summarized per population, method and threshold.

For each (pop, method, min_tp), over seeds:
* n (probands used), n_excluded and the excluded share by source;
* expected HE $v_p$ minus truth (0.1) and minus the oracle on the same rows (P1 only differs),
  for the corrected fit (`corr`, or `uncorr` where a method has no $P$), with and without PCs;
* the SD of HE's $v_p$ over phenotype draws;
* REML $v_p$: mean, SD, share negative, and the fits that did not converge, timed out or failed.

Usage:  python3 rdr_threshold_report.py DIR [--out FILE]      (simulated data only)"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

TRUTH_VP = 0.1


def load(d):
    files = sorted(f for f in glob.glob(os.path.join(d, 'pcdown_*.csv'))
                   if not f.endswith('pcdown_table.csv'))
    if not files:
        raise SystemExit('no pcdown_*.csv in %s' % d)
    df = pd.concat([pd.read_csv(f, dtype={'min_tp': str}) for f in files], ignore_index=True)
    df['min_tp'] = df['min_tp'].fillna('none')
    return df


def _order(v):
    return [-1.0 if x == 'none' else float(x) for x in v]


def tables(df):
    out = []
    diag = df[df.estimator == 'diag']
    keys = ['pop', 'method', 'min_tp']
    # n and exclusions (per seed, then mean over seeds)
    n = diag[diag.metric == 'n'].groupby(keys + ['seed']).value.first()
    ex = diag[diag.metric == 'n_excluded'].groupby(keys + ['seed']).value.first()
    cov = diag[diag.metric == 'n_covered'].groupby(['pop', 'method', 'seed']).value.first()
    srcs = diag[diag.metric.str.startswith('excluded:')].copy()
    srcs['src'] = srcs.metric.str[len('excluded:'):]
    same = diag[diag.metric.str.startswith('same_rows_as:')].copy()
    same['as'] = same.metric.str[len('same_rows_as:'):]
    # the fit to read: corr where present, else uncorr
    he = df[(df.estimator == 'he_exp') & (df.metric == 'v_p')]
    fits = he.groupby(['pop', 'method']).fit.agg(lambda f: 'corr' if 'corr' in set(f) else 'uncorr')
    rows = []
    for (pop, meth, thr), g in diag.groupby(keys):
        fit = fits.get((pop, meth), 'uncorr')
        r = {'pop': pop, 'method': meth, 'min_tp': thr, 'fit': fit}
        nn = n.get((pop, meth, thr))
        if nn is None and thr != 'none':
            # rows identical to an earlier threshold's: read that one
            s = same[(same['pop'] == pop) & (same.method == meth) & (same.min_tp == thr)]
            r['same_as'] = s['as'].iloc[0] if len(s) else ''
        r['n'] = float(n.loc[pop, meth, thr].mean()) if (pop, meth, thr) in n.index.droplevel(3) else np.nan
        if meth != 'true':
            try:
                r['n_covered'] = float(cov.loc[pop, meth].mean())
                r['excl'] = float(ex.loc[pop, meth, thr].mean())
            except KeyError:
                pass
            s = srcs[(srcs['pop'] == pop) & (srcs.method == meth) & (srcs.min_tp == thr)]
            if len(s):
                nseed = s.seed.nunique()
                r['excluded_by'] = ', '.join('%s %.0f' % (k, v / nseed) for k, v in
                                             s.groupby('src').value.sum().sort_values(ascending=False).items())
        for covar in ('none', 'pcs'):
            for ph in ('P0', 'P1'):
                sel = he[(he['pop'] == pop) & (he.method == meth) & (he.min_tp == thr) & (he.covar == covar)
                         & (he.pheno == ph)]
                m = sel[sel.fit == (fit if meth != 'true' else 'uncorr')].groupby('seed').value.mean()
                o = sel[sel.fit == 'oracle'].groupby('seed').value.mean()
                if len(m):
                    r['he_%s_%s' % (covar, ph)] = float(m.mean() - TRUTH_VP)
                    if len(o):
                        r['he-or_%s_%s' % (covar, ph)] = float((m - o).mean())
        d = df[(df.estimator == 'he') & (df.metric == 'v_p') & (df['pop'] == pop) & (df.method == meth)
               & (df.min_tp == thr) & (df.fit == (fit if meth != 'true' else 'uncorr')) & (df.pheno == 'P0')]
        for covar in ('none', 'pcs'):
            x = d[d.covar == covar].groupby('seed').value.std()
            if len(x):
                r['he_sd_%s' % covar] = float(x.mean())
        rm = df[(df.estimator == 'reml') & (df['pop'] == pop) & (df.method == meth) & (df.min_tp == thr)
                & (df.fit == ('corr' if meth != 'true' else 'uncorr'))]
        for covar in ('none', 'pcs'):
            q = rm[(rm.covar == covar) & (rm.pheno == 'P0')]
            v = q[q.metric == 'v_p'].value
            if len(v) or len(q):
                tried = q[q.metric == 'seconds'].shape[0]
                bad = (q[(q.metric == 'converged')].value == 0).sum() + q[q.metric.isin(['timeout', 'error'])].shape[0]
                r['reml_%s' % covar] = '%.3f sd %.3f neg %.0f%% bad %d/%d' % (
                    v.mean(), v.std(), 100 * (v < 0).mean() if len(v) else np.nan, bad, tried)
        rows.append(r)
    t = pd.DataFrame(rows)
    t['_o'] = _order(t.min_tp)
    t = t.sort_values(['pop', 'method', '_o']).drop(columns='_o')
    pd.set_option('display.width', 320)
    pd.set_option('display.max_rows', 2000)
    pd.set_option('display.max_columns', 50)
    pd.set_option('display.max_colwidth', 70)
    for pop, g in t.groupby('pop', sort=False):
        nseed = df[df['pop'] == pop].seed.nunique()
        out.append('== %s (%d seed%s): v_p bias (estimate - 0.1), expected HE; he-or = minus the '
                   'oracle on the same rows' % (pop, nseed, 's' if nseed > 1 else ''))
        cols = ['method', 'min_tp', 'fit', 'n', 'excl'] + [c for c in g.columns if c.startswith('he_') and
                                                         not c.startswith('he_sd')]
        cols += [c for c in g.columns if c.startswith('he-or_P1') or c in ('he-or_none_P1', 'he-or_pcs_P1')]
        cols += [c for c in ('he_sd_none', 'he_sd_pcs') if c in g]
        out.append(g[[c for c in cols if c in g]].dropna(axis=1, how='all').to_string(
            index=False, float_format=lambda x: '%.3f' % x))
        out.append('-- REML v_p (corrected fit; P0), and the probands left out')
        cols = ['method', 'min_tp', 'reml_none', 'reml_pcs', 'excluded_by']
        out.append(g[[c for c in cols if c in g]].dropna(subset=[c for c in ('reml_none', 'reml_pcs', 'excluded_by') if c in g],
                                                         how='all').to_string(index=False))
        out.append('')
    return '\n'.join(out), t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dir')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    text, t = tables(load(a.dir))
    print(text)
    if a.out:
        with open(a.out, 'w') as f:
            f.write(text + '\n')
        t.to_csv(os.path.splitext(a.out)[0] + '.csv', index=False)


if __name__ == '__main__':
    main()
