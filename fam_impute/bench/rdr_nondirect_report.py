#!/usr/bin/env python3
r"""BEN-2's PC-downstream check re-scored under the user's framing of RDR (the non-direct re-scoring).

The user's framing (decisions B6/B7, 2026-12-07): the parental components of RDR ($v_p$ and the
cross-term coefficient $c_{op} = 2\,\mathrm{Cov}$) are a catch-all for non-direct variance,
population stratification included; what must not happen is stratification leaking into the
direct component $v_o$.  So, for the phenotypes of `pc_downstream.py` ($v_o = 0.4$, $v_p = 0.1$,
$c_{op} = 0$, and in `P1` an environment that follows ancestry with variance $s = 0.05$):

* **new truth:** direct $= v_o = 0.4$; non-direct $= v_p + c_{op} + s$ = 0.10 (P0) or 0.15 (P1);
* **old truth** (BEN-2): $v_o = 0.4$, $v_p = 0.1$, $c_{op} = 0$, whatever the stratification.

Estimated non-direct total: $v_p + c_{op}$ without PCs; with PCs as fixed effects
$v_p + c_{op} + $ `pc_var` (the variance along the PCs beyond what the fitted components predict
there; `falconer.rdr`), and for comparison $v_p + c_{op} + $ `pc_var_raw` (the raw sample
variance of the fitted PC values); with PCs as a random component (`pcre`, REML only) its
variance component takes the place of `pc_var`.

Inputs: directories of `pcdown_*.csv` from `pc_downstream.py run` (this task's runs; `--ben2 DIR`
adds BEN-2's own files, which have no `pc_var`, so only their no-PC rows are scored under the new
truth).  Tables (means over seeds; SD over seeds in parentheses where there are several):

1. true parents, exact expected HE: old-truth biases of $v_o, v_p, c_{op}$ and new-truth biases of
   direct and non-direct (corrected and raw PC variance);
2. every method, expected HE: direct and non-direct bias under the new truth, the old $v_p$ bias,
   and the imputation effect (method minus true parents on the same rows, `fit='oracle'` when a
   threshold filtered rows);
3. REML on phenotype draws: mean and SD of $v_o$ and the non-direct total, their new-truth
   biases, and the fits that failed (timeout, error, not converged);
4. HE on phenotype draws: the same, as a check of the expected values and of the noise.

Usage:
    python3 rdr_nondirect_report.py DIR [DIR ...] [--ben2 DIR] [--out FILE]
Simulated data only."""
import argparse
import glob
import os

import numpy as np
import pandas as pd

V_O, V_P, C_OP, STRAT = 0.4, 0.1, 0.0, 0.05
KEYS = ['source', 'pop', 'seed', 'method', 'min_tp', 'fit', 'covar', 'pheno', 'estimator', 'draw']


def load(dirs, tag):
    out = []
    for d in dirs:
        files = sorted(f for f in glob.glob(os.path.join(d, 'pcdown_*.csv'))
                       if not f.endswith('pcdown_table.csv'))
        for f in files:
            x = pd.read_csv(f, dtype={'min_tp': str, 'method': str, 'fit': str, 'covar': str})
            if 'min_tp' not in x:
                x['min_tp'] = 'none'
            x['min_tp'] = x['min_tp'].fillna('none')
            x['source'] = tag
            out.append(x)
    if not out:
        return None
    return pd.concat(out, ignore_index=True)


def wide(df):
    """One row per fit: the components, pc_var(_raw), and the derived totals."""
    est = df[df.estimator.isin(['he_exp', 'he', 'reml'])]
    w = est.pivot_table(index=KEYS, columns='metric', values='value', aggfunc='first').reset_index()
    for c in ('pc_var', 'pc_var_raw', 'timeout', 'error', 'converged'):
        if c not in w:
            w[c] = np.nan
    nopc = w.covar == 'none'
    w.loc[nopc, 'pc_var'] = w.loc[nopc, 'pc_var'].fillna(0.0)
    w.loc[nopc, 'pc_var_raw'] = w.loc[nopc, 'pc_var_raw'].fillna(0.0)
    s = np.where(w.pheno == 'P1', STRAT, 0.0)
    w['nd_truth'] = V_P + C_OP + s
    w['nondirect'] = w.v_p + w.c_op + w.pc_var
    w['nondirect_raw'] = w.v_p + w.c_op + w.pc_var_raw
    w['b_direct'] = w.v_o - V_O
    w['b_nd'] = w.nondirect - w.nd_truth
    w['b_nd_raw'] = w.nondirect_raw - w.nd_truth
    w['b_vp_old'] = w.v_p - V_P
    w['b_cop_old'] = w.c_op - C_OP
    return w


def _ms(x):
    x = x.dropna()
    if len(x) == 0:
        return 'NA'
    return '%+.3f' % x.mean() if len(x) == 1 else '%+.3f (%.3f)' % (x.mean(), x.std())


def _fmt(t):
    return t.to_string(index=False) if len(t) else '(none)'


def _pick_fit(w):
    """The corrected fit where a method has one, else the uncorrected; the oracle rows apart."""
    has_corr = w[w.fit == 'corr'][['source', 'pop', 'method', 'min_tp']].drop_duplicates()
    has_corr['_c'] = True
    x = w.merge(has_corr, on=['source', 'pop', 'method', 'min_tp'], how='left')
    x['_c'] = x['_c'].fillna(False).astype(bool)
    return x[((x.fit == 'corr') & x._c) | ((x.fit == 'uncorr') & ~x._c)].drop(columns='_c')


def table_true(w):
    t = w[(w.method == 'true') & (w.estimator == 'he_exp')]
    g = t.groupby(['source', 'pop', 'covar', 'pheno'])
    out = g.agg(seeds=('seed', 'nunique'), v_o_old=('b_direct', _ms), v_p_old=('b_vp_old', _ms),
                c_op_old=('b_cop_old', _ms), pc_var=('pc_var', _ms), direct_new=('b_direct', _ms),
                nondirect_new=('b_nd', _ms), nondirect_raw_new=('b_nd_raw', _ms)).reset_index()
    return out


def table_methods(w):
    x = _pick_fit(w[w.estimator == 'he_exp'])
    x = x[x.method != 'true']
    # the oracle on the same rows: the true parents for min_tp 'none', fit 'oracle' otherwise
    orc = w[(w.estimator == 'he_exp') & (((w.method == 'true') & (w.min_tp == 'none'))
                                         | (w.fit == 'oracle'))].copy()
    orc['key_method'] = np.where(orc.method == 'true', '*', orc.method)
    o1 = orc[orc.key_method == '*'][['source', 'pop', 'seed', 'covar', 'pheno', 'v_o', 'nondirect']]
    o1 = o1.rename(columns={'v_o': 'o_v_o', 'nondirect': 'o_nd'})
    o2 = orc[orc.key_method != '*'][['source', 'pop', 'seed', 'method', 'min_tp', 'covar', 'pheno',
                                     'v_o', 'nondirect']].rename(columns={'v_o': 'o2_v_o', 'nondirect': 'o2_nd'})
    x = x.merge(o1, on=['source', 'pop', 'seed', 'covar', 'pheno'], how='left')
    x = x.merge(o2, on=['source', 'pop', 'seed', 'method', 'min_tp', 'covar', 'pheno'], how='left')
    use2 = x.min_tp != 'none'
    x['e_direct'] = np.where(use2, x.v_o - x.o2_v_o, x.v_o - x.o_v_o)
    x['e_nd'] = np.where(use2, x.nondirect - x.o2_nd, x.nondirect - x.o_nd)
    g = x.groupby(['source', 'pop', 'method', 'min_tp', 'fit', 'covar', 'pheno'])
    return g.agg(seeds=('seed', 'nunique'), direct=('b_direct', _ms), nondirect=('b_nd', _ms),
                 nondirect_raw=('b_nd_raw', _ms), v_p_old=('b_vp_old', _ms),
                 imp_direct=('e_direct', _ms), imp_nondirect=('e_nd', _ms)).reset_index()


def table_draws(w, est):
    x = w[w.estimator == est]
    x = pd.concat([_pick_fit(x[x.method != 'true']), x[x.method == 'true']], ignore_index=True)

    def neg(v):
        v = v.dropna()
        return '%.2f' % (v < 0).mean() if len(v) else 'NA'

    agg = dict(fits=('v_o', 'count'), v_o=('v_o', 'mean'), v_o_sd=('v_o', 'std'),
               nondirect=('nondirect', 'mean'), nondirect_sd=('nondirect', 'std'),
               b_direct=('b_direct', 'mean'), b_nd=('b_nd', 'mean'), pc_var=('pc_var', 'mean'),
               v_p_neg=('v_p', neg))
    if est == 'reml':
        agg.update(timeouts=('timeout', lambda v: int(np.nansum(v))),
                   errors=('error', lambda v: int(np.nansum(v))),
                   not_conv=('converged', lambda v: int(np.sum(v.dropna() == 0))))
    g = x.groupby(['source', 'pop', 'method', 'min_tp', 'fit', 'covar', 'pheno'])
    t = g.agg(**agg).reset_index()
    for c in ('v_o', 'v_o_sd', 'nondirect', 'nondirect_sd', 'b_direct', 'b_nd', 'pc_var'):
        t[c] = t[c].map(lambda v: 'NA' if not np.isfinite(v) else '%.3f' % v)
    return t


def table_n(df):
    d = df[(df.estimator == 'diag') & df.metric.isin(['n', 'n_reml'])]
    if not len(d):
        return d
    t = d.pivot_table(index=['source', 'pop', 'method', 'min_tp'], columns='metric', values='value',
                      aggfunc='mean').reset_index()
    for c in ('n', 'n_reml'):
        if c in t:
            t[c] = t[c].round(0)
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dirs', nargs='*')
    ap.add_argument('--ben2', default=None, help="BEN-2's pc directory (no pc_var: no-PC rows only)")
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    parts = []
    if a.dirs:
        parts.append(load(a.dirs, 'new'))
    if a.ben2:
        b = load([a.ben2], 'ben2')
        if b is not None:
            b = b[b.covar.isin(['none', ''])]             # no pc_var with PCs: not scorable anew
            parts.append(b)
    parts = [p for p in parts if p is not None]
    if not parts:
        raise SystemExit('no input')
    df = pd.concat(parts, ignore_index=True)
    w = wide(df)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 10000)
    pd.set_option('display.max_colwidth', 30)
    out = ['# RDR re-scored under the user\'s framing (truth: direct 0.4; non-direct 0.10 + s, '
           's = 0.05 in P1)',
           '', '## 1. True parents, expected HE: old-truth and new-truth biases', _fmt(table_true(w)),
           '', '## 2. Methods, expected HE (corrected fit where available): new-truth biases, old v_p bias, '
           'imputation effect (method minus true parents on the same rows)', _fmt(table_methods(w)),
           '', '## 3. REML on phenotype draws', _fmt(table_draws(w, 'reml')),
           '', '## 4. HE on phenotype draws', _fmt(table_draws(w, 'he')),
           '', '## 5. Probands used (mean over seeds)', _fmt(table_n(df))]
    txt = '\n'.join(out) + '\n'
    if a.out:
        with open(a.out, 'w') as f:
            f.write(txt)
        w.to_csv(os.path.splitext(a.out)[0] + '_fits.csv', index=False)
    print(txt)


if __name__ == '__main__':
    main()
