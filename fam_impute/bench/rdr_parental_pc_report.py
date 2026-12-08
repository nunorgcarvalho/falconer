#!/usr/bin/env python3
r"""RDR with parental PCs (task 184054): which PC set to adjust for, and the direct signal along
the PCs.

Scores the runs of `pc_downstream.py` with `--covars none,pcs,ppcs,both[,...] --phenos
P0,P1,P2,P3` under the user's framing: the non-direct total ($v_p + c_{op}$ + the non-direct PC
variance `pc_var`) is a catch-all for all non-direct variance, PC-explained variance included,
and the direct total is $v_o$ + `pc_direct` (the probands' own PCs given the parents', 'both'
only).  Truths: direct $0.4 + s_2$, non-direct $0.1 + s$, with $s$ the environment of ancestry
(P1, P3) and $s_2$ the direct effect along ancestry (P2, P3), each 0.05.  In P3 the two terms
covary: $2\sqrt{s s_2}\rho$, $\rho$ the correlation of ancestry and the direct ancestry score
over the probands (from the run's log).  Like $c_{op}$, a covariance between a direct and a
non-direct term, it goes to the non-direct truth (decision D-0071 puts the PC cross term there).

PC sets: `pcs` the probands' PCs, `ppcs` the mid-parents' (projected from the true or imputed
parental sums), `both` parental then the probands' (Sotoudeh et al. 2026); a number gives the
PCs used (default 10).  Methods are scored on the corrected fit ($R_{pp} + 2P$) where it exists,
at the default information rule (0.02); the true parents on every proband.

Tables (means over seeds, or over fits for REML; SD in parentheses):
1. ancestry captured (R^2 of pedigree ancestry, and of the direct ancestry score, on each set),
   and how close the imputed mid-parent PCs are to the true parents' and the probands';
2. expected HE: bias of direct / non-direct per PC set and phenotype model;
3. REML: the same, mean (SD) over fits, with pc_var, pc_direct;
4. the direct signal along the PCs: pc_direct (REML, expected HE), and how much of the P2 direct
   effect each set leaves in the direct total;
5. the REML-HE gap in the PC variance: REML's GLS total, the OLS total at REML's components
   (`pc_var_ols`) and expected HE's total, per PC set.

Usage:
    python3 rdr_parental_pc_report.py DIR [DIR ...] [--out FILE]
Simulated data only."""
import argparse
import glob
import os

import numpy as np
import pandas as pd

V_O, V_P = 0.4, 0.1
PHENOS = {'P0': (0.0, 0.0), 'P1': (0.05, 0.0), 'P2': (0.0, 0.05), 'P3': (0.05, 0.05)}
KEYS = ['pop', 'seed', 'method', 'min_tp', 'fit', 'covar', 'pheno', 'estimator', 'draw']


def load(dirs):
    out = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, 'pcdown_*.csv'))):
            if f.endswith('pcdown_table.csv'):
                continue
            x = pd.read_csv(f, dtype={'min_tp': str, 'method': str, 'fit': str, 'covar': str,
                                      'pheno': str})
            x['min_tp'] = x['min_tp'].fillna('none')
            out.append(x)
    return pd.concat(out, ignore_index=True)


def rhos(dirs):
    """{(pop, seed): corr(ancestry, direct ancestry score)} from the runs' logs."""
    import re
    out = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, 'pcdown_log_*.txt')):
            pop = seed = None
            for line in open(f):
                m = re.match(r'== (\S+) size \S+ seed (\d+):', line)
                if m:
                    pop, seed = m.group(1), int(m.group(2))
                m = re.match(r'direct ancestry score: corr with ancestry ([-0-9.]+)', line)
                if m and pop is not None:
                    tag = os.path.basename(f)
                    c = re.search(r'_c(\d+)\.txt$', tag)
                    out[(pop + ('_c%s' % c.group(1) if c else ''), seed)] = float(m.group(1))
    return out


def wide(df, rho=None):
    est = df[df.estimator.isin(['he_exp', 'he', 'reml'])]
    w = est.pivot_table(index=KEYS, columns='metric', values='value', aggfunc='first').reset_index()
    for c in ('pc_var', 'pc_direct', 'pc_var_total', 'pc_var_ols', 'pc_parental', 'pc_cross',
              'converged', 'timeout', 'error'):
        if c not in w:
            w[c] = np.nan
    nopc = w.covar == 'none'
    for c in ('pc_var', 'pc_direct', 'pc_var_total'):
        w.loc[nopc, c] = w.loc[nopc, c].fillna(0.0)
    w['pc_direct'] = w.pc_direct.fillna(0.0)
    if 'pc_seg_direct' in w:
        w['pc_total'] = (w.pc_total if 'pc_total' in w else pd.Series(np.nan, index=w.index)
                         ).fillna(w.pc_var_total)
    s = w.pheno.map(lambda p: PHENOS[p][0])
    s2 = w.pheno.map(lambda p: PHENOS[p][1])
    w['d_truth'] = V_O + s2
    r = np.array([(rho or {}).get((p_, int(sd_)), np.nan) for p_, sd_ in zip(w['pop'], w['seed'])])
    w['nd_truth'] = V_P + s + 2.0 * np.sqrt(s * s2) * np.where(np.isfinite(r), r, 0.0)
    w['direct'] = w.v_o + w.pc_direct
    w['nondirect'] = w.v_p + w.c_op + w.pc_var
    w['b_d'] = w.direct - w.d_truth
    w['b_nd'] = w.nondirect - w.nd_truth
    return w


def pick(w):
    """The rows scored: true parents on every proband (uncorr); each method's corrected fit
    (uncorr if it has none) at the 0.02 rule."""
    t = w[(w.method == 'true') & (w.fit == 'uncorr')]
    m = w[(w.method != 'true') & (w.min_tp == '0.02') & w.fit.isin(['corr', 'uncorr'])]
    has_corr = set(m[m.fit == 'corr'].method)
    m = m[(m.fit == 'corr') | ~m.method.isin(has_corr)]
    return pd.concat([t, m], ignore_index=True)


def order(methods):
    pref = ['true', 'snipar_pc', 'snipar', 'best_pc', 'best', 'best[pc]', 'glaive[pc]', 'glaive']
    return [x for x in pref if x in methods] + sorted(set(methods) - set(pref))


def cset_order(cs):
    def key(c):
        base = c.rstrip('0123456789')
        k = c[len(base):] or '10'
        sets = ['none', 'pcs', 'ppcs', 'both', 'bothms', 'pcre']
        return (sets.index(base) if base in sets else 9, int(k))
    return sorted(cs, key=key)


def fmt(m, s=None, nd=3):
    if s is None or not np.isfinite(s):
        return ('%+.' + str(nd) + 'f') % m
    return ('%+.' + str(nd) + 'f (%.' + str(nd) + 'f)') % (m, s)


def table_ancestry(df, out):
    d = df[(df.estimator == 'diag') & df.metric.str.contains(r'^(?:anc_r2|dir_r2|corr_par|seg_share)')]
    d = d[(d.method == 'true') | (d.min_tp == '0.02')]
    g = d.groupby(['pop', 'method', 'metric']).value.mean().unstack('metric')
    out.append('## 1. Ancestry captured by each PC set (R^2; mean over seeds; methods at the 0.02 rule)\n')
    cols = [c for c in g.columns if c.startswith('anc_r2')]
    keep = ['anc_r2:pcs10', 'anc_r2:pcs40', 'anc_r2:ppcs10', 'anc_r2:ppcs40', 'anc_r2:ppcs_true10',
            'anc_r2:both10', 'dir_r2:pcs10', 'dir_r2:ppcs10', 'dir_r2:both10',
            'corr_par_true:PC1', 'corr_par_pro:PC1', 'seg_share:PC1']
    keep = [c for c in keep if c in g.columns]
    del cols
    for pop in g.index.get_level_values(0).unique():
        sub = g.loc[pop]
        sub = sub.loc[order(list(sub.index)), keep]
        out.append('### %s\n' % pop)
        out.append(sub.to_string(float_format=lambda x: '%.3f' % x) + '\n')


def table_bias(w, est, out, title):
    x = pick(w[w.estimator == est])
    out.append('## %s\n' % title)
    out.append('bias of direct / non-direct (truths: direct 0.4 + s2, non-direct 0.1 + s); '
               + ('mean over seeds' if est == 'he_exp' else 'mean (SD) over fits') + '\n')
    for pop in sorted(x['pop'].unique()):
        xp = x[x['pop'] == pop]
        out.append('### %s\n' % pop)
        rows = []
        for meth in order(list(xp.method.unique())):
            for cs in cset_order(list(xp[xp.method == meth].covar.unique())):
                r = {'method': meth, 'set': cs}
                for ph in ('P0', 'P1', 'P2', 'P3'):
                    z = xp[(xp.method == meth) & (xp.covar == cs) & (xp.pheno == ph)]
                    if not len(z):
                        continue
                    if est == 'he_exp':
                        r[ph] = '%s / %s' % (fmt(z.b_d.mean()), fmt(z.b_nd.mean()))
                    else:
                        r[ph] = '%s / %s' % (fmt(z.b_d.mean(), z.b_d.std()),
                                             fmt(z.b_nd.mean(), z.b_nd.std()))
                if est == 'reml':
                    bad = ((x.method == meth) & (x.covar == cs) & (x['pop'] == pop))
                    zz = x[bad]
                    r['fails'] = int((zz.timeout.fillna(0) > 0).sum() + (zz.error.fillna(0) > 0).sum()
                                     + (zz.converged == 0).sum())
                rows.append(r)
        out.append(pd.DataFrame(rows).to_string(index=False) + '\n')


def table_pc_parts(w, out):
    out.append('## 4. The PC variance parts: pc_var (non-direct) and pc_direct, mean over seeds / fits\n')
    for est in ('he_exp', 'reml'):
        x = pick(w[(w.estimator == est) & (w.covar != 'none')])
        g = x.groupby(['pop', 'method', 'covar', 'pheno'])[['pc_var', 'pc_parental', 'pc_cross',
                                                             'pc_direct', 'v_o', 'direct']].mean()
        g = g.unstack('pheno')
        out.append('### %s\n' % est)
        for pop in g.index.get_level_values(0).unique():
            sub = g.loc[pop]
            idx = [(m_, c_) for m_ in order(list(sub.index.get_level_values(0).unique()))
                   for c_ in cset_order(list(sub.loc[m_].index))]
            sub = sub.loc[idx]
            sub.columns = ['%s:%s' % c for c in sub.columns]
            out.append('#### %s\n' % pop)
            out.append(sub.to_string(float_format=lambda v: '%.3f' % v) + '\n')


def table_gap(w, out):
    out.append('## 5. The REML-HE gap in the PC variance (total along the PCs, true parents, '
               'every proband; REML mean over fits)\n')
    x = w[(w.method == 'true') & (w.fit == 'uncorr') & (w.covar != 'none')]
    r = x[x.estimator == 'reml'].groupby(['pop', 'covar', 'pheno'])[
        ['pc_var_total', 'pc_var_ols', 'pc_var_raw', 'pc_var_ols_raw', 'v_o', 'v_p', 'c_op']].mean()
    h = x[x.estimator == 'he_exp'].groupby(['pop', 'covar', 'pheno'])[['pc_var_total', 'v_o', 'v_p', 'c_op']].mean()
    h.columns = ['he_' + c for c in h.columns]
    out.append(r.join(h).to_string(float_format=lambda v: '%.4f' % v) + '\n')


def table_removed(w, out):
    out.append('## 6. The direct signal along ancestry kept in the direct total: (direct in P2 - '
               'direct in P0) / 0.05, on the same draws (1 = all of it, 0 = all moved to non-direct), '
               'and the shift of the direct total in P0 against no PCs (PC adjustment taking direct '
               'variance without stratification).\n')
    rows = []
    for est in ('he_exp', 'reml'):
        x = pick(w[w.estimator == est])
        g = x.groupby(['pop', 'method', 'covar', 'pheno']).direct.mean().unstack('pheno')
        if 'P2' not in g or 'P0' not in g:
            continue
        kept = ((g['P2'] - g['P0']) / 0.05).rename('kept_' + est)
        rows.append(kept)
        d0 = g['P0']
        base = d0.xs('none', level='covar')
        shift = (d0 - base.reindex(d0.index.droplevel('covar')).values).rename('P0_direct_vs_none_' + est)
        rows.append(shift)
    if rows:
        t = pd.concat(rows, axis=1)
        out.append(t.to_string(float_format=lambda v: '%.3f' % v) + '\n')


PARTS = ['pc_direct', 'pc_parental', 'pc_cross', 'pc_total', 'pc_seg_direct', 'pc_seg_parental',
         'pc_seg_cross']


def table_split(w, out):
    """The parts of the PC variance of 'both' (and 'bothms'): full-scaling pc_direct = b^2
    Var(C), the non-direct pc_parental and pc_cross, their total, and the deviation parts
    (pc_seg_*: b^2 Var(D), (a + b)^2 Var(P), the rest).  Expected HE: the expectation; REML: mean
    (SD over fits) [mean reported SE], and the mean correlation of the pc_direct and pc_var
    estimates."""
    if 'pc_seg_direct' not in w:
        return
    out.append('## 7. The split of the PC variance of both: full-scaling pc_direct = b^2 Var(C) '
               '(direct), pc_parental + pc_cross (non-direct), their total, and the deviation '
               'parts pc_seg_* (b^2 Var(D) within families, (a+b)^2 Var(P), the rest). Expected HE: '
               'the expectation; REML: mean (SD over fits) [mean reported SE]; truth along the PCs: '
               'direct 0 in P0/P1 and up to 0.05 in P2/P3 (the part of the direct ancestry score '
               'the PCs capture)\n')
    for est in ('he_exp', 'reml'):
        x = pick(w[(w.estimator == est) & w.covar.isin(['both', 'bothms'])])
        x = x[x.pc_seg_direct.notna() | (x.covar == 'bothms')]
        if x.empty:
            continue
        out.append('### %s\n' % est)
        rows = []
        for (pop, meth, cv), g in x.groupby(['pop', 'method', 'covar']):
            for part in PARTS:
                r = dict(pop=pop, method=meth, covar=cv, part=part[3:])
                for ph, gp in g.groupby('pheno'):
                    v = gp[part].astype(float)
                    if est == 'reml':
                        se = gp[part + '_se'].astype(float).mean() if part + '_se' in gp else np.nan
                        r[ph] = '%+.3f (%.3f) [%.3f]' % (v.mean(), v.std(), se)
                    else:
                        r[ph] = '%+.3f' % v.mean()
                rows.append(r)
            if est == 'reml' and 'pc_split_corr' in g:
                r = dict(pop=pop, method=meth, covar=cv, part='corr(direct, var)')
                for ph, gp in g.groupby('pheno'):
                    r[ph] = '%+.2f' % gp['pc_split_corr'].astype(float).mean()
                rows.append(r)
        t = pd.DataFrame(rows)
        for pop in t['pop'].unique():
            tp = t[t['pop'] == pop].drop(columns='pop')
            tp = tp.set_index(['method', 'covar', 'part'])
            tp = tp.loc[[(m_, c_, p_) for m_ in order(list(tp.index.get_level_values(0).unique()))
                         for c_ in cset_order(list(tp.loc[m_].index.get_level_values(0).unique()))
                         for p_ in tp.loc[(m_, c_)].index]]
            out.append('#### %s\n' % pop)
            out.append(tp.to_string() + '\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    df = load(a.dirs)
    rho = rhos(a.dirs)
    w = wide(df, rho)
    # runs before the expected-HE fix (no corr_anc_dir diagnostic) left out P3's covariance of
    # the environment and the direct score: their he_exp P3 rows are dropped (HE draws are right)
    fixed = set(map(tuple, df[df.metric == 'corr_anc_dir'][['pop', 'seed']].drop_duplicates().values))
    old = (w.estimator == 'he_exp') & (w.pheno == 'P3') & ~pd.Series(
        [(p_, s_) in fixed for p_, s_ in zip(w['pop'], w['seed'])], index=w.index)
    if old.any():
        out_note = 'expected-HE P3 dropped for %d fits of runs before the fix; see HE draws' % int(old.sum())
        w = w[~old]
    else:
        out_note = ''
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 60)
    pd.set_option('display.max_rows', 5000)
    out = ['# RDR with parental PCs: tables (pc_downstream runs: %s)\n' % ', '.join(a.dirs)]
    out.append('corr(ancestry, direct ancestry score) per run: %s\n'
               % ', '.join('%s s%d %.3f' % (k[0], k[1], v) for k, v in sorted(rho.items())))
    table_ancestry(df, out)
    if out_note:
        out.append(out_note + '\n')
    table_bias(w, 'he_exp', out, '2. Expected HE')
    table_bias(w, 'he', out, '2b. HE on phenotype draws')
    table_bias(w, 'reml', out, '3. REML on phenotype draws')
    table_pc_parts(w, out)
    table_gap(w, out)
    table_removed(w, out)
    table_split(w, out)
    text = '\n'.join(out)
    if a.out:
        with open(a.out, 'w') as f:
            f.write(text)
    print(text)


if __name__ == '__main__':
    main()
