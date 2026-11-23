#!/usr/bin/env python3
"""Task 02 (LD Score regression: heritability, partitioned heritability, genetic correlation).

Track A: the numbers of the .log / .results files against ldsc.py's.
Track B: bias, error and calibration of heritability, enrichment and genetic correlation
against the simulation truth (truth/<set>/sim.{h2,rg,enrichment}.tsv)."""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

NUM = r'([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf|NA))'
PAT = {('h2', 'h2_se'): r'Total Observed scale h2: %s \(%s\)' % (NUM, NUM),
       ('lambda_gc',): r'Lambda GC: %s' % NUM,
       ('mean_chi2',): r'Mean Chi\^2: %s' % NUM,
       ('intercept', 'intercept_se'): r'Intercept: %s \(%s\)' % (NUM, NUM),
       ('ratio', 'ratio_se'): r'Ratio: %s \(%s\)' % (NUM, NUM)}
H2_COLS = ['h2', 'h2_se', 'lambda_gc', 'mean_chi2', 'intercept', 'intercept_se', 'ratio', 'ratio_se']
RG_COLS = ['rg', 'se', 'z', 'p', 'h2_obs', 'h2_obs_se', 'h2_int', 'h2_int_se', 'gcov_int', 'gcov_int_se']


def fl(x):
    try:
        return float(x)
    except ValueError:
        return np.nan


def tag(path):
    b = os.path.basename(path)
    for suf in ('.gz', '.bz2', '.sumstats'):
        if b.endswith(suf):
            b = b[:-len(suf)]
    return b


def h2_table(d, kind):
    """one row per <kind>.<trait>.log: the result lines of an ldsc --h2 log"""
    rows = []
    for p in sorted(glob.glob(os.path.join(d, kind + '.*.log'))):
        txt = open(p).read()
        r = {'trait': os.path.basename(p)[len(kind) + 1:-4]}
        for cols, pat in PAT.items():
            m = re.search(pat, txt)
            for i, c in enumerate(cols):
                r[c] = fl(m.group(i + 1)) if m else np.nan
        if not np.isnan(r['h2']):
            rows.append(r)
    return pd.DataFrame(rows, columns=['trait'] + H2_COLS)


def rg_table(d):
    """rows of the 'Summary of Genetic Correlation Results' tables of all rg.<i>.log"""
    rows = []
    for p in sorted(glob.glob(os.path.join(d, 'rg.*.log'))):
        lines = open(p).read().split('\n')
        try:
            i = next(k for k, ln in enumerate(lines) if ln.startswith('Summary of Genetic Correlation Results'))
        except StopIteration:
            continue
        head = lines[i + 1].split()
        for ln in lines[i + 2:]:
            f = ln.split()
            if len(f) != len(head):
                break
            r = dict(zip(head, f))
            rows.append(dict({'run': os.path.basename(p)[:-4], 'p1': tag(r['p1']), 'p2': tag(r['p2'])},
                             **{c: fl(r[c]) for c in RG_COLS if c in r}))
    # alternative form: one table of pairs (fastldsc --rg-all-pairs writes rg.rg.tsv)
    p = os.path.join(d, 'rg.rg.tsv')
    if os.path.exists(p):
        t = pd.read_csv(p, sep='\t')
        for _, r in t.iterrows():
            rows.append(dict({'run': 'pairs', 'p1': tag(r['p1']), 'p2': tag(r['p2'])},
                             **{c: fl(r[c]) for c in RG_COLS if c in t.columns}))
    return pd.DataFrame(rows, columns=['run', 'p1', 'p2'] + RG_COLS)


def calib(est, se, truth):
    """bias / error / calibration of estimates with standard errors against truth"""
    est, se, truth = [np.asarray(v, dtype=float) for v in (est, se, truth)]
    ok = np.isfinite(est) & np.isfinite(se) & np.isfinite(truth)
    out = {'n': int(ok.sum()), 'n_not_estimated': int((~ok).sum())}
    if ok.sum() < 2:
        return out
    e = est[ok] - truth[ok]
    out.update(bias=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())), mean_se=float(se[ok].mean()),
               sd_error=float(e.std(ddof=1)), se_over_sd=float(se[ok].mean() / e.std(ddof=1)),
               mean_z2=float(((e / se[ok]) ** 2).mean()),
               coverage95=float((np.abs(e) <= 1.96 * se[ok]).mean()))
    return out


a = E.args('02_ldsc_regression')
checks = {}
ref_h2, sub_h2 = h2_table(a.reference, 'h2'), h2_table(a.submission, 'h2')
ref_pt, sub_pt = h2_table(a.reference, 'part'), h2_table(a.submission, 'part')
ref_rg, sub_rg = rg_table(a.reference), rg_table(a.submission)
# ---- Track A ----
# log lines are printed with 4 decimals: allow one unit of the last printed digit
checks['h2 logs'] = E.compare_tables(ref_h2, sub_h2, 'trait', rtol=0.0, atol=1.5e-4)
checks['partitioned h2 logs'] = E.compare_tables(ref_pt, sub_pt, 'trait', rtol=0.0, atol=1.5e-4)
checks['rg summary tables'] = E.compare_tables(ref_rg, sub_rg, ['p1', 'p2'], rtol=2e-4, atol=1.5e-4, ignore=('run',))
for p in sorted(glob.glob(os.path.join(a.reference, 'part.*.results'))):
    b = os.path.basename(p)
    q = os.path.join(a.submission, b)
    if not os.path.exists(q):
        checks[b] = {'pass': False, 'error': 'missing'}
        continue
    checks[b] = E.compare_tables(pd.read_csv(p, sep='\t'), pd.read_csv(q, sep='\t'), 'Category', rtol=1e-5, atol=1e-7)

# ---- Track B ----
T = os.path.join(a.task_dir, 'truth', a.set, 'sim.')
acc = None
if os.path.exists(T + 'h2.tsv'):
    th = pd.read_csv(T + 'h2.tsv', sep='\t').set_index('trait')
    acc = {}
    for name, tab in (('h2', sub_h2), ('h2_partitioned', sub_pt)):
        t = tab[tab.trait.isin(th.index)]
        tr = th.loc[t.trait]
        acc[name] = calib(t.h2, t.h2_se, tr.h2_common)
        if len(t):
            acc[name]['relative_bias'] = float((t.h2.values / tr.h2_common.values - 1).mean())
            acc[name]['bias_vs_h2_of_all_snps'] = float((t.h2.values - tr.h2.values).mean())
            acc[name]['mean_intercept'] = float(t.intercept.mean())
    trg = pd.read_csv(T + 'rg.tsv', sep='\t').set_index(['p1', 'p2'])
    r = sub_rg[[k in trg.index for k in zip(sub_rg.p1, sub_rg.p2)]]
    tr = trg.loc[list(zip(r.p1, r.p2))]
    acc['rg'] = calib(r.rg, r.se, tr.rg)
    okr = np.isfinite(r.rg.values)
    if okr.sum() > 2:
        acc['rg']['correlation_with_truth'] = float(np.corrcoef(r.rg.values[okr], tr.rg.values[okr])[0, 1])
        acc['rg']['gcov_intercept_bias'] = float((r.gcov_int.values[okr] - tr.noise_correlation.values[okr]).mean())
    # enrichment of the annotations that were enriched / depleted in the simulation
    te = pd.read_csv(T + 'enrichment.tsv', sep='\t')
    te = te[te.simulated_fold.notnull()].set_index('Category')
    rows = []
    for q in sorted(glob.glob(os.path.join(a.submission, 'part.*.results'))):
        trait = os.path.basename(q)[5:-8]
        if trait not in th.index:
            continue
        d = pd.read_csv(q, sep='\t')
        d['Category'] = d.Category.str.replace(r'L2_0$', '', regex=True)
        d = d[d.Category.isin(te.index)]
        for _, x in d.iterrows():
            rows.append((trait, x.Category, x.Enrichment, x.Enrichment_std_error, te.enrichment[x.Category],
                         x['Prop._h2'], te.prop_h2[x.Category]))
    if rows:
        en = pd.DataFrame(rows, columns=['trait', 'Category', 'est', 'se', 'truth', 'prop_h2', 'prop_h2_truth'])
        acc['enrichment'] = calib(en.est, en.se, en.truth)
        acc['enrichment']['by_category'] = {
            c: dict(truth=float(g.truth.iloc[0]), mean_estimate=float(g.est.mean()), mean_se=float(g.se.mean()))
            for c, g in en.groupby('Category')}
    acc['headline'] = {'h2_bias': acc['h2'].get('bias'), 'h2_rmse': acc['h2'].get('rmse'),
                       'h2_cover95': acc['h2'].get('coverage95'),
                       'rg_bias': acc['rg'].get('bias'), 'rg_rmse': acc['rg'].get('rmse'),
                       'rg_cover95': acc['rg'].get('coverage95')}
E.finish(a, equivalence=E.merge_checks(checks), accuracy=acc,
         steps=lambda label: label.split('.')[0],
         notes='Truth: expected common-SNP heritability, enrichment and genetic correlation of the simulated '
               'traits; the real trait (PRAD) enters Track A only.')
