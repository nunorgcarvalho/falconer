#!/usr/bin/env python3
"""Task 15 (PoPS): compare a run with the published program's files (Track A) and with the simulated
truth (Track B).  Tolerances and metrics: task.md."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

LOCO = {'dev': ['6', '16', '21'], 'test': ['1', '12', '22'], 'multi': []}
META = ['METHOD', 'SELECTED_CV_ALPHA', 'BEST_CV_SCORE']

a = E.args('15_pops')
tdir = os.path.join(a.task_dir, 'truth', a.set)
loco = os.environ['POPS_LOCO'].split() if os.environ.get('POPS_LOCO') else LOCO.get(a.set, [])


def traits_of(d):
    return sorted(f[5:-6] for f in os.listdir(d) if f.startswith('pops.') and f.endswith('.preds')
                  and '.loco' not in f) if os.path.isdir(d) else []


def cmp(ref, sub, rules, exact=()):
    """ref, sub: DataFrames with the same index.  rules: {column: (rtol, atol)}, atol a number or an array (one
    per row).  A cell passes when |ref - sub| <= atol + rtol |ref|, or both are missing."""
    out = dict(rows_reference=int(len(ref)), rows_submission=int(len(sub)))
    if len(ref) == 0:
        return dict(out, error='reference table is empty', **{'pass': False})
    common = ref.index.intersection(sub.index)
    out.update(rows_missing=int(len(ref) - len(common)), rows_extra=int(len(sub) - len(common)),
               columns_missing=[c for c in list(rules) + list(exact) if c in ref.columns and c not in sub.columns])
    r, s = ref.loc[common], sub.loc[common]
    cells = bad = 0
    worst = {}
    for c, (rtol, atol) in rules.items():
        if c not in r.columns or c not in s.columns:
            continue
        x, y = r[c].values.astype(float), s[c].values.astype(float)
        at = atol if np.isscalar(atol) else pd.Series(atol, index=ref.index).loc[common].values
        d = np.where(np.isnan(x) & np.isnan(y), 0.0, np.abs(x - y))
        d = np.where(np.isnan(d), np.inf, d)
        ok = d <= at + rtol * np.abs(np.nan_to_num(x))
        cells += len(x)
        bad += int((~ok).sum())
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = np.where(d > 0, d / np.abs(x), 0.0)
        worst[c] = dict(max_abs_diff=float(d.max()) if len(d) else 0.0,
                        max_rel_diff=float(np.nanmax(np.where(np.isfinite(rel), rel, np.nan))) if np.isfinite(rel).any() else None,
                        outside=int((~ok).sum()))
    for c in exact:
        if c in r.columns and c in s.columns:
            ne = r[c].astype(str).values != s[c].astype(str).values
            cells += len(ne)
            bad += int(ne.sum())
            worst[c] = dict(mismatches=int(ne.sum()))
    out.update(cells=int(cells), cells_outside_tolerance=int(bad), columns=worst)
    out['pass'] = bool(out['rows_missing'] == 0 and out['rows_extra'] == 0 and not out['columns_missing'] and bad == 0)
    return out


def read3(prefix):
    if not all(os.path.exists(prefix + e) for e in ('.preds', '.coefs', '.marginals')):
        return None
    pr = pd.read_csv(prefix + '.preds', sep='\t').set_index('ENSGID')
    co = pd.read_csv(prefix + '.coefs', sep='\t').set_index('parameter')
    ma = pd.read_csv(prefix + '.marginals', sep='\t', index_col=0)
    return pr, co, ma


def equivalence(rp, sp):
    r, s = read3(rp), read3(sp)
    if r is None:
        return None
    if s is None:
        return {'pass': False, 'error': 'output files missing'}
    (rpr, rco, rma), (spr, sco, sma) = r, s
    out = {}
    # .marginals: beta within 1e-6 of itself + 1e-6 standard errors; se, pval relative 1e-6 / 1e-5; r2 1e-6 + 1e-9
    out['marginals'] = cmp(rma, sma, {'beta': (1e-6, 1e-6 * rma.se.fillna(0).values), 'se': (1e-6, 0.0),
                                      'pval': (1e-5, 1e-300), 'r2': (1e-6, 1e-9)}, exact=['selected'])
    # .coefs: the same penalty; score relative 1e-6; coefficients relative 1e-5 + 1e-7 x the largest |coefficient|
    rb = pd.to_numeric(rco.beta.drop(META, errors='ignore'), errors='coerce').to_frame('beta')
    sb = pd.to_numeric(sco.beta.drop(META, errors='ignore'), errors='coerce').to_frame('beta')
    out['coefs'] = cmp(rb, sb, {'beta': (1e-5, 1e-7 * float(rb.beta.abs().max()) if len(rb) else 0.0)})
    ok_meta = all(k in sco.index for k in META) and sco.beta['METHOD'] == rco.beta['METHOD'] and \
        np.isclose(float(sco.beta['SELECTED_CV_ALPHA']), float(rco.beta['SELECTED_CV_ALPHA']), rtol=1e-9, atol=0) and \
        np.isclose(float(sco.beta['BEST_CV_SCORE']), float(rco.beta['BEST_CV_SCORE']), rtol=1e-6, atol=0)
    out['coefs_header'] = {'pass': bool(ok_meta), 'alpha_reference': float(rco.beta['SELECTED_CV_ALPHA']),
                           'alpha_submission': float(sco.beta['SELECTED_CV_ALPHA']) if 'SELECTED_CV_ALPHA' in sco.index else None,
                           'score_reference': float(rco.beta['BEST_CV_SCORE']),
                           'score_submission': float(sco.beta['BEST_CV_SCORE']) if 'BEST_CV_SCORE' in sco.index else None}
    # .preds: score relative 1e-5 + 1e-7 standard deviations of the score; Y, Y_proj 1e-6 + 1e-9; flags equal
    out['preds'] = cmp(rpr, spr, {'PoPS_Score': (1e-5, 1e-7 * float(rpr.PoPS_Score.std())), 'Y': (1e-6, 1e-9), 'Y_proj': (1e-6, 1e-9)},
                       exact=[c for c in rpr.columns if c.endswith('_gene')])
    return {'pass': all(v['pass'] for v in out.values()), 'files': out}


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 10 and np.std(x[ok]) > 0 else None


def auc(score, positive):
    r = pd.Series(score).rank().values
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None


def accuracy(t, d):
    """against truth/<set>/<trait>.genes.tsv and .features.tsv (simulated traits only)"""
    gp = os.path.join(tdir, t + '.genes.tsv')
    if not os.path.exists(gp):
        return None
    tg = pd.read_csv(gp, sep='\t', dtype={'CHR': str}).set_index('ENSGID')
    tf = pd.read_csv(os.path.join(tdir, t + '.features.tsv'), sep='\t').set_index('feature')
    out = dict(causal_features=int(len(tf)))
    p = os.path.join(d, 'pops.%s.preds' % t)
    if os.path.exists(p):
        pr = pd.read_csv(p, sep='\t').set_index('ENSGID').reindex(tg.index)
        out['fit_corr_in_sample'] = corr(pr.PoPS_Score.values, tg.signal.values)
    for key, p, chrs in (('loco_corr', os.path.join(d, 'pops.%s.loco.preds' % t), loco),
                         ('loco_corr_all_chromosomes', os.path.join(d, 'loco', 'pops.%s.loco.preds' % t), None)):
        if os.path.exists(p) and (chrs is None or chrs):
            pr = pd.read_csv(p, sep='\t').set_index('ENSGID').reindex(tg.index)
            m = np.ones(len(tg), dtype=bool) if chrs is None else tg.CHR.isin(chrs).values
            out[key] = corr(pr.PoPS_Score.values[m], tg.signal.values[m])
            out[key + '_genes'] = int((m & pr.PoPS_Score.notna().values).sum())
    p = os.path.join(d, 'pops.%s.marginals' % t)
    if os.path.exists(p):
        ma = pd.read_csv(p, sep='\t', index_col=0)
        causal = ma.index.isin(tf.index)
        ok = ma.pval.notna().values
        out['causal_selected'] = float(ma.selected.values[causal].mean())
        out['noncausal_selected'] = float(ma.selected.values[~causal & ok].mean())
        out['feature_auc'] = auc(-np.log10(np.maximum(ma.pval.values[ok], 1e-300)), causal[ok])
    return out


ref_traits, sub_traits = traits_of(a.reference), traits_of(a.submission)
is_ref = os.path.abspath(a.reference) == os.path.abspath(a.submission)
checks = {}
if not is_ref and ref_traits:
    for t in ref_traits:
        e = equivalence(os.path.join(a.reference, 'pops.' + t), os.path.join(a.submission, 'pops.' + t))
        if e is not None:
            checks[t] = e
        for c in loco:
            e = equivalence(os.path.join(a.reference, 'pops.%s.loco_chr%s' % (t, c)), os.path.join(a.submission, 'pops.%s.loco_chr%s' % (t, c)))
            if e is not None:
                checks['%s.loco_chr%s' % (t, c)] = e
per = {}
for t in sorted(set(f[:-10] for f in os.listdir(tdir) if f.endswith('.genes.tsv'))) if os.path.isdir(tdir) else []:
    per[t] = accuracy(t, a.submission)
keys = ['loco_corr', 'loco_corr_all_chromosomes', 'fit_corr_in_sample', 'causal_selected', 'noncausal_selected', 'feature_auc']
head = {k: round(float(np.mean([v[k] for v in per.values() if v.get(k) is not None])), 4)
        for k in keys if any(v.get(k) is not None for v in per.values())}
head['complete'] = bool(per) and all('fit_corr_in_sample' in v for v in per.values())
acc = dict(headline=head, traits=per,
           note='simulated traits only; means over traits.  loco_corr: correlation of the leave-one-chromosome-out score with '
                'the simulated signal over the MAGMA genes of the chromosomes left out in this set (%s); '
                'loco_corr_all_chromosomes: the same with every chromosome left out (only runs that provide it); '
                'fit_corr_in_sample: score of the default fit (trained on the same genes) against the signal; '
                'causal_selected / noncausal_selected: share of the truly causal / other features selected by the default fit '
                '(other features are correlated with causal ones, so the second is not a false-positive rate); feature_auc: '
                'ranking of causal against other features by marginal p-value' % (' '.join(loco) or 'none'))


def step(label):
    return label.split('.')[0]


E.finish(a, equivalence=E.merge_checks(checks) if checks else None, accuracy=acc, steps=step)
