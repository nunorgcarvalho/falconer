#!/usr/bin/env python3
"""Task 10 (colocalisation): compare a submission with coloc's output (Track A) and score
the calls against the simulated sharing of causal variants (Track B)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

ABF_ATOL = 1e-6          # coloc.abf posterior probabilities (closed form)
SUSIE_ATOL = 1e-5        # coloc.susie posterior probabilities (inherit SuSiE's optimiser tolerance)
CALL = 0.8               # a hypothesis is "called" when its posterior probability exceeds this
PP = ['PP.H%d' % k for k in range(5)]

a = E.args('10_coloc')
tdir = os.path.join(a.task_dir, 'truth', a.set)
loci = pd.read_csv(os.path.join(tdir, 'loci.tsv'), sep='\t')
pairs = pd.read_csv(os.path.join(tdir, 'pairs.tsv'), sep='\t')
ldc = pd.read_csv(os.path.join(tdir, 'ldclass.tsv.gz'), sep='\t')
ldclass = {l: dict(zip(g.SNP, g.ldclass)) for l, g in ldc.groupby('locus')}
KEY_A, KEY_S = ['trait1', 'trait2'], ['trait1', 'trait2', 'idx1', 'idx2']


def read(d, locus, what):
    f = os.path.join(d, '%s.coloc_%s.tsv' % (locus, what))
    return pd.read_csv(f, sep='\t') if os.path.exists(f) else None


checks, missing, abf_all, sus_all = {}, [], [], []
hits = dict(rows=0, identical=0, equivalent=0, different=0)
for locus in loci.locus:
    ra, sa = read(a.reference, locus, 'abf'), read(a.submission, locus, 'abf')
    rs, ss = read(a.reference, locus, 'susie'), read(a.submission, locus, 'susie')
    if sa is None or ss is None:
        checks[locus] = {'pass': False, 'error': 'missing %s.coloc_abf.tsv or %s.coloc_susie.tsv' % (locus, locus)}
        missing.append(locus)
        continue
    abf_all.append(sa)
    sus_all.append(ss)
    if ra is None or rs is None:
        checks[locus] = {'pass': False, 'error': 'no reference output for ' + locus}
        continue
    checks[locus + '.abf'] = E.compare_tables(ra, sa, KEY_A, rtol=0.0, atol=ABF_ATOL, ignore=('locus',))
    checks[locus + '.susie'] = E.compare_tables(rs, ss, KEY_S, rtol=0.0, atol=SUSIE_ATOL, ignore=('locus', 'hit1', 'hit2'))
    if len(rs) and all(c in ss.columns for c in KEY_S + ['hit1', 'hit2']):
        m = rs.merge(ss, on=KEY_S, suffixes=('', '_sub'))
        cl = ldclass[locus]
        for h in ('hit1', 'hit2'):
            same = (m[h].astype(str) == m[h + '_sub'].astype(str)).values
            eq = np.array([cl.get(x, x) == cl.get(y, y) for x, y in zip(m[h].astype(str), m[h + '_sub'].astype(str))], dtype=bool)
            hits['rows'] += len(m)
            hits['identical'] += int(same.sum())
            hits['equivalent'] += int((eq & ~same).sum())
            hits['different'] += int((~eq).sum())
hits['pass'] = hits['different'] == 0
checks['lead_variants'] = hits


def frac(x):
    return float(np.mean(x)) if len(x) else float('nan')


def metrics(tr, A, S):
    """tr: truth rows; A: coloc.abf rows; S: coloc.susie rows"""
    out = dict(pairs={c: int((tr['class'] == c).sum()) for c in ('shared', 'distinct', 'one', 'none')})
    m = tr.merge(A, on=['locus', 'trait1', 'trait2'], how='left')
    h4, h3 = (m['PP.H4'] > CALL).values, (m['PP.H3'] > CALL).values
    sh, di = (m['class'] == 'shared').values, (m['class'] == 'distinct').values
    out['abf'] = dict(shared_called_H4=frac(h4[sh]), distinct_called_H3=frac(h3[di]), not_shared_called_H4=frac(h4[~sh]),
                      shared_called_H3=frac(h3[sh]))
    if len(S):
        g = S.assign(h4=S['PP.H4'] > CALL, h3=S['PP.H3'] > CALL).groupby(['locus', 'trait1', 'trait2'])[['h4', 'h3']].any().reset_index()
    else:
        g = pd.DataFrame(columns=['locus', 'trait1', 'trait2', 'h4', 'h3'])
    m = tr.merge(g, on=['locus', 'trait1', 'trait2'], how='left')
    h4 = (m['h4'] == True).values  # noqa: E712 (missing = no credible-set pair)
    h3 = (m['h3'] == True).values & ~h4  # noqa: E712
    out['susie'] = dict(shared_called_H4=frac(h4[sh]), distinct_called_H3=frac(h3[di]), not_shared_called_H4=frac(h4[~sh]),
                        shared_called_H3_only=frac(h3[sh]))
    return out


accuracy = None
if abf_all:
    A, S = pd.concat(abf_all, ignore_index=True), pd.concat([s for s in sus_all], ignore_index=True)
    tr = pairs[~pairs.locus.isin(missing)]
    allm = metrics(tr, A, S)
    head = {}
    for meth in ('abf', 'susie'):
        for k in ('shared_called_H4', 'distinct_called_H3', 'not_shared_called_H4'):
            head['%s_%s' % (meth, k)] = round(allm[meth][k], 4)
    accuracy = dict(headline=head, all=allm, by_group={g: metrics(tr[tr.group == g], A, S) for g in loci.group.unique()},
                    call_threshold=CALL, loci_missing=missing)
E.finish(a, equivalence=E.merge_checks(checks), accuracy=accuracy, steps=lambda label: label.split('.')[0],
         notes='Track A: PP.H0-H4 within %g (coloc.abf) / %g (coloc.susie) of coloc. Performance steps: ld = building the '
               'dense LD matrix (published tool only), coloc = everything else.' % (ABF_ATOL, SUSIE_ATOL))
