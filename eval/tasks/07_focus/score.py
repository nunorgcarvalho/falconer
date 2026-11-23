#!/usr/bin/env python3
"""Task 07 (gene-level fine-mapping of TWAS signals, FOCUS).

Track A: the real-data table and the gene-level PIPs equal to pyfocus's.
Track B: calibration and power of the PIPs on the gene-level simulation."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalcore as E  # noqa: E402
import printed  # noqa: E402

a = E.args('07_focus')
BINS = [0, 0.01, 0.1, 0.5, 0.9, 1.0000001]
NAMES = ['<0.01', '0.01-0.1', '0.1-0.5', '0.5-0.9', '>0.9']

# ---- Track A
checks = {}
TABLES = ['sim50.%d.focus.tsv' % t for t in range(1, 21)] if a.set == 'multi' else ['PRAD.focus.tsv']


def nrows(p):          # a trait without a genome-wide significant region has no table (or an empty one)
    return sum(1 for ln in open(p) if ln.strip()) if os.path.exists(p) else 0


for f in TABLES:
    rp, sp_ = os.path.join(a.reference, f), os.path.join(a.submission, f)
    if a.set == 'multi' and nrows(rp) <= 1:
        checks[f] = {'pass': nrows(sp_) <= 1, 'rows_reference': 0, 'rows_submission': max(nrows(sp_) - 1, 0),
                     'note': 'no fine-mapped region in the reference'}
        continue
    checks[f] = printed.compare(rp, sp_, key=('block', 'ens_gene_id', 'mol_name'),
                                ignore=('tissue', 'ref_name'))     # labels of the weight database, not results
sub = None
sp = os.path.join(a.submission, 'genelevel.pips.tsv')
if os.path.exists(sp):
    sub = pd.read_csv(sp, sep='\t')
    rp = os.path.join(a.reference, 'genelevel.pips.tsv')
    if os.path.exists(rp):
        checks['genelevel.pips.tsv'] = E.compare_tables(pd.read_csv(rp, sep='\t'), sub, ['region', 'gene'], rtol=0.0, atol=1e-6)
    else:
        checks['genelevel.pips.tsv'] = {'pass': False, 'error': 'no reference output'}
else:
    checks['genelevel.pips.tsv'] = {'pass': False, 'error': 'missing genelevel.pips.tsv'}

# ---- Track B
acc = None
if sub is not None:
    truth = pd.read_csv(os.path.join(a.task_dir, 'truth', a.set, 'genelevel.truth.tsv.gz'), sep='\t')
    d = truth.merge(sub[sub.gene >= 0], on=['region', 'gene'], how='left')
    missing = int(d.pip.isna().sum())
    d['pip'] = d.pip.fillna(0.0).clip(0, 1)
    d['in_cred_set'] = d.in_cred_set.fillna(0)

    def summ(x):
        c = x.causal == 1
        p = x.pip.values
        cal, ece = {}, 0.0
        for lo, hi, nm in zip(BINS[:-1], BINS[1:], NAMES):
            s = (p >= lo) & (p < hi)
            if s.any():
                cal[nm] = dict(genes=int(s.sum()), fraction_causal=float(c[s].mean()), mean_pip=float(p[s].mean()))
                ece += s.sum() * abs(c[s].mean() - p[s].mean())
        hi9 = p > 0.9
        nreg = x.region.nunique()
        return {'regions': int(nreg), 'gene_models': int(len(x)), 'causal': int(c.sum()),
                'causal_pip_gt_0.5': int((c & (p > 0.5)).sum()), 'causal_pip_gt_0.9': int((c & hi9).sum()),
                'noncausal_pip_gt_0.5': int((~c & (p > 0.5)).sum()), 'noncausal_pip_gt_0.9': int((~c & hi9).sum()),
                'fraction_causal_among_pip_gt_0.9': float(c[hi9].mean()) if hi9.any() else None,
                'sum_pip_over_causal': float(p.sum() / max(c.sum(), 1)),
                'causal_in_credible_set': int((c & (x.in_cred_set == 1)).sum()),
                'genes_per_credible_set': float((x.in_cred_set == 1).sum() / nreg),
                'calibration': cal, 'calibration_error': float(ece / len(x))}
    acc = dict(metric='gene-level simulation under the FOCUS model on real correlation matrices; calibration = fraction of '
                      'genes that are causal per PIP bin against the mean PIP of the bin; calibration_error = mean over genes of '
                      '|fraction causal - mean PIP| of their bin',
               overall=summ(d), by_scenario={s: summ(x) for s, x in d.groupby('scenario')}, gene_models_missing=missing)
    o = acc['overall']
    acc['headline'] = {'causal_pip>0.5': '%d/%d' % (o['causal_pip_gt_0.5'], o['causal']), 'causal_pip>0.9': o['causal_pip_gt_0.9'],
                       'false_pip>0.5': o['noncausal_pip_gt_0.5'], 'calibration_error': round(o['calibration_error'], 5),
                       'frac_causal_in_0.5-0.9': round(o['calibration'].get('0.5-0.9', {}).get('fraction_causal', float('nan')), 3)}
E.finish(a, equivalence=E.merge_checks(checks), accuracy=acc, steps=lambda label: label.split('.')[0])   # focus | genelevel
