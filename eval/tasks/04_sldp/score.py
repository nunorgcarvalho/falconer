#!/usr/bin/env python3
"""Task 04 (signed LD profile regression).

Track A: sim.<k>.gwresults (z, p, mu, se(mu), rf, h2v, ...) against SLDP's, heritability and
seed fixed.  Track B: false-positive rate over the annotation-trait pairs with no directional
effect and power over the pairs with one (truth/<set>/sim.truth.tsv)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

a = E.args('04_sldp')
import glob  # noqa: E402
traits = ['sim.%d' % k for k in range(1, 25 if a.set == 'multi' else 11)]


def rd(d):
    """all *.gwresults of a directory (one file per trait, or one file with several traits)"""
    fr = [pd.read_csv(p, sep='\t') for p in sorted(glob.glob(os.path.join(d, '*.gwresults')))]
    fr = [f for f in fr if len(f)]
    if not fr:
        return pd.DataFrame(columns=['pheno', 'annot', 'z', 'p'])
    x = pd.concat(fr, ignore_index=True)
    return x[x.pheno.isin(traits)].drop_duplicates(['pheno', 'annot']).reset_index(drop=True)


ref, sub = rd(a.reference), rd(a.submission)
checks = {}
# z, mu, se(mu), h2g, rf, h2v/h2g, h2v, supp(v)/M: relative 1e-6.  The empirical p-value is a
# count over sign flips drawn from --seed: it must be equal (relative 1e-9).
checks['gwresults'] = E.compare_tables(ref, sub, ['pheno', 'annot'], rtol=1e-6, atol=1e-12, ignore=('p',))
checks['gwresults p'] = E.compare_tables(ref[['pheno', 'annot', 'p']], sub[['pheno', 'annot', 'p']] if 'p' in sub else sub,
                                         ['pheno', 'annot'], rtol=1e-9, atol=0.0)
if len(ref) and len(sub) == len(ref):
    m = ref.merge(sub, on=['pheno', 'annot'], suffixes=('_ref', '_sub'))
    if len(m) > 2:
        checks['gwresults']['z_correlation'] = float(np.corrcoef(m.z_ref, m.z_sub)[0, 1])
        checks['gwresults']['z_max_abs_diff'] = float((m.z_ref - m.z_sub).abs().max())

acc = None
tp = os.path.join(a.task_dir, 'truth', a.set, 'sim.truth.tsv')
if os.path.exists(tp) and len(sub):
    tr = pd.read_csv(tp, sep='\t')
    true = {('sim.%d' % t, d + '.R') for t, d in zip(tr.trait, tr.directional_annot) if d != 'none'}
    s = sub.copy()
    s['true'] = [(p, an) in true for p, an in zip(s.pheno, s.annot)]
    nul, alt = s[~s.true], s[s.true]
    acc = dict(pairs_null=int(len(nul)), pairs_true=int(len(alt)), pairs_missing=int(len(traits) * 20 - len(s)),
               fpr_0p05=float((nul.p < 0.05).mean()), fpr_0p01=float((nul.p < 0.01).mean()),
               null_z_mean=float(nul.z.mean()), null_z_sd=float(nul.z.std(ddof=1)),
               power_0p05=float((alt.p < 0.05).mean()) if len(alt) else None,
               power_0p01=float((alt.p < 0.01).mean()) if len(alt) else None,
               power_bonferroni=float((alt.p < 0.05 / max(len(s), 1)).mean()) if len(alt) else None,
               true_z_mean=float(alt.z.mean()) if len(alt) else None,
               true_sign_correct=float((alt.z > 0).mean()) if len(alt) else None)
    acc['headline'] = {'fpr_0.05': acc['fpr_0p05'], 'power_0.05': acc['power_0p05'], 'power_0.01': acc['power_0p01'],
                       'null_z_sd': acc['null_z_sd']}
E.finish(a, equivalence=E.merge_checks(checks), accuracy=acc, steps=lambda label: label.split('.')[0],
         notes='False-positive rate over the annotation-trait pairs without a simulated directional effect ('
               'not independent: the annotations are shared between traits).')
