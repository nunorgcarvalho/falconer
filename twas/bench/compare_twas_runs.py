#!/usr/bin/env python3
"""Compare the TWAS results obtained from two weight panels of the same reference study
(e.g. FUSION-exact weights vs the unified engine) over several traits.

usage: compare_twas_runs.py "A/t{trait}.{chr}.dat" "B/t{trait}.{chr}.dat" --traits 1-20 [--truth gwas.truth.tsv]

Reports per pair of runs: genes tested in both, correlation and differences of TWAS.Z,
agreement of the model chosen by cross-validation, genes significant after Bonferroni
correction in A / B / both, and (with --truth: columns trait, gene) how many of the truly
causal genes of the simulated traits each run finds.
"""
import argparse
import glob

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('a')
ap.add_argument('b')
ap.add_argument('--traits', default='1-20')
ap.add_argument('--truth', default=None)
a = ap.parse_args()
lo, hi = (a.traits.split('-') + [a.traits])[:2]
traits = range(int(lo), int(hi) + 1)


def load(pat):
    out = []
    for t in traits:
        for f in glob.glob(pat.replace('{trait}', str(t)).replace('{chr}', '*')):
            d = pd.read_csv(f, sep='\t', dtype=str)
            d['trait'] = t
            for c in ('TWAS.Z', 'TWAS.P'):
                d[c] = pd.to_numeric(d[c].str.strip(), errors='coerce')
            out.append(d[['trait', 'ID', 'MODEL', 'TWAS.Z', 'TWAS.P']])
    return pd.concat(out).dropna(subset=['TWAS.Z'])


A, B = load(a.a), load(a.b)
m = A.merge(B, on=['trait', 'ID'], suffixes=('.a', '.b'))
print('gene-trait tests: A %d, B %d, in both %d' % (len(A), len(B), len(m)))
za, zb = m['TWAS.Z.a'].values, m['TWAS.Z.b'].values
print('TWAS.Z: correlation %.5f; |difference| median %.3f, 95th pct %.3f, max %.3f; same model chosen in %.1f%%' % (
    np.corrcoef(za, zb)[0, 1], np.median(np.abs(za - zb)), np.percentile(np.abs(za - zb), 95), np.abs(za - zb).max(),
    100.0 * (m['MODEL.a'] == m['MODEL.b']).mean()))
same = m['MODEL.a'] == m['MODEL.b']
print('  where the same model is chosen: correlation %.5f, median |difference| %.3f' % (
    np.corrcoef(za[same], zb[same])[0, 1], np.median(np.abs(za - zb)[same])))
thr_a = 0.05 / max(len(A) / len(list(traits)), 1)
thr_b = 0.05 / max(len(B) / len(list(traits)), 1)
sa, sb = m['TWAS.P.a'] < thr_a, m['TWAS.P.b'] < thr_b
print('significant (Bonferroni per trait): A %d, B %d, both %d' % ((A['TWAS.P'] < thr_a).sum(), (B['TWAS.P'] < thr_b).sum(), (sa & sb).sum()))
if a.truth:
    tr = pd.read_csv(a.truth, sep='\t')
    tr = tr[tr.trait.isin(list(traits))]
    key = set(zip(tr.trait, tr.gene))
    for name, D, thr in (('A', A, thr_a), ('B', B, thr_b)):
        k = [(t, g) in key for t, g in zip(D.trait, D.ID)]
        d = D[np.array(k)]
        print('%s: causal gene-trait pairs %d, tested %d, significant %d; mean chi2 at causal genes %.2f; '
              'non-causal significant %d' % (name, len(key), len(d), (d['TWAS.P'] < thr).sum(), (d['TWAS.Z'] ** 2).mean(),
                                             ((D['TWAS.P'] < thr) & ~np.array(k)).sum()))
