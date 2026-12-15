#!/usr/bin/env python3
r"""The kinship tilt of stage C (TM-4b; design `descent_design.md` 11.6): the check of 11.6 and
calibration, by relative class, for kappa 0.7 (snipar_rel's) and 1.0, at a size where the
sampling error is small.

The pedigree is the test's (`tests/api/test_transmission_tilt.py`, `SIM`): a latent couple with
two genotyped children, the mother's genotyped sister (traced, in the window), the mother's and
the father's first cousins and their children (tier 3: degree 4 and 5 from the children), and an
unrelated genotyped person.  Independent SNPs are dropped down it; the readout uses the
single-locus weights with every window pair's true IBD code (perfect tracing at one locus), and
the tilt the true pedigree's kinship (the point-mass posterior), conditioned on the traced
people ('traced') or not ('independent': the relatives taken as independent of the window given
the parents).

Reported per relative class and target (mother, father, parental sum, all standardized per SNP):
the pooled slope ratio sum_r slope(imputed on g_r) / sum_r slope(truth on g_r) over the class's
relatives (only the relative-target pairs with a nonzero expected covariance: the mother's side
for the mother, the father's for the father, both for the sum), and per setting the calibration
(slope of truth on imputed, mean squared error against mean posterior variance) and the share of
the mother's and the sum's variance explained (1 - MSE / Var).  For the unrelated person the true
slope is zero and the ratio is noise: read its slope sums in the JSON.
Simulated data only; aggregates only.

    python3 fam_impute/bench/tm4b_tilt.py --reps 40 --snps 5000 --out tm4b.json
"""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402


def _load():
    path = os.path.join(ROOT, 'tests', 'api', 'test_transmission_tilt.py')
    spec = importlib.util.spec_from_file_location('tm4b_tests', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--reps', type=int, default=40)
    ap.add_argument('--snps', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    t = _load()
    kappas = (0.7, 1.0)
    settings = ['none'] + list(kappas)
    res = {}
    for mode, tk in (('traced', True), ('independent', False)):
        d = t.simulate(reps=a.reps, b=a.snps, kappas=kappas, seed=a.seed, traced_kinship=tk)
        n = d['M'].size
        r = {'n_snps': int(n), 'slope_se_approx': float(1.0 / np.sqrt(n)),
             'regression': t.pooled(d, settings), 'calibration': {}, 'r2': {}}
        for s in settings:
            r['calibration'][str(s)] = t.calibration(d, s)
            r['r2'][str(s)] = {tgt: float(1.0 - ((d[tgt] - d['%s:%s' % (s, tgt)]) ** 2).mean()
                                          / d[tgt].var()) for tgt in ('M', 'S')}
        res[mode] = r
        print('== %s (n = %d SNP-replicates, slope SE about %.4f)' % (mode, n, 1 / np.sqrt(n)))
        for cls, rows in r['regression'].items():
            for tgt, row in rows.items():
                print('  %-10s %s  true %.4f  ratio none %.3f  k0.7 %.3f  k1.0 %.3f' % (
                    cls, tgt, row['true_slope_sum'], row['none'], row['0.7'], row['1.0']))
        for s in settings:
            c = r['calibration'][str(s)]
            print('  calib %-5s M slope %.4f mse/var %.4f | S slope %.4f mse/var %.4f | '
                  'R2 M %.4f S %.4f' % (s, c['M']['slope'], c['M']['mse'] / c['M']['post_var'],
                                        c['S']['slope'], c['S']['mse'] / c['S']['post_var'],
                                        r['r2'][str(s)]['M'], r['r2'][str(s)]['S']))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(res, fh, indent=1)


if __name__ == '__main__':
    main()
