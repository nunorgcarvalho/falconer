#!/usr/bin/env python3
r"""The kinship tilt at rare SNPs (TM-5 follow-up): calibration and R^2 of the parental sum by
MAF bin, for the tilt's variance floor `maf_floor` (0: the plain Gaussian message) and for no
tilt.

The pedigree is the tilt test's (`tests/api/test_transmission_tilt.py`, `SIM`) with one or two
genotyped children: a latent couple, the mother's traced sister, the mother's and the father's
first cousins and their children (tier 3).  Single locus, the window pairs' true IBD codes,
the true pedigree's kinship conditioned on the traced people, kappa 1.  The minor allele
frequency is log-uniform on [5e-4, 0.5].  Reported per bin: the squared error over the mean
posterior variance (1 if calibrated) and 1 - MSE / Var, both on the standardized scale.
Simulated data only; aggregates only.

    python3 fam_impute/bench/tm4b_tilt_rare.py --reps 40 --snps 5000 --out tilt_rare.json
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

BINS = ((0, 1e-3), (1e-3, 1e-2), (1e-2, 5e-2), (5e-2, 0.5), (1e-2, 0.5), (0, 0.5))


def _load():
    path = os.path.join(ROOT, 'tests', 'api', 'test_transmission_tilt.py')
    spec = importlib.util.spec_from_file_location('tm4b_tests', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def simulate(t, n_kids, reps, b, floors, seed):
    from falconer.fam_impute.transmission import (kinship_tilt, TiltInput, tier3_relatives,
                                                  read_configs)
    mo, fa, typed, (M, F) = t.SIM
    typed = list(typed)
    if n_kids == 1:
        typed[23] = 0
    fam = t.graph(mo, fa, typed)
    c = t._couple_index(fam, M, F)
    rng = np.random.default_rng(seed)
    out = {}
    for _ in range(reps):
        maf = np.exp(rng.uniform(np.log(5e-4), np.log(0.5), b))
        p = np.where(rng.random(b) < 0.5, maf, 1 - maf)
        lab, vals, p = t.gene_drop(mo, fa, b, rng, p=p)
        g = vals.sum(2)
        cp, nodes, ids_obs, keys, W = t.window_readout_inputs(fam, c, lab, g, 'all')
        G = np.stack([g[int(x)] for x in ids_obs])
        rel = tier3_relatives(fam, c, nodes)
        inp = TiltInput.from_kinship(fam.kinship, M, F, rel, traced=[int(x) for x in ids_obs])
        sd = np.sqrt(2 * p * (1 - p))
        out.setdefault('maf', []).append(np.minimum(p, 1 - p))
        out.setdefault('S', []).append((g[M] + g[F] - 4 * p) / sd)
        for name in ['none'] + ['%g' % x for x in floors]:
            lf = None
            if name != 'none':
                tl = kinship_tilt(inp, kappa=1.0, maf_floor=float(name))
                lf = tl.log_factor(g[[int(x) for x in tl.cond]], p)
            r = read_configs(keys, W, ids_obs, G, p, error=0.0, couple=(str(M), str(F)),
                             parent_tilt=lf)
            out.setdefault(name + ':S', []).append((r.par_sum - 4 * p) / sd)
            out.setdefault(name + ':vS', []).append(r.par_var / sd ** 2)
    return {k: np.concatenate(v) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--reps', type=int, default=40)
    ap.add_argument('--snps', type=int, default=5000)
    ap.add_argument('--floors', default='0,0.02,0.05,0.1')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    t = _load()
    floors = [float(x) for x in a.floors.split(',')]
    res = {}
    for nk in (1, 2):
        d = simulate(t, nk, a.reps, a.snps, floors, a.seed)
        print('== %d genotyped child(ren)' % nk)
        for name in ['none'] + ['%g' % x for x in floors]:
            for lo, hi in BINS:
                s = (d['maf'] > lo) & (d['maf'] <= hi)
                e2 = (d[name + ':S'][s] - d['S'][s]) ** 2
                row = dict(n=int(s.sum()), mse=float(e2.mean()),
                           post_var=float(d[name + ':vS'][s].mean()),
                           r2=float(1 - e2.mean() / d['S'][s].var()))
                row['ratio'] = row['mse'] / row['post_var']
                res['%d|%s|%g-%g' % (nk, name, lo, hi)] = row
                print('  floor %-5s MAF %-12s n %7d  mse/var %8.3f  R2 %.4f'
                      % (name, '%g-%g' % (lo, hi), row['n'], row['ratio'], row['r2']))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump(res, fh, indent=1)


if __name__ == '__main__':
    main()
