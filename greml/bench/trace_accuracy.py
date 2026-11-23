#!/usr/bin/env python3
"""Monte-Carlo error of the stochastic trace estimates used by the PCG solver, measured
against the exact traces of the direct solver at the same parameter value.

usage: trace_accuracy.py GRM_LIST PHEN.csv TRAIT[,TRAIT2] [COVAR.csv] [--probes 100] [--seeds 5]

Reports, per parameter, error / (score standard deviation) for plain Hutchinson and for
the control-variate estimator, i.e. the Monte-Carlo error of the REML estimate in units
of its standard error.
"""
import argparse
import os
import sys

import numpy as np
from scipy.linalg import qr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fastgreml import inout  # noqa: E402
from fastgreml.grm import GRMSet, read_ids  # noqa: E402
from fastgreml.reml import Model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('grm_list')
ap.add_argument('phen')
ap.add_argument('trait')
ap.add_argument('covar', nargs='?', default='')
ap.add_argument('--probes', type=int, default=100)
ap.add_argument('--seeds', type=int, default=5)
ap.add_argument('--threads', type=int, default=8)
a = ap.parse_args()
quiet = lambda *x, **k: None  # noqa: E731
names, _ = inout.read_grm_list(a.grm_list, '')
traits = a.trait.split(',')
phen = inout.read_table(a.phen)
covar = inout.read_table(a.covar or a.phen)
cn = list(covar.columns) if a.covar else []
ids, Y, R, X, cn = inout.build_design(read_ids(names[0])[0], phen, traits, [''] * len(traits), covar, cn)
X, cn = inout.independent_columns(X, cn, quiet)
Ys = (Y - Y.mean(0)) / (Y - Y.mean(0)).std(0)
Q = qr(X, mode='economic')[0]
grms = GRMSet(names, ids, nthreads=a.threads, log=quiet)
md = Model(grms, Ys, Q, rw=R, solver='direct', double=True, log=quiet, n_probes=4)
theta = md.he_init()
ev = md.evaluate(theta)
AI = md.average_information(ev)
sd = np.sqrt(np.diag(AI))            # score SD ~ sqrt(information)
print('n = %d, K = %d, traits = %d; exact traces at the Haseman-Elston estimate' % (md.n, md.K, md.T))
res = {'plain': [], 'cv': []}
for seed in range(a.seeds):
    mp = Model(grms, Ys, Q, rw=R, solver='pcg', log=quiet, n_probes=a.probes, seed=seed, cg_tol=1e-6)
    e = mp.evaluate(theta)
    res['cv'].append(0.5 * (e['tr'] - ev['tr']) / sd)
    res['plain'].append(0.5 * (mp.trace_plain * mp.dof / (theta @ mp.trace_plain) - ev['tr']) / sd)
    res.setdefault('raw', []).append(0.5 * (mp.trace_plain - ev['tr']) / sd)
for k in ('raw', 'plain', 'cv'):
    v = np.array(res[k])
    print('%-28s RMS error / SE over parameters and seeds: %.4f   (max |.| %.4f)' % (
        {'raw': 'Hutchinson', 'plain': 'Hutchinson + trace constraint', 'cv': '+ control variates'}[k],
        np.sqrt((v ** 2).mean()), np.abs(v).max()))
print('theory for plain Hutchinson with %d probes: <= %.4f' % (a.probes, 1 / np.sqrt(a.probes)))
