#!/usr/bin/env python3
"""
Does the n / M dependence of the bias also hold for Laplace-approximation software?
Simulate Cox frailty data as in bias_vs_nm.py for a small n and two values of M, and fit
each trait with fastgreml (REML on the marginal working response, and PQL) and with COXMM.

usage: coxmm_vs_nm.py --n 3000 --m 300,30000 --reps 3 --threads 16 --work DIR --out results.tsv \
           --coxmm /path/COXMM/coxmm.py --coxmm-python /path/venv/bin/python
"""
import argparse
import os
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bias_vs_nm as B  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=3000)
ap.add_argument('--m', default='300,30000')
ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--threads', type=int, default=16)
ap.add_argument('--work', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--coxmm', required=True)
ap.add_argument('--coxmm-python', default=sys.executable)
a = ap.parse_args()
rows = []
for M in [int(x) for x in a.m.split(',')]:
    work = os.path.join(a.work, 'n%d_m%d' % (a.n, M))
    os.makedirs(work, exist_ok=True)
    truth, meff = B.simulate(a.n, M, a.reps, 0.2, 7 + M, work)
    tr = list(truth.trait[truth.model == 'cox'])
    ev = ['--cox_event', ','.join('e' + t[1:] for t in tr)]
    est = {'reml': B.run(work, 'cox.reml', tr, ev + ['--estimator', 'reml'], a.threads),
           'pql': B.run(work, 'cox.pql', tr, ev + ['--estimator', 'pql'], a.threads)}
    subprocess.run([sys.executable, os.path.join(HERE, 'mph2gcta.py'), os.path.join(work, 'all'),
                    os.path.join(work, 'gcta')], check=True)
    ph = pd.read_csv(os.path.join(work, 'phen.csv'))
    cv = pd.read_csv(os.path.join(work, 'covar.csv'))
    cv[['IID', 'c1', 'c2']].to_csv(os.path.join(work, 'fixed.tsv'), sep='\t', index=False)
    for i, t in enumerate(tr):
        e = 'e' + t[1:]
        pd.DataFrame({'IID': ph.IID, 'start': 0, 'stop': ph[t], 'event': ph[e]}).to_csv(
            os.path.join(work, t + '.events.tsv'), sep='\t', index=False)
        t0 = time.time()
        r = subprocess.run([a.coxmm_python, a.coxmm, '-e', os.path.join(work, t + '.events.tsv'), '-g',
                            os.path.join(work, 'gcta'), '-f', os.path.join(work, 'fixed.tsv'), '-s', 'IID',
                            '-o', os.path.join(work, t + '.coxmm.txt')], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True)
        open(os.path.join(work, t + '.coxmm.log'), 'w').write(r.stdout)
        cm = pd.read_csv(os.path.join(work, t + '.coxmm.txt'), sep=r'\s+')
        tt = float(truth.tau_true[truth.trait == t].iloc[0])
        rows.append(dict(n=a.n, M=M, trait=t, tau_true=tt, reml=est['reml'][i][1], reml_se=est['reml'][i][2],
                         pql=est['pql'][i][1], coxmm=float(cm.sigma2g.iloc[0]), coxmm_seconds=time.time() - t0,
                         reml_seconds=est['reml'][i][5], pql_seconds=est['pql'][i][5]))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(a.out, sep='\t', index=False, float_format='%.5g')
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: '%.4g' % v))
