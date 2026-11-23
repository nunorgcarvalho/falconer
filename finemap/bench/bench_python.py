#!/usr/bin/env python3
"""Time the Python front end (falconer.susie) on the loci written by export_loci.R, and
compare its PIPs with the R reference stored there.

usage: bench_python.py DIR [--threads 1] [--out FILE.tsv]
Prints a table per number of variants: seconds per fit of susieR and the R package falconer
(from DIR/r_timings.tsv, same job) and of the Python front end, one trait at a time and with
all traits of a locus in one call.
"""
import argparse
import glob
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from falconer import susie as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('dir')
ap.add_argument('--threads', type=int, default=1)
ap.add_argument('--out', default=None)
a = ap.parse_args()
warnings.simplefilter('ignore')
rows = []
for meta in sorted(glob.glob(os.path.join(a.dir, '*.meta.txt'))):
    stem = meta[:-len('.meta.txt')]
    lines = open(meta).read().split('\n')
    n, p, T = [int(x) for x in lines[0].split()]
    N = np.array(lines[1].split(), dtype=float)
    X = np.asfortranarray(np.fromfile(stem + '.X.bin').reshape(p, n).T)
    Z = np.fromfile(stem + '.Z.bin').reshape(T, p).T.copy()
    Y = np.fromfile(stem + '.Y.bin').reshape(T, n).T.copy()
    ref = np.fromfile(stem + '.pip.bin').reshape(T, p).T
    Xs = X - X.mean(0)
    css = np.einsum('ij,ij->j', Xs, Xs)
    Xs *= np.where(css > 0, 1 / np.sqrt(np.where(css > 0, css, 1)), 0)
    R = Xs.T.dot(Xs)
    np.fill_diagonal(R, 1.0)
    del Xs
    name = os.path.basename(stem)
    for t in range(T):
        t0 = time.perf_counter()
        f = S.susie_rss(Z[:, t], R, n=N[t], L=10, nthreads=a.threads)
        t1 = time.perf_counter()
        S.susie_rss(Z[:, t], X=X, n=N[t], L=10, nthreads=a.threads)
        t2 = time.perf_counter()
        S.susie(X, Y[:, t], L=10, nthreads=a.threads)
        t3 = time.perf_counter()
        rows.append(dict(locus=name, p=p, n=n, trait=t + 1, t_py_rss=t1 - t0, t_py_factor=t2 - t1, t_py_indiv=t3 - t2,
                         niter_py=f.niter, ncs_py=len(f.sets), max_pip_diff=float(np.abs(f.pip - ref[:, t]).max())))
    t0 = time.perf_counter()
    fb = S.susie_rss(Z, R, n=N, L=10, nthreads=a.threads)
    tb = (time.perf_counter() - t0) / T
    for k in range(T):
        rows[-T + k]['t_py_batch'] = tb
        rows[-T + k]['batch_vs_single'] = float(np.abs(fb[k].pip - ref[:, k]).max())
tab = pd.DataFrame(rows)
rt = os.path.join(a.dir, 'r_timings.tsv')
if os.path.exists(rt):
    tab = tab.merge(pd.read_csv(rt, sep='\t'), on=['locus', 'p', 'n', 'trait'], how='left')
if a.out:
    tab.to_csv(a.out, sep='\t', index=False)
cols = [c for c in ('t_susieR', 't_falconer_rss', 't_py_rss', 't_falconer_batch', 't_py_batch', 't_falconer_factor', 't_py_factor',
                    't_falconer_indiv', 't_py_indiv') if c in tab.columns]
print('threads = %d; seconds per fit (mean)' % a.threads)
print('| p | fits | ' + ' | '.join(c[2:] for c in cols) + ' | same #iter | same #CS | max PIP diff |')
print('|---' * (len(cols) + 5) + '|')
for p, g in tab.groupby('p'):
    it = '%d / %d' % ((g.niter_py == g.niter).sum(), len(g)) if 'niter' in g else 'NA'
    cs = '%d / %d' % ((g.ncs_py == g.ncs).sum(), len(g)) if 'ncs' in g else 'NA'
    print('| %d | %d | ' % (p, len(g)) + ' | '.join('%.3f' % g[c].mean() for c in cols) +
          ' | %s | %s | %.1e |' % (it, cs, max(g.max_pip_diff.max(), g.batch_vs_single.max())))
