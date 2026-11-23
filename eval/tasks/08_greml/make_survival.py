#!/usr/bin/env python3
"""Stage one group of survival traits for the survival sets of task 08.

  make_survival.py controlled --n 3000 --m 300 --traits 6 --tau 0.8 --shape 1.3 --cens-q 0.7 --seed 1 \\
                              --data DIR --truth TRUTH.tsv --group NAME
      Outcomes generated exactly from the model that is fitted.  Genotypes: M independent SNPs,
      allele frequency uniform on 0.05-0.5, standardised; GRM G = Z Z'/M.  Genetic values
      g = Z b with b ~ N(0, tau / M) for every SNP, so g ~ N(0, tau G).  Two covariates
      (a standard normal one, effect 0.3; a 0/1 one, effect -0.2).  Event time T with hazard
      shape * t^(shape-1) * exp(covariates + g) (Weibull baseline), i.e.
      T = (-log U / exp(covariates + g))^(1/shape).  Censoring time C uniform on
      (0, 2 x the cens-q quantile of T), independent of everything.  Observed: min(T, C) and
      the indicator T <= C.

  make_survival.py cohort --prefix SIM --data DIR --truth TRUTH.tsv --group NAME
      Takes the survival traits that the suite's cohort simulator (greml/sim/simulate_cohort.py)
      writes next to its quantitative traits: genotypes are mosaics of 1000 Genomes Europeans
      (real LD, an ancestry cline), SNP effects are sparse, frequency dependent and enriched in
      "functional" blocks; log-hazard = half the covariate effects of the quantitative trait
      (sex, age, age^2, 5 PCs) + genetic value x sqrt(c), c uniform on 0.5-2; Weibull shape
      uniform on 0.8-2; censoring uniform on (0, 2 x a quantile of T drawn uniformly on 0.4-0.95).

Writes to DIR:  phen.csv (IID, t1.., e1..), covar.csv (IID, intercept, covariates), traits.txt,
fixed.tsv and events/<trait>.tsv (the same data in the layout the published tool reads), and for
`controlled` the GRM all.grm.bin / all.grm.iid (MPH format).  Appends to TRUTH.tsv one row per
trait: group, trait, tau_true (realised variance of the genetic part of the log-hazard), event
rate, n, number of SNPs.
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('kind', choices=['controlled', 'cohort'])
ap.add_argument('--n', type=int, default=3000)
ap.add_argument('--m', type=int, default=300)
ap.add_argument('--traits', type=int, default=6)
ap.add_argument('--tau', type=float, default=0.8)
ap.add_argument('--shape', type=float, default=1.3)
ap.add_argument('--cens-q', type=float, default=0.7)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--prefix', default=None)
ap.add_argument('--data', required=True)
ap.add_argument('--truth', required=True)
ap.add_argument('--group', required=True)
a = ap.parse_args()
os.makedirs(os.path.join(a.data, 'events'), exist_ok=True)

if a.kind == 'controlled':
    rng = np.random.default_rng(a.seed)
    n, M, T = a.n, a.m, a.traits
    G = np.zeros((n, n), dtype=np.float32)
    g = np.zeros((n, T))
    for j0 in range(0, M, 2000):
        m = min(M, j0 + 2000) - j0
        f = rng.uniform(0.05, 0.5, m).astype(np.float32)
        Z = (rng.random((n, m), dtype=np.float32) < f).astype(np.float32)
        Z += (rng.random((n, m), dtype=np.float32) < f)
        Z -= Z.mean(axis=0)
        Z /= Z.std(axis=0)
        G += Z @ Z.T
        g += Z @ rng.normal(0, np.sqrt(a.tau / M), (m, T)).astype(np.float32)
    ids = ['id%06d' % i for i in range(n)]
    with open(os.path.join(a.data, 'all.grm.bin'), 'wb') as o:      # MPH: n, sum of SNP weights, lower triangle by column
        np.array([n], dtype=np.int32).tofile(o)
        np.array([M], dtype=np.float32).tofile(o)
        for i in range(n):
            G[i:, i].tofile(o)
    open(os.path.join(a.data, 'all.grm.iid'), 'w').write('\n'.join(ids) + '\n')
    del G
    c1, c2 = rng.normal(size=n), rng.integers(0, 2, n).astype(float)
    cov = pd.DataFrame({'IID': ids, 'intercept': 1.0, 'c1': c1, 'c2': c2})
    fixed = 0.3 * c1 - 0.2 * c2
    ph, rows = {'IID': ids}, []
    for t in range(T):
        tt = (-np.log(rng.random(n)) / np.exp(fixed + g[:, t])) ** (1.0 / a.shape)
        cens = rng.uniform(0, np.quantile(tt, a.cens_q) * 2, n)
        ph['t%d' % (t + 1)] = np.minimum(tt, cens)
        ph['e%d' % (t + 1)] = (tt <= cens).astype(int)
        rows.append(dict(group=a.group, trait='t%d' % (t + 1), tau_true=float(np.var(g[:, t])),
                         event_rate=float(np.mean(tt <= cens)), n=n, n_snps=M, design='controlled',
                         weibull_shape=a.shape))
    ph = pd.DataFrame(ph)
else:
    full = pd.read_csv(a.prefix + '.phen.csv', dtype={'IID': str})
    tr = pd.read_csv(a.prefix + '.truth.tsv', sep='\t')
    T = len(tr)
    ph = full[['IID'] + ['t%d' % (t + 1) for t in range(T)] + ['e%d' % (t + 1) for t in range(T)]]
    cov = pd.read_csv(a.prefix + '.covar.csv', dtype={'IID': str})
    m = sum(1 for _ in open(a.prefix + '.snp_info.csv')) - 1
    rows = [dict(group=a.group, trait='t%d' % r.trait, tau_true=float(r.frailty_var), event_rate=float(r.event_rate),
                 n=len(ph), n_snps=m, design='cohort', weibull_shape=float(r.weibull_shape)) for r in tr.itertuples()]

traits = [r['trait'] for r in rows]
ph.to_csv(os.path.join(a.data, 'phen.csv'), index=False)
cov.to_csv(os.path.join(a.data, 'covar.csv'), index=False)
open(os.path.join(a.data, 'traits.txt'), 'w').write('\n'.join(traits) + '\n')
cov.drop(columns=['intercept']).to_csv(os.path.join(a.data, 'fixed.tsv'), sep='\t', index=False)
for t in traits:
    pd.DataFrame({'IID': ph.IID, 'start': 0, 'stop': ph[t], 'event': ph['e' + t[1:]]}).to_csv(
        os.path.join(a.data, 'events', t + '.tsv'), sep='\t', index=False)
tab = pd.DataFrame(rows)
tab.to_csv(a.truth, sep='\t', index=False, mode='a', header=not os.path.exists(a.truth), float_format='%.6g')
print(tab.to_string(index=False))
