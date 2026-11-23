#!/usr/bin/env python3
"""
Why are PQL (and Laplace) estimates of the variance component biased for 0/1 and survival
outcomes, and is REML on the marginal working response (--estimator reml) free of that bias?

For a fixed number of individuals n, simulate GRMs from M independent SNPs for several M,
so that n / M -- the number of individuals per (effective) random effect -- goes from >> 1
to << 1, with outcomes generated exactly from the fitted model (g ~ N(0, tau G)):

    probit   liability = covariates + g + N(0, 1),         case if above the 1-prev quantile
    logit    liability = covariates + g + logistic,        the same
    cox      hazard = Weibull baseline x exp(covariates + g), uniform random censoring

and fit every trait with both estimators.  Output: one row per (M, model, trait, estimator).

usage: bias_vs_nm.py --n 10000 --m 1000,4000,16000,64000 --reps 20 --pql-reps 5 \
           --threads 16 --work DIR --out results.tsv
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAU = {'probit': 1.0, 'logit': 2.2, 'cox': 0.8}        # h2 = 0.50, 0.40, 0.33 on the underlying scale
RESID = {'probit': 1.0, 'logit': np.pi ** 2 / 3, 'cox': np.pi ** 2 / 6}


def simulate(n, M, reps, prev, seed, work):
    rng = np.random.default_rng(seed)
    kinds = ['probit', 'logit', 'cox']
    T = len(kinds) * reps
    G = np.zeros((n, n), dtype=np.float32)
    g = np.zeros((n, T))
    for j0 in range(0, M, 2000):
        m = min(M, j0 + 2000) - j0
        f = rng.uniform(0.05, 0.5, m)
        Z = (rng.random((n, m), dtype=np.float32) < f.astype(np.float32)).astype(np.float32)
        Z += (rng.random((n, m), dtype=np.float32) < f.astype(np.float32))
        Z -= Z.mean(axis=0)
        Z /= Z.std(axis=0)
        G += Z @ Z.T
        g += Z @ rng.normal(0, np.sqrt(1.0 / M), (m, T)).astype(np.float32)
    ids = ['id%06d' % i for i in range(n)]
    with open(os.path.join(work, 'all.grm.bin'), 'wb') as o:
        np.array([n], dtype=np.int32).tofile(o)
        np.array([M], dtype=np.float32).tofile(o)
        for i in range(n):                              # lower triangle, column by column
            G[i:, i].tofile(o)
    open(os.path.join(work, 'all.grm.iid'), 'w').write('\n'.join(ids) + '\n')
    open(os.path.join(work, 'list.txt'), 'w').write('%s 1\n' % os.path.join(work, 'all'))
    offdiag2 = (float(np.sum(G.astype(np.float64) ** 2)) - float(np.sum(np.diag(G).astype(np.float64) ** 2))) / M ** 2
    del G
    c1, c2 = rng.normal(size=n), rng.integers(0, 2, n).astype(float)
    cov = pd.DataFrame({'IID': ids, 'intercept': 1.0, 'c1': c1, 'c2': c2})
    fixed = 0.3 * c1 - 0.2 * c2
    ph, truth = {'IID': ids}, []
    for t in range(T):
        kind, r = kinds[t // reps], t % reps + 1
        gt = g[:, t] * np.sqrt(TAU[kind])
        if kind == 'cox':
            tt = (-np.log(rng.random(n)) / np.exp(fixed + gt)) ** (1 / 1.3)
            cens = rng.uniform(0, np.quantile(tt, 0.7) * 2, n)
            ph['t%d' % r], ph['e%d' % r] = np.minimum(tt, cens), (tt <= cens).astype(int)
            name = 't%d' % r
        else:
            lin = fixed + gt + (rng.normal(size=n) if kind == 'probit' else rng.logistic(size=n))
            name = '%s%d' % (kind[0], r)
            ph[name] = (lin > np.quantile(lin, 1 - prev)).astype(int)
        truth.append(dict(model=kind, trait=name, tau_true=float(np.var(gt))))
    pd.DataFrame(ph).to_csv(os.path.join(work, 'phen.csv'), index=False)
    cov.to_csv(os.path.join(work, 'covar.csv'), index=False)
    return pd.DataFrame(truth), n * n / offdiag2            # effective number of SNPs


def run(work, label, traits, extra, threads):
    out = os.path.join(work, label)
    cmd = [sys.executable, os.path.join(ROOT, 'fastgreml.py'), '--reml', '--grm_list', os.path.join(work, 'list.txt'),
           '--phenotype_file', os.path.join(work, 'phen.csv'), '--trait', ','.join(traits),
           '--covariate_file', os.path.join(work, 'covar.csv'), '--covariate_names', 'all',
           '--num_threads', str(threads), '--output_file', out] + extra
    t0 = time.time()
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    open(out + '.log', 'w').write(r.stdout)
    if r.returncode != 0:
        print(r.stdout[-3000:], file=sys.stderr)
        raise SystemExit('FAILED: ' + label)
    sec = (time.time() - t0) / len(traits)
    rows = []
    for t in traits:
        vc = pd.read_csv(out + ('.%s' % t if len(traits) > 1 else '') + '.glmm.vc.csv').set_index('vc_name')
        rows.append((t, vc.tau.iloc[0], vc.se.iloc[0], vc.tau.iloc[-1], vc.se.iloc[-1], sec))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--m', default='1000,4000,16000,64000')
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--pql-reps', type=int, default=5)
    ap.add_argument('--prevalence', type=float, default=0.2)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--models', default='probit,logit,cox', help='which of the simulated models to fit')
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    for M in [int(x) for x in a.m.split(',')]:
        work = os.path.join(a.work, 'n%d_m%d' % (a.n, M))
        os.makedirs(work, exist_ok=True)
        t0 = time.time()
        truth, meff = simulate(a.n, M, a.reps, a.prevalence, a.seed + M, work)
        print('n=%d M=%d: simulated in %.0f s (effective number of SNPs %.0f)' % (a.n, M, time.time() - t0, meff), flush=True)
        for kind in a.models.split(','):
            tr = list(truth.trait[truth.model == kind])
            for est, k in (('reml', a.reps), ('pql', a.pql_reps)):
                if k == 0:
                    continue
                if kind == 'cox':
                    extra = ['--cox_event', ','.join('e' + t[1:] for t in tr[:k])]
                else:
                    extra = ['--binary', kind, '--each_trait']
                res = run(work, '%s.%s' % (kind, est), tr[:k], extra + ['--estimator', est], a.threads)
                for t, tau, se, h2, h2se, sec in res:
                    tt = float(truth.tau_true[truth.trait == t].iloc[0])
                    rows.append(dict(n=a.n, M=M, M_eff=meff, model=kind, trait=t, estimator=est, tau_true=tt,
                                     tau=tau, se=se, h2_true=tt / (tt + RESID[kind]), h2=h2, h2_se=h2se, seconds=sec))
                print('  %s %s done' % (kind, est), flush=True)
                pd.DataFrame(rows).to_csv(a.out, sep='\t', index=False, float_format='%.6g')
    d = pd.DataFrame(rows)
    d['n_over_M'] = d.n / d.M
    s = d.groupby(['M', 'n_over_M', 'model', 'estimator'], sort=False).agg(
        reps=('tau', 'size'), tau_true=('tau_true', 'mean'), tau_mean=('tau', 'mean'), tau_sd=('tau', 'std'),
        se_mean=('se', 'mean'), h2_true=('h2_true', 'mean'), h2_mean=('h2', 'mean'), h2_sd=('h2', 'std'),
        h2_se_mean=('h2_se', 'mean'), sec=('seconds', 'mean')).reset_index()
    s['h2_sem'] = s.h2_sd / np.sqrt(s.reps)
    s.to_csv(a.out.replace('.tsv', '') + '.summary.tsv', sep='\t', index=False, float_format='%.4g')
    print(s.to_string(index=False, float_format=lambda v: '%.4g' % v))


if __name__ == '__main__':
    main()
