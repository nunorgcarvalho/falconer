#!/usr/bin/env python3
"""
Case-control ascertainment: simulate a population (independent SNPs, liability-threshold
disease of prevalence K, one covariate), draw a case-control sample with all cases and as
many random controls, and estimate the liability-scale heritability with

    reml      --binary probit --prevalence K        (REML on the marginal working response,
                                                      sampling ratio in the marginal model)
    reml0     --binary probit                        (the same, ignoring ascertainment)
    lee       linear REML on 0/1 + --prevalence K    (Lee et al. 2011 transformation)
    pql       --binary probit --estimator pql        (GMMAT-type; ignores ascertainment)
    start     the pair-moment starting value of `reml` (a PCGC-type moment estimate,
              read from the log; not a REML estimate)

usage: case_control.py --npop 200000 --m 16000 --prev 0.02 --h2 0.25,0.5 --reps 10 \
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


def fit(work, label, extra, threads):
    out = os.path.join(work, label)
    cmd = [sys.executable, os.path.join(ROOT, 'fastgreml.py'), '--reml', '--grm_list', os.path.join(work, 'list.txt'),
           '--phenotype_file', os.path.join(work, 'phen.csv'), '--trait', 'y',
           '--covariate_file', os.path.join(work, 'covar.csv'), '--covariate_names', 'all',
           '--num_threads', str(threads), '--output_file', out] + extra
    t0 = time.time()
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    open(out + '.log', 'w').write(r.stdout)
    if r.returncode != 0:
        print(r.stdout[-3000:], file=sys.stderr)
        raise SystemExit('FAILED: ' + label)
    if os.path.exists(out + '.liab.csv') and '--binary' not in extra:
        d = pd.read_csv(out + '.liab.csv')
        d = d[d.vc_name == 'total'].iloc[0]
        return d.h2_liability, d.se, time.time() - t0
    vc = pd.read_csv(out + '.glmm.vc.csv')
    return vc.tau.iloc[-1], vc.se.iloc[-1], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npop', type=int, default=200000)
    ap.add_argument('--m', type=int, default=16000)
    ap.add_argument('--prev', type=float, default=0.02)
    ap.add_argument('--h2', default='0.25,0.5')
    ap.add_argument('--reps', type=int, default=10)
    ap.add_argument('--pql-reps', type=int, default=3)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.work, exist_ok=True)
    N, M = a.npop, a.m
    h2s = [float(x) for x in a.h2.split(',')]
    T = len(h2s) * a.reps
    t0 = time.time()
    geno = np.empty((N, M), dtype=np.int8)
    g = np.zeros((N, T), dtype=np.float32)
    for j0 in range(0, M, 1000):
        m = min(M, j0 + 1000) - j0
        f = rng.uniform(0.05, 0.5, m).astype(np.float32)
        Z = (rng.random((N, m), dtype=np.float32) < f).astype(np.int8)
        Z += (rng.random((N, m), dtype=np.float32) < f)
        geno[:, j0:j0 + m] = Z
        Zs = Z.astype(np.float32)
        Zs -= Zs.mean(axis=0)
        Zs /= Zs.std(axis=0)
        g += Zs @ rng.normal(0, np.sqrt(1.0 / M), (m, T)).astype(np.float32)
    print('population of %d x %d SNPs simulated in %.0f s' % (N, M, time.time() - t0), flush=True)
    c1 = rng.normal(size=N)
    rows = []
    for t in range(T):
        h2 = h2s[t // a.reps]
        tau = h2 / (1 - h2)                                  # liability = 0.3 c1 + g + N(0, 1)
        gt = g[:, t].astype(np.float64)
        gt *= np.sqrt(tau / gt.var())
        liab = 0.3 * c1 + gt + rng.normal(size=N)
        y = liab > np.quantile(liab, 1 - a.prev)
        cases = np.nonzero(y)[0]
        controls = rng.choice(np.nonzero(~y)[0], len(cases), replace=False)
        idx = np.sort(np.concatenate([cases, controls]))
        n = len(idx)
        Z = geno[idx].astype(np.float32)
        Z -= Z.mean(axis=0)
        Z /= Z.std(axis=0)                                   # standardised within the sample
        G = Z @ Z.T
        ids = ['id%06d' % i for i in idx]
        with open(os.path.join(a.work, 'all.grm.bin'), 'wb') as o:
            np.array([n], dtype=np.int32).tofile(o)
            np.array([M], dtype=np.float32).tofile(o)
            for i in range(n):
                G[i:, i].tofile(o)
        del G, Z
        open(os.path.join(a.work, 'all.grm.iid'), 'w').write('\n'.join(ids) + '\n')
        open(os.path.join(a.work, 'list.txt'), 'w').write('%s 1\n' % os.path.join(a.work, 'all'))
        pd.DataFrame({'IID': ids, 'y': y[idx].astype(int)}).to_csv(os.path.join(a.work, 'phen.csv'), index=False)
        pd.DataFrame({'IID': ids, 'intercept': 1.0, 'c1': c1[idx]}).to_csv(os.path.join(a.work, 'covar.csv'), index=False)
        K = str(a.prev)
        fits = [('reml', ['--binary', 'probit', '--prevalence', K]),
                ('reml0', ['--binary', 'probit']),
                ('lee', ['--prevalence', K, '--solver', 'direct'])]
        if t % a.reps < a.pql_reps:
            fits.append(('pql', ['--binary', 'probit', '--estimator', 'pql']))
        for name, extra in fits:
            est, se, sec = fit(a.work, name, extra, a.threads)
            rows.append(dict(h2_true=h2, rep=t % a.reps + 1, n=n, M=M, prevalence=a.prev, method=name,
                             h2=est, se=se, seconds=sec))
            if name == 'reml':                       # its moment starting value, from the log
                ln = [x for x in open(os.path.join(a.work, 'reml.log')) if x.startswith('Initial VC values (pair moments)')][0]
                t0_ = float(ln.split(':')[1].split()[0])
                rows.append(dict(h2_true=h2, rep=t % a.reps + 1, n=n, M=M, prevalence=a.prev, method='start',
                                 h2=t0_ / (1 + t0_), se=float('nan'), seconds=float('nan')))
        print('h2 %.2f rep %d (n = %d): ' % (h2, t % a.reps + 1, n) +
              '  '.join('%s %.3f' % (r['method'], r['h2']) for r in rows[-len(fits) - 1:]), flush=True)
        pd.DataFrame(rows).to_csv(a.out, sep='\t', index=False, float_format='%.6g')
    d = pd.DataFrame(rows)
    s = d.groupby(['h2_true', 'method'], sort=False).agg(reps=('h2', 'size'), h2_mean=('h2', 'mean'), h2_sd=('h2', 'std'),
                                                         se_mean=('se', 'mean'), sec=('seconds', 'mean')).reset_index()
    s['h2_sem'] = s.h2_sd / np.sqrt(s.reps)
    s.to_csv(a.out.replace('.tsv', '') + '.summary.tsv', sep='\t', index=False, float_format='%.4g')
    print(s.to_string(index=False, float_format=lambda v: '%.4g' % v))


if __name__ == '__main__':
    main()
