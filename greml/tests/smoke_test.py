#!/usr/bin/env python3
"""Self-contained check: simulate a small cohort, write MPH-format GRMs, and verify that
every solver and mode of fastgreml gives the same REML estimates.

    python3 tests/smoke_test.py [workdir]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
work = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='fastgreml_test_')
os.makedirs(work, exist_ok=True)
rng = np.random.default_rng(1)
n, m = 600, 1500
ids = ['id%04d' % i for i in range(n)]
gval = np.zeros((n, 3))
GRMS = []
for k in range(3):                                      # three GRMs from random genotypes
    f = rng.uniform(0.05, 0.5, m)
    X = rng.binomial(2, f, (n, m)).astype(np.float64)
    X = (X - X.mean(0)) / X.std(0)
    gval[:, k] = X @ rng.normal(0, np.sqrt(0.15 / m), m)
    G = (X @ X.T).astype(np.float32)
    GRMS.append(G.astype(np.float64) / m)
    with open(os.path.join(work, 'g%d.grm.bin' % k), 'wb') as o:
        np.array([n], dtype=np.int32).tofile(o)
        np.array([m], dtype=np.float32).tofile(o)       # normaliser: sum of SNP weights
        G[np.triu_indices(n)].tofile(o)                 # lower triangle, column by column
    open(os.path.join(work, 'g%d.grm.iid' % k), 'w').write('\n'.join(ids) + '\n')
cov = pd.DataFrame({'IID': ids, 'intercept': 1.0, 'age': rng.normal(size=n), 'sex': rng.integers(0, 2, n)})
g = gval.sum(1)
ph = pd.DataFrame({'IID': ids})
ph['y1'] = 3.0 * (g + 0.3 * cov.age + rng.normal(0, np.sqrt(0.55), n))
ph['y2'] = 0.5 * g + gval[:, 0] + rng.normal(0, 0.8, n)
ph['y3'] = gval[:, 1] + rng.normal(0, 0.9, n)
for c in ('y1', 'y2', 'y3'):                             # different individuals missing per trait
    ph.loc[rng.random(n) < 0.05, c] = np.nan
ph['b'] = (3.0 * g + 0.3 * cov.age + rng.normal(size=n) > 0.8).astype(int)
ph['t'] = rng.exponential(1.0 / np.exp(2.0 * g))
cens = rng.exponential(1.5, n)
ph['e'] = (ph.t <= cens).astype(int)
ph['t'] = np.minimum(ph.t, cens)
ph.to_csv(os.path.join(work, 'phen.csv'), index=False)
cov.to_csv(os.path.join(work, 'covar.csv'), index=False)
for name, ks in (('k3', (0, 1, 2)), ('k1', (0,))):
    open(os.path.join(work, name + '.txt'), 'w').write(''.join('%s 1\n' % os.path.join(work, 'g%d' % k) for k in ks))


def run(label, grm, trait, *extra):
    out = os.path.join(work, label)
    cmd = [sys.executable, os.path.join(ROOT, 'fastgreml.py'), '--reml', '--grm_list', os.path.join(work, grm + '.txt'),
           '--phenotype_file', os.path.join(work, 'phen.csv'), '--trait', trait, '--covariate_file',
           os.path.join(work, 'covar.csv'), '--covariate_names', 'all', '--num_threads', '4', '--output_file', out] + list(extra)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        raise SystemExit('FAILED: ' + label)
    return out


def vc(prefix, suffix='.mq.vc.csv'):
    d = pd.read_csv(prefix + suffix)
    return d['var'].values, d['seV'].values


def check(what, a, b, se, tol):
    z = np.max(np.abs(a - b) / se)
    print('%-58s max |difference| = %.4f SE   %s' % (what, z, 'ok' if z < tol else 'MISMATCH'))
    return z < tol


ok = True
ref, se = vc(run('d64', 'k3', 'y1', '--solver', 'direct', '--double'))
ok &= check('direct (single) vs direct (double)', vc(run('d32', 'k3', 'y1', '--solver', 'direct'))[0], ref, se, 0.01)
ok &= check('chol, stochastic traces vs exact', vc(run('chol', 'k3', 'y1', '--solver', 'chol'))[0], ref, se, 0.15)
ok &= check('pcg, stochastic traces vs exact', vc(run('pcg', 'k3', 'y1', '--solver', 'pcg'))[0], ref, se, 0.15)
ok &= check('start from MPH-style values vs Haseman-Elston start',
            vc(run('init', 'k3', 'y1', '--solver', 'direct', '--double', '--init', 'mph'))[0], ref, se, 0.01)
# each trait on masked full GRMs vs its own subset
each = run('each', 'k3', 'y1,y2,y3', '--each_trait', '--solver', 'direct', '--double')
for t in ('y1', 'y2', 'y3'):
    r1, s1 = vc(run('one_' + t, 'k3', t, '--solver', 'direct', '--double'))
    ok &= check('--each_trait (masked) vs separate run, %s' % t, vc(each + '.' + t)[0], r1, s1, 0.01)
# bivariate
bref, bse = vc(run('b_d64', 'k3', 'y1,y2', '--solver', 'direct', '--double'))
ok &= check('bivariate chol vs exact', vc(run('b_chol', 'k3', 'y1,y2', '--solver', 'chol'))[0], bref, bse, 0.15)
ok &= check('bivariate pcg vs exact', vc(run('b_pcg', 'k3', 'y1,y2', '--solver', 'pcg'))[0], bref, bse, 0.15)
# one GRM: eigen solver, univariate and pairwise
com = ['--common_individuals']
e1 = run('eig', 'k1', 'y1,y2,y3', '--each_trait', '--solver', 'eigen', '--double', *com)
d1 = run('eigref', 'k1', 'y1,y2,y3', '--each_trait', '--solver', 'direct', '--double', *com)
ok &= check('eigen vs direct, univariate', vc(e1 + '.y2')[0], *vc(d1 + '.y2'), 0.01)
e2 = run('eigpw', 'k1', 'y1,y2,y3', '--pairwise', '--solver', 'eigen', '--double', *com)
d2 = run('eigpwref', 'k1', 'y1,y2,y3', '--pairwise', '--solver', 'direct', '--double', *com)
ok &= check('eigen vs direct, bivariate (pairwise)', vc(e2 + '.y1.y3')[0], *vc(d2 + '.y1.y3'), 0.01)
# generalised models, PQL: stochastic vs exact solver
for lab, args in (('logit', ('b', '--binary', 'logit')), ('cox', ('t', '--cox_event', 'e'))):
    a = pd.read_csv(run(lab + '_d', 'k1', *args, '--estimator', 'pql', '--solver', 'direct') + '.glmm.vc.csv')
    b = pd.read_csv(run(lab + '_c', 'k1', *args, '--estimator', 'pql', '--solver', 'pcg') + '.glmm.vc.csv')
    ok &= check('%s PQL: pcg vs direct' % lab, b.tau.values[:1], a.tau.values[:1], a.se.values[:1], 0.15)


# generalised models, REML on the marginal working response: the engine (packed GRMs, scaled
# solves, Jacobian) against the same estimating equations written out with dense matrices
def dense_reml(fam, X, tau):
    s = marginal.RESID[fam.kind]
    dg = np.array([np.diag(G) for G in GRMS])
    gbar, th = dg.mean(axis=1), 1.0
    for _ in range(200):
        v = tau @ dg
        psi, info = fam.scores(X, v)
        z, r = psi / info, 1.0 / info - v
        Vi = np.linalg.inv(sum(t * G for t, G in zip(tau, GRMS)) + th * np.diag(r))
        ViX = Vi @ X
        P = Vi - ViX @ np.linalg.inv(X.T @ ViX) @ ViX.T
        Pz = P @ z
        B = [G - np.diag(np.diag(G)) for G in GRMS]         # GRM equations use offdiag(G)
        F = [G @ Pz for G in GRMS] + [r * Pz]
        O = [Bk @ Pz for Bk in B] + [r * Pz]
        grad = 0.5 * np.array([Pz @ o for o in O]) - 0.5 * np.array([np.sum(P * Bk) for Bk in B] + [np.diag(P) @ r])
        new = np.concatenate([tau, [th]]) + np.linalg.solve(0.5 * np.array([[o @ (P @ f) for f in F] for o in O]), grad)
        h = new[:3] / (s + gbar @ tau)
        new[:3] = s * h / (1 - gbar @ h)
        done = np.max(np.abs(new - np.concatenate([tau, [th]]))) < 1e-9
        tau, th = new[:3], new[3]
        if done:
            break
    return tau


sys.path.insert(0, ROOT)
from fastgreml import marginal  # noqa: E402
Xc = cov[['intercept', 'age', 'sex']].values.astype(float)
for lab, args, fam in (('probit', ('b', '--binary', 'probit'), marginal.Binary(ph.b.values, 'probit')),
                       ('logit, case-control', ('b', '--binary', 'logit', '--prevalence', '0.05'),
                        marginal.Binary(ph.b.values, 'logit', prevalence=0.05)),
                       ('cox', ('t', '--cox_event', 'e'), marginal.Cox(ph.t.values, ph.e.values))):
    a = pd.read_csv(run('mreml_' + lab[:3], 'k3', *args, '--solver', 'direct', '--double') + '.glmm.vc.csv')
    if not np.all(a.tau.values[:3] > 0):
        raise SystemExit('smoke test data put a component on the boundary: ' + lab)
    ok &= check('%s REML: engine vs dense equations' % lab, a.tau.values[:3], dense_reml(fam, Xc, a.tau.values[:3].copy()),
                a.se.values[:3], 0.01)
    b = pd.read_csv(run('mreml_p' + lab[:3], 'k3', *args, '--solver', 'pcg') + '.glmm.vc.csv')
    ok &= check('%s REML: pcg vs direct' % lab, b.tau.values[:3], a.tau.values[:3], a.se.values[:3], 0.15)
print('\nALL OK' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
