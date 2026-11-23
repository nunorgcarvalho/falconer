#!/usr/bin/env python3
"""Simulate MAGMA gene results with a known feature-driven signal (task 15, Track B truth).

    simulate.py --suite REPO --base MAGMA_PREFIX --gene-annot F --feature-mat-prefix P --num-feature-chunks K
                --control LIST --spec name:K:v:tau [...] --seed S --out DIR --truth DIR

For each trait `name` (K causal features, signal variance v, noise scale tau):

    Z = s + c + sqrt(tau) e

  e   noise with the gene-gene correlations of the base MAGMA results (`.genes.raw`): per chromosome
      e = L u, u ~ N(0, I), L L' = (C + d I) / (1 + d) with d = max(0, -smallest eigenvalue of C) + 1e-6 when
      that eigenvalue is below 1e-6 (MAGMA truncates the correlations to neighbouring genes, so C need not be
      positive definite), else d = 0;
      tau > 1 mimics the inflation of gene statistics of a polygenic trait.
  s   the signal: K features drawn uniformly without replacement from the non-control features of the
      matrix, each standardised over the MAGMA genes, effects b ~ N(0, 1); X b is centred and scaled to
      variance v over the MAGMA genes.
  c   0.05 x standardised log(gene size in MAGMA parameters): a confounder that the six MAGMA covariates
      of PoPS can absorb.

Written to DIR: <name>.genes.out and <name>.genes.raw = the base files with ZSTAT (and P) replaced.
Truth (never an input of a run): <name>.genes.tsv (ENSGID, CHR, signal) and <name>.features.tsv
(feature, effect on the scale of the standardised feature), plus params.json."""
import argparse
import json
import os
import sys

import numpy as np
import scipy.linalg as sla
import scipy.special as ssp

ap = argparse.ArgumentParser()
ap.add_argument('--suite', required=True)
ap.add_argument('--base', required=True)
ap.add_argument('--gene-annot', required=True)
ap.add_argument('--feature-mat-prefix', required=True)
ap.add_argument('--num-feature-chunks', type=int, required=True)
ap.add_argument('--control', required=True)
ap.add_argument('--spec', nargs='+', required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--truth', required=True)
a = ap.parse_args()
sys.path.insert(0, a.suite)
from falconer import pops as P  # noqa: E402  (readers only)

os.makedirs(a.out, exist_ok=True)
os.makedirs(a.truth, exist_ok=True)
rng = np.random.default_rng(a.seed)
annot = P.GeneAnnot(a.gene_annot)
m = P.Magma(a.base)
store = P.FeatureStore(prefix=a.feature_mat_prefix, num_chunks=a.num_feature_chunks)
rows = np.array([store.row_index[g] for g in m.genes])
control = set(open(a.control).read().split())
cand = np.flatnonzero(~np.isin(store.cols, list(control)))
n = len(m.genes)
# Cholesky factors of the regularised correlation blocks (MAGMA's own chromosomes)
cov = P.ErrorCov(m, m.mchr)
blocks, dmax = [], 0.0
for c in dict.fromkeys(m.mchr):
    idx = np.flatnonzero(m.mchr == c)
    A = cov.block(idx)
    lam = float(sla.eigvalsh(A, subset_by_index=[0, 0])[0])
    d = (max(0.0, -lam) + 1e-6) if lam < 1e-6 else 0.0
    dmax = max(dmax, d)
    blocks.append((idx, np.linalg.cholesky((A + d * np.eye(len(idx))) / (1.0 + d))))
logsize = np.log(m.nparam)
conf = 0.05 * (logsize - logsize.mean()) / logsize.std()
raw_lines = open(a.base + '.genes.raw').read().split('\n')
out_lines = open(a.base + '.genes.out').read().split('\n')
params = dict(base=os.path.basename(a.base), seed=a.seed, genes=int(n), features=int(store.p),
              max_diagonal_shift=dmax, traits={})
for spec in a.spec:
    name, K, v, tau = spec.split(':')
    K, v, tau = int(K), float(v), float(tau)
    causal = np.sort(rng.choice(cand, size=K, replace=False))
    X = np.hstack([store.read(j, j + 1, rows=rows) for j in causal])
    sd = X.std(axis=0)
    causal, X = causal[sd > 0], X[:, sd > 0]                # a constant feature cannot carry signal
    K = len(causal)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    b = rng.standard_normal(K)
    s = X @ b
    scale = np.sqrt(v) / s.std()
    s = (s - s.mean()) * scale
    e = np.empty(n)
    for idx, L in blocks:
        e[idx] = L @ rng.standard_normal(len(idx))
    z = s + conf + np.sqrt(tau) * e
    with open(os.path.join(a.out, name + '.genes.raw'), 'w') as f:
        k = 0
        for i, line in enumerate(raw_lines):
            if i < 2 or not line:
                f.write(line + ('\n' if i < len(raw_lines) - 1 else ''))
                continue
            p = line.split(' ')
            assert p[0] == m.genes[k]
            p[8] = '%.5f' % z[k]
            z[k] = float(p[8])                               # the files hold exactly these values
            f.write(' '.join(p) + '\n')
            k += 1
        assert k == n
    pv = 0.5 * ssp.erfc(z / np.sqrt(2.0))
    with open(os.path.join(a.out, name + '.genes.out'), 'w') as f:
        f.write(out_lines[0] + '\n')
        for k, line in enumerate(x for x in out_lines[1:] if x):
            p = line.split()
            assert p[0] == m.genes[k]
            f.write('%-15s %4s %10s %10s %6s %7s %6s %12.5f %12.5g\n' % (*p[:7], z[k], pv[k]))
    with open(os.path.join(a.truth, name + '.genes.tsv'), 'w') as f:
        f.write('ENSGID\tCHR\tsignal\n')
        f.write(''.join('%s\t%s\t%.8g\n' % (g, c, x) for g, c, x in zip(m.genes, m.mchr, s)))
    with open(os.path.join(a.truth, name + '.features.tsv'), 'w') as f:
        f.write('feature\teffect\n')
        f.write(''.join('%s\t%.8g\n' % (store.cols[j], x * scale) for j, x in zip(causal, b)))
    params['traits'][name] = dict(causal_features=K, signal_variance=v, noise_scale=tau, var_z=float(np.var(z)))
    print(name, K, v, tau, 'var(Z) = %.3f' % np.var(z), flush=True)
with open(os.path.join(a.truth, 'params.json'), 'w') as f:
    json.dump(params, f, indent=1)
