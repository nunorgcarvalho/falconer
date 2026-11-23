#!/usr/bin/env python3
"""Timing of the two kernels of `falconer pops` against the operations of the published program,
on synthetic inputs of a chosen size (no files needed; scikit-learn needed for the ridge comparison).

    python3 pops/bench/bench_kernels.py [--genes 2000] [--band 48] [--features 2000] [--selected 800]

  whitening   L^-1 X for one chromosome block with banded correlations: blocked forward substitution in
              the envelope (falconer.pops.Whitener) vs the dense product inv(L) @ X of pops.py
  ridge       penalty by leave-one-out error over the 25 published penalties: eigendecomposition of the
              Gram matrix (falconer.pops.ridge_loo) vs scikit-learn RidgeCV (SVD of the design matrix)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from falconer import threads  # noqa: E402

threads.pin_blas(1)
import numpy as np  # noqa: E402
from falconer import pops as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--genes', type=int, default=2000)
ap.add_argument('--band', type=int, default=48)
ap.add_argument('--features', type=int, default=2000)
ap.add_argument('--selected', type=int, default=800)
ap.add_argument('--train-genes', type=int, default=17000)
a = ap.parse_args()
rng = np.random.default_rng(1)


class Banded:                               # stands in for ErrorCov: one block with random banded correlations
    def __init__(self, n, band):
        A = np.zeros((n, n))
        for i in range(n):
            k = min(i, int(rng.integers(0, 2 * band)))
            A[i, i - k:i] = 0.4 * rng.uniform(0.3, 0.95, size=k) ** np.arange(k, 0, -1)
        self.A = A + A.T

    def block(self, idx, ridge=0.0):
        return self.A[np.ix_(idx, idx)] + (1.0 + ridge) * np.eye(len(idx))


n = a.genes
cov = Banded(n, a.band)
ridge = abs(min(np.linalg.eigvalsh(cov.block(np.arange(n)))[0], 0)) + 0.05
X = rng.standard_normal((n, a.features))
t0 = time.time()
W = P.Whitener(cov, np.array(['1'] * n), np.ones(n, dtype=bool), ridge)
t1 = time.time()
Xw = W.apply(X)
t2 = time.time()
Linv = np.linalg.inv(np.linalg.cholesky(cov.block(np.arange(n), ridge)))
t3 = time.time()
Xd = Linv.dot(X)
t4 = time.time()
print('whitening %d genes x %d features (mean band %d): factor %.2fs + envelope solve %.2fs;  dense inverse %.2fs + product %.2fs;'
      '  max |difference| %.1e' % (n, a.features, a.band, t1 - t0, t2 - t1, t3 - t2, t4 - t3, np.abs(Xw - Xd).max()))
Xr = rng.standard_normal((a.train_genes, a.selected)) + rng.standard_normal((a.train_genes, 1))
y = Xr[:, :20] @ rng.standard_normal(20) * 0.05 + rng.standard_normal(a.train_genes)
t0 = time.time()
alpha, score, coef = P.ridge_loo(Xr, y)
t1 = time.time()
msg = 'ridge %d genes x %d features: Gram eigendecomposition %.2fs' % (a.train_genes, a.selected, t1 - t0)
try:
    from sklearn.linear_model import RidgeCV
    t0 = time.time()
    reg = RidgeCV(fit_intercept=False, alphas=P.ALPHAS).fit(Xr, y)
    msg += ';  RidgeCV %.2fs;  same penalty: %s, max relative coefficient difference %.1e' % (
        time.time() - t0, reg.alpha_ == alpha, np.abs(reg.coef_ - coef).max() / np.abs(coef).max())
except ImportError:
    msg += '  (scikit-learn not installed: no comparison)'
print(msg)
