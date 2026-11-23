"""Penalised regression: the one lasso / elastic-net solver of the suite.

  path(X, rows, y, alpha, ...)      regularisation path by coordinate descent (C kernel:
                                    glmnet's dense gaussian solvers), alpha = 1 lasso,
                                    0 < alpha < 1 elastic net
  null_max_median(X, seed)          median over random phenotypes of the largest absolute
                                    SNP-phenotype correlation: the statistic PLINK's
                                    --lasso turns into its penalty
  h2_penalty(null_med, h2, n)       that penalty: lambda = null_med * sqrt(1 - h2 + 1/n) / sqrt(n)
  lasso_h2(X, y, h2, null_med)      the lasso at that penalty, solved to convergence

X is always p x n (rows = variables), C-contiguous float64, already standardised by the
caller; `rows` selects the observations (columns) used.
"""
import ctypes
import math
import os

import numpy as np

from . import build

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_penreg.c')
# the penalties tried on the way down to the target (warm starts), as multiples of it
LASSO_STEPS = (8.0, 4.0, 2.0, 1.41, 1.19, 1.0)


class PenRegError(Exception):
    pass


def _lib():
    lib = build.load(_SRC)
    if lib is None:
        raise RuntimeError('the falconer C kernel is required for the lasso / elastic net')
    if not getattr(lib, '_fsg_ready', False):
        p, i64, ci, d = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_double
        lib.fsg_elnet.argtypes = [ci, d, i64, i64, p, i64, p, p, ci, d, d, i64, p, p, p, p, p, p, p]
        lib.fsg_elnet.restype = ci
        lib._fsg_ready = True
    return lib


def path(X, rows, y, alpha=0.5, nlam=100, thr=1e-7, maxit=100000, lam=None, flmin=None):
    """Coordinate-descent path of  (1/2n)|y - a0 - X'b|^2 + lambda (alpha |b|_1 +
    (1 - alpha)/2 |b|^2)  on the observations `rows`, variables not re-standardised.
    lam: decreasing penalties to fit (default: nlam values down to flmin * lambda_max).
    Returns (lambda[k], a0[k], beta[k, p])."""
    lib = _lib()
    p, n_all = X.shape
    n = len(rows)
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    ka = 1 if p < 500 else 2                                # covariance / naive updating
    if lam is not None:
        lam = np.ascontiguousarray(lam, dtype=np.float64)
        nlam, flmin = len(lam), 1.0
    elif flmin is None:
        flmin = 1e-2 if n < p else 1e-4
    alm = np.zeros(nlam)
    a0 = np.zeros(nlam)
    beta = np.zeros((nlam, p))
    rsq = np.zeros(nlam)
    lmu = ctypes.c_int(0)
    nlp = ctypes.c_int64(0)
    jerr = lib.fsg_elnet(ka, alpha, n, p, build.ptr(X), n_all, build.ptr(rows), build.ptr(y), nlam,
                         flmin, thr, maxit, ctypes.byref(lmu), build.ptr(alm), build.ptr(a0),
                         build.ptr(beta), build.ptr(rsq), ctypes.byref(nlp), build.ptr(lam))
    if jerr > 0:
        raise PenRegError('elastic net error %d (constant response or predictors)' % jerr)
    k = lmu.value
    if k < 1:
        raise PenRegError('elastic net returned an empty model')
    if lam is not None:
        return lam[:k].copy(), a0[:k], beta[:k]
    lam = alm[:k].copy()
    if k > 2:                                               # first value of the default sequence
        lam[0] = math.exp(2.0 * math.log(lam[1]) - math.log(lam[2]))
    return lam, a0[:k], beta[:k]


def null_max_median(X, seed=0, draws=400):
    """median over random phenotypes of the largest absolute SNP-phenotype correlation
    (x sqrt(n)): the statistic plink's --lasso turns into its penalty."""
    p, n = X.shape
    nrm = np.sqrt((X * X).sum(axis=1))
    ok = nrm > 0
    if not ok.any():
        return float('nan')
    Xu = (X[ok] / nrm[ok, None]).astype(np.float32)
    E = np.random.default_rng(seed).standard_normal((draws, n), dtype=np.float32)
    return float(np.median(np.abs(E @ Xu.T).max(axis=1)))


def h2_penalty(null_med, h2, n):
    """the lasso penalty PLINK derives from a heritability estimate"""
    return null_med * math.sqrt(max(1.0 - h2, 0.0) + 1.0 / n) / math.sqrt(n)


def lasso_h2(X, rows, y, lam_t):
    """lasso coefficients at penalty lam_t (reached through LASSO_STEPS warm starts)"""
    lam = lam_t * np.array(LASSO_STEPS)
    return path(X, rows, y, 1.0, lam=lam)[2][-1]
