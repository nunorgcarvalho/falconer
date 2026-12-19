"""One engine for all weight types (the default of `fasttwas.py weights`).

FUSION treats its prediction models as five unrelated programs (R for top1 and glmnet,
plink for the lasso, GEMMA for BLUP and BSLMM, GCTA for the heritability gate), each with
its own copy and its own scaling of the genotypes, and re-runs all of them on every
cross-validation fold.  But they are the same regression of one phenotype y on one
standardised cis-genotype matrix X under different priors / penalties:

    top1    largest marginal effect                         X'y
    blup    ridge, penalty from REML                        beta = X'(K + I/lambda)^-1 y / p
    lasso   L1, penalty from h2 and the null max-statistic  elastic-net family, alpha = 1
    enet    L1 + L2, penalty by cross-validation            elastic-net family, alpha = 0.5
    bslmm   sparse + polygenic effects, Bayesian            the same kinship + a sparse sampler

Here they are fitted together from shared pieces:

  * X is decoded and standardised ONCE per window; every fold is a set of column indices.
  * One kinship K = XX'/p.  Its eigen-decomposition gives the REML heritability and LRT (the
    gate), the BLUP for any variance ratio, and the rotated data the BSLMM sampler works in.
    A fold needs the decomposition of a principal sub-matrix of the same K.  REML is a
    one-dimensional search in that basis (reml.profile): no starting values, no step control.
  * One coordinate-descent solver (glmnet's covariance-updating algorithm) for lasso and
    elastic net, on ONE lambda grid for all fits.  With the inner cross-validation folds of
    the elastic net taken to be the outer folds, every training set is a union of base
    folds: the full fit, 5 four-fold fits and 10 three-fold fits (16 path fits per gene
    instead of FUSION's 36) serve both the choice of lambda and the outer CV, with no
    interpolation between grids.  The path stops at lambda_max/100: the tail below that,
    where glmnet spends most of its time when n > p, is essentially never selected.
  * BSLMM: GEMMA's model, priors and proposal distributions in a blocked Metropolis sampler
    (ft_bslmm_block): the k x k system of the sparse model is updated by a Cholesky row
    append or Givens deletion per inclusion update instead of being rebuilt at every
    iteration, the sparse effects are averaged as conditional means (Rao-Blackwellisation),
    and the chain is 1,000 + 5,000 sweeps instead of 1.1 million joint iterations.

Nothing is tuned to a data set: the grid, the fold structure and the chain length are fixed
defaults.  The REML (falconer.reml) and the coordinate-descent solver (falconer.penreg) are
the suite's shared implementations; MESC builds its expression scores from the lasso
weights fitted here.
"""
import math
import os
import sys
import time

import numpy as np

from . import kernel, weights
from falconer import penreg, reml

NA = weights.NA
NLAM = 50
LAM_RATIO = 0.01
BSLMM_STEPS = (1000, 5000, 10)          # burn-in sweeps, recorded sweeps, gamma updates per sweep


class TrainSet(object):
    """Phenotype-independent objects for one training set (a union of base folds)."""

    def __init__(self, K, idx):
        self.idx = idx                                  # sorted sample positions
        self.K = K
        self._eig = None

    def eig(self):
        if self._eig is None:
            K = self.K.get() if hasattr(self.K, 'get') else self.K
            S, U = np.linalg.eigh(K if self.idx is None else K[np.ix_(self.idx, self.idx)])
            S[S < 1e-10] = 0.0
            self._eig = (S, U)
        return self._eig


def reml_ratio(ts, y):
    """REML for y = mu + g + e, var(g) = Vg K: (lambda = Vg/Ve, GLS mean); lambda = 0 if the
    estimate of Vg is at the boundary."""
    S, U = ts.eig()
    h, _, b = reml.profile(U.T @ y, (U.T @ np.ones(len(y)))[:, None], S)
    return h / (1.0 - h), float(b[0])


def blup(X, ts, y, rm):
    """ridge / BLUP effects of the standardised genotypes X[:, idx] (p x n_t) at the REML
    variance ratio rm = (lambda, mean):  beta = X' (K + I / lambda)^-1 (y - mu) / p, with p
    the number of polymorphic SNPs, the count K = XX' / p is normalized by (monomorphic SNPs
    have zero rows; dividing by all SNPs shrank the weights by npoly / p)."""
    lam, mu = rm
    if not lam > 0:
        return np.zeros(X.shape[0])
    p = getattr(ts.K, 'npoly', None) or max(int((X != 0).any(axis=1).sum()), 1)
    S, U = ts.eig()
    r = U @ ((U.T @ (y - mu)) * (lam / (lam * S + 1.0)))
    Xt = X if ts.idx is None else X[:, ts.idx]
    return (Xt @ r) / p


def bslmm(X, ts, y, rm, seed, steps, pcount, cache, info=None, check=False):
    """sparse + polygenic effects (GEMMA's BSLMM model): alpha + E[beta * gamma]."""
    lib = kernel.load()
    import ctypes
    from scipy import special
    S, U = ts.eig()
    n = len(y)
    if 'UtX' not in cache:
        o = np.argsort(-S, kind='stable')
        cache['ev'] = np.ascontiguousarray(S[o])
        cache['U'] = np.ascontiguousarray(U[:, o])
        Xt = X if ts.idx is None else X[:, ts.idx]
        # (genotypes as they enter K: then the rotated genotypes vanish exactly in the
        #  directions with eigenvalue 0, which the sampler skips)
        cache['use'] = (Xt != Xt[:, :1]).any(axis=1)
        cache['UtX'] = np.ascontiguousarray(Xt[cache['use']] @ cache['U'])
        cache['Utw'] = np.ascontiguousarray(cache['U'].T @ np.ones(n))
        cache['nr'] = int((cache['ev'] > 0).sum())
    ev, Um, UtX, Utw, use = cache['ev'], cache['U'], cache['UtX'], cache['Utw'], cache['use']
    ns = int(use.sum())
    w = np.zeros(X.shape[0])
    if ns == 0:
        return w
    yc = y - y.mean()
    Uty = np.ascontiguousarray(Um.T @ yc)
    # the kinship of the sampler is XX'/ns of the SNPs it uses; ev refer to K = XX'/pcount
    scale = float(pcount) / ns
    evs = np.ascontiguousarray(ev * scale)
    lam = rm[0] / scale                                  # Vg/Ve for the sampler's kinship
    trace_G = float(evs.mean())
    pve_null = trace_G * lam / (trace_G * lam + 1.0)
    lr = np.empty(ns)
    lib.ft_gemma_lr(n, ns, kernel.ptr(UtX), kernel.ptr(Uty), kernel.ptr(Utw), kernel.ptr(evs), kernel.ptr(lr), 0)
    lrs = np.where(np.isnan(lr), -np.inf, lr)
    rank2pos = np.ascontiguousarray(np.argsort(-lrs, kind='stable'), dtype=np.int64)
    n_sig = int((2.0 * lrs > float(special.chdtri(1, 0.05 / ns))).sum())
    alpha = np.zeros(ns)
    bsum = np.zeros(ns)
    cnt = np.zeros(ns)
    hyp = np.zeros(6)
    wn = ctypes.c_int64(0)
    args = (n, ns, kernel.ptr(UtX), kernel.ptr(Uty), kernel.ptr(evs), trace_G, pve_null,
            kernel.ptr(rank2pos), n_sig, int(seed), int(steps[0]), int(steps[1]), int(steps[2]), 300,
            cache['nr'], kernel.ptr(alpha), kernel.ptr(bsum), kernel.ptr(cnt), ctypes.byref(wn), kernel.ptr(hyp))
    lib.ft_bslmm_block(*args, int(check))
    if info is not None:
        info.update(h=hyp[0], rho=hyp[1], pi=hyp[2], n_gamma=hyp[3], accept=hyp[4], extra=hyp[5], w=wn.value)
    w[use] = alpha + bsum / max(wn.value, 1)             # polygenic part + E[beta * gamma]
    return w


null_max_median = penreg.null_max_median


def _shared(win):
    """per-window cache: everything that does not depend on the phenotype"""
    if not hasattr(win, 'unified_cache'):
        win.unified_cache = {}
    shared = win.unified_cache
    if 'sets' not in shared:
        shared['npoly'] = max(int((win.X != 0).any(axis=1).sum()), 1)
        shared['K'] = _LazyK(win.X, shared['npoly'])
        shared['sets'] = {(): dict(idx=None, ts=TrainSet(shared['K'], None), bs={})}
    return shared


class _LazyK(object):
    """K = XX'/p, computed when first needed"""

    def __init__(self, X, npoly):
        self.X, self.npoly, self._K = X, npoly, None

    def get(self):
        if self._K is None:
            self._K = (self.X.T @ self.X) / self.npoly
        return self._K


def kinship(win):
    """K = XX'/p of the window and its eigen-decomposition (shared by the heritability gate,
    BLUP and BSLMM of every phenotype of the window)."""
    shared = _shared(win)
    return shared['K'].get(), shared['sets'][()]['ts'].eig()


def fit(win, y, models, hsq, opt, pool=None):
    """All requested models for phenotype y (scaled, covariates removed) on window `win`.
    Returns (W [p x M], cv [2 x M]) like FUSION's wgt.matrix and cv.performance."""
    X = win.X
    p, n = X.shape
    M = len(models)
    nf = int(opt.crossval) if opt.crossval > 1 else 0
    nf = min(nf, n)

    def partition(k):
        plan = weights.fold_plan(n, k, False)
        f = np.empty(n, dtype=np.int64)
        f[plan['perm']] = plan['folds'] - 1
        return f
    fold_of = partition(nf) if nf else np.zeros(n, dtype=np.int64)   # base fold of every individual
    # folds for the choice of the elastic-net penalty: the base folds, or (with fewer than 3
    # of them) a separate 5-fold partition
    own_sel = nf < 3
    nsel = min(5, n) if own_sel else nf
    sel_of = partition(nsel) if own_sel and 'enet' in models and nsel > 1 else fold_of
    allidx = np.arange(n)
    shared = _shared(win)
    npoly = shared['npoly']
    sets = shared['sets']

    def trainset(excl):
        key = tuple(sorted(excl))
        if key not in sets:
            idx = None if not key else np.nonzero(~np.isin(fold_of, key))[0]
            sets[key] = dict(idx=idx, ts=TrainSet(shared['K'], idx), bs={})
        return sets[key]

    def rows(excl, sel=()):
        """individuals outside the base folds `excl` and the selection folds `sel`"""
        if not excl and not sel:
            return allidx
        m = np.ones(n, dtype=bool)
        if excl:
            m &= ~np.isin(fold_of, excl)
        if sel:
            m &= ~np.isin(sel_of, sel)
        return np.nonzero(m)[0]

    Xc = np.ascontiguousarray(X)
    tm = {}
    t0 = time.time()
    W = np.zeros((p, M))
    pred = np.full((n, M), NA) if nf else None

    # ---- elastic-net family on one lambda grid -------------------------------------
    en = [m for m in ('enet', 'lasso') if m in models]
    path_cache = {}

    def path(excl, sel, alpha, lam):
        if not own_sel:                                   # selection folds are base folds
            excl, sel = tuple(sorted(tuple(excl) + tuple(sel))), ()
        key = (tuple(excl), tuple(sel), alpha, lam.tobytes())
        if key not in path_cache:
            r = rows(excl, sel)
            path_cache[key] = weights.glmnet_path(Xc, r, y[r], alpha, lam=lam)
        return path_cache[key]

    def enet_select(excl, lam):
        """index of lambda.min for the training set that excludes the base folds `excl`:
        smallest summed squared error over the selection folds inside that set"""
        inner = [g for g in range(nsel) if own_sel or g not in excl]
        if len(inner) < 2 or sel_of is fold_of and own_sel:
            return len(lam) // 2
        if pool is not None:                              # the inner fits, in parallel
            list(pool.map(lambda g: path(excl, (g,), 0.5, lam), inner))
        tot = 0.0
        for g in inner:
            _, a0, beta = path(excl, (g,), 0.5, lam)
            m = sel_of == g
            if excl:
                m &= ~np.isin(fold_of, excl)
            te = np.nonzero(m)[0]
            P = a0[None, :] + X[:, te].T @ beta.T
            tot = tot + ((y[te, None] - P) ** 2).sum(axis=0)
        return int(np.argmin(tot))

    if 'enet' in en:
        lam_e, _, _ = weights.glmnet_path(Xc, allidx, y, 0.5, nlam=NLAM, flmin=LAM_RATIO)
        mi = models.index('enet')
        k = enet_select((), lam_e)
        W[:, mi] = path((), (), 0.5, lam_e)[2][k]
        for f in range(nf):
            k = enet_select((f,), lam_e)
            _, a0, beta = path((f,), (), 0.5, lam_e)
            te = np.nonzero(fold_of == f)[0]
            pred[te, mi] = X[:, te].T @ beta[k]
    tm['enet'] = time.time() - t0
    t0 = time.time()
    if 'lasso' in en:
        mi = models.index('lasso')
        if 'null_med' not in shared:
            shared['null_med'] = null_max_median(X, seed=(int(opt.seed), win.tag))
        h2 = float(hsq[0])

        def lasso_fit(excl):
            r = rows(excl)
            nt = len(r)
            lam_t = opt.lasso_lambda if opt.lasso_lambda is not None else \
                penreg.h2_penalty(shared['null_med'], h2, nt)
            if not (lam_t > 0):
                return np.full(p, NA)
            lam = lam_t * np.array(penreg.LASSO_STEPS)
            if not excl:
                return weights.glmnet_path(Xc, r, y[r], 1.0, lam=lam)[2][-1]
            # a training fold: genotypes and phenotype standardised within it (as plink does)
            Xr = X[:, r]
            sd = Xr.std(axis=1, ddof=1, keepdims=True)
            sd[sd == 0] = 1.0
            Xs = np.ascontiguousarray((Xr - Xr.mean(axis=1, keepdims=True)) / sd)
            yr = (y[r] - y[r].mean()) / y[r].std(ddof=1)
            return weights.glmnet_path(Xs, np.arange(nt), yr, 1.0, lam=lam)[2][-1] / sd[:, 0]
        if 0 < h2 <= 1 or opt.lasso_lambda is not None:
            W[:, mi] = lasso_fit(())
            for f in range(nf):
                te = np.nonzero(fold_of == f)[0]
                pred[te, mi] = X[:, te].T @ np.nan_to_num(lasso_fit((f,)))
        else:
            W[:, mi] = NA
    tm['lasso'] = time.time() - t0
    t0 = time.time()
    # ---- top1 ----------------------------------------------------------------------
    if 'top1' in models:
        mi = models.index('top1')
        W[:, mi] = (X @ y) / math.sqrt(n - 1.0)
        for f in range(nf):
            r = rows((f,))
            yt = y[r] - y[r].mean()
            b = (X[:, r] @ yt) / (len(r) - 1.0)
            j = int(np.argmax(b * b))
            te = np.nonzero(fold_of == f)[0]
            pred[te, mi] = X[j, te] * b[j]
    tm['top1'] = time.time() - t0
    t0 = time.time()
    # ---- kinship-based models --------------------------------------------------------
    rmc = {}

    def rm_of(excl):                                      # one REML per training set
        key = tuple(sorted(excl))
        if key not in rmc:
            s_ = trainset(excl)
            rmc[key] = reml_ratio(s_['ts'], y if s_['idx'] is None else y[s_['idx']])
        return rmc[key]
    if 'blup' in models:
        mi = models.index('blup')
        W[:, mi] = blup(X, trainset(())['ts'], y, rm_of(()))
        for f in range(nf):
            s = trainset((f,))
            b = blup(X, s['ts'], y[s['idx']], rm_of((f,)))
            te = np.nonzero(fold_of == f)[0]
            pred[te, mi] = X[:, te].T @ b
    tm['blup'] = time.time() - t0
    t0 = time.time()
    if 'bslmm' in models:
        mi = models.index('bslmm')
        steps = opt.bslmm_steps or BSLMM_STEPS
        jobs = [()] + [(f,) for f in range(nf)]

        def run(excl):
            s = trainset(excl)
            yt = y if s['idx'] is None else y[s['idx']]
            return bslmm(X, s['ts'], yt, rmc[tuple(sorted(excl))], opt.seed, steps, npoly, s['bs'])
        for excl in jobs:                                 # decompositions, REML in the main thread
            rm_of(excl)
        res = list(pool.map(run, jobs)) if pool is not None else [run(j) for j in jobs]
        W[:, mi] = res[0]
        for f in range(nf):
            te = np.nonzero(fold_of == f)[0]
            pred[te, mi] = X[:, te].T @ res[f + 1]
    tm['bslmm'] = time.time() - t0
    if os.environ.get('FASTTWAS_TIMING'):
        sys.stderr.write('unified n=%d p=%d: %s\n' % (n, p, ' '.join('%s=%.3f' % kv for kv in tm.items())))
    cv = np.full((2, M), NA)
    if nf:
        # FUSION standardises the phenotype within each training fold; the models here are
        # fitted to the phenotype as it is, which for these estimators only rescales the
        # predictions of a fold (the lasso is fitted within-fold standardised above)
        for f in range(nf):
            sd_f = y[rows((f,))].std(ddof=1)
            te = np.nonzero(fold_of == f)[0]
            for mi, m in enumerate(models):
                if m != 'lasso' and sd_f > 0:
                    pred[te, mi] /= sd_f
        for mi in range(M):
            if not np.isnan(pred[:, mi]).any():
                cv[0, mi], cv[1, mi] = weights.lm_stats(y, pred[:, mi])
    return W, cv
