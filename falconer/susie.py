"""SuSiE fine-mapping (Wang et al. 2020; Zou et al. 2022): the suite's single implementation.

  susie(X, y)                 individual-level data
  susie_ss(XtX, Xty, yty, n)  sufficient statistics
  susie_rss(z, R=..., n=...)  summary statistics with an LD matrix R, or with reference
                              genotypes X (used as a factor of R: no p x p matrix is formed
                              when the panel has fewer samples than variants)
  get_cs(fit, ...)            credible sets;  get_pip(fit)   posterior inclusion probabilities

The model, defaults and outputs follow susieR 2.0 (default Gaussian-prior path).  The
iterations run in the C core `_susie.c` (shared with the R package finemap/falconer), which
keeps one matrix product per changed effect, uses the predictor matrix in place, and fits
many traits that share the predictors in lock-step: pass `y` (n x T), `Xty` (p x T) or `z`
(p x T) with one column per trait and a list of T fits is returned.

Indices are 0-based throughout (credible sets, cs_index, null_index).
"""
import ctypes
import os
import warnings

import numpy as np

from . import build

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_susie.c')
_METHODS = {'optim': 1, 'EM': 2, 'simple': 3}


class SusieError(Exception):
    pass


def _lib():
    lib = build.load(_SRC, openmp=True)
    if lib is None:
        raise RuntimeError('the falconer C kernel is required for SuSiE')
    if not getattr(lib, '_fsg_ready', False):
        p, ci, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        lib.fsg_susie_ibss.argtypes = [p, ci, ci, ci, ci, ci, ci, p, p, ci, p, p, p, p, p, p, p, p,
                                       ci, ci, ci, d, d, ci, ci, d, p] + [p] * 14
        lib.fsg_susie_ibss.restype = ci
        lib.fsg_is_symmetric.argtypes = [p, ci]
        lib.fsg_is_symmetric.restype = ci
        lib.fsg_purity_sym.argtypes = [p, ci, p, ci, d, ci, d, d, p]
        lib.fsg_purity_sym.restype = ci
        lib.fsg_purity_screen_x.argtypes = [p, ci, p, ci, d, ci, p]
        lib.fsg_purity_screen_x.restype = ci
        lib._fsg_ready = True
    return lib


class Sets(object):
    """Credible sets: cs (list of sorted variant-index arrays), purity (k x 3: minimum, mean
    and median absolute correlation; None when no LD was given), cs_index (the effect each
    set belongs to), coverage (claimed), requested_coverage."""

    def __init__(self, cs, purity, cs_index, coverage, requested_coverage, squared=False):
        self.cs, self.purity, self.cs_index = cs, purity, cs_index
        self.coverage, self.requested_coverage, self.squared = coverage, requested_coverage, squared

    def __len__(self):
        return len(self.cs)


class Fit(object):
    """A fitted SuSiE model.

    alpha, mu, mu2, lbf_variable : L x p    V, lbf, KL : L    sigma2, pi (p)
    null_index : column of the null "variable" (-1: none)    pip : per variant (null left out)
    sets : Sets or None    converged, niter, elbo    scale : per-variable scale factors
    intercept    XtXr (summary data) or Xr / fitted (individual-level data)
    names : variant identifiers (or None)
    """

    def coef(self):
        """posterior mean effects on the original scale of the predictors"""
        b = (self.alpha * self.mu).sum(0) / self.scale
        return b[:len(self.pip)]

    def cs_of(self):
        """per variant: index (into sets.cs) of the credible set it belongs to, or -1"""
        out = np.full(len(self.pip), -1, dtype=np.int64)
        if self.sets is not None:
            for k in range(len(self.sets.cs) - 1, -1, -1):
                out[self.sets.cs[k]] = k
        return out


# --------------------------------------------------------------------------
# priors, starting values
# --------------------------------------------------------------------------
def _priors(prior_weights, null_weight, p):
    if null_weight is not None:
        null_weight = float(null_weight)
        if null_weight == 0:
            null_weight = None
    add_null = null_weight is not None
    if add_null:
        if null_weight < 0 or null_weight >= 1:
            raise ValueError('Null weight must be between 0 and 1.')
        if prior_weights is None:
            pw = np.full(p, (1.0 - null_weight) / p)
        else:
            # normalize first, so the null variable gets exactly null_weight of the prior mass
            pw = np.asarray(prior_weights, dtype=np.float64)
            if pw.sum() > 0:
                pw = pw / pw.sum()
            pw = pw * (1.0 - null_weight)
        pw = np.append(pw, null_weight)
        p += 1
    else:
        pw = np.full(p, 1.0 / p) if prior_weights is None else np.asarray(prior_weights, dtype=np.float64)
    if len(pw) != p:
        raise ValueError('Prior weights must have length p.')
    if np.all(pw == 0):
        raise ValueError('Prior weight should be greater than 0 for at least one variable.')
    return pw / pw.sum(), add_null, p


def _get(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _init_fields(init, L, p, V_default, estimate_residual_variance):
    """starting point (alpha, mu, mu2, V, sigma2) of one trait from a Fit or dict, padded to
    L effects; None when it carries no information"""
    if init is None:
        return None
    alpha, mu, mu2 = _get(init, 'alpha'), _get(init, 'mu'), _get(init, 'mu2')
    if alpha is None or mu is None or mu2 is None:
        raise ValueError('model_init must contain alpha, mu and mu2')
    alpha, mu, mu2 = [np.atleast_2d(np.asarray(a, dtype=np.float64)) for a in (alpha, mu, mu2)]
    if alpha.shape[1] != p:
        raise ValueError('model_init has %d variables; expected %d' % (alpha.shape[1], p))
    V0 = _get(init, 'V')

    def all_zero(x):
        return x is None or np.size(x) == 0 or np.all(np.nan_to_num(np.asarray(x, dtype=np.float64)) == 0)
    if all_zero(V0) and all_zero(mu):
        return None
    k = alpha.shape[0]
    if k > L:
        raise ValueError('model_init has more effects than L')
    V = np.array(V_default, dtype=np.float64)
    if V0 is not None:
        V[:k] = V0

    def pad(m, fill):
        return np.vstack([m, np.full((L - k, p), fill)]) if k < L else m
    out = dict(alpha=pad(alpha, 1.0 / p), mu=pad(mu, 0.0), mu2=pad(mu2, 0.0), V=V, sigma2=None)
    s2 = _get(init, 'sigma2')
    if estimate_residual_variance and s2 is not None:
        out['sigma2'] = float(s2)
    return out


# --------------------------------------------------------------------------
# the engine
# --------------------------------------------------------------------------
def _fit_ss(A, kind, g, cm, mult, Xty, d, yty, n, var_y, pi, add_null, p, L, scaled_prior_variance,
            residual_variance, estimate_residual_variance, lower, upper, estimate_prior_variance,
            estimate_prior_method, check_null_threshold, prior_tol, max_iter, tol, model_init, nthreads):
    """IBSS for T traits.  A: pd x pd symmetric ('sym') or n x pd Fortran-ordered ('factor');
    Xty, d: p x T;  g: None, pd or pd x T;  mult, yty, n, var_y: T.  Returns T raw dicts."""
    lib = _lib()
    T = Xty.shape[1]
    L = int(min(L, p))
    tol = 1e-4 if tol is None else float(tol)
    if tol < 0 or prior_tol < 0:
        raise ValueError('tol and prior_tol must be non-negative.')
    if estimate_prior_variance and estimate_prior_method not in _METHODS:
        raise ValueError("estimate_prior_method must be one of 'optim', 'EM', 'simple'")
    sigma2 = np.array(var_y, dtype=np.float64) if residual_variance is None else \
        np.resize(np.asarray(residual_variance, dtype=np.float64), T).copy()
    if not np.all(np.isfinite(sigma2)) or np.any(sigma2 <= 0):
        raise ValueError('Residual variance sigma2 must be positive (is your var(Y) zero?).')
    spv = np.asarray(scaled_prior_variance, dtype=np.float64)
    V = np.empty((T, L))
    for t in range(T):
        V[t] = np.resize(spv * var_y[t], L)
    Lp = (T, L, p)
    alpha, mu, mu2, lbfv = np.empty(Lp), np.empty(Lp), np.empty(Lp), np.empty(Lp)
    warm = None
    if model_init is not None:
        inits = model_init if isinstance(model_init, (list, tuple)) else [model_init] * T
        warm = np.zeros(T, dtype=np.int32)
        for t in range(T):
            it = _init_fields(inits[t], L, p, V[t], estimate_residual_variance)
            if it is None:
                continue
            V[t] = it['V']
            if it['sigma2'] is not None:
                sigma2[t] = it['sigma2']
            alpha[t], mu[t], mu2[t] = it['alpha'], it['mu'], it['mu2']
            warm[t] = 1
        if not warm.any():
            warm = None
    lbf, KL = np.empty((T, L)), np.empty((T, L))
    XtXr, elbo = np.empty((T, p)), np.empty((T, max(int(max_iter), 1)))
    niter, conv = np.zeros(T, dtype=np.int32), np.zeros(T, dtype=np.int32)
    nprod, nser = np.zeros(T), np.zeros(T)
    f8 = np.float64
    Xty_t, d_t = np.ascontiguousarray(Xty.T, dtype=f8), np.ascontiguousarray(d.T, dtype=f8)
    g_t, g_per = None, 0
    if g is not None:
        g = np.asarray(g, dtype=f8)
        g_per = int(g.ndim == 2 and g.shape[1] > 1)
        g_t = np.ascontiguousarray(g.T if g.ndim == 2 else g)
    cm_t = None if cm is None else np.ascontiguousarray(cm, dtype=f8)
    mult_t = np.ascontiguousarray(mult, dtype=f8)
    yty_t, n_t = np.ascontiguousarray(yty, dtype=f8), np.ascontiguousarray(n, dtype=f8)
    lo = np.resize(np.asarray(lower, dtype=f8), T).copy()
    hi = np.resize(np.asarray(upper, dtype=f8), T).copy()
    pi = np.ascontiguousarray(pi, dtype=f8)
    nrow, pd = (A.shape[0], A.shape[1])
    P = build.ptr
    rc = lib.fsg_susie_ibss(P(A), 0 if kind == 'sym' else 1, nrow, pd, p, L, T, P(mult_t), P(g_t), g_per,
                            P(cm_t), P(Xty_t), P(d_t), P(pi), P(yty_t), P(n_t), P(lo), P(hi),
                            _METHODS[estimate_prior_method] if estimate_prior_variance else 0,
                            int(bool(estimate_residual_variance)), int(max_iter), tol,
                            float(check_null_threshold), int(nthreads), 0, float('nan'), P(warm),
                            P(alpha), P(mu), P(mu2), P(lbfv), P(V), P(lbf), P(KL), P(sigma2), P(XtXr),
                            P(elbo), P(niter), P(conv), P(nprod), P(nser))
    if rc == 2:
        raise MemoryError('SuSiE: out of memory')
    if rc:
        raise ValueError('SuSiE: dimension mismatch')
    raw = []
    for t in range(T):
        if conv[t] == -1:
            raise SusieError('the ELBO became NA/infinite (trait %d); this usually indicates a '
                             'mismatch between z and R.' % t)
        if conv[t] == -2:
            raise SusieError('the estimated residual variance is negative (trait %d)' % t)
        f = dict(alpha=alpha[t], mu=mu[t], mu2=mu2[t], lbf_variable=lbfv[t], V=V[t], lbf=lbf[t], KL=KL[t],
                 sigma2=float(sigma2[t]), XtXr=XtXr[t], converged=bool(conv[t] == 1), niter=int(niter[t]),
                 elbo=elbo[t, :niter[t]].copy(), n_products=int(nprod[t]), n_ser_evaluations=int(nser[t]))
        if not f['converged']:
            warnings.warn('IBSS algorithm did not converge in %d iterations!' % max_iter)
        nul = f['V'] < prior_tol                                  # trim null effects
        if nul.any():
            f['V'][nul] = 0.0
            f['alpha'][nul] = pi
            for k in ('mu', 'mu2', 'lbf_variable'):
                f[k][nul] = 0.0
            f['lbf'][nul] = 0.0
            f['KL'][nul] = 0.0
        f['pi'] = pi
        f['null_index'] = p - 1 if add_null else -1
        raw.append(f)
    return raw


def _finalize(f, csd, intercept, cs_fun, names, add_null, prior_tol, extra):
    fit = Fit()
    for k in ('alpha', 'mu', 'mu2', 'V', 'KL', 'lbf', 'lbf_variable', 'sigma2', 'pi', 'null_index',
              'converged', 'elbo', 'niter', 'n_products', 'n_ser_evaluations'):
        setattr(fit, k, f[k])
    for k, v in extra.items():
        setattr(fit, k, v)
    fit.scale = csd
    fit.intercept = intercept
    fit.names = None
    if names is not None:
        names = np.asarray(names, dtype=object)
        fit.names = np.append(names, 'null') if add_null and len(names) == len(csd) - 1 else names
    fit.sets = None
    fit.sets = cs_fun(fit)
    fit.pip = get_pip(fit, prior_tol=prior_tol)
    return fit


# --------------------------------------------------------------------------
# credible sets
# --------------------------------------------------------------------------
class _Cov(object):
    """a covariance / cross-product matrix (mult * A) used for purity without copying it"""

    def __init__(self, A, mult=1.0):
        self.A, self.mult = A, float(mult)


def _resolve_n_purity(n_purity, n_samples, n_vars):
    if isinstance(n_purity, str):
        if n_purity != 'auto':
            raise ValueError('n_purity must be "auto" or a number')
        budget = 512.0 * 1024 ** 2
        n_samples = max(1, n_samples)
        cap = min(n_vars, max(500.0, np.sqrt(2e10 / n_samples)), budget / (16.0 * n_samples), np.sqrt(budget / 32.0))
        return max(1, int(np.floor(cap)))
    return max(1, min(n_vars, int(np.floor(n_purity)))) if n_purity > 0 else n_vars


def _purity(pos, X, Xcorr, squared, n_purity, thresh, rng):
    """(min, mean, median) absolute correlation within the set `pos`.  With a finite `thresh`
    a set whose minimum is below it may come back as (min, nan, nan): the caller drops it."""
    if len(pos) == 1:
        return np.ones(3)
    pos = np.ascontiguousarray(pos, dtype=np.int32)
    if isinstance(Xcorr, _Cov):
        A = Xcorr.A
        out = np.empty(3)
        if _lib().fsg_purity_sym(build.ptr(A), A.shape[0], build.ptr(pos), len(pos), float(thresh),
                                 int(squared), Xcorr.mult, float('nan'), build.ptr(out)):
            raise MemoryError('SuSiE: out of memory')
        return out
    if Xcorr is None:
        k = _resolve_n_purity(n_purity, X.shape[0], len(pos))
        if len(pos) > k:
            pos = np.ascontiguousarray(rng.choice(pos, k, replace=False), dtype=np.int32)
        if np.isfinite(thresh) and X.dtype == np.float64 and X.flags.f_contiguous:
            v = ctypes.c_double()
            if _lib().fsg_purity_screen_x(build.ptr(X), X.shape[0], build.ptr(pos), len(pos), float(thresh),
                                          int(squared), ctypes.byref(v)):
                return np.array([v.value, np.nan, np.nan])
        Xs = np.array(X[:, pos], dtype=np.float64)
        Xs -= Xs.mean(0)
        css = np.einsum('ij,ij->j', Xs, Xs)
        with np.errstate(divide='ignore', invalid='ignore'):
            Xs *= np.where(css > 0, 1.0 / np.sqrt(css), 0.0)
        C = Xs.T.dot(Xs)
    else:
        C = np.asarray(Xcorr)[np.ix_(pos, pos)]
    value = np.abs(C[np.triu_indices(len(pos), 1)])
    if squared:
        value = value ** 2
    out = np.array([value.min(), value.mean(), np.median(value)])
    if np.any(np.isnan(out)):
        raise SusieError('purity is NaN: check for constant columns or data issues.')
    return out


def get_cs(fit, X=None, Xcorr=None, coverage=0.95, min_abs_corr=0.5, dedup=True, squared=False,
           n_purity='auto', median_abs_corr=None, seed=0):
    """Credible sets of a fit (susieR::susie_get_cs).  X (n x p genotypes) or Xcorr (p x p
    correlations) is used for purity; without either the sets are not filtered.  A set is
    kept when its minimum absolute correlation is at least min_abs_corr (or its median at
    least median_abs_corr, when that is given).  Returns a Sets object (possibly empty)."""
    if X is not None and Xcorr is not None:
        raise ValueError('Only one of X or Xcorr should be specified')
    alpha, V = fit.alpha, fit.V
    L = alpha.shape[0]
    rng = np.random.RandomState(seed)
    cs, claimed = [], np.empty(L)
    for l in range(L):
        o = np.argsort(-alpha[l], kind='stable')
        k = int(np.sum(np.cumsum(alpha[l][o]) < coverage)) + 1
        s = np.sort(o[:k])
        cs.append(s)
        claimed[l] = alpha[l][s].sum()
    include = np.asarray(V) > 1e-9
    null_index = getattr(fit, 'null_index', -1)
    seen = set()
    for l in range(L):
        key = cs[l].tobytes()
        if len(cs[l]) == 0 or (null_index >= 0 and null_index in cs[l]) or (dedup and key in seen):
            include[l] = False
        if include[l]:              # a dropped (dead) component must not shadow a live one
            seen.add(key)
    idx = np.flatnonzero(include)
    empty = Sets([], None, np.zeros(0, dtype=np.int64), np.zeros(0), coverage, squared)
    if len(idx) == 0:
        return empty
    cs = [cs[l] for l in idx]
    claimed = claimed[idx]
    if X is None and Xcorr is None:
        return Sets(cs, None, idx, claimed, coverage, squared)
    thr = np.nan
    if min_abs_corr is not None and median_abs_corr is None:
        thr = min_abs_corr ** 2 if squared else min_abs_corr
    purity = np.array([_purity(s, X, Xcorr, squared, n_purity, thr, rng) for s in cs])
    keep = np.zeros(len(cs), dtype=bool)
    active = False
    with np.errstate(invalid='ignore'):
        if min_abs_corr is not None:
            keep |= purity[:, 0] >= (min_abs_corr ** 2 if squared else min_abs_corr)
            active = True
        if median_abs_corr is not None:
            keep |= purity[:, 2] >= (median_abs_corr ** 2 if squared else median_abs_corr)
            active = True
    if not active:
        keep[:] = True
    pure = np.flatnonzero(keep)
    if len(pure) == 0:
        return empty
    col = 0 if min_abs_corr is not None else (2 if median_abs_corr is not None else 0)
    order = pure[np.argsort(-purity[pure, col], kind='stable')]
    return Sets([cs[i] for i in order], purity[order], idx[order], claimed[order], coverage, squared)


def get_pip(fit, prune_by_cs=False, prior_tol=1e-9):
    """posterior inclusion probability of every variant (the null variable is left out)"""
    alpha = fit.alpha
    if getattr(fit, 'null_index', -1) >= 0:
        alpha = np.delete(alpha, fit.null_index, axis=1)
    include = np.flatnonzero(np.asarray(fit.V) > prior_tol)
    if prune_by_cs:
        sets = getattr(fit, 'sets', None)
        include = np.intersect1d(include, sets.cs_index) if sets is not None and len(sets) else include[:0]
    if len(include) == 0:
        return np.zeros(alpha.shape[1])
    return 1.0 - np.prod(1.0 - alpha[include], axis=0)


# --------------------------------------------------------------------------
# sufficient statistics / summary statistics
# --------------------------------------------------------------------------
def _traits(x, name):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        return x, True
    if x.ndim != 1:
        raise ValueError(name + ' must be a vector or a matrix with one column per trait')
    return x[:, None], False


def _sym_checked(M, name, check=True):
    M = np.asarray(M)
    if M.dtype != np.float64 or not (M.flags.c_contiguous or M.flags.f_contiguous):
        M = np.ascontiguousarray(M, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(name + ' must be a square matrix.')
    if check and not _lib().fsg_is_symmetric(build.ptr(M), M.shape[0]):
        warnings.warn('%s is not symmetric; using (%s + %s.T)/2.' % (name, name, name))
        M = (M + M.T) / 2
    return M


def _ss_core(A, kind, g0, cm, mult, diagA, Xty, yty, n, multi, names, X_colmeans, y_mean, L, standardize,
             scaled_prior_variance, residual_variance, prior_weights, null_weight, model_init,
             estimate_residual_variance, lower, upper, estimate_prior_variance, estimate_prior_method,
             check_null_threshold, prior_tol, max_iter, tol, coverage, min_abs_corr, median_abs_corr,
             n_purity, nthreads, seed):
    """Shared back end of susie_ss / susie_rss.
    XtX_t = mult_t G_t A G_t ('sym') or mult_t G_t Xc'Xc G_t ('factor'), G_t = diag(g0[:, t])
    (g0 None = identity);  diagA = diag(A) or the centred column sums of squares of the factor."""
    pd, T = Xty.shape
    pi, add_null, p = _priors(prior_weights, null_weight, pd)
    mult = np.asarray(mult, dtype=np.float64)
    if g0 is None:
        dX = np.outer(diagA, mult)
        gm = None
    else:
        gm = g0 if g0.ndim == 2 else np.repeat(g0[:, None], T, axis=1)
        dX = gm * diagA[:, None] * gm * mult
    if standardize:
        csd = np.sqrt(dX / (n - 1.0))
        csd[csd == 0] = 1.0
        Xty = Xty / csd
        d = dX / csd / csd
        g = 1.0 / csd if gm is None else gm / csd
        if np.all(g == 1):
            g = None
        elif T == 1 or np.all(g == g[:, :1]):
            g = np.ascontiguousarray(g[:, 0])
    else:
        csd = np.ones((pd, T))
        d = dX
        g = g0
    colmeans = None
    if X_colmeans is not None:
        colmeans = np.resize(np.asarray(X_colmeans, dtype=np.float64), pd) if np.ndim(X_colmeans) == 0 else \
            np.asarray(X_colmeans, dtype=np.float64)
        if len(colmeans) != pd:
            raise ValueError('The length of X_colmeans does not agree with the number of variables.')
    if add_null:
        zero = np.zeros((1, T))
        Xty, d, csd = np.vstack([Xty, zero]), np.vstack([d, zero]), np.vstack([csd, zero + 1.0])
        if colmeans is not None:
            colmeans = np.append(colmeans, 0.0)
    var_y = yty / (n - 1.0)
    raw = _fit_ss(A, kind, g, cm, mult, Xty, d, yty, n, var_y, pi, add_null, p, L, scaled_prior_variance,
                  residual_variance, estimate_residual_variance, lower, upper, estimate_prior_variance,
                  estimate_prior_method, check_null_threshold, prior_tol, max_iter, tol, model_init, nthreads)
    src = dict(Xcorr=_Cov(A, mult[0])) if kind == 'sym' else dict(X=A)

    def cs_fun(fit):
        if coverage is None or (min_abs_corr is None and median_abs_corr is None):
            return None
        return get_cs(fit, coverage=coverage, min_abs_corr=min_abs_corr, median_abs_corr=median_abs_corr,
                      n_purity=n_purity, seed=seed, **src)
    y_mean = np.resize(np.asarray(np.nan if y_mean is None else y_mean, dtype=np.float64), T)
    fits = []
    for t in range(T):
        f = raw[t]
        b = (f['alpha'] * f['mu']).sum(0)
        icpt = np.nan if colmeans is None else y_mean[t] - np.sum(colmeans * (b / csd[:, t]))
        fits.append(_finalize(f, csd[:, t].copy(), icpt, cs_fun, names, add_null, prior_tol, dict(XtXr=f['XtXr'])))
    return fits if multi else fits[0]


def susie_ss(XtX, Xty, yty, n, L=10, X_colmeans=None, y_mean=None, maf=None, maf_thresh=0, standardize=True,
             scaled_prior_variance=0.2, residual_variance=None, prior_weights=None, null_weight=0,
             model_init=None, estimate_residual_variance=True, residual_variance_lowerbound=0,
             residual_variance_upperbound=np.inf, estimate_prior_variance=True, estimate_prior_method='optim',
             check_null_threshold=0, prior_tol=1e-9, max_iter=100, tol=None, coverage=0.95, min_abs_corr=0.5,
             median_abs_corr=None, n_purity='auto', nthreads=0, check_symmetric=True, names=None, seed=0):
    """SuSiE from sufficient statistics X'X, X'y, y'y and n (X and y centred).  Xty may be
    p x T (with yty, n of length T): the T traits are fitted together and a list of fits is
    returned.  XtX is used in place (never copied or rescaled)."""
    Xty, multi = _traits(Xty, 'Xty')
    T = Xty.shape[1]
    n = np.resize(np.asarray(n, dtype=np.float64), T)
    if np.any(n <= 1):
        raise ValueError('n must be greater than 1.')
    XtX = _sym_checked(XtX, 'XtX', check_symmetric)
    if XtX.shape[1] != Xty.shape[0]:
        raise ValueError('The dimension of XtX does not agree with Xty.')
    if maf is not None:
        idx = np.flatnonzero(np.asarray(maf) > maf_thresh)
        XtX = np.ascontiguousarray(XtX[np.ix_(idx, idx)])
        Xty = Xty[idx]
        prior_weights = None if prior_weights is None else np.asarray(prior_weights)[idx]
        if X_colmeans is not None and np.ndim(X_colmeans) > 0:
            X_colmeans = np.asarray(X_colmeans, dtype=np.float64)[idx]
        names = None if names is None else np.asarray(names, dtype=object)[idx]
    if np.isnan(XtX).any():
        raise ValueError('Input XtX matrix contains NAs.')
    if np.isinf(Xty).any():
        raise ValueError('Input Xty contains infinite values.')
    if np.isnan(Xty).any():
        warnings.warn('NA values in Xty are replaced with 0.')
        Xty = np.nan_to_num(Xty)
    yty = np.resize(np.asarray(yty, dtype=np.float64), T)
    return _ss_core(XtX, 'sym', None, None, np.ones(T), np.diag(XtX).copy(), Xty, yty, n, multi, names,
                    X_colmeans, y_mean, min(L, XtX.shape[1]), standardize, scaled_prior_variance,
                    residual_variance, prior_weights, null_weight, model_init, estimate_residual_variance,
                    residual_variance_lowerbound, residual_variance_upperbound, estimate_prior_variance,
                    estimate_prior_method, check_null_threshold, prior_tol, max_iter, tol, coverage,
                    min_abs_corr, median_abs_corr, n_purity, nthreads, seed)


def susie_rss(z=None, R=None, n=None, X=None, bhat=None, shat=None, var_y=None, L=10, maf=None, maf_thresh=0,
              prior_variance=50, scaled_prior_variance=0.2, residual_variance=None, prior_weights=None,
              null_weight=0, standardize=True, estimate_residual_variance=False, z_method='wald',
              estimate_prior_variance=True, estimate_prior_method='optim', check_null_threshold=0,
              prior_tol=1e-9, residual_variance_lowerbound=0, residual_variance_upperbound=np.inf,
              model_init=None, coverage=0.95, min_abs_corr=0.5, median_abs_corr=None, max_iter=50, tol=None,
              n_purity='auto', nthreads=0, check_symmetric=True, names=None, seed=0):
    """SuSiE from summary statistics: z-scores (or bhat, shat) and either the LD matrix R or
    reference genotypes X (rows = reference samples; used as a factor of R when it has fewer
    rows than columns, so no p x p matrix is formed).  z may be p x T with n of length 1 or
    T: the traits are fitted together against the same LD and a list of fits is returned."""
    if z_method not in ('wald', 'score'):
        raise ValueError("z_method must be 'wald' or 'score'")
    if (R is None) == (X is None):
        raise ValueError('Please provide either R (correlation matrix) or X (genotypes), but not both.')
    if z is not None and (bhat is not None or shat is not None):
        raise ValueError('Please provide either z or (bhat, shat), but not both.')
    if z is None:
        if bhat is None or shat is None:
            raise ValueError('Please provide either z or (bhat, shat).')
        bhat, multi = _traits(bhat, 'bhat')
        shat = np.full(bhat.shape, float(shat)) if np.ndim(shat) == 0 else _traits(shat, 'shat')[0]
        if bhat.shape != shat.shape:
            raise ValueError('The lengths of bhat and shat do not agree.')
        if np.isnan(bhat).any() or np.isnan(shat).any():
            raise ValueError('bhat, shat cannot have missing values.')
        if np.any(shat <= 0):
            raise ValueError('shat cannot have zero or negative elements.')
        z = bhat / shat
        z_method = 'wald'
    else:
        z, multi = _traits(z, 'z')
        z = z.copy()
    p, T = z.shape
    if p < 1:
        raise ValueError('Input vector z should have at least one element.')
    if n is not None:
        n = np.resize(np.asarray(n, dtype=np.float64), T)
        if np.any(n <= 1):
            raise ValueError('n must be greater than 1.')
    if var_y is not None:
        var_y = np.resize(np.asarray(var_y, dtype=np.float64), T)
    kind, cm = 'sym', None
    if X is not None:
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != p:
            raise ValueError('The number of columns of X does not agree with the number of z-scores.')
        if X.shape[0] >= X.shape[1] or (var_y is not None and shat is not None):
            with np.errstate(divide='ignore', invalid='ignore'):
                R = np.corrcoef(X, rowvar=False)
            R = np.nan_to_num(np.atleast_2d(R))
            np.fill_diagonal(R, 1.0)
            X = None
        else:
            kind = 'factor'
            X = np.asfortranarray(X, dtype=np.float64)
    if kind == 'sym':
        R = _sym_checked(R, 'R', check_symmetric)
        if R.shape[0] != p:
            raise ValueError('The dimension of R does not agree with the number of z-scores.')
    z[np.isnan(z)] = 0.0
    adj = None
    if n is not None:
        if z_method == 'score':
            adj = np.ones((p, T))
        else:
            adj = (n - 1.0) / (z * z + n - 2.0)
            z = np.sqrt(adj) * z
    if maf is not None:
        idx = np.flatnonzero(np.asarray(maf) > maf_thresh)
        if kind == 'sym':
            R = np.ascontiguousarray(R[np.ix_(idx, idx)])
        else:
            X = np.asfortranarray(X[:, idx])
        z = z[idx]
        shat = None if shat is None else shat[idx]
        adj = None if adj is None else adj[idx]
        prior_weights = None if prior_weights is None else np.asarray(prior_weights)[idx]
        names = None if names is None else np.asarray(names, dtype=object)[idx]
        p = z.shape[0]
    if kind == 'sym':
        A, diagA, g_base = R, np.diag(R).copy(), None
    else:
        # columns centred and scaled to unit norm, without copying X
        A = X
        nr = X.shape[0]
        cm = X.mean(0)
        css = np.maximum(np.einsum('ij,ij->j', X, X) - nr * cm * cm, 0.0)
        sds = np.sqrt(css / nr)
        sds[sds < np.finfo(float).eps] = 1.0
        g_base = 1.0 / (sds * np.sqrt(nr))
        diagA = css
    if n is None:
        # without n the implicit assumption is that n is large and the effects are small
        Xty, yty, nn, mult, g0 = z, np.ones(T), np.full(T, 2.0), np.ones(T), g_base
        scaled_prior_variance = prior_variance
    elif shat is not None and var_y is not None:
        XtXdiag = var_y * adj / shat ** 2
        Xty = var_y * z * np.sqrt(adj) / shat
        yty, nn, mult, g0 = (n - 1.0) * var_y, n, np.ones(T), np.sqrt(XtXdiag)
    else:
        # z (without shat) is on the unit-variance scale: var_y has no effect-size scale to
        # set here and is ignored, as in susieR (it used to rescale yty alone)
        Xty = np.sqrt(n - 1.0) * z
        yty = (n - 1.0) * np.ones(T)
        nn, mult, g0 = n, n - 1.0, g_base
    return _ss_core(A, kind, g0, cm, mult, diagA, Xty, np.resize(yty, T).astype(np.float64), nn, multi, names,
                    None, None, min(L, p), standardize, scaled_prior_variance, residual_variance,
                    prior_weights, null_weight, model_init, estimate_residual_variance,
                    residual_variance_lowerbound, residual_variance_upperbound, estimate_prior_variance,
                    estimate_prior_method, check_null_threshold, prior_tol, max_iter, tol, coverage,
                    min_abs_corr, median_abs_corr, n_purity, nthreads, seed)


# --------------------------------------------------------------------------
# individual-level data
# --------------------------------------------------------------------------
def susie(X, y, L=10, scaled_prior_variance=0.2, residual_variance=None, prior_weights=None, null_weight=0,
          standardize=True, intercept=True, estimate_residual_variance=True, estimate_prior_variance=True,
          estimate_prior_method='optim', check_null_threshold=0, prior_tol=1e-9,
          residual_variance_upperbound=np.inf, model_init=None, coverage=0.95, min_abs_corr=0.5,
          median_abs_corr=None, max_iter=100, tol=None, residual_variance_lowerbound=None, n_purity='auto',
          gram='auto', nthreads=0, names=None, seed=0):
    """SuSiE from genotypes X (n x p) and phenotype y (n, or n x T for T traits fitted
    together: a list of fits is returned).  X is never copied or rescaled when it is a
    Fortran-ordered float64 array (centring and scaling are applied implicitly).
    gram: 'auto' forms the p x p cross-product once when n >= p and otherwise works with X
    directly; 'never' / 'always' force one or the other (the fitted model is the same)."""
    if gram not in ('auto', 'never', 'always'):
        raise ValueError("gram must be 'auto', 'never' or 'always'")
    X = np.asarray(X)
    if X.dtype != np.float64:
        X = np.asarray(X, dtype=np.float64)
    if np.isnan(X).any():
        raise ValueError('X contains NA values.')
    Y, multi = _traits(y, 'y')
    if np.isnan(Y).any():
        raise ValueError('Input y must not contain missing values.')
    n, pd = X.shape
    T = Y.shape[1]
    if Y.shape[0] != n:
        raise ValueError('X and y have different numbers of rows')
    mean_y = Y.mean(0)
    var_y = Y.var(0, ddof=1)
    lower = var_y / 1e4 if residual_variance_lowerbound is None else residual_variance_lowerbound
    if intercept:
        Y = Y - mean_y
    xbar = X.mean(0)
    s2 = np.maximum((np.einsum('ij,ij->j', X, X) - n * xbar * xbar) / (n - 1.0), 0.0)
    sdx = np.sqrt(s2)
    cm = xbar if intercept else np.zeros(pd)
    csd = np.where(sdx == 0, 1.0, sdx) if standardize else np.ones(pd)
    d = (n * xbar * xbar + (n - 1.0) * sdx * sdx - n * cm * cm) / csd ** 2
    Xty = X.T.dot(Y) / csd[:, None] - np.outer(cm / csd, Y.sum(0))
    yty = np.einsum('ij,ij->j', Y, Y)
    pi, add_null, p = _priors(prior_weights, null_weight, pd)
    g = None if np.all(csd == 1) else 1.0 / csd
    if gram == 'always' or (gram == 'auto' and n >= pd):
        A = X.T.dot(X)
        if intercept:
            A -= n * np.outer(cm, cm)
        kind, cmo = 'sym', None
    else:
        A = np.asfortranarray(X)
        kind, cmo = 'factor', (cm if intercept else None)
    dm = np.repeat(d[:, None], T, axis=1)
    csdo = csd
    if add_null:
        Xty, dm = np.vstack([Xty, np.zeros((1, T))]), np.vstack([dm, np.zeros((1, T))])
        csdo, cm = np.append(csd, 1.0), np.append(cm, 0.0)
    raw = _fit_ss(A, kind, g, cmo, np.ones(T), Xty, dm, yty, np.full(T, float(n)), var_y, pi, add_null, p, L,
                  scaled_prior_variance, residual_variance, estimate_residual_variance, lower,
                  residual_variance_upperbound, estimate_prior_variance, estimate_prior_method,
                  check_null_threshold, prior_tol, max_iter, tol, model_init, nthreads)
    Xp = A if kind == 'factor' else X

    def cs_fun(fit):
        if coverage is None or (min_abs_corr is None and median_abs_corr is None):
            return None
        return get_cs(fit, X=Xp, coverage=coverage, min_abs_corr=min_abs_corr,
                      median_abs_corr=median_abs_corr, n_purity=n_purity, seed=seed)
    fits = []
    for t in range(T):
        f = raw[t]
        b = (f['alpha'] * f['mu']).sum(0)
        bs = (b / csdo)[:pd]
        Xr = X.dot(bs) - np.sum(cm[:pd] * bs)
        icpt = mean_y[t] - np.sum(cm * (b / csdo)) if intercept else 0.0
        fits.append(_finalize(f, csdo.copy(), icpt, cs_fun, names, add_null, prior_tol,
                              dict(Xr=Xr, fitted=Xr + mean_y[t] if intercept else Xr)))
    return fits if multi else fits[0]
