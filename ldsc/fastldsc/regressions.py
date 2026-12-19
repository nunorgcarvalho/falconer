"""
LD Score regression estimators (h2, partitioned h2, genetic covariance, rg).

Same estimators, weights, two-step procedure and block jackknife as
ldscore/regressions.py + jackknife.py + irwls.py of LDSC; the difference is in how
the work is organised:

  * the design matrix of a trait is never materialised: the (weighted) block sums
    X'X and X'y are accumulated block by block straight from the shared reference
    LD Score matrix, using the rows the trait has (see `block_values_ref`);
  * the leave-one-block-out solves are batched;
  * the 1-annotation path (two-step estimator, used for h2 and rg) works on plain
    vectors.
"""
from collections import namedtuple

import math

import numpy as np

from . import kernel
from .util import remove_brackets, s_fmt as s

JK = namedtuple('JK', ['est', 'jknife_se', 'jknife_est', 'jknife_var', 'jknife_cov',
                       'delete_values', 'separators'])


# --------------------------------------------------------------------------
# block jackknife
# --------------------------------------------------------------------------
def get_separators(N, n_blocks):
    return np.floor(np.linspace(0, N, n_blocks + 1)).astype(int)


def update_separators(s_, ii):
    '''s_ are separators with ii masked. Returns unmasked separators.'''
    maplist = np.arange(len(ii))[ii]
    t = maplist[s_[1:-1]]
    return np.hstack(((0), t, (len(ii))))


def jknife_stats(pseudovalues):
    n_blocks = pseudovalues.shape[0]
    jknife_cov = np.atleast_2d(np.cov(pseudovalues.T, ddof=1) / n_blocks)
    jknife_var = np.atleast_2d(np.diag(jknife_cov))
    jknife_se = np.atleast_2d(np.sqrt(jknife_var))
    jknife_est = np.atleast_2d(np.mean(pseudovalues, axis=0))
    return jknife_est, jknife_var, jknife_se, jknife_cov


def jknife_from_blocks(xty, xtx, separators):
    '''Whole-data estimate and delete-one-block estimates from per-block X'y, X'X.'''
    n_blocks, p = xty.shape
    xty_tot = np.sum(xty, axis=0)
    xtx_tot = np.sum(xtx, axis=0)
    est = np.linalg.solve(xtx_tot, xty_tot).reshape((1, p))
    delete_values = np.linalg.solve(xtx_tot[None, :, :] - xtx,
                                    (xty_tot[None, :] - xty)[:, :, None])[:, :, 0]
    pseudo = n_blocks * est - (n_blocks - 1) * delete_values
    je, jv, jse, jc = jknife_stats(pseudo)
    return JK(est, jse, je, jv, jc, delete_values, separators)


def block_values(x, y, separators):
    '''Per-block X'y and X'X of a (weighted) design matrix x (n, p) and response y (n,).'''
    n_blocks = len(separators) - 1
    p = x.shape[1]
    xtx = np.zeros((n_blocks, p, p))
    xty = np.zeros((n_blocks, p))
    for i in range(n_blocks):
        xb = x[separators[i]:separators[i + 1]]
        xty[i] = np.dot(xb.T, y[separators[i]:separators[i + 1]])
        xtx[i] = np.dot(xb.T, xb)
    return xty, xtx


def _fill_design_chunk(X, rows, extra, N, Nbar, wn, add_intercept, a, b, buf):
    '''Fill buf[:b-a, :p] with rows a:b of the weighted design matrix (single pass).'''
    nb = b - a
    pe = 0 if extra is None else extra.shape[1]
    px = 0 if X is None else X.shape[1]
    nl = pe + px
    xb = buf[:nb]
    if pe:
        xb[:, :pe] = extra[a:b]
    if px:
        if rows is None:
            xb[:, pe:nl] = X[a:b]
        else:
            r = rows[a:b]
            if nb > 0 and r[-1] - r[0] == nb - 1:
                xb[:, pe:nl] = X[r[0]:r[0] + nb]
            else:
                np.take(X, r, axis=0, out=xb[:, pe:nl])
    scale = (N[a:b] / Nbar) * wn[a:b]
    xb[:, :nl] *= scale[:, None]
    if add_intercept:
        xb[:, nl] = wn[a:b]
    return xb


def block_values_ref(X, rows, extra, N, Nbar, wn, y, add_intercept, separators):
    '''
    Per-block X'y and X'X for the weighted regression of one trait, read directly from
    the shared reference matrix.

    Row k of the trait's design matrix is
        [ extra[k, :], X[rows[k], :] ] * N[k] / Nbar   (+ a column of ones)
    multiplied by wn[k] (the normalised square-root weights); y is multiplied by wn too.
    Only one jackknife block of that matrix exists at a time (it fits in cache), and
    blocks whose rows are consecutive in X are read without a gather.
    '''
    n_blocks = len(separators) - 1
    pe = 0 if extra is None else extra.shape[1]
    px = 0 if X is None else X.shape[1]
    p = pe + px + (1 if add_intercept else 0)
    xtx = np.zeros((n_blocks, p, p))
    xty = np.zeros((n_blocks, p))
    max_nb = int(np.max(np.diff(separators))) if n_blocks > 0 else 0
    buf = np.empty((max_nb, p))
    yw = y * wn
    for i in range(n_blocks):
        a, b = separators[i], separators[i + 1]
        xb = _fill_design_chunk(X, rows, extra, N, Nbar, wn, add_intercept, a, b, buf)
        xty[i] = np.dot(xb.T, yw[a:b])
        xtx[i] = np.dot(xb.T, xb)
    return xty, xtx


def block_values_ref_batch(X, rows, N_list, Nbar_list, wn_list, y_list, add_intercept, separators):
    '''
    Per-block X'y and X'X for T traits sharing the same (X, rows, separators), reading
    each jackknife block of X into cache once for all T traits.
    Returns (xty_list, xtx_list), each a list of T arrays.
    '''
    n_blocks = len(separators) - 1
    T = len(y_list)
    px = X.shape[1]
    p = px + (1 if add_intercept else 0)
    xtx_all = [np.zeros((n_blocks, p, p)) for _ in range(T)]
    xty_all = [np.zeros((n_blocks, p)) for _ in range(T)]
    max_nb = int(np.max(np.diff(separators))) if n_blocks > 0 else 0
    x_raw = np.empty((max_nb, px))
    xb_buf = np.empty((max_nb, p))
    yw_list = [y_list[t] * wn_list[t] for t in range(T)]
    scale_list = [(N_list[t] / Nbar_list[t]) * wn_list[t] for t in range(T)]
    for i in range(n_blocks):
        a, b = separators[i], separators[i + 1]
        nb = b - a
        if rows is None:
            xblk = X[a:b]
        else:
            r = rows[a:b]
            if nb > 0 and r[-1] - r[0] == nb - 1:
                xblk = X[r[0]:r[0] + nb]
            else:
                xblk = x_raw[:nb]
                np.take(X, r, axis=0, out=xblk)
        xb = xb_buf[:nb]
        for t in range(T):
            np.multiply(xblk, scale_list[t][a:b, None], out=xb[:, :px])
            if add_intercept:
                xb[:, px] = wn_list[t][a:b]
            xty_all[t][i] = np.dot(xb.T, yw_list[t][a:b])
            xtx_all[t][i] = np.dot(xb.T, xb)
    return xty_all, xtx_all


def ratio_jackknife(est, numer_delete_values, denom_delete_values):
    n_blocks = numer_delete_values.shape[0]
    pseudo = n_blocks * est - (n_blocks - 1) * numer_delete_values / denom_delete_values
    return (est,) + jknife_stats(pseudo)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def p_z_norm(est, se):
    try:
        with np.errstate(divide='raise', invalid='raise'):
            Z = est / se
    except (FloatingPointError, ZeroDivisionError):
        Z = float('inf')
    try:
        from scipy.stats import chi2
        P = chi2.sf(Z ** 2, 1, loc=0, scale=1)
    except ImportError:  # chi-square(1) survival function
        P = math.erfc(abs(float(Z)) / math.sqrt(2.0))
    return P, Z


def h2_obs_to_liab(h2_obs, P, K):
    if np.isnan(P) and np.isnan(K):
        return h2_obs
    if K <= 0 or K >= 1:
        raise ValueError('K must be in the range (0,1)')
    if P <= 0 or P >= 1:
        raise ValueError('P must be in the range (0,1)')
    from scipy.stats import norm
    thresh = norm.isf(K)
    conversion_factor = K ** 2 * (1 - K) ** 2 / (P * (1 - P) * norm.pdf(thresh) ** 2)
    return h2_obs * conversion_factor


def gencov_obs_to_liab(gencov_obs, P1, P2, K1, K2):
    c1 = c2 = 1
    if P1 is not None and K1 is not None:
        c1 = np.sqrt(h2_obs_to_liab(1, P1, K1))
    if P2 is not None and K2 is not None:
        c2 = np.sqrt(h2_obs_to_liab(1, P2, K2))
    return gencov_obs * c1 * c2


def _wnorm(w):
    '''IRWLS._weight: weights (already on the sqrt scale) normalised to sum to one.'''
    if np.any(w <= 0):
        raise ValueError('Weights must be > 0')
    return w / float(np.sum(w))


def _solve_normal_eq(G, rhs):
    '''Solve symmetric PSD normal equations G @ c = rhs via diagonally equilibrated
    Cholesky.  Returns (p, 1) solution, or None if G is singular or ill-conditioned
    (in which case callers fall back to np.linalg.lstsq).'''
    p = G.shape[0]
    d = np.sqrt(np.maximum(np.diag(G), 0.0))
    if not (np.all(d > 0.0) and np.all(np.isfinite(d))):
        return None
    inv_d = 1.0 / d
    Gs = (G * inv_d[:, None]) * inv_d[None, :]
    try:
        L = np.linalg.cholesky(Gs)
    except np.linalg.LinAlgError:
        return None
    if np.min(np.diag(L)) < 1e-6:
        return None
    from scipy.linalg import cho_solve
    if p > 1:
        from scipy.linalg import lapack
        rcond, info = lapack.dtrcon(L, norm='1', uplo='L', diag='N')
        if info != 0 or rcond < 1e-6:
            return None
    cs = cho_solve((L, True), rhs * inv_d, check_finite=False)
    return (cs * inv_d)[:, None]


def _wls(x, y, w):
    '''Weighted least squares via chunked normal equations + equilibrated Cholesky
    (falls back to np.linalg.lstsq if ill-conditioned).'''
    wn = _wnorm(w)
    n, p = x.shape
    chunk = 32768
    G = np.zeros((p, p), dtype=np.float64)
    rhs = np.zeros(p, dtype=np.float64)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        wa = wn[a:b]
        xw = x[a:b] * wa[:, None]
        G += np.dot(xw.T, xw)
        rhs += np.dot(xw.T, y[a:b] * wa)
    sol = _solve_normal_eq(G, rhs)
    if sol is not None:
        return (sol, np.empty(0), p, None)
    return np.linalg.lstsq(x * wn[:, None], (y * wn)[:, None], rcond=None)


def _irwls_total(reg, x, M, Nbar, intercept):
    '''(total h2 or genetic covariance, intercept) of one WLS fit x, for the IRWLS weights.

    The coefficients are those of the N/Nbar-scaled annotations, then the intercept when it is
    estimated: total = sum_k M_k coef_k / Nbar.  LDSC used M_tot * coef_0 / Nbar and took
    coef_1 as the intercept, which is right only for one annotation.'''
    coef = np.ravel(x[0])
    k = len(coef) - (1 if intercept is None else 0)
    Mk = getattr(reg, '_M_annot', None)
    if Mk is not None and len(Mk) == k:
        tot = float(np.dot(Mk, coef[:k])) / Nbar
    else:                                   # one annotation (also the two-step first stage)
        tot = M * coef[0] / Nbar
    if intercept is None:
        intercept = coef[k]
    return tot, intercept


def _wls_ref(X, rows, extra, N, Nbar, y, add_intercept, w):
    '''Weighted least squares directly from (X, rows, extra) without materialising
    the full (n, p) design matrix; falls back to lstsq if ill-conditioned.'''
    wn = _wnorm(w)
    n = len(y)
    pe = 0 if extra is None else extra.shape[1]
    px = 0 if X is None else X.shape[1]
    p = pe + px + (1 if add_intercept else 0)
    chunk = min(n, 16384)
    buf = np.empty((chunk, p))
    G = np.zeros((p, p), dtype=np.float64)
    rhs = np.zeros(p, dtype=np.float64)
    yw = y * wn
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        xb = _fill_design_chunk(X, rows, extra, N, Nbar, wn, add_intercept, a, b, buf)
        G += np.dot(xb.T, xb)
        rhs += np.dot(xb.T, yw[a:b])
    sol = _solve_normal_eq(G, rhs)
    if sol is not None:
        return (sol, np.empty(0), p, None)
    x = LD_Score_Regression._design(X, rows, extra, N, Nbar)
    if add_intercept:
        x = np.column_stack((x, np.ones(n)))
    return np.linalg.lstsq(x * wn[:, None], yw[:, None], rcond=None)


def hsq_weights(ld, w_ld, N, M, hsq, intercept=None):
    M = float(M)
    if intercept is None:
        intercept = 1
    hsq = max(hsq, 0.0)
    hsq = min(hsq, 1.0)
    ld = np.fmax(ld, 1.0)
    w_ld = np.fmax(w_ld, 1.0)
    c = hsq * N / M
    het_w = 1.0 / (2 * np.square(intercept + np.multiply(c, ld)))
    oc_w = 1.0 / w_ld
    return np.multiply(het_w, oc_w)


def gencov_weights(ld, w_ld, N1, N2, M, h1, h2, rho_g, intercept_gencov=None,
                   intercept_hsq1=None, intercept_hsq2=None):
    M = float(M)
    if intercept_gencov is None:
        intercept_gencov = 0
    if intercept_hsq1 is None:
        intercept_hsq1 = 1
    if intercept_hsq2 is None:
        intercept_hsq2 = 1
    h1, h2 = max(h1, 0.0), max(h2, 0.0)
    h1, h2 = min(h1, 1.0), min(h2, 1.0)
    rho_g = min(rho_g, 1.0)
    rho_g = max(rho_g, -1.0)
    ld = np.fmax(ld, 1.0)
    w_ld = np.fmax(w_ld, 1.0)
    a = np.multiply(N1, h1 * ld) / M + intercept_hsq1
    b = np.multiply(N2, h2 * ld) / M + intercept_hsq2
    sqrt_n1n2 = np.sqrt(np.multiply(N1, N2))
    c = np.multiply(sqrt_n1n2, rho_g * ld) / M + intercept_gencov
    with np.errstate(divide='raise', invalid='raise'):
        try:
            het_w = 1.0 / (np.multiply(a, b) + np.square(c))
        except FloatingPointError:
            raise FloatingPointError('Why did you set hsq intercept <= 0?')
    oc_w = 1.0 / w_ld
    return np.multiply(het_w, oc_w)


# --------------------------------------------------------------------------
# regression
# --------------------------------------------------------------------------
class LD_Score_Regression(object):
    '''
    y, w, N : (n,) response, weight LD Score, sample size
    X, rows : reference LD Scores are X[rows] (rows=None: all rows of X)
    extra   : optional (n, k) LD Score columns placed before X's (used by --h2-cts)
    M       : (1, n_annot)
    '''

    def __init__(self, y, X, rows, w, N, M, n_blocks, intercept=None, step1_ii=None,
                 old_weights=False, extra=None, x_tot=None):
        # LDSC runs with np.seterr(divide='raise', invalid='raise'): e.g. a negative
        # weight is an error (FloatingPointError), not a NaN result.
        with np.errstate(divide='raise', invalid='raise'):
            self._fit(y, X, rows, w, N, M, n_blocks, intercept, step1_ii, old_weights, extra, x_tot)

    def _fit(self, y, X, rows, w, N, M, n_blocks, intercept, step1_ii, old_weights, extra, x_tot):
        n_snp = len(y)
        pe = 0 if extra is None else extra.shape[1]
        self.n_annot = n_annot = X.shape[1] + pe
        if M.shape != (1, n_annot):
            raise ValueError('M must have shape (1, n_annot).')
        M_tot = float(np.sum(M))
        self._M_annot = np.asarray(M, dtype=np.float64).ravel()   # for the IRWLS weight updates
        if x_tot is None:
            x_tot = self.row_sums(X, rows, extra)
        self.constrain_intercept = intercept is not None
        self.intercept = intercept
        self.n_blocks = n_blocks
        tot_agg = self.aggregate(y, x_tot, N, M_tot, intercept)
        initial_w = self._update_weights(x_tot, w, N, M_tot, tot_agg, intercept)
        Nbar = np.mean(N)  # keep condition number low
        if not self.constrain_intercept:
            yp = y
        else:
            yp = y - intercept
            self.intercept_se = 'NA'
        self.twostep_filtered = None
        if step1_ii is not None and self.constrain_intercept:
            raise ValueError('twostep is not compatible with constrain_intercept.')
        elif step1_ii is not None and n_annot > 1:
            raise ValueError('twostep not compatible with partitioned LD Score yet.')
        elif step1_ii is not None:
            x = self._design(X, rows, extra, N, Nbar)[:, 0]  # (n,) N-scaled LD Score
            n1 = np.sum(step1_ii)
            self.twostep_filtered = n_snp - n1
            x1 = np.column_stack((x[step1_ii], np.ones(n1)))
            yp1, w1, N1, initial_w1 = yp[step1_ii], w[step1_ii], N[step1_ii], initial_w[step1_ii]
            step1_jknife = self._irwls(
                x1, yp1, lambda a: self._update_func(a, x1[:, 0], w1, N1, M_tot, Nbar, ii=step1_ii),
                n_blocks, initial_w1)
            step1_int = step1_jknife.est[0, 1]
            yp = yp - step1_int
            x2 = x[:, None]
            sep = update_separators(step1_jknife.separators, step1_ii)
            step2_jknife = self._irwls(
                x2, yp, lambda a: self._update_func(a, x_tot, w, N, M_tot, Nbar, step1_int),
                n_blocks, initial_w, separators=sep)
            c = np.sum(np.multiply(initial_w, x)) / np.sum(np.multiply(initial_w, np.square(x)))
            jknife = self._combine_twostep_jknives(step1_jknife, step2_jknife, c)
        elif old_weights:
            wn = _wnorm(np.sqrt(initial_w))
            sep = get_separators(n_snp, n_blocks)
            xty, xtx = block_values_ref(X, rows, extra, N, Nbar, wn, yp,
                                        not self.constrain_intercept, sep)
            jknife = jknife_from_blocks(xty, xtx, sep)
        else:
            jknife = self._irwls_ref(
                X, rows, extra, N, Nbar, yp, not self.constrain_intercept,
                lambda a: self._update_func(a, x_tot, w, N, M_tot, Nbar, intercept),
                n_blocks, initial_w)

        self._finish(jknife, M, M_tot, Nbar)

    def _finish(self, jknife, M, M_tot, Nbar):
        n_annot = self.n_annot
        self.coef, self.coef_cov, self.coef_se = self._coef(jknife, Nbar)
        self.cat, self.cat_cov, self.cat_se = self._cat(M, self.coef, self.coef_cov)
        self.tot, self.tot_cov, self.tot_se = self._tot(self.cat, self.cat_cov)
        self.prop, self.prop_cov, self.prop_se = self._prop(jknife, M, Nbar, self.cat, self.tot)
        self.enrichment, self.M_prop = self._enrichment(M, M_tot, self.cat, self.tot)
        if not self.constrain_intercept:
            self.intercept, self.intercept_se = self._intercept(jknife)
        self.jknife = jknife
        self.tot_delete_values = np.dot(jknife.delete_values[:, 0:n_annot], M.T) / Nbar
        self.part_delete_values = jknife.delete_values[:, 0:n_annot] / Nbar
        if not self.constrain_intercept:
            self.intercept_delete_values = jknife.delete_values[:, n_annot]
        self.M = M

    # ---- one LD Score column: everything from single passes in C ---------
    def _fit_1d(self, kind, z1, z2, N1, N2, ld, wld, idx, M, n_blocks, intercept, twostep, wpar):
        '''Same estimator as _fit for n_annot == 1 (IRWLS or two-step + block jackknife),
        computed from per-block weighted sums that fl_reg_pass accumulates directly from
        the reference arrays ld / wld (rows idx) and the trait vectors: no design matrix,
        no weight vectors, no temporaries.  wpar(est, intercept) -> the kernel's weight
        parameters (h | rho, intercept, and for gencov the two h2 and h2 intercepts).'''
        lib = kernel.load()
        ptr = kernel.ptr
        n = len(z1)
        self.n_annot = 1
        M_tot = float(np.sum(M))
        self.constrain_intercept = intercept is not None
        self.intercept = intercept
        self.n_blocks = n_blocks
        self.twostep_filtered = None
        if twostep is not None and self.constrain_intercept:
            raise ValueError('twostep is not compatible with constrain_intercept.')
        prep = np.zeros(4)
        lib.fl_reg_prep(n, ptr(idx), ptr(ld), ptr(N1), ptr(N2), ptr(z1), ptr(z2), kind,
                        float(twostep) if twostep is not None else 0.0, ptr(prep))
        mean_y, Nbar = prep[0] / n, prep[2] / n
        self._mean_y = mean_y
        tot_agg = M_tot * (mean_y - (intercept if intercept is not None
                                     else self.__null_intercept__)) / (prep[1] / n)

        def par(est, icpt, yshift):
            h, ic, h1, h2, i1, i2 = wpar(est, icpt)
            return np.array([M_tot, Nbar, yshift, ic, h, h1, h2, i1, i2], dtype=np.float64)

        def sums(p, bounds, wscaled=0, thr=0.0):
            bounds = np.ascontiguousarray(bounds, dtype=np.int64)
            nb = len(bounds) - 1
            out = np.zeros((nb, 5))
            first = np.zeros(nb + 1, dtype=np.int64)
            if lib.fl_reg_pass(n, ptr(idx), ptr(ld), ptr(wld), ptr(N1), ptr(N2), ptr(z1), ptr(z2),
                               kind, ptr(p), wscaled, thr, nb, ptr(bounds), ptr(out), ptr(first)):
                raise FloatingPointError('invalid value encountered in sqrt')  # weight <= 0
            return out, first

        def solve(t, free):
            if free:
                return np.linalg.solve(np.array([[t[2], t[1]], [t[1], t[0]]]), np.array([t[4], t[3]]))
            return np.array([t[4] / t[2]])

        def jk(out, free, separators):
            nb = out.shape[0]
            if free:
                xtx = np.empty((nb, 2, 2))
                xtx[:, 0, 0], xtx[:, 0, 1], xtx[:, 1, 0], xtx[:, 1, 1] = out[:, 2], out[:, 1], out[:, 1], out[:, 0]
                xty = np.stack([out[:, 4], out[:, 3]], axis=1)
            else:
                xtx = out[:, 2].reshape((nb, 1, 1)).copy()
                xty = out[:, 4].reshape((nb, 1)).copy()
            return jknife_from_blocks(xty, xtx, separators)

        whole = [0, n]
        p0 = par(tot_agg, intercept, 0.0)                    # initial weights (aggregate estimator)
        if twostep is not None:
            thr = float(twostep)
            n1 = int(prep[3])
            self.twostep_filtered = n - n1
            # step 1: SNPs below the threshold, free intercept
            p = p0
            for it in range(2):
                c = solve(sums(p, [0, n1], wscaled=it, thr=thr)[0][0], True)
                p = par(M_tot * c[0] / Nbar, c[1], 0.0)
            sep1 = get_separators(n1, n_blocks)
            out, first = sums(p, sep1, wscaled=1, thr=thr)
            step1 = jk(out, True, sep1)
            step1_int = step1.est[0, 1]
            # step 2: all SNPs, intercept fixed at the step-1 estimate; same blocks
            t0 = sums(par(tot_agg, intercept, step1_int), whole)[0][0]
            p = par(M_tot * (t0[4] / t0[2]) / Nbar, step1_int, step1_int)
            c = solve(sums(p, whole)[0][0], False)
            p = par(M_tot * c[0] / Nbar, step1_int, step1_int)
            step2 = jk(sums(p, first)[0], False, first)
            jknife = self._combine_twostep_jknives(step1, step2, t0[1] / t0[2])
        else:
            free = not self.constrain_intercept
            yshift = 0.0 if free else intercept
            if not free:
                self.intercept_se = 'NA'
            p = par(tot_agg, intercept, yshift)
            for _ in range(2):
                c = solve(sums(p, whole)[0][0], free)
                p = par(M_tot * c[0] / Nbar, c[1] if free else intercept, yshift)
            sep = get_separators(n, n_blocks)
            jknife = jk(sums(p, sep)[0], free, sep)
        self._finish(jknife, M, M_tot, Nbar)

    # ---- pieces -------------------------------------------------------
    @staticmethod
    def row_sums(X, rows, extra):
        x_tot = np.sum(X, axis=1) if rows is None else np.sum(X, axis=1)[rows]
        if extra is not None:
            x_tot = np.sum(extra, axis=1) + x_tot
        return x_tot

    @staticmethod
    def _design(X, rows, extra, N, Nbar):
        x = X if rows is None else X[rows]
        if extra is not None:
            x = np.column_stack((extra, x))
        return np.multiply(N[:, None], x) / Nbar

    @classmethod
    def aggregate(cls, y, x, N, M, intercept=None):
        if intercept is None:
            intercept = cls.__null_intercept__
        num = M * (np.mean(y) - intercept)
        denom = np.mean(np.multiply(x, N))
        return num / denom

    def _irwls(self, x, y, update_func, n_blocks, w, separators=None):
        '''Two rounds of reweighting, then the block jackknife (LDSC's IRWLS.irwls).'''
        w = np.sqrt(w)
        for _ in range(2):
            w = np.sqrt(update_func(_wls(x, y, w)))
        wn = _wnorm(w)
        if separators is None:
            separators = get_separators(len(y), n_blocks)
        n_blk = len(separators) - 1
        p = x.shape[1]
        xtx = np.zeros((n_blk, p, p))
        xty = np.zeros((n_blk, p))
        yw = y * wn
        for i in range(n_blk):
            a, b = separators[i], separators[i + 1]
            xb = x[a:b] * wn[a:b, None]
            xty[i] = np.dot(xb.T, yw[a:b])
            xtx[i] = np.dot(xb.T, xb)
        return jknife_from_blocks(xty, xtx, separators)

    def _irwls_ref(self, X, rows, extra, N, Nbar, y, add_intercept, update_func, n_blocks, w,
                   separators=None):
        '''Two rounds of reweighting + block jackknife directly from (X, rows, extra)
        with zero full-(n, p) copies.'''
        w = np.sqrt(w)
        for _ in range(2):
            w = np.sqrt(update_func(_wls_ref(X, rows, extra, N, Nbar, y, add_intercept, w)))
        wn = _wnorm(w)
        if separators is None:
            separators = get_separators(len(y), n_blocks)
        xty, xtx = block_values_ref(X, rows, extra, N, Nbar, wn, y, add_intercept, separators)
        return jknife_from_blocks(xty, xtx, separators)

    def _coef(self, jknife, Nbar):
        n_annot = self.n_annot
        coef = jknife.est[0, 0:n_annot] / Nbar
        coef_cov = jknife.jknife_cov[0:n_annot, 0:n_annot] / Nbar ** 2
        coef_se = np.sqrt(np.diag(coef_cov))
        return coef, coef_cov, coef_se

    def _cat(self, M, coef, coef_cov):
        cat = np.multiply(M, coef)
        cat_cov = np.multiply(np.dot(M.T, M), coef_cov)
        cat_se = np.sqrt(np.diag(cat_cov))
        return cat, cat_cov, cat_se

    def _tot(self, cat, cat_cov):
        tot = np.sum(cat)
        tot_cov = np.sum(cat_cov)
        return tot, tot_cov, np.sqrt(tot_cov)

    def _prop(self, jknife, M, Nbar, cat, tot):
        n_annot = self.n_annot
        n_blocks = jknife.delete_values.shape[0]
        numer_delete_vals = np.multiply(M, jknife.delete_values[:, 0:n_annot]) / Nbar
        denom_delete_vals = np.sum(numer_delete_vals, axis=1).reshape((n_blocks, 1))
        denom_delete_vals = np.dot(denom_delete_vals, np.ones((1, n_annot)))
        est, _, _, jse, jcov = ratio_jackknife(cat / tot, numer_delete_vals, denom_delete_vals)
        return est, jcov, jse

    def _enrichment(self, M, M_tot, cat, tot):
        M_prop = M / M_tot
        enrichment = np.divide(cat, M) / (tot / M_tot)
        return enrichment, M_prop

    def _intercept(self, jknife):
        n_annot = self.n_annot
        return jknife.est[0, n_annot], jknife.jknife_se[0, n_annot]

    def _combine_twostep_jknives(self, step1_jknife, step2_jknife, c):
        n_blocks, n_annot = step1_jknife.delete_values.shape
        n_annot -= 1
        step1_int = step1_jknife.est[0, n_annot]
        est = np.hstack((step2_jknife.est, np.array(step1_int).reshape((1, 1))))
        delete_values = np.zeros((n_blocks, n_annot + 1))
        delete_values[:, n_annot] = step1_jknife.delete_values[:, n_annot]
        delete_values[:, 0:n_annot] = step2_jknife.delete_values - \
            c * (step1_jknife.delete_values[:, n_annot] - step1_int).reshape((n_blocks, n_annot))
        pseudovalues = n_blocks * est - (n_blocks - 1) * delete_values
        je, jv, jse, jc = jknife_stats(pseudovalues)
        return JK(est, jse, je, jv, jc, delete_values, None)


class Hsq(LD_Score_Regression):
    __null_intercept__ = 1

    def __init__(self, y, X, rows, w, N, M, n_blocks=200, intercept=None, twostep=None,
                 old_weights=False, extra=None, x_tot=None):
        step1_ii = None
        if twostep is not None:
            step1_ii = y < twostep
        LD_Score_Regression.__init__(self, y, X, rows, w, N, M, n_blocks, intercept=intercept,
                                     step1_ii=step1_ii, old_weights=old_weights, extra=extra,
                                     x_tot=x_tot)
        with np.errstate(divide='raise', invalid='raise'):
            self._summarize(y)

    def _summarize(self, y):
        self.mean_chisq = np.mean(y)
        self.lambda_gc = np.median(y) / 0.4549
        if not self.constrain_intercept:
            if self.mean_chisq > 1:
                self.ratio_se = self.intercept_se / (self.mean_chisq - 1)
                self.ratio = (self.intercept - 1) / (self.mean_chisq - 1)
            else:
                self.ratio = 'NA'
                self.ratio_se = 'NA'

    @classmethod
    def fast(cls, z, N, ld, wld, idx, M, n_blocks=200, intercept=None, twostep=None,
             want_lambda=True):
        '''h2 with a single LD Score (see _fit_1d); z = Z scores, ld / wld = reference
        LD Score and weight LD Score vectors, idx = the SNPs' rows in them.'''
        self = cls.__new__(cls)

        def wpar(est, icpt):
            return (min(max(est, 0.0), 1.0), 1.0 if icpt is None else icpt, 0.0, 0.0, 0.0, 0.0)

        with np.errstate(divide='raise', invalid='raise'):
            self._fit_1d(0, z, z, N, None, ld, wld, idx, M, n_blocks, intercept, twostep, wpar)
            self.mean_chisq = self._mean_y
            # the median is only needed for the "Lambda GC" log line
            self.lambda_gc = np.median(z * z) / 0.4549 if want_lambda else float('nan')
            if not self.constrain_intercept:
                if self.mean_chisq > 1:
                    self.ratio_se = self.intercept_se / (self.mean_chisq - 1)
                    self.ratio = (self.intercept - 1) / (self.mean_chisq - 1)
                else:
                    self.ratio = 'NA'
                    self.ratio_se = 'NA'
        return self

    def _update_func(self, x, ref_ld_tot, w_ld, N, M, Nbar, intercept=None, ii=None):
        hsq, icpt = _irwls_total(self, x, M, Nbar, intercept)
        return hsq_weights(ref_ld_tot, w_ld, N, M, hsq, icpt)

    def _update_weights(self, ld, w_ld, N, M, hsq, intercept, ii=None):
        if intercept is None:
            intercept = self.__null_intercept__
        return hsq_weights(ld, w_ld, N, M, hsq, intercept)

    def _overlap_output(self, category_names, overlap_matrix, M_annot, M_tot, print_coefficients):
        import pandas as pd
        from scipy.stats import t as tdist
        n_annot = self.n_annot
        overlap_matrix_prop = np.zeros([n_annot, n_annot])
        for i in range(n_annot):
            overlap_matrix_prop[i, :] = overlap_matrix[i, :] / M_annot
        prop_hsq_overlap = np.dot(overlap_matrix_prop, self.prop.T).reshape((1, n_annot))
        prop_hsq_overlap_var = np.diag(np.dot(np.dot(overlap_matrix_prop, self.prop_cov),
                                              overlap_matrix_prop.T))
        prop_hsq_overlap_se = np.sqrt(np.maximum(0, prop_hsq_overlap_var)).reshape((1, n_annot))
        one_d_convert = lambda x: np.array(x).reshape(np.prod(x.shape))  # noqa: E731
        prop_M_overlap = M_annot / M_tot
        enrichment = prop_hsq_overlap / prop_M_overlap
        enrichment_se = prop_hsq_overlap_se / prop_M_overlap
        overlap_matrix_diff = np.zeros([n_annot, n_annot])
        for i in range(n_annot):
            if not M_tot == M_annot[0, i]:
                overlap_matrix_diff[i, :] = overlap_matrix[i, :] / M_annot[0, i] - \
                    (M_annot - overlap_matrix[i, :]) / (M_tot - M_annot[0, i])
        diff_est = np.dot(overlap_matrix_diff, self.coef)
        diff_cov = np.dot(np.dot(overlap_matrix_diff, self.coef_cov), overlap_matrix_diff.T)
        diff_se = np.sqrt(np.diag(diff_cov))
        diff_p = ['NA' if diff_se[i] == 0 else 2 * tdist.sf(abs(diff_est[i] / diff_se[i]), self.n_blocks)
                  for i in range(n_annot)]
        df = pd.DataFrame({
            'Category': category_names,
            'Prop._SNPs': one_d_convert(prop_M_overlap),
            'Prop._h2': one_d_convert(prop_hsq_overlap),
            'Prop._h2_std_error': one_d_convert(prop_hsq_overlap_se),
            'Enrichment': one_d_convert(enrichment),
            'Enrichment_std_error': one_d_convert(enrichment_se),
            'Enrichment_p': diff_p,
            'Coefficient': one_d_convert(self.coef),
            'Coefficient_std_error': self.coef_se,
            'Coefficient_z-score': one_d_convert(self.coef) / one_d_convert(self.coef_se)
        })
        cols = ['Category', 'Prop._SNPs', 'Prop._h2', 'Prop._h2_std_error', 'Enrichment',
                'Enrichment_std_error', 'Enrichment_p']
        if print_coefficients:
            cols += ['Coefficient', 'Coefficient_std_error', 'Coefficient_z-score']
        return df[cols]

    def summary(self, ref_ld_colnames=None, P=None, K=None, overlap=False):
        if P is not None and K is not None:
            T = 'Liability'
            c = h2_obs_to_liab(1, P, K)
        else:
            T = 'Observed'
            c = 1
        out = ['Total ' + T + ' scale h2: ' + s(c * self.tot) + ' (' + s(c * self.tot_se) + ')']
        if self.n_annot > 1:
            if ref_ld_colnames is None:
                ref_ld_colnames = ['CAT_' + str(i) for i in range(self.n_annot)]
            out.append('Categories: ' + ' '.join(ref_ld_colnames))
            if not overlap:
                out.append(T + ' scale h2: ' + s(c * self.cat))
                out.append(T + ' scale h2 SE: ' + s(c * self.cat_se))
                out.append('Proportion of SNPs: ' + s(self.M_prop))
                out.append('Proportion of h2g: ' + s(self.prop))
                out.append('Enrichment: ' + s(self.enrichment))
                out.append('Coefficients: ' + s(self.coef))
                out.append('Coefficient SE: ' + s(self.coef_se))
        out.append('Lambda GC: ' + s(self.lambda_gc))
        out.append('Mean Chi^2: ' + s(self.mean_chisq))
        if self.constrain_intercept:
            out.append('Intercept: constrained to {C}'.format(C=s(self.intercept)))
        else:
            out.append('Intercept: ' + s(self.intercept) + ' (' + s(self.intercept_se) + ')')
            if self.mean_chisq > 1:
                if self.ratio < 0:
                    out.append('Ratio < 0 (usually indicates GC correction).')
                else:
                    out.append('Ratio: ' + s(self.ratio) + ' (' + s(self.ratio_se) + ')')
            else:
                out.append('Ratio: NA (mean chi^2 < 1)')
        return remove_brackets('\n'.join(out))


class Gencov(LD_Score_Regression):
    __null_intercept__ = 0

    def __init__(self, z1, z2, X, rows, w, N1, N2, M, hsq1, hsq2, intercept_hsq1, intercept_hsq2,
                 n_blocks=200, intercept_gencov=None, twostep=None, x_tot=None):
        self.intercept_hsq1 = intercept_hsq1
        self.intercept_hsq2 = intercept_hsq2
        self.hsq1 = hsq1
        self.hsq2 = hsq2
        self.N1 = N1
        self.N2 = N2
        y = z1 * z2
        step1_ii = None
        if twostep is not None:
            step1_ii = np.logical_and(z1 ** 2 < twostep, z2 ** 2 < twostep)
        self._step1_ii = step1_ii
        LD_Score_Regression.__init__(self, y, X, rows, w, np.sqrt(N1 * N2), M, n_blocks,
                                     intercept=intercept_gencov, step1_ii=step1_ii, x_tot=x_tot)
        self.p, self.z = p_z_norm(self.tot, self.tot_se)
        self.mean_z1z2 = np.mean(np.multiply(z1, z2))
        self.N1 = self.N2 = None

    @classmethod
    def fast(cls, z1, z2, N1, N2, ld, wld, idx, M, hsq1, hsq2, intercept_hsq1, intercept_hsq2,
             n_blocks=200, intercept_gencov=None, twostep=None):
        '''Genetic covariance with a single LD Score (see _fit_1d).'''
        self = cls.__new__(cls)
        self.intercept_hsq1, self.intercept_hsq2 = intercept_hsq1, intercept_hsq2
        self.hsq1, self.hsq2 = hsq1, hsq2
        self.N1 = self.N2 = None
        h1, h2 = min(max(hsq1, 0.0), 1.0), min(max(hsq2, 0.0), 1.0)
        i1 = 1.0 if intercept_hsq1 is None else intercept_hsq1
        i2 = 1.0 if intercept_hsq2 is None else intercept_hsq2

        def wpar(est, icpt):
            return (max(min(est, 1.0), -1.0), 0.0 if icpt is None else icpt, h1, h2, i1, i2)

        with np.errstate(divide='raise', invalid='raise'):
            self._fit_1d(1, z1, z2, N1, N2, ld, wld, idx, M, n_blocks, intercept_gencov, twostep, wpar)
            self.p, self.z = p_z_norm(self.tot, self.tot_se)
            self.mean_z1z2 = self._mean_y
        return self

    def summary(self, ref_ld_colnames, P=None, K=None):
        out = []
        if P is not None and K is not None and \
                all((i is not None for i in P)) and all((i is not None for i in K)):
            T = 'Liability'
            c = gencov_obs_to_liab(1, P[0], P[1], K[0], K[1])
        else:
            T = 'Observed'
            c = 1
        out.append('Total ' + T + ' scale gencov: ' + s(c * self.tot) + ' (' + s(c * self.tot_se) + ')')
        if self.n_annot > 1:
            out.append('Categories: ' + str(' '.join(ref_ld_colnames)))
            out.append(T + ' scale gencov: ' + s(c * self.cat))
            out.append(T + ' scale gencov SE: ' + s(c * self.cat_se))
            out.append('Proportion of SNPs: ' + s(self.M_prop))
            out.append('Proportion of gencov: ' + s(self.prop))
            out.append('Enrichment: ' + s(self.enrichment))
        out.append('Mean z1*z2: ' + s(self.mean_z1z2))
        if self.constrain_intercept:
            out.append('Intercept: constrained to {C}'.format(C=s(self.intercept)))
        else:
            out.append('Intercept: ' + s(self.intercept) + ' (' + s(self.intercept_se) + ')')
        return remove_brackets('\n'.join(out))

    def _update_func(self, x, ref_ld_tot, w_ld, N, M, Nbar, intercept=None, ii=None):
        rho_g, intercept = _irwls_total(self, x, M, Nbar, intercept)
        if ii is not None:
            N1, N2 = self.N1[ii], self.N2[ii]
        else:
            N1, N2 = self.N1, self.N2
        return gencov_weights(ref_ld_tot, w_ld, N1, N2, np.sum(M), self.hsq1, self.hsq2, rho_g,
                              intercept, self.intercept_hsq1, self.intercept_hsq2)

    def _update_weights(self, ld, w_ld, sqrt_n1n2, M, rho_g, intercept, ii=None):
        return gencov_weights(ld, w_ld, self.N1, self.N2, M, self.hsq1, self.hsq2, rho_g,
                              intercept, self.intercept_hsq1, self.intercept_hsq2)


class RG(object):

    def __init__(self, z1, z2, X, rows, w, N1, N2, M, intercept_hsq1=None, intercept_hsq2=None,
                 intercept_gencov=None, n_blocks=200, twostep=None, hsq1=None, hsq2=None,
                 x_tot=None):
        with np.errstate(divide='raise', invalid='raise'):
            self._fit(z1, z2, X, rows, w, N1, N2, M, intercept_hsq1, intercept_hsq2,
                      intercept_gencov, n_blocks, twostep, hsq1, hsq2, x_tot)

    @classmethod
    def fast(cls, z1, z2, N1, N2, ld, wld, idx, M, intercept_hsq1=None, intercept_hsq2=None,
             intercept_gencov=None, n_blocks=200, twostep=None, hsq1=None, hsq2=None,
             want_lambda=True):
        '''rg with a single LD Score: three single-pass regressions (see _fit_1d).'''
        self = cls.__new__(cls)
        with np.errstate(divide='raise', invalid='raise'):
            if hsq1 is None:
                hsq1 = Hsq.fast(z1, N1, ld, wld, idx, M, n_blocks, intercept_hsq1, twostep, want_lambda)
            if hsq2 is None:
                hsq2 = Hsq.fast(z2, N2, ld, wld, idx, M, n_blocks, intercept_hsq2, twostep, want_lambda)
            gencov = Gencov.fast(z1, z2, N1, N2, ld, wld, idx, M, hsq1.tot, hsq2.tot,
                                 hsq1.intercept, hsq2.intercept, n_blocks, intercept_gencov, twostep)
            self._ratio(hsq1, hsq2, gencov, intercept_gencov)
        return self

    def _fit(self, z1, z2, X, rows, w, N1, N2, M, intercept_hsq1, intercept_hsq2,
             intercept_gencov, n_blocks, twostep, hsq1, hsq2, x_tot):
        if x_tot is None:
            x_tot = LD_Score_Regression.row_sums(X, rows, None)
        if hsq1 is None:
            hsq1 = Hsq(np.square(z1), X, rows, w, N1, M, n_blocks=n_blocks,
                       intercept=intercept_hsq1, twostep=twostep, x_tot=x_tot)
        if hsq2 is None:
            hsq2 = Hsq(np.square(z2), X, rows, w, N2, M, n_blocks=n_blocks,
                       intercept=intercept_hsq2, twostep=twostep, x_tot=x_tot)
        gencov = Gencov(z1, z2, X, rows, w, N1, N2, M, hsq1.tot, hsq2.tot, hsq1.intercept,
                        hsq2.intercept, n_blocks, intercept_gencov=intercept_gencov,
                        twostep=twostep, x_tot=x_tot)
        self._ratio(hsq1, hsq2, gencov, intercept_gencov)

    def _ratio(self, hsq1, hsq2, gencov, intercept_gencov):
        self.intercept_gencov = intercept_gencov
        self._negative_hsq = None
        self.hsq1, self.hsq2, self.gencov = hsq1, hsq2, gencov
        if hsq1.tot <= 0 or hsq2.tot <= 0:
            self._negative_hsq = True
            self.rg_ratio = self.rg = self.rg_se = 'NA'
            self.p = self.z = 'NA'
        else:
            rg_ratio = np.array(gencov.tot / np.sqrt(hsq1.tot * hsq2.tot)).reshape((1, 1))
            with np.errstate(invalid='ignore'):  # as in LDSC 3.x (CBIIT)
                denom_delete_values = np.sqrt(np.multiply(hsq1.tot_delete_values,
                                                          hsq2.tot_delete_values))
            est, je, jv, jse, jc = ratio_jackknife(rg_ratio, gencov.tot_delete_values,
                                                   denom_delete_values)
            self.rg_jknife = float(je[0, 0])
            self.rg_se = float(jse[0, 0])
            self.rg_ratio = float(rg_ratio[0, 0])
            self.p, self.z = p_z_norm(self.rg_ratio, self.rg_se)

    def summary(self, silly=False):
        out = []
        if self._negative_hsq:
            out.append('Genetic Correlation: nan (nan) (h2  out of bounds) ')
            out.append('Z-score: nan (nan) (h2  out of bounds)')
            out.append('P: nan (nan) (h2  out of bounds)')
            out.append('WARNING: One of the h2\'s was out of bounds.')
            out.append('This usually indicates a data-munging error ' + 'or that h2 or N is low.')
        elif (self.rg_ratio > 1.2 or self.rg_ratio < -1.2) and not silly:
            out.append('Genetic Correlation: nan (nan) (rg out of bounds) ')
            out.append('Z-score: nan (nan) (rg out of bounds)')
            out.append('P: nan (nan) (rg out of bounds)')
            out.append('WARNING: rg was out of bounds.')
            if self.intercept_gencov is None:
                out.append('This often means that h2 is not significantly ' + 'different from zero.')
            else:
                out.append('This often means that you have constrained' +
                           ' the intercepts to the wrong values.')
        else:
            out.append('Genetic Correlation: ' + s(self.rg_ratio) + ' (' + s(self.rg_se) + ')')
            out.append('Z-score: ' + s(self.z))
            out.append('P: ' + s(self.p))
        return remove_brackets('\n'.join(out))
