"""REML for one variance component in the eigenbasis of the kinship matrix.

    y = X b + g + e,   var(g) = Vg * K,   var(e) = Ve * I

This is the single implementation of cis-heritability REML in the suite: the
heritability gate and BLUP of the TWAS weights, the expression cis-heritability of MESC
and the single-GRM eigen solver of fastgreml all call it.

With K = U S U' the model is diagonal in the basis U, so after one eigen-decomposition
every likelihood evaluation is a weighted sum over the n eigenvalues, O(n c^2) for c fixed
effects.  The estimate is the REML optimum on h2 = Vg / (Vg + Ve) in [0, 1):

  * `profile`: for a given h2 the residual scale and the fixed effects have closed forms,
    so the restricted likelihood is a function of h2 alone; a grid locates the maximum and
    a bounded Brent search refines it (no starting values, no step control);
  * a few Newton steps with the exact Hessian polish it to full precision;
  * standard errors come from the inverse observed information (delta method for h2), the
    matrix of those Newton steps; `reml(..., se='ai')` uses the average information at the
    same estimate instead (as the multi-component fit of fastgreml reports);
  * the likelihood-ratio test against Vg = 0 has P = 0.5 * P(chi2_1 > LRT).

Several phenotypes on the same kinship (tissues, contexts, cross-validation folds of one
window) share the decomposition: pass `eig=(S, U)`.
"""
import math

import numpy as np


class RemlError(Exception):
    pass


class _Model(object):
    """Quantities of the model in the eigenbasis of A, for a given set of variance
    components (comps = list of diagonal 'A_i' matrices, the last one is the identity)."""

    def __init__(self, yt, Xt, comps):
        self.yt = yt
        self.Xt = Xt
        self.comps = comps
        self.n = len(yt)

    def at(self, theta):
        yt, Xt, comps = self.yt, self.Xt, self.comps
        v = np.zeros(self.n)
        for t, s in zip(theta, comps):
            v += t * s
        # V must be positive definite: an indefinite V (ve < 0 on a rank-deficient kinship)
        # can have a larger |V|-based "likelihood" than any admissible point
        if not np.all(np.isfinite(v)) or np.any(v <= 0.0):
            return None
        d = 1.0 / v
        DX = Xt * d[:, None]
        XDX = Xt.T @ DX
        try:
            W = np.linalg.inv(XDX)
            sgn, ld_x = np.linalg.slogdet(XDX)
        except np.linalg.LinAlgError:
            return None
        if sgn <= 0 or not np.all(np.isfinite(W)):
            return None
        logdet = float(np.sum(np.log(v)))
        q = d * yt - DX @ (W @ (DX.T @ yt))                 # U' P y
        yPy = float(yt @ q)
        logL = -0.5 * (logdet + ld_x + yPy)
        k = len(comps)
        sq = [s * q for s in comps]                         # U' A_i P y
        Psq = [d * u - DX @ (W @ (DX.T @ u)) for u in sq]   # U' P A_i P y
        C = [Xt.T @ (DX * (d * s)[:, None]) for s in comps]  # X' D^2 S_i X
        WC = [W @ c for c in C]
        trPA = np.array([float(np.sum(d * s)) - float(np.trace(wc)) for s, wc in zip(comps, WC)])
        R = np.array([-0.5 * (trPA[i] - float(q @ sq[i])) for i in range(k)])
        AI = np.empty((k, k))
        T = np.empty((k, k))
        for i in range(k):
            for j in range(i, k):
                AI[i, j] = AI[j, i] = 0.5 * float(sq[i] @ Psq[j])
                B = Xt.T @ (DX * (d * d * comps[i] * comps[j])[:, None])
                T[i, j] = T[j, i] = float(np.sum(d * d * comps[i] * comps[j])) \
                    - 2.0 * float(np.trace(W @ B)) + float(np.sum(WC[i] * WC[j].T))
        M = 4.0 * AI - T
        return dict(logL=logL, R=R, AI=AI, M=M, trPA=trPA, qAq=np.array([float(q @ u) for u in sq]))


def _pd(m):
    if not np.all(np.isfinite(m)):
        return False
    try:
        np.linalg.cholesky(m)
        return True
    except np.linalg.LinAlgError:
        return False


def _polish(model, theta, st):
    """From the profile-search estimate to the REML optimum at full precision: Newton steps
    with the exact Hessian (step halving if logL does not improve), until the gain in logL
    a step predicts is below what rounding can resolve.
    Returns (theta, state, information matrix = negative Hessian)."""
    for _ in range(100):
        info = 0.5 * st['M'] if _pd(st['M']) else (st['AI'] if _pd(st['AI']) else None)
        if info is None:
            break
        delta = np.linalg.solve(info, st['R'])
        if not np.all(np.isfinite(delta)):
            break
        if abs(float(delta @ st['R'])) < 1e-9 or float(np.sum(delta ** 2)) < 1e-18 * float(np.sum(theta ** 2)):
            break
        moved = False
        for _h in range(30):
            if np.any(theta + delta < 0.0):          # variance components stay >= 0
                delta = 0.5 * delta
                continue
            st2 = model.at(theta + delta)
            if st2 is not None and np.isfinite(st2['logL']) and st2['logL'] >= st['logL']:
                theta, st, moved = theta + delta, st2, True
                break
            delta = 0.5 * delta
        if not moved:
            break
    info = 0.5 * st['M'] if _pd(st['M']) else st['AI']
    return theta, st, info


def profile(yt, Xt, S):
    """REML for one variance component by a one-dimensional search (no starting values, no
    step control): with V = s2 * (h S + (1 - h) I) in the eigenbasis of the kinship, s2 and
    the fixed effects have closed forms for every h, so the restricted likelihood is a
    function of h in [0, 1) alone.  A grid locates the maximum, a bounded Brent search
    refines it.  Returns (h, s2, fixed effects); h = 0 if the maximum is at the boundary."""
    from scipy.optimize import minimize_scalar
    n, c = Xt.shape
    S = np.maximum(S, 0.0)

    def parts(h):
        v = h * S + (1.0 - h)
        d = 1.0 / v
        DX = Xt * d[:, None]
        XDX = Xt.T @ DX
        sgn, ld = np.linalg.slogdet(XDX)
        if sgn <= 0:
            return None
        b = np.linalg.solve(XDX, DX.T @ yt)
        ypy = float(yt @ (d * yt)) - float((DX.T @ yt) @ b)
        if not ypy > 0:
            return None
        return 0.5 * (float(np.log(v).sum()) + ld + (n - c) * math.log(ypy)), ypy / (n - c), b

    def nll(h):
        q = parts(h)
        return q[0] if q is not None else float('inf')
    grid = np.concatenate([[0.0], np.linspace(0.02, 0.98, 49), [0.99, 0.999]])
    f = np.array([nll(h) for h in grid])
    k = int(np.argmin(f))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    res = minimize_scalar(nll, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-10))
    h = float(res.x) if res.fun <= f[k] else float(grid[k])
    if h < 1e-7:
        h = 0.0
    q = parts(h)
    if q is None:
        raise RemlError('restricted likelihood is not defined')
    return h, q[1], q[2]


def kinship(X):
    """K = X'X / p for standardised genotypes X (p SNPs x n individuals, rows = SNPs);
    p counts the polymorphic SNPs (rows that are not all zero)."""
    p = max(int((X != 0).any(axis=1).sum()), 1)
    return (X.T @ X) / p


def eigen(K):
    """(S, U) of a kinship matrix, eigenvalues below 1e-10 set to zero."""
    S, U = np.linalg.eigh(K)
    S[S < 1e-10] = 0.0
    return S, U


def reml(A, y, X=None, eig=None, se='observed'):
    """REML of y on the kinship A with fixed effects X (an intercept is added).  `eig` =
    (S, U) may be supplied to reuse a decomposition (A is then not used and may be None).
    se: the information matrix behind `cov` and the standard errors, at the estimate:
    'observed' (minus the Hessian of the restricted log-likelihood, the matrix the Newton
    polish uses; the average information where it is not positive definite) or 'ai' (the
    average information, 1/2 y'P A_i P A_j P y).

    Returns a dict: vg, ve, vp, se_vg, hsq, hsq_se, logL, logL0, lrt, pval, n, and cov, the
    2 x 2 sampling covariance of (vg, ve).  hsq = 0 (with pval = 0.5) when the maximum is at
    the boundary."""
    if se not in ('observed', 'ai'):
        raise ValueError("se must be 'observed' or 'ai', got %r" % (se,))
    n = len(y)
    Xf = np.ones((n, 1)) if X is None else np.column_stack([np.ones(n), X])
    S, U = np.linalg.eigh(A) if eig is None else eig
    yt = U.T @ y
    Xt = U.T @ Xf
    ones = np.ones(n)
    full = _Model(yt, Xt, [S, ones])
    red = _Model(y, Xf, [ones])                              # no kinship: any basis will do
    h, s2, _ = profile(yt, Xt, S)
    theta = np.array([h * s2, (1.0 - h) * s2])
    st = full.at(theta)
    if st is None:
        raise RemlError('V is not invertible at the REML estimate')
    if h > 0:
        theta, st, M = _polish(full, theta, st)
    else:
        M = 0.5 * st['M'] if _pd(st['M']) else st['AI']
    if se == 'ai':
        M = st['AI']
    r0 = y - Xf @ np.linalg.lstsq(Xf, y, rcond=None)[0]
    theta0 = np.array([float(r0 @ r0) / (n - Xf.shape[1])])
    st0 = red.at(theta0)
    try:
        Vm = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        raise RemlError('information matrix is not invertible')
    vg, ve = float(theta[0]), float(theta[1])
    vp = vg + ve
    var_vp = float(Vm.sum())
    cov_g_vp = float(Vm[0, 0] + Vm[0, 1])
    hsq = vg / vp
    var_h = hsq * hsq * (Vm[0, 0] / (vg * vg) + var_vp / (vp * vp) - 2.0 * cov_g_vp / (vg * vp)) \
        if vg != 0 else float('nan')
    logL, logL0 = st['logL'], st0['logL']
    lrt = 2.0 * (logL - logL0)
    if lrt < 0:
        lrt = 0.0
    se_h = math.sqrt(var_h) if var_h >= 0 else float('nan')
    pval = 0.5 * math.erfc(math.sqrt(0.5 * lrt))
    return dict(vg=vg, ve=ve, vp=vp, se_vg=math.sqrt(max(Vm[0, 0], 0.0)), hsq=hsq, hsq_se=se_h, logL=logL,
                logL0=logL0, lrt=lrt, pval=pval, n=n, cov=Vm)


def ratio(eig, y):
    """REML variance ratio for y = mu + g + e on a decomposed kinship: (Vg / Ve, GLS mean);
    the ratio is 0 when the estimate of Vg is at the boundary."""
    S, U = eig
    h, _, b = profile(U.T @ y, (U.T @ np.ones(len(y)))[:, None], S)
    return h / (1.0 - h), float(b[0])
