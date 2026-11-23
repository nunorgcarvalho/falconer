"""
REML for 0/1 and censored survival outcomes without the bias of PQL: REML on the
*marginal* working response, on the same engine as the linear model.

    probit / logit   E[y | g] = h(x a + g)                     (case-control sampling optional)
    Cox              hazard(t) = h0(t) exp(x a + g), h0 free
                     g ~ N(0, sum_k tau_k G_k)

Why PQL fails here.  A dense GRM gives every individual a random effect of its own, informed
by one 0/1 outcome (or one possibly censored time).  PQL linearises the model around the
*predicted* random effects and fixes the residual variance of its working model at the
conditional variance given those predictions.  With one outcome per random effect that
working model is wrong on its diagonal: a single Bernoulli (or single-event) outcome shows
no over-dispersion whatever tau is, and the working model reads that as tau = 0.  This
pseudo-information grows like n, the genuine information (pairs of individuals) like
n^2 / M_eff, so PQL -- and Laplace approximations, for the same reason -- are biased
towards zero unless n >> M_eff.

What is done instead.  Linearise around the marginal model (random effect integrated out)
rather than around predictions.  Let p(o_i) be the marginal density of individual i's
outcome, with v_i = sum_k tau_k G_k,ii, psi_i = d log p(o_i) / d eta_i its score for a
shift of the linear predictor and I_i = E[psi_i^2] its information.  For two individuals
whose genetic values have a small covariance rho_ij = sum_k tau_k G_k,ij,

    p(o_i, o_j) = p(o_i) p(o_j) [1 + rho_ij psi_i psi_j]        (first order in rho_ij, any tau)

so the working response z_i = psi_i / I_i has, exactly to that order,

    cov(z) = sum_k tau_k G_k + diag(1 / I_i - v_i)

-- a linear mixed model with known heteroscedastic residual variances r_i = 1/I_i - v_i.
tau is estimated by REML in that model, cov = sum tau_k G_k + theta_e diag(r), with two
provisions that keep the diagonal (the squares z_i^2) from informing tau, as it must not:
the residual scale theta_e is free (it is 1 if the marginal model is right), and the
estimating function of each GRM component is the REML score with offdiag(G_k) in place of
G_k,  1/2 [(Pz)' B_k (Pz) - tr(P B_k)].  (With unequal r_i a free scale alone would leave
tau identified from the squares as well, with a weight that grows like M_eff / n and a
variance that depends on the kurtosis of z.)  The weights P are REML's.  z and r depend on
tau through v; they are refreshed every iteration (as PQL refreshes its working response)
and the iteration is run to its fixed point.  Fixed effects are handled by the REML
projection, as in the linear model.

    probit        psi = (y - m) phi(t) / (m (1 - m) sqrt(1 + v)),  m = Phi(eta / sqrt(1 + v))
                  without covariates this is linear REML on the 0/1 trait followed by the
                  liability transformation of Lee et al. (2011), which it generalises
    logit         the same with m(eta) = E expit(eta + g) by quadrature
    case-control  the sampling probabilities enter the marginal model through the known
                  ratio r = K (1 - P) / (P (1 - K)).  NOTE: like every REML on ascertained
                  0/1 data this remains biased downwards (Golan et al. 2014); see the README
    Cox           psi = d - H E[e^g | outcome], H = Lambda0(t) exp(eta); Lambda0 by the
                  marginal NPMLE; I_i needs the censoring distribution, taken from the
                  reverse Kaplan-Meier estimate (censoring independent of x and g)

Assumption: pairwise relatedness is small (no close relatives).
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.special import expit, ndtr

RESID = {'logit': np.pi ** 2 / 3, 'probit': 1.0, 'cox': np.pi ** 2 / 6}
_Z = np.linspace(-8.0, 8.0, 161)              # quadrature for a N(0, 1) variable (trapezoid)
_W = np.exp(-0.5 * _Z ** 2)
_W /= _W.sum()
_CHUNK = 8192
HMAX = 0.98


def _chunks(fn, n, nt):
    '''fn(slice) -> tuple of arrays; run over row chunks in threads and concatenate.'''
    sl = [slice(i, min(n, i + _CHUNK)) for i in range(0, n, _CHUNK)]
    if nt > 1 and len(sl) > 1:
        with ThreadPoolExecutor(nt) as ex:
            parts = list(ex.map(fn, sl))
    else:
        parts = [fn(s) for s in sl]
    return [np.concatenate(p) for p in zip(*parts)]


class Binary(object):
    '''0/1 outcome, link logit or probit.  prevalence: population prevalence when cases are
    over-sampled (case-control); None for a random population sample.'''

    def __init__(self, y, link, prevalence=None, nthreads=1):
        self.y, self.kind, self.nt = np.asarray(y, dtype=np.float64), link, nthreads
        P = self.y.mean()
        # ratio of the sampling probabilities of controls and cases
        self.r = 1.0 if prevalence is None else prevalence * (1 - P) / (P * (1 - prevalence))
        self.alpha = None

    def _marginal(self, eta, v):
        '''m = P(y = 1) with the random effect integrated out, and dm / d eta.'''
        if self.kind == 'probit':
            sc = np.sqrt(1.0 + v)
            return ndtr(eta / sc), np.exp(-0.5 * (eta / sc) ** 2) / (np.sqrt(2 * np.pi) * sc)
        sd = np.sqrt(v)

        def f(s):
            e = expit(eta[s, None] + sd[s, None] * _Z[None, :])
            return e @ _W, (e * (1 - e)) @ _W
        return _chunks(f, len(eta), self.nt)

    def _eval(self, X, alpha, v):
        m, dm = self._marginal(X @ alpha, v)
        m = np.clip(m, 1e-12, 1 - 1e-12)
        P = m / (m + (1 - m) * self.r)             # P(y = 1 | in the sample)
        c = dm / (m * (1 - m))
        ll = np.sum(np.where(self.y > 0, np.log(P), np.log1p(-P)))
        return (self.y - P) * c, c * c * P * (1 - P), ll

    def scores(self, X, v):
        '''Marginal ML for the fixed effects given v; returns the scores psi and their
        information I = E[psi^2].'''
        if self.alpha is None:
            self.alpha = np.zeros(X.shape[1])
        psi, kap, ll = self._eval(X, self.alpha, v)
        for _ in range(100):
            step = np.linalg.solve(X.T @ (kap[:, None] * X), X.T @ psi)
            for _h in range(30):                   # Fisher scoring with step halving
                new = self._eval(X, self.alpha + step, v)
                if new[2] >= ll - 1e-9 * abs(ll):
                    break
                step = step / 2
            self.alpha = self.alpha + step
            psi, kap, ll = new
            if np.max(np.abs(step)) < 1e-9:
                break
        return psi, kap


class Cox(object):
    '''time: follow-up time, event: 1 = event, 0 = censored (ties by Breslow).  The hazard is
    h0(t) exp(x a + g) with h0 unspecified; an intercept in X is absorbed by h0.'''
    kind = 'cox'

    def __init__(self, time, event, nthreads=1):
        self.d, self.nt = np.asarray(event, dtype=np.float64), nthreads
        self.ut, self.inv = np.unique(np.asarray(time, dtype=np.float64), return_inverse=True)
        nt_ = len(self.ut)
        self.dk = np.bincount(self.inv, self.d, minlength=nt_)
        self.alpha = self.m1 = None
        # censoring distribution (reverse Kaplan-Meier; an event at t means "censoring > t")
        atrisk = np.cumsum(np.bincount(self.inv, minlength=nt_)[::-1])[::-1].astype(np.float64)
        ck = np.bincount(self.inv, 1.0 - self.d, minlength=nt_)
        haz = np.where(ck > 0, ck / np.maximum(atrisk - self.dk, 1.0), 0.0)
        surv = np.cumprod(1.0 - haz)
        pi = np.concatenate([[1.0], surv[:-1]]) * haz
        pi[-1] += max(1.0 - pi.sum(), 0.0)         # mass never censored within follow-up
        self.cens_p = pi

    @staticmethod
    def _moments_u(H, sd, d, nt):
        '''First two moments of u = exp(g) given the outcome: g ~ N(0, sd^2), weight
        u^d exp(-H u).'''
        def f(s):
            g = sd[s, None] * _Z[None, :]
            eg = np.exp(g)
            w = _W[None, :] * np.exp(d[s, None] * g - H[s, None] * eg)
            m0 = w.sum(axis=1)
            w *= eg
            m1 = w.sum(axis=1)
            w *= eg
            return m1 / m0, w.sum(axis=1) / m0
        return _chunks(f, len(H), nt)

    def _expected_information(self, ex, cum, v):
        '''I_i = E[psi_i^2 | x_i], the expectation running over the event time and over
        the censoring time C.  On the scale H = Lambda0(t) exp(eta) the law of the event
        time is the same for everybody with the same v (survival function L(H) =
        E exp(-H e^g)), so  Ibar(H_c) = E[psi^2 | censoring at H_c]  is one tabulated
        function per value of v, and  I_i = sum_q p_q Ibar(Lambda0(c_q) exp(eta_i)).'''
        # censoring distribution on the cumulative-baseline scale, compressed to <= 128 points
        keep = self.cens_p > 0
        lam_c, p_c = cum[keep], self.cens_p[keep]
        if len(p_c) > 128:
            edges = np.searchsorted(np.cumsum(p_c), np.linspace(0, 1, 129)[1:-1])
            grp = np.searchsorted(edges, np.arange(len(p_c)), side='right')
            pq = np.bincount(grp, p_c)
            lq = np.bincount(grp, p_c * lam_c) / np.maximum(pq, 1e-300)
            lam_c, p_c = lq[pq > 0], pq[pq > 0]
        n = len(ex)
        hmax = float(lam_c.max() * ex.max()) * 1.001 + 1e-12
        h = hmax * np.linspace(0.0, 1.0, 2049) ** 2
        # individuals grouped by v (v_i = sum tau_k G_k,ii varies little): one table per group
        nb = 1 if np.ptp(v) < 1e-6 * max(v.mean(), 1e-12) else 16
        order = np.argsort(v)
        info = np.empty(n)
        for part in np.array_split(order, nb):
            if len(part) == 0:
                continue
            g = np.sqrt(v[part].mean()) * np.broadcast_to(_Z, (len(h), len(_Z)))
            eg = np.exp(g)
            w = _W[None, :] * np.exp(-h[:, None] * eg)
            L = w.sum(axis=1)                         # survival function
            w *= eg
            f = w.sum(axis=1)                         # event density on the H scale
            w *= eg
            f2 = w.sum(axis=1)
            del w, eg, g
            psi_ev = 1.0 - h * f2 / f
            psi_c = -h * f / L
            integrand = psi_ev ** 2 * f
            A = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(h))])
            ibar = A + psi_c ** 2 * L
            acc = np.zeros(len(part))
            for lq, pq in zip(lam_c, p_c):
                acc += pq * np.interp(lq * ex[part], h, ibar)
            info[part] = acc
        return info

    def scores(self, X, v):
        '''Marginal NPMLE of the baseline hazard and marginal ML of the fixed effects given
        v (self-consistency iteration); returns the scores psi and their expected
        information.'''
        n = len(self.d)
        if self.alpha is None:
            self.alpha, self.m1 = np.zeros(X.shape[1]), np.ones(n)
        sd = np.sqrt(v)
        for it in range(1000):
            eta = X @ self.alpha
            ex = np.exp(eta - eta.max())
            risk = np.cumsum(np.bincount(self.inv, ex * self.m1, minlength=len(self.ut))[::-1])[::-1]
            lam = np.where(self.dk > 0, self.dk / np.maximum(risk, 1e-300), 0.0)
            cum = np.cumsum(lam)
            H = cum[self.inv] * ex
            m1, m2 = self._moments_u(H, sd, self.d, self.nt)
            psi = self.d - H * m1
            J = H * m1 - H * H * (m2 - m1 * m1)        # observed information (Newton step)
            chg = np.max(np.abs(m1 - self.m1))
            self.m1 = m1
            step = np.linalg.solve(X.T @ (J[:, None] * X), X.T @ psi)
            self.alpha = self.alpha + step
            if max(chg, np.max(np.abs(step))) < 1e-8:
                break
        self.inner = it + 1
        return psi, self._expected_information(ex, cum, v)


def moment_start(grms, family, X, max_iter=6, tol=1e-3):
    '''Starting values for tau, as the Haseman-Elston start of the linear model: the
    solution of the pair-moment equations

        sum_{i!=j} G_k,ij psi_i psi_j = sum_l tau_l sum_{i!=j} G_k,ij G_l,ij I_i I_j

    (one streaming pass per GRM for the left side, the one-sweep Gram with pair weights
    I_i I_j for the right side).  Iterated on h = tau / (s + total tau), on which scale
    the equations are nearly linear.'''
    K = grms.K
    s = RESID[family.kind]
    dg = np.array([grms.diag(k) for k in range(K)])
    gbar = dg.mean(axis=1)
    h = np.zeros(K)
    tau = np.zeros(K)
    for _ in range(max_iter):
        t = float(gbar @ h)
        tau = s * h / (1 - min(max(t, 0.0), HMAX)) if t >= 0 else s * h
        v = np.maximum(tau @ dg, 0.0)
        psi, kap = family.scores(X, v)
        q = np.array([psi @ (grms.symv(k, psi)[:, 0] - dg[k] * psi) for k in range(K)])
        A = grms.gram(kap, product=True) - (dg * kap ** 2) @ dg.T
        h_new = np.linalg.solve(A, q) / (s + max(float(gbar @ tau), 0.0))
        done = np.max(np.abs(h_new - h)) < tol
        h = h_new
        if done:
            break
    t = float(gbar @ h)
    return s * h / (1 - min(max(t, 0.0), HMAX)) if t >= 0 else s * h


def fit_reml(model, family, X, tau0, max_iter=60, tol=1e-4, log=print):
    '''model: a reml.Model built with T = 1 on these individuals (its response and error
    weights are overwritten here); family: Binary or Cox; X: covariates (n x c, full
    column rank).  Returns dict(tau, cov_tau, theta_e, alpha, cov_alpha, iterations,
    converged, mc_rel).'''
    n, K = model.n, model.K
    s = RESID[family.kind]
    dg = np.array([model.grms.diag(k) for k in range(K)])
    gbar = dg.mean(axis=1)
    Ri = np.linalg.inv(model.Q.T @ X)                   # X = Q Rq
    tau = np.maximum(np.asarray(tau0, dtype=np.float64), 0.0)
    if tau.sum() <= 0:
        tau = np.full(K, 0.1 * s / K)
    tau = np.minimum(tau, s * HMAX / (1 - HMAX))
    th = 1.0

    def working(tau_data):
        v = np.maximum(tau_data @ dg, 0.0)
        psi, info = family.scores(X, v)
        info = np.maximum(info, 1e-8)
        return psi / info, np.maximum(1.0 / info - v, 1e-8)     # response, residual variance

    def newton(ev, jac, tau_cur):
        """Solution of the estimating equations linearised at the current point, with an
        active set for components at zero whose equation points outside (as in glmm.py)."""
        grad = ev['grad']
        free = np.ones(K + 1, dtype=bool)
        free[:K] = ~((tau_cur <= 0) & (grad[:K] <= 0))
        step = np.zeros(K + 1)
        step[free] = np.linalg.solve(jac[np.ix_(free, free)], grad[free])
        return step, free

    converged = False
    for it in range(1, max_iter + 1):
        z, r = working(tau)
        model.set_data(z, r, offdiag=True)
        cur = np.concatenate([tau, [th]])
        ev = model.evaluate(cur)
        if ev is None:
            raise ValueError('working covariance matrix is not positive definite')
        model.accept()
        jac = model.jacobian_offdiag(ev)
        step, free = newton(ev, jac, tau)
        full_step = step.copy()
        new = cur + step
        while np.any(new[:K] < 0) or new[K] <= 0.05 * th:
            step = step / 2
            new = cur + step
            new[:K][(new[:K] < tol * s) & (tau < tol * s)] = 0
        new[K] = min(max(new[K], 0.5 * th), 2.0 * th)
        # the solution for fixed (z, r) is nearly proportional to s + total tau (exactly for
        # probit: z scales with sqrt(1 + v)), so move on the h2 scale
        h = new[:K] / (s + float(gbar @ tau))
        tau_new = s * h / (1 - min(float(gbar @ h), HMAX))
        crit = max(np.max(np.abs(tau_new - tau)) / (s + tau.sum()), abs(new[K] - th))
        # the working response is rebuilt at every step, so a full step can overshoot when
        # the working model fits badly (dispersion far from 1, e.g. strong ascertainment):
        # damp while the changes grow, release when they shrink
        damp = 1.0 if it == 1 else (max(0.5 * damp, 0.1) if crit > crit_prev else min(1.0, 2.0 * damp))
        crit_prev = crit
        tau_new = tau + damp * (tau_new - tau)
        th_new = th + damp * (float(new[K]) - th)
        log('iteration %d: tau = %s  dispersion = %.4f  (change %.2e%s)' % (
            it, ' '.join('%.5g' % x for x in tau_new), th_new, crit, '' if damp == 1 else ', damped %.2g' % damp))
        tau_ev, tau, th = tau, tau_new, th_new
        if crit < tol:
            converged = True
            break
    # ---- fixed effects: marginal fit plus the GLS correction from the working model
    alpha = family.alpha + Ri @ (ev['Winv'] @ (ev['SX'].T @ z))
    cov_alpha = Ri @ ev['Winv'] @ Ri.T
    # ---- standard errors.  (1) The working-model solution tau_fit: sandwich J^-1 V J^-T
    # with V = var of the estimating functions ~ the symmetric part of J (the GRM equations
    # contain no squares z_i^2, so this does not rest on z being Gaussian).
    Ji = np.zeros((K + 1, K + 1))
    Ji[np.ix_(free, free)] = np.linalg.inv(jac[np.ix_(free, free)])
    try:                          # components held at zero keep a standard error (as in PQL)
        Jf = np.linalg.inv(jac)
        if not np.all(np.isfinite(Jf)):
            Jf = Ji
    except np.linalg.LinAlgError:
        Jf = Ji
    cov_w = Jf @ (0.5 * (jac + jac.T)) @ Jf.T
    mc_rel = None
    if 'grad_mc_sd' in ev:
        mc_cov = Jf @ np.diag(ev['grad_mc_sd'] ** 2) @ Jf.T
        mc_rel = np.sqrt(np.diag(mc_cov)[:K] / np.maximum(np.diag(cov_w)[:K], 1e-300))
        cov_w = cov_w + mc_cov
    # (2) tau is the fixed point of  tau -> U(tau_fit(tau) / (s + gbar.tau)),  U(h) =
    # s h / (1 - gbar.h): it reacts to an error d tau_fit as (I - dT)^-1 U' d tau_fit / (s +
    # gbar.tau).  d tau_fit / d tau (how the working-model solution moves when the working
    # response is rebuilt at another tau) is h gbar' exactly for probit; otherwise it is
    # measured with one more evaluation (tau enters through v = sum_k tau_k diag(G_k), so
    # the matrix is, to the accuracy of the diagonals being proportional, of rank one).
    h = tau / (s + float(gbar @ tau))
    t = min(float(gbar @ h), HMAX)
    denom = s + float(gbar @ tau)
    dU = s * (np.eye(K) / (1 - t) + np.outer(h, gbar) / (1 - t) ** 2)
    dfit = np.outer(h, gbar)
    if family.kind != 'probit' and float(gbar @ tau_ev) > 0:
        eps = 0.05
        zp, rp = working(tau_ev * (1 + eps))
        model.set_data(zp, rp, offdiag=True)
        evp = model.evaluate(np.concatenate([tau_ev, [th if not converged else cur[K]]]))
        if evp is not None:
            stp = np.zeros(K + 1)
            stp[free] = Ji[np.ix_(free, free)] @ evp['grad'][free]
            dfit = np.outer((stp - full_step)[:K] / eps, gbar) / float(gbar @ tau_ev)
        working(tau)                                    # restore the fitted marginal model
    lin = np.linalg.solve(np.eye(K) - dU @ (dfit - np.outer(h, gbar)) / denom, dU) / denom
    cov_tau = lin @ cov_w[:K, :K] @ lin.T
    return dict(tau=tau, cov_tau=cov_tau, theta_e=th, alpha=alpha, cov_alpha=cov_alpha,
                iterations=it, converged=converged, mc_rel=mc_rel,
                at_bound=float(gbar @ h) >= HMAX)
