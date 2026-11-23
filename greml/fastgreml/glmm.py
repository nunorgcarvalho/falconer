"""
Non-Gaussian outcomes on the same engine: logistic / probit mixed models for 0/1 traits
and the Cox proportional-hazards mixed ("frailty") model for censored survival times,
with dense GRMs, fitted by penalised quasi-likelihood (PQL) with average-information REML
updates of the variance components -- the algorithm of GMMAT's glmmkin and of the null
models of SAIGE (binary) and GATE (survival).

    logit / probit:  E[y | b] = g^-1(X a + b)
    Cox:             hazard_j(t) = h0(t) exp(x_j a + b_j),  h0 unspecified
                     b ~ N(0, sum_i tau_i G_i)

Each outer iteration linearises the model around the current linear predictor eta (working
response Y*, working weights W) and takes one AI-REML step for tau in the working linear
mixed model with covariance H = W^-1 + sum_i tau_i G_i (dispersion fixed at 1).  That is a
linear-model evaluation with error weights 1/W, so everything that makes the linear model
fast carries over: probe products G_i Z computed once, control-variate traces, one
factorisation (or a PCG solve) per iteration.

Cox: given eta, the baseline hazard is profiled out by the Breslow estimator, and the
partial likelihood is then that of a Poisson model for the event indicators with mean
mu_j = Lambda0(t_j) exp(eta_j); the working model uses W = mu.  (The exact Hessian of the
partial likelihood is diag(mu) minus a term of trace O(1) that accounts for estimating the
baseline; it is absorbed here by the intercept, which is kept as a fixed effect.)

PQL is an approximation: with one 0/1 outcome per random effect it is known to shrink the
variance components (Breslow & Lin 1995), increasingly so for rare outcomes and large tau;
the README quantifies this against simulation truth and against Laplace-based software.
"""
import numpy as np
from scipy.special import expit, ndtr


def _link(eta, link):
    if link == 'logit':
        mu = expit(eta)
        dmu = mu * (1 - mu)
    else:
        mu = ndtr(eta)
        dmu = np.exp(-0.5 * eta * eta) / np.sqrt(2 * np.pi)
    mu = np.clip(mu, 1e-10, 1 - 1e-10)
    return mu, np.maximum(dmu, 1e-10), mu * (1 - mu)


class Binary(object):
    def __init__(self, y, link):
        self.y, self.link = np.asarray(y, dtype=np.float64), link

    def working(self, eta):
        mu, dmu, var = _link(eta, self.link)
        return dmu * dmu / var, eta + (self.y - mu) / dmu


class Cox(object):
    '''time: follow-up time, event: 1 = event, 0 = censored.  Ties by Breslow.'''

    def __init__(self, time, event):
        self.d = np.asarray(event, dtype=np.float64)
        self.ut, self.inv = np.unique(np.asarray(time, dtype=np.float64), return_inverse=True)
        self.dk = np.bincount(self.inv, self.d, minlength=len(self.ut))   # events per distinct time

    def cumhaz(self, eta):
        '''mu_j = Lambda0(t_j) exp(eta_j) with the Breslow estimate of Lambda0 given eta.'''
        ex = np.exp(eta - eta.max())
        risk = np.cumsum(np.bincount(self.inv, ex, minlength=len(self.ut))[::-1])[::-1]
        lam = np.where(self.dk > 0, self.dk / risk, 0.0)
        return np.cumsum(lam)[self.inv] * ex

    def working(self, eta):
        mu = self.cumhaz(eta)
        W = np.maximum(mu, 1e-8)       # before the first event the weight is zero: floor it
        return W, eta + (self.d - mu) / W


class _Anderson(object):
    '''Anderson acceleration of a fixed-point iteration x <- G(x) (memory m).  The PQL
    iteration converges linearly, and slowly for the Cox model (the baseline hazard and
    the random effects are updated in turn and are strongly correlated); extrapolating
    from the last few iterates removes most of that.'''

    def __init__(self, m=6):
        self.m, self.G, self.F, self.w = m, [], [], None

    def reset(self):
        self.G, self.F = [], []

    def step(self, x, gx, blocks):
        f = gx - x
        if self.w is None:              # scale the blocks (tau | eta) to comparable size
            self.w = np.ones(len(x))
            for sl in blocks:
                self.w[sl] = 1.0 / max(np.linalg.norm(f[sl]), 1e-12)
        self.G.append(gx.copy())
        self.F.append(f * self.w)
        self.G, self.F = self.G[-(self.m + 1):], self.F[-(self.m + 1):]
        if len(self.F) < 2:
            return gx
        dF = np.column_stack([self.F[i + 1] - self.F[i] for i in range(len(self.F) - 1)])
        dG = np.column_stack([self.G[i + 1] - self.G[i] for i in range(len(self.G) - 1)])
        gamma = np.linalg.lstsq(dF, self.F[-1], rcond=1e-10)[0]
        return gx - dG @ gamma


def fit_pql(model, family, X, tau0=None, max_iter=100, tol=1e-4, accelerate=True, log=print):
    '''model: a reml.Model built with T = 1 on these individuals (its y / error weights are
    overwritten here); family: Binary or Cox; X: covariates (n x c, full column rank).
    Returns dict(tau, cov_tau, alpha, cov_alpha, eta, converged, iterations).'''
    n, K = model.n, model.K
    Rq = model.Q.T @ X                          # X = Q Rq
    Ri = np.linalg.inv(Rq)
    # the model without random effects, for the starting linear predictor
    alpha = np.zeros(X.shape[1])
    eta = X @ alpha
    for _ in range(50):
        w, z = family.working(eta)
        a_new = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))
        done = np.max(np.abs(a_new - alpha)) < 1e-8
        alpha = a_new
        eta = X @ alpha
        if done:
            break
    tau = np.full(K, 0.5 / K) if tau0 is None else np.array(tau0, dtype=np.float64)
    converged = False
    acc = _Anderson()
    blocks = (slice(0, K), slice(K, K + n))
    crit_prev = np.inf
    for it in range(1, max_iter + 1):
        W, Ystar = family.working(eta)
        model.set_data(Ystar, 1.0 / W)
        theta = np.concatenate([tau, [1.0]])
        ev = model.evaluate(theta)
        if ev is None:
            raise ValueError('working covariance matrix is not positive definite')
        model.accept()
        AI = model.average_information(ev)[:K, :K]
        grad = ev['grad'][:K]
        # Active set: a component that sits at zero and whose gradient points outside stays
        # at zero and is left out of the Newton system (otherwise its infeasible step leaks
        # into the other components through the off-diagonal information and the iteration
        # settles away from the constrained optimum).  It re-enters if its gradient turns
        # positive.  GMMAT reaches the same point by refitting with such components fixed.
        free = ~((tau <= 0) & (grad <= 0))
        step = np.zeros(K)
        if free.any():
            step[free] = np.linalg.solve(AI[np.ix_(free, free)], grad[free])
        tau_new = tau + step
        while np.any(tau_new < 0):               # halve the step; tiny values go to the boundary
            step = step / 2
            tau_new = tau + step
            tau_new[(tau_new < tol) & (tau < tol)] = 0
        alpha_new = Ri @ (ev['Winv'] @ (ev['SX'].T @ Ystar))
        # eta = X a + b,  b = sum_i tau_i G_i P Y*  (the products G_i P Y* are already there)
        eta_new = X @ alpha_new
        for i in range(K):
            eta_new = eta_new + tau[i] * ev['GP'][i][:, 0]
        crit = 2 * max(np.max(np.abs(alpha_new - alpha) / (np.abs(alpha_new) + np.abs(alpha) + tol)),
                       np.max(np.abs(tau_new - tau) / (np.abs(tau_new) + np.abs(tau) + tol)))
        log('PQL iteration %d: tau = %s  (change %.2e)' % (it, ' '.join('%.5g' % v for v in tau_new), crit))
        alpha = alpha_new
        if crit < tol:
            tau, eta = tau_new, eta_new
            converged = True
            break
        if accelerate and it >= 3:
            if crit > 2 * crit_prev:             # extrapolation went wrong: plain step, restart
                acc.reset()
            x = acc.step(np.concatenate([tau, eta]), np.concatenate([tau_new, eta_new]), blocks)
            if np.all(np.isfinite(x)) and np.all(x[:K] >= 0):
                tau, eta = x[:K], x[K:]
                tau[tau_new == 0] = 0            # extrapolation must not leave the boundary
            else:
                acc.reset()
                tau, eta = tau_new, eta_new
        else:
            tau, eta = tau_new, eta_new
        crit_prev = crit
    cov_tau = np.linalg.inv(AI)
    mc_rel = None
    if 'grad_mc_sd' in ev:
        mc_cov = cov_tau @ np.diag(ev['grad_mc_sd'][:K] ** 2) @ cov_tau
        mc_rel = np.sqrt(np.diag(mc_cov) / np.diag(cov_tau))
        cov_tau = cov_tau + mc_cov
    cov_alpha = Ri @ ev['Winv'] @ Ri.T
    return dict(tau=tau, cov_tau=cov_tau, alpha=alpha, cov_alpha=cov_alpha, eta=eta,
                converged=converged, iterations=it, mc_rel=mc_rel)


def h2_underlying(tau, cov_tau, link):
    '''Heritability on the underlying scale and its delta-method SE: tau / (tau + s) with
    s the variance of the latent error (logistic pi^2/3, probit 1; for the Cox model the
    log-time representation has a Gumbel error of variance pi^2/6, as in COXMM).'''
    s = {'logit': np.pi ** 2 / 3, 'probit': 1.0, 'cox': np.pi ** 2 / 6}[link]
    tot = tau.sum()
    h2 = tot / (tot + s)
    J = np.full(len(tau), s / (tot + s) ** 2)
    return h2, float(np.sqrt(J @ cov_tau @ J))
