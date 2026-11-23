#!/usr/bin/env python3
"""
Where the PQL bias comes from, on a problem small enough for dense algebra (numpy only,
a few minutes on a laptop; independent of the fastgreml package).

For n individuals and a GRM built from M independent SNPs, with a probit or Cox outcome
simulated from the fitted model, fit tau by PQL + REML (dispersion fixed at 1, as GMMAT /
SAIGE / fastgreml --estimator pql) and split the REML score at the solution,

    score = 1/2 [ (Py)' G (Py) - tr(P G) ]
          = 1/2 sum_i G_ii [ (Py)_i^2 - P_ii ]             "diagonal": each individual with itself
          + 1/2 sum_{i!=j} G_ij [ (Py)_i (Py)_j - P_ij ]   "pairs":    the genetic covariance

The two parts cancel at the solution.  The pair part is still positive there (pairs of
individuals ask for a larger tau); it is held down by the diagonal part, which says that a
single 0/1 outcome (or a single event) per random effect shows no over-dispersion.  The
diagonal part grows like n, the pair part like n^2 / M: the estimate is right only when
n >> M.  The last two columns evaluate the same split at the TRUE tau, as Newton steps
(score / average information): what each part asks tau to change by.  Dropping the diagonal part from the update does not repair PQL (optional last
column, slow): the predicted random effects then fit each individual's own outcome and
tau overshoots or runs away to the upper bound of 50.

usage: pql_mechanism.py [n] [reps] [pairs]
"""
import sys

import numpy as np
from scipy.special import ndtr


def working(kind, data, eta):
    '''PQL working weights and working response.'''
    if kind == 'cox':
        d, inv, dk = data
        ex = np.exp(eta - eta.max())
        risk = np.cumsum(np.bincount(inv, ex, minlength=len(dk))[::-1])[::-1]
        mu = np.cumsum(np.where(dk > 0, dk / risk, 0.0))[inv] * ex        # Breslow
        W = np.maximum(mu, 1e-8)
        return W, eta + (d - mu) / W
    mu = np.clip(ndtr(eta), 1e-10, 1 - 1e-10)
    dmu = np.maximum(np.exp(-0.5 * eta ** 2) / np.sqrt(2 * np.pi), 1e-10)
    return dmu * dmu / (mu * (1 - mu)), eta + (data - mu) / dmu


def pql(G, X, kind, data, pairs_only=False, max_iter=400, tol=1e-5, fixed_tau=None):
    n, dg = G.shape[0], np.diag(G).copy()
    alpha = np.zeros(X.shape[1])
    eta = X @ alpha
    for _ in range(50):
        W, z = working(kind, data, eta)
        alpha = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * z))
        eta = X @ alpha
    tau = 0.3 if fixed_tau is None else fixed_tau
    for it in range(max_iter if fixed_tau is None else 100):
        W, Y = working(kind, data, eta)
        D = np.sqrt(W)
        Vi = D[:, None] * np.linalg.inv(tau * (D[:, None] * G * D[None, :]) + np.eye(n)) * D[None, :]
        ViX = Vi @ X
        XVX = np.linalg.inv(X.T @ ViX)
        P = Vi - ViX @ XVX @ ViX.T
        Py = P @ Y
        GPy = G @ Py
        s_diag = 0.5 * (np.sum(Py * Py * dg) - np.sum(np.diag(P) * dg))
        s_pair = 0.5 * (Py @ GPy - np.sum(P * G)) - s_diag
        AI = 0.5 * GPy @ P @ GPy
        step = (s_pair if pairs_only else s_pair + s_diag) / AI
        new = min(max(tau + (0.5 if pairs_only else 1.0) * step, 1e-6), 50.0)
        eta_new = X @ (XVX @ (ViX.T @ Y)) + tau * GPy
        if fixed_tau is not None:                # only the random effects are iterated
            new, done = tau, np.max(np.abs(eta_new - eta)) < 1e-7
        else:
            done = abs(new - tau) < tol * (abs(tau) + tol) and it > 3
        eta = eta_new
        tau = new
        if done:
            break
    return tau, s_diag, s_pair, AI, it + 1


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    pairs = len(sys.argv) > 3
    print('model\tn\tM\tn/M\ttau_true\ttau_pql\tat_pql:score_diagonal\tscore_pairs'
          '\tat_true_tau:step_diagonal\tstep_pairs' + ('\ttau_pql_pairs_only' if pairs else ''), flush=True)
    for kind, tau_true in (('probit', 1.0), ('cox', 0.6)):
        for M in (n // 10, n, 10 * n):
            for rep in range(reps):
                rng = np.random.default_rng(1000 * M + rep)
                f = rng.uniform(0.05, 0.5, M)
                Z = rng.binomial(2, f, (n, M)).astype(np.float32)
                Z -= Z.mean(0)
                Z /= Z.std(0)
                G = (Z @ Z.T / M).astype(np.float64)
                g = (Z @ rng.normal(0, np.sqrt(tau_true / M), M)).astype(np.float64)
                c = rng.normal(size=n)
                X = np.column_stack([np.ones(n), c])
                if kind == 'probit':
                    lin = 0.3 * c + g + rng.normal(size=n)
                    data = (lin > np.median(lin)).astype(float)
                else:
                    t = (-np.log(rng.random(n)) / np.exp(0.3 * c + g)) ** (1 / 1.3)
                    cens = rng.uniform(0, np.quantile(t, 0.7) * 2, n)
                    ut, inv = np.unique(np.minimum(t, cens), return_inverse=True)
                    d = (t <= cens).astype(float)
                    data = (d, inv, np.bincount(inv, d, minlength=len(ut)))
                tau, sd, sp, AI, _ = pql(G, X, kind, data)
                extra = ''
                if pairs:
                    tau2, _, _, _, it2 = pql(G, X, kind, data, pairs_only=True)
                    extra = '\t' + ('>50' if tau2 >= 50 else '%.3f%s' % (tau2, '' if it2 < 400 else ' (not converged)'))
                # the same split at the true tau (random effects re-predicted there), as the
                # Newton step each part asks for: score / average information
                tt = float(np.var(g))
                _, sd0, sp0, AI0, _ = pql(G, X, kind, data, fixed_tau=tt)
                print('%s\t%d\t%d\t%.2g\t%.2f\t%.3f\t%.1f\t%.1f\t%+.3f\t%+.3f%s' % (
                    kind, n, M, n / M, tt, tau, sd, sp, sd0 / AI0, sp0 / AI0, extra), flush=True)


if __name__ == '__main__':
    main()
