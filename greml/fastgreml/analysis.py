"""The steps of one analysis around the REML fit, shared by the command-line program
(fastgreml.py) and the in-memory API (falconer.greml):

    standardize       center and scale the phenotypes (population SD)
    choose_solver     'auto' -> 'direct' or 'chol'
    mph_start         MPH's starting values (--init mph)
    profile_start     one GRM in its eigenbasis: the shared core's profile REML as the start
    start_lines       the "Initial VC values" log lines
    summarize         every number reported after the fit, in original units: (co)variance
                      components, PVE, enrichment, their sampling covariances, genetic
                      correlations, fixed effects, P y, liability-scale h2, iteration history
    report_lines      the lines the program prints about a fitted model

The output files (inout.write_vc / write_cor and fastgreml.write_outputs) only format what
`summarize` returns.
"""
import os
from math import erfc, sqrt

import numpy as np


def standardize(Y):
    '''Y (n x T) -> (mean, population SD, standardized Y).'''
    pheno_mean = Y.mean(axis=0)
    Yc = Y - pheno_mean
    pheno_sd = np.sqrt((Yc ** 2).mean(axis=0))
    return pheno_mean, pheno_sd, Yc / pheno_sd


def choose_solver(solver, n, T, matrix_free=False):
    '''exact (no probes) while an explicit inverse is cheap (n T <= 12,000); Cholesky
    with stochastic traces up to n T = 45,000; 'pcg' (no dense factor) above 45,000 or
    whenever the GRM operator is matrix-free.'''
    if solver == 'auto':
        if matrix_free:
            return 'pcg'
        if n * T <= 12000:
            return 'direct'
        if n * T <= 45000:
            return 'chol'
        return 'pcg'
    return solver


def mph_start(model, Ys, vc_init, h2):
    '''MPH's starting values: the heritability h2[g] of each trait split over the GRMs in
    proportion to vc_init (the weights of the GRM list), covariances from the phenotypic
    correlation.'''
    n, T, K = Ys.shape[0], model.T, model.K
    nv = K + 1
    theta0 = np.zeros(model.n_params)
    for g in range(T):
        l = model.var_index[g]
        v = np.array(vc_init, dtype=np.float64)
        if v.sum() > 0:
            v *= h2[g] / v.sum()
        theta0[l * nv:l * nv + K] = v
        theta0[l * nv + K] = 1 - v.sum()
    for l, (g, k) in enumerate(model.blocks):
        if g != k:
            pc = float(Ys[:, g] @ Ys[:, k]) / n
            vg = theta0[model.var_index[g] * nv:(model.var_index[g] + 1) * nv]
            vk = theta0[model.var_index[k] * nv:(model.var_index[k] + 1) * nv]
            theta0[l * nv:(l + 1) * nv] = np.sqrt(vg * vk) * pc
    return theta0


def profile_start(y, Q, s):
    '''One GRM, one trait, in the GRM's eigenbasis (eigenvalues s): this is the model of the
    suite's shared REML (falconer.reml, also used for cis-heritability in fasttwas and
    fastmesc).  Its one-dimensional profile search lands on the optimum, so the iterations
    only have to confirm it and supply the standard errors.  The profile search treats
    negative eigenvalues as zero: use another start for an indefinite matrix.'''
    from falconer import reml as core_reml
    h, s2, _ = core_reml.profile(y, Q, s)
    return np.array([h * s2, (1.0 - h) * s2])


def start_lines(model, theta0, label):
    nv = model.n_vcs
    out = ['Initial VC values (%s):' % label]
    for l, (g, k) in enumerate(model.blocks):
        out.append('[%d]x[%d] = %s' % (g, k, ' '.join('%.5g' % v for v in theta0[l * nv:(l + 1) * nv])))
    return out


def _rg(x1, x2, x12, v1, v2, v12, c12, c1_12, c2_12):
    '''Correlation x12 / sqrt(x1 x2) and its delta-method SE from the sampling (co)variances
    v1, v2, v12 (of x1, x2, x12) and c12, c1_12, c2_12 (of the pairs).  The gradient
    (-r / 2 x1, -r / 2 x2, 1 / sqrt(x1 x2)) is used as it is, not factored by r^2 / x12^2,
    so the SE is defined at x12 = 0 as well.'''
    with np.errstate(divide='ignore', invalid='ignore'):
        r = x12 / np.sqrt(x1 * x2)
        s12 = np.sqrt(x1 * x2)
        se = np.sqrt(r * r * (v1 / (4 * x1 * x1) + v2 / (4 * x2 * x2) + c12 / (2 * x1 * x2))
                     + v12 / (s12 * s12) - r * c1_12 / (x1 * s12) - r * c2_12 / (x2 * s12))
    return r, se


def summarize(model, theta, X, Q, Rq, pheno_mean, pheno_sd, solver, prevalence=None):
    '''Everything reported about a fitted Gaussian model, as arrays (no names, no files).

    theta: the fitted parameters (standardized units), in model.blocks order with K GRM
    components followed by the error term per block.  X: the covariates as given, Q, Rq
    their economic QR.  model.ev['Pyb'] must be in the individuals' own order and basis.
    prevalence: None, or one population prevalence per trait (None for a trait without).

    The sampling covariance is inv(model.AI), plus, for stochastic traces, the Monte-Carlo
    error of the trace estimates; model.AI and model.ev belong to the last evaluated iterate
    (the program, as MPH), or to theta itself after Model.fit(..., eval_at_estimate=True)
    (model.se_at says which).'''
    T, K = model.T, model.K
    nv = K + 1
    npar = model.n_params
    per_vc = len(model.blocks)
    cov = np.linalg.inv(model.AI)
    if solver != 'direct' and model.mc_rel is not None:
        # add the Monte-Carlo error of the trace estimates, as estimated from the probes
        cov = cov + cov @ np.diag(model.ev['grad_mc_sd'] ** 2) @ cov
    # ---- (co)variance components, PVE and enrichment, with their sampling covariances
    mm = model.grms.wt
    enr, enr_var = np.zeros(npar), np.zeros((npar, npar))
    pve, pve_var = np.zeros(npar), np.zeros((npar, npar))
    for i in range(per_vc):
        s_ = slice(nv * i, nv * i + K)
        v = theta[s_]
        with np.errstate(divide='ignore', invalid='ignore'):
            enr[s_] = mm.sum() / v.sum() * v / mm
            J = mm.sum() / v.sum() * np.diag(1.0 / mm) @ (np.eye(K) - np.outer(v / v.sum(), np.ones(K)))
            if K > 1:
                enr_var[s_, s_] = J @ cov[s_, s_] @ J.T
            s2 = slice(nv * i, nv * (i + 1))
            v2 = theta[s2]
            pve[s2] = v2 / v2.sum()
            J2 = (np.eye(nv) - np.outer(v2 / v2.sum(), np.ones(nv))) / v2.sum()
            pve_var[s2, s2] = J2 @ cov[s2, s2] @ J2.T
    scaling = np.concatenate([np.full(nv, pheno_sd[g] * pheno_sd[k]) for g, k in model.blocks])
    par = theta * scaling
    cov_s = cov * np.outer(scaling, scaling)
    # ---- total genetic PVE per trait (sum over the GRM components)
    h2_tot, h2_tot_var = np.zeros(T), np.zeros(T)
    for g in range(T):
        l = model.var_index[g]
        idx = list(range(l * nv, l * nv + K))
        h2_tot[g], h2_tot_var[g] = pve[idx].sum(), pve_var[np.ix_(idx, idx)].sum()
    # ---- genetic correlations with delta-method SEs: (component j or None for the total
    #      genetic correlation, trait g, trait k, r, se); j == K is the error term
    cor = []
    if T > 1:
        rg = _rg
        for j in range(nv):
            for i, (g_, k_) in enumerate(model.blocks):
                g, k = model.var_index[g_], model.var_index[k_]
                if g == k:
                    continue
                a, b, c = g * nv + j, k * nv + j, i * nv + j
                r, se = rg(par[a], par[b], par[c], cov_s[a, a], cov_s[b, b], cov_s[c, c], cov_s[a, b],
                           cov_s[a, c], cov_s[b, c])
                cor.append((j, g_, k_, r, se))
        for i, (g_, k_) in enumerate(model.blocks):
            g, k = model.var_index[g_], model.var_index[k_]
            if g == k:
                continue
            sa, sb, sc = slice(g * nv, g * nv + K), slice(k * nv, k * nv + K), slice(i * nv, i * nv + K)
            r, se = rg(par[sa].sum(), par[sb].sum(), par[sc].sum(), cov_s[sa, sa].sum(), cov_s[sb, sb].sum(),
                       cov_s[sc, sc].sum(), cov_s[sa, sb].sum(), cov_s[sa, sc].sum(), cov_s[sb, sc].sum())
            cor.append((None, g_, k_, r, se))
    # ---- fixed effects: back from the orthonormal basis to the covariates, and to the
    #      original units.  The p-value tests the effect on the standardized scale, before
    #      the intercept is shifted back by the phenotype mean (MPH).
    ev = model.ev
    n = X.shape[0]
    c = Q.shape[1]
    Rb = np.kron(np.eye(T), np.linalg.inv(Rq))
    blue = Rb @ (ev['Winv'] @ (ev['SX'].T @ model.y[:, 0]))
    blue_var = Rb @ ev['Winv'] @ Rb.T
    adj_mean = np.linalg.solve(X.T @ X, X.T @ np.ones(n))
    adj_pred = X @ adj_mean
    shifting = abs(adj_pred.max() - 1.0) < 1e-4 and abs(adj_pred.min() - 1.0) < 1e-4
    row_scale = np.repeat(pheno_sd, c)
    beta, beta_se, beta_p = np.zeros((T, c)), np.zeros((T, c)), np.zeros((T, c))
    beta_cov = np.zeros((T * c, T * c))
    for g in range(T):
        b = blue[g * c:(g + 1) * c].copy()
        if shifting:
            b += adj_mean * pheno_mean[g] / pheno_sd[g]
        for j in range(c):
            l = g * c + j
            chi = blue[l] ** 2 / blue_var[l, l]
            beta[g, j] = b[j] * pheno_sd[g]
            beta_se[g, j] = np.sqrt(blue_var[l, l]) * pheno_sd[g]
            beta_p[g, j] = erfc(sqrt(chi) * sqrt(0.5)) if chi > 0 else 1.0
            beta_cov[l] = blue_var[l] * row_scale * pheno_sd[g]
    # ---- liability scale (Lee et al. 2011): observed-scale h2 of a 0/1 trait ->
    #      h2_l = h2_o K^2 (1-K)^2 / (z^2 P (1-P)), K population prevalence, P sample case
    #      fraction, z normal density at the threshold.  Per trait: components, then total.
    liab = None
    if prevalence is not None:
        from statistics import NormalDist
        liab = dict(prevalence=np.full(T, np.nan), case_fraction=np.full(T, np.nan),
                    factor=np.full(T, np.nan), h2_obs=np.full((T, K + 1), np.nan),
                    h2=np.full((T, K + 1), np.nan), se=np.full((T, K + 1), np.nan))
        for g in range(T):
            Kp = prevalence[g]
            P = float(pheno_mean[g])
            if Kp is None:
                continue
            liab['prevalence'][g], liab['case_fraction'][g] = Kp, P
            if not (0 < Kp < 1 and 0 < P < 1):
                continue
            z = NormalDist().pdf(NormalDist().inv_cdf(1 - Kp))
            fac = Kp ** 2 * (1 - Kp) ** 2 / (z ** 2 * P * (1 - P))
            l = model.var_index[g]
            hv = [(pve[l * nv + i], pve_var[l * nv + i, l * nv + i]) for i in range(K)] + \
                [(h2_tot[g], h2_tot_var[g])]
            liab['factor'][g] = fac
            for i, (h, v) in enumerate(hv):
                liab['h2_obs'][g, i], liab['h2'][g, i], liab['se'][g, i] = h, h * fac, np.sqrt(v) * fac
    return dict(theta=np.array(theta, dtype=np.float64), cov_std=cov, var=par, cov=cov_s, pve=pve,
                pve_cov=pve_var, enrichment=enr, enrichment_cov=enr_var, h2=h2_tot, h2_var=h2_tot_var,
                cor=cor, beta=beta, beta_se=beta_se, beta_p=beta_p, beta_cov=beta_cov,
                Py=ev['Pyb'] / pheno_sd[None, :], history=list(model.history),
                logL=(model.logL_at_estimates if getattr(model, 'history_at_estimates', None) is not None
                      else model.history[-1]['logLL'] if model.history else None),
                converged=bool(model.converged), mc_rel=model.mc_rel, liability=liab)


def report_lines(model, s, traits, vc_names, n_probes):
    '''What the program prints about a fitted model (s = summarize(...)).'''
    K, nv = model.K, model.n_vcs
    par, cov_s, pve, pve_var = s['var'], s['cov'], s['pve'], s['pve_cov']
    out = ['\nVariance components (original units):']
    for l, (g, k) in enumerate(model.blocks):
        for i in range(nv):
            p = l * nv + i
            out.append('  %s x %s  %-12s var = %-12.6g se = %-12.6g pve = %.5f (%.5f)' % (
                traits[g], traits[k], 'err' if i == K else os.path.basename(vc_names[i]), par[p],
                np.sqrt(cov_s[p, p]), pve[p], np.sqrt(pve_var[p, p])))
    if model.mc_rel is not None:
        out.append('Monte-Carlo error of the estimates (stochastic traces, %d probes): %.2f%% of their '
                   'standard error on average, %.2f%% at most' % (n_probes, 100 * model.mc_rel.mean(),
                                                                100 * model.mc_rel.max()))
    out.append('REML iterations: %d (%s)' % (len(model.history), 'converged' if model.converged else 'NOT converged'))
    liab = s['liability']
    if liab is not None:
        for g, t in enumerate(traits):
            if np.isfinite(liab['factor'][g]):
                out.append('Liability-scale h2 of %s (prevalence %g): %.5f (se %.5f)' % (
                    t, liab['prevalence'][g], liab['h2'][g, K], liab['se'][g, K]))
    return out
