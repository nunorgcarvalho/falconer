#!/usr/bin/env python3
'''
fastgreml: fast REML for multi-component / multi-trait variance-component models with
dense GRMs.  Takes MPH's inputs and options (GRM list, phenotype/covariate CSV files) and
writes MPH-compatible output files (.mq.vc.csv, .mq.iter.csv, .mq.blue.csv, .mq.py.csv,
.mq.cor.csv).
'''
import argparse
import os
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reml', '--minque', dest='reml', action='store_true')
    ap.add_argument('--grm_list', default='')
    ap.add_argument('--binary_grm_file', default='')
    ap.add_argument('--keep', default='', help='individual IDs (one per line) to analyse, in this order')
    ap.add_argument('--phenotype_file', required=True)
    ap.add_argument('--trait', required=True, help='trait name, or comma-separated names (multi-trait)')
    ap.add_argument('--error_weight_names', default='')
    ap.add_argument('--covariate_file', default='')
    ap.add_argument('--covariate_names', default='')
    ap.add_argument('--heritability', default='0.5')
    ap.add_argument('--num_iterations', type=int, default=20)
    ap.add_argument('--tol', type=float, default=0.01)
    ap.add_argument('--num_random_vectors', type=int, default=100)
    ap.add_argument('--distribution', default='Rademacher')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--num_threads', type=int, default=1)
    ap.add_argument('--output_file', required=True)
    ap.add_argument('--save_memory', action='store_true', help='accepted for compatibility (no effect)')
    ap.add_argument('--verbose', action='store_true')
    # fastgreml-specific
    ap.add_argument('--solver', choices=['auto', 'direct', 'chol', 'pcg', 'eigen'], default='auto',
                    help='direct: Cholesky + explicit inverse, exact gradient (no random probes); '
                    'chol: one Cholesky, later iterations refined by CG preconditioned with it, '
                    'stochastic traces; pcg: no factorisation at all (Jacobi-preconditioned CG), '
                    'stochastic traces, least memory; auto: direct up to 12,000 equations '
                    '(n x traits), chol above')
    ap.add_argument('--init', choices=['he', 'mph'], default='he',
                    help='starting values: randomised Haseman-Elston (default) or MPH\'s '
                    '(--heritability split over the GRM list weights)')
    ap.add_argument('--double', action='store_true', help='direct solver in double precision')
    ap.add_argument('--cg_tol', type=float, default=1e-5, help='relative residual for PCG solves')
    ap.add_argument('--each_trait', action='store_true',
                    help='with several --trait names: fit a separate univariate model for each '
                    '(instead of one multi-trait model), reading the GRMs only once; outputs go '
                    'to OUTPUT.<trait>.*')
    ap.add_argument('--pairwise', action='store_true',
                    help='fit a bivariate model for every pair of the traits in --trait; output goes '
                    'to OUTPUT.<trait1>.<trait2>.*')
    ap.add_argument('--common_individuals', action='store_true',
                    help='with --each_trait / --pairwise: use only individuals with every trait '
                    'observed, so that all analyses share one set (and one eigendecomposition)')
    ap.add_argument('--prevalence', default=None,
                    help='population prevalence(s) of 0/1 trait(s) analysed with the linear model: '
                    'also report heritability on the liability scale (Lee et al. 2011), written to '
                    'OUTPUT.liab.csv.  One value, or one per trait.')
    ap.add_argument('--binary', choices=['logit', 'probit'], default=None,
                    help='the trait is 0/1: logistic or probit mixed model; variance components '
                    'are on the link scale (see --estimator).  With --prevalence K the sample is '
                    'treated as case-control with population prevalence K (--estimator reml)')
    ap.add_argument('--cox_event', default=None,
                    help='Cox proportional-hazards mixed model: --trait gives the follow-up time '
                    'column(s) and this the matching event indicator column(s) (1 = event, '
                    '0 = censored); variance components on the log-hazard scale (see --estimator)')
    ap.add_argument('--estimator', choices=['reml', 'pql'], default='reml',
                    help='binary / Cox: reml = REML on the marginal working response '
                    '(default; no PQL bias); pql = penalised quasi-likelihood + AI-REML '
                    '(GMMAT/SAIGE/GATE null model; biased towards zero unless n >> effective '
                    'number of SNPs)')
    ap.add_argument('--no_acceleration', action='store_true',
                    help='binary / Cox: plain PQL iterations without Anderson acceleration (for testing)')
    ap.add_argument('--no_nystrom', action='store_true',
                    help='pcg: block-Jacobi preconditioner only (for testing)')
    ap.add_argument('--no_control_variates', action='store_true',
                    help='pcg: plain Hutchinson trace estimates (for testing)')
    a = ap.parse_args(argv)

    for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'FLEXIBLAS_NUM_THREADS'):
        os.environ[v] = str(a.num_threads)
    import numpy as np
    import pandas as pd
    from scipy.linalg import qr
    from fastgreml import __version__, inout, linalg
    from fastgreml.grm import GRMSet, DiagGRM, eigen, read_ids
    from fastgreml.reml import Model

    t_start = time.time()
    log = print
    log('fastgreml %s' % __version__)
    log('Dense linear algebra: %s' % linalg.load())
    traits = a.trait.split(',')
    wnames = a.error_weight_names.split(',') if a.error_weight_names else [''] * len(traits)
    if len(wnames) != len(traits):
        raise ValueError('the number of values in --error_weight_names must correspond to --trait.')
    h2 = [float(v) for v in a.heritability.split(',')]
    if len(h2) == 1:
        h2 = h2 * len(traits)
    if len(h2) != len(traits):
        raise ValueError('the number of values in --heritability must be 1 or correspond to --trait.')
    tol = max(a.tol, 1e-4)

    vc_names, vc_init = inout.read_grm_list(a.grm_list, a.binary_grm_file)
    K = len(vc_names)
    if a.keep:
        ids_grm = [ln.rstrip('\r\n') for ln in open(a.keep)]
    else:
        ids_grm = read_ids(vc_names[0])[0]
    phen = inout.read_table(a.phenotype_file)
    covar = inout.read_table(a.covariate_file or a.phenotype_file)
    if a.covariate_names == 'all':
        cnames0 = list(covar.columns)
    else:
        cnames0 = a.covariate_names.split(',') if a.covariate_names else []

    # ---- analyses: one joint (multi-trait) model, or one univariate model per trait ----
    events = a.cox_event.split(',') if a.cox_event else None
    if events is not None:
        if len(events) != len(traits) or a.binary:
            raise ValueError('--cox_event needs one event column per --trait (and no --binary).')
        # one model per (time, event) pair; individuals need both columns
        jobs = [([t, e], ['', ''], [h], a.output_file if len(traits) == 1 else '%s.%s' % (a.output_file, t))
                for t, e, h in zip(traits, events, h2)]
        log('%d GRM%s; Cox mixed model for: %s' % (K, '' if K == 1 else 's', ', '.join(traits)))
    elif a.pairwise and len(traits) > 2:
        jobs = [([traits[i], traits[j]], [wnames[i], wnames[j]], [h2[i], h2[j]],
                 '%s.%s.%s' % (a.output_file, traits[i], traits[j]))
                for i in range(len(traits)) for j in range(i + 1, len(traits))]
        log('%d GRM%s; %d traits analysed two at a time (%d bivariate models) with the GRMs held in memory' % (
            K, '' if K == 1 else 's', len(traits), len(jobs)))
    elif a.each_trait and len(traits) > 1:
        jobs = [([t], [w], [h], '%s.%s' % (a.output_file, t)) for t, w, h in zip(traits, wnames, h2)]
        log('%d GRM%s; %d traits analysed one at a time with the GRMs held in memory' % (
            K, '' if K == 1 else 's', len(traits)))
    else:
        jobs = [(traits, wnames, h2, a.output_file)]
        log('%d GRM%s in the model; %d trait%s: %s' % (K, '' if K == 1 else 's', len(traits),
                                                        '' if len(traits) == 1 else 's', ', '.join(traits)))
    if a.common_individuals and len(jobs) > 1:
        ids_grm = inout.build_design(ids_grm, phen, traits + (events or []), wnames + [''] * len(events or []),
                                     covar, cnames0, lambda *_: None)[0]
        log('%d individuals have all traits and covariates observed' % len(ids_grm))
    designs = [inout.build_design(ids_grm, phen, tr, wn, covar, cnames0, log) for tr, wn, _, _ in jobs]
    # individuals needed by any analysis: the GRMs are read from disk once, for their union
    need = set()
    for d in designs:
        need.update(d[0])
    ids_base = [i for i in ids_grm if i in need]
    t0 = time.time()
    base = GRMSet(vc_names, ids_base, nthreads=a.num_threads, log=log)
    t_load = time.time() - t0
    pos = {v: i for i, v in enumerate(ids_base)}
    cache = {}          # individual set -> (GRMSet, last Model) so that traits can share work
    summary = []
    for (tr, wn, h2j, out), (ids, Y, R, X, cnames) in zip(jobs, designs):
        t_job = time.time()
        n = len(ids)
        nongauss = a.binary or ('cox' if events is not None else None)
        if events is not None:                   # Y = [time, event]: a single-outcome model
            surv_time, surv_event = Y[:, 0].copy(), Y[:, 1].copy()
            tr, Y, R = tr[:1], Y[:, :1], R[:, :1]
        T = len(tr)
        log('\n=== %s: non-missing analysis set contains %d individuals ===' % (','.join(tr), n))
        if n < 10:
            raise ValueError('there are <10 individuals in analysis.')
        X, cnames = inout.independent_columns(X, cnames, log)
        pheno_mean = Y.mean(axis=0)
        Yc = Y - pheno_mean
        pheno_sd = np.sqrt((Yc ** 2).mean(axis=0))
        Ys = Yc / pheno_sd
        if events is not None:
            if not np.all((surv_event == 0) | (surv_event == 1)) or np.any(surv_time < 0):
                raise ValueError('--cox_event needs event indicators coded 0/1 and non-negative times.')
            log('Survival trait: %d events, %d censored' % (int(surv_event.sum()), int((1 - surv_event).sum())))
        elif a.binary:
            if T != 1 or not np.all((Y == 0) | (Y == 1)):
                raise ValueError('--binary needs traits coded 0/1 (analysed one at a time).')
            log('Binary trait: %d cases, %d controls; %s link' % (int(Y.sum()), int((1 - Y).sum()), a.binary))
        else:
            log('Phenotypic standard deviation(s): ' + ', '.join('%g' % v for v in pheno_sd))
        Q, Rq = qr(X, mode='economic')
        key = hash(tuple(ids))
        # Several univariate linear models: fit each on the full in-memory GRMs with its
        # missing individuals masked out, so that the probe products are shared by all
        # traits whatever their missingness (unless most of the sample would be padding).
        use_mask = (len(jobs) > 1 and a.solver != 'eigen' and not nongauss and T == 1 and
                    not np.any(R != 1) and n >= 0.8 * len(ids_base))
        mask = sel = None
        if use_mask:
            if 'base' not in cache:
                cache.clear()
            key = 'base'
            grms, prev = cache.get(key, (base, None))
            if n < len(ids_base):
                sel = np.array([pos[v] for v in ids], dtype=np.int64)
                mask = np.zeros(len(ids_base), dtype=bool)
                mask[sel] = True
        elif key in cache:
            grms, prev = cache[key]
        else:
            cache.clear()                               # keep at most one subset in memory
            if n == len(ids_base):
                grms = base
            else:
                grms = base.subset(np.array([pos[v] for v in ids], dtype=np.int64))
            prev = None
            if a.solver == 'eigen':
                # one eigendecomposition per set of individuals; every analysis on that set
                # then runs on the rotated data with a diagonal GRM
                if K != 1 or nongauss or np.any(R != 1):
                    raise ValueError('--solver eigen needs a single GRM, quantitative traits and no error weights.')
                t0 = time.time()
                U, evals = eigen(grms, a.double)
                grms = (DiagGRM(evals, grms.wt, grms.names), U)
                log('Eigendecomposition of the GRM: %.1f s' % (time.time() - t0))
        U = None
        if a.solver == 'eigen':
            grms, U = grms
            cache[key] = ((grms, U), None)
            Ys_orig, Q_orig = Ys, Q
            Ys = (U.T @ Ys.astype(U.dtype)).astype(np.float64)
            Q = (U.T @ Q.astype(U.dtype)).astype(np.float64)
        solver = a.solver
        if solver == 'auto':
            # exact (no probes) while an explicit inverse is cheap; beyond that Cholesky with
            # stochastic traces.  'pcg' (no factorisation) is for problems whose factor does
            # not fit in memory or would take too long.
            solver = 'direct' if n * T <= 12000 else 'chol'
        log('Solver: %s%s' % (solver, ' (double precision)' if a.double and solver == 'direct' else ''))
        if mask is None:
            Ym, Qm, Rm = Ys, Q, R
        else:                                    # zero rows for the masked individuals
            Ym, Qm, Rm = np.zeros((len(mask), 1)), np.zeros((len(mask), Q.shape[1])), None
            Ym[sel], Qm[sel] = Ys, Q
        model = Model(grms, Ym, Qm, rw=Rm, n_probes=a.num_random_vectors, seed=a.seed,
                      distribution=a.distribution, solver=solver, double=a.double, cg_tol=a.cg_tol,
                      control_variates=not a.no_control_variates, log=log, share=prev,
                      nystrom=not a.no_nystrom, mask=mask)
        if U is None:
            cache[key] = (grms, model)
        nv = K + 1
        if nongauss:
            from fastgreml import glmm, marginal
            if a.estimator == 'pql':
                fam = glmm.Cox(surv_time, surv_event) if nongauss == 'cox' else glmm.Binary(Y[:, 0], a.binary)
                res = glmm.fit_pql(model, fam, X, max_iter=max(a.num_iterations, 100),
                                   accelerate=not a.no_acceleration, log=log)
            else:
                if nongauss == 'cox':
                    fam = marginal.Cox(surv_time, surv_event, nthreads=a.num_threads)
                else:
                    prev_k = float(a.prevalence.split(',')[0]) if a.prevalence else None
                    fam = marginal.Binary(Y[:, 0], a.binary, prevalence=prev_k, nthreads=a.num_threads)
                    if prev_k is not None:
                        log('Case-control sample: population prevalence %g, sample case fraction %.4f' % (
                            prev_k, Y[:, 0].mean()))
                t0 = time.time()
                tau0 = marginal.moment_start(grms, fam, X)
                log('Initial VC values (pair moments): %s  (%.1f s)' % (
                    ' '.join('%.5g' % v for v in tau0), time.time() - t0))
                res = marginal.fit_reml(model, fam, X, tau0, max_iter=max(a.num_iterations, 60), log=log)
                log('Residual dispersion of the working model: %.4f (1 if the marginal model fits)' % res['theta_e'])
                if res['at_bound']:
                    log('NOTE: the total h2 reached the upper bound of %.2f.' % marginal.HMAX)
            tau, cov = res['tau'], res['cov_tau']
            hb, hbse = glmm.h2_underlying(tau, cov, nongauss)
            with open(out + '.glmm.vc.csv', 'w') as o:
                o.write('vc_name,m,tau,se\n')
                for i in range(K):
                    o.write('%s,%.8g,%.8g,%.8g\n' % (vc_names[i], grms.wt[i], tau[i], np.sqrt(cov[i, i])))
                o.write('total,NA,%.8g,%.8g\n' % (tau.sum(), np.sqrt(cov.sum())))
                o.write('h2_%s_scale,NA,%.8g,%.8g\n' % (nongauss, hb, hbse))
            with open(out + '.glmm.blue.csv', 'w') as o:
                o.write('covar,estimate,se\n')
                for j, cn in enumerate(cnames):
                    o.write('%s,%.8g,%.8g\n' % (cn, res['alpha'][j], np.sqrt(res['cov_alpha'][j, j])))
            log('\nVariance components on the %s scale:' % {'cox': 'log-hazard'}.get(nongauss, nongauss))
            for i in range(K):
                log('  %-14s tau = %-12.6g se = %.6g' % (os.path.basename(vc_names[i]), tau[i], np.sqrt(cov[i, i])))
            log('  total tau = %.6g (se %.6g);  h2 on the underlying scale = %.5f (se %.5f)' % (
                tau.sum(), np.sqrt(cov.sum()), hb, hbse))
            if res['mc_rel'] is not None:
                log('Monte-Carlo error of the estimates: %.2f%% of their standard error on average' % (
                    100 * res['mc_rel'].mean()))
            log('%s iterations: %d (%s)' % ('PQL' if a.estimator == 'pql' else 'REML', res['iterations'],
                                            'converged' if res['converged'] else 'NOT converged'))
            summary.append(dict(trait=tr[0], n=n, h2=hb, se=hbse, iterations=res['iterations'],
                                seconds=time.time() - t_job))
        else:
            if a.init == 'mph':
                theta0 = np.zeros(model.n_params)
                for g in range(T):
                    l = model.var_index[g]
                    v = vc_init.copy()
                    if v.sum() > 0:
                        v *= h2j[g] / v.sum()
                    theta0[l * nv:l * nv + K] = v
                    theta0[l * nv + K] = 1 - v.sum()
                for l, (g, k) in enumerate(model.blocks):
                    if g != k:
                        pc = float(Ys[:, g] @ Ys[:, k]) / n
                        vg = theta0[model.var_index[g] * nv:(model.var_index[g] + 1) * nv]
                        vk = theta0[model.var_index[k] * nv:(model.var_index[k] + 1) * nv]
                        theta0[l * nv:(l + 1) * nv] = np.sqrt(vg * vk) * pc
            elif a.solver == 'eigen' and T == 1:
                # one GRM, one trait, in the GRM's eigenbasis: this is the model of the suite's
                # shared REML (falconer.reml, also used for cis-heritability in fasttwas and
                # fastmesc).  Its one-dimensional profile search lands on the optimum, so the
                # iteration below only has to confirm it and supply the standard errors.
                from falconer import reml as core_reml
                h, s2, _ = core_reml.profile(Ys[:, 0], Q, grms.s)
                theta0 = np.array([h * s2, (1.0 - h) * s2])
                a.init = 'profile REML'
            else:
                theta0 = model.he_init()
                if model.he_fallback:
                    a.init = 'he at the boundary: even genetic / residual split'
            log('Initial VC values (%s):' % a.init)
            for l, (g, k) in enumerate(model.blocks):
                log('[%d]x[%d] = %s' % (g, k, ' '.join('%.5g' % v for v in theta0[l * nv:(l + 1) * nv])))
            theta = model.fit(theta0, max_iter=a.num_iterations, tol=tol)
            if sel is not None:
                model.ev['Pyb'] = model.ev['Pyb'][sel]
            if U is not None:                    # P y back in the original coordinates
                model.ev['Pyb'] = (U @ model.ev['Pyb'].astype(U.dtype)).astype(np.float64)
                Q = Q_orig
            write_outputs(a, out, model, theta, tr, vc_names, cnames, ids, X, Q, Rq, pheno_mean, pheno_sd,
                          solver, log)
            tot = theta[:K].sum() / theta[:nv].sum() if T == 1 else float('nan')
            summary.append(dict(trait=','.join(tr), n=n, h2=tot, iterations=len(model.history),
                                converged=model.converged, seconds=time.time() - t_job))
        tm = model.timing
        log('Timing (s): ' + ', '.join('%s=%.1f' % kv for kv in tm.items()) +
            ', this analysis=%.1f' % (time.time() - t_job))
        if solver in ('pcg', 'chol'):
            sv = model.solver
            log('Factorisations: %d; CG solves: %d, CG iterations per solve: %s; matrix-vector products: %d' % (
                sv.n_factor, len(sv.n_cg), ' '.join(map(str, sv.n_cg)), sv.n_matvec))
        model.solver = None                      # release the n x n work matrices
    if len(jobs) > 1:
        pd.DataFrame(summary).to_csv(a.output_file + '.summary.csv', index=False)
    log('\nLoad GRMs: %.1f s; total: %.1f s' % (t_load, time.time() - t_start))


def write_outputs(a, out, model, theta, traits, vc_names, cnames, ids, X, Q, Rq, pheno_mean, pheno_sd,
                  solver, log):
    import numpy as np
    import pandas as pd
    from fastgreml import inout
    T, K, n = model.T, model.K, len(ids)
    nv = K + 1
    cov = np.linalg.inv(model.AI)
    if solver != 'direct' and model.mc_rel is not None:
        # add the Monte-Carlo error of the trace estimates, as estimated from the probes
        cov = cov + cov @ np.diag(model.ev['grad_mc_sd'] ** 2) @ cov
    par, cov_s, pve, pve_var = inout.write_vc(out, model, theta, cov, traits, vc_names, pheno_sd)
    if T > 1:
        inout.write_cor(out, model, par, cov_s, traits, vc_names)
    with open(out + '.mq.iter.csv', 'w') as o:
        o.write('iter,num_traits,sample_size,num_GRMs,logLL,dLLpred,dogleg_Newton\n')
        for h in model.history:
            o.write('%d,%d,%d,%d,%s,%g,%g\n' % (h['iter'], T, n, K, 'NA' if h['logLL'] is None else '%.6g' % h['logLL'],
                                                 h['dLLpred'], h['dogleg_Newton']))
    ev = model.ev
    res = pd.DataFrame(ev['Pyb'] / pheno_sd[None, :], columns=traits)
    res.insert(0, 'IID', ids)
    res.to_csv(out + '.mq.py.csv', index=False)
    # fixed effects: back from the orthonormal basis to the covariates, and to the original units
    c = Q.shape[1]
    Rb = np.kron(np.eye(T), np.linalg.inv(Rq))
    blue = Rb @ (ev['Winv'] @ (ev['SX'].T @ model.y[:, 0]))
    blue_var = Rb @ ev['Winv'] @ Rb.T
    adj_mean = np.linalg.solve(X.T @ X, X.T @ np.ones(n))
    adj_pred = X @ adj_mean
    shifting = abs(adj_pred.max() - 1.0) < 1e-4 and abs(adj_pred.min() - 1.0) < 1e-4
    from math import erfc, sqrt
    with open(out + '.mq.blue.csv', 'w') as o:
        o.write('trait,covar,blue,se,pval' + ''.join(',%s.%s' % (t, cn) for t in traits for cn in cnames) + '\n')
        row_scale = np.repeat(pheno_sd, c)
        for g in range(T):
            b = blue[g * c:(g + 1) * c].copy()
            if shifting:
                b += adj_mean * pheno_mean[g] / pheno_sd[g]
            for j in range(c):
                l = g * c + j
                chi = blue[l] ** 2 / blue_var[l, l]
                pval = erfc(sqrt(chi) * sqrt(0.5)) if chi > 0 else 1.0
                o.write('%s,%s,%.8g,%.8g,%.6g,' % (traits[g], cnames[j], b[j] * pheno_sd[g],
                                                   np.sqrt(blue_var[l, l]) * pheno_sd[g], pval) +
                        ','.join('%.8g' % v for v in blue_var[l] * row_scale * pheno_sd[g]) + '\n')
    log('\nVariance components (original units):')
    for l, (g, k) in enumerate(model.blocks):
        for i in range(nv):
            p = l * nv + i
            log('  %s x %s  %-12s var = %-12.6g se = %-12.6g pve = %.5f (%.5f)' % (
                traits[g], traits[k], 'err' if i == K else os.path.basename(vc_names[i]), par[p],
                np.sqrt(cov_s[p, p]), pve[p], np.sqrt(pve_var[p, p])))
    if model.mc_rel is not None:
        log('Monte-Carlo error of the estimates (stochastic traces, %d probes): %.2f%% of their '
            'standard error on average, %.2f%% at most' % (a.num_random_vectors, 100 * model.mc_rel.mean(),
                                                         100 * model.mc_rel.max()))
    log('REML iterations: %d (%s)' % (len(model.history), 'converged' if model.converged else 'NOT converged'))
    if a.prevalence:
        # observed-scale h2 of a 0/1 trait -> liability scale: h2_l = h2_o K^2 (1-K)^2 / (z^2 P (1-P)),
        # K population prevalence, P sample case fraction, z normal density at the threshold
        from statistics import NormalDist
        prev = [float(v) for v in a.prevalence.split(',')]
        all_traits = a.trait.split(',')
        with open(out + '.liab.csv', 'w') as o:
            o.write('trait,vc_name,prevalence,sample_case_fraction,h2_observed,h2_liability,se\n')
            for g, t in enumerate(traits):
                Kp = prev[all_traits.index(t)] if len(prev) > 1 else prev[0]
                P = float(pheno_mean[g])
                if not (0 < Kp < 1 and 0 < P < 1):
                    continue
                z = NormalDist().pdf(NormalDist().inv_cdf(1 - Kp))
                fac = Kp ** 2 * (1 - Kp) ** 2 / (z ** 2 * P * (1 - P))
                l = model.var_index[g]
                idx = list(range(l * nv, l * nv + K))
                for name, h, v in [(os.path.basename(vc_names[i]), pve[l * nv + i], pve_var[l * nv + i, l * nv + i])
                                   for i in range(K)] + [('total', pve[idx].sum(), pve_var[np.ix_(idx, idx)].sum())]:
                    o.write('%s,%s,%g,%.6g,%.6g,%.6g,%.6g\n' % (t, name, Kp, P, h, h * fac, np.sqrt(v) * fac))
                log('Liability-scale h2 of %s (prevalence %g): %.5f (se %.5f)' % (
                    t, Kp, pve[idx].sum() * fac, np.sqrt(pve_var[np.ix_(idx, idx)].sum()) * fac))


if __name__ == '__main__':
    main()
