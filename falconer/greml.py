"""GREML in memory: variance components from relationship matrices held as arrays.

    from falconer import greml
    grms = greml.GRMSet.from_arrays([K1, K2], n_threads=1)     # once per set of matrices
    res = greml.fit(grms, y, X)                                 # -> GremlResult
    res.table()       # [Estimate('var_1', ...), ..., Estimate('h2', ...), ...]
    res.to_dict()     # flat, JSON-safe

    eig = greml.eigen(K)                     # one GRM, many phenotypes: decompose once,
    res = greml.h2_eigen(y, X, eig=eig)      # then O(n^2) per phenotype

This is the engine of `falconer greml` (fastgreml) without its files: `fit` runs the same
steps as one analysis of the program (standardize, QR of the covariates, solver choice,
starting values, the trust-region AI-REML fit) and returns every number the program writes,
computed by the same code (fastgreml.analysis.summarize).  `h2_eigen` is the suite's
shared one-GRM REML (falconer.reml) with the same result type.

Conventions (the same as the program's unless said otherwise):

* The model is y = X b + sum_i g_i + e with cov(g_i) = var_i * grms[i] / wt[i].  The GRMs
  are the caller's: their scaling, SNP weighting and normalisers are not changed.
* **Intercept.**  `fit(..., add_intercept=True)` (the default) puts an intercept column in
  front of X.  This differs from the program, which follows MPH and adds an intercept only
  when no covariates are named; pass add_intercept=False and your own intercept column to
  reproduce it.  `h2_eigen` always adds one (falconer.reml).
* Phenotypes are centred and divided by their population SD (divisor n) before the fit;
  every reported variance is back in the original units, PVE = var_i / sum of the
  variances of the same (co)variance block.
* Individuals with a missing (NaN) phenotype, covariate or error weight are dropped (the
  GRMs are subset in memory); `GremlResult.individuals` gives the rows that were used.
* Standard errors come from the average-information matrix at the last *evaluated*
  iterate: on convergence the returned estimates include the final, sub-tolerance dogleg
  step, which is never evaluated (as MPH).  With stochastic traces (solvers 'chol', 'pcg')
  the covariance includes the Monte-Carlo error of the trace estimates (`mc_rel`).
* log-likelihoods are relative to the model with no genetic variance (as MPH).

Indefinite components
---------------------
A relationship matrix need not be positive semi-definite: relatedness-disequilibrium
regression (Young et al. 2018) fits an offspring, a parental and an offspring-parent cross
term, and the cross term (R_op + R_op') is indefinite.  The model only needs the total
covariance H = sum_i var_i G_i + var_e I to be positive definite at the parameter values the
fit visits, and that is what the solvers of `fit` check:

* 'direct' and 'chol' form H and factorise it (Cholesky); a parameter value where H is not
  positive definite is rejected (the trust region shrinks), the traces are exact ('direct')
  or Hutchinson estimates, which are unbiased for any symmetric matrix ('chol', 'pcg');
* 'pcg' needs no factor; its conjugate gradients stop with an error on a non-positive
  curvature, which again rejects the step.  Its Nystrom preconditioner keeps only the
  positive part of the genetic covariance's sketch (still a valid preconditioner);
* 'eigen' (one GRM) is exact for negative eigenvalues too, but its profile-REML start
  treats them as zero, so `fit` starts it from Haseman-Elston instead when the GRM is
  indefinite.

Variance components may then be negative where H allows it (a cross-term covariance
usually is), and are reported as estimated.  If H is not positive definite at the starting
values, `fit` raises `ValueError`; give positive-definite starting values with `init=`.

The shared one-GRM core is different: `falconer.reml.eigen` sets eigenvalues below 1e-10 to
zero and its profile search clips them, which for an indefinite matrix silently fits a
different matrix.  `eigen` and `h2_eigen` therefore refuse an indefinite matrix (ValueError);
use `fit` for it.

Threads: every function takes n_threads, used for the GRM kernels (OpenMP, per call) and as
a BLAS limit scoped to the call (falconer.threads.blas_threads); nothing is set globally.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ._tools import import_tool
from .results import Result
from .threads import blas_threads

__all__ = ['GRMSet', 'GremlResult', 'fit', 'fit_glmm', 'eigen', 'h2_eigen']

_INIT_MAX_TOL = 1e-4          # the program's floor on tol (fastgreml.py)
_NEG_EIG_TOL = 1e-6           # relative size of a negative eigenvalue that makes a GRM indefinite


def __getattr__(name):        # GRMSet is fastgreml's class, imported on first use
    if name == 'GRMSet':
        return import_tool('fastgreml', 'grm').GRMSet
    raise AttributeError("module 'falconer.greml' has no attribute %r" % name)


@dataclass
class GremlResult(Result):
    """The result of `fit` or `h2_eigen`.

    Layout of the parameter vectors (`var`, `var_se`, `pve`, `pve_se`, `theta`, rows of
    `cov`): one block per trait pair (g, k), k <= g, in the order of `blocks`; each block
    holds the K GRM components followed by the error term.  `names` labels them.

    table() names (T = 1 has no suffixes; with several traits a variance gets ".<trait>"
    and a covariance or correlation ".<trait_k>.<trait_g>", the traits in input order):
        var_<i>, var_e              (co)variance of GRM component i = 1..K, error (cov_<i>,
                                    cov_e for a pair of traits), original units
        h2_<i>, h2                  PVE of component i, and their sum over the K GRMs
        enrich_<i>                  enrichment of component i (K > 1)
        rg_<i>, rg_e, rg_g          genetic correlation per component, of the errors, and
                                    of the total genetic effects (T > 1)
        h2_liab_<i>, h2_liab        liability-scale PVE (when a prevalence is given)
        beta_<covariate>            fixed effects, original units ("beta_intercept")
    """
    traits: list
    components: list
    covariates: list
    blocks: list
    names: list
    n: int
    var: np.ndarray
    var_se: np.ndarray
    cov: np.ndarray
    pve: np.ndarray
    pve_se: np.ndarray
    h2: np.ndarray
    h2_se: np.ndarray
    logL: float
    converged: bool
    n_iter: int
    solver: str
    theta: np.ndarray = None            # standardized units (the fit's parameters)
    pve_cov: np.ndarray = None
    enrichment: np.ndarray = None
    enrichment_se: np.ndarray = None
    enrichment_cov: np.ndarray = None
    rg: np.ndarray = None               # (K + 2, T, T): components, error, total genetic
    rg_se: np.ndarray = None
    beta: np.ndarray = None             # (T, c) fixed effects, original units
    beta_se: np.ndarray = None
    beta_p: np.ndarray = None
    beta_cov: np.ndarray = None         # (T c, T c), trait-major
    prevalence: np.ndarray = None       # (T,) as given (NaN: none)
    h2_liab: np.ndarray = None          # (T, K + 1): components, then total
    h2_liab_se: np.ndarray = None
    lrt: float = math.nan               # h2_eigen: 2 (logL - logL of the null model)
    pval: float = math.nan              # h2_eigen: 0.5 P(chi2_1 > lrt)
    mc_rel: np.ndarray = None           # Monte-Carlo SD / sampling SD per parameter
    history: dict = None                # per iteration: iter, logLL, dLLpred, dogleg_Newton, grad_norm
    pheno_mean: np.ndarray = None
    pheno_sd: np.ndarray = None
    Py: np.ndarray = field(default=None, repr=False)            # (n_used, T), P y / SD
    individuals: np.ndarray = field(default=None, repr=False)   # rows of the input used
    model: object = field(default=None, repr=False)             # for fit(..., share=)

    _dict_exclude = ('Py', 'individuals', 'model')

    def _params(self):
        T, K = len(self.traits), len(self.components)
        nv = K + 1
        for p, nm in enumerate(self.names):
            yield nm, None, (), self.var[p], self.var_se[p]
        for g in range(T):
            sfx = _sfx(self.traits, g)
            l = self.blocks.index((g, g))
            for i in range(K):
                yield 'h2_%d%s' % (i + 1, sfx), None, (), self.pve[l * nv + i], self.pve_se[l * nv + i]
            yield 'h2' + sfx, None, (), self.h2[g], self.h2_se[g]
            if K > 1 and self.enrichment is not None:
                for i in range(K):
                    yield 'enrich_%d%s' % (i + 1, sfx), None, (), self.enrichment[l * nv + i], self.enrichment_se[l * nv + i]
        if self.rg is not None:
            for g, k in self.blocks:
                if g == k:
                    continue
                sfx = _sfx(self.traits, k, g)
                for i in range(K + 2):
                    lab = str(i + 1) if i < K else ('e' if i == K else 'g')
                    yield 'rg_%s%s' % (lab, sfx), None, (), self.rg[i, g, k], self.rg_se[i, g, k]
        if self.h2_liab is not None:
            for g in range(T):
                if not np.isfinite(self.h2_liab[g, K]):
                    continue
                sfx = _sfx(self.traits, g)
                for i in range(K):
                    yield 'h2_liab_%d%s' % (i + 1, sfx), None, (), self.h2_liab[g, i], self.h2_liab_se[g, i]
                yield 'h2_liab' + sfx, None, (), self.h2_liab[g, K], self.h2_liab_se[g, K]
        if self.beta is not None:
            for g in range(T):
                sfx = _sfx(self.traits, g)
                for j, cn in enumerate(self.covariates):
                    yield 'beta_%s%s' % (cn, sfx), None, (), self.beta[g, j], self.beta_se[g, j]


def _sfx(traits, *gs):
    return '' if len(traits) == 1 else ''.join('.' + traits[g] for g in gs)


def _param_names(traits, K, blocks):
    out = []
    for g, k in blocks:
        kind = 'var' if g == k else 'cov'
        sfx = _sfx(traits, g) if g == k else _sfx(traits, k, g)
        out += ['%s_%d%s' % (kind, i + 1, sfx) for i in range(K)] + ['%s_e%s' % (kind, sfx)]
    return out


def _sd(M):
    with np.errstate(invalid='ignore'):
        return np.sqrt(np.diag(M))


def _logger(log, msgs):
    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)
    return say


def _as_grmset(grms, n_threads):
    if hasattr(grms, 'G') and hasattr(grms, 'wt') and hasattr(grms, 'lincomb'):
        return grms
    GRMSet = import_tool('fastgreml', 'grm').GRMSet
    return GRMSet.from_arrays(grms, n_threads=n_threads or 1)


def fit(grms, Y, X=None, rw=None, *, solver='auto', init='he', double=False, n_probes=100, seed=0,
        distribution='Rademacher', cg_tol=1e-5, max_iter=20, tol=0.01, add_intercept=True,
        prevalence=None, share=None, log=None, n_threads=None, traits=None, covariate_names=None,
        grm_names=None, h2_init=0.5, vc_init=None, control_variates=True, nystrom=True):
    """REML fit of a (multi-component, multi-trait) linear mixed model.  Returns a
    GremlResult (see the module docstring for the conventions).

    grms      a GRMSet (GRMSet.from_arrays, or read from files), or a list of K (n, n)
              arrays (converted with from_arrays, normalisers 1; pass a GRMSet to reuse it)
    Y         (n,) or (n, T) phenotypes in original units; NaN = missing
    X         (n, c) covariates or None.  With add_intercept=True (default) an intercept is
              put in front; the program (MPH) adds one only when no covariates are named.
              Linearly dependent columns are dropped (as the program, with a message)
    rw        (n, T) error-variance weights or None
    solver    'auto' (direct up to n T = 12000, chol above), 'direct' (exact traces;
              single precision unless double=True), 'chol', 'pcg' (stochastic traces with
              n_probes probes), or 'eigen' (one GRM, no error weights: one O(n^3)
              eigendecomposition per call; for many phenotypes see h2_eigen)
    init      'he' (Haseman-Elston; for 'eigen' with one trait, profile REML), 'mph' (h2_init
              split over the GRMs in proportion to vc_init), or an array of starting values in
              standardized units, layout as GremlResult.theta
    tol       convergence: predicted change of log-L below tol (floored at 1e-4, as the
              program)
    prevalence  population prevalence of 0/1 traits (one value, or one per trait, None for
              none): adds the liability-scale PVE (Lee et al. 2011)
    share     a previous GremlResult (or Model) fitted on the same GRMSet object and the same
              individuals: its random probes and their products with the GRMs are reused
    log       callable for the progress lines (all lines also go to result.messages)
    """
    t_start = time.time()
    msgs = []
    say = _logger(log, msgs)
    fg_analysis = import_tool('fastgreml', 'analysis')
    inout = import_tool('fastgreml', 'inout')
    grm_mod = import_tool('fastgreml', 'grm')
    Model = import_tool('fastgreml', 'reml').Model
    from scipy.linalg import qr

    G = _as_grmset(grms, n_threads)
    nt = int(n_threads) if n_threads else G.nt
    n_all, K = G.n, G.K
    comps = [str(v) for v in (G.names if grm_names is None else grm_names)]
    if len(comps) != K:
        raise ValueError('grm_names must name each GRM')
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or Y.shape[0] != n_all:
        raise ValueError('Y must have one row per individual of the GRMs (%d), got %s' % (n_all, Y.shape))
    T = Y.shape[1]
    traits = list(traits) if traits is not None else (['y'] if T == 1 else ['y%d' % (g + 1) for g in range(T)])
    if len(traits) != T:
        raise ValueError('traits must name each column of Y')
    if X is None:
        X = np.zeros((n_all, 0))
        cnames = []
    else:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        if X.shape[0] != n_all:
            raise ValueError('X must have one row per individual (%d), got %s' % (n_all, X.shape))
        cnames = list(covariate_names) if covariate_names is not None else \
            ['x%d' % (j + 1) for j in range(X.shape[1])]
        if len(cnames) != X.shape[1]:
            raise ValueError('covariate_names must name each column of X')
    if add_intercept:
        X = np.column_stack([np.ones(n_all), X])
        cnames = ['intercept'] + cnames
    if X.shape[1] == 0:
        raise ValueError('no fixed effects: add_intercept=False needs covariates in X')
    if rw is not None:
        rw = np.asarray(rw, dtype=np.float64)
        rw = rw[:, None] if rw.ndim == 1 else rw
        if rw.shape != (n_all, T):
            raise ValueError('rw must be (n, T) = (%d, %d)' % (n_all, T))
    if prevalence is not None:
        pv = list(prevalence) if np.ndim(prevalence) else [prevalence] * T
        if len(pv) != T:
            raise ValueError('prevalence: one value, or one per trait')
        prevalence = [None if v is None or not np.isfinite(v) else float(v) for v in pv]

    with blas_threads(nt):
        # ---- individuals with everything observed
        ok = np.all(np.isfinite(Y), axis=1) & np.all(np.isfinite(X), axis=1)
        if rw is not None:
            ok &= np.all(np.isfinite(rw), axis=1)
        used = np.nonzero(ok)[0]
        if len(used) < n_all:
            say('%d of %d individuals have every trait and covariate observed' % (len(used), n_all))
            Gs = G.subset(used)
            Y, X = Y[used], X[used]
            rw = None if rw is None else rw[used]
        else:
            Gs = G
        n = len(used)
        if n < 10:
            raise ValueError('there are <10 individuals in analysis.')
        X, cnames = inout.independent_columns(X, cnames, say)
        pheno_mean, pheno_sd, Ys = fg_analysis.standardize(Y)
        if not np.all(pheno_sd > 0):
            raise ValueError('a phenotype has no variance')
        Q, Rq = qr(X, mode='economic')
        solver = fg_analysis.choose_solver(solver, n, T)
        say('Solver: %s%s' % (solver, ' (double precision)' if double and solver == 'direct' else ''))
        U = evals = None
        grms_fit = Gs
        if solver == 'eigen':
            if K != 1 or rw is not None:
                raise ValueError("solver='eigen' needs a single GRM and no error weights")
            t0 = time.time()
            U, evals = grm_mod.eigen(Gs, double)
            grms_fit = grm_mod.DiagGRM(evals, Gs.wt, Gs.names)
            say('Eigendecomposition of the GRM: %.1f s' % (time.time() - t0))
            Q_orig = Q
            Ys = (U.T @ Ys.astype(U.dtype)).astype(np.float64)
            Q = (U.T @ Q.astype(U.dtype)).astype(np.float64)
        prev = share.model if isinstance(share, GremlResult) else share
        if prev is not None and (getattr(prev, 'grms', None) is not grms_fit or getattr(prev, '_base', None) is None):
            say('share= ignored: the previous model was fitted on other GRMs or individuals')
            prev = None
        model = Model(grms_fit, Ys, Q, rw=rw, n_probes=n_probes, seed=seed, distribution=distribution,
                      solver=solver, double=double, cg_tol=cg_tol, control_variates=control_variates,
                      log=say, share=prev, nystrom=nystrom)
        # ---- starting values
        if isinstance(init, str) and init == 'mph':
            vci = np.ones(K) if vc_init is None else np.asarray(vc_init, dtype=np.float64)
            h2s = [h2_init] * T if np.ndim(h2_init) == 0 else list(h2_init)
            theta0, label = fg_analysis.mph_start(model, Ys, vci, h2s), 'mph'
        elif isinstance(init, str) and init == 'he':
            indefinite = evals is not None and evals.min() < -_NEG_EIG_TOL * max(abs(evals).max(), 1e-300)
            if solver == 'eigen' and T == 1 and not indefinite:
                theta0, label = fg_analysis.profile_start(Ys[:, 0], Q, grms_fit.s), 'profile REML'
            else:
                theta0, label = model.he_init(), 'he'
                if model.he_fallback:
                    label = 'he at the boundary: even genetic / residual split'
        elif isinstance(init, str):
            raise ValueError("init must be 'he', 'mph' or an array of starting values")
        else:
            theta0, label = np.array(init, dtype=np.float64), 'given'
            if theta0.shape != (model.n_params,):
                raise ValueError('init: %d starting values needed' % model.n_params)
        for line in fg_analysis.start_lines(model, theta0, label):
            say(line)
        try:
            theta = model.fit(theta0, max_iter=max_iter, tol=max(tol, _INIT_MAX_TOL))
        except ValueError as e:
            if 'not positive definite at the initial' in str(e):
                raise ValueError('%s  The covariance H = sum_i var_i G_i + var_e I must be positive '
                                 'definite at the starting values; with indefinite components (a '
                                 'cross term) give starting values that keep it so (init=...).' % e)
            raise
        if U is not None:                        # P y back in the original coordinates
            model.ev['Pyb'] = (U @ model.ev['Pyb'].astype(U.dtype)).astype(np.float64)
            Q = Q_orig
        s = fg_analysis.summarize(model, theta, X, Q, Rq, pheno_mean, pheno_sd, solver, prevalence)
        for line in fg_analysis.report_lines(model, s, traits, comps, n_probes):
            say(line)
    diag = dict(init=label, he_fallback=bool(getattr(model, 'he_fallback', False)), tol=max(tol, _INIT_MAX_TOL),
                se_at='last evaluated iterate (before the final dogleg step)')
    if solver in ('pcg', 'chol'):
        sv = model.solver
        diag.update(n_factor=sv.n_factor, n_cg_solves=len(sv.n_cg), n_cg_iter=list(sv.n_cg), n_matvec=sv.n_matvec)
    if evals is not None:
        diag['min_eigenvalue'] = float(evals.min())
    timing = dict(model.timing)
    timing['total'] = time.time() - t_start
    model.solver = None                          # release the n x n work matrices
    return _result_from_summary(s, model, traits, comps, cnames, n, solver, msgs, timing,
                                diag, prevalence, pheno_mean, pheno_sd, used)


def _result_from_summary(s, model, traits, comps, cnames, n, solver, msgs, timing, diag, prevalence,
                         pheno_mean, pheno_sd, used):
    T, K = model.T, model.K
    blocks = [tuple(b) for b in model.blocks]
    rg = rg_se = None
    if T > 1:
        rg = np.full((K + 2, T, T), np.nan)
        rg_se = np.full((K + 2, T, T), np.nan)
        for i in range(K + 2):
            np.fill_diagonal(rg[i], 1.0)
            np.fill_diagonal(rg_se[i], 0.0)
        for j, g, k, r, se in s['cor']:
            i = K + 1 if j is None else j
            rg[i, g, k] = rg[i, k, g] = r
            rg_se[i, g, k] = rg_se[i, k, g] = se
    liab = s['liability']
    hist = None
    if s['history']:
        keys = list(s['history'][0].keys())
        hist = {key: [h.get(key) for h in s['history']] for key in keys}
        hist['logLL'] = [math.nan if v is None else float(v) for v in hist['logLL']]
    return GremlResult(
        traits=list(traits), components=comps, covariates=list(cnames), blocks=blocks,
        names=_param_names(traits, K, blocks), n=int(n), var=s['var'], var_se=_sd(s['cov']), cov=s['cov'],
        pve=s['pve'], pve_se=_sd(s['pve_cov']), h2=s['h2'], h2_se=np.sqrt(np.maximum(s['h2_var'], 0.0)),
        logL=math.nan if s['logL'] is None else float(s['logL']), converged=s['converged'],
        n_iter=len(s['history']), solver=solver, theta=s['theta'], pve_cov=s['pve_cov'],
        enrichment=np.where(s['enrichment'] == 0, np.nan, s['enrichment']) if K > 1 else None,
        enrichment_se=np.where(np.diag(s['enrichment_cov']) == 0, np.nan, _sd(s['enrichment_cov'])) if K > 1 else None,
        enrichment_cov=s['enrichment_cov'] if K > 1 else None,
        rg=rg, rg_se=rg_se, beta=s['beta'], beta_se=s['beta_se'], beta_p=s['beta_p'], beta_cov=s['beta_cov'],
        prevalence=None if prevalence is None else np.array([math.nan if v is None else v for v in prevalence]),
        h2_liab=None if liab is None else liab['h2'], h2_liab_se=None if liab is None else liab['se'],
        mc_rel=s['mc_rel'], history=hist, pheno_mean=np.asarray(pheno_mean), pheno_sd=np.asarray(pheno_sd),
        Py=s['Py'], individuals=used, model=model, messages=msgs, timing=timing, diagnostics=diag)


def fit_glmm(grms, y, X=None, **kw):
    """Binary (logit / probit) and Cox mixed models in memory: not implemented yet.  The
    program's path is `falconer greml --binary ... | --cox_event ...` (fastgreml.glmm /
    fastgreml.marginal)."""
    raise NotImplementedError('falconer.greml.fit_glmm is not implemented yet; use the program '
                              '(falconer greml --binary / --cox_event) for binary and survival traits')


# ---------------------------------------------------------------------------------------
# one GRM, many phenotypes: the shared core (falconer.reml)
# ---------------------------------------------------------------------------------------
def _check_psd(S, dropped=0.0):
    '''dropped: total of the negative eigenvalues already set to zero.'''
    scale = max(float(np.max(np.abs(S))) if len(S) else 0.0, 1e-300)
    neg = float(np.sum(S[S < 0])) - dropped
    if neg < -_NEG_EIG_TOL * scale:
        raise ValueError('the GRM is not positive semi-definite (negative eigenvalues totalling %.3g, '
                         'against a largest eigenvalue of %.3g): the one-GRM REML (falconer.reml) would '
                         'treat them as zero and fit a different matrix.  Use falconer.greml.fit for '
                         'indefinite matrices.' % (neg, scale))


def eigen(K, n_threads=1):
    """(S, U) of a GRM for h2_eigen, by falconer.reml.eigen (eigenvalues below 1e-10 set to
    zero).  Raises ValueError for an indefinite matrix, whose negative eigenvalues that
    rounding would silently drop."""
    from . import reml as core
    K = np.asarray(K, dtype=np.float64)
    with blas_threads(n_threads):
        S, U = core.eigen(K)
    # eigenvalues zeroed by falconer.reml.eigen show up as an excess of sum(S) over tr(K)
    # (positive ones below 1e-10 contribute at most n * 1e-10)
    dropped = float(S.sum() - np.trace(K)) - len(S) * 1e-10
    _check_psd(S, dropped=max(dropped, 0.0))
    return S, U


def h2_eigen(y, X=None, *, eig=None, K=None, n_threads=1):
    """One GRM, one phenotype: REML by falconer.reml (profile search, Newton polish, LRT),
    O(n^2) per phenotype once the GRM is decomposed: eig = eigen(K), reused for every
    phenotype and replicate on the same individuals.  Give eig or K.

    y (n,) in original units, no missing values; X (n, c) covariates WITHOUT an intercept
    (one is always added).  Returns a GremlResult with T = K = 1: var = [vg, ve], cov their
    2 x 2 sampling covariance (inverse observed information), pve = [h2, 1 - h2],
    logL relative to the null model, lrt and pval; no fixed effects.  Raises ValueError for
    an indefinite GRM."""
    from . import reml as core
    t0 = time.time()
    if eig is None:
        if K is None:
            raise ValueError('give eig=(S, U) or K')
        eig = eigen(K, n_threads=n_threads)
    else:
        _check_psd(np.asarray(eig[0]))
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = len(y)
    if len(eig[0]) != n:
        raise ValueError('y has %d values for a GRM of %d individuals' % (n, len(eig[0])))
    if X is not None:
        X = np.asarray(X, dtype=np.float64)
        X = X[:, None] if X.ndim == 1 else X
        if X.shape[0] != n:
            raise ValueError('X must have one row per individual')
        if X.shape[1] and np.any(np.ptp(X, axis=0) == 0):
            raise ValueError('X has a constant column: h2_eigen always adds the intercept itself')
        if X.shape[1] == 0:
            X = None
    if not np.all(np.isfinite(y)) or (X is not None and not np.all(np.isfinite(X))):
        raise ValueError('h2_eigen needs complete data (no NaN); use fit for missing values')
    with blas_threads(n_threads):
        r = core.reml(None, y, X, eig=eig)
    V = np.asarray(r['cov'], dtype=np.float64)
    hsq, hse = r['hsq'], r['hsq_se']
    sd = float(np.sqrt(np.mean((y - y.mean()) ** 2)))
    msgs = ['h2 = %.5f (se %.5f); vg = %.6g, ve = %.6g; LRT = %.4g, P = %.4g' % (hsq, hse, r['vg'], r['ve'],
                                                                                  r['lrt'], r['pval'])]
    return GremlResult(
        traits=['y'], components=['grm1'], covariates=['intercept'] + ['x%d' % (j + 1) for j in
                                                                    range(0 if X is None else X.shape[1])],
        blocks=[(0, 0)], names=['var_1', 'var_e'], n=n, var=np.array([r['vg'], r['ve']]), var_se=_sd(V), cov=V,
        pve=np.array([hsq, 1.0 - hsq]), pve_se=np.array([hse, hse]), h2=np.array([hsq]), h2_se=np.array([hse]),
        logL=float(r['logL'] - r['logL0']), converged=True, n_iter=0, solver='eigen (falconer.reml)',
        theta=np.array([r['vg'], r['ve']]) / sd ** 2, lrt=float(r['lrt']), pval=float(r['pval']),
        pheno_mean=np.array([y.mean()]), pheno_sd=np.array([sd]), individuals=np.arange(n),
        messages=msgs, timing=dict(total=time.time() - t0),
        diagnostics=dict(boundary=bool(hsq == 0.0), min_eigenvalue=float(np.min(eig[0]))))
