"""GREML in memory: variance components from relationship matrices held as arrays.

    from falconer import greml
    grms = greml.GRMSet.from_arrays([K1, K2], n_threads=1)     # once per set of matrices
    res = greml.fit(grms, y, X, grm_names=['snp', 'rare'])     # -> GremlResult
    res.table()       # [Estimate('var[snp]', ...), ..., Estimate('h2', ...), ...]
    res.get('h2', 'snp')                                        # Estimate('h2[snp]', ...)
    res.to_dict()     # flat, JSON-safe

    eig = greml.eigen(K)                     # one GRM, many phenotypes: decompose once,
    res = greml.h2_eigen(y, X, eig=eig)      # then O(n^2) per phenotype

This is the engine of `falconer greml` (fastgreml) without its files: `fit` runs the same
steps as one analysis of the program (standardize, QR of the covariates, solver choice,
starting values, the trust-region AI-REML fit) and returns every number the program writes,
computed by the same code (fastgreml.analysis.summarize).  One step is added by default:
the standard errors, P y and the fixed effects are evaluated at the returned estimates, where
the program takes them one step earlier (se_at='last_iterate' reproduces the program's
numbers exactly; see the conventions below).  `h2_eigen` is the suite's
shared one-GRM REML (falconer.reml) with the same result type.

Conventions (the same as the program's unless said otherwise):

* The model is y = X b + sum_i g_i + e with cov(g_i) = var_i * grms[i] / wt[i].  The GRMs
  are the caller's: their scaling, SNP weighting and normalisers are not changed.
* **Intercept.**  `fit(..., add_intercept=True)` (the default) puts an intercept column in
  front of X.  This differs from the program, which follows MPH and adds an intercept only
  when no covariates are named; pass add_intercept=False and your own intercept column to
  reproduce it.  `h2_eigen` always adds one (falconer.reml).
* Phenotypes are centered and divided by their population SD (divisor n) before the fit;
  every reported variance is back in the original units, PVE = var_i / sum of the
  variances of the same (co)variance block.
* Individuals with a missing (NaN) phenotype, covariate or error weight are dropped (the
  GRMs are subset in memory); `GremlResult.individuals` gives the rows that were used.
* Standard errors come from the average-information matrix, the matrix the iterations
  use (see `fit`, "Algorithm and standard errors"), evaluated at the returned estimates.
  The program instead reports it at the last *evaluated* iterate, one sub-tolerance dogleg
  step before them (as MPH); `fit(..., se_at='last_iterate')` reproduces that.  With
  stochastic traces (solvers 'chol', 'pcg') the covariance includes the Monte-Carlo error
  of the trace estimates (`mc_rel`).  `h2_eigen` reports the same kind by default (se='ai').
* log-likelihoods are relative to the model with no genetic variance (as MPH).
* Names (see falconer.results): a GRM component is labeled by `grm_names` (default "1",
  "2", ...), a fixed effect by its covariate name, and the trait names appear only when
  there are several traits: 'var[1]', 'var_e', 'h2[1]', 'h2', 'cov[snp](y1,y2)',
  'rg_g(y1,y2)', 'beta[age]'.

Enrichment
----------
The enrichment of component i is its share of the genetic variance divided by its share of
the SNPs, (var_i / sum_j var_j) / (m_i / sum_j m_j).  It means something only when the GRMs
are built from a partition of the SNPs (as in S-LDSC-style analyses) and m_i are their SNP
counts.  The program always writes it, with m_i the GRM files' SNP weights.  The API reports
it (`enrichment`, `enrichment_se`, `enrichment_cov` and the 'enrichment[...]' rows of
`table()`) only when there are several GRMs, the GRMSet carries SNP counts (read from MPH
files, or `GRMSet.from_arrays(..., wt=counts)`) and no GRM is indefinite; otherwise the
arrays are NaN, `table()` leaves them out and `diagnostics['enrichment']` says why.  A GRM
counts as indefinite when a short Lanczos run (60 steps) finds an eigenvalue below -1e-4
times its largest; that is certain to catch a relatedness-disequilibrium cross term, whose
negative eigenvalues are as large as its positive ones, but may miss a matrix whose negative
eigenvalues are tiny.

Indefinite components
---------------------
A relationship matrix need not be positive semi-definite: relatedness-disequilibrium
regression (Young et al. 2018) fits an offspring, a parental and an offspring-parent cross
term, and the cross term (R_op + R_op') is indefinite.  The model only needs the total
covariance H = sum_i var_i G_i + var_e I to be positive definite at the parameter values the
fit visits, and that is what the solvers of `fit` check:

* 'direct' and 'chol' form H and factorize it (Cholesky); a parameter value where H is not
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
from .results import Result, estimate_name
from .threads import blas_threads

__all__ = ['GRMSet', 'GremlResult', 'fit', 'fit_glmm', 'eigen', 'h2_eigen']

_INIT_MAX_TOL = 1e-4          # the program's floor on tol (fastgreml.py)
_NEG_EIG_TOL = 1e-6           # relative size of a negative eigenvalue that makes a GRM indefinite
_LANCZOS_STEPS = 60           # enrichment: Lanczos steps of the indefiniteness check
_LANCZOS_NEG_TOL = 1e-4       # ... and the relative size of a negative Ritz value that counts


def __getattr__(name):        # GRMSet is fastgreml's class, imported on first use
    if name == 'GRMSet':
        return import_tool('fastgreml', 'grm').GRMSet
    raise AttributeError("module 'falconer.greml' has no attribute %r" % name)


@dataclass
class GremlResult(Result):
    """The result of `fit` or `h2_eigen`.

    Layout of the parameter vectors (`var`, `var_se`, `pve`, `pve_se`, `theta`, rows of
    `cov`): one block per trait pair (g, k), k <= g, in the order of `blocks`; each block
    holds the K GRM components followed by the error term.  `names` gives their display
    names.  `components`: the GRM labels (grm_names); `traits`: the trait names.

    table() rows, as (param, label): <c> is a GRM label, traits are given only when T > 1,
    one trait (t) for a trait's own quantities and two (t_k,t_g), in input order, for a pair:
        ('var', c), ('var_e', None)     (co)variance of a GRM component and of the error,
        ('cov', c), ('cov_e', None)     original units: 'var[c]', 'var_e', 'cov[c](t1,t2)'
        ('h2', c), ('h2', None)         PVE of a component, and their sum over the GRMs
        ('enrichment', c)               enrichment of a component (see the module docstring)
        ('rg', c), ('rg_e', None),      genetic correlation per component, of the errors, and
        ('rg_g', None)                  of the total genetic effects (T > 1)
        ('h2_liab', c), ('h2_liab', None)  liability-scale PVE (when a prevalence is given)
        ('beta', covariate)             fixed effects, original units ('beta[intercept]')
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
    history: dict = None                # per iteration: iter, logLL, dLLpred, dogleg_Newton, grad_norm;
                                        # with se_at='estimates' one more row, at_estimates=True
    pheno_mean: np.ndarray = None
    pheno_sd: np.ndarray = None
    Py: np.ndarray = field(default=None, repr=False)            # (n_used, T), P y / SD
    individuals: np.ndarray = field(default=None, repr=False)   # rows of the input used
    model: object = field(default=None, repr=False)             # for fit(..., share=)

    _dict_exclude = ('Py', 'individuals', 'model')

    def _params(self):
        T, K = len(self.traits), len(self.components)
        nv = K + 1
        comps = self.components
        for l, (g, k) in enumerate(self.blocks):
            kind, ts = ('var', _tr(self.traits, g)) if g == k else ('cov', _tr(self.traits, k, g))
            for i in range(K):
                yield kind, comps[i], ts, self.var[l * nv + i], self.var_se[l * nv + i]
            yield kind + '_e', None, ts, self.var[l * nv + K], self.var_se[l * nv + K]
        enrich = self.enrichment is not None and bool(np.any(np.isfinite(self.enrichment)))
        for g in range(T):
            ts = _tr(self.traits, g)
            l = self.blocks.index((g, g))
            for i in range(K):
                yield 'h2', comps[i], ts, self.pve[l * nv + i], self.pve_se[l * nv + i]
            yield 'h2', None, ts, self.h2[g], self.h2_se[g]
            if enrich:
                for i in range(K):
                    yield 'enrichment', comps[i], ts, self.enrichment[l * nv + i], self.enrichment_se[l * nv + i]
        if self.rg is not None:
            for g, k in self.blocks:
                if g == k:
                    continue
                ts = _tr(self.traits, k, g)
                for i in range(K + 2):
                    param, lab = ('rg', comps[i]) if i < K else ('rg_e' if i == K else 'rg_g', None)
                    yield param, lab, ts, self.rg[i, g, k], self.rg_se[i, g, k]
        if self.h2_liab is not None:
            for g in range(T):
                if not np.isfinite(self.h2_liab[g, K]):
                    continue
                ts = _tr(self.traits, g)
                for i in range(K):
                    yield 'h2_liab', comps[i], ts, self.h2_liab[g, i], self.h2_liab_se[g, i]
                yield 'h2_liab', None, ts, self.h2_liab[g, K], self.h2_liab_se[g, K]
        if self.beta is not None:
            for g in range(T):
                ts = _tr(self.traits, g)
                for j, cn in enumerate(self.covariates):
                    yield 'beta', cn, ts, self.beta[g, j], self.beta_se[g, j]


def _tr(traits, *gs):
    """The traits an estimate is about: none for a single-trait fit."""
    return () if len(traits) == 1 else tuple(traits[g] for g in gs)


def _param_names(traits, comps, blocks):
    out = []
    for g, k in blocks:
        kind, ts = ('var', _tr(traits, g)) if g == k else ('cov', _tr(traits, k, g))
        out += [estimate_name(kind, c, ts) for c in comps] + [estimate_name(kind + '_e', None, ts)]
    return out


def _unique(names, what):
    names = [str(v) for v in names]
    if len(set(names)) != len(names):
        raise ValueError('%s must be distinct, got %s' % (what, names))
    return names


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
        grm_names=None, h2_init=0.5, vc_init=None, control_variates=True, nystrom=True,
        se_at='estimates'):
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
    traits, grm_names, covariate_names
              distinct names of the traits (default 'y', or 'y1', 'y2', ...), of the GRMs
              (default '1', '2', ...) and of the columns of X (default 'x1', ...): the labels
              of the estimates (see GremlResult).  The progress lines name the GRMs by
              grm_names when given, else by the GRMSet's own names, as the program does.
    se_at     'estimates' (default): the standard errors, P y and the fixed effects are
              evaluated at the returned estimates; 'last_iterate': at the last evaluated
              iterate, as the program (MPH), which reproduces its files exactly.  See below.

    Algorithm and standard errors.  Every solver runs the same algorithm: MPH's
    trust-region (dogleg) REML iterations, with the average-information matrix
    AI_lm = 1/2 y'P dH_l P dH_m P y (Gilmour, Thompson & Cullis 1995) as the curvature of
    every step, in place of the Hessian (Newton-Raphson) or the expected information
    (Fisher scoring).  There is no choice of algorithm (no EM, Newton-Raphson or Fisher
    scoring option): `solver` chooses only how P y, the traces of the gradient and AI are
    computed (exact or stochastic traces; Cholesky, conjugate gradients, or the eigenbasis of
    one GRM), and `init` the starting values.  The reported sampling covariance (`cov`,
    `var_se` and everything derived from them) is inv(AI), plus the Monte-Carlo term for
    'chol' and 'pcg': the matrix the iterations use.  `h2_eigen` reports the same kind by
    default (se='ai').

    Which point the standard errors belong to.  The iterations stop when the predicted gain
    of the next dogleg step is below tol, and that last step is taken without evaluating
    the model at its end point (as MPH and the program).  With se_at='estimates' (the
    default) `fit` evaluates AI once more at the returned estimates, so `cov` belongs to
    them; for 'chol' and 'pcg' that evaluation reuses the iterations' probes, so its
    Monte-Carlo term adds no new noise.  P y (`Py`), the fixed effects (`beta`, `beta_se`,
    `beta_cov`) and `mc_rel` come from the same evaluation.  It costs one more iteration's
    worth of work (a factorization or set of solves, the traces and one AI solve), timed as
    timing['evaluation at the estimates'] (the other timing entries cover the iterations
    only): 18-30% of the time of a fit of n = 1500 that took 2 or 3 iterations, with any
    solver.  With se_at='last_iterate' they all belong to the last evaluated iterate, one
    sub-tolerance step away (on the test data, one GRM and the default tol: standard errors
    1.6e-3 relative from those at the estimates, 6e-3 for the covariance of a two-GRM fit).
    Evaluating at the estimates does not make them more converged: at the default tol an
    estimate may still lie ~1e-3 of a standard error from the optimum, which moves its
    standard error by ~5e-5 relative (1e-6 at tol=1e-4).  diagnostics['se_at'] says which
    point was used (it falls back to the last iterate, with a message, if H or AI is not
    positive definite at the estimates).

    The log-likelihood follows the standard errors.  With se_at='estimates' `logL` is the
    REML log-likelihood (relative to the null model) at the returned estimates, a by-product
    of the same evaluation, and `history` gets one more row after the iterations, marked
    at_estimates=True (iter = the number of iterations, logLL at the estimates, grad_norm
    there, dLLpred and dogleg_Newton NaN); `n_iter` still counts the iterations only.  With
    se_at='last_iterate' (and in the program) `logL` and `history` are those of the last
    evaluated iterate.  The log-likelihood needs log|H|, which exists wherever H is
    factorized: 'direct', 'eigen' (exact), and 'chol' (the preconditioner is factorized
    afresh for this evaluation, even if the iterations refined an older factor; this is part
    of the cost above).  'pcg' with its default Jacobi preconditioner never factorizes H
    and does not estimate log|H| (that would need a stochastic Lanczos quadrature, not
    implemented), so its `logL` is NaN, as it was before, at any point; so is `logL` with
    error weights.  diagnostics['logL_at'] says 'estimates', 'last evaluated iterate' or
    'not available'.

    Precision.  Do not expect double precision.  The GRMs are always held in single
    precision (float32, about 7 significant digits), and so is the n T x n T working matrix
    (H and its inverse for 'direct', the eigenvectors for 'eigen', the Cholesky
    preconditioner for 'chol', the blocks of H for 'pcg') unless double=True, which only
    'direct' and 'eigen' offer.  That matrix then takes 4 n^2 T^2 bytes instead of
    8 n^2 T^2 (0.58 GB against 1.15 GB at n T = 12000), and the O(n^3) steps run about twice
    as fast.  On the test data (n of 600 to 1500) estimates and standard errors differ from
    a double-precision fit by 1e-7 to 1e-6 relative (more, relative to its size, for an
    estimate near zero) and log-likelihoods by about 1e-5, far inside the sampling error.
    It can matter when H is ill-conditioned (h2 near 1, near-duplicate individuals, nearly
    collinear GRMs), when comparing with other software beyond those digits, and for
    log-likelihoods, whose rounding error grows with n, when two nested fits differ
    little; use double=True there.
    """
    t_start = time.time()
    if se_at not in ('estimates', 'last_iterate'):
        raise ValueError("se_at must be 'estimates' or 'last_iterate', got %r" % (se_at,))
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
    if grm_names is not None and len(grm_names) != K:
        raise ValueError('grm_names must name each GRM')
    comps = _unique(['%d' % (i + 1) for i in range(K)] if grm_names is None else grm_names, 'grm_names')
    shown = [str(v) for v in (G.names if grm_names is None else grm_names)]     # progress lines
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or Y.shape[0] != n_all:
        raise ValueError('Y must have one row per individual of the GRMs (%d), got %s' % (n_all, Y.shape))
    T = Y.shape[1]
    traits = list(traits) if traits is not None else (['y'] if T == 1 else ['y%d' % (g + 1) for g in range(T)])
    if len(traits) != T:
        raise ValueError('traits must name each column of Y')
    traits = _unique(traits, 'traits')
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
    cnames = _unique(cnames, 'covariate names (with the added intercept)')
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
            theta = model.fit(theta0, max_iter=max_iter, tol=max(tol, _INIT_MAX_TOL),
                              eval_at_estimate=(se_at == 'estimates'))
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
        for line in fg_analysis.report_lines(model, s, traits, shown, n_probes):
            say(line)
        enrich_note = indefinite = None
        if K > 1:
            if not getattr(Gs, 'wt_given', False):
                enrich_note = ('not reported: the GRMSet has no SNP counts (give GRMSet.from_arrays(..., wt=) '
                               'the number of SNPs behind each GRM)')
            else:
                indefinite = [comps[k] for k in range(K) if _indefinite(Gs, k)]
                if indefinite:
                    enrich_note = 'not reported: indefinite GRM(s) %s, which do not partition SNPs' % indefinite
    diag = dict(init=label, he_fallback=bool(getattr(model, 'he_fallback', False)), tol=max(tol, _INIT_MAX_TOL),
                se_at='estimates' if model.se_at == 'estimates' else
                'last evaluated iterate (before the final dogleg step)',
                logL_at='not available' if s['logL'] is None else
                ('estimates' if model.se_at == 'estimates' else 'last evaluated iterate'))
    if solver in ('pcg', 'chol'):
        sv = model.solver
        diag.update(n_factor=sv.n_factor, n_cg_solves=len(sv.n_cg), n_cg_iter=list(sv.n_cg), n_matvec=sv.n_matvec)
    if evals is not None:
        diag['min_eigenvalue'] = float(evals.min())
    if enrich_note is not None:
        diag['enrichment'] = enrich_note
    if indefinite is not None:
        diag['indefinite_grms'] = indefinite
    timing = dict(model.timing)
    timing['total'] = time.time() - t_start
    model.solver = None                          # release the n x n work matrices
    return _result_from_summary(s, model, traits, comps, cnames, n, solver, msgs, timing,
                                diag, prevalence, pheno_mean, pheno_sd, used, enrich_note is None)


def _indefinite(G, k, steps=_LANCZOS_STEPS, seed=0):
    '''Whether GRM k has an eigenvalue below -_LANCZOS_NEG_TOL times its largest, by a
    Lanczos run with full reorthogonalization from a fixed random start: its Ritz values lie
    within the spectrum, so a negative one proves a negative eigenvalue.  O(steps n^2).'''
    n = G.n
    m = min(steps, n)
    rng = np.random.RandomState(seed)
    Q = np.zeros((n, m))
    a, b = np.zeros(m), np.zeros(m)
    q = rng.standard_normal(n)
    q /= np.linalg.norm(q)
    for j in range(m):
        Q[:, j] = q
        w = G.symv(k, q[:, None])[:, 0]
        a[j] = q @ w
        for _ in range(2):
            w -= Q[:, :j + 1] @ (Q[:, :j + 1].T @ w)
        b[j] = np.linalg.norm(w)
        if j == m - 1 or b[j] <= 1e-10 * max(np.abs(a[:j + 1]).max(), 1e-300):
            m = j + 1
            break
        q = w / b[j]
    ritz = np.linalg.eigvalsh(np.diag(a[:m]) + np.diag(b[:m - 1], 1) + np.diag(b[:m - 1], -1))
    return bool(ritz[0] < -_LANCZOS_NEG_TOL * max(abs(ritz[-1]), abs(ritz[0]), 1e-300))


def _result_from_summary(s, model, traits, comps, cnames, n, solver, msgs, timing, diag, prevalence,
                         pheno_mean, pheno_sd, used, enrich_ok=True):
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
    enr = enr_se = enr_cov = None
    if K > 1:
        enr_cov = s['enrichment_cov']
        enr = np.where(s['enrichment'] == 0, np.nan, s['enrichment'])
        enr_se = np.where(np.diag(enr_cov) == 0, np.nan, _sd(enr_cov))
        if not enrich_ok:
            enr, enr_se, enr_cov = (np.full_like(x, np.nan) for x in (enr, enr_se, enr_cov))
    hist = None
    if s['history']:
        rows = list(s['history'])
        final = getattr(model, 'history_at_estimates', None)
        if final is not None:
            rows = [dict(h, at_estimates=False) for h in rows] + [final]
        keys = list(rows[0].keys())
        hist = {key: [h.get(key) for h in rows] for key in keys}
        for key in ('logLL', 'dLLpred', 'dogleg_Newton'):
            hist[key] = [math.nan if v is None else float(v) for v in hist[key]]
    return GremlResult(
        traits=list(traits), components=comps, covariates=list(cnames), blocks=blocks,
        names=_param_names(traits, comps, blocks), n=int(n), var=s['var'], var_se=_sd(s['cov']), cov=s['cov'],
        pve=s['pve'], pve_se=_sd(s['pve_cov']), h2=s['h2'], h2_se=np.sqrt(np.maximum(s['h2_var'], 0.0)),
        logL=math.nan if s['logL'] is None else float(s['logL']), converged=s['converged'],
        n_iter=len(s['history']), solver=solver, theta=s['theta'], pve_cov=s['pve_cov'],
        enrichment=enr, enrichment_se=enr_se, enrichment_cov=enr_cov,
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


def h2_eigen(y, X=None, *, eig=None, K=None, se='ai', grm_name='1', n_threads=1):
    """One GRM, one phenotype: REML by falconer.reml, O(n^2) per phenotype once the GRM is
    decomposed: eig = eigen(K), reused for every phenotype and replicate on the same
    individuals.  Give eig or K.

    y (n,) in original units, no missing values; X (n, c) covariates WITHOUT an intercept
    (one is always added).  Returns a GremlResult with T = K = 1: var = [vg, ve], cov their
    2 x 2 sampling covariance, pve = [h2, 1 - h2], logL relative to the null model, lrt and
    pval; no fixed effects.  The GRM is labeled grm_name ('var[1]', 'h2[1]').  Raises
    ValueError for an indefinite GRM.

    Algorithm and standard errors.  This is not the AI-REML iteration of `fit`: a
    one-dimensional search of the profile restricted likelihood over h2 (a grid, then
    Brent's method) finds the optimum, and Newton-Raphson steps with the exact Hessian
    polish it (the average information where minus the Hessian is not positive definite).
    It reaches the same estimate as `fit`.  se chooses the information matrix at that
    estimate behind `cov` and the standard errors:
      'ai'        the average information, as `fit` reports (default): the two paths then
                  agree on the standard errors as well as the estimates;
      'observed'  minus the Hessian of the restricted log-likelihood (the observed
                  information, the matrix of the Newton steps), as falconer.reml reports for
                  TWAS and MESC.  Entry (i, j) differs from 'ai' by
                  1/2 (y'P A_i P A_j P y - tr(P A_i P A_j)), A_i in {G, I}, which has
                  expectation zero; the standard errors differ by a few percent at n of a
                  few hundred.
    At the boundary (h2 = 0) the standard error of h2 is NaN either way."""
    from . import reml as core
    t0 = time.time()
    if se not in ('ai', 'observed'):
        raise ValueError("se must be 'ai' or 'observed', got %r" % (se,))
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
        r = core.reml(None, y, X, eig=eig, se=se)
    V = np.asarray(r['cov'], dtype=np.float64)
    hsq, hse = r['hsq'], r['hsq_se']
    sd = float(np.sqrt(np.mean((y - y.mean()) ** 2)))
    msgs = ['h2 = %.5f (se %.5f); vg = %.6g, ve = %.6g; LRT = %.4g, P = %.4g' % (hsq, hse, r['vg'], r['ve'],
                                                                                  r['lrt'], r['pval'])]
    return GremlResult(
        traits=['y'], components=[str(grm_name)], covariates=['intercept'] + ['x%d' % (j + 1) for j in
                                                                    range(0 if X is None else X.shape[1])],
        blocks=[(0, 0)], names=_param_names(['y'], [str(grm_name)], [(0, 0)]), n=n, var=np.array([r['vg'], r['ve']]), var_se=_sd(V), cov=V,
        pve=np.array([hsq, 1.0 - hsq]), pve_se=np.array([hse, hse]), h2=np.array([hsq]), h2_se=np.array([hse]),
        logL=float(r['logL'] - r['logL0']), converged=True, n_iter=0, solver='eigen (falconer.reml)',
        theta=np.array([r['vg'], r['ve']]) / sd ** 2, lrt=float(r['lrt']), pval=float(r['pval']),
        pheno_mean=np.array([y.mean()]), pheno_sd=np.array([sd]), individuals=np.arange(n),
        messages=msgs, timing=dict(total=time.time() - t0),
        diagnostics=dict(boundary=bool(hsq == 0.0), min_eigenvalue=float(np.min(eig[0])), se=se))
