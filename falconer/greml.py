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
import os
import time
from dataclasses import dataclass, field

import numpy as np

from ._tools import import_tool
from .results import Result, estimate_name
from .threads import blas_threads

__all__ = ['GRMSet', 'BedGRM', 'GremlResult', 'fit', 'fit_bed', 'fit_multishift',
           'fit_rhe_mc', 'fit_glmm', 'eigen', 'h2_eigen']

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
    if getattr(grms, 'matrix_free', False):
        return grms
    if hasattr(grms, 'G') and hasattr(grms, 'wt') and hasattr(grms, 'lincomb'):
        return grms
    GRMSet = import_tool('fastgreml', 'grm').GRMSet
    return GRMSet.from_arrays(grms, n_threads=n_threads or 1)


def _is_known_psd(Gs, k, psd=None):
    '''True when GRM k is guaranteed positive semi-definite (explicit psd tag, matrix-free
    BedGRM, or grm.build(..., missing='mean')), allowing the 60-step Lanczos indefiniteness
    check to be skipped.'''
    if psd is not None:
        if isinstance(psd, (bool, np.bool_)):
            if psd:
                return True
        else:
            if psd[k] is True:
                return True
    g_psd = getattr(Gs, 'psd', None)
    if g_psd is not None:
        if isinstance(g_psd, (bool, np.bool_)):
            if g_psd:
                return True
        elif g_psd[k] is True:
            return True
    if (getattr(Gs, 'missing', None) == 'mean' and getattr(Gs, 'wt_given', False)
            and getattr(Gs, 'pair_counts', None) is None and hasattr(Gs, 'n_snps')
            and not hasattr(Gs, 'freq_parents')):
        return True
    return False


def fit(grms, Y, X=None, rw=None, *, solver='auto', init='he', double=False, n_probes=100, seed=0,
        distribution='Rademacher', cg_tol=1e-5, max_iter=20, tol=0.01, add_intercept=True,
        prevalence=None, share=None, log=None, n_threads=None, traits=None, covariate_names=None,
        grm_names=None, h2_init=0.5, vc_init=None, control_variates=True, nystrom=True,
        se_at='estimates', mask=None, psd=None, deflate_pcs=0, hutch_pcs=None, n_blocks=100):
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
        mask_req = None
        if mask is not None and not isinstance(mask, (bool, np.bool_)):
            m_arr = np.asarray(mask, dtype=bool).reshape(-1)
            if m_arr.shape != (n_all,):
                raise ValueError('mask must be a bool or a boolean array of length %d, got %s'
                                 % (n_all, m_arr.shape))
            ok &= m_arr
            mask_req = True
        elif isinstance(mask, (bool, np.bool_)):
            mask_req = bool(mask)
        used = np.nonzero(ok)[0]
        n = len(used)
        if n < 10:
            raise ValueError('there are <10 individuals in analysis.')
        solver = fg_analysis.choose_solver(solver, n, T, matrix_free=getattr(G, 'matrix_free', False))
        if solver == 'multishift':
            if K != 1 or T != 1 or rw is not None:
                raise ValueError("solver='multishift' in fit() requires K=1, T=1, and no error weights "
                                 "(for multiple univariate traits call greml.fit_multishift)")
            return fit_multishift(
                G, Y[:, 0], X if not add_intercept else X[:, 1:],
                add_intercept=add_intercept, n_probes=n_probes, seed=seed,
                distribution=distribution, cg_tol=cg_tol, max_iter=max_iter, tol=tol,
                prevalence=None if prevalence is None else prevalence[0],
                control_variates=control_variates, se_at=se_at,
                traits=traits, covariate_names=None if covariate_names is None else covariate_names,
                grm_name=comps[0], n_threads=nt, log=log,
            )
        if solver == 'rhe':
            if rw is not None:
                raise ValueError("solver='rhe' does not support error weights rw")
            if not getattr(G, 'matrix_free', False):
                raise ValueError("solver='rhe' requires a matrix-free BedGRM (or call greml.fit_rhe_mc on genotypes)")
            res_rhe = fit_rhe_mc(
                G, Y if T > 1 else Y[:, 0], X if not add_intercept else X[:, 1:],
                add_intercept=add_intercept, n_probes=n_probes, n_blocks=n_blocks,
                seed=seed, distribution=distribution,
                prevalence=prevalence if T > 1 else (None if prevalence is None else prevalence[0]),
                traits=traits, covariate_names=None if covariate_names is None else covariate_names,
                grm_names=comps, n_threads=nt, log=log,
            )
            return res_rhe
        if getattr(G, 'matrix_free', False) and solver != 'pcg':
            raise ValueError("matrix-free BedGRM supports solver='auto', 'pcg', 'multishift', or 'rhe' (got %r)" % (solver,))
        prev = share.model if isinstance(share, GremlResult) else share
        can_mask = (T == 1 and rw is None and solver != 'eigen')
        if mask_req is True and not can_mask and n < n_all:
            if isinstance(mask, (bool, np.bool_)):
                raise ValueError('mask=True requires a single trait without error weights and solver != "eigen"')
        use_mask = False
        if n < n_all:
            say('%d of %d individuals have every trait and covariate observed' % (n, n_all))
            if can_mask and (mask_req is True or (mask_req is None and prev is not None
                                                  and getattr(prev, 'grms', None) is G)):
                use_mask = True
                Gs = G
            else:
                Gs = G.subset(used)
            Y, X = Y[used], X[used]
            rw = None if rw is None else rw[used]
        else:
            Gs = G
        X, cnames = inout.independent_columns(X, cnames, say)
        pheno_mean, pheno_sd, Ys = fg_analysis.standardize(Y)
        if not np.all(pheno_sd > 0):
            raise ValueError('a phenotype has no variance')
        Q, Rq = qr(X, mode='economic')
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
        if prev is not None and (getattr(prev, 'grms', None) is not grms_fit or getattr(prev, '_base', None) is None):
            say('share= ignored: the previous model was fitted on other GRMs or individuals')
            prev = None
        if use_mask:
            Ym = np.zeros((n_all, 1), dtype=np.float64)
            Qm = np.zeros((n_all, Q.shape[1]), dtype=np.float64)
            Ym[used] = Ys
            Qm[used] = Q
            model = Model(grms_fit, Ym, Qm, rw=None, n_probes=n_probes, seed=seed, distribution=distribution,
                          solver=solver, double=double, cg_tol=cg_tol, control_variates=control_variates,
                          log=say, share=prev, nystrom=nystrom, mask=ok,
                          deflate_pcs=deflate_pcs, hutch_pcs=hutch_pcs)
        else:
            hp_sub = None
            if hutch_pcs is not None:
                hp_arr = np.asarray(hutch_pcs[0] if isinstance(hutch_pcs, (tuple, list)) else hutch_pcs,
                                    dtype=np.float64)
                hp_sub = hp_arr if n == n_all else hp_arr[used]
            model = Model(grms_fit, Ys, Q, rw=rw, n_probes=n_probes, seed=seed, distribution=distribution,
                          solver=solver, double=double, cg_tol=cg_tol, control_variates=control_variates,
                          log=say, share=prev, nystrom=nystrom,
                          deflate_pcs=deflate_pcs, hutch_pcs=hp_sub)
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
        if use_mask:
            model.ev['Pyb'] = model.ev['Pyb'][used]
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
                indefinite = [comps[k] for k in range(K)
                              if not _is_known_psd(Gs, k, psd=psd) and _indefinite(Gs, k)]
                if indefinite:
                    enrich_note = 'not reported: indefinite GRM(s) %s, which do not partition SNPs' % indefinite
    diag = dict(init=label, he_fallback=bool(getattr(model, 'he_fallback', False)), tol=max(tol, _INIT_MAX_TOL),
                se_at='estimates' if model.se_at == 'estimates' else
                'last evaluated iterate (before the final dogleg step)',
                logL_at='not available' if s['logL'] is None else
                ('estimates' if model.se_at == 'estimates' else 'last evaluated iterate'),
                masked=use_mask)
    if solver in ('pcg', 'chol'):
        sv = model.solver
        diag.update(n_factor=sv.n_factor, n_cg_solves=len(sv.n_cg), n_cg_iter=list(sv.n_cg),
                    n_matvec=sv.n_matvec, deflate_pcs=int(model.s_deflate))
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


def _parse_rows(rows, n_all):
    if rows is None:
        return None
    r = np.asarray(rows)
    if r.dtype == bool:
        if r.shape != (n_all,):
            raise ValueError('rows: a boolean mask needs one entry per individual (%d)' % n_all)
        r = np.flatnonzero(r)
    r = np.ascontiguousarray(r, dtype=np.int64).reshape(-1)
    if r.size and (r.min() < 0 or r.max() >= n_all):
        raise ValueError('rows: indices out of bounds')
    if np.unique(r).size != r.size:
        raise ValueError('rows must contain distinct individuals')
    if r.size == n_all and np.array_equal(r, np.arange(n_all)):
        return None
    return r


def _parse_classes(classes, class_names, m):
    '''Partition SNPs into K disjoint classes (same convention as falconer.grm.build).'''
    if classes is None:
        return np.zeros(m, dtype=np.int64), None
    if isinstance(classes, dict):
        names = list(classes.keys())
        masks = [np.asarray(v, dtype=bool).reshape(-1) for v in classes.values()]
        if any(mk.shape != (m,) for mk in masks):
            raise ValueError('classes: each mask needs one entry per SNP (%d)' % m)
        A = np.column_stack(masks) if masks else np.zeros((m, 0), dtype=bool)
        if (A.sum(axis=1) > 1).any():
            raise ValueError('classes overlap: a SNP may be in at most one class')
        return np.where(A.any(axis=1), A.argmax(axis=1), -1).astype(np.int64), [str(x) for x in names]
    a = np.asarray(classes)
    if a.shape != (m,):
        raise ValueError('classes must have one entry per SNP (%d), got shape %s' % (m, a.shape))
    if a.dtype == bool:
        return np.where(a, 0, -1).astype(np.int64), None
    if a.dtype.kind in 'iu':
        miss = a < 0
    elif a.dtype.kind == 'f':
        miss = ~np.isfinite(a) | (a < 0)
    else:
        a = a.astype(object)
        miss = np.array([x is None or (isinstance(x, float) and np.isnan(x)) or str(x) == '' for x in a])
        a = np.where(miss, '', a.astype(str))
    vals = a[~miss]
    uniq = list(np.unique(vals)) if vals.size else []
    if class_names is not None:
        names = [str(x) for x in class_names]
        if sorted(names) != sorted(str(u) for u in uniq):
            raise ValueError('class_names must list exactly the classes present: %s' % [str(u) for u in uniq])
        uniq = [next(u for u in uniq if str(u) == nm) for nm in names]
    codes = np.full(m, -1, dtype=np.int64)
    for k, u in enumerate(uniq):
        codes[~miss & (a == u)] = k
    return codes, [str(u) for u in uniq]


class BedGRM(object):
    """Matrix-free genetic relationship operator backed by 2-bit PLINK `.bed` genotypes
    and `falconer.bedops.z_zt_v`.

    Represents K >= 1 disjoint SNP-partition GRMs:
        G_k = Z_k Z_k' / D_k,   Z_{ij} = (x_{ij} - 2 p_j) v_j^(alpha / 2),
        D_k = sum_{j in C_k} v_j^(1 + alpha)
    with missing calls mean-imputed to 0, without ever forming an n x n matrix.
    A linear combination H V = (sum_k theta_k G_k + theta_e I) V evaluates all K disjoint
    SNP partitions in ONE streaming pass over the 2-bit `.bed` bytes via `bedops.z_zt_v`.
    """
    matrix_free = True

    def __init__(self, geno, *, classes=None, class_names=None, alpha=-1.0, freq=None,
                 rows=None, precision='float32', ids=None, names=None, n_threads=1):
        from . import bedops, geno as geno_mod
        if precision not in ('float32', 'float64'):
            raise ValueError("precision must be 'float32' or 'float64', got %r" % (precision,))
        fam = None
        if isinstance(geno, (str, os.PathLike)):
            bed = geno_mod.Bed(str(geno), mmap=True)
            packed, n_all, fam = bed.packed, bed.n, bed.fam
        elif isinstance(geno, tuple):
            if len(geno) != 2:
                raise ValueError('geno tuple must be (packed, n)')
            packed = np.ascontiguousarray(geno[0], dtype=np.uint8)
            n_all = int(geno[1])
        elif hasattr(geno, 'packed') and hasattr(geno, 'n'):
            packed = np.ascontiguousarray(geno.packed, dtype=np.uint8)
            n_all = int(geno.n)
            fam = getattr(geno, 'fam', None)
        else:
            bed = geno_mod.Bed.from_dosage(geno)
            packed, n_all, fam = bed.packed, bed.n, bed.fam
        m = packed.shape[0]
        if packed.ndim != 2 or packed.shape[1] != (n_all + 3) // 4:
            raise ValueError('packed genotypes must have shape (m, %d), got %s'
                             % ((n_all + 3) // 4, packed.shape))
        self._packed = packed
        self._n_all = n_all
        self._m_all = m
        self._rows = _parse_rows(rows, n_all)
        self.n = n_all if self._rows is None else len(self._rows)
        if self.n < 1:
            raise ValueError('no individuals')
        self.nt = int(n_threads) if n_threads else 1
        self.precision = precision
        self.alpha = float(alpha)

        codes, labels = _parse_classes(classes, class_names, m)
        use = np.flatnonzero(codes >= 0)
        if freq is None:
            p = np.full(m, np.nan, dtype=np.float64)
            if use.size:
                cnt = bedops.counts(packed, n_all, rows=self._rows, cols=use, n_threads=self.nt)
                nobs = self.n - cnt[:, 1]
                s = (2 * cnt[:, 0] + cnt[:, 2]).astype(np.float64)
                with np.errstate(divide='ignore', invalid='ignore'):
                    p[use] = s / (2.0 * nobs)
        else:
            p = np.asarray(freq, dtype=np.float64).reshape(-1)
            if p.shape != (m,):
                raise ValueError('freq must have one entry per SNP (%d)' % m)
        v = 2.0 * p * (1.0 - p)
        poly = np.isfinite(v) & (v > 0)
        codes = np.where(poly, codes, -1)
        K_raw = int(codes.max()) + 1 if (codes >= 0).any() else 0
        if labels is None:
            labels = ['grm'] * max(K_raw, 1)
        if names is not None:
            names = [str(x) for x in names]
            if len(names) != len(labels):
                raise ValueError('names must name each of the %d partition(s)' % len(labels))
        else:
            names = list(labels)
        counts = np.bincount(codes[codes >= 0], minlength=len(labels))
        empty = [labels[k] for k in range(len(labels)) if counts[k] == 0]
        if empty:
            raise ValueError('no polymorphic SNP in class(es) %s' % empty)
        self.K = len(labels)
        self.names = names
        self.freq = p

        part_cols, part_luts, wt_list, n_snps = [], [], [], []
        self._slices = []
        off = 0
        for k in range(self.K):
            ck = np.flatnonzero(codes == k).astype(np.int64)
            pk = p[ck]
            vk = v[ck]
            sc = vk ** (self.alpha / 2.0)
            lut = np.zeros((len(ck), 4), dtype=np.float64)
            lut[:, 0] = (2.0 - 2.0 * pk) * sc
            lut[:, 2] = (1.0 - 2.0 * pk) * sc
            lut[:, 3] = (0.0 - 2.0 * pk) * sc
            part_cols.append(ck)
            part_luts.append(lut)
            wt_list.append(float((vk ** (1.0 + self.alpha)).sum()))
            n_snps.append(len(ck))
            self._slices.append((off, off + len(ck)))
            off += len(ck)
        self._cols = np.ascontiguousarray(np.concatenate(part_cols), dtype=np.int64)
        self._lut = np.ascontiguousarray(np.vstack(part_luts), dtype=np.float64)
        self._lut32 = np.ascontiguousarray(self._lut, dtype=np.float32) if precision == 'float32' else None
        self.wt = np.array(wt_list, dtype=np.float64)
        self.wt_given = True
        self.n_snps = np.array(n_snps, dtype=np.int64)
        self.psd = (True,) * self.K
        if ids is None:
            if fam is not None:
                fiid = fam['IID'].to_numpy().astype(str)
                self.ids = list(fiid if self._rows is None else fiid[self._rows])
            else:
                self.ids = [str(i) for i in (range(self.n) if self._rows is None else self._rows)]
        else:
            self.ids = [str(x) for x in ids]
            if len(self.ids) != self.n:
                raise ValueError('ids must have length %d' % self.n)
        self._diag_cache = {}

    def subset(self, idx):
        '''Lightweight O(n) view restricted to individuals `idx`, keeping the exact same
        SNP standardizations and normalisers (matches GRMSet.subset without any n x n copy).'''
        idx = np.ascontiguousarray(idx, dtype=np.int64).reshape(-1)
        new = BedGRM.__new__(BedGRM)
        new._packed = self._packed
        new._n_all = self._n_all
        new._m_all = self._m_all
        new._rows = idx if self._rows is None else np.ascontiguousarray(self._rows[idx], dtype=np.int64)
        new.n = len(idx)
        new.nt = self.nt
        new.precision = self.precision
        new.alpha = self.alpha
        new.K = self.K
        new.names = list(self.names)
        new.freq = self.freq
        new._cols = self._cols
        new._lut = self._lut
        new._lut32 = self._lut32
        new._slices = list(self._slices)
        new.wt = self.wt
        new.wt_given = self.wt_given
        new.n_snps = self.n_snps
        new.psd = self.psd
        new.ids = [self.ids[i] for i in idx]
        new._diag_cache = {k: d[idx].copy() for k, d in self._diag_cache.items()}
        return new

    def diag(self, k):
        if k not in self._diag_cache:
            from . import bedops
            s0, s1 = self._slices[k]
            lut_sq = np.ascontiguousarray(self._lut[s0:s1] ** 2, dtype=np.float64)
            ones = np.ones(s1 - s0, dtype=np.float64)
            d = bedops.z_u(self._packed, self._n_all, ones, rows=self._rows,
                           cols=self._cols[s0:s1], lut=lut_sq, precision='float64',
                           n_threads=self.nt)
            self._diag_cache[k] = d / self.wt[k]
        return self._diag_cache[k].copy()

    def symv(self, k, X):
        from . import bedops
        X = np.ascontiguousarray(X, dtype=np.float64)
        vec = X.ndim == 1
        X2 = X[:, None] if vec else X
        s0, s1 = self._slices[k]
        lut = self._lut32[s0:s1] if self.precision == 'float32' else self._lut[s0:s1]
        out = bedops.z_zt_v(self._packed, self._n_all, X2, rows=self._rows,
                            cols=self._cols[s0:s1], lut=lut, scale=1.0 / self.wt[k],
                            precision=self.precision, n_threads=self.nt)
        return out if not vec else out[:, 0:1]

    def gemm(self, k, V, tile=None):
        V64 = np.ascontiguousarray(V, dtype=np.float64)
        return np.asfortranarray(self.symv(k, V64), dtype=np.float32)

    def lincomb_matvec(self, coef, V, dadd=None, scale=None, diag=None, tile=None, buf=None):
        '''Evaluate (D (sum_k coef_k G_k) D + diag(dadd)) V in ONE single genotype pass
        across all K disjoint SNP partitions via `bedops.z_zt_v`.'''
        from . import bedops
        V64 = np.ascontiguousarray(V, dtype=np.float64)
        if V64.ndim == 1:
            V64 = V64[:, None]
        sc = None if scale is None else np.asarray(scale, dtype=np.float64).reshape(-1)
        Vin = V64 * sc[:, None] if sc is not None else V64
        w = np.empty(len(self._cols), dtype=np.float64)
        any_nz = False
        for k, (s0, s1) in enumerate(self._slices):
            ck = float(coef[k])
            if ck != 0.0:
                any_nz = True
            w[s0:s1] = ck / self.wt[k]
        if any_nz:
            lut = self._lut32 if self.precision == 'float32' else self._lut
            out = bedops.z_zt_v(self._packed, self._n_all, Vin, rows=self._rows,
                                cols=self._cols, lut=lut, weights=w, scale=1.0,
                                precision=self.precision, n_threads=self.nt)
            if sc is not None:
                out *= sc[:, None]
        else:
            out = np.zeros_like(V64)
        if dadd is not None:
            out += np.asarray(dadd, dtype=np.float64).reshape(-1)[:, None] * V64
        return np.asfortranarray(out, dtype=np.float32)

    def gram(self, w=None, product=False):
        return None


def fit_bed(geno, Y, X=None, rw=None, *, classes=None, class_names=None, alpha=-1.0,
            freq=None, rows=None, precision='float32', grm_names=None, n_threads=None, **kw):
    """Exact matrix-free BOLT-REML directly from 2-bit PLINK `.bed` genotypes (never
    forming an n x n GRM).

    geno      `falconer.geno.Bed`, PLINK prefix string (memory-mapped), `(packed, n)` tuple,
              or an `(n, m)` hard-call dosage array
    Y, X, rw  phenotypes, covariates, and optional error weights (as in `fit`)
    classes, class_names, alpha, freq, rows
              SNP partitioning and standardization options (identical to `falconer.grm.build`;
              all K >= 1 disjoint partitions are evaluated in a single `.bed` pass per CG step)
    precision 'float32' (default; float32 block-GEMM with float64 accumulation) or 'float64'
    **kw      forwarded to `fit` (`n_probes`, `seed`, `cg_tol`, `max_iter`, `tol`, `se_at`,
              `prevalence`, `share`, `mask`, `traits`, `covariate_names`, etc.)
    """
    nt = int(n_threads) if n_threads else 1
    bgrm = BedGRM(geno, classes=classes, class_names=class_names, alpha=alpha, freq=freq,
                  rows=rows, precision=precision, names=grm_names, n_threads=nt)
    if grm_names is None and (isinstance(classes, dict) or class_names is not None):
        grm_names = bgrm.names
    return fit(bgrm, Y, X, rw=rw, grm_names=grm_names, n_threads=nt, **kw)


def _summarize_multishift_trait(rfit, X, Q, Rq, pheno_mean, pheno_sd, trait_name, comp_name,
                                cnames, used, prevalence, krylov_diag, timing, msgs):
    '''Build a standard GremlResult for one K = 1 trait fitted by DeflatedKrylov.'''
    from math import erfc, sqrt
    theta = rfit['theta']
    cov = rfit['cov_std']
    ev = rfit['ev']
    n, c = X.shape
    sd2 = pheno_sd * pheno_sd
    var = theta * sd2
    cov_s = cov * (sd2 * sd2)
    vsum = float(theta.sum())
    with np.errstate(divide='ignore', invalid='ignore'):
        pve = theta / vsum
        J2 = (np.eye(2) - np.outer(pve, np.ones(2))) / vsum
        pve_cov = J2 @ cov @ J2.T
    h2 = np.array([pve[0]], dtype=np.float64)
    h2_se = np.array([np.sqrt(max(pve_cov[0, 0], 0.0))], dtype=np.float64)

    # Fixed effects (BLUE), matching fastgreml.analysis.summarize exactly
    Rb = np.linalg.inv(Rq)
    blue = Rb @ (ev['Winv'] @ (ev['SX'].T @ (ev['Py'] * 0.0 + ((rfit['ys'])))))
    blue_var = Rb @ ev['Winv'] @ Rb.T
    adj_mean = np.linalg.solve(X.T @ X, X.T @ np.ones(n))
    adj_pred = X @ adj_mean
    shifting = abs(adj_pred.max() - 1.0) < 1e-4 and abs(adj_pred.min() - 1.0) < 1e-4
    b = blue.copy()
    if shifting:
        b += adj_mean * pheno_mean / pheno_sd
    beta = np.zeros((1, c))
    beta_se = np.zeros((1, c))
    beta_p = np.zeros((1, c))
    beta_cov = blue_var * (pheno_sd * pheno_sd)
    for j in range(c):
        chi = blue[j] ** 2 / blue_var[j, j]
        beta[0, j] = b[j] * pheno_sd
        beta_se[0, j] = np.sqrt(max(blue_var[j, j], 0.0)) * pheno_sd
        beta_p[0, j] = erfc(sqrt(chi) * sqrt(0.5)) if chi > 0 else 1.0

    # Liability-scale h2 (Lee et al. 2011)
    h2_liab = h2_liab_se = prev_arr = None
    if prevalence is not None:
        from statistics import NormalDist
        prev_arr = np.array([math.nan if prevalence is None else float(prevalence)])
        h2_liab = np.full((1, 2), np.nan)
        h2_liab_se = np.full((1, 2), np.nan)
        Kp = prevalence
        P = float(pheno_mean)
        if Kp is not None and 0 < Kp < 1 and 0 < P < 1:
            z = NormalDist().pdf(NormalDist().inv_cdf(1 - Kp))
            fac = Kp ** 2 * (1 - Kp) ** 2 / (z ** 2 * P * (1 - P))
            h2_liab[0, 0] = h2_liab[0, 1] = pve[0] * fac
            h2_liab_se[0, 0] = h2_liab_se[0, 1] = np.sqrt(max(pve_cov[0, 0], 0.0)) * fac

    hist = None
    if rfit['history']:
        rows = list(rfit['history'])
        final = rfit['history_at_estimates']
        if final is not None:
            rows = [dict(h, at_estimates=False) for h in rows] + [final]
        keys = list(rows[0].keys())
        hist = {key: [h.get(key) for h in rows] for key in keys}
        for key in ('logLL', 'dLLpred', 'dogleg_Newton'):
            hist[key] = [math.nan if v is None else float(v) for v in hist[key]]

    diag = dict(
        init=rfit['init_label'],
        he_fallback=bool(rfit['he_fallback']),
        se_at='estimates' if rfit['se_at'] == 'estimates' else
        'last evaluated iterate (before the final dogleg step)',
        logL_at='not available',
        **krylov_diag,
    )
    return GremlResult(
        traits=[trait_name], components=[comp_name], covariates=list(cnames), blocks=[(0, 0)],
        names=_param_names([trait_name], [comp_name], [(0, 0)]), n=int(n),
        var=var, var_se=_sd(cov_s), cov=cov_s,
        pve=pve, pve_se=_sd(pve_cov), h2=h2, h2_se=h2_se,
        logL=math.nan, converged=bool(rfit['converged']), n_iter=len(rfit['history']),
        solver='multishift', theta=theta, pve_cov=pve_cov,
        beta=beta, beta_se=beta_se, beta_p=beta_p, beta_cov=beta_cov,
        prevalence=prev_arr, h2_liab=h2_liab, h2_liab_se=h2_liab_se,
        mc_rel=rfit['mc_rel'], history=hist,
        pheno_mean=np.array([pheno_mean]), pheno_sd=np.array([pheno_sd]),
        Py=(ev['Py'] / pheno_sd)[:, None], individuals=used,
        messages=list(msgs), timing=dict(timing), diagnostics=diag,
    )


def fit_multishift(grms, Y, X=None, *, pcs=None, n_pcs='auto', max_krylov=80, lam_min=0.05,
                   n_probes=100, seed=0, distribution='Rademacher', cg_tol=1e-5, max_iter=20,
                   tol=0.01, add_intercept=True, prevalence=None, control_variates=True,
                   se_at='estimates', traits=None, covariate_names=None, grm_name=None,
                   common_individuals=False, alpha=-1.0, freq=None, precision='float32',
                   n_threads=None, log=None):
    """Exact Deflated Multi-Shift CG / Lanczos REML for single-component (K = 1) single- or
    multi-trait linear mixed models.

    Deflates the top `s` PCs (`pcs=` or auto-computed `n_pcs` via randomized subspace
    iteration) with exact block-Schur + Woodbury correction, and solves
        (G + lam_t I)^-1 [Y, X, Z]
    across ALL traits and ALL REML shifts in ONE single batched matrix-free Krylov pass.

    grms      a single-component GRMSet, BedGRM, (n, n) array, `falconer.geno.Bed`,
              `(packed, n)` tuple, or PLINK prefix string
    Y         (n,) for a single trait (returns GremlResult), or (n, T) for T univariate
              traits sharing the same GRM and covariates (returns a list of T GremlResults)
    X         (n, c) covariates or None (intercept added when add_intercept=True)
    pcs       optional (n, s) matrix U_s or (U_s, evals) of top PCs to deflate (exact even
              for approximate PCs via block-Schur Woodbury); None auto-computes `n_pcs` PCs
    n_pcs     number of top PCs to auto-deflate when pcs is None ('auto' -> min(20, n // 20))
    common_individuals
              when True and Y has per-trait missing values, restrict all traits to their
              common observed individuals so all T traits run in one Krylov pass; when False
              (default), traits with identical missingness share one Krylov pass
    """
    t_start = time.time()
    if se_at not in ('estimates', 'last_iterate'):
        raise ValueError("se_at must be 'estimates' or 'last_iterate', got %r" % (se_at,))
    msgs = []
    say = _logger(log, msgs)
    fg_analysis = import_tool('fastgreml', 'analysis')
    inout = import_tool('fastgreml', 'inout')
    ms_mod = import_tool('fastgreml', 'multishift')
    from scipy.linalg import qr

    nt = int(n_threads) if n_threads else getattr(grms, 'nt', 1)
    if isinstance(grms, (str, os.PathLike)) or (isinstance(grms, tuple) and len(grms) == 2) or (
            hasattr(grms, 'packed') and hasattr(grms, 'n') and not getattr(grms, 'matrix_free', False)):
        G = BedGRM(grms, alpha=alpha, freq=freq, precision=precision, n_threads=nt)
    else:
        G = _as_grmset(grms, nt)
    if G.K != 1:
        raise ValueError('fit_multishift requires a single GRM component (K = 1), got K = %d' % G.K)
    n_all = G.n
    comp_name = '1' if grm_name is None else str(grm_name)

    Y_arr = np.asarray(Y, dtype=np.float64)
    single = Y_arr.ndim == 1
    if single:
        Y_arr = Y_arr[:, None]
    if Y_arr.ndim != 2 or Y_arr.shape[0] != n_all:
        raise ValueError('Y must have %d rows, got %s' % (n_all, Y_arr.shape))
    T = Y_arr.shape[1]
    t_names = list(traits) if traits is not None else (['y'] if T == 1 else ['y%d' % (j + 1) for j in range(T)])
    if len(t_names) != T:
        raise ValueError('traits must name each column of Y')
    t_names = _unique(t_names, 'traits')

    if X is None:
        X_arr = np.zeros((n_all, 0), dtype=np.float64)
        cnames0 = []
    else:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        if X_arr.shape[0] != n_all:
            raise ValueError('X must have %d rows, got %s' % (n_all, X_arr.shape))
        cnames0 = list(covariate_names) if covariate_names is not None else [
            'x%d' % (j + 1) for j in range(X_arr.shape[1])]
        if len(cnames0) != X_arr.shape[1]:
            raise ValueError('covariate_names must name each column of X')
    if add_intercept:
        X_arr = np.column_stack([np.ones(n_all), X_arr])
        cnames0 = ['intercept'] + cnames0
    cnames0 = _unique(cnames0, 'covariate names (with the added intercept)')
    if X_arr.shape[1] == 0:
        raise ValueError('no fixed effects: add_intercept=False needs covariates in X')

    if prevalence is not None:
        pv = list(prevalence) if np.ndim(prevalence) else [prevalence] * T
        if len(pv) != T:
            raise ValueError('prevalence: one value, or one per trait')
        prev_list = [None if v is None or not np.isfinite(v) else float(v) for v in pv]
    else:
        prev_list = [None] * T

    pcs_mat = None
    if pcs is not None:
        pcs_mat = np.asarray(pcs[0] if isinstance(pcs, (tuple, list)) else pcs, dtype=np.float64)
        if pcs_mat.ndim == 1:
            pcs_mat = pcs_mat[:, None]
        if pcs_mat.shape[0] != n_all:
            raise ValueError('pcs must have %d rows, got %s' % (n_all, pcs_mat.shape))

    ok_x = np.all(np.isfinite(X_arr), axis=1)
    if common_individuals:
        ok_all = ok_x & np.all(np.isfinite(Y_arr), axis=1)
        groups = [(ok_all, list(range(T)))]
    else:
        # Group traits sharing identical observed-individual masks -> one Krylov pass per group
        gmap = {}
        for j in range(T):
            ok_j = ok_x & np.isfinite(Y_arr[:, j])
            key = ok_j.tobytes()
            if key not in gmap:
                gmap[key] = (ok_j, [])
            gmap[key][1].append(j)
        groups = list(gmap.values())

    results = [None] * T
    tol_use = max(tol, _INIT_MAX_TOL)
    with blas_threads(nt):
        for ok_g, t_idxs in groups:
            used = np.nonzero(ok_g)[0]
            n = len(used)
            if n < 10:
                raise ValueError('there are <10 individuals in analysis.')
            Gs = G if n == n_all else G.subset(used)
            Xg, cnames = inout.independent_columns(X_arr[used], list(cnames0), say)
            Yg = Y_arr[np.ix_(used, t_idxs)]
            pmean, psd_y, Ys = fg_analysis.standardize(Yg)
            if not np.all(psd_y > 0):
                raise ValueError('a phenotype has no variance')
            Q, Rq = qr(Xg, mode='economic')
            pcs_g = None if pcs_mat is None else pcs_mat[used]
            dk = ms_mod.DeflatedKrylov(
                Gs, Ys, Q, pcs=pcs_g, n_pcs=n_pcs, n_probes=n_probes, seed=seed,
                distribution=distribution, cg_tol=cg_tol, max_krylov=max_krylov,
                lam_min=lam_min, control_variates=control_variates, log=say,
            )
            say('Deflated multi-shift CG: %d trait(s), n=%d, s=%d PCs, %d Krylov steps, %d total matvecs' % (
                len(t_idxs), n, dk.s, dk.krylov_steps, dk.n_matvec))
            for local_i, orig_t in enumerate(t_idxs):
                rfit = dk.fit_trait(local_i, max_iter=max_iter, tol=tol_use,
                                    eval_at_estimate=(se_at == 'estimates'))
                rfit['ys'] = Ys[:, local_i]
                kdiag = dict(
                    tol=tol_use,
                    n_pcs=dk.s,
                    krylov_steps=int(dk.krylov_steps),
                    n_matvec_total=int(dk.n_matvec),
                    shared_traits=len(t_idxs),
                )
                tm = dict(dk.timing)
                tm['trait_fit'] = rfit['fit_seconds']
                tm['total'] = time.time() - t_start
                results[orig_t] = _summarize_multishift_trait(
                    rfit, Xg, Q, Rq, float(pmean[local_i]), float(psd_y[local_i]),
                    t_names[orig_t], comp_name, cnames, used, prev_list[orig_t],
                    kdiag, tm, msgs,
                )
    return results[0] if single else results


def _summarize_rhe_trait(rhe, local_i, X, Q, Rq, y_std, pheno_mean, pheno_sd, trait_name,
                         comps, cnames, used, prevalence, timing, msgs):
    '''Build a standard GremlResult for one trait fitted by matrix-free RHE-mc.'''
    from math import erfc, sqrt
    K = len(comps)
    nv = K + 1
    n, c = X.shape
    theta = rhe['theta'][:, local_i].copy()
    cov_std = rhe['cov_std'][local_i].copy()
    sd2 = pheno_sd * pheno_sd
    var = theta * sd2
    cov_s = cov_std * (sd2 * sd2)
    pve = rhe['pve'][local_i].copy()
    pve_cov = rhe['pve_cov'][local_i].copy()
    h2 = np.array([float(rhe['h2'][local_i])], dtype=np.float64)
    h2_v = float(rhe['h2_var'][local_i])
    h2_se = np.array([math.sqrt(max(h2_v, 0.0)) if np.isfinite(h2_v) else math.nan], dtype=np.float64)

    enr = enr_se = enr_cov = None
    if K > 1 and rhe['enrichment'] is not None:
        enr = np.full(nv, np.nan, dtype=np.float64)
        enr[:K] = rhe['enrichment'][local_i]
        enr_cov = np.full((nv, nv), np.nan, dtype=np.float64)
        enr_cov[:K, :K] = rhe['enrichment_cov'][local_i]
        enr_se = np.full(nv, np.nan, dtype=np.float64)
        with np.errstate(invalid='ignore'):
            enr_se[:K] = np.sqrt(np.maximum(np.diag(rhe['enrichment_cov'][local_i]), 0.0))

    # OLS fixed effects (standard for method-of-moments RHE-mc)
    Rb = np.linalg.inv(Rq)
    qty = Q.T @ y_std
    resid = y_std - Q @ qty
    s2_ols = float(resid @ resid) / max(n - c, 1)
    blue = Rb @ qty
    blue_var = s2_ols * (Rb @ Rb.T)
    adj_mean = np.linalg.solve(X.T @ X, X.T @ np.ones(n))
    adj_pred = X @ adj_mean
    shifting = abs(adj_pred.max() - 1.0) < 1e-4 and abs(adj_pred.min() - 1.0) < 1e-4
    b = blue.copy()
    if shifting:
        b += adj_mean * pheno_mean / pheno_sd
    beta = np.zeros((1, c))
    beta_se = np.zeros((1, c))
    beta_p = np.zeros((1, c))
    beta_cov = blue_var * sd2
    for j in range(c):
        chi = blue[j] ** 2 / blue_var[j, j] if blue_var[j, j] > 0 else 0.0
        beta[0, j] = b[j] * pheno_sd
        beta_se[0, j] = math.sqrt(max(blue_var[j, j], 0.0)) * pheno_sd
        beta_p[0, j] = erfc(sqrt(chi) * sqrt(0.5)) if chi > 0 else 1.0

    # Liability-scale h2 (Lee et al. 2011)
    h2_liab = h2_liab_se = prev_arr = None
    if prevalence is not None:
        from statistics import NormalDist
        prev_arr = np.array([float(prevalence)], dtype=np.float64)
        h2_liab = np.full((1, K + 1), np.nan)
        h2_liab_se = np.full((1, K + 1), np.nan)
        Kp = float(prevalence)
        P = float(pheno_mean)
        if 0 < Kp < 1 and 0 < P < 1:
            z = NormalDist().pdf(NormalDist().inv_cdf(1 - Kp))
            fac = Kp ** 2 * (1 - Kp) ** 2 / (z ** 2 * P * (1 - P))
            h2_liab[0, :K] = pve[:K] * fac
            h2_liab[0, K] = h2[0] * fac
            h2_liab_se[0, :K] = _sd(pve_cov)[:K] * fac
            h2_liab_se[0, K] = h2_se[0] * fac

    diag = dict(rhe['diagnostics'], logL_at='not available', se_method='block_jackknife')
    return GremlResult(
        traits=[trait_name], components=list(comps), covariates=list(cnames), blocks=[(0, 0)],
        names=_param_names([trait_name], comps, [(0, 0)]), n=int(n),
        var=var, var_se=_sd(cov_s), cov=cov_s,
        pve=pve, pve_se=_sd(pve_cov), h2=h2, h2_se=h2_se,
        logL=math.nan, converged=True, n_iter=0, solver='rhe',
        theta=theta, pve_cov=pve_cov,
        enrichment=enr, enrichment_se=enr_se, enrichment_cov=enr_cov,
        beta=beta, beta_se=beta_se, beta_p=beta_p, beta_cov=beta_cov,
        prevalence=prev_arr, h2_liab=h2_liab, h2_liab_se=h2_liab_se,
        pheno_mean=np.array([pheno_mean]), pheno_sd=np.array([pheno_sd]),
        individuals=used, messages=list(msgs), timing=dict(timing), diagnostics=diag,
    )


def fit_rhe_mc(geno, Y, X=None, *, classes=None, class_names=None, alpha=-1.0, freq=None,
               rows=None, precision='float32', n_probes=25, n_blocks=100, seed=0,
               distribution='Rademacher', add_intercept=True, prevalence=None,
               traits=None, covariate_names=None, grm_names=None, common_individuals=False,
               n_threads=None, log=None):
    """Matrix-free Randomized Haseman-Elston Multi-Component (RHE-mc) regression directly
    from 2-bit PLINK `.bed` genotypes via `bedops`.

    Computes variance components, PVE, total h2, enrichments (K > 1), and genomic SNP-block
    jackknife SEs across K >= 1 disjoint SNP partitions and T >= 1 traits in 2 streaming
    passes over `.bed`, without ever forming an n x n GRM.

    geno      `BedGRM`, `falconer.geno.Bed`, PLINK prefix string (mmap), `(packed, n)` tuple,
              or `(n, m)` hard-call dosage array
    Y         (n,) for a single trait (returns GremlResult) or (n, T) for T traits sharing
              the genotypes (returns a list of T GremlResults)
    X         (n, c) covariates or None (intercept added when add_intercept=True)
    classes, class_names, alpha, freq, rows, precision
              SNP partition and standardization options (same as `BedGRM` / `fit_bed`; ignored
              if `geno` is already a `BedGRM`)
    n_probes  number of Rademacher/Gaussian Hutchinson probes (default 25)
    n_blocks  number of contiguous genomic SNP jackknife blocks for SEs (default 100; 0 to skip)
    common_individuals
              when True and Y has per-trait missing values, restrict all traits to their common
              observed individuals so all T traits run in one pass; when False (default),
              traits sharing identical missingness share one pass
    """
    t_start = time.time()
    msgs = []
    say = _logger(log, msgs)
    fg_analysis = import_tool('fastgreml', 'analysis')
    inout = import_tool('fastgreml', 'inout')
    rhe_mod = import_tool('fastgreml', 'rhe')
    from scipy.linalg import qr

    nt = int(n_threads) if n_threads else getattr(geno, 'nt', 1)
    if getattr(geno, 'matrix_free', False):
        G = geno
    else:
        G = BedGRM(geno, classes=classes, class_names=class_names, alpha=alpha, freq=freq,
                   rows=rows, precision=precision, names=grm_names, n_threads=nt)
    n_all, K = G.n, G.K
    if grm_names is not None and len(grm_names) != K:
        raise ValueError('grm_names must name each partition (%d)' % K)
    if grm_names is None and (isinstance(classes, dict) or class_names is not None or
                              getattr(geno, 'matrix_free', False)):
        comps = _unique(G.names if len(set(G.names)) == K else ['%d' % (i + 1) for i in range(K)],
                        'grm_names')
    else:
        comps = _unique(['%d' % (i + 1) for i in range(K)] if grm_names is None else grm_names,
                        'grm_names')

    Y_arr = np.asarray(Y, dtype=np.float64)
    single = Y_arr.ndim == 1
    if single:
        Y_arr = Y_arr[:, None]
    if Y_arr.ndim != 2 or Y_arr.shape[0] != n_all:
        raise ValueError('Y must have %d rows, got %s' % (n_all, Y_arr.shape))
    T = Y_arr.shape[1]
    t_names = list(traits) if traits is not None else (['y'] if T == 1 else ['y%d' % (j + 1) for j in range(T)])
    if len(t_names) != T:
        raise ValueError('traits must name each column of Y')
    t_names = _unique(t_names, 'traits')

    if X is None:
        X_arr = np.zeros((n_all, 0), dtype=np.float64)
        cnames0 = []
    else:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        if X_arr.shape[0] != n_all:
            raise ValueError('X must have %d rows, got %s' % (n_all, X_arr.shape))
        cnames0 = list(covariate_names) if covariate_names is not None else [
            'x%d' % (j + 1) for j in range(X_arr.shape[1])]
        if len(cnames0) != X_arr.shape[1]:
            raise ValueError('covariate_names must name each column of X')
    if add_intercept:
        X_arr = np.column_stack([np.ones(n_all), X_arr])
        cnames0 = ['intercept'] + cnames0
    cnames0 = _unique(cnames0, 'covariate names (with the added intercept)')
    if X_arr.shape[1] == 0:
        raise ValueError('no fixed effects: add_intercept=False needs covariates in X')

    if prevalence is not None:
        pv = list(prevalence) if np.ndim(prevalence) else [prevalence] * T
        if len(pv) != T:
            raise ValueError('prevalence: one value, or one per trait')
        prev_list = [None if v is None or not np.isfinite(v) else float(v) for v in pv]
    else:
        prev_list = [None] * T

    ok_x = np.all(np.isfinite(X_arr), axis=1)
    if common_individuals:
        ok_all = ok_x & np.all(np.isfinite(Y_arr), axis=1)
        groups = [(ok_all, list(range(T)))]
    else:
        gmap = {}
        for j in range(T):
            ok_j = ok_x & np.isfinite(Y_arr[:, j])
            key = ok_j.tobytes()
            if key not in gmap:
                gmap[key] = (ok_j, [])
            gmap[key][1].append(j)
        groups = list(gmap.values())

    results = [None] * T
    with blas_threads(nt):
        for ok_g, t_idxs in groups:
            used = np.nonzero(ok_g)[0]
            n = len(used)
            if n < 10:
                raise ValueError('there are <10 individuals in analysis.')
            Gs = G if n == n_all else G.subset(used)
            Xg, cnames = inout.independent_columns(X_arr[used], list(cnames0), say)
            Yg = Y_arr[np.ix_(used, t_idxs)]
            pmean, psd_y, Ys = fg_analysis.standardize(Yg)
            if not np.all(psd_y > 0):
                raise ValueError('a phenotype has no variance')
            Q, Rq = qr(Xg, mode='economic')
            rhe = rhe_mod.fit_rhe_mc(
                Gs, Ys, Q, n_probes=n_probes, n_blocks=n_blocks,
                seed=seed, distribution=distribution, log=say,
            )
            tm = dict(rhe['timing'])
            tm['total'] = time.time() - t_start
            for local_i, orig_t in enumerate(t_idxs):
                results[orig_t] = _summarize_rhe_trait(
                    rhe, local_i, Xg, Q, Rq, Ys[:, local_i],
                    float(pmean[local_i]), float(psd_y[local_i]),
                    t_names[orig_t], comps, cnames, used, prev_list[orig_t],
                    tm, msgs,
                )
    return results[0] if single else results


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
    At the boundary (h2 = 0) the standard error of h2 is the delta-method one,
    sqrt(cov[0, 0]) / vp, as `fit` reports it."""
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
