r"""RDR fits that return the variance explained by PCs to the non-direct total.

    from falconer import grm, rdr
    G = grm.rdr(geno, parental_sum=S)                    # R_oo, R_pp, R_op (a GRMSet)
    res = rdr.fit(G, y, pcs)                             # REML, PCs as fixed effects
    res.v_direct, res.v_nondirect, res.pc_var            # -> RDRResult
    res = rdr.fit(G, y, pcs, method='he')                # Haseman-Elston
    res = rdr.fit(G, y, pcs, pc_effect='random')         # PCs as a fourth variance component

Why
---
Relatedness disequilibrium regression (RDR; Young et al. 2018) fits
$\mathrm{Cov}(y) = v_o R_{oo} + v_p R_{pp} + v_{op} R_{op} + v_e I$, where $v_{op}$ (the
coefficient on $R_{op}$) is $2\,\mathrm{Cov}(g_o, g_{par})$.  The parental components $v_p$ and
$v_{op}$ are by design a catch-all for everything that is not a direct genetic effect: indirect
(nurture) effects, and population stratification too.  Stratification there is not a bias; what
must not happen is stratification leaking into the direct component $v_o$.

Without PCs, an environment that follows ancestry does land in $v_p$, but at the wrong scale:
$v_p$ is a coefficient on $R_{pp}$, whose between-ancestry signal is small (of the order of
$2F_{ST}$), so the coefficient that matches the environment's covariance implies a variance many
times the environment's (BEN-2: +0.59 in $v_p$ for an environmental variance of 0.05).  With PCs
as fixed effects the variance components are estimated on the part of the phenotype orthogonal to
the PCs, and the variance along the PCs is lost.  This module adds it back:

$$v_{\rm nondirect} = v_p + v_{op} + \widehat{\mathrm{Var}}(X_{PC}\beta),\qquad v_{\rm direct} = v_o .$$

The PC variance (`pc_var`)
--------------------------
With $C$ the PC columns centered over the individuals used, $S = C'C/n$ and $\hat\beta$ the
fitted PC effects,

$$\texttt{pc\_var} = \hat\beta' S \hat\beta - \mathrm{tr}\big(S\,\widehat{\mathrm{Cov}}(\hat\beta)\big),
\qquad \texttt{pc\_var\_raw} = \hat\beta' S \hat\beta .$$

`pc_var_raw` is the sample variance of the fitted values $C\hat\beta$.  It is not the quantity
to add: the genetic components are coefficients on the full matrices, so they already account for
the genetic variance that lies along the PCs (under structure the top eigenvectors of $R_{oo}$
are the PCs), and the raw value counts that part twice.  `pc_var` subtracts the variance the fitted
mixed model itself predicts along the PCs, through the mixed-model covariance of $\hat\beta$:

* REML (`method='reml'`): $\hat\beta$ is the GLS estimate and $\widehat{\mathrm{Cov}}(\hat\beta)
  = (X'\hat V^{-1}X)^{-1}$, both as `falconer.greml.fit` returns them (`beta`, `beta_cov`);
* Haseman-Elston (`method='he'`): $\hat\beta$ is the OLS estimate (HE projects the covariates out
  by least squares) and $\widehat{\mathrm{Cov}}(\hat\beta) = (A'A)^{-1}A'\hat VA(A'A)^{-1}$, with
  $A$ all fixed-effect columns and $\hat V = \sum_k \hat v_k K_k + \hat v_e I$ at the HE
  estimates.  Without other covariates this is exactly
  $(y'H_cy - \mathrm{tr}(H_c\hat V))/n$, $H_c$ the projection on the centered PCs.

So `pc_var` estimates the variance along the PCs beyond what the genetic components predict there:
an environment that follows ancestry, or genetic differentiation beyond what the relationship
matrices predict (for example under selection).  It is unbiased for the variance of the true
$C\beta$ when the model holds, and can be negative by sampling error.  On BEN-2's two-deme
population with the true parents (exact expected HE) it is 0.000 without stratification and
0.047 with an ancestry environment of variance 0.05, where `pc_var_raw` is 0.096 and 0.143.

**Caveat.**  Direct genetic effects aligned with the PCs beyond what $R_{oo}$ predicts are counted
as non-direct.  Under drift alone the relationship matrices predict them, and none are counted
twice.  Adjusting for PCs of the *parents* (e.g. computed from imputed parental genotypes) instead
of the probands' own targets this more narrowly; `pcs` takes any fixed-effect PC matrix.

Standard errors: $\mathrm{Var}(\texttt{pc\_var}) \approx 4\hat\beta'S\Sigma S\hat\beta +
2\,\mathrm{tr}(S\Sigma S\Sigma)$ with $\Sigma = \widehat{\mathrm{Cov}}(\hat\beta)$ (Gaussian
quadratic form).  For a Gaussian phenotype $\hat\beta$ is uncorrelated with the HE estimates (a
linear and a quadratic form in $y$ whose matrix annihilates the fixed effects) and asymptotically
independent of the REML estimates, so the standard error of `v_nondirect` adds the two variances.

PCs as a random effect (`pc_effect='random'`)
---------------------------------------------
The variance-component analogue: the PCs enter as a fourth component with kernel
$K_{PC} = (n/k) H_c$ ($k$ the rank of $C$), i.e. $u = C\gamma$ with isotropic $\gamma$ in the
whitened PC space.  $K_{PC}$ has unit mean diagonal and is centered, so its variance component
would be the variance along the PCs (`pc_var`; `pc_var_raw` is NaN).  **It does not reproduce the
fixed-effect correction, and is offered as a comparison only.**  A fixed effect projects the PC
space out of every relationship matrix, so $v_o$, $v_p$, $v_{op}$ are identified from relatedness
within ancestry, and it gives each PC its own effect.  The random component does neither.  It is
isotropic: its variance is spread equally over all $k$ PC directions, each with eigenvalue $n/k$,
so the directions without excess variance pin it near zero (REML), however large the excess along
the one or two PCs that carry the stratification.  And it leaves the relationship matrices whole,
whose between-ancestry blocks are nearly collinear with it (HE).  On BEN-2's two-deme population
the PC component was within 0.007 of zero in 99% of 1,250 REML fits (largest 0.026), ancestry
environment or not (standard error about 0.002), and the fits matched those without PCs.  In exact expected HE the
environment went into $v_p$, scaled up as above.

Rows: individuals with a missing phenotype, covariate or PC are dropped before anything else.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .results import Result

__all__ = ['RDRResult', 'fit', 'fixed_effect_variance']


@dataclass
class RDRResult(Result):
    """The result of `fit`.

    table() estimates:
        v_direct, v_nondirect     the direct component, and the non-direct total (parental
                                  components + pc_var)
        pc_var, pc_var_raw        the variance along the PCs: model-corrected (added to the
                                  non-direct total) and the raw sample variance of the fitted
                                  PC values (fixed effects only)
        var[<grm>], var_e         every variance component of the underlying fit
        h2_direct, h2_nondirect   shares of the total (sum of the variance components + pc_var);
                                  no standard error
    `fit` holds the underlying GremlResult or HEResult."""
    method: str
    pc_effect: str
    components: list
    direct: list
    nondirect: list
    n: int
    n_pcs: int
    v_direct: float
    v_direct_se: float
    v_nondirect: float
    v_nondirect_se: float
    pc_var: float
    pc_var_se: float
    pc_var_raw: float
    var: np.ndarray                     # (K + 1,) the variance components (GRMs, then var_e)
    var_se: np.ndarray
    total: float
    fit: Result = field(default=None, repr=False)
    pc_beta: np.ndarray = None          # (k,) fixed PC effects (fixed only)
    pc_beta_cov: np.ndarray = None
    individuals: np.ndarray = field(default=None, repr=False)

    _dict_exclude = ('individuals', 'fit')

    def _params(self):
        yield 'v_direct', None, (), self.v_direct, self.v_direct_se
        yield 'v_nondirect', None, (), self.v_nondirect, self.v_nondirect_se
        yield 'pc_var', None, (), self.pc_var, self.pc_var_se
        yield 'pc_var_raw', None, (), self.pc_var_raw, np.nan
        for i, nm in enumerate(self.components):
            yield 'var', nm, (), self.var[i], self.var_se[i]
        yield 'var_e', None, (), self.var[-1], self.var_se[-1]
        yield 'h2_direct', None, (), self.v_direct / self.total, np.nan
        yield 'h2_nondirect', None, (), self.v_nondirect / self.total, np.nan


def fixed_effect_variance(C, beta, beta_cov):
    """(pc_var, pc_var_se, pc_var_raw) for fixed effects `beta` (k,) of the columns C (n, k),
    with the sampling covariance `beta_cov` (k, k): beta'S beta - tr(S beta_cov), its standard
    error, and beta'S beta, where S = C'C / n over C centered (see the module docstring)."""
    C = np.asarray(C, dtype=np.float64)
    C = C[:, None] if C.ndim == 1 else C
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    Sig = np.asarray(beta_cov, dtype=np.float64).reshape(len(b), len(b))
    Cc = C - C.mean(axis=0)
    S = Cc.T @ Cc / Cc.shape[0]
    raw = float(b @ S @ b)
    SS = S @ Sig
    est = raw - float(np.trace(SS))
    var = 4.0 * float(b @ SS @ S @ b) + 2.0 * float(np.trace(SS @ SS))
    return est, float(np.sqrt(max(var, 0.0))), raw


def _dense_grms(G, n_threads):
    """The GRMs of a GRMSet or a list of arrays, as a list of (n, n) float32 arrays."""
    if hasattr(G, 'G') and hasattr(G, 'columns'):
        idx = np.arange(G.n)
        return [np.ascontiguousarray(G.columns(k, idx), dtype=np.float32) for k in range(G.K)], list(G.names)
    if isinstance(G, np.ndarray) and G.ndim == 2:
        G = [G]
    return [np.asarray(K, dtype=np.float32) for K in G], None


def fit(grms, y, pcs=None, X=None, *, method='reml', pc_effect='fixed', grm_names=None,
        direct=(0,), nondirect=None, covariate_names=None, log=None, n_threads=1, **fit_kw):
    """RDR (or any multi-component) fit with PCs whose variance is returned to the non-direct
    total.  Returns an RDRResult (see the module docstring).

    grms        a GRMSet (e.g. falconer.grm.rdr) or a list of (n, n) arrays: by default the
                three RDR matrices R_oo, R_pp, R_op in that order
    y           (n,) phenotype, NaN = missing
    pcs         (n, k) PC matrix (any fixed-effect PCs: the probands', their parents', ...), or
                None (then pc_var = 0 and the result is the plain fit)
    X           (n, c) other covariates, fitted as fixed effects but not counted anywhere
    method      'reml' (falconer.greml.fit) or 'he' (falconer.he.fit)
    pc_effect   'fixed' (default): PCs as fixed effects, pc_var from their fitted effects;
                'random': PCs as an extra variance component with kernel (n/k) H_c
    grm_names   names of the GRMs (default the GRMSet's, or 'o', 'p', 'op' for three)
    direct, nondirect
                positions of the GRMs that make up the direct component (default (0,)) and the
                non-direct one (default every other GRM)
    fit_kw      passed on to greml.fit or he.fit (solver, init, se, diagonal, ...)

    An intercept is always added.  Individuals with a missing value in y, X or pcs are left
    out (RDRResult.individuals: the rows used)."""
    from . import greml, he
    t0 = time.time()
    if method not in ('reml', 'he'):
        raise ValueError("method must be 'reml' or 'he', got %r" % (method,))
    if pc_effect not in ('fixed', 'random'):
        raise ValueError("pc_effect must be 'fixed' or 'random', got %r" % (pc_effect,))
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n_all = y.shape[0]
    C = None if pcs is None else np.asarray(pcs, dtype=np.float64)
    if C is not None:
        C = C[:, None] if C.ndim == 1 else C
        if C.shape[0] != n_all:
            raise ValueError('pcs must have one row per individual (%d), got %s' % (n_all, C.shape))
        if C.shape[1] == 0:
            C = None
    Xo = None if X is None else np.asarray(X, dtype=np.float64)
    if Xo is not None:
        Xo = Xo[:, None] if Xo.ndim == 1 else Xo
        if Xo.shape[0] != n_all:
            raise ValueError('X must have one row per individual (%d), got %s' % (n_all, Xo.shape))
    xnames = [] if Xo is None else (list(covariate_names) if covariate_names is not None
                                     else ['x%d' % (j + 1) for j in range(Xo.shape[1])])
    if Xo is not None and len(xnames) != Xo.shape[1]:
        raise ValueError('covariate_names must name each column of X')
    ok = np.isfinite(y)
    if Xo is not None:
        ok &= np.all(np.isfinite(Xo), axis=1)
    if C is not None:
        ok &= np.all(np.isfinite(C), axis=1)
    used = np.flatnonzero(ok)
    if len(used) < n_all:
        say('%d of %d individuals have the phenotype, every covariate and every PC' % (len(used), n_all))

    Ks, gnames = _dense_grms(grms, n_threads) if (pc_effect == 'random' and C is not None) else (None, None)
    G = grms
    if Ks is None:
        if not (hasattr(G, 'G') and hasattr(G, 'lincomb')):
            G = greml.GRMSet.from_arrays(G if not (isinstance(G, np.ndarray) and G.ndim == 2) else [G],
                                         n_threads=n_threads or 1)
        if len(used) < n_all:
            G = G.subset(used)
        K, gnames = G.K, list(G.names)
    else:
        if len(used) < n_all:
            Ks = [np.ascontiguousarray(Kk[np.ix_(used, used)]) for Kk in Ks]
        K = len(Ks)
    if grm_names is not None:
        comps = [str(v) for v in grm_names]
    elif K == 3 and (gnames is None or [str(v) for v in gnames] in (['1', '2', '3'], ['grm1', 'grm2', 'grm3'])):
        comps = ['o', 'p', 'op']
    else:
        comps = [str(v) for v in (gnames if gnames is not None else ['%d' % (i + 1) for i in range(K)])]
    if len(comps) != K:
        raise ValueError('grm_names must name each GRM')
    direct = [int(i) for i in direct]
    nondirect = [i for i in range(K) if i not in direct] if nondirect is None else [int(i) for i in nondirect]
    if set(direct) & set(nondirect) or not all(0 <= i < K for i in direct + nondirect):
        raise ValueError('direct and nondirect must be distinct positions among the %d GRMs' % K)

    n = len(used)
    yk = y[used]
    Xk = None if Xo is None else Xo[used]
    Ck = None if C is None else C[used]
    k = 0 if Ck is None else Ck.shape[1]
    fitter = greml.fit if method == 'reml' else he.fit
    pc_beta = pc_beta_cov = None
    raw = np.nan
    if Ck is not None and pc_effect == 'random':
        Cc = Ck - Ck.mean(axis=0)
        U, s, _ = np.linalg.svd(Cc, full_matrices=False)
        U = U[:, s > 1e-10 * s.max()]
        k = U.shape[1]
        Kpc = (U @ U.T) * (n / k)
        Gf = greml.GRMSet.from_arrays(Ks + [Kpc.astype(np.float32)], n_threads=n_threads or 1)
        names = comps + ['pc']
        if 'pc' in comps:
            raise ValueError("a GRM is named 'pc', the name of the PC component")
        r = fitter(Gf, yk, Xk, grm_names=names, covariate_names=xnames or None, log=say,
                   n_threads=n_threads, **fit_kw)
        var, var_se, cov = np.asarray(r.var, float), np.asarray(r.var_se, float), np.asarray(r.cov, float)
        ipc = K
        pc, pc_se = float(var[ipc]), float(var_se[ipc])
        nd = nondirect + [ipc]
        v_nd = float(var[nd].sum())
        v_nd_se = float(np.sqrt(max(cov[np.ix_(nd, nd)].sum(), 0.0)))
        var_out = np.r_[var[:K], var[K + 1]]
        se_out = np.r_[var_se[:K], var_se[K + 1]]
        total = float(var.sum())
    else:
        pnames = ['pc%d' % (j + 1) for j in range(k)]
        if set(pnames) & set(xnames):
            raise ValueError('covariate names must differ from the PC names %s' % pnames)
        A = Xk if Ck is None else (Ck if Xk is None else np.column_stack([Xk, Ck]))
        cn = (xnames + pnames) or None
        r = fitter(G, yk, A, grm_names=comps, covariate_names=cn, log=say, n_threads=n_threads, **fit_kw)
        var, var_se, cov = np.asarray(r.var, float), np.asarray(r.var_se, float), np.asarray(r.cov, float)
        var_out, se_out = var, var_se
        pc = pc_se = 0.0
        raw = 0.0 if Ck is None else np.nan
        if Ck is not None:
            if method == 'reml':
                names = list(r.covariates)
                keep = [names.index(p) for p in pnames if p in names]
                if len(keep) < k:
                    say('%d PC column(s) dropped as linearly dependent' % (k - len(keep)))
                pc_beta = np.asarray(r.beta, float)[0, keep]
                pc_beta_cov = np.asarray(r.beta_cov, float)[np.ix_(keep, keep)]
                Cu = Ck[:, [pnames.index(names[j]) for j in keep]]
            else:
                pc_beta, pc_beta_cov, Cu = _ols_pc_effects(G, yk, Xk, Ck, var, n_threads)
            pc, pc_se, raw = fixed_effect_variance(Cu, pc_beta, pc_beta_cov)
        v_nd_par = float(var[nondirect].sum())
        v_nd_par_var = float(cov[np.ix_(nondirect, nondirect)].sum())
        v_nd = v_nd_par + pc
        v_nd_se = float(np.sqrt(max(v_nd_par_var + pc_se ** 2, 0.0)))
        total = float(var.sum()) + pc
    v_d = float(var[direct].sum())
    v_d_se = float(np.sqrt(max(cov[np.ix_(direct, direct)].sum(), 0.0)))
    res = RDRResult(method=method, pc_effect=pc_effect, components=comps, direct=[comps[i] for i in direct],
                    nondirect=[comps[i] for i in nondirect], n=int(n), n_pcs=int(k), v_direct=v_d,
                    v_direct_se=v_d_se, v_nondirect=v_nd, v_nondirect_se=v_nd_se, pc_var=float(pc),
                    pc_var_se=float(pc_se), pc_var_raw=float(raw), var=var_out, var_se=se_out, total=total,
                    fit=r, pc_beta=pc_beta, pc_beta_cov=pc_beta_cov, individuals=used, messages=msgs,
                    diagnostics=dict(r.diagnostics))
    say('RDR (%s, PCs %s, k = %d): v_direct %.5g (se %.3g), v_nondirect %.5g (se %.3g), pc_var %.5g '
        '(se %.3g; raw %.5g)' % (method, pc_effect, k, v_d, v_d_se, v_nd, v_nd_se, pc, pc_se, raw))
    res.timing = dict(total=time.time() - t0)
    return res


def _ols_pc_effects(G, y, X, C, var, n_threads):
    """OLS effects of the PC columns in the regression on [1, X, C] (what HE projects out), and
    their covariance (A'A)^-1 A'V A (A'A)^-1 at V = sum_k var_k K_k + var_e I."""
    n = len(y)
    A = np.column_stack([np.ones(n)] + ([] if X is None else [X]) + [C])
    Qa, Ra = np.linalg.qr(A)
    keep = np.abs(np.diag(Ra)) > 1e-10 * np.abs(Ra).max()
    pc_cols = np.arange(A.shape[1] - C.shape[1], A.shape[1])
    keep_pc = keep[pc_cols]
    A = A[:, keep]
    AtA_inv = np.linalg.inv(A.T @ A)
    beta = AtA_inv @ (A.T @ y)
    K = G.K
    VA = var[K] * A
    for kk in range(K):
        VA = VA + var[kk] * G.symv(kk, A)
    covb = AtA_inv @ (A.T @ VA) @ AtA_inv
    pcs_set = set(pc_cols.tolist())
    sel = [i for i, c in enumerate(np.flatnonzero(keep)) if c in pcs_set]
    return beta[sel], covb[np.ix_(sel, sel)], C[:, keep_pc]
