"""Haseman-Elston regression in memory: variance components by the method of moments.

    from falconer import he
    res = he.fit([K1, K2], y, X)                     # -> HEResult
    res.get('h2', 'grm1'), res.get('var_e'), res.get('h2')
    res = he.fit(grms, y, X, se='jackknife', groups=family)
    res = he.fit_streaming(bed, y, X)                # randomized, from genotypes (he_stream)
    res = he.fit_cross(grms, Y, X)                   # several traits: genetic covariances (he_cross)
    res = he.fit_cross_streaming(bed, Y, X)          # the same from genotypes
    res = he.fit_pairs([R1, R2], y, X, pairs=focal)  # over a set of pairs, sparse or pair-table
                                                     # regressors, these equations (he_pairs)

Model and estimator
-------------------
The model is that of `falconer.greml.fit`: y = X b + sum_k g_k + e with cov(g_k) = var_k K_k
(K_k = grms[k] / wt[k]) and cov(e) = var_e I.  With P = I - QQ' the projection off the
covariates (an intercept is added unless add_intercept=False) and r = P y, every moment
equation

    r' A_a r  =  sum_k var_k tr(P A_a P K_k)  +  var_e tr(P A_a P)

holds exactly in expectation, for any symmetric "test" matrix A_a.  `fit` solves the square
system with one equation per GRM and one for the total variance (A = I):

* diagonal=False (default; classic Haseman-Elston cross-product regression): the GRM
  equations use only pairs of distinct individuals, A_a = K_a with its diagonal set to zero,
  so the variance components are identified by covariances between individuals and var_e by
  the total variance.  With one GRM and an intercept only, this is the regression of r_i r_j
  on K_ij over pairs i < j, without an intercept.
* diagonal=True: A_a = K_a, the MINQUE(0)-type equations that also use the squares r_i^2.
  These are the equations `falconer greml` solves for its starting values; both variants are
  built from that code (fastgreml.reml.he_equations).

Variance components are in the phenotype's original units; h2 of a component is its share
of the sum of all variance components (var_e included), and h2 is the sum of those shares
over the GRMs.  Estimates are not constrained: they may be negative or exceed one.

Standard errors
---------------
The products r_i r_j are far from independent (every pair that shares an individual is
correlated), so ordinary least-squares errors over pairs are wrong.  Two methods:

* se='sandwich' (default): cov(theta) = M^-1 cov(q) M^-T, with M the matrix of the
  equations and the covariance of the quadratic forms q_a = r' A_a r of a Gaussian
  phenotype, cov(q_a, q_b) = 2 tr(P A_a P V P A_b P V), at the fitted
  V = sum_k var_k K_k + var_e I.  It accounts for every pair that shares an individual and
  is calibrated for (near-)Gaussian phenotypes, which polygenic traits are: over 300
  replicate phenotypes on one GRM (n = 500, m = 1000 markers, true h2 = 0.5) the mean
  standard error was 1.04 times the standard deviation of the estimates.
  By default (n_probes=200) the traces are estimated from 200 Rademacher probes z,
  tr(A_a W A_b W) ~ mean_z (W A_a z)'(A_b W z) with W = P V P, which needs only products
  of the GRMs with thin blocks: O(n_probes n^2) work and no n x n double matrix.  Standard
  errors are within about 0.3% of the exact ones at 200 probes (about 1% at 50), far
  inside their own sampling imprecision; point estimates are unaffected.  The probes
  come from a fixed seed (seed=0 by default), so repeated fits give the same standard
  errors; the probe count and seed are recorded in the result (se_probes, se_seed).
  n_probes=0 computes the traces exactly instead: one n x n x n product per GRM and
  about K + 1 dense n x n double-precision matrices (se_probes = 0 in the result).
* se='jackknife': delete-one-block jackknife over **individuals** (a block removes its
  individuals and every pair they belong to), reusing the full-sample projection P.  Blocks
  are contiguous runs of individuals in the order given, or whole groups (groups=, e.g.
  families, which must not be split).  It needs no distributional assumption and O(n^2)
  work.  A pair with its members in two blocks leaves with either block, so the plain
  delete-one-block jackknife of a pair statistic counts its own term twice (it overstated the
  standard error by 28% in weakly related samples).  The fit removes the second count, as
  he_pairs.fit_pairs does: cov = cov_raw - (B - 1)/B M^-1 (sum_{b<b'} v v') M^-T with v the
  moment residuals of the pairs across blocks b and b' (the pair-robust, dyadic variance), and
  `jackknife` holds the delete-one-block values mapped to that covariance; the plain ones stay in
  `jackknife_raw` / `cov_jackknife_raw`.

h2 standard errors follow from cov(theta) by the delta method (sandwich) or are jackknifed
directly.

Relationship matrices are held as a fastgreml GRMSet (single precision, as GRMs read from
files; see falconer.greml), so estimates agree with a double-precision computation to about
six significant digits.  They need not be positive semi-definite.  Threads: n_threads is
used for the GRM kernels (OpenMP, per call) and as a BLAS limit scoped to the call
(falconer.threads.blas_threads).
"""
import time
from dataclasses import dataclass, field

import numpy as np

from ._he_core import (contiguous_blocks as _blocks, jackknife_cov, make_logger,
                       orthonormalize_covariates, prep_covariates, sd_from_cov as _sd,
                       shares as _shares, shares_cov_delta)
from ._tools import import_tool
from .greml import _as_grmset
from .results import Result
from .threads import blas_threads

__all__ = ['HEResult', 'HEStreamResult', 'HECrossResult', 'HEPairsResult', 'fit', 'fit_streaming',
           'fit_cross', 'fit_cross_streaming', 'merge_cross', 'fit_pairs', 'fit_pairs_models']

_CHUNK_DOUBLES = 1 << 22      # default size of an n-wide temporary: 4M doubles (32 MB)


@dataclass
class HEResult(Result):
    """The result of `fit`.

    Parameter vectors (`var`, `var_se`, `pve`, `pve_se`, rows of `cov`, `pve_cov`) hold the
    K GRM components followed by the error term.

    table() estimates (param[label], label = the GRM's name):
        var[<grm>], var_e     variance components, original units
        h2[<grm>]             share of the sum of all variance components
        h2                    sum of the shares over the GRMs
    """
    components: list
    covariates: list
    n: int
    var: np.ndarray                     # (K + 1,)
    var_se: np.ndarray
    cov: np.ndarray                     # (K + 1, K + 1) sampling covariance of var
    pve: np.ndarray                     # (K + 1,) var / sum(var)
    pve_se: np.ndarray
    pve_cov: np.ndarray
    h2: float
    h2_se: float
    se_method: str                      # 'sandwich' or 'jackknife'
    diagonal: bool
    M: np.ndarray = None                # (K + 1, K + 1) the moment equations M var = q
    q: np.ndarray = None
    n_blocks: int = 0                   # jackknife blocks (0 for the sandwich)
    jackknife: np.ndarray = None        # (n_blocks, K + 1) delete-one-block estimates of var (cross-block pairs counted once)
    jackknife_raw: np.ndarray = None    # the same as solved, before that correction
    cov_jackknife_raw: np.ndarray = None  # (K + 1, K + 1) plain jackknife covariance of var
    se_probes: int = 0                  # random probes of the sandwich (0: exact traces)
    se_seed: int = None                 # seed of those probes
    individuals: np.ndarray = field(default=None, repr=False)    # rows of the input used

    _dict_exclude = ('individuals', 'jackknife_raw')

    def _params(self):
        K = len(self.components)
        for i, nm in enumerate(self.components):
            yield 'var', nm, (), self.var[i], self.var_se[i]
        yield 'var_e', None, (), self.var[K], self.var_se[K]
        for i, nm in enumerate(self.components):
            yield 'h2', nm, (), self.pve[i], self.pve_se[i]
        yield 'h2', None, (), self.h2, self.h2_se


def _equations(G, Q, y, diagonal):
    """The moment equations (M, q) and the pieces the standard errors reuse: the diagonals
    dG (K, n) and the products G_k Q.  M[a, k] = tr(P A_a P K_k), q[a] = r' A_a r; the last
    row and column are the error term (A = I, K = I)."""
    reml = import_tool('fastgreml', 'reml')
    K, c = G.K, Q.shape[1]
    S = G.gram()
    dG = np.array([G.diag(k) for k in range(K)])
    GQ, Gy = [], []
    for k in range(K):
        A = G.symv(k, np.column_stack([Q, y]))
        GQ.append(np.ascontiguousarray(A[:, :c]))
        Gy.append(A[:, c:])
    M, q = reml.he_equations(S, dG, GQ, Q, y[:, None], Gy)
    if not diagonal:
        # A_a = K_a - D_a: remove tr(P D_a P B) = sum_i d_a,i (P B P)_ii from row a, and
        # sum_i d_a,i r_i^2 from q_a
        r = y - Q @ (Q.T @ y)
        pdiag = [dG[j] - 2.0 * np.sum(Q * GQ[j], axis=1) + np.sum((Q @ (Q.T @ GQ[j])) * Q, axis=1)
                 for j in range(K)] + [1.0 - np.sum(Q * Q, axis=1)]
        for a in range(K):
            M[a] -= [dG[a] @ p for p in pdiag]
            q[a] -= dG[a] @ (r * r)
    return M, q, dG, GQ


def _test_rows(G, a, idx, dG, diagonal):
    """Rows idx of the test matrix A_a, dense double precision (len(idx), n)."""
    A = G.columns(a, idx).T.astype(np.float64)          # symmetric: columns are rows
    if not diagonal:
        A[np.arange(len(idx)), idx] -= dG[a][idx]
    return A


def _sandwich(G, Q, theta, M, dG, diagonal, chunk):
    """cov(theta) = M^-1 cov(q) M^-T with cov(q_a, q_b) = 2 tr(A_a W A_b W), W = P V P."""
    n, K = G.n, G.K
    W = np.zeros((n, n), order='F')
    G.lincomb(theta[:K], W, dadd=np.full(n, theta[K]), full=True)
    VQ = W @ Q
    R = 0.5 * Q @ (Q.T @ VQ) - VQ                         # P V P = V + Q R' + R Q'
    for lo in range(0, n, chunk):
        s = slice(lo, min(n, lo + chunk))
        W[s] += Q[s] @ R.T + R[s] @ Q.T
    F = []                                                # A_a W, then W itself (A = I)
    for a in range(K):
        Fa = np.empty((n, n))
        for lo in range(0, n, chunk):
            idx = np.arange(lo, min(n, lo + chunk))
            Fa[idx] = _test_rows(G, a, idx, dG, diagonal) @ W
        F.append(Fa)
    F.append(W)
    A = K + 1
    Cq = np.zeros((A, A))
    for a in range(A):
        for b in range(a, A):
            t = 0.0
            for lo in range(0, n, chunk):                 # tr(F_a F_b) = sum_ij F_a,ij F_b,ji
                s = slice(lo, min(n, lo + chunk))
                t += float(np.sum(F[a][s] * F[b][:, s].T))
            Cq[a, b] = Cq[b, a] = 2.0 * t
    Minv = np.linalg.inv(M)
    return Minv @ Cq @ Minv.T

def _sandwich_probes(G, Q, theta, M, dG, diagonal, n_probes, seed):
    """The sandwich with cov(q_a, q_b) = 2 tr(A_a W A_b W) estimated from n_probes
    Rademacher probes z (Hutchinson): tr(A_a W A_b W) ~ mean_z t_a' s_b, t_a = W A_a z,
    s_b = A_b W z, symmetrized over (a, b).  W = P V P and the A_a are only applied to thin
    blocks (GRMSet.gemm, single precision), so no n x n double matrix is formed."""
    n, K = G.n, G.K
    A = K + 1
    rng = np.random.default_rng(seed)
    step = max(1, min(n_probes, _CHUNK_DOUBLES * 8 // (n * (A + 2))))   # probes per batch

    def proj(X):                                          # P X
        return X - Q @ (Q.T @ X)

    def test(a, KX, X):                                   # A_a X from K_a X
        return KX if diagonal else KX - dG[a][:, None] * X

    S = np.zeros((A, A))
    for lo in range(0, n_probes, step):
        b = min(step, n_probes - lo)
        Z = np.where(rng.random((b, n)) < 0.5, -1.0, 1.0).T   # same probes for any batch size
        PZ = proj(Z)
        VPZ = theta[K] * PZ
        AZ = []
        for k in range(K):                                # K_k [Z, PZ] in one pass over K_k
            Y = G.gemm(k, np.hstack([Z, PZ])).astype(np.float64)
            AZ.append(test(k, Y[:, :b], Z))
            VPZ += theta[k] * Y[:, b:]
        WZ = proj(VPZ)
        PAZ = proj(np.hstack(AZ))                         # P A_a z, side by side
        VPAZ = theta[K] * PAZ
        AWZ = []
        for k in range(K):                                # K_k [W z, P A_a z] in one pass
            Y = G.gemm(k, np.hstack([WZ, PAZ])).astype(np.float64)
            AWZ.append(test(k, Y[:, :b], WZ))
            VPAZ += theta[k] * Y[:, b:]
        WAZ = proj(VPAZ)
        T = [WAZ[:, a * b:(a + 1) * b] for a in range(K)] + [WZ]          # W A_a z
        Sb = AWZ + [WZ]                                                   # A_b W z
        for a in range(A):
            for c in range(A):
                S[a, c] += float(np.sum(T[a] * Sb[c]))
    Cq = (S + S.T) / n_probes                             # 2 tr(.) = 2 * symmetrized mean
    Minv = np.linalg.inv(M)
    return Minv @ Cq @ Minv.T


def _deletions(G, Q, y, dG, GQ, block, diagonal, chunk):
    """Per jackknife block b, the contributions Dq[b] (A,) and DM[b] (A, A) to q and M of
    every pair that involves an individual of block b (individuals sorted by block):
    sum_{i in b} (2 sum_j w_ij - sum_{j in b} w_ij) for the pair terms w of each equation."""
    n, K = G.n, G.K
    A = K + 1
    r = y - Q @ (Q.T @ y)
    starts = np.flatnonzero(np.r_[True, block[1:] != block[:-1]])
    dq = np.zeros((A, n))
    dM = np.zeros((A, A, n))
    AQ = [GQ[a] - (0.0 if diagonal else dG[a][:, None] * Q) for a in range(K)]     # A_a Q
    QAQ = [Q.T @ AQ[a] for a in range(K)]
    QT = Q.T
    for lo in range(0, n, chunk):
        idx = np.arange(lo, min(n, lo + chunk))
        m = len(idx)
        sel = (np.arange(m), block[idx])

        def part(Wp):                                     # 2 row sums - sums within the block
            return 2.0 * Wp.sum(axis=1) - np.add.reduceat(Wp, starts, axis=1)[sel]

        Krows = [G.columns(k, idx).T.astype(np.float64) for k in range(K)]
        for a in range(A):
            if a < K:
                Ar = Krows[a].copy()
                if not diagonal:
                    Ar[np.arange(m), idx] -= dG[a][idx]
                # rows of P A P = A - Q (AQ)' - (AQ) Q' + Q (Q'AQ) Q'
                PAP = Ar - Q[idx] @ AQ[a].T - AQ[a][idx] @ QT + (Q[idx] @ QAQ[a]) @ QT
                Ar *= r[idx, None]
                Ar *= r[None, :]
                dq[a, idx] = part(Ar)
                del Ar
            else:
                PAP = -(Q[idx] @ QT)
                PAP[np.arange(m), idx] += 1.0
                dq[a, idx] = r[idx] ** 2                  # diagonal pairs: counted once
            for k in range(K):
                dM[a, k, idx] = part(PAP * Krows[k])
            dM[a, K, idx] = PAP[np.arange(m), idx]
    Dq = np.add.reduceat(dq, starts, axis=1).T
    DM = np.moveaxis(np.add.reduceat(dM, starts, axis=2), -1, 0)
    return Dq, DM


def _cross_block_excess(G, Q, y, theta, block, B, chunk):
    """sum over block pairs b < b' of v v' (K + 1, K + 1), v the moment-equation residual of the
    pairs with one member in b and one in b': v_a = sum over those pairs of
    2 A_a,ij (r_i r_j - sum_k theta_k K_k,ij) (the identity equation has no off-diagonal pairs,
    v_K = 0); individuals sorted by block.  The delete-one-block jackknife removes such a pair with
    either block, so it holds sum v v' twice where the pair-robust (dyadic) variance holds it once
    (the same correction as he_pairs.fit_pairs; the covariate projection's share is left out)."""
    n, K = G.n, G.K
    r = y - Q @ (Q.T @ y)
    starts = np.flatnonzero(np.r_[True, block[1:] != block[:-1]])
    Mt = np.zeros((K, B, B))
    for lo in range(0, n, chunk):
        idx = np.arange(lo, min(n, lo + chunk))
        Krows = [G.columns(k, idx).T.astype(np.float64) for k in range(K)]
        fit = sum(theta[k] * Krows[k] for k in range(K))
        res = r[idx, None] * r[None, :] - fit
        cross = block[idx, None] != block[None, :]
        for a in range(K):
            E = np.where(cross, Krows[a] * res, 0.0)
            Mt[a] += _rows_by_block(np.add.reduceat(E, starts, axis=1), block[idx], B)
    iu = np.triu_indices(B, 1)
    V = np.zeros((len(iu[0]), K + 1))
    for a in range(K):
        V[:, a] = (Mt[a] + Mt[a].T)[iu]
    return V.T @ V


def _rows_by_block(R, rowblock, B):
    out = np.zeros((B, B))
    np.add.at(out, rowblock, R)
    return out


def fit(grms, y, X=None, *, grm_names=None, diagonal=False, se='sandwich', groups=None, n_blocks=100,
        add_intercept=True, covariate_names=None, chunk_rows=None, log=None, n_threads=1,
        n_probes=200, seed=0):
    """Haseman-Elston regression of one phenotype on one or several relationship matrices.
    Returns an HEResult (see the module docstring for the model and the standard errors).

    grms      a GRMSet (falconer.greml.GRMSet.from_arrays, or read from files), or a list of
              K (n, n) arrays (or one array); they need not be positive semi-definite
    y         (n,) phenotype in original units; NaN = missing
    X         (n, c) covariates or None.  With add_intercept=True (default) an intercept is
              put in front.  Linearly dependent columns are dropped (with a message)
    grm_names names of the GRMs (the labels of the estimates); default the GRMSet's
    diagonal  False (default): distinct pairs only, the classic cross-product regression;
              True: also the squares r_i^2 (MINQUE(0))
    se        'sandwich' (default; calibrated for a Gaussian phenotype) or 'jackknife'
              (over blocks of individuals)
    groups    (n,) labels kept whole within one jackknife block (families); default
              contiguous blocks in the given order.  se='jackknife' only
    n_blocks  jackknife blocks, capped at the number of individuals or groups
    n_probes  se='sandwich': random probes for the traces of the sandwich (Hutchinson);
              default 200, standard errors within about 0.3% of the exact ones in
              O(n_probes n^2) work and no n x n double-precision matrix.  n_probes=0: the
              exact traces (O(n^3), K + 1 dense n x n double matrices).  Ignored with
              se='jackknife'
    seed      integer seed of the probes; default 0, so repeated fits give the same
              standard errors.  Recorded in result.se_seed with result.se_probes (both
              0 / None for the exact traces)
    chunk_rows  rows of an n x n matrix processed at a time; default about 32 MB per
              temporary
    log       callable for the progress lines (all lines also go to result.messages)

    Individuals with a missing phenotype or covariate (or group) are dropped;
    HEResult.individuals gives the rows used, in the order of the input."""
    t_start = time.time()
    msgs, say = make_logger(log)

    if se not in ('sandwich', 'jackknife'):
        raise ValueError("se must be 'sandwich' or 'jackknife', got %r" % (se,))
    if groups is not None and se != 'jackknife':
        raise ValueError("groups= defines jackknife blocks: use it with se='jackknife'")
    if n_probes is None or isinstance(n_probes, bool) or int(n_probes) != n_probes or n_probes < 0:
        raise ValueError('n_probes must be a non-negative integer (0: the exact sandwich), got %r'
                         % (n_probes,))
    if seed is None or isinstance(seed, bool) or int(seed) != seed:
        raise ValueError('seed must be an integer, got %r' % (seed,))
    n_probes = int(n_probes) if se == 'sandwich' else 0
    seed = int(seed) if n_probes else None

    G = _as_grmset(grms, n_threads)
    nt = int(n_threads) if n_threads else G.nt
    n_all, K = G.n, G.K
    comps = [str(v) for v in (G.names if grm_names is None else grm_names)]
    if len(comps) != K:
        raise ValueError('grm_names must name each GRM')
    if len(set(comps)) != K:
        raise ValueError('the GRM names must be distinct: %s' % comps)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1:
        raise ValueError('he.fit fits one phenotype: y must be (n,), got shape %s' % (y.shape,))
    if y.shape[0] != n_all:
        raise ValueError('y must have one value per individual of the GRMs (%d), got %d' % (n_all, len(y)))
    X, cnames = prep_covariates(n_all, X, add_intercept, covariate_names, require_nonempty=True)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (n_all,):
            raise ValueError('groups must have one label per individual (%d), got shape %s'
                             % (n_all, groups.shape))
        if groups.dtype.kind == 'f':
            ok &= np.isfinite(groups)
    used = np.flatnonzero(ok)
    if len(used) < n_all:
        say('%d of %d individuals have the phenotype and every covariate observed' % (len(used), n_all))
    if len(used) < 10:
        raise ValueError('there are <10 individuals in analysis.')
    if se == 'jackknife':
        block = _blocks(len(used), n_blocks, None if groups is None else groups[used])
        order = np.argsort(block, kind='stable')
        keep, block = used[order], block[order]
        B = int(block.max()) + 1
    else:
        keep, block, B = used, None, 0
    n = len(keep)
    chunk = int(chunk_rows) if chunk_rows else max(1, _CHUNK_DOUBLES // n)

    with blas_threads(nt):
        t0 = time.time()
        Gs = G if n == n_all and np.array_equal(keep, np.arange(n)) else G.subset(keep)
        Q, cnames = orthonormalize_covariates(X[keep], cnames, say)
        yk = y[keep]
        M, q, dG, GQ = _equations(Gs, Q, yk, bool(diagonal))
        theta = np.linalg.solve(M, q)
        timing = dict(moments=time.time() - t0)
        t0 = time.time()
        shares = _shares(theta)
        if se == 'sandwich':
            if not n_probes:
                cov = _sandwich(Gs, Q, theta, M, dG, bool(diagonal), chunk)
            else:
                cov = _sandwich_probes(Gs, Q, theta, M, dG, bool(diagonal), n_probes, seed)
            scov = shares_cov_delta(theta, cov, shares)
            jk = jk_raw = cov_raw = None
        else:
            Dq, DM = _deletions(Gs, Q, yk, dG, GQ, block, bool(diagonal), chunk)
            jk = np.stack([np.linalg.solve(M - DM[b], q - Dq[b]) for b in range(B)])
            from .he_pairs import _adjust_loo
            jk_raw = jk
            cov_raw = jackknife_cov(jk_raw)
            excess = ((B - 1) / B) * np.linalg.inv(M) @ _cross_block_excess(
                Gs, Q, yk, theta, block, B, chunk) @ np.linalg.inv(M).T
            jk = _adjust_loo(jk_raw, cov_raw, excess, K + 1)
            if jk is None:
                jk = jk_raw
                say('jackknife: a delete-one-block fit failed; cov is the plain delete-one-block '
                    'covariance (no cross-block pair correction)')
            cov, scov = jackknife_cov(jk), jackknife_cov(_shares(jk))
        timing['se'] = time.time() - t0
    shares_se = _sd(scov)
    res = HEResult(
        components=comps, covariates=list(cnames), n=int(n), var=theta, var_se=_sd(cov), cov=cov,
        pve=shares[:K + 1], pve_se=shares_se[:K + 1], pve_cov=scov[:K + 1, :K + 1],
        h2=float(shares[K + 1]), h2_se=float(shares_se[K + 1]), se_method=se, diagonal=bool(diagonal),
        M=M, q=q, n_blocks=B, jackknife=jk, jackknife_raw=jk_raw, cov_jackknife_raw=cov_raw, se_probes=n_probes, se_seed=seed, individuals=np.sort(keep), messages=msgs,
        diagnostics=dict(condition=float(np.linalg.cond(M)), n_covariates=int(Q.shape[1])))
    say('Haseman-Elston regression (%s), n = %d, standard errors: %s'
        % ('with the squares' if diagonal else 'distinct pairs', n,
           ('exact sandwich' if not n_probes else 'sandwich from %d random probes (seed %d)' % (n_probes, seed))
           if se == 'sandwich' else 'jackknife over %d blocks' % B))
    for e in res.table():
        say('  %-24s %12.6g  (se %.4g)' % (e.name, e.estimate, e.se))
    res.timing = dict(timing, total=time.time() - t_start)
    return res


# randomized HE straight from genotypes (no n x n matrix); defined in he_stream, which
# imports HEResult from here; and several traits at once, defined in he_cross. Resolved
# lazily (PEP 562) so that importing he_stream first does not hit a circular import.
def __getattr__(name):
    if name in ('HEStreamResult', 'fit_streaming'):
        from . import he_stream
        return getattr(he_stream, name)
    if name in ('HECrossResult', 'fit_cross', 'fit_cross_streaming', 'merge_cross'):
        from . import he_cross
        return getattr(he_cross, name)
    if name in ('HEPairsResult', 'fit_pairs', 'fit_pairs_models'):
        from . import he_pairs
        return getattr(he_pairs, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
