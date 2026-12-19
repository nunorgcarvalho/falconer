"""
REML for multi-component (and multi-trait) linear mixed models with dense GRMs.

Model (T traits, n individuals, K GRMs; vectors are stacked by trait):

    y = (I_T (x) X) b + g_1 + ... + g_K + e
    cov(y) = H = sum_{blocks l=(g,k)} sum_i theta[l,i] * E_gk (x) G_i  +  theta[l,e] * E_gk (x) R_l

Same parameterisation, REML objective, trust-region (dogleg) optimiser and convergence rule
as MPH.  What differs is how the per-iteration quantities are obtained:

    solver 'direct'   Cholesky + explicit inverse of H: exact gradient (exact traces), exact
                      log-likelihood.  O(n^3) per iteration; the reference implementation.
    solver 'pcg'      no factorisation.  H^-1 [y, X, probes] by preconditioned conjugate
                      gradients (all right-hand sides at once: one BLAS-3 product per CG
                      step), traces tr(P dH) by Hutchinson probes, with the products
                      G_i * probes computed ONCE before the first iteration.  O(n^2) per
                      iteration.

In both, second-order information is the average-information matrix
AI_lm = 1/2 y'P dH_l P dH_m P y, which needs only products with single vectors, instead of
the K-times-(number of probes) products and solves that a stochastic Fisher matrix costs.
"""
import time

import numpy as np
from . import kernel, linalg


class NotPD(Exception):
    pass


def _coldot(A, B):
    return np.einsum('ij,ij->j', A, B, dtype=np.float64)


# --------------------------------------------------------------------------
# trust-region dogleg step (as in MPH: the region is ||diag(FI) p|| <= delta)
# --------------------------------------------------------------------------
def _optim_quad(a, b, c, xlb, xub):
    f = lambda x: a * x * x + b * x + c  # noqa: E731
    x0 = -b / (2 * a) if a != 0 else np.inf
    ylb, yub = f(xlb), f(xub)
    if xlb < x0 < xub:
        y0 = f(x0)
        if y0 < ylb:
            return x0, y0
        return (xlb, ylb) if ylb < yub else (xub, yub)
    return (xlb, ylb) if ylb < yub else (xub, yub)


def dogleg(grad, FI, delta):
    '''maximise p'grad - p'FI p/2 subject to ||diag(FI) p|| <= delta.
    Returns (step p, predicted increase, fraction of the Newton step taken).'''
    diag = np.diag(FI).copy()
    g = -grad / diag
    B = FI / np.outer(diag, diag)
    Bg = B @ g
    pu = -(g @ g) / (g @ Bg) * g
    pb = -np.linalg.solve(B, g)
    pd = pb - pu
    tU, fU = _optim_quad(0.5 * pu @ B @ pu, pu @ g, 0.0, 0.0, min(1.0, delta / np.linalg.norm(pu)))
    ca, cb, cc = pd @ pd, 2 * pd @ pu, pu @ pu - delta * delta
    disc = cb * cb - 4 * ca * cc
    fa, fb, fc = 0.5 * pd @ B @ pd, pu @ B @ pd + pd @ g, 0.5 * pu @ B @ pu + pu @ g
    if disc < 0 or ca == 0:
        return tU * pu / diag, -fU, 0.0
    lb, ub = (-cb - np.sqrt(disc)) / (2 * ca), (-cb + np.sqrt(disc)) / (2 * ca)
    if ub <= 0 or lb > 1:
        return tU * pu / diag, -fU, 0.0
    tB, fB = _optim_quad(fa, fb, fc, max(0.0, lb), min(1.0, ub))
    if fB < fU:
        return (pu + tB * pd) / diag, -fB, tB
    return tU * pu / diag, -fU, 0.0


def he_equations(S, dG, GQ, Q, Y, GY, g=0, k=0, rl=None):
    '''Haseman-Elston (MINQUE(0)-type) moment equations of the (co)variance block (g, k),
        sum_j tr(M A_i M A_j) theta_j = y_g' M A_i M y_k,   M = I - QQ',
    over A = (G_1, ..., G_K, R), R = diag(rl) (default I).  Plain arrays, so the estimator
    falconer.he uses the same code as the starting values here (Model.he_init).
      S (K, K) tr(G_i G_j) (GRMSet.gram);  dG (K, n) diagonals;  GQ: K arrays (n, c), G_i Q;
      Q (n, c) orthonormal;  Y (n, T) phenotypes;  GY: K arrays (n, T), G_i Y.
    Returns (Tm (K+1, K+1), rhs (K+1,)).'''
    K = len(GQ)
    rl = np.ones(Y.shape[0]) if rl is None else rl
    QtY = Q.T @ Y
    Yt = Y - Q @ QtY                                                     # M y
    ygt, ykt = Yt[:, g], Yt[:, k]
    QGQ = [Q.T @ GQ[i] for i in range(K)]                               # Q'G_i Q
    RQ = rl[:, None] * Q
    QRQ = Q.T @ RQ
    Tm = np.empty((K + 1, K + 1))
    for i in range(K):
        for j in range(i + 1):
            Tm[i, j] = Tm[j, i] = S[i, j] - 2.0 * np.sum(GQ[i] * GQ[j]) + np.sum(QGQ[i] * QGQ[j].T)
        Tm[i, K] = Tm[K, i] = dG[i] @ rl - 2.0 * np.sum(GQ[i] * RQ) + np.sum(QGQ[i] * QRQ.T)
    Tm[K, K] = rl @ rl - 2.0 * np.sum(RQ * RQ) + np.sum(QRQ * QRQ.T)
    rhs = np.array([ygt @ (GY[i] - GQ[i] @ QtY)[:, k] for i in range(K)] + [ygt @ (rl * ykt)])
    return Tm, rhs


# --------------------------------------------------------------------------
# solvers
# --------------------------------------------------------------------------
class _Base(object):
    def __init__(self, model):
        self.m = model
        self.n, self.T = model.n, model.T
        self.grms = model.grms

    def _coef(self, theta, l):
        nv = self.m.n_vcs
        return theta[l * nv:(l + 1) * nv - 1], theta[(l + 1) * nv - 1]


class DirectSolver(_Base):
    '''Cholesky and explicit inverse of H: exact solves, traces and log-determinant.'''
    exact = True

    def __init__(self, model, dtype=np.float32):
        _Base.__init__(self, model)
        self.dtype = dtype
        N = self.n * self.T
        self.H = np.empty((N, N), dtype=dtype, order='F')

    def factor(self, theta):
        m, n = self.m, self.n
        d = m.dsc
        for l, (g, k) in enumerate(m.blocks):          # straight into the blocks of H
            c, e = self._coef(theta, l)
            if d is None:
                self.grms.lincomb(c, self.H[g * n:(g + 1) * n, k * n:(k + 1) * n], e * m.rmat[:, l],
                                  full=(g != k))
            else:                                      # scaled form D A D + e I (see Model.set_data)
                self.grms.lincomb(c, self.H, np.full(n, e), scale=d)
        if linalg.potrf(self.H) != 0:
            return False
        self.logdet = 2.0 * np.sum(np.log(np.diag(self.H).astype(np.float64)))
        if linalg.potri(self.H) != 0:
            return False
        if d is not None:                              # H^-1 = D (D A D + e I)^-1 D
            # masked individuals contribute e on the diagonal: take them out of log|H|
            self.logdet = None if m.wmode else self.logdet - m.n_pad * np.log(theta[m.n_vcs - 1])
            dd = d.astype(self.dtype)
            self.H *= dd[:, None]
            self.H *= dd[None, :]
        return True

    def solve(self, B, **kw):
        return linalg.symm(self.H, np.asfortranarray(B, dtype=self.dtype))

    def tr_inv(self, l, i):
        '''tr(H^-1 dH) for parameter (block l, component i; i == K is the error term).'''
        n, m = self.n, self.m
        g, k = m.blocks[l]
        blk = self.H[g * n:(g + 1) * n, k * n:(k + 1) * n]
        if i == m.K:
            t = float(np.dot(np.diag(blk).astype(np.float64), m.rmat[:, l]))
        elif g == k:
            t = self.grms.trdot(i, blk)
        else:
            t = self.grms.trdot_gen(i, blk)
        return t if g == k else 2.0 * t


class EigenSolver(_Base):
    '''One GRM, homoscedastic errors, data rotated by the eigenvectors of the GRM: H is
    then block diagonal with one T x T block per eigenvalue,
        M_j = Vg * s_j + Ve,
    so that solves, exact traces and the log-determinant all cost O(n T^3).  The O(n^3)
    eigendecomposition is done once and serves every trait, and every pair of traits, on
    the same individuals.'''
    exact = True

    def factor(self, theta):
        m, n, T = self.m, self.n, self.T
        s = self.grms.s
        M = np.empty((n, T, T))
        for l, (g, k) in enumerate(m.blocks):
            c, e = self._coef(theta, l)
            M[:, g, k] = M[:, k, g] = c[0] * s + e * m.rmat[:, l]
        try:
            ev = np.linalg.eigvalsh(M)
        except np.linalg.LinAlgError:
            return False
        if not np.all(ev[:, 0] > 0):
            return False
        self.Minv = np.linalg.inv(M)
        self.logdet = float(np.sum(np.log(ev)))
        return True

    def solve(self, B, **kw):
        n, T = self.n, self.T
        B = np.asarray(B, dtype=np.float64)
        Bb = B.reshape(T, n, -1)
        out = np.einsum('jgk,kjc->gjc', self.Minv, Bb)
        return out.reshape(T * n, -1)

    def tr_inv(self, l, i):
        m = self.m
        g, k = m.blocks[l]
        t = float(self.Minv[:, g, k] @ (self.grms.s if i < m.K else m.rmat[:, l]))
        return t if g == k else 2.0 * t


class PCGSolver(_Base):
    """Iterative solver: preconditioned conjugate gradients on H for many right-hand sides
    at once, with stochastic traces.

    precond='jacobi'  no factorisation at all (block-Jacobi preconditioner): O(n^2) per CG
                      step, the choice when n is so large that a Cholesky is unaffordable.
    precond='chol'    H is factorised (Cholesky) and solves are direct.  At a later
                      parameter value the previous factor can instead serve as the
                      preconditioner ("factor once, then refine": CG then converges in a
                      handful of steps because consecutive H differ little).  Which of the
                      two is used is decided from measured timings: refinement costs about
                      2 x (CG steps) x (time of one direct multi-vector solve), a new
                      factorisation costs what the last one did.  Refinement wins only for
                      very large n, where the O(n^3) factorisation dwarfs O(n^2) sweeps.
    """
    exact = False

    def __init__(self, model, tol=1e-5, maxit=500, precond='jacobi'):
        _Base.__init__(self, model)
        self.tol, self.maxit, self.kind = tol, maxit, precond
        self.Hb = None                 # never allocated: matvec streams directly from packed/matrix-free GRMs
        self._tile_buf = None
        self._coefs = None
        self._dadd = None
        self._diag = None
        self.n_matvec = 0
        self.n_cg = []
        self.L = None
        self.direct_now = False
        self.refactor = True
        self.n_factor = 0
        self.t_chol = self.t_solve = None
        self.logdet = None
        self._theta_factored = None
        self._logdet_factored = None
        self.cg_expect = 3
        self.ny = None

    def _store_params(self, theta):
        '''Record block coefficients, diagonal terms, and exact block diagonals in O(K n)
        without allocating any dense n x n matrix H.'''
        m, n = self.m, self.n
        nv = m.n_vcs
        self._coefs = [np.asarray(theta[l * nv:(l + 1) * nv - 1], dtype=np.float64)
                       for l in range(len(m.blocks))]
        if m.dsc is not None:
            e = float(theta[nv - 1])
            self._dadd = [np.full(n, e, dtype=np.float64)]
            self._diag = [(m.dsc ** 2) * (self._coefs[0] @ m.dG) + e]
        else:
            self._dadd = [theta[(l + 1) * nv - 1] * m.rmat[:, l] for l in range(len(m.blocks))]
            self._diag = [self._coefs[l] @ m.dG + self._dadd[l] for l in range(len(m.blocks))]

    def factor(self, theta):
        m, n, T = self.m, self.n, self.T
        self.direct_now = False
        self.logdet = None
        if self.kind == 'chol':
            if (self._theta_factored is not None and not self.refactor
                    and np.array_equal(theta, self._theta_factored)):
                self.direct_now = True
                self.logdet = self._logdet_factored
                return True
            need_refactor = self.refactor
            if not need_refactor and self.t_chol is not None and self.t_solve is not None:
                # refine only if ~1 main solve (+ minor AI solve) x cg_expect steps x
                # (precondition + product ~ 2 direct solves) is cheaper than factorising again
                need_refactor = (2.2 * self.cg_expect * self.t_solve > self.t_chol)
            if not need_refactor:
                self._store_params(theta)            # products with the new H, old factor
                return True
            t0 = time.time()
            N = n * T
            if self.L is None:
                self.L = np.empty((N, N), dtype=np.float32, order='F')
            self._theta_factored = None
            self._logdet_factored = None
            for l, (g, k) in enumerate(m.blocks):    # H is formed in place, then factorised
                c, e = self._coef(theta, l)
                if m.dsc is None:
                    self.grms.lincomb(c, self.L[g * n:(g + 1) * n, k * n:(k + 1) * n], e * m.rmat[:, l],
                                      full=(g != k))
                else:
                    self.grms.lincomb(c, self.L, np.full(n, e), scale=m.dsc)
            if linalg.potrf(self.L) != 0:
                self.refactor = True
                return False
            if not m.wmode:
                self.logdet = 2.0 * np.sum(np.log(np.diag(self.L).astype(np.float64)))
                if m.dsc is not None:
                    self.logdet -= m.n_pad * np.log(theta[m.n_vcs - 1])
            self._theta_factored = np.array(theta, dtype=np.float64, copy=True)
            self._logdet_factored = self.logdet
            self.direct_now = True
            self.refactor = False
            self.cg_expect = 3
            self.n_factor += 1
            self.t_chol = time.time() - t0
            return True
        self._store_params(theta)
        # block-Jacobi preconditioner: the T x T diagonal blocks per individual
        D = np.empty((n, T, T))
        for l, (g, k) in enumerate(m.blocks):
            d = self._diag[l]
            D[:, g, k] = d
            D[:, k, g] = d
        try:
            if np.any(np.linalg.eigvalsh(D)[:, 0] <= 0):
                return False
            self.Minv = np.linalg.inv(D).astype(np.float32)
        except np.linalg.LinAlgError:
            return False
        self.ny = None
        if m.nystrom and (m.r + m.s_deflate * m.T) >= 8:
            self._nystrom(theta)
        return True

    def _nystrom(self, theta):
        """Randomised Nystrom preconditioner.  The products (genetic part of H) Z with the
        probe vectors are already in memory (plus U_blk when Hutchinson++ deflation is
        active), and they sketch the range of that matrix: A ~ Y C^+ Y', Y = A Omega,
        C = Omega' A Omega.  Including U_blk ensures the top PCs deflated from Z are still
        preconditioned in CG at zero extra passes over the GRMs.  Preconditioner:
        M = D + Y C^+ Y' (D: block-Jacobi), applied through Woodbury in O(n (r + sT))."""
        m = self.m
        if m.s_deflate > 0:
            Omega = np.asfortranarray(np.hstack([m.U_blk, m.Z]), dtype=np.float32)
            AOm = np.asfortranarray(np.hstack([m.AU(theta), m.AZ(theta)]), dtype=np.float32)
        else:
            Omega = m.Z
            AOm = m.AZ(theta)
        Y = AOm * m.dsc.astype(np.float32)[:, None] if m.dsc is not None else AOm
        C = (Omega.T @ AOm).astype(np.float64)
        C = 0.5 * (C + C.T)
        lam, V = np.linalg.eigh(C)
        keep = lam > 1e-5 * lam[-1]
        if lam[-1] <= 0 or not keep.any():
            return
        Yt = np.asfortranarray(Y @ (V[:, keep] / np.sqrt(lam[keep])).astype(np.float32))
        DY = self._jacobi(Yt)
        S = np.eye(Yt.shape[1]) + (Yt.T @ DY).astype(np.float64)
        try:
            Sinv = np.linalg.inv(0.5 * (S + S.T))
            np.linalg.cholesky(Sinv)
        except np.linalg.LinAlgError:
            return
        self.ny = (DY, Sinv.astype(np.float32))

    def _get_tile_buf(self, b):
        if b <= 4 or getattr(self.grms, 'matrix_free', False):
            return None
        n = self.n
        tile = min(n, max(64, min(2048, (1 << 24) // max(n, 1))))
        need = n * tile
        if self._tile_buf is None or self._tile_buf.size < need:
            self._tile_buf = np.empty(need, dtype=np.float32)
        return self._tile_buf

    def matvec(self, V):
        n, T, m = self.n, self.T, self.m
        b = V.shape[1]
        self.n_matvec += b
        if T == 1:
            buf = self._get_tile_buf(b)
            return self.grms.lincomb_matvec(self._coefs[0], V, dadd=self._dadd[0], scale=m.dsc,
                                            diag=self._diag[0], buf=buf)
        out = np.zeros(V.shape, dtype=np.float32, order='F')
        for l, (g, k) in enumerate(m.blocks):
            if g == k:
                buf = self._get_tile_buf(b)
                out[g * n:(g + 1) * n] += self.grms.lincomb_matvec(
                    self._coefs[l], np.asfortranarray(V[k * n:(k + 1) * n]),
                    dadd=self._dadd[l], diag=self._diag[l], buf=buf)
            else:
                buf = self._get_tile_buf(2 * b)
                Vpair = np.asfortranarray(np.hstack([V[k * n:(k + 1) * n], V[g * n:(g + 1) * n]]))
                Rpair = self.grms.lincomb_matvec(self._coefs[l], Vpair, dadd=self._dadd[l],
                                                 diag=self._diag[l], buf=buf)
                out[g * n:(g + 1) * n] += Rpair[:, :b]
                out[k * n:(k + 1) * n] += Rpair[:, b:]
        return out

    def precond(self, R):
        if self.kind == 'chol':
            return linalg.potrs(self.L, R)
        Z = self._jacobi(R)
        if self.ny is not None:
            DY, Sinv = self.ny
            Z -= DY @ (Sinv @ (DY.T @ R))
        return Z

    def _jacobi(self, R):
        n, T = self.n, self.T
        if T == 1:
            return np.asfortranarray(R * self.Minv[:, 0, 0][:, None])
        Z = np.empty(R.shape, dtype=np.float32, order='F')
        for g in range(T):
            acc = 0
            for k in range(T):
                acc = acc + self.Minv[:, g, k][:, None] * R[k * n:(k + 1) * n]
            Z[g * n:(g + 1) * n] = acc
        return Z

    def solve(self, B, X0=None, tol=None):
        """H X = B.  Weighted models are solved in the scaled form (see Model.set_data):
        H^-1 B = D (D A D + e I)^-1 D B."""
        d = self.m.dsc
        if d is None:
            return self._solve(B, X0, tol)
        d32 = d.astype(np.float32)[:, None]
        if X0 is not None:
            X0 = np.where(d32 > 0, np.asarray(X0, dtype=np.float32) / np.maximum(d32, 1e-30), 0)
        X = self._solve(d32 * np.asarray(B, dtype=np.float32), X0, tol)
        X *= d32
        return X

    def _solve(self, B, X0=None, tol=None):
        """H X = B column by column (independent CG recurrences sharing each product H P).
        Raises NotPD if a search direction has non-positive curvature."""
        B = np.asfortranarray(B, dtype=np.float32)
        if self.direct_now:
            t0 = time.time()
            X = linalg.potrs(self.L, B)
            if B.shape[1] >= 8 and self.t_solve is None:
                self.t_solve = time.time() - t0
            return X
        nrhs = B.shape[1]
        tol = np.broadcast_to(np.asarray(self.tol if tol is None else tol, dtype=np.float64), (nrhs,))
        bnorm = np.sqrt(_coldot(B, B))
        bnorm[bnorm == 0] = 1.0
        t0 = time.time()
        if self.kind == 'chol':
            X0 = None                      # the old factor already gives an excellent start
        if X0 is not None:
            X = np.asfortranarray(X0, dtype=np.float32).copy(order='F')
            R = B - self.matvec(X)
        else:
            X = np.zeros(B.shape, dtype=np.float32, order='F')
            R = B.copy(order='F')
        act = np.arange(nrhs)
        Zp = self.precond(R)
        P = Zp.copy(order='F')
        rz = _coldot(R, Zp)
        it = 0
        Xa = X
        while True:
            rn = np.sqrt(_coldot(R, R))
            done = rn <= tol[act] * bnorm[act]
            if done.all() or it >= self.maxit:
                X[:, act] = Xa
                break
            if done.sum() * 4 >= len(act):          # drop converged columns from the product
                X[:, act] = Xa
                keep = ~done
                act = act[keep]
                Xa, R, P, rz = (np.asfortranarray(Xa[:, keep]), np.asfortranarray(R[:, keep]),
                                np.asfortranarray(P[:, keep]), rz[keep])
            Q = self.matvec(P)
            pq = _coldot(P, Q)
            if np.any(pq <= 0):
                raise NotPD()
            alpha = (rz / pq).astype(np.float32)
            Xa += P * alpha
            R -= Q * alpha
            Zp = self.precond(R)
            rz_new = _coldot(R, Zp)
            P *= (rz_new / rz).astype(np.float32)
            P += Zp
            rz = rz_new
            it += 1
        self.n_cg.append(it)
        if self.kind == 'chol' and nrhs >= 8:
            self.cg_expect = max(1, it)
            if time.time() - t0 > self.t_chol:
                self.refactor = True
        return X


def _orthonormalize_hutch_pcs(U, n, max_s):
    '''Validate and orthonormalize user-supplied Hutchinson++ deflation PCs (n x s).'''
    U = np.asarray(U[0] if isinstance(U, (tuple, list)) else U, dtype=np.float64)
    if U.ndim == 1:
        U = U[:, None]
    if U.shape[0] != n:
        raise ValueError('hutch_pcs must have %d rows, got %s' % (n, U.shape))
    if U.shape[1] == 0 or max_s <= 0:
        return None
    if U.shape[1] > max_s:
        U = U[:, :max_s]
    Q, _, keep = linalg.orthonormal_basis(U, 1e-12)
    if not keep.any():
        return None
    return np.ascontiguousarray(Q, dtype=np.float64)


def _auto_deflate_pcs(grms, s, seed=0, n_power=2):
    '''Top-s orthonormal eigenvectors of G_tot = sum_k G_k via randomized subspace iteration
    (n_power + 1 batched matvecs).  Works identically for packed GRMSet and matrix-free BedGRM
    with K >= 1.'''
    n, K = grms.n, grms.K
    s = int(min(max(s, 0), n - 1))
    if s <= 0:
        return None
    oversamp = min(8, n - s)
    ell = s + oversamp
    rng = np.random.RandomState(seed + 104729)
    Q, _ = np.linalg.qr(rng.standard_normal((n, ell)), mode='reduced')
    ones_k = np.ones(K, dtype=np.float64)

    def mv(V):
        V32 = np.asfortranarray(V, dtype=np.float32)
        if K == 1:
            return np.asarray(grms.gemm(0, V32), dtype=np.float64)
        return np.asarray(grms.lincomb_matvec(ones_k, V32), dtype=np.float64)

    for _ in range(n_power):
        Q, _ = np.linalg.qr(mv(Q), mode='reduced')
    GQ = mv(Q)
    B = 0.5 * (Q.T @ GQ + GQ.T @ Q)
    evals, evecs = np.linalg.eigh(B)
    idx = np.argsort(evals)[::-1][:s]
    return np.ascontiguousarray(Q @ evecs[:, idx], dtype=np.float64)


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------
class Model(object):
    def __init__(self, grms, Y, Q, rw=None, n_probes=100, seed=0, distribution='Rademacher',
                 solver='pcg', double=False, cg_tol=1e-5, control_variates=True, log=print,
                 share=None, nystrom=True, mask=None, deflate_pcs=0, hutch_pcs=None):
        '''Y: n x T (already standardised), Q: n x c orthonormal basis of the covariates,
        rw: n x T error-variance weights.
        mask (T = 1): boolean, True for individuals in the analysis.  The model is then
        fitted on the GRMs as they are, with the other individuals masked out (Y and Q must
        be zero in their rows) -- algebraically the model on the sub-GRMs, but nothing has
        to be gathered or recomputed when traits differ in who is missing.
        share: an earlier Model on the same GRMs, whose probe products are reused.
        deflate_pcs: Hutchinson++ spectral deflation rank s (top-s PCs of sum_k G_k
        computed exactly in the trace, probes restricted to the deflated bulk P_perp).
        hutch_pcs: optional precomputed (n, s) PC basis for Hutchinson++ deflation.'''
        self.grms, self.log = grms, log
        self.n, self.T = Y.shape
        self.K = grms.K
        self.n_vcs = self.K + 1
        self.blocks = [(g, k) for g in range(self.T) for k in range(g + 1)]
        self.var_index = [self.blocks.index((g, g)) for g in range(self.T)]
        self.n_params = len(self.blocks) * self.n_vcs
        # positions of the residual variance of every trait in the parameter vector
        self.resid_index = [l * self.n_vcs + self.K for l in self.var_index]
        n, T = self.n, self.T
        self.mask = None if mask is None or np.all(mask) else np.asarray(mask, dtype=bool)
        if self.mask is not None:
            if T != 1 or rw is not None:
                raise ValueError('masked individuals need a single trait without error weights')
            rw = self.mask.astype(np.float64)[:, None]
        self.n_pad = 0 if self.mask is None else int(n - self.mask.sum())
        rw = np.ones((n, T)) if rw is None else np.asarray(rw, dtype=np.float64)
        self.rmat = np.column_stack([rw[:, g] if g == k else np.sqrt(rw[:, g] * rw[:, k])
                                     for g, k in self.blocks])
        self.y = np.asfortranarray(Y.T.reshape(-1)[:, None], dtype=np.float64)      # nT x 1
        self.Q = Q
        self.c = Q.shape[1]
        c = self.c
        self.X = np.zeros((n * T, c * T), order='F')
        for g in range(T):
            self.X[g * n:(g + 1) * n, g * c:(g + 1) * c] = Q
        self.dof = (n - self.n_pad) * T - c * T
        self.r = n_probes
        self._deflate_pcs = int(deflate_pcs or 0)
        self._hutch_pcs_in = hutch_pcs
        if solver == 'eigen':
            self.solver = EigenSolver(self)
        elif solver == 'direct':
            self.solver = DirectSolver(self, np.float64 if double else np.float32)
        else:
            self.solver = PCGSolver(self, tol=cg_tol, precond='chol' if solver == 'chol' else 'jacobi')
        if self.solver.exact:
            hutch_key = ('exact', 0)
        elif hutch_pcs is not None:
            hutch_key = ('user', id(hutch_pcs))
        else:
            hutch_key = ('auto', max(0, self._deflate_pcs))
        self._probe_spec = (seed, distribution, n_probes, hutch_key)
        self.timing = {}
        self._warm = None
        self.dsc = None if self.mask is None else self.mask.astype(np.float64)
        self.wmode = False
        self.offdiag = False
        self.nystrom = nystrom
        self.control_variates = control_variates
        self.U_s = None
        self.GU = None
        self.U_blk = None
        self.tr_UG_U = None
        self.s_deflate = 0
        # log-likelihood terms of the null model (no genetic variance), as MPH reports
        # logLL relative to it
        rvec = np.concatenate([rw[:, g] for g in range(T)])
        if self.mask is not None:
            rvec = np.ones(n)                    # masked rows of X and y are zero
        yv = self.y[:, 0]
        xrx = self.X.T @ (self.X / rvec[:, None])
        xry = self.X.T @ (yv / rvec)
        varp = (yv @ (yv / rvec) - xry @ np.linalg.solve(xrx, xry)) / self.dof
        self.null_ldet_r = float(np.sum(np.log(rvec)) + (n - self.n_pad) * T * np.log(varp))
        self.null_ldet_xrx = float(np.linalg.slogdet(xrx)[1] - self.X.shape[1] * np.log(varp))
        if share is not None and share.grms is grms and share.T == T and \
                share._probe_spec == self._probe_spec:
            self._base = share._base             # probes and their products: computed once
        else:
            self._base = self._make_base()
        self._derive()

    def set_data(self, y, rw, offdiag=False):
        '''Replace the response and the error weights (T = 1): used by the iteratively
        reweighted models (PQL for binary traits), where both change every outer iteration
        while the GRMs, the probes and all precomputed products stay valid.

        offdiag=True: the estimating function of each GRM component uses offdiag(G_i) in
        place of G_i,  1/2 [(Py)' B_i (Py) - tr(P B_i)],  B_i = G_i - diag(G_i), so that
        the squares y_i^2 inform only the error scale (see marginal.py).'''
        self.offdiag = bool(offdiag)
        self.y = np.asfortranarray(np.asarray(y, dtype=np.float64)[:, None])
        self.rmat = np.asarray(rw, dtype=np.float64)[:, None]
        # Working weights W = 1/rw can be arbitrarily close to zero (rare outcomes, early
        # censoring), which makes H = A + W^-1 badly scaled.  With D = W^(1/2),
        #     H^-1 = D (D A D + I)^-1 D,
        # and the matrix in the middle has unit "error" variance for everybody (individuals
        # of vanishing weight simply decouple).  All solves go through that form.
        self.dsc = 1.0 / np.sqrt(self.rmat[:, 0])
        self.wmode = True
        self._Sw = None

    def _tick(self, name, t0):
        self.timing[name] = self.timing.get(name, 0.0) + time.time() - t0

    # ---- one pass over the GRMs before the first iteration ----
    def _make_base(self):
        '''What depends only on the GRMs: the probes Z, optional Hutchinson++ deflation
        basis U_s, G_i [Z, U_s] for every GRM (one sgemm sweep each; reused by every later
        iteration and by every other trait), the exact tr(G_i G_j) and the diagonals.'''
        t0 = time.time()
        n, T = self.n, self.T
        seed, distribution, r, hutch_key = self._probe_spec
        U_s = None
        if not self.solver.exact:
            max_s = max(0, n - self.n_pad - self.c - 2)
            if self._hutch_pcs_in is not None:
                U_s = _orthonormalize_hutch_pcs(self._hutch_pcs_in, n, max_s)
            elif self._deflate_pcs > 0 and max_s > 0:
                t_pc = time.time()
                U_s = _auto_deflate_pcs(self.grms, min(self._deflate_pcs, max_s), seed=seed)
                self._tick('Hutchinson++ PC deflation', t_pc)
        s = 0 if U_s is None else U_s.shape[1]
        rng = np.random.RandomState(seed)
        if distribution.lower().startswith('g'):
            Z = np.asfortranarray(rng.standard_normal((n * T, r)), dtype=np.float32)
        else:
            Z = np.asfortranarray(rng.randint(0, 2, (n * T, r)) * 2 - 1, dtype=np.float32)
        V = np.empty((n, T * r + s), dtype=np.float32)
        for g in range(T):
            V[:, g * r:(g + 1) * r] = Z[g * n:(g + 1) * n]
        if s > 0:
            V[:, T * r:] = U_s.astype(np.float32)
        GZ = np.empty((self.K, n * T, r), dtype=np.float32)            # block g = G_i Z_g
        GU = np.empty((self.K, n, s), dtype=np.float64) if s > 0 else None
        for i in range(self.K):
            A = self.grms.gemm(i, V)
            for g in range(T):
                GZ[i, g * n:(g + 1) * n] = A[:, g * r:(g + 1) * r]
            if s > 0:
                GU[i] = A[:, T * r:].astype(np.float64)
        self._tick('precompute G*probes', t0)
        t0 = time.time()
        S = self.grms.gram()                                            # tr(G_i G_j), exact (or None if matrix-free)
        if S is None:
            # Matrix-free operator: estimate tr(G_a G_b) from G_a Z . G_b Z for he_init ONLY
            # (never used as a control-variate expectation, so REML gradients stay unbiased).
            S_he = np.zeros((self.K, self.K), dtype=np.float64)
            denom = float(T * r)
            for a in range(self.K):
                ga = GZ[a].astype(np.float64)
                for b_ in range(a + 1):
                    gb = GZ[b_].astype(np.float64)
                    S_he[a, b_] = S_he[b_, a] = float(np.einsum('ij,ij->', ga, gb)) / denom
        else:
            S_he = S
        dG = np.array([self.grms.diag(i) for i in range(self.K)])       # K x n diagonals
        self._tick('tr(G_i G_j) for all pairs', t0)
        return dict(Z=Z, GZ=GZ, U_s=U_s, GU=GU, S=S, S_he=S_he, dG=dG, gq_cache=[])

    def _derive(self):
        '''This model's versions of the shared quantities, and G_i [Q, y].'''
        t0 = time.time()
        n, T, K, c, b = self.n, self.T, self.K, self.c, self._base
        U_base = b.get('U_s')
        GU_base = b.get('GU')
        if self.mask is None:
            self.S, self.dG = b['S'], b['dG']
            self.S_he = b.get('S_he', self.S)
            if U_base is not None and U_base.shape[1] > 0:
                s = U_base.shape[1]
                self.U_s = U_base
                self.GU = GU_base
                self.s_deflate = s
                self.tr_UG_U = np.array([float(np.sum(U_base * GU_base[i])) for i in range(K)],
                                        dtype=np.float64)
                # Project probes Z and products GZ onto P_perp = I - U U' (exact, zero bias)
                Zp = np.empty_like(b['Z'], order='F')
                GZp = np.empty_like(b['GZ'])
                for g in range(T):
                    sg = slice(g * n, (g + 1) * n)
                    Zg64 = b['Z'][sg].astype(np.float64)
                    Cg = U_base.T @ Zg64                                 # s x r
                    Zp[sg] = (Zg64 - U_base @ Cg).astype(np.float32)
                    for i in range(K):
                        GZp[i, sg] = (b['GZ'][i, sg].astype(np.float64) - GU_base[i] @ Cg).astype(np.float32)
                self.Z, self.GZ = Zp, GZp
                U_blk = np.zeros((n * T, s * T), dtype=np.float32, order='F')
                U32 = U_base.astype(np.float32)
                for g in range(T):
                    U_blk[g * n:(g + 1) * n, g * s:(g + 1) * s] = U32
                self.U_blk = U_blk
            else:
                self.Z, self.GZ = b['Z'], b['GZ']
                self.U_s = self.GU = self.U_blk = self.tr_UG_U = None
                self.s_deflate = 0
        else:
            # masked individuals: with W = diag(mask) the model needs W G_i W Z, the Gram
            # matrix of the sub-GRMs and their diagonals.  All follow from the stored
            # full-sample quantities and the few columns of each GRM that belong to the
            # masked individuals:  G (W Z) = G Z - G[:, miss] Z[miss], and
            # sum_{obs,obs} = sum_{all,all} - 2 sum_{all,miss} + sum_{miss,miss}.
            miss = np.nonzero(~self.mask)[0]
            mk = self.mask.astype(np.float32)[:, None]
            Z_m = np.asfortranarray(b['Z'] * mk)
            GZ_m = b['GZ'].copy()
            has_u = U_base is not None and U_base.shape[1] > 0
            GU_w = GU_base.copy() if has_u else None
            if b['S'] is None:
                # Matrix-free operator: subtract G_i ((I - W) [Z, U]) directly via gemm.
                Z_miss = np.asfortranarray(b['Z'] * (1.0 - mk))
                if has_u:
                    U_miss = np.asfortranarray(U_base * (~self.mask)[:, None], dtype=np.float32)
                    V_miss = np.asfortranarray(np.hstack([Z_miss, U_miss]), dtype=np.float32)
                    for i in range(K):
                        Am = self.grms.gemm(i, V_miss)
                        GZ_m[i] -= Am[:, :self.r]
                        GU_w[i] -= Am[:, self.r:].astype(np.float64)
                else:
                    for i in range(K):
                        GZ_m[i] -= self.grms.gemm(i, Z_miss)
                GZ_m *= mk[None]
                self.S = None
                S_he = np.zeros((K, K), dtype=np.float64)
                denom = float(T * self.r)
                for a in range(K):
                    ga = GZ_m[a].astype(np.float64)
                    for b_ in range(a + 1):
                        gb = GZ_m[b_].astype(np.float64)
                        S_he[a, b_] = S_he[b_, a] = float(np.einsum('ij,ij->', ga, gb)) / denom
                self.S_he = S_he
            else:
                T1, T2 = np.zeros((K, K)), np.zeros((K, K))
                for c0 in range(0, len(miss), 256):
                    idx = miss[c0:c0 + 256]
                    cols = [self.grms.columns(i, idx) for i in range(K)]
                    Zm = np.ascontiguousarray(b['Z'][idx])
                    Um = np.ascontiguousarray(U_base[idx], dtype=np.float64) if has_u else None
                    for i in range(K):
                        GZ_m[i] -= cols[i] @ Zm
                        if has_u:
                            GU_w[i] -= cols[i].astype(np.float64) @ Um
                        for j in range(i + 1):
                            T1[i, j] += np.einsum('ij,ij->', cols[i], cols[j], dtype=np.float64)
                            T2[i, j] += np.einsum('ij,ij->', cols[i][miss], cols[j][miss], dtype=np.float64)
                GZ_m *= mk[None]
                T1, T2 = [M + M.T - np.diag(np.diag(M)) for M in (T1, T2)]
                self.S = b['S'] - 2.0 * T1 + T2
                self.S_he = self.S
            self.dG = b['dG'] * self.mask[None, :]
            if has_u:
                GU_w *= self.mask[None, :, None]
                U_w = U_base * self.mask[:, None]
                # Q of the independent columns only: Q[:, keep] of a rank-deficient
                # factorization need not span col(U_w), and then GU_w[:, keep] R^-1 is not G Q.
                Qm, Rm, keep = linalg.orthonormal_basis(U_w, 1e-10)
                if keep.any():
                    Qm = np.ascontiguousarray(Qm, dtype=np.float64)
                    Rinv = np.linalg.inv(Rm)
                    GU_m = np.empty((K, n, Qm.shape[1]), dtype=np.float64)
                    for i in range(K):
                        GU_m[i] = GU_w[i][:, keep] @ Rinv
                    Zm64 = Z_m.astype(np.float64)
                    Cm = Qm.T @ Zm64
                    self.Z = np.asfortranarray((Zm64 - Qm @ Cm).astype(np.float32))
                    for i in range(K):
                        GZ_m[i] = (GZ_m[i].astype(np.float64) - GU_m[i] @ Cm).astype(np.float32)
                    self.GZ = GZ_m
                    self.U_s = Qm
                    self.GU = GU_m
                    self.s_deflate = Qm.shape[1]
                    self.U_blk = np.asfortranarray(Qm, dtype=np.float32)
                    self.tr_UG_U = np.array([float(np.sum(Qm * GU_m[i])) for i in range(K)],
                                            dtype=np.float64)
                else:
                    self.Z, self.GZ = Z_m, GZ_m
                    self.U_s = self.GU = self.U_blk = self.tr_UG_U = None
                    self.s_deflate = 0
            else:
                self.Z, self.GZ = Z_m, GZ_m
                self.U_s = self.GU = self.U_blk = self.tr_UG_U = None
                self.s_deflate = 0
        Ymat = self.y.reshape(T, n).T                                    # n x T
        cache = b.setdefault('gq_cache', [])
        cached_GQ = None
        for cQ, cmask, cGQ in cache:
            same_mask = (self.mask is None and cmask is None) or (
                self.mask is not None and cmask is not None and np.array_equal(self.mask, cmask))
            if same_mask and cQ.shape == self.Q.shape and np.array_equal(cQ, self.Q):
                cached_GQ = cGQ
                break
        self.gq_cache_hit = cached_GQ is not None
        if cached_GQ is not None:
            self.GQ = list(cached_GQ)
            self.Gy = []
            for i in range(K):
                A = self.grms.symv(i, Ymat) if T <= 2 else \
                    self.grms.gemm(i, Ymat.astype(np.float32)).astype(np.float64)
                if self.mask is not None:
                    A *= self.mask[:, None]
                self.Gy.append(A)
        else:
            V = np.hstack([self.Q, Ymat])                                # n x (c + T)
            self.GQ, self.Gy = [], []
            for i in range(K):           # (used only by the Haseman-Elston start: single precision)
                A = self.grms.symv(i, V) if V.shape[1] <= 2 else \
                    self.grms.gemm(i, V.astype(np.float32)).astype(np.float64)
                if self.mask is not None:
                    A *= self.mask[:, None]
                self.GQ.append(A[:, :c])
                self.Gy.append(A[:, c:])
            if len(cache) >= 4:
                cache.pop(0)
            cache.append((self.Q.copy(), None if self.mask is None else self.mask.copy(), list(self.GQ)))
        self._tick('G_i * [X, y]' + ('' if self.mask is None else ', masking'), t0)

    def he_init(self):
        '''Haseman-Elston (MINQUE(0)-type) regression on covariate-adjusted phenotypes,
        used as the starting point:  sum_j tr(M G_i M G_j) theta_j = y'M G_i M y  with
        M = I - QQ'.  The traces are exact: tr(G_i G_j) from the one-sweep Gram kernel and
        the projection corrections from the products G_i Q computed in the same pass as
        the probe products.'''
        n, T, K, Q, c = self.n, self.T, self.K, self.Q, self.c
        Y = self.y.reshape(T, n).T
        QtY = Q.T @ Y
        Yt = Y - Q @ QtY                                                 # M y, n x T
        theta = np.zeros(self.n_params)
        nv = self.n_vcs
        S_he = self.S if self.S is not None else self.S_he
        for l, (g, k) in enumerate(self.blocks):
            Tm, rhs = he_equations(S_he, self.dG, self.GQ, Q, Y, self.Gy, g, k, self.rmat[:, l])
            try:
                theta[l * nv:(l + 1) * nv] = np.linalg.solve(Tm, rhs)
            except np.linalg.LinAlgError:
                theta[l * nv:(l + 1) * nv] = np.nan
        self.theta_he = theta.copy()
        self.he_fallback = False
        # make it a valid starting point: positive variances, bounded correlations
        for g in range(T):
            l = self.var_index[g]
            v = theta[l * nv:(l + 1) * nv]
            tot = max(float(Yt[:, g] @ Yt[:, g]) / n, 1e-6)
            if not np.all(np.isfinite(v)):
                v[:] = tot / nv
            elif v[-1] < 0.1 * tot:
                # The moment estimate leaves (almost) no residual variance.  That is where
                # Haseman-Elston regression ends up when it is unreliable (population
                # structure, few effective markers), and it is the worst place to start
                # from: H is nearly singular there and the quadratic model of the likelihood
                # is poor, so the first steps are rejected or tiny.  Keep its split between
                # the genetic components and start from an even genetic / residual split.
                gen = np.maximum(v[:-1], 0.0)
                v[:-1] = 0.5 * tot * (gen / gen.sum() if gen.sum() > 0 else 1.0 / (nv - 1))
                v[-1] = 0.5 * tot
                self.he_fallback = True
            v[:] = np.maximum(v, 0.02 * tot / nv)
            v[-1] = max(v[-1], 0.05 * tot)
        for l, (g, k) in enumerate(self.blocks):
            if g == k:
                continue
            lim = 0.9 * np.sqrt(theta[self.var_index[g] * nv:(self.var_index[g] + 1) * nv] *
                                theta[self.var_index[k] * nv:(self.var_index[k] + 1) * nv])
            v = theta[l * nv:(l + 1) * nv]
            v[~np.isfinite(v)] = 0.0
            v[:] = np.clip(v, -lim, lim)
        return theta

    # ---- everything needed at one parameter value ----
    def evaluate(self, theta):
        '''Returns a dict with the REML gradient at theta (and the pieces the AI matrix and
        the outputs need), or None if H(theta) is not positive definite.'''
        n, T, K, r = self.n, self.T, self.K, self.r
        sv = self.solver
        t0 = time.time()
        if not sv.factor(theta):
            self._tick('form H / factorise', t0)
            return None
        self._tick('form H / factorise', t0)
        t0 = time.time()
        c_tot = self.X.shape[1]
        try:
            if sv.exact:
                S = sv.solve(np.hstack([self.X, self.y])).astype(np.float64)
                SU = SZ = None
            else:
                sT = self.s_deflate * T
                if sT > 0:
                    B = np.asfortranarray(np.hstack([self.X, self.y, self.U_blk, self.Z]), dtype=np.float32)
                else:
                    B = np.asfortranarray(np.hstack([self.X, self.y, self.Z]), dtype=np.float32)
                tol = np.full(B.shape[1], sv.tol)
                X0 = self._warm
                Sall = sv.solve(B, X0=X0, tol=tol)
                self._new_warm = Sall
                S = Sall[:, :c_tot + 1].astype(np.float64)
                if sT > 0:
                    SU = Sall[:, c_tot + 1:c_tot + 1 + sT]
                    SZ = Sall[:, c_tot + 1 + sT:]
                else:
                    SU = None
                    SZ = Sall[:, c_tot + 1:]
        except NotPD:
            self._tick('solve H^-1 [X, y, probes]', t0)
            return None
        self._tick('solve H^-1 [X, y, probes]', t0)
        SX, Sy = S[:, :c_tot], S[:, c_tot]
        W = self.X.T @ SX
        W = 0.5 * (W + W.T)
        try:
            Wc = np.linalg.cholesky(W)
        except np.linalg.LinAlgError:
            return None
        Winv = np.linalg.inv(W)
        yv = self.y[:, 0]
        Py = Sy - SX @ (Winv @ (SX.T @ yv))
        # products of every GRM with the trait blocks of Py (one streaming pass per GRM)
        t0 = time.time()
        Pyb = Py.reshape(T, n).T                                         # n x T
        if sv.exact:
            V = np.hstack([Pyb] + [SX[g * n:(g + 1) * n] for g in range(T)])
            GP, GSX = [], []
            for i in range(K):
                A = self.grms.symv(i, V) if V.shape[1] <= 32 else \
                    self.grms.gemm(i, V.astype(np.float32)).astype(np.float64)
                GP.append(A[:, :T])
                GSX.append([A[:, T + g * c_tot:T + (g + 1) * c_tot] for g in range(T)])
        else:
            GP = [self.grms.symv(i, Pyb) for i in range(K)]
        if self.mask is not None:
            for A in GP:
                A *= self.mask[:, None]
        self._tick('G_i * Py pass', t0)
        t0 = time.time()
        nv = self.n_vcs
        q = np.zeros(self.n_params)
        tr = np.zeros(self.n_params)
        s_def = self.s_deflate
        if not sv.exact:
            PZ = SZ.astype(np.float64) - SX @ (Winv @ (SX.T @ self.Z.astype(np.float64)))
            PU = (SU.astype(np.float64) - SX @ (Winv @ (SX.T @ self.U_blk.astype(np.float64)))) if s_def > 0 else None
            tr_exact = np.zeros(self.n_params)
            wmode = self.wmode
            HZ = self.HZ(theta) if self.control_variates and not wmode else None
            HU = self.HU(theta).astype(np.float64) if (self.control_variates and not wmode and s_def > 0) else None
            if wmode and self.control_variates:
                # weighted model: controls built with W = D^2 in place of the identity,
                # z'W dH z (mean tr(W dH)) and z'A W dH z (mean tr(A W dH), from the
                # weighted one-sweep Gram tr(G_a W G_b)); A = sum_i tau_i G_i
                wv = self.dsc ** 2
                if self._Sw is None:
                    self._Sw = self.grms.gram(wv)
                WZ = wv[:, None].astype(np.float32) * self.Z
                AZ = np.zeros(self.Z.shape, dtype=np.float32)
                for i in range(K):
                    AZ += np.float32(theta[i]) * self.GZ[i]
                AZ *= wv[:, None].astype(np.float32)                   # W A z
                if s_def > 0:
                    WU = wv[:, None] * self.U_s
                    AU_w = np.zeros_like(self.U_s)
                    for i in range(K):
                        AU_w += theta[i] * self.GU[i]
                    AU_w *= wv[:, None]
            samples = np.zeros((self.n_params, r))       # z_k' P dH z_k per probe
            ctrl0 = np.zeros((self.n_params, r))         # z_k' dH z_k        (mean known)
            ctrl1 = np.zeros((self.n_params, r))         # z_k' H dH z_k      (mean known)
            mu0 = np.zeros(self.n_params)
            mu1 = np.zeros(self.n_params)
        off = self.offdiag
        if off and sv.exact:                             # diag(P), for tr(P diag(G_i))
            dP = np.diag(sv.H).astype(np.float64) - np.einsum('ia,ab,ib->i', SX, Winv, SX)
        for l, (g, k) in enumerate(self.blocks):
            f = 1.0 if g == k else 2.0
            sg, sk = slice(g * n, (g + 1) * n), slice(k * n, (k + 1) * n)
            cg, ck = slice(g * s_def, (g + 1) * s_def), slice(k * s_def, (k + 1) * s_def)
            for i in range(K + 1):
                if i < K:
                    q[l * nv + i] = f * (Pyb[:, g] @ GP[i][:, k])
                    if off:
                        q[l * nv + i] -= Pyb[:, 0] @ (self.dG[i] * Pyb[:, 0])
                else:
                    q[l * nv + i] = f * (Pyb[:, g] @ (self.rmat[:, l] * Pyb[:, k]))
                if sv.exact:
                    # tr(P dH) = tr(H^-1 dH) - tr(W^-1 SX' dH SX)
                    if i < K:
                        Mx = SX[sg].T @ GSX[i][k]
                    else:
                        Mx = SX[sg].T @ (self.rmat[:, l][:, None] * SX[sk])
                    corr = np.sum(Winv * (Mx + Mx.T)) if g != k else np.sum(Winv * Mx)
                    tr[l * nv + i] = sv.tr_inv(l, i) - corr
                    if off and i < K:
                        tr[l * nv + i] -= self.dG[i] @ dP
                else:
                    if i < K:
                        a_k, a_g = self.GZ[i, sk], self.GZ[i, sg]
                        if off:
                            a_k = a_k - self.dG[i][:, None].astype(np.float32) * self.Z
                    else:
                        a_k = self.rmat[:, l][:, None] * self.Z[sk]
                        a_g = self.rmat[:, l][:, None] * self.Z[sg]
                    p = l * nv + i
                    if s_def > 0:
                        if i < K:
                            au = self.GU[i] - self.dG[i][:, None] * self.U_s if off else self.GU[i]
                        else:
                            au = self.rmat[:, l][:, None] * self.U_s
                        tr_ex = float(np.sum(PU[sg, ck] * au))
                        if g != k:
                            tr_ex += float(np.sum(PU[sk, cg] * au))
                        tr_exact[p] = tr_ex
                    samples[p] = _coldot(PZ[sg], a_k)
                    if g != k:
                        samples[p] += _coldot(PZ[sk], a_g)
                    if self.control_variates and wmode:
                        ctrl0[p] = _coldot(WZ, a_k)
                        # the second control needs the weighted Gram tr(G_a W G_b), which a
                        # BedGRM does not provide (gram() is None): the genetic traces then
                        # keep only the first (ctrl1 stays zero, so the regression drops it)
                        if i >= K or self._Sw is not None:
                            ctrl1[p] = _coldot(AZ, a_k)
                        if i < K and off:
                            mu0[p] = 0.0
                            if self._Sw is not None:
                                mu1[p] = theta[:K] @ (self._Sw[:, i] - (self.dG * wv) @ self.dG[i])
                        elif i < K:
                            mu0[p] = wv @ self.dG[i]
                            if self._Sw is not None:
                                mu1[p] = theta[:K] @ self._Sw[:, i]
                        else:
                            mu0[p] = n
                            mu1[p] = theta[:K] @ self.dG.sum(axis=1)
                        if s_def > 0:
                            mu0[p] -= float(np.sum(WU * au))
                            mu1[p] -= float(np.sum(AU_w * au))
                    elif self.control_variates:
                        ctrl0[p] = _coldot(self.Z[sg], a_k) * f
                        # exact expectations on P_perp: tr(P_perp dH) and tr(P_perp H dH)
                        th = theta[l * nv:(l + 1) * nv]
                        rl = self.rmat[:, l]
                        if i < K:
                            if g == k:
                                m0 = float(self.dG[i].sum())
                                if s_def > 0:
                                    m0 -= float(np.sum(self.U_s * au))
                                mu0[p] = m0
                            else:
                                mu0[p] = 0.0
                            if self.S is not None:
                                ctrl1[p] = _coldot(HZ[sg], a_k)
                                if g != k:
                                    ctrl1[p] += _coldot(HZ[sk], a_g)
                                m1 = f * (th[:K] @ self.S[:, i] + th[K] * (self.dG[i] @ rl))
                                if s_def > 0:
                                    m1 -= float(np.sum(HU[sg, ck] * au))
                                    if g != k:
                                        m1 -= float(np.sum(HU[sk, cg] * au))
                                mu1[p] = m1
                            elif g == k:
                                # Exact linear control variate on P_perp when S is unavailable (BedGRM)
                                if K > 1:
                                    ctrl1[p] = _coldot(self.Z[sg], HZ[sg])
                                    if s_def > 0:
                                        tr_r_u = float(np.sum((rl[:, None] * self.U_s) * self.U_s))
                                        mu1[p] = float(th[:K] @ (self.dG.sum(axis=1) - self.tr_UG_U)
                                                       + th[K] * (rl.sum() - tr_r_u))
                                    else:
                                        mu1[p] = float(th[:K] @ self.dG.sum(axis=1) + th[K] * rl.sum())
                                elif s_def > 0:
                                    ctrl1[p] = _coldot(self.Z[sg], rl[:, None] * self.Z[sg])
                                    mu1[p] = float(rl.sum() - np.sum((rl[:, None] * self.U_s) * self.U_s))
                        else:
                            ctrl1[p] = _coldot(HZ[sg], a_k)
                            if g != k:
                                ctrl1[p] += _coldot(HZ[sk], a_g)
                            if g == k:
                                m0 = float(rl.sum())
                                if s_def > 0:
                                    m0 -= float(np.sum(self.U_s * au))
                                mu0[p] = m0
                            else:
                                mu0[p] = 0.0
                            m1 = f * (th[:K] @ (self.dG @ rl) + th[K] * (rl @ rl))
                            if s_def > 0:
                                m1 -= float(np.sum(HU[sg, ck] * au))
                                if g != k:
                                    m1 -= float(np.sum(HU[sk, cg] * au))
                            mu1[p] = m1
        if not sv.exact:
            tr_bulk = samples.mean(axis=1)
            self.trace_plain = (tr_exact + tr_bulk).copy()
            mc_sd = samples.std(axis=1, ddof=1) / np.sqrt(r)     # Monte-Carlo SD of each trace
            # per-probe errors of every trace: all traces share the probes, so their
            # Monte-Carlo errors are correlated (rows become control-variate residuals below)
            resid = samples - samples.mean(axis=1, keepdims=True)
            if self.control_variates:
                # Regression-adjusted Monte Carlo.  For every probe we also know two
                # statistics whose expectations are known EXACTLY and which are strongly
                # correlated with the unknown one, because P is close to a low-degree
                # polynomial in H:  z'dH z (expectation tr P_perp dH) and z'H dH z (expectation
                # tr(P_perp H dH)).  Subtract their fitted errors.
                for p in range(self.n_params):
                    Cc = np.column_stack([ctrl0[p] - ctrl0[p].mean(), ctrl1[p] - ctrl1[p].mean()])
                    keepc = Cc.std(axis=0) > 1e-12 * (np.abs(Cc).max() + 1e-300)
                    if not keepc.any():
                        continue
                    Cc = Cc[:, keepc]
                    yc = samples[p] - samples[p].mean()
                    beta = np.linalg.lstsq(Cc, yc, rcond=None)[0]
                    err = np.array([ctrl0[p].mean() - mu0[p], ctrl1[p].mean() - mu1[p]])[keepc]
                    tr_bulk[p] -= beta @ err
                    resid[p] = yc - Cc @ beta
                    mc_sd[p] = resid[p].std(ddof=1 + Cc.shape[1]) / np.sqrt(r)
            # covariance of the Monte-Carlo errors: the probe correlation of the residuals,
            # scaled to each trace's own Monte-Carlo SD
            rn = np.sqrt(np.einsum('ij,ij->i', resid, resid))
            with np.errstate(divide='ignore', invalid='ignore'):
                corr = (resid @ resid.T) / np.outer(rn, rn)
            corr[~np.isfinite(corr)] = 0.0
            np.fill_diagonal(corr, 1.0)
            mc_cov = corr * np.outer(mc_sd, mc_sd)
            jac = None                       # d tr / d tr_bulk of the rescaling below
            # sum_p theta_p tr(P dH_p) = tr(P H) = nT - rank(X) exactly: remove that component
            # of the Monte-Carlo error as well (keeping exact low-rank trace untouched)
            if not wmode:
                if s_def > 0:
                    rem_dof = self.dof - float(theta @ tr_exact)
                    bulk_dot = float(theta @ tr_bulk)
                    if rem_dof > 0 and bulk_dot > 0:
                        tr = tr_exact + tr_bulk * (rem_dof / bulk_dot)
                        sc_, a_ = rem_dof / bulk_dot, tr_bulk
                    else:
                        tr = (tr_exact + tr_bulk) * (self.dof / float(theta @ (tr_exact + tr_bulk)))
                        sc_, a_ = self.dof / float(theta @ (tr_exact + tr_bulk)), tr_exact + tr_bulk
                else:
                    tr = tr_bulk * (self.dof / float(theta @ tr_bulk))
                    sc_, a_ = self.dof / float(theta @ tr_bulk), tr_bulk
                # tr = sc_ a_ with sc_ = const / theta'a_: the Jacobian projects the
                # Monte-Carlo error onto theta' d tr = 0
                jac = sc_ * (np.eye(len(a_)) - np.outer(a_, theta) / float(theta @ a_))
                mc_cov = jac @ mc_cov @ jac.T
            else:
                tr = tr_exact + tr_bulk
        self._tick('traces / gradient', t0)
        ev = dict(theta=theta.copy(), grad=0.5 * (q - tr), q=q, tr=tr, Py=Py, Pyb=Pyb, GP=GP, SX=SX,
                  Winv=Winv, W=W, ypy=float(yv @ Py))
        if not sv.exact:
            # Monte-Carlo covariance of the gradient 0.5 (q - tr), after the dof rescaling;
            # grad_mc_sd is its diagonal
            ev['grad_mc_cov'] = 0.25 * mc_cov
            ev['grad_mc_sd'] = np.sqrt(np.maximum(np.diag(ev['grad_mc_cov']), 0.0))
        if sv.logdet is not None:
            ev['logdet_H'] = sv.logdet
            ev['logdet_W'] = 2.0 * np.sum(np.log(np.diag(Wc)))
        return ev

    def AZ(self, theta):
        '''(genetic part of H(theta)) Z from the stored products G_i Z: no pass over any
        matrix.'''
        n, K, nv = self.n, self.K, self.n_vcs
        out = np.zeros(self.Z.shape, dtype=np.float32)
        for l, (g, k) in enumerate(self.blocks):
            th = theta[l * nv:(l + 1) * nv]
            for a, b in ((g, k),) if g == k else ((g, k), (k, g)):
                sa, sb = slice(a * n, (a + 1) * n), slice(b * n, (b + 1) * n)
                for i in range(K):
                    if th[i] != 0:
                        out[sa] += np.float32(th[i]) * self.GZ[i, sb]
        return out

    def HZ(self, theta):
        '''H(theta) Z, likewise.'''
        n, K, nv = self.n, self.K, self.n_vcs
        out = self.AZ(theta)
        for l, (g, k) in enumerate(self.blocks):
            e = theta[l * nv + K]
            for a, b in ((g, k),) if g == k else ((g, k), (k, g)):
                out[a * n:(a + 1) * n] += (e * self.rmat[:, l]).astype(np.float32)[:, None] * self.Z[b * n:(b + 1) * n]
        return out

    def AU(self, theta):
        '''(genetic part of H(theta)) U_blk from stored G_i U_s (zero extra GRM passes).'''
        n, K, nv, s = self.n, self.K, self.n_vcs, self.s_deflate
        out = np.zeros(self.U_blk.shape, dtype=np.float32)
        for l, (g, k) in enumerate(self.blocks):
            th = theta[l * nv:(l + 1) * nv]
            for a, b in ((g, k),) if g == k else ((g, k), (k, g)):
                sa = slice(a * n, (a + 1) * n)
                cb = slice(b * s, (b + 1) * s)
                for i in range(K):
                    if th[i] != 0:
                        out[sa, cb] += np.float32(th[i]) * self.GU[i].astype(np.float32)
        return out

    def HU(self, theta):
        '''H(theta) U_blk, likewise.'''
        n, K, nv, s = self.n, self.K, self.n_vcs, self.s_deflate
        out = self.AU(theta)
        U32 = self.U_s.astype(np.float32)
        for l, (g, k) in enumerate(self.blocks):
            e = theta[l * nv + K]
            for a, b in ((g, k),) if g == k else ((g, k), (k, g)):
                out[a * n:(a + 1) * n, b * s:(b + 1) * s] += (e * self.rmat[:, l]).astype(np.float32)[:, None] * U32
        return out

    def accept(self):
        if not self.solver.exact:
            self._warm = self._new_warm

    def average_information(self, ev):
        '''AI_lm = 1/2 (dH_l Py)' P (dH_m Py): one solve with n_params right-hand sides.'''
        t0 = time.time()
        n, T, K = self.n, self.T, self.K
        nv = self.n_vcs
        D = np.zeros((n * T, self.n_params), order='F')
        Pyb = ev['Pyb']
        for l, (g, k) in enumerate(self.blocks):
            sg, sk = slice(g * n, (g + 1) * n), slice(k * n, (k + 1) * n)
            for i in range(K + 1):
                col = l * nv + i
                if i < K:
                    D[sg, col] = ev['GP'][i][:, k]
                    if g != k:
                        D[sk, col] = ev['GP'][i][:, g]
                else:
                    D[sg, col] = self.rmat[:, l] * Pyb[:, k]
                    if g != k:
                        D[sk, col] = self.rmat[:, l] * Pyb[:, g]
        sv = self.solver
        if sv.exact:
            S = sv.solve(D).astype(np.float64)
        else:
            S = sv.solve(D, tol=max(sv.tol, 1e-4)).astype(np.float64)   # curvature only: loose
        PD = S - ev['SX'] @ (ev['Winv'] @ (ev['SX'].T @ D))
        AI = 0.5 * (D.T @ PD)
        self._tick('average information', t0)
        return 0.5 * (AI + AI.T)

    def jacobian_offdiag(self, ev):
        '''For set_data(..., offdiag=True), T = 1: the (K+1) x (K+1) matrix
        J_lm = 1/2 (O_l)' P (F_m), with F_m = dH_m Py (as in the AI matrix) and O_l the same
        with offdiag(G_l) for the GRM components.  Its expectation is minus the derivative
        of the estimating functions, 1/2 tr(P B_l P dH_m); it is not symmetric.'''
        t0 = time.time()
        K = self.K
        Py = ev['Pyb'][:, 0]
        F = np.zeros((self.n, K + 1), order='F')
        for i in range(K):
            F[:, i] = ev['GP'][i][:, 0]
        F[:, K] = self.rmat[:, 0] * Py
        sv = self.solver
        S = (sv.solve(F) if sv.exact else sv.solve(F, tol=max(sv.tol, 1e-4))).astype(np.float64)
        PF = S - ev['SX'] @ (ev['Winv'] @ (ev['SX'].T @ F))
        O = F.copy()
        O[:, :K] -= self.dG.T * Py[:, None]
        self._tick('average information', t0)
        return 0.5 * (O.T @ PF)

    # ---- optimiser: MPH's trust-region logic, with AI in place of the Fisher matrix ----
    def fit(self, theta0, max_iter=20, tol=0.01, verbose=True, eval_at_estimate=False):
        '''Trust-region AI-REML from theta0; returns the estimates.  The last step (the one
        that meets the convergence rule, or that of iteration max_iter) is taken without
        evaluating the model at its end point, as MPH does, so self.AI and self.ev (P y, the
        fixed effects, the Monte-Carlo SD of the traces) belong to the last evaluated
        iterate.  eval_at_estimate=True evaluates them once more at the returned estimates
        (see evaluate_at), and then the log-likelihood too; the program leaves it off.'''
        log = self.log
        eta1, eta2, alpha1, alpha2 = 1e-4, 0.99, 0.25, 3.0
        delta = 1e10
        theta = np.array(theta0, dtype=np.float64)
        ev = self.evaluate(theta)
        if ev is None:
            raise ValueError('H is not positive definite at the initial variance components.')
        self.accept()
        history = []
        grad_first = None
        converged = False
        for it in range(1, max_iter + 1):
            log('\nStarted REML iteration %d' % it)
            AI = self.average_information(ev)
            try:
                np.linalg.cholesky(AI)
            except np.linalg.LinAlgError:
                raise ValueError('Average information matrix is not positive definite.')
            grad = ev['grad']
            if it == 2:
                grad_first = grad
            log('Gradient norm = %g' % np.linalg.norm(grad))
            logLL = self.loglik(ev)
            if logLL is not None:
                log('logLL = %.4f' % logLL)
            n_reject, stalled = 0, False
            while True:
                log('Try a trust-region step with radius %g' % delta)
                step, dpred, tau_nr = dogleg(grad, AI, delta)
                # a residual variance may lose at most 90% of its value in one step: beyond
                # that H is (nearly) singular and the trial would only cost a factorisation
                cut = 1.0
                for j in self.resid_index:
                    if step[j] < 0 and theta[j] > 0 and theta[j] + step[j] < 0.1 * theta[j]:
                        cut = min(cut, 0.9 * theta[j] / -step[j])
                if cut < 1.0:
                    step = cut * step
                    dpred = float(grad @ step - 0.5 * step @ AI @ step)
                    tau_nr = min(tau_nr, 0.0)
                    log('Step shortened to keep the residual variance positive (factor %.3f).' % cut)
                log('Predicted delta logLL = %g  (Newton fraction %.3f)' % (dpred, tau_nr))
                theta_new = theta + step
                if (dpred < tol and tau_nr >= 0.995) or it == max_iter:
                    converged = dpred < tol
                    break
                if dpred <= 0.0 or delta <= 0.0 or n_reject >= 50:
                    # every trial was rejected and the radius has collapsed (nearly collinear
                    # components): no step can pass the tests, so stop rather than spin
                    log('Warning: the trust-region radius collapsed after %d rejected steps; '
                        'stopping at the last accepted iterate.' % n_reject)
                    stalled = True
                    break
                ev_new = self.evaluate(theta_new)
                if ev_new is None:
                    log('H is not positive definite given the step.')
                    rho = -1.0
                else:
                    ll_new = self.loglik(ev_new)
                    if logLL is not None and ll_new is not None:
                        # the log-likelihood itself is known at both points (H was
                        # factorised): the trust-region ratio is actual / predicted increase
                        rho = (ll_new - logLL) / dpred
                    else:
                        rho = 0.5 * (grad + ev_new['grad']) @ step / dpred
                        if np.linalg.norm(ev_new['grad']) > 2.0 * np.linalg.norm(grad):
                            log('Gradient norm becomes too large given the step.')
                            rho = -1.0
                scaled = np.linalg.norm(np.diag(AI) * step)
                if rho < eta1:
                    delta = alpha1 * scaled
                elif rho >= eta2:
                    delta = max(delta, alpha2 * scaled)
                if rho > eta1:
                    log('Accept the step (actual/predicted delta logLL = %.3f).' % rho)
                    break
                log('Reject the step; reduced trust-region radius.')
                n_reject += 1
            history.append(dict(iter=it, logLL=logLL, dLLpred=dpred, dogleg_Newton=tau_nr,
                                grad_norm=float(np.linalg.norm(grad))))
            if stalled:
                break
            theta_prev, theta = theta, theta_new
            if (dpred < tol and tau_nr >= 0.995) or it == max_iter:
                break
            ev = ev_new
            self.accept()
        if stalled:
            log('\nWarning: not converged (trust-region radius collapsed at iteration %d).' % it)
        elif not converged:
            log('\nWarning: not converged after %d iterations.' % max_iter)
        self.theta, self.AI, self.ev, self.history, self.converged = theta, AI, ev, history, converged
        self.se_at = 'last evaluated iterate'
        self.logL_at_estimates = self.history_at_estimates = None
        self._set_mc_rel()
        if eval_at_estimate:
            self.evaluate_at(theta)
        return theta

    def _set_mc_rel(self):
        # Monte-Carlo error of the estimates implied by the trace estimates, relative to the
        # sampling standard errors (None for the exact solvers)
        self.mc_rel = None
        if 'grad_mc_sd' in self.ev:
            cov = np.linalg.inv(self.AI)
            mc_cov = cov @ self.ev['grad_mc_cov'] @ cov
            self.mc_rel = np.sqrt(np.diag(mc_cov) / np.diag(cov))

    def evaluate_at(self, theta, compute_loglik=True):
        '''One more evaluation of the model, and of AI, at theta (the returned estimates),
        so that the sampling covariance inv(AI), the Monte-Carlo SD of the stochastic traces,
        P y and the fixed effects all belong to them.  The probes are the model's own (the
        same as in every iteration), so no new Monte-Carlo noise enters.  Its cost is
        timed as one entry, 'evaluation at the estimates'.  If H or AI is not positive
        definite at theta (possible in principle: the last step was never checked), the
        last evaluated iterate is kept, with a warning.  Also sets logL_at_estimates, the
        REML log-likelihood there (None if log|H| is not available), and
        history_at_estimates, the entry for it.  When compute_loglik is True and the model is
        unweighted, the 'chol' preconditioner is factorized at theta if its current factor was
        built at a different parameter value (giving exact log|H|); when the factor is already
        valid at theta (or in weighted models / compute_loglik=False), it is reused without
        forcing a refactorization.  Returns whether it was replaced.'''
        t0 = time.time()
        steps = dict(self.timing)
        sv = self.solver
        if getattr(sv, 'kind', None) == 'chol':
            already_valid = (getattr(sv, '_theta_factored', None) is not None
                             and np.array_equal(theta, sv._theta_factored))
            if compute_loglik and not self.wmode and not already_valid:
                sv.refactor = True        # a fresh Cholesky factor also gives log|H| (the log-likelihood)
        ev = self.evaluate(theta)
        AI = None
        if ev is not None:
            AI = self.average_information(ev)
            try:
                np.linalg.cholesky(AI)
            except np.linalg.LinAlgError:
                AI = None
        self.timing = steps                      # the iterations' own steps stay as they were
        self._tick('evaluation at the estimates', t0)
        if AI is None:
            self.log('Warning: H or the average information is not positive definite at the '
                     'estimates; standard errors are those of the last evaluated iterate.')
            return False
        self.ev, self.AI = ev, AI
        self.se_at = 'estimates'
        self._set_mc_rel()
        # the log-likelihood at the estimates (None where log|H| is not available: the pcg
        # solver with the Jacobi preconditioner never factorizes H and does not estimate the
        # log-determinant; nor does any solver with weights), as a last history entry
        self.logL_at_estimates = self.loglik(ev)
        self.history_at_estimates = dict(iter=len(self.history), logLL=self.logL_at_estimates,
                                         dLLpred=None, dogleg_Newton=None,
                                         grad_norm=float(np.linalg.norm(ev['grad'])), at_estimates=True)
        return True

    def loglik(self, ev):
        '''REML log-likelihood relative to the null model (as MPH); needs log|H|, which is
        available whenever H was factorised at this parameter value.'''
        if 'logdet_H' not in ev:
            return None
        return 0.5 * (self.null_ldet_r - ev['logdet_H']) + 0.5 * (self.null_ldet_xrx - ev['logdet_W']) + \
            0.5 * (self.dof - ev['ypy'])
