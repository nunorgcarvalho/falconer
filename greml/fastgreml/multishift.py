"""Exact Deflated Multi-Shift CG / Lanczos REML for single-component (K = 1) multi-trait
linear mixed models.

For T >= 1 traits Y = [y_1, ..., y_T] sharing one symmetric GRM operator G (packed GRMSet
or matrix-free BedGRM) and orthonormal covariate basis Q:

    y_t = X b_t + g_t + e_t,   cov(y_t) = H_t = vg_t * G + ve_t * I = vg_t * (G + lam_t I)

1. Spectral deflation (exact block-Schur + Woodbury):
   Given an orthonormal basis U_s (n x s) for the top s PCs (user-supplied or computed via
   randomized subspace iteration), decompose G in U_s (+) U_s^perp:
       C = U_s' G U_s,   E = (I - U_s U_s') G U_s,   G_perp = P_perp G P_perp.
   For ANY shift lam and ANY U_s (exact eigenvectors OR approximate PCs with E != 0),
       (G + lam I)^-1 b = U_s alpha + (M_lam b_perp - W_lam alpha),
       M_lam = (G_perp + lam I)^-1,  W_lam = M_lam E,  S_lam = (C + lam I_s) - E' W_lam,
       alpha = S_lam^-1 (U_s' b - E' M_lam b_perp),
   and its negative derivative w.r.t. lam yields (G + lam I)^-2 b identically without any
   additional solves.  Because U_s deflates the top population-structure / relatedness
   eigenvalues, G_perp + lam I is well-conditioned across the bulk spectrum.

2. Krylov shift-invariance:
   A SINGLE batched Lanczos pass on G_perp over [Y_perp, Q_perp, E, Z_perp] builds the
   Krylov tridiagonals T_j for every trait, covariate, Schur residual, and Hutchinson probe
   simultaneously.  Probes use 3-term Lanczos quadrature (O(n r) memory, no O(n m r) basis
   storage) with exact Rao-Blackwellization over both U_s and X plus exact control variates
   (tr(P_perp) = n - s and tr(G_perp) = tr(G) - tr(C)).  All T traits and all trust-region
   AI-REML iterations then run directly on the tiny m x m eigendecompositions of T_j with
   ZERO further matrix-vector products with G (and adaptive Krylov extension if any trait
   visits an extreme shift outside the pre-converged range).
"""
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded

from .reml import dogleg, he_equations


def _matvec_g(grms, V):
    '''Apply G (component 0) to (n, b) float64 matrix V -> (n, b) float64.'''
    V = np.ascontiguousarray(V, dtype=np.float64)
    if V.ndim == 1:
        V = V[:, None]
    if V.shape[1] == 0:
        return np.empty((grms.n, 0), dtype=np.float64)
    if getattr(grms, 'matrix_free', False):
        return np.ascontiguousarray(grms.symv(0, V), dtype=np.float64)
    if V.shape[1] <= 4:
        return np.ascontiguousarray(grms.symv(0, V), dtype=np.float64)
    return np.ascontiguousarray(grms.gemm(0, V.astype(np.float32)), dtype=np.float64)


def _auto_pcs(grms, s, seed=0, n_power=2):
    '''Top-s approximate eigenvectors U_s (n x s, orthonormal) via randomized subspace
    iteration on G (only n_power + 1 batched matvecs).'''
    n = grms.n
    s = int(min(max(s, 0), n - 1))
    if s <= 0:
        return np.zeros((n, 0), dtype=np.float64), 0
    oversamp = min(8, n - s)
    ell = s + oversamp
    rng = np.random.RandomState(seed + 104729)
    Omega = rng.standard_normal((n, ell))
    Q, _ = np.linalg.qr(Omega, mode='reduced')
    n_mv = 0
    for _ in range(n_power):
        Y = _matvec_g(grms, Q)
        n_mv += Q.shape[1]
        Q, _ = np.linalg.qr(Y, mode='reduced')
    GQ = _matvec_g(grms, Q)
    n_mv += Q.shape[1]
    B = 0.5 * (Q.T @ GQ + GQ.T @ Q)
    evals, evecs = np.linalg.eigh(B)
    idx = np.argsort(evals)[::-1][:s]
    U = np.ascontiguousarray(Q @ evecs[:, idx], dtype=np.float64)
    return U, n_mv


def _orthonormalize_pcs(U, n):
    U = np.asarray(U, dtype=np.float64)
    if U.ndim == 1:
        U = U[:, None]
    if U.shape[0] != n:
        raise ValueError('pcs must have %d rows, got %s' % (n, U.shape))
    if U.shape[1] == 0:
        return np.zeros((n, 0), dtype=np.float64)
    Q, R = np.linalg.qr(U, mode='reduced')
    diag = np.abs(np.diag(R))
    if diag.size == 0 or diag.max() == 0:
        return np.zeros((n, 0), dtype=np.float64)
    keep = diag > 1e-12 * diag.max()
    return np.ascontiguousarray(Q[:, keep], dtype=np.float64)


class DeflatedKrylov(object):
    """Single-pass deflated Krylov factorization of G_perp for [Y, Q, E, Z].

    Evaluates (G + lam I)^-1 [y_t, Q], (G + lam I)^-2 [y_t, Q], exact covariate-projected
    traces, and deflated Hutchinson trace estimates for ANY shift lam without extra passes
    over G (extending Krylov bases automatically only if an extreme shift needs it).
    """

    def __init__(self, grms, Y, Q, *, pcs=None, n_pcs='auto', n_probes=100, seed=0,
                 distribution='Rademacher', cg_tol=1e-5, max_krylov=80, lam_min=0.05,
                 control_variates=True, log=print):
        t0 = time.time()
        self.grms = grms
        self.n, self.T = Y.shape
        self.c = Q.shape[1]
        self.Y = np.ascontiguousarray(Y, dtype=np.float64)
        self.Q = np.ascontiguousarray(Q, dtype=np.float64)
        self.r = int(n_probes)
        self.cg_tol = float(cg_tol)
        self.max_krylov = int(min(max_krylov, self.n))
        self.lam_min = float(lam_min)
        self.control_variates = bool(control_variates)
        self.log = log
        self.timing = {}
        self.n_matvec = 0

        # Exact diagonal & trace of G
        t_d = time.time()
        self.dG = np.asarray(grms.diag(0), dtype=np.float64)
        self.trG = float(self.dG.sum())
        self.timing['diag(G)'] = time.time() - t_d

        # 1. Deflation basis U_s (exact block-Schur C, E)
        t_p = time.time()
        if pcs is not None:
            U_raw = pcs[0] if isinstance(pcs, (tuple, list)) else pcs
            U_s = _orthonormalize_pcs(U_raw, self.n)
        else:
            if n_pcs == 'auto':
                s_auto = min(20, max(0, self.n // 20))
            else:
                s_auto = int(n_pcs)
            U_s, mv = _auto_pcs(grms, s_auto, seed=seed)
            self.n_matvec += mv
        self.U_s = U_s
        self.s = U_s.shape[1]
        if self.s > 0:
            GU = _matvec_g(grms, U_s)
            self.n_matvec += self.s
            self.C = 0.5 * (U_s.T @ GU + GU.T @ U_s)
            E_full = GU - U_s @ self.C
            gu_norm = float(np.linalg.norm(GU))
            col_norms = np.linalg.norm(E_full, axis=0)
            if gu_norm > 0 and float(np.linalg.norm(E_full)) > 1e-8 * gu_norm:
                self.E = np.ascontiguousarray(E_full, dtype=np.float64)
                self._e_nz = col_norms > 1e-12 * gu_norm
            else:
                self.E = np.zeros((self.n, self.s), dtype=np.float64)
                self._e_nz = np.zeros(self.s, dtype=bool)
        else:
            self.C = np.zeros((0, 0), dtype=np.float64)
            self.E = np.zeros((self.n, 0), dtype=np.float64)
            self._e_nz = np.zeros(0, dtype=bool)
        self.trG_perp = self.trG - float(np.trace(self.C))
        self.timing['PC deflation'] = time.time() - t_p

        # 2. Deflated projections of Y, Q, E, and Hutchinson probes Z
        self.Y1 = U_s.T @ self.Y if self.s > 0 else np.zeros((0, self.T))
        self.Yp = self.Y - (U_s @ self.Y1 if self.s > 0 else 0.0)
        self.Q1 = U_s.T @ self.Q if self.s > 0 else np.zeros((0, self.c))
        self.Qp = self.Q - (U_s @ self.Q1 if self.s > 0 else 0.0)
        self._e_idx = np.flatnonzero(self._e_nz)
        self.s_e = int(len(self._e_idx))
        self.Ep = self.E[:, self._e_idx] if self.s_e > 0 else np.zeros((self.n, 0))

        rng = np.random.RandomState(seed)
        if distribution.lower().startswith('g'):
            Z = rng.standard_normal((self.n, self.r))
        else:
            Z = (rng.randint(0, 2, (self.n, self.r)) * 2 - 1).astype(np.float64)
        if self.s > 0:
            Z = Z - U_s @ (U_s.T @ Z)
        self.Z_perp_sq = np.einsum('ij,ij->j', Z, Z)              # exact ||z_p,perp||^2, mean = n - s

        # Stored columns: [Yp (T), Qp (c), Ep (s_e)]
        self.n_store = self.T + self.c + self.s_e
        self.n_cols = self.n_store + self.r
        B_init = np.hstack([self.Yp, self.Qp, self.Ep, Z])        # (n, n_cols)
        self._norms = np.linalg.norm(B_init, axis=0)

        # Allocate Krylov state (per-column Lanczos)
        # Store V_store in float64 when <= 512 MB, else float32 to bound peak RAM.
        store_bytes = self.n_store * self.max_krylov * self.n * 8
        self._v_dtype = np.float64 if store_bytes <= (512 << 20) else np.float32
        self._V_store = [None] * self.n_store                     # list of (n, m_j) arrays
        self._v_prev = np.zeros((self.n, self.n_cols), dtype=np.float64)
        self._v_curr = np.zeros((self.n, self.n_cols), dtype=np.float64)
        nz = self._norms > 1e-30
        self._v_curr[:, nz] = B_init[:, nz] / self._norms[nz]
        self._alpha = [[] for _ in range(self.n_cols)]
        self._beta = [[] for _ in range(self.n_cols)]             # beta[k] = ||w_k|| after step k
        self._steps = np.zeros(self.n_cols, dtype=np.int64)
        self._invariant = ~nz                                     # True when Krylov space exhausted
        self._eigs = [None] * self.n_cols                         # cached (evals, evecs) per column

        # Store first matvec G_perp v_0 for he_init (gives G y_t, G Q, and randomized tr(G^2))
        if self.s > 0:
            GU_s = U_s @ self.C + self.E
            self._Gy0 = GU_s @ self.Y1
            self._GQ0 = GU_s @ self.Q1
        else:
            self._Gy0 = np.zeros((self.n, self.T), dtype=np.float64)
            self._GQ0 = np.zeros((self.n, self.c), dtype=np.float64)
        self._trG2_est = None

        self.krylov_steps = 0
        # 3. Run ONE batched Krylov pass across all T traits, Q, E, and r probes!
        t_k = time.time()
        all_cols = np.flatnonzero(~self._invariant)
        self._run_lanczos(all_cols, self.lam_min, self.max_krylov, record_step0=True)
        self.timing['multi-shift Krylov pass'] = time.time() - t_k
        self.timing['setup_total'] = time.time() - t0
        self.krylov_steps = int(self._steps.max()) if self.n_cols else 0

        # Exact probe control variate 1: z_{p,perp}' G_perp z_{p,perp} = ||z_p||^2 * alpha_{p,0}
        self._probe_zGz = np.array([
            (self.Z_perp_sq[p] * self._alpha[self.n_store + p][0])
            if self._steps[self.n_store + p] > 0 else 0.0
            for p in range(self.r)
        ], dtype=np.float64)
        self._shift_cache = {}                                    # lam -> shared (Q, E, probe) state

    def _tridiag_eigs(self, j):
        if self._eigs[j] is not None:
            return self._eigs[j]
        m = int(self._steps[j])
        if m == 0:
            self._eigs[j] = (np.zeros(0), np.zeros((0, 0)))
            return self._eigs[j]
        a = np.asarray(self._alpha[j][:m], dtype=np.float64)
        if m == 1:
            self._eigs[j] = (a.copy(), np.ones((1, 1), dtype=np.float64))
            return self._eigs[j]
        b = np.asarray(self._beta[j][:m - 1], dtype=np.float64)
        ev, vec = eigh_tridiagonal(a, b)
        self._eigs[j] = (ev, vec)
        return ev, vec

    def _col_residual_fast(self, j, lam):
        '''O(m) tridiagonal residual check during Lanczos (avoids repeated eigh_tridiagonal).'''
        m = int(self._steps[j])
        if m == 0 or self._invariant[j]:
            return 0.0
        beta_tail = self._beta[j][m - 1]
        if beta_tail <= 1e-13 * self._norms[j]:
            return 0.0
        if m == 1:
            d0 = self._alpha[j][0] + lam
            if abs(d0) < 1e-30:
                return float('inf')
            return beta_tail / abs(d0)
        ab = np.zeros((3, m), dtype=np.float64)
        ab[1, :] = np.asarray(self._alpha[j][:m], dtype=np.float64) + lam
        b = np.asarray(self._beta[j][:m - 1], dtype=np.float64)
        ab[0, 1:] = b
        ab[2, :-1] = b
        e1 = np.zeros(m, dtype=np.float64)
        e1[0] = 1.0
        try:
            u = solve_banded((1, 1), ab, e1, overwrite_ab=False, overwrite_b=False, check_finite=False)
        except Exception:
            return float('inf')
        res1 = beta_tail * abs(float(u[-1]))
        if j < self.n_store:
            try:
                u2 = solve_banded((1, 1), ab, u, overwrite_ab=True, overwrite_b=False, check_finite=False)
            except Exception:
                return float('inf')
            u_norm = float(np.linalg.norm(u))
            res2 = beta_tail * abs(float(u2[-1])) / max(u_norm, 1e-30)
            return max(res1, res2)
        return res1

    def _col_residual(self, j, lam):
        '''Exact relative residual of (G_perp + lam I) x_m = b_j (and squared solve for stored cols).'''
        m = int(self._steps[j])
        if m == 0 or self._invariant[j]:
            return 0.0
        beta_tail = self._beta[j][m - 1]
        if beta_tail <= 1e-13 * self._norms[j]:
            return 0.0
        ev, vec = self._tridiag_eigs(j)
        denom = ev + lam
        if np.any(np.abs(denom) < 1e-30):
            return float('inf')
        c = vec[0, :]
        d = 1.0 / denom
        u_last = float(vec[-1, :] @ (c * d))
        res1 = beta_tail * abs(u_last)
        if j < self.n_store:
            # Also check residual of (G_perp + lam I)^-2 b_j (used for AI and R^2)
            u2 = vec @ (c * d * d)
            u_norm = float(np.linalg.norm(c * d))
            res2 = beta_tail * abs(float(u2[-1])) / max(u_norm, 1e-30)
            return max(res1, res2)
        return res1

    def _run_lanczos(self, cols, lam_check, target_steps, record_step0=False):
        '''Run batched Lanczos steps on `cols` until every column converges at `lam_check`
        or reaches `target_steps`.'''
        active = list(int(j) for j in cols if not self._invariant[j] and self._steps[j] < target_steps)
        if not active:
            return
        # Ensure storage buffers for active stored columns
        for j in active:
            if j < self.n_store:
                cur = self._V_store[j]
                if cur is None:
                    self._V_store[j] = np.empty((self.n, target_steps), dtype=self._v_dtype)
                elif cur.shape[1] < target_steps:
                    grown = np.empty((self.n, target_steps), dtype=self._v_dtype)
                    grown[:, :cur.shape[1]] = cur
                    self._V_store[j] = grown
        U_s = self.U_s
        while active:
            # All active columns advance by 1 Lanczos step in ONE batched matvec!
            idx = np.array(active, dtype=np.int64)
            V_batch = self._v_curr[:, idx]                        # (n, n_act)
            W_batch = _matvec_g(self.grms, V_batch)
            self.n_matvec += len(active)
            if record_step0:
                # Capture exact G Y, G Q, and randomized tr(G^2) from step 0 with zero extra passes!
                for pos, j in enumerate(active):
                    if j < self.T:
                        self._Gy0[:, j] += W_batch[:, pos] * self._norms[j]
                    elif j < self.T + self.c:
                        self._GQ0[:, j - self.T] += W_batch[:, pos] * self._norms[j]
                # Randomized tr(G_perp^2) from probes: E[||G_perp z_p,perp||^2] = tr(G_perp^2)
                if self.r > 0:
                    p_pos = [pos for pos, j in enumerate(active) if j >= self.n_store]
                    if p_pos:
                        Wp = W_batch[:, p_pos]
                        if self.s > 0:
                            Wp = Wp - U_s @ (U_s.T @ Wp)
                        p_idx = [active[pos] for pos in p_pos]
                        tr_gp2 = float(np.mean(np.einsum('ij,ij->j', Wp, Wp) * (self._norms[p_idx] ** 2)))
                        # tr(G^2) = tr(C^2) + 2 ||E||_F^2 + tr(G_perp^2)
                        self._trG2_est = (float(np.sum(self.C ** 2)) + 2.0 * float(np.sum(self.E ** 2))
                                          + tr_gp2)
                record_step0 = False
            if self.s > 0:
                W_batch = W_batch - U_s @ (U_s.T @ W_batch)
            still_active = []
            for pos, j in enumerate(active):
                k = int(self._steps[j])
                v = V_batch[:, pos]
                w = W_batch[:, pos]
                if j < self.n_store:
                    self._V_store[j][:, k] = v
                a_k = float(v @ w)
                w = w - a_k * v
                if k > 0:
                    w = w - self._beta[j][k - 1] * self._v_prev[:, j]
                # Full CGS2 reorthogonalization for stored columns (guarantees V_j' V_j = I_m)
                if j < self.n_store:
                    Vk = self._V_store[j][:, :k + 1]
                    if self._v_dtype == np.float64:
                        for _ in range(2):
                            w -= Vk @ (Vk.T @ w)
                    else:
                        Vk64 = Vk.astype(np.float64)
                        for _ in range(2):
                            w -= Vk64 @ (Vk64.T @ w)
                    if self.s > 0:
                        w -= U_s @ (U_s.T @ w)
                b_k = float(np.linalg.norm(w))
                self._alpha[j].append(a_k)
                self._beta[j].append(b_k)
                self._steps[j] = k + 1
                self._eigs[j] = None
                if b_k <= 1e-12 * max(self._norms[j], 1.0):
                    self._invariant[j] = True
                    self._v_prev[:, j] = v
                    self._v_curr[:, j] = 0.0
                    continue
                self._v_prev[:, j] = v
                self._v_curr[:, j] = w / b_k
                # Check convergence at lam_check (after at least 2 steps, or every step >= 3)
                if k + 1 >= target_steps:
                    continue
                if k + 1 >= 4 and self._col_residual_fast(j, lam_check) <= self.cg_tol:
                    continue
                still_active.append(j)
            active = still_active
        # Trim stored arrays to actual steps used so far if done (keep capacity only if needed)
        self.krylov_steps = max(self.krylov_steps, int(self._steps.max()) if self.n_cols else 0)

    def _ensure_converged(self, cols, lam, tol_factor=5.0):
        '''If any column in `cols` is not yet converged at shift `lam`, extend its Lanczos
        basis seamlessly from where it stopped.'''
        tol = tol_factor * self.cg_tol
        need = [int(j) for j in cols if not self._invariant[j]
                and self._steps[j] < self.n and self._col_residual(j, lam) > tol]
        if not need:
            return
        t0 = time.time()
        cap = min(self.n, max(self.max_krylov, int(self._steps[need].max()) + 40))
        self._run_lanczos(need, lam, cap, record_step0=False)
        self._shift_cache.clear()
        self.timing['adaptive Krylov extension'] = self.timing.get('adaptive Krylov extension', 0.0) + (
            time.time() - t0)

    def _apply_M(self, j, lam):
        '''Return (M_lam b_j, M_lam^2 b_j) for stored column j < n_store, or None if not PD.'''
        m = int(self._steps[j])
        if m == 0 or self._norms[j] <= 1e-30:
            z = np.zeros(self.n, dtype=np.float64)
            return z, z
        ev, vec = self._tridiag_eigs(j)
        denom = ev + lam
        c = self._norms[j] * vec[0, :]
        d = 1.0 / denom
        u1 = vec @ (c * d)
        u2 = vec @ (c * d * d)
        Vj = self._V_store[j][:, :m]
        if self._v_dtype == np.float64:
            return Vj @ u1, Vj @ u2
        Vj64 = Vj.astype(np.float64)
        return Vj64 @ u1, Vj64 @ u2

    def _shared_at_shift(self, lam, sign):
        '''Shared quantities at shift `lam` (with sign = +1 for vg > 0, -1 for vg < 0):
        S_lam, W_lam, Wp_lam, rQ, r2Q, WQ, WQi, tr_Pt, sd_trM.  Cached per shift.'''
        key = (round(float(lam), 14), int(sign))
        if key in self._shift_cache:
            return self._shift_cache[key]
        # Check definiteness of G_perp + lam I across all columns
        for j in range(self.n_cols):
            if self._steps[j] == 0:
                continue
            ev, _ = self._tridiag_eigs(j)
            if (sign > 0 and ev[0] + lam <= 0.0) or (sign < 0 and ev[-1] + lam >= 0.0):
                return None
        # Ensure shared columns (Q, E, probes) are converged at this shift
        shared_cols = list(range(self.T, self.n_cols))
        self._ensure_converged(shared_cols, lam)
        # Re-check definiteness after any extension
        for j in shared_cols:
            if self._steps[j] == 0:
                continue
            ev, _ = self._tridiag_eigs(j)
            if (sign > 0 and ev[0] + lam <= 0.0) or (sign < 0 and ev[-1] + lam >= 0.0):
                return None

        # 1. Exact block-Schur complement S_lam = (C + lam I_s) - E' W_lam
        W_lam = np.zeros((self.n, self.s), dtype=np.float64)
        Wp_lam = np.zeros((self.n, self.s), dtype=np.float64)
        for pos, col_e in enumerate(self._e_idx):
            w1, w2 = self._apply_M(self.T + self.c + pos, lam)
            W_lam[:, col_e] = w1
            Wp_lam[:, col_e] = w2
        if self.s > 0:
            S_lam = (self.C + lam * np.eye(self.s)) - self.E.T @ W_lam
            S_lam = 0.5 * (S_lam + S_lam.T)
            try:
                np.linalg.cholesky(sign * S_lam)
                S_inv = np.linalg.inv(S_lam)
            except np.linalg.LinAlgError:
                return None
            WtW = W_lam.T @ W_lam
            Sdot = np.eye(self.s) + WtW
            tr_schur = float(np.trace(S_inv) + np.sum(S_inv * WtW))
        else:
            S_inv = np.zeros((0, 0), dtype=np.float64)
            Sdot = np.zeros((0, 0), dtype=np.float64)
            tr_schur = 0.0

        # 2. Exact R(lam) Q and R(lam)^2 Q
        U_Q = np.empty((self.n, self.c), dtype=np.float64)
        U2_Q = np.empty((self.n, self.c), dtype=np.float64)
        for q in range(self.c):
            U_Q[:, q], U2_Q[:, q] = self._apply_M(self.T + q, lam)
        if self.s > 0:
            aQ = S_inv @ (self.Q1 - self.E.T @ U_Q)
            rQ = self.U_s @ aQ + (U_Q - W_lam @ aQ)
            aQ2 = S_inv @ (Sdot @ aQ - self.E.T @ U2_Q)
            r2Q = self.U_s @ aQ2 + (U2_Q - Wp_lam @ aQ - W_lam @ aQ2)
        else:
            rQ, r2Q = U_Q, U2_Q
        WQ = 0.5 * (self.Q.T @ rQ + (self.Q.T @ rQ).T)
        try:
            np.linalg.cholesky(sign * WQ)
            WQi = np.linalg.inv(WQ)
        except np.linalg.LinAlgError:
            return None
        tr_cov = float(np.sum(WQi * (rQ.T @ rQ)))

        # 3. Deflated Hutchinson trace tr(M_lam) with exact control variates
        samples = np.empty(self.r, dtype=np.float64)
        for p in range(self.r):
            j = self.n_store + p
            m = int(self._steps[j])
            if m == 0:
                samples[p] = 0.0
            else:
                ev, vec = self._tridiag_eigs(j)
                w = (self._norms[j] * vec[0, :]) ** 2
                samples[p] = float(np.sum(w / (ev + lam)))
        tr_M = float(samples.mean())
        sd_trM = float(samples.std(ddof=1) / np.sqrt(self.r)) if self.r > 1 else 0.0
        if self.control_variates and self.r > 3:
            c0 = self.Z_perp_sq
            c1 = self._probe_zGz
            mu0 = float(self.n - self.s)
            mu1 = self.trG_perp
            Cc = np.column_stack([c0 - c0.mean(), c1 - c1.mean()])
            keep = Cc.std(axis=0) > 1e-12 * (np.abs(Cc).max() + 1e-300)
            if keep.any():
                Cc = Cc[:, keep]
                yc = samples - samples.mean()
                beta = np.linalg.lstsq(Cc, yc, rcond=None)[0]
                err = np.array([c0.mean() - mu0, c1.mean() - mu1])[keep]
                tr_M -= float(beta @ err)
                sd_trM = float((yc - Cc @ beta).std(ddof=1 + Cc.shape[1]) / np.sqrt(self.r))

        tr_Pt = tr_schur + tr_M - tr_cov
        state = dict(S_inv=S_inv, Sdot=Sdot, W_lam=W_lam, Wp_lam=Wp_lam,
                     rQ=rQ, r2Q=r2Q, WQ=WQ, WQi=WQi, tr_Pt=tr_Pt, sd_trM=sd_trM)
        if len(self._shift_cache) >= 256:
            self._shift_cache.clear()
        self._shift_cache[key] = state
        return state

    def he_init(self, t):
        '''Haseman-Elston starting point for trait t, using step-0 G y_t, G Q, and tr(G^2).'''
        S_mat = np.array([[self._trG2_est if self._trG2_est is not None else float(self.n)]])
        Tm, rhs = he_equations(S_mat, self.dG[None, :], [self._GQ0], self.Q,
                               self.Y[:, t:t + 1], [self._Gy0[:, t:t + 1]], g=0, k=0)
        try:
            theta = np.linalg.solve(Tm, rhs)
        except np.linalg.LinAlgError:
            theta = np.array([np.nan, np.nan])
        yt = self.Y[:, t] - self.Q @ (self.Q.T @ self.Y[:, t])
        tot = max(float(yt @ yt) / self.n, 1e-6)
        he_fallback = False
        if not np.all(np.isfinite(theta)):
            theta = np.array([0.5 * tot, 0.5 * tot])
            he_fallback = True
        elif theta[1] < 0.1 * tot:
            theta = np.array([0.5 * tot, 0.5 * tot])
            he_fallback = True
        theta = np.maximum(theta, 0.01 * tot)
        theta[1] = max(theta[1], 0.05 * tot)
        return theta, he_fallback

    def evaluate_trait(self, t, theta):
        '''Exact REML gradient, AI matrix, BLUE pieces, Py, and MC covariance for trait t
        at theta = [vg, ve].  Returns None if H(theta) is not positive definite.'''
        vg, ve = float(theta[0]), float(theta[1])
        if not (np.isfinite(vg) and np.isfinite(ve)):
            return None
        y = self.Y[:, t]
        dof = self.n - self.c
        if abs(vg) <= 1e-12 * max(abs(ve), 1.0):
            # Pure residual model H = ve * I
            if ve <= 0.0:
                return None
            inv_ve = 1.0 / ve
            SX = self.Q * inv_ve
            Winv = ve * np.eye(self.c)
            yt = y - self.Q @ (self.Q.T @ y)
            Py = yt * inv_ve
            GPy = (self._Gy0[:, t] - self._GQ0 @ (self.Q.T @ y)) * inv_ve
            qg = float(Py @ GPy)
            qe = float(Py @ Py)
            tr_P = dof * inv_ve
            tr_PG = (self.trG - float(np.sum(self.Q * self._GQ0))) * inv_ve
            PGPy = (GPy - self.Q @ (self.Q.T @ GPy)) * inv_ve
            AI = np.array([
                [0.5 * float(GPy @ PGPy), 0.5 * float(GPy @ (Py * inv_ve))],
                [0.5 * float(GPy @ (Py * inv_ve)), 0.5 * float(Py @ (Py * inv_ve))],
            ], dtype=np.float64)
            return dict(theta=np.array([vg, ve]), grad=0.5 * np.array([qg - tr_PG, qe - tr_P]),
                        AI=0.5 * (AI + AI.T), Py=Py, SX=SX, Winv=Winv,
                        grad_mc_cov=np.zeros((2, 2)), grad_mc_sd=np.zeros(2),
                        ypy=float(y @ Py))

        sign = 1 if vg > 0 else -1
        lam = ve / vg
        ev_t, _ = self._tridiag_eigs(t)
        if ev_t.size and ((sign > 0 and ev_t[0] + lam <= 0.0) or (sign < 0 and ev_t[-1] + lam >= 0.0)):
            return None
        st = self._shared_at_shift(lam, sign)
        if st is None:
            return None
        self._ensure_converged([t], lam)
        ev_t, _ = self._tridiag_eigs(t)
        if ev_t.size and ((sign > 0 and ev_t[0] + lam <= 0.0) or (sign < 0 and ev_t[-1] + lam >= 0.0)):
            return None

        # Exact R(lam) y_t and R(lam)^2 y_t
        uy, u2y = self._apply_M(t, lam)
        if self.s > 0:
            ay = st['S_inv'] @ (self.Y1[:, t] - self.E.T @ uy)
            ry = self.U_s @ ay + (uy - st['W_lam'] @ ay)
            ay2 = st['S_inv'] @ (st['Sdot'] @ ay - self.E.T @ u2y)
            r2y = self.U_s @ ay2 + (u2y - st['Wp_lam'] @ ay - st['W_lam'] @ ay2)
        else:
            ry, r2y = uy, u2y

        rQ, r2Q, WQi = st['rQ'], st['r2Q'], st['WQi']
        gamma = WQi @ (rQ.T @ y)
        Pty = ry - rQ @ gamma
        RPty = r2y - r2Q @ gamma

        I1 = float(y @ Pty)
        I2 = float(Pty @ Pty)
        qRPty = rQ.T @ Pty
        I3 = float(Pty @ RPty - qRPty @ (WQi @ qRPty))

        yPy = I1 / vg
        yP2y = I2 / (vg * vg)
        yP3y = I3 / (vg * vg * vg)

        qe = yP2y
        qg = yPy / vg - lam * yP2y
        tr_P = st['tr_Pt'] / vg
        tr_PG = dof / vg - lam * tr_P

        AI = np.array([
            [0.5 * yPy / (vg * vg) - lam * yP2y / vg + 0.5 * (lam * lam) * yP3y,
             0.5 * yP2y / vg - 0.5 * lam * yP3y],
            [0.5 * yP2y / vg - 0.5 * lam * yP3y,
             0.5 * yP3y],
        ], dtype=np.float64)
        AI = 0.5 * (AI + AI.T)

        # Exact rank-1 Monte-Carlo covariance of the gradient from sd_trM
        s_g = 0.5 * st['sd_trM'] / abs(vg)
        vec_mc = np.array([-lam, 1.0], dtype=np.float64)
        grad_mc_cov = (s_g * s_g) * np.outer(vec_mc, vec_mc)
        grad_mc_sd = np.sqrt(np.diag(grad_mc_cov))

        return dict(
            theta=np.array([vg, ve], dtype=np.float64),
            grad=0.5 * np.array([qg - tr_PG, qe - tr_P], dtype=np.float64),
            AI=AI,
            Py=Pty / vg,
            SX=rQ / vg,
            Winv=vg * WQi,
            grad_mc_cov=grad_mc_cov,
            grad_mc_sd=grad_mc_sd,
            ypy=yPy,
        )

    def fit_trait(self, t, theta0=None, max_iter=20, tol=0.01, eval_at_estimate=True):
        '''Trust-region dogleg AI-REML for trait t (same optimizer as fastgreml.reml.Model).'''
        t0 = time.time()
        he_fallback = False
        if theta0 is None:
            theta, he_fallback = self.he_init(t)
            init_label = 'he at the boundary: even genetic / residual split' if he_fallback else 'he'
        else:
            theta = np.array(theta0, dtype=np.float64)
            init_label = 'given'
        eta1, eta2, alpha1, alpha2 = 1e-4, 0.99, 0.25, 3.0
        delta = 1e10
        ev = self.evaluate_trait(t, theta)
        if ev is None:
            raise ValueError('H is not positive definite at the initial variance components.')
        history = []
        converged = False
        stalled = False
        for it in range(1, max_iter + 1):
            AI = ev['AI']
            try:
                np.linalg.cholesky(AI)
            except np.linalg.LinAlgError:
                raise ValueError('Average information matrix is not positive definite.')
            grad = ev['grad']
            n_reject = 0
            while True:
                step, dpred, tau_nr = dogleg(grad, AI, delta)
                if step[1] < 0 and theta[1] > 0 and theta[1] + step[1] < 0.1 * theta[1]:
                    cut = 0.9 * theta[1] / -step[1]
                    step = cut * step
                    dpred = float(grad @ step - 0.5 * step @ AI @ step)
                    tau_nr = min(tau_nr, 0.0)
                theta_new = theta + step
                if (dpred < tol and tau_nr >= 0.995) or it == max_iter:
                    converged = dpred < tol
                    break
                if dpred <= 0.0 or delta <= 0.0 or n_reject >= 50:
                    stalled = True
                    break
                ev_new = self.evaluate_trait(t, theta_new)
                if ev_new is None:
                    rho = -1.0
                else:
                    rho = float(0.5 * (grad + ev_new['grad']) @ step / dpred)
                    if np.linalg.norm(ev_new['grad']) > 2.0 * np.linalg.norm(grad):
                        rho = -1.0
                scaled = float(np.linalg.norm(np.diag(AI) * step))
                if rho < eta1:
                    delta = alpha1 * scaled
                elif rho >= eta2:
                    delta = max(delta, alpha2 * scaled)
                if rho > eta1:
                    break
                n_reject += 1
            history.append(dict(iter=it, logLL=None, dLLpred=float(dpred),
                                dogleg_Newton=float(tau_nr),
                                grad_norm=float(np.linalg.norm(grad))))
            if stalled:
                break
            theta = theta_new
            if (dpred < tol and tau_nr >= 0.995) or it == max_iter:
                break
            ev = ev_new

        se_at = 'last evaluated iterate'
        history_at_estimates = None
        if eval_at_estimate:
            ev_est = self.evaluate_trait(t, theta)
            if ev_est is not None:
                try:
                    np.linalg.cholesky(ev_est['AI'])
                    ev = ev_est
                    se_at = 'estimates'
                    history_at_estimates = dict(iter=len(history), logLL=None, dLLpred=None,
                                                dogleg_Newton=None,
                                                grad_norm=float(np.linalg.norm(ev['grad'])),
                                                at_estimates=True)
                except np.linalg.LinAlgError:
                    pass
        AI = ev['AI']
        cov_ai = np.linalg.inv(AI)
        mc_cov = cov_ai @ ev['grad_mc_cov'] @ cov_ai
        cov_std = cov_ai + mc_cov
        with np.errstate(divide='ignore', invalid='ignore'):
            mc_rel = np.sqrt(np.maximum(np.diag(mc_cov), 0.0) / np.diag(cov_ai))
        return dict(
            theta=theta,
            cov_std=cov_std,
            AI=AI,
            ev=ev,
            mc_rel=mc_rel,
            history=history,
            history_at_estimates=history_at_estimates,
            converged=bool(converged),
            se_at=se_at,
            init_label=init_label,
            he_fallback=he_fallback,
            fit_seconds=time.time() - t0,
        )
