"""Matrix-free Randomized Haseman-Elston Multi-Component (RHE-mc) regression
(Pazokitoroudi et al., Nature Communications 2020) backed by `falconer.bedops`.

Computes variance-component estimates across K >= 1 disjoint SNP partitions and
T >= 1 traits simultaneously in 2 streaming passes over 2-bit PLINK `.bed` bytes,
without ever forming an n x n GRM, with genomic SNP-block jackknife standard errors.

Model (per trait t = 1..T, covariates X with orthonormal basis Q, M = I - Q Q'):
    y_t = X b_t + sum_{k=1}^K g_{k,t} + e_t,
    cov(M y_t) = sum_{k=1}^K sigma_{k,t}^2 (M G_k M) + sigma_{e,t}^2 M,
    G_k = Z_k Z_k' / D_k.

Method-of-moments normal equations:
    sum_{l=1}^K tr(M G_k M G_l) sigma_{l,t}^2 + tr(M G_k) sigma_{e,t}^2 = y_t' M G_k M y_t
    sum_{l=1}^K tr(M G_l)       sigma_{l,t}^2 + (n - c)   sigma_{e,t}^2 = y_t' M y_t

Two-pass streaming computation with genomic SNP-block jackknife (J blocks):
  Pass 1 (`bedops.z_zt_v` with B Rademacher probes Z_tilde = M Z_0):
    For each disjoint partition k, computes H_k = M G_k Z_tilde and W_{Z,k} = Z_k' Z_tilde
    in one pass over the partition's SNPs, giving S_full[k, l] = <H_k, H_l>_F / B.
  Pass 2 (`bedops.zt_v` over SNP chunks with V = [H_0..H_{K-1}, M Y, Q]):
    Computes exact per-block quadratic forms y_t' M G_{k,b} M y_t, exact per-block
    traces tr(M G_{k,b}) = (||Z_{k,b}||_F^2 - ||Z_{k,b}' Q||_F^2) / D_k, and unbiased
    leave-one-block-out cross-traces tr_hat(M G_l M G_{k,b}) = <Z_{k,b}' H_l, W_{Z,k,b}>_F / (B D_k).
"""
import time

import numpy as np


def _assign_genomic_blocks(cols, n_blocks):
    '''Partition active SNPs into J contiguous blocks in genomic (original .bed) SNP order.'''
    m_act = len(cols)
    if not n_blocks or n_blocks <= 1 or m_act <= 1:
        return 0, None
    J = min(int(n_blocks), m_act)
    order = np.argsort(cols, kind='mergesort')
    blk_sorted = (np.arange(m_act, dtype=np.int64) * J) // m_act
    blk_id = np.empty(m_act, dtype=np.int64)
    blk_id[order] = blk_sorted
    return J, blk_id


def _jackknife_cov(vals):
    '''Jackknife covariance of (J, p) delete-one-block estimates.'''
    J = vals.shape[0]
    if J < 2:
        p = vals.shape[1]
        return np.full((p, p), np.nan, dtype=np.float64)
    mu = vals.mean(axis=0, keepdims=True)
    diff = vals - mu
    return ((J - 1.0) / float(J)) * (diff.T @ diff)


def fit_rhe_mc(bgrm, Ys, Q, *, n_probes=25, n_blocks=100, seed=0, distribution='Rademacher',
               block_snps=16384, log=print):
    '''Matrix-free RHE-mc on a BedGRM operator for K >= 1 disjoint SNP partitions and
    T >= 1 standardized traits `Ys` (n x T) with orthonormal covariate basis `Q` (n x c).

    Returns a dict with standardized-unit variance components `theta` (K+1, T), jackknife
    covariances `cov_std` (T, K+1, K+1), `pve` (T, K+1), `pve_cov` (T, K+1, K+1),
    `h2` (T,), `h2_var` (T,), `enrichment` (T, K) / `enrichment_cov` (T, K, K) when K > 1,
    `delete_theta` (J_valid, K+1, T), `Tm` (K+1, K+1), `timing`, and `diagnostics`.'''
    from falconer import bedops

    t_start = time.time()
    if not getattr(bgrm, 'matrix_free', False):
        raise ValueError('RHE-mc requires a matrix-free BedGRM operator')
    n, T = Ys.shape
    c = Q.shape[1]
    K = bgrm.K
    dof = n - c
    if dof <= 0:
        raise ValueError('no residual degrees of freedom (n=%d, c=%d)' % (n, c))
    B = int(n_probes)
    if B < 1:
        raise ValueError('n_probes must be >= 1, got %d' % B)

    packed = bgrm._packed
    n_all = bgrm._n_all
    rows = bgrm._rows
    cols = bgrm._cols
    lut64 = bgrm._lut
    lut_use = bgrm._lut32 if bgrm.precision == 'float32' else lut64
    slices = bgrm._slices
    wt = bgrm.wt
    nt = bgrm.nt
    prec = bgrm.precision
    m_act = len(cols)
    timing = {}

    # ---- Setup: project phenotypes & probes, exact per-SNP squared norms, genomic blocks ----
    t0 = time.time()
    Yt = np.ascontiguousarray(Ys - Q @ (Q.T @ Ys), dtype=np.float64)        # M Y, n x T
    yty = np.einsum('ij,ij->j', Yt, Yt)                                      # (T,)
    rng = np.random.RandomState(int(seed))
    if str(distribution).lower().startswith('g'):
        Z0 = rng.standard_normal((n, B))
    else:
        Z0 = (rng.randint(0, 2, (n, B)) * 2 - 1).astype(np.float64)
    Zt = np.ascontiguousarray(Z0 - Q @ (Q.T @ Z0), dtype=np.float64)        # M Z, n x B

    # Exact per-SNP squared norm sum_i Z_{ij}^2 from 2-bit counts (milliseconds, exact)
    cnt = bedops.counts(packed, n_all, rows=rows, cols=cols, n_threads=nt)
    z_norm2 = np.einsum('ij,ij->i', cnt.astype(np.float64), lut64 * lut64)
    J, blk_id = _assign_genomic_blocks(cols, n_blocks)
    timing['setup'] = time.time() - t0

    # ---- Pass 1: H_k = M G_k Z_tilde and W_{Z,k} = Z_k' Z_tilde (1 pass over .bed) ----
    t1 = time.time()
    H = np.empty((K, n, B), dtype=np.float64)
    # Keep Wz in float32 when huge to bound memory; float64 when <= 64 MB
    wz_dtype = np.float64 if (m_act * B * 8 <= (64 << 20)) else np.float32
    Wz = np.empty((m_act, B), dtype=wz_dtype) if J > 0 else None
    for k, (s0, s1) in enumerate(slices):
        if J > 0:
            Ak, Wzk = bedops.z_zt_v(
                packed, n_all, Zt, rows=rows, cols=cols[s0:s1], lut=lut_use[s0:s1],
                scale=1.0 / wt[k], precision=prec, return_zt_v=True, n_threads=nt,
            )
            Wz[s0:s1] = Wzk
        else:
            Ak = bedops.z_zt_v(
                packed, n_all, Zt, rows=rows, cols=cols[s0:s1], lut=lut_use[s0:s1],
                scale=1.0 / wt[k], precision=prec, return_zt_v=False, n_threads=nt,
            )
        H[k] = Ak - Q @ (Q.T @ Ak)
    S_full = np.empty((K, K), dtype=np.float64)
    for k in range(K):
        for l in range(k + 1):
            val = float(np.einsum('ij,ij->', H[k], H[l])) / float(B)
            S_full[k, l] = S_full[l, k] = val
    timing['pass1_probes'] = time.time() - t1

    # ---- Pass 2: Z' [H_0..H_{K-1}, Yt, Q] streamed by SNP chunks (1 pass over .bed) ----
    t2 = time.time()
    if J > 0:
        V_p2 = np.ascontiguousarray(
            np.hstack([H[k] for k in range(K)] + [Yt, Q]), dtype=np.float64
        )
        off_Y = K * B
    else:
        V_p2 = np.ascontiguousarray(np.hstack([Yt, Q]), dtype=np.float64)
        off_Y = 0
    off_Q = off_Y + T

    q_full = np.zeros((K, T), dtype=np.float64)
    trMG_full = np.zeros(K, dtype=np.float64)
    if J > 0:
        q_blk = np.zeros((J, K, T), dtype=np.float64)
        trMG_blk = np.zeros((J, K), dtype=np.float64)
        # S_cross_blk[b, a, k] = <H_a, H_{k, b}>_F / B = tr_hat(M G_a M G_{k, b})
        S_cross_blk = np.zeros((J, K, K), dtype=np.float64)

    chunk = max(256, int(block_snps))
    for k, (s0, s1) in enumerate(slices):
        inv_wt = 1.0 / wt[k]
        for c0 in range(s0, s1, chunk):
            c1 = min(s1, c0 + chunk)
            U = bedops.zt_v(
                packed, n_all, V_p2, rows=rows, cols=cols[c0:c1], lut=lut_use[c0:c1],
                precision=prec, n_threads=nt,
            )
            Uy = U[:, off_Y:off_Y + T]
            Uq = U[:, off_Q:off_Q + c]
            qy_snp = (Uy * Uy) * inv_wt
            tr_snp = (z_norm2[c0:c1] - np.einsum('ij,ij->i', Uq, Uq)) * inv_wt
            q_full[k] += qy_snp.sum(axis=0)
            trMG_full[k] += float(tr_snp.sum())
            if J > 0:
                bc = blk_id[c0:c1]
                np.add.at(q_blk[:, k, :], bc, qy_snp)
                np.add.at(trMG_blk[:, k], bc, tr_snp)
                wzc = Wz[c0:c1] if wz_dtype == np.float64 else Wz[c0:c1].astype(np.float64)
                fac = inv_wt / float(B)
                for a in range(K):
                    Ua = U[:, a * B:(a + 1) * B]
                    dot_snp = np.einsum('ij,ij->i', Ua, wzc) * fac
                    np.add.at(S_cross_blk[:, a, k], bc, dot_snp)
    timing['pass2_quad_cross'] = time.time() - t2

    # ---- Solve full and delete-one-block normal equations ----
    t3 = time.time()
    Tm = np.empty((K + 1, K + 1), dtype=np.float64)
    Tm[:K, :K] = S_full
    Tm[:K, K] = trMG_full
    Tm[K, :K] = trMG_full
    Tm[K, K] = float(dof)

    RHS = np.empty((K + 1, T), dtype=np.float64)
    RHS[:K, :] = q_full
    RHS[K, :] = yty
    try:
        Theta = np.linalg.solve(Tm, RHS)                                     # (K+1, T)
    except np.linalg.LinAlgError:
        Theta = np.linalg.lstsq(Tm, RHS, rcond=None)[0]

    # Point estimates of PVE, h2, enrichment
    vsum = Theta.sum(axis=0)                                                 # (T,)
    with np.errstate(divide='ignore', invalid='ignore'):
        pve = (Theta / vsum[None, :]).T                                      # (T, K+1)
        h2 = pve[:, :K].sum(axis=1)                                          # (T,)
        if K > 1:
            gsum = Theta[:K, :].sum(axis=0)                                  # (T,)
            enr = ((wt.sum() / gsum[None, :]) * (Theta[:K, :] / wt[:, None])).T
        else:
            enr = None

    # Genomic SNP-block jackknife delete values
    del_list = []
    if J >= 2:
        Tb = np.empty((K + 1, K + 1), dtype=np.float64)
        RHS_b = np.empty((K + 1, T), dtype=np.float64)
        RHS_b[K, :] = yty
        Tb[K, :K] = trMG_full
        Tb[K, K] = float(dof)
        for b in range(J):
            # Row k uses K_k^{(-b)} = G_k - G_{k,b}; column l uses full G_l:
            # tr(M K_k^{(-b)} M G_l) = S_full[k, l] - tr(M G_l M G_{k,b}) = S_full[k, l] - S_cross_blk[b, l, k]
            Tb[:K, :K] = S_full - S_cross_blk[b].T
            Tb[:K, K] = trMG_full - trMG_blk[b]
            RHS_b[:K, :] = q_full - q_blk[b]
            try:
                th_b = np.linalg.solve(Tb, RHS_b)
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(th_b)):
                del_list.append(th_b)

    J_valid = len(del_list)
    cov_std = np.full((T, K + 1, K + 1), np.nan, dtype=np.float64)
    pve_cov = np.full((T, K + 1, K + 1), np.nan, dtype=np.float64)
    h2_var = np.full(T, np.nan, dtype=np.float64)
    enr_cov = np.full((T, K, K), np.nan, dtype=np.float64) if K > 1 else None

    if J_valid >= 2:
        del_theta = np.asarray(del_list, dtype=np.float64)                   # (J_valid, K+1, T)
        with np.errstate(divide='ignore', invalid='ignore'):
            del_pve = del_theta / del_theta.sum(axis=1, keepdims=True)
            del_h2 = del_pve[:, :K, :].sum(axis=1)                           # (J_valid, T)
            if K > 1:
                del_g = del_theta[:, :K, :]
                del_gsum = del_g.sum(axis=1, keepdims=True)
                del_enr = (wt.sum() / del_gsum) * (del_g / wt[None, :, None])
        for t in range(T):
            cov_std[t] = _jackknife_cov(del_theta[:, :, t])
            pve_cov[t] = _jackknife_cov(del_pve[:, :, t])
            h2_var[t] = float(_jackknife_cov(del_h2[:, t:t + 1])[0, 0])
            if K > 1:
                enr_cov[t] = _jackknife_cov(del_enr[:, :, t])
    else:
        del_theta = None

    timing['solve_jackknife'] = time.time() - t3
    timing['total'] = time.time() - t_start
    if log is not None:
        log('RHE-mc: K=%d, T=%d, n=%d, m=%d, probes=%d, blocks=%d/%d (%.2f s)' % (
            K, T, n, m_act, B, J_valid, J, timing['total']))

    return dict(
        theta=Theta,
        cov_std=cov_std,
        pve=pve,
        pve_cov=pve_cov,
        h2=h2,
        h2_var=h2_var,
        enrichment=enr,
        enrichment_cov=enr_cov,
        delete_theta=del_theta,
        Tm=Tm,
        timing=timing,
        diagnostics=dict(
            n_probes=B,
            n_blocks=int(J_valid),
            n_blocks_requested=int(J),
            n_passes=2,
            precision=prec,
            shared_traits=int(T),
            n_snps_active=int(m_act),
        ),
    )
