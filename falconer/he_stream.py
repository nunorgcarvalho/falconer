"""Randomized Haseman-Elston regression straight from genotypes: no n x n matrix is formed.

    from falconer import he
    res = he.fit_streaming(bed, y, X)                 # -> HEStreamResult (an HEResult)
    res.get('h2', 'grm1'), res.get('var_e'), res.n_probes, res.seed
    res = he.fit_streaming([bed_a, bed_b], y, X, grm_names=['a', 'b'], n_probes=100)

Model and moment equations
--------------------------
The model and the moment equations are those of `falconer.he.fit` (see its module
docstring), with each relationship matrix built from genotypes as in `falconer.pca`:
K_k = Z_k Z_k' / m_k, Z_k the standardized genotypes of component k (frequencies from the
individuals used, missing calls 0) and m_k its number of polymorphic sites.  With
P = I - QQ' the projection off the covariates and r = P y, the equations need

    r' K_a r              = ||Z_a' r||^2 / m_a                exactly, one pass
    tr(P K_k)             = tr(K_k) - tr(Q' K_k Q)            exactly
    diag(K_k)             = row sums of squares of Z_k / m_k  exactly (diagonal=False)
    tr(P K_a P K_k)       ~ (1/B) sum_b (K_a w_b)' P (K_k w_b)    B random probes

with w_b = P z_b for Rademacher vectors z_b (independent +-1 entries), so the covariates are
projected out of the probes as well as the phenotype; E[w' K_a P K_k w] = tr(P K_a P K_k)
exactly, and projecting the probes removes the large leading eigenvalues of K that the
covariates (e.g. PCs) absorb from the Monte Carlo variance.  K w = Z (Z' w) / m is one
rmatvec and one matvec of the packed-genotype operator `falconer.pca.Standardized`.  Only
the probe traces are random: diagonal=False removes the diagonal pairs exactly, as in
`he.fit`.  This is the randomized HE of Wu and Sankararaman (2018) and its multi-component
form (RHE-mc, Pazokitoroudi et al. 2020).

The estimate is unbiased for the exact moment estimate's expectation and carries extra
Monte Carlo noise that shrinks as 1/sqrt(n_probes); `n_probes` and `seed` are kept in the
result.  Cost: about n m (2 B + c + 1) operations for n individuals, m sites, B probes and
c covariates (two passes over the genotypes per probe block), memory O(n (B + c)) plus one
individual-major copy of the packed genotypes.

Standard errors
---------------
* se='jackknife' (default): delete-one-block jackknife over **sites**, the published method
  (RHE-mc).  The sites of each component are cut into n_blocks contiguous blocks (in the
  order given, i.e. genome order for a .bed); every quantity above is a sum over blocks, so
  the delete-one-block equations are the full sums minus one block's contribution
  (K_k^(-b) = (S_k - S_k^b) / (m_k - m_k^b)), solved with the same probes.  Block b of
  every component is removed together.  The per-block contributions are kept in memory when
  they fit in `max_memory_gb`; otherwise only the small projections Z_b' w are kept and
  the products Z_b (Z_b' w) recomputed (one more matvec pass).
  It treats the site blocks as independent replicates, so it sees only how the
  relationship matrices vary between blocks.  Phenotype variance carried by entries that are
  nearly the same in every block (close relatives; for RDR with imputed parental sums, which
  are built from a person's own and relatives' genotypes, much of R_pp and R_op) is invisible
  to it: for RDR with imputed parents its standard errors were 0.26 to 0.81 of the actual
  spread over 140 simulated datasets (worst for var_p), and 0.73 to 0.89 with the true
  parental sums on the same two-generation pedigree, against about 1 for one generation of
  nuclear families with true parents.
* se='sandwich': the Gaussian sandwich of `he.fit`, cov(theta) = M^-1 cov(q) M^-T with
  cov(q_a, q_b) = 2 tr(A_a V' A_b V'), V' = P V P at the fitted V, with the traces estimated
  from the first `se_probes` (default 20) of the fit's own projected probes w:
  tr(A_a V' A_b V') ~ mean_w (V' A_a w)'(A_b V' w), unbiased because w = P w and V' P = V'.
  The products K_k w of the fit are reused, so it costs one more pass over the genotypes on
  (K + 1) se_probes columns (about 0.6 of the fit's passes at 100 probes and the default).
  Added to it is the Monte Carlo covariance of theta from the random traces (the covariance
  over probes of the per-probe terms of M, applied to theta, / n_probes; its share of each
  variance is in diagnostics['se_mc_share']), so the standard errors cover the
  randomization too.  It accounts for every pair, related or not, like the exact sandwich,
  and is calibrated for a (near-)Gaussian phenotype.  The standard error's own Monte Carlo
  spread (about 2% at n = 2,000) comes from the fitted theta, not from se_probes: it was the
  same at 10 and at 100 sandwich probes.
* se=None: no standard errors (NaN), one pass.

Generic form (for the follow-up RDR fit)
----------------------------------------
`_streaming_fit` works on any set of linear operators Z_l (one list of per-block operators
each, with matvec, rmatvec and block like pca.Standardized) and components defined by
terms: S_k = sum over terms (l, l2, coef) of coef Z_l Z_l2', normalized by the per-block
site counts.  RDR's three matrices are terms [(o, o, 1)], [(p, p, 1)] and
[(o, p, 1), (p, o, 1)]: the same two projections Z_o' w and Z_p' w serve all three, and
the trace of the cross matrix is computed from the decoded blocks (it is not n).
"""
import time
from dataclasses import dataclass

import numpy as np

from ._tools import import_tool
from .grm import DGRMOperator, DominanceOperator
from .he import HEResult, _sd, _shares
from .pca import Standardized
from .threads import available_cpus, blas_threads

__all__ = ['HEStreamResult', 'fit_streaming', 'fit_dominance', 'fit_additive_dominance', 'fit_dgrm']

_DECODE_DOUBLES = 1 << 23          # decoded doubles per diagonal step: 64 MB


@dataclass
class HEStreamResult(HEResult):
    """The result of `fit_streaming`: an HEResult (same estimates and table) plus the
    randomization.  se_method is 'jackknife' (over blocks of sites), 'sandwich' (randomized
    Gaussian sandwich; se_probes, se_seed are the fit's probes) or 'none'."""
    n_probes: int = 0
    seed: object = None
    n_sites: list = None                # polymorphic sites per component


# --------------------------------------------------------------------------
# generic engine: operators, components, per-block sums
# --------------------------------------------------------------------------
def _poly(op):
    p = getattr(op, 'polymorphic', None)
    return np.ones(op.m, dtype=bool) if p is None else np.asarray(p, dtype=bool)


def _cross_diags(ops_b, pairs):
    """{(l, l2): (n,) row sums of Z_l * Z_l2} for the pairs asked, decoding each operator once
    per column block (ops_b: {l: operator of this site block}).  The operators of a cross
    pair must cover the same sites; pairs linked through a shared operator are done together."""
    group = {}                                   # union-find over the operators in the pairs
    def root(l):
        while group.setdefault(l, l) != l:
            l = group[l]
        return l
    for l, l2 in pairs:
        if ops_b[l].m != ops_b[l2].m:
            raise ValueError('a cross term needs operators over the same sites in every block')
        group[root(l)] = root(l2)
    out = {}
    for g in sorted({root(l) for pr in pairs for l in pr}):
        gp = [pr for pr in pairs if root(pr[0]) == g]
        used = sorted({l for pr in gp for l in pr})
        n, m = ops_b[used[0]].n, ops_b[used[0]].m
        w = int(max(1, min(m, _DECODE_DOUBLES // max(1, n))))
        for pr in gp:
            out[pr] = np.zeros(n)
        for lo in range(0, m, w):
            hi = min(m, lo + w)
            A = {l: ops_b[l].block(lo, hi) for l in used}
            for l, l2 in gp:
                out[(l, l2)] += np.einsum('ij,ij->i', A[l], A[l2])
    return out


def _block_counts(ops, comps, n_blocks):
    """(n_blocks, K) normalizing site counts: per block, the sites polymorphic in every
    operator of a component's terms (unless the component gives its own `counts`)."""
    C = np.zeros((n_blocks, len(comps)))
    for k, cp in enumerate(comps):
        if cp.get('counts') is not None:
            C[:, k] = np.asarray(cp['counts'], dtype=np.float64)
            continue
        ls = sorted({l for t in cp['terms'] for l in t[:2]})
        for b in range(n_blocks):
            p = _poly(ops[ls[0]][b])
            for l in ls[1:]:
                p = p & _poly(ops[l][b])
            C[b, k] = p.sum()
    return C


def _project(ops, comps, b, R):
    """Z_l' R for every operator used, over site block b: {l: (m_b, ncol)}."""
    used = sorted({l for cp in comps for t in cp['terms'] for l in t[:2]})
    return {l: ops[l][b].rmatvec(R) for l in used}


def _expand(ops, comps, b, U, n, nv):
    """SV (K, n, nv) = S_k^b R[:, :nv] from the projections U of block b: one matvec per
    operator, with the columns of every component that uses it on the left stacked."""
    K = len(comps)
    SV = np.zeros((K, n, nv))
    for l in U:
        ks, cols = [], []
        for k, cp in enumerate(comps):
            V = None
            for l1, l2, c in cp['terms']:
                if l1 == l:
                    V = c * U[l2][:, :nv] if V is None else V + c * U[l2][:, :nv]
            if V is not None:
                ks.append(k)
                cols.append(V)
        if ks:
            out = ops[l][b].matvec(np.hstack(cols))
            for i, k in enumerate(ks):
                SV[k] += out[:, i * nv:(i + 1) * nv]
    return SV


def _piece(ops, comps, b, R, nv, need_diag):
    """Contributions of site block b: SV (K, n, nv) = S_k^b R[:, :nv], rr (K,) = r' S_k^b r
    (r the last column of R), tr (K,) = tr(S_k^b), d (K, n) = diag(S_k^b) or None; and the
    projections U, from which SV can be recomputed by `_expand`."""
    K, n = len(comps), R.shape[0]
    U = _project(ops, comps, b, R)
    rr = np.zeros(K)
    for k, cp in enumerate(comps):
        for l, l2, c in cp['terms']:
            rr[k] += c * float(U[l][:, -1] @ U[l2][:, -1])
    SV = _expand(ops, comps, b, U, n, nv)
    tr = np.zeros(K)
    d = np.zeros((K, n)) if need_diag else None

    def shortcut(l, l2):
        o1, o2 = ops[l][b], ops[l2][b]
        return (not need_diag and o1 is o2 and hasattr(o1, 'trace') and hasattr(o1, 'm_poly'))

    # every diagonal needed, each unordered pair once, every operator decoded once
    pairs = sorted({(min(l, l2), max(l, l2)) for cp in comps for l, l2, _ in cp['terms']
                    if not shortcut(l, l2)})
    dg = _cross_diags({l: ops[l][b] for pr in pairs for l in pr}, pairs) if pairs else {}
    for k, cp in enumerate(comps):
        for l, l2, c in cp['terms']:
            if shortcut(l, l2):
                o1 = ops[l][b]
                tr[k] += c * (o1.trace * o1.m_poly if o1.m_poly else 0.0)
                continue
            dk = dg[(min(l, l2), max(l, l2))]
            tr[k] += c * float(dk.sum())
            if need_diag:
                d[k] += c * dk
    return dict(SV=SV, rr=rr, tr=tr, d=d), U


def _add(a, b, sign=1.0):
    return {k: (None if a[k] is None else a[k] + sign * b[k]) for k in a}


def _moments(S, cnt, Q, r, B, diagonal):
    """The moment equations (M, q) from block sums S and the site counts cnt (K,)."""
    K, n = S['SV'].shape[0], S['SV'].shape[1]
    c = Q.shape[1]
    M, q = np.zeros((K + 1, K + 1)), np.zeros(K + 1)
    KW = [S['SV'][k][:, :B] / cnt[k] for k in range(K)]
    KQ = [S['SV'][k][:, B:] / cnt[k] for k in range(K)]
    QKW = [Q.T @ KW[k] for k in range(K)]
    QKQ = [Q.T @ KQ[k] for k in range(K)]
    for a in range(K):
        for k in range(a, K):
            t = (np.vdot(KW[a], KW[k]) - np.vdot(QKW[a], QKW[k])) / B
            M[a, k] = M[k, a] = t
    trPK = np.array([S['tr'][k] / cnt[k] - np.trace(QKQ[k]) for k in range(K)])
    M[:K, K] = trPK
    M[K, :K] = trPK
    M[K, K] = n - c
    q[:K] = S['rr'] / cnt
    q[K] = float(r @ r)
    if not diagonal:
        # A_a = K_a - D_a: remove sum_i d_a,i (P B P)_ii from row a and sum_i d_a,i r_i^2 from q_a
        dd = [S['d'][k] / cnt[k] for k in range(K)]
        pdiag = [dd[k] - 2.0 * np.sum(Q * KQ[k], axis=1) + np.sum((Q @ QKQ[k]) * Q, axis=1)
                 for k in range(K)] + [1.0 - np.sum(Q * Q, axis=1)]
        rr2 = r * r
        for a in range(K):
            M[a] -= [dd[a] @ p for p in pdiag]
            q[a] -= dd[a] @ rr2
    return M, q


def _apply(ops, comps, X, cnt):
    """(K, n, l) the products S_k X / cnt[k] = K_k X of every component with X (n, l), over
    all site blocks (one rmatvec and one matvec pass per operator)."""
    n, l = X.shape
    X = np.ascontiguousarray(X)
    out = np.zeros((len(comps), n, l))
    for b in range(len(ops[0])):
        out += _expand(ops, comps, b, _project(ops, comps, b, X), n, l)
    return out / cnt[:, None, None]


def _sandwich_from_apply(apply_fn, K, Q, W, KW, d, theta, M, diagonal, max_memory_gb,
                         se_probes=None):
    """Randomized Gaussian sandwich + Monte Carlo variance of theta given an operator
    `apply_fn(X) -> (K, n, L)` applying each component K_k to X."""
    n, B_all = W.shape
    B = B_all if se_probes is None else int(min(max(1, se_probes), B_all))

    def proj(X):
        return X - Q @ (Q.T @ X)

    def test(a, KX, X):                                   # A_a X from K_a X
        return KX if diagonal else KX - d[a][:, None] * X

    Ws, KWs = W[:, :B], KW[:, :, :B]
    AW = [test(a, KWs[a], Ws) for a in range(K)]
    H = theta[K] * Ws
    for k in range(K):
        H = H + theta[k] * KWs[k]
    H = proj(H)                                           # V' w (w = P w)
    step = int(max(1, min(B, max_memory_gb * (1 << 29) / (8.0 * K * n * (K + 1)))))
    S = np.zeros((K + 1, K + 1))
    for lo in range(0, B, step):
        j = slice(lo, min(B, lo + step))
        b = j.stop - j.start
        Hb = H[:, j]
        PA = [proj(AW[a][:, j]) for a in range(K)]        # P A_a w
        RX = apply_fn(np.hstack([Hb] + PA))
        T = []
        for a in range(K):                                # V' A_a w = P V P A_a w
            V = theta[K] * PA[a]
            for k in range(K):
                V = V + theta[k] * RX[k][:, (a + 1) * b:(a + 2) * b]
            T.append(proj(V))
        T.append(Hb)                                      # A = I: V' w
        Sb = [test(c, RX[c][:, :b], Hb) for c in range(K)] + [Hb]          # A_c V' w
        for a in range(K + 1):
            for c in range(K + 1):
                S[a, c] += float(np.sum(T[a] * Sb[c]))
    Cq = (S + S.T) / B                                    # 2 tr(.) = 2 * symmetrized mean
    Minv = np.linalg.inv(M)
    cov = Minv @ Cq @ Minv.T
    # Monte Carlo part (all the fit's probes): per-probe terms of M's probe block, applied
    # to theta
    B = B_all
    QKW = [Q.T @ KW[k] for k in range(K)]
    U = np.zeros((K + 1, B))
    for a in range(K):
        for k in range(K):
            U[a] += theta[k] * (np.einsum('ij,ij->j', KW[a], KW[k])
                                - np.einsum('ij,ij->j', QKW[a], QKW[k]))
    C = np.cov(U) / B if B > 1 else np.zeros((K + 1, K + 1))
    return cov, Minv @ C @ Minv.T


def _sandwich_streaming(ops, comps, Q, W, KW, d, cnt, theta, M, diagonal, max_memory_gb,
                        se_probes=None):
    """The Gaussian sandwich of `he.fit` (se='sandwich'), cov(theta) = M^-1 cov(q) M^-T with
    cov(q_a, q_b) = 2 tr(A_a V' A_b V'), V' = P V P at the fitted V, estimated from the fit's
    own probes w = P z (Hutchinson): tr(A_a V' A_b V') ~ mean_w (V' A_a w)'(A_b V' w).  As
    w = P w and V' P = V', E[w' A_a V' A_b V' w] = tr(A_a V' A_b V') exactly.

    W (n, B) the projected probes and KW (K, n, B) their products K_k W from the fit, d (K, n)
    the diagonals (None with diagonal=True; A_a = K_a - D_a otherwise).  The sandwich uses
    the first se_probes of them (default all): one more pass over the genotypes, on
    (K + 1) se_probes columns ([V' w, P A_a w]), in batches of probes that keep its output
    within max_memory_gb / 2.

    Also returns the Monte Carlo covariance of theta from the random traces: theta =
    M^-1 q with M's probe terms a mean over probes, so cov_mc = M^-1 C M^-T with C (K + 1,
    K + 1) the covariance over probes of the per-probe terms M^(j)[:K, :K] theta[:K], / B."""
    return _sandwich_from_apply(lambda X: _apply(ops, comps, X, cnt), len(comps), Q, W, KW, d,
                                theta, M, diagonal, max_memory_gb, se_probes=se_probes)


def _streaming_fit(ops, comps, Q, y, *, diagonal=False, n_probes=50, seed=0, jackknife=True,
                   max_memory_gb=1.0, say=None, store_dtype=np.float64, sandwich=False,
                   se_probes=None):
    """Randomized HE on operators.  ops: list over operators l of lists over site blocks b
    (all of the same length; operators of one cross term cover the same sites in each block),
    each with n, m, matvec, rmatvec, block (optional: polymorphic, trace, m_poly, as
    pca.Standardized).  comps: list of dicts with 'terms' [(l, l2, coef), ...] (symmetric:
    give both orders of a cross term) and optionally 'counts' (n_blocks,) normalizers.
    Q (n, c) orthonormal covariates, y (n,) phenotype.

    store_dtype: precision of the per-block products kept for the jackknife (float32 halves
    their memory; they enter only the delete-one-block sums).

    Returns dict(theta, M, q, cnt, jk (n_blocks, K + 1) or None, timing, stored)."""
    say = say or (lambda *a: None)
    nb = len(ops[0])
    if any(len(o) != nb for o in ops):
        raise ValueError('every operator needs the same number of site blocks')
    n = ops[0][0].n
    K, c, B = len(comps), Q.shape[1], int(n_probes)
    if B < 1:
        raise ValueError('n_probes must be positive')
    rng = np.random.default_rng(seed)
    Zp = rng.integers(0, 2, size=(n, B)).astype(np.float64) * 2.0 - 1.0
    W = Zp - Q @ (Q.T @ Zp)                               # probes off the covariates
    r = y - Q @ (Q.T @ y)
    R = np.ascontiguousarray(np.column_stack([W, Q, r]))
    nv = B + c
    need_diag = not diagonal
    cnt_b = _block_counts(ops, comps, nb)                 # (nb, K)
    cnt = cnt_b.sum(axis=0)
    if np.any(cnt <= 0):
        raise ValueError('a component has no polymorphic site')
    per_piece = float(np.dtype(store_dtype).itemsize) * K * n * nv     # SV of one block
    store = jackknife and per_piece * nb <= max_memory_gb * (1 << 30)
    t0 = time.time()
    full, pieces = None, []
    for b in range(nb):
        p, U = _piece(ops, comps, b, R, nv, need_diag)
        full = p if full is None else _add(full, p)
        if jackknife:                       # the projections are small: m_b x (nv + 1)
            pieces.append((dict(p, SV=p['SV'].astype(store_dtype, copy=False)) if store
                           else dict(p, SV=None), U))
    timing = dict(passes=time.time() - t0)
    M, q = _moments(full, cnt, Q, r, B, diagonal)
    theta = np.linalg.solve(M, q)
    jk = None
    if jackknife:
        t0 = time.time()
        if not store:
            say('jackknife: recomputing the block products (%.2g GB > max_memory_gb)'
                % (per_piece * nb / (1 << 30)))
        jk = np.empty((nb, K + 1))
        for b in range(nb):
            p, U = pieces[b]
            if p['SV'] is None:
                p = dict(p, SV=_expand(ops, comps, b, U, n, nv))
            Mb, qb = _moments(_add(full, p, -1.0), cnt - cnt_b[b], Q, r, B, diagonal)
            jk[b] = np.linalg.solve(Mb, qb)
        timing['jackknife'] = time.time() - t0
    cov_sw = cov_mc = None
    if sandwich:
        t0 = time.time()
        KW = np.stack([full['SV'][k][:, :B] / cnt[k] for k in range(K)])
        d = None if diagonal else full['d'] / cnt[:, None]
        cov_sw, cov_mc = _sandwich_streaming(ops, comps, Q, W, KW, d, cnt, theta, M,
                                             diagonal, max_memory_gb, se_probes)
        timing['sandwich'] = time.time() - t0
    return dict(theta=theta, M=M, q=q, cnt=cnt, jk=jk, timing=timing, stored=bool(store),
                cov_sandwich=cov_sw, cov_mc=cov_mc)


# --------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------
def _blocks_of(geno, keep, n_blocks, n_threads, op_cls=Standardized):
    """Per-block operators (`pca.Standardized` or `grm.DominanceOperator`) over contiguous site
    blocks of one genotype input (Bed, (packed, n) tuple or dense (n, m) dosages), rows `keep`."""
    if isinstance(geno, tuple):
        packed, n_all = geno
        packed = np.asarray(packed)
        m, sub = packed.shape[0], (lambda lo, hi: (packed[lo:hi], int(n_all)))
    elif hasattr(geno, 'packed') and hasattr(geno, 'n'):
        packed, n_all = geno.packed, int(geno.n)
        m, sub = packed.shape[0], (lambda lo, hi: (packed[lo:hi], n_all))
    else:
        G = np.asarray(geno)
        if G.ndim != 2:
            raise ValueError('geno must be an (n, m) dosage matrix, a falconer.geno.Bed, or a '
                             '(packed, n) tuple')
        n_all, m = G.shape
        sub = (lambda lo, hi: G[:, lo:hi])
    if m < n_blocks:
        raise ValueError('n_blocks (%d) exceeds the number of sites (%d)' % (n_blocks, m))
    edges = np.linspace(0, m, n_blocks + 1).round().astype(np.int64)
    ops = [op_cls(sub(edges[b], edges[b + 1]), individuals=keep, n_threads=n_threads)
           for b in range(n_blocks)]
    return ops, int(n_all), int(m)


def _n_rows(geno):
    if isinstance(geno, tuple):
        return int(geno[1])
    if hasattr(geno, 'packed') and hasattr(geno, 'n'):
        return int(geno.n)
    return int(np.shape(geno)[0])


def fit_streaming(geno, y, X=None, *, grm_names=None, diagonal=False, n_probes=50, seed=0,
                  se='jackknife', n_blocks=100, add_intercept=True, covariate_names=None,
                  max_memory_gb=1.0, log=None, n_threads=1, se_probes=20):
    """Randomized Haseman-Elston regression from genotypes, without an n x n matrix.
    Returns an HEStreamResult (see the module docstring of falconer.he_stream).

    geno       genotypes of one component, or a list of them (one relationship matrix
               each, e.g. SNP partitions): a falconer.geno.Bed, a (packed, n) tuple with
               packed the (m, ceil(n/4)) uint8 SNP-major .bed body, or an (n, m) dosage
               matrix (missing NaN or negative).  K_k = Z_k Z_k' / m_k as in falconer.pca
    y          (n,) phenotype in original units; NaN = missing
    X          (n, c) covariates (and PCs) or None; an intercept is put in front unless
               add_intercept=False.  Linearly dependent columns are dropped
    grm_names  labels of the components (default grm1, grm2, ...)
    diagonal   False (default): distinct pairs only; True: also the squares (as he.fit)
    n_probes   random probes for tr(P K_a P K_k); the Monte Carlo noise shrinks as
               1/sqrt(n_probes)
    seed       seed of the probes (numpy default_rng)
    se         'jackknife' (default; over n_blocks blocks of sites), 'sandwich' (the Gaussian
               sandwich of he.fit from the fit's probes, plus their Monte Carlo variance; one
               more pass over the genotypes on (K + 1) se_probes columns) or None.  Prefer
               the sandwich in samples with close relatives (module docstring)
    se_probes  se='sandwich': how many of the fit's probes estimate the sandwich's traces
               (default 20, at most n_probes); recorded in result.se_probes
    n_blocks   contiguous site blocks (the jackknife units, and the unit of work)
    max_memory_gb  keep the per-block products for the jackknife (n (n_probes + c) doubles
               per block and component) when they fit, otherwise recompute them (one more
               matvec pass)
    log        callable for the progress lines (all lines also go to result.messages)
    n_threads  threads of the genotype kernel (None: all available)

    Individuals with a missing phenotype or covariate are dropped before the genotypes are
    standardized (frequencies from the individuals used); HEStreamResult.individuals gives
    the rows used."""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    if se not in ('jackknife', 'sandwich', None, 'none'):
        raise ValueError("se must be 'jackknife', 'sandwich' or None, got %r" % (se,))
    jackknife = se == 'jackknife'
    nt = int(n_threads) if n_threads else available_cpus()
    genos = list(geno) if isinstance(geno, list) else [geno]
    K = len(genos)
    if K == 0:
        raise ValueError('geno: no genotypes')
    comps = ['grm%d' % (i + 1) for i in range(K)] if grm_names is None else [str(v) for v in grm_names]
    if len(comps) != K:
        raise ValueError('grm_names must name each component')
    if len(set(comps)) != K:
        raise ValueError('the component names must be distinct: %s' % comps)
    n_all = _n_rows(genos[0])
    if any(_n_rows(g) != n_all for g in genos):
        raise ValueError('every genotype input must have the same individuals')
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or y.shape[0] != n_all:
        raise ValueError('y must be (n,) with one value per individual (%d), got shape %s'
                         % (n_all, y.shape))
    if X is None:
        X = np.zeros((n_all, 0))
        cnames = []
    else:
        X = np.asarray(X, dtype=np.float64)
        X = X[:, None] if X.ndim == 1 else X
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
    keep = np.flatnonzero(np.isfinite(y) & np.all(np.isfinite(X), axis=1))
    if len(keep) < n_all:
        say('%d of %d individuals have the phenotype and every covariate observed' % (len(keep), n_all))
    if len(keep) < 10:
        raise ValueError('there are <10 individuals in analysis.')
    n_blocks = int(n_blocks)
    if n_blocks < (2 if jackknife else 1):
        raise ValueError('n_blocks must be at least 2 for the jackknife')
    t0 = time.time()
    ops, n_sites_all = [], []
    for g in genos:
        o, _, m = _blocks_of(g, keep, n_blocks, nt)
        ops.append(o)
        n_sites_all.append(m)
    timing = dict(setup=time.time() - t0)
    return _fit_ops(ops, [dict(terms=[(k, k, 1.0)]) for k in range(K)], comps, y[keep], X[keep],
                    cnames, keep, diagonal=diagonal, n_probes=n_probes, seed=seed,
                    jackknife=jackknife, n_blocks=n_blocks, max_memory_gb=max_memory_gb,
                    say=say, msgs=msgs, timing=timing, t_start=t_start,
                    diagnostics=dict(n_snps=n_sites_all), sandwich=se == 'sandwich',
                    se_probes=se_probes)


def _fit_ops(ops, terms, comps, yk, Xk, cnames, individuals, *, diagonal, n_probes, seed,
             jackknife, n_blocks, max_memory_gb, say, msgs, timing, t_start, diagnostics=None,
             blas=1, store_dtype=np.float64, sandwich=False, se_probes=None):
    """The randomized HE fit on per-block operators `ops` and components `terms` (see
    `_streaming_fit`), packaged as an HEStreamResult.  yk (n,), Xk (n, c) the phenotype and
    every fixed-effect column (intercept included) of the individuals used; `individuals`
    their rows in the input.  BLAS runs on `blas` threads during the fit.  sandwich=True
    (with jackknife=False): standard errors from the randomized Gaussian sandwich
    (`_sandwich_streaming`) plus the Monte Carlo variance of the random traces."""
    K = len(comps)
    inout = import_tool('fastgreml', 'inout')
    from scipy.linalg import qr

    t0 = time.time()
    n = len(yk)
    Xk, cnames = inout.independent_columns(Xk, cnames, say)
    Q, _ = qr(Xk, mode='economic')
    timing = dict(timing or {})
    timing['setup'] = timing.get('setup', 0.0) + time.time() - t0
    # the dense steps are small next to the passes over the genotypes; BLAS threads spinning
    # between them would compete with the kernel's OpenMP threads (as in falconer.pca)
    with blas_threads(blas):
        out = _streaming_fit(ops, terms, Q, yk, diagonal=bool(diagonal), n_probes=n_probes,
                             seed=seed, jackknife=jackknife, max_memory_gb=max_memory_gb, say=say,
                             store_dtype=store_dtype, sandwich=sandwich, se_probes=se_probes)
    timing.update(out['timing'])
    theta, M, q, jk = out['theta'], out['M'], out['q'], out['jk']
    shares = _shares(theta)
    n_se = int(n_probes) if se_probes is None else int(min(max(1, se_probes), n_probes))
    if jackknife:
        f = (n_blocks - 1) / n_blocks

        def jcov(Zj):
            D = Zj - Zj.mean(axis=0)
            return f * D.T @ D

        cov, scov = jcov(jk), jcov(_shares(jk))
    elif sandwich:
        cov = out['cov_sandwich'] + out['cov_mc']
        tot = theta.sum()
        J = np.zeros((K + 2, K + 1))                      # d(shares, h2) / d(theta)
        J[:K + 1] = (np.eye(K + 1) - shares[:K + 1, None]) / tot
        J[K + 1] = (np.r_[np.ones(K), 0.0] - shares[K + 1]) / tot
        scov = J @ cov @ J.T
    else:
        cov, scov = np.full((K + 1, K + 1), np.nan), np.full((K + 2, K + 2), np.nan)
    shares_se = _sd(scov)
    n_sites = [int(v) for v in out['cnt']]
    diag = dict(condition=float(np.linalg.cond(M)), n_covariates=int(Q.shape[1]),
                kernel=bool(all(getattr(o, 'kernel', False) for ol in ops for o in ol)),
                jackknife_stored=out['stored'])
    if sandwich:
        # share of each variance that is Monte Carlo noise of the random traces
        with np.errstate(invalid='ignore', divide='ignore'):
            diag['se_mc_share'] = [float(v) for v in np.diag(out['cov_mc']) / np.diag(cov)]
    diag.update(diagnostics or {})
    res = HEStreamResult(
        components=list(comps), covariates=list(cnames), n=int(n), var=theta, var_se=_sd(cov),
        cov=cov, pve=shares[:K + 1], pve_se=shares_se[:K + 1], pve_cov=scov[:K + 1, :K + 1],
        h2=float(shares[K + 1]), h2_se=float(shares_se[K + 1]),
        se_method='jackknife' if jackknife else ('sandwich' if sandwich else 'none'),
        diagonal=bool(diagonal), M=M, q=q, se_probes=n_se if sandwich else 0,
        se_seed=seed if sandwich else None,
        n_blocks=n_blocks if jackknife else 0, jackknife=jk, individuals=individuals,
        messages=msgs, diagnostics=diag, n_probes=int(n_probes), seed=seed, n_sites=n_sites)
    say('randomized Haseman-Elston regression (%s), n = %d, %d probes (seed %s), standard errors: %s'
        % ('with the squares' if diagonal else 'distinct pairs', n, int(n_probes), seed,
           'jackknife over %d blocks of sites' % n_blocks if jackknife else
           ('sandwich from %d of the probes' % n_se if sandwich else 'none')))
    for e in res.table():
        say('  %-24s %12.6g  (se %.4g)' % (e.name, e.estimate, e.se))
    res.timing = dict(timing, total=time.time() - t_start)
    return res


def _prep_y_X(n_all, y, X, add_intercept, covariate_names, say):
    """Validate y and X, prepend intercept if requested, and return (keep, y, X, cnames)."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or y.shape[0] != n_all:
        raise ValueError('y must be (n,) with one value per individual (%d), got shape %s'
                         % (n_all, y.shape))
    if X is None:
        X = np.zeros((n_all, 0))
        cnames = []
    else:
        X = np.asarray(X, dtype=np.float64)
        X = X[:, None] if X.ndim == 1 else X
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
    keep = np.flatnonzero(np.isfinite(y) & np.all(np.isfinite(X), axis=1))
    if len(keep) < n_all:
        say('%d of %d individuals have the phenotype and every covariate observed' % (len(keep), n_all))
    if len(keep) < 10:
        raise ValueError('there are <10 individuals in analysis.')
    return keep, y, X, cnames


def fit_dominance(geno, y, X=None, *, with_additive=True, grm_names=None, diagonal=False,
                  n_probes=50, seed=0, se='jackknife', n_blocks=100, add_intercept=True,
                  covariate_names=None, max_memory_gb=1.0, log=None, n_threads=1, se_probes=20):
    """Streaming randomized dominance (or joint additive + dominance) Haseman-Elston
    regression directly from genotypes via `grm.DominanceOperator` backed by `falconer.bedops`,
    without forming any n x n GRM.

    At each polymorphic SNP j with counted-allele frequency p_j, the dominance operator uses
    the orthogonal lookup table [-p_j/(1-p_j), 1, -(1-p_j)/p_j] for dosages (0, 1, 2) and 0
    for missing calls, matching `falconer.grm.dominance`.  When `with_additive=True` (default),
    fits K_A = Z_A Z_A'/M and K_D = Z_D Z_D'/M jointly (estimating h2_A, h2_D, and var_e in
    O(n m B) time and O(n B) working RAM); when `with_additive=False`, fits K_D alone.

    Returns an HEStreamResult with component names ['add', 'dom'] (or ['dom']) by default."""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    if se not in ('jackknife', 'sandwich', None, 'none'):
        raise ValueError("se must be 'jackknife', 'sandwich' or None, got %r" % (se,))
    jackknife = se == 'jackknife'
    nt = int(n_threads) if n_threads else available_cpus()
    K = 2 if with_additive else 1
    default_names = ['add', 'dom'] if with_additive else ['dom']
    comps = list(default_names) if grm_names is None else [str(v) for v in grm_names]
    if len(comps) != K:
        raise ValueError('grm_names must name each of the %d component(s)' % K)
    if len(set(comps)) != K:
        raise ValueError('the component names must be distinct: %s' % comps)
    n_all = _n_rows(geno)
    keep, y, X, cnames = _prep_y_X(n_all, y, X, add_intercept, covariate_names, say)
    n_blocks = int(n_blocks)
    if n_blocks < (2 if jackknife else 1):
        raise ValueError('n_blocks must be at least 2 for the jackknife')

    t0 = time.time()
    ops, n_sites_all = [], []
    if with_additive:
        oa, _, m_a = _blocks_of(geno, keep, n_blocks, nt, op_cls=Standardized)
        ops.append(oa)
        n_sites_all.append(m_a)
    od, _, m_d = _blocks_of(geno, keep, n_blocks, nt, op_cls=DominanceOperator)
    ops.append(od)
    n_sites_all.append(m_d)
    timing = dict(setup=time.time() - t0)
    return _fit_ops(ops, [dict(terms=[(k, k, 1.0)]) for k in range(K)], comps, y[keep], X[keep],
                    cnames, keep, diagonal=diagonal, n_probes=n_probes, seed=seed,
                    jackknife=jackknife, n_blocks=n_blocks, max_memory_gb=max_memory_gb,
                    say=say, msgs=msgs, timing=timing, t_start=t_start,
                    diagnostics=dict(n_snps=n_sites_all, model='additive_dominance' if with_additive else 'dominance'),
                    sandwich=se == 'sandwich', se_probes=se_probes)


def fit_additive_dominance(geno, y, X=None, *, grm_names=None, diagonal=False, n_probes=50,
                           seed=0, se='jackknife', n_blocks=100, add_intercept=True,
                           covariate_names=None, max_memory_gb=1.0, log=None, n_threads=1,
                           se_probes=20):
    """Joint streaming randomized additive + dominance Haseman-Elston regression (equivalent to
    `fit_dominance(..., with_additive=True)`)."""
    return fit_dominance(geno, y, X, with_additive=True, grm_names=grm_names, diagonal=diagonal,
                         n_probes=n_probes, seed=seed, se=se, n_blocks=n_blocks,
                         add_intercept=add_intercept, covariate_names=covariate_names,
                         max_memory_gb=max_memory_gb, log=log, n_threads=n_threads,
                         se_probes=se_probes)


def fit_dgrm(geno, y, X=None, *, method='between_chroms', chrom=None, with_grm=True,
             grm_names=None, diagonal=False, n_probes=50, diag_probes=None, seed=0,
             se='sandwich', add_intercept=True, covariate_names=None, max_memory_gb=1.0,
             log=None, n_threads=1, se_probes=20):
    """Streaming randomized DGREML (disequilibrium Haseman-Elston regression, Zhang et al.
    2025) directly from genotypes via `grm.DGRMOperator` backed by `falconer.bedops`.

    Matches `he.fit(grm.dgrm(geno, method=method, chrom=chrom, with_grm=with_grm), y, X)` in
    O(n m B) time and O(n B) working RAM (< 2 GB at n = 100k vs 240 GB dense `grm.dgrm`).

    method       'between_chroms' (default) or 'genome_wide'
    chrom        (m,) chromosome labels (default: Bed .bim CHR; required for 'between_chroms')
    with_grm     True (default): fit [grm, dgrm] jointly; False: fit [dgrm] alone
    n_probes     Rademacher probes for tr(P K_a P K_b) (default 50)
    diag_probes  independent Rademacher probes for diag(D) and tr(D) normalization
                 (default max(n_probes, 100))
    se           'sandwich' (default; randomized Gaussian sandwich + MC variance) or None
    se_probes    probes used for the sandwich traces (default 20, capped at n_probes)

    Returns an HEStreamResult."""
    from scipy.linalg import qr
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    if se not in ('sandwich', None, 'none'):
        raise ValueError("fit_dgrm: se must be 'sandwich' or None, got %r" % (se,))
    sandwich = se == 'sandwich'
    B = int(n_probes)
    if B < 1:
        raise ValueError('n_probes must be positive')
    Bd = max(B, 100) if diag_probes is None else int(diag_probes)
    if Bd < 1:
        raise ValueError('diag_probes must be positive')
    nt = int(n_threads) if n_threads else available_cpus()
    K = 2 if with_grm else 1
    default_names = ['grm', 'dgrm'] if with_grm else ['dgrm']
    comps = list(default_names) if grm_names is None else [str(v) for v in grm_names]
    if len(comps) != K:
        raise ValueError('grm_names must name each of the %d component(s)' % K)
    if len(set(comps)) != K:
        raise ValueError('the component names must be distinct: %s' % comps)

    n_all = _n_rows(geno)
    keep, y, X, cnames = _prep_y_X(n_all, y, X, add_intercept, covariate_names, say)
    t0 = time.time()
    op = DGRMOperator(geno, method=method, chrom=chrom, individuals=keep, n_threads=nt)
    inout = import_tool('fastgreml', 'inout')
    yk = y[keep]
    Xk, cnames = inout.independent_columns(X[keep], cnames, say)
    Q, _ = qr(Xk, mode='economic')
    n, c = len(yk), Q.shape[1]
    timing = dict(setup=time.time() - t0)

    # Independent RNG streams for (1) diag/trace normalization and (2) moment probes
    ss = np.random.SeedSequence(seed)
    s_diag, s_mom = ss.spawn(2)
    with blas_threads(1):
        t0 = time.time()
        d_D, scale = op.estimate_diag_and_trace(n_probes=Bd, seed=s_diag)
        d_K = op.exact_diag_S() / float(op.m_poly) if with_grm else None
        timing['diag'] = time.time() - t0

        t0 = time.time()
        rng = np.random.default_rng(s_mom)
        Zp = rng.integers(0, 2, size=(n, B)).astype(np.float64) * 2.0 - 1.0
        W = Zp - Q @ (Q.T @ Zp)
        r = yk - Q @ (Q.T @ yk)
        R = np.ascontiguousarray(np.column_stack([W, Q, r]))

        def apply_all(V):
            if with_grm:
                DV, KV = op.matvec(V, return_K=True)
                return np.stack([KV, DV], axis=0)
            return op.matvec(V, return_K=False)[None, :, :]

        KR_all = apply_all(R)                              # (K, n, B + c + 1)
        timing['passes'] = time.time() - t0

        KW = KR_all[:, :, :B]
        KQ = KR_all[:, :, B:B + c]
        Kr = KR_all[:, :, B + c]
        QKW = [Q.T @ KW[k] for k in range(K)]
        QKQ = [Q.T @ KQ[k] for k in range(K)]

        M = np.zeros((K + 1, K + 1))
        q = np.zeros(K + 1)
        for a in range(K):
            for k in range(a, K):
                t = (np.vdot(KW[a], KW[k]) - np.vdot(QKW[a], QKW[k])) / float(B)
                M[a, k] = M[k, a] = t
        tr_raw = ([float(d_K.sum()), op.between_share * float(n)] if with_grm
                  else [op.between_share * float(n)])
        trPK = np.array([tr_raw[k] - float(np.trace(QKQ[k])) for k in range(K)])
        M[:K, K] = trPK
        M[K, :K] = trPK
        M[K, K] = float(n - c)
        for k in range(K):
            q[k] = float(r @ Kr[k])
        q[K] = float(r @ r)

        d_arr = None
        if not diagonal:
            d_arr = np.stack([d_K, d_D], axis=0) if with_grm else d_D[None, :]
            pdiag = [d_arr[k] - 2.0 * np.sum(Q * KQ[k], axis=1) + np.sum((Q @ QKQ[k]) * Q, axis=1)
                     for k in range(K)] + [1.0 - np.sum(Q * Q, axis=1)]
            rr2 = r * r
            for a in range(K):
                M[a] -= [float(d_arr[a] @ p) for p in pdiag]
                q[a] -= float(d_arr[a] @ rr2)
            # Remove quadratic plug-in bias E[hat_d_D^2] - d_D^2 = Var(hat_d_D) from M[d_idx, d_idx]
            d_idx = K - 1
            M[d_idx, d_idx] += float(np.sum(op.diag_X_var)) * (scale ** 2)
        theta = np.linalg.solve(M, q)

        cov_sw = cov_mc = None
        if sandwich:
            t0 = time.time()
            cov_sw, cov_mc = _sandwich_from_apply(apply_all, K, Q, W, KW, d_arr, theta, M,
                                                  bool(diagonal), max_memory_gb, se_probes=se_probes)
            timing['sandwich'] = time.time() - t0

    shares = _shares(theta)
    n_se = int(B) if se_probes is None else int(min(max(1, se_probes), B))
    if sandwich:
        cov = cov_sw + cov_mc
        tot = theta.sum()
        J = np.zeros((K + 2, K + 1))
        J[:K + 1] = (np.eye(K + 1) - shares[:K + 1, None]) / tot
        J[K + 1] = (np.r_[np.ones(K), 0.0] - shares[K + 1]) / tot
        scov = J @ cov @ J.T
    else:
        cov = np.full((K + 1, K + 1), np.nan)
        scov = np.full((K + 2, K + 2), np.nan)
    shares_se = _sd(scov)
    diag = dict(condition=float(np.linalg.cond(M)), n_covariates=int(c), kernel=bool(op.kernel),
                method=method, between_share=float(op.between_share), trace_scale=float(scale),
                diag_probes=int(Bd), n_snps=[int(op.m)] * K)
    if sandwich:
        with np.errstate(invalid='ignore', divide='ignore'):
            diag['se_mc_share'] = [float(v) for v in np.diag(cov_mc) / np.diag(cov)]
    res = HEStreamResult(
        components=list(comps), covariates=list(cnames), n=int(n), var=theta, var_se=_sd(cov),
        cov=cov, pve=shares[:K + 1], pve_se=shares_se[:K + 1], pve_cov=scov[:K + 1, :K + 1],
        h2=float(shares[K + 1]), h2_se=float(shares_se[K + 1]),
        se_method='sandwich' if sandwich else 'none',
        diagonal=bool(diagonal), M=M, q=q, se_probes=n_se if sandwich else 0,
        se_seed=seed if sandwich else None,
        n_blocks=0, jackknife=None, individuals=keep,
        messages=msgs, diagnostics=diag, n_probes=int(B), seed=seed, n_sites=[int(op.m_poly)] * K)
    say('streaming randomized DGREML (%s, %s), n = %d, %d probes (seed %s), standard errors: %s'
        % (method, 'with the squares' if diagonal else 'distinct pairs', n, B, seed,
           'sandwich from %d of the probes' % n_se if sandwich else 'none'))
    for e in res.table():
        say('  %-24s %12.6g  (se %.4g)' % (e.name, e.estimate, e.se))
    res.timing = dict(timing, total=time.time() - t_start)
    return res
