r"""Capped-neighborhood solves and their cross-target covariance (design section 8.6; task FI-7).

A group of the Gaussian engine (`_gaussian._groups`) with more than `max_component` genotyped
nodes is not solved jointly: each of its targets $t$ is solved on its own conditioning set
$A_t$, its couple's genotyped children and genotyped parents plus the genotyped relatives within
the degree cap of any child.  This module adds the two pieces of the dense-cohort path.

**The cap** (`cap_groups`).  A set larger than `max_relatives` keeps the representative child
and the `max_relatives - 1` other members of highest $\bar s_\ell=\mathrm{Cov}(T_t,g_\ell)$
($\phi_{M\ell}+\phi_{F\ell}$, from the moment tables on a `StructureGraph`, from the pedigree
otherwise; ties by node).  Parents and children have the largest $\bar s$, so they are dropped
last.  The predictor is the best linear predictor for the kept set,
$$w_t=K_{A_tA_t}^{-1}s_t^{(A_t)},\qquad\tau^2_t=V_t-w_t^\top s_t^{(A_t)},$$
so cost is linear in the number of targets, with no global pedigree.

**Two conditioning sets** (`two_set_pcov`).  Two targets solved on different sets have
prediction errors $e_t=T_t-w_t^\top g_{A_t}$ whose covariance is not the single-set
$M-SK^{-1}S^\top$.  With $s_{t'}^{(A_t)}=\mathrm{Cov}(T_{t'},g_{A_t})$ and $M_{tt'}=
\mathrm{Cov}(T_t,T_{t'})$, in $\sigma^2$ units,
$$P_{tt'}=M_{tt'}-w_t^\top s_{t'}^{(A_t)}-w_{t'}^\top s_t^{(A_{t'})}
+w_t^\top K_{A_tA_{t'}}\,w_{t'} .$$
With $A_t=A_{t'}$ it reduces to the single-set formula, and with $t=t'$ to $\tau^2_t$.  It is
evaluated for the pairs whose genotyped children are within the degree cap of each other
(`neighbor_pairs`), which keeps $P$ sparse; pairs further apart are taken as 0.  The plans read
these pairs off the uncapped sets that `_groups` already built (`set_pairs`: a child of one
target in the other's set), so the relatives search, the costly step on a deep pedigree, runs
once.

The entries are computed as sparse products over all pairs at once:
  * on a `StructureGraph` (the moment tables, expected kinship), with $W$ the weights of the
    neighborhood targets over genotyped nodes, $S$ their $\bar s$ with every genotyped node
    (`couple_relative`), $\bar K=2\bar\Phi$ among genotyped nodes (`kinship_expected`) and $M$
    from `couple_couple`:
    $P_{tt'}=M_{tt'}-(WS^\top)_{tt'}-(SW^\top)_{tt'}+(W\bar KW^\top)_{tt'}$;
  * on a pedigree, from the error coefficients $c_t=\tfrac12(e_{M_t}+e_{F_t})-w_t$ over nodes
    and Henderson's $K=LDL^\top$: $P_{tt'}=(c_t^\top L)D(L^\top c_{t'})$.  A phantom parent of
    proband $i$ (an unknown parent; $\phi(\text{phantom},x)=L_{xi}/4$) is an extra founder
    column of $L$ with $L_{x,\text{ph}}=\tfrac12L_{xi}$, its unit variance taken out of $i$'s
    Mendelian term ($D_i-\tfrac14$), which leaves every other covariance unchanged;
  * in realized mode (`kinship='realized'`), pair by pair on the union of the two sets with the
    realized moments of `_structure._realize`; a pair with a target whose own solve was
    repaired (`mendel_bound` and the others) is left out and counted
    (`pcov_offdiag_skipped_repaired`).
"""
import numpy as np
import scipy.sparse as sp

__all__ = ['cap_groups', 'neighbor_pairs', 'set_pairs', 'two_set_pcov', 'pair_dot',
           'pedigree_score', 'structure_score']

_PAIR_CHUNK = 1 << 15


# ---- the cap -----------------------------------------------------------------------------------

def cap_groups(groups, rep, score, max_relatives):
    """Cap the neighborhood sets of `groups` (a list of (obs, ts, solver) from
    `_gaussian._groups`) at `max_relatives` members: the representative child `rep[t]` always,
    then the members of highest score.  `score(t, nodes)` gives $\bar s$ of target t[k] with
    node nodes[k] (arrays).  Returns (groups, number of sets capped)."""
    if max_relatives is None:
        return groups, 0
    cap = int(max_relatives)
    if cap < 1:
        raise ValueError('max_relatives must be at least 1')
    big = [g for g, (obs, ts, how) in enumerate(groups)
           if how == 'neighborhood' and obs.size > cap]
    if not big:
        return groups, 0
    tt = np.concatenate([np.full(groups[g][0].size, int(groups[g][1][0])) for g in big])
    xx = np.concatenate([groups[g][0] for g in big])
    sc = np.asarray(score(tt, xx), dtype=np.float64)
    out = list(groups)
    off = 0
    for g in big:
        obs, ts, how = groups[g]
        s = sc[off:off + obs.size]
        off += obs.size
        t = int(ts[0])
        r = obs == rep[t]
        # the representative first, then by descending s-bar, then by node
        o = np.lexsort((obs, -s, ~r))
        out[g] = (np.sort(obs[o[:cap]]), ts, how)
    return out, len(big)


def pedigree_score(fam, tg):
    r"""`score` of `cap_groups` on a pedigree graph: $\phi_{M\ell}+\phi_{F\ell}$, a phantom
    parent of proband $i$ giving $L_{\ell i}/4$."""
    def score(t, x):
        out = np.zeros(t.size)
        for side in (0, 1):
            s = tg.slots[t, side]
            real = s >= 0
            if real.any():
                out[real] += fam.kinship(s[real], x[real])
            if (~real).any():
                L = fam.henderson.L
                out[~real] += 0.25 * np.asarray(L[x[~real], tg.rep[t[~real]]]).ravel()
        return out
    return score


def structure_score(fam, tg):
    r"""`score` of `cap_groups` on a StructureGraph: $\bar s$ from `couple_relative`."""
    def score(t, x):
        return fam.cross_pairs(fam.couple_id[tg.couple[t]], fam.row[x])
    return score


# ---- which pairs ----------------------------------------------------------------------------------

def neighbor_pairs(fam, kids, degree):
    """Pairs (a, b), a < b, of the targets whose genotyped children are within `degree` of
    each other (or shared).  `kids` is a list over targets of their genotyped child nodes."""
    nt = len(kids)
    if nt < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    sizes = np.array([k.size for k in kids], dtype=np.int64)
    allk = np.concatenate(kids).astype(np.int64)
    own = np.repeat(np.arange(nt, dtype=np.int64), sizes)
    owner = np.full(fam.n_nodes, -1, dtype=np.int64)
    owner[allk] = own
    rel = fam.relatives(allk, int(degree), min_degree=1, genotyped_only=True)
    q = np.repeat(own, np.diff(rel.indptr))
    other = owner[rel.nodes]
    keep = (other >= 0) & (other != q)
    a, b = np.minimum(q[keep], other[keep]), np.maximum(q[keep], other[keep])
    key = np.unique(a * nt + b)
    return key // nt, key % nt



def set_pairs(n_nodes, sets, kids):
    """Pairs (a, b), a < b, of the targets one of whose genotyped children lies in the other's
    uncapped neighborhood set (`sets[k]`, as `_groups` built it; `kids[k]` the target's
    genotyped child nodes).  The sets hold every genotyped relative within the degree cap of a
    child, so these are the pairs of `neighbor_pairs` without a second relatives search; they
    also hold the target's genotyped parents and its other children, which adds a pair only
    where a parent or child is listed at degree 0 (an MZ twin, or a parent in a highly inbred
    line), where the two-set entry is just as exact."""
    nt = len(sets)
    if nt < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)

    def indicator(xs):
        r = np.repeat(np.arange(nt, dtype=np.int64), [x.size for x in xs])
        c = np.concatenate(xs).astype(np.int64)
        return sp.csr_matrix((np.ones(r.size), (r, c)), shape=(nt, n_nodes))

    X = (indicator(sets) @ indicator(kids).T).tocoo()
    keep = X.row != X.col
    a = np.minimum(X.row[keep], X.col[keep]).astype(np.int64)
    b = np.maximum(X.row[keep], X.col[keep]).astype(np.int64)
    key = np.unique(a * nt + b)
    return key // nt, key % nt

# ---- sparse pieces --------------------------------------------------------------------------------

def pair_dot(A, B, a, b, D=None):
    """sum_j A[a_k, j] D_j B[b_k, j] for each pair k (CSR A and B with the same columns)."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    out = np.empty(a.size)
    if D is not None:
        A = (A @ sp.diags(D)).tocsr()
    for s in range(0, a.size, _PAIR_CHUNK):
        x = A[a[s:s + _PAIR_CHUNK]].multiply(B[b[s:s + _PAIR_CHUNK]])
        out[s:s + _PAIR_CHUNK] = np.asarray(x.sum(axis=1)).ravel()
    return out


def _rows_csr(n_rows, n_cols, nodes, weights, col):
    """CSR (n_rows, n_cols) with row k holding weights[k] at columns col[nodes[k]]."""
    r = np.repeat(np.arange(n_rows, dtype=np.int64), [x.size for x in nodes])
    c = col[np.concatenate(nodes)] if r.size else np.zeros(0, np.int64)
    v = np.concatenate(weights) if r.size else np.zeros(0)
    M = sp.csr_matrix((v, (r, c)), shape=(n_rows, n_cols))
    M.sum_duplicates()
    M.sort_indices()
    return M


def _structure_pairs(fam, cid, nodes, weights, a, b):
    """Two-set P at pairs (a, b) on a StructureGraph, expected moments (module docstring)."""
    gn = np.flatnonzero(fam.genotyped)
    col = np.full(fam.n_nodes, -1, dtype=np.int64)
    col[gn] = np.arange(gn.size)
    nt = len(nodes)
    W = _rows_csr(nt, gn.size, nodes, weights, col)
    S = fam._cr[fam._cpos[cid]][:, fam.row[gn]].tocsr()
    S.sort_indices()
    K = (2.0 * fam._phi_csr[gn][:, gn]).tocsr()
    M, _ = fam._ccov.find(cid[a], cid[b])
    x1 = pair_dot(W, S, a, b)
    x2 = pair_dot(S, W, a, b)
    # (W K) only for the targets on the left of a pair
    ua, ia = np.unique(a, return_inverse=True)
    WK = (W[ua] @ K).tocsr()
    y = pair_dot(WK, W, ia.ravel(), b)
    return M - x1 - x2 + y


def _pedigree_pairs(fam, slots, rep, nodes, weights, a, b):
    """Two-set P at pairs (a, b) on a pedigree graph, P = (C L') D' (C L')' (module
    docstring), phantom parents as extra founder columns."""
    hd = fam.henderson
    L, D = hd.L, hd.D
    N = fam.n_nodes
    nt = len(nodes)
    ph_t, ph_side = np.nonzero(slots < 0)
    nph = ph_t.size
    # L' = [L, L[:, rep of each phantom] / 2] over real rows; phantom rows are e_ph
    Lph = (0.5 * L[:, rep[ph_t]]).tocsr() if nph else sp.csr_matrix((N, 0))
    Lx = sp.vstack([sp.hstack([L, Lph]),
                    sp.hstack([sp.csr_matrix((nph, N)), sp.identity(nph)])]).tocsr()
    Dx = np.concatenate([D, np.ones(nph)])
    if nph:
        np.subtract.at(Dx, rep[ph_t], 0.25)
    # coefficients c_t over the extended nodes: +1/2 at each slot, -w at the set
    col = np.arange(N + nph, dtype=np.int64)
    sl = slots.copy()
    sl[ph_t, ph_side] = N + np.arange(nph)
    rows = [np.concatenate([sl[k], nodes[k]]) for k in range(nt)]
    vals = [np.concatenate([[0.5, 0.5], -np.asarray(weights[k])]) for k in range(nt)]
    C = _rows_csr(nt, N + nph, rows, vals, col)
    F = (C @ Lx).tocsr()
    F.sort_indices()
    return pair_dot(F, F, a, b, D=Dx)


def two_set_pcov(fam, tg, ts, nodes, weights, a, b, structure):
    """Off-diagonal P_{tt'} of neighborhood targets at the pairs (a, b) (positions in `ts`,
    the targets' indices into `tg`), from each target's set `nodes[k]` and weights
    `weights[k]` (expected moments; see the module docstring)."""
    if not a.size:
        return np.zeros(0)
    if structure:
        cid = fam.couple_id[tg.couple[ts]]
        return _structure_pairs(fam, cid, nodes, weights, a, b)
    return _pedigree_pairs(fam, tg.slots[ts], tg.rep[ts], nodes, weights, a, b)
