"""The Gaussian engine, precision form (design sections 5.4 and 6; task FI-3b).

Model.  In $\\sigma$ units ($\\sigma^2 = 2p(1-p)$ per SNP) the centered genotypes $x$ of a
pedigree are jointly Gaussian with $\\mathrm{Var}(x) = A = 2\\Phi$, and Henderson's inverse
$Q = A^{-1} = (I - \\Pi)^\\top D^{-1} (I - \\Pi)$ is sparse: it links each node to its parents,
its children and its mates with a common child.  Partitioning the nodes into latent $L$ and
observed $O$,
$$\\mathbb E[x_L \\mid x_O] = -Q_{LL}^{-1} Q_{LO}\\, x_O, \\qquad
  \\mathrm{Var}(x_L \\mid x_O) = Q_{LL}^{-1} = Z .$$
This is the covariance form's BLUP on the whole pedigree component (glaive with no degree
cap): the two forms give the same weights, $\\tau^2$ and $P$, which is a unit test.  Latent
nodes are the ungenotyped ones, genotyped nodes masked for validation, and *phantom* parents
(an unknown parent of a proband: a founder whose only child is the proband, made explicit
here so that its target $T = (G_m + G_f)/2$ has a node to sit on; this leaves the law of every
other node unchanged).

Factorization.  $Q_{LL}$ is block diagonal over the connected components of its graph
(latent nodes linked through latent nodes); conditioning on $O$ makes the posterior of
different components independent, so $P$ is exactly zero between them.  Components are
grouped into batches of at most `MAX_BATCH` latent nodes (a component larger than that is a
batch of its own) and each batch is factored once with SuperLU (`scipy.sparse.linalg.splu`),
with a symmetric fill-reducing ordering and no pivoting, so that
$\\Pi_b Q_b \\Pi_b^\\top = L D L^\\top$ with $L$ unit lower triangular (`LDL`).  A block of SNPs
is then a sparse product $Q_{LO} x_O$ plus triangular solves with one right-hand side per
SNP: linear in pedigree size (`PrecisionSystem.mean`).

Selected inverse (review S8).  The entries of $Z$ needed for posterior variances (each
node's $Z_{vv}$ and, for a couple, $Z_{mm}, Z_{ff}, Z_{mf}$) all lie on the sparsity pattern
of the factor: mates with a child are adjacent in $Q$.  Takahashi's recurrences return
exactly the entries of $Z$ on that pattern, at about the cost of the factorization: for
columns $j$ from last to first, with $\\mathcal S_j$ the strictly lower pattern of column $j$
of $L$ and $\\ell = L_{\\mathcal S_j, j}$,
$$Z_{\\mathcal S_j, j} = -Z_{\\mathcal S_j \\mathcal S_j}\\, \\ell, \\qquad
  Z_{jj} = 1/d_j - \\ell^\\top Z_{\\mathcal S_j, j} .$$
Every entry the recurrence reads is on the pattern when the pattern is the symbolic
(elimination-tree) fill, which `_symbolic` computes; the numeric values of $L$ come from
SuperLU.  The columns of one depth of the elimination tree depend only on their ancestors,
so a depth is one vectorized step (`_takahashi`).  scipy has no selected inverse and
CHOLMOD is not required: this is the NumPy implementation the design asks for.  Dense
inverses are the test oracle.

Off-pattern entries (the posterior covariance between two parents of different couples,
needed for $P$ over targets, and the weights $W$ of a `LinearPlan`) come from solves with one
right-hand side per wanted column, $Z_{:,S} = Q_{LL}^{-1} E_S$, batch by batch
(`PrecisionSystem.inverse_columns`).  The weights of latent nodes $S$ are
$B_S = -Z_{S,:} Q_{LO}$: non-zero only on the observed boundary of each node's latent
component (its Markov blanket), so $W$ is sparse.

Node targets at scale (task F4).  In a large looped pedigree (a closed population over many
generations) $Q_{LL}$ is one latent component whose fill-reducing order ends in a dense root
separator of thousands of columns; Takahashi's recurrences then cost of order $k^3$ for a
separator of $k$ columns, and per-SNP solves over the whole factor cost its stored entries
per SNP.  For a few nodes in such a batch, `node_plan` instead takes one solve per node,
$Z_{:,v} = Q_{LL}^{-1} e_v$, which gives $\\tau^2_v = Z_{vv}$, $P$ among the nodes and the
weights $B_v = -Z_{v,:} Q_{LO}$ on the batch's observed boundary; the mean of an SNP block is
then the product $B\\, x_O$ (`PrecisionSystem.target_columns`).  More nodes take $\\tau^2$ and
$P$ from those solves and the mean from solves per SNP block.  The choice is per batch, by
the least work over the SNPs (`node_plan`, solver 'auto'); all give the same values to
rounding.

Public names: `LDL`, `SelectedInverse`, `selected_inverse`, `PrecisionSystem`,
`precision_plan` (the parental plan, a `GaussianPlan` with solver 'precision'),
`NodePlan`, `node_plan` and `impute_nodes` (arbitrary pedigree nodes, design section 6).
"""
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from ._gaussian import GaussianPlan, targets_of
from ._plan import accuracy, assemble, node_entries, parent_moments

__all__ = ['LDL', 'SelectedInverse', 'selected_inverse', 'PrecisionSystem', 'precision_plan',
           'NodePlan', 'node_plan', 'impute_nodes', 'MAX_BATCH']

MAX_BATCH = 4000                # latent nodes per factorization batch (a bigger component: its own)
_RHS_BYTES = 1 << 27            # budget of a dense block of right-hand sides
_BLOCK_BYTES = 1 << 27          # budget of the per-block working arrays of impute_nodes
_DENSE_TAIL_MIN = 64           # a trailing clique at least this long is inverted densely ...
_DENSE_TAIL_MAX = 4000         # ... up to this many columns (k^2 doubles)
_PAIR_BUDGET = 1 << 22         # Z entries read per vectorized step of Takahashi's recurrence
_ZERO_TOL = 1e-10               # SuperLU entries outside the symbolic pattern must be this small
_W_EPS = 1e-12                  # weights at or below this are dropped from W (as _gaussian)
_N_REL_EPS = 1e-8               # a relative counts as used above this weight (as _gaussian)
_NODE_COVARIANCE_MAX = 2000     # observed nodes per component for impute_nodes(form='covariance')
_READ_COST = 100                # a read of Takahashi's recurrence, in factor entries of a solve
_W_DENSE = 0.25                 # impute_nodes applies W densely above this density ...
_W_DENSE_BYTES = 1 << 30        # ... up to this size
_W_MAX_ENTRIES = 1 << 26        # node_plan(solver='auto') keeps weights up to this many entries
_N_SNPS_DEFAULT = 10000         # SNPs node_plan(solver='auto') plans for when not told
_NODE_SOLVERS = ('auto', 'weights', 'columns', 'takahashi')


# ---- symbolic factorization and Takahashi's recurrences ---------------------------------------

def _symbolic(B):
    """Elimination tree and strictly lower pattern of the Cholesky factor of a symmetric
    matrix B (any stored pattern, read as symmetric).  Returns (parent, indptr, indices): the
    tree (-1 at a root) and the pattern in CSC layout, rows sorted within each column."""
    B = sp.csc_matrix(B)
    B.sort_indices()
    n = B.shape[0]
    bp, bi = B.indptr, B.indices
    parent = [-1] * n
    anc = [-1] * n
    for k in range(n):                                  # Liu's algorithm, path compression
        for i in bi[bp[k]:bp[k + 1]].tolist():
            while i != -1 and i < k:
                nxt = anc[i]
                anc[i] = k
                if nxt == -1:
                    parent[i] = k
                i = nxt
    parent = np.asarray(parent, dtype=np.int64)
    kids = [[] for _ in range(n)]
    for c in np.flatnonzero(parent >= 0).tolist():
        kids[int(parent[c])].append(c)
    pats = [None] * n
    for j in range(n):
        col = bi[bp[j]:bp[j + 1]]
        parts = [col[col > j]]
        for c in kids[j]:
            pc = pats[c]
            parts.append(pc[pc > j])
        pats[j] = parts[0] if len(parts) == 1 else np.unique(np.concatenate(parts))
    cnt = np.fromiter((p.size for p in pats), dtype=np.int64, count=n)
    indptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    indices = (np.concatenate(pats).astype(np.int64) if n and indptr[-1]
               else np.zeros(0, dtype=np.int64))
    return parent, indptr, indices


def _tree_depth(parent):
    """Depth of each node of a forest whose parents have larger indices (0 at a root)."""
    par = parent.tolist()
    depth = [0] * len(par)
    for j in range(len(par) - 1, -1, -1):
        if par[j] >= 0:
            depth[j] = depth[par[j]] + 1
    return np.asarray(depth, dtype=np.int64)


def _dense_tail(cnt, n):
    """Length of the trailing clique of the pattern: the last k columns whose strictly lower
    patterns are complete (column n - 1 - i holds i entries)."""
    k = 0
    while k < n and k < _DENSE_TAIL_MAX and cnt[n - 1 - k] == k:
        k += 1
    return k if k >= _DENSE_TAIL_MIN else 0


def _takahashi(parent, indptr, indices, lval, d):
    """Entries of $Z = (L D L^\\top)^{-1}$ on the pattern (indptr, indices) of the unit lower
    factor L (strictly lower values `lval`) and its diagonal: (z, zdiag).

    The trailing clique (the root block of a looped pedigree, which a fill-reducing order puts
    last), when it has at least `_DENSE_TAIL_MIN` columns, is inverted densely:
    $Z_{22} = L_{22}^{-\\top} D_2^{-1} L_{22}^{-1}$ depends on the trailing block of L only, and
    entries read from it are then plain indexing.  The other columns take one vectorized step
    per depth of the elimination tree, roots first, in chunks of at most `_PAIR_BUDGET` reads
    (module docstring)."""
    n = d.size
    nnz = indices.size
    cnt = np.diff(indptr)
    col_of = np.repeat(np.arange(n, dtype=np.int64), cnt)
    keys = col_of * n + indices
    z = np.zeros(nnz)
    zd = np.zeros(n)
    if n == 0:
        return z, zd
    k_t = _dense_tail(cnt, n)
    n0 = n - k_t
    Zt = None
    if k_t:
        from scipy.linalg import solve_triangular
        tail = col_of >= n0
        L22 = np.eye(k_t)
        L22[indices[tail] - n0, col_of[tail] - n0] = lval[tail]
        Li = solve_triangular(L22, np.eye(k_t), lower=True, unit_diagonal=True)
        Zt = Li.T @ (Li / d[n0:, None])
        Zt = 0.5 * (Zt + Zt.T)
        z[tail] = Zt[indices[tail] - n0, col_of[tail] - n0]
        zd[n0:] = np.diag(Zt)
    depth = _tree_depth(parent)[:n0]
    order = np.argsort(depth, kind='stable')
    bounds = np.flatnonzero(np.diff(depth[order])) + 1
    for level in np.split(order, bounds) if n0 else []:
        s_l = cnt[level]
        # chunks of one level (its columns are independent) bound the working arrays
        cum = np.cumsum(s_l * s_l)
        brk = np.flatnonzero(np.diff(cum // _PAIR_BUDGET)) + 1
        for cols in np.split(level, brk):
            _takahashi_columns(cols, cnt, indptr, indices, lval, d, keys, z, zd, n, n0, Zt)
    return z, zd


def _takahashi_columns(cols, cnt, indptr, indices, lval, d, keys, z, zd, n, n0, Zt):
    """One step of `_takahashi`: columns `cols`, whose ancestors are done."""
    nnz = indices.size
    s = cnt[cols]
    st = indptr[cols]
    if s.sum():
        s2 = s * s
        tot = int(s2.sum())
        cj = np.repeat(np.arange(cols.size), s2)
        w = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(s2) - s2, s2)
        sj = s[cj]
        ea = st[cj] + w // sj                           # entry (a, j): a = indices[ea]
        eb = st[cj] + w % sj                            # entry (b, j)
        a, b = indices[ea], indices[eb]
        zab = np.empty(tot)
        dense = (a >= n0) & (b >= n0) if Zt is not None else np.zeros(tot, dtype=bool)
        if dense.any():
            zab[dense] = Zt[a[dense] - n0, b[dense] - n0]
        same = (a == b) & ~dense
        zab[same] = zd[a[same]]
        rest = ~(dense | same)
        if rest.any():
            lo = np.minimum(a[rest], b[rest])
            hi = np.maximum(a[rest], b[rest])
            k = lo * n + hi
            pos = np.searchsorted(keys, k)
            if np.any(pos >= nnz) or np.any(keys[np.minimum(pos, nnz - 1)] != k):
                raise RuntimeError('the factor pattern is not closed (a bug: report it)')
            zab[rest] = z[pos]
        prod = zab * lval[eb]
        # ea is non-decreasing, each (column, a) a run of s_j products
        starts = np.flatnonzero(np.concatenate([[True], ea[1:] != ea[:-1]]))
        z[ea[starts]] = -np.add.reduceat(prod, starts)
    # diagonal: Z_jj = 1/d_j - l' Z_{S_j, j}
    zjj = 1.0 / d[cols]
    has = s > 0
    if has.any():
        sh = s[has]
        off = np.cumsum(sh) - sh
        ent = np.repeat(st[has] - off, sh) + np.arange(int(sh.sum()), dtype=np.int64)
        zjj[has] -= np.add.reduceat(lval[ent] * z[ent], off)
    zd[cols] = zjj


class SelectedInverse:
    """Entries of $Z = A^{-1}$ on the pattern of the Cholesky factor of A (and the diagonal),
    in A's own index order.

    n        size of A
    diag()   (n,) the diagonal of $Z$
    entry(i, k)  $Z_{ik}$ for index arrays i, k (broadcast); NaN where (i, k) is not on the
             pattern of the factor (every non-zero of A is on it)
    tocsr()  the symmetric sparse matrix of the known entries"""

    def __init__(self, perm, indptr, indices, z, zd):
        self.n = int(zd.size)
        self.perm = perm                                # original index i -> position perm[i]
        self._ip = np.argsort(perm)
        self._keys = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(indptr)) * self.n \
            + indices
        self._indptr, self._indices = indptr, indices
        self._z, self._zd = z, zd

    def diag(self):
        return self._zd[self.perm]

    def entry(self, i, k):
        i, k = np.broadcast_arrays(np.asarray(i, dtype=np.int64), np.asarray(k, dtype=np.int64))
        shape = i.shape
        a, b = self.perm[i.ravel()], self.perm[k.ravel()]
        out = np.full(a.size, np.nan)
        same = a == b
        out[same] = self._zd[a[same]]
        if (~same).any() and self._keys.size:
            lo = np.minimum(a[~same], b[~same])
            hi = np.maximum(a[~same], b[~same])
            key = lo * self.n + hi
            pos = np.minimum(np.searchsorted(self._keys, key), self._keys.size - 1)
            hit = self._keys[pos] == key
            v = np.full(key.size, np.nan)
            v[hit] = self._z[pos[hit]]
            out[~same] = v
        return out.reshape(shape)

    def tocsr(self):
        n = self.n
        col = np.repeat(np.arange(n, dtype=np.int64), np.diff(self._indptr))
        r = self._ip[self._indices]
        c = self._ip[col]
        rr = np.concatenate([r, c, np.arange(n)])
        cc = np.concatenate([c, r, np.arange(n)])
        vv = np.concatenate([self._z, self._z, self.diag()])
        out = sp.csr_matrix((vv, (rr, cc)), shape=(n, n))
        out.sort_indices()
        return out


class LDL:
    """Factor of a sparse symmetric positive definite matrix A:
    $A_{\\pi\\pi} = L D L^\\top$ with $L$ unit lower triangular, from SuperLU with a symmetric
    fill-reducing ordering and no pivoting (`scipy.sparse.linalg.splu`), on the symbolic
    pattern of `_symbolic`.

    n, perm    size, and position perm[i] of index i in the factored order
    solve(b)   $A^{-1} b$ for (n,) or (n, k) b
    sinv       the `SelectedInverse` (computed on first use)
    nnz        stored entries of the strictly lower pattern of L
    lu_nnz     entries SuperLU stores for L and U (the work of one solve)"""

    def __init__(self, A):
        A = sp.csc_matrix(A, dtype=np.float64)
        n = A.shape[0]
        self.n = n
        self._sinv = None
        if n == 0:
            self.lu = None
            self.perm = np.zeros(0, dtype=np.int64)
            self.parent = self.indices = self.lval = np.zeros(0, dtype=np.int64)
            self.indptr = np.zeros(1, dtype=np.int64)
            self.d = np.zeros(0)
            self.lu_nnz = 0
            return
        lu = None
        for spec in ('MMD_AT_PLUS_A', 'NATURAL'):
            lu = splu(A, permc_spec=spec, diag_pivot_thresh=0.0,
                      options=dict(SymmetricMode=True))
            if np.array_equal(lu.perm_r, lu.perm_c):
                break
            lu = None
        if lu is None:
            raise RuntimeError('SuperLU pivoted off the diagonal of a symmetric positive '
                               'definite matrix; cannot form L D L\'')
        self.lu = lu
        self.lu_nnz = int(lu.nnz)
        self.perm = np.asarray(lu.perm_c, dtype=np.int64)
        ip = np.argsort(self.perm)
        B = A[ip][:, ip]
        self.parent, self.indptr, self.indices = _symbolic(B)
        d = np.asarray(lu.U.diagonal(), dtype=np.float64)
        if np.any(~(d > 0)):
            raise ValueError('the matrix is not positive definite')
        self.d = d
        # SuperLU's strictly lower entries onto the symbolic pattern
        Ls = sp.csc_matrix(lu.L)
        Ls.sort_indices()
        lc = np.repeat(np.arange(n, dtype=np.int64), np.diff(Ls.indptr))
        lr = Ls.indices.astype(np.int64)
        low = lr > lc
        lk = lc[low] * n + lr[low]
        lv = Ls.data[low]
        keys = np.repeat(np.arange(n, dtype=np.int64), np.diff(self.indptr)) * n + self.indices
        pos = np.searchsorted(keys, lk)
        inside = (pos < keys.size) & (keys[np.minimum(pos, max(keys.size - 1, 0))] == lk) \
            if keys.size else np.zeros(lk.size, dtype=bool)
        if np.any(np.abs(lv[~inside]) > _ZERO_TOL * max(1.0, np.abs(lv).max(initial=0.0))):
            raise RuntimeError('the SuperLU factor has entries outside the symbolic pattern')
        self.lval = np.zeros(keys.size)
        self.lval[pos[inside]] = lv[inside]

    @property
    def nnz(self):
        return int(self.indices.size)

    def solve(self, b):
        b = np.asarray(b, dtype=np.float64)
        if self.n == 0:
            return np.zeros_like(b)
        return self.lu.solve(np.asfortranarray(b))

    @property
    def takahashi_work(self):
        """Work of `sinv` in factor entries of one solve: $k^3/3$ for a dense trailing
        clique of k columns, `_READ_COST` per pair read $\\sum_j |\\mathcal S_j|^2$ of the other
        columns (the dense root separator of a looped pedigree makes this of order $k^3$
        even beyond the clique `_dense_tail` inverts)."""
        cnt = np.diff(self.indptr)
        k_t = _dense_tail(cnt, self.n)
        rest = cnt[:self.n - k_t].astype(np.float64)
        return float(k_t) ** 3 / 3.0 + _READ_COST * float(rest @ rest)

    @property
    def sinv(self):
        if self._sinv is None:
            z, zd = _takahashi(self.parent, self.indptr, self.indices, self.lval, self.d)
            self._sinv = SelectedInverse(self.perm, self.indptr, self.indices, z, zd)
        return self._sinv


def selected_inverse(A):
    """The `SelectedInverse` of a sparse symmetric positive definite matrix A: the entries of
    $A^{-1}$ on the pattern of its Cholesky factor (which contains A's own pattern), by
    Takahashi's recurrences (module docstring)."""
    return LDL(A).sinv


# ---- the partitioned precision matrix -----------------------------------------------------------

def _precision_matrix(mother, father, D):
    """Henderson's $Q = (I - \\Pi)^\\top D^{-1} (I - \\Pi)$ from parents and Mendelian variances
    (as `_kinship.Henderson.a_inverse`, with D given)."""
    n = D.size
    hm, hf = mother >= 0, father >= 0
    r = np.concatenate([np.arange(n), np.flatnonzero(hm), np.flatnonzero(hf)])
    c = np.concatenate([np.arange(n), mother[hm], father[hf]])
    v = np.concatenate([np.ones(n), np.full(int(hm.sum()), -0.5), np.full(int(hf.sum()), -0.5)])
    IP = sp.csr_matrix((v, (r, c)), shape=(n, n))
    Q = (IP.T @ sp.diags(1.0 / D) @ IP).tocsr()
    Q.sum_duplicates()
    Q.sort_indices()
    return Q


class PrecisionSystem:
    """$Q = A^{-1}$ of a pedigree partitioned into latent and observed nodes, with $Q_{LL}$
    factored in batches of latent components (module docstring).

    mother, father (n,) parents, -1 unknown;  D (n,) Mendelian sampling variances;
    observed (n,) bool.

    lat, obs        (n_L,), (n_O,) latent and observed nodes (sorted)
    lat_pos         (n,) position of a node in `lat`, -1 if observed
    QLO             (n_L, n_O) CSR
    component       (n_L,) latent component of each latent node
    batches         list of (n_b,) positions in `lat` factored together; `factors` their LDLs
    mean(xO)        $-Q_{LL}^{-1} Q_{LO} x_O$ for (n_O, k) centered genotypes: (n_L, k)
    variance(la)    $Z_{vv}$ for positions in `lat` (selected inverse)
    entry(la, lb)   $Z$ entries (0 across components, NaN off the factor pattern)
    inverse_columns(la)  $Z_{:, la}$ as a CSC (n_L, len(la)), exact zeros not stored
    weights(la)     $B = -Z_{la,:} Q_{LO}$ as a CSR (len(la), n_O)"""

    def __init__(self, mother, father, D, observed, max_batch=MAX_BATCH):
        mother = np.asarray(mother, dtype=np.int64)
        father = np.asarray(father, dtype=np.int64)
        D = np.asarray(D, dtype=np.float64)
        observed = np.asarray(observed, dtype=bool)
        n = D.size
        self.n = n
        Q = _precision_matrix(mother, father, D)
        self.obs = np.flatnonzero(observed)
        self.lat = np.flatnonzero(~observed)
        self.lat_pos = np.full(n, -1, dtype=np.int64)
        self.lat_pos[self.lat] = np.arange(self.lat.size)
        self.obs_pos = np.full(n, -1, dtype=np.int64)
        self.obs_pos[self.obs] = np.arange(self.obs.size)
        Ql = Q[self.lat]
        QLL = Ql[:, self.lat].tocsc()
        self.QLO = Ql[:, self.obs].tocsr()
        nL = self.lat.size
        if nL:
            k, lab = connected_components(QLL, directed=False)
        else:
            k, lab = 0, np.zeros(0, dtype=np.int64)
        lab = np.asarray(lab, dtype=np.int64)
        self.component = lab
        size = np.bincount(lab, minlength=k)
        # greedy batches over components in label order (labels follow the smallest member)
        cb = np.empty(k, dtype=np.int64)
        b, acc = 0, 0
        for c, s in enumerate(size.tolist()):
            if acc and acc + s > max_batch:
                b += 1
                acc = 0
            cb[c] = b
            acc += s
        bt = cb[lab] if nL else np.zeros(0, dtype=np.int64)
        nb = int(bt.max()) + 1 if nL else 0
        o = np.lexsort((np.arange(nL), bt))
        cnt = np.bincount(bt, minlength=nb)
        self.batches = np.split(o.astype(np.int64), np.cumsum(cnt)[:-1]) if nb else []
        self.batch = bt
        self.bpos = np.empty(nL, dtype=np.int64)
        for bb in self.batches:
            self.bpos[bb] = np.arange(bb.size)
        self.factors = [LDL(QLL[bb][:, bb]) for bb in self.batches]

    @property
    def n_latent(self):
        return int(self.lat.size)

    @property
    def n_observed(self):
        return int(self.obs.size)

    @property
    def factor_nnz(self):
        return int(sum(f.nnz for f in self.factors))

    def solve(self, rhs):
        """$Q_{LL}^{-1}$ rhs for (n_L, k) rhs."""
        rhs = np.asarray(rhs, dtype=np.float64)
        out = np.empty_like(rhs)
        for bb, f in zip(self.batches, self.factors):
            out[bb] = f.solve(rhs[bb])
        return out

    def mean(self, xO):
        """Posterior mean of the latent nodes given centered observed genotypes xO (n_O, k)."""
        xO = np.asarray(xO, dtype=np.float64)
        if self.n_latent == 0:
            return np.zeros((0,) + xO.shape[1:])
        return self.solve(-(self.QLO @ xO))

    def mean_at(self, xO, la):
        """The posterior mean at latent positions `la` only, (len(la), k): `mean` solved on
        the batches holding `la` and no others."""
        xO = np.asarray(xO, dtype=np.float64)
        la = np.asarray(la, dtype=np.int64)
        out = np.empty((la.size,) + xO.shape[1:])
        for k in np.unique(self.batch[la]):
            bb, f = self.batches[k], self.factors[k]
            s = self.batch[la] == k
            out[s] = f.solve(-(self.QLO[bb] @ xO))[self.bpos[la[s]]]
        return out

    def batch_cost(self, k):
        """(stored entries of the factor of batch k plus its rows of $Q_{LO}$, observed nodes
        those rows touch, work of the selected inverse): the work of one right-hand side of
        `mean`, the width of a latent node's weights, and `LDL.takahashi_work`."""
        bb = self.batches[k]
        Qb = self.QLO[bb]
        n_obs = int(np.unique(Qb.indices).size)
        f = self.factors[k]
        return f.lu_nnz + int(Qb.nnz), n_obs, f.takahashi_work

    def target_columns(self, la, weights=True, cov=True):
        """Weights and posterior covariance of latent positions `la` (distinct), from
        one solve per position, $Z_{:,v} = Q_{LL}^{-1} e_v$, never storing $Z_{:,la}$:
        returns (B, Z, z) with B = $-Z_{la,:} Q_{LO}$ (CSR, len(la) x n_O, exact zeros not
        stored; None unless `weights`), Z = $Z_{la,la}$ (CSR, exact zeros not stored; 0
        across components; None unless `cov`) and z its diagonal.  The cost is one solve per
        position and memory of order len(la) times the observed boundary of its batch,
        whatever the batch size."""
        la = np.asarray(la, dtype=np.int64)
        nO = self.n_observed
        wr, wc, wv, zr, zc, zv = [], [], [], [], [], []
        z = np.empty(la.size)
        for k in np.unique(self.batch[la]):
            bb, f = self.batches[k], self.factors[k]
            sel = np.flatnonzero(self.batch[la] == k)
            if weights:
                Qb = self.QLO[bb].tocsc()
                ob = np.flatnonzero(np.diff(Qb.indptr))          # observed nodes it touches
                QbT = Qb[:, ob].T.tocsr()                        # (n_ob, n_b)
            else:
                ob = np.zeros(0, dtype=np.int64)
            tb = self.bpos[la[sel]]
            chunk = int(max(1, min(sel.size, _RHS_BYTES // (8 * max(bb.size, ob.size)))))
            for s0 in range(0, sel.size, chunk):
                ch = sel[s0:s0 + chunk]
                E = np.zeros((bb.size, ch.size))
                E[self.bpos[la[ch]], np.arange(ch.size)] = 1.0
                X = f.solve(E)                                   # Z_{b, ch}
                if weights:
                    Wc = -np.asarray(QbT @ X).T                  # (ch, n_ob)
                    r, c = np.nonzero(Wc)
                    wr.append(ch[r])
                    wc.append(ob[c])
                    wv.append(Wc[r, c])
                z[ch] = X[self.bpos[la[ch]], np.arange(ch.size)]
                if cov:
                    Zc = X[tb]                                   # (sel, ch)
                    r, c = np.nonzero(Zc)
                    zr.append(sel[r])
                    zc.append(ch[c])
                    zv.append(Zc[r, c])
        cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt))
        B = None
        if weights:
            B = sp.csr_matrix((cat(wv, np.float64), (cat(wr, np.int64), cat(wc, np.int64))),
                              shape=(la.size, nO))
            B.sort_indices()
        Z = None
        if cov:
            Z = sp.csr_matrix((cat(zv, np.float64), (cat(zr, np.int64), cat(zc, np.int64))),
                              shape=(la.size, la.size))
            Z.sort_indices()
        return B, Z, z

    def variance(self, la):
        la = np.asarray(la, dtype=np.int64)
        out = np.empty(la.size)
        for k in np.unique(self.batch[la]):
            s = self.batch[la] == k
            out[s] = self.factors[k].sinv.diag()[self.bpos[la[s]]]
        return out

    def entry(self, la, lb):
        la, lb = np.broadcast_arrays(np.asarray(la, dtype=np.int64),
                                     np.asarray(lb, dtype=np.int64))
        out = np.zeros(la.shape)
        same = self.component[la] == self.component[lb]
        for k in np.unique(self.batch[la[same]]):
            s = same & (self.batch[la] == k)
            out[s] = self.factors[k].sinv.entry(self.bpos[la[s]], self.bpos[lb[s]])
        return out

    def inverse_columns(self, la):
        la = np.asarray(la, dtype=np.int64)
        nL = self.n_latent
        rr, cc, vv = [], [], []
        for k, (bb, f) in enumerate(zip(self.batches, self.factors)):
            sel = np.flatnonzero(self.batch[la] == k)
            if not sel.size:
                continue
            chunk = int(max(1, min(sel.size, _RHS_BYTES // (8 * bb.size))))
            for s0 in range(0, sel.size, chunk):
                ch = sel[s0:s0 + chunk]
                E = np.zeros((bb.size, ch.size))
                E[self.bpos[la[ch]], np.arange(ch.size)] = 1.0
                X = f.solve(E)
                r, c = np.nonzero(X)
                rr.append(bb[r])
                cc.append(ch[c])
                vv.append(X[r, c])
        cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt))
        X = sp.csc_matrix((cat(vv, np.float64), (cat(rr, np.int64), cat(cc, np.int64))),
                          shape=(nL, la.size))
        X.sort_indices()
        return X

    def weights(self, la, columns=None):
        """$B = -Z_{la,:} Q_{LO}$ (CSR, len(la) x n_O); `columns` reuses inverse_columns(la)."""
        X = self.inverse_columns(la) if columns is None else columns
        B = -(X.T.tocsr() @ self.QLO)
        B = sp.csr_matrix(B)
        B.sort_indices()
        return B


# ---- restriction to the components that matter, with phantom parents ---------------------------

@dataclass
class _Sub:
    """The pedigree components holding some nodes, re-indexed, with phantom parents added.

    nodes     (n_real,) graph nodes of the sub-pedigree (sorted); local index = position
    loc       (N,) local index of every graph node, -1 outside
    mother, father, D, F   (n,) over local nodes, n = n_real + n_phantom
    observed  (n,) bool"""
    nodes: np.ndarray
    loc: np.ndarray
    mother: np.ndarray
    father: np.ndarray
    D: np.ndarray
    F: np.ndarray
    observed: np.ndarray


def _restrict(fam, seeds, masked=None, phantom_child=None, phantom_slot=None):
    """The `_Sub` of the components of `seeds` (graph nodes).  `masked` (graph nodes) are
    latent although genotyped.  Phantoms: for each k, a founder added as parent slot
    phantom_slot[k] (0 mother, 1 father) of graph node phantom_child[k] (whose parent there
    must be unknown); it gets local index n_real + k."""
    comp = fam.components()
    want = np.zeros(comp.n, dtype=bool)
    want[comp.label[np.asarray(seeds, dtype=np.int64)]] = True
    nodes = np.flatnonzero(want[comp.label]).astype(np.int64)
    loc = np.full(fam.n_nodes, -1, dtype=np.int64)
    loc[nodes] = np.arange(nodes.size)
    mo = fam.mother[nodes]
    fa = fam.father[nodes]
    mo = np.where(mo >= 0, loc[np.maximum(mo, 0)], -1)
    fa = np.where(fa >= 0, loc[np.maximum(fa, 0)], -1)
    hend = fam.henderson
    D = hend.D[nodes].astype(np.float64)
    F = hend.F[nodes].astype(np.float64)
    obs = fam.genotyped[nodes].copy()
    if masked is not None and len(masked):
        lm = loc[np.asarray(masked, dtype=np.int64)]
        obs[lm[lm >= 0]] = False
    if phantom_child is not None and len(phantom_child):
        pc = loc[np.asarray(phantom_child, dtype=np.int64)]
        ps = np.asarray(phantom_slot, dtype=np.int64)
        k = pc.size
        n0 = nodes.size
        new = n0 + np.arange(k)
        mo = np.concatenate([mo, np.full(k, -1)])
        fa = np.concatenate([fa, np.full(k, -1)])
        for par, slot in ((mo, 0), (fa, 1)):
            s = ps == slot
            if np.any(par[pc[s]] >= 0):
                raise ValueError('a phantom parent replaces a known parent')
            par[pc[s]] = new[s]
        D = np.concatenate([D, np.ones(k)])
        F = np.concatenate([F, np.zeros(k)])
        obs = np.concatenate([obs, np.zeros(k, dtype=bool)])
        # the children of phantoms: both parents now known (F of a phantom is 0)
        ch = np.unique(pc)
        Fm = np.where(mo[ch] >= 0, F[np.maximum(mo[ch], 0)], 0.0)
        Ff = np.where(fa[ch] >= 0, F[np.maximum(fa[ch], 0)], 0.0)
        D[ch] = 0.5 - (Fm + Ff) / 4.0
    return _Sub(nodes=nodes, loc=loc, mother=mo, father=fa, D=D, F=F, observed=obs)


# ---- the parental plan ----------------------------------------------------------------------------

def precision_plan(fam, probands, *, pcov=True, key='glaive', max_batch=MAX_BATCH):
    """The precision-form Gaussian plan (a `GaussianPlan`, solver 'precision') of `probands`
    (sorted distinct genotype rows in `fam`): the BLUP of each target's mean parent from every
    genotyped node of its pedigree component, as `covariance_plan(..., degree=None)` but
    through $Q_{LL}$ (module docstring).  tau2 comes from the selected inverse; W and the
    block-diagonal P (when `pcov`) from solves with one right-hand side per latent parent.
    The theta_perp decomposition is the covariance form's only (`theta_perp_by` is None)."""
    probands = np.asarray(probands, dtype=np.int64).reshape(-1)
    tg = targets_of(fam, probands)
    t = tg.n
    ph_t, ph_k = np.nonzero(tg.slots < 0)
    sub = _restrict(fam, tg.rep, phantom_child=tg.rep[ph_t], phantom_slot=ph_k)
    sys_ = PrecisionSystem(sub.mother, sub.father, sub.D, sub.observed, max_batch)
    n_real = sub.nodes.size
    # local slot nodes: known parents, then phantoms
    ls = np.where(tg.slots >= 0, sub.loc[np.maximum(tg.slots, 0)], -1)
    ls[ph_t, ph_k] = n_real + np.arange(ph_t.size)
    lat_s = sys_.lat_pos[ls]                                    # (t, 2) position in lat, or -1
    obs_s = sys_.obs_pos[ls]
    S = np.unique(lat_s[lat_s >= 0])
    spos = np.searchsorted(S, np.maximum(lat_s, 0))
    # tau2 from the selected inverse: (Z_mm + Z_ff + 2 Z_mf) / 4 over the latent slots
    zdiag = sys_.variance(S) if S.size else np.zeros(0)
    tau2 = np.zeros(t)
    for k in (0, 1):
        lk = lat_s[:, k] >= 0
        tau2[lk] += 0.25 * zdiag[spos[lk, k]]
    both = (lat_s >= 0).all(axis=1)
    if both.any():
        zmf = sys_.entry(lat_s[both, 0], lat_s[both, 1])
        if np.any(np.isnan(zmf)):
            raise RuntimeError('a couple is not on the factor pattern (a bug: report it)')
        tau2[both] += 0.5 * zmf
    # solves: Z_{:, S}, the latent parents' weights and their covariance
    X = sys_.inverse_columns(S) if S.size else sp.csc_matrix((sys_.n_latent, 0))
    BS = sys_.weights(S, columns=X) if S.size else sp.csr_matrix((0, sys_.n_observed))
    # targets x slots (0.5 per latent slot) and targets x observed (0.5 per observed slot)
    tt = np.repeat(np.arange(t), 2)
    lf, of_ = lat_s.reshape(-1), obs_s.reshape(-1)
    Al = sp.csr_matrix((np.full(int((lf >= 0).sum()), 0.5), (tt[lf >= 0], spos.reshape(-1)[lf >= 0])),
                       shape=(t, S.size))
    Ao = sp.csr_matrix((np.full(int((of_ >= 0).sum()), 0.5), (tt[of_ >= 0], of_[of_ >= 0])),
                       shape=(t, sys_.n_observed))
    Wn = sp.csr_matrix(Al @ BS + Ao)                            # (t, n_O) on observed nodes
    Wn.sum_duplicates()
    Wn.sort_indices()
    pc = None
    if pcov:
        ZSS = sp.csr_matrix(X[S] if S.size else sp.csr_matrix((0, 0)))
        pc = sp.csr_matrix(Al @ ZSS @ Al.T)
        pc = 0.5 * (pc + pc.T)
        pc.sort_indices()
    # W on genotype rows (an MZ node's weight split among its rows)
    et = np.repeat(np.arange(t), np.diff(Wn.indptr))
    ew = Wn.data
    keep = np.abs(ew) > _W_EPS
    en = sub.nodes[sys_.obs[Wn.indices[keep]]]                 # graph nodes (observed are real)
    idx, rows, w = node_entries(fam, en, ew[keep])
    rows_u, W = assemble(t, et[keep][idx], rows, w)
    # accuracies
    var_t, tau2_self, _ = parent_moments(fam, tg.slots[:, 0], tg.slots[:, 1])
    tau2 = np.maximum(tau2, 0.0)
    theta, theta_perp = accuracy(tau2, var_t, tau2_self)
    used = np.abs(Wn.data) > _N_REL_EPS
    n_rel = np.bincount(et[used], minlength=t).astype(np.float64)
    s1 = np.bincount(et, weights=Wn.data, minlength=t)
    s2 = np.bincount(et, weights=Wn.data ** 2, minlength=t)
    eff_n = np.where(n_rel > 0, s1 ** 2 / (s2 + 1e-30), 0.0)
    sl = tg.slots[tg.target]
    status = np.where((sl >= 0) & fam.genotyped[np.maximum(sl, 0)], 0, 1).astype(np.int8)
    rep_row = fam.row[tg.rep]
    tid = np.where(tg.couple >= 0, np.char.add('c', rep_row.astype(str)),
                   np.char.add('p', rep_row.astype(str)))
    clab = fam.components().label[tg.rep]
    group = np.unique(clab, return_inverse=True)[1].astype(np.int64).ravel()
    diag = {'form': 'precision', 'n_latent': sys_.n_latent, 'n_observed': sys_.n_observed,
            'n_latent_components': int(sys_.component.max()) + 1 if sys_.n_latent else 0,
            'n_batches': len(sys_.batches), 'factor_nnz': sys_.factor_nnz,
            'n_targets_phantom_parent': int(np.unique(ph_t).size), 'degree': None}
    return GaussianPlan(
        key=key, rows=rows_u, W=W, probands=probands, target=tg.target, theta=theta,
        theta_perp=theta_perp, tau2=tau2, status=status, var_target=var_t,
        n_relatives=n_rel, eff_n_relatives=eff_n, target_ids=tid, weights='blup', pcov=pc,
        diagnostics=diag, slots=tg.slots, rep=tg.rep, rep_row=rep_row, group=group,
        solver=np.full(t, 'precision'), tau2_self=tau2_self, theta_perp_by=None, classes=None)


# ---- node targets (design section 6) ---------------------------------------------------------------

@dataclass
class NodePlan:
    """What `impute_nodes` applies to genotypes: the posterior of pedigree nodes given the
    genotyped (and not masked) nodes of their pedigree components.

    nodes      (t,) graph nodes imputed;  rows (t,) genotype row of a masked node, -1 latent
    var        (t,) prior variance $A_{vv} = 1 + F_v$ ($\\sigma^2$ units)
    tau2       (t,) posterior variance;  theta (t,) $1 - \\tau^2 / A_{vv}$
    pcov       (t, t) CSR posterior covariance among the nodes (zero across latent
               components), or None
    form       'precision' or 'covariance'
    obs_nodes  (n_O,) graph nodes conditioned on
    W          (t, n_O) CSR weights on obs_nodes: every node in the covariance form; in the
               precision form the nodes with solver 'weights' of `node_plan`
               (`PrecisionSystem.target_columns`), the rows of `solve` empty (None if no such
               node)
    system, tpos  the PrecisionSystem and each node's position in its latent set
               (precision form)
    solve      (k,) the nodes (positions in `nodes`) whose mean is solved per SNP block
               (precision form: solvers 'columns' and 'takahashi' of `node_plan`)
    diagnostics"""
    nodes: np.ndarray
    rows: np.ndarray
    var: np.ndarray
    tau2: np.ndarray
    theta: np.ndarray
    form: str
    obs_nodes: np.ndarray
    pcov: object = None
    W: object = None
    system: object = None
    tpos: np.ndarray = None
    solve: np.ndarray = None
    diagnostics: dict = field(default_factory=dict)

    @property
    def n(self):
        return int(self.nodes.size)


def _node_args(fam, nodes, mask):
    nodes = np.asarray(nodes, dtype=np.int64).reshape(-1)
    if nodes.size and (nodes.min() < 0 or nodes.max() >= fam.n_nodes):
        raise ValueError('nodes out of range [0, %d)' % fam.n_nodes)
    if np.unique(nodes).size != nodes.size:
        raise ValueError('nodes must be distinct')
    masked = nodes[fam.genotyped[nodes]]
    if mask is not None:
        mk = np.asarray(mask)
        if mk.dtype == bool:
            if mk.shape != (fam.n_nodes,):
                raise ValueError('a boolean mask needs one entry per node (%d)' % fam.n_nodes)
            mk = np.flatnonzero(mk)
        mk = np.asarray(mk, dtype=np.int64).reshape(-1)
        if mk.size and (mk.min() < 0 or mk.max() >= fam.n_nodes):
            raise ValueError('mask: nodes out of range')
        masked = np.union1d(masked, mk[fam.genotyped[mk]])
    return nodes, np.unique(masked).astype(np.int64)


def _node_solvers(sys_, tpos, solver, pcov, n_snps):
    """(t,) solver code of each node target (0 'weights', 1 'columns', 2 'takahashi'), per
    factorization batch (`node_plan`)."""
    how = np.empty(tpos.size, dtype=np.int8)
    tb = sys_.batch[tpos]
    m = float(_N_SNPS_DEFAULT if n_snps is None else max(int(n_snps), 1))
    for k in np.unique(tb):
        s = tb == k
        if solver != 'auto':
            how[s] = _NODE_SOLVERS.index(solver) - 1
            continue
        nk = float(s.sum())
        solve_w, n_ob, sinv_w = sys_.batch_cost(k)
        cost = [nk * solve_w + m * nk * n_ob if nk * n_ob <= _W_MAX_ENTRIES else np.inf,
                nk * solve_w + m * solve_w,
                sinv_w + (nk * solve_w if pcov else 0.0) + m * solve_w]
        how[s] = int(np.argmin(cost))
    return how


def node_plan(fam, nodes, *, mask=None, pcov=False, form='precision', max_batch=MAX_BATCH,
              solver='auto', n_snps=None):
    """The `NodePlan` of graph `nodes` (latent, or genotyped: those are masked, their
    genotypes not used).  `mask`: more genotyped nodes to hold out (node indices or an (N,)
    bool mask).  form 'precision' (default; any size, linear in the pedigree) or
    'covariance' (dense per pedigree component: the oracle, for components of at most 2000
    observed nodes).

    solver (precision form), per factorization batch:
      'weights'    one solve per node gives its column of $Z$, hence $\\tau^2$, P and the
                   weights $B = -Z_{v,:} Q_{LO}$, applied per SNP block as a product;
      'columns'    $\\tau^2$ and P from one solve per node, the mean from triangular solves
                   over the whole batch per SNP block;
      'takahashi'  $\\tau^2$ from the selected inverse (Takahashi's recurrences), P (when
                   `pcov`) from one solve per node, the mean from solves per SNP block;
      'auto'       (default) the least work for `n_snps` SNPs (default 10,000), counting
                   one solve as the factor's stored entries, a weight as one, and the
                   selected inverse as `LDL.takahashi_work`: per batch of k nodes, 'weights'
                   k solves + per SNP k times the observed nodes the batch's rows of
                   $Q_{LO}$ touch (only up to `_W_MAX_ENTRIES` weights); 'columns' k solves
                   + one solve per SNP; 'takahashi' the selected inverse (+ k solves for
                   P) + one solve per SNP.
    Few nodes in a large looped pedigree take 'weights', more take 'columns': there the
    selected inverse is dominated by the dense root separator, of order $k^3$ for a separator
    of k columns, and a solve per SNP runs over the whole factor.  Many nodes in small
    families take 'takahashi'.  All give the same values to rounding."""
    if form not in ('precision', 'covariance'):
        raise ValueError("form must be 'precision' or 'covariance'")
    if solver not in _NODE_SOLVERS:
        raise ValueError('solver must be one of %s' % ', '.join(map(repr, _NODE_SOLVERS)))
    nodes, masked = _node_args(fam, nodes, mask)
    t = nodes.size
    hend = fam.henderson
    var = 1.0 + hend.F[nodes]
    rows = np.where(fam.genotyped[nodes], fam.row[nodes], -1).astype(np.int64)
    if form == 'precision':
        sub = _restrict(fam, nodes, masked=masked) if t else None
        if sub is None:
            return NodePlan(nodes=nodes, rows=rows, var=var, tau2=np.zeros(0), theta=np.zeros(0),
                            form=form, obs_nodes=np.zeros(0, np.int64),
                            pcov=sp.csr_matrix((0, 0)) if pcov else None)
        sys_ = PrecisionSystem(sub.mother, sub.father, sub.D, sub.observed, max_batch)
        tpos = sys_.lat_pos[sub.loc[nodes]]
        how = _node_solvers(sys_, tpos, solver, pcov, n_snps)   # 0 weights, 1 columns, 2 takahashi
        tau2 = np.empty(t)
        Wc, pc = None, sp.csr_matrix((t, t))

        def place(Z, at):
            Zc = Z.tocoo()
            return sp.csr_matrix((Zc.data, (at[Zc.row], at[Zc.col])), shape=(t, t))

        for code in (0, 1):
            at = np.flatnonzero(how == code)
            if not at.size:
                continue
            B, Z, z = sys_.target_columns(tpos[at], weights=code == 0, cov=pcov)
            tau2[at] = z
            if code == 0:
                cnt = np.zeros(t, dtype=np.int64)
                cnt[at] = np.diff(B.indptr)
                Wc = sp.csr_matrix((B.data, B.indices, np.concatenate([[0], np.cumsum(cnt)])),
                                   shape=(t, sys_.n_observed))
            if pcov:
                pc = pc + place(Z, at)
        at = np.flatnonzero(how == 2)
        if at.size:
            tau2[at] = sys_.variance(tpos[at])
            if pcov:
                X = sys_.inverse_columns(tpos[at])
                pc = pc + place(sp.csr_matrix(X[tpos[at]]), at)
        tau2 = np.maximum(tau2, 0.0)
        if pcov:
            pc = 0.5 * (pc + pc.T)
            pc.sort_indices()
        else:
            pc = None
        diag = {'form': form, 'n_latent': sys_.n_latent, 'n_observed': sys_.n_observed,
                'n_masked': int(masked.size), 'n_batches': len(sys_.batches),
                'factor_nnz': sys_.factor_nnz,
                'node_solver': {nm: int(np.sum(how == c))
                                for c, nm in enumerate(_NODE_SOLVERS[1:])}}
        solve = np.flatnonzero(how > 0)
        theta = 1.0 - tau2 / var
        return NodePlan(nodes=nodes, rows=rows, var=var, tau2=tau2, theta=theta, form=form,
                        obs_nodes=sub.nodes[sys_.obs], pcov=pc, W=Wc, system=sys_, tpos=tpos,
                        solve=solve, diagnostics=diag)
    # covariance form: dense per pedigree component
    comp = fam.components()
    lab = comp.label[nodes]
    obs_all = fam.genotyped.copy()
    obs_all[masked] = False
    obs_nodes = np.flatnonzero(obs_all & np.isin(comp.label, lab)).astype(np.int64)
    opos = np.full(fam.n_nodes, -1, dtype=np.int64)
    opos[obs_nodes] = np.arange(obs_nodes.size)
    tau2 = np.empty(t)
    wr, wc, wv, pr, pc_, pv = [], [], [], [], [], []
    for c in np.unique(lab):
        ts = np.flatnonzero(lab == c)
        on = obs_nodes[comp.label[obs_nodes] == c]
        if on.size > _NODE_COVARIANCE_MAX:
            raise ValueError("a component has %d observed nodes: use form='precision'" % on.size)
        V = nodes[ts]
        allv = np.concatenate([V, on])
        A = 2.0 * fam.kinship_matrix(allv)
        nv = V.size
        M, Sx, K = A[:nv, :nv], A[:nv, nv:], A[nv:, nv:]
        if on.size:
            B = np.linalg.solve(K, Sx.T).T
            P = M - B @ Sx.T
        else:
            B = np.zeros((nv, 0))
            P = M.copy()
        P = 0.5 * (P + P.T)
        tau2[ts] = np.diag(P)
        r, cc = np.nonzero(np.abs(B) > _W_EPS)
        wr.append(ts[r])
        wc.append(opos[on[cc]])
        wv.append(B[r, cc])
        rr, c2 = np.meshgrid(ts, ts, indexing='ij')
        pr.append(rr.ravel())
        pc_.append(c2.ravel())
        pv.append(P.ravel())
    cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt))
    W = sp.csr_matrix((cat(wv, np.float64), (cat(wr, np.int64), cat(wc, np.int64))),
                      shape=(t, obs_nodes.size))
    W.sort_indices()
    pcm = None
    if pcov:
        pcm = sp.csr_matrix((cat(pv, np.float64), (cat(pr, np.int64), cat(pc_, np.int64))),
                            shape=(t, t))
        pcm.sort_indices()
    tau2 = np.maximum(tau2, 0.0)
    return NodePlan(nodes=nodes, rows=rows, var=var, tau2=tau2, theta=1.0 - tau2 / var,
                    form=form, obs_nodes=obs_nodes, pcov=pcm, W=W,
                    diagnostics={'form': form, 'n_observed': int(obs_nodes.size),
                                 'n_masked': int(masked.size)})


def _check_method(method):
    """impute_nodes takes the Gaussian engine: 'glaive' (population mean)."""
    from ._registry import resolve
    from .methods.gaussian import Glaive
    m = resolve(method)
    if not isinstance(m, Glaive):
        raise NotImplementedError('impute_nodes supports the Gaussian engine (glaive) only, '
                                  'not %r' % getattr(m, 'key', method))
    if m.options['mean'] != 'pop':
        raise NotImplementedError('impute_nodes with the PC mean comes with task FI-4')
    if isinstance(method, str) and 'degree=' in method and m.options['degree'] is not None:
        raise ValueError('node targets condition on the whole pedigree component (no degree '
                         'cap): drop degree= from %r' % method)
    return m


def impute_nodes(geno, fam, nodes, method='glaive', *, mask=None, freq=None, mean=None,
                 freq_rows=None, sites=None, block_snps=None, pcov=False, form='precision',
                 n_threads=1, log=None, max_batch=MAX_BATCH, solver='auto'):
    """Impute the genotypes of pedigree nodes (design section 6): parents, grandparents,
    unsampled sibs, a missing parent's sibling, or genotyped nodes held out for validation.

    geno      genotypes in any falconer form (as `impute`); row i is genotype row i of `fam`
    fam       the FamilyGraph (a pedigree form: pair tables need `_augment`'s latent nodes)
    nodes     graph node indices to impute; a genotyped node listed here is masked (its own
              genotype is not used), which is how arbitrary-node accuracy is scored
    method    'glaive' (the Gaussian engine; node targets condition on every genotyped node
              of their pedigree component, with no degree cap)
    mask      more genotyped nodes to hold out: node indices or an (N,) bool mask
    freq, mean, freq_rows, sites, block_snps, n_threads, log   as `impute` (uniform mean
              models only)
    pcov      also return the posterior covariance among the nodes (CSR)
    form      'precision' (default: Q_LL factored once; per factorization batch, weights
              from one solve per node, or triangular solves per SNP block: `node_plan`)
              or 'covariance' (dense per component; the oracle)
    solver    'auto', 'weights', 'columns' or 'takahashi' (precision form; `node_plan`)

    Missing calls of the observed nodes are centered to 0 (filled with 2 p).  Returns a
    `NodeImputeResult`: dosage E[G_v] on 0..2 (NaN at SNPs without a usable frequency),
    tau2 and theta per node ($\\sigma^2$ units, SNP-independent), rows of masked nodes."""
    from .. import grm as _grm
    from ..threads import available_cpus
    from . import _fill
    from ._freq import make_mean_model
    from ._result import NodeImputeResult

    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    m_obj = _check_method(method)
    lib = _grm._lib()
    src = _grm._Geno(geno, lib)
    nt = int(n_threads) if n_threads else available_cpus()
    if fam.n_rows > src.n:
        raise ValueError('the family graph has %d genotype rows, geno only %d'
                         % (fam.n_rows, src.n))
    m_all = src.m
    sites = (np.arange(m_all, dtype=np.int64) if sites is None
             else np.ascontiguousarray(np.asarray(sites, dtype=np.int64).reshape(-1)))
    if sites.size and (sites.min() < 0 or sites.max() >= m_all):
        raise ValueError('sites out of range [0, %d)' % m_all)
    m = int(sites.size)
    t0 = time.time()
    pl = node_plan(fam, nodes, mask=mask, pcov=pcov, form=form, max_batch=max_batch,
                   solver=solver, n_snps=m)
    mu = make_mean_model(mean, freq, src, sites, freq_rows, nt)
    if not mu.uniform:
        raise NotImplementedError('impute_nodes takes a uniform mean model (pop or given)')
    timing = {'plan': time.time() - t0}
    t = pl.n
    # observed nodes -> genotype rows (an MZ node is the mean of its members' centered calls)
    idx, rr, ww = node_entries(fam, pl.obs_nodes, np.ones(pl.obs_nodes.size))
    rows_u, Avg = assemble(pl.obs_nodes.size, idx, rr, ww)
    r = rows_u.size
    # nodes with weights (a dense W where it is dense), and nodes solved per block
    solve = pl.solve if pl.solve is not None else np.zeros(0, dtype=np.int64)
    by_w = np.setdiff1d(np.arange(t), solve) if pl.W is not None else np.zeros(0, np.int64)
    Wa = pl.W[by_w] if by_w.size else None
    if Wa is not None and Wa.nnz > _W_DENSE * by_w.size * Wa.shape[1] \
            and 8 * by_w.size * Wa.shape[1] <= _W_DENSE_BYTES:
        Wa = Wa.toarray()
    nL = 0
    if solve.size:
        sysb = pl.system.batch[pl.tpos[solve]]
        nL = int(sum(pl.system.batches[k].size for k in np.unique(sysb)))
    if block_snps:
        w = int(block_snps)
    else:
        w = int(min(8192, max(16, _BLOCK_BYTES // (8 * (r + 2 * pl.obs_nodes.size + 2 * nL
                                                         + t + 1)))))
    w = max(1, min(w, max(m, 1)))
    say('impute_nodes: %d nodes (%d masked), %d observed nodes, %d SNPs; form %s; blocks of '
        'up to %d SNPs; %d nodes by weights, %d by solves per SNP block'
        % (t, int(np.sum(pl.rows >= 0)), pl.obs_nodes.size, m, pl.form, w, by_w.size,
           solve.size))
    dosage = np.empty((t, m), dtype=np.float32)
    buf = np.empty(w * max(r, 1), dtype=np.float32)
    t_dec = t_app = 0.0
    for a in range(0, m, w):
        b_end = min(a + w, m)
        b = b_end - a
        sl = slice(a, b_end)
        cols = sites[sl]
        mub = mu.mu_block(sl)
        ta = time.time()
        if r:
            D = buf[:b * r].reshape(b, r)
            src.decode(rows_u, cols, _fill.decode_luts(src, mub, 'centered'), D, nt)
            xO = np.asarray(Avg @ D.T.astype(np.float64))         # (n_O, b)
        else:
            xO = np.zeros((pl.obs_nodes.size, b))
        tb = time.time()
        est = np.zeros((t, b))
        if Wa is not None:
            est[by_w] = Wa @ xO
        if solve.size:
            est[solve] = pl.system.mean_at(xO, pl.tpos[solve])
        dosage[:, sl] = (est + mub[None, :]).astype(np.float32)
        inv = mu.invalid[sl]
        if inv.any():
            dosage[:, a + np.flatnonzero(inv)] = np.nan
        t_dec += tb - ta
        t_app += time.time() - tb
    timing.update(decode=t_dec, apply=t_app, total=time.time() - t_start)
    label = m_obj.label
    res = NodeImputeResult(method=label, nodes=pl.nodes, sites=sites, dosage=dosage,
                           tau2=pl.tau2, theta=pl.theta, rows=pl.rows, pcov=pl.pcov,
                           options={'mean_model': mu.to_dict(), 'form': pl.form,
                                    'n_masked': int(pl.diagnostics.get('n_masked', 0)),
                                    'block_snps': w, 'n_threads': nt})
    res.messages, res.timing, res.diagnostics = msgs, timing, dict(pl.diagnostics)
    return res
