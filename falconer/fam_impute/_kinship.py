"""Kinship, inbreeding and Henderson's inverse relationship matrix on a pedigree DAG
(fam_impute design sections 2 and 5.4).

A pedigree is given by two arrays over nodes 0..N-1, `mother` and `father`: the node index of
each parent, or -1 when the parent is unknown.  An unknown parent is a distinct founder,
unrelated to everyone and not inbred, so a node may have 0, 1 or 2 known parents.  Nodes may
come in any order; `depth` orders them (every parent has a smaller depth than its children).

Definitions.  phi(a, b) is the kinship coefficient (the probability that alleles drawn at
random from a and b are identical by descent), relative to the pedigree's founders;
phi(a, a) = (1 + F_a) / 2 and F_a = phi(mother_a, father_a) is the inbreeding coefficient.
A = 2 Phi is the numerator relationship matrix, Cov(g_a, g_b) = A_ab sigma^2.

The algebra (Henderson 1976).  With P the (N, N) matrix holding 1/2 at (i, mother_i) and
(i, father_i) for known parents, L = (I - P)^-1 and

    A = L D L',          A^-1 = (I - P)' D^-1 (I - P)

where L_ij is the expected fraction of i's genome inherited from ancestor j (2^-steps summed
over routes, L_ii = 1) and D_i is i's Mendelian sampling variance:

    1                        no known parent (a founder)
    3/4 - F_p / 4            one known parent p
    1/2 - (F_m + F_f) / 4    both parents known

Inbreeding follows Meuwissen and Luo (1992): F_i = A_ii - 1 = sum_j L_ij^2 D_j - 1, where D_i
needs only the parents' F.  Here the identity is evaluated one depth level at a time with
sparse products (L_U = I_U + P_U L for the nodes U of a level), so the cost is NumPy/SciPy
work over the stored entries of L, one per (node, ancestor) pair, instead of a Python loop
per node.  Memory is that of L: the summed ancestry sizes, which is linear in N for a
pedigree of bounded depth (a few generations above a cohort) and grows with depth otherwise.

Public names: depth, ancestry, inbreeding, mendelian_variance, kinship, kinship_matrix,
relatives_of, degree_of_kinship, a_inverse, Henderson.
"""
import numpy as np
import scipy.sparse as sp

__all__ = ['depth', 'ancestry', 'inbreeding', 'mendelian_variance', 'kinship',
           'kinship_matrix', 'relatives_of', 'degree_of_kinship', 'a_inverse', 'Henderson']

_PAIR_CHUNK = 1 << 18       # pairs per chunk in kinship()
_ROW_CHUNK = 4096           # query nodes per chunk in relatives_of(), at most ...
_ENTRY_BUDGET = 1 << 24     # ... this many kinship entries (query nodes x N) per chunk


def _parents(mother, father):
    mother = np.ascontiguousarray(np.asarray(mother, dtype=np.int64).ravel())
    father = np.ascontiguousarray(np.asarray(father, dtype=np.int64).ravel())
    n = mother.size
    if father.size != n:
        raise ValueError('mother and father must have the same length')
    for name, par in (('mother', mother), ('father', father)):
        if np.any((par < -1) | (par >= n)):
            raise ValueError('%s must hold -1 or a node index in [0, %d)' % (name, n))
        if np.any(par == np.arange(n)):
            raise ValueError('a node cannot be its own %s' % name)
    both = (mother >= 0) & (father >= 0)
    if np.any(mother[both] == father[both]):
        raise ValueError('the mother and father of a node must differ')
    return mother, father


def depth(mother, father):
    """(N,) int32 depth of every node: 0 for a node with no known parent, otherwise one more
    than its deepest known parent.  Raises ValueError if the parent links contain a cycle."""
    mother, father = _parents(mother, father)
    n = mother.size
    out = np.full(n, -1, dtype=np.int32)
    has_m, has_f = mother >= 0, father >= 0
    out[~(has_m | has_f)] = 0
    todo = np.flatnonzero(has_m | has_f)
    d = 0
    while todo.size:
        d += 1
        m, f = mother[todo], father[todo]
        ok = ((m < 0) | (out[np.maximum(m, 0)] >= 0)) & ((f < 0) | (out[np.maximum(f, 0)] >= 0))
        if not ok.any():
            raise ValueError('the pedigree has a cycle (a node is its own ancestor); '
                             '%d nodes cannot be ordered' % todo.size)
        out[todo[ok]] = d
        todo = todo[~ok]
    return out


class Henderson:
    """L, D and F of a pedigree, computed once (see the module docstring).

    mother, father   (N,) int64
    depth            (N,) int32
    order            (N,) int64 topological order: nodes sorted by (depth, index)
    L                (N, N) CSR, rows and columns in node order, sorted indices
    D                (N,) Mendelian sampling variances
    F                (N,) inbreeding coefficients
    """

    def __init__(self, mother, father, depth_=None):
        self.mother, self.father = _parents(mother, father)
        n = self.mother.size
        self.n = n
        self.depth = depth(self.mother, self.father) if depth_ is None else \
            np.asarray(depth_, dtype=np.int32)
        self.order = np.lexsort((np.arange(n), self.depth)).astype(np.int64)
        self._build()
        self._Lt = None

    def _build(self):
        n = self.n
        mother, father, order = self.mother, self.father, self.order
        pos = np.empty(n, dtype=np.int64)
        pos[order] = np.arange(n)
        D = np.zeros(n)
        F = np.zeros(n)
        # L in topological positions (rows and columns), grown one level at a time
        bounds = np.flatnonzero(np.diff(self.depth[order])) + 1
        starts = np.concatenate([[0], bounds])
        stops = np.concatenate([bounds, [n]])
        blocks = []
        done = sp.csr_matrix((0, n))        # the rows of L computed so far, (a, n)
        for a, b in zip(starts, stops):
            nodes = order[a:b]
            k = b - a
            m, f = mother[nodes], father[nodes]
            hm, hf = m >= 0, f >= 0
            Fm = np.where(hm, F[np.maximum(m, 0)], 0.0)
            Ff = np.where(hf, F[np.maximum(f, 0)], 0.0)
            D[nodes] = np.where(hm & hf, 0.5 - (Fm + Ff) / 4,
                                np.where(hm | hf, 0.75 - (Fm + Ff) / 4, 1.0))
            blk = sp.csr_matrix((np.ones(k), (np.arange(k), np.arange(a, b))), shape=(k, n))
            if a > 0:
                r = np.concatenate([np.flatnonzero(hm), np.flatnonzero(hf)])
                c = np.concatenate([pos[m[hm]], pos[f[hf]]])
                Pu = sp.csr_matrix((np.full(r.size, 0.5), (r, c)), shape=(k, a))
                blk = (blk + Pu @ done).tocsr()
            blk.sum_duplicates()
            blk.sort_indices()
            # Meuwissen-Luo: A_ii = sum_j L_ij^2 D_j (D of this level is already set)
            F[nodes] = np.asarray(blk.multiply(blk).tocsr() @ D[order]).ravel() - 1.0
            blocks.append(blk)
            done = sp.vstack(blocks, format='csr')
        Ltopo = done
        # back to node order: L[i, j] = Ltopo[pos[i], pos[j]]
        L = Ltopo[pos][:, pos].tocsr()
        L.sort_indices()
        F[np.abs(F) < 1e-15] = 0.0
        if np.any(D <= 0):
            raise ValueError('a Mendelian sampling variance is not positive (an inbreeding '
                             'coefficient of 1); the pedigree is invalid')
        self.L, self.D, self.F = L, D, F

    @property
    def Lt(self):
        """L' as CSR (cached)."""
        if self._Lt is None:
            self._Lt = self.L.T.tocsr()
            self._Lt.sort_indices()
        return self._Lt

    def kinship(self, a, b):
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
        shape = a.shape
        a, b = a.ravel(), b.ravel()
        out = np.empty(a.size)
        for s in range(0, a.size, _PAIR_CHUNK):
            La = self.L[a[s:s + _PAIR_CHUNK]]
            Lb = self.L[b[s:s + _PAIR_CHUNK]]
            out[s:s + _PAIR_CHUNK] = 0.5 * np.asarray(La.multiply(Lb) @ self.D).ravel()
        return out.reshape(shape)

    def kinship_matrix(self, nodes=None, sparse=False):
        L = self.L if nodes is None else self.L[np.asarray(nodes, dtype=np.int64)]
        Phi = (L @ sp.diags(0.5 * self.D) @ L.T).tocsr()
        Phi.sort_indices()
        return Phi if sparse else Phi.toarray()

    def a_inverse(self):
        n = self.n
        hm, hf = self.mother >= 0, self.father >= 0
        r = np.concatenate([np.arange(n), np.flatnonzero(hm), np.flatnonzero(hf)])
        c = np.concatenate([np.arange(n), self.mother[hm], self.father[hf]])
        v = np.concatenate([np.ones(n), np.full(hm.sum(), -0.5), np.full(hf.sum(), -0.5)])
        IP = sp.csr_matrix((v, (r, c)), shape=(n, n))
        Q = (IP.T @ sp.diags(1.0 / self.D) @ IP).tocsr()
        Q.sum_duplicates()
        Q.sort_indices()
        return Q


def ancestry(mother, father):
    """L = (I - P)^-1 as an (N, N) CSR matrix in node order: L[i, j] is the expected fraction
    of node i's genome inherited from node j (L[i, i] = 1; zero unless j is i or an
    ancestor of i)."""
    return Henderson(mother, father).L


def inbreeding(mother, father):
    """(N,) inbreeding coefficients F (Meuwissen and Luo 1992; see the module docstring)."""
    return Henderson(mother, father).F


def mendelian_variance(mother, father):
    """(N,) Mendelian sampling variances D, in units of the founders' genetic variance."""
    return Henderson(mother, father).D


def kinship(mother, father, a, b):
    """Kinship phi(a[k], b[k]) of each pair of node indices (broadcast against each other)."""
    return Henderson(mother, father).kinship(a, b)


def kinship_matrix(mother, father, nodes=None, sparse=False):
    """Kinship matrix Phi among `nodes` (default all), row and column r = nodes[r]: a dense
    ndarray, or with sparse=True a CSR matrix with zeros not stored."""
    return Henderson(mother, father).kinship_matrix(nodes, sparse)


def a_inverse(mother, father):
    """Henderson's A^-1 = (I - P)' D^-1 (I - P), the inverse of A = 2 Phi over all nodes, as
    an (N, N) CSR matrix with sorted indices (the precision matrix of the genotypes in sigma
    units).  Its pattern links each node to its parents and its mates with a common child."""
    return Henderson(mother, father).a_inverse()


def degree_of_kinship(phi):
    """Degree of relationship of each kinship value: round(-log2(phi) - 1) (degree 0: self or
    a twin, 1: parent, child, full sib, 2: half sib, grandparent, ...; the convention of
    falconer.ped_impute.types.degree_of_kinship), and -1 where phi <= 0 or NaN."""
    phi = np.asarray(phi, dtype=np.float64)
    out = np.full(phi.shape, -1, dtype=np.int64)
    ok = phi > 0
    out[ok] = np.maximum(np.rint(-np.log2(phi[ok]) - 1), 0).astype(np.int64)
    return out


def relatives_of(hend, nodes, max_degree, min_degree=1, candidates=None):
    """The relatives of each node in `nodes` whose degree is in [min_degree, max_degree],
    from a Henderson record: (indptr, rel, phi, deg), a CSR layout with one row per query
    node, the relatives of a row sorted by node index.  The query node itself (degree 0) is
    listed only when min_degree is 0.  candidates: optional (N,) bool mask of the nodes that
    may be listed (e.g. the genotyped ones)."""
    nodes = np.asarray(nodes, dtype=np.int64).ravel()
    lo = 2.0 ** -(max_degree + 1.5)     # the smallest kinship of degree max_degree
    Lt = hend.Lt
    ptr, rel, phi, deg = [np.zeros(1, dtype=np.int64)], [], [], []
    total = 0
    # a deep pedigree makes kinship rows dense (everyone shares founders): bound the chunk
    chunk = int(max(64, min(_ROW_CHUNK, _ENTRY_BUDGET // max(hend.n, 1))))
    for s in range(0, nodes.size, chunk):
        q = nodes[s:s + chunk]
        K = (hend.L[q] @ sp.diags(0.5 * hend.D) @ Lt).tocsr()
        K.sum_duplicates()
        K.sort_indices()
        rows = np.repeat(np.arange(q.size), np.diff(K.indptr))
        cols, vals = K.indices.astype(np.int64), K.data
        keep = vals >= lo
        if candidates is not None:
            keep &= candidates[cols]
        d = degree_of_kinship(vals)
        keep &= (d >= min_degree) & (d <= max_degree)
        if min_degree > 0:
            keep &= cols != q[rows]
        rows, cols, vals, d = rows[keep], cols[keep], vals[keep], d[keep]
        counts = np.bincount(rows, minlength=q.size)
        ptr.append(total + np.cumsum(counts))
        total += int(counts.sum())
        rel.append(cols)
        phi.append(vals)
        deg.append(d)
    indptr = np.concatenate(ptr)
    cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt))
    return indptr, cat(rel, np.int64), cat(phi, np.float64), cat(deg, np.int64)
