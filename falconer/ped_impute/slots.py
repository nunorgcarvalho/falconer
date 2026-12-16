r"""The slot partition of pedImpute: pedigrees as identifications of slots (design sections 2.1
and 2.2).

Slots.  Every sampled person i (a row, 0 <= i < n) has slots: i itself, its mother M(i) and
father F(i), their parents, and so on to depth D (default 3, great-grandparents), so
S = 2**(D + 1) - 1 slots per person (15 for D = 3).  A slot is named by its path from the
person, read outward: '' is i, 'M' its mother, 'FM' its father's mother.  In arrays a slot is
the global index i * S + k, where k is the heap index of the path (k = 0 for '', and the
mother and father of heap index k are 2k + 1 and 2k + 2): `path_index`, `slot_path`.

Hypotheses.  A pedigree hypothesis H is an equivalence relation on the slots (which slots are
the same person), held by `Partition` as a union-find structure, that satisfies

1. closure: if s ~ t then M(s) ~ M(t) and F(s) ~ F(t) (kept by congruence closure at every
   identification);
2. sex: mother slots are female and father slots male, a sampled person is identified only with
   slots of their own sex (unknown sex takes the slot's), and two sampled people are never one
   person (twins and duplicates are merged before);
3. no cycles: nobody is their own ancestor;
4. age: with birth years b, a parent is older than a child by at least `min_gap` years,
   $b_{\mathrm{parent}} \le b_{\mathrm{child}} - g$ on every parent edge, and every latent person
   must admit such a birth year.

An identification that breaks one raises `PartitionConflict` and leaves the partition as it
was (`identify`, `identify_all`); `with_identified` returns a new partition or None, which is
what a search wants.  "Everyone unrelated" is `Partition(n, ...)` with no identifications.
`generators(i, j, code)` lists the smallest sets of identifications that make j the given type
of relative of i, one list per variant (side and line), as in the table of section 2.1.

The quotient.  Each class of the partition is one person; the classes with their mother and
father classes form the quotient pedigree (`Partition.quotient`).  Classes without parent
slots (the depth-D slots, and anything identified only with them) are founders: unrelated
and not inbred.  Pair types and kinship are read off the quotient with the same functions that
read them off any pedigree given as parent arrays (`relationship`, `kinship_pairs`,
`kinship_matrix`, `inbreeding`).  `Partition.from_parents` builds the partition a known
pedigree implies.

Pair types (section 2.2).  For a pair (i, j), take the common ancestors (including i and j
themselves) and keep the most recent ones (MRCAs: those with no other common ancestor below
them).  When every route from i or j up to a common ancestor passes through exactly one MRCA,
i and j each reach every MRCA by one route only, and the pair has no Wright path (two routes
up to a common ancestor that meet only there) besides the ones through the MRCAs:

- one MRCA at u generations above i and v above j gives the type (u, v, 1);
- two MRCAs that are the mother and father of one person on i's route and of one person on
  j's route give (u, v, 2);
- two such couples at u = v = 2 give double first cousins, 'u2v2a4';

no common ancestor gives 'UN', and anything else (two lines of descent, related members of
the MRCA couple, i or j inbred through the MRCA) is complex, 'CX'.  An inbred MRCA keeps the
type (as popstatgensim's `Pedigree.relate` labels it); its effect is in the kinship.  `relationship` returns the raw code 'u{u}v{v}a{a}' (any u, v) with
the orientation, the sexes on i's side ('m'/'f' from i outward: for a = 1 the u steps to the
MRCA, for a = 2 the u - 1 steps to the couple's child); `to_type_space` maps a raw code to the
version-1 type space of `types` (explicit through degree 3 and DFC, then 'deg{d}').

Kinship.  Pedigree (expected) kinship, exact for any acyclic pedigree including inbreeding,
by Henderson's decomposition $2\Phi = T D T^\top$: $T_{xs}$ is the expected fraction of x's
genome inherited from ancestor s ($\sum 2^{-\text{steps}}$ over routes, $T_{xx} = 1$) and
$D_s = 1 - (2 + F'_{M(s)} + F'_{F(s)})/4$ the Mendelian-sampling variance of s, with
$F' = -1$ for an unknown parent (so $D = 1$ for a founder and $1/2$ for an outbred child of
two known parents); $F_x = \phi(M(x), F(x))$ is computed one generation at a time.  So
$\phi(x, x) = (1 + F_x)/2$, and in an outbred pedigree a relationship of type (u, v, a) has
$\phi = a\,2^{-(u + v + 1)}$.

Couples and orientation.  A couple is the pair (mother class, father class) of a class that
has parents.  With no sex-specific genetic evidence the labels "mother" and "father" of a
latent couple are arbitrary: swapping them (swapping the subtrees above them) gives a mirror
hypothesis that no data can tell apart.  Couples that share a member must swap together, so
the unit is a group: the couples of one connected component of the graph whose edges are
couples.  A group is oriented when one of its member classes holds a sampled person of known
sex, or was pinned with `orient` (side evidence); otherwise it is unoriented, and the search
enumerates one of the mirror images and weighs it by `multiplicity()` (the number of distinct
images, 2 for each group whose swap changes the hypothesis).  `canonical_key()` is the same for
all mirror images and different for different pedigrees, so two search paths that reach the
same pedigree, or mirror images of it, are stored once.  It is exact up to MAX_EXACT_GROUPS
unoriented groups whose swap matters and a greedy local minimum beyond (documented there).

Public names: PartitionConflict, Partition, Quotient, Couple, DEFAULT_DEPTH, DEFAULT_MIN_GAP,
MAX_EXACT_GROUPS, n_slots, slot_depth, slot_path, path_index, relationship, to_type_space,
kinship_pairs, kinship_matrix, inbreeding.
"""
import itertools
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from . import types as _types
from . import schema as _schema

__all__ = ['PartitionConflict', 'Partition', 'Quotient', 'Couple', 'DEFAULT_DEPTH',
           'DEFAULT_MIN_GAP', 'MAX_EXACT_GROUPS', 'n_slots', 'slot_depth', 'slot_path',
           'path_index', 'relationship', 'to_type_space', 'kinship_pairs', 'kinship_matrix',
           'inbreeding']

DEFAULT_DEPTH = 3           # great-grandparents (design section 2.1)
DEFAULT_MIN_GAP = 13.0      # years between a parent's birth and a child's (as h2est)
MAX_EXACT_GROUPS = 12       # canonical_key enumerates 2**k mirror images up to this k
_DENSE_MAX = 2000           # ancestral closures up to this size use dense T (kinship)


class PartitionConflict(ValueError):
    """An identification breaks a constraint.  `reason` is 'sampled' (two sampled people in
    one class), 'sex', 'cycle' or 'age'."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


# ---- slots -----------------------------------------------------------------------------------

def n_slots(depth=DEFAULT_DEPTH):
    """Slots per person at depth D: 2**(D + 1) - 1."""
    return 2 ** (int(depth) + 1) - 1


def slot_depth(k):
    """Generations from the person to the slot of heap index k (0 for the person)."""
    return (int(k) + 1).bit_length() - 1


def path_index(path):
    """Heap index of a path of 'M'/'F' read from the person outward ('' -> 0, 'M' -> 1,
    'F' -> 2, 'MM' -> 3, 'MF' -> 4, ...)."""
    k = 0
    for c in str(path).upper():
        if c == 'M':
            k = 2 * k + 1
        elif c == 'F':
            k = 2 * k + 2
        else:
            raise ValueError('a slot path is made of M and F, got %r' % (path,))
    return k


def slot_path(k):
    """The path ('' or 'M'/'F' letters, read outward) of heap index k."""
    k = int(k)
    out = []
    while k > 0:
        p = (k - 1) // 2
        out.append('M' if k == 2 * p + 1 else 'F')
        k = p
    return ''.join(reversed(out))


class _Layout:
    """Static arrays of a slot layout (n people, depth D), shared by every partition of it."""

    _cache = {}

    def __init__(self, n, depth):
        S = n_slots(depth)
        self.n, self.depth, self.S, self.N = n, depth, S, n * S
        k = np.arange(S)
        dep = np.array([slot_depth(x) for x in range(S)])
        self.k = np.tile(k, n)
        self.person = np.repeat(np.arange(n), S)
        self.inner_k = k[dep < depth]                      # heap indices with parent slots
        inner = (dep < depth)[self.k]
        self.inner = np.flatnonzero(inner)                 # global slots with parent slots
        base = self.person[self.inner] * S
        self.mslot = base + 2 * self.k[self.inner] + 1
        self.fslot = base + 2 * self.k[self.inner] + 2
        self.self_slots = np.arange(n) * S
        # role sex of the parent slots: 0 for mother (odd k), 1 for father (even k > 0)
        role = np.where(self.k % 2 == 1, 0, 1).astype(np.int8)
        role[self.k == 0] = -1
        self.role = role

    @classmethod
    def get(cls, n, depth):
        key = (n, depth)
        if key not in cls._cache:
            cls._cache[key] = cls(n, depth)
        return cls._cache[key]


def _sex_array(sex, n):
    if sex is None:
        return np.full(n, _schema.SEX_UNKNOWN, dtype=np.int8)
    s = np.asarray(sex)
    if s.shape != (n,):
        raise ValueError('sex must have one entry per sampled person (%d)' % n)
    if not np.isin(s, (-1, 0, 1)).all():
        raise ValueError('sex is coded 0 female, 1 male, -1 unknown')
    return s.astype(np.int8)


def _year_array(birth_year, n):
    if birth_year is None:
        return np.full(n, np.nan)
    b = np.asarray(birth_year, dtype=np.float64)
    if b.shape != (n,):
        raise ValueError('birth_year must have one entry per sampled person (%d)' % n)
    return b.copy()


def _rgs_key(labels):
    """Key of a partition given as a label per slot: labels renumbered by first appearance
    (a restricted growth string), as big-endian bytes, so equal partitions give equal keys and
    bytes order is lexicographic order."""
    labels = np.asarray(labels)
    uniq, first, inv = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(uniq.size, dtype=np.int64)
    rank[np.argsort(first, kind='stable')] = np.arange(uniq.size)
    return rank[inv.ravel()].astype('>i4').tobytes()


# ---- kinship on parent arrays -------------------------------------------------------------------

def _as_parents(mother, father):
    m = np.ascontiguousarray(np.asarray(mother, dtype=np.int64).ravel())
    f = np.ascontiguousarray(np.asarray(father, dtype=np.int64).ravel())
    if m.size != f.size:
        raise ValueError('mother and father must have the same length')
    n = m.size
    for name, p in (('mother', m), ('father', f)):
        if ((p < -1) | (p >= n)).any():
            raise ValueError('%s must hold -1 or an index in [0, %d)' % (name, n))
        if (p == np.arange(n)).any():
            raise ValueError('a person cannot be their own %s' % name)
    both = (m >= 0) & (f >= 0)
    if (m[both] == f[both]).any():
        raise ValueError('mother and father of a person must differ')
    return m, f


def _closure(m, f, nodes):
    """Sorted nodes and all their ancestors."""
    seen = np.zeros(m.size, dtype=bool)
    front = np.unique(np.asarray(nodes, dtype=np.int64))
    while front.size:
        seen[front] = True
        par = np.concatenate([m[front], f[front]])
        par = par[par >= 0]
        front = np.unique(par[~seen[par]])
    return np.flatnonzero(seen)


class _Henderson:
    """T, D and F over the ancestral closure of `nodes` (module notes)."""

    def __init__(self, m, f, nodes):
        clo = _closure(m, f, nodes)
        nc = clo.size
        pos = np.full(m.size, -1, dtype=np.int64)
        pos[clo] = np.arange(nc)
        lm = np.where(m[clo] >= 0, pos[np.maximum(m[clo], 0)], -1)
        lf = np.where(f[clo] >= 0, pos[np.maximum(f[clo], 0)], -1)
        lev = np.zeros(nc, dtype=np.int64)
        hm, hf = lm >= 0, lf >= 0
        for _ in range(nc + 2):
            new = np.zeros(nc, dtype=np.int64)
            new[hm] = lev[lm[hm]] + 1
            new[hf] = np.maximum(new[hf], lev[lf[hf]] + 1)
            if np.array_equal(new, lev):
                break
            lev = new
        else:
            raise ValueError('the pedigree has a cycle (someone is their own ancestor)')
        order = np.argsort(lev, kind='stable')
        rank = np.empty(nc, dtype=np.int64)
        rank[order] = np.arange(nc)
        lm = np.where(lm[order] >= 0, rank[np.maximum(lm[order], 0)], -1)
        lf = np.where(lf[order] >= 0, rank[np.maximum(lf[order], 0)], -1)
        lev = lev[order]
        self.nodes = clo[order]
        self.pos = np.full(m.size, -1, dtype=np.int64)
        self.pos[self.nodes] = np.arange(nc)
        F = np.zeros(nc)
        D = np.ones(nc)
        bounds = np.searchsorted(lev, np.arange(int(lev.max(initial=0)) + 2))
        self.dense = nc <= _DENSE_MAX
        T = np.zeros((nc, nc)) if self.dense else sp.csr_matrix((0, nc))
        for L in range(len(bounds) - 1):
            a, b = int(bounds[L]), int(bounds[L + 1])
            k = b - a
            if k == 0:
                continue
            pm, pf = lm[a:b], lf[a:b]
            if self.dense:
                # T_x = e_x + (T_M(x) + T_F(x)) / 2, the parents' rows already final
                T[np.arange(a, b), np.arange(a, b)] = 1.0
                if L > 0:
                    for par in (pm, pf):
                        h = np.flatnonzero(par >= 0)
                        T[a + h, :a] += 0.5 * T[par[h], :a]
                Tp = T
            else:
                ident = sp.csr_matrix((np.ones(k), (np.arange(k), np.arange(a, b))),
                                      shape=(k, nc))
                if L == 0:
                    Tl = ident
                else:
                    r = np.concatenate([np.flatnonzero(pm >= 0), np.flatnonzero(pf >= 0)])
                    c = np.concatenate([pm[pm >= 0], pf[pf >= 0]])
                    Sel = sp.csr_matrix((np.full(r.size, 0.5), (r, c)), shape=(k, a))
                    Tl = (Sel @ T[:a] + ident).tocsr()
                Tp = T
            if L > 0:
                both = np.flatnonzero((pm >= 0) & (pf >= 0))
                if both.size:
                    if self.dense:
                        X = Tp[pm[both], :a] * Tp[pf[both], :a]
                        F[a + both] = 0.5 * (X @ D[:a])
                    else:
                        X = Tp[pm[both]].multiply(Tp[pf[both]])
                        F[a + both] = 0.5 * np.asarray(X @ D).ravel()
                Fm = np.where(pm >= 0, F[np.maximum(pm, 0)], -1.0)
                Ff = np.where(pf >= 0, F[np.maximum(pf, 0)], -1.0)
                D[a:b] = 1.0 - (2.0 + Fm + Ff) / 4.0
            if not self.dense:
                T = sp.vstack([T, Tl], format='csr')
        self.T, self.D, self.F = T, D, F

    def rows(self, nodes):
        return self.T[self.pos[np.asarray(nodes, dtype=np.int64)]]

    def pairs(self, a, b):
        if self.dense:
            return 0.5 * ((self.rows(a) * self.rows(b)) @ self.D)
        X = self.rows(a).multiply(self.rows(b))
        return 0.5 * np.asarray(X @ self.D).ravel()

    def matrix(self, nodes):
        """Kinship among nodes, a scipy csr matrix (zeros not stored)."""
        Tq = self.rows(nodes)
        if self.dense:
            return sp.csr_matrix(0.5 * ((Tq * self.D) @ Tq.T))
        K = (0.5 * (Tq @ sp.diags(self.D) @ Tq.T)).tocsr()
        K.eliminate_zeros()
        return K

    def dense_matrix(self, nodes):
        """Dense (k, k) kinship matrix among nodes."""
        if self.dense:
            Tq = self.rows(nodes)
            return 0.5 * ((Tq * self.D) @ Tq.T)
        return self.matrix(nodes).toarray()


def kinship_pairs(mother, father, a, b):
    """Pedigree kinship $\\phi(a_k, b_k)$ of each pair, exact (module notes).

    mother, father   (N,) int: parents of every node, -1 when unknown (founders)
    a, b             int arrays of nodes, broadcast against each other
    Returns a float array of the broadcast shape; $\\phi(x, x) = (1 + F_x)/2$."""
    m, f = _as_parents(mother, father)
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
    shape = a.shape
    a, b = a.ravel(), b.ravel()
    if not a.size:
        return np.zeros(shape)
    H = _Henderson(m, f, np.concatenate([a, b]))
    return H.pairs(a, b).reshape(shape)


def kinship_matrix(mother, father, nodes):
    """Sparse pedigree kinship matrix (scipy csr, k x k) among `nodes`; zeros not stored."""
    m, f = _as_parents(mother, father)
    nodes = np.asarray(nodes, dtype=np.int64).ravel()
    if not nodes.size:
        return sp.csr_matrix((0, 0))
    return _Henderson(m, f, nodes).matrix(nodes)


def inbreeding(mother, father, nodes):
    """Inbreeding coefficient $F_x = \\phi(M(x), F(x))$ of each node (0 for a founder)."""
    m, f = _as_parents(mother, father)
    nodes = np.asarray(nodes, dtype=np.int64).ravel()
    if not nodes.size:
        return np.zeros(0)
    H = _Henderson(m, f, nodes)
    return H.F[H.pos[nodes]]


# ---- pair types on parent arrays --------------------------------------------------------------

def _routes_up(m, f, x, max_depth=None):
    """{ancestor: [route, ...]} of x within max_depth steps, x itself with route ''; a route is
    a string of 'm'/'f' from x outward."""
    out = {x: ['']}
    front = {x: ['']}
    d = 0
    limit = len(m) + 1
    while front and (max_depth is None or d < max_depth):
        if d > limit:
            raise ValueError('the pedigree has a cycle')
        nxt = {}
        for y, ps in front.items():
            for par, c in ((m[y], 'm'), (f[y], 'f')):
                if par >= 0:
                    nxt.setdefault(par, []).extend(p + c for p in ps)
        for y, ps in nxt.items():
            out.setdefault(y, []).extend(ps)
        front = nxt
        d += 1
    return out


def relationship(mother, father, i, j, *, max_depth=None, _lists=None):
    """Type of the pair (i, j) of nodes of a pedigree, from i's point of view (module notes).

    Returns (code, orientation): code is 'u{u}v{v}a{a}' (raw, any u and v; 'u0v0a1' when
    i == j), 'UN' or 'CX'; orientation is the sexes on i's side, '' when it does not apply.
    max_depth limits the routes followed (generations above i, j and the common ancestors),
    for deep pedigrees; None follows all of them."""
    if _lists is None:
        m, f = _as_parents(mother, father)
        m, f = m.tolist(), f.tolist()
    else:
        m, f = _lists
    i, j = int(i), int(j)
    if i == j:
        return _types.type_code(0, 0, 1), ''
    Ri = _routes_up(m, f, i, max_depth)
    Rj = _routes_up(m, f, j, max_depth)
    common = set(Ri) & set(Rj)
    if not common:
        return _types.UNRELATED, ''
    Rc = {c: _routes_up(m, f, c, max_depth) for c in common}
    mrca = [c for c in common
            if not any(c in Rc[d] for d in common if d != c)]
    # every route from i (from j) to a common ancestor passes through exactly one MRCA
    for R in (Ri, Rj):
        for s in common:
            through = 0
            for c in mrca:
                if s in Rc[c]:
                    for p in R[c]:
                        for q in Rc[c][s]:
                            if max_depth is None or len(p) + len(q) <= max_depth:
                                through += 1
            if through != len(R[s]):
                return _types.COMPLEX, ''
    if any(len(Ri[c]) != 1 or len(Rj[c]) != 1 for c in mrca):
        return _types.COMPLEX, ''
    if len(mrca) == 1:
        p, q = Ri[mrca[0]][0], Rj[mrca[0]][0]
        u, v, a, orient = len(p), len(q), 1, p
    else:
        # couples: two MRCAs reached through the same person on i's side and on j's side
        by_child = {}
        for c in mrca:
            p, q = Ri[c][0], Rj[c][0]
            if not p or not q:
                return _types.COMPLEX, ''
            by_child.setdefault((p[:-1], q[:-1]), []).append((p[-1], q[-1]))
        for ends in by_child.values():
            if sorted(ends) != [('f', 'f'), ('m', 'm')]:
                return _types.COMPLEX, ''
        keys = list(by_child)
        if len(keys) == 1:
            p, q = keys[0]
            u, v, a, orient = len(p) + 1, len(q) + 1, 2, p
        elif len(keys) == 2 and all(len(p) == 1 and len(q) == 1 for p, q in keys):
            u, v, a, orient = 2, 2, 4, ''
        else:
            return _types.COMPLEX, ''
    # no further line: the pair has exactly a Wright paths (routes up to a common ancestor
    # that meet only there).  More means the members of a couple are related, or the two
    # couples of double first cousins are; an inbred MRCA adds no path and keeps the type
    if _n_wright_paths(m, f, i, j, Ri, Rj, common) != a:
        return _types.COMPLEX, ''
    return _types.type_code(u, v, a), orient


def _route_nodes(m, f, x, route):
    out = [x]
    for c in route:
        x = m[x] if c == 'm' else f[x]
        out.append(x)
    return out


def _n_wright_paths(m, f, i, j, Ri, Rj, common):
    """Number of pairs of routes (i up to s, j up to s), s a common ancestor, that share no
    person but s."""
    n = 0
    for s in common:
        side = [set(_route_nodes(m, f, i, p)[:-1]) for p in Ri[s]]
        for q in Rj[s]:
            nq = _route_nodes(m, f, j, q)[:-1]
            n += sum(1 for sp in side if sp.isdisjoint(nq))
    return n


def to_type_space(code, d_max=None):
    """Map a raw code of `relationship` to the version-1 type space: explicit types are kept,
    any other u{u}v{v}a{a} becomes its degree class 'deg{d}', or 'UN' (background) when the
    degree exceeds d_max (None: no limit).  'UN' and 'CX' are kept."""
    if code in _types.TYPES:
        return code
    u, v, a = _types.parse_code(code)
    d = _types.degree_of_kinship(a * 0.5 ** (u + v + 1))
    if d_max is not None and d > int(d_max):
        return _types.UNRELATED
    return _types.degree_class(d)


# ---- the partition ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Quotient:
    """The quotient pedigree of a partition: one node per class.

    cls         (n * S,) class of every slot; classes are numbered by their first slot, so
                this array is also the partition's canonical labeling
    mother, father   (C,) parent class of each class, -1 for none (a founder)
    sex         (C,) int8 sex of each class (from the slot roles and the sampled people)
    row         (C,) sampled row in the class, -1 for a latent person
    pinned      (C,) bool, orientation pinned by `Partition.orient`
    level       (C,) generations above the founders (longest path)
    node_of_row (n,) class of each sampled person
    """
    cls: np.ndarray
    mother: np.ndarray
    father: np.ndarray
    sex: np.ndarray
    row: np.ndarray
    pinned: np.ndarray
    level: np.ndarray
    node_of_row: np.ndarray

    @property
    def n_classes(self):
        return len(self.mother)


@dataclass(frozen=True)
class Couple:
    """A couple of the quotient: the parent classes of `children` (classes), its mirror group,
    and whether the group is oriented (module notes)."""
    mother: int
    father: int
    children: tuple
    group: int
    oriented: bool


class Partition:
    """A pedigree hypothesis on n sampled people as a partition of their slots (module notes).

    Partition(n, sex=None, birth_year=None, *, depth=3, min_gap=13.0) is "everyone unrelated".
    sex is int8 per sampled person (0 female, 1 male, -1 unknown), birth_year a float per
    person (NaN unknown).  Slots are global indices (`slot(i, path)`).

    building     generators(i, j, code), identify(s, t), identify_all(pairs) (in place,
                 PartitionConflict), with_identified(pairs) (new or None), orient(s),
                 from_parents(mother, father, rows, ...) (a known pedigree)
    reading      same(s, t), quotient(), relationship(i, j), pair_type(i, j, d_max),
                 pair_types(d_max), kinship(i, j), kinship_slots(s, t), kinship_matrix()
    couples      couples(), mirror_groups(), multiplicity(), canonical_key(), canonical(),
                 key() (exact, labels as given)
    output       names(iids), pedigree_table(iids, block=, pedigree=, latent=)
    """

    def __init__(self, n, sex=None, birth_year=None, *, depth=DEFAULT_DEPTH,
                 min_gap=DEFAULT_MIN_GAP):
        n, depth = int(n), int(depth)
        if n < 0:
            raise ValueError('n must be non-negative')
        if depth < 1:
            raise ValueError('depth must be at least 1')
        L = _Layout.get(n, depth)
        self.n, self.depth, self.S = n, depth, L.S
        self.sex = _sex_array(sex, n)
        self.birth_year = _year_array(birth_year, n)
        self.min_gap = float(min_gap)
        self._L = L
        role = L.role.copy()
        role[L.self_slots] = self.sex
        self._parent = list(range(L.N))
        self._size = [1] * L.N
        self._csex = role.tolist()
        rows = np.full(L.N, -1, dtype=np.int64)
        rows[L.self_slots] = np.arange(n)
        self._row = rows.tolist()
        up = np.full(L.N, -1, dtype=np.int64)
        up[L.inner] = L.inner
        self._up = up.tolist()
        self._pin = [False] * L.N
        self._q = None
        self._H = None
        self._canon = None

    # -- basics ------------------------------------------------------------------------------

    @property
    def n_slots(self):
        return self._L.N

    def slot(self, i, path=''):
        """Global index of the slot `path` of sampled person i."""
        i, k = int(i), path_index(path)
        if not 0 <= i < self.n:
            raise IndexError('person %d out of range' % i)
        if slot_depth(k) > self.depth:
            raise ValueError('path %r is deeper than the partition (depth %d)' % (path, self.depth))
        return i * self.S + k

    def slot_name(self, s):
        """(person, path) of a global slot."""
        s = int(s)
        return s // self.S, slot_path(s % self.S)

    def copy(self):
        p = Partition.__new__(Partition)
        p.__dict__.update(self.__dict__)
        for a in ('_parent', '_size', '_csex', '_row', '_up', '_pin'):
            setattr(p, a, list(getattr(self, a)))
        p._canon = None
        return p

    def find(self, s):
        """Root slot of the class of slot s."""
        par = self._parent
        while par[s] != s:
            par[s] = par[par[s]]
            s = par[s]
        return s

    def same(self, s, t):
        """True when slots s and t are the same person under this hypothesis."""
        return self.find(int(s)) == self.find(int(t))

    def key(self):
        """Bytes identifying this partition exactly (labels as given)."""
        return _rgs_key(self.quotient().cls)

    def __eq__(self, other):
        return (isinstance(other, Partition) and other.n == self.n
                and other.depth == self.depth and other.key() == self.key())

    def __hash__(self):
        return hash(self.key())

    # -- identifications ---------------------------------------------------------------------

    def _merge(self, a, b, queue):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self._row[ra] >= 0 and self._row[rb] >= 0:
            raise PartitionConflict('sampled', 'sampled people %d and %d would be one person'
                                    % (self._row[ra], self._row[rb]))
        sa, sb = self._csex[ra], self._csex[rb]
        if sa >= 0 and sb >= 0 and sa != sb:
            raise PartitionConflict('sex', 'slots %s and %s have different sexes'
                                    % (self.slot_name(a), self.slot_name(b)))
        if self._size[ra] < self._size[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]
        self._csex[ra] = sa if sa >= 0 else sb
        self._row[ra] = max(self._row[ra], self._row[rb])
        self._pin[ra] = self._pin[ra] or self._pin[rb]
        ua, ub = self._up[ra], self._up[rb]
        if ua >= 0 and ub >= 0:
            S = self.S
            ba, ka, bb, kb = ua - ua % S, ua % S, ub - ub % S, ub % S
            queue.append((ba + 2 * ka + 1, bb + 2 * kb + 1))
            queue.append((ba + 2 * ka + 2, bb + 2 * kb + 2))
        elif ua < 0:
            self._up[ra] = ub

    def _identify_inplace(self, pairs):
        queue = [(int(s), int(t)) for s, t in pairs]
        for s, t in queue:
            if not (0 <= s < self._L.N and 0 <= t < self._L.N):
                raise IndexError('slot out of range')
        queue.reverse()
        while queue:
            a, b = queue.pop()
            self._merge(a, b, queue)
        self._q = None
        self._H = None
        self._canon = None
        self._check()

    def identify_all(self, pairs):
        """Identify every (s, t) slot pair, with closure; raise PartitionConflict (leaving the
        partition unchanged) if a constraint breaks.  Returns self."""
        work = self.copy()
        work._identify_inplace(pairs)
        self.__dict__.update(work.__dict__)
        return self

    def identify(self, s, t):
        """Identify slots s and t (see identify_all).  Returns self."""
        return self.identify_all([(s, t)])

    def with_identified(self, pairs):
        """A new partition with the pairs identified, or None if a constraint breaks."""
        work = self.copy()
        try:
            work._identify_inplace(pairs)
        except PartitionConflict:
            return None
        return work

    def orient(self, s):
        """Pin the orientation of the couple(s) the class of slot s is a member of (side
        evidence says which parent it is).  Returns self."""
        self._pin[self.find(int(s))] = True
        self._q = None
        self._canon = None
        return self

    # -- the quotient and the constraints ---------------------------------------------------

    def quotient(self):
        """The quotient pedigree (`Quotient`), cached until the next identification."""
        if self._q is None:
            self._q = self._build_quotient()
        return self._q

    def _build_quotient(self):
        L = self._L
        roots = np.asarray(self._parent, dtype=np.int64)
        while True:                                   # pointer jumping to the roots
            nxt = roots[roots]
            if np.array_equal(nxt, roots):
                break
            roots = nxt
        uniq, first, inv = np.unique(roots, return_index=True, return_inverse=True)
        order = np.argsort(first, kind='stable')
        rank = np.empty(uniq.size, dtype=np.int64)
        rank[order] = np.arange(uniq.size)
        cls = rank[inv.ravel()]
        root_of = uniq[order]
        nc = uniq.size
        mother = np.full(nc, -1, dtype=np.int64)
        father = np.full(nc, -1, dtype=np.int64)
        mother[cls[L.inner]] = cls[L.mslot]
        father[cls[L.inner]] = cls[L.fslot]
        sex = np.asarray(self._csex, dtype=np.int8)[root_of]
        row = np.asarray(self._row, dtype=np.int64)[root_of]
        pinned = np.asarray(self._pin, dtype=bool)[root_of]
        level = np.zeros(nc, dtype=np.int64)
        hm, hf = mother >= 0, father >= 0
        for _ in range(nc + 2):
            new = np.zeros(nc, dtype=np.int64)
            new[hm] = level[mother[hm]] + 1
            new[hf] = np.maximum(new[hf], level[father[hf]] + 1)
            if np.array_equal(new, level):
                break
            level = new
        else:
            raise PartitionConflict('cycle', 'someone would be their own ancestor')
        return Quotient(cls, mother, father, sex, row, pinned, level, cls[L.self_slots])

    def _check(self):
        q = self.quotient()          # raises on a cycle
        by = np.full(q.n_classes, np.nan)
        has = q.row >= 0
        by[has] = self.birth_year[q.row[has]]
        known = ~np.isnan(by)
        if not known.any():
            return
        lo = np.where(known, by, -np.inf)
        hi = np.where(known, by, np.inf)
        ch = np.concatenate([np.flatnonzero(q.mother >= 0), np.flatnonzero(q.father >= 0)])
        par = np.concatenate([q.mother[q.mother >= 0], q.father[q.father >= 0]])
        g = self.min_gap
        for _ in range(int(q.level.max(initial=0)) + 2):
            hi2 = hi.copy()
            np.minimum.at(hi2, par, hi[ch] - g)
            lo2 = lo.copy()
            np.maximum.at(lo2, ch, lo[par] + g)
            if np.array_equal(hi2, hi) and np.array_equal(lo2, lo):
                break
            hi, lo = hi2, lo2
        if (lo > hi + 1e-9).any():
            raise PartitionConflict('age', 'birth years leave no room for a parent at least '
                                    '%g years older than the child' % g)

    # -- pair types and kinship ---------------------------------------------------------------

    def relationship(self, i, j):
        """(raw code, orientation) of sampled people i and j, from i's point of view (see
        `relationship`)."""
        q = self.quotient()
        return relationship(None, None, q.node_of_row[int(i)], q.node_of_row[int(j)],
                            _lists=(q.mother.tolist(), q.father.tolist()))

    def pair_type(self, i, j, d_max=None):
        """Type code of the pair (i, j) in the version-1 type space (`to_type_space`)."""
        return to_type_space(self.relationship(i, j)[0], d_max)

    def pair_types(self, d_max=None):
        """(n, n) array of type codes, entry [i, j] from i's point of view."""
        q = self.quotient()
        lists = (q.mother.tolist(), q.father.tolist())
        out = np.empty((self.n, self.n), dtype=object)
        for i in range(self.n):
            for j in range(self.n):
                c = relationship(None, None, q.node_of_row[i], q.node_of_row[j], _lists=lists)[0]
                out[i, j] = to_type_space(c, d_max)
        return out.astype(str)

    def _henderson(self):
        if self._H is None:
            q = self.quotient()
            self._H = _Henderson(q.mother, q.father, np.arange(q.n_classes))
        return self._H

    def kinship_slots(self, s, t):
        """Kinship of the people in slots s and t (arrays broadcast)."""
        q = self.quotient()
        s, t = np.broadcast_arrays(np.asarray(s, dtype=np.int64), np.asarray(t, dtype=np.int64))
        return self._henderson().pairs(q.cls[s.ravel()], q.cls[t.ravel()]).reshape(s.shape)

    def kinship(self, i, j):
        """Kinship of sampled people i and j (arrays broadcast)."""
        q = self.quotient()
        i, j = np.broadcast_arrays(np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64))
        return self._henderson().pairs(q.node_of_row[i.ravel()],
                                       q.node_of_row[j.ravel()]).reshape(i.shape)

    def kinship_matrix(self):
        """Dense (n, n) kinship matrix among the sampled people."""
        q = self.quotient()
        return self._henderson().matrix(q.node_of_row).toarray()

    # -- couples and mirror images ------------------------------------------------------------

    def couples(self):
        """The couples of the quotient (list of `Couple`), in order of their first child."""
        q = self.quotient()
        nc = q.n_classes
        kids = np.flatnonzero(q.mother >= 0)
        keys = q.mother[kids] * nc + q.father[kids]
        order = {}
        for c, k in zip(kids.tolist(), keys.tolist()):
            order.setdefault(k, []).append(c)
        uf = list(range(nc))

        def fnd(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        for k in order:
            a, b = fnd(k // nc), fnd(k % nc)
            if a != b:
                uf[max(a, b)] = min(a, b)
        orient = {}
        for k in order:
            g = fnd(k // nc)
            for member in (k // nc, k % nc):
                r = q.row[member]
                if q.pinned[member] or (r >= 0 and self.sex[r] >= 0):
                    orient[g] = True
        return [Couple(k // nc, k % nc, tuple(ch), fnd(k // nc), orient.get(fnd(k // nc), False))
                for k, ch in order.items()]

    def _image(self, flip):
        """Slot labels (classes of this partition) of the mirror image that swaps the parents
        of every class where flip is True."""
        q, L = self.quotient(), self._L
        m = np.where(flip, q.father, q.mother)
        f = np.where(flip, q.mother, q.father)
        C = np.empty((self.n, self.S), dtype=np.int64)
        C[:, 0] = q.node_of_row
        for k in L.inner_k:
            C[:, 2 * k + 1] = m[C[:, k]]
            C[:, 2 * k + 2] = f[C[:, k]]
        return C.ravel()

    def _image_people(self, flip, people):
        """Slot labels of the sampled people `people` (1-D int array) under one flip mask."""
        q, L = self.quotient(), self._L
        m = np.where(flip, q.father, q.mother)
        f = np.where(flip, q.mother, q.father)
        C = np.empty((people.size, self.S), dtype=np.int64)
        C[:, 0] = q.node_of_row[people]
        for k in L.inner_k:
            C[:, 2 * k + 1] = m[C[:, k]]
            C[:, 2 * k + 2] = f[C[:, k]]
        return C.ravel()

    def _image_people_batch(self, flips, people):
        """(I, len(people) * S) slot labels of `people` under flip masks `flips` (I, C)."""
        q, L = self.quotient(), self._L
        I = flips.shape[0]
        m = np.where(flips, q.father[None, :], q.mother[None, :])
        f = np.where(flips, q.mother[None, :], q.father[None, :])
        C = np.empty((I, people.size, self.S), dtype=np.int64)
        C[:, :, 0] = q.node_of_row[people][None, :]
        rows = np.arange(I)[:, None]
        for k in L.inner_k:
            x = C[:, :, k]
            C[:, :, 2 * k + 1] = m[rows, x]
            C[:, :, 2 * k + 2] = f[rows, x]
        return C.reshape(I, -1)

    def _quotient_components(self):
        """Root id per quotient class for undirected parent-child connected components."""
        q = self.quotient()
        nc = q.n_classes
        uf = list(range(nc))

        def fnd(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        mo_l, fa_l = q.mother.tolist(), q.father.tolist()
        for c in range(nc):
            m_ = mo_l[c]
            if m_ >= 0:
                ra, rb = fnd(c), fnd(m_)
                if ra != rb:
                    uf[max(ra, rb)] = min(ra, rb)
                rc = fnd(fa_l[c])
                ra = fnd(c)
                if ra != rc:
                    uf[max(ra, rc)] = min(ra, rc)
        return [fnd(c) for c in range(nc)]

    def _component_canonical_flip(self, masks=None, people_order=None,
                                  exact_groups=MAX_EXACT_GROUPS):
        """Exact mirror-group flip vector minimizing the RGS key over `people_order` (default
        0..n-1), factored independently by quotient connected components.

        Because every flip preserves the set of classes appearing in any single person's
        slots and distinct quotient components have disjoint class sets, the global RGS
        lexicographic minimum decomposes identically across connected components."""
        q = self.quotient()
        nc = q.n_classes
        if masks is None:
            masks = self.mirror_groups()
        flip = np.zeros(nc, dtype=bool)
        if not masks:
            return flip
        comp_of = self._quotient_components()
        comp_masks = {}
        for mk in masks:
            nz = np.flatnonzero(mk)
            if nz.size:
                comp_masks.setdefault(comp_of[int(nz[0])], []).append(mk)
        if not comp_masks:
            return flip
        p_ord = (range(self.n) if people_order is None
                 else np.asarray(people_order, dtype=np.int64).tolist())
        nor = q.node_of_row.tolist()
        comp_people = {}
        for p in p_ord:
            r = comp_of[nor[p]]
            if r in comp_masks:
                comp_people.setdefault(r, []).append(p)
        from . import keys as _keys
        for r, cmasks in comp_masks.items():
            plist = comp_people.get(r)
            if not plist:
                continue
            p_arr = np.array(plist, dtype=np.int64)
            k_r = len(cmasks)
            if k_r == 1:
                mk = cmasks[0]
                k0 = _rgs_key(self._image_people(np.zeros(nc, dtype=bool), p_arr))
                k1 = _rgs_key(self._image_people(mk, p_arr))
                if k1 < k0:
                    flip |= mk
            elif k_r <= exact_groups:
                bits = ((np.arange(1 << k_r, dtype=np.int64)[:, None]
                         >> np.arange(k_r - 1, -1, -1, dtype=np.int64)[None, :]) & 1)
                flips = (bits @ np.array(cmasks, dtype=np.int64)) % 2 == 1
                lab = _keys.relabel_rows(self._image_people_batch(flips, p_arr)).astype('>i4')
                best_i = min(range(lab.shape[0]), key=lambda i: lab[i].tobytes())
                flip |= flips[best_i]
            else:
                cur_fl = np.zeros(nc, dtype=bool)
                cur_k = _rgs_key(self._image_people(cur_fl, p_arr))
                improved = True
                while improved:
                    improved = False
                    for mk in cmasks:
                        cand_fl = cur_fl ^ mk
                        k = _rgs_key(self._image_people(cand_fl, p_arr))
                        if k < cur_k:
                            cur_k, cur_fl, improved = k, cand_fl, True
                flip |= cur_fl
        return flip

    def mirror_groups(self):
        """Flip masks (bool per class: swap its parents) of the unoriented groups whose swap
        changes the partition."""
        q = self.quotient()
        base = _rgs_key(q.cls)
        masks = {}
        for c in self.couples():
            if not c.oriented:
                mk = masks.setdefault(c.group, np.zeros(q.n_classes, dtype=bool))
                mk[list(c.children)] = True
        return [mk for g, mk in sorted(masks.items())
                if _rgs_key(self._image(mk)) != base]

    def mirror_keys(self):
        """Keys of the distinct mirror images (this partition's among them); exact up to
        MAX_EXACT_GROUPS groups, otherwise None."""
        masks = self.mirror_groups()
        if len(masks) > MAX_EXACT_GROUPS:
            return None
        q = self.quotient()
        keys = set()
        for bits in itertools.product((False, True), repeat=len(masks)):
            flip = np.zeros(q.n_classes, dtype=bool)
            for b, mk in zip(bits, masks):
                if b:
                    flip ^= mk
            keys.add(_rgs_key(self._image(flip)))
        return keys

    def multiplicity(self):
        """Number of distinct mirror images of this hypothesis (1 when every group is oriented
        or symmetric); factored by quotient connected components (exact per component up to
        MAX_EXACT_GROUPS groups, 2**k_r for larger components)."""
        masks = self.mirror_groups()
        if not masks:
            return 1
        q = self.quotient()
        comp_of = self._quotient_components()
        comp_masks = {}
        for mk in masks:
            nz = np.flatnonzero(mk)
            if nz.size:
                comp_masks.setdefault(comp_of[int(nz[0])], []).append(mk)
        nor = q.node_of_row.tolist()
        comp_people = {}
        for p in range(self.n):
            r = comp_of[nor[p]]
            if r in comp_masks:
                comp_people.setdefault(r, []).append(p)
        from . import keys as _keys
        mult = 1
        for r, cmasks in comp_masks.items():
            k_r = len(cmasks)
            if k_r == 1:
                mult *= 2
            elif k_r <= MAX_EXACT_GROUPS:
                p_arr = np.array(comp_people[r], dtype=np.int64)
                bits = ((np.arange(1 << k_r, dtype=np.int64)[:, None]
                         >> np.arange(k_r - 1, -1, -1, dtype=np.int64)[None, :]) & 1)
                flips = (bits @ np.array(cmasks, dtype=np.int64)) % 2 == 1
                lab = _keys.relabel_rows(self._image_people_batch(flips, p_arr)).astype('>i4')
                mult *= len({row.tobytes() for row in lab})
            else:
                mult *= 2 ** k_r
        return mult

    def _canonical_flip(self):
        return self._component_canonical_flip()

    def canonical_key(self):
        """Key shared by all mirror images of this hypothesis: the smallest image key.  Exact
        per quotient connected component up to MAX_EXACT_GROUPS unoriented groups whose swap
        matters; beyond that a greedy local minimum on that component, which can fail to merge
        some mirror images (never merges different pedigrees)."""
        return _rgs_key(self._image(self._canonical_flip()))

    def canonical(self):
        """The mirror image whose key is `canonical_key()`, as a new partition."""
        if self._canon is not None:
            return self._canon
        q = self.quotient()
        flip = self._canonical_flip()
        if not flip.any():
            self._canon = self
            return self
        c = self._from_classes(self._image(flip), q.pinned)
        c._canon = c
        self._canon = c
        return c

    # -- construction from labels or a known pedigree -------------------------------------------

    def _from_classes(self, labels, pinned=None):
        """A partition like self (n, sex, ages, depth) whose classes are given as a label per
        slot; the labeling must be closed.  `pinned` is per label (or None)."""
        L = self._L
        labels = np.asarray(labels, dtype=np.int64)
        uniq, first, inv = np.unique(labels, return_index=True, return_inverse=True)
        inv = inv.ravel()
        nc = uniq.size
        # closure
        mo = inv[L.mslot]
        pair = np.unique(inv[L.inner] * nc + mo)
        if np.unique(pair // nc).size != pair.size:
            raise ValueError('the labeling is not closed (one class with two mothers)')
        fa = inv[L.fslot]
        pair = np.unique(inv[L.inner] * nc + fa)
        if np.unique(pair // nc).size != pair.size:
            raise ValueError('the labeling is not closed (one class with two fathers)')
        role = L.role.copy()
        role[L.self_slots] = self.sex
        has = role >= 0
        smin = np.full(nc, 9, dtype=np.int64)
        smax = np.full(nc, -1, dtype=np.int64)
        np.minimum.at(smin, inv[has], role[has])
        np.maximum.at(smax, inv[has], role[has])
        if ((smax >= 0) & (smin != smax)).any():
            raise PartitionConflict('sex', 'a class holds slots of both sexes')
        nself = np.bincount(inv[L.self_slots], minlength=nc)
        if (nself > 1).any():
            raise PartitionConflict('sampled', 'two sampled people would be one person')
        p = Partition.__new__(Partition)
        p.__dict__.update(self.__dict__)
        rep = first                                  # root slot of each class
        parent = rep[inv]
        p._parent = parent.tolist()
        size = np.zeros(L.N, dtype=np.int64)
        size[rep] = np.bincount(inv, minlength=nc)
        p._size = size.tolist()
        csex = np.full(L.N, -1, dtype=np.int64)
        csex[rep] = smax
        p._csex = csex.tolist()
        row = np.full(L.N, -1, dtype=np.int64)
        row[rep[inv[L.self_slots]]] = np.arange(self.n)
        p._row = row.tolist()
        up = np.full(L.N, -1, dtype=np.int64)
        upc = np.full(nc, -1, dtype=np.int64)
        np.maximum.at(upc, inv[L.inner], L.inner)
        up[rep] = upc
        p._up = up.tolist()
        pin = np.zeros(L.N, dtype=bool)
        if pinned is not None:
            pinned = np.asarray(pinned, dtype=bool)
            pin[rep] = pinned[uniq]
        p._pin = pin.tolist()
        p._q = None
        p._H = None
        p._canon = None
        p._check()
        return p

    @classmethod
    def from_parents(cls, mother, father, rows, *, sex=None, birth_year=None,
                     depth=DEFAULT_DEPTH, min_gap=DEFAULT_MIN_GAP):
        """The partition implied by a known pedigree.

        mother, father  (N,) int: parents of every node, -1 when unknown
        rows            (n,) int: the node of each sampled person (row)
        sex, birth_year optional, one entry per NODE (as mother and father); the sampled
                        people's values are read at `rows`
        Slots past an unknown parent stay latent singletons.  Raises PartitionConflict when
        the pedigree breaks a constraint (a mother of male sex, ages)."""
        m, f = _as_parents(mother, father)
        rows = np.asarray(rows, dtype=np.int64).ravel()
        if np.unique(rows).size != rows.size or ((rows < 0) | (rows >= m.size)).any():
            raise ValueError('rows must be distinct nodes of the pedigree')
        n = rows.size
        sx = None if sex is None else np.asarray(sex)[rows]
        by = None if birth_year is None else np.asarray(birth_year, dtype=np.float64)[rows]
        p = cls(n, sx, by, depth=depth, min_gap=min_gap)
        # label every slot by its node; an unknown parent is one latent person per child
        # (label, side), numbered past the nodes level by level
        lab = np.full((n, p.S), -1, dtype=np.int64)
        lab[:, 0] = rows
        latent = {}                                    # (child label, side) -> label
        for k in p._L.inner_k:
            x = lab[:, k]
            real = x < m.size
            for side, par in ((1, m), (2, f)):
                y = np.where(real, par[np.minimum(x, m.size - 1)], -1)
                miss = np.flatnonzero(y < 0)
                if miss.size:
                    ux, inv = np.unique(x[miss], return_inverse=True)
                    ids = np.array([latent.setdefault((c, side), m.size + len(latent))
                                    for c in ux.tolist()], dtype=np.int64)
                    y[miss] = ids[inv.ravel()]
                lab[:, 2 * k + side] = y
        return p._from_classes(lab.ravel())

    # -- generators and names -------------------------------------------------------------------

    def generators(self, i, j, code):
        """The variants of the generator that makes j the relative `code` of i (a code or a
        label): a list of variants, each a list of (slot, slot) identifications, as in the
        table of design section 2.1.  Variants run over the sides and lines (the sexes on the
        path); those that break sex constraints are left for `with_identified` to reject.
        ValueError for 'TW' (merged before), degree classes, 'UN', 'CX', or a type deeper
        than the partition."""
        t = _types.get_type(code)
        if not t.explicit or (t.u == 0 and t.v == 0):
            raise ValueError('no generator for %r' % (code,))
        u, v, a = t.u, t.v, t.a
        if max(u, v) > self.depth:
            raise ValueError('%r needs depth %d' % (code, max(u, v)))

        def paths(k):
            return [''.join(x) for x in itertools.product('MF', repeat=k)]

        out = []
        if a == 1:
            if v == 0:
                for P in paths(u):
                    out.append([(self.slot(i, P), self.slot(j))])
            elif u == 0:
                for Q in paths(v):
                    out.append([(self.slot(i), self.slot(j, Q))])
            else:
                for p in paths(u - 1):
                    for q in paths(v - 1):
                        for x in 'MF':
                            out.append([(self.slot(i, p + x), self.slot(j, q + x))])
        elif a == 2:
            for p in paths(u - 1):
                for q in paths(v - 1):
                    out.append([(self.slot(i, p + 'M'), self.slot(j, q + 'M')),
                                (self.slot(i, p + 'F'), self.slot(j, q + 'F'))])
        else:                                          # double first cousins
            for x, y in (('M', 'F'), ('F', 'M')):
                out.append([(self.slot(i, 'MM'), self.slot(j, x + 'M')),
                            (self.slot(i, 'MF'), self.slot(j, x + 'F')),
                            (self.slot(i, 'FM'), self.slot(j, y + 'M')),
                            (self.slot(i, 'FF'), self.slot(j, y + 'F'))])
        return out

    def names(self, iids=None):
        """Name of every class: the sampled person's id, or '~<iid>.<path>' from the slot of
        the lowest-sorting person in the class (shortest path, then M before F)."""
        q, L = self.quotient(), self._L
        iids = (np.arange(self.n).astype(str) if iids is None
                else np.asarray(iids).astype(str))
        if iids.shape != (self.n,):
            raise ValueError('iids must have one entry per sampled person')
        rank = np.empty(self.n, dtype=np.int64)
        rank[np.argsort(iids, kind='stable')] = np.arange(self.n)
        score = rank[L.person] * self.S + L.k
        best = np.full(q.n_classes, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(best, q.cls, score)
        out = []
        order = np.argsort(rank)
        for c in range(q.n_classes):
            if q.row[c] >= 0:
                out.append(str(iids[q.row[c]]))
            else:
                r, k = divmod(int(best[c]), self.S)
                out.append('%s%s.%s' % (_schema.LATENT_PREFIX, iids[order[r]], slot_path(k)))
        return np.array(out, dtype=str)

    def pedigree_table(self, iids=None, *, block=0, pedigree=0, latent='used', validate=True):
        """This hypothesis as rows of the schema table 'pedigrees'.  latent='used' lists the
        sampled people, their parents, and every latent person at or below one with two or
        more children (where lines of descent branch: the people the hypothesis says something
        about); 'all' lists every class.  A parent that is not listed is written ''."""
        q = self.quotient()
        names = self.names(iids)
        if latent == 'used':
            kids = np.zeros(q.n_classes, dtype=np.int64)
            for par in (q.mother, q.father):
                np.add.at(kids, par[par >= 0], 1)
            below = kids > 1                        # at or below a branching person
            for c in np.argsort(q.level, kind='stable'):
                for par in (q.mother[c], q.father[c]):
                    if par >= 0 and below[par]:
                        below[c] = True
            keep = below | (q.row >= 0)
            for par in (q.mother[q.node_of_row], q.father[q.node_of_row]):
                keep[par[par >= 0]] = True
        elif latent == 'all':
            keep = np.ones(q.n_classes, dtype=bool)
        else:
            raise ValueError("latent must be 'used' or 'all'")
        idx = np.flatnonzero(keep)

        def parent_name(p):
            return np.where((p >= 0) & keep[np.maximum(p, 0)], names[np.maximum(p, 0)], '')

        sexnames = _schema.sex_int8_to_names(q.sex[idx])
        t = {'block': np.full(idx.size, block, dtype=np.int64),
             'pedigree': np.full(idx.size, pedigree, dtype=np.int64),
             'iid': names[idx], 'father': parent_name(q.father[idx]),
             'mother': parent_name(q.mother[idx]), 'sex': sexnames,
             'sampled': q.row[idx] >= 0}
        return _schema.validate_table('pedigrees', t) if validate else t
