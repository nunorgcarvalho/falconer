"""The augmented pedigree of a pair table: `FamilyGraph.from_pairs` (design 3.2 and 5.4; glaive's
`build_pedigree`, ported).

A pair table lists relationships between genotyped rows.  The augmented pedigree adds latent
ancestors so that one kinship matrix explains them, and the Gaussian engine then solves it as
any pedigree.  The rules are glaive's:

  * twins and duplicates (TW, glaive's MZ) are one node: the group is collapsed by
    FamilyGraph (review M2; glaive dropped all but one twin instead);
  * full sibs (FS) form a sibship, and every genotyped person belongs to exactly one sibship
    (a singleton is its own); each sibship gets one couple, two latent parent slots;
  * a genotyped parent (PAR / CHI pairs, or `mother_row` / `father_row`) fills the first
    latent slot of its child's couple (per child: the father, then the mother, as glaive
    reads FATHER_ID, MOTHER_ID); which slot of a couple is the mother is decided at the end,
    from the known sexes and roles (the parent pairs are 2-colored).  Undirected parent-offspring pairs (glaive's PO, degree 1 as an integer) are not used
    (design 5.3: a pair table without direction makes parent-offspring pairs ineligible);
  * the other relationships (degree >= 2) are wired in order of degree, then of rows,
    through latent ancestors, and only between families the pedigree does not connect yet
    (union-find over couples), so a relationship already explained by genotyped
    intermediaries adds nothing and nothing conflicting is wired.

Wiring of a relationship between i and j (families not yet connected), using free latent
parent slots (latent founders):

  ("the slot" is glaive's: the first latent founder slot of each family's couple)
  explicit types    HS  the two families share one parent slot (merged)
                    1C  the two slots get the same latent parents (grandparent couple)
                    GP  i's slot gets j as a parent (with a latent co-parent)
                    AV  i's slot gets j's parents: it becomes j's full sib
  degree classes    (deg2, deg3, ..., and the other explicit types) by the symmetric,
  (convention)      same-generation convention: degree 2k shares one latent ancestor k
                    generations above i and j (k = 1: a merged slot, half sibs), degree
                    2k + 1 shares a latent couple k + 1 generations above (k = 1: first
                    cousins).  These latent nodes are marked `assumed`: a relationship type
                    reached through them is not certain (the theta_perp decomposition counts
                    it by degree only).

glaive wires degrees 2 and 3 the same way.  It wires degree 4 as half sibs (kinship 1/8, the
kinship of degree 2); here degree 4 gives half first cousins (1/32), as the degree says.

The graph gets two attributes: `assumed` (N,) bool, the convention nodes, and `pairs`, the
cleaned pair table (dict of arrays `row1, row2, code, p, kinship`: one row per unordered pair,
its most probable type from row1's view), which lin's soft membership reads; `augment` holds
counts of what was used, skipped or conflicting.
"""
import numpy as np

from ..ped_impute import types as _types
from ..ped_impute.schema import SEX_FEMALE, SEX_MALE, SEX_UNKNOWN

__all__ = ['from_pairs', 'normalize_kind']

_TW = 'u0v0a1'
_PAR = 'u1v0a1'
_CHI = 'u0v1a1'
_FS = 'u1v1a2'
_HS = 'u1v1a1'
_GP = 'u2v0a1'
_GC = 'u0v2a1'
_AV = 'u2v1a2'
_NN = 'u1v2a2'
_1C = 'u2v2a2'
_UNUSABLE = 'PO'            # undirected parent-offspring (or degree 1 of unknown type)


def normalize_kind(kind):
    """Canonical code of one relationship `kind`: a pedImpute type code or label ('u1v1a2',
    'FS', 'deg3', 'UN', ...), glaive's labels ('MZ', 'PO', 'deg2'), or an integer degree
    (0 a twin, 1 unusable: parent-offspring or full sib, >= 2 'deg{d}', < 0 unrelated).
    Returns the code, 'PO' for an undirected parent-offspring pair."""
    if isinstance(kind, (int, np.integer)):
        d = int(kind)
        if d < 0:
            return _types.UNRELATED
        if d == 0:
            return _TW
        if d == 1:
            return _UNUSABLE
        return _types.degree_class(d)
    s = str(kind).strip()
    if s.lstrip('-').isdigit():
        return normalize_kind(int(s))
    if s in ('MZ', 'mz', 'DUP'):
        return _TW
    if s in ('PO', 'po', 'deg1'):
        return _UNUSABLE
    try:
        return _types.get_type(s).code
    except KeyError:
        raise ValueError('unknown relationship kind %r' % (kind,)) from None


class _UF:
    def __init__(self, n):
        self.p = np.arange(n, dtype=np.int64)

    def find(self, x):
        p = self.p
        r = x
        while p[r] != r:
            r = p[r]
        while p[x] != r:
            p[x], x = r, p[x]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                ra, rb = rb, ra
            self.p[ra] = rb             # the smaller index is the root


def _clean_pairs(row1, row2, codes, p, kinship, min_p):
    """One row per unordered pair (row1 < row2), the most probable type (first on ties),
    from row1's view; rows below min_p, unrelated and complex rows dropped."""
    r1 = np.asarray(row1, dtype=np.int64).reshape(-1)
    r2 = np.asarray(row2, dtype=np.int64).reshape(-1)
    n = r1.size
    if r2.size != n or len(codes) != n:
        raise ValueError('row1, row2 and kind must have the same length')
    pv = np.ones(n) if p is None else np.asarray(p, dtype=np.float64).reshape(-1)
    kv = np.full(n, np.nan) if kinship is None else np.asarray(kinship, np.float64).reshape(-1)
    if pv.size != n or kv.size != n:
        raise ValueError('p and kinship must have one entry per pair')
    if np.any(r1 < 0) or np.any(r2 < 0):
        raise ValueError('pair rows must be genotype rows (>= 0)')
    if np.any(r1 == r2):
        raise ValueError('a pair relates a row to itself')
    codes = np.asarray(codes, dtype=object)
    swap = r1 > r2
    lo, hi = np.where(swap, r2, r1), np.where(swap, r1, r2)
    cd = np.array([c if (not s or c == _UNUSABLE) else _types.reverse(c)
                   for c, s in zip(codes, swap)], dtype=object)
    order = np.lexsort((np.arange(n), -pv, hi, lo))
    lo, hi, cd, pv, kv = lo[order], hi[order], cd[order], pv[order], kv[order]
    first = np.ones(n, dtype=bool)
    if n:
        first[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
    keep = first & (pv >= min_p) & ~np.isin(cd.astype(str), [_types.UNRELATED, _types.COMPLEX])
    return lo[keep], hi[keep], cd[keep].astype(str), pv[keep], kv[keep], int(n - first.sum())


def from_pairs(row1, row2, kind, p=None, kinship=None, *, n_rows=None, mother_row=None,
               father_row=None, sex=None, min_p=0.5):
    """FamilyGraph of a pair table (see the module docstring).

    row1, row2   (n,) genotype rows of each pair
    kind         (n,) relationship of row2 to row1: type codes or labels ('FS', 'u2v1a2',
                 'deg3', ...), glaive's labels ('MZ', 'PO', 'degK'), or integer degrees
    p            (n,) probability of each row (pedImpute's pair posterior; several rows per
                 pair allowed, the most probable is used), default 1
    kinship      (n,) kinship estimates, kept in `fam.pairs` (not used for wiring)
    n_rows       size of the genotype row space (default: one past the largest row)
    mother_row, father_row
                 (n_rows,) genotype row of a genotyped mother / father of each row, -1 none
                 (the skeleton's direction); optional
    sex          (n_rows,) int8 sex of each row (0 female, 1 male, -1 unknown), optional
    min_p        rows below this probability are not used

    Rows that appear in no pair and no parent link are not in the graph."""
    from ._family import FamilyGraph

    codes = [normalize_kind(k) for k in np.asarray(kind, dtype=object).reshape(-1)]
    lo, hi, cd, pv, kv, n_dup = _clean_pairs(row1, row2, codes, p, kinship, float(min_p))
    counts = {'pairs_used': 0, 'pairs_duplicate': n_dup, 'pairs_undirected_po': 0,
              'pairs_explained': 0, 'pairs_unwired': 0, 'parent_conflicts': 0}

    rows_all = [lo, hi]
    mrow = frow = None
    if mother_row is not None or father_row is not None:
        nn = len(mother_row if mother_row is not None else father_row)
        mrow = (np.full(nn, -1, np.int64) if mother_row is None
                else np.asarray(mother_row, dtype=np.int64).reshape(-1))
        frow = (np.full(nn, -1, np.int64) if father_row is None
                else np.asarray(father_row, dtype=np.int64).reshape(-1))
        if mrow.size != frow.size:
            raise ValueError('mother_row and father_row must have the same length')
        kids = np.flatnonzero((mrow >= 0) | (frow >= 0))
        rows_all += [kids, mrow[mrow >= 0], frow[frow >= 0]]
    obs = np.unique(np.concatenate(rows_all)) if rows_all else np.zeros(0, np.int64)
    if n_rows is None:
        n_rows = int(obs.max()) + 1 if obs.size else 0
        if mrow is not None:
            n_rows = max(n_rows, mrow.size)
    n_rows = int(n_rows)
    if obs.size and obs.max() >= n_rows:
        raise ValueError('a pair or parent row is >= n_rows')
    no = obs.size
    pos = np.full(n_rows, -1, dtype=np.int64)
    pos[obs] = np.arange(no)
    sx = (np.full(n_rows, SEX_UNKNOWN, dtype=np.int8) if sex is None
          else np.asarray(sex).reshape(-1))
    if sex is not None and (sx.dtype != np.int8 or sx.size != n_rows):
        raise ValueError('sex must be an int8 array with one entry per genotype row (use '
                         'sex_from_plink / sex_from_ukb for file codes)')

    # 1. twins: one person
    tw = _UF(no)
    for a, b, c in zip(lo, hi, cd):
        if c == _TW:
            tw.union(pos[a], pos[b])
    rep = np.array([tw.find(k) for k in range(no)], dtype=np.int64)

    # 2. directed parent links and full-sib groups, on representatives
    # (child, order, parent, role): per child the father, then the mother (glaive's
    # FATHER_ID, MOTHER_ID order), then parents from PAR / CHI pairs; role 0 mother,
    # 1 father, -1 unknown
    links = []
    sib = _UF(no)
    for a, b, c in zip(lo, hi, cd):
        ia, ib = rep[pos[a]], rep[pos[b]]
        if ia == ib or c == _TW:
            continue
        if c == _PAR:
            links.append((ia, 2, ib, -1))
        elif c == _CHI:
            links.append((ib, 2, ia, -1))
        elif c == _FS:
            sib.union(ia, ib)
        elif c == _UNUSABLE:
            counts['pairs_undirected_po'] += 1
    if mrow is not None:
        for j, arr in ((0, mrow), (1, frow)):
            kids = np.flatnonzero(arr >= 0)
            for k, par in zip(kids, arr[kids]):
                links.append((rep[pos[k]], 1 - j, rep[pos[par]], j))
        both = np.flatnonzero((mrow >= 0) & (frow >= 0))
        if both.size:
            key = np.stack([rep[pos[mrow[both]]], rep[pos[frow[both]]]], 1)
            _, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.ravel()
            first = {}
            for k, g in zip(both, inv):
                if g in first:
                    sib.union(rep[pos[k]], first[g])
                else:
                    first[g] = rep[pos[k]]
    links.sort()

    # 3. couples: one per sibship, two latent parent slots in glaive's list order (which
    #    slot is the mother is decided at the end, step 6)
    is_rep = rep == np.arange(no)
    sib_root = np.array([sib.find(k) if is_rep[k] else -1 for k in range(no)], dtype=np.int64)
    roots = np.unique(sib_root[is_rep])
    couple_of = np.full(no, -1, dtype=np.int64)
    couple_of[is_rep] = np.searchsorted(roots, sib_root[is_rep])
    n_c = roots.size
    n_nodes = [no]
    par_of = {}                                        # node -> (parent, parent)
    assumed = set()
    fixed = {}                                         # node -> 0 mother / 1 father

    def new_latent():
        n_nodes[0] += 1
        return n_nodes[0] - 1

    def latent(v):
        return v >= no

    slots = np.empty((n_c, 2), dtype=np.int64)
    for c in range(n_c):
        slots[c, 0] = new_latent()
        slots[c, 1] = new_latent()
    for v in range(no):
        if sx[obs[v]] == SEX_FEMALE:
            fixed[v] = 0
        elif sx[obs[v]] == SEX_MALE:
            fixed[v] = 1

    # 4. genotyped parents fill the first latent slot of the child's couple (glaive)
    for child, _, par, r in links:
        c = couple_of[child]
        if r >= 0:
            if fixed.get(par, r) != r:
                counts['parent_conflicts'] += 1         # a mother given as a father, ...
                continue
        if par in slots[c]:
            continue
        if couple_of[par] == c:
            counts['parent_conflicts'] += 1             # a parent who is the child's sib
            continue
        free = [k for k in (0, 1) if latent(slots[c, k])]
        if not free:
            counts['parent_conflicts'] += 1             # a third parent
            continue
        slots[c, free[0]] = par
        if r >= 0:
            fixed[par] = r

    # 5. relationships of degree >= 2, through latent ancestors
    node_couples = {}
    for c in range(n_c):
        for v in slots[c]:
            node_couples.setdefault(int(v), set()).add(c)
    cu = _UF(n_c)
    for v in range(no):
        if is_rep[v]:
            for c in node_couples.get(v, ()):
                cu.union(c, couple_of[v])

    def free_slot(c):
        """glaive's latent_slot: the first slot that is a latent founder."""
        for k in (0, 1):
            v = int(slots[c, k])
            if latent(v) and v not in par_of:
                return v
        return None

    def merge(new, old):
        for cc in sorted(node_couples.pop(old, ())):
            for kk in (0, 1):
                if slots[cc, kk] == old:
                    slots[cc, kk] = new
            node_couples.setdefault(new, set()).add(cc)

    def lineage(s, levels, mark):
        """Walk `levels` generations up from slot s, one latent ancestor (with a latent
        co-parent) per generation; returns the top node."""
        y = s
        for _ in range(levels):
            x, f = new_latent(), new_latent()
            par_of[y] = (x, f)
            if mark:
                assumed.update((x, f))
            y = x
        return y

    def wire_degree(ci, cj, d, mark):
        si, sj = free_slot(ci), free_slot(cj)
        if si is None or sj is None:
            return False
        k = d // 2
        if d % 2 == 0 and k == 1:
            merge(si, sj)                               # half sibs: one shared parent
            if mark:
                assumed.add(si)
            return True
        if d % 2 == 0:
            yi, yj = lineage(si, k - 2, mark), lineage(sj, k - 2, mark)
            g, gi, gj = new_latent(), new_latent(), new_latent()
            par_of[yi], par_of[yj] = (g, gi), (g, gj)
            if mark:
                assumed.update((g, gi, gj))
            return True
        yi, yj = lineage(si, k - 1, mark), lineage(sj, k - 1, mark)
        g0, g1 = new_latent(), new_latent()
        par_of[yi] = par_of[yj] = (g0, g1)
        if mark:
            assumed.update((g0, g1))
        return True

    rel = []
    for a, b, c in zip(lo, hi, cd):
        if c in (_TW, _PAR, _CHI, _FS, _UNUSABLE):
            continue
        d = _types.degree(c)
        if d is None or d < 2:
            continue
        rel.append((d, int(a), int(b), c))
    rel.sort()
    for d, a, b, c in rel:
        i, j = rep[pos[a]], rep[pos[b]]
        if c in (_GC, _NN):                        # read from the younger person's side
            i, j, c = j, i, _types.reverse(c)
        ci, cj = couple_of[i], couple_of[j]
        if i == j or cu.find(ci) == cu.find(cj):
            counts['pairs_explained'] += 1
            continue
        ok = False
        if c == _HS:
            ok = wire_degree(ci, cj, 2, False)
        elif c == _1C:
            ok = wire_degree(ci, cj, 3, False)
        elif c == _GP:
            si = free_slot(ci)
            if si is not None:
                par_of[si] = (int(j), new_latent())
                ok = True
        elif c == _AV:
            si = free_slot(ci)
            if si is not None:
                par_of[si] = (int(slots[cj, 0]), int(slots[cj, 1]))
                ok = True
        else:
            ok = wire_degree(ci, cj, d, True)
        if ok:
            cu.union(ci, cj)
            counts['pairs_used'] += 1
        else:
            counts['pairs_unwired'] += 1

    # 6. who is the mother: the two parents of every couple get different roles, fixed by
    #    sex (or the skeleton) where known; the parent pairs form a forest across families
    #    (wiring only joins unconnected families), so a consistent assignment exists unless
    #    known sexes contradict each other
    pairs_ = [(int(x), int(y)) for x, y in slots] + [(int(x), int(y)) for x, y in par_of.values()]
    adj = {}
    for x, y in pairs_:
        adj.setdefault(x, set()).add(y)
        adj.setdefault(y, set()).add(x)
    role = {}
    seeds = sorted(adj, key=lambda v: (v not in fixed, v))
    for s0 in seeds:
        if s0 in role:
            continue
        role[s0] = fixed.get(s0, 0)
        stack = [s0]
        while stack:
            x = stack.pop()
            for y in sorted(adj[x]):
                want = 1 - role[x]
                if y in role:
                    if role[y] != want:
                        raise ValueError('the pair table gives a pedigree whose parents cannot '
                                         'be given consistent sexes (check the sexes and '
                                         'parent links)')
                    continue
                if y in fixed and fixed[y] != want:
                    raise ValueError('the pair table gives a pedigree whose parents cannot be '
                                     'given consistent sexes (check the sexes and parent '
                                     'links)')
                role[y] = want
                stack.append(y)

    def mf(x, y):
        return (x, y) if role[int(x)] == 0 else (y, x)

    # 7. the node arrays: genotyped rows first (row order), then the latent nodes in use
    used = set()
    stack = [int(v) for v in slots.ravel()]
    while stack:
        v = stack.pop()
        if v in used:
            continue
        used.add(v)
        for u in par_of.get(v, ()):
            stack.append(int(u))
    lat = sorted(v for v in used if latent(v))
    idx = np.full(n_nodes[0], -1, dtype=np.int64)
    idx[:no] = np.arange(no)
    idx[lat] = no + np.arange(len(lat))
    n = no + len(lat)
    mother = np.full(n, -1, dtype=np.int64)
    father = np.full(n, -1, dtype=np.int64)
    for v in range(no):
        m_, f_ = mf(*slots[couple_of[rep[v]]])
        mother[v], father[v] = idx[m_], idx[f_]
    for v, pq in par_of.items():
        if idx[v] >= 0:
            m_, f_ = mf(*pq)
            mother[idx[v]], father[idx[v]] = idx[m_], idx[f_]
    sex_n = np.full(n, SEX_UNKNOWN, dtype=np.int8)
    sex_n[:no] = sx[obs]
    for v, r in role.items():
        if idx[v] >= 0 and sex_n[idx[v]] == SEX_UNKNOWN:
            sex_n[idx[v]] = SEX_FEMALE if r == 0 else SEX_MALE
    row = np.concatenate([obs, np.full(len(lat), -1, dtype=np.int64)])
    labels = np.concatenate([obs.astype(str), np.char.add('~L', np.arange(len(lat)).astype(str))])
    mz = [np.flatnonzero(rep == r) for r in np.flatnonzero(is_rep)]
    mz = [g for g in mz if g.size > 1]
    asm = np.zeros(n, dtype=bool)
    if assumed:
        a_idx = idx[sorted(assumed)]
        asm[a_idx[a_idx >= 0]] = True
    try:
        fam = FamilyGraph(mother, father, row, sex_n, labels, mz=mz or None, n_rows=n_rows)
    except ValueError as e:
        raise ValueError('the pair table gives an inconsistent pedigree: %s' % e) from None
    # node indices after the MZ collapse: the smallest index of a group is kept
    keep = np.ones(n, dtype=bool)
    for g in mz:
        keep[g[1:]] = False
    fam.assumed = asm[keep]
    fam.pairs = {'row1': lo, 'row2': hi, 'code': cd, 'p': pv, 'kinship': kv}
    counts['n_twin_groups'] = len(mz)
    counts['n_couples'] = int(n_c)
    fam.augment = counts
    return fam
