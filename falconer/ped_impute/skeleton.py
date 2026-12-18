"""Layer 2 of pedImpute: what is certain, and where the uncertainty lives (design section 3.2,
with the block structure of 3.5).

From the layer-1 pair posteriors (`pairs.PairResult`) this module

1. merges twins and duplicates (`TW` above $1 - \\varepsilon_{\\text{fix}}$) into one person;
2. fixes every near-certain first-degree link, in decreasing order of its posterior: a
   parent-offspring link (`PAR` or `CHI`, a direction) or a full-sibling link.  A link is
   applied to a slot partition (`slots.Partition`, depth 3, one per set of linked people) as
   a generator, so closure, sex, cycle and age constraints are checked by the partition;
3. reads the first-degree **skeleton** off the result: sibships, each with a couple of parent
   slots that are sampled people or latent (a sampled parent appears as `mother_row` or
   `father_row`; a latent one only as the identity of the sibship's parent slots);
4. finds the **components** (connected sets under "some relationship of degree at most 3 has
   posterior above $\\tau$") and the **blocks**: the connected pieces of the graph whose nodes
   are skeleton units (people joined by fixed links) and whose edges are the still-uncertain
   pairs.  Blocks are independent given the skeleton; layer 3 searches each separately.

Conflicts are reported, not forced.  A link is not applied, and is recorded with its reason,
when the partition refuses it (`sex`, `sampled`, `cycle`, `age`), or when it would imply a
first-degree pair that the evidence rules out: a pair with a layer-1 row whose posterior for
the implied type is below `conflict_p`, or an implied pair with no row where not being listed
has probability below `conflict_p` (A and B full siblings, B and C full siblings, A and C
not).  The links are tried in decreasing order of posterior, so the weaker side of a
contradiction is the one left to layer 3.  A parent of unknown sex whose placement as mother or
father is symmetric (an unoriented couple, design section 2.1) takes the first variant, counted
in `Layer2.n_unoriented`; its `mother_row` and `father_row` labels are arbitrary.

A pair is *settled* when the skeleton implies a first-degree type for it with posterior above
$1 - \\varepsilon_{\\text{fix}}$; every other listed pair with some relationship of degree at
most 3 above $\\tau$ is *uncertain* and belongs to a block (a pair of people in one skeleton
unit is not a link, only an uncertain pair that layer 3 will score under the skeleton).

`Layer2.block_partition(b)` rebuilds the root hypothesis of a block (its people, with every
fixed link applied) as a `slots.Partition` for layer 3.  Twin groups enter a block as one
person (the lowest row of the group; `Layer2.rep`).

Public names: Layer2, Block, build.
"""
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from . import schema as S
from . import slots as Sl
from . import types as T

__all__ = ['Layer2', 'Block', 'DSU', 'build', 'BlockCutTree', 'BlockCutPiece', 'BlockCutEdge',
           'BlockCutPlan', 'tarjan_block_cut', 'block_cut_decompose']

PAR, CHI, FS, TW = 'u1v0a1', 'u0v1a1', 'u1v1a2', 'u0v0a1'


# ---- result ---------------------------------------------------------------------------------

@dataclass
class Block:
    """A block: skeleton units joined by uncertain pairs (or a unit with no uncertainty).

    block       id (0, 1, ...)
    rows        sorted rows of the individuals table in the block (twin groups complete)
    reps        sorted representative rows (one per twin group); the people of the block
                partition, in this order
    units       unit labels of its units
    links       indices into `Layer2.fixed` of its fixed links
    uncertain   indices into the layer-1 pair rows (`PairResult.data`) of its uncertain pairs
    conflicts   indices into `Layer2.conflicts` of the conflicts touching it
    component   id of the component containing it
    n_latent    number of latent parent classes of the people in the block
    flags       tuple of strings: 'conflict', 'unoriented', 'large' (over `max_block` people),
                'trivial' (no uncertain pair)
    """
    block: int
    rows: np.ndarray
    reps: np.ndarray
    units: tuple
    links: list
    uncertain: np.ndarray
    conflicts: list
    component: int
    n_latent: int
    flags: tuple

    @property
    def n(self):
        return int(self.rows.size)


@dataclass
class Layer2:
    """Output of `build`.

    n               number of people (rows of the individuals table)
    skeleton        dict of arrays over the rows (the schema table 'skeleton'): `family`
                    (sibship label of at least two full siblings, else -1), `mother_row`,
                    `father_row` (sampled parent, -1 for none or latent; of a twin, the
                    group's lowest row), `twin_of` (the group's lowest row for the other
                    members, the second member for the lowest row), `p_skeleton`
    rep             (n,) lowest row of each person's twin group
    unit            (n,) skeleton unit label (people joined by fixed links), by row
    unit_latent     (n_units,) number of latent parent classes per unit
    fixed           dict of arrays, one row per applied link: `kind` ('PAR', 'FS', 'TW'),
                    `pair` (index into the layer-1 rows), `child`/`parent` (PAR) or `row1`,
                    `row2` (FS, TW) as representative rows, `p`, `implied` (True if already
                    implied by earlier links), `idents` (object: the slot identifications)
    conflicts       dict of arrays, one row per refused link: `kind`, `pair`, `row1`, `row2`,
                    `p`, `reason`, `other` (index of the contradicting layer-1 pair or -1)
    component       (n,) component label by row; `component_sizes` (C,)
    block_of        (n,) block id by row, -1 for none; `blocks` list of `Block`
    uncertain       (m,) layer-1 pair rows that are uncertain (union over blocks)
    params          the thresholds used
    n_unoriented    number of applied links whose couple placement was symmetric
    """
    n: int
    skeleton: dict
    rep: np.ndarray
    unit: np.ndarray
    unit_latent: np.ndarray
    fixed: dict
    conflicts: dict
    component: np.ndarray
    component_sizes: np.ndarray
    block_of: np.ndarray
    blocks: list
    uncertain: np.ndarray
    params: dict
    n_unoriented: int
    _res: object = field(repr=False, default=None)
    _sex: np.ndarray = field(repr=False, default=None)
    _year: np.ndarray = field(repr=False, default=None)

    # -- tables ---------------------------------------------------------------------------------

    def skeleton_table(self):
        """The schema table 'skeleton'."""
        return S.validate_table('skeleton', dict(self.skeleton))

    def blocks_table(self):
        """The schema table 'blocks'.  `residual` is 0 and `approximate` False until layer 3
        has searched a block; blocks flagged 'large' are the ones it may have to window."""
        b = self.blocks
        return S.validate_table('blocks', {
            'block': np.array([x.block for x in b], dtype=np.int64),
            'residual': np.zeros(len(b)), 'approximate': np.zeros(len(b), dtype=bool)})

    def components_table(self):
        """The schema table 'components' (keyed by block, as the schema has it): sample size,
        latent people, and flags per block.  `n_pedigrees` is 1 and `entropy` 0 until layer 3.
        Use `component` and `component_sizes` for the components themselves."""
        b = self.blocks
        flags = ['component=%d%s' % (x.component, ''.join(';' + f for f in x.flags)) for x in b]
        return S.validate_table('components', {
            'block': np.array([x.block for x in b], dtype=np.int64),
            'n_sampled': np.array([x.n for x in b], dtype=np.int64),
            'n_latent': np.array([x.n_latent for x in b], dtype=np.int64),
            'n_pedigrees': np.ones(len(b), dtype=np.int64), 'entropy': np.zeros(len(b)),
            'flags': np.array(flags, dtype=object).astype(str) if b else np.array([], dtype=str)})

    def conflicts_table(self):
        """Refused links as a dict of arrays: id1, id2 (strings), kind, p, reason, other_id1,
        other_id2 (the contradicting pair, '' for none)."""
        c = self.conflicts
        d = self._res.data
        pair = c['pair']
        oth = c['other']
        return {'id1': d.id1[pair] if pair.size else np.array([], dtype=str),
                'id2': d.id2[pair] if pair.size else np.array([], dtype=str),
                'kind': c['kind'], 'p': c['p'], 'reason': c['reason'],
                'other_id1': np.where(oth >= 0, d.id1[np.maximum(oth, 0)], ''),
                'other_id2': np.where(oth >= 0, d.id2[np.maximum(oth, 0)], '')}

    def summary(self):
        """Aggregate counts (no individual-level values)."""
        sizes = np.array([b.n for b in self.blocks]) if self.blocks else np.zeros(0, int)
        reasons = {}
        for r in self.conflicts['reason'].tolist():
            reasons[r] = reasons.get(r, 0) + 1
        kinds = {}
        for k in self.fixed['kind'].tolist():
            kinds[k] = kinds.get(k, 0) + 1
        sz = np.bincount(self.component) if self.component.size else np.zeros(0, int)
        return {'n': int(self.n), 'fixed_links': kinds, 'conflicts': reasons,
                'n_unoriented': int(self.n_unoriented),
                'n_components': int(sz.size), 'component_size_max': int(sz.max(initial=0)),
                'component_sizes_ge2': int((sz >= 2).sum()),
                'n_blocks': len(self.blocks), 'block_size_max': int(sizes.max(initial=0)),
                'block_size_quantiles': {q: float(np.quantile(sizes, q)) for q in (0.5, 0.9, 0.99)}
                if sizes.size else {},
                'blocks_trivial': int(sum('trivial' in b.flags for b in self.blocks)),
                'blocks_large': int(sum('large' in b.flags for b in self.blocks)),
                'blocks_with_conflict': int(sum('conflict' in b.flags for b in self.blocks)),
                'n_uncertain_pairs': int(self.uncertain.size),
                'uncertain_per_block_max': int(max((b.uncertain.size for b in self.blocks),
                                                    default=0)),
                'p_skeleton_min': float(self.skeleton['p_skeleton'].min(initial=1.0))
                if self.n else 1.0}

    def reblock(self, uncertain):
        """A copy whose blocks join the skeleton units by the uncertain pairs `uncertain`
        only (layer-1 rows, a subset of `self.uncertain`); the skeleton, links and components
        are unchanged.  The dense-cohort driver uses it to split a block over budget (the
        pairs left out keep their layer-1 values)."""
        unc = np.asarray(sorted(set(np.asarray(uncertain, dtype=np.int64).tolist())),
                         dtype=np.int64)
        pd = self._res.data
        blocks, block_of = _make_blocks(
            self.n, self.unit, unc, pd.row1, pd.row2, self.fixed['x'].tolist(),
            list(zip(self.conflicts['row1'].tolist(), self.conflicts['row2'].tolist())),
            self.component, self.unit_latent, self.rep, self.params['max_block'])
        return replace(self, blocks=blocks, block_of=block_of, uncertain=unc)

    # -- hand-over to layer 3 --------------------------------------------------------------------

    def block_partition(self, b, *, depth=Sl.DEFAULT_DEPTH, min_gap=Sl.DEFAULT_MIN_GAP):
        """(partition, reps) of block `b`: a `slots.Partition` on the block's representative
        people (`reps`, in order; person q of the partition is row reps[q]) with every fixed
        link of the block applied.  Layer 3 starts its search from this hypothesis."""
        blk = self.blocks[b]
        reps = blk.reps
        loc = {int(r): q for q, r in enumerate(reps.tolist())}
        P = Sl.Partition(reps.size, self._sex[reps], self._year[reps], depth=depth,
                         min_gap=min_gap)
        if blk.links:
            idents = self.fixed['idents']
            all_pairs = [(P.slot(loc[a], pa), P.slot(loc[b2], pb))
                         for k in blk.links for a, pa, b2, pb in idents[k]]
            if all_pairs:
                P.identify_all(all_pairs)
        return P, reps


# ---- helpers --------------------------------------------------------------------------------

class DSU:
    """Disjoint-set union with path halving and min-root union."""

    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb
        return ra != rb


_DSU = DSU


def _try(P, variants):
    """Apply the first valid variant of a generator to a copy of P.  Returns (new partition,
    n valid variants, identifications of the chosen variant, reason); new partition is P
    itself, n_valid -1, if every variant is already implied."""
    valid, reason = [], None
    for v in variants:
        if all(P.same(s, t) for s, t in v):
            return P, -1, v, None
        work = P.copy()
        try:
            work._identify_inplace(v)
        except Sl.PartitionConflict as e:
            reason = e.reason
            continue
        valid.append((work, v))
    if not valid:
        return None, 0, None, reason
    return valid[0][0], len(valid), valid[0][1], None


def _implied_first_degree(P):
    """First-degree pairs the partition implies among its sampled people, as a set of
    (a, b, code): 'PAR' (b is a's parent) and 'FS' (a < b)."""
    q = P.quotient()
    out = set()
    node = q.node_of_row
    mc, fc = q.mother[node], q.father[node]
    for pc in (mc, fc):
        has = pc >= 0
        pr = np.full(node.size, -1)
        pr[has] = q.row[pc[has]]
        for a in np.flatnonzero(pr >= 0):
            out.add((int(a), int(pr[a]), PAR))
    key = {}
    for a in range(node.size):
        key.setdefault((int(mc[a]), int(fc[a])), []).append(a)
    for v in key.values():
        for i, a in enumerate(v):
            for b in v[i + 1:]:
                out.add((a, b, FS))
    return out


def _check_input(res, individuals):
    pd = res.data
    n = len(individuals['iid'])
    if pd.n and max(pd.row1.max(), pd.row2.max()) >= n:
        raise ValueError('pair rows index beyond the individuals table')
    sex = S.sex_names_to_int8(individuals['sex']) if 'sex' in individuals \
        else np.full(n, -1, dtype=np.int8)
    year = np.asarray(individuals['birth_year'], float) if 'birth_year' in individuals \
        else np.full(n, np.nan)
    return n, sex, year


def _make_blocks(n, unit, uncertain, row1, row2, fixed_x, conflict_rows, comp, unit_latent, rep,
                 max_block):
    """(blocks, block_of): the connected pieces of the graph of skeleton units joined by the
    uncertain pairs (layer-1 rows `uncertain`); a unit of two or more people is a block even
    with no uncertain pair."""
    n_units = int(unit.max(initial=-1)) + 1
    bdsu = _DSU(max(n_units, 1))
    for r in uncertain:
        bdsu.union(int(unit[row1[r]]), int(unit[row2[r]]))
    unit_size = np.bincount(unit, minlength=n_units)
    touched = np.zeros(n_units, dtype=bool)
    for r in uncertain:
        touched[unit[row1[r]]] = touched[unit[row2[r]]] = True
    in_block = (unit_size >= 2) | touched
    broot = {}
    for u in range(n_units):
        if in_block[u]:
            broot.setdefault(bdsu.find(u), []).append(u)
    unc_by_block = {}
    for r in uncertain:
        unc_by_block.setdefault(bdsu.find(int(unit[row1[r]])), []).append(int(r))
    link_by_unit = {}
    for k, x in enumerate(fixed_x):
        link_by_unit.setdefault(int(unit[x]), []).append(k)
    conf_unit = {}
    for k, (a, b) in enumerate(conflict_rows):
        conf_unit.setdefault(int(unit[a]), []).append(k)
        conf_unit.setdefault(int(unit[b]), []).append(k)
    blocks, block_of = [], np.full(n, -1, dtype=np.int64)
    order = np.argsort(unit, kind='stable')
    cut = np.searchsorted(unit[order], np.arange(n_units + 1))
    for bid, (root, us) in enumerate(sorted(broot.items(), key=lambda kv: min(kv[1]))):
        urows = np.sort(np.concatenate([order[cut[u]:cut[u + 1]] for u in us]))
        reps = np.unique(rep[urows])
        links = sorted(k for u in us for k in link_by_unit.get(u, []))
        confl = sorted({k for u in us for k in conf_unit.get(u, [])})
        unc = np.array(sorted(unc_by_block.get(root, [])), dtype=np.int64)
        flags = []
        if confl:
            flags.append('conflict')
        if reps.size > max_block:
            flags.append('large')
        if not unc.size:
            flags.append('trivial')
        block_of[urows] = bid
        blocks.append(Block(block=bid, rows=urows, reps=reps, units=tuple(us), links=links,
                            uncertain=unc, conflicts=confl, component=int(comp[urows[0]]),
                            n_latent=int(sum(unit_latent[u] for u in us)),
                            flags=tuple(flags)))
    return blocks, block_of


# ---- build ----------------------------------------------------------------------------------

def build(res, individuals, *, eps_fix=1e-4, tau=0.01, conflict_p=0.01, max_degree=3,
          max_block=200, depth=Sl.DEFAULT_DEPTH, min_gap=Sl.DEFAULT_MIN_GAP):
    """Layer 2 from layer-1 pair posteriors.

    Parameters
    ----------
    res : pairs.PairResult
    individuals : dict of arrays
        `PedInput.individuals` (iid, sex, birth_year), the table the pair rows index.
    eps_fix : float
        Links with posterior above 1 - eps_fix are fixed (default 1e-4, design section 3.2).
    tau : float
        Components join people with some relationship of degree <= `max_degree` above this
        posterior (default 0.01); the same threshold marks a listed pair uncertain.
    conflict_p : float
        A link is refused when it implies a first-degree pair with a layer-1 posterior of
        the implied type below this (or an unlisted pair that would be listed with
        probability above 1 - this).
    max_block : int
        Blocks with more people are flagged 'large'.
    depth, min_gap : the partition's.
    """
    pd = res.data
    n, sex, year = _check_input(res, individuals)
    col = {c: k for k, c in enumerate(res.codes)}
    post = res.post
    m = pd.n

    def column(code):
        return post[:, col[code]] if code in col else np.zeros(m)

    p_par, p_chi, p_fs, p_tw = column(PAR), column(CHI), column(FS), column(TW)
    thr = 1.0 - eps_fix

    # 1. twin groups
    dsu = _DSU(n)
    conflicts = []                                      # (kind, pair, a, b, p, reason, other)
    for r in np.flatnonzero(p_tw > thr):
        a, b = int(pd.row1[r]), int(pd.row2[r])
        sa, sb = sex[a], sex[b]
        if sa >= 0 and sb >= 0 and sa != sb:
            conflicts.append(('TW', int(r), a, b, float(p_tw[r]), 'sex', -1))
            continue
        dsu.union(a, b)
    rep = np.array([dsu.find(i) for i in range(n)], dtype=np.int64)

    r1, r2 = rep[pd.row1], rep[pd.row2]                 # representative rows of each pair

    # 2. candidate links, by decreasing posterior, grouped in connected sets of candidates
    cand = []                                           # (p, kind, pair, child/a, parent/b)
    for r in np.flatnonzero(p_par > thr):
        cand.append((float(p_par[r]), 'PAR', int(r), int(r1[r]), int(r2[r])))
    for r in np.flatnonzero(p_chi > thr):
        cand.append((float(p_chi[r]), 'PAR', int(r), int(r2[r]), int(r1[r])))
    for r in np.flatnonzero(p_fs > thr):
        cand.append((float(p_fs[r]), 'FS', int(r), int(r1[r]), int(r2[r])))
    cand = [c for c in cand if c[3] != c[4]]
    cand.sort(key=lambda c: (-c[0], c[2], c[1]))

    # layer-1 lookup of a pair of representatives (only pairs touching candidate-link people)
    by_pair = {}
    if cand:
        in_cand = np.zeros(n, dtype=bool)
        for c in cand:
            in_cand[c[3]] = True
            in_cand[c[4]] = True
        touch = np.flatnonzero(in_cand[r1] & in_cand[r2] & (r1 != r2))
        for r in touch.tolist():
            a, b = int(r1[r]), int(r2[r])
            by_pair.setdefault((a, b) if a < b else (b, a), []).append(r)
    absent = {}

    def p_of(a, b, code):
        """Max posterior of `code` (b is a's ...) over the rows of the pair (a, b); (p, row)
        or (exp(absent_logp), -1) when unlisted."""
        rows = by_pair.get((a, b) if a < b else (b, a))
        if not rows:
            if code not in absent:
                absent[code] = float(np.exp(res.absent_logp(code)))
            return absent[code], -1
        best, arg = -1.0, -1
        for r in rows:
            c = code if r1[r] == a else T.reverse(code)
            v = post[r, col[c]] if c in col else 0.0
            if v > best:
                best, arg = float(v), r
        return best, arg

    cdsu = _DSU(n)
    for c in cand:
        cdsu.union(c[3], c[4])
    sets = {}
    for k, c in enumerate(cand):
        sets.setdefault(cdsu.find(c[3]), []).append(k)

    fixed = []                                          # dicts
    parts = {}                                          # candidate set root -> (partition, members)
    n_unoriented = 0
    implied_p = {}                                      # (a, b, code) -> p, over implied pairs
    unlisted = set()                                    # the implied pairs with no layer-1 row
    for root, ks in sets.items():
        members = sorted({x for k in ks for x in (cand[k][3], cand[k][4])})
        loc = {x: q for q, x in enumerate(members)}
        P = Sl.Partition(len(members), sex[members], year[members], depth=depth, min_gap=min_gap)
        seen = _implied_first_degree(P)
        for k in ks:                                    # already in decreasing p
            p, kind, r, x, y = cand[k]
            lx, ly = loc[x], loc[y]
            variants = P.generators(lx, ly, PAR if kind == 'PAR' else FS)
            newP, nvalid, ident, reason = _try(P, variants)
            if newP is None:
                conflicts.append((kind, r, x, y, p, reason, -1))
                continue
            if nvalid >= 0:
                now = _implied_first_degree(newP)
                new_p, bad = {}, None
                for (a, b, code) in sorted(now - seen):
                    pa, other = p_of(members[a], members[b], code)
                    if pa < conflict_p:
                        bad = other
                        break
                    new_p[(members[a], members[b], code)] = (pa, other < 0)
                if bad is not None:
                    conflicts.append((kind, r, x, y, p, 'implied_pair', bad))
                    continue
                implied_p.update({k: v[0] for k, v in new_p.items()})
                unlisted.update(k for k, v in new_p.items() if v[1])
                if nvalid > 1:
                    n_unoriented += 1
                P, seen = newP, now
            implied_p[(x, y, PAR if kind == 'PAR' else FS)] = p
            fixed.append({'kind': kind, 'pair': r, 'x': x, 'y': y, 'p': p,
                          'implied': nvalid < 0,
                          'idents': [(members[P.slot_name(s)[0]], P.slot_name(s)[1],
                                      members[P.slot_name(t)[0]], P.slot_name(t)[1])
                                     for s, t in ident]})
        parts[root] = (P, members)

    # 3. units: people joined by applied links; twin members follow their representative
    udsu = _DSU(n)
    for f in fixed:
        udsu.union(f['x'], f['y'])
    unit_rep = np.array([udsu.find(int(rep[i])) for i in range(n)], dtype=np.int64)
    _, unit = np.unique(unit_rep, return_inverse=True)
    unit = unit.astype(np.int64)

    # 4. the skeleton arrays from the partitions
    mother_row = np.full(n, -1, dtype=np.int64)
    father_row = np.full(n, -1, dtype=np.int64)
    fam_key = {}
    latent = {}                                         # (unit) -> set of latent parent classes
    for root, (P, members) in parts.items():
        q = P.quotient()
        for lx, x in enumerate(members):
            node = q.node_of_row[lx]
            for arr, pc in ((mother_row, q.mother[node]), (father_row, q.father[node])):
                if pc >= 0 and q.row[pc] >= 0:
                    arr[x] = members[q.row[pc]]
            fam_key[x] = (root, int(q.mother[node]), int(q.father[node]))
            for pc in (q.mother[node], q.father[node]):
                if pc >= 0 and q.row[pc] < 0:
                    latent.setdefault(int(unit[x]), set()).add((root, int(pc)))
    members_of = {}
    for i in range(n):
        members_of.setdefault(int(rep[i]), []).append(i)
    groups = {}
    for x, k in fam_key.items():
        groups.setdefault(k, []).append(x)
    family = np.full(n, -1, dtype=np.int64)
    label = 0
    for k, v in sorted(groups.items(), key=lambda kv: min(kv[1])):
        rows = [i for x in v for i in members_of[x]]
        if len(rows) >= 2:                              # a sibship: two or more rows
            family[rows] = label
            label += 1
    mother_row, father_row = mother_row[rep], father_row[rep]     # twins share their placement
    mrow = np.where(mother_row >= 0, rep[np.maximum(mother_row, 0)], -1)
    frow = np.where(father_row >= 0, rep[np.maximum(father_row, 0)], -1)
    twin_of = np.full(n, -1, dtype=np.int64)
    for r_, mem in members_of.items():
        if len(mem) > 1:
            twin_of[mem] = mem[0]
            twin_of[mem[0]] = mem[1]
    n_units = int(unit.max(initial=-1)) + 1
    unit_latent = np.zeros(n_units, dtype=np.int64)
    for u, s in latent.items():
        unit_latent[u] = len(s)

    # 5. uncertain pairs and components
    close = [k for k, c in enumerate(res.codes) if T.degree(c) is not None
             and 0 <= T.degree(c) <= max_degree]
    pclose = post[:, close].max(axis=1) if close else np.zeros(m)
    same_rep = r1 == r2
    settled = same_rep.copy()
    first_deg = np.zeros(m)                             # layer-1 mass on first-degree types
    for c in (PAR, CHI, FS, TW):
        first_deg += column(c)
    f_arr = np.clip(1.0 - first_deg, 1e-12, 1.0)
    f_arr[same_rep] = 1.0
    if implied_p:
        imp_pairs = {(a, b) if a < b else (b, a) for a, b, _ in implied_p}
        for pair_key in imp_pairs:
            rows_p = by_pair.get(pair_key)
            if not rows_p:
                continue
            for r in rows_p:
                a, b = int(r1[r]), int(r2[r])
                hit = None
                for code in (PAR, FS):
                    if (a, b, code) in implied_p:
                        hit = (code, True)
                    elif (b, a, code) in implied_p:
                        hit = (code, False)
                    if hit:
                        break
                c_hit = hit[0] if hit[1] else T.reverse(hit[0])
                pv = float(post[r, col[c_hit]])
                f_arr[r] = min(max(pv, 1e-12), 1.0)
                settled[r] = pv > thr
    p_sk_log = np.zeros(n)
    nz = f_arr < 1.0
    if nz.any():
        lf = np.log(f_arr[nz])
        p_sk_log = (np.bincount(pd.row1[nz], weights=lf, minlength=n)
                    + np.bincount(pd.row2[nz], weights=lf, minlength=n))
    for (a, b, code) in unlisted:
        f = float(np.clip(implied_p[(a, b, code)], 1e-12, 1.0))
        p_sk_log[a] += np.log(f)
        p_sk_log[b] += np.log(f)
    uncertain = np.flatnonzero((pclose > tau) & ~settled)
    cm = np.flatnonzero(pclose > tau)
    adj = sparse.coo_matrix((np.ones(cm.size), (pd.row1[cm], pd.row2[cm])), shape=(n, n))
    tw_rows = np.flatnonzero(rep != np.arange(n))
    adj = adj + sparse.coo_matrix((np.ones(tw_rows.size), (tw_rows, rep[tw_rows])), shape=(n, n))
    _, comp = csgraph.connected_components(adj, directed=False)
    comp = comp.astype(np.int64)
    comp_sizes = np.bincount(comp)

    # 6. blocks: units joined by uncertain pairs
    blocks, block_of = _make_blocks(n, unit, uncertain, pd.row1, pd.row2,
                                    [f['x'] for f in fixed], [(c[2], c[3]) for c in conflicts],
                                    comp, unit_latent, rep, max_block)
    uncertain_all = uncertain
    p_sk = np.exp(p_sk_log)
    # applied links count against p_skeleton through their implied pairs; people in a refused
    # link are flagged by the conflict, not by p
    skeleton = {'family': family, 'mother_row': mrow, 'father_row': frow, 'twin_of': twin_of,
                'p_skeleton': np.clip(p_sk, 0.0, 1.0)}
    fx = {'kind': np.array([f['kind'] for f in fixed], dtype=str),
          'pair': np.array([f['pair'] for f in fixed], dtype=np.int64),
          'x': np.array([f['x'] for f in fixed], dtype=np.int64),
          'y': np.array([f['y'] for f in fixed], dtype=np.int64),
          'p': np.array([f['p'] for f in fixed]),
          'implied': np.array([f['implied'] for f in fixed], dtype=bool),
          'idents': [f['idents'] for f in fixed]}
    cf = {'kind': np.array([c[0] for c in conflicts], dtype=str),
          'pair': np.array([c[1] for c in conflicts], dtype=np.int64),
          'row1': np.array([c[2] for c in conflicts], dtype=np.int64),
          'row2': np.array([c[3] for c in conflicts], dtype=np.int64),
          'p': np.array([c[4] for c in conflicts]),
          'reason': np.array([c[5] for c in conflicts], dtype=str),
          'other': np.array([c[6] for c in conflicts], dtype=np.int64)}
    return Layer2(n=n, skeleton=skeleton, rep=rep, unit=unit, unit_latent=unit_latent,
                  fixed=fx, conflicts=cf, component=comp, component_sizes=comp_sizes,
                  block_of=block_of, blocks=blocks, uncertain=uncertain_all,
                  params={'eps_fix': eps_fix, 'tau': tau, 'conflict_p': conflict_p,
                          'max_degree': max_degree, 'max_block': max_block, 'depth': depth,
                          'min_gap': min_gap},
                  n_unoriented=n_unoriented, _res=res, _sex=sex, _year=year)


# ---- Tarjan block-cut tree decomposition (PED-A1) -------------------------------------------

DEFAULT_BRIDGE_DEG1_MAX = 1e-3


@dataclass
class BlockCutTree:
    """Tarjan biconnected-component / block-cut decomposition of a simple undirected graph.

    n                    number of vertices (0..n-1)
    bccs                 list of (sorted_verts_tuple, edge_ids_tuple) per biconnected component
    bridges              list of edge_ids that are bridge edges (1-edge biconnected components)
    articulation_points  sorted list of cut-vertices belonging to >= 2 biconnected components
    isolated             sorted list of degree-0 vertices
    """
    n: int
    bccs: list
    bridges: list
    articulation_points: list
    isolated: list


@dataclass
class BlockCutPiece:
    """One piece (sub-block) of a block-cut decomposition tree."""
    pid: int
    verts: tuple              # sorted local vertex indices in L2.blocks[b].reps
    reps: np.ndarray          # corresponding representative individual rows
    uncertain: np.ndarray     # layer-1 uncertain rows internal to this piece
    within_budget: bool


@dataclass
class BlockCutEdge:
    """A tree cut connecting two pieces in a `BlockCutPlan`.

    kind    'bridge' (disjoint pieces joined by uncertain pair `row` between `u` in p1 and
            `v` in p2) or 'cut_vertex' (pieces sharing articulation vertex `u == v`)
    """
    kind: str
    p1: int
    p2: int
    u: int
    v: int
    row: int
    p_deg1: float


@dataclass
class BlockCutPlan:
    """Tree decomposition of a Layer-2 block into smaller pieces connected by low-deg-1
    bridges and/or articulation points."""
    block: int
    pieces: list
    cuts: list
    n_bridges_split: int
    n_cut_vertices_split: int
    all_within_budget: bool
    tree: BlockCutTree


def tarjan_block_cut(n, edges):
    """Iterative Tarjan algorithm for biconnected components, bridges, and articulation points.

    Parameters
    ----------
    n : int
        Number of vertices (0..n-1).
    edges : sequence of (u, v, edge_id)
        Undirected simple edges; self-loops (u == v) are ignored.
    """
    n = int(n)
    adj = [[] for _ in range(n)]
    for u, v, eid in edges:
        u, v = int(u), int(v)
        if u == v:
            continue
        adj[u].append((v, eid))
        adj[v].append((u, eid))

    disc = [-1] * n
    low = [0] * n
    parent = [-1] * n
    parent_edge = [None] * n
    timer = 0
    edge_stack = []
    bccs = []
    bridges = []
    art = set()
    isolated = []

    for root in range(n):
        if disc[root] != -1:
            continue
        if not adj[root]:
            isolated.append(root)
            continue
        disc[root] = low[root] = timer
        timer += 1
        root_children = 0
        stack = [[root, 0]]
        while stack:
            u, idx = stack[-1]
            if idx < len(adj[u]):
                v, eid = adj[u][idx]
                stack[-1][1] = idx + 1
                if eid == parent_edge[u]:
                    continue
                if disc[v] == -1:
                    parent[v] = u
                    parent_edge[v] = eid
                    if u == root:
                        root_children += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    edge_stack.append((u, v, eid))
                    stack.append([v, 0])
                elif disc[v] < disc[u]:
                    edge_stack.append((u, v, eid))
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                p = parent[u]
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] >= disc[p]:
                        comp_verts = set()
                        comp_eids = []
                        while edge_stack:
                            eu, ev, ee = edge_stack.pop()
                            comp_verts.add(eu)
                            comp_verts.add(ev)
                            comp_eids.append(ee)
                            if ee == parent_edge[u]:
                                break
                        bccs.append((tuple(sorted(comp_verts)), tuple(comp_eids)))
                        if len(comp_eids) == 1 and low[u] > disc[p]:
                            bridges.append(comp_eids[0])
                        if p != root:
                            art.add(p)
                else:
                    if root_children > 1:
                        art.add(root)

    return BlockCutTree(n=n, bccs=bccs, bridges=bridges,
                        articulation_points=sorted(art), isolated=sorted(isolated))


def block_cut_decompose(L2, res, b, *, max_people=16, max_uncertain=40,
                        bridge_deg1_max=DEFAULT_BRIDGE_DEG1_MAX,
                        split_cut_vertices=True, post=None):
    """Decompose Layer-2 block `b` along its Tarjan block-cut tree into smaller pieces joined
    by low-deg-1 bridges (`P(deg <= 1) < bridge_deg1_max`) and, for still-over-budget pieces,
    safe articulation points.

    Returns a `BlockCutPlan` when the block splits into at least 2 pieces (and `max_people >= 2`),
    otherwise None.
    """
    if max_people < 2:
        return None
    blk = L2.blocks[b]
    reps = np.asarray(blk.reps, dtype=np.int64)
    n = int(reps.size)
    if n < 3 or not blk.uncertain.size:
        return None
    loc = {int(r): q for q, r in enumerate(reps.tolist())}
    rep = L2.rep
    pd = res.data
    post_arr = res.post if post is None else post
    deg = T.degree_array(res.codes)
    deg1_mask = (deg >= 0) & (deg <= 1)

    # Build simple undirected block graph: fixed skeleton links (unsplittable) + uncertain pairs.
    edge_meta = {}          # (u, v) with u < v -> {'fixed': bool, 'rows': list, 'p_deg1': float}
    fx_x, fx_y = L2.fixed['x'], L2.fixed['y']
    for k in blk.links:
        a = loc.get(int(rep[fx_x[k]]))
        c = loc.get(int(rep[fx_y[k]]))
        if a is None or c is None or a == c:
            continue
        key = (a, c) if a < c else (c, a)
        edge_meta[key] = {'fixed': True, 'rows': [], 'p_deg1': 1.0}
    for r in np.asarray(blk.uncertain, dtype=np.int64).tolist():
        a = loc.get(int(rep[pd.row1[r]]))
        c = loc.get(int(rep[pd.row2[r]]))
        if a is None or c is None or a == c:
            continue
        key = (a, c) if a < c else (c, a)
        p1 = float(post_arr[r, deg1_mask].sum()) if deg1_mask.any() else 0.0
        if key not in edge_meta:
            edge_meta[key] = {'fixed': False, 'rows': [int(r)], 'p_deg1': p1}
        else:
            edge_meta[key]['rows'].append(int(r))
            if not edge_meta[key]['fixed']:
                edge_meta[key]['p_deg1'] = max(edge_meta[key]['p_deg1'], p1)

    edge_keys = sorted(edge_meta)
    edges = [(u, v, eid) for eid, (u, v) in enumerate(edge_keys)]
    tree = tarjan_block_cut(n, edges)

    # Step 1: identify splittable bridges (non-fixed bridges with P(deg <= 1) < bridge_deg1_max).
    bridge_set = set(tree.bridges)
    split_bridges = []
    for eid in sorted(bridge_set):
        key = edge_keys[eid]
        meta = edge_meta[key]
        if (not meta['fixed']) and meta['rows'] and meta['p_deg1'] < bridge_deg1_max:
            split_bridges.append(eid)
    split_bridge_set = set(split_bridges)

    # Partition vertices by removing splittable bridges -> super-components forming a tree.
    dsu = _DSU(n)
    for eid, (u, v) in enumerate(edge_keys):
        if eid not in split_bridge_set:
            dsu.union(u, v)
    comp_verts = {}
    for v in range(n):
        comp_verts.setdefault(dsu.find(v), []).append(v)

    # Map each initial piece to its vertex set and internal edge keys.
    piece_verts = [set(vs) for _, vs in sorted(comp_verts.items(), key=lambda kv: min(kv[1]))]
    v_to_piece = {}
    for pid, vs in enumerate(piece_verts):
        for v in vs:
            v_to_piece[v] = pid

    # Edge-set owned by each piece (used so cut-vertex splitting partitions edges cleanly).
    piece_edges = [set() for _ in piece_verts]
    cuts = []               # list of dicts: {'kind', 'p1', 'p2', 'u', 'v', 'row', 'p_deg1'}
    for eid, (u, v) in enumerate(edge_keys):
        if eid in split_bridge_set:
            p1, p2 = v_to_piece[u], v_to_piece[v]
            meta = edge_meta[(u, v)]
            cuts.append({'kind': 'bridge', 'p1': p1, 'p2': p2, 'u': u, 'v': v,
                         'row': int(meta['rows'][0]), 'p_deg1': float(meta['p_deg1'])})
        else:
            piece_edges[v_to_piece[u]].add((u, v))

    def _unc_count(ekeys):
        return sum(len(edge_meta[k]['rows']) for k in ekeys)

    # Step 2: if any piece is still over budget, split along safe articulation points inside it.
    n_cut_vertices_split = 0
    if split_cut_vertices:
        changed = True
        while changed:
            changed = False
            for pid in range(len(piece_verts)):
                vs = piece_verts[pid]
                eks = piece_edges[pid]
                if len(vs) <= max_people and _unc_count(eks) <= max_uncertain:
                    continue
                vlist = sorted(vs)
                vmap = {v: i for i, v in enumerate(vlist)}
                sub_ek = sorted(eks)
                sub_edges = [(vmap[u], vmap[v], i) for i, (u, v) in enumerate(sub_ek)]
                sub_tree = tarjan_block_cut(len(vlist), sub_edges)
                if not sub_tree.articulation_points or len(sub_tree.bccs) < 2:
                    continue
                # Find an articulation point whose removal separates >= 2 BCC groups where at
                # least one side has only low-deg-1 non-fixed edges incident to the cut vertex.
                best_split = None
                for ap_loc in sub_tree.articulation_points:
                    ap = vlist[ap_loc]
                    # Group BCCs touching ap; edges incident to ap with fixed=True or
                    # p_deg1 >= bridge_deg1_max must stay together in the "anchor" group.
                    # Connected components of sub-graph after removing vertex ap:
                    rem = [v for v in vlist if v != ap]
                    rloc = {v: i for i, v in enumerate(rem)}
                    rdsu = _DSU(len(rem))
                    for (u, v) in sub_ek:
                        if u != ap and v != ap:
                            rdsu.union(rloc[u], rloc[v])
                    branches = {}
                    for v in rem:
                        branches.setdefault(rdsu.find(rloc[v]), set()).add(v)
                    if len(branches) < 2:
                        continue
                    branch_list = []
                    for br_vs in branches.values():
                        br_with_ap = br_vs | {ap}
                        br_eks = {(u, v) for (u, v) in sub_ek
                                  if u in br_with_ap and v in br_with_ap}
                        inc = [edge_meta[k] for k in br_eks if ap in k]
                        max_p1 = max((m['p_deg1'] for m in inc), default=0.0)
                        has_fix = any(m['fixed'] for m in inc)
                        safe = (not has_fix) and (max_p1 < bridge_deg1_max)
                        branch_list.append((br_with_ap, br_eks, safe, max_p1))
                    safe_br = [x for x in branch_list if x[2]]
                    if not safe_br:
                        continue
                    # Pick the most balanced safe split: one branch (or union of safe branches)
                    # vs the rest, preferring splits that put a branch within budget.
                    unsafe_br = [x for x in branch_list if not x[2]]
                    if not unsafe_br:
                        # All branches are safe: peel off the largest branch that fits in budget
                        # (or the largest branch smaller than the piece).
                        safe_br.sort(key=lambda x: (
                            not (len(x[0]) <= max_people and _unc_count(x[1]) <= max_uncertain),
                            -len(x[0]), min(x[0])))
                        side_b = safe_br[0]
                        others = safe_br[1:]
                    else:
                        safe_br.sort(key=lambda x: (
                            not (len(x[0]) <= max_people and _unc_count(x[1]) <= max_uncertain),
                            -len(x[0]), min(x[0])))
                        side_b = safe_br[0]
                        others = unsafe_br + safe_br[1:]
                    vs_a = set().union(*(x[0] for x in others))
                    eks_a = set().union(*(x[1] for x in others))
                    vs_b, eks_b, _, p1_b = side_b
                    if len(vs_a) >= len(vs) or len(vs_b) >= len(vs):
                        continue
                    score = (max(len(vs_a), len(vs_b)), abs(len(vs_a) - len(vs_b)))
                    if best_split is None or score < best_split[0]:
                        best_split = (score, ap, vs_a, eks_a, vs_b, eks_b, p1_b)
                if best_split is None:
                    continue
                _, ap, vs_a, eks_a, vs_b, eks_b, p1_b = best_split
                new_pid = len(piece_verts)
                piece_verts[pid] = vs_a
                piece_edges[pid] = eks_a
                piece_verts.append(vs_b)
                piece_edges.append(eks_b)
                # Re-attach any existing cuts touching pid to whichever child holds their vertex.
                for c in cuts:
                    if c['p1'] == pid:
                        if c['u'] in vs_b and c['u'] != ap:
                            c['p1'] = new_pid
                    if c['p2'] == pid:
                        if c['v'] in vs_b and c['v'] != ap:
                            c['p2'] = new_pid
                cuts.append({'kind': 'cut_vertex', 'p1': pid, 'p2': new_pid,
                             'u': ap, 'v': ap, 'row': -1, 'p_deg1': float(p1_b)})
                n_cut_vertices_split += 1
                changed = True
                break

    if len(piece_verts) < 2:
        return None

    # Step 3: coarsen tiny/empty pieces (0 uncertain pairs or <= 2 people) back into a neighbor
    # when the merged piece still fits within budget, avoiding degenerate singleton vertices.
    alive = [True] * len(piece_verts)
    while True:
        best_merge = None
        for ci, c in enumerate(cuts):
            if c is None:
                continue
            p1, p2 = c['p1'], c['p2']
            if not (alive[p1] and alive[p2]) or p1 == p2:
                continue
            u1, u2 = _unc_count(piece_edges[p1]), _unc_count(piece_edges[p2])
            tiny = (u1 == 0 or u2 == 0 or len(piece_verts[p1]) <= 2
                    or len(piece_verts[p2]) <= 2)
            if not tiny:
                continue
            merged_v = piece_verts[p1] | piece_verts[p2]
            merged_e = piece_edges[p1] | piece_edges[p2]
            if c['kind'] == 'bridge':
                ek = (c['u'], c['v']) if c['u'] < c['v'] else (c['v'], c['u'])
                merged_e = merged_e | {ek}
            if len(merged_v) <= max_people and _unc_count(merged_e) <= max_uncertain:
                key = (len(merged_v), _unc_count(merged_e), ci)
                if best_merge is None or key < best_merge[0]:
                    best_merge = (key, ci, p1, p2, merged_v, merged_e)
        if best_merge is None:
            break
        _, ci, p1, p2, merged_v, merged_e = best_merge
        piece_verts[p1] = merged_v
        piece_edges[p1] = merged_e
        alive[p2] = False
        cuts[ci] = None
        for oc in cuts:
            if oc is None:
                continue
            if oc['p1'] == p2:
                oc['p1'] = p1
            if oc['p2'] == p2:
                oc['p2'] = p1

    # Compact alive pieces and cuts.
    old_to_new = {}
    pieces_out = []
    for old_id, ok in enumerate(alive):
        if not ok:
            continue
        new_id = len(pieces_out)
        old_to_new[old_id] = new_id
        vs = tuple(sorted(piece_verts[old_id]))
        unc_rows = sorted({r for ek in piece_edges[old_id] for r in edge_meta[ek]['rows']})
        unc_arr = np.array(unc_rows, dtype=np.int64)
        within = (len(vs) <= max_people) and (unc_arr.size <= max_uncertain)
        pieces_out.append(BlockCutPiece(pid=new_id, verts=vs, reps=reps[list(vs)],
                                        uncertain=unc_arr, within_budget=within))

    if len(pieces_out) < 2:
        return None

    cuts_out = []
    n_br = n_cv = 0
    for c in cuts:
        if c is None:
            continue
        p1, p2 = old_to_new[c['p1']], old_to_new[c['p2']]
        if p1 == p2:
            continue
        cuts_out.append(BlockCutEdge(kind=c['kind'], p1=p1, p2=p2, u=int(c['u']), v=int(c['v']),
                                     row=int(c['row']), p_deg1=float(c['p_deg1'])))
        if c['kind'] == 'bridge':
            n_br += 1
        else:
            n_cv += 1

    if not cuts_out:
        return None

    return BlockCutPlan(block=int(b), pieces=pieces_out, cuts=cuts_out,
                        n_bridges_split=n_br, n_cut_vertices_split=n_cv,
                        all_within_budget=all(p.within_budget for p in pieces_out),
                        tree=tree)
