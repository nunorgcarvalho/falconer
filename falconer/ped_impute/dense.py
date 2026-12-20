r"""pedImpute's layer-3 driver, for every cohort: blocks over budget are split or windowed
(design section 3.5, task C1).

This is the default driver of layer 3 for sparse and dense cohorts alike (user decision
2026-12-07): `multiway.infer_pedigrees`, the default layer 3, runs its blocks through
`infer_pedigrees_dense` (its `driver='dense'`), each exact search and each window in that
function's `mode` ('rescore' by default).  On sparse cohorts it was as accurate as searching
every block whole (slightly better) at about 40% less time, because the few large sparse
blocks are split rather than searched against a time limit; on dense cohorts the plain
search cannot finish at all (notes/fam_impute/pedImpute_density.md, sections 3 and 5).  Called
on its own, without `multiway`, it runs the pairwise search (`search.search_block`).  Its
output, like any layer 3, is reported blended with layer 1 (`search.Layer3.blended_post`): windows on their
own are overconfident, and the blend is what makes them safe.

In a dense cohort the blocks of layer 2 grow into whole families of hundreds or thousands of
people, and a best-first search over a block's uncertain pairs (`search.search_block`) runs out
of time beyond about 16 people.  This module keeps the search and its scoring as they are and
changes only what it is run on.  A block is *within budget* when it has at most `max_people`
people and at most `max_uncertain` uncertain pairs; such a block is searched exactly.  A block
over budget goes through these steps, in order:

1. **Cousin fallback** (`cousin_fallback=True`).  Its *cousin-level* uncertain pairs, whose
   layer-1 posterior puts less than `eps_cousin` on every type of degree 0 to 2, are taken out
   of the uncertain set and the block is rebuilt from what is left (`Layer2.reblock`).  These
   pairs are the numerous, weakly typed ones that make blocks percolate (S3 section 0.2); they
   keep their layer-1 posterior, which is a degree-level answer with the split within the third
   degree from layer 1's prior and ages.  A piece of the block that is now within budget is
   searched exactly.  A cousin-level pair inside a piece (or a window) keeps its layer-1
   posterior, and by default (`fallback_evidence='flat'`) its likelihood there is flat: the
   search can no longer assert its relationship, so its evidence would otherwise push the
   pairs the search does decide toward whatever implies it (a strong first-cousin signal is
   explained by bending a neighboring pair), a bias the full block search does not have.
2. **Windows** for every piece still over budget.  Each uncertain pair $(i, j)$ gets a window:
   $i$, $j$ and up to `window_people` - 2 of their relatives in the block, the people related
   to both first, then by the sum of their expected kinship with $i$ and $j$ under the current
   posterior.  The window's skeleton is the block's skeleton restricted to these people (every
   slot of a window person keeps its class, so a first-degree link to someone outside the
   window becomes a latent parent), and its uncertain pairs are the block's uncertain pairs
   inside it.  The search runs on the window, and the pair takes the marginal of its own
   window; pairs that share a window share the search.  This is local exactness with an
   approximate boundary: relationships that reach outside the window do not enter.
3. **Decimation** (`rounds` > 1).  After the windows, every windowed pair's posterior is
   replaced by its window marginal, and layer 2 is rebuilt on these posteriors with its usual
   thresholds (`skeleton.build`): a pair now certain to be a parent, child or full sibling
   becomes a fixed link, a pair now certain to be distant leaves the uncertain set, and the
   candidates of the others narrow.  The blocks this produces are processed again by steps 1
   and 2.  The evidence and the priors the search scores with are never replaced, only the
   posteriors that choose the candidates and the blocks, so no evidence is counted twice.

Every listed pair ends with one of these sources (`DenseLayer3.method`): `layer1` (in no
searched block), `block` (an exact search of a block or a piece within budget), `window`, or
`fallback` (a cousin-level pair left out of the search).  Blocks within budget from the start
are searched exactly as `search.infer_pedigrees` would; in a sparse cohort, where every block
is within budget, the two give the same result.

**Co-parents from the windows.**  A window's kept pedigrees are not kept (the block's pedigree
tables give the windowed part of a block its skeleton, which has first-degree links only), so two
people who are co-parents only through a latent offspring, for example a grandparent couple
whose child is unsampled, would read probability 0 there.  Each window therefore also returns,
for every pair of its people that some kept pedigree makes co-parents, the probability that
they are (the weight of those pedigrees, normalized over the kept ones), and the part of it in
which their shared offspring is latent.  The driver combines these per pair over the windows
that hold both people: it takes the window whose seed set (the target pairs that made it) is
closest to the pair, ranking by the decimation round (later first), the pair being a target
itself, the number of the two who are seeds, the number of target pairs that touch either, and
the smaller residual; the spread of the marginals across the windows that hold both is kept
(`DenseLayer3.coparents`, aggregates in `coparent_summary`).  `outputs.assemble` reports them
for the pairs no exactly searched piece holds (table `window_coparents`), and `mates` reads
them alongside the pedigree tables, which stay authoritative where they are exact.

Public names: DenseLayer3, infer_pedigrees_dense, METHODS, DEFAULT_MAX_PEOPLE,
DEFAULT_MAX_UNCERTAIN, DEFAULT_WINDOW_PEOPLE, DEFAULT_BLOCK_TIME_LIMIT,
DEFAULT_WINDOW_TIME_LIMIT, DEFAULT_BLOCK_MAX_EXPAND, DEFAULT_WINDOW_MAX_EXPAND,
DEFAULT_BLOCK_MAX_WORK, DEFAULT_WINDOW_MAX_WORK.
"""
import heapq
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np

from . import ages as A
from . import schema as S
from . import search as Se
from . import skeleton as Sk
from . import slots as Sl
from . import types as T

__all__ = ['DenseLayer3', 'infer_pedigrees_dense', 'solve_block_cut', 'METHODS',
           'DEFAULT_MAX_PEOPLE', 'DEFAULT_MAX_UNCERTAIN', 'DEFAULT_WINDOW_PEOPLE',
           'DEFAULT_BLOCK_TIME_LIMIT', 'DEFAULT_WINDOW_TIME_LIMIT',
           'DEFAULT_BLOCK_MAX_EXPAND', 'DEFAULT_WINDOW_MAX_EXPAND',
           'DEFAULT_BLOCK_MAX_WORK', 'DEFAULT_WINDOW_MAX_WORK']

DEFAULT_MAX_PEOPLE = 16
DEFAULT_MAX_UNCERTAIN = 40
DEFAULT_WINDOW_PEOPLE = 8
DEFAULT_EPS_COUSIN = 0.01
DEFAULT_BLOCK_TIME_LIMIT = 300.0
DEFAULT_WINDOW_TIME_LIMIT = 300.0
DEFAULT_BLOCK_MAX_EXPAND = Se.DEFAULT_MAX_EXPAND
DEFAULT_WINDOW_MAX_EXPAND = 1250
DEFAULT_BLOCK_MAX_WORK = Se.DEFAULT_MAX_WORK
DEFAULT_WINDOW_MAX_WORK = None if Se.DEFAULT_MAX_WORK is None else Se.DEFAULT_MAX_WORK // 4
#: Sources of a pair's posterior, by the codes of `DenseLayer3.method`.
METHODS = ('layer1', 'block', 'window', 'fallback')
_L1, _BLOCK, _WINDOW, _FALLBACK = range(4)


@dataclass
class DenseLayer3(Se.Layer3):
    """Output of `infer_pedigrees_dense`: a `search.Layer3` (`blocks` holds the exactly
    searched blocks and pieces, keyed by their position in `pieces`) with

    method      (m,) int8: the source of each row's posterior, an index into `METHODS`
    pieces      list of (Layer2, block id) of the exactly searched blocks, by key of `blocks`:
                the layer 2 the piece is a block of (the input layer 2 for a block within
                budget, its re-blocked copy after the cousin fallback, or the rebuilt layer 2
                of a decimation round) and its block id there
    piece_block (n_pieces,) int: the block of the input layer 2 that holds each piece (every
                piece lies inside one block; `outputs.assemble` reads it)
    piece_round (n_pieces,) int: the round that searched each piece (a later round's piece
                supersedes an earlier one over the same people)
    windows     per window searched: {'people', 'uncertain', 'targets', 'seconds',
                'approximate', 'residual', 'round'}
    rounds      per round: counts and seconds
    density     the cohort's density headline (`density.DensityResult.headline`: R3, the
                headline measure, its regime, and the rest), or None
    coparents   {(a, b): {'p', 'p_latent', 'n_windows', 'p_min', 'p_max'}}: for every pair of
                people (rows of layer 2, a < b) that some window's kept pedigrees make
                co-parents, the window marginals combined (module notes, 'Co-parents from the
                windows'); `outputs.assemble` reports them in `window_coparents`
    coparent_summary  aggregates of `coparents`: pairs, pairs held by several windows and the
                spread of their marginals across those windows
    """
    method: np.ndarray = None
    pieces: list = field(default_factory=list, repr=False)
    piece_block: np.ndarray = None
    piece_round: np.ndarray = None
    windows: list = field(default_factory=list, repr=False)
    rounds: list = field(default_factory=list)
    density: dict = None
    coparents: dict = field(default_factory=dict, repr=False)
    coparent_summary: dict = field(default_factory=dict)

    def blocks_table(self):
        """The schema table 'blocks' over the exactly searched blocks and pieces (keyed by
        piece)."""
        return super().blocks_table()

    def components_table(self):
        """The schema table 'components' over the exactly searched blocks and pieces (keyed
        by piece): people, pedigrees kept and their entropy."""
        ids = sorted(self.blocks)
        br = [self.blocks[b] for b in ids]
        return S.validate_table('components', {
            'block': np.array(ids, dtype=np.int64),
            'n_sampled': np.array([b.stats['n_people'] for b in br], dtype=np.int64),
            'n_latent': np.zeros(len(ids), dtype=np.int64),
            'n_pedigrees': np.array([b.n_pedigrees for b in br], dtype=np.int64),
            'entropy': np.array([b.entropy for b in br]),
            'flags': np.array(['approximate' if b.approximate else '' for b in br],
                              dtype=object).astype(str) if br else np.array([], dtype=str)})

    def method_counts(self):
        """{method: number of rows}."""
        return {name: int((self.method == k).sum()) for k, name in enumerate(METHODS)}

    def summary(self):
        out = super().summary()
        if self.density is not None:
            out = {'R3': self.density['R3'], 'regime': self.density['regime'], **out}
        w = self.windows
        sec = np.array([x['seconds'] for x in w]) if w else np.zeros(0)
        out.update({'method': self.method_counts(), 'n_windows': len(w),
                    'window_seconds_total': float(sec.sum()),
                    'window_people_max': int(max((x['people'] for x in w), default=0)),
                    'windows_approximate': int(sum(x['approximate'] for x in w)),
                    'windows_hit_max_expand': int(sum(bool(x.get('hit_max_expand', False)) for x in w)),
                    'windows_hit_max_work': int(sum(bool(x.get('hit_max_work', False)) for x in w)),
                    'windows_hit_time_limit': int(sum(bool(x.get('hit_time_limit', False)) for x in w)),
                    'window_coparents': self.coparent_summary,
                    'rounds': self.rounds})
        return out


# ---- windows -------------------------------------------------------------------------------

class _Windows:
    """The interface `search._Model` reads from a `skeleton.Layer2` (`block_partition`,
    `blocks[b].uncertain`, `rep`, `_sex`, `_year`), over windows of one block: window k is a
    subset of the block's people with the block's skeleton restricted to them."""

    def __init__(self, L2, b, depth, min_gap):
        P0, reps = L2.block_partition(b, depth=depth, min_gap=min_gap)
        q = P0.quotient()
        self.rep, self._sex, self._year = L2.rep, L2._sex, L2._year
        self.reps0 = np.asarray(reps)
        self.loc = {int(r): k for k, r in enumerate(self.reps0.tolist())}
        self.cls = q.cls.reshape(P0.n, P0.S)
        self.pinned = q.pinned
        self.depth, self.min_gap = P0.depth, P0.min_gap
        self.blocks = []
        self.pos = []
        self.rows = []                      # layer-1 rows inside each window

    def add(self, pos, uncertain):
        pos = np.sort(np.asarray(pos, dtype=np.int64))
        self.pos.append(pos)
        self.blocks.append(SimpleNamespace(reps=self.reps0[pos],
                                           uncertain=np.asarray(uncertain, dtype=np.int64)))
        return len(self.blocks) - 1

    def block_partition(self, b, *, depth=None, min_gap=None):
        pos = self.pos[b]
        reps = self.reps0[pos]
        P = Sl.Partition(pos.size, self._sex[reps], self._year[reps], depth=self.depth,
                         min_gap=self.min_gap)
        return P._from_classes(self.cls[pos].ravel(), pinned=self.pinned), reps


def _expected_kinship(res, post):
    phi = np.array([T.kinship(c) if T.degree(c) is not None else 0.0 for c in res.codes])
    return post @ phi


def _plan_windows(L2, res, post, b, rows, targets, window_people, depth, min_gap):
    """(_Windows, [(window id, target rows)]) for the target rows (uncertain pairs) of block
    b, windows deduplicated by their people."""
    W = _Windows(L2, b, depth, min_gap)
    rep = L2.rep
    pd = res.data
    rows = np.asarray(rows, dtype=np.int64)
    a_all = np.array([W.loc[int(x)] for x in rep[pd.row1[rows]]], dtype=np.int64)
    c_all = np.array([W.loc[int(x)] for x in rep[pd.row2[rows]]], dtype=np.int64)
    ek = _expected_kinship(res, post[rows])
    nbr = {}
    for a, c, w in zip(a_all.tolist(), c_all.tolist(), ek.tolist()):
        if a != c:
            nbr.setdefault(a, {})[c] = max(w, nbr.get(a, {}).get(c, 0.0))
            nbr.setdefault(c, {})[a] = max(w, nbr.get(c, {}).get(a, 0.0))
    row_pos = {int(r): (int(a), int(c)) for r, a, c in zip(rows.tolist(), a_all.tolist(),
                                                           c_all.tolist())}
    rows_of_person = {}
    for r, (a, c) in row_pos.items():
        rows_of_person.setdefault(a, []).append((r, c))
        if c != a:
            rows_of_person.setdefault(c, []).append((r, a))
    unc_set = {int(r) for r in np.asarray(L2.blocks[b].uncertain).tolist()}
    by_key = {}
    for r in targets:
        a, c = row_pos[int(r)]
        by_key.setdefault((min(a, c), max(a, c)), []).append(int(r))
    seen = {}
    plan = {}
    k_more = max(int(window_people) - 2, 0)
    for (a, c), trs in by_key.items():
        na, nc = nbr.get(a, {}), nbr.get(c, {})
        cand = (set(na) | set(nc)) - {a, c}
        ranked = sorted(cand, key=lambda x: (-(x in na and x in nc),
                                             -(na.get(x, 0.0) + nc.get(x, 0.0)), x))
        people = frozenset([a, c] + ranked[:k_more])
        wid = seen.get(people)
        if wid is None:
            inside = sorted({r for x in people for r, y in rows_of_person.get(x, ())
                             if y in people})
            wid = W.add(sorted(people), [r for r in inside if r in unc_set])
            W.rows.append(inside)
            seen[people] = wid
            plan[wid] = []
        plan[wid].extend(trs)
    return W, list(plan.items())


# ---- Tarjan block-cut tree BP & recombination (PED-A1) -------------------------------------

_UN, _CX = T.UNRELATED, T.COMPLEX


def _rev_raw(raw):
    if raw in (_UN, _CX):
        return raw
    u, v, a = T.parse_code(raw)
    return T.type_code(v, u, a)


def _age_total_sub(M_full, q, rel, verts_block, n_groups, group, P, ckey=None, mult=None):
    """Exact total age log-density (including unoriented mirror-group multiplicity) of a
    partition `q` (of `P`) whose local people 0..m-1 map to `verts_block` in `M_full`; flips
    of the mirror groups that coincide are counted once (`search._log_stabilizer`)."""
    m = len(verts_block)
    stab = Se._log_stabilizer(M_full, P, n_groups, ckey, mult)
    if not M_full.res.data.ages_known:
        return n_groups * math.log(2.0) - stab
    comps = Se._components(rel, range(m))
    tot_a = 0.0
    tot_k = 0
    qm, qf, qs = q.mother, q.father, q.sex
    nd_of_row = q.node_of_row
    for comp in comps:
        loc_list = sorted(comp)
        b_persons = tuple(int(verts_block[p]) for p in loc_list)
        # Canonicalize order by block person id for cache hits
        order_p = sorted(range(len(loc_list)), key=lambda i: b_persons[i])
        b_sorted = tuple(b_persons[i] for i in order_p)
        nodes = nd_of_row[[loc_list[i] for i in order_p]]
        sig = (b_sorted, A.component_signature(qm, qf, qs, nodes, group))
        cached = M_full._age_cache.get(sig)
        if cached is None:
            p_idx = list(b_sorted)
            cached = A.joint_log_density(qm, qf, qs, nodes, M_full.year[p_idx],
                                         M_full.ages, obs_var=M_full.obs_var[p_idx],
                                         h_mean=M_full.h_mean, h_var=M_full.h_var,
                                         group=group)
            M_full._age_cache[sig] = cached
        tot_a += cached[0]
        tot_k += cached[1]
    return tot_a + (n_groups - tot_k) * math.log(2.0) - stab


def _disjoint_union_partition(M_full, P1, V1, P2, V2):
    """Disjoint union of partitions P1 (on block verts V1) and P2 (on block verts V2)."""
    q1, q2 = P1.quotient(), P2.quotient()
    V12 = list(V1) + list(V2)
    cls12 = np.concatenate([q1.cls, q2.cls + q1.n_classes])
    pin12 = np.concatenate([q1.pinned, q2.pinned])
    P = Sl.Partition(len(V12), M_full.sex[V12], M_full.year[V12],
                     depth=M_full.P0.depth, min_gap=M_full.P0.min_gap)
    return P._from_classes(cls12, pinned=pin12), V12


def _restrict_partition(M_full, P, keep_idx, verts_keep):
    """Restrict partition `P` to local rows `keep_idx` (corresponding to block verts
    `verts_keep`), preserving all slot classes."""
    q = P.quotient()
    cls = q.cls.reshape(P.n, P.S)[keep_idx].ravel()
    P_sub = Sl.Partition(len(keep_idx), M_full.sex[verts_keep], M_full.year[verts_keep],
                         depth=P.depth, min_gap=P.min_gap)
    return P_sub._from_classes(cls, pinned=q.pinned)


def _mapped_rel(M_full, h):
    """{(a, b): mapped code} (local a < b) of hypothesis h."""
    rel = getattr(h, '_rel', None)
    if rel is not None:
        return {k: M_full.mapped(c) for k, c in rel.items() if M_full.mapped(c) != _UN}
    return dict(h.types)


def _glue_bridge_pair(M_full, V1, h1, V2, h2, cut):
    """Exact bridge factor between hypothesis `h1` (on `V1`) and `h2` (on `V2`) across bridge
    `cut` (`cut.u` in `V1`, `cut.v` in `V2`).

    Returns `(log_phi, log_psi_by_code, best_by_code)` where:
      - `log_psi_by_code[c]` is the log-sum-exp of exact cross-bridge deltas (bridge evidence +
        bridge generator prior + induced cross-bridge absent/listed pair terms + exact joint
        age delta + optional multiway per-pair phase terms) over distinct canonical merged
        partitions giving bridge type `c` (in block-canonical orientation `min(u,v) < max(u,v)`).
      - `log_phi` is logsumexp over `c`.
      - `best_by_code[c]` is `(best_delta, best_P, cross_types)` for gluing / listed cross pairs.
    """
    n1, n2 = len(V1), len(V2)
    u_loc = V1.index(cut.u)
    v_loc = n1 + V2.index(cut.v)
    key_e = (cut.u, cut.v) if cut.u < cut.v else (cut.v, cut.u)
    flip_e = cut.u > cut.v
    t_e = M_full.unc_index.get(key_e)
    cands_e = M_full.unc[t_e]['cand'] if t_e is not None else []

    P_union, V12 = _disjoint_union_partition(M_full, h1.partition, V1, h2.partition, V2)
    mrel1 = _mapped_rel(M_full, h1)
    mrel2 = _mapped_rel(M_full, h2)

    # Distant choice: disjoint union, zero cross-bridge delta.
    by_code = {_UN: [(0.0, P_union, {})]}

    if cands_e:
        masks_u, _ = Se._mirror_info(P_union)
        images_u, _ = Se._images(P_union, masks_u, (u_loc, v_loc), Se.MAX_IMAGE_GROUPS)
        base_ages = h1.ages + h2.ages
        for code_e in cands_e:
            code_uv = T.reverse(code_e) if flip_e else code_e
            prior_e = M_full.gen_prior(t_e, code_e)
            seen_ck = set()
            seen_ek = set()
            gens = P_union.generators(u_loc, v_loc, code_uv)
            entries = []
            for base in images_u:
                for v in gens:
                    P2 = base.with_identified(v)
                    if P2 is None:
                        continue
                    ek = Se._exact_key(P2)
                    if ek in seen_ek:
                        continue
                    seen_ek.add(ek)
                    q2 = P2.quotient()
                    nd2 = q2.node_of_row
                    ty2 = Sl.Typer(q2)
                    if M_full.mapped(ty2.relationship(int(nd2[u_loc]), int(nd2[v_loc]))) != code_uv:
                        continue
                    rel12 = ty2.all_pairs(nd2)
                    # Check within-V1 and within-V2 types preserved & compute cross-bridge E/X.
                    ok = True
                    dE = 0.0
                    dX = 0.0
                    cross_types = {}
                    w1_seen = {}
                    w2_seen = {}
                    for (a, c), raw in rel12.items():
                        if c < n1:
                            m_new = M_full.mapped(raw)
                            if m_new == _CX and (V12[a], V12[c]) not in M_full.root_cx:
                                ok = False
                                break
                            if m_new != _UN:
                                w1_seen[(a, c)] = m_new
                        elif a >= n1:
                            m_new = M_full.mapped(raw)
                            ba, bc = V12[a], V12[c]
                            bkey = (ba, bc) if ba < bc else (bc, ba)
                            if m_new == _CX and bkey not in M_full.root_cx:
                                ok = False
                                break
                            if m_new != _UN:
                                w2_seen[(a - n1, c - n1)] = m_new
                        else:
                            ba, bc = V12[a], V12[c]
                            if ba < bc:
                                bkey, raw_b = (ba, bc), raw
                            else:
                                bkey, raw_b = (bc, ba), _rev_raw(raw)
                            m_new = M_full.mapped(raw_b)
                            if m_new == _CX and bkey not in M_full.root_cx:
                                ok = False
                                break
                            if m_new != _UN:
                                dE += M_full.delta(bkey, m_new)
                                if M_full.ev is not None:
                                    dX += M_full.extra(bkey, raw_b)
                                cross_types[bkey] = m_new
                    if not ok or w1_seen != mrel1 or w2_seen != mrel2:
                        continue
                    ckey, masks2, group2, mult2 = Se._mirror_and_canon_mult(P2)
                    if ckey in seen_ck:
                        continue
                    seen_ck.add(ckey)
                    a_tot = _age_total_sub(M_full, q2, rel12, V12, len(masks2), group2, P2,
                                           ckey, mult2)
                    delta = dE + prior_e + (a_tot - base_ages) + dX
                    entries.append((delta, P2, cross_types))
            if entries:
                by_code[code_e] = entries

    log_psi = {}
    best_by_code = {}
    for c, lst in by_code.items():
        log_psi[c] = Se._lse1d([x[0] for x in lst])
        best_by_code[c] = max(lst, key=lambda x: x[0])
    log_phi = Se._lse1d(list(log_psi.values()))
    return log_phi, log_psi, best_by_code


def _partition_class_idents(P, row_map):
    """Slot-pair identifications `(s0, s)` encoding every equivalence class of `P`, with person
    indices remapped by `row_map` (in a target partition with the same `P.S`)."""
    q = P.quotient()
    S_ = P.S
    cls = q.cls.tolist()
    first = {}
    pairs = []
    for p in range(P.n):
        tp = row_map[p]
        base_in = p * S_
        base_out = tp * S_
        for s in range(S_):
            c = cls[base_in + s]
            slot_out = base_out + s
            prev = first.get(c)
            if prev is None:
                first[c] = slot_out
            else:
                pairs.append((prev, slot_out))
    return pairs


def _merge_at_vertex(M_full, P1, V1, P2, V2, w):
    """Glue partitions `P1` (on `V1`) and `P2` (on `V2`) at shared vertex `w` (`V1 ∩ V2 = {w}`).
    Returns `(P_glued, V12, loc_of_v2)` or `(None, V12, loc_of_v2)` if incompatible."""
    n1, n2 = len(V1), len(V2)
    w1 = V1.index(w)
    w2 = V2.index(w)
    V12 = list(V1) + [V2[j] for j in range(n2) if j != w2]
    row_map1 = list(range(n1))
    row_map2 = []
    nxt = n1
    for j in range(n2):
        if j == w2:
            row_map2.append(w1)
        else:
            row_map2.append(nxt)
            nxt += 1
    P_base = Sl.Partition(len(V12), M_full.sex[V12], M_full.year[V12],
                          depth=M_full.P0.depth, min_gap=M_full.P0.min_gap)
    idents = _partition_class_idents(P1, row_map1) + _partition_class_idents(P2, row_map2)
    P_glued = P_base.with_identified(idents) if idents else P_base
    if P_glued is None:
        return None, V12, row_map2
    # Preserve pinned orientations from both P1 and P2
    S_ = P_glued.S
    for P_src, rmap in ((P1, row_map1), (P2, row_map2)):
        q_src = P_src.quotient()
        if q_src.pinned.any():
            cls_s = q_src.cls.reshape(P_src.n, S_)
            for p_i in range(P_src.n):
                for s_i in range(S_):
                    if q_src.pinned[cls_s[p_i, s_i]]:
                        P_glued.orient(rmap[p_i] * S_ + s_i)
    return P_glued, V12, row_map2


def _glue_cut_vertex_pair(M_full, V1, h1, V2, h2, cut):
    """Exact cut-vertex factor between hypothesis `h1` (on `V1`) and `h2` (on `V2`) sharing
    articulation vertex `w = cut.u`."""
    w = cut.u
    n1, n2 = len(V1), len(V2)
    w2_in_2 = V2.index(w)
    mrel1 = _mapped_rel(M_full, h1)
    mrel2 = _mapped_rel(M_full, h2)
    base_ages = h1.ages + h2.ages

    masks2, _ = Se._mirror_info(h2.partition)
    images2, _ = Se._images(h2.partition, masks2, (w2_in_2,), Se.MAX_IMAGE_GROUPS)
    seen_ck = set()
    entries = []
    for P2_img in images2:
        P_glued, V12, row_map2 = _merge_at_vertex(M_full, h1.partition, V1, P2_img, V2, w)
        if P_glued is None:
            continue
        q = P_glued.quotient()
        nd = q.node_of_row
        ty = Sl.Typer(q)
        rel = ty.all_pairs(nd)
        ok = True
        dE = 0.0
        dX = 0.0
        cross_types = {}
        v1_set = set(range(n1))
        v2_map = {row_map2[j]: j for j in range(n2)}
        w1_seen = {}
        w2_seen = {}
        for (a, c), raw in rel.items():
            in1 = (a in v1_set) and (c in v1_set)
            in2 = (a in v2_map) and (c in v2_map)
            ba, bc = V12[a], V12[c]
            bkey = (ba, bc) if ba < bc else (bc, ba)
            raw_b = raw if ba < bc else _rev_raw(raw)
            m_new = M_full.mapped(raw_b)
            if m_new == _CX and bkey not in M_full.root_cx:
                ok = False
                break
            if in1:
                m_loc = M_full.mapped(raw)
                if m_loc != _UN:
                    w1_seen[(a, c)] = m_loc
            elif in2:
                j1, j2 = v2_map[a], v2_map[c]
                if j1 < j2:
                    m_loc = M_full.mapped(raw)
                    if m_loc != _UN:
                        w2_seen[(j1, j2)] = m_loc
                else:
                    m_loc = M_full.mapped(_rev_raw(raw))
                    if m_loc != _UN:
                        w2_seen[(j2, j1)] = m_loc
            else:
                if m_new != _UN:
                    dE += M_full.delta(bkey, m_new)
                    if M_full.ev is not None:
                        dX += M_full.extra(bkey, raw_b)
                    cross_types[bkey] = m_new
        if not ok or w1_seen != mrel1 or w2_seen != mrel2:
            continue
        ckey, masks_m, group_m, mult_m = Se._mirror_and_canon_mult(P_glued)
        if ckey in seen_ck:
            continue
        seen_ck.add(ckey)
        a_tot = _age_total_sub(M_full, q, rel, V12, len(masks_m), group_m, P_glued, ckey, mult_m)
        delta = dE + (a_tot - base_ages) + dX
        entries.append((delta, P_glued, cross_types))

    if not entries:
        return -np.inf, {}, {}
    log_phi = Se._lse1d([x[0] for x in entries])
    best = max(entries, key=lambda x: x[0])
    return log_phi, {'__cv__': log_phi}, {'__cv__': best}


def _glue_tree_assignment(M_full, plan, brs, assign, cut_codes, bfs_edges):
    """Glue a complete tree assignment (`assign[pid]` = hyp index, `cut_codes[ci]` = bridge code
    or '__cv__') along `bfs_edges` into one full-block `Partition` on `L2.blocks[b].reps`
    ordered 0..M_full.n-1. Returns `(P_full, log_score_parts)` or None if invalid."""
    root = bfs_edges[0][0] if bfs_edges else 0
    P_acc = brs[root].hypotheses[assign[root]].partition
    V_acc = list(plan.pieces[root].verts)

    for par, ch, ci in bfs_edges:
        cut = plan.cuts[ci]
        h_ch = brs[ch].hypotheses[assign[ch]]
        V_ch = list(plan.pieces[ch].verts)
        code_e = cut_codes[ci]
        if cut.kind == 'bridge':
            u_b, v_b = (cut.u, cut.v) if cut.p1 == par else (cut.v, cut.u)
            n_acc = len(V_acc)
            u_loc = V_acc.index(u_b)
            v_loc = n_acc + V_ch.index(v_b)
            P_union, V_new = _disjoint_union_partition(M_full, P_acc, V_acc, h_ch.partition, V_ch)
            if code_e == _UN:
                P_acc, V_acc = P_union, V_new
                continue
            code_uv = T.reverse(code_e) if u_b > v_b else code_e
            masks_u, _ = Se._mirror_info(P_union)
            images_u, _ = Se._images(P_union, masks_u, (u_loc, v_loc), Se.MAX_IMAGE_GROUPS)
            gens = P_union.generators(u_loc, v_loc, code_uv)
            best_cand = None
            seen_ek = set()
            for base in images_u:
                for v in gens:
                    P2 = base.with_identified(v)
                    if P2 is None:
                        continue
                    ek = Se._exact_key(P2)
                    if ek in seen_ek:
                        continue
                    seen_ek.add(ek)
                    q2 = P2.quotient()
                    nd2 = q2.node_of_row
                    ty2 = Sl.Typer(q2)
                    if M_full.mapped(ty2.relationship(int(nd2[u_loc]), int(nd2[v_loc]))) != code_uv:
                        continue
                    rel2 = ty2.all_pairs(nd2)
                    ok = True
                    dE = 0.0
                    for (a, c), raw in rel2.items():
                        if a < n_acc <= c:
                            ba, bc = V_new[a], V_new[c]
                            bkey = (ba, bc) if ba < bc else (bc, ba)
                            raw_b = raw if ba < bc else _rev_raw(raw)
                            m_new = M_full.mapped(raw_b)
                            if m_new == _CX and bkey not in M_full.root_cx:
                                ok = False
                                break
                            if m_new != _UN:
                                dE += M_full.delta(bkey, m_new)
                    if not ok:
                        continue
                    _, masks2, group2, mult2 = Se._mirror_and_canon_mult(P2)
                    a_tot = _age_total_sub(M_full, q2, rel2, V_new, len(masks2), group2, P2,
                                           mult=mult2)
                    sc = dE + a_tot
                    if best_cand is None or sc > best_cand[0]:
                        best_cand = (sc, P2)
            if best_cand is None:
                return None
            P_acc, V_acc = best_cand[1], V_new
        else:
            w = cut.u
            n_acc = len(V_acc)
            w2_in_ch = V_ch.index(w)
            masks_ch, _ = Se._mirror_info(h_ch.partition)
            images_ch, _ = Se._images(h_ch.partition, masks_ch, (w2_in_ch,), Se.MAX_IMAGE_GROUPS)
            best_cand = None
            for P_img in images_ch:
                P_glued, V_new, _ = _merge_at_vertex(M_full, P_acc, V_acc, P_img, V_ch, w)
                if P_glued is None:
                    continue
                q = P_glued.quotient()
                nd = q.node_of_row
                ty = Sl.Typer(q)
                rel = ty.all_pairs(nd)
                ok = True
                dE = 0.0
                for (a, c), raw in rel.items():
                    if (a < n_acc and c >= n_acc):
                        ba, bc = V_new[a], V_new[c]
                        bkey = (ba, bc) if ba < bc else (bc, ba)
                        raw_b = raw if ba < bc else _rev_raw(raw)
                        m_new = M_full.mapped(raw_b)
                        if m_new == _CX and bkey not in M_full.root_cx:
                            ok = False
                            break
                        if m_new != _UN:
                            dE += M_full.delta(bkey, m_new)
                if not ok:
                    continue
                _, masks_m, group_m, mult_m = Se._mirror_and_canon_mult(P_glued)
                a_tot = _age_total_sub(M_full, q, rel, V_new, len(masks_m), group_m, P_glued,
                                       mult=mult_m)
                sc = dE + a_tot
                if best_cand is None or sc > best_cand[0]:
                    best_cand = (sc, P_glued, V_new)
            if best_cand is None:
                return None
            P_acc, V_acc = best_cand[1], best_cand[2]

    # Permute P_acc into canonical block order 0..M_full.n-1
    pos_in_acc = {v: i for i, v in enumerate(V_acc)}
    perm = [pos_in_acc[v] for v in range(M_full.n)]
    P_full = _restrict_partition(M_full, P_acc, perm, list(range(M_full.n)))

    # Compute exact full-block score parts on P_full
    q = P_full.quotient()
    nd = q.node_of_row
    ty = Sl.Typer(q)
    rel = ty.all_pairs(nd)
    E0 = sum(M_full.delta(k, M_full.mapped(c)) for k, c in M_full.skeleton_rel().items())
    E = sum(M_full.delta(k, M_full.mapped(c)) for k, c in rel.items()) - E0
    G = sum(brs[p].hypotheses[assign[p]].structure for p in range(len(plan.pieces)))
    n_gen = sum(brs[p].hypotheses[assign[p]].generators for p in range(len(plan.pieces)))
    for ci, cut in enumerate(plan.cuts):
        if cut.kind == 'bridge' and cut_codes[ci] != _UN:
            key_e = (cut.u, cut.v) if cut.u < cut.v else (cut.v, cut.u)
            t_e = M_full.unc_index.get(key_e)
            if t_e is not None:
                G += M_full.gen_prior(t_e, cut_codes[ci])
                n_gen += 1
    ckey, masks, group, mult = Se._mirror_and_canon_mult(P_full)
    A_val = _age_total_sub(M_full, q, rel, list(range(M_full.n)), len(masks), group,
                           P_full, ckey, mult)
    X_val = 0.0
    if M_full.ev is not None:
        X_val = sum(M_full.extra(k, c) for k, c in rel.items())
    types = {k: M_full.mapped(c) for k, c in rel.items() if M_full.mapped(c) != _UN}
    return {
        'partition': P_full, 'ckey': ckey, 'rel': rel, 'types': types,
        'E': float(E), 'G': float(G), 'A': float(A_val), 'X': float(X_val),
        'n_gen': int(n_gen), 'log_score': float(E + G + A_val + X_val),
    }


def solve_block_cut(L2, res, b, plan, *, rows=None, depth=Sl.DEFAULT_DEPTH,
                    min_gap=Sl.DEFAULT_MIN_GAP, multiway=None, max_piece_hyps=32,
                    max_joint_hyps=32, **search_kw):
    """Solve block `b` using its Tarjan `BlockCutPlan` (all pieces within budget): solve each
    biconnected piece independently, evaluate exact cross-bridge / cut-vertex factors
    (including induced cross-bridge absent-pair penalties and joint ages), run exact 2-pass
    tree belief propagation for marginals, and glue the top joint pedigrees into a full-block
    `search.BlockResult`.

    Mate terms (`multiway['mates']`) score each piece's own hypotheses, as in a window: in
    the tree belief propagation (the pair marginals `pair_post`), a listed or listable pair
    whose two people fall in different pieces gets no mate term (the cross-cut factors are
    pairwise, multi-way and ages only).  Two mates related to a common person by different
    routes (the grandparent couple of a sampled grandchild) are split by that person when it
    is a cut vertex, so their co-parent link is not credited there.  The glued full-block
    pedigrees (`hypotheses`, their weights) are scored with the full model: the per-pair
    terms, the block's set-level multi-way terms (side, overlap, sibship) and its mate terms,
    as a block searched whole (`multiway.rescore_block`)."""
    t0 = time.perf_counter()
    if rows is None:
        rows = Se._block_rows(L2, res).get(b, [])
    rows = list(rows)
    W = _Windows(L2, b, depth, min_gap)
    rep = L2.rep
    pd = res.data
    row_uv = {}
    for r in rows:
        a = W.loc[int(rep[pd.row1[r]])]
        c = W.loc[int(rep[pd.row2[r]])]
        if a != c:
            row_uv[int(r)] = (a, c)

    # 1. Solve each piece independently (use a wider piece_delta so secondary piece
    #    orientations that win after cross-bridge / cut-vertex absent-pair penalties are not
    #    prematurely pruned before tree BP recombination)
    brs = []
    skw = {k: v for k, v in search_kw.items() if not k.startswith('_')}
    delta_keep = float(skw.get('delta', Se.DEFAULT_DELTA))
    cv_deg = [0] * len(plan.pieces)
    for cut in plan.cuts:
        if cut.kind == 'cut_vertex':
            cv_deg[cut.p1] += 1
            cv_deg[cut.p2] += 1
    for p in plan.pieces:
        vset = set(p.verts)
        inside = [r for r in rows if r in row_uv and row_uv[r][0] in vset
                  and row_uv[r][1] in vset]
        wid = W.add(p.verts, p.uncertain)
        W.rows.append(inside)
        piece_delta = (delta_keep if math.isinf(delta_keep)
                       else max(delta_keep, math.log(1e6) + 8.0 * cv_deg[p.pid]))
        skw_piece = dict(skw, delta=piece_delta)
        if multiway is None:
            br_p = Se.search_block(W, res, wid, rows=inside, depth=depth, min_gap=min_gap,
                                   **skw_piece)
        else:
            from . import multiway as MW
            mw_delta = max(float(multiway['delta']), piece_delta)
            br_p = MW.layer3_block(W, res, wid, inside, multiway['mw'],
                                   mode=multiway['mode'], delta=mw_delta,
                                   search_delta=multiway['search_delta'],
                                   weights=multiway['weights'], mates=multiway.get('mates'),
                                   depth=depth, min_gap=min_gap,
                                   **{k: v for k, v in skw.items() if k != 'delta'})
        brs.append(br_p)

    # 2. Build full-block scoring model for exact cross-cut factors
    ev_full = None
    mw_weights = None
    if multiway is not None and multiway.get('mw') is not None:
        ev_full = multiway['mw'].block(L2, b)
        mw_weights = multiway.get('weights')
    M_full = Se._Model(L2, res, b, rows,
                       temperature=skw.get('temperature', 1.0),
                       eps_cand=skw.get('eps_cand', Se.DEFAULT_EPS_CAND),
                       cand_floor=skw.get('cand_floor', Se.CAND_FLOOR),
                       depth=depth, min_gap=min_gap,
                       birth_year_sd=skw.get('birth_year_sd'),
                       evidence=ev_full, weights=mw_weights)
    M_full.root_cx = {k for k, c in M_full.skeleton_rel().items() if c == _CX}

    # 3. Compute exact pairwise log-factor matrices across each tree cut
    K = len(plan.pieces)
    hyps_kept = [br.hypotheses[:max_piece_hyps] for br in brs]
    unary = [np.array([h.log_score for h in hs], dtype=float) for hs in hyps_kept]

    cut_factors = []        # per cut ci: (log_phi (K1, K2), log_psi_mat, best_mat)
    adj = [[] for _ in range(K)]
    for ci, cut in enumerate(plan.cuts):
        p1, p2 = cut.p1, cut.p2
        adj[p1].append((p2, ci))
        adj[p2].append((p1, ci))
        V1, V2 = list(plan.pieces[p1].verts), list(plan.pieces[p2].verts)
        H1, H2 = hyps_kept[p1], hyps_kept[p2]
        mat = np.full((len(H1), len(H2)), -np.inf, dtype=float)
        psi_mat = [[None] * len(H2) for _ in range(len(H1))]
        best_mat = [[None] * len(H2) for _ in range(len(H1))]
        for i1, h1 in enumerate(H1):
            for i2, h2 in enumerate(H2):
                if cut.kind == 'bridge':
                    lp, lpsi, bbc = _glue_bridge_pair(M_full, V1, h1, V2, h2, cut)
                else:
                    lp, lpsi, bbc = _glue_cut_vertex_pair(M_full, V1, h1, V2, h2, cut)
                mat[i1, i2] = lp
                psi_mat[i1][i2] = lpsi
                best_mat[i1][i2] = bbc
        cut_factors.append((mat, psi_mat, best_mat))

    # 4. Exact 2-pass Tree Belief Propagation (sum-product for marginals + max-product for MAP)
    parent = [-1] * K
    parent_cut = [-1] * K
    order_bfs = [0]
    bfs_edges = []
    seen_v = {0}
    idx = 0
    while idx < len(order_bfs):
        u = order_bfs[idx]
        idx += 1
        for v, ci in adj[u]:
            if v not in seen_v:
                seen_v.add(v)
                parent[v] = u
                parent_cut[v] = ci
                order_bfs.append(v)
                bfs_edges.append((u, v, ci))

    def _edge_mat(ci, src, dst):
        mat = cut_factors[ci][0]
        return mat if plan.cuts[ci].p1 == src else mat.T

    # Sum-product messages: msg[(src, dst)] is vector of length len(hyps_kept[dst])
    msg = {}
    for u in reversed(order_bfs[1:]):
        p = parent[u]
        ci = parent_cut[u]
        acc = unary[u].copy()
        for v, _ in adj[u]:
            if v != p:
                acc = acc + msg[(v, u)]
        mat = _edge_mat(ci, u, p)              # (len(u), len(p))
        # m_{u->p}[j] = logsumexp_i (acc[i] + mat[i, j])
        tot = acc[:, None] + mat
        m_out = np.full(mat.shape[1], -np.inf, dtype=float)
        for j in range(mat.shape[1]):
            col_j = tot[:, j]
            if np.isfinite(col_j).any():
                m_out[j] = Se._lse1d(col_j)
        msg[(u, p)] = m_out

    for u in order_bfs:
        p = parent[u]
        for v, ci in adj[u]:
            if v == p:
                continue
            acc = unary[u].copy()
            for w_, _ in adj[u]:
                if w_ != v:
                    acc = acc + msg[(w_, u)]
            mat = _edge_mat(ci, u, v)
            tot = acc[:, None] + mat
            m_out = np.full(mat.shape[1], -np.inf, dtype=float)
            for j in range(mat.shape[1]):
                col_j = tot[:, j]
                if np.isfinite(col_j).any():
                    m_out[j] = Se._lse1d(col_j)
            msg[(u, v)] = m_out

    # Node beliefs
    node_bel = []
    for u in range(K):
        lb = unary[u].copy()
        for v, _ in adj[u]:
            lb = lb + msg[(v, u)]
        if np.isfinite(lb).any():
            b_u = np.exp(lb - Se._lse1d(lb))
        else:
            b_u = np.exp(unary[u] - Se._lse1d(unary[u]))
        node_bel.append(b_u)

    # Edge beliefs
    edge_bel = []
    for ci, cut in enumerate(plan.cuts):
        p1, p2 = cut.p1, cut.p2
        lb1 = unary[p1].copy()
        for v, _ in adj[p1]:
            if v != p2:
                lb1 = lb1 + msg[(v, p1)]
        lb2 = unary[p2].copy()
        for v, _ in adj[p2]:
            if v != p1:
                lb2 = lb2 + msg[(v, p2)]
        joint = lb1[:, None] + lb2[None, :] + cut_factors[ci][0]
        if np.isfinite(joint).any():
            jb = np.exp(joint - Se._lse1d(joint))
        else:
            jb = np.outer(node_bel[p1], node_bel[p2])
        edge_bel.append(jb)

    # 5. Recombine exact tree-BP pair marginals for all listed pairs in M_full.rows_of
    K_codes = len(M_full.codes)
    acc_post = {key: np.zeros(K_codes, dtype=float) for key in M_full.rows_of}
    filled = set()

    # 5a. Within-piece pairs
    for pid, p in enumerate(plan.pieces):
        V = p.verts
        v_to_loc = {v: i for i, v in enumerate(V)}
        H = hyps_kept[pid]
        bel = node_bel[pid]
        for key in M_full.rows_of:
            if key in filled:
                continue
            if key[0] in v_to_loc and key[1] in v_to_loc:
                la, lc = v_to_loc[key[0]], v_to_loc[key[1]]
                for hi, h in enumerate(H):
                    w_h = float(bel[hi])
                    if w_h == 0.0:
                        continue
                    m_c = h.types.get((la, lc), _UN)
                    if m_c in (_UN, _CX):
                        acc_post[key][M_full.dist_idx] += w_h * M_full.Dpost[key]
                    else:
                        acc_post[key][M_full.col[m_c]] += w_h
                filled.add(key)

    # 5b. Bridge pairs and cross-cut listed pairs
    for ci, cut in enumerate(plan.cuts):
        jb = edge_bel[ci]
        mat, psi_mat, best_mat = cut_factors[ci]
        p1, p2 = cut.p1, cut.p2
        if cut.kind == 'bridge':
            key_e = (cut.u, cut.v) if cut.u < cut.v else (cut.v, cut.u)
            if key_e in acc_post and key_e not in filled:
                for i1 in range(jb.shape[0]):
                    for i2 in range(jb.shape[1]):
                        wij = float(jb[i1, i2])
                        if wij == 0.0:
                            continue
                        lphi = mat[i1, i2]
                        lpsi = psi_mat[i1][i2]
                        for c, lv in lpsi.items():
                            pc = wij * math.exp(lv - lphi) if np.isfinite(lphi) else 0.0
                            if c in (_UN, _CX):
                                acc_post[key_e][M_full.dist_idx] += pc * M_full.Dpost[key_e]
                            else:
                                acc_post[key_e][M_full.col[c]] += pc
                filled.add(key_e)
        # Any other listed cross-cut pair touching p1 and p2
        v1_set, v2_set = set(plan.pieces[p1].verts), set(plan.pieces[p2].verts)
        cross_keys = [k for k in M_full.rows_of if k not in filled and
                      ((k[0] in v1_set and k[1] in v2_set) or
                       (k[1] in v1_set and k[0] in v2_set))]
        if cross_keys:
            for i1 in range(jb.shape[0]):
                for i2 in range(jb.shape[1]):
                    wij = float(jb[i1, i2])
                    if wij == 0.0:
                        continue
                    lphi = mat[i1, i2]
                    lpsi = psi_mat[i1][i2]
                    bbc = best_mat[i1][i2]
                    for c, lv in lpsi.items():
                        pc = wij * math.exp(lv - lphi) if np.isfinite(lphi) else 0.0
                        ct = bbc[c][2]
                        for k in cross_keys:
                            m_c = ct.get(k, _UN)
                            if m_c in (_UN, _CX):
                                acc_post[k][M_full.dist_idx] += pc * M_full.Dpost[k]
                            else:
                                acc_post[k][M_full.col[m_c]] += pc
            filled.update(cross_keys)

    # 5c. Any remaining distant cross-component listed pairs (not adjacent across one cut)
    for k in M_full.rows_of:
        if k not in filled:
            acc_post[k][M_full.dist_idx] += M_full.Dpost[k]
            filled.add(k)

    # 6. Max-product BP + top-K tree assignments -> glue into full-block Partitions
    # Compute exact max-product upward messages to extract top assignments.
    max_msg = {}
    for u in reversed(order_bfs[1:]):
        p = parent[u]
        ci = parent_cut[u]
        acc = unary[u].copy()
        for v, _ in adj[u]:
            if v != p:
                acc = acc + max_msg[(v, u)]
        mat = _edge_mat(ci, u, p)
        tot = acc[:, None] + mat
        max_msg[(u, p)] = tot.max(axis=0)

    # Best-first search over tree assignments (using node beliefs as exact guide for small K)
    # Generate top candidate tree assignments via beam over BFS order.
    beam_cap = max(int(max_joint_hyps) * 2, 32)
    beam = [(float(unary[0][i0] + sum(max_msg[(v, 0)][i0] for v, _ in adj[0])),
             {0: i0}, {}) for i0 in range(len(hyps_kept[0]))]
    beam.sort(key=lambda x: -x[0])
    beam = beam[:beam_cap]
    for par, ch, ci in bfs_edges:
        cut = plan.cuts[ci]
        mat, psi_mat, best_mat = cut_factors[ci]
        nxt_beam = []
        for _, asg, ccodes in beam:
            ip = asg[par]
            for ic in range(len(hyps_kept[ch])):
                i1, i2 = (ip, ic) if cut.p1 == par else (ic, ip)
                if not np.isfinite(mat[i1, i2]):
                    continue
                bbc = best_mat[i1][i2]
                # Consider top bridge codes for this (i1, i2)
                for code_c, (d_c, _, _) in sorted(bbc.items(), key=lambda kv: -kv[1][0])[:4]:
                    new_asg = dict(asg)
                    new_asg[ch] = ic
                    new_cc = dict(ccodes)
                    new_cc[ci] = code_c
                    # Exact partial score + exact max-product future bound on remaining subtrees
                    sc = sum(unary[u][idx_u] for u, idx_u in new_asg.items())
                    for ci2, cc2 in new_cc.items():
                        c2 = plan.cuts[ci2]
                        j1, j2 = new_asg[c2.p1], new_asg[c2.p2]
                        sc += cut_factors[ci2][2][j1][j2][cc2][0]
                    for u_vis in new_asg:
                        for v_nb, _ in adj[u_vis]:
                            if v_nb not in new_asg:
                                sc += float(max_msg[(v_nb, u_vis)][new_asg[u_vis]])
                    nxt_beam.append((sc, new_asg, new_cc))
        if not nxt_beam:
            break
        nxt_beam.sort(key=lambda x: -x[0])
        beam = nxt_beam[:beam_cap]

    # Glue top distinct tree assignments into genuine full-block Hypotheses
    glued = []
    seen_full_ck = set()
    for _, asg, ccodes in beam:
        if len(asg) < K:
            continue
        res_g = _glue_tree_assignment(M_full, plan, brs, asg, ccodes, bfs_edges)
        if res_g is None or res_g['ckey'] in seen_full_ck:
            continue
        seen_full_ck.add(res_g['ckey'])
        glued.append(res_g)
        if len(glued) >= max_joint_hyps:
            break

    if not glued:
        # Fallback: skeleton hypothesis (never fails)
        q0 = M_full.P0.quotient()
        rel0 = M_full.skeleton_rel()
        ckey0, masks0, group0, mult0 = Se._mirror_and_canon_mult(M_full.P0)
        a0 = _age_total_sub(M_full, q0, rel0, list(range(M_full.n)), len(masks0), group0,
                            M_full.P0, ckey0, mult0)
        glued = [{'partition': M_full.P0, 'ckey': ckey0, 'rel': rel0,
                  'types': {k: M_full.mapped(c) for k, c in rel0.items()
                            if M_full.mapped(c) != _UN},
                  'E': 0.0, 'G': 0.0, 'A': float(a0), 'X': 0.0, 'n_gen': 0,
                  'log_score': float(a0)}]

    # The glued scores so far are E + G + A + the per-pair phase terms (hapseq, in X).  Add
    # the set-level multi-way terms (side, overlap, sibship) and the mate terms of the whole
    # block, as `multiway.rescore_block` scores a block searched whole: the pieces' own
    # set-level and mate terms do not carry over to the glued pedigree.
    mates_ev = multiway.get('mates') if multiway is not None else None
    if ev_full is not None or mates_ev is not None:
        from . import multiway as MW
        w_mw = mw_weights or {}
        sts = [MW.Structure(g['partition'], rel=g['rel']) for g in glued]
        if ev_full is not None:
            ev_full.prepare(sts)
        for g, st in zip(glued, sts):
            tv = dict(ev_full.terms(g['partition'], st)[0]) if ev_full is not None else {}
            if mates_ev is not None:
                tv['mates'] = mates_ev.term(g['partition'], M_full.reps)[0]
            x = sum(w_mw.get(k, 1.0) * v for k, v in tv.items() if k != 'hapseq')
            g['multiway'] = tv
            g['log_score_pairwise'] = g['log_score'] - g['X']
            g['X'] += x
            g['log_score'] += x

    # Keep hypotheses within delta of best glued score and normalize
    scores = [g['log_score'] for g in glued]
    best_sc = max(scores)
    # with the multi-way terms, keep what a block searched whole keeps (`delta` of
    # `multiway.layer3_block`); else the search's delta
    trim = float(multiway['delta']) if multiway is not None and 'delta' in multiway \
        else delta_keep
    kept_idx = sorted([i for i, x in enumerate(scores) if x >= best_sc - trim],
                      key=lambda i: -scores[i])
    lse_kept = Se._lse1d([scores[i] for i in kept_idx])
    hyps_out = []
    for i in kept_idx:
        g = glued[i]
        p_h = math.exp(g['log_score'] - lse_kept)
        h = Se.Hypothesis(partition=g['partition'], log_score=g['log_score'], p=p_h,
                          evidence=g['E'], structure=g['G'], ages=g['A'],
                          generators=g['n_gen'], types=g['types'],
                          pair_terms=M_full.pair_terms(g['rel']),
                          extra=g['X'], ids=M_full.ids)
        h._rel = g['rel']
        if 'multiway' in g:
            h.multiway = g['multiway']
            h.log_score_pairwise = g['log_score_pairwise']
        hyps_out.append(h)

    residual = 1.0 - float(np.prod([1.0 - min(max(br.residual, 0.0), 1.0) for br in brs]))
    approximate = any(br.approximate for br in brs)

    # Assemble pair_post from exact tree-BP marginals (blended with residual as _block_result)
    kept_post, pair_post = {}, {}
    for key, rs in M_full.rows_of.items():
        s_acc = acc_post[key].sum()
        kp_base = acc_post[key] / s_acc if s_acc > 0 else acc_post[key]
        for r in rs:
            kp = kp_base if M_full.first_lower[r] else kp_base[M_full.rev_idx]
            kept_post[r] = kp
            pair_post[r] = (1.0 - residual) * kp + residual * M_full.res.post[r]

    unl = {}
    for h in hyps_out:
        for k, m_c in h.types.items():
            if k not in M_full.rows_of:
                d = unl.setdefault(k, {})
                d[m_c] = d.get(m_c, 0.0) + h.p

    hit_mw = any(bool(br.stats.get('hit_max_work', False)) for br in brs)
    hit_me = any(bool(br.stats.get('hit_max_expand', False)) for br in brs)
    hit_tl = any(bool(br.stats.get('hit_time_limit', False)) for br in brs)
    pruned_b = int(sum(br.stats.get('pruned_beam', 0) for br in brs))
    img_cut = any(bool(br.stats.get('image_cut', False)) for br in brs)
    if hit_mw:
        stop_reason = 'max_work'
    elif hit_me:
        stop_reason = 'max_expand'
    elif hit_tl:
        stop_reason = 'time_limit'
    elif pruned_b > 0:
        stop_reason = 'beam'
    elif img_cut:
        stop_reason = 'image_cut'
    elif approximate:
        stop_reason = 'fallback'
    else:
        stop_reason = 'exact'
    stats = {
        'n_people': M_full.n,
        'n_uncertain': len(M_full.unc),
        'expanded': int(sum(br.stats.get('expanded', 0) for br in brs)),
        'applied': int(sum(br.stats.get('applied', 0) for br in brs)),
        'generated': int(sum(br.stats.get('generated', 0) for br in brs)),
        'n_age_misses': int(sum(br.stats.get('n_age_misses', 0) for br in brs)),
        'work': int(sum(br.stats.get('work', 0) for br in brs)),
        'deduplicated': int(sum(br.stats.get('deduplicated', 0) for br in brs)),
        'complete': int(sum(br.stats.get('complete', 0) for br in brs)),
        'kept': len(hyps_out),
        'pruned_beam': pruned_b,
        'hit_max_expand': hit_me,
        'hit_max_work': hit_mw,
        'hit_time_limit': hit_tl,
        'stop_reason': stop_reason,
        'seconds': time.perf_counter() - t0,
        'block_cut': True,
        'n_pieces': K,
        'n_bridges_split': plan.n_bridges_split,
        'n_cut_vertices_split': plan.n_cut_vertices_split,
    }
    br_out = Se.BlockResult(block=M_full.block, reps=M_full.reps, hypotheses=hyps_out,
                            residual=residual, approximate=approximate, pair_post=pair_post,
                            unlisted=unl, stats=stats, pair_post_kept=kept_post,
                            ids=M_full.ids)
    br_out._model = M_full
    return br_out


# ---- running searches (optionally in parallel) ---------------------------------------------

_JOBS = {}


def _run(job):
    kind, key = job
    if kind == 'block_cut':
        L2x, res, b, rows, plan, kw = _JOBS[key]
        skw = {k: v for k, v in kw.items() if not k.startswith('_')}
        br = solve_block_cut(L2x, res, b, plan, rows=rows,
                             multiway=kw.get('_multiway'), **skw)
        br.__dict__.pop('_model', None)     # holds L2, res and caches; never pickled back
        if kw.get('_drop_partitions'):
            for h in br.hypotheses:
                h.partition = None
        else:
            for h in br.hypotheses:
                if h.partition is not None:
                    h.partition = h.partition.canonical()
        return key, br
    L2x, res, b, rows, kw = _JOBS[key]
    skw = {k: v for k, v in kw.items() if not k.startswith('_')}
    mws = kw.get('_multiway')
    if mws is None:
        br = Se.search_block(L2x, res, b, rows=rows, **skw)
        br.__dict__.pop('_model', None)
    else:
        from . import multiway as MW
        br = MW.layer3_block(L2x, res, b, rows, mws['mw'], mode=mws['mode'],
                             delta=mws['delta'], search_delta=mws['search_delta'],
                             weights=mws['weights'], mates=mws.get('mates'), **skw)
    if kind == 'window':
        return key, {'pair_post': br.pair_post, 'seconds': br.stats['seconds'],
                     'expanded': int(br.stats.get('expanded', 0)),
                     'work': int(br.stats.get('work', 0)),
                     'n_age_misses': int(br.stats.get('n_age_misses', 0)),
                     'approximate': bool(br.approximate), 'residual': float(br.residual),
                     'hit_max_expand': bool(br.stats.get('hit_max_expand', False)),
                     'hit_max_work': bool(br.stats.get('hit_max_work', False)),
                     'hit_time_limit': bool(br.stats.get('hit_time_limit', False)),
                     'stop_reason': str(br.stats.get('stop_reason', 'exact')),
                     'people': int(br.stats['n_people']),
                     'uncertain': int(br.stats['n_uncertain']),
                     'reps': np.asarray(br.reps, dtype=np.int64),
                     'coparents': _coparent_marginals(br)}
    for h in br.hypotheses:
        if kw.get('_drop_partitions'):
            h.partition = None
        elif h.partition is not None:
            h.partition = h.partition.canonical()
    return key, br


def _coparent_marginals(br):
    """{(a, b): (p, p_latent)} over the kept pedigrees of a block result, for every pair of its
    people (rows of layer 2, a < b) that some kept pedigree makes co-parents: p the weight of the
    pedigrees in which a and b are the mother and the father of one class (sampled or latent),
    p_latent of those in which they are the parents of a latent class.  Weights normalized over
    the kept pedigrees (the residual is not described)."""
    reps = np.asarray(br.reps, dtype=np.int64)
    tot = sum(h.p for h in br.hypotheses)
    acc = {}
    if tot <= 0:
        return acc
    for h in br.hypotheses:
        if h.partition is None:
            raise ValueError('a window result has no partitions')
        q = h.partition.quotient()
        m, f, row = q.mother, q.father, q.row
        k = np.flatnonzero((m >= 0) & (f >= 0))
        a, b = row[m[k]], row[f[k]]
        ok = (a >= 0) & (b >= 0)
        anyp, latp = set(), set()
        for x, y, lat in zip(a[ok].tolist(), b[ok].tolist(), (row[k[ok]] < 0).tolist()):
            x, y = int(reps[x]), int(reps[y])
            key = (min(x, y), max(x, y))
            anyp.add(key)
            if lat:
                latp.add(key)
        w = h.p / tot
        for key in anyp:
            v = acc.get(key, (0.0, 0.0))
            acc[key] = (v[0] + w, v[1] + (w if key in latp else 0.0))
    return acc


def _combine_coparents(wins):
    """Combine the windows' co-parent marginals per pair of people (module notes, 'Co-parents
    from the windows').  `wins` is a list of dicts {'reps', 'coparents', 'seeds' (set of rows),
    'seed_pairs' (set of (a, b)), 'round', 'residual'}.  Returns ({(a, b): {'p', 'p_latent',
    'n_windows', 'p_min', 'p_max'}}, summary dict)."""
    pairs = set()
    for w in wins:
        pairs.update(w['coparents'])
    if not pairs:
        return {}, {'n_pairs': 0, 'n_pairs_multi': 0}
    people = {x for pr in pairs for x in pr}
    win_of = {}
    for i, w in enumerate(wins):
        for x in w['reps'].tolist():
            if x in people:
                win_of.setdefault(int(x), []).append(i)
    out = {}
    spreads = []
    for a, b in sorted(pairs):
        hold = sorted(set(win_of.get(a, ())) & set(win_of.get(b, ())))
        best, ps = None, []
        for i in hold:
            w = wins[i]
            v = w['coparents'].get((a, b), (0.0, 0.0))
            ps.append(v[0])
            touch = sum(1 for s in w['seed_pairs'] if a in s or b in s)
            rank = (w['round'], (a, b) in w['seed_pairs'], (a in w['seeds']) + (b in w['seeds']),
                    touch, -w['residual'], -i)
            if best is None or rank > best[0]:
                best = (rank, v)
        out[(a, b)] = {'p': float(best[1][0]), 'p_latent': float(best[1][1]),
                       'n_windows': len(hold), 'p_min': float(min(ps)), 'p_max': float(max(ps))}
        if len(hold) > 1:
            spreads.append(max(ps) - min(ps))
    sp = np.array(spreads)
    summ = {'n_pairs': len(out), 'n_pairs_multi': int(sp.size),
            'spread_mean': float(sp.mean()) if sp.size else 0.0,
            'spread_max': float(sp.max()) if sp.size else 0.0,
            'n_spread_over_0.5': int((sp > 0.5).sum()),
            'n_pairs_p_over_0.5': int(sum(v['p'] > 0.5 for v in out.values())),
            'n_pairs_latent_over_0.5': int(sum(v['p_latent'] > 0.5 for v in out.values()))}
    return out, summ


def _run_batch(batch):
    return [_run(j) for j in batch]


def _run_all(jobs, procs):
    if procs <= 1 or len(jobs) <= 1:
        return [_run(j) for j in jobs]
    n_jobs = len(jobs)
    # Two-tier IPC chunking: chunksize=1 for the top ~5% largest jobs (longest-first load
    # balance), batched chunks (up to 64) for the remaining bulk small jobs.
    # ProcessPoolExecutor (fork) preserves COW sharing of `_JOBS` while failing fast with
    # BrokenProcessPool if any worker dies unexpectedly (e.g. kernel OOM SIGKILL).
    head_n = max(procs * 4, (n_jobs + 19) // 20)
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=procs, mp_context=ctx) as ex:
        if n_jobs <= head_n + procs:
            futs = [ex.submit(_run, j) for j in jobs]
            return [f.result() for f in futs]
        head = jobs[:head_n]
        tail = jobs[head_n:]
        bulk_chunk = min(64, max(1, len(tail) // (procs * 4)))
        head_futs = [ex.submit(_run, j) for j in head]
        tail_futs = [ex.submit(_run_batch, tail[i:i + bulk_chunk])
                     for i in range(0, len(tail), bulk_chunk)]
        out = [f.result() for f in head_futs]
        for f in tail_futs:
            out.extend(f.result())
        return out


# ---- the driver ----------------------------------------------------------------------------

def _within(L2, b, max_people, max_uncertain):
    blk = L2.blocks[b]
    return blk.reps.size <= max_people and blk.uncertain.size <= max_uncertain


def _cousin_level(res, post, rows, eps_cousin):
    """Rows whose posterior puts less than eps_cousin on every type of degree 0 to 2."""
    deg = T.degree_array(res.codes)
    close = (deg >= 0) & (deg <= 2)
    rows = np.asarray(rows, dtype=np.int64)
    if not rows.size:
        return rows
    return rows[post[rows][:, close].max(axis=1) < eps_cousin]


def _input_block(L2, reps):
    """The block of the input layer 2 that holds the people `reps` of a piece."""
    b = np.unique(L2.block_of[np.asarray(reps, dtype=np.int64)])
    if b.size != 1 or b[0] < 0:
        raise RuntimeError('a piece of layer 3 spans blocks %s of the input layer 2'
                           % b.tolist())
    return int(b[0])


def _individuals(L2):
    return {'iid': np.arange(L2.n).astype(str),
            'sex': S.sex_int8_to_names(np.asarray(L2._sex, dtype=np.int8)),
            'birth_year': np.asarray(L2._year, float)}


def infer_pedigrees_dense(L2, res, *, max_people=DEFAULT_MAX_PEOPLE,
                          max_uncertain=DEFAULT_MAX_UNCERTAIN,
                          window_people=DEFAULT_WINDOW_PEOPLE, cousin_fallback=True,
                          eps_cousin=DEFAULT_EPS_COUSIN, fallback_evidence='flat',
                          block_cut=True, bridge_deg1_max=Sk.DEFAULT_BRIDGE_DEG1_MAX,
                          rounds=1, individuals=None, blocks=None, multiway=None, density=True,
                          block_time_limit=DEFAULT_BLOCK_TIME_LIMIT,
                          window_time_limit=DEFAULT_WINDOW_TIME_LIMIT,
                          block_max_expand=DEFAULT_BLOCK_MAX_EXPAND,
                          window_max_expand=DEFAULT_WINDOW_MAX_EXPAND,
                          block_max_work=DEFAULT_BLOCK_MAX_WORK,
                          window_max_work=DEFAULT_WINDOW_MAX_WORK, procs=1,
                          keep_partitions=True, verbose=False, depth=Sl.DEFAULT_DEPTH,
                          min_gap=Sl.DEFAULT_MIN_GAP, **search_kw):
    """Layer 3 over every block of layer 2, with the blocks over budget split, windowed and
    decimated (module notes).

    L2, res          `skeleton.Layer2` and the `pairs.PairResult` it was built from
    max_people, max_uncertain   the budget of an exact search (default 16 people, 40
                     uncertain pairs)
    window_people    people per window (default 8)
    cousin_fallback  take cousin-level pairs out of blocks over budget (default True);
                     eps_cousin  their largest posterior on a type of degree 0 to 2
    fallback_evidence  'flat' (default): in the pieces and windows, a cousin-level pair's
                     likelihood is flat (it neither rewards nor penalizes any pedigree);
                     'keep': its layer-1 likelihood is scored as usual
    rounds           1 (default): no decimation; r > 1: r - 1 rounds of decimation
    individuals      the individuals table L2 was built from (only for rounds > 1; default
                     rebuilt from L2's sex and birth years)
    blocks           block ids of L2 to process (default every block with an uncertain pair
                     or a listed pair inside it)
    multiway         None (default): each exact search and window is `search.search_block`
                     with `search_kw`.  A dict {'mw', 'mode', 'delta', 'search_delta',
                     'weights'}: each runs `multiway.layer3_block` with these settings (how
                     `multiway.infer_pedigrees`, the default layer 3, calls this driver)
    density          compute the cohort's density measures from layer 1 and layer 2
                     (`density.density`; the headline, R3 first, in `DenseLayer3.density` and
                     printed with `verbose`; default True)
    block_time_limit, window_time_limit   wall-clock limits in seconds per exact search and
                     per window (safety net when `block_max_expand` / `window_max_expand` bind)
    block_max_expand, window_max_expand   deterministic state-expansion caps per exact search
                     and per window (`None`: no expansion limit; passing `max_expand` in
                     `search_kw` overrides `block_max_expand`)
    block_max_work, window_max_work   deterministic work-unit (`generated + n_age_misses`) caps
                     per exact search and per window (`None`: no work limit; passing `max_work`
                     in `search_kw` overrides `block_max_work`)
    procs            processes (fork) for the searches
    keep_partitions  keep the pedigrees' partitions in the block results (memory)
    search_kw        passed to `search.search_block` (delta, beam, eps_cand, temperature,
                     max_expand, birth_year_sd)
    Returns `DenseLayer3`.
    """
    t_all = time.perf_counter()
    dens = None
    if density:
        from .density import density as _density
        dens = _density(res, layer2=L2).headline()
        if verbose:
            print('cohort density: R3 %.2f (%s), giant family %.2f, largest block %s people'
                  % (dens['R3'], dens['regime'], dens['giant'], dens.get('largest_block')),
                  flush=True)
    m = res.post.shape[0]
    post = res.post.copy()
    method = np.zeros(m, dtype=np.int8)
    blocks_out, pieces, windows, round_stats = {}, [], [], []
    win_cop = []                           # per window: its co-parent marginals and seeds
    piece_block, piece_round = [], []
    skw_base = dict(search_kw)
    if 'max_expand' in skw_base:
        block_max_expand = skw_base.pop('max_expand')
    if 'max_work' in skw_base:
        block_max_work = skw_base.pop('max_work')
    kw_block = dict(skw_base, max_expand=block_max_expand, max_work=block_max_work,
                    time_limit=block_time_limit, depth=depth, min_gap=min_gap)
    kw_win = dict(skw_base, max_expand=window_max_expand, max_work=window_max_work,
                  time_limit=window_time_limit, depth=depth, min_gap=min_gap)
    if not keep_partitions:
        kw_block['_drop_partitions'] = True
    if multiway is not None:
        kw_block['_multiway'] = kw_win['_multiway'] = dict(multiway)
    cur_res, cur_L2 = res, L2
    region = None                          # rows of people still to process (rounds > 1)
    for rnd in range(max(int(rounds), 1)):
        t0 = time.perf_counter()
        rows_by = Se._block_rows(cur_L2, cur_res)
        blist = [blk.block for blk in cur_L2.blocks
                 if blk.uncertain.size or rows_by.get(blk.block)]
        if rnd == 0 and blocks is not None:
            keep_b = {int(x) for x in blocks}
            blist = [b for b in blist if b in keep_b]
        if region is not None:
            blist = [b for b in blist if np.isin(rows_by.get(b, []), region).any()
                     or np.isin(cur_L2.blocks[b].uncertain, region).any()]
        small = [(cur_L2, b, rows_by.get(b, [])) for b in blist
                 if _within(cur_L2, b, max_people, max_uncertain)]
        large = [b for b in blist if not _within(cur_L2, b, max_people, max_uncertain)]
        st = {'round': rnd, 'blocks': len(blist), 'within_budget': len(small),
              'over_budget': len(large),
              'over_budget_people_max': int(max((cur_L2.blocks[b].reps.size for b in large),
                                                default=0))}
        to_window = [(cur_L2, b, rows_by.get(b, [])) for b in large]
        fallback = set()
        res_sub = cur_res                  # what the pieces and windows are scored with
        if cousin_fallback and large:
            unc_large = np.concatenate([cur_L2.blocks[b].uncertain for b in large])
            drop = _cousin_level(res, cur_res.post, unc_large, eps_cousin)
            method[drop] = _FALLBACK
            post[drop] = cur_res.post[drop]
            fallback = set(drop.tolist())
            if fallback_evidence == 'flat' and drop.size:
                ll = cur_res.loglik.copy()
                ll[drop] = 0.0
                res_sub = replace(cur_res, loglik=ll)
            L2c = cur_L2.reblock(np.setdiff1d(cur_L2.uncertain, drop))
            rows_c = Se._block_rows(L2c, cur_res)
            people = np.zeros(cur_L2.n, dtype=bool)
            for b in large:
                people[cur_L2.blocks[b].rows] = True
            sub = [blk.block for blk in L2c.blocks if people[blk.rows[0]]
                   and (blk.uncertain.size or rows_c.get(blk.block))]
            pieces_small = [(L2c, b, rows_c.get(b, [])) for b in sub
                            if _within(L2c, b, max_people, max_uncertain)]
            to_window = [(L2c, b, rows_c.get(b, [])) for b in sub
                         if not _within(L2c, b, max_people, max_uncertain)]
            st.update({'fallback_pairs': int(drop.size), 'pieces': len(sub),
                       'pieces_over_budget': len(to_window),
                       'pieces_over_budget_people_max': int(max(
                           (L2c.blocks[b].reps.size for _, b, _ in to_window), default=0))})
        else:
            pieces_small = []
        # Tarjan block-cut tree decomposition before falling back to 8-person windowing (PED-A1)
        block_cut_jobs = []
        if block_cut and to_window and max_people >= 2:
            still_window = []
            for (L2x, b, rows) in to_window:
                plan = Sk.block_cut_decompose(
                    L2x, cur_res, b, max_people=max_people, max_uncertain=max_uncertain,
                    bridge_deg1_max=bridge_deg1_max, post=cur_res.post)
                if plan is not None and plan.all_within_budget:
                    block_cut_jobs.append((L2x, b, rows, plan))
                else:
                    still_window.append((L2x, b, rows))
            to_window = still_window
            st['block_cut_blocks'] = len(block_cut_jobs)
            st['block_cut_pieces'] = int(sum(len(pl.pieces) for _, _, _, pl in block_cut_jobs))
        # windows
        jobs, targets_of = [], {}
        t_plan = time.perf_counter()
        for (L2x, b, rows) in to_window:
            tg = np.asarray(L2x.blocks[b].uncertain, dtype=np.int64)
            if cousin_fallback:
                tg = np.setdiff1d(tg, np.flatnonzero(method == _FALLBACK))
            if not tg.size:
                continue
            W, plan = _plan_windows(L2x, cur_res, cur_res.post, b, rows, tg.tolist(),
                                    window_people, depth, min_gap)
            for wid, trs in plan:
                key = ('w', rnd, len(jobs))
                _JOBS[key] = (W, res_sub, wid, W.rows[wid], kw_win)
                jobs.append(('window', key))
                targets_of[key] = trs
        st['seconds_plan_windows'] = time.perf_counter() - t_plan
        src = {}                           # job key -> (Layer2, block id) of the piece
        for (L2x, b, rows, plan) in block_cut_jobs:
            key = ('bc', rnd, len(jobs))
            _JOBS[key] = (L2x, res_sub, b, rows, plan, kw_block)
            src[key] = (L2x, b)
            jobs.append(('block_cut', key))
        for (L2x, b, rows) in small:
            key = ('b', rnd, len(jobs))
            _JOBS[key] = (L2x, cur_res, b, rows, kw_block)
            src[key] = (L2x, b)
            jobs.append(('block', key))
        for (L2x, b, rows) in pieces_small:
            key = ('b', rnd, len(jobs))
            _JOBS[key] = (L2x, res_sub, b, rows, kw_block)
            src[key] = (L2x, b)
            jobs.append(('block', key))
        jobs.sort(key=lambda j: -len(_JOBS[j[1]][3]))      # the most pairs first
        if cur_res.library is not None and jobs:
            # Pre-warm cohort-level absent_logp cache once before fork so workers inherit it
            for _c in set(cur_res.codes) | set(T.EXPLICIT_CODES):
                cur_res.absent_logp(_c)
        try:
            results = _run_all(jobs, procs)
        finally:
            for _, key in jobs:
                _JOBS.pop(key, None)
        windowed = []
        nwin = 0
        for key, out in results:
            if key[0] == 'w':
                nwin += 1
                trs = targets_of[key]
                for r in trs:
                    if r in out['pair_post']:
                        post[r] = out['pair_post'][r]
                        method[r] = _WINDOW
                        windowed.append(r)
                windows.append({k: out[k] for k in ('people', 'uncertain', 'expanded', 'work',
                                                     'seconds', 'approximate', 'hit_max_expand',
                                                     'hit_max_work', 'hit_time_limit',
                                                     'stop_reason', 'residual')}
                               | {'targets': len(trs), 'round': rnd})
                rp, pd_ = np.asarray(cur_L2.rep), cur_res.data
                sp = {(int(min(x, y)), int(max(x, y))) for x, y in
                      zip(rp[pd_.row1[trs]].tolist(), rp[pd_.row2[trs]].tolist())}
                win_cop.append({'reps': out['reps'], 'coparents': out['coparents'],
                                'seed_pairs': sp, 'seeds': {x for pr in sp for x in pr},
                                'round': rnd, 'residual': out['residual']})
            else:
                bid = len(pieces)
                L2x, bx = src[key]
                pieces.append((L2x, bx))
                piece_block.append(_input_block(L2, L2x.blocks[bx].reps))
                piece_round.append(rnd)
                blocks_out[bid] = out
                for r, p in out.pair_post.items():
                    if r in fallback:     # not searched in the piece: keeps layer 1
                        continue
                    post[r] = p
                    method[r] = _BLOCK
        st.update({'windows': nwin, 'exact_searches': len(results) - nwin,
                   'seconds': time.perf_counter() - t0})
        round_stats.append(st)
        if verbose:
            print('round %d: %s' % (rnd, st), flush=True)
        if rnd + 1 >= max(int(rounds), 1) or not windowed:
            break
        # decimation: the window marginals choose the next round's skeleton and blocks
        region = np.asarray(sorted(set(windowed)), dtype=np.int64)
        new_post = cur_res.post.copy()
        new_post[region] = post[region]
        cur_res = replace(res, post=new_post)
        p = cur_L2.params
        cur_L2 = Sk.build(cur_res, individuals if individuals is not None else _individuals(L2),
                          eps_fix=p['eps_fix'], tau=p['tau'], conflict_p=p['conflict_p'],
                          max_degree=p['max_degree'], max_block=p['max_block'],
                          depth=p['depth'], min_gap=p['min_gap'])
    searched = method != _L1
    coparents, cop_summary = _combine_coparents(win_cop)
    return DenseLayer3(blocks=blocks_out, post=post, searched=searched,
                       params={'max_people': max_people, 'max_uncertain': max_uncertain,
                               'window_people': window_people,
                               'cousin_fallback': cousin_fallback, 'eps_cousin': eps_cousin,
                               'fallback_evidence': fallback_evidence,
                               'block_cut': block_cut, 'bridge_deg1_max': bridge_deg1_max,
                               'rounds': rounds, 'block_time_limit': block_time_limit,
                               'window_time_limit': window_time_limit,
                               'block_max_expand': block_max_expand,
                               'window_max_expand': window_max_expand,
                               'block_max_work': block_max_work,
                               'window_max_work': window_max_work,
                               'procs': int(procs),
                               'seconds': time.perf_counter() - t_all,
                               'density': dens,
                               **{k: v for k, v in skw_base.items()}},
                       _res=res, _L2=L2, method=method, pieces=pieces,
                       piece_block=np.array(piece_block, dtype=np.int64),
                       piece_round=np.array(piece_round, dtype=np.int64), windows=windows,
                       rounds=round_stats, density=dens, coparents=coparents,
                       coparent_summary=cop_summary)
