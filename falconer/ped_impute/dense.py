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
DEFAULT_MAX_UNCERTAIN, DEFAULT_WINDOW_PEOPLE.
"""
import multiprocessing as mp
import time
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np

from . import schema as S
from . import search as Se
from . import skeleton as Sk
from . import slots as Sl
from . import types as T

__all__ = ['DenseLayer3', 'infer_pedigrees_dense', 'METHODS', 'DEFAULT_MAX_PEOPLE',
           'DEFAULT_MAX_UNCERTAIN', 'DEFAULT_WINDOW_PEOPLE']

DEFAULT_MAX_PEOPLE = 16
DEFAULT_MAX_UNCERTAIN = 40
DEFAULT_WINDOW_PEOPLE = 8
DEFAULT_EPS_COUSIN = 0.01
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


# ---- running searches (optionally in parallel) ---------------------------------------------

_JOBS = {}


def _run(job):
    kind, key = job
    L2x, res, b, rows, kw = _JOBS[key]
    skw = {k: v for k, v in kw.items() if not k.startswith('_')}
    mws = kw.get('_multiway')
    if mws is None:
        br = Se.search_block(L2x, res, b, rows=rows, **skw)
    else:
        from . import multiway as MW
        br = MW.layer3_block(L2x, res, b, rows, mws['mw'], mode=mws['mode'],
                             delta=mws['delta'], search_delta=mws['search_delta'],
                             weights=mws['weights'], mates=mws.get('mates'), **skw)
    if kind == 'window':
        return key, {'pair_post': br.pair_post, 'seconds': br.stats['seconds'],
                     'approximate': bool(br.approximate), 'residual': float(br.residual),
                     'people': int(br.stats['n_people']),
                     'uncertain': int(br.stats['n_uncertain']),
                     'reps': np.asarray(br.reps, dtype=np.int64),
                     'coparents': _coparent_marginals(br)}
    for h in br.hypotheses:
        if kw.get('_drop_partitions'):
            h.partition = None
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


def _run_all(jobs, procs):
    if procs <= 1 or len(jobs) <= 1:
        return [_run(j) for j in jobs]
    with mp.get_context('fork').Pool(procs) as pool:
        return pool.map(_run, jobs, chunksize=1)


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
                          eps_cousin=DEFAULT_EPS_COUSIN, fallback_evidence='flat', rounds=1,
                          individuals=None, blocks=None, multiway=None, density=True,
                          block_time_limit=20.0, window_time_limit=5.0, procs=1,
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
    block_time_limit, window_time_limit   seconds per exact search and per window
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
    kw_block = dict(search_kw, time_limit=block_time_limit, depth=depth, min_gap=min_gap)
    kw_win = dict(search_kw, time_limit=window_time_limit, depth=depth, min_gap=min_gap)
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
                windows.append({k: out[k] for k in ('people', 'uncertain', 'seconds',
                                                     'approximate', 'residual')}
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
                               'rounds': rounds, 'block_time_limit': block_time_limit,
                               'window_time_limit': window_time_limit,
                               'seconds': time.perf_counter() - t_all,
                               'density': dens,
                               **{k: v for k, v in search_kw.items()}},
                       _res=res, _L2=L2, method=method, pieces=pieces,
                       piece_block=np.array(piece_block, dtype=np.int64),
                       piece_round=np.array(piece_round, dtype=np.int64), windows=windows,
                       rounds=round_stats, density=dens, coparents=coparents,
                       coparent_summary=cop_summary)
