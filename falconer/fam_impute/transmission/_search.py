r"""Memoized, resumable enumeration of compatible sets (stage B's search; D-0110).

`StateSpace.start` asks, again and again on one chromosome, for the compatible set of a pair
observation (`PairObservation` codes): a cap-1 probe of every interval, the enumeration of
every root candidate, a restart, the culprit probes.  Each is the depth-first search of
`CompiledPedigree._search` (people in enumeration order, each checked against every observed
person before her).  This module runs the same search, step for step, and avoids redoing work
in three ways:

  * **Subtree memo.**  The subtree below a prefix at depth $d$ depends only on its
    *frontier*: the alleles of placed people that later people copy, the label-ordered ids
    of placed observed people that later observed people are checked against, the placed bits
    later steps read, and the codes of the pairs whose later endpoint is at depth $d$ or
    deeper.  A subtree seen before under the same frontier is not explored again: its leaves
    (as suffixes of the state) and its step count are replayed.
  * **One memo per state space.**  The frontier holds only the codes of the pairs below the
    prefix, so a subtree recorded for one interval's codes is replayed for another interval
    whose codes differ only in pairs placed above it.  Adjacent intervals differ in a few
    pairs, so most of a probe or root enumeration is replayed from earlier ones.
  * **Resumable cursor per code set.**  A search remembers where it stopped and the steps
    before every leaf, so a later query on the same codes (a probe, then the root
    enumeration of the same interval) continues instead of starting over.
  * In the step itself, only the constrained pairs are checked, with the pair code inlined,
    and a pair whose check fails moves to the front of its person's list (the step is
    rejected either way, so neither the steps nor the leaves change).

**Exactness.**  For every query (cap, max_steps) the cursor returns the states, in the same
order, the step count and the stop reason of the plain search: a leaf found after $t$ steps is
returned iff $t\le$ `max_steps`, and a stop at the (cap+1)-th leaf reports the steps before it.
**Steps are algorithm steps** (D-0110): a replayed subtree counts the steps it took when it was
explored, so the count, and with it where a limit stops a chain, is the same as the plain
search's and does not depend on how the search is implemented.

Only pair observations without self entries are handled (what `StateSpace.start` asks);
`CompiledPedigree.iter_compatible` remains the general search and the reference.
"""
import numpy as np

from ._compile import _SRC_OWN, _SRC_PIN

__all__ = ['SearchPlan', 'SearchCursor']

# a subtree is memoized only if it has at most this many leaves (memory per entry), and the
# memo stops growing at this many entries (memory per state space); neither affects results
MEMO_MAX_LEAVES = 64
MEMO_MAX_ENTRIES = 1_000_000

_INF = float('inf')


def _combos(bits, base=0):
    """Every value of the bits (list of masks) over `base`, in counting order."""
    out = []
    for c in range(1 << len(bits)):
        x = base
        for k, mk in enumerate(bits):
            if (c >> k) & 1:
                x |= mk
        out.append(x)
    return out


class SearchPlan:
    """What the search needs that depends only on the compiled pedigree and the fixed bits:
    built once per `StateSpace` and shared by its cursors, with the subtree memo.

    cp      `CompiledPedigree`
    fixed   {bit: value} pinned bits"""

    def __init__(self, cp, fixed=None):
        fm, fv = cp._fixed(fixed)
        n = cp.n
        lab = cp.labeled
        self.n = n
        self.n_obs = int(cp.observed.size)
        self.order = list(cp._enum_order)
        self.src = cp._src
        self.links = cp.links
        self.pos = [int(x) for x in cp._obs_pos]
        # label state bit per node: -2 unlabeled, -1 labeled founder (labels are her sides)
        self.sbit = [(-2 if not lab[v] else cp.label_bit.get(v, -1)) for v in range(n)]
        # per observed node, the observed people placed before her: (position, labeled)
        self.before = {}
        done = []
        for v in self.order:
            if self.pos[v] >= 0:
                self.before[v] = list(done)
                done.append((self.pos[v], bool(lab[v])))
        # link groups by their later end (TM-2c): applied when she is placed
        self.later_of = {}
        for g in cp._link_order:
            self.later_of.setdefault(cp.links[g]['later'], []).append(g)
        # per node, the values of her bits: free ones in counting order over the fixed ones,
        # without states that turn on two values of one link group
        self.choices = []
        for v in range(n):
            free, fx = [], 0
            for b in cp._unit_bits[v]:
                if (fm >> b) & 1:
                    fx |= fv & (1 << b)
                else:
                    free.append(1 << b)
            combos = _combos(free, fx)
            for g in self.later_of.get(v, ()):
                gm = [1 << b for b in cp.links[g]['bits']]
                combos = [x for x in combos if sum(1 for mk in gm if x & mk) <= 1]
            self.choices.append(combos)
        self.orient_choices = _combos([1 << b for b in cp._orient_bits if not (fm >> b) & 1])
        self.start = fv & sum(1 << b for b in cp._orient_bits) if cp._orient_bits else 0
        self._frontier(cp)
        self.memo = {}

    def _frontier(self, cp):
        """Per depth d: the placed nodes whose alleles, the placed observed people whose ids
        and the bits that the subtree below d reads, and the number of pairs whose later
        endpoint is at depth d or deeper (module notes)."""
        n, order, src = self.n, self.order, self.src
        depth = [0] * n
        for d, v in enumerate(order):
            depth[v] = d
        owner = {int(b): v for v in range(n) for b in cp._unit_bits[v]}
        reads_al = [set() for _ in range(n)]
        reads_bits = [set() for _ in range(n)]
        for v in range(n):
            for sr in src[v]:
                if sr[0] != _SRC_OWN:
                    reads_al[v].add(int(sr[1]))
                if sr[0] not in (_SRC_OWN, _SRC_PIN):
                    reads_bits[v].add(int(sr[2]))
            if self.sbit[v] >= 0:
                reads_bits[v].add(int(self.sbit[v]))
            for g in self.later_of.get(v, ()):
                G = cp.links[g]
                reads_bits[v].update(int(b) for b in G['bits'])
                for rw in G['rewrites']:
                    for lv, ls, la, ev, es, ea in rw:
                        reads_al[v].add(int(ev))
                        if la >= 0:
                            reads_bits[v].add(int(la))
                        if ea >= 0:
                            reads_bits[v].add(int(ea))
        obs_depth = {self.pos[v]: depth[v] for v in range(n) if self.pos[v] >= 0}
        later_al, later_ids, later_bits = set(), set(), set()
        need_al, need_ids, need_bits = [()] * (n + 1), [()] * (n + 1), [()] * (n + 1)
        for d in range(n - 1, -1, -1):
            w = order[d]
            later_al |= reads_al[w]
            later_bits |= reads_bits[w]
            if self.pos[w] >= 0:
                later_ids |= {jb for jb, _ in self.before[w]}
            need_al[d] = tuple(sorted(u for u in later_al if depth[u] < d))
            need_ids[d] = tuple(sorted(j for j in later_ids if obs_depth[j] < d))
            need_bits[d] = tuple(sorted(b for b in later_bits
                                        if b not in owner or depth[owner[b]] < d))
        self.need_al, self.need_ids, self.need_bits = need_al, need_ids, need_bits
        # pairs by the depth of their later endpoint, deepest first: the codes the subtree
        # below d checks are the first n_below[d] in this order
        pi = cp.pair_index
        self.pair_index = pi
        later = np.array([max(obs_depth[a], obs_depth[b]) for a, b in pi], np.int64)
        self.pair_order = np.argsort(-later, kind='stable')
        ld = later[self.pair_order]
        self.n_below = [int(np.sum(ld >= d)) for d in range(n + 1)]

    def code_keys(self, codes):
        """Per depth d, the codes of the pairs checked below d (bytes): the code part of the
        memo key."""
        b = np.asarray(codes, np.int8)[self.pair_order].tobytes()
        return [b[:c] for c in self.n_below]


class SearchCursor:
    """The search of the compatible set of one code set, resumable (module notes).

    plan    `SearchPlan` of the state space (its memo is shared)
    codes   the pair codes (`PairObservation.codes`; negative: unconstrained)"""

    def __init__(self, plan, codes):
        self.plan = plan
        n, no = plan.n, plan.n_obs
        exp = [[None] * no for _ in range(no)]
        for (a, b), c in zip(plan.pair_index, codes):
            exp[a][b] = int(c)
        # per observed node, her constrained pairs with the people before her:
        # (position of the other, code, kind, whether she is the pair's second person);
        # kind as `StateSpace.pair_kind`: 0 both labeled, 1 first only, 2 second only, 3 none
        self.checks = {}
        for v, bl in plan.before.items():
            j = plan.pos[v]
            lv = plan.sbit[v] != -2
            cl = []
            for jb, lb in bl:
                if jb < j:
                    e, second, la, lb2 = exp[jb][j], True, lb, lv
                else:
                    e, second, la, lb2 = exp[j][jb], False, lv, lb
                if e >= 0:
                    kind = 0 if (la and lb2) else (1 if la else (2 if lb2 else 3))
                    cl.append((jb, e, kind, second))
            self.checks[v] = cl
        self.code_keys = plan.code_keys(codes)
        self.ids = [None] * no
        self.al = [None] * n
        self.states = [plan.start] * (n + 1)
        self.next = [0] * (n + 1)
        # per open depth: the memo key, and the steps and leaves when it was entered
        self.key = [None] * (n + 1)
        self.enter_steps = [0] * (n + 1)
        self.enter_leaves = [0] * (n + 1)
        self.leaves = []                     # (steps before the leaf, state), in search order
        self.steps = 0
        self.i = 0
        self.done = False
        self.memo_hits = 0

    def _run(self, max_steps=_INF, max_leaves=_INF):
        """Continue the search until it ends, `max_steps` steps are taken in all, or
        `max_leaves` leaves are recorded."""
        if self.done:
            return
        p = self.plan
        n, order, choices, src, sbit, pos = p.n, p.order, p.choices, p.src, p.sbit, p.pos
        orient_choices, later_of, links = p.orient_choices, p.later_of, p.links
        need_al, need_ids, need_bits, memo = p.need_al, p.need_ids, p.need_bits, p.memo
        checks, ids, code_keys = self.checks, self.ids, self.code_keys
        al, states, nxt, key = self.al, self.states, self.next, self.key
        enter_steps, enter_leaves, leaves = self.enter_steps, self.enter_leaves, self.leaves
        steps, i, hits = self.steps, self.i, 0
        try:
            while i >= 0:
                if len(leaves) >= max_leaves:
                    return
                if i == n:
                    st = states[n]
                    for x in orient_choices:
                        leaves.append((steps, st | x))
                    i -= 1
                    continue
                v = order[i]
                k = nxt[i]
                cv = choices[v]
                if k >= len(cv):
                    # the subtree at depth i is complete: record it under its frontier
                    nxt[i] = 0
                    kk = key[i]
                    if kk is not None:
                        key[i] = None
                        e0 = enter_leaves[i]
                        if len(memo) < MEMO_MAX_ENTRIES and len(leaves) - e0 <= MEMO_MAX_LEAVES:
                            s0, b0 = enter_steps[i], states[i]
                            memo[kk] = (steps - s0, tuple((t - s0, s_ ^ b0)
                                                          for t, s_ in leaves[e0:]))
                    i -= 1
                    continue
                if steps >= max_steps:
                    return
                steps += 1
                nxt[i] = k + 1
                s = states[i] | cv[k]
                a = []
                for sr in src[v]:
                    if sr[0] == _SRC_OWN:
                        a.append(sr[1])
                    elif sr[0] == _SRC_PIN:
                        a.append(al[sr[1]][0])
                    else:
                        a.append(al[sr[1]][(s >> sr[2]) & 1])
                if v in later_of and not _apply_links(a, s, v, later_of[v], links, src, al):
                    continue
                al[v] = a
                j = pos[v]
                if j >= 0:
                    sb = sbit[v]
                    h = (a[0], a[1]) if (sb < 0 or (s >> sb) & 1) else (a[1], a[0])
                    if not _pairs_ok(checks[v], ids, h):
                        continue
                    ids[j] = h
                d = i + 1
                if d < n:
                    na = need_al[d]
                    sig = (d, code_keys[d], tuple([al[u][0] for u in na]),
                           tuple([al[u][1] for u in na]), tuple([ids[q] for q in need_ids[d]]),
                           tuple([(s >> b) & 1 for b in need_bits[d]]))
                    hit = memo.get(sig)
                    if hit is not None and steps + hit[0] <= max_steps:
                        # replay: the subtree's leaves on this prefix, and its steps
                        total, rec = hit
                        for t, suffix in rec:
                            leaves.append((steps + t, s ^ suffix))
                        steps += total
                        hits += 1
                        continue
                    key[d] = sig
                    enter_steps[d] = steps
                    enter_leaves[d] = len(leaves)
                states[d] = s
                i = d
            self.done = True
        finally:
            self.steps, self.i = steps, i
            self.memo_hits += hits

    def query(self, cap=None, max_steps=None):
        """(states (list of ints), steps, stopped) of the plain search with this cap and step
        limit: stopped is 'cap' (the first `cap` states, and the steps before the next one),
        'steps' (the states found within `max_steps` steps) or None (all states)."""
        L = _INF if cap is None else int(cap) + 1
        M = _INF if max_steps is None else int(max_steps)
        self._run(M, L)
        leaves = self.leaves
        if len(leaves) >= L and leaves[L - 1][0] <= M:
            return [s for _, s in leaves[:L - 1]], int(leaves[L - 1][0]), 'cap'
        if self.done and self.steps <= M:
            return [s for _, s in leaves], int(self.steps), None
        return [s for t, s in leaves if t <= M], int(M), 'steps'


def _apply_links(a, s, v, groups, links, src, al):
    """Apply the on values of node v's link groups to her alleles `a` in place (TM-2c, as
    `CompiledPedigree._search`); False when a founder allele would become a copy of two
    different alleles."""
    for g in groups:
        G = links[g]
        on = [q for q, b in enumerate(G['bits']) if (s >> b) & 1]
        if not on:
            continue
        for lv, ls, la, ev, es, ea in G['rewrites'][on[0]]:
            sl = ls ^ (((s >> la) & 1) if la >= 0 else 0)
            se = es ^ (((s >> ea) & 1) if ea >= 0 else 0)
            new = al[ev][se]
            if a[sl] != src[v][sl][1] and a[sl] != new:
                return False
            a[sl] = new
    return True


def _pairs_ok(cl, ids, h):
    """Whether the observed person with label-ordered ids h matches the codes of her
    constrained pairs `cl` with the people before her (codes as `_compile._pair_code`); a
    failing pair moves to the front of `cl`."""
    for t in range(len(cl)):
        jb, e, kind, second = cl[t]
        if second:
            (A0, A1), (B0, B1) = ids[jb], h
        else:
            (A0, A1), (B0, B1) = h, ids[jb]
        if kind == 3:
            if A0 == A1:
                c = (B0 == A0) + (B1 == A0)
            else:
                c = (B0 == A0 or B1 == A0) + (B0 == A1 or B1 == A1)
        elif kind == 0:
            c = (A0 == B0) + 2 * (A0 == B1) + 4 * (A1 == B0) + 8 * (A1 == B1)
        elif kind == 1:
            c = (A0 == B0) + (A0 == B1) + 3 * ((A1 == B0) + (A1 == B1))
        else:
            c = (B0 == A0) + (B0 == A1) + 3 * ((B1 == A0) + (B1 == A1))
        if c != e:
            if t:
                cl.insert(0, cl.pop(t))
            return False
    return True
