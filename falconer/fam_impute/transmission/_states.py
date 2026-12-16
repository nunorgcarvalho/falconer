r"""Vectorized state sets of a compiled pedigree (TM-2; design `descent_design.md` 3.2 and
4.5.2).

Stage B carries the live states of its chain as one `StateSpace` interface, so that a later
representation (a factored chain, a compiled kernel: TM-7) can replace it without touching the
chain.  States are rows of a packed bit array: `(k, nbytes)` uint8, bit $j$ of a state is bit
`j % 8` of byte `j // 8` (little-endian, as the integers of `CompiledPedigree`), so a set of
any width $B$ (up to a few hundred bits at degree cap 3) is a plain array.  A row's bytes are
also its sort key (`keys`), and sets are kept sorted by it, so membership is a `searchsorted`.

What it does, all vectorized over states:
  * `founder_ids` / `observed_ids`: the founder allele of every allele, and of every observed
    person's labeled haplotypes (the state-to-partition function of TM-1, on arrays);
  * `pair_codes`, `consistent`: the pairwise IBD summary (`PairObservation` codes) of many
    states at once, and which states match given codes (an early-rejecting check, pair by
    pair, on the rows still alive: the inner loop TM-7 compiles);
  * `start`: the full compatible set at the chain's start (TM-1's enumeration);
  * `closure`: the states of the compatible set reachable from seeds by single events inside
    it, by breadth-first search with one vectorized step per level;
  * `configurations`: the joint partition of observed people and targets (the targets' copy
    configuration, design 2.3) of many states, deduplicated.
Every candidate state tested against an observation counts as one search **step**; the chain
bounds the steps (D-0079, as amended by the design session in 4.5.2).

Speedups (D-0110), exact: the same states in the same order, the same step counts.
  * `start` runs the compiler's search through a memoized, resumable cursor (`_search`): one
    subtree memo per state space, shared by every code set, and one cursor per code set, so
    probes, root enumerations and restarts of the same or neighboring intervals replay work
    already done.  Steps are **algorithm steps**: a replayed subtree counts the steps it took
    when first explored, so the limits stop the chain where the plain search would.
  * `closure` and the chain's breakpoint step test their candidates, each one event away from
    a state known to match, incrementally (`consistent_moves`, `_moves`): only what the event
    can change is recomputed and tested.
`StateSpace(memo=False, incremental=False)` runs the plain search and the full checks (the
reference, for tests).

C kernels (`_kernel`, D-0121).  When the kernel is built, `start` (with `memo`), `consistent`,
`consistent_moves`, `closure` and `pair_codes` run in C: the same outputs exactly (states,
order, step counts, stop reasons), faster.  Lazy links keep the Python path.  The Python code
below is the reference and the fallback (`FSG_NO_KERNEL=1`, or `_kernel.use_kernel(False)`).

Links (TM-2c, design 3.4.2).  With link groups in the compiled pedigree, `founder_ids` applies
the on values (the later end's founder allele becomes a copy of the earlier end's), and a
state is **valid** when no group has two values on and no founder allele is made a copy of two
different alleles; `consistent` rejects the others.  With `lazy=True` (the design's rule 3) a
state with a group on is consistent only when the observation needs that group: the same state
with the group off does not match.  So a link is off wherever the observed sharing does not
require it, and the live set grows only where a link is in use.  `configurations(...,
links=False)` gives the window's own partition (link values ignored).
"""
import numpy as np

from ._compile import (Partition, PairObservation, _SRC_OWN, _SRC_PIN)
from ._moves import MoveChecker, INCREMENTAL_MIN
from ._search import SearchPlan, SearchCursor
from . import _kernel
from ._rows import unique_rows

__all__ = ['StateSpace', 'LimitExceeded']

# `unique` uses the kernel (K7) from this many rows (below it numpy's call is as cheap)
_UNIQUE_C = 64


class LimitExceeded(Exception):
    """A limit of stage B was reached: `what` is 'live' (live states after pruning), 'steps'
    (search steps) or 'start' (no start position enumerable within the limits)."""

    def __init__(self, what, detail=''):
        super().__init__('%s limit reached%s' % (what, (': ' + detail) if detail else ''))
        self.what = what


def _void(packed):
    packed = np.ascontiguousarray(packed)
    return packed.view(np.dtype((np.void, packed.shape[1]))).ravel()


class StateSpace:
    """Vectorized states of a `CompiledPedigree` (module notes).

    cp      the compiled pedigree
    fixed   {bit: value} bits held fixed (their events are never used)
    lazy    links only where the observation needs them (module notes; no effect without
            links)
    memo    `start` through the memoized cursor (module notes); False: the plain search
    incremental  `consistent_moves` (closure, the chain's breakpoints) by incremental checks
            (module notes); False: the full check.  The attribute `incremental_min` (default
            `_moves.INCREMENTAL_MIN`) is the smallest block of candidates checked so"""

    def __init__(self, cp, fixed=None, lazy=True, memo=True, incremental=True):
        self.cp = cp
        self.lazy = bool(lazy)
        self.memo = bool(memo)
        self.incremental = bool(incremental)
        self._plan = None                   # the search plan and memo, built on first use
        self._cursors = {}                  # code set (bytes) -> its search cursor
        self._moves = None                  # the incremental checker, built on first use
        self._kplan = None                  # the C kernel's plan and search plan, on first use
        self._part_memo = {}                # configurations: label row -> Partition
        self.incremental_min = INCREMENTAL_MIN
        self.has_links = bool(getattr(cp, 'links', None))
        if self.has_links:
            # raw founder ids of each node's two sides (-1 where the side is not a founder allele)
            self._raw = [np.array([sr[1] if sr[0] == _SRC_OWN else -1 for sr in cp._src[v]],
                                  np.int64) for v in range(cp.n)]
            self._group_bits = [np.array(G['bits'], np.int64) for G in cp.links]
        self.B = int(cp.B)
        self.nbytes = max(1, (self.B + 7) // 8)
        self.fixed = {int(b): int(v) for b, v in (fixed or {}).items()}
        n = cp.n
        # how each allele is obtained, as arrays: kind, parent, bit
        self._src = cp._src
        self._sigma_bit = np.full(cp.observed.size, -2, dtype=np.int64)   # -2 unlabeled
        for j, v in enumerate(cp.observed.tolist()):
            if cp.labeled[v]:
                self._sigma_bit[j] = cp.label_bit.get(v, -1)                # -1 labeled founder
        self.observed = cp.observed
        self.lab_obs = cp.labeled[cp.observed].astype(bool)
        pi = np.array(cp.pair_index, dtype=np.int64).reshape(-1, 2)
        self.pair_a, self.pair_b = pi[:, 0], pi[:, 1]
        self.n_pairs = int(pi.shape[0])
        # pair kind: 0 both labeled, 1 a labeled only, 2 b labeled only, 3 neither
        la, lb = self.lab_obs[self.pair_a], self.lab_obs[self.pair_b]
        self.pair_kind = np.where(la & lb, 0, np.where(la, 1, np.where(lb, 2, 3))).astype(np.int8)
        self.n = n
        # event masks as packed rows, and their metadata
        ev = cp.events
        self.event_masks = self.pack_ints([e.mask for e in ev]) if ev else \
            np.zeros((0, self.nbytes), np.uint8)
        fm = 0
        for b in self.fixed:
            fm |= 1 << b
        self.event_free = np.array([not (e.mask & fm) for e in ev], dtype=bool)

    def _kernel(self, lazy_ok=False):
        """The C kernel's plan of this state space when stage B uses the kernel for it (module
        notes, `_kernel`), else None.  Lazy links keep the Python path unless `lazy_ok`."""
        if not _kernel.active() or (self.has_links and self.lazy and not lazy_ok):
            return None
        if self._kplan is None:
            if not _kernel.fits(self.cp):
                self._kplan = False
            else:
                lib = _kernel._lib()
                cached = getattr(self.cp, '_c_plan', None)
                if cached is None or cached.lib is not lib:
                    cached = _kernel.plan(self.cp)
                    self.cp._c_plan = cached
                self._kplan = [cached, None]
        return self._kplan[0] if self._kplan else None

    # -- packing ----------------------------------------------------------------------------

    def pack_ints(self, states):
        """(k, nbytes) uint8 rows of integer state vectors."""
        s = list(states)
        out = np.zeros((len(s), self.nbytes), dtype=np.uint8)
        for i, x in enumerate(s):
            out[i] = np.frombuffer(int(x).to_bytes(self.nbytes, 'little'), dtype=np.uint8)
        return out

    def to_ints(self, packed):
        """Integer state vectors (list) of packed rows."""
        return [int.from_bytes(bytes(r), 'little') for r in np.asarray(packed, np.uint8)]

    def unpack(self, packed):
        """(k, B) uint8 bits of packed rows."""
        if self.B == 0:
            return np.zeros((packed.shape[0], 0), np.uint8)
        return np.unpackbits(packed, axis=1, count=self.B, bitorder='little')

    def pack(self, bits):
        """Packed rows of (k, B) bits."""
        if self.B == 0:
            return np.zeros((bits.shape[0], self.nbytes), np.uint8)
        p = np.packbits(bits, axis=1, bitorder='little')
        if p.shape[1] < self.nbytes:
            p = np.pad(p, ((0, 0), (0, self.nbytes - p.shape[1])))
        return p

    @staticmethod
    def keys(packed):
        """Sort keys of packed rows (a void view)."""
        return _void(packed)

    def unique(self, packed, return_index=False):
        """Sorted unique rows, and the inverse index; with return_index, also the index of
        each unique row's first occurrence (second value)."""
        if packed.shape[0] == 0:
            z = np.zeros(0, np.int64)
            return (packed, z, z) if return_index else (packed, z)
        if packed.shape[0] >= _UNIQUE_C and _kernel.active():
            # K7: the same rows, first occurrences and inverse
            U, first, inv = _kernel.unique(packed)
            return (U, first, inv) if return_index else (U, inv)
        k = _void(packed)
        _, first, inv = np.unique(k, return_index=True, return_inverse=True)
        if return_index:
            return packed[first], first, inv.ravel()
        return packed[first], inv.ravel()

    def lookup(self, sorted_packed, packed):
        """Index of each row of `packed` in the sorted set `sorted_packed` (-1 when absent)."""
        if sorted_packed.shape[0] == 0 or packed.shape[0] == 0:
            return np.full(packed.shape[0], -1, np.int64)
        ks, kq = _void(sorted_packed), _void(packed)
        i = np.searchsorted(ks, kq)
        i = np.minimum(i, ks.size - 1)
        return np.where(ks[i] == kq, i, -1).astype(np.int64)

    def bit(self, packed, b):
        """(k,) uint8 value of bit b."""
        return (packed[:, b >> 3] >> (b & 7)) & 1

    # -- the state-to-observation function -----------------------------------------------

    def resolve(self, bits):
        """Founder-allele ids after the link values (module notes): (k, n_founder_alleles)
        int32, raw id -> id, and (k,) bool valid."""
        cp = self.cp
        k = bits.shape[0]
        F = np.tile(np.arange(cp.n_founder_alleles, dtype=np.int32), (k, 1))
        valid = np.ones(k, bool)
        for g in cp._link_order:
            G = cp.links[g]
            Bg = bits[:, self._group_bits[g]].astype(np.int64)
            valid &= Bg.sum(axis=1) <= 1
            for q, rws in enumerate(G['rewrites']):
                sel = np.flatnonzero(Bg[:, q] == 1)
                if not sel.size:
                    continue
                for lv, ls, la, ev, es, ea in rws:
                    sl = (ls ^ bits[sel, la].astype(np.int64)) if la >= 0 else \
                        np.full(sel.size, ls, np.int64)
                    se = (es ^ bits[sel, ea].astype(np.int64)) if ea >= 0 else \
                        np.full(sel.size, es, np.int64)
                    lr, er = self._raw[lv][sl], self._raw[ev][se]
                    new, cur = F[sel, er], F[sel, lr]
                    bad = (cur != lr) & (cur != new)
                    valid[sel[bad]] = False
                    F[sel, lr] = new
        return F, valid

    def valid(self, packed):
        """(k,) bool: valid states (always without links)."""
        if not self.has_links:
            return np.ones(packed.shape[0], bool)
        return self.resolve(self.unpack(packed))[1]

    def founder_ids(self, packed, bits=None, links=True):
        """(k, n, 2) int32 founder-allele id of every node's (maternal, paternal) allele
        (links=False: the link values ignored)."""
        bits = self.unpack(packed) if bits is None else bits
        k = bits.shape[0]
        F = self.resolve(bits)[0] if (links and self.has_links) else None
        cm = np.empty((k, self.n, 2), dtype=np.int32)
        for v in range(self.n):
            for u, s in enumerate(self._src[v]):
                if s[0] == _SRC_OWN:
                    cm[:, v, u] = s[1] if F is None else F[:, s[1]]
                elif s[0] == _SRC_PIN:
                    cm[:, v, u] = cm[:, s[1], 0]
                else:
                    cm[:, v, u] = np.where(bits[:, s[2]] == 0, cm[:, s[1], 0], cm[:, s[1], 1])
        return cm

    def observed_ids(self, packed, bits=None, cm=None):
        """(k, n_O, 2) founder ids of the observed people's alleles, in label order for the
        labeled (label 0 = haplotype 1) and in side order for the unlabeled."""
        bits = self.unpack(packed) if bits is None else bits
        cm = self.founder_ids(packed, bits) if cm is None else cm
        H = cm[:, self.observed, :].copy()
        for j in np.flatnonzero(self._sigma_bit >= 0).tolist():
            sw = bits[:, self._sigma_bit[j]] == 0           # sigma 0: label 0 is side 1
            H[sw, j, 0], H[sw, j, 1] = cm[sw, self.observed[j], 1], cm[sw, self.observed[j], 0]
        return H

    def _codes_of(self, H, p):
        a, b, kind = self.pair_a[p], self.pair_b[p], self.pair_kind[p]
        A0, A1, B0, B1 = H[:, a, 0], H[:, a, 1], H[:, b, 0], H[:, b, 1]
        if kind == 0:
            return ((A0 == B0) + 2 * (A0 == B1) + 4 * (A1 == B0) + 8 * (A1 == B1)).astype(np.int8)
        if kind == 1:
            return ((A0 == B0) + (A0 == B1) + 3 * ((A1 == B0).astype(np.int8)
                                                  + (A1 == B1))).astype(np.int8)
        if kind == 2:
            return ((B0 == A0) + (B0 == A1) + 3 * ((B1 == A0).astype(np.int8)
                                                  + (B1 == A1))).astype(np.int8)
        c0 = (B0 == A0).astype(np.int8) + (B1 == A0)
        c1 = (B0 == A1).astype(np.int8) + (B1 == A1)
        return np.where(A0 == A1, np.minimum(2, c0),
                        np.minimum(1, c0) + np.minimum(1, c1)).astype(np.int8)

    def pair_codes(self, packed):
        """(k, n_pairs) int8 pair codes (`PairObservation.codes` order) of packed states."""
        h = self._kernel(lazy_ok=True)
        if h is not None:
            return _kernel.pair_codes(h, packed)
        H = self.observed_ids(packed)
        out = np.empty((packed.shape[0], self.n_pairs), dtype=np.int8)
        for p in range(self.n_pairs):
            out[:, p] = self._codes_of(H, p)
        return out

    def consistent(self, packed, codes, chunk=20000):
        """(k,) bool: states whose pair codes equal `codes` (n_pairs,), checked pair by pair
        on the rows still alive; a negative code leaves its pair unconstrained.  With links:
        valid states only, and with `lazy` only states whose on groups are all needed."""
        h = self._kernel()
        if h is not None:
            return _kernel.consistent(h, packed, codes)
        ok = self._consistent(packed, codes, chunk)
        if self.has_links:
            ok &= self.valid(packed)
            if self.lazy and ok.any():
                bits = None
                rows = np.flatnonzero(ok)
                P = packed[rows]
                bits = self.unpack(P)
                for g, gb in enumerate(self._group_bits):
                    on = np.flatnonzero(bits[:, gb].any(axis=1) & ok[rows])
                    if not on.size:
                        continue
                    tw = P[on].copy()
                    for b in gb.tolist():
                        tw[:, b >> 3] &= np.uint8(0xFF ^ (1 << (b & 7)))
                    need = ~self._consistent(tw, codes, chunk)
                    ok[rows[on[~need]]] = False
        return ok

    def _consistent(self, packed, codes, chunk=20000):
        codes = np.asarray(codes, dtype=np.int8)
        k = packed.shape[0]
        ok = np.zeros(k, dtype=bool)
        if k == 0:
            return ok
        if self.n_pairs == 0:
            ok[:] = True
            return ok
        # pairs that reject most first: pairs sharing something are rarer
        order = np.argsort(codes == 0, kind='stable')
        order = order[codes[order] >= 0]
        for a in range(0, k, chunk):
            P = packed[a:a + chunk]
            H = self.observed_ids(P)
            alive = np.arange(P.shape[0])
            for p in order.tolist():
                c = self._codes_of(H, p)
                keep = c == codes[p]
                if not keep.all():
                    alive = alive[keep]
                    H = H[keep]
                    if alive.size == 0:
                        break
            ok[a + alive] = True
        return ok

    def consistent_moves(self, src, src_idx, cand, ev, codes, prev=None):
        """(k,) bool, as `consistent(cand, codes)`, for single-event moves: cand =
        src[src_idx] ^ event_masks[ev], where every source matches `prev` (default: `codes`).
        Checked incrementally (module notes, `_moves`) unless `incremental` is off, the block
        has fewer than `incremental_min` candidates (default `_moves.INCREMENTAL_MIN`) or links
        are lazy (whose check is not per move)."""
        if not self.incremental or cand.shape[0] < self.incremental_min or \
                (self.has_links and self.lazy):
            return self.consistent(cand, codes)
        h = self._kernel()
        if h is not None:
            return _kernel.check_moves(h, src, src_idx, ev, codes, prev)
        if self._moves is None:
            self._moves = MoveChecker(self)
        ok = self._moves.check(src, src_idx, cand, ev, codes, prev)
        if self.has_links:
            ok &= self.valid(cand)
        return ok

    # -- sets -----------------------------------------------------------------------------

    def cursor(self, codes):
        """The search cursor of a code set (`_search.SearchCursor`), created on first use and
        kept, with the state space's shared memo."""
        codes = np.asarray(codes, dtype=np.int8)
        if codes.size != self.n_pairs:
            raise ValueError('the pair observation has %d codes, expected %d'
                             % (codes.size, self.n_pairs))
        key = codes.tobytes()
        cur = self._cursors.get(key)
        h = self._kernel(lazy_ok=True)
        if cur is None or isinstance(cur, _kernel.Cursor) != (h is not None):
            if h is not None:                       # the C cursor (module notes)
                if self._kplan[1] is None:
                    self._kplan[1] = _kernel.SearchPlan(h, self.fixed)
                cur = _kernel.Cursor(self._kplan[1], codes)
            else:
                if self._plan is None:
                    self._plan = SearchPlan(self.cp, self.fixed or None)
                cur = SearchCursor(self._plan, codes.tolist())
            self._cursors[key] = cur
        return cur

    def start(self, codes, cap=None, max_steps=None):
        """The full compatible set of pair codes (`CompiledPedigree.compatible`), packed and
        sorted, the search steps it took, and why it stopped (None, 'cap', 'steps').  The
        same with or without `memo` (module notes)."""
        if self.memo:
            out, steps, stopped = self.cursor(codes).query(cap, max_steps)
        else:
            out, steps, stopped = self._start_plain(codes, cap, max_steps)
        P = out if isinstance(out, np.ndarray) else self.pack_ints(out)
        P, _ = self.unique(P)
        if self.has_links and self.lazy and P.shape[0]:
            P = P[self.consistent(P, codes)]
        return P, steps, stopped

    def _start_plain(self, codes, cap, max_steps):
        """`start`'s search by `CompiledPedigree._search`: (states, steps, stopped)."""
        obs = PairObservation(tuple(int(c) for c in codes))
        info = {}
        out = []
        stopped = None
        for s in self.cp._search(obs, self.fixed or None, max_steps, info):
            if cap is not None and len(out) >= int(cap):
                stopped = 'cap'
                break
            out.append(s)
        if stopped is None and info.get('stopped'):
            stopped = info['stopped']
        return out, int(info.get('steps', 0)), stopped

    def closure(self, seeds, codes, events, budget=None, cap=None):
        """States of the compatible set of `codes` reachable from `seeds` (compatible, packed)
        by the events `events` (indices into `cp.events`) inside the set.  Returns (sorted
        packed states, steps used).  Raises `LimitExceeded('steps')` past `budget` steps and
        `LimitExceeded('live')` past `cap` states."""
        S, _ = self.unique(seeds)
        if S.shape[0] == 0 or len(events) == 0:
            return S, 0
        h = self._kernel()
        if h is not None:
            X, steps, status, size = _kernel.closure(h, S, codes, events, budget, cap)
            if status == 1:
                raise LimitExceeded('steps', 'closure')
            if status == 2:
                raise LimitExceeded('live', 'closure of %d states' % size)
            return X, steps                              # sorted and distinct (K6)
        events = np.asarray(events, dtype=np.int64)
        masks = self.event_masks[events]
        E = masks.shape[0]
        steps = 0
        bad = np.zeros((0, self.nbytes), np.uint8)
        frontier = S
        per = max(1, 400000 // E)
        while frontier.shape[0]:
            new_parts = []
            for a in range(0, frontier.shape[0], per):
                F = frontier[a:a + per]
                cand = (F[:, None, :] ^ masks[None, :, :]).reshape(-1, self.nbytes)
                cand, first, _ = self.unique(cand, return_index=True)
                sel = self.lookup(S, cand) < 0
                if bad.shape[0]:
                    sel &= self.lookup(bad, cand) < 0
                for q in new_parts:
                    sel &= self.lookup(q, cand) < 0
                cand, first = cand[sel], first[sel]
                if cand.shape[0] == 0:
                    continue
                steps += cand.shape[0]
                if budget is not None and steps > budget:
                    raise LimitExceeded('steps', 'closure')
                # each candidate is one event away from a frontier state, which matches
                ok = self.consistent_moves(F, first // E, cand, events[first % E], codes)
                if (~ok).any():
                    bad, _ = self.unique(np.concatenate([bad, cand[~ok]]))
                if ok.any():
                    new_parts.append(cand[ok])
            if not new_parts:
                break
            frontier, _ = self.unique(np.concatenate(new_parts))
            S, _ = self.unique(np.concatenate([S, frontier]))
            if cap is not None and S.shape[0] > cap:
                raise LimitExceeded('live', 'closure of %d states' % S.shape[0])
        return S, steps

    # -- configurations -------------------------------------------------------------------

    def slot_ids(self, packed, links=True):
        """(k, S) founder ids of the slots of the joint partition: observed people (two per
        person: labels for the labeled, sides for the unlabeled) then the targets' alleles."""
        bits = self.unpack(packed)
        cm = self.founder_ids(packed, bits, links)
        H = self.observed_ids(packed, bits, cm)
        T = cm[:, self.cp.targets, :]
        return np.concatenate([H.reshape(H.shape[0], -1), T.reshape(T.shape[0], -1)], axis=1)

    def configurations(self, packed, weights=None, links=True):
        """The joint partitions (observed people and targets) of states: (list of distinct
        `Partition`, index (k,) of each state's).  With `weights` (k,), also the summed weight
        of each partition (third value).  links=False: the window's own partitions (link
        values ignored)."""
        k = packed.shape[0]
        if k == 0:
            out = ([], np.zeros(0, np.int64))
            return out + (np.zeros(0),) if weights is not None else out
        cp = self.cp
        S = 2 * int(cp.observed.size) + 2 * int(cp.targets.size)
        h = self._kernel(lazy_ok=True) if not self.has_links and S < 30000 else None
        if h is not None:
            canon = _kernel.canon_rows(h, packed, S)        # K8: the same labels
        else:
            ids = self.slot_ids(packed, links)
            # canonical labels: each slot takes the position of the first slot with its
            # founder id
            order = np.argsort(ids, axis=1, kind='stable')
            srt = np.take_along_axis(ids, order, axis=1)
            newg = np.ones_like(srt, dtype=bool)
            newg[:, 1:] = srt[:, 1:] != srt[:, :-1]
            pos = np.where(newg, np.arange(S)[None, :], 0)
            pos = np.maximum.accumulate(pos, axis=1)
            firstslot = np.take_along_axis(order, pos, axis=1)
            canon = np.empty_like(firstslot)
            np.put_along_axis(canon, order, firstslot, axis=1)
            canon = canon.astype(np.int16 if S < 30000 else np.int32)
        rows, inv = unique_rows(canon)
        no = int(cp.observed.size)
        lab = self.lab_obs
        codes = []
        for j in range(no):
            codes += [2 * j, 2 * j + 1] if lab[j] else [2 * j, 2 * j]
        for t in range(int(cp.targets.size)):
            codes += [cp.target_slot(t, 0), cp.target_slot(t, 1)]
        parts, pidx = [], {}
        rmap = np.empty(rows.shape[0], dtype=np.int64)
        memo = self._part_memo.setdefault(tuple(codes), {})
        for r in range(rows.shape[0]):
            rk = rows[r].tobytes()
            p = memo.get(rk)                 # the partition of a label row seen before
            if p is None:
                cls = {}
                for s, lab_s in enumerate(rows[r].tolist()):
                    cls.setdefault(lab_s, []).append(codes[s])
                p = memo[rk] = Partition(tuple(sorted(tuple(sorted(c)) for c in cls.values())))
            q = pidx.get(p)
            if q is None:
                q = pidx[p] = len(parts)
                parts.append(p)
            rmap[r] = q
        idx = rmap[inv]
        if weights is None:
            return parts, idx
        w = np.bincount(idx, weights=np.asarray(weights, float), minlength=len(parts))
        return parts, idx, w
