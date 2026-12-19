r"""Vectorized state sets of a compiled pedigree (TM-2; design `descent_design.md` 3.2 and
4.5.2), backed by the compiled C kernel (`_transmission.c` / `_kernel`).

States are rows of a packed bit array: `(k, nbytes)` uint8, bit $j$ of a state is bit
`j % 8` of byte `j // 8` (little-endian, as the integers of `CompiledPedigree`). A row's bytes
are also its sort key (`keys`), and sets are kept sorted by it, so membership is a
`searchsorted`.
"""
import numpy as np

from ._compile import Partition, PairObservation, _SRC_OWN, _SRC_PIN
from . import _kernel
from ._rows import unique_rows

__all__ = ['StateSpace', 'LimitExceeded']

_UNIQUE_C = 64
INCREMENTAL_MIN = 32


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
    """Vectorized states of a `CompiledPedigree` backed by `_transmission.c`.

    cp           the compiled pedigree
    fixed        {bit: value} bits held fixed (their events are never used)
    memo         `start` through the C memoized cursor; False: `CompiledPedigree._search`
    incremental  `consistent_moves` via incremental C move checks; False: full C check"""

    def __init__(self, cp, fixed=None, memo=True, incremental=True):
        self.cp = cp
        self.memo = bool(memo)
        self.incremental = bool(incremental)
        self._cursors = {}                  # code set (bytes) -> C search cursor
        self._kplan = None                  # [Plan, SearchPlan] on first use
        self._part_memo = {}                # configurations: label row -> Partition
        self.incremental_min = INCREMENTAL_MIN
        self.B = int(cp.B)
        self.nbytes = max(1, (self.B + 7) // 8)
        self.fixed = {int(b): int(v) for b, v in (fixed or {}).items()}
        self._src = cp._src
        self._sigma_bit = np.full(cp.observed.size, -2, dtype=np.int64)
        for j, v in enumerate(cp.observed.tolist()):
            if cp.labeled[v]:
                self._sigma_bit[j] = cp.label_bit.get(v, -1)
        self.observed = cp.observed
        self.lab_obs = cp.labeled[cp.observed].astype(bool)
        pi = np.array(cp.pair_index, dtype=np.int64).reshape(-1, 2)
        self.pair_a, self.pair_b = pi[:, 0], pi[:, 1]
        self.n_pairs = int(pi.shape[0])
        la, lb = self.lab_obs[self.pair_a], self.lab_obs[self.pair_b]
        self.pair_kind = np.where(la & lb, 0, np.where(la, 1, np.where(lb, 2, 3))).astype(np.int8)
        self.n = int(cp.n)
        ev = cp.events
        self.event_masks = self.pack_ints([e.mask for e in ev]) if ev else \
            np.zeros((0, self.nbytes), np.uint8)
        fm = 0
        for b in self.fixed:
            fm |= 1 << b
        self.event_free = np.array([not (e.mask & fm) for e in ev], dtype=bool)

    def _kernel(self):
        """Return the C kernel plan for this state space, raising if unavailable or too wide."""
        if self._kplan is None:
            lib = _kernel._require_lib()
            if not _kernel.fits(self.cp):
                raise RuntimeError('compiled pedigree width B=%d exceeds C kernel MAXW' % self.B)
            cached = getattr(self.cp, '_c_plan', None)
            if cached is None or cached.lib is not lib:
                cached = _kernel.plan(self.cp)
                self.cp._c_plan = cached
            self._kplan = [cached, None]
        return self._kplan[0]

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
        if packed.shape[0] >= _UNIQUE_C and _kernel.available():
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

    # -- allele inspection (used by simulation helpers and tests) ---------------------------

    def founder_ids(self, packed, bits=None):
        """(k, n, 2) int32 founder-allele id of every node's (maternal, paternal) allele."""
        bits = self.unpack(packed) if bits is None else bits
        cm = np.empty((bits.shape[0], self.n, 2), dtype=np.int32)
        for v in range(self.n):
            for u, s in enumerate(self._src[v]):
                if s[0] == _SRC_OWN:
                    cm[:, v, u] = s[1]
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
            sw = bits[:, self._sigma_bit[j]] == 0
            H[sw, j, 0], H[sw, j, 1] = cm[sw, self.observed[j], 1], cm[sw, self.observed[j], 0]
        return H

    # -- C-kernel state checks and sets -----------------------------------------------------

    def pair_codes(self, packed):
        """(k, n_pairs) int8 pair codes (`PairObservation.codes` order) of packed states."""
        return _kernel.pair_codes(self._kernel(), packed)

    def consistent(self, packed, codes, chunk=20000):
        """(k,) bool: states whose pair codes equal `codes` (negative leaves unconstrained)."""
        return _kernel.consistent(self._kernel(), packed, codes)

    def consistent_moves(self, src, src_idx, cand, ev, codes, prev=None):
        """(k,) bool, as `consistent(cand, codes)`, for single-event moves."""
        if not self.incremental or cand.shape[0] < self.incremental_min:
            return self.consistent(cand, codes)
        return _kernel.check_moves(self._kernel(), src, src_idx, ev, codes, prev)

    def cursor(self, codes):
        """The C search cursor of a code set, created on first use and cached."""
        codes = np.asarray(codes, dtype=np.int8)
        if codes.size != self.n_pairs:
            raise ValueError('the pair observation has %d codes, expected %d'
                             % (codes.size, self.n_pairs))
        key = codes.tobytes()
        cur = self._cursors.get(key)
        if cur is None:
            h = self._kernel()
            if self._kplan[1] is None:
                self._kplan[1] = _kernel.SearchPlan(h, self.fixed)
            cur = _kernel.Cursor(self._kplan[1], codes)
            self._cursors[key] = cur
        return cur

    def start(self, codes, cap=None, max_steps=None):
        """The full compatible set of pair codes, packed and sorted, the search steps it took,
        and why it stopped (None, 'cap', 'steps')."""
        if self.memo:
            out, steps, stopped = self.cursor(codes).query(cap, max_steps)
        else:
            out, steps, stopped = self._start_plain(codes, cap, max_steps)
        P = out if isinstance(out, np.ndarray) else self.pack_ints(out)
        P, _ = self.unique(P)
        return P, steps, stopped

    def _start_plain(self, codes, cap, max_steps):
        """Reference enumeration via `CompiledPedigree._search` (when `memo=False`)."""
        obs = PairObservation(tuple(int(c) for c in codes))
        info, out, stopped = {}, [], None
        for s in self.cp._search(obs, self.fixed or None, max_steps, info):
            if cap is not None and len(out) >= int(cap):
                stopped = 'cap'
                break
            out.append(s)
        if stopped is None and info.get('stopped'):
            stopped = info['stopped']
        return out, int(info.get('steps', 0)), stopped

    def closure(self, seeds, codes, events, budget=None, cap=None):
        """States of the compatible set of `codes` reachable from `seeds` by `events`."""
        S, _ = self.unique(seeds)
        if S.shape[0] == 0 or len(events) == 0:
            return S, 0
        X, steps, status, size = _kernel.closure(self._kernel(), S, codes, events, budget, cap)
        if status == 1:
            raise LimitExceeded('steps', 'closure')
        if status == 2:
            raise LimitExceeded('live', 'closure of %d states' % size)
        return X, steps

    # -- configurations -------------------------------------------------------------------

    def configurations(self, packed, weights=None):
        """The joint partitions (observed people and targets) of states: (list of distinct
        `Partition`, index (k,) of each state's).  With `weights`, also summed weights."""
        k = packed.shape[0]
        if k == 0:
            out = ([], np.zeros(0, np.int64))
            return out + (np.zeros(0),) if weights is not None else out
        cp = self.cp
        S = 2 * int(cp.observed.size) + 2 * int(cp.targets.size)
        canon = _kernel.canon_rows(self._kernel(), packed, S)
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
            p = memo.get(rk)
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
