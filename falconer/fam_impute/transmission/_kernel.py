"""Stage B's C kernels (`fam_impute/_transmission.c`), bound with ctypes.

The kernels replace the inner loops of stage B; the pure-Python methods stay as the reference
and as the fallback when the kernel cannot be built:
  * K1 the memoized, resumable search (`StateSpace.start` through `StateSpace.cursor`);
  * K2 `StateSpace.consistent`, `consistent_moves` (incremental), `closure` and `pair_codes`;
  * K3 the lumped chain's class listing (`_lumped._Classes.members`);
  * K4 the lumped chain's class ids (`_lumped._Classes.ids`);
  * K5 the chain's breakpoint step (`_chain._Runner._jump`): the single-event moves of the
    live states, their distinct states, the incremental check and the matrix entries;
  * K6 the hidden moves' bookkeeping (`_chain._Runner._hidden`): the map indices of the
    events, the generator's off-diagonal entries, and the closure fetched in sorted order;
  * K7 `StateSpace.unique` (sorted distinct rows, first occurrences, inverse);
  * K8 `StateSpace.configurations`' canonical slot labels (no links), by K4's row builder;
  * K9 the lumped chain's neighbors (`_lumped._Classes._neighbors`, no links): the class ids
    of every usable event applied to every sampled state, with the key rows computed
    incrementally (only the nodes an event affects) and the classes created in the order of
    `ids(unique(candidates))`.
  * K10 the hidden moves' matrix exponential (`_chain._Runner._hidden`, no links): exp(A) x
    by uniformization, applied to vectors (`Generator`; `_chain` module notes);
  * K11 a whole hidden step in one call (`hidden`): the closure, its sorted states, the
    generator's entries and total rates, the sources' indices;
  * K12 the chain's pruning decision (`prune`, `_chain._Runner._prune`): the same sort, tie
    groups and sequential sums as the numpy code, so the same kept states exactly.
K5 to K9 hold no floating-point arithmetic: they move the rates the Python code would use into
the entries it would build, in its order.  K10 is floating point: it replaces the dense
eigendecomposition and scipy's `expm_multiply`, and agrees with them to about 1e-15 absolute
on the weights (to a few ulps relative per entry, where they are accurate to ~1e-16 of the
largest entry); the chain's posteriors then match the Python path to within 1e-12 and log Z to
1e-10 relative, and its discrete outputs (live sets, step counts, stop reasons) exactly on the
benchmarks (TM-7).
Each method calls the kernel when `active()` holds and its state space allows it (states of at
most `MAXW` 64-bit words; lazy links keep the Python path, as their check is not per state),
and otherwise runs its Python code.  K1 to K9 give the same outputs exactly: the same states
in the same order, the same step counts in the same algorithm steps (D-0110), the same stop
reasons.  K10's arithmetic is plain C (no BLAS), so its results are the same on every CPU, and
its last-bit differences from numpy sit far below the chain's pruning tie tolerances (`_chain`,
"CPU-robust pruning").

`FSG_NO_KERNEL=1` turns off all of falconer's kernels; `use_kernel(False)` this one only (the
reference path, for tests).  The memo stores only subtrees of at least `memo_min()` steps
(default 256; smaller ones are cheaper to search again than to look up); the memo never
changes an output, and `set_memo_min` changes the threshold for search plans built after it.

States cross the boundary as `(k, W)` uint64 words, bit j = bit j % 64 of word j // 64: the
same memory as `StateSpace`'s packed rows (bit j = bit j % 8 of byte j // 8) on a little-endian
machine, zero-padded to whole words.
"""
import contextlib
import ctypes as C
import os
import sys
import weakref

import numpy as np

from ... import build as _build

__all__ = ['available', 'active', 'use_kernel', 'set_memo_min', 'memo_min']

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    '_transmission.c')
_state = {'on': True, 'memo_min': None}
_lib_cache = []
VP, I64 = C.c_void_p, C.c_int64
OWN, PIN, BIT = 0, 1, 2

_SIG = {
    'tm_plan_new': (VP, [VP, VP, I64, VP]),
    'tm_plan_free': (None, [VP]),
    'tm_consistent': (None, [VP, VP, I64, VP, VP]),
    'tm_check_moves': (None, [VP, VP, I64, VP, VP, I64, VP, VP, VP]),
    'tm_closure': (VP, [VP, VP, I64, VP, VP, I64, I64, I64, VP]),
    'tm_closure_fetch': (None, [VP, VP]),
    'tm_closure_free': (None, [VP]),
    'tm_splan_new': (VP, [VP, VP, VP]),
    'tm_splan_free': (None, [VP]),
    'tm_splan_set_min_steps': (None, [VP, I64]),
    'tm_cursor_new': (VP, [VP, VP]),
    'tm_cursor_free': (None, [VP]),
    'tm_cursor_hits': (I64, [VP]),
    'tm_query': (I64, [VP, I64, I64, VP]),
    'tm_fetch': (None, [VP, VP]),
    'tm_enum': (VP, [VP, VP, VP, VP, VP, VP, VP, I64, I64, I64, VP]),
    'tm_enum_fetch': (None, [VP, VP]),
    'tm_enum_free': (None, [VP]),
    'tm_ctab_new': (VP, [VP, VP, VP, I64]),
    'tm_ctab_free': (None, [VP]),
    'tm_class_ids': (I64, [VP, VP, VP, I64, I64, VP, VP]),
    'tm_pair_codes': (None, [VP, VP, I64, VP]),
    'tm_maxw': (C.c_int, []),
    'tm_unique': (I64, [VP, I64, C.c_int, VP, VP, VP]),
    'tm_mapidx': (None, [VP, VP, I64, VP, I64, VP, VP, VP]),
    'tm_flip_entries': (I64, [VP, VP, I64, VP, I64, VP, VP, VP]),
    'tm_jump': (VP, [VP, VP, I64, VP, I64, VP, VP, VP, VP, VP, VP]),
    'tm_jump_fetch': (None, [VP, VP, VP, VP, VP]),
    'tm_jump_free': (None, [VP]),
    'tm_closure_fetch_sorted': (None, [VP, VP]),
    'tm_class_rows': (None, [VP, VP, I64, VP, I64, VP, VP]),
    'tm_nb_new': (VP, [VP, VP, VP, I64, VP, I64, VP]),
    'tm_nb_ids': (I64, [VP, VP, I64, VP, VP]),
    'tm_nb_free': (None, [VP]),
    'tm_coo_csr': (None, [I64, I64, VP, VP, VP, VP, VP, VP]),
    'tm_uexp': (I64, [I64, VP, VP, VP, VP, VP, VP, I64]),
    'tm_uexp_tol': (I64, [I64, VP, VP, VP, VP, VP, VP, I64, C.c_double]),
    'tm_uexp_io': (None, [I64, VP, VP, VP, VP, I64, VP, VP, I64, VP, VP]),
    'tm_uexp_io_tol': (None, [I64, VP, VP, VP, VP, I64, VP, VP, I64, VP, VP, C.c_double]),
    'tm_hidden': (VP, [VP, VP, I64, VP, VP, I64, VP, VP, VP, I64, I64, VP]),
    'tm_hidden_fetch': (None, [VP, VP, VP, VP, VP, VP, VP]),
    'tm_hidden_ne': (I64, [VP]),
    'tm_hidden_free': (None, [VP]),
    'tm_prune': (I64, [VP, I64, C.c_double, C.c_double, C.c_double, VP, VP]),
    'tm_prune_beam': (I64, [VP, I64, C.c_double, I64, C.c_double, C.c_double, VP, VP]),
    'tm_run_chain': (VP, [VP, VP, I64, I64, I64, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP,
                          VP, VP, VP, VP, I64, VP, VP, C.c_double, I64, I64, VP, I64, I64, I64,
                          I64, I64, C.c_double, C.c_double, C.c_double, C.c_int, C.c_double, I64]),
    'tm_chain_meta': (None, [VP, VP, VP]),
    'tm_chain_fetch': (None, [VP, VP, VP, VP, VP, VP, VP]),
    'tm_chain_free': (None, [VP]),
    'tm_label_post': (None, [VP, VP, VP, I64, C.c_int, I64, VP, VP, VP]),
    'tm_extract_configs': (VP, [VP, VP, VP, VP, I64, VP, C.c_double, C.c_double, C.c_int, VP, VP]),
    'tm_extract_configs_fetch': (None, [VP, I64, VP, VP, VP, VP, VP]),
    'tm_extract_configs_free': (None, [VP]),
    'tm_run_lumped': (VP, [VP, VP, VP, VP, VP, VP, VP, I64, VP, I64,
                           I64, I64, I64, VP, VP, VP, VP, VP, VP, VP, VP, VP, I64,
                           VP, VP, VP, VP, VP, VP, VP, I64, VP, VP, C.c_double,
                           I64, I64, I64, I64, I64, I64, I64, I64, I64, I64, I64,
                           C.c_double, C.c_double, C.c_double, C.c_double, C.c_double,
                           C.c_int, VP]),
    'tm_lumped_meta': (None, [VP, VP, VP]),
    'tm_lumped_fetch': (None, [VP, VP, VP, VP, VP, VP, VP, VP, VP]),
    'tm_lumped_free': (None, [VP]),
}

# the plan's int32 fields, in the order of the C side's F_* enum
_FIELDS = ['src_kind', 'src_arg', 'src_bit', 'obs_node', 'obs_pos', 'sbit', 'pair_a', 'pair_b',
           'pair_kind', 'pair_of', 'grp_bits_ptr', 'grp_bits', 'grp_later', 'rw_ptr', 'rw',
           'raw', 'later_ptr', 'later_grp', 'order', 'unit_ptr', 'unit_bits', 'orient_bits',
           'need_al_ptr', 'need_al', 'need_ids_ptr', 'need_ids', 'need_bits_ptr', 'need_bits',
           'pair_order', 'n_below', 'targets']


def _lib():
    """The kernel library (built on first use), or None."""
    if _lib_cache:
        return _lib_cache[0]
    lib = _build.load(_SRC)
    if lib is not None:
        try:
            for name, (res, args) in _SIG.items():
                f = getattr(lib, name)
                f.restype, f.argtypes = res, args
        except AttributeError as e:          # a stale library without a symbol
            sys.stderr.write('falconer: C kernel _transmission.c unusable (%s).\n' % e)
            lib = None
    _lib_cache.append(lib)
    return lib


def _require_lib():
    """Return the loaded transmission C library or raise RuntimeError."""
    lib = _lib()
    if lib is None:
        raise RuntimeError('transmission C kernel (_transmission.c) is required but unavailable')
    return lib


def available():
    """True when the kernel is built and loads here (whatever `use_kernel` says)."""
    return _lib() is not None


def active():
    """True when stage B calls the kernel: it is available and not switched off."""
    return _state['on'] and _lib() is not None


@contextlib.contextmanager
def use_kernel(flag):
    """Switch the kernel on or off inside a `with` block (off: the Python reference)."""
    old = _state['on']
    _state['on'] = bool(flag)
    try:
        yield
    finally:
        _state['on'] = old


def set_memo_min(steps):
    """Store memo subtrees of at least `steps` steps (None: the default, 256) in search plans
    built from now on.  Outputs never change; 0 stores every subtree, as the Python cursor."""
    _state['memo_min'] = None if steps is None else int(steps)


@contextlib.contextmanager
def memo_min(steps):
    """`set_memo_min` inside a `with` block."""
    old = _state['memo_min']
    set_memo_min(steps)
    try:
        yield
    finally:
        _state['memo_min'] = old


# ---- conversions --------------------------------------------------------------------------

def words(B):
    """64-bit words per state of B bits."""
    return max(1, (int(B) + 63) // 64)


def to_words(P, W):
    """(k, nbytes) uint8 packed rows -> (k, W) uint64 words (zero-padded)."""
    P = np.asarray(P, np.uint8)
    k = P.shape[0]
    out = np.zeros((k, 8 * W), np.uint8)
    out[:, :P.shape[1]] = P
    return out.view('<u8').reshape(k, W)


def to_packed(X, nbytes):
    """(k, W) uint64 words -> (k, nbytes) uint8 packed rows."""
    X = np.ascontiguousarray(X, dtype='<u8')
    k = X.shape[0]
    return np.ascontiguousarray(X.view(np.uint8).reshape(k, 8 * X.shape[1])[:, :nbytes])


def _mask_words(bits, W):
    out = np.zeros(W, np.uint64)
    for b in bits:
        out[int(b) >> 6] |= np.uint64(1) << np.uint64(int(b) & 63)
    return out


def fixed_words(fixed, W):
    """(mask, values) uint64 (W,) of a {bit: value} dict."""
    fixed = fixed or {}
    return (_mask_words(list(fixed), W), _mask_words([b for b, x in fixed.items() if int(x)], W))


def _csr(lists):
    ptr = np.zeros(len(lists) + 1, np.int32)
    ptr[1:] = np.cumsum([len(x) for x in lists])
    flat = np.array([y for x in lists for y in x], np.int32) if ptr[-1] else np.zeros(0, np.int32)
    return ptr, flat


def _p(a):
    return None if a is None else a.ctypes.data_as(VP)


def _a(a):
    """The address of an array's data as an int (cheaper than `_p`).  It does not keep the
    array alive: pass only arrays the caller holds in a variable."""
    return a.ctypes.data


def _i8(x):
    return np.ascontiguousarray(x, np.int8)


def _i64(x):
    return np.ascontiguousarray(x, np.int64)


def _words_in(X, W):
    X = np.ascontiguousarray(X, np.uint64)
    return X.reshape(-1, W) if X.size else np.zeros((0, W), np.uint64)


# ---- the plan of a compiled pedigree --------------------------------------------------------

def _search_frontier(cp, sbit):
    """Per depth d of cp._enum_order: the placed nodes, observed people, and bits read below d,
    plus pair ordering by deepest endpoint (for C tm_splan_new memo keys)."""
    n = int(cp.n)
    order = list(cp._enum_order)
    pos = [int(x) for x in cp._obs_pos]
    depth = [0] * n
    for d, v in enumerate(order):
        depth[v] = d
    before, done = {}, []
    for v in order:
        if pos[v] >= 0:
            before[v] = list(done)
            done.append(pos[v])
    owner = {int(b): v for v in range(n) for b in cp._unit_bits[v]}
    reads_al = [set() for _ in range(n)]
    reads_bits = [set() for _ in range(n)]
    for v in range(n):
        for sr in cp._src[v]:
            if sr[0] != OWN:
                reads_al[v].add(int(sr[1]))
            if sr[0] == BIT:
                reads_bits[v].add(int(sr[2]))
        if sbit[v] >= 0:
            reads_bits[v].add(int(sbit[v]))
    obs_depth = {pos[v]: depth[v] for v in range(n) if pos[v] >= 0}
    later_al, later_ids, later_bits = set(), set(), set()
    need_al, need_ids, need_bits = [()] * (n + 1), [()] * (n + 1), [()] * (n + 1)
    for d in range(n - 1, -1, -1):
        w = order[d]
        later_al |= reads_al[w]
        later_bits |= reads_bits[w]
        if pos[w] >= 0:
            later_ids.update(before[w])
        need_al[d] = tuple(sorted(u for u in later_al if depth[u] < d))
        need_ids[d] = tuple(sorted(j for j in later_ids if obs_depth[j] < d))
        need_bits[d] = tuple(sorted(b for b in later_bits
                                    if b not in owner or depth[owner[b]] < d))
    later = np.array([max(obs_depth[a], obs_depth[b]) for a, b in cp.pair_index], np.int64)
    pair_order = np.argsort(-later, kind='stable')
    ld = later[pair_order]
    n_below = [int(np.sum(ld >= d)) for d in range(n + 1)]
    return need_al, need_ids, need_bits, pair_order, n_below


def _flatten(cp):
    """The kernel's view of a `CompiledPedigree`: sizes and the int32 arrays of `_FIELDS`."""
    n, B = int(cp.n), int(cp.B)
    NF = int(cp.n_founder_alleles)
    a = {}
    a['src_kind'] = np.zeros((n, 2), np.int32)
    a['src_arg'] = np.zeros((n, 2), np.int32)
    a['src_bit'] = np.full((n, 2), -1, np.int32)
    a['raw'] = np.zeros((n, 2), np.int32)
    for v in range(n):
        for u in (0, 1):
            s = cp._src[v][u]
            a['src_kind'][v, u], a['src_arg'][v, u] = s[0], s[1]
            if s[0] == BIT:
                a['src_bit'][v, u] = s[2]
            a['raw'][v, u] = s[1] if s[0] == OWN else NF - 1
    lab = np.asarray(cp.labeled, bool)
    observed = np.asarray(cp.observed, np.int64)
    no = int(observed.size)
    a['obs_node'] = observed.astype(np.int32)
    a['obs_pos'] = np.full(n, -1, np.int32)
    a['obs_pos'][observed] = np.arange(no)
    a['sbit'] = np.array([(-2 if not lab[v] else cp.label_bit.get(v, -1)) for v in range(n)],
                         np.int32)
    pi = np.array(cp.pair_index, np.int32).reshape(-1, 2)
    la, lb = lab[observed][pi[:, 0]], lab[observed][pi[:, 1]]
    a['pair_a'], a['pair_b'] = pi[:, 0].copy(), pi[:, 1].copy()
    a['pair_kind'] = np.where(la & lb, 0, np.where(la, 1, np.where(lb, 2, 3))).astype(np.int32)
    a['pair_of'] = np.full((no, no), -1, np.int32)
    for p, (x, y) in enumerate(pi.tolist()):
        a['pair_of'][x, y] = p
    W = words(B)
    E = len(cp.events)
    ev = np.zeros((E, W), np.uint64)
    for k, e in enumerate(cp.events):
        m = int(e.mask)
        for w in range(W):
            ev[k, w] = np.uint64((m >> (64 * w)) & 0xFFFFFFFFFFFFFFFF)
    a['grp_bits_ptr'], a['grp_bits'] = _csr([])
    a['grp_later'] = np.zeros(0, np.int32)
    a['rw_ptr'] = np.zeros(1, np.int32)
    a['rw'] = np.zeros((0, 6), np.int32)
    a['later_ptr'], a['later_grp'] = _csr([[] for _ in range(n)])
    need_al, need_ids, need_bits, pair_order, n_below = _search_frontier(cp, a['sbit'].tolist())
    a['need_al_ptr'], a['need_al'] = _csr([list(x) for x in need_al])
    a['need_ids_ptr'], a['need_ids'] = _csr([list(x) for x in need_ids])
    a['need_bits_ptr'], a['need_bits'] = _csr([list(x) for x in need_bits])
    a['unit_ptr'], a['unit_bits'] = _csr([list(cp._unit_bits[v]) for v in range(n)])
    a['order'] = np.array(cp._enum_order, np.int32)
    a['orient_bits'] = np.array(list(cp._orient_bits), np.int32)
    a['pair_order'] = np.asarray(pair_order, np.int32)
    a['n_below'] = np.array(n_below, np.int32)
    a['targets'] = np.asarray(cp.targets, np.int32)
    sizes = dict(n=n, B=B, W=W, NF=NF, no=no, P=int(pi.shape[0]), E=E, G=0,
                 nt=int(a['targets'].size))
    return sizes, a, ev


class Plan:
    """A compiled pedigree in C memory (`plan(cp)`)."""

    def __init__(self, cp):
        lib = _require_lib()
        sz, a, ev = _flatten(cp)
        arrs = [np.ascontiguousarray(a[f], np.int32).ravel() for f in _FIELDS]
        lens = [x.size for x in arrs]
        offs = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
        blob = np.concatenate(arrs + [np.zeros(1, np.int32)]).astype(np.int32)
        hdr = np.array([sz[k] for k in ('n', 'B', 'W', 'NF', 'no', 'P', 'E', 'G', 'nt')]
                       + offs.tolist() + lens, np.int32)
        ev = ev.reshape(-1) if ev.size else np.zeros(1, np.uint64)
        self.ptr = lib.tm_plan_new(_p(hdr), _p(blob), int(blob.size), _p(ev))
        if not self.ptr:
            raise MemoryError('tm_plan_new')
        self.lib = lib
        self.W, self.P = sz['W'], sz['P']
        self.no, self.nt = sz['no'], sz['nt']
        self.nbytes = max(1, (sz['B'] + 7) // 8)
        weakref.finalize(self, lib.tm_plan_free, self.ptr)


def fits(cp):
    """True when the kernel handles states of this compiled pedigree (at most MAXW words)."""
    lib = _lib()
    return lib is not None and words(cp.B) <= lib.tm_maxw()


def plan(cp):
    return Plan(cp)


# ---- K2 ------------------------------------------------------------------------------------

def consistent(h, packed, codes):
    """(k,) bool: `StateSpace.consistent` (non-lazy) of packed states."""
    X = to_words(packed, h.W)
    ok = np.zeros(X.shape[0], np.uint8)
    if X.shape[0]:
        cd = _i8(codes)
        h.lib.tm_consistent(h.ptr, _a(X), X.shape[0], _a(cd), _a(ok))
    return ok.astype(bool)


def pair_codes(h, packed):
    """(k, P) int8: `StateSpace.pair_codes` of packed states."""
    X = to_words(packed, h.W)
    out = np.zeros((X.shape[0], h.P), np.int8)
    if X.shape[0] and h.P:
        h.lib.tm_pair_codes(h.ptr, _p(X), X.shape[0], _p(out))
    return out


def check_moves(h, src, src_idx, ev, codes, prev):
    """(k,) bool: consistent(src[src_idx] ^ event ev, codes), every source matching `prev`
    (None: `codes`); checked incrementally."""
    S = to_words(src, h.W)
    src_idx, ev = _i64(src_idx), _i64(ev)
    ok = np.zeros(src_idx.size, np.uint8)
    if src_idx.size:
        h.lib.tm_check_moves(h.ptr, _p(S), S.shape[0], _p(src_idx), _p(ev), src_idx.size,
                             _p(_i8(codes)), None if prev is None else _p(_i8(prev)), _p(ok))
    return ok.astype(bool)


def closure(h, seeds, codes, events, budget, cap):
    """`StateSpace.closure` (non-lazy): (packed states, sorted, steps, status, size);
    status 0 done, 1 over `budget` steps, 2 over `cap` states (None: no limit)."""
    S = to_words(seeds, h.W)
    events = _i64(events)
    info = np.zeros(3, np.int64)
    cd = _i8(codes)
    c = h.lib.tm_closure(h.ptr, _a(S), S.shape[0], _a(cd), _a(events), events.size,
                         -1 if budget is None else int(budget), -1 if cap is None else int(cap),
                         _a(info))
    try:
        steps, status, size = (int(x) for x in info)
        if status:
            return np.zeros((0, h.nbytes), np.uint8), steps, status, size
        out = np.empty((size, h.W), np.uint64)
        if size:
            h.lib.tm_closure_fetch_sorted(c, _p(out))
        return to_packed(out, h.nbytes), steps, 0, size
    finally:
        h.lib.tm_closure_free(c)


# ---- K1 ------------------------------------------------------------------------------------

class SearchPlan:
    """The search of one state space for its fixed bits, with the subtree memo every cursor of
    it shares."""

    def __init__(self, h, fixed):
        self.h = h
        fm, fv = fixed_words(fixed, h.W)
        self.ptr = h.lib.tm_splan_new(h.ptr, _p(fm), _p(fv))
        if _state['memo_min'] is not None:
            h.lib.tm_splan_set_min_steps(self.ptr, _state['memo_min'])
        weakref.finalize(self, h.lib.tm_splan_free, self.ptr)


class Cursor:
    """The resumable search of one code set (as `_search.SearchCursor`)."""

    def __init__(self, splan, codes):
        self.splan, self.h = splan, splan.h
        self.ptr = self.h.lib.tm_cursor_new(splan.ptr, _p(_i8(codes)))
        weakref.finalize(self, self.h.lib.tm_cursor_free, self.ptr)

    @property
    def memo_hits(self):
        """Reuses of a stored subtree so far."""
        return int(self.h.lib.tm_cursor_hits(self.ptr))

    def query(self, cap=None, max_steps=None):
        """(packed states in search order, steps, stopped: None, 'cap' or 'steps'), as
        `SearchCursor.query`."""
        info = np.zeros(2, np.int64)
        r = int(self.h.lib.tm_query(self.ptr, -1 if cap is None else int(cap),
                                    -1 if max_steps is None else int(max_steps), _p(info)))
        k = r if r >= 0 else -1 - r
        out = np.empty((k, self.h.W), np.uint64)
        if k:
            self.h.lib.tm_fetch(self.ptr, _p(out))
        return to_packed(out, self.h.nbytes), int(info[0]), (None, 'cap', 'steps')[int(info[1])]


# ---- K3 ------------------------------------------------------------------------------------

def enum_partition(h, fixed, exp_codes, self_codes, final, max_steps, max_states):
    """The plain search of a joint view (`CompiledPedigree._search` with a `Partition`): the
    states whose observed partition is `final`, with the expected pair codes `exp_codes`
    (`pair_index` order) and self codes `self_codes`, at most `max_states` of them.  Returns
    (packed states in search order, steps, stopped: 0 ran to the end, 1 at `max_states`,
    2 over `max_steps`)."""
    fm, fv = fixed_words(fixed, h.W)
    si = None if self_codes is None else _i8(self_codes)
    cl = list(final.classes)
    fl = np.array([len(g) for g in cl], np.int32)
    fc = np.array([c for g in cl for c in g], np.int32)
    if fc.size == 0:
        fc = np.zeros(1, np.int32)
    info = np.zeros(3, np.int64)
    e = h.lib.tm_enum(h.ptr, _p(fm), _p(fv), _p(_i8(exp_codes)), _p(si), _p(fc), _p(fl),
                      fl.size, int(max_steps), int(max_states), _p(info))
    try:
        k = int(info[2])
        out = np.empty((k, h.W), np.uint64)
        if k:
            h.lib.tm_enum_fetch(e, _p(out))
        return to_packed(out, h.nbytes), int(info[0]), int(info[1])
    finally:
        h.lib.tm_enum_free(e)


# ---- K4 ------------------------------------------------------------------------------------

class ClassTable:
    """The key -> class id table of one `_lumped._Classes` (its slot codes and key bits)."""

    def __init__(self, h, slot_codes, keybits):
        self.h = h
        sc = np.ascontiguousarray(slot_codes, np.int32)
        kb = np.ascontiguousarray(keybits, np.int32)
        self._keep = (sc, kb)
        self.ptr = h.lib.tm_ctab_new(h.ptr, _p(sc), _p(kb) if kb.size else None, kb.size)
        weakref.finalize(self, h.lib.tm_ctab_free, self.ptr)

    def neighbors(self, packed, ev, chunk, count):
        """K9: (ids (k, len(ev)), packed states of the classes created, in creation order) of
        every event `ev` applied to every state, as `_Classes.ids(unique(candidates))[inv]`.
        `count(n)` is called with the number of distinct candidates before any class is
        created (it may raise: then nothing is created)."""
        X = to_words(packed, self.h.W)
        ev = _i64(ev)
        k = X.shape[0]
        info = np.zeros(1, np.int64)
        b = self.h.lib.tm_nb_new(self.ptr, self.h.ptr, _p(X), k, _p(ev), ev.size, _p(info))
        try:
            nu = int(info[0])
            count(nu)
            ids = np.empty(k * ev.size, np.int64)
            new = np.empty((max(nu, 1), self.h.W), np.uint64)
            nn = int(self.h.lib.tm_nb_ids(b, self.ptr, int(chunk), _p(ids), _p(new))) \
                if k * ev.size else 0
            return ids.reshape(k, ev.size), to_packed(new[:nn], self.h.nbytes)
        finally:
            self.h.lib.tm_nb_free(b)

    def ids(self, packed, chunk):
        """(ids (k,), new (m,)): `_Classes.ids` of packed states (-1 invalid), and the index
        into `packed` of the first state of each class created, in creation order."""
        X = to_words(packed, self.h.W)
        k = X.shape[0]
        ids = np.empty(k, np.int64)
        new = np.empty(max(k, 1), np.int64)
        nn = int(self.h.lib.tm_class_ids(self.ptr, self.h.ptr, _p(X), k, int(chunk), _p(ids),
                                         _p(new))) if k else 0
        return ids, new[:nn]


# ---- K5-K7 (TM-7) ------------------------------------------------------------------------------

def unique(packed):
    """(sorted distinct rows, first occurrence (nu,), inverse (k,)): `StateSpace.unique` of
    packed rows (byte order, as their void view sorts)."""
    lib = _lib()
    P = np.asarray(packed, np.uint8)
    k, nb = P.shape
    W = words(8 * nb)
    X = to_words(P, W)
    U = np.empty((k, W), np.uint64)
    first = np.empty(k, np.int64)
    inv = np.empty(k, np.int64)
    nu = int(lib.tm_unique(_p(X), k, W, _p(U), _p(first), _p(inv)))
    return to_packed(U[:nu], nb), first[:nu], inv


def mapidx(h, packed, act, ev_base, ev_orient):
    """(k, len(act)) int64: `_Runner._mapidx(packed)[:, act]`, in the same (Fortran) memory
    order as that column selection, so that reductions over its rows round the same."""
    X = to_words(packed, h.W)
    act = _i64(act)
    out = np.empty((act.size, X.shape[0]), np.int64)
    if out.size:
        eb = np.ascontiguousarray(ev_base, np.int32)
        eo = np.ascontiguousarray(ev_orient, np.int32)
        h.lib.tm_mapidx(h.ptr, _a(X), X.shape[0], _a(act), act.size, _a(eb), _a(eo), _a(out))
    return out.T


def flip_entries(h, S, act):
    """(rows, cols, q) of the hidden-move generator's off-diagonal entries of the sorted set
    S: per event act[q] in turn, each state whose flip is in S, in index order."""
    X = to_words(S, h.W)
    act = _i64(act)
    n = X.shape[0]
    m = n * act.size
    rows, cols, qs = (np.empty(m, np.int64) for _ in range(3))
    ne = int(h.lib.tm_flip_entries(h.ptr, _a(X), n, _a(act), act.size, _a(rows), _a(cols),
                                   _a(qs))) if m else 0
    return rows[:ne], cols[:ne], qs[:ne]


def jump(h, src, act, ev_base, ev_orient, rates, codes, prev):
    """The breakpoint step's bookkeeping (`_Runner._jump`): (number of distinct candidates,
    the consistent ones sorted (packed), entry rows, cols, data)."""
    S = to_words(src, h.W)
    act = _i64(act)
    info = np.zeros(3, np.int64)
    eb = np.ascontiguousarray(ev_base, np.int32)
    eo = np.ascontiguousarray(ev_orient, np.int32)
    rt = np.ascontiguousarray(rates, np.float64)
    cd, pv = _i8(codes), _i8(prev)
    j = h.lib.tm_jump(h.ptr, _a(S), S.shape[0], _a(act), act.size, _a(eb), _a(eo), _a(rt),
                      _a(cd), _a(pv), _a(info))
    try:
        nu, nok, ne = (int(x) for x in info)
        out = np.empty((nok, h.W), np.uint64)
        rows, cols = np.empty(ne, np.int64), np.empty(ne, np.int64)
        data = np.empty(ne, np.float64)
        if nok or ne:
            h.lib.tm_jump_fetch(j, _a(out), _a(rows), _a(cols), _a(data))
        return nu, to_packed(out, h.nbytes), rows, cols, data
    finally:
        h.lib.tm_jump_free(j)


def canon_rows(h, packed, S):
    """(k, S) int16: the canonical slot labels of `StateSpace.configurations` (each slot
    labeled by the first slot with its founder id; observed people's slots, then the
    targets'), for a compiled pedigree without links (K4's row builder, part 0)."""
    X = to_words(packed, h.W)
    k = X.shape[0]
    rows = np.empty((k, S), np.int16)
    valid = np.empty(max(k, 1), np.uint8)
    if k:
        h.lib.tm_class_rows(h.ptr, _a(X), k, None, 0, _a(rows), _a(valid))
    return rows


# ---- K10 (TM-7) --------------------------------------------------------------------------------

class Generator:
    """A hidden-move generator A = O - diag(L) (O symmetric, nonnegative, from COO entries;
    L each state's total rate) whose `expm(x)` is exp(A) x by uniformization (K10)."""

    def __init__(self, lib, n, rows, cols, w, L, uexp_tail=1e-18):
        self.lib, self.n = lib, int(n)
        self.uexp_tail = float(uexp_tail)
        rows, cols = _i64(rows), _i64(cols)
        w = np.ascontiguousarray(w, np.float64)
        ne = rows.size
        self.ptr = np.empty(self.n + 1, np.int64)
        self.idx = np.empty(ne, np.int64)
        self.dat = np.empty(ne, np.float64)
        self.L = np.ascontiguousarray(L, np.float64)
        lib.tm_coo_csr(self.n, ne, _a(rows), _a(cols), _a(w), _a(self.ptr), _a(self.idx),
                       _a(self.dat))
        self._args = (_a(self.ptr), _a(self.idx), _a(self.dat), _a(self.L))

    @classmethod
    def from_csr(cls, lib, ptr, idx, dat, L, uexp_tail=1e-18):
        g = cls.__new__(cls)
        g.lib, g.n = lib, int(L.shape[0])
        g.uexp_tail = float(uexp_tail)
        g.ptr, g.idx, g.dat, g.L = ptr, idx, dat, L
        g._args = (_a(ptr), _a(idx), _a(dat), _a(L))
        return g

    def expm(self, x):
        x = np.ascontiguousarray(x, np.float64)
        y = np.empty_like(x)
        if self.uexp_tail == 1e-18:
            self.lib.tm_uexp(self.n, *self._args, _a(x), _a(y), 1)
        else:
            self.lib.tm_uexp_tol(self.n, *self._args, _a(x), _a(y), 1, self.uexp_tail)
        return y

    def expm_io(self, in_idx, v, out_idx):
        """y = exp(A) x with x zero but x[in_idx] = v; returns y[out_idx]."""
        v = np.ascontiguousarray(v, np.float64)
        out = np.empty(out_idx.size, np.float64)
        if self.uexp_tail == 1e-18:
            self.lib.tm_uexp_io(self.n, *self._args, in_idx.size, _a(in_idx), _a(v), out_idx.size,
                                _a(out_idx), _a(out))
        else:
            self.lib.tm_uexp_io_tol(self.n, *self._args, in_idx.size, _a(in_idx), _a(v),
                                    out_idx.size, _a(out_idx), _a(out), self.uexp_tail)
        return out


def hidden(h, src, codes, act, ev_base, ev_orient, lens, budget, cap, uexp_tail=1e-18):
    """A whole hidden step (K11, `_Runner._hidden` without links): (steps, status, size,
    sorted closure (packed), its `Generator`, the sources' indices in it, any non-finite
    rate).  status as `closure`; on a nonzero status the rest is None."""
    S = to_words(src, h.W)
    act = _i64(act)
    eb = np.ascontiguousarray(ev_base, np.int32)
    eo = np.ascontiguousarray(ev_orient, np.int32)
    ln = np.ascontiguousarray(lens, np.float64)
    cd = _i8(codes)
    info = np.zeros(4, np.int64)
    H = h.lib.tm_hidden(h.ptr, _a(S), S.shape[0], _a(cd), _a(act), act.size, _a(eb), _a(eo),
                        _a(ln), -1 if budget is None else int(budget),
                        -1 if cap is None else int(cap), _a(info))
    steps, status, size, bad = (int(x) for x in info)
    if status:
        return steps, status, size, None, None, None, bool(bad)
    try:
        n, ne = size, int(h.lib.tm_hidden_ne(H))
        X = np.empty((n, h.W), np.uint64)
        ptr = np.empty(n + 1, np.int64)
        idx = np.empty(ne, np.int64)
        dat = np.empty(ne, np.float64)
        L = np.empty(n, np.float64)
        sidx = np.empty(S.shape[0], np.int64)
        h.lib.tm_hidden_fetch(H, _a(X), _a(ptr), _a(idx), _a(dat), _a(L), _a(sidx))
    finally:
        h.lib.tm_hidden_free(H)
    return (steps, 0, size, to_packed(X, h.nbytes),
            Generator.from_csr(h.lib, ptr, idx, dat, L, uexp_tail=uexp_tail),
            sidx, bool(bad))


# ---- K12 (TM-7) --------------------------------------------------------------------------------

def prune(a, level, rtol, atol, beam_k=None):
    """`_Runner._prune`'s decision: (kept indices, increasing; dropped mass), matching the
    tie-group specification (including optional `beam_k` live-state cap)."""
    lib = _require_lib()
    a = np.ascontiguousarray(a, np.float64)
    keep = np.empty(a.size, np.int64)
    dr = np.zeros(1)
    bk = 0 if (beam_k is None or int(beam_k) <= 0) else int(beam_k)
    if bk:
        nk = int(lib.tm_prune_beam(_a(a), a.size, float(level), bk, float(rtol), float(atol),
                                   _a(keep), _a(dr)))
    else:
        nk = int(lib.tm_prune(_a(a), a.size, float(level), float(rtol), float(atol), _a(keep),
                              _a(dr)))
    return keep[:nk], float(dr[0])


# ---- K13-K14 (FALC-E2) -------------------------------------------------------------------------

def run_chain_c(h, splan, K, J, n_maps, itv, pos, codes, tr_kind, tr_lo, tr_hi, cum, rates,
                ev_base, ev_orient, ev_free, evid_ptr, evid_b, evid_o, evid_pr,
                const_bits, const_tab, log_prior, k0, root_packed,
                max_live, max_steps, start_steps, closure_cap, steps_so_far,
                prune_level, tie_rtol, tie_atol, fail_on_contra,
                uexp_tail=1e-18, beam_k=None):
    """Fused no-link exact chain in C (`tm_run_chain`).  Returns a dict with status, scalars,
    and flat arrays (all_words, all_post, site_off, msgL0, msgR0, rpos) on status == 0."""
    itv = np.ascontiguousarray(itv, np.int32)
    pos = np.ascontiguousarray(pos, np.float64)
    codes = np.ascontiguousarray(codes, np.int8)
    tr_kind = np.ascontiguousarray(tr_kind, np.int8)
    tr_lo = np.ascontiguousarray(tr_lo, np.float64)
    tr_hi = np.ascontiguousarray(tr_hi, np.float64)
    cum = np.ascontiguousarray(cum, np.float64)
    rates = np.ascontiguousarray(rates, np.float64)
    ev_base = np.ascontiguousarray(ev_base, np.int32)
    ev_orient = np.ascontiguousarray(ev_orient, np.int32)
    ev_free = np.ascontiguousarray(ev_free, np.uint8)
    evid_ptr = np.ascontiguousarray(evid_ptr, np.int32)
    evid_b = np.ascontiguousarray(evid_b, np.int32)
    evid_o = np.ascontiguousarray(evid_o, np.int32)
    evid_pr = np.ascontiguousarray(evid_pr, np.float64)
    const_bits = np.ascontiguousarray(const_bits, np.int32)
    const_tab = np.ascontiguousarray(const_tab, np.float64)
    root_words = to_words(root_packed, h.W)
    n_root = int(root_words.shape[0])
    # ensure non-empty dummy buffers for zero-length arrays
    _z8 = np.zeros(1, np.int8)
    _z32 = np.zeros(1, np.int32)
    _zf = np.zeros(1, np.float64)
    ptr = h.lib.tm_run_chain(
        h.ptr, splan.ptr, int(K), int(J), int(n_maps),
        _a(itv), _a(pos),
        _a(codes) if codes.size else _a(_z8),
        _a(tr_kind) if tr_kind.size else _a(_z8),
        _a(tr_lo) if tr_lo.size else _a(_zf),
        _a(tr_hi) if tr_hi.size else _a(_zf),
        _a(cum) if cum.size else _a(_zf),
        _a(rates) if rates.size else _a(_zf),
        _a(ev_base) if ev_base.size else _a(_z32),
        _a(ev_orient) if ev_orient.size else _a(_z32),
        _a(ev_free) if ev_free.size else _a(_z8),
        _a(evid_ptr),
        _a(evid_b) if evid_b.size else _a(_z32),
        _a(evid_o) if evid_o.size else _a(_z32),
        _a(evid_pr) if evid_pr.size else _a(_zf),
        int(const_bits.size),
        _a(const_bits) if const_bits.size else _a(_z32),
        _a(const_tab) if const_tab.size else _a(_zf),
        float(log_prior), int(k0), n_root, _a(root_words),
        int(max_live), int(max_steps), int(start_steps), int(closure_cap), int(steps_so_far),
        float(prune_level), float(tie_rtol), float(tie_atol), int(bool(fail_on_contra)),
        float(uexp_tail), 0 if (beam_k is None or int(beam_k) <= 0) else int(beam_k),
    )
    try:
        iinfo = np.zeros(8, np.int64)
        dinfo = np.zeros(4, np.float64)
        h.lib.tm_chain_meta(ptr, _a(iinfo), _a(dinfo))
        status = int(iinfo[0])
        out = dict(
            status=status,
            steps=int(iinfo[1]),
            max_live=int(iinfo[2]),
            restarts=int(iinfo[3]),
            total_states=int(iinfo[4]),
            err_int0=int(iinfo[5]),
            err_int1=int(iinfo[6]),
            n_rpos=int(iinfo[7]),
            log_z=float(dinfo[0]),
            discarded=float(dinfo[1]),
            err_d0=float(dinfo[2]),
            err_d1=float(dinfo[3]),
        )
        if status == 0:
            tot = out['total_states']
            nrp = out['n_rpos']
            site_off = np.empty(int(K) + 1, np.int64)
            all_words = np.empty((tot, h.W), np.uint64)
            all_post = np.empty(tot, np.float64)
            msgL0 = np.empty(n_root, np.float64)
            msgR0 = np.empty(n_root, np.float64)
            rpos = np.empty((nrp, 2), np.float64)
            h.lib.tm_chain_fetch(
                ptr, _a(site_off),
                _a(all_words) if tot else _a(_z32),
                _a(all_post) if tot else _a(_zf),
                _a(msgL0) if n_root else _a(_zf),
                _a(msgR0) if n_root else _a(_zf),
                _a(rpos) if nrp else _a(_zf),
            )
            out['site_off'] = site_off
            out['all_words'] = all_words
            out['all_post'] = all_post
            out['msgL0'] = msgL0
            out['msgR0'] = msgR0
            out['rpos'] = [(float(rpos[i, 0]), float(rpos[i, 1])) for i in range(nrp)]
        return out
    finally:
        h.lib.tm_chain_free(ptr)


def label_post(all_words, all_post, site_off, W, bb, ob):
    """(len(bb), K) float64: P(bit b ^ bit o == 1) across sites from u64 live states."""
    K = int(site_off.size) - 1
    bb = np.ascontiguousarray(bb, np.int32)
    ob = np.ascontiguousarray(ob, np.int32)
    out = np.empty((bb.size, K), np.float64)
    if bb.size and K:
        all_words = np.ascontiguousarray(all_words, np.uint64)
        all_post = np.ascontiguousarray(all_post, np.float64)
        site_off = np.ascontiguousarray(site_off, np.int64)
        _lib().tm_label_post(_a(all_words), _a(all_post), _a(site_off), K, int(W),
                             bb.size, _a(bb), _a(ob), _a(out))
    return out


def extract_configs(h, all_words, all_post, site_off, obs_kind, min_weight,
                    max_cum_mass=1.0, renormalize=False):
    """Extract canonical integer configuration tables across all K sites directly from u64
    live states (no links): returns (cfg_ncls, cfg_slots, site_ptr, site_cid, site_w, dropped)."""
    K = int(site_off.size) - 1
    obs_kind = np.ascontiguousarray(obs_kind, np.int8)
    all_words = np.ascontiguousarray(all_words, np.uint64)
    all_post = np.ascontiguousarray(all_post, np.float64)
    site_off = np.ascontiguousarray(site_off, np.int64)
    info = np.zeros(2, np.int64)
    dropped = np.zeros(1, np.float64)
    _z8 = np.zeros(1, np.int8)
    _z64 = np.zeros(1, np.uint64)
    _zf = np.zeros(1, np.float64)
    mcm = 1.0 if max_cum_mass is None else float(max_cum_mass)
    ptr = h.lib.tm_extract_configs(
        h.ptr,
        _a(all_words) if all_words.size else _a(_z64),
        _a(all_post) if all_post.size else _a(_zf),
        _a(site_off), K,
        _a(obs_kind) if obs_kind.size else _a(_z8),
        float(min_weight), mcm, int(bool(renormalize)), _a(info), _a(dropped),
    )
    try:
        n_cfg, tot_kept = int(info[0]), int(info[1])
        S = 2 * h.no + 2 * h.nt
        cfg_ncls = np.empty(n_cfg, np.int32)
        cfg_slots = np.empty((n_cfg, S), np.int16)
        site_ptr = np.empty(K + 1, np.int64)
        site_cid = np.empty(tot_kept, np.int64)
        site_w = np.empty(tot_kept, np.float64)
        _z16 = np.zeros(1, np.int16)
        _z32 = np.zeros(1, np.int32)
        _z64i = np.zeros(1, np.int64)
        h.lib.tm_extract_configs_fetch(
            ptr, K,
            _a(cfg_ncls) if n_cfg else _a(_z32),
            _a(cfg_slots) if (n_cfg and S) else _a(_z16),
            _a(site_ptr),
            _a(site_cid) if tot_kept else _a(_z64i),
            _a(site_w) if tot_kept else _a(_zf),
        )
        return cfg_ncls, cfg_slots, site_ptr, site_cid, site_w, float(dropped[0])
    finally:
        h.lib.tm_extract_configs_free(ptr)


# ---- K15 exact C port of LumpedRunner ----------------------------------------------------------

_SAMPLE_CB_TYPE = C.CFUNCTYPE(None, C.c_int64, C.c_int64, C.POINTER(C.c_int64))


def run_lumped_c(h, hj, splan, fixed, slot_codes, keybits, ev,
                 K, J, n_maps, itv, pos, codes, tr_kind, tr_lo, tr_hi, cum, rates,
                 root_cands, ev_base, ev_orient, ev_free,
                 evid_ptr, evid_b, evid_o, evid_pr,
                 const_bits, const_tab, log_prior,
                 max_live, max_steps, start_steps, closure_cap, beam_k,
                 lump_seed, lump_enum, lump_enum_steps, lump_samples,
                 lump_max_steps, lump_root_cap,
                 lump_fsp_tol, prune_level, tie_rtol, tie_atol, uexp_tail,
                 fail_on_contra, rng, B):
    """Exact C port of `LumpedRunner.run()` (mode='config', no links, no WINDOW/MASKED)."""
    fm, fv = fixed_words(fixed, h.W)
    sc = np.ascontiguousarray(slot_codes, np.int32)
    kb = np.ascontiguousarray(keybits, np.int32)
    ev = np.ascontiguousarray(ev, np.int64)
    itv = np.ascontiguousarray(itv, np.int32)
    pos = np.ascontiguousarray(pos, np.float64)
    codes = np.ascontiguousarray(codes, np.int8)
    tr_kind = np.ascontiguousarray(tr_kind, np.int8)
    tr_lo = np.ascontiguousarray(tr_lo, np.float64)
    tr_hi = np.ascontiguousarray(tr_hi, np.float64)
    cum = np.ascontiguousarray(cum, np.float64)
    rates = np.ascontiguousarray(rates, np.float64)
    root_cands = np.ascontiguousarray(root_cands, np.int64)
    ev_base = np.ascontiguousarray(ev_base, np.int32)
    ev_orient = np.ascontiguousarray(ev_orient, np.int32)
    ev_free = np.ascontiguousarray(ev_free, np.uint8)
    evid_ptr = np.ascontiguousarray(evid_ptr, np.int32)
    evid_b = np.ascontiguousarray(evid_b, np.int32)
    evid_o = np.ascontiguousarray(evid_o, np.int32)
    evid_pr = np.ascontiguousarray(evid_pr, np.float64)
    const_bits = np.ascontiguousarray(const_bits, np.int32)
    const_tab = np.ascontiguousarray(const_tab, np.float64)
    _z8 = np.zeros(1, np.int8)
    _z32 = np.zeros(1, np.int32)
    _z64 = np.zeros(1, np.int64)
    _zf = np.zeros(1, np.float64)

    def _sample_cb(n, w, out_p):
        idx = np.ascontiguousarray(np.sort(rng.choice(int(n), int(w), replace=False)), dtype=np.int64)
        C.memmove(out_p, idx.ctypes.data, int(w) * 8)

    cb = _SAMPLE_CB_TYPE(_sample_cb)
    cb_ptr = C.cast(cb, VP)
    ptr = h.lib.tm_run_lumped(
        h.ptr, hj.ptr, splan.ptr, _a(fm), _a(fv),
        _a(sc) if sc.size else _a(_z32),
        _a(kb) if kb.size else _a(_z32), int(kb.size),
        _a(ev) if ev.size else _a(_z64), int(ev.size),
        int(K), int(J), int(n_maps),
        _a(itv), _a(pos),
        _a(codes) if codes.size else _a(_z8),
        _a(tr_kind) if tr_kind.size else _a(_z8),
        _a(tr_lo) if tr_lo.size else _a(_zf),
        _a(tr_hi) if tr_hi.size else _a(_zf),
        _a(cum) if cum.size else _a(_zf),
        _a(rates) if rates.size else _a(_zf),
        _a(root_cands) if root_cands.size else _a(_z64), int(root_cands.size),
        _a(ev_base) if ev_base.size else _a(_z32),
        _a(ev_orient) if ev_orient.size else _a(_z32),
        _a(ev_free) if ev_free.size else _a(_z8),
        _a(evid_ptr),
        _a(evid_b) if evid_b.size else _a(_z32),
        _a(evid_o) if evid_o.size else _a(_z32),
        _a(evid_pr) if evid_pr.size else _a(_zf),
        int(const_bits.size),
        _a(const_bits) if const_bits.size else _a(_z32),
        _a(const_tab) if const_tab.size else _a(_zf),
        float(log_prior),
        int(max_live), int(max_steps), int(start_steps), int(closure_cap),
        0 if (beam_k is None or int(beam_k) <= 0) else int(beam_k),
        int(lump_seed), int(lump_enum), int(lump_enum_steps), int(lump_samples),
        int(lump_max_steps), int(lump_root_cap),
        float(lump_fsp_tol), float(prune_level), float(tie_rtol), float(tie_atol),
        float(uexp_tail), int(bool(fail_on_contra)), cb_ptr,
    )
    try:
        iinfo = np.zeros(19, np.int64)
        dinfo = np.zeros(6, np.float64)
        h.lib.tm_lumped_meta(ptr, _a(iinfo), _a(dinfo))
        status = int(iinfo[0])
        ntried = int(iinfo[10])
        tried_arr = np.empty((ntried, 3), np.int64)
        stop_map = (None, 'cap', 'steps', 'cap')
        out = dict(
            status=status,
            steps=int(iinfo[1]),
            max_live=int(iinfo[2]),
            restarts=int(iinfo[3]),
            total_states=int(iinfo[4]),
            err_int0=int(iinfo[5]),
            err_int1=int(iinfo[6]),
            n_rpos=int(iinfo[7]),
            j0=int(iinfo[8]),
            n_root=int(iinfo[9]),
            n_classes=int(iinfo[11]),
            n_profiled=int(iinfo[12]),
            n_sampled=int(iinfo[13]),
            max_enum=int(iinfo[14]),
            c_steps=int(iinfo[15]),
            n_balance=int(iinfo[16]),
            n_guess=int(iinfo[17]),
            root_truncated=bool(iinfo[18]),
            log_z=float(dinfo[0]),
            discarded=float(dinfo[1]),
            err_d0=float(dinfo[2]),
            err_d1=float(dinfo[3]),
            fsp_lost=float(dinfo[4]),
            ls_sum=float(dinfo[5]),
        )
        if status == 0:
            tot = out['total_states']
            n_root = out['n_root']
            nrp = out['n_rpos']
            site_off = np.empty(int(K) + 1, np.int64)
            all_words = np.empty((tot, h.W), np.uint64)
            all_post = np.empty(tot, np.float64)
            all_bm = np.empty((tot, int(B)), np.float64)
            msgL0 = np.empty(n_root, np.float64)
            msgR0 = np.empty(n_root, np.float64)
            rpos = np.empty((nrp, 2), np.float64)
            h.lib.tm_lumped_fetch(
                ptr, _a(site_off),
                _a(all_words) if tot else _a(_z64),
                _a(all_post) if tot else _a(_zf),
                _a(all_bm) if (tot and B) else _a(_zf),
                _a(msgL0) if n_root else _a(_zf),
                _a(msgR0) if n_root else _a(_zf),
                _a(rpos) if nrp else _a(_zf),
                _a(tried_arr) if ntried else _a(_z64),
            )
            out['site_off'] = site_off
            out['all_words'] = all_words
            out['all_post'] = all_post
            out['all_bm'] = all_bm
            out['msgL0'] = msgL0
            out['msgR0'] = msgR0
            out['rpos'] = [(float(rpos[i, 0]), float(rpos[i, 1])) for i in range(nrp)]
        elif ntried:
            h.lib.tm_lumped_fetch(
                ptr, _a(_z64), _a(_z64), _a(_zf), _a(_zf), _a(_zf), _a(_zf), _a(_zf),
                _a(tried_arr),
            )
        out['tried'] = [(int(tried_arr[i, 0]), int(tried_arr[i, 1]), stop_map[int(tried_arr[i, 2])])
                        for i in range(ntried)]
        return out
    finally:
        h.lib.tm_lumped_free(ptr)
