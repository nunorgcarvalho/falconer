#!/usr/bin/env python3
"""falconer.fam_impute.transmission, stage B speedups (D-0110): exactness of the fast paths.

Checks:
  * the memoized, resumable search (`_search`, `StateSpace(memo=True)`) gives the plain
    search's states, order, steps and stop reason for every (cap, max_steps) query, in any
    order of queries on one state space (cursor resumption, the memo shared across code sets),
    and the memo is reused;
  * incremental move checks (`StateSpace.consistent_moves`, `_moves`) equal the full check,
    for closure moves and for breakpoint moves whose codes change, including pairs constrained
    only in the next interval; with and without links;
  * the chain with every fast path on (incremental checks forced on every block) equals the
    reference (plain search, full checks) in every output, both probe policies;
  * lazy probes (`ChainOptions.probes='lazy'`): no probes and the same output on input with
    no impossible interval; on a contradiction case, one rerun and the same output as
    probes='all' except the step count; on_contradiction='fail' raises the same error.
Simulated data only.

    python3 tests/api/test_transmission_speedups.py        (or: pytest tests/api)
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.fam_impute.transmission._states import StateSpace  # noqa: E402
from falconer.fam_impute.transmission import _kernel  # noqa: E402
from falconer.fam_impute.transmission._track import Track  # noqa: E402
from falconer.fam_impute.transmission._chain import (ChainSpec, ChainOptions, run_chain,  # noqa: E402
                                                     ChainError)


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(os.path.dirname(os.path.abspath(__file__)), fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tc = _load('tm2_chain_tests', 'test_transmission_chain.py')
tl = _load('tm2c_link_tests', 'test_transmission_links.py')


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


def chain_cases():
    """(name, compiled pedigree, labeled) of the chain tests' families."""
    out = []
    for name, kw, labeled, switch, unor, ratio in tc.FAMILIES:
        P, tg = tc.proto(**kw)
        out.append((name, tc.compiled(P, tg, labeled, unoriented=[tuple(tg)] if unor else ()),
                    switch))
    P, tg = tc.proto(nkids=2, mat='cousin', pat='aunt', lab=True)
    out.append(('cousin and aunt, phased', tc.compiled(P, tg, True), 0.005))
    return out


def code_sets(sp, rng, n=12):
    """Pair codes to query: those of random states, the same with pairs unconstrained, and
    codes no state matches."""
    cp = sp.cp
    states = [int(x) for x in rng.integers(0, 2 ** cp.B, size=n)] if cp.B else [0]
    C = sp.pair_codes(sp.pack_ints(states)).astype(np.int64)
    out = [c for c in C]
    for c in C[:4]:
        d = c.copy()
        d[rng.random(d.size) < 0.3] = -1
        out.append(d)
    if sp.n_pairs:
        imp = C[0].copy()
        imp[:] = 15 if cp.labeled[cp.observed].all() else 2
        out.append(imp)
    return out


# ---- the memoized search ------------------------------------------------------------------------

def test_search_cursor_exact():
    """Every query of the memoized cursor equals the plain search, in a shuffled order of
    queries on one state space; the memo is reused across code sets.  The C kernel's memo
    stores only subtrees of at least `_kernel.memo_min()` steps, which these small pedigrees
    never reach, so this test stores every subtree to see the memo reused."""
    with _kernel.memo_min(0):
        _search_cursor_exact()


def _search_cursor_exact():
    rng = np.random.default_rng(11)
    hits = 0
    for name, cp, _ in chain_cases():
        ref = StateSpace(cp, memo=False)
        fast = StateSpace(cp)
        sets = code_sets(ref, rng)
        queries = [(i, cap, ms) for i in range(len(sets))
                   for cap in (None, 0, 1, 3) for ms in (None, 1, 7, 40, 500)]
        rng.shuffle(queries)
        for i, cap, ms in queries:
            a = ref.start(sets[i], cap=cap, max_steps=ms)
            b = fast.start(sets[i], cap=cap, max_steps=ms)
            assert np.array_equal(a[0], b[0]), (name, i, cap, ms)
            assert a[1] == b[1] and a[2] == b[2], (name, i, cap, ms, a[1:], b[1:])
        hits += sum(c.memo_hits for c in fast._cursors.values())
    assert hits > 0


def test_search_cursor_links_and_fixed():
    """The same with links (lazy or not) and with fixed bits."""
    rng = np.random.default_rng(12)
    for c in tl.cases():
        cp = tl.compile_case(c)
        for lazy in (False, True):
            ref, fast = StateSpace(cp, lazy=lazy, memo=False), StateSpace(cp, lazy=lazy)
            for codes in code_sets(ref, rng, 6):
                for cap, ms in ((None, None), (1, None), (None, 5), (2, 30)):
                    a = ref.start(codes, cap=cap, max_steps=ms)
                    b = fast.start(codes, cap=cap, max_steps=ms)
                    assert np.array_equal(a[0], b[0]) and a[1:] == b[1:], (c[0], lazy)
    for name, cp, _ in chain_cases():
        if not cp.label_bit:
            continue
        fixed = {b: k % 2 for k, b in enumerate(sorted(cp.label_bit.values()))}
        ref, fast = StateSpace(cp, fixed, memo=False), StateSpace(cp, fixed)
        for codes in code_sets(ref, rng, 6):
            a, b = ref.start(codes), fast.start(codes)
            assert np.array_equal(a[0], b[0]) and a[1:] == b[1:], name
    assert raises(ValueError, StateSpace(chain_cases()[0][1]).start, [0])


# ---- incremental move checks --------------------------------------------------------------------

def _moves(sp, src, rng, k=400):
    """Random single-event moves from src: (src_idx, cand, ev)."""
    E = sp.event_masks.shape[0]
    si = rng.integers(0, src.shape[0], size=k)
    ev = rng.integers(0, E, size=k)
    return si, src[si] ^ sp.event_masks[ev], ev


def check_moves(sp, rng):
    sp.incremental_min = 0
    ref = StateSpace(sp.cp, sp.fixed, lazy=sp.lazy, incremental=False)
    if not sp.event_masks.shape[0]:
        return 0
    n = 0
    for codes in code_sets(sp, rng, 8):
        src, _, _ = sp.start(codes, cap=50)
        if not src.shape[0]:
            continue
        si, cand, ev = _moves(sp, src, rng)
        # closure moves: the sources match the codes
        assert np.array_equal(sp.consistent_moves(src, si, cand, ev, codes),
                              ref.consistent(cand, codes))
        # breakpoint moves: the next codes are another state's, with some pairs constrained
        # only now and some only before
        for nxt in code_sets(sp, rng, 4):
            prev = codes.copy()
            prev[rng.random(prev.size) < 0.2] = -1
            got = sp.consistent_moves(src, si, cand, ev, nxt, prev=prev)
            assert np.array_equal(got, ref.consistent(cand, nxt))
            n += int(got.sum())
    return n


def test_incremental_moves_exact():
    """consistent_moves equals the full check, with and without changed codes, links and
    fixed bits."""
    rng = np.random.default_rng(13)
    accepted = 0
    for name, cp, _ in chain_cases():
        accepted += check_moves(StateSpace(cp), rng)
    for c in tl.cases():
        accepted += check_moves(StateSpace(tl.compile_case(c), lazy=False), rng)
    assert accepted > 0


def test_closure_exact():
    """closure with incremental checks forced on gives the same set and steps."""
    rng = np.random.default_rng(14)
    for name, cp, _ in chain_cases():
        ref = StateSpace(cp, incremental=False)
        fast = StateSpace(cp)
        fast.incremental_min = 0
        ev = np.arange(len(cp.events))
        for codes in code_sets(ref, rng, 6):
            seeds, _, _ = ref.start(codes, cap=3)
            if not seeds.shape[0]:
                continue
            a, b = ref.closure(seeds, codes, ev), fast.closure(seeds, codes, ev)
            assert np.array_equal(a[0], b[0]) and a[1] == b[1], name


# ---- the chain ----------------------------------------------------------------------------------

def _spec(cp, switch, memo, incremental, L=200.0):
    spec = tc.make_spec(cp, L=L, switch=switch)
    spec.sp = StateSpace(cp, memo=memo, incremental=incremental)
    spec.sp.incremental_min = 0
    return spec


def same_result(a, b, steps=True):
    """Whether two ChainResults are equal in every output (NaN-aware)."""
    if a.pos.shape != b.pos.shape or not np.array_equal(a.pos, b.pos):
        return False
    if not np.array_equal(a.interval, b.interval):
        return False
    for x, y in zip(a.live, b.live):
        if not np.array_equal(x, y):
            return False
    for x, y in zip(a.post, b.post):
        if not np.allclose(x, y, rtol=1e-12, atol=0, equal_nan=True):
            return False
    if not np.isclose(a.log_z, b.log_z, rtol=1e-12, atol=0):
        return False
    if a.orientation.keys() != b.orientation.keys() or a.log_z_const.keys() != b.log_z_const.keys():
        return False
    da, db = dict(a.diagnostics), dict(b.diagnostics)
    for d in (da, db):
        d.pop('discarded')
        if not steps:
            d.pop('steps')
            d.pop('reruns')
    return da == db and np.isclose(a.diagnostics['discarded'], b.diagnostics['discarded'],
                                   rtol=1e-9, atol=1e-15)


def contradiction_track(sp, tr):
    """The track with two intervals no state matches (as the chain tests' restart case)."""
    imp = 15 if sp.cp.labeled[sp.cp.observed].all() else 2
    codes = tr.codes.copy()
    codes[tr.J // 2] = imp
    codes[0] = imp
    return Track.manual('1', tr.start, tr.end, codes, kind=np.r_[tr.kind], kmax=tr.kmax)


def test_chain_fast_paths_exact():
    """The chain with the memoized search and incremental checks (on every block) equals the
    reference in every output, step counts included, under both probe policies, with
    impossible intervals and with pruning."""
    for name, cp, switch in chain_cases():
        ref, fast = _spec(cp, switch, False, False), _spec(cp, switch, True, True)
        tr = tc.track_from_path(ref.sp, tc.simulate_path(ref, 200.0, np.random.default_rng(3)),
                                200.0)
        for track in (tr, contradiction_track(ref.sp, tr)):
            if track.J < 3:
                continue
            for probes in ('all', 'lazy'):
                for prune in (0.0, 1e-4):
                    o = ChainOptions(prune=prune, knot_cm=20.0, probes=probes)
                    a, b = run_chain(ref, track, o), run_chain(fast, track, o)
                    assert same_result(a, b), (name, probes, prune)


def test_chain_links_fast_paths_exact():
    """The same with links (not lazy: the incremental path)."""
    for c in tl.cases():
        cp = tl.compile_case(c)
        ref = tl.make_spec(cp, False)
        ref.sp = StateSpace(cp, lazy=False, memo=False, incremental=False)
        fast = tl.make_spec(cp, False)
        fast.sp.incremental_min = 0
        pts = tl.simulate(tl.make_spec(cp, False), 150.0, np.random.default_rng(3))
        for merge in (0.0, 0.4):
            tr = tl.track_of(ref.sp, pts, 150.0, merge)
            o = ChainOptions(prune=0.0, knot_cm=25.0)
            assert same_result(run_chain(ref, tr, o), run_chain(fast, tr, o)), (c[0], merge)


# ---- lazy probes --------------------------------------------------------------------------------

def test_lazy_probes():
    """probes='lazy' gives probes='all''s output; it runs no probe when no interval is
    impossible (fewer steps), and reruns once on a contradiction."""
    P, tg = tc.proto(nkids=2, mat='cousin', pat='aunt', lab=True)
    cp = tc.compiled(P, tg, True)
    spec = tc.make_spec(cp, L=200.0, switch=0.005)
    tr = tc.track_from_path(spec.sp, tc.simulate_path(spec, 200.0, np.random.default_rng(5)),
                            200.0)
    o_all, o_lazy = ChainOptions(prune=0.0, probes='all'), ChainOptions(prune=0.0)
    a, b = run_chain(spec, tr, o_all), run_chain(spec, tr, o_lazy)
    assert same_result(a, b, steps=False)
    assert b.diagnostics['reruns'] == 0 and b.diagnostics['steps'] < a.diagnostics['steps']
    trc = contradiction_track(spec.sp, tr)
    a, b = run_chain(spec, trc, o_all), run_chain(spec, trc, o_lazy)
    assert same_result(a, b, steps=False)
    assert a.diagnostics['reruns'] == 0 and b.diagnostics['reruns'] == 1
    assert b.diagnostics['skipped'] == a.diagnostics['skipped'] and len(a.diagnostics['skipped']) == 2
    assert b.diagnostics['skipped_pairs'] == a.diagnostics['skipped_pairs']
    # 'fail': the same error under both policies
    msgs = []
    for probes in ('all', 'lazy'):
        try:
            run_chain(spec, trc, ChainOptions(prune=0.0, probes=probes, on_contradiction='fail'))
        except ChainError as e:
            msgs.append(str(e))
    assert len(msgs) == 2 and msgs[0] == msgs[1], msgs
    # every interval impossible
    bad = tr.codes.copy()
    bad[:] = 15
    assert raises(ChainError, run_chain, spec, Track.manual('1', tr.start, tr.end, bad), o_lazy)
    assert raises(ValueError, run_chain, spec, tr, ChainOptions(probes='some'))


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f()
            print(k, 'ok')
