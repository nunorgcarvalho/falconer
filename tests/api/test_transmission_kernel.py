#!/usr/bin/env python3
"""falconer.fam_impute.transmission, stage B's C kernel (`_kernel`, D-0121): the kernel path
equals the pure-Python reference path exactly, and stage B falls back to Python without it.

Checks:
  * every replaced method (`StateSpace.start`, `consistent`, `consistent_moves`, `closure`,
    `pair_codes`) gives the same states, order, step counts and stop reasons on both paths,
    with links (lazy or not), fixed bits and every limit hit;
  * the exact and the lumped chain give the same outputs on both paths: live sets, posteriors
    and log Z bit for bit, every diagnostic;
  * without the extension (not built, or `FSG_NO_KERNEL=1`) stage B runs the Python path and
    gives the same outputs.
(conftest.py also runs every other transmission test on both paths.)  Simulated data only.

    python3 tests/api/test_transmission_kernel.py        (or: pytest tests/api)
"""
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer.fam_impute.transmission import _kernel  # noqa: E402
from falconer.fam_impute.transmission._states import StateSpace, LimitExceeded  # noqa: E402
from falconer.fam_impute.transmission._search import SearchCursor  # noqa: E402
from falconer.fam_impute.transmission._chain import ChainOptions, run_chain  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(os.path.dirname(os.path.abspath(__file__)), fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ts = _load('tm_kernel_speedups', 'test_transmission_speedups.py')
tc, tl = ts.tc, ts.tl

needs_kernel = pytest.mark.skipif(not _kernel.available(),
                                  reason='the transmission C kernel is not available here')


def same(a, b):
    """Two ChainResults equal in every output: live sets, posteriors and log Z bit for bit
    (NaN-aware), every diagnostic."""
    assert np.array_equal(a.pos, b.pos) and np.array_equal(a.interval, b.interval)
    assert len(a.live) == len(b.live) and len(a.post) == len(b.post)
    for x, y in zip(a.live, b.live):
        assert np.array_equal(x, y)
    for x, y in zip(a.post, b.post):
        assert np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)
    assert np.array_equal(np.asarray(a.log_z), np.asarray(b.log_z), equal_nan=True)
    assert repr(a.orientation) == repr(b.orientation)
    assert repr(a.log_z_const) == repr(b.log_z_const)
    assert repr(a.diagnostics) == repr(b.diagnostics)


def _both(fn):
    """fn() on the kernel path, then on the Python path."""
    with _kernel.use_kernel(True):
        a = fn()
    with _kernel.use_kernel(False):
        b = fn()
    return a, b


def _limits(fn):
    """fn()'s output, or the limit it raised."""
    try:
        return fn()
    except LimitExceeded as e:
        return ('limit', e.what, str(e))


def _eq(a, b):
    if isinstance(a[0], str) or isinstance(b[0], str):        # a limit raised
        return a == b
    return all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
               for x, y in zip(a, b)) and len(a) == len(b)


def _spaces():
    """(name, cp, fixed, lazy) of the chain tests' and link tests' pedigrees."""
    out = [(name, cp, None, False) for name, cp, _ in ts.chain_cases()]
    for name, cp, _ in ts.chain_cases():
        if cp.label_bit:
            out.append((name + ', fixed', cp,
                        {b: k % 2 for k, b in enumerate(sorted(cp.label_bit.values()))}, False))
    for c in tl.cases():
        cp = tl.compile_case(c)
        out += [(c[0], cp, None, False), (c[0] + ', lazy', cp, None, True)]
    return out


@needs_kernel
def test_state_space_paths_equal():
    """Every replaced StateSpace method: the same output on both paths."""
    rng = np.random.default_rng(21)
    for name, cp, fixed, lazy in _spaces():
        with _kernel.use_kernel(True):
            k = StateSpace(cp, fixed, lazy=lazy)
        with _kernel.use_kernel(False):
            p = StateSpace(cp, fixed, lazy=lazy)
        k.incremental_min = p.incremental_min = 0
        sets = ts.code_sets(p, rng, 6)
        for codes in sets:
            for cap, ms in ((None, None), (0, None), (1, None), (None, 1), (None, 7), (3, 40)):
                with _kernel.use_kernel(True):
                    a = k.start(codes, cap=cap, max_steps=ms)
                with _kernel.use_kernel(False):
                    b = p.start(codes, cap=cap, max_steps=ms)
                assert _eq(a, b), (name, cap, ms)
        with _kernel.use_kernel(True):
            assert all(isinstance(c, _kernel.Cursor) for c in k._cursors.values())
        assert all(isinstance(c, SearchCursor) for c in p._cursors.values())
        X = p.pack_ints([int(x) for x in rng.integers(0, 2 ** cp.B, size=300)]) if cp.B else \
            p.pack_ints([0])
        X, _ = p.unique(X)
        a, b = _both(lambda: k.pair_codes(X))
        assert np.array_equal(a, b), name
        for codes in sets:
            a, b = _both(lambda: k.consistent(X, codes))
            assert np.array_equal(a, b), name
            src = X[b]
            if src.shape[0] == 0 or len(cp.events) == 0:
                continue
            E = len(cp.events)
            si = np.repeat(np.arange(src.shape[0]), E)
            ev = np.tile(np.arange(E), src.shape[0])
            cand = src[si] ^ p.event_masks[ev]
            a, b = _both(lambda: k.consistent_moves(src, si, cand, ev, codes))
            assert np.array_equal(a, b), name
            events = np.flatnonzero(p.event_free)
            for budget, cap in ((None, None), (5, None), (None, 3)):
                a, b = _both(lambda: _limits(lambda: k.closure(src[:4], codes, events,
                                                               budget, cap)))
                assert _eq(a, b), (name, budget, cap)


@needs_kernel
def test_chain_paths_equal():
    """The exact and the lumped chain: the same outputs on both paths."""
    for name, cp, switch in ts.chain_cases():
        spec = ts._spec(cp, switch, True, True)
        tr = tc.track_from_path(spec.sp, tc.simulate_path(spec, 200.0,
                                                          np.random.default_rng(3)), 200.0)
        for track in (tr, ts.contradiction_track(spec.sp, tr)):
            if track.J < 3:
                continue
            for chain, o in (('exact', ChainOptions(prune=1e-4, knot_cm=20.0)),
                             ('exact', ChainOptions(prune=0.0, knot_cm=20.0, probes='all')),
                             ('lumped', ChainOptions(prune=0.0, knot_cm=20.0))):
                a, b = _both(lambda: run_chain(ts._spec(cp, switch, True, True), track, o,
                                               chain=chain))
                same(a, b)
    for c in tl.cases():
        cp = tl.compile_case(c, lazy=False)
        pts = tl.simulate(tl.make_spec(cp, False), 150.0, np.random.default_rng(3))
        tr = tl.track_of(tl.make_spec(cp, False).sp, pts, 150.0, 0.4)
        o = ChainOptions(prune=1e-4, knot_cm=25.0)
        a, b = _both(lambda: run_chain(tl.make_spec(cp, False), tr, o))
        same(a, b)


def _small_chain():
    name, cp, switch = ts.chain_cases()[-1]
    spec = ts._spec(cp, switch, True, True)
    tr = tc.track_from_path(spec.sp, tc.simulate_path(spec, 200.0, np.random.default_rng(3)),
                            200.0)
    return run_chain(ts._spec(cp, switch, True, True), tr, ChainOptions(prune=1e-4))


def test_falls_back_without_the_extension(monkeypatch):
    """With the library absent, stage B runs the Python path and gives the same outputs."""
    ref = _small_chain()                    # the kernel when available, else Python
    monkeypatch.setattr(_kernel, '_lib_cache', [None])
    assert not _kernel.available() and not _kernel.active()
    name, cp, _ = ts.chain_cases()[0]
    sp = StateSpace(cp)
    sp.start(ts.code_sets(sp, np.random.default_rng(1), 1)[0])
    assert sp._kernel() is None
    assert all(isinstance(c, SearchCursor) for c in sp._cursors.values())
    same(_small_chain(), ref)


def test_no_kernel_env():
    """FSG_NO_KERNEL=1: the kernel is off and the chain runs (in a fresh process)."""
    code = ('import sys; sys.path.insert(0, %r); sys.path.insert(0, %r)\n'
            'import test_transmission_kernel as t\n'
            'assert not t._kernel.available()\n'
            'r = t._small_chain()\n'
            'print(repr(r.diagnostics))\n'
            % (ROOT, os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ, FSG_NO_KERNEL='1')
    out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == repr(_small_chain().diagnostics)


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
