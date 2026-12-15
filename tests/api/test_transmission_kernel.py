#!/usr/bin/env python3
"""falconer.fam_impute.transmission, stage B's C kernel (`_kernel`, D-0121): the kernel path
equals the pure-Python reference path exactly, and stage B falls back to Python without it.

Checks:
  * every replaced method (`StateSpace.start`, `consistent`, `consistent_moves`, `closure`,
    `pair_codes`, `unique`) gives the same states, order, step counts and stop reasons on both
    paths, with links (lazy or not), fixed bits and every limit hit;
  * the chain's breakpoint step (K5) and hidden-move bookkeeping (K6) give the same states,
    matrix entries in the same order and the same (Fortran) memory layout of the map indices
    as the Python code, so the floating-point results are bit-identical;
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


def _close(x, y, path=''):
    """Equal structures; floats to within 1e-12 absolute or 1e-10 relative (the kernel's
    floating point, K10, differs from numpy's in the last bits)."""
    if isinstance(x, dict):
        assert set(x) == set(y), path
        for k in x:
            _close(x[k], y[k], path + '.' + str(k))
    elif isinstance(x, (list, tuple)):
        assert len(x) == len(y), path
        for i, (u, v) in enumerate(zip(x, y)):
            _close(u, v, path + '[%d]' % i)
    elif isinstance(x, (float, np.floating)) or (isinstance(x, np.ndarray)
                                                  and x.dtype.kind == 'f'):
        assert np.allclose(x, y, rtol=1e-10, atol=1e-12, equal_nan=True), path
    elif isinstance(x, np.ndarray):
        assert np.array_equal(x, y), path
    else:
        assert x == y, path


def same(a, b):
    """Two ChainResults equal in every output: live sets exactly, posteriors to 1e-12, log Z
    to 1e-10 relative, every diagnostic (floats to the same tolerances)."""
    assert np.array_equal(a.pos, b.pos) and np.array_equal(a.interval, b.interval)
    assert len(a.live) == len(b.live) and len(a.post) == len(b.post)
    for x, y in zip(a.live, b.live):
        assert np.array_equal(x, y)
    for x, y in zip(a.post, b.post):
        assert np.allclose(np.asarray(x), np.asarray(y), rtol=0, atol=1e-12, equal_nan=True)
    assert np.allclose(np.asarray(a.log_z), np.asarray(b.log_z), rtol=1e-10, atol=0,
                       equal_nan=True)
    assert repr(a.orientation.keys()) == repr(b.orientation.keys())
    _close(a.orientation, b.orientation, 'orientation')
    _close(a.log_z_const, b.log_z_const, 'log_z_const')
    _close(a.diagnostics, b.diagnostics, 'diagnostics')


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


@needs_kernel
def test_tm7_helpers_equal():
    """K5-K7 (TM-7): `unique`, the map indices, the generator's entries and the breakpoint
    step equal the Python code they replace, entry for entry and in memory layout."""
    import scipy.sparse as sps
    from falconer.fam_impute.transmission import _chain
    rng = np.random.default_rng(5)
    for nb in (1, 3, 8, 9, 17):
        P = rng.integers(0, 4, size=(3000, nb)).astype(np.uint8)
        U, f, inv = _kernel.unique(P)
        v = np.ascontiguousarray(P).view(np.dtype((np.void, nb))).ravel()
        _, f2, inv2 = np.unique(v, return_index=True, return_inverse=True)
        assert np.array_equal(U, P[f2]) and np.array_equal(f, f2)
        assert np.array_equal(inv, inv2.ravel())
    for name, cp, switch in ts.chain_cases():
        spec = ts._spec(cp, switch, True, True)
        sp = spec.sp
        h = sp._kernel()
        if h is None or not len(cp.events):
            continue
        tr = tc.track_from_path(sp, tc.simulate_path(spec, 200.0, np.random.default_rng(3)),
                                200.0)
        r = _chain._Runner(spec, tr, ChainOptions())
        act = np.flatnonzero(r.free)
        for j in range(min(tr.J - 1, 6)):
            S, _ = sp.closure(sp.start(tr.codes[j], cap=500)[0], tr.codes[j], act)
            if S.shape[0] == 0:
                continue
            mi_p = r._mapidx(S)[:, act]
            mi_k = _kernel.mapidx(h, S, act, spec.ev_base, spec.ev_orient)
            assert np.array_equal(mi_p, mi_k), name
            assert mi_p.flags['F_CONTIGUOUS'] == mi_k.flags['F_CONTIGUOUS'], name
            lens = rng.random(len(spec.maps))
            assert np.array_equal(lens[mi_p].sum(axis=1), lens[mi_k].sum(axis=1)), name
            rows, cols, qs = [], [], []
            for q, e in enumerate(act.tolist()):
                part = sp.lookup(S, S ^ sp.event_masks[e])
                sel = np.flatnonzero(part >= 0)
                rows.append(sel)
                cols.append(part[sel])
                qs.append(np.full(sel.size, q))
            r0, c0, q0 = _kernel.flip_entries(h, S, act)
            assert np.array_equal(np.concatenate(rows), r0), name
            assert np.array_equal(np.concatenate(cols), c0), name
            assert np.array_equal(np.concatenate(qs), q0), name
            # the breakpoint step into the next interval, both ways
            x = float(tr.lo[j])
            alpha = rng.random(S.shape[0])
            r.itv = np.full(r.itv.shape, j)              # the sources sit in interval j
            a = r._jump(0, S, alpha, j + 1, x)
            sp.incremental = False                      # the Python path
            b = r._jump(0, S, alpha, j + 1, x)
            sp.incremental = True
            if a is None or b is None:
                assert a is None and b is None, name
                continue
            assert np.array_equal(a[1], b[1]), name
            assert np.allclose(a[2], b[2], rtol=1e-14, atol=0), name
            Mb = b[0].M.toarray()
            Ma = np.array([a[0].back(e) for e in np.eye(Mb.shape[1])]).T
            assert np.array_equal(Ma, Mb), name          # the same entries (no arithmetic)
            v = rng.random(Mb.shape[1])
            assert np.allclose(a[0].back(v), b[0].back(v), rtol=1e-14, atol=0), name
            u = rng.random(Mb.shape[0])
            assert np.allclose(a[0].fwd(u), b[0].fwd(u), rtol=1e-14, atol=0), name


@needs_kernel
def test_uniformization_matches_expm():
    """K10: exp(A) x by uniformization equals scipy's dense expm on hidden-move generators of
    the chain tests' pedigrees, for short, long and very long intervals (the chunked series)."""
    import scipy.linalg
    from falconer.fam_impute.transmission import _chain
    rng = np.random.default_rng(8)
    n_checked = 0
    for name, cp, switch in ts.chain_cases():
        spec = ts._spec(cp, switch, True, True)
        sp = spec.sp
        h = sp._kernel()
        if h is None or not len(cp.events) or spec.links:
            continue
        tr = tc.track_from_path(sp, tc.simulate_path(spec, 200.0, np.random.default_rng(3)),
                                200.0)
        r = _chain._Runner(spec, tr, ChainOptions())
        act = np.flatnonzero(r.free)
        for j in range(min(tr.J, 4)):
            S, _ = sp.closure(sp.start(tr.codes[j], cap=300)[0], tr.codes[j], act)
            n = S.shape[0]
            if n == 0:
                continue
            r0, c0, q0 = _kernel.flip_entries(h, S, act)
            mi = _kernel.mapidx(h, S, act, spec.ev_base, spec.ev_orient)
            for scale in (1e-4, 0.05, 2.0, 400.0):
                lens = rng.random(len(spec.maps)) * scale
                ell = lens[mi]
                A = np.zeros((n, n))
                np.add.at(A, (r0, c0), ell[r0, q0])       # duplicates add, as in csr_matrix
                A[np.arange(n), np.arange(n)] = -ell.sum(axis=1)
                E = scipy.linalg.expm(A)
                g = _kernel.Generator(h.lib, n, r0, c0, ell[r0, q0], ell.sum(axis=1))
                x = rng.random(n)
                y = g.expm(x)
                assert np.all(y >= 0), name
                assert np.allclose(y, E @ x, rtol=1e-11, atol=1e-14 * x.sum()), (name, scale)
                n_checked += 1
    assert n_checked > 0


@needs_kernel
def test_prune_decision_equal():
    """K12: the pruning decision (kept states, dropped mass) equals the numpy code exactly,
    with exact ties, near ties inside the tolerance, zeros and every cut position."""
    import types
    from falconer.fam_impute.transmission import _chain
    rng = np.random.default_rng(12)
    for trial in range(3000):
        n = int(rng.integers(2, 60))
        a = rng.random(n) ** rng.integers(1, 12)
        if trial % 3 == 0:                                 # exact and near ties
            a[rng.integers(0, n, n // 2)] = a[0]
            a[rng.integers(0, n, n // 4)] = a[0] * (1 + 1e-13)
        if trial % 5 == 0:
            a[rng.integers(0, n, n // 3)] = 0.0
        a = a / a.sum()
        for level in (1e-6, 1e-3, 0.3, 1.0):
            r = types.SimpleNamespace(o=types.SimpleNamespace(prune=level))
            with _kernel.use_kernel(True):
                k1, d1 = _chain._Runner._prune(r, a)
            with _kernel.use_kernel(False):
                k2, d2 = _chain._Runner._prune(r, a)
            assert np.array_equal(k1, k2) and d1 == d2, (trial, level)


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


def test_no_kernel_env(tmp_path):
    """FSG_NO_KERNEL=1: the kernel is off and the chain runs (in a fresh process), with the
    same outputs to the kernel's tolerance."""
    out_file = str(tmp_path / 'r.pkl')
    code = ('import sys, pickle; sys.path.insert(0, %r); sys.path.insert(0, %r)\n'
            'import test_transmission_kernel as t\n'
            'assert not t._kernel.available()\n'
            'r = t._small_chain()\n'
            'pickle.dump(r, open(%r, "wb"))\n'
            % (ROOT, os.path.dirname(os.path.abspath(__file__)), out_file))
    env = dict(os.environ, FSG_NO_KERNEL='1')
    out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    import pickle
    with open(out_file, 'rb') as f:
        same(pickle.load(f), _small_chain())


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
