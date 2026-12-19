#!/usr/bin/env python3
"""falconer.fam_impute.transmission, stage B's C kernel (`_transmission.c` / `_kernel`):
verifies every C kernel primitive against a compact brute-force Python oracle.

Checks:
  * `StateSpace.start`, `pair_codes`, `consistent`, `consistent_moves`, `closure`, `unique`,
    and `configurations` against exact `CompiledPedigree` scalar evaluation and brute-force BFS;
  * `_kernel.mapidx`, `_kernel.flip_entries`, `_kernel.jump`, `_kernel.Generator` (K10
    uniformization vs `scipy.linalg.expm`), and `_kernel.prune` (K12 vs numpy tie-group oracle);
  * exact and lumped `run_chain` against dense brute-force forward-backward;
  * missing C kernel raises `RuntimeError`.
Simulated data only.

    python3 tests/api/test_transmission_kernel.py        (or: pytest tests/api)
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import scipy.linalg  # noqa: E402

from falconer.fam_impute.transmission import _kernel, _chain  # noqa: E402
from falconer.fam_impute.transmission._compile import PairObservation  # noqa: E402
from falconer.fam_impute.transmission._states import StateSpace  # noqa: E402
from falconer.fam_impute.transmission._chain import (ChainOptions, run_chain,  # noqa: E402
                                                     _TIE_RTOL, _TIE_ATOL)


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(os.path.dirname(os.path.abspath(__file__)), fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ts = _load('tm_kernel_speedups', 'test_transmission_speedups.py')
tc = ts.tc

needs_kernel = pytest.mark.skipif(not _kernel.available(),
                                  reason='the transmission C kernel is not available here')


# ---- compact brute-force Python oracles (<80 LOC) -----------------------------------------------

def _oracle_pair_codes(cp, ints):
    return np.array([cp.pairs(s).codes for s in ints], dtype=np.int8).reshape(len(ints), -1)


def _oracle_consistent(cp, ints, codes):
    codes = np.asarray(codes, dtype=np.int8)
    con = codes >= 0
    if not len(ints):
        return np.zeros(0, dtype=bool)
    pc = _oracle_pair_codes(cp, ints)
    return np.all(pc[:, con] == codes[con][None, :], axis=1)


def _oracle_closure(cp, seed_ints, codes, events):
    obs = PairObservation(tuple(int(c) for c in codes))
    masks = [cp.events[int(e)].mask for e in events]
    seen = {int(s) for s in seed_ints}
    stack = list(seen)
    while stack:
        s = stack.pop()
        for mk in masks:
            t = s ^ mk
            if t not in seen and _oracle_consistent(cp, [t], obs.codes)[0]:
                seen.add(t)
                stack.append(t)
    return sorted(seen)


def _oracle_prune(a, level, beam_k=None):
    o = np.argsort(a, kind='stable')
    s = a[o]
    grp = np.r_[0, np.cumsum(np.diff(s) > _TIE_RTOL * s[1:] + _TIE_ATOL)]
    o = o[np.lexsort((o, grp))]
    c = np.cumsum(a[o])
    nd = int(np.searchsorted(c, level, side='right')) if level > 0 else \
        int(np.searchsorted(a[o], 0.0, side='right'))
    if beam_k is not None and beam_k > 0 and a.size - nd > int(beam_k):
        nd = a.size - int(beam_k)
    nd = min(nd, a.size - 1)
    return np.sort(o[nd:]), (float(c[nd - 1]) if nd > 0 else 0.0)


def _spaces():
    out = [(name, cp, None) for name, cp, _ in ts.chain_cases()]
    for name, cp, _ in ts.chain_cases():
        if cp.label_bit:
            out.append((name + ', fixed', cp,
                        {b: k % 2 for k, b in enumerate(sorted(cp.label_bit.values()))}))
    return out


# ---- tests --------------------------------------------------------------------------------------

@needs_kernel
def test_state_space_matches_oracle():
    """StateSpace C kernel methods match the scalar CompiledPedigree brute-force oracle."""
    rng = np.random.default_rng(21)
    for name, cp, fixed in _spaces():
        sp = StateSpace(cp, fixed)
        ref = StateSpace(cp, fixed, memo=False, incremental=False)
        sp.incremental_min = 0
        sets = ts.code_sets(sp, rng, 6)
        for codes in sets:
            for cap, ms in ((None, None), (0, None), (1, None), (None, 1), (None, 7), (3, 40)):
                a = sp.start(codes, cap=cap, max_steps=ms)
                b = ref.start(codes, cap=cap, max_steps=ms)
                assert np.array_equal(a[0], b[0]) and a[1:] == b[1:], (name, cap, ms)
        assert all(isinstance(c, _kernel.Cursor) for c in sp._cursors.values())
        raw = [int(x) for x in rng.integers(0, 2 ** cp.B, size=120)] if cp.B else [0]
        X, _ = sp.unique(sp.pack_ints(raw))
        ints = sp.to_ints(X)
        assert np.array_equal(sp.pair_codes(X), _oracle_pair_codes(cp, ints)), name
        # configurations parity against cp.partition(s, targets=True)
        parts, pix = sp.configurations(X)
        for s, idx in zip(ints, pix.tolist()):
            assert parts[idx] == cp.partition(s, targets=True), name
        for codes in sets:
            ok = sp.consistent(X, codes)
            assert np.array_equal(ok, _oracle_consistent(cp, ints, codes)), name
            src = X[ok]
            if src.shape[0] == 0 or len(cp.events) == 0:
                continue
            E = len(cp.events)
            si = np.repeat(np.arange(src.shape[0]), E)
            ev = np.tile(np.arange(E), src.shape[0])
            cand = src[si] ^ sp.event_masks[ev]
            assert np.array_equal(sp.consistent_moves(src, si, cand, ev, codes),
                                  _oracle_consistent(cp, sp.to_ints(cand), codes)), name
            events = np.flatnonzero(sp.event_free)
            cl_c, _ = sp.closure(src[:4], codes, events)
            cl_o = _oracle_closure(cp, sp.to_ints(src[:4]), codes, events)
            assert sorted(sp.to_ints(cl_c)) == cl_o, name


@needs_kernel
def test_tm7_helpers_equal():
    """K5-K7: `unique`, `mapidx`, `flip_entries`, and `_jump` match exact numpy references."""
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
        if not len(cp.events):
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
            x = float(tr.lo[j])
            alpha = rng.random(S.shape[0])
            r.itv = np.full(r.itv.shape, j)
            a = r._jump(0, S, alpha, j + 1, x)
            sp.incremental = False
            b = r._jump(0, S, alpha, j + 1, x)
            sp.incremental = True
            if a is None or b is None:
                assert a is None and b is None, name
                continue
            assert np.array_equal(a[1], b[1]), name
            assert np.allclose(a[2], b[2], rtol=1e-14, atol=0), name
            Mb = b[0].M.toarray()
            Ma = np.array([a[0].back(e) for e in np.eye(Mb.shape[1])]).T
            assert np.array_equal(Ma, Mb), name


@needs_kernel
def test_uniformization_matches_expm():
    """K10: exp(A) x by uniformization equals scipy's dense expm across scales."""
    rng = np.random.default_rng(8)
    n_checked = 0
    for name, cp, switch in ts.chain_cases():
        spec = ts._spec(cp, switch, True, True)
        sp = spec.sp
        h = sp._kernel()
        if not len(cp.events):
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
                np.add.at(A, (r0, c0), ell[r0, q0])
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
    """K12: C pruning matches the numpy tie-group oracle (with and without beam_k)."""
    rng = np.random.default_rng(12)
    for trial in range(1500):
        n = int(rng.integers(2, 60))
        a = rng.random(n) ** rng.integers(1, 12)
        if trial % 3 == 0:
            a[rng.integers(0, n, n // 2)] = a[0]
            a[rng.integers(0, n, n // 4)] = a[0] * (1 + 1e-13)
        if trial % 5 == 0:
            a[rng.integers(0, n, n // 3)] = 0.0
        a = a / a.sum()
        for level in (1e-6, 1e-3, 0.3, 1.0):
            for bk in (None, 5):
                k1, d1 = _kernel.prune(a, level, _TIE_RTOL, _TIE_ATOL, beam_k=bk)
                k2, d2 = _oracle_prune(a, level, beam_k=bk)
                assert np.array_equal(k1, k2) and np.isclose(d1, d2, rtol=1e-14, atol=1e-15), (
                    trial, level, bk)


@needs_kernel
def test_chain_fused_c_matches_brute():
    """Fused C exact chain (`tm_run_chain`) matches brute-force forward-backward."""
    for name, cp, switch in ts.chain_cases():
        if cp.B > 9:
            continue
        spec = ts._spec(cp, switch, True, True)
        tr = tc.track_from_path(spec.sp, tc.simulate_path(spec, 120.0,
                                                          np.random.default_rng(3)), 120.0)
        o = ChainOptions(prune=0.0, knot_cm=25.0)
        res = run_chain(spec, tr, o, chain='exact')
        lz, post, allst = tc.brute(spec, tr, o)
        allP = spec.sp.pack_ints(allst)
        assert np.isclose(res.log_z, lz, rtol=1e-10, atol=1e-12), name
        for k in range(res.pos.size):
            w = np.zeros(allP.shape[0])
            w[spec.sp.lookup(allP, res.live[k])] = res.post[k]
            assert np.allclose(w, post[k], rtol=0, atol=1e-11), (name, k)


def test_missing_kernel_raises(monkeypatch):
    """Without the compiled `_transmission.c` library, Stage B raises RuntimeError."""
    monkeypatch.setattr(_kernel, '_lib_cache', [None])
    assert not _kernel.available()
    _, cp, _ = ts.chain_cases()[0]
    with pytest.raises(RuntimeError, match='C kernel'):
        StateSpace(cp)._kernel()


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
