#!/usr/bin/env python3
"""falconer.fam_impute.transmission, the chain over copy configurations (TM-2b; design
notes/fam_impute/descent_design.md 4.5.3, decision D-0106).

Checks:
  * the machinery: with every state its own class (chain='lumped-state'), the lumped runner
    equals brute-force forward-backward over every state (posteriors at every site, log Z),
    at points, merged windows and with origin evidence, whatever the root;
  * the classes: on the design prototype's families their number equals the prototype's
    (descent_design.md 4.5.3 table), and the lumped chain equals an independent brute-force
    lumping of the full chain (every state, the prototype's lumped generator U Q V / |c| in
    continuous time, uniform start within a class);
  * against the exact chain on small unphased families: the configuration posteriors are
    indistinguishable (mean total variation under 0.01) and log Z is close; phased, close;
  * the wiring: trace_couple runs the lumped chain where the exact chain reaches a limit,
    keeps the cap, and reports chain='lumped'; trace_pedigree (pedigree scoring) does not
    unless asked; label posteriors from the lumped chain are probabilities.
Simulated data only.

    python3 tests/api/test_transmission_lumped.py        (or: pytest tests/api)
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402

from falconer.fam_impute import transmission as T  # noqa: E402
from falconer.fam_impute.transmission._chain import ChainOptions, run_chain  # noqa: E402
from falconer.fam_impute.transmission._lumped import LumpedRunner, joint_view  # noqa: E402
from falconer.fam_impute.transmission._track import Track  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'tm2_chain_tests', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    'test_transmission_chain.py'))
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)


# ---- helpers ------------------------------------------------------------------------------------

def _load_sibling(name, fname):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(os.path.dirname(os.path.abspath(__file__)), fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def family(kw, labeled, switch=0.0, unor=False, ratio=1.6, L=150.0):
    P, tg = tc.proto(**kw)
    cp = tc.compiled(P, tg, labeled, unoriented=[tuple(tg)] if unor else ())
    return tc.make_spec(cp, L=L, ratio=ratio, switch=switch)


def path_track(spec, seed):
    rng = np.random.default_rng(seed)
    L = spec.maps[0].length
    return tc.track_from_path(spec.sp, tc.simulate_path(spec, L, rng), L)


def config_post(cpj, sp, live, post):
    """{joint partition: weight} at one site (the configuration of each live state)."""
    out = {}
    for s, w in zip(sp.to_ints(live), post):
        k = cpj.partition(s)
        out[k] = out.get(k, 0.0) + float(w)
    return out


def tv(a, b):
    return 0.5 * sum(abs(a.get(x, 0.0) - b.get(x, 0.0)) for x in set(a) | set(b))


def brute_lumped(spec, track, opts):
    """Forward-backward over the classes of the full chain lumped by configuration: the
    prototype's lumped generator (descent_sim.Model.lumped_matrix) in continuous time, from
    every state.  Points only.  Returns (log Z, posteriors per site, the class store)."""
    R = LumpedRunner(spec, track, opts)
    sp, cp = spec.sp, spec.sp.cp
    fm = sum(1 << b for b in sp.fixed)
    fv = sum(v << b for b, v in sp.fixed.items())
    allst = [s for s in range(2 ** cp.B) if (s & fm) == fv]
    P = sp.pack_ints(allst)
    n = len(allst)
    idx = {s: i for i, s in enumerate(allst)}
    cid = R.C.ids(P)
    K = int(cid.max()) + 1
    U = np.zeros((K, n))
    U[cid, np.arange(n)] = 1.0
    size = U.sum(1)
    reps = R.C.rep_rows(range(K))
    codes = sp.pair_codes(reps)
    C = [np.all((codes == track.codes[j]) | (track.codes[j] < 0), axis=1) for j in range(track.J)]
    mi = R._mapidx(P)
    flips = [np.array([idx[s ^ ev.mask] for s in allst]) for ev in cp.events]
    ops = []
    for k in range(R.K - 1):
        j, jn = R.itv[k], R.itv[k + 1]
        rows, cols = np.flatnonzero(C[j]), np.flatnonzero(C[jn])
        Q = np.zeros((n, n))
        if j == jn:
            lens = R.cum[:, k + 1] - R.cum[:, k]
            for e in R._active(lens):
                v = lens[mi[:, e]]
                Q[np.arange(n), flips[e]] += v
                Q[np.arange(n), np.arange(n)] -= v
            M = scipy.linalg.expm(((U @ Q @ U.T) / size[:, None])[np.ix_(rows, rows)])
        else:
            assert track.kind[j] == 0
            rates = np.array([mm.slope(track.lo[j]) for mm in spec.maps])
            for e in R._active(rates):
                Q[np.arange(n), flips[e]] += rates[mi[:, e]]
            M = ((U @ Q @ U.T) / size[:, None])[np.ix_(rows, cols)]
        ops.append((rows, cols, M))
    pi = np.exp(R.log_prior) * size * spec.const_weight(reps)
    a = pi * C[R.itv[0]] * R._emit(0, reps)
    s = a.sum()
    lz = np.log(s)
    a = a / s
    fw = [a]
    for k in range(R.K - 1):
        rows, cols, M = ops[k]
        o = np.zeros(K)
        o[cols] = a[rows] @ M
        a = o * R._emit(k + 1, reps)
        s = a.sum()
        lz += np.log(s)
        a = a / s
        fw.append(a)
    b = np.ones(K)
    post = [None] * R.K
    for k in range(R.K - 1, -1, -1):
        g = fw[k] * b
        post[k] = g / g.sum()
        if k:
            rows, cols, M = ops[k - 1]
            bb = R._emit(k, reps) * b
            o = np.zeros(K)
            o[rows] = M @ bb[cols]
            b = o / o.sum()
    return lz, post, R.C


UNPHASED = [
    ('two sibs, an aunt per side', dict(nkids=2, mat='aunt', pat='aunt')),
    ('two sibs, a cousin', dict(nkids=2, mat='cousin')),
    ('two sibs, a cousin per side', dict(nkids=2, mat='cousin', pat='cousin')),
    ('two sibs, an aunt and her child', dict(nkids=2, mat='aunt_cousin')),
    ('one child, an aunt per side', dict(nkids=1, mat='aunt', pat='aunt')),
    ('five sibs, an aunt', dict(nkids=5, mat='aunt')),
]


# ---- the machinery ------------------------------------------------------------------------------

def test_state_mode_equals_brute_force():
    """With every state its own class, the lumped runner is the exact chain."""
    for name, kw, labeled, switch, unor, ratio in tc.FAMILIES:
        spec = family(kw, labeled, switch, unor, ratio, L=150.0 if not unor else 300.0)
        tr = path_track(spec, 7)
        opts = ChainOptions(prune=0.0, knot_cm=20.0, lump_seed=10 ** 6)
        lz, post, allst = tc.brute(spec, tr, opts)
        for root in sorted({0, tr.J // 2, tr.J - 1}) + [None]:
            opts.root = root
            res = run_chain(spec, tr, opts, chain='lumped-state')
            err = tc.max_post_err(spec.sp, res, post, allst)
            assert err < 1e-9, (name, root, err)
            assert abs(res.log_z - lz) < 1e-8 * max(1, abs(lz)), (name, root, res.log_z, lz)


def test_state_mode_windows_and_evidence():
    """Merged windows (at most kmax events) and origin evidence: state mode against the exact
    chain (itself checked against brute force in test_transmission_chain)."""
    P, tg = tc.proto(nkids=2, mat='aunt', pat='aunt', lab=True)
    cp = tc.compiled(P, tg, True)
    lb = sorted(cp.label_bit.values())
    ev = [(0.0, lb[0], -1, 0.9), (60.0, lb[1], -1, 0.2), (120.0, lb[2], -1, 0.7)]
    spec = tc.make_spec(cp, switch=0.01, evidence=ev)
    pts = tc.simulate_path(spec, 150.0, np.random.default_rng(3))
    tr = tc.track_from_path(spec.sp, pts, 150.0)
    g = 0.3
    st = np.r_[tr.start[0], tr.start[1:] + g]
    en = np.r_[tr.end[:-1] - g, tr.end[-1]]
    for kmax in (1, 2):
        trw = Track.manual('1', st, en, tr.codes, kmax=kmax)
        opts = ChainOptions(prune=0.0, knot_cm=25.0, lump_seed=10 ** 6)
        for root in (0, trw.J - 1):
            opts.root = root
            ref = run_chain(spec, trw, opts)
            res = run_chain(spec, trw, opts, chain='lumped-state')
            for k in range(len(res.pos)):
                a = dict(zip(spec.sp.to_ints(ref.live[k]), ref.post[k]))
                b = dict(zip(spec.sp.to_ints(res.live[k]), res.post[k]))
                err = max(abs(a.get(x, 0) - b.get(x, 0)) for x in set(a) | set(b))
                assert err < 1e-9, (kmax, root, k, err)
            assert abs(res.log_z - ref.log_z) < 1e-8 * abs(ref.log_z), (kmax, root)


# ---- the classes ---------------------------------------------------------------------------------

def test_class_counts_match_prototype():
    """Distinct configurations over all states, as in the design's table (4.5.3)."""
    table = [(dict(nkids=2, mat='cousin', pat='cousin'), False, 36),
             (dict(nkids=2, mat='cousin'), False, 12),
             (dict(nkids=2, mat='cousin', lab=True), True, 80),
             (dict(nkids=2, mat='aunt', pat='aunt'), False, 64),
             (dict(nkids=2, mat='aunt', pat='aunt', lab=True), True, 784),
             (dict(nkids=2, mat='aunt_cousin'), False, 28),
             (dict(nkids=2, mat='aunt_cousin', lab=True), True, 448),
             (dict(nkids=1, mat='aunt', pat='aunt'), False, 16),
             (dict(nkids=1, mat='aunt', pat='aunt', lab=True), True, 98)]
    for kw, lab, want in table:
        spec = family(kw, lab)
        R = LumpedRunner(spec, Track.manual('1', [0.0], [150.0],
                                            np.zeros((1, spec.sp.n_pairs), np.int8)),
                         ChainOptions())
        ids = R.C.ids(spec.sp.pack_ints(range(2 ** spec.sp.cp.B)))
        assert np.unique(ids).size == want, (kw, lab, np.unique(ids).size, want)
        # every class is enumerated whole by the search on the joint view
        sizes = np.bincount(ids)
        for c in range(0, len(sizes), max(1, len(sizes) // 7)):
            X, complete = R.C.members(c)
            assert complete and X.shape[0] == sizes[c], (kw, c, X.shape[0], sizes[c])


def test_equals_brute_force_lumping():
    """The lumped chain equals the full chain lumped by configuration (every state)."""
    fams = UNPHASED[:4] + [('two sibs, maternal grandparents, phased',
                            dict(nkids=2, mat='gp', lab=True))]
    for name, kw in fams:
        spec = family(kw, kw.get('lab', False))
        tr = path_track(spec, 3)
        opts = ChainOptions(prune=0.0, knot_cm=20.0, lump_seed=10 ** 6, lump_samples=10 ** 6)
        lz, post, C = brute_lumped(spec, tr, opts)
        for root in (0, tr.J // 2, None):
            opts.root = root
            res = run_chain(spec, tr, opts, chain='lumped')
            err = 0.0
            for k in range(len(res.pos)):
                mine = dict(zip(C.ids(res.live[k]).tolist(), res.post[k]))
                err = max(err, max(abs(mine.get(c, 0.0) - post[k][c]) for c in range(len(post[k]))))
            assert err < 1e-9, (name, root, err)
            assert abs(res.log_z - lz) < 1e-8 * max(1, abs(lz)), (name, root, res.log_z, lz)
            assert res.diagnostics['log_z_complete'] and not res.diagnostics['log_z_for_scoring']


# ---- against the exact chain --------------------------------------------------------------------

def _compare(spec, seeds, opts):
    cpj = joint_view(spec.sp.cp)
    tvs, dl = [], []
    for seed in seeds:
        tr = path_track(spec, seed)
        re = run_chain(spec, tr, opts)
        rl = run_chain(spec, tr, opts, chain='lumped')
        assert np.allclose(re.pos, rl.pos)
        for k in range(len(re.pos)):
            tvs.append(tv(config_post(cpj, spec.sp, re.live[k], re.post[k]),
                          config_post(cpj, spec.sp, rl.live[k], rl.post[k])))
        dl.append(rl.log_z - re.log_z)
    return np.array(tvs), np.array(dl)


def test_unphased_indistinguishable_from_exact():
    """Unphased, the configuration posteriors of the lumped and exact chains agree (design
    4.5.3: indistinguishable in the prototype)."""
    opts = ChainOptions(prune=0.0, knot_cm=5.0)
    for name, kw in UNPHASED:
        spec = family(kw, False)
        tvs, dl = _compare(spec, range(4), opts)
        assert tvs.mean() < 0.01 and tvs.max() < 0.08, (name, tvs.mean(), tvs.max())
        assert np.abs(dl).mean() < 0.5, (name, dl)


def test_phased_close_to_exact():
    """Phased, the lumped chain forgets the label of an unshared haplotype: close, not equal."""
    opts = ChainOptions(prune=0.0, knot_cm=5.0)
    for kw in (dict(nkids=2, mat='aunt', pat='aunt', lab=True),
               dict(nkids=2, mat='cousin', lab=True)):
        spec = family(kw, True)
        tvs, dl = _compare(spec, range(3), opts)
        assert tvs.mean() < 0.06, (kw, tvs.mean())


def test_impossible_intervals_shared_with_the_exact_run():
    """The lumped chain drops intervals no state matches as the exact chain does (raising the
    chain's `_Impossible` from its root choice and restarts), and a lumped run on the exact
    run's `Prepared` starts from the impossible intervals that run found."""
    sp_tests = _load_sibling('tm2_speedup_tests', 'test_transmission_speedups.py')
    P, tg = tc.proto(nkids=2, mat='cousin', pat='aunt', lab=True)
    cp = tc.compiled(P, tg, True)
    spec = tc.make_spec(cp, L=200.0, switch=0.005)
    tr = tc.track_from_path(spec.sp, tc.simulate_path(spec, 200.0, np.random.default_rng(5)),
                            200.0)
    trc = sp_tests.contradiction_track(spec.sp, tr)
    o = ChainOptions(prune=0.0)
    alone = run_chain(spec, trc, o, chain='lumped')
    assert alone.diagnostics['reruns'] == 1 and len(alone.diagnostics['skipped']) == 2
    prep = T.prepare_track(spec, trc, o)
    ex = run_chain(spec, trc, o, prepared=prep)
    assert ex.diagnostics['reruns'] == 1 and prep.bad.sum() == 2
    lu = run_chain(spec, trc, o, chain='lumped', prepared=prep)
    assert lu.diagnostics['reruns'] == 0
    for d in (lu.diagnostics, alone.diagnostics):
        assert d['skipped'] == ex.diagnostics['skipped']
        assert d['skipped_pairs'] == ex.diagnostics['skipped_pairs']
    assert abs(lu.log_z - alone.log_z) < 1e-10
    assert all(np.allclose(a, b) for a, b in zip(lu.post, alone.post))
    try:
        run_chain(spec, tr, o, prepared=prep)
        assert False, 'prepared for another track'
    except ValueError:
        pass


# ---- the wiring ----------------------------------------------------------------------------------

def test_trace_uses_lumped_over_the_limit():
    """trace_couple: a chromosome over the exact chain's limit runs lumped at the same cap;
    trace_pedigree stays exact unless asked; label posteriors are probabilities."""
    psg = tc._psgs()
    if psg is None:
        return
    from falconer.fam_impute.transmission import trace_couple, LabelModel
    pop, gm, fam, geno, ids, segs, maps, names = tc._psgs_family(psg, 3)
    cps = fam.couples()
    gen = np.asarray(fam.genotyped, bool)
    cand = [c for c in range(cps.n) if gen[cps.children_of(c)].any()
            and not (gen[cps.mother[c]] and gen[cps.father[c]])]
    done = False
    for c in cand[:40]:
        for preset in ('unphased', 'phased'):
            labels = LabelModel.preset(preset, ids[gen], switch_per_cm=0.0)
            opts = ChainOptions(max_live=20)
            ct = trace_couple(fam, c, segs, maps, labels, ids=ids, degree=3, opts=opts)
            if ct is None:
                break
            lum = [r for r in ct.chroms.values() if r.chain == 'lumped']
            for r in lum:
                # at cap 3, or at cap 2 after the lumped chain too reached the limit at cap 3
                assert r.status == 'ok' and r.degree in (2, 3)
                assert (r.first_reason is None) == (r.degree == 3)
                assert r.limit in ('live', 'start', 'steps')
                assert r.diagnostics['chain'] == 'lumped'
                assert not r.diagnostics['log_z_for_scoring']
                for arr in r.label_post.values():
                    assert np.all((arr >= -1e-12) & (arr <= 1 + 1e-12))
                tot = [w.sum() for _, w in r.configs]
                assert np.allclose(tot, 1.0, atol=1e-6)
            lum3 = [r for r in lum if r.degree == 3]
            if lum3:
                off = trace_couple(fam, c, segs, maps, labels, ids=ids, degree=3, opts=opts,
                                   lumped=False)
                assert all(off.chroms[ch].chain == 'exact' for ch in off.chroms)
                assert off.n_fallback >= ct.n_fallback + len(lum3)
                # pedigree scoring's entry point stays exact unless asked
                from falconer.fam_impute.transmission import couple_window
                w = couple_window(fam, c, 3)
                tp = T.trace_window(w, ids, segs, maps, labels, opts=opts,
                                    chroms=[r.chrom for r in lum3])
                assert all(x.status == 'over_limit' and x.chain == 'exact'
                           for x in tp.values())
                done = True
        if done:
            break
    assert done, 'no chromosome went lumped at cap 3 with max_live=20'


if __name__ == '__main__':
    import time
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            t = time.time()
            f()
            print('%-45s ok  %.1f s' % (k, time.time() - t))
