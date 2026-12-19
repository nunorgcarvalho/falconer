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


def test_lumped_c_vs_python_exact_parity():
    """Fused C `LumpedRunner` (`tm_run_lumped`) matches step-by-step `LumpedRunner` (`memo=False`
    bypass of `_run_c`) to <= 1e-12 across unphased, phased, switch, unoriented, evidence,
    restarts, sampled classes, prune, beam_k, limit hits, and downstream `read_ibd`."""
    from dataclasses import replace as _replace
    from falconer.fam_impute.transmission import _kernel
    from falconer.fam_impute.transmission._states import LimitExceeded, StateSpace
    if not _kernel.available():
        return

    sp_tests = _load_sibling('tm2_speedup_tests_c', 'test_transmission_speedups.py')

    def _run_both(spec_c, tr, opts):
        spec_p = _replace(spec_c, sp=StateSpace(spec_c.sp.cp, spec_c.sp.fixed, memo=False))
        return run_chain(spec_c, tr, opts, chain='lumped'), run_chain(spec_p, tr, opts, chain='lumped')

    cases = [
        ('unphased_aunt', dict(nkids=2, mat='aunt', pat='aunt'), False, 0.0, False, 1.6,
         ChainOptions(prune=1e-6, knot_cm=15.0)),
        ('phased_cousin_aunt_switch', dict(nkids=2, mat='cousin', pat='aunt', lab=True),
         True, 0.008, False, 1.6, ChainOptions(prune=1e-6, knot_cm=15.0)),
        ('unoriented', dict(nkids=2, mat='cousin'), False, 0.0, True, 1.4,
         ChainOptions(prune=0.0, knot_cm=20.0)),
        ('sampled_classes_cb', dict(nkids=2, mat='aunt', pat='aunt', lab=True),
         True, 0.005, False, 1.6,
         ChainOptions(prune=1e-6, knot_cm=15.0, lump_samples=4, lump_enum=2000)),
        ('beam_and_uexp', dict(nkids=2, mat='aunt_cousin', lab=True),
         True, 0.005, False, 1.6,
         ChainOptions(prune=1e-6, beam_k=16, uexp_tail=1e-12, knot_cm=15.0)),
    ]

    for name, kw, lab, sw, unor, ratio, opts in cases:
        spec = family(kw, lab, switch=sw, unor=unor, ratio=ratio, L=150.0)
        tr = path_track(spec, 11)
        rc, rp = _run_both(spec, tr, opts)

        assert abs(rc.log_z - rp.log_z) <= 1e-12 * max(1.0, abs(rp.log_z)), (
            name, rc.log_z, rp.log_z)
        assert rc.diagnostics['lump']['classes'] == rp.diagnostics['lump']['classes'], name
        assert rc.diagnostics['lump']['profiled'] == rp.diagnostics['lump']['profiled'], name
        assert rc.diagnostics['lump']['evaluations'] == rp.diagnostics['lump']['evaluations'], name
        assert rc.diagnostics['restarts'] == rp.diagnostics['restarts'], name
        assert rc.diagnostics['root'] == rp.diagnostics['root'], name
        assert rc.diagnostics['log_z_complete'] == rp.diagnostics['log_z_complete'], name
        assert abs(rc.diagnostics['lump']['fsp_lost'] - rp.diagnostics['lump']['fsp_lost']) <= 1e-12, name
        assert len(rc.post) == len(rp.post)
        for k in range(len(rc.post)):
            assert np.array_equal(rc.live[k], rp.live[k]), (name, k)
            assert np.allclose(rc.post[k], rp.post[k], rtol=0.0, atol=1e-12), (name, k)
            assert np.allclose(rc.bit_mean[k], rp.bit_mean[k], rtol=0.0, atol=1e-12), (name, k)

    # Origin evidence + restarts (contradiction track)
    P, tg = tc.proto(nkids=2, mat='cousin', pat='aunt', lab=True)
    cp = tc.compiled(P, tg, True)
    lb = sorted(cp.label_bit.values())
    ev = [(10.0, lb[0], -1, 0.85), (90.0, lb[1], -1, 0.25)]
    spec_ev = tc.make_spec(cp, L=200.0, switch=0.005, evidence=ev)
    tr_ev = tc.track_from_path(spec_ev.sp,
                               tc.simulate_path(spec_ev, 200.0, np.random.default_rng(5)), 200.0)
    trc = sp_tests.contradiction_track(spec_ev.sp, tr_ev)
    opts_ev = ChainOptions(prune=1e-6, lump_samples=6)
    rc, rp = _run_both(spec_ev, trc, opts_ev)
    assert abs(rc.log_z - rp.log_z) <= 1e-12 * max(1.0, abs(rp.log_z))
    assert rc.diagnostics['restarts'] == rp.diagnostics['restarts']
    assert rc.diagnostics['skipped'] == rp.diagnostics['skipped']
    for k in range(len(rc.post)):
        assert np.array_equal(rc.live[k], rp.live[k])
        assert np.allclose(rc.post[k], rp.post[k], rtol=0.0, atol=1e-12)

    # Limit hits: live, steps, start -> same LimitExceeded.what in fused C and step-by-step
    spec_lim = family(dict(nkids=2, mat='aunt', pat='aunt', lab=True), True, switch=0.005, L=150.0)
    tr_lim = path_track(spec_lim, 13)
    for lim_opts in (ChainOptions(max_live=2),
                     ChainOptions(lump_max_steps=5),
                     ChainOptions(start_steps=1)):
        got = {}
        for use_fused in (True, False):
            sp_use = spec_lim if use_fused else _replace(
                spec_lim, sp=StateSpace(spec_lim.sp.cp, spec_lim.sp.fixed, memo=False))
            try:
                run_chain(sp_use, tr_lim, lim_opts, chain='lumped')
                got[use_fused] = None
            except LimitExceeded as ex:
                got[use_fused] = ex.what
        assert got[True] is not None and got[True] == got[False], (lim_opts, got)

    # Downstream read_ibd carriers and kinship sanity on C lumped trace
    from falconer.fam_impute.transmission import LabelModel, SexMaps, trace_pedigree
    from falconer.fam_impute.transmission._carriers import MatePair, read_ibd
    from falconer.ped_impute.segments import SegmentIndex

    P2, tg2 = tc.proto(nkids=2, mat='cousin', pat='aunt', lab=True)
    cp2 = tc.compiled(P2, tg2, True)
    spec2 = tc.make_spec(cp2, L=120.0, switch=0.005)
    pts2 = tc.simulate_path(spec2, 120.0, np.random.default_rng(19))
    gid = ['n%d' % v for v in range(len(P2.mo))]
    ids_obs = [gid[int(cp2.nodes[v])] for v in cp2.observed.tolist()]
    seg2 = SegmentIndex(tc.segments_from_path(spec2.sp, ids_obs, pts2, 120.0, phased=True))
    maps2 = SexMaps.uniform({'1': 120.0}, 1.0)
    labels2 = LabelModel.preset('phased', ids_obs, switch_per_cm=0.005)
    opts2 = ChainOptions(prune=1e-6, knot_cm=15.0, lump_samples=8)
    ct_c = trace_pedigree(cp2, gid, seg2, maps2, labels2, opts=opts2, lumped='always')['1']
    assert ct_c.status == 'ok' and np.isfinite(ct_c.log_z)
    mo_id, fa_id = gid[int(tg2[0])], gid[int(tg2[1])]
    kids_ids = tuple(gid[v] for v in range(len(P2.mo))
                     if P2.mo[v] == tg2[0] and P2.fa[v] == tg2[1])
    pairs = [MatePair(mo_id, fa_id, kids_ids)]
    cm_c, wk_c = read_ibd(ct_c, pairs)
    for r in range(cm_c.uncovered.shape[1]):
        tot = cm_c.q[:, cm_c.col_role == r].sum(axis=1) + cm_c.uncovered[:, r]
        assert np.allclose(tot, 1.0, atol=1e-12)
    assert np.all(np.isfinite(wk_c.ibd))


def test_lumped_thread_invariance():
    """C LumpedRunner + read_ibd + read_chrom are invariant across OMP_NUM_THREADS=1, 2, 4."""
    import json
    import subprocess
    from falconer.fam_impute.transmission import _kernel
    if not _kernel.available():
        return

    code = r"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.environ['TEST_API_DIR'])
import test_transmission_chain as tc
from falconer.fam_impute.transmission import (
    ChainOptions, LabelModel, SexMaps, read_chrom, trace_pedigree,
)
from falconer.fam_impute.transmission._carriers import MatePair, read_ibd
from falconer.ped_impute.segments import SegmentIndex

P, tg = tc.proto(nkids=2, mat='cousin', pat='aunt', lab=True)
cp = tc.compiled(P, tg, True)
L = 120.0
spec = tc.make_spec(cp, L=L, switch=0.005)
pts = tc.simulate_path(spec, L, np.random.default_rng(23))
gid = ['n%d' % v for v in range(len(P.mo))]
ids_obs = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
seg = SegmentIndex(tc.segments_from_path(spec.sp, ids_obs, pts, L, phased=True))
maps = SexMaps.uniform({'1': L}, 1.0)
labels = LabelModel.preset('phased', ids_obs, switch_per_cm=0.005)
opts = ChainOptions(prune=1e-6, knot_cm=15.0, lump_samples=8)
ct = trace_pedigree(cp, gid, seg, maps, labels, opts=opts, lumped='always')['1']
mo_id, fa_id = gid[int(tg[0])], gid[int(tg[1])]
kids = tuple(gid[v] for v in range(len(P.mo)) if P.mo[v] == tg[0] and P.fa[v] == tg[1])
cm, wk = read_ibd(ct, [MatePair(mo_id, fa_id, kids)])
rng = np.random.default_rng(29)
M = 100
x = np.linspace(1.0, L - 1.0, M)
f = rng.uniform(0.1, 0.5, M)
haps = (rng.random((len(ids_obs), M, 2)) < f[None, :, None]).astype(np.int8)
G = haps.sum(axis=2).astype(np.int8)
rd = read_chrom(ct, x, ids_obs, G, f, haps=haps, error=1e-3, couple=(mo_id, fa_id), probands=kids)
out = dict(
    log_z=float(ct.log_z),
    q=cm.q.ravel().tolist(),
    uncovered=cm.uncovered.ravel().tolist(),
    ibd=wk.ibd.ravel().tolist(),
    par_sum=rd.par_sum.ravel().tolist(),
    par_var=rd.par_var.ravel().tolist(),
)
print(json.dumps(out))
"""
    results = {}
    base_env = os.environ.copy()
    base_env['TEST_API_DIR'] = os.path.dirname(os.path.abspath(__file__))
    base_env['PYTHONPATH'] = ROOT + (':' + base_env['PYTHONPATH'] if base_env.get('PYTHONPATH') else '')
    for nt in (1, 2, 4):
        env = dict(base_env, OMP_NUM_THREADS=str(nt), OPENBLAS_NUM_THREADS=str(nt))
        proc = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True,
                              text=True, check=True)
        results[nt] = json.loads(proc.stdout.strip().splitlines()[-1])

    ref = results[1]
    for nt in (2, 4):
        cur = results[nt]
        assert abs(cur['log_z'] - ref['log_z']) <= 1e-13, (nt, cur['log_z'], ref['log_z'])
        for k in ('q', 'uncovered', 'ibd', 'par_sum', 'par_var'):
            a = np.asarray(ref[k], dtype=np.float64)
            b = np.asarray(cur[k], dtype=np.float64)
            assert np.max(np.abs(a - b)) <= 1e-13, (nt, k, float(np.max(np.abs(a - b))))


if __name__ == '__main__':
    import time
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            t = time.time()
            f()
            print('%-45s ok  %.1f s' % (k, time.time() - t))


def test_log_z_const_mixes_to_log_z_on_the_lumped_chain():
    """log_z_const (Z given each value of the constant bits) mixed with the constant bit's
    prior gives log_z, on the lumped chain as on the exact one: the per-value sums must carry
    the class sizes (they were off by -log 2 for an aunt, -log 4 for two aunts or a cousin).
    Checked on the C path and on the Python path."""
    import falconer.fam_impute.transmission._lumped as LM
    for kw in (dict(nkids=2, mat='aunt'), dict(nkids=3, mat='aunt', pat='aunt'),
               dict(nkids=2, mat='cousin')):
        P, tg = tc.proto(**kw)
        cp = tc.compiled(P, tg, True, unoriented=[tuple(tg)])
        spec = tc.make_spec(cp, L=300.0, ratio=3.0)
        pts = tc.simulate_path(spec, 300.0, np.random.default_rng(2))
        tr = tc.track_from_path(spec.sp, pts, 300.0)
        base_rerun = LM._BASE_RERUN
        for force_python in (False, True):
            if force_python:
                LM._BASE_RERUN = object()          # LumpedRunner.run then takes the Python path
            try:
                for chain in ('exact', 'lumped'):
                    r = run_chain(spec, tr, ChainOptions(prune=0.0), chain=chain)
                    mix = np.log(sum(0.5 * np.exp(v) for v in r.log_z_const.values()))
                    assert abs(mix - r.log_z) < 1e-9, (kw, chain, force_python, mix - r.log_z)
            finally:
                LM._BASE_RERUN = base_rerun
