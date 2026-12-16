#!/usr/bin/env python3
"""falconer.fam_impute.transmission, stage B: the chain over transmission states (TM-2; design
notes/fam_impute/descent_design.md sections 3.2-3.5, 4.3, 4.5.2).

Checks:
  * exactness against a dense brute-force chain (every compiled state, matrix exponentials of
    the restricted generator, breakpoint rate matrices, merged windows, label evidence), on
    the prototype's families and others (labels with switches, an unoriented couple with its
    orientation bit, knots), with the root forced at every interval: same posteriors at every
    site and same log Z;
  * equality with the design prototype's own brute-force chain (descent_sim.Model, ported
    below: loci 1 cM apart, its step and its signature emissions) at levels 1, 2 and 3, as the
    posterior of the joint partition (observed people and targets) at every locus and the
    log-likelihood;
  * pruning (discarded mass reported, posteriors close), the limits (live states, steps,
    start), restarts (counted, positioned) and on_contradiction='fail';
  * constant bits: log Z per value, priors per bit and as a joint table;
  * the observation track from segments equals the pair summaries of the states that made the
    segments (phased, unphased with IBD types, mixed labeled and unlabeled people);
  * maps (uniform, from arrays, popstatgensim's GenomeMap from Bherer et al.'s files) and
    label-switch tables;
  * dropped free labels: side-coded configurations and own-evidence posteriors;
  * with popstatgensim: a population on Bherer et al.'s sex-specific maps, true segments,
    trace_couple at cap 3 with the fallback, three data levels: the configuration weights are
    calibrated and the truth carries the weight where the posterior is confident; the
    transmission-map tables, fallback scopes, the over-limit mode and trace_pedigree with no
    targets.
Simulated data only.

    python3 tests/api/test_transmission_chain.py        (or: pytest tests/api)
"""
import importlib.util
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402

from falconer.fam_impute import transmission as T  # noqa: E402
from falconer.fam_impute.transmission._states import StateSpace, LimitExceeded  # noqa: E402
from falconer.fam_impute.transmission._maps import (SexMaps, PiecewiseMap, LabelModel,  # noqa: E402
                                                   SWITCH_PER_CM, resolve_labels)
from falconer.fam_impute.transmission._track import Track, build_track  # noqa: E402
from falconer.fam_impute.transmission._chain import (ChainSpec, ChainOptions, run_chain,  # noqa: E402
                                                     ChainError, two_state_posterior, _Runner)
from falconer.fam_impute.transmission._trace import (trace_couple, trace_pedigree,  # noqa: E402
                                                     trace_window, _config_key)
from falconer.ped_impute.segments import SegmentIndex  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'tm1_tests', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'test_transmission_compile.py'))
tm1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tm1)
proto, Full = tm1.proto, tm1.Full


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


# ---- helpers ------------------------------------------------------------------------------------

def compiled(P, tg, labeled, **kw):
    a = P.args()
    return T.compile_pedigree(a['mother'], a['father'], genotyped=a['genotyped'],
                              labeled=a['labeled'] if labeled else None, targets=tg,
                              sex=a['sex'], **kw)


def make_spec(cp, L=150.0, ratio=1.6, switch=0.0, fixed=None, evidence=(), const_prior=None):
    sp = StateSpace(cp, fixed)
    maps = SexMaps.uniform({'1': L}, ratio)
    lm = {v: PiecewiseMap([0, L], [0, switch * L]) for v in cp.label_bit}
    spec = ChainSpec.build(sp, maps, '1', label_maps=lm, const_prior=const_prior)
    spec.evidence = list(evidence)
    return spec


def simulate_path(spec, L, rng):
    """A path of compiled states on uniform maps (Gillespie): [(position, state)]."""
    sp = spec.sp
    cp = sp.cp
    E = len(cp.events)
    s = int(rng.integers(0, 2 ** cp.B)) if cp.B else 0
    for b, v in sp.fixed.items():
        s = (s & ~(1 << b)) | (v << b)
    rates = np.array([m.slope(0.0) for m in spec.maps]) / 100.0
    x, pts = 0.0, [(0.0, s)]
    while E:
        mi = np.array([spec.ev_base[k] ^ (((s >> int(spec.ev_orient[k])) & 1)
                                          if spec.ev_orient[k] >= 0 else 0) for k in range(E)])
        r = rates[mi] * sp.event_free
        R = r.sum()
        if R <= 0:
            break
        x += rng.exponential(1 / R)
        if x >= L:
            break
        s ^= cp.events[int(rng.choice(E, p=r / R))].mask
        pts.append((x, s))
    return pts


def track_from_path(sp, pts, L):
    codes = sp.pair_codes(sp.pack_ints([s for _, s in pts]))
    st, en, cs = [0.0], [], [codes[0]]
    for k in range(1, len(pts)):
        if (codes[k] != cs[-1]).any():
            en.append(pts[k][0])
            st.append(pts[k][0])
            cs.append(codes[k])
    en.append(L)
    return Track.manual('1', st, en, np.array(cs))


def brute(spec, track, opts):
    """Forward-backward over every state with dense operators: (log Z, posteriors per site,
    states).  Each step's operator is kept only on the rows and columns of the two compatible
    sets it joins (it is zero elsewhere), and a merged window's rows are built over all states."""
    R = _Runner(spec, track, opts)
    sp = spec.sp
    cp = sp.cp
    fm = sum(1 << b for b in sp.fixed)
    fv = sum(v << b for b, v in sp.fixed.items())
    allst = [s for s in range(2 ** cp.B) if (s & fm) == fv]
    P = sp.pack_ints(allst)
    n = len(allst)
    idx = {s: i for i, s in enumerate(allst)}
    codes = sp.pair_codes(P)
    C = [np.all(codes == track.codes[j], axis=1) for j in range(track.J)]
    mi = R._mapidx(P)
    flips = [np.array([idx[s ^ ev.mask] for s in allst]) for ev in cp.events]
    ops = []
    for k in range(R.K - 1):
        j, jn = R.itv[k], R.itv[k + 1]
        rows, cols = np.flatnonzero(C[j]), np.flatnonzero(C[jn])
        if j == jn:
            lens = R.cum[:, k + 1] - R.cum[:, k]
            pos = -np.ones(n, int)
            pos[rows] = np.arange(rows.size)
            A = np.zeros((rows.size, rows.size))
            for e in R._active(lens):
                f = pos[flips[e][rows]]
                v = lens[mi[rows, e]]
                ok = f >= 0
                A[np.flatnonzero(ok), f[ok]] += v[ok]
                A[np.arange(rows.size), np.arange(rows.size)] -= v
            M = scipy.linalg.expm(A)
        elif track.kind[j] == 0:
            rates = np.array([mm.slope(track.lo[j]) for mm in spec.maps])
            M = np.zeros((rows.size, n))
            for e in R._active(rates):
                M[np.arange(rows.size), flips[e][rows]] += rates[mi[rows, e]]
            M = M[:, cols]
        else:
            lens = np.array([(mm.at(track.hi[j]) - mm.at(track.lo[j])) / 100 for mm in spec.maps])
            M = np.zeros((rows.size, n))
            M[np.arange(rows.size), rows] = 1.0
            for e in R._active(lens):
                p = 0.5 * (1 - np.exp(-2 * lens[mi[:, e]]))
                # (M F)[:, t] = M[:, t] (1 - p_t) + M[:, flip(t)] p_flip(t)
                M = M * (1 - p)[None, :] + (M * p[None, :])[:, flips[e]]
            M = M[:, cols]
        ops.append((rows, cols, M))

    def fwd(a, op):
        rows, cols, M = op
        out = np.zeros(n)
        out[cols] = a[rows] @ M
        return out

    def bwd(b, op):
        rows, cols, M = op
        out = np.zeros(n)
        out[rows] = M @ b[cols]
        return out
    a = R._pi(P) * C[R.itv[0]] * R._emit(0, P)
    s = a.sum()
    logz = np.log(s)
    a = a / s
    fw = [a]
    for k in range(R.K - 1):
        a = fwd(a, ops[k]) * R._emit(k + 1, P)
        s = a.sum()
        logz += np.log(s)
        a = a / s
        fw.append(a)
    b = np.ones(n)
    post = [None] * R.K
    for k in range(R.K - 1, -1, -1):
        g = fw[k] * b
        post[k] = g / g.sum()
        if k:
            b = bwd(R._emit(k, P) * b, ops[k - 1])
            b /= b.sum()
    return logz, post, allst


def max_post_err(sp, res, post, allst):
    err = 0.0
    for k in range(len(post)):
        mine = dict(zip(sp.to_ints(res.live[k]), res.post[k]))
        for i, s in enumerate(allst):
            err = max(err, abs(mine.get(s, 0.0) - post[k][i]))
    return err


FAMILIES = [
    # (description, proto kwargs, labeled, switch per cM, unoriented, ratio)
    ('two sibs, an aunt per side', dict(nkids=2, mat='aunt', pat='aunt'), False, 0.0, False, 1.6),
    ('two sibs, an aunt per side, phased, switches', dict(nkids=2, mat='aunt', pat='aunt', lab=True),
     True, 0.02, False, 1.6),
    ('two sibs, maternal grandparents, phased', dict(nkids=2, mat='gp', lab=True), True, 0.0, False,
     1.6),
    ('two sibs, a cousin', dict(nkids=2, mat='cousin'), False, 0.0, False, 1.6),
    ('lone child, grandparents both sides', dict(nkids=1, mat='gp', pat='gp'), False, 0.0, False, 1.6),
    ('three sibs, unoriented couple, phased', dict(nkids=3, mat='aunt', lab=True), True, 0.01, True,
     3.0),
    ('half-sib, phased', dict(nkids=2, halfsib=True, lab=True), True, 0.0, False, 1.6),
]


# ---- exactness --------------------------------------------------------------------------------

def test_brute_force_continuous():
    """The lazy rooted chain (no pruning) equals forward-backward over every state, at every
    site and for log Z, whatever the root."""
    for name, kw, labeled, switch, unor, ratio in FAMILIES:
        P, tg = proto(**kw)
        cp = compiled(P, tg, labeled, unoriented=[tuple(tg)] if unor else ())
        spec = make_spec(cp, L=150.0 if not unor else 300.0, ratio=ratio, switch=switch)
        rng = np.random.default_rng(7)
        pts = simulate_path(spec, spec.maps[0].length, rng)
        tr = track_from_path(spec.sp, pts, spec.maps[0].length)
        opts = ChainOptions(prune=0.0, knot_cm=20.0)
        lz, post, allst = brute(spec, tr, opts)
        roots = sorted({0, tr.J // 2, tr.J - 1, None} - {None}) + [None]
        for root in roots:
            opts.root = root
            res = run_chain(spec, tr, opts)
            err = max_post_err(spec.sp, res, post, allst)
            assert err < 1e-9, (name, root, err)
            assert abs(res.log_z - lz) < 1e-8 * max(1, abs(lz)), (name, root, res.log_z, lz)


def test_brute_force_evidence_and_windows():
    """Origin evidence and priors, merged windows (exact and limited), against brute force."""
    P, tg = proto(nkids=2, mat='aunt', pat='aunt', lab=True)
    cp = compiled(P, tg, True)
    lb = sorted(cp.label_bit.values())
    ev = [(0.0, lb[0], -1, 0.9), (60.0, lb[1], -1, 0.2), (120.0, lb[2], -1, 0.7)]
    spec = make_spec(cp, switch=0.01, evidence=ev)
    pts = simulate_path(spec, 150.0, np.random.default_rng(3))
    tr = track_from_path(spec.sp, pts, 150.0)
    for root in (None, 0):
        opts = ChainOptions(prune=0.0, root=root)
        res = run_chain(spec, tr, opts)
        lz, post, allst = brute(spec, tr, opts)
        assert max_post_err(spec.sp, res, post, allst) < 1e-9
        assert abs(res.log_z - lz) < 1e-8 * abs(lz)
    # windows: gaps of 0.6 cM around every breakpoint, exact
    g = 0.3
    st = np.r_[tr.start[0], tr.start[1:] + g]
    en = np.r_[tr.end[:-1] - g, tr.end[-1]]
    trw = Track.manual('1', st, en, tr.codes)
    opts = ChainOptions(prune=0.0)
    res = run_chain(spec, trw, opts)
    lz, post, allst = brute(spec, trw, opts)
    assert max_post_err(spec.sp, res, post, allst) < 1e-9
    assert abs(res.log_z - lz) < 1e-8 * abs(lz)
    # at most kmax events per window: below the exact likelihood, and rising to it with kmax
    lzk = [run_chain(spec, Track.manual('1', st, en, tr.codes, kmax=k), opts).log_z
           for k in (1, 2, 3, 4)]
    assert np.all(np.diff(lzk) > 0) and lzk[-1] <= res.log_z + 1e-12
    assert res.log_z - lzk[1] < 1e-2 and res.log_z - lzk[3] < 1e-5


# ---- the prototype's own chain ------------------------------------------------------------------

class ProtoModel:
    """descent_sim.Model of the design prototype (notes/fam_impute/descent_design_sim), the
    parts its chain uses: the free axes, the class map, the label states and the 1 cM step."""

    def __init__(self, P, phased, d_f, d_m, poo=False):
        mo, fa, sex, gen = P.mo, P.fa, P.sex, P.gen
        nP = len(mo)
        self.founders = [i for i in range(nP) if mo[i] < 0]
        fidx = {f: k for k, f in enumerate(self.founders)}
        self.geno = [i for i in range(nP) if gen[i]]
        th = lambda d: 0.5 * (1 - np.exp(-2 * d))   # noqa: E731
        theta = (th(d_f), th(d_m))
        self.mei = [(i, u) for i in range(nP) if mo[i] >= 0 for u in (0, 1)]
        self.mpar = [mo[i] if u == 0 else fa[i] for i, u in self.mei]
        self.axis = [-1] * len(self.mei)
        self.groups, self.indep = [], []
        nb = 0
        for p in range(nP):
            ms = [k for k in range(len(self.mei)) if self.mpar[k] == p]
            if not ms:
                continue
            sym = mo[p] < 0 and not (phased and gen[p])
            th_p = theta[sex[p]]
            if sym:
                axes = []
                for k in ms[1:]:
                    self.axis[k] = nb
                    axes.append(nb)
                    nb += 1
                self.groups.append((ms[0], axes, th_p))
            else:
                for k in ms:
                    self.axis[k] = nb
                    self.indep.append((nb, th_p))
                    nb += 1
        self.sig_ax = {}
        if phased and not poo:
            for i in self.geno:
                if mo[i] >= 0:
                    self.sig_ax[i] = nb
                    nb += 1
        self.nb, self.nS = nb, 1 << nb
        bits = (np.arange(self.nS)[:, None] >> np.arange(nb)[None, :]) & 1
        cm = np.zeros((self.nS, nP, 2), np.int64)
        for f in self.founders:
            cm[:, f, 0], cm[:, f, 1] = 2 * fidx[f], 2 * fidx[f] + 1
        for k, (i, u) in enumerate(self.mei):
            b = bits[:, self.axis[k]] if self.axis[k] >= 0 else np.zeros(self.nS, np.int64)
            p = self.mpar[k]
            cm[:, i, u] = np.where(b == 0, cm[:, p, 0], cm[:, p, 1])
        self.cm = cm
        sigma = np.zeros((self.nS, nP), np.int64)
        for i, ax in self.sig_ax.items():
            sigma[:, i] = bits[:, ax]
        o0 = np.where(sigma == 0, cm[..., 0], cm[..., 1])
        o1 = np.where(sigma == 0, cm[..., 1], cm[..., 0])
        self.obs = np.stack([o0, o1], -1)

    def step(self, a):
        nb = self.nb
        for ax, th in self.indep:
            a = (1 - th) * a + th * np.flip(a, nb - ax)
        for _, axes, th in self.groups:
            for ax in axes:
                a = (1 - th) * a + th * np.flip(a, nb - ax)
            if axes:
                a = (1 - th) * a + th * np.flip(a, [nb - ax for ax in axes])
        return a


def _codes_of_ids(ids, lab):
    """Pair codes (cp.pair_index order) from (k, n_O, 2) founder ids in label order."""
    out = []
    no = ids.shape[1]
    for a, b in itertools.combinations(range(no), 2):
        A0, A1, B0, B1 = ids[:, a, 0], ids[:, a, 1], ids[:, b, 0], ids[:, b, 1]
        if lab[a] and lab[b]:
            c = (A0 == B0) + 2 * (A0 == B1) + 4 * (A1 == B0) + 8 * (A1 == B1)
        elif lab[a]:
            c = (A0 == B0) + (A0 == B1) + 3 * ((A1 == B0).astype(int) + (A1 == B1))
        elif lab[b]:
            c = (B0 == A0) + (B0 == A1) + 3 * ((B1 == A0).astype(int) + (B1 == A1))
        else:
            c = np.maximum((A0 == B0).astype(int) + (A1 == B1), (A0 == B1).astype(int) + (A1 == B0))
        out.append(c)
    return np.stack(out, 1) if out else np.zeros((ids.shape[0], 0), int)


def _proto_partitions(M, cp, lab, targets):
    """The joint partition of every prototype state, in the compiled pedigree's slot codes."""
    no = len(M.geno)
    out = []
    for s in range(M.nS):
        cls = {}
        for j, v in enumerate(M.geno):
            h = M.obs[s, v]
            cls.setdefault(int(h[0]), []).append(2 * j)
            cls.setdefault(int(h[1]), []).append(2 * j + 1 if lab[j] else 2 * j)
        for t, v in enumerate(targets):
            ex = bool(cp.target_exchangeable[t])
            for u in (0, 1):
                cls.setdefault(int(M.cm[s, v, u]), []).append(2 * no + 2 * t + (0 if ex else u))
        out.append(T.Partition(tuple(sorted(tuple(sorted(c)) for c in cls.values()))))
    return out


def test_prototype_chain():
    """The chain on loci 1 cM apart (zero-length intervals joined by exact windows) equals the
    prototype's brute-force chain: the joint partition's posterior at every locus, and the
    log-likelihood, at levels 1, 2 and 3."""
    ratio = 1.6
    d_m = 0.01 * 2 / (1 + ratio)
    d_f = ratio * d_m
    fams = [dict(nkids=2, mat='aunt', pat='aunt'), dict(nkids=2, mat='gp'),
            dict(nkids=2, mat='cousin'), dict(nkids=1, mat='aunt', father_geno=True),
            dict(nkids=2, halfsib=True), dict(nkids=2, mat='aunt2')]
    nL = 40
    for kw in fams:
        for level in ('unphased', 'phased', 'poo'):
            phased = level != 'unphased'
            P, tg = proto(lab=phased, **kw)
            M = ProtoModel(P, phased, d_f, d_m, poo=level == 'poo')
            cp = compiled(P, tg, phased)
            fixed = {b: 1 for b in cp.label_bit.values()} if level == 'poo' else None
            spec = make_spec(cp, L=float(nL - 1), ratio=ratio, fixed=fixed)
            sp = spec.sp
            assert cp.B - len(sp.fixed) == M.nb
            # a path of compiled states, one step per locus
            rng = np.random.default_rng(11)
            s = int(rng.integers(0, 2 ** cp.B)) if cp.B else 0
            for b, v in sp.fixed.items():
                s = (s & ~(1 << b)) | (v << b)
            path = [s]
            th = [0.5 * (1 - np.exp(-2 * (d_f if e.sex0 == 0 else d_m))) if e.kind == 0 else 0.0
                  for e in cp.events]
            for _ in range(1, nL):
                for e, t in zip(cp.events, th):
                    if rng.random() < t:
                        s ^= e.mask
                path.append(s)
            codes = sp.pair_codes(sp.pack_ints(path))
            x = np.arange(nL, dtype=float)
            tr = Track.manual('1', x, x, codes)
            res = run_chain(spec, tr, ChainOptions(prune=0.0, knot_cm=10.0))
            # the prototype: uniform start, its step, emissions = signature match
            lab = cp.labeled[cp.observed].astype(bool)
            pc = _codes_of_ids(M.obs[:, M.geno, :], lab)
            em = np.stack([np.all(pc == codes[k], axis=1) for k in range(nL)]).astype(float)
            shp = (1,) + (2,) * M.nb                 # the prototype keeps a leading row axis
            a = np.full(M.nS, 1.0 / M.nS) * em[0]
            ll = np.log(a.sum())
            a /= a.sum()
            fw = [a]
            for k in range(1, nL):
                a = M.step(a.reshape(shp)).reshape(M.nS) * em[k]
                ll += np.log(a.sum())
                a /= a.sum()
                fw.append(a)
            b = np.ones(M.nS)
            gam = [None] * nL
            for k in range(nL - 1, -1, -1):
                g = fw[k] * b
                gam[k] = g / g.sum()
                b = M.step((b * em[k]).reshape(shp)).reshape(M.nS)
                b /= b.sum()
            parts = _proto_partitions(M, cp, lab, tg)
            for k in range(nL):
                mine = {}
                pp, _, w = sp.configurations(res.live[k], res.post[k])
                for p, x_ in zip(pp, w):
                    mine[p] = mine.get(p, 0.0) + x_
                ref = {}
                for st_, x_ in enumerate(gam[k]):
                    if x_ > 0:
                        ref[parts[st_]] = ref.get(parts[st_], 0.0) + x_
                for p in set(mine) | set(ref):
                    assert abs(mine.get(p, 0.0) - ref.get(p, 0.0)) < 1e-9, (kw, level, k)
            assert abs(res.log_z - ll) < 1e-8 * max(1, abs(ll)), (kw, level, res.log_z, ll)


# ---- pruning, limits, restarts --------------------------------------------------------------------

def test_pruning_limits_restarts():
    P, tg = proto(nkids=2, mat='cousin', pat='aunt', lab=True)
    cp = compiled(P, tg, True)
    spec = make_spec(cp, L=200.0, switch=0.005)
    pts = simulate_path(spec, 200.0, np.random.default_rng(5))
    tr = track_from_path(spec.sp, pts, 200.0)
    ex = run_chain(spec, tr, ChainOptions(prune=0.0))
    pr = run_chain(spec, tr, ChainOptions(prune=1e-3))
    assert pr.diagnostics['discarded'] > 0
    assert pr.diagnostics['states'] < ex.diagnostics['states']
    tv = 0.0
    for k in range(ex.pos.size):
        a = dict(zip(spec.sp.to_ints(ex.live[k]), ex.post[k]))
        b = dict(zip(spec.sp.to_ints(pr.live[k]), pr.post[k]))
        tv = max(tv, 0.5 * sum(abs(a.get(s, 0) - b.get(s, 0)) for s in set(a) | set(b)))
    assert tv < 0.05, tv
    assert pr.log_z <= ex.log_z + 1e-9
    d = ex.diagnostics
    assert d['limits']['max_live'] == ChainOptions().max_live and d['restarts'] == 0
    assert raises(LimitExceeded, run_chain, spec, tr, ChainOptions(max_live=2, prune=0.0))
    assert raises(LimitExceeded, run_chain, spec, tr, ChainOptions(max_steps=50, prune=0.0))
    e = None
    try:
        run_chain(spec, tr, ChainOptions(start_steps=1, prune=0.0))
    except LimitExceeded as x:
        e = x
    assert e is not None and e.what == 'start'
    # a contradictory interval: a breakpoint no single event explains
    j = int(np.argmax(np.abs(np.diff(tr.codes.astype(int), axis=0)).sum(axis=1) > 0))
    codes = tr.codes.copy()
    k = tr.J // 2
    other = None
    for kk in range(tr.J):
        if (tr.codes[kk] != tr.codes[k]).sum() >= 3:
            other = kk
            break
    if other is None:
        other = j
    codes[k] = tr.codes[other]
    trc = Track.manual('1', tr.start, tr.end, codes)
    r = run_chain(spec, trc, ChainOptions(prune=0.0))
    if r.diagnostics['restarts']:
        assert len(r.diagnostics['restart_pos']) == r.diagnostics['restarts']
        assert raises(ChainError, run_chain, spec, trc, ChainOptions(prune=0.0,
                                                                     on_contradiction='fail'))
    # intervals no state explains are dropped: a restart over the gap, reported with its length
    imp = 15 if cp.labeled[cp.observed].all() else 2
    k = tr.J // 2
    codes = tr.codes.copy()
    codes[k] = imp
    codes[0] = imp
    trc = Track.manual('1', tr.start, tr.end, codes, kind=np.r_[tr.kind], kmax=tr.kmax)
    r = run_chain(spec, trc, ChainOptions(prune=0.0))
    d = r.diagnostics
    assert d['skipped'] == [(tr.start[0], tr.end[0]), (tr.start[k], tr.end[k])]
    assert abs(d['skipped_cm'] - (tr.end[0] - tr.start[0] + tr.end[k] - tr.start[k])) < 1e-12
    assert d['restarts'] == 1 and d['restart_pos'] == [(tr.end[k - 1], tr.start[k + 1])]
    assert r.track.J == tr.J - 2 and np.isfinite(r.log_z)
    assert r.pos.min() >= tr.start[1] and not ((r.pos > tr.start[k]) & (r.pos < tr.end[k])).any()
    assert raises(ChainError, run_chain, spec, trc, ChainOptions(on_contradiction='fail'))
    # an impossible observation everywhere
    bad = tr.codes.copy()
    bad[:] = 15 if cp.labeled[cp.observed].all() else 2
    assert raises(ChainError, run_chain, spec, Track.manual('1', tr.start, tr.end, bad),
                  ChainOptions(prune=0.0))


def test_unconstrained_pairs():
    """A negative pair code leaves the pair unconstrained, in the compiler's search, the
    vectorized check and the chain; an interval a single pair makes impossible is kept when
    that pair is unconstrained."""
    P, tg = proto(nkids=2, mat='aunt', pat='aunt')
    cp = compiled(P, tg, False)
    spec = make_spec(cp, L=100.0)
    sp = spec.sp
    allst = sp.pack_ints(list(range(2 ** cp.B)))
    free = -np.ones(sp.n_pairs, np.int8)
    S, _, _ = sp.start(free)
    assert S.shape[0] == 2 ** cp.B and sp.consistent(allst, free).all()
    pts = simulate_path(spec, 100.0, np.random.default_rng(2))
    tr = track_from_path(sp, pts, 100.0)
    # the two sibs (pair 0 among the observed): IBD 2 is impossible with... an aunt sharing
    # with both on different sides; find a pair and a code that empties an interval
    k = tr.J // 2
    hit = None
    for p in range(sp.n_pairs):
        for c in range(3):
            codes = tr.codes[k].copy()
            codes[p] = c
            if sp.start(codes, cap=1)[0].shape[0] == 0:
                hit = (p, c)
                break
        if hit:
            break
    assert hit is not None
    p, c = hit
    codes = tr.codes.copy()
    codes[k, p] = c
    bad = Track.manual('1', tr.start, tr.end, codes, kind=tr.kind, kmax=tr.kmax)
    r = run_chain(spec, bad, ChainOptions(prune=0.0))
    assert r.diagnostics['skipped'] == [(tr.start[k], tr.end[k])]
    codes[:, p] = -1
    un = Track.manual('1', tr.start, tr.end, codes, kind=tr.kind, kmax=tr.kmax)
    r = run_chain(spec, un, ChainOptions(prune=0.0))
    assert r.diagnostics['skipped'] == [] and r.track.J == tr.J
    # the compiler's search agrees with the vectorized check on every state
    for j in range(tr.J):
        S, _, _ = sp.start(codes[j])
        ok = sp.consistent(allst, codes[j])
        assert np.array_equal(sp.to_ints(S), np.flatnonzero(ok))


def test_constant_bits():
    """log Z per value of the orientation bit; priors per bit and as a joint table."""
    P, tg = proto(nkids=3, lab=True)
    cp = compiled(P, tg, True, unoriented=[tuple(tg)])
    ob = cp._orient_bits[0]
    spec = make_spec(cp, L=300.0, ratio=3.0)
    pts = simulate_path(spec, 300.0, np.random.default_rng(2))
    tr = track_from_path(spec.sp, pts, 300.0)
    r = run_chain(spec, tr, ChainOptions(prune=0.0))
    assert set(r.log_z_const) == {(0,), (1,)} and r.const_bits == [ob]
    lz = np.log(0.5 * np.exp(r.log_z_const[(0,)]) + 0.5 * np.exp(r.log_z_const[(1,)]))
    assert abs(lz - r.log_z) < 1e-9
    p1 = np.exp(r.log_z_const[(1,)]) / (np.exp(r.log_z_const[(0,)]) + np.exp(r.log_z_const[(1,)]))
    assert abs(r.orientation[ob] - p1) < 1e-9
    for prior in ({ob: 0.8}, {(0,): 0.2, (1,): 0.8}):
        spec2 = make_spec(cp, L=300.0, ratio=3.0, const_prior=prior)
        r2 = run_chain(spec2, tr, ChainOptions(prune=0.0))
        for k, v in r.log_z_const.items():
            assert abs(r2.log_z_const[k] - v) < 1e-9
        lz2 = np.log(0.2 * np.exp(r.log_z_const[(0,)]) + 0.8 * np.exp(r.log_z_const[(1,)]))
        assert abs(r2.log_z - lz2) < 1e-9
        lzb, post, allst = brute(spec2, tr, ChainOptions(prune=0.0))
        assert abs(lzb - r2.log_z) < 1e-9 and max_post_err(spec2.sp, r2, post, allst) < 1e-9


# ---- the track from segments ----------------------------------------------------------------------

def segments_from_path(sp, ids, pts, L, phased=True):
    """A segments table (dict) from a path of states: the runs where two observed people's
    alleles carry the same founder allele (haplotype indices = labels when phased; unphased:
    hap -1 and ibd_type 1 or 2 runs)."""
    H = sp.observed_ids(sp.pack_ints([s for _, s in pts]))          # (k, n_O, 2)
    xs = np.r_[[p for p, _ in pts], L]
    rows = {k: [] for k in ('id1', 'hap1', 'id2', 'hap2', 'chrom', 'start_cm', 'end_cm', 'ibd_type')}
    no = H.shape[1]

    def runs(flag):
        out, k = [], 0
        while k < flag.size:
            if flag[k]:
                e = k
                while e + 1 < flag.size and flag[e + 1]:
                    e += 1
                out.append((xs[k], xs[e + 1]))
                k = e + 1
            else:
                k += 1
        return out
    for a, b in itertools.combinations(range(no), 2):
        if phased:
            for x in (0, 1):
                for y in (0, 1):
                    for s, e in runs(H[:, a, x] == H[:, b, y]):
                        for k_, v in zip(rows, (ids[a], x, ids[b], y, '1', s, e, 1)):
                            rows[k_].append(v)
        else:
            A0, A1, B0, B1 = H[:, a, 0], H[:, a, 1], H[:, b, 0], H[:, b, 1]
            cnt = np.maximum((A0 == B0).astype(int) + (A1 == B1), (A0 == B1).astype(int) + (A1 == B0))
            for t in (1, 2):
                for s, e in runs(cnt == t):
                    for k_, v in zip(rows, (ids[a], -1, ids[b], -1, '1', s, e, t)):
                        rows[k_].append(v)
    return {k: np.array(v) for k, v in rows.items()}


def test_track_from_segments():
    for kw, labmask in ((dict(nkids=2, mat='aunt', pat='gp', lab=True), None),
                        (dict(nkids=3, mat='aunt', pat='aunt'), None),
                        (dict(nkids=2, mat='aunt', pat='aunt', lab=True), 'mixed')):
        P, tg = proto(**kw)
        a = P.args()
        lab = a['labeled'].copy()
        if labmask == 'mixed':
            lab[np.flatnonzero(lab)[::2]] = False
        cp = T.compile_pedigree(a['mother'], a['father'], genotyped=a['genotyped'],
                                labeled=lab, targets=tg, sex=a['sex'])
        spec = make_spec(cp, L=200.0)
        sp = spec.sp
        pts = simulate_path(spec, 200.0, np.random.default_rng(4))
        ids = ['p%d' % j for j in range(cp.observed.size)]
        phased = bool(cp.labeled.any())
        tab = segments_from_path(sp, ids, pts, 200.0, phased=phased)
        tr = build_track(sp, ids, SegmentIndex(tab), '1', 200.0)
        mids = 0.5 * (tr.start + tr.end)
        xs = np.array([p for p, _ in pts])
        st = [pts[int(np.searchsorted(xs, m, side='right') - 1)][1] for m in mids]
        assert (sp.pair_codes(sp.pack_ints(st)) == tr.codes).all()
        ref = track_from_path(sp, pts, 200.0)
        assert tr.J == ref.J and (tr.codes == ref.codes).all()
        # a tolerance merges close breakpoints into windows
        trw = build_track(sp, ids, SegmentIndex(tab), '1', 200.0, tol_cm=5.0)
        assert trw.J <= tr.J and (trw.kind == 1).any() == (trw.J < tr.J)


# ---- maps and labels --------------------------------------------------------------------------

def test_maps_and_labels():
    m = SexMaps.uniform({'a': 100.0}, 1.6)
    f, ml = m.sex_map('a', 0), m.sex_map('a', 1)
    assert abs(f.slope(50.0) / ml.slope(50.0) - 1.6) < 1e-12
    assert abs(0.5 * (f.at(100.0) + ml.at(100.0)) - 100.0) < 1e-9 and m.sex_specific
    m2 = SexMaps.from_arrays([0, 0, 1], [10.0, 40.0, 5.0], [50.0, 20.0],
                             pos_cm_female=[15.0, 50.0, 6.0], pos_cm_male=[5.0, 30.0, 4.0],
                             chrom_cm_female=[60.0, 24.0], chrom_cm_male=[40.0, 16.0])
    assert m2.chroms == ['0', '1'] and abs(m2.sex_map('0', 0).at(25.0) - 32.5) < 1e-9
    assert abs(m2.sex_map('0', 1).slope(20.0) - 25.0 / 30.0) < 1e-12
    lm = LabelModel.preset('phased', ['x', 'y'], switch_per_cm=0.01)
    lm.switch_table.append(('x', '0', 10.0, 20.0, 0.5 - 1e-15))
    sw = lm.switch_map('x', '0', 50.0)
    # 0.01 switches per cM over 10 cM: 0.1 expected switches, 10 cM of the switch map (the chain
    # reads map / 100 as the expected number of events)
    assert abs(sw.at(10.0) - 10.0) < 1e-12 and sw.at(20.0) - sw.at(10.0) > 100
    # the label's flip probability over 100 cM at the default rate: 3.3 expected switches
    from falconer.fam_impute.transmission._chain import two_state_posterior
    sm = LabelModel.preset('phased', ['z']).switch_map('z', '0', 100.0)
    post = two_state_posterior(np.array([0.0, 100.0]), sm, 1.0 - 1e-12, [])
    post = post[0] if isinstance(post, tuple) else post
    assert abs(post[1] - 0.5 * (1.0 + np.exp(-2.0 * 3.3))) < 1e-9
    assert lm.has_switches('y', '0')
    assert not LabelModel.preset('phased', ['y'], switch_per_cm=0.0).has_switches('y', '0')
    assert LabelModel.preset('phased', ['y']).switch_per_cm == SWITCH_PER_CM == 0.033
    lo = LabelModel.preset('origin', ['x'], origin={'x': 0.9})
    assert lo.prior('x') == 0.9 and lo.prior('z') == 0.5
    assert LabelModel.preset('unphased').labeled == set()
    # own-evidence posterior of a free label
    pos = np.linspace(0, 100, 11)
    out, ll = two_state_posterior(pos, PiecewiseMap([0, 100], [0, 0]), 0.5, [(50.0, 0.9)])
    assert np.allclose(out, 0.9) and abs(ll - np.log(0.5)) < 1e-12
    out, _ = two_state_posterior(pos, PiecewiseMap([0, 100], [0, 100]), 0.5, [(50.0, 0.9)])
    assert out[5] > 0.89 and abs(out[0] - 0.5) < abs(out[4] - 0.5)
    psg = _psgs()
    if psg is not None:
        gm = _bherer(psg, 600)
        if gm is not None:
            sm = SexMaps.from_genome_map(gm, names=['21', '22'])
            assert sm.sex_specific and sm.chroms == ['21', '22']
            x = np.asarray(gm.pos_cm)[np.asarray(gm.chrom) == 0]
            assert np.allclose(sm.sex_map('21', 0).at(x), gm.to_sex_cm(0, np.zeros(x.size, int), x),
                               atol=1e-6)


def test_dropped_label_side_coded():
    """A labeled child who shares no segment: her label bit is dropped, configurations name her
    alleles by side, and her label posterior comes from her own evidence."""
    P, tg = proto(nkids=1, mat='aunt', lab=True)        # an aunt and a niece who share nothing
    a = P.args()
    n = len(P.mo)
    ids = np.array(['n%d' % i for i in range(n)])
    gen = a['genotyped']
    win = dict(nodes=np.arange(n), mother=a['mother'], father=a['father'], genotyped=gen,
               sex=a['sex'], targets=np.array(tg))
    tab = {k: np.array(v) for k, v in dict(id1=[], hap1=[], id2=[], hap2=[], chrom=[],
                                            start_cm=[], end_cm=[]).items()}
    tab['chrom'] = tab['chrom'].astype(str)
    tab['start_cm'] = tab['start_cm'].astype(float)
    tab['end_cm'] = tab['end_cm'].astype(float)
    child = [i for i in range(n) if gen[i] and P.mo[i] >= 0 and P.mo[i] in tg][0]
    lm = LabelModel.preset('phased', ids[gen], switch_per_cm=0.0)
    lm.origin_evidence.append((ids[child], '1', 10.0, 30.0, 0.8))
    maps = SexMaps.uniform({'1': 100.0}, 1.6)
    out = trace_window(win, ids, _EmptySegs(), maps, lm)['1']
    assert out.status == 'ok' and ids[child] in out.side_coded
    assert np.allclose(out.label_post[ids[child]][out.pos >= 20.0][:1], 0.8, atol=1e-9) or \
        abs(out.label_post[ids[child]].max() - 0.8) < 1e-9
    labs = {m[2] for key in out.keys for cls in key for m in cls if m[1] == ids[child]}
    assert labs <= {2, 3} and labs


def test_default_labels_phased():
    """D-0159: stage B reads segments phased by default (every genotyped person labeled, the
    J-3 census's switch rate); 'unphased' on request; unphased segments under the default raise
    an error naming the option."""
    lm = resolve_labels(None, ['a', 'b'])
    assert lm.labeled == {'a', 'b'} and lm.switch_per_cm == SWITCH_PER_CM
    assert resolve_labels('phased', ['a']).labeled == {'a'}
    assert resolve_labels('unphased', ['a', 'b']).labeled == set()
    assert resolve_labels(lm, []) is lm
    assert raises(ValueError, resolve_labels, 'bogus', ['a'])
    # a window: an aunt and a niece, both genotyped
    P, tg = proto(nkids=1, mat='aunt', lab=True)
    a = P.args()
    n = len(P.mo)
    ids = np.array(['n%d' % i for i in range(n)])
    gen = a['genotyped']
    win = dict(nodes=np.arange(n), mother=a['mother'], father=a['father'], genotyped=gen,
               sex=a['sex'], targets=np.array(tg))
    maps = SexMaps.uniform({'1': 100.0}, 1.6)
    d = trace_window(win, ids, _EmptySegs(), maps)['1']
    e = trace_window(win, ids, _EmptySegs(), maps, LabelModel.preset('phased', ids[gen]))['1']
    assert d.status == e.status == 'ok' and d.keys == e.keys and abs(d.log_z - e.log_z) < 1e-12
    assert sorted(d.side_coded) == sorted(e.side_coded) and d.side_coded
    u = trace_window(win, ids, _EmptySegs(), maps, 'unphased')['1']
    assert u.status == 'ok' and not u.side_coded
    # unphased segments: the default raises and names the option; 'unphased' reads them
    g = ids[gen].tolist()
    tab = dict(id1=np.array([g[0]]), id2=np.array([g[1]]), hap1=np.array([-1]),
               hap2=np.array([-1]), chrom=np.array(['1']), start_cm=np.array([20.0]),
               end_cm=np.array([40.0]))
    segs = SegmentIndex(tab)
    assert not segs.phased
    try:
        trace_window(win, ids, segs, maps)
        assert False, 'the phased default must reject unphased segments'
    except ValueError as err:
        assert "labels='unphased'" in str(err)
    assert raises(ValueError, resolve_labels, 'phased', g, segs)
    assert trace_window(win, ids, segs, maps, 'unphased')['1'].status in ('ok', 'failed')


def _shares_with(ct, u, others):
    """(K,) posterior weight of the configurations where an allele of `u` shares a class with
    an allele of someone in `others`."""
    out = np.zeros(ct.pos.size)
    for k in range(ct.pos.size):
        ix, w = ct.configs[k]
        for i, wt in zip(ix.tolist(), w.tolist()):
            if any({m[1] for m in cls} & {u} and {m[1] for m in cls} & set(others)
                   for cls in ct.keys[i]):
                out[k] += wt
    return out


def test_uncalled_member_unconstrained():
    """A genotyped window member without IBD calls (`called`): every pair with her is left
    unconstrained, not read as sharing nothing (code 0); her segments, if given, are ignored;
    she is unlabeled under the phased default and stays in the configurations; the
    diagnostics count her and her pairs.  Same through `trace_couple`."""
    from falconer.fam_impute import FamilyGraph
    P, tg = proto(nkids=2, mat='aunt', pat='aunt', lab=True)
    a = P.args()
    n = len(P.mo)
    ids = np.array(['n%d' % i for i in range(n)])
    gen = a['genotyped']
    cp = compiled(P, tg, True)
    spec = make_spec(cp, L=200.0)
    pts = simulate_path(spec, 200.0, np.random.default_rng(7))
    obs = [ids[int(cp.nodes[v])] for v in cp.observed.tolist()]
    tab = segments_from_path(spec.sp, obs, pts, 200.0)
    kids = [ids[i] for i in range(n) if P.mo[i] in tg]
    aunt = [ids[i] for i in range(n) if gen[i] and ids[i] not in kids and P.mo[i] >= 0
            and P.mo[i] == P.mo[tg[0]]][0]                    # the mother's genotyped sister
    assert any((x == aunt and y in kids) or (y == aunt and x in kids)
               for x, y in zip(tab['id1'], tab['id2'])), 'the seed must give aunt-niece sharing'
    drop = (tab['id1'] == aunt) | (tab['id2'] == aunt)
    full = SegmentIndex(tab)
    cut = SegmentIndex({k: v[~drop] for k, v in tab.items()})
    win = dict(nodes=np.arange(n), mother=a['mother'], father=a['father'], genotyped=gen,
               sex=a['sex'], targets=np.array(tg))
    maps = SexMaps.uniform({'1': 200.0}, 1.6)
    called = [x for x in ids[gen].tolist() if x != aunt]
    opts = ChainOptions(prune=0.0)
    # without the guard: her missing calls read as "shares nothing"
    ref = trace_window(win, ids, cut, maps, opts=opts)['1']
    assert ref.status == 'ok' and ref.diagnostics['uncalled'] == 0
    assert _shares_with(ref, aunt, kids).max() < 1e-12
    # with it: her pairs unconstrained, and her segments ignored even when given
    g = trace_window(win, ids, cut, maps, opts=opts, called=called)['1']
    g2 = trace_window(win, ids, full, maps, opts=opts, called=called)['1']
    no = int(gen.sum())
    assert g.status == g2.status == 'ok'
    assert g.uncalled == [aunt] and g.diagnostics['uncalled'] == 1
    assert g.diagnostics['pairs_uncalled'] == no - 1
    assert g.diagnostics['pairs_unconstrained'] >= no - 1
    assert sum(aunt in pr for pr in g.unconstrained) == no - 1
    assert g.keys == g2.keys and abs(g.log_z - g2.log_z) < 1e-9
    assert all(np.allclose(x[1], y[1]) for x, y in zip(g.configs, g2.configs))
    assert _shares_with(g, aunt, kids).max() > 0.05             # the pedigree prior
    # unlabeled under the phased default: alleles named -1, no label posterior, not side-coded
    labs = {m[2] for key in g.keys for cls in key for m in cls if m[1] == aunt}
    assert labs == {-1} and aunt not in g.label_post and aunt not in g.side_coded
    # the same as passing her pairs as unconstrained, with her unlabeled
    pairs = [(aunt, x) for x in called]
    h = trace_window(win, ids, cut, maps, LabelModel.preset('phased', called), opts=opts,
                     unconstrained=pairs)['1']
    assert h.keys == g.keys and abs(h.log_z - g.log_z) < 1e-9 and h.diagnostics['uncalled'] == 0
    assert raises(TypeError, trace_window, win, ids, cut, maps, called=aunt)
    # trace_couple: the couple's window, the outside mask over called members only
    row = np.full(n, -1)
    row[np.flatnonzero(gen)] = np.arange(int(gen.sum()))
    fam = FamilyGraph(a['mother'], a['father'], row, sex=a['sex'])
    cps = fam.couples()
    c = int(np.flatnonzero((cps.mother == tg[0]) & (cps.father == tg[1]))[0])
    ct = trace_couple(fam, c, full, maps, ids=ids, called=called, opts=opts)
    r = ct.chroms['1']
    assert r.status == 'ok' and r.uncalled == [aunt] and r.diagnostics['pairs_uncalled'] == no - 1
    assert aunt not in r.label_post and _shares_with(r, aunt, kids).max() > 0.05
    r0 = trace_couple(fam, c, cut, maps, ids=ids, opts=opts).chroms['1']
    assert r0.diagnostics['uncalled'] == 0 and _shares_with(r0, aunt, kids).max() < 1e-12


class _EmptySegs:
    """A SegmentIndex with no segments."""
    chroms = np.array(['1'])

    def pair(self, x, y):
        from falconer.ped_impute.segments import _NONE
        return _NONE

    def _slice(self, x, y):
        return None


# ---- popstatgensim ---------------------------------------------------------------------------------

BHERER = '/n/groups/price/nuno/resources/gmap/Bherer2017_b37/raw/Refined_genetic_map_b37'


def _psgs():
    src = os.environ.get('PSGS_SRC')
    if src and src not in sys.path:
        sys.path.insert(0, src)
    try:
        import popstatgensim as psg
    except Exception:
        return None
    return psg


def _bherer(psg, n_sites):
    if not os.path.isdir(BHERER):
        return None
    try:
        from popstatgensim.io import load_genetic_maps
        return load_genetic_maps(BHERER, n_sites=n_sites, chroms=[21, 22])
    except Exception:
        return None


def _psgs_family(psg, seed):
    """A population on sex-specific maps (Bherer et al. chromosomes 21 and 22, or a uniform
    map with ratio 1.6), its graph, true segments and ids."""
    from popstatgensim.cohort.relatedness import ibd_segments_among
    from falconer.fam_impute import FamilyGraph
    gm = _bherer(psg, 3000)
    names = ['21', '22']
    if gm is None:
        gm = psg.GenomeMap.uniform(3000, n_chrom=2, morgans=1.2).with_sex_ratio(1.6)
        names = ['0', '1']
    pop = psg.Population(genome=gm, founders=psg.founders.Independent(n=300),
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=seed)
    pop.run(3)
    ind = pop.individuals
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    gen = np.asarray(ind.generation)
    G = gen.max()
    rng = np.random.default_rng(seed)
    geno = (((gen == G) & (rng.random(gen.size) < 0.8)) | ((gen == G - 1) & (rng.random(gen.size) < 0.4))
            | ((gen == G - 2) & (rng.random(gen.size) < 0.3)))
    gidx = np.flatnonzero(geno)
    row = np.full(gen.size, -1)
    row[gidx] = np.arange(gidx.size)
    fam = FamilyGraph(mo, fa, row, sex=np.asarray(ind.sex))
    ids = np.arange(gen.size).astype(str)
    hs = ibd_segments_among(pop, gidx)
    tab = dict(id1=hs.i.astype(str), id2=hs.j.astype(str), hap1=hs.hap_i.astype(int),
               hap2=hs.hap_j.astype(int), chrom=np.array(names)[hs.chrom], start_cm=hs.start_cm,
               end_cm=hs.end_cm)
    maps = SexMaps.from_genome_map(gm, names=names)
    return pop, gm, fam, geno, ids, SegmentIndex(tab), maps, names


def _truth_weights(pop, gm, fam, ids, ct, labels, names, segs=None, glob=None):
    """Per site away from interval ends: (weight on the true configuration, sum of squared
    weights, max weight, whether a pair with sharing through people outside the window has a
    segment there (False without `segs`)).  `glob` maps graph nodes to the population's
    individuals (default: the same indices)."""
    from falconer.fam_impute.transmission._trace import outside_pairs
    site_cm, site_ch = np.asarray(gm.pos_cm), np.asarray(gm.chrom)
    out = []
    for ch, r in ct.chroms.items():
        if r.status != 'ok':
            continue
        w = T.couple_window(fam, ct.couple, r.degree)
        outs = []
        if segs is not None:
            code = list(np.asarray(segs.chroms).astype(str)).index(ch) \
                if ch in list(np.asarray(segs.chroms).astype(str)) else -1
            for a, b in outside_pairs(fam, w, ids):
                ps = segs.pair(a, b)
                m = ps.chrom == code
                outs.append((ps.start[m], ps.end[m]))
        lab = np.array([w['genotyped'][i] and labels.is_labeled(ids[v])
                        for i, v in enumerate(w['nodes'])])
        cp = T.compile_pedigree(w['mother'], w['father'], genotyped=w['genotyped'], labeled=lab,
                                targets=w['targets'], sex=w['sex'], orientation='exchangeable')
        Pobj = type('P', (), dict(mo=list(w['mother']), fa=list(w['father']),
                                  gen=list(w['genotyped']), lab=list(lab)))()
        Fm = Full(Pobj, list(w['targets']))
        ids_obs = [ids[w['nodes'][cp.nodes[v]]] for v in cp.observed]
        tids = [ids[w['nodes'][cp.nodes[v]]] for v in cp.targets]
        nf = [i for i in range(len(w['nodes'])) if w['mother'][i] >= 0 or w['father'][i] >= 0]
        sel = np.flatnonzero(site_ch == names.index(ch))
        keep = np.flatnonzero(r.interval_end - r.interval_start > 1.0)
        if not keep.size:
            continue
        q = np.clip(r.pos[keep], r.interval_start[keep] + 0.4, r.interval_end[keep] - 0.4)
        sites = sel[np.searchsorted(site_cm[sel], q).clip(0, sel.size - 1)]
        wn = np.asarray(w['nodes'])[nf]
        st = pop.genome.transmitted_strands(wn if glob is None else np.asarray(glob)[wn],
                                            sites) if nf else None
        for i, k in enumerate(keep.tolist()):
            S = 0
            for qq, v in enumerate(nf):
                for u in (0, 1):
                    if (v, u) in Fm.mbit:
                        S |= int(st[qq, u, i]) << Fm.mbit[(v, u)]
            for v in Fm.lpeople:
                S |= (0 if ids[w['nodes'][v]] in r.side_coded else 1) << Fm.sbit[v]
            key = _config_key(cp.partition(Fm.reduce(cp, S), targets=True), cp, ids_obs, tids,
                              set(r.side_coded))
            ix, ww = r.configs[k]
            m = np.array([r.keys[j] == key for j in ix], bool)
            x = float(q[i])
            act = any(((a <= x) & (x < b)).any() for a, b in outs)
            out.append((float(ww[m].sum()), float((ww ** 2).sum()), float(ww.max()), act))
    return out


def test_popstatgensim_truth():
    """With true segments on sex-specific maps, the configuration weights are calibrated (the
    mean weight on the truth equals the mean sum of squared weights) and the truth carries
    the weight where the posterior is confident, at every data level; with parent of origin
    most sites are confident.  Also the tables, fallback scopes and the over-limit mode."""
    psg = _psgs()
    if psg is None:
        print('     (popstatgensim not on the path: skipped)')
        return
    pop, gm, fam, geno, ids, segs, maps, names = _psgs_family(psg, 3)
    assert maps.sex_specific
    cps = fam.couples()
    cand = [c for c in range(cps.n) if geno[cps.children_of(c)].any()
            and not (geno[cps.mother[c]] and geno[cps.father[c]])]
    rng = np.random.default_rng(0)
    pick = rng.choice(cand, min(14, len(cand)), replace=False).tolist()
    opts = ChainOptions(max_live=3000, max_steps=1_000_000)
    res = {}
    for preset in ('unphased', 'phased', 'origin'):
        labels = LabelModel.preset(preset, ids[geno], switch_per_cm=0.0)
        rows = []
        for c in pick:
            ct = trace_couple(fam, c, segs, maps, labels, ids=ids, degree=3, opts=opts)
            if ct is None:
                continue
            for r in ct.chroms.values():
                assert r.status == 'ok', r.reason
                assert r.degree in (2, 3) and (r.degree == 3) == (r.first_reason is None)
            rows += _truth_weights(pop, gm, fam, ids, ct, labels, names)
        tw, sq, mx, _ = (np.array(x) for x in zip(*rows))
        conf = mx > 0.99
        res[preset] = (tw.mean(), sq.mean(), conf.mean(), (tw[conf] > 0.99).mean())
        assert abs(tw.mean() - sq.mean()) < 0.05, (preset, res[preset])
        assert (tw[conf] > 0.99).mean() > 0.97, (preset, res[preset])
    assert res['origin'][2] > 0.6 and res['origin'][0] > 0.8, res      # masked pairs inform less
    # tables, scopes, over-limit mode, trace_pedigree with no targets
    labels = LabelModel.preset('phased', ids[geno], switch_per_cm=0.0)
    c = pick[0]
    ct = trace_couple(fam, c, segs, maps, labels, ids=ids)
    sites, configs = ct.tables(family=7)
    assert set(sites) == {'family', 'candidate', 'chrom', 'degree', 'pos_cm', 'start_cm', 'end_cm',
                          'config', 'weight'}
    assert set(configs) == {'config', 'cls', 'member', 'person', 'label', 'allele'}
    for ch in ct.chroms:
        # a site is a position in an interval (a breakpoint ends one interval and starts the
        # next, so two sites can share a position)
        m = sites['chrom'] == ch
        for x, a in {(x, a) for x, a in zip(sites['pos_cm'][m], sites['start_cm'][m])}:
            mm = m & (sites['pos_cm'] == x) & (sites['start_cm'] == a)
            assert 0.99 <= sites['weight'][mm].sum() <= 1 + 1e-9
    g = ct.gaps(family=7)
    assert set(g) == {'family', 'candidate', 'chrom', 'degree', 'start_cm', 'end_cm', 'why'}
    assert all(len(r.unconstrained) == r.diagnostics['pairs_unconstrained']
               for r in ct.chroms.values())
    tiny = ChainOptions(max_live=1, max_steps=10)
    ov = trace_couple(fam, c, segs, maps, labels, ids=ids, fallback_degree=None, opts=tiny)
    assert all(r.status in ('over_limit', 'ok') for r in ov.chroms.values())
    assert any(r.status == 'over_limit' and r.limit in ('live', 'steps', 'start')
               for r in ov.chroms.values())
    for scope in ('chromosome', 'couple'):
        fb = trace_couple(fam, c, segs, maps, labels, ids=ids, fallback_scope=scope,
                          opts=ChainOptions(max_live=4, max_steps=200_000))
        if scope == 'couple' and fb.n_fallback:
            assert all(r.degree == 2 for r in fb.chroms.values())
    w = T.couple_window(fam, c, 2)
    cp0 = T.compile_pedigree(w['mother'], w['father'], genotyped=w['genotyped'], targets=[],
                             sex=w['sex'])
    tp = trace_pedigree(cp0, [ids[v] for v in w['nodes']], segs, maps, 'unphased')
    for r in tp.values():
        assert r.status == 'ok' and np.isfinite(r.log_z)
        assert all(m[0] == 'obs' for key in r.keys for cls in key for m in cls)
    raised = raises(ValueError, trace_couple, fam, c, segs, maps, fallback_scope='genome')
    assert raised


def _split_segments(tab, at):
    """The segments table with every segment crossing `at` split into two abutting pieces."""
    rows = {k: list(v) for k, v in tab.items()}
    for i in range(len(tab['start_cm'])):
        if tab['start_cm'][i] < at < tab['end_cm'][i]:
            for k in rows:
                rows[k].append(tab[k][i])
            rows['end_cm'][i] = at
            rows['start_cm'][-1] = at
    return {k: np.array(v) for k, v in rows.items()}


def test_equal_code_breakpoints_merged():
    """A point where no pair's code changes (one segment split into abutting pieces, as at a
    phase split) is not a transition: `build_track` merges the pieces, so the chain needs no
    event there, does not restart and gives the same log Z as with the unsplit segments."""
    for kw in (dict(nkids=2, mat='aunt', pat='aunt'), dict(nkids=2, mat='gp', pat='gp')):
        P, tg = proto(**kw)
        cp = compiled(P, tg, False)
        spec = make_spec(cp, L=200.0)
        sp = spec.sp
        pts = simulate_path(spec, 200.0, np.random.default_rng(5))
        ids = ['p%d' % j for j in range(cp.observed.size)]
        tab = segments_from_path(sp, ids, pts, 200.0, phased=False)
        base = build_track(sp, ids, SegmentIndex(tab), '1', 200.0)
        tab2 = tab
        for at in (13.0, 71.0, 140.0):
            tab2 = _split_segments(tab2, at)
        assert len(tab2['start_cm']) > len(tab['start_cm'])
        split = build_track(sp, ids, SegmentIndex(tab2), '1', 200.0)
        assert split.J == base.J and (split.codes == base.codes).all()
        assert np.allclose(split.start, base.start) and np.allclose(split.end, base.end)
        r0 = run_chain(spec, base, ChainOptions(prune=0.0))
        r1 = run_chain(spec, split, ChainOptions(prune=0.0, on_contradiction='fail'))
        assert r1.diagnostics['restarts'] == 0 and r1.diagnostics['skipped'] == []
        assert abs(r0.log_z - r1.log_z) < 1e-12 and np.isfinite(r1.log_z)


def test_zero_normalizer():
    """A zero normalizer is an error, never status 'ok' with log Z = -inf and NaN posteriors:
    the exact and the lumped chains both raise `ChainError`, under either contradiction mode."""
    P, tg = proto(nkids=2, mat='aunt', pat='aunt')
    cp = compiled(P, tg, False)
    spec = make_spec(cp, L=150.0)
    pts = simulate_path(spec, 150.0, np.random.default_rng(6))
    tr = track_from_path(spec.sp, pts, 150.0)
    orig = _Runner.backward

    def zero_backward(self, k0, live, ops, direction):
        msg, logs = orig(self, k0, live, ops, direction)
        return {k: np.zeros_like(v) for k, v in msg.items()}, logs
    _Runner.backward = zero_backward
    try:
        for chain in ('exact', 'lumped'):
            for mode in ('restart', 'fail'):
                assert raises(ChainError, run_chain, spec, tr,
                              ChainOptions(on_contradiction=mode), chain=chain), (chain, mode)
    finally:
        _Runner.backward = orig
    assert np.isfinite(run_chain(spec, tr, ChainOptions()).log_z)


def test_prune_ties_cpu_robust():
    """Pruning orders a tie group (weights equal up to float noise) by index, so a noise-level
    perturbation, as between CPU types, never changes which states survive; the plain
    lightest-first cut would keep the lighter of the tied pair."""
    from types import SimpleNamespace
    from falconer.fam_impute.transmission._chain import _Runner
    r = SimpleNamespace(o=SimpleNamespace(prune=1e-6))
    t = 4e-7                                       # two tied states straddle the cut at 1e-6
    base = np.array([0.3, t, 3e-7, t, 0.7 - 7e-7 - 2 * t + 3e-7])
    base /= base.sum()
    keeps = []
    for eps in (0.0, 1e-17, -1e-17):
        a = base.copy()
        a[1] += eps
        a[3] -= eps
        keep, dropped = _Runner._prune(r, a)
        keeps.append(keep.tolist())
        assert dropped <= 1e-6
    assert keeps[0] == keeps[1] == keeps[2] == [0, 3, 4]


if __name__ == '__main__':
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_')]
    for name, fn in tests:
        fn()
        print('ok', name)


def test_knot_spacing_default_is_20_cm():
    """D-0179: stage B's knot spacing defaults to 20 cM."""
    from falconer.fam_impute.transmission import ChainOptions
    assert ChainOptions().knot_cm == 20.0
