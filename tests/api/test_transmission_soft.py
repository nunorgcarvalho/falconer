#!/usr/bin/env python3
"""falconer.fam_impute.transmission, J-3: soft evidence for called segments (`_soft`; design
notes/fam_impute/J3_soft_evidence_design.md).

Checks:
  * with no edit kinds the soft runner is the strict chain (posteriors, log Z);
  * exactness against a dense reference of the edited chain, written independently: every
    state of the compiled pedigree, a dictionary of patterns, the design's table of outcomes
    applied pair by pair to each (state, event), forward from the chromosome's start and
    backward on the stored steps; posteriors at every site and log Z, for each set of edits
    (S, S+F+G, S+F+G+U, lazy U), on calls with shifted ends, false runs, gaps and missed
    segments;
  * the result does not depend on the root (S, F and G open at the root are represented);
  * on calls with errors the soft chain restarts less than the strict chain and reports the
    edits it used (`ChainResult.edits`);
  * the readout's mixing near breakpoints (`chrom_weights` with soft traces).
Simulated data only.

    python3 tests/api/test_transmission_soft.py        (or: pytest tests/api)
"""
import importlib.util
import itertools
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402

from falconer.fam_impute.transmission import ChainOptions, run_chain, SoftModel  # noqa: E402
from falconer.fam_impute.transmission._chain import (_Runner, _beyond_one_person,  # noqa: E402
                                                     impossible_intervals)
from falconer.fam_impute.transmission._soft import plus_one, n_shared, flip_label  # noqa: E402
from falconer.fam_impute.transmission._track import Track  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'tm2_chain_tests_soft', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         'test_transmission_chain.py'))
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)

L = 150.0


# ---- the dense reference ----------------------------------------------------------------------

class Ref:
    """The edited chain over every state (module notes), forward from 0 with no edit open."""

    def __init__(self, spec, track, opts):
        self.spec, self.track, self.M = spec, track, opts.soft
        sp = spec.sp
        cp = sp.cp
        # the soft runner's sites (a midpoint in long intervals)
        from falconer.fam_impute.transmission._soft import SoftRunner
        self.R = SoftRunner(spec, track, opts)
        R = self.R
        fm = sum(1 << b for b in sp.fixed)
        fv = sum(v << b for b, v in sp.fixed.items())
        self.allst = [s for s in range(2 ** cp.B) if (s & fm) == fv]
        self.P = sp.pack_ints(self.allst)
        self.n = len(self.allst)
        idx = {s: i for i, s in enumerate(self.allst)}
        self.codes = sp.pair_codes(self.P).astype(int)
        self.mi = R._mapidx(self.P)
        self.flips = [np.array([idx[s ^ ev.mask] for s in self.allst]) for ev in cp.events]
        self.kind = sp.pair_kind.astype(int)
        self.np_ = sp.n_pairs
        c = track.codes.astype(int)
        self.c = c
        self.x = np.asarray(track.lo, float)
        self.bps = [[t for t in range(track.J - 1) if c[t, p] != c[t + 1, p]]
                    for p in range(self.np_)]

    # geometry, forward only
    def nbp(self, t, p):
        for u in self.bps[p]:
            if u > t:
                return u
        return None

    def host_ahead(self, t, anchor, reach=None):
        reach = self.M.reach_cm if reach is None else reach
        return t + 1 < self.track.J - 1 and abs(self.x[t + 1] - self.x[anchor]) <= reach

    def tg(self, d):
        M = self.M
        return math.exp(-max(0.0, d - M.min_cm) / M.trunc_tail_cm)

    def options(self, t, p, edit, a, b, allow_u):
        """[(new edit or None, factor, host)] of pair p (edited code a before, b after)."""
        M, c = self.M, self.c
        cb, ca = c[t, p], c[t + 1, p]
        if cb < 0:
            return [(None, 1.0, False)]
        ch = cb != ca
        k = self.kind[p]
        x = self.x[t]
        sw = math.sqrt(M.rho / 8)
        sl = lambda d: 1 + M.rho * d / 100
        fw = math.sqrt(M.false_rate * M.false_mu * math.exp(M.false_mu * M.min_cm / 100))
        gw = math.sqrt(M.gap_rate * M.gap_nu) / M.s_end
        tr_ = M.min_cm + 3 * M.trunc_tail_cm
        out = []
        if edit is None:
            if ch:
                if b == ca:
                    out.append((None, 1.0, True, -1))
                if b == cb:
                    if 'S' in M.edits and self.host_ahead(t, t):
                        out.append(((p, 'Sp', t, cb), sw, False, -1))
                    if 'T' in M.edits and ca >= 0 and n_shared(k, cb) > n_shared(k, ca) and \
                            self.host_ahead(t, t, tr_):
                        out.append(((p, 'Tp', t, cb), 1.0, False, p))
                    t2 = self.nbp(t, p)
                    if t2 is not None and c[t2 + 1, p] == cb:
                        if 'F' in M.edits and ca in plus_one(k, cb):
                            out.append(((p, 'F', t2, cb), fw, False, -1))
                        if 'G' in M.edits and cb in plus_one(k, ca) and \
                                self.x[t2] - x <= M.gap_max_cm:
                            out.append(((p, 'G', t2, cb), gw, False, p))
                if 'T' in M.edits and ca >= 0 and n_shared(k, cb) > n_shared(k, ca) and \
                        self.host_ahead(t, t, tr_):
                    for side in (0, 1):
                        if flip_label(k, cb, side) != cb and b == flip_label(k, cb, side):
                            out.append(((p, 'Tp', t, b), 1.0, False, ('L', p, side)))
            else:
                if b == cb:
                    out.append((None, 1.0, False, -1))
                t2 = self.nbp(t, p)
                if 'S' in M.edits and t2 is not None and self.x[t2] - x <= M.reach_cm and \
                        b == c[t2 + 1, p]:
                    out.append(((p, 'Sa', t2, b), sw * sl(self.x[t2] - x), False, -1))
                if 'T' in M.edits and t2 is not None and self.x[t2] - x <= tr_ and \
                        c[t2 + 1, p] >= 0 and n_shared(k, c[t2 + 1, p]) > n_shared(k, cb):
                    b1 = c[t2 + 1, p]
                    if b in [b1] + [flip_label(k, b1, sd) for sd in (0, 1)
                                    if flip_label(k, b1, sd) != b1]:
                        out.append(((p, 'Ta', t2, b), self.tg(self.x[t2] - x), False, -1))
                if allow_u and b in plus_one(k, cb):
                    if M.q2 is not None and cb != 0:
                        out.append(((p, 'U2', t, b), M.q2, False, -1))
                    else:
                        out.append(((p, 'U', t, b), 1.0, False, -1))
            return out
        _, kd, anc, code = edit
        if kd in ('Sa', 'Ta', 'F', 'G'):
            if anc == t:
                if b == code and code == ca:
                    out.append((None, {'Sa': sw, 'Ta': 1.0, 'F': fw, 'G': gw}[kd], False,
                                {'Ta': p, 'G': p}.get(kd, -1)))
                if kd == 'Ta' and ch and b == ca and code != ca:
                    for side in (0, 1):
                        if flip_label(k, code, side) != code and flip_label(k, code, side) == ca:
                            out.append((None, 1.0, False, ('L', p, side)))
            elif not ch and b == code:
                out.append((edit, 1.0, False, -1))
            return out
        if kd == 'Sp':
            if ch or x - self.x[anc] > M.reach_cm:
                return out
            if b == code and self.host_ahead(t, anc):
                out.append((edit, 1.0, False, -1))
            if b == cb:
                out.append((None, sw * sl(x - self.x[anc]), False, -1))
            return out
        if kd == 'Tp':
            if ch or x - self.x[anc] > tr_:
                return out
            if b == code and self.host_ahead(t, anc, tr_):
                out.append((edit, 1.0, False, -1))
            if b == cb:
                out.append((None, self.tg(x - self.x[anc]), False, -1))
            return out
        if ch:
            return out
        lm = (x - self.x[anc]) / 100
        if b == code and x - self.x[anc] <= M.min_cm + 400.0 / M.kappa:
            out.append((edit, 1.0, False, -1))
        if b == cb:
            u = 1.0 if lm <= M.min_cm / 100 else M.u_pi0 * math.exp(-M.kappa * (lm - M.min_cm / 100))
            out.append((None, u if kd == 'U' else 1.0, False, -1))
        return out

    def outcomes(self, t, key, row, event, allow_u, lab=-1):
        ed = {e[0]: e for e in key if e[0] >= 0}
        toks = tuple(e for e in key if e[0] < 0 and abs(self.x[t] - self.x[e[2]]) <= self.M.reach_cm)
        a = self.ecode(t, key)
        per = []
        for p in range(self.np_):
            o = self.options(t, p, ed.get(p), int(a[p]), int(row[p]), allow_u)
            if not o:
                return {}
            per.append(o)
        res = {}
        for combo in itertools.product(*per):
            nh = sum(1 for _, _, h, _ in combo if h)
            sp = self.spec.sp
            who = lambda q: (int(sp.pair_a[q]), int(sp.pair_b[q]))
            rest, hosted, bad = [], 0, False
            for _, _, _, se in combo:
                if isinstance(se, tuple):                 # phased T: needs that label switch
                    if who(se[1])[se[2]] != lab:
                        bad = True
                    hosted += 1
                elif se >= 0:
                    if lab >= 0 and lab in who(se):
                        hosted += 1
                    else:
                        rest.append(se)
            if bad:
                continue
            nh += hosted
            if event and not nh:
                continue
            edits = [e for e, _, _, _ in combo if e is not None]
            if sum(1 for e in edits if e[1] in ('F', 'G', 'U', 'U2')) > self.M.max_islands:
                continue
            f = float(np.prod([f for _, f, _, _ in combo])) * (self.M.rho / 4) ** max(0, nh - 1)
            tk = toks
            if rest or hosted:
                c, tk = self.R._switch(t, tuple(sorted(rest)), toks, lab if hosted else -1)
                f *= c
            nk = tuple(sorted(edits + list(tk)))
            res[nk] = res.get(nk, 0.0) + f
        return res

    def ecode(self, j, key):
        e = self.c[j].copy()
        for x in key:
            if x[0] >= 0:
                e[x[0]] = x[3]
        return e

    def hidden(self, k, key, a):
        R = self.R
        j = R.itv[k]
        lens = R.cum[:, k + 1] - R.cum[:, k]
        C = np.flatnonzero(np.all((self.codes == self.ecode(j, key)) |
                                  (self.ecode(j, key) < 0), axis=1))
        pos = -np.ones(self.n, int)
        pos[C] = np.arange(C.size)
        A = np.zeros((C.size, C.size))
        for e in R._active(lens):
            f = pos[self.flips[e][C]]
            v = lens[self.mi[C, e]]
            ok = f >= 0
            A[np.flatnonzero(ok), f[ok]] += v[ok]
            A[np.arange(C.size), np.arange(C.size)] -= v
        cost = sum(self.M.rate(e[1]) for e in key) * (R.pos[k + 1] - R.pos[k]) / 100
        E = scipy.linalg.expm(A) * math.exp(-cost)
        out = np.zeros((self.n, self.n))
        out[np.ix_(C, C)] = E
        return out

    def jump(self, t, keys, allow_u):
        """{(key, newkey): (n, n) matrix} at breakpoint t."""
        R = self.R
        rates = np.array([m.slope(self.x[t]) for m in self.spec.maps])
        act = R._active(rates)
        out = {}
        for key in keys:
            a = self.ecode(t, key)
            ok = np.all((self.codes == a) | (a < 0), axis=1)
            for s in np.flatnonzero(ok):
                for nk, f in self.outcomes(t, key, a, False, allow_u).items():
                    out.setdefault((key, nk), np.zeros((self.n, self.n)))[s, s] += f
                for e in act:
                    lam = rates[self.mi[s, e]]
                    if lam <= 0:
                        continue
                    s2 = self.flips[e][s]
                    for nk, f in self.outcomes(t, key, self.codes[s2], True, allow_u,
                                               int(R._lp[e])).items():
                        out.setdefault((key, nk), np.zeros((self.n, self.n)))[s, s2] += lam * f
        return out

    def run(self):
        R, M = self.R, self.M
        c0 = self.c[0]
        a = R._pi(self.P) * np.all((self.codes == c0) | (c0 < 0), axis=1)
        fw = {(): a}
        logz = 0.0
        s = a.sum()
        logz += np.log(s)
        fw = {(): a / s}
        hist = [fw]
        steps = []
        for k in range(R.K - 1):
            if R.itv[k] == R.itv[k + 1]:
                ops = {(key, key): self.hidden(k, key, None) for key in fw}
            else:
                t = int(R.itv[k])
                allow = 'U' in M.edits and not M.lazy_u
                ops = self.jump(t, list(fw), allow)
                tot = sum((fw[kk] @ m).sum() for (kk, _), m in ops.items())
                if not tot > 0 and 'U' in M.edits and M.lazy_u:
                    ops = self.jump(t, list(fw), True)
            new = {}
            for (kk, nk), m in ops.items():
                v = fw[kk] @ m
                new[nk] = new.get(nk, 0.0) + v
            new = {kk: v for kk, v in new.items() if v.sum() > 0}
            s = sum(v.sum() for v in new.values())
            assert s > 0, 'the reference needs a track without restarts'
            logz += np.log(s)
            fw = {kk: v / s for kk, v in new.items()}
            hist.append(fw)
            steps.append(ops)
        b = {kk: np.ones(self.n) for kk in fw}
        post = [None] * R.K
        for k in range(R.K - 1, -1, -1):
            p = sum(hist[k][kk] * b.get(kk, 0.0) for kk in hist[k])
            post[k] = p / p.sum()
            if k:
                nb = {}
                for (kk, nk), m in steps[k - 1].items():
                    if nk in b:
                        nb[kk] = nb.get(kk, 0.0) + m @ b[nk]
                tot = max(v.max() for v in nb.values())
                b = {kk: v / tot for kk, v in nb.items()}
        return logz, post


def max_err(sp, res, post, allst):
    err = 0.0
    for k in range(len(post)):
        mine = dict(zip(sp.to_ints(res.live[k]), res.post[k]))
        for i, s in enumerate(allst):
            err = max(err, abs(mine.get(s, 0.0) - post[k][i]))
    return err


# ---- call errors on a simulated path ----------------------------------------------------------

def noisy_track(sp, pts, rng, shift_sd=0.4, n_false=1, n_gap=1, n_miss=1, thr_cm=0.0,
                n_trunc=0):
    """A track from a path's pair codes with errors: runs above both neighbors shorter than
    `thr_cm` dropped (missed segments), every pair breakpoint moved by a normal error,
    `n_trunc` breakpoints moved inward (the stretch takes the code with fewer shared alleles)
    by 0.5-5 cM, false runs (+1 allele), gaps (-1) and missed stretches (-1) of 0.5-3 cM.
    Codes are unphased-like integers per pair kind (plus_one / its inverse)."""
    states = sp.pack_ints([s for _, s in pts])
    codes = sp.pair_codes(states).astype(int)
    xs = np.array([x for x, _ in pts] + [L])
    grid = np.linspace(0, L, 3001)
    seg = np.searchsorted(xs, grid, side='right') - 1
    G = codes[np.clip(seg, 0, len(pts) - 1)]                  # (grid, pairs)
    n_p = codes.shape[1]
    step = L / 3000
    for p in range(n_p):
        col = G[:, p]
        ch = np.r_[0, np.flatnonzero(col[1:] != col[:-1]) + 1, col.size]
        for a, b in zip(ch[1:-2], ch[2:-1]):                   # inner runs [a, b)
            c0, c1 = col[a - 1], col[b]
            if c0 == c1 and col[a] in plus_one(int(sp.pair_kind[p]), c0) and \
                    (b - a) * step < thr_cm:
                G[a:b, p] = c0
    out = G.copy()
    for p in range(n_p):
        col = G[:, p]
        ch = np.flatnonzero(col[1:] != col[:-1])
        for i in ch:                                          # shift each breakpoint
            d = int(round(rng.normal(0, shift_sd) / (L / 3000)))
            lo, hi = sorted((i + 1, i + 1 + d))
            lo, hi = max(lo, 0), min(hi, grid.size)
            out[lo:hi, p] = col[i] if d > 0 else col[i + 1]
    kind = sp.pair_kind
    for _ in range(n_trunc):
        p = int(rng.integers(n_p))
        col = out[:, p].copy()
        ch = np.flatnonzero(col[1:] != col[:-1])
        if not ch.size:
            continue
        i = int(rng.choice(ch))
        lo_, hi_ = col[i], col[i + 1]
        dep = int(rng.uniform(0.5, 5.0) / step)
        k = int(kind[p])
        if n_shared(k, lo_) > n_shared(k, hi_):           # an end: the call stops early
            out[max(0, i + 1 - dep):i + 1, p] = np.where(
                col[max(0, i + 1 - dep):i + 1] == lo_, hi_, col[max(0, i + 1 - dep):i + 1])
        elif n_shared(k, hi_) > n_shared(k, lo_):         # a start: the call starts late
            out[i + 1:i + 1 + dep, p] = np.where(col[i + 1:i + 1 + dep] == hi_, lo_,
                                                 col[i + 1:i + 1 + dep])
    for _ in range(n_false + n_gap + n_miss):
        p = int(rng.integers(n_p))
        a = int(rng.integers(100, 2800))
        ln = int(rng.integers(10, 60))
        c = out[a, p]
        if _ < n_false:
            up = plus_one(int(kind[p]), c)
            if up:
                out[a:a + ln, p] = np.where(out[a:a + ln, p] == c, up[0], out[a:a + ln, p])
        else:
            dn = [v for v in range(16) if c in plus_one(int(kind[p]), v)]
            if dn:
                out[a:a + ln, p] = np.where(out[a:a + ln, p] == c, dn[0], out[a:a + ln, p])
    ch = np.flatnonzero((out[1:] != out[:-1]).any(axis=1))
    st = np.r_[0.0, grid[ch + 1]]
    en = np.r_[grid[ch + 1], L]
    cs = np.r_[out[:1], out[ch + 1]]
    return Track.manual('1', st, en, cs.astype(np.int8))


CASES = [
    ('three sibs, unphased', dict(nkids=3), False, 0.0),
    ('two sibs, an aunt per side', dict(nkids=2, mat='aunt', pat='aunt'), False, 0.0),
    ('two sibs, a cousin, phased', dict(nkids=2, mat='cousin', lab=True), True, 0.0),
    ('three sibs, phased, label switches', dict(nkids=3, lab=True), True, 3.0),
]

# the design's first assumptions (J-0b's call models): a wide core, gaps and misses short
ASSUMED = dict(rho=283.0, reach_cm=2.5, min_cm=2.0, gap_rate=2.0, gap_nu=100.0, gap_max_cm=5.0,
               u_pi0=1.0, kappa=200.0, q2=None)
# the measured caller (section 9), at a short minimum length to keep the cases small
MEASURED = dict(min_cm=2.0)


def _m(edits, base=ASSUMED, **kw):
    # eager U unless a test asks for lazy: these tests exercise U at every breakpoint
    return SoftModel(edits=edits, **(base | dict(lazy_u=False) | kw))


def test_lazy_u_is_the_default():
    """D-0156: lazy U is the default for called segments; eager U stays an option."""
    assert SoftModel().lazy_u is True
    assert SoftModel(lazy_u=False).lazy_u is False


MODELS = [   # (name, model, noise)
    ('S', _m('S'), dict()),
    ('SFG', _m('SFG'), dict(n_false=1, n_gap=1, n_miss=1)),
    ('SFGU', _m('SFGU', max_islands=2), dict(n_false=1, n_gap=1, n_miss=1)),
    ('SU lazy', _m('SU', lazy_u=True), dict(thr_cm=4.0)),
    ('SFGU q2', _m('SFGU', q2=0.2), dict(n_false=1, n_gap=1, n_miss=1)),
    ('ST', _m('ST', MEASURED), dict(shift_sd=0.03, n_trunc=2)),
    ('SFGTU measured', _m('SFGTU', MEASURED, q2=0.04),
     dict(shift_sd=0.03, n_trunc=2, n_false=1, n_gap=1, n_miss=1)),
]


def _family(kw, labeled):
    P, tg = tc.proto(**kw)
    return tc.compiled(P, tg, labeled)


def _cases():
    for name, kw, labeled, switch in CASES:
        cp = _family(kw, labeled)
        spec = tc.make_spec(cp, L=L, ratio=1.6, switch=switch)
        for seed in (1, 2):
            rng = np.random.default_rng(seed)
            pts = tc.simulate_path(spec, L, rng)
            yield name, seed, spec, pts, rng


# ---- tests ----------------------------------------------------------------------------------

def test_no_edits_is_strict():
    """SoftModel(edits='') runs the strict chain: the same posteriors, and log Z up to the
    witnesses' factor rho/4 for each pair beyond the first that changes at a breakpoint."""
    for name, seed, spec, pts, rng in _cases():
        tr = tc.track_from_path(spec.sp, pts, L)
        r1 = run_chain(spec, tr, ChainOptions(prune=0.0, knot_cm=20.0))
        r2 = run_chain(spec, tr, ChainOptions(prune=0.0, knot_cm=20.0, soft=SoftModel(edits='')))
        sp = spec.sp
        at = {round(x, 9): k for k, x in enumerate(r1.pos)}
        for kb, x in enumerate(r2.pos):
            ka = at.get(round(x, 9))
            if ka is None or r1.interval[ka] != r2.interval[kb]:
                continue
            A = dict(zip(sp.to_ints(r1.live[ka]), r1.post[ka]))
            B = dict(zip(sp.to_ints(r2.live[kb]), r2.post[kb]))
            assert max(abs(A.get(s, 0) - B.get(s, 0)) for s in set(A) | set(B)) < 1e-12
        c = tr.codes.astype(int)
        k = ((c[:-1] != c[1:]) & (c[:-1] >= 0)).sum(axis=1)
        dz = np.maximum(k - 1, 0).sum() * math.log(SoftModel().rho / 4)
        assert abs(r1.log_z + dz - r2.log_z) < 1e-9 * max(1, abs(r2.log_z)), (name, seed)


def test_reference():
    """Each set of edits equals the dense reference (no pruning, root at the start)."""
    n = 0
    lazy = 0
    nt = 0
    for name, seed, spec, pts, rng in _cases():
        for mname, M, noise in MODELS:
            nz = dict(shift_sd=0.3, n_false=0, n_gap=0, n_miss=0) | noise
            tr = noisy_track(spec.sp, pts, np.random.default_rng(seed + 10), **nz)
            opts = ChainOptions(prune=0.0, knot_cm=20.0, soft=M, root=0)
            try:
                lz, post = Ref(spec, tr, opts).run()
            except AssertionError:
                continue                                  # the reference does not restart
            res = run_chain(spec, tr, opts)
            assert res.diagnostics['restarts'] == 0, (name, seed, mname)
            err = max_err(spec.sp, res, post, Ref(spec, tr, opts).allst)
            assert err < 1e-8, (name, seed, mname, err)
            assert abs(res.log_z - lz) < 1e-7 * max(1, abs(lz)), (name, seed, mname, res.log_z, lz)
            lazy += res.diagnostics['soft']['lazy_u_passes']
            nt += 'T' in res.diagnostics['soft']['edit_mass']
            n += 1
    assert n >= 24 and lazy > 0 and nt >= 4, (n, lazy, nt)


# (model, noise, tolerance): coupled switch charges depend slightly on the direction (the
# greedy attribution at one breakpoint sees the tokens of the side already filtered)
ROOT_MODELS = [(_m('SFG'), dict(), 1e-8),
               (_m('SFGT', MEASURED, root_edits=3, coupled=False), dict(shift_sd=0.03, n_trunc=3),
                1e-8),
               (_m('SFGT', MEASURED, root_edits=3), dict(shift_sd=0.03, n_trunc=3), 1e-3)]


def test_root_independent():
    """S, F, G and T (U is not represented at the root): the same posteriors and log Z wherever
    the root is, among intervals at least 2W long (the root's site at their midpoint, where no
    shift is open)."""
    n = 0
    for (name, seed, spec, pts, rng), (M, noise, tol) in itertools.product(_cases(), ROOT_MODELS):
        tr = noisy_track(spec.sp, pts, np.random.default_rng(seed + 20), **noise)
        base = run_chain(spec, tr, ChainOptions(prune=0.0, knot_cm=20.0, soft=M, root=0))
        if base.diagnostics['restarts']:
            continue
        sp = spec.sp
        js = np.flatnonzero(tr.end - tr.start >= 2 * M.reach_cm)
        n += js.size > 1
        for j in js[1::max(1, js.size // 4)].tolist():
            res = run_chain(spec, tr, ChainOptions(prune=0.0, knot_cm=20.0, soft=M, root=j))
            for k in range(res.pos.size):
                A = dict(zip(sp.to_ints(base.live[k]), base.post[k]))
                B = dict(zip(sp.to_ints(res.live[k]), res.post[k]))
                e = max(abs(A.get(s, 0) - B.get(s, 0)) for s in set(A) | set(B))
                assert e < tol, (name, seed, j, k, e)
            assert abs(res.log_z - base.log_z) < tol * max(1, abs(base.log_z)), (name, seed, j)
    assert n >= 12, n


def test_switch_charges():
    """Design 9.1: switch ends at one breakpoint go greedily to the person in most of them,
    each person paying s for the first and rho/4 for each further pair and getting a token;
    a live token makes that person's pairs witnesses (design 10); uncoupled, each pays the two people's rates."""
    name, seed, spec, pts, rng = next(iter(_cases()))          # three sibs: pairs 01, 02, 12
    tr = noisy_track(spec.sp, pts, rng)
    sp = spec.sp
    M = _m('SFGT', MEASURED)
    from falconer.fam_impute.transmission._soft import SoftRunner
    R = SoftRunner(spec, tr, ChainOptions(soft=M))
    who = {p: {int(sp.pair_a[p]), int(sp.pair_b[p])} for p in range(sp.n_pairs)}
    p01 = [p for p in who if len(who[p] & who[0]) == 1 and len(who[p] & who[1]) == 1]
    p02 = [p for p in who if len(who[p] & who[0]) == 1 and len(who[p] & who[2]) == 1]
    p12 = [p for p in who if len(who[p] & who[1]) == 1 and len(who[p] & who[2]) == 1]
    a, b, c = p01[0], p02[0], p12[0]
    i = (who[a] & who[b]).pop()                      # the person in both
    f, tk = R._switch(5, (a, b), ())
    assert abs(f - M.switch_rate * M.rho / 4) < 1e-9 and tk == ((-1, 'W', 5, i),)
    f, tk = R._switch(5, (a, b, c), ())
    assert abs(f - M.switch_rate ** 2 * M.rho / 4) < 1e-9 and len(tk) == 2
    f, tk2 = R._switch(6, (a,), ((-1, 'W', 6, i),))
    assert abs(f - M.rho / 4) < 1e-9 and tk2 == ((-1, 'W', 6, i),)
    d = 0.01                                          # a witness shifted by d (cM)
    r = M.rho * d / 100
    assert abs(M.witness(d) - M.rho / 8 * (1 + r) * math.exp(-r)) < 1e-12 * M.witness(d)
    assert abs(2 * M.witness(1e-9) - M.witness(0.0)) < 1e-6 * M.witness(0.0)   # two placements
    R.model = _m('SFGT', MEASURED, coupled=False)
    f, tk = R._switch(5, (a, b), ())
    assert abs(f - (2 * M.switch_rate) ** 2) < 1e-12 and tk == ()


def test_fewer_restarts_and_edits_reported():
    """On noisy calls the soft chain restarts less than the strict chain, and its edit
    posteriors name the pairs and kinds it used."""
    rs, rh = 0, 0
    used = set()
    for name, seed, spec, pts, rng in _cases():
        tr = noisy_track(spec.sp, pts, rng)
        strict = run_chain(spec, tr, ChainOptions())
        soft = run_chain(spec, tr, ChainOptions(soft=_m('SFGU')))
        rs += strict.diagnostics['restarts'] + len(strict.diagnostics['skipped'])
        rh += soft.diagnostics['restarts'] + len(soft.diagnostics['skipped'])
        for ek in soft.edits:
            assert all(0 <= w <= 1 + 1e-9 for w in ek.values())
            used |= {kd for (kd, p), w in ek.items() if w > 0.5}
        for k in range(soft.pos.size):
            assert abs(soft.post[k].sum() - 1) < 1e-9
    assert rh < rs, (rh, rs)
    assert 'S' in used, used


def test_probe_drops_only_beyond_one_person():
    """Under soft evidence the probe drops an interval only if it stays impossible with all
    the pairs of any one person unconstrained; an interval one person's codes explain is left
    to the edits."""
    n_one = 0
    for name, seed, spec, pts, rng in _cases():
        sp = spec.sp
        tr = noisy_track(sp, pts, rng, n_false=3, n_gap=2, n_miss=2)
        bad, _ = impossible_intervals(sp, tr)
        beyond, _ = _beyond_one_person(sp, tr, bad)
        assert not (beyond & ~bad).any()
        people = np.unique(np.r_[sp.pair_a, sp.pair_b])
        for j in np.flatnonzero(bad).tolist():
            ok = []
            for i in people.tolist():
                c = tr.codes[j].copy()
                c[(sp.pair_a == i) | (sp.pair_b == i)] = -1
                ok.append(sp.start(c, cap=1)[0].shape[0] > 0)
            assert beyond[j] == (not any(ok))
            n_one += bool(any(ok))
        res = run_chain(spec, tr, ChainOptions(soft=_m('SFGU')))
        assert res.diagnostics['reruns'] <= 1 + int((bad & ~beyond).sum())
    assert n_one > 0


def test_lumped():
    """The lumped chain on edited observations: with every state its own class it is the exact
    soft chain; over configurations it stays close on unphased families."""
    for name, seed, spec, pts, rng in _cases():
        tr = noisy_track(spec.sp, pts, rng, n_trunc=2)
        M = _m('SFGTU', MEASURED)
        o = ChainOptions(prune=0.0, knot_cm=20.0, soft=M)
        ex = run_chain(spec, tr, o)
        ls = run_chain(spec, tr, o, chain='lumped-state')
        sp = spec.sp
        for k in range(ex.pos.size):
            A = dict(zip(sp.to_ints(ex.live[k]), ex.post[k]))
            B = dict(zip(sp.to_ints(ls.live[k]), ls.post[k]))
            e = max(abs(A.get(s, 0) - B.get(s, 0)) for s in set(A) | set(B))
            assert e < 1e-6, (name, seed, k, e)
        assert abs(ex.log_z - ls.log_z) < 1e-6 * max(1, abs(ex.log_z)), (name, seed)
        assert ls.diagnostics['soft']['max_patterns'] >= 1 and ls.bit_mean is not None
        lc = run_chain(spec, tr, ChainOptions(soft=M), chain='lumped')
        assert lc.diagnostics['restarts'] <= ex.diagnostics['restarts'] + 1, (name, seed)


def test_readout_mixing():
    """chrom_weights with a soft trace: a SNP at distance d from a breakpoint between abutting
    intervals takes (1/2) exp(-rho d) from the far side's site; none across a gap, none beyond
    the reach, none with mix=False."""
    from types import SimpleNamespace
    from falconer.fam_impute.transmission import chrom_weights
    # intervals [0, 10], [10, 20], gap, [25, 40]; sites at ends
    pos = np.array([0.0, 10.0, 10.0, 20.0, 25.0, 40.0])
    itv = np.array([0, 0, 1, 1, 2, 2])
    cfg = [(np.array([0]), np.array([1.0])), (np.array([0]), np.array([1.0])),
           (np.array([1]), np.array([1.0])), (np.array([1]), np.array([1.0])),
           (np.array([2]), np.array([1.0])), (np.array([2]), np.array([1.0]))]
    rho = 283.0
    ct = SimpleNamespace(status='ok', configs=cfg, keys=['a', 'b', 'c'], pos=pos, interval=itv,
                         interval_start=np.array([0.0, 0, 10, 10, 25, 25]),
                         interval_end=np.array([10.0, 10, 20, 20, 40, 40]), side_coded=[],
                         label_post={},
                         diagnostics=dict(soft=dict(model=dict(rho=rho, reach_cm=2.5))))
    x = np.array([10.2, 9.9, 15.0, 20.0, 25.1, 12.6])
    W = chrom_weights(ct, x)[0].toarray()
    w = 0.5 * np.exp(-rho * 0.2 / 100)
    assert np.allclose(W[0], [w, 1 - w, 0])
    w = 0.5 * np.exp(-rho * 0.1 / 100)
    assert np.allclose(W[1], [1 - w, w, 0])
    assert np.allclose(W[2], [0, 1, 0])              # beyond the reach
    assert np.allclose(W[3], [0, 1, 0])              # a gap follows: nothing to mix
    assert np.allclose(W[4], [0, 0, 1])
    assert np.allclose(W[5], [0, 1, 0])              # 2.6 cM: beyond the reach
    assert np.allclose(W.sum(axis=1), 1)
    W0 = chrom_weights(ct, x, mix=False)[0].toarray()
    assert np.allclose(W0[0], [0, 1, 0]) and np.allclose(W0[1], [1, 0, 0])



def test_exact_segments_match_strict():
    """Design 10: on exact segments every strict path has, at a breakpoint where k pairs
    change, one host and k - 1 witnesses at distance 0, so with S (the witness edit) the soft
    chain has the strict posterior, at any pruning level.  T and F are other explanations of a
    breakpoint that one pair sees alone (a truncation, a false run), weighed against an event
    by the model, so with them the posterior moves; it must still not depend on pruning."""
    for name, seed, spec, pts, rng in _cases():
        tr = tc.track_from_path(spec.sp, pts, L)
        sp = spec.sp

        def diff(ra, rb):
            at = {round(x, 9): k for k, x in enumerate(ra.pos)}
            e = 0.0
            for kb, x in enumerate(rb.pos):
                ka = at.get(round(x, 9))
                if ka is None or ra.interval[ka] != rb.interval[kb]:
                    continue
                A = dict(zip(sp.to_ints(ra.live[ka]), ra.post[ka]))
                B = dict(zip(sp.to_ints(rb.live[kb]), rb.post[kb]))
                e = max(e, max(abs(A.get(s, 0) - B.get(s, 0)) for s in set(A) | set(B)))
            return e

        for mn, M in [('S', _m('S', MEASURED)), ('S default', SoftModel(edits='S')),
                      ('SFGTU', _m('SFGTU', MEASURED))]:
            runs = {}
            for prune in (1e-6, 1e-12):
                r1 = run_chain(spec, tr, ChainOptions(prune=prune, knot_cm=20.0))
                runs[prune] = run_chain(spec, tr, ChainOptions(prune=prune, knot_cm=20.0, soft=M))
                if 'T' not in mn and 'F' not in mn:
                    assert diff(r1, runs[prune]) < 1e-9, (name, seed, prune, mn)
            assert diff(runs[1e-6], runs[1e-12]) < 1e-5, (name, seed, mn)


def drop_after_switch(sp, track, max_cm):
    """Exact codes with the caller's loss at the phased level: where a pair's code is switched
    (same sharing, other labels) and its sharing ends within `max_cm`, the piece between is
    dropped (the pair takes the code after the end)."""
    c = track.codes.astype(int).copy()
    hi = np.asarray(track.hi, float)
    n = 0
    for p in range(sp.n_pairs):
        k = int(sp.pair_kind[p])
        bps = [t for t in range(c.shape[0] - 1) if c[t, p] != c[t + 1, p]]
        for t1, t2 in zip(bps, bps[1:]):
            if n_shared(k, c[t1, p]) == n_shared(k, c[t1 + 1, p]) > 0 and \
                    n_shared(k, c[t2 + 1, p]) < n_shared(k, c[t2, p]) and \
                    hi[t2] - hi[t1] < max_cm:
                c[t1 + 1:t2 + 1, p] = c[t2 + 1, p]
                n += 1
    tk = np.flatnonzero((c[1:] != c[:-1]).any(axis=1))         # transitions kept
    x = hi[tk]
    st, en = np.r_[0.0, x], np.r_[x, L]
    return Track.manual('1', st, en, c[np.r_[0, tk + 1]].astype(np.int8)), n


def test_phased_truncation():
    """Phased T (design 9.1, J-3b): a person's phase switch is her label-switch event; at it
    the pairs whose pieces are both called follow, and a pair whose piece beyond is dropped
    opens T with the switched code.  The chain equals the dense reference on such tracks, and
    the phased T paths carry weight (log Z moves when they are taken away)."""
    import falconer.fam_impute.transmission._soft as S
    M = _m('SFGTU', MEASURED, q2=0.04)
    n = 0
    for name, seed, spec, pts, rng in _cases():
        if 'label' not in name:
            continue
        tr, nd = drop_after_switch(spec.sp, tc.track_from_path(spec.sp, pts, L), 2.0)
        if not nd:
            continue
        opts = ChainOptions(prune=0.0, knot_cm=20.0, soft=M, root=0)
        lz, post = Ref(spec, tr, opts).run()
        res = run_chain(spec, tr, opts)
        assert res.diagnostics['restarts'] == 0
        assert max_err(spec.sp, res, post, Ref(spec, tr, opts).allst) < 1e-8
        assert abs(res.log_z - lz) < 1e-7 * max(1, abs(lz))
        orig = S.flip_label
        try:
            S.flip_label = lambda k, a, side: a
            r0 = run_chain(spec, tr, opts)
        finally:
            S.flip_label = orig
        assert res.log_z > r0.log_z + 1e-6 or r0.diagnostics['restarts'] > 0, (name, seed)
        n += 1
    assert n >= 1


def test_lumped_phased_truncation_with_a_fixed_label():
    """With a fixed event (a label bit pinned, as trace_pedigree does for a genotyped person
    without segments on the chromosome) the lumped chain indexes its free events only; the
    label-switch event of a phase switch must still be looked up among all events.  With
    every state its own class the lumped chain equals the exact one."""
    M = _m('SFGTU', MEASURED, q2=0.04)
    n = 0
    for nkids in (3,):
        cp = _family(dict(nkids=nkids, lab=True), True)
        for v, b in sorted(cp.label_bit.items())[:1]:
            spec = tc.make_spec(cp, L=L, ratio=1.6, switch=3.0, fixed={b: 0})
            for seed in range(1, 9):
                rng = np.random.default_rng(seed)
                pts = tc.simulate_path(spec, L, rng)
                tr, nd = drop_after_switch(spec.sp, tc.track_from_path(spec.sp, pts, L), 2.0)
                if not nd:
                    continue
                o = ChainOptions(prune=0.0, knot_cm=20.0, soft=M, root=0)
                ex = run_chain(spec, tr, o)
                ls = run_chain(spec, tr, o, chain='lumped-state')
                sp = spec.sp
                for k in range(ex.pos.size):
                    A = dict(zip(sp.to_ints(ex.live[k]), ex.post[k]))
                    B = dict(zip(sp.to_ints(ls.live[k]), ls.post[k]))
                    e = max(abs(A.get(x, 0) - B.get(x, 0)) for x in set(A) | set(B))
                    assert e < 1e-6, (seed, k, e)
                assert abs(ex.log_z - ls.log_z) < 1e-6 * max(1, abs(ex.log_z)), (seed, ex.log_z, ls.log_z)
                n += 1
    assert n >= 1


def test_readout_truncation_mixing():
    """Design 9.4: with T in the model, a SNP on the lower side of a called end one pair sees
    alone, at distance d < m, takes s (m - d) from the far side besides the core's weight;
    nothing for an end several pairs see."""
    from types import SimpleNamespace
    from falconer.fam_impute.transmission import chrom_weights
    pos = np.array([0.0, 10.0, 10.0, 20.0, 20.0, 30.0])
    itv = np.array([0, 0, 1, 1, 2, 2])
    cfg = [(np.array([k]), np.array([1.0])) for k in (0, 0, 1, 1, 2, 2)]
    rho, sw, m = 3000.0, 3.3, 4.0
    model = dict(rho=rho, reach_cm=0.3, edits='SFGTU', switch_rate=sw, min_cm=m)
    # end at 10: one pair, sharing falls (lower side right); end at 20: two pairs
    ct = SimpleNamespace(status='ok', configs=cfg, keys=['a', 'b', 'c'], pos=pos, interval=itv,
                         interval_start=np.array([0.0, 0, 10, 10, 20, 20]),
                         interval_end=np.array([10.0, 10, 20, 20, 30, 30]), side_coded=[],
                         label_post={},
                         diagnostics=dict(soft=dict(model=model,
                                                    ends=[(10.0, 1, 1), (20.0, 2, 0)])))
    x = np.array([11.0, 10.1, 9.0, 21.0])
    W = chrom_weights(ct, x)[0].toarray()
    wt = 2 * sw * (m - 1.0) / 100
    assert np.allclose(W[0], [wt, 1 - wt, 0])
    wc = 0.5 * np.exp(-rho * 0.1 / 100) + 2 * sw * (m - 0.1) / 100
    assert np.allclose(W[1], [wc, 1 - wc, 0])
    assert np.allclose(W[2], [1, 0, 0])              # the upper side: no truncation weight
    assert np.allclose(W[3], [0, 0, 1])              # two pairs see the end at 20



def test_zero_error_limit_is_strict():
    """Implementation check (design 10): on exact segments, with every error rate at its zero
    limit (F, G, the switch charge of T and G, U's mass beyond a tiny m, q2), the soft chain
    with all edits reproduces the strict posterior at any pruning level."""
    tiny = 1e-12
    M = SoftModel(edits='SFGTU', false_rate=tiny, gap_rate=tiny, switch_rate=tiny, u_pi0=tiny,
                  min_cm=1e-3, q2=tiny)
    for name, seed, spec, pts, rng in _cases():
        tr = tc.track_from_path(spec.sp, pts, L)
        sp = spec.sp
        for prune in (1e-6, 1e-12):
            r1 = run_chain(spec, tr, ChainOptions(prune=prune, knot_cm=20.0))
            r2 = run_chain(spec, tr, ChainOptions(prune=prune, knot_cm=20.0, soft=M))
            at = {round(x, 9): k for k, x in enumerate(r1.pos)}
            for kb, x in enumerate(r2.pos):
                ka = at.get(round(x, 9))
                if ka is None or r1.interval[ka] != r2.interval[kb]:
                    continue
                A = dict(zip(sp.to_ints(r1.live[ka]), r1.post[ka]))
                B = dict(zip(sp.to_ints(r2.live[kb]), r2.post[kb]))
                e = max(abs(A.get(s, 0) - B.get(s, 0)) for s in set(A) | set(B))
                assert e < 1e-6, (name, seed, prune, e)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(name, 'ok')


def test_switch_charge_is_the_label_rate():
    """The T/G switch charge defaults to the label model's per-person switch rate (design 9.1)."""
    from falconer.fam_impute.transmission import SWITCH_PER_CM
    assert SoftModel().switch_rate == 100.0 * SWITCH_PER_CM
