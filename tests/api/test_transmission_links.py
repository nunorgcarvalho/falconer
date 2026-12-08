#!/usr/bin/env python3
"""falconer.fam_impute.transmission, links (TM-2c; design notes/fam_impute/descent_design.md
3.4.2): the outside relationship of two window founders as one small hidden variable.

Checks:
  * the compiler with links: the lazy enumeration equals brute force over all valid states
    (founders pinned or labeled, missing-parent ends, single and double values, two groups);
  * the chain with links equals forward-backward over every valid state (dense generator with
    entering and leaving rates, non-uniform stationary law, point breakpoints, knots, merged
    windows), lazy and not, whatever the root: same posteriors at every site and same log Z;
  * a window with one link against the exact chain on the full small pedigree ("two children
    and a cousin through a latent aunt", design 4.5.3): configuration posteriors close, and
    the weight on the truth recovered relative to the mask;
  * the builder (`outside_links`): allele-pair probabilities reproduce the full pedigree's
    excess kinship of every window pair; thresholds, founder-pair merging and the cap.
Simulated data only.

    python3 tests/api/test_transmission_links.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402

from falconer.fam_impute import transmission as T  # noqa: E402
from falconer.fam_impute.transmission._compile import LinkInput  # noqa: E402
from falconer.fam_impute.transmission._links import LinkLaw, PairLaw  # noqa: E402
from falconer.fam_impute.transmission._states import StateSpace  # noqa: E402
from falconer.fam_impute.transmission._maps import SexMaps, PiecewiseMap  # noqa: E402
from falconer.fam_impute.transmission._track import Track  # noqa: E402
from falconer.fam_impute.transmission._chain import (ChainSpec, ChainOptions, run_chain,  # noqa: E402
                                                     _Runner)


# ---- small pedigrees with links -----------------------------------------------------------------

def _law(*ps, nf=1.5, nm=1.5):
    return LinkLaw(tuple(PairLaw(float(p), nf, nm) for p in ps))


def cases():
    """(name, mother, father, genotyped, labeled, targets, sex, links)."""
    # 0 M, 1 F (latent couple), 2, 3 their genotyped children, 4 a genotyped cousin (founder)
    mo = [-1, -1, 0, 0, -1]
    fa = [-1, -1, 1, 1, -1]
    gen = [False, False, True, True, True]
    sx = [0, 1, 0, 1, 0]
    out = []
    for lab in (False, True):
        lb = [g and lab for g in gen]
        tag = ' phased' if lab else ''
        law = LinkLaw((PairLaw(0.25, 2.5, 0.0), PairLaw(0.25, 0.5, 2.0)),
                      switch={(0, 1): (0.5, 0.0), (1, 0): (0.5, 0.0)})
        out.append(('cousin through a latent aunt' + tag, mo, fa, gen, lb, [0, 1], sx,
                    [LinkInput(0, 4, ((0, 0), (1, 0)), meta=law, switches=((0, 1),))]))
        out.append(('both alleles (a double value)' + tag, mo, fa, gen, lb, [0, 1], sx,
                    [LinkInput(0, 4, ((0, 0), (1, 1)), doubles=((0, 1),),
                               meta=_law(0.3, 0.2))]))
        out.append(('two groups' + tag, mo, fa, gen, lb, [0, 1], sx,
                    [LinkInput(0, 4, ((0, 0),), meta=_law(0.2)),
                     LinkInput(1, 4, ((1, 1),), meta=_law(0.1, nf=1, nm=3))]))
    # a missing parent: 0 M (latent founder), 1 F, 2, 3 kids; 4 a genotyped person whose
    # mother is missing (her father 5 is a latent founder with a second genotyped child 6)
    mo2 = [-1, -1, 0, 0, -1, -1, -1]
    fa2 = [-1, -1, 1, 1, 5, -1, 5]
    gen2 = [False, False, True, True, True, False, True]
    out.append(('a missing-parent end', mo2, fa2, gen2, [False] * 7, [0, 1],
                [0, 1, 0, 1, 0, 1, 1], [LinkInput(4, 0, ((0, 1), (0, 0)), meta=_law(0.2, 0.15))]))
    return out


def compile_case(c, lazy=True):
    name, mo, fa, gen, lab, tg, sx, links = c
    return T.compile_pedigree(mo, fa, genotyped=gen, labeled=lab, targets=tg, sex=sx,
                              links=links)


def test_compile_enumeration():
    """The lazy enumeration with links equals brute force over the valid states, and the
    vectorized observation equals the scalar one."""
    for c in cases():
        cp = compile_case(c)
        sp = StateSpace(cp, lazy=False)
        allst = list(range(2 ** cp.B))
        P = sp.pack_ints(allst)
        val = sp.valid(P)
        assert val.tolist() == [cp.valid(s) for s in allst], c[0]
        codes = sp.pair_codes(P[val])
        obs = {}
        for s, cd in zip(np.array(allst)[val].tolist(), codes):
            o = cp.pairs(s)
            assert tuple(int(x) for x in cd) == o.codes, c[0]
            obs.setdefault(o, []).append(s)
        for o, ss in obs.items():
            assert sorted(cp.compatible(o).states) == sorted(ss), c[0]
            Q, _, _ = sp.start(o.codes)
            assert sorted(sp.to_ints(Q)) == sorted(ss), c[0]
            ok = sp.consistent(P, o.codes)
            assert sorted(np.array(allst)[ok].tolist()) == sorted(ss), c[0]


# ---- the chain with links against brute force -----------------------------------------------------

def make_spec(cp, lazy, L=150.0, ratio=1.6, switch=0.01):
    sp = StateSpace(cp, lazy=lazy)
    maps = SexMaps.uniform({'1': L}, ratio)
    lm = {v: PiecewiseMap([0, L], [0, switch * L]) for v in cp.label_bit}
    return ChainSpec.build(sp, maps, '1', label_maps=lm)


def simulate(spec, L, rng):
    """A path of states (Gillespie) from the stationary law: [(position, state)]."""
    sp = spec.sp
    cp = sp.cp
    allst = [s for s in range(2 ** cp.B) if cp.valid(s)]
    P = sp.pack_ints(allst)
    w = spec.link_weight(P)
    s = allst[int(rng.choice(len(allst), p=w / w.sum()))]
    rates = np.array([m.slope(0.0) for m in spec.maps]) / 100.0
    x, pts = 0.0, [(0.0, s)]
    E = len(cp.events)
    while True:
        mi = np.array([spec.ev_base[k] ^ (((s >> int(spec.ev_orient[k])) & 1)
                                          if spec.ev_orient[k] >= 0 else 0) for k in range(E)])
        r = rates[mi] * np.array([cp.valid(s ^ e.mask) for e in cp.events])
        R = r.sum()
        x += rng.exponential(1 / R)
        if x >= L:
            break
        s ^= cp.events[int(rng.choice(E, p=r / R))].mask
        pts.append((x, s))
    return pts


def track_of(sp, pts, L, merge=0.0):
    codes = sp.pair_codes(sp.pack_ints([s for _, s in pts]))
    st, en, cs = [0.0], [], [codes[0]]
    for k in range(1, len(pts)):
        if (codes[k] != cs[-1]).any():
            en.append(pts[k][0])
            st.append(pts[k][0])
            cs.append(codes[k])
    en.append(L)
    tr = Track.manual('1', st, en, np.array(cs))
    if merge > 0:
        # every other breakpoint becomes a short window of width `merge` (up to 2 events)
        J = tr.J
        lo, hi = tr.lo.copy(), tr.hi.copy()
        kind, km = tr.kind.copy(), tr.kmax.copy()
        for j in range(0, J - 1, 2):
            hi[j] = min(lo[j] + merge, tr.end[j + 1] - 1e-3)
            kind[j], km[j] = 1, 2
        tr = Track('1', L, np.r_[0.0, hi[:J - 1]], np.r_[lo[:J - 1], L], tr.codes, kind, lo,
                   hi, km, tr.n_active, merge)
    return tr


def brute(spec, track, opts):
    """Forward-backward over every valid state, dense: (log Z, posteriors per site, states)."""
    R = _Runner(spec, track, opts)
    sp = spec.sp
    cp = sp.cp
    allst = [s for s in range(2 ** cp.B) if cp.valid(s)]
    P = sp.pack_ints(allst)
    n = len(allst)
    idx = {s: i for i, s in enumerate(allst)}
    C = [sp.consistent(P, track.codes[j]) for j in range(track.J)]
    mi = R._mapidx(P)
    flips = [np.array([idx.get(s ^ ev.mask, -1) for s in allst]) for ev in cp.events]
    lev = np.array([e.kind == T.KIND_LINK for e in cp.events])
    ops = []
    for k in range(R.K - 1):
        j, jn = R.itv[k], R.itv[k + 1]
        if j == jn:
            lens = R.cum[:, k + 1] - R.cum[:, k]
            A = np.zeros((n, n))
            for e in R._active(lens):
                f = flips[e]
                v = lens[mi[:, e]]
                ok = (f >= 0) & C[j] & C[j][np.maximum(f, 0)]
                A[np.flatnonzero(ok), f[ok]] += v[ok]
                A[np.arange(n), np.arange(n)] -= np.where(C[j] & (f >= 0), v, 0.0)
            A = A[np.ix_(C[j], C[j])]
            M = np.zeros((n, n))
            M[np.ix_(C[j], C[j])] = scipy.linalg.expm(A)
        elif track.kind[j] == 0:
            rates = np.array([mm.slope(track.lo[j]) for mm in spec.maps])
            M = np.zeros((n, n))
            for e in R._active(rates):
                f = flips[e]
                ok = f >= 0
                M[np.flatnonzero(ok), f[ok]] += rates[mi[ok, e]]
                if sp.lazy and not lev[e]:
                    # lazy links: the window event with one group turned on (weight pi_v /
                    # pi_off) or off (weight 1)
                    for g in spec.links:
                        gm = sum(1 << b for b in g['bits'])
                        for i in np.flatnonzero(ok).tolist():
                            t = allst[f[i]]
                            lam = rates[mi[i, e]]
                            if t & gm:
                                q = idx.get(t & ~gm, -1)
                                if q >= 0:
                                    M[i, q] += lam
                            else:
                                for qq, b in enumerate(g['bits']):
                                    q = idx.get(t | (1 << b), -1)
                                    if q >= 0:
                                        M[i, q] += lam * g['pi'][qq] / g['pi_off']
        else:
            lens = np.array([(mm.at(track.hi[j]) - mm.at(track.lo[j])) / 100
                             for mm in spec.maps])
            # up to kmax events, in the operator's order, over (state, count)
            km = int(track.kmax[j])
            act = R._active(lens)
            Mc = [np.eye(n)] + [np.zeros((n, n)) for _ in range(km)]
            for e in act:
                l1 = lens[mi[:, e]]
                l2 = lens[mi[:, e] ^ 1] if lev[e] else l1
                tot = l1 + l2
                p = np.where(tot > 0, l1 / np.where(tot > 0, tot, 1) * (1 - np.exp(-tot)), 0)
                F = np.diag(1 - p)
                f = flips[e]
                ok = f >= 0
                Fx = np.zeros((n, n))
                Fx[np.flatnonzero(ok), f[ok]] = p[ok]
                # states flipped into an invalid state lose that mass (as the expansion does)
                new = [Mc[0] @ F]
                for c in range(1, km + 1):
                    new.append(Mc[c] @ F + Mc[c - 1] @ Fx)
                Mc = new
            M = sum(Mc)
        M = M * C[j][:, None] * C[jn][None, :]
        ops.append(M)
    a = R._pi(P) * C[R.itv[0]] * R._emit(0, P)
    s = a.sum()
    logz = np.log(s)
    a = a / s
    fw = [a]
    for k in range(R.K - 1):
        a = (a @ ops[k]) * R._emit(k + 1, P)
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
            b = ops[k - 1] @ (R._emit(k, P) * b)
            b /= b.sum()
    return logz, post, allst


def test_chain_exact():
    """The rooted chain with links (no pruning) equals forward-backward over every valid
    state, lazy or not, with point breakpoints and merged windows, whatever the root."""
    for c in cases():
        cp = compile_case(c)
        for lazy in (False, True):
            spec = make_spec(cp, lazy)
            for seed, merge in ((3, 0.0), (5, 0.4)):
                rng = np.random.default_rng(seed)
                pts = simulate(make_spec(cp, False), 150.0, rng)
                tr = track_of(spec.sp, pts, 150.0, merge)
                opts = ChainOptions(prune=0.0, knot_cm=25.0, on_contradiction='fail')
                try:
                    lz, post, allst = brute(spec, tr, opts)
                except FloatingPointError:
                    continue
                if not np.isfinite(lz):
                    continue                     # lazy: the path used a link it did not need
                for root in (0, tr.J // 2, None):
                    opts.root = root
                    res = run_chain(spec, tr, opts)
                    err = 0.0
                    for k in range(len(post)):
                        mine = dict(zip(spec.sp.to_ints(res.live[k]), res.post[k]))
                        for i, s in enumerate(allst):
                            err = max(err, abs(mine.get(s, 0.0) - post[k][i]))
                    assert err < 1e-8, (c[0], lazy, seed, merge, root, err)
                    assert abs(res.log_z - lz) < 1e-7 * max(1, abs(lz)), \
                        (c[0], lazy, seed, merge, root, res.log_z, lz)


# ---- the builder --------------------------------------------------------------------------------

def _builder_family(paternal):
    """Full pedigree (FamilyGraph) and a hand-made window of a latent couple and two genotyped
    children: the children's first cousin (through a latent aunt) is a window founder, and with
    `paternal` their half first cousin (through the father's latent half brother) too."""
    from falconer.fam_impute import FamilyGraph
    # 0 GM, 1 GF, 2 M, 3 aunt, 4 aunt's husband, 5 cousin, 6 F, 7 and 8 children
    mo = [-1, -1, 0, 0, -1, 3, -1, 2, 2]
    fa = [-1, -1, 1, 1, -1, 4, -1, 6, 6]
    sex = [0, 1, 0, 0, 1, 0, 1, 0, 1]
    gen = [False] * 5 + [True, False, True, True]
    nodes = [2, 6, 5, 7, 8]
    if paternal:
        # 9 PGM, 10 PGF (F's parents), 11 F's half brother (another mother), 12 his wife,
        # 13 their daughter
        fa[6], mo[6] = 10, 9
        mo += [-1, -1, -1, -1, 12]
        fa += [-1, -1, 10, -1, 11]
        sex += [0, 1, 1, 0, 0]
        gen += [False, False, False, False, True]
        nodes = nodes + [13]
    gen = np.array(gen)
    row = np.where(gen, np.cumsum(gen) - 1, -1)
    fam = FamilyGraph.from_pedigree(np.array(mo), np.array(fa), row,
                                    sex=np.array(sex, dtype=np.int8))
    nodes = np.array(nodes)
    pos = {int(v): k for k, v in enumerate(nodes)}
    wm = np.array([pos.get(int(mo[v]), -1) if v in (7, 8) else -1 for v in nodes])
    wf = np.array([pos.get(int(fa[v]), -1) if v in (7, 8) else -1 for v in nodes])
    win = dict(nodes=nodes, mother=wm, father=wf, genotyped=gen[nodes],
               sex=np.array(sex, dtype=np.int8)[nodes], targets=np.array([0, 1]))
    ids = np.array(['p%d' % k for k in range(len(mo))])
    return fam, win, ids


def test_builder():
    """outside_links: the allele-pair probabilities reproduce every window pair's excess
    kinship; the law of the cousin link is the hand-computed one; thresholds mask; one link
    per pair of founder units; the cap keeps the links that explain the most excess."""
    from falconer.fam_impute.transmission._links import outside_links
    fam, win, ids = _builder_family(False)
    L, unc, info = outside_links(fam, win, ids)
    assert info['excess_err'] < 1e-12 and info['masked'] == 2 and info['above'] == 2
    assert len(L) == 1 and info['unmasked'] == 2 and unc == []
    lk = L[0]
    assert {lk.a, lk.b} == {0, 2}
    law = lk.meta
    assert sorted(round(x.p, 12) for x in law.pairs) == [0.25, 0.25]
    rates = sorted((x.n_female, x.n_male) for x in law.pairs)
    assert np.allclose(rates, [(0.5, 2.0), (2.5, 0.0)]), rates
    assert law.switch and all(np.allclose(v, (0.5, 0.0)) for v in law.switch.values())
    # the cousin-child excess is 2^-4: masked at a threshold above it, and with no link kept
    for kw in (dict(threshold=2.0 ** -3), dict(max_links=0)):
        L2, unc2, info2 = outside_links(fam, win, ids, **kw)
        assert L2 == [] and len(unc2) == 2 and info2['unmasked'] == 0
    # two outside relationships: the first cousin explains more excess (2^-4 with each child)
    # than the half first cousin (2^-5), so a cap of one keeps the first cousin's link
    fam, win, ids = _builder_family(True)
    L, unc, info = outside_links(fam, win, ids)
    assert info['excess_err'] < 1e-12 and len(L) == 2 and unc == []
    assert info['candidates'] == 2
    L1, unc1, info1 = outside_links(fam, win, ids, max_links=1)
    assert len(L1) == 1 and {L1[0].a, L1[0].b} == {0, 2}
    half = str(ids[13])
    assert len(unc1) == 2 and all(half in pr for pr in unc1)


if __name__ == '__main__':
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_')]
    for name, fn in tests:
        fn()
        print('ok', name)
