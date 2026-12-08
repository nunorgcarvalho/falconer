#!/usr/bin/env python3
r"""Links (TM-2c; design `notes/fam_impute/descent_design.md` 3.4.2): checks and benchmarks.

`check1`: a window with one link against the exact chain on the full small pedigree.  The family
is the prototype's "two children and a cousin through a latent aunt" (design 4.5.3): a latent
couple, two genotyped children, the mother's latent sister and her genotyped child, latent
grandparents.  Chromosomes are simulated on the full pedigree (uniform maps, female-to-male
ratio 1.6), and the pair codes of the three genotyped people are traced by
  * exact: the chain on the full pedigree;
  * link: the window (the couple, the children, the cousin as a founder) with one link between
    the mother and the cousin (allele pairs (mother's maternal, cousin's maternal) and (mother's
    paternal, cousin's maternal), each with p = 1/4 and its path's meioses by sex), non-lazy;
  * lazy: the same with lazy links (dormant values lumped with off);
  * mask: the window without the link, the cousin's pairs unconstrained (TM-2's mask).
Reported per data level (unphased, phased): the mean total-variation distance between each
method's posterior over configurations and the exact one, and the mean weight on the true
configuration, both on the full partition (observed haplotypes and the couple's alleles,
outside sharing included; not for the mask, which cannot represent it) and on the window's own
partition (the cousin's alleles apart, as TM-2's truth).

Usage:

    python3 fam_impute/bench/tm2c_links.py check1 --chroms 200
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from falconer.fam_impute import transmission as T  # noqa: E402
from falconer.fam_impute.transmission import LinkInput, LinkLaw, PairLaw  # noqa: E402
from falconer.fam_impute.transmission._states import StateSpace  # noqa: E402
from falconer.fam_impute.transmission._maps import SexMaps, PiecewiseMap  # noqa: E402
from falconer.fam_impute.transmission._track import Track  # noqa: E402
from falconer.fam_impute.transmission._chain import ChainSpec, ChainOptions, run_chain  # noqa: E402


# ---- check 1 ------------------------------------------------------------------------------------

def cousin_family(labeled):
    """Full pedigree and window (input arrays), with the same observed order (cousin, child,
    child) and target order (mother, father)."""
    # full: 0 GM, 1 GF, 2 M, 3 aunt, 4 aunt's husband, 5 cousin, 6 F, 7 and 8 children
    full = dict(mother=[-1, -1, 0, 0, -1, 3, -1, 2, 2], father=[-1, -1, 1, 1, -1, 4, -1, 6, 6],
                genotyped=[False] * 5 + [True, False, True, True], targets=[2, 6],
                sex=[0, 1, 0, 0, 1, 0, 1, 0, 1])
    # window: 0 M, 1 F, 2 cousin (a founder), 3 and 4 children
    win = dict(mother=[-1, -1, -1, 0, 0], father=[-1, -1, -1, 1, 1],
               genotyped=[False, False, True, True, True], targets=[0, 1], sex=[0, 1, 0, 0, 1])
    for d in (full, win):
        d['labeled'] = [g and labeled for g in d['genotyped']]
    # paths: (mother's maternal, cousin's maternal) through the grandmother, 3 female meioses;
    # (mother's paternal, cousin's maternal) through the grandfather, the aunt's meiosis to
    # the cousin (female) and two male ones.  They fork above the aunt: a crossover in her
    # meiosis to the cousin moves from one to the other with probability 1/2
    law = LinkLaw((PairLaw(0.25, 2.5, 0.0), PairLaw(0.25, 0.5, 2.0)),
                  switch={(0, 1): (0.5, 0.0), (1, 0): (0.5, 0.0)})
    link = LinkInput(0, 2, ((0, 0), (1, 0)), meta=law, switches=((0, 1),))
    return full, win, link


def _compile(d, links=()):
    return T.compile_pedigree(d['mother'], d['father'], genotyped=d['genotyped'],
                              labeled=d['labeled'], targets=d['targets'], sex=d['sex'],
                              links=links)


def _spec(cp, L, ratio, lazy=True, switch=0.0):
    sp = StateSpace(cp, lazy=lazy)
    maps = SexMaps.uniform({'1': L}, ratio)
    lm = {v: PiecewiseMap([0, L], [0, switch * L]) for v in cp.label_bit}
    return ChainSpec.build(sp, maps, '1', label_maps=lm)


def _simulate(spec, L, rng):
    """Gillespie on the full pedigree's compiled states (uniform maps): [(position, state)]."""
    sp, cp = spec.sp, spec.sp.cp
    s = int(rng.integers(0, 2 ** cp.B))
    rates = np.array([m.slope(0.0) for m in spec.maps]) / 100.0
    x, pts = 0.0, [(0.0, s)]
    E = len(cp.events)
    while True:
        mi = np.array([spec.ev_base[k] ^ (((s >> int(spec.ev_orient[k])) & 1)
                                          if spec.ev_orient[k] >= 0 else 0) for k in range(E)])
        r = rates[mi]
        R = r.sum()
        x += rng.exponential(1 / R)
        if x >= L:
            return pts
        s ^= cp.events[int(rng.choice(E, p=r / R))].mask
        pts.append((x, s))


def _key(part, n_obs, cousin_slots=None):
    """A configuration key with the targets' sides merged (stage C does not use them), and
    with `cousin_slots` given, the window's own partition: those slots taken out of their
    classes into classes of their own."""
    base = 2 * n_obs
    cls = []
    for c in part.classes:
        mem = [x if x < base else base + 2 * ((x - base) // 2) for x in c]
        if cousin_slots is not None:
            own = [x for x in mem if x in cousin_slots]
            rest = [x for x in mem if x not in cousin_slots]
            for x in own:
                cls.append((x, 'own'))
            if rest:
                cls.append(tuple(sorted(rest)))
            continue
        cls.append(tuple(sorted(mem)))
    return frozenset(cls)


def _posteriors(sp, res, n_obs, cousin_slots, links=True):
    """Per site, {key: weight} (full and window-only keys)."""
    out_f, out_w = [], []
    for k in range(len(res.post)):
        parts, _, w = sp.configurations(res.live[k], res.post[k], links=links)
        f, ww = {}, {}
        for p, x in zip(parts, w):
            kf = _key(p, n_obs)
            kw = _key(p, n_obs, cousin_slots)
            f[kf] = f.get(kf, 0.0) + x
            ww[kw] = ww.get(kw, 0.0) + x
        out_f.append(f)
        out_w.append(ww)
    return out_f, out_w


def _tv(a, b):
    ks = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in ks)


def check1(n_chroms, L=150.0, ratio=1.6, seed=1, log=print):
    rows = []
    for labeled in (False, True):
        full, win, link = cousin_family(labeled)
        cpf = _compile(full)
        cpw = _compile(win, [link])
        cpm = _compile(win)
        no = int(cpf.observed.size)
        lab_obs = cpf.labeled[cpf.observed]
        # the cousin is observed person 0 in both: her slots
        cs = {0, 1} if lab_obs[0] else {0}
        specf = _spec(cpf, L, ratio)
        specs = {'link': _spec(cpw, L, ratio, lazy=False), 'lazy': _spec(cpw, L, ratio, lazy=True),
                 'mask': _spec(cpm, L, ratio)}
        rng = np.random.default_rng(seed)
        acc = {m: dict(tv_full=[], tv_win=[], truth_full=[], truth_win=[], restarts=0, sec=0.0)
               for m in ('exact', 'link', 'lazy', 'mask')}
        for c in range(n_chroms):
            pts = _simulate(specf, L, rng)
            codes = specf.sp.pair_codes(specf.sp.pack_ints([s for _, s in pts]))
            st, en, cs_ = [0.0], [], [codes[0]]
            states = [pts[0][1]]
            for k in range(1, len(pts)):
                if (codes[k] != cs_[-1]).any():
                    en.append(pts[k][0])
                    st.append(pts[k][0])
                    cs_.append(codes[k])
                    states.append(pts[k][1])
            en.append(L)
            tr = Track.manual('1', st, en, np.array(cs_))
            # the cousin's pairs (observed person 0 with the others) are pairs 0 and 1: the
            # mask leaves them unconstrained, and intervals that no longer differ are joined
            # (breakpoints the mask hides become zero-width windows: the same sites, no event)
            cm = np.where(np.arange(codes.shape[1])[None, :] < no - 1, -1, np.array(cs_))
            same = (cm[1:] == cm[:-1]).all(axis=1)
            trm = Track.manual('1', st, en, cm, kind=same.astype(np.int8),
                               kmax=np.where(same, 1, -1))
            opts = ChainOptions(prune=0.0, knot_cm=10.0)
            res = {}
            for m, spec, t in (('exact', specf, tr), ('link', specs['link'], tr),
                               ('lazy', specs['lazy'], tr), ('mask', specs['mask'], trm)):
                t0 = time.time()
                r = run_chain(spec, t, opts)
                acc[m]['sec'] += time.time() - t0
                acc[m]['restarts'] += int(r.diagnostics['restarts'])
                res[m] = (spec, r)
            post = {m: _posteriors(spec.sp, r, no, cs) for m, (spec, r) in res.items()}
            r0 = res['exact'][1]
            # the true state at each site: the path's state at the site's position
            xs = np.array([x for x, _ in pts])
            for k in range(len(r0.pos)):
                x = float(r0.pos[k])
                # sites away from interval ends (the state there is unambiguous)
                j = int(r0.interval[k])
                if min(x - tr.start[j], tr.end[j] - x) < 0.5:
                    continue
                s = pts[int(np.searchsorted(xs, x, side='right') - 1)][1]
                part = cpf.partition(s, targets=True)
                tf, tw = _key(part, no), _key(part, no, cs)
                for m in acc:
                    pf, pw = post[m][0][k], post[m][1][k]
                    acc[m]['truth_full'].append(pf.get(tf, 0.0))
                    acc[m]['truth_win'].append(pw.get(tw, 0.0))
                    acc[m]['tv_full'].append(_tv(pf, post['exact'][0][k]))
                    acc[m]['tv_win'].append(_tv(pw, post['exact'][1][k]))
        for m, a in acc.items():
            row = dict(level='phased' if labeled else 'unphased', method=m, chroms=n_chroms,
                       sites=len(a['truth_full']),
                       truth_full=float(np.mean(a['truth_full'])),
                       truth_win=float(np.mean(a['truth_win'])),
                       tv_full=float(np.mean(a['tv_full'])), tv_win=float(np.mean(a['tv_win'])),
                       restarts=a['restarts'], sec=a['sec'])
            rows.append(row)
            log(json.dumps(row))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c1 = sub.add_parser('check1')
    c1.add_argument('--chroms', type=int, default=100)
    c1.add_argument('--seed', type=int, default=1)
    c1.add_argument('--out')
    a = ap.parse_args(argv)
    if a.cmd == 'check1':
        rows = check1(a.chroms, seed=a.seed)
        if a.out:
            with open(a.out, 'w') as f:
                json.dump(rows, f, indent=1)


if __name__ == '__main__':
    main()
