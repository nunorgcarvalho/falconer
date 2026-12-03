#!/usr/bin/env python3
"""
Generate the haplotype-score library of pedImpute's phased evidence
(falconer/ped_impute/library_data/hapscore_t*.json) by simulation in popstatgensim (design
sections 2.3 and 3.6, task C3).

The statistic (`segments.hap_scores`): for a pair of phased people, the fraction of their
sharing that lies on one haplotype of each of them, chromosome by chromosome (PONDEROSA's
haplotype score).  The designed pedigree and relative types are those of the sibship library
(`make_multiway_library.design`): a sibship of seven and every relative type of degree 2 and 3
it has, from a sibling's view.  The scores of the pairs (sibling, relative) for the first
`--sibs` siblings are collected per type, from exact segments (a simulated segment's haplotype
index is the true parent of origin; the scores do not depend on the arbitrary per-chromosome
flip of a phaser's indices) and from the same segments with switch errors at each rate of the
grid (`segments.randomize_phase`: a Poisson process per person and chromosome that splits the
segments).  A threshold drops the pieces shorter than it after the splits.  The library is a
histogram of $1 - h$ per type, per member of the pair, per rate and threshold; a held-out
population gives the checks: the mean log density of the test scores and the accuracy of the
term alone in telling the degree-2 types apart (equal prior over the types of the degree).

usage: PYTHONPATH=<popstatgensim>/src python ped_impute/sim/make_hap_library.py \\
           --work /scratch/dir [--out falconer/ped_impute/library_data] [--copies-train 2000]
"""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import make_multiway_library as M                       # noqa: E402
from falconer.ped_impute import multiway as MW         # noqa: E402
from falconer.ped_impute import segments as G          # noqa: E402
from falconer.ped_impute import types as T             # noqa: E402

EDGES = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.13, 0.16, 0.2, 0.24, 0.28, 0.32,
         0.36, 0.4, 0.44, 0.5]
RHO = [0.0, 0.002, 0.005, 0.01, 0.02, 0.04]
LIMITATIONS = ('exact segments of a Haldane sex-averaged map, with switch errors at a constant '
               'rate per cM as the only phase error (no caller error); the two scores of a pair '
               'are treated as independent given the type; relatives outside the design (double '
               'first cousins, inbred relatives, degree 4 and beyond) are not in the library and '
               'score as the mixture of their degree (no information)')


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def collect(psg, R, ind, xs, codes, copies, rhos, thresholds, sibs, n_sites, seed, batch=250):
    """{(t, rho): {code: array (n, 2) of (h_sibling, h_relative)}}, NaN where the pair shares
    nothing."""
    out = {(t, r): {codes[x]: [] for x in xs if codes[x] not in ('UN', 'CX')}
           for t in thresholds for r in rhos}
    ids = [d['id'] for d in ind]
    role = {r: q for q, r in enumerate(ids)}
    use = [x for x in xs if codes[x] not in ('UN', 'CX')]
    for q, b0 in enumerate(range(0, copies, batch)):
        nb = min(batch, copies - b0)
        pop, dp = M.simulate(psg, ind, nb, n_sites, seed * 1000 + q)
        log('simulated %d copies, seed %d' % (nb, seed * 1000 + q))
        seg = R.ibd_segments_among(pop, np.arange(pop.individuals.n), 0.0)
        chrom_cm = {str(c + 1): float(x) for c, x in enumerate(np.asarray(pop.genome.map.chrom_cm))}
        pairs = []                       # (copy, sibling, relative) as global positions
        for f in range(nb):
            g = np.flatnonzero(dp.family == f)
            pos = np.empty(len(ids), np.int64)
            pos[dp.role[g]] = g
            for s in M.SIBS[:sibs]:
                for x in use:
                    pairs.append((pos[role[s]], pos[role[x]], x))
        want = {(min(a, b), max(a, b)) for a, b, _ in pairs}
        i, j = seg.i.astype(np.int64), seg.j.astype(np.int64)
        key = np.minimum(i, j) * np.int64(pop.individuals.n) + np.maximum(i, j)
        wk = np.array(sorted(a * pop.individuals.n + b for a, b in want), np.int64)
        keep = np.isin(key, wk)
        tab = {'id1': i[keep].astype(str), 'id2': j[keep].astype(str),
               'hap1': seg.hap_i[keep].astype(np.int64), 'hap2': seg.hap_j[keep].astype(np.int64),
               'chrom': (seg.chrom[keep] + 1).astype(str), 'start_cm': seg.start_cm[keep],
               'end_cm': seg.end_cm[keep]}
        del pop, seg
        for r in rhos:
            t0 = time.time()
            tr = tab if r == 0 else G.randomize_phase(tab, seed=seed * 7919 + q, switch_per_cm=r,
                                                      chrom_cm=chrom_cm, min_cm=0.0)
            for t in thresholds:
                idx = G.SegmentIndex(tr, min_cm=t)
                got = {c: [] for c in out[(t, r)]}
                for a, b, x in pairs:
                    hs = G.hap_scores(idx.pair(str(a), str(b)))
                    got[codes[x]].append((hs.h_x, hs.h_y))
                for c, v in got.items():
                    out[(t, r)][c].append(np.array(v, float).reshape(-1, 2))
            log('  rho %g: scores (%.0fs)' % (r, time.time() - t0))
    return {k: {c: np.concatenate(v) for c, v in d.items()} for k, d in out.items()}


def histogram(scores):
    """Smoothed histogram masses of 1 - h for the two members: (2, bins)."""
    ok = np.isfinite(scores).all(axis=1)
    h = []
    for m in (0, 1):
        n, _ = np.histogram(1.0 - scores[ok, m], bins=EDGES)
        h.append((n + 0.5) / (n.sum() + 0.5 * n.size))
    return np.array(h), int(ok.sum()), int((~ok).sum())


def _group(code):
    """Class of a degree-2 raw type for the term-alone check: half-siblings, a relative through
    one ancestor line who is older (`older`: grandparent, aunt or uncle of the first person) or
    younger (`younger`: grandchild, niece or nephew)."""
    u, v, a = T.parse_code(code)
    return 'HS' if u == v else ('older' if u > v else 'younger')


def check(lib, test, rho):
    """Held-out mean log density per type and the accuracy of the term alone on the degree-2
    types (from the first person's view, equal prior over the degree's types): `exact` the
    type, `group` half-sibling against older against younger relative (what the scores can
    tell: grandparent from aunt or uncle needs the sibship and segment-count evidence)."""
    out = {'logpdf': {}, 'degree2': {}}
    deg2 = lib.by_degree.get(2, [])
    grp = np.array([_group(k) for k in deg2])
    for c, s in test.items():
        ok = np.isfinite(s).all(axis=1)
        if not ok.any():
            continue
        out['logpdf'][c] = float(np.mean([lib.logpdf(c, a, b, rho) for a, b in s[ok]]))
    for c in deg2:
        if c not in test:
            continue
        s = test[c]
        s = s[np.isfinite(s).all(axis=1)]
        if not s.size:
            continue
        L = np.array([[lib.logpdf(k, a, b, rho) for k in deg2] for a, b in s])
        # the group's posterior: summed over the group's types (equal prior)
        P = np.exp(L - L.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        G3 = {g: P[:, grp == g].sum(axis=1) for g in ('HS', 'older', 'younger')}
        top = np.array(deg2)[L.argmax(axis=1)]
        want = _group(c)
        out['degree2'][c] = {
            'n': int(s.shape[0]), 'accuracy_exact': float(np.mean(top == c)),
            'accuracy_group': float(np.mean(np.argmax([G3[g] for g in G3], axis=0)
                                            == list(G3).index(want))),
            'mean_p_group': float(G3[want].mean())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--work', required=True, help='scratch directory')
    ap.add_argument('--out', default=os.path.join(ROOT, 'falconer', 'ped_impute', 'library_data'))
    ap.add_argument('--copies-train', type=int, default=2000)
    ap.add_argument('--copies-test', type=int, default=800)
    ap.add_argument('--sibs', type=int, default=3)
    ap.add_argument('--n-sites', type=int, default=200000)
    ap.add_argument('--min-cm', type=float, nargs='+', default=[2.0, 3.0, 4.0])
    ap.add_argument('--rho', type=float, nargs='+', default=RHO)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--explore', action='store_true', help='print the checks, write nothing')
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    import popstatgensim as psg
    from popstatgensim.cohort import relatedness as R
    ind, xs = M.design()
    codes = M.relative_types(ind, xs)
    log('relatives: %s' % json.dumps(codes))
    tr = collect(psg, R, ind, xs, codes, args.copies_train, args.rho, args.min_cm, args.sibs,
                 args.n_sites, args.seed)
    te = collect(psg, R, ind, xs, codes, args.copies_test, args.rho, args.min_cm, args.sibs,
                 args.n_sites, args.seed + 500)
    for t in args.min_cm:
        types = {}
        counts = {}
        for c in tr[(t, args.rho[0])]:
            hx, hy = [], []
            for r in args.rho:
                h, n, nn = histogram(tr[(t, r)][c])
                hx.append(h[0]), hy.append(h[1])
                counts[c] = {'n': n, 'n_no_segments': nn}
            types[c] = {'x': np.array(hx).tolist(), 'y': np.array(hy).tolist(), **counts[c]}
        lib_d = {'name': 'hapscore', 'statistic': 'hap_scores', 'scale': 'one_minus_h',
                 'min_cm': t, 'edges': EDGES, 'rho': args.rho, 'types': types,
                 'provenance': {
                     'generator': 'ped_impute/sim/make_hap_library.py',
                     'falconer_commit': M.git(ROOT),
                     'popstatgensim_commit': M.git(os.path.dirname(os.path.dirname(psg.__file__))),
                     'created': datetime.date.today().isoformat(),
                     'map': 'popstatgensim GenomeMap.human_like: 22 autosomes, sex-averaged, Haldane',
                     'n_sites': args.n_sites, 'seed': args.seed, 'sibs': args.sibs,
                     'copies_train': args.copies_train, 'copies_test': args.copies_test,
                     'design': 'sibship of 7 with relatives of every degree-2 and degree-3 type '
                               '(make_multiway_library.design)',
                     'kind': 'exact IBD segments, switch errors at the listed rates (per cM)',
                     'limitations': LIMITATIONS}}
        lib = MW.HapLibrary(lib_d)
        lib_d['check'] = {}
        for r in args.rho:
            ck = check(lib, te[(t, r)], r)
            lib_d['check']['%g' % r] = ck
            log('t=%g rho=%g degree 2, term alone (exact type / group): %s' % (t, r, '  '.join(
                '%s %.2f/%.2f' % (c, v['accuracy_exact'], v['accuracy_group'])
                for c, v in ck['degree2'].items())))
        if args.explore:
            continue
        path = os.path.join(args.out, 'hapscore_t%g.json' % t)
        with open(path, 'w') as f:
            json.dump(lib_d, f, indent=1)
        log('wrote %s' % path)


if __name__ == '__main__':
    main()
