#!/usr/bin/env python3
"""
Generate the sibship library of pedImpute's multi-way evidence
(falconer/ped_impute/library_data/multiway_t*.json) by simulation in popstatgensim (design
section 3.6, task C2).

The statistic (`multiway.sibship_psi`): for a relative X of a full sibship S of k sampled
members, with $C_s$ the union of X's segments with sibling s and $|\\cdot|$ the length over
the genome length,

$$\\psi = \\frac{\\sum_{s < s'} |C_s \\cap C_{s'}|}{\\sum_{s < s'} |C_s|\\,|C_{s'}|}.$$

It measures how much of the sibship's parental genomes X's sharing covers: about 1 when X is
IBD with a parent of S on one haplotype everywhere (grandparent, half-sibling, niece), 1.5 for
an aunt or uncle (IBD2 with the parent on a quarter of the genome), 2 for every third-degree
relative.  Pairwise statistics cannot see it (CREST's three-way ratios and DRUID's coverage
are the same idea).

One designed pedigree holds every relative type of degree 2 and 3 that a relative can have to
a whole sibship (the same type to every member): a sibship of seven (s1..s7) of P and her
partner; P's parents (grandparents), P's mother's parents (great-grandparents) and the mother's
brother (great-uncle); P's full sister (aunt) and her child (first cousin); P's paternal
half-brother (half-uncle) and his child (half first cousin, degree 4); P's child with another
partner (half-sibling) and that child's child (half-niece); s7's child and grandchild (niece,
great-niece); the great-uncle's child (degree 4).  Types are read from the design (most recent
common ancestors) and checked against popstatgensim's pedigree kinship.  It is repeated as
disjoint copies (`Population.from_pedigree`, mosaic store, `GenomeMap.human_like`, Haldane).

For each copy, threshold and k = 2..6 (siblings s1..sk), psi of every relative is computed from
the exact segments at that threshold.  A location and scale of log psi (`multiway.log_psi`) are
fitted per type and k on a training population (the term scores a Student-t with
`multiway.PSI_DF` degrees of freedom on that scale, whose tails are robust to the slight excess
the simulations show), and a held-out population gives the checks (mean and SD on the test copies, the
Kolmogorov-Smirnov distance of the probability integral transforms).

usage: PYTHONPATH=<popstatgensim>/src python ped_impute/sim/make_multiway_library.py \\
           --work /scratch/dir [--out falconer/ped_impute/library_data] [--copies-train 3000]
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from falconer.ped_impute import multiway as MW         # noqa: E402
from falconer.ped_impute import segments as G          # noqa: E402
from falconer.ped_impute import types as T             # noqa: E402

SIBS = ['s%d' % k for k in range(1, 8)]
K_MAX = 6
LIMITATIONS = ('exact segments of a Haldane sex-averaged map; no caller error, no phasing; '
               'relatives outside the design (double first cousins, inbred relatives) are not '
               'in the library and score as the mixture of their degree (no information)')


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def design():
    """The individuals of one copy (psgs.pedigree/1 entries) and the relatives X (roles)."""
    ind = []

    def add(i, g, m=None, f=None, sex=None):
        d = {'id': i, 'generation': g, 'sex': sex}
        if m:
            d['mother'], d['father'] = m, f
        ind.append(d)

    add('GGf', 0, sex='F'); add('GGm', 0, sex='M')                              # noqa: E702
    add('G1', 1, 'GGf', 'GGm', 'F'); add('B', 1, 'GGf', 'GGm', 'M')            # noqa: E702
    add('G2', 1, sex='M'); add('G3', 1, sex='F'); add('Bs', 1, sex='F')        # noqa: E702
    add('P', 2, 'G1', 'G2', 'F'); add('A', 2, 'G1', 'G2', 'F')                 # noqa: E702
    add('H', 2, 'G3', 'G2', 'M'); add('B1', 2, 'Bs', 'B', 'M')                 # noqa: E702
    add('Q', 2, sex='M'); add('R', 2, sex='M'); add('As', 2, sex='M')          # noqa: E702
    add('Hs', 2, sex='F')
    for k, s in enumerate(SIBS):
        add(s, 3, 'P', 'Q', 'F' if k % 2 == 0 else 'M')
    add('J', 3, 'P', 'R', 'M'); add('A1', 3, 'A', 'As', 'F')                   # noqa: E702
    add('H1', 3, 'Hs', 'H', 'M')
    add('Js', 3, sex='F'); add('Ns', 3, sex='M'); add('N2s', 4, sex='F')       # noqa: E702
    add('J1', 4, 'Js', 'J', 'F'); add('N1', 4, 's7', 'Ns', 'M')                # noqa: E702
    add('N2', 5, 'N2s', 'N1', 'F')
    xs = ['G1', 'G2', 'GGf', 'GGm', 'B', 'B1', 'A', 'A1', 'H', 'H1', 'J', 'J1', 'N1', 'N2', 'G3']
    return ind, xs


def _ancestors(par, x):
    out, stack = {}, [(x, 0)]
    while stack:
        y, d = stack.pop()
        out.setdefault(y, set()).add(d)
        for p in par.get(y, ()):
            stack.append((p, d + 1))
    return out


def type_of(par, a, b):
    """Raw code of (a, b) from a's view by the most recent common ancestors (UN, or CX)."""
    A, B = _ancestors(par, a), _ancestors(par, b)
    common = set(A) & set(B)
    if not common:
        return 'UN'
    anc = {c: set(_ancestors(par, c)) - {c} for c in common}
    mrca = [c for c in common if not any(c in anc[o] for o in common if o != c)]
    if any(len(A[c]) > 1 or len(B[c]) > 1 for c in mrca):
        return 'CX'
    us, vs = {min(A[c]) for c in mrca}, {min(B[c]) for c in mrca}
    if len(us) != 1 or len(vs) != 1:
        return 'CX'
    u, v = us.pop(), vs.pop()
    if len(mrca) == 1:
        return T.type_code(u, v, 1)
    if len(mrca) == 2 and u >= 1 and v >= 1 and any(set(p) == set(mrca) for p in par.values()):
        return T.type_code(u, v, 2)
    return 'CX'


def relative_types(ind, xs):
    """{X: raw code from a sibling's view}; every sibling must give the same code."""
    par = {d['id']: (d['mother'], d['father']) for d in ind if 'mother' in d}
    out = {}
    for x in xs:
        codes = {type_of(par, s, x) for s in SIBS[:K_MAX]}
        if len(codes) != 1:
            raise RuntimeError('relative %s has different types to the siblings: %s' % (x, codes))
        out[x] = codes.pop()
    return out


def simulate(psg, ind, copies, n_sites, seed):
    from popstatgensim.simulation.designed import read_pedigree
    spec = {'schema': 'psgs.pedigree/1', 'individuals': ind, 'copies': int(copies)}
    dp = read_pedigree(spec)
    pop = psg.Population.from_pedigree(spec, genome=psg.GenomeMap.human_like(n_sites),
                                       founders=psg.founders.Independent(n=dp.n_founders),
                                       seed=seed, storage='mosaic')
    return pop, dp


def collect(psg, R, ind, xs, codes, copies, thresholds, n_sites, seed, batch=250):
    """{t: {code: {k: (copies,) psi}}} and {t: {code: {k: (copies,) mean pairwise fraction}}},
    simulated in batches of `batch` copies (seeds seed * 1000 + batch index)."""
    psi = {t: {codes[x]: {k: [] for k in range(2, K_MAX + 1)} for x in xs} for t in thresholds}
    mbar = {t: {codes[x]: {k: [] for k in range(2, K_MAX + 1)} for x in xs} for t in thresholds}
    genome_cm = None
    for q, b0 in enumerate(range(0, copies, batch)):
        nb = min(batch, copies - b0)
        p, m, genome_cm = _collect_batch(psg, R, ind, xs, codes, nb, thresholds, n_sites,
                                         seed * 1000 + q, check=(q == 0))
        for t in thresholds:
            for c in p[t]:
                for k in p[t][c]:
                    psi[t][c][k].append(p[t][c][k])
                    mbar[t][c][k].append(m[t][c][k])
    for d in (psi, mbar):
        for t in d:
            for c in d[t]:
                for k in d[t][c]:
                    d[t][c][k] = np.concatenate(d[t][c][k])
    return psi, mbar, genome_cm


def _collect_batch(psg, R, ind, xs, codes, copies, thresholds, n_sites, seed, check=False):
    pop, dp = simulate(psg, ind, copies, n_sites, seed)
    log('simulated %d copies (%d individuals), seed %d' % (copies, pop.individuals.n, seed))
    ids = [d['id'] for d in ind]
    role = {r: q for q, r in enumerate(ids)}
    if check:           # pedigree kinship check of the design's types
        fam0 = np.flatnonzero(dp.family == 0)
        pos0 = np.empty(len(ids), np.int64)
        pos0[dp.role[fam0]] = fam0
        for x in xs:
            if codes[x] in ('UN', 'CX'):
                continue
            u, v, a = T.parse_code(codes[x])
            k = pop.pedigree.kinship(np.array([pos0[role['s1']]]), np.array([pos0[role[x]]]))[0]
            if abs(k - a * 0.5 ** (u + v + 1)) > 1e-12:
                raise RuntimeError('design type of %s disagrees with pedigree kinship' % x)
    seg = R.ibd_segments_among(pop, np.arange(pop.individuals.n), 0.0)
    genome_cm = float(np.asarray(pop.genome.map.chrom_cm).sum())
    tab = {'id1': seg.i.astype(str), 'id2': seg.j.astype(str), 'hap1': seg.hap_i.astype(np.int64),
           'hap2': seg.hap_j.astype(np.int64), 'chrom': seg.chrom.astype(str),
           'start_cm': seg.start_cm, 'end_cm': seg.end_cm}
    del pop, seg
    psi = {t: {codes[x]: {k: np.full(copies, np.nan) for k in range(2, K_MAX + 1)} for x in xs}
           for t in thresholds}
    mbar = {t: {codes[x]: {k: np.full(copies, np.nan) for k in range(2, K_MAX + 1)} for x in xs}
            for t in thresholds}
    for t in thresholds:
        idx = G.SegmentIndex(tab, min_cm=t)
        for f in range(copies):
            g = np.flatnonzero(dp.family == f)
            pos = np.empty(len(ids), np.int64)
            pos[dp.role[g]] = g
            sib = [str(pos[role[s]]) for s in SIBS[:K_MAX]]
            for x in xs:
                gx = str(pos[role[x]])
                covs = [idx.coverage(gx, s) for s in sib]
                for k in range(2, K_MAX + 1):
                    p, m = MW.sibship_psi(covs[:k], genome_cm)
                    psi[t][codes[x]][k][f] = p
                    mbar[t][codes[x]][k][f] = m
    return psi, mbar, genome_cm


def fit(psi_train, psi_test):
    """Per k: on log(max(psi, PSI_FLOOR)) a location and scale fitted on train (mean and SD),
    and checks on test under the Student-t the term uses (`multiway.PSI_DF`): KS distance of
    the PITs, skewness, and the fraction beyond 3 and 4 scale units."""
    out = {}
    for k in sorted(psi_train):
        a = psi_train[k][np.isfinite(psi_train[k])]
        b = psi_test[k][np.isfinite(psi_test[k])]
        if a.size < 50:
            continue
        la, lb = MW.log_psi(a), MW.log_psi(b)
        mu, sd = float(la.mean()), float(la.std(ddof=1))
        pit = stats.t.cdf((lb - mu) / sd, MW.PSI_DF)
        ks = stats.kstest(pit, 'uniform').statistic if b.size else float('nan')
        z = np.abs(lb - mu) / sd
        out[str(k)] = {'log_mean': mu, 'log_sd': sd, 'mean': float(a.mean()),
                       'sd': float(a.std(ddof=1)), 'n': int(a.size),
                       'n_undefined': int((~np.isfinite(psi_train[k])).sum()),
                       'check': {'n_test': int(b.size), 'log_mean_test': float(lb.mean()),
                                 'log_sd_test': float(lb.std(ddof=1)),
                                 'skew_test': float(stats.skew(lb)), 'pit_ks': float(ks),
                                 'frac_abs_z_over_3': float(np.mean(z > 3)),
                                 'frac_abs_z_over_4': float(np.mean(z > 4))}}
    return out


def git(path):
    try:
        return subprocess.run(['git', '-C', path, 'describe', '--always', '--dirty'],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:      # noqa: BLE001
        return 'unknown'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--work', required=True, help='scratch directory')
    ap.add_argument('--out', default=os.path.join(ROOT, 'falconer', 'ped_impute', 'library_data'))
    ap.add_argument('--copies-train', type=int, default=3000)
    ap.add_argument('--copies-test', type=int, default=1000)
    ap.add_argument('--n-sites', type=int, default=200000)
    ap.add_argument('--min-cm', type=float, nargs='+', default=[0.0, 2.0, 3.0, 4.0])
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--explore', action='store_true', help='print the fits, write nothing')
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    import popstatgensim as psg
    from popstatgensim.cohort import relatedness as R
    sim_meta = {'popstatgensim_commit': git(os.path.dirname(os.path.dirname(psg.__file__))),
                'falconer_commit_simulation': git(ROOT)}
    ind, xs = design()
    codes = relative_types(ind, xs)
    log('relatives: %s' % json.dumps(codes))
    tr, mtr, genome_cm = collect(psg, R, ind, xs, codes, args.copies_train, args.min_cm,
                                 args.n_sites, args.seed)
    te, mte, _ = collect(psg, R, ind, xs, codes, args.copies_test, args.min_cm, args.n_sites,
                         args.seed + 500)
    for t in args.min_cm:
        entries = {}
        for x in xs:
            c = codes[x]
            if c in ('UN', 'CX'):
                continue
            entries[c] = fit(tr[t][c], te[t][c])
            entries[c]['_mbar_train'] = {str(k): float(np.nanmean(mtr[t][c][k]))
                                         for k in mtr[t][c]}
        for c, e in sorted(entries.items(), key=lambda kv: (T.get_type(kv[0]).degree
                                                           if kv[0] in T.TYPES else 9, kv[0])):
            log('t=%g %-8s %s' % (t, c, '  '.join(
                'k%s %.3f+-%.3f ks%.3f sk%.2f z3:%.4f' % (k, v['log_mean'], v['log_sd'], v['check']['pit_ks'],
                                         v['check']['skew_test'], v['check']['frac_abs_z_over_3'])
                for k, v in e.items() if not k.startswith('_'))))
        if args.explore:
            continue
        lib = {'name': 'multiway', 'statistic': 'sibship_psi', 'scale': 'log_psi',
               'psi_floor': MW.PSI_FLOOR, 'df': MW.PSI_DF, 'min_cm': t,
               'k_max': K_MAX, 'genome_cm': genome_cm,
               'types': {c: {k: v for k, v in e.items() if not k.startswith('_')}
                         for c, e in entries.items()},
               'mean_pairwise_fraction': {c: e['_mbar_train'] for c, e in entries.items()},
               'provenance': {
                   'generator': 'ped_impute/sim/make_multiway_library.py',
                   'falconer_commit': git(ROOT),
                   'popstatgensim_commit': sim_meta['popstatgensim_commit'],
                   'falconer_commit_simulation': sim_meta['falconer_commit_simulation'],
                   'created': datetime.date.today().isoformat(),
                   'map': 'popstatgensim GenomeMap.human_like: 22 autosomes, sex-averaged, Haldane',
                   'n_sites': args.n_sites, 'seed': args.seed,
                   'copies_train': args.copies_train, 'copies_test': args.copies_test,
                   'design': 'sibship of 7 with relatives of every degree-2 and degree-3 type '
                             'to the whole sibship (module notes)',
                   'kind': 'exact IBD segments', 'limitations': LIMITATIONS}}
        path = os.path.join(args.out, 'multiway_t%g.json' % t)
        with open(path, 'w') as f:
            json.dump(lib, f, indent=1)
        log('wrote %s' % path)


if __name__ == '__main__':
    main()
