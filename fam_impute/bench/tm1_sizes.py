#!/usr/bin/env python3
r"""Sizes of `transmission`'s stage B by degree cap (TM-1; design section 4.5, decision 4 and
D-0079): the number of tracked states $B$ and of compatible state vectors per couple window,
on popstatgensim populations of the fam_impute benches.

Per population (`vs_popstatgensim.simulate`, the true pedigree `inp.fam`) and per couple with a
latent member and a genotyped child (a random subset), per degree cap $d$ (counted from the
children, `transmission.couple_window`):
  * $B$ of the window under three presets of the label evidence (design 3.3): unphased (no
    label states), phased (a label state per genotyped non-founder), and parent of origin known
    (the phased compile with every label state fixed: $B$ counts the free bits);
  * the compatible-set size at a position: the window's state is drawn from its stationary law
    (uniform over the tracked states), the pairwise IBD summary of the genotyped people is
    computed (`pairs`, what segments give), and the compatible set of that summary is
    enumerated up to `--cap` states and `--max-steps` search steps (a set stopped by either
    limit is counted as over it; the share stopped by the step limit is reported too).  The mean over
    draws estimates the expected size at a random position; the max is over draws and couples.
Every couple is compiled through one `ShapeCache` per preset, so the number of distinct shapes
is reported too.  Simulated data only; aggregates only.

Usage (popstatgensim through PSGS_SRC, its src/ directory):

    python3 fam_impute/bench/tm1_sizes.py --pops rm,dense,bn05_sparse --size small \
        --degrees 2,3,4 --couples 300 --draws 10 --cap 20000 --out sizes.json
    python3 fam_impute/bench/tm1_sizes.py --report sizes.json
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
_spec = importlib.util.spec_from_file_location(
    'fam_impute_bench', os.path.join(ROOT, 'fam_impute', 'bench', 'vs_popstatgensim.py'))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

from falconer.fam_impute import transmission as T  # noqa: E402

PRESETS = ('unphased', 'phased', 'origin')


def window_sizes(fam, couple, d, caches, rng, draws, cap, max_steps=None):
    """Per preset: dict(B, nodes, genotyped, sizes (draws,), over (draws,) bool, steps (draws,)
    bool: stopped by the step limit, seconds)."""
    w = T.couple_window(fam, couple, d)
    if w is None:
        return None
    out = {}
    for preset in PRESETS:
        lab = w['genotyped'] if preset != 'unphased' else None
        cp, _ = caches[preset != 'unphased'].get(w['mother'], w['father'], genotyped=w['genotyped'],
                                                 labeled=lab, sex=w['sex'], targets=w['targets'])
        lbits = sorted(cp.label_bit.values())
        sizes, over, steps = [], [], []
        t0 = time.time()
        for _ in range(draws):
            s = int(sum(int(b) << j for j, b in enumerate(rng.integers(0, 2, cp.B))))
            fixed = {b: (s >> b) & 1 for b in lbits} if preset == 'origin' else None
            cs = cp.compatible(cp.pairs(s), cap=cap, fixed=fixed, max_steps=max_steps)
            sizes.append(len(cs))
            over.append(not cs.complete)
            steps.append(cs.stopped == 'steps')
        out[preset] = dict(B=cp.B - (len(lbits) if preset == 'origin' else 0),
                           nodes=cp.n, genotyped=int(cp.observed.size), sizes=sizes, over=over, steps=steps,
                           seconds=time.time() - t0)
    return out


def run_pop(pop, size, seed, degrees, n_couples, draws, cap, log, budget=None, max_steps=None):
    t0 = time.time()
    sim = bench.simulate(pop, size, seed)
    prof = sim['profiles']
    log(bench.profile_summary(prof))
    fam = sim['inp'].fam
    cps = fam.couples()
    gen = fam.genotyped
    ok = []
    for c in range(cps.n):
        kids = cps.children_of(c)
        if gen[kids].any() and not (gen[cps.mother[c]] and gen[cps.father[c]]):
            ok.append(c)
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(ok, min(n_couples, len(ok)), replace=False)) if ok else []
    log('%s: %s, %d couples with a latent parent and a genotyped child, %d sampled (%.0f s)'
        % (pop, fam, len(ok), len(pick), time.time() - t0))
    res = {}
    for d in degrees:
        caches = (T.ShapeCache(), T.ShapeCache())
        rows = []
        t1 = time.time()
        stopped = False
        for c in pick.tolist():
            if budget is not None and time.time() - t1 > budget:
                stopped = True                   # the couples left are not visited
                break
            r = window_sizes(fam, c, d, caches, rng, draws, cap, max_steps)
            if r is not None:
                rows.append(r)
        res[d] = dict(rows=rows, shapes=[len(caches[0]), len(caches[1])],
                      seconds=time.time() - t1, stopped_at_budget=stopped)
        log('  degree %d: %d windows, %d/%d shapes, %.0f s' % (d, len(rows), len(caches[0]),
                                                               len(caches[1]), time.time() - t1))
    return dict(pop=pop, size=size, seed=seed, n_candidates=len(ok), degrees=res)


def summarize(runs, cap):
    """Rows of the table: per population, degree and preset."""
    out = []
    for run in runs:
        for d, r in sorted(run['degrees'].items(), key=lambda x: int(x[0])):
            for preset in PRESETS:
                rows = [x[preset] for x in r['rows']]
                if not rows:
                    continue
                B = np.array([x['B'] for x in rows])
                g = np.array([x['genotyped'] for x in rows])
                per = np.array([np.mean(x['sizes']) for x in rows])          # per couple mean
                allsz = np.concatenate([x['sizes'] for x in rows])
                over = np.array([any(x['over']) for x in rows])
                stp = np.array([any(x.get('steps', ())) for x in rows])
                out.append(dict(pop=run['pop'], degree=int(d), preset=preset, couples=len(rows),
                                genotyped_mean=float(g.mean()),
                                B_mean=float(B.mean()), B_median=float(np.median(B)),
                                B_p90=float(np.percentile(B, 90)), B_max=int(B.max()),
                                C_mean=float(allsz.mean()), C_median=float(np.median(per)),
                                C_p90=float(np.percentile(per, 90)), C_p99=float(np.percentile(per, 99)),
                                C_max=int(allsz.max()),
                                over_cap=float(over.mean()), over_steps=float(stp.mean()), cap=cap,
                                seconds_per_window=float(np.mean([x['seconds'] for x in rows])),
                                profiles=prof))
    return out


def report(paths):
    runs, cap = [], None
    for path in paths.split(','):
        with open(path) as f:
            J = json.load(f)
        runs += J['runs']
        cap = J['cap']
    rows = summarize(runs, cap)
    J = dict(cap=cap)
    hdr = ('| population | cap | preset | couples | genotyped in window, mean | B mean (median, p90, max) '
           '| compatible, mean (couple median, p90, p99; max) | share of couples over %d '
           '(by the step limit) |' % J['cap'])
    print(hdr)
    print('|' + '---|' * 8)
    for r in rows:
        print('| %s | %d | %s | %d | %.1f | %.1f (%g, %g, %d) | %.1f (%.1f, %.1f, %.1f; %d) | %.1f%% (%.1f%%) |'
              % (r['pop'], r['degree'], r['preset'], r['couples'], r['genotyped_mean'],
                 r['B_mean'], r['B_median'], r['B_p90'], r['B_max'], r['C_mean'], r['C_median'],
                 r['C_p90'], r['C_p99'], r['C_max'], 100 * r['over_cap'], 100 * r['over_steps']))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pops', default='rm,dense,bn05_sparse')
    ap.add_argument('--size', default='small')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--degrees', default='2,3,4')
    ap.add_argument('--couples', type=int, default=300)
    ap.add_argument('--draws', type=int, default=10)
    ap.add_argument('--cap', type=int, default=20000)
    ap.add_argument('--budget', type=float, default=None,
                    help='seconds per degree; couples beyond it are not visited')
    ap.add_argument('--max-steps', type=int, default=None,
                    help='search steps per enumeration (CompiledPedigree.compatible)')
    ap.add_argument('--out')
    ap.add_argument('--report', help='comma-separated JSON outputs to tabulate')
    a = ap.parse_args(argv)
    if a.report:
        report(a.report)
        return
    bench._psgs()

    def log(*x):
        print(*x, flush=True)
    runs = []
    for pop in a.pops.split(','):
        runs.append(run_pop(pop, a.size, a.seed, [int(x) for x in a.degrees.split(',')],
                            a.couples, a.draws, a.cap, log, a.budget, a.max_steps))
        if a.out:
            with open(a.out, 'w') as f:
                json.dump(dict(cap=a.cap, max_steps=a.max_steps, draws=a.draws, runs=runs), f)
    for r in summarize(runs, a.cap):
        log(json.dumps(r))


if __name__ == '__main__':
    main()
