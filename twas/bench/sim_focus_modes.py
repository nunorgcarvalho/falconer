#!/usr/bin/env python3
"""Gene-level fine-mapping under the FOCUS model with known truth, on real gene-gene
correlation structure: the FOCUS enumeration against SuSiE over genes (--finemap susie).

A normal `fasttwas focus` run is made on real data and the predicted-expression correlation
matrix R of every fine-mapped region is captured.  For each region and replicate, every
gene is made causal with probability prior_prob (the run's prior), causal effects are drawn
as lambda ~ N(0, --ncp), and TWAS z-scores as z ~ N(R lambda, R).  Both methods are then
given z, R and prior_prob.

usage: sim_focus_modes.py [--reps 200] [--ncp 30] [--seed 1] [--prior-mult 1] -- <fasttwas focus arguments>
       (--prior-mult multiplies the causal probability used to simulate AND to fit)
"""
import argparse
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import fasttwas  # noqa: E402,F401
from fasttwas import cli_extra, focus  # noqa: E402

argv = sys.argv[1:]
cut = argv.index('--')
ap = argparse.ArgumentParser()
ap.add_argument('--reps', type=int, default=200)
ap.add_argument('--ncp', type=float, default=30.0)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--prior-mult', type=float, default=1.0)
a = ap.parse_args(argv[:cut])

main = argparse.ArgumentParser()
cli_extra.add_parsers(main.add_subparsers(dest='cmd'))
captured = []
orig = focus.compute_pips


def capture(zs, wcors, pcs, prior_prob, max_genes):
    captured.append((np.array(wcors[0]), float(prior_prob)))
    return orig(zs, wcors, pcs, prior_prob, max_genes)


focus.compute_pips = capture
with tempfile.TemporaryDirectory() as d:
    opt = main.parse_args(['focus'] + argv[cut + 1:] + ['-o', os.path.join(d, 'x'), '-q'])
    focus.run(opt)
focus.compute_pips = orig
regions = [(R, p) for R, p in captured if len(R) >= 2]
print('%d regions captured (%d with >= 2 gene models; genes per region: median %d, max %d)' % (
    len(captured), len(regions), np.median([len(R) for R, _ in regions]), max(len(R) for R, _ in regions)))

METHODS = {
    'enumeration (FOCUS, max 3 genes)': lambda z, R, pc, pp: focus.compute_pips([z], [R], [pc], pp, 3)[0][0],
    'susie, prior per gene, variance estimated': lambda z, R, pc, pp: focus.susie_pips(z, R, pp)[0],
    'susie, prior per effect, variance estimated': lambda z, R, pc, pp: focus.susie_pips(z, R, pp, prior='effect')[0],
    'susie, prior per gene, variance = total chi-square': lambda z, R, pc, pp: focus.susie_pips(z, R, pp, prior_variance=max(pc, 1.0))[0],
    'susie, prior per gene, variance = 50': lambda z, R, pc, pp: focus.susie_pips(z, R, pp, prior_variance=50.0)[0],
}
rng = np.random.RandomState(a.seed)
pips = {k: [] for k in METHODS}
secs = {k: 0.0 for k in METHODS}
truth = []
for R, pp in regions:
    pp = min(pp * a.prior_mult, 0.5)
    m = len(R)
    Rs = (R + R.T) / 2
    w, U = np.linalg.eigh(Rs)
    half = U * np.sqrt(np.maximum(w, 0))
    for _ in range(a.reps):
        c = rng.rand(m) < pp
        lam = np.where(c, rng.randn(m) * np.sqrt(a.ncp), 0.0)
        z = Rs.dot(lam) + half.dot(rng.randn(m))
        pc = float(z.dot(np.linalg.lstsq(Rs, z, rcond=None)[0]))
        truth.append(c)
        for k, f in METHODS.items():
            t0 = time.perf_counter()
            pips[k].append(f(z, Rs, pc, pp))
            secs[k] += time.perf_counter() - t0
truth = np.concatenate(truth)
bins = [0, 0.01, 0.1, 0.5, 0.9, 1.0000001]
print('\n%d simulated regions, %d gene models, %d causal; effect variance %.0f on the z scale; prior x %g\n' % (
    len(regions) * a.reps, len(truth), truth.sum(), a.ncp, a.prior_mult))
print('| method | sum of PIPs / causal genes | causal with PIP > 0.5 | causal with PIP > 0.9 | non-causal with PIP > 0.5 '
      '| non-causal with PIP > 0.9 | fraction causal among PIP > 0.9 | fraction causal by PIP bin: <0.01, 0.01-0.1, 0.1-0.5, 0.5-0.9, >0.9 (mean PIP in bin) | seconds |')
print('|---' * 9 + '|')
for k in METHODS:
    p = np.concatenate(pips[k])
    cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (p >= lo) & (p < hi)
        cal.append('%.3f (%.3f)' % (truth[s].mean(), p[s].mean()) if s.any() else 'NA')
    hi9 = p > 0.9
    print('| %s | %.2f | %d | %d | %d | %d | %.3f | %s | %.1f |' % (
        k, p.sum() / truth.sum(), (truth & (p > 0.5)).sum(), (truth & hi9).sum(), (~truth & (p > 0.5)).sum(),
        (~truth & hi9).sum(), truth[hi9].mean() if hi9.any() else float('nan'), ', '.join(cal), secs[k]))
