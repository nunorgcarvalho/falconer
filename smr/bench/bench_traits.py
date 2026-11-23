#!/usr/bin/env python3
"""Cost of `falconer smr` as the number of traits grows, on synthetic data (no external
files, no published binary): one call with T traits against T calls with one trait.

usage: python3 smr/bench/bench_traits.py [--probes 400] [--snps-per-probe 300] [--traits 1 4 16] [--threads 1]

A panel of independent LD blocks (one probe per block), one cis-eQTL per probe, GWAS that
all report the same SNPs.  The recorded comparison with the published program on real
genotypes is the evaluation task eval/tasks/13_smr.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'smr', 'tests'))
from falconer import smr as S  # noqa: E402
import selfcheck as sc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--probes', type=int, default=400)
ap.add_argument('--snps-per-probe', type=int, default=300)
ap.add_argument('--traits', type=int, nargs='+', default=[1, 4, 16])
ap.add_argument('--threads', type=int, default=1)
a = ap.parse_args()
rng = np.random.RandomState(3)
blk, P, n = a.snps_per_probe, a.probes, 400
m = blk * P
G = sc.genotypes(rng, n, m, rng.uniform(-0.9, 0.9, m), block=blk)
ok = G.std(0) > 0
X = (G - G.mean(0)) / np.where(ok, G.std(0), 1.0)
f = G.mean(0) / 2
sdg = np.sqrt(np.maximum(2 * f * (1 - f), 1e-12))
bp = 1000000 + 300 * np.arange(m)
a1, a2 = np.array(['A'] * m, dtype=object), np.array(['G'] * m, dtype=object)
cmd = [sys.executable, os.path.join(ROOT, 'smr', 'smr.py')]
with tempfile.TemporaryDirectory() as d:
    sc.write_bed(os.path.join(d, 'ref'), G, bp, a1, a2, np.zeros(G.shape, dtype=bool))
    entries = []
    for k in range(P):
        idx = np.flatnonzero(ok[k * blk:(k + 1) * blk]) + k * blk
        j = idx[len(idx) // 2]
        z = np.sqrt(1000.0) * 0.4 * (X[:, idx].T @ X[:, j]) / n + X[:, idx].T @ rng.randn(n) / np.sqrt(n)
        se = 1 / (sdg[idx] * np.sqrt(1000.0 + z * z))
        entries.append((idx, z * se, se))
    esi = pd.DataFrame({'chr': 7, 'SNP': ['rs%d' % (j + 1) for j in range(m)], 'bp': bp, 'A1': a1, 'A2': a2})
    epi = pd.DataFrame({'chr': 7, 'probe': ['p%d' % k for k in range(P)], 'bp': bp[blk // 2::blk][:P], 'gene': ['g%d' % k for k in range(P)]})
    S.write_besd(os.path.join(d, 'eq'), esi, epi, entries)
    files = []
    for t in range(max(a.traits)):
        z = X.T @ rng.randn(n) / np.sqrt(n)
        se = 1 / (sdg * np.sqrt(50000.0 + z * z))
        pd.DataFrame({'SNP': esi.SNP, 'A1': a1, 'A2': a2, 'freq': f, 'b': z * se, 'se': se, 'p': S.pchisq1(z * z), 'n': 50000})[ok].to_csv(
            os.path.join(d, 't%d.ma' % t), sep='\t', index=False, float_format='%.8g')
        files.append(os.path.join(d, 't%d.ma' % t))
    base = ['--beqtl-summary', os.path.join(d, 'eq'), '--bfile', os.path.join(d, 'ref'), '--threads', str(a.threads)]
    print('%d probes, %d SNPs, %d panel individuals, %d thread(s)' % (P, m, n, a.threads))
    print('traits  one call (s)  separate calls (s)  ratio')
    for T in a.traits:
        t0 = time.time()
        subprocess.run(cmd + base + ['--sumstats'] + files[:T] + ['--out', os.path.join(d, 'all')], check=True, stdout=subprocess.DEVNULL)
        one = time.time() - t0
        t0 = time.time()
        for fl in files[:T]:
            subprocess.run(cmd + base + ['--sumstats', fl, '--out', os.path.join(d, 'sep')], check=True, stdout=subprocess.DEVNULL)
        sep = time.time() - t0
        print('%6d  %12.1f  %18.1f  %5.1f' % (T, one, sep, sep / one))
