#!/usr/bin/env python3
"""Build the gene-level fine-mapping inputs of task 07 (run once, by setup/stage_twas.sh).

A normal `fasttwas focus` run is made on real data (prostate-cancer GWAS x CMC brain panel,
22 chromosomes) and the correlation matrix R of the predicted expression of the gene models
of every fine-mapped region is captured, with the prior probability the run used.  For each
region and replicate, causal genes and TWAS z-scores are then drawn under the FOCUS model:

    c_g ~ Bernoulli(p_true),   lambda_g ~ N(0, V) if c_g else 0,   z ~ N(R lambda, R)

Scenario "model":  p_true = the stated prior, V = 30   (the model FOCUS assumes)
Scenario "dense":  p_true = 3 x the stated prior, V = 60   (more causal genes than the tool
                   is told, larger effects; test set only)

Written:
    OUT_DATA/genelevel.<set>.npz     region (id), n_genes, offset, z, R (flattened, concatenated),
                                     prior_prob (stated, per region), max_genes
    OUT_TRUTH/<set>/genelevel.truth.tsv.gz   region gene causal lambda scenario block chrom

usage: make_genelevel.py --suite SUITE --out-data DIR --out-truth DIR [--reps-dev N] [--reps-test N]
                         -- <fasttwas focus arguments of the capture run>
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import pandas as pd

argv = sys.argv[1:]
cut = argv.index('--')
ap = argparse.ArgumentParser()
ap.add_argument('--suite', required=True)
ap.add_argument('--out-data', required=True)
ap.add_argument('--out-truth', required=True)
ap.add_argument('--reps-dev', type=int, default=400)
ap.add_argument('--reps-test', type=int, default=100)
ap.add_argument('--reps-multi', type=int, default=200)
ap.add_argument('--sets', default='dev,test')
a = ap.parse_args(argv[:cut])
sys.path.insert(0, os.path.join(a.suite, 'twas'))
import fasttwas  # noqa: E402,F401
from fasttwas import cli_extra, focus  # noqa: E402

DEV_CHR = {12, 13, 14, 15, 16, 17, 18, 22}          # test: 1-11, 19, 20, 21
SETS = {'dev': dict(seed=7101, scen=[('model', 1.0, 30.0, a.reps_dev)]),
        'test': dict(seed=7202, scen=[('model', 1.0, 30.0, a.reps_test), ('dense', 3.0, 60.0, a.reps_test)]),
        'multi': dict(seed=7303, scen=[('model', 1.0, 30.0, a.reps_multi)])}       # all regions, larger problem set
SETS = {k: v for k, v in SETS.items() if k in a.sets.split(',')}

main = argparse.ArgumentParser()
cli_extra.add_parsers(main.add_subparsers(dest='cmd'))
captured = []
cur = {}
orig_pips, orig_fm = focus.compute_pips, focus.fine_map


def fm(gws, refs, wts, chrom, start, stop, grows, block, opt, prior_prob):
    cur['block'], cur['chrom'] = block, int(chrom)
    return orig_fm(gws, refs, wts, chrom, start, stop, grows, block, opt, prior_prob)


def cap(zs, wcors, pcs, prior_prob, max_genes):
    captured.append((cur['chrom'], cur['block'], np.array(wcors[0]), float(prior_prob)))
    return orig_pips(zs, wcors, pcs, prior_prob, max_genes)


focus.compute_pips, focus.fine_map = cap, fm
with tempfile.TemporaryDirectory(dir=a.out_data) as d:
    focus.run(main.parse_args(['focus'] + argv[cut + 1:] + ['-o', os.path.join(d, 'x'), '-q']))
focus.compute_pips, focus.fine_map = orig_pips, orig_fm
regions = [r for r in captured if len(r[2]) >= 2]
print('%d regions captured, %d with >= 2 gene models' % (len(captured), len(regions)))

for name, cfg in SETS.items():
    rng = np.random.RandomState(cfg['seed'])
    use = regions if name == 'multi' else [r for r in regions if (r[0] in DEV_CHR) == (name == 'dev')]
    jobs = []
    for scen, mult, var, reps in cfg['scen']:
        for chrom, block, R, pp in use:
            Rs = (R + R.T) / 2
            w, U = np.linalg.eigh(Rs)
            half = U * np.sqrt(np.maximum(w, 0))
            m = len(Rs)
            for _ in range(reps):
                c = rng.rand(m) < min(pp * mult, 0.5)
                lam = np.where(c, rng.randn(m) * np.sqrt(var), 0.0)
                z = Rs.dot(lam) + half.dot(rng.randn(m))
                jobs.append((scen, chrom, block, Rs, pp, c, lam, z))
    order = rng.permutation(len(jobs))             # scenarios and regions are interleaved
    ids, ng, zz, RR, pps, truth = [], [], [], [], [], []
    for k, j in enumerate(order):
        scen, chrom, block, Rs, pp, c, lam, z = jobs[j]
        rid = 'r%06d' % (k + 1)
        ids.append(rid); ng.append(len(z)); zz.append(z); RR.append(Rs.ravel()); pps.append(pp)
        truth.append(pd.DataFrame({'region': rid, 'gene': np.arange(len(z)), 'causal': c.astype(int), 'lambda': lam,
                                   'scenario': scen, 'block': block, 'chrom': chrom}))
    ng = np.array(ng)
    np.savez_compressed(os.path.join(a.out_data, 'genelevel.%s.npz' % name), region=np.array(ids), n_genes=ng,
                        offset=np.concatenate([[0], np.cumsum(ng)[:-1]]), z=np.concatenate(zz), R=np.concatenate(RR),
                        prior_prob=np.array(pps), max_genes=3)
    os.makedirs(os.path.join(a.out_truth, name), exist_ok=True)
    t = pd.concat(truth)
    t.to_csv(os.path.join(a.out_truth, name, 'genelevel.truth.tsv.gz'), sep='\t', index=False)
    print('%s: %d source regions, %d simulated regions, %d gene models, %d causal (%s)' % (
        name, len(use), len(ids), len(t), t.causal.sum(), dict(t.groupby('scenario').causal.sum())))
