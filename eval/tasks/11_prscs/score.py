#!/usr/bin/env python3
"""Task 11 (PRS-CS): compare a submission's posterior effect sizes with PRScs.py's (Track A) and
score the resulting polygenic score in held-out individuals against their true genetic values
(Track B)."""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'lib'))
sys.path.insert(0, HERE)
import evalcore as E  # noqa: E402
import design  # noqa: E402

a = E.args('11_prscs')
chrom = design.SETS[a.set]['chrom']
tdir = os.path.join(a.task_dir, 'truth', a.set)
tr = pd.read_csv(os.path.join(tdir, 'traits.tsv'), sep='\t').set_index('trait')
tg = np.load(os.path.join(tdir, 'target.npz'))
dos = tg['dos'].astype(np.float64)
dos -= dos.mean(axis=0)
pos = {s: j for j, s in enumerate(tg['snp'])}
A1, A2 = tg['a1'], tg['a2']
COLS = ['CHR', 'SNP', 'BP', 'A1', 'A2', 'EFF']


def read(d, trait):
    p = os.path.join(d, design.eff_file(trait, chrom))
    return pd.read_csv(p, sep='\t', header=None, names=COLS) if os.path.exists(p) else None


def weights(t):
    """effect of the .bim A1 allele for every SNP of the region (0 where the file has none)"""
    w = np.zeros(len(pos))
    for s, a1, e in zip(t.SNP.values, t.A1.values, t.EFF.values):
        j = pos.get(s)
        if j is None or not np.isfinite(e):
            continue
        w[j] = e if a1 == A1[j] else (-e if a1 == A2[j] else 0.0)
    return w


def cor(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float('nan')


calib_dirs = sorted(glob.glob(os.path.join(a.task_dir, 'calib', a.set, 'seed*')))
checks, per_trait = {}, {}
for ti, trait in enumerate(tg['traits']):
    trait = str(trait)
    ref, sub = read(a.reference, trait), read(a.submission, trait)
    if sub is None:
        checks[trait] = {'pass': False, 'error': 'missing ' + design.eff_file(trait, chrom)}
        continue
    ws = weights(sub)
    prs = dos @ ws
    g = tg['g'][:, ti]
    h2 = float(tr.loc[trait, 'h2_region'])
    r2g = cor(prs, g) ** 2
    per_trait[trait] = dict(r2_relative=r2g, r2=r2g * h2, h2=h2, snps=int(len(sub)),
                            cor_weights_true_effects=None)
    if ref is None:
        checks[trait] = {'pass': False, 'error': 'no reference output'}
        continue
    # --- Track A, level 1: the same chain (same seed, same random stream) ---
    res = E.compare_tables(ref, sub, 'SNP', rtol=1e-6, atol=1e-12)
    res['same_chain'] = bool(res['pass'])
    res['byte_identical'] = open(os.path.join(a.reference, design.eff_file(trait, chrom)), 'rb').read() == \
        open(os.path.join(a.submission, design.eff_file(trait, chrom)), 'rb').read()
    # --- Track A, level 2: statistically the same sampler (compared with independent chains of PRScs.py) ---
    chains = [weights(ref)] + [weights(t) for t in (read(d, trait) for d in calib_dirs) if t is not None]
    stat = None
    if len(chains) >= 3:
        P = [dos @ w for w in chains]
        K = len(P)
        pair_prs = [cor(P[i], P[j]) for i in range(K) for j in range(i)]
        pair_w = [cor(chains[i], chains[j]) for i in range(K) for j in range(i)]
        slope = lambda x, y: float(np.dot(x, y) / np.dot(y, y))  # noqa: E731
        loo = [abs(slope(P[i], np.mean([P[j] for j in range(K) if j != i], axis=0)) - 1.0) for i in range(K)]
        mean_all = np.mean(P, axis=0)
        stat = dict(reference_chains=K,
                    cor_prs=float(np.mean([cor(prs, p) for p in P])), cor_prs_required=float(2 * min(pair_prs) - max(pair_prs)),
                    cor_weights=float(np.mean([cor(ws, w) for w in chains])), cor_weights_required=float(2 * min(pair_w) - max(pair_w)),
                    slope_error=abs(slope(prs, mean_all) - 1.0), slope_error_allowed=2.0 * float(max(loo)))
        stat['pass'] = bool(stat['cor_prs'] >= stat['cor_prs_required'] and stat['cor_weights'] >= stat['cor_weights_required']
                            and stat['slope_error'] <= stat['slope_error_allowed'])
    res['statistical'] = stat
    res['pass'] = bool(res['same_chain'] or (stat is not None and stat['pass']))
    checks[trait] = res

acc = None
if per_trait:
    for v in per_trait.values():
        v.pop('cor_weights_true_effects')
    n_all = len(tg['traits'])
    acc = dict(headline=dict(r2_relative_mean=float(sum(v['r2_relative'] for v in per_trait.values()) / n_all),
                             r2_mean=float(sum(v['r2'] for v in per_trait.values()) / n_all)),
               traits=per_trait, held_out_individuals=int(dos.shape[0]),
               definition='r2_relative = squared correlation of the polygenic score with the true genetic value in the '
                          'held-out individuals (1 = best achievable); r2 = r2_relative x h2 of the region; a missing '
                          'trait counts as 0')
eq = E.merge_checks(checks)
eq['same_chain_all'] = all(v.get('same_chain', False) for v in checks.values())
E.finish(a, equivalence=eq, accuracy=acc, steps=None)
