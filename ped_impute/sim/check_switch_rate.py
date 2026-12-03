"""Check of pedImpute's automatic switch-rate estimate (`multiway.resolve_switch_rate`) on a
prepared simulated cohort (`check_multiway.py prepare` cache).

For each true rate, switch errors are added to the cohort's segments
(`segments.randomize_phase`) and the rate is estimated from the parent-offspring pairs the cohort's statistics
find, from random subsets of `--n-pairs` of them, `--reps` times: bias and spread of the
estimate.  Also with the true parent-offspring pairs of the simulation, to separate the
estimator from the pair calling.

    PYTHONPATH=<popstatgensim>/src python ped_impute/sim/check_switch_rate.py \\
        --cache DIR/cache.pkl --out result.json [--rates 0 0.002 0.005 0.01] [--reps 20]
"""
import argparse
import json
import pickle

import numpy as np

from falconer.ped_impute import multiway as MW
from falconer.ped_impute import segments as G


def true_po_pairs(c):
    iid = np.asarray(c['inp'].individuals['iid']).astype(str)
    glob = np.asarray(c['glob'])
    where = {int(g): k for k, g in enumerate(glob)}
    out = []
    for k, g in enumerate(glob):
        for par in (c['mother'][g], c['father'][g]):
            j = where.get(int(par)) if par >= 0 else None
            if j is not None:
                out.append((str(iid[k]), str(iid[j])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rates', type=float, nargs='+', default=[0.0, 0.002, 0.005, 0.01])
    ap.add_argument('--reps', type=int, default=40)
    ap.add_argument('--n-pairs', type=int, nargs='+', default=[2, 5, 10, 20, 40, 80])
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    with open(a.cache, 'rb') as f:
        c = pickle.load(f)
    seg0 = c['inp'].segments
    min_cm = c['args']['min_cm']
    l1 = MW.parent_offspring_pairs(c['res'])      # the pairs `resolve_switch_rate` uses
    tr = true_po_pairs(c)
    have = set(map(frozenset, tr))
    l1 = [p for p in l1]
    print('called PO pairs %d, true PO pairs among recruited %d, called pairs that are true: %d'
          % (len(l1), len(tr), sum(frozenset(p) in have for p in l1)), flush=True)
    ids = {x for p in l1 + tr for x in p}
    keep = np.array([(i in ids) and (j in ids) for i, j in zip(seg0['id1'], seg0['id2'])])
    seg = {k: np.asarray(v)[keep] for k, v in seg0.items()}
    out = {'n_called': len(l1), 'n_true': len(tr), 'n_called_true': sum(
        frozenset(p) in have for p in l1), 'cells': []}
    rng = np.random.default_rng(a.seed)
    for rate in a.rates:
        s = G.randomize_phase(seg, seed=a.seed + 7, switch_per_cm=rate, chrom_cm=c['chrom_cm'],
                              min_cm=min_cm)
        idx = G.SegmentIndex(s)
        for name, pool in (('called', l1), ('true', tr)):
            pool = [p for p in pool if idx.pair(*p).n]
            for n in a.n_pairs:
                if n > len(pool):
                    continue
                est, chs = [], []
                for _ in range(a.reps):
                    sub = [pool[k] for k in rng.choice(len(pool), n, replace=False)]
                    r, ch, sp = MW.estimate_switch_rate(idx, sub, min_cm=0.0, orient=True)
                    m = min(float(idx.pair(*p).length_cm.min()) for p in sub)
                    est.append(r * np.exp(2 * r * m))      # as `resolve_switch_rate`
                    chs.append(ch)
                est = np.array(est)
                cell = {'rate': rate, 'pairs': name, 'n': n, 'mean': float(est.mean()),
                        'bias': float(est.mean() - rate), 'sd': float(est.std(ddof=1)),
                        'min': float(est.min()), 'max': float(est.max()),
                        'mean_changes': float(np.mean(chs))}
                out['cells'].append(cell)
                print('%-6s rate %.3f n=%3d  mean %.4f bias %+.4f sd %.4f  (changes %.0f)' % (
                    name, rate, n, cell['mean'], cell['bias'], cell['sd'], cell['mean_changes']),
                    flush=True)
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
