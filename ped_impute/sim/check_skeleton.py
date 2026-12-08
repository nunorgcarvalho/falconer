"""Check of pedImpute's layer 2 (task B2) on simulated cohorts from popstatgensim.

Stage 1 simulates a population and samples it by each design (as `check_pairs.py`), runs the
layer-1 inference on the exact IBD segments, and caches the result (simulated data only).
Stage 2 fixes the near-certain links (`skeleton.build`) and compares the first-degree skeleton
with the truth from the pedigree.  Reported (JSON, aggregate only):

* the exact-skeleton rate: the fraction of sampled people whose sampled mother, sampled father
  and set of full siblings equal the truth, over everyone and over people with a sampled first
  degree relative (the latter is the informative one in a sparse cohort);
* precision and recall of the fixed parent-offspring and full-sibling links;
* the numbers of conflicts (by reason), uncertain pairs, components and blocks, block sizes;
* the layer-1 first-degree pairs that are not fixed, by why not.

Needs popstatgensim on PYTHONPATH (the integration checkout).  Usage:

    python ped_impute/sim/check_skeleton.py --out DIR [--n 100000] [--generations 6]
        [--fraction 0.05] [--min-cm 3] [--seed 1] [--designs sparse_window sparse_all_ages]
        [--eps-fix 1e-4]
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from falconer.ped_impute import pairs as Pa          # noqa: E402
from falconer.ped_impute import skeleton as Sk       # noqa: E402


def stage1(args, design):
    """Simulate, sample and run layer 1; returns the cache dict."""
    import check_pairs as CP
    from popstatgensim.cohort import SamplingDesign, sample_cohort
    pop, info = CP.simulate(args)
    sc = sample_cohort(pop, SamplingDesign.preset(design, fraction=args.fraction),
                       seed=args.seed + 2)
    idx = np.asarray(sc.cohort.idx)
    inp, truth = CP.cohort_input(pop, idx, args.min_cm, seed=args.seed + 3)
    t0 = time.time()
    res = Pa.infer_pairs(inp, min_kinship=None, n_iter=args.n_iter)
    ind = pop.individuals
    return {'inp': inp, 'res': res, 'idx': idx, 'mother': np.asarray(ind.mother)[idx],
            'father': np.asarray(ind.father)[idx], 'seconds_infer': time.time() - t0,
            'info': info}


def true_skeleton(idx, mother, father):
    """Truth over the sampled rows: sampled mother row, father row (-1 if not sampled), and a
    full-sibship label (-1 for none) among the sampled."""
    pos = {int(g): q for q, g in enumerate(idx.tolist())}
    mrow = np.array([pos.get(int(m), -1) if m >= 0 else -1 for m in mother])
    frow = np.array([pos.get(int(f), -1) if f >= 0 else -1 for f in father])
    key = {}
    fam = np.full(idx.size, -1)
    has = (mother >= 0) & (father >= 0)
    grp = {}
    for q in np.flatnonzero(has):
        grp.setdefault((int(mother[q]), int(father[q])), []).append(q)
    for k, (kk, v) in enumerate(sorted(grp.items())):
        if len(v) >= 2:
            fam[v] = k
    return mrow, frow, fam


def sets_of(fam):
    out = {}
    for q, f in enumerate(fam.tolist()):
        if f >= 0:
            out.setdefault(f, []).append(q)
    return {f: frozenset(v) for f, v in out.items()}


def evaluate(L2, mrow, frow, fam):
    n = mrow.size
    sk = L2.skeleton
    # sex-unknown parents are labeled arbitrarily: compare the pair of parents as a set
    mine = np.sort(np.stack([sk['mother_row'], sk['father_row']], axis=1), axis=1)
    true = np.sort(np.stack([mrow, frow], axis=1), axis=1)
    par_ok = (mine == true).all(axis=1)
    A, B = sets_of(sk['family']), sets_of(fam)
    fam_ok = np.array([(A.get(sk['family'][q]) == B.get(fam[q])) if (sk['family'][q] >= 0 or
                       fam[q] >= 0) else True for q in range(n)])
    exact = par_ok & fam_ok
    # people with a sampled first-degree relative
    child_of = np.zeros(n, bool)
    first = (mrow >= 0) | (frow >= 0) | (fam >= 0)
    for r in (mrow, frow):
        first[r[r >= 0]] = True
    out = {'n': int(n), 'exact_all': float(exact.mean()),
           'exact_with_first_degree_relative': float(exact[first].mean()),
           'n_with_first_degree_relative': int(first.sum()),
           'n_wrong': int((~exact).sum()), 'n_wrong_parent': int((~par_ok).sum()),
           'n_wrong_family': int((~fam_ok).sum())}
    # links
    def pairset_po(m, f):
        s = set()
        for r in (m, f):
            for c in np.flatnonzero(r >= 0):
                s.add((int(c), int(r[c])))
        return s
    tp = pairset_po(mrow, frow)
    mp = pairset_po(sk['mother_row'], sk['father_row'])
    out['po'] = {'true': len(tp), 'fixed': len(mp), 'correct': len(tp & mp)}
    def pairset_fs(f):
        s = set()
        for v in sets_of(f).values():
            v = sorted(v)
            s |= {(a, b) for i, a in enumerate(v) for b in v[i + 1:]}
        return s
    tf, mf = pairset_fs(fam), pairset_fs(sk['family'])
    out['fs'] = {'true': len(tf), 'fixed': len(mf), 'correct': len(tf & mf)}
    out['layer2'] = L2.summary()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=100000)
    ap.add_argument('--generations', type=int, default=6)
    ap.add_argument('--fraction', type=float, default=0.05)
    ap.add_argument('--min-cm', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n-iter', type=int, default=40)
    ap.add_argument('--eps-fix', type=float, default=1e-4)
    ap.add_argument('--designs', nargs='+', default=['sparse_window', 'sparse_all_ages'])
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    report = {'args': vars(args), 'designs': {}}
    for d in args.designs:
        cache = os.path.join(args.out, 'cache_%s.pkl' % d)
        if os.path.exists(cache):
            with open(cache, 'rb') as f:
                c = pickle.load(f)
        else:
            c = stage1(args, d)
            with open(cache, 'wb') as f:
                pickle.dump(c, f)
        t0 = time.time()
        L2 = Sk.build(c['res'], c['inp'].individuals, eps_fix=args.eps_fix)
        t1 = time.time()
        mrow, frow, fam = true_skeleton(c['idx'], c['mother'], c['father'])
        ev = evaluate(L2, mrow, frow, fam)
        ev['seconds_layer2'] = t1 - t0
        report['designs'][d] = ev
        print(d, json.dumps(ev), flush=True)
    with open(os.path.join(args.out, 'report_%s.json' % args.eps_fix), 'w') as f:
        json.dump(report, f, indent=1, default=float)


if __name__ == '__main__':
    main()
