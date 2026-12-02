"""Check of pedImpute's outputs (task B4) on simulated cohorts from popstatgensim.

Starts from the cached layer-1 results of `check_skeleton.py` (simulated data only), builds
layer 2, searches every block (layer 3, in parallel over blocks), assembles the
`PedImputeResult` (`outputs.assemble`) and reports, aggregate only:

* the size of the tables, the time of `assemble`, blocks that are approximate or unsearched;
* the joint matrix of design section 7.2 over every block (`outputs.check_joint_psd`): the
  number of blocks, the smallest eigenvalue, the number of blocks that are not positive
  semidefinite (expected 0), also for the skeleton-only hand-over;
* the end-to-end path: `for_fam_impute()` -> `FamilyGraph.from_structure` -> `fi.plan` and
  `fi.impute` with glaive (the count of covered targets, and the repairs of the Schur check,
  expected none) and with the pedigree-set mixture;
* with --truth: the population is simulated again from the same seed (checked against the
  cache), and the expected kinship $\\bar\\phi$ is compared with the true pedigree kinship
  $\\phi$ of the sampled people: over the pairs with true $\\phi \\ge 1/32$ (degrees one to
  three), the fraction with nonzero $\\bar\\phi$, the root mean squared error and the bias, for
  layer 3 and for the skeleton alone (layer 2); and the same for every pair the table lists.

Needs popstatgensim on PYTHONPATH (the integration checkout) for --truth.  Usage:

    python ped_impute/sim/check_outputs.py --cache DIR --out DIR [--designs ...] [--seed 1]
        [--procs 4] [--time-limit 60] [--truth] [--n 100000] [--generations 6]
        [--fraction 0.05]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from falconer import fam_impute as fi                  # noqa: E402
from falconer.ped_impute import outputs as O           # noqa: E402
from falconer.ped_impute import search as Se           # noqa: E402
from falconer.ped_impute import skeleton as Sk         # noqa: E402
from falconer.ped_impute import slots as Sl            # noqa: E402

_G = {}


def _run_block(b):
    L2, res, rows, kw = _G['L2'], _G['res'], _G['rows'], _G['kw']
    return Se.search_block(L2, res, b, rows=rows.get(b, []), **kw)


def search_parallel(L2, res, procs, kw):
    rows = Se._block_rows(L2, res)
    blocks = [b.block for b in L2.blocks if b.uncertain.size or rows.get(b.block)]
    blocks.sort(key=lambda b: -L2.blocks[b].reps.size * max(L2.blocks[b].uncertain.size, 1))
    _G.update(L2=L2, res=res, rows=rows, kw=kw)
    with mp.get_context('fork').Pool(procs) as pool:
        brs = pool.map(_run_block, blocks, chunksize=1)
    post = res.post.copy()
    searched = np.zeros(post.shape[0], dtype=bool)
    out = {}
    for br in brs:
        out[br.block] = br
        for r, p in br.pair_post.items():
            post[r] = p
            searched[r] = True
    return Se.Layer3(blocks=out, post=post, searched=searched, params=dict(kw), _res=res,
                     _L2=L2), brs


def simulate_again(args, c, design):
    import check_pairs as CP
    from popstatgensim.cohort import SamplingDesign, sample_cohort
    a = argparse.Namespace(n=args.n, generations=args.generations, seed=args.seed,
                           birth_years='joint')
    pop, _ = CP.simulate(a)
    sc = sample_cohort(pop, SamplingDesign.preset(design, fraction=args.fraction),
                       seed=args.seed + 2)
    idx = np.asarray(sc.cohort.idx)
    if not np.array_equal(idx, c['idx']):
        raise RuntimeError('%s: the re-simulated cohort differs from the cache' % design)
    return (np.asarray(pop.individuals.mother), np.asarray(pop.individuals.father)), idx


def kinship_errors(Kbar, Ktrue, block_of=None, floor=1 / 32):
    """Errors of the expected kinship Kbar (sparse, n x n) against the true Ktrue over the
    pairs i < j with true kinship at least `floor`, and over the pairs Kbar lists."""
    import scipy.sparse as sp
    T = sp.triu(Ktrue, k=1).tocoo()
    sel = T.data >= floor
    ti, tj, tv = T.row[sel], T.col[sel], T.data[sel]
    got = np.asarray(Kbar[ti, tj]).ravel()
    out = {'n_true_pairs': int(tv.size), 'fraction_listed': float((got > 0).mean()),
           'rmse': float(np.sqrt(np.mean((got - tv) ** 2))), 'bias': float(np.mean(got - tv))}
    if block_of is not None:         # where the missed pairs are: same block, or different
        miss = got <= 0
        same = (block_of[ti] == block_of[tj]) & (block_of[ti] >= 0)
        out['missed'] = int(miss.sum())
        out['missed_same_block'] = int((miss & same).sum())
        for lo, hi, nm in ((1 / 4 - 1e-9, 9, 'phi_ge_1/4'), (1 / 8 - 1e-9, 1 / 4 - 1e-9, 'phi_1/8'),
                           (1 / 16 - 1e-9, 1 / 8 - 1e-9, 'phi_1/16'), (0, 1 / 16 - 1e-9, 'phi_1/32')):
            m = (tv >= lo) & (tv < hi)
            out['by_phi_' + nm] = {'n': int(m.sum()), 'listed': int((~miss & m).sum())}
    B = sp.triu(Kbar, k=1).tocoo()
    bv = np.asarray(Ktrue[B.row, B.col]).ravel()
    out['n_listed_pairs'] = int(B.data.size)
    out['listed_rmse'] = float(np.sqrt(np.mean((B.data - bv) ** 2))) if B.data.size else 0.0
    out['listed_bias'] = float(np.mean(B.data - bv)) if B.data.size else 0.0
    out['listed_true_zero'] = int((bv == 0).sum())
    return out


def fam_impute_run(r, seed, n_snps=20):
    fs = r.for_fam_impute()
    t0 = time.time()
    fam = fi.FamilyGraph.from_structure(fs, iids=r.iids)
    out = {'seconds_from_structure': time.time() - t0}
    t0 = time.time()
    pl = fi.plan(fam, 'glaive')
    out['seconds_plan_glaive'] = time.time() - t0
    d = pl.diagnostics
    out['plan_glaive'] = {'n_targets': int(len(pl.probands)),
                          'status': {str(k): int(v) for k, v in zip(*np.unique(
                              np.asarray(pl.status).astype(str), return_counts=True))},
                          'repairs': {k: int(v) for k, v in (d.get('repairs') or {}).items()}}
    rng = np.random.default_rng(seed)
    G = rng.binomial(2, 0.3, (fam.n_rows, n_snps)).astype(float)
    t0 = time.time()
    res = fi.impute(G, fam, 'glaive')
    out['seconds_impute_glaive'] = time.time() - t0
    out['impute_glaive'] = {'n_imputed': int(np.isfinite(np.asarray(res.par_sum, float)[:, 0]).sum()),
                            'finite_fraction': float(np.isfinite(np.asarray(res.par_sum,
                                                                            float)).mean())}
    if fam.ensemble is not None:
        t0 = time.time()
        try:
            pm = fi.plan(fam.ensemble, 'glaive')
            out['ensemble_plan'] = {'ok': True, 'n_targets': int(len(pm.probands)),
                                    'seconds': time.time() - t0}
        except Exception as e:                          # report, do not hide
            out['ensemble_plan'] = {'ok': False, 'error': repr(e)[:200]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--designs', nargs='+', default=['sparse_window', 'sparse_all_ages'])
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--time-limit', type=float, default=60.0)
    ap.add_argument('--truth', action='store_true')
    ap.add_argument('--n', type=int, default=100000)
    ap.add_argument('--generations', type=int, default=6)
    ap.add_argument('--fraction', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    report = {'args': vars(args), 'designs': {}}
    for d in args.designs:
        with open(os.path.join(args.cache, 'cache_%s.pkl' % d), 'rb') as f:
            c = pickle.load(f)
        res, ind = c['res'], c['inp'].individuals
        L2 = Sk.build(res, ind)
        t0 = time.time()
        L3, brs = search_parallel(L2, res, args.procs, {'time_limit': args.time_limit})
        wall = time.time() - t0
        t0 = time.time()
        r = O.assemble(res, L2, L3, individuals=ind)
        t_asm = time.time() - t0
        r0 = O.assemble(res, L2, None, individuals=ind)
        fs, fs0 = r.for_fam_impute(), r0.for_fam_impute()
        rep = {'n_rows': int(L2.n), 'n_blocks': len(L2.blocks), 'n_searched': len(L3.blocks),
               'search_wall_seconds': wall, 'assemble_seconds': t_asm,
               'approximate_blocks': int(r.blocks['approximate'].sum()),
               'residual_over_1e-2': int((r.blocks['residual'] > 1e-2).sum()),
               'n_pedigrees': int(len(r.pedigree_weights['p'])),
               'n_blocks_with_pedigrees': int(np.unique(r.pedigree_weights['block']).size),
               'n_latent_listed': int(len(r.latent['p'])),
               'table_rows': {k: int(len(v[next(iter(v))])) for k, v in r.moments.items()},
               'couples_oriented_fraction': float(r.moments['couples']['oriented'].mean())}
        t0 = time.time()
        rep['psd'] = O.check_joint_psd(fs)
        rep['psd_skeleton_only'] = O.check_joint_psd(fs0)
        rep['psd_seconds'] = time.time() - t0
        print(d, json.dumps({k: v for k, v in rep.items() if k != 'table_rows'}), flush=True)
        rep['fam_impute'] = fam_impute_run(r, args.seed)
        print(d, 'fam_impute', json.dumps(rep['fam_impute']), flush=True)
        if args.truth:
            (mo, fa), idx = simulate_again(args, c, d)
            Kt = Sl.kinship_matrix(mo, fa, idx)
            rep['kinship_vs_truth'] = {'layer3': kinship_errors(r.expected_kinship(), Kt, L2.block_of),
                                       'skeleton_only': kinship_errors(r0.expected_kinship(), Kt, L2.block_of)}
            print(d, 'truth', json.dumps(rep['kinship_vs_truth']), flush=True)
        report['designs'][d] = rep
        with open(os.path.join(args.out, 'report.json'), 'w') as f:
            json.dump(report, f, indent=1, default=float)


if __name__ == '__main__':
    main()
