"""Figures of pedImpute's pedigrees with uncertainty (task B5), simulated data only.

Two kinds of output, written as PNG files to --out:

* `small_<case>.png`: the fixed small cases of design section 9 (a trio, a second-degree
  relative resolved by a sampled parent, relatives on opposite sides, an implied relationship
  with no row, the four-person case of the outputs test), from the hand-made evidence of
  `tests/api/test_ped_impute_search.py`;
* `block_<id>.png`: ten blocks of a simulated cohort (a layer-1 cache from `check_pairs.py` or
  `check_skeleton.py`): half with an uncertain pair (several kept pedigrees), half certain,
  drawn at random among blocks of at least three sampled people.  Only the chosen blocks are
  searched (layer 3); every other block of the result keeps its skeleton.

    python ped_impute/sim/plot_blocks.py --out DIR [--cache DIR --design sparse_window]
        [--n-blocks 10] [--seed 1] [--time-limit 60] [--small-only]
"""
import argparse
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests', 'api')]

from falconer.ped_impute import outputs as O, search as Se, skeleton as Sk  # noqa: E402
from falconer.ped_impute import plot_pedigree as PP  # noqa: E402
from falconer.ped_impute.plots import _plt  # noqa: E402

NAN = np.nan


def small_cases():
    import test_ped_impute_search as TP
    return {
        'trio': ([1, 0, 1], [NAN] * 3, [(0, 1, TP.PAR), (0, 2, TP.PAR)]),
        'aunt_resolved_by_sampled_mother': (
            [1, 0, 0], [1990, 1962, NAN], [(0, 1, TP.PAR), (0, 2, TP.SECOND), (1, 2, TP.FS_NOSEG)]),
        'implied_relationship_no_row': (
            [1, 0, 0], [1990, 1962, NAN], [(0, 1, TP.PAR), (0, 2, TP.SECOND)]),
        'relatives_on_opposite_sides': (
            [1, 0, 1], [1990, NAN, NAN], [(0, 1, TP.SECOND), (0, 2, TP.SECOND)]),
        'four_people': (
            [1, 0, 1, 0], [1990, 1992, 1965, 1975],
            [(0, 1, TP.FS), (0, 2, TP.SECOND), (1, 2, TP.SECOND), (2, 3, 'u1v2a2')]),
    }


def run_small(out):
    import test_ped_impute_search as TP
    plt = _plt()
    paths = []
    for name, (sex, year, pairs) in small_cases().items():
        inp = TP.make_input(sex, year, pairs)
        res = TP.Pa.infer_pairs(inp, min_kinship=None, learn=False)
        L2 = Sk.build(res, inp.individuals)
        b = int(L2.block_of[0])
        L3 = Se.infer_pedigrees(L2, res, blocks=[b])
        r = O.assemble(res, L2, L3, individuals=inp.individuals)
        years = dict(zip(inp.individuals['iid'], inp.individuals['birth_year']))
        fig = PP.fig_block(r, b, years=years, title='%s (block %d)' % (name.replace('_', ' '), b))
        p = os.path.join(out, 'small_%s.png' % name)
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
        print(name, 'pedigrees kept', L3.blocks[b].n_pedigrees, p, flush=True)
    return paths


def run_cohort(args):
    with open(os.path.join(args.cache, 'cache_%s.pkl' % args.design), 'rb') as f:
        c = pickle.load(f)
    res, ind = c['res'], c['inp'].individuals
    L2 = Sk.build(res, ind)
    rng = np.random.default_rng(args.seed)
    big = [b.block for b in L2.blocks if b.reps.size >= 3]
    unc = [b for b in big if L2.blocks[b].uncertain.size]
    cert = [b for b in big if not L2.blocks[b].uncertain.size]
    k1 = min(len(unc), args.n_blocks - args.n_blocks // 2)
    k0 = min(len(cert), args.n_blocks - k1)
    pick = list(rng.choice(unc, k1, replace=False)) + list(rng.choice(cert, k0, replace=False))
    rest = [b for b in unc + cert if b not in pick]       # fill up to n_blocks
    pick += list(rng.choice(rest, min(len(rest), args.n_blocks - len(pick)), replace=False))
    blocks = sorted(int(x) for x in pick)
    print('%d blocks with >=3 people: %d uncertain, %d certain; chosen %s'
          % (len(big), len(unc), len(cert), blocks), flush=True)
    L3 = Se.infer_pedigrees(L2, res, blocks=blocks, time_limit=args.time_limit, verbose=True)
    r = O.assemble(res, L2, L3, individuals=ind)
    years = dict(zip(ind['iid'], ind['birth_year']))
    paths = PP.save_block_figures(r, args.out, blocks, years=years)
    for p in paths:
        print(p, flush=True)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache')
    ap.add_argument('--design', default='sparse_window')
    ap.add_argument('--n-blocks', type=int, default=10)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--time-limit', type=float, default=60.0)
    ap.add_argument('--small-only', action='store_true')
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    run_small(args.out)
    if not args.small_only:
        if not args.cache:
            ap.error('--cache is needed unless --small-only')
        run_cohort(args)


if __name__ == '__main__':
    main()
