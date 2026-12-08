"""Density of simulated cohorts (task C1): the measures of `falconer.ped_impute.density` by
sampling design and sampling fraction, on one simulated population.

The population is `check_pedigrees.py`'s (`--population age_matched` by default: birth years
drawn during the run, partners matched on age, the UK 1970 partner and offspring presets).
It is sampled by each design of --designs (a popstatgensim preset name, optionally with its
fraction overridden, `NAME[:FRACTION]`; e.g. `sparse_all_ages:0.05`).  For each sampled cohort:

* the pair table of exact IBD segments of at least --min-cm (as the harness's `segments`
  input), and the true type of each listed pair from the pedigree;
* the density measures from the true degrees of the listed pairs (`truth`) and from the
  kinship estimated from the IBD fractions (`estimated`, what a real cohort would give);
* with --layers, layer 1 (`pairs.infer_pairs`) and layer 2 (`skeleton.build`), and the size
  statistics of pedImpute's search blocks, with the time each took.

Writes `density.json` (all aggregates; simulated data only, no individual-level values) and a
markdown table `density.md` under --out, rewriting both after each design.

    PYTHONPATH=<popstatgensim src> python ped_impute/sim/check_density.py --out DIR \
        [--n 100000] [--seed 1] [--designs sparse_window sparse_all_ages:0.05 dense ...]
        [--layers] [--n-iter 60] [--cache DESIGN ...]
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from falconer.ped_impute import density as Dn        # noqa: E402
from falconer.ped_impute import pairs as Pa          # noqa: E402
from falconer.ped_impute import skeleton as Sk       # noqa: E402


def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def run(args):
    import check_pedigrees as CP
    import check_pairs as CQ
    from popstatgensim.cohort import SamplingDesign, sample_cohort
    os.makedirs(args.out, exist_ok=True)
    sim_args = argparse.Namespace(population=args.population, n=args.n, seed=args.seed,
                                  n_sites=args.n_sites, generations=args.generations,
                                  age_r=args.age_r, birth_years='joint')
    t0 = time.time()
    pop, info = CP.simulate(sim_args)
    out = {'args': vars(args), 'population': info, 'seconds_simulate': time.time() - t0,
           'designs': {}}
    print('simulated', pop.individuals.n, 'individuals in %.0fs' % (time.time() - t0),
          flush=True)
    for spec in args.designs:
        name, _, frac = spec.partition(':')
        over = {'fraction': float(frac)} if frac else {}
        d = SamplingDesign.preset(name, **over)
        t0 = time.time()
        sc = sample_cohort(pop, d, seed=args.seed + 2)
        idx = np.asarray(sc.cohort.idx)
        inp, truth = CQ.cohort_input(pop, idx, args.min_cm, seed=args.seed + 3)
        t_seg = time.time() - t0
        n = idx.size
        rec = {'design': name, 'fraction': d.fraction, 'birth_window': d.birth_window,
               'n_eligible': int(sc.n_eligible), 'n_sampled': int(n),
               'n_listed_pairs': int(len(inp.pair_summary['id1'])),
               'seconds_segments': t_seg}
        deg_true = np.asarray(truth['degree'], np.int64)
        kin_true = np.asarray(truth['kinship'], float)
        dt = Dn.density(inp, degree=deg_true, kinship=kin_true)
        de = Dn.density(inp)
        rec['truth'] = dt.summary()
        rec['estimated'] = de.summary()
        rec['headline_truth'] = dt.headline()
        rec['headline_estimated'] = de.headline()
        # how often the estimated degree band is the true one, on true relatives through 6
        est_deg = Dn.degrees_from_kinship(
            0.25 * np.asarray(inp.pair_summary['ibd1'], float)
            + 0.5 * np.asarray(inp.pair_summary['ibd2'], float))
        rel = (deg_true >= 1) & (deg_true <= 6)
        rec['degree_agreement'] = {str(k): float((est_deg[rel & (deg_true == k)] == k).mean())
                                   for k in range(1, 7) if (rel & (deg_true == k)).any()}
        if args.layers and n <= args.layers_max_n:
            t1 = time.time()
            res = Pa.infer_pairs(inp, min_kinship=None, n_iter=args.n_iter)
            t2 = time.time()
            L2 = Sk.build(res, inp.individuals)
            t3 = time.time()
            db = Dn.density(inp, layer2=L2)
            rec['blocks'] = db.summary()['blocks']
            rec['layer2'] = L2.summary()
            rec['seconds_layer1'] = t2 - t1
            rec['seconds_layer2'] = t3 - t2
            rec['density_layer1'] = Dn.density(res).headline()
            if spec in args.cache:
                import pickle
                with open(os.path.join(args.out, 'cache_%s.pkl' % spec.replace(':', '_')),
                          'wb') as f:
                    pickle.dump({'inp': inp, 'res': res, 'L2': L2,
                                 'truth': {k: np.asarray(v) for k, v in truth.items()},
                                 'idx': idx, 'spec': spec}, f)
        rec['peak_rss_gb_so_far'] = _rss_gb()
        out['designs'][spec] = rec
        print(spec, json.dumps({'n': n, 'truth': rec['headline_truth'],
                                'blocks': rec.get('blocks', {}).get('largest'),
                                'seconds': time.time() - t0}, default=float), flush=True)
        with open(os.path.join(args.out, 'density.json'), 'w') as f:
            json.dump(out, f, indent=1, default=float)
        with open(os.path.join(args.out, 'density.md'), 'w') as f:
            f.write(md(out))


def md(out):
    L = ['# Density of simulated cohorts', '',
         'Population: %s, %d founders, %d generations, seed %d; %d individuals.' % (
             out['args']['population'], out['args']['n'], out['args']['generations'],
             out['args']['seed'], out['population']['n_individuals']), '',
         'From the true degrees of the listed pairs (exact segments of at least %g cM):'
         % out['args']['min_cm'], '',
         '| design | fraction | sampled | R1 | R2-3 | R3 | any 1-3 | R4-6 | K | K3 | giant family '
         '| in family >= 10 | family size (person mean) | largest block | block size (person '
         'mean) |', '|' + '---|' * 15]
    for spec, r in out['designs'].items():
        h = r['headline_truth']
        b = r.get('blocks', {})
        L.append('| %s | %g | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f '
                 '| %.1f | %s | %s |' % (
                     r['design'], r['fraction'], r['n_sampled'], h['R1'], h['R2_3'], h['R3'],
                     h['any_1_3'], h['R4_6'], h['K'], h['K3'], h['giant'], h['in_family_ge10'],
                     h['family_size_person_mean'], b.get('largest', '-'),
                     '%.1f' % b['person_weighted_mean'] if b else '-'))
    L += ['', 'From the estimated kinship (what a real cohort gives):', '',
          '| design | fraction | R1 | R2-3 | R3 | R4-6 | K | giant family | degree agreement '
          '1..6 |', '|' + '---|' * 9]
    for spec, r in out['designs'].items():
        h = r['headline_estimated']
        L.append('| %s | %g | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %s |' % (
            r['design'], r['fraction'], h['R1'], h['R2_3'], h['R3'], h['R4_6'], h['K'],
            h['giant'], ', '.join('%.2f' % v for v in r['degree_agreement'].values())))
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=100000)
    ap.add_argument('--generations', type=int, default=6)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--population', choices=['random', 'age_matched'], default='age_matched')
    ap.add_argument('--age-r', type=float, default=0.85)
    ap.add_argument('--n-sites', type=int, default=2000)
    ap.add_argument('--min-cm', type=float, default=3.0)
    ap.add_argument('--designs', nargs='+', default=[
        'sparse_window', 'sparse_window:0.05', 'sparse_all_ages', 'sparse_all_ages:0.02',
        'sparse_all_ages:0.05', 'sparse_all_ages:0.1', 'dense'])
    ap.add_argument('--layers', action='store_true')
    ap.add_argument('--layers-max-n', type=int, default=10 ** 9)
    ap.add_argument('--n-iter', type=int, default=60)
    ap.add_argument('--cache', nargs='*', default=[],
                    help='designs whose input, layer 1 and layer 2 are pickled '
                         '(cache_<design>.pkl, simulated data only)')
    run(ap.parse_args(argv))


if __name__ == '__main__':
    main()
