"""Validation harness for pedImpute's layer 1 (tasks A5 and A6) on simulated cohorts from popstatgensim.

One population (random mating with popstatgensim's UK presets for partners and offspring,
birth years from the default `BirthYearModel`), sampled by two designs, `sparse_window` and
`sparse_all_ages` (at a sampling fraction chosen so the cohort has enough relatives).  For each:
exact IBD segments at --min-cm among the sampled, summarized per pair as the `segments`
profile (pairs with at least one segment are listed), the true types from the pedigree, and
`pairs.infer_pairs` with every sample-level value learned.  Reported (JSON, aggregate only):

* calibration: log score, Brier score, top-1 accuracy, expected calibration error, a
  reliability table, and the expected against the observed number of pairs of each type, at
  the type level and the degree level;
* the learned age parameters against the realized gaps of the population (`age_gap_stats`)
  and the generating model, and the fit from the true pairs (`oracle_ages`); the population's
  slope of a child's gap on its parent's birth year (`gap_regression`), which is 0 in
  pedImpute's model but not in a pedigree of discrete generations;
* the third-degree split: the posterior mass of first cousins, half avuncular, great
  avuncular and great-grandparent types among third-degree pairs, against the truth;
* the learned rates, enrichments, nuisance and background values with provenance;
* the family-model values realized in the population (k, kappa, eta).

One command writes, per design, under OUT: `report.json` (all numbers), `metrics_<design>.md`
and `degree_<design>.csv` (the metrics tables), and `figures/` (reliability by degree, confusion
by degree, expected against observed counts, within-degree splits, the relatedness landscape,
population summaries, per-pair posteriors, EM convergence, and ages across designs; see
`falconer.ped_impute.plots`).  The metrics themselves are `falconer.ped_impute.validate`.

Two populations: `--population random` (random mating, birth years assigned after the run,
discrete generations whose cousins' birth-year gaps stay near 8 years whatever the distance)
and `--population age_matched` (birth years drawn during the run with partners matched on age,
overlapping generations; the realistic setting of D-0059).  `--class-weights both` also scores
the degree classes with the library's equal member weights (`<design>_equal`).

Needs popstatgensim on PYTHONPATH (the integration checkout).  Usage:

    python ped_impute/sim/check_pairs.py --out DIR [--n 100000] [--generations 6]
        [--fraction 0.05] [--min-cm 3] [--seed 1] [--designs sparse_window sparse_all_ages]
        [--population random|age_matched] [--class-weights age|equal|both]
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

from falconer.ped_impute import pairs as Pa          # noqa: E402
from falconer.ped_impute import schema as S          # noqa: E402
from falconer.ped_impute import types as T           # noqa: E402
from falconer.ped_impute import validate as V        # noqa: E402
from falconer.ped_impute.validate import (THIRD, SECOND, evaluate, oracle_ages,   # noqa: E402,F401
                                          truth_classes)
from falconer.ped_impute import plots as PL          # noqa: E402
metrics = V.metrics  # noqa: E402

def simulate(args):
    import popstatgensim as psg
    from popstatgensim.mating import Assortment, Mating, Offspring, Partners
    from popstatgensim.population import BirthYearModel, age_gap_stats, assign_birth_years
    t0 = time.time()
    kw = dict(partners=Partners.preset('uk_1970'), offspring=Offspring.preset('uk_1970'))
    if args.population == 'age_matched':
        # birth years drawn during the run, partners matched on age (D-0059)
        model = BirthYearModel.realistic_couples()
        pop = psg.Population(genome=psg.GenomeMap.human_like(2000),
                             founders=psg.founders.Independent(n=args.n), seed=args.seed,
                             storage='mosaic', birth_years=model,
                             mating=Mating(assortment=Assortment(r=args.age_r, on='age'), **kw))
        pop.run(args.generations)
        factors = None
    else:
        pop = psg.Population(genome=psg.GenomeMap.human_like(2000),
                             founders=psg.founders.Independent(n=args.n), seed=args.seed,
                             storage='mosaic', mating=Mating(**kw))
        pop.run(args.generations)
        by = assign_birth_years(pop, BirthYearModel(method=args.birth_years), seed=args.seed + 1)
        model, factors = by.model, by.factors
    info = {'population': args.population,
            'n_individuals': int(pop.individuals.n), 'age_gap_stats': age_gap_stats(pop),
            'birth_year_model': model.to_dict(), 'factors': factors,
            'family_realized': family_stats(pop), 'gaps_by_generation': gaps_by_generation(pop),
            'gap_on_parent_deviation': gap_regression(pop),
            'seconds_simulate': time.time() - t0}
    return pop, info


def family_stats(pop):
    """k (mean children per person), kappa (mean full siblings), eta (half siblings / 2) of
    the second-to-last generation's children, from the pedigree."""
    ind = pop.individuals
    gen = np.asarray(ind.generation)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    g = int(gen.max())
    kids = np.flatnonzero(gen == g)
    par_gen = np.flatnonzero(gen == g - 1)
    nch = np.bincount(np.r_[mo[kids], fa[kids]], minlength=ind.n)
    k = float(nch[par_gen].mean())
    cm = np.bincount(mo[kids], minlength=ind.n)
    cf = np.bincount(fa[kids], minlength=ind.n)
    key = mo[kids] * np.int64(ind.n) + fa[kids]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    full = cnt[inv] - 1
    half = (cm[mo[kids]] - cnt[inv]) + (cf[fa[kids]] - cnt[inv])
    return {'k': k, 'kappa': float(full.mean()), 'eta': float(half.mean() / 2.0),
            'generation': g}


def cohort_input(pop, idx, min_cm, seed=0):
    """The `PedInput` of a sampled cohort (ids assigned in a random order, so that which
    person of a pair is id1 says nothing about generation) and the true types of its listed
    pairs from id1's view."""
    from popstatgensim.cohort import relatedness as R
    ind = pop.individuals
    seg = R.ibd_segments_among(pop, idx, min_cm)
    s = R.pair_ibd_summary(pop, seg, R.ibd_states(pop, seg), merge_gap_cm=1.0)
    label = np.random.default_rng(seed).permutation(idx.size)
    name = {int(g): 's%07d' % label[q] for q, g in enumerate(idx.tolist())}
    ids = np.array([name[int(g)] for g in idx])
    a = np.array([name[int(g)] for g in s.i])
    b = np.array([name[int(g)] for g in s.j])
    flip = a > b
    gi = np.where(flip, s.j, s.i)
    gj = np.where(flip, s.i, s.j)
    a, b = np.where(flip, b, a), np.where(flip, a, b)
    individuals = {'iid': ids,
                   'sex': S.sex_int8_to_names(np.asarray(ind.sex)[idx].astype(np.int8)),
                   'birth_year': np.floor(np.asarray(ind.attrs['birth_year'])[idx])}
    ps = {'id1': a, 'id2': b, 'profile': np.full(a.size, 'segments'),
          'ibd1': s.ibd1, 'ibd2': s.ibd2, 'n_seg_merged': s.n_seg_merged.astype(np.int64)}
    prof = S.EvidenceProfile(tool='simulated', mode='exact', min_cm=float(min_cm),
                             map='sex-averaged', inclusion_rule='n_seg_merged>=1')
    inp = S.PedInput(individuals=individuals, pair_summary=ps, profiles={'segments': prof},
                     universe={'iid': ids}).validate()
    truth = R.pair_types(pop.pedigree, gi, gj)
    return inp, truth


def gaps_by_generation(pop):
    """Realized gaps per child generation: mean child-minus-mother and child-minus-father
    gaps, pooled parent SD and full-sibling SD (as `age_gap_stats`, by generation)."""
    ind = pop.individuals
    year = np.asarray(ind.attrs['birth_year'], float)
    gen = np.asarray(ind.generation)
    mo, fa, un = np.asarray(ind.mother), np.asarray(ind.father), np.asarray(ind.union)
    out = {}
    for g in range(1, int(gen.max()) + 1):
        c = np.flatnonzero((gen == g) & (un >= 0))
        gm, gf = year[c] - year[mo[c]], year[c] - year[fa[c]]
        _, inv, cnt = np.unique(un[c], return_inverse=True, return_counts=True)
        mu = np.bincount(inv, weights=year[c]) / cnt
        dof = c.size - cnt.size
        sib = float(np.sqrt(2.0 * ((year[c] - mu[inv]) ** 2).sum() / dof)) if dof else np.nan
        out[str(g)] = {'mean_birth_year': float(year[gen == g].mean()),
                       'mother_mean': float(gm.mean()), 'father_mean': float(gf.mean()),
                       'parent_sd': float(np.sqrt(0.5 * (gm.var() + gf.var()))),
                       'sibling_sd': sib}
    return out


def gap_regression(pop):
    """Slope of the child-minus-parent gap on the parent's deviation from its generation's
    mean birth year.  pedImpute's model (and a population whose partners are matched by age)
    has it 0: a child's year given a parent's does not depend on when the parent was born.
    In a pedigree of discrete generations with partners mated at random within a generation
    a child regresses toward its generation's mean (slope near -1/2), which a recruitment
    window turns into a bias of the learned means."""
    ind = pop.individuals
    year = np.asarray(ind.attrs['birth_year'], float)
    gen = np.asarray(ind.generation)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    c = np.flatnonzero(mo >= 0)
    ch, par = np.r_[c, c], np.r_[mo[c], fa[c]]
    gmean = np.array([year[gen == g].mean() for g in range(int(gen.max()) + 1)])
    dev = year[par] - gmean[gen[par]]
    slope = np.polyfit(dev, year[ch] - year[par], 1)[0]
    return {'slope': float(slope), 'sd_parent_deviation': float(dev.std())}


def age_check(res, info):
    ap = res.params.ages
    st = info['age_gap_stats']
    learned = {'mother_mean': ap.mean_mother, 'father_mean': ap.mean_father,
               'parent_sd': float(np.hypot(ap.sd_interval, ap.sd_spacing)),
               'sibling_sd': float(np.sqrt(2.0) * ap.sd_spacing)}
    return {'learned': learned, 'simulated': {k: st[k] for k in learned},
            'difference': {k: learned[k] - st[k] for k in learned},
            'provenance': {k: v for k, v in res.params.provenance.items()
                           if k.startswith('ages.')}}


def write_tables(out, design, ev, rep):
    """The metrics table (markdown and CSV) and the per-degree table of one design."""
    def fmt(v):
        return '%.4g' % v if isinstance(v, float) else str(v)

    def md(rows, cols):
        lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
        lines += ['| ' + ' | '.join(fmt(r[c]) for c in cols) + ' |' for r in rows]
        return '\n'.join(lines)

    mt, dt = V.metrics_table(ev), V.degree_table(ev)
    with open(os.path.join(out, 'metrics_%s.md' % design), 'w') as f:
        f.write('# %s: %d sampled, %d listed pairs\n\n' % (design, rep['n_sampled'],
                                                           rep['n_listed']))
        f.write(md(mt, list(mt[0])) + '\n\n## By degree\n\n' + md(dt, list(dt[0])) + '\n')
    with open(os.path.join(out, 'degree_%s.csv' % design), 'w') as f:
        f.write(','.join(dt[0]) + '\n')
        for r in dt:
            f.write(','.join(str(r[c]) for c in dt[0]) + '\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=100000)
    ap.add_argument('--generations', type=int, default=6)
    ap.add_argument('--fraction', type=float, default=0.05)
    ap.add_argument('--min-cm', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--designs', nargs='+', default=['sparse_window', 'sparse_all_ages'])
    ap.add_argument('--birth-years', choices=['joint', 'forward'], default='joint',
                    help="popstatgensim's BirthYearModel method; 'forward' flattens the "
                         "child-parent gap on the parent's year (slope about -0.39 against "
                         "-0.58), which is the simulator's part of the window bias of ages")
    ap.add_argument('--population', choices=['random', 'age_matched'], default='random',
                    help="'random': random mating, birth years assigned after the run "
                         "(--birth-years); 'age_matched': birth years drawn during the run "
                         "(BirthYearModel.realistic_couples) with partners matched on age "
                         "(Assortment(--age-r, on='age')), overlapping generations (D-0059)")
    ap.add_argument('--age-r', type=float, default=0.85,
                    help="mates' age correlation for --population age_matched")
    ap.add_argument('--class-weights', choices=['age', 'equal', 'both'], default='age',
                    help="degree classes as age-weighted member mixtures (pairs.infer_pairs "
                         "age_weighted_classes=True, the default), the library's equal "
                         "weights, or both (the equal-weight results under '<design>_equal')")
    ap.add_argument('--no-figures', action='store_true', help='metrics tables only')
    ap.add_argument('--save-arrays', action='store_true',
                    help='also save posteriors and true classes (npz, simulated data only)')
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    from popstatgensim.cohort import SamplingDesign, sample_cohort
    pop, info = simulate(args)
    print('simulated', json.dumps(info), flush=True)
    report = {'args': vars(args), 'population': info, 'designs': {}}
    for d in args.designs:
        t0 = time.time()
        sc = sample_cohort(pop, SamplingDesign.preset(d, fraction=args.fraction),
                           seed=args.seed + 2)
        idx = np.asarray(sc.cohort.idx)
        inp, truth = cohort_input(pop, idx, args.min_cm, seed=args.seed + 3)
        t1 = time.time()
        weights = ['age', 'equal'] if args.class_weights == 'both' else [args.class_weights]
        for wt in weights:
            run_design(args, report, d if wt == 'age' else d + '_equal', inp, truth, idx, info,
                       t0, t1, wt == 'age')
    if not args.no_figures and len(report['designs']) > 0:
        report['figures_ages'] = PL.save_all(os.path.join(args.out, 'figures'), 'all',
                                             designs=report['designs'])
    with open(os.path.join(args.out, 'report.json'), 'w') as f:
        json.dump(report, f, indent=1, default=float)
    print('wrote', os.path.join(args.out, 'report.json'))


def run_design(args, report, d, inp, truth, idx, info, t0, t1, age_weighted):
    """Infer, evaluate and write one design's results under the key d."""
    res = Pa.infer_pairs(inp, min_kinship=None, verbose=True, n_iter=60,
                         age_weighted_classes=age_weighted)
    t2 = time.time()
    d_max = int(max(T.degree_array(res.codes)))
    ev = evaluate(res, truth, d_max)
    tcl = V.scored_truth(truth, d_max)
    rep = {'n_sampled': int(idx.size), 'n_listed': int(res.data.n),
           'seconds_evidence': t1 - t0, 'seconds_infer': t2 - t1,
           'em_iterations': len(res.history) - 1, 'age_weighted_classes': age_weighted,
           'ages': dict(age_check(res, info), oracle=oracle_ages(res, truth, d_max)),
           'eval': ev,
           'params': res.params.to_dict()}
    report['designs'][d] = rep
    with open(os.path.join(args.out, 'result_%s.pkl' % d), 'wb') as f:
        pickle.dump({'res': res, 'truth_class': V.scored_truth(truth, d_max), 'ev': ev}, f)
    write_tables(args.out, d, ev, rep)
    if not args.no_figures:
        tdeg = np.array([('UN' if c in ('UN', 'CX') else str(T.get_type(c).degree))
                         for c in tcl])
        rep['figures'] = PL.save_all(os.path.join(args.out, 'figures'), d, ev=ev, res=res,
                                     truth_class=tcl, truth_deg=tdeg)
    print(d, json.dumps({k: v for k, v in rep.items() if k != 'params'})[:3000], flush=True)
    with open(os.path.join(args.out, 'report.json'), 'w') as f:     # partial, per design
        json.dump(report, f, indent=1, default=float)
    if args.save_arrays:
        np.savez_compressed(os.path.join(args.out, 'arrays_%s.npz' % d), post=res.post,
                            codes=np.array(res.codes), truth_code=truth['code'],
                            truth_degree=truth['degree'], truth_kinship=truth['kinship'],
                            logprior=res.logprior)


if __name__ == '__main__':
    main()
