"""Check of pedImpute's layer 1 (task A5) on simulated cohorts from popstatgensim.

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

Needs popstatgensim on PYTHONPATH (the integration checkout).  Usage:

    python ped_impute/sim/check_pairs.py --out DIR [--n 100000] [--generations 6]
        [--fraction 0.05] [--min-cm 3] [--seed 1] [--designs sparse_window sparse_all_ages]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from falconer.ped_impute import pairs as Pa          # noqa: E402
from falconer.ped_impute import schema as S          # noqa: E402
from falconer.ped_impute import types as T           # noqa: E402

THIRD = {'1C': ['u2v2a2'], 'HAV': ['u2v1a1', 'u1v2a1'], 'GAV': ['u3v1a2', 'u1v3a2'],
         'GGP': ['u3v0a1', 'u0v3a1']}
SECOND = {'HS': ['u1v1a1'], 'GP': ['u2v0a1', 'u0v2a1'], 'AV': ['u2v1a2', 'u1v2a2'],
          'DFC': ['u2v2a4']}


def simulate(args):
    import popstatgensim as psg
    from popstatgensim.mating import Mating, Offspring, Partners
    from popstatgensim.population import age_gap_stats, assign_birth_years
    t0 = time.time()
    pop = psg.Population(genome=psg.GenomeMap.human_like(2000),
                         founders=psg.founders.Independent(n=args.n), seed=args.seed,
                         storage='mosaic',
                         mating=Mating(partners=Partners.preset('uk_1970'),
                                       offspring=Offspring.preset('uk_1970')))
    pop.run(args.generations)
    by = assign_birth_years(pop, seed=args.seed + 1)
    info = {'n_individuals': int(pop.individuals.n), 'age_gap_stats': age_gap_stats(pop),
            'birth_year_model': by.model.to_dict(), 'factors': by.factors,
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


def _metrics(P, Y, labels):
    """P (n, K) probabilities, Y (n,) true column index."""
    n, K = P.shape
    py = np.clip(P[np.arange(n), Y], 1e-300, 1)
    onehot = np.zeros_like(P)
    onehot[np.arange(n), Y] = 1
    brier = float(((P - onehot) ** 2).sum(axis=1).mean())
    top = P.argmax(axis=1)
    # reliability over every (pair, class) probability
    bins = np.array([0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99,
                     1.0 + 1e-12])
    pf, yf = P.ravel(), onehot.ravel()
    b = np.digitize(pf, bins) - 1
    rel = []
    ece = 0.0
    for q in range(bins.size - 1):
        m = b == q
        if m.any():
            rel.append({'bin': [float(bins[q]), float(min(bins[q + 1], 1.0))],
                        'n': int(m.sum()), 'mean_p': float(pf[m].mean()),
                        'freq': float(yf[m].mean())})
            ece += m.sum() * abs(pf[m].mean() - yf[m].mean())
    # ECE over the top-1 probabilities (the usual definition)
    conf = P.max(axis=1)
    acc = (top == Y).astype(float)
    bt = np.digitize(conf, np.linspace(0, 1, 11)[1:-1])
    ece_top = sum((bt == q).sum() * abs(conf[bt == q].mean() - acc[bt == q].mean())
                  for q in range(10) if (bt == q).any()) / n
    counts = {labels[q]: {'expected': float(P[:, q].sum()), 'observed': int((Y == q).sum())}
              for q in range(K) if P[:, q].sum() > 0.5 or (Y == q).any()}
    return {'n': int(n), 'log_score': float(np.log(py).mean()), 'brier': brier,
            'top1': float(acc.mean()), 'ece_top1': float(ece_top),
            'ece_all': float(ece / pf.size), 'reliability': rel, 'counts': counts}


def truth_classes(truth, d_max):
    """The scored class of each listed pair's true type."""
    return np.array([Pa.truth_class(c, d, d_max) for c, d in zip(truth['code'],
                                                                  truth['degree'])])


def oracle_ages(res, truth, d_max):
    """The age parameters `learn` would fit from the true parent-offspring and full-sibling
    pairs of the cohort (the same likelihood and prior): what the age fit can reach when the
    pair types are known, so a gap from the realized values that remains here is the
    simulator's, not the inference's."""
    from dataclasses import replace
    from falconer.ped_impute import ages as A, learn as Le
    tc = truth_classes(truth, d_max)
    col = {c: q for q, c in enumerate(res.codes)}
    gamma = np.zeros((tc.size, len(res.codes)))
    for c in ('u1v0a1', 'u0v1a1', 'u1v1a2'):
        if c in col:
            gamma[tc == c, col[c]] = 1.0
    sp = replace(res.params, ages=A.AgeParams.default(), provenance={})
    sp, n_po, n_fs = Le._update_ages(sp, res.data, res.codes, gamma, set())
    ap = sp.ages
    return {'mother_mean': ap.mean_mother, 'father_mean': ap.mean_father,
            'parent_sd': float(np.hypot(ap.sd_interval, ap.sd_spacing)),
            'sibling_sd': float(np.sqrt(2.0) * ap.sd_spacing), 'n_po': n_po, 'n_fs': n_fs}


def evaluate(res, truth, d_max):
    codes = res.codes
    col = {c: q for q, c in enumerate(codes)}
    tc = truth_classes(truth, d_max)
    # complex relationships: by their pedigree kinship (distant ones are background)
    cx = tc == 'CX'
    kin = np.asarray(truth['kinship'])
    for q in np.flatnonzero(cx):
        d = T.degree_of_kinship(kin[q])
        if d is None or d > d_max:
            tc[q] = 'UN'
        elif d >= 4:
            tc[q] = T.degree_class(d)
    keep = np.array([c in col for c in tc])
    out = {'n_pairs': int(tc.size), 'n_close_complex_excluded': int((~keep).sum())}
    Pm = res.post[keep]
    Y = np.array([col[c] for c in tc[keep]])
    labels = [T.label(c) for c in codes]
    out['type'] = _metrics(Pm, Y, labels)
    D, dl = res.degree_probs()
    deg = T.degree_array(codes)
    ydeg = np.array([dl.index('UN') if deg[y] < 0 else dl.index(str(deg[y])) for y in Y])
    out['degree'] = _metrics(D[keep], ydeg, dl)
    # related only (true degree <= 3): the within-degree problem
    rel = np.array([deg[y] in (1, 2, 3) for y in Y])
    if rel.any():
        out['type_close'] = _metrics(Pm[rel], Y[rel], labels)
    # splits within degrees 2 and 3: posterior mass vs truth, over pairs with P(degree) mass
    for name, groups, d in (('third_degree_split', THIRD, 3), ('second_degree_split', SECOND, 2)):
        dmass = res.post[:, deg == d].sum()
        tot_true = sum(int(np.isin(tc, v).sum()) for v in groups.values())
        out[name] = {g: {'posterior': float(res.post[:, [col[c] for c in v if c in col]].sum()
                                            / max(dmass, 1e-12)),
                         'truth': float(np.isin(tc, v).sum() / max(tot_true, 1)),
                         'n_true': int(np.isin(tc, v).sum())}
                     for g, v in groups.items()}
        # the split the prior alone gives (ages and the demographic model, no genetics)
        lp = np.exp(res.logprior)
        w = lp[:, deg == d].sum(axis=1, keepdims=True)
        prior_share = (lp / np.maximum(w, 1e-300)) * res.post[:, deg == d].sum(axis=1,
                                                                              keepdims=True)
        for g, v in groups.items():
            out[name][g]['prior'] = float(prior_share[:, [col[c] for c in v if c in col]].sum()
                                          / max(dmass, 1e-12))
    return out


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=100000)
    ap.add_argument('--generations', type=int, default=6)
    ap.add_argument('--fraction', type=float, default=0.05)
    ap.add_argument('--min-cm', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--designs', nargs='+', default=['sparse_window', 'sparse_all_ages'])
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
        res = Pa.infer_pairs(inp, verbose=True, n_iter=60)
        t2 = time.time()
        d_max = int(max(T.degree_array(res.codes)))
        ev = evaluate(res, truth, d_max)
        rep = {'n_sampled': int(idx.size), 'n_listed': int(res.data.n),
               'seconds_evidence': t1 - t0, 'seconds_infer': t2 - t1,
               'em_iterations': len(res.history) - 1,
               'ages': dict(age_check(res, info), oracle=oracle_ages(res, truth, d_max)),
               'eval': ev,
               'params': res.params.to_dict()}
        report['designs'][d] = rep
        print(d, json.dumps({k: v for k, v in rep.items() if k != 'params'})[:3000], flush=True)
        if args.save_arrays:
            np.savez_compressed(os.path.join(args.out, 'arrays_%s.npz' % d), post=res.post,
                                codes=np.array(res.codes), truth_code=truth['code'],
                                truth_degree=truth['degree'], truth_kinship=truth['kinship'],
                                logprior=res.logprior)
    with open(os.path.join(args.out, 'report.json'), 'w') as f:
        json.dump(report, f, indent=1, default=float)
    print('wrote', os.path.join(args.out, 'report.json'))


if __name__ == '__main__':
    main()
