"""Validation of pedImpute's mates and in-laws layer (`falconer.ped_impute.mates`) on a simulated
cohort with known mate pairs (popstatgensim; docs/ped_impute_mates.md).

prepare   simulate a population (as `check_multiway.py`: age-matched mating, UK 1970 partner and
          offspring presets), recruit a cohort by --design, then add the current mate of each
          recruit with probability --mate-join (couples come to the assessment together), and
          build the phased-segment input and layers 1 and 2.  The *current mate* of a person is
          the partner of their latest union; the true mate pairs are the cohort pairs that are
          each other's current mate.  The mates table lists each true pair with probability
          --recall and adds chance pairs (unrelated, opposite sex, born under 13 years apart,
          neither already listed) until the precision is --precision; every listed pair gets
          `p_mate` = --p-mate.  Everyone is `mate_listable`.  Writes `cache.pkl` (simulated
          data only).
run       layer 3 (`multiway.infer_pedigrees`, the defaults, phase terms on) and the outputs
          under each variant: 'none' (no mates), 'link' (the listed-link term only, absence
          off) and 'r0.6', 'r0.5', 'r0.4' (link and absence term at that recall), and
          'pattern' / 'pattern_sides' (link and the match-pattern absence term, with the UK
          Biobank ratios of `mates.PATTERN_LOG_LR` or of the D_sides denominator).  The pattern
          keys are simulated here (`simulate_keys`): everyone lives alone and visits on a day of
          their own, except listed pairs (same home, area, center and day) and true current
          mates who are not listed, who get a pattern drawn from the UK Biobank co-parent
          shares among unlisted pairs (--pattern-counts, h2est 10_mate_patterns.py output).
          Reports:
          * co-parent placement: for the pairs of people of one block that are co-parents in
            truth (parents of a cohort member or of an ancestor of one within the slot depth)
            or listed, the posterior of being co-parents (`mates.coparent_posteriors`: the
            kept pedigrees, and the windows' marginals where a block was windowed), by group
            (listed / unlisted, true / not, common child sampled or latent);
          * in-law classes (variant r0.6 and link): rows with p >= 0.5 against the truth,
            per class: precision against every true in-law path (all true mate pairs of the
            cohort, true relationships), recall against the paths the layer can see (true
            listed pairs and true co-parent pairs) and coverage against all; calibration of p;
          * `mate_offspring`: mean p_both over listed pairs against the true rate;
          * kept-pedigree weights: blocks with several kept pedigrees, and how far each
            variant moved the blocks' weights from 'none' (and the pattern variants from
            'r0.6'); the same for the windows' co-parent table (`window_coparents`) and for
            the co-parent posteriors of the true co-parents of a latent offspring;
          * placement by pattern (pattern variants): the co-parent posterior of true and false
            co-parent pairs by their simulated match pattern.  --variants runs a subset.
          Writes `report.json`.

    python ped_impute/sim/check_mates.py prepare --out DIR [--n 30000] [--seed 1]
    python ped_impute/sim/check_mates.py run --out DIR [--procs 4]

Needs popstatgensim on PYTHONPATH (a pinned snapshot).
"""
import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from falconer.ped_impute import mates as Mt               # noqa: E402
from falconer.ped_impute import multiway as MW            # noqa: E402
from falconer.ped_impute import outputs as O              # noqa: E402
from falconer.ped_impute import pairs as Pa               # noqa: E402
from falconer.ped_impute import schema as S               # noqa: E402
from falconer.ped_impute import segments as G             # noqa: E402
from falconer.ped_impute import skeleton as Sk            # noqa: E402
from falconer.ped_impute import types as T                # noqa: E402

DEPTH = 3


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def current_mates(pop):
    """(n,) the partner of each individual's latest union (-1 for none)."""
    u = pop.unions
    mo, fa = np.asarray(u.mother), np.asarray(u.father)
    order = np.lexsort((np.asarray(u.round), np.asarray(u.generation)))
    cur = np.full(pop.individuals.n, -1, dtype=np.int64)
    for k in order.tolist():                       # later unions overwrite earlier ones
        cur[mo[k]] = fa[k]
        cur[fa[k]] = mo[k]
    return cur


# ---- prepare -------------------------------------------------------------------------------

def stage_prepare(args):
    import check_multiway as CM
    from popstatgensim.cohort import SamplingDesign, sample_cohort
    from popstatgensim.cohort import relatedness as R
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    pop = CM.simulate(args)
    log('simulated %d individuals (%.0fs)' % (pop.individuals.n, time.time() - t0))
    sc = sample_cohort(pop, SamplingDesign.preset(args.design, fraction=args.fraction,
                                                  enrich=args.enrich), seed=args.seed + 2)
    idx0 = np.asarray(sc.cohort.idx)
    cur = current_mates(pop)
    rng = np.random.default_rng(args.seed + 5)
    m = cur[idx0]
    join = (m >= 0) & (rng.random(idx0.size) < args.mate_join)
    idx = np.unique(np.concatenate([idx0, m[join]]))
    inp, truth, chrom_cm = CM.cohort_input(pop, idx, args.min_cm, args.switch_per_cm,
                                           args.seed + 3)
    ids = inp.individuals['iid']
    gpos = {int(g): q for q, g in enumerate(idx.tolist())}
    # true current-mate pairs in the cohort (rows)
    tm = sorted({(min(gpos[int(g)], gpos[int(cur[g])]), max(gpos[int(g)], gpos[int(cur[g])]))
                 for g in idx.tolist() if cur[g] >= 0 and int(cur[g]) in gpos
                 and cur[cur[g]] == g})
    # all true unions inside the cohort (any round), for the in-law truth
    u = pop.unions
    allu = sorted({(min(gpos[int(a)], gpos[int(b)]), max(gpos[int(a)], gpos[int(b)]))
                   for a, b in zip(np.asarray(u.mother).tolist(), np.asarray(u.father).tolist())
                   if int(a) in gpos and int(b) in gpos})
    keep = [p for p in tm if rng.random() < args.recall]
    used = {x for p in keep for x in p}
    n_false = int(round(len(keep) * (1 - args.precision) / args.precision))
    sex = np.asarray(pop.individuals.sex)[idx]
    year = np.asarray(pop.individuals.attrs['birth_year'], float)[idx]
    rpos = {x: q for q, x in enumerate(ids.tolist())}
    rel = {(min(rpos[x], rpos[y]), max(rpos[x], rpos[y]))
           for x, y in zip(inp.pair_summary['id1'].tolist(), inp.pair_summary['id2'].tolist())}
    allu_set = set(allu)
    false = []
    tries = 0
    while len(false) < n_false and tries < 100000:
        tries += 1
        a, b = rng.integers(0, idx.size, 2).tolist()
        if a == b or a in used or b in used or sex[a] == sex[b] or abs(year[a] - year[b]) >= 13:
            continue
        k = (min(a, b), max(a, b))
        if k in rel or k in allu_set:
            continue
        false.append(k)
        used |= {a, b}
    listed = sorted(keep + false)
    a = np.array([ids[i] for i, _ in listed])
    b = np.array([ids[j] for _, j in listed])
    sw = a > b
    mates = {'id1': np.where(sw, b, a), 'id2': np.where(sw, a, b),
             'p_mate': np.full(len(listed), args.p_mate)}
    ind = dict(inp.individuals, mate_listable=np.ones(idx.size, dtype=bool))
    inp = S.PedInput(individuals=ind, pair_summary=inp.pair_summary, profiles=inp.profiles,
                     universe=inp.universe, segments=inp.segments, mates=mates).validate()
    res = Pa.infer_pairs(inp, min_kinship=None, n_iter=60)
    L2 = Sk.build(res, inp.individuals)
    ind_ = pop.individuals
    cache = {'args': vars(args), 'inp': inp, 'res': res, 'L2': L2, 'glob': idx,
             'mother': np.asarray(ind_.mother, np.int64), 'father': np.asarray(ind_.father, np.int64),
             'truth_code': np.asarray(truth['code']).astype(str), 'chrom_cm': chrom_cm,
             'genome_cm': float(sum(chrom_cm.values())), 'true_mates': tm, 'all_unions': allu,
             'listed_true': keep, 'listed_false': false,
             'info': {'n_individuals': int(ind_.n), 'n_recruited': int(idx0.size),
                      'n_cohort': int(idx.size), 'n_true_mate_pairs': len(tm),
                      'n_unions_in_cohort': len(allu), 'n_listed': len(listed),
                      'n_listed_false': len(false), 'n_listed_pairs': int(res.data.n),
                      'n_blocks': len(L2.blocks), 'seconds_prepare': time.time() - t0}}
    with open(os.path.join(args.out, 'cache.pkl'), 'wb') as f:
        pickle.dump(cache, f)
    log('wrote cache: %s' % json.dumps(cache['info']))


# ---- run -----------------------------------------------------------------------------------

#: log LR per pattern with the D_sides denominator (h2est 10_mate_patterns.py, smoothed), a
#: sensitivity variant of `mates.PATTERN_LOG_LR`
PATTERN_LOG_LR_SIDES = {'listed': 4.32, 'same_day': 4.19, 'same_home': 2.50, 'same_cell': -1.91,
                        'apart': -3.35}
PATTERN_COUNTS = '/n/scratch/users/n/nur479/pedImpute_mates/patterns/pattern_lr.tsv'


def simulate_keys(c, path, seed):
    """Match-pattern keys of the cohort (module notes): {column: (n,) str} and the pattern
    drawn for each true current-mate pair that is not listed."""
    import csv
    n = c['glob'].size
    rng = np.random.default_rng(seed)
    with open(path) as f:
        rows = [r for r in csv.DictReader(f, delimiter='\t') if r['denominator'] == 'D_all']
    pats = ['same_day', 'same_home', 'same_cell', 'apart']
    w = np.array([float({r['pattern']: r['n_num'] for r in rows}[p]) for p in pats])
    w = w / w.sum()
    home = np.array(['h%d' % i for i in range(n)], dtype=object)
    area = np.array(['a%d' % i for i in range(n)], dtype=object)
    center = rng.integers(0, 22, n).astype(str).astype(object)
    date = np.array(['d%d' % i for i in range(n)], dtype=object)

    def join(a, b, pat):
        if pat == 'apart':
            return
        home[b] = home[a]
        if pat in ('same_day', 'same_home'):
            area[b], center[b] = area[a], center[a]
        if pat == 'same_day':
            date[b] = date[a]
    listed = {(min(a, b), max(a, b)) for a, b in c['listed_true'] + c['listed_false']}
    drawn = {}
    for a, b in c['true_mates']:
        if (a, b) in listed:
            continue
        p = pats[int(rng.choice(len(pats), p=w))]
        drawn[(a, b)] = p
        join(a, b, p)
    for a, b in sorted(listed):
        join(a, b, 'same_day')
    keys = {'mate_home': home, 'mate_area': area, 'mate_center': center, 'mate_date': date}
    return {k: v.astype(str) for k, v in keys.items()}, drawn

def true_coparents(c, rows):
    """{(row a, row b): 'sampled' | 'latent'} co-parent pairs of the cohort rows `rows` within the
    slot depth: parents of a row or of one of its ancestors up to DEPTH - 1 generations up."""
    g = c['glob']
    pos = {int(x): q for q, x in enumerate(g.tolist())}
    mo, fa = c['mother'], c['father']
    out = {}
    for r in rows:
        front = [int(g[r])]
        for _ in range(DEPTH):
            nxt = []
            for x in front:
                m, f = int(mo[x]), int(fa[x])
                if m >= 0 and f >= 0 and m in pos and f in pos:
                    k = (min(pos[m], pos[f]), max(pos[m], pos[f]))
                    kind = 'sampled' if x in pos else 'latent'
                    if out.get(k) != 'sampled':
                        out[k] = kind
                nxt += [y for y in (m, f) if y >= 0]
            front = nxt
    return out


def _true_pairs_table(c):
    inp = c['inp']
    ps = inp.pair_summary
    code = c['truth_code']
    keep = []
    for k, cd in enumerate(code.tolist()):
        try:
            d = T.degree(cd)
        except (KeyError, ValueError):
            continue
        if d is not None and 1 <= d <= 3:
            keep.append(k)
    keep = np.array(keep, dtype=np.int64)
    return {'id1': ps['id1'][keep], 'id2': ps['id2'][keep], 'type': code[keep],
            'p': np.ones(keep.size)}


def _keys(t, thr):
    out = {}
    for i, j, cl, n, p in zip(t['id1'].tolist(), t['id2'].tolist(), t['class'].tolist(),
                              t['n_mate_edges'].tolist(), t['p'].tolist()):
        k = (i, j, cl, n)
        out[k] = max(out.get(k, 0.0), p)
    return {k for k, p in out.items() if p >= thr}, out


def inlaw_report(c, r, truth_all, truth_method):
    pred, pmax = _keys(r.inlaws, 0.5)
    rep = {}
    classes = sorted({k[2] for k in pred | truth_all})
    for cl in classes + ['ALL']:
        sel = (lambda k: True) if cl == 'ALL' else (lambda k, cl=cl: k[2] == cl)
        P = {k for k in pred if sel(k)}
        A = {k for k in truth_all if sel(k)}
        Mm = {k for k in truth_method if sel(k)}
        rep[cl] = {'n_pred': len(P), 'n_true_all': len(A), 'n_true_visible': len(Mm),
                   'precision': len(P & A) / len(P) if P else None,
                   'recall_visible': len(P & Mm) / len(Mm) if Mm else None,
                   'coverage_all': len(P & A) / len(A) if A else None}
    # calibration of p over every row (by key)
    bins = np.array([0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0001])
    ks = list(pmax)
    p = np.array([pmax[k] for k in ks])
    y = np.array([k in truth_all for k in ks], dtype=float)
    cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (p >= lo) & (p < hi)
        if s.any():
            cal.append({'bin': [float(lo), float(min(hi, 1.0))], 'n': int(s.sum()),
                        'mean_p': float(p[s].mean()), 'observed': float(y[s].mean())})
    return {'by_class': rep, 'calibration': cal}


def _block_weights(r):
    w = r.pedigree_weights
    out = {}
    for b, p in zip(w['block'].tolist(), w['p'].tolist()):
        out.setdefault(int(b), []).append(float(p))
    return {b: sorted(v, reverse=True) for b, v in out.items()}


def weight_change(r, ref):
    """How much the kept-pedigree weights of a result differ from the reference ('none'):
    blocks with more than one kept pedigree, blocks whose sorted weight vector moved by more
    than 1e-9, and the largest such move (aggregates only)."""
    w = _block_weights(r)
    out = {'n_blocks': len(w), 'n_blocks_multi': sum(len(v) > 1 for v in w.values()),
           'max_second_weight': max([v[1] for v in w.values() if len(v) > 1], default=0.0)}
    if ref is not None:
        w0 = _block_weights(ref)
        moves = []
        for b in set(w) | set(w0):
            a, c = w.get(b, []), w0.get(b, [])
            n = max(len(a), len(c))
            a, c = a + [0.0] * (n - len(a)), c + [0.0] * (n - len(c))
            moves.append(max(abs(x - y) for x, y in zip(a, c)) if n else 0.0)
        out['n_blocks_moved'] = sum(m > 1e-9 for m in moves)
        out['max_move'] = max(moves, default=0.0)
    return out


def _window_p(r):
    w = getattr(r, 'window_coparents', None)
    if w is None:
        return {}
    return {(a, c): p for a, c, p in zip(w['id1'].tolist(), w['id2'].tolist(), w['p'].tolist())}


def window_change(r, ref):
    """The window co-parent table (`window_coparents`) of a result and, against a reference,
    how many of its rows moved by more than 1e-9 and the largest move (aggregates only)."""
    w = _window_p(r)
    out = {'n_rows': len(w), 'n_rows_p_over_0.5': sum(p > 0.5 for p in w.values())}
    if ref is not None:
        w0 = _window_p(ref)
        moves = [abs(w.get(k, 0.0) - w0.get(k, 0.0)) for k in set(w) | set(w0)]
        out['n_rows_moved'] = sum(m > 1e-9 for m in moves)
        out['max_move'] = max(moves, default=0.0)
    return out


def latent_change(p, p0):
    """For the true co-parents of a latent offspring (one block): their number, mean co-parent
    posterior and, against a reference variant, how many moved by more than 1e-9 and the
    largest move (aggregates only)."""
    out = {'n': len(p), 'mean_p': float(np.mean(list(p.values()))) if p else None}
    if p0 is not None:
        moves = [abs(p[k] - p0.get(k, 0.0)) for k in p]
        out['n_moved'] = sum(m > 1e-9 for m in moves)
        out['max_move'] = max(moves, default=0.0)
    return out


def stage_run(args):
    with open(os.path.join(args.out, 'cache.pkl'), 'rb') as f:
        c = pickle.load(f)
    res, L2, inp = c['res'], c['L2'], c['inp']
    ids = inp.individuals['iid']
    params = MW.MultiwayParams(terms=MW.TERMS)
    mw = MW.Multiway(G.SegmentIndex(inp.segments), ids, params, min_cm=c['args']['min_cm'],
                     genome_cm=c['genome_cm'])
    blk = np.asarray(L2.block_of)
    rows = np.arange(ids.size)
    tco = true_coparents(c, rows)
    listed = {(min(a, b), max(a, b)) for a, b in c['listed_true'] + c['listed_false']}
    true_listed = {(min(a, b), max(a, b)) for a, b in c['listed_true']}
    variants = {'none': None, 'link': Mt.MateParams(absence=False),
                'r0.6': Mt.MateParams(recall=0.6), 'r0.5': Mt.MateParams(recall=0.5),
                'r0.4': Mt.MateParams(recall=0.4),
                'pattern': Mt.MateParams(absence_model='pattern'),
                'pattern_sides': Mt.MateParams(absence_model='pattern',
                                               pattern_log_lr=dict(PATTERN_LOG_LR_SIDES))}
    if args.variants:
        variants = {k: variants[k] for k in args.variants.split(',')}
    out = {'info': c['info'], 'variants': {}}
    keys, drawn = simulate_keys(c, args.pattern_counts, c['args']['seed'] + 11)
    out['simulated_patterns_unlisted_true_mates'] = {
        p: sum(v == p for v in drawn.values()) for p in ('same_day', 'same_home', 'same_cell',
                                                        'apart')}
    listable = np.asarray(inp.individuals['mate_listable'], dtype=bool)
    results, lat_p = {}, {}
    for name, prm in variants.items():
        t0 = time.time()
        if prm is None:
            me = None
        elif name.startswith('pattern'):
            me = Mt.MateEvidence(ids, inp.mates, listable, prm, keys)
        else:
            me = Mt.MateEvidence.from_input(inp, prm)
        L3 = MW.infer_pedigrees(L2, res, mw, mates=me, dense_kw={'procs': args.procs})
        me_out = me if me is not None else Mt.MateEvidence.from_input(inp, Mt.MateParams())
        r = O.assemble(res, L2, L3, individuals=inp.individuals, mates=me_out)
        results[name] = r
        if args.save:
            with open(os.path.join(args.out, 'result_%s.pkl' % name), 'wb') as f:
                pickle.dump(r, f)
        cop, _ = Mt.coparent_posteriors(r)
        pc = {}
        for (b, a, d), p in cop.items():
            pc[(a, d)] = pc.get((a, d), 0.0) + p
        pos = {x: q for q, x in enumerate(ids.tolist())}
        cand = set(tco) | listed | {(min(pos[a], pos[d]), max(pos[a], pos[d]))
                                    for (a, d), p in pc.items() if p >= 0.01}
        groups = {}
        lat_p[name] = {}
        for k in cand:
            a, d = k
            if blk[a] < 0 or blk[a] != blk[d]:
                continue
            truth = k in tco
            ia, idd = ids[a], ids[d]
            p = min(1.0, pc.get((min(ia, idd), max(ia, idd)), 0.0))
            g = ('listed' if k in listed else 'unlisted') + ('_true' if k in true_listed or
                                                             (k not in listed) else '_false')
            g += '_coparent_' + tco[k] if truth else '_not_coparent'
            s = groups.setdefault(g, {'n': 0, 'sum_p': 0.0, 'sum_logscore': 0.0, 'n_correct': 0})
            s['n'] += 1
            s['sum_p'] += p
            q = min(max(p if truth else 1 - p, 1e-6), 1.0)
            s['sum_logscore'] += math.log(q)
            s['n_correct'] += int((p >= 0.5) == truth)
            if truth and tco[k] == 'latent':
                lat_p[name][k] = p
        if name.startswith('pattern'):
            bp = {}
            for k in cand:
                a, d = k
                if blk[a] < 0 or blk[a] != blk[d]:
                    continue
                pat = 'listed' if k in listed else me.pattern(a, d)
                ia, idd = ids[a], ids[d]
                p = min(1.0, pc.get((min(ia, idd), max(ia, idd)), 0.0))
                g = '%s_%s' % (pat, 'coparent_' + tco[k] if k in tco else 'not_coparent')
                s = bp.setdefault(g, {'n': 0, 'sum_p': 0.0, 'n_correct': 0})
                s['n'] += 1
                s['sum_p'] += p
                s['n_correct'] += int((p >= 0.5) == (k in tco))
            for s in bp.values():
                s['mean_p_coparent'] = s.pop('sum_p') / s['n']
                s['accuracy'] = s.pop('n_correct') / s['n']
        for s in groups.values():
            s['mean_p_coparent'] = s.pop('sum_p') / s['n']
            s['mean_log_score'] = s.pop('sum_logscore') / s['n']
            s['accuracy'] = s.pop('n_correct') / s['n']
        mo = r.mate_offspring
        sel = mo['source'] == 'listed'
        out['variants'][name] = {'seconds': time.time() - t0, 'placement': groups,
                                 'mates_diag': {k: v for k, v in r.diagnostics['mates'].items()
                                                if k != 'params'},
                                 'mean_p_both_listed': float(mo['p_both'][sel].mean())
                                 if sel.any() else None}
        out['variants'][name]['weights'] = weight_change(r, results.get('none'))
        out['variants'][name]['window_coparents'] = window_change(r, results.get('none'))
        out['variants'][name]['latent_coparents'] = latent_change(lat_p[name],
                                                                  lat_p.get('none'))
        for ref in ('r0.6', 'pattern'):
            if ref != name and ref in results and (name.startswith('pattern') or
                                                    ref == 'pattern'):
                out['variants'][name]['weights_vs_' + ref] = weight_change(r, results[ref])
                out['variants'][name]['window_coparents_vs_' + ref] = window_change(
                    r, results[ref])
                out['variants'][name]['latent_coparents_vs_' + ref] = latent_change(
                    lat_p[name], lat_p[ref])
        if name.startswith('pattern'):
            out['variants'][name]['placement_by_pattern'] = bp
        log('%s: %.0fs %s' % (name, time.time() - t0, json.dumps(groups)))
        log('%s weights: %s' % (name, json.dumps(out['variants'][name]['weights'])))
    # truth of mate_offspring: per (listed pair, offspring row) is it the child of both
    r = results.get('r0.6', next(iter(results.values())))
    mo = r.mate_offspring
    g = c['glob']
    pos = {x: q for q, x in enumerate(ids.tolist())}
    mo_ = c['mother']
    fa_ = c['father']
    tb = []
    for a, b, src, k in zip(mo['id1'].tolist(), mo['id2'].tolist(), mo['source'].tolist(),
                            mo['offspring'].tolist()):
        if src != 'listed':
            continue
        gk = int(g[pos[k]])
        par = {int(mo_[gk]), int(fa_[gk])}
        tb.append(par == {int(g[pos[a]]), int(g[pos[b]])})
    out['mate_offspring_true_rate_listed'] = float(np.mean(tb)) if tb else None
    # in-law truth
    tp = _true_pairs_table(c)
    rel_t, blood_t = Mt._legs(tp, 0.5)
    one = lambda pairs: [(ids[a], ids[b], 1.0, 'true') if ids[a] < ids[b] else
                         (ids[b], ids[a], 1.0, 'true') for a, b in pairs]
    e_all = one(c['all_unions'])
    e_vis = one(sorted(true_listed | {k for k in tco}))
    t_all = Mt._inlaws(e_all, rel_t, blood_t, {(x[0], x[1]) for x in e_all}, 0.5)
    t_vis = Mt._inlaws(e_vis, rel_t, blood_t, {(x[0], x[1]) for x in e_vis}, 0.5)
    truth_all, _ = _keys(t_all, 0.5)
    truth_vis, _ = _keys(t_vis, 0.5)
    out['inlaws'] = {name: inlaw_report(c, results[name], truth_all, truth_vis)
                     for name in ('link', 'r0.6', 'r0.4') if name in results}
    with open(os.path.join(args.out, 'report.json'), 'w') as f:
        json.dump(out, f, indent=1, default=float)
    log('wrote report: %s' % json.dumps({k: v['by_class']['ALL'] for k, v in
                                         out['inlaws'].items()}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=30000)
    p.add_argument('--generations', type=int, default=6)
    p.add_argument('--design', default='sparse_all_ages')
    p.add_argument('--fraction', type=float, default=0.04)
    p.add_argument('--enrich', type=float, default=0.5)
    p.add_argument('--min-cm', type=float, default=3.0)
    p.add_argument('--switch-per-cm', type=float, default=0.005)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--population', choices=['age_matched', 'random'], default='age_matched')
    p.add_argument('--age-r', type=float, default=0.85)
    p.add_argument('--n-sites', type=int, default=200000)
    p.add_argument('--mate-join', type=float, default=0.5)
    p.add_argument('--recall', type=float, default=0.6)
    p.add_argument('--precision', type=float, default=0.98)
    p.add_argument('--p-mate', type=float, default=0.95)
    p = sub.add_parser('run')
    p.add_argument('--out', required=True)
    p.add_argument('--procs', type=int, default=4)
    p.add_argument('--variants', default=None,
                   help='comma-separated subset of none,link,r0.6,r0.5,r0.4,pattern,'
                        'pattern_sides (default all)')
    p.add_argument('--pattern-counts', default=PATTERN_COUNTS,
                   help='h2est 10_mate_patterns.py pattern_lr.tsv (co-parent pattern counts)')
    p.add_argument('--save', action='store_true',
                   help='also pickle each variant\'s PedImputeResult (simulated data only)')
    a = ap.parse_args(argv)
    {'prepare': stage_prepare, 'run': stage_run}[a.stage](a)


if __name__ == '__main__':
    main()
