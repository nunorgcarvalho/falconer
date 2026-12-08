"""Check of pedImpute's layer 3 (task B3) on simulated cohorts from popstatgensim.

Starts from the cached layer-1 results of `check_skeleton.py` (simulated data only; the
cache holds the PedInput, the PairResult and the sampled indices), builds layer 2 and
searches every block (`search.search_block`, in parallel over blocks).  Reported (JSON and
Markdown, aggregate only):

* search statistics: blocks by size, time per block, states expanded, pedigrees kept,
  residual mass, approximate blocks (a limit hit), overall time;
* the exactness check on blocks small enough to enumerate: the default search against an
  exhaustive one (no delta, no beam) and against `search.enumerate_block` (an independent
  brute force), as the largest difference of a pair marginal, and whether it is within the
  block's residual;
* with --truth: the population is simulated again from the same seed (checked against the
  cache: same sampled people and birth years), the true type of every pair inside a searched
  block is read from the pedigree, and layer 1 and layer 3 are compared on those pairs: log
  score, Brier score, top-1 accuracy and calibration by true degree, the second- and
  third-degree splits (expected against observed counts by type), and the parent-offspring
  orientation.  This is a first look at the gain of the pedigree layer; task B6 measures it
  properly.

Needs popstatgensim on PYTHONPATH (the integration checkout) for --truth.  Usage:

    python ped_impute/sim/check_search.py --cache DIR --out DIR [--designs ...] [--seed 1]
        [--procs 4] [--time-limit 60] [--truth] [--n 100000] [--generations 6]
        [--fraction 0.05] [--min-cm 3]
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from falconer.ped_impute import search as Se           # noqa: E402
from falconer.ped_impute import skeleton as Sk         # noqa: E402
from falconer.ped_impute import types as T             # noqa: E402
from falconer.ped_impute import validate as V          # noqa: E402

_G = {}


def _run_block(b):
    L2, res, rows, kw = _G['L2'], _G['res'], _G['rows'], _G['kw']
    br = Se.search_block(L2, res, b, rows=rows.get(b, []), **kw)
    for h in br.hypotheses:          # partitions are not needed past this point
        h.partition = None
    return br


def _run_check(b):
    """Default search, exhaustive search and the enumeration on one small block."""
    L2, res, rows, kw = _G['L2'], _G['res'], _G['rows'], _G['kw']
    r = rows.get(b, [])
    de = Se.search_block(L2, res, b, rows=r, **kw)
    ex = Se.search_block(L2, res, b, rows=r, delta=np.inf, beam=None,
                         time_limit=kw.get('time_limit'))
    out = {'block': b, 'n_people': de.stats['n_people'], 'n_uncertain': de.stats['n_uncertain'],
           'residual': de.residual, 'exhaustive_approximate': ex.approximate,
           'n_default': de.n_pedigrees, 'n_exhaustive': ex.n_pedigrees}
    out['dev_default_exhaustive'] = max((float(np.abs(de.pair_post_kept[k] - ex.pair_post_kept[k]).max())
                                         for k in ex.pair_post), default=0.0)
    try:
        en = Se.enumerate_block(L2, res, b, rows=r, max_combos=_G['max_combos'])
    except ValueError:
        out['enumerated'] = False
        return out
    ka = {h.partition.canonical_key(): h.log_score for h in ex.hypotheses}
    kc = {h.partition.canonical_key(): h.log_score for h in en.hypotheses}
    lse_a = np.logaddexp.reduce(list(ka.values()))
    lse_c = np.logaddexp.reduce(list(kc.values()))
    out.update({'enumerated': True, 'n_enumerated': len(kc), 'same_set': set(ka) == set(kc),
                'max_dscore': max((abs((ka[k] - lse_a) - (kc[k] - lse_c)) for k in ka
                                   if k in kc), default=0.0),
                'dev_exhaustive_enumeration': max(
                    (float(np.abs(ex.pair_post_kept[k] - en.pair_post_kept[k]).max())
                     for k in en.pair_post), default=0.0),
                'default_best_kept': bool(de.hypotheses and max(kc, key=kc.get) ==
                                          de.hypotheses[0].partition.canonical_key()),
                'dev_default_enumeration': max(
                    (float(np.abs(de.pair_post_kept[k] - en.pair_post_kept[k]).max())
                     for k in en.pair_post), default=0.0)})
    return out


def q(x, ps=(0.5, 0.9, 0.99, 1.0)):
    x = np.asarray(x, float)
    return {str(p): float(np.quantile(x, p)) for p in ps} if x.size else {}


def search_stats(brs, wall):
    n = np.array([b.stats['n_people'] for b in brs])
    u = np.array([b.stats['n_uncertain'] for b in brs])
    sec = np.array([b.stats['seconds'] for b in brs])
    exp = np.array([b.stats['expanded'] for b in brs])
    res_ = np.array([b.residual for b in brs])
    kept = np.array([b.n_pedigrees for b in brs])
    appr = np.array([b.approximate for b in brs])
    out = {'n_blocks': len(brs), 'wall_seconds': wall, 'cpu_seconds': float(sec.sum()),
           'seconds': q(sec), 'expanded': q(exp), 'kept': q(kept), 'residual': q(res_),
           'n_uncertain': q(u), 'n_people': q(n), 'approximate': int(appr.sum()),
           'residual_over_1e-3': int((res_ > 1e-3).sum()),
           'residual_over_1e-2': int((res_ > 1e-2).sum())}
    bins = [(1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 10 ** 9)]
    by = []
    for lo, hi in bins:
        m = (n >= lo) & (n <= hi)
        if m.any():
            by.append({'people': '%d-%s' % (lo, hi if hi < 10 ** 9 else 'max'),
                       'blocks': int(m.sum()), 'uncertain_median': float(np.median(u[m])),
                       'uncertain_max': int(u[m].max()),
                       'seconds_median': float(np.median(sec[m])),
                       'seconds_max': float(sec[m].max()), 'seconds_total': float(sec[m].sum()),
                       'expanded_median': float(np.median(exp[m])),
                       'expanded_max': int(exp[m].max()),
                       'residual_max': float(res_[m].max()), 'approximate': int(appr[m].sum())})
    out['by_size'] = by
    return out


def simulate_again(args, caches):
    """(population, {design: sampled indices}) re-simulated from the seed, checked against
    the caches (same sampled people, same birth years)."""
    import check_pairs as CP
    from popstatgensim.cohort import SamplingDesign, sample_cohort
    a = argparse.Namespace(n=args.n, generations=args.generations, seed=args.seed,
                           birth_years='joint')
    pop, _ = CP.simulate(a)
    out = {}
    for d, c in caches.items():
        sc = sample_cohort(pop, SamplingDesign.preset(d, fraction=args.fraction),
                           seed=args.seed + 2)
        idx = np.asarray(sc.cohort.idx)
        if not np.array_equal(idx, c['idx']):
            raise RuntimeError('%s: the re-simulated cohort differs from the cache' % d)
        by = np.floor(np.asarray(pop.individuals.attrs['birth_year'])[idx])
        if not np.array_equal(by, np.asarray(c['inp'].individuals['birth_year'], float)):
            raise RuntimeError('%s: re-simulated birth years differ from the cache' % d)
        out[d] = idx
    return pop, out


def true_classes(pop, idx, res, rows, d_max):
    """Scored true class of the given layer-1 rows ('' elsewhere)."""
    from popstatgensim.cohort import relatedness as R
    pd = res.data
    t = R.pair_types(pop.pedigree, idx[pd.row1[rows]], idx[pd.row2[rows]])
    tc = np.full(pd.n, '', dtype=object)
    tc[rows] = V.scored_truth(t, d_max)
    return tc


def compare_layers(res, post3, rows, tc):
    """Layer 1 against layer 3 on `rows` (true classes tc over all rows)."""
    codes = res.codes
    col = {c: k for k, c in enumerate(codes)}
    deg = T.degree_array(codes)
    labels = [T.label(c) for c in codes]
    rows = np.asarray([r for r in rows if tc[r] in col], dtype=np.int64)
    Y = np.array([col[tc[r]] for r in rows], dtype=np.int64)
    ydeg = deg[Y]
    out = {'n_rows': int(rows.size)}
    for name, sel in (('all', np.ones(rows.size, bool)), ('degree1', ydeg == 1),
                      ('degree2', ydeg == 2), ('degree3', ydeg == 3),
                      ('degree1to3', (ydeg >= 1) & (ydeg <= 3))):
        if not sel.any():
            continue
        m1 = V.metrics(res.post[rows[sel]], Y[sel], labels)
        m3 = V.metrics(post3[rows[sel]], Y[sel], labels)
        keys = ('n', 'log_score', 'brier', 'top1', 'ece_top1')
        out[name] = {'layer1': {k: m1[k] for k in keys}, 'layer3': {k: m3[k] for k in keys}}
    # within-degree splits among true second- and third-degree pairs (orientation folded)
    for name, groups, d in (('second_degree_split', V.SECOND, 2),
                            ('third_degree_split', V.THIRD, 3)):
        sel = ydeg == d
        if not sel.any():
            continue
        tab = {}
        for g, cs in groups.items():
            ks = [col[c] for c in cs if c in col]
            obs = int(np.isin(Y[sel], ks).sum())
            tab[g] = {'observed': obs,
                      'layer1_expected': float(res.post[rows[sel]][:, ks].sum()),
                      'layer3_expected': float(post3[rows[sel]][:, ks].sum())}
        # mean probability of the true type, and top-1 within the degree
        dk = np.flatnonzero(deg == d)
        for lay, P in (('layer1', res.post), ('layer3', post3)):
            Pd = P[rows[sel]][:, dk]
            top = dk[Pd.argmax(axis=1)]
            tab['%s_top1_within_degree' % lay] = float((top == Y[sel]).mean())
            tab['%s_mean_p_true' % lay] = float(P[rows[sel], Y[sel]].mean())
        tab['n'] = int(sel.sum())
        out[name] = tab
    # parent-offspring orientation: P(the true direction) given parent-offspring
    po = [col.get('u1v0a1'), col.get('u0v1a1')]
    sel = np.isin(Y, po)
    if sel.any():
        o = {}
        for lay, P in (('layer1', res.post), ('layer3', post3)):
            pt = P[rows[sel], Y[sel]]
            pp = P[rows[sel]][:, po].sum(axis=1)
            o[lay] = {'mean_p_true_direction': float((pt / np.maximum(pp, 1e-300)).mean()),
                      'wrong_direction_top': int(((pp - pt) > pt).sum())}
        o['n'] = int(sel.sum())
        out['po_orientation'] = o
    # pairs whose top call changed, and in which direction
    t1 = res.post[rows].argmax(axis=1)
    t3 = post3[rows].argmax(axis=1)
    ch = t1 != t3
    out['top_changed'] = {'n': int(ch.sum()), 'now_right': int((ch & (t3 == Y)).sum()),
                          'now_wrong': int((ch & (t1 == Y)).sum())}
    return out


def md_report(rep):
    lines = ['# pedImpute layer 3 check (B3)', '']
    for d, r in rep['designs'].items():
        s = r['search']
        lines += ['## %s' % d, '',
                  'Blocks searched: %d; wall %.0f s on %d processes (%.0f CPU s); approximate: %d; '
                  'residual over 1e-3: %d, over 1e-2: %d.' % (
                      s['n_blocks'], s['wall_seconds'], rep['args']['procs'], s['cpu_seconds'],
                      s['approximate'], s['residual_over_1e-3'], s['residual_over_1e-2']), '',
                  '| people | blocks | uncertain (median/max) | s/block (median/max) | s total | '
                  'expanded (median/max) | residual max | approximate |',
                  '|---|---|---|---|---|---|---|---|']
        for b in s['by_size']:
            lines.append('| %s | %d | %.0f / %d | %.3f / %.1f | %.0f | %.0f / %d | %.2g | %d |' % (
                b['people'], b['blocks'], b['uncertain_median'], b['uncertain_max'],
                b['seconds_median'], b['seconds_max'], b['seconds_total'], b['expanded_median'],
                b['expanded_max'], b['residual_max'], b['approximate']))
        c = r.get('exactness')
        if c:
            lines += ['', 'Exactness on %d small blocks (%d also enumerated): same hypothesis set '
                      'as the enumeration in %d; max |score diff| %.2g; max marginal difference '
                      'exhaustive vs enumeration %.2g; default vs exhaustive %.2g (within the '
                      'residual in %d of %d).' % (
                          c['n_blocks'], c['n_enumerated'], c['same_set'], c['max_dscore'],
                          c['max_dev_exhaustive_enumeration'], c['max_dev_default_exhaustive'],
                          c['within_residual'], c['n_blocks'])]
        g = r.get('gain')
        if g:
            lines += ['', 'Layer 1 against layer 3 on the %d listed pairs inside searched blocks '
                      '(true type known):' % g['n_rows'], '',
                      '| pairs | n | log score L1 | L3 | Brier L1 | L3 | top-1 L1 | L3 | ECE L1 | L3 |',
                      '|---|---|---|---|---|---|---|---|---|---|']
            for k in ('all', 'degree1', 'degree2', 'degree3', 'degree1to3'):
                if k in g:
                    a, b = g[k]['layer1'], g[k]['layer3']
                    lines.append('| %s | %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f |'
                                 % (k, a['n'], a['log_score'], b['log_score'], a['brier'],
                                    b['brier'], a['top1'], b['top1'], a['ece_top1'],
                                    b['ece_top1']))
            for k in ('second_degree_split', 'third_degree_split'):
                if k in g:
                    t = g[k]
                    lines += ['', '%s (n = %d): top-1 within degree L1 %.3f, L3 %.3f; mean P(true '
                              'type) L1 %.3f, L3 %.3f' % (
                                  k, t['n'], t['layer1_top1_within_degree'],
                                  t['layer3_top1_within_degree'], t['layer1_mean_p_true'],
                                  t['layer3_mean_p_true']), '',
                              '| type | observed | expected L1 | expected L3 |', '|---|---|---|---|']
                    for ty, v in t.items():
                        if isinstance(v, dict):
                            lines.append('| %s | %d | %.1f | %.1f |' % (
                                ty, v['observed'], v['layer1_expected'], v['layer3_expected']))
            if 'po_orientation' in g:
                o = g['po_orientation']
                lines += ['', 'Parent-offspring orientation (n = %d): mean P(true direction) L1 '
                          '%.4f, L3 %.4f; wrong direction on top L1 %d, L3 %d.' % (
                              o['n'], o['layer1']['mean_p_true_direction'],
                              o['layer3']['mean_p_true_direction'],
                              o['layer1']['wrong_direction_top'],
                              o['layer3']['wrong_direction_top'])]
            tc_ = g['top_changed']
            lines += ['', 'Top call changed on %d pairs: %d now right, %d now wrong.' % (
                tc_['n'], tc_['now_right'], tc_['now_wrong'])]
        lines.append('')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cache', required=True, help='directory with cache_<design>.pkl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--designs', nargs='+', default=['sparse_window', 'sparse_all_ages'])
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--time-limit', type=float, default=60.0)
    ap.add_argument('--max-expand', type=int, default=Se.DEFAULT_MAX_EXPAND)
    ap.add_argument('--beam', type=int, default=Se.DEFAULT_BEAM)
    ap.add_argument('--check-max-uncertain', type=int, default=4)
    ap.add_argument('--check-max-people', type=int, default=8)
    ap.add_argument('--check-blocks', type=int, default=300)
    ap.add_argument('--max-combos', type=int, default=20000)
    ap.add_argument('--truth', action='store_true')
    ap.add_argument('--dump', action='store_true', help='write per-row posteriors (npz)')
    ap.add_argument('--n', type=int, default=100000)
    ap.add_argument('--generations', type=int, default=6)
    ap.add_argument('--fraction', type=float, default=0.05)
    ap.add_argument('--min-cm', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    caches = {}
    for d in args.designs:
        with open(os.path.join(args.cache, 'cache_%s.pkl' % d), 'rb') as f:
            caches[d] = pickle.load(f)
    layer2 = {}
    for d, c in caches.items():
        t0 = time.time()
        L2 = Sk.build(c['res'], c['inp'].individuals)
        layer2[d] = (L2, Se._block_rows(L2, c['res']), time.time() - t0)
    truth = {}
    if args.truth:              # true classes of the rows inside blocks; then free the population
        import gc
        pop, sampled = simulate_again(args, caches)
        for d, c in caches.items():
            res = c['res']
            d_max = max([T.get_type(cc).degree for cc in res.codes if T.is_degree_class(cc)]
                        or [3])
            rws = np.array(sorted(r for v in layer2[d][1].values() for r in v), dtype=np.int64)
            truth[d] = true_classes(pop, sampled[d], res, rws, d_max)
        del pop
        gc.collect()
    report = {'args': vars(args), 'designs': {}}
    kw = {'time_limit': args.time_limit, 'max_expand': args.max_expand, 'beam': args.beam}
    for d, c in caches.items():
        res = c['res']
        L2, rows, t_l2 = layer2[d]
        t0 = time.time()
        blocks = [b.block for b in L2.blocks if b.uncertain.size or rows.get(b.block)]
        # largest first, so the long blocks do not finish last
        blocks.sort(key=lambda b: -L2.blocks[b].reps.size * max(L2.blocks[b].uncertain.size, 1))
        _G.update(L2=L2, res=res, rows=rows, kw=kw, max_combos=args.max_combos)
        t1 = time.time()
        with mp.get_context('fork').Pool(args.procs) as pool:
            brs = pool.map(_run_block, blocks, chunksize=1)
        wall = time.time() - t1
        post3 = res.post.copy()
        searched = np.zeros(post3.shape[0], bool)
        for br in brs:
            for r, p in br.pair_post.items():
                post3[r] = p
                searched[r] = True
        rep = {'layer2_seconds': t_l2, 'search': search_stats(brs, wall),
               'n_rows_searched': int(searched.sum())}
        print(d, json.dumps(rep['search']), flush=True)
        # exactness on small blocks
        small = [b for b in blocks if L2.blocks[b].uncertain.size <= args.check_max_uncertain
                 and L2.blocks[b].reps.size <= args.check_max_people
                 and L2.blocks[b].uncertain.size >= 1]
        rng = np.random.default_rng(args.seed)
        if len(small) > args.check_blocks:
            small = sorted(rng.choice(small, args.check_blocks, replace=False).tolist())
        with mp.get_context('fork').Pool(args.procs) as pool:
            chk = pool.map(_run_check, small, chunksize=4)
        en = [x for x in chk if x.get('enumerated')]
        rep['exactness'] = {
            'n_blocks': len(chk), 'n_enumerated': len(en),
            'same_set': int(sum(x['same_set'] for x in en)),
            'default_best_kept': int(sum(x['default_best_kept'] for x in en)),
            'max_dscore': max((x['max_dscore'] for x in en), default=0.0),
            'max_dev_exhaustive_enumeration': max((x['dev_exhaustive_enumeration'] for x in en),
                                                  default=0.0),
            'max_dev_default_exhaustive': max((x['dev_default_exhaustive'] for x in chk),
                                              default=0.0),
            'within_residual': int(sum(x['dev_default_exhaustive'] <= x['residual'] + 1e-9
                                       for x in chk)),
            'exhaustive_approximate': int(sum(x['exhaustive_approximate'] for x in chk)),
            'n_uncertain': q([x['n_uncertain'] for x in chk]),
            'blocks': chk}
        print(d, 'exactness', json.dumps({k: v for k, v in rep['exactness'].items()
                                          if k != 'blocks'}), flush=True)
        if d in truth:
            rep['gain'] = compare_layers(res, post3, np.flatnonzero(searched), truth[d])
            if args.dump:               # per-row arrays for diagnosis (simulated data only)
                srows = np.flatnonzero(searched)
                blk = np.full(post3.shape[0], -1)
                resid = np.zeros(post3.shape[0])
                for br in brs:
                    for r in br.pair_post:
                        blk[r] = br.block
                        resid[r] = br.residual
                np.savez_compressed(os.path.join(args.out, 'rows_%s.npz' % d), rows=srows,
                                    truth=truth[d][srows].astype(str), post1=res.post[srows],
                                    post3=post3[srows], block=blk[srows], residual=resid[srows],
                                    codes=np.array(res.codes))
            print(d, 'gain', json.dumps(rep['gain']), flush=True)
        report['designs'][d] = rep
        with open(os.path.join(args.out, 'report.json'), 'w') as f:
            json.dump(report, f, indent=1, default=float)
        with open(os.path.join(args.out, 'report.md'), 'w') as f:
            f.write(md_report(report))


if __name__ == '__main__':
    main()
