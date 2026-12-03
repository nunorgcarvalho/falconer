"""Layer 3 on dense cohorts (task C1): profile the search, run it as it stands and with the
dense-cohort driver, and score both against the truth.

Reads a cache written by `check_density.py --cache` (the input, layer 1, layer 2 and the true
types of the listed pairs of one sampled cohort; simulated data only).  Stages:

profile   block sizes, and the exact search (`search.search_block`) on a sample of blocks per
          size class with a time limit, under cProfile: where the time goes, and how often a
          block runs out of time, by size.
run       layer 3 over the whole cohort, either `plain` (`search.infer_pedigrees` with a time
          limit per block, what checkpoint 2 ran) or `dense` (`dense.infer_pedigrees_dense`);
          wall time, search CPU time, peak memory, the source of each pair's posterior, and
          the scores of layer 1 and layer 3 against the truth (log score, Brier, top-1, ECE,
          by type).  Writes `run_<name>.json` and `rows_<name>.npz`.

    python ped_impute/sim/check_dense.py profile --cache CACHE --out DIR [--per-class 5]
    python ped_impute/sim/check_dense.py run --cache CACHE --out DIR --name NAME \
        --mode plain|dense [--procs 4] [--time-limit 20] [--window-people 8] [--rounds 1]
        [--no-fallback] [--max-people 16] [--max-uncertain 40]
"""
import argparse
import cProfile
import io
import json
import os
import pickle
import pstats
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from falconer.ped_impute import dense as Dn          # noqa: E402
from falconer.ped_impute import search as Se         # noqa: E402
from falconer.ped_impute import types as T           # noqa: E402
from falconer.ped_impute import validate as V        # noqa: E402

SIZE_CLASSES = [(2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 256),
                (257, 10 ** 9)]


def load(path):
    with open(path, 'rb') as f:
        c = pickle.load(f)
    res = c['inp'], c['res']
    inp, res = res
    # the truth is aligned with the pair table's rows; check that layer 1 kept that order
    ps = inp.pair_summary
    if not (np.array_equal(np.asarray(ps['id1']).astype(str), res.data.id1)
            and np.array_equal(np.asarray(ps['id2']).astype(str), res.data.id2)):
        raise ValueError('layer-1 rows are not in the pair table order')
    d_max = int(max(T.degree_array(res.codes)))
    c['truth_class'] = V.scored_truth(c['truth'], d_max)
    return c


def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def stage_profile(args):
    c = load(args.cache)
    L2, res = c['L2'], c['res']
    rows_by = Se._block_rows(L2, res)
    blocks = [b for b in L2.blocks if b.uncertain.size or rows_by.get(b.block)]
    rng = np.random.default_rng(1)
    out = {'cache': args.cache, 'n': int(L2.n), 'n_blocks': len(blocks), 'classes': []}
    prof = cProfile.Profile()
    for lo, hi in SIZE_CLASSES:
        sel = [b for b in blocks if lo <= b.reps.size <= hi]
        if not sel:
            continue
        if any(b.reps.size > args.max_people for b in sel):     # counted, not searched
            searched = [b for b in sel if b.reps.size <= args.max_people]
            if searched:                    # the class straddles the cap: profile the rest
                print('class %d-%s: %d blocks under the cap are not profiled'
                      % (lo, hi, len(searched)), flush=True)
            out['classes'].append({'people': '%d-%s' % (lo, hi if hi < 10 ** 9 else 'max'),
                                   'n_blocks': len(sel),
                                   'people_total': int(sum(b.reps.size for b in sel)),
                                   'uncertain_total': int(sum(b.uncertain.size for b in sel)),
                                   'largest': int(max(b.reps.size for b in sel)),
                                   'searched': False})
            print(json.dumps(out['classes'][-1]), flush=True)
            continue
        pick = rng.choice(len(sel), size=min(args.per_class, len(sel)), replace=False)
        rec = {'people': '%d-%s' % (lo, hi if hi < 10 ** 9 else 'max'), 'n_blocks': len(sel),
               'people_total': int(sum(b.reps.size for b in sel)),
               'uncertain_total': int(sum(b.uncertain.size for b in sel)), 'sampled': []}
        for k in pick.tolist():
            b = sel[k]
            t0 = time.perf_counter()
            prof.enable()
            try:
                br = Se.search_block(L2, res, b.block, rows=rows_by.get(b.block, []),
                                     time_limit=args.time_limit)
                ok = True
            except Exception as e:          # report and go on
                ok = repr(e)
            prof.disable()
            sec = time.perf_counter() - t0
            rec['sampled'].append({
                'people': int(b.reps.size), 'uncertain': int(b.uncertain.size),
                'seconds': sec, 'ok': ok,
                'approximate': bool(br.approximate) if ok is True else None,
                'expanded': int(br.stats['expanded']) if ok is True else None,
                'kept': int(br.n_pedigrees) if ok is True else None})
        s = rec['sampled']
        rec['largest'] = int(max(b.reps.size for b in sel))
        rec['seconds_mean'] = float(np.mean([x['seconds'] for x in s]))
        rec['approximate_fraction'] = float(np.mean([bool(x['approximate']) for x in s]))
        out['classes'].append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k != 'sampled'}), flush=True)
    st = io.StringIO()
    ps = pstats.Stats(prof, stream=st)
    ps.sort_stats('tottime').print_stats(25)
    ps.sort_stats('cumulative').print_stats(25)
    out['profile_text'] = st.getvalue()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'profile.json'), 'w') as f:
        json.dump(out, f, indent=1, default=float)
    with open(os.path.join(args.out, 'profile.txt'), 'w') as f:
        f.write(out['profile_text'])
    print(out['profile_text'][:6000])


def score(res, post3, truth_class, rows, floor_eps=0.5):
    codes = list(res.codes)
    col = {cc: k for k, cc in enumerate(codes)}
    tc = np.asarray(truth_class)[rows]
    keep = np.array([t in col for t in tc])
    Y = np.array([col.get(t, -1) for t in tc])[keep]
    r = np.asarray(rows)[keep]
    cmp = V.compare_layers({'layer1': res.post[r], 'layer3': post3[r],
                            'layer3_floor': V.mix(post3[r], res.post[r], floor_eps)}, Y, codes,
                           floor=1e-6)
    return {'n': int(r.size), 'floor_eps': floor_eps, 'overall': cmp['overall'],
            'by_type': {g: {'n': v['n'], 'layer1': v['layer1']['log_type'],
                            'layer3': v['layer3']['log_type'],
                            'layer3_floor': v['layer3_floor']['log_type']}
                        for g, v in cmp['by_type'].items()}}


def stage_run(args):
    c = load(args.cache)
    L2, res = c['L2'], c['res']
    t0 = time.perf_counter()
    c0 = time.process_time()
    if args.mode == 'plain':
        import multiprocessing as mp
        rows_by = Se._block_rows(L2, res)
        blocks = [b.block for b in L2.blocks if (b.uncertain.size or rows_by.get(b.block))
                  and b.reps.size <= args.plain_max_people]
        blocks.sort(key=lambda b: -L2.blocks[b].reps.size * max(L2.blocks[b].uncertain.size, 1))
        _G.update(L2=L2, res=res, rows=rows_by, tl=args.time_limit)
        with mp.get_context('fork').Pool(args.procs) as pool:
            brs = pool.map(_plain_block, blocks, chunksize=1)
        post = res.post.copy()
        method = np.zeros(post.shape[0], dtype=np.int8)
        for br in brs:
            for r, p in br['pair_post'].items():
                post[r] = p
                method[r] = 1
        sec = [br['seconds'] for br in brs]
        info = {'n_blocks': len(brs), 'search_cpu_seconds': float(np.sum(sec)),
                'approximate': int(sum(br['approximate'] for br in brs)),
                'blocks_over_10s': int(sum(s > 10 for s in sec))}
    else:
        D3 = Dn.infer_pedigrees_dense(
            L2, res, max_people=args.max_people, max_uncertain=args.max_uncertain,
            window_people=args.window_people, cousin_fallback=not args.no_fallback,
            fallback_evidence=args.fallback_evidence,
            rounds=args.rounds, block_time_limit=args.time_limit,
            window_time_limit=args.window_time_limit, procs=args.procs,
            keep_partitions=False, verbose=True, individuals=c['inp'].individuals)
        post, method = D3.post, D3.method
        s = D3.summary()
        bsec = s.get('seconds_total', 0.0)
        info = {'summary': s, 'search_cpu_seconds': float(bsec + s['window_seconds_total']),
                'method': D3.method_counts(), 'rounds': D3.rounds}
    wall = time.perf_counter() - t0
    rows = np.flatnonzero(method != 0)
    out = {'cache': args.cache, 'name': args.name, 'mode': args.mode, 'args': vars(args),
           'n_people': int(L2.n), 'n_pairs': int(res.post.shape[0]),
           'wall_seconds': wall, 'main_cpu_seconds': time.process_time() - c0,
           'peak_rss_gb_main': _rss_gb(), 'info': info,
           'method_counts': {m: int((method == k).sum()) for k, m in enumerate(Dn.METHODS)},
           'score_searched': score(res, post, c['truth_class'], rows, args.floor),
           'score_all': score(res, post, c['truth_class'], np.arange(post.shape[0]),
                              args.floor)}
    for k, m in enumerate(Dn.METHODS):
        r = np.flatnonzero(method == k)
        if r.size:
            out['score_' + m] = score(res, post, c['truth_class'], r, args.floor)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'run_%s.json' % args.name), 'w') as f:
        json.dump(out, f, indent=1, default=float)
    np.savez_compressed(os.path.join(args.out, 'rows_%s.npz' % args.name), post3=post,
                        method=method, codes=np.array(res.codes))
    o = out['score_all']['overall']
    print(json.dumps({'wall': wall, 'methods': out['method_counts'],
                      'log_score_L1': o['layer1']['log_score_clip'],
                      'log_score_L3': o['layer3']['log_score_clip'],
                      'ece_L1': o['layer1']['ece_top1'], 'ece_L3': o['layer3']['ece_top1']},
                     default=float), flush=True)


_G = {}


def _plain_block(b):
    br = Se.search_block(_G['L2'], _G['res'], b, rows=_G['rows'].get(b, []),
                         time_limit=_G['tl'])
    return {'pair_post': br.pair_post, 'seconds': br.stats['seconds'],
            'approximate': bool(br.approximate)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('profile')
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--per-class', type=int, default=5)
    p.add_argument('--time-limit', type=float, default=20.0)
    p.add_argument('--max-people', type=int, default=3000,
                   help='size classes starting above this are counted, not searched')
    r = sub.add_parser('run')
    r.add_argument('--cache', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--name', required=True)
    r.add_argument('--mode', choices=['plain', 'dense'], default='dense')
    r.add_argument('--procs', type=int, default=4)
    r.add_argument('--time-limit', type=float, default=20.0)
    r.add_argument('--window-time-limit', type=float, default=5.0)
    r.add_argument('--window-people', type=int, default=Dn.DEFAULT_WINDOW_PEOPLE)
    r.add_argument('--max-people', type=int, default=Dn.DEFAULT_MAX_PEOPLE)
    r.add_argument('--max-uncertain', type=int, default=Dn.DEFAULT_MAX_UNCERTAIN)
    r.add_argument('--rounds', type=int, default=1)
    r.add_argument('--no-fallback', action='store_true')
    r.add_argument('--fallback-evidence', choices=['flat', 'keep'], default='flat')
    r.add_argument('--plain-max-people', type=int, default=10 ** 9,
                   help='plain mode: larger blocks keep layer 1 (the search setup is '
                        'quadratic in a block\'s people)')
    r.add_argument('--floor', type=float, default=0.5,
                   help='the floored layer 3 mixes in layer 1 with this weight (checkpoint 2)')
    args = ap.parse_args(argv)
    if args.stage == 'profile':
        stage_profile(args)
    else:
        stage_run(args)


if __name__ == '__main__':
    main()
