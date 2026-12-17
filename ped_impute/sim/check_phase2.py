"""Effect of pedImpute's Phase 2 approximations against the exact path, on the simulated cohort of
`check_mates.py` (simulated data only; aggregates in the report).

The approximations, each with its switch (default in brackets):

    block_cut   Tarjan block-cut decomposition of blocks over budget before windowing
                (`dense_kw['block_cut']`, on)
    adaptive    block-adaptive margin of the pairwise search (`search_delta='adaptive'`, on;
                with mate terms it falls back to the exact margin `DEFAULT_SEARCH_DELTA`)
    icm         coordinate ascent for the side term past `max_exact_free` free relatives
                (`MultiwayParams.max_exact_free`, 4; None is exact)
    skip        the deg4-6 age-mixture skip in layer 1 (`pairs.SKIP_AGE_MIX_IBD1`, 0.12; None
                is exact)
    cfloor      candidate floor of the search (`cand_floor`, 1e-8 = exact; 1e-5 is the fast mode)
    strat       source-stratified calibration of the reported marginals
                (`assemble(stratified=...)`, off)

Arms: 'exact' (all off), 'default' (the shipped defaults), one arm per approximation with only
that one on, and 'all' (every approximation on, cfloor and strat included).  Arms named with the
suffix '_nm' run without mate terms (so that 'adaptive_nm' against 'exact_nm' measures the
adaptive margin, which mate terms switch off).

    layer1  layers 1 and 2 with the skip off and on (`res_exact.pkl`, `res_skip.pkl`)
    run     layer 3 and the outputs for one or more arms (`arm_<name>.pkl`, `arm_<name>.json`)
    report  every arm against its exact reference: pair marginals (largest and mean absolute
            change of `p` and `p_layer3`, pairs whose top type changes, top-type accuracy
            against the truth), kept-pedigree weights (`check_mates.weight_change`), co-parent
            posteriors by truth group (true co-parents through a sampled or a latent offspring,
            not co-parents) and their largest change, timings  -> report.json

    python ped_impute/sim/check_phase2.py layer1 --cache DIR --out DIR
    python ped_impute/sim/check_phase2.py run --cache DIR --out DIR --arms exact,default [--procs 4]
    python ped_impute/sim/check_phase2.py report --cache DIR --out DIR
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
from falconer.ped_impute import segments as G             # noqa: E402
from falconer.ped_impute import skeleton as Sk            # noqa: E402

import check_mates as CMt                                  # noqa: E402

EXACT = dict(block_cut=False, adaptive=False, icm=False, skip=False, cfloor=False, strat=False)
DEFAULT = dict(block_cut=True, adaptive=True, icm=True, skip=True, cfloor=False, strat=False)
ALL = {k: True for k in EXACT}


def arm_settings(name):
    base = name[:-3] if name.endswith('_nm') else name
    if base == 'exact':
        s = dict(EXACT)
    elif base == 'default':
        s = dict(DEFAULT)
    elif base == 'all':
        s = dict(ALL)
    elif base in EXACT:
        s = dict(EXACT, **{base: True})
    else:
        raise ValueError('unknown arm %r' % name)
    s['mates'] = not name.endswith('_nm')
    return s


def reference_of(name):
    return 'exact_nm' if name.endswith('_nm') else 'exact'


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def load_cache(d):
    with open(os.path.join(d, 'cache.pkl'), 'rb') as f:
        return pickle.load(f)


def stage_layer1(a):
    c = load_cache(a.cache)
    inp = c['inp']
    os.makedirs(a.out, exist_ok=True)
    info = {}
    for tag, skip in (('exact', None), ('skip', Pa.SKIP_AGE_MIX_IBD1)):
        old = Pa.SKIP_AGE_MIX_IBD1
        Pa.SKIP_AGE_MIX_IBD1 = skip
        try:
            t0 = time.time()
            res = Pa.infer_pairs(inp, min_kinship=None, n_iter=60)
            t1 = time.time()
            L2 = Sk.build(res, inp.individuals)
            t2 = time.time()
        finally:
            Pa.SKIP_AGE_MIX_IBD1 = old
        info[tag] = {'layer1_s': t1 - t0, 'layer2_s': t2 - t1, 'rows': int(res.post.shape[0]),
                     'blocks': len(L2.blocks)}
        with open(os.path.join(a.out, 'res_%s.pkl' % tag), 'wb') as f:
            pickle.dump({'res': res, 'L2': L2}, f)
        log('layer 1 %s: %s' % (tag, json.dumps(info[tag])))
    with open(os.path.join(a.out, 'layer1.json'), 'w') as f:
        json.dump(info, f, indent=1)


def stage_run(a):
    c = load_cache(a.cache)
    inp = c['inp']
    ids = inp.individuals['iid']
    for name in a.arms.split(','):
        s = arm_settings(name)
        with open(os.path.join(a.out, 'res_%s.pkl' % ('skip' if s['skip'] else 'exact')),
                  'rb') as f:
            d = pickle.load(f)
        res, L2 = d['res'], d['L2']
        params = MW.MultiwayParams(terms=MW.TERMS,
                                   max_exact_free=MW.MAX_EXACT_FREE if s['icm'] else None)
        mw = MW.Multiway(G.SegmentIndex(inp.segments), ids, params,
                         min_cm=c['args']['min_cm'], genome_cm=c['genome_cm'])
        me = Mt.MateEvidence.from_input(inp, Mt.MateParams()) if s['mates'] else None
        dkw = {'procs': a.procs, 'block_cut': s['block_cut'],
               'block_time_limit': a.block_time_limit, 'window_time_limit': a.window_time_limit}
        skw = {'cand_floor': 1e-5} if s['cfloor'] else {}
        t0 = time.time()
        L3 = MW.infer_pedigrees(L2, res, mw, mates=me, dense_kw=dkw,
                                search_delta='adaptive' if s['adaptive']
                                else MW.DEFAULT_SEARCH_DELTA, **skw)
        t1 = time.time()
        me_out = me if me is not None else Mt.MateEvidence.from_input(inp, Mt.MateParams())
        r = O.assemble(res, L2, L3, individuals=inp.individuals, mates=me_out,
                       stratified=s['strat'])
        t2 = time.time()
        dn = L3.params.get('dense', {}) if isinstance(L3.params, dict) else {}
        rounds = dn.get('rounds_stats') or dn.get('round_stats') or []
        meta = {'arm': name, 'settings': s, 'layer3_s': t1 - t0, 'assemble_s': t2 - t1,
                'diagnostics': {k: r.diagnostics[k] for k in
                                ('n_split_blocks', 'n_windowed_blocks', 'n_unsearched_blocks',
                                 'n_joint_truncated_blocks', 'joint_listed_mass_min')
                                if k in r.diagnostics},
                'dense': {k: v for k, v in dn.items()
                          if isinstance(v, (int, float, str, bool)) or v is None},
                'n_approximate_blocks': int(sum(bool(br.approximate)
                                                for br in L3.blocks.values()))}
        if isinstance(rounds, list) and rounds:
            meta['round_stats'] = [{k: v for k, v in rs.items()
                                    if isinstance(v, (int, float, str, bool))}
                                   for rs in rounds if isinstance(rs, dict)]
        with open(os.path.join(a.out, 'arm_%s.pkl' % name), 'wb') as f:
            pickle.dump(r, f)
        with open(os.path.join(a.out, 'arm_%s.json' % name), 'w') as f:
            json.dump(meta, f, indent=1, default=float)
        log('%s: layer 3 %.0fs, assemble %.0fs %s' % (name, t1 - t0, t2 - t1,
                                                     json.dumps(meta['diagnostics'])))


def _pair_frame(r):
    """{(id1, id2): {type: (p, p_layer3)}} of a result's pairs table."""
    t = r.pairs
    out = {}
    for i, j, ty, p, p3 in zip(t['id1'].tolist(), t['id2'].tolist(), t['type'].tolist(),
                               t['p'].tolist(), t['p_layer3'].tolist()):
        out.setdefault((i, j), {})[ty] = (p, p3)
    return out


def _top(d, k):
    return max(d.items(), key=lambda kv: kv[1][k])[0]


def compare_pairs(r, ref, truth):
    a, b = _pair_frame(r), _pair_frame(ref)
    keys = set(a) & set(b)
    dp, dp3, flips, flips3 = [], [], 0, 0
    acc = {'arm': 0, 'ref': 0, 'n': 0}
    for k in keys:
        x, y = a[k], b[k]
        tys = set(x) | set(y)
        dp.append(max(abs(x.get(t, (0.0, 0.0))[0] - y.get(t, (0.0, 0.0))[0]) for t in tys))
        dp3.append(max(abs(x.get(t, (0.0, 0.0))[1] - y.get(t, (0.0, 0.0))[1]) for t in tys))
        tx, ty_ = _top(x, 0), _top(y, 0)
        flips += tx != ty_
        flips3 += _top(x, 1) != _top(y, 1)
        if k in truth:
            acc['n'] += 1
            acc['arm'] += tx == truth[k]
            acc['ref'] += ty_ == truth[k]
    dp, dp3 = np.array(dp or [0.0]), np.array(dp3 or [0.0])
    return {'n_pairs': len(keys), 'n_pairs_only_arm': len(set(a) - set(b)),
            'n_pairs_only_ref': len(set(b) - set(a)),
            'max_abs_dp': float(dp.max()), 'mean_abs_dp': float(dp.mean()),
            'n_dp_gt_0.01': int((dp > 0.01).sum()), 'n_dp_gt_0.1': int((dp > 0.1).sum()),
            'max_abs_dp_layer3': float(dp3.max()), 'mean_abs_dp_layer3': float(dp3.mean()),
            'n_top_type_changed': int(flips), 'n_top_type_changed_layer3': int(flips3),
            'top_type_accuracy': {'n_true_pairs': acc['n'],
                                  'arm': acc['arm'] / acc['n'] if acc['n'] else None,
                                  'ref': acc['ref'] / acc['n'] if acc['n'] else None}}


def coparent_posteriors(r, ids):
    cop, _ = Mt.coparent_posteriors(r)           # pedigree tables, plus the windows'
    pos = {x: q for q, x in enumerate(ids.tolist())}
    pc = {}
    for (b, x, y), p in cop.items():
        k = (min(pos[x], pos[y]), max(pos[x], pos[y]))
        pc[k] = min(1.0, pc.get(k, 0.0) + p)
    return pc


def compare_coparents(pc, pc_ref, tco, blk):
    groups = {}
    keys = set(tco) | {k for k, p in pc.items() if p >= 0.01} | \
        {k for k, p in pc_ref.items() if p >= 0.01}
    for k in keys:
        if blk[k[0]] < 0 or blk[k[0]] != blk[k[1]]:
            continue
        g = ('coparent_' + tco[k]) if k in tco else 'not_coparent'
        s = groups.setdefault(g, {'n': 0, 'sum_p': 0.0, 'sum_p_ref': 0.0, 'n_correct': 0,
                                  'n_correct_ref': 0, 'max_abs_dp': 0.0, 'n_dp_gt_0.1': 0})
        p, q = pc.get(k, 0.0), pc_ref.get(k, 0.0)
        s['n'] += 1
        s['sum_p'] += p
        s['sum_p_ref'] += q
        s['n_correct'] += int((p >= 0.5) == (k in tco))
        s['n_correct_ref'] += int((q >= 0.5) == (k in tco))
        s['max_abs_dp'] = max(s['max_abs_dp'], abs(p - q))
        s['n_dp_gt_0.1'] += int(abs(p - q) > 0.1)
    for s in groups.values():
        n = s['n']
        s['mean_p'] = s.pop('sum_p') / n
        s['mean_p_ref'] = s.pop('sum_p_ref') / n
        s['accuracy'] = s.pop('n_correct') / n
        s['accuracy_ref'] = s.pop('n_correct_ref') / n
    return groups


def _suppress(groups, k=20):
    """Counts under k are reported as '<k' (aggregates only)."""
    out = {}
    for g, s in groups.items():
        if s['n'] < k:
            out[g] = {'n': '<%d' % k}
        else:
            out[g] = s
    return out


def stage_report(a):
    c = load_cache(a.cache)
    inp = c['inp']
    ids = inp.individuals['iid']
    ps = inp.pair_summary
    truth = {(i, j): t for i, j, t in zip(ps['id1'].tolist(), ps['id2'].tolist(),
                                          c['truth_code'].tolist())}
    with open(os.path.join(a.out, 'res_exact.pkl'), 'rb') as f:
        L2 = pickle.load(f)['L2']
    blk = np.asarray(L2.block_of)
    tco = CMt.true_coparents(c, np.arange(ids.size))
    arms = sorted(f[4:-4] for f in os.listdir(a.out) if f.startswith('arm_') and
                  f.endswith('.pkl'))
    res, pcs, meta = {}, {}, {}
    for name in arms:
        with open(os.path.join(a.out, 'arm_%s.pkl' % name), 'rb') as f:
            res[name] = pickle.load(f)
        with open(os.path.join(a.out, 'arm_%s.json' % name)) as f:
            meta[name] = json.load(f)
        pcs[name] = coparent_posteriors(res[name], ids)
    l1 = json.load(open(os.path.join(a.out, 'layer1.json')))
    out = {'info': c['info'], 'layer1': l1, 'arms': {}}
    for name in arms:
        ref = reference_of(name)
        e = {'settings': meta[name]['settings'], 'layer3_s': meta[name]['layer3_s'],
             'assemble_s': meta[name]['assemble_s'], 'diagnostics': meta[name]['diagnostics'],
             'n_approximate_blocks': meta[name]['n_approximate_blocks'],
             'dense': meta[name].get('dense')}
        if ref in res:
            e['vs'] = ref
            e['pairs'] = compare_pairs(res[name], res[ref], truth)
            e['weights'] = CMt.weight_change(res[name], res[ref])
            e['coparents'] = _suppress(compare_coparents(pcs[name], pcs[ref], tco, blk))
        out['arms'][name] = e
        log('%s: %s' % (name, json.dumps({k: e.get(k) for k in ('layer3_s', 'pairs', 'weights')},
                                         default=float)))
    with open(os.path.join(a.out, 'report.json'), 'w') as f:
        json.dump(out, f, indent=1, default=float)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='stage', required=True)
    for name in ('layer1', 'run', 'report'):
        s = sub.add_parser(name)
        s.add_argument('--cache', required=True, help='directory of check_mates cache.pkl')
        s.add_argument('--out', required=True)
        if name == 'run':
            s.add_argument('--arms', required=True)
            s.add_argument('--procs', type=int, default=4)
            s.add_argument('--block-time-limit', type=float, default=120.0)
            s.add_argument('--window-time-limit', type=float, default=30.0)
    a = p.parse_args(argv)
    {'layer1': stage_layer1, 'run': stage_run, 'report': stage_report}[a.stage](a)


if __name__ == '__main__':
    main()
