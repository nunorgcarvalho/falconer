"""The pre-filter of layer 1 (`pairs.prefilter`): what it drops, what it saves, and whether
layer 1 and layer 3 change on the pairs it keeps.

Reads a cache written by `check_density.py --cache` (simulated data only).  Stages:

slim      keep only the input and the truth of a cache (`slim_<name>.pkl`), so that the peak
          memory of a layer-1 run is layer 1's, not the cache's
cutoff    per true degree, the fraction of listed pairs below each kinship threshold, and the
          model's probability of passing (library `p_included` for the explicit degrees,
          the Hill and Weir spread of `distant` for degrees beyond)
run       layer 1 with `--min-kinship` (0: off), then layers 2 and 3 with the dense driver;
          CPU time and peak memory of layer 1, the result's posteriors (`l1_<name>.npz`,
          `l3_<name>.npz`) and a summary (`run_<name>.json`)
compare   two runs (off and on) on the rows both scored: layer 1 and layer 3 (floored as
          checkpoint 2) log score, ECE, top-1 and ruled-out pairs, overall and for the
          degrees through d_max; and the dropped fraction per true degree

    python ped_impute/sim/check_prefilter.py slim --cache CACHE --out SLIM
    python ped_impute/sim/check_prefilter.py cutoff --slim SLIM --out DIR
    python ped_impute/sim/check_prefilter.py run --slim SLIM --out DIR --name NAME \
        --min-kinship X [--procs 4] [--n-iter 60] [--no-layer3]
    python ped_impute/sim/check_prefilter.py compare --slim SLIM --out DIR --off NAME --on NAME
"""
import argparse
import json
import os
import pickle
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from falconer.ped_impute import dense as Dn          # noqa: E402
from falconer.ped_impute import distant as Di        # noqa: E402
from falconer.ped_impute import library as Lb        # noqa: E402
from falconer.ped_impute import pairs as Pa          # noqa: E402
from falconer.ped_impute import skeleton as Sk       # noqa: E402
from falconer.ped_impute import types as T           # noqa: E402
from falconer.ped_impute import validate as V        # noqa: E402

CUTS = (0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.004, 0.005)
MAX_DEGREE = 12


def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def _load_slim(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def stage_slim(args):
    with open(args.cache, 'rb') as f:
        c = pickle.load(f)
    with open(args.out, 'wb') as f:
        pickle.dump({'inp': c['inp'], 'truth': c['truth'], 'spec': c.get('spec')}, f)
    print('wrote', args.out, 'rows', len(c['inp'].pair_summary['id1']))


def _degrees(truth):
    deg = np.asarray(truth['degree']).astype(int)
    code = np.asarray(truth['code']).astype(str)
    deg = np.where(code == 'UN', 99, deg)
    return deg, code


def stage_cutoff(args):
    s = _load_slim(args.slim)
    inp, truth = s['inp'], s['truth']
    kin = Pa.row_kinship(inp.pair_summary)
    deg, code = _degrees(truth)
    out = {'n_rows': int(kin.size), 'cuts': list(CUTS), 'by_degree': {}, 'model': {}}
    for d in sorted(set(deg.tolist())):
        sel = deg == d
        out['by_degree'][str(d)] = {
            'n': int(sel.sum()), 'complex': int((sel & (code == 'CX')).sum()),
            'dropped': [float((kin[sel] < x).mean()) for x in CUTS],
            'quantiles': dict(zip(('0.001', '0.01', '0.05', '0.5'),
                                  np.quantile(kin[sel], [0.001, 0.01, 0.05, 0.5]).tolist()))}
    out['kept_all'] = [float((kin >= x).mean()) for x in CUTS]
    # the model's P(pass | listed, degree): library degree classes (count model)
    ep = next(iter(inp.profiles.values()))
    lib = Lb.load(ep)
    for c in lib.codes:
        if T.is_degree_class(c):
            out['model'][c] = [lib.p_included(c, 'kinship>=%g' % x) / lib.p_listed(c)
                               for x in CUTS]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'cutoff.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def stage_run(args):
    s = _load_slim(args.slim)
    inp = s['inp']
    rss0 = _rss_gb()
    t0, c0 = time.perf_counter(), time.process_time()
    res = Pa.infer_pairs(inp, n_iter=args.n_iter, min_kinship=args.min_kinship or None)
    out = {'name': args.name, 'min_kinship': args.min_kinship, 'n_input': int(res.n_input),
           'n_scored': int(res.post.shape[0]),
           'layer1_wall': time.perf_counter() - t0,
           'layer1_cpu_main': time.process_time() - c0,
           'layer1_cpu_children': None, 'rss_after_load_gb': rss0,
           'peak_rss_after_layer1_gb': _rss_gb(),
           'rates': {k: float(v) for k, v in res.params.rates.items()},
           'iterations': len(res.history)}
    ch = resource.getrusage(resource.RUSAGE_CHILDREN)
    out['layer1_cpu_children'] = ch.ru_utime + ch.ru_stime
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, 'l1_%s.npz' % args.name), post=res.post,
                        rows=res.rows, codes=np.array(res.codes))
    print(json.dumps(out, default=float), flush=True)
    if not args.no_layer3:
        t1, c1 = time.perf_counter(), time.process_time()
        L2 = Sk.build(res, inp.individuals)
        D3 = Dn.infer_pedigrees_dense(L2, res, procs=args.procs, keep_partitions=False,
                                      individuals=inp.individuals)
        sm = D3.summary()
        out.update({'layer23_wall': time.perf_counter() - t1,
                    'layer23_cpu_main': time.process_time() - c1,
                    'layer3_search_cpu': float(sm.get('seconds_total', 0.0)
                                               + sm.get('window_seconds_total', 0.0)),
                    'method_counts': D3.method_counts(),
                    'peak_rss_total_gb': _rss_gb()})
        np.savez_compressed(os.path.join(args.out, 'l3_%s.npz' % args.name), post=D3.post,
                            method=D3.method)
    with open(os.path.join(args.out, 'run_%s.json' % args.name), 'w') as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out, default=float), flush=True)


def _scores(P, Y, codes, d_mask):
    """Overall and through-d_max metrics (log score clipped at 1e-6, ECE, top-1, ruled out)."""
    out = {}
    for name, m in (('all', np.ones(Y.size, bool)), ('deg_le_dmax', d_mask)):
        if not m.any():
            continue
        met = V.metrics(P[m], Y[m], codes)
        p_true = P[m][np.arange(m.sum()), Y[m]]
        out[name] = {'n': int(m.sum()), 'log_score': float(np.log(np.maximum(p_true,
                                                                               1e-6)).mean()),
                     'ece': met.get('ece_top1'), 'top1': met.get('top1'),
                     'ruled_out': int((p_true < 1e-6).sum())}
    return out


def stage_compare(args):
    s = _load_slim(args.slim)
    truth = s['truth']
    deg, _ = _degrees(truth)
    off = np.load(os.path.join(args.out, 'l1_%s.npz' % args.off), allow_pickle=True)
    on = np.load(os.path.join(args.out, 'l1_%s.npz' % args.on), allow_pickle=True)
    codes = [str(c) for c in off['codes']]
    assert codes == [str(c) for c in on['codes']]
    d_max = int(max(T.degree_array(codes)))
    tc = V.scored_truth(truth, d_max, MAX_DEGREE)
    col = {c: q for q, c in enumerate(codes)}
    r_off, r_on = np.asarray(off['rows']), np.asarray(on['rows'])
    common = np.intersect1d(r_on, r_off)
    i_off = np.searchsorted(r_off, common)
    i_on = np.searchsorted(r_on, common)
    ok = np.array([t in col for t in tc[common]])
    common, i_off, i_on = common[ok], i_off[ok], i_on[ok]
    Y = np.array([col[t] for t in tc[common]])
    dm = (deg[common] >= 0) & (deg[common] <= d_max)
    out = {'off': args.off, 'on': args.on, 'd_max': d_max, 'n_off': int(r_off.size),
           'n_on': int(r_on.size), 'n_common': int(common.size),
           'dropped_by_degree': {}}
    allrows = r_off
    dropped = np.setdiff1d(allrows, r_on)
    for d in list(range(0, MAX_DEGREE + 1)) + [99]:
        n = int((deg[allrows] == d).sum())
        if n:
            out['dropped_by_degree'][str(d)] = {
                'n': n, 'dropped': int((deg[dropped] == d).sum()),
                'fraction': float((deg[dropped] == d).sum() / n)}
    da = deg[allrows]
    le12 = (da >= 1) & (da <= MAX_DEGREE)
    out['dropped_fraction_deg_le12'] = float(np.isin(allrows[le12], dropped).mean())
    out['dropped_fraction_deg_le_dmax'] = float(
        np.isin(allrows[(da >= 1) & (da <= d_max)], dropped).mean())
    out['dropped_fraction_complex'] = float(np.isin(allrows[da < 0], dropped).mean()) \
        if (da < 0).any() else None
    # what the dropped pairs of degree <= d_max carried in the run without the filter
    lost = {}
    for d in range(1, d_max + 1):
        rr = dropped[deg[dropped] == d]
        rr = rr[np.array([tc[r] in col for r in rr], bool)] if rr.size else rr
        if rr.size:
            ii = np.searchsorted(r_off, rr)
            yy = np.array([col[t] for t in tc[rr]])
            P = off['post'][ii]
            lost[str(d)] = {'n': int(rr.size),
                            'mean_p_true_off': float(P[np.arange(rr.size), yy].mean()),
                            'top1_off': float((P.argmax(axis=1) == yy).mean()),
                            'mean_p_ds_un_off': float(P[:, [col[c] for c in ('DS', 'UN')
                                                          if c in col]].sum(axis=1).mean())}
    out['dropped_deg_le_dmax_in_off_run'] = lost
    out['layer1'] = {'off': _scores(off['post'][i_off], Y, codes, dm),
                     'on': _scores(on['post'][i_on], Y, codes, dm)}
    p_off = os.path.join(args.out, 'l3_%s.npz' % args.off)
    p_on = os.path.join(args.out, 'l3_%s.npz' % args.on)
    if os.path.exists(p_off) and os.path.exists(p_on):
        a, b = np.load(p_off), np.load(p_on)
        P3a, P3b = a['post'][i_off], b['post'][i_on]
        F3a = V.mix(P3a, off['post'][i_off], args.floor)
        F3b = V.mix(P3b, on['post'][i_on], args.floor)
        searched = (a['method'][i_off] != 0) | (b['method'][i_on] != 0)
        out['layer3'] = {'off': _scores(P3a, Y, codes, dm), 'on': _scores(P3b, Y, codes, dm)}
        out['layer3_floor'] = {'off': _scores(F3a, Y, codes, dm),
                               'on': _scores(F3b, Y, codes, dm)}
        out['layer3_floor_searched'] = {
            'off': _scores(F3a[searched], Y[searched], codes, dm[searched]),
            'on': _scores(F3b[searched], Y[searched], codes, dm[searched])}
    for n in (args.off, args.on):
        p = os.path.join(args.out, 'run_%s.json' % n)
        if os.path.exists(p):
            with open(p) as f:
                out['run_' + n] = json.load(f)
    with open(os.path.join(args.out, 'compare_%s_%s.json' % (args.off, args.on)), 'w') as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('slim')
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('cutoff')
    p.add_argument('--slim', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('run')
    p.add_argument('--slim', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--min-kinship', type=float, default=0.0)
    p.add_argument('--procs', type=int, default=4)
    p.add_argument('--n-iter', type=int, default=60)
    p.add_argument('--no-layer3', action='store_true')
    p = sub.add_parser('compare')
    p.add_argument('--slim', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--off', required=True)
    p.add_argument('--on', required=True)
    p.add_argument('--floor', type=float, default=0.5)
    args = ap.parse_args(argv)
    {'slim': stage_slim, 'cutoff': stage_cutoff, 'run': stage_run,
     'compare': stage_compare}[args.stage](args)


if __name__ == '__main__':
    main()
