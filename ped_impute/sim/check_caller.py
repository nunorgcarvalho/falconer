"""Real-caller calibration of pedImpute's layer 1 on simulated called segments (task: real-caller
calibration, routes A and B).  Simulated data only; aggregates only.

Input: a run of `fam_impute/bench/hapibd_errors.py` (hap-IBD at the pipeline's 4 cM settings on
popstatgensim genotypes, with phase switch errors per condition: `clean`, `ph1`, `ph3`), whose
work directory holds the called segments per condition, the exact segments (`truth.npz`), the
genetic map and the build record.

Stages:

  truth   rebuild the population and cohort of the run (same profile, seed and scale; run it
          with the popstatgensim commit of the build record on PYTHONPATH) and write the true
          relationship of every pair with a true or called segment (`<out>/pairs_truth.npz`: cohort
          rows, code, degree, kinship) plus sex and birth years.  The check that the pedigree
          is the run's: true parent-offspring pairs cover nearly all of the genome in
          `truth.npz`.
  eval    per condition, layer 1 (`pairs.infer_pairs`, every sample value learned) on the
          pairs' statistics in four arms:
            truth   exact segments (what the library was fitted on)
            exact   the called segments, library as it is
            crude   the called segments with `segments.CRUDE_ADAPTER` (route A)
            caller  the called segments with the caller model fitted by `learn.fit_caller` on
                    the true parent-offspring and full-sibling pairs (route B)
          and the call rates by true class: PO, FS, HS, GP, AV (type level), degree 2 and 3,
          degree classes 4 to 6 (degree level).  Writes `<out>/caller_<cond>.json`.

    python ped_impute/sim/check_caller.py truth --work W --out O [--pop ukb --seed 1 --scale 0.5]
    python ped_impute/sim/check_caller.py eval --work W --out O --cond ph1
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, os.path.join(ROOT, 'fam_impute', 'bench')):
    if p not in sys.path:
        sys.path.insert(0, p)

PO, FS, HS, GP, AV = 'u1v0a1', 'u1v1a2', 'u1v1a1', 'u2v0a1', 'u2v1a2'
TYPE_CLASSES = {'PO': (PO, 'u0v1a1'), 'FS': (FS,), 'HS': (HS,), 'GP': (GP, 'u0v2a1'),
                'AV': (AV, 'u1v2a2')}


def log(*a):
    print('[%s]' % time.strftime('%H:%M:%S'), *a, flush=True)


def stage_truth(a):
    import hapibd_errors as HB
    from popstatgensim.cohort import relatedness as R
    t0 = time.time()
    pop, idx, rec, _ = HB.simulate(a.pop, a.seed, 'pinned', None, a.scale)
    n = idx.size
    tr = np.load(os.path.join(a.work, 'truth.npz'))
    if int(tr['n']) != n:
        raise SystemExit('cohort size %d differs from the run (%d)' % (n, int(tr['n'])))
    mp = dict(np.load(os.path.join(a.work, 'map.npz')))
    pairs = {(int(i), int(j)) for i, j in zip(tr['i'].tolist(), tr['j'].tolist())}
    for cond in a.cond.split(','):
        c = HB._read_calls(a.work, cond, mp)
        pairs |= set(zip(c['i'].tolist(), c['j'].tolist()))
    pi = np.array(sorted(pairs), dtype=np.int64)
    t = R.pair_types(pop.pedigree, idx[pi[:, 0]], idx[pi[:, 1]])
    ind = pop.individuals
    out = dict(i=pi[:, 0], j=pi[:, 1], code=np.asarray(t['code']).astype(str),
               degree=np.asarray(t['degree'], np.int64), kinship=np.asarray(t['kinship'], float),
               sex=np.asarray(ind.sex)[idx].astype(np.int8),
               birth_year=np.asarray(ind.attrs['birth_year'], float)[idx], n=n)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'pairs_truth.npz'), **out)
    # the pedigree check: true PO pairs' exact coverage
    po = np.isin(out['code'], ['u1v0a1', 'u0v1a1'])
    key = {(int(i), int(j)): q for q, (i, j) in enumerate(pi.tolist())}
    cov = np.zeros(pi.shape[0])
    for i, j, s, e in zip(tr['i'].tolist(), tr['j'].tolist(), tr['s'].tolist(), tr['e'].tolist()):
        cov[key[(i, j)]] += e - s
    gcm = float(np.sum(mp['chrom_cm']))
    log('truth: %d pairs, %d PO (mean exact haplotype cM over the genome %.3f), %d FS (%.0f s)'
        % (pi.shape[0], po.sum(), cov[po].mean() / gcm if po.any() else float('nan'),
           int((out['code'] == FS).sum()), time.time() - t0))


def _segments_table(seg, n):
    """A pedImpute `segments` table from bench rows (i < j cohort rows, cM)."""
    ids = np.array(['s%05d' % k for k in range(n)])
    return {'id1': ids[seg['i']], 'id2': ids[seg['j']], 'hap1': seg['hi'].astype(np.int64),
            'hap2': seg['hj'].astype(np.int64), 'chrom': (seg['chrom'] + 1).astype(str),
            'start_cm': seg['s'].astype(float), 'end_cm': seg['e'].astype(float),
            'start_bp': np.zeros(seg['i'].size, np.int64), 'end_bp': np.zeros(seg['i'].size, np.int64),
            'ibd_type': np.full(seg['i'].size, -1, np.int64), 'p_ibd': np.ones(seg['i'].size)}, ids


def _rates(res, truth_code, truth_deg):
    from falconer.ped_impute import types as T
    codes = np.array(res.codes)
    top = codes[res.post.argmax(1)]
    deg = np.array([T.degree(c) if T.degree(c) is not None else -1 for c in codes])[res.post.argmax(1)]
    out = {}
    for name, cc in TYPE_CLASSES.items():
        s = np.isin(truth_code, cc)
        if s.any():
            out[name] = dict(n=int(s.sum()), call_rate=round(float(np.isin(top[s], cc).mean()), 4),
                             degree_rate=round(float((deg[s] == T.degree(cc[0])).mean()), 4))
    for d in range(2, 7):
        s = truth_deg == d
        if s.any():
            out['deg%d' % d] = dict(n=int(s.sum()), degree_rate=round(float((deg[s] == d).mean()), 4),
                                    within_one=round(float((np.abs(deg[s] - d) <= 1).mean()), 4))
    s = (truth_deg < 0) | (truth_deg > 6)
    if s.any():
        out['beyond6_or_unrelated'] = dict(n=int(s.sum()),
                                           called_le3=round(float(((deg[s] >= 0) & (deg[s] <= 3)).mean()), 4))
    return out


def stage_eval(a):
    import hapibd_errors as HB
    from falconer.ped_impute import learn as Le, library as Lb, pairs as Pa, schema as S
    from falconer.ped_impute import segments as G
    os.makedirs(a.out, exist_ok=True)
    pt = dict(np.load(os.path.join(a.out, 'pairs_truth.npz')))
    n = int(pt['n'])
    mp = dict(np.load(os.path.join(a.work, 'map.npz')))
    gcm = float(np.sum(mp['chrom_cm']))
    tr = dict(np.load(os.path.join(a.work, 'truth.npz')))
    tr = {'i': tr['i'], 'j': tr['j'], 'hi': tr['hi'], 'hj': tr['hj'], 'chrom': tr['chrom'],
          's': tr['s'], 'e': tr['e']}
    keep = (tr['e'] - tr['s']) >= a.min_cm               # exact segments at the threshold
    tr = {k: v[keep] for k, v in tr.items()}
    calls = HB._read_calls(a.work, a.cond, mp)
    ids = np.array(['s%05d' % k for k in range(n)])
    individuals = {'iid': ids, 'sex': S.sex_int8_to_names(pt['sex']),
                   'birth_year': np.floor(pt['birth_year'])}
    key = {(int(i), int(j)): q for q, (i, j) in enumerate(zip(pt['i'].tolist(), pt['j'].tolist()))}
    prof = S.EvidenceProfile(tool='hap-ibd', mode='segments', min_cm=a.min_cm,
                             map='popstatgensim human_like (sex-averaged)',
                             inclusion_rule='haplotype segments of at least %g cM' % a.min_cm)
    lib = Lb.load(prof)
    info = {'work': a.work, 'cond': a.cond, 'cohort': n, 'genome_cm': gcm, 'arms': {}}

    def summ(seg, **kw):
        t, _ = _segments_table(seg, n)
        return G.summarize_pairs(t, gcm, profile='segments', **kw)

    def truth_of(ps):
        q = np.array([key[(int(x[1:]), int(y[1:]))] for x, y in zip(ps['id1'], ps['id2'])])
        return pt['code'][q], pt['degree'][q]

    S_ = {'truth': summ(tr), 'exact': summ(calls)}
    S_['crude'] = summ(calls, **G.CRUDE_ADAPTER)
    # the caller model, fitted on the true PO and FS pairs among the calls
    ps = S_['exact']
    tc, _ = truth_of(ps)
    cert = np.flatnonzero(np.isin(tc, ['u1v0a1', 'u0v1a1', FS]))
    data = {k: np.asarray(ps[k], float)[cert] for k in ('ibd1', 'ibd2', 'n_seg_merged')}
    codes = np.where(tc[cert] == FS, FS, PO)
    t0 = time.time()
    fit = Le.fit_caller(lib, data, codes)
    nu = fit.nuisance()
    info['caller_fit'] = dict(fit.to_dict(), seconds=round(time.time() - t0, 1))
    log('caller fit', {k: (round(v, 4), round(fit.se[k], 4)) for k, v in fit.values.items()})
    for rel, c in (('PO', PO), ('FS', FS)):
        s = codes == c
        w = lib.caller_intensity({k: v[s] for k, v in data.items()}, c, nu)
        info.setdefault('fragmented', {})[rel] = dict(
            n=int(s.sum()), share_w_gt2=round(float((w > 2).mean()), 4),
            share_w_gt4=round(float((w > 4).mean()), 4))
    for arm in a.arms.split(','):
        src = 'exact' if arm == 'caller' else arm
        p_s = S_[src]
        inp = S.PedInput(individuals=individuals, profiles={'segments': prof},
                         universe={'iid': ids}, pair_summary=p_s).validate()
        t0 = time.time()
        res = Pa.infer_pairs(inp, params={'nuisance': dict(nu)} if arm == 'caller' else None)
        code, deg = truth_of({k: p_s[k][res.rows] for k in ('id1', 'id2')})
        info['arms'][arm] = dict(rows=int(res.post.shape[0]), seconds=round(time.time() - t0, 1),
                                 rates=_rates(res, code, deg))
        log(arm, json.dumps(info['arms'][arm]['rates']))
        # summary means of the true PO and FS pairs (aggregates)
        c_all, _ = truth_of(p_s)
        info['arms'][arm]['means'] = {
            rel: {k: round(float(np.mean(np.asarray(p_s[k], float)[np.isin(c_all, cc)])), 4)
                  for k in ('ibd1', 'ibd2', 'n_seg_merged')}
            for rel, cc in (('PO', TYPE_CLASSES['PO']), ('FS', (FS,)))}
    path = os.path.join(a.out, 'caller_%s.json' % a.cond)
    json.dump(info, open(path, 'w'), indent=1, default=str)
    log('wrote', path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    t = sub.add_parser('truth')
    t.add_argument('--work', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--pop', default='ukb')
    t.add_argument('--seed', type=int, default=1)
    t.add_argument('--scale', type=float, default=0.5)
    t.add_argument('--cond', default='clean,ph1,ph3')
    e = sub.add_parser('eval')
    e.add_argument('--work', required=True)
    e.add_argument('--cond', default='ph1')
    e.add_argument('--out', required=True)
    e.add_argument('--min-cm', type=float, default=4.0)
    e.add_argument('--arms', default='truth,exact,crude,caller')
    a = ap.parse_args()
    stage_truth(a) if a.stage == 'truth' else stage_eval(a)


if __name__ == '__main__':
    main()
