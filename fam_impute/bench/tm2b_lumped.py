#!/usr/bin/env python3
r"""The chain over copy configurations (TM-2b; design 4.5.3, D-0106) on TM-2's bench: how many
cap-2 fallbacks it removes, and how it compares with the exact chain where both finish.

Populations, couples and data levels as `tm2_fallback.py` (popstatgensim `vs_popstatgensim`
populations, true pedigree, a random sample of couples with a latent member and a genotyped
child; unphased, phased with the true haplotype indices and origin prior 1/2, origin).  The
mask of design 3.4.1 is on (TM-2's default).  Segments are the true ones, or called ones
(--calls all: `j0b_contradictions.call` with its 'all' model, minimum 2 cM, end jitter 0.5 cM,
one false segment per pair, switches 0.01 per cM; --calls all_tol adds the 1 cM tolerance).

Per couple and chromosome, two runs, each under a wall-time cap (--chrom-seconds):
  * exact: `trace_couple(lumped=False)`, cap 3 with the per-chromosome fallback to cap 2 (TM-2
    as it was);
  * lumped: the lumped chain alone at cap 3 (`lumped='always'`, no fallback).
The pipeline with TM-2b uses the exact chain where it finishes at cap 3, the lumped chain where
it does not and the lumped chain finishes, and the fallback otherwise; its outcome follows from
the two runs.  Where both finish at cap 3: total variation between the configuration
posteriors at each site, and log Z (lumped minus exact).  With --truth (true segments, or called
segments unphased): the weight on the true configuration, the sum of squared weights
(calibration: equal to the truth weight on average when calibrated), and the max weight, at
sites away from interval ends (`test_transmission_chain._truth_weights`).
Simulated data only; aggregates only.

    python3 fam_impute/bench/tm2b_lumped.py --pop rm --preset unphased --couples 40 --truth --out rm_u.json
    python3 fam_impute/bench/tm2b_lumped.py --report rm_u.json,rm_p.json,...
"""
import argparse
import importlib.util
import json
import os
import signal
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tm2 = _load('tm2_fallback', ('fam_impute', 'bench', 'tm2_fallback.py'))

from falconer.fam_impute.transmission import trace_couple, LabelModel, ChainOptions  # noqa: E402
from falconer.ped_impute.segments import SegmentIndex  # noqa: E402


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def _timed(seconds, fn, *a, **k):
    """(result, seconds, timed out)."""
    old = signal.signal(signal.SIGALRM, _alarm)
    t = time.time()
    try:
        if seconds:
            signal.setitimer(signal.ITIMER_REAL, float(seconds))
        return fn(*a, **k), time.time() - t, False
    except _Timeout:
        return None, time.time() - t, True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _site_dicts(r):
    out = []
    for ix, w in r.configs:
        out.append({r.keys[i]: float(x) for i, x in zip(ix.tolist(), w.tolist())})
    return out


def _tv(a, b):
    return 0.5 * sum(abs(a.get(x, 0.0) - b.get(x, 0.0)) for x in set(a) | set(b))


def run(a, log):
    t0 = time.time()
    pop, gm, fam, ids, gen, tab, maps, names, glob = tm2.setup(a.pop, a.size, a.seed)
    labels = LabelModel.preset(a.preset, ids[gen], switch_per_cm=0.0)   # no switch errors
    th = _load('tm2_chain_tests', ('tests', 'api', 'test_transmission_chain.py'))
    j0b, cfg = None, None
    tol = 0.0
    if a.calls != 'true':
        j0b = _load('j0b', ('fam_impute', 'bench', 'j0b_contradictions.py'))
        cfg = j0b.CALLS[a.calls]
        tol = float(cfg.get('tol_cm', 0.0))
        index = j0b.person_index(tab)
    segs_true = SegmentIndex(tab)
    truth = a.truth and (a.calls == 'true' or a.preset == 'unphased')
    cps = fam.couples()
    ok = [c for c in range(cps.n) if gen[cps.children_of(c)].any()
          and not (gen[cps.mother[c]] and gen[cps.father[c]])]
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(ok, min(a.couples, len(ok)), replace=False).tolist()
    opts = ChainOptions(max_live=a.max_live, max_steps=a.max_steps, prune=a.prune,
                        lump_max_steps=a.lump_max_steps)
    only = None
    if a.only:
        with open(a.only) as f:
            only = {(r['couple'], r['chrom']) for r in json.load(f)['rows']
                    if r['ex_limit'] is not None or r['ex_status'] == 'timeout'}
        pick = [c for c in pick if any(k[0] == c for k in only)]
    log('%s %s calls=%s: %d candidate couples, %d sampled, setup %.0f s'
        % (a.pop, a.preset, a.calls, len(ok), len(pick), time.time() - t0))
    rows, sites = [], []
    t1 = time.time()
    for c in pick:
        if a.budget and time.time() - t1 > a.budget:
            break
        segs = segs_true
        if j0b is not None:
            people = j0b.window_people(fam, c, ids, 3)
            if people is None:
                continue
            C, _ = j0b.call(j0b.subset(tab, people, index), cfg, people, maps, a.seed, c,
                            a.calls, a.preset != 'unphased')
            C.pop('_switches', None)
            segs = SegmentIndex(C)
        kw = dict(ids=ids, degree=3, opts=opts, configs=True, mask_outside=True, tol_cm=tol,
                  kmax=2)
        for ch in maps.chroms:
            if only is not None and (int(c), str(ch)) not in only:
                continue
            ex, sx, tx = _timed(a.chrom_seconds, trace_couple, fam, c, segs, maps, labels,
                                chroms=[ch], fallback_degree=2, lumped=False, **kw)
            if ex is None and not tx:
                break                                         # no window
            lu, sl, tl = _timed(a.chrom_seconds, trace_couple, fam, c, segs, maps, labels,
                                chroms=[ch], fallback_degree=None, lumped='always', **kw)
            re = None if ex is None else ex.chroms[ch]
            rl = None if lu is None else lu.chroms[ch]
            row = dict(couple=int(c), chrom=str(ch), length=float(maps.length(ch)),
                       ex_status='timeout' if tx else re.status,
                       ex_degree=-1 if tx else int(re.degree),
                       ex_limit=None if tx else re.first_reason, ex_seconds=sx,
                       lu_status='timeout' if tl else rl.status,
                       lu_limit=None if tl else rl.limit, lu_seconds=sl)
            if re is not None and re.status == 'ok':
                row['ex_logz'] = float(re.log_z)
                row['ex_max_live'] = int(re.diagnostics.get('max_live', -1))
            if rl is not None and rl.status == 'ok':
                d = rl.diagnostics
                row['lu_logz'] = float(rl.log_z)
                row['lu_lump'] = dict(d.get('lump', {}))
                row['lu_max_live'] = int(d.get('max_live', -1))
                row['lu_log_z_complete'] = bool(d.get('log_z_complete', False))
                row['lu_discarded'] = float(d.get('discarded', 0.0))
            both = re is not None and rl is not None and re.status == 'ok' and \
                rl.status == 'ok' and re.degree == 3
            if both:
                da, db = _site_dicts(re), _site_dicts(rl)
                tvs = [_tv(x, y) for x, y in zip(da, db)]
                row['tv_mean'] = float(np.mean(tvs))
                row['tv_max'] = float(np.max(tvs))
                row['n_sites'] = len(tvs)
                row['dlogz'] = float(rl.log_z - re.log_z)
            rows.append(row)
            if truth:
                tags = []
                if re is not None and re.status == 'ok':
                    tags.append(('exact3' if re.degree == 3 else 'fallback2', ex))
                if rl is not None and rl.status == 'ok':
                    tags.append(('lumped3', lu))
                for tag, ct in tags:
                    for tw, sq, mx, act in th._truth_weights(pop, gm, fam, ids, ct, labels,
                                                             names, segs=segs, glob=glob):
                        sites.append((int(c), str(ch), tag, tw, sq, mx))
        if a.out:
            _save(a, rows, sites, len(ok))
    log('  %d couple-chromosomes in %.0f s' % (len(rows), time.time() - t1))
    return _save(a, rows, sites, len(ok))


def _save(a, rows, sites, n_ok):
    R = dict(profiles=tm2.bench.LAST_PROFILES, pop=a.pop, preset=a.preset, calls=a.calls,
             size=a.size, seed=a.seed,
             n_candidates=n_ok, rows=rows, sites=sites,
             opts=dict(max_live=a.max_live, max_steps=a.max_steps, prune=a.prune,
                       lump_max_steps=a.lump_max_steps,
                       chrom_seconds=a.chrom_seconds))
    if a.out:
        with open(a.out + '.tmp', 'w') as f:
            json.dump(R, f)
        os.replace(a.out + '.tmp', a.out)
    return R


# ---- summary ------------------------------------------------------------------------------------

def _truth(sites, tag, keys=None):
    S = [s for s in sites if s[2] == tag and (keys is None or (s[0], s[1]) in keys)]
    if not S:
        return None
    tw = np.array([s[3] for s in S])
    sq = np.array([s[4] for s in S])
    mx = np.array([s[5] for s in S])
    conf = mx > 0.99
    return dict(n=len(S), truth=float(tw.mean()), sumsq=float(sq.mean()),
                confident=float(conf.mean()),
                wrong=float(((tw < 0.99) & conf).sum() / max(1, conf.sum())))


def summarize(R):
    rows, sites = R['rows'], R['sites']
    n = len(rows)
    ex3 = [r for r in rows if r['ex_status'] == 'ok' and r['ex_degree'] == 3]
    over = [r for r in rows if r['ex_limit'] is not None or r['ex_status'] == 'timeout']
    rescued = [r for r in over if r['lu_status'] == 'ok']
    still = [r for r in over if r['lu_status'] != 'ok']
    both = [r for r in rows if 'tv_mean' in r]
    S = dict(pop=R['pop'], preset=R['preset'], calls=R['calls'], chroms=n,
             couples=len({r['couple'] for r in rows}),
             exact_cap3=len(ex3), fallback_before=len(over),
             fallback_after=len(still), rescued=len(rescued),
             exact_limits={k: sum(1 for r in over if (r['ex_limit'] or 'timeout') == k)
                           for k in ('live', 'start', 'steps', 'timeout')},
             lumped_fail={k: sum(1 for r in still if (r['lu_limit'] or r['lu_status']) == k)
                          for k in sorted({(r['lu_limit'] or r['lu_status']) for r in still})},
             failed_exact=sum(1 for r in rows if r['ex_status'] == 'failed'))
    if both:
        tv = np.array([r['tv_mean'] for r in both])
        tvm = np.array([r['tv_max'] for r in both])
        dl = np.array([r['dlogz'] for r in both])
        cm = np.array([r['length'] for r in both])
        S.update(both=len(both), tv_mean=float(tv.mean()), tv_p90=float(np.percentile(tv, 90)),
                 tv_max=float(tvm.max()), dlogz_mean=float(dl.mean()),
                 dlogz_absmean=float(np.abs(dl).mean()),
                 dlogz_p10=float(np.percentile(dl, 10)), dlogz_p90=float(np.percentile(dl, 90)),
                 dlogz_per_100cm=float((dl / cm * 100).mean()),
                 logz_complete=float(np.mean([r.get('lu_log_z_complete', False) for r in both])))
    for name, sel in (('both', both), ('rescued', rescued)):
        if sel:
            S['sec_exact_' + name] = float(np.mean([r['ex_seconds'] for r in sel]))
            S['sec_lumped_' + name] = float(np.mean([r['lu_seconds'] for r in sel]))
            lm = [r.get('lu_lump', {}) for r in sel]
            S['classes_' + name] = float(np.mean([x.get('classes', 0) for x in lm]))
            S['maxlive_lumped_' + name] = float(np.mean([r.get('lu_max_live', 0) for r in sel]))
            S['incomplete_' + name] = float(np.mean([x.get('sampled', 0) > 0 for x in lm]))
    if sites:
        kb = {(r['couple'], r['chrom']) for r in both}
        kr = {(r['couple'], r['chrom']) for r in rescued}
        S['truth_both_exact'] = _truth(sites, 'exact3', kb)
        S['truth_both_lumped'] = _truth(sites, 'lumped3', kb)
        S['truth_rescued_lumped3'] = _truth(sites, 'lumped3', kr)
        S['truth_rescued_fallback2'] = _truth(sites, 'fallback2', kr)
        ks = {(r['couple'], r['chrom']) for r in still}
        before = [s for s in sites if s[2] in ('exact3', 'fallback2')]
        after = [s for s in sites if s[2] == 'exact3'] + \
            [s for s in sites if s[2] == 'lumped3' and (s[0], s[1]) in kr] + \
            [s for s in sites if s[2] == 'fallback2' and (s[0], s[1]) in ks]
        S['truth_pipeline_before'] = _truth([s[:2] + ('x',) + s[3:] for s in before], 'x')
        S['truth_pipeline_after'] = _truth([s[:2] + ('x',) + s[3:] for s in after], 'x')
    return S


def report(paths):
    lines = []
    for p in paths:
        with open(p) as f:
            R = json.load(f)
        R['sites'] = [tuple(x) for x in R['sites']]
        S = summarize(R)
        lines.append(json.dumps(S))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pop', default='rm')
    ap.add_argument('--preset', default='unphased')
    ap.add_argument('--calls', default='true', help="'true', 'all' or 'all_tol'")
    ap.add_argument('--size', default='small')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--couples', type=int, default=40)
    ap.add_argument('--max-live', type=int, default=ChainOptions().max_live)
    ap.add_argument('--max-steps', type=int, default=ChainOptions().max_steps)
    ap.add_argument('--prune', type=float, default=1e-6)
    ap.add_argument('--chrom-seconds', type=float, default=300.0)
    ap.add_argument('--budget', type=float, default=None, help='seconds for all couples')
    ap.add_argument('--truth', action='store_true')
    ap.add_argument('--out')
    ap.add_argument('--lump-max-steps', type=int, default=ChainOptions().lump_max_steps)
    ap.add_argument('--only', help='a previous output: rerun only its chromosomes where the '
                    'exact chain reached a limit')
    ap.add_argument('--report')
    a = ap.parse_args(argv)
    if a.report:
        for line in report(a.report.split(',')):
            print(line)
        return

    def log(*x):
        print(*x, flush=True)
    R = run(a, log)
    print(json.dumps(summarize(R)))


if __name__ == '__main__':
    main()
