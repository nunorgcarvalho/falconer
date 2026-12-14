#!/usr/bin/env python3
r"""Stage B of `transmission` on popstatgensim populations (TM-2; design 4.5.2, 3.4.1, D-0079,
D-0086): how often a couple's chromosome falls back from degree cap 3 to cap 2, the mass the
chain discards, its cost, the intervals it drops as matching no state, and how well the
configuration weights match the truth, with and without leaving unconstrained the pairs whose
kinship differs between the full pedigree and the window (design 3.4.1).

Per population (`vs_popstatgensim.simulate`, the true pedigree `inp.fam`, as TM-1's
`tm1_sizes.py`), true IBD segments among the genotyped people (popstatgensim
`ibd_segments_among`, haplotype indices = parent of origin), a random sample of couples with a
latent member and a genotyped child, and three data levels (design 3.3):
  * unphased: nobody labeled;
  * phased: everyone labeled, haplotype indices flipped at random per person and chromosome
    (`randomize_phase`, no switch errors), switch rate 0; with --truth the true indices with
    origin prior 1/2 (the same problem: the prior is symmetric), so the truth is known;
  * origin: the true haplotype indices with origin prior 1 (labels fixed).
Each couple is traced with `trace_couple` (degree 3, fallback to 2, `fallback_scope=
'chromosome'`), once with `mask_outside=False` and once with `mask_outside=True`.  Per
couple-chromosome the bench records the cap used, the limit reached at cap 3, the discarded
mass, the largest live set, the search steps, the time, the pairs and unconstrained pairs, the
dropped spans and their length, and for dropped intervals the pairs whose observation alone
makes them impossible (classified by their kinship in the window and in the full pedigree).
For up to --stitch-couples couples with masked pairs (couples are visited in random order),
each masked pair's connecting path (`connecting_path`:
its common ancestors and the lines up to them) gives the latent people stitching would add, and
the window with all of them added is traced once at the same limits, without fallback
(`stitch_stats`), to estimate the share of masked pairs stitching could absorb.
With --truth, at sites away from interval ends (as the tests), the weight on the true
configuration, the sum of squared weights, the max weight, and whether a pair with sharing
through people outside the window has a segment there: a confident wrong configuration (max
weight > 0.99, truth < 0.01) is a wrong-path site when such a pair is active.
Simulated data only; aggregates only.

Usage (popstatgensim through PSGS_SRC):

    python3 fam_impute/bench/tm2_fallback.py --pop rm --preset unphased --couples 100 --truth --out rm_u.json
    python3 fam_impute/bench/tm2_fallback.py --report rm_u.json,rm_p.json,...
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
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = _load('fam_impute_bench', ('fam_impute', 'bench', 'vs_popstatgensim.py'))

from falconer.fam_impute import transmission as T  # noqa: E402
from falconer.fam_impute.transmission import (trace_couple, SexMaps, LabelModel,  # noqa: E402
                                              ChainOptions)
from falconer.fam_impute._kinship import kinship_matrix  # noqa: E402
from falconer.ped_impute.segments import SegmentIndex, randomize_phase  # noqa: E402


def setup(pop_key, size, seed):
    sim = bench.simulate(pop_key, size, seed)
    from popstatgensim.cohort.relatedness import ibd_segments_among
    pop, inp = sim['pop'], sim['inp']
    fam = inp.fam
    nodes = np.asarray(inp.nodes)
    ids = nodes.astype(str)
    gen = np.asarray(fam.genotyped, bool)
    hs = ibd_segments_among(pop, nodes[gen])
    gm = pop.genome.map
    names = [str(c) for c in range(int(np.asarray(gm.chrom).max()) + 1)]
    tab = dict(id1=hs.i.astype(str), id2=hs.j.astype(str), hap1=hs.hap_i.astype(int),
               hap2=hs.hap_j.astype(int), chrom=np.array(names)[np.asarray(hs.chrom, int)],
               start_cm=hs.start_cm, end_cm=hs.end_cm)
    maps = SexMaps.from_genome_map(gm, names=names)
    return pop, gm, fam, ids, gen, tab, maps, names, nodes


def _pair_class(fam, w, ids, a, b):
    """'window k=.. full k=..' kinship of a pair (ids) in the window and the full pedigree."""
    nodes = np.asarray(w['nodes'])
    loc = {str(ids[int(v)]): i for i, v in enumerate(nodes.tolist())}
    i, j = loc[a], loc[b]
    kw = kinship_matrix(np.asarray(w['mother']), np.asarray(w['father']), [i, j])[0, 1]
    kf = fam.kinship_matrix(nodes[[i, j]])[0, 1]
    return '%s (window %.4f, full %.4f)' % ('outside' if abs(kw - kf) > 1e-9 else 'same',
                                            kw, kf)


def _anc(fam, v):
    """Ancestors of graph node v, v included."""
    out, todo = set(), [int(v)]
    while todo:
        x = todo.pop()
        if x < 0 or x in out:
            continue
        out.add(x)
        todo += [int(fam.mother[x]), int(fam.father[x])]
    return out


def connecting_path(fam, a, b):
    """Graph nodes the kinship of a and b depends on: their common ancestors and the people on
    the lines from a and b up to them (the pedigree on these nodes gives the full kinship)."""
    A, B = _anc(fam, a), _anc(fam, b)
    ca = A & B
    if not ca:
        return set()
    return {x for x in A | B if _anc(fam, x) & ca}


def stitched_window(fam, w, extra):
    """The window `w` with the graph nodes `extra` added as latent people (parent links kept
    where both ends are in the new window)."""
    nodes = np.unique(np.concatenate([np.asarray(w['nodes']), np.asarray(sorted(extra), np.int64)]))
    loc = {int(v): i for i, v in enumerate(nodes.tolist())}
    mo = np.array([loc.get(int(fam.mother[v]), -1) for v in nodes], np.int64)
    fa = np.array([loc.get(int(fam.father[v]), -1) for v in nodes], np.int64)
    old = {int(v): i for i, v in enumerate(np.asarray(w['nodes']).tolist())}
    gen = np.zeros(nodes.size, bool)
    for v, i in old.items():
        gen[loc[v]] = bool(w['genotyped'][i])
    tg = np.array([loc[int(w['nodes'][t])] for t in np.asarray(w['targets']).tolist()], np.int64)
    return dict(nodes=nodes, mother=mo, father=fa, genotyped=gen,
                sex=np.asarray(fam.sex, dtype=np.int8)[nodes], targets=tg)


def stitch_stats(fam, c, ids, segs, maps, labels, opts, degree=3):
    """For the couple's window at `degree`: per masked pair the number of latent people its
    connecting path adds, and whether the window with every masked pair's path added still
    runs under the limits (no fallback) and how many masked pairs it absorbs."""
    from falconer.fam_impute.transmission._trace import outside_pairs, trace_window
    w = T.couple_window(fam, c, degree)
    if w is None:
        return None
    node_of = {str(ids[v]): int(v) for v in np.asarray(w['nodes']).tolist()}
    inw = set(int(v) for v in np.asarray(w['nodes']).tolist())
    masked = outside_pairs(fam, w, ids)
    add, extra = [], set()
    for a, b in masked:
        pth = connecting_path(fam, node_of[a], node_of[b]) - inw
        add.append(len(pth))
        extra |= pth
    out = dict(masked=len(masked), added=add, extra=len(extra), status=None, absorbed=0,
               B=None)
    if not masked:
        return out
    def attempt(ex):
        w2 = stitched_window(fam, w, ex)
        left = outside_pairs(fam, w2, ids)
        tr = trace_window(w2, ids, segs, maps, labels, unconstrained=left, opts=opts,
                          configs=False)
        st = [r.status for r in tr.values()]
        return ('ok' if all(x == 'ok' for x in st) else
                ('over_limit' if 'over_limit' in st else 'failed')), left, \
            max(int(r.diagnostics.get('B', -1)) for r in tr.values())
    status, left, B = attempt(extra)
    out.update(status=status, absorbed=len(masked) - len(left), B=B)
    # greedy: add the masked pairs' paths shortest first while the window stays under the limits
    paths = sorted((len(connecting_path(fam, node_of[a], node_of[b]) - inw),
                    connecting_path(fam, node_of[a], node_of[b]) - inw) for a, b in masked)
    cur, absorbed, people = set(), 0, 0
    if status == 'ok':
        absorbed, people = len(masked) - len(left), len(extra)
    else:
        for _, pth in paths:
            if pth <= cur:
                continue
            st2, left2, _ = attempt(cur | pth)
            if st2 != 'ok':
                break
            cur |= pth
            absorbed, people = len(masked) - len(left2), len(cur)
        if not cur:
            absorbed = 0
    out.update(greedy_absorbed=int(absorbed), greedy_people=int(people))
    return out


def excess_kinship(pop_key, size, seed, n_couples, degree=3):
    """Per sampled couple's window at `degree`: the excess kinship (full graph minus window)
    of each masked pair, and the window's number of genotyped pairs (no chain is run)."""
    _, _, fam, ids, gen, _, _, _, _ = setup(pop_key, size, seed)
    cps = fam.couples()
    ok = [c for c in range(cps.n) if gen[cps.children_of(c)].any()
          and not (gen[cps.mother[c]] and gen[cps.father[c]])]
    rng = np.random.default_rng(seed)
    pick = rng.choice(ok, min(n_couples, len(ok)), replace=False).tolist()
    out = []
    for c in pick:
        w = T.couple_window(fam, c, degree)
        if w is None:
            continue
        nodes = np.asarray(w['nodes'])
        g = np.flatnonzero(np.asarray(w['genotyped'], bool))
        if g.size < 2:
            out.append(dict(couple=int(c), pairs=0, excess=[]))
            continue
        full = fam.kinship_matrix(nodes[g])
        loc = kinship_matrix(np.asarray(w['mother']), np.asarray(w['father']), g)
        d = np.triu(full - loc, 1)
        ex = d[np.triu(np.abs(full - loc) > 1e-9, 1)]
        out.append(dict(couple=int(c), pairs=int(g.size * (g.size - 1) // 2),
                        excess=[float(x) for x in ex]))
    return out


def kinship_report(pop_key, rows):
    ex = np.concatenate([np.asarray(r['excess'], float) for r in rows]) if rows else np.zeros(0)
    pairs = sum(r['pairs'] for r in rows)
    print('%s: %d windows, %d genotyped pairs, %d masked (%.1f%%); min excess %.2e, negative %d'
          % (pop_key, len(rows), pairs, ex.size, 100 * ex.size / max(1, pairs),
             ex.min() if ex.size else float('nan'), int((ex < 0).sum())))
    for k in (9, 7, 5):
        t = 2.0 ** -k
        per = np.array([np.sum(np.asarray(r['excess']) > t) for r in rows])
        print('  excess > 2^-%d: %d pairs (%.1f%% of masked); windows with any %.1f%%; per window '
              'median %g, p90 %g, max %d'
              % (k, int((ex > t).sum()), 100 * (ex > t).sum() / max(1, ex.size),
                 100 * (per > 0).mean(), np.median(per), np.percentile(per, 90), per.max()))


class _ChromTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _ChromTimeout()


def _traced(fam, c, segs, maps, labels, ids, opts, truth, mask, chrom_seconds):
    """trace_couple on couple `c`; with `chrom_seconds`, one chromosome per call (the same
    result under fallback_scope='chromosome') with that wall-time cap on each.  Returns the
    CoupleTraces and the chromosomes that hit the cap."""
    kw = dict(ids=ids, degree=3, fallback_degree=2, fallback_scope='chromosome', opts=opts,
              configs=truth, mask_outside=mask)
    if not chrom_seconds:
        ct = trace_couple(fam, c, segs, maps, labels, **kw)
        return ([] if ct is None else [ct]), []
    cts, timed_out = [], []
    old = signal.signal(signal.SIGALRM, _on_alarm)
    try:
        for ch in maps.chroms:
            signal.setitimer(signal.ITIMER_REAL, float(chrom_seconds))
            try:
                ct = trace_couple(fam, c, segs, maps, labels, chroms=[ch], **kw)
            except _ChromTimeout:
                timed_out.append(str(ch))
                continue
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            if ct is None:
                return [], []
            cts.append(ct)
    finally:
        signal.signal(signal.SIGALRM, old)
    return cts, timed_out


def run(pop_key, preset, size, seed, n_couples, opts, log, budget=None, truth=False,
        n_stitch=40, stitch_only=False, chrom_seconds=None, on_couple=None):
    t0 = time.time()
    pop, gm, fam, ids, gen, tab, maps, names, glob = setup(pop_key, size, seed)
    if preset == 'phased' and not truth:
        tab = randomize_phase(tab, seed=seed)       # with --truth: true indices, prior 1/2
    segs = SegmentIndex(tab)
    labels = LabelModel.preset(preset, ids[gen], switch_per_cm=0.0)   # no switch errors
    th = None
    if truth:
        th = _load('tm2_chain_tests', ('tests', 'api', 'test_transmission_chain.py'))
    cps = fam.couples()
    ok = [c for c in range(cps.n) if gen[cps.children_of(c)].any()
          and not (gen[cps.mother[c]] and gen[cps.father[c]])]
    rng = np.random.default_rng(seed)
    pick = rng.choice(ok, min(n_couples, len(ok)), replace=False).tolist()   # random order
    log('%s %s: %d candidate couples, %d sampled, %d segments, setup %.0f s'
        % (pop_key, preset, len(ok), len(pick), segs.n, time.time() - t0))
    rows, sites, stitch = [], [], []
    t1 = time.time()
    for c in pick:
        if budget is not None and time.time() - t1 > budget:
            break
        if stitch_only:
            if sum(1 for x in stitch if x['masked']) < n_stitch:
                ts = time.time()
                stt = stitch_stats(fam, c, ids, segs, maps, labels, opts)
                if stt is not None:
                    stt.update(couple=int(c), seconds=time.time() - ts)
                    stitch.append(stt)
            continue
        for mask in (False, True):
            tc = time.time()
            cts, timed_out = _traced(fam, c, segs, maps, labels, ids, opts, truth, mask,
                                     chrom_seconds)
            if not cts and not timed_out:
                break
            for ch in timed_out:
                rows.append(dict(couple=int(c), mask=mask, chrom=ch, degree=-1,
                                 status='timeout', first=None, discarded=np.nan, max_live=-1,
                                 steps=-1, restarts=0, B=-1, pairs=0, pairs_unc=0,
                                 skipped_cm=0.0, n_skipped=0, length=float(maps.length(ch)),
                                 culprits=[], seconds=float(chrom_seconds)))
            for ct in cts:
                for ch, r in ct.chroms.items():
                    d = r.diagnostics
                    cls = []
                    if d.get('skipped_pairs'):
                        w = T.couple_window(fam, c, r.degree)
                        for _, _, prs in d['skipped_pairs']:
                            cls.append([_pair_class(fam, w, ids, a, b) for a, b in prs])
                    rows.append(dict(couple=int(c), mask=mask, chrom=ch, degree=int(r.degree),
                                     status=r.status, first=r.first_reason,
                                     discarded=float(d.get('discarded', np.nan)),
                                     max_live=int(d.get('max_live', -1)),
                                     steps=int(d.get('steps', -1)),
                                     restarts=int(d.get('restarts', 0)), B=int(d.get('B', -1)),
                                     pairs=int(d.get('pairs', 0)),
                                     pairs_unc=int(d.get('pairs_unconstrained', 0)),
                                     skipped_cm=float(d.get('skipped_cm', 0.0)),
                                     n_skipped=len(d.get('skipped', [])),
                                     length=float(maps.length(ch)), culprits=cls,
                                     seconds=float(r.seconds)))
            rows[-1]['couple_seconds'] = time.time() - tc
            if mask and sum(1 for x in stitch if x['masked']) < n_stitch:
                ts = time.time()
                stt = stitch_stats(fam, c, ids, segs, maps, labels, opts)
                if stt is not None:
                    stt['couple'] = int(c)
                    stt['seconds'] = time.time() - ts
                    stitch.append(stt)
            if truth:
                for ct in cts:
                    for tw, sq, mx, act in th._truth_weights(pop, gm, fam, ids, ct, labels,
                                                             names, segs=segs, glob=glob):
                        sites.append((int(c), int(mask), tw, sq, mx, int(act)))
        if on_couple is not None:
            on_couple(dict(pop=pop_key, preset=preset, size=size, seed=seed,
                           n_candidates=len(ok), rows=rows, sites=sites, stitch=stitch,
                           opts=dict(max_live=opts.max_live, max_steps=opts.max_steps,
                                     prune=opts.prune)))
    log('  %d couple-chromosome runs in %.0f s' % (len(rows), time.time() - t1))
    return dict(pop=pop_key, preset=preset, size=size, seed=seed, n_candidates=len(ok),
                rows=rows, sites=sites, stitch=stitch,
                opts=dict(max_live=opts.max_live, max_steps=opts.max_steps, prune=opts.prune))


def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float('nan')


def _stitch_summary(st):
    if not st:
        return {}
    add = np.concatenate([np.asarray(x['added'], float) for x in st]) if st else np.zeros(0)
    tot = sum(x['masked'] for x in st)
    withm = [x for x in st if x['masked']]
    ok = [x for x in withm if x['status'] == 'ok']
    return dict(windows=len(st), windows_masked=len(withm), masked=int(tot),
                added_q=[float(np.percentile(add, q)) for q in (10, 25, 50, 75, 90, 100)]
                if add.size else [],
                added_mean=float(add.mean()) if add.size else float('nan'),
                extra_median=float(np.median([x['extra'] for x in withm])) if withm else
                float('nan'),
                stitched_ok=len(ok) / max(1, len(withm)),
                greedy_share=sum(x.get('greedy_absorbed', 0) for x in withm) / max(1, tot),
                greedy_windows=float(np.mean([x.get('greedy_absorbed', 0) > 0 for x in withm]))
                if withm else float('nan'),
                absorbed_share=sum(x['absorbed'] for x in ok) / max(1, tot),
                B_median=float(np.median([x['B'] for x in withm])) if withm else float('nan'))


def summarize(runs):
    out = []
    for R in runs:
        for mask in (False, True):
            rows = [r for r in R['rows'] if r['mask'] == mask]
            if not rows:
                continue
            couples = sorted({r['couple'] for r in rows})
            fb = np.array([r['first'] is not None for r in rows])
            failed = np.array([r['status'] not in ('ok', 'timeout') for r in rows])
            timeout = np.array([r['status'] == 'timeout' for r in rows])
            by_c = {c: any(r['first'] is not None for r in rows if r['couple'] == c)
                    for c in couples}
            ok = [r for r in rows if r['status'] == 'ok']
            disc = np.array([r['discarded'] for r in ok])
            sec = np.array([r['seconds'] for r in rows])
            ml = np.array([r['max_live'] for r in ok])
            why = {}
            for r in rows:
                if r['first'] is not None:
                    why[r['first']] = why.get(r['first'], 0) + 1
            pairs = sum(r['pairs'] for r in ok)
            unc = sum(r['pairs_unc'] for r in ok)
            sk = np.array([r['n_skipped'] > 0 for r in ok])
            skcm = sum(r['skipped_cm'] for r in ok)
            tot = sum(r['length'] for r in ok)
            cul = {}
            for r in ok:
                for lst in r['culprits']:
                    for x in lst:
                        k = x.split(' (')[0] + ' ' + x.split('window ')[1].split(',')[0]
                        cul[k] = cul.get(k, 0) + 1
            S = np.array([s for s in R.get('sites', []) if s[1] == int(mask)], float)
            tr = {}
            if S.size:
                tw, sq, mx, act = S[:, 2], S[:, 3], S[:, 4], S[:, 5].astype(bool)
                conf = mx > 0.99
                wrong = conf & (tw < 0.01)
                tr = dict(sites=int(S.shape[0]), truth_mean=float(tw.mean()),
                          sq_mean=float(sq.mean()), confident=float(conf.mean()),
                          confident_wrong=float(wrong.mean()),
                          wrong_given_confident=float(wrong.sum() / max(1, conf.sum())),
                          wrong_path=float((wrong & act).mean()),
                          outside_active=float(act.mean()))
            out.append(dict(pop=R['pop'], preset=R['preset'], mask=mask, couples=len(couples),
                            chroms=len(rows), fallback_chrom=float(fb.mean()),
                            fallback_couple=float(np.mean(list(by_c.values()))),
                            failed=float(failed.mean()), timeout=float(timeout.mean()),
                            why=why,
                            disc_mean=float(disc.mean()) if disc.size else np.nan,
                            disc_p99=_pct(disc, 99),
                            disc_max=float(disc.max()) if disc.size else np.nan,
                            live_median=float(np.median(ml)) if ml.size else np.nan,
                            live_p90=_pct(ml, 90), live_max=int(ml.max()) if ml.size else -1,
                            restarts=int(sum(r['restarts'] for r in rows)),
                            sec_mean=float(sec.mean()), sec_p90=_pct(sec, 90),
                            sec_max=float(sec.max()),
                            pairs_masked=unc / max(1, pairs), skipped_chrom=float(sk.mean())
                            if sk.size else np.nan, skipped_cm_share=skcm / max(tot, 1e-12),
                            culprits=cul, truth=tr))
    return out


def report(paths):
    runs = []
    for p in paths.split(','):
        with open(p) as f:
            runs += json.load(f)['runs']
    rows = summarize(runs)
    print('| population | preset | masked | couples | couple-chromosomes | fall back '
          '(per chromosome) | couples with a fallback | failed | limit reached | discarded '
          'mass, mean (p99, max) | live states, median (p90, max) | seconds per '
          'couple-chromosome, mean (p90, max) |')
    print('|' + '---|' * 12)
    for r in rows:
        why = ', '.join('%s %d' % kv for kv in sorted(r['why'].items())) or '-'
        print('| %s | %s | %s | %d | %d | %.1f%% | %.1f%% | %.1f%% | %s | %.1e (%.1e, %.1e) '
              '| %g (%g, %d) | %.2f (%.2f, %.1f) |'
              % (r['pop'], r['preset'], 'yes' if r['mask'] else 'no', r['couples'], r['chroms'],
                 100 * r['fallback_chrom'], 100 * r['fallback_couple'], 100 * r['failed'], why,
                 r['disc_mean'], r['disc_p99'], r['disc_max'], r['live_median'], r['live_p90'],
                 r['live_max'], r['sec_mean'], r['sec_p90'], r['sec_max']))
    print()
    print('| population | preset | masked | pairs masked | couple-chromosomes with dropped '
          'spans | cM dropped | restarts | pairs behind dropped intervals |')
    print('|' + '---|' * 8)
    for r in rows:
        cul = '; '.join('%s: %d' % kv for kv in sorted(r['culprits'].items(),
                                                        key=lambda kv: -kv[1])[:4]) or '-'
        print('| %s | %s | %s | %.2f%% | %.2f%% | %.3f%% | %d | %s |'
              % (r['pop'], r['preset'], 'yes' if r['mask'] else 'no', 100 * r['pairs_masked'],
                 100 * r['skipped_chrom'], 100 * r['skipped_cm_share'], r['restarts'], cul))
    st_rows = [dict(pop=R['pop'], preset=R['preset'], stitch=_stitch_summary(R['stitch']),
                    only=not R['rows']) for R in runs if R.get('stitch')]
    if st_rows:
        print()
        print('| population | preset | windows (with masked pairs) | masked pairs | latent '
              'people a masked pair\'s connecting path adds: quantiles 10, 25, 50, 75, 90, max '
              '(mean) | people added per window (median) | stitched windows under the limits '
              '| masked pairs absorbed under the limits | B of stitched windows (median) '
              '| masked pairs absorbed adding paths shortest first under the limits (windows '
              'with any) |')
        print('|' + '---|' * 10)
        for r in st_rows:
            t = r['stitch']
            print('| %s | %s | %d (%d) | %d | %s (%.1f) | %g | %.1f%% | %.1f%% | %g | %.1f%% (%.1f%%) |'
                  % (r['pop'], r['preset'] + (' (stitch-only run)' if r['only'] else ''),
                     t['windows'], t['windows_masked'], t['masked'],
                     ', '.join('%g' % x for x in t['added_q']), t['added_mean'],
                     t['extra_median'], 100 * t['stitched_ok'], 100 * t['absorbed_share'],
                     t['B_median'], 100 * t.get('greedy_share', float('nan')),
                     100 * t.get('greedy_windows', float('nan'))))
    if any(r['truth'] for r in rows):
        print()
        print('| population | preset | masked | sites | mean weight on truth | mean sum of '
              'squared weights | confident (max > 0.99) | confident and wrong (truth < 0.01) '
              '| wrong among confident | wrong-path (an outside pair active) | sites with an '
              'outside pair active |')
        print('|' + '---|' * 11)
        for r in rows:
            t = r['truth']
            if not t:
                continue
            print('| %s | %s | %s | %d | %.3f | %.3f | %.1f%% | %.2f%% | %.2f%% | %.2f%% | %.1f%% |'
                  % (r['pop'], r['preset'], 'yes' if r['mask'] else 'no', t['sites'],
                     t['truth_mean'], t['sq_mean'], 100 * t['confident'],
                     100 * t['confident_wrong'], 100 * t['wrong_given_confident'],
                     100 * t['wrong_path'], 100 * t['outside_active']))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pop', default='rm')
    ap.add_argument('--preset', default='unphased')
    ap.add_argument('--size', default='small')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--couples', type=int, default=100)
    ap.add_argument('--max-live', type=int, default=ChainOptions().max_live)
    ap.add_argument('--max-steps', type=int, default=ChainOptions().max_steps)
    ap.add_argument('--prune', type=float, default=1e-6)
    ap.add_argument('--budget', type=float, default=None,
                    help='seconds; couples beyond it are skipped')
    ap.add_argument('--truth', action='store_true')
    ap.add_argument('--stitch-only', action='store_true',
                    help='only the stitching sizes (no traces)')
    ap.add_argument('--stitch-couples', type=int, default=40,
                    help='couples with masked pairs whose stitched window is traced')
    ap.add_argument('--chrom-seconds', type=float, default=None,
                    help='wall-time cap per couple-chromosome trace (status timeout)')
    ap.add_argument('--out')
    ap.add_argument('--report')
    ap.add_argument('--kinship-only', action='store_true',
                    help='only the masked pairs\' excess kinship (no chain)')
    a = ap.parse_args(argv)
    if a.kinship_only:
        bench._psgs()
        for pk in a.pop.split(','):
            kinship_report(pk, excess_kinship(pk, a.size, a.seed, a.couples))
        return
    if a.report:
        report(a.report)
        return
    bench._psgs()

    def log(*x):
        print(*x, flush=True)
    opts = ChainOptions(max_live=a.max_live, max_steps=a.max_steps, prune=a.prune)
    def checkpoint(R):
        # summary after each couple, so a run cut short still leaves its results
        if a.out:
            with open(a.out + '.partial', 'w') as f:
                json.dump(dict(runs=[R]), f)
            with open(a.out + '.summary.jsonl', 'w') as f:
                for r in summarize([R]):
                    f.write(json.dumps(r) + '\n')
    R = run(a.pop, a.preset, a.size, a.seed, a.couples, opts, log, a.budget, a.truth,
            a.stitch_couples, a.stitch_only, a.chrom_seconds, checkpoint)
    R['profiles'] = bench.LAST_PROFILES
    log(bench.profile_summary(R['profiles']))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(dict(runs=[R]), f)
    for r in summarize([R]):
        log(json.dumps(r))


if __name__ == '__main__':
    main()
