#!/usr/bin/env python3
"""Print the recorded results of task 15 as Markdown tables (from expected/<set>/<run>/score.json and the
perf files).   usage: results_table.py [EXPECTED_DIR]"""
import json
import os
import sys

X = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'expected')
print('| set | run | Track A | wall s | CPU s | peak memory MB | speed-up | loco_corr | causal_selected | feature_auc |')
print('|---|---|---|---|---|---|---|---|---|---|')
for s in ('dev', 'test', 'multi', 'dev_loco22'):
    for w in ('reference', 'ours.t1', 'ours.t8'):
        p = os.path.join(X, s, w, 'score.json')
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        e, pf, h = r['equivalence'], r['performance'] or {}, r['accuracy']['headline']
        ea = 'reference' if w == 'reference' else ('n/a' if e is None else '%s (%d of %d checks)' % (
            'pass' if e['pass'] else 'FAIL', sum(1 for v in e['files'].values() if v['pass']), len(e['files'])))
        print('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            s, w, ea, pf.get('wall_s', ''), pf.get('cpu_s', ''), pf.get('max_rss_mb', ''), pf.get('speedup_vs_reference', ''),
            h.get('loco_corr', h.get('loco_corr_all_chromosomes', '')), h.get('causal_selected', ''), h.get('feature_auc', '')))
        if e is not None:                       # largest deviations from the published program, per column
            worst = {}
            for name, chk in e['files'].items():
                for f, v in chk.get('files', {}).items():
                    for c, d in v.get('columns', {}).items():
                        if d.get('max_rel_diff') is not None:
                            k = f + '.' + c
                            if d['max_rel_diff'] > worst.get(k, (0, ''))[0]:
                                worst[k] = (d['max_rel_diff'], name, d['max_abs_diff'])
            r['_worst'] = worst
            sys.stderr.write('%s %s largest relative differences: %s\n' % (s, w, '; '.join(
                '%s %.1e (abs %.1e, %s)' % (k, v[0], v[2], v[1]) for k, v in sorted(worst.items()))))
for s in ('multi',):
    for w in ('ours.t1', 'ours.t8'):
        for f in ('perf_single.tsv', 'perf_pubfmt.tsv', 'perf_loco.tsv', 'perf_shared.tsv'):
            p = os.path.join(X, s, w, f)
            if os.path.exists(p):
                rows = [ln.split('\t') for ln in open(p).read().strip().split('\n')[1:]]
                print('%s %s %s: %d command(s), wall %.1f s, CPU %.1f s, peak memory %.0f MB' % (
                    s, w, f, len(rows), sum(float(r[1]) for r in rows), sum(float(r[2]) + float(r[3]) for r in rows),
                    max(float(r[4]) for r in rows)))
