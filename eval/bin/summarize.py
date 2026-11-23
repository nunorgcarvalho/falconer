#!/usr/bin/env python3
"""Table of the recorded results (expected/<set>/<run>/score.json) of one task or of all.
usage: summarize.py [TASK ...] [--write]     (--write: also write results/summary.md)"""
import glob
import json
import os
import sys

EVAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tasks = [t for t in sys.argv[1:] if not t.startswith('--')] or \
    sorted(os.path.basename(p) for p in glob.glob(os.path.join(EVAL, 'tasks', '*')))
lines = ['| task | set | run | matches published tool | wall s | CPU s | peak memory MB | speed-up | memory ratio | accuracy (Track B) |',
         '|---|---|---|---|---|---|---|---|---|---|']
for t in tasks:
    have = sorted(os.path.basename(p) for p in glob.glob(os.path.join(EVAL, 'tasks', t, 'expected', '*')))
    for s in [x for x in ('dev', 'test', 'multi') if x in have] + [x for x in have if x not in ('dev', 'test', 'multi')]:
        for p in sorted(glob.glob(os.path.join(EVAL, 'tasks', t, 'expected', s, '*', 'score.json'))):
            run = os.path.basename(os.path.dirname(p))
            if '.prev.' in run:
                continue
            r = json.load(open(p))
            pf = r.get('performance') or {}
            eq = r.get('equivalence')
            acc = r.get('accuracy') or {}
            head = acc.get('headline', acc) if isinstance(acc, dict) else acc
            acc_s = '; '.join('%s %s' % (k, ('%.4g' % v) if isinstance(v, float) else v) for k, v in head.items()) \
                if isinstance(head, dict) else ''
            if run == 'reference':
                eq_s = 'reference'
            elif eq is None:
                eq_s = 'n/a'
            elif eq.get('pass'):
                eq_s = 'yes'
            else:
                parts = eq.get('files') or eq.get('parts') or {}
                good = sum(1 for v in parts.values() if (v if isinstance(v, bool) else isinstance(v, dict) and v.get('pass')))
                eq_s = 'NO (%d of %d checks)' % (good, len(parts)) if parts else 'NO'
            lines.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
                t, s, run, eq_s,
                pf.get('wall_s', ''), pf.get('cpu_s', ''), pf.get('max_rss_mb', ''),
                pf.get('speedup_vs_reference', ''), pf.get('memory_ratio_vs_reference', ''), acc_s))
txt = '\n'.join(lines)
print(txt)
if '--write' in sys.argv:
    os.makedirs(os.path.join(EVAL, 'results'), exist_ok=True)
    with open(os.path.join(EVAL, 'results', 'summary.md'), 'w') as f:
        f.write('# Recorded results: published tool vs Falconer\n\n' + txt + '\n')
