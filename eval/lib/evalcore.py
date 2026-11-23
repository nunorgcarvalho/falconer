"""Helpers shared by the task scorers.

Every task has a score.py with the same interface

    score.py --set SET --submission DIR [--out score.json]

and writes one JSON object:

    task, set
    equivalence   Track A: do the outputs match the published tool's (expected/<set>/reference)
                  within the task's tolerance?  {"pass": bool, ...details}
    accuracy      Track B: task-specific accuracy against simulated truth (where the task has
                  truth); the same numbers for the published tool are in
                  expected/<set>/reference/score.json
    performance   wall / CPU seconds and peak memory from DIR/perf.tsv, and the ratios to the
                  published tool measured in the same job
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

EVAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def args(task):
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True, help='dev, test, multi, or another set the task defines')
    ap.add_argument('--submission', required=True)
    ap.add_argument('--reference', default=None, help='default: tasks/<task>/expected/<set>/reference')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    a.task = task
    a.task_dir = os.path.join(EVAL, 'tasks', task)
    if a.reference is None:
        a.reference = os.path.join(a.task_dir, 'expected', a.set, 'reference')
    return a


def compare_tables(ref, sub, key, rtol=1e-6, atol=1e-8, ignore=()):
    """Compare two DataFrames row by row after aligning on `key` (column name or list).
    Numeric cells agree when |a - b| <= atol + rtol |a| (or both are missing); other cells
    must be equal as strings.  Returns a dict of counts and the worst differences."""
    key = [key] if isinstance(key, str) else list(key)
    out = dict(rows_reference=int(len(ref)), rows_submission=int(len(sub)))
    if len(ref) == 0:                      # nothing to compare against is never a pass
        out.update(error='reference table is empty', **{'pass': False})
        return out
    miss_key = [k for k in key if k not in sub.columns]
    if miss_key:
        out.update(columns_missing=miss_key, **{'pass': False})
        return out
    ref = ref.drop_duplicates(key).set_index(key)
    sub = sub.drop_duplicates(key).set_index(key)
    common = ref.index.intersection(sub.index)
    out['rows_missing'] = int(len(ref) - len(common))
    out['rows_extra'] = int(len(sub) - len(common))
    cols = [c for c in ref.columns if c not in ignore]
    out['columns_missing'] = [c for c in cols if c not in sub.columns]
    cells = bad = both_missing = numeric_cells = 0
    worst_abs = worst_rel = 0.0
    worst_col = None
    a_all, b_all = ref.loc[common], sub.loc[common]
    for c in cols:
        if c not in sub.columns:
            continue
        a, b = a_all[c], b_all[c]
        cells += len(a)
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            x, y = a.values.astype(float), b.values.astype(float)
            both_nan = np.isnan(x) & np.isnan(y)
            both_missing += int(both_nan.sum())
            numeric_cells += len(x)
            d = np.where(both_nan, 0.0, np.abs(x - y))
            d = np.where(np.isnan(d), np.inf, d)
            okc = d <= atol + rtol * np.abs(np.where(np.isnan(x), 0.0, x))
            with np.errstate(divide='ignore', invalid='ignore'):
                rel = np.where(d > 0, d / np.maximum(np.abs(x), 1e-300), 0.0)
            fin = np.isfinite(d)
            if fin.any() and d[fin].max() > worst_abs:
                worst_abs, worst_col = float(d[fin].max()), c
            if np.isfinite(rel).any():
                worst_rel = max(worst_rel, float(rel[np.isfinite(rel)].max()))
            if not np.isfinite(d).all():
                worst_col = c
        else:
            okc = (a.astype(str).values == b.astype(str).values)
        bad += int((~okc).sum())
    out.update(cells=int(cells), cells_outside_tolerance=int(bad), max_abs_diff=worst_abs,
               max_rel_diff=worst_rel, worst_column=worst_col, rtol=rtol, atol=atol)
    out['cells_both_missing'] = int(both_missing)
    out['pass'] = bool(out['rows_missing'] == 0 and out['rows_extra'] == 0 and not out['columns_missing'] and bad == 0)
    if numeric_cells and both_missing == numeric_cells:      # two tables of NA agree about nothing
        out['error'] = 'every numeric cell is missing in both tables'
        out['pass'] = False
    return out


def merge_checks(checks):
    """overall pass + per-file details for a dict {name: compare_tables result or bool}"""
    ok = all((v if isinstance(v, bool) else v.get('pass', False)) for v in checks.values())
    return {'pass': bool(ok), 'files': checks}


def read_perf(d):
    p = os.path.join(d, 'perf.tsv')
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return None
    return pd.read_csv(p, sep='\t')


def performance(a, steps=None):
    """Totals of the submission's perf.tsv and ratios to the published tool.  `steps`: a
    function label -> group name, to also report totals per group of commands."""
    sub, ref = read_perf(a.submission), read_perf(a.reference)
    if sub is None:
        return None

    def tot(t):
        return dict(wall_s=round(float(t.wall_s.sum()), 2), cpu_s=round(float((t.user_s + t.sys_s).sum()), 2),
                    max_rss_mb=round(float(t.maxrss_mb.max()), 1), commands=int(len(t)),
                    failed_commands=int((t['exit'] != 0).sum()))
    out = tot(sub)
    if steps is not None:
        out['steps'] = {g: tot(t) for g, t in sub.groupby(sub.label.map(steps))}
    if ref is not None and os.path.abspath(a.reference) != os.path.abspath(a.submission):
        r = tot(ref)
        out['reference'] = r
        out['speedup_vs_reference'] = round(r['wall_s'] / max(out['wall_s'], 1e-9), 2)
        out['cpu_ratio_vs_reference'] = round(r['cpu_s'] / max(out['cpu_s'], 1e-9), 2)
        out['memory_ratio_vs_reference'] = round(r['max_rss_mb'] / max(out['max_rss_mb'], 1e-9), 2)
        if steps is not None:
            rs = {g: tot(t) for g, t in ref.groupby(ref.label.map(steps))}
            for g, v in out['steps'].items():
                if g in rs:
                    v['speedup_vs_reference'] = round(rs[g]['wall_s'] / max(v['wall_s'], 1e-9), 2)
    return out


def finish(a, equivalence=None, accuracy=None, steps=None, notes=None):
    res = dict(task=a.task, set=a.set, submission=os.path.abspath(a.submission), equivalence=equivalence,
               accuracy=accuracy, performance=performance(a, steps))
    if notes:
        res['notes'] = notes
    txt = json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    if a.out:
        with open(a.out, 'w') as f:
            f.write(txt + '\n')
    print(txt)
    return res
