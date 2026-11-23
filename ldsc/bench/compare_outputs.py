#!/usr/bin/env python3
"""Compare the outputs of two LDSC-style runs (reference prefix vs. test prefix).

usage: compare_outputs.py REF_PREFIX TEST_PREFIX [--label NAME] [--tsv FILE]

For every output file both runs produced:
  .l2.ldscore.gz / .l2.M / .l2.M_5_50 / .annot.gz : decompressed text must be identical
  .results / .cell_type_results.txt               : same rows; max relative difference
  .cov / .delete / .part_delete / *.hsq1.* ...     : max relative difference
  .log                                             : result lines (everything except the
                                                     header/call/timing lines) identical
Prints one line per file and exits non-zero if a text comparison fails or a numeric
difference exceeds --rtol (default 1e-6).
"""
import argparse
import glob
import gzip
import os
import sys

import numpy as np
import pandas as pd

SKIP_LOG = ('Beginning analysis', 'Analysis finished', 'Total time elapsed', '--', './', '* ',
            '***', 'Call:', 'Reading ', 'Printing ', 'Results printed', 'Writing LD Scores',
            'Summary of LD Scores in', 'Read list of', 'Reading list of')


def rd(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt') as f:
        return f.read()


def reldiff(a, b):
    """max |a-b| / max(|a|, |b|).  Entries where both values are below 1e-6 of the largest
    magnitude in the array are numerical zeros (e.g. the square root of a variance that
    is 0 up to rounding) and are not compared."""
    a, b = np.atleast_1d(np.asarray(a, dtype=float)), np.atleast_1d(np.asarray(b, dtype=float))
    if a.shape != b.shape:
        return np.inf
    if a.size == 0:
        return 0.0
    fin = np.isfinite(a) & np.isfinite(b)
    scale = max(np.abs(a[fin]).max(initial=0), np.abs(b[fin]).max(initial=0)) * 1e-6
    with np.errstate(invalid='ignore', divide='ignore'):
        d = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
    d[(a == b) | (np.isnan(a) & np.isnan(b))] = 0
    d[(np.abs(a) < scale) & (np.abs(b) < scale)] = 0
    d[np.isnan(d)] = np.inf
    return float(d.max())


def log_lines(path):
    out = []
    for ln in rd(path).splitlines():
        t = ln.strip()
        if not t or t.startswith(SKIP_LOG):
            continue
        out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref')
    ap.add_argument('test')
    ap.add_argument('--label', default='')
    ap.add_argument('--tsv', default=None)
    ap.add_argument('--rtol', type=float, default=1e-6)
    a = ap.parse_args()
    rows, bad = [], False
    sufs = sorted({f[len(a.ref):] for f in glob.glob(a.ref + '.*')} &
                  {f[len(a.test):] for f in glob.glob(a.test + '.*')})
    for suf in sufs:
        fr, ft = a.ref + suf, a.test + suf
        if suf.endswith(('.l2.ldscore.gz', '.l2.M', '.l2.M_5_50', '.annot.gz')):
            same = rd(fr) == rd(ft)
            rows.append((suf, 'text', 'identical' if same else 'DIFFERENT', ''))
            bad |= not same
        elif suf.endswith(('.results', '.cell_type_results.txt', '.tsv')):
            x, y = pd.read_csv(fr, sep='\t'), pd.read_csv(ft, sep='\t')
            if x.shape != y.shape or list(x.columns) != list(y.columns):
                rows.append((suf, 'table', 'SHAPE/COLUMNS DIFFER', ''))
                bad = True
                continue
            key = x.columns[0]
            if suf.endswith('.cell_type_results.txt'):
                x, y = x.sort_values(key).reset_index(drop=True), y.sort_values(key).reset_index(drop=True)
            num = [c for c in x.columns if x[c].dtype.kind in 'fi']
            lab = all((x[c].astype(str) == y[c].astype(str)).all() for c in x.columns if c not in num)
            d = max([reldiff(x[c], y[c]) for c in num] + [0])
            ok = lab and d <= a.rtol
            rows.append((suf, 'table', 'max rel diff %.2e' % d, '' if ok else 'FAIL'))
            bad |= not ok
        elif suf.endswith(('.cov', '.delete', '.part_delete')):
            d = reldiff(np.loadtxt(fr), np.loadtxt(ft))
            rows.append((suf, 'matrix', 'max rel diff %.2e' % d, '' if d <= a.rtol else 'FAIL'))
            bad |= d > a.rtol
        elif suf == '.log':
            x, y = log_lines(fr), log_lines(ft)
            same = x == y
            n = sum(1 for u, v in zip(x, y) if u != v) + abs(len(x) - len(y))
            rows.append((suf, 'log', 'result lines identical (%d lines)' % len(x) if same
                         else '%d of %d result lines differ' % (n, max(len(x), len(y))), ''))
            if not same:
                for u, v in zip(x, y):
                    if u != v:
                        print('   ref : ' + u[:150])
                        print('   test: ' + v[:150])
                        break
    for r in rows:
        print('%-12s %-22s %-7s %s %s' % (a.label, r[0], r[1], r[2], r[3]))
    if a.tsv:
        new = not os.path.exists(a.tsv)
        with open(a.tsv, 'a') as f:
            if new:
                f.write('label\tfile\tkind\tresult\n')
            for r in rows:
                f.write('\t'.join([a.label, r[0], r[1], (r[2] + ' ' + r[3]).strip()]) + '\n')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
