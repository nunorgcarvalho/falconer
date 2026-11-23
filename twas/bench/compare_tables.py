#!/usr/bin/env python3
"""Compare two delimited result tables (reference vs. test) up to print rounding.

usage: compare_tables.py REF TEST [--key COL[,COL]] [--sep TAB|WS|,] [--ulp 1] [--label L]
                         [--tsv SUMMARY.tsv] [--ignore COL[,COL]]

Text cells must be equal.  Numeric cells are equal if they differ by at most --ulp units
of the last printed digit (of the coarser of the two): FUSION/FOCUS print rounded numbers,
so a difference of one in the last digit is a rounding tie, not a different result.
Prints the number of cells compared / differing, and the largest relative difference.
Exit status 1 if any cell differs beyond tolerance or the row sets differ.
"""
import argparse
import math
import re
import sys

NUM = re.compile(r'^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$')


def unit(s):
    """size of one unit in the last printed place of a decimal string"""
    m = re.match(r'^[-+]?(\d*)\.?(\d*)(?:[eE]([-+]?\d+))?$', s)
    dec = len(m.group(2)) if m and m.group(2) else 0
    ex = int(m.group(3)) if m and m.group(3) else 0
    return 10.0 ** (ex - dec)


def read(path, sep):
    rows = []
    with open(path) as f:
        for ln in f:
            ln = ln.rstrip('\n')
            if not ln.strip():
                continue
            cells = ln.split() if sep is None else ln.split(sep)
            rows.append([c.strip() for c in cells])
    return rows[0], rows[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ref'); ap.add_argument('test')
    ap.add_argument('--key', default=None)
    ap.add_argument('--sep', default='TAB')
    ap.add_argument('--ulp', type=float, default=1.0)
    ap.add_argument('--rtol', type=float, default=0.0, help='also accept this relative difference')
    ap.add_argument('--label', default='')
    ap.add_argument('--tsv', default=None)
    ap.add_argument('--ignore', default='')
    a = ap.parse_args()
    sep = {'TAB': '\t', 'WS': None, ',': ','}.get(a.sep, a.sep)
    h1, r1 = read(a.ref, sep)
    h2, r2 = read(a.test, sep)
    ign = set(filter(None, a.ignore.split(',')))
    problems = []
    if h1 != h2:
        problems.append('headers differ: %s vs %s' % (h1, h2))
    cols = [c for c in h1 if c in h2 and c not in ign]
    if a.key:
        keys = a.key.split(',')
        k1 = {tuple(r[h1.index(k)] for k in keys): r for r in r1}
        k2 = {tuple(r[h2.index(k)] for k in keys): r for r in r2}
        if set(k1) != set(k2):
            problems.append('row keys differ: %d only in ref, %d only in test' % (
                len(set(k1) - set(k2)), len(set(k2) - set(k1))))
        pairs = [(k1[k], k2[k]) for k in k1 if k in k2]
    else:
        if len(r1) != len(r2):
            problems.append('row counts differ: %d vs %d' % (len(r1), len(r2)))
        pairs = list(zip(r1, r2))
    ncell = nnum = nbad = ntie = 0
    maxrel = 0.0
    examples = []
    for x, y in pairs:
        for c in cols:
            u, v = x[h1.index(c)], y[h2.index(c)]
            ncell += 1
            if u == v:
                continue
            # comma-joined numbers (e.g. MODELCV.R2 with several rows) compare element-wise
            us, vs = u.split(','), v.split(',')
            ok = len(us) == len(vs)
            if ok:
                for p_, q_ in zip(us, vs):
                    if p_ == q_:
                        continue
                    if NUM.match(p_) and NUM.match(q_):
                        fa, fb = float(p_), float(q_)
                        d = abs(fa - fb)
                        tol = a.ulp * max(unit(p_), unit(q_)) * 1.0000001
                        rel = d / max(abs(fa), abs(fb), 1e-300)
                        if d <= tol or rel <= a.rtol:
                            ntie += 1
                            maxrel = max(maxrel, rel)
                        else:
                            ok = False
                    else:
                        ok = False
            if not ok:
                nbad += 1
                if len(examples) < 8:
                    examples.append('%s: ref=%s test=%s  (row %s)' % (c, u, v, x[:3]))
    status = 'OK' if (nbad == 0 and not problems) else 'DIFFERENT'
    line = '%s\t%s\trows=%d cells=%d identical=%d rounding_ties=%d beyond_tolerance=%d max_rel_diff_of_ties=%.1e' % (
        a.label, status, len(pairs), ncell, ncell - ntie - nbad, ntie, nbad, maxrel)
    print(line)
    for p_ in problems + examples:
        print('   ' + p_)
    if a.tsv:
        with open(a.tsv, 'a') as f:
            f.write(line + '\n')
    sys.exit(0 if status == 'OK' else 1)


if __name__ == '__main__':
    main()
