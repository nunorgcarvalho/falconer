#!/usr/bin/env python3
"""
Compare PRS-CS output files of two runs.

    python bench/compare.py LABEL DIR_A DIR_B [--prefix P] [--map OLD=NEW]

Every file of DIR_A whose name starts with P is compared with the file of the same name in
DIR_B (after the optional prefix renaming): byte-identical or not, and for the numeric
columns the number of differing entries, the largest relative difference and the correlation.
Prints one line per file and a summary line; exit status 0 if all files are byte-identical.
"""
import argparse
import os
import sys

import numpy as np


def numeric(path):
    rows = [l.split('\t') for l in open(path).read().splitlines()]
    k = 5 if len(rows) and len(rows[0]) > 2 else 1
    return np.array([[float(x) for x in r[k:]] for r in rows]), [tuple(r[:k]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('label')
    ap.add_argument('dir_a')
    ap.add_argument('dir_b')
    ap.add_argument('--prefix', default='')
    ap.add_argument('--map', default=None, help='OLD=NEW: file-name prefix in DIR_A -> prefix in DIR_B')
    ap.add_argument('--contains', default='', help='only files whose name contains this string')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    files = sorted(f for f in os.listdir(a.dir_a) if f.startswith(a.prefix) and f.endswith('.txt') and a.contains in f)
    n_same = n_miss = 0
    worst, n_val, n_diff, min_r = 0.0, 0, 0, 1.0
    for f in files:
        g = f
        if a.map:
            old, new = a.map.split('=')
            g = new + f[len(old):] if f.startswith(old) else f
        pa, pb = os.path.join(a.dir_a, f), os.path.join(a.dir_b, g)
        if not os.path.exists(pb):
            n_miss += 1
            print('%s\t%s\tMISSING in %s' % (a.label, f, a.dir_b))
            continue
        same = open(pa, 'rb').read() == open(pb, 'rb').read()
        xa, ia = numeric(pa)
        n_val += xa.size
        if same:
            n_same += 1
            if not a.quiet:
                print('%s\t%s\tbyte-identical\t%d values' % (a.label, f, xa.size))
            continue
        xb, ib = numeric(pb)
        if ia != ib or xa.shape != xb.shape:
            print('%s\t%s\tDIFFERENT SNPs / shape' % (a.label, f))
            worst = float('inf')
            continue
        d = xa != xb
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = np.where(d, np.abs(xa - xb) / np.maximum(np.abs(xa), np.abs(xb)), 0.0)
        r = float(np.corrcoef(xa.ravel(), xb.ravel())[0, 1])
        n_diff += int(d.sum())
        worst = max(worst, float(rel.max()))
        min_r = min(min_r, r)
        print('%s\t%s\t%d of %d values differ\tmax rel diff %.3g\tmedian rel diff of differing %.3g\tcorrelation %.10f'
              % (a.label, f, int(d.sum()), xa.size, rel.max(), np.median(rel[d]), r))
    print('%s\tSUMMARY\t%d files\t%d byte-identical\t%d missing\t%d values\t%d differ\tmax rel diff %.3g\tmin correlation %.10f'
          % (a.label, len(files), n_same, n_miss, n_val, n_diff, worst, min_r))
    sys.exit(0 if n_same == len(files) and files else 1)


if __name__ == '__main__':
    main()
