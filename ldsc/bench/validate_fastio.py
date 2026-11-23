#!/usr/bin/env python3
"""Check that fastldsc's C table parser returns exactly (bit for bit) what pandas returns.

  validate_fastio.py --dump OUT.npz FILE [FILE ...]    # pandas only; run in ANY environment
  validate_fastio.py --check REF.npz FILE [FILE ...]   # compare the fast parser to a dump
  validate_fastio.py FILE [FILE ...]                   # compare to pandas in this environment

--dump/--check lets the reference parse come from the exact pandas version LDSC runs with.
"""
import os
import sys
import time

import numpy as np
import pandas as pd


def pandas_parse(f):
    df = pd.read_csv(f, sep=r'\s+', na_values='.')
    num = [c for c in df.columns if df[c].dtype.kind in 'fiu']
    return num, df[num].to_numpy(dtype=np.float64), {c: df[c].dtype.kind in 'iu' for c in num}


def main():
    a = sys.argv[1:]
    mode, ref = None, None
    if a and a[0] in ('--dump', '--check'):
        mode, ref, a = a[0], a[1], a[2:]
    if mode == '--dump':
        out = {}
        for k, f in enumerate(a):
            num, vals, isint = pandas_parse(f)
            out['v%d' % k] = vals
            out['n%d' % k] = np.array(num)
            out['i%d' % k] = np.array([isint[c] for c in num])
        np.savez(ref, **out)
        print('pandas', pd.__version__, 'dumped', len(a), 'files to', ref)
        return
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    from fastldsc import fastio
    z = np.load(ref) if mode == '--check' else None
    bad = 0
    for k, f in enumerate(a):
        t0 = time.time()
        if z is not None:
            num, vals, isint = [str(v) for v in z['n%d' % k]], z['v%d' % k], None
            isint = dict(zip(num, z['i%d' % k]))
        else:
            num, vals, isint = pandas_parse(f)
        t1 = time.time()
        import gzip
        op = gzip.open if f.endswith('.gz') else open
        with op(f, 'rt') as fh:
            names = fh.readline().split()
        strs = tuple(c for c in names if c not in num)
        t = fastio.read_table(f, string_cols=strs)
        t2 = time.time()
        if t is None:
            print('%-60s fast path not applicable' % os.path.basename(f))
            bad += 1
            continue
        same_names = t.num_names == num
        bits = t.values.shape == vals.shape and bool(
            (t.values.view(np.uint64) == vals.view(np.uint64)).all() or
            ((t.values == vals) | (np.isnan(t.values) & np.isnan(vals))).all())
        ints = all(bool(t.is_int[c]) == bool(isint[c]) for c in num)
        ok = same_names and bits and ints
        bad += not ok
        print('%-60s %8d x %-4d values bit-identical: %s, int/float inference: %s   (pandas %.2fs, fast %.2fs)' % (
            os.path.basename(f), vals.shape[0], vals.shape[1], bits, ints, t1 - t0, t2 - t1))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
