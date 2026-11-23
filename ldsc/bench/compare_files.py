#!/usr/bin/env python3
"""Compare same-named output files of two runs: compare_files.py PREFIX_A PREFIX_B SUFFIX [SUFFIX ...]
Reports byte-identity (after decompression) and, for tables, the largest numeric difference."""
import gzip
import io
import sys

import numpy as np
import pandas as pd


def rd(p):
    return gzip.open(p, "rb").read() if p.endswith(".gz") else open(p, "rb").read()


a, b = sys.argv[1], sys.argv[2]
for suf in sys.argv[3:]:
    try:
        x, y = rd(a + suf), rd(b + suf)
    except IOError as e:
        print("%-28s missing (%s)" % (suf, e))
        continue
    if x == y:
        print("%-28s identical (%d bytes)" % (suf, len(x)))
        continue
    try:
        dx = pd.read_csv(io.BytesIO(x), sep=r"\s+")
        dy = pd.read_csv(io.BytesIO(y), sep=r"\s+")
        if dx.shape != dy.shape or list(dx.columns) != list(dy.columns):
            print("%-28s DIFFERENT shape %s vs %s" % (suf, dx.shape, dy.shape))
            continue
        nx, ny = dx.select_dtypes("number"), dy.select_dtypes("number")
        d = np.nanmax(np.abs(nx.values - ny.values)) if nx.size else 0.0
        nan = int((nx.isnull().values != ny.isnull().values).sum())
        other = [c for c in dx.columns if c not in nx.columns]
        same = all((dx[c].astype(str).values == dy[c].astype(str).values).all() for c in other)
        ndiff = int((np.abs(nx.values - ny.values) > 0).sum())
        print("%-28s differs: max |diff| %.3g in %d of %d numeric cells, NaN mismatches %d, text columns %s" %
              (suf, d, ndiff, nx.size, nan, "identical" if same else "DIFFERENT"))
    except Exception as e:
        print("%-28s DIFFERENT (not a table: %s)" % (suf, e))
