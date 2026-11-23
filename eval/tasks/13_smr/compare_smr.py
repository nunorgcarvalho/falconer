#!/usr/bin/env python3
"""One line of edge.tsv: compare two .smr files with the tolerances of score.py.
usage: compare_smr.py NAME REF.smr OURS.smr REF_EXIT OURS_EXIT [REF_FREQ_LIST OURS_FREQ_LIST]"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

name, rf, of, r1, r2 = sys.argv[1:6]
rd = lambda p: pd.read_csv(p, sep='\t', dtype={'probeID': str, 'Gene': str, 'topSNP': str, 'A1': str, 'A2': str},  # noqa: E731
                           keep_default_na=False, na_values=['NA'])
ok_r, ok_o = os.path.exists(rf) and os.path.getsize(rf) > 0 and r1 == '0', os.path.exists(of) and r2 == '0'
if not ok_r or not ok_o:
    # the published program stopped (or wrote nothing): ours must stop too
    print('\t'.join([name, 'PASS' if (not ok_r and not ok_o) else 'FAIL', 'published program %s, ours %s' % (
        'ran' if ok_r else 'stopped', 'ran' if ok_o else 'stopped')]))
    sys.exit(0)
ref, sub = rd(rf), rd(of)
if len(ref) == 0:
    print('\t'.join([name, 'PASS' if len(sub) == 0 else 'FAIL', 'no probe in the published table, %d in ours' % len(sub)]))
    sys.exit(0)
a = E.compare_tables(ref, sub, 'probeID', rtol=1e-5, atol=1e-300, ignore=('p_HEIDI',))
h = E.compare_tables(ref[['probeID', 'p_HEIDI']], sub[['probeID', 'p_HEIDI']], 'probeID', rtol=1e-4, atol=1e-300)
nh = int(ref.p_HEIDI.notna().sum())
hp = h['pass'] or (nh == 0 and int(sub.p_HEIDI.notna().sum()) == 0 and h['rows_missing'] == 0 and h['rows_extra'] == 0)
fl = ''
if len(sys.argv) > 7 and os.path.exists(sys.argv[6]) and os.path.exists(sys.argv[7]):
    x, y = (set(pd.read_csv(p, sep='\t', dtype=str).SNP) for p in sys.argv[6:8])
    fl = '; SNPs failing the frequency check: %d published, %d ours, %d in both' % (len(x), len(y), len(x & y))
    hp = hp and x == y
print('\t'.join([name, 'PASS' if a['pass'] and hp else 'FAIL',
                 '%d probes, %d missing, %d extra, %d cells outside tolerance (max rel. diff %.1e, %s); %d HEIDI tests, %s outside '
                 'tolerance (max rel. diff %.1e)%s' % (a['rows_reference'], a['rows_missing'], a['rows_extra'],
                                                     a['cells_outside_tolerance'], a['max_rel_diff'], a['worst_column'], nh,
                                                     h.get('cells_outside_tolerance'), h.get('max_rel_diff', 0.0), fl)]))
