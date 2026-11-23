#!/usr/bin/env python3
"""Task 01 (LD Score estimation): compare a submission with ldsc.py's output."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

a = E.args('01_ldscore')
chrs = {'dev': [22], 'test': [21, 10]}[a.set]
checks = {}
for c in chrs:
    for mode in ('plain', 'annot'):
        stem = '%s.%d' % (mode, c)
        ref, sub = os.path.join(a.reference, stem), os.path.join(a.submission, stem)
        if not os.path.exists(sub + '.l2.ldscore.gz'):
            checks[stem] = {'pass': False, 'error': 'missing ' + stem + '.l2.ldscore.gz'}
            continue
        r = pd.read_csv(ref + '.l2.ldscore.gz', sep='\t')
        s = pd.read_csv(sub + '.l2.ldscore.gz', sep='\t')
        res = E.compare_tables(r, s, 'SNP', rtol=0.0, atol=0.0015)
        common = [x for x in r.columns[3:] if x in s.columns]
        if res.get('pass') is not None and common and len(r) == len(s):
            res['values_identical_as_printed'] = float(np.mean(r[common].values == s.set_index('SNP').loc[r.SNP, common].values))
        for ext in ('.l2.M', '.l2.M_5_50'):
            try:
                x = np.array(open(ref + ext).read().split(), dtype=float)
                y = np.array(open(sub + ext).read().split(), dtype=float)
                same = bool(len(x) == len(y) and np.allclose(x, y, rtol=1e-9, atol=1e-9))
            except (OSError, ValueError):
                same = False
            res['same' + ext] = same
            res['pass'] = bool(res.get('pass', False) and same)
        checks[stem] = res
E.finish(a, equivalence=E.merge_checks(checks), accuracy=None,
         steps=lambda label: label.split('.')[1],
         notes='Track B not applicable: the statistic is defined by the published method.')
