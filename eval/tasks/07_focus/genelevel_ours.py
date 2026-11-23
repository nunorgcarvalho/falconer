#!/usr/bin/env python3
"""Gene-level FOCUS with fastStatGen: the same computation as genelevel_pyfocus.py through
fasttwas.focus.compute_pips (enumeration of gene sets in C).

usage: genelevel_ours.py SUITE IN.npz OUT.tsv [focus|susie]
"""
import os
import sys

import numpy as np
import scipy.linalg as lin

sys.path.insert(0, os.path.join(sys.argv[1], 'twas'))
import fasttwas  # noqa: E402,F401
from fasttwas import focus  # noqa: E402

mode = sys.argv[4] if len(sys.argv) > 4 else 'focus'
d = np.load(sys.argv[2])
max_genes = int(d['max_genes'])
zall, Rall, off, ng = d['z'], d['R'], d['offset'].astype(np.int64), d['n_genes'].astype(np.int64)
roff = np.concatenate([[0], np.cumsum(ng * ng)[:-1]])
with open(sys.argv[3], 'w') as out:
    out.write('region\tgene\tpip\tin_cred_set\n')
    for r, rid in enumerate(d['region']):
        m = int(ng[r])
        z = np.ascontiguousarray(zall[off[r]:off[r] + m])
        wcor = np.ascontiguousarray(Rall[roff[r]:roff[r] + m * m].reshape(m, m))
        pp = float(d['prior_prob'][r])
        if mode == 'susie':
            pips, null, _ = focus.susie_pips(z, wcor, pp)
        else:
            pc = float(np.dot(z, lin.lstsq(wcor, z)[0]))
            pips, null = focus.compute_pips([z], [wcor], [pc], pp, max_genes)
            pips, null = pips[0], null[0]
        p = np.concatenate([pips, [null]])
        order = np.argsort(-p, kind='stable')
        csum = np.cumsum(p[order] / p.sum())
        cs = np.zeros(m + 1, dtype=int)
        for i, v in zip(order, csum):
            cs[i] = 1
            if v >= 0.9:
                break
        for g in range(m + 1):
            out.write('%s\t%d\t%.8g\t%d\n' % (rid, g if g < m else -1, p[g], cs[g]))
