#!/usr/bin/env python3
"""Agreement of variance-component estimates with the exact REML solution, in units of the
standard error, over the traits of a many-trait run (bench/cluster/many.sh).

usage: accuracy_table.py OUT_DIR SET            (e.g. /scratch/.../s20k/out ld)
Reads   fast.SET.<traits>.each_exact.<trait>.mq.vc.csv   exact REML (direct solver, double)
        fast.SET.<traits>.each_{chol,pcg}.<trait>.mq.vc.csv
        mph.SET.<trait>.many.mq.vc.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

out, st = sys.argv[1], sys.argv[2]
ex = sorted(glob.glob(os.path.join(out, 'fast.%s.*.each_exact.*.mq.vc.csv' % st)))
rows = []
for f in ex:
    trait = f.split('.')[-4]
    e = pd.read_csv(f)
    cand = {'fastgreml chol': f.replace('each_exact', 'each_chol'),
            'fastgreml pcg': f.replace('each_exact', 'each_pcg'),
            'MPH': os.path.join(out, 'mph.%s.%s.many.mq.vc.csv' % (st, trait))}
    for name, g in cand.items():
        if not os.path.exists(g):
            continue
        d = pd.read_csv(g)
        z = (d['var'].values - e['var'].values) / e['seV'].values
        rows.append(dict(method=name, trait=trait, rms=np.sqrt(np.mean(z ** 2)), max=np.abs(z).max(),
                         se_ratio=np.mean(d['seV'].values / e['seV'].values)))
df = pd.DataFrame(rows)
print('%d traits, %d parameters each' % (len(ex), len(pd.read_csv(ex[0])) if ex else 0))
print(df.groupby('method').agg(rms_diff_in_SE=('rms', lambda v: np.sqrt(np.mean(v ** 2))),
                               max_diff_in_SE=('max', 'max'), mean_SE_ratio=('se_ratio', 'mean')).round(4).to_string())
