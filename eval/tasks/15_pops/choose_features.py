#!/usr/bin/env python3
"""Choose the documented subset of the PoPS feature set used by task 15.

    choose_features.py HEADER CONTROL_LIST N_DEV N_TEST SEED OUTDIR

HEADER: the first line of PoPS.features.txt.gz (ENSGID + 57,543 feature names).  The control features
(the published list features_jul17_control.txt) are in both subsets; N_DEV and N_TEST other features are
drawn uniformly at random without replacement (numpy default_rng(SEED)), disjoint between the two.
Writes OUTDIR/{dev,test}.features.txt (in the order of the full file) and OUTDIR/cut_fields.txt (the
1-based fields for `cut -f`, ENSGID first)."""
import sys

import numpy as np

header, control, n_dev, n_test, seed, out = sys.argv[1:7]
cols = open(header).readline().rstrip('\n').split('\t')
ctrl = set(l.strip() for l in open(control) if l.strip())
feat = cols[1:]
assert len(set(feat)) == len(feat), 'duplicate feature names'
is_ctrl = np.array([f in ctrl for f in feat])
rng = np.random.default_rng(int(seed))
pick = rng.permutation(np.flatnonzero(~is_ctrl))[:int(n_dev) + int(n_test)]
sets = {'dev': np.sort(np.r_[pick[:int(n_dev)], np.flatnonzero(is_ctrl)]),
        'test': np.sort(np.r_[pick[int(n_dev):], np.flatnonzero(is_ctrl)])}
for k, ix in sets.items():
    with open('%s/%s.features.txt' % (out, k), 'w') as f:
        f.write('\n'.join(feat[i] for i in ix) + '\n')
allix = np.unique(np.concatenate(list(sets.values())))
with open(out + '/cut_fields.txt', 'w') as f:
    f.write('1,' + ','.join(str(i + 2) for i in allix) + '\n')
print('features in the full set: %d; control features found: %d of %d; dev %d, test %d, union %d'
      % (len(feat), int(is_ctrl.sum()), len(ctrl), len(sets['dev']), len(sets['test']), len(allix)))
