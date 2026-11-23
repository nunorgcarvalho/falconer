#!/usr/bin/env python3
"""Convert an MPH GRM (PREFIX.grm.bin/.grm.iid) to GCTA binary format, optionally restricted
to the individuals listed in a file (one ID per line), for tools that read GCTA GRMs.
usage: mph2gcta.py MPH_PREFIX OUT_PREFIX [KEEP_IDS]"""
import sys
import numpy as np

src, out = sys.argv[1], sys.argv[2]
ids = [ln.strip() for ln in open(src + '.grm.iid')]
n = len(ids)
w = float(np.fromfile(src + '.grm.bin', dtype=np.float32, count=1, offset=4)[0])
v = np.fromfile(src + '.grm.bin', dtype=np.float32, offset=8)
G = np.zeros((n, n), dtype=np.float32)
G[np.triu_indices(n)] = v                 # column-major lower triangle == row-major upper
G = (G + G.T - np.diag(np.diag(G))) / w
if len(sys.argv) > 3:
    keep = [ln.strip() for ln in open(sys.argv[3])]
    pos = {s: i for i, s in enumerate(ids)}
    idx = np.array([pos[s] for s in keep])
    G, ids = G[np.ix_(idx, idx)], keep
G[np.tril_indices(len(ids))].astype(np.float32).tofile(out + '.grm.bin')
np.full(len(ids) * (len(ids) + 1) // 2, w, dtype=np.float32).tofile(out + '.grm.N.bin')
with open(out + '.grm.id', 'w') as f:
    f.writelines('%s\t%s\n' % (s, s) for s in ids)
