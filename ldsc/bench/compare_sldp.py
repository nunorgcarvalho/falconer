#!/usr/bin/env python3
"""
Compare SLDP outputs of two implementations.

  compare_sldp.py svd  DIR_A DIR_B          per-LD-block .R.npz / .R2.npz
  compare_sldp.py tab  FILE_A FILE_B        .RV.gz / .pss.gz / .info / .gwresults tables

SVD files are compared as operators: singular vectors are only defined up to sign (and
up to rotation within near-degenerate singular values), so we compare the truncation
rank k, the retained spectrum, and the reconstructed matrix U diag(s) U' (relative
Frobenius error, computed without forming the m x m matrix).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd


def recon_err(a, b):
    Ua, sa, Ub, sb = a['U'], a['svs'], b['U'], b['svs']
    # ||Ua Sa Ua' - Ub Sb Ub'||_F evaluated in an orthonormal basis of span[Ua, Ub]
    Q, _ = np.linalg.qr(np.hstack([Ua, Ub]))
    Pa, Pb = Q.T @ Ua, Q.T @ Ub
    D = (Pa * sa) @ Pa.T - (Pb * sb) @ Pb.T
    return np.linalg.norm(D) / max(np.linalg.norm(sa), 1e-300)


def svd(da, db):
    bad = 0
    for kind in ('R', 'R2'):
        fa = sorted(glob.glob(os.path.join(da, '*.%s.npz' % kind)))
        n = kdiff = 0
        worst_s = worst_r = 0.0
        missing = 0
        for f in fa:
            g = os.path.join(db, os.path.basename(f))
            if not os.path.exists(g):
                missing += 1
                continue
            a, b = np.load(f), np.load(g)
            n += 1
            if a['U'].shape != b['U'].shape:
                kdiff += 1
                continue
            if a['svs'].size == 0:           # a single print SNP: nothing retained (both)
                continue
            worst_s = max(worst_s, float(np.max(np.abs(a['svs'] - b['svs']) / np.abs(a['svs']).max())))
            worst_r = max(worst_r, float(recon_err(a, b)))
        only_b = len(set(os.path.basename(x) for x in glob.glob(os.path.join(db, '*.%s.npz' % kind))) -
                     set(os.path.basename(x) for x in fa))
        print('%-3s blocks compared %d, missing in B %d, only in B %d, different shape %d, '
              'max rel spectrum diff %.2e, max rel reconstruction diff %.2e' %
              (kind, n, missing, only_b, kdiff, worst_s, worst_r))
        bad += kdiff + (worst_r > 1e-6) + (worst_s > 1e-8)
    print('PASS' if not bad else 'DIFFERENT')
    return bad


def tab(fa, fb, rtol=1e-6):
    a = pd.read_csv(fa, sep='\t')
    b = pd.read_csv(fb, sep='\t')
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        print('DIFFERENT shape/columns', a.shape, b.shape)
        return 1
    bad = 0
    worst = (0.0, None)
    for c in a.columns:
        if a[c].dtype == object or b[c].dtype == object:
            if not (a[c].astype(str).values == b[c].astype(str).values).all():
                print('column', c, 'differs (strings)')
                bad += 1
            continue
        x, y = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        if (np.isnan(x) != np.isnan(y)).any():
            print('column', c, 'NaN pattern differs: %d' % (np.isnan(x) != np.isnan(y)).sum())
            bad += 1
            continue
        ok = ~np.isnan(x)
        if not ok.any():
            continue
        scale = np.abs(x[ok]).max()
        d = np.abs(x[ok] - y[ok]).max() / (scale if scale > 0 else 1.0)
        if d > worst[0]:
            worst = (d, c)
        if d > rtol:
            print('column', c, 'max diff / column scale = %.3e' % d)
            bad += 1
    print('%s  rows %d  cols %d  worst column-scaled diff %.2e (%s)' %
          ('PASS' if not bad else 'DIFFERENT', len(a), len(a.columns), worst[0], worst[1]))
    return bad


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'svd':
        sys.exit(1 if svd(sys.argv[2], sys.argv[3]) else 0)
    rt = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-6
    sys.exit(1 if tab(sys.argv[2], sys.argv[3], rt) else 0)
