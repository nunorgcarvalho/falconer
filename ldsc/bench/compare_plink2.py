#!/usr/bin/env python3
"""
Compare PLINK 2 `--ld-score` output with LDSC-format LD Scores.

  compare_plink2.py PLINK2_PREFIX LDSC_PREFIX [label]

PLINK2_PREFIX.ldscore (+ .ldscore.M, .ldscore.M_5_50) vs LDSC_PREFIX.l2.ldscore.gz
(+ .l2.M, .l2.M_5_50).  LDSC prints 3 decimals and PLINK 2 six significant digits, so
"same to printed precision" means |difference| <= 0.0005 (+ PLINK's own rounding).
Columns are matched by position (PLINK names them <annotation>L2, as LDSC does).
"""
import sys

import numpy as np
import pandas as pd


def main():
    p, l = sys.argv[1], sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else ''
    a = pd.read_csv(p + '.ldscore', sep='\t')
    b = pd.read_csv(l + '.l2.ldscore.gz', sep='\t')
    ca = [c for c in a.columns if c not in ('#CHROM', 'POS', 'ID')]
    cb = [c for c in b.columns if c not in ('CHR', 'SNP', 'BP', 'CM', 'MAF')]
    m = a.merge(b, left_on='ID', right_on='SNP', suffixes=('_p', '_l'))
    if len(ca) != len(cb):
        print('%s DIFFERENT number of columns: %d vs %d' % (label, len(ca), len(cb)))
        sys.exit(1)
    worst, nbad, ntot, cors = 0.0, 0, 0, []
    for x, y in zip(ca, cb):
        xv = m[x + '_p' if x in cb else x].to_numpy(float)
        yv = m[y + '_l' if y in ca else y].to_numpy(float)
        ok = np.isfinite(xv) & np.isfinite(yv)
        d = np.abs(xv[ok] - yv[ok])
        tol = 0.00051 + 1e-5 * np.abs(xv[ok])            # 3 decimals vs 6 significant digits
        worst = max(worst, float(d.max()))
        nbad += int((d > tol).sum())
        ntot += int(ok.sum())
        if np.std(xv[ok]) > 0 and np.std(yv[ok]) > 0:
            cors.append(float(np.corrcoef(xv[ok], yv[ok])[0, 1]))
    Mp = np.loadtxt(p + '.ldscore.M', ndmin=1)
    Ml = np.loadtxt(l + '.l2.M', ndmin=1)
    M5p = np.loadtxt(p + '.ldscore.M_5_50', ndmin=1)
    M5l = np.loadtxt(l + '.l2.M_5_50', ndmin=1)
    print('%s SNPs %d (PLINK 2 %d, LDSC %d), columns %d: max |diff| %.4g, values beyond printed precision %d of %d '
          '(%.3g%%), min column correlation %.6f; M equal %s (max |diff| %.3g), M_5_50 equal %s (max |diff| %.3g)' %
          (label, len(m), len(a), len(b), len(ca), worst, nbad, ntot, 100.0 * nbad / max(ntot, 1),
           min(cors) if cors else float('nan'),
           bool(np.array_equal(Mp, Ml)), float(np.abs(Mp - Ml).max()),
           bool(np.array_equal(M5p, M5l)), float(np.abs(M5p - M5l).max())))


if __name__ == '__main__':
    main()
