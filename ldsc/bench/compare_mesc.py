#!/usr/bin/env python3
"""
Compare MESC expression-score outputs of two runs (prefix A vs prefix B, one chromosome):

  compare_mesc.py PREFIX_A PREFIX_B CHR

  .hsq         h2cis / SE / p per gene (REML)          -> max abs differences
  .lasso       per-gene LASSO eQTL weights             -> support overlap, weight correlation
  .gannot.gz   gene -> cis-heritability bin            -> fraction of genes in the same bin
  .G, .ave_h2cis
  .expscore.gz expression scores                       -> per-column correlation / max diff

MESC's LASSO step is itself not reproducible run to run (PLINK chooses the penalty from
random phenotype permutations seeded by the clock), so differences in .lasso / .expscore
are expected between ANY two runs; run this on two runs of the original to see the
baseline level.
"""
import sys

import numpy as np
import pandas as pd


def main():
    a, b, c = sys.argv[1], sys.argv[2], sys.argv[3]
    A, B = ['%s.%s' % (p, c) for p in (a, b)]
    ha = pd.read_csv(A + '.hsq', sep='\t')
    hb = pd.read_csv(B + '.hsq', sep='\t')
    print('hsq: genes %d vs %d' % (len(ha), len(hb)))
    m = ha.merge(hb, on='Gene', suffixes=('_a', '_b'))
    for col in ('h2cis', 'h2cis_se', 'h2cis_p'):
        x, y = m[col + '_a'].to_numpy(float), m[col + '_b'].to_numpy(float)
        nn = np.isnan(x) != np.isnan(y)
        ok = ~np.isnan(x) & ~np.isnan(y)
        d = np.abs(x[ok] - y[ok])
        print('  %-9s common %d  NaN mismatch %d  max|diff| %.5f  n(|diff|>1e-4) %d  n(>1e-3) %d  corr %.6f' %
              (col, len(m), nn.sum(), d.max(), (d > 1.0001e-4).sum(), (d > 1e-3).sum(),
               np.corrcoef(x[ok], y[ok])[0, 1]))
    la = pd.read_csv(A + '.lasso', sep='\t')
    lb = pd.read_csv(B + '.lasso', sep='\t')
    mm = la.merge(lb, on=['GENE', 'SNP'], how='outer', suffixes=('_a', '_b'))
    both = mm.EFFECT_a.notnull() & mm.EFFECT_b.notnull()
    print('lasso: nonzero weights %d vs %d, shared %d; genes %d vs %d' %
          (len(la), len(lb), both.sum(), la.GENE.nunique(), lb.GENE.nunique()))
    f = mm.fillna(0.0)
    print('  weight correlation (union of supports) %.6f; max|diff| on shared %.3g; '
          'sum w^2 %.4f vs %.4f' % (np.corrcoef(f.EFFECT_a, f.EFFECT_b)[0, 1],
                                    np.abs(mm.EFFECT_a - mm.EFFECT_b)[both].max(),
                                    (la.EFFECT ** 2).sum(), (lb.EFFECT ** 2).sum()))
    ga = pd.read_csv(A + '.gannot.gz', sep='\t')
    gb = pd.read_csv(B + '.gannot.gz', sep='\t')
    g = ga.merge(gb, on='Gene', suffixes=('_a', '_b'))
    cols = [x for x in ga.columns if x != 'Gene']
    same = (g[[x + '_a' for x in cols]].to_numpy() == g[[x + '_b' for x in cols]].to_numpy()).all(axis=1)
    print('gannot: genes %d vs %d, common %d, same bin %d' % (len(ga), len(gb), len(g), same.sum()))
    print('G:        ', open(A + '.G').read().strip(), '|', open(B + '.G').read().strip())
    print('ave_h2cis:', open(A + '.ave_h2cis').read().strip(), '|', open(B + '.ave_h2cis').read().strip())
    ea = pd.read_csv(A + '.expscore.gz', sep='\t')
    eb = pd.read_csv(B + '.expscore.gz', sep='\t')
    print('expscore: rows %d vs %d, same SNP order %s' % (len(ea), len(eb),
                                                          len(ea) == len(eb) and (ea.SNP.values == eb.SNP.values).all()))
    if len(ea) == len(eb):
        for col in ea.columns[3:]:
            x, y = ea[col].to_numpy(float), eb[col].to_numpy(float)
            print('  %-18s corr %.6f  max|diff| %.5f  mean %.5f vs %.5f' %
                  (col, np.corrcoef(x, y)[0, 1], np.abs(x - y).max(), x.mean(), y.mean()))


if __name__ == '__main__':
    main()
