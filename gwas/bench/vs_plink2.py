#!/usr/bin/env python3
"""falconer gwas --design population against PLINK 2 `--glm` (linear regression of each
quantitative trait on each variant plus covariates), on the cohort of vs_popstatgensim.py.

    S=gwas/bench/vs_plink2.py; W=$FALCONER_SCRATCH/gwas_bench      # after vs_popstatgensim.py prep
    python3 $S files --work $W                                     # PLINK fileset, phenotype and covariate tables
    /usr/bin/time -v $PLINK2 --bfile $W/plink/child --pheno $W/plink/pheno.txt --covar $W/plink/covar.txt \\
        --glm hide-covar cols=+a1freq --covar-variance-standardize --threads 4 --out $W/plink/plink2
    /usr/bin/time -v python3 bin/falconer gwas --bfile $W/plink/child --pheno $W/plink/pheno.txt \\
        --covar $W/plink/covar.txt --threads 4 --out $W/plink/falconer
    python3 $S compare --work $W

PLINK 2 counts the .bim's A1 (its ALT) like Falconer, so the signs agree.  Its tables carry
about six significant digits, so the comparison is relative, at that precision."""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd


def files(a):
    d = os.path.join(a.work, 'plink')
    os.makedirs(d, exist_ok=True)
    P = np.load(os.path.join(a.work, 'pheno.npz'))
    Y, C, fam, n = P['Y'], P['C'], P['fam'], int(P['n'])
    packed = np.load(os.path.join(a.work, 'child.npy'), mmap_mode='r')
    m = packed.shape[0]
    with open(os.path.join(d, 'child.bed'), 'wb') as f:
        f.write(bytes([0x6c, 0x1b, 0x01]))
        for lo in range(0, m, 4096):
            f.write(np.ascontiguousarray(packed[lo:lo + 4096]).tobytes())
    pd.DataFrame({'CHR': 1, 'SNP': ['s%d' % j for j in range(m)], 'CM': 0, 'BP': np.arange(1, m + 1),
                  'A1': 'A', 'A2': 'C'}).to_csv(os.path.join(d, 'child.bim'), sep='\t', header=False, index=False)
    fid = ['f%d' % f for f in fam]
    iid = ['i%d' % i for i in range(n)]
    pd.DataFrame({'FID': fid, 'IID': iid, 'P': 0, 'M': 0, 'S': 0, 'Y': -9}).to_csv(
        os.path.join(d, 'child.fam'), sep=' ', header=False, index=False)
    ph = pd.DataFrame({'FID': fid, 'IID': iid})
    for t in range(Y.shape[1]):
        ph['y%d' % (t + 1)] = Y[:, t]
    with open(os.path.join(d, 'pheno.txt'), 'w') as f:
        f.write('#')
        ph.to_csv(f, sep='\t', index=False, float_format='%.17g')
    cv = pd.DataFrame({'FID': fid, 'IID': iid})
    for j in range(C.shape[1]):
        cv['c%d' % (j + 1)] = C[:, j]
    with open(os.path.join(d, 'covar.txt'), 'w') as f:
        f.write('#')
        cv.to_csv(f, sep='\t', index=False, float_format='%.17g')
    print('wrote %s: %d individuals, %d SNPs, %d traits, %d covariates' % (d, n, m, Y.shape[1], C.shape[1]))


def compare(a):
    d = os.path.join(a.work, 'plink')
    worst = {}
    for path in sorted(glob.glob(os.path.join(d, 'plink2.*.glm.linear'))):
        trait = path.split('.')[-3]
        p = pd.read_csv(path, sep='\t')
        f = pd.read_csv(os.path.join(d, 'falconer.%s.gwas.tsv' % trait), sep='\t')
        assert (p['ID'].to_numpy() == f['SNP'].to_numpy()).all() and (p['A1'] == f['A1']).all()
        for pc, fc in (('BETA', 'BETA'), ('SE', 'SE'), ('T_STAT', 'T'), ('P', 'P'), ('A1_FREQ', 'FREQ'),
                       ('OBS_CT', 'N_OBS')):
            x, y = p[pc].to_numpy(dtype=float), f[fc].to_numpy(dtype=float)
            ok = np.isfinite(x) & np.isfinite(y) & (np.abs(y) > 0)
            rel = float(np.max(np.abs(x[ok] - y[ok]) / np.abs(y[ok]))) if ok.any() else 0.0
            worst[fc] = max(worst.get(fc, 0.0), rel)
            if pc == 'BETA':
                worst['same NaN'] = worst.get('same NaN', True) and bool(np.array_equal(np.isfinite(x), np.isfinite(y)))
        print('%s: %d SNPs compared' % (trait, len(p)))
    for k, v in worst.items():
        print('  %-8s max relative difference %s' % (k, v))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['files', 'compare'])
    p.add_argument('--work', required=True)
    a = p.parse_args()
    dict(files=files, compare=compare)[a.step](a)


if __name__ == '__main__':
    sys.exit(main())
