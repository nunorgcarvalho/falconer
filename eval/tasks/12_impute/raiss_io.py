#!/usr/bin/env python3
"""Glue around the published tool (RAISS 4.0.1) for task 12.

  raiss_io.py prep    --suite REPO --bfile PANEL.@ --chr 22 [..] --data DIR --work DIR --regions REGIONS.csv
        work/ref/chr<c>.{bed,bim,fam}  links to the panel under the names RAISS expects
        work/regions.csv                 RAISS's LD regions of these chromosomes
        work/z/z_<trait>_chr<c>.txt      rsID pos A0 A1 Z, alleles and sign aligned to the panel (A0 = the
                                         panel's first allele), restricted to panel SNPs
  raiss_io.py ld      --work DIR --chr 22
        LD of every region of the chromosome as RAISS computes it (raiss.ld_matrix: PLINK --r within 50
        SNPs and 3 Mb, pairs with r2 <= 0.4 dropped), into work/ld
  raiss_io.py collect --work DIR --data DIR --out OUTDIR --ridge 0.1
        RAISS's z_<trait>_chr<c>.txt -> OUTDIR/imp.<trait>.sumstats.gz (SNP A1 A2 Z N CHR BP IMPUTED R2).
        R2 is RAISS's explained variance, imputation_R2 + ridge (the quantity it rescales Z by); N is
        the study's N for typed SNPs and missing for imputed ones (RAISS reports none).
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('cmd', choices=['prep', 'ld', 'collect'])
ap.add_argument('--suite')
ap.add_argument('--bfile')
ap.add_argument('--chr', nargs='+')
ap.add_argument('--data')
ap.add_argument('--work', required=True)
ap.add_argument('--regions')
ap.add_argument('--out')
ap.add_argument('--ridge', type=float, default=0.1)
a = ap.parse_args()

if a.cmd == 'prep':
    sys.path.insert(0, a.suite)
    from falconer import sumstats as gss
    for sub in ('ref', 'z', 'ld', 'imputed'):
        os.makedirs(os.path.join(a.work, sub), exist_ok=True)
    reg = pd.read_csv(a.regions)
    reg[reg.chr.isin(['chr' + c for c in a.chr])].to_csv(os.path.join(a.work, 'regions.csv'), index=False)
    traits = open(os.path.join(a.data, 'traits.txt')).read().split()
    tabs = {t: gss.read(os.path.join(a.data, t + '.sumstats.gz'), required=('SNP', 'A1', 'A2', 'Z'), optional=('N',)).drop_duplicates('SNP')
            for t in traits}
    pol = gss.LDSC
    for c in a.chr:
        pre = a.bfile.replace('@', c)
        for ext in ('bed', 'bim', 'fam'):
            dst = os.path.join(a.work, 'ref', 'chr%s.%s' % (c, ext))
            if not os.path.lexists(dst):
                os.symlink(pre + '.' + ext, dst)
        bim = pd.read_csv(pre + '.bim', sep=r'\s+', header=None, names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'],
                          dtype={'SNP': str}).drop_duplicates('SNP').set_index('SNP')
        for t, d in tabs.items():
            d = d[d.SNP.isin(bim.index)]
            b = bim.loc[d.SNP.values]
            keep, flip = pol.align(pol.encode(d.A1.values), pol.encode(d.A2.values), pol.encode(b.A1.values), pol.encode(b.A2.values))
            z = np.where(flip, -d.Z.values.astype(float), d.Z.values.astype(float))
            pd.DataFrame({'rsID': d.SNP.values[keep], 'pos': b.BP.values[keep], 'A0': b.A1.values[keep],
                          'A1': b.A2.values[keep], 'Z': z[keep]}).sort_values('pos').to_csv(
                os.path.join(a.work, 'z', 'z_%s_chr%s.txt' % (t, c)), sep='\t', index=False)
elif a.cmd == 'ld':
    from raiss.ld_matrix import generate_genome_matrices
    reg = pd.read_csv(os.path.join(a.work, 'regions.csv'))
    for c in a.chr:
        f = os.path.join(a.work, 'regions.chr%s.csv' % c)
        reg[reg.chr == 'chr' + c].to_csv(f, index=False)
        os.chdir(os.path.join(a.work, 'ld'))                      # RAISS writes ./snp_list.txt
        generate_genome_matrices(f, os.path.join(a.work, 'ref'), os.path.join(a.work, 'ld'), prefix='', suffix='')
else:
    traits = open(os.path.join(a.data, 'traits.txt')).read().split()
    for t in traits:
        n_in = pd.read_csv(os.path.join(a.data, t + '.sumstats.gz'), sep='\t', usecols=['SNP', 'N']).drop_duplicates('SNP').set_index('SNP').N
        parts = []
        for f in sorted(glob.glob(os.path.join(a.work, 'imputed', 'z_%s_chr*.txt' % t))):
            d = pd.read_csv(f, sep='\t')
            c = os.path.basename(f)[:-4].rsplit('_chr', 1)[1]
            imp = d.imputed.astype(str).str.lower().eq('true').values
            r2 = np.where(imp, np.clip(d.imputation_R2.values + a.ridge, 0.0, 1.0), 1.0)
            parts.append(pd.DataFrame({'SNP': d.rsID, 'A1': d.A0, 'A2': d.A1, 'Z': d.Z,
                                       'N': np.where(imp, np.nan, n_in.reindex(d.rsID).values), 'CHR': c, 'BP': d.pos,
                                       'IMPUTED': imp.astype(int), 'R2': np.round(r2, 4)}))
        if parts:
            pd.concat(parts).to_csv(os.path.join(a.out, 'imp.%s.sumstats.gz' % t), sep='\t', index=False, na_rep='NA')
