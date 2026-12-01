#!/usr/bin/env python3
'''
falconer gwas: per-SNP linear association of one or many quantitative traits, in a population
sample, within sibships, or in trios, in one pass over a PLINK .bed.

  falconer gwas --bfile geno --pheno pheno.txt [--pheno-name h,bmi] [--covar covar.txt]
                [--design population|sib_difference|trio] [--keep keep.txt] [--threads 8]
                --out out

Inputs: a PLINK 1 binary fileset (--bfile prefix.bed/.bim/.fam); phenotypes and covariates as
whitespace-separated tables with a header whose first two columns are FID and IID (a leading
'#' is ignored, as in PLINK 2 files), matched to the .fam by FID and IID.  Missing values are
NA, NaN, '.' or -9.  An individual is used when every phenotype and covariate is observed;
fit traits with different missing individuals in separate runs.

Designs (see falconer/gwas.py for the model):
  population      y ~ 1 + covariates + x
  sib_difference  y ~ family + covariates + x, families = the .fam FID; only individuals
                  sharing their FID with another used individual count (a family's parents
                  count too when they have phenotypes: leave them out with --keep, or give
                  them no phenotype, for sibling differences only)
  trio            y ~ 1 + covariates + x + (x_mother + x_father): direct and parental
                  effects; parents are the .fam father / mother (PID / MID, the IID of an
                  individual of the same FID in the .fam), and only individuals with both
                  parents genotyped and their own phenotype observed are analysed

Outputs, one file per trait, one row per SNP in .bim order:
    <out>.<trait>.gwas.tsv   CHR SNP BP A1 A2 FREQ N_OBS BETA SE T P
                             (trio: also BETA_PAR SE_PAR T_PAR P_PAR COV)
A1 is the counted allele; FREQ its frequency and N_OBS the number of called genotypes among
the individuals used; missing calls are replaced by the mean of the called ones; T = BETA / SE
and P is two-sided under Student's t; NaN where the SNP has no variation left after the
covariates and the family or parental terms.  <out>.log has what was printed.
Options are accepted with dashes or underscores.
'''
import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

MISSING = ['NA', 'NaN', 'nan', '.', '-9', '-9.0']


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def add(name, **kw):
        names = [name] + ([name.replace('-', '_').replace('__', '--', 1)] if '-' in name[2:] else [])
        p.add_argument(*names, **kw)
    add('--bfile', required=True, help='PLINK .bed/.bim/.fam prefix')
    add('--pheno', required=True, help='phenotype table: FID IID trait ...')
    add('--pheno-name', default=None, help='comma-separated phenotype columns (default: all)')
    add('--covar', default=None, help='covariate table: FID IID covariate ...')
    add('--covar-name', default=None, help='comma-separated covariate columns (default: all)')
    add('--design', default='population', choices=['population', 'sib_difference', 'trio'])
    add('--keep', default=None, help='individuals to use: FID IID per line')
    add('--out', required=True, help='output prefix')
    add('--threads', type=int, default=1)
    add('--block-snps', type=int, default=None, help='SNPs decoded at a time (default: about 64 MB)')
    add('--mmap', action='store_true', help='memory-map the .bed instead of reading it')
    return p


def read_table(path, cols, what):
    import pandas as pd
    with open(path) as f:
        head = f.readline().lstrip('#').split()
    if len(head) < 3 or head[0].upper() != 'FID' or head[1].upper() != 'IID':
        raise SystemExit('%s: the header must start with FID IID, got %s' % (path, ' '.join(head[:3])))
    t = pd.read_csv(path, sep=r'\s+', header=None, skiprows=1, names=head, dtype={head[0]: str, head[1]: str},
                    na_values=MISSING, keep_default_na=False)
    t = t.rename(columns={head[0]: 'FID', head[1]: 'IID'})
    names = [c for c in t.columns[2:]] if cols is None else [c.strip() for c in cols.split(',') if c.strip()]
    miss = [c for c in names if c not in t.columns]
    if miss:
        raise SystemExit('%s: no %s column(s) %s' % (path, what, ', '.join(miss)))
    if t.duplicated(['FID', 'IID']).any():
        raise SystemExit('%s: an individual (FID, IID) appears more than once' % path)
    return t, names


def aligned(t, names, fam):
    """(n, len(names)) values of the table's columns for the .fam rows (NaN when absent)."""
    import numpy as np
    import pandas as pd
    key = pd.MultiIndex.from_arrays([fam['FID'], fam['IID']])
    v = t.set_index(['FID', 'IID'])[names].apply(pd.to_numeric, errors='coerce')
    return np.array(v.reindex(key).to_numpy(dtype=np.float64)), int(key.isin(v.index).sum())


def parents(fam, col):
    """(n,) row index in the .fam of each individual's parent in column col (-1 if none)."""
    import numpy as np
    row = {(f, i): r for r, (f, i) in enumerate(zip(fam['FID'], fam['IID']))}
    return np.array([row.get((f, p), -1) if p != '0' else -1 for f, p in zip(fam['FID'], fam[col])],
                    dtype=np.int64)


def main(argv=None):
    a = build_parser().parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    logf = open(a.out + '.log', 'w')

    def log(msg):
        print(msg)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log('falconer gwas ' + ' '.join(sys.argv[1:] if argv is None else argv))
    from falconer.threads import pin_blas
    pin_blas(a.threads)
    import numpy as np
    import pandas as pd
    from falconer import geno, gwas

    bed = geno.Bed(a.bfile, mmap=a.mmap)
    fam, n = bed.fam, bed.n
    log('%d individuals and %d SNPs in %s' % (n, bed.m, a.bfile))
    pt, pnames = read_table(a.pheno, a.pheno_name, 'phenotype')
    Y, found = aligned(pt, pnames, fam)
    log('%d phenotype(s) for %d individuals of the .fam: %s' % (len(pnames), found, ', '.join(pnames)))
    X, cnames = None, None
    if a.covar:
        ct, cnames = read_table(a.covar, a.covar_name, 'covariate')
        X, found = aligned(ct, cnames, fam)
        log('%d covariate(s) for %d individuals of the .fam: %s' % (len(cnames), found, ', '.join(cnames)))
    if a.keep:
        k = pd.read_csv(a.keep, sep=r'\s+', header=None, usecols=[0, 1], dtype=str, comment='#')
        keep = pd.MultiIndex.from_arrays([fam['FID'], fam['IID']]).isin(pd.MultiIndex.from_arrays([k[0], k[1]]))
        log('--keep: %d individuals of the .fam' % keep.sum())
        Y[~keep] = np.nan
    kw = {}
    if a.design == 'sib_difference':
        kw['family'] = fam['FID'].to_numpy(dtype=str)
    elif a.design == 'trio':
        kw['mother'], kw['father'] = parents(fam, 'MID'), parents(fam, 'PID')
        both = (kw['mother'] >= 0) & (kw['father'] >= 0)
        log('%d individuals have both parents in the .fam' % both.sum())
    res = gwas.assoc(bed, Y, X, design=a.design, traits=pnames, covariate_names=cnames,
                     block_snps=a.block_snps, log=log, n_threads=a.threads, **kw)
    for tr in res.traits:
        path = '%s.%s.gwas.tsv' % (a.out, tr)
        res.frame(tr, bed.bim).to_csv(path, sep='\t', index=False, na_rep='NA', float_format='%.6g')
        e = res.get('lambda_gc', 'direct' if a.design == 'trio' else None, tr)
        log('%s: lambda_GC %.4f -> %s' % (tr, e.estimate, path))
    log('done in %.1f s (decode %.1f s, regressions %.1f s)'
        % (time.time() - t0, res.timing['decode'], res.timing['regress']))
    logf.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
