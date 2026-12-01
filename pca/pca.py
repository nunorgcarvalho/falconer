#!/usr/bin/env python3
'''
falconer pca: principal components of the genotypes of a PLINK .bed, exactly or by a
randomized block Krylov method, from the packed genotypes.

  falconer pca --bfile geno [--pcs 10] [--method auto|exact|randomized] [--keep keep.txt]
               [--tol 1e-4] [--max-iter 50] [--seed 0] [--loadings] [--threads 8] --out out

The components are the leading eigenvectors of the genetic relationship matrix
K = Z Z' / m, Z the genotypes standardized by 2p(1-p) (p the frequency of A1 among the
individuals used, missing calls at the mean, monomorphic SNPs left out of m): the
scaling of PLINK 2 --pca.  See falconer/pca.py for the definitions and the methods:

  exact       Gram matrix of the smaller side and its leading eigenpairs; time
              O(n m min(n, m)), memory min(n, m)^2 doubles
  randomized  randomized block Krylov, stopped when every component's relative residual
              is at most --tol; a few passes over the genotypes, memory O((n + m) k)
  auto        exact when min(n, m) <= 3000, else randomized

Outputs:
    <out>.eigenvec      #FID IID PC1 .. PCk   eigenvectors (unit norm), one row per individual
    <out>.eigenval      the k eigenvalues of K, one per line
    <out>.eigenvec.var  CHR SNP BP A1 A2 PC1 .. PCk   with --loadings: the SNP loadings (right
                        singular vectors of Z, unit norm; they change sign with the counted
                        allele A1)
    <out>.log           what was printed
The sign of each component makes its entry of largest magnitude positive.
Options are accepted with dashes or underscores.
'''
import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def add(name, **kw):
        names = [name] + ([name.replace('-', '_').replace('__', '--', 1)] if '-' in name[2:] else [])
        p.add_argument(*names, **kw)
    add('--bfile', required=True, help='PLINK .bed/.bim/.fam prefix')
    add('--pcs', type=int, default=10, help='number of components (default 10)')
    add('--method', default='auto', choices=['auto', 'exact', 'randomized'])
    add('--keep', default=None, help='individuals to use: FID IID per line')
    add('--tol', type=float, default=1e-4, help="randomized: largest relative residual (default 1e-4)")
    add('--max-iter', type=int, default=50, help='randomized: largest number of Krylov blocks (default 50)')
    add('--block', type=int, default=None, help='randomized: columns per block (default: multiple of 8 >= pcs + 2)')
    add('--seed', type=int, default=0, help='randomized: seed of the start block')
    add('--loadings', action='store_true', help='also write the SNP loadings (<out>.eigenvec.var)')
    add('--out', required=True, help='output prefix')
    add('--threads', type=int, default=1)
    add('--mmap', action='store_true', help='memory-map the .bed instead of reading it')
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    logf = open(a.out + '.log', 'w')

    def log(msg):
        print(msg)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log('falconer pca ' + ' '.join(sys.argv[1:] if argv is None else argv))
    from falconer.threads import pin_blas
    pin_blas(a.threads)
    import numpy as np
    import pandas as pd
    from falconer import geno, pca

    bed = geno.Bed(a.bfile, mmap=a.mmap)
    fam = bed.fam
    log('%d individuals and %d SNPs in %s' % (bed.n, bed.m, a.bfile))
    rows = None
    if a.keep:
        k = pd.read_csv(a.keep, sep=r'\s+', header=None, usecols=[0, 1], dtype=str, comment='#')
        keep = pd.MultiIndex.from_arrays([fam['FID'], fam['IID']]).isin(pd.MultiIndex.from_arrays([k[0], k[1]]))
        rows = np.flatnonzero(keep)
        log('--keep: %d individuals of the .fam' % len(rows))
    res = pca.pca(bed, a.pcs, a.method, individuals=rows, block=a.block, tol=a.tol, max_iter=a.max_iter,
                  seed=a.seed, log=log, n_threads=a.threads)
    f = res.frame(fam).rename(columns={'FID': '#FID'})
    f.to_csv(a.out + '.eigenvec', sep='\t', index=False, float_format='%.8g')
    with open(a.out + '.eigenval', 'w') as fh:
        for v in res.values:
            fh.write('%.8g\n' % v)
    outs = [a.out + '.eigenvec', a.out + '.eigenval']
    if a.loadings:
        cols = {c: np.asarray(bed.bim[c]) for c in ('CHR', 'SNP', 'BP', 'A1', 'A2')}
        for j in range(res.k):
            cols['PC%d' % (j + 1)] = res.loadings[:, j]
        pd.DataFrame(cols).to_csv(a.out + '.eigenvec.var', sep='\t', index=False, float_format='%.8g')
        outs.append(a.out + '.eigenvec.var')
    log('share of trace(K) explained: %s' % ' '.join('%.4g' % x for x in res.explained))
    log('-> %s' % ', '.join(outs))
    log('done in %.1f s' % (time.time() - t0))
    logf.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
