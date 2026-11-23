#!/usr/bin/env python3
"""fastStatGen on task 10: colocalisation of every pair of traits of every locus of one
group (coloc.abf, and SuSiE fits + coloc.susie for all pairs in one pass), from the PLINK
genotypes of the LD panel and the z-scores.
usage: ours_coloc.py SETDIR GROUP OUTDIR THREADS"""
import ctypes
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

SUITE = os.environ.get('SUITE', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'suite'))
sys.path.insert(0, SUITE)
from falconer import build, coloc, geno, susie as S  # noqa: E402

PP = ['PP.H%d' % k for k in range(5)]


def preload_kernels():
    """use the C kernels built outside the frozen suite copy (setup/stage_finemap.sh)"""
    kd = os.environ.get('FM_KERNELS')
    for name in ('_susie', '_geno'):
        so = os.path.join(kd or '', name + '.so')
        if kd and os.path.exists(so):
            build._cache[os.path.join(os.path.dirname(os.path.abspath(build.__file__)), name + '.c')] = ctypes.CDLL(so)


def read_locus(d):
    bed = geno.Bed(os.path.join(d, 'geno'))
    X = bed.standardized(np.arange(bed.m), mode=2, zero_mono=True).T      # n x p, Fortran-ordered
    z = pd.read_csv(os.path.join(d, 'zscores.tsv.gz'), sep='\t')
    tr = pd.read_csv(os.path.join(d, 'traits.tsv'), sep='\t')
    assert list(z.SNP) == list(bed.bim.SNP) and list(z.columns[1:]) == list(tr.trait)
    return X, z.SNP.values.astype(object), z[tr.trait].values, tr.trait.tolist(), tr.N.values.astype(float)


def runsusie(Z, X, N, snp, thr):
    """coloc::runsusie for all traits: max_iter = 100, repeated with 100 x more iterations
    for the traits that did not converge"""
    fits = S.susie_rss(Z, X=X, n=N, L=10, max_iter=100, nthreads=thr, names=snp)
    for t, f in enumerate(fits):
        it = 100
        while not fits[t].converged:
            it *= 100
            fits[t] = S.susie_rss(Z[:, t], X=X, n=N[t], L=10, max_iter=it, nthreads=thr, names=snp)
    return fits


if __name__ == '__main__':
    setdir, group, out, thr = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    preload_kernels()
    loci = pd.read_csv(os.path.join(setdir, 'loci.tsv'), sep='\t')
    for locus in loci.locus[loci.group == group]:
        t0 = time.time()
        X, snp, Z, traits, N = read_locus(os.path.join(setdir, locus))
        p, T = Z.shape
        rows = []
        for i in range(T):
            for j in range(i + 1, T):
                nu, pp = coloc.abf(Z[:, i] / np.sqrt(N[i]), np.full(p, 1.0 / N[i]), Z[:, j] / np.sqrt(N[j]), np.full(p, 1.0 / N[j]))
                rows.append((locus, traits[i], traits[j], nu) + tuple(pp))
        pd.DataFrame(rows, columns=['locus', 'trait1', 'trait2', 'nsnps'] + PP).to_csv(
            os.path.join(out, locus + '.coloc_abf.tsv'), sep='\t', index=False)
        t1 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fits = runsusie(Z, X, N, snp, thr)
        t2 = time.time()
        tab = coloc.susie_multi(fits, traits)
        cols = ['locus', 'trait1', 'trait2', 'idx1', 'idx2', 'hit1', 'hit2', 'nsnps'] + PP
        if len(tab):
            tab = tab.rename(columns={c + '.abf': c for c in PP})
            tab['locus'] = locus
            tab['idx1'] += 1                                           # effect index, 1-based as in R
            tab['idx2'] += 1
            tab = tab[cols]
        else:
            tab = pd.DataFrame(columns=cols)
        tab.to_csv(os.path.join(out, locus + '.coloc_susie.tsv'), sep='\t', index=False)
        print('%s: n = %d, p = %d; abf %.2f s; susie %.2f s (iterations %s); coloc.susie %.2f s, %d rows' % (
            locus, X.shape[0], p, t1 - t0, t2 - t1, ' '.join(str(f.niter) for f in fits), time.time() - t2, len(tab)), flush=True)
