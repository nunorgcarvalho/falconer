#!/usr/bin/env python3
"""fastStatGen on task 09: SuSiE fine-mapping of every trait of every locus of one group,
from the PLINK genotypes of the LD panel and the z-scores.
usage: ours_susie.py SETDIR GROUP OUTDIR THREADS"""
import ctypes
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

SUITE = os.environ.get('SUITE', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'suite'))
sys.path.insert(0, SUITE)
from falconer import build, geno, susie as S  # noqa: E402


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


if __name__ == '__main__':
    setdir, group, out, thr = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    preload_kernels()
    loci = pd.read_csv(os.path.join(setdir, 'loci.tsv'), sep='\t')
    for locus in loci.locus[loci.group == group]:
        t0 = time.time()
        X, snp, Z, traits, N = read_locus(os.path.join(setdir, locus))
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter('always')
            fits = S.susie_rss(Z, X=X, n=N, L=10, nthreads=thr)           # the traits of a locus in one pass
        pip = pd.DataFrame({'SNP': snp})
        rows = []
        for t, f in zip(traits, fits):
            pip[t] = f.pip
            for q in range(len(f.sets) if f.sets is not None else 0):
                s = np.sort(f.sets.cs[q])
                rows.append((locus, t, 'L%d' % (f.sets.cs_index[q] + 1), len(s), f.sets.coverage[q]) +
                            tuple(f.sets.purity[q]) + (','.join(snp[s]),))
        pip.to_csv(os.path.join(out, locus + '.pip.tsv.gz'), sep='\t', index=False)
        pd.DataFrame(rows, columns=['locus', 'trait', 'cs', 'size', 'coverage', 'min_abs_corr', 'mean_abs_corr',
                                    'median_abs_corr', 'variants']).to_csv(os.path.join(out, locus + '.cs.tsv'), sep='\t', index=False)
        print('%s: n = %d, p = %d, iterations %s, %d credible sets, %.2f s%s' % (
            locus, X.shape[0], X.shape[1], ' '.join(str(f.niter) for f in fits), len(rows), time.time() - t0,
            ''.join('; ' + m for m in sorted({str(w.message) for w in wl}))), flush=True)
