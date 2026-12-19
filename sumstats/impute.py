#!/usr/bin/env python3
'''
falconer impute: impute the Z-scores of SNPs that a GWAS did not report from the SNPs it did,
using the LD of a reference panel, for one or many traits at once.  The result is a
summary-statistics file covering the panel's SNPs, to be used as the input of every other
falconer command (a one-time pre-processing step per trait).

  falconer impute --sumstats t1.sumstats.gz [t2.sumstats.gz ...] --bfile 1000G.EUR.QC.@ \\
                  --out imputed [--chr 22] [--threads 8]

Input: summary statistics with columns SNP A1 A2 Z (and N, unless --n is given); a PLINK
reference panel (@ in --bfile stands for the chromosome).  Alleles are aligned to the panel;
strand-ambiguous SNPs are dropped unless --keep-ambiguous.

Method (falconer/impute.py): conditional mean of the untyped Z-scores given the typed ones
under a multivariate normal with the panel's LD.  Each chromosome is cut into windows of
--window base pairs; the SNPs of a window are imputed from the typed SNPs of the window and
--buffer base pairs on each side.  Regularisation as RAISS (--ridge on the diagonal,
--eigen-threshold for the pseudo-inverse) and / or as SSimp (--shrink '2/sqrt(n)').  No LD
matrix is precomputed or stored; all traits typed at the same SNPs share one decomposition
per window.

Output <out>.<trait>.sumstats.gz, one row per typed SNP and per imputed SNP whose predicted
r2 is at least --min-r2:
    SNP A1 A2 Z N      as any summary-statistics file (A1/A2 are the panel's alleles)
    CHR BP IMPUTED R2 LDSCORE
An imputed Z-score has variance R2 under the null; with --scale unit (default) it is divided
by sqrt(R2) and its N is the largest N of the trait in the window times R2, so that the pair
(Z, N) can be used exactly like that of a typed SNP.  --scale raw writes the conditional
mean itself with the unreduced N.
'''
import argparse
import gzip
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sumstats', nargs='+', required=True, help='one file per trait (SNP A1 A2 Z [N]), separated by spaces or commas')
    p.add_argument('--names', nargs='+', default=None, help='trait names (default: file names)')
    p.add_argument('--bfile', required=True, help='PLINK reference panel prefix; @ = chromosome')
    p.add_argument('--chr', nargs='+', default=None, help='chromosomes (default: 1-22 where the panel has a file)')
    p.add_argument('--n', nargs='+', default=None, help='sample size per trait (default: column N)')
    p.add_argument('--window', type=int, default=500000, help='window of SNPs imputed together (bp)')
    p.add_argument('--buffer', type=int, default=125000, help='typed SNPs this far on each side are used too (bp)')
    p.add_argument('--ridge', type=float, default=0.1, help='added to the diagonal of the typed-typed LD matrix')
    p.add_argument('--eigen-threshold', type=float, default=0.1,
                   help='eigen-directions below this fraction of the largest eigenvalue are dropped')
    p.add_argument('--shrink', default='0', help="shrink correlations towards 0: a number, or '2/sqrt(n)' "
                                                 "(n = panel size, as SSimp)")
    p.add_argument('--varying-n', choices=['none', 'dep', 'ind'], default='none',
                   help='account for typed SNPs with different sample sizes (as SSimp --missingness)')
    p.add_argument('--min-typed', type=int, default=4, help='minimum number of typed SNPs to impute a window')
    p.add_argument('--min-r2', type=float, default=0.6, help='imputed SNPs with a lower predicted r2 are not written')
    p.add_argument('--maf', type=float, default=0.0, help='minimum allele frequency in the panel')
    p.add_argument('--scale', choices=['unit', 'raw'], default='unit')
    p.add_argument('--keep-ambiguous', action='store_true', help='keep A/T and C/G SNPs')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--out', required=True)
    return p


_S = {}            # state shared with forked workers


def _window(job):
    """impute one window; returns [(panel indices of imputed SNPs, trait columns, mu, r2, ld score, N)]"""
    import numpy as np
    from falconer import impute as I
    lo_c, hi_c, lo_r, hi_r = job
    opt, bed, Z, N = _S['opt'], _S['bed'], _S['Z'], _S['N']
    cols = np.arange(lo_r, hi_r)
    X, mu, sd = bed.standardized(cols, mode=2, zero_mono=True, want_stats=True)
    frq = mu / 2.0
    ok = (sd > 0) & (np.minimum(frq, 1.0 - frq) >= opt.maf)
    Zr = Z[lo_r:hi_r]
    typed = ~np.isnan(Zr) & ok[:, None]
    core = (cols >= lo_c) & (cols < hi_c) & ok
    groups = {}
    for t in range(Zr.shape[1]):
        key = typed[:, t].tobytes()
        if opt.varying_n != 'none':
            key += N[lo_r:hi_r, t][typed[:, t]].tobytes()
        groups.setdefault(key, []).append(t)
    out = []
    # Several sets of typed SNPs in this window (traits measured at different SNPs): if the
    # union U of what any trait measured is small, one cross-product of the genotypes with U
    # serves all of them, and each set only takes its blocks of it.
    share = None
    if len(groups) > 1:
        U = np.flatnonzero(typed.any(axis=1))
        if 0 < len(U) <= 1.5 * X.shape[1]:
            where = np.full(len(cols), -1)
            where[U] = np.arange(len(U))
            share = ((X @ X[U].T) / (X.shape[1] - 1), where)
    for ts in groups.values():
        mask = typed[:, ts[0]]
        o = np.flatnonzero(mask)
        m = np.flatnonzero(core & ~mask)
        if len(o) < opt.min_typed or len(m) == 0:
            continue
        w = d = None
        No = N[lo_r:hi_r][np.ix_(o, ts)]
        if opt.varying_n != 'none' and np.ptp(No[:, 0]) > 0:
            w, d = I.varying_n(No[:, 0], opt.varying_n)
        if share is not None:
            CU, where = share
            ou = where[o]
            op = I.from_blocks(CU[np.ix_(o, ou)], CU[np.ix_(m, ou)], opt.ridge, opt.eigen_threshold, _S['shrink'], w, d)
        else:
            op = I.operator(X[o], X[m], ridge=opt.ridge, eigen_threshold=opt.eigen_threshold, shrink=_S['shrink'],
                            w_oo=w, d_o=d)
        Zo = Zr[np.ix_(o, ts)]
        out.append((cols[m], np.array(ts), op.apply(Zo), op.r2, op.ld, No.max(axis=0), op.var))
    return out


def main(argv=None):
    opt = build_parser().parse_args(argv)
    # lists may be given with spaces or commas (the other commands of the suite use commas)
    for k in ('sumstats', 'names', 'chr', 'n'):
        v = getattr(opt, k)
        if v is not None:
            v = [x for item in v for x in str(item).split(',') if x != '']
            setattr(opt, k, [float(x) for x in v] if k == 'n' else v)
    from falconer import threads
    par = max(1, opt.threads)
    threads.pin_blas(1)                      # parallelism is over windows (forked workers)
    import numpy as np
    import pandas as pd
    from falconer import geno, impute as I, sumstats as gss
    t0 = time.time()
    names = opt.names or [os.path.basename(p).split('.sumstats')[0].split('.tsv')[0].split('.txt')[0] for p in opt.sumstats]
    if len(names) != len(opt.sumstats) or len(set(names)) != len(names):
        raise SystemExit('--names must give one distinct name per --sumstats file')
    if opt.n is not None and len(opt.n) not in (1, len(names)):
        raise SystemExit('--n must have one value, or one per --sumstats file')
    policy = gss.PRSCS if opt.keep_ambiguous else gss.LDSC
    traits = []
    for k, path in enumerate(opt.sumstats):
        df = gss.read(path, required=('SNP', 'A1', 'A2', 'Z'), optional=('N',))
        df = df[np.isfinite(pd.to_numeric(df['Z'], errors='coerce'))].drop_duplicates('SNP')
        if opt.n is not None:
            df = df.assign(N=opt.n[k % len(opt.n)])
        elif 'N' not in df.columns:
            raise SystemExit('%s has no N column: give --n' % path)
        nv = pd.to_numeric(df['N'], errors='coerce').to_numpy(dtype=float)
        okn = np.isfinite(nv) & (nv > 0)
        if not okn.all():
            # a missing N would make the imputed N of its whole window NaN
            print('%s: %d SNPs without a positive sample size were dropped' % (path, int((~okn).sum())), flush=True)
            df = df[okn]
        traits.append(dict(index=pd.Index(df['SNP'].values), a1=policy.encode(df['A1'].values),
                           a2=policy.encode(df['A2'].values), z=df['Z'].values.astype(float),
                           n=df['N'].values.astype(float)))
    print('read %d trait(s) in %.1fs' % (len(traits), time.time() - t0), flush=True)
    if '@' in opt.bfile:
        chroms = opt.chr or [str(c) for c in range(1, 23) if os.path.exists(opt.bfile.replace('@', str(c)) + '.bed')]
    else:
        chroms = [None]                      # one panel file
    outs = ['%s.%s.sumstats.gz' % (opt.out, nm) for nm in names]
    for f in outs:
        with gzip.open(f, 'wt') as fo:
            fo.write('SNP\tA1\tA2\tZ\tN\tCHR\tBP\tIMPUTED\tR2\tLDSCORE\n')
    T = len(traits)
    tot = np.zeros((T, 3), dtype=np.int64)              # typed, imputed and kept, imputed below threshold
    log = open(opt.out + '.log', 'w')
    log.write(' '.join(sys.argv) + '\n')
    for chrom in chroms:
        tc = time.time()
        bed = geno.Bed(opt.bfile.replace('@', str(chrom)) if chrom is not None else opt.bfile, mmap=True)
        bim = bed.bim
        M = bed.m
        bp = bim['BP'].values.astype(np.int64)
        if np.any(np.diff(bp) < 0) or bim['CHR'].nunique() != 1:
            raise SystemExit('the panel of chromosome %s must hold one chromosome, sorted by position' % chrom)
        r1, r2 = policy.encode(bim['A1'].values), policy.encode(bim['A2'].values)
        snp = bim['SNP'].values
        Z = np.full((M, T), np.nan)
        N = np.full((M, T), np.nan)
        for t, tr in enumerate(traits):
            j = tr['index'].get_indexer(snp)
            have = j >= 0
            jj = np.where(have, j, 0)
            keep, flip = policy.align(tr['a1'][jj], tr['a2'][jj], r1, r2)
            keep &= have
            Z[keep, t] = np.where(flip, -tr['z'][jj], tr['z'][jj])[keep]
            N[keep, t] = tr['n'][jj][keep]
        jobs = []
        start = bp[0]
        while start <= bp[-1]:
            end = start + opt.window
            lo_c, hi_c = np.searchsorted(bp, start), np.searchsorted(bp, end)
            if hi_c > lo_c:
                jobs.append((lo_c, hi_c, np.searchsorted(bp, start - opt.buffer), np.searchsorted(bp, end + opt.buffer)))
            start = end
        _S.update(opt=opt, bed=bed, Z=Z, N=N, shrink=I.shrink_value(opt.shrink, bed.n))
        if par > 1 and len(jobs) > 1:
            import multiprocessing as mp
            with mp.get_context('fork').Pool(min(par, len(jobs))) as pool:
                res = pool.map(_window, jobs, chunksize=max(1, len(jobs) // (8 * par)))
        else:
            res = [_window(j) for j in jobs]
        Zi = np.full((M, T), np.nan)
        R2 = np.full((M, T), np.nan)
        LD = np.full((M, T), np.nan)
        Ni = np.full((M, T), np.nan)
        VAR = np.full((M, T), np.nan)
        for wres in res:
            for idx, ts, mu, r2v, ld, nmax, var in wres:
                Zi[np.ix_(idx, ts)] = mu
                R2[np.ix_(idx, ts)] = r2v[:, None]
                VAR[np.ix_(idx, ts)] = var[:, None]
                LD[np.ix_(idx, ts)] = ld[:, None]
                Ni[np.ix_(idx, ts)] = nmax[None, :]
        a1, a2, chr_col = bim['A1'].values, bim['A2'].values, bim['CHR'].values
        for t in range(T):
            typed = ~np.isnan(Z[:, t])
            good = ~np.isnan(Zi[:, t]) & (R2[:, t] >= opt.min_r2) & (R2[:, t] > 0)
            tot[t] += (typed.sum(), good.sum(), (~np.isnan(Zi[:, t]) & ~good).sum())
            zz = np.where(typed, Z[:, t], np.nan)
            nn = np.where(typed, N[:, t], np.nan)
            if opt.scale == 'unit':
                with np.errstate(invalid='ignore', divide='ignore'):
                    # divided by the null SD of mu, so the imputed Z has unit null variance
                    zz[good] = (Zi[:, t] / np.sqrt(VAR[:, t]))[good]
                nn[good] = (Ni[:, t] * R2[:, t])[good]
            else:
                zz[good] = Zi[good, t]
                nn[good] = Ni[good, t]
            sel = typed | good
            tab = pd.DataFrame({'SNP': snp[sel], 'A1': a1[sel], 'A2': a2[sel], 'Z': np.round(zz[sel], 5),
                                'N': np.round(nn[sel], 1), 'CHR': chr_col[sel], 'BP': bp[sel],
                                'IMPUTED': good[sel].astype(int), 'R2': np.round(np.where(typed, 1.0, R2[:, t])[sel], 4),
                                'LDSCORE': np.round(LD[:, t][sel], 3)})
            tab.to_csv(outs[t], sep='\t', index=False, header=False, mode='a', compression='gzip', na_rep='NA')
        msg = 'chr%s: %d panel SNPs, %d windows, %.1fs' % (bim['CHR'].values[0], M, len(jobs), time.time() - tc)
        print(msg, flush=True)
        log.write(msg + '\n')
    for t, nm in enumerate(names):
        msg = '%s: %d typed SNPs in the panel, %d imputed (r2 >= %g), %d imputed below the threshold and dropped' % (
            nm, tot[t, 0], tot[t, 1], opt.min_r2, tot[t, 2])
        print(msg)
        log.write(msg + '\n')
    log.close()
    print('total time %.1fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
