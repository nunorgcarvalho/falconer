"""
Signed LD profile regression (SLDP; Reshef et al. 2018, https://github.com/yakirr/sldp):
the four programs preprocessrefpanel / preprocessannot / preprocesspheno / sldp, with the
same file formats and estimators.

What is done differently
------------------------
preprocessrefpanel
    R_print = X_p'X_p / n has rank <= n (number of reference individuals), yet SLDP takes
    a full SVD of the (print SNPs x n) matrix (computing an m_p x m_p basis) and a full
    m_p x m_p SVD of R2 = X_p' (X X') X_p / n^2.  Here both come from thin
    decompositions: an economy SVD X_p' = U s W', and for R2 the eigen-decomposition of
    the small r x r matrix s W' (XX') W s / n^2 (R2 = U [..] U').  Same spectra, same
    truncation rule, same column spaces; cost O(m_p n^2) instead of O(m_p^3).
preprocessannot
    SLDP decodes the genotypes of every LD block again for every annotation file.  Here
    a chromosome is decoded once and R v is computed for all annotations of all files
    together (one matrix product per block), touching only SNPs with non-zero values.
preprocesspheno / sldp
    Same algebra, organised per LD block on plain arrays instead of DataFrame slices;
    several traits can be run against one in-memory set of signed LD profiles
    (--pss-chr a b c); the leave-one-out sums of the jackknife are total-minus-block
    rather than re-summed (O(B) instead of O(B^2)); and the sign-flipping null
    continues NumPy's own Mersenne-Twister stream in C, so for a given --seed the
    empirical p-values are the same as SLDP's, several times faster.
"""
import gzip
import os
import time

import numpy as np
import pandas as pd

from . import fastio
from . import kernel
from falconer import geno
from . import regressions as reg
from . import sumstats as ss
from .util import TIMER

MHC = [25684587, 35455756]
_T = np.zeros(625, dtype=bool)
_F = np.zeros(625, dtype=bool)
_T[:] = ss._MATCH_TAB
_F[:] = ss._FLIP_TAB


# --------------------------------------------------------------------------
# reference panel helpers (gprim.dataset.Dataset)
# --------------------------------------------------------------------------
def read_ldblocks(fname):
    ldblocks = pd.read_csv(fname, sep=r'\s+', header=None, names=['chr', 'start', 'end'])
    mhc = (ldblocks.chr == 'chr6') & (ldblocks.end > MHC[0]) & (ldblocks.start < MHC[1])
    return ldblocks[~mhc]


def read_bim(bfile_chr, c):
    return pd.read_csv(bfile_chr + str(c) + '.bim', names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'], sep='\t')


def chr_blocks(ldblocks, bim, c):
    '''(block label, first SNP, one-past-last SNP) for the LD blocks of chromosome c.'''
    cb = ldblocks[ldblocks.chr == 'chr' + str(c)]
    s = np.searchsorted(bim.BP.values, cb.start.values)
    e = np.searchsorted(bim.BP.values, cb.end.values)
    return list(zip(cb.index.values, s, e))


class Panel(object):
    """Standardised genotypes of one chromosome of the reference panel, by block (decoded
    by the suite's shared genotype reader, falconer.geno)."""

    def __init__(self, bfile_chr, c, nthreads=1):
        self.b = geno.Bed(bfile_chr + str(c), mmap=True)
        self.n = self.b.n
        self._one = None

    def stdX(self, rows):
        """(len(rows), n) matrix: row j = SNP rows[j], count of A2, missing calls set to the
        mean, unit variance over the n individuals (monomorphic SNPs: 0)."""
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        X = self.b.standardized(rows, mode=2, zero_mono=True, flip=np.ones(len(rows), dtype=np.uint8))
        X *= np.sqrt(self.n / (self.n - 1.0))              # s.d. with denominator n
        return X


def _printmask(bim, print_snps):
    return pd.Index(print_snps).get_indexer(bim.SNP.values) >= 0


# --------------------------------------------------------------------------
# preprocessrefpanel
# --------------------------------------------------------------------------
def truncated(svs, pct):
    '''Number of leading singular values that keep at least `pct` percent of the spectrum.

    SLDP's preprocessrefpanel uses argmax(cumsum >= pct), which is one short (it can keep 0
    values, or drop the one that crosses the threshold); this counts the crossing value too,
    and keeps every value when rounding stops the cumulative share short of `pct`.'''
    svs = np.asarray(svs, dtype=np.float64)
    if svs.size == 0:
        return 0
    reached = np.cumsum(svs) / svs.sum() >= pct / 100.
    return int(np.argmax(reached)) + 1 if reached.any() else int(svs.size)


def block_svds(Xt, mask, spectrum_percent, do_R2=True):
    '''Xt: (m, n) standardised genotypes of a block (rows = SNPs); mask: print SNPs.
    Returns (U, svs) of R restricted to print SNPs and of R2, truncated as in SLDP.'''
    n = Xt.shape[1]
    Xp = Xt[mask]                                    # m_p x n  (= X_print')
    U, sv, Wt = np.linalg.svd(Xp, full_matrices=False)
    svs = sv ** 2 / n
    k = truncated(svs, spectrum_percent)
    R = (U[:, :k], svs[:k])
    if not do_R2:
        return R, None
    # R2 = X_p' (X X') X_p / n^2 = U [ s W' K W s / n^2 ] U',  K = X X' (n x n)
    K = Xt.T @ Xt
    B = (Wt * sv[:, None]) @ K @ (Wt.T * sv[None, :]) / float(n) ** 2
    ev, Q = np.linalg.eigh((B + B.T) / 2)
    o = np.argsort(ev)[::-1]
    ev, Q = np.maximum(ev[o], 0.0), Q[:, o]
    k2 = truncated(ev, spectrum_percent)
    return R, (U @ Q[:, :k2], ev[:k2])


def preprocessrefpanel(args):
    ldblocks = read_ldblocks(args.ld_blocks)
    print(len(ldblocks), 'loci after removing MHC')
    print_snps = pd.read_csv(args.print_snps, header=None, names=['SNP']).SNP.values
    print(len(print_snps), 'print snps')
    d = os.path.dirname(args.svd_stem)
    if d and not os.path.exists(d):
        os.makedirs(d)
    do_R2 = not getattr(args, 'no_R2', False)
    # every (chromosome, LD block) is an independent task: forked workers decode the
    # block, decompose it and write its files
    meta, tasks = {}, []
    for c in args.chroms:
        print('loading chr', c, 'of', list(args.chroms))
        bim = read_bim(args.bfile_chr, c)
        meta[c] = (_printmask(bim, print_snps), Panel(args.bfile_chr, c, 1))
        tasks += [(c, name, s, e) for name, s, e in chr_blocks(ldblocks, bim, c)]
    # largest blocks first, so that the workers finish together
    order = sorted(range(len(tasks)), key=lambda t: tasks[t][2] - tasks[t][3])

    def one(t):
        c, name, s, e = tasks[order[t]]
        pm, panel = meta[c]
        mask = pm[s:e]
        if mask.sum() == 0:
            return name, False
        R, R2 = block_svds(panel.stdX(np.arange(s, e)), mask, args.spectrum_percent, do_R2)
        np.savez('{}{}.R'.format(args.svd_stem, name), U=R[0], svs=R[1])
        if R2 is not None:
            np.savez('{}{}.R2'.format(args.svd_stem, name), U=R2[0], svs=R2[1])
        return name, True

    with TIMER('SVDs'):
        res = ss._pmap_fork(one, len(tasks), args.n_threads)
    for name, ok in sorted(res):
        if not ok:
            print('no print snps found in block', name)
    print('done')


# --------------------------------------------------------------------------
# allele reconciliation (gprim.annotation.reconciled_to)
# --------------------------------------------------------------------------
def _codes(col):
    return pd.Series(col).astype(str).str.upper().map(ss._ACODE).fillna(4).to_numpy().astype(np.int32)


def reconcile(ref, df, colnames, missing_val, extra=()):
    '''Values of df[colnames] aligned to the rows of ref (SNP, A1, A2): sign flipped where
    the alleles are swapped, missing_val where the SNP is absent or its alleles do not
    match.  Returns (values (m, k), {name: column} for `extra`, mask of matched SNPs).
    Assumes SNP ids are unique in both (as SLDP effectively does).'''
    idx = pd.Index(df['SNP'].values)
    if not idx.is_unique or not pd.Index(ref['SNP'].values).is_unique:
        raise ValueError('duplicate SNP ids: not supported')
    j = idx.get_indexer(ref['SNP'].values)
    present = j >= 0
    jj = np.maximum(j, 0)
    code = ((_codes(ref['A1'].values) * 5 + _codes(ref['A2'].values)) * 5 +
            _codes(df['A1'].values)[jj]) * 5 + _codes(df['A2'].values)[jj]
    match = present & _T[code]
    flip = match & _F[code]
    vals = np.full((len(ref), len(colnames)), float(missing_val))
    src = df[list(colnames)].to_numpy(dtype=np.float64)
    vals[match] = src[jj[match]]
    vals[flip] *= -1
    out = {}
    for nm in extra:                                 # carried over wherever the SNP is present
        v = np.full(len(ref), np.nan)
        v[present] = df[nm].to_numpy(dtype=np.float64)[jj[present]]
        out[nm] = v
    return vals, out, match


# --------------------------------------------------------------------------
# preprocessannot
# --------------------------------------------------------------------------
def _annot_names(fname):
    cols = pd.read_csv(fname, nrows=1, sep=r'\s+').columns.values
    return [x for x in cols if x not in ['SNP', 'CHR', 'CM', 'BP', 'A1', 'A2']]


def preprocessannot(args):
    ldblocks = read_ldblocks(args.ld_blocks)
    print(len(ldblocks), 'loci after removing MHC')
    print_snps = pd.read_csv(args.print_snps, header=None, names=['SNP']).SNP.values
    print(len(print_snps), 'print snps')
    t0 = time.time()

    def one_chrom(c):
        bim = read_bim(args.bfile_chr, c)
        frq = pd.read_csv(args.bfile_chr + str(c) + '.frq', sep=r'\s+', header=0)
        if len(frq) == len(bim) and (frq.SNP.values == bim.SNP.values).all():
            maf = frq.MAF.values
        else:
            maf = pd.Series(frq.MAF.values, index=frq.SNP.values).reindex(bim.SNP.values).values
        m = len(bim)
        pm = _printmask(bim, print_snps)
        sets = []
        for stem in args.sannot_chr:
            f = stem + str(c) + '.sannot.gz'
            names = _annot_names(f)
            a = pd.read_csv(f, compression='gzip', header=0, sep='\t')
            if 'SNP' in a.columns:
                V, _, _ = reconcile(bim, a, names, 0)
            else:
                V = a[names].to_numpy(dtype=np.float64)
            if args.alpha != -1:
                V = V * np.power(2 * maf * (1 - maf), (1. + args.alpha) / 2)[:, None]
            V = np.ascontiguousarray(V, dtype=np.float64)
            info = pd.DataFrame(columns=['M', 'M_5_50', 'sqnorm', 'sqnorm_5_50', 'supp', 'supp_5_50'])
            info['name'] = names
            info.set_index('name', inplace=True)
            c5 = (maf >= 0.05)
            info['M'] = m
            info['sqnorm'] = np.linalg.norm(V, axis=0) ** 2
            info['supp'] = np.linalg.norm(V, ord=0, axis=0)
            info['M_5_50'] = c5.sum()
            info['sqnorm_5_50'] = np.linalg.norm(V[c5], axis=0) ** 2
            info['supp_5_50'] = np.linalg.norm(V[c5], ord=0, axis=0)
            info.to_csv(stem + str(c) + '.info', sep='\t')
            sets.append((stem, names, V))
        Vall = np.hstack([s_[2] for s_ in sets]) if len(sets) > 1 else sets[0][2]
        K = Vall.shape[1]
        RV = np.zeros((m, K))
        panel = Panel(args.bfile_chr, c, 1)
        nzrow = np.any(Vall != 0, axis=1)
        for name, s, e in chr_blocks(ldblocks, bim, c):
            mask = pm[s:e]
            if mask.sum() == 0:
                continue
            nz = np.nonzero(nzrow[s:e])[0]
            if len(nz) == 0:
                continue
            # R v on the print SNPs of the block:  X_p' (X v) / n, using only SNPs with v != 0
            XV = panel.stdX(s + nz).T @ Vall[s + nz]          # n x K
            pr = s + np.nonzero(mask)[0]
            RV[pr] = panel.stdX(pr) @ XV / panel.n
        col0 = 0
        base = bim.loc[pm, ['SNP', 'A1', 'A2']].reset_index(drop=True)
        for stem, names, V in sets:
            k = len(names)
            out = pd.concat([base, pd.DataFrame(V[pm], columns=names),
                             pd.DataFrame(RV[pm, col0:col0 + k], columns=[n_ + '.R' for n_ in names])], axis=1)
            col0 += k
            with gzip.open(stem + str(c) + '.RV.gz', 'wt', compresslevel=6) as fh:
                out.to_csv(fh, index=False, sep='\t')
        return c

    for c in ss._pmap_fork(lambda k: one_chrom(args.chroms[k]), len(args.chroms), args.n_threads):
        print(time.time() - t0, ': finished chr', c)
    print('done')


# --------------------------------------------------------------------------
# preprocesspheno
# --------------------------------------------------------------------------
def _load_R(svd_stem, name):
    f = svd_stem + str(name) + '.R.npz'
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return z['U'], z['svs']


def preprocesspheno(args):
    ldblocks = read_ldblocks(args.ld_blocks)
    print_snps = pd.read_csv(args.print_snps, header=None, names=['SNP'])
    print(len(print_snps), 'svd snps')
    print('reading sumstats', args.sumstats_stem)
    sdf = pd.read_csv(args.sumstats_stem + '.sumstats.gz', sep='\t')
    sdf = sdf[sdf.Z.notnull() & sdf.N.notnull()]
    print('{} snps, {}-{} individuals (avg: {})'.format(len(sdf), np.min(sdf.N), np.max(sdf.N), np.mean(sdf.N)))
    sdf = pd.merge(sdf, print_snps[['SNP']], on='SNP', how='inner')
    print(len(sdf), 'snps typed')
    from falconer import sumstats as _gss
    note = _gss.overlap_note(len(sdf), len(print_snps), os.path.basename(args.sumstats_stem), 'regression SNPs')
    if note:
        print(note)
    print('reading in ld scores')
    ld = pd.concat([pd.read_csv(args.ldscores_chr + str(c) + '.l2.ldscore.gz', sep=r'\s+')
                    for c in range(1, 23)], axis=0)
    suffix = '.l2.M' if args.no_M_5_50 else '.l2.M_5_50'
    M = sum([int(next(open(args.ldscores_chr + str(c) + suffix))) for c in range(1, 23)])
    print(len(ld), 'snps with ld scores')
    ssld = pd.merge(sdf, ld, on='SNP', how='left')
    print(len(ssld), 'hm3 snps with sumstats after merge.')

    # heritability: an LD Score regression of the suite's own implementation (fastldsc --h2:
    # free intercept, two-step estimator, block jackknife) on the typed SNPs.  SLDP itself
    # uses (mean chi2 - 1) / mean(N * L2), i.e. LDSC with the intercept fixed at 1, which
    # counts any confounding or polygenic inflation as heritability.
    meanchi2 = (ssld.Z ** 2).mean()
    d = ssld[ssld.L2.notnull() & ssld.Z.notnull() & ssld.N.notnull()]
    l2 = np.ascontiguousarray(d.L2.to_numpy(dtype=np.float64))
    with np.errstate(divide='raise', invalid='raise'):
        fit = reg.Hsq.fast(np.ascontiguousarray(d.Z.to_numpy(dtype=np.float64)),
                           np.ascontiguousarray(d.N.to_numpy(dtype=np.float64)), l2, np.maximum(l2, 1.0),
                           None, np.array([[float(M)]]), n_blocks=min(200, len(d)), twostep=30, want_lambda=False)
    h2_ldsc = float(np.ravel(fit.tot)[0])
    print('mean chi2:', meanchi2)
    print('LD Score regression: h2g = {:.4f} (se {:.4f}), intercept = {:.4f}'.format(
        h2_ldsc, float(np.ravel(fit.tot_se)[0]), float(np.ravel(fit.intercept)[0])))
    h2g = max(h2_ldsc, 0.03)
    if args.set_h2g:
        h2g = float(args.set_h2g)
        print('h2g set to', h2g)
    sigma2g = h2g / M
    print('h2g used:', h2g, 'sigma2g =', sigma2g)
    dirname = args.sumstats_stem + '.' + args.refpanel_name
    if not os.path.exists(dirname):
        os.makedirs(dirname)
    if 1 in args.chroms:
        print('writing info file')
        pd.DataFrame([{'pheno': args.sumstats_stem.split('/')[-1], 'h2g': h2g, 'sigma2g': sigma2g,
                       'Nbar': sdf.N.mean()}]).to_csv(dirname + '/info', sep='\t', index=False)
    psn = print_snps.SNP.values
    t0 = time.time()

    def one_chrom(c):
        bim = read_bim(args.bfile_chr, c)
        pm = _printmask(bim, psn)
        vals, ex, _ = reconcile(bim, sdf, ['Z'], np.nan, extra=['N'])
        Zv, Nv = vals[:, 0], ex['N']
        typed = ~np.isnan(Zv)
        ahat = Zv / np.sqrt(Nv)
        WI = np.full(len(bim), np.nan)
        Wh = np.full(len(bim), np.nan)
        for name, s, e in chr_blocks(ldblocks, bim, c):
            mask = pm[s:e]
            if mask.sum() == 0:
                continue
            R = _load_R(args.svd_stem, name)
            if R is None or typed[s:e].sum() == 0:
                continue
            U, svs = R
            N = Nv[s:e][typed[s:e]].mean()
            pr = s + np.nonzero(mask)[0]
            x = ahat[pr]
            WI[pr] = x
            ty = np.isfinite(x)
            Ut = U[ty]
            res = np.full(len(pr), np.nan)
            res[ty] = (Ut / (sigma2g * svs ** 2 + svs / N)) @ (Ut.T @ x[ty])
            Wh[pr] = res
        out = pd.DataFrame({'N': Nv[pm], 'Winv_ahat_I': WI[pm], 'Winv_ahat_h': Wh[pm]})
        with gzip.open('{}/{}.pss.gz'.format(dirname, c), 'wt', compresslevel=6) as fh:
            out.to_csv(fh, index=False, sep='\t')
        return c

    for c in ss._pmap_fork(lambda k: one_chrom(args.chroms[k]), len(args.chroms), args.n_threads):
        print(time.time() - t0, ': finished chr', c)
    print('done')


# --------------------------------------------------------------------------
# sldp
# --------------------------------------------------------------------------
def collapse_to_chunks(blocks, numerators, denominators, numblocks):
    '''sldp.chunkstats.collapse_to_chunks.  blocks: DataFrame indexed by LD block with
    columns M_H, chr, start, end, snpind_begin, snpind_end.'''
    M_H = blocks.M_H.fillna(0).values
    totalM = M_H.sum()
    chunksize = totalM / numblocks
    avg = totalM / (M_H != 0).sum()
    ends = [0]
    cur, size = 0, 0
    while cur < len(M_H):
        while size <= max(1, chunksize - avg / 2) and cur < len(M_H):
            size += M_H[cur]
            cur += 1
        size = 0
        ends += [cur]
    labels = blocks.index.values
    chunk_nums, chunk_denoms, rows = [], [], []
    for i, j in zip(ends[:-1], ends[1:]):
        ind = [l for l in labels[i:j] if l in numerators]
        if len(ind) > 0:
            chunk_nums.append(sum([numerators[l] for l in ind]))
            chunk_denoms.append(sum([denominators[l] for l in ind]))
            rows.append({
                'ldblock_begin': min(ind), 'ldblock_end': max(ind) + 1,
                'chr_begin': blocks.loc[min(ind), 'chr'], 'chr_end': blocks.loc[max(ind), 'chr'],
                'bp_begin': blocks.loc[min(ind), 'start'], 'bp_end': blocks.loc[max(ind), 'end'],
                'snpind_begin': blocks.loc[min(ind), 'snpind_begin'],
                'snpind_end': blocks.loc[max(ind), 'snpind_end'],
                'numsnps': sum(blocks.loc[ind, 'M_H'])})
    return chunk_nums, chunk_denoms, pd.DataFrame(rows)


def get_est(num, denom, k, nb):
    ind = list(range(nb)) + [nb + k]
    try:
        return np.linalg.solve(denom[ind][:, ind], num[ind])[-1]
    except np.linalg.LinAlgError:
        return np.nan


def jackknife_se(est, nums, denoms, tot_num, tot_denom, k, nb):
    '''Leave-one-chunk-out jackknife; the leave-one-out sums are total minus chunk.'''
    g = len(nums)
    theta = np.array([get_est(tot_num - nu, tot_denom - de, k, nb) for nu, de in zip(nums, denoms)])
    m = np.ones(g)
    n = m.sum()
    h = n / m
    theta_J = g * est - ((n - m) / n * theta).sum()
    tau = est * h - (h - 1) * theta
    return np.sqrt(np.mean((tau - theta_J) ** 2 / (h - 1)))


def residualize(chunk_nums, chunk_denoms, nb, k):
    q = np.array([num[nb + k] for num in chunk_nums])
    r = np.array([denom[nb + k, nb + k] for denom in chunk_denoms])
    mux = muy = np.zeros(0)
    if nb > 0:
        num = sum(chunk_nums)
        denom = sum(chunk_denoms)
        ATA = denom[:nb][:, :nb]
        muy = np.linalg.solve(ATA, num[:nb])
        mux = np.linalg.solve(ATA, denom[:nb][:, nb + k])
        xiaiT = np.array([d[nb + k, :nb] for d in chunk_denoms])
        yiaiT = np.array([nu[:nb] for nu in chunk_nums])
        aiaiT = np.array([d[:nb][:, :nb] for d in chunk_denoms])
        q = q - xiaiT.dot(muy) - yiaiT.dot(mux) + aiaiT.dot(muy).dot(mux)
        r = r - 2 * xiaiT.dot(mux) + aiaiT.dot(mux).dot(mux)
    return q, r, mux, muy


def signflip(q, T, mode='sum'):
    '''Empirical sign-flipping p-value (sldp.chunkstats.signflip, statistic "sum"), drawing
    from NumPy's global legacy generator exactly as SLDP does.'''
    import scipy.stats as st
    if mode != 'sum':
        raise ValueError('only --stat sum is implemented')
    q = np.ascontiguousarray(q, dtype=np.float64)
    score = q.sum()
    T = int(T)
    null = np.zeros(T)
    current, block = 0, 100000
    lib = kernel.load()
    p = None
    while current < T:
        # draw only the replicates still needed, so p is over T (or fewer) populated draws;
        # the first `take` rows of a block are the same draws, so the stream matches SLDP's
        take = min(block, T - current)
        if lib is not None and not os.environ.get('FASTLDSC_NO_FASTFLIP'):
            st_ = np.random.get_state()
            key = np.ascontiguousarray(st_[1], dtype=np.uint32).copy()
            pos = np.array([st_[2]], dtype=np.int32)
            buf = np.empty(take)
            lib.fl_signflip(kernel.ptr(key), kernel.ptr(pos), kernel.ptr(q), len(q), take, kernel.ptr(buf))
            np.random.set_state((st_[0], key, int(pos[0]), st_[3], st_[4]))
            null[current:current + take] = buf
        else:
            s = (-1) ** np.random.binomial(1, 0.5, size=(take, len(q)))
            null[current:current + take] = s.dot(q)
        current += take
        p = max(1, int((np.abs(null[:current]) >= np.abs(score)).sum())) / float(current)
        if p >= 0.01:
            break
    # z = score / se with se = |score| / sqrt(chi2.isf(p, 1)); written without the division so
    # that score = 0 (p = 1) gives z = 0 rather than 0/0
    z = float(np.sign(score)) * np.sqrt(st.chi2.isf(p, 1))
    return p, z


def _read_RV(stem, c, want_R=True):
    '''Signed LD profile columns (.R) of one chromosome -> (names, matrix).'''
    f = stem + str(c) + '.RV.gz'
    if fastio.available():
        sc = fastio.Scan(f)
        if sc.ok:
            names = [n for n in sc.names if n not in ('SNP', 'CHR', 'CM', 'BP', 'A1', 'A2') and '.R' in n]
            kinds = [1 if n in names else 0 for n in sc.names]
            ok, _, _ = sc.parse(kinds)
            if ok:
                return names, sc.values
    df = pd.read_csv(f, sep='\t')
    names = [n for n in df.columns if n not in ('SNP', 'CHR', 'CM', 'BP', 'A1', 'A2') and '.R' in n]
    return names, df[names].to_numpy(dtype=np.float64)


def sldp(args):
    import scipy.stats as st
    if args.seed is not None:
        np.random.seed(args.seed)
        print('random seed:', args.seed)
    if args.weights not in ('Winv_ahat_h', 'Winv_ahat_hlN', 'Winv_ahat_I'):
        raise ValueError('--weights {} is not implemented in fastsldp'.format(args.weights))
    marg_stems, bg_stems = list(args.sannot_chr), list(args.background_sannot_chr)
    c0 = 22
    marginal_names = sum([_read_RV_names(s_, c0) for s_ in marg_stems], [])
    background_names = sum([_read_RV_names(s_, c0) for s_ in bg_stems], [])
    print('background annotations:', background_names)
    print('marginal annotations:', marginal_names)
    if len(set(background_names) & set(marginal_names)) > 0:
        raise ValueError('the background annotation names and the marginal annotation names must be disjoint sets')
    infos = []
    for s_ in marg_stems:
        tabs = [pd.read_csv(s_ + str(c) + '.info', sep='\t', index_col=0) for c in args.chroms]
        tot = tabs[0]
        for t_ in tabs[1:]:
            tot = tot + t_
        infos.append(tot)
    marginal_infos = pd.concat(infos, axis=0)
    ldblocks = read_ldblocks(args.ld_blocks)
    nb, K = len(background_names), len(background_names) + len(marginal_names)
    pss_list = args.pss_chr if isinstance(args.pss_chr, list) else [args.pss_chr]

    # per chromosome: regression SNPs, LD blocks, signed LD profiles (shared by all traits)
    t0 = time.time()
    chrom_data = {}
    with TIMER('read signed LD profiles'):
        def load(c):
            bim = read_bim(args.bfile_reg_chr, c)
            mats = []
            for s_ in bg_stems + marg_stems:
                names, mat = _read_RV(s_, c)
                if len(mat) != len(bim):
                    raise ValueError('signed LD profile and regression SNPs differ in length')
                mats.append(mat)
            RV = np.ascontiguousarray(np.hstack(mats) if len(mats) > 1 else mats[0])
            if (~np.isfinite(RV)).sum() > 0:
                raise ValueError('There should be no nans in the postprocessed annotation. But there are ' +
                                 str((~np.isfinite(RV)).sum()))
            return bim, RV, chr_blocks(ldblocks, bim, c)
        for c, d in zip(args.chroms, ss._pmap(load, args.chroms, args.n_threads)):
            chrom_data[c] = d

    # per-block numerators / denominators for every trait; each block's SVD is loaded once
    traits = []
    for pss in pss_list:
        info = pd.read_csv(pss + 'info', sep='\t')
        blocks = ldblocks.copy()
        blocks['M_H'] = np.nan
        blocks['snpind_begin'] = np.nan
        blocks['snpind_end'] = np.nan
        traits.append({'pss': pss, 'name': pss.split('/')[-2].replace('.KG3.95', ''),
                       'sigma2g': info.loc[0].sigma2g, 'h2g': info.loc[0].h2g,
                       'num': {}, 'den': {}, 'blocks': blocks})
    with TIMER('per-block numerators / denominators'):
        for c in args.chroms:
            bim, RV, cb = chrom_data[c]
            print(time.time() - t0, ': loading chr', c, 'of', list(args.chroms))
            for tr in traits:
                pdf = pd.read_csv(tr['pss'] + str(c) + '.pss.gz', sep='\t')
                tr['W'] = pdf[args.weights].to_numpy(dtype=np.float64)
                tr['N'] = pdf['N'].to_numpy(dtype=np.float64)
                tr['typed'] = ~np.isnan(tr['W'])
                if args.chi2_thresh > 0:
                    tr['typed'] &= (pdf['Winv_ahat_I'].to_numpy() ** 2 * tr['N'] > args.chi2_thresh)
            for name, s, e in cb:
                f = args.svd_stem + str(name) + '.R.npz'
                have_svd = os.path.exists(f)
                rv = RV[s:e]
                rv_any = bool(rv.any())
                z = None
                ut_rvt_cache = {}
                den_const_cache = {}
                for tr in traits:
                    ty = tr['typed'][s:e]
                    n_ty = int(ty.sum())
                    if n_ty == 0 or not have_svd or not rv_any:
                        tr['blocks'].loc[name, 'M_H'] = 0
                        continue
                    tr['blocks'].loc[name, ['M_H', 'snpind_begin', 'snpind_end']] = [n_ty, s, e]
                    rvt = rv[ty]
                    N = tr['N'][s:e][ty].mean()
                    tr['num'][name] = rvt.T @ tr['W'][s:e][ty] / 1e6
                    ty_key = ty.tobytes()
                    if args.weights == 'Winv_ahat_I':
                        den = den_const_cache.get(ty_key)
                        if den is None:
                            den = (rvt.T @ rvt) / 1e6
                            den_const_cache[ty_key] = den
                        tr['den'][name] = den
                    else:
                        if z is None:
                            z = np.load(f)
                            z = (z['U'], z['svs'])
                        U, svs = z
                        if len(U) != e - s:
                            raise ValueError('regression wgts dimension must match regression snps')
                        # Hoist Ut.T @ rvt across traits sharing the typed SNP mask in this block,
                        # and form rvt.T @ (Ut / d_) @ (Ut.T @ rvt) as (A.T / d_) @ A directly.
                        A = ut_rvt_cache.get(ty_key)
                        if A is None:
                            A = U[ty].T @ rvt
                            ut_rvt_cache[ty_key] = A
                        if args.weights == 'Winv_ahat_hlN':
                            den = den_const_cache.get(ty_key)
                            if den is None:
                                d_ = svs ** 2
                                den = ((A.T / d_) @ A) / 1e6
                                den_const_cache[ty_key] = den
                            tr['den'][name] = den
                        else:
                            d_ = tr['sigma2g'] * svs ** 2 + svs / N
                            tr['den'][name] = ((A.T / d_) @ A) / 1e6

    all_results = []
    for tr in traits:
        if args.seed is not None:           # every trait as in its own single-trait run
            np.random.seed(args.seed)
        pheno_name, sigma2g, h2g = tr['name'], tr['sigma2g'], tr['h2g']
        numerators, denominators, blocks = tr['num'], tr['den'], tr['blocks']
        print('jackknifing')
        chunk_nums, chunk_denoms, chunkinfo = collapse_to_chunks(blocks, numerators, denominators, args.jk_blocks)
        tot_num, tot_denom = sum(chunk_nums), sum(chunk_denoms)
        result_rows = []
        with TIMER('estimates, p-values, jackknife'):
            for i, name in enumerate(marginal_names):
                print(i, name)
                sqnorm = marginal_infos.loc[name[:-2], 'sqnorm']
                supp = marginal_infos.loc[name[:-2], 'supp']
                mu = get_est(tot_num, tot_denom, i, nb)
                row = {'pheno': pheno_name, 'annot': name}
                q, r, mux, muy = residualize(chunk_nums, chunk_denoms, nb, i)
                if args.bothp or not args.fastp:
                    p_emp, z_emp = signflip(q, args.T, mode=args.stat)
                    row['z'] = z_emp
                    row['p'] = p_emp
                if args.bothp or args.fastp:
                    z_fast = np.sum(q) / np.linalg.norm(q)
                    row['z_fast'] = z_fast
                    row['p_fast'] = st.chi2.sf(z_fast ** 2, 1)
                if args.fastp and not args.bothp:
                    row['p'] = row['p_fast']
                    row['z'] = row['z_fast']
                if row['p'] < args.verbose_thresh:
                    fname = args.outfile_stem + '.' + pheno_name + '.' + name
                    print('writing verbose results to', fname)
                    ci = chunkinfo.copy()
                    ci['q'] = q
                    ci['r'] = r
                    ci.to_csv(fname + '.chunks', sep='\t', index=False)
                    pd.DataFrame({'annot': background_names, 'mux': mux, 'muy': muy}).to_csv(
                        fname + '.coeffs', sep='\t', index=False)
                se = jackknife_se(mu, chunk_nums, chunk_denoms, tot_num, tot_denom, i, nb)
                M = marginal_infos.loc[name[:-2], 'M']
                rf = mu * np.sqrt(sqnorm / h2g)
                h2v_over_h2g = rf ** 2 - se ** 2 * sqnorm / (M * sigma2g)
                row['mu'] = mu
                row['se(mu)'] = se
                row['h2g'] = h2g
                row['rf'] = rf
                row['h2v/h2g'] = h2v_over_h2g
                row['h2v'] = h2v_over_h2g * h2g
                row['supp(v)/M'] = supp / M
                result_rows.append(row)
        results = pd.DataFrame(result_rows)
        all_results.append(results)
    results = pd.concat(all_results, ignore_index=True) if len(all_results) > 1 else all_results[0]
    print(results)
    print('writing results to', args.outfile_stem + '.gwresults')
    results.to_csv(args.outfile_stem + '.gwresults', sep='\t', index=False, na_rep='nan')
    print('done')


def _read_RV_names(stem, c):
    cols = pd.read_csv(stem + str(c) + '.RV.gz', nrows=1, sep=r'\s+').columns.values
    return [x for x in cols if x not in ['SNP', 'CHR', 'CM', 'BP', 'A1', 'A2'] and '.R' in x]
