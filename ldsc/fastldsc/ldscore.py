"""
LD Score estimation (ldsc.py --l2), reproducing LDSC's estimator and its exact
set of SNP pairs, computed with the integer kernel in _kernel.c.
"""
import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from . import fastio
from . import kernel
from .util import s_fmt, remove_dtype


# --------------------------------------------------------------------------
# small file readers (same parsing rules as ldscore/parse.py)
# --------------------------------------------------------------------------
def get_compression(fh):
    if fh.endswith('gz'):
        return 'gzip'
    if fh.endswith('bz2'):
        return 'bz2'
    return None


class IDFile(object):
    def __init__(self, fname, colnames, keepcol, fname_end, header=None, usecols=None):
        if fname_end and not fname.endswith(fname_end):
            raise ValueError('{f} filename must end in {f}'.format(f=fname_end))
        self.df = pd.read_csv(fname, header=header, usecols=usecols, sep=r'\s+',
                              compression=get_compression(fname))
        if colnames:
            self.df.columns = colnames
        if keepcol is not None:
            self.IDList = self.df.iloc[:, [keepcol]].astype('object')
        self.n = len(self.df)

    def loj(self, externalDf):
        '''Indices of the elements of self.IDList that appear in externalDf (as in LDSC:
        a left join, so duplicated external IDs behave exactly as they do there).'''
        left = self.IDList.iloc[:, 0].astype(str).to_frame('k')
        right = externalDf.iloc[:, [0]].astype(str)
        right.columns = ['k']
        right['keep'] = True
        z = pd.merge(left, right, how='left', on='k', sort=False)
        return np.nonzero((z['keep'] == True).values)[0]  # noqa: E712


def PlinkBIMFile(fname):
    return IDFile(fname, ['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'], 1, '.bim', usecols=[0, 1, 2, 3, 4, 5])


def PlinkFAMFile(fname):
    return IDFile(fname, ['IID'], 0, '.fam', usecols=[1])


def FilterFile(fname):
    return IDFile(fname, ['ID'], 0, None, usecols=[0])


def AnnotFile(fname):
    return IDFile(fname, None, 2, None, header=0)


def ThinAnnotFile(fname):
    return IDFile(fname, None, None, None, header=0)


def read_cts(fh, match_snps):
    cts = pd.read_csv(fh, sep=r'\s+', na_values='.', compression=get_compression(fh),
                      header=None, names=['SNP', 'ANNOT'])
    if len(cts) != len(match_snps) or not (cts.SNP.values == match_snps).all():
        raise ValueError('--cts-bin and the .bim file must have identical SNP columns.')
    return cts.ANNOT.values


def _filter(fname, noun, verb, merge_obj, log):
    x = FilterFile(fname)
    f = lambda t, n: t.format(noun=noun, verb=verb, fname=fname, num=n)  # noqa: E731
    log.log(f('Read list of {num} {noun} to {verb} from {fname}', len(x.IDList)), stdout_only=True)
    merged = merge_obj.loj(x.IDList)
    if len(merged) > 0:
        log.log(f('After merging, {num} {noun} remain', len(merged)), stdout_only=True)
    else:
        raise ValueError(f('No {noun} retained for analysis', 0))
    return merged


# --------------------------------------------------------------------------
# genotypes
# --------------------------------------------------------------------------
def subsample_indivs(n_all, keep_indivs=None, max_samples=None, seed=0):
    '''Subsample up to `max_samples` individuals without replacement from `keep_indivs` (or
    `0..n_all-1`), returning `(keep_out, subsampled, n_full)` with indices sorted for cache-
    friendly `.bed` access.  When `max_samples` is None or >= the pool size, returns
    `keep_indivs` unchanged.'''
    if keep_indivs is not None:
        pool = np.ascontiguousarray(keep_indivs, dtype=np.int64).reshape(-1)
        if pool.size and (pool.min() < 0 or pool.max() >= n_all):
            raise ValueError('keep_indivs indices out of bounds')
        n_full = int(len(pool))
    else:
        pool = None
        n_full = int(n_all)
    if max_samples is None:
        return pool, False, n_full
    if isinstance(max_samples, bool) or not isinstance(max_samples, (int, np.integer)):
        raise ValueError('max_samples must be an integer >= 3, got %r' % (max_samples,))
    max_s = int(max_samples)
    if max_s < 3:
        raise ValueError('max_samples must be >= 3 (needed for n_ref - 2 bias correction), got %d' % max_s)
    if n_full <= max_s:
        return pool, False, n_full
    rng = np.random.default_rng(int(seed))
    if pool is None:
        sub = np.sort(rng.choice(n_all, size=max_s, replace=False)).astype(np.int64)
    else:
        idx = np.sort(rng.choice(n_full, size=max_s, replace=False))
        sub = np.ascontiguousarray(pool[idx], dtype=np.int64)
    return np.ascontiguousarray(sub, dtype=np.int64), True, n_full


class BedFile(object):
    '''PLINK .bed (SNP-major), memory mapped.  Mirrors LDSC's PlinkBEDFile filters.

    Genotypes are read as LDSC reads them: copies of A2 (the second allele of the .bim
    line; PLINK code 00 = 0, 10 = 1, 11 = 2, 01 = missing).  A SNP is kept when its minor
    allele frequency among the non-missing calls exceeds `mafMin` (default 0, so monomorphic
    SNPs are always dropped) and it is not heterozygous or missing in every individual.
    `standardized` mean-imputes missing calls and divides by the population SD (divisor n).

    `from_packed` / `from_dosage` build the same object from genotypes held in memory.
    `max_samples` (with `seed`) subsamples up to `max_samples` individuals without
    replacement so LD Scores use the exact finite-sample correction r^2 - (1 - r^2)/(n_ref - 2).'''

    def __init__(self, fname, n_all, m_all, keep_snps=None, keep_indivs=None, mafMin=None,
                 nthreads=0, log=None, max_samples=None, seed=0):
        if not fname.endswith('.bed'):
            raise ValueError('.bed filename must end in .bed')
        bps = (n_all + 3) // 4
        raw = np.memmap(fname, dtype=np.uint8, mode='r')
        if len(raw) < 3 or raw[0] != 0x6c or raw[1] != 0x1b:
            raise IOError("Magic number from Plink .bed file not recognized")
        if raw[2] != 1:
            raise IOError("Plink .bed file must be in default SNP-major mode")
        if len(raw) - 3 != bps * m_all:
            raise IOError("Plink .bed file has {n1} bits, expected {n2}".format(
                n1=(len(raw) - 3) * 8, n2=bps * m_all * 8))
        self.raw = raw
        self._setup(raw[3:], n_all, m_all, keep_snps, keep_indivs, mafMin, nthreads, print,
                    max_samples=max_samples, seed=seed)

    @classmethod
    def from_packed(cls, packed, n, keep_snps=None, keep_indivs=None, mafMin=None, nthreads=0,
                    say=print, max_samples=None, seed=0):
        '''The same object over genotypes already in memory in PLINK's SNP-major 2-bit layout:
        `packed` is (m, ceil(n/4)) uint8, the .bed body without its 3-byte header (one row
        per SNP; codes 00 = no copy of A2, 10 = one, 11 = two, 01 = missing).  Used without
        a copy when it is C-contiguous uint8.  `say` receives the "After filtering" lines
        that the file reader prints.'''
        packed = np.ascontiguousarray(packed, dtype=np.uint8)
        n = int(n)
        if packed.ndim != 2 or packed.shape[1] != (n + 3) // 4:
            raise ValueError('packed genotypes must be (m, ceil(n/4)) = (m, %d), got %s'
                             % ((n + 3) // 4, packed.shape))
        self = cls.__new__(cls)
        self.raw = None
        self._setup(packed.reshape(-1), n, packed.shape[0], keep_snps, keep_indivs, mafMin,
                    nthreads, say, max_samples=max_samples, seed=seed)
        return self

    @classmethod
    def from_dosage(cls, G, keep_snps=None, keep_indivs=None, mafMin=None, nthreads=0,
                    say=print, max_samples=None, seed=0):
        '''The same object from an (n individuals, m SNPs) matrix of hard calls, packed once
        to 2 bits.  G counts copies of A2, LDSC's counted allele, so `unpack` gives G back;
        missing calls are -1 (integer input) or NaN (float input).  LD Scores and the MAF
        filter do not depend on which allele is counted.'''
        from falconer.geno import Bed
        G = np.asarray(G)
        if G.ndim != 2:
            raise ValueError('G must be an (n, m) matrix of dosages')
        if G.dtype.kind != 'f' and G.size and (G.min() < -1 or G.max() > 2):
            raise ValueError('dosages must be 0, 1, 2, or missing (-1 / NaN)')
        # falconer.geno packs copies of A1 = 2 - copies of A2 (missing stays missing)
        a1 = 2.0 - G if G.dtype.kind == 'f' else np.where(G == -1, -1, 2 - G.astype(np.int8))
        return cls.from_packed(Bed.from_dosage(a1).packed, G.shape[0], keep_snps, keep_indivs,
                               mafMin, nthreads, say, max_samples=max_samples, seed=seed)

    def _setup(self, bed, n_all, m_all, keep_snps, keep_indivs, mafMin, nthreads, say,
               max_samples=None, seed=0):
        self.bps = (n_all + 3) // 4
        self.bed = bed
        self.n_all = n_all
        self.keep = None
        self.n = n_all
        if keep_indivs is not None:
            keep_indivs = np.ascontiguousarray(keep_indivs, dtype=np.int64)
            if np.any(keep_indivs > n_all):
                raise ValueError('keep_indivs indices out of bounds')
        keep_use, subsampled, n_full = subsample_indivs(
            n_all, keep_indivs=keep_indivs, max_samples=max_samples, seed=seed)
        self.n_before_subsample = int(n_full)
        self.subsampled = bool(subsampled)
        self.max_samples = None if max_samples is None else int(max_samples)
        self.seed = int(seed)
        if keep_use is not None:
            self.keep = keep_use
            self.n = len(keep_use)
            if self.n > 0:
                if subsampled:
                    say('Subsampled {n} of {nf} individuals for LD Score estimation (seed={s})'.format(
                        n=self.n, nf=n_full, s=self.seed))
                else:
                    say('After filtering, {n} individuals remain'.format(n=self.n))
            else:
                raise ValueError('After filtering, no individuals remain')
        if keep_snps is not None:
            keep_snps = np.asarray(keep_snps, dtype=np.int64)
            if np.any(keep_snps > m_all):
                raise ValueError('keep_snps indices out of bounds')
        counts = self._counts(m_all, nthreads)
        if keep_snps is not None:
            counts = counts[keep_snps]
            cand = keep_snps
        else:
            cand = np.arange(m_all, dtype=np.int64)
        n = self.n
        n1 = counts[:, 1].astype(np.float64)
        n2 = counts[:, 2].astype(np.float64)
        nmiss = counts[:, 3].astype(np.float64)
        n_nomiss = n - nmiss
        with np.errstate(divide='ignore', invalid='ignore'):
            f = np.where(n_nomiss > 0, (n1 + 2 * n2) / (2 * n_nomiss), 0.0)
        mafMin = mafMin if mafMin is not None else 0
        ok = (np.minimum(f, 1 - f) > mafMin) & ((nmiss + n1) < n)
        self.kept_snps = cand[ok]
        self.counts = np.ascontiguousarray(counts[ok])
        self.freq = f[ok]
        self.m = int(ok.sum())
        if self.m > 0:
            say('After filtering, {m} SNPs remain'.format(m=self.m))
        else:
            raise ValueError('After filtering, no SNPs remain')
        self.maf = np.minimum(self.freq, 1.0 - self.freq)

    def _counts(self, m_all, nthreads):
        lib = kernel.load()
        counts = np.empty((m_all, 4), dtype=np.int32)
        if lib is not None:
            lib.fl_bed_counts(kernel.ptr(self.bed), m_all, self.n_all, self.bps,
                              kernel.ptr(self.keep), self.n, kernel.ptr(counts), int(nthreads))
            return counts
        step = max(1, (1 << 26) // max(self.n_all, 1))
        for j0 in range(0, m_all, step):
            g = self.unpack(np.arange(j0, min(m_all, j0 + step)))
            counts[j0:j0 + g.shape[0], 1] = (g == 1).sum(axis=1)
            counts[j0:j0 + g.shape[0], 2] = (g == 2).sum(axis=1)
            counts[j0:j0 + g.shape[0], 3] = (g == 9).sum(axis=1)
        counts[:, 0] = self.n - counts[:, 1] - counts[:, 2] - counts[:, 3]
        return counts

    def unpack(self, rows):
        '''(len(rows), n) int8 matrix of A2 allele counts, 9 = missing (NumPy path).'''
        rows = np.asarray(rows, dtype=np.int64)
        b = np.empty((len(rows), self.bps), dtype=np.uint8)
        for k, r in enumerate(rows):
            b[k] = self.bed[r * self.bps:(r + 1) * self.bps]
        codes = np.empty((len(rows), self.bps * 4), dtype=np.uint8)
        for k in range(4):
            codes[:, k::4] = (b >> (2 * k)) & 3
        codes = codes[:, :self.n_all]
        if self.keep is not None:
            codes = codes[:, self.keep]
        return np.array([0, 9, 1, 2], dtype=np.int8)[codes]

    def standardized(self, lo, hi):
        '''n x (hi-lo) float64 matrix, mean-imputed and standardised exactly as LDSC does.'''
        g = self.unpack(self.kept_snps[lo:hi]).astype(np.float64).T
        miss = g == 9
        g[miss] = 0.0
        nn = (~miss).sum(axis=0)
        avg = g.sum(axis=0) / nn
        g = g - avg
        g[miss] = 0.0
        sd = np.sqrt((g * g).mean(axis=0))
        sd[sd == 0] = 1.0
        return g / sd


# --------------------------------------------------------------------------
# windows
# --------------------------------------------------------------------------
def get_block_lefts(coords, max_dist):
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    m = len(coords)
    block_left = np.zeros(m, dtype=np.int64)
    lib = kernel.load()
    if lib is not None:
        lib.fl_block_lefts(kernel.ptr(coords), m, float(max_dist), kernel.ptr(block_left))
        return block_left
    j = 0
    for i in range(m):
        while j < m and abs(coords[j] - coords[i]) > max_dist:
            j += 1
        block_left[i] = j
    return block_left


def make_plan(block_left, c, m):
    '''
    The list of (l_A, l_B, size) steps equivalent to LDSC's __corSumVarBlocks__:
    SNPs [l_B, l_B+size) are paired with all SNPs in [l_A, l_B) and with each other.

    LDSC first takes all pairs among the first b SNPs (b = first SNP whose window no
    longer reaches SNP 0, rounded up to a multiple of the chunk size), then walks to
    the right one chunk at a time; a chunk starting at l_B is paired with the
    ceil((l_B - block_left[l_B]) / c) * c SNPs to its left.
    '''
    c0 = int(c)
    block_sizes = np.ceil((np.arange(m) - block_left) / float(c0)) * c0
    nz = np.nonzero(block_left > 0)[0]
    b = int(nz[0]) if len(nz) > 0 else m
    b = int(np.ceil(b / float(c0)) * c0)
    if b > m:
        c = 1
        b = m
    steps = [(0, lb, min(c0, b - lb)) for lb in range(0, b, c0)]
    b0 = b
    md = int(c * np.floor(m / float(c)))
    end = md + 1 if md != m else md
    for l_B in range(b0, end, c):
        bb = int(block_sizes[l_B])
        cc = c if l_B != md else m - md
        steps.append((l_B - bb, l_B, cc))
    plan = np.array(steps, dtype=np.int64).reshape((-1, 3))
    return np.ascontiguousarray(plan[plan[:, 2] > 0])


def dense_to_csr(annot, nthreads=0):
    '''CSR (indptr, indices, data) of an (m, n_a) array; NaN counts as non-zero.'''
    m, n_a = annot.shape
    lib = kernel.load()
    if lib is not None and annot.dtype in (np.float64, np.int64) and annot.flags.c_contiguous:
        f = lib.fl_csr_f64 if annot.dtype == np.float64 else lib.fl_csr_i64
        nt = int(nthreads) if nthreads else kernel.max_threads()
        indptr = np.zeros(m + 1, dtype=np.int64)
        nnz = f(kernel.ptr(annot), m, n_a, kernel.ptr(indptr), None, None, nt)
        indices = np.empty(nnz, dtype=np.int32)
        data = np.empty(nnz, dtype=np.float64)
        f(kernel.ptr(annot), m, n_a, kernel.ptr(indptr), kernel.ptr(indices), kernel.ptr(data), nt)
        return indptr, indices, data
    rows, cols = np.nonzero(annot != 0)
    data = np.ascontiguousarray(annot[rows, cols], dtype=np.float64)
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=m), out=indptr[1:])
    return indptr, np.ascontiguousarray(cols, dtype=np.int32), data


def ld_scores(geno, block_left, c, annot_csr, n_a, nthreads=0, max_samples=None, seed=0):
    '''Annotation-weighted sums of unbiased r^2 (m x n_a), equivalent to
    LDSC's ldScoreVarBlocks.  If `max_samples` is given and `geno.n > max_samples`,
    subsamples `max_samples` individuals without replacement and applies the exact
    finite-sample correction r^2 - (1 - r^2) / (n_ref - 2) on the subsample.'''
    if max_samples is not None:
        keep_sub, subsampled, _ = subsample_indivs(
            geno.n_all, keep_indivs=geno.keep, max_samples=max_samples, seed=seed)
        if subsampled:
            m_all = len(geno.bed) // geno.bps
            sub_bf = BedFile.__new__(BedFile)
            sub_bf.raw = geno.raw
            sub_bf._setup(geno.bed, geno.n_all, m_all, keep_snps=geno.kept_snps,
                          keep_indivs=keep_sub, mafMin=0.0, nthreads=nthreads,
                          say=lambda *_: None)
            pos = np.searchsorted(geno.kept_snps, sub_bf.kept_snps)
            # Map block_left and annot_csr onto subsampled kept SNPs
            if len(pos) == geno.m:
                geno = sub_bf
            else:
                # Remap block_left and annot_csr for the surviving polymorphic SNPs
                bl_sub = np.searchsorted(pos, block_left[pos], side='left').astype(np.int64)
                ip, ix, dt = annot_csr
                new_ip = np.zeros(len(pos) + 1, dtype=np.int64)
                counts = np.diff(ip)[pos]
                np.cumsum(counts, out=new_ip[1:])
                new_ix = np.empty(new_ip[-1], dtype=np.int32)
                new_dt = np.empty(new_ip[-1], dtype=np.float64)
                off = 0
                for p_old in pos:
                    a, b = ip[p_old], ip[p_old + 1]
                    k = b - a
                    if k:
                        new_ix[off:off + k] = ix[a:b]
                        new_dt[off:off + k] = dt[a:b]
                        off += k
                sub_res = ld_scores(sub_bf, bl_sub, c, (new_ip, new_ix, new_dt), n_a,
                                    nthreads=nthreads)
                out = np.full((geno.m, n_a), np.nan, dtype=np.float64)
                out[pos] = sub_res
                return out
    m = geno.m
    plan = make_plan(block_left, c, m)
    cor_sum = np.zeros((m, n_a), dtype=np.float64)
    indptr, indices, data = annot_csr
    lib = kernel.load()
    if lib is not None:
        snp_idx = np.ascontiguousarray(geno.kept_snps, dtype=np.int64)
        rc = lib.fl_ld_scores(kernel.ptr(geno.bed), geno.n_all, geno.bps,
                              kernel.ptr(snp_idx), m, kernel.ptr(geno.keep), geno.n,
                              kernel.ptr(geno.counts), kernel.ptr(plan), len(plan),
                              kernel.ptr(indptr), kernel.ptr(indices), kernel.ptr(data),
                              n_a, kernel.ptr(cor_sum), int(nthreads))
        if rc != 0:
            raise MemoryError('fastldsc kernel: allocation failed')
        return cor_sum
    return _ld_scores_numpy(geno, plan, annot_csr, n_a, cor_sum)


def _ld_scores_numpy(geno, plan, annot_csr, n_a, cor_sum):
    '''Reference implementation of the same plan with float64 BLAS (slow path).'''
    indptr, indices, data = annot_csr
    m, n = geno.m, geno.n
    annot = np.zeros((m, n_a))
    rows = np.repeat(np.arange(m), np.diff(indptr))
    annot[rows, indices] = data
    denom = n - 2 if n > 2 else n
    func = lambda x: np.square(x) - (1 - np.square(x)) / denom  # noqa: E731
    cache_lo, cache = 0, np.zeros((n, 0))
    for l_A, l_B, c in plan:
        hi = l_B + c
        keep_from = max(l_A, cache_lo)
        have_hi = cache_lo + cache.shape[1]
        if have_hi <= keep_from:
            cache = geno.standardized(l_A, hi)
        else:
            cache = np.hstack((cache[:, keep_from - cache_lo:], geno.standardized(have_hi, hi)))
        cache_lo = l_A if have_hi <= keep_from else keep_from
        A = cache[:, l_A - cache_lo:l_B - cache_lo]
        B = cache[:, l_B - cache_lo:hi - cache_lo]
        if A.shape[1] > 0:
            rAB = func(np.dot(A.T, B / n))
            cor_sum[l_A:l_B, :] += np.dot(rAB, annot[l_B:hi, :])
            cor_sum[l_B:hi, :] += np.dot(annot[l_A:l_B, :].T, rAB).T
        rBB = func(np.dot(B.T, B / n))
        cor_sum[l_B:hi, :] += np.dot(rBB, annot[l_B:hi, :])
    return cor_sum


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def write_ldscore(fname_gz, colnames, prefixes, vals, rows, cols=None, nthreads=1, decimals=3):
    '''Write CHR SNP BP + "%.3f" LD Scores as (multi-member) gzip.  Rows are formatted
    and compressed in parallel; the decompressed text is what LDSC writes.'''
    lib = kernel.load()
    if lib is not None:
        lib.fl_set_decimals(int(decimals))
    fmt = '%.' + str(int(decimals)) + 'f'
    ncol_out = vals.shape[1] if cols is None else len(cols)
    header = ('\t'.join(colnames) + '\n').encode()
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    finite_ok = True
    if vals.size:
        with np.errstate(invalid='ignore'):
            finite_ok = bool(np.all(np.abs(vals) < 1e12))

    def gz(b):
        co = zlib.compressobj(6, zlib.DEFLATED, 31)
        return co.compress(b) + co.flush()

    if lib is None or not finite_ok:
        sub = vals[rows] if cols is None else vals[rows][:, cols]
        with open(fname_gz, 'wb') as f:
            f.write(gz(header))
            for k0 in range(0, len(rows), 20000):
                lines = [prefixes[k] + '\t' + '\t'.join([fmt % v for v in sub[k]]) + '\n'
                         for k in range(k0, min(len(rows), k0 + 20000))]
                f.write(gz(''.join(lines).encode()))
        return
    pre = [p.encode() for p in prefixes]
    poff = np.zeros(len(pre) + 1, dtype=np.int64)
    np.cumsum([len(p) for p in pre], out=poff[1:])
    pbuf = np.frombuffer(b''.join(pre) + b'\0', dtype=np.uint8)
    vals = np.ascontiguousarray(vals, dtype=np.float64)
    cols_arr = None if cols is None else np.ascontiguousarray(cols, dtype=np.int32)
    block = 2048

    def work(k0):
        k1 = min(len(rows), k0 + block)
        cap = int(poff[k1] - poff[k0]) + (k1 - k0) * (ncol_out * 22 + 2) + 64
        out = np.empty(cap, dtype=np.uint8)
        nb = lib.fl_format_rows(kernel.ptr(pbuf), kernel.ptr(poff), kernel.ptr(rows), k0, k1,
                                kernel.ptr(vals), vals.shape[1], kernel.ptr(cols_arr),
                                ncol_out, kernel.ptr(out))
        return gz(out[:nb].tobytes())

    with open(fname_gz, 'wb') as f:
        f.write(gz(header))
        starts = list(range(0, len(rows), block))
        if nthreads > 1 and len(starts) > 1:
            with ThreadPoolExecutor(nthreads) as ex:
                for chunk in ex.map(work, starts):
                    f.write(chunk)
        else:
            for k0 in starts:
                f.write(work(k0))


def _corr_df(x, names):
    with np.errstate(divide='ignore', invalid='ignore'):
        cmat = np.atleast_2d(np.corrcoef(x, rowvar=False))
    return pd.DataFrame(cmat, index=names, columns=names)


def _corr_gram(A, names):
    '''Pearson correlation matrix of the columns of A through one (threaded) X'X.'''
    A = np.ascontiguousarray(A, dtype=np.float64)
    n = A.shape[0]
    mu = A.mean(axis=0)
    G = np.dot(A.T, A) - n * np.outer(mu, mu)
    with np.errstate(divide='ignore', invalid='ignore'):
        dvar = np.diag(G).copy()
        dvar[dvar <= 1e-12 * np.abs(n * mu * mu + dvar)] = np.nan   # constant column
        sd = np.sqrt(dvar)
        cmat = G / np.outer(sd, sd)
    np.fill_diagonal(cmat, np.where(np.isnan(sd), np.nan, 1.0))
    return pd.DataFrame(cmat, index=names, columns=names)


def annot_sort_key(s):
    if type(s) == tuple:
        s = [x.split('_')[0] for x in s]
        s = [float(x) if x != 'min' else -float('inf') for x in s]
    else:
        s = s.split('_')[0]
        s = float('-inf') if s == 'min' else float(s)
    return s


def _cts_annot(args, array_snps, log):
    '''--cts-bin / --cts-breaks: bin continuous variables into an annot matrix (LDSC logic).'''
    cts_fnames = [os.path.expanduser(os.path.expandvars(x)) for x in args.cts_bin.split(',')]
    args.cts_breaks = args.cts_breaks.replace('N', '-')
    try:
        breaks = [[float(x) for x in y.split(',')] for y in args.cts_breaks.split('x')]
    except ValueError as e:
        raise ValueError('--cts-breaks must be a comma-separated list of numbers: ' + str(e.args))
    if len(breaks) != len(cts_fnames):
        raise ValueError('Need to specify one set of breaks for each file in --cts-bin.')
    if args.cts_names:
        cts_colnames = [str(x) for x in args.cts_names.split(',')]
        if len(cts_colnames) != len(cts_fnames):
            raise ValueError('Must specify either no --cts-names or one value for each file in --cts-bin.')
    else:
        cts_colnames = ['ANNOT' + str(i) for i in range(len(cts_fnames))]
    log.log('Reading numbers with which to bin SNPs from {F}'.format(F=args.cts_bin))
    cts_levs, full_labs = [], []
    for i, fh in enumerate(cts_fnames):
        vec = read_cts(cts_fnames[i], array_snps.df.SNP.values)
        max_cts, min_cts = np.max(vec), np.min(vec)
        cut_breaks = list(breaks[i])
        name_breaks = list(cut_breaks)
        if np.all(np.array(cut_breaks) >= max_cts) or np.all(np.array(cut_breaks) <= min_cts):
            raise ValueError('All breaks lie outside the range of the cts variable.')
        if np.all(np.array(cut_breaks) <= max_cts):
            name_breaks.append(max_cts)
            cut_breaks.append(max_cts + 1)
        if np.all(np.array(cut_breaks) >= min_cts):
            name_breaks.append(min_cts)
            cut_breaks.append(min_cts - 1)
        name_breaks.sort()
        cut_breaks.sort()
        n_breaks = len(cut_breaks)
        name_breaks[0] = 'min'
        name_breaks[-1] = 'max'
        name_breaks = [str(x) for x in name_breaks]
        labs = [name_breaks[k] + '_' + name_breaks[k + 1] for k in range(n_breaks - 1)]
        cut_vec = pd.Series(pd.cut(vec, bins=cut_breaks, labels=labs))
        cts_levs.append(cut_vec)
        full_labs.append(labs)
    annot_matrix = pd.concat(cts_levs, axis=1)
    annot_matrix.columns = cts_colnames
    annot_matrix = pd.crosstab(annot_matrix.index, [annot_matrix[i] for i in annot_matrix.columns],
                               dropna=False, colnames=annot_matrix.columns)
    if len(cts_colnames) > 1:
        for x in product(*full_labs):
            if x not in annot_matrix.columns:
                annot_matrix[x] = 0
    else:
        for x in full_labs[0]:
            if x not in annot_matrix.columns:
                annot_matrix[x] = 0
    annot_matrix = annot_matrix[sorted(annot_matrix.columns, key=annot_sort_key)]
    if len(cts_colnames) > 1:
        annot_colnames = ['_'.join([cts_colnames[i] + '_' + b for i, b in enumerate(cc)])
                          for cc in annot_matrix.columns]
    else:
        annot_colnames = [cts_colnames[0] + '_' + b for b in annot_matrix.columns]
    annot_matrix = np.array(annot_matrix)
    if np.any(np.sum(annot_matrix, axis=1) == 0):
        raise ValueError('Some SNPs have no annotation in --cts-bin. This is a bug!')
    return annot_matrix, annot_colnames


def _read_annot_fast(fname, thin, nthreads):
    '''.annot[.gz] -> (annotation names, SNP ids or None, matrix) with the dtypes pandas
    would infer (int64 if every annotation is integer valued, else float64); None if the
    file needs the general (pandas) reader.'''
    if thin:
        t = fastio.read_table(fname, nthreads=nthreads)
    else:
        t = fastio.read_table(fname, string_cols=('SNP',), skip_first=4, nthreads=nthreads)
        if t is not None and (len(t.names) < 5 or 'SNP' not in t.names or
                              t.names.index('SNP') >= 4):
            return None
    if t is None or len(t.num_names) == 0:
        return None
    mat = t.values
    if all(t.is_int[c] for c in t.num_names):
        if np.abs(mat).max(initial=0) >= 2 ** 53:
            return None
        mat = mat.astype(np.int64)
    return t.num_names, (None if thin else t.strings['SNP']), mat


def _fmt_M(M):
    return '\t'.join(map(str, M))


def annot_M(annot_matrix, maf):
    '''(M, M_5_50) of the .l2.M / .l2.M_5_50 files: per annotation, the column sum of the
    annotation matrix over the SNPs that have LD Scores, and the same sum over the SNPs with
    panel MAF > 0.05.  Without annotations (None): the number of SNPs, and the number with
    MAF > 0.05.'''
    if annot_matrix is None:
        return [len(maf)], [np.sum(maf > 0.05)]
    M = np.atleast_1d(np.squeeze(np.asarray(np.sum(annot_matrix, axis=0))))
    ii = maf > 0.05
    if isinstance(annot_matrix, np.matrix):
        M_5_50 = np.atleast_1d(np.squeeze(np.asarray(np.sum(annot_matrix[ii, :], axis=0))))
    else:  # same additions in the same order as summing annot_matrix[ii, :], no copy
        M_5_50 = np.atleast_1d(np.sum(annot_matrix, axis=0, where=ii[:, None]))
    return M, M_5_50


def ldscore(args, log):
    '''ldsc.py --l2.  With comma-separated --annot and --out lists, LD Scores for every
    annotation file are computed in ONE pass over the genotypes (the r^2 values are
    shared), and each output prefix receives what a separate LDSC run would produce.'''
    nthreads = args.n_threads
    T = [('start', time.time())]
    tick = lambda name: T.append((name, time.time()))  # noqa: E731
    snp_file, ind_file, array_file = args.bfile + '.bim', args.bfile + '.fam', args.bfile + '.bed'
    array_snps = PlinkBIMFile(snp_file)
    m = len(array_snps.IDList)
    log.log('Read list of {m} SNPs from {f}'.format(m=m, f=snp_file))

    outs = args.out.split(',')
    sets = []  # one dict per output prefix: annot_matrix, annot_colnames, n_annot
    keep_snps = None
    if args.annot is not None:
        annot_files = args.annot.split(',')
        if len(annot_files) != len(outs):
            raise ValueError('With several --annot files, --out must list one prefix per file.')
        for fa in annot_files:
            try:
                fast = _read_annot_fast(fa, args.thin_annot, nthreads)
                if fast is not None:
                    annot_colnames, annot_snps, annot_matrix = fast
                    n_annot, ma = annot_matrix.shape[1], annot_matrix.shape[0]
                    log.log("Read {A} annotations for {M} SNPs from {f}".format(f=fa, A=n_annot, M=ma))
                    if annot_snps is not None and (
                            len(annot_snps) != m or np.any(annot_snps != array_snps.df.SNP.values)):
                        raise ValueError('The .annot file must contain the same SNPs in the same'
                                         ' order as the .bim file.')
                    annot = None
                elif args.thin_annot:
                    annot = ThinAnnotFile(fa)
                    n_annot, ma = len(annot.df.columns), len(annot.df)
                    log.log("Read {A} annotations for {M} SNPs from {f}".format(f=fa, A=n_annot, M=ma))
                    annot_matrix = annot.df.values
                    annot_colnames = annot.df.columns
                else:
                    annot = AnnotFile(fa)
                    n_annot, ma = len(annot.df.columns) - 4, len(annot.df)
                    log.log("Read {A} annotations for {M} SNPs from {f}".format(f=fa, A=n_annot, M=ma))
                    annot_matrix = np.array(annot.df.iloc[:, 4:])
                    annot_colnames = annot.df.columns[4:]
                    if len(annot.df) != m or np.any(annot.df.SNP.values != array_snps.df.SNP.values):
                        raise ValueError('The .annot file must contain the same SNPs in the same'
                                         ' order as the .bim file.')
                del annot
            except Exception:
                log.log('Error parsing .annot file')
                raise
            sets.append(dict(annot_matrix=annot_matrix, annot_colnames=list(annot_colnames),
                             n_annot=n_annot))
    elif len(outs) != 1:
        raise ValueError('Several --out prefixes are only meaningful with several --annot files.')
    elif args.extract is not None:
        keep_snps = _filter(args.extract, 'SNPs', 'include', array_snps, log)
        sets.append(dict(annot_matrix=None, annot_colnames=None, n_annot=1))
    elif args.cts_bin is not None and args.cts_breaks is not None:
        annot_matrix, annot_colnames = _cts_annot(args, array_snps, log)
        sets.append(dict(annot_matrix=annot_matrix, annot_colnames=annot_colnames,
                         n_annot=len(annot_colnames)))
    else:
        sets.append(dict(annot_matrix=None, annot_colnames=None, n_annot=1))

    tick('read bim/annot')
    array_indivs = PlinkFAMFile(ind_file)
    n = len(array_indivs.IDList)
    log.log('Read list of {n} individuals from {f}'.format(n=n, f=ind_file))
    keep_indivs = _filter(args.keep, 'individuals', 'include', array_indivs, log) if args.keep else None

    log.log('Reading genotypes from {fname}'.format(fname=array_file))
    geno = BedFile(array_file, n, m, keep_snps=keep_snps, keep_indivs=keep_indivs,
                   mafMin=args.maf, nthreads=nthreads, log=log,
                   max_samples=getattr(args, 'max_samples', None),
                   seed=getattr(args, 'seed', 0))
    kept = geno.kept_snps
    tick('genotype counts + MAF filter')
    for st in sets:
        if st['annot_matrix'] is not None:
            st['annot_matrix'] = st['annot_matrix'][kept, :]

    x = np.array((args.ld_wind_snps, args.ld_wind_kb, args.ld_wind_cm), dtype=bool)
    if np.sum(x) != 1:
        raise ValueError('Must specify exactly one --ld-wind option')
    if args.ld_wind_snps:
        max_dist = args.ld_wind_snps
        coords = np.arange(geno.m)
    elif args.ld_wind_kb:
        max_dist = args.ld_wind_kb * 1000
        coords = np.array(array_snps.df['BP'])[kept]
    elif args.ld_wind_cm:
        max_dist = args.ld_wind_cm
        coords = np.array(array_snps.df['CM'])[kept]
    block_left = get_block_lefts(coords, max_dist)
    if block_left[len(block_left) - 1] == 0 and not args.yes_really:
        raise ValueError('Do you really want to compute whole-chomosome LD Score? If so, set the '
                         '--yes-really flag (warning: it will use a lot of time / memory)')

    scale_suffix = ''
    if args.pq_exp is not None:
        log.log('Computing LD with pq ^ {S}.'.format(S=args.pq_exp))
        log.log('Note that LD Scores with pq raised to a nonzero power are'
                'not directly comparable to normal LD Scores.')
        scale_suffix = '_S{S}'.format(S=args.pq_exp)
        import warnings
        with warnings.catch_warnings():
            # np.matrix, exactly as LDSC: the later column sums (.M files) then follow the
            # same summation order
            warnings.simplefilter('ignore')
            pq = np.matrix(geno.maf * (1 - geno.maf)).reshape((geno.m, 1))
            pq = np.power(pq, args.pq_exp)
            for st in sets:
                st['annot_matrix'] = pq if st['annot_matrix'] is None else \
                    np.multiply(st['annot_matrix'], pq)

    # one CSR matrix holding every annotation column of every output
    parts, off = [], 0
    for st in sets:
        am = st['annot_matrix']
        st['col0'] = off
        if am is None:
            ip = np.arange(geno.m + 1, dtype=np.int64)
            parts.append((ip, np.zeros(geno.m, dtype=np.int32), np.ones(geno.m)))
            st['ncol'] = 1
        else:
            parts.append(dense_to_csr(np.ascontiguousarray(np.asarray(am)), nthreads))
            st['ncol'] = am.shape[1]
        off += st['ncol']
    n_a_tot = off
    if len(parts) == 1:
        csr = parts[0]
    else:
        counts = np.stack([np.diff(p[0]) for p in parts], axis=1)  # m x n_sets
        indptr = np.zeros(geno.m + 1, dtype=np.int64)
        np.cumsum(counts.sum(axis=1), out=indptr[1:])
        indices = np.empty(indptr[-1], dtype=np.int32)
        data = np.empty(indptr[-1], dtype=np.float64)
        start = indptr[:-1].copy()
        for k, (ip, ix, dt) in enumerate(parts):
            pos = np.repeat(start - ip[:-1], np.diff(ip)) + np.arange(len(ix))
            indices[pos] = ix + sets[k]['col0']
            data[pos] = dt
            start += np.diff(ip)
        csr = (indptr, indices, data)
    del parts

    tick('windows + sparse annot')
    log.log("Estimating LD Score.")
    lN_all = ld_scores(geno, block_left, args.chunk_size, csr, n_a_tot, nthreads=nthreads)
    del csr
    tick('LD Score kernel')

    col_prefix, file_suffix = "L2", "l2"
    bim = array_snps.df
    chr_s = bim['CHR'].values[kept]
    snp_s = bim['SNP'].values[kept]
    bp_s = bim['BP'].values[kept]
    cm_s = bim['CM'].values[kept]

    if args.print_snps:
        if args.print_snps.endswith('gz'):
            print_snps = pd.read_csv(args.print_snps, header=None, compression='gzip')
        elif args.print_snps.endswith('bz2'):
            print_snps = pd.read_csv(args.print_snps, header=None, compression='bz2')
        else:
            print_snps = pd.read_csv(args.print_snps, header=None)
        if len(print_snps.columns) > 1:
            raise ValueError('--print-snps must refer to a file with a one column of SNP IDs.')
        log.log('Reading list of {N} SNPs for which to print LD Scores from {F}'.format(
            F=args.print_snps, N=len(print_snps)))
        print_snps.columns = ['SNP']
        rows = np.nonzero(pd.Series(snp_s).isin(print_snps.SNP).values)[0]
        if len(rows) == 0:
            raise ValueError('After merging with --print-snps, no SNPs remain.')
        log.log('After merging with --print-snps, LD Scores for {N} SNPs will be printed.'.format(
            N=len(rows)))
    else:
        rows = np.arange(geno.m)
    prefixes = (pd.Series(chr_s[rows]).astype(str) + '\t' + pd.Series(snp_s[rows]).astype(str) +
                '\t' + pd.Series(bp_s[rows]).astype(str)).tolist()
    tick('print-snps + row labels')

    for st, out in zip(sets, outs):
        annot_matrix, annot_colnames, n_annot = st['annot_matrix'], st['annot_colnames'], st['n_annot']
        cols = np.arange(st['col0'], st['col0'] + st['ncol'])
        if n_annot == 1:
            ldscore_colnames = [col_prefix + scale_suffix]
        else:
            ldscore_colnames = [y + col_prefix + scale_suffix for y in annot_colnames]
        out_fname = out + '.' + file_suffix + '.ldscore'
        log.log("Writing LD Scores for {N} SNPs to {f}.gz".format(f=out_fname, N=len(rows)))
        write_ldscore(out_fname + '.gz', ['CHR', 'SNP', 'BP'] + ldscore_colnames, prefixes,
                      lN_all, rows, cols=None if len(sets) == 1 else cols,
                      nthreads=max(1, nthreads or kernel.max_threads()))
        M, M_5_50 = annot_M(annot_matrix, geno.maf)
        with open(out + '.' + file_suffix + '.M', 'w') as f:
            f.write(_fmt_M(M) + '\n')
        with open(out + '.' + file_suffix + '.M_5_50', 'w') as f:
            f.write(_fmt_M(M_5_50) + '\n')

        if (args.cts_bin is not None) and not args.no_print_annot:
            out_fname_annot = out + '.annot'
            annot_df = pd.DataFrame(np.c_[np.c_[chr_s, snp_s, bp_s, cm_s].astype(object), annot_matrix])
            annot_df.columns = ['CHR', 'SNP', 'BP', 'CM'] + ldscore_colnames
            annot_df = annot_df.infer_objects()
            log.log("Writing annot matrix produced by --cts-bin to {F}".format(F=out_fname + '.gz'))
            annot_df.to_csv(out_fname_annot + '.gz', sep="\t", header=True, index=False,
                            compression='gzip')

        tick('write output')
        if args.no_summary:
            continue
        # LD Score summary (as in LDSC: over the printed SNPs)
        lN = lN_all[rows][:, cols]
        names = ['MAF'] + ldscore_colnames
        summ = pd.DataFrame(np.c_[geno.maf[rows], lN], columns=names)
        pd.set_option('display.max_rows', 200)
        log.log('\nSummary of LD Scores in {F}'.format(F=out_fname + '.gz'), out=out)
        log.log(summ.describe().iloc[1:, :], out=out)
        log.log('', out=out)
        log.log('MAF/LD Score Correlation Matrix', out=out)
        log.log(_corr_df(summ.values, names), out=out)
        if n_annot > 1:
            log.log('\nLD Score Matrix Condition Number', out=out)
            cond_num = np.linalg.cond(lN)
            log.log(s_fmt(cond_num), out=out)
            if cond_num > 10000:
                log.log('WARNING: ill-conditioned LD Score Matrix!', out=out)
        if annot_matrix is not None:
            A = np.asarray(annot_matrix)
            log.log('\nAnnotation Correlation Matrix', out=out)
            log.log(_corr_gram(A, list(annot_colnames)), out=out)
            log.log('\nAnnotation Matrix Column Sums', out=out)
            log.log(remove_dtype(pd.Series(A.sum(axis=0), index=list(annot_colnames))), out=out)
            log.log('\nSummary of Annotation Matrix Row Sums', out=out)
            log.log(remove_dtype(pd.Series(A.sum(axis=1)).describe()), out=out)
        tick('log summaries')
    if args.timing:
        log.log('\nTiming (s): ' + ', '.join('{}={:.2f}'.format(T[i][0], T[i][1] - T[i - 1][1])
                                              for i in range(1, len(T))), stdout_only=True)
