"""PLINK .bed/.bim/.fam access: the suite's shared reader.  Genotypes stay 2-bit packed
(in memory or memory-mapped); columns are decoded, mean-imputed and standardised only for
the SNPs and individuals a computation uses (C kernel _geno.c, NumPy fallback)."""
import numpy as np
import pandas as pd

import os

from . import build

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_geno.c')


def _lib():
    lib = build.load(_SRC)
    if lib is not None and not getattr(lib, '_fsg_ready', False):
        import ctypes
        p, i64, ci = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        lib.fsg_std_cols.argtypes = [p, i64, i64, p, i64, p, i64, ci, ci, p, p, p, p]
        lib.fsg_std_cols.restype = None
        lib._fsg_ready = True
    return lib

# dosage = copies of A1 (first allele in .bim), as plink2R / FUSION's read_plink:
# 00 -> 2, 01 -> missing, 10 -> 1, 11 -> 0
_LUT = np.empty((256, 4), dtype=np.float64)
for _b in range(256):
    for _k in range(4):
        _LUT[_b, _k] = (2.0, np.nan, 1.0, 0.0)[(_b >> (2 * _k)) & 3]


def read_bim(prefix):
    return pd.read_csv(prefix + '.bim', sep=r'\s+', header=None,
                       names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'],
                       dtype={'CHR': str, 'SNP': str, 'A1': str, 'A2': str},
                       keep_default_na=False, na_values=[])


def read_fam(prefix):
    return pd.read_csv(prefix + '.fam', sep=r'\s+', header=None,
                       names=['FID', 'IID', 'PID', 'MID', 'SEX', 'PHENO'],
                       dtype={'FID': str, 'IID': str, 'PID': str, 'MID': str},
                       keep_default_na=False, na_values=[])


def _placeholder_bim(m):
    return pd.DataFrame({'CHR': ['0'] * m, 'SNP': ['snp%d' % j for j in range(m)], 'CM': 0.0,
                         'BP': np.arange(1, m + 1), 'A1': ['1'] * m, 'A2': ['2'] * m})


def _placeholder_fam(n):
    ids = [str(i) for i in range(n)]
    return pd.DataFrame({'FID': ids, 'IID': ids, 'PID': '0', 'MID': '0', 'SEX': 0, 'PHENO': -9})


class Bed(object):
    def __init__(self, prefix, bim=None, fam=None, mmap=False):
        self.prefix = prefix
        self.bim = read_bim(prefix) if bim is None else bim
        self.fam = read_fam(prefix) if fam is None else fam
        self.n = len(self.fam)
        self.m = len(self.bim)
        self.bps = (self.n + 3) // 4
        # mmap: pages are read on demand and shared by forked workers (whole-genome files)
        raw = np.memmap(prefix + '.bed', dtype=np.uint8, mode='r') if mmap else \
            np.fromfile(prefix + '.bed', dtype=np.uint8)
        if len(raw) < 3 or raw[0] != 0x6c or raw[1] != 0x1b or raw[2] != 1:
            raise IOError('Not a SNP-major PLINK .bed file: ' + prefix + '.bed')
        if len(raw) - 3 != self.bps * self.m:
            raise IOError(prefix + '.bed has the wrong size for its .bim/.fam')
        self.packed = raw[3:].reshape(self.m, self.bps)

    # ---- in-memory genotypes (no files) ----
    @classmethod
    def from_packed(cls, packed, n, bim=None, fam=None):
        """A Bed over genotypes already in PLINK's SNP-major 2-bit layout: `packed` is
        (m, ceil(n/4)) uint8, one row per SNP, exactly the .bed body without its 3-byte
        header (codes 00 = two copies of A1, 01 = missing, 10 = one copy, 11 = none).
        `bim` / `fam` are optional DataFrames as read_bim / read_fam return; placeholders
        (SNP 'snp<j>', A1 '1', A2 '2'; IID '<i>') are made when they are not given.  The
        array is used as it is (no copy) when it is already C-contiguous uint8."""
        packed = np.ascontiguousarray(packed, dtype=np.uint8)
        n = int(n)
        if packed.ndim != 2 or packed.shape[1] != (n + 3) // 4:
            raise ValueError('packed genotypes must be (m, ceil(n/4)) = (m, %d), got %s'
                             % ((n + 3) // 4, packed.shape))
        m = packed.shape[0]
        self = cls.__new__(cls)
        self.prefix = None
        self.bim = _placeholder_bim(m) if bim is None else bim
        self.fam = _placeholder_fam(n) if fam is None else fam
        if len(self.bim) != m or len(self.fam) != n:
            raise ValueError('bim must have one row per SNP (%d) and fam one per individual (%d)' % (m, n))
        self.n, self.m, self.bps = n, m, (n + 3) // 4
        self.packed = packed
        return self

    @classmethod
    def from_dosage(cls, G, bim=None, fam=None):
        """A Bed from an (n individuals, m SNPs) matrix of A1 dosages in {0, 1, 2}, packed
        once to 2 bits.  Missing calls are -1 (integer input) or NaN (float input).  The
        dosage counts copies of the allele that `bim` calls A1: every reader of this class
        (dosage, standardized) counts that allele."""
        G = np.asarray(G)
        if G.ndim != 2:
            raise ValueError('G must be an (n, m) matrix of dosages')
        n, m = G.shape
        if G.dtype.kind == 'f':
            miss = np.isnan(G)
            d = np.where(miss, 0, G)
            if not np.all(d == np.round(d)):
                raise ValueError('dosages must be 0, 1 or 2 (hard calls)')
            d = d.astype(np.int8)
        else:
            d = G.astype(np.int8)
            miss = d == -1
            d = np.where(miss, 0, d)
        if d.size and (d.min() < 0 or d.max() > 2):
            raise ValueError('dosages must be 0, 1, 2, or missing (-1 / NaN)')
        code = np.array([3, 2, 0], dtype=np.uint8)[d]          # copies of A1 -> 2-bit code
        code[miss] = 1
        bps = (n + 3) // 4
        c = np.zeros((m, 4 * bps), dtype=np.uint8)              # padding individuals: code 00
        c[:, :n] = code.T
        packed = c[:, 0::4] | (c[:, 1::4] << 2) | (c[:, 2::4] << 4) | (c[:, 3::4] << 6)
        return cls.from_packed(packed, n, bim=bim, fam=fam)

    def dosage(self, cols, rows=None, impute=True):
        """(n, len(cols)) float64 matrix of A1 dosages; missing -> column mean (as
        read_plink(impute="avg")) or NaN."""
        g = _LUT[self.packed[np.asarray(cols)]].reshape(len(cols), -1)[:, :self.n].T
        if rows is not None:
            g = g[rows]
        g = np.ascontiguousarray(g)
        if impute:
            nan = np.isnan(g)
            if nan.any():
                mu = np.nanmean(g, axis=0)
                g[nan] = np.take(mu, np.nonzero(nan)[1])
        return g


    def standardized(self, cols, rows=None, mode=2, zero_mono=False, want_stats=False, flip=None):
        """(len(cols), n) C-contiguous matrix: row k = SNP cols[k], mean-imputed and
        (mode 2) scaled as R's scale(); mode 1 centred only; mode 0 raw dosages; mode -1
        raw dosages with -1 for missing calls.  Monomorphic SNPs are NaN in mode 2, as in
        R, unless zero_mono.  flip: optional per-SNP flags, count A2 instead of A1."""
        cols = np.ascontiguousarray(cols, dtype=np.int64)
        n = self.n if rows is None else len(rows)
        lib = _lib()
        fl = None if flip is None else np.ascontiguousarray(flip, dtype=np.uint8)
        if lib is not None:
            X = np.empty((len(cols), n), dtype=np.float64)
            mu = np.empty(len(cols))
            sd = np.empty(len(cols))
            r = None if rows is None else np.ascontiguousarray(rows, dtype=np.int64)
            lib.fsg_std_cols(build.ptr(self.packed), self.bps, self.n, build.ptr(r), n,
                             build.ptr(cols), len(cols), mode, int(zero_mono), build.ptr(X),
                             build.ptr(mu), build.ptr(sd), build.ptr(fl))
            return (X, mu, sd) if want_stats else X
        g = self.dosage(cols, rows, impute=False)
        if fl is not None:
            g[:, fl.astype(bool)] = 2.0 - g[:, fl.astype(bool)]
        if mode < 0:
            X = np.ascontiguousarray(np.where(np.isnan(g), -1.0, g).T)
            return (X, np.nanmean(g, axis=0), np.full(g.shape[1], np.nan)) if want_stats else X
        nan = np.isnan(g)
        if nan.any():
            g[nan] = np.take(np.nanmean(g, axis=0), np.nonzero(nan)[1])
        mu = g.mean(axis=0)
        x = g - mu if mode >= 1 else g
        c = g - mu
        with np.errstate(divide='ignore', invalid='ignore'):
            sd = np.sqrt((c * c).sum(axis=0) / (n - 1))
            if mode == 2:
                x = x / sd
                if zero_mono:
                    x[:, ~(sd > 0)] = 0.0
        X = np.ascontiguousarray(x.T)
        return (X, mu, sd) if want_stats else X


def scale(g):
    """R's scale(): centre, divide by the sample standard deviation (n - 1)."""
    mu = g.mean(axis=0)
    x = g - mu
    with np.errstate(divide='ignore', invalid='ignore'):
        sd = np.sqrt((x * x).sum(axis=0) / (g.shape[0] - 1))
        x /= sd
    return x


class GenoSource(object):
    """Shared genotype input wrapper for 2-bit packed (`Bed`, `(packed, n)` tuple) or dense
    `(n, m)` dosage arrays across `grm`, `gwas`, `fgwas`, `he_stream`, `rdr_stream`, and
    `fam_impute`."""

    def __init__(self, geno, what='geno'):
        self.packed, self.dense, self.bim, self.fam = None, None, None, None
        if isinstance(geno, tuple):
            if len(geno) != 2:
                raise ValueError('%s: a tuple must be (packed, n)' % what)
            self.packed = np.ascontiguousarray(geno[0], dtype=np.uint8)
            self.n = int(geno[1])
        elif hasattr(geno, 'packed') and hasattr(geno, 'n'):          # falconer.geno.Bed
            self.packed = np.ascontiguousarray(geno.packed, dtype=np.uint8)
            self.n = int(geno.n)
            self.bim, self.fam = getattr(geno, 'bim', None), getattr(geno, 'fam', None)
        else:
            self.dense = np.asarray(geno)
            if self.dense.ndim != 2 or self.dense.dtype.kind not in 'biuf':
                raise ValueError('%s must be an (n, m) numeric dosage matrix, a falconer.geno.Bed, '
                                 'or a (packed, n) tuple' % what)
            self.n, self.m = self.dense.shape
            self.bps = 0
            return
        if self.packed.ndim != 2 or self.packed.shape[1] != (self.n + 3) // 4:
            raise ValueError('%s: packed genotypes must be (m, ceil(n/4)) = (m, %d), got %s'
                             % (what, (self.n + 3) // 4, self.packed.shape))
        self.m, self.bps = self.packed.shape

    def raw(self, rows, lo, hi, out):
        """(hi-lo, n) float64 raw dosages (NaN or negative = missing)."""
        w = hi - lo
        n = self.n if rows is None else len(rows)
        X = out[:w * n].reshape(w, n)
        if self.packed is not None:
            g = _LUT[self.packed[lo:hi]].reshape(w, -1)[:, :self.n]
            X[...] = g if rows is None else g[:, rows]
        else:
            g = self.dense[:, lo:hi] if rows is None else self.dense[rows, lo:hi]
            X[...] = g.T
        return X


def geno_n_rows(geno):
    """Number of individuals in a genotype input (`Bed`, `(packed, n)` tuple, or `(n, m)` array)."""
    if isinstance(geno, tuple):
        return int(geno[1])
    if hasattr(geno, 'packed') and hasattr(geno, 'n'):
        return int(geno.n)
    return int(np.asarray(geno).shape[0])


def geno_slicer(geno, what='geno'):
    """Return `(n, m, slice_fn)` where `slice_fn(lo, hi)` yields a genotype block of SNPs
    `lo:hi` in the input's native format (`(packed[lo:hi], n)` or `dense[:, lo:hi]`)."""
    if isinstance(geno, tuple) and len(geno) == 2:
        packed, n = np.asarray(geno[0]), int(geno[1])
        return n, packed.shape[0], (lambda lo, hi: (packed[lo:hi], n))
    if hasattr(geno, 'packed') and hasattr(geno, 'n'):
        packed, n = geno.packed, int(geno.n)
        return n, packed.shape[0], (lambda lo, hi: (packed[lo:hi], n))
    G = np.asarray(geno)
    if G.ndim != 2:
        raise ValueError('%s must be a falconer.geno.Bed, an (n, m) matrix, or a (packed, n) tuple'
                         % what)
    return G.shape[0], G.shape[1], (lambda lo, hi: G[:, lo:hi])


def resolve_individuals(individuals, n_all):
    """Resolve an `individuals` mask/index argument against `n_all` rows; return `(rows, idx)`
    where `rows` is `None` when all rows are selected in order."""
    if individuals is None:
        return None, np.arange(n_all, dtype=np.int64)
    r = np.asarray(individuals)
    if r.dtype == bool:
        if r.shape != (n_all,):
            raise ValueError('individuals: a mask must have one entry per row of geno (%d)' % n_all)
        r = np.flatnonzero(r)
    r = np.ascontiguousarray(r, dtype=np.int64).reshape(-1)
    if len(r) and (r.min() < 0 or r.max() >= n_all):
        raise ValueError('individuals: row indices out of bounds')
    rows = None if np.array_equal(r, np.arange(n_all)) else r
    return rows, r
