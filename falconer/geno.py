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
