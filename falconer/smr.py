"""SMR and HEIDI (Zhu et al. 2016, Nat Genet 48:481; program `smr` of the Yang lab).

For every probe (gene) with a cis-eQTL at p < 5e-8 the SMR test uses the top cis-eQTL z as
instrument for the effect of expression (x) on the trait (y):

    b_xy = b_zy / b_zx      se(b_xy)^2 = (se_zy^2 b_zx^2 + se_zx^2 b_zy^2) / b_zx^4
    T_SMR = b_xy^2 / se^2 = z_zy^2 z_zx^2 / (z_zy^2 + z_zx^2)   ~ chi-square(1)

and the HEIDI test asks whether the b_xy estimated at other cis-SNPs in LD with the top SNP
agree with it (one shared causal variant) or not (linkage).  With d_i = b_xy(top) - b_xy(i)
for the m - 1 other SNPs, the statistic is sum_i d_i^2 / var(d_i), a weighted sum of 1-df
chi-squares whose weights are the eigenvalues of the correlation matrix of d; LD comes from
a reference panel.

This module follows the published program (version 1.3.1, source github.com/jianyangqt/smr)
step by step, including the details its documentation does not state; names of its
functions are given in brackets.  See smr/README.md for the list.

What is organised differently:

  * Everything that does not depend on the GWAS is computed once per set of SNPs: the SNPs
    shared by the eQTL data, the panel and the GWAS, the top cis-eQTL of each probe, the
    SNPs of its HEIDI test and their LD matrix.  GWAS that report the same SNPs (with
    alleles and frequencies that pass the same checks) form one group and share all of
    it; a further trait of a group costs one small eigenvalue problem per probe.
  * Probes are screened in one vectorised pass (largest cis |z| per probe), so that only
    probes that can pass the p-value threshold are looked at one by one.
  * The panel's genotypes stay 2-bit packed and memory-mapped; they are decoded only for
    the (at most 500) SNPs of a probe's HEIDI test.  Allele frequencies of the panel are
    counted on the packed bytes.
  * The per-trait arithmetic of the HEIDI test is a C kernel (_smr.c).

Entry points: `Eqtl` (BESD reader, sparse and dense, and the native layout written by
`write_native`), `read_gwas`, `Panel`, `run` (one eQTL data set against any number of GWAS),
`format_smr` (the program's .smr table).  `write_besd` writes BESD files (tests, simulations).
"""
import ctypes
import math
import os

import numpy as np
import pandas as pd

from . import build, geno

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_smr.c')
MAX_NUM_LD = 500            # the program's limit on the SNPs whose LD with the top SNP is computed
SPARSE_3, SPARSE_3F, DENSE_1, DENSE_3 = 3, 0x40400000, 0, 5
RESERVED = 16
NATIVE_VERSION = 2

DEFAULTS = dict(peqtl_smr=5.0e-8, peqtl_heidi=1.5654e-3, ld_upper=0.9, ld_lower=0.05, heidi_min_m=3,
                heidi_max_m=20, cis_wind=2000, diff_freq=0.2, diff_freq_prop=0.05, psmr=1.0,
                heidi_off=False, freq_check=True)


class SmrError(Exception):
    pass


# --------------------------------------------------------------------------
# C kernel
# --------------------------------------------------------------------------
def _lib():
    lib = build.load(_SRC, quiet=True)
    if lib is not None and not getattr(lib, '_fsg_ready', False):
        p, i64, ci, d = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_double
        lib.fsg_smr_max_abs_id.argtypes = [p, i64]
        lib.fsg_smr_max_abs_id.restype = ci
        lib.fsg_smr_pchisqsum.argtypes = [d, p, ci, p]
        lib.fsg_smr_pchisqsum.restype = d
        lib.fsg_smr_heidi.argtypes = [ci, p, p, p, ci, p, p, p, p, p]
        lib.fsg_smr_heidi.restype = None
        lib.fsg_smr_eigvals.argtypes = [p, ci, p, p]
        lib.fsg_smr_eigvals.restype = ci
        lib.fsg_smr_pchisq1.argtypes = [p, i64, p]
        lib.fsg_smr_pchisq1.restype = None
        lib._fsg_ready = True
    return lib


# --------------------------------------------------------------------------
# distribution functions, as the program evaluates them
# --------------------------------------------------------------------------
def pchisq1(x):
    """upper tail of chi-square(1), erfc(sqrt(x / 2)) [StatFunc::pchisq, dcdflib]"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 0:
        return math.erfc(math.sqrt(x / 2.0)) if x >= 0 else float('nan')
    lib = _lib()
    if lib is None:
        from scipy import special
        return special.erfc(np.sqrt(x / 2.0))
    xc = np.ascontiguousarray(x)
    out = np.empty(xc.shape)
    lib.fsg_smr_pchisq1(build.ptr(xc), xc.size, build.ptr(out))
    return out


def _gammln(xx):
    cof = (76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155,
           0.1208650973866179e-2, -0.5395239384953e-5)
    y = x = xx
    tmp = x + 5.5
    tmp -= (x + 0.5) * np.log(tmp)
    ser = 1.000000000190015
    for c in cof:
        y += 1
        ser += c / y
    return -tmp + np.log(2.5066282746310005 * ser / x)


def _chi_prob(df, x):
    """[StatFunc::chi_prob]: 1 - P(df / 2, x / 2) by the series / continued fraction of the
    program (relative accuracy about 1e-8, which is what places the HEIDI threshold)"""
    a, x = df * 0.5, x * 0.5
    gln = _gammln(a)
    if x < a + 1.0:
        if x <= 0.0:
            return 1.0
        ap = a
        dl = sm = 1.0 / a
        for _ in range(500):
            ap += 1
            dl *= x / ap
            sm += dl
            if abs(dl) < abs(sm) * 1.0e-08:
                break
        return 1 - sm * np.exp(-x + a * np.log(x) - gln)
    eps = np.finfo(float).eps
    fpmin = np.finfo(float).tiny / eps
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 101):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        dl = d * c
        h *= dl
        if abs(dl - 1.0) <= eps:
            break
    return 1 - (1.0 - np.exp(-x + a * np.log(x) - gln) * h)


def chi_val(df, prob):
    """[StatFunc::chi_val]: the chi-square value with upper tail `prob`, by the program's
    step-halving search (stops when the step is below 1e-8)."""
    walk = 100.0
    val = walk
    pb = _chi_prob(df, val)
    if abs(pb - prob) < 1.0e-08:
        return val
    if pb > prob:
        preway = 1.0
        val += walk
    else:
        preway = -1.0
        val -= walk
    while True:
        pb = _chi_prob(df, val)
        way = 1.0 if pb > prob else -1.0
        if abs(preway - way) > 1.0e-08:
            walk *= 0.5
        val += walk * way
        preway = way
        if walk < 1.0e-08:
            break
    return val


def max_abs_id(z):
    """[CommFunc::max_abs_id]: index of the largest |z|; a later element also replaces the
    current one when it is smaller by less than 1e-6."""
    z = np.ascontiguousarray(z, dtype=np.float64)
    lib = _lib()
    if lib is not None:
        return int(lib.fsg_smr_max_abs_id(build.ptr(z), len(z)))
    return _py_max_abs_id(z)


def _py_max_abs_id(z):
    # the kernel's chain exactly: the comparison value can drift below the running maximum
    # through a chain of near-ties, so no element can be screened out in advance
    a = np.abs(np.asarray(z, dtype=np.float64)).tolist()
    k, cmpv = 0, a[0]
    for i in range(1, len(a)):
        if cmpv - a[i] < 1e-6:
            cmpv, k = a[i], i
    return k


def _py_pnorm(x):
    z = -x if x > 0 else x
    t0 = 1 / (1 + 0.2316419 * abs(z))
    z1 = np.exp(-0.5 * z * z) / 2.50662827463
    p0 = z1 * t0 * (0.31938153 + t0 * (-0.356563782 + t0 * (1.781477937 + t0 * (-1.821255978 + 1.330274429 * t0))))
    return p0 if x >= 0 else 1.0 - p0


def _py_brent(lam, x, a, b, tol):
    f = lambda s: float(np.sum(lam / (1.0 - 2.0 * s * lam)) - x)  # noqa: E731
    c, d = 0.0, 1.7976931348623157E+308
    fa, fb = f(a), f(b)
    if fa * fb >= 0:
        return a if fa < fb else b
    if abs(fa) < abs(fb):
        a, b, fa, fb = b, a, fb, fa
    c, fc = a, fa
    mflag, i = True, 0
    while not (fb == 0) and abs(a - b) > tol:
        if fa != fc and fb != fc:
            s = a * fb * fc / (fa - fb) / (fa - fc) + b * fa * fc / (fb - fa) / (fb - fc) + c * fa * fb / (fc - fa) / (fc - fb)
        else:
            s = b - fb * (b - a) / (fb - fa)
        t2 = (3 * a + b) / 4
        if (not ((t2 < s < b) or (b < s < t2))) or (mflag and abs(s - b) >= abs(b - c) / 2) or \
                ((not mflag) and abs(s - b) >= abs(c - d) / 2):
            s = (a + b) / 2
            mflag = True
        elif (mflag and abs(b - c) < tol) or ((not mflag) and abs(c - d) < tol):
            s = (a + b) / 2
            mflag = True
        else:
            mflag = False
        fs = f(s)
        d, c, fc = c, b, fb
        if fa * fs < 0:
            b, fb = s, fs
        else:
            a, fa = s, fs
        if abs(fa) < abs(fb):
            a, b, fa, fb = b, a, fb, fa
        i += 1
        if i > 1000:
            return None
    return b


def _satterthwaite(arg, df):
    if not np.isfinite(arg):
        return 2.0
    from scipy import special                # rarely needed: imported here to keep start-up short
    return float(special.gammaincc(df / 2.0, arg / 2.0))


def _py_pchisqsum(x, lam):
    """[StatFunc::pchisqsum] in Python (the fallback without a compiler, and the test of the kernel)"""
    lam = np.asarray(lam, dtype=np.float64)
    p = 2.0
    d = lam.max()
    if d > 0.0:
        ls, xs = lam / d, x / d
        m = ls.min()
        with np.errstate(all='ignore'):
            lmin = 0.499995 / m if m < 0.0 else (-0.01 if xs > ls.sum() else -0.5 * len(ls) / xs)
            lmax = 0.499995 / ls.max()
            hz = _py_brent(ls, xs, lmin, lmax, 1e-08)
            if hz is not None and abs(hz) >= 1e-04:
                sign = -1.0 if hz < 0.0 else 1.0
                w = sign * np.sqrt(2 * (hz * xs - (-0.5 * np.sum(np.log(1.0 - 2.0 * hz * ls)))))
                v = hz * np.sqrt(2.0 * np.sum((ls / (1.0 - 2.0 * hz * ls)) ** 2))
                p = _py_pnorm(w + np.log(v / w) / w)
    if not (p <= 1.0):              # NaN saddle point: not usable either
        s, sq = lam.sum(), lam @ lam
        return 2.0 if abs(s) < np.finfo(float).eps else _satterthwaite(x / (sq / s), s * s / sq)
    return float(p)


def pchisqsum(x, lam):
    """Upper tail of sum_i lam_i chi2_1 at x as the program approximates it: saddle point
    (Kuonen 1999), Satterthwaite when that is not usable."""
    lam = np.ascontiguousarray(lam, dtype=np.float64)
    lib = _lib()
    if lib is None:
        return _py_pchisqsum(x, lam)
    aux = np.empty(2)
    p = lib.fsg_smr_pchisqsum(float(x), build.ptr(lam), len(lam), build.ptr(aux))
    return _satterthwaite(aux[0], aux[1]) if p == -1.0 else float(p)


def _py_heidi(C, bxz, zxz, byz, seyz):
    """[bxy_hetero3] for one trait, in NumPy"""
    m = len(bxz)
    mx = _py_max_abs_id(zxz)
    with np.errstate(all='ignore'):
        bxy = byz / bxz
        bb, zz = np.outer(bxy, bxy), np.outer(zxz, zxz)
        cov = C * (np.outer(seyz, seyz) / np.outer(bxz, bxz) + bb / zz) - bb / (zz * zz)
        o = np.array([i for i in range(m) if i != mx])
        t1, t3 = cov[mx, mx], cov[mx, o]
        vdev = t1 + cov[np.ix_(o, o)] - t3[None, :] - t3[:, None]
        vdev[np.diag_indices_from(vdev)] += 1e-8
        var = t1 + np.diag(cov)[o] - 2 * t3 + 1e-8
        chi = np.sum((bxy[mx] - bxy[o]) ** 2 / var)
        dg = np.diag(vdev)
        corr = vdev / np.sqrt(np.outer(dg, dg))
        if not np.isfinite(corr).all():
            return np.nan
        return _py_pchisqsum(chi, np.linalg.eigvalsh(corr))


def heidi(C, bxz, zxz, byz, seyz):
    """HEIDI p-values of one probe for T traits.
    C (m x m): LD (r) of the SNPs of the test, the top SNP among them; bxz, zxz (m): eQTL
    effects and z-scores; byz, seyz (T x m): GWAS effects and standard errors.
    Returns T values rounded to single precision as the program does (NaN = not available)."""
    C = np.ascontiguousarray(C, dtype=np.float64)
    bxz = np.ascontiguousarray(bxz, dtype=np.float64)
    zxz = np.ascontiguousarray(zxz, dtype=np.float64)
    byz = np.ascontiguousarray(np.atleast_2d(byz), dtype=np.float64)
    seyz = np.ascontiguousarray(np.atleast_2d(seyz), dtype=np.float64)
    T, m = byz.shape
    lib = _lib()
    if lib is None:
        p = np.array([_py_heidi(C, bxz, zxz, byz[t], seyz[t]) for t in range(T)])
    else:
        p, aux, work = np.empty(T), np.empty((T, 2)), np.empty(2 * m * m + 6 * m)
        lib.fsg_smr_heidi(m, build.ptr(C), build.ptr(bxz), build.ptr(zxz), T, build.ptr(byz), build.ptr(seyz),
                          build.ptr(p), build.ptr(aux), build.ptr(work))
        for t in np.flatnonzero(p == -1.0):
            p[t] = _satterthwaite(aux[t, 0], aux[t, 1])
    return p.astype(np.float32).astype(np.float64)


# --------------------------------------------------------------------------
# eQTL summary data: BESD (.besd / .esi / .epi) and the native layout
# --------------------------------------------------------------------------
def _upper(v):
    """upper-case strings of a column with few distinct values (alleles)"""
    codes, uniq = pd.factorize(np.asarray(v, dtype=object), use_na_sentinel=False)
    return np.array([u.upper() if isinstance(u, str) else 'NA' for u in uniq], dtype=object)[codes]


def _chr_code(v):
    """chromosome column as the program reads it: X -> 23, Y -> 24, otherwise atoi()"""
    codes, uniq = pd.factorize(np.asarray(v, dtype=object), use_na_sentinel=False)
    val = []
    for u in uniq:
        u = str(u)
        try:
            val.append(23 if u.upper() == 'X' else 24 if u.upper() == 'Y' else int(float(u)))
        except ValueError:
            val.append(0)
    return np.array(val, dtype=np.int32)[codes]


def _table(path, dtypes):
    """white-space separated table without header; columns of `dtypes` (position -> type)"""
    return pd.read_csv(path, sep=r'\s+', header=None, usecols=sorted(dtypes), dtype=dtypes, keep_default_na=False,
                       na_values={c: ['NA', 'na'] for c, t in dtypes.items() if t is not str})


def read_esi(path):
    """.esi: chr, SNP, genetic distance, bp, A1 (effect allele), A2, [frequency of A1]"""
    ncol = pd.read_csv(path, sep=r'\s+', header=None, nrows=1).shape[1]
    if ncol < 6:
        raise SmrError('%s: expected at least 6 columns' % path)
    dt = {0: str, 1: str, 3: np.int64, 4: str, 5: str}
    if ncol >= 7:
        dt[6] = np.float64
    d = _table(path, dt)
    frq = d[6].fillna(-9.0).values if ncol >= 7 else np.full(len(d), -9.0)
    return pd.DataFrame({'chr': _chr_code(d[0].values), 'SNP': d[1].values, 'bp': d[3].values,
                         'A1': _upper(d[4].values), 'A2': _upper(d[5].values), 'freq': frq})


def read_epi(path):
    """.epi: chr, probe, genetic distance, bp, gene, orientation"""
    ncol = pd.read_csv(path, sep=r'\s+', header=None, nrows=1).shape[1]
    if ncol < 5:
        raise SmrError('%s: expected at least 5 columns' % path)
    dt = {0: str, 1: str, 3: np.int64, 4: str}
    if ncol > 5:
        dt[5] = str
    d = _table(path, dt)
    return pd.DataFrame({'chr': _chr_code(d[0].values), 'probe': d[1].values, 'bp': d[3].values,
                         'gene': d[4].values, 'orient': d[5].values if ncol > 5 else '+'})


class Eqtl(object):
    """eQTL summary statistics of P probes at S SNPs.

    esi, epi     DataFrames (see read_esi / read_epi)
    kind         'sparse': start (P + 1), idx (SNP index), b, se (float32) hold the entries of
                 probe i at start[i]:start[i + 1], in the order of the file;
                 'dense': `mat` is a memory map of shape (P, 2, S), -9 = missing
    panel_order  the program's order of a probe's SNPs is that of the file for sparse data and
                 that of the reference panel for dense data (it matters only for exact ties)
    """

    def __init__(self, prefix):
        self.prefix = prefix
        nat = prefix if prefix.endswith('.npz') else None
        if nat is None and not os.path.exists(prefix + '.besd') and os.path.exists(prefix + '.npz'):
            nat = prefix + '.npz'
        if nat is not None:
            self._load_native(nat)
            return
        self.esi, self.epi = read_esi(prefix + '.esi'), read_epi(prefix + '.epi')
        S, P = len(self.esi), len(self.epi)
        path = prefix + '.besd'
        size = os.path.getsize(path)
        flag = int(np.fromfile(path, dtype=np.uint32, count=1)[0])
        self.cis_wind = None
        if flag in (SPARSE_3, SPARSE_3F):
            off = RESERVED * 4 if flag == SPARSE_3 else 4
            if flag == SPARSE_3:
                head = np.fromfile(path, dtype=np.int32, count=RESERVED)
                if head[2] != S or head[3] != P:
                    raise SmrError('%s: the .esi / .epi files do not match the .besd file' % prefix)
            nval = int(np.fromfile(path, dtype=np.uint64, count=1, offset=off)[0])
            ncol = 2 * P + 1
            if size != off + 8 + ncol * 8 + nval * 8:
                raise SmrError('%s.besd: wrong size for its header' % prefix)
            cols = np.fromfile(path, dtype=np.uint64, count=ncol, offset=off + 8).astype(np.int64)
            rowid = np.memmap(path, dtype=np.uint32, mode='r', offset=off + 8 + ncol * 8, shape=(nval,))
            val = np.memmap(path, dtype=np.float32, mode='r', offset=off + 8 + ncol * 8 + nval * 4, shape=(nval,))
            num = cols[1::2] - cols[0:-1:2]                         # entries of each probe
            if not np.array_equal(cols[2::2] - cols[1::2], num):
                raise SmrError('%s.besd: effect and standard-error blocks differ in length' % prefix)
            start = np.concatenate(([0], np.cumsum(num)))
            # positions of the effect entries of all probes, in order
            pos = np.arange(start[-1], dtype=np.int64) + np.repeat(cols[0:-1:2] - start[:-1], num)
            self.kind, self.start = 'sparse', start
            self.idx = np.asarray(rowid[pos], dtype=np.uint32)
            self.b = np.asarray(val[pos], dtype=np.float32)
            self.se = np.asarray(val[pos + np.repeat(num, num)], dtype=np.float32)
            self.panel_order = False
        elif flag in (DENSE_1, DENSE_3):
            off = RESERVED * 4 if flag == DENSE_3 else 4
            if size != off + P * S * 8:
                raise SmrError('%s.besd: wrong size for a dense file of %d probes and %d SNPs' % (prefix, P, S))
            self.kind = 'dense'
            self.mat = np.memmap(path, dtype=np.float32, mode='r', offset=off, shape=(P, 2, S))
            self.panel_order = True
        else:
            raise SmrError('%s.besd: file type 0x%x is not supported (old BESD layouts: update the file with '
                           'smr --beqtl-summary <prefix> --make-besd --out <new>)' % (prefix, flag))

    def _load_native(self, path):
        z = np.load(path, allow_pickle=False)
        if int(z['version']) != NATIVE_VERSION:
            raise SmrError('%s: written by another version of falconer smr prep' % path)
        dec = lambda a: a.astype(object)  # noqa: E731
        self.esi = pd.DataFrame({'chr': z['esi_chr'], 'SNP': dec(z['esi_snp']), 'bp': z['esi_bp'], 'A1': dec(z['esi_a1']),
                                 'A2': dec(z['esi_a2']), 'freq': z['esi_freq']})
        self.epi = pd.DataFrame({'chr': z['epi_chr'], 'probe': dec(z['epi_probe']), 'bp': z['epi_bp'],
                                 'gene': dec(z['epi_gene']), 'orient': dec(z['epi_orient'])})
        self.kind = 'sparse'
        self.start, self.idx, self.b, self.se = z['start'], z['idx'], z['b'], z['se']
        self.panel_order = bool(z['panel_order'])
        self.cis_wind = int(z['cis_wind'])

    @property
    def n_entries(self):
        return int(self.start[-1]) if self.kind == 'sparse' else int(self.mat.shape[0]) * int(self.mat.shape[2])

    def probe(self, i):
        """(SNP indices, b, se) of probe i: stored entries (sparse) or non-missing ones (dense)"""
        if self.kind == 'sparse':
            s = slice(self.start[i], self.start[i + 1])
            return self.idx[s], self.b[s], self.se[s]
        b, se = np.asarray(self.mat[i, 0]), np.asarray(self.mat[i, 1])
        ok = np.flatnonzero(np.abs(se + 9) > 1e-6)
        return ok, b[ok], se[ok]


def write_native(eq, out, cis_wind=2000):
    """Write `eq` in the suite's layout: one uncompressed .npz with the SNP and probe tables
    as arrays and, per probe, the entries within `cis_wind` kb of the probe on its
    chromosome (the only ones `--smr` uses), effects and standard errors side by side.
    Returns the number of entries written."""
    es, ep = eq.esi, eq.epi
    schr, sbp = es['chr'].values, es['bp'].values
    I, B, E, start = [], [], [], [0]
    w = int(cis_wind) * 1000
    for i in range(len(ep)):
        idx, b, se = eq.probe(i)
        keep = (schr[idx] == ep['chr'].values[i]) & (np.abs(ep['bp'].values[i] - sbp[idx]) <= w)
        I.append(np.asarray(idx[keep], dtype=np.uint32))
        B.append(np.asarray(b[keep], dtype=np.float32))
        E.append(np.asarray(se[keep], dtype=np.float32))
        start.append(start[-1] + int(keep.sum()))
    enc = lambda a: np.asarray(a, dtype=str)  # noqa: E731
    cat = lambda L, t: np.concatenate(L) if L else np.zeros(0, dtype=t)  # noqa: E731
    path = out if out.endswith('.npz') else out + '.npz'
    np.savez(path, version=NATIVE_VERSION, cis_wind=int(cis_wind), panel_order=bool(eq.panel_order),
             esi_chr=schr.astype(np.int32), esi_snp=enc(es['SNP'].values), esi_bp=sbp.astype(np.int64),
             esi_a1=enc(es['A1'].values), esi_a2=enc(es['A2'].values), esi_freq=es['freq'].values.astype(np.float64),
             epi_chr=ep['chr'].values.astype(np.int32), epi_probe=enc(ep['probe'].values), epi_bp=ep['bp'].values.astype(np.int64),
             epi_gene=enc(ep['gene'].values), epi_orient=enc(ep['orient'].values),
             start=np.asarray(start, dtype=np.int64), idx=cat(I, np.uint32), b=cat(B, np.float32), se=cat(E, np.float32))
    return start[-1]


def write_besd(prefix, esi, epi, entries, dense=False, sample_size=-9):
    """Write .besd / .esi / .epi as `smr --make-besd` (sparse, type 3) or `--make-besd-dense`
    (type 5).  esi: DataFrame chr SNP bp A1 A2 [freq]; epi: DataFrame chr probe bp gene
    [orient]; entries: per probe (SNP indices, b, se)."""
    S, P = len(esi), len(epi)
    with open(prefix + '.esi', 'w') as f:
        frq = esi['freq'].values if 'freq' in esi.columns else np.full(S, np.nan)
        for c, s, bp, a1, a2, q in zip(esi['chr'].values, esi['SNP'].values, esi['bp'].values, esi['A1'].values,
                                       esi['A2'].values, frq):
            f.write('%s\t%s\t0\t%d\t%s\t%s\t%s\n' % (c, s, bp, a1, a2, 'NA' if not np.isfinite(q) or q < 0 else '%.6g' % q))
    with open(prefix + '.epi', 'w') as f:
        ori = epi['orient'].values if 'orient' in epi.columns else ['+'] * P
        for c, p, bp, g, o in zip(epi['chr'].values, epi['probe'].values, epi['bp'].values, epi['gene'].values, ori):
            f.write('%s\t%s\t0\t%d\t%s\t%s\n' % (c, p, bp, g, o))
    head = np.full(RESERVED, -9, dtype=np.int32)
    head[0], head[1], head[2], head[3] = (DENSE_3 if dense else SPARSE_3), sample_size, S, P
    with open(prefix + '.besd', 'wb') as f:
        f.write(head.tobytes())
        if dense:
            for idx, b, se in entries:
                row = np.full((2, S), -9.0, dtype=np.float32)
                row[0, idx], row[1, idx] = b, se
                f.write(row.tobytes())
            return
        num = np.array([len(e[0]) for e in entries], dtype=np.uint64)
        cols = np.zeros(2 * P + 1, dtype=np.uint64)
        cols[1:] = np.cumsum(np.repeat(num, 2))
        f.write(np.uint64(2 * num.sum()).tobytes())
        f.write(cols.tobytes())
        for idx, b, se in entries:
            r = np.asarray(idx, dtype=np.uint32).tobytes()
            f.write(r + r)
        for idx, b, se in entries:
            f.write(np.asarray(b, dtype=np.float32).tobytes() + np.asarray(se, dtype=np.float32).tobytes())


# --------------------------------------------------------------------------
# GWAS summary statistics
# --------------------------------------------------------------------------
_SUITE_COLS = {'Z', 'BETA', 'SE', 'N'}


class Gwas(object):
    """One GWAS: snp, a1, a2 (upper case); and either b, se (per-allele effect of a1, -9 =
    missing se), p, or z, n (suite format without BETA / SE: effects are derived once the
    allele frequency is known); freq of a1 (-9 = not given)."""


def read_gwas(path, fmt='auto'):
    """A GWAS in SMR's .ma format (eight columns: SNP A1 A2 freq b se p n; A1 = effect
    allele) or in the suite's format (SNP A1 A2 Z N, optionally BETA SE FRQ P)."""
    head = list(pd.read_csv(path, sep=r'\s+', nrows=0).columns)
    up = [h.upper() for h in head]
    if fmt == 'auto':
        fmt = 'sumstats' if ('Z' in up or ('BETA' in up and 'SE' in up)) and 'SNP' in up and 'A1' in up else 'ma'
    g = Gwas()
    g.path, g.format = path, fmt
    if fmt == 'ma':
        if len(head) != 8 or up[0] != 'SNP':
            raise SmrError('%s: a .ma file has 8 columns (SNP A1 A2 freq b se p n) and a header that starts with SNP' % path)
        d = pd.read_csv(path, sep=r'\s+', header=0, names=['SNP', 'A1', 'A2', 'freq', 'b', 'se', 'p', 'n'],
                        usecols=['SNP', 'A1', 'A2', 'freq', 'b', 'se', 'p'], dtype={'SNP': str, 'A1': str, 'A2': str},
                        keep_default_na=False, na_values=['NA', 'na'])
        d = d.drop_duplicates('SNP')                       # the program renames later duplicates: they match nothing
        g.snp = d['SNP'].values
        g.a1, g.a2 = _upper(d['A1'].values), _upper(d['A2'].values)
        num = lambda c, fill: pd.to_numeric(d[c], errors='coerce').fillna(fill).values.astype(np.float64)  # noqa: E731
        g.freq, g.b, g.se, g.p = num('freq', -9.0), num('b', 0.0), num('se', -9.0), num('p', 0.0)
        g.z = g.n = None
        return g
    ren = {h: h.upper() for h in head}
    d = pd.read_csv(path, sep=r'\s+', dtype={h: str for h in head if h.upper() in ('SNP', 'A1', 'A2', 'CHR')},
                    keep_default_na=False, na_values=['NA', 'na', '']).rename(columns=ren)
    for c in ('SNP', 'A1', 'A2'):
        if c not in d.columns:
            raise SmrError('%s: column %s not found' % (path, c))
    d = d.drop_duplicates('SNP')
    have_bse = 'BETA' in d.columns and 'SE' in d.columns
    if have_bse:
        d = d[np.isfinite(pd.to_numeric(d['BETA'], errors='coerce')) & (pd.to_numeric(d['SE'], errors='coerce') > 0)]
    else:
        if 'Z' not in d.columns or 'N' not in d.columns:
            raise SmrError('%s: needs BETA and SE, or Z and N' % path)
        d = d[np.isfinite(pd.to_numeric(d['Z'], errors='coerce')) & (pd.to_numeric(d['N'], errors='coerce') > 0)]
    g.snp = d['SNP'].values
    g.a1, g.a2 = _upper(d['A1'].values), _upper(d['A2'].values)
    fcol = next((c for c in ('FRQ', 'FREQ', 'MAF') if c in d.columns), None)
    g.freq = pd.to_numeric(d[fcol], errors='coerce').fillna(-9.0).values.astype(np.float64) if fcol else np.full(len(d), -9.0)
    if have_bse:
        g.b, g.se = d['BETA'].values.astype(np.float64), d['SE'].values.astype(np.float64)
        zz = g.b / g.se
        g.z = g.n = None
    else:
        g.b = g.se = None
        g.z, g.n = d['Z'].values.astype(np.float64), d['N'].values.astype(np.float64)
        zz = g.z
    g.p = d['P'].values.astype(np.float64) if 'P' in d.columns else pchisq1(zz * zz)
    return g


def per_allele(z, n, f):
    """Per-allele effect and standard error from a z-score, the sample size and the allele
    frequency, for a trait of unit variance: se = 1 / sqrt(2 f (1 - f) (n + z^2))."""
    with np.errstate(divide='ignore', invalid='ignore'):
        se = 1.0 / np.sqrt(2.0 * f * (1.0 - f) * (n + z * z))
        return z * se, se


# --------------------------------------------------------------------------
# reference panel
# --------------------------------------------------------------------------
class Panel(object):
    """PLINK reference panel: one prefix, or a pattern with @ for the chromosome (the files
    are then used as if merged in chromosome order)."""

    def __init__(self, bfile, chroms=None):
        if '@' in bfile:
            chroms = chroms or [str(c) for c in list(range(1, 24)) + ['X'] if os.path.exists(bfile.replace('@', str(c)) + '.bed')]
            prefixes = [bfile.replace('@', str(c)) for c in chroms]
            if not prefixes:
                raise SmrError('no panel file found for %s' % bfile)
        else:
            prefixes = [bfile]
        self.beds = [geno.Bed(p, mmap=True) for p in prefixes]
        self.n = self.beds[0].n
        if any(b.n != self.n for b in self.beds):
            raise SmrError('the panel files have different numbers of individuals')
        self.offset = np.concatenate(([0], np.cumsum([b.m for b in self.beds])))
        self.snp = np.concatenate([b.bim['SNP'].values for b in self.beds])
        self.a1 = _upper(np.concatenate([b.bim['A1'].values for b in self.beds]))
        self.a2 = _upper(np.concatenate([b.bim['A2'].values for b in self.beds]))

    def _split(self, rows):
        which = np.searchsorted(self.offset, rows, side='right') - 1
        for k in np.unique(which):
            sel = np.flatnonzero(which == k)
            yield self.beds[k], sel, rows[sel] - self.offset[k]

    def a1_freq(self, rows):
        """frequency of the first .bim allele among the non-missing calls, counted on the
        packed bytes (NaN when every call is missing)"""
        rows = np.asarray(rows, dtype=np.int64)
        out = np.zeros(len(rows))
        v = np.arange(256)
        cnt, obs = np.zeros(256, dtype=np.uint8), np.zeros(256, dtype=np.uint8)
        tail_c, tail_o = np.zeros(256, dtype=np.uint8), np.zeros(256, dtype=np.uint8)
        r = self.n % 4
        for k in range(4):
            code = (v >> (2 * k)) & 3
            c, o = np.array([2, 0, 1, 0], dtype=np.uint8)[code], (code != 1).astype(np.uint8)
            cnt += c
            obs += o
            if r == 0 or k < r:
                tail_c += c
                tail_o += o
        for bed, sel, loc in self._split(rows):
            for s in range(0, len(loc), 20000):
                pk = bed.packed[loc[s:s + 20000]]
                c = cnt[pk[:, :-1]].sum(axis=1, dtype=np.int64) + tail_c[pk[:, -1]]
                o = obs[pk[:, :-1]].sum(axis=1, dtype=np.int64) + tail_o[pk[:, -1]]
                out[sel[s:s + 20000]] = np.where(o > 0, c / np.maximum(o, 1) / 2.0, np.nan)
        return out

    def dosage(self, rows, flip):
        """(len(rows), n) dosages of the first .bim allele (of the second where flip),
        missing calls replaced by the SNP's mean [make_XMat]"""
        rows = np.asarray(rows, dtype=np.int64)
        flip = np.asarray(flip, dtype=np.uint8)
        if len(self.beds) == 1:
            return self.beds[0].standardized(rows, mode=0, flip=flip)
        X = np.empty((len(rows), self.n))
        for bed, sel, loc in self._split(rows):
            X[sel] = bed.standardized(loc, mode=0, flip=flip[sel])
        return X


# --------------------------------------------------------------------------
# the SNPs of the HEIDI test of one probe (does not depend on the GWAS)
# --------------------------------------------------------------------------
def _top_by_z(ids, absz, k):
    """[update_snidx]: the k entries of `ids` with the largest |z|, largest first; equal
    values in decreasing order of the id (a priority queue of (|z|, id) pairs)"""
    o = np.lexsort((ids, absz[ids]))[::-1][:k]
    return ids[o]


def _ld_one_to_many(X, t):
    """[ld_calc_o2m]: r of SNP t with every row of X (raw dosages); the sum and the sum of
    squares of SNP t pass through single precision, as in the program"""
    n = X.shape[1]
    sx, sxx, sxy = X.sum(axis=1), np.einsum('ij,ij->i', X, X), X @ X[t]
    sy, syy = float(np.float32(sx[t])), float(np.float32(sxx[t]))
    with np.errstate(divide='ignore', invalid='ignore'):
        return (sxy * n - sx * sy) / np.sqrt((sxx * n - sx * sx) * (syy * n - sy * sy))


def _cor(X):
    """[cor_calc]: correlation matrix of the rows of X (raw dosages)"""
    n = X.shape[1]
    sx, sxx = X.sum(axis=1), np.einsum('ij,ij->i', X, X)
    with np.errstate(divide='ignore', invalid='ignore'):
        sd = np.sqrt(sxx * n - sx * sx)
        return ((X @ X.T) * n - np.outer(sx, sx)) / np.outer(sd, sd)


def _prune_pairs(C, cut):
    """[rm_cor_sbat]: for every pair with |r| > cut one SNP is removed: the one that is in
    more such pairs, the earlier one when they are in equally many.  Returns the removed."""
    i, j = np.nonzero(np.tril(np.abs(C) > cut, -1))            # i > j
    if len(i) == 0:
        return np.zeros(0, dtype=np.int64)
    cnt = np.bincount(np.concatenate([i, j]), minlength=C.shape[0])
    return np.unique(np.where(cnt[j] < cnt[i], i, j))


def heidi_snps(z, dosage, thresh, ld_upper=0.9, ld_lower=0.05, min_m=3, max_m=20):
    """The SNPs of the HEIDI test of a probe [heidi_test_new].

    z        eQTL z-scores of the probe's cis-SNPs, in the program's order
    dosage   function(positions) -> raw dosages (len x n) of those SNPs in the panel
    thresh   chi-square threshold of --peqtl-heidi
    Returns (positions into z, in the order of the test; their LD matrix) or None when fewer
    than min_m SNPs remain at any step."""
    ids = np.flatnonzero(z * z - thresh > 1e-6)
    if len(ids) < min_m:
        return None
    absz = np.abs(z)
    if len(ids) > MAX_NUM_LD:
        ids = _top_by_z(ids, absz, MAX_NUM_LD)
    X = dosage(ids)
    top = max_abs_id(z[ids])
    if abs(ld_upper - 1) > 1e-6 or ld_lower > 0:
        r = _ld_one_to_many(X, top)
        with np.errstate(invalid='ignore'):
            r2 = r * r
            keep = (r2 < ld_upper) & (r2 > ld_lower)
        keep[top] = True
        keep = np.flatnonzero(keep)
        if len(keep) < min_m:
            return None
        ids, X = ids[keep], X[keep]
    C = _cor(X)
    m = len(ids)
    cut = np.sqrt(ld_upper)
    with np.errstate(invalid='ignore'):
        rm = _prune_pairs(C, cut) if cut < 1 else np.zeros(0, dtype=np.int64)
    if m - len(rm) < min_m:
        return None
    left = np.setdiff1d(np.arange(m), rm)
    if len(left) > max_m:
        left = _top_by_z(left, np.abs(z[ids]), max_m)
    return ids[left], np.ascontiguousarray(C[np.ix_(left, left)])


# --------------------------------------------------------------------------
# alignment of the three data sets
# --------------------------------------------------------------------------
class Reference(object):
    """What is shared by all traits: the eQTL data, the panel, and for every eQTL SNP its
    row in the panel, whether the panel's alleles are those of the eQTL data in the same
    or the swapped order, and the panel's frequency of the eQTL effect allele."""

    def __init__(self, eq, panel):
        self.eq, self.panel = eq, panel
        es = eq.esi
        snp = es['SNP'].values
        first = ~pd.Series(snp).duplicated().values             # later duplicates are renamed by the program
        prow = pd.Index(panel.snp)
        if not prow.is_unique:
            prow = pd.Index(np.where(pd.Series(panel.snp).duplicated().values, '\0dup', panel.snp))
            keep_first = ~pd.Series(panel.snp).duplicated().values
            rows = np.full(len(snp), -1, dtype=np.int64)
            pos = pd.Series(np.flatnonzero(keep_first), index=panel.snp[keep_first])
            got = pos.reindex(snp)
            rows[got.notna().values] = got.dropna().values.astype(np.int64)
        else:
            rows = prow.get_indexer(snp).astype(np.int64)
        rows[~first] = -1
        have = rows >= 0
        r = np.where(have, rows, 0)
        ea1, ea2 = es['A1'].values, es['A2'].values
        same = have & (ea1 == panel.a1[r]) & (ea2 == panel.a2[r])
        swap = have & ~same & (ea1 == panel.a2[r]) & (ea2 == panel.a1[r])
        self.row, self.in_panel, self.swap = rows, same | swap, swap
        self.n_named = int(have.sum())
        f = np.zeros(len(snp))
        ok = np.flatnonzero(self.in_panel)
        fa1 = panel.a1_freq(rows[ok])
        f[ok] = np.where(np.isnan(fa1), 0.0, np.where(swap[ok], 1.0 - fa1, fa1))
        self.freq = f
        self.snp_index = pd.Index(np.where(first, snp, '\0dup'))


class Trait(object):
    pass


def align(ref, g, name='', diff_freq=0.2, diff_freq_prop=0.05, freq_check=True):
    """Match one GWAS to the eQTL data and the panel as the program does [allele_check,
    freq_check]: SNPs present in all three by name, alleles (upper case) equal to those of
    the eQTL data in the same or the swapped order (no strand flips), and allele frequencies
    that differ by at most `diff_freq` between any two of the three.

    Returns a Trait: mask (eQTL SNPs used), b, se, p per eQTL SNP for the eQTL effect allele,
    and counts.  Raises SmrError when more than `diff_freq_prop` of the SNPs fail the
    frequency check (the program stops)."""
    es = ref.eq.esi
    S = len(es)
    last = getattr(ref, '_last', None)                           # GWAS of one source list the same SNPs in the same order
    if last is not None and len(last[0]) == len(g.snp) and (last[0] == g.snp).all():
        j = last[1]
    else:
        j = ref.snp_index.get_indexer(g.snp)
        ref._last = (g.snp, j)
    ok = j >= 0
    j, gi = j[ok], np.flatnonzero(ok)
    gidx = np.full(S, -1, dtype=np.int64)
    gidx[j[::-1]] = gi[::-1]                                    # first occurrence wins
    have = gidx >= 0
    k = np.where(have, gidx, 0)
    ea1, ea2 = es['A1'].values, es['A2'].values
    same = have & (ea1 == g.a1[k]) & (ea2 == g.a2[k])
    swap = have & ~same & (ea1 == g.a2[k]) & (ea2 == g.a1[k])
    inc = (same | swap) & ref.in_panel
    t = Trait()
    t.name, t.format = name, g.format
    t.n_gwas, t.n_common = len(g.snp), int((have & (ref.row >= 0)).sum())
    t.n_alleles = int(inc.sum())
    gf = np.where(have, g.freq[k], -9.0)
    gf = np.where(swap & (gf > 0), 1.0 - gf, gf)
    ef, bf = es['freq'].values, ref.freq
    fail = np.zeros(S, dtype=bool)
    if freq_check:
        c1 = (gf < 0) & (ef > 0)
        c2 = (gf > 0) & (ef < 0)
        c3 = (gf > 0) & (ef > 0)
        fail = inc & ((c1 & (np.abs(bf - ef) > diff_freq)) | (c2 & (np.abs(bf - gf) > diff_freq)) |
                      (c3 & ((np.abs(bf - gf) > diff_freq) | (np.abs(bf - ef) > diff_freq) | (np.abs(gf - ef) > diff_freq))))
    t.n_freq_fail = int(fail.sum())
    t.failed = np.flatnonzero(fail)
    t.gfreq = gf[t.failed]                                       # GWAS frequency of the SNPs that failed
    if t.n_alleles == 0:
        raise SmrError('%s: no SNP in common between the GWAS, the eQTL data and the reference panel' % name)
    if freq_check and t.n_freq_fail > diff_freq_prop * t.n_alleles:
        raise SmrError('%s: %d of %d SNPs (%.2f%% > %.2f%%) differ in allele frequency by more than %g between the data '
                       'sets; as the published program, the analysis of this trait is stopped (change --diff-freq-prop '
                       'to proceed)' % (name, t.n_freq_fail, t.n_alleles, 100.0 * t.n_freq_fail / t.n_alleles,
                                        100 * diff_freq_prop, diff_freq))
    inc &= ~fail
    if g.b is not None:
        b, se = np.where(have, g.b[k], 0.0), np.where(have, g.se[k], -9.0)
    else:
        f = np.where(gf > 0, gf, bf)                             # the GWAS's own frequency, else the panel's
        z = np.where(swap, -g.z[k], g.z[k])
        b, se = per_allele(z, g.n[k], f)
        bad = ~np.isfinite(se) | ~np.isfinite(b)
        b, se = np.where(bad, 0.0, b), np.where(bad, -9.0, se)
        swap = np.zeros(S, dtype=bool)                           # the sign is already that of the eQTL allele
    t.b = np.where(swap, -b, b)
    t.se = se
    t.p = np.where(have, g.p[k], np.nan)
    t.mask = inc & (se + 9 > 1e-6)
    t.n_used = int(t.mask.sum())
    return t


# --------------------------------------------------------------------------
# the analysis
# --------------------------------------------------------------------------
_W = {}             # state shared with forked workers


def _screen(eq, mask, cis, zmin):
    """probes whose largest cis |z| among the SNPs of `mask` can reach the --peqtl-smr threshold"""
    P = len(eq.epi)
    if eq.kind != 'sparse':
        return np.arange(P)
    schr, sbp = eq.esi['chr'].values, eq.esi['bp'].values
    num = np.diff(eq.start)
    out = np.zeros(P, dtype=bool)
    step = 500000                                               # entries per block: bounds the temporaries
    lo = 0
    while lo < P:                                               # blocks of probes of about `step` entries
        hi = int(np.searchsorted(eq.start, eq.start[lo] + step, side='left'))
        hi = min(max(hi, lo + 1), P)
        s = slice(eq.start[lo], eq.start[hi])
        idx = eq.idx[s]
        pr = np.repeat(np.arange(lo, hi), num[lo:hi])
        with np.errstate(divide='ignore', invalid='ignore'):
            az = np.abs(eq.b[s].astype(np.float64) / eq.se[s].astype(np.float64))
        ok = mask[idx] & (schr[idx] == eq.epi['chr'].values[pr]) & (np.abs(eq.epi['bp'].values[pr] - sbp[idx]) <= cis)
        # NaN (0 / 0) entries are left to the exact pass
        cand = ok & ~(az < zmin)
        out[lo:hi] = np.bincount(pr[cand] - lo, minlength=hi - lo) > 0
        lo = hi
    return np.flatnonzero(out)


def _probe_chunk(probes):
    ref, opt, traits, mask = _W['ref'], _W['opt'], _W['traits'], _W['mask']
    eq, panel = ref.eq, ref.panel
    schr, sbp = eq.esi['chr'].values, eq.esi['bp'].values
    pchr, pbp = eq.epi['chr'].values, eq.epi['bp'].values
    cis = int(opt['cis_wind']) * 1000
    thresh = _W['thresh']
    T = len(traits)
    B = np.stack([t.b for t in traits])
    E = np.stack([t.se for t in traits])
    out = []
    for i in probes:
        idx, b, se = eq.probe(i)
        sel = np.flatnonzero(mask[idx] & (schr[idx] == pchr[i]) & (np.abs(pbp[i] - sbp[idx]) <= cis))
        if len(sel) == 0:
            continue
        idx = np.asarray(idx[sel], dtype=np.int64)
        if eq.panel_order:                                      # dense data: the panel's order
            o = np.argsort(ref.row[idx], kind='stable')
            idx, sel = idx[o], sel[o]
        bx, sx = b[sel].astype(np.float64), se[sel].astype(np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            z = bx / sx
        top = max_abs_id(z)
        pxz = float(pchisq1(z[top] * z[top]))
        if not pxz <= opt['peqtl_smr']:
            continue
        s = idx[top]
        by, sy = B[:, s], E[:, s]
        bxy = by / bx[top]
        sexy = np.sqrt((sy * sy * bx[top] * bx[top] + sx[top] * sx[top] * by * by) / (bx[top] ** 4))
        pxy = pchisq1(bxy * bxy / (sexy * sexy))
        ph = np.full(T, np.nan)
        nh = np.zeros(T, dtype=np.int64)
        if not opt['heidi_off']:
            hs = heidi_snps(z, lambda ids: panel.dosage(ref.row[idx[ids]], ref.swap[idx[ids]]), thresh,
                            opt['ld_upper'], opt['ld_lower'], opt['heidi_min_m'], opt['heidi_max_m'])
            if hs is not None:
                ids, C = hs
                run = np.flatnonzero(pxy <= opt['psmr'])
                if len(run) and len(ids) >= 2:
                    cols = idx[ids]
                    ph[run] = heidi(C, bx[ids], z[ids], B[np.ix_(run, cols)], E[np.ix_(run, cols)])
                    nh[run] = len(ids)
        out.append((i, s, bx[top], sx[top], pxz, by, sy, bxy, sexy, pxy, ph, nh))
    return out


def run(ref, traits, threads=1, **options):
    """SMR and HEIDI of every probe of `ref.eq` for a list of aligned traits (see `align`).
    Traits are grouped by the SNPs they use; each group shares the probe selection, the top
    cis-eQTL, the HEIDI SNPs and their LD.  Returns one DataFrame per trait with the columns
    of the program's .smr file (p_HEIDI is NaN and nsnp_HEIDI 0 where the program prints NA),
    and the list of groups (trait positions)."""
    opt = dict(DEFAULTS)
    opt.update({k: v for k, v in options.items() if v is not None})
    eq = ref.eq
    if getattr(eq, 'cis_wind', None) is not None and opt['cis_wind'] > eq.cis_wind:
        raise SmrError('the eQTL data were prepared with --cis-wind %d kb; a wider window needs the BESD files' % eq.cis_wind)
    thresh = chi_val(1, opt['peqtl_heidi'])
    # z below which the top SNP of a probe cannot pass --peqtl-smr (with a margin for the tie rule)
    lo, hi = 0.0, 40.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if math.erfc(mid / math.sqrt(2.0)) > opt['peqtl_smr'] else (lo, mid)
    zmin = lo - 1e-3
    groups = {}
    for k, t in enumerate(traits):
        groups.setdefault(t.mask.tobytes(), []).append(k)
    groups = list(groups.values())
    es, ep = eq.esi, eq.epi
    res = [None] * len(traits)
    for members in groups:
        mask = traits[members[0]].mask
        probes = _screen(eq, mask, int(opt['cis_wind']) * 1000, zmin)
        _W.update(ref=ref, opt=opt, traits=[traits[k] for k in members], mask=mask, thresh=thresh)
        if threads > 1 and len(probes) > 4 * threads:
            import multiprocessing as mp
            chunks = np.array_split(probes, min(len(probes), 16 * threads))
            with mp.get_context('fork').Pool(threads) as pool:
                rows = [r for part in pool.map(_probe_chunk, chunks) for r in part]
        else:
            rows = _probe_chunk(probes)
        _W.clear()
        pi = np.array([r[0] for r in rows], dtype=np.int64)
        si = np.array([r[1] for r in rows], dtype=np.int64)
        col = lambda c: np.array([r[c] for r in rows], dtype=np.float64)  # noqa: E731
        for q, k in enumerate(members):
            tq = lambda c: np.array([r[c][q] for r in rows], dtype=np.float64)  # noqa: E731
            res[k] = pd.DataFrame({
                'probeID': ep['probe'].values[pi], 'ProbeChr': ep['chr'].values[pi], 'Gene': ep['gene'].values[pi],
                'Probe_bp': ep['bp'].values[pi], 'topSNP': es['SNP'].values[si], 'topSNP_chr': es['chr'].values[si],
                'topSNP_bp': es['bp'].values[si], 'A1': es['A1'].values[si], 'A2': es['A2'].values[si],
                'Freq': ref.freq[si], 'b_GWAS': tq(5), 'se_GWAS': tq(6), 'p_GWAS': traits[k].p[si],
                'b_eQTL': col(2), 'se_eQTL': col(3), 'p_eQTL': col(4), 'b_SMR': tq(7), 'se_SMR': tq(8), 'p_SMR': tq(9),
                'p_HEIDI': tq(10), 'nsnp_HEIDI': np.array([r[11][q] for r in rows], dtype=np.int64)})
    return res, groups


COLUMNS = ['probeID', 'ProbeChr', 'Gene', 'Probe_bp', 'topSNP', 'topSNP_chr', 'topSNP_bp', 'A1', 'A2', 'Freq', 'b_GWAS',
           'se_GWAS', 'p_GWAS', 'b_eQTL', 'se_eQTL', 'p_eQTL', 'b_SMR', 'se_SMR', 'p_SMR', 'p_HEIDI', 'nsnp_HEIDI']


def format_smr(df, path):
    """Write the table as the program's .smr file: effects with six significant digits
    (C++ stream default), p-values in scientific notation with six decimals, NA for a
    HEIDI test that was not done."""
    g = lambda v: ['%g' % x for x in v]  # noqa: E731
    e = lambda v: ['%e' % x for x in v]  # noqa: E731
    ph, nh = df['p_HEIDI'].values, df['nsnp_HEIDI'].values
    cols = [df['probeID'].values, df['ProbeChr'].values, df['Gene'].values, df['Probe_bp'].values, df['topSNP'].values,
            df['topSNP_chr'].values, df['topSNP_bp'].values, df['A1'].values, df['A2'].values, g(df['Freq'].values),
            g(df['b_GWAS'].values), g(df['se_GWAS'].values), e(df['p_GWAS'].values), g(df['b_eQTL'].values),
            g(df['se_eQTL'].values), e(df['p_eQTL'].values), g(df['b_SMR'].values), g(df['se_SMR'].values),
            e(df['p_SMR'].values), ['%e' % x if x >= 0 else 'NA' for x in ph],
            ['%d' % n if n > 0 else 'NA' for n in nh]]
    with open(path, 'w') as f:
        f.write('\t'.join(COLUMNS) + '\n')
        for row in zip(*cols):
            f.write('\t'.join(map(str, row)) + '\n')
