"""Genetic relationship matrices in memory (GCTA / MPH --make-grm, --make-grm-part, LOCO):
one or several classes of SNPs, optionally leaving each chromosome out, from one pass over the
genotypes, returned as the GRMSet that `falconer.greml` and `falconer.he` fit.

    from falconer import grm, greml
    G = grm.build(bed)                                   # bed: falconer.geno.Bed, (packed, n) or (n, m)
    res = greml.fit(G, y, X)
    G = grm.build(bed, classes=maf_bin, class_names=['rare', 'low', 'common'])  # one GRM per class
    Gc = grm.build(bed, loco=True)                       # {chromosome: GRMSet without it}
    grm.write(G, 'out/snp', fid=fam.FID, iid=fam.IID)    # GCTA .grm.bin/.grm.N.bin/.grm.id (or format='mph')

Model
-----
For the SNPs j of a class (polymorphic among the individuals used), with p_j the frequency of
the counted allele and v_j = 2 p_j (1 - p_j),

    Z[i, j] = (x_ij - 2 p_j) v_j^(alpha / 2),      D = sum_j v_j^(1 + alpha),      K = Z Z' / D

so that the expected diagonal of an outbred individual in Hardy-Weinberg equilibrium is 1 for
any alpha.  alpha = -1 (the default) gives the standardized genotypes of GCTA and MPH and
D = the number of SNPs; alpha = 0 the centred dosages (common SNPs weigh more).  With classes,
each class's GRM is normalized over its own SNPs, so sum_k D_k K_k / sum_k D_k is the GRM of
all of them (the variant-count weighted aggregation of GCTA-LDMS / h2est).  With loco=True the
GRM leaving out chromosome c is (S - S_c) / (D - D_c) from the per-chromosome cross-products
S_c of the same pass, not a second pass.

The returned GRMSet holds, per GRM, the cross-product S = Z Z' (packed lower triangle,
float32) and wt = D, which is how falconer greml stores a GRM (the model's GRM is S / wt, as
read from an MPH .grm.bin); `wt` are thus SNP counts at alpha = -1, and greml reports
enrichments for a partition.

Conventions
-----------
* Counted allele: A1 of the .bim (code 00 = two copies) for a .bed (`falconer.geno.Bed`, or a
  (packed, n) tuple in PLINK's SNP-major 2-bit layout); a dense (n, m) matrix counts what it
  holds (missing: NaN or negative).  Dense values need not be whole numbers.
* Frequencies are in-sample by default: p_j = (sum of the called dosages) / (2 x number of
  calls) over the individuals used, as GCTA, MPH and popstatgensim.  `freq=` gives external
  frequencies of the counted allele instead (h2est's source-level frequencies, a reference
  panel), so GRMs of different subsets of individuals are standardized alike.
* SNPs with v_j = 0 (monomorphic among the individuals used, or under `freq`) carry no
  information and are left out of Z and of D; `n_snps` counts the SNPs used.
* Missing calls (missing='mean', the default): the standardized value is 0, i.e. the call is
  replaced by 2 p_j, and D stays the same for every pair (fixed denominator: popstatgensim,
  h2est, MPH; keeps the aggregation over classes exact).  missing='pairwise' is GCTA's
  convention: K_ik = S_ik / N_ik with N_ik the (weighted) number of SNPs called in both i and
  k (N_ii: called in i), at the cost of one more product over the SNPs that have missing
  calls; then S is stored as S D / N so that S / wt = K, and `pair_counts` holds N (written to
  .grm.N.bin).  Without missing calls both are the same.
* GCTA's default GRM (--make-grm, --make-grm-alg 0) is the alpha = -1, missing='pairwise'
  GRM; MPH's --make_grm is alpha = -1, missing='mean'; popstatgensim's `grm` is alpha = alpha,
  missing='mean' (it has no missing calls).  GCTA's alternative diagonal (--make-grm-alg 1)
  is not implemented.

Computation
-----------
The SNPs of each class (and, with loco, each chromosome) are decoded in blocks straight from
the 2-bit codes into float32 standardized values through a four-entry table per SNP (C
kernel _grm.c, OpenMP over SNPs; dense input: NumPy), and each block's product is formed by
BLAS sgemm in column tiles of the lower triangle and added into the packed accumulator (one
pass per block over the triangle).  Memory: one packed triangle per output GRM (2 n^2 bytes in
float32; with loco, one per class and chromosome plus one per class), one block of SNPs and one
tile of the product (about 128 MB each by default); double=True accumulates in float64
(twice the triangles), for reference.  Rounding: float32 within a block of SNPs, and float32
(default) or float64 across blocks; the result is single precision either way, as GRMs read
from files.

Threads: n_threads limits the kernel's OpenMP team and BLAS (scoped to the call with
falconer.threads.blas_threads; None: all available CPUs for the kernel, BLAS unchanged).
"""
import os
import time

import numpy as np

from . import build as _build
from .threads import available_cpus, blas_threads

__all__ = ['allele_freq', 'build', 'dgrm', 'rdr', 'write', 'project_covariates', 'MISSING', 'DGRM_METHODS']

MISSING = ('mean', 'pairwise')

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_grm.c')
_BLOCK_BYTES = 1 << 27          # decoded float32 SNPs per block: about 128 MB
_TILE_BYTES = 1 << 27           # one tile of the product: about 128 MB

# dosage per 2-bit code (copies of A1): 00 -> 2, 01 -> missing, 10 -> 1, 11 -> 0
_DOSE = np.array([2.0, np.nan, 1.0, 0.0])


def _lib():
    lib = _build.load(_SRC, openmp=True)
    if lib is not None and not getattr(lib, '_fsg_ready', False):
        import ctypes
        p, i64, ci, d = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_double
        lib.fsg_grm_counts.argtypes = [p, i64, p, i64, p, i64, p, ci]
        lib.fsg_grm_counts.restype = None
        lib.fsg_grm_decode.argtypes = [p, i64, p, i64, p, i64, p, p, i64, ci]
        lib.fsg_grm_decode.restype = None
        for f in (lib.fsg_grm_addtile_f, lib.fsg_grm_addtile_d):
            f.argtypes = [p, i64, i64, i64, p, i64, ci]
            f.restype = None
        lib.fsg_grm_rows.argtypes = [p, i64, i64, i64, d, p, ci]
        lib.fsg_grm_rows.restype = None
        lib.fsg_grm_pairwise.argtypes = [p, p, p, i64, d, p, ci]
        lib.fsg_grm_pairwise.restype = i64
        lib._fsg_ready = True
    return lib


def _colstart(j, n):
    return j * n - j * (j - 1) // 2


# --------------------------------------------------------------------------
# genotype sources
# --------------------------------------------------------------------------
class _Geno(object):
    """Genotypes as given: 2-bit packed (Bed, (packed, n)) or a dense (n, m) matrix.
    `counts` and `decode` work on the individuals `rows` (None: all, in order)."""

    def __init__(self, geno, lib):
        self.lib, self.packed, self.dense, self.bim, self.fam = lib, None, None, None, None
        if isinstance(geno, tuple):
            if len(geno) != 2:
                raise ValueError('geno: a tuple must be (packed, n)')
            self.packed, self.n = np.ascontiguousarray(geno[0], dtype=np.uint8), int(geno[1])
        elif hasattr(geno, 'packed') and hasattr(geno, 'n'):          # falconer.geno.Bed
            self.packed, self.n = np.ascontiguousarray(geno.packed, dtype=np.uint8), int(geno.n)
            self.bim, self.fam = getattr(geno, 'bim', None), getattr(geno, 'fam', None)
        else:
            self.dense = np.asarray(geno)
            if self.dense.ndim != 2 or self.dense.dtype.kind not in 'biuf':
                raise ValueError('geno must be an (n, m) numeric dosage matrix, a falconer.geno.Bed, '
                                 'or a (packed, n) tuple')
            self.n, self.m = self.dense.shape
            return
        if self.packed.ndim != 2 or self.packed.shape[1] != (self.n + 3) // 4:
            raise ValueError('packed genotypes must be (m, ceil(n/4)) = (m, %d), got %s'
                             % ((self.n + 3) // 4, self.packed.shape))
        self.m, self.bps = self.packed.shape

    def _dense_block(self, rows, cols):
        X = self.dense[:, cols] if rows is None else self.dense[np.ix_(rows, cols)]
        X = np.asarray(X, dtype=np.float64)
        return X, ~(X >= 0)

    def called(self, rows, cols, nt):
        """(sum of the called dosages, number of calls) of SNPs cols over rows."""
        cols = np.ascontiguousarray(cols, dtype=np.int64)
        n = self.n if rows is None else len(rows)
        if self.packed is not None:
            if self.lib is not None:
                cnt = np.empty((len(cols), 4), dtype=np.int64)
                self.lib.fsg_grm_counts(_build.ptr(self.packed), self.bps, _build.ptr(rows), n,
                                        _build.ptr(cols), len(cols), _build.ptr(cnt), nt)
            else:
                cnt = np.empty((len(cols), 4), dtype=np.int64)
                for a in range(0, len(cols), 1024):
                    c = self._codes(rows, cols[a:a + 1024])
                    for u in range(4):
                        cnt[a:a + 1024, u] = (c == u).sum(axis=1)
            return (2 * cnt[:, 0] + cnt[:, 2]).astype(np.float64), n - cnt[:, 1]
        s, nobs = np.empty(len(cols)), np.empty(len(cols), dtype=np.int64)
        w = max(1, _BLOCK_BYTES // (8 * max(n, 1)))
        for a in range(0, len(cols), w):
            X, miss = self._dense_block(rows, cols[a:a + w])
            s[a:a + w] = np.where(miss, 0.0, X).sum(axis=0)
            nobs[a:a + w] = n - miss.sum(axis=0)
        return s, nobs

    def _codes(self, rows, cols):
        """(len(cols), n) 2-bit codes (NumPy path)."""
        b = self.packed[cols]
        c = np.empty((len(cols), 4 * self.bps), dtype=np.uint8)
        for u in range(4):
            c[:, u::4] = (b >> (2 * u)) & 3
        c = c[:, :self.n]
        return c if rows is None else c[:, rows]

    def decode(self, rows, cols, lut, out, nt):
        """out[k, :] = lut[k, code of each individual at SNP cols[k]] (float32, (p, n)); for
        dense input lut[k] = (centre, scale, value if missing) applied to the dosages."""
        cols = np.ascontiguousarray(cols, dtype=np.int64)
        n = out.shape[1]
        if self.packed is not None:
            lut = np.ascontiguousarray(lut, dtype=np.float32)
            if self.lib is not None:
                self.lib.fsg_grm_decode(_build.ptr(self.packed), self.bps, _build.ptr(rows), n,
                                        _build.ptr(cols), len(cols), _build.ptr(lut),
                                        _build.ptr(out), out.strides[0] // 4, nt)
            else:
                c = self._codes(rows, cols)
                out[...] = np.take_along_axis(lut, c.astype(np.int64), axis=1)
            return out
        X, miss = self._dense_block(rows, cols)
        Z = (X - lut[:, 0]) * lut[:, 1]
        Z[miss] = np.broadcast_to(lut[:, 2], miss.shape)[miss]
        out[...] = Z.T
        return out


def _rows(rows, n):
    if rows is None:
        return None
    r = np.asarray(rows)
    if r.dtype == bool:
        if r.shape != (n,):
            raise ValueError('rows: a boolean mask needs one entry per individual (%d)' % n)
        r = np.flatnonzero(r)
    r = np.ascontiguousarray(r, dtype=np.int64).reshape(-1)
    if r.size and (r.min() < 0 or r.max() >= n):
        raise ValueError('rows: indices out of bounds')
    if np.unique(r).size != r.size:
        raise ValueError('a GRM needs distinct individuals (rows repeats one)')
    if r.size == n and np.array_equal(r, np.arange(n)):
        return None
    return r


def allele_freq(geno, rows=None, n_threads=1):
    """(freq, n_obs): frequency of the counted allele among the called genotypes of the
    individuals `rows` (None: all; indices or a boolean mask), and the number of calls, per
    SNP (NaN where nothing is called).  geno as in `build`."""
    lib = _lib()
    src = _Geno(geno, lib)
    rows = _rows(rows, src.n)
    nt = int(n_threads) if n_threads else available_cpus()
    s, nobs = src.called(rows, np.arange(src.m), nt)
    with np.errstate(divide='ignore', invalid='ignore'):
        return s / (2.0 * nobs), nobs


# --------------------------------------------------------------------------
# classes of SNPs
# --------------------------------------------------------------------------
def _classes(classes, class_names, m):
    """(codes (m,) int64, -1 = not used; labels)."""
    if classes is None:
        return np.zeros(m, dtype=np.int64), None
    if isinstance(classes, dict):
        names = list(classes.keys())
        masks = [np.asarray(v, dtype=bool).reshape(-1) for v in classes.values()]
        if any(mk.shape != (m,) for mk in masks):
            raise ValueError('classes: each mask needs one entry per SNP (%d)' % m)
        A = np.column_stack(masks) if masks else np.zeros((m, 0), dtype=bool)
        if (A.sum(axis=1) > 1).any():
            raise ValueError('classes overlap: a SNP may be in at most one class')
        return np.where(A.any(axis=1), A.argmax(axis=1), -1).astype(np.int64), [str(x) for x in names]
    a = np.asarray(classes)
    if a.shape != (m,):
        raise ValueError('classes must have one entry per SNP (%d), got shape %s' % (m, a.shape))
    if a.dtype == bool:
        return np.where(a, 0, -1).astype(np.int64), None
    if a.dtype.kind in 'iu':
        miss = a < 0
    elif a.dtype.kind == 'f':
        miss = ~np.isfinite(a) | (a < 0)
    else:
        a = a.astype(object)
        miss = np.array([x is None or (isinstance(x, float) and np.isnan(x)) or str(x) == '' for x in a])
        a = np.where(miss, '', a.astype(str))
    vals = a[~miss]
    uniq = list(np.unique(vals)) if vals.size else []
    if class_names is not None:
        names = [str(x) for x in class_names]
        if sorted(names) != sorted(str(u) for u in uniq):
            raise ValueError('class_names must list exactly the classes present: %s'
                             % [str(u) for u in uniq])
        uniq = [next(u for u in uniq if str(u) == nm) for nm in names]
    codes = np.full(m, -1, dtype=np.int64)
    for k, u in enumerate(uniq):
        codes[~miss & (a == u)] = k
    return codes, [str(u) for u in uniq]


# --------------------------------------------------------------------------
# accumulation
# --------------------------------------------------------------------------
class _Product(object):
    """S += Z' Z for blocks Z (p, n) float32, into packed lower triangles."""

    def __init__(self, n, lib, nt):
        self.n, self.lib, self.nt = n, lib, nt
        self.T = int(min(n, max(64, _TILE_BYTES // (4 * max(n, 1)))))
        self.buf = np.empty(self.T * n, dtype=np.float32)
        self.buf2 = self.buf3 = None

    def _scatter(self, acc, t, j0, j1):
        """acc += the lower-triangle part of the tile t (columns j0:j1 of the full product)."""
        n = self.n
        if self.lib is not None:
            add = self.lib.fsg_grm_addtile_f if acc.dtype == np.float32 else self.lib.fsg_grm_addtile_d
            add(_build.ptr(acc), n, j0, j1 - j0, _build.ptr(t), n - j0, self.nt)
        else:
            for c in range(j1 - j0):
                j = j0 + c
                o = _colstart(j, n)
                acc[o:o + n - j] += t[c, c:]

    def add(self, acc, Z, Z2=None):
        """acc += lower(Z' Z), or with Z2 lower(Z' Z2 + Z2' Z) (the symmetric cross term)."""
        n, T = self.n, self.T
        for j0 in range(0, n, T):
            j1 = min(n, j0 + T)
            t = self.buf[:(j1 - j0) * (n - j0)].reshape(j1 - j0, n - j0)
            np.matmul(Z[:, j0:j1].T, Z[:, j0:] if Z2 is None else Z2[:, j0:], out=t)
            if Z2 is not None:
                t += Z2[:, j0:j1].T @ Z[:, j0:]
            self._scatter(acc, t, j0, j1)

    def add_rdr(self, acc_o, acc_p, acc_op, Zo, Zp, Zs=None):
        """acc_o += lower(Zo' Zo), acc_p += lower(Zp' Zp), acc_op += lower(Zo' Zp + Zp' Zo).

        With Zs = Zo + Zp given (a (p, n) float32 block) the cross term is the identity
        (Zo + Zp)'(Zo + Zp) - Zo' Zo - Zp' Zp, reusing the two products just computed: 3 tile
        products in place of 4, at about 2e-6 of the matrix scale of single-precision
        rounding.  Without Zs the two general products are used."""
        n, T = self.n, self.T
        if self.buf2 is None:
            self.buf2 = np.empty(self.T * n, dtype=np.float32)
            self.buf3 = np.empty(self.T * n, dtype=np.float32)
        for j0 in range(0, n, T):
            j1 = min(n, j0 + T)
            shp = (j1 - j0, n - j0)
            sz = shp[0] * shp[1]
            to = self.buf[:sz].reshape(shp)
            tp = self.buf2[:sz].reshape(shp)
            tx = self.buf3[:sz].reshape(shp)
            np.matmul(Zo[:, j0:j1].T, Zo[:, j0:], out=to)
            np.matmul(Zp[:, j0:j1].T, Zp[:, j0:], out=tp)
            if Zs is None:
                np.matmul(Zo[:, j0:j1].T, Zp[:, j0:], out=tx)
                tx += Zp[:, j0:j1].T @ Zo[:, j0:]
            else:
                np.matmul(Zs[:, j0:j1].T, Zs[:, j0:], out=tx)
                tx -= to
                tx -= tp
            self._scatter(acc_o, to, j0, j1)
            self._scatter(acc_p, tp, j0, j1)
            self._scatter(acc_op, tx, j0, j1)


def _pairwise(G, M, r, D, lib, nt):
    """G <- G D / N, M <- N (GCTA's per-pair SNP counts)."""
    n = len(r)
    if lib is not None:
        bad = lib.fsg_grm_pairwise(_build.ptr(G), _build.ptr(M), _build.ptr(r), n, float(D),
                                   _build.ptr(M), nt)
    else:
        bad = 0
        for j in range(n):
            o = _colstart(j, n)
            N = D - r[j:] - r[j] + M[o:o + n - j].astype(np.float64)
            N[0] = D - r[j]
            ok = N > 0.5e-6 * D
            bad += int((~ok).sum())
            g = G[o:o + n - j].astype(np.float64)
            G[o:o + n - j] = np.where(ok, g * D / np.where(ok, N, 1.0), 0.0)
            M[o:o + n - j] = N
    if bad:
        raise ValueError('%d pair(s) of individuals have no SNP called in both' % bad)


def build(geno, *, classes=None, class_names=None, loco=False, chrom=None, alpha=-1.0,
          freq=None, rows=None, missing='mean', double=False, block_snps=None, ids=None,
          names=None, log=None, n_threads=1):
    """Genetic relationship matrices (see the module docstring for the model and conventions).

    geno      genotypes of n individuals at m SNPs: an (n, m) dosage matrix (missing NaN or
              negative), a falconer.geno.Bed, or a tuple (packed, n) with packed the
              (m, ceil(n/4)) uint8 SNP-major 2-bit matrix (a .bed body)
    classes   None (one GRM of all SNPs); an (m,) boolean mask (one GRM of the SNPs marked);
              an (m,) array of class labels (integers with -1 = none, or strings with '' /
              None = none): one GRM per class; or a dict {name: (m,) boolean mask} of
              disjoint classes.  SNPs in no class are not used.
    class_names  the labels of an (m,) label array in the order wanted (default: sorted)
    loco      also leave each chromosome out: returns {chromosome: GRMSet of the classes
              over the SNPs of all other chromosomes}, from one pass
    chrom     (m,) chromosome labels (default: the .bim CHR of a Bed; needed for loco with
              other inputs); order of first appearance is the order of the result
    alpha     frequency weighting (-1: standardized genotypes, GCTA / MPH)
    freq      (m,) frequencies of the counted allele to standardize with (default: in-sample)
    rows      individuals to use, in the order of the GRM (indices or a boolean mask;
              default all)
    missing   'mean' (fixed denominator) or 'pairwise' (GCTA's per-pair SNP counts)
    double    accumulate across blocks in float64 (twice the memory; the result is float32)
    block_snps  SNPs decoded at a time (default: about 128 MB of float32)
    ids       names of the individuals (default: the .fam IID of a Bed, else '0', '1', ...),
              for the rows used
    names     names of the GRMs (default: the class labels, or ['grm'] for one GRM)
    log       callable for the progress lines (also kept in the result's `messages`)
    n_threads threads of the kernel and BLAS

    Returns a falconer.greml.GRMSet (single precision; G[k] = Z_k Z_k' packed, wt[k] = D_k),
    or with loco=True a dict {chromosome: GRMSet}.  Extra attributes on each GRMSet:
    n_snps (K,) SNPs used per GRM, alpha, missing, freq (m,) the frequencies used,
    individuals (the rows of geno, in order), messages, timing, pair_counts (missing=
    'pairwise' only: per GRM, the packed per-pair SNP counts N, else None)."""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    if missing not in MISSING:
        raise ValueError('missing must be one of %s, got %r' % (MISSING, missing))
    alpha = float(alpha)
    lib = _lib()
    src = _Geno(geno, lib)
    n_all, m = src.n, src.m
    rows = _rows(rows, n_all)
    n = n_all if rows is None else len(rows)
    if n < 1:
        raise ValueError('no individuals')
    nt = int(n_threads) if n_threads else available_cpus()
    codes, labels = _classes(classes, class_names, m)

    t0 = time.time()
    if freq is None:
        use = np.flatnonzero(codes >= 0)
        s, nobs = src.called(rows, use, nt)
        p = np.full(m, np.nan)
        with np.errstate(divide='ignore', invalid='ignore'):
            p[use] = s / (2.0 * nobs)
        anymiss = np.zeros(m, dtype=bool)
        anymiss[use] = nobs < n
    else:
        p = np.asarray(freq, dtype=np.float64).reshape(-1)
        if p.shape != (m,):
            raise ValueError('freq must have one entry per SNP (%d)' % m)
        anymiss = None
    v = 2.0 * p * (1.0 - p)
    poly = np.isfinite(v) & (v > 0)
    n_mono = int(((codes >= 0) & ~poly).sum())
    codes = np.where(poly, codes, -1)
    if n_mono:
        say('%d SNP(s) monomorphic%s left out' % (n_mono, '' if freq is None else ' under freq'))
    K = int(codes.max()) + 1 if (codes >= 0).any() else 0
    if labels is None:
        labels = ['grm'] * max(K, 1)
    if names is not None:
        names = [str(x) for x in names]
        if len(names) != len(labels):
            raise ValueError('names must name each of the %d GRM(s)' % len(labels))
    else:
        names = list(labels)
    counts = np.bincount(codes[codes >= 0], minlength=len(labels))
    empty = [labels[k] for k in range(len(labels)) if counts[k] == 0]
    if empty:
        raise ValueError('no polymorphic SNP in class(es) %s' % empty)
    K = len(labels)

    if loco:
        if chrom is None:
            if src.bim is None:
                raise ValueError('loco=True needs chrom= (chromosome labels of the SNPs)')
            chrom = src.bim['CHR'].to_numpy()
        chrom = np.asarray(chrom).astype(str).reshape(-1)
        if chrom.shape != (m,):
            raise ValueError('chrom must have one label per SNP (%d)' % m)
        used = codes >= 0
        order = list(dict.fromkeys(chrom[used].tolist()))
        if len(order) < 2:
            raise ValueError('loco=True needs SNPs on at least two chromosomes')
        cidx = {c: i for i, c in enumerate(order)}
        ccode = np.full(m, -1, dtype=np.int64)
        ccode[used] = [cidx[c] for c in chrom[used]]
        C = len(order)
    else:
        order, C = [None], 1
        ccode = np.where(codes >= 0, 0, -1)

    # per-SNP standardization: z = (x - 2p) v^(alpha/2), D = sum v^(1 + alpha)
    sc = np.zeros(m)
    wd = np.zeros(m)
    sc[poly] = v[poly] ** (alpha / 2.0)
    wd[poly] = v[poly] ** (1.0 + alpha)
    if src.packed is not None:
        lut = np.zeros((m, 4))
        for u, x in ((0, 2.0), (2, 1.0), (3, 0.0)):
            lut[:, u] = (x - 2.0 * p) * sc
        lut[~poly] = 0.0
        mlut = np.zeros((m, 4))
        mlut[:, 1] = np.sqrt(wd)
    else:
        lut = np.column_stack([np.where(poly, 2.0 * p, 0.0), sc, np.zeros(m)])
        mlut = np.column_stack([np.zeros(m), np.zeros(m), np.sqrt(wd)])    # 1 x sqrt(weight) if missing
    pairwise = missing == 'pairwise'
    if pairwise and anymiss is None:
        use = np.flatnonzero(codes >= 0)
        anymiss = np.zeros(m, dtype=bool)
        anymiss[use] = src.called(rows, use, nt)[1] < n
    if pairwise and not anymiss[codes >= 0].any():
        say("no missing calls: missing='pairwise' is the same as 'mean'")
        pairwise = False
    timing = dict(frequencies=time.time() - t0)

    # groups of SNPs: (class, chromosome); one accumulator each
    groups = [(k, c) for k in range(K) for c in range(C)]
    snps = {g: np.flatnonzero((codes == g[0]) & (ccode == g[1])) for g in groups}
    D = {g: float(wd[snps[g]].sum()) for g in groups}
    Mn = {g: len(snps[g]) for g in groups}
    if loco:
        for k in range(K):
            Dk = sum(D[(k, c)] for c in range(C))
            for c in range(C):
                if Dk - D[(k, c)] <= 0:
                    raise ValueError('class %s has no SNP outside chromosome %s' % (labels[k], order[c]))
    acc_t = np.float64 if double else np.float32
    npk = n * (n + 1) // 2
    n_mat = len(groups) + (K if loco else 0)
    gb = npk * np.dtype(acc_t).itemsize * n_mat * (2 if pairwise else 1) / 1e9
    say('GRM%s: %d individuals, %d SNPs in %d class(es)%s, alpha = %g, missing = %s; %.2f GB of triangles'
        % ('s' if K * C > 1 else '', n, int((codes >= 0).sum()), K,
           ', leaving out each of %d chromosomes' % C if loco else '', alpha,
           'pairwise' if pairwise else 'mean', gb))
    acc = {g: np.zeros(npk, dtype=acc_t) for g in groups}
    macc = {g: np.zeros(npk, dtype=np.float32) for g in groups} if pairwise else None
    rsum = {g: np.zeros(n) for g in groups} if pairwise else None

    w = int(block_snps) if block_snps else int(min(8192, max(64, _BLOCK_BYTES // (4 * n))))
    w = max(1, w)
    Zbuf = np.empty((w, n), dtype=np.float32)
    prod = _Product(n, lib, nt)
    t_dec = t_mul = 0.0
    with blas_threads(n_threads):
        for g in groups:
            idx = snps[g]
            for a in range(0, len(idx), w):
                cols = idx[a:a + w]
                ta = time.time()
                Z = src.decode(rows, cols, lut[cols], Zbuf[:len(cols)], nt)
                tb = time.time()
                prod.add(acc[g], Z)
                tc = time.time()
                t_dec += tb - ta
                t_mul += tc - tb
                if pairwise:
                    mc = cols[anymiss[cols]]
                    if len(mc):
                        ta = time.time()
                        Mz = src.decode(rows, mc, mlut[mc], Zbuf[:len(mc)], nt)
                        rsum[g] += Mz.T.astype(np.float64) @ np.sqrt(wd[mc])
                        tb = time.time()
                        prod.add(macc[g], Mz)
                        t_dec += tb - ta
                        t_mul += time.time() - tb
        del Zbuf, prod
        timing.update(decode=t_dec, product=t_mul)

        tf = time.time()
        sets = {}
        for c in (range(C) if loco else [None]):
            sets[c] = []
        if loco:
            for k in range(K):
                tot = acc[(k, 0)].copy()
                for c in range(1, C):
                    tot += acc[(k, c)]
                if pairwise:
                    mtot = macc[(k, 0)].copy()
                    rtot = rsum[(k, 0)].copy()
                    for c in range(1, C):
                        mtot += macc[(k, c)]
                        rtot += rsum[(k, c)]
                Dk = sum(D[(k, c)] for c in range(C))
                Mk = sum(Mn[(k, c)] for c in range(C))
                for c in range(C):
                    g = (k, c)
                    np.subtract(tot, acc[g], out=acc[g])
                    D[g], Mn[g] = Dk - D[g], Mk - Mn[g]
                    if pairwise:
                        np.subtract(mtot, macc[g], out=macc[g])
                        rsum[g] = rtot - rsum[g]
                    sets[c].append(g)
                del tot
                if pairwise:
                    del mtot
        else:
            sets[None] = [(k, 0) for k in range(K)]
        out = {}
        GRMSet = _grmset_class()
        ids = _default_ids(ids, src, rows, n)
        for c, gs in sets.items():
            mats, pc = [], []
            for g in gs:
                G = acc.pop(g)
                if G.dtype != np.float32:
                    G = G.astype(np.float32)
                if pairwise:
                    _pairwise(G, macc[g], rsum[g], D[g], lib, nt)
                    pc.append(macc.pop(g))
                mats.append(G)
            S = GRMSet.from_arrays(mats, wt=[D[g] for g in gs], names=names, n_threads=nt, ids=ids)
            S.n_snps = np.array([Mn[g] for g in gs], dtype=np.int64)
            S.alpha, S.missing, S.freq = alpha, 'pairwise' if pairwise else 'mean', p
            S.individuals = np.arange(n_all) if rows is None else rows
            S.pair_counts = pc if pairwise else None
            S.messages = msgs
            out[order[c] if loco else None] = S
        timing['finish'] = time.time() - tf
    timing['total'] = time.time() - t_start
    say('done in %.1f s (decode %.1f s, product %.1f s)' % (timing['total'], t_dec, t_mul))
    for S in out.values():
        S.timing = timing
    return out if loco else out[None]


def _grmset_class():
    from ._tools import import_tool
    return import_tool('fastgreml', 'grm').GRMSet


# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------
def _atomic(path):
    return '%s.tmp.%d' % (path, os.getpid())


def write(grms, prefix, *, format='gcta', fid=None, iid=None, n_threads=1):
    """Write the GRMs of a GRMSet to files falconer greml (and GCTA / MPH) read.

    prefix    one GRM: <prefix>.grm.*; several: <prefix>.<name>.grm.* per GRM
    format    'gcta': .grm.bin (float32 lower triangle row by row, the GRM S / wt),
              .grm.N.bin (float32, the number of SNPs per pair: n_snps, or the pair counts
              of missing='pairwise', weighted when alpha != -1), .grm.id (FID IID); 'mph': .grm.bin (int32 n, float32 wt,
              then S packed column by column) and .grm.iid (one ID per line), which keeps
              the SNP counts that greml uses for enrichments
    fid, iid  identifiers of the individuals (default: the GRMSet's ids, FID = IID)
    Returns the list of prefixes written.  Each file is written under a temporary name and
    renamed when complete."""
    if format not in ('gcta', 'mph'):
        raise ValueError("format must be 'gcta' or 'mph'")
    n = grms.n
    iid = [str(x) for x in (grms.ids if iid is None else iid)]
    fid = list(iid) if fid is None else [str(x) for x in fid]
    if len(iid) != n or len(fid) != n:
        raise ValueError('fid and iid need one entry per individual (%d)' % n)
    if any(any(ch.isspace() for ch in s) or not s for s in iid + fid):
        raise ValueError('identifiers may not be empty or contain white space')
    lib = _lib()
    nt = int(n_threads) if n_threads else available_cpus()
    pc = getattr(grms, 'pair_counts', None)
    nsnp = getattr(grms, 'n_snps', None)
    d = os.path.dirname(os.path.abspath(prefix))
    os.makedirs(d, exist_ok=True)
    done = []
    for k in range(grms.K):
        pfx = prefix if grms.K == 1 else '%s.%s' % (prefix, grms.names[k])
        G, wt = grms.G[k], float(grms.wt[k])
        count = wt if nsnp is None else float(nsnp[k])
        if format == 'mph':
            tmp = _atomic(pfx + '.grm.bin')
            with open(tmp, 'wb') as f:
                np.array([n], dtype=np.int32).tofile(f)
                np.array([wt], dtype=np.float32).tofile(f)
                G.tofile(f)
            os.replace(tmp, pfx + '.grm.bin')
            tmp = _atomic(pfx + '.grm.iid')
            with open(tmp, 'w') as f:
                f.writelines(s + '\n' for s in iid)
            os.replace(tmp, pfx + '.grm.iid')
        else:
            for ext, src, scale in (('.grm.bin', G, 1.0 / wt),
                                    ('.grm.N.bin', None if pc is None else pc[k], 1.0)):
                tmp = _atomic(pfx + ext)
                with open(tmp, 'wb') as f:
                    if src is None:                     # the same count for every pair
                        step = 1 << 24
                        tot = n * (n + 1) // 2
                        for a in range(0, tot, step):
                            np.full(min(step, tot - a), count, dtype=np.float32).tofile(f)
                    else:
                        _write_rows(f, src, n, scale, lib, nt)
                os.replace(tmp, pfx + ext)
            tmp = _atomic(pfx + '.grm.id')
            with open(tmp, 'w') as f:
                f.writelines('%s\t%s\n' % (a, b) for a, b in zip(fid, iid))
            os.replace(tmp, pfx + '.grm.id')
        done.append(pfx)
    return done


def _write_rows(f, G, n, scale, lib, nt):
    """Packed columns -> GCTA's row-by-row lower triangle, in chunks of about 64 MB."""
    i0 = 0
    while i0 < n:
        i1 = i0 + 1
        while i1 < n and (i1 * (i1 + 1) - i0 * (i0 + 1)) // 2 < (1 << 24):
            i1 += 1
        cnt = (i1 * (i1 + 1) - i0 * (i0 + 1)) // 2
        out = np.empty(cnt, dtype=np.float32)
        if lib is not None:
            lib.fsg_grm_rows(_build.ptr(G), n, i0, i1, float(scale), _build.ptr(out), nt)
        else:
            o = 0
            for i in range(i0, i1):
                j = np.arange(i + 1)
                out[o:o + i + 1] = G[j * n - j * (j - 1) // 2 + i - j] * scale
                o += i + 1
        out.tofile(f)
        i0 = i1


# --------------------------------------------------------------------------
# relatedness disequilibrium regression: R_oo, R_pp, R_op
# --------------------------------------------------------------------------
def _std_lut(src, centre, scale):
    """Decoding table of standardized values (x - centre) * scale, 0 where missing: four
    codes per SNP for packed genotypes, (centre, scale, 0) for dense ones."""
    if src.packed is not None:
        lut = np.zeros((len(centre), 4))
        for u, x in ((0, 2.0), (2, 1.0), (3, 0.0)):
            lut[:, u] = (x - centre) * scale
        return lut
    return np.column_stack([centre, scale, np.zeros(len(centre))])


def _is_index(v):
    return (v is not None and not isinstance(v, tuple) and not hasattr(v, 'packed')
            and np.ndim(v) == 1 and np.asarray(v).dtype.kind in 'iu')


class _TargetSum(object):
    """Parental sums stored once per target (a column shared by full sibs), expanded to
    offspring rows block by block: the `parental_sum=(values_mt, target_of)` form of `rdr`.

    values_mt  (m, t) SNP-major target values on the 0-4 scale, NaN = not imputed: a float
               array (a memmap allowed), a uint16 fixed-point array (value * 65534 / 4,
               65535 = not imputed; fam_impute's compact storage), or an object with `shape`
               and `block(cols)` that returns the (len(cols), t) float32 block
    target_of  (n,) column of each row of geno, -1 for a row with no target
    Same interface as the dense `_Geno` (`called`, `decode`); `packed` is None."""
    packed = None
    _U16_SCALE = 65534.0 / 4.0
    _U16_MISSING = 65535

    def __init__(self, values_mt, target_of):
        self.v = values_mt
        self.tof = np.asarray(target_of)
        if self.tof.ndim != 1 or self.tof.dtype.kind not in 'iu':
            raise ValueError('parental_sum: target_of must be an (n,) integer array')
        self.tof = self.tof.astype(np.int64, copy=False)
        shape = getattr(values_mt, 'shape', None)
        if shape is None or len(shape) != 2:
            raise ValueError('parental_sum: values_mt must be an (m, t) array')
        self.n, self.m, self.t = len(self.tof), int(shape[0]), int(shape[1])
        if self.tof.size and self.tof.max() >= self.t:
            raise ValueError('parental_sum: target_of has a column beyond the %d target(s)' % self.t)
        if not hasattr(values_mt, 'block') and np.asarray(values_mt[:0]).dtype.kind not in 'fu':
            raise ValueError('parental_sum: values_mt must be float or uint16 fixed point')

    def _block(self, cols, targets=None):
        """float32 (len(cols), len(targets)) values (all targets when None), NaN = missing."""
        cols = np.asarray(cols)
        if hasattr(self.v, 'block'):
            b = self.v.block(cols)
        else:
            if cols.size and np.array_equal(cols, np.arange(cols[0], cols[0] + cols.size)):
                b = self.v[cols[0]:cols[0] + cols.size]
            else:
                b = self.v[cols]
            b = np.asarray(b)
            if b.dtype == np.uint16:
                f = b.astype(np.float32) / np.float32(self._U16_SCALE)
                f[b == self._U16_MISSING] = np.nan
                b = f
        return b if targets is None else b[:, targets]

    def _tcol(self, rows):
        tc = self.tof if rows is None else self.tof[rows]
        if tc.size and tc.min() < 0:
            raise ValueError('parental_sum: an offspring used has no target (target_of < 0)')
        return tc

    def called(self, rows, cols, nt):
        """(sum of the called dosages, number of calls) of SNPs cols over rows, each target
        counted once per offspring row that uses it."""
        tc = self._tcol(rows)
        use, inv = np.unique(tc, return_inverse=True)
        w = np.bincount(inv, minlength=len(use)).astype(np.float64)
        cols = np.asarray(cols, dtype=np.int64)
        s, nobs = np.empty(len(cols)), np.empty(len(cols), dtype=np.int64)
        step = max(1, _BLOCK_BYTES // (8 * max(len(use), 1)))
        for a in range(0, len(cols), step):
            X = np.asarray(self._block(cols[a:a + step], use), dtype=np.float64)
            ok = X >= 0
            s[a:a + step] = np.where(ok, X, 0.0) @ w
            nobs[a:a + step] = np.rint(ok @ w).astype(np.int64)
        return s, nobs

    def decode(self, rows, cols, lut, out, nt):
        """out[k, :] = (value - lut[k, 0]) * lut[k, 1] of each offspring row at SNP cols[k]
        (lut[k, 2] where missing), float32 (p, n)."""
        tc = self._tcol(rows)
        dt = out.dtype
        X = np.asarray(self._block(np.asarray(cols, dtype=np.int64), tc), dtype=dt)
        miss = ~(X >= 0)
        lut_d = np.asarray(lut, dtype=dt)
        np.subtract(X, lut_d[:, 0:1], out=out)
        out *= lut_d[:, 1:2]
        if miss.any():
            out[miss] = np.broadcast_to(lut_d[:, 2:3], miss.shape)[miss]
        return out


def _parent_sources(mother, father, parental_sum, n, m, lib):
    """('index', mo, fa) | ('pair', msrc, fsrc) | ('sum', psrc) | ('target', tsrc)."""
    if parental_sum is not None:
        if mother is not None or father is not None:
            raise ValueError('give mother and father, or parental_sum, not both')
        if (isinstance(parental_sum, tuple) and len(parental_sum) == 2
                and np.ndim(parental_sum[1]) == 1):          # (values_mt, target_of)
            s = _TargetSum(*parental_sum)
            if (s.n, s.m) != (n, m):
                raise ValueError('parental_sum=(values_mt, target_of): target_of must have one '
                                 'entry per row of geno (%d) and values_mt one row per SNP (%d); '
                                 'got %d and %d' % (n, m, s.n, s.m))
            return ('target', s)
        s = _Geno(parental_sum, lib)
        if s.packed is not None:
            raise ValueError('parental_sum must be a dense (n, m) matrix of summed dosages (0-4)')
        if (s.n, s.m) != (n, m):
            raise ValueError('parental_sum must have the shape of geno (%d, %d), got (%d, %d)'
                             % (n, m, s.n, s.m))
        return ('sum', s)
    if mother is None or father is None:
        raise ValueError('RDR needs mother= and father=, or parental_sum=')
    idx = [_is_index(v) for v in (mother, father)]
    if idx[0] != idx[1]:
        raise ValueError('mother and father must both be row indices, or both genotypes')
    if idx[0]:
        out = []
        for v, nm in ((mother, 'mother'), (father, 'father')):
            v = np.asarray(v, dtype=np.int64)
            if v.shape != (n,):
                raise ValueError('%s must have one index per individual (%d)' % (nm, n))
            if v.max(initial=-1) >= n:
                raise ValueError('%s indices out of bounds' % nm)
            out.append(v)
        return ('index', out[0], out[1])
    out = []
    for v, nm in ((mother, 'mother'), (father, 'father')):
        s = _Geno(v, lib)
        if (s.n, s.m) != (n, m):
            raise ValueError('%s genotypes must have the shape of geno (%d individuals, %d SNPs), '
                             'got (%d, %d)' % (nm, n, m, s.n, s.m))
        out.append(s)
    return ('pair', out[0], out[1])


def rdr(geno, mother=None, father=None, *, parental_sum=None, rows=None, freq=None,
        names=('o', 'p', 'op'), double=False, block_snps=None, ids=None, log=None, n_threads=1,
        cross_exact=False):
    """The three relationship matrices of relatedness disequilibrium regression (RDR; Young et
    al. 2018), from one pass over the genotypes.

    For offspring genotypes x_o and parental genotype sums g = x_mother + x_father, with
    frequencies p_o (offspring) and p_par (parents: the called parental dosages / (2 x the
    number of parental calls), i.e. mean(g) / 4 without missing calls),

        Z_o = (x_o - 2 p_o) / sqrt(2 p_o (1 - p_o)),   Z_p = (g - 4 p_par) / sqrt(2 p_par (1 - p_par))

    over the M SNPs polymorphic in both, and

        R_oo = Z_o Z_o' / M,   R_pp = Z_p Z_p' / (2 M),   R_op = (Z_o Z_p' + Z_p Z_o') / (2 M)

    (popstatgensim's `rdr_grms`).  Each has unit expected diagonal under Hardy-Weinberg and
    random mating; R_op is indefinite, which falconer.greml and falconer.he fit.  In
    y = g_o + g_par + e the variance components are Var(g_o), Var(g_par), 2 Cov(g_o, g_par).

    geno      offspring genotypes, as in `build` (dense (n, m) dosages, a Bed, (packed, n))
    mother, father
              either (n,) integer row indices into geno (-1 = unknown; the offspring are
              the rows with both parents known), or genotypes of n rows and the m SNPs of
              geno whose row i is the parent of row i (as `falconer.gwas.assoc`): packed or
              dense, and dense may hold non-integer (e.g. imputed) dosages on the 0-2 scale
              of one genotype, NaN = missing.  The two need not be of the same kind (one
              observed and packed, one imputed).
    parental_sum
              instead of mother and father: an (n, m) dense matrix of g = x_mother + x_father
              on the 0-4 scale (non-integer allowed, e.g. fam_impute's / snipar's imputed
              parental sums; NaN = missing), aligned with geno's rows; standardized as above,
              (g - 4 p_par) / sqrt(2 p_par (1 - p_par)), exactly as popstatgensim's
              rdr_grms standardizes mother + father.  Alternatively a pair
              (values_mt, target_of) that stores each target once: values_mt is the (m, t)
              SNP-major array of target sums (float32 with NaN missing, a memmap allowed; or
              uint16 fixed point, value * 65534 / 4 with 65535 missing; or an object with
              `shape` and `block(cols)` returning the (len(cols), t) float32 block), and
              target_of the (n,) target column of each row of geno (-1: none; every offspring
              used needs one).  Full sibs sharing a target are expanded block by block, never
              held duplicated; the result equals the dense form of the expanded matrix.
              `FamImputeResult.rdr_args()` and `falconer.fam_impute.rdr_inputs` build it
    rows      offspring to use (indices or a boolean mask; default all, or with parent
              indices all with both parents known)
    freq      (m,) external frequencies of the counted allele, used for both p_o and p_par
              (default: in-sample, as above)
    names     names of the three GRMs (default popstatgensim's labels 'o', 'p', 'op')
    double, block_snps, ids, log, n_threads   as in `build`
    cross_exact
              False (default): R_op from the identity (Z_o + Z_p)'(Z_o + Z_p) - Z_o'Z_o -
              Z_p'Z_p, reusing the two symmetric products (about 25% less product work); it
              differs from the general products by about 2e-6 of the matrix scale (single-
              precision rounding amplified by the subtraction).  True: the general products (the
              two general products per block of SNPs; slower).

    The matrices depend on the parents only through g: a parent whose genotype is missing
    counts as 2 p_par (so g = 2 p_par + the other parent's dosage; both missing: Z_p = 0),
    and an imputed pair given as mother = father = the expected mean parent (what snipar
    returns when neither parent is observed) gives the right sum.  Missing offspring calls
    count as 2 p_o (Z_o = 0).  Only the mean-imputation convention is offered.

    Returns a GRMSet of three GRMs (G = Z_o Z_o', Z_p Z_p' / 2, (Z_o Z_p' + Z_p Z_o') / 2,
    each with wt = M) and the attributes of `build` (individuals: the offspring rows of geno;
    freq: p_o) plus freq_parents (p_par)."""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    lib = _lib()
    src = _Geno(geno, lib)
    n_all, m = src.n, src.m
    par = _parent_sources(mother, father, parental_sum, n_all, m, lib)
    nt = int(n_threads) if n_threads else available_cpus()
    if par[0] == 'index':
        mo, fa = par[1], par[2]
        cand = np.arange(n_all) if rows is None else _rows(rows, n_all)
        if cand is None:
            cand = np.arange(n_all)
        keep = cand[(mo[cand] >= 0) & (fa[cand] >= 0)]
        if len(keep) < len(cand):
            say('%d of %d individuals have both parents known: the offspring used'
                % (len(keep), len(cand)))
        orows = _rows(keep, n_all)
        if orows is None:
            keep = np.arange(n_all)
        mrows, frows = mo[keep], fa[keep]
    else:
        orows = _rows(rows, n_all)
    n = n_all if orows is None else len(orows)
    if n < 1:
        raise ValueError('no offspring')
    names = [str(x) for x in names]
    if len(names) != 3:
        raise ValueError('names must name the three GRMs')

    t0 = time.time()
    allc = np.arange(m)
    with np.errstate(divide='ignore', invalid='ignore'):
        if freq is None:
            s, nobs = src.called(orows, allc, nt)
            p_o = s / (2.0 * nobs)
            if par[0] in ('sum', 'target'):
                s, nobs = par[1].called(orows, allc, nt)
                p_p = s / (4.0 * nobs)
            else:
                if par[0] == 'index':
                    sm, nm_ = src.called(mrows, allc, nt)
                    sf, nf = src.called(frows, allc, nt)
                else:
                    sm, nm_ = par[1].called(orows, allc, nt)
                    sf, nf = par[2].called(orows, allc, nt)
                p_p = (sm + sf) / (2.0 * (nm_ + nf))
        else:
            p_o = np.asarray(freq, dtype=np.float64).reshape(-1)
            if p_o.shape != (m,):
                raise ValueError('freq must have one entry per SNP (%d)' % m)
            p_p = p_o.copy()
    use = np.isfinite(p_o) & np.isfinite(p_p) & (p_o > 0) & (p_o < 1) & (p_p > 0) & (p_p < 1)
    M = int(use.sum())
    if M == 0:
        raise ValueError('no SNP is polymorphic in both the offspring and their parents')
    if M < m:
        say('%d SNP(s) monomorphic in the offspring or the parents left out' % (m - M))
    s_o = np.zeros(m)
    s_p = np.zeros(m)
    s_o[use] = 1.0 / np.sqrt(2.0 * p_o[use] * (1.0 - p_o[use]))
    s_p[use] = 1.0 / np.sqrt(2.0 * p_p[use] * (1.0 - p_p[use]))
    c_o = np.where(use, 2.0 * p_o, 0.0)
    c_p = np.where(use, 2.0 * p_p, 0.0)
    lut_o = _std_lut(src, c_o, s_o)
    if par[0] == 'index':
        lut_p = _std_lut(src, c_p, s_p)
        luts = [(src, mrows, lut_p), (src, frows, lut_p)]
    elif par[0] == 'pair':
        luts = [(par[1], orows, _std_lut(par[1], c_p, s_p)), (par[2], orows, _std_lut(par[2], c_p, s_p))]
    else:
        luts = [(par[1], orows, _std_lut(par[1], 2.0 * c_p, s_p))]
    timing = dict(frequencies=time.time() - t0)

    acc_t = np.float64 if double else np.float32
    npk = n * (n + 1) // 2
    say('RDR GRMs: %d offspring, %d SNPs (%s parents); %.2f GB of triangles'
        % (n, M, {'index': 'parent rows of geno', 'pair': 'aligned parental genotypes',
                  'sum': 'aligned parental sums',
                  'target': 'parental sums by target'}[par[0]], 3 * npk * np.dtype(acc_t).itemsize / 1e9))
    acc = [np.zeros(npk, dtype=acc_t) for _ in range(3)]
    idx = np.flatnonzero(use)
    w = int(block_snps) if block_snps else int(min(8192, max(64, _BLOCK_BYTES // (4 * n))))
    w = max(1, w)
    Zo_buf = np.empty((w, n), dtype=np.float32)
    Zp_buf = np.empty((w, n), dtype=np.float32)
    tmp = np.empty((w, n), dtype=np.float32) if len(luts) == 2 else None
    Zs_buf = None if cross_exact else np.empty((w, n), dtype=np.float32)
    prod = _Product(n, lib, nt)
    t_dec = t_mul = 0.0
    with blas_threads(n_threads):
        for a in range(0, M, w):
            cols = idx[a:a + w]
            p = len(cols)
            ta = time.time()
            Zo = src.decode(orows, cols, lut_o[cols], Zo_buf[:p], nt)
            s0, r0, l0 = luts[0]
            Zp = s0.decode(r0, cols, l0[cols], Zp_buf[:p], nt)
            if tmp is not None:
                s1, r1, l1 = luts[1]
                Zp += s1.decode(r1, cols, l1[cols], tmp[:p], nt)
            tb = time.time()
            if cross_exact:
                prod.add_rdr(acc[0], acc[1], acc[2], Zo, Zp)
            else:
                np.add(Zo, Zp, out=Zs_buf[:p])
                prod.add_rdr(acc[0], acc[1], acc[2], Zo, Zp, Zs_buf[:p])
            t_dec += tb - ta
            t_mul += time.time() - tb
        del Zo_buf, Zp_buf, Zs_buf, tmp, prod
    timing.update(decode=t_dec, product=t_mul)
    acc[1] *= 0.5
    acc[2] *= 0.5
    mats = [g if g.dtype == np.float32 else g.astype(np.float32) for g in acc]
    del acc
    ids = _default_ids(ids, src, orows, n)
    S = _grmset_class().from_arrays(mats, wt=[float(M)] * 3, names=names, n_threads=nt, ids=ids)
    S.wt_given = False                      # not a partition of the SNPs: no enrichments
    S.n_snps = np.full(3, M, dtype=np.int64)
    S.alpha, S.missing, S.freq, S.freq_parents = -1.0, 'mean', p_o, p_p
    S.individuals = np.arange(n_all) if orows is None else orows
    S.pair_counts = None
    S.messages = msgs
    timing['total'] = time.time() - t_start
    S.timing = timing
    say('done in %.1f s (decode %.1f s, product %.1f s)' % (timing['total'], t_dec, t_mul))
    return S


def _default_ids(ids, src, rows, n):
    if ids is None:
        if src.fam is not None:
            fam_iid = src.fam['IID'].to_numpy().astype(str)
            ids = list(fam_iid if rows is None else fam_iid[rows])
        else:
            ids = [str(i) for i in (range(n) if rows is None else rows)]
    ids = [str(x) for x in ids]
    if len(ids) != n:
        raise ValueError('ids must name each of the %d individuals used' % n)
    return ids


# --------------------------------------------------------------------------
# disequilibrium relationship matrix (DGREML)
# --------------------------------------------------------------------------
DGRM_METHODS = ('between_chroms', 'genome_wide')
_SYM_CHUNK = 2048


def _symmetrize(X):
    """Copy the lower triangle of the square Fortran-ordered X onto its upper triangle."""
    n = X.shape[0]
    for a in range(0, n, _SYM_CHUNK):
        b = min(n, a + _SYM_CHUNK)
        X[a:b, b:] = X[b:, a:b].T
        d = X[a:b, a:b]
        iu = np.triu_indices(b - a, 1)
        d[iu] = d.T[iu]


def _pack_lower(X, scale=1.0):
    """Lower triangle of the Fortran-ordered X, packed column by column, float32, times scale."""
    n = X.shape[0]
    g = np.empty(n * (n + 1) // 2, dtype=np.float32)
    o = 0
    for j in range(n):
        g[o:o + n - j] = X[j:, j] * scale
        o += n - j
    return g


def _dgrm_costs(n, M, m_c, between, with_grm):
    """Floating-point operations (multiply-adds) of the two strategies, and per chromosome
    whether the within-chromosome product is cheaper as S_c S_c (True) or Z_c R_c Z_c'."""
    n, M = float(n), float(M)
    m_c = np.asarray(m_c, dtype=np.float64)
    snps = 3 * n * M * M + 2 * n * n * M + (n * n * M if with_grm else 0.0)
    low = 3 * n * m_c * m_c + 2 * n * n * m_c
    square = low > n ** 3
    ind = n * n * M + n ** 3 + (float(np.minimum(low, n ** 3).sum()) if between else 0.0)
    return snps, ind, square


def dgrm(geno, *, method='between_chroms', chrom=None, rows=None, freq=None, with_grm=False,
         strategy='auto', within='auto', block_snps=None, ids=None, names=None, log=None,
         n_threads=1):
    """The disequilibrium relationship matrix (DGRM) of DGREML (Zhang et al. 2025, Nature
    Genetics 57:1418), the relationship matrix of the genetic variance that gametic phase
    disequilibrium (e.g. from assortative mating) adds; fitted next to the GRM.  Not a
    dominance matrix.  See docs/dgrm.md for the derivations.

    With Z the (n, M) standardized genotypes (x - 2p) / sqrt(2p(1-p)) over the M polymorphic
    SNPs (in-sample p over the individuals used, or `freq`; missing calls count as 2p),
    S = Z Z' and R = Z'Z:

    method='between_chroms' (the paper's recommended DGRM, Supplementary Note 6 eq. 6.2, and
        what the authors' makeDGRM writes): with S_c the cross-product of chromosome c's
        SNPs and pi_c = M_c / M,
            B = (S S - sum_c S_c S_c) / (n M^2) = Z (R - R_within) Z' / (n M^2),
            D = (1 - sum_c pi_c^2) B / mean(diag B)
        where R_within is R with every product of SNPs on different chromosomes set to 0.
    method='genome_wide' (main text eq. 2 / Methods eq. 5): with K = S / M,
            H = K K - (n / M) K = Z (R - n I) Z' / M^2,   D = H / mean(diag H).

    No step costs one n^3 product per chromosome: B is computed either in SNP space,
    Z (R - R_within) Z' (about 3 n M^2 + 2 n^2 M operations, no n^3 at all; chosen when
    M is small next to n), or in individual space as S S - W with one n^3 product, where the
    within-chromosome part W = sum_c Z_c R_c Z_c' takes, per chromosome, the cheaper of
    S_c S_c (n^3) and Z_c (Z_c'Z_c) Z_c' (2 n^2 M_c + 3 n M_c^2), the latter batched over
    small chromosomes.  The cost grows with the number of SNPs, not with the number of
    chromosomes (nor of chromosome pairs): thousands of chromosomes, or one SNP per
    chromosome for independent sites (chrom=np.arange(m)), are fine.

    geno      genotypes, as in `build`
    method    'between_chroms' (default) or 'genome_wide'
    chrom     (m,) chromosome labels (default: the .bim CHR of a Bed; needed for
              'between_chroms' with other inputs); at least two must hold polymorphic SNPs
    rows, freq, block_snps, ids, log, n_threads   as in `build`
    with_grm  also return the GRM K = Z Z' / M of the same SNPs (first; DGREML fits both)
    strategy  'auto' (the cheaper by operation count), 'snps' or 'individuals'
    within    'auto', 'square' or 'lowrank': how 'individuals' forms each S_c S_c (testing)
    names     names of the matrices (default ['dgrm'], or ['grm', 'dgrm'])

    Computed in double precision (the result is stored in single precision).  Memory:
    'individuals' holds up to three (n, n) float64 matrices (S, W, and one S_c when a
    chromosome takes the square route), 'snps' Z and R Z (n x M float64 each), R (M x M)
    and the result.

    Returns a GRMSet: the DGRM with wt = 1 (with_grm: the GRM, packed Z Z' with wt = M, then
    the DGRM), wt_given False; attributes n_snps, method, strategy, chrom_order,
    chrom_snps (M_c), between_share (1 - sum pi_c^2), trace_scale (the factor applied to
    S S - W or Z (R - .) Z'), freq, individuals, messages, timing."""
    from scipy.linalg import blas
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    if method not in DGRM_METHODS:
        raise ValueError('method must be one of %s, got %r' % (DGRM_METHODS, method))
    if strategy not in ('auto', 'snps', 'individuals'):
        raise ValueError("strategy must be 'auto', 'snps' or 'individuals'")
    if within not in ('auto', 'square', 'lowrank'):
        raise ValueError("within must be 'auto', 'square' or 'lowrank'")
    between = method == 'between_chroms'
    lib = _lib()
    src = _Geno(geno, lib)
    n_all, m = src.n, src.m
    rows = _rows(rows, n_all)
    n = n_all if rows is None else len(rows)
    if n < 2:
        raise ValueError('a DGRM needs at least two individuals')
    nt = int(n_threads) if n_threads else available_cpus()

    t0 = time.time()
    if freq is None:
        s, nobs = src.called(rows, np.arange(m), nt)
        with np.errstate(divide='ignore', invalid='ignore'):
            p = s / (2.0 * nobs)
    else:
        p = np.asarray(freq, dtype=np.float64).reshape(-1)
        if p.shape != (m,):
            raise ValueError('freq must have one entry per SNP (%d)' % m)
    v = 2.0 * p * (1.0 - p)
    poly = np.isfinite(v) & (v > 0)
    M = int(poly.sum())
    if M == 0:
        raise ValueError('no polymorphic SNP')
    if M < m:
        say('%d SNP(s) monomorphic%s left out' % (m - M, '' if freq is None else ' under freq'))
    sc = np.zeros(m)
    sc[poly] = 1.0 / np.sqrt(v[poly])
    lut = _std_lut(src, np.where(poly, 2.0 * p, 0.0), sc)

    if between:
        if chrom is None:
            if src.bim is None:
                raise ValueError("method='between_chroms' needs chrom= (chromosome labels of the SNPs)")
            chrom = src.bim['CHR'].to_numpy()
        chrom = np.asarray(chrom).astype(str).reshape(-1)
        if chrom.shape != (m,):
            raise ValueError('chrom must have one label per SNP (%d)' % m)
        order = list(dict.fromkeys(chrom[poly].tolist()))
        if len(order) < 2:
            raise ValueError("method='between_chroms' needs polymorphic SNPs on at least two chromosomes")
        cidx = {c: i for i, c in enumerate(order)}
        ccode = np.full(m, -1, dtype=np.int64)
        ccode[poly] = [cidx[c] for c in chrom[poly]]
        idx = np.flatnonzero(poly)
        idx = idx[np.argsort(ccode[idx], kind='stable')]          # SNPs grouped by chromosome
        m_c = np.bincount(ccode[idx], minlength=len(order))
    else:
        order, idx, m_c = None, np.flatnonzero(poly), np.array([M])
    bounds = np.r_[0, np.cumsum(m_c)]
    pi = m_c / float(M)
    share = 1.0 - float(np.sum(pi * pi)) if between else 1.0

    c_snps, c_ind, square = _dgrm_costs(n, M, m_c, between, with_grm)
    if within != 'auto':
        square = np.full(len(m_c), within == 'square')
        c_ind = n * n * M + n ** 3 + (float(np.where(square, n ** 3, 3 * n * m_c ** 2 + 2 * n * n * m_c).sum())
                                      if between else 0.0)
    if strategy == 'auto':
        strategy = 'snps' if c_snps <= c_ind else 'individuals'
    if strategy == 'snps':
        gb = 8.0 * (2 * n * M + M * M + n * n * (2 if with_grm else 1)) / 1e9
    else:
        gb = 8.0 * n * n * (2 + int(between and bool(square.any()))) / 1e9
    say('DGRM (%s): %d individuals, %d SNPs%s; %s space (about %.3g vs %.3g multiply-adds in %s space)%s; '
        'about %.2f GB of float64 matrices'
        % (method, n, M, ' on %d chromosomes (between-chromosome share of SNP pairs %.4f)' % (len(m_c), share)
           if between else '', 'SNP' if strategy == 'snps' else 'individual',
           c_snps if strategy == 'snps' else c_ind, c_ind if strategy == 'snps' else c_snps,
           'individual' if strategy == 'snps' else 'SNP',
           (', %d chromosome(s) as S_c S_c' % int(square.sum())) if between and strategy == 'individuals' else '',
           gb))
    timing = dict(frequencies=time.time() - t0)

    w = int(block_snps) if block_snps else int(min(8192, max(64, _BLOCK_BYTES // (8 * n))))
    w = max(1, min(w, M))
    buf = np.empty((w, n), dtype=np.float32)
    buf64 = np.empty((w, n), dtype=np.float64) if strategy == 'individuals' else None

    def decode(cols, out=None):
        """(len(cols), n) float64 standardized genotypes (rows: SNPs)."""
        if out is None:
            out = np.empty((len(cols), n), dtype=np.float64)
        for a in range(0, len(cols), w):
            c = cols[a:a + w]
            np.copyto(out[a:a + len(c)], src.decode(rows, c, lut[c], buf[:len(c)], nt))
        return out

    def syrk(C, A, beta=1.0):
        """C (lower) = A'A + beta C, A (p, n) rows of SNPs."""
        return blas.dsyrk(1.0, A.T, beta=beta, c=C, trans=0, lower=1, overwrite_c=1)

    t_dec = t_mul = 0.0
    Sg = None
    with blas_threads(n_threads):
        if strategy == 'snps':
            ta = time.time()
            A = decode(idx)                                  # Z' (M, n)
            tb = time.time()
            R = A @ A.T                                      # Z'Z (M, M)
            if between:
                for c in range(len(m_c)):
                    R[bounds[c]:bounds[c + 1], bounds[c]:bounds[c + 1]] = 0.0
            else:
                R[np.diag_indices(M)] -= float(n)
            T = R @ A                                        # (R - .) Z'
            del R
            X = np.zeros((n, n), order='F')
            X = blas.dsyr2k(0.5, A.T, T.T, beta=0.0, c=X, trans=0, lower=1, overwrite_c=1)
            del T
            if with_grm:
                Sg = syrk(np.zeros((n, n), order='F'), A, beta=0.0)
            del A
            t_dec += tb - ta
            t_mul += time.time() - tb
        else:
            S = np.zeros((n, n), order='F')
            W = np.zeros((n, n), order='F') if between else None
            Sc = None
            batch = []

            def flush(batch):
                nonlocal t_dec, t_mul
                cols = np.concatenate([idx[bounds[c]:bounds[c + 1]] for c in batch])
                ta = time.time()
                A = decode(cols, buf64[:len(cols)] if len(cols) <= w else None)
                tb = time.time()
                syrk(S, A)
                T = np.empty_like(A)
                o = 0
                single = []
                for c in batch:
                    k = m_c[c]
                    if k == 1:
                        single.append(o)
                    else:
                        Ac = A[o:o + k]
                        T[o:o + k] = (Ac @ Ac.T) @ Ac          # R_c Z_c'
                    o += k
                if single:
                    j = np.asarray(single)
                    T[j] = np.einsum('ij,ij->i', A[j], A[j])[:, None] * A[j]
                blas.dsyr2k(0.5, A.T, T.T, beta=1.0, c=W, trans=0, lower=1, overwrite_c=1)
                t_dec += tb - ta
                t_mul += time.time() - tb

            for c in range(len(m_c)):
                cols = idx[bounds[c]:bounds[c + 1]]
                if not between:
                    for a in range(0, len(cols), w):
                        c_blk = cols[a:a + w]
                        ta = time.time()
                        A = decode(c_blk, buf64[:len(c_blk)])
                        tb = time.time()
                        syrk(S, A)
                        t_dec += tb - ta
                        t_mul += time.time() - tb
                elif square[c]:
                    if Sc is None:
                        Sc = np.zeros((n, n), order='F')
                    else:
                        Sc[...] = 0.0
                    for a in range(0, len(cols), w):
                        c_blk = cols[a:a + w]
                        ta = time.time()
                        A = decode(c_blk, buf64[:len(c_blk)])
                        tb = time.time()
                        syrk(Sc, A)
                        t_dec += tb - ta
                        t_mul += time.time() - tb
                    tb = time.time()
                    _symmetrize(Sc)
                    S += Sc
                    blas.dsyrk(1.0, Sc, beta=1.0, c=W, trans=0, lower=1, overwrite_c=1)
                    t_mul += time.time() - tb
                else:
                    batch.append(c)
                    if sum(m_c[b] for b in batch) >= w:
                        flush(batch)
                        batch = []
            if batch:
                flush(batch)
            del Sc
            tb = time.time()
            _symmetrize(S)
            if between:
                X = blas.dsyrk(1.0, S, beta=-1.0, c=W, trans=0, lower=1, overwrite_c=1)    # S S - W
            else:
                X = np.array(S, order='F')
                X = blas.dsyrk(1.0, S, beta=-float(n), c=X, trans=0, lower=1, overwrite_c=1)  # S S - n S
            t_mul += time.time() - tb
            Sg = S if with_grm else None
            del S, W
    del buf, buf64
    timing.update(decode=t_dec, product=t_mul)

    tr = float(np.trace(X))
    if not np.isfinite(tr) or abs(tr) <= 1e-12 * float(M) ** 2:
        raise ValueError('DGRM normalization (the mean diagonal) is (numerically) zero')
    scale = share * n / tr
    mats, wt = [], []
    if with_grm:
        mats.append(_pack_lower(Sg))
        wt.append(float(M))
    del Sg
    mats.append(_pack_lower(X, scale))
    wt.append(1.0)
    del X
    if names is None:
        names = ['grm', 'dgrm'] if with_grm else ['dgrm']
    names = [str(x) for x in names]
    if len(names) != len(mats):
        raise ValueError('names must name each of the %d matrices' % len(mats))
    ids = _default_ids(ids, src, rows, n)
    out = _grmset_class().from_arrays(mats, wt=wt, names=names, n_threads=nt, ids=ids)
    out.wt_given = False
    out.n_snps = np.full(len(mats), M, dtype=np.int64)
    out.method, out.strategy = method, strategy
    out.chrom_order, out.chrom_snps = order, m_c
    out.between_share, out.trace_scale = share, scale
    out.alpha, out.missing, out.freq, out.pair_counts = -1.0, 'mean', p, None
    out.individuals = np.arange(n_all) if rows is None else rows
    out.messages = msgs
    timing['total'] = time.time() - t_start
    out.timing = timing
    say('done in %.1f s (decode %.1f s, products %.1f s)' % (timing['total'], t_dec, t_mul))
    return out


def project_covariates(K, covariates, *, chunk=2000):
    """Residualize a dense relationship matrix on covariates: K is replaced by P K P, where P
    projects onto the complement of the span of an intercept and the covariates.

    Use this when the phenotypes entering a regression on the entries of K (Haseman-Elston and
    its relatives) were themselves adjusted for those covariates.  The adjustment removes from
    the phenotype products whatever the covariates explain, but not from K; when the covariates
    capture much of the variation in K's off-diagonal entries (ancestry PCs in a sample with
    population structure), the unadjusted K inflates the regression's denominator alone and
    biases every estimate toward zero.  `falconer.he.fit` handles covariates exactly through its
    own moment equations and does not need this.

    K: (n, n) ndarray, overwritten with the result and returned.  The update is
    P K P = K - Q (Q'K) - (K Q) Q' + Q (Q'K Q) Q' with Q an orthonormal basis of the covariate
    span (from an SVD; constant or collinear columns add nothing), applied `chunk` rows at a
    time so no second n x n array is allocated.  Q is stored in K's floating type (float32 for a
    float32 K).  covariates: (n, c), no missing values.  Reference: relreg_lib.
    project_out_of_matrix of the PI's round-2 package (which always works in float32)."""
    K = np.asarray(K)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError('K must be a square matrix, got shape %s' % (K.shape,))
    n = K.shape[0]
    cov = np.asarray(covariates, dtype=float).reshape(n, -1)
    if not np.isfinite(cov).all():
        raise ValueError('covariates must have no missing values')
    span = np.hstack([np.ones((n, 1)), cov])
    U, sv, _ = np.linalg.svd(span, full_matrices=False)
    rank = int((sv > sv[0] * max(span.shape) * np.finfo(float).eps).sum())
    dtype = np.float32 if K.dtype == np.float32 else np.float64
    Q = np.ascontiguousarray(U[:, :rank], dtype=dtype)
    left = Q.T @ K                     # (r, n)
    right = K @ Q                      # (n, r)
    core = left @ Q                    # (r, r)
    step = int(chunk)
    for lo in range(0, n, step):
        hi = min(n, lo + step)
        Qr = Q[lo:hi]
        K[lo:hi] -= Qr @ left + right[lo:hi] @ Q.T - (Qr @ core) @ Q.T
    return K
