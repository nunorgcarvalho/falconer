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

from . import _lapack, bedops as _bedops, build as _build
from .threads import available_cpus, blas_threads

__all__ = ['allele_freq', 'build', 'dominance', 'dgrm', 'rdr', 'write', 'project_covariates',
           'DominanceOperator', 'DGRMOperator', 'MISSING', 'DGRM_METHODS']

MISSING = ('mean', 'pairwise')

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_grm.c')
_BLOCK_BYTES = 1 << 29          # decoded float32 SNPs per block: about 512 MB
_TILE_BYTES = 1 << 27           # one tile of the product: about 128 MB

# dosage per 2-bit code (copies of A1): 00 -> 2, 01 -> missing, 10 -> 1, 11 -> 0
_DOSE = np.array([2.0, np.nan, 1.0, 0.0])


def _lib():
    lib = _build.load(_SRC, openmp=True)
    if lib is not None and not getattr(lib, '_fsg_ready', False):
        import ctypes
        p, i64, ci, d = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_double
        lib.fsg_grm_set_blas.argtypes = [p, p]
        lib.fsg_grm_set_blas.restype = None
        lib.fsg_grm_sym_tile.argtypes = [p, i64, i64, i64, i64, i64, p, i64]
        lib.fsg_grm_sym_tile.restype = ci
        lib.fsg_grm_counts.argtypes = [p, i64, p, i64, p, i64, p, ci]
        lib.fsg_grm_counts.restype = None
        lib.fsg_grm_decode.argtypes = [p, i64, p, i64, p, i64, p, p, i64, ci]
        lib.fsg_grm_decode.restype = None
        for f in (lib.fsg_grm_addtile_f, lib.fsg_grm_addtile_d):
            f.argtypes = [p, i64, i64, i64, p, i64, ci]
            f.restype = None
        for f in (lib.fsg_grm_addtile_rdr_f, lib.fsg_grm_addtile_rdr_d):
            f.argtypes = [p, p, p, i64, i64, i64, p, p, p, i64, ci]
            f.restype = None
        for f in (lib.fsg_target_called_f32, lib.fsg_target_called_u16):
            f.argtypes = [p, i64, p, i64, p, p, i64, p, p, ci]
            f.restype = None
        for f in (lib.fsg_target_decode_f32, lib.fsg_target_decode_u16):
            f.argtypes = [p, i64, p, i64, p, i64, p, p, i64, p, i64, p, i64, ci]
            f.restype = None
        lib.fsg_add_f32.argtypes = [p, p, p, i64, ci]
        lib.fsg_add_f32.restype = None
        lib.fsg_grm_rows.argtypes = [p, i64, i64, i64, d, p, ci]
        lib.fsg_grm_rows.restype = None
        lib.fsg_grm_pairwise.argtypes = [p, p, p, i64, d, p, ci]
        lib.fsg_grm_pairwise.restype = i64
        try:
            lib.fsg_grm_set_blas(_lapack.c_ptr('sgemm'), _lapack.c_ptr('ssyrk'))
        except Exception:
            pass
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

    def _sym_tile(self, Z, j0, j1, tile):
        """Lower-triangle tile of Z' Z for columns j0:j1, rows j0:n (uses ssyrk on the
        diagonal block and sgemm below when the C kernel and BLAS pointers are active)."""
        if self.lib is not None and Z.flags.c_contiguous and Z.dtype == np.float32:
            if self.lib.fsg_grm_sym_tile(
                _build.ptr(Z), Z.strides[0] // 4, Z.shape[0], self.n,
                j0, j1 - j0, _build.ptr(tile), self.n - j0,
            ):
                return
        np.matmul(Z[:, j0:j1].T, Z[:, j0:], out=tile)

    def add(self, acc, Z, Z2=None):
        """acc += lower(Z' Z), or with Z2 lower(Z' Z2 + Z2' Z) (the symmetric cross term)."""
        n, T = self.n, self.T
        for j0 in range(0, n, T):
            j1 = min(n, j0 + T)
            t = self.buf[:(j1 - j0) * (n - j0)].reshape(j1 - j0, n - j0)
            if Z2 is None:
                self._sym_tile(Z, j0, j1, t)
            else:
                np.matmul(Z[:, j0:j1].T, Z2[:, j0:], out=t)
                t += Z2[:, j0:j1].T @ Z[:, j0:]
            self._scatter(acc, t, j0, j1)

    def add_rdr(self, acc_o, acc_p, acc_op, Zo, Zp, Zs=None):
        """acc_o += lower(Zo' Zo), acc_p += lower(Zp' Zp), acc_op += lower(Zo' Zp + Zp' Zo).

        When acc_o is None (precomputed R_oo reuse), skips Zo' Zo and accumulates Zp' Zp into
        acc_p and either Zo' Zp + Zp' Zo (Zs is None) or Zs' Zs (Zs given, caller subtracts
        R_oo and R_pp once after the block loop) into acc_op.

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
            tp = self.buf2[:sz].reshape(shp)
            tx = self.buf3[:sz].reshape(shp)
            self._sym_tile(Zp, j0, j1, tp)
            if acc_o is None:
                if Zs is None:
                    np.matmul(Zo[:, j0:j1].T, Zp[:, j0:], out=tx)
                    tx += Zp[:, j0:j1].T @ Zo[:, j0:]
                else:
                    self._sym_tile(Zs, j0, j1, tx)
                self._scatter(acc_p, tp, j0, j1)
                self._scatter(acc_op, tx, j0, j1)
                continue
            to = self.buf[:sz].reshape(shp)
            self._sym_tile(Zo, j0, j1, to)
            if Zs is None:
                np.matmul(Zo[:, j0:j1].T, Zp[:, j0:], out=tx)
                tx += Zp[:, j0:j1].T @ Zo[:, j0:]
                self._scatter(acc_o, to, j0, j1)
                self._scatter(acc_p, tp, j0, j1)
                self._scatter(acc_op, tx, j0, j1)
            else:
                self._sym_tile(Zs, j0, j1, tx)
                if self.lib is not None:
                    add_rdr = (self.lib.fsg_grm_addtile_rdr_f
                               if acc_o.dtype == np.float32
                               else self.lib.fsg_grm_addtile_rdr_d)
                    add_rdr(_build.ptr(acc_o), _build.ptr(acc_p), _build.ptr(acc_op),
                            n, j0, j1 - j0, _build.ptr(to), _build.ptr(tp), _build.ptr(tx),
                            n - j0, self.nt)
                else:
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

    def __init__(self, values_mt, target_of, lib=None):
        self.v = values_mt
        self.lib = lib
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
        self._all_id = (self.n == self.t and np.array_equal(self.tof, np.arange(self.t)))

    def _raw_c_array(self):
        if (not hasattr(self.v, 'block') and isinstance(self.v, np.ndarray)
                and self.v.flags.c_contiguous and self.v.dtype in (np.float32, np.uint16)):
            return self.v
        return None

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

    def _tcol_opt(self, rows):
        """(tc, is_identity): is_identity is True when tc == np.arange(self.t)."""
        if rows is None and self._all_id:
            return None, True
        tc = self._tcol(rows)
        if (tc.size == self.t
                and (self.t == 0 or (tc[0] == 0 and tc[-1] == self.t - 1
                                     and np.array_equal(tc, np.arange(self.t))))):
            return None, True
        return tc, False

    def called(self, rows, cols, nt):
        """(sum of the called dosages, number of calls) of SNPs cols over rows, each target
        counted once per offspring row that uses it."""
        tc = self._tcol(rows)
        use, inv = np.unique(tc, return_inverse=True)
        w_i64 = np.ascontiguousarray(np.bincount(inv, minlength=len(use)), dtype=np.int64)
        use_id = len(use) == self.t
        cols = np.ascontiguousarray(cols, dtype=np.int64)
        s = np.empty(len(cols), dtype=np.float64)
        nobs = np.empty(len(cols), dtype=np.int64)
        if not len(cols):
            return s, nobs
        if self.lib is not None:
            raw = self._raw_c_array()
            if raw is not None:
                fn = (self.lib.fsg_target_called_f32
                      if raw.dtype == np.float32 else self.lib.fsg_target_called_u16)
                all_cols = (len(cols) == self.m and cols[0] == 0 and cols[-1] == self.m - 1
                            and np.array_equal(cols, np.arange(self.m)))
                c_ptr = None if all_cols else _build.ptr(cols)
                u_arr = None if use_id else np.ascontiguousarray(use, dtype=np.int64)
                fn(_build.ptr(raw), raw.strides[0] // raw.itemsize, c_ptr, len(cols),
                   _build.ptr(u_arr), _build.ptr(w_i64), len(use),
                   _build.ptr(s), _build.ptr(nobs), nt)
                return s, nobs
            if hasattr(self.v, 'block') or np.asarray(self.v[:0]).dtype == np.float32:
                step = min(len(cols), max(1, _BLOCK_BYTES // (4 * max(self.t, 1))))
                u_arr = None if use_id else np.ascontiguousarray(use, dtype=np.int64)
                for a in range(0, len(cols), step):
                    b = np.ascontiguousarray(self._block(cols[a:a + step], None), dtype=np.float32)
                    p_ = b.shape[0]
                    self.lib.fsg_target_called_f32(
                        _build.ptr(b), b.strides[0] // 4, None, p_,
                        _build.ptr(u_arr), _build.ptr(w_i64), len(use),
                        _build.ptr(s[a:a + p_]), _build.ptr(nobs[a:a + p_]), nt,
                    )
                return s, nobs
        w = w_i64.astype(np.float64)
        tgt = None if use_id else use
        step = min(len(cols), max(1, _BLOCK_BYTES // (8 * max(len(use), 1))))
        for a in range(0, len(cols), step):
            X = np.asarray(self._block(cols[a:a + step], tgt), dtype=np.float64)
            ok = X >= 0
            s[a:a + step] = np.where(ok, X, 0.0) @ w
            nobs[a:a + step] = np.rint(ok @ w).astype(np.int64)
        return s, nobs

    def decode(self, rows, cols, lut, out, nt, Zo=None, Zs=None):
        """out[k, :] = (value - lut[k, 0]) * lut[k, 1] of each offspring row at SNP cols[k]
        (lut[k, 2] where missing), float32 (p, n).  When Zo and Zs are given, also writes
        Zs = Zo + out in the same pass."""
        tc, is_id = self._tcol_opt(rows)
        cols = np.ascontiguousarray(cols, dtype=np.int64)
        p, n = len(cols), out.shape[1]
        if p == 0 or n == 0:
            return out
        dt = out.dtype
        fuse = Zo is not None and Zs is not None
        if self.lib is not None and dt == np.float32:
            lut32 = np.ascontiguousarray(lut, dtype=np.float32)
            tc_c = None if is_id else np.ascontiguousarray(tc, dtype=np.int64)
            zo_p = _build.ptr(Zo) if fuse else None
            zs_p = _build.ptr(Zs) if fuse else None
            ldzo = (Zo.strides[0] // 4) if fuse else 0
            ldzs = (Zs.strides[0] // 4) if fuse else 0
            raw = self._raw_c_array()
            if raw is not None:
                fn = (self.lib.fsg_target_decode_f32
                      if raw.dtype == np.float32 else self.lib.fsg_target_decode_u16)
                fn(_build.ptr(raw), raw.strides[0] // raw.itemsize, _build.ptr(cols), p,
                   _build.ptr(tc_c), n, _build.ptr(lut32),
                   _build.ptr(out), out.strides[0] // 4,
                   zo_p, ldzo, zs_p, ldzs, nt)
                return out
            if hasattr(self.v, 'block') or np.asarray(self.v[:0]).dtype == np.float32:
                b = np.ascontiguousarray(self._block(cols, None), dtype=np.float32)
                self.lib.fsg_target_decode_f32(
                    _build.ptr(b), b.strides[0] // 4, None, p,
                    _build.ptr(tc_c), n, _build.ptr(lut32),
                    _build.ptr(out), out.strides[0] // 4,
                    zo_p, ldzo, zs_p, ldzs, nt,
                )
                return out
        X = np.asarray(self._block(cols, None if is_id else tc), dtype=dt)
        miss = ~(X >= 0)
        lut_d = np.asarray(lut, dtype=dt)
        np.subtract(X, lut_d[:, 0:1], out=out)
        out *= lut_d[:, 1:2]
        if miss.any():
            out[miss] = np.broadcast_to(lut_d[:, 2:3], miss.shape)[miss]
        if fuse:
            np.add(Zo, out, out=Zs)
        return out


def _parent_sources(mother, father, parental_sum, n, m, lib):
    """('index', mo, fa) | ('pair', msrc, fsrc) | ('sum', psrc) | ('target', tsrc)."""
    if parental_sum is not None:
        if mother is not None or father is not None:
            raise ValueError('give mother and father, or parental_sum, not both')
        if (isinstance(parental_sum, tuple) and len(parental_sum) == 2
                and np.ndim(parental_sum[1]) == 1):          # (values_mt, target_of)
            s = _TargetSum(*parental_sum, lib=lib)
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
        cross_exact=False, grm_oo=None):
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
    reused_oo = False
    if grm_oo is not None:
        if getattr(grm_oo, 'n', None) != n or not getattr(grm_oo, 'G', None):
            raise ValueError('grm_oo must be a GRMSet for the same %d offspring' % n)
        exp_ind = np.arange(n_all) if orows is None else orows
        if (getattr(grm_oo, 'individuals', None) is not None
                and not np.array_equal(grm_oo.individuals, exp_ind)):
            raise ValueError('grm_oo individuals do not match the offspring rows of this rdr call')
        if getattr(grm_oo, 'alpha', -1.0) != -1.0 or getattr(grm_oo, 'missing', 'mean') != 'mean':
            raise ValueError("grm_oo must use alpha=-1.0 and missing='mean'")
        compat = int(round(float(grm_oo.wt[0]))) == M
        gf = getattr(grm_oo, 'freq', None)
        if compat and gf is not None:
            gf = np.asarray(gf, dtype=np.float64)
            if gf.shape != (m,):
                compat = False
            else:
                prev_use = np.isfinite(gf) & (gf > 0) & (gf < 1)
                gfp = getattr(grm_oo, 'freq_parents', None)
                if gfp is not None:
                    gfp = np.asarray(gfp, dtype=np.float64)
                    prev_use &= np.isfinite(gfp) & (gfp > 0) & (gfp < 1)
                compat = (np.array_equal(prev_use, use)
                          and np.allclose(gf[use], p_o[use], rtol=0.0, atol=1e-12))
        if compat:
            reused_oo = True
            say('reusing precomputed R_oo from grm_oo (%d SNPs)' % M)
        else:
            say('grm_oo SNP set or frequencies differ from this rdr call; computing R_oo')
    say('RDR GRMs: %d offspring, %d SNPs (%s parents); %.2f GB of triangles'
        % (n, M, {'index': 'parent rows of geno', 'pair': 'aligned parental genotypes',
                  'sum': 'aligned parental sums',
                  'target': 'parental sums by target'}[par[0]], 3 * npk * np.dtype(acc_t).itemsize / 1e9))
    if reused_oo:
        acc = [grm_oo.G[0].astype(acc_t, copy=True),
               np.zeros(npk, dtype=acc_t), np.zeros(npk, dtype=acc_t)]
    else:
        acc = [np.zeros(npk, dtype=acc_t) for _ in range(3)]
    idx = np.flatnonzero(use)
    w = int(block_snps) if block_snps else int(min(8192, max(64, _BLOCK_BYTES // (4 * n))))
    w = min(M, max(1, w))
    Zo_buf = np.empty((w, n), dtype=np.float32)
    Zp_buf = np.empty((w, n), dtype=np.float32)
    tmp = np.empty((w, n), dtype=np.float32) if len(luts) == 2 else None
    Zs_buf = None if cross_exact else np.empty((w, n), dtype=np.float32)
    prod = _Product(n, lib, nt)
    t_dec = t_mul = 0.0
    fuse_target = (par[0] == 'target' and not cross_exact)
    with blas_threads(n_threads):
        for a in range(0, M, w):
            cols = idx[a:a + w]
            p = len(cols)
            ta = time.time()
            Zo = src.decode(orows, cols, lut_o[cols], Zo_buf[:p], nt)
            s0, r0, l0 = luts[0]
            if fuse_target:
                Zp = s0.decode(r0, cols, l0[cols], Zp_buf[:p], nt, Zo=Zo, Zs=Zs_buf[:p])
            else:
                Zp = s0.decode(r0, cols, l0[cols], Zp_buf[:p], nt)
                if tmp is not None:
                    s1, r1, l1 = luts[1]
                    Zp += s1.decode(r1, cols, l1[cols], tmp[:p], nt)
            tb = time.time()
            acc_o = None if reused_oo else acc[0]
            if cross_exact:
                prod.add_rdr(acc_o, acc[1], acc[2], Zo, Zp)
            else:
                if not fuse_target:
                    if lib is not None and Zo.flags.c_contiguous and Zp.flags.c_contiguous:
                        lib.fsg_add_f32(_build.ptr(Zo), _build.ptr(Zp),
                                        _build.ptr(Zs_buf[:p]), p * n, nt)
                    else:
                        np.add(Zo, Zp, out=Zs_buf[:p])
                prod.add_rdr(acc_o, acc[1], acc[2], Zo, Zp, Zs_buf[:p])
            t_dec += tb - ta
            t_mul += time.time() - tb
        del Zo_buf, Zp_buf, Zs_buf, tmp, prod
    if reused_oo and not cross_exact:
        acc[2] -= acc[0]
        acc[2] -= acc[1]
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


# --------------------------------------------------------------------------
# dominance GRM and matrix-free dominance / DGRM operators (bedops-backed)
# --------------------------------------------------------------------------
def _dom_lut_packed(p, poly):
    """(m, 4) float64 standardized dominance LUT for PLINK 2-bit codes:
    00 (x=2) -> -(1-p)/p, 01 (missing) -> 0, 10 (x=1) -> 1, 11 (x=0) -> -p/(1-p)."""
    m = len(p)
    tab = np.zeros((m, 4), dtype=np.float64)
    if np.any(poly):
        pp = p[poly]
        tab[poly, 0] = -(1.0 - pp) / pp
        tab[poly, 2] = 1.0
        tab[poly, 3] = -pp / (1.0 - pp)
    return np.ascontiguousarray(tab)


def _dom_dense_values(X, miss, p, poly):
    """Standardized dominance coding for dense dosages X (n, p_blk):
        w_D(x) = (-x^2 + (1 + 2p) x - 2 p^2) / (2 p (1 - p)),
    matching [-p/(1-p), 1, -(1-p)/p] at x = 0, 1, 2 and 0 where missing or monomorphic."""
    inv_v = np.zeros(len(p), dtype=np.float64)
    if np.any(poly):
        pp = p[poly]
        inv_v[poly] = 1.0 / (2.0 * pp * (1.0 - pp))
    p_safe = np.where(poly, p, 0.0)
    Z = (-X * X + (1.0 + 2.0 * p_safe) * X - 2.0 * p_safe * p_safe) * inv_v
    if miss.any():
        Z[miss] = 0.0
    if not np.all(poly):
        Z[:, ~poly] = 0.0
    return Z


def dominance(geno, *, rows=None, freq=None, with_grm=False, double=False, block_snps=None,
              ids=None, names=None, log=None, n_threads=1):
    """Standardized dominance relationship matrix K_D = Z_D Z_D' / M (Vitezica et al. 2013;
    Zhu et al. 2015; GCTA --make-grm-d), optionally paired with the additive GRM K_A = Z_A Z_A' / M.

    At each polymorphic SNP j with counted-allele frequency p_j:
        x = 0 -> -p_j / (1 - p_j),   x = 1 -> 1,   x = 2 -> -(1 - p_j) / p_j,   missing -> 0.
    Under Hardy-Weinberg equilibrium E[Z_D] = 0, Var(Z_D) = 1, Cov(Z_A, Z_D) = 0, and
    E[diag(K_D)] = 1.

    Returns a falconer.greml.GRMSet with `names=['dom']` (or `['grm', 'dom']` with
    `with_grm=True`), `wt = [M]` (or `[M, M]`), `wt_given = False`, and attributes `n_snps`,
    `freq`, `individuals`, `messages`, `timing`."""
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
    rows = _rows(rows, n_all)
    n = n_all if rows is None else len(rows)
    if n < 1:
        raise ValueError('no individuals')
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

    dom_lut = _dom_lut_packed(p, poly) if src.packed is not None else None
    add_lut = None
    if with_grm:
        sc = np.zeros(m)
        sc[poly] = 1.0 / np.sqrt(v[poly])
        add_lut = _std_lut(src, np.where(poly, 2.0 * p, 0.0), sc)
    timing = dict(frequencies=time.time() - t0)

    acc_t = np.float64 if double else np.float32
    npk = n * (n + 1) // 2
    n_mat = 2 if with_grm else 1
    say('dominance GRM%s: %d individuals, %d SNPs; %.2f GB of triangles'
        % (' + additive GRM' if with_grm else '', n, M,
           n_mat * npk * np.dtype(acc_t).itemsize / 1e9))
    acc_d = np.zeros(npk, dtype=acc_t)
    acc_a = np.zeros(npk, dtype=acc_t) if with_grm else None
    idx = np.flatnonzero(poly)
    w = int(block_snps) if block_snps else int(min(8192, max(64, _BLOCK_BYTES // (4 * n))))
    w = max(1, min(w, M))
    Zbuf = np.empty((w, n), dtype=np.float32)
    prod = _Product(n, lib, nt)
    t_dec = t_mul = 0.0
    with blas_threads(n_threads):
        for a in range(0, M, w):
            cols = idx[a:a + w]
            p_blk = len(cols)
            ta = time.time()
            if src.packed is not None:
                Zd = src.decode(rows, cols, dom_lut[cols], Zbuf[:p_blk], nt)
            else:
                X, miss = src._dense_block(rows, cols)
                Zbuf[:p_blk] = _dom_dense_values(X, miss, p[cols], np.ones(p_blk, dtype=bool)).T
                Zd = Zbuf[:p_blk]
            tb = time.time()
            prod.add(acc_d, Zd)
            tc = time.time()
            t_dec += tb - ta
            t_mul += tc - tb
            if with_grm:
                ta = time.time()
                Za = src.decode(rows, cols, add_lut[cols], Zbuf[:p_blk], nt)
                tb = time.time()
                prod.add(acc_a, Za)
                t_dec += tb - ta
                t_mul += time.time() - tb
        del Zbuf, prod
    timing.update(decode=t_dec, product=t_mul)

    mats = []
    if with_grm:
        mats.append(acc_a if acc_a.dtype == np.float32 else acc_a.astype(np.float32))
    mats.append(acc_d if acc_d.dtype == np.float32 else acc_d.astype(np.float32))
    if names is None:
        names = ['grm', 'dom'] if with_grm else ['dom']
    names = [str(x) for x in names]
    if len(names) != len(mats):
        raise ValueError('names must name each of the %d matrices' % len(mats))
    ids = _default_ids(ids, src, rows, n)
    out = _grmset_class().from_arrays(mats, wt=[float(M)] * len(mats), names=names, n_threads=nt, ids=ids)
    out.wt_given = False
    out.n_snps = np.full(len(mats), M, dtype=np.int64)
    out.alpha, out.missing, out.freq, out.pair_counts = -1.0, 'mean', p, None
    out.individuals = np.arange(n_all) if rows is None else rows
    out.messages = msgs
    timing['total'] = time.time() - t_start
    out.timing = timing
    say('done in %.1f s (decode %.1f s, product %.1f s)' % (timing['total'], t_dec, t_mul))
    return out


class DominanceOperator(object):
    """Matrix-free standardized dominance genotype operator Z_D (n individuals x m SNPs) backed
    by zero-transpose 2-bit SNP-major `falconer.bedops`.

    Uses the orthogonal dominance lookup table at allele frequency p:
        x = 0 -> -p / (1 - p),   x = 1 -> 1,   x = 2 -> -(1 - p) / p,   missing -> 0,
    so K_D = Z_D Z_D' / m_poly matches `falconer.grm.dominance`.  Implements the exact same
    operator interface as `falconer.pca.Standardized` (`matvec`, `rmatvec`, `z_zt_v`, `block`,
    `n`, `m`, `polymorphic`, `m_poly`, `trace`, `freq`, `n_obs`, `kernel`), plugging directly
    into `falconer.he_stream._streaming_fit`."""

    def __init__(self, geno, individuals=None, freq=None, n_threads=1, block_snps=None):
        self.n_threads = int(n_threads) if n_threads else available_cpus()
        self.packed = self.dense = None
        if isinstance(geno, tuple):
            if len(geno) != 2:
                raise ValueError('geno: a tuple must be (packed, n)')
            self.packed, n_all = np.ascontiguousarray(geno[0], dtype=np.uint8), int(geno[1])
        elif hasattr(geno, 'packed') and hasattr(geno, 'n'):
            self.packed, n_all = np.ascontiguousarray(geno.packed, dtype=np.uint8), int(geno.n)
        else:
            self.dense = np.asarray(geno)
            if self.dense.ndim != 2 or self.dense.dtype.kind not in 'biuf':
                raise ValueError('geno must be an (n, m) numeric dosage matrix, a falconer.geno.Bed, '
                                 'or a (packed, n) tuple')
            n_all, self.m = self.dense.shape
        if self.packed is not None:
            if self.packed.ndim != 2 or self.packed.shape[1] != (n_all + 3) // 4:
                raise ValueError('packed genotypes must be (m, ceil(n/4)) = (m, %d), got %s'
                                 % ((n_all + 3) // 4, self.packed.shape))
            self.m, self.bps = self.packed.shape
        self.n_all = n_all
        if individuals is None:
            self.rows = None
            self.individuals = np.arange(n_all, dtype=np.int64)
        else:
            r = np.asarray(individuals)
            if r.dtype == bool:
                if r.shape != (n_all,):
                    raise ValueError('individuals: a mask must have one entry per row of geno (%d)' % n_all)
                r = np.flatnonzero(r)
            r = np.ascontiguousarray(r, dtype=np.int64).reshape(-1)
            if len(r) and (r.min() < 0 or r.max() >= n_all):
                raise ValueError('individuals: row indices out of bounds')
            self.rows = None if np.array_equal(r, np.arange(n_all)) else r
            self.individuals = r
        self.n = len(self.individuals)
        if self.n == 0:
            raise ValueError('no individuals to analyze')
        self.kernel = (self.packed is not None) and _bedops.available()
        self._block = int(block_snps) if block_snps else int(min(8192, max(16, (1 << 26) // (8 * self.n))))
        self._stats(freq)

    def _stats(self, freq):
        m = self.m
        cnt = None
        if self.packed is not None:
            cnt = _bedops.counts(self.packed, self.n_all, rows=self.rows, n_threads=self.n_threads)
            nobs = cnt[:, 0] + cnt[:, 2] + cnt[:, 3]
            s = (2 * cnt[:, 0] + cnt[:, 2]).astype(np.float64)
            self.n_miss = np.ascontiguousarray(cnt[:, 1])
        else:
            nobs = np.zeros(m, dtype=np.int64)
            s = np.zeros(m, dtype=np.float64)
            for lo in range(0, m, self._block):
                hi = min(m, lo + self._block)
                g = self._raw_dense(lo, hi)
                ok = g >= 0
                nobs[lo:hi] = ok.sum(axis=0)
                s[lo:hi] = np.where(ok, g, 0.0).sum(axis=0)
            self.n_miss = self.n - nobs
        if freq is None:
            with np.errstate(divide='ignore', invalid='ignore'):
                p = s / (2.0 * nobs)
            poly = (nobs > 0) & np.isfinite(p) & (p > 0.0) & (p < 1.0)
        else:
            p = np.asarray(freq, dtype=np.float64).reshape(-1)
            if p.shape != (m,):
                raise ValueError('freq must have one entry per SNP (%d)' % m)
            poly = np.isfinite(p) & (p > 0.0) & (p < 1.0)
        self.freq, self.n_obs = p, nobs
        self.polymorphic = poly
        self.m_poly = int(poly.sum())
        self.tab = _dom_lut_packed(p, poly)
        if cnt is not None:
            ss = (cnt[:, 0] * (self.tab[:, 0] ** 2)
                  + cnt[:, 2] * (self.tab[:, 2] ** 2)
                  + cnt[:, 3] * (self.tab[:, 3] ** 2))
            self.trace = float(ss.sum()) / self.m_poly if self.m_poly else float('nan')
        else:
            tot = 0.0
            for lo in range(0, m, self._block):
                hi = min(m, lo + self._block)
                B = self.block(lo, hi)
                tot += float(np.einsum('ij,ij->', B, B))
            self.trace = tot / self.m_poly if self.m_poly else float('nan')

    def _raw_dense(self, lo, hi):
        g = self.dense[:, lo:hi].astype(np.float64)
        g[~(g >= 0)] = np.nan
        return g if self.rows is None else g[self.rows]

    def block(self, lo, hi, n_threads=None):
        """(n, hi-lo) standardized dominance columns lo..hi-1."""
        if self.packed is not None:
            nt = self.n_threads if n_threads is None else int(n_threads)
            return _bedops.decode(self.packed, self.n_all, rows=self.rows, col0=lo, p=hi - lo,
                                  lut=self.tab[lo:hi], order='ind', n_threads=nt)
        g = self._raw_dense(lo, hi)
        return _dom_dense_values(g, np.isnan(g), self.freq[lo:hi], self.polymorphic[lo:hi])

    def rmatvec(self, U):
        """Z_D' U: (m,) or (m, l) for U (n,) or (n, l)."""
        U = np.asarray(U, dtype=np.float64)
        vec = U.ndim == 1
        U2 = U[:, None] if vec else U.reshape(self.n, -1)
        if self.packed is not None:
            out = _bedops.zt_v(self.packed, self.n_all, U2, rows=self.rows, lut=self.tab,
                               n_threads=self.n_threads)
            return out[:, 0] if vec else out
        out = np.empty((self.m, U2.shape[1]), dtype=np.float64)
        for lo in range(0, self.m, self._block):
            hi = min(self.m, lo + self._block)
            out[lo:hi] = self.block(lo, hi).T @ U2
        return out[:, 0] if vec else out

    def matvec(self, V):
        """Z_D V: (n,) or (n, l) for V (m,) or (m, l)."""
        V = np.asarray(V, dtype=np.float64)
        vec = V.ndim == 1
        V2 = V[:, None] if vec else V.reshape(self.m, -1)
        if self.packed is not None:
            out = _bedops.z_u(self.packed, self.n_all, V2, rows=self.rows, lut=self.tab,
                              n_threads=self.n_threads)
            return out[:, 0] if vec else out
        out = np.zeros((self.n, V2.shape[1]), dtype=np.float64)
        for lo in range(0, self.m, self._block):
            hi = min(self.m, lo + self._block)
            out += self.block(lo, hi) @ V2[lo:hi]
        return out[:, 0] if vec else out

    def z_zt_v(self, U, scale=1.0, return_zt_v=False):
        """Fused single-pass scale * Z_D (Z_D' U) directly from SNP-major genotypes."""
        U = np.asarray(U, dtype=np.float64)
        vec = U.ndim == 1
        U2 = U[:, None] if vec else U.reshape(self.n, -1)
        if self.packed is not None:
            res = _bedops.z_zt_v(self.packed, self.n_all, U2, rows=self.rows, lut=self.tab,
                                 scale=scale, return_zt_v=return_zt_v, n_threads=self.n_threads)
            if return_zt_v:
                out, W = res
                return (out[:, 0], W[:, 0]) if vec else (out, W)
            return res[:, 0] if vec else res
        out = np.zeros((self.n, U2.shape[1]), dtype=np.float64)
        W_all = np.empty((self.m, U2.shape[1]), dtype=np.float64) if return_zt_v else None
        for lo in range(0, self.m, self._block):
            hi = min(self.m, lo + self._block)
            X = self.block(lo, hi)
            W = X.T @ U2
            if return_zt_v:
                W_all[lo:hi] = W
            out += (scale * X) @ W
        if return_zt_v:
            return (out[:, 0], W_all[:, 0]) if vec else (out, W_all)
        return out[:, 0] if vec else out


class DGRMOperator(object):
    """Matrix-free disequilibrium relationship matrix (DGRM) operator for DGREML (Zhang et al.
    2025, Nature Genetics 57:1418), backed by zero-transpose `falconer.bedops`.

    Applies the exact DGRM linear operator D V (and simultaneously the additive GRM K V) to an
    (n, L) matrix V in O(n M L) time and O(n L + M) RAM — never forming any n x n matrix:
      * method='between_chroms':  X = S^2 - sum_c S_c^2,  D = ((1 - sum_c pi_c^2) n / tr(X)) X
      * method='genome_wide':     X = S^2 - n S,          D = (n / tr(X)) X
    where S = Z Z' and S_c = Z_c Z_c' for chromosome c.  Single-SNP chromosomes are batched
    into one weighted `bedops.z_zt_v` pass (sum_j ||z_j||^2 z_j z_j' V)."""

    def __init__(self, geno, *, method='between_chroms', chrom=None, individuals=None, freq=None,
                 n_threads=1, block_snps=None):
        if method not in DGRM_METHODS:
            raise ValueError('method must be one of %s, got %r' % (DGRM_METHODS, method))
        self.method = method
        self.between = method == 'between_chroms'
        self.n_threads = int(n_threads) if n_threads else available_cpus()
        self.packed = self.dense = self.bim = None
        if isinstance(geno, tuple):
            if len(geno) != 2:
                raise ValueError('geno: a tuple must be (packed, n)')
            self.packed, n_all = np.ascontiguousarray(geno[0], dtype=np.uint8), int(geno[1])
        elif hasattr(geno, 'packed') and hasattr(geno, 'n'):
            self.packed, n_all = np.ascontiguousarray(geno.packed, dtype=np.uint8), int(geno.n)
            self.bim = getattr(geno, 'bim', None)
        else:
            self.dense = np.asarray(geno)
            if self.dense.ndim != 2 or self.dense.dtype.kind not in 'biuf':
                raise ValueError('geno must be an (n, m) numeric dosage matrix, a falconer.geno.Bed, '
                                 'or a (packed, n) tuple')
            n_all, self.m = self.dense.shape
        if self.packed is not None:
            if self.packed.ndim != 2 or self.packed.shape[1] != (n_all + 3) // 4:
                raise ValueError('packed genotypes must be (m, ceil(n/4)) = (m, %d), got %s'
                                 % ((n_all + 3) // 4, self.packed.shape))
            self.m, self.bps = self.packed.shape
        self.n_all = n_all
        if individuals is None:
            self.rows = None
            self.individuals = np.arange(n_all, dtype=np.int64)
        else:
            r = np.asarray(individuals)
            if r.dtype == bool:
                if r.shape != (n_all,):
                    raise ValueError('individuals: a mask must have one entry per row of geno (%d)' % n_all)
                r = np.flatnonzero(r)
            r = np.ascontiguousarray(r, dtype=np.int64).reshape(-1)
            if len(r) and (r.min() < 0 or r.max() >= n_all):
                raise ValueError('individuals: row indices out of bounds')
            self.rows = None if np.array_equal(r, np.arange(n_all)) else r
            self.individuals = r
        self.n = len(self.individuals)
        if self.n < 2:
            raise ValueError('a DGRM needs at least two individuals')
        self.kernel = (self.packed is not None) and _bedops.available()
        self._block = int(block_snps) if block_snps else int(min(8192, max(16, (1 << 26) // (8 * self.n))))

        # Per-SNP frequencies, standardization LUT, and SNP squared norms
        m = self.m
        if self.packed is not None:
            cnt = _bedops.counts(self.packed, self.n_all, rows=self.rows, n_threads=self.n_threads)
            nobs = cnt[:, 0] + cnt[:, 2] + cnt[:, 3]
            s = (2 * cnt[:, 0] + cnt[:, 2]).astype(np.float64)
            ss = (4 * cnt[:, 0] + cnt[:, 2]).astype(np.float64)
        else:
            nobs = np.zeros(m, dtype=np.int64)
            s = np.zeros(m, dtype=np.float64)
            ss = np.zeros(m, dtype=np.float64)
            for lo in range(0, m, self._block):
                hi = min(m, lo + self._block)
                g = self._raw_dense(lo, hi)
                ok = g >= 0
                g0 = np.where(ok, g, 0.0)
                nobs[lo:hi] = ok.sum(axis=0)
                s[lo:hi] = g0.sum(axis=0)
                ss[lo:hi] = np.einsum('ij,ij->j', g0, g0)
        if freq is None:
            with np.errstate(divide='ignore', invalid='ignore'):
                p = s / (2.0 * nobs)
            poly = (nobs > 0) & np.isfinite(p) & (p > 0.0) & (p < 1.0)
        else:
            p = np.asarray(freq, dtype=np.float64).reshape(-1)
            if p.shape != (m,):
                raise ValueError('freq must have one entry per SNP (%d)' % m)
            poly = np.isfinite(p) & (p > 0.0) & (p < 1.0)
        self.freq, self.n_obs = p, nobs
        self.polymorphic = poly
        self.m_poly = int(poly.sum())
        if self.m_poly == 0:
            raise ValueError('no polymorphic SNP')
        v = np.where(poly, 2.0 * p * (1.0 - p), 1.0)
        self.mu = np.where(poly, 2.0 * p, 0.0)
        self.inv = np.where(poly, 1.0 / np.sqrt(v), 0.0)
        tab = np.zeros((m, 4), dtype=np.float64)
        tab[:, 0] = (2.0 - self.mu) * self.inv
        tab[:, 2] = (1.0 - self.mu) * self.inv
        tab[:, 3] = -self.mu * self.inv
        self.tab = np.ascontiguousarray(tab)
        # ||z_j||^2 = inv_j^2 * (sum_called x^2 - 4 p_j sum_called x + 4 p_j^2 nobs)
        self.col_sq = np.where(poly, (ss - 2.0 * self.mu * s + (self.mu ** 2) * nobs) * (self.inv ** 2), 0.0)

        if self.between:
            if chrom is None:
                if self.bim is None:
                    raise ValueError("method='between_chroms' needs chrom= (chromosome labels of the SNPs)")
                chrom = self.bim['CHR'].to_numpy()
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
            idx = idx[np.argsort(ccode[idx], kind='stable')]
            m_c = np.bincount(ccode[idx], minlength=len(order))
            bounds = np.r_[0, np.cumsum(m_c)]
            self.chrom_order = order
            self.chrom_snps = m_c
            self.multi_chroms = [np.ascontiguousarray(idx[bounds[c]:bounds[c + 1]], dtype=np.int64)
                                 for c in range(len(order)) if m_c[c] > 1]
            singles = [idx[bounds[c]] for c in range(len(order)) if m_c[c] == 1]
            self.single_cols = np.ascontiguousarray(singles, dtype=np.int64)
            pi = m_c / float(self.m_poly)
            self.between_share = 1.0 - float(np.sum(pi * pi))
        else:
            self.chrom_order = None
            self.chrom_snps = np.array([self.m_poly], dtype=np.int64)
            self.multi_chroms = []
            self.single_cols = np.empty(0, dtype=np.int64)
            self.between_share = 1.0
        self.poly_cols = np.ascontiguousarray(np.flatnonzero(poly), dtype=np.int64)
        self.trace_scale = None
        self.diag_S = None
        self.diag_X = None

    def _raw_dense(self, lo, hi):
        g = self.dense[:, lo:hi].astype(np.float64)
        g[~(g >= 0)] = np.nan
        return g if self.rows is None else g[self.rows]

    def _decode_cols(self, cols):
        if self.packed is not None:
            return _bedops.decode(self.packed, self.n_all, rows=self.rows, cols=cols,
                                  lut=self.tab[cols], order='ind', n_threads=self.n_threads)
        g = self.dense[:, cols].astype(np.float64)
        g[~(g >= 0)] = np.nan
        if self.rows is not None:
            g = g[self.rows]
        Z = (g - self.mu[cols]) * self.inv[cols]
        Z[np.isnan(Z)] = 0.0
        return Z

    def _apply_cols(self, cols, V, weights=None, beta=0.0, out=None):
        """beta * out + Z_cols diag(weights) (Z_cols' V) for (n, L) float64 V."""
        if len(cols) == 0:
            if out is None:
                return np.zeros_like(V)
            if beta == 0.0:
                out.fill(0.0)
            elif beta != 1.0:
                out *= beta
            return out
        if self.packed is not None:
            return _bedops.z_zt_v(self.packed, self.n_all, V, rows=self.rows, cols=cols,
                                  lut=self.tab[cols], weights=weights, beta=beta, out=out,
                                  n_threads=self.n_threads)
        if out is None:
            out = np.zeros_like(V)
        elif beta == 0.0:
            out.fill(0.0)
        elif beta != 1.0:
            out *= beta
        for a in range(0, len(cols), self._block):
            b = min(len(cols), a + self._block)
            csub = cols[a:b]
            X = self._decode_cols(csub)
            W = X.T @ V
            if weights is not None:
                W *= weights[a:b, None]
            out += X @ W
        return out

    def apply_S(self, V):
        """S V = Z (Z' V) for V (n,) or (n, L)."""
        V = np.ascontiguousarray(V, dtype=np.float64)
        vec = V.ndim == 1
        V2 = V[:, None] if vec else V
        out = self._apply_cols(self.poly_cols, V2)
        return out[:, 0] if vec else out

    def apply_unscaled(self, V, return_S=False):
        """Unscaled DGRM product X V (and optionally S V) for V (n,) or (n, L):
          * between_chroms: X V = S (S V) - sum_c S_c (S_c V)
          * genome_wide:    X V = S (S V) - n S V."""
        V = np.ascontiguousarray(V, dtype=np.float64)
        vec = V.ndim == 1
        V2 = V[:, None] if vec else V
        if not self.between:
            SV = self._apply_cols(self.poly_cols, V2)
            XV = self._apply_cols(self.poly_cols, SV)
            XV -= float(self.n) * SV
        else:
            SV = np.zeros_like(V2)
            W_within = np.zeros_like(V2)
            for cols in self.multi_chroms:
                ScV = self._apply_cols(cols, V2)
                SV += ScV
                self._apply_cols(cols, ScV, beta=1.0, out=W_within)
            if len(self.single_cols):
                self._apply_cols(self.single_cols, V2, beta=1.0, out=SV)
                self._apply_cols(self.single_cols, V2, weights=self.col_sq[self.single_cols],
                                 beta=1.0, out=W_within)
            XV = self._apply_cols(self.poly_cols, SV)
            XV -= W_within
        if return_S:
            return (XV[:, 0], SV[:, 0]) if vec else (XV, SV)
        return XV[:, 0] if vec else XV

    def exact_diag_S(self):
        """Exact diag(S) = row sums of squares of Z, (n,) float64."""
        if self.diag_S is None:
            d = np.zeros(self.n, dtype=np.float64)
            cols = self.poly_cols
            for a in range(0, len(cols), self._block):
                X = self._decode_cols(cols[a:a + self._block])
                d += np.einsum('ij,ij->i', X, X)
            self.diag_S = d
        return self.diag_S

    def estimate_diag_and_trace(self, n_probes=100, seed=0):
        """Unbiased Hutchinson estimate of diag(X) and tr(X) using `n_probes` Rademacher probes,
        setting `trace_scale = between_share * n / tr(X)` and returning (diag_D, trace_scale).

        For any Rademacher z, E[(S z)_i^2 - sum_c (S_c z)_i^2] = X_ii exactly; single-SNP
        chromosomes contribute exact ||z_j||^2 z_ij^2 with zero probe noise.  Also records
        `diag_X_var` (the per-individual variance of the mean estimator across probes, so
        sum(diag_D^2) - scale^2 * sum(diag_X_var) is strictly unbiased for sum(D_ii^2))."""
        Bp = int(n_probes)
        if Bp < 1:
            raise ValueError('n_probes must be positive')
        rng = np.random.default_rng(seed)
        step = max(1, min(Bp, max(1, (1 << 24) // max(1, self.n))))
        sum_xi = np.zeros(self.n, dtype=np.float64)
        sum_xi2 = np.zeros(self.n, dtype=np.float64)
        for lo in range(0, Bp, step):
            b = min(step, Bp - lo)
            Zd = rng.integers(0, 2, size=(self.n, b)).astype(np.float64) * 2.0 - 1.0
            if not self.between:
                SZ = self._apply_cols(self.poly_cols, Zd)
                xib = SZ * SZ
            else:
                SZ = np.zeros((self.n, b), dtype=np.float64)
                wb = np.zeros((self.n, b), dtype=np.float64)
                for cols in self.multi_chroms:
                    ScZ = self._apply_cols(cols, Zd)
                    SZ += ScZ
                    wb += ScZ * ScZ
                if len(self.single_cols):
                    self._apply_cols(self.single_cols, Zd, beta=1.0, out=SZ)
                xib = SZ * SZ - wb
            sum_xi += xib.sum(axis=1)
            sum_xi2 += np.einsum('ij,ij->i', xib, xib)
        mean_xi = sum_xi / float(Bp)
        if Bp > 1:
            # Sample variance of the mean estimator: Var(mean_xi) = s^2 / Bp
            var_mean = np.maximum(0.0, (sum_xi2 / float(Bp) - mean_xi * mean_xi) / float(Bp - 1))
        else:
            var_mean = np.zeros(self.n, dtype=np.float64)
        if not self.between:
            d_x = mean_xi - float(self.n) * self.exact_diag_S()
        else:
            d_x = mean_xi
            if len(self.single_cols):
                sc = self.single_cols
                for a in range(0, len(sc), self._block):
                    sub = sc[a:a + self._block]
                    X = self._decode_cols(sub)
                    d_x -= (X * X) @ self.col_sq[sub]
        tr_x = float(d_x.sum())
        if not np.isfinite(tr_x) or abs(tr_x) <= 1e-12 * float(self.m_poly) ** 2:
            raise ValueError('DGRM normalization (the mean diagonal) is (numerically) zero')
        scale = self.between_share * float(self.n) / tr_x
        self.diag_X = d_x
        self.diag_X_var = var_mean
        self.trace_scale = scale
        return scale * d_x, scale

    def matvec(self, V, return_K=False):
        """Normalized DGRM product D V (and optionally additive K V = S V / M).
        Calls `estimate_diag_and_trace()` first if `trace_scale` has not yet been set."""
        if self.trace_scale is None:
            self.estimate_diag_and_trace()
        if return_K:
            XV, SV = self.apply_unscaled(V, return_S=True)
            return self.trace_scale * XV, SV / float(self.m_poly)
        return self.trace_scale * self.apply_unscaled(V, return_S=False)
