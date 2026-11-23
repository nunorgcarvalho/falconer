"""
A set of K dense GRMs in packed single-precision storage, and the handful of whole-set
operations REML needs.  Reads MPH (.grm.bin/.grm.iid) and GCTA (.grm.bin/.grm.id/.grm.N.bin)
binary GRMs.
"""
import os

import numpy as np

from . import kernel


def read_ids(prefix):
    if os.path.exists(prefix + '.grm.iid'):                    # MPH: one ID per line
        with open(prefix + '.grm.iid') as f:
            return [ln.rstrip('\r\n') for ln in f], 'mph'
    if os.path.exists(prefix + '.grm.id'):                     # GCTA: FID IID
        with open(prefix + '.grm.id') as f:
            return [ln.split()[1] for ln in f if ln.strip()], 'gcta'
    raise IOError('GRM files [%s (.grm.bin + .grm.iid or .grm.id)] not found.' % prefix)


def _read_floats(path, offset, count, nthreads):
    '''count float32 values starting at byte `offset`, read by several threads (pread
    releases the GIL): GRM loading is I/O bound and a single stream is slow on network
    file systems.'''
    from concurrent.futures import ThreadPoolExecutor
    out = np.empty(count, dtype=np.float32)
    mv = memoryview(out).cast('B')
    total = len(mv)
    chunk = 64 << 20
    fd = os.open(path, os.O_RDONLY)

    def work(o):
        end, pos = min(total, o + chunk), o
        while pos < end:
            k = os.preadv(fd, [mv[pos:end]], offset + pos)
            if k <= 0:
                raise IOError('unexpected end of file in %s' % path)
            pos += k

    try:
        with ThreadPoolExecutor(max(1, min(nthreads, 16))) as ex:
            list(ex.map(work, range(0, total, chunk)))
    finally:
        os.close(fd)
    return out


def _gcta_to_packed(prefix, n):
    '''GCTA stores the lower triangle row by row; convert to column-wise packed.'''
    g = np.fromfile(prefix + '.grm.bin', dtype=np.float32)
    assert len(g) == n * (n + 1) // 2
    out = np.empty_like(g)
    # element (i, j), i >= j: GCTA index i(i+1)/2 + j ; packed-column index j*n - j(j-1)/2 + i - j
    for j in range(n):
        i = np.arange(j, n, dtype=np.int64)
        out[j * n - j * (j - 1) // 2: j * n - j * (j - 1) // 2 + n - j] = g[i * (i + 1) // 2 + j]
    return out


class GRMSet(object):
    '''K GRMs restricted to (and ordered as) the analysis individuals.

    self.G[k]   packed lower triangle (float32, length n(n+1)/2), NOT yet divided by
    self.wt[k]  its normaliser (MPH stores Z Z' and sum of weights separately); every
                operation below applies the 1/wt[k] factor on the fly.
    '''

    def __init__(self, prefixes, ids, nthreads=0, log=print):
        self.lib = kernel.load()
        self.nt = nthreads or self.lib.fg_max_threads()
        self.names = list(prefixes)
        self.ids = list(ids)
        self.n = n = len(ids)
        self.G, wt = [], []
        for pfx in prefixes:
            fids, fmt = read_ids(pfx)
            n_all = len(fids)
            pos = {v: i for i, v in enumerate(fids)}
            missing = [v for v in ids if v not in pos]
            if missing:
                raise ValueError('%s not found in the GRM file [%s].' % (missing[0], pfx))
            idx = np.array([pos[v] for v in ids], dtype=np.int64)
            if fmt == 'mph':
                head = np.fromfile(pfx + '.grm.bin', dtype=np.int32, count=1)
                w = float(np.fromfile(pfx + '.grm.bin', dtype=np.float32, count=1, offset=4)[0])
                if int(head[0]) != n_all:
                    raise ValueError('Inconsistency between GRM IID file and GRM BIN file [%s].' % pfx)
                src = _read_floats(pfx + '.grm.bin', 8, n_all * (n_all + 1) // 2, self.nt)
            else:
                src = _gcta_to_packed(pfx, n_all)
                w = 1.0
            if n == n_all and np.array_equal(idx, np.arange(n)):
                g = src                                           # whole file, in order
            else:
                g = np.empty(n * (n + 1) // 2, dtype=np.float32)
                self.lib.fg_subset(kernel.ptr(src), n_all, kernel.ptr(idx), n, kernel.ptr(g), self.nt)
            del src
            self.G.append(g)
            wt.append(w)
            log('GRM [%s] has been obtained.' % pfx)
        self.K = len(self.G)
        self.wt = np.array(wt, dtype=np.float64)
        self._ptrs = kernel.ptr_array(self.G)

    def subset(self, idx):
        '''The same GRMs restricted to individuals idx (in that order), gathered in memory:
        lets many traits with different missingness share one read of the GRM files.'''
        idx = np.ascontiguousarray(idx, dtype=np.int64)
        new = GRMSet.__new__(GRMSet)
        new.lib, new.nt, new.names, new.K, new.wt = self.lib, self.nt, self.names, self.K, self.wt
        new.ids = [self.ids[i] for i in idx]
        new.n = m = len(idx)
        new.G = []
        for g in self.G:
            out = np.empty(m * (m + 1) // 2, dtype=np.float32)
            self.lib.fg_subset(kernel.ptr(g), self.n, kernel.ptr(idx), m, kernel.ptr(out), self.nt)
            new.G.append(out)
        new._ptrs = kernel.ptr_array(new.G)
        return new

    # ---- H = sum_k coef_k G_k / wt_k (+ diagonal) into an n x n lower triangle ----
    def lincomb(self, coef, H, dadd=None, full=False, scale=None):
        '''H may be a view of an n x n block of a larger column-major matrix; full=True
        also fills the upper triangle of the block; scale=d gives D (sum) D + diag.'''
        c = np.ascontiguousarray(np.asarray(coef, dtype=np.float64) / self.wt)
        d = None if dadd is None else np.ascontiguousarray(dadd, dtype=np.float64)
        sc = None if scale is None else np.ascontiguousarray(scale, dtype=np.float64)
        f = self.lib.fg_lincomb_f if H.dtype == np.float32 else self.lib.fg_lincomb_d
        f(self._ptrs, kernel.ptr(c), self.K, self.n, kernel.ptr(H), H.strides[1] // H.itemsize,
          int(full), kernel.ptr(d), kernel.ptr(sc), self.nt)

    def lincomb_multi(self, coefs, Hs, dadds):
        '''Several linear combinations in one sweep: Hs[b] = sum_k coefs[b, k] G_k / wt_k + diag.'''
        c = np.ascontiguousarray(np.asarray(coefs, dtype=np.float64) / self.wt[None, :])
        d = np.ascontiguousarray(dadds, dtype=np.float64)
        hp = kernel.ptr_array(Hs)
        self.lib.fg_lincomb_multi_f(self._ptrs, kernel.ptr(c), self.K, self.n, hp, len(Hs),
                                    kernel.ptr(d), self.nt)

    # ---- G_k x for a few vectors: one streaming pass per GRM ----
    def symv(self, k, X):
        X = np.asfortranarray(np.atleast_2d(X.T).T, dtype=np.float64)
        Y = np.empty_like(X)
        if self.lib.fg_symv(kernel.ptr(self.G[k]), self.n, kernel.ptr(X), X.shape[1],
                            1.0 / self.wt[k], kernel.ptr(Y), self.nt) != 0:
            raise MemoryError
        return Y

    # ---- G_k V for many vectors, through sgemm on unpacked column tiles ----
    def gemm(self, k, V, tile=None):
        n = self.n
        V = np.asarray(V, dtype=np.float32)
        Y = np.zeros(V.shape, dtype=np.float32)
        if tile is None:
            tile = max(256, min(4096, (1 << 28) // max(n, 1)))    # ~1 GB tile buffer
        T = np.empty((n, tile), dtype=np.float32, order='F')
        d = self.diag(k) * self.wt[k]
        for j0 in range(0, n, tile):
            j1 = min(n, j0 + tile)
            Tv = T.reshape(-1, order='F')[:(n - j0) * (j1 - j0)].reshape((n - j0, j1 - j0), order='F')
            self.lib.fg_unpack_tile(kernel.ptr(self.G[k]), n, j0, j1, kernel.ptr(Tv), self.nt)
            Y[j0:] += Tv @ V[j0:j1]                                # columns j0..j1 times their rows
            Y[j0:j1] += Tv.T @ V[j0:] - d[j0:j1, None].astype(np.float32) * V[j0:j1]
        Y *= np.float32(1.0 / self.wt[k])
        return Y

    def columns(self, k, idx):
        '''Columns idx of GRM k as a dense n x len(idx) array (normalised).'''
        idx = np.ascontiguousarray(idx, dtype=np.int64)
        out = np.empty((self.n, len(idx)), dtype=np.float32, order='F')
        self.lib.fg_cols(kernel.ptr(self.G[k]), self.n, kernel.ptr(idx), len(idx), kernel.ptr(out), self.nt)
        out *= np.float32(1.0 / self.wt[k])
        return out

    def gram(self, w=None, product=False):
        '''S[a, b] = tr(G_a G_b) (normalised GRMs), all pairs in one cache-blocked sweep;
        with weights, tr(G_a diag(w) G_b), or with product=True tr(G_a diag(w) G_b diag(w)).'''
        S = np.zeros((self.K, self.K))
        w = None if w is None else np.ascontiguousarray(w, dtype=np.float64)
        if self.lib.fg_gram(self._ptrs, self.K, self.n, kernel.ptr(w), int(product), kernel.ptr(S),
                            self.nt) != 0:
            raise MemoryError
        return S / np.outer(self.wt, self.wt)

    def diag(self, k):
        d = np.empty(self.n, dtype=np.float64)
        self.lib.fg_diag(kernel.ptr(self.G[k]), self.n, 1.0 / self.wt[k], kernel.ptr(d))
        return d

    def trdot(self, k, A):
        '''sum_ij A_ij G_k,ij / wt_k for a symmetric n x n block A (lower triangle valid;
        may be a view into a larger column-major matrix).'''
        f = self.lib.fg_trdot_f if A.dtype == np.float32 else self.lib.fg_trdot_d
        return f(kernel.ptr(A), A.strides[1] // A.itemsize, kernel.ptr(self.G[k]), self.n,
                 self.nt) / self.wt[k]

    def trdot_gen(self, k, M):
        '''sum_ab M_ab G_k,ab / wt_k for a general n x n block M (view into a column-major
        matrix).'''
        f = self.lib.fg_trdot_gen_f if M.dtype == np.float32 else self.lib.fg_trdot_gen_d
        return f(kernel.ptr(M), M.strides[1] // M.itemsize, kernel.ptr(self.G[k]), self.n,
                 self.nt) / self.wt[k]


class DiagGRM(object):
    '''One GRM in the basis of its own eigenvectors: a diagonal matrix.  Offers the
    operations of GRMSet that the model uses, each O(n).'''

    def __init__(self, evals, wt, names):
        self.s = np.asarray(evals, dtype=np.float64)
        self.n, self.K = len(self.s), 1
        self.wt, self.names = np.asarray(wt, dtype=np.float64), list(names)

    def symv(self, k, X):
        X = np.asarray(X, dtype=np.float64)
        return self.s[:, None] * (X if X.ndim == 2 else X[:, None])

    gemm = symv

    def gram(self, w=None):
        return np.array([[np.sum(self.s ** 2 * (1.0 if w is None else w))]])

    def diag(self, k):
        return self.s.copy()


def eigen(grms, double=False):
    '''Eigendecomposition G = U diag(s) U' of the (single) GRM of a GRMSet.'''
    from . import linalg
    n = grms.n
    A = np.empty((n, n), dtype=np.float64 if double else np.float32, order='F')
    grms.lincomb([1.0], A)
    s = linalg.syevd(A)
    return A, s.astype(np.float64)
