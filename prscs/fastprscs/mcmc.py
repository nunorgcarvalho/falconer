"""
LD preprocessing and the sampler driver.

`LDReader.load` does what PRS-CS's parse_ldblk does to every LD block (subset to the matched
SNPs, flip signs, replace the block by the average of itself and its SVD reconstruction
V' S V, which removes negative eigenvalues).  The SVD step runs on the kernel's threads with
the same LAPACK / BLAS calls SciPy and NumPy would make (`psd_block` is the SciPy version of
the same step, used for blocks whose SVD fails and as the reference in the tests), so the
matrices are bit-identical.

`run` turns (trait, chromosome, phi) combinations into chains and hands them to the C pool.
"""
import ctypes
import sys
import time

import numpy as np
from scipy import linalg

from . import kernel


class LD(object):
    """Processed LD blocks of one chromosome for one set of matched SNPs."""

    def __init__(self, blocks, sizes, factors=None, dres=None, ranks=None, want_f32=True,
                 ld_var_keep=1.0, keep_dense=True):
        self.block_sizes = [int(b.shape[0]) for b in blocks]
        self.blocks = list(blocks)            # C-contiguous float64 m x m arrays (None if released for low-rank Woodbury)
        self.sizes = sizes                    # PRS-CS's blk_size (zeros included)
        self.bs = np.zeros(len(blocks) + 1, dtype=np.int64)
        self.bs[1:] = np.cumsum(self.block_sizes)
        self.p = int(self.bs[-1])
        self.ranks = list(self.block_sizes) if ranks is None else [int(r) for r in ranks]
        self.ld_var_keep = float(ld_var_keep)
        self.has_dense = True
        self.n_woodbury = 0
        L = kernel.lib()
        self._L = L
        self.handles = (ctypes.c_void_p * max(len(blocks), 1))()
        nbytes = 0
        for k, b in enumerate(blocks):
            m_k = self.block_sizes[k]
            r_k = self.ranks[k]
            bptr = factors[k] if (factors is not None and factors[k]) else None
            drptr = dres[k] if (dres is not None and dres[k]) else None
            if bptr is not None:
                self.n_woodbury += 1
            if bptr is not None and not keep_dense:
                self.handles[k] = L.fp_ld_new_lr(m_k, None, bptr, drptr, r_k, 0)
                self.blocks[k] = None
                self.has_dense = False
                # C holds Bd (8*m*r), Bf (4*m*r), diag0 (8*m), and optional d_res (8*m)
                nbytes += 12 * m_k * r_k + (16 if drptr is not None else 8) * m_k
            else:
                self.handles[k] = L.fp_ld_new_lr(m_k, kernel.dptr(b), bptr, drptr, r_k,
                                                 1 if want_f32 else 0)
                nbytes += b.nbytes + 8 * m_k
                if bptr is not None:
                    nbytes += 12 * m_k * r_k + (8 * m_k if drptr is not None else 0)
                elif want_f32:
                    nbytes += 4 * m_k * m_k
        self.nbytes = int(nbytes)

    def close(self):
        if self.blocks is not None:
            for k in range(len(self.blocks)):
                self._L.fp_ld_free(self.handles[k])
            self.blocks = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def psd_block(ld, fallback=True, method='svd', ld_var_keep=1.0):
    """PSD projection of a symmetric LD block.

    method='eigh': exact eigendecomposition Q_+ Lambda_+ Q_+' (mathematically identical to
    (R + V' S V)/2 for symmetric R, 3-5x faster than SVD).  When ld_var_keep < 1.0, retains
    top eigenvectors explaining ld_var_keep of positive variance plus exact diagonal residual
    d_res = max(0, diag(D_psd) - rowSums(B_r^2)).
    method='svd' (default for direct legacy calls / tests): PRS-CS's (R + V' S V)/2 via
    LAPACK gesdd with optional gesvd fallback."""
    if method == 'eigh':
        sym = 0.5 * (ld + ld.T)
        w, q = linalg.eigh(sym, driver='evd')
        tol = 1e-12 * max(float(w[-1]) if len(w) else 0.0, 1.0)
        keep_pos = w > tol
        if not np.any(keep_pos):
            return np.zeros_like(ld), False
        w_pos = w[keep_pos]
        q_pos = q[:, keep_pos]
        if ld_var_keep < 1.0:
            s_pos = float(w_pos.sum())
            cs = np.cumsum(w_pos[::-1])
            r = int(np.searchsorted(cs, ld_var_keep * s_pos, side='left')) + 1
            r = min(r, len(w_pos))
            k0 = len(w_pos) - r
            B = q_pos[:, k0:] * np.sqrt(w_pos[k0:])[None, :]
            D = B @ B.T
            if k0 > 0:
                d_res = np.maximum(0.0, (q_pos[:, :k0] ** 2) @ w_pos[:k0])
                D[np.diag_indices_from(D)] += d_res
        else:
            B = q_pos * np.sqrt(w_pos)[None, :]
            D = B @ B.T
        return 0.5 * (D + D.T), False
    try:
        _, s, v = linalg.svd(ld)
    except linalg.LinAlgError:
        if not fallback:
            raise
        _, s, v = linalg.svd(ld, lapack_driver='gesvd')
        fell_back = True
    else:
        fell_back = False
    h = np.dot(v.T, np.multiply(s[:, None], v, order='C'))
    return (ld + h) / 2, fell_back


class LDReader(object):
    """ldblk_<tag>_chr<N>.hdf5 files of a reference panel."""

    def __init__(self, ref):
        self.ref = ref
        self._snplists = {}

    def snplists(self, chrom):
        if chrom not in self._snplists:
            import h5py
            with h5py.File(self.ref.hdf5(chrom), 'r') as hdf:
                n_blk = len(hdf)
                self._snplists[chrom] = [
                    [bb.decode('UTF-8') for bb in list(hdf['blk_' + str(blk)]['snplist'])]
                    for blk in range(1, n_blk + 1)]
        return self._snplists[chrom]

    def plan(self, chrom, sst_dict):
        """Per block: indices of the matched SNPs and their flips (positional, as in PRS-CS)."""
        snps = set(sst_dict['SNP'])
        flp = sst_dict['FLP']
        plan, sizes, mm = [], [], 0
        for blk, names in enumerate(self.snplists(chrom)):
            idx = [ii for ii, snp in enumerate(names) if snp in snps]
            sizes.append(len(idx))
            if idx:
                if mm + len(idx) > len(flp):
                    raise ValueError('chromosome %d: the LD blocks contain more matched SNPs than the '
                                     'summary statistics (duplicate ids in the LD panel?)' % chrom)
                plan.append((blk + 1, idx, len(names), flp[mm:mm + len(idx)],
                             [names[i] for i in idx]))
                mm += len(idx)
        if mm != len(flp):
            raise ValueError('chromosome %d: %d matched SNPs are in snpinfo but in no LD block (PRS-CS '
                             'stops with a division by zero in this case)' % (chrom, len(flp) - mm))
        order_ok = [s for t in plan for s in t[4]] == list(sst_dict['SNP'])
        return plan, sizes, order_ok

    def load(self, chrom, sst_dict, n_threads=1, svd_fallback=True, use_kernel=True,
             psd_method='eigh', ld_var_keep=1.0):
        return self.load_many(chrom, [sst_dict], n_threads=n_threads, svd_fallback=svd_fallback,
                              use_kernel=use_kernel, psd_method=psd_method,
                              ld_var_keep=ld_var_keep)[0]

    def load_many(self, chrom, sst_dicts, n_threads=1, svd_fallback=True, use_kernel=True,
                  psd_method='eigh', ld_var_keep=1.0):
        """Load chromosome `chrom` LD blocks ONCE from HDF5 for all traits in `sst_dicts`.
        Traits with identical (SNP, FLP) share one LD object; traits with distinct subsets
        still read each HDF5 block dataset from disk only once."""
        import h5py
        unique_keys = {}
        key_for_trait = []
        plans = {}
        for sd in sst_dicts:
            key = (tuple(sd['SNP']), tuple(sd['FLP']))
            key_for_trait.append(key)
            if key not in unique_keys:
                plan, sizes, order_ok = self.plan(chrom, sd)
                if not order_ok:
                    sys.stderr.write('WARNING: chromosome %d: SNP order in the LD blocks differs from snpinfo; '
                                     'PRS-CS pairs them by position, and so does this run\n' % chrom)
                unique_keys[key] = (plan, sizes)
                plans[key] = {blk: (idx, m_all, flip) for blk, idx, m_all, flip, _ in plan}

        # Read each HDF5 block once across all unique SNP subsets
        need_blks = sorted({blk for pm in plans.values() for blk in pm})
        blocks_by_key = {key: [] for key in unique_keys}
        blk_nums_by_key = {key: [] for key in unique_keys}
        with h5py.File(self.ref.hdf5(chrom), 'r') as hdf:
            for blk in need_blks:
                raw = np.array(hdf['blk_' + str(blk)]['ldblk'])
                for key, pm in plans.items():
                    if blk not in pm:
                        continue
                    idx, m_all, flip = pm[blk]
                    if len(idx) == m_all and raw.dtype == np.float64 and all(f == 1 for f in flip):
                        ld = raw.copy() if len(unique_keys) > 1 else raw
                    else:
                        ld = raw[np.ix_(idx, idx)] * np.outer(flip, flip)
                    blocks_by_key[key].append(np.ascontiguousarray(ld, dtype=np.float64))
                    blk_nums_by_key[key].append(blk)
                del raw

        ld_by_key = {}
        keep_dense = (float(ld_var_keep) >= 1.0)
        for key, (plan, sizes) in unique_keys.items():
            blocks = blocks_by_key[key]
            fell, factors, dres, ranks = project_blocks(
                blocks, n_threads, svd_fallback, use_kernel, method=psd_method,
                return_factors=True, return_dres=True, ld_var_keep=ld_var_keep,
                reconstruct_dense=keep_dense)
            fell_blks = [blk_nums_by_key[key][k] for k in fell]
            if fell_blks:
                sys.stderr.write('WARNING: chromosome %d: the SVD of LD block%s %s did not converge with LAPACK gesdd '
                                 '(PRS-CS stops with "SVD did not converge"); gesvd was used instead '
                                 '(--svd_fallback=FALSE reproduces the stop)\n'
                                 % (chrom, 's' if len(fell_blks) > 1 else '',
                                    ','.join(str(x) for x in sorted(fell_blks))))
            ld = LD(blocks, sizes, factors=factors, dres=dres, ranks=ranks,
                    want_f32=(psd_method == 'eigh'), ld_var_keep=ld_var_keep,
                    keep_dense=keep_dense)
            ld.svd_fallback_blocks = sorted(fell_blks)
            ld_by_key[key] = ld
        return [ld_by_key[k] for k in key_for_trait]


def project_blocks(blocks, n_threads=1, svd_fallback=True, use_kernel=True, method='eigh',
                   return_factors=False, return_dres=False, ld_var_keep=1.0, reconstruct_dense=True):
    """PSD projection of every block of `blocks` (list of C-contiguous float64 square arrays,
    replaced in place when reconstruct_dense=True).

    method='eigh' (default): LAPACK dsyevd in C, keeping exact positive-eigenvalue factor
    B = Q_+ Lambda_+^{1/2} (and diagonal residual d_res when ld_var_keep < 1.0) for Woodbury.
    method='svd': legacy PRS-CS (R + V' S V)/2 via dgesdd with optional gesvd fallback."""
    ld_var_keep = float(ld_var_keep)
    if not (0.0 < ld_var_keep <= 1.0):
        raise ValueError('ld_var_keep must lie in (0, 1], got %r' % (ld_var_keep,))
    todo = list(range(len(blocks)))
    fell = []
    factors = [None] * len(blocks)
    dres = [None] * len(blocks)
    ranks = [b.shape[0] for b in blocks]
    L = kernel.lib()
    with kernel.serial_blas():
        if method == 'eigh' and use_kernel and kernel.status.get('psd_eigh_c') and blocks:
            order = sorted(todo, key=lambda k: -blocks[k].shape[0])
            n = len(order)
            ms = np.array([blocks[k].shape[0] for k in order], dtype=np.int64)
            ptrs = (kernel.c_double_p * n)(*[kernel.dptr(blocks[k]) for k in order])
            b_out = (ctypes.c_void_p * n)() if return_factors else None
            dr_out = (ctypes.c_void_p * n)() if (return_factors and return_dres) else None
            rk = np.zeros(n, dtype=np.int64)
            st = np.full(n, -9, dtype=np.int32)
            need = 8.0 * (3.0 * ms.astype(float) ** 2 + 6.0 * ms)
            budget = float(max(need.max(), (2.0 if n_threads > 1 else 0.0) * sum(b.nbytes for b in blocks)))
            if ld_var_keep >= 1.0 and reconstruct_dense:
                L.fp_psd_eigh_blocks(n, ptrs, ms.ctypes.data_as(kernel.c_int64_p), b_out,
                                     rk.ctypes.data_as(kernel.c_int64_p), st.ctypes.data_as(kernel.c_int32_p),
                                     int(n_threads), budget)
            else:
                L.fp_psd_eigh_blocks_lr(n, ptrs, ms.ctypes.data_as(kernel.c_int64_p), b_out, dr_out,
                                        rk.ctypes.data_as(kernel.c_int64_p), st.ctypes.data_as(kernel.c_int32_p),
                                        int(n_threads), budget, ld_var_keep, 1 if reconstruct_dense else 0)
            if (st == -1).any():
                raise ValueError('array must not contain infs or NaNs')
            todo = []
            for i in range(n):
                k = order[i]
                if st[i] == 0:
                    ranks[k] = int(rk[i])
                    if return_factors:
                        factors[k] = b_out[i]
                    if return_factors and return_dres:
                        dres[k] = dr_out[i]
                else:
                    todo.append(k)
        elif method == 'svd' and use_kernel and kernel.status.get('psd_c') and blocks:
            order = sorted(todo, key=lambda k: -blocks[k].shape[0])
            n = len(order)
            ms = np.array([blocks[k].shape[0] for k in order], dtype=np.int64)
            lw = np.array([_gesdd_lwork(int(m)) for m in ms], dtype=np.int64)
            ptrs = (kernel.c_double_p * n)(*[kernel.dptr(blocks[k]) for k in order])
            st = np.full(n, -9, dtype=np.int32)
            need = 8.0 * (3.0 * ms.astype(float) ** 2 + lw + 9.0 * ms)
            budget = float(max(need.max(), (2.0 if n_threads > 1 else 0.0) * sum(b.nbytes for b in blocks)))
            L.fp_psd_blocks(n, ptrs, ms.ctypes.data_as(kernel.c_int64_p), lw.ctypes.data_as(kernel.c_int64_p),
                            st.ctypes.data_as(kernel.c_int32_p), int(n_threads), budget)
            if (st == -1).any():
                raise ValueError('array must not contain infs or NaNs')
            todo = [order[i] for i in range(n) if st[i] != 0]
        for k in todo:
            blocks[k], fb = psd_block(blocks[k], svd_fallback, method=method, ld_var_keep=ld_var_keep)
            blocks[k] = np.ascontiguousarray(blocks[k])
            if fb:
                fell.append(k)
    if return_factors and return_dres:
        return fell, factors, dres, ranks
    if return_factors:
        return fell, factors, ranks
    return fell


_LWORK = {}


def _gesdd_lwork(m):
    """The workspace size scipy.linalg.svd passes to dgesdd for an m x m matrix."""
    if m not in _LWORK:
        from scipy.linalg import lapack
        fn, = lapack.get_lapack_funcs(('gesdd_lwork',), (np.empty((1, 1)),), ilp64='preferred')
        _LWORK[m] = int(lapack._compute_lwork(fn, m, m, compute_uv=True, full_matrices=True))
    return _LWORK[m]


class Chain(object):
    """One Gibbs chain: a trait on a chromosome for one value of phi."""

    def __init__(self, ld, beta_mrg, n, a=1, b=0.5, phi=None, n_iter=1000, n_burnin=500, thin=5,
                 seed=None, write_pst=False, count_kept=False, label=None, linalg='fast',
                 rao_blackwell='auto', legacy_rng=None):
        self.ld, self.n, self.a, self.b = ld, n, a, b
        self.phi_updt = phi is None
        self.phi0 = 1.0 if phi is None else phi
        self.n_iter, self.n_burnin, self.thin = n_iter, n_burnin, thin
        self.seed, self.label = seed, label
        self.p = ld.p
        if thin == 0:
            raise ZeroDivisionError('--thin must not be 0')
        self.beta_mrg = np.ascontiguousarray(beta_mrg, dtype=np.float64)
        if len(self.beta_mrg) != self.p:
            raise ValueError('beta and LD sizes differ')
        self.n_kept = len([i for i in range(n_burnin + 1, n_iter + 1) if i % thin == 0])
        self.n_pst = int((n_iter - n_burnin) / thin)              # PRS-CS's divisor
        self.n_div = self.n_kept if count_kept else self.n_pst
        self.n_store = (self.n_div if write_pst else 0)
        self.beta_est = np.zeros(self.p)
        self.psi_est = np.zeros(self.p)
        self.beta_pst = np.zeros((self.p, max(self.n_store, 1))) if write_pst else None
        self.rs = np.random.RandomState(seed)                     # == np.random.seed(seed)
        st = self.rs.get_state(legacy=True)
        key = np.ascontiguousarray(st[1], dtype=np.uint32)
        L = kernel.lib()
        self._L = L
        n_div = float(self.n_div)
        self.h = L.fp_chain_new(
            self.p, len(ld.blocks), ld.bs.ctypes.data_as(kernel.c_int64_p), ld.handles,
            kernel.dptr(self.beta_mrg), float(a), float(b), float(self.phi0), int(self.phi_updt),
            float(n), n_iter, n_burnin, thin, n_div, self.n_store,
            key.ctypes.data_as(kernel.c_uint32_p), int(st[2]), int(st[3]), float(st[4]),
            kernel.dptr(self.beta_est), kernel.dptr(self.psi_est),
            kernel.dptr(self.beta_pst) if write_pst else None)
        if linalg not in ('exact', 'fast'):
            raise ValueError("linalg must be 'exact' or 'fast'")
        if linalg == 'exact' and not getattr(ld, 'has_dense', True):
            raise ValueError("linalg='exact' requires dense LD blocks (use ld_var_keep=1.0 or linalg='fast')")
        self.linalg = linalg
        if linalg == 'fast':
            L.fp_chain_set(self.h, 5, 64.0)
            use_legacy = False if legacy_rng is None else bool(legacy_rng)
            if use_legacy and not getattr(ld, 'has_dense', True):
                raise ValueError('legacy_rng=True requires dense LD blocks (ld_var_keep=1.0)')
            use_rb = (not write_pst) if rao_blackwell == 'auto' else bool(rao_blackwell)
        else:
            use_legacy = True if legacy_rng is None else bool(legacy_rng)
            use_rb = False if rao_blackwell == 'auto' else bool(rao_blackwell)
        self.legacy_rng = use_legacy
        self.rao_blackwell = use_rb
        L.fp_chain_set(self.h, 6, 1.0 if use_rb else 0.0)
        L.fp_chain_set(self.h, 7, 1.0 if use_legacy else 0.0)
        self.sigma_est = self.phi_est = None
        self.info = None

    def _view(self, what, n):
        return np.ctypeslib.as_array(self._L.fp_chain_ptr(self.h, what), shape=(max(n, 1),))[:n]

    def collect(self):
        out = np.zeros(11)
        self._L.fp_chain_get(self.h, kernel.dptr(out))
        self.sigma_est, self.phi_est = float(out[0]), float(out[1])
        self.info = {'err': int(out[4]), 'blk': int(out[5]), 'lapack_info': int(out[6]),
                     'gig_draws': int(out[7]), 'gig_trials': int(out[8])}
        return self.info

    def check(self):
        info = self.info if self.info is not None else self.collect()
        if info['err'] == 1:
            raise linalg.LinAlgError('%s%d-th leading minor of the array is not positive definite '
                                     '(LD block %d)' % (self._lab(), info['lapack_info'], info['blk'] + 1))
        if info['err'] == 2:
            raise linalg.LinAlgError('%ssingular matrix: resolution failed at diagonal %d'
                                     % (self._lab(), info['lapack_info'] - 1))
        if info['err'] == 3:
            raise IndexError('%sindex %d is out of bounds for axis 1 with size %d (PRS-CS keeps '
                             'int((n_iter-n_burnin)/thin) = %d posterior samples but %d iterations '
                             'qualify; use --count_kept=TRUE)' % (self._lab(), self.n_store, self.n_store,
                                                                  self.n_pst, self.n_kept))

    def _lab(self):
        return '' if self.label is None else '[%s] ' % (self.label,)

    def close(self):
        if self.h is not None:
            self._L.fp_chain_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _run_numpy_stream(ch, n_threads, verbose):
    """The same chain with the normal and gamma variates drawn by NumPy itself (used when the
    kernel's copies of NumPy's generators are not bit-identical on this platform).  The uniform
    draws of the GIG sampler still continue the MT19937 state inside the kernel."""
    L, h, rs, p = ch._L, ch.h, ch.rs, ch.p
    z, gd = ch._view(3, p), ch._view(4, p)
    key = np.zeros(624, dtype=np.uint32)
    st2 = (ctypes.c_int32 * 2)()
    for itr in range(1, ch.n_iter + 1):
        if verbose and itr % 100 == 0:
            print('--- iter-' + str(itr) + ' ---')
            sys.stdout.flush()
        z[:] = rs.standard_normal(p)
        if L.fp_step_blocks(h, n_threads):
            break
        L.fp_chain_set(h, 0, float(rs.standard_gamma((ch.n + p) / 2.0)))
        gd[:] = rs.standard_gamma(ch.a + ch.b, p)
        st = rs.get_state(legacy=True)
        key[:] = st[1]
        st2[0] = int(st[2])
        L.fp_chain_rng(h, 1, key.ctypes.data_as(kernel.c_uint32_p), st2)
        L.fp_step_a(h)
        L.fp_chain_rng(h, 0, key.ctypes.data_as(kernel.c_uint32_p), st2)
        rs.set_state(('MT19937', key, int(st2[0]), st[3], st[4]))
        if ch.phi_updt:
            L.fp_chain_set(h, 1, float(rs.standard_gamma(1.0)))
            L.fp_chain_set(h, 2, float(rs.standard_gamma(p * ch.b + 0.5)))
        L.fp_step_b(h)


def run(chains, n_threads=1, verbose=0, stream='auto'):
    """Run chains to completion.  stream: 'c' (everything in the kernel), 'numpy' (normals and
    gammas from NumPy), 'auto' (the kernel if it reproduces NumPy's stream on this machine)."""
    L = kernel.lib()
    st = kernel.check()
    if stream == 'auto':
        stream = 'c' if st['rng_exact'] else 'numpy'
    if stream == 'numpy' and not all(getattr(ch.ld, 'has_dense', True) for ch in chains):
        # the NumPy stream runs the legacy-RNG block update, which needs the dense LD blocks
        raise ValueError("stream='numpy' requires dense LD blocks (ld_var_keep=1.0)"
                         + ('' if st['rng_exact'] else "; the kernel's RNG is not exact on this "
                            "platform, so use dense LD blocks here"))
    t0 = time.time()
    for i, ch in enumerate(chains):
        L.fp_chain_set(ch.h, 3, float(verbose))
        L.fp_chain_set(ch.h, 4, float(i + 1))
    sys.stdout.flush()
    with kernel.serial_blas():
        if stream == 'c':
            hs = (ctypes.c_void_p * len(chains))(*[ch.h for ch in chains])
            L.fp_run(hs, len(chains), int(n_threads))
        else:
            for ch in chains:
                L.fp_chain_set(ch.h, 7, 1.0)  # numpy stream supplies z and gdelta externally
                _run_numpy_stream(ch, int(n_threads), verbose)
    for ch in chains:
        ch.collect()
    return {'stream': stream, 'seconds': time.time() - t0}


def allele_scale(maf):
    """sqrt(2 MAF (1 - MAF)): the genotype SD under Hardy-Weinberg equilibrium, by which PRS-CS
    divides a posterior mean per standardized genotype to get one per allele copy."""
    return np.sqrt(2.0 * maf * (1.0 - maf))


def write_chain(ch, sst_dict, chrom, out_dir, beta_std=False, write_psi=False, write_pst=False):
    """PRS-CS's output files (same names, same formatting)."""
    a, b = ch.a, ch.b
    maf = np.array(sst_dict['MAF'], dtype=np.float64)
    beta_est = ch.beta_est
    beta_pst = ch.beta_pst
    if not beta_std:
        with np.errstate(divide='ignore', invalid='ignore'):
            sc = allele_scale(maf)
            beta_est = beta_est / sc
            if write_pst:
                beta_pst = beta_pst / sc[:, None]

    if ch.phi_updt:
        tag = 'a%d_b%.1f_phiauto_chr%d.txt' % (a, b, chrom)
    else:
        tag = 'a%d_b%.1f_phi%1.0e_chr%d.txt' % (a, b, ch.phi0, chrom)
    eff_file = out_dir + '_pst_eff_' + tag
    with open(eff_file, 'w') as ff:
        if write_pst:
            fmt = '%d\t%s\t%d\t%s\t%s' + '\t%.6e' * ch.n_store + '\n'
            ff.write(''.join([fmt % ((chrom, snp, bp, a1, a2) + tuple(row[:ch.n_store])) for snp, bp, a1, a2, row
                              in zip(sst_dict['SNP'], sst_dict['BP'], sst_dict['A1'], sst_dict['A2'],
                                     beta_pst.tolist())]))
        else:
            ff.write(''.join(['%d\t%s\t%d\t%s\t%s\t%.6e\n' % (chrom, snp, bp, a1, a2, beta) for snp, bp, a1, a2, beta
                              in zip(sst_dict['SNP'], sst_dict['BP'], sst_dict['A1'], sst_dict['A2'],
                                     beta_est.tolist())]))
    files = [eff_file]
    if write_psi:
        psi_file = out_dir + '_pst_psi_' + tag
        with open(psi_file, 'w') as ff:
            ff.write(''.join(['%s\t%.6e\n' % (snp, psi) for snp, psi in zip(sst_dict['SNP'], ch.psi_est.tolist())]))
        files.append(psi_file)
    return files
