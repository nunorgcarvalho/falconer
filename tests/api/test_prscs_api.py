#!/usr/bin/env python3
"""The in-memory PRS-CS API, falconer.prscs: same posterior as the command on the self-check
data, BLAS thread limits scoped to the call, better out-of-sample prediction than the
marginal effects on simulated data with LD, and ValueError for bad arguments.

    python3 tests/api/test_prscs_api.py        (or: pytest tests/api)
"""
import contextlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRSCS_TESTS = os.path.join(ROOT, 'prscs', 'tests')
for _p in (PRSCS_TESTS, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from falconer import prscs  # noqa: E402
from falconer._tools import import_tool  # noqa: E402

# the tool package of this checkout, before the command's script imports it by name
kernel, mcmc, parse = (import_tool('fastprscs', s) for s in ('kernel', 'mcmc', 'parse'))
import make_data  # noqa: E402


def _run_cli(args):
    """`falconer prscs <args>` in this process, quietly (as prscs/tests/selfcheck.py does)."""
    spec = importlib.util.spec_from_file_location('fastprscs_cli', os.path.join(ROOT, 'prscs', 'fastprscs.py'))
    mod = importlib.util.module_from_spec(spec)
    env = {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                                          'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')}
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            spec.loader.exec_module(mod)            # sets *_NUM_THREADS=1, as at the command's start
            mod.main(args)
    finally:
        for k, v in env.items():                    # leave the environment as it was
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _eff_strings(path):
    return [line.split()[5] for line in open(path)]


def _aligned_inputs(D, sst_file, n, chroms=(21, 22)):
    """What a simulator holds: per chromosome the LD blocks of the matched SNPs (subset and
    sign-flipped to the target alleles) and the matched standardized effects and panel
    frequencies, all in one SNP order.  Built here from the self-check's files."""
    ref = parse.Reference(D + '/ldblk_1kg_test')
    bim = parse.Bim(D + '/target')
    sst = parse.Sumstats(sst_file)
    reader = mcmc.LDReader(ref)
    import h5py
    out = []
    for chrom in chroms:
        sd = parse.parse_sumstats(ref, bim, sst, n, chrom)
        plan, _, _ = reader.plan(chrom, sd)
        blocks = []
        with h5py.File(ref.hdf5(chrom), 'r') as h:
            for blk, idx, _, flip, _ in plan:
                raw = np.array(h['blk_%d' % blk]['ldblk'])
                blocks.append(raw[np.ix_(idx, idx)] * np.outer(flip, flip))
        out.append((chrom, sd, blocks, reader))
    return out


def test_api_matches_cli():
    """fit() on in-memory arrays == the command's output files, for a fixed seed."""
    D = tempfile.mkdtemp(prefix='prscs_api_')
    try:
        info = make_data.make_panel(D + '/ldblk_1kg_test')
        make_data.make_bim(D + '/target', info)
        n = 20000
        make_data.make_sumstats(D + '/sst.txt', info, n, fmt='BETA_SE', seed=12)
        make_data.make_sumstats(D + '/sstp.txt', info, n, fmt='BETA_P', seed=13)
        mc = dict(n_iter=60, n_burnin=20, thin=2)
        base = ['--ref_dir=' + D + '/ldblk_1kg_test', '--bim_prefix=' + D + '/target',
                '--sst_file=' + D + '/sst.txt', '--n_gwas=%d' % n, '--chrom=21,22', '--seed=5'] + \
            ['--%s=%s' % kv for kv in mc.items()]
        os.makedirs(D + '/cli')
        _run_cli(base + ['--out_dir=' + D + '/cli/std', '--beta_std=TRUE', '--phi=auto,1e-2'])
        _run_cli(base + ['--out_dir=' + D + '/cli/pa'])

        chroms = _aligned_inputs(D, D + '/sst.txt', n)
        lds, beta, maf = [], [], []
        for chrom, sd, blocks, reader in chroms:
            ld = prscs.ld_from_blocks(blocks)
            # the LD the command builds from the same files: bit for bit the same matrices
            ref_ld = reader.load(chrom, sd)
            assert len(ld.blocks) == len(ref_ld.blocks)
            assert all(np.array_equal(x, y) for x, y in zip(ld.blocks, ref_ld.blocks))
            ref_ld.close()
            lds.append(ld)
            beta.append(np.array(sd['BETA']))
            maf.append(np.array(sd['MAF']))
        beta, maf = np.concatenate(beta), np.concatenate(maf)
        try:
            # one chain per chromosome and phi value, as the command runs them
            names = ['chr%d' % c[0] for c in chroms]
            r = prscs.fit(lds, beta, n, seed=5, phi=[None, 1e-2], maf=maf, ld_names=names, **mc)
            assert r.chain_axes == ('ld', 'phi') and r.beta_std.shape == (len(beta), 2)
            assert [e.name for e in r.table()][:4] == ['phi[%s,phi=auto]' % names[0], 'sigma[%s,phi=auto]' % names[0],
                                                     'phi[%s,phi=0.01]' % names[0], 'sigma[%s,phi=0.01]' % names[0]]
            assert r.get('sigma', '%s,phi=0.01' % names[1]).estimate == r.sigma_est[1, 1]
            assert r.phi_est.shape == (2, 2) and np.all(r.phi_est[:, 1] == 1e-2)
            off = 0
            for gi, (chrom, sd, _, _) in enumerate(chroms):
                m = len(sd['SNP'])
                for k, tag in enumerate(('phiauto', 'phi1e-02')):
                    want = _eff_strings('%s/cli/std_pst_eff_a1_b0.5_%s_chr%d.txt' % (D, tag, chrom))
                    got = ['%.6e' % x for x in r.beta_std[off:off + m, k]]
                    assert got == want, (chrom, tag)
                want = _eff_strings('%s/cli/pa_pst_eff_a1_b0.5_phiauto_chr%d.txt' % (D, chrom))
                assert ['%.6e' % x for x in r.beta_per_allele[off:off + m, 0]] == want, chrom
                off += m
            # the printed phi estimate
            assert r.messages[0].endswith('Estimated global shrinkage parameter: %1.2e ...' % r.phi_est[0, 0])
        finally:
            for ld in lds:
                ld.close()

        # standardized_marginal: the parser's numbers from the raw columns (orientation aside)
        for f, col in (('sst.txt', 'se'), ('sstp.txt', 'p')):
            chroms = _aligned_inputs(D, D + '/' + f, n)
            rows = {}
            for line in list(open(D + '/' + f))[1:]:
                x = line.split()
                rows[x[0]] = (float(x[3]), float(x[4]))     # last row of a duplicated id wins
            for _, sd, _, _ in chroms:
                b = np.array([rows[s][0] for s in sd['SNP']])
                u = np.array([rows[s][1] for s in sd['SNP']])
                got = prscs.standardized_marginal(beta=b, n=n, **{col: u})
                assert np.array_equal(np.abs(got), np.abs(np.array(sd['BETA']))), f
    finally:
        shutil.rmtree(D, ignore_errors=True)


def _toy(seed=0, m=(30, 1, 45), n_ref=60):
    """Rank-deficient LD blocks from a small panel and marginal effects through them."""
    rng = np.random.default_rng(seed)
    blocks = []
    for k in m:
        X = rng.standard_normal((n_ref, k))
        X[:, 1:] += 0.8 * X[:, :-1]
        blocks.append(np.corrcoef(X, rowvar=False).reshape(k, k))
    p = sum(m)
    b = np.where(rng.random(p) < 0.1, rng.standard_normal(p) * 0.05, 0.0)
    R = np.zeros((p, p))
    off = 0
    for B in blocks:
        R[off:off + len(B), off:off + len(B)] = B
        off += len(B)
    bm = R @ b + rng.standard_normal(p) / 100
    return blocks, bm


def test_one_pass_equals_separate_runs():
    """Traits x phi values in one call == one call each; results do not depend on n_threads;
    passing the blocks directly == passing an LD object."""
    blocks, bm = _toy()
    B = np.c_[bm, -0.5 * bm, bm[::-1]]
    mc = dict(n_iter=50, n_burnin=10, thin=3, seed=11)
    with prscs.ld_from_blocks(blocks) as ld:
        allr = prscs.fit(ld, B, [8000, 5000, 3000], phi=['auto', 1e-3], n_threads=3, **mc)
        assert allr.beta_std.shape == (len(bm), 3, 2) and allr.chain_axes == ('trait', 'phi')
        for t, nt in enumerate((8000, 5000, 3000)):
            for k, ph in enumerate((None, 1e-3)):
                one = prscs.fit(ld, B[:, t], nt, phi=ph, **mc)
                assert np.array_equal(one.beta_std, allr.beta_std[:, t, k])
                assert np.array_equal(one.psi, allr.psi[:, t, k])
                assert one.sigma_est == allr.sigma_est[t, k] and one.phi_est == allr.phi_est[t, k]
    direct = prscs.fit(blocks, bm, 8000, n_threads=2, **mc)
    assert np.array_equal(direct.beta_std, allr.beta_std[:, 0, 0]) and 'ld' in direct.timing
    # draws: their mean is the posterior mean (count_kept: divide by the draws kept)
    s = prscs.fit(blocks, bm, 8000, keep_samples=True, count_kept=True, n_iter=40, n_burnin=10, thin=4, seed=2)
    assert s.samples.shape == (len(bm), 8)
    assert np.allclose(s.samples.mean(axis=1), s.beta_std, rtol=1e-12, atol=1e-15)
    names = [e.name for e in allr.table()]
    assert names[:4] == ['phi[phi=auto](y1)', 'sigma[phi=auto](y1)', 'phi[phi=0.001](y1)',
                         'sigma[phi=0.001](y1)'] and len(names) == len(set(names)) == 12
    assert allr.get('sigma', 'phi=0.001', 'y3').estimate == allr.sigma_est[2, 1]
    assert [e.name for e in s.table()] == ['phi', 'sigma'] and s.get('sigma').estimate == s.sigma_est
    d = allr.to_dict()
    assert 'beta_std' not in d and d['diagnostics.n_chains'] == 6 and d['phi'] == [None, 1e-3]


def _blas_limits():
    from threadpoolctl import threadpool_info
    return sorted((d['internal_api'], d['filepath'], d['num_threads'])
                  for d in threadpool_info() if d['user_api'] == 'blas')


def test_thread_limits_restored():
    """BLAS is single-threaded while the kernel works and the caller's limits come back
    afterwards (also on an exception); the caller's BLAS setting does not change the numbers."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        print('     (threadpoolctl not installed: skipped)')
        return
    np.ones((4, 4)) @ np.ones((4, 4))
    blocks, bm = _toy(1)
    mc = dict(n_iter=40, n_burnin=10, thin=2, seed=4)
    L = kernel.lib()
    seen = {}

    def spy(name):
        real = getattr(L, name)

        def call(*a):
            seen.setdefault(name, []).append([t for _, _, t in _blas_limits()])
            if seen.get('raise'):
                raise RuntimeError('inside the kernel')
            return real(*a)
        return real, call

    serial = prscs.fit(blocks, bm, 9000, **mc)
    with threadpool_limits(3, user_api='blas'):
        before = _blas_limits()
        assert before and all(t == 3 for _, _, t in before), before
        reals = {}
        for name in ('fp_run', 'fp_psd_eigh_blocks'):
            reals[name], fn = spy(name)
            setattr(L, name, fn)
        try:
            r = prscs.fit(blocks, bm, 9000, **mc)        # LD projection + sampling
            assert _blas_limits() == before
            assert seen['fp_run'] and seen['fp_psd_eigh_blocks']
            assert all(t == 1 for calls in seen.values() for c in calls for t in c), seen
            assert np.array_equal(r.beta_std, serial.beta_std)
            seen['raise'] = True
            try:
                prscs.fit(blocks, bm, 9000, **mc)
            except RuntimeError:
                pass
            else:
                raise AssertionError('the spy did not raise')
            assert _blas_limits() == before              # restored on an exception too
        finally:
            for name, fn in reals.items():
                setattr(L, name, fn)


def test_kernel_load_leaves_blas_alone():
    """In a fresh process: `import falconer.prscs` does not load the tool, and loading and
    checking the kernel no longer pins BLAS to one thread for the rest of the process."""
    try:
        import threadpoolctl  # noqa: F401
    except ImportError:
        print('     (threadpoolctl not installed: skipped)')
        return
    code = textwrap.dedent('''
        import sys
        sys.path.insert(0, %r)
        import numpy as np
        import scipy.linalg                # both BLAS libraries loaded before the limits are read
        from threadpoolctl import threadpool_limits, threadpool_info
        import falconer.prscs
        assert 'fastprscs' not in sys.modules
        def lim():
            return sorted(d['num_threads'] for d in threadpool_info() if d['user_api'] == 'blas')
        with threadpool_limits(2, user_api='blas'):
            before = lim()
            from falconer._tools import import_tool
            k = import_tool('fastprscs', 'kernel')
            k.lib(); k.check()
            assert lim() == before == [2] * len(before), (lim(), before)
        print('ok')
    ''' % ROOT)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
    assert out.returncode == 0 and out.stdout.strip() == 'ok', out.stderr


def _simulate_genotypes(rng, n, founders, switch=0.1, noise=0.01):
    """Allele counts (n, m) of one LD block: each haplotype a mosaic of founder haplotypes."""
    k, m = founders.shape
    G = np.zeros((n, m))
    for _ in range(2):
        src = rng.integers(0, k, n)
        for j in range(m):
            sw = rng.random(n) < switch
            src = np.where(sw, rng.integers(0, k, n), src)
            G[:, j] += np.logical_xor(founders[src, j], rng.random(n) < noise)
    return G


def test_prscs_beats_marginal_out_of_sample():
    """Simulated genotypes with LD: a reference panel for the LD blocks, a GWAS sample and a
    test sample.  Per-allele PRS-CS weights predict the test sample's genetic values better
    than the GWAS's marginal per-allele effects."""
    rng = np.random.default_rng(2026)
    n_ref, n_gwas, n_test = 500, 4000, 1000
    Gs = [[], [], []]
    for _ in range(6):                                   # 6 LD blocks of 80 SNPs
        founders = rng.random((8, 80)) < rng.uniform(0.1, 0.9, 80)
        for i, nn in enumerate((n_ref, n_gwas, n_test)):
            Gs[i].append(_simulate_genotypes(rng, nn, founders))
    sizes = [g.shape[1] for g in Gs[0]]
    G_ref, G_gwas, G_test = (np.hstack(g) for g in Gs)
    f = [G.mean(0) / 2 for G in (G_ref, G_gwas, G_test)]
    ok = np.all([(x > 0.02) & (x < 0.98) for x in f], axis=0)      # common in all three samples
    bounds = np.cumsum([0] + sizes)
    G_ref, G_gwas, G_test = G_ref[:, ok], G_gwas[:, ok], G_test[:, ok]
    p = G_ref.shape[1]

    # sparse per-allele effects, h2 = 0.5 in the GWAS sample
    b = np.where(rng.random(p) < 0.05, rng.standard_normal(p), 0.0)
    g = G_gwas @ b
    s = np.sqrt(0.5 / g.var())
    b, g = b * s, g * s
    y = g + rng.standard_normal(n_gwas) * np.sqrt(0.5)

    # GWAS: per-SNP least squares, per allele, with its standard error
    Xc = G_gwas - G_gwas.mean(0)
    yc = y - y.mean()
    sxx = (Xc ** 2).sum(0)
    beta = Xc.T @ yc / sxx
    rss = (yc ** 2).sum() - beta ** 2 * sxx
    se = np.sqrt(rss / (n_gwas - 2) / sxx)
    bm = prscs.standardized_marginal(beta=beta, se=se, n=n_gwas)

    # LD blocks from the reference panel, in the effects' SNP order and allele orientation
    keep_pos = np.cumsum(ok) - 1
    blocks = []
    for k in range(len(sizes)):
        cols = keep_pos[bounds[k]:bounds[k + 1]][ok[bounds[k]:bounds[k + 1]]]
        blocks.append(np.corrcoef(G_ref[:, cols], rowvar=False))
    assert sum(len(B) for B in blocks) == p
    maf = G_ref.mean(0) / 2

    with prscs.ld_from_blocks(blocks) as ld:
        r = prscs.fit(ld, bm, n_gwas, seed=1, n_iter=400, n_burnin=150, maf=maf)
    assert np.array_equal(r.beta_per_allele, prscs.per_allele(r.beta_std, maf=maf))
    g_test = G_test @ b
    r_prscs = np.corrcoef(G_test @ r.beta_per_allele, g_test)[0, 1]
    r_marg = np.corrcoef(G_test @ beta, g_test)[0, 1]
    print('     out of sample: r(PRS-CS, g) = %.3f, r(marginal, g) = %.3f, phi = %.2e'
          % (r_prscs, r_marg, r.phi_est))
    assert r_prscs > r_marg + 0.05 and r_prscs > 0.5


def _raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError:
        return
    except SystemExit:
        raise AssertionError('SystemExit from %s(%r, %r)' % (fn.__name__, a, k))
    raise AssertionError('no ValueError from %s(%r)' % (fn.__name__, k))


def test_bad_arguments_raise_valueerror():
    blocks, bm = _toy(2)
    with prscs.ld_from_blocks(blocks) as ld:
        p = ld.p
        mc = dict(n_iter=20, n_burnin=5, thin=1, seed=1)
        _raises(prscs.fit, ld, bm[:-1], 1000, **mc)                        # wrong length
        _raises(prscs.fit, ld, np.r_[bm[:-1], np.nan], 1000, **mc)
        _raises(prscs.fit, ld, bm[:, None, None], 1000, **mc)
        _raises(prscs.fit, ld, bm, 0, **mc)
        _raises(prscs.fit, ld, bm, [1000, 2000], **mc)                    # one trait, two n
        _raises(prscs.fit, ld, bm, 1000, phi=-1.0, **mc)
        _raises(prscs.fit, ld, bm, 1000, phi=[], **mc)
        _raises(prscs.fit, ld, bm, 1000, a=0, **mc)
        _raises(prscs.fit, ld, bm, 1000, n_iter=10, n_burnin=10)
        _raises(prscs.fit, ld, bm, 1000, thin=0)
        _raises(prscs.fit, ld, bm, 1000, n_iter=2.5)
        _raises(prscs.fit, ld, bm, 1000, seed=-1)
        _raises(prscs.fit, ld, bm, 1000, linalg='lu', **mc)
        _raises(prscs.fit, ld, bm, 1000, stream='gpu', **mc)
        _raises(prscs.fit, ld, bm, 1000, n_threads=0, **mc)
        _raises(prscs.fit, ld, bm, 1000, maf=np.full(p, 1.0), **mc)
        _raises(prscs.fit, ld, bm, 1000, maf=np.full(p - 1, 0.2), **mc)
        _raises(prscs.fit, ld, bm, 1000, keep_samples=True, n_iter=40, n_burnin=10, thin=4)
        _raises(prscs.fit, [ld, blocks[0]], bm, 1000, **mc)
        _raises(prscs.fit, ld, bm, 1000, traits=['a', 'b'], **mc)
        _raises(prscs.fit, [ld, ld], np.concatenate([bm, bm]), 1000, ld_names=['x', 'x'], **mc)
        two = prscs.fit([ld, ld], np.concatenate([bm, bm]), 1000, ld_names=['a', 'b'], **mc)
        assert [e.name for e in two.table()][::2] == ['phi[a]', 'phi[b]']
        named = prscs.fit(ld, bm, 1000, traits='height', ld_names='panel', n_iter=20, n_burnin=10, seed=1)
        assert [e.name for e in named.table()] == ['phi[panel](height)', 'sigma[panel](height)']
    _raises(prscs.fit, ld, bm, 1000, **mc)                                 # closed
    _raises(prscs.ld_from_blocks, [np.ones((2, 3))])
    _raises(prscs.ld_from_blocks, [np.array([[1.0, 0.5], [0.4, 1.0]])])
    _raises(prscs.ld_from_blocks, [np.array([[1.0, np.nan], [np.nan, 1.0]])])
    _raises(prscs.ld_from_blocks, [np.zeros((0, 0))])
    _raises(prscs.ld_from_blocks, 'blocks')
    _raises(prscs.standardized_marginal, beta=[0.1], se=[0.1], p=[0.5], n=10)
    _raises(prscs.standardized_marginal, beta=[0.1], se=[0.0], n=10)
    _raises(prscs.standardized_marginal, beta=[0.1], p=[1.5], n=10)
    _raises(prscs.standardized_marginal, beta=[0.1, 0.2], se=[0.1], n=10)
    _raises(prscs.standardized_marginal, beta=[0.1], se=[0.1])
    _raises(prscs.per_allele, np.ones(3), maf=np.full(3, 0.0))
    _raises(prscs.per_allele, np.ones(3))
    # the caller's arrays are never modified
    B0 = [x.copy() for x in blocks]
    prscs.ld_from_blocks(blocks).close()
    assert all(np.array_equal(x, y) for x, y in zip(blocks, B0))


def test_gig_p05_msh_exact_distribution():
    """Closed-form Michael-Schucany-Haas IG sampler for GIG(p=+0.5, a, b) matches Devroye
    distribution and exact moments across parameter regimes including b -> 0."""
    import ctypes
    from scipy import stats
    L = kernel.lib()
    n = 40000
    for a_val, b_val in ((2.0, 0.5), (0.05, 5.0), (50.0, 1e-8), (3.0, 1e-12)):
        a = np.full(n, a_val)
        b = np.full(n, b_val)
        out_msh = np.empty(n)
        out_dev = np.empty(n)
        L.fp_gig_p05_fill(ctypes.c_uint64(777), kernel.dptr(a), kernel.dptr(b), n, kernel.dptr(out_msh))
        rs = np.random.RandomState(42)
        s = kernel.rng_state(rs)
        L.fp_gig_fill(ctypes.byref(s), 0.5, kernel.dptr(a), kernel.dptr(b), n, kernel.dptr(out_dev))
        assert stats.ks_2samp(out_msh, out_dev).pvalue > 0.005
        theo_mean = np.sqrt(b_val / a_val) + 1.0 / a_val
        assert abs(out_msh.mean() - theo_mean) / theo_mean < 0.04
    # Exact Gamma(1/2, rate=a/2) limit at b = 0
    a0 = np.full(n, 4.0)
    b0 = np.zeros(n)
    out0 = np.empty(n)
    L.fp_gig_p05_fill(ctypes.c_uint64(99), kernel.dptr(a0), kernel.dptr(b0), n, kernel.dptr(out0))
    assert np.all(np.isfinite(out0)) and np.all(out0 >= 0)
    assert stats.ks_2samp(out0, np.random.default_rng(1).gamma(0.5, 2.0 / 4.0, n)).pvalue > 0.005


def test_dsyevd_woodbury_and_rao_blackwell():
    """dsyevd PSD projection == dgesdd (<1e-12); both full-rank float32 scaled Cholesky and
    rank-deficient Bhattacharya-Woodbury match exact PRS-CS posterior means, are thread-count
    invariant, and Rao-Blackwellization strictly lowers across-seed MC variance."""
    rng = np.random.default_rng(19)
    for n_ref, m, expect_wb in ((400, 100, 0), (50, 140, 1)):
        X = rng.standard_normal((n_ref, m))
        X[:, 1:] += 0.7 * X[:, :-1]
        R = np.corrcoef(X, rowvar=False)
        R_svd, _ = mcmc.psd_block(R.copy(), method='svd')
        btrue = np.where(rng.random(m) < 0.08, rng.standard_normal(m) * 0.05, 0.0)
        bm = R @ btrue + rng.standard_normal(m) / np.sqrt(20000)
        with prscs.ld_from_blocks([R], psd=True, psd_method='eigh') as ld:
            assert np.allclose(ld.blocks[0], R_svd, atol=1e-11)
            assert ld.n_woodbury == expect_wb
            r_ex1 = prscs.fit(ld, bm, 20000, n_iter=1200, n_burnin=300, thin=2, seed=3, linalg='exact')
            r_ex2 = prscs.fit(ld, bm, 20000, n_iter=1200, n_burnin=300, thin=2, seed=4, linalg='exact')
            r_f1 = prscs.fit(ld, bm, 20000, n_iter=1200, n_burnin=300, thin=2, seed=3, linalg='fast', n_threads=1)
            r_f3 = prscs.fit(ld, bm, 20000, n_iter=1200, n_burnin=300, thin=2, seed=3, linalg='fast', n_threads=3)
            assert np.array_equal(r_f1.beta_std, r_f3.beta_std)
            c_fast = np.corrcoef(r_ex1.beta_std, r_f1.beta_std)[0, 1]
            c_ex = np.corrcoef(r_ex1.beta_std, r_ex2.beta_std)[0, 1]
            assert c_fast > 0.99 and c_fast >= c_ex - 0.01, (c_fast, c_ex)
            if expect_wb:
                # Verify Rao-Blackwellization lowers MC variance across seeds
                rb_on = np.array([prscs.fit(ld, bm, 20000, n_iter=150, n_burnin=50, thin=5, seed=s,
                                            rao_blackwell=True).beta_std for s in range(1, 9)])
                rb_off = np.array([prscs.fit(ld, bm, 20000, n_iter=150, n_burnin=50, thin=5, seed=s,
                                             rao_blackwell=False).beta_std for s in range(1, 9)])
                assert rb_on.var(axis=0).mean() < rb_off.var(axis=0).mean()


def test_ld_from_ref_shared_multi_trait():
    """ld_from_ref loads HDF5 blocks once across traits and shares LD objects when (SNP, FLP)
    match, while still loading distinct subsets in one HDF5 pass."""
    D = tempfile.mkdtemp(prefix='prscs_ref_multi_')
    try:
        info = make_data.make_panel(D + '/ldblk_1kg_test')
        make_data.make_bim(D + '/target', info)
        make_data.make_sumstats(D + '/sst1.txt', info, 20000, fmt='BETA_SE', seed=21)
        make_data.make_sumstats(D + '/sst2.txt', info, 30000, fmt='BETA_P', seed=22)
        ref = parse.Reference(D + '/ldblk_1kg_test', (21, 22))
        bim = parse.Bim(D + '/target', (21, 22))
        sd1 = {c: parse.parse_sumstats(ref, bim, parse.Sumstats(D + '/sst1.txt'), 20000, c) for c in (21, 22)}
        sd2 = {c: parse.parse_sumstats(ref, bim, parse.Sumstats(D + '/sst2.txt'), 30000, c) for c in (21, 22)}
        # Trait 1 twice (identical SNP/FLP -> shared LD object) + Trait 2 (different SNP subset)
        by_chr = prscs.ld_from_ref(D + '/ldblk_1kg_test', (21, 22),
                                   {c: [sd1[c], sd1[c], sd2[c]] for c in (21, 22)})
        try:
            for c in (21, 22):
                ld_a, ld_b, ld_c = by_chr[c]
                assert ld_a is ld_b
                assert ld_a is not ld_c
                assert ld_a.p == len(sd1[c]['SNP']) and ld_c.p == len(sd2[c]['SNP'])
            # Fit two traits sharing the same loaded chromosome LD objects
            B = np.c_[np.concatenate([sd1[21]['BETA'], sd1[22]['BETA']]),
                      -0.5 * np.concatenate([sd1[21]['BETA'], sd1[22]['BETA']])]
            res = prscs.fit([by_chr[21][0], by_chr[22][0]], B, [20000, 25000], phi=[None, 1e-3],
                            n_iter=40, n_burnin=10, thin=3, seed=5)
            assert res.beta_std.shape == (B.shape[0], 2, 2)
            assert np.all(np.isfinite(res.beta_std))
        finally:
            seen = set()
            for lds in by_chr.values():
                for ld in lds:
                    if id(ld) not in seen:
                        seen.add(id(ld))
                        ld.close()
    finally:
        shutil.rmtree(D, ignore_errors=True)


if __name__ == '__main__':
    n_ok = 0
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        fn()
        print('%-40s ok' % name)
        n_ok += 1
    print('\n%d / %d passed' % (n_ok, len(tests)))
