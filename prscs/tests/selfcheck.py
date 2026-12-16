#!/usr/bin/env python3
"""
Self-contained test: builds a small synthetic LD panel, target .bim and summary statistics,
runs fastprscs and the reference implementation's own code (tests/prscs_ref, or the checkout
named by PRSCS_REF) on them, and compares.  No external data.

    python tests/selfcheck.py [-v]
"""
import contextlib
import filecmp
import io
import math
import os
import shutil
import sys
import tempfile

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get('PRSCS_REF') or os.path.join(HERE, 'prscs_ref'))

import ctypes                      # noqa: E402
import warnings                    # noqa: E402

import numpy as np                 # noqa: E402

warnings.simplefilter('ignore')

import gigrnd as ref_gig           # noqa: E402
import mcmc_gtb as ref_mcmc        # noqa: E402
import parse_genet as ref_parse    # noqa: E402

import fastprscs as cli_pkg        # noqa: E402,F401
import make_data                   # noqa: E402
from fastprscs import kernel, mcmc, parse   # noqa: E402

VERBOSE = '-v' in sys.argv
results = []


def check(name, ok, detail=''):
    results.append((name, bool(ok)))
    print('%-4s %s%s' % ('ok' if ok else 'FAIL', name, (' -- ' + detail) if detail else ''))


def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*a, **k)


def run_fast(args):
    import importlib.util
    spec = importlib.util.spec_from_file_location('fastprscs_cli', os.path.join(os.path.dirname(HERE), 'fastprscs.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        quiet(mod.main, args)


def run_ref(D, sst, n, out, chroms, a=1, b=0.5, phi=None, n_iter=40, n_burnin=10, thin=3, seed=5,
            beta_std='FALSE', write_psi='FALSE', write_pst='FALSE'):
    """PRScs.py's main loop on the reference modules."""
    for chrom in chroms:
        ref_dict = quiet(ref_parse.parse_ref, D + '/ldblk_1kg_test/snpinfo_1kg_hm3', chrom)
        vld_dict = quiet(ref_parse.parse_bim, D + '/target', chrom)
        sst_dict = quiet(ref_parse.parse_sumstats, ref_dict, vld_dict, sst, n)
        ld_blk, blk_size = quiet(ref_parse.parse_ldblk, D + '/ldblk_1kg_test', sst_dict, chrom)
        quiet(ref_mcmc.mcmc, a, b, phi, sst_dict, n, ld_blk, blk_size, n_iter, n_burnin, thin, chrom, out,
              beta_std, write_psi, write_pst, seed)


def same_files(d1, d2, prefix):
    f1 = sorted(f for f in os.listdir(d1) if f.startswith(prefix))
    f2 = sorted(f for f in os.listdir(d2) if f.startswith(prefix))
    if f1 != f2 or not f1:
        return False, 'file lists differ: %s vs %s' % (f1, f2)
    bad = [f for f in f1 if not filecmp.cmp(os.path.join(d1, f), os.path.join(d2, f), shallow=False)]
    return (not bad), ('%d files byte-identical' % len(f1) if not bad else 'differ: %s' % bad)


def load_eff(path):
    return np.array([float(l.split()[5]) for l in open(path)])


def main():
    D = tempfile.mkdtemp(prefix='fastprscs_test_')
    try:
        tests(D)
    finally:
        shutil.rmtree(D, ignore_errors=True)
    bad = [n for n, ok in results if not ok]
    print('\n%d checks, %d failed' % (len(results), len(bad)))
    sys.exit(1 if bad else 0)


def tests(D):
    L = kernel.lib()
    st = kernel.check()
    print('kernel: %s' % st)
    check('quadratic form: kernel BLAS calls == np.dot(np.dot(b.T, A), b), bit for bit', st['quad_exact'])
    print('     (rng_exact=%s: normal/gamma variates drawn %s)' %
          (st['rng_exact'], 'in the kernel' if st['rng_exact'] else 'by NumPy on this platform'))

    # ---- 1. uniform stream and GIG sampler against gigrnd.py --------------------------------
    rs = np.random.RandomState(3)
    s = kernel.rng_state(rs)
    u = np.empty(5000)
    L.fp_rng_fill(ctypes.byref(s), 0, 0.0, 5000, kernel.dptr(u))
    check('MT19937 doubles == RandomState.random_sample', np.array_equal(u, rs.random_sample(5000)))

    rr = np.random.RandomState(4)
    n = 6000
    for p in (0.5, 1.0, -0.5, 0.0, 2.5):
        a = np.exp(rr.uniform(-12, 12, n))
        b = np.exp(rr.uniform(-30, 12, n))
        np.random.seed(77)
        s = kernel.rng_state(np.random.mtrand._rand)
        got = np.empty(n)
        L.fp_gig_fill(ctypes.byref(s), p, kernel.dptr(a), kernel.dptr(b), n, kernel.dptr(got))
        ref = np.array([ref_gig.gigrnd(p, a[i], b[i]) for i in range(n)])
        pos_ok = int(np.random.get_state()[2]) == s.pos
        rel_diff = float(np.max(np.abs(got - ref) / ref))
        check('GIG draws == gigrnd.py, p=%g (%d draws, same stream position)' % (p, n),
              bool(np.allclose(got, ref, rtol=1e-14, atol=0)) and pos_ok,
              '' if rel_diff == 0 else 'max rel diff %.3g' % rel_diff)

    # Closed-form Michael-Schucany-Haas IG sampler for p = +0.5 (default a = 1.0)
    from scipy import stats as _st
    n_ig = 50000
    a_ig = np.full(n_ig, 2.0)
    b_ig = np.full(n_ig, 0.5)
    got_ig = np.empty(n_ig)
    L.fp_gig_p05_fill(ctypes.c_uint64(2026), kernel.dptr(a_ig), kernel.dptr(b_ig), n_ig, kernel.dptr(got_ig))
    np.random.seed(99)
    s_ig = kernel.rng_state(np.random.mtrand._rand)
    ref_ig = np.empty(n_ig)
    L.fp_gig_fill(ctypes.byref(s_ig), 0.5, kernel.dptr(a_ig), kernel.dptr(b_ig), n_ig, kernel.dptr(ref_ig))
    ks_ig = _st.ks_2samp(got_ig, ref_ig)
    check('GIG(p=0.5) closed-form MSH IG == Devroye distribution (KS p=%.3f)' % ks_ig.pvalue,
          ks_ig.pvalue > 0.005)

    # ---- 2. inputs ---------------------------------------------------------------------------
    info = make_data.make_panel(D + '/ldblk_1kg_test')
    make_data.make_bim(D + '/target', info)
    fmts = {'se': ('BETA_SE', 20000), 'p': ('BETA_P', 50000), 'or': ('OR_P', 8000), 'orse': ('OR_SE', 30000)}
    for k, (fmt, n) in fmts.items():
        make_data.make_sumstats(D + '/sst_%s.txt' % k, info, n, fmt=fmt, seed=10 + len(k))
    ref = parse.Reference(D + '/ldblk_1kg_test')
    bim = parse.Bim(D + '/target')
    reader = mcmc.LDReader(ref)
    for k, (fmt, n) in fmts.items():
        ok, nsnp = True, 0
        sst = parse.Sumstats(D + '/sst_%s.txt' % k)
        for chrom in (21, 22):
            rd = quiet(ref_parse.parse_ref, ref.file, chrom)
            vd = quiet(ref_parse.parse_bim, D + '/target', chrom)
            sd = quiet(ref_parse.parse_sumstats, rd, vd, D + '/sst_%s.txt' % k, n)
            mine = parse.parse_sumstats(ref, bim, sst, n, chrom)
            for f in ('CHR', 'SNP', 'BP', 'A1', 'A2', 'FLP'):
                ok = ok and list(sd[f]) == list(mine[f])
            ok = ok and np.array_equal(np.array(sd['BETA'], dtype=float), np.array(mine['BETA'], dtype=float))
            ok = ok and np.array_equal(np.array(sd['MAF'], dtype=float), np.array(mine['MAF'], dtype=float))
            nsnp += len(sd['SNP'])
            if k == 'se':
                ld_blk, blk_size = quiet(ref_parse.parse_ldblk, D + '/ldblk_1kg_test', sd, chrom)
                for nthr in (1, 3, 0):
                    ld = reader.load(chrom, mine, max(nthr, 1), use_kernel=nthr > 0, psd_method='eigh')
                    okl = list(blk_size) == list(ld.sizes) and all(
                        np.allclose(x, y, atol=1e-11) for x, y in zip([b for b in ld_blk if b.size], ld.blocks)) \
                        and not ld.svd_fallback_blocks
                    check('LD blocks == parse_ldblk, chr%d (%d blocks: dsyevd PSD; %s)'
                          % (chrom, len(ld.blocks), ('kernel, %d thread%s' % (nthr, 's' if nthr > 1 else ''))
                             if nthr else 'SciPy calls'), okl)
                    ld.close()
                ld_svd = reader.load(chrom, mine, 1, use_kernel=True, psd_method='svd')
                ok_svd = list(blk_size) == list(ld_svd.sizes) and all(
                    np.array_equal(x, y) for x, y in zip([b for b in ld_blk if b.size], ld_svd.blocks))
                check('LD blocks == parse_ldblk, chr%d (legacy SVD bit-identical)' % chrom, ok_svd)
                ld_svd.close()
        check('parse_sumstats == parse_genet.py, %s (%d SNPs: alleles, flips, effects bit for bit)' % (fmt, nsnp), ok)

    # ---- 3. the sampler against mcmc_gtb.py ------------------------------------------------------
    os.makedirs(D + '/ref')
    os.makedirs(D + '/fast')
    base = ['--ref_dir=' + D + '/ldblk_1kg_test', '--bim_prefix=' + D + '/target', '--linalg=exact']
    cases = [
        ('auto', 'se', dict()),
        ('phi', 'p', dict(phi=1e-2)),
        ('ab', 'or', dict(a=1.5, b=1.0, write_psi='TRUE')),
        ('ablt1', 'orse', dict(a=0.3, b=0.5, beta_std='TRUE')),
        ('pst', 'se', dict(write_pst='TRUE', thin=5, n_iter=40, n_burnin=10, write_psi='TRUE')),
        ('a1', 'p', dict(a=0.5, b=0.5, phi=1e-4)),
    ]
    for name, k, kw in cases:
        n = fmts[k][1]
        run_ref(D, D + '/sst_%s.txt' % k, n, D + '/ref/' + name, (21, 22), **kw)
        args = base + ['--sst_file=' + D + '/sst_%s.txt' % k, '--n_gwas=%d' % n, '--out_dir=' + D + '/fast/' + name,
                       '--chrom=21,22', '--seed=5']
        full = dict(n_iter=40, n_burnin=10, thin=3)
        full.update(kw)
        args += ['--%s=%s' % kv for kv in full.items()]
        run_fast(args)
        ok, det = same_files(D + '/ref', D + '/fast', name + '_')
        check('sampler == mcmc_gtb.py for --seed, case %s %s' % (name, kw), ok, det)

    # ---- 4. threads, batches, several traits / phi values in one run -----------------------------
    os.makedirs(D + '/thr')
    args = base + ['--sst_file=' + D + '/sst_se.txt', '--n_gwas=20000', '--out_dir=' + D + '/thr/auto',
                   '--chrom=21,22', '--seed=5', '--n_iter=40', '--n_burnin=10', '--thin=3', '--n_threads=3']
    run_fast(args)
    ok, det = same_files(D + '/fast', D + '/thr', 'auto_')
    check('3 threads, 2 chromosomes at once == 1 thread', ok, det)

    os.makedirs(D + '/multi')
    args = base + ['--sst_file=%s/sst_se.txt,%s/sst_p.txt' % (D, D), '--n_gwas=20000,50000',
                   '--out_dir=%s/multi/A,%s/multi/B' % (D, D), '--phi=auto,1e-2', '--chrom=21,22', '--seed=5',
                   '--n_iter=40', '--n_burnin=10', '--thin=3', '--n_threads=4']
    run_fast(args)
    ok = filecmp.cmp(D + '/multi/A_pst_eff_a1_b0.5_phiauto_chr21.txt', D + '/fast/auto_pst_eff_a1_b0.5_phiauto_chr21.txt', False) \
        and filecmp.cmp(D + '/multi/A_pst_eff_a1_b0.5_phiauto_chr22.txt', D + '/fast/auto_pst_eff_a1_b0.5_phiauto_chr22.txt', False) \
        and filecmp.cmp(D + '/multi/B_pst_eff_a1_b0.5_phi1e-02_chr21.txt', D + '/fast/phi_pst_eff_a1_b0.5_phi1e-02_chr21.txt', False) \
        and filecmp.cmp(D + '/multi/B_pst_eff_a1_b0.5_phi1e-02_chr22.txt', D + '/fast/phi_pst_eff_a1_b0.5_phi1e-02_chr22.txt', False)
    check('2 traits x 2 phi values x 2 chromosomes in one run (8 chains, 4 threads) == separate runs', ok,
          '%d output files' % len(os.listdir(D + '/multi')))

    # ---- 5. the two sources of normal / gamma variates -------------------------------------------
    os.makedirs(D + '/s_c')
    os.makedirs(D + '/s_np')
    for mode in ('c', 'numpy'):
        run_fast(base + ['--sst_file=' + D + '/sst_se.txt', '--n_gwas=20000', '--out_dir=%s/s_%s/x' % (D, 'c' if mode == 'c' else 'np'),
                         '--chrom=22', '--seed=5', '--n_iter=40', '--n_burnin=10', '--thin=3', '--stream=' + mode])
    e1 = load_eff(D + '/s_c/x_pst_eff_a1_b0.5_phiauto_chr22.txt')
    e2 = load_eff(D + '/s_np/x_pst_eff_a1_b0.5_phiauto_chr22.txt')
    if st['rng_exact']:
        check('--stream=c == --stream=numpy (kernel generators are bit-identical to NumPy here)', np.array_equal(e1, e2))
    else:
        print('note kernel generators differ from NumPy on this platform (%s); --stream=c vs numpy: correlation %.6f'
              % (sys.platform, np.corrcoef(e1, e2)[0, 1]))

    # ---- 5a. a chromosome large enough for parallel GIG set-up tasks (> 2048 SNPs) -----------------
    os.makedirs(D + '/big')
    infob = make_data.make_panel(D + '/big/ldblk_1kg_big', chroms=(20,), sizes=((260,) * 18,), seed=8)
    make_data.make_bim(D + '/big/target', infob, seed=9)
    make_data.make_sumstats(D + '/big/sst.txt', infob, 30000, fmt='BETA_SE', seed=10)
    bbase = ['--ref_dir=' + D + '/big/ldblk_1kg_big', '--bim_prefix=' + D + '/big/target', '--sst_file=' + D + '/big/sst.txt',
             '--n_gwas=30000', '--chrom=20', '--seed=3', '--n_iter=12', '--n_burnin=4', '--thin=2', '--write_psi=TRUE',
             '--linalg=exact']
    for tag, extra in (('c1', ['--stream=c']), ('c5', ['--stream=c', '--n_threads=5']), ('np', ['--stream=numpy', '--n_threads=2'])):
        os.makedirs(D + '/big/' + tag)
        run_fast(bbase + ['--out_dir=%s/big/%s/x' % (D, tag)] + extra)
    ok, det = same_files(D + '/big/c1', D + '/big/c5', 'x_')
    nsnp = len(open(D + '/big/c1/x_pst_eff_a1_b0.5_phiauto_chr20.txt').readlines())
    check('%d SNPs on one chromosome: 5 threads (GIG set-ups as parallel tasks) == 1 thread' % nsnp, ok and nsnp > 2048, det)
    os.makedirs(D + '/big/ref')
    rd = quiet(ref_parse.parse_ref, D + '/big/ldblk_1kg_big/snpinfo_1kg_hm3', 20)
    vd = quiet(ref_parse.parse_bim, D + '/big/target', 20)
    sd = quiet(ref_parse.parse_sumstats, rd, vd, D + '/big/sst.txt', 30000)
    ld_blk, blk_size = quiet(ref_parse.parse_ldblk, D + '/big/ldblk_1kg_big', sd, 20)
    quiet(ref_mcmc.mcmc, 1, 0.5, None, sd, 30000, ld_blk, blk_size, 12, 4, 2, 20, D + '/big/ref/x', 'FALSE', 'TRUE', 'FALSE', 3)
    ok, det = same_files(D + '/big/ref', D + '/big/np', 'x_')
    check('%d SNPs on one chromosome: == mcmc_gtb.py (--stream=numpy)' % nsnp, ok, det)
    if st['rng_exact']:
        ok, det = same_files(D + '/big/ref', D + '/big/c5', 'x_')
        check('%d SNPs on one chromosome: == mcmc_gtb.py (--stream=c, 5 threads)' % nsnp, ok, det)

    # ---- 5b. the default (--linalg=fast): exact distributional + posterior-mean agreement -------
    os.makedirs(D + '/la')
    for la, nthr in (('exact', 2), ('fast', 2), ('fast1', 1), ('default', 2)):
        flag = [] if la == 'default' else ['--linalg=' + ('fast' if la == 'fast1' else la)]
        run_fast([x for x in base if not x.startswith('--linalg')] +
                 ['--sst_file=' + D + '/sst_se.txt', '--n_gwas=20000', '--out_dir=%s/la/%s' % (D, la),
                  '--chrom=21', '--seed=5', '--n_iter=600', '--n_burnin=200', '--thin=2',
                  '--n_threads=%d' % nthr] + flag)
    e1 = load_eff(D + '/la/exact_pst_eff_a1_b0.5_phiauto_chr21.txt')
    e2 = load_eff(D + '/la/fast_pst_eff_a1_b0.5_phiauto_chr21.txt')
    corr_la = float(np.corrcoef(e1, e2)[0, 1])
    check('--linalg=fast agrees with --linalg=exact posterior mean (r = %.5f)' % corr_la, corr_la > 0.99)
    check('--linalg=fast: 1 thread == 2 threads (deterministic per-block RNG)',
          filecmp.cmp(D + '/la/fast1_pst_eff_a1_b0.5_phiauto_chr21.txt',
                      D + '/la/fast_pst_eff_a1_b0.5_phiauto_chr21.txt', False))
    check('the default is --linalg=fast', filecmp.cmp(D + '/la/default_pst_eff_a1_b0.5_phiauto_chr21.txt',
                                                    D + '/la/fast_pst_eff_a1_b0.5_phiauto_chr21.txt', False))
    os.makedirs(D + '/big/fl')
    run_fast([x for x in bbase if not x.startswith('--linalg')] + ['--out_dir=%s/big/fl/x' % D, '--n_threads=3'])
    ok, det = same_files(D + '/big/np', D + '/big/fl', 'x_')
    print('note default mode on the %d-SNP chromosome (blocked Cholesky in use) vs --linalg=exact: %s' % (nsnp, det))

    # ---- 5c. SVD fallback ----------------------------------------------------------------------------
    from scipy import linalg as sl
    real_svd, calls = sl.svd, []

    def flaky(a, *args, **kw):
        calls.append(kw.get('lapack_driver', 'gesdd'))
        if 'lapack_driver' not in kw:
            raise sl.LinAlgError('SVD did not converge')
        return real_svd(a, *args, **kw)
    A = np.corrcoef(np.random.RandomState(1).standard_normal((30, 50)), rowvar=False)
    want, _ = mcmc.psd_block(A)
    sl.svd = flaky
    try:
        got, fb = mcmc.psd_block(A)
        try:
            mcmc.psd_block(A, fallback=False)
            stopped = False
        except sl.LinAlgError:
            stopped = True
    finally:
        sl.svd = real_svd
    check('LD block whose gesdd SVD fails: redone with gesvd (max difference %.1e); --svd_fallback=FALSE stops like PRS-CS'
          % np.abs(got - want).max(), fb and stopped and np.allclose(got, want, atol=1e-10) and calls[:2] == ['gesdd', 'gesvd'])

    # ---- 6. PRS-CS's divisor when thin does not divide the kept range ------------------------------
    os.makedirs(D + '/kept')
    common = base + ['--sst_file=' + D + '/sst_se.txt', '--n_gwas=20000', '--chrom=22', '--seed=5',
                     '--n_iter=40', '--n_burnin=10', '--thin=4', '--beta_std=TRUE']
    run_fast(common + ['--out_dir=' + D + '/kept/ref'])
    run_fast(common + ['--out_dir=' + D + '/kept/fix', '--count_kept=TRUE'])
    r = load_eff(D + '/kept/ref_pst_eff_a1_b0.5_phiauto_chr22.txt')
    f = load_eff(D + '/kept/fix_pst_eff_a1_b0.5_phiauto_chr22.txt')
    # iterations 12, 16, ..., 40 are kept: 8 samples, PRS-CS divides by int(30/4) = 7
    check('--count_kept: posterior mean rescaled by 7/8 relative to PRS-CS (n_iter=40, n_burnin=10, thin=4)',
          np.allclose(f, r * 7.0 / 8.0, rtol=2e-6, atol=0))

    # ---- 7. sanity: the estimates track the simulated effects -------------------------------------
    R = []
    import h5py
    for chrom in (21, 22):
        with h5py.File(ref.hdf5(chrom), 'r') as h:
            R += [np.array(h['blk_%d' % (i + 1)]['ldblk']) for i in range(len(h))]
    info2 = [(c, s_, bp, a1, a2, frq) for c, s_, bp, a1, a2, frq in info]
    rs = np.random.RandomState(9)
    m = len(info2)
    btrue = np.where(rs.random_sample(m) < 0.05, rs.standard_normal(m), 0.0)
    btrue *= math.sqrt(0.4 / (btrue ** 2).sum())
    nn = 100000
    with open(D + '/target2.bim', 'w') as fb, open(D + '/sst_true.txt', 'w') as fs:
        fs.write('SNP\tA1\tA2\tBETA\tSE\n')
        off = 0
        for Rk in R:
            k = Rk.shape[0]
            w, V = np.linalg.eigh(Rk)
            z = Rk @ btrue[off:off + k] + (V * np.sqrt(np.clip(w, 0, None))) @ rs.standard_normal(k) / math.sqrt(nn)
            for j in range(k):
                c, s_, bp, a1, a2, frq = info2[off + j]
                fb.write('%d\t%s\t0\t%d\t%s\t%s\n' % (c, s_, bp, a1, a2))
                fs.write('%s\t%s\t%s\t%.8f\t%.8e\n' % (s_, a1, a2, z[j], 1 / math.sqrt(nn)))
            off += k
    os.makedirs(D + '/true')
    run_fast(['--ref_dir=' + D + '/ldblk_1kg_test', '--bim_prefix=' + D + '/target2', '--sst_file=' + D + '/sst_true.txt',
              '--n_gwas=%d' % nn, '--out_dir=' + D + '/true/t', '--chrom=21,22', '--seed=1', '--n_iter=300',
              '--n_burnin=100', '--beta_std=TRUE', '--n_threads=2'])
    est = np.concatenate([load_eff(D + '/true/t_pst_eff_a1_b0.5_phiauto_chr%d.txt' % c) for c in (21, 22)])
    marg = np.array([float(l.split()[3]) for l in list(open(D + '/sst_true.txt'))[1:]])
    r_est, r_marg = np.corrcoef(est, btrue)[0, 1], np.corrcoef(marg, btrue)[0, 1]
    check('posterior means track simulated effects (r = %.3f; marginal effects r = %.3f)' % (r_est, r_marg),
          r_est > 0.6 and r_est > r_marg)


if __name__ == '__main__':
    main()
