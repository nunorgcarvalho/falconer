#!/usr/bin/env python3
"""
Self-contained smoke test (no reference data, no LDSC install needed; ~20 s).

Builds a small synthetic PLINK data set with LD and missing genotypes, then checks that
fastldsc's independent code paths agree with each other:

  * --l2 through the C kernel            vs  the NumPy/BLAS reference implementation
  * --l2 for 3 annotation files in one pass  vs  three separate runs
  * --l2 with 1 thread                   vs  4 threads
  * --h2 / --rg single-pass C regressions vs the generic NumPy regression code
  * fast table parser / byte-hash SNP join vs pandas read_csv / merge

Equivalence with LDSC itself is established by bench/ (it needs LDSC and real data).

usage: python3 tests/selfcheck.py [workdir]
"""
import gzip
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FAST = [sys.executable, os.path.join(HERE, '..', 'fastldsc.py')]
rng = np.random.default_rng(7)
fails = []


def run(args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    r = subprocess.run(FAST + args + ['--quiet'], env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        print(r.stderr.decode()[-2000:])
        raise SystemExit('command failed: ' + ' '.join(args))


def text(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt') as f:
        return f.read()


def check(name, ok):
    print('%-66s %s' % (name, 'ok' if ok else 'FAILED'))
    if not ok:
        fails.append(name)


def same_l2(a, b):
    return all(text(a + s) == text(b + s) for s in ('.l2.ldscore.gz', '.l2.M', '.l2.M_5_50'))


def make_panel(prefix, n=203, m=3000):
    # haplotypes with LD: each SNP copies its predecessor with prob. 0.9 (per founder block)
    freq = rng.uniform(0.03, 0.5, m)
    hap = np.zeros((2 * n, m), dtype=np.int8)
    hap[:, 0] = rng.random(2 * n) < freq[0]
    for j in range(1, m):
        fresh = (rng.random(2 * n) < freq[j]).astype(np.int8)
        copy = rng.random(2 * n) < (0.2 if j % 150 == 0 else 0.92)
        hap[:, j] = np.where(copy, hap[:, j - 1], fresh)
    g = hap[:n] + hap[n:]                       # 0/1/2 copies of A2
    code = np.array([0, 2, 3], dtype=np.uint8)[g]   # PLINK: 00 hom A1, 10 het, 11 hom A2
    miss = rng.random((n, m)) < 0.004
    miss[:, rng.random(m) < 0.6] = False        # most SNPs fully called
    code[miss] = 1
    bps = (n + 3) // 4
    packed = np.zeros((m, bps), dtype=np.uint8)
    for i in range(n):
        packed[:, i // 4] |= code[i] << (2 * (i % 4))
    with open(prefix + '.bed', 'wb') as f:
        f.write(bytes([0x6c, 0x1b, 0x01]))
        f.write(packed.tobytes())
    bim = pd.DataFrame({'CHR': 1, 'SNP': ['rs%d' % j for j in range(m)],
                        'CM': np.round(np.cumsum(rng.exponential(0.002, m)), 6),
                        'BP': np.cumsum(rng.integers(50, 2000, m)),
                        'A1': rng.choice(['A', 'T'], m), 'A2': rng.choice(['C', 'G'], m)})
    bim.to_csv(prefix + '.bim', sep='\t', header=False, index=False)
    pd.DataFrame({0: ['f%d' % i for i in range(n)], 1: ['i%d' % i for i in range(n)],
                  2: 0, 3: 0, 4: 0, 5: -9}).to_csv(prefix + '.fam', sep=' ', header=False, index=False)
    return bim


def mesc_sldp_checks():
    """Component checks for fastmesc / fastsldp (no external data, no PLINK / GCTA)."""
    from fastldsc import sldp as S
    rng = np.random.default_rng(7)
    # --- shared REML (falconer.reml): likelihood, score and Hessian against dense algebra
    from falconer import penreg, reml as R
    n, m, q = 150, 60, 3
    Z = rng.normal(size=(n, m))
    Z = (Z - Z.mean(0)) / Z.std(0)
    X = rng.normal(size=(n, q - 1))
    y = Z @ rng.normal(size=m) * 0.08 + rng.normal(size=n) + X @ rng.normal(size=q - 1)
    A = Z @ Z.T / m
    Sg, U = np.linalg.eigh(A)
    Xf = np.c_[np.ones(n), X]
    mod = R._Model(U.T @ y, U.T @ Xf, [Sg, np.ones(n)])
    th = np.array([0.3, 0.9])
    st = mod.at(th)
    V = th[0] * A + th[1] * np.eye(n)
    Vi = np.linalg.inv(V)
    P = Vi - Vi @ Xf @ np.linalg.solve(Xf.T @ Vi @ Xf, Xf.T @ Vi)
    Py = P @ y
    comps = [A, np.eye(n)]
    g0 = np.array([-0.5 * (np.trace(P @ c) - Py @ c @ Py) for c in comps])
    H0 = np.array([[Py @ ci @ P @ cj @ Py - 0.5 * np.sum((P @ ci) * (P @ cj).T) for cj in comps] for ci in comps])
    l0 = -0.5 * (np.linalg.slogdet(V)[1] + np.linalg.slogdet(Xf.T @ Vi @ Xf)[1] + y @ Py)
    check('core: REML logL / score / Hessian in the eigen-basis == dense formulas',
          abs(st['logL'] - l0) < 1e-8 and np.allclose(st['R'], g0, rtol=1e-8) and np.allclose(0.5 * st['M'], H0, rtol=1e-8))
    fit = R.reml(A, y, X)
    stf = mod.at(np.array([fit['vg'], fit['ve']]))
    check('core: REML estimate is a stationary point (h2 > 0) with a valid LRT',
          fit['hsq'] > 0 and np.abs(stf['R']).max() < 1e-6 and 0 <= fit['pval'] <= 0.5 and fit['hsq_se'] > 0)
    # --- shared lasso (falconer.penreg): optimality (KKT) conditions at the fitted penalty
    Xs = rng.normal(size=(40, 120))
    Xs = np.ascontiguousarray((Xs - Xs.mean(1, keepdims=True)) / Xs.std(1, ddof=1, keepdims=True))
    yl = Xs[3] * 0.5 - Xs[17] * 0.4 + rng.normal(size=120)
    yl = (yl - yl.mean()) / yl.std(ddof=1)
    lam_t = penreg.h2_penalty(penreg.null_max_median(Xs, seed=1), 0.3, 120)
    lam_p, a0_p, b_p = penreg.path(Xs, np.arange(120), yl, 1.0, lam=lam_t * np.array(penreg.LASSO_STEPS), thr=1e-12)
    b = b_p[-1]
    grad = Xs @ (yl - a0_p[-1] - Xs.T @ b) / 120.0
    act = b != 0
    check('core: lasso solution satisfies the KKT conditions',
          act.any() and np.allclose(grad[act], lam_t * np.sign(b[act]), atol=1e-6) and
          (np.abs(grad[~act]) <= lam_t + 1e-6).all())
    # --- SLDP: thin decompositions == SLDP's full SVDs; sign-flip null == NumPy stream
    Xt = rng.normal(size=(90, 40))                     # 90 SNPs x 40 individuals
    Xt = (Xt - Xt.mean(1, keepdims=True)) / Xt.std(1, keepdims=True)
    mask = rng.random(90) < 0.5
    (U1, s1), (U2, s2) = S.block_svds(Xt, mask, 95, True)
    Xp = Xt[mask].T
    Uf, sf, _ = np.linalg.svd(Xp.T)
    sf = np.r_[sf ** 2 / 40, np.zeros(Uf.shape[0] - len(sf))]
    k = int(np.argmax(np.cumsum(sf) / sf.sum() >= 0.95))
    R2 = Xp.T @ (Xt.T @ Xt) @ Xp / 40.0 ** 2
    Ug, sg, _ = np.linalg.svd(R2)
    k2 = int(np.argmax(np.cumsum(sg) / sg.sum() >= 0.95))
    rec = lambda U_, s_: (U_ * s_) @ U_.T  # noqa: E731
    check('sldp: thin SVD / small eigen-problem == full SVDs of R and R2',
          len(s1) == k and len(s2) == k2 and np.allclose(rec(U1, s1), rec(Uf[:, :k], sf[:k]), atol=1e-10) and
          np.allclose(rec(U2, s2), rec(Ug[:, :k2], sg[:k2]), atol=1e-10))
    qv = rng.normal(size=37)
    np.random.seed(3)
    np.random.random(1)                                # odd position in the stream
    a = S.signflip(qv, 300000)
    nxt_a = np.random.random()
    os.environ['FASTLDSC_NO_FASTFLIP'] = '1'
    np.random.seed(3)
    np.random.random(1)
    b = S.signflip(qv, 300000)
    nxt_b = np.random.random()
    del os.environ['FASTLDSC_NO_FASTFLIP']
    check('sldp: C sign-flip null == NumPy legacy stream (same p, same generator state)',
          a == b and nxt_a == nxt_b)


def main():
    w = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix='fastldsc_selfcheck_')
    os.makedirs(w, exist_ok=True)
    p = os.path.join(w, 'panel')
    bim = make_panel(p)
    m = len(bim)
    ann = bim[['CHR', 'BP', 'SNP', 'CM']].copy()
    ann['base'] = 1
    ann['bin'] = (rng.random(m) < 0.3).astype(int)
    ann['rare'] = (rng.random(m) < 0.02).astype(int)
    ann['cont'] = np.round(rng.normal(size=m), 5)
    ann.to_csv(p + '.annot.gz', sep='\t', index=False)
    for k in range(3):
        a = bim[['CHR', 'BP', 'SNP', 'CM']].copy()
        a['ct%d' % k] = (rng.random(m) < 0.1).astype(int)
        a.to_csv('%s.ct%d.annot.gz' % (p, k), sep='\t', index=False)

    # ---- LD Scores -----------------------------------------------------
    base = ['--l2', '--bfile', p, '--ld-wind-cm', '1']
    nok = {'FASTLDSC_NO_KERNEL': '1'}
    run(base + ['--out', p + '.k1', '--n-threads', '1'])
    run(base + ['--out', p + '.k4', '--n-threads', '4'])
    run(base + ['--out', p + '.np'], nok)
    check('l2: C kernel == NumPy reference (missing genotypes)', same_l2(p + '.k1', p + '.np'))
    check('l2: 1 thread == 4 threads', same_l2(p + '.k1', p + '.k4'))
    run(base + ['--annot', p + '.annot.gz', '--out', p + '.ak', '--n-threads', '2'])
    run(base + ['--annot', p + '.annot.gz', '--out', p + '.an'], nok)
    check('l2 + annotations: C kernel == NumPy reference', same_l2(p + '.ak', p + '.an'))
    kb = ['--l2', '--bfile', p, '--ld-wind-kb', '300', '--chunk-size', '17', '--maf', '0.05']
    run(kb + ['--out', p + '.wk'])
    run(kb + ['--out', p + '.wn'], nok)
    check('l2: kb window, odd chunk size, MAF filter', same_l2(p + '.wk', p + '.wn'))
    run(base + ['--annot', ','.join('%s.ct%d.annot.gz' % (p, k) for k in range(3)),
                '--out', ','.join('%s.multi%d' % (p, k) for k in range(3))])
    ok = True
    for k in range(3):
        run(base + ['--annot', '%s.ct%d.annot.gz' % (p, k), '--out', '%s.single%d' % (p, k)])
        ok &= same_l2('%s.multi%d' % (p, k), '%s.single%d' % (p, k))
    check('l2: 3 annotation files in one pass == 3 separate runs', ok)

    # ---- parser ----------------------------------------------------------
    from fastldsc import fastio
    if fastio.available():
        f = p + '.ak.l2.ldscore.gz'
        t = fastio.read_table(f, string_cols=('SNP',))
        ref = pd.read_csv(f, sep=r'\s+')
        num = [c for c in ref.columns if c != 'SNP']
        ok = t is not None and (t.values.view(np.uint64) == ref[num].to_numpy(float).view(np.uint64)).all() \
            and (t.strings['SNP'] == ref['SNP'].to_numpy()).all()
        check('fast table parser == pandas (bit for bit)', bool(ok))

    # ---- regressions -------------------------------------------------------
    # single-chromosome reference: weights = the unpartitioned scores
    ld = pd.read_csv(p + '.k1.l2.ldscore.gz', sep='\t')
    Mtot = float(open(p + '.k1.l2.M_5_50').read().split()[0])
    for t_, (h2, N) in enumerate([(0.5, 4000), (0.3, 6000)]):
        chi_mean = 1 + N * h2 * ld['L2'].clip(lower=0).values / Mtot
        z = rng.normal(size=m) * np.sqrt(chi_mean)
        if t_ == 1:
            z = 0.5 * z + 0.5 * prev
        prev = z
        df = pd.DataFrame({'SNP': ld['SNP'], 'A1': bim['A1'], 'A2': bim['A2'],
                           'N': ['%.3f' % N] * m, 'Z': ['%.3f' % v for v in z]})
        if t_ == 1:
            fl = rng.random(m) < 0.5
            df.loc[fl, ['A1', 'A2']] = df.loc[fl, ['A2', 'A1']].values
            df.loc[fl, 'Z'] = ['%.3f' % -v for v in z[fl]]
        df.loc[rng.random(m) < 0.01, ['A1', 'A2', 'N', 'Z']] = ''
        df[rng.random(m) > 0.03].to_csv('%s.t%d.sumstats.gz' % (p, t_), sep='\t', index=False)
    uni = ['--ref-ld', p + '.k1', '--w-ld', p + '.k1', '--n-blocks', '50', '--print-delete-vals']
    gen = {'FASTLDSC_NO_FAST1D': '1'}

    def close(a, b, sufs):
        return all(np.allclose(np.loadtxt(a + s), np.loadtxt(b + s), rtol=1e-8, atol=1e-12) for s in sufs)

    for tag, extra in (('two-step', []), ('constrained intercept', ['--intercept-h2', '1.0']),
                       ('chisq-max', ['--chisq-max', '20'])):
        run(['--h2', p + '.t0.sumstats.gz', '--out', p + '.h2a'] + uni + extra)
        run(['--h2', p + '.t0.sumstats.gz', '--out', p + '.h2b'] + uni + extra, gen)
        check('h2 (%s): single-pass C == generic NumPy' % tag, close(p + '.h2a', p + '.h2b', ['.delete']))
    rg = ['--rg', '%s.t0.sumstats.gz,%s.t1.sumstats.gz' % (p, p)]
    for tag, extra in (('IRWLS', []), ('two-step', ['--two-step', '30'])):
        run(rg + ['--out', p + '.rga'] + uni + extra)
        run(rg + ['--out', p + '.rgb'] + uni + extra, gen)
        pre = 'panel.t0.sumstats.gz_panel.t1.sumstats.gz'
        check('rg (%s): single-pass C == generic NumPy' % tag,
              close(p + '.rga' + pre, p + '.rgb' + pre, ['.hsq1.delete', '.hsq2.delete', '.gencov.delete']))
    run(rg + ['--out', p + '.rgc'] + uni, {'FASTLDSC_NO_HASHJOIN': '1', 'FASTLDSC_NO_FASTIO': '1'})
    run(rg + ['--out', p + '.rga'] + uni)
    keep = lambda f: [ln for ln in text(f).splitlines() if 'SNPs' in ln or ln.startswith(('Genetic', 'Total Observed', 'Intercept'))]  # noqa: E731
    check('sumstats: C parser + byte-hash join == pandas read_csv + merge',
          keep(p + '.rga.log') == keep(p + '.rgc.log') and
          close(p + '.rga' + pre, p + '.rgc' + pre, ['.hsq1.delete', '.hsq2.delete', '.gencov.delete']))
    run(rg + ['--out', p + '.rgall', '--rg-all-pairs'] + uni[:-1])
    tab = pd.read_csv(p + '.rgall.rg.tsv', sep='\t')
    log = text(p + '.rga.log')
    line = [ln for ln in log.splitlines() if ln.startswith('Genetic Correlation:')][0]
    check('rg: --rg-all-pairs == pairwise --rg', abs(float(line.split()[2]) - tab.rg[0]) < 5e-5)
    import shutil
    shutil.copy(p + '.annot.gz', p + '.ak.annot.gz')   # LDSC looks for <ref-ld prefix>.annot.gz
    part = ['--ref-ld', p + '.ak', '--w-ld', p + '.k1', '--n-blocks', '50', '--overlap-annot',
            '--not-M-5-50', '--print-coefficients']
    run(['--h2', p + '.t0.sumstats.gz', '--out', p + '.part1'] + part)
    run(['--h2', '%s.t0.sumstats.gz,%s.t1.sumstats.gz' % (p, p), '--out', p + '.partm', '--n-threads', '2'] + part)
    a = pd.read_csv(p + '.part1.results', sep='\t')
    b = pd.read_csv(p + '.partm.panel.t0.results', sep='\t')
    check('partitioned h2: many-trait mode == single-trait run',
          np.allclose(a.iloc[:, 1:].to_numpy(float), b.iloc[:, 1:].to_numpy(float), rtol=1e-9, equal_nan=True))
    mesc_sldp_checks()
    print('\n%s (%s)' % ('ALL CHECKS PASSED' if not fails else '%d CHECK(S) FAILED' % len(fails), w))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    sys.path.insert(0, os.path.join(HERE, '..'))
    main()
