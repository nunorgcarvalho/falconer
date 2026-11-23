#!/usr/bin/env python3
"""Self-contained check of `falconer magma` (no external files, no MAGMA binary): a panel with
LD and some missing genotype calls, genes of different sizes (some large enough to be cut into
blocks), GWAS simulated under the null from the panel's LD and with one causal gene.

Checks: the tail probability of a weighted chi-square sum against closed forms and a direct
convolution, down to 1e-250; annotation; the gene statistics against a plain re-computation
from the genotypes; identical output for traits run together or alone, with 1 or 2 worker
processes, and for the two input formats; traits that report different SNPs; calibration under
the null; the gene-set regression against a dense generalised-least-squares solve; the warning
for a GWAS with few SNPs.

usage: python3 magma/tests/selfcheck.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy import integrate, stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from falconer import geno, magma as M  # noqa: E402

OK = True


def check(cond, what):
    global OK
    print('%-88s %s' % (what, 'ok' if cond else 'FAILED'))
    OK &= bool(cond)


def write_bed(prefix, G, bp):
    """G: individuals x SNPs, dosages 0/1/2 or -1 for a missing call"""
    n, m = G.shape
    code = np.array([1, 3, 2, 0], dtype=np.uint8)[G.astype(int) + 1]
    pad = np.zeros(((n + 3) // 4 * 4, m), dtype=np.uint8)
    pad[:n] = code
    by = (pad[0::4] | (pad[1::4] << 2) | (pad[2::4] << 4) | (pad[3::4] << 6)).T
    with open(prefix + '.bed', 'wb') as f:
        f.write(bytes([0x6c, 0x1b, 1]))
        f.write(np.ascontiguousarray(by).tobytes())
    with open(prefix + '.bim', 'w') as f:
        for j in range(m):
            f.write('7\trs%d\t0\t%d\tA\tC\n' % (j + 1, bp[j]))
    with open(prefix + '.fam', 'w') as f:
        for i in range(n):
            f.write('f%d i%d 0 0 0 -9\n' % (i, i))


def run(args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'magma', 'magma.py')] + [str(x) for x in args],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if r.returncode:
        print(r.stdout)
        raise SystemExit('falconer magma failed')
    return r.stdout


def same(a, b):
    return open(a).read() == open(b).read()


def magma_corr(X, miss):
    """correlation matrix of SNPs as MAGMA computes it (X: SNPs x individuals, -1 = missing):
    means and products over observed calls, products rescaled for the missing ones"""
    k, n = X.shape
    C = np.empty((k, k))
    Xc = np.where(X < 0, 0.0, X - np.array([x[x >= 0].mean() for x in X])[:, None])
    for i in range(k):
        for j in range(k):
            mi, mj = (X[i] < 0).sum(), (X[j] < 0).sum()
            if i == j:
                sc = n / (n - mi)
            elif mi == 0 or mj == 0:
                sc = n / (n - mi) * n / (n - mj)
            else:
                sc = n / (n - ((X[i] < 0) | (X[j] < 0)).sum())
            C[i, j] = (Xc[i] * Xc[j]).sum() * sc
    d = np.sqrt(np.diag(C))
    return C / d[:, None] / d[None, :]


def main():
    rng = np.random.RandomState(7)
    # ---------------------------------------------------------------- tail probability
    worst = 0.0
    for n in (2, 3, 7, 40, 200):
        lam = np.full(n, 0.7)
        q = 0.7 * stats.chi2.isf([0.999, 0.5, 1e-3, 1e-9, 1e-30, 1e-250], n)
        worst = max(worst, np.abs(M.wchisq_sf(lam, q) / stats.chi2.sf(q / 0.7, n) - 1).max())
    for l1, l2 in ((1.0, 0.5), (1.0, 0.98), (3.0, 1e-3)):
        for q in (0.05, 2.0, 30.0, 400.0):
            ex = (l1 * np.exp(-q / (2 * l1)) - l2 * np.exp(-q / (2 * l2))) / (l1 - l2)
            worst = max(worst, abs(M.wchisq_sf([l1, l2, l2, l1], q) / ex - 1))
    check(worst < 1e-7, 'tail probability: closed forms down to 1e-250 (max relative error %.1e)' % worst)
    worst = 0.0
    for l1, l2 in ((1.0, 0.3), (1.99, 0.01), (1.0, 1e-4)):          # two SNPs, from moderate to almost complete LD
        for q in (0.5, 4.0, 15.0, 60.0):
            f = lambda y: stats.norm.pdf(y) * stats.chi2.sf(max(q - l2 * y * y, 0.0) / l1, 1)        # noqa: E731
            y0 = np.sqrt(q / l2)                              # beyond y0 the second component alone exceeds q
            ex = 2.0 * (integrate.quad(f, 0.0, min(y0, 40.0), epsabs=0, epsrel=1e-12, limit=500)[0] + stats.norm.sf(y0))
            worst = max(worst, abs(M.wchisq_sf([l1, l2], q) / ex - 1))
    check(worst < 1e-6, 'tail probability: two components against a direct convolution (%.1e)' % worst)
    lam = rng.gamma(0.4, 1.0, 12) + 1e-3
    q = lam.sum() * np.array([0.3, 1.0, 2.5, 8.0])
    py = np.array([M._wchisq_sf_py(lam, x, M.TOL) for x in q])
    check(np.abs(py / M.wchisq_sf(lam, q) - 1).max() < 1e-7, 'tail probability: C kernel and NumPy fallback agree')

    # ---------------------------------------------------------------- panel, genes, GWAS
    n, m = 240, 1500
    H = rng.randn(2, n, m)
    for h in H:
        for j in range(1, m):
            h[:, j] = 0.93 * h[:, j - 1] + np.sqrt(1 - 0.93 ** 2) * h[:, j]
    thr = rng.uniform(-0.8, 0.8, m)
    G = (H[0] > thr).astype(int) + (H[1] > thr)
    G[:, 50] = 0                                              # a monomorphic SNP
    for j in rng.choice(m, 60, replace=False):               # missing calls (a few SNPs, a few individuals)
        G[rng.choice(n, rng.randint(1, 8), replace=False), j] = -1
    G[rng.choice(n, 30, replace=False), 70] = -1             # more than 5% missing: dropped
    bp = np.cumsum(rng.randint(200, 2000, m)) + 100000
    with tempfile.TemporaryDirectory() as d:
        P = os.path.join(d, 'panel')
        write_bed(P, G, bp)
        # genes: (start index, number of SNPs); two of them have more SNPs than n / 2 = 120
        spans = [(0, 5), (3, 30), (40, 2), (45, 60), (120, 150), (200, 20), (300, 260), (600, 12), (640, 80), (900, 3), (905, 40), (1200, 100), (1400, 60)]
        with open(os.path.join(d, 'genes.loc'), 'w') as f:
            for k, (a, c) in enumerate(spans):
                f.write('%d 7 %d %d %s G%d\n' % (1000 + k, bp[a], bp[a + c - 1], '+-'[k % 2], k))
        out = run(['--annotate', '--snp-loc', P + '.bim', '--gene-loc', os.path.join(d, 'genes.loc'), '--window', '3,1', '--out', os.path.join(d, 'ann')])
        ann = M.read_annot(os.path.join(d, 'ann.genes.annot'))
        good = len(ann) == len(spans)
        for k, (a, c) in enumerate(spans):
            up, dn = (3000, 1000) if k % 2 == 0 else (1000, 3000)
            want = ['rs%d' % (j + 1) for j in range(m) if bp[a] - up <= bp[j] <= bp[a + c - 1] + dn]
            got = [g for g in ann if g[0] == str(1000 + k)][0]
            good &= got[4] == want and got[2] == bp[a] - up and got[3] == bp[a + c - 1] + dn
        check(good, 'annotation: SNPs of every gene, window by strand')

        bed = geno.Bed(P)
        X = bed.standardized(np.arange(m), mode=2, zero_mono=True)
        T0 = 60                                                # null traits: Z = X'u / sqrt(n - 1) has the panel's LD
        Z = X @ rng.randn(n, T0) / np.sqrt(n - 1.0)
        files = []
        for t in range(T0):
            fn = os.path.join(d, 'null%d.sumstats' % t)
            with open(fn, 'w') as f:
                f.write('SNP A1 A2 Z N\n')
                for j in range(m):
                    f.write('rs%d A C %.6f %d\n' % (j + 1, Z[j, t], 20000 + 10 * (j % 7)))
            files.append(fn)
        # trait A: a causal SNP in gene 4; trait B: the same Z but 40 SNPs missing (other SNP sets in some genes);
        # trait C: trait A as a MAGMA p-value file
        zA = Z[:, 0] + 6.0 * (X @ X[160]) / (n - 1.0)
        drop = set(rng.choice(m, 40, replace=False).tolist())
        fa, fb, fc = [os.path.join(d, x) for x in ('A.sumstats', 'B.sumstats', 'C.pval')]
        with open(fa, 'w') as f, open(fb, 'w') as g, open(fc, 'w') as h:
            f.write('SNP A1 A2 Z N\n'); g.write('SNP A1 A2 Z N\n'); h.write('SNP P N\n')          # noqa: E702
            for j in range(m):
                f.write('rs%d A C %.6f 50000\n' % (j + 1, zA[j]))
                h.write('rs%d %.15g 50000\n' % (j + 1, 2 * stats.norm.sf(abs(round(zA[j], 6)))))
                if j not in drop:
                    g.write('rs%d A C %.6f 50000\n' % (j + 1, zA[j]))
        annf = os.path.join(d, 'ann.genes.annot')
        sets = os.path.join(d, 'sets.txt')
        with open(sets, 'w') as f:
            f.write('S1 1000 1003 1004 1007\nS2 1001 1002 1005 1006 1008 1010\nS3 1004 1011 1012\n')
        base = ['--bfile', P, '--gene-annot', annf, '--set-annot', sets]
        run(base + ['--sumstats', fa, fb, files[0], files[1], '--pval', fc, '--names', 'A', 'B', 'n0', 'n1', 'C', '--out', os.path.join(d, 'all')])
        run(base + ['--sumstats', fa, fb, files[0], files[1], '--pval', fc, '--names', 'A', 'B', 'n0', 'n1', 'C', '--threads', 2, '--out', os.path.join(d, 'thr')])
        good = True
        for nm, fn, kind in (('A', fa, '--sumstats'), ('B', fb, '--sumstats'), ('n1', files[1], '--sumstats')):
            run(base + [kind, fn, '--names', nm, '--out', os.path.join(d, 'one')])
            for ext in ('genes.out', 'genes.raw', 'gsa.out'):
                good &= same(os.path.join(d, 'one.%s.%s' % (nm, ext)), os.path.join(d, 'all.%s.%s' % (nm, ext)))
        check(good, 'traits in one call = one call per trait (also for a trait with other SNPs)')
        check(all(same(os.path.join(d, 'all.%s.%s' % (nm, ext)), os.path.join(d, 'thr.%s.%s' % (nm, ext)))
                  for nm in 'AB' for ext in ('genes.out', 'genes.raw', 'gsa.out')), '1 and 2 worker processes: identical files')
        ra, rc = M.read_genes_raw(os.path.join(d, 'all.A.genes.raw')), M.read_genes_raw(os.path.join(d, 'all.C.genes.raw'))
        check(np.abs(ra.z - rc.z).max() < 1e-4 and all(np.allclose(x, y) for x, y in zip(ra.corr, rc.corr)), 'Z-score input = p-value input')

        # plain re-computation of the gene statistics (genes of one block, no SNP subsampling in MAGMA: < 100 SNPs)
        raw = bed.standardized(np.arange(m), mode=-1)
        keep, mac, miss = M.panel_qc(bed, np.arange(m))
        check(not keep[50] and not keep[70] and keep.sum() == m - 2, 'panel QC: monomorphic SNP and SNP with > 5% missing calls dropped')
        import pandas as pd
        go = pd.read_csv(os.path.join(d, 'all.B.genes.out'), sep=r'\s+', dtype={'GENE': str}).set_index('GENE')
        rb = M.read_genes_raw(os.path.join(d, 'all.B.genes.raw'))
        worst_p = worst_c = 0.0
        good = True
        Rs = {}
        for g in ann:
            idx = np.array([int(s[2:]) - 1 for s in g[4]])
            idx = idx[keep[idx] & ~np.isin(idx, list(drop))]
            good &= go.NSNPS[g[0]] == len(idx)
            if len(idx) >= 100:
                continue
            R = magma_corr(raw[idx], miss[idx])
            Rs[g[0]] = (idx, np.sqrt((R * R).sum()))
            ev = np.linalg.eigvalsh(R)
            lam = ev[ev > 1e-4 * ev[ev > 0].sum() / len(idx)]
            p = M.wchisq_sf(lam, np.round(zA[idx], 6) @ np.round(zA[idx], 6)) if len(idx) > 1 else stats.chi2.sf(round(zA[idx[0]], 6) ** 2, 1)
            worst_p = max(worst_p, abs(go.P[g[0]] / p - 1))
        names = list(rb.gene)
        for i, gname in enumerate(names):                      # correlation with the gene just before
            if i and len(rb.corr[i]) and gname in Rs and names[i - 1] in Rs:
                (ia, sa), (ib, sb) = Rs[names[i - 1]], Rs[gname]
                Rab = magma_corr(raw[np.concatenate([ia, ib])], miss[np.concatenate([ia, ib])])[:len(ia), len(ia):]
                # pairs of SNPs that both have missing calls are scaled approximately between genes: allow for it
                worst_c = max(worst_c, abs(rb.corr[i][-1] - min((Rab * Rab).sum() / (sa * sb), 1.0)))
        check(good and worst_p < 2e-4, 'gene p-values = plain re-computation from the genotypes (max relative difference %.1e)' % worst_p)
        check(worst_c < 2e-3, 'gene-gene correlations = sum r^2 / sqrt(sum r^2 sum r^2) (max difference %.1e)' % worst_c)
        check(go.NSNPS.max() > n // 2 and go.P.notna().all() and (go.NPARAM >= 1).all(), 'genes larger than half the panel are analysed in blocks')
        ga = pd.read_csv(os.path.join(d, 'all.A.genes.out'), sep=r'\s+', dtype={'GENE': str}).set_index('GENE')
        check(ga.P['1004'] < 1e-4 and ga.P['1004'] == ga.P.min(), 'the gene with the causal SNP has the smallest p-value (%.1e)' % ga.P.min())

        # calibration: all null traits in one call
        run(['--bfile', P, '--gene-annot', annf, '--sumstats'] + files + ['--out', os.path.join(d, 'cal') + os.sep])
        pv = np.concatenate([pd.read_csv(os.path.join(d, 'cal', 'null%d.genes.out' % t), sep=r'\s+').P.values for t in range(T0)])
        fpr = (pv < 0.05).mean()
        check(abs(fpr - 0.05) < 4 * np.sqrt(0.05 * 0.95 / len(pv)) and stats.kstest(pv, 'uniform').pvalue > 1e-3,
              'null GWAS: %d gene p-values uniform (fraction below 0.05: %.3f)' % (len(pv), fpr))

        # gene-set analysis against a dense GLS solve
        r = M.read_genes_raw(os.path.join(d, 'all.A.genes.raw'))
        res = M.gene_set_analysis([r], M.read_sets(sets), log=lambda s: None)[0]
        Gn = len(r.gene)
        C = np.eye(Gn)
        for i in range(Gn):
            for k, v in enumerate(r.corr[i]):
                C[i, i - len(r.corr[i]) + k] = C[i - len(r.corr[i]) + k, i] = v ** 1.1
        ev, V = np.linalg.eigh(C)                               # here all genes are one block of linked genes
        one_block = all(len(c) > 0 for c in r.corr[1:])
        W = (V[:, ev > 0.1] / ev[ev > 0.1]) @ V[:, ev > 0.1].T
        _, Xc = M._covariates(r)
        X0 = np.column_stack([np.ones(Gn), Xc])
        z = np.clip(r.z, -3, r.z.mean() + 6 * r.z.std(ddof=1))
        zr = z - X0 @ np.linalg.pinv(X0.T @ W @ X0, rcond=1e-5 / X0.shape[1]) @ (X0.T @ W @ z)
        good = one_block
        for k, nm in enumerate(res['names']):
            ind = np.array([g in M.read_sets(sets)[nm] for g in r.gene], dtype=float)
            D = np.column_stack([np.ones(Gn), ind])
            A = np.linalg.inv(D.T @ W @ D)
            b = A @ (D.T @ W @ zr)
            e = zr - D @ b
            se = np.sqrt(e @ W @ e / ((ev > 0.1).sum() - 2) * A[1, 1])
            good &= abs(res['beta'][k] - b[1]) < 1e-8 and abs(res['se'][k] - se) < 1e-8
        check(good and len(res['names']) == 3, 'gene-set regression = dense generalised least squares')
        g1 = pd.read_csv(os.path.join(d, 'all.A.gsa.out'), sep=r'\s+', comment='#')
        check(np.allclose(g1.BETA.values, res['beta'], rtol=2e-4, atol=1e-6), 'gene sets from results in memory = from the .genes.raw file')

        # a GWAS with few of the panel's SNPs
        fs = os.path.join(d, 'sparse.sumstats')
        with open(fs, 'w') as f:
            f.write('SNP A1 A2 Z N\n')
            for j in range(0, m, 3):
                f.write('rs%d A C %.6f 50000\n' % (j + 1, zA[j]))
        out = run(['--bfile', P, '--gene-annot', annf, '--sumstats', fs, '--out', os.path.join(d, 'sp')])
        check('falconer impute' in out, 'a GWAS with a third of the SNPs gets the imputation warning')
    print('ALL OK' if OK else 'SOME CHECKS FAILED')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
