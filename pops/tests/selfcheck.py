#!/usr/bin/env python3
"""Self-contained check of `falconer pops` (no external files, no cluster).

A small world is simulated: genes on four chromosomes (one of them "6" with genes in the HLA
range), banded gene-gene correlations written as MAGMA `.genes.raw` / `.genes.out` files, a
gene x feature matrix in the published layout (with a constant feature, a duplicated feature
and control features), and three traits whose gene scores are features x effects + correlated
noise.

Checks: the command against a textbook dense implementation of the published algorithm
(dense inverse Cholesky factors, explicit projections, the ridge solved for every penalty,
leave-one-out errors from the n x n matrix) for the default fit and for a left-out chromosome;
the leave-one-out formula against actually refitting without a gene; both branches of the
ridge (more genes than features and the reverse); the same output (to 1e-8; the order of the sums differs) for 1 and 3 worker
processes, for traits run together or alone, for the published and the native layout of the
features; traits sharing one whitening when the error-covariance ridge is fixed; that the
leave-one-chromosome-out scores track the simulated signal.  If scikit-learn is installed the
ridge is also compared with RidgeCV.

usage: python3 pops/tests/selfcheck.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import scipy.stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from falconer import pops as P  # noqa: E402

OK = True
WORST = [0.0]            # largest relative difference seen by same_files


def check(cond, what):
    global OK
    print('%-86s %s' % (what, 'ok' if cond else 'FAILED'))
    OK &= bool(cond)


def run(args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'pops', 'pops.py')] + args, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    if r.returncode != 0:
        print(r.stdout)
        raise SystemExit('falconer pops failed')
    return r.stdout


def make_world(d, rng):
    chroms = {'1': 260, '6': 180, '9': 150, '21': 90}
    ids, chrs, tss = [], [], []
    for c, m in chroms.items():
        for i in range(m):
            ids.append('G%s_%03d' % (c, i))
            chrs.append(c)
            tss.append(1e6 + i * 2.5e5)                 # chromosome 6: genes 76-156 fall in 20-40 Mb (HLA)
    ids += ['GX_%02d' % i for i in range(15)]           # in the annotation and the features, not in MAGMA
    chrs += ['9'] * 15
    tss += [9e8 + i for i in range(15)]
    n_all = len(ids)
    pd.DataFrame({'ENSGID': ids, 'NAME': ids, 'CHR': chrs, 'START': np.array(tss, dtype=int),
                  'END': np.array(tss, dtype=int) + 1000, 'TSS': np.array(tss, dtype=int)}).to_csv(
        os.path.join(d, 'annot.txt'), sep='\t', index=False)
    n = n_all - 15
    # banded correlations: gene i with its k_i predecessors
    lines, corr = [], {}
    pos = 0
    for c, m in chroms.items():
        for i in range(m):
            k = min(i, int(rng.integers(0, 9)))
            v = 0.5 * rng.uniform(0.2, 0.9, size=k) ** (np.arange(k, 0, -1))
            corr[pos] = v
            lines.append(['G%s_%03d' % (c, i), c, str(int(tss[pos])), str(int(tss[pos]) + 1000), str(int(rng.integers(5, 400))),
                          str(int(rng.integers(1, 30))), '50000', '%.4f' % rng.uniform(20, 900)])
            pos += 1
    # features: correlated columns, one constant, one duplicate, three controls
    p = 240
    F = rng.standard_normal((n_all, 12)) @ rng.standard_normal((12, p)) * 0.35 + rng.standard_normal((n_all, p))
    F[:, :40] += 3.0                                    # non-zero means
    F[:, 7] = 2.5                                       # constant
    F[:, 9] = F[:, 8]                                   # duplicate
    cols = ['f%03d' % j for j in range(p)]
    perm = rng.permutation(n_all)                       # rows of the matrix in another order than the annotation
    with open(os.path.join(d, 'feat.rows.txt'), 'w') as f:
        f.write('\n'.join(np.array(ids)[perm]) + '\n')
    for k, (a, b) in enumerate(((0, 100), (100, 200), (200, 240))):
        np.save(os.path.join(d, 'feat.mat.%d.npy' % k), F[perm][:, a:b])
        with open(os.path.join(d, 'feat.cols.%d.txt' % k), 'w') as f:
            f.write('\n'.join(cols[a:b]) + '\n')
    with open(os.path.join(d, 'control.txt'), 'w') as f:
        f.write('f003\nf007\nf150\n')
    # noise with the banded correlations (made positive definite), three traits
    C = np.eye(n)
    for i, v in corr.items():
        C[i, i - len(v):i] = v
        C[i - len(v):i, i] = v
    lam = np.linalg.eigvalsh(C)[0]
    L = np.linalg.cholesky(C + (max(0, -lam) + 1e-3) * np.eye(n))
    truth = {}
    for name, infl in (('ta', 1.0), ('tb', 1.6), ('tc', 0.6)):
        b = np.zeros(p)
        causal = rng.choice(np.arange(10, p), size=12, replace=False)
        b[causal] = rng.standard_normal(12)
        s = F[:n] @ b
        s = (s - s.mean()) / s.std() * 0.6
        z = s + 0.1 * np.log([float(x[5]) for x in lines]) + np.sqrt(infl) * (L @ rng.standard_normal(n))
        truth[name] = (s, causal)
        with open(os.path.join(d, name + '.genes.raw'), 'w') as f:
            f.write('# VERSION = 110\n# COVAR = NSAMP MAC\n')
            for i, ln in enumerate(lines):
                f.write(' '.join(ln + ['%.5f' % z[i]] + ['%.6g' % x for x in corr[i]]) + '\n')
        with open(os.path.join(d, name + '.genes.out'), 'w') as f:
            f.write('GENE CHR START STOP NSNPS NPARAM N ZSTAT P\n')
            for i, ln in enumerate(lines):
                f.write(' '.join(ln[:7] + ['%.5f' % z[i], '%.5g' % scipy.stats.norm.sf(z[i])]) + '\n')
    return ids, cols, truth


def dense_pops(d, trait, leave_out=None, fixed_ridge=None):
    """the published algorithm, written naively"""
    annot = pd.read_csv(os.path.join(d, 'annot.txt'), sep='\t', dtype={'CHR': str}).set_index('ENSGID')
    out = pd.read_csv(os.path.join(d, trait + '.genes.out'), sep=r'\s+')
    Y, genes = out.ZSTAT.values, out.GENE.values
    n = len(Y)
    S = np.eye(n)
    meta, ch, i = [], [], 0
    start = {}
    for line in list(open(os.path.join(d, trait + '.genes.raw')))[2:]:
        f = line.split()
        start.setdefault(f[1], i)
        v = np.array(f[9:], dtype=float)
        S[i, i - len(v):i] = v
        S[i - len(v):i, i] = v
        meta.append([float(f[4]), float(f[5]), float(f[7])])
        ch.append(f[1])
        i += 1
    meta, lab = np.array(meta), annot.loc[genes].CHR.values
    lam = min(0, min(np.linalg.eigvalsh(S[np.ix_(lab == c, lab == c)])[0] for c in set(lab)))
    ridge = abs(lam) + .05 + .9 * max(0, np.var(Y) - 1) if fixed_ridge is None else fixed_ridge
    S = S + ridge * np.eye(n)
    hla = ((annot.CHR == '6') & (annot.TSS >= 20e6) & (annot.TSS <= 40e6)).loc[genes].values
    use = ~hla & (lab != leave_out)
    Linv = np.zeros((n, n))
    for c in set(lab[use]):
        k = use & (lab == c)
        Linv[np.ix_(k, k)] = np.linalg.inv(np.linalg.cholesky(S[np.ix_(k, k)]))
    Linv = Linv[np.ix_(use, use)]
    size, dens, imac = meta[:, 1], meta[:, 1] / meta[:, 0], 1 / meta[:, 2]
    cov = np.stack((size, np.log(size), dens, np.log(dens), imac, np.log(imac), np.ones(n)), axis=1)
    g = np.linalg.lstsq(Linv @ cov[use], Linv @ Y[use], rcond=None)[0]
    Yp = Y - cov @ g
    rows = np.array(open(os.path.join(d, 'feat.rows.txt')).read().split())
    X = np.hstack([np.load(os.path.join(d, 'feat.mat.%d.npy' % k)) for k in range(3)])
    cols = np.concatenate([open(os.path.join(d, 'feat.cols.%d.txt' % k)).read().split() for k in range(3)])
    r = pd.Series(np.arange(len(rows)), index=rows)
    one = Linv @ np.ones(use.sum())

    def proj(M):
        return M - np.outer(one, one @ M) / (one @ one)
    y = proj((Linv @ Yp[use])[:, None])[:, 0]
    Xw = proj(Linv @ X[r[genes[use]].values])
    ssx = (Xw ** 2).sum(0)
    near = np.isclose(ssx, 0)
    ssx[near] = 1
    beta = y @ Xw / ssx
    mse = ((y[:, None] - Xw * beta) ** 2).mean(0)
    se = np.sqrt(mse / ssx)
    pval = scipy.stats.chi2.sf((beta / se) ** 2, 1)
    marg = np.stack((beta, se, pval, 1 - mse / np.var(y)), axis=1)
    marg[near] = np.nan
    control = set(open(os.path.join(d, 'control.txt')).read().split())
    sel = ((marg[:, 2] < 0.05) | np.isin(cols, list(control))) & ~np.isnan(marg[:, 2])
    A = Xw[:, sel]
    best = None
    for alpha in P.ALPHAS:
        Ginv = np.linalg.inv(A @ A.T + alpha * np.eye(len(y)))
        c = Ginv @ y
        score = -np.mean((c / np.diag(Ginv)) ** 2)
        if best is None or score > best[1]:
            best = (alpha, score, A.T @ c)
    return dict(marg=marg, sel=sel, alpha=best[0], score=best[1], coef=best[2], pred=X[:, sel] @ best[2], yproj=Yp,
                genes=genes, rows=rows, cols=cols, ridge=ridge)


def read3(prefix):
    pr = pd.read_csv(prefix + '.preds', sep='\t')
    co = pd.read_csv(prefix + '.coefs', sep='\t', index_col=0)
    ma = pd.read_csv(prefix + '.marginals', sep='\t', index_col=0)
    return pr, co, ma


def close(a, b, rtol=1e-8, atol=1e-10):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def against_dense(prefix, ref, what):
    pr, co, ma = read3(prefix)
    check(close(ma[['beta', 'se', 'pval', 'r2']].values, ref['marg']) and (ma.selected.values == ref['sel']).all(),
          what + ': marginal statistics and selected features')
    check(float(co.loc['SELECTED_CV_ALPHA', 'beta']) == ref['alpha'] and close(float(co.loc['BEST_CV_SCORE', 'beta']), ref['score']),
          what + ': penalty and leave-one-out score')
    check(list(co.index[3:]) == list(ref['cols'][ref['sel']]) and close(co.beta.values[3:], ref['coef'], 1e-7, 1e-10),
          what + ': coefficients')
    yp = pd.Series(ref['yproj'], index=ref['genes']).reindex(pr.ENSGID.values).values
    check((pr.ENSGID.values == ref['rows']).all() and close(pr.PoPS_Score.values, ref['pred'], 1e-7, 1e-10)
          and close(pr.Y_proj.values, yp), what + ': scores of all genes and projected Z')


def same_files(a, b):
    for x, y in zip(read3(a), read3(b)):
        if list(x.columns) != list(y.columns) or len(x) != len(y):
            return False
        for c in x.columns:
            u, v = pd.to_numeric(x[c], errors='coerce').values.astype(float), pd.to_numeric(y[c], errors='coerce').values.astype(float)
            text = np.isnan(u) & x[c].notna().values                    # cells that are not numbers
            if not (x[c].astype(str).values[text] == y[c].astype(str).values[text]).all():
                return False
            dv = np.abs(u - v)[~text]
            if dv.size and not np.isnan(dv).all():
                WORST[0] = max(WORST[0], float(np.nanmax(dv / (np.abs(u[~text]) + 1e-6))))
            if not close(u[~text], v[~text], 1e-8, 1e-11):
                return False
    return True


def main():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as d:
        ids, cols, truth = make_world(d, rng)
        j = os.path.join
        base = ['--gene-annot-path', j(d, 'annot.txt'), '--control-features-path', j(d, 'control.txt')]
        pub = ['--feature-mat-prefix', j(d, 'feat'), '--num-feature-chunks', '3']
        run(['munge'] + pub + ['--out', j(d, 'native'), '--chunk', '64'])
        nat = ['--features', j(d, 'native')]
        mp = ','.join(j(d, t) for t in ('ta', 'tb', 'tc'))
        log = run(base + nat + ['--magma-prefix', mp, '--out-prefix', j(d, 'all'), '--loco', '--loco-write-folds',
                                '--chunk', '50', '--threads', '3'])
        check('3 trait(s) in 3 group(s)' in log, 'published ridge rule: each trait has its own whitening')
        for t in ('ta', 'tb'):
            against_dense(j(d, 'all.' + t), dense_pops(d, t), t)
        against_dense(j(d, 'all.ta.loco_chr6'), dense_pops(d, 'ta', leave_out='6'), 'ta without chromosome 6')
        against_dense(j(d, 'all.tb.loco_chr21'), dense_pops(d, 'tb', leave_out='21'), 'tb without chromosome 21')
        # the same through the general options of the published program
        others = [c for c in ('1', '6', '9', '21') if c != '9']
        run(base + pub + ['--magma_prefix', j(d, 'tc'), '--out_prefix', j(d, 'tc_no9'), '--project_out_covariates_chromosomes'] + others
            + ['--feature_selection_chromosomes'] + others + ['--training_chromosomes'] + others)
        check(same_files(j(d, 'tc_no9'), j(d, 'all.tc.loco_chr9')), 'fold = run with the three chromosome options (published layout)')
        run(base + pub + ['--magma-prefix', j(d, 'tb'), '--out-prefix', j(d, 'one'), '--loco', '--loco-write-folds'])
        check(same_files(j(d, 'one'), j(d, 'all.tb')) and same_files(j(d, 'one.loco_chr1'), j(d, 'all.tb.loco_chr1')),
              'one trait, one process, published layout = three traits, three processes, native layout')
        lp = pd.read_csv(j(d, 'all.ta.loco.preds'), sep='\t', dtype={'CHR': str})
        f6 = pd.read_csv(j(d, 'all.ta.loco_chr6.preds'), sep='\t')
        m6 = (lp.CHR == '6').values
        check(close(lp.PoPS_Score.values[m6], f6.PoPS_Score.values[m6], 1e-12) and lp.PoPS_Score.notna().all(),
              'loco.preds takes each gene from the fit without its chromosome')
        # leave-one-chromosome-out scores track the simulated signal
        r = []
        for t in ('ta', 'tb', 'tc'):
            x = pd.read_csv(j(d, 'all.%s.loco.preds' % t), sep='\t').set_index('ENSGID').PoPS_Score
            r.append(np.corrcoef(x.reindex(ids[:len(truth[t][0])]).values, truth[t][0])[0, 1])
        check(min(r) > 0.3, 'leave-one-chromosome-out scores vs simulated signal: r = %s' % ', '.join('%.2f' % x for x in r))
        # fixed ridge: one whitening for the three traits, same numbers as the dense algorithm with that ridge
        log = run(base + nat + ['--magma-prefix', mp, '--out-prefix', j(d, 'fix'), '--error-cov-ridge', '0.8', '--threads', '2'])
        check('3 trait(s) in 1 group(s)' in log, '--error-cov-ridge: the three traits share one whitening')
        against_dense(j(d, 'fix.tc'), dense_pops(d, 'tc', fixed_ridge=0.8), 'tc, shared whitening')
        # options: no covariates / no error covariance run and differ
        run(base + nat + ['--magma-prefix', j(d, 'ta'), '--out-prefix', j(d, 'nocov'), '--ignore-magma-covariates',
                          '--ignore-magma-error-cov', '--feature-selection-max-num', '10'])
        ma = pd.read_csv(j(d, 'nocov.marginals'), sep='\t', index_col=0)
        check(int(ma.selected.sum()) <= 13 and 'Y_proj' not in pd.read_csv(j(d, 'nocov.preds'), sep='\t').columns,
              'no covariates, identity error covariance, at most 10 features + controls')
    # the ridge itself: both branches against the definition and against refitting
    for n, p in ((120, 30), (40, 90)):
        X, y = rng.standard_normal((n, p)), rng.standard_normal(n)
        alpha, score, coef = P.ridge_loo(X, y)
        errs = []
        for a in P.ALPHAS:
            e = [y[i] - X[i] @ np.linalg.solve(np.delete(X, i, 0).T @ np.delete(X, i, 0) + a * np.eye(p),
                                               np.delete(X, i, 0).T @ np.delete(y, i)) for i in range(n)]
            errs.append(-np.mean(np.square(e)))
        k = int(np.argmax(errs))
        check(alpha == P.ALPHAS[k] and close(score, errs[k], 1e-8) and
              close(coef, np.linalg.solve(X.T @ X + alpha * np.eye(p), X.T @ y), 1e-8),
              'ridge, %d genes x %d features: penalty, score and coefficients = refitting without each gene' % (n, p))
        try:
            from sklearn.linear_model import RidgeCV
            reg = RidgeCV(fit_intercept=False, alphas=P.ALPHAS).fit(X, y)
            check(reg.alpha_ == alpha and close(reg.best_score_, score, 1e-9) and close(reg.coef_, coef, 1e-8),
                  'ridge, %d x %d: same as scikit-learn RidgeCV' % (n, p))
        except ImportError:
            pass
    print('largest relative difference between two ways of running the command: %.1e' % WORST[0])
    print('\nALL CHECKS PASSED' if OK else '\nSOME CHECKS FAILED')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
