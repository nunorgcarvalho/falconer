"""Python side of tests/check_finemap_vs_R.sh: `gen DIR` writes a synthetic locus,
`compare DIR` fits it with falconer.susie / falconer.coloc and compares with the fits written
by finemap_vs_R.R (R package falconer, susieR, coloc)."""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from falconer import coloc, susie as S  # noqa: E402

n, T = 400, 6


def gen(d):
    rng = np.random.RandomState(1)
    p = 1500
    Z0 = rng.randn(n, p)
    X = Z0.copy()
    for j in range(1, p):
        X[:, j] = 0.96 * X[:, j - 1] + np.sqrt(1 - 0.96 ** 2) * Z0[:, j]
    X = np.round(np.clip(X + 1, 0, 2))
    X = X[:, X.std(0) > 0]
    pu = X.shape[1]
    X = np.c_[X, X[:, 700], X[:, 100]]                     # variants in perfect LD (ties)
    p = X.shape[1]
    Xs = (X - X.mean(0)) / X.std(0)
    R = Xs.T.dot(Xs) / n
    R = (R + R.T) / 2
    np.fill_diagonal(R, 1.0)
    for a, b in ((p - 2, 700), (p - 1, 100)):              # exactly equal rows / columns
        R[a, :] = R[b, :]
        R[:, a] = R[:, b]
        R[a, a] = R[b, b] = R[a, b] = R[b, a] = 1.0
    N = np.round(np.exp(rng.uniform(np.log(5e4), np.log(4e5), T)))
    caus = [[100, 700], [100, 1200], [700], [], [300, 700, 1400], [100]]
    Z, Y = np.empty((p, T)), np.empty((n, T))
    for t in range(T):
        b = np.zeros(p)
        b[caus[t]] = np.sqrt(rng.uniform(30, 250, len(caus[t])) / N[t]) * rng.choice([-1, 1], len(caus[t]))
        Z[:, t] = R.dot(np.sqrt(N[t]) * b) + Xs.T.dot(rng.randn(n)) / np.sqrt(n)
        b = np.zeros(p)
        b[caus[t]] = 0.35 * rng.choice([-1, 1], len(caus[t]))
        Y[:, t] = Xs.dot(b) + rng.randn(n)
    Z[p - 2], Z[p - 1] = Z[700], Z[100]
    w = rng.uniform(0.2, 2.0, p)
    for name, A in (('X', X), ('Y', Y), ('Z', Z), ('R', R)):
        np.ascontiguousarray(A.T).tofile(os.path.join(d, name + '.bin'))    # column-major for R
    np.savetxt(os.path.join(d, 'N.txt'), N, fmt='%d')
    np.savetxt(os.path.join(d, 'w.txt'), w, fmt='%.17g')
    with open(os.path.join(d, 'dims.txt'), 'w') as f:
        f.write('%d %d %d %d\n' % (n, p, T, pu))


def load(d):
    _, p, _, pu = [int(x) for x in open(os.path.join(d, 'dims.txt')).read().split()]
    rd = lambda f, r, c: np.fromfile(os.path.join(d, f + '.bin')).reshape(c, r).T.copy()   # noqa: E731
    return (rd('X', n, p), rd('Y', n, T), rd('Z', p, T), rd('R', p, p), np.loadtxt(os.path.join(d, 'N.txt')),
            np.loadtxt(os.path.join(d, 'w.txt')), pu)


def compare(d):
    X, Y, Z, R, N, w, pu = load(d)
    p = X.shape[1]
    snp = np.array(['rs%d' % (j + 1) for j in range(p)], dtype=object)
    ref, col = {}, {}
    for line in open(os.path.join(d, 'r.tsv')):
        f = line.rstrip('\n').split('\t')
        if f[0] == 'coloc':
            col.setdefault(f[1], {})[(f[2], f[3], int(f[4]) - 1, int(f[5]) - 1)] = (f[6], f[7], np.array(f[8].split(','), dtype=float))
        else:
            ref.setdefault((f[0], f[1]), {}).setdefault(int(f[2]) - 1, {})[f[3]] = np.array(f[4].split(','), dtype=float)
    fits = {}
    rss = [dict(), dict(L=5, estimate_prior_method='EM'), dict(null_weight=0.3), dict(estimate_residual_variance=True),
           dict(prior_weights=w), dict(estimate_prior_variance=False), dict(coverage=0.9, min_abs_corr=0.8),
           dict(estimate_prior_method='simple', check_null_threshold=0.1)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for k, kw in enumerate(rss):
            fits['rss%d' % (k + 1)] = S.susie_rss(Z, R, n=N, **kw)
        fits['rss_non'] = S.susie_rss(Z, R)
        fits['rss_factor'] = S.susie_rss(Z, X=X, n=N)
        sh = np.array([1 / np.sqrt(N[t] * (0.5 + (np.arange(p) + 1) % 7) / 4) for t in range(T)]).T
        fits['rss_bs'] = S.susie_rss(bhat=Z * sh, shat=sh, R=R, n=N, var_y=1.3)
        Xu = np.asfortranarray(X[:, :pu])
        ind = [dict(), dict(standardize=False, intercept=False), dict(null_weight=0.2, estimate_prior_method='simple'),
               dict(L=3, estimate_residual_variance=False)]
        for k, kw in enumerate(ind):
            fits['ind%d' % (k + 1)] = S.susie(Xu, Y, **kw)
        fits['ind_factor'] = S.susie(Xu, Y, gram='never')
        Xc, Yc = Xu - Xu.mean(0), Y - Y.mean(0)
        fits['ss'] = S.susie_ss(Xc.T.dot(Xc), Xc.T.dot(Yc), (Yc ** 2).sum(0), n)
        runs = S.susie_rss(Z, R, n=N, max_iter=100, names=snp)
    ok = True
    tol = {'falconer': (1e-8, 1e-6), 'susieR': (1e-4, 1e-3)}
    for r in sorted({k[1] for k in ref}):
        worst, wpur, nfit, ncs, bad = 0.0, 0.0, 0, 0, []
        for (case, rr), per in sorted(ref.items()):
            if rr != r:
                continue
            for t, o in per.items():
                f = fits[case][t]
                nfit += 1
                dv = np.abs(f.V - o['V']).max() / max(1.0, np.abs(o['V']).max())
                dd = max(np.abs(f.pip - o['pip']).max(), dv, abs(f.sigma2 - o['sigma2'][0]) / o['sigma2'][0])
                worst = max(worst, dd)
                k = int(o['ncs'][0])
                same = len(f.sets) == k
                if same and k:
                    # sets are reported in decreasing order of purity; sets of variants in
                    # perfect LD have purity 1 up to rounding, so compare them by effect
                    theirs = {int(e) - 1: (o['cs%d' % (i + 1)].astype(int) - 1, o['purity'].reshape(k, 3)[i])
                              for i, e in enumerate(o['cs_index'])}
                    for i, e in enumerate(f.sets.cs_index):
                        if e not in theirs or not np.array_equal(f.sets.cs[i], theirs[e][0]):
                            same = False
                            break
                        wpur = max(wpur, np.nanmax(np.abs(f.sets.purity[i] - theirs[e][1])))
                ncs += k
                if not same or dd > tol[r][1]:
                    bad.append('%s/t%d' % (case, t + 1))
        good = not bad and worst < tol[r][1] and wpur < 1e-6
        ok &= good
        print('falconer.susie (Python) vs %-12s %3d fits, %3d credible sets: max difference (pip, V, sigma2) = %.1e, purity %.1e, '
              'sets %s   %s' % (('R package' if r == 'falconer' else r) + ':', nfit, ncs, worst, wpur, 'identical' if not bad else 'DIFFER in ' + ','.join(bad),
                                'ok' if good else 'FAILED'))
    labels = ['t%d' % (t + 1) for t in range(T)]
    mine = coloc.susie_multi(runs, labels)
    mine = {(a, b, i, j): (h1, h2, np.array(pp)) for a, b, i, j, h1, h2, pp in
            zip(mine.trait1, mine.trait2, mine.idx1, mine.idx2, mine.hit1, mine.hit2, mine[coloc.PP_COLS].values)}
    xw = coloc.susie(runs[0], runs[1], prior_weights1=w)['summary']
    minew = {('t1', 't2', i, j): (h1, h2, np.array(pp)) for i, j, h1, h2, pp in
             zip(xw.idx1, xw.idx2, xw.hit1, xw.hit2, xw[coloc.PP_COLS].values)}
    for r, rows in sorted(col.items()):
        m = minew if r == 'falconer_w' else mine
        good = set(rows) == set(m)
        worst = 0.0
        if good:
            for k, (h1, h2, pp) in rows.items():
                good &= (h1, h2) == m[k][:2]
                worst = max(worst, np.abs(pp - m[k][2]).max())
        good = bool(good and worst < 1e-6)
        ok &= good
        what = {'falconer': 'R package coloc_susie_multi', 'falconer_w': 'R package coloc.susie + prior weights', 'coloc': 'coloc::coloc.susie'}[r]
        print('falconer.coloc (Python) vs %-36s %3d set pairs: max |PP difference| = %.1e   %s' % (what + ':', len(rows), worst, 'ok' if good else 'FAILED'))
    print('ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(gen(sys.argv[2]) if sys.argv[1] == 'gen' else compare(sys.argv[2]))
