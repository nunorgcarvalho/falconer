#!/usr/bin/env python3
r"""Where does the bias of REML's split of the PC variance (`pc_direct` against `pc_var`, the
'both' design of falconer.rdr) come from?  A diagnostic for pc_downstream runs, true parents.

For a fixed-effect design $X = [1, P, C]$ (the parental and the probands' PCs) and the REML
covariance $\hat V$ of one fit, the GLS effects $\hat\beta = (X'\hat V^{-1}X)^{-1}X'\hat V^{-1}y$
have the reported covariance $\hat\Sigma = (X'\hat V^{-1}X)^{-1}$.  If $\hat V$ is not the true
$V$, their actual covariance (taking $\hat V$ as fixed) is the sandwich
$\Sigma_s = \hat\Sigma X'\hat V^{-1}V\hat V^{-1}X\hat\Sigma$.  A part $\hat\beta'M\hat\beta -
\mathrm{tr}(M\hat\Sigma)$ then has expectation $\beta'M\beta + \mathrm{tr}(M(\Sigma_s -
\hat\Sigma))$: the second term is the bias from a misestimated $\hat V$.  Along PCs that hardly
vary within families (discrete demes) $\hat\Sigma$ is large in the probands' block, so a small
error in $\hat V$ along those directions can give a large bias in `pc_direct` and `pc_cross`
(their sum, and the total, much less).

For each REML fit of the run's CSV (covar 'both', method 'true') this rebuilds the true matrices
on the same REML subset, and reports the observed parts, the predicted bias of each part, the
same at the true $V$ (zero by construction) and with one component of $\hat V$ set to its true
value at a time (which error drives it).

    python fam_impute/bench/rdr_split_bias.py --csv RUN.csv --pop bn05_sparse --seed 1 --out FILE
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p_ in (ROOT, HERE):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import vs_popstatgensim as V  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--csv', required=True, help='pc_downstream output of the same pop / seed')
    ap.add_argument('--pop', required=True)
    ap.add_argument('--size', default='medium')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n-pcs', type=int, default=10)
    ap.add_argument('--n-reml', type=int, default=4000)
    ap.add_argument('--covar', default='both')
    ap.add_argument('--phenos', default='P0,P1,P2,P3')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    import pandas as pd
    from falconer import pca as _pca
    from falconer.fam_impute import MeanModel
    from falconer.rdr import parental_pcs, pc_part_matrices
    import pc_downstream as pdn
    lines = []

    def say(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    sim = V.simulate(a.pop, a.size, a.seed)
    lines.append(V.profile_summary(sim['profiles']))
    with open(a.out + '.profiles.json', 'w') as fh:
        json.dump(sim['profiles'], fh, indent=1, default=str)
    inp = sim['inp']
    packed, n = inp.geno
    truth = V.Truth(sim, packed, n, inp.fam, a.size)
    pcm = MeanModel.pc((packed, n), np.arange(packed.shape[0]), inp.fam, n_threads=a.threads,
                       max_pcs=10)
    k = a.n_pcs
    pres = _pca.pca((packed, n), k=k, individuals=pcm.fit_rows, seed=0, n_threads=a.threads)
    R0 = truth.rdr_rows
    n0 = R0.size
    pro = pres.project(V.unpack(packed, n, R0, None))
    par = parental_pcs(pres, truth.S[R0])
    X0 = V.unpack(packed, n, R0, truth.vcols).astype(np.float64)
    S0 = truth.S[R0][:, truth.vcols].astype(np.float64)
    Zo, Zp, M_ = pdn._standardized(X0, S0)
    perm = np.random.default_rng(a.seed + 31).permutation(n0)
    sub = perm[:a.n_reml]
    Zo_s, Zp_s = Zo[sub].astype(np.float64), Zp[sub].astype(np.float64)
    Rt = [Zo_s @ Zo_s.T / M_, Zp_s @ Zp_s.T / (2 * M_)]
    Rt.append((Zo_s @ Zp_s.T + Zp_s @ Zo_s.T) / (2 * M_))
    # HE's OLS effects on every proband: their exact covariance under the true model (P0),
    # Sigma = sum_c theta_c B R_c B' + sigma_e B B' with B the OLS map, without forming R
    Cf, isdir_f, pair_f = pdn._design(a.covar, k, pro, par)
    Bf = np.linalg.pinv(np.column_stack([np.ones(n0), Cf]))[1:]
    BZo, BZp = Bf @ Zo.astype(np.float64), Bf @ Zp.astype(np.float64)
    Sig_he = (pdn.THETA[0] * BZo @ BZo.T / M_ + pdn.THETA[1] * BZp @ BZp.T / (2 * M_)
              + pdn.SIGMA_E * Bf @ Bf.T)
    Ccf = Cf - Cf.mean(axis=0)
    Ms_he = pc_part_matrices(Ccf.T @ Ccf / n0, isdir_f, pair_f)
    del Zo, Zp, Zo_s, Zp_s, X0, S0, BZo, BZp, Bf
    ns = sub.size
    C, isdir, pair = pdn._design(a.covar, k, pro[sub], par[sub])
    X = np.column_stack([np.ones(ns), C])
    Cc = C - C.mean(axis=0)
    S = Cc.T @ Cc / ns
    Ms = pc_part_matrices(S, isdir, pair)
    say('== %s seed %d, covar %s: %d REML probands, %d PC columns; setup %.0f s'
        % (a.pop, a.seed, a.covar, ns, C.shape[1], time.time() - t0))
    from falconer.rdr import within_family_share
    say('within-family share of the probands\' PCs: %s' % ' '.join(
        '%.4f' % v for v in within_family_share(C[:, isdir], C[:, ~isdir])))

    def Vmat(th):                                   # th: v_o, v_p, c_op, v_e
        Vm = th[0] * Rt[0] + th[1] * Rt[1] + th[2] * Rt[2]
        Vm[np.diag_indices(ns)] += th[3]
        return Vm

    def gls_cov(Vh):
        L = np.linalg.cholesky(Vh)
        A = np.linalg.solve(L, X)
        Sig = np.linalg.inv(A.T @ A)
        return Sig, L

    def parts_bias(Vh, Vtrue):
        Sig, L = gls_cov(Vh)
        # Sigma_s = Sig X'Vh^-1 V Vh^-1 X Sig
        B = np.linalg.solve(L.T, np.linalg.solve(L, X)) @ Sig       # Vh^-1 X Sig  (ns, p)
        Ss = B.T @ Vtrue @ B
        Sig, Ss = Sig[1:, 1:], Ss[1:, 1:]
        return ({k_: float(np.trace(M @ (Ss - Sig))) for k_, M in Ms.items()},
                {k_: float(np.trace(M @ Sig)) for k_, M in Ms.items()})

    d = pd.read_csv(a.csv)
    d = d[(d.method == 'true') & (d.covar == a.covar) & (d.estimator == 'reml')]
    keys = ('dir', 'nd', 'par', 'cross', 'sdir', 'spar', 'scross', 'tot')
    names = dict(dir='pc_direct', nd='pc_var', par='pc_parental', cross='pc_cross',
                 sdir='pc_seg_direct', spar='pc_seg_parental', scross='pc_seg_cross', tot='pc_total')
    th_true = np.r_[pdn.THETA, pdn.SIGMA_E]
    for ph in a.phenos.split(','):
        s_, s2_ = pdn.PHENOS[ph]
        # the stratified terms are fixed vectors (the same in every draw): they are part of the
        # mean, not of the covariance, whose error variance they reduce
        Vt = Vmat(np.r_[pdn.THETA, pdn.SIGMA_E - s_ - s2_])
        dd = d[d.pheno == ph]
        draws = sorted(dd.draw.unique())
        say('\n## %s: %d fits' % (ph, len(draws)))
        say('%-5s %-30s  %s' % ('draw', 'v_o v_p c_op v_e', '  '.join('%8s' % names[k_][3:]
                                                                    for k_ in keys)))
        pred_all = []
        for dr in draws:
            x = dd[dd.draw == dr].set_index('metric').value
            if not all(c in x for c in ('v_o', 'v_p', 'c_op', 'v_e', 'pc_direct')):
                continue
            th = np.array([x['v_o'], x['v_p'], x['c_op'], x['v_e']], dtype=float)
            obs = [x.get(names[k_], np.nan) for k_ in keys]
            pb, tr_ = parts_bias(Vmat(th), Vt)
            pred_all.append([pb[k_] for k_ in keys])
            say('%-5d %-30s  obs %s' % (dr, ' '.join('%.3f' % v for v in th),
                                        '  '.join('%8.3f' % v for v in obs)))
            say('%-5s %-30s pred %s' % ('', '(bias from V-hat)',
                                        '  '.join('%8.3f' % pb[k_] for k_ in keys)))
            say('%-5s %-30s trSg %s' % ('', '(tr(M Sigma-hat))',
                                        '  '.join('%8.3f' % tr_[k_] for k_ in keys)))
            for j, nm in enumerate(('v_o', 'v_p', 'c_op', 'v_e')):
                th2 = th.copy()
                th2[j] = th_true[j] - (s_ + s2_ if j == 3 else 0.0)
                pb2, _ = parts_bias(Vmat(th2), Vt)
                say('%-5s %-30s %s=true %s' % ('', '', nm, '  '.join('%8.3f' % pb2[k_] for k_ in keys)))
        if pred_all:
            say('mean predicted bias: %s' % '  '.join('%s %.3f' % (names[k_], v) for k_, v in
                                                     zip(keys, np.mean(pred_all, axis=0))))
        pt, _ = parts_bias(Vt, Vt)
        say('at the true V: %s' % '  '.join('%s %.2g' % (names[k_], pt[k_]) for k_ in keys))

    # the sampling distribution of each part at the true model: with the effects ~ N(beta,
    # Sigma), a part at beta = 0 is sum_i w_i (chi2_1 - 1) with w the eigenvalues of
    # Sigma^1/2 M Sigma^1/2; one dominant w makes it a scaled chi2_1 - 1, so that most draws
    # fall below 0 and a few far above (mean 0, median about -0.55 w)
    def dist(Sig, Msx, obs, n_draws, label):
        ev, U = np.linalg.eigh(Sig)
        R = U * np.sqrt(np.clip(ev, 0, None)) @ U.T
        rng = np.random.default_rng(5)
        say('\n## %s: the part at beta = 0 under the true model (exact), against the run\'s %d '
            'draws' % (label, n_draws))
        for k_ in ('dir', 'cross', 'nd', 'sdir', 'tot'):
            if k_ not in Msx or k_ not in obs:
                continue
            w = np.linalg.eigvalsh(R @ Msx[k_] @ R)
            sims = (rng.chisquare(1, (100000, w.size)) - 1.0) @ w
            means = sims[:(sims.size // n_draws) * n_draws].reshape(-1, n_draws).mean(1)
            o = obs[k_]
            say('%-16s weights (top 3) %s; SD %.3f, median %+.3f, P(< 0) %.2f; observed mean of %d '
                'draws %+.3f, P(mean <= observed) %.3f' % (
                    names[k_], ' '.join('%.3f' % v for v in sorted(w, key=abs)[::-1][:3]),
                    sims.std(), np.median(sims), (sims < 0).mean(), n_draws, o,
                    (means <= o).mean()))

    d_all = pd.read_csv(a.csv)
    d_all = d_all[(d_all.method == 'true') & (d_all.covar == a.covar) & (d_all.pheno == 'P0')]
    for est, Sig, Msx, label in (('reml', gls_cov(Vmat(th_true))[0][1:, 1:], Ms,
                                  'REML subset, GLS at the true V'),
                                 ('he', Sig_he, Ms_he, 'HE, every proband, OLS')):
        x = d_all[d_all.estimator == est]
        if x.empty:
            continue
        obs = {k_: x[x.metric == names[k_]].value.mean() for k_ in keys
               if (x.metric == names[k_]).any()}
        if 'tot' not in obs and (x.metric == 'pc_var_total').any():
            obs['tot'] = x[x.metric == 'pc_var_total'].value.mean()
        dist(Sig, Msx, obs, int(x.draw.nunique()), label)
    say('\n== done in %.0f s' % (time.time() - t0))
    with open(a.out, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
