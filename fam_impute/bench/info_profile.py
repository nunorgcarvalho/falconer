#!/usr/bin/env python3
r"""Does RDR bias at a fixed theta_perp depend on the information profile?  (Task: per-proband
information profile; design notes/fam_impute/info_profile_design.md in thesisMgr.)

On `pc_downstream`'s setup (a structured population, up to `rdr_n` probands, phenotypes drawn
from the RDR model, $\theta=(v_o,v_p,2c)=(0.4,0.1,0)$, $\sigma^2_e=0.5$, no environmental
stratification) this script imputes the parents with each method, keeps the probands of the
information rule at each threshold, rebuilds $R_{oo},R_{pp},R_{op}$ as `grm.rdr` does, and
attributes the **expected Haseman-Elston bias** exactly to the probands.

With $B_a=PA_aP$ ($A_a$ the imputed matrix $a$ with a zero diagonal, $A_e=I$ for the error row;
$P$ the projection out of the intercept and the covariates) and the gap between the true
phenotype covariance and the model's on the imputed matrices,
$\Delta\Sigma=\Sigma^*-\sum_b\theta_bK_b-\sigma^2_eI$,
$$\mathbb E[\hat\theta]-\theta=M^{-1}r,\qquad r_a=\mathrm{tr}(B_a\Delta\Sigma)
  =\sum_i c_{ia},\quad c_{ia}=\sum_kB_{a,ik}\Delta\Sigma_{ik},$$
so $b_i=M^{-1}c_i$ is proband $i$'s additive share of the bias (each pair split equally between
its two probands); $n\,b_i$ is the bias the sample would have if every proband contributed as
$i$ does.  $\Delta\Sigma$ is split into its $R_{pp}$ part (the imputation's) and its $R_{oo}$
part (the offspring matrix rebuilt on the kept rows with their own frequencies).

Outputs in `--work`: `iprof_<pop>_<size>_s<seed>.csv.gz`, one row per (method, threshold, fit,
covariates, proband) with the proband's profile, its HB-4 classes (`cls`, `relcls`), its
standardized ancestry and $n\,b_i$ for $v_o$ and $v_p$ (total and $R_{pp}$ part);
`iprof_tot_<...>.csv`, the total expected bias per fit (checked against `pc_downstream`'s
direct solve) and per alternative rule (`--rules`: refits on the rows each rule keeps).

    S=fam_impute/bench/info_profile.py
    python3 $S run --pop bn05_sparse --size medium --seed 1 --work W --threads 4
    python3 $S report --work W                     # -> W/iprof_report.txt

Simulated data only."""
import argparse
import glob
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import vs_popstatgensim as V  # noqa: E402
import pc_downstream as PD  # noqa: E402

THETA = np.array([PD.THETA[0], PD.THETA[1], PD.THETA[2], PD.SIGMA_E])
METHODS = [('best', 'best', {'ibd': 'true'}),
           ('best_pc', V.BEST_PC, {'ibd': 'true', 'pc': True}),
           ('glaive', 'glaive', {}),
           ('glaive[pc]', 'glaive:mean=pc', {'pc': True})]
PROFILE = ('theta_perp', 'theta_perp_from', 'tp_nuclear', 'tp_relatives', 'tp_deg2', 'tp_deg3',
           'tp_deg4', 'mean_model', 'mean_weight')


def attribution(Ks, Kt, Q, P=None):
    r"""Exact per-proband attribution of the expected HE bias (module docstring).

    Ks  the fitted matrices [K_oo, K_pp (+2P for the corrected fit), K_op], (n, n) each
    Kt  the true matrices on the same rows [R*_oo, R*_pp, R*_op]
    Q   (n, c) orthonormal basis of the covariates (intercept included)
    Returns (bias (4,), b (n, 4) total shares, b_pp (n, 4) shares of the R_pp part, M)."""
    n = Q.shape[0]
    D_oo = THETA[0] * (Kt[0] - Ks[0])
    D_pp = THETA[1] * (Kt[1] - Ks[1]) + THETA[2] * (Kt[2] - Ks[2])
    he = PD.HEEquations(Ks, Q)
    M = he.M
    Minv = np.linalg.inv(M)

    def proj(A):
        QA = Q.T @ A                       # (c, n)
        AQ = QA.T                          # A symmetric
        return A - Q @ QA - AQ @ Q.T + Q @ (QA @ Q) @ Q.T

    C = np.zeros((n, 4))
    Cpp = np.zeros((n, 4))
    for a in range(4):
        if a < 3:
            A = np.array(Ks[a], dtype=np.float64, copy=True)
            np.fill_diagonal(A, 0.0)
        else:
            A = np.eye(n)
        B = proj(A)
        Cpp[:, a] = np.einsum('ij,ij->i', B, D_pp)
        C[:, a] = Cpp[:, a] + np.einsum('ij,ij->i', B, D_oo)
        del A, B
    b = C @ Minv.T
    bpp = Cpp @ Minv.T
    return b.sum(0), b, bpp, M


def run(a):
    import pandas as pd
    fi = V._falconer()
    from falconer import grm
    from falconer.fam_impute import MeanModel
    os.makedirs(a.work, exist_ok=True)
    tag = '%s_%s_s%d' % (a.pop, a.size, a.seed)
    logf = open(os.path.join(a.work, 'iprof_log_%s.txt' % tag), 'a')

    def log(*x):
        line = ' '.join(str(v) for v in x)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    t0 = time.time()
    if a.rdr_n:
        V.SIZES[a.size] = dict(V.SIZES[a.size], rdr_n=a.rdr_n)
    if a.m:
        V.SIZES[a.size] = dict(V.SIZES[a.size], m=a.m)
    sim = V.simulate(a.pop, a.size, a.seed)
    log(V.write_profiles(sim, os.path.join(a.work, 'iprof_profiles_%s.json' % tag)))
    inp = sim['inp']
    packed, n = inp.geno
    fam = inp.fam
    truth = V.Truth(sim, packed, n, fam, a.size)
    log('== %s size %s seed %d: %d genotyped, %d SNPs; %.1f s'
        % (a.pop, a.size, a.seed, n, packed.shape[0], time.time() - t0))
    pcm = MeanModel.pc((packed, n), np.arange(packed.shape[0]), fam, n_threads=a.threads,
                       max_pcs=10)
    pcs = np.asarray(pcm.design[:, 1:], dtype=np.float64)
    R0 = truth.rdr_rows
    n0 = R0.size
    vc = truth.vcols
    X0 = V.unpack(packed, n, R0, vc).astype(np.float64)
    S0 = truth.S[R0][:, vc].astype(np.float64)
    Zo, Zp, M_snps = PD._standardized(X0, S0)
    Rt = [(Zo @ Zo.T).astype(np.float64) / M_snps, (Zp @ Zp.T).astype(np.float64) / (2 * M_snps)]
    Rt.append(((Zo @ Zp.T) + (Zp @ Zo.T)).astype(np.float64) / (2 * M_snps))
    del Zo, Zp
    anc = truth.anc[R0].astype(np.float64)
    at = (anc - anc.mean()) / anc.std()
    ibd = inp.true_ibd().arrays()
    thresholds = PD._thresholds(a.thresholds)
    rows_out, tot = [], []
    log('setup %.1f s; %d probands, %d SNPs' % (time.time() - t0, n0, M_snps))

    def fit_set(lab, th_lab, rule, idx, Sh, P, prof, store_rows):
        ni = idx.size
        if ni < 200:
            return
        Gm = grm.rdr(X0[idx].astype(np.float32), parental_sum=Sh, n_threads=a.threads)
        Ks = [Gm.columns(k, np.arange(ni)).astype(np.float64) for k in range(3)]
        del Gm
        Kt = [K[np.ix_(idx, idx)] for K in Rt]
        fits = [('uncorr', Ks)]
        if P is not None:
            fits.append(('corr', [Ks[0], Ks[1] + 2.0 * P, Ks[2]]))
        for fit, KK in fits:
            if fit not in a.fits.split(','):
                continue
            for covar in a.covars.split(','):
                C = None if covar == 'none' else pcs[R0[idx]]
                Q = PD._basis(ni, C)
                bias, b, bpp, M = attribution(KK, Kt, Q)
                # check against the direct solve of pc_downstream (expected q under the truth)
                he = PD.HEEquations(KK, Q)
                Eq = sum(THETA[c] * he.tr_all(Kt[c]) for c in range(3) if THETA[c] != 0)
                Eq = Eq + PD.SIGMA_E * he.M[:, -1]
                direct = he.solve(Eq) - THETA
                del he
                tot.append(dict(pop=a.pop, seed=a.seed, method=lab, min_tp=th_lab, rule=rule,
                                fit=fit, covar=covar, n=ni, bias_vo=bias[0], bias_vp=bias[1],
                                bias_cop=bias[2], direct_vo=direct[0], direct_vp=direct[1],
                                bias_vp_pp=bpp[:, 1].sum(), cond_M=np.linalg.cond(M)))
                log('%-11s [%s %s] %s %s n=%d bias v_o %+.4f v_p %+.4f (direct %+.4f %+.4f;'
                    ' R_pp part of v_p %+.4f)' % (lab, th_lab, rule, fit, covar, ni, bias[0],
                                                  bias[1], direct[0], direct[1],
                                                  bpp[:, 1].sum()))
                if store_rows:
                    d = {'pop': a.pop, 'seed': a.seed, 'method': lab, 'min_tp': th_lab,
                         'fit': fit, 'covar': covar, 'idx': idx,
                         'nb_vo': ni * b[:, 0], 'nb_vp': ni * b[:, 1],
                         'nb_vo_pp': ni * bpp[:, 0], 'nb_vp_pp': ni * bpp[:, 1],
                         'anc': at[idx], 'cls': truth.cls[R0[idx]],
                         'relcls': truth.relcls[R0[idx]]}
                    for c in PROFILE + ('source',):
                        d[c] = prof[c]
                    rows_out.append(pd.DataFrame(d))
        del Ks, Kt, fits

    for lab, key, opt in METHODS:
        if a.methods != 'all' and lab not in a.methods.split(','):
            continue
        t1 = time.time()
        kw = dict(chrom=inp.chrom, pos=inp.pos, cm=inp.cm, n_threads=a.threads)
        if opt.get('pc'):
            kw['mean'] = pcm
        if opt.get('ibd') == 'true':
            kw['ibd'] = ibd
        res = fi.impute((packed, n), fam, key, **kw)
        ind = np.asarray(res.individuals, dtype=np.int64)
        pos = np.full(n, -1, dtype=np.int64)
        pos[ind] = np.arange(ind.size)
        p0 = pos[R0]
        ps = np.asarray(res.par_sum)
        ok = p0 >= 0
        ok[ok] = np.isfinite(ps[p0[ok]][:, vc]).all(axis=1)
        idx_all = np.flatnonzero(ok)
        Sh_all = ps[p0[idx_all]][:, vc].astype(np.float32)
        tg = np.asarray(res.target)[p0[idx_all]]
        P_all = None
        if res.pcov is not None and np.isfinite(res.pcov.diagonal()[tg]).all():
            P_all = np.asarray(res.pcov[tg][:, tg].todense(), dtype=np.float64)
        fr = res.frame().iloc[p0[idx_all]].reset_index(drop=True)
        prof_all = {c: fr[c].to_numpy() for c in PROFILE + ('source',)}
        log('%-11s imputed in %.1f s; %d covered' % (lab, time.time() - t1, idx_all.size))
        del res, ps
        tp = prof_all['theta_perp'].astype(np.float64)
        mw = prof_all['mean_weight'].astype(np.float64)
        src = prof_all['source'].astype(str)
        for th_lab, th in thresholds:
            sel = fi.rdr_information(tp, src, th)['keep']
            fit_set(lab, th_lab, 'theta_perp', idx_all[sel], Sh_all[sel],
                    None if P_all is None else P_all[np.ix_(sel, sel)],
                    {c: v[sel] for c, v in prof_all.items()}, True)
        # alternative rules: a mean-weight cap on top of the default threshold, and the
        # theta_perp-only threshold that keeps the same number of probands
        if a.rules and lab in a.rule_methods.split(','):
            base = fi.rdr_information(tp, src, 0.02)['keep']
            for cap in [float(x) for x in a.rules.split(',')]:
                sel = base & (mw <= cap)
                k = int(sel.sum())
                fit_set(lab, '0.02', 'mw<=%g' % cap, idx_all[sel], Sh_all[sel],
                        None if P_all is None else P_all[np.ix_(sel, sel)], None, False)
                order = np.argsort(-np.where(src != '', tp, -np.inf), kind='stable')
                sel2 = np.zeros(tp.size, dtype=bool)
                sel2[order[:k]] = True
                fit_set(lab, '0.02', 'tp_top%d' % k, idx_all[sel2], Sh_all[sel2],
                        None if P_all is None else P_all[np.ix_(sel2, sel2)], None, False)
        if rows_out:
            pd.concat(rows_out, ignore_index=True).to_csv(
                os.path.join(a.work, 'iprof_%s.csv.gz' % tag), index=False)
        pd.DataFrame(tot).to_csv(os.path.join(a.work, 'iprof_tot_%s.csv' % tag), index=False)
        log('%-11s done in %.1f s' % (lab, time.time() - t1))
    log('== done in %.1f s; peak RSS %.2f GB' % (time.time() - t0, V._status('VmHWM') / 2 ** 30))


# ---- report --------------------------------------------------------------------------------------

TP_BANDS = (-np.inf, 0.005, 0.02, 0.05, 0.1, 0.2, 0.4, np.inf)


def _band(x, edges):
    import pandas as pd
    return pd.cut(x, edges, right=False)


def report(a):
    import pandas as pd
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    pd.set_option('display.max_columns', 30)
    fl = sorted(glob.glob(os.path.join(a.work, 'iprof_*_s*.csv.gz')))
    df = pd.concat([pd.read_csv(f, dtype={'min_tp': str}) for f in fl], ignore_index=True)
    tt = pd.concat([pd.read_csv(f, dtype={'min_tp': str})
                    for f in sorted(glob.glob(os.path.join(a.work, 'iprof_tot_*.csv')))],
                   ignore_index=True)
    out = []

    def put(title, x):
        out.append('\n## ' + title + '\n')
        out.append(x.to_string() if hasattr(x, 'to_string') else str(x))

    put('Total expected HE bias (attribution; direct solve as a check)',
        tt.groupby(['pop', 'method', 'min_tp', 'rule', 'fit', 'covar'])[
            ['n', 'bias_vo', 'bias_vp', 'bias_vp_pp', 'direct_vp']].mean().round(4))
    df['tp_band'] = _band(df.theta_perp, TP_BANDS).astype(str)
    df['rel_share'] = np.where(df.theta_perp > 0, df.tp_relatives / df.theta_perp, np.nan)
    df['m_band'] = _band(df.mean_weight, (-np.inf, 1e-9, 0.1, 0.2, 0.3, 0.4, 0.45, np.inf)).astype(str)
    df['excess'] = (1 - (1 + df.theta_perp) / 2) - df.mean_weight
    key = ['pop', 'method', 'min_tp', 'fit', 'covar']
    for (pop, fit, covar), g in df.groupby(['pop', 'fit', 'covar']):
        if fit != a.fit or covar not in a.covars.split(','):
            continue
        sub = g[g.min_tp == 'none']
        put('%s %s %s, every covered proband: mean n*b_i (v_p) by theta_perp band and method'
            % (pop, fit, covar),
            sub.pivot_table(index='tp_band', columns='method', values='nb_vp',
                            aggfunc='mean').round(4))
        put('%s %s %s, every covered proband: counts' % (pop, fit, covar),
            sub.pivot_table(index='tp_band', columns='method', values='nb_vp',
                            aggfunc='count'))
        put('%s %s %s, every covered proband: mean n*b_i (v_p) by theta_perp band and mean-weight '
            'band' % (pop, fit, covar),
            sub.pivot_table(index=['method', 'tp_band'], columns='m_band', values='nb_vp',
                            aggfunc='mean').round(4))
        put('%s %s %s, every covered proband: mean n*b_i (v_p) by theta_perp band and source'
            % (pop, fit, covar),
            sub.pivot_table(index=['method', 'tp_band'], columns='source', values='nb_vp',
                            aggfunc=['mean', 'count']).round(4))
    # regressions within the kept set
    regs = []
    for (pop, meth, thr, fit, covar), g in df.groupby(key):
        if fit != a.fit:
            continue
        g = g[np.isfinite(g.theta_perp) & np.isfinite(g.mean_weight)]
        if len(g) < 200:
            continue
        y = g.nb_vp.to_numpy()
        cols = {'1': np.ones(len(g)), 'tp': g.theta_perp.to_numpy(),
                'mw': g.mean_weight.to_numpy(),
                'rel': np.nan_to_num(g.rel_share.to_numpy()),
                'mw_x_anc2': g.mean_weight.to_numpy() * g.anc.to_numpy() ** 2,
                'anc2': g.anc.to_numpy() ** 2}
        for spec in (('1', 'tp'), ('1', 'tp', 'mw'), ('1', 'tp', 'mw', 'rel'),
                     ('1', 'tp', 'anc2', 'mw_x_anc2')):
            X = np.column_stack([cols[c] for c in spec])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            r = y - X @ beta
            r2 = 1 - r.var() / y.var() if y.var() > 0 else np.nan
            regs.append(dict(pop=pop, method=meth, min_tp=thr, covar=covar, spec='+'.join(spec),
                             n=len(g), r2=r2, **{'b_' + c: v for c, v in zip(spec, beta)}))
    put('Regressions of n*b_i (v_p) on the profile (%s fit)' % a.fit,
        pd.DataFrame(regs).round(4).to_string(index=False))
    # HB-4 classes among the kept probands
    k = df[(df.min_tp == '0.02') & (df.fit == a.fit)]
    put('Kept at 0.02 (%s fit): mean n*b_i (v_p) by HB-4 nuclear class' % a.fit,
        k.pivot_table(index=['pop', 'covar', 'cls'], columns='method', values='nb_vp',
                      aggfunc='mean').round(4))
    with open(os.path.join(a.work, 'iprof_report.txt'), 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('\n'.join(out))


def main(argv=None):
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--work', required=True)
    p.add_argument('--pop', required=True, choices=[k for k in V.POPS if V.is_structured(k)])
    p.add_argument('--size', default='medium', choices=sorted(V.SIZES))
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--methods', default='all')
    p.add_argument('--rdr-n', type=int, default=4000)
    p.add_argument('--m', type=int, default=None)
    p.add_argument('--thresholds', default='none,0.02')
    p.add_argument('--fits', default='uncorr,corr')
    p.add_argument('--covars', default='none,pcs')
    p.add_argument('--rules', default='0.4,0.35,0.3',
                   help='mean-weight caps tried on top of theta_perp >= 0.02 ("" for none)')
    p.add_argument('--rule-methods', default='best,best_pc')
    p = sub.add_parser('report')
    p.add_argument('--work', required=True)
    p.add_argument('--fit', default='corr')
    p.add_argument('--covars', default='none,pcs')
    a = ap.parse_args(argv)
    if a.cmd == 'run':
        run(a)
    else:
        report(a)


if __name__ == '__main__':
    main()
