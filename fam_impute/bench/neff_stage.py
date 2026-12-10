#!/usr/bin/env python3
"""Validation of fam_impute's stage-5 N_eff on a popstatgensim cohort (task NEFF-2).

For each method on one simulated cohort (`vs_popstatgensim.simulate`: Poisson sibships, a
share of three generations genotyped, so trios, one-parent families, sibships, relatives-only
and lone probands mix):

  * tier A, a priori: `fam_impute.plan(...)` and `plan_neff` (a block method's expected
    theta_perp from the cohort's frequencies);
  * tier B, after imputation: `result.neff()` (cohort value, median and harmonic mean over
    SNPs) and `result.calibration()` (empirical vs reported theta_perp per method);
  * with the simulator's truth: the realized error variance of the imputed mean parent against
    the reported tau2 (sum over probands of mean_j ((S - S_hat) / 2)^2 / V_j over sum tau2);
  * tier C, realized: null phenotypes (N(0, 1), independent), OLS y ~ 1 + g + S_hat per SNP
    over the probands with theta_perp >= 0.  'design' is the mean over SNPs of the N_eff that
    the realized Gram matrix implies (what the OLS SE reports, sigma^2 = 1) divided by the
    stage-5 per-SNP prediction; 'real' is the mean over SNPs and replicates of
    est^2 V N_eff_pred / k (k = 2 for the direct effect, 1 for the NTC and the population
    effect), 1 when the prediction is right.

    PSGS_SRC=<popstatgensim>/src python3 fam_impute/bench/neff_stage.py --pop rm --size small \\
        --seed 1 --reps 20 --out results.tsv

Simulated data only; the output holds summary statistics, no individual-level values.
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
_spec = importlib.util.spec_from_file_location('fam_impute_bench',
                                               os.path.join(HERE, 'vs_popstatgensim.py'))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

METHODS = [('observed', 'observed', {}), ('lin_FS[blup]', 'lin_FS', {}),
           ('lin_eq2[blup]', 'lin_eq2', {}), ('glaive', 'glaive', {}),
           ('snipar', 'snipar', {'ibd': True}), ('snipar[backup]', 'snipar:backup=true', {'ibd': True}),
           ('snipar_rel', 'snipar_rel', {'ibd': True}), ('best', 'best', {'ibd': True}),
           ('uaf_pop', 'uaf_pop', {})]


def _get(df, est, tg, col='neff'):
    sel = df[(df['estimator'] == est) & (df['target'] == tg)]
    return float(sel[col].iloc[0]) if len(sel) else float('nan')


def realized(res, G, freq, reps, rng, chunk=2000):
    """Tier C on null phenotypes; returns a dict of ratios (see the module docstring)."""
    from falconer.fam_impute import neff as N
    tp = res.theta_perp[res.target]
    use = (res.source != '') & np.isfinite(tp) & (tp >= 0)
    snp = res.neff_snp
    pred = N.pooled_m1(snp['n_covered'], snp['Theta'])
    V = 2 * freq * (1 - freq)
    ok = (V > 0) & (snp['n_covered'] > 0) & np.asarray(pred['estimable'], dtype=bool)
    rows = res.individuals[use]
    Y = rng.standard_normal((rows.size, reps))
    Y -= Y.mean(0)
    acc = {k: [] for k in ('design_delta', 'design_alpha', 'design_beta', 'real_delta',
                           'real_alpha', 'real_beta')}
    S_all = res.par_sum
    for a in range(0, res.m, chunk):
        sl = slice(a, min(a + chunk, res.m))
        js = np.flatnonzero(ok[sl]) + a
        if not js.size:
            continue
        g = G[rows][:, js].astype(np.float64)
        S = np.asarray(S_all[use][:, js], dtype=np.float64)
        g -= g.mean(0)
        S -= S.mean(0)
        a11, a12, a22 = (g * g).sum(0), (g * S).sum(0), (S * S).sum(0)
        det = a11 * a22 - a12 ** 2
        v = V[js]
        nd, na, nb = pred['delta'][js], pred['alpha'][js], pred['beta'][js]
        acc['design_delta'].append((2 * det / (v * a22)) / nd)
        acc['design_alpha'].append((det / (v * a11)) / na)
        acc['design_beta'].append((det / (v * (a11 + a22 - 2 * a12))) / nb)
        b1, b2 = g.T @ Y, S.T @ Y                                  # (k, reps)
        d = (a22[:, None] * b1 - a12[:, None] * b2) / det[:, None]
        al = (a11[:, None] * b2 - a12[:, None] * b1) / det[:, None]
        acc['real_delta'].append((d ** 2 * (v * nd / 2)[:, None]).ravel())
        acc['real_alpha'].append((al ** 2 * (v * na)[:, None]).ravel())
        acc['real_beta'].append(((d + al) ** 2 * (v * nb)[:, None]).ravel())
    out = {}
    for k, parts in acc.items():
        x = np.concatenate(parts) if parts else np.zeros(0)
        out[k] = float(np.mean(x)) if x.size else float('nan')
        if k.startswith('real') and x.size:
            out[k + '_se'] = float(np.std(x) / np.sqrt(x.size))
    out['n_snps'] = int(ok.sum())
    out['n_used'] = int(use.sum())
    return out


def truth_tau2(res, S_true, freq):
    """Sum over covered probands with a positive tau2 of the realized mean-parent error variance
    (sigma^2 units, mean over SNPs) over the sum of the reported tau2."""
    V = 2 * freq * (1 - freq)
    t2 = res.tau2[res.target]
    use = (res.source != '') & np.isfinite(t2) & (t2 > 0)
    if not use.any():
        return float('nan'), 0
    Sh = np.asarray(res.par_sum[use], dtype=np.float64)
    St = S_true[res.individuals[use]]
    ok = V > 0
    e = ((St[:, ok] - Sh[:, ok]) / 2) ** 2 / V[ok]
    real = np.nanmean(e, axis=1)
    fin = np.isfinite(real)
    return float(real[fin].sum() / t2[use][fin].sum()), int(fin.sum())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--pop', default='rm')
    ap.add_argument('--size', default='small')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--methods', default=','.join(lab for lab, _, _ in METHODS))
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    fi = bench._falconer()
    t0 = time.time()
    sim = bench.simulate(a.pop, a.size, a.seed)
    print(bench.profile_summary(sim['profiles']), flush=True)
    if a.out:
        bench.write_profiles(sim, a.out + '.profiles.json')
    inp = sim['inp']
    packed, n = inp.geno
    G = bench.unpack(packed, n)                                  # (n, m) float32 dosages
    freq = np.asarray(inp.freq, dtype=np.float64)
    m = freq.size
    S_true = inp.true_parent_sum()
    ibd = inp.true_ibd().arrays()
    fam = inp.fam
    print('cohort: %d genotyped, %d SNPs, simulated in %.0f s' % (n, m, time.time() - t0))
    mm = fi.MeanModel.given(freq, np.arange(m), m)
    rng = np.random.default_rng(a.seed + 99)
    rows = []

    def emit(method, metric, value):
        rows.append((a.pop, a.size, a.seed, method, metric, value))
        print('%-16s %-28s %s' % (method, metric, value))

    want = a.methods.split(',')
    for lab, key, opt in METHODS:
        if lab not in want:
            continue
        kw = dict(chrom=inp.chrom, pos=inp.pos, cm=inp.cm, n_threads=a.threads)
        if opt.get('ibd'):
            kw['ibd'] = ibd
        t1 = time.time()
        pl = fi.plan(fam, key, mean=mm, ibd=kw.get('ibd'))
        A = fi.plan_neff(pl)
        log = []
        res = fi.impute((packed, n), fam, key, log=log.append, **kw)
        B = res.neff()
        for est, tg in (('pooled_m1', 'delta'), ('pooled_m1', 'alpha'), ('stratified', 'delta'),
                        ('rdr_3comp', 'rdr_vp')):
            emit(lab, '%s_%s_apriori' % (est, tg), _get(A, est, tg))
            emit(lab, '%s_%s_after' % (est, tg), _get(B, est, tg))
        emit(lab, 'N_after', _get(B, 'pooled_m1', 'delta', 'N'))
        emit(lab, 'pooled_m1_delta_median', _get(B, 'pooled_m1', 'delta', 'neff_median'))
        emit(lab, 'pooled_m1_delta_harmonic', _get(B, 'pooled_m1', 'delta', 'neff_harmonic'))
        emit(lab, 'Theta_snp_cv', float(np.std(res.neff_snp['Theta'])
                                        / max(np.mean(res.neff_snp['Theta']), 1e-300)))
        cal = res.calibration()
        for _, r in cal.iterrows():
            emit(lab, 'calib_ratio[%s]' % r['group'], r['ratio'])
            emit(lab, 'calib_flag[%s]' % r['group'], bool(r['flag']))
        tr, k = truth_tau2(res, S_true, freq)
        emit(lab, 'truth_tau2_ratio', tr)
        if _get(B, 'pooled_m1', 'alpha') > 0:
            rz = realized(res, G, freq, a.reps, rng)
            for kk, v in rz.items():
                emit(lab, 'gwas_' + kk, v)
        emit(lab, 'seconds', time.time() - t1)
        emit(lab, 'seconds_neff', res.timing.get('neff', float('nan')))
    if a.out:
        with open(a.out, 'w') as f:
            f.write('pop\tsize\tseed\tmethod\tmetric\tvalue\n')
            for r in rows:
                f.write('\t'.join(str(x) for x in r) + '\n')


if __name__ == '__main__':
    main()
