#!/usr/bin/env python3
r"""Do PC-aware parental imputations make RDR and GREML unstable under population structure?
(BEN-2, decision D-0058; design notes/fam_impute/fam_impute_design.md, section 12.)

Real-data GREML with PC-aware imputed parents once gave nonsense, so `best` stays on pooled
frequencies until the PC-aware methods are shown to work downstream.  This script simulates a
structured population (the `bn05`, `mig05` populations of `vs_popstatgensim`, or their sparse,
biobank-like samples), imputes the parents of a random set of up to `rdr_n` probands with each
method, builds the RDR relationship matrices $R_{oo}, R_{pp}, R_{op}$ (`falconer.grm.rdr`) from
the imputed parental sums, and fits the variance components three ways:

* **Expected Haseman-Elston estimate** given the genotypes (no phenotype noise).  HE is linear
  in $yy'$: with $r = Py$ ($P$ projecting out the intercept and any covariates) its equations
  are $M\hat\theta = q$ with $M_{ak} = \mathrm{tr}(P A_a P K_k)$, $q_a = r'A_a r$, $A_a$ the
  matrix $K_a$ with a zero diagonal and the last row and column the error term ($A = K = I$),
  exactly `falconer.he.fit` with `diagonal=False`.  So $E[\hat\theta] = M^{-1}E[q]$ with
  $E[q_a] = \mathrm{tr}(PA_aP\Sigma)$ for the true covariance
  $\Sigma = \theta_o R^*_{oo} + \theta_p R^*_{pp} + \sigma^2_e I + s\,\tilde a\tilde a'$, where
  the starred matrices come from the true parents and $\tilde a$ is standardized ancestry.
* **HE on phenotype draws** (`draws` per job): the same equations with $q$ from each draw.
* **REML** (`falconer.greml.fit`) on the first `reml_draws` draws, on a common random subset
  of at most `n_reml` probands (dense REML costs $O(n^3)$ per iteration).

The phenotypes are drawn from the RDR model itself, so the oracle is unbiased by construction:
$y = Z_o b + Z_p d + e$ (+ $s^{1/2}\tilde a$), with $Z_o$, $Z_p$ the standardized offspring
genotypes and true parental sums over the probands (the standardization of `grm.rdr`),
$b \sim N(0, \theta_o/M)$, $d \sim N(0, \theta_p/(2M))$, so that
$\mathrm{Cov}(y) = \theta_o R^*_{oo} + \theta_p R^*_{pp} + \sigma^2_e I$ given the genotypes;
$\theta = (0.4, 0.1, 0)$ and $\sigma^2_e = 0.5$.  Two phenotype models: `P0`, no
environmental stratification; `P1`, an environmental effect of the ancestry with variance
$s = 0.05$ (the error variance 0.45).  Each fit is run with no covariates (`none`) and with
the top 10 PCs of the PC mean model as fixed effects (`pcs`).  For methods with a posterior
covariance ($P$: BLUP plans, snipar's pcov, the cascades) each fit is repeated with
$R_{pp} + 2P$ (`corr`).

Methods: the true parents (`true`), snipar and snipar_pc (true IBD), glaive and glaive[pc],
uaf_pc (the lone-proband imputation on PC frequencies: $\hat S = g + 2\hat p_i$; `uaf_pop` is
left out, since $\hat S = g + 2p$ makes $R_{pp} = R_{oo}/4$ and $R_{op} = R_{oo}/2$, so the
model is not identified), `best` (pooled), `best[pc]` (pooled, with uaf_pc for lone probands;
what `best` does when PCs are given) and `best_pc` (every relatives-based member on the PC
mean).  Each method is fitted on the probands it covers; the oracle columns of the same rows
come from the true matrices restricted to them.

Rows of the output table (`pcdown_<pop>_<size>_s<seed>.csv`): pop, size, seed, method,
fit ('uncorr' / 'corr'), covar ('none' / 'pcs'), pheno ('P0' / 'P1'), estimator ('he_exp',
'he', 'reml'), draw, metric, value.  Metrics: v_o, v_p, c_op (2 Cov), v_e and, for REML, the
standard errors, convergence, iterations and log-likelihood; diagnostics per method (n, the
condition number of HE's M, the correlations among the off-diagonals of the three matrices).

Usage:

    S=fam_impute/bench/pc_downstream.py
    python3 $S run --pop bn05 --size medium --seed 1 --work W --threads 4
    python3 $S summary --work W                  # -> W/pcdown_summary.txt

Simulated data only."""
import argparse
import glob
import os
import sys
import time
import traceback
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import vs_popstatgensim as V  # noqa: E402

THETA = np.array([0.4, 0.1, 0.0])        # Var(g_o), Var(g_par), 2 Cov
SIGMA_E = 0.5
STRAT = 0.05                             # environmental variance of ancestry (P1)
COMPS = ('v_o', 'v_p', 'c_op', 'v_e')

METHODS = [('true', None, {}),
           ('snipar', 'snipar', {'ibd': 'true'}),
           ('snipar_pc', 'snipar_pc', {'ibd': 'true', 'pc': True}),
           ('glaive', 'glaive', {}),
           ('glaive[pc]', 'glaive:mean=pc', {'pc': True}),
           ('uaf_pc', 'uaf_pc', {'pc': True}),
           ('best', 'best', {'ibd': 'true'}),
           ('best[pc]', 'best', {'ibd': 'true', 'pc': True}),
           ('best_pc', V.BEST_PC, {'ibd': 'true', 'pc': True})]


# ---- the HE equations, dense -----------------------------------------------------------------------

def _basis(n, C):
    """Orthonormal basis of [1, C] (n, c)."""
    A = np.ones((n, 1)) if C is None else np.column_stack([np.ones(n), C])
    Q, R = np.linalg.qr(A)
    keep = np.abs(np.diag(R)) > 1e-10 * np.abs(R).max()
    return Q[:, keep]


class HEEquations:
    r"""$M$ and the pieces of $q$ of `falconer.he.fit` (diagonal=False) for dense matrices
    `Ks` (K, each (n, n)) and the projection out of `Q` (n, c): $B_a = P A_a P$ is never formed;
    $\mathrm{tr}(B_a K) = \langle A_a, K\rangle - 2\langle W_a, KQ\rangle
    + \mathrm{tr}(C_a Q'KQ)$ with $W_a = A_aQ$, $C_a = Q'W_a$."""

    def __init__(self, Ks, Q):
        self.Q = Q
        self.A = []
        for K in Ks:
            A = np.array(K, dtype=np.float64, copy=True)
            np.fill_diagonal(A, 0.0)
            self.A.append(A)
        self.W = [A @ Q for A in self.A]
        self.C = [Q.T @ W for W in self.W]
        n = Q.shape[0]
        self.n = n
        cols = [self.tr_all(K) for K in Ks]
        # error column K = I: tr(P A_a P) = tr(A_a) - 2 tr(Q'W_a) + tr(C_a)
        ecol = np.array([-2.0 * np.trace(Q.T @ W) + np.trace(C) for W, C in zip(self.W, self.C)]
                        + [n - Q.shape[1]])
        M = np.zeros((len(Ks) + 1, len(Ks) + 1))
        for k, c in enumerate(cols):
            M[:, k] = c
        M[:, -1] = ecol
        self.M = M

    def tr(self, a, K):
        """tr(P A_a P K) for a symmetric dense K."""
        KQ = K @ self.Q
        return (np.einsum('ij,ij->', self.A[a], K) - 2.0 * np.einsum('ij,ij->', self.W[a], KQ)
                + np.einsum('ij,ji->', self.C[a], self.Q.T @ KQ))

    def tr_all(self, K):
        """Column of M for K: tr(P A_a P K) for every a, then tr(P K) (the error row)."""
        KQ = K @ self.Q
        out = [np.einsum('ij,ij->', A, K) - 2.0 * np.einsum('ij,ij->', W, KQ)
               + np.einsum('ij,ji->', C, self.Q.T @ KQ)
               for A, W, C in zip(self.A, self.W, self.C)]
        out.append(np.trace(K) - np.einsum('ij,ij->', self.Q, KQ))
        return np.array(out)

    def q(self, Y):
        """(K+1, d) q of the columns of Y (n, d): r'A_a r and r'r, r = P y."""
        R = Y - self.Q @ (self.Q.T @ Y)
        out = [np.einsum('id,id->d', R, A @ R) for A in self.A]
        out.append(np.einsum('id,id->d', R, R))
        return np.array(out)

    def q_rank1(self, a_vec):
        """E[q] contribution of a rank-one covariance a a' (the column of a_vec's projection)."""
        return self.q(a_vec[:, None])[:, 0]

    def solve(self, q):
        return np.linalg.solve(self.M, q)


class _Timeout(Exception):
    pass


class _alarm:
    """Raise _Timeout after `sec` seconds of wall time (checked between Python operations:
    fastgreml's trust-region loop can retry steps without end on a near-singular model)."""

    def __init__(self, sec):
        self.sec = int(sec)

    def _fire(self, *_):
        raise _Timeout()

    def __enter__(self):
        import signal
        if self.sec > 0:
            self.old = signal.signal(signal.SIGALRM, self._fire)
            signal.alarm(self.sec)
        return self

    def __exit__(self, *exc):
        import signal
        if self.sec > 0:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, self.old)
        return False


# ---- one job -----------------------------------------------------------------------------------

def _standardized(X, S):
    """Z_o, Z_p of grm.rdr (in-sample frequencies; SNPs polymorphic in both)."""
    po = np.nanmean(X, axis=0) / 2
    pp = np.nanmean(S, axis=0) / 4
    ok = (po > 0) & (po < 1) & (pp > 0) & (pp < 1)
    Zo = (X[:, ok] - 2 * po[ok]) / np.sqrt(2 * po[ok] * (1 - po[ok]))
    Zp = (S[:, ok] - 4 * pp[ok]) / np.sqrt(2 * pp[ok] * (1 - pp[ok]))
    Zo[~np.isfinite(Zo)] = 0.0
    Zp[~np.isfinite(Zp)] = 0.0
    return Zo.astype(np.float32), Zp.astype(np.float32), int(ok.sum())


def _offdiag_corr(Ks):
    n = Ks[0].shape[0]
    iu = np.triu_indices(n, 1)
    sub = np.random.default_rng(0).choice(iu[0].size, min(iu[0].size, 2_000_000), replace=False)
    v = np.column_stack([K[iu[0][sub], iu[1][sub]] for K in Ks])
    return np.corrcoef(v.T)


def run(a):
    fi = V._falconer()
    from falconer import grm, greml
    from falconer.fam_impute import MeanModel
    os.makedirs(a.work, exist_ok=True)
    tag = '%s_%s_s%d' % (a.pop, a.size, a.seed)
    out_csv = os.path.join(a.work, 'pcdown_%s.csv' % tag)
    logf = open(os.path.join(a.work, 'pcdown_log_%s.txt' % tag), 'a')

    def log(*x):
        line = ' '.join(str(v) for v in x)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    rows = []

    def emit(method, fit, covar, pheno, est, draw, metric, value):
        rows.append(dict(pop=a.pop, size=a.size, seed=a.seed, method=method, fit=fit, covar=covar,
                         pheno=pheno, estimator=est, draw=draw, metric=metric,
                         value=float(value) if value is not None else np.nan))

    t0 = time.time()
    if a.rdr_n:
        V.SIZES[a.size] = dict(V.SIZES[a.size], rdr_n=a.rdr_n)
    if a.m:
        V.SIZES[a.size] = dict(V.SIZES[a.size], m=a.m)
    sim = V.simulate(a.pop, a.size, a.seed)
    inp = sim['inp']
    packed, n = inp.geno
    fam = inp.fam
    truth = V.Truth(sim, packed, n, fam, a.size)
    log('== %s size %s seed %d: %d genotyped, %d SNPs; simulated in %.1f s'
        % (a.pop, a.size, a.seed, n, packed.shape[0], time.time() - t0))
    if truth.anc is None:
        raise SystemExit('pc_downstream needs a structured population (demes)')
    pcm = MeanModel.pc((packed, n), np.arange(packed.shape[0]), fam, n_threads=a.threads,
                       max_pcs=10)
    pcs = np.asarray(pcm.design[:, 1:], dtype=np.float64)
    log('PC mean: %d fit rows, K = %d' % (int(pcm.diagnostics.get('n_fit', -1)), pcm.n_pcs))
    # the probands, their genotypes and true parental sums
    R0 = truth.rdr_rows
    n0 = R0.size
    vc = truth.vcols
    X0 = V.unpack(packed, n, R0, vc).astype(np.float64)
    S0 = truth.S[R0][:, vc].astype(np.float64)
    Zo, Zp, M_snps = _standardized(X0, S0)
    log('probands %d, SNPs %d' % (n0, M_snps))
    # the true matrices (the model the phenotypes are drawn from)
    Rt = [(Zo @ Zo.T).astype(np.float64) / M_snps, (Zp @ Zp.T).astype(np.float64) / (2 * M_snps)]
    Rt.append(((Zo @ Zp.T) + (Zp @ Zo.T)).astype(np.float64) / (2 * M_snps))
    # ancestry, standardized over the probands
    anc = truth.anc[R0].astype(np.float64)
    at = (anc - anc.mean()) / anc.std()
    # phenotype draws: genetic parts shared by P0 and P1
    rng = np.random.default_rng(1_000_003 * a.seed + 17)
    D = a.draws
    Bo = rng.standard_normal((M_snps, D)).astype(np.float32) * np.float32(np.sqrt(THETA[0] / M_snps))
    Bp = rng.standard_normal((M_snps, D)).astype(np.float32) * np.float32(np.sqrt(THETA[1] / (2 * M_snps)))
    G = (Zo @ Bo + Zp @ Bp).astype(np.float64)
    E = rng.standard_normal((n0, D))
    Y = {'P0': G + np.sqrt(SIGMA_E) * E,
         'P1': G + np.sqrt(STRAT) * at[:, None] + np.sqrt(SIGMA_E - STRAT) * E}
    del Zo, Zp, Bo, Bp
    # a common random order for the REML subsets
    perm = np.random.default_rng(a.seed + 31).permutation(n0)
    ibd = inp.true_ibd().arrays()
    log('setup %.1f s' % (time.time() - t0))

    for lab, key, opt in METHODS:
        if a.methods != 'all' and lab not in a.methods.split(','):
            continue
        t1 = time.time()
        if key is None:
            idx = np.arange(n0)
            Ks = [K for K in Rt]
            P = None
            src = {}
        else:
            kw = dict(chrom=inp.chrom, pos=inp.pos, cm=inp.cm, n_threads=a.threads)
            if opt.get('pc'):
                kw['mean'] = pcm
            if opt.get('ibd') == 'true':
                kw['ibd'] = ibd
            try:
                res = fi.impute((packed, n), fam, key, **kw)
            except Exception as e:                               # noqa: BLE001
                log('%-12s ERROR %r' % (lab, e))
                log(traceback.format_exc(limit=3))
                continue
            t_imp = time.time() - t1
            ind = np.asarray(res.individuals, dtype=np.int64)
            pos = np.full(n, -1, dtype=np.int64)
            pos[ind] = np.arange(ind.size)
            p0 = pos[R0]
            ps = np.asarray(res.par_sum)
            ok = p0 >= 0
            ok[ok] = np.isfinite(ps[p0[ok]][:, vc]).all(axis=1)
            idx = np.flatnonzero(ok)
            if idx.size < 200:
                log('%-12s covers %d probands; skipped' % (lab, idx.size))
                continue
            Sh = ps[p0[idx]][:, vc].astype(np.float32)
            Gm = grm.rdr(X0[idx].astype(np.float32), parental_sum=Sh, n_threads=a.threads)
            Ks = [Gm.columns(k, np.arange(idx.size)).astype(np.float64) for k in range(3)]
            tg = np.asarray(res.target)[p0[idx]]
            P = None
            if res.pcov is not None and np.isfinite(res.pcov.diagonal()[tg]).all():
                P = np.asarray(res.pcov[tg][:, tg].todense(), dtype=np.float64)
            elif np.isfinite(np.asarray(res.tau2, dtype=np.float64)[tg]).all():
                t2 = np.asarray(res.tau2, dtype=np.float64)[tg]
                P = np.where(tg[:, None] == tg[None, :], t2[:, None], 0.0)
            src = dict(zip(*np.unique(np.asarray(res.source).astype(str)[p0[idx]],
                                      return_counts=True)))
            del res
            emit(lab, '', '', '', 'diag', -1, 'seconds_impute', t_imp)
        ni = idx.size
        emit(lab, '', '', '', 'diag', -1, 'n', ni)
        for s_, c_ in src.items():
            emit(lab, '', '', '', 'diag', -1, 'share:' + (s_ or 'none'), c_ / ni)
        cr = _offdiag_corr(Ks)
        emit(lab, '', '', '', 'diag', -1, 'corr_oo_pp', cr[0, 1])
        emit(lab, '', '', '', 'diag', -1, 'corr_oo_op', cr[0, 2])
        emit(lab, '', '', '', 'diag', -1, 'corr_pp_op', cr[1, 2])
        Rt_i = [K[np.ix_(idx, idx)] for K in Rt]
        at_i = at[idx]
        sub = perm[np.isin(perm, idx)][:a.n_reml]
        sub_loc = np.searchsorted(idx, sub)
        fits = [('uncorr', Ks)]
        if P is not None and lab != 'true':
            Kc = [Ks[0], Ks[1] + 2.0 * P, Ks[2]]
            fits.append(('corr', Kc))
        for fit, KK in fits:
            for covar in ('none', 'pcs'):
                C = None if covar == 'none' else pcs[R0[idx]]
                Q = _basis(ni, C)
                he = HEEquations(KK, Q)
                emit(lab, fit, covar, '', 'diag', -1, 'cond_M', np.linalg.cond(he.M))
                # expected estimate: E[q] under the true model, plus the stratification term
                Eq0 = sum(THETA[c] * he.tr_all(Rt_i[c]) for c in range(3) if THETA[c] != 0)
                Eq0 = Eq0 + SIGMA_E * he.M[:, -1]
                Eq1 = Eq0 - STRAT * he.M[:, -1] + STRAT * he.q_rank1(at_i)
                for ph, Eq in (('P0', Eq0), ('P1', Eq1)):
                    th = he.solve(Eq)
                    for j, c in enumerate(COMPS):
                        emit(lab, fit, covar, ph, 'he_exp', -1, c, th[j])
                    # phenotype draws
                    q = he.q(Y[ph][idx])
                    TH = np.linalg.solve(he.M, q)
                    for d in range(D):
                        for j, c in enumerate(COMPS):
                            emit(lab, fit, covar, ph, 'he', d, c, TH[j, d])
                del he
                # REML on the subset
                if a.reml_draws > 0 and sub.size >= 200:
                    Gs = greml.GRMSet.from_arrays(
                        [np.ascontiguousarray(K[np.ix_(sub_loc, sub_loc)], dtype=np.float32)
                         for K in KK], names=['o', 'p', 'op'])
                    Cs = None if covar == 'none' else pcs[R0[idx]][sub_loc]
                    for ph in ('P0', 'P1'):
                        for d in range(min(a.reml_draws, D)):
                            t2 = time.time()
                            try:
                                yv = Y[ph][idx][sub_loc, d]
                                msgs = []
                                try:
                                    with _alarm(a.reml_timeout):
                                        try:
                                            r = greml.fit(Gs, yv, Cs, n_threads=a.threads,
                                                          log=msgs.append)
                                            fb = 0.0
                                        except ValueError:
                                            # HE's start can leave H indefinite (the cross
                                            # term): start from MPH's split, and count it
                                            msgs.clear()
                                            r = greml.fit(Gs, yv, Cs, n_threads=a.threads,
                                                          init='mph', log=msgs.append)
                                            fb = 1.0
                                except _Timeout:
                                    emit(lab, fit, covar, ph, 'reml', d, 'timeout', 1.0)
                                    tail = [m_ for m_ in msgs if m_.strip()][-4:]
                                    log('%-12s REML %s %s %s %d: no result in %d s; last: %s'
                                        % (lab, fit, covar, ph, d, a.reml_timeout,
                                           ' | '.join(t_.strip() for t_ in tail)))
                                    emit(lab, fit, covar, ph, 'reml', d, 'seconds',
                                         time.time() - t2)
                                    continue
                                emit(lab, fit, covar, ph, 'reml', d, 'init_fallback', fb)
                                v, se = np.asarray(r.var, float), np.asarray(r.var_se, float)
                                for j, c in enumerate(COMPS):
                                    emit(lab, fit, covar, ph, 'reml', d, c, v[j])
                                    emit(lab, fit, covar, ph, 'reml', d, c + '_se', se[j])
                                emit(lab, fit, covar, ph, 'reml', d, 'converged', float(r.converged))
                                emit(lab, fit, covar, ph, 'reml', d, 'n_iter', r.n_iter)
                                emit(lab, fit, covar, ph, 'reml', d, 'logL', r.logL)
                            except Exception as e:               # noqa: BLE001
                                emit(lab, fit, covar, ph, 'reml', d, 'error', 1.0)
                                log('%-12s REML %s %s %s %d ERROR %r' % (lab, fit, covar, ph, d, e))
                            emit(lab, fit, covar, ph, 'reml', d, 'seconds', time.time() - t2)
                    emit(lab, fit, covar, '', 'diag', -1, 'n_reml', sub.size)
                    del Gs
        _write(rows, out_csv)
        log('%-12s n=%5d  %.1f s  corr(oo,pp)=%.3f' % (lab, ni, time.time() - t1, cr[0, 1]))
        del Ks, Rt_i, fits, P
    log('== done in %.1f s; peak RSS %.2f GB' % (time.time() - t0, V._status('VmHWM') / 2 ** 30))


def _write(rows, path):
    import csv
    cols = ('pop', 'size', 'seed', 'method', 'fit', 'covar', 'pheno', 'estimator', 'draw', 'metric',
            'value')
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def summary(a):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(a.work, 'pcdown_*.csv')))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(os.path.join(a.work, 'pcdown_table.csv'), index=False)
    out = []
    est = df[df.estimator.isin(['he_exp', 'he', 'reml']) & df.metric.isin(COMPS)]
    g = est.groupby(['pop', 'method', 'fit', 'covar', 'pheno', 'estimator', 'metric'])['value']
    t = g.agg(['mean', 'std', 'count']).reset_index()
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 5000)
    out.append(t.to_string(index=False, float_format=lambda x: '%.4f' % x))
    with open(os.path.join(a.work, 'pcdown_summary.txt'), 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('\n'.join(out))


def main(argv=None):
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--work', required=True)
    p.add_argument('--pop', required=True, choices=[k for k, v in V.POPS.items() if v.get('demes')])
    p.add_argument('--size', default='medium', choices=sorted(V.SIZES))
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--methods', default='all')
    p.add_argument('--draws', type=int, default=20, help='phenotype draws (HE)')
    p.add_argument('--reml-draws', type=int, default=5, help='of which fitted by REML')
    p.add_argument('--n-reml', type=int, default=4000, help='probands in the REML fits')
    p.add_argument('--reml-timeout', type=int, default=900, help='seconds per REML fit')
    p.add_argument('--rdr-n', type=int, default=None, help='probands (default: the size)')
    p.add_argument('--m', type=int, default=None, help='SNPs (overrides the size)')
    p = sub.add_parser('summary')
    p.add_argument('--work', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'run':
        run(a)
    else:
        summary(a)


if __name__ == '__main__':
    main()
