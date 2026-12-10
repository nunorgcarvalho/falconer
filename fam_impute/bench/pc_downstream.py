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

**The information rule (decision D-0065).**  `--thresholds none,0.01,0.02,...` refits each
method on the rows falconer's RDR path keeps at each `min_theta_perp`
(`fam_impute.rdr_information`: covered probands with $\theta^\perp$ at or above it), with
$R_{oo}, R_{pp}, R_{op}$ rebuilt on those rows as `grm.rdr` would; a threshold that keeps the
same rows as an earlier one is recorded (`same_rows_as:<label>`) and not refitted.  On a
filtered set the oracle is refitted on the same rows (`fit='oracle'`, HE only), so the
method's bias can be read against the true parents' on identical probands.  Diagnostics per
threshold: n, n_excluded and excluded:<source> counts; per method the quantiles of
$\theta^\perp$ over the covered probands.

**The variance along the PCs (the non-direct re-scoring, falconer.rdr).**  Under the user's framing the
parental components are a catch-all for non-direct variance, stratification included, so with PCs
as fixed effects the variance they explain goes back into the non-direct total:
`nondirect` $= v_p + c_{op} + $ `pc_var`, with `pc_var` the variance along the centered PCs beyond
what the fitted components predict there.  HE: $(y'H_cy - \mathrm{tr}(H_c\hat V))/n$, exact in
expectation for `he_exp` ($E[y'H_cy] = \mathrm{tr}(H_c\Sigma)$, and $\hat V$ is linear in
$\hat\theta$); REML: $\hat\beta'S\hat\beta - \mathrm{tr}(S\,\mathrm{Cov}(\hat\beta))$ with the
GLS effects.  `pc_var_raw` is the uncorrected sample variance of the fitted PC values.  With
`--pc-random`, REML is also fitted with the PCs as a fourth variance component (covar `pcre`,
kernel $(n/k)H_c$), whose component is `pc_var`.  Without PCs, `pc_var` = 0.

**Parental PCs and the direct signal along the PCs (task 184054).**  `--covars` picks the PC
sets: `pcs` (the probands' PCs), `ppcs` (the mid-parents': each method's parental sums / 2,
true or imputed, projected onto the same axes, `falconer.rdr.parental_pcs`), `both` (parental
then the probands', the within-family design of Sotoudeh et al. 2026, PNAS; the probands' part
is `pc_direct`, added to `direct` $= v_o +$ `pc_direct`), each with an optional number of PCs
(`pcs40`).  The axes are `falconer.pca` on the PC mean's fit set; their first 10 are the PC
mean's own.  `--phenos` adds `P2`, a direct effect along ancestry: $s_2^{1/2}\tilde u$ with
$u = Z_o w$, $w = Z_o'\tilde a/n$ (fixed direct effects proportional to the SNPs' association
with ancestry; variance $s_2 = 0.05$, so the direct truth is 0.45), and `P3`, P1 and P2
together.  The expected-HE PC variances use $E[\hat\beta'M\hat\beta] = \mathrm{tr}(MLΣL')$ with
$L$ the OLS map to the PC effects, less $\mathrm{tr}(MLVL')$ at the fitted components.
Diagnostics per method and threshold: the $R^2$ of ancestry (`anc_r2:<set><k>`) and of $u$
(`dir_r2:...`) on each PC set, and how close the imputed mid-parent PCs are to the true
parents' and to the probands' (`corr_par_true:PC1`, `corr_par_pro:PC1`, `seg_share:PC1` =
Var(proband - mid-parent) / Var(proband)).  REML also records `pc_var_ols`: the PC variance
from the OLS effects at REML's fitted covariance, which separates GLS weighting from the
components in the REML-HE gap.  `--n-chrom` overrides the genome's number of 1-Morgan
chromosomes (the `pop` label gets `_c<n>`).  For `both`, the parts of the PC variance
(`falconer.rdr.pc_part_matrices`): `pc_direct`, `pc_parental`, `pc_cross` and their total, and
the deviation parts with the probands' PCs as $D = C - P$ (`pc_seg_direct` $= b^2$Var(D),
`pc_seg_parental`, `pc_seg_cross`); REML adds a standard error to each (`<metric>_se`).
`bothms` is `both` with the diagnostic `min_segregation` rule (`--min-seg`).

Rows of the output table (`pcdown_<pop>_<size>_s<seed>.csv`): pop, size, seed, method,
min_tp (the threshold label, 'none' = every covered proband),
fit ('uncorr' / 'corr' / 'oracle'), covar ('none' / 'pcs'), pheno ('P0' / 'P1'), estimator ('he_exp',
'he', 'reml'), draw, metric, value.  Metrics: v_o, v_p, c_op (2 Cov), v_e, pc_var, pc_var_raw,
nondirect and, for REML, the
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
import re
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
STRAT = 0.05                             # environmental variance of ancestry (P1, P3)
DIRSTRAT = 0.05                          # direct variance along ancestry (P2, P3)
# phenotype models: (environment of ancestry, direct effect along ancestry)
PHENOS = {'P0': (0.0, 0.0), 'P1': (STRAT, 0.0), 'P2': (0.0, DIRSTRAT), 'P3': (STRAT, DIRSTRAT)}
COMPS = ('v_o', 'v_p', 'c_op', 'v_e')

# `best` is the allele-level cascade since psg-integration 170c712 (BEN-2 ran what is now
# `best_proband`); the best_proband rows were added for the information-rule sweep
METHODS = [('true', None, {}),
           ('snipar', 'snipar', {'ibd': 'true'}),
           ('snipar_pc', 'snipar_pc', {'ibd': 'true', 'pc': True}),
           ('glaive', 'glaive', {}),
           ('glaive[pc]', 'glaive:mean=pc', {'pc': True}),
           ('uaf_pc', 'uaf_pc', {'pc': True}),
           ('best', 'best', {'ibd': 'true'}),
           ('best[pc]', 'best', {'ibd': 'true', 'pc': True}),
           ('best_proband', 'best_proband', {'ibd': 'true'}),
           ('best_proband[pc]', 'best_proband', {'ibd': 'true', 'pc': True}),
           ('best_pc', V.BEST_PC, {'ibd': 'true', 'pc': True}),
           # D-0112: snipar_rel on the pooled and on the PC mean, and `best` with both of its
           # relatives-based members on the PC mean
           ('snipar_rel', 'snipar_rel', {'ibd': 'true'}),
           ('snipar_rel[pc]', 'snipar_rel:mean=pc', {'ibd': 'true', 'pc': True}),
           ('best_rel_pc', V.BEST_REL_PC, {'ibd': 'true', 'pc': True}),
           # D-0115: `best` with PCs given is its PC form (best[pc] above); best[pop] is the
           # opt-out, the population-mean members under the same PC mean
           ('best[pop]', 'best:mean=pop', {'ibd': 'true', 'pc': True})]


def _thresholds(spec):
    """[(label, min_theta_perp or None)] from 'none,0.01,0.02'."""
    out = []
    for x in str(spec).split(','):
        x = x.strip()
        out.append(('none', None) if x == 'none' else ('%g' % float(x), float(x)))
    return out


def _pc_set(covar, n_pcs):
    """('pcs' | 'ppcs' | 'both' | 'bothms', number of PCs) of a covariate label such as 'ppcs' or
    'both20' (None for 'none' / 'pcre').  'bothms' is 'both' with falconer.rdr's diagnostic
    min_segregation rule (--min-seg) applied to the probands' PCs."""
    m_ = re.fullmatch(r'(pcs|ppcs|bothms|both)(\d*)', covar)
    if m_ is None:
        return None
    return m_.group(1), int(m_.group(2) or n_pcs)


def _design(covar, n_pcs, pro, par):
    """(C, isdir, pair) of a covariate set over some rows: the probands' PCs `pro`, the
    mid-parent PCs `par` (n, K each), or both (parental first; isdir marks the probands' columns,
    pair gives each probands' column the position of the parental column on the same axis, for
    the deviation parts of falconer.rdr.pc_part_matrices; None for one set)."""
    kind, k = _pc_set(covar, n_pcs)
    if kind == 'pcs':
        return pro[:, :k], np.zeros(k, dtype=bool), None
    if kind == 'ppcs':
        return par[:, :k], np.zeros(k, dtype=bool), None
    return (np.column_stack([par[:, :k], pro[:, :k]]), np.r_[np.zeros(k, bool), np.ones(k, bool)],
            np.r_[np.full(k, -1), np.arange(k)])


def _r2(y, C):
    """R^2 of y on [1, C]."""
    A = np.column_stack([np.ones(len(y)), C])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(1.0 - np.var(y - A @ b) / np.var(y))


def _pc_terms(C, isdir, KK, pair=None):
    r"""The pieces of the PC variances of HE (falconer.rdr, method='he') for the PC columns C
    (n, k) with isdir marking the probands' own: Lt = L' with L the OLS map y -> PC effects
    (intercept fitted), S the covariance of the centered columns, the matrices M of the parts
    (falconer.rdr.pc_part_matrices: 'tot' = S, 'dir' = S_C, 'nd' = S - S_C, 'par', 'cross', and
    with `pair` the deviation parts 'sdir', 'spar', 'scross'), tr(M L K_c L') for the fitted
    matrices and the error (the correction is linear in the components), and L L'."""
    from falconer.rdr import pc_part_matrices
    n = C.shape[0]
    A_ = np.column_stack([np.ones(n), C])
    Lt = np.linalg.pinv(A_)[1:].T
    Cc = C - C.mean(axis=0)
    Sx = Cc.T @ Cc / n
    Ms = pc_part_matrices(Sx, isdir, pair)
    LL = Lt.T @ Lt
    tK = [Lt.T @ (K @ Lt) for K in KK] + [LL]
    trK = {k_: np.array([np.trace(M_ @ T_) for T_ in tK]) for k_, M_ in Ms.items()}
    return Lt, Sx, Ms, trK, LL


def _pc_draws(Lt, Sx, Ms, trK, Y, TH):
    """The PC variance parts of the phenotype columns Y (n, d) with HE estimates TH (K+1, d):
    b'Mb - tr(M L V L') per part, and the raw b'Sb."""
    Bh = Lt.T @ Y
    PV = {k_: np.einsum('kd,kl,ld->d', Bh, M_, Bh) - trK[k_] @ TH for k_, M_ in Ms.items()}
    return PV, np.einsum('kd,kl,ld->d', Bh, Sx, Bh)


SEG_PARTS = (('sdir', 'pc_seg_direct'), ('spar', 'pc_seg_parental'), ('scross', 'pc_seg_cross'))


def _emit_pc(emit, lab, fit, covar, ph, est, d, th, pv, raw, th_lab):
    """The components and the PC variances of one fit: pc_var (the non-direct part of the PC
    variance), pc_direct (the probands' own PCs of 'both'), their total, the split of pc_var into
    the parental PCs alone (pc_parental) and the cross term (pc_cross), and the direct and
    non-direct totals."""
    for j, c in enumerate(COMPS):
        emit(lab, fit, covar, ph, est, d, c, th[j], min_tp=th_lab)
    emit(lab, fit, covar, ph, est, d, 'pc_var', pv['nd'], min_tp=th_lab)
    emit(lab, fit, covar, ph, est, d, 'pc_direct', pv['dir'], min_tp=th_lab)
    emit(lab, fit, covar, ph, est, d, 'pc_var_total', pv['tot'], min_tp=th_lab)
    if 'par' in pv:
        emit(lab, fit, covar, ph, est, d, 'pc_parental', pv['par'], min_tp=th_lab)
        emit(lab, fit, covar, ph, est, d, 'pc_cross', pv['cross'], min_tp=th_lab)
    for k_, nm in SEG_PARTS:
        if k_ in pv:
            emit(lab, fit, covar, ph, est, d, nm, pv[k_], min_tp=th_lab)
    emit(lab, fit, covar, ph, est, d, 'pc_var_raw', raw, min_tp=th_lab)
    emit(lab, fit, covar, ph, est, d, 'nondirect', th[1] + th[2] + pv['nd'], min_tp=th_lab)
    emit(lab, fit, covar, ph, est, d, 'direct', th[0] + pv['dir'], min_tp=th_lab)


def _ancestry_diag(emit, lab, th_lab, at_i, ut_i, pro, par, par_true, ks):
    """How much of the ancestry (P1's environment) and of the direct ancestry score (P2's
    direct effect) each PC set captures (R^2), the within-family share of the direct score
    (R^2 on both sets less R^2 on the parental PCs), and how close the (imputed) mid-parent
    PCs are to the true parents' and to the probands' own."""
    for k in ks:
        for nm, C in (('pcs', pro[:, :k]), ('ppcs', par[:, :k]), ('ppcs_true', par_true[:, :k]),
                      ('both', np.column_stack([par[:, :k], pro[:, :k]]))):
            emit(lab, '', '', '', 'diag', -1, 'anc_r2:%s%d' % (nm, k), _r2(at_i, C), min_tp=th_lab)
            emit(lab, '', '', '', 'diag', -1, 'dir_r2:%s%d' % (nm, k), _r2(ut_i, C), min_tp=th_lab)
    for j in range(min(3, par.shape[1])):
        emit(lab, '', '', '', 'diag', -1, 'corr_par_true:PC%d' % (j + 1),
             np.corrcoef(par[:, j], par_true[:, j])[0, 1], min_tp=th_lab)
        emit(lab, '', '', '', 'diag', -1, 'corr_par_pro:PC%d' % (j + 1),
             np.corrcoef(par[:, j], pro[:, j])[0, 1], min_tp=th_lab)
        emit(lab, '', '', '', 'diag', -1, 'seg_share:PC%d' % (j + 1),
             np.var(pro[:, j] - par[:, j]) / np.var(pro[:, j]), min_tp=th_lab)


def _reml(a, lab, fit, covar, th_lab, KK, sub_loc, C_all, isdir, Y, idx, D, emit, log, pair=None):
    """REML (falconer.greml.fit) on the `sub_loc` rows of the matrices KK, for the first
    `reml_draws` draws of each phenotype model, with a wall-time limit per fit.

    covar 'none' (intercept only), a PC set as fixed effects ('pcs', 'ppcs', 'both', with an
    optional number of PCs; `C_all` its columns over the rows `idx`, `isdir` marking the
    probands' own PCs of 'both'; pc_var, pc_direct from their GLS effects and covariance, as
    `falconer.rdr.fit`) or 'pcre' (PCs as a fourth variance component with kernel (n/k) H_c,
    whose component is pc_var; `falconer.rdr`).  For the fixed sets the PC variance is also
    computed from the OLS effects at REML's fitted covariance (`pc_var_ols`, the total), the
    quantity HE uses, to separate the effect of GLS weighting from that of the components."""
    from falconer import greml
    from falconer.rdr import _quad_corr, _quad_variance, pc_part_matrices
    mats = [np.ascontiguousarray(K[np.ix_(sub_loc, sub_loc)], dtype=np.float32) for K in KK]
    names = ['o', 'p', 'op']
    Cs = None if covar == 'none' else C_all[sub_loc]
    if covar == 'pcre':
        mats.append(_pc_kernel(Cs).astype(np.float32))
        names.append('pc')
        Cs = None
    KA = None
    if Cs is not None:
        ns = len(sub_loc)
        A_ = np.column_stack([np.ones(ns), Cs])
        KA = [M_.astype(np.float64) @ A_ for M_ in mats]
        AtA_inv = np.linalg.pinv(A_.T @ A_)
        Lols = (AtA_inv @ A_.T)[1:]
        Cc_ = Cs - Cs.mean(axis=0)
        Sx = Cc_.T @ Cc_ / ns
    Gs = greml.GRMSet.from_arrays(mats, names=names)
    del mats
    for ph in a.phenos.split(','):
        for d in range(min(a.reml_draws, D)):
            t2 = time.time()
            try:
                yv = Y[ph][idx][sub_loc, d]
                msgs = []
                try:
                    with _alarm(a.reml_timeout):
                        try:
                            r = greml.fit(Gs, yv, Cs, n_threads=a.threads, log=msgs.append)
                            fb = 0.0
                        except ValueError:
                            # HE's start can leave H indefinite (the cross term): start from
                            # MPH's split, and count it
                            msgs.clear()
                            r = greml.fit(Gs, yv, Cs, n_threads=a.threads, init='mph',
                                          log=msgs.append)
                            fb = 1.0
                except _Timeout:
                    emit(lab, fit, covar, ph, 'reml', d, 'timeout', 1.0, min_tp=th_lab)
                    tail = [m_ for m_ in msgs if m_.strip()][-4:]
                    log('%-12s [%s] REML %s %s %s %d: no result in %d s; last: %s'
                        % (lab, th_lab, fit, covar, ph, d, a.reml_timeout,
                           ' | '.join(t_.strip() for t_ in tail)))
                    emit(lab, fit, covar, ph, 'reml', d, 'seconds', time.time() - t2, min_tp=th_lab)
                    continue
                emit(lab, fit, covar, ph, 'reml', d, 'init_fallback', fb, min_tp=th_lab)
                v, se = np.asarray(r.var, float), np.asarray(r.var_se, float)
                if covar == 'pcre':                  # o, p, op, pc, e
                    pcv, pcse, raw = v[3], se[3], np.nan
                    v, se = np.r_[v[:3], v[4]], np.r_[se[:3], se[4]]
                elif Cs is not None:
                    cn = list(r.covariates)
                    j_ = [cn.index(x) for x in cn if x != 'intercept']
                    cols = [int(cn[j][1:]) - 1 for j in j_]           # 'x3' -> column 2
                    b_ = np.asarray(r.beta, float)[0, j_]
                    Sb_ = np.asarray(r.beta_cov, float)[np.ix_(j_, j_)]
                    Sk = Sx[np.ix_(cols, cols)]
                    raw = float(b_ @ Sk @ b_)
                    pr_ = None if (pair is None or len(cols) < len(isdir)) else pair
                    Ms_ = pc_part_matrices(Sk, isdir[cols], pr_)
                    parts = {k_: _quad_variance(M_, b_, Sb_) for k_, M_ in Ms_.items()}
                    if isdir[cols].any():
                        emit(lab, fit, covar, ph, 'reml', d, 'pc_split_corr',
                             _quad_corr(Ms_['dir'], Ms_['nd'], b_, Sb_), min_tp=th_lab)
                    pdir, pdirse = parts['dir']
                    pcv, pcse = parts['nd']
                    for k_, nm in (('par', 'pc_parental'), ('cross', 'pc_cross'), ('tot', 'pc_total'))\
                            + SEG_PARTS:
                        if k_ in parts:
                            emit(lab, fit, covar, ph, 'reml', d, nm, parts[k_][0], min_tp=th_lab)
                            emit(lab, fit, covar, ph, 'reml', d, nm + '_se', parts[k_][1],
                                 min_tp=th_lab)
                    # the OLS total at REML's covariance (what HE's pc_var computes)
                    VA = v[3] * np.column_stack([np.ones(len(sub_loc)), Cs])
                    for c_ in range(3):
                        VA = VA + v[c_] * KA[c_]
                    bo = Lols @ yv
                    Co = Lols @ VA @ AtA_inv[:, 1:]
                    emit(lab, fit, covar, ph, 'reml', d, 'pc_var_ols',
                         float(bo @ Sx @ bo) - float(np.trace(Sx @ Co)), min_tp=th_lab)
                    emit(lab, fit, covar, ph, 'reml', d, 'pc_var_ols_raw', float(bo @ Sx @ bo),
                         min_tp=th_lab)
                    emit(lab, fit, covar, ph, 'reml', d, 'pc_var_total', pcv + pdir, min_tp=th_lab)
                else:
                    pcv, pcse, raw = 0.0, 0.0, 0.0
                if covar == 'pcre' or Cs is None:
                    pdir, pdirse = 0.0, 0.0
                for j, c in enumerate(COMPS):
                    emit(lab, fit, covar, ph, 'reml', d, c, v[j], min_tp=th_lab)
                    emit(lab, fit, covar, ph, 'reml', d, c + '_se', se[j], min_tp=th_lab)
                emit(lab, fit, covar, ph, 'reml', d, 'pc_var', pcv, min_tp=th_lab)
                emit(lab, fit, covar, ph, 'reml', d, 'pc_var_se', pcse, min_tp=th_lab)
                emit(lab, fit, covar, ph, 'reml', d, 'pc_var_raw', raw, min_tp=th_lab)
                emit(lab, fit, covar, ph, 'reml', d, 'nondirect', v[1] + v[2] + pcv, min_tp=th_lab)
                emit(lab, fit, covar, ph, 'reml', d, 'pc_direct', pdir, min_tp=th_lab)
                emit(lab, fit, covar, ph, 'reml', d, 'pc_direct_se', pdirse, min_tp=th_lab)
                emit(lab, fit, covar, ph, 'reml', d, 'direct', v[0] + pdir, min_tp=th_lab)
                emit(lab, fit, covar, ph, 'reml', d, 'converged', float(r.converged), min_tp=th_lab)
                emit(lab, fit, covar, ph, 'reml', d, 'n_iter', r.n_iter, min_tp=th_lab)
                emit(lab, fit, covar, ph, 'reml', d, 'logL', r.logL, min_tp=th_lab)
            except Exception as e:               # noqa: BLE001
                emit(lab, fit, covar, ph, 'reml', d, 'error', 1.0, min_tp=th_lab)
                log('%-12s [%s] REML %s %s %s %d ERROR %r' % (lab, th_lab, fit, covar, ph, d, e))
            emit(lab, fit, covar, ph, 'reml', d, 'seconds', time.time() - t2, min_tp=th_lab)


# ---- the HE equations, dense -----------------------------------------------------------------------

def _basis(n, C):
    """Orthonormal basis of [1, C] (n, c)."""
    A = np.ones((n, 1)) if C is None else np.column_stack([np.ones(n), C])
    Q, R = np.linalg.qr(A)
    keep = np.abs(np.diag(R)) > 1e-10 * np.abs(R).max()
    return Q[:, keep]


def _pc_basis(C):
    """Orthonormal basis U (n, k) of the centered PC columns: H_c = U U'."""
    Cc = C - C.mean(axis=0)
    U, sv, _ = np.linalg.svd(Cc, full_matrices=False)
    return U[:, sv > 1e-10 * sv.max()]


def _pc_kernel(C):
    """falconer.rdr's random-PC kernel (n/k) H_c: centered, unit mean diagonal."""
    U = _pc_basis(C)
    return (U @ U.T) * (U.shape[0] / U.shape[1])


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
    from falconer import grm
    from falconer.fam_impute import MeanModel
    os.makedirs(a.work, exist_ok=True)
    tag = '%s_%s_s%d' % (a.pop, a.size, a.seed) + ('_c%d' % a.n_chrom if a.n_chrom else '')
    out_csv = os.path.join(a.work, 'pcdown_%s.csv' % tag)
    logf = open(os.path.join(a.work, 'pcdown_log_%s.txt' % tag), 'a')

    def log(*x):
        line = ' '.join(str(v) for v in x)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    rows = []

    def emit(method, fit, covar, pheno, est, draw, metric, value, min_tp='none'):
        rows.append(dict(pop=a.pop + ('_c%d' % a.n_chrom if a.n_chrom else ''), size=a.size, seed=a.seed, method=method, min_tp=min_tp,
                         fit=fit, covar=covar, pheno=pheno, estimator=est, draw=draw,
                         metric=metric, value=float(value) if value is not None else np.nan))

    t0 = time.time()
    if a.rdr_n:
        V.SIZES[a.size] = dict(V.SIZES[a.size], rdr_n=a.rdr_n)
    if a.m:
        V.SIZES[a.size] = dict(V.SIZES[a.size], m=a.m)
    if a.n_chrom:
        V.SIZES[a.size] = dict(V.SIZES[a.size], n_chrom=a.n_chrom)
    sim = V.simulate(a.pop, a.size, a.seed)
    log(V.write_profiles(sim, os.path.join(a.work, 'pcdown_profiles_%s.json' % tag)))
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
    log('PC mean: %d fit rows, K = %d' % (int(pcm.diagnostics.get('n_fit', -1)), pcm.n_pcs))
    # the PC axes of every covariate set: falconer.pca on the PC mean's fit set (its first
    # n_pcs components are the PC mean's own), the probands' genotypes and the mid-parents'
    # (parental sum / 2; true here, imputed per method below) projected onto them
    from falconer import pca as _pca
    from falconer.rdr import parental_pcs
    covars = a.covars.split(',')
    k_max = max([a.n_pcs] + [_pc_set(c, a.n_pcs)[1] for c in covars + a.reml_covars.split(',')
                             if _pc_set(c, a.n_pcs)])
    pres = _pca.pca((packed, n), k=k_max, individuals=pcm.fit_rows, seed=0, n_threads=a.threads)
    R0 = truth.rdr_rows
    n0 = R0.size
    vc = truth.vcols
    pro = pres.project(V.unpack(packed, n, R0, None))
    par_true = parental_pcs(pres, truth.S[R0])
    log('PCs: %d axes on %d fit rows; projected probands and true mid-parents' % (k_max, pcm.fit_rows.size))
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
    # a direct genetic value along ancestry (P2, P3): the probands' standardized genotypes on
    # the SNPs' association with ancestry, w = Z_o' a / n (fixed effects b proportional to w)
    u = (Zo @ (Zo.T @ at.astype(np.float32) / n0)).astype(np.float64)
    ut = (u - u.mean()) / u.std()
    log('direct ancestry score: corr with ancestry %.3f' % np.corrcoef(ut, at)[0, 1])
    # phenotype draws: genetic parts shared by every model
    rng = np.random.default_rng(1_000_003 * a.seed + 17)
    D = a.draws
    Bo = rng.standard_normal((M_snps, D)).astype(np.float32) * np.float32(np.sqrt(THETA[0] / M_snps))
    Bp = rng.standard_normal((M_snps, D)).astype(np.float32) * np.float32(np.sqrt(THETA[1] / (2 * M_snps)))
    G = (Zo @ Bo + Zp @ Bp).astype(np.float64)
    E = rng.standard_normal((n0, D))
    phenos = a.phenos.split(',')
    Y = {ph: G + np.sqrt(PHENOS[ph][0]) * at[:, None] + np.sqrt(PHENOS[ph][1]) * ut[:, None]
         + np.sqrt(SIGMA_E - sum(PHENOS[ph])) * E for ph in phenos}
    del Zo, Zp, Bo, Bp
    # a common random order for the REML subsets
    perm = np.random.default_rng(a.seed + 31).permutation(n0)
    ibd = inp.true_ibd().arrays()
    log('setup %.1f s' % (time.time() - t0))

    thresholds = _thresholds(a.thresholds)
    for lab, key, opt in METHODS:
        if a.methods != 'all' and lab not in a.methods.split(','):
            continue
        t1 = time.time()
        if key is None:
            idx = np.arange(n0)
            subsets = [('none', idx, None, None, {}, {'par': par_true})]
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
            Sh_all = ps[p0[idx]][:, vc].astype(np.float32)
            tg = np.asarray(res.target)[p0[idx]]
            P_all = None
            if res.pcov is not None and np.isfinite(res.pcov.diagonal()[tg]).all():
                P_all = np.asarray(res.pcov[tg][:, tg].todense(), dtype=np.float64)
            elif np.isfinite(np.asarray(res.tau2, dtype=np.float64)[tg]).all():
                t2 = np.asarray(res.tau2, dtype=np.float64)[tg]
                P_all = np.where(tg[:, None] == tg[None, :], t2[:, None], 0.0)
            # the information rule of falconer's RDR path (decision D-0065), at each threshold
            tp = np.asarray(res.theta_perp, dtype=np.float64)[tg]
            src_all = np.asarray(res.source).astype(str)[p0[idx]]
            par_all = parental_pcs(pres, ps[p0[idx]])       # imputed mid-parent PCs
            del res, ps
            emit(lab, '', '', '', 'diag', -1, 'seconds_impute', t_imp)
            emit(lab, '', '', '', 'diag', -1, 'n_covered', idx.size)
            for q_ in (0.0, 0.1, 0.25, 0.5):
                emit(lab, '', '', '', 'diag', -1, 'theta_perp_q%g' % q_, np.nanquantile(tp, q_)
                     if tp.size else np.nan)
            subsets, seen = [], {}
            for th_lab, th in thresholds:
                f = fi.rdr_information(tp, src_all, th)
                sel = f['keep']
                key_ = sel.tobytes()
                for s_, c_ in f['excluded_by_source'].items():
                    emit(lab, '', '', '', 'diag', -1, 'excluded:' + s_, c_, min_tp=th_lab)
                emit(lab, '', '', '', 'diag', -1, 'n_excluded', f['n_excluded'], min_tp=th_lab)
                if key_ in seen:
                    emit(lab, '', '', '', 'diag', -1, 'same_rows_as:' + seen[key_], 1.0, min_tp=th_lab)
                    continue
                seen[key_] = th_lab
                src = dict(zip(*np.unique(src_all[sel], return_counts=True)))
                subsets.append((th_lab, idx[sel], Sh_all[sel],
                                None if P_all is None else P_all[np.ix_(sel, sel)], src,
                                {'tp_min': float(np.nanmin(tp[sel])) if sel.any() else np.nan,
                                 'par': par_all[sel]}))
            del Sh_all, P_all, par_all
        for th_lab, idx, Sh, P, src, extra in subsets:
            t3 = time.time()
            ni = idx.size
            emit(lab, '', '', '', 'diag', -1, 'n', ni, min_tp=th_lab)
            if ni < 200:
                log('%-12s [%s] covers %d probands; skipped' % (lab, th_lab, ni))
                continue
            if key is None:
                Ks = [K for K in Rt]
            else:
                Gm = grm.rdr(X0[idx].astype(np.float32), parental_sum=Sh, n_threads=a.threads)
                Ks = [Gm.columns(k, np.arange(ni)).astype(np.float64) for k in range(3)]
                del Gm
            for s_, c_ in src.items():
                emit(lab, '', '', '', 'diag', -1, 'share:' + (s_ or 'none'), c_ / ni, min_tp=th_lab)
            cr = _offdiag_corr(Ks)
            emit(lab, '', '', '', 'diag', -1, 'corr_oo_pp', cr[0, 1], min_tp=th_lab)
            emit(lab, '', '', '', 'diag', -1, 'corr_oo_op', cr[0, 2], min_tp=th_lab)
            emit(lab, '', '', '', 'diag', -1, 'corr_pp_op', cr[1, 2], min_tp=th_lab)
            Rt_i = [K[np.ix_(idx, idx)] for K in Rt]
            at_i, ut_i = at[idx], ut[idx]
            emit(lab, '', '', '', 'diag', -1, 'corr_anc_dir', np.corrcoef(at_i, ut_i)[0, 1], min_tp=th_lab)
            _ancestry_diag(emit, lab, th_lab, at_i, ut_i, pro[idx], extra['par'], par_true[idx],
                           sorted({_pc_set(c, a.n_pcs)[1] for c in covars if _pc_set(c, a.n_pcs)}
                                  | {a.n_pcs}))
            sub = perm[np.isin(perm, idx)][:a.n_reml]
            sub_loc = np.searchsorted(idx, sub)
            fits = [('uncorr', Ks)]
            if P is not None and lab != 'true':
                fits.append(('corr', [Ks[0], Ks[1] + 2.0 * P, Ks[2]]))
            if lab != 'true' and th_lab != 'none':
                fits.append(('oracle', Rt_i))          # the true parents on the same rows: HE only
            for fit, KK in fits:
                for covar in covars:
                    if covar == 'none':
                        C, isdir, pair = None, None, None
                    else:
                        C, isdir, pair = _design(covar, a.n_pcs, pro[idx], extra['par'])
                        if isdir.any():
                            # falconer.rdr's rule: a proband PC that hardly varies within
                            # families (given the parental PCs) is left out of the direct set
                            from falconer.rdr import within_family_share
                            sh = within_family_share(C[:, isdir], C[:, ~isdir])
                            if fit == 'uncorr':
                                for j_, v_ in enumerate(sh[:3]):
                                    emit(lab, '', covar, '', 'diag', -1, 'wf_share:PC%d' % (j_ + 1), v_,
                                         min_tp=th_lab)
                            drop = (np.flatnonzero(isdir)[sh < a.min_seg]
                                    if _pc_set(covar, a.n_pcs)[0] == 'bothms' else np.zeros(0, int))
                            emit(lab, fit, covar, '', 'diag', -1, 'n_direct_pcs',
                                 int(isdir.sum()) - drop.size, min_tp=th_lab)
                            keep_c = np.setdiff1d(np.arange(C.shape[1]), drop)
                            C, isdir, pair = C[:, keep_c], isdir[keep_c], pair[keep_c]
                    Q = _basis(ni, C)
                    he = HEEquations(KK, Q)
                    emit(lab, fit, covar, '', 'diag', -1, 'cond_M', np.linalg.cond(he.M), min_tp=th_lab)
                    # expected estimate: E[q] under the true model, plus the rank-one terms
                    Eq0 = sum(THETA[c] * he.tr_all(Rt_i[c]) for c in range(3) if THETA[c] != 0)
                    Eq0 = Eq0 + SIGMA_E * he.M[:, -1]
                    # the stratified terms form one vector, sqrt(s) a + sqrt(s2) u, so their
                    # covariance (P3) is a rank-one term with the cross products included
                    # the variance along the PCs (falconer.rdr, method='he'): with L the OLS map
                    # y -> PC effects, E[b'Mb] = tr(M L Sigma L') under the true model, less
                    # tr(M L V L') at the fitted components (V linear in them), for M = S (the
                    # total), S_D (the probands' own PCs of 'both': pc_direct) and S - S_D
                    if C is not None:
                        Lt, Sx, Ms, trK, LL = _pc_terms(C, isdir, KK, pair)
                        SigL = sum(THETA[c] * (Rt_i[c] @ Lt) for c in range(3) if THETA[c] != 0)
                        LSL0 = Lt.T @ SigL
                    for ph in phenos:
                        s_, s2_ = PHENOS[ph]
                        sv = np.sqrt(s_) * at_i + np.sqrt(s2_) * ut_i
                        Eq = Eq0 - (s_ + s2_) * he.M[:, -1] + he.q_rank1(sv)
                        th = he.solve(Eq)
                        if C is None:
                            pv = dict(tot=0.0, dir=0.0, nd=0.0, par=0.0, cross=0.0)
                            raw = 0.0
                        else:
                            svL = sv @ Lt
                            LSL = LSL0 + (SIGMA_E - s_ - s2_) * LL + np.outer(svL, svL)
                            pv = {k_: float(np.trace(M_ @ LSL)) - float(trK[k_] @ th)
                                  for k_, M_ in Ms.items()}
                            raw = float(np.trace(Sx @ LSL))
                        _emit_pc(emit, lab, fit, covar, ph, 'he_exp', -1, th, pv, raw, th_lab)
                        # phenotype draws
                        Yi = Y[ph][idx]
                        q = he.q(Yi)
                        TH = np.linalg.solve(he.M, q)
                        if C is None:
                            PV = {k_: np.zeros(D) for k_ in ('tot', 'dir', 'nd', 'par', 'cross')}
                            RAW = np.zeros(D)
                        else:
                            PV, RAW = _pc_draws(Lt, Sx, Ms, trK, Yi, TH)
                        for d in range(D):
                            _emit_pc(emit, lab, fit, covar, ph, 'he', d, TH[:, d],
                                     {k_: v_[d] for k_, v_ in PV.items()}, RAW[d], th_lab)
                    del he
                    if fit == 'oracle':
                        continue
                    # REML on the subset
                    if (a.reml_draws > 0 and sub.size >= 200
                            and (fit in a.reml_fits.split(',') or lab == 'true')
                            and (a.reml_thresholds == 'all' or lab == 'true'
                                 or th_lab in [t_ for t_, _ in _thresholds(a.reml_thresholds)])):
                        for cv in ([covar] + (['pcre'] if covar == 'pcs' and a.pc_random else [])):
                            if cv not in a.reml_covars.split(','):
                                continue
                            _reml(a, lab, fit, cv, th_lab, KK, sub_loc, C, isdir, Y, idx, D,
                                  emit, log, pair)
                            emit(lab, fit, cv, '', 'diag', -1, 'n_reml', sub.size, min_tp=th_lab)
            _write(rows, out_csv)
            log('%-12s [%s] n=%5d  %.1f s  corr(oo,pp)=%.3f' % (lab, th_lab, ni, time.time() - t3,
                                                              cr[0, 1]))
            del Ks, Rt_i, fits, P
        log('%-12s done in %.1f s' % (lab, time.time() - t1))
        _write(rows, out_csv)
    log('== done in %.1f s; peak RSS %.2f GB' % (time.time() - t0, V._status('VmHWM') / 2 ** 30))


def _write(rows, path):
    import csv
    cols = ('pop', 'size', 'seed', 'method', 'min_tp', 'fit', 'covar', 'pheno', 'estimator', 'draw',
            'metric', 'value')
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def summary(a):
    import pandas as pd
    files = sorted(f for f in glob.glob(os.path.join(a.work, 'pcdown_*.csv'))
                   if not f.endswith('pcdown_table.csv'))     # not the summary's own output
    df = pd.concat([pd.read_csv(f, dtype={'min_tp': str}) for f in files], ignore_index=True)
    if 'min_tp' not in df:
        df['min_tp'] = 'none'                   # BEN-2's files: every covered proband
    df['min_tp'] = df['min_tp'].fillna('none')
    df.to_csv(os.path.join(a.work, 'pcdown_table.csv'), index=False)
    out = []
    est = df[df.estimator.isin(['he_exp', 'he', 'reml'])
             & df.metric.isin(COMPS + ('pc_var', 'pc_var_raw', 'nondirect'))]
    g = est.groupby(['pop', 'method', 'min_tp', 'fit', 'covar', 'pheno', 'estimator', 'metric'])['value']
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
    p.add_argument('--pop', required=True, choices=[k for k in V.POPS if V.is_structured(k)])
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
    p.add_argument('--n-chrom', type=int, default=None,
                   help='chromosomes of 1 Morgan each (overrides the size; more chromosomes '
                        'make the realized genomic ancestry closer to the pedigree ancestry)')
    p.add_argument('--reml-thresholds', default='all',
                   help="thresholds (labels as in --thresholds) at which REML is fitted, or 'all'")
    p.add_argument('--reml-fits', default='uncorr,corr', help='fits REML is run for')
    p.add_argument('--reml-covars', default='none,pcs,pcre',
                   help="covariate settings REML is run for: none, pcs (fixed), pcre (random PCs)")
    p.add_argument('--pc-random', action='store_true',
                   help="also fit REML with the PCs as a fourth variance component (covar 'pcre')")
    p.add_argument('--covars', default='none,pcs',
                   help="covariate sets of the HE fits (and the candidates for REML): none, pcs "
                        "(the probands' PCs), ppcs (the mid-parents', from the true or imputed "
                        "parental sums), both (parental then the probands', whose variance is "
                        "pc_direct), bothms (both with the --min-seg rule); a number of PCs may "
                        "follow, e.g. pcs40 (default --n-pcs)")
    p.add_argument('--n-pcs', type=int, default=10, help='PCs of a covariate set without a number')
    p.add_argument('--min-seg', type=float, default=0.01,
                   help="falconer.rdr's diagnostic min_segregation, applied to the probands' "
                        "PCs of 'bothms' only")
    p.add_argument('--phenos', default='P0,P1',
                   help='phenotype models: P0 (none), P1 (environment of ancestry), P2 (direct '
                        'effect along ancestry), P3 (both)')
    p.add_argument('--thresholds', default='none',
                   help="comma-separated min_theta_perp values of falconer's RDR information "
                        "rule ('none' = every covered proband): each distinct set of rows is fitted")
    p = sub.add_parser('summary')
    p.add_argument('--work', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'run':
        run(a)
    else:
        summary(a)


if __name__ == '__main__':
    main()
