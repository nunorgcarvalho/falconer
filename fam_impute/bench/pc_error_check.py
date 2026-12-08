#!/usr/bin/env python3
r"""Imputed parental PCs in RDR's both-set fit: is the error calibrated, and which correction
removes the leak?  (Decision D-0083; the 184054 results, notes/fam_impute/RDR_parental_pc_results.md.)

With $Z = [\hat P, C]$ the fitted columns (imputed mid-parent PCs, the probands' own) and
$X = [P, C]$ the target columns (true mid-parent PCs), $y = X\beta + u$ gives
$Z'y = Z'X\beta + Z'u$: the regression on $Z$ is unbiased only when $Z'(X - Z) = Z'E \approx 0$,
$E = [e, 0]$, $e = P - \hat P$.  Every correction here is $\tilde\beta = W^{-1}Z'y$ for an
estimate $W$ of $Z'X$ (centered columns), and the parts of the PC variance use an estimate of
$S_X = X'X/n$ in place of $S_Z$:

* `none`: $W = Z'Z$, $S = S_Z$ (the current fit);
* `classical`: classical errors in variables with the reported error variance
  $\bar\Sigma = \overline{\mathrm{Var}(e_i)}$ (D-0083 as first worded):
  $W = Z'Z - n\,\mathrm{diag}(\bar\Sigma, 0)$, $S_{PP} = S_{\hat P\hat P} - \bar\Sigma$;
* `oracle`: $W = Z'X$ and $S_X$ from the true parents (the target);
* `mendel:<src>`: the Mendelian moments.  $C = P + D$ with $E[D \mid \text{parents}] = 0$, so
  $C'P \approx C'C - n\bar V_D$ ($\bar V_D$ the mean segregation covariance along the PCs), and
  $\hat P'P = \hat P'C - \hat P'D \approx \hat P'C - n\bar a\bar V_D$, with
  $a_i = 2\tilde\tau^2_i$ the weight of the proband's own genotype in its imputed mean parent
  (a calibrated imputation has $\mathrm{Cov}(\hat T_j, D_j) = \tau^2_j$ per SNP and
  $\mathrm{Var}(D_j) = \sigma^2_j/2$; with a weight constant over SNPs the linkage between SNPs
  enters through $\bar V_D$).  So
  $W = \begin{pmatrix}\hat P'C - n\bar a\bar V_D & \hat P'C\\ C'C - n\bar V_D & C'C\end{pmatrix}$ and
  $S_{PP} = S_{PC} = S_{CC} - \bar V_D$.  Under calibration $Z'E = 0$ and this is the plain fit
  in expectation.  Sources of $\bar V_D$: `emp` (the realized $D'D/n$ of the true parents: an
  oracle), `link` (Mendelian theory with linkage on the true parents' haplotypes, diagonal),
  `proxy` (the same theory on the probands' own haplotypes, as stand-ins for their parents',
  diagonal), `unl` (theory without linkage from the probands' heterozygosity), `sibs` (full sibs:
  $\overline{(C_1 - C_2)(C_1 - C_2)'}/2$) and `obs` (probands whose parents are both genotyped:
  $\overline{DD'}$, which a fit can read as the rows with zero reported error);
* `mendel_rep:<src>`: as `mendel:<src>` with $\hat P'D \approx n\bar\Sigma$ (the reported error
  variance, which leaves out the linkage between SNPs);
* `mendel_selfemp:emp`: as `mendel:emp` with the realized $\hat P'D$ (tests the self-weight step).

The reported error variance: fam_impute's per-target posterior variance of the mean parent,
$\tilde\tau^2_i$ (`tau2`, $\sigma^2$ units, the same at every SNP), through the projection
weights $w_j$ of `PCAResult.project`: $\Sigma_i = \tilde\tau^2_i\sum_j w_jw_j'\sigma_j^2$,
SNPs independent.

Reported per method (rows at the 0.02 information rule): per-SNP calibration
(mean $(\hat T - T)^2/\sigma^2$ against mean $\tilde\tau^2$, also by quartile of
$\theta^\perp$); per PC the empirical $\mathrm{Var}(e)$ against $\bar\Sigma$, $\mathrm{Cov}(C, e)$,
$\mathrm{Cov}(\hat P, e)$, $\mathrm{Cov}(\hat P, D)$ against $\bar\Sigma$, $\mathrm{Var}(\hat D)$
and the $\bar V_D$ sources; then for each correction the expected Haseman-Elston estimate
(exact given the genotypes, as `pc_downstream.py`) of `pc_direct`, the direct and non-direct
totals for P0-P3, and the mean and SD over phenotype draws.

    python fam_impute/bench/pc_error_check.py --pop bn05 --size medium --seed 1 --out DIR

Simulated data only."""
import argparse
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
from pc_downstream import (METHODS, PHENOS, SIGMA_E, THETA, HEEquations, _basis,  # noqa: E402
                           _standardized)
from pc_segregation import _weights, seg_variance  # noqa: E402


def _cov(A, B):
    """(k, l) cross-covariance of the columns of A and B (centered, / n)."""
    Ac, Bc = A - A.mean(0), B - B.mean(0)
    return Ac.T @ Bc / A.shape[0]


def segregation_var_sibs(pcs, sibships, exact_parental_pcs=None):
    """(V, n_units): the mean segregation covariance of the PCs, E[Var(D | parents)] with
    D = C - P, estimated from full sibs and from individuals whose parents' PCs are exact.

    pcs         (n, k) PC scores (projected as the parents' are)
    sibships    (n,) int labels: rows with the same label >= 0 are full sibs (-1: none); each
                pair within a sibship gives (C_1 - C_2)(C_1 - C_2)' / 2, since C_1 - C_2 =
                D_1 - D_2 and the two segregation terms are independent given the parents
    exact_parental_pcs
                optional (n, k) mid-parent PCs from observed parents (NaN rows: not observed);
                each such row gives D D'
    Linkage between SNPs is included (the estimate is empirical).  n_units counts the pairs
    and the rows with observed parents; V is None when there are none."""
    C = np.asarray(pcs, dtype=np.float64)
    C = C[:, None] if C.ndim == 1 else C
    acc = np.zeros((C.shape[1], C.shape[1]))
    units = 0
    if sibships is not None:
        lab = np.asarray(sibships).reshape(-1)
        if lab.size != C.shape[0]:
            raise ValueError('sibships must have one entry per row of pcs')
        ok = (lab >= 0) & np.all(np.isfinite(C), axis=1)
        rows = np.flatnonzero(ok)
        order = rows[np.argsort(lab[rows], kind='stable')]
        ls = lab[order]
        starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]]) if ls.size else np.zeros(0, int)
        ends = np.r_[starts[1:], ls.size]
        for s, e in zip(starts, ends):
            if e - s < 2:
                continue
            g = C[order[s:e]]
            i, j = np.triu_indices(e - s, 1)
            d = g[i] - g[j]
            acc += d.T @ d / 2.0
            units += d.shape[0]
    if exact_parental_pcs is not None:
        P = np.asarray(exact_parental_pcs, dtype=np.float64)
        P = P[:, None] if P.ndim == 1 else P
        if P.shape != C.shape:
            raise ValueError('exact_parental_pcs must have the shape of pcs')
        ok = np.all(np.isfinite(P), axis=1) & np.all(np.isfinite(C), axis=1)
        d = C[ok] - P[ok]
        acc += d.T @ d
        units += d.shape[0]
    return (acc / units if units else None), int(units)


def corrections(Ph, C, P, Sig_bar, VD, PhD_emp=None, selfw=None):
    """{name: (W, Sx)}: the estimates of Z'X / n and X'X / n of each correction (module
    docstring) for Z = [Ph, C], X = [P, C] (n, k each).  VD: {source: (k, k)}.  selfw: the mean
    self-weight 2 tau2 (then 'mendel:<src>' takes Cov(Ph, D) = selfw V_D, and 'mendel_rep:<src>'
    takes it to be the reported Sig_bar)."""
    k = C.shape[1]
    Spp, Spc, Scc = _cov(Ph, Ph), _cov(Ph, C), _cov(C, C)
    Sz = np.block([[Spp, Spc], [Spc.T, Scc]])
    out = {'none': (Sz, Sz)}
    Wc = Sz.copy()
    Wc[:k, :k] -= Sig_bar
    Sc = Sz.copy()
    Sc[:k, :k] -= Sig_bar
    out['classical'] = (Wc, Sc)
    if P is not None:
        Sx = np.block([[_cov(P, P), _cov(P, C)], [_cov(C, P), Scc]])
        Wo = np.block([[_cov(Ph, P), Spc], [_cov(C, P), Scc]])
        out['oracle'] = (Wo, Sx)
    for src, V_ in VD.items():
        if V_ is None:
            continue
        Sp = Scc - V_
        Sm = np.block([[Sp, Sp], [Sp, Scc]])
        PhD = Sig_bar if selfw is None else selfw * V_
        out['mendel:' + src] = (np.block([[Spc - PhD, Spc], [Scc - V_, Scc]]), Sm)
        if selfw is not None and src in ('emp', 'sibs'):
            out['mendel_rep:' + src] = (np.block([[Spc - Sig_bar, Spc], [Scc - V_, Scc]]), Sm)
        if src == 'emp' and PhD_emp is not None:
            out['mendel_selfemp:emp'] = (np.block([[Spc - PhD_emp, Spc], [Scc - V_, Scc]]), Sm)
    return out


def part_matrices(Sx, k):
    """The matrices of the parts of the PC variance for [parental (k), probands' (k)] columns
    paired axis by axis (falconer.rdr.pc_part_matrices)."""
    from falconer.rdr import pc_part_matrices
    isdir = np.r_[np.zeros(k, bool), np.ones(k, bool)]
    pair = np.r_[np.full(k, -1), np.arange(k)]
    return pc_part_matrices(Sx, isdir, pair)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pop', required=True)
    ap.add_argument('--size', default='medium')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n-chrom', type=int, default=None)
    ap.add_argument('--n-pcs', type=int, default=10)
    ap.add_argument('--methods', default='true,best,best_pc,glaive[pc]')
    ap.add_argument('--min-tp', type=float, default=0.02)
    ap.add_argument('--draws', type=int, default=20)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--oos', action='store_true',
                    help='fit the PCA without the probands (out-of-sample scores for them)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    tag = ('%s_%s_s%d' % (a.pop, a.size, a.seed) + ('_c%d' % a.n_chrom if a.n_chrom else '')
           + ('_oos' if a.oos else ''))
    lines = []

    def say(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    def flush():
        with open(os.path.join(a.out, 'pcerr_%s.txt' % tag), 'w') as fh:
            fh.write('\n'.join(lines) + '\n')

    t0 = time.time()
    if a.n_chrom:
        V.SIZES[a.size] = dict(V.SIZES[a.size], n_chrom=a.n_chrom)
    fi = V._falconer()
    from falconer import grm
    from falconer import pca as _pca
    from falconer.fam_impute import MeanModel
    from falconer.rdr import parental_pcs
    sim = V.simulate(a.pop, a.size, a.seed)
    inp = sim['inp']
    packed, n = inp.geno
    fam = inp.fam
    truth = V.Truth(sim, packed, n, fam, a.size)
    pcm = MeanModel.pc((packed, n), np.arange(packed.shape[0]), fam, n_threads=a.threads, max_pcs=10)
    k = a.n_pcs
    R0 = truth.rdr_rows
    fit_rows = np.setdiff1d(pcm.fit_rows, R0) if a.oos else pcm.fit_rows
    pres = _pca.pca((packed, n), k=k, individuals=fit_rows, seed=0, n_threads=a.threads)
    n0 = R0.size
    Xg = V.unpack(packed, n, R0, None)
    pro = pres.project(Xg)
    par_true = parental_pcs(pres, truth.S[R0])
    W = _weights(pres)
    sig2 = 2.0 * np.asarray(pres.freq, float) * (1.0 - np.asarray(pres.freq, float))
    Q1 = W.T @ (W * sig2[:, None])                 # Sigma_i = tau2_i Q1
    say('== %s: %d probands, %d SNPs, %d PCs (PCA on %d rows, %d of them probands); %.0f s'
        % (tag, n0, packed.shape[0], k, fit_rows.size, np.isin(fit_rows, R0).sum(), time.time() - t0))
    say('reported error per unit tau2 (Q1 = sum_j w_j w_j\' sigma_j^2): diag PC1-3 %s, '
        'max |offdiag| / diag %.3g' % (' '.join('%.3g' % v for v in np.diag(Q1)[:3]),
                                       np.abs(Q1 - np.diag(np.diag(Q1))).max() / np.diag(Q1).mean()))

    # ---- the segregation covariance, every source -------------------------------------------
    c = sim['cohort']
    ind = c.pop.individuals
    lookup = c._lookup()
    par_of = np.asarray(ind.parents_of(c.idx))                  # (n, 2) global, genotype rows' order
    mo_g, fa_g = par_of[R0, 0], par_of[R0, 1]
    store = c.pop.genome
    chrom = np.asarray(inp.chrom)
    morgan = np.asarray(inp.cm, dtype=np.float64) / 100.0
    lnk = np.zeros((n0, k))
    prx = np.zeros((n0, k))
    for lo in range(0, n0, 1000):
        rows = R0[lo:lo + 1000]
        for who in (mo_g[lo:lo + 1000], fa_g[lo:lo + 1000]):
            lnk[lo:lo + 1000] += seg_variance(store.haplotypes(who, inp.sites), W, chrom, morgan)[1]
        # the probands' own haplotypes as stand-ins for a parent's (two parents)
        prx[lo:lo + 1000] = 2.0 * seg_variance(store.haplotypes(c.idx[rows], inp.sites), W, chrom,
                                               morgan)[1]
    het = np.mean(Xg == 1, axis=0).astype(np.float64)
    VD_unl = 0.5 * W.T @ (W * het[:, None])
    D_true = pro - par_true
    # full sibs among all genotyped people
    ok = (par_of[:, 0] >= 0) & (par_of[:, 1] >= 0)
    keyp = par_of[:, 0].astype(np.int64) * (ind.n + 1) + par_of[:, 1]
    rows_sib = np.flatnonzero(ok)
    order = rows_sib[np.argsort(keyp[rows_sib], kind='stable')]
    ks_ = keyp[order]
    diffs = []
    starts = np.flatnonzero(np.r_[True, ks_[1:] != ks_[:-1]])
    ends = np.r_[starts[1:], ks_.size]
    groups = [order[s:e] for s, e in zip(starts, ends) if e - s >= 2]
    sib_rows = np.unique(np.concatenate(groups)) if groups else np.zeros(0, int)
    if sib_rows.size:
        Cs = pres.project(V.unpack(packed, n, sib_rows, None))
        posm = {r: i for i, r in enumerate(sib_rows)}
        for g in groups:
            ii = [posm[r] for r in g]
            for x in range(len(ii)):
                for y_ in range(x + 1, len(ii)):
                    diffs.append(Cs[ii[x]] - Cs[ii[y_]])
    diffs = np.array(diffs) if diffs else np.zeros((0, k))
    VD_sibs = diffs.T @ diffs / (2.0 * len(diffs)) if len(diffs) >= 20 else None
    # probands with both parents genotyped
    obs = (lookup[mo_g] >= 0) & (lookup[fa_g] >= 0)
    VD_obs = D_true[obs].T @ D_true[obs] / obs.sum() if obs.sum() >= 20 else None
    say('segregation sources: %d full-sib pairs (%d sibships), %d probands with both parents '
        'genotyped' % (len(diffs), len(groups), int(obs.sum())))
    say('\n## Segregation variance along PC1-3 (all probands), each source / the realized D\'D/n')
    say('%-4s %10s %8s %8s %8s %8s %8s %10s' % ('PC', 'emp', 'link', 'proxy', 'unl', 'sibs', 'obs',
                                               'Var(C)'))
    vemp = D_true.var(0)
    for j in range(min(3, k)):
        say('PC%-2d %10.3g %8.3f %8.3f %8.3f %8s %8s %10.3g' % (
            j + 1, vemp[j], lnk[:, j].mean() / vemp[j], prx[:, j].mean() / vemp[j], VD_unl[j, j] / vemp[j],
            '%.3f' % (VD_sibs[j, j] / vemp[j]) if VD_sibs is not None else 'NA',
            '%.3f' % (VD_obs[j, j] / vemp[j]) if VD_obs is not None else 'NA', pro[:, j].var()))
    flush()

    # ---- phenotypes (as pc_downstream) -----------------------------------------------------
    vc = truth.vcols
    X0 = Xg[:, vc].astype(np.float64)
    S0 = truth.S[R0][:, vc].astype(np.float64)
    Zo, Zp, M_snps = _standardized(X0, S0)
    Rt = [(Zo @ Zo.T).astype(np.float64) / M_snps, (Zp @ Zp.T).astype(np.float64) / (2 * M_snps)]
    Rt.append(((Zo @ Zp.T) + (Zp @ Zo.T)).astype(np.float64) / (2 * M_snps))
    anc = truth.anc[R0].astype(np.float64)
    at = (anc - anc.mean()) / anc.std()
    u = (Zo @ (Zo.T @ at.astype(np.float32) / n0)).astype(np.float64)
    ut = (u - u.mean()) / u.std()
    rng = np.random.default_rng(1_000_003 * a.seed + 17)
    Dd = a.draws
    Bo = rng.standard_normal((M_snps, Dd)).astype(np.float32) * np.float32(np.sqrt(THETA[0] / M_snps))
    Bp = rng.standard_normal((M_snps, Dd)).astype(np.float32) * np.float32(np.sqrt(THETA[1] / (2 * M_snps)))
    G = (Zo @ Bo + Zp @ Bp).astype(np.float64)
    E = rng.standard_normal((n0, Dd))
    phenos = ('P0', 'P1', 'P2', 'P3')
    Y = {ph: G + np.sqrt(PHENOS[ph][0]) * at[:, None] + np.sqrt(PHENOS[ph][1]) * ut[:, None]
         + np.sqrt(SIGMA_E - sum(PHENOS[ph])) * E for ph in phenos}
    del Zo, Zp, Bo, Bp
    ibd = inp.true_ibd().arrays()
    say('setup %.0f s' % (time.time() - t0))

    results = []
    for lab, key, opt in METHODS:
        if lab not in a.methods.split(','):
            continue
        t1 = time.time()
        if key is None:
            idx = np.arange(n0)
            Ph = par_true
            tau2 = np.zeros(n0)
            Sh = None
        else:
            kw = dict(chrom=inp.chrom, pos=inp.pos, cm=inp.cm, n_threads=a.threads)
            if opt.get('pc'):
                kw['mean'] = pcm
            if opt.get('ibd') == 'true':
                kw['ibd'] = ibd
            res = fi.impute((packed, n), fam, key, **kw)
            indr = np.asarray(res.individuals, dtype=np.int64)
            posr = np.full(n, -1, dtype=np.int64)
            posr[indr] = np.arange(indr.size)
            p0 = posr[R0]
            ps = np.asarray(res.par_sum)
            okr = p0 >= 0
            okr[okr] = np.isfinite(ps[p0[okr]][:, vc]).all(axis=1)
            idx0 = np.flatnonzero(okr)
            tg = np.asarray(res.target)[p0[idx0]]
            tp = np.asarray(res.theta_perp, dtype=np.float64)[tg]
            src = np.asarray(res.source).astype(str)[p0[idx0]]
            keep = fi.rdr_information(tp, src, a.min_tp)['keep']
            idx = idx0[keep]
            tau2 = np.asarray(res.tau2, dtype=np.float64)[tg][keep]
            Shat = ps[p0[idx]]
            Ph = parental_pcs(pres, Shat)
            Sh = Shat[:, vc].astype(np.float32)
            # per-SNP calibration: (T_hat - T)^2 / sigma^2 against tau2
            T_err = (Shat[:, vc] - truth.S[R0[idx]][:, vc]) / 2.0
            sv = 2 * truth.p[vc] * (1 - truth.p[vc])
            emp_t = np.nanmean(T_err ** 2 / sv[None, :], axis=1)
            del res, ps, Shat, T_err
            say('\n## %s: %d of %d probands at theta_perp >= %g; imputed in %.0f s'
                % (lab, idx.size, n0, a.min_tp, time.time() - t1))
            qs = np.nanquantile(tp[keep], [0, .25, .5, .75, 1])
            ql = np.clip(np.searchsorted(qs, tp[keep], side='right') - 1, 0, 3)
            say('per-SNP calibration, mean (T_hat - T)^2 / sigma^2 against mean reported tau2: '
                '%.4f / %.4f (ratio %.2f); by quartile of theta_perp: %s'
                % (emp_t.mean(), tau2.mean(), emp_t.mean() / tau2.mean(),
                   ' '.join('%.2f' % (emp_t[ql == q].mean() / tau2[ql == q].mean()) for q in range(4))))
        C = pro[idx]
        P = par_true[idx]
        D = C - P
        e = P - Ph
        Sig_bar = tau2.mean() * Q1
        ni = idx.size
        # diagnostics per PC
        cCe, cPe, cPD = _cov(C, e), _cov(Ph, e), _cov(Ph, D)
        say('%-4s %10s %10s %9s %9s %9s %9s %9s %9s' % ('PC', 'Var(D)', 'Var(e)', 'rep/emp', 'Cov(C,e)',
                                                       'Cov(Ph,e)', 'Cov(PhD)', 'PhD/rep', 'Var(Dh)'))
        for j in list(range(min(3, k))):
            vd = D[:, j].var()
            say('PC%-2d %10.3g %10.3g %9.3g %9.3f %9.3f %9.3f %9.3g %9.3f' % (
                j + 1, vd, e[:, j].var(), Sig_bar[j, j] / max(e[:, j].var(), 1e-300),
                cCe[j, j] / vd, cPe[j, j] / vd, cPD[j, j] / vd,
                cPD[j, j] / Sig_bar[j, j] if Sig_bar[j, j] > 0 else np.nan, (C - Ph)[:, j].var() / vd))
        rest = np.arange(3, k)
        if rest.size:
            say('PC4-%d (means of the ratios): Var(e)/rep %.2f, Cov(C,e)/Var(D) %.3f, Cov(PhD)/rep %s'
                % (k, np.mean([e[:, j].var() / Sig_bar[j, j] if Sig_bar[j, j] > 0 else np.nan for j in rest]),
                   np.mean([cCe[j, j] / D[:, j].var() for j in rest]),
                   '%.2f' % np.mean([cPD[j, j] / Sig_bar[j, j] for j in rest]) if Sig_bar[0, 0] > 0 else 'NA'))
        say('(ratios over Var(D) = the realized segregation variance; rep = the reported mean '
            'error variance; Cov(PhD) = Cov(P_hat, D), which the Mendelian correction takes to be rep)')
        VD = {'emp': D.T @ D / ni, 'link': np.diag(lnk[idx].mean(0)), 'proxy': np.diag(prx[idx].mean(0)),
              'unl': VD_unl, 'sibs': VD_sibs, 'obs': VD_obs}
        selfw = 2.0 * tau2.mean()
        say('mean self-weight 2 tau2 = %.3f; Cov(P_hat, D) / (2 tau2 Var(D)) PC1-3: %s'
            % (selfw, ' '.join('%.2f' % (cPD[j, j] / (selfw * D[:, j].var())) if selfw > 0 else 'NA'
                               for j in range(min(3, k)))))
        cors = corrections(Ph, C, P, Sig_bar, VD, PhD_emp=cPD, selfw=selfw)

        # ---- expected HE, as pc_downstream --------------------------------------------------
        if key is None:
            Ks = Rt
        else:
            Gm = grm.rdr(X0[idx].astype(np.float32), parental_sum=Sh, n_threads=a.threads)
            Ks = [Gm.columns(kk, np.arange(ni)).astype(np.float64) for kk in range(3)]
            del Gm
        Rt_i = [K[np.ix_(idx, idx)] for K in Rt] if key is not None else Rt
        at_i, ut_i = at[idx], ut[idx]
        Z = np.column_stack([Ph, C])
        Zc = Z - Z.mean(0)
        Szz = Zc.T @ Zc / ni
        variants = []
        for cname, (Wn, Sx) in cors.items():
            try:
                variants.append((cname, np.linalg.solve(Wn, Szz), Sx))   # beta_X = T beta_ols
            except np.linalg.LinAlgError:
                say('%s %s: W singular' % (lab, cname))
        _evaluate(results, lab, ni, Z, variants, Ks, Rt_i, at_i, ut_i, Y, idx, phenos, k)
        # ---- the within-family variant: b from exact within-family variation only ----------
        exact = tau2 <= 1e-12
        pr = par_of[R0[idx]]
        okp = (pr[:, 0] >= 0) & (pr[:, 1] >= 0) & ~exact
        keyp_i = np.where(okp, pr[:, 0].astype(np.int64) * (ind.n + 1) + pr[:, 1], -1)
        Dw = np.zeros_like(C)
        Dw[exact] = C[exact] - Ph[exact]
        uk, inv_, cnt = np.unique(keyp_i, return_inverse=True, return_counts=True)
        sib = (keyp_i >= 0) & (cnt[inv_] >= 2)
        n_pairs = int(sum(c_ * (c_ - 1) // 2 for u_, c_ in zip(uk, cnt) if u_ >= 0 and c_ >= 2))
        if sib.any():
            sums = np.zeros((uk.size, k))
            np.add.at(sums, inv_[sib], C[sib])
            Dw[sib] = C[sib] - sums[inv_[sib]] / cnt[inv_[sib]][:, None]
        lab_s = np.where(sib, inv_, -1)
        Vw, units = segregation_var_sibs(C, lab_s, np.where(exact[:, None], Ph, np.nan))
        say('within-family variant: %d probands with observed parents, %d sib pairs (%d probands in '
            'sibships without observed parents), %d probands with no exact within-family variation'
            % (int(exact.sum()), n_pairs, int(sib.sum()), int((~exact & ~sib).sum())))
        if Vw is not None and units >= 20:
            Zw = np.column_stack([Ph, Dw])
            R = np.block([[np.eye(k), -np.eye(k)], [np.zeros((k, k)), np.eye(k)]])
            Sp = Szz[k:, k:] - Vw
            Sxw = np.block([[Sp, Sp], [Sp, Szz[k:, k:]]])
            _evaluate(results, lab, ni, Zw, [('within', R, Sxw)], Ks, Rt_i, at_i, ut_i, Y, idx, phenos, k)
        for r_ in results:
            if r_['method'] == lab:
                r_.update(n_trios=int(exact.sum()), n_sib_pairs=n_pairs)
        del Ks
        say('%s: HE done (%.0f s)' % (lab, time.time() - t1))
        _table(results, lab, say)
        flush()
    import csv
    with open(os.path.join(a.out, 'pcerr_%s.csv' % tag), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k_ for r in results for k_ in r)))
        w.writeheader()
        for r in results:
            w.writerow(r)
    say('\n== done in %.0f s; peak RSS %.2f GB' % (time.time() - t0, V._status('VmHWM') / 2 ** 30))
    flush()


def _evaluate(results, lab, ni, Zfit, variants, Ks, Rt_i, at_i, ut_i, Y, idx, phenos, k):
    """Expected HE and HE draws for fits on the columns Zfit, each variant (name, G, Sx) mapping
    the OLS effects to the target ones (beta_X = G beta_ols) with Sx the moments of the parts.
    Per draw also the standard error of pc_direct from the fitted covariance (falconer.rdr's
    formula), for its calibration against the SD over draws."""
    from falconer.rdr import _quad_cov
    Q = _basis(ni, Zfit)
    he = HEEquations(Ks, Q)
    Eq0 = sum(THETA[cc] * he.tr_all(Rt_i[cc]) for cc in range(3) if THETA[cc] != 0) + SIGMA_E * he.M[:, -1]
    A_ = np.column_stack([np.ones(ni), Zfit])
    Lt0 = np.linalg.pinv(A_)[1:].T                          # beta_ols = Lt0' y
    SigL0 = sum(THETA[cc] * (Rt_i[cc] @ Lt0) for cc in range(3) if THETA[cc] != 0)
    KL0 = [Kk @ Lt0 for Kk in Ks]
    for cname, T, Sx in variants:
        Lt = Lt0 @ T.T
        Ms = part_matrices(Sx, k)
        LL = Lt.T @ Lt
        tK = [T @ (Lt0.T @ KL) @ T.T for KL in KL0] + [LL]
        trK = {k_: np.array([np.trace(M_ @ T_) for T_ in tK]) for k_, M_ in Ms.items()}
        LSL0 = T @ (Lt0.T @ SigL0) @ T.T
        for ph in phenos:
            s_, s2_ = PHENOS[ph]
            svv = np.sqrt(s_) * at_i + np.sqrt(s2_) * ut_i
            th = he.solve(Eq0 - (s_ + s2_) * he.M[:, -1] + he.q_rank1(svv))
            svL = svv @ Lt
            LSL = LSL0 + (SIGMA_E - s_ - s2_) * LL + np.outer(svL, svL)
            pv = {k_: float(np.trace(M_ @ LSL)) - float(trK[k_] @ th) for k_, M_ in Ms.items()}
            Yi = Y[ph][idx]
            TH = np.linalg.solve(he.M, he.q(Yi))
            Bh = Lt.T @ Yi
            pdd = np.einsum('kd,kl,ld->d', Bh, Ms['dir'], Bh) - trK['dir'] @ TH
            pnd = np.einsum('kd,kl,ld->d', Bh, Ms['nd'], Bh) - trK['nd'] @ TH
            ses = []
            for d in range(Yi.shape[1]):
                Cb = sum(TH[c_, d] * tK[c_] for c_ in range(len(tK)))
                ses.append(np.sqrt(max(_quad_cov(Ms['dir'], Ms['dir'], Bh[:, d], Cb), 0.0)))
            ses = np.array(ses)
            results.append(dict(method=lab, corr=cname, pheno=ph, n=ni,
                                pc_direct=pv['dir'], pc_var=pv['nd'], pc_total=pv['tot'],
                                direct=th[0] + pv['dir'], nondirect=th[1] + th[2] + pv['nd'],
                                d_mean=float(np.mean(TH[0] + pdd)), d_sd=float(np.std(TH[0] + pdd, ddof=1)),
                                nd_mean=float(np.mean(TH[1] + TH[2] + pnd)),
                                nd_sd=float(np.std(TH[1] + TH[2] + pnd, ddof=1)),
                                pcd_mean=float(np.mean(pdd)), pcd_sd=float(np.std(pdd, ddof=1)),
                                pcd_se_med=float(np.median(ses)), pcd_se_rms=float(np.sqrt(np.mean(ses ** 2)))))


def _table(results, lab, say):
    """Expected-HE biases (direct / non-direct against the truths) of one method."""
    say('expected HE bias, direct / non-direct (truth: direct 0.4 + s2, non-direct 0.1 + s), and '
        'pc_direct; [draws: mean direct bias (SD of pc_direct) se median/rms of pc_direct]')
    rows = [r for r in results if r['method'] == lab]
    for cname in dict.fromkeys(r['corr'] for r in rows):
        cells = []
        for ph in ('P0', 'P1', 'P2', 'P3'):
            r = [x for x in rows if x['corr'] == cname and x['pheno'] == ph]
            if not r:
                continue
            r = r[0]
            s_, s2_ = PHENOS[ph]
            cells.append('%s %+.3f / %+.3f pcd %.3f [%+.3f (%.3f) se %.3f/%.3f]' % (
                ph, r['direct'] - 0.4 - s2_, r['nondirect'] - 0.1 - s_, r['pc_direct'],
                r['d_mean'] - 0.4 - s2_, r['pcd_sd'], r['pcd_se_med'], r['pcd_se_rms']))
        say('  %-20s %s' % (cname, ' | '.join(cells)))


if __name__ == '__main__':
    main()
