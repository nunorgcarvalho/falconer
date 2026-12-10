#!/usr/bin/env python3
r"""How much does each PC vary within families?  Mendelian theory against the data, for the
parental-PC analysis of falconer.rdr (`direct_pcs`, the deviation parts `pc_seg_*`).

A proband's PC score is linear in its genotype, $C = \sum_j w_j (x_j - 2p_j)$ with
$w_j = v_j / (\sigma_j \sqrt{m})$ (the PCA's loadings $v$, the fit's frequencies $p_j$,
$\sigma_j = \sqrt{2p_j(1-p_j)}$, $m$ the polymorphic SNPs; `falconer.pca.PCAResult.project`).
The mid-parent score $P$ is the same with $x_j$ replaced by the parental sum / 2.  So
$D = C - P = \sum_{\rm parents}\sum_j w_j (t_j - g_j / 2)$, with $t_j$ the allele the parent
transmits and $g_j$ its genotype: the segregation term, mean zero given the parents.  For a
parent with haplotypes $h^{(1)}, h^{(2)}$ and $u_j = w_j (h^{(1)}_j - h^{(2)}_j)$ (nonzero only
where it is heterozygous), the transmitted haplotype switches between the two at crossovers, so
$$\mathrm{Var}(D \mid \text{parents}) = \tfrac14 \sum_{\rm parents} \sum_{j,k} u_j u_k
(1 - 2r_{jk}),$$
with $1 - 2r_{jk} = e^{-2|g_j - g_k|}$ (Haldane; map positions $g$ in Morgans) on one chromosome
and 0 across chromosomes.  Unlinked, the sum keeps only $j = k$:
$\tfrac14\sum_{\rm parents}\sum_j w_j^2\,\mathrm{het}_j$.  Linkage matters when the parents'
alleles along a PC are in phase over long stretches (admixture tracts): then the theory with
linkage is the one to compare.  The quadratic form along a chromosome is computed by the
recursion $S_k = u_k + e^{-2(g_k - g_{k-1})}S_{k-1}$, $u'Ku = 2\sum_k u_kS_k - \sum_k u_k^2$.

Reported per PC (true parents): Var(C), Var(P), the empirical Var(D), the theory unlinked and
with linkage (means over probands), the within-family share Var(D)/Var(C), Cov(P, D), and the
identifiability that follows.  With $n$ probands and residual variance $\sigma^2$, the
within-family effect $b$ of one PC has $\mathrm{Var}(\hat b) \approx \sigma^2 / (n\,\mathrm{Var}(D))$,
so at $b = 0$ the full-scaling part $b^2\mathrm{Var}(C)$ has standard error
$\sqrt2\,\sigma^2 / (n \cdot \text{share})$ and the within-family part $b^2\mathrm{Var}(D)$
$\sqrt2\,\sigma^2 / n$, whatever the share; for a direct variance $V$ along the PC, the
full-scaling part's standard error is about $2\sigma\sqrt{V / (n\cdot\text{share})}$.

With imputed parents (per method), $\hat D = C - \hat P = D + (P - \hat P)$: the imputation
error along each PC is added to the segregation term.  Reported: Var of the error, its
correlation with ancestry and with $P$ (the shrinkage of a pooled mean follows ancestry), the
correlation of $\hat D$ with ancestry (0 for true parents: what would carry an environment of
ancestry into the within-family part), and the same by quartile of $\theta^\perp$ and of the
information profile's mean weight.

    python fam_impute/bench/pc_segregation.py --pop mig05 --size medium --seed 1 --out DIR
"""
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


def _weights(pres):
    """(m, k) w_j = v_j / (sigma_j sqrt(m)) of `PCAResult.project`, 0 where monomorphic."""
    p = np.asarray(pres.freq, dtype=np.float64)
    poly = (np.asarray(pres.n_obs) > 0) & (p > 0) & (p < 1)
    inv = np.where(poly, 1.0 / np.sqrt(2.0 * np.where(poly, p * (1.0 - p), 1.0)), 0.0)
    return np.asarray(pres.loadings, dtype=np.float64) / np.sqrt(pres.n_sites) * inv[:, None]


def seg_variance(H, W, chrom, morgan):
    """(n, k) Var(D | parent) of each parent's transmission along each PC: unlinked and with
    linkage.  H (n, 2, m) haplotypes, W (m, k) weights, chrom (m,), morgan (m,) positions."""
    d = H[:, 0, :].astype(np.int8) - H[:, 1, :].astype(np.int8)          # (n, m): +-1 if het
    n, k = d.shape[0], W.shape[1]
    unl = (d != 0).astype(np.float64) @ (W ** 2) / 4.0
    lnk = np.zeros((n, k))
    for c in np.unique(chrom):
        js = np.flatnonzero(chrom == c)
        js = js[np.argsort(morgan[js], kind='stable')]
        S = np.zeros((n, k))
        acc = np.zeros((n, k))
        prev = None
        for j in js:
            u = d[:, j:j + 1] * W[j][None, :]
            if prev is None:
                S = u.copy()
            else:
                S = u + np.exp(-2.0 * (morgan[j] - morgan[prev])) * S
            acc += 2.0 * u * S - u * u
            prev = j
        lnk += acc / 4.0
    return unl, lnk


def _quartile_rows(x, q=4):
    edges = np.nanquantile(x, np.linspace(0, 1, q + 1))
    lab = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, q - 1)
    return lab, edges


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pop', required=True)
    ap.add_argument('--size', default='medium')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n-chrom', type=int, default=None)
    ap.add_argument('--n-pcs', type=int, default=10)
    ap.add_argument('--methods', default='best,best_pc,glaive[pc]')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--sigma2', type=float, default=1.0,
                    help='residual variance for the identifiability figures (phenotype var 1)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    tag = '%s_%s_s%d' % (a.pop, a.size, a.seed) + ('_c%d' % a.n_chrom if a.n_chrom else '')
    out_path = os.path.join(a.out, 'pcseg_%s.txt' % tag)
    lines = []

    def say(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    if a.n_chrom:
        V.SIZES[a.size] = dict(V.SIZES[a.size], n_chrom=a.n_chrom)
    fi = V._falconer()
    from falconer import pca as _pca
    from falconer.fam_impute import MeanModel
    from falconer.rdr import parental_pcs
    from pc_downstream import METHODS
    sim = V.simulate(a.pop, a.size, a.seed)
    print(V.write_profiles(sim, os.path.join(a.out, 'pcseg_profiles_%s.json' % tag)), flush=True)
    inp = sim['inp']
    packed, n = inp.geno
    fam = inp.fam
    truth = V.Truth(sim, packed, n, fam, a.size)
    pcm = MeanModel.pc((packed, n), np.arange(packed.shape[0]), fam, n_threads=a.threads, max_pcs=10)
    k = a.n_pcs
    pres = _pca.pca((packed, n), k=k, individuals=pcm.fit_rows, seed=0, n_threads=a.threads)
    R0 = truth.rdr_rows
    pro = pres.project(V.unpack(packed, n, R0, None))
    par = parental_pcs(pres, truth.S[R0])
    anc = np.asarray(truth.anc, dtype=np.float64)[R0]
    say('== %s: %d probands, %d SNPs (%d polymorphic in the PCA fit), %d PCs; %.0f s'
        % (tag, R0.size, packed.shape[0], pres.n_sites, k, time.time() - t0))

    # the true parents' haplotypes
    c = sim['cohort']
    kept, mo, fa = c.with_parents()
    pos = c._lookup()[kept.idx]
    mo_of = np.full(n, -1, dtype=np.int64)
    fa_of = np.full(n, -1, dtype=np.int64)
    mo_of[pos], fa_of[pos] = np.asarray(mo), np.asarray(fa)
    assert (mo_of[R0] >= 0).all() and (fa_of[R0] >= 0).all()
    store = c.pop.genome
    W = _weights(pres)
    chrom = np.asarray(inp.chrom)
    morgan = np.asarray(inp.cm, dtype=np.float64) / 100.0
    unl = np.zeros((R0.size, k))
    lnk = np.zeros((R0.size, k))
    for lo in range(0, R0.size, 1000):
        rows = R0[lo:lo + 1000]
        for who in (mo_of, fa_of):
            H = store.haplotypes(who[rows], inp.sites)
            u_, l_ = seg_variance(H, W, chrom, morgan)
            unl[lo:lo + 1000] += u_
            lnk[lo:lo + 1000] += l_
    say('theory computed in %.0f s' % (time.time() - t0))
    D = pro - par
    vC, vP, vD = pro.var(0), par.var(0), D.var(0)
    n_ = R0.size
    say('\n## Segregation along each PC, true parents (variances on the PC score scale)')
    say('%-4s %9s %9s %9s %9s %9s %9s %8s %8s %7s %9s %9s %9s' % (
        'PC', 'Var(C)', 'Var(P)', 'Var(D)', 'th_unl', 'th_link', 'emp/link', 'share', 'shr_th',
        'cPD', 'corrDanc', 'SE0_full', 'SE0_seg'))
    for j in range(k):
        share = vD[j] / vC[j]
        se_full = np.sqrt(2) * a.sigma2 / (n_ * share)
        se_seg = np.sqrt(2) * a.sigma2 / n_
        say('PC%-2d %9.3g %9.3g %9.3g %9.3g %9.3g %9.3f %8.4f %8.4f %7.3f %9.3f %9.3g %9.3g' % (
            j + 1, vC[j], vP[j], vD[j], unl[:, j].mean(), lnk[:, j].mean(),
            vD[j] / lnk[:, j].mean(), share, lnk[:, j].mean() / vC[j],
            np.corrcoef(par[:, j], D[:, j])[0, 1], np.corrcoef(D[:, j], anc)[0, 1], se_full, se_seg))
    say('(share = Var(D)/Var(C), shr_th = theory with linkage / Var(C); cPD = corr(P, D); '
        'corrDanc = corr(D, ancestry); SE0_full / SE0_seg: the standard error at b = 0 of '
        'b^2 Var(C) and b^2 Var(D) for one PC, sigma^2 = %g, n = %d)' % (a.sigma2, n_))
    # per-proband calibration: D^2 against the theory (with linkage), PC1
    for j in range(min(2, k)):
        th = lnk[:, j]
        lab, edges = _quartile_rows(th)
        say('PC%d: mean D^2 / mean theory by quartile of the theory: %s' % (
            j + 1, ' '.join('%.3f' % (np.mean(D[lab == q, j] ** 2) / np.mean(th[lab == q]))
                            for q in range(4))))
    # the identifiable direct variance along PC1 at this n
    s1 = vD[0] / vC[0]
    for V_ in (0.01, 0.05):
        say('PC1: direct variance %.2f along it: SE of the full-scaling part about %.3g '
            '(share %.4g, n %d)' % (V_, 2 * np.sqrt(a.sigma2) * np.sqrt(V_ / (n_ * s1)), s1, n_))

    # imputed parents
    ibd = inp.true_ibd().arrays()
    for lab_, key, opt in METHODS:
        if lab_ not in a.methods.split(',') or key is None:
            continue
        t1 = time.time()
        kw = dict(chrom=inp.chrom, pos=inp.pos, cm=inp.cm, n_threads=a.threads)
        if opt.get('pc'):
            kw['mean'] = pcm
        if opt.get('ibd') == 'true':
            kw['ibd'] = ibd
        res = fi.impute((packed, n), fam, key, **kw)
        ind = np.asarray(res.individuals, dtype=np.int64)
        posr = np.full(n, -1, dtype=np.int64)
        posr[ind] = np.arange(ind.size)
        p0 = posr[R0]
        ps = np.asarray(res.par_sum)
        ok = p0 >= 0
        ok[ok] = np.isfinite(ps[p0[ok]][:, truth.vcols]).all(axis=1)
        idx = np.flatnonzero(ok)
        fr = res.frame()
        tp = np.asarray(fr['theta_perp'], dtype=np.float64)[p0[idx]]
        mw = (np.asarray(fr['mean_weight'], dtype=np.float64)[p0[idx]]
              if 'mean_weight' in fr.columns else np.full(idx.size, np.nan))
        ph = parental_pcs(pres, ps[p0[idx]])
        err = ph - par[idx]
        Dh = pro[idx] - ph
        say('\n## %s: %d of %d probands imputed (%.0f s); theta_perp median %.3f; mean weight '
            'median %.3f' % (lab_, idx.size, R0.size, time.time() - t1, np.nanmedian(tp),
                             np.nanmedian(mw)))
        say('%-4s %9s %9s %9s %9s %8s %8s %9s %9s' % ('PC', 'Var(D)', 'Var(Dh)', 'Var(err)',
                                                    'th_link', 'corrEA', 'corrEP', 'slopeEP',
                                                    'corrDhA'))
        for j in range(min(3, k)):
            e = err[:, j]
            say('PC%-2d %9.3g %9.3g %9.3g %9.3g %8.3f %8.3f %9.3f %9.3f' % (
                j + 1, D[idx, j].var(), Dh[:, j].var(), e.var(), lnk[idx, j].mean(),
                np.corrcoef(e, anc[idx])[0, 1], np.corrcoef(e, par[idx, j])[0, 1],
                np.cov(e, par[idx, j])[0, 1] / par[idx, j].var(),
                np.corrcoef(Dh[:, j], anc[idx])[0, 1]))
        say('(err = imputed - true mid-parent PC; corrEA / corrEP: its correlation with ancestry / '
            'the true P; slopeEP: its regression on P (-1 = shrunk to the mean); corrDhA: '
            'corr(C - P_hat, ancestry), 0 for true parents)')
        for nm, x in (('theta_perp', tp), ('mean_weight', mw)):
            if not np.isfinite(x).any():
                continue
            ql, edges = _quartile_rows(x)
            say('PC1 by quartile of %s (edges %s): Var(err)/Var(D) %s; corr(C - P_hat, '
                'ancestry) %s' % (nm, ' '.join('%.3g' % v_ for v_ in edges),
                                  ' '.join('%.2f' % (err[ql == q, 0].var() / D[idx][ql == q, 0].var())
                                           for q in range(4)),
                                  ' '.join('%.3f' % np.corrcoef(Dh[ql == q, 0], anc[idx][ql == q])[0, 1]
                                           for q in range(4))))
        del res, ps
    say('\n== done in %.0f s' % (time.time() - t0))
    with open(out_path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
