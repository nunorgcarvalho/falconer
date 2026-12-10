#!/usr/bin/env python3
r"""Is the excess segregation along the weak PCs real, or an artifact of fitting the PCA on the
probands themselves?  (Follow-up to `pc_segregation.py`, section 3 of the parental-PC results.)

`pc_segregation.py` scores probands ($C$) and their true mid-parents ($P$) with the same weights,
but the PCA is fit on the unrelated subset of the genotyped sample, which contains some of the
probands (never their parents, being related to them).  Mendelian theory for $D = C - P$ given the
parents treats the transmission as random given the weights.  That fails when the weights were
fit on the proband: the fit picks directions along which the fit rows vary most, including their
own realized transmissions, so the proband's realized $D$ is selected toward the PC.  It holds
whenever the fit set holds neither the proband nor a descendant of it (the parents in the fit set
do not matter: theory conditions on them).

Reported, for the default fit set and for a held-out one (the same set less the probands and
their descendants), per PC and by group (proband in the fit set; proband out and no descendant
in; out with a descendant in):
  Var(D), the theory with linkage and unlinked on the true parents' haplotypes, emp/link,
  link/unl (about 1 for weights independent of the transmissions in this LD-poor simulation),
  corr(P, D) (0 under Mendel), and Cov(P, D)/Var(D), which breaks D-0085's identity
  Cov(C, P) = Var(C) - E[Var(D)];
and D-0085's two sources of E[Var(D)]: full-sib pairs (Var(C_1 - C_2) / 2) and the linked theory
on the probands' own phased haplotypes (two stand-in parents), against the realized Var(D).

    python fam_impute/bench/pc_seg_insample.py --pop bn05 --size medium --seed 1 --out DIR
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
from pc_segregation import _weights, seg_variance  # noqa: E402


def descendants_mask(ind_mother, ind_father, pid_rows, target_pids):
    """(len(pid_rows),) True where the individual (population id) descends from any target."""
    tgt = np.zeros(ind_mother.size, dtype=bool)
    tgt[target_pids] = True
    out = np.zeros(pid_rows.size, dtype=bool)
    cur = np.stack([ind_mother[pid_rows], ind_father[pid_rows]], axis=1)
    while (cur >= 0).any():
        ok = cur >= 0
        hit = np.zeros_like(ok)
        hit[ok] = tgt[cur[ok]]
        out |= hit.any(axis=1)
        nxt = np.full((cur.shape[0], cur.shape[1] * 2), -1, dtype=np.int64)
        safe = np.maximum(cur, 0)
        nxt[:, 0::2] = np.where(ok, ind_mother[safe], -1)
        nxt[:, 1::2] = np.where(ok, ind_father[safe], -1)
        # dedupe per row is not needed for correctness; cap the width by the pedigree depth
        cur = nxt
    return out


def tainted_rows(F, row_pid, imo, ifa, lookup):
    """(n,) True for the rows in the fit set F or with a descendant in it: for those the PC
    weights are not independent of their own transmissions from their parents."""
    hit = np.zeros(imo.size, dtype=bool)
    cur = row_pid[F]
    hit[cur] = True
    while cur.size:
        par = np.concatenate([imo[cur], ifa[cur]])
        par = np.unique(par[par >= 0])
        par = par[~hit[par]]
        hit[par] = True
        cur = par
    return hit[row_pid]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pop', required=True)
    ap.add_argument('--size', default='medium')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n-pcs', type=int, default=10)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    tag = '%s_%s_s%d' % (a.pop, a.size, a.seed)
    lines = []

    def say(*x):
        s = ' '.join(str(v) for v in x)
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    V._falconer()
    from falconer import pca as _pca
    from falconer.fam_impute import MeanModel
    from falconer.rdr import parental_pcs
    sim = V.simulate(a.pop, a.size, a.seed)
    print(V.write_profiles(sim, os.path.join(a.out, 'pcseg_insample_profiles_%s.json' % tag)), flush=True)
    inp = sim['inp']
    packed, n = inp.geno
    fam = inp.fam
    truth = V.Truth(sim, packed, n, fam, a.size)
    pcm = MeanModel.pc((packed, n), np.arange(packed.shape[0]), fam, n_threads=a.threads,
                       max_pcs=10)
    F0 = np.asarray(pcm.fit_rows, dtype=np.int64)
    R0 = truth.rdr_rows
    k = a.n_pcs
    c = sim['cohort']
    lookup = c._lookup()
    row_pid = np.asarray(c.idx, dtype=np.int64)
    assert (lookup[row_pid] == np.arange(row_pid.size)).all()
    ind = c.pop.individuals
    imo, ifa = np.asarray(ind.mother, dtype=np.int64), np.asarray(ind.father, dtype=np.int64)
    kept, mo, fa = c.with_parents()
    pos = lookup[kept.idx]
    mo_of = np.full(n, -1, dtype=np.int64)
    fa_of = np.full(n, -1, dtype=np.int64)
    mo_of[pos], fa_of[pos] = np.asarray(mo), np.asarray(fa)
    assert (mo_of[R0] >= 0).all() and (fa_of[R0] >= 0).all()

    # who is in the default fit set, and who descends from a proband
    in_fit = np.zeros(n, dtype=bool)
    in_fit[F0] = True
    desc_of_pro = descendants_mask(imo, ifa, row_pid, row_pid[R0])     # (n,) rows
    # probands with a descendant in the fit set
    fit_desc = F0[desc_of_pro[F0]]
    anc_hit = np.zeros(imo.size, dtype=bool)
    cur = row_pid[fit_desc]
    while cur.size:
        par = np.concatenate([imo[cur], ifa[cur]])
        par = np.unique(par[par >= 0])
        par = par[~anc_hit[par]]
        anc_hit[par] = True
        cur = par
    pro_desc_in = anc_hit[row_pid[R0]]
    pro_in = in_fit[R0]
    par_in = np.zeros(R0.size, dtype=bool)
    for who in (mo_of, fa_of):
        r = lookup[who[R0]]
        par_in |= (r >= 0) & in_fit[np.maximum(r, 0)]
    F1 = F0[~np.isin(F0, R0) & ~desc_of_pro[F0]]
    allr = np.arange(n)
    F2 = allr[~np.isin(allr, R0) & ~desc_of_pro]
    rng = np.random.default_rng(a.seed + 77)
    F3 = np.sort(rng.choice(F0, F1.size, replace=False)) if F1.size else F1
    say('== %s: %d genotyped, %d probands, %d SNPs; default fit set %d rows (%d probands, %.1f%% '
        'of probands; %d descendants of probands); held-out fit set %d rows; %.0f s'
        % (tag, n, R0.size, packed.shape[0], F0.size, pro_in.sum(), 100 * pro_in.mean(),
           desc_of_pro[F0].sum(), F1.size, time.time() - t0))
    say('probands: in fit %d; out, a descendant in fit %d; out, none in fit %d; with a parent in '
        'the fit set %d' % (pro_in.sum(), (~pro_in & pro_desc_in).sum(),
                            (~pro_in & ~pro_desc_in).sum(), par_in.sum()))

    # true parents' haplotypes and the probands' own (for the stand-in fallback)
    store = c.pop.genome
    chrom = np.asarray(inp.chrom)
    morgan = np.asarray(inp.cm, dtype=np.float64) / 100.0
    Hm = store.haplotypes(mo_of[R0], inp.sites)
    Hf = store.haplotypes(fa_of[R0], inp.sites)
    Hs = store.haplotypes(row_pid[R0], inp.sites)
    Spar = truth.S[R0].astype(np.float64)
    Xpro = V.unpack(packed, n, R0, None)

    # full sibs among the genotyped rows with known parents (any generation)
    has = (mo_of >= 0) & (fa_of >= 0)
    rows_h = np.flatnonzero(has)
    key = mo_of[rows_h] * (imo.size + 1) + fa_of[rows_h]
    order = np.argsort(key, kind='stable')
    ks = key[order]
    pairs = []
    lo = 0
    while lo < ks.size:
        hi = lo
        while hi + 1 < ks.size and ks[hi + 1] == ks[lo]:
            hi += 1
        if hi > lo:
            members = rows_h[order[lo:hi + 1]]
            for i in range(len(members) - 1):           # consecutive pairs: disjoint enough
                pairs.append((members[i], members[i + 1]))
        lo = hi + 1
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    sib_rows = np.unique(pairs)
    Xsib = V.unpack(packed, n, sib_rows, None) if sib_rows.size else None
    Ssib = truth.S[sib_rows].astype(np.float64) if sib_rows.size else None
    say('full-sib pairs (consecutive within sibships, genotyped rows with known parents): %d; '
        'pairs with one sib in the default fit set: %d' % (pairs.shape[0],
                                                           in_fit[pairs].any(axis=1).sum()))

    groups = (('all', np.ones(R0.size, dtype=bool)),
              ('pro in fit', pro_in),
              ('out, desc in', ~pro_in & pro_desc_in),
              ('out, none in', ~pro_in & ~pro_desc_in))

    fits = (('default (unrelated rows)', F0),
            ('default, the fit rows\' scores scaled by (1 - K_ii / value_k), the leave-one-out '
             'approximation', F0),
            ('held out: the default set less the probands and their descendants', F1),
            ('size control: a random subset of the default set, as large as the held-out one', F3),
            ('held out, related allowed: every genotyped row but the probands and their '
             'descendants', F2))
    say('fit sets: default %d, held out %d, size control %d (%d probands in it), held out with '
        'relatives %d' % (F0.size, F1.size, F3.size, np.isin(F3, R0).sum(), F2.size))
    def kii(X, pres):
        """(q,) diagonal of K = Z Z' / m for rows X (dense dosages), the fit's standardization."""
        p = np.asarray(pres.freq, dtype=np.float64)
        poly = (np.asarray(pres.n_obs) > 0) & (p > 0) & (p < 1)
        mu = np.where(poly, 2.0 * p, 0.0)
        inv = np.where(poly, 1.0 / np.sqrt(2.0 * np.where(poly, p * (1.0 - p), 1.0)), 0.0)
        out = np.zeros(X.shape[0])
        for lo_ in range(0, X.shape[1], 4096):
            Zb = (np.asarray(X[:, lo_:lo_ + 4096], dtype=np.float64) - mu[lo_:lo_ + 4096]) \
                * inv[lo_:lo_ + 4096]
            out += (Zb ** 2).sum(1)
        return out / pres.n_sites

    pres_cache = {}
    for fit_name, F in fits:
        loo = fit_name.startswith('default, the fit rows')
        if F.size < 2 * k + 50:
            say('\n#### fit: %s: %d rows, too few; skipped' % (fit_name, F.size))
            continue
        t1 = time.time()
        key_ = F.tobytes()
        if key_ not in pres_cache:
            pres_cache.clear()
            pres_cache[key_] = _pca.pca((packed, n), k=k, individuals=F, seed=0,
                                        n_threads=a.threads)
        pres = pres_cache[key_]
        W = _weights(pres)
        C = pres.project(Xpro)
        fit_mask = np.zeros(n, dtype=bool)
        fit_mask[F] = True
        if loo:
            vals_ = np.asarray(pres.values, dtype=np.float64)
            inr = fit_mask[R0]
            C[inr] *= 1.0 - kii(Xpro[inr], pres)[:, None] / vals_[None, :]
        P = parental_pcs(pres, Spar)
        D = C - P
        unl = np.zeros((R0.size, k))
        lnk = np.zeros((R0.size, k))
        self_lnk = np.zeros((R0.size, k))
        self_unl = np.zeros((R0.size, k))
        for lo_ in range(0, R0.size, 1000):
            sl = slice(lo_, lo_ + 1000)
            for H in (Hm, Hf):
                u_, l_ = seg_variance(H[sl], W, chrom, morgan)
                unl[sl] += u_
                lnk[sl] += l_
            u_, l_ = seg_variance(Hs[sl], W, chrom, morgan)
            self_unl[sl] += 2 * u_
            self_lnk[sl] += 2 * l_
        vals = np.asarray(pres.values, dtype=np.float64)
        nf, mf = F.size, pres.n_sites
        say('\n#### fit: %s, %d rows, %d SNPs, %.0f s' % (fit_name, nf, mf, time.time() - t1))
        say('eigenvalues: %s' % ' '.join('%.4g' % v for v in vals))
        say('Marchenko-Pastur edge for the fit (eigenvalues of Z Z\'/m, mean 1 per row): about '
            '%.4g x (mean eigenvalue)' % ((1 + np.sqrt(nf / mf)) ** 2))
        for gname, g in groups:
            if g.sum() < 30:
                say('\n## %s: %d probands (too few)' % (gname, g.sum()))
                continue
            say('\n## %s: %d probands' % (gname, g.sum()))
            say('%-4s %9s %9s %9s %9s %9s %8s %8s %7s %8s' % (
                'PC', 'Var(C)', 'Var(P)', 'Var(D)', 'th_unl', 'th_link', 'emp/lnk', 'lnk/unl',
                'cPD', 'CovPD/VD'))
            for j in range(k):
                d, p_, c_ = D[g, j], P[g, j], C[g, j]
                say('PC%-2d %9.3g %9.3g %9.3g %9.3g %9.3g %8.3f %8.3f %7.3f %8.3f' % (
                    j + 1, c_.var(), p_.var(), d.var(), unl[g, j].mean(), lnk[g, j].mean(),
                    d.var() / lnk[g, j].mean(), lnk[g, j].mean() / unl[g, j].mean(),
                    np.corrcoef(p_, d)[0, 1], np.cov(p_, d)[0, 1] / d.var()))
        # D-0085's sources, all probands
        say('\n## D-0085 sources of E[Var(D)] against the realized Var(D) (all probands)')
        if pairs.shape[0]:
            Cs = pres.project(Xsib)
            if loo:
                ins = fit_mask[sib_rows]
                Cs[ins] *= 1.0 - kii(Xsib[ins], pres)[:, None] / vals_[None, :]
            Ps = parental_pcs(pres, Ssib)
            ix = np.searchsorted(sib_rows, pairs)
            dif = Cs[ix[:, 0]] - Cs[ix[:, 1]]
            sibV = (dif ** 2).mean(0) / 2.0
            Ds = Cs - Ps
            sibD = Ds.var(0)
            pin = in_fit[pairs].any(axis=1)
            sib_out = (dif[~pin] ** 2).mean(0) / 2.0 if (~pin).sum() > 30 else np.full(k, np.nan)
        else:
            sibV = sibD = sib_out = np.full(k, np.nan)
        taint = tainted_rows(F, row_pid, imo, ifa, lookup)
        if pairs.shape[0]:
            cl = ~taint[pairs].any(axis=1)
            sib_out = (dif[cl] ** 2).mean(0) / 2.0 if cl.sum() > 30 else np.full(k, np.nan)
            clr = np.isin(sib_rows, pairs[cl])
            sibD = Ds[clr].var(0) if clr.sum() > 30 else np.full(k, np.nan)
            say('sib pairs with neither sib in this fit set nor a descendant in it: %d of %d'
                % (cl.sum(), cl.size))
        pc_clean = ~taint[R0]
        say('probands neither in this fit set nor with a descendant in it: %d; their Var(D) / '
            'th_link: %s' % (pc_clean.sum(), ' '.join(
                '%.3f' % (D[pc_clean, j].var() / lnk[pc_clean, j].mean()) for j in range(k))))
        say('%-4s %9s %9s %9s %9s %9s %9s %9s' % ('PC', 'Var(D)', 'th_link', 'sibs', 'sibs_out',
                                                  'Var(Dsib)', 'self_lnk', 'self_unl'))
        for j in range(k):
            say('PC%-2d %9.3g %9.3g %9.3g %9.3g %9.3g %9.3g %9.3g' % (
                j + 1, D[:, j].var(), lnk[:, j].mean(), sibV[j], sib_out[j], sibD[j],
                self_lnk[:, j].mean(), self_unl[:, j].mean()))
        say('(sibs = mean (C1 - C2)^2 / 2 over the pairs; sibs_out = the same over the pairs with '
            'neither sib in this fit set nor with a descendant in it; Var(Dsib) = realized '
            'Var(C - P) over the sibs of those pairs; '
            'self_lnk / self_unl = the linked / unlinked theory on the probands\' own phased '
            'haplotypes as two stand-in parents, the D-0085 fallback)')
        # D-0085's identity Cov(C, P) = Var(C) - E[Var(D)], with the linked theory as E[Var(D)]
        say('\n## D-0085 identity error: (Var(C) - th_link - Cov(C, P)) / Var(D), all probands')
        say(' '.join('PC%d %.3f' % (j + 1, (C[:, j].var() - lnk[:, j].mean()
                                            - np.cov(C[:, j], P[:, j])[0, 1]) / D[:, j].var())
                     for j in range(k)))
        # the 'both' fit with true parents: does an environment of ancestry reach the probands'
        # PC effects?  env = ancestry scaled to variance 0.05, no noise, OLS on [1, P, C]
        anc = sim['anc']
        if anc is not None:
            env = np.asarray(anc, dtype=np.float64)[R0]
            env = (env - env.mean()) / env.std() * np.sqrt(0.05)
            for lab_, cols in (('PC1', [0]), ('PC1-%d' % k, list(range(k)))):
                Xd = np.column_stack([np.ones(R0.size), P[:, cols], C[:, cols]])
                coef = np.linalg.lstsq(Xd, env, rcond=None)[0]
                g = coef[1 + len(cols):]
                Sc = np.atleast_2d(np.cov(C[:, cols], rowvar=False))
                say('both fit, true parents, env of ancestry (variance 0.05) on %s: pc_direct '
                    'analogue gamma\'S_CC gamma = %.4g' % (lab_, float(g @ Sc @ g)))
    say('\n== done in %.0f s' % (time.time() - t0))
    with open(os.path.join(a.out, 'pcseg_insample_%s.txt' % tag), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
