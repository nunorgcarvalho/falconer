#!/usr/bin/env python3
"""falconer.fgwas: every design against an explicit dense GLS fit, REML of the sibship model
against a dense REML, the agreements with falconer.gwas, Guan et al. 2025's closed-form gains of
the unified estimator (Supplementary Note 2.1), the NT / robust meta-analysis, and the gap in
snipar's robust estimator (Supplementary Note 2.4 vs snipar.slmm.robust_est).

    python3 tests/api/test_fgwas_api.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import fgwas, gwas  # noqa: E402


def close(a, b, what, rtol=1e-8, atol=1e-10):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        raise AssertionError('%s: shapes or NaN patterns differ' % what)
    ok = ~np.isnan(a)
    if not np.allclose(a[ok], b[ok], rtol=rtol, atol=atol):
        raise AssertionError('%s: max abs diff %.3g' % (what, np.max(np.abs(a[ok] - b[ok]))))


def families(seed=3, nf=60, m=12, f_lo=0.1, f_hi=0.5):
    """Couples with 1-3 children: the children's genotypes, both parents', sibship labels,
    covariates and a phenotype with a sibship effect."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(f_lo, f_hi, m)
    size = rng.integers(1, 4, nf)
    gp = rng.binomial(2, f, (nf, m))
    gm = rng.binomial(2, f, (nf, m))
    fam = np.repeat(np.arange(nf), size)
    G = (rng.binomial(1, gp[fam] / 2.0) + rng.binomial(1, gm[fam] / 2.0)).astype(np.float64)
    n = G.shape[0]
    C = np.column_stack([rng.standard_normal(n), rng.integers(0, 2, n)])
    y = 0.3 * G[:, 0] + 0.2 * gm[fam, 0] + C @ [0.5, -0.4] + \
        0.8 * rng.standard_normal(nf)[fam] + rng.standard_normal(n)
    return dict(G=G, gp=gp[fam].astype(float), gm=gm[fam].astype(float), fam=fam, C=C, y=y,
                f=f, rng=rng)


def dense_gls(Z, y, C, fam, s2s, s2e):
    """Coefficients of Z (n, k) and their covariance by explicit GLS with intercept + C."""
    n = y.size
    V = s2e * np.eye(n) + s2s * (fam[:, None] == fam[None, :])
    Vi = np.linalg.inv(V)
    A = np.column_stack([Z, np.ones(n), C])
    I = A.T @ Vi @ A
    b = np.linalg.solve(I, A.T @ Vi @ y)
    k = Z.shape[1]
    return b[:k], np.linalg.inv(I)[:k, :k]


def test_designs_match_dense_gls():
    d = families()
    G, y, C, fam = d['G'], d['y'], d['C'], d['fam']
    s2s, s2e = 0.6, 1.1
    f_imp = np.nanmean(G, axis=0) / 2.0
    # a third of the children lose their parents (unified fills g/2 + f), the father is
    # 'imputed' (a noisy value) for another third
    n = G.shape[0]
    who = d['rng'].integers(0, 3, n)
    mo, fa = d['gm'].copy(), d['gp'].copy()
    mo[who == 0] = np.nan
    fa[who == 0] = np.nan
    fa[who == 1] += 0.3
    status = np.zeros((n, 2), dtype=np.int8)
    status[who == 0] = -1
    status[who == 1, 1] = 1
    for design in ('population', 'sib_difference', 'trio', 'young', 'unified'):
        for parsum in ((True, False) if design in ('trio', 'young', 'unified') else (True,)):
            r = fgwas.fit(G, y, C, design=design, mother=mo, father=fa, parent_status=status,
                          family=fam, varcomp=(s2s, s2e), parsum=parsum, freq=f_imp,
                          block_snps=5)
            if design == 'population':
                use = np.ones(n, bool)
            elif design == 'sib_difference':
                use = np.bincount(fam)[fam] >= 2
            elif design == 'trio':
                use = who == 2
            elif design == 'young':
                use = who > 0
            else:
                use = np.ones(n, bool)
            assert r.n == use.sum(), (design, r.n, use.sum())
            for j in range(G.shape[1]):
                g = G[use, j]
                if design == 'population':
                    Z = g[:, None]
                elif design == 'sib_difference':
                    gbar = np.bincount(fam, G[:, j]) / np.bincount(fam)
                    Z = np.column_stack([g, gbar[fam[use]]])
                else:
                    P = np.where(np.isfinite(fa[use, j]), fa[use, j], g / 2 + f_imp[j])
                    M = np.where(np.isfinite(mo[use, j]), mo[use, j], g / 2 + f_imp[j])
                    Z = np.column_stack([g, P + M] if parsum else [g, P, M])
                b, V = dense_gls(Z, y[use], C[use], fam[use], s2s, s2e)
                close(r.coef[j], b, '%s/%s coef SNP %d' % (design, parsum, j))
                close(r.cov[j], V, '%s/%s cov SNP %d' % (design, parsum, j))
            if design in ('trio', 'young', 'unified'):
                a = np.array([1, 1.0]) if parsum else np.array([1, 0.5, 0.5])
                close(r.beta_population, r.coef @ a, 'population effect')


def test_reml_matches_dense():
    from scipy.optimize import minimize_scalar
    d = families(seed=11, nf=80)
    y, C, fam = d['y'], d['C'], d['fam']
    n = y.size
    A = np.column_stack([np.ones(n), C])
    same = (fam[:, None] == fam[None, :]).astype(float)

    def nll(h):
        W = (1 - h) * np.eye(n) + h * same
        Wi = np.linalg.inv(W)
        I = A.T @ Wi @ A
        P = Wi - Wi @ A @ np.linalg.solve(I, A.T @ Wi)
        rss = y @ P @ y
        p = A.shape[1]
        return 0.5 * ((n - p) * np.log(rss / (n - p)) + np.linalg.slogdet(W)[1]
                      + np.linalg.slogdet(I)[1])
    h_ref = minimize_scalar(nll, bounds=(0, 0.999), method='bounded', options={'xatol': 1e-8}).x
    order = np.argsort(fam, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(fam[order])) + 1, n]
    vc = fgwas.reml_sibship(y[order], A[order], starts)
    assert abs(vc['h'] - h_ref) < 1e-4, (vc['h'], h_ref)
    r = fgwas.fit(d['G'], y, C, design='population', family=fam)
    assert abs(r.varcomp['h'] - h_ref) < 1e-4


def test_agrees_with_gwas_assoc():
    """OLS (no sibship component): sib_difference's point estimates are gwas.assoc's
    within-family ones (Guan et al. SI 2.5), trio's are gwas.assoc's trio ones."""
    d = families(seed=5, nf=120)
    G, y, C, fam = d['G'], d['y'], d['C'], d['fam']
    # (without covariates: gwas.assoc also removes the family means of the covariates)
    r = fgwas.fit(G, y, design='sib_difference', family=fam, varcomp='ols')
    a = gwas.assoc(G, y, design='sib_difference', family=fam)
    close(r.beta, a.beta[:, 0], 'sib_difference beta', rtol=1e-7)
    # trios: parents as extra genotype rows for gwas.assoc
    n = G.shape[0]
    Gp = np.vstack([G, d['gm'], d['gp']])
    mo_idx = np.r_[np.arange(n, 2 * n), np.full(2 * n, -1)]
    fa_idx = np.r_[np.arange(2 * n, 3 * n), np.full(2 * n, -1)]
    Y = np.r_[y, np.full(2 * n, np.nan)]
    Cp = np.vstack([C, np.zeros((2 * n, 2))])
    a = gwas.assoc(Gp, Y, Cp, design='trio', mother=mo_idx, father=fa_idx)
    r = fgwas.fit(G, y, C, design='trio', mother=d['gm'], father=d['gp'], varcomp='ols')
    close(r.beta, a.beta[:, 0], 'trio direct', rtol=1e-7)
    close(r.alpha, a.beta_parental[:, 0], 'trio parental', rtol=1e-7)


def _sib_pairs_with_ibd(rng, n0, m, f):
    """n0 sib pairs: genotypes and the phased Mendelian imputation of the parental sum
    (Young et al. 2022; Guan et al. SI 2.3.1): IBD0 -> g1 + g2, IBD1 -> g1 + the allele of
    sib 2 not shared + f, IBD2 -> g1 + 2f."""
    hp = rng.binomial(1, f, (n0, 2, m))          # father's two alleles
    hm = rng.binomial(1, f, (n0, 2, m))
    tp = rng.integers(0, 2, (n0, 2, m))          # which paternal allele each sib got
    tm = rng.integers(0, 2, (n0, 2, m))
    a_p = np.take_along_axis(hp, tp, 1)
    a_m = np.take_along_axis(hm, tm, 1)
    g = a_p + a_m                                # (n0, 2, m)
    sp, sm = tp[:, 0] == tp[:, 1], tm[:, 0] == tm[:, 1]
    ibd = sp.astype(int) + sm
    imp = g[:, 0].astype(float) + np.where(sp, f, a_p[:, 1]) + np.where(sm, f, a_m[:, 1])
    return g, imp, ibd, hp.sum(1) + hm.sum(1)


def test_unified_gain_sibs_theory():
    """Guan et al. SI 2.1.1: n0 sib pairs (phased imputation) plus n1 singletons, no sibling
    correlation: Var(young) / Var(unified) = 1 + n1 / (6 n0 + 2 n1)."""
    rng = np.random.default_rng(7)
    n0, n1, m, f = 3000, 3000, 60, 0.5
    g, imp, _, _ = _sib_pairs_with_ibd(rng, n0, m, f)
    gs = rng.binomial(2, f, (n1, m)).astype(float)
    G = np.vstack([g[:, 0], g[:, 1], gs]).astype(float)
    S = np.vstack([imp, imp, np.full((n1, m), np.nan)])
    fam = np.r_[np.arange(n0), np.arange(n0), -np.ones(n1, int)]
    y = rng.standard_normal(G.shape[0])
    kw = dict(par_sum=S, family=fam, varcomp=(0.0, 1.0), freq=np.full(m, f))
    ry = fgwas.fit(G, y, design='young', **kw)
    ru = fgwas.fit(G, y, design='unified', **kw)
    assert ry.n == 2 * n0 and ru.n == 2 * n0 + n1
    gain = fgwas.relative_neff(ry, ru)['ratio_of_means']
    theory = 1 + n1 / (6 * n0 + 2 * n1)
    assert abs(gain / theory - 1) < 0.03, (gain, theory)
    # task 014201's a-priori N_eff (falconer.fam_impute.neff.pooled_m1, trio units): phased sib
    # pairs have theta_perp = 1/2, singletons 0
    from falconer.fam_impute import neff
    for r, tp in ((ry, np.full(2 * n0, 0.5)), (ru, np.r_[np.full(2 * n0, 0.5), np.zeros(n1)])):
        pred = neff.pooled_m1(tp.size, tp.sum())
        realized = 1.0 / np.mean(1.0 / r.neff)
        assert abs(realized / pred['delta'] - 1) < 0.03, (realized, pred)
        # population effect beta = delta + alpha: N (a trio counts 1)
        pop = neff.neff_from_se(r.se_population, r.freq, r.varcomp['sigma2_e'], target='beta')
        pop = 1.0 / np.mean(1.0 / pop)
        assert abs(pop / pred['beta'] - 1) < 0.03, (pop, pred)
    rp = fgwas.fit(G, y, design='population', varcomp=(0.0, 1.0))
    pop = 1.0 / np.mean(1.0 / rp.neff)                  # design 'population': the beta unit
    assert abs(pop / G.shape[0] - 1) < 0.05, pop


def test_unified_gain_parent_offspring_theory():
    """Guan et al. SI 2.1.2, Model 1: n0 mother-child pairs (father imputed from phased data,
    g_p_hat = paternally transmitted allele + f) plus n1 singletons, alpha = 0:
    Var(young) / Var(unified) = 1 + n1 / (2 n1 + 3 n0)."""
    rng = np.random.default_rng(8)
    n0, n1, m, f = 4000, 4000, 60, 0.5
    gm = rng.binomial(2, f, (n0, m))
    a_m = rng.binomial(1, gm / 2.0)
    a_p = rng.binomial(1, f, (n0, m))
    g0 = a_m + a_p
    G = np.vstack([g0, rng.binomial(2, f, (n1, m))]).astype(float)
    mo = np.vstack([gm, np.full((n1, m), np.nan)]).astype(float)
    fa = np.vstack([a_p + f, np.full((n1, m), np.nan)])
    st = np.vstack([np.tile([0, 1], (n0, 1)), np.full((n1, 2), -1)]).astype(np.int8)
    y = rng.standard_normal(G.shape[0])
    kw = dict(mother=mo, father=fa, parent_status=st, varcomp=(0.0, 1.0), freq=np.full(m, f))
    ry = fgwas.fit(G, y, design='young', **kw)
    ru = fgwas.fit(G, y, design='unified', **kw)
    gain = fgwas.relative_neff(ry, ru)['ratio_of_means']
    theory = 1 + n1 / (2 * n1 + 3 * n0)
    assert abs(gain / theory - 1) < 0.03, (gain, theory)
    # Model 2 (paternal and maternal NTCs): 1 + n1 / (3 n1 + 4 n0)
    ry2 = fgwas.fit(G, y, design='young', parsum=False, **kw)
    ru2 = fgwas.fit(G, y, design='unified', parsum=False, **kw)
    gain2 = fgwas.relative_neff(ry2, ru2)['ratio_of_means']
    theory2 = 1 + n1 / (3 * n1 + 4 * n0)
    assert abs(gain2 / theory2 - 1) < 0.03, (gain2, theory2)


def test_unified_default_frequency_is_uaf_pop():
    """Singletons are imputed g/2 + f per parent with f from falconer.grm.allele_freq over all
    genotype rows (MeanModel.pop, the frequency uaf_pop imputes with)."""
    from falconer.grm import allele_freq
    d = families(seed=2, nf=50)
    G, y = d['G'], d['y']
    G[3, 2] = np.nan
    n, m = G.shape
    S = d['gp'] + d['gm']
    S[: n // 2] = np.nan
    r = fgwas.fit(G, y, design='unified', par_sum=S, varcomp='ols')
    f = allele_freq(G)[0]
    close(r.freq_impute, f, 'impute frequency')
    S2 = S.copy()
    Gf = np.where(np.isnan(G), np.nanmean(G, axis=0), G)
    S2[: n // 2] = Gf[: n // 2] + 2 * f
    r2 = fgwas.fit(G, y, design='unified', par_sum=S2, varcomp='ols')
    close(r.beta, r2.beta, 'unified with explicit linear imputation')


def _explicit_group_fit(Z, y):
    A = np.column_stack([Z, np.ones(y.size)])
    I = A.T @ A
    b = np.linalg.solve(I, A.T @ y)
    return b[0], np.linalg.inv(I)[0, 0]


def test_nt_and_robust_meta_analysis():
    """OLS, unit variance: each group's own regression (with its own intercept), then the
    inverse-variance meta-analysis."""
    rng = np.random.default_rng(4)
    m, f = 8, 0.4
    n0 = 600                                     # sib pairs, no parents
    g, imp, ibd, _ = _sib_pairs_with_ibd(rng, n0, m, f)
    npo = 500                                    # father-child and mother-child pairs
    gpar = rng.binomial(2, f, (2 * npo, m))
    t = rng.binomial(1, gpar / 2.0)
    other = rng.binomial(1, f, (2 * npo, m))
    gpo = t + other
    G = np.vstack([g[:, 0], g[:, 1], gpo]).astype(float)
    n = G.shape[0]
    fam = np.r_[np.arange(n0), np.arange(n0), n0 + np.arange(2 * npo)]
    fa = np.full((n, m), np.nan)
    mo = np.full((n, m), np.nan)
    fa[:2 * n0] = mo[:2 * n0] = np.vstack([imp, imp]) / 2
    po = np.arange(2 * n0, n)
    fathers, mothers = po[:npo], po[npo:]
    fa[fathers] = gpar[:npo]
    mo[fathers] = other[:npo] + f
    mo[mothers] = gpar[npo:]
    fa[mothers] = other[npo:] + f
    st = np.full((n, 2), -1, dtype=np.int8)
    st[fathers, 1] = 0
    st[mothers, 0] = 0
    tr = np.zeros((n, m))
    tr[po] = t
    pairs = np.column_stack([np.arange(n0), np.arange(n0, 2 * n0)])
    grp = fgwas.nt_groups(n, m, parent_status=st, sib_pairs=pairs, ibd_state=ibd)
    assert (grp[fathers] == fgwas.NT_PATERNAL).all() and (grp[mothers] == fgwas.NT_MATERNAL).all()
    assert np.array_equal(grp[:n0] == fgwas.NT_NONE, ibd == 2)
    y = rng.standard_normal(n) + 0.2 * G[:, 0]
    kw = dict(mother=mo, father=fa, parent_status=st, family=fam, nt_group=grp, transmitted=tr,
              varcomp=(0.0, 1.0))
    for design in ('nt', 'robust'):
        r = fgwas.fit(G, y, design=design, **kw)
        for j in range(m):
            num = den = 0.0
            for q in (fgwas.NT_BOTH, fgwas.NT_ONE, fgwas.NT_PATERNAL, fgwas.NT_MATERNAL):
                sel = grp[:, j] == q
                gj = G[sel, j]
                P, M = fa[sel, j], mo[sel, j]
                if q in (fgwas.NT_BOTH,) or (q == fgwas.NT_ONE and design == 'nt'):
                    Z = np.column_stack([gj, P + M])
                elif q == fgwas.NT_ONE:
                    gbar = (np.bincount(fam, G[:, j], minlength=fam.max() + 1)
                            / np.bincount(fam, minlength=fam.max() + 1))[fam[sel]]
                    Z = np.column_stack([gj, gbar])
                elif design == 'nt':
                    Z = np.column_stack([gj, P, M])
                else:
                    Z = np.column_stack([tr[sel, j], P if q == fgwas.NT_PATERNAL else M])
                b, v = _explicit_group_fit(Z, y[sel])
                num += b / v
                den += 1 / v
            close(r.beta[j], num / den, '%s beta SNP %d' % (design, j), rtol=1e-7)
            close(r.se[j], den ** -0.5, '%s se SNP %d' % (design, j), rtol=1e-7)


def test_robust_equals_sib_difference_on_sib_pairs():
    """Guan et al. SI 2.5.1: with sib pairs only, robust is sib-differences (the IBD2 pairs,
    which carry no within-family variation, aside)."""
    rng = np.random.default_rng(9)
    n0, m, f = 2000, 30, 0.5
    g, imp, ibd, _ = _sib_pairs_with_ibd(rng, n0, m, f)
    G = np.vstack([g[:, 0], g[:, 1]]).astype(float)
    fam = np.r_[np.arange(n0), np.arange(n0)]
    y = rng.standard_normal(2 * n0) + rng.standard_normal(n0)[fam]
    pairs = np.column_stack([np.arange(n0), np.arange(n0, 2 * n0)])
    grp = fgwas.nt_groups(2 * n0, m, sib_pairs=pairs, ibd_state=ibd)
    S = np.vstack([imp, imp])
    rs = fgwas.fit(G, y, design='sib_difference', family=fam)
    rr = fgwas.fit(G, y, design='robust', par_sum=S, family=fam, nt_group=grp)
    rel = fgwas.relative_neff(rs, rr)['mean']
    assert abs(rel - 1) < 0.02, rel
    assert np.corrcoef(rs.beta, rr.beta)[0, 1] > 0.98


def test_snipar_robust_gap():
    """snipar.slmm.LinearMixedModel.robust_est, paternal group (father genotyped, mother
    imputed from phased data as m_hat = maternally transmitted allele + f):

        X_pat = X[pat, :, s];  X_pat[:, 2] = X_pat[:, 0] - X_pat[:, 2] // 1   # -> [g, g_p, t_p]
        alpha_pat = solve(X'V^-1 X, X'V^-1 y)[0]                             # coefficient on g

    With t_p (the paternally transmitted allele) in the model, the coefficient on g is
    identified by the allele from the unobserved mother, so it estimates delta + alpha_m;
    Guan et al.'s Table 1 regression y ~ t_p + g_p (this module) estimates delta.  Here
    delta = 0 and alpha_m = 0.3."""
    rng = np.random.default_rng(1)
    n, m, f = 20000, 40, 0.4
    gp = rng.binomial(2, f, (n, m))
    gm = rng.binomial(2, f, (n, m))
    tp = rng.binomial(1, gp / 2.0)
    tm = rng.binomial(1, gm / 2.0)
    G = (tp + tm).astype(float)
    snipar_like, table1 = [], []
    st = np.tile(np.array([-1, 0], dtype=np.int8), (n, 1))       # mother none, father observed
    grp = np.full((n, m), fgwas.NT_PATERNAL, dtype=np.int8)
    for j in range(m):
        y = 0.3 * gm[:, j] + rng.standard_normal(n)
        Xs = np.column_stack([G[:, j], gp[:, j], tm[:, j] + f])
        Xs[:, 2] = Xs[:, 0] - Xs[:, 2] // 1
        Xc = Xs - Xs.mean(0)
        snipar_like.append(np.linalg.solve(Xc.T @ Xc, Xc.T @ (y - y.mean()))[0])
        r = fgwas.fit(G[:, j:j + 1], y, design='robust', mother=(tm[:, j:j + 1] + f).astype(float),
                      father=gp[:, j:j + 1].astype(float), parent_status=st,
                      nt_group=grp[:, j:j + 1], transmitted=tp[:, j:j + 1], varcomp='ols')
        table1.append(r.beta[0])
    snipar_like, table1 = np.mean(snipar_like), np.mean(table1)
    assert abs(snipar_like - 0.3) < 0.03, snipar_like      # delta + alpha_m
    assert abs(table1) < 0.03, table1                       # delta


def test_parents_from_fam_impute():
    """Trios for half of the families (parents genotyped), lone children otherwise: the
    cascade observed -> uaf_pop; the uaf_pop rows are not 'related', and 'unified' on the
    adapter's output equals 'unified' with the lone children's parents left out."""
    import falconer.fam_impute as fi
    d = families(seed=6, nf=40, m=10)
    fam = d['fam']
    nf, n_ch = 40, d['fam'].size
    keep = np.arange(nf) < nf // 2
    mo_par = np.array([d['gm'][fam == k][0] for k in range(nf)])
    fa_par = np.array([d['gp'][fam == k][0] for k in range(nf)])
    nk = int(keep.sum())
    G = np.vstack([d['G'], mo_par[keep], fa_par[keep]])
    mrow = np.full(nf, -1)
    frow = np.full(nf, -1)
    mrow[keep] = n_ch + np.arange(nk)
    frow[keep] = n_ch + nk + np.arange(nk)
    mrow = np.r_[mrow[fam], np.full(2 * nk, -1)]
    frow = np.r_[frow[fam], np.full(2 * nk, -1)]
    graph = fi.FamilyGraph.from_parents(mrow, frow, probands=np.arange(n_ch))
    res = fi.impute(G, graph, ['observed', 'uaf_pop'])
    out = fgwas.parents_from_fam_impute(res, G.shape[0])
    assert out['par_sum'].shape == G.shape
    rows = np.asarray(res.individuals)
    src = np.asarray(res.source).astype(str)
    assert set(src) == {'observed', 'uaf_pop'}
    assert not out['related'][rows[src == 'uaf_pop']].any()
    assert out['related'][rows[src == 'observed']].all()
    y = np.r_[d['y'], np.full(2 * nk, np.nan)]
    kw = {k: v for k, v in out.items() if v is not None}
    r = fgwas.fit(G, y, design='unified', varcomp='ols', **kw)
    assert r.n == n_ch
    S = out['par_sum'].copy()
    S[rows[src == 'uaf_pop']] = np.nan              # filled again with g + 2f
    r2 = fgwas.fit(G, y, design='unified', par_sum=S, varcomp='ols')
    close(r.beta, r2.beta, 'unified from the adapter', rtol=1e-5)
    ry = fgwas.fit(G, y, design='young', varcomp='ols', **kw)
    assert ry.n == int((src == 'observed').sum())


def test_unified_warns_on_per_individual_linear_mean():
    """Two islands, no genetic effects, a phenotype mean that differs between the islands:
    singletons with g + 2 f_i (a PC-mean linear imputation, here the island frequency) and no
    covariates make 'unified' badly biased and warn; the island indicator as a covariate removes
    both the warning and the bias; the pooled g + 2f does not warn."""
    import warnings
    rng = np.random.default_rng(11)
    n, m = 4000, 200
    isl = np.repeat([0, 1], n // 2)
    p0 = rng.uniform(0.2, 0.8, m)
    fi_ = np.clip(p0 + np.where(isl[:, None] == 0, 1, -1) * rng.uniform(0.02, 0.1, m), 0.05, 0.95)
    G = rng.binomial(2, fi_).astype(np.float64)
    y = np.where(isl == 0, 1.0, -1.0) + rng.standard_normal(n)
    sib = rng.random(n // 2) < 0.2                      # a few trios to identify alpha
    par = np.full((n, m), np.nan)
    rel = np.zeros(n, dtype=bool)
    tr = np.flatnonzero(np.repeat(sib, 2))[::2]
    par[tr] = G[tr] + rng.binomial(2, fi_[tr])         # trio rows: some parental sum
    rel[tr] = True
    lone = ~rel
    par_pc = par.copy()
    par_pc[lone] = G[lone] + 2 * fi_[lone]
    kw = dict(design='unified', related=rel, varcomp='ols')
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r = fgwas.fit(G, y, par_sum=par_pc, **kw)
    assert any('vary across individuals' in str(x.message) for x in wl)
    assert np.mean(r.z ** 2) > 20
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        r = fgwas.fit(G, y, isl[:, None].astype(float), par_sum=par_pc, **kw)
    assert not any('vary across individuals' in str(x.message) for x in wl)
    assert np.mean(r.z ** 2) < 2
    par_pool = par.copy()
    par_pool[lone] = G[lone] + 2 * G.mean(axis=0) / 2
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        fgwas.fit(G, y, par_sum=par_pool, **kw)
    assert not any('vary across individuals' in str(x.message) for x in wl)


if __name__ == '__main__':
    import time
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            t = time.time()
            fn()
            print('ok  %-48s %.1f s' % (name, time.time() - t))
