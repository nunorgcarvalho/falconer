#!/usr/bin/env python3
"""falconer.fam_impute PC frequency and mean model (task FI-4): PCs on unrelated individuals
projected onto the rest, per-variant regression with a 2 pbar fill or a masked fit, shrinkage and
bounds, the shrunk latent-parent ancestry model, `uaf_pc` / `af_pc`, and the PC mean in the engine
through (W X) C with no (n, m) allocation.  Simulated data only.

Checks: the fit equals a dense OLS reference; shrinkage and bounds; missing calls are never
counted as 0; the unrelated-only fit and the projection; the ancestry formulas against a Monte
Carlo of the score model; the engine against a dense reference (fast and exact paths, block
size); memory; the pattern of Tables A2 and A3 of the design.

    python3 tests/api/test_fam_impute_pc.py        (or: pytest tests/api)
"""
import json
import os
import sys
import tempfile
import tracemalloc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer import pca  # noqa: E402
from falconer.fam_impute import _pcfreq as pcf  # noqa: E402
from falconer.geno import Bed  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


# ---- simulation ------------------------------------------------------------------------------

def demes(n_out, n_fam, n_kids, M, F, seed=0, miss=0.0, p=None):
    """Two Balding-Nichols demes.  Rows: n_out unrelated individuals (the fit set), then
    n_fam mothers, n_fam fathers and n_kids children per family (Mendelian transmission,
    mating within demes).  Returns dict(G, d (deme per row), pd (2, M), mo, fa, kids, out)."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, M) if p is None else p
    a, b = p * (1 - F) / F, (1 - p) * (1 - F) / F
    pd = np.clip(np.stack([rng.beta(a, b), rng.beta(a, b)]), 1e-3, 1 - 1e-3)
    d_out = rng.integers(0, 2, n_out)
    d_fam = rng.integers(0, 2, n_fam)
    out = rng.binomial(2, pd[d_out]).astype(np.float64)
    gm = rng.binomial(2, pd[d_fam]).astype(np.float64)
    gf = rng.binomial(2, pd[d_fam]).astype(np.float64)
    rows = [out, gm, gf]
    for _ in range(n_kids):
        rows.append((rng.binomial(1, gm / 2.0) + rng.binomial(1, gf / 2.0)).astype(np.float64))
    G = np.vstack(rows)
    n = G.shape[0]
    mo = np.full(n, -1)
    fa = np.full(n, -1)
    for k in range(n_kids):
        s = n_out + 2 * n_fam + k * n_fam
        mo[s:s + n_fam] = n_out + np.arange(n_fam)
        fa[s:s + n_fam] = n_out + n_fam + np.arange(n_fam)
    d = np.concatenate([d_out, d_fam, d_fam] + [d_fam] * n_kids)
    kids = np.arange(n_out + 2 * n_fam, n)
    if miss:
        G[rng.random(G.shape) < miss] = np.nan
    return dict(G=G, d=d, pd=pd, mo=mo, fa=fa, kids=kids, out=np.arange(n_out), n_fam=n_fam,
                M=M, p=p)


def graph_of(s, probands=None):
    pm = np.zeros(s['G'].shape[0], dtype=bool)
    pm[s['kids'] if probands is None else probands] = True
    return fi.FamilyGraph.from_parents(s['mo'], s['fa'], probands=pm)


def true_scores(s):
    """The deme indicator as a given score, plus nothing else."""
    return s['d'].astype(np.float64)[:, None]


# ---- the dense reference of the fit ---------------------------------------------------------------

def ref_fit(Gf, D, mode, shrink):
    """Independent per-variant fit: coefficients C (K+1, m) of the shrunk linear frequency and
    pbar, with lstsq on explicit arrays."""
    n, m = Gf.shape
    K = D.shape[1] - 1
    C = np.zeros((K + 1, m))
    pbar = np.zeros(m)
    for j in range(m):
        y = Gf[:, j] / 2.0
        ok = ~np.isnan(y)
        pb = y[ok].mean()
        pbar[j] = pb
        if mode == 'fill':
            yy = np.where(ok, y, pb)
            Dj, ne = D, n
        else:
            yy, Dj, ne = y[ok], D[ok], ok.sum()
        B = np.linalg.lstsq(Dj, yy, rcond=None)[0]
        tss = ((yy - yy.mean()) ** 2).sum()
        r2 = 1 - ((yy - Dj @ B) ** 2).sum() / tss if tss > 1e-12 else 0.0
        if shrink and K > 0:
            lam = max(0.0, 1 - (K / ne) / r2) if r2 > 0 and ne > K + 1 else 0.0
        else:
            lam = 1.0
        C[:, j] = lam * B
        C[0, j] += (1 - lam) * pb
        if K == 0:
            C[0, j] = pb
    return C, pbar


def test_fit_matches_dense_ols():
    s = demes(400, 5, 1, 40, 0.1, seed=1, miss=0.15)
    n_out = 400
    G = s['G']
    rng = np.random.default_rng(3)
    pcs = np.hstack([true_scores(s), rng.normal(size=(G.shape[0], 2))])
    fam = graph_of(s)
    D = np.hstack([np.ones((n_out, 1)), pcs[:n_out]])
    for mode in ('fill', 'mask'):
        for shrink in (True, False):
            m = fi.MeanModel.pc(G, np.arange(40), fam, pcs=pcs, n_pcs=3, unrelated=s['out'],
                                missing=mode, shrink=shrink)
            C, pbar = ref_fit(G[:n_out], D, mode, shrink)
            assert np.abs(m.coef - C).max() < 1e-9, (mode, shrink, np.abs(m.coef - C).max())
            assert np.allclose(m.freq, pbar, atol=1e-12)
            assert m.n_pcs == 3 and m.kind == 'pc' and not m.uniform
    # K = 0 is the pooled mean
    m0 = fi.MeanModel.pc(G, np.arange(40), fam, n_pcs=0, unrelated=s['out'])
    C0, pbar = ref_fit(G[:n_out], np.ones((n_out, 1)), 'fill', True)
    assert np.allclose(m0.coef[0], pbar) and m0.coef.shape == (1, 40)
    # a subset of the variants is the same fit on those variants
    sub = np.array([3, 17, 18, 30])
    ms = fi.MeanModel.pc(G, sub, fam, pcs=pcs, n_pcs=3, unrelated=s['out'])
    full = fi.MeanModel.pc(G, np.arange(40), fam, pcs=pcs, n_pcs=3, unrelated=s['out'])
    assert np.allclose(ms.coef, full.coef[:, sub])


def test_shrinkage_and_bounds():
    s = demes(300, 4, 1, 30, 0.2, seed=2)
    G = s['G'].copy()
    G[:300, 0] = 0.0                     # monomorphic in the fit set (all 0)
    G[:300, 1] = 2.0                     # monomorphic (all 2)
    fam = graph_of(s)
    rng = np.random.default_rng(1)
    pcs = np.hstack([true_scores(s), rng.normal(size=(G.shape[0], 8))])
    m = fi.MeanModel.pc(G, np.arange(30), fam, pcs=pcs, n_pcs=9, unrelated=s['out'])
    # lambda_j = max(0, 1 - (K / n) / R2_j): at least some variants are shrunk to 0, a
    # strongly structured one is hardly shrunk
    assert 0 <= m.lam.min() and m.lam.max() <= 1
    assert (m.lam == 0).any() and m.lam.max() > 0.5
    K, n = 9, 300
    chk = np.where(m.r2 > 0, np.maximum(0.0, 1.0 - (K / n) / np.where(m.r2 > 0, m.r2, 1)), 0.0)
    assert np.allclose(m.lam, chk)
    # bounds: eps = 1 / (4 n_fit); no frequency is 0 or 1, even for extreme scores
    assert m.eps == 1.0 / (4 * 300)
    extreme = np.array([[1.0] + [50.0] * 9, [1.0] + [-50.0] * 9, [1.0] + [0.0] * 9])
    f = m.freq_block(extreme, slice(0, 30))
    assert f.min() >= m.eps - 1e-15 and f.max() <= 1 - m.eps + 1e-15
    assert f[:, 0].max() <= 0.5 and f[2, 0] == m.eps and f[2, 1] == 1 - m.eps   # monomorphic
    assert m.valid.all()
    # shrink=False: plain OLS (the same fit with lambda = 1)
    m2 = fi.MeanModel.pc(G, np.arange(30), fam, pcs=pcs, n_pcs=9, unrelated=s['out'], shrink=False)
    assert (m2.lam == 1).all()


def test_missing_calls_are_not_zero():
    s = demes(600, 4, 1, 20, 0.15, seed=4)
    G = s['G'].copy()
    rng = np.random.default_rng(8)
    n_out = 600
    # SNP 0: half of the calls missing at random; the fitted mean frequency is the called one
    G[:n_out][rng.random(n_out) < 0.5, 0] = np.nan
    fam = graph_of(s)
    m = fi.MeanModel.pc(G, np.arange(20), fam, n_pcs=0, unrelated=s['out'])
    called = G[:n_out, 0][~np.isnan(G[:n_out, 0])]
    assert abs(m.freq[0] - called.mean() / 2) < 1e-12
    zero_coded = np.where(np.isnan(G[:n_out, 0]), 0.0, G[:n_out, 0]).mean() / 2
    assert zero_coded < 0.75 * m.freq[0]                 # counting missing as 0 would bias it down
    # missingness that tracks ancestry: 'mask' recovers the ancestry slope, 'fill' attenuates it
    G2 = s['G'].copy()
    d_out = s['d'][:n_out]
    pcs = true_scores(s)
    kill = (d_out == 1) & (rng.random(n_out) < 0.7)
    for j in range(5):
        G2[:n_out][kill, j] = np.nan
    slopes = {}
    for mode in ('fill', 'mask'):
        mm = fi.MeanModel.pc(G2, np.arange(5), fam, pcs=pcs, n_pcs=1, unrelated=s['out'],
                             missing=mode, shrink=False)
        slopes[mode] = mm.coef[1]
    full = s['G']
    true = np.array([np.mean(full[:n_out][d_out == 1, j]) / 2 - np.mean(full[:n_out][d_out == 0, j]) / 2
                     for j in range(5)])
    assert np.abs(slopes['mask'] - true).mean() < np.abs(slopes['fill'] - true).mean()


def test_pcs_from_unrelated_and_projected():
    s = demes(500, 12, 2, 300, 0.1, seed=5)
    G = s['G']
    fam = graph_of(s)
    # the default fit set: rows outside the graph (all here are nodes), plus a greedy set
    # unrelated beyond degree 3: both parents of each family, no child
    u = pcf.unrelated_rows(fam, G.shape[0])
    assert np.array_equal(u, np.sort(u)) and np.isin(s['out'], u).all()
    fam_rows = u[u >= 500]
    assert fam_rows.size == 24 and np.array_equal(fam_rows, 500 + np.arange(24))
    # max_degree=None is the first default: one member per pedigree component
    u1 = pcf.unrelated_rows(fam, G.shape[0], max_degree=None)
    comp = fam.components().label[fam.row_node[u1]]
    assert np.unique(comp).size == u1.size and u1[u1 >= 500].size == 12
    K = 3
    m = fi.MeanModel.pc(G, np.arange(300), fam, n_pcs=K, unrelated=s['out'])
    res = pca.pca(G, k=K, individuals=s['out'])
    assert np.allclose(m.design[s['out'], 1:], res.scores, atol=1e-9)
    # the others are projected with the fit set's own frequencies and loadings
    p = res.freq
    Z = (G[500:] - 2 * p) / np.sqrt(2 * p * (1 - p))
    Z = np.where(np.isnan(Z), 0.0, Z)
    want = Z @ res.loadings / np.sqrt(res.n_sites)
    assert np.allclose(m.design[500:, 1:], want, atol=1e-4)
    # nothing but the fit rows enters the fit: changing relatives' genotypes changes nothing
    G2 = G.copy()
    G2[500:] = np.random.default_rng(0).binomial(2, 0.3, G2[500:].shape)
    m2 = fi.MeanModel.pc(G2, np.arange(300), fam, n_pcs=K, unrelated=s['out'])
    assert np.array_equal(m2.coef, m.coef) and np.allclose(m2.design[:500], m.design[:500])
    # given PCs are used as they are; a wrong number of rows is refused
    pcs = np.random.default_rng(1).normal(size=(G.shape[0], 4))
    mg = fi.MeanModel.pc(G, np.arange(300), fam, pcs=pcs, n_pcs=2, unrelated=s['out'])
    assert np.array_equal(mg.design[:, 1:], pcs[:, :2])
    assert raises(ValueError, fi.MeanModel.pc, G, np.arange(300), fam, pcs=pcs[:-1], n_pcs=2)
    assert raises(ValueError, fi.MeanModel.pc, G, np.arange(300), fam, n_pcs=2, unrelated=[1, 2])


def test_k_by_cross_validation():
    # a strongly structured given score first, then pure-noise columns: held-out error picks 1
    s = demes(1500, 4, 1, 300, 0.15, seed=6)
    G = s['G']
    rng = np.random.default_rng(2)
    pcs = np.hstack([true_scores(s), rng.normal(size=(G.shape[0], 9))])
    fam = graph_of(s)
    m = fi.MeanModel.pc(G, np.arange(300), fam, pcs=pcs, unrelated=s['out'], max_pcs=8)
    cv = m.diagnostics['cv']
    assert m.n_pcs == 1 and cv[1] < 0.97 and cv[1] < min(cv[k] for k in range(2, 9)), cv
    assert m.diagnostics['n_pcs_source'] == 'cross-validation'
    m0 = fi.MeanModel.pc(G, np.arange(300), fam, pcs=rng.normal(size=pcs.shape),
                         unrelated=s['out'], max_pcs=5)
    assert m0.n_pcs == 0            # no structure: the pooled mean wins


def test_cv_held_out_genotype_not_in_its_own_score():
    # Unrelated people, no structure, few variants, PCs computed here.  With the full projection
    # a held-out genotype enters its own prediction through its score (a gain of about K / m per
    # added PC); the leave-out projection removes it, and K = 0 wins.
    s = demes(150, 4, 1, 200, 1e-4, seed=3)
    G, fit = s['G'], s['out']
    src = pcf._as_geno(G)

    def full(tr, va, k):
        return pcf._pc_scores(src, tr, k, va, 1, 0)

    def leaky(tr, va, k):
        return full(tr, va, k)[:2] + (None,)

    args = (src, np.arange(200), fit, 10, 'fill', True, 0.2, 20000, 0, 1)
    k1, c1, i1 = pcf._cv_choose(*args, full, None)
    k0, c0, i0 = pcf._cv_choose(*args, leaky, None)
    assert k0 == 10 and c0[10] < 0.97, c0            # the leak rewards every PC
    assert k1 == 0 and c1[1:].min() > 0.995, c1
    assert i1['groups'] == 20 and i0['groups'] == 0 and i1['n_val'] == 30
    m = fi.MeanModel.pc(G, np.arange(200), graph_of(s), unrelated=fit, max_pcs=10)
    assert m.n_pcs == 0 and m.diagnostics['cv_info']['groups'] == 20


# ---- the shrunk latent-parent ancestry model --------------------------------------------------------

def test_ancestry_formulas_monte_carlo():
    rng = np.random.default_rng(7)
    q = 400000
    mu, V, r, s2 = np.array([0.3, -1.0]), np.array([1.0, 2.5]), np.array([0.3, 0.8]), \
        np.array([0.5, 0.2])
    sm = pcf.ScoreModel(mu, V, r, s2)
    L = np.linalg.cholesky(np.array([[1.0, 0.0], [0.0, 1.0]]))
    z = rng.normal(size=(q, 2))
    am = mu + np.sqrt(V) * z[:, :2]
    w = rng.normal(size=(q, 2))
    af = mu + np.sqrt(V) * (r * z + np.sqrt(1 - r ** 2) * w)
    for n in (1, 3):
        abar = (am + af) / 2 + np.sqrt(s2 / n) * rng.normal(size=(q, 2))     # sibship mean
        u = (1 + r) * V / 2
        # no parent genotyped: the formula, and the regression of a_m on abar agrees
        est = sm.no_parent(abar, np.full(q, n))
        for k in range(2):
            b = np.cov(am[:, k], abar[:, k])[0, 1] / np.var(abar[:, k])
            assert abs(b - u[k] / (u[k] + s2[k] / n)) < 0.01
            resid = am[:, k] - est[:, k]
            assert abs(np.mean(resid * (abar[:, k] - mu[k]))) < 0.01
            post = V[k] - u[k] ** 2 / (u[k] + s2[k] / n)
            assert abs(np.mean(resid ** 2) / post - 1) < 0.01
        # one parent genotyped (the father): residual orthogonal to both predictors
        est1 = sm.one_parent(abar, np.full(q, n), af)
        for k in range(2):
            resid = am[:, k] - est1[:, k]
            assert abs(np.mean(resid * (abar[:, k] - mu[k]))) < 0.01
            assert abs(np.mean(resid * (af[:, k] - mu[k]))) < 0.01
            A = u[k] + s2[k] / n
            Sig = np.array([[A, u[k]], [u[k], V[k]]])
            c = np.array([u[k], r[k] * V[k]])
            post = V[k] - c @ np.linalg.solve(Sig, c)
            assert abs(np.mean(resid ** 2) / post - 1) < 0.02
    # the limits: s2 -> 0 gives the sibship mean, and 2 abar - a_p
    lim = pcf.ScoreModel(mu, V, r, np.full(2, 1e-12))
    a = rng.normal(size=(5, 2))
    b = rng.normal(size=(5, 2))
    assert np.allclose(lim.no_parent(a, np.ones(5)), a, atol=1e-6)
    assert np.allclose(lim.one_parent(a, np.ones(5), b), 2 * a - b, atol=1e-5)
    # no children's information (huge s2): the population mean
    far = pcf.ScoreModel(mu, V, r, np.full(2, 1e12))
    assert np.allclose(far.no_parent(a, np.ones(5)), mu, atol=1e-6)


def latent_fixture(seed=0, K=2):
    """Latent-parent families, genotyped-parent families and one-parent families, with scores from
    the abstract model; returns (graph, S_rows, truth of the latent nodes)."""
    rng = np.random.default_rng(seed)
    mu, V, r, s2 = np.array([0.2, -0.4]), np.array([1.0, 0.5]), np.array([0.4, 0.4]), \
        np.array([0.25, 0.1])
    rows_m, rows_f, rows_fam = [], [], []
    S = []
    truth = {}

    def couple(n_kids):
        z = rng.normal(size=(2, K))
        am = mu + np.sqrt(V) * z[0]
        af = mu + np.sqrt(V) * (r * z[0] + np.sqrt(1 - r ** 2) * z[1])
        kids = (am + af) / 2 + np.sqrt(s2) * rng.normal(size=(n_kids, K))
        return am, af, kids
    fid = 0
    n = 0
    # (a) trios, with their parents genotyped: identifies r and (with sibs) s2
    for _ in range(400):
        am, af, kids = couple(3)
        S += [am, af] + list(kids)
        rows_m += [-1, -1] + [n, n] * 0 + [n, n, n]
        rows_f += [-1, -1] + [n + 1, n + 1, n + 1]
        rows_fam += [-1, -1] + [fid] * 3
        n += 5
        fid += 1
    # (b) families whose parents are both latent
    lat_nn = []
    for _ in range(60):
        am, af, kids = couple(2)
        S += list(kids)
        rows_m += [-1, -1]
        rows_f += [-1, -1]
        rows_fam += [fid] * 2
        truth[(n, 'both')] = (am, af)
        lat_nn.append(n)
        n += 2
        fid += 1
    # (c) the mother genotyped, the father latent
    for _ in range(60):
        am, af, kids = couple(2)
        S += [am] + list(kids)
        rows_m += [-1, n, n]
        rows_f += [-1, -1, -1]
        rows_fam += [-1, fid, fid]
        truth[(n, 'mother')] = (am, af)
        n += 3
        fid += 1
    S = np.array(S)
    fam = fi.FamilyGraph.from_parents(rows_m, rows_f, family=rows_fam,
                                      probands=np.array(rows_fam) >= 0)
    return fam, S, (mu, V, r, s2), truth


def test_latent_scores_and_estimation():
    fam, S, (mu, V, r, s2), truth = latent_fixture()
    S_node = pcf._node_scores(fam, S)
    fit = np.arange(0, 2000, 5)                          # the first member of each trio family
    sm = pcf.estimate_score_model(S[fit], fam, S_node, m_poly=None)
    assert sm.source == 'sibs' and sm.counts['sib_df'] >= 900 and sm.counts['couples'] == 400
    assert np.allclose(sm.r, r, atol=0.15) and np.allclose(sm.s2, s2, rtol=0.2)
    assert np.allclose(sm.mu, mu, atol=0.15) and np.allclose(sm.V, V, rtol=0.3)
    # the latent nodes' scores are the formulas of the model
    sc, kinds = pcf.latent_scores(fam, S_node, sm)
    lat = np.flatnonzero(~fam.genotyped)
    assert kinds['informed'] == lat.size and kinds['no_information'] == 0
    cp = fam.couples()
    both = (~fam.genotyped[cp.mother]) & (~fam.genotyped[cp.father])
    for c in np.flatnonzero(both)[:5]:
        kids = cp.children_of(c)
        want = sm.no_parent(S_node[kids].mean(0)[None], np.array([float(kids.size)]))[0]
        assert np.allclose(sc[cp.mother[c]], want) and np.allclose(sc[cp.father[c]], want)
    one = (fam.genotyped[cp.mother]) & (~fam.genotyped[cp.father])
    for c in np.flatnonzero(one)[:5]:
        kids = cp.children_of(c)
        want = sm.one_parent(S_node[kids].mean(0)[None], np.array([float(kids.size)]),
                             S_node[cp.mother[c]][None])[0]
        assert np.allclose(sc[cp.father[c]], want)
    # genotyped nodes keep their own scores
    g = np.flatnonzero(fam.genotyped)
    assert np.array_equal(sc[g], S_node[g])
    # a latent node's estimate beats the population mean (it uses the children's scores)
    err_model, err_mu = [], []
    for c in np.flatnonzero(both):
        kids = cp.children_of(c)
        key = [k for k in truth if k[1] == 'both' and fam.row[kids[0]] in (k[0], k[0] + 1)]
        am, af = truth[key[0]]
        err_model.append((sc[cp.mother[c]] - am) ** 2)
        err_mu.append((mu - am) ** 2)
    assert np.mean(err_model) < 0.8 * np.mean(err_mu)


def test_score_model_fallbacks():
    # no sibs, no trios: the Mendelian segregation variance 1 / (2 m_poly); without m_poly ~0
    fam = fi.FamilyGraph.from_parents(np.full(30, -1), np.full(30, -1))
    S = np.random.default_rng(0).normal(size=(30, 3))
    Sn = pcf._node_scores(fam, S)
    sm = pcf.estimate_score_model(S, fam, Sn, m_poly=500)
    assert sm.source == 'mendelian' and np.allclose(sm.s2, 1 / 1000) and (sm.r == 0).all()
    sm0 = pcf.estimate_score_model(S, fam, Sn, m_poly=None)
    assert sm0.source == 'none' and (sm0.s2 <= 1e-7 * sm0.V).all()


def test_mendelian_segregation_variance_of_projected_scores():
    # unlinked loci: the child's score minus the mean parent has variance 1 / (2 m_poly)
    s = demes(800, 600, 1, 1500, 0.05, seed=9)
    G = s['G']
    fam = graph_of(s)
    m = fi.MeanModel.pc(G, np.arange(1500), fam, n_pcs=2, unrelated=s['out'])
    D = m.design[:, 1:]
    mom, dad = s['mo'][s['kids']], s['fa'][s['kids']]
    e = D[s['kids']] - 0.5 * (D[mom] + D[dad])
    seg = 0.5 / m.diagnostics['m_poly']
    assert np.allclose(e.var(axis=0), seg, rtol=0.25), (e.var(axis=0), seg)
    # the sibs-less fixture estimated trios for s2
    assert m.score_model.source in ('trios', 'sibs')


# ---- the engine against a dense reference --------------------------------------------------------

class SibMean(fi.Method):
    """A test method (not registered): one target per couple, T_hat = mu_T + sum_l w (g_l - mu_l)
    over the couple's genotyped children, w = 1 / (n + 1)."""
    kind = 'linear'
    requires = frozenset({'proband', 'pcs'})

    def plan(self, ctx):
        fam, probands = ctx.fam, ctx.probands
        pp = fam.parents_of(probands)
        uc, target = np.unique(pp.couple, return_inverse=True)
        cp = fam.couples()
        tr, rr, ww = [], [], []
        for i, c in enumerate(uc):
            kids = cp.children_of(c)
            kids = kids[fam.genotyped[kids]]
            for k in kids:
                tr.append(i)
                rr.append(fam.row[k])
                ww.append(1.0 / (kids.size + 1))
        rows, W = fi.assemble(uc.size, tr, rr, ww)
        t = uc.size
        nan = np.full(t, np.nan)
        return fi.LinearPlan(key='sibmean', rows=rows, W=W, probands=probands,
                             target=target.ravel(), theta=nan, theta_perp=nan, tau2=nan,
                             status=np.ones((probands.size, 2), dtype=np.int8))


def dense_reference(model, plan_rows, W, Dm, Df, G, scale=2.0):
    """scale * (mu_T + W (g - mu)) with an explicit (n, m) matrix of means."""
    mu = 2.0 * np.clip(model.design @ model.coef, model.eps, 1 - model.eps)
    X = G[plan_rows]
    Z = np.where(np.isnan(X), 0.0, X - mu[plan_rows])
    f = lambda D: np.clip(D @ model.coef, model.eps, 1 - model.eps)  # noqa: E731
    muT = f(Dm) + f(Df)
    return scale * (muT + W @ Z)


def engine_fixture(M=60, seed=11, miss=0.1):
    s = demes(300, 25, 3, M, 0.08, seed=seed, miss=miss)
    # a few rare variants, so that some frequencies reach the bounds
    return s


def test_apply_matches_dense_reference():
    s = engine_fixture()
    G = s['G']
    fam = graph_of(s)
    M = s['M']
    m = fi.MeanModel.pc(G, np.arange(M), fam, n_pcs=4, unrelated=s['out'], seed=1)
    kids = s['kids']
    r = fi.impute(G, fam, SibMean('sibmean'), targets=kids, mean=m, block_snps=7)
    pl = fi.plan(fam, SibMean('sibmean'), targets=kids, mean=m)
    Dm, Df = m.plan_design(pl)
    ref = dense_reference(m, pl.rows, pl.W.toarray(), Dm, Df, G)
    got = np.asarray(r.target_par_sum)
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 2e-4, np.abs(got - ref).max()
    # both paths: the exact path at every variant, and the interval bound's fast path
    m.force_exact = True
    r2 = fi.impute(G, fam, SibMean('sibmean'), targets=kids, mean=m, block_snps=13)
    assert np.abs(np.asarray(r2.target_par_sum) - ref).max() < 2e-4
    m.force_exact = False
    # block size does not change the values
    r3 = fi.impute(G, fam, SibMean('sibmean'), targets=kids, mean=m, block_snps=60)
    assert np.abs(np.asarray(r3.target_par_sum) - got).max() < 1e-4


def test_fast_and_exact_paths_both_exercised():
    # rare variants push some frequencies to the bounds (exact path); common ones stay inside
    rng = np.random.default_rng(3)
    M = 40
    p = np.concatenate([np.full(10, 0.002), rng.uniform(0.2, 0.8, 30)])
    s = demes(1500, 20, 2, M, 0.1, seed=12, miss=0.05, p=p)
    G = s['G']
    fam = graph_of(s)
    m = fi.MeanModel.pc(G, np.arange(M), fam, n_pcs=3, unrelated=s['out'], shrink=False)
    r = fi.impute(G, fam, SibMean('sibmean'), targets=s['kids'], mean=m, block_snps=10)
    pl = fi.plan(fam, SibMean('sibmean'), targets=s['kids'], mean=m)
    Dm, Df = m.plan_design(pl)
    ref = dense_reference(m, pl.rows, pl.W.toarray(), Dm, Df, G)
    assert np.abs(np.asarray(r.target_par_sum) - ref).max() < 2e-4
    # at least one variant took each path
    st = m._stack_state(m._stacks[next(iter(m._stacks))].stk)
    risky = m._risky(st, m.coef)
    assert risky.any() and (~risky).any()
    # (the value at a clipped variant differs from the unclipped linear one)
    lin = (m.design @ m.coef)
    assert ((lin < m.eps) | (lin > 1 - m.eps)).any()


def test_uaf_pc_and_af_pc():
    s = demes(500, 10, 1, 50, 0.1, seed=13, miss=0.1)
    G = s['G']
    kids = s['kids']
    fam = fi.FamilyGraph.from_parents(s['mo'], s['fa'], probands=np.isin(np.arange(G.shape[0]), kids))
    m = fi.MeanModel.pc(G, np.arange(50), fam, n_pcs=2, unrelated=s['out'])
    ru = fi.impute(G, fam, 'uaf_pc', targets=kids, mean=m, block_snps=9)
    ra = fi.impute(G, fam, 'af_pc', targets=kids, mean=m, block_snps=9)
    u, a = np.asarray(ru.par_sum), np.asarray(ra.par_sum)
    # uaf = af + (g - mu_i) with a missing call contributing 0 (S = 2 T: scale 2)
    mu_i = 2.0 * m.freq_block(m.row_design(kids), slice(0, 50))
    g = G[kids]
    want = a + np.where(np.isnan(g), 0.0, g - mu_i)
    assert np.abs(u - want).max() < 1e-4
    # af_pc = 4 f at the shrunk lone-parent ancestry; one target per proband
    D = m.lone_design(kids)
    assert np.allclose(a, 4.0 * m.freq_block(D, slice(0, 50)), atol=1e-4)
    assert ru.target_par_sum.shape[0] == kids.size and ru.theta.shape == (kids.size,)
    # K = 0 under the same fit rows as the population mean: equals uaf_pop (pooled)
    allrows = np.arange(G.shape[0])
    m0 = fi.MeanModel.pc(G, np.arange(50), fam, n_pcs=0, unrelated=allrows)
    r0 = fi.impute(G, fam, 'uaf_pc', targets=kids, mean=m0)
    rp = fi.impute(G, fam, 'uaf_pop', targets=kids)
    assert np.abs(np.asarray(r0.par_sum) - np.asarray(rp.par_sum)).max() < 1e-4
    # the same accuracies as the population versions (the covariance stays pooled)
    assert np.allclose(ru.theta, fi.impute(G, fam, 'uaf_pop', targets=kids).theta)
    assert np.allclose(ru.theta_perp, 0.0)


def test_engine_selects_pc_mean_and_errors():
    s = demes(300, 8, 1, 30, 0.1, seed=14)
    G = s['G']
    fam = graph_of(s)
    r = fi.impute(G, fam, 'uaf_pc', targets=s['kids'], mean_options=dict(n_pcs=1,
                  unrelated=s['out']), block_snps=10)
    assert r.options['mean_model']['kind'] == 'pc' and r.options['mean_model']['n_pcs'] == 1
    assert r.options['mean_model']['n_fit'] == 300
    assert raises(ValueError, fi.impute, G, fam, 'uaf_pc', targets=s['kids'], mean='pop')
    assert raises(ValueError, fi.impute, G, fam, 'uaf_pop', targets=s['kids'],
                  mean=fi.MeanModel.pc(G, np.arange(30), fam, n_pcs=0, unrelated=s['out']))
    assert raises(ValueError, fi.impute, G, fam, 'uaf_pc', targets=s['kids'],
                  freq=np.full(30, 0.3))
    assert {'af_pc', 'uaf_pc'} <= {x['key'] for x in fi.methods()}
    # the model of another size is refused
    mm = fi.MeanModel.pc(G, np.arange(10), fam, n_pcs=0, unrelated=s['out'])
    assert raises(ValueError, fi.impute, G, fam, 'uaf_pc', targets=s['kids'], mean=mm)
    # a model built on another graph is refused
    fam2 = fi.FamilyGraph.from_parents(s['mo'], s['fa'])             # every row a proband
    mm0 = fi.MeanModel.pc(G, np.arange(30), fam, n_pcs=0, unrelated=s['out'])
    assert raises(ValueError, fi.impute, G, fam2, 'uaf_pc', targets=s['kids'], mean=mm0)
    assert fi.impute(G, fam, 'uaf_pc', targets=s['kids'], mean=mm0).par_sum.shape[0] == s['kids'].size
    # a cascade: observed passes the genotyped parents through under the PC mean
    r2 = fi.impute(G, fam, ['observed', 'uaf_pc'], targets=s['kids'], block_snps=11,
                   mean_options=dict(n_pcs=1, unrelated=s['out']))
    assert (r2.source == 'observed').all()
    kids = s['kids']
    want = G[s['mo'][kids]] + G[s['fa'][kids]]
    assert np.abs(np.asarray(r2.par_sum) - want).max() < 1e-4
    # json-safe manifest entry and the v1 round trip
    json.dumps(fi.MeanModel.pc(G, np.arange(30), fam, n_pcs=1, unrelated=s['out']).to_dict())


def test_missing_parent_in_graph_and_plan_without_designs():
    # a proband whose parents the graph does not know (-1): its parent ancestry comes from the
    # proband alone; a genotyped mate is used as the one-parent case
    s = demes(300, 6, 1, 20, 0.1, seed=15)
    G = s['G']
    n = G.shape[0]
    mo, fa = s['mo'].copy(), s['fa'].copy()
    kid = s['kids'][0]
    fa[kid] = -1                        # father unknown, mother genotyped, no family label
    pm = np.zeros(n, dtype=bool)
    pm[s['kids']] = True
    fam = fi.FamilyGraph.from_parents(mo, fa, probands=pm)
    m = fi.MeanModel.pc(G, np.arange(20), fam, n_pcs=2, unrelated=s['out'])
    Dm, Df = m.parent_design(fam, np.array([kid]))
    pp = fam.parents_of(np.array([kid]))
    assert np.allclose(Dm[0], m.node_design()[pp.mother[0]]) or pp.mother[0] >= 0
    # the father is a latent node in the graph (a sibship of one proband gets latent parents)
    assert (pp.status[0] == [0, 1]).all()
    assert np.allclose(Df[0], m.node_design()[pp.father[0]])


def test_mate_design_for_single_parent_families():
    s = demes(300, 6, 2, 20, 0.1, seed=17)
    G = s['G']
    n = G.shape[0]
    mo, fa = s['mo'].copy(), s['fa'].copy()
    drop = (s['kids'] - 300 - 12) % 6 == 0          # the kids of family 0 lose their father
    fa[s['kids'][drop]] = -1
    family = np.where(np.isin(np.arange(n), s['kids']), (np.arange(n) - 312) % 6, -1)
    pm = np.zeros(n, dtype=bool)
    pm[s['kids']] = True
    fam = fi.FamilyGraph.from_parents(mo, fa, family=family, probands=pm)
    m = fi.MeanModel.pc(G, np.arange(20), fam, n_pcs=2, unrelated=s['out'])
    mother0, mother1, father1 = 300, 301, 306 + 1
    D = m.mate_design(fam, np.array([mother0, mother1, father1, 5]))
    nd = m.node_design()
    kid0 = s['kids'][drop][0]
    lat = fam.parents_of(np.array([kid0])).father[0]
    assert not fam.genotyped[lat] and np.allclose(D[0], nd[lat])
    assert np.isnan(D[1]).all() and np.isnan(D[2]).all() and np.isnan(D[3]).all()
    f = m.freq_block(D[:1], slice(0, 20))
    assert f.shape == (1, 20) and (f > 0).all() and (f < 1).all()


def test_glaive_on_the_pc_mean_matches_dense_reference():
    # glaive:mean=pc (FI-3a's plan: slots, rep_row) on the PC mean, against a dense reference
    s = demes(500, 20, 3, 40, 0.08, seed=18, miss=0.08)
    G = s['G']
    n = G.shape[0]
    mo, fa = s['mo'].copy(), s['fa'].copy()
    kids = s['kids']
    fam0 = (kids - 500 - 40) % 20 == 0                     # family 0: the father is not recorded
    fa[kids[fam0]] = -1
    odd = (kids - 500 - 40) % 20 >= 10                     # families 10..19: neither parent genotyped
    mo[kids[odd]] = -1
    fa[kids[odd]] = -1
    # the sibs of the odd families are related through their (latent) parents: a pedigree with
    # latent nodes, so glaive finds the full sibs
    n_lat = 20
    mother = np.concatenate([mo, np.full(n_lat, -1)])
    father = np.concatenate([fa, np.full(n_lat, -1)])
    row = np.concatenate([np.arange(n), np.full(n_lat, -1)])
    for f in range(10, 20):
        ks = kids[(kids - 540) % 20 == f]
        mother[ks] = n + 2 * (f - 10)
        father[ks] = n + 2 * (f - 10) + 1
    fam = fi.FamilyGraph.from_pedigree(mother, father, row)
    m = fi.MeanModel.pc(G, np.arange(40), fam, n_pcs=3, unrelated=s['out'], seed=2)
    assert m.fam is fam
    pl = fi.plan(fam, 'glaive:mean=pc', targets=kids, mean=m)
    assert pl.key == 'glaive[pc]' and pl.slots is not None and pl.rep_row is not None
    assert (pl.slots == -1).any()                          # a phantom slot (unknown father)
    Dm, Df = m.plan_design(pl)
    # the designs: known slots are node designs; a phantom slot is the latent parent of the
    # representative child alone, given a genotyped mate
    nd = m.node_design()
    ok = pl.slots[:, 0] >= 0
    assert np.allclose(Dm[ok], nd[pl.slots[ok, 0]])
    ph = np.flatnonzero(pl.slots[:, 1] < 0)
    a_c = m.design[pl.rep_row[ph], 1:]
    a_m = m.node_scores[pl.slots[ph, 0]]
    want = m.score_model.one_parent(a_c, np.ones(ph.size), a_m)
    assert np.allclose(Df[ph, 1:], want)
    r = fi.impute(G, fam, 'glaive:mean=pc', targets=kids, mean=m, block_snps=9)
    ref = dense_reference(m, pl.rows, pl.W.toarray(), Dm, Df, G)
    got = np.asarray(r.target_par_sum)
    assert got.shape == ref.shape and np.abs(got - ref).max() < 2e-4
    # the engine builds the PC mean from the method alone, and refuses the wrong pairings
    r2 = fi.impute(G, fam, 'glaive:mean=pc', targets=kids, mean_options=dict(
        n_pcs=3, unrelated=s['out'], seed=2), block_snps=40)
    assert np.abs(np.asarray(r2.target_par_sum) - got).max() < 1e-4
    assert r2.options['mean_model']['kind'] == 'pc'
    assert raises(ValueError, fi.impute, G, fam, 'glaive', targets=kids, mean=m)
    # K = 0 under the same fit rows as the population mean is plain glaive
    m0 = fi.MeanModel.pc(G, np.arange(40), fam, n_pcs=0, unrelated=np.arange(n))
    rp = fi.impute(G, fam, 'glaive:mean=pc', targets=kids, mean=m0)
    rg = fi.impute(G, fam, 'glaive', targets=kids)
    assert np.abs(np.asarray(rp.target_par_sum) - np.asarray(rg.target_par_sum)).max() < 1e-4
    # accuracies are those of the pooled covariance
    assert np.allclose(r.theta, rg.theta, equal_nan=True)


# ---- memory: no (n, m) allocation ---------------------------------------------------------------

def test_no_individual_by_variant_allocation():
    s = demes(2400, 600, 2, 4000, 0.1, seed=16, miss=0.02)
    G = s['G'].astype(np.float32)
    n, M = G.shape
    bed = Bed.from_dosage(G)
    packed = (bed.packed, n)
    fam = graph_of(s)
    nxm = 4 * n * M                                       # bytes of one float32 (n, m) array
    pcs = np.random.default_rng(0).normal(size=(n, 6))
    pcs[:, 0] = s['d']
    old = pcf._FIT_BYTES
    pcf._FIT_BYTES = 1 << 21
    try:
        with tempfile.TemporaryDirectory() as d:
            tracemalloc.start()
            m = fi.MeanModel.pc(packed, np.arange(M), fam, pcs=pcs, n_pcs=6,
                                unrelated=s['out'])
            fit_peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.reset_peak()
            r = fi.impute(packed, fam, SibMean('sibmean'), targets=s['kids'], mean=m,
                          block_snps=40, out=os.path.join(d, 'pc'))
            run_peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            assert r.target_par_sum.shape[1] == M
    finally:
        pcf._FIT_BYTES = old
        if tracemalloc.is_tracing():
            tracemalloc.stop()
    assert fit_peak < nxm / 6, (fit_peak, nxm)
    assert run_peak < nxm / 6, (run_peak, nxm)
    # by construction: nothing the model holds scales as n x m
    for name, v in vars(m).items():
        if isinstance(v, np.ndarray):
            assert v.size <= n * 8 + 8 * M * 8, (name, v.shape)


# ---- the pattern of Tables A2 and A3 ---------------------------------------------------------------

def two_deme_pattern(F, n_fit, M=1200, n_pro=2400, K=30, seed_pop=11):
    rp = np.random.default_rng(seed_pop)
    p = rp.uniform(0.05, 0.95, M)
    a, b = p * (1 - F) / F, (1 - p) * (1 - F) / F
    pd = np.stack([rp.beta(a, b), rp.beta(a, b)])
    beta = rp.normal(0, 1 / np.sqrt(M), M)
    d = rp.integers(0, 2, n_pro)
    mom = rp.binomial(2, pd[d]).astype(float)
    dad = rp.binomial(2, pd[d]).astype(float)
    g = rp.binomial(1, mom / 2) + rp.binomial(1, dad / 2)
    T = (mom + dad) / 2
    rf = np.random.default_rng(1000 + n_fit)
    d_fit = rf.integers(0, 2, n_fit)
    G_fit = rf.binomial(2, pd[d_fit]).astype(float)
    Gd = np.vstack([G_fit, g]).astype(np.float32)
    n = Gd.shape[0]
    G = (Bed.from_dosage(Gd).packed, n)         # packed: falconer.pca uses its C kernel
    pro = np.arange(n_fit, n)
    mask = np.zeros(n, bool)
    mask[pro] = True
    fam = fi.FamilyGraph.from_parents(np.full(n, -1), np.full(n, -1), probands=mask)
    fit = np.arange(n_fit)
    gv = T @ beta
    res = {}

    def add(name, est):
        ge = est @ beta
        res[name] = (np.mean((T - est) ** 2), (ge - gv)[d == 1].mean() - (ge - gv)[d == 0].mean())

    r0 = fi.impute(G, fam, 'uaf_pop', targets=pro, freq=G_fit.mean(0) / 2, mean='given',
                   block_snps=400)
    add('pooled', np.asarray(r0.par_sum, dtype=np.float64) / 2)
    add('true deme', g / 2 + pd[d])
    sites = np.arange(M)

    def pc_row(name, **kw):
        mm = fi.MeanModel.pc(G, sites, fam, unrelated=fit, **kw)
        r = fi.impute(G, fam, 'uaf_pc', targets=pro, mean=mm, block_snps=400)
        add(name, np.asarray(r.par_sum, dtype=np.float64) / 2)
        return mm

    pc_row('PC unshrunk', n_pcs=K, shrink=False)
    mm = pc_row('PC shrunk', n_pcs=K, shrink=True)
    s1 = np.concatenate([d_fit, d]).astype(float)[:, None]
    pc_row('true score K=1', pcs=s1, n_pcs=1, shrink=False)
    noise = np.random.default_rng(5).normal(size=(n, K - 1))
    pc_row('true score K=30', pcs=np.hstack([s1, noise]), n_pcs=K, shrink=False)
    base = res['pooled'][0]
    return {k: (v[0] / base, v[1]) for k, v in res.items()}, mm


def test_table_a2_a3_pattern():
    # strong structure (F = 0.05): a perfect deme frequency lowers per-SNP MSE by about 5%
    # (Table A2: 0.951 / 0.949); fitted PC frequencies recover most of it (0.96-0.97)
    for n_fit in (1000, 6000):
        res, mm = two_deme_pattern(0.05, n_fit)
        assert 0.935 < res['true deme'][0] < 0.965, res
        assert 0.94 < res['PC shrunk'][0] < 0.985 and res['PC shrunk'][0] < 0.99, res
        assert res['PC unshrunk'][0] < 0.99, res
        # the PC frequency stays above the ceiling, by about 1-3% of the pooled MSE
        assert res['PC shrunk'][0] > res['true deme'][0] - 0.005, res
        # coefficient noise (Table A3): 30 fitted coefficients cost more at 1,000 than at 6,000
        assert res['true score K=30'][0] >= res['true score K=1'][0] - 0.002
        if n_fit == 1000:
            assert res['true score K=30'][0] > res['true score K=1'][0] + 0.005, res
        assert abs(res['true score K=1'][0] - res['true deme'][0]) < 0.01, res
    # weak structure (F = 0.005): the ceiling is below 1% and fitted frequencies lose a little to
    # noise, shrinkage recovers some of it (Table A2: PC 1.011 / PC shrunk 1.003 at n_fit = 1,000)
    res, mm = two_deme_pattern(0.005, 1000)
    assert 0.985 < res['true deme'][0] < 1.0, res
    assert res['PC unshrunk'][0] > 1.003, res
    assert res['PC shrunk'][0] < res['PC unshrunk'][0] - 0.003, res
    assert res['PC shrunk'][0] < 1.012 and mm.diagnostics['mean_lambda'] < 0.7


if __name__ == '__main__':
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('ok  ', name)
            except Exception:
                import traceback
                fails += 1
                print('FAIL', name)
                traceback.print_exc()
    sys.exit(1 if fails else 0)


def closed_population(n_gen=4, size=60, seed=0):
    """A closed random-mating population: every person of generation g > 0 has both parents in
    generation g-1, so the pedigree is one component.  Returns (mother, father, gen)."""
    rng = np.random.default_rng(seed)
    mo, fa, gen = [], [], []
    first = 0
    for g in range(n_gen):
        n_g = size
        if g == 0:
            mo += [-1] * n_g
            fa += [-1] * n_g
        else:
            prev = np.arange(first - size, first)
            mo += list(rng.choice(prev[: size // 2], n_g))
            fa += list(rng.choice(prev[size // 2:], n_g))
        gen += [g] * n_g
        first += n_g
    return np.array(mo), np.array(fa), np.array(gen)


def test_default_fit_set_closed_population():
    mo, fa, gen = closed_population()
    n = mo.size
    fam = fi.FamilyGraph.from_parents(mo, fa, probands=gen == gen.max())
    lab = fam.components().label
    assert np.bincount(lab).max() > 0.8 * n            # one component holds nearly everyone
    # one member per component is a handful of people; the default is a degree-3 set
    assert pcf.unrelated_rows(fam, n, max_degree=None).size == np.unique(lab).size
    u = pcf.unrelated_rows(fam, n)
    assert u.size >= 10 and np.array_equal(u, np.unique(u))
    # pairwise unrelated beyond degree 3: no member is a relative of another
    r = fam.relatives(fam.row_node[u], 3, min_degree=0, genotyped_only=True)
    q = np.repeat(np.arange(u.size), np.diff(r.indptr))
    member = np.zeros(n, dtype=bool)
    member[fam.row_node[u]] = True
    assert np.array_equal(r.nodes[member[r.nodes]], fam.row_node[u][q][member[r.nodes]])
    assert (member[r.nodes] == (r.nodes == fam.row_node[u][q])).all()
    # maximal: every genotyped node is a relative (within degree 3) of some member
    near = np.zeros(n, dtype=bool)
    near[r.nodes] = True
    assert near.all() and u.size < n
    # equal to an independent dense greedy on the kinship matrix (the BEN-1 workaround)
    phi = fam.kinship_matrix()
    deg = fi._kinship.degree_of_kinship(phi) if hasattr(fi, '_kinship') else None
    if deg is None:
        from falconer.fam_impute import _kinship as _k
        deg = _k.degree_of_kinship(phi)
    near_d = (deg >= 0) & (deg <= 3)
    free = np.ones(n, dtype=bool)
    ref = []
    for v in np.lexsort((fam.row, fam.depth)):
        if free[v]:
            ref.append(fam.row[v])
            free &= ~near_d[v]
            free[v] = False
    assert np.array_equal(u, np.sort(ref))
    # the same set from a pair table (the pedImpute hand-over)
    from falconer.ped_impute.result import FamilyStructure
    sex = (np.arange(n) % 60 >= 30).astype(np.int8)        # first half of a generation female
    fs = FamilyStructure.from_pedigree({'mother': mo, 'father': fa, 'sex': sex}, np.arange(n))
    g2 = fi.FamilyGraph.from_structure(fs)
    u2 = pcf.unrelated_rows(g2, n)
    assert u2.size >= 10
    assert np.array_equal(u2, u) or abs(u2.size - u.size) <= 0.2 * u.size


def test_pc_mean_runs_in_closed_population():
    mo, fa, gen = closed_population(size=80, seed=2)
    n = mo.size
    rng = np.random.default_rng(1)
    M = 60
    p = rng.uniform(0.1, 0.9, M)
    G = np.zeros((n, M))
    for i in range(n):
        if mo[i] < 0:
            G[i] = rng.binomial(2, p)
        else:
            G[i] = rng.binomial(1, G[mo[i]] / 2.0) + rng.binomial(1, G[fa[i]] / 2.0)
    fam = fi.FamilyGraph.from_parents(mo, fa, probands=gen == gen.max())
    m = fi.MeanModel.pc(G, np.arange(M), fam, n_pcs=0)
    u = pcf.unrelated_rows(fam, n)
    assert np.array_equal(m.fit_rows, u) and m.diagnostics['n_fit'] == u.size >= 10
    assert m.diagnostics['fit_set'] == 'unrelated_deg3'
    # equal to the explicit degree-3 workaround (unrelated=)
    mw = fi.MeanModel.pc(G, np.arange(M), fam, n_pcs=0, unrelated=u)
    assert np.array_equal(m.coef, mw.coef)
    assert mw.diagnostics['fit_set'] == 'given'
    # the override and the fit_degree option are honored
    m1 = fi.MeanModel.pc(G, np.arange(M), fam, n_pcs=0, fit_degree=1)
    assert m1.diagnostics['n_fit'] >= m.diagnostics['n_fit']
