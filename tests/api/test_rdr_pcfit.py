#!/usr/bin/env python3
"""The PC fit set of a within-family PC analysis (decision D-0105): the PCA is fitted without the
probands and their descendants and everyone is projected (`falconer.rdr.pc_fit_rows`,
`proband_pcs`); the sib-pair segregation variance uses only sibs neither in the fit set nor
with a descendant there (`segregation_rows`, `segregation_var_sibs`); the PC mean model's own
segregation variance does the same (`MeanModel.pc(clean_segregation=True)`).  Simulated data only.

    python3 tests/api/test_rdr_pcfit.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer import pca as _pca  # noqa: E402
from falconer import rdr  # noqa: E402
from falconer.fam_impute import _pcfreq as pcf  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def three_generations():
    """Rows 0-5 founders (couples 0x1, 2x3, 4x5); rows 6-11 their children (6, 7 of 0x1; 8, 9
    of 2x3; 10, 11 of 4x5); rows 12-13 children of 6 x 8; row 14 child of 13 x 10 (and so a
    great-grandchild of 0 to 5); rows 15-19 outside the pedigree."""
    n = 20
    mo, fa = np.full(n, -1), np.full(n, -1)
    for r, (m, f) in {6: (0, 1), 7: (0, 1), 8: (2, 3), 9: (2, 3), 10: (4, 5), 11: (4, 5),
                      12: (6, 8), 13: (6, 8), 14: (13, 10)}.items():
        mo[r], fa[r] = m, f
    return fi.FamilyGraph.from_parents(mo, fa, probands=mo >= 0)


def test_excluded_rows_are_probands_and_descendants():
    fam = three_generations()
    ex = pcf.excluded_rows(fam, [6, 10], 20)
    assert set(np.flatnonzero(ex)) == {6, 10, 12, 13, 14}
    # parents, siblings and people outside are not excluded
    assert not ex[[0, 1, 7, 8, 9, 11, 15]].any()
    # rows past the graph are allowed as exclusions of their own
    assert set(np.flatnonzero(pcf.excluded_rows(fam, [17], 20))) == {17}
    # in-sample nodes: the fit rows and their ancestors
    bad = pcf.in_sample_nodes(fam, [14])
    rows_bad = {int(fam.row[v]) for v in np.flatnonzero(bad) if fam.row[v] >= 0}
    assert rows_bad == {14, 13, 10, 6, 8, 0, 1, 2, 3, 4, 5}


def test_pc_fit_rows_leave_out_probands():
    fam = three_generations()
    pro = np.array([6, 8, 10])
    fit = rdr.pc_fit_rows(fam, pro)
    ex = pcf.excluded_rows(fam, pro, fam.n_rows)
    assert fit.size and not ex[fit].any()
    old = rdr.pc_fit_rows(fam, pro, exclude_probands=False)
    assert np.array_equal(old, pcf.unrelated_rows(fam, fam.n_rows))
    # segregation rows: neither in the fit set nor with a descendant in it
    ok = rdr.segregation_rows(fam, [12, 15])
    assert not ok[[12, 15, 6, 8, 0, 1, 2, 3]].any() and ok[[13, 14, 7, 9, 10, 16]].all()


def demes_with_sibs(n_out=300, n_fam=400, n_kids=3, M=1500, F=0.05, seed=4):
    """Two Balding-Nichols demes, unlinked SNPs: n_out unrelated outsiders, n_fam genotyped
    couples, n_kids children each.  Returns (G, mo, fa, kids (n_fam, n_kids) rows)."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, M)
    a, b = p * (1 - F) / F, (1 - p) * (1 - F) / F
    pd = np.clip(np.stack([rng.beta(a, b), rng.beta(a, b)]), 1e-3, 1 - 1e-3)
    d_out, d_fam = rng.integers(0, 2, n_out), rng.integers(0, 2, n_fam)
    gm = rng.binomial(2, pd[d_fam]).astype(np.float64)
    gf = rng.binomial(2, pd[d_fam]).astype(np.float64)
    rows = [rng.binomial(2, pd[d_out]).astype(np.float64), gm, gf]
    for _ in range(n_kids):
        rows.append((rng.binomial(1, gm / 2) + rng.binomial(1, gf / 2)).astype(np.float64))
    G = np.vstack(rows)
    n = G.shape[0]
    mo, fa = np.full(n, -1), np.full(n, -1)
    kids = np.zeros((n_fam, n_kids), dtype=np.int64)
    for k in range(n_kids):
        s = n_out + 2 * n_fam + k * n_fam
        kids[:, k] = np.arange(s, s + n_fam)
        mo[s:s + n_fam] = n_out + np.arange(n_fam)
        fa[s:s + n_fam] = n_out + n_fam + np.arange(n_fam)
    return G, mo, fa, kids


def test_proband_pcs_project_everyone_and_leave_out_probands():
    G, mo, fa, kids = demes_with_sibs(n_out=200, n_fam=150, n_kids=2, M=600)
    fam = fi.FamilyGraph.from_parents(mo, fa, probands=mo >= 0)
    pro = kids[:, 0]
    r = rdr.proband_pcs(G, fam, pro, k=4)
    ex = pcf.excluded_rows(fam, pro, G.shape[0])
    assert r.exclude_probands and r.n_excluded == int(ex.sum()) and not ex[r.fit_rows].any()
    assert np.array_equal(r.rows, pro) and r.scores.shape == (pro.size, 4)
    # the scores are projections onto the fit (as the parents' are)
    assert np.allclose(r.scores, r.pca.project(G[pro]), atol=1e-5)
    mid = rdr.parental_pcs(r.pca, G[mo[pro]] + G[fa[pro]])
    assert mid.shape == r.scores.shape
    # the earlier behavior: probands may sit in the fit set (here a fit set given with them)
    fit_old = np.concatenate([np.arange(200), pro[:100]])
    assert raises(ValueError, rdr.proband_pcs, G, fam, pro, 4, fit_rows=fit_old)
    r0 = rdr.proband_pcs(G, fam, pro, k=4, fit_rows=fit_old, exclude_probands=False)
    assert r0.n_excluded == 0 and np.isin(pro, r0.fit_rows).sum() == 100
    # a proband in the fit set gets its in-sample score (projection reproduces it)
    pos = np.searchsorted(r0.fit_rows, pro[:100])
    assert np.allclose(r0.scores[:100], np.asarray(r0.pca.scores)[pos], atol=1e-5)
    # rows= scores other rows on the same fit
    r2 = rdr.proband_pcs(G, fam, pro, k=4, rows=np.arange(10))
    assert r2.scores.shape == (10, 4)


def test_segregation_var_sibs_formula_and_mask():
    rng = np.random.default_rng(1)
    C = rng.normal(size=(9, 2))
    lab = np.array([0, 0, 1, 1, 1, 2, -1, 3, 3])
    V, df = rdr.segregation_var_sibs(C, lab)
    want = np.zeros((2, 2))
    for g in (0, 1, 3):
        x = C[lab == g]
        d = x - x.mean(0)
        want += d.T @ d
    assert df == 1 + 2 + 1 and np.allclose(V, want / 4)
    # a pair reduces to (C1 - C2)(C1 - C2)' / 2
    V2, df2 = rdr.segregation_var_sibs(C[:2], lab[:2])
    d = C[0] - C[1]
    assert df2 == 1 and np.allclose(V2, np.outer(d, d) / 2)
    use = np.ones(9, dtype=bool)
    use[[2, 7]] = False
    V3, df3 = rdr.segregation_var_sibs(C, lab, usable=use)
    assert df3 == 1 + 1 + 0
    V4, df4 = rdr.segregation_var_sibs(C, np.full(9, -1))
    assert df4 == 0 and np.isnan(V4).all()
    assert raises(ValueError, rdr.segregation_var_sibs, C, lab[:5])
    # sibship labels from the graph
    fam = three_generations()
    sl = rdr.sibship_labels(fam, [6, 7, 8, 12, 13, 0, 15])
    assert sl[0] == sl[1] >= 0 and sl[3] == sl[4] >= 0 and sl[2] != sl[0]
    assert sl[5] == -1 and sl[6] == -1


def test_clean_sibs_give_the_mendelian_segregation_variance():
    # one sib per family in the fit set: the in-sample sibs inflate Var(C1 - C2)/2 along the
    # weak PCs; the clean sibs give 1 / (2 m_poly) (unlinked SNPs)
    G, mo, fa, kids = demes_with_sibs()
    n = G.shape[0]
    fam = fi.FamilyGraph.from_parents(mo, fa, probands=mo >= 0)
    fit = np.sort(np.concatenate([np.arange(300), kids[:, 0]]))
    res = _pca.pca(G, k=6, individuals=fit)
    sib_rows = kids.ravel()
    C = res.project(G[sib_rows])
    lab = rdr.sibship_labels(fam, sib_rows)
    seg = 0.5 / res.n_sites
    V_all, _ = rdr.segregation_var_sibs(C, lab)
    use = rdr.segregation_rows(fam, fit)[sib_rows]
    assert use.sum() == 2 * kids.shape[0]
    V_cl, df = rdr.segregation_var_sibs(C, lab, usable=use)
    assert df == kids.shape[0]
    assert np.allclose(np.diag(V_cl), seg, rtol=0.25), (np.diag(V_cl), seg)
    assert (np.diag(V_all)[1:] > 1.3 * seg).all(), (np.diag(V_all), seg)
    # the PC mean model's latent-parent segregation variance, the same way
    m = fi.MeanModel.pc(G, np.arange(G.shape[1]), fam, n_pcs=6, unrelated=fit)
    m_old = fi.MeanModel.pc(G, np.arange(G.shape[1]), fam, n_pcs=6, unrelated=fit,
                            clean_segregation=False)
    seg_m = 0.5 / m.diagnostics['m_poly']
    assert m.score_model.counts['s2_units'] == 'clean' and m.diagnostics['clean_segregation']
    assert np.allclose(m.score_model.s2, seg_m, rtol=0.25), (m.score_model.s2, seg_m)
    assert m_old.score_model.counts['s2_units'] == 'all'
    assert (m_old.score_model.s2[1:] > 1.3 * seg_m).all(), (m_old.score_model.s2, seg_m)
    # MeanModel.pc(exclude=): the default fit set leaves those rows and descendants out
    pro = kids[:, 0]
    m_ex = fi.MeanModel.pc(G, np.arange(50), fam, n_pcs=2, exclude=pro)
    ex = pcf.excluded_rows(fam, pro, n)
    assert not ex[m_ex.fit_rows].any() and m_ex.diagnostics['excluded'] == int(ex.sum())


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)
