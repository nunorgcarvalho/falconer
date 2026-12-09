#!/usr/bin/env python3
"""falconer.rdr.fit(..., pc_within_family=...): the within_n estimator (opt-in, decision D-0111).
The direct PC effects come from exact within-family variation only (probands with exact
parents and sibship deviations), with a nuisance column N = C - P_hat - D_w.  Checks (simulated
data only):
  * with every proband's parents exact the fit is exactly the plain one;
  * HE's (a, b) and their covariance are the dense OLS ones on [1, P_hat, D_w, N], mapped;
  * over phenotype draws, with half the parents imputed from the proband alone (a pooled mean,
    so C - P_hat follows ancestry), an environment of the parents' ancestry leaks into
    pc_direct in the plain fit and not with pc_within_family, and a direct effect along ancestry
    is still recovered;
  * the units helper on a pedigree (sibships, D-0105 usable rows), the min_units error and
    input errors.

    python3 tests/api/test_rdr_within.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer import rdr  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def admixed_sibs(n_fam, n_kids, m, seed, fst=0.2):
    """An admixed sample of n_fam couples with n_kids children each (the probands): each parent
    has its own ancestry share between two sources, so the PCs segregate within families.
    Returns the RDR matrices of the probands (true parents), the probands' PCs C and mid-parent
    PCs P on the same axes, a direct ancestry score u of the probands, the parents' mean
    ancestry q, and the sibship label of each proband."""
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.2, 0.8, m)
    d = rng.normal(0, np.sqrt(fst * p0 * (1 - p0)), m)
    pa, pb = np.clip(p0 + d, 0.02, 0.98), np.clip(p0 - d, 0.02, 0.98)
    qm, qf = rng.uniform(0, 1, n_fam), rng.uniform(0, 1, n_fam)
    mo = rng.binomial(2, qm[:, None] * pa + (1 - qm[:, None]) * pb).astype(float)
    fa = rng.binomial(2, qf[:, None] * pa + (1 - qf[:, None]) * pb).astype(float)
    fam = np.repeat(np.arange(n_fam), n_kids)
    mo, fa, q = mo[fam], fa[fam], ((qm + qf) / 2)[fam]
    xo = (rng.binomial(1, mo / 2) + rng.binomial(1, fa / 2)).astype(float)
    g = mo + fa
    po, pp = xo.mean(0) / 2, g.mean(0) / 4
    sd = np.sqrt(2 * po * (1 - po))
    Zo = (xo - 2 * po) / sd
    Zp = (g - 4 * pp) / np.sqrt(2 * pp * (1 - pp))
    Ks = [Zo @ Zo.T / m, Zp @ Zp.T / (2 * m), (Zo @ Zp.T + Zp @ Zo.T) / (2 * m)]
    _, _, Vt = np.linalg.svd(Zo - Zo.mean(0), full_matrices=False)
    L = Vt.T / np.sqrt(m)
    C, P = Zo @ L, ((g / 2 - 2 * po) / sd) @ L
    u = Zo @ (pa - pb)
    return Ks, Zo, Zp, C, P, (u - u.mean()) / u.std(), q, fam


def test_all_exact_is_the_plain_fit():
    Ks, Zo, Zp, C, P, u, q, fam = admixed_sibs(150, 2, 300, 1)
    n = len(q)
    rng = np.random.default_rng(2)
    y = Zo @ rng.normal(0, np.sqrt(0.4 / 300), 300) + 0.3 * u + rng.normal(0, 0.7, n)
    wf = rdr.PCWithinFamilyUnits(exact=np.ones(n, bool), sibships=fam)
    for method, kw in (('he', {}), ('reml', dict(solver='direct', double=True))):
        r0 = rdr.fit(Ks, y, P[:, :3], direct_pcs=C[:, :3], method=method, **kw)
        r1 = rdr.fit(Ks, y, P[:, :3], direct_pcs=C[:, :3], method=method, pc_within_family=wf, **kw)
        for f in ('v_direct', 'v_direct_se', 'v_nondirect', 'v_nondirect_se', 'pc_direct',
                  'pc_direct_se', 'pc_var', 'pc_var_se', 'pc_seg_direct', 'pc_total'):
            assert getattr(r0, f) == getattr(r1, f), (method, f)
        np.testing.assert_array_equal(r0.pc_beta, r1.pc_beta)
        dg = r1.diagnostics['pc_within_family']
        assert dg['all_exact'] and dg['n_exact'] == n and dg['df'] == n
        assert any('fit is the plain one' in x for x in r1.messages)


def test_he_effects_are_the_mapped_ols():
    Ks, Zo, Zp, C, P, u, q, fam = admixed_sibs(150, 2, 300, 3)
    n, k = len(q), 2
    rng = np.random.default_rng(4)
    y = Zo @ rng.normal(0, np.sqrt(0.4 / 300), 300) + 0.3 * u + rng.normal(0, 0.7, n)
    C, P = C[:, :k], P[:, :k].copy()
    exact = fam % 3 == 0                               # a third of the families have parents
    sibs = np.where(fam % 3 == 1, fam, -1)             # a third are sibships without them
    P[~exact] = C[~exact] / 2                          # the rest: imputed from the proband alone
    wf = rdr.PCWithinFamilyUnits(exact=exact, sibships=sibs)
    r = rdr.fit(Ks, y, P, direct_pcs=C, method='he', pc_within_family=wf)
    Dw = np.zeros_like(C)
    Dw[exact] = C[exact] - P[exact]
    s = sibs >= 0
    for f in np.unique(sibs[s]):
        i = sibs == f
        Dw[i] = C[i] - C[i].mean(0)
    N = C - P - Dw
    A = np.column_stack([np.ones(n), P, Dw, N])
    Ai = np.linalg.inv(A.T @ A)
    b = Ai @ A.T @ y
    V = sum(r.var[j] * Ks[j] for j in range(3)) + r.var[3] * np.eye(n)
    Sb = (Ai @ A.T @ V @ A @ Ai)[1:, 1:]
    T = np.zeros((2 * k, 3 * k))
    T[:k, :k], T[:k, k:2 * k], T[k:, k:2 * k] = np.eye(k), -np.eye(k), np.eye(k)
    np.testing.assert_allclose(r.pc_beta, T @ b[1:], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(r.pc_beta_cov, T @ Sb @ T.T, rtol=1e-6, atol=1e-12)
    dg = r.diagnostics['pc_within_family']
    n_ex, n_sib = int(exact.sum()), int(s.sum())
    assert dg['n_exact'] == n_ex and dg['n_sib'] == n_sib and dg['df'] == n_ex + n_sib // 2
    # V_D: trios' D D' and the sibship deviations, pooled
    Vd = (Dw[exact].T @ Dw[exact] + Dw[s].T @ Dw[s]) / dg['df']
    np.testing.assert_allclose(np.array(dg['var_d']), Vd, rtol=1e-10)
    # pc_direct = b' Var(C) b - tr(Var(C) Cov(b)); it does not depend on V_D
    Cc = C - C.mean(0)
    Scc = Cc.T @ Cc / n
    bb, Sbb = r.pc_beta[k:], r.pc_beta_cov[k:, k:]
    assert abs(r.pc_direct - (bb @ Scc @ bb - np.trace(Scc @ Sbb))) < 1e-10
    # the parts add up: pc_direct + pc_var = pc_total; the deviation parts too
    assert abs(r.pc_direct + r.pc_var - r.pc_total) < 1e-10
    assert abs(r.pc_seg_direct + r.pc_seg_parental + r.pc_seg_cross - r.pc_total) < 1e-10
    # the standard error of pc_var includes the sampling variance of V_D
    parts0 = {k_: rdr._quad_variance(M_, r.pc_beta, r.pc_beta_cov)
              for k_, M_ in rdr.pc_part_matrices(
                  np.block([[Scc - Vd, Scc - Vd], [Scc - Vd, Scc]]), np.r_[[False] * k, [True] * k],
                  np.r_[[-1] * k, np.arange(k)]).items()}
    assert r.pc_var_se > parts0['nd'][1] and abs(r.pc_direct_se - parts0['dir'][1]) < 1e-12


def test_within_removes_the_leak():
    """Over phenotype draws (HE): half the families' parents are imputed from the proband alone
    (P_hat = C / 2, a pooled mean), so C - P_hat holds half the probands' ancestry.  An
    environment of the parents' ancestry then leaks into pc_direct in the plain fit; with
    pc_within_family it does not, and a direct effect along ancestry is still recovered."""
    n_fam, m, D = 250, 300, 100
    Ks, Zo, Zp, C, P, u, q, fam = admixed_sibs(n_fam, 2, m, 5)
    n, k = len(q), 2
    C, P = C[:, :k], P[:, :k].copy()
    exact = fam % 2 == 0
    sibs = np.where(~exact & (fam % 4 == 1), fam, -1)
    P[~exact] = C[~exact] / 2
    wf = rdr.PCWithinFamilyUnits(exact=exact, sibships=sibs)
    a = (q - q.mean()) / q.std()
    rng = np.random.default_rng(6)
    out = {}
    for lab, sd, se_ in (('env', 0.0, 0.15), ('direct', 0.1, 0.0)):
        res = {'plain': [], 'within': []}
        ses = []
        for _ in range(D):
            y = (Zo @ rng.normal(0, np.sqrt(0.4 / m), m) + Zp @ rng.normal(0, np.sqrt(0.1 / (2 * m)), m)
                 + np.sqrt(sd) * u + np.sqrt(se_) * a + rng.normal(0, np.sqrt(0.5 - sd - se_), n))
            res['plain'].append(rdr.fit(Ks, y, P, direct_pcs=C, method='he').pc_direct)
            rw = rdr.fit(Ks, y, P, direct_pcs=C, method='he', pc_within_family=wf)
            res['within'].append(rw.pc_direct)
            ses.append(rw.pc_direct_se)
        out[lab] = {k_: (np.mean(v), np.std(v) / np.sqrt(D), np.std(v)) for k_, v in res.items()}
        out[lab]['se'] = np.median(ses)
    mp, sp, _ = out['env']['plain']
    mw, sw, sdw = out['env']['within']
    assert mp > 4 * sp + 0.01, out                      # the plain fit leaks
    assert abs(mw) < 4 * sw + 0.005, out                # within_n does not
    md, sdd, _ = out['direct']['within']
    assert abs(md - 0.1) < 4 * sdd + 0.01, out          # and keeps the direct signal
    assert 0.6 < out['env']['se'] / sdw < 2.0, out      # its standard error is about right


def test_units_helper_and_errors():
    # rows 0-5 founders (couples 0x1, 2x3, 4x5); 6, 7 of 0x1; 8, 9 of 2x3; 10 of 4x5;
    # 11, 12 children of 6 x 8; 13-15 outside
    n = 16
    mo, fa = np.full(n, -1), np.full(n, -1)
    for r_, (m_, f_) in {6: (0, 1), 7: (0, 1), 8: (2, 3), 9: (2, 3), 10: (4, 5),
                         11: (6, 8), 12: (6, 8)}.items():
        mo[r_], fa[r_] = m_, f_
    fam = fi.FamilyGraph.from_parents(mo, fa, probands=mo >= 0)
    rows = np.array([6, 7, 8, 9, 10, 11, 12, 14])
    exact = np.array([0, 0, 0, 0, 1, 0, 0, 0], bool)
    wf = rdr.pc_within_family_units(fam, rows, exact)
    lab = wf.sibships
    assert lab[0] == lab[1] >= 0 and lab[2] == lab[3] >= 0 and lab[5] == lab[6] >= 0
    assert lab[0] != lab[2] and lab[7] == -1 and wf.usable is None and wf.min_units == 20
    # D-0105: a sib in the PC fit set (or with a descendant there) is not usable
    wf2 = rdr.pc_within_family_units(fam, rows, exact, fit_rows=np.array([7, 13]))
    assert not wf2.usable[1] and wf2.usable[[0, 2, 3, 4, 5, 6, 7]].all()
    wf3 = rdr.pc_within_family_units(fam, rows, exact, fit_rows=np.array([11]))
    assert not wf3.usable[[0, 2, 5]].any() and wf3.usable[[1, 3, 4, 6]].all()
    assert raises(ValueError, rdr.pc_within_family_units, fam, rows, exact[:-1])

    Ks, Zo, Zp, C, P, u, q, f = admixed_sibs(60, 2, 200, 7)
    nn = len(q)
    y = np.random.default_rng(8).standard_normal(nn)
    C, P = C[:, :2], P[:, :2]
    few = rdr.PCWithinFamilyUnits(exact=np.arange(nn) < 10, sibships=np.full(nn, -1))
    assert raises(ValueError, rdr.fit, Ks, y, P, direct_pcs=C, method='he', pc_within_family=few)
    few.min_units = 5
    r = rdr.fit(Ks, y, P, direct_pcs=C, method='he', pc_within_family=few)
    assert r.diagnostics['pc_within_family']['df'] == 10
    # with unusable rows: the exact ones there are not units
    few2 = rdr.PCWithinFamilyUnits(exact=np.arange(nn) < 10, sibships=np.full(nn, -1),
                                 usable=np.arange(nn) >= 4, min_units=5)
    r2 = rdr.fit(Ks, y, P, direct_pcs=C, method='he', pc_within_family=few2)
    assert r2.diagnostics['pc_within_family']['n_exact'] == 6
    ok = rdr.PCWithinFamilyUnits(exact=np.ones(nn, bool), sibships=f)
    for args, kw in (((P,), dict(pc_within_family=ok)),                         # no direct_pcs
                     ((P,), dict(direct_pcs=C[:, :1], pc_within_family=ok)),    # not paired
                     ((P,), dict(direct_pcs=C, pc_within_family=ok, min_segregation=0.1)),
                     ((P,), dict(direct_pcs=C, pc_within_family={'exact': None})),
                     ((P,), dict(direct_pcs=C, pc_within_family=rdr.PCWithinFamilyUnits(
                         exact=np.ones(nn - 1, bool), sibships=f[:-1])))):
        assert raises(ValueError, rdr.fit, Ks, y, *args, method='he', **kw), kw


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
