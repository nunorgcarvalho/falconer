#!/usr/bin/env python3
"""falconer.fam_impute lin family (task FI-2): lin_FS, lin_eq2..4 and lin_leq1..4, with equal
weights (h2est's lin, exact missingness) and BLUP weights, both per proband over the strict
set of the class (D-0154).
Simulated and synthetic data only.

Checks:
  * Table A1 of the design (closed forms) from the solver, from pedigrees, and by a seeded
    Mendelian simulation (realized r^2, slope and MSE against the plan's theta and tau2);
  * the identity theta_perp = (K^-1)_ii - 1;
  * equal weights reproduce h2est's lin logic (lin/lin_imputation_utils.py: per-row mean over
    the non-missing members, 2 p when all are missing) on a synthetic fixture;
  * the strict sets (D-0154): lin_eqK holds no sib and no parent, lin_FS only full sibs,
    lin_leqK full sibs and degrees 2..K; a genotyped parent and the proband's offspring are
    never members in either mode; there is no lin_eq1;
  * MZ twins as one node, repairs by cause, one target per proband, invariance.

    python3 tests/api/test_fam_impute_lin.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import _kernel  # noqa: E402
from falconer.geno import Bed  # noqa: E402
from falconer.fam_impute.methods import lin as linmod  # noqa: E402

F = fi.FamilyGraph.from_pedigree


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


# ---- designs -----------------------------------------------------------------------------------
# Each design is (mother, father, row); node numbers as listed; probands are genotype rows.

def design_fs(n_sibs):
    """A couple of latent parents and n_sibs genotyped full sibs (rows 0..n_sibs-1)."""
    n = n_sibs
    return F([-1, -1] + [0] * n, [-1, -1] + [1] * n, [-1, -1] + list(range(n)))


def design_half_sib():
    return F([-1, -1, -1, 0, 0], [-1, -1, -1, 1, 2], [-1, -1, -1, 0, 1])


def design_aunt():
    # 0, 1 grandparents; 2 mother (0, 1); 3 father; 4 proband (2, 3); 5 aunt (0, 1)
    return F([-1, -1, 0, -1, 2, 0], [-1, -1, 1, -1, 3, 1], [-1, -1, -1, -1, 0, 1])


def design_cousin(removed=False):
    # 0, 1 grandparents; 2 mother (0, 1); 3 father; 4 proband; 5 aunt (0, 1); 6 her mate;
    # 7 first cousin (5, 6); optionally 8 = mate of 7, 9 = their child (cousin once removed)
    mo = [-1, -1, 0, -1, 2, 0, -1, 5]
    fa = [-1, -1, 1, -1, 3, 1, -1, 6]
    row = [-1, -1, -1, -1, 0, -1, -1, 1]
    if removed:
        mo, fa, row = mo + [-1, 7], fa + [-1, 8], [-1, -1, -1, -1, 0, -1, -1, -1, -1, 1]
    return F(mo, fa, row)


def design_rich(child=True):
    """One pedigree with sibs, a half sib, an aunt and an uncle, two cousins (one whose parent
    is genotyped) and a child of a proband.  Genotyped rows are in the order of the nodes."""
    #       0   1   2   3   4   5   6   7   8   9  10  11  12  13  14
    mo = [-1, -1, 0, 0, 0, -1, 2, 2, 2, -1, 3, -1, 4, -1, 6]
    fa = [-1, -1, 1, 1, 1, -1, 5, 5, 9, -1, 11, -1, 13, -1, 15]
    #   nodes: 0 gm, 1 gf (latent); 2 mother (latent); 3 aunt, 4 uncle (genotyped);
    #   5 father (latent); 6, 7 sibs; 8 half sib (father 9, latent); 10 cousin (aunt 3 x 11);
    #   12 cousin (uncle 4 x 13); 14 child of 6 and a founder 15
    mo, fa = mo + [-1], fa + [-1]
    row = [-1, -1, -1, 0, 1, -1, 2, 3, 4, -1, 5, -1, 6, -1, 7, -1]
    if not child:
        mo, fa, row = mo[:14], fa[:14], row[:14]
    return F(mo, fa, row)


# ---- generic helpers ----------------------------------------------------------------------------

def simulate(fam, p, m, rng):
    """Mendelian genotypes (N, m) of every node of the graph, loci independent, A1 frequency p
    (vector over the m loci) in the founders."""
    G = np.zeros((fam.n_nodes, m))
    for v in fam.order:
        mo, fa = fam.mother[v], fam.father[v]
        if mo < 0 and fa < 0:
            G[v] = rng.binomial(2, p)
        else:
            for par in (mo, fa):
                G[v] += (rng.binomial(1, G[par] / 2.0) if par >= 0 else rng.binomial(1, p))
    return G


def plan_stats(fam, plan, t):
    """tau2, theta and the implied weights of target t recomputed from W and the graph by
    dense kinship algebra (sigma^2 units): the stored accuracies must equal these."""
    rows, w = plan.weights_of(t)
    nodes = fam.node_of(rows)
    pr = np.flatnonzero(plan.target == t)[0]
    node = fam.node_of(plan.probands[[pr]])[0]
    mo, fa = fam.mother[node], fam.father[node]
    Phi = fam.kinship_matrix(list(nodes) + [mo, fa])
    k = len(nodes)
    K = 2 * Phi[:k, :k]
    s = Phi[:k, k] + Phi[:k, k + 1]
    v_t = 0.5 * (Phi[k, k] + Phi[k + 1, k + 1] + 2 * Phi[k, k + 1])
    # an MZ group's rows share one node: collapse to node-level weights before the quadratic form
    uniq, inv = np.unique(nodes, return_inverse=True)
    wn = np.bincount(inv, weights=w)
    Kn = 2 * fam.kinship_matrix(uniq)
    sn = np.array([fam.kinship(mo, u) + fam.kinship(fa, u) for u in uniq])
    tau2 = v_t - 2 * wn @ sn + wn @ Kn @ wn
    return tau2, v_t, wn, uniq, (k, K, s)


def realized(fam, X, key, probands, p, m, G, node_target, **kw):
    """Run lin on genotypes X (rows) and return (T_hat, T) for the probands."""
    r = fi.impute(X, fam, key, targets=probands, freq=np.full(m, p), **kw)
    That = np.asarray(r.par_sum, dtype=np.float64) / 2.0
    pp = fam.parents_of(probands)
    T = 0.5 * (G[pp.mother] + G[pp.father])
    return r, That, T


def moments(That, T, p):
    """(r^2, slope of T on That, MSE / sigma^2) pooled over probands and SNPs."""
    sig2 = 2 * p * (1 - p)
    c = np.cov(That.ravel(), T.ravel())
    r2 = c[0, 1] ** 2 / (c[0, 0] * c[1, 1])
    return r2, c[0, 1] / c[0, 0], np.mean((T - That) ** 2) / sig2


# ---- registry, labels, coverage --------------------------------------------------------------------

def test_registry_labels_and_coverage():
    keys = {r['key']: r for r in fi.methods()}
    want = ['lin_FS'] + ['lin_eq%d' % k for k in range(2, 5)] + ['lin_leq%d' % k for k in range(1, 5)]
    assert set(want) <= set(keys) and 'lin_eq1' not in keys          # D-0154: lin_FS is it
    assert raises(KeyError, fi.resolve, 'lin_eq1')
    assert keys['lin_FS']['requires'] == ['FS'] and keys['lin_eq3']['requires'] == ['deg_eq3']
    assert keys['lin_leq4']['requires'] == ['deg_leq4'] and keys['lin_eq2']['kind'] == 'linear'
    assert keys['lin_eq2']['label'] == 'lin_eq2[blup]'                    # BLUP by default
    assert fi.resolve('lin_eq2:weights=equal').label == 'lin_eq2[equal]'
    assert raises(ValueError, fi.resolve, 'lin_eq2:weights=nope')
    assert raises(ValueError, fi.resolve, 'lin_eq2:degree=2')
    assert raises(KeyError, fi.resolve, 'lin_eq5')
    # a plan records the weights mode in key, source and the manifest field
    g = design_fs(3)
    for wt, mode in (('blup', 'centered'), ('equal', 'renormalized')):
        pl = fi.plan(g, 'lin_FS:weights=' + wt)
        assert pl.key == 'lin_FS[%s]' % wt and set(pl.source) == {pl.key}
        assert pl.weights == wt and pl.mode == mode and pl.scale == 2.0
    # coverage in the rich design (genotyped nodes: 3, 4 aunt and uncle; 6, 7 sibs; 8 half
    # sib; 10, 12 cousins; 14 a child of node 6)
    g = design_rich()
    rows = np.arange(8)                                     # rows: 0 aunt, 1 uncle, 2/3 sibs,
    #                                                         4 half sib, 5/6 cousins, 7 child
    cov = {}
    for wt in ('blup', 'equal'):
        for key in ('lin_FS', 'lin_eq2', 'lin_eq3', 'lin_leq1', 'lin_leq2', 'lin_leq3'):
            cov[key, wt] = fi.resolve('%s:weights=%s' % (key, wt)).covers(g, rows)
    # the same strict sets in both modes (D-0154); BLUP also needs both parents in the graph,
    # which every row of the design has
    assert (g.parents_of(rows).couple >= 0).all()
    for key in ('lin_FS', 'lin_eq2', 'lin_eq3', 'lin_leq1', 'lin_leq2', 'lin_leq3'):
        assert cov[key, 'blup'].tolist() == cov[key, 'equal'].tolist(), key
    # the genotyped parent does not count.  The child (row 7) of a genotyped sib has the
    # genotyped parent as its only degree-1 relative: the token holds, but leq1 (full sibs at
    # degree 1) does not cover
    assert fi.Coverage(g, rows).token('deg_eq1')[7]
    assert not cov['lin_leq1', 'blup'][7] and not cov['lin_leq1', 'equal'][7]
    sibs_only = [True, True, True, True, False, False, False, False]    # aunt and uncle are sibs
    for wt in ('blup', 'equal'):
        assert cov['lin_FS', wt].tolist() == sibs_only
        assert cov['lin_leq1', wt].tolist() == sibs_only


# ---- Table A1: closed forms ----------------------------------------------------------------------

def unrelated_K(n, c):
    """K and s of the proband (index 0) and n mutually unrelated non-descendant relatives with
    K_il = c = 2^-d (the target T is the mean parent: s_i = 1/2, s_l = c)."""
    K = np.eye(n + 1)
    K[0, 1:] = K[1:, 0] = c
    s = np.full(n + 1, c)
    s[0] = 0.5
    return K, s


def test_table_a1_closed_forms_from_the_solver():
    # The closed forms are tabulated in fam_impute/methods/linear.md, section "Closed forms (the
    # design's Table A1)".
    # n unrelated degree-d relatives (the table's third row), also n = 2, 3
    for n in (1, 2, 3):
        for d in (2, 3, 4):
            c = 2.0 ** -d
            K, s = unrelated_K(n, c)
            w, tau2, causes = linmod.blup_solve(K[None], s[None], np.array([0.5]))
            w, tau2 = w[0], tau2[0]
            assert not any(v.any() for v in causes.values())
            wi = (0.5 - n * c * c) / (1 - n * c * c)
            wl = c / (2 * (1 - n * c * c))
            assert np.isclose(w[0], wi) and np.allclose(w[1:], wl)
            theta, perp = 1 - tau2 / 0.5, 1 - tau2 / 0.25
            assert np.isclose(theta, 0.5 / (1 - n * c * c))
            assert np.isclose(perp, n * c * c / (1 - n * c * c))
            # the identity theta_perp = (K^-1)_ii - 1
            assert np.isclose(perp, np.linalg.inv(K)[0, 0] - 1)
            # equal-weight r^2 of the table: 2 (1/2 + n c)^2 / (n + 1 + 2 n c)
            we = np.full(n + 1, 1.0 / (n + 1))
            r2 = (we @ s) ** 2 / (0.5 * we @ K @ we)
            assert np.isclose(r2, 2 * (0.5 + n * c) ** 2 / (n + 1 + 2 * n * c))
    # one relative, d = 2, 3, 4: weights (7/15, 2/15), (31/63, 4/63), (127/255, 8/255)
    for d, (wi, wl) in zip((2, 3, 4), ((7 / 15, 2 / 15), (31 / 63, 4 / 63), (127 / 255, 8 / 255))):
        K, s = unrelated_K(1, 2.0 ** -d)
        w = linmod.blup_solve(K[None], s[None], np.array([0.5]))[0][0]
        assert np.allclose(w, [wi, wl])
    # N genotyped full sibs in total (the proband included): K = 1/2 + I/2, s = 1/2
    for N in (2, 3, 4, 5):
        K = 0.5 * np.ones((N, N)) + 0.5 * np.eye(N)
        w, tau2, _ = linmod.blup_solve(K[None], np.full((1, N), 0.5), np.array([0.5]))
        assert np.allclose(w[0], 1.0 / (N + 1))
        assert np.isclose(1 - tau2[0] / 0.5, N / (N + 1))
        assert np.isclose(1 - tau2[0] / 0.25, (N - 1) / (N + 1))


def test_table_a1_from_pedigrees():
    """The same rows through the graph: plan weights, theta, theta_perp, tau2 (BLUP) and the
    equal-weight MSE and r^2."""
    # The closed forms are tabulated in fam_impute/methods/linear.md, section "Closed forms (the
    # design's Table A1)".
    # full sibs: lin_FS with N = 2..4 in total
    for N in (2, 3, 4):
        g = design_fs(N)
        pl = fi.plan(g, 'lin_FS', targets=[0])
        rows, w = pl.weights_of(0)
        assert rows.tolist() == list(range(N)) and np.allclose(w, 1.0 / (N + 1))
        assert np.isclose(pl.theta[0], N / (N + 1)) and np.isclose(pl.theta_perp[0], (N - 1) / (N + 1))
        assert np.isclose(pl.tau2[0], 0.5 / (N + 1)) and np.isclose(pl.var_target[0], 0.5)
        pe = fi.plan(g, 'lin_FS:weights=equal', targets=[0])
        _, we = pe.weights_of(0)
        assert np.allclose(we, 1.0 / N)                        # mean of the N sibs
        # equal weights: the same r^2 as BLUP, slope of T on the estimate N/(N+1), and an MSE
        # above BLUP's 1/(N+1) of Var(T): 1/N (Table A1: 0.501, 0.334, 0.25 for N = 2..4)
        tau2, v_t, wn, _, (k, K, s) = plan_stats(g, pe, 0)
        assert np.isclose(pe.tau2[0], tau2)
        assert np.isclose((wn @ s) ** 2 / (v_t * wn @ K @ wn), N / (N + 1))
        assert np.isclose((wn @ s) / (wn @ K @ wn), N / (N + 1))
        assert np.isclose(pe.tau2[0] / v_t, 1.0 / N)
    # single relatives: half sib, aunt (degree 2), first cousin (3), cousin once removed (4)
    cases = [(design_half_sib(), 'lin_eq2', (7 / 15, 2 / 15), 1 / 15, 0.45),
             (design_aunt(), 'lin_eq2', (7 / 15, 2 / 15), 1 / 15, 0.45),
             (design_cousin(), 'lin_eq3', (31 / 63, 4 / 63), 1 / 63, 0.35),
             (design_cousin(True), 'lin_eq4', (127 / 255, 8 / 255), 1 / 255, 0.30)]
    for g, key, (wi, wl), perp, r2_eq in cases:
        pl = fi.plan(g, key, targets=[0])
        rows, w = pl.weights_of(0)
        assert rows.tolist() == [0, 1] and np.allclose(w, [wi, wl]), key
        assert np.isclose(pl.theta_perp[0], perp) and np.isclose(pl.theta[0], 0.5 + 0.5 * perp)
        pe = fi.plan(g, key + ':weights=equal', targets=[0])
        _, we = pe.weights_of(0)
        assert np.allclose(we, 0.5)
        tau2, v_t, wn, _, (k, K, s) = plan_stats(g, pe, 0)
        assert np.isclose(pe.tau2[0], tau2)
        # equal-weight r^2 of the table, 2 (1/2 + c)^2 / (2 + 2 c) with c = 2^-d (n = 1), and
        # MSE / Var(T) = 0.75, 0.875, 0.9375 for degrees 2, 3, 4
        d = int(key[-1])
        c = 2.0 ** -d
        r2 = (wn @ s) ** 2 / (v_t * wn @ K @ wn)
        assert np.isclose(r2, 2 * (0.5 + c) ** 2 / (2 + 2 * c)) and abs(r2 - r2_eq) < 0.005, key
        assert np.isclose(pe.tau2[0] / 0.5, {2: 0.75, 3: 0.875, 4: 0.9375}[d]), key
    # stored accuracies equal the dense recomputation for every target of a rich design
    g = design_rich()
    for key in ('lin_eq2', 'lin_leq2', 'lin_leq3'):
        for wt in ('blup', 'equal'):
            pl = fi.plan(g, '%s:weights=%s' % (key, wt),
                         targets=[r for r in range(8) if fi.resolve('%s:weights=%s' % (key, wt))
                                  .covers(g, np.array([r]))[0]])
            for t in range(pl.n_targets):
                tau2, v_t, wn, _, _ = plan_stats(g, pl, t)
                assert np.isclose(pl.tau2[t], tau2) and np.isclose(pl.var_target[t], v_t), (key, wt)
                if wt == 'blup':
                    assert pl.tau2[t] >= -1e-12 and pl.theta[t] <= 1 + 1e-12


def test_theta_perp_identity():
    """theta_perp = (K^-1)_ii - 1 and w = e_i - K^-1 e_i / 2 for one proband i and relatives
    that are neither its descendants nor its parents: sibs, a half sib, an aunt and an uncle who
    are themselves related, cousins (design without the sib's child)."""
    g = design_rich(child=False)
    cp = g.couples()
    for key in ('lin_FS', 'lin_eq2', 'lin_leq2', 'lin_leq3'):
        pl = fi.plan(g, key, targets=[2])
        c = g.parents_of([2]).couple[0]
        _, indptr, A = linmod._strict_sets(g, np.array([2]), linmod._parse_key(key)[0])
        A = A[indptr[0]:indptr[1]]
        K = 2 * g.kinship_matrix(A)
        Kinv = np.linalg.inv(K)
        mo, fa = cp.mother[c], cp.father[c]
        s = np.array([g.kinship(mo, a) + g.kinship(fa, a) for a in A])
        rows, w = pl.weights_of(0)
        w_full = np.zeros(A.size)
        w_full[np.searchsorted(A, g.node_of(rows))] = w
        assert np.allclose(w_full, Kinv @ s)
        for row in (2, 3):                                   # either sib in the set is "the"
            if g.row_node[row] not in A:                     # proband i (lin_eq2: only row 2)
                continue
            i = int(np.flatnonzero(A == g.row_node[row])[0])
            s_id = K[i].copy()
            s_id[i] = 0.5                                    # Cov(T, g_i) = 1/2, the rest K_il
            assert np.allclose(s, s_id), (key, row)          # pedigree s = K_il, non-descendants
            assert np.allclose(w_full, np.eye(A.size)[i] - 0.5 * Kinv[:, i]), (key, row)
            assert np.isclose(pl.theta_perp[0], Kinv[i, i] - 1), (key, row)
            assert np.isclose(pl.tau2[0], 0.5 - 0.25 * Kinv[i, i])
    # related relatives are down-weighted through K_AA: two aunts who are sisters (the aunt and
    # the uncle of the design) carry less weight each than a single one would
    one = F([-1, -1, 0, -1, 2, 0], [-1, -1, 1, -1, 3, 1], [-1, -1, -1, -1, 0, 1])   # one aunt
    two = F([-1, -1, 0, -1, 2, 0, 0], [-1, -1, 1, -1, 3, 1, 1], [-1, -1, -1, -1, 0, 1, 2])
    w1 = fi.plan(one, 'lin_eq2', targets=[0]).weights_of(0)[1]
    pl2 = fi.plan(two, 'lin_eq2', targets=[0])
    w2 = pl2.weights_of(0)[1]
    assert w2[1] < w1[1] and np.isclose(w2[1], w2[2])
    # and the identity holds for it
    K = 2 * two.kinship_matrix(two.node_of(np.array([0, 1, 2])))
    assert np.isclose(pl2.theta_perp[0], np.linalg.inv(K)[0, 0] - 1)


# ---- Table A1 by Mendelian simulation ---------------------------------------------------------------

def test_mendelian_simulation_of_table_a1():
    # The closed forms are tabulated in fam_impute/methods/linear.md, section "Closed forms (the
    # design's Table A1)".
    rng = np.random.default_rng(20261201)
    p, m = 0.3, 120000
    pv = np.full(m, p)
    cases = [('fs2', design_fs(2), 'lin_FS', 0), ('fs3', design_fs(3), 'lin_FS', 0),
             ('half', design_half_sib(), 'lin_eq2', 0), ('aunt', design_aunt(), 'lin_eq2', 0),
             ('cousin', design_cousin(), 'lin_eq3', 0),
             ('cousin1r', design_cousin(True), 'lin_eq4', 0)]
    for name, g, key, row in cases:
        G = simulate(g, pv, m, rng)
        X = G[g.row_node]                                      # genotype rows
        for wt in ('blup', 'equal'):
            k = '%s:weights=%s' % (key, wt)
            r, That, T = realized(g, X, k, [row], p, m, G, None)
            r2, slope, mse = moments(That, T, p)
            pl = fi.plan(g, k, targets=[row])
            tau2, v_t, wn, _, (kk, K, s) = plan_stats(g, pl, 0)
            assert np.isclose(r.tau2[0], pl.tau2[0])
            assert abs(mse - tau2) < 0.01, (name, wt, mse, tau2)       # sigma^2 units
            r2_th = (wn @ s) ** 2 / (v_t * wn @ K @ wn)
            slope_th = (wn @ s) / (wn @ K @ wn)
            assert abs(r2 - r2_th) < 0.01, (name, wt, r2, r2_th)
            assert abs(slope - slope_th) < 0.015, (name, wt, slope, slope_th)
            if wt == 'blup':
                assert abs(slope - 1) < 0.015 and abs(r2 - pl.theta[0]) < 0.01   # Berkson, calibrated
    # the table's numbers
    g = design_fs(2)
    G = simulate(g, pv, m, rng)
    X = G[g.row_node]
    r, That, T = realized(g, X, 'lin_FS:weights=equal', [0], p, m, G, None)
    r2, slope, mse = moments(That, T, p)
    assert abs(r2 - 2 / 3) < 0.008 and abs(slope - 2 / 3) < 0.012 and abs(mse / 0.5 - 0.501) < 0.01


# ---- equal weights reproduce h2est ------------------------------------------------------------------

def h2est_mean(incidence, dosages, p):
    """h2est's mean_relative_dosages (scripts/04_parental_imputation/lin/
    lin_imputation_utils.py), re-implemented on arrays: numerator = incidence @ (present
    dosages), denominator = incidence @ present, 2 p when every member is missing.
    incidence (P, R), dosages (R, V) with NaN missing, p (V,).  Returns (P, V)."""
    present = np.isfinite(dosages) & (dosages >= 0)
    filled = np.where(present, dosages, 0.0)
    numer = incidence @ filled
    denom = incidence @ present.astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = numer / denom
    return np.where(denom == 0, 2.0 * p[None, :], mean)


def test_equal_weights_reproduce_h2est():
    rng = np.random.default_rng(7)
    g = design_rich()
    n_rows, m = 8, 300
    pfreq = rng.uniform(0.15, 0.85, m)
    X = rng.binomial(2, pfreq, (n_rows, m)).astype(float)
    X[rng.random(X.shape) < 0.25] = np.nan
    X[[2, 3], 5:9] = np.nan                       # both sibs missing: their mean falls back to 2 p
    X[[0, 1, 4], 20:23] = np.nan                  # the degree-2 relatives of the sibs missing
    with np.errstate(divide='ignore'):
        deg = -np.log2(2 * g.kinship_matrix())    # degree = -log2(K), K = 2 phi, by node
    deg = np.where(np.isfinite(deg), np.rint(deg), -1)
    gen_nodes = np.flatnonzero(g.genotyped)
    node_row = {int(v): int(g.row[v]) for v in gen_nodes}
    probands = np.array([r for r in range(n_rows) if g.mother[g.row_node[r]] >= 0])

    def oracle(key):
        """per proband: the set h2est averages (self included), built from the degree table
        and, for FS, the sibship; the genotyped parent never in it."""
        sets = {}
        for r in probands:
            v = g.row_node[r]
            if key == 'lin_FS':
                rel = [u for u in gen_nodes if u != v and g.mother[u] == g.mother[v]
                       and g.father[u] == g.father[v] and g.mother[v] >= 0]
            else:
                # D-0154: lin_leqK is the full sibs and degrees 2..K (h2est's leqK also took
                # the proband's offspring)
                lo, hi = (2, int(key[-1])) if key.startswith('lin_leq') else (int(key[-1]),) * 2
                sib = [u for u in gen_nodes if u != v and g.mother[u] == g.mother[v]
                       and g.father[u] == g.father[v] and g.mother[v] >= 0]
                rel = [u for u in gen_nodes if u != v and lo <= deg[v, u] <= hi
                       and u not in (g.mother[v], g.father[v])]
                if key.startswith('lin_leq'):
                    rel = sorted(set(rel) | set(sib))
            if rel:
                sets[int(r)] = [int(r)] + [node_row[int(u)] for u in rel]
        return sets

    for key in ('lin_FS', 'lin_eq2', 'lin_eq3', 'lin_leq1', 'lin_leq2', 'lin_leq3'):
        sets = oracle(key)
        res = fi.impute(X, g, key + ':weights=equal', targets=probands, freq=pfreq, block_snps=64)
        assert res.source[0].endswith('[equal]') or res.source[0] == ''
        want = np.full((probands.size, m), np.nan)
        for k, r in enumerate(probands):
            if int(r) in sets:
                inc = np.zeros((1, n_rows))
                inc[0, sets[int(r)]] = 1.0
                want[k] = h2est_mean(inc, X, pfreq)[0] * 2.0              # stored: 2 T_hat
        covered = np.array([int(r) in sets for r in probands])
        assert covered.any(), key
        assert (res.source != '').tolist() == covered.tolist(), key
        assert np.allclose(res.par_sum[covered], want[covered], atol=2e-5), key
        assert np.isnan(res.par_sum[~covered]).all()
        assert res.options['weights'] == 'equal'
        # the plan's mode is exact missingness, one target per proband
        pl = fi.plan(g, key + ':weights=equal', targets=probands[covered])
        assert pl.mode == 'renormalized' and pl.n_targets == covered.sum()
    # the fix of h2est's bug is exercised: an all-missing set gives 2 p (not p): SNPs 5..8
    res = fi.impute(X, g, 'lin_FS:weights=equal', targets=[2, 3], freq=pfreq)
    assert np.allclose(res.par_sum[0, 5:9], 2 * 2 * pfreq[5:9], atol=1e-5)


# ---- the parent rule ----------------------------------------------------------------------------------

def test_genotyped_parent_is_never_a_member():
    """D-0154: a genotyped parent is observed data, a different rung; lin never conditions on
    it, in either mode."""
    # genotyped mother (row 0), latent father, one child (row 1): the child's only genotyped
    # relative is its parent, so no lin key covers it
    g = F([-1, -1, 0], [-1, -1, 1], [0, -1, 1])
    for key in ('lin_leq1', 'lin_leq3'):
        for wt in ('blup', 'equal'):
            k = '%s:weights=%s' % (key, wt)
            assert not fi.resolve(k).covers(g, np.array([1]))[0], k
            assert raises(ValueError, fi.plan, g, k, targets=[1]), k
    # a genotyped mother and two sibs, lin_FS: the mother is left out, the sibs' BLUP is the
    # N = 2 full-sib closed form (1/3 each), and the plan marks both parents imputed
    g2 = F([-1, -1, 0, 0], [-1, -1, 1, 1], [0, -1, 1, 2])
    for key in ('lin_FS', 'lin_leq1'):
        pl = fi.plan(g2, key, targets=[1, 2])
        assert pl.n_targets == 2 and pl.rows.tolist() == [1, 2], key
        assert np.allclose(pl.W.toarray(), 1 / 3) and np.allclose(pl.theta_perp, 1 / 3), key
        assert pl.status.tolist() == [[1, 1], [1, 1]], key
        pe = fi.plan(g2, key + ':weights=equal', targets=[1, 2])
        assert pe.rows.tolist() == [1, 2] and np.allclose(pe.W.toarray(), 0.5)
        assert pe.status.tolist() == [[1, 1], [1, 1]]
    # a trio: the child alone is not covered (the observed rung handles it)
    g3 = F([-1, -1, 0], [-1, -1, 1], [0, 1, 2])
    assert not fi.resolve('lin_leq1').covers(g3, np.array([2]))[0]
    # the proband's own offspring is never a member: a parent (row 0) of a genotyped child
    # (row 1), the parent's own parents latent, is not covered by lin_leqK
    g4 = F([-1, -1, 0, -1, 2], [-1, -1, 1, -1, 3], [-1, -1, 0, -1, 1])
    for key in ('lin_leq1', 'lin_leq2', 'lin_leq4'):
        for wt in ('blup', 'equal'):
            assert not fi.resolve('%s:weights=%s' % (key, wt)).covers(g4, np.array([0]))[0]


def test_strict_sets_hold_one_class():
    """D-0154: the BLUP set of lin_eqK (K >= 2) holds the proband and relatives of degree
    exactly K, never a sib or a parent; lin_FS the proband and its full sibs only.  covers,
    theta_perp, tau2 and n_relatives are those of the strict set."""
    g = design_rich(child=False)
    # give the sibs' mother a genotype: nodes 2 (mother), 6, 7 (sibs) and the rest as before
    mo, fa = g.mother.tolist(), g.father.tolist()
    row = [-1] * g.n_nodes
    for v in (2, 3, 4, 6, 7, 8, 10, 12):
        row[v] = sum(r >= 0 for r in row)
    g = F(mo, fa, row)
    sib_nodes = {6, 7}
    for r in range(g.n_rows):
        v = int(g.row_node[r])
        if g.mother[v] < 0:
            continue
        parents = {int(g.mother[v]), int(g.father[v])}
        sibs = {u for u in range(g.n_nodes) if u != v and g.mother[u] == g.mother[v]
                and g.father[u] == g.father[v]}
        deg = {}
        for key in ('lin_FS', 'lin_eq2', 'lin_eq3', 'lin_eq4', 'lin_leq1', 'lin_leq2',
                    'lin_leq3'):
            cls = linmod._parse_key(key)[0]
            _, ip, A = linmod._strict_sets(g, np.array([r]), cls)
            A = set(A[ip[0]:ip[1]].tolist())
            assert v in A and not (A & parents), (key, r)
            others = A - {v}
            gsibs = {u for u in sibs if g.genotyped[u]}
            kids = {u for u in range(g.n_nodes) if v in (g.mother[u], g.father[u])}
            assert not (others & kids), (key, r)
            if key in ('lin_FS', 'lin_leq1'):
                assert others == gsibs, (key, r)
            elif key.startswith('lin_leq'):
                with np.errstate(divide='ignore'):
                    d = {u: int(np.rint(-np.log2(2 * g.kinship(v, u)))) for u in others - gsibs}
                assert gsibs <= others and all(2 <= x <= int(key[-1]) for x in d.values())
            else:
                k = int(key[-1])
                assert not (others & sibs), (key, r)
                with np.errstate(divide='ignore'):
                    d = {u: int(np.rint(-np.log2(2 * g.kinship(v, u)))) for u in others}
                assert all(x == k for x in d.values()), (key, r, d)
                deg[key] = others
            m = fi.resolve(key)
            cov = m.covers(g, np.array([r]))[0]
            assert cov == (len(A) > 1), (key, r)
            if not cov:
                continue
            pl = fi.plan(g, key, targets=[r])
            assert pl.n_targets == 1 and pl.n_relatives[0] == len(A)
            assert set(g.node_of(pl.rows).tolist()) <= A
            assert pl.status[0].tolist() == [1, 1]
            # theta_perp of the strict set, from the dense algebra
            tau2, v_t, wn, _, _ = plan_stats(g, pl, 0)
            assert np.isclose(pl.tau2[0], tau2), (key, r)
            AA = sorted(A)
            K = 2 * g.kinship_matrix(AA)
            s = np.array([g.kinship(g.mother[v], u) + g.kinship(g.father[v], u) for u in AA])
            assert np.isclose(pl.tau2[0], v_t - s @ np.linalg.solve(K, s)), (key, r)
    # the sibs (rows of nodes 6, 7) with a genotyped mother: lin_eq3 sees only their cousins
    r6 = int(g.row[6])
    pl = fi.plan(g, 'lin_eq3', targets=[r6, int(g.row[7])])
    assert pl.n_targets == 2
    assert set(g.node_of(pl.weights_of(0)[0]).tolist()) <= {6, 10, 12}
    # the information split puts a single class in its own column
    assert np.allclose(pl.info_split[:, [0, 1, 3]], 0) and np.allclose(pl.info_split[:, 2],
                                                                       pl.theta_perp)
    pf = fi.plan(g, 'lin_FS', targets=[r6])
    assert np.allclose(pf.info_split[0], [pf.theta_perp[0], 0, 0, 0])
    # N_eff: families are the probands; the r = 0 headline is pooled Model 1 of the probands'
    # theta_perp
    from falconer.fam_impute import neff as N
    tab = pl.neff()
    row_ = tab[(tab.estimator == 'pooled_m1') & (tab.target == 'delta')].iloc[0]
    assert row_['N'] == 2 and np.isclose(row_['Theta'], pl.theta_perp.sum())
    assert np.isclose(row_['neff'], N.pooled_m1(2, pl.theta_perp.sum())['delta'])


def test_one_target_per_proband_in_both_modes():
    g = design_rich()
    # sib row 2 has a genotyped child (row 7); the offspring is never a member, so both sibs'
    # lin_leq1 sets are the two sibs, in both modes, one target each
    for wt in ('blup', 'equal'):
        pl = fi.plan(g, 'lin_leq1:weights=' + wt, targets=[2, 3])
        assert pl.n_targets == 2 and pl.target.tolist() == [0, 1]
        assert pl.weights_of(0)[0].tolist() == [2, 3] and pl.weights_of(1)[0].tolist() == [2, 3]
        assert pl.n_relatives.tolist() == [2, 2]
    # lin_eq2: the sibs share the degree-2 relatives (aunt, uncle, half sib), each set holds its
    # own proband but not the other sib, so the imputations differ (in both modes)
    rng = np.random.default_rng(1)
    X = rng.binomial(2, 0.4, (8, 20)).astype(float)
    for wt in ('blup', 'equal'):
        p2 = fi.plan(g, 'lin_eq2:weights=' + wt, targets=[2, 3])
        assert 3 not in p2.weights_of(0)[0].tolist() and 2 not in p2.weights_of(1)[0].tolist()
        r2 = fi.impute(X, g, 'lin_eq2:weights=' + wt, targets=[2, 3], freq=np.full(20, .4))
        assert r2.n_targets == 2 and not np.allclose(r2.par_sum[0], r2.par_sum[1])


# ---- MZ twins are one node -----------------------------------------------------------------------------

def test_mz_twins_are_one_node():
    # couple (latent) with a twin pair (rows 0, 1) and one more sib (row 2)
    gm = F([-1, -1, 0, 0, 0], [-1, -1, 1, 1, 1], [-1, -1, 0, 1, 2], mz=[[2, 3]])
    g1 = F([-1, -1, 0, 0], [-1, -1, 1, 1], [-1, -1, 0, 2])        # one twin removed
    for key in ('lin_FS', 'lin_leq1'):
        for wt in ('blup', 'equal'):
            k = '%s:weights=%s' % (key, wt)
            pm = fi.plan(gm, k, targets=[0, 1, 2])
            p1 = fi.plan(g1, k, targets=[0, 2])
            # the twin group counts once: tau2, theta and the weights of the reduced graph
            assert np.allclose(pm.tau2[0], p1.tau2[0]) and np.allclose(pm.theta, p1.theta[0]), k
            if wt == 'blup':
                assert pm.n_targets == 3 and (pm.n_relatives == 2).all()
                rows, w = pm.weights_of(0)
                assert rows.tolist() == [0, 1, 2] and np.allclose(w, [1 / 6, 1 / 6, 1 / 3])
            else:
                assert np.allclose(pm.tau2[:2], p1.tau2[0]) and np.isclose(pm.tau2[2], p1.tau2[1])
                rows, w = pm.weights_of(0)
                assert rows.tolist() == [0, 1, 2] and np.allclose(w, [1 / 4, 1 / 4, 1 / 2])
    # lin_FS BLUP: N = 2 sib nodes (the twins as one), so 1/3 each
    assert np.isclose(fi.plan(gm, 'lin_FS', targets=[0]).theta[0], 2 / 3)
    # a twin pair imputes like one person: the genotype used is the members' mean in the plan
    rng = np.random.default_rng(0)
    X = rng.binomial(2, 0.4, (3, 10)).astype(float)
    r = fi.impute(X, gm, 'lin_FS', targets=[0, 1, 2], freq=np.full(10, .4))
    want = 2 * (0.8 + (1 / 3) * ((X[0] + X[1]) / 2 - 0.8) + (1 / 3) * (X[2] - 0.8))
    assert np.allclose(r.par_sum[0], want, atol=1e-5) and np.allclose(r.par_sum[1], want, atol=1e-5)


def test_mz_group_averages_only_called_members():
    """An MZ group's genotype is the mean of its CALLED members' genotypes, and the mean model's
    2p when none is called (design 5.4; fam_impute/methods/gaussian.md, "MZ twins")."""
    gm = F([-1, -1, 0, 0, 0], [-1, -1, 1, 1, 1], [-1, -1, 0, 1, 2], mz=[[2, 3]])
    p, nan = 0.4, np.nan
    mu = 2 * p
    # columns: both twins called; twin 2 missing; twin 1 missing; both missing (sib called or
    # not); every call missing
    X = np.array([[2., nan, 1., nan, 0., nan, 1.],
                  [0., 1., nan, nan, nan, nan, 2.],
                  [1., 2., 0., 1., nan, nan, 0.]])
    called = ~np.isnan(X[:2])
    node = np.where(called.any(axis=0), np.nansum(X[:2], axis=0) / np.maximum(called.sum(axis=0), 1), mu)
    sib = np.where(np.isnan(X[2]), mu, X[2])
    # BLUP: weights 1/3 each on the twin node and the sib (and 1/3 on the mean 2p)
    want_blup = 2 * (mu + (node - mu) / 3 + (sib - mu) / 3)
    # equal weights: the mean over the called nodes; the twin node is called when any twin is
    nodes_called = np.stack([called.any(axis=0), ~np.isnan(X[2])])
    vals = np.stack([np.where(called.any(axis=0), node, 0.0), np.where(np.isnan(X[2]), 0.0, X[2])])
    n_c = nodes_called.sum(axis=0)
    want_eq = 2 * np.where(n_c > 0, vals.sum(axis=0) / np.maximum(n_c, 1), mu)
    # the two cases of the task: one twin missing gives the called twin's genotype
    assert node[1] == 1.0 and node[2] == 1.0 and node[4] == 0.0       # the called twin's genotype
    assert np.isclose(node[3], mu) and np.isclose(node[5], mu)       # none called: 2p
    freq = np.full(X.shape[1], p)
    for key, want in (('lin_FS', want_blup), ('lin_FS:weights=equal', want_eq)):
        for fused in (False, True):
            with _kernel.use_fused(fused):
                r = fi.impute(Bed.from_dosage(X) if fused else X, gm, key, targets=[0, 1, 2],
                              freq=freq)
            for i in range(3):
                assert np.allclose(r.par_sum[i], want, atol=1e-5), (key, fused, i)


# ---- repairs by cause -------------------------------------------------------------------------------------

def test_repairs_by_cause():
    # B = 5 targets of size 3: fine, indefinite (A-B and B-C nearly identical, A-C unrelated),
    # singular (two identical members), non-finite, s too large (tau2 below zero)
    fine = np.array([[1, .5, .25], [.5, 1, .5], [.25, .5, 1.]])
    indef = np.array([[1, .9, 0], [.9, 1, .9], [0, .9, 1.]])
    sing = np.array([[1, 1, .5], [1, 1, .5], [.5, .5, 1.]])
    nonf = fine.copy()
    nonf[0, 1] = nonf[1, 0] = np.nan
    big = fine.copy()
    K = np.stack([fine, indef, sing, nonf, big])
    s = np.array([[.5, .25, .125], [.5, .25, .5], [.5, .5, .25], [.5, .25, .125], [2., 2., 2.]])
    v = np.full(5, 0.5)
    w, tau2, c = linmod.blup_solve(K, s, v)
    assert {k: np.flatnonzero(x).tolist() for k, x in c.items()} == {
        'nonfinite': [3], 'indefinite': [1], 'singular': [2], 'tau2_clipped': [4]}
    assert np.allclose(w[0], np.linalg.solve(fine, s[0])) and np.isclose(tau2[0], 0.5 - s[0] @ w[0])
    assert np.allclose(w[3], 0) and np.isclose(tau2[3], 0.5)          # frequency only
    assert tau2[4] == 0 and np.isfinite(w).all() and (tau2 >= 0).all()
    # singular and consistent: the pseudo-inverse gives the BLUP (s in the range of K)
    assert np.allclose(sing @ w[2], s[2])
    # an empty batch
    assert linmod.blup_solve(np.zeros((0, 2, 2)), np.zeros((0, 2)), np.zeros(0))[1].size == 0
    # with a pedigree there is no repair, and the diagnostics say so
    g = design_rich()
    pl = fi.plan(g, 'lin_leq3', targets=[2, 4, 5, 6])
    assert pl.diagnostics['repairs'] == {c: 0 for c in linmod.REPAIR_CAUSES}
    r = fi.impute(np.random.default_rng(0).binomial(2, .4, (8, 6)).astype(float), g, 'lin_leq3',
                  targets=[2, 4, 5, 6], freq=np.full(6, .4))
    assert r.diagnostics['lin_leq3[blup]']['repairs']['indefinite'] == 0


# ---- engine integration -------------------------------------------------------------------------------------

def test_engine_invariance_and_formats():
    g = design_rich()
    rng = np.random.default_rng(5)
    X = rng.binomial(2, 0.4, (8, 40)).astype(float)
    X[rng.random(X.shape) < 0.2] = np.nan
    probands = np.arange(8)
    for key in ('lin_leq3', 'lin_FS:weights=equal', 'lin_eq2:weights=equal', 'lin_eq3'):
        ref = fi.impute(X, g, key, targets=probands, freq=np.full(40, .4), block_snps=40)
        for bs, nt in ((7, 1), (16, 2)):
            r = fi.impute(X, g, key, targets=probands, freq=np.full(40, .4), block_snps=bs,
                          n_threads=nt)
            assert np.array_equal(np.asarray(r.target_par_sum), np.asarray(ref.target_par_sum),
                                  equal_nan=True), key
        assert ref.options['weights'] == ('equal' if 'equal' in key else 'blup')
    # a cascade: BLUP lin_FS, then lin_leq2 equal for the rest; uncovered probands are NaN
    r = fi.impute(X, g, ['lin_FS', 'lin_leq2:weights=equal'], targets=probands, freq=np.full(40, .4))
    assert set(r.source) <= {'lin_FS[blup]', 'lin_leq2[equal]', ''}
    # plan() raises for probands the method cannot serve
    assert raises(ValueError, fi.plan, g, 'lin_FS', targets=[4])       # half sib: no couple sibs
    assert raises(ValueError, fi.plan, g, 'lin_FS:weights=equal', targets=[4])
    # mean-parent scale: weights sum, for BLUP, to what the accuracy says (T_hat is unbiased:
    # mu_T + W(g - mu))
    pl = fi.plan(g, 'lin_leq3', targets=[2])
    assert pl.scale == 2.0 and pl.theta[0] > 0.5 and pl.n_relatives[0] >= 5


def test_blup_accuracy_monotone_in_the_set():
    """Adding relatives never lowers BLUP accuracy (design: dropping informative relatives is
    never better): FS <= leq2 <= leq3 in theta for the sibs' couple."""
    g = design_rich()
    th = [fi.plan(g, k, targets=[2]).theta[0] for k in ('lin_FS', 'lin_leq2', 'lin_leq3')]
    assert th[0] <= th[1] + 1e-12 <= th[2] + 2e-12 and th[1] > th[0]
    tp = [fi.plan(g, k, targets=[2]).theta_perp[0] for k in ('lin_FS', 'lin_leq2', 'lin_leq3')]
    assert tp[0] <= tp[1] + 1e-12 <= tp[2] + 2e-12


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
