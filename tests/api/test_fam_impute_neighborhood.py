#!/usr/bin/env python3
"""falconer.fam_impute dense-cohort path (task FI-7): capped-neighborhood solves and the
two-conditioning-set cross-target covariance (design 8.6, `_neighborhood`).

Checks:
  * uncapped neighborhoods reproduce the dense (component) form exactly where each target's
    neighborhood is its whole group: weights, tau2 and the full P, on the pedigree graph and on
    `FamilyGraph.from_structure`;
  * the two-set P equals the exact error covariance of the neighborhood BLUPs, computed by
    brute force from the dense kinship of the pedigree with every phantom parent made an
    explicit founder; on both graph types, capped and uncapped, with MZ twins;
  * the cap keeps the representative child and the members of highest s, and each capped
    target is the direct solve on its kept set;
  * Monte Carlo: realized covariances of the BLUP errors over gene-dropped SNPs match P;
  * realized mode: with realized = expected kinship the two-set P is the expected one.
Simulated data only.

    python3 tests/api/test_fam_impute_neighborhood.py        (or: pytest tests/api)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p_ in (ROOT, HERE):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import _kinship  # noqa: E402
from falconer.ped_impute.result import FamilyStructure  # noqa: E402

import test_fam_impute_gaussian as tga  # noqa: E402
import test_fam_impute_structure as tst  # noqa: E402


# ---- pedigrees --------------------------------------------------------------------------------

def three_generation(seed, n_fam=60, p_out=0.35, p_gp=0.2, p_mid=0.35, p_unknown=0.1,
                     p_twin=0.03):
    """`test_fam_impute_gaussian.three_generation` with the genotyping shares as arguments:
    with p_out = 0 (outsiders never genotyped) every genotyped node of a family is within
    degree 3 of every target's children, so a target's neighborhood is its whole group."""
    rng = np.random.default_rng(seed)
    mo, fa, gen, out_, twin = [], [], [], [], []

    def add(m, f, g, outsider=False):
        mo.append(m)
        fa.append(f)
        gen.append(g)
        out_.append(outsider)
        return len(mo) - 1
    for _ in range(n_fam):
        gm, gf = add(-1, -1, 0), add(-1, -1, 0)
        for _ in range(int(rng.integers(2, 4))):
            c = add(gm, gf, 1)
            o = add(-1, -1, 1, True)
            female = rng.random() < 0.5
            unknown = rng.random() < p_unknown
            for _ in range(int(rng.integers(1, 4))):
                m_, f_ = (c, o) if female else (o, c)
                if unknown:
                    f_ = -1 if female else f_
                    m_ = m_ if female else -1
                k = add(m_, f_, 2)
                if rng.random() < p_twin:
                    twin.append((k, add(m_, f_, 2)))
    gen, out_ = np.array(gen), np.array(out_)
    n = gen.size
    pg = np.where(gen == 2, 1.0, np.where(gen == 1, np.where(out_, p_out, p_mid), p_gp))
    geno = rng.random(n) < pg
    for a, b in twin:
        geno[a] = geno[b] = True
    row = np.full(n, -1)
    row[geno] = np.arange(int(geno.sum()))
    return fi.FamilyGraph.from_pedigree(mo, fa, row, mz=[list(t) for t in twin])


def plan(fam, key, **kw):
    return fi.plan(fam, key, **kw)


def same_numbers(p1, p2, tol=1e-10):
    """`test_fam_impute_structure.check_same_plan` without the solver labels: weights, tau2,
    theta, theta_perp, Var(T), status, tau2_self and P."""
    from dataclasses import replace
    tst.check_same_plan(p1, replace(p2, solver=p1.solver), tol=tol, decomposition=False)


# ---- brute force --------------------------------------------------------------------------------

def brute_pcov(mother, father, row_node, pl):
    """(t, t) exact error covariance of a GaussianPlan's targets: the pedigree (mother,
    father over nodes) with each phantom parent an explicit founder, its dense kinship, and
    the error coefficients c_t = (e_M + e_F) / 2 - w_t over nodes."""
    mo, fa = np.array(mother, dtype=np.int64), np.array(father, dtype=np.int64)
    N = mo.size
    slots = pl.slots.copy()
    extra = 0
    for t, k in zip(*np.nonzero(slots < 0)):
        new = N + extra
        extra += 1
        (mo if k == 0 else fa)[pl.rep[t]] = new
        slots[t, k] = new
    mo = np.concatenate([mo, np.full(extra, -1)])
    fa = np.concatenate([fa, np.full(extra, -1)])
    K = 2.0 * _kinship.kinship_matrix(mo, fa)
    C = np.zeros((pl.n_targets, N + extra))
    Wd = pl.W.toarray()
    for t in range(pl.n_targets):
        C[t, slots[t, 0]] += 0.5
        C[t, slots[t, 1]] += 0.5
        np.add.at(C[t], row_node[pl.rows], -Wd[t])
    return C @ K @ C.T


def check_against_brute(pl, B, tol=1e-10):
    """The stored entries of pl.pcov equal B, the diagonal is tau2, and every pair of
    neighborhood targets that is not stored is a pair the degree cap leaves out."""
    P = pl.pcov.tocoo()
    assert np.allclose(P.data, B[P.row, P.col], atol=tol, rtol=0), \
        np.abs(P.data - B[P.row, P.col]).max()
    assert np.allclose(pl.pcov.diagonal(), pl.tau2, atol=1e-12)
    assert np.allclose(np.diag(B), pl.tau2, atol=tol)
    off = P.row != P.col
    return int(off.sum())


# ---- uncapped = dense ---------------------------------------------------------------------------

def test_uncapped_neighborhoods_equal_dense_form():
    """Where each neighborhood is its whole group, the neighborhood path (every target on its
    own set, two-set P between them) reproduces the joint component solve exactly."""
    for seed in (1, 2):
        fam = three_generation(seed, n_fam=40, p_out=0.0)
        dense = plan(fam, 'glaive')
        nb = plan(fam, 'glaive:max_component=1,max_relatives=none')
        assert (dense.solver == 'component').all() and (nb.solver == 'neighborhood').all()
        assert nb.diagnostics['solvers']['neighborhood'] == nb.n_targets
        assert nb.diagnostics['max_relatives'] is None
        same_numbers(dense, nb)
        # every pair of a family is stored on both sides
        assert dense.pcov.nnz == nb.pcov.nnz
        assert nb.diagnostics['pcov_two_set_pairs'] == (nb.pcov.nnz - nb.n_targets) // 2
    # the same through the moment tables (no MZ twins: FamilyStructure.from_pedigree)
    fam = three_generation(3, n_fam=40, p_out=0.0, p_twin=0.0)
    nodes = np.flatnonzero(fam.row >= 0)
    nodes = nodes[np.argsort(fam.row[nodes])]
    fs = FamilyStructure.from_pedigree({'mother': fam.mother, 'father': fam.father}, nodes)
    sg = fi.FamilyGraph.from_structure(fs)
    rows = np.arange(fam.n_rows)
    rows = rows[(fam.mother[fam.row_node[rows]] >= 0) | (fam.father[fam.row_node[rows]] >= 0)]
    d1 = plan(sg, 'glaive', targets=rows)
    n1 = plan(sg, 'glaive:max_component=1,max_relatives=none', targets=rows)
    same_numbers(d1, n1)
    same_numbers(plan(fam, 'glaive:max_component=1,max_relatives=none', targets=rows), n1)


# ---- exact two-set P ------------------------------------------------------------------------------

def test_two_set_pcov_exact():
    """Two-set P against the brute-force error covariance; capped and uncapped; phantom
    parents and MZ twins; pedigree and moment-table graphs."""
    fam = three_generation(7, n_fam=50)
    assert fam.n_collapsed > 0
    n_off = 0
    for key in ('glaive:max_component=1,max_relatives=none', 'glaive:max_component=1,max_relatives=4',
                'glaive:max_component=1,degree=2,max_relatives=3', 'glaive:max_component=8'):
        pl = plan(fam, key)
        assert (pl.slots < 0).any()
        B = brute_pcov(fam.mother, fam.father, fam.row_node, pl)
        n_off += check_against_brute(pl, B)
        # stored pairs: neighborhood targets whose children are within the degree cap
        d = 2 if 'degree=2' in key else 3
        nbt = np.flatnonzero(pl.solver == 'neighborhood')
        P = pl.pcov.tocsr()
        cp = fam.couples()
        kids = {}
        for t in nbt:
            c = cp.of_node[pl.rep[t]]
            kk = cp.children_of(c) if (pl.slots[t] >= 0).all() and c >= 0 else [pl.rep[t]]
            kids[t] = [k for k in kk if fam.genotyped[k]]
        for t in nbt[::7]:
            for u in nbt:
                if u == t or pl.group[u] == pl.group[t] and pl.solver[t] == 'component':
                    continue
                near = any(0 < fam.degree(a, b) <= d or a == b
                           for a in kids[t] for b in kids[u])
                stored = P[t, u] != 0 or abs(B[t, u]) < 1e-15
                assert stored or not near, (key, t, u)
    assert n_off > 100
    # moment tables: random multi-generation pedigrees with masked mothers
    for seed in (3, 5):
        mo, fa, sex, row = tst.local_pedigree(seed)
        mo, fa, sex, row, nodes = tst.genotype_subset(mo, fa, sex, row, 7, 0.7, 0.15)
        pg, sg, fs = tst.both_graphs(mo, fa, sex, row, nodes)
        rows = np.flatnonzero(pg.row_node >= 0)
        nd = pg.row_node[rows]
        targets = rows[(pg.mother[nd] >= 0) | (pg.father[nd] >= 0)]
        for key in ('glaive:max_component=1,max_relatives=none',
                    'glaive:max_component=1,max_relatives=5'):
            p1 = plan(pg, key, targets=targets)
            p2 = plan(sg, key, targets=targets)
            tst.check_same_plan(p1, p2, tol=1e-10, decomposition=False)
            B = brute_pcov(pg.mother, pg.father, pg.row_node, p1)
            assert check_against_brute(p1, B) > 0
            assert check_against_brute(p2, B) > 0



def test_set_pairs_match_relatives_search():
    """The two-set pairs read off the uncapped sets (`set_pairs`, what the plans use) are those
    of the relatives search (`neighbor_pairs`): pedigree and moment-table graphs, degree caps
    2, 3 and none, with phantom parents and MZ twins."""
    from falconer.fam_impute import _gaussian, _neighborhood

    def both(fam, targets, degree):
        tg = _gaussian.targets_of(fam, targets)
        groups = _gaussian._groups(fam, tg, degree, 1)
        sets = _gaussian._uncapped_sets(groups)
        ts = np.array(sorted(sets), dtype=np.int64)
        kids = [_gaussian._children_nodes(fam, tg, int(x)) for x in ts]
        kdeg = 3 if degree is None else degree
        a1, b1 = _neighborhood.neighbor_pairs(fam, kids, kdeg)
        a2, b2 = _neighborhood.set_pairs(fam.n_nodes, [sets[int(x)] for x in ts], kids)
        assert np.array_equal(a1, a2) and np.array_equal(b1, b2)
        return a1.size

    n = 0
    fam = three_generation(7, n_fam=50)
    assert fam.n_collapsed > 0
    rows = np.flatnonzero(fam.row_node >= 0)
    nd = fam.row_node[rows]
    targets = rows[(fam.mother[nd] >= 0) | (fam.father[nd] >= 0)]
    for degree in (2, 3, None):
        n += both(fam, targets, degree)
    mo, fa, sex, row = tst.local_pedigree(5)
    mo, fa, sex, row, nodes = tst.genotype_subset(mo, fa, sex, row, 7, 0.7, 0.15)
    pg, sg, fs = tst.both_graphs(mo, fa, sex, row, nodes)
    rows = np.flatnonzero(pg.row_node >= 0)
    nd = pg.row_node[rows]
    targets = rows[(pg.mother[nd] >= 0) | (pg.father[nd] >= 0)]
    for g in (pg, sg):
        n += both(g, targets, 3)
    assert n > 100

# ---- the cap --------------------------------------------------------------------------------------

def test_cap_keeps_highest_s():
    fam = three_generation(9, n_fam=40)
    unc = plan(fam, 'glaive:max_component=1,max_relatives=none')
    cap = 4
    pl = plan(fam, 'glaive:max_component=1,max_relatives=%d' % cap)
    assert pl.diagnostics['max_relatives'] == cap and pl.diagnostics['n_sets_capped'] > 0
    assert pl.diagnostics['max_neighborhood_obs'] <= cap
    assert np.all(pl.tau2 >= unc.tau2 - 1e-12)
    assert (pl.tau2 > unc.tau2 + 1e-6).any()
    cp = fam.couples()
    n_checked = 0
    for t in range(pl.n_targets):
        a, b = pl.slots[t]
        c = cp.of_node[pl.rep[t]]
        if a < 0 or b < 0 or c < 0:
            continue
        kids = cp.children_of(c)
        kids = kids[fam.genotyped[kids]]
        rel = fam.relatives(kids, 3, genotyped_only=True)
        par = [x for x in (a, b) if fam.genotyped[x]]
        full = np.unique(np.concatenate([kids, rel.nodes, par]).astype(np.int64))
        s = fam.kinship(np.full(full.size, a), full) + fam.kinship(np.full(full.size, b), full)
        if full.size <= cap:
            continue
        o = np.lexsort((full, -s, full != pl.rep[t]))
        kept = np.sort(full[o[:cap]])
        K = 2 * fam.kinship_matrix(kept)
        sk = fam.kinship(np.full(kept.size, a), kept) + fam.kinship(np.full(kept.size, b), kept)
        V = 0.5 * (fam.kinship(a, a) + fam.kinship(b, b) + 2 * fam.kinship(a, b))
        w = np.linalg.solve(K, sk)
        assert np.isclose(pl.tau2[t], V - sk @ w)
        rows, wt = pl.weights_of(t)
        dense = dict(zip(fam.row_node[rows].tolist(), wt.tolist()))
        got = np.array([sum(v for r_, v in zip(fam.row_node[rows], wt) if r_ == x) for x in kept])
        assert set(dense) <= set(kept.tolist())
        assert np.allclose(got, w, atol=1e-10)
        n_checked += 1
    assert n_checked > 10


# ---- Monte Carlo ----------------------------------------------------------------------------------

def test_two_set_pcov_monte_carlo():
    """Realized covariances of the neighborhood BLUPs' errors over gene-dropped SNPs match the
    two-set P (z-scores of the related pairs, and the sum)."""
    fam = three_generation(11, n_fam=150)
    m = 3000
    rng = np.random.default_rng(5)
    p = rng.uniform(0.05, 0.95, m)
    X, PH = tga.mendel(fam, p, rng)
    G = tga.rows_matrix(fam, X)
    sig = np.sqrt(2 * p * (1 - p))
    for key in ('glaive:max_component=1,max_relatives=none',
                'glaive:max_component=1,max_relatives=4'):
        pl = plan(fam, key)
        T = tga.true_T(fam, pl, X, PH)
        That = 2 * p + pl.W @ (G[pl.rows] - 2 * p)
        E = (That - T) / sig                                       # (t, m) standardized errors
        mse = (E ** 2).mean(1)
        assert abs(mse.sum() / pl.tau2.sum() - 1) < 0.02
        # z-scores of the realized covariances (targets observed exactly, tau2 = 0, have
        # zero errors and are left out)
        live = pl.tau2 > 1e-6
        P = pl.pcov.tocoo()
        off = (P.row < P.col) & live[P.row] & live[P.col]
        rr, cc, vv = P.row[off], P.col[off], P.data[off]
        assert rr.size > 200
        for prod, want in ((E[rr] * E[cc], vv), (E[live] ** 2, pl.tau2[live])):
            z = (prod.mean(1) - want) / (prod.std(1) / np.sqrt(m))
            assert abs(z.mean()) < 0.15 and 0.85 < z.std() < 1.15, (key, z.mean(), z.std())
            assert np.abs(z).max() < 5.0, (key, np.abs(z).max())
        big = np.abs(vv) > 1e-3
        real = (E[rr] * E[cc]).mean(1)
        assert big.sum() > 100 and abs(real[big].sum() / vv[big].sum() - 1) < 0.03


# ---- realized mode --------------------------------------------------------------------------------

def test_realized_two_set():
    mo, fa, sex, row = tst.local_pedigree(3)
    mo, fa, sex, row, nodes = tst.genotype_subset(mo, fa, sex, row, 7, 0.7, 0.0)
    pg, sg, fs = tst.both_graphs(mo, fa, sex, row, nodes)
    rows = np.flatnonzero(pg.row_node >= 0)
    nd = pg.row_node[rows]
    targets = rows[(pg.mother[nd] >= 0) | (pg.father[nd] >= 0)]
    phi = pg.kinship_matrix(pg.row_node[np.arange(pg.n_rows)])
    sr = fi.FamilyGraph.from_structure(fs, realized=phi)
    key = 'glaive:max_component=1,max_relatives=6'
    pe = fi.plan(sg, key, targets=targets)
    pr = fi.plan(sr, key, targets=targets, options={'kinship': 'realized'})
    assert pr.diagnostics['kinship'] == 'realized'
    assert pr.diagnostics['pcov_two_set_pairs'] == pe.diagnostics['pcov_two_set_pairs'] > 0
    assert 'pcov_offdiag_skipped_repaired' not in pr.diagnostics
    assert np.allclose(pr.pcov.toarray(), pe.pcov.toarray(), atol=1e-10)
    # noisy realized kinship: finite, symmetric, diagonal tau2
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.01, phi.shape)
    noisy = phi + np.triu(noise, 1) + np.triu(noise, 1).T
    sn = fi.FamilyGraph.from_structure(fs, realized=noisy)
    pn = fi.plan(sn, key, targets=targets, options={'kinship': 'realized'})
    A = pn.pcov.toarray()
    assert np.isfinite(A).all() and np.allclose(A, A.T)
    assert np.allclose(np.diag(A), pn.tau2)
    n_pairs = pn.diagnostics['pcov_two_set_pairs']
    n_skip = pn.diagnostics.get('pcov_offdiag_skipped_repaired', 0)
    assert n_pairs + n_skip == pe.diagnostics['pcov_two_set_pairs']


def test_engine_pcov_and_diagnostics():
    """The engine's FamImputeResult.pcov carries the two-set entries."""
    fam = three_generation(4, n_fam=30)
    m = 50
    rng = np.random.default_rng(2)
    p = rng.uniform(0.1, 0.9, m)
    X, _ = tga.mendel(fam, p, rng)
    G = tga.rows_matrix(fam, X)
    r = fi.impute(G, fam, 'glaive:max_component=1,max_relatives=5', freq=p)
    pl = fi.plan(fam, 'glaive:max_component=1,max_relatives=5')
    assert r.pcov is not None
    P = r.pcov.tocoo()
    assert (P.row != P.col).sum() == 2 * pl.diagnostics['pcov_two_set_pairs']
    d = r.diagnostics['glaive']
    assert d['solvers']['neighborhood'] == pl.n_targets and d['max_relatives'] == 5


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)
