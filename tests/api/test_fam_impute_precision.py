#!/usr/bin/env python3
"""falconer.fam_impute Gaussian engine, precision form and node targets (task FI-3b):
`glaive:form=precision` (`_precision.precision_plan`), the selected inverse (Takahashi's
recurrences), `node_plan` and `impute_nodes`.

Checks:
  * the selected inverse equals the dense inverse on its pattern, on random sparse positive
    definite matrices and on Q_LL of pedigrees (with loops and inbreeding), and contains A's
    pattern;
  * the covariance form equals the precision form on simulated pedigrees (phantom parents, MZ
    pairs, inbreeding, several factorization batches): weights, tau2, theta, theta_perp, P,
    and the engine's imputed values; with an MZ pair the result equals the pedigree with one
    twin removed;
  * node targets: the precision form equals the dense covariance form (tau2, P, dosages);
    masked grandparents and unsampled sibs are recovered with calibrated tau2 in a Mendelian
    simulation (gene dropping), and two parent nodes give the parental plan's par_sum and
    tau2; node targets by weights, by columns and by the selected inverse are equal;
  * options and errors.
Simulated data only.

    python3 tests/api/test_fam_impute_precision.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import _gaussian, _precision  # noqa: E402
from test_fam_impute_gaussian import mendel, rows_matrix, three_generation  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def random_spd(n, density, seed):
    M = sp.random(n, n, density=density, random_state=seed)
    return (M @ M.T + sp.eye(n)).tocsc()


def random_pedigree(seed, n_gen=6, n_per_gen=60, p_unknown=0.1, p_geno=0.3):
    """Random mating in a small closed population over n_gen generations: loops and
    inbreeding, one large component.  Half of each generation is female.  The last generation
    is genotyped, earlier ones with probability p_geno."""
    rng = np.random.default_rng(seed)
    mo, fa, gen = [], [], []
    prev_f = prev_m = None
    for g in range(n_gen):
        females, males = [], []
        for k in range(n_per_gen):
            if g == 0:
                m_, f_ = -1, -1
            else:
                m_ = int(rng.choice(prev_f)) if rng.random() > p_unknown else -1
                f_ = int(rng.choice(prev_m)) if rng.random() > p_unknown else -1
            mo.append(m_)
            fa.append(f_)
            gen.append(g)
            (females if k % 2 == 0 else males).append(len(mo) - 1)
        prev_f, prev_m = females, males
    gen = np.array(gen)
    geno = (gen == n_gen - 1) | (rng.random(gen.size) < p_geno)
    row = np.full(gen.size, -1)
    row[geno] = np.arange(int(geno.sum()))
    return fi.FamilyGraph.from_pedigree(mo, fa, row)


def default_probands(fam):
    rows = np.flatnonzero(fam.row_node >= 0)
    node = fam.row_node[rows]
    return rows[(fam.mother[node] >= 0) | (fam.father[node] >= 0)]


def dense_w(pl, n_rows):
    return sp.csr_matrix((pl.W.data, pl.rows[pl.W.indices], pl.W.indptr),
                         shape=(pl.n_targets, n_rows)).toarray()


def assert_plans_equal(a, b, n_rows, tol=1e-10):
    assert np.array_equal(a.probands, b.probands) and np.array_equal(a.target, b.target)
    assert np.array_equal(a.slots, b.slots) and np.array_equal(a.status, b.status)
    assert np.allclose(dense_w(a, n_rows), dense_w(b, n_rows), atol=tol, rtol=0)
    for name in ('tau2', 'theta', 'theta_perp', 'var_target', 'tau2_self'):
        x, y = getattr(a, name), getattr(b, name)
        assert np.allclose(x, y, atol=tol, rtol=0, equal_nan=True), name
    assert np.allclose(a.pcov.toarray(), b.pcov.toarray(), atol=tol, rtol=0)
    assert np.array_equal(a.n_relatives, b.n_relatives)


# ---- the selected inverse -------------------------------------------------------------------------

def test_selected_inverse_dense():
    for n, dens, seed in ((1, 1.0, 0), (2, 0.5, 1), (8, 0.4, 2), (60, 0.05, 3), (150, 0.02, 4),
                          (300, 0.005, 5)):
        A = random_spd(n, dens, seed)
        si = fi.selected_inverse(A)
        Z = np.linalg.inv(A.toarray())
        assert np.allclose(si.diag(), np.diag(Z), atol=1e-12, rtol=1e-10)
        S = si.tocsr().tocoo()
        assert np.allclose(S.data, Z[S.row, S.col], atol=1e-12, rtol=1e-10)
        Ac = A.tocoo()
        e = si.entry(Ac.row, Ac.col)
        assert not np.isnan(e).any() and np.allclose(e, Z[Ac.row, Ac.col], atol=1e-12, rtol=1e-10)
        # off the pattern: NaN
        full = np.ones((n, n), dtype=bool)
        full[S.row, S.col] = False
        r, c = np.nonzero(full)
        assert np.isnan(si.entry(r, c)).all()
    # Q_LL of pedigrees: a looped, inbred one and the three-generation families
    for fam in (random_pedigree(1), three_generation(2, n_fam=40)):
        Q = fam.a_inverse()
        lat = np.flatnonzero(fam.latent)
        QLL = Q[lat][:, lat].tocsc()
        f = _precision.LDL(QLL)
        Z = np.linalg.inv(QLL.toarray())
        S = f.sinv.tocsr().tocoo()
        assert np.allclose(S.data, Z[S.row, S.col], atol=1e-12, rtol=1e-10)
        assert np.allclose(f.sinv.diag(), np.diag(Z), atol=1e-12, rtol=1e-10)
        b = np.random.default_rng(0).normal(size=(lat.size, 3))
        assert np.allclose(f.solve(b), Z @ b, atol=1e-10)
    assert random_pedigree(1).inbreeding.max() > 0
    # a looped population pedigree whose root block is a clique: inverted densely
    fam = random_pedigree(3, n_gen=6, n_per_gen=300)
    lat = np.flatnonzero(fam.latent)
    sub = _precision._restrict(fam, lat)
    sys_ = _precision.PrecisionSystem(sub.mother, sub.father, sub.D, sub.observed,
                                      max_batch=10 ** 6)
    f = sys_.factors[0]
    assert _precision._dense_tail(np.diff(f.indptr), f.n) >= _precision._DENSE_TAIL_MIN
    QLL = _precision._precision_matrix(sub.mother, sub.father, sub.D)[sys_.lat][:, sys_.lat]
    Z = np.linalg.inv(QLL.toarray())
    S = f.sinv.tocsr().tocoo()
    assert np.allclose(S.data, Z[S.row, S.col], atol=1e-12, rtol=1e-10)
    # an empty matrix
    e = _precision.LDL(sp.csc_matrix((0, 0)))
    assert e.sinv.diag().size == 0 and e.solve(np.zeros((0, 2))).shape == (0, 2)
    assert raises(ValueError, _precision.LDL, sp.csc_matrix(np.array([[1.0, 2.0], [2.0, 1.0]])))


def test_symbolic_pattern_closed():
    """The symbolic pattern holds every entry Takahashi reads (a chordal fill): checked
    directly, and against a dense Cholesky's non-zeros."""
    A = random_spd(80, 0.03, 9)
    f = _precision.LDL(A)
    ip = np.argsort(f.perm)
    B = A.toarray()[np.ix_(ip, ip)]
    Lc = np.linalg.cholesky(B)
    nzr, nzc = np.nonzero(np.abs(np.tril(Lc, -1)) > 1e-14)
    keys = set(zip(f.indices.tolist(), np.repeat(np.arange(f.n), np.diff(f.indptr)).tolist()))
    assert all((r, c) in keys for r, c in zip(nzr.tolist(), nzc.tolist()))
    for j in range(f.n):
        pj = f.indices[f.indptr[j]:f.indptr[j + 1]]
        for a in pj:
            pa = set(f.indices[f.indptr[a]:f.indptr[a + 1]].tolist())
            assert set(pj[pj > a].tolist()) <= pa
    # L D L' = B
    L = np.eye(f.n)
    col = np.repeat(np.arange(f.n), np.diff(f.indptr))
    L[f.indices, col] = f.lval
    assert np.allclose(L @ np.diag(f.d) @ L.T, B, atol=1e-12)


# ---- covariance form = precision form ---------------------------------------------------------------

def test_precision_equals_covariance():
    for fam in (three_generation(3, n_fam=80), three_generation(11, n_fam=60),
                random_pedigree(2, n_gen=5, n_per_gen=40)):
        rows = default_probands(fam)
        a = _gaussian.covariance_plan(fam, rows, degree=None)
        b = _precision.precision_plan(fam, rows)
        assert (b.solver == 'precision').all() and b.theta_perp_by is None
        assert_plans_equal(a, b, fam.n_rows)
        # several factorization batches give the same plan
        c = _precision.precision_plan(fam, rows, max_batch=7)
        assert c.diagnostics['n_batches'] > 1
        assert_plans_equal(b, c, fam.n_rows, tol=1e-12)
    # the twins and phantoms are there
    fam = three_generation(11, n_fam=60)
    assert fam.n_collapsed > 0
    b = _precision.precision_plan(fam, default_probands(fam))
    assert b.diagnostics['n_targets_phantom_parent'] > 0


def test_precision_engine_and_options():
    fam = three_generation(4, n_fam=50)
    rng = np.random.default_rng(3)
    p = rng.uniform(0.1, 0.9, 40)
    X, _ = mendel(fam, p, rng)
    G = rows_matrix(fam, X)
    G[rng.random(G.shape) < 0.03] = np.nan
    a = fi.impute(G, fam, 'glaive:degree=none', freq=p)
    b = fi.impute(G, fam, 'glaive:form=precision', freq=p, block_snps=9)
    assert np.array_equal(a.individuals, b.individuals) and np.array_equal(a.source == '', b.source == '')
    assert np.allclose(a.target_par_sum, b.target_par_sum, atol=1e-5, equal_nan=True)
    assert np.allclose(a.tau2, b.tau2, atol=1e-10, equal_nan=True)
    assert np.allclose(a.pcov.toarray(), b.pcov.toarray(), atol=1e-10)
    assert b.diagnostics['glaive']['form'] == 'precision'
    # coverage is degree none's; the plan entry; the options
    m = fi.resolve('glaive:form=precision')
    assert m.options['degree'] is None
    assert np.array_equal(m.covers(fam, a.individuals),
                          fi.resolve('glaive:degree=none').covers(fam, a.individuals))
    assert raises(ValueError, fi.resolve, 'glaive:form=precision,degree=3')
    assert fi.resolve('glaive:form=precision,degree=none').options['degree'] is None
    assert raises(ValueError, fi.resolve, 'glaive:form=dense')
    pl = fi.plan(fam, 'glaive:form=precision')
    assert isinstance(pl, fi.GaussianPlan) and (pl.solver == 'precision').all()
    ens = fi.FamilyGraph.from_ensemble([(fam, 1.0)])
    assert raises(NotImplementedError, fi.plan, ens, 'glaive:form=precision')


def test_precision_mz_pair():
    """With a twin pair the two forms agree, and equal the pedigree with one twin removed."""
    mo = [-1, 5, 0, 0, 0, -1, -1, 5, -1, 7]
    fa = [-1, 6, 1, 1, 1, -1, -1, 6, -1, 8]
    row = [-1, -1, 0, 1, 2, -1, -1, -1, -1, 3]
    g_tw = fi.FamilyGraph.from_pedigree(mo, fa, row, mz=[[2, 3]])
    row1 = [-1, -1, 0, -1, 2, -1, -1, -1, -1, 3]
    g_one = fi.FamilyGraph.from_pedigree(mo, fa, row1, n_rows=4)
    cov = _gaussian.covariance_plan(g_tw, [0, 1, 2, 3], degree=None)
    pre = _precision.precision_plan(g_tw, [0, 1, 2, 3])
    assert_plans_equal(cov, pre, 4, tol=1e-12)
    one = _precision.precision_plan(g_one, [0, 2, 3])
    Wt, Wo = dense_w(pre, 4), dense_w(one, 4)
    for r_ in (0, 2, 3):
        ta = pre.target[np.searchsorted(pre.probands, r_)]
        tb = one.target[np.searchsorted(one.probands, r_)]
        assert np.isclose(pre.tau2[ta], one.tau2[tb])
        assert np.isclose(pre.theta_perp[ta], one.theta_perp[tb])
        assert np.isclose(Wt[ta, 0], Wt[ta, 1]) and np.isclose(Wt[ta, 0] + Wt[ta, 1], Wo[tb, 0])
        assert np.allclose(Wt[ta, 2:], Wo[tb, 2:])
    # nodes too: the latent couple, with and without the twin
    nt = fi.node_plan(g_tw, [0, 1], pcov=True)
    no = fi.node_plan(g_one, [0, 1], pcov=True)
    assert np.allclose(nt.tau2, no.tau2) and np.allclose(nt.pcov.toarray(), no.pcov.toarray())


# ---- node targets -------------------------------------------------------------------------------------

def test_nodes_precision_equals_covariance():
    fam = three_generation(5, n_fam=40)
    rng = np.random.default_rng(4)
    lat = np.flatnonzero(fam.latent)
    gen = np.flatnonzero(fam.genotyped)
    nodes = np.sort(np.concatenate([rng.choice(lat, 60, replace=False),
                                    rng.choice(gen, 25, replace=False)]))
    mask = rng.choice(gen, 15, replace=False)
    a = fi.node_plan(fam, nodes, mask=mask, pcov=True, form='covariance')
    b = fi.node_plan(fam, nodes, mask=mask, pcov=True)
    assert np.allclose(a.tau2, b.tau2, atol=1e-12) and np.allclose(a.theta, b.theta, atol=1e-12)
    assert np.allclose(a.pcov.toarray(), b.pcov.toarray(), atol=1e-12)
    assert np.allclose(b.pcov.diagonal(), b.tau2, atol=1e-12)
    assert np.array_equal(a.obs_nodes, b.obs_nodes)
    assert np.array_equal(b.rows >= 0, fam.genotyped[nodes])
    # a boolean mask is the same as node indices
    mk = np.zeros(fam.n_nodes, dtype=bool)
    mk[mask] = True
    c = fi.node_plan(fam, nodes, mask=mk)
    assert np.allclose(c.tau2, b.tau2)
    # dosages
    p = rng.uniform(0.1, 0.9, 30)
    X, _ = mendel(fam, p, rng)
    G = rows_matrix(fam, X)
    G[rng.random(G.shape) < 0.05] = np.nan
    ra = fi.impute_nodes(G, fam, nodes, mask=mask, freq=p, form='covariance')
    rb = fi.impute_nodes(G, fam, nodes, mask=mask, freq=p, block_snps=4)
    assert isinstance(rb, fi.NodeImputeResult)
    assert np.allclose(ra.dosage, rb.dosage, atol=1e-5)
    assert np.allclose(rb.tau2, b.tau2) and np.array_equal(rb.rows, b.rows)
    rc = fi.impute_nodes(G, fam, nodes, mask=mask, freq=p, block_snps=30)
    assert np.array_equal(rb.dosage, rc.dosage)
    # the dosage is the plan's linear predictor
    Wd = ra.dosage - 2 * p[None, :]
    assert np.isfinite(Wd).all()
    # a masked node's own genotype is not used: changing it changes nothing
    G2 = G.copy()
    mrows = fam.row[nodes[fam.genotyped[nodes]]]
    G2[mrows] = 2.0 - np.nan_to_num(G2[mrows], nan=1.0)
    rd = fi.impute_nodes(G2, fam, nodes, mask=mask, freq=p)
    assert np.array_equal(rd.dosage, rb.dosage)


def test_nodes_solvers_equal():
    """Node targets by weights (one solve per node), by columns (tau2 and P from those solves,
    the mean solved per SNP block) and by the selected inverse (Takahashi) are equal, and
    equal the dense covariance form: a looped pedigree in one latent component, and families
    in several batches.  'auto' takes weights for a few nodes in a large component and the
    selected inverse for every latent node of small families."""
    rng = np.random.default_rng(12)
    fam = random_pedigree(3, n_gen=7, n_per_gen=100)
    lat = np.flatnonzero(fam.latent)
    gen = np.flatnonzero(fam.genotyped)
    nodes = np.sort(np.concatenate([rng.choice(lat, 12, replace=False),
                                    rng.choice(gen, 4, replace=False)]))
    mask = rng.choice(gen, 10, replace=False)
    p = rng.uniform(0.1, 0.9, 20)
    X, _ = mendel(fam, p, rng)
    G = rows_matrix(fam, X)
    G[rng.random(G.shape) < 0.05] = np.nan
    res = {s: fi.impute_nodes(G, fam, nodes, mask=mask, freq=p, pcov=True, solver=s)
           for s in ('weights', 'columns', 'takahashi', 'auto')}
    res['covariance'] = fi.impute_nodes(G, fam, nodes, mask=mask, freq=p, pcov=True,
                                        form='covariance')
    for s in ('weights', 'columns', 'takahashi'):
        assert res[s].diagnostics['node_solver'][s] == nodes.size
    assert res['auto'].diagnostics['node_solver']['weights'] == nodes.size
    a = res['weights']
    for r in res.values():
        assert np.allclose(a.dosage, r.dosage, atol=1e-5)
        assert np.allclose(a.tau2, r.tau2, atol=1e-10)
        assert np.allclose(a.pcov.toarray(), r.pcov.toarray(), atol=1e-10)
    assert np.allclose(a.pcov.diagonal(), a.tau2, atol=1e-12)
    # many nodes and few SNPs: columns beat the weights' product when the selected inverse
    # is dear; with pcov the selected inverse is never needed
    pl = fi.node_plan(fam, lat, n_snps=1, pcov=True)
    assert pl.diagnostics['node_solver']['takahashi'] == 0
    # three-generation families over several batches
    fam = three_generation(3, n_fam=60)
    lat = np.flatnonzero(fam.latent)
    p = rng.uniform(0.1, 0.9, 15)
    X, _ = mendel(fam, p, rng)
    G = rows_matrix(fam, X)
    pls = {s: fi.node_plan(fam, lat, pcov=True, solver=s, max_batch=50)
           for s in ('weights', 'columns', 'takahashi', 'auto')}
    assert pls['auto'].diagnostics['n_batches'] > 1
    pl = fi.node_plan(fam, lat, max_batch=50)
    assert pl.diagnostics['node_solver']['takahashi'] == lat.size
    for pl in pls.values():
        assert np.allclose(pls['weights'].tau2, pl.tau2, atol=1e-12)
        assert np.allclose(pls['weights'].pcov.toarray(), pl.pcov.toarray(), atol=1e-12)
    rs = [fi.impute_nodes(G, fam, lat, freq=p, solver=s, max_batch=50)
          for s in ('weights', 'columns', 'takahashi')]
    for r in rs[1:]:
        assert np.allclose(rs[0].dosage, r.dosage, atol=1e-5)
    assert raises(ValueError, fi.node_plan, fam, lat, solver='solves')


def test_masked_nodes_recovered():
    """Gene dropping through three-generation families: masked genotyped grandparents and
    unsampled (masked) sibs, and every latent node, are recovered with calibrated tau2."""
    fam = three_generation(7, n_fam=300)
    rng = np.random.default_rng(8)
    m = 400
    p = rng.uniform(0.05, 0.95, m)
    X, _ = mendel(fam, p, rng)
    G = rows_matrix(fam, X)
    sig = np.sqrt(2 * p * (1 - p))
    gp = np.flatnonzero((fam.depth == 0) & fam.genotyped)        # genotyped founders
    sibs = np.flatnonzero((fam.depth == 2) & fam.genotyped)
    sibs = rng.choice(sibs, sibs.size // 5, replace=False)
    lat = np.flatnonzero(fam.latent)
    for nodes in (np.sort(np.concatenate([gp, sibs])), lat):
        r = fi.impute_nodes(G, fam, nodes, freq=p)
        E = (r.dosage - X[nodes]) / sig                             # standardized errors
        mse = (E ** 2).mean(1)
        assert abs(mse.sum() / r.tau2.sum() - 1) < 0.03, mse.sum() / r.tau2.sum()
        slope = np.polyfit(r.tau2, mse, 1)[0]
        assert abs(slope - 1) < 0.1, slope
        # Berkson: the truth regressed on the estimate has slope 1
        a = ((X[nodes] - 2 * p) / sig).ravel()
        b = ((r.dosage - 2 * p) / sig).ravel()
        assert abs((a @ b) / (b @ b) - 1) < 0.03
        assert (r.theta > 0).mean() > 0.5 and np.all(r.theta <= 1 + 1e-12)
    # a masked sib with a genotyped, unmasked full sib has theta >= 1/4 (that sib alone)
    pl = fi.node_plan(fam, np.sort(np.concatenate([gp, sibs])))
    cp = fam.couples()
    n_chk = 0
    for s in sibs:
        c = cp.of_node[s]
        if c < 0:
            continue
        kids = cp.children_of(c)
        if np.any(fam.genotyped[kids] & ~np.isin(kids, sibs)):
            assert pl.theta[np.searchsorted(pl.nodes, s)] >= 0.25 - 1e-12
            n_chk += 1
    assert n_chk > 50


def test_nodes_give_parents():
    """The two parent nodes of each couple give the parental plan: par_sum = G_m + G_f and
    tau2_T = (P_mm + P_ff + 2 P_mf) / 4 (design 4.2)."""
    fam = three_generation(6, n_fam=40)
    rng = np.random.default_rng(2)
    p = rng.uniform(0.1, 0.9, 25)
    X, _ = mendel(fam, p, rng)
    G = rows_matrix(fam, X)
    pl = _precision.precision_plan(fam, default_probands(fam))
    ok = (pl.slots >= 0).all(1)
    par = np.unique(pl.slots[ok])
    rn = fi.impute_nodes(G, fam, par[fam.latent[par]], freq=p, pcov=True)
    rp = fi.impute(G, fam, 'glaive:form=precision', freq=p)
    P = rn.pcov.toarray()
    for t in np.flatnonzero(ok)[:80]:
        m_, f_ = pl.slots[t]
        val, var = 0.0, 0.0
        idx = []
        for s in (m_, f_):
            if fam.genotyped[s]:
                val = val + G[fam.row[s]]
            else:
                k = int(np.searchsorted(rn.nodes, s))
                val = val + rn.dosage[k]
                idx.append(k)
        var = 0.25 * P[np.ix_(idx, idx)].sum() if idx else 0.0
        assert np.isclose(pl.tau2[t], var, atol=1e-12)
        prow = np.flatnonzero(pl.target == t)[0]
        k = int(np.searchsorted(rp.individuals, pl.probands[prow]))
        assert np.allclose(rp.par_sum[k], val, atol=1e-4)


def test_nodes_options_and_errors():
    fam = three_generation(1, n_fam=20)
    rng = np.random.default_rng(0)
    p = rng.uniform(0.1, 0.9, 12)
    X, _ = mendel(fam, p, rng)
    G = rows_matrix(fam, X)
    lat = np.flatnonzero(fam.latent)[:10]
    assert raises(NotImplementedError, fi.impute_nodes, G, fam, lat, 'uaf_pop', freq=p)
    assert raises(NotImplementedError, fi.impute_nodes, G, fam, lat, 'glaive:mean=pc', freq=p)
    assert raises(ValueError, fi.impute_nodes, G, fam, lat, 'glaive:degree=2', freq=p)
    r0 = fi.impute_nodes(G, fam, lat, 'glaive:degree=none', freq=p)
    r1 = fi.impute_nodes(G, fam, lat, freq=p)
    assert np.array_equal(r0.dosage, r1.dosage)
    assert raises(ValueError, fi.node_plan, fam, [fam.n_nodes])
    assert raises(ValueError, fi.node_plan, fam, [lat[0], lat[0]])
    assert raises(ValueError, fi.node_plan, fam, lat, form='sparse')
    assert raises(ValueError, fi.node_plan, fam, lat, mask=np.zeros(3, dtype=bool))
    # an isolated latent founder: the prior
    mo = list(fam.mother) + [-1]
    fa = list(fam.father) + [-1]
    row = list(fam.row) + [-1]
    g2 = fi.FamilyGraph.from_pedigree(mo, fa, row, n_rows=fam.n_rows)
    r = fi.impute_nodes(G, g2, [g2.n_nodes - 1], freq=p)
    assert np.allclose(r.tau2, 1.0) and np.allclose(r.theta, 0.0)
    assert np.allclose(r.dosage, 2 * p[None, :])
    # a SNP without a usable frequency is NaN
    q = p.copy()
    q[3] = np.nan
    r = fi.impute_nodes(G, fam, lat, freq=q)
    assert np.isnan(r.dosage[:, 3]).all() and np.isfinite(np.delete(r.dosage, 3, 1)).all()
    # sites, frame, table
    r = fi.impute_nodes(G, fam, lat, freq=p, sites=[1, 5, 7])
    assert r.dosage.shape == (lat.size, 3) and np.array_equal(r.sites, [1, 5, 7])
    assert np.allclose(r.dosage, r1.dosage[:, [1, 5, 7]], atol=1e-6)
    assert list(r.frame().columns) == ['node', 'row', 'theta', 'tau2']
    assert r.options['form'] == 'precision' and r.pcov is None
    # no nodes
    r = fi.impute_nodes(G, fam, np.zeros(0, dtype=np.int64), freq=p)
    assert r.dosage.shape == (0, 12)


def test_precision_with_pc_mean_and_structure_graphs():
    """After FI-4 and FI-6: the precision form on the PC mean equals the covariance form there
    (the plan carries the same slots and representative rows), and it refuses a from_structure
    graph (moment tables have no A^-1) and the realized kinship mode."""
    from test_fam_impute_pc import demes
    from test_fam_impute_structure import both_graphs, genotype_subset, local_pedigree
    s = demes(300, 12, 3, 30, 0.08, seed=4, miss=0.05)
    G = s['G']
    n = G.shape[0]
    mo, fa, kids = s['mo'].copy(), s['fa'].copy(), s['kids']
    fa[kids[:3]] = -1                                       # a phantom father
    n_lat = 4
    mother = np.concatenate([mo, np.full(n_lat, -1)])
    father = np.concatenate([fa, np.full(n_lat, -1)])
    row = np.concatenate([np.arange(n), np.full(n_lat, -1)])
    for f in range(2):                                      # two families with latent parents
        ks = kids[3 * (f + 2):3 * (f + 3)]
        mother[ks] = n + 2 * f
        father[ks] = n + 2 * f + 1
    fam = fi.FamilyGraph.from_pedigree(mother, father, row)
    m = fi.MeanModel.pc(G, np.arange(30), fam, n_pcs=2, unrelated=s['out'], seed=1)
    a = fi.plan(fam, 'glaive:mean=pc,degree=none', targets=kids, mean=m)
    b = fi.plan(fam, 'glaive:mean=pc,form=precision', targets=kids, mean=m)
    assert b.key == 'glaive[pc]' and (b.solver == 'precision').all()
    assert np.allclose(dense_w(a, n), dense_w(b, n), atol=1e-10)
    assert np.allclose(a.tau2, b.tau2, atol=1e-10)
    ra = fi.impute(G, fam, 'glaive:mean=pc,degree=none', targets=kids, mean=m)
    rb = fi.impute(G, fam, 'glaive:mean=pc,form=precision', targets=kids, mean=m)
    assert np.allclose(np.asarray(ra.target_par_sum), np.asarray(rb.target_par_sum), atol=1e-4)
    # structure graphs and the realized mode
    mo, fa, sex, row = local_pedigree(11, n0=20, n_gen=3)
    mo, fa, sex, row, nodes = genotype_subset(mo, fa, sex, row, 3, 0.75, 0.0)
    fam, sg, _ = both_graphs(mo, fa, sex, row, nodes)
    assert raises(NotImplementedError, fi.plan, sg, 'glaive:form=precision')
    rng = np.random.default_rng(0)
    p = rng.uniform(0.1, 0.9, 10)
    Gs = rng.binomial(2, p, size=(nodes.size, p.size)).astype(float)
    assert raises(NotImplementedError, fi.impute, Gs, fam, 'glaive:form=precision', freq=p,
                  kinship='realized')
    assert fi.impute(Gs, fam, 'glaive:form=precision', freq=p).source.size > 0


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
