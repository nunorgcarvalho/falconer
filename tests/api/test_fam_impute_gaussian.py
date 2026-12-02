#!/usr/bin/env python3
"""falconer.fam_impute Gaussian engine, covariance form (task FI-3a): the `glaive` method,
`FamilyGraph.from_pairs` (the augmented pedigree of a pair table) and
`FamilyGraph.from_ensemble` (weighted alternative pedigrees).

Checks:
  * glaive's own test fixtures (tests/test_core.py, test_decomposition.py,
    test_simulation.py of the glaive repository), analytically;
  * parity with glaive itself on those fixtures and on random pair tables: weights, theta,
    theta_perp, tau2, Var(T), relative counts, the source classes, the theta_perp
    decomposition, P, and which probands share a row (glaive is imported from its checkout,
    GLAIVE_PATH or /n/groups/price/nuno/glaive; those checks are skipped without it);
  * the closed forms of design Table A1 and the identity theta_perp = (K^-1)_ii - 1;
  * calibration on a Mendelian simulation (gene dropping through a three-generation
    pedigree): realized error variance against tau2, realized r^2 against theta, the Berkson
    slope, and P's off-diagonal entries;
  * MZ twins as one node; neighborhood solves of oversized groups; P in the result; the
    mixture over an ensemble against a Monte Carlo over pedigrees.
Simulated data only.

    python3 tests/api/test_fam_impute_gaussian.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import _gaussian  # noqa: E402

GLAIVE_PATH = os.environ.get('GLAIVE_PATH', '/n/groups/price/nuno/glaive')


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def glaive():
    """glaive's modules (io_relatedness, pedigree, solve, kinship), or None."""
    if os.path.isdir(GLAIVE_PATH) and GLAIVE_PATH not in sys.path:
        sys.path.append(GLAIVE_PATH)
    try:
        from glaive import io_relatedness, kinship, pedigree, solve
    except Exception:
        return None
    return io_relatedness, pedigree, solve, kinship


def plan(fam, rows, **kw):
    """The covariance-form plan of `rows` (no coverage filter)."""
    return _gaussian.covariance_plan(fam, np.sort(np.asarray(rows, dtype=np.int64)), **kw)


def weights_by_row(pl, t):
    r, w = pl.weights_of(t)
    return dict(zip(r.tolist(), w.tolist()))


def proband_values(pl, row):
    k = int(np.searchsorted(pl.probands, row))
    assert pl.probands[k] == row
    return int(pl.target[k])


# ---- glaive's fixtures, analytically ----------------------------------------------------------

def pairs_graph(edges, parents=None, n_rows=None):
    """from_pairs on (row1, row2, kind) edges and {child: [father, mother]} genotyped parents."""
    r1 = [e[0] for e in edges]
    r2 = [e[1] for e in edges]
    kd = [e[2] for e in edges]
    n = n_rows or (max([max(e[0], e[1]) for e in edges] + [0] +
                       [max([c] + list(p)) for c, p in (parents or {}).items()]) + 1)
    mrow = frow = None
    if parents:
        mrow = np.full(n, -1)
        frow = np.full(n, -1)
        for c, (fa, mo) in parents.items():
            frow[c], mrow[c] = fa, mo
    return fi.FamilyGraph.from_pairs(r1, r2, kd, n_rows=n, mother_row=mrow, father_row=frow)


def test_glaive_core_fixtures():
    # lone proband: weight 1/2, theta 1/2, theta_perp 0
    g = fi.FamilyGraph.from_pedigree([-1], [-1], [0])
    pl = plan(g, [0])
    assert np.isclose(pl.theta[0], 0.5) and np.isclose(pl.theta_perp[0], 0.0)
    assert np.isclose(weights_by_row(pl, 0)[0], 0.5)
    # trio: the parents' mean exactly, nothing on the proband
    g = pairs_graph([], {0: [1, 2]}, n_rows=3)
    pl = plan(g, [0])
    w = weights_by_row(pl, 0)
    assert np.isclose(pl.theta[0], 1) and np.isclose(pl.theta_perp[0], 1)
    assert np.isclose(w[1], 0.5) and np.isclose(w[2], 0.5) and abs(w.get(0, 0.0)) < 1e-9
    assert pl.status.tolist() == [[0, 0]] and np.isclose(pl.tau2[0], 0, atol=1e-12)
    # proband plus one full sib: 1/3 each, theta 2/3, theta_perp 1/3; one shared target
    g = pairs_graph([(0, 1, 'FS')])
    pl = plan(g, [0, 1])
    assert pl.n_targets == 1 and pl.target.tolist() == [0, 0]
    assert np.isclose(pl.theta[0], 2 / 3) and np.isclose(pl.theta_perp[0], 1 / 3)
    assert np.allclose(list(weights_by_row(pl, 0).values()), [1 / 3, 1 / 3])
    # half sib (degree 2) and first cousin (degree 3): theta_perp 1/15 and 1/63
    hs = plan(pairs_graph([(0, 1, 'deg2')]), [0])
    co = plan(pairs_graph([(0, 1, 'deg3')]), [0])
    assert np.isclose(hs.theta_perp[0], 1 / 15) and np.isclose(hs.theta[0], 8 / 15)
    assert np.isclose(co.theta_perp[0], 1 / 63) and 0 < co.theta_perp[0] < hs.theta_perp[0]
    # first cousins have kinship 1/16
    g = pairs_graph([(0, 1, 'deg3')])
    assert np.isclose(g.kinship(g.node_of([0])[0], g.node_of([1])[0]), 1 / 16)


def test_glaive_decomposition_fixtures():
    # X (row 0) has genotyped parent P (1); U (2) is P's full sib; GP (3) is P's parent
    g = pairs_graph([(1, 2, 'FS')], {0: [1, -1], 1: [3, -1], 2: [3, -1]})
    pl = plan(g, [0])
    assert set(pl.classes[0].split(';')) == {'self', 'parent', 'avuncular', 'grandparent'}
    node = g.node_of
    rep, slots = node([0])[0], pl.slots[0]
    others = node([1, 2, 3])
    two_phi = 2 * g.kinship(others, rep)
    deg, types = _gaussian.classify(g, rep, slots, others, two_phi, g.assumed)
    assert list(zip(deg.tolist(), types)) == [(1, 'parent'), (2, 'avuncular'), (2, 'grandparent')]
    # degree-convention collateral relatives have a degree but no type
    for kind, d in (('deg2', 2), ('deg3', 3)):
        g = pairs_graph([(0, 1, kind)])
        n0, n1 = g.node_of([0, 1])
        deg, types = _gaussian.classify(g, n0, [g.mother[n0], g.father[n0]], [n1],
                                        2 * g.kinship([n1], n0), g.assumed)
        assert deg.tolist() == [d] and types == [None]
        assert plan(g, [0]).classes[0] == 'deg%d;self' % d
    # a certain half sib through a shared genotyped parent
    g = pairs_graph([], {0: [2, -1], 1: [2, -1]}, n_rows=3)
    pl = plan(g, [0])
    assert 'half_sib' in pl.classes[proband_values(pl, 0)].split(';')
    # the decomposition: FS positive, deg_eq1 at least FS, absent classes 0
    g = pairs_graph([(0, 1, 'FS'), (0, 2, 'FS')])
    pl = plan(g, [0, 1, 2])
    by = dict(zip(pl.categories, pl.theta_perp_by[0]))
    assert by['FS'] > 0 and by['deg_eq1'] >= by['FS'] - 1e-12
    assert by['deg_eq2'] == 0 and by['grandparent'] == 0
    # MZ twins are one node: the pair (0, 1) plus a full sib 2 is a sibship of two people
    g = pairs_graph([(0, 1, 'MZ'), (0, 2, 'FS'), (1, 2, 'FS')])
    pl = plan(g, [0, 1, 2])
    assert g.n_collapsed == 1 and pl.n_targets == 1
    assert np.isclose(pl.theta[0], 2 / 3)
    w = weights_by_row(pl, 0)
    assert np.isclose(w[0] + w[1], 1 / 3) and np.isclose(w[0], w[1]) and np.isclose(w[2], 1 / 3)


def mendel(fam, p, rng, phantom=True):
    """Gene dropping through `fam` (Mendelian transmission, unlinked SNPs).  Returns
    (X, Tph): X (n_nodes, m) genotypes of every node, and for each node with an unknown
    parent the genotypes of that phantom founder ((n_nodes, 2, m), NaN where known)."""
    n, m = fam.n_nodes, p.size
    X = np.zeros((n, m))
    PH = np.full((n, 2, m), np.nan)
    for v in fam.order:
        par = (fam.mother[v], fam.father[v])
        if par[0] < 0 and par[1] < 0 and not phantom:
            X[v] = rng.binomial(2, p)
            continue
        g = np.zeros(m)
        for k, q in enumerate(par):
            if q >= 0:
                g += rng.binomial(1, X[q] / 2.0)
            else:
                PH[v, k] = rng.binomial(2, p)
                g += rng.binomial(1, PH[v, k] / 2.0)
        X[v] = g
    return X, PH


def rows_matrix(fam, X):
    """(n_rows, m) genotypes of the graph's rows (MZ members share their node's)."""
    G = np.zeros((fam.n_rows, X.shape[1]))
    for v in np.flatnonzero(fam.genotyped):
        G[fam.rows_of(v)] = X[v]
    return G


def true_T(fam, pl, X, PH):
    """(t, m) mean parent of each target of a GaussianPlan."""
    T = np.zeros((pl.n_targets, X.shape[1]))
    for t in range(pl.n_targets):
        for k in (0, 1):
            s = pl.slots[t, k]
            T[t] += 0.5 * (X[s] if s >= 0 else PH[pl.rep[t], k])
    return T


# ---- parity with glaive -----------------------------------------------------------------------

def _ids(rows):
    return ['%05d' % r for r in rows]


def glaive_solutions(G, edges, parents, genotyped):
    """glaive's per-proband solutions (its impute.py loop, every couple kept): dict proband id ->
    CoupleSolution, the per-component P blocks, couple of each proband, MZ aliases."""
    import pandas as pd
    io_rel, ped_mod, solve, _ = G
    e = pd.DataFrame([(a, b, k, 0.0) for a, b, k in edges],
                     columns=['IID1', 'IID2', 'rel_type', 'relatedness'])
    pt = None
    if parents:
        pt = pd.DataFrame([(c, fa or '', mo or '') for c, (fa, mo) in sorted(parents.items())],
                          columns=['IID', 'FATHER_ID', 'MOTHER_ID'])
    inp = io_rel.build_inputs(e, pt, set(genotyped), None)
    ped = ped_mod.build_pedigree(inp.observed, inp.fs_groups, inp.child_parents, inp.deg_edges)
    couple_probands = {}
    for pr in sorted(inp.requested_probands):
        couple_probands.setdefault(ped.couple_of[pr], []).append(pr)
    comps = solve.connected_components(ped.parents)
    node_comp = {n: i for i, c in enumerate(comps) for n in c}
    comp_t = {}
    for cid in couple_probands:
        comp_t.setdefault(node_comp[ped.couple_parents[cid][0]], []).append(cid)
    sols, blocks = {}, []
    obs = set(ped.observed)
    for ci in sorted(comp_t):
        cids = sorted(comp_t[ci])
        sol = solve.solve_component(comps[ci], ped, ci, cids, couple_probands, obs_set=obs)
        if sol is None:
            continue
        blocks.append(sol)
        for c in sol.couples:
            for pr in couple_probands[c.couple_id]:
                sols[pr] = c
    return sols, blocks, ped.couple_of, inp.mz_alias


def check_parity(edges, parents, n_rows, label=''):
    """Falconer (from_pairs, glaive with degree=none) against glaive on one pair table."""
    G = glaive()
    if G is None:
        return False
    r1 = [a for a, _, _ in edges]
    r2 = [b for _, b, _ in edges]
    kd = [k for _, _, k in edges]
    mrow = np.full(n_rows, -1)
    frow = np.full(n_rows, -1)
    for c, (fa, mo) in parents.items():
        frow[c] = fa if fa is not None else -1
        mrow[c] = mo if mo is not None else -1
    fam = fi.FamilyGraph.from_pairs(r1, r2, kd, n_rows=n_rows, mother_row=mrow, father_row=frow)
    genotyped = _ids(range(n_rows))
    # glaive observes only the ids in its relatedness table: list each parent link as a PO
    # row there (glaive does not wire PO rows; the direction comes from the pedigree table)
    po = [(c, x, 'PO') for c, pr in sorted(parents.items()) for x in pr
          if x is not None and x >= 0]
    sols, blocks, couple_of, alias = glaive_solutions(
        G, [(_ids([a])[0], _ids([b])[0], k) for a, b, k in edges + po],
        {_ids([c])[0]: tuple(_ids([x])[0] if x is not None and x >= 0 else None for x in p)
         for c, p in parents.items()}, genotyped)
    in_graph = np.flatnonzero(fam.row_node >= 0)
    pl = plan(fam, in_graph, degree=None, max_component=10 ** 6)
    tid_of = {}
    n_checked = 0
    for row in in_graph:
        sid = _ids([row])[0]
        gid = alias.get(sid, sid)
        c = sols[gid]
        t = proband_values(pl, row)
        tid_of[sid] = t
        w = weights_by_row(pl, t)
        # MZ: Falconer splits a twin node's weight over its rows, glaive keeps it on one
        wn = {}
        for r, x in w.items():
            rr = int(fam.row[fam.row_node[r]])
            wn[rr] = wn.get(rr, 0.0) + x
        wg = {int(o): x for o, x in zip(c.obs_ids, c.weights) if abs(x) > 1e-12}
        for k in set(wn) | set(wg):             # glaive's K + 1e-9 I leaves ~1e-9 weights
            assert abs(wn.get(k, 0.0) - wg.get(k, 0.0)) < 1e-7, (label, row, k)
        assert abs(pl.theta[t] - c.theta) < 1e-7, (label, row)
        assert abs(pl.theta_perp[t] - c.theta_perp) < 1e-7, (label, row)
        assert abs(pl.tau2[t] - c.tau2) < 1e-7 and abs(pl.var_target[t] - c.var_mp) < 1e-12
        assert pl.n_relatives[t] == c.n_relatives
        assert abs(pl.eff_n_relatives[t] - c.eff_n_relatives) < 1e-6
        mine = set(pl.classes[t].split(';')) - {'deg4'}
        assert mine == set(c.source.split(';')), (label, row, pl.classes[t], c.source)
        by = dict(zip(pl.categories, pl.theta_perp_by[t]))
        for cat, v in c.theta_perp_by.items():
            assert abs(by[cat] - v) < 1e-6, (label, row, cat, by[cat], v)
        n_checked += 1
    # probands share a Falconer target exactly when they share a glaive couple
    ids = sorted(tid_of)
    for a in ids:
        for b in ids:
            same_g = couple_of[alias.get(a, a)] == couple_of[alias.get(b, b)]
            assert (tid_of[a] == tid_of[b]) == same_g, (label, a, b)
    # P: every pair of probands in one glaive component
    P = pl.pcov.toarray()
    for sol in blocks:
        cid = {c: k for k, c in enumerate(sol.pcov_couple_ids)}
        members = [s for s in ids if couple_of[alias.get(s, s)] in cid]
        for a in members:
            for b in members:
                ga = cid[couple_of[alias.get(a, a)]]
                gb = cid[couple_of[alias.get(b, b)]]
                assert abs(P[tid_of[a], tid_of[b]] - sol.pcov_block[ga, gb]) < 1e-7, (label, a, b)
    # row order: targets follow their representative's genotype row
    assert np.all(np.diff(pl.rep_row) > 0)
    return n_checked


def random_table(seed, n_fam=30):
    """A pair table of sibships (1-3 genotyped children), some genotyped parents (who may be
    children of another family: three generations), MZ twins, and degree-2 and degree-3 edges
    between families, in glaive's input conventions."""
    rng = np.random.default_rng(seed)
    row = 0
    fams = []
    for _ in range(n_fam):
        k = int(rng.integers(1, 4))
        fams.append(list(range(row, row + k)))
        row += k
    edges, parents = [], {}
    for f in fams:
        for a in range(len(f)):
            for b in range(a + 1, len(f)):
                edges.append((f[a], f[b], 'FS'))
    # genotyped parents: a member of an earlier family becomes the father or mother
    for i, f in enumerate(fams):
        if i > 2 and rng.random() < 0.35:
            j = int(rng.integers(0, i))
            par = int(rng.choice(fams[j]))
            if rng.random() < 0.3:                 # a genotyped mother too, from outside
                mo = row
                row += 1
            else:
                mo = None
            for c in f:
                parents[c] = (par, mo)
    # twins of a few probands (no other edges, as glaive drops the twin)
    for f in fams:
        if rng.random() < 0.08:
            edges.append((f[0], row, 'MZ'))
            row += 1
    # collateral edges between children of different families
    kids = [c for f in fams for c in f]
    for _ in range(n_fam // 2):
        a, b = sorted(rng.choice(kids, 2, replace=False).tolist())
        if any(a in f and b in f for f in fams):
            continue
        edges.append((a, b, 'deg2' if rng.random() < 0.5 else 'deg3'))
    order = {'MZ': 0, 'FS': 1, 'deg2': 2, 'deg3': 3}
    edges.sort(key=lambda e: (order[e[2]], e[0], e[1]))
    return edges, parents, row


def test_parity_with_glaive():
    if glaive() is None:
        print('     (glaive not importable: skipped)')
        return
    fixtures = [
        ([(0, 1, 'FS')], {}, 2),
        ([], {0: (1, 2)}, 3),
        ([(0, 1, 'deg2')], {}, 2),
        ([(0, 1, 'deg3')], {}, 2),
        ([(1, 2, 'FS')], {0: (1, None), 1: (3, None), 2: (3, None)}, 4),
        ([(0, 1, 'FS'), (0, 2, 'FS'), (1, 2, 'FS')], {}, 3),
        ([(0, 1, 'MZ'), (0, 2, 'FS'), (1, 2, 'FS')], {}, 3),
        ([], {0: (2, None), 1: (2, None)}, 3),
    ]
    n = 0
    for k, (e, par, nr) in enumerate(fixtures):
        n += check_parity(e, par, nr, 'fixture %d' % k)
    for seed in range(6):
        e, par, nr = random_table(seed)
        n += check_parity(e, par, nr, 'random %d' % seed)
    assert n > 300


def test_parity_simulation_fixture():
    """glaive's test_simulation: sibships of 3; reported theta matches the realized r^2 and the
    direct effect is unbiased (Berkson) when regressing on the imputed mean parent."""
    n_fam, m, n_sibs = 4000, 400, 3
    rng = np.random.default_rng(1)
    p = rng.uniform(0.1, 0.9, m)
    fa = rng.binomial(2, p, (n_fam, m)).astype(float)
    mo = rng.binomial(2, p, (n_fam, m)).astype(float)
    gmp = 0.5 * (fa + mo)
    sibs = np.stack([rng.binomial(1, fa / 2) + rng.binomial(1, mo / 2) for _ in range(n_sibs)])
    G = sibs.transpose(1, 0, 2).reshape(n_fam * n_sibs, m)
    mrow = np.full(G.shape[0], -1)
    fam = fi.FamilyGraph.from_parents(mrow, mrow, family=np.repeat(np.arange(n_fam), n_sibs))
    r = fi.impute(G, fam, 'glaive', freq=p)
    theta = r.theta[r.target[0]]
    assert np.isclose(theta, 3 / 4)
    ghat = r.target_par_sum[r.target[::n_sibs]] / 2                # (n_fam, m) mean parent
    gh = (ghat - 2 * p).ravel()
    gt = (gmp - 2 * p).ravel()
    r2 = (gh @ gt) ** 2 / ((gh @ gh) * (gt @ gt))
    assert abs(r2 - theta) < 0.02, (r2, theta)
    delta, eta = 0.4, 0.3
    g_prob = sibs[0]
    y = delta * g_prob + eta * 2 * gmp + np.random.default_rng(7).normal(0, 1, g_prob.shape)
    X = np.column_stack([(g_prob - 2 * p).ravel(), gh])
    beta = np.linalg.lstsq(X, (y - y.mean(0)).ravel(), rcond=None)[0]
    assert abs(beta[0] - delta) < 0.03, beta


# ---- closed forms -------------------------------------------------------------------------

def test_table_a1_and_identity():
    # one relative of degree d (d = 2, 3, 4): weights, theta, theta_perp = 1/(4^d - 1)
    for d in (2, 3, 4):
        g = pairs_graph([(0, 1, 'deg%d' % d)])
        pl = plan(g, [0], degree=None)
        assert plan(g, [0], degree=d).tau2[0] == pl.tau2[0]
        assert plan(g, [0], degree=d - 1).theta_perp[0] == 0      # outside the cap
        c = 2.0 ** -d
        w = weights_by_row(pl, 0)
        assert np.isclose(w[0], (0.5 - c * c) / (1 - c * c)) and np.isclose(w[1], c / (2 * (1 - c * c)))
        assert np.isclose(pl.theta[0], 0.5 / (1 - c * c))
        assert np.isclose(pl.theta_perp[0], 1 / (4 ** d - 1))
        assert np.isclose(g.kinship(*g.node_of([0, 1])), 2.0 ** -(d + 1))
    # N full sibs: 1/(N + 1) each, theta N/(N+1), theta_perp (N-1)/(N+1)
    for N in (1, 2, 4):
        e = [(a, b, 'FS') for a in range(N) for b in range(a + 1, N)]
        g = pairs_graph(e, n_rows=N) if e else fi.FamilyGraph.from_pedigree([-1], [-1], [0])
        pl = plan(g, list(range(N)))
        assert np.allclose(list(weights_by_row(pl, 0).values()), 1 / (N + 1))
        assert np.isclose(pl.theta[0], N / (N + 1)) and np.isclose(pl.theta_perp[0], (N - 1) / (N + 1))
    # n = 2 mutually unrelated relatives of degree d (one on each parent's side)
    for d in (2, 3):
        # nodes: 0 proband (genotyped row 0), 1 mother, 2 father (latent); relatives via both
        mo, fa, rw = [1, -1, -1], [2, -1, -1], [0, -1, -1]

        def add(m, f, r=-1):
            mo.append(m)
            fa.append(f)
            rw.append(r)
            return len(mo) - 1
        if d == 2:              # a maternal and a paternal half sib
            add(1, add(-1, -1), 1)
            add(add(-1, -1), 2, 2)
        else:                   # a cousin through the mother's sister, one through the father's brother
            gm, gf = add(-1, -1), add(-1, -1)
            mo[1], fa[1] = gm, gf
            aunt = add(gm, gf)
            add(aunt, add(-1, -1), 1)
            hm, hf = add(-1, -1), add(-1, -1)
            mo[2], fa[2] = hm, hf
            uncle = add(hm, hf)
            add(add(-1, -1), uncle, 2)
        # sexes from the roles; build
        g = fi.FamilyGraph.from_pedigree(mo, fa, rw)
        pl = plan(g, [0], degree=None)
        n, c = 2, 2.0 ** -d
        w = weights_by_row(pl, 0)
        assert np.isclose(w[0], (0.5 - n * c * c) / (1 - n * c * c))
        assert np.isclose(w[1], c / (2 * (1 - n * c * c))) and np.isclose(w[2], w[1])
        assert np.isclose(pl.theta[0], 0.5 / (1 - n * c * c))
        assert np.isclose(pl.theta_perp[0], n * c * c / (1 - n * c * c))
    # the identity theta_perp = (K^-1)_ii - 1 for relatives that are neither descendants nor
    # parents, here related to each other too
    g = pairs_graph([(0, 1, 'HS'), (0, 2, 'u2v1a2'), (0, 3, '1C'), (3, 4, 'FS'), (1, 5, 'deg3')])
    pl = plan(g, [0], degree=None)
    obs = np.sort(g.node_of(np.arange(6)))
    K = 2 * g.kinship_matrix(obs)
    Ki = np.linalg.inv(K)
    i = int(np.flatnonzero(obs == g.node_of([0])[0])[0])
    assert np.isclose(pl.theta_perp[0], Ki[i, i] - 1)
    w = weights_by_row(pl, 0)
    want = -0.5 * Ki[:, i]
    want[i] += 1
    assert np.allclose([w.get(int(g.row[v]), 0.0) for v in obs], want)
    assert np.isclose(pl.tau2[0], 0.5 - 0.25 * Ki[i, i])


def test_from_pairs_wiring():
    # degree classes: kinship 2^-(d+1) for d = 2..6 (glaive wired degree 4 as half sibs)
    for d in range(2, 7):
        g = pairs_graph([(0, 1, d)])
        assert np.isclose(g.kinship(*g.node_of([0, 1])), 2.0 ** -(d + 1)), d
        assert g.assumed.any()
    # explicit types: kinship of the type, certain classes
    for code, phi, cls in (('HS', 1 / 8, 'half_sib'), ('u2v0a1', 1 / 8, 'grandparent'),
                           ('GC', 1 / 8, None), ('AV', 1 / 8, 'avuncular'),
                           ('u1v2a2', 1 / 8, None), ('1C', 1 / 16, 'first_cousin')):
        g = pairs_graph([(0, 1, code)])
        assert np.isclose(g.kinship(*g.node_of([0, 1])), phi), code
        assert not g.assumed.any(), code
        if cls is not None:
            pl = plan(g, [0])
            assert cls in pl.classes[0].split(';'), (code, pl.classes[0])
    # a grandparent wired explicitly is a parent of the proband's parent
    g = pairs_graph([(0, 1, 'GP')])
    n0, n1 = g.node_of([0, 1])
    assert n1 in (g.mother[g.mother[n0]], g.father[g.mother[n0]],
                  g.mother[g.father[n0]], g.father[g.father[n0]])
    # undirected PO, unrelated, low-probability and duplicate rows are not wired
    g = fi.FamilyGraph.from_pairs([0, 2, 3, 3, 4], [1, 3, 4, 4, 5], ['PO', 'UN', 'FS', 'deg2', 'HS'],
                                  p=[1, 1, 0.9, 0.1, 0.3], n_rows=6)
    a = g.augment
    assert a['pairs_undirected_po'] == 1 and a['pairs_duplicate'] == 1
    assert g.node_of([3])[0] >= 0 and g.couples().n >= 1
    n3, n4 = g.node_of([3, 4])
    assert np.isclose(g.kinship(n3, n4), 0.25)               # the FS row (p 0.9) wins
    assert g.row_node[5] == -1 and g.row_node[2] == -1     # HS below min_p; UN dropped
    assert list(g.pairs['code']) == ['PO', 'u1v1a2'] and g.row_node[0] >= 0
    # pairs read from row1's view are reoriented: (1, 0, 'GC') is row 0 a grandparent of 1?
    g1 = pairs_graph([(1, 0, 'GP')])                   # 0 is 1's grandparent
    g2 = pairs_graph([(0, 1, 'GC')])                   # 1 is 0's grandchild: the same
    for g in (g1, g2):
        n0, n1 = g.node_of([0, 1])
        assert n0 in (g.mother[g.mother[n1]], g.father[g.mother[n1]])
    # the skeleton's sexes: a genotyped mother is female, the parents' slots differ
    sex = np.array([-1, 1, 0], dtype=np.int8)
    g = fi.FamilyGraph.from_pairs([], [], [], n_rows=3, mother_row=[2, -1, -1],
                                  father_row=[1, -1, -1], sex=sex)
    n0 = g.node_of([0])[0]
    assert g.row[g.mother[n0]] == 2 and g.row[g.father[n0]] == 1
    assert raises(ValueError, fi.FamilyGraph.from_pairs, [0], [1], ['nonsense'])
    assert raises(ValueError, fi.FamilyGraph.from_pairs, [0], [0], ['FS'])


# ---- Mendelian simulation: calibration ------------------------------------------------------

def three_generation(seed, n_fam=300):
    """Grandparent couples (latent; a share genotyped) with 2-3 children; each child mates an
    outsider (latent, sometimes genotyped) and has 1-3 children; 10% of the grandchildren have
    an unknown father (-1: a phantom parent); a few grandchildren have an MZ twin.  Rows:
    every genotyped node.  Returns the FamilyGraph."""
    rng = np.random.default_rng(seed)
    mo, fa, gen, twin = [], [], [], []

    def add(m, f, g):
        mo.append(m)
        fa.append(f)
        gen.append(g)
        return len(mo) - 1
    for _ in range(n_fam):
        gm, gf = add(-1, -1, 0), add(-1, -1, 0)
        for _ in range(int(rng.integers(2, 4))):
            c = add(gm, gf, 1)
            out = add(-1, -1, 1)
            female = rng.random() < 0.5
            unknown = rng.random() < 0.1
            for _ in range(int(rng.integers(1, 4))):
                m_, f_ = (c, out) if female else (out, c)
                if unknown:
                    f_ = -1 if female else f_
                    m_ = m_ if female else -1
                k = add(m_, f_, 2)
                if rng.random() < 0.03:
                    twin.append((k, add(m_, f_, 2)))
    gen = np.array(gen)
    n = gen.size
    p_geno = np.where(gen == 2, 1.0, np.where(gen == 1, 0.35, 0.2))
    geno = rng.random(n) < p_geno
    for a, b in twin:
        geno[a] = geno[b] = True
    row = np.full(n, -1)
    row[geno] = np.arange(int(geno.sum()))
    return fi.FamilyGraph.from_pedigree(mo, fa, row, mz=[list(t) for t in twin])


def test_calibration_mendelian():
    """Reported tau2, theta and P against realized errors of the imputed mean parent, by
    gene dropping through a three-generation pedigree (known allele frequencies)."""
    fam = three_generation(11)
    m = 600
    rng = np.random.default_rng(5)
    p = rng.uniform(0.05, 0.95, m)
    X, PH = mendel(fam, p, rng)
    G = rows_matrix(fam, X)
    r = fi.impute(G, fam, 'glaive', freq=p)
    pl = fi.plan(fam, 'glaive')
    assert np.array_equal(np.sort(pl.probands), r.individuals[r.source == 'glaive'])
    # the engine's values are the plan's
    T = true_T(fam, pl, X, PH)
    sig2 = 2 * p * (1 - p)
    k = np.searchsorted(r.individuals, pl.probands)
    That = r.target_par_sum[r.target[k]] / 2                    # (p, m)
    E = (That - T[pl.target]) / np.sqrt(sig2)                   # standardized errors per proband
    # per target (first proband of each)
    first = np.unique(pl.target, return_index=True)[1]
    Et = E[first]
    mse = (Et ** 2).mean(1)
    assert abs(mse.sum() / pl.tau2.sum() - 1) < 0.02, mse.sum() / pl.tau2.sum()
    slope = np.polyfit(pl.tau2, mse, 1)[0]
    assert abs(slope - 1) < 0.1, slope
    # theta: realized r^2 of the standardized mean parent within bins of theta
    Ts = (T - 2 * p) / np.sqrt(sig2)
    Hs = (That[first] - 2 * p) / np.sqrt(sig2)
    bins = np.quantile(pl.theta, [0, 0.25, 0.5, 0.75, 1.0])
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (pl.theta >= lo) & (pl.theta <= hi)
        a, b = Ts[sel].ravel(), Hs[sel].ravel()
        r2 = (a @ b) ** 2 / ((a @ a) * (b @ b))
        # E[(T - mu)^2] = Var(T) per target: the bin's r^2 is sum(theta Var) / sum(Var)
        want = (pl.theta[sel] * pl.var_target[sel]).sum() / pl.var_target[sel].sum()
        assert abs(r2 - want) < 0.02, (lo, hi, r2, want)
    # Berkson: the regression of T on T_hat has slope 1
    a, b = Ts.ravel(), Hs.ravel()
    assert abs((a @ b) / (b @ b) - 1) < 0.02
    # P off the diagonal: realized error covariances of related targets
    P = pl.pcov.tocoo()
    off = P.row < P.col
    rr, cc, vv = P.row[off], P.col[off], P.data[off]
    big = np.abs(vv) > 1e-3
    assert big.sum() > 50
    real = (Et[rr[big]] * Et[cc[big]]).mean(1)
    assert abs(real.sum() / vv[big].sum() - 1) < 0.08, real.sum() / vv[big].sum()
    # phantom parents and MZ twins are present and calibrated as the rest
    ph = (pl.slots < 0).any(1)
    assert ph.any() and abs(mse[ph].sum() / pl.tau2[ph].sum() - 1) < 0.1
    assert fam.n_collapsed > 0
    # a genotyped parent enters exactly: theta 1 for targets with both parents genotyped
    both = (pl.slots >= 0).all(1)
    both[both] = fam.genotyped[pl.slots[both]].all(1)
    assert np.allclose(pl.theta[both], 1) and np.allclose(mse[both], 0, atol=1e-10)


def test_degree_cap_and_neighborhoods():
    fam = three_generation(3, n_fam=60)
    full = fi.plan(fam, 'glaive:degree=none')
    d3 = fi.plan(fam, 'glaive')
    d1 = fi.plan(fam, 'glaive:degree=1')
    # a smaller conditioning set never helps: tau2(degree 1) >= tau2(3) >= tau2(whole component)
    k = np.searchsorted(d3.probands, d1.probands)
    assert np.all(d1.tau2[d1.target] >= d3.tau2[d3.target[k]] - 1e-12)
    k = np.searchsorted(full.probands, d3.probands)
    assert np.all(d3.tau2[d3.target] >= full.tau2[full.target[k]] - 1e-12)
    assert (d1.tau2[d1.target] > d3.tau2[d3.target[np.searchsorted(d3.probands, d1.probands)]]
            + 1e-6).any()
    # neighborhoods (max_component tiny): tau2 equals a direct solve on each neighborhood
    nb = fi.plan(fam, 'glaive:max_component=1')
    assert (nb.solver == 'neighborhood').all()
    # P: tau2 on the diagonal, two-set entries between neighbors (task FI-7)
    assert nb.diagnostics['pcov_two_set_pairs'] > 0
    assert np.allclose(nb.pcov.diagonal(), nb.tau2)
    cp = fam.couples()
    for t in range(0, nb.n_targets, 5):
        a, b = nb.slots[t]
        c = cp.of_node[nb.rep[t]]
        if a < 0 or b < 0 or c < 0:
            continue
        # the neighborhood: the couple's genotyped children, its genotyped parents, and the
        # genotyped relatives of degree <= 3 of any child
        kids = cp.children_of(c)
        kids = kids[fam.genotyped[kids]]
        rel = fam.relatives(kids, 3, genotyped_only=True)
        par = [x for x in (a, b) if fam.genotyped[x]]
        obs = np.unique(np.concatenate([kids, rel.nodes, par]).astype(np.int64))
        K = 2 * fam.kinship_matrix(obs)
        s = fam.kinship(np.full(obs.size, a), obs) + fam.kinship(np.full(obs.size, b), obs)
        V = 0.5 * (fam.kinship(a, a) + fam.kinship(b, b) + 2 * fam.kinship(a, b))
        assert np.isclose(nb.tau2[t], V - s @ np.linalg.solve(K, s))
        rows, w = nb.weights_of(t)
        assert set(fam.row_node[rows]) <= set(obs)
    assert np.all(nb.tau2[nb.target] >= d3.tau2[d3.target[np.searchsorted(d3.probands,
                                                                          nb.probands)]] - 1e-12)


def test_mz_twins_one_node():
    """A pedigree with a twin pair equals the same pedigree with one twin removed (design 13)."""
    # nodes: 0, 1 the couple (latent; 1 is the son of 5 and 6); 2, 3 twins (rows 0, 1) and
    # 4 their sib (row 2); 7 the father's sister, married to 8; 9 their child (row 3)
    mo = [-1, 5, 0, 0, 0, -1, -1, 5, -1, 7]
    fa = [-1, 6, 1, 1, 1, -1, -1, 6, -1, 8]
    row = [-1, -1, 0, 1, 2, -1, -1, -1, -1, 3]
    g_tw = fi.FamilyGraph.from_pedigree(mo, fa, row, mz=[[2, 3]])
    row1 = [-1, -1, 0, -1, 2, -1, -1, -1, -1, 3]
    g_one = fi.FamilyGraph.from_pedigree(mo, fa, row1, n_rows=4)
    a = plan(g_tw, [0, 1, 2, 3], degree=None)
    b = plan(g_one, [0, 2, 3], degree=None)
    for row_ in (0, 2, 3):
        ta, tb = proband_values(a, row_), proband_values(b, row_)
        assert np.isclose(a.tau2[ta], b.tau2[tb]) and np.isclose(a.theta_perp[ta], b.theta_perp[tb])
        wa, wb = weights_by_row(a, ta), weights_by_row(b, tb)
        assert np.isclose(wa[0] + wa[1], wb[0]) and np.isclose(wa[0], wa[1])
        assert all(np.isclose(wa[k], wb[k]) for k in (2, 3) if k in wb)
    assert proband_values(a, 0) == proband_values(a, 1)


# ---- engine, coverage, options -------------------------------------------------------------

def test_engine_pcov_coverage_and_options():
    fam = three_generation(2, n_fam=40)
    rng = np.random.default_rng(0)
    p = rng.uniform(0.1, 0.9, 50)
    X, PH = mendel(fam, p, rng)
    G = rows_matrix(fam, X)
    r = fi.impute(G, fam, ['observed', 'glaive', 'uaf_pop'], freq=p, block_snps=7)
    assert set(np.unique(r.source)) <= {'observed', 'glaive', 'uaf_pop'}
    assert (r.source == 'glaive').any() and r.pcov is not None
    assert r.pcov.shape == (r.theta.size, r.theta.size)
    pl = fi.plan(fam, 'glaive', targets=r.individuals[r.source == 'glaive'])
    k = np.flatnonzero(r.source == 'glaive')
    t0 = r.target[k]
    j = np.searchsorted(pl.probands, r.individuals[k])
    P = r.pcov.toarray()
    assert np.allclose(P[np.ix_(t0, t0)], pl.pcov.toarray()[np.ix_(pl.target[j], pl.target[j])])
    # coverage: a lone proband is not glaive's; with degree none, any relative
    cov = fi.resolve('glaive').covers(fam, r.individuals)
    lone = np.array([not fam.relatives([fam.row_node[x]], 3, genotyped_only=True).nodes.size
                     for x in r.individuals])
    assert np.array_equal(cov, ~lone)
    assert fi.resolve('glaive:degree=6').covers(fam, r.individuals).sum() >= cov.sum()
    # labels and the mean option
    assert fi.resolve('glaive').label == 'glaive'
    assert fi.resolve('glaive:mean=pc').label == 'glaive[pc]'
    assert raises(ValueError, fi.impute, G, fam, 'glaive:mean=pc', freq=p)
    assert raises(ValueError, fi.resolve, 'glaive:mean=xyz')
    assert raises(ValueError, fi.resolve, 'glaive:degree=-2')
    assert fi.resolve('glaive:degree=none').options['degree'] is None
    pl2 = fi.plan(fam, 'glaive:decompose=0')
    assert pl2.theta_perp_by is None and np.allclose(pl2.tau2, fi.plan(fam, 'glaive').tau2)
    # determinism: the same plan twice, and invariance to block size
    r2 = fi.impute(G, fam, ['observed', 'glaive', 'uaf_pop'], freq=p, block_snps=50)
    assert np.array_equal(r.target_par_sum, r2.target_par_sum)


def test_non_uniform_mean_hook():
    """A per-individual mean plugs in through MeanModel.apply_centered: the plan's slots give
    each target's mean (the route of FI-4's PC mean); here against a dense reference."""
    fam = three_generation(4, n_fam=30)
    rng = np.random.default_rng(1)
    p = rng.uniform(0.2, 0.8, 20)
    X, _ = mendel(fam, p, rng)
    G = rows_matrix(fam, X)
    G[rng.random(G.shape) < 0.05] = np.nan
    shift = np.linspace(-0.2, 0.2, fam.n_rows)

    def mean_of_slot(s):
        return shift[fam.row[s]] if s >= 0 and fam.row[s] >= 0 else 0.0

    class Shifted(fi.MeanModel):
        uniform = False

        def apply_centered(self, src, stk, pos, cols, buf, nt):
            mu = 2 * self.freq[pos][None, :] + shift[stk.rows][:, None]
            Z = G[np.ix_(stk.rows, cols)]
            Z = np.where(np.isnan(Z), 0.0, Z - mu)
            mt = np.concatenate([[0.5 * (mean_of_slot(a) + mean_of_slot(b)) for a, b in pl.slots]
                                 for pl in stk.plans])
            return ((stk.W @ Z).T + 2 * self.freq[pos][:, None] + mt[None, :]) * stk.scale[None, :]

    pl = fi.plan(fam, 'glaive')
    r = fi.impute(G, fam, 'glaive', mean=Shifted('given', p), targets=pl.probands)
    Wd = pl.W.toarray()
    mu = 2 * p[None, :] + shift[pl.rows][:, None]
    Z = np.where(np.isnan(G[pl.rows]), 0.0, G[pl.rows] - mu)
    mt = np.array([0.5 * (mean_of_slot(a) + mean_of_slot(b)) for a, b in pl.slots])
    want = 2 * (Wd @ Z + 2 * p[None, :] + mt[:, None])
    assert np.allclose(r.target_par_sum, want, atol=1e-4)


# ---- ensembles ------------------------------------------------------------------------------

def test_ensemble_mixture():
    """Two alternative pedigrees for each family (rows 3f, 3f+1, 3f+2): A, the three are full
    sibs; B, row 3f+2 is only a half sib.  The mixture's tau2 and P match a Monte Carlo over
    pedigrees drawn with the weights; one member reproduces the plain plan."""
    def fam_a():
        return fi.FamilyGraph.from_pedigree([3, 3, 3, -1, -1], [4, 4, 4, -1, -1], [0, 1, 2, -1, -1])

    def fam_b():
        return fi.FamilyGraph.from_pedigree([3, 3, 3, -1, -1, -1], [4, 4, 5, -1, -1, -1],
                                            [0, 1, 2, -1, -1, -1])
    A, B = fam_a(), fam_b()
    ens = fi.FamilyGraph.from_ensemble([(A, 7.0), (B, 3.0)])
    assert np.allclose(ens.weights, [0.7, 0.3]) and ens.map is A
    pl = fi.plan(ens, 'glaive', targets=[0, 1, 2])
    pa = plan(A, [0, 1, 2])
    pb = plan(B, [0, 1, 2])
    Wa = np.array([[weights_by_row(pa, pa.target[i]).get(r, 0) for r in range(3)] for i in range(3)])
    Wb = np.array([[weights_by_row(pb, pb.target[i]).get(r, 0) for r in range(3)] for i in range(3)])
    assert np.allclose(pl.W.toarray(), 0.7 * Wa + 0.3 * Wb)
    # Monte Carlo over pedigrees and SNPs
    rng = np.random.default_rng(3)
    n_rep, m = 3000, 40
    p = rng.uniform(0.1, 0.9, m)
    sig = np.sqrt(2 * p * (1 - p))
    err = []
    for _ in range(n_rep):
        g = A if rng.random() < 0.7 else B
        X, _ = mendel(g, p, rng, phantom=False)
        Gr = X[:3]
        T = np.array([0.5 * (X[g.mother[g.node_of([i])[0]]] + X[g.father[g.node_of([i])[0]]])
                      for i in range(3)])
        Th = 2 * p + pl.W.toarray() @ (Gr - 2 * p)
        err.append((T - Th) / sig)
    err = np.stack(err)                                    # (rep, 3, m)
    C = np.einsum('rim,rjm->ij', err, err) / (n_rep * m)
    assert np.allclose(C, pl.pcov.toarray(), atol=0.012), (C, pl.pcov.toarray())
    # one member: the plain plan (one target per proband)
    one = fi.plan(fi.FamilyGraph.from_ensemble([(A, 1.0)]), 'glaive', targets=[0, 1, 2])
    assert np.allclose(one.tau2, pa.tau2[pa.target]) and np.allclose(one.W.toarray(), Wa)
    # per-family components and the MAP union
    A2 = fi.FamilyGraph.from_pedigree([2, 2, -1, -1], [3, 3, -1, -1], [5, 6, -1, -1], n_rows=7)
    A1 = fi.FamilyGraph.from_pedigree([3, 3, 3, -1, -1], [4, 4, 4, -1, -1], [0, 1, 2, -1, -1],
                                      n_rows=7)
    B1 = fi.FamilyGraph.from_pedigree([3, 3, 3, -1, -1, -1], [4, 4, 5, -1, -1, -1],
                                      [0, 1, 2, -1, -1, -1], n_rows=7)
    e2 = fi.FamilyGraph.from_ensemble([(A1, 0.4), (B1, 0.6), (A2, 1.0)], component=[0, 0, 1])
    assert e2.map.n_rows == 7 and e2.map.node_of([5])[0] >= 0
    assert e2.map.couples().n == 3                       # B1 (two couples) and A2
    r = fi.plan(e2, 'glaive')
    assert set(r.probands.tolist()) == {0, 1, 2, 5, 6}
    assert raises(ValueError, fi.FamilyGraph.from_ensemble, [(A1, 1.0), (B1, 1.0)], [0, 1])


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
