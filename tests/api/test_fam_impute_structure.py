#!/usr/bin/env python3
"""falconer.fam_impute with pedImpute's hand-over (task FI-6): `FamilyGraph.from_structure`,
the moment-table path for parental targets (`kinship='expected'` and `'realized'`), the
pedigree-set mixtures, and lin's soft pair membership.

Checks:
  * parity: on simulated pedigrees, glaive (and BLUP lin) through
    `FamilyGraph.from_pedigree` equal the same methods through
    `FamilyGraph.from_structure(FamilyStructure.from_pedigree(...))`: weights, tau2, theta,
    theta_perp, Var(T), P, status, solver, the degree classes of the decomposition, and the
    imputed values of an engine run.  The pedigrees come from popstatgensim (needs
    popstatgensim on the path, PYTHONPATH=<popstatgensim>/src) and from a local simulator;
  * mixtures: on two-pedigree blocks, the moment-table predictor and its P equal an explicit
    enumeration over the pedigrees (the best linear predictor of the mixture; the fixed-K
    identity of design 8.2), the pedigree-set path gives W_mix = sum_k pi_k W_k, and the
    per-SNP mixture variance equals its enumeration;
  * realized mode: the closed forms w = e_i - K^-1 e_i / 2, tau2 = 1/2 - (K^-1)_ii / 4,
    theta_perp = (K^-1)_ii - 1 = R^2 / (1 - R^2) against a direct solve; the Mendel-bound
    repair; realized moments of a sibship with a genotyped parent and a descendant against a
    hand-built solve; lin and glaive agree;
  * soft membership of lin's degree classes from the pair table; the Schur-check repairs.
Simulated data only.

    python3 tests/api/test_fam_impute_structure.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import _structure  # noqa: E402
from falconer.ped_impute.result import FamilyStructure, moment_tables  # noqa: E402
from falconer.ped_impute import schema  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


# ---- pedigrees ----------------------------------------------------------------------------------

def psgs_cohort(seed, n=200, window=2):
    """mother, father, sex of the nodes of a popstatgensim cohort (its last two generations)
    and its ancestors within `window`, and each node's cohort row (-1 latent); None without
    popstatgensim."""
    try:
        import popstatgensim as psg
        from popstatgensim.cohort import famimpute as F
    except ImportError:
        print('     (popstatgensim not on the path: its pedigrees are skipped)')
        return None
    pop = psg.Population(genome=psg.GenomeMap.uniform(20, n_chrom=1, morgans=1.0),
                         founders=psg.founders.Independent(n=n),
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=seed)
    pop.run(4)
    a = F.family_arrays(pop.cohort(generations=[-2, -1]), window=window)
    return a['mother'], a['father'], a['sex'], a['row']


def local_pedigree(seed, n0=40, n_gen=5, p_new=0.3, mean_kids=2.2):
    """A random multi-generation pedigree (couples at random within a generation, unrelated
    newcomers, Poisson sibships, some remarriages).  Rows: the last two generations."""
    rng = np.random.default_rng(seed)
    mo, fa, sex, gen = [], [], [], []

    def add(g, m=-1, f=-1):
        mo.append(m)
        fa.append(f)
        gen.append(g)
        sex.append(int(rng.integers(0, 2)))
        return len(gen) - 1
    layer = [add(0) for _ in range(n0)]
    for g in range(1, n_gen):
        pool = layer + [add(g - 1) for _ in range(int(p_new * len(layer)))]
        fem = [x for x in pool if sex[x] == 0]
        mal = [x for x in pool if sex[x] == 1]
        rng.shuffle(fem)
        rng.shuffle(mal)
        k = min(len(fem), len(mal))
        couples = set(zip(fem[:k], mal[:k]))
        for _ in range(int(0.2 * k)):
            couples.add((int(rng.choice(fem)), int(rng.choice(mal))))
        nxt = []
        for m_, f_ in sorted(couples):
            for _ in range(rng.poisson(mean_kids)):
                nxt.append(add(g, m_, f_))
        layer = nxt
    gen = np.array(gen)
    row = np.full(gen.size, -1)
    coh = np.flatnonzero(gen >= n_gen - 2)
    row[coh] = np.arange(coh.size)
    return np.array(mo), np.array(fa), np.array(sex, dtype=np.int8), row


def genotype_subset(mo, fa, sex, row, seed, p_geno=0.7, p_mask=0.0):
    """Keep a share of the rows genotyped (renumbered) and make a share of the genotyped nodes'
    mothers unknown (-1: a phantom parent in glaive, a latent founder in the structure)."""
    rng = np.random.default_rng(seed)
    keep = (row >= 0) & (rng.random(row.size) < p_geno)
    nodes = np.flatnonzero(keep)
    r = np.full(row.size, -1)
    r[nodes] = np.arange(nodes.size)
    mo = mo.copy()
    if p_mask:
        mask = nodes[rng.random(nodes.size) < p_mask]
        mo[mask] = -1
    return mo, fa.copy(), sex.astype(np.int8), r, nodes


def both_graphs(mo, fa, sex, row, nodes, **kw):
    """(FamilyGraph.from_pedigree, FamilyGraph.from_structure(FamilyStructure.from_pedigree))."""
    fam = fi.FamilyGraph.from_pedigree(mo, fa, row, sex, n_rows=nodes.size)
    fs = FamilyStructure.from_pedigree({'mother': mo, 'father': fa, 'sex': sex}, nodes)
    return fam, fi.FamilyGraph.from_structure(fs, **kw), fs


def wmap(pl):
    """{proband row: {genotype row: weight}}."""
    out = {}
    for k, r in enumerate(pl.probands.tolist()):
        rr, w = pl.weights_of(pl.target[k])
        out[r] = dict(zip(rr.tolist(), w.tolist()))
    return out


def max_w_diff(p1, p2):
    a, b = wmap(p1), wmap(p2)
    assert a.keys() == b.keys()
    d = 0.0
    for r in a:
        for c in set(a[r]) | set(b[r]):
            d = max(d, abs(a[r].get(c, 0.0) - b[r].get(c, 0.0)))
    return d


def per_proband(pl, name):
    return np.asarray(getattr(pl, name))[pl.target]


def check_same_plan(p1, p2, tol=1e-12, decomposition=True):
    assert np.array_equal(p1.probands, p2.probands)
    assert max_w_diff(p1, p2) <= tol
    for f in ('tau2', 'theta', 'theta_perp', 'var_target'):
        a, b = per_proband(p1, f), per_proband(p2, f)
        assert np.allclose(a, b, atol=1e-10, rtol=0, equal_nan=True), f
    assert np.array_equal(p1.status, p2.status)
    if getattr(p1, 'pcov', None) is not None:
        P1 = p1.pcov.toarray()[np.ix_(p1.target, p1.target)]
        P2 = p2.pcov.toarray()[np.ix_(p2.target, p2.target)]
        assert np.allclose(P1, P2, atol=1e-10, rtol=0)
    if getattr(p1, 'tau2_self', None) is not None:
        assert np.allclose(per_proband(p1, 'tau2_self'), per_proband(p2, 'tau2_self'), atol=1e-12)
        assert np.array_equal(per_proband(p1, 'solver'), per_proband(p2, 'solver'))
    if decomposition and getattr(p1, 'theta_perp_by', None) is not None:
        # types through latent intermediaries are pedigree-only; degrees and the first-degree
        # types are common to both
        cols = [k for k, c in enumerate(fi.THETA_PERP_CLASSES)
                if c.startswith('deg_') or c in ('FS', 'par', 'offspring')]
        a = p1.theta_perp_by[p1.target][:, cols]
        b = p2.theta_perp_by[p2.target][:, cols]
        assert np.allclose(a, b, atol=1e-10, equal_nan=True)


# ---- parity --------------------------------------------------------------------------------------

def parity_cases():
    out = []
    ps = psgs_cohort(4)
    if ps is not None:
        out.append(('psgs', ps, 0.7, 0.0))
        out.append(('psgs masked', psgs_cohort(9), 0.6, 0.15))
    out.append(('local', local_pedigree(3), 0.7, 0.1))
    out.append(('local consanguineous', local_pedigree(5, p_new=0.05), 0.8, 0.0))
    return out


def test_parity_known_pedigree():
    """glaive and BLUP lin on the known pedigree = the same through from_structure."""
    n_cases = 0
    for label, (mo, fa, sex, row), p_geno, p_mask in parity_cases():
        mo, fa, sex, row, nodes = genotype_subset(mo, fa, sex, row, 7, p_geno, p_mask)
        fam, sg, fs = both_graphs(mo, fa, sex, row, nodes)
        assert isinstance(sg, _structure.StructureGraph) and sg.n_rows == nodes.size
        rows = np.flatnonzero(fam.row_node >= 0)
        nd = fam.row_node[rows]
        targets = rows[(fam.mother[nd] >= 0) | (fam.father[nd] >= 0)]
        for key in ('glaive', 'glaive:degree=none', 'glaive:degree=1', 'glaive:degree=2',
                    'glaive:max_component=6'):
            p1 = fi.plan(fam, key, targets=targets)
            p2 = fi.plan(sg, key, targets=targets)
            check_same_plan(p1, p2)
            assert p2.diagnostics['path'] == 'moments' and p2.diagnostics['kinship'] == 'expected'
            assert sum(p2.diagnostics['repairs'].values()) == 0, (label, key)
        assert 'neighborhood' in set(fi.plan(sg, 'glaive:max_component=6', targets=targets).solver)
        # lin with BLUP weights (both parents in the pedigree; lin covers no phantom)
        both = rows[(fam.mother[nd] >= 0) & (fam.father[nd] >= 0)]
        for key in ('lin_FS', 'lin_leq1', 'lin_eq2', 'lin_leq3'):
            p1 = fi.plan(fam, key, targets=both)
            p2 = fi.plan(sg, key, targets=both)
            check_same_plan(p1, p2)
        for key in ('lin_eq2:weights=equal', 'lin_FS:weights=equal'):
            check_same_plan(fi.plan(fam, key, targets=both), fi.plan(sg, key, targets=both))
        n_cases += 1
    assert n_cases >= 2


def gene_drop(fam, p, rng):
    """Dosages (N, m) of every node by gene dropping (founders at frequency p); a node's
    unknown parent is a fresh founder."""
    N, m = fam.n_nodes, p.size
    H = np.zeros((N, 2, m))
    for v in fam.order:
        for side, par in enumerate((fam.mother[v], fam.father[v])):
            if par < 0:
                H[v, side] = rng.random(m) < p
            else:
                pick = rng.integers(0, 2, m)
                H[v, side] = H[par, pick, np.arange(m)]
    return H.sum(axis=1)


def test_engine_parity_and_kinship_modes():
    """An engine run on the structure graph imputes what the pedigree graph imputes; the
    realized mode runs end to end and is recorded; bad kinship arguments are errors."""
    mo, fa, sex, row = local_pedigree(11, n0=30, n_gen=4)
    mo, fa, sex, row, nodes = genotype_subset(mo, fa, sex, row, 3, 0.75, 0.1)
    fam, sg, fs = both_graphs(mo, fa, sex, row, nodes)
    rng = np.random.default_rng(1)
    p = rng.uniform(0.1, 0.9, 60)
    X = gene_drop(fam, p, rng)
    G = np.empty((nodes.size, p.size))
    G[fam.row[fam.row >= 0]] = X[fam.row >= 0]
    G[rng.random(G.shape) < 0.02] = np.nan
    rows = np.arange(nodes.size)
    nd = fam.row_node[rows]
    targets = rows[(fam.mother[nd] >= 0) & (fam.father[nd] >= 0)]
    for key in ('glaive', 'lin_leq2'):
        r1 = fi.impute(G, fam, key, targets=targets)
        r2 = fi.impute(G, sg, key, targets=targets)
        assert np.array_equal(r1.individuals, r2.individuals)
        a, b = np.asarray(r1.par_sum, float), np.asarray(r2.par_sum, float)
        assert np.allclose(a, b, atol=1e-5, equal_nan=True)
    # realized: the realized kinship of the rows from the genotypes (a GRM / 2)
    Z = np.where(np.isnan(G), 2 * p, G)
    Z = (Z - 2 * p) / np.sqrt(2 * p * (1 - p))
    grm = Z @ Z.T / p.size
    s2 = fi.FamilyGraph.from_structure(fs, realized=0.25 * (grm + grm.T))
    r3 = fi.impute(G, s2, 'glaive', kinship='realized')
    assert r3.options['kinship'] == 'realized'
    assert np.isfinite(np.asarray(r3.par_sum, float)).mean() > 0.5
    pr = fi.plan(s2, 'glaive', options={'kinship': 'realized'})
    assert pr.diagnostics['kinship'] == 'realized' and np.all(pr.tau2 >= 0)
    assert raises(ValueError, fi.impute, G, sg, 'glaive', kinship='realized')     # no table
    assert raises(ValueError, fi.impute, G, fam, 'glaive', kinship='realized')    # no structure
    assert raises(ValueError, fi.impute, G, sg, 'glaive', kinship='bogus')
    assert raises(ValueError, fi.plan, fam, 'lin_eq2', options={'kinship': 'realized'})


def test_fused_kernel_with_structure_graphs():
    """Packed input with a uniform mean goes through the fused kernel (FI-10): from_structure
    graphs, expected and realized, impute the same as the NumPy path and, in expected mode, as
    the pedigree graph."""
    from falconer.fam_impute import _kernel
    from falconer.geno import Bed
    assert _kernel._lib() is not None, 'the fused kernel did not compile'
    mo, fa, sex, row = local_pedigree(13, n0=30, n_gen=4)
    mo, fa, sex, row, nodes = genotype_subset(mo, fa, sex, row, 4, 0.8, 0.1)
    fam, sg, fs = both_graphs(mo, fa, sex, row, nodes)
    rng = np.random.default_rng(6)
    p = rng.uniform(0.1, 0.9, 41)
    X = gene_drop(fam, p, rng)
    G = np.empty((nodes.size, p.size))
    G[fam.row[fam.row >= 0]] = X[fam.row >= 0]
    G[rng.random(G.shape) < 0.05] = np.nan
    Z = np.where(np.isnan(G), 0.0, (G - 2 * p) / np.sqrt(2 * p * (1 - p)))
    grm = Z @ Z.T / p.size
    ke = fs.kinship_expected
    off = ke['row1'] < ke['row2']
    a, b = ke['row1'][off], ke['row2'][off]
    s2 = fi.FamilyGraph.from_structure(fs, realized={'row1': a, 'row2': b,
                                                     'phi': 0.5 * grm[a, b]})
    geno = (Bed.from_dosage(G).packed, G.shape[0])
    rows = np.arange(nodes.size)
    nd = fam.row_node[rows]
    targets = rows[(fam.mother[nd] >= 0) & (fam.father[nd] >= 0)]
    calls = [0]
    orig = _kernel.Fused.apply

    def counted(this, *a_, **k_):
        calls[0] += 1
        return orig(this, *a_, **k_)
    _kernel.Fused.apply = counted
    try:
        for graph, kin in ((sg, 'expected'), (s2, 'realized')):
            for method in (['glaive', 'uaf_pop'], 'lin_leq2', 'lin_leq2:weights=equal'):
                calls[0] = 0
                r = fi.impute(geno, graph, method, freq=p, targets=targets, kinship=kin,
                              block_snps=16)
                assert calls[0] > 0, (kin, method)
                with _kernel.use_fused(False):
                    ref = fi.impute(geno, graph, method, freq=p, targets=targets, kinship=kin,
                                    block_snps=16)
                assert np.array_equal(np.asarray(r.target_par_sum),
                                      np.asarray(ref.target_par_sum), equal_nan=True)
                assert r.options['kinship'] == kin
                if kin == 'expected':
                    rp = fi.impute(geno, fam, method, freq=p, targets=targets, block_snps=16)
                    assert np.allclose(np.asarray(r.par_sum, float), np.asarray(rp.par_sum, float),
                                       atol=1e-5, equal_nan=True)
    finally:
        _kernel.Fused.apply = orig


def test_structure_graph_queries():
    """Kinship of latent slots from the tables; no single pedigree; skeleton fields."""
    mo, fa, sex, row = local_pedigree(2, n0=20, n_gen=4)
    mo, fa, sex, row, nodes = genotype_subset(mo, fa, sex, row, 5, 0.8)
    fam, sg, fs = both_graphs(mo, fa, sex, row, nodes)
    cr = fs.couple_relative
    pp = sg.parents_of(np.arange(sg.n_rows))
    for k in range(0, len(cr['couple_id']), 7):
        c, r = int(cr['couple_id'][k]), int(cr['genotyped_row'][k])
        kid = int(np.flatnonzero(fs.family == c)[0])
        mnode = pp.mother[kid]
        if not sg.genotyped[mnode]:
            assert sg.kinship(mnode, sg.row_node[r]) == cr['phi_mother'][k]
        assert sg.cross([c], [r])[0, 0] == cr['phi_mother'][k] + cr['phi_father'][k]
    assert raises(ValueError, sg.a_inverse)
    assert raises(ValueError, lambda: sg.henderson.kinship)
    gen_rows = np.arange(sg.n_rows)
    assert np.allclose(sg.kinship(gen_rows, gen_rows), fam.kinship(fam.row_node[gen_rows],
                                                                   fam.row_node[gen_rows]))
    for tok in ('par', 'FS', 'deg_eq2', 'deg_leq3', 'any_relative'):
        a = fi.Coverage(fam, gen_rows).token(tok)
        b = fi.Coverage(sg, gen_rows).token(tok)
        assert np.array_equal(a, b), tok


# ---- two-pedigree blocks: moment tables averaged over pedigrees ----------------------------------

_KEYS = {'couples': ('couple_id',), 'proband_couple': ('row',),
         'couple_relative': ('couple_id', 'genotyped_row'),
         'couple_couple': ('couple_id1', 'couple_id2'), 'kinship_expected': ('row1', 'row2')}


def average_tables(tabs, weights):
    """The pi-weighted average of moment_tables of several pedigrees (same rows and couple ids);
    a row missing from a pedigree's table is 0 there."""
    out = {}
    for name, keys in _KEYS.items():
        acc = {}
        cols = [c for c in tabs[0][name] if c not in keys]
        for t, w in zip(tabs, weights):
            for i in range(len(t[name][keys[0]])):
                k = tuple(int(t[name][c][i]) for c in keys)
                cur = acc.setdefault(k, {c: 0.0 for c in cols})
                for c in cols:
                    if t[name][c].dtype == bool or name == 'proband_couple':
                        cur[c] = t[name][c][i]
                    else:
                        cur[c] += w * float(t[name][c][i])
        ks = sorted(acc)
        tab = {c: np.array([k[j] for k in ks], dtype=np.int64) for j, c in enumerate(keys)}
        for c in cols:
            tab[c] = np.array([acc[k][c] for k in ks])
        out[name] = schema.validate_table(name, tab)
    return out


def pedigree_moments(m, f, row_node, cm, cf):
    """(K, S, M) of one pedigree: relationship matrix of the rows, the cross covariance of each
    couple's mean parent with the rows, and the couples' covariance (sigma^2 units)."""
    rn = np.asarray(row_node)
    row = np.full(len(m), -1)
    row[rn] = np.arange(rn.size)
    g = fi.FamilyGraph.from_pedigree(m, f, row)
    K = 2 * g.kinship(rn[:, None], rn[None, :])
    S = (g.kinship(np.asarray(cm)[:, None], rn[None, :])
         + g.kinship(np.asarray(cf)[:, None], rn[None, :]))
    a = np.asarray(cm)
    b = np.asarray(cf)
    M = 0.5 * (g.kinship(a[:, None], a[None, :]) + g.kinship(a[:, None], b[None, :])
               + g.kinship(b[:, None], a[None, :]) + g.kinship(b[:, None], b[None, :]))
    return K, S, M


def po_block(pi_a=0.7):
    """Rows 0 (i) and 1 (l), both female.  Pedigree A: l is i's mother; B: l is i's daughter.
    Couple 0 is i's parents, couple 1 is l's parents.  K among the rows is the same."""
    A = dict(m=[1, 3, -1, -1, -1], f=[2, 4, -1, -1, -1], cm=[1, 3], cf=[2, 4])
    B = dict(m=[2, 0, -1, -1, -1], f=[3, 4, -1, -1, -1], cm=[2, 0], cf=[3, 4])
    return [A, B], [pi_a, 1 - pi_a], dict(mother_row=[1, -1], father_row=[-1, -1])


def hs_block(pi_a=0.6):
    """Rows 0 and 1, each its own couple.  A: half sibs through their mother (node 2); B: first
    cousins (their mothers are full sibs, children of nodes 6, 7).  K differs."""
    A = dict(m=[2, 2, -1, -1, -1], f=[3, 4, -1, -1, -1], cm=[2, 2], cf=[3, 4])
    B = dict(m=[2, 5, 6, -1, -1, 6, -1, -1], f=[3, 4, 7, -1, -1, 7, -1, -1], cm=[2, 5],
             cf=[3, 4])
    # in A the two couples share a mother node: give each couple its own couple id anyway
    return [A, B], [pi_a, 1 - pi_a], dict(mother_row=[-1, -1], father_row=[-1, -1])


def block_structure(peds, w, skel, **extra):
    tabs = [moment_tables(p['m'], p['f'], [0, 1], p['cm'], p['cf'], row_couple=[0, 1])
            for p in peds]
    avg = average_tables(tabs, w)
    return FamilyStructure(sex=np.zeros(2, np.int8), family=np.array([0, 1]),
                           mother_row=np.array(skel['mother_row']),
                           father_row=np.array(skel['father_row']), **avg, **extra).validate()


def test_mixture_moments_against_enumeration():
    """The moment-table predictor of a two-pedigree block is the best linear predictor of the
    mixture, and its tau2 and P are the mixture's mean squared errors, by enumeration."""
    for make in (po_block, hs_block):
        peds, w, skel = make()
        fs = block_structure(peds, w, skel)
        sg = fi.FamilyGraph.from_structure(fs)
        pl = _structure.structure_plan(sg, np.array([0, 1]), degree=None)
        Wp = np.zeros((2, 2))
        for t in range(pl.n_targets):
            r, v = pl.weights_of(t)
            Wp[t, r] = v
        Wp = Wp[pl.target]                                   # by proband
        P = pl.pcov.toarray()[np.ix_(pl.target, pl.target)]
        mom = [pedigree_moments(p['m'], p['f'], [0, 1], p['cm'], p['cf']) for p in peds]
        Kb = sum(wk * K for wk, (K, _, _) in zip(w, mom))
        Sb = sum(wk * S for wk, (_, S, _) in zip(w, mom))
        assert np.allclose(Wp, Sb @ np.linalg.inv(Kb))     # the BLP of the mixture
        # P = sum_k pi_k E_k[(T - W g)(T - W g)'] by enumeration
        Pe = sum(wk * (M - Wp @ S.T - S @ Wp.T + Wp @ K @ Wp.T) for wk, (K, S, M) in zip(w, mom))
        assert np.allclose(P, Pe, atol=1e-12)
        if make is po_block:
            # K is the same in both pedigrees: design 8.2's fixed-K identity, target by target
            K = mom[0][0]
            assert np.allclose(mom[1][0], K)
            Ki = np.linalg.inv(K)
            for t in range(2):
                lhs = sum(wk * (M[t, t] - S[t] @ Ki @ S[t] + (S[t] - Sb[t]) @ Ki @ (S[t] - Sb[t]))
                          for wk, (_, S, M) in zip(w, mom))
                Vb = sum(wk * M[t, t] for wk, (_, _, M) in zip(w, mom))
                assert np.isclose(lhs, Vb - Sb[t] @ Ki @ Sb[t])
                assert np.isclose(lhs, P[t, t])


def sets_tables(peds, w, ids):
    """The pedigree sets of a block: pedigrees and pedigree_weights tables by ids."""
    rows = {k: [] for k in ('block', 'pedigree', 'iid', 'father', 'mother', 'sex', 'sampled')}
    for k, p in enumerate(peds):
        n = len(p['m'])
        name = [ids[v] if v < len(ids) else '~lat%d' % v for v in range(n)]
        fathers = set(p['f']) - {-1}
        for v in range(n):
            rows['block'].append(0)
            rows['pedigree'].append(k)
            rows['iid'].append(name[v])
            rows['father'].append(name[p['f'][v]] if p['f'][v] >= 0 else '')
            rows['mother'].append(name[p['m'][v]] if p['m'][v] >= 0 else '')
            rows['sex'].append('male' if v in fathers else 'female')
            rows['sampled'].append(v < len(ids))
    wt = {'block': [0] * len(peds), 'pedigree': list(range(len(peds))),
          'log_score': list(np.log(w)), 'p': list(w)}
    return ({k: np.array(v) for k, v in rows.items()}, {k: np.array(v) for k, v in wt.items()})


def test_pedigree_set_path_and_snp_variance():
    """The pedigree sets as an ensemble: W_mix = sum_k pi_k W_k, the mixture's tau2 is at least
    the moment path's (which is the best linear predictor), and the per-SNP mixture variance
    equals its enumeration over the pedigrees."""
    ids = np.array(['r0', 'r1'])
    for make in (po_block, hs_block):
        peds, w, skel = make()
        ped, pw = sets_tables(peds, w, ids)
        fs = block_structure(peds, w, skel, pedigrees=ped, pedigree_weights=pw)
        sg = fi.FamilyGraph.from_structure(fs, iids=ids)
        ens = sg.ensemble
        assert ens is not None and ens.n_members == 2 and np.allclose(ens.weights, w)
        pm = fi.plan(ens, 'glaive:degree=none', targets=[0, 1])
        Wk = []
        for g in ens.graphs:
            pk = fi._gaussian.covariance_plan(g, np.array([0, 1]), degree=None)
            Wd = np.zeros((2, 2))
            for j in range(2):
                r, v = pk.weights_of(pk.target[j])
                Wd[j, r] = v
            Wk.append(Wd)
        Wmix = np.zeros((2, 2))
        for j in range(2):
            r, v = pm.weights_of(pm.target[j])
            Wmix[j, r] = v
        assert np.allclose(Wmix, sum(wk * W for wk, W in zip(w, Wk)))
        ms = _structure.structure_plan(sg, np.array([0, 1]), degree=None)
        assert np.all(pm.tau2[pm.target] >= ms.tau2[ms.target] - 1e-12)
        # per-SNP mixture variance
        rng = np.random.default_rng(4)
        m = 25
        f = rng.uniform(0.1, 0.9, m)
        G = rng.binomial(2, f, size=(2, m)).astype(float)
        G[0, 3] = np.nan
        tb, var = _structure.mixture_variance(ens, np.array([0, 1]), G, freq=f, degree=None)
        mu, s2 = 2 * f, 2 * f * (1 - f)
        X = np.where(np.isnan(G), 0.0, G - mu)
        hats, t2s = [], []
        for g, W in zip(ens.graphs, Wk):
            pk = fi._gaussian.covariance_plan(g, np.array([0, 1]), degree=None)
            hats.append(mu + W @ X)
            t2s.append(pk.tau2[pk.target])
        tbar = sum(wk * h for wk, h in zip(w, hats))
        want = (sum(wk * t2 for wk, t2 in zip(w, t2s))[:, None] * s2[None, :]
                + sum(wk * (h - tbar) ** 2 for wk, h in zip(w, hats)))
        assert np.allclose(tb, tbar) and np.allclose(var, want)


def test_pedigree_sets_with_lone_rows():
    """A row in no pedigree block is a lone component of the ensemble; with K the same in
    every pedigree (the parent-or-child block) W_mix is the moment path's predictor."""
    A = dict(m=[1, 3, -1, -1, -1, 6, -1, -1], f=[2, 4, -1, -1, -1, 7, -1, -1], cm=[1, 3, 6],
             cf=[2, 4, 7])
    B = dict(m=[2, 0, -1, -1, -1, 6, -1, -1], f=[3, 4, -1, -1, -1, 7, -1, -1], cm=[2, 0, 6],
             cf=[3, 4, 7])
    tabs = [moment_tables(p['m'], p['f'], [0, 1, 5], p['cm'], p['cf'], row_couple=[0, 1, 2])
            for p in (A, B)]
    ids = np.array(['r0', 'r1', 'r2'])
    peds, w, _ = po_block(0.7)
    ped, pw = sets_tables(peds, w, ids[:2])
    fs = FamilyStructure(sex=np.zeros(3, np.int8), family=np.arange(3),
                         mother_row=np.array([1, -1, -1]), father_row=np.full(3, -1),
                         pedigrees=ped, pedigree_weights=pw,
                         **average_tables(tabs, w)).validate()
    sg = fi.FamilyGraph.from_structure(fs, iids=ids)
    ens = sg.ensemble
    assert ens.n_members == 3 and np.unique(ens.component).size == 2
    assert ens.row_component[2] >= 0 and ens.row_component[2] != ens.row_component[0]
    pm = fi.plan(ens, 'glaive:degree=none', targets=[0, 1])
    ms = fi.plan(sg, 'glaive:degree=none', targets=[0, 1])
    assert np.allclose(pm.tau2[pm.target], ms.tau2[ms.target])
    assert max_w_diff(pm, ms) < 1e-12
    tb, var = _structure.mixture_variance(ens, np.array([0, 1, 2]),
                                          np.ones((3, 4)), freq=np.full(4, 0.5), degree=None)
    assert np.allclose(var[2], 0.25 * 0.5)                 # a lone row: tau2 = 1/4, sigma^2 1/2


# ---- realized mode -------------------------------------------------------------------------------

def single_proband_family():
    """Proband i (node 4) of a latent mother M (2) and father F (3); M's parents GM (0,
    genotyped) and GF (1); M's sister A (5, genotyped); A's child C (7, genotyped) with an
    outsider (6); M's child H (9, genotyped) with another man (8).  Rows: i, GM, A, C, H."""
    mo = [-1, -1, 0, -1, 2, 0, -1, 5, -1, 2]
    fa = [-1, -1, 1, -1, 3, 1, -1, 6, -1, 8]
    nodes = np.array([4, 0, 5, 7, 9])
    return np.array(mo), np.array(fa), nodes


def structure_of(mo, fa, nodes, realized=None):
    fs = FamilyStructure.from_pedigree({'mother': mo, 'father': fa}, nodes)
    return fs, fi.FamilyGraph.from_structure(fs, realized=realized)


def dense_w(pl, t, n):
    r, v = pl.weights_of(t)
    out = np.zeros(n)
    out[r] = v
    return out


def test_realized_closed_forms():
    """Expected mode, one proband with relatives that are neither descendants nor parents:
    w = e_i - K^-1 e_i / 2, tau2 = 1/2 - (K^-1)_ii / 4 and theta_perp = (K^-1)_ii - 1 =
    R^2 / (1 - R^2).  Realized mode: without genotyped full sibs the plan is the expected one,
    whatever the realized input; a sibship alone gives w = K^-1 1 / 2 and
    tau2 = 1/2 - 1' K^-1 1 / 4 on its realized kinship."""
    mo, fa, nodes = single_proband_family()
    fs, sg = structure_of(mo, fa, nodes)
    n = nodes.size
    Kb = np.zeros((n, n))
    ke = fs.kinship_expected
    Kb[ke['row1'], ke['row2']] = 2 * ke['phi']
    Kb = np.triu(Kb) + np.triu(Kb, 1).T
    Ki = np.linalg.inv(Kb)
    kii = Ki[0, 0]
    pl = fi.plan(sg, 'glaive:degree=none', targets=[0])
    t = pl.target[0]
    assert np.allclose(dense_w(pl, t, n), np.eye(n)[0] - 0.5 * Ki[:, 0], atol=1e-12)
    assert np.isclose(pl.tau2[t], 0.5 - 0.25 * kii)
    assert np.isclose(pl.theta_perp[t], kii - 1)
    R2 = Kb[0, 1:] @ np.linalg.solve(Kb[1:, 1:], Kb[1:, 0])
    assert np.isclose(pl.theta_perp[t], R2 / (1 - R2))
    rng = np.random.default_rng(2)
    a, b = np.triu_indices(n, 1)
    for _ in range(5):
        E = np.triu(rng.normal(0, 0.04, (n, n)), 1)
        K = Kb + E + E.T
        g = structure_of(mo, fa, nodes, realized={'row1': a, 'row2': b, 'phi': 0.5 * K[a, b]})[1]
        pr = fi.plan(g, 'glaive:degree=none', targets=[0], options={'kinship': 'realized'})
        assert np.allclose(dense_w(pr, pr.target[0], n), dense_w(pl, t, n), atol=1e-12)
        assert np.isclose(pr.tau2[pr.target[0]], pl.tau2[t])
        assert sum(pr.diagnostics['repairs'].values()) == 0
        pn = fi.plan(g, 'lin_leq3', targets=[0], options={'kinship': 'realized'})
        assert np.allclose(dense_w(pn, pn.target[0], n), dense_w(pl, t, n), atol=1e-12)
    # three full sibs of latent parents
    mo2, fa2, nodes2 = np.array([-1, -1, 0, 0, 0]), np.array([-1, -1, 1, 1, 1]), np.array([2, 3, 4])
    K0 = 0.5 * (np.ones((3, 3)) + np.eye(3))
    a, b = np.triu_indices(3, 1)
    one = np.ones(3)
    for _ in range(4):
        E = np.triu(rng.normal(0, 0.1, (3, 3)), 1)
        K = K0 + E + E.T
        g = structure_of(mo2, fa2, nodes2, realized={'row1': a, 'row2': b, 'phi': 0.5 * K[a, b]})[1]
        for key in ('lin_FS', 'glaive'):
            pr = fi.plan(g, key, targets=[0, 1, 2], options={'kinship': 'realized'})
            q = one @ np.linalg.solve(K, one)
            assert q <= 2 and sum(pr.diagnostics['repairs'].values()) == 0
            assert np.allclose(dense_w(pr, pr.target[0], 3), 0.5 * np.linalg.solve(K, one))
            assert np.isclose(pr.tau2[pr.target[0]], 0.5 - 0.25 * q)


def test_mendel_bound_repair(monkeypatch):
    """Two full sibs with a realized sharing k = -0.2 (Mendel's bound needs k >= 0): the
    repair shrinks k toward 1/2 until the bound holds (k = 0: w = (1/2, 1/2), tau2 = 0), then
    the conditioning guard (w' K_bar w <= Var(T), here 3 w^2 <= 1/2) lowers alpha further to
    k = sqrt(3/2) - 1.  Within both bounds (k = 0.3): no repair."""
    from falconer.fam_impute import _structure as st
    mo, fa, nodes = np.array([-1, -1, 0, 0]), np.array([-1, -1, 1, 1]), np.array([2, 3])
    g = structure_of(mo, fa, nodes, realized={'row1': [0], 'row2': [1], 'phi': [-0.1]})[1]
    opts = {'kinship': 'realized'}
    monkeypatch.setattr(st, '_spread_ok', lambda *x: True)
    pm = fi.plan(g, 'lin_FS', targets=[0, 1], options=opts)
    monkeypatch.undo()
    assert np.allclose(dense_w(pm, pm.target[0], 2), [0.5, 0.5], atol=1e-8)
    assert abs(pm.tau2[pm.target[0]]) < 1e-8
    assert pm.diagnostics['repairs']['mendel_bound'] == 2           # lin: one target per sib
    for key in ('glaive', 'lin_FS'):
        pl = fi.plan(g, key, targets=[0, 1], options=opts)
        t = pl.target[0]
        k = np.sqrt(1.5) - 1
        w = 0.5 / (1 + k)
        assert np.allclose(dense_w(pl, t, 2), [w, w], atol=1e-8)
        assert np.isclose(pl.tau2[t], 0.5 - w, atol=1e-8)
        d = pl.diagnostics
        nt = 1 if key == 'glaive' else 2           # glaive per couple, lin per proband (D-0154)
        assert d['repairs']['mendel_bound'] == nt and d['repairs']['ill_conditioned'] == nt
        assert d['repair_targets']['ill_conditioned'] == (['c0'] if key == 'glaive'
                                                          else ['p0', 'p1'])
    assert np.isclose(fi.plan(g, 'glaive', targets=[0, 1], options=opts)
                      .diagnostics['realized_alpha_min'], (0.5 - k) / 0.7, atol=1e-8)
    g2 = structure_of(mo, fa, nodes, realized={'row1': [0], 'row2': [1], 'phi': [0.15]})[1]
    p2 = fi.plan(g2, 'glaive', targets=[0, 1], options=opts)
    assert np.allclose(dense_w(p2, p2.target[0], 2), [0.5 / 1.3, 0.5 / 1.3])
    assert sum(p2.diagnostics['repairs'].values()) == 0


def test_realized_conditioning_guard(monkeypatch):
    """A noisy realized sibship kinship that is not positive definite, in a set with other
    relatives: the Mendel-bound repair alone stops next to the alpha at which K(alpha) turns
    singular (tau2 = 0) and gives weights of sum |w| about 60; the conditioning guard
    (w' K_bar w <= Var(T)) shrinks a little further, records `ill_conditioned`, and the
    weights stay bounded.  On a Mendelian simulation of the pedigree (unlinked loci) the
    guarded estimate beats the mean, the unguarded one is off by tens of Var(T)."""
    from falconer.fam_impute import _structure as st
    # 0 GM (genotyped), 1 GF; 2 M, 3 F (latent); 4 aunt (M's sister); 5, 6, 11, 12 the
    # sibship; 7 the aunt's spouse; 8 cousin; 9 a half sib (of M and 10)
    mo = np.array([-1, -1, 0, -1, 0, 2, 2, -1, 4, 2, -1, 2, 2])
    fa = np.array([-1, -1, 1, -1, 1, 3, 3, -1, 7, 10, -1, 3, 3])
    nodes = np.array([5, 6, 11, 12, 0, 4, 8, 9])
    fs, sg = structure_of(mo, fa, nodes)
    n = nodes.size
    Kb = 2 * sg.kinship(np.arange(n)[:, None], np.arange(n)[None, :])
    a, b = np.triu_indices(n, 1)
    E = np.triu(np.random.default_rng(93).normal(0, 0.2, (n, n)), 1)
    Kr = Kb + E + E.T
    Ks = Kb.copy()
    Ks[:4, :4] = Kr[:4, :4]                              # only the sibship's pairs are used
    assert np.linalg.eigvalsh(Ks)[0] < 0
    g = structure_of(mo, fa, nodes, realized={'row1': a, 'row2': b, 'phi': 0.5 * Kr[a, b]})[1]
    opts = {'kinship': 'realized'}
    targets = [0, 1, 2, 3]
    pl = fi.plan(g, 'glaive:degree=none', targets=targets, options=opts)
    pn = fi.plan(g, 'lin_leq3', targets=targets, options=opts)
    t = pl.target[0]
    w = dense_w(pl, t, n)
    V = pl.var_target[t]
    d = pl.diagnostics
    assert d['repairs']['mendel_bound'] == 1 and d['repairs']['ill_conditioned'] == 1
    assert np.abs(w).sum() < 2 and w @ Kb @ w <= V + 1e-8
    assert 0 < pl.tau2[t] < V
    assert np.allclose(dense_w(pn, pn.target[0], n), w, atol=1e-10)    # lin: the same solve
    assert pn.diagnostics['repairs']['ill_conditioned'] == 4            # one per proband
    monkeypatch.setattr(st, '_spread_ok', lambda *x: True)
    pu = fi.plan(g, 'glaive:degree=none', targets=targets, options=opts)
    monkeypatch.undo()
    wu = dense_w(pu, pu.target[0], n)
    assert np.abs(wu).sum() > 50 and abs(pu.tau2[pu.target[0]]) < 1e-8
    assert pu.diagnostics['realized_alpha_min'] > d['realized_alpha_min']
    rng = np.random.default_rng(7)
    m = 20000
    H = np.zeros((mo.size, 2, m), dtype=np.int8)
    for i in range(mo.size):
        for k, par in enumerate((mo[i], fa[i])):
            H[i, k] = (rng.random(m) < 0.5) if par < 0 else \
                H[par, rng.integers(0, 2, m), np.arange(m)]
    Zs = (H.sum(1) - 1.0) / np.sqrt(0.5)
    T = 0.5 * (Zs[2] + Zs[3])
    sb = sg.cross([int(fs.family[0])], np.arange(n))[0]
    for wt, lo, hi in ((w, 0.0, 0.5), (wu, 10.0, np.inf)):
        mse = np.mean((wt @ Zs[nodes] - T) ** 2)
        assert lo < mse < hi
        assert np.isclose(mse, V - 2 * wt @ sb + wt @ Kb @ wt, rtol=0.05)


def _gene_drop(mo, fa, n_chrom, m_per, rng):
    """Haplotypes (N, 2, m) of a pedigree by gene drop, allele frequency 1/2, with Haldane
    crossovers on n_chrom chromosomes of 1 M (m_per evenly spaced loci each)."""
    N = mo.size
    m = n_chrom * m_per
    pos = np.tile(np.linspace(0, 1, m_per), n_chrom)
    chrom = np.repeat(np.arange(n_chrom), m_per)
    H = np.zeros((N, 2, m), dtype=np.int8)
    for i in range(N):
        for k, par in enumerate((mo[i], fa[i])):
            if par < 0:
                H[i, k] = rng.random(m) < 0.5
                continue
            src = np.empty(m, dtype=np.int64)
            for c in range(n_chrom):
                x = np.sort(rng.random(rng.poisson(1.0)))
                sel = chrom == c
                src[sel] = (rng.integers(0, 2) + np.searchsorted(x, pos[sel])) % 2
            H[i, k] = H[par, src, np.arange(m)]
    return H


def test_realized_sibships_calibrated():
    """Sibships on a short genome (two chromosomes of 1 M), so the realized sharing of full
    sibs varies widely; the realized kinship is the GRM / 2 of the loci that are scored.  In
    realized mode the guarded BLUP beats expected mode, and its reported tau2 matches the
    realized error variance."""
    rng = np.random.default_rng(11)
    mo, fa, nodes = [], [], []
    for _ in range(150):
        base = len(mo)
        mo += [-1, -1]
        fa += [-1, -1]
        for _ in range(rng.integers(2, 5)):
            nodes.append(len(mo))
            mo.append(base)
            fa.append(base + 1)
    mo, fa, nodes = np.array(mo), np.array(fa), np.array(nodes)
    Z = (_gene_drop(mo, fa, 2, 1000, rng).sum(1) - 1.0) / np.sqrt(0.5)
    n = nodes.size
    Zr = Z[nodes]
    grm = Zr @ Zr.T / Z.shape[1]
    fs, sg = structure_of(mo, fa, nodes)
    ke = fs.kinship_expected
    a, b = np.asarray(ke['row1']), np.asarray(ke['row2'])
    off = a != b
    g = structure_of(mo, fa, nodes, realized={'row1': a[off], 'row2': b[off],
                                              'phi': 0.5 * grm[a[off], b[off]]})[1]
    out = {}
    for graph, mode in ((sg, 'expected'), (g, 'realized')):
        pl = fi.plan(graph, 'lin_FS', targets=np.arange(n), options={'kinship': mode})
        mn = nodes[pl.probands]
        T = 0.5 * (Z[mo[mn]] + Z[fa[mn]])
        mse = np.mean(((pl.W.tocsr() @ Zr[pl.rows])[pl.target] - T) ** 2)
        out[mode] = (mse, np.mean(pl.tau2[pl.target]), pl)
    pr = out['realized'][2]
    assert pr.diagnostics['repairs']['ill_conditioned'] > 0           # it acts here
    assert np.abs(pr.W.toarray()).sum(1).max() < 1.5
    assert out['realized'][0] < 0.95 * out['expected'][0]
    for mse, tau2, _ in out.values():
        assert abs(mse / tau2 - 1) < 0.05


def test_realized_propagation_calibrated():
    """Three-generation families on a short genome: latent grandparents; a genotyped mother
    and her genotyped sister; the mother's genotyped children (latent father) and the aunt's
    genotyped child.  The sisters' realized deviation reaches the children through the gene
    flow; with it, realized mode beats expected mode for the children's parents and its
    tau2 matches the realized error variance."""
    rng = np.random.default_rng(11)
    mo, fa, nodes, kids = [], [], [], []
    for _ in range(150):
        b = len(mo)
        # b GM, b+1 GF, b+2 mother, b+3 aunt, b+4 father, b+5 the aunt's spouse
        mo += [-1, -1, b, b, -1, -1]
        fa += [-1, -1, b + 1, b + 1, -1, -1]
        nodes += [b + 2, b + 3]
        for _ in range(rng.integers(1, 4)):
            nodes.append(len(mo))
            kids.append(len(nodes) - 1)
            mo.append(b + 2)
            fa.append(b + 4)
        nodes.append(len(mo))
        mo.append(b + 3)
        fa.append(b + 5)
    mo, fa, nodes, kids = np.array(mo), np.array(fa), np.array(nodes), np.array(kids)
    Z = (_gene_drop(mo, fa, 2, 1000, rng).sum(1) - 1.0) / np.sqrt(0.5)
    Zr = Z[nodes]
    grm = Zr @ Zr.T / Z.shape[1]
    fs, sg = structure_of(mo, fa, nodes)
    ke = fs.kinship_expected
    a, b = np.asarray(ke['row1']), np.asarray(ke['row2'])
    off = a != b
    g = structure_of(mo, fa, nodes, realized={'row1': a[off], 'row2': b[off],
                                              'phi': 0.5 * grm[a[off], b[off]]})[1]
    out = {}
    for graph, mode in ((sg, 'expected'), (g, 'realized')):
        pl = fi.plan(graph, 'glaive', targets=kids, options={'kinship': mode})
        mn = nodes[pl.probands]
        T = 0.5 * (Z[mo[mn]] + Z[fa[mn]])
        mse = np.mean(((pl.W.tocsr() @ Zr[pl.rows])[pl.target] - T) ** 2)
        out[mode] = (mse, np.mean(pl.tau2[pl.target]), pl)
    pr = out['realized'][2]
    assert pr.diagnostics['realized_descendants'] > 0
    assert np.abs(pr.W.toarray()).sum(1).max() < 1.5
    assert out['realized'][0] < 0.98 * out['expected'][0]
    for mse, tau2, _ in out.values():
        assert abs(mse / tau2 - 1) < 0.05


def test_realized_sibship_moments():
    """Realized moments of a couple with two genotyped children, a genotyped mother, her
    sister and a grandchild, against a hand-built solve: the realized deviations of the two
    pairs of full sibs, pushed through the gene flow, K = K_bar + L D L', s = s_bar +
    (L_M + L_F) D L' / 2.  Given the mother and the children, the aunt and the grandchild
    then carry no information (weight 0), as with the true moments; an unlisted sib pair
    keeps its expected value."""
    # nodes: 0 GM, 1 GF (latent); 2 mother (genotyped), 3 father; 4 aunt (genotyped);
    # 5, 6 children; 7 spouse of child 5; 8 grandchild (child of 5 and 7)
    mo = np.array([-1, -1, 0, -1, 0, 2, 2, -1, 5])
    fa = np.array([-1, -1, 1, -1, 1, 3, 3, -1, 7])
    nodes = np.array([5, 6, 2, 4, 8])                        # rows: c1, c2, mother, aunt, gc
    fs, sg = structure_of(mo, fa, nodes)
    n = nodes.size
    pe = fi.plan(sg, 'glaive:degree=none', targets=[0, 1])
    Kb = 2 * sg.kinship(np.arange(n)[:, None], np.arange(n)[None, :])
    E = np.triu(np.random.default_rng(8).normal(0, 0.04, (n, n)), 1)
    Kr = Kb + E + E.T
    a, b = np.triu_indices(n, 1)
    g = structure_of(mo, fa, nodes, realized={'row1': a, 'row2': b, 'phi': 0.5 * Kr[a, b]})[1]
    pl = fi.plan(g, 'glaive:degree=none', targets=[0, 1], options={'kinship': 'realized'})
    cid = int(fs.family[0])
    Sb = g.cross([cid], np.arange(n))[0]
    # the two children (0, 1) and the mother and her sister (2, 3) are pairs of full sibs;
    # gene flow from them (columns) into the set (rows: c1, c2, mother, aunt, gc)
    L = np.array([[1, 0, 0.5, 0], [0, 1, 0.5, 0], [0, 0, 1, 0], [0, 0, 0, 1],
                  [0.5, 0, 0.25, 0]])
    D = np.zeros((4, 4))
    D[0, 1] = D[1, 0] = Kr[0, 1] - Kb[0, 1]
    D[2, 3] = D[3, 2] = Kr[2, 3] - Kb[2, 3]
    K = Kb + L @ D @ L.T
    S = Sb + 0.5 * L[2] @ D @ L.T                            # slots: the mother, a latent father
    w = np.linalg.solve(K, S)
    assert np.allclose(w[[3, 4]], 0, atol=1e-12)
    t = pl.target[0]
    assert pl.target[0] == pl.target[1] and pl.n_targets == 1
    assert np.allclose(dense_w(pl, t, n), w, atol=1e-12)
    assert np.isclose(pl.tau2[t], pe.var_target[pe.target[0]] - S @ w)
    assert np.isclose(pl.var_target[t], pe.var_target[pe.target[0]])
    d = pl.diagnostics
    assert d['realized_missing_pairs'] == 0 and d['realized_descendants'] == 3
    assert sum(d['repairs'].values()) == 0
    assert not np.allclose(dense_w(pe, pe.target[0], n), w)
    # no sib pair listed: the expected plan
    keep = ~(((a == 0) & (b == 1)) | ((a == 2) & (b == 3)))
    g2 = structure_of(mo, fa, nodes, realized={'row1': a[keep], 'row2': b[keep],
                                               'phi': 0.5 * Kr[a, b][keep]})[1]
    p2 = fi.plan(g2, 'glaive:degree=none', targets=[0, 1], options={'kinship': 'realized'})
    assert np.allclose(dense_w(p2, p2.target[0], n), dense_w(pe, pe.target[0], n), atol=1e-12)
    assert p2.diagnostics['realized_missing_pairs'] == 2


def test_realized_trio_exact():
    """Both parents genotyped: the realized mode imputes their mean exactly (tau2 = 0, no
    repair), however the realized kinship of the relatives on their sides is perturbed."""
    # nodes: 0, 1 grandparents (0 genotyped); 2 mother (of 0, 1), 3 father, 4 aunt; 5, 6 children
    mo = np.array([-1, -1, 0, -1, 0, 2, 2])
    fa = np.array([-1, -1, 1, -1, 1, 3, 3])
    nodes = np.array([5, 6, 2, 3, 0, 4])
    n = nodes.size
    fs, sg = structure_of(mo, fa, nodes)
    Kb = 2 * sg.kinship(np.arange(n)[:, None], np.arange(n)[None, :])
    rng = np.random.default_rng(5)
    for _ in range(5):
        E = np.triu(rng.normal(0, 0.05, (n, n)), 1)
        Kr = Kb + E + E.T
        a, b = np.triu_indices(n, 1)
        g = structure_of(mo, fa, nodes, realized={'row1': a, 'row2': b,
                                                  'phi': 0.5 * Kr[a, b]})[1]
        pl = fi.plan(g, 'glaive:degree=none', targets=[0, 1], options={'kinship': 'realized'})
        t = pl.target[0]
        assert np.allclose(dense_w(pl, t, n), [0, 0, 0.5, 0.5, 0, 0], atol=1e-12)
        assert abs(pl.tau2[t]) < 1e-12 and pl.diagnostics['repairs']['mendel_bound'] == 0
        # lin never conditions on a genotyped parent (D-0154): no weight on the parents
        pn = fi.plan(g, 'lin_leq2', targets=[0, 1], options={'kinship': 'realized'})
        for j in range(2):
            wn = dense_w(pn, pn.target[j], n)
            assert np.all(wn[2:4] == 0) and pn.tau2[pn.target[j]] > 0.05


# ---- soft membership -----------------------------------------------------------------------------

def soft_structure(p_hs=0.6):
    peds, w, skel = hs_block(p_hs)
    ids = np.array(['r0', 'r1'])
    pairs = {'id1': np.array(['r0', 'r0', 'r0']), 'id2': np.array(['r1', 'r1', 'r1']),
             'type': np.array(['u1v1a1', 'u2v2a2', 'other']), 'orientation': np.array(['', '', '']),
             'p': np.array([p_hs, 1 - p_hs, 0.0]), 'p_pairwise': np.array([p_hs, 1 - p_hs, 0.0])}
    fs = block_structure(peds, w, skel, pairs=pairs)
    return fs, ids


def test_soft_membership_lin():
    """lin's degree classes read the pair table's probabilities: equal weights are the
    membership probabilities; BLUP sets take every relative with a positive probability."""
    fs, ids = soft_structure(0.6)
    sg = fi.FamilyGraph.from_structure(fs, iids=ids)
    hard = fi.FamilyGraph.from_structure(fs)                 # no ids: no pair table
    assert sg.pair_dist is not None and hard.pair_dist is None
    for key, pw in (('lin_eq2', 0.6), ('lin_eq3', 0.4), ('lin_leq3', 1.0), ('lin_leq2', 0.6)):
        pl = fi.plan(sg, key + ':weights=equal', targets=[0, 1])
        assert pl.mode == 'renormalized' and pl.diagnostics['membership'] == 'soft'
        for j, (me, other) in enumerate(((0, 1), (1, 0))):
            wd = dict(zip(*[x.tolist() for x in pl.weights_of(pl.target[j])]))
            assert wd == {me: 1.0, other: pw}, (key, wd)
            w = np.array([1.0, pw]) / (1 + pw)
            cid = int(fs.family[me])
            s = sg.cross([cid], [me, other])[0]
            K = 2 * sg.kinship(np.array([[me, me], [other, other]]),
                               np.array([[me, other], [me, other]]))
            v, _ = sg.couple_var([cid])
            assert np.isclose(pl.tau2[pl.target[j]], v[0] - 2 * w @ s + w @ K @ w)
    assert raises(ValueError, fi.plan, sg, 'lin_eq4:weights=equal', targets=[0, 1])
    # BLUP: the expected kinship 0.6/8 + 0.4/16 = 0.1 has degree 2, so the hard lin_eq3 set has
    # no relative; with the pair table the cousin probability brings it in
    phi = 0.6 / 8 + 0.4 / 16
    assert np.isclose(sg.kinship(0, 1), phi)
    assert raises(ValueError, fi.plan, hard, 'lin_eq3', targets=[0, 1])
    pl = fi.plan(sg, 'lin_eq3', targets=[0, 1])
    K = np.array([[1, 2 * phi], [2 * phi, 1]])
    for j in range(2):
        s = sg.cross([int(fs.family[j])], [j, 1 - j])[0]
        wd = dict(zip(*[x.tolist() for x in pl.weights_of(pl.target[j])]))
        w = np.linalg.solve(K, s)
        assert np.isclose(wd[j], w[0]) and np.isclose(wd[1 - j], w[1])
    assert pl.diagnostics['membership'] == 'soft'


def test_soft_relatives_parent_mass():
    """The mass of the type 'is the proband's parent' never counts for equal weights."""
    fs, ids = soft_structure(0.6)
    pairs = {'id1': np.array(['r0', 'r0', 'r0']), 'id2': np.array(['r1', 'r1', 'r1']),
             'type': np.array(['u1v0a1', 'u1v1a2', 'other']), 'orientation': np.array(['', '', '']),
             'p': np.array([0.3, 0.7, 0.0]), 'p_pairwise': np.array([0.3, 0.7, 0.0])}
    fs.pairs = pairs
    sg = fi.FamilyGraph.from_structure(fs.validate(), iids=ids)
    ip, rel, P = _structure.soft_relatives(sg, [0, 1], 'deg', 1, 1)
    # from r0's view r1 is a parent with 0.3 (excluded) or a full sib with 0.7; from r1's view
    # r0 is a child (0.3) or a full sib
    assert rel.tolist() == [1, 0] and np.allclose(P, [0.7, 1.0])
    ip, rel, P = _structure.soft_relatives(sg, [0, 1], 'deg', 1, 1, exclude_parent=False)
    assert np.allclose(P, [1.0, 1.0])
    ip, rel, P = _structure.soft_relatives(sg, [0, 1], 'FS', 0, 0)
    assert np.allclose(P, [0.7, 0.7])


# ---- the Schur check -----------------------------------------------------------------------------

def three_sibs(phi_pairs):
    """One couple with three genotyped children and the given expected kinship between them."""
    (a, b, c) = phi_pairs
    ke = {'row1': np.array([0, 0, 0, 1, 1, 2]), 'row2': np.array([0, 1, 2, 1, 2, 2]),
          'phi': np.array([0.5, a, b, 0.5, c, 0.5])}
    keep = (ke['phi'] != 0) | (ke['row1'] == ke['row2'])
    ke = {k: v[keep] for k, v in ke.items()}
    return FamilyStructure(
        sex=np.zeros(3, np.int8), family=np.zeros(3, np.int64), mother_row=np.full(3, -1),
        father_row=np.full(3, -1),
        couples={'couple_id': np.array([0]), 'oriented': np.array([True]),
                 'phi_mm': np.array([0.5]), 'phi_ff': np.array([0.5]), 'phi_mf': np.array([0.0])},
        proband_couple={'row': np.arange(3), 'couple_id': np.zeros(3, np.int64)},
        couple_relative={'couple_id': np.zeros(3, np.int64), 'genotyped_row': np.arange(3),
                         'phi_mother': np.full(3, 0.25), 'phi_father': np.full(3, 0.25)},
        couple_couple=None, kinship_expected=ke).validate()


def test_schur_check_repairs():
    """Expected mode: tables that are not jointly PSD are repaired and counted by cause; tables
    of a pedigree never are."""
    sg = fi.FamilyGraph.from_structure(three_sibs((0.05, 0.05, 0.05)))
    pl = fi.plan(sg, 'glaive', targets=[0, 1, 2])
    assert pl.diagnostics['repairs']['tau2_clipped'] == 1 and np.all(pl.tau2 >= 0)
    sg = fi.FamilyGraph.from_structure(three_sibs((0.3, -0.3, 0.3)))
    pl = fi.plan(sg, 'glaive', targets=[0, 1, 2])
    assert pl.diagnostics['repairs']['indefinite'] == 1 and np.all(pl.tau2 >= 0)
    sg = fi.FamilyGraph.from_structure(three_sibs((0.25, 0.25, 0.25)))
    pl = fi.plan(sg, 'glaive', targets=[0, 1, 2])
    assert sum(pl.diagnostics['repairs'].values()) == 0
    assert np.isclose(pl.tau2[0], 0.5 / 4)                  # N = 3 sibs: Var(T) / (N + 1)


def test_from_structure_and_ensemble_scaling_bounded_ram():
    """from_structure keeps ensemble lazy, builds sparse-row_node ensemble members in O(K) RAM
    rather than O(K * n_rows), and matches exact parity on row_node, node_of, and glaive plans."""
    import time
    import tracemalloc

    n_blocks = 1000
    n_rows = 5000                         # > 4096 sparse-row_node threshold
    ids = np.array(['ID%05d' % i for i in range(n_rows)], dtype=str)
    # 1,000 blocks of 2 people (rows 2*b, 2*b+1), 2 pedigrees per block + 3,000 lone rows
    ped_b, ped_k, ped_i, ped_f, ped_m, ped_s, ped_samp = [], [], [], [], [], [], []
    wb, wk, wls, wp = [], [], [], []
    for b in range(n_blocks):
        r0, r1 = ids[2 * b], ids[2 * b + 1]
        lf, lm = '~%s.F' % r0, '~%s.M' % r0
        # pedigree 0: full sibs
        for iid_, fa_, mo_, sx_, sm_ in (
            (r0, lf, lm, 'female', True), (r1, lf, lm, 'male', True),
            (lf, '', '', 'male', False), (lm, '', '', 'female', False),
        ):
            ped_b.append(b); ped_k.append(0); ped_i.append(iid_)
            ped_f.append(fa_); ped_m.append(mo_); ped_s.append(sx_); ped_samp.append(sm_)
        wb.append(b); wk.append(0); wls.append(-1.0); wp.append(0.7)
        # pedigree 1: unrelated (separate latent parents)
        lf1, lm1 = '~%s.F' % r1, '~%s.M' % r1
        for iid_, fa_, mo_, sx_, sm_ in (
            (r0, lf, lm, 'female', True), (r1, lf1, lm1, 'male', True),
            (lf, '', '', 'male', False), (lm, '', '', 'female', False),
            (lf1, '', '', 'male', False), (lm1, '', '', 'female', False),
        ):
            ped_b.append(b); ped_k.append(1); ped_i.append(iid_)
            ped_f.append(fa_); ped_m.append(mo_); ped_s.append(sx_); ped_samp.append(sm_)
        wb.append(b); wk.append(1); wls.append(-2.0); wp.append(0.3)

    ped = {
        'block': np.array(ped_b, dtype=np.int64), 'pedigree': np.array(ped_k, dtype=np.int64),
        'iid': np.array(ped_i, dtype=str), 'father': np.array(ped_f, dtype=str),
        'mother': np.array(ped_m, dtype=str), 'sex': np.array(ped_s, dtype=str),
        'sampled': np.array(ped_samp, dtype=bool),
    }
    pw = {
        'block': np.array(wb, dtype=np.int64), 'pedigree': np.array(wk, dtype=np.int64),
        'log_score': np.array(wls, dtype=float), 'p': np.array(wp, dtype=float),
    }
    cids = np.arange(n_rows, dtype=np.int64)
    fs = FamilyStructure(
        sex=np.zeros(n_rows, dtype=np.int8), family=cids,
        mother_row=np.full(n_rows, -1, dtype=np.int64),
        father_row=np.full(n_rows, -1, dtype=np.int64),
        pedigrees=ped, pedigree_weights=pw,
        couples={'couple_id': cids, 'oriented': np.zeros(n_rows, dtype=bool),
                 'phi_mm': np.full(n_rows, 0.5), 'phi_ff': np.full(n_rows, 0.5),
                 'phi_mf': np.zeros(n_rows)},
        proband_couple={'row': cids, 'couple_id': cids},
        couple_relative={'couple_id': cids, 'genotyped_row': cids,
                         'phi_mother': np.full(n_rows, 0.25), 'phi_father': np.full(n_rows, 0.25)},
        couple_couple=None,
        kinship_expected={'row1': cids, 'row2': cids, 'phi': np.full(n_rows, 0.5)},
    ).validate()

    tracemalloc.start()
    t0 = time.perf_counter()
    sg = fi.FamilyGraph.from_structure(fs, iids=ids)
    dt_fs = time.perf_counter() - t0
    assert not sg._ensemble_built, 'ensemble should be built lazily on first access'
    t1 = time.perf_counter()
    ens = sg.ensemble
    dt_ens = time.perf_counter() - t1
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert dt_fs < 10.0, 'from_structure too slow: %.2fs' % dt_fs
    assert dt_ens < 15.0, 'lazy ensemble build too slow: %.2fs' % dt_ens
    # Old dense row_node allocated 2,000 * 5,000 * 8 = 80 MB alone; compact stays well under 30 MB
    assert peak < 40_000_000, 'ensemble RAM blowup: peak=%.1f MB' % (peak / 1e6)
    assert ens.n_members == 2 * n_blocks + 1
    assert ens.graphs[0]._row_node is None
    # On-demand row_node property and node_of agree exactly
    rn = ens.graphs[0].row_node
    assert rn.shape == (n_rows,) and np.array_equal(rn, ens.graphs[0].node_of(np.arange(n_rows)))
    assert np.array_equal(ens.graphs[0].parents_of().node, [0, 1])
    # Mixture plan works seamlessly on sparse ensemble members
    pm = fi.plan(ens, 'glaive:degree=none', targets=np.array([0, 1, 2, 3]))
    assert pm.probands.tolist() == [0, 1, 2, 3]
    assert np.all(np.isfinite(pm.tau2))


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
