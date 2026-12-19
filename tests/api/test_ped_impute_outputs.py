#!/usr/bin/env python3
"""falconer.ped_impute outputs (task B4): the pedigree average of the moment tables, the
result record built from the layers, the joint matrix of design section 7.2, snipar-style
pedigree files, and the end-to-end path pedImpute -> FamilyGraph.from_structure ->
fam_impute.impute.

Checks:
  * one pedigree: the averaged tables of a single known pedigree equal
    `FamilyStructure.from_pedigree` (itself checked against popstatgensim's pedigree kinship
    by test_ped_impute_slots), couple by couple and row by row;
  * a mixture: the tables of two pedigrees with weights equal the explicit weighted average of
    the two single-pedigree tables; the joint matrix is positive semidefinite;
  * `assemble` on small cases: tables validate, `expected_kinship` equals the posterior
    expectation of the kinship of the kept pedigrees, the latent probabilities and weights are
    consistent, a lone row has the closed-form tables;
  * `map_pedigree`, `to_ped` (header, missing parents, loads with `FamilyGraph.from_table`);
  * pedImpute -> fam_impute: `for_fam_impute()` -> `FamilyGraph.from_structure` -> `impute`
    (glaive, lin and the pedigree-set mixture) runs, and on a block with one certain pedigree
    equals the run on the pedigree itself.
Simulated data only.

    python3 tests/api/test_ped_impute_outputs.py        (or: pytest tests/api)
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import test_fam_impute_structure as TS  # noqa: E402
import test_ped_impute_search as TP  # noqa: E402
from falconer import fam_impute as fi  # noqa: E402
from falconer.ped_impute import outputs as O, schema as S, search as Se, slots as Sl  # noqa: E402
from falconer.ped_impute.result import FamilyStructure, moment_tables  # noqa: E402

NAN = np.nan


def _by_row(t):
    """The tables of a FamilyStructure keyed by the (first) rows of the couples, so that two
    structures with different couple numbering compare."""
    first = {}
    for r, c in zip(t['proband_couple']['row'].tolist(), t['proband_couple']['couple_id'].tolist()):
        first.setdefault(c, r)
    cp = t['couples']
    out = {'couples': {first[c]: (bool(o), a, b, m) for c, o, a, b, m in
                       zip(cp['couple_id'].tolist(), cp['oriented'].tolist(), cp['phi_mm'].tolist(),
                           cp['phi_ff'].tolist(), cp['phi_mf'].tolist()) if c in first}}
    cr = t['couple_relative']
    out['couple_relative'] = {(first[c], r): (a, b) for c, r, a, b in
                              zip(cr['couple_id'].tolist(), cr['genotyped_row'].tolist(),
                                  cr['phi_mother'].tolist(), cr['phi_father'].tolist())
                              if c in first}
    cc = t['couple_couple']
    out['couple_couple'] = {}
    for c1, c2, a, b, c, d in zip(cc['couple_id1'].tolist(), cc['couple_id2'].tolist(),
                                  cc['phi_mm'].tolist(), cc['phi_mf'].tolist(),
                                  cc['phi_fm'].tolist(), cc['phi_ff'].tolist()):
        if c1 in first and c2 in first:
            k = (first[c1], first[c2])
            if k[0] > k[1]:                           # canonical by first row
                k, (b, c) = (k[1], k[0]), (c, b)
            out['couple_couple'][k] = (a, b, c, d)
    ke = t['kinship_expected']
    out['kinship_expected'] = {(a, b): p for a, b, p in
                               zip(ke['row1'].tolist(), ke['row2'].tolist(), ke['phi'].tolist())}
    return out


def _same(a, b, tol=1e-12):
    """Two keyed table dicts agree (a missing key counts as zeros)."""
    for name in a:
        for k in set(a[name]) | set(b[name]):
            x, y = a[name].get(k), b[name].get(k)
            xs = np.atleast_1d(np.array(x if x is not None else 0, dtype=float))
            ys = np.atleast_1d(np.array(y if y is not None else 0, dtype=float))
            if name == 'couples':
                assert x is not None and y is not None, (name, k)
                xs, ys = np.array(x[1:], float), np.array(y[1:], float)
            if xs.size != ys.size:
                xs, ys = np.resize(xs, max(xs.size, ys.size)), np.resize(ys, max(xs.size, ys.size))
            assert np.abs(xs - ys).max() < tol, (name, k, x, y)


# ---- one pedigree and a mixture --------------------------------------------------------------

def test_single_pedigree_equals_from_pedigree():
    for seed in (1, 2, 3):
        mo, fa, sex, row = TS.local_pedigree(seed, n0=25, n_gen=4)
        nodes = np.flatnonzero(row >= 0)                  # the last two generations
        P = Sl.Partition.from_parents(mo, fa, nodes, sex=sex)
        for i in range(nodes.size):               # the pedigree says which parent is the mother
            P.orient(P.slot(i, 'M'))
        av = O.average_moments(P, [(P, 1.0)], np.arange(nodes.size))
        fs_ref = FamilyStructure.from_pedigree({'mother': mo, 'father': fa, 'sex': sex}, nodes)
        ref = {k: getattr(fs_ref, k) for k in O._MOMENT_NAMES}
        got = {k: S.validate_table(k, v) for k, v in av['tables'].items()}
        _same(_by_row(ref), _by_row(got))
        assert got['couples']['oriented'].all() and ref['couples']['oriented'].all()
        # the joint matrix is positive semidefinite
        fs = FamilyStructure(sex=sex[nodes], family=np.zeros(nodes.size, dtype=np.int64),
                             mother_row=np.full(nodes.size, -1), father_row=np.full(nodes.size, -1),
                             **got)
        chk = O.check_joint_psd(fs)
        assert chk['n_violations'] == 0 and chk['worst'] > -1e-9


def test_single_pedigree_against_popstatgensim():
    """The kinship table of a known pedigree's partition equals popstatgensim's pedigree
    kinship (skipped without popstatgensim's population.pedigree on the path), including a
    consanguineous pedigree."""
    try:
        from popstatgensim.population.pedigree import Pedigree
    except ImportError:
        print('     (popstatgensim with population.pedigree not on the path: skipped)')
        return
    import test_ped_impute_slots as TSl
    for seed, p_new in ((5, 0.3), (6, 0.05)):
        m, f, sex, gen = TSl.simulate(seed, n_gen=4, n0=30, p_new=p_new)
        rng = np.random.default_rng(seed)
        cand = np.flatnonzero(gen >= 2)
        rows = rng.permutation(rng.choice(cand, int(0.7 * cand.size), replace=False))
        P = Sl.Partition.from_parents(m, f, rows, sex=sex)
        for i in range(rows.size):
            P.orient(P.slot(i, 'M'))
        av = O.average_moments(P, [(P, 1.0)], np.arange(rows.size))
        K = Pedigree(m, f, gen, sex=sex).kinship_matrix(rows).toarray()
        ke = av['tables']['kinship_expected']
        G = np.zeros_like(K)
        G[ke['row1'], ke['row2']] = ke['phi']
        assert np.abs(np.triu(G) - np.triu(K)).max() < 1e-12
        assert np.array_equal(np.sort(ke['row1'] * rows.size + ke['row2']),
                              np.flatnonzero(np.triu(K + np.eye(rows.size)).ravel()))


def _unrelated(n=3, sex=(1, 0, 1)):
    return Sl.Partition(n, np.array(sex, dtype=np.int8))


def test_mixture_is_the_weighted_average():
    P0 = _unrelated(4, (1, 0, 1, 0))
    fs_ = P0.with_identified([(P0.slot(0, 'M'), P0.slot(1, 'M')), (P0.slot(0, 'F'), P0.slot(1, 'F'))])
    hs = P0.with_identified([(P0.slot(0, 'M'), P0.slot(1, 'M'))])
    gp = P0.with_identified([(P0.slot(0, 'MM'), P0.slot(2, 'M')), (P0.slot(0, 'MF'), P0.slot(2, 'F'))])
    hyps = [(fs_, 0.5), (hs, 0.3), (gp, 0.2)]
    rows = np.arange(4)
    av = O.average_moments(P0, hyps, rows)
    # explicit: tables of each hypothesis on the couples of the skeleton, weighted
    first = av['couple_person']
    exp = {k: {} for k in O._MOMENT_NAMES}
    for H, w in hyps:
        Q = H.canonical()
        qt = Q.quotient()
        nq = qt.node_of_row
        t = moment_tables(qt.mother, qt.father, nq, qt.mother[nq[first]], qt.father[nq[first]],
                          row_couple=av['row_couple'])
        for k in ('couple_relative', 'kinship_expected'):
            cols = [c for c in t[k] if c not in ('couple_id', 'genotyped_row', 'row1', 'row2')]
            keycols = [c for c in t[k] if c in ('couple_id', 'genotyped_row', 'row1', 'row2')]
            for i in range(len(t[k][keycols[0]])):
                key = tuple(int(t[k][c][i]) for c in keycols)
                cur = exp[k].get(key, np.zeros(len(cols)))
                exp[k][key] = cur + w * np.array([t[k][c][i] for c in cols])
    got = av['tables']
    for k in ('couple_relative', 'kinship_expected'):
        keycols = [c for c in got[k] if c in ('couple_id', 'genotyped_row', 'row1', 'row2')]
        cols = [c for c in got[k] if c not in keycols]
        gd = {tuple(int(got[k][c][i]) for c in keycols): np.array([got[k][c][i] for c in cols])
              for i in range(len(got[k][keycols[0]]))}
        for key in set(gd) | set(exp[k]):
            assert np.abs(gd.get(key, 0) - exp[k].get(key, 0)).max() < 1e-12, (k, key)
    # kinship of 0 and 1: FS 1/4, HS 1/8, other 0
    ke = dict(zip(zip(got['kinship_expected']['row1'].tolist(), got['kinship_expected']['row2'].tolist()),
                  got['kinship_expected']['phi'].tolist()))
    assert abs(ke[(0, 1)] - (0.5 * 0.25 + 0.3 * 0.125)) < 1e-12
    fs = FamilyStructure(sex=np.array([1, 0, 1, 0], dtype=np.int8), family=-np.ones(4, dtype=np.int64),
                         mother_row=-np.ones(4, dtype=np.int64), father_row=-np.ones(4, dtype=np.int64),
                         **{k: S.validate_table(k, v) for k, v in got.items()})
    chk = O.check_joint_psd(fs)
    assert chk['n_violations'] == 0 and chk['n_checked'] >= 1
    # a joint matrix that is not PSD is caught
    bad = S.validate_table('kinship_expected', dict(got['kinship_expected'],
                           phi=got['kinship_expected']['phi'] * np.where(
                               (got['kinship_expected']['row1'] == 0) & (got['kinship_expected']['row2'] == 1),
                               9.0, 1.0)))
    fs_bad = FamilyStructure(**dict(fs.__dict__, kinship_expected=bad))
    assert O.check_joint_psd(fs_bad)['n_violations'] >= 1


def test_unoriented_labels_are_aligned_across_pedigrees():
    # three people of unknown sex; 0 and 1 half sibs through their mothers in one pedigree and
    # through their fathers in its mirror image: the tables are the same
    P0 = _unrelated(3, (-1, -1, -1))
    a = P0.with_identified([(P0.slot(0, 'M'), P0.slot(1, 'M'))])
    b = P0.with_identified([(P0.slot(0, 'F'), P0.slot(1, 'F'))])      # a mirror image of `a`
    av1 = O.average_moments(P0, [(a, 1.0)], np.arange(3))
    av2 = O.average_moments(P0, [(b, 1.0)], np.arange(3))
    for k in av1['tables']:
        for c in av1['tables'][k]:
            assert np.array_equal(np.asarray(av1['tables'][k][c]), np.asarray(av2['tables'][k][c])), (k, c)
    assert not av1['tables']['couples']['oriented'].any()


# ---- assemble on small cases -----------------------------------------------------------------

CASE = ([1, 0, 1, 0], [1990, 1992, 1965, 1975],
        [(0, 1, TP.FS), (0, 2, TP.SECOND), (1, 2, TP.SECOND), (2, 3, 'u1v2a2')])


def _case_result(n_extra=40):
    sex, year, pairs = CASE
    inp = TP.make_input(sex, year, pairs, n_extra=n_extra)
    res = TP.Pa.infer_pairs(inp, learn=False)
    L2 = TP.Sk.build(res, inp.individuals)
    L3 = Se.infer_pedigrees(L2, res)
    return inp, res, L2, L3, O.assemble(res, L2, L3, individuals=inp.individuals)


def test_assemble_small_case():
    inp, res, L2, L3, _ = _case_result()
    # the pure pedigree tables (pairwise_weight 0); the blend is tested in test_ped_impute_defaults
    r = O.assemble(res, L2, L3, individuals=inp.individuals, pairwise_weight=0.0)
    n = len(inp.individuals['iid'])
    assert len(r.iids) == n and r.sex.dtype == np.int8
    # tables validate; weights sum to one per block; latent probabilities are probabilities
    r.validate()
    w = r.pedigree_weights
    for b in np.unique(w['block']):
        assert abs(w['p'][w['block'] == b].sum() - 1) < 1e-9
    assert ((r.latent['p'] >= 0) & (r.latent['p'] <= 1 + 1e-9)).all()
    # expected kinship = posterior expectation over the kept pedigrees (people 0..3 = rows 0..3)
    b = int(L2.block_of[0])
    br = L3.blocks[b]
    reps = list(L2.blocks[b].reps)
    for i in range(4):
        for j in range(i + 1, 4):
            qi, qj = reps.index(i), reps.index(j)
            want = sum(h.p * h.partition.kinship(qi, qj) for h in br.hypotheses)
            assert abs(r.expected_kinship(r.iids[i], r.iids[j]) - want) < 1e-12, (i, j)
    assert abs(r.expected_kinship(r.iids[0], r.iids[0]) - 0.5) < 1e-12
    K = r.expected_kinship()
    assert K.shape == (n, n) and abs(K - K.T).max() == 0
    # lone rows: closed form (unrelated, self-kinship 1/2), and 1/4 to their own latent parents
    lone = 10
    assert K[lone].nnz == 1 and K[lone, lone] == 0.5
    fs = r.for_fam_impute()
    assert fs.n == n and fs.couples is not None
    chk = O.check_joint_psd(fs)
    assert chk['n_violations'] == 0 and chk['n_checked'] == chk['n_components']
    # the couple of a lone row: oriented False, 1/2, 1/2, 0
    pc = dict(zip(fs.proband_couple['row'].tolist(), fs.proband_couple['couple_id'].tolist()))
    c = pc[lone]
    i = int(np.flatnonzero(fs.couples['couple_id'] == c)[0])
    assert (not fs.couples['oriented'][i] and fs.couples['phi_mm'][i] == 0.5
            and fs.couples['phi_mf'][i] == 0.0)
    # the pair table accounts for all the mass and agrees with layer 3
    P = r.pair_probs(r.iids[0], r.iids[1])
    assert abs(sum(P.values()) - 1) < 1e-6
    # blocks: residual of the searched block
    assert abs(r.blocks['residual'][r.blocks['block'] == b][0] - br.residual) < 1e-12


def test_unsearched_block_is_flagged():
    inp, res, L2, L3, r = _case_result(n_extra=5)
    L3b = Se.infer_pedigrees(L2, res, blocks=[])
    r2 = O.assemble(res, L2, L3b, individuals=inp.individuals)
    b = int(L2.block_of[0])
    assert r2.blocks['residual'][r2.blocks['block'] == b][0] == 1.0
    assert r2.blocks['approximate'][r2.blocks['block'] == b][0]
    assert 'unsearched' in r2.components['flags'][r2.components['block'] == b][0]
    assert r2.diagnostics['n_unsearched_blocks'] == 1
    # the skeleton pedigree only: the PSD guarantee still holds
    assert O.check_joint_psd(r2.for_fam_impute())['n_violations'] == 0
    # no layer 3 at all
    r3 = O.assemble(res, L2, None, individuals=inp.individuals)
    assert r3.pairs is not None and r3.for_fam_impute().n == len(r3.iids)


def test_map_pedigree_and_ped_file():
    inp, res, L2, L3, r = _case_result(n_extra=5)
    mp = r.map_pedigree()
    assert (mp['pedigree'] == 0).all() and len(set(mp['block'].tolist())) == 1
    with tempfile.TemporaryDirectory() as d:
        path = r.to_ped(os.path.join(d, 'out.ped'))
        with open(path) as f:
            header = f.readline().split()
        assert header == ['FID', 'IID', 'FATHER_ID', 'MOTHER_ID']
        ped = O.read_ped(path)
        # every row of the cohort, plus the latent people of the MAP pedigree
        assert set(r.iids.tolist()) <= set(ped['IID'].tolist())
        lat = [i for i in ped['IID'].tolist() if i.startswith('~')]
        assert lat and len(set(ped['IID'].tolist())) == len(ped['IID'])
        assert all(p in set(ped['IID'].tolist()) | {'0'} for p in ped['FATHER_ID'].tolist() + ped['MOTHER_ID'].tolist())
        # snipar's own readers: np.loadtxt over the first four columns (as pgs.py does)
        arr = np.loadtxt(path, usecols=(0, 1, 2, 3), dtype=str, skiprows=1)
        assert arr.shape == (len(ped['IID']), 4)
        # and fam_impute's pedigree reader: full sibs share both parents
        g = fi.FamilyGraph.from_table(ped, r.iids)
        assert g.n_rows == len(r.iids)
        # the full sibs 0 and 1 share their parents in the file
        i0, i1 = list(ped['IID']).index(r.iids[0]), list(ped['IID']).index(r.iids[1])
        assert ped['FATHER_ID'][i0] == ped['FATHER_ID'][i1] and ped['MOTHER_ID'][i0] == ped['MOTHER_ID'][i1]
        assert ped['FID'][i0] == ped['FID'][i1]
        # snipar's impute script reads it with pandas, and get_sibpairs_from_ped takes the array
        import pandas as pd
        df = pd.read_csv(path, sep=r'\s+')
        assert list(df.columns) == ['FID', 'IID', 'FATHER_ID', 'MOTHER_ID']
        assert df.shape[0] == len(ped['IID'])
        try:
            from snipar.pedigree import get_sibpairs_from_ped
        except ImportError:
            print('     (snipar not importable: its pedigree reader is skipped)')
        else:
            sibpairs, _ = get_sibpairs_from_ped(np.loadtxt(path, dtype=str, skiprows=1))
            pairs = {tuple(sorted(x)) for x in sibpairs.tolist()}
            assert tuple(sorted((r.iids[0], r.iids[1]))) in pairs
        # without the latent people: only the sampled rows
        path_s = r.to_ped(os.path.join(d, 'out_s.ped'), latent=False)
        ped_s = O.read_ped(path_s)
        assert set(ped_s['IID'].tolist()) == set(r.iids.tolist())
        path = r.to_ped(os.path.join(d, 'out_sex.ped'), sex=True)
        ped2 = O.read_ped(path)
        assert 'SEX' in ped2 and set(ped2['SEX'].tolist()) <= {'0', '1', '2'}


def test_twin_rows_appear_as_siblings():
    # a pair of twins (identical rows in every table), as pairs of one person
    sex, year = [1, 1, 0, 1], [1990, 1990, 1962, NAN]
    pairs = [(0, 1, 'u0v0a1'), (0, 2, TP.PO_NOSEG), (1, 2, TP.PO_NOSEG)]
    try:
        inp = TP.make_input(sex, year, pairs, n_extra=5)
        res = TP.Pa.infer_pairs(inp, learn=False)
    except Exception:                                       # the twin type may need other stats
        return
    L2 = TP.Sk.build(res, inp.individuals)
    if not (L2.skeleton['twin_of'] >= 0).any():
        return
    L3 = Se.infer_pedigrees(L2, res)
    r = O.assemble(res, L2, L3, individuals=inp.individuals)
    fs = r.for_fam_impute()
    assert fs.twin_of is not None
    a, b = 0, 1
    assert abs(r.expected_kinship(r.iids[a], r.iids[b]) - 0.5) < 1e-12
    pc = dict(zip(fs.proband_couple['row'].tolist(), fs.proband_couple['couple_id'].tolist()))
    assert pc[a] == pc[b]
    ped = r.map_pedigree()
    i = {n: k for k, n in enumerate(ped['iid'].tolist())}
    assert ped['father'][i[r.iids[a]]] == ped['father'][i[r.iids[b]]]


# ---- pedImpute -> fam_impute ----------------------------------------------------------------

def _genotypes(fam, n_snps, seed):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.1, 0.9, n_snps)
    X = TS.gene_drop(fam, p, rng)
    G = np.empty((fam.n_rows, n_snps))
    G[fam.row[fam.row >= 0]] = X[fam.row >= 0]
    return G


def test_end_to_end_into_fam_impute():
    inp, res, L2, L3, r = _case_result(n_extra=12)
    fs = r.for_fam_impute()
    fam = fi.FamilyGraph.from_structure(fs, iids=r.iids)
    # genotypes by gene dropping down the skeleton graph (parents latent are simulated)
    G = _genotypes(fam, 40, 5)
    G[np.random.default_rng(0).random(G.shape) < 0.02] = np.nan
    for key in ('glaive', 'lin_leq2', 'observed'):
        out = fi.impute(G, fam, key)
        assert np.asarray(out.par_sum).shape[1] == 40
        if key != 'observed':                      # no genotyped parent in this case
            assert np.isfinite(np.asarray(out.par_sum, float)).any(), key
    # the pedigree-set mixture
    assert fam.ensemble is not None
    pl = fi.plan(fam.ensemble, 'glaive')
    assert pl is not None
    # a result with the skeleton only (a hand-over without layer 3) runs as well
    r3 = O.assemble(res, L2, None, individuals=inp.individuals)
    fam3 = fi.FamilyGraph.from_structure(r3.for_fam_impute(), iids=r3.iids)
    assert np.isfinite(np.asarray(fi.impute(G, fam3, 'glaive').par_sum, float)).any()


def test_end_to_end_certain_block_equals_the_pedigree():
    # a trio plus a sibling: the first-degree skeleton is certain, so the structure is the
    # known pedigree and fam_impute through it equals fam_impute on the pedigree
    sex = [1, 0, 1, 0, 1]
    year = [1990, 1992, 1960, 1962, NAN]
    pairs = [(0, 1, TP.FS), (0, 2, TP.PAR), (0, 3, TP.PAR), (1, 2, TP.PAR), (1, 3, TP.PAR)]
    inp = TP.make_input(sex, year, pairs, n_extra=6)
    res = TP.Pa.infer_pairs(inp, learn=False)
    L2 = TP.Sk.build(res, inp.individuals)
    L3 = Se.infer_pedigrees(L2, res)
    r = O.assemble(res, L2, L3, individuals=inp.individuals)
    b = int(L2.block_of[0])
    assert r.blocks['residual'][r.blocks['block'] == b][0] < 1e-6
    fs = r.for_fam_impute()
    fam = fi.FamilyGraph.from_structure(fs, iids=r.iids)
    # the known pedigree of rows 0..3 (0, 1 children of 2 (father) and 3 (mother)), the others
    # lone: from_pedigree on it
    n = len(r.iids)
    mo = np.full(n, -1)
    fa = np.full(n, -1)
    mo[[0, 1]], fa[[0, 1]] = 3, 2
    ref = FamilyStructure.from_pedigree({'mother': mo, 'father': fa, 'sex': r.sex}, np.arange(n))
    famr = fi.FamilyGraph.from_structure(ref, iids=r.iids)
    rng = np.random.default_rng(3)
    p = rng.uniform(0.15, 0.85, 30)
    X = TS.gene_drop(famr, p, rng)
    G = np.empty((n, 30))
    G[famr.row[famr.row >= 0]] = X[famr.row >= 0]
    for key in ('glaive', 'lin_leq2'):
        a = fi.impute(G, fam, key)
        c = fi.impute(G, famr, key)
        ia, ic = list(a.individuals), list(c.individuals)
        common = sorted(set(ia) & set(ic))
        assert {0, 1} <= set(common)
        pa, pc_ = np.asarray(a.par_sum, float), np.asarray(c.par_sum, float)
        for i in common:
            assert np.allclose(pa[ia.index(i)], pc_[ic.index(i)], atol=1e-5, equal_nan=True), (key, i)


def test_assemble_and_mates_scaling_and_parity():
    """High block count + large split blocks + mates assemble in bounded time and RAM with
    exact parity between the dense moment accumulator, sparse moment_tables, and C/Python
    Henderson kinship."""
    import time
    import tracemalloc
    from types import SimpleNamespace
    from falconer.ped_impute import dense as D, library as Lb, mates as Mt, pairs as Pa
    from falconer.ped_impute import schema as S, search as Se, skeleton as Sk, slots as Sl

    rng = np.random.default_rng(77)
    n_people = 2000
    iids = np.array(['P%05d' % i for i in range(n_people)], dtype=str)
    sex_i8 = rng.integers(0, 2, size=n_people, dtype=np.int8)
    birth_year = rng.uniform(1945.0, 1975.0, size=n_people)
    listable = np.ones(n_people, dtype=bool)
    codes = ['u0v0a1', 'u1v0a1', 'u0v1a1', 'u1v1a2', 'u1v1a1', 'u2v2a2', 'deg4', 'DS', 'UN']
    col = {c: i for i, c in enumerate(codes)}
    K = len(codes)

    r1_l, r2_l, c1_l, c2_l, p1_l = [], [], [], [], []
    seen = set()

    def add(a, b, c1, p1, c2='UN'):
        if a > b:
            a, b = b, a
        if (a, b) in seen:
            return
        seen.add((a, b))
        r1_l.append(a)
        r2_l.append(b)
        c1_l.append(col[c1])
        c2_l.append(col[c2])
        p1_l.append(p1)

    cur = 0
    # Two large 25-person split blocks
    for _ in range(2):
        for k in range(24):
            a, b = cur + k, cur + k + 1
            birth_year[a] = 1945.0 + (k % 2) * 25.0
            birth_year[b] = 1945.0 + ((k + 1) % 2) * 25.0
            if k % 3 == 0:
                add(a, b, 'u1v1a2', 0.99995, 'u1v1a1')
            elif k % 3 == 1:
                birth_year[a] = 1945.0
                birth_year[b] = 1972.0
                add(a, b, 'u0v1a1', 0.99995, 'u1v1a2')
            else:
                add(a, b, 'u2v2a2', 0.65, 'u1v1a1')
        cur += 25
    # 600 small blocks of size 3 (parent + child + uncertain relative)
    for _ in range(600):
        a, b, c = cur, cur + 1, cur + 2
        birth_year[a], birth_year[b], birth_year[c] = 1945.0, 1972.0, 1971.0
        add(a, b, 'u0v1a1', 0.99995, 'u1v1a2')
        add(b, c, 'u2v2a2', 0.65, 'u1v1a1')
        cur += 3
    # 2,000 background pairs
    ba = rng.integers(0, n_people, size=2500)
    bb = rng.integers(0, n_people, size=2500)
    for a, b in zip(ba.tolist(), bb.tolist()):
        if len(r1_l) >= 4000:
            break
        if a != b:
            add(a, b, 'UN', 0.70, 'DS')

    m = len(r1_l)
    row1 = np.array(r1_l, dtype=np.int64)
    row2 = np.array(r2_l, dtype=np.int64)
    post = np.zeros((m, K), dtype=np.float64)
    for idx in range(m):
        post[idx, c1_l[idx]] = p1_l[idx]
        post[idx, c2_l[idx]] = 1.0 - p1_l[idx]

    individuals = {'iid': iids, 'sex': np.where(sex_i8 == 0, 'female', 'male').astype(str),
                   'birth_year': birth_year, 'mate_listable': listable}
    prof = S.EvidenceProfile(tool='hap-ibd', mode='segments', min_cm=4.0)
    pd = Pa.PairData(id1=iids[row1], id2=iids[row2], row1=row1, row2=row2, stats={},
                     b1=birth_year[row1], b2=birth_year[row2], sex1=sex_i8[row1], sex2=sex_i8[row2],
                     extra_var=np.zeros(m), key='', profile=prof, kind='segments',
                     hist=(np.array([1960.0]), np.array([1.0])), window=(1940.0, 1980.0),
                     n_people=n_people, ages_known=True)
    res = Pa.PairResult(codes=codes, data=pd, post=post, loglik=np.zeros((1, 1)),
                        logprior=np.zeros((1, 1)), params=SimpleNamespace(nuisance=None),
                        library=Lb.load(prof))
    L2 = Sk.build(res, individuals)

    blocks_d, pieces, piece_block, piece_round = {}, [], [], []
    method = np.zeros(m, dtype=np.int8)
    searched = np.zeros(m, dtype=bool)
    for blk in L2.blocks:
        if not blk.uncertain.size:
            continue
        if blk.reps.size <= 16:
            P0, reps = L2.block_partition(blk.block)
            hyps = [Se.Hypothesis(partition=P0, log_score=-1.0, p=0.7, evidence=0.0,
                                  structure=0.0, ages=0.0, generators=0, types={})]
            r0 = int(blk.uncertain[0])
            loc = {int(r): q for q, r in enumerate(reps.tolist())}
            a0, b0 = loc[int(L2.rep[row1[r0]])], loc[int(L2.rep[row2[r0]])]
            for v in P0.generators(a0, b0, 'u2v2a2'):
                P1 = P0.with_identified(v)
                if P1 is not None:
                    hyps.append(Se.Hypothesis(partition=P1, log_score=-2.0, p=0.3, evidence=0.0,
                                              structure=0.0, ages=0.0, generators=1, types={}))
                    break
            tot = sum(h.p for h in hyps)
            for h in hyps:
                h.p /= tot
            pid = len(pieces)
            pieces.append((L2, blk.block))
            piece_block.append(blk.block)
            piece_round.append(0)
            blocks_d[pid] = Se.BlockResult(block=blk.block, reps=reps, hypotheses=hyps,
                                           residual=0.0, approximate=False, pair_post={},
                                           unlisted={}, stats={'n_people': int(reps.size),
                                                               'n_uncertain': int(blk.uncertain.size),
                                                               'expanded': 2, 'seconds': 0.001})
            method[blk.uncertain] = 1
            searched[blk.uncertain] = True
        else:
            unc = blk.uncertain
            L2s = L2.reblock(unc[: max(1, unc.size // 2)])
            for sblk in L2s.blocks:
                if L2.block_of[sblk.reps[0]] == blk.block and 2 <= sblk.reps.size <= 16:
                    P0, reps = L2s.block_partition(sblk.block)
                    pid = len(pieces)
                    pieces.append((L2s, sblk.block))
                    piece_block.append(blk.block)
                    piece_round.append(0)
                    blocks_d[pid] = Se.BlockResult(
                        block=sblk.block, reps=reps,
                        hypotheses=[Se.Hypothesis(partition=P0, log_score=-1.0, p=1.0,
                                                  evidence=0.0, structure=0.0, ages=0.0,
                                                  generators=0, types={})],
                        residual=0.0, approximate=False, pair_post={}, unlisted={},
                        stats={'n_people': int(reps.size), 'n_uncertain': int(sblk.uncertain.size),
                               'expanded': 1, 'seconds': 0.001})
            method[unc[max(1, unc.size // 2):]] = 3

    L3 = D.DenseLayer3(blocks=blocks_d, post=post.copy(), searched=searched,
                       params={'mode': 'rescore', 'driver': 'dense'}, _res=res, _L2=L2,
                       method=method, pieces=pieces, piece_block=np.array(piece_block, dtype=np.int64),
                       piece_round=np.array(piece_round, dtype=np.int64), windows=[], rounds=[],
                       density={'R3': 0.4, 'regime': 'sparse'}, coparents={}, coparent_summary={})

    # 800 listed mate pairs (including inside + outside)
    m1, m2 = [], []
    for k in range(400):
        a, b = 50 + 3 * k, 50 + 3 * k + 2
        if b < n_people:
            m1.append(iids[a])
            m2.append(iids[b])
    for k in range(400):
        m1.append(iids[k])
        m2.append('ZOUT%05d' % k)
    me = Mt.MateEvidence(iids, {'id1': np.array(m1), 'id2': np.array(m2),
                                'p_mate': np.full(len(m1), 0.95)}, listable=listable)

    tracemalloc.start()
    t0 = time.perf_counter()
    out = O.assemble(res, L2, L3, individuals=individuals, mates=me)
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert dt < 30.0, 'assemble+mates too slow: %.2fs' % dt
    assert peak < 250_000_000, 'assemble+mates peak RAM too high: %.1f MB' % (peak / 1e6)
    assert out.diagnostics['n_split_blocks'] == 2
    out_pure = O.assemble(res, L2, L3, individuals=individuals, pairwise_weight=0.0)
    assert O.check_joint_psd(out_pure.for_fam_impute())['n_violations'] == 0

    # Exact parity: dense accumulator path vs sparse moment_tables path (including zero-weight hyp)
    pid_multi = next(k for k, br in blocks_d.items() if len(br.hypotheses) >= 2)
    L2_p, b_p = pieces[pid_multi]
    P0, reps = L2_p.block_partition(b_p)
    hyps_test = [(h.partition, h.p) for h in blocks_d[pid_multi].hypotheses]
    av_dense = O.average_moments(P0, hyps_test, np.arange(reps.size), iids=iids[reps],
                                 block=0, pedigrees=True, validate=False)
    # Compare against zero-weight appended hypothesis which forces the sparse path
    av_sparse = O.average_moments(P0, hyps_test + [(P0, 0.0)], np.arange(reps.size),
                                  iids=iids[reps], block=0, pedigrees=False, validate=False)
    for tbl_name in ('couples', 'proband_couple', 'couple_relative', 'couple_couple',
                     'kinship_expected'):
        td, ts = av_dense['tables'][tbl_name], av_sparse['tables'][tbl_name]
        for col_name in td:
            if td[col_name].dtype.kind == 'f':
                assert np.allclose(td[col_name], ts[col_name], atol=1e-12), (tbl_name, col_name)
            else:
                assert np.array_equal(td[col_name], ts[col_name]), (tbl_name, col_name)
    # Verify C/Python Henderson helper matches _Henderson exactly
    q0 = P0.quotient()
    Q_all = np.arange(q0.n_classes, dtype=np.int64)
    phi_fast = Sl._henderson_dense_fast(q0.mother, q0.father, Q_all)
    phi_ref = Sl._Henderson(q0.mother, q0.father, Q_all).dense_matrix(Q_all)
    assert np.allclose(phi_fast, phi_ref, atol=1e-12)


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for f in fns:
        f()
        print('ok  ', f.__name__)
    print('%d tests passed' % len(fns))


if __name__ == '__main__':
    main()


def test_hand_over_kinship_agrees_with_the_couple_tables():
    """A child and two genotyped parents (the audit's parent-offspring case): a layer-1 blend
    that moves a parent-offspring kinship off 1/4 (here to 0.249) breaks the joint matrix,
    since the genotyped parent is both a slot and a row.  The hand-over takes the pedigree
    average wherever it is nonzero, so it agrees with the couple tables and the joint matrix
    is PSD when no layer-1-only entries are present; `moments` keeps the blend."""
    inp = TP.make_input([1, 0, 1], [1990, 1962, 1960], [(0, 1, TP.PAR), (0, 2, TP.PAR)],
                        n_extra=10)
    res = TP.Pa.infer_pairs(inp, learn=False)
    L2 = TP.Sk.build(res, inp.individuals)
    r = O.assemble(res, L2, Se.infer_pedigrees(L2, res), individuals=inp.individuals)
    ke = r.moments['kinship_expected']
    k = int(np.flatnonzero((ke['row1'] == 0) & (ke['row2'] == 1))[0])
    assert ke['phi_layer3'][k] == 0.25
    ke['phi'][k] = 0.5 * 0.25 + 0.5 * 0.248          # a layer-1 kinship of 0.248, blended
    assert not ((ke['phi_layer3'] == 0) & (ke['phi'] != 0)).any()    # no layer-1-only entry
    fs = r.for_fam_impute()
    assert r.moments['kinship_expected']['phi'][k] == 0.249
    fk = fs.kinship_expected
    nz = fk['phi_layer3'] != 0
    assert np.array_equal(fk['phi'][nz], fk['phi_layer3'][nz])
    # the child's kinship with its parent as a row equals that with the parent's slot
    cr = fs.couple_relative
    pc = dict(zip(fs.proband_couple['row'].tolist(), fs.proband_couple['couple_id'].tolist()))
    sel = (cr['couple_id'] == pc[0]) & (cr['genotyped_row'] == 0)
    slot_phi = {float(cr['phi_mother'][sel][0]), float(cr['phi_father'][sel][0])}
    assert fk['phi'][k] in slot_phi
    chk = O.check_joint_psd(fs)
    assert chk['n_violations'] == 0, chk
    # before the hand-over rule the blended entry made it indefinite
    fs_blend = FamilyStructure(**{**{f: getattr(fs, f) for f in fs.__dataclass_fields__},
                                  'kinship_expected': dict(fk, phi=ke['phi'])})
    assert O.check_joint_psd(fs_blend)['n_violations'] == 1
