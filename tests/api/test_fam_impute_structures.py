#!/usr/bin/env python3
"""falconer.fam_impute data structures (task FI-1a): FamilyGraph (constructors, MZ collapse,
int8 sex, couples, components, relatives), kinship and Meuwissen-Luo inbreeding on the DAG,
Henderson's A^-1, the result records, and deterministic orders.

Kinship and inbreeding are checked against popstatgensim's Pedigree when it can be imported
(test-only; those checks are skipped otherwise) and always against a dense reference
recursion.  Simulated pedigrees only.

    python3 tests/api/test_fam_impute_structures.py        (or: pytest tests/api)
"""
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import _kinship  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def psgs():
    """popstatgensim's Pedigree class, or None (the comparison is then skipped)."""
    try:
        from popstatgensim.population.pedigree import Pedigree
    except Exception:
        return None
    return Pedigree


# ---- simulated pedigrees and a dense reference ---------------------------------------------

def random_pedigree(seed, n_gen=6, per_gen=30, p_unknown=0.08, back=2):
    """A small closed population over n_gen generations: parents drawn from the previous
    `back` generations (so depths mix), a parent unknown with probability p_unknown, and
    consanguinity from the small size.  Returns (mother, father, generation, sex) with the
    nodes shuffled (not in topological order)."""
    rng = np.random.default_rng(seed)
    n = n_gen * per_gen
    gen = np.repeat(np.arange(n_gen), per_gen)
    sex = (rng.random(n) < 0.5).astype(np.int8)        # 1 male, 0 female
    mother = np.full(n, -1, dtype=np.int64)
    father = np.full(n, -1, dtype=np.int64)
    for i in range(per_gen, n):
        g = gen[i]
        pool = np.flatnonzero((gen < g) & (gen >= g - back))
        fem, mal = pool[sex[pool] == 0], pool[sex[pool] == 1]
        if fem.size and rng.random() > p_unknown:
            mother[i] = rng.choice(fem)
        if mal.size and rng.random() > p_unknown:
            father[i] = rng.choice(mal)
    perm = rng.permutation(n)
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n)
    remap = lambda p: np.where(p >= 0, inv[np.maximum(p, 0)], -1)  # noqa: E731
    return remap(mother[perm]), remap(father[perm]), gen[perm], sex[perm]


def dense_kinship(mother, father):
    """The classical tabular recursion (glaive's kinship.py), in a topological order."""
    n = mother.size
    order = np.lexsort((np.arange(n), _kinship.depth(mother, father)))
    phi = np.zeros((n, n))
    done = []
    for x in order:
        m, f = mother[x], father[x]
        prev = np.array(done, dtype=np.int64)
        row = np.zeros(prev.size)
        if m >= 0:
            row += 0.5 * phi[m, prev]
        if f >= 0:
            row += 0.5 * phi[f, prev]
        phi[x, prev] = row
        phi[prev, x] = row
        phi[x, x] = 0.5 * (1 + (phi[m, f] if m >= 0 and f >= 0 else 0.0))
        done.append(x)
    return phi


def graph_of(mother, father, sex=None, row=None):
    n = mother.size
    return fi.FamilyGraph.from_pedigree(mother, father, np.arange(n) if row is None else row,
                                        sex=None if sex is None else np.asarray(sex, np.int8))


# ---- kinship and inbreeding ---------------------------------------------------------------

def test_kinship_analytic():
    # 0,1 founders; 2,3 full sibs; 4 founder; 5 = child of 2 and 4; 6 = child of 3 and 4
    # (5, 6 half sibs through 4, and cousins through 2, 3); 7 = child of 5 (m) and 6 (f)
    mother = np.array([-1, -1, 0, 0, -1, 2, 3, 5])
    father = np.array([-1, -1, 1, 1, -1, 4, 4, 6])
    # 4 is a father, 2/3 mothers: sexes are inferred
    g = graph_of(mother, father)
    phi = g.kinship_matrix()
    assert np.isclose(phi[2, 3], 1 / 4)                 # full sibs
    assert np.isclose(phi[0, 2], 1 / 4)                 # parent-child
    assert np.isclose(phi[5, 6], 1 / 8 + 1 / 16)        # half sibs + first cousins
    assert np.isclose(g.inbreeding[7], phi[5, 6])
    assert np.isclose(phi[7, 7], (1 + 3 / 16) / 2)
    assert np.allclose(g.inbreeding[:7], 0)
    # degree by rounding -log2(phi) - 1: 3/16 is nearer degree 1 than 2; 0-5 grandparent
    assert g.degree(np.array([2, 0, 5, 0, 0]), np.array([3, 4, 6, 0, 5])).tolist() == \
        [1, -1, 1, 0, 2]
    assert np.allclose(phi, dense_kinship(mother, father))
    # one known parent: the unknown one is a distinct non-inbred founder
    g1 = graph_of(np.array([-1, -1, 0, 0]), np.array([-1, -1, -1, 1]))
    p1 = g1.kinship_matrix()
    assert np.isclose(p1[2, 3], 1 / 8) and np.isclose(p1[2, 2], 0.5)
    assert np.allclose(g1.henderson.D, [1, 1, 0.75, 0.5])


def test_kinship_matches_reference_on_random_pedigrees():
    for seed in range(4):
        mo, fa, gen, sex = random_pedigree(seed)
        g = graph_of(mo, fa, sex)
        ref = dense_kinship(mo, fa)
        assert np.allclose(g.kinship_matrix(), ref, atol=1e-14), seed
        F = np.array([ref[m, f] if m >= 0 and f >= 0 else 0.0 for m, f in zip(mo, fa)])
        assert np.allclose(g.inbreeding, F, atol=1e-14)
        assert (g.inbreeding > 0).any()                 # the fixture is consanguineous
        a = np.arange(mo.size)
        assert np.allclose(g.kinship(a[:, None], a[None, :]), ref, atol=1e-14)
        assert np.allclose(fi.inbreeding(mo, fa), g.inbreeding)
        assert np.allclose(fi.kinship_matrix(mo, fa, a[::3]), ref[np.ix_(a[::3], a[::3])])
        S = g.kinship_matrix(a[:20], sparse=True)
        assert np.allclose(S.toarray(), ref[:20, :20])


def test_kinship_matches_popstatgensim():
    Pedigree = psgs()
    if Pedigree is None:
        print('     (popstatgensim not importable: skipped)')
        return
    for seed in range(3):
        mo, fa, gen, sex = random_pedigree(10 + seed)
        ped = Pedigree(mo, fa, gen, sex=sex)
        g = graph_of(mo, fa, sex)
        n = mo.size
        a, b = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
        ref = ped.kinship(a.ravel(), b.ravel()).reshape(n, n)
        assert np.allclose(g.kinship_matrix(), ref, atol=1e-14, rtol=0), seed
        assert np.allclose(g.inbreeding, ped.inbreeding(np.arange(n)), atol=1e-14, rtol=0)
    # a pedigree from popstatgensim's own simulator (random mating in a small population)
    try:
        import popstatgensim as psg
        pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(10),
                             founders=psg.founders.Independent(n=40), seed=3)
        pop.run(6)
        ped = pop.pedigree
    except Exception as e:      # an API this test does not know: skip the simulator part
        print('     (popstatgensim simulator unavailable: %s)' % type(e).__name__)
        return
    n = ped.n
    g = graph_of(ped.mother, ped.father, ped.sex)
    a, b = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    ref = ped.kinship(a.ravel(), b.ravel()).reshape(n, n)
    assert (ped.inbreeding(np.arange(n)) > 0).any()
    assert np.allclose(g.kinship_matrix(), ref, atol=1e-14, rtol=0)
    assert np.allclose(g.inbreeding, ped.inbreeding(np.arange(n)), atol=1e-14, rtol=0)


def test_a_inverse():
    for seed in range(4):
        mo, fa, gen, sex = random_pedigree(20 + seed)
        g = graph_of(mo, fa, sex)
        Q = g.a_inverse()
        A = 2 * g.kinship_matrix()
        n = mo.size
        assert np.abs(Q @ A - np.eye(n)).max() < 1e-10, seed
        assert np.abs(Q - Q.T).max() < 1e-14
        assert np.allclose(Q.toarray(), np.linalg.inv(A), atol=1e-8)
        # sparse: entries only between a node, its parents and the parents' mates
        allowed = set()
        for i in range(n):
            fam = [i] + [p for p in (mo[i], fa[i]) if p >= 0]
            allowed.update((x, y) for x in fam for y in fam)
        r, c = Q.nonzero()
        assert set(zip(r.tolist(), c.tolist())) <= allowed
        assert np.allclose(fi.a_inverse(mo, fa).toarray(), Q.toarray())


def test_depth_and_cycles():
    mo, fa, gen, sex = random_pedigree(3)
    g = graph_of(mo, fa, sex)
    known = mo >= 0
    assert np.all(g.depth[known] > g.depth[mo[known]])
    assert np.all(g.depth[fa >= 0] > g.depth[fa[fa >= 0]])
    assert np.all(np.diff(g.depth[g.order]) >= 0)
    # a cycle: 0 -> 1 -> 2 -> 0
    assert raises(ValueError, fi.FamilyGraph.from_pedigree, [2, 0, 1], [-1, -1, -1], [0, 1, 2])
    assert raises(ValueError, fi.FamilyGraph.from_pedigree, [0], [-1], [0])      # own parent
    assert raises(ValueError, fi.FamilyGraph.from_pedigree, [-1, 0], [-1, 0], [0, 1])


# ---- sex -------------------------------------------------------------------------------------

def test_sex():
    mo, fa = np.array([-1, -1, 0]), np.array([-1, -1, 1])
    assert raises(ValueError, fi.FamilyGraph.from_pedigree, mo, fa, [0, 1, 2],
                  sex=np.array([2, 1, 1]))                       # int64 file codes refused
    assert raises(ValueError, fi.FamilyGraph.from_pedigree, mo, fa, [0, 1, 2],
                  sex=np.array([2, 1, 1], dtype=np.int8))        # a PLINK 2 code refused
    assert raises(ValueError, fi.FamilyGraph.from_pedigree, mo, fa, [0, 1, 2],
                  sex=np.array([1, 1, 0], dtype=np.int8))        # a male mother
    g = fi.FamilyGraph.from_pedigree(mo, fa, [0, 1, 2])
    assert g.sex.dtype == np.int8 and g.sex.tolist() == [0, 1, -1]
    assert fi.sex_from_plink([1, 2, 0]).tolist() == [1, 0, -1]
    assert fi.sex_from_ukb([1, 0, np.nan]).tolist() == [1, 0, -1]
    assert raises(ValueError, fi.FamilyGraph.from_pedigree, [-1, 0], [-1, 0], [0, 1])


# ---- MZ twins (review M2) ---------------------------------------------------------------

def twin_pedigree():
    """Grandparents 0, 1; twins 2, 3 (genotyped, rows 2 and 3) children of 0 and 1; mates
    4 (of twin 2) and 5 (of twin 3); child 6 of (4, 2) and child 7 of (5, 3); a sib 8 of
    the twins.  The twins are male here, so 2 and 3 are fathers."""
    mother = np.array([-1, -1, 0, 0, -1, -1, 4, 5, 0])
    father = np.array([-1, -1, 1, 1, -1, -1, 2, 3, 1])
    row = np.array([-1, -1, 2, 3, 4, 5, 6, 7, 8])
    return mother, father, row


def test_mz_pair_collapses():
    mother, father, row = twin_pedigree()
    g = fi.FamilyGraph.from_pedigree(mother, father, row, mz=[[2, 3]])
    assert g.n_nodes == 8 and g.n_collapsed == 1
    tw = g.row_node[2]
    assert tw == 2 and g.row_node[3] == 2
    assert g.rows_of(tw).tolist() == [2, 3] and g.row[tw] == 2
    # children of either twin now point at the one node; they are half sibs genetically
    c6, c7 = g.row_node[6], g.row_node[7]
    assert g.father[c6] == tw and g.father[c7] == tw
    assert np.isclose(g.kinship(c6, c7), 1 / 8)
    # the twin node is one person: kinship 1/4 with its sib, not 1/4 + an extra twin
    assert np.isclose(g.kinship(tw, g.row_node[8]), 1 / 4)
    # equals the same pedigree with one twin removed (its child reattached to the other)
    mo2 = np.array([-1, -1, 0, -1, -1, 3, 4, 0])
    fa2 = np.array([-1, -1, 1, -1, -1, 2, 2, 1])
    ref = fi.FamilyGraph.from_pedigree(mo2, fa2, [-1, -1, 2, 4, 5, 6, 7, 8])
    assert np.allclose(g.kinship_matrix(), ref.kinship_matrix())
    assert np.allclose(g.a_inverse().toarray(), ref.a_inverse().toarray())
    # twin_of gives the same graph
    t = np.full(9, -1)
    t[3] = 2
    g2 = fi.FamilyGraph.from_pedigree(mother, father, row, twin_of=t)
    assert np.array_equal(g2.mother, g.mother) and np.array_equal(g2.member_rows, g.member_rows)
    # without the collapse the twins would be full sibs (kinship 1/4, not 1/2)
    g0 = fi.FamilyGraph.from_pedigree(mother, father, row)
    assert np.isclose(g0.kinship(2, 3), 1 / 4)


def test_mz_errors_and_triplets():
    mother, father, row = twin_pedigree()
    assert raises(ValueError, fi.FamilyGraph.from_pedigree, mother, father, row,
                  mz=[[2, 4]])                                      # different parents
    sex = np.array([0, 1, 1, 0, 0, 0, 1, 1, 0], dtype=np.int8)
    assert raises(ValueError, fi.FamilyGraph.from_pedigree, mother, father, row, sex=sex,
                  mz=[[2, 3]])                                      # different sexes
    assert raises(ValueError, fi.FamilyGraph.from_pedigree, mother, father, row, mz=[[2, 2]])
    # triplets through twin_of chains: 2-3 and 3-8
    t = np.full(9, -1)
    t[2], t[8] = 3, 3
    g = fi.FamilyGraph.from_pedigree(mother, father, row, twin_of=t)
    assert g.n_nodes == 7 and g.rows_of(g.row_node[8]).tolist() == [2, 3, 8]


def test_mz_in_from_parents():
    # rows 0, 1 MZ twins with no family label and no genotyped parents; row 2 a singleton
    g = fi.FamilyGraph.from_parents([-1, -1, -1], [-1, -1, -1], twin_of=[1, -1, -1])
    assert g.n_nodes == 2 + 4                       # twin node, singleton, 2 x 2 latent parents
    assert g.row_node.tolist() == [0, 0, 1]
    pp = g.parents_of([0, 1, 2])
    assert pp.mother[0] == pp.mother[1] and pp.couple[0] == pp.couple[1]
    assert raises(ValueError, fi.FamilyGraph.from_parents, [-1, -1], [-1, -1], family=[0, 1],
                  twin_of=[1, -1])                  # twins in different families


# ---- from_parents and from_table ---------------------------------------------------------

def skeleton():
    """Rows: 0 mother and 1 father of trio child 2; 3, 4 sibs (family 7) with genotyped
    mother 0 given only for row 3; 5 child with genotyped father 1 only (no family); 6
    singleton; 7, 8 full sibs by family 9 with no genotyped parents."""
    mrow = np.array([-1, -1, 0, 0, -1, -1, -1, -1, -1])
    frow = np.array([-1, -1, 1, -1, -1, 1, -1, -1, -1])
    family = np.array([-1, -1, -1, 7, 7, -1, -1, 9, 9])
    return mrow, frow, family


def test_from_parents():
    mrow, frow, family = skeleton()
    labels = np.array(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i'])
    g = fi.FamilyGraph.from_parents(mrow, frow, family, labels=labels,
                                    probands=np.array([2, 3, 4, 5, 6, 7, 8]))
    n = 9
    # latent parents: family 7 needs a father; row 5 a mother; row 6 both; family 9 both
    assert g.n_nodes == n + 1 + 1 + 2 + 2
    assert np.array_equal(g.row[:n], np.arange(n)) and (g.row[n:] == -1).all()
    assert g.labels[n:].tolist() == ['~d.F', '~f.M', '~g.M', '~g.F', '~h.M', '~h.F']
    assert g.sex[n:].tolist() == [1, 0, 0, 1, 0, 1]
    assert g.sex[0] == 0 and g.sex[1] == 1           # inferred from use as parents
    pp = g.parents_of(np.arange(n))
    # trio child: both observed
    assert pp.status[2].tolist() == [0, 0] and pp.mother_row[2] == 0 and pp.father_row[2] == 1
    # family 7: genotyped mother shared by both sibs, one latent father
    assert pp.mother_row[3] == 0 and pp.mother_row[4] == 0
    assert pp.status[4].tolist() == [0, 1] and pp.father[3] == pp.father[4] == n
    assert pp.couple[3] == pp.couple[4]
    assert pp.status[5].tolist() == [1, 0]
    assert pp.status[6].tolist() == [1, 1] and pp.couple[6] != pp.couple[8]
    assert pp.couple[7] == pp.couple[8]
    # rows 0 and 1 are not probands: no latent parents
    assert pp.status[0].tolist() == [-1, -1] and pp.couple[0] == -1
    c = g.couples()
    assert c.n == 5
    key = c.mother * g.n_nodes + c.father
    assert np.all(np.diff(key) > 0)
    for k in range(c.n):
        ch = c.children_of(k)
        assert np.all(np.diff(ch) > 0)
        assert (g.mother[ch] == c.mother[k]).all() and (g.father[ch] == c.father[k]).all()
    # a family whose rows name different genotyped mothers is refused
    assert raises(ValueError, fi.FamilyGraph.from_parents, [-1, -1, 0, 1], [-1] * 4,
                  [-1, -1, 3, 3])
    # all rows are probands by default: rows 0 and 1 then get latent parents too
    assert fi.FamilyGraph.from_parents(mrow, frow, family).n_nodes == g.n_nodes + 4


def test_from_table():
    import pandas as pd
    fam = pd.DataFrame({'FID': ['f1'] * 4, 'IID': ['kid1', 'kid2', 'mum', 'other']})
    table = pd.DataFrame({
        'FID': ['f1', 'f1', 'f1', 'f2'],
        'IID': ['kid1', 'kid2', 'mum', '~x.M'],
        'FATHER_ID': ['~dad', '~dad', '0', '0'],
        'MOTHER_ID': ['mum', 'mum', 'gran', '0'],
        'SEX': [1, 2, 2, 0]})
    g = fi.FamilyGraph.from_table(table, fam)
    # nodes: the four table rows, then the absent parents sorted by id: 'gran', '~dad'
    assert g.labels.tolist() == ['kid1', 'kid2', 'mum', '~x.M', 'gran', '~dad']
    assert g.row.tolist() == [0, 1, 2, -1, -1, -1]
    assert g.n_rows == 4 and g.row_node.tolist() == [0, 1, 2, -1]
    assert g.mother.tolist() == [2, 2, 4, -1, -1, -1]
    assert g.father.tolist() == [5, 5, -1, -1, -1, -1]
    assert g.sex.tolist() == [1, 0, 0, -1, 0, 1]
    pp = g.parents_of([0, 1])
    assert pp.status.tolist() == [[0, 1], [0, 1]] and pp.couple[0] == pp.couple[1]
    # .fam column names, a list of IIDs for fam, and UKB sex coding
    t2 = table.rename(columns={'FATHER_ID': 'PID', 'MOTHER_ID': 'MID'}).assign(SEX=[1, 0, 0, 1])
    g2 = fi.FamilyGraph.from_table(t2, list(fam['IID']), sex_coding='ukb')
    assert np.array_equal(g2.mother, g.mother) and g2.sex.tolist() == [1, 0, 0, 1, 0, 1]
    assert raises(ValueError, fi.FamilyGraph.from_table, table, fam, sex_coding='raw')
    # MZ groups by id
    t3 = table.copy()
    t3.loc[1, 'SEX'] = 1
    g3 = fi.FamilyGraph.from_table(t3, fam, mz=[['kid1', 'kid2']])
    assert g3.n_nodes == 5 and g3.rows_of(0).tolist() == [0, 1]
    assert raises(ValueError, fi.FamilyGraph.from_table, t3, fam, mz=[['kid1', 'nobody']])


# ---- components and relatives -----------------------------------------------------------

def test_components_and_relatives():
    mo, fa, gen, sex = random_pedigree(5, n_gen=4, per_gen=25, p_unknown=0.3)
    # add two isolated founders at the end
    mo = np.concatenate([mo, [-1, -1]])
    fa = np.concatenate([fa, [-1, -1]])
    g = graph_of(mo, fa)
    comp = g.components()
    first = np.array([comp.nodes_of(c).min() for c in range(comp.n)])
    assert np.all(np.diff(first) > 0)
    for c in range(comp.n):
        nodes = comp.nodes_of(c)
        assert np.all(np.diff(nodes) > 0) and (comp.label[nodes] == c).all()
    # parents are in their children's component
    k = mo >= 0
    assert np.array_equal(comp.label[mo[k]], comp.label[k])
    assert comp.sizes.sum() == g.n_nodes and comp.sizes[-1] == 1
    # relatives within degree K equal a brute-force scan of the kinship matrix
    phi = g.kinship_matrix()
    deg = fi.degree_of_kinship(phi)
    genotyped = np.ones(g.n_nodes, dtype=bool)
    for K in (1, 2, 3):
        rel = g.relatives(np.arange(g.n_nodes), K)
        for i in range(g.n_nodes):
            nodes, kin, dg = rel.of(i)
            want = np.flatnonzero((deg[i] >= 1) & (deg[i] <= K) & genotyped & (np.arange(g.n_nodes) != i))
            assert np.array_equal(nodes, want), (K, i)
            assert np.allclose(kin, phi[i, want]) and np.array_equal(dg, deg[i, want])
    rel0 = g.relatives([3], 2, min_degree=0)
    assert 3 in rel0.of(0)[0].tolist()


def test_relatives_genotyped_only():
    mother, father, row = twin_pedigree()
    g = fi.FamilyGraph.from_pedigree(mother, father, row, mz=[[2, 3]])
    rel = g.relatives([g.row_node[6]], 2, genotyped_only=True)
    nodes = rel.of(0)[0]
    assert g.genotyped[nodes].all() and 0 not in nodes.tolist()
    rel_all = g.relatives([g.row_node[6]], 2)
    assert 0 in rel_all.of(0)[0].tolist()             # a latent grandparent, degree 2


# ---- determinism -------------------------------------------------------------------------

_DIGEST = r'''
import hashlib, sys
import numpy as np
sys.path.insert(0, %(root)r)
sys.path.insert(0, %(tests)r)
import test_fam_impute_structures as t
print(t.digest())
'''


def digest():
    """sha1 of every order-bearing output on fixed inputs."""
    h = hashlib.sha1()
    mrow, frow, family = skeleton()
    g = fi.FamilyGraph.from_parents(mrow, frow, family, twin_of=[-1, -1, -1, -1, -1, -1, -1, 8, -1])
    mo, fa, gen, sex = random_pedigree(7)
    g2 = graph_of(mo, fa, sex)
    for gr in (g, g2):
        c = gr.couples()
        comp = gr.components()
        rel = gr.relatives(np.arange(gr.n_nodes), 3)
        for a in (gr.mother, gr.father, gr.row, gr.sex, gr.member_rows, gr.order, c.mother,
                  c.father, c.indptr, c.children, comp.label, comp.nodes, rel.indptr,
                  rel.nodes, rel.kinship, gr.inbreeding, gr.a_inverse().data,
                  gr.a_inverse().indices):
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def test_orders_deterministic_across_processes():
    here = digest()
    assert digest() == here
    code = _DIGEST % {'root': ROOT, 'tests': os.path.dirname(os.path.abspath(__file__))}
    for seed in ('0', '12345'):
        env = dict(os.environ, PYTHONHASHSEED=seed, OMP_NUM_THREADS='1')
        out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True,
                             text=True, check=True).stdout.strip().splitlines()[-1]
        assert out == here, seed


# ---- result records ------------------------------------------------------------------------

def make_result(**kw):
    rng = np.random.default_rng(0)
    vals = (rng.random((3, 4)) * 4).astype(np.float32)
    vals[2] = np.nan
    args = dict(method='lin_FS[blup]', individuals=np.array([2, 3, 5, 6]), sites=np.arange(4),
                target=np.array([0, 0, 1, 2]), target_par_sum=vals,
                parent_status=np.array([[1, 1], [1, 1], [0, 1], [-1, -1]]),
                mother_row=np.array([-1, -1, 0, -1]), father_row=np.array([-1, -1, -1, -1]),
                source=np.array(['lin_FS', 'lin_FS', 'lin_FS', '']),
                theta=np.array([0.6, 0.7, np.nan]), theta_perp=np.array([0.2, 0.4, np.nan]),
                tau2=np.array([0.1, 0.075, np.nan]), n_rows=8,
                options={'weights': 'blup', 'mean_model': {'kind': 'pop'}, 'kinship': 'expected'})
    args.update(kw)
    return fi.FamImputeResult(**args)


def test_fam_impute_result():
    r = make_result()
    assert r.n == 4 and r.m == 4 and r.n_targets == 3
    assert np.array_equal(r.par_sum[1], r.target_par_sum[0], equal_nan=True)
    assert r.par_sum is r.par_sum                  # materialized once
    assert r.mother is None and r.g_par().dtype == np.float64
    f = r.frame(fam={'FID': np.array(['F%d' % i for i in range(8)]),
                     'IID': np.array(['I%d' % i for i in range(8)])})
    assert f['IID'].tolist() == ['I2', 'I3', 'I5', 'I6']
    assert f['theta'].tolist()[:3] == [0.6, 0.6, 0.7] and f['oriented'].all()
    t = {e.name: e.estimate for e in r.table()}
    assert np.isclose(t['coverage'], 0.75) and np.isclose(t['coverage[lin_FS]'], 0.75)
    assert np.isclose(t['theta'], 0.65)
    d = r.to_dict()
    json.dumps(d)
    assert d['method'] == 'lin_FS[blup]' and d['options.weights'] == 'blup'
    assert 'target_par_sum' not in d and 'individuals' not in d
    a = r.rdr_args(dense=True)
    assert a['parental_sum'].shape == (8, 4) and np.isnan(a['parental_sum'][0]).all()
    assert np.array_equal(a['parental_sum'][5], r.target_par_sum[1])
    assert a['rows'].tolist() == [2, 3, 5]
    # validation
    assert raises(ValueError, make_result, individuals=np.array([3, 2, 5, 6]))
    assert raises(ValueError, make_result, target=np.array([0, 0, 1, 3]))
    assert raises(ValueError, make_result, theta=np.array([0.5]))
    assert raises(ValueError, make_result, target_mother=np.zeros((2, 4), np.float32))
    pp = make_result(target_mother=np.zeros((3, 4), np.float32),
                     target_father=np.ones((3, 4), np.float32))
    assert pp.father.shape == (4, 4) and (pp.father == 1).all()


def test_node_impute_result():
    r = fi.NodeImputeResult(method='glaive', nodes=np.array([0, 4]), sites=np.arange(3),
                            dosage=np.ones((2, 3), np.float32), tau2=np.array([0.5, 0.25]),
                            theta=np.array([0.5, 0.75]), rows=np.array([-1, 7]))
    assert r.n == 2 and r.m == 3
    assert np.isclose(r.get('theta').estimate, 0.625)
    json.dumps(r.to_dict())
    assert r.frame(labels=np.array(list('abcde')))['label'].tolist() == ['a', 'e']
    assert raises(ValueError, fi.NodeImputeResult, method='x', nodes=[0], sites=[0, 1],
                  dosage=np.ones((1, 3)), tau2=[0.1], theta=[0.2])


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
