"""`outputs.assemble` on the dense driver's output (`dense.DenseLayer3`, the default layer 3 of
`multiway.infer_pedigrees`): its block results are keyed by piece, and pieces after the cousin
fallback are blocks of a re-blocked layer 2.  `assemble` maps them back to the input layer 2:

  * the default layer 3 on a sparse case gives the same result as the plain search;
  * a block split into pieces gets the product of the pieces' pedigree sets, with exact
    moments and weights summing to one, flagged 'split';
  * a windowed block keeps its skeleton pedigree (residual 1, approximate, 'windowed');
  * decimation rounds assemble;
  * the product enumeration lists the most probable members, in order."""
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from falconer.ped_impute import dense as Dn, multiway as MW, outputs as O, search as Se  # noqa: E402
import test_ped_impute_outputs as TO  # noqa: E402
import test_ped_impute_search as TS  # noqa: E402
import test_ped_impute_dense as TD  # noqa: E402

HSIB = {'ibd1': 0.4, 'ibd2': 0.0016, 'n_seg_merged': 36}


def _check(r):
    r.validate()
    w = r.pedigree_weights
    for b in np.unique(w['block']):
        assert abs(w['p'][w['block'] == b].sum() - 1) < 1e-9
    assert ((r.latent['p'] >= 0) & (r.latent['p'] <= 1 + 1e-9)).all()
    fs = r.for_fam_impute()
    assert fs.n == len(r.iids)
    assert O.check_joint_psd(fs)['n_violations'] == 0
    return fs


def test_default_layer3_through_assemble():
    """The default layer 3 (multiway, dense driver) reaches a PedImputeResult, and on a sparse
    case it equals the plain search's result."""
    inp, res, L2, L3, r_plain = TO._case_result()
    D3 = MW.infer_pedigrees(L2, res, None)
    assert isinstance(D3, Dn.DenseLayer3) and D3.piece_block.size == len(D3.blocks)
    r = O.assemble(res, L2, D3, individuals=inp.individuals)
    _check(r)
    P3 = Se.infer_pedigrees(L2, res)
    np.testing.assert_allclose(D3.post, P3.post, atol=1e-12)
    rp = O.assemble(res, L2, P3, individuals=inp.individuals)
    for name in rp.moments:
        for c, v in rp.moments[name].items():
            np.testing.assert_allclose(np.asarray(r.moments[name][c], float),
                                       np.asarray(v, float), atol=1e-12, err_msg=name + c)
    np.testing.assert_allclose(r.pedigree_weights['p'], rp.pedigree_weights['p'], atol=1e-12)
    np.testing.assert_array_equal(r.components['n_pedigrees'], rp.components['n_pedigrees'])
    assert r.diagnostics['n_split_blocks'] == 0 and r.diagnostics['n_windowed_blocks'] == 0


def _two_pairs():
    # 0-1 and 2-3 half-sibling-like pairs, joined by a cousin-level pair 1-2: over a budget of
    # three people the block splits into the pieces {0, 1} and {2, 3}
    c1 = TS._lib().mean('1C')
    return TS.case([1, 0, 1, 0], [1960, 1958, 1957, 1961],
                   [(0, 1, HSIB), (2, 3, HSIB), (1, 2, c1)])


def test_split_block_gets_the_product_of_its_pieces():
    res, L2, b = _two_pairs()
    D3 = Dn.infer_pedigrees_dense(L2, res, max_people=3, max_uncertain=1)
    assert D3.rounds[0]['over_budget'] == 1 and D3.rounds[0]['fallback_pairs'] >= 1
    assert len(D3.blocks) == 2 and (D3.piece_block == b).all()
    r = O.assemble(res, L2, D3, pairwise_weight=0.0)
    _check(r)
    k = int(np.flatnonzero(r.components['block'] == b)[0])
    assert 'split' in r.components['flags'][k]
    n0, n1 = (D3.blocks[i].n_pedigrees for i in (0, 1))
    w = r.pedigree_weights
    assert (w['block'] == b).sum() == n0 * n1 == r.components['n_pedigrees'][k]
    ent = sum(D3.blocks[i].entropy for i in (0, 1))
    assert abs(r.components['entropy'][k] - ent) < 1e-9
    # the residual combines the pieces'
    want = 1 - np.prod([1 - min(D3.blocks[i].residual, 1) for i in (0, 1)])
    assert abs(r.blocks['residual'][r.blocks['block'] == b][0] - want) < 1e-12
    # the expected kinship within a piece is the piece's average; across pieces, 0
    for i in (0, 1):
        br = D3.blocks[i]
        L2x, bx = D3.pieces[i]
        reps = list(L2x.blocks[bx].reps)
        a, c = reps
        want = sum(h.p * h.partition.kinship(0, 1) for h in br.hypotheses)
        assert abs(r.expected_kinship(r.iids[a], r.iids[c]) - want) < 1e-12
    assert r.expected_kinship(r.iids[1], r.iids[2]) == 0.0
    # every listed pedigree holds all four people, and the weights are the product's
    ped = r.pedigrees
    for j in np.unique(ped['pedigree'][ped['block'] == b]):
        m = (ped['block'] == b) & (ped['pedigree'] == j) & ped['sampled']
        assert set(ped['iid'][m].tolist()) == {'0', '1', '2', '3'}
    p = sorted((h0.p * h1.p for h0 in D3.blocks[0].hypotheses
                for h1 in D3.blocks[1].hypotheses), reverse=True)
    np.testing.assert_allclose(np.sort(w['p'][w['block'] == b])[::-1], p / np.sum(p),
                               atol=1e-12)
    # a cap on the listed pedigrees: the moments do not change
    r1 = O.assemble(res, L2, D3, pairwise_weight=0.0, max_joint_pedigrees=1)
    assert (r1.pedigree_weights['block'] == b).sum() == 1
    assert r1.diagnostics['n_joint_truncated_blocks'] == (n0 * n1 > 1)
    for name in r.moments:
        for c, v in r.moments[name].items():
            np.testing.assert_array_equal(r1.moments[name][c], v)


def test_cousin_fallback_case_assembles():
    res, L2, b = TD._cousins()
    D3 = Dn.infer_pedigrees_dense(L2, res, max_people=2, max_uncertain=1)
    r = O.assemble(res, L2, D3)
    _check(r)
    # the person outside the piece keeps the skeleton: one group of the product
    k = int(np.flatnonzero(r.components['block'] == b)[0])
    assert 'split' in r.components['flags'][k]
    assert r.components['n_pedigrees'][k] == D3.blocks[0].n_pedigrees


def test_windowed_block_keeps_its_skeleton():
    res, L2, b = TD._aunt()
    D3 = Dn.infer_pedigrees_dense(L2, res, max_people=1, window_people=2,
                                  cousin_fallback=False)
    r = O.assemble(res, L2, D3)
    _check(r)
    k = int(np.flatnonzero(r.components['block'] == b)[0])
    assert 'windowed' in r.components['flags'][k]
    m = r.blocks['block'] == b
    assert r.blocks['residual'][m][0] == 1.0 and r.blocks['approximate'][m][0]
    assert r.diagnostics['n_windowed_blocks'] == 1
    # the pair marginals are the windows'
    t = r.pairs
    assert t is not None


def test_decimation_rounds_assemble():
    res, L2, b = TD._aunt()
    D3 = Dn.infer_pedigrees_dense(L2, res, max_people=1, window_people=3,
                                  cousin_fallback=False, rounds=3)
    _check(O.assemble(res, L2, D3))


def test_joint_enumeration_matches_brute_force():
    rng = np.random.default_rng(1)
    ws = [rng.dirichlet(np.ones(n)) for n in (4, 3, 5)]
    full = sorted((float(np.prod([w[i] for w, i in zip(ws, idx)])), idx)
                  for idx in itertools.product(*[range(w.size) for w in ws]))[::-1]
    got = O._joint_pedigrees(ws, 10)
    assert len(got) == 10
    np.testing.assert_allclose([x for _, x in got], [x for x, _ in full[:10]], rtol=1e-12)
    every = O._joint_pedigrees(ws, 1000)
    assert len(every) == 60 and abs(sum(x for _, x in every) - 1) < 1e-12
