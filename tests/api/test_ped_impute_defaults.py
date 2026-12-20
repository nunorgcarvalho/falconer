"""pedImpute's settled defaults (user decisions 2026-12-07): the dense driver runs layer 3 for
every cohort (`multiway.infer_pedigrees` driver 'dense'), the reported pair marginals are
blended (half layer 3, half layer 1; the pure ones kept), and R3 is the headline density
measure with its regime.  Cases are the hand-made ones of test_ped_impute_search.py,
test_ped_impute_multiway.py and test_ped_impute_outputs.py."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer.ped_impute import dense as Dn, density as D, multiway as MW  # noqa: E402
from falconer.ped_impute import outputs as O, search as Se  # noqa: E402
import test_ped_impute_dense as TD  # noqa: E402
import test_ped_impute_outputs as TO  # noqa: E402
from test_ped_impute_multiway import _two_relatives  # noqa: E402


# ---- the dense driver is the default layer 3 ------------------------------------------------

def test_default_layer3_runs_the_dense_driver():
    for res, L2, b in (TD._cousins(), TD._aunt()):
        L3 = MW.infer_pedigrees(L2, res, None)
        assert isinstance(L3, Dn.DenseLayer3)
        assert L3.params['driver'] == 'dense' and L3.params['mode'] == 'rescore'
        plain = MW.infer_pedigrees(L2, res, None, driver='plain')
        assert not isinstance(plain, Dn.DenseLayer3) and plain.params['driver'] == 'plain'
        # within budget the two drivers give the same answer
        np.testing.assert_allclose(L3.post, plain.post, atol=1e-12)
        assert L3.method_counts()['window'] == 0
    assert Se.DEFAULT_MAX_EXPAND == 5000
    assert Dn.DEFAULT_BLOCK_MAX_EXPAND == 5000
    assert Dn.DEFAULT_WINDOW_MAX_EXPAND == 1250
    assert Se.DEFAULT_MAX_WORK == 50000
    assert Dn.DEFAULT_BLOCK_MAX_WORK == 50000
    assert Dn.DEFAULT_WINDOW_MAX_WORK == 12500
    assert Dn.DEFAULT_BLOCK_TIME_LIMIT == 300.0
    assert Dn.DEFAULT_WINDOW_TIME_LIMIT == 300.0


def test_dense_driver_with_the_multiway_terms():
    res, L2, b, mw = _two_relatives(0)
    kw = dict(blocks=[b], switch_per_cm=0.004)
    L3 = MW.infer_pedigrees(L2, res, mw, **kw)
    plain = MW.infer_pedigrees(L2, res, mw, driver='plain', **kw)
    assert isinstance(L3, Dn.DenseLayer3) and L3.params['multiway'] is not None
    assert L3.params['dense']['max_people'] == Dn.DEFAULT_MAX_PEOPLE
    np.testing.assert_allclose(L3.post, plain.post, atol=1e-9)
    # over budget: windows run the same rescoring, and leave valid posteriors
    n = L2.blocks[b].reps.size
    W = MW.infer_pedigrees(L2, res, mw, dense_kw={'max_people': 1, 'cousin_fallback': False,
                                                  'window_people': n,
                                                  'window_time_limit': None}, **kw)
    unc = L2.blocks[b].uncertain
    assert (W.method[unc] == Dn.METHODS.index('window')).all()
    np.testing.assert_allclose(W.post.sum(axis=1), 1.0, atol=1e-9)
    # a window covering the whole block is the block's search
    np.testing.assert_allclose(W.post[unc], plain.post[unc], atol=1e-6)


def test_driver_arguments():
    res, L2, b = TD._aunt()
    with pytest.raises(ValueError):
        MW.infer_pedigrees(L2, res, None, driver='other')
    with pytest.raises(ValueError):
        MW.infer_pedigrees(L2, res, None, max_people=10)        # a plain-driver option
    L3 = MW.infer_pedigrees(L2, res, None, time_limit=7.0, max_expand=123,
                            dense_kw={'window_max_expand': 45, 'window_time_limit': 9.0})
    assert L3.params['dense']['block_time_limit'] == 7.0
    assert L3.params['dense']['window_time_limit'] == 9.0
    assert L3.params['dense']['block_max_expand'] == 123
    assert L3.params['dense']['window_max_expand'] == 45
    # blocks= restricts the dense driver too
    none = MW.infer_pedigrees(L2, res, None, blocks=[])
    assert none.method_counts()['layer1'] == res.post.shape[0]
    np.testing.assert_allclose(none.post, res.post)


# ---- the blended output is the reported answer ----------------------------------------------

def test_blend_posterior():
    P3 = np.array([[0.9, 0.1], [0.2, 0.8]])
    P1 = np.array([[0.5, 0.5], [0.6, 0.4]])
    assert Se.DEFAULT_PAIRWISE_WEIGHT == 0.5
    np.testing.assert_allclose(Se.blend_posterior(P3, P1), [[0.7, 0.3], [0.4, 0.6]])
    np.testing.assert_allclose(Se.blend_posterior(P3, P1, 0.0), P3)
    np.testing.assert_allclose(Se.blend_posterior(P3, P1, 1.0), P1)
    with pytest.raises(ValueError):
        Se.blend_posterior(P3, P1, 1.5)


def test_pairs_table_reports_the_blended_marginal():
    inp, res, L2, L3, r = TO._case_result()
    t = L3.pairs_table()
    np.testing.assert_allclose(t['p'], 0.5 * t['p_layer3'] + 0.5 * t['p_pairwise'], atol=1e-12)
    t0 = L3.pairs_table(pairwise_weight=0.0)
    np.testing.assert_allclose(t0['p'], t0['p_layer3'])
    np.testing.assert_allclose(L3.blended_post(), 0.5 * L3.post + 0.5 * res.post)
    # the layer-3 marginals differ from layer 1 somewhere, so the weight matters
    assert np.abs(t['p_layer3'] - t['p_pairwise']).max() > 1e-3
    # assemble reports the blended table and records the weight
    np.testing.assert_allclose(r.pairs['p'], t['p'])
    np.testing.assert_allclose(r.pairs['p_layer3'], t['p_layer3'])
    assert r.params['pairwise_weight'] == 0.5
    r0 = O.assemble(res, L2, L3, individuals=inp.individuals, pairwise_weight=0.0)
    np.testing.assert_allclose(r0.pairs['p'], r0.pairs['p_layer3'])
    assert r0.params['pairwise_weight'] == 0.0


def test_expected_kinship_follows_the_pairwise_weight():
    """kinship_expected is the same mixture as the pair marginals: phi = (1-eps) phi_layer3 +
    eps phi_pairwise; the pure values stay beside it; eps = 0 is the pedigree average alone and
    eps = 1 is layer 1 off the diagonal; the latent-couple tables are not blended; the joint
    matrix stays checkable."""
    from falconer.ped_impute import types as T
    inp, res, L2, L3, r = TO._case_result()
    k = r.moments['kinship_expected']
    np.testing.assert_allclose(k['phi'], 0.5 * k['phi_layer3'] + 0.5 * k['phi_pairwise'],
                               atol=1e-12)
    assert r.params['moment_pairwise_weight'] == 0.5
    assert 'kinship_expected' in r.params['moment_tables_blended']
    # layer 1's kinship of a listed pair is the posterior mean of the classes' kinships
    kc = np.nan_to_num(T.kinship_array(res.codes), nan=0.0)
    phi1 = res.post @ kc
    d = res.data
    want = {(min(a, b), max(a, b)): v for a, b, v in zip(d.row1.tolist(), d.row2.tolist(),
                                                         phi1.tolist()) if a != b}
    got = dict(zip(zip(k['row1'].tolist(), k['row2'].tolist()), k['phi_pairwise'].tolist()))
    for key, v in want.items():
        assert abs(got.get(key, 0.0) - v) < 1e-12 or abs(v) < 1e-6
    r0 = O.assemble(res, L2, L3, individuals=inp.individuals, pairwise_weight=0.0)
    k0 = r0.moments['kinship_expected']
    np.testing.assert_array_equal(k0['phi'], k0['phi_layer3'])
    np.testing.assert_allclose(k0['phi_layer3'][k0['row1'] == k0['row2']], 0.5)
    r1 = O.assemble(res, L2, L3, individuals=inp.individuals, pairwise_weight=1.0)
    k1 = r1.moments['kinship_expected']
    off = k1['row1'] != k1['row2']
    np.testing.assert_allclose(k1['phi'][off], k1['phi_pairwise'][off], atol=1e-12)
    # the pedigree-only tables do not move with the weight
    for name in ('couples', 'couple_relative', 'couple_couple', 'proband_couple'):
        for c, v in r.moments[name].items():
            np.testing.assert_array_equal(v, r0.moments[name][c])
    with pytest.raises(ValueError):
        O.assemble(res, L2, L3, individuals=inp.individuals, pairwise_weight=1.5)
    for rr in (r, r0, r1):
        assert O.check_joint_psd(rr.for_fam_impute())['n_violations'] == 0


# ---- R3 is the headline density measure -----------------------------------------------------

def test_regime():
    assert D.regime(0.44) == 'sparse' and D.regime(1.5) == 'intermediate'
    assert D.regime(4.6) == 'dense'
    assert D.regime(D.SPARSE_R3) == 'intermediate' and D.regime(D.DENSE_R3) == 'intermediate'


def test_r3_heads_the_outputs():
    inp, res, L2, L3, r = TO._case_result()
    h = r.diagnostics['density']
    assert list(h)[:2] == ['R3', 'regime'] and h['regime'] == D.regime(h['R3'])
    assert h['R3'] == pytest.approx(D.density(res, layer2=L2).R3)
    assert 'density' not in O.assemble(res, L2, L3, density=False).diagnostics
    # the dense driver carries it in its output and summary
    D3 = MW.infer_pedigrees(L2, res, None)
    assert D3.density['R3'] == pytest.approx(h['R3'])
    s = D3.summary()
    assert list(s)[:2] == ['R3', 'regime']


def test_density_of_layer1_with_the_distant_class():
    # layer-1 output with the distant class ('DS') scored: its pairs are not counted
    res, L2, b = TD._aunt()
    r = D.density(res, layer2=L2)
    assert r.n == L2.n and r.R3 > 0


def test_procs_determinism_under_max_expand():
    """With a fixed max_expand and a generous safety wall-clock limit, procs=1 and procs>1
    produce bit-identical Layer 3 search results and assembled output tables, including on
    blocks truncated by max_expand (which remain flagged approximate)."""
    import test_ped_impute_search as TS
    from falconer.ped_impute import pairs as Pa, skeleton as Sk

    # Build 4 independent blocks: 2 harder 5-person blocks (hit max_expand=6) and 2 small
    # blocks (finish exact under max_expand=6).
    sex = [0, 1, 1, 0, 0,  0, 1, 1, 0, 0,  1, 0, 1,  1, 0, 0, 1]
    by = [1945, 1953, 1986, 1994, 1973,
          1946, 1952, 1985, 1993, 1974,
          1960, 1958, 1957,
          1990, 1962, TS.NAN, TS.NAN]
    pairs = [
        # block A (5 people, hits max_expand=6)
        (0, 2, TS.FS_NOSEG), (0, 3, TS.SECOND), (1, 2, TS.FS_NOSEG), (1, 3, TS.FS_NOSEG),
        (2, 4, TS.SECOND),
        # block B (5 people, hits max_expand=6)
        (5, 7, TS.FS_NOSEG), (5, 8, TS.SECOND), (6, 7, TS.FS_NOSEG), (6, 8, TS.FS_NOSEG),
        (7, 9, TS.SECOND),
        # block C (3 people, exact)
        (10, 11, '1C'), (10, 12, '1C'),
        (11, 12, {'ibd1': 0.4, 'ibd2': 0.0016, 'n_seg_merged': 36}),
        # block D (4 people, exact)
        (13, 14, TS.PAR), (13, 15, TS.SECOND), (14, 15, TS.FS_NOSEG), (13, 16, TS.SECOND),
    ]
    inp = TS.make_input(sex, by, pairs, n_extra=20)
    res = Pa.infer_pairs(inp, learn=False)
    L2 = Sk.build(res, inp.individuals)

    dkw_base = {'block_time_limit': 300.0, 'window_time_limit': 300.0}
    L3_1 = MW.infer_pedigrees(L2, res, None, max_expand=6, dense_kw={**dkw_base, 'procs': 1})
    r_1 = O.assemble(res, L2, L3_1, individuals=inp.individuals)

    # Confirm both exact and max_expand-truncated blocks are exercised without hitting time cap
    n_hit_me = sum(1 for br in L3_1.blocks.values() if br.stats['hit_max_expand'])
    n_exact = sum(1 for br in L3_1.blocks.values() if not br.approximate)
    n_hit_tl = sum(1 for br in L3_1.blocks.values() if br.stats['hit_time_limit'])
    assert n_hit_me >= 2 and n_exact >= 1 and n_hit_tl == 0
    assert r_1.blocks['approximate'].sum() == n_hit_me

    for procs in (2, 4):
        L3_p = MW.infer_pedigrees(L2, res, None, max_expand=6,
                                  dense_kw={**dkw_base, 'procs': procs})
        r_p = O.assemble(res, L2, L3_p, individuals=inp.individuals)
        assert np.array_equal(L3_1.post, L3_p.post)
        assert np.array_equal(L3_1.blended_post(), L3_p.blended_post())
        assert np.array_equal(L3_1.searched, L3_p.searched)
        assert np.array_equal(L3_1.method, L3_p.method)
        assert set(L3_1.blocks) == set(L3_p.blocks)
        for bid in L3_1.blocks:
            b1, bp = L3_1.blocks[bid], L3_p.blocks[bid]
            assert b1.approximate == bp.approximate
            assert b1.residual == bp.residual
            for k in ('expanded', 'applied', 'generated', 'deduplicated', 'complete',
                      'kept', 'pruned_beam', 'hit_max_expand', 'hit_time_limit'):
                assert b1.stats[k] == bp.stats[k]
            assert len(b1.hypotheses) == len(bp.hypotheses)
            for h1, hp in zip(b1.hypotheses, bp.hypotheses):
                assert h1.log_score == hp.log_score
                assert h1.p == hp.p
                assert h1.types == hp.types
                assert h1.partition.canonical_key() == hp.partition.canonical_key()
        for tname in ('pairs', 'pedigree_weights', 'blocks', 'components'):
            t1, tp = getattr(r_1, tname), getattr(r_p, tname)
            for col in t1:
                a1, ap = np.asarray(t1[col]), np.asarray(tp[col])
                assert np.array_equal(a1, ap, equal_nan=(a1.dtype.kind == 'f'))
