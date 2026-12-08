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
    L3 = MW.infer_pedigrees(L2, res, None, time_limit=7.0)
    assert L3.params['dense']['block_time_limit'] == 7.0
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
