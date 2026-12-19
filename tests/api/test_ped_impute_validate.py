#!/usr/bin/env python3
"""falconer.ped_impute validation metrics and plots (A6): metrics on posteriors with known
properties, and the standard figures on a small synthetic fit.  The harness that runs a
popstatgensim cohort end to end is `ped_impute/sim/check_pairs.py`.

    python3 tests/api/test_ped_impute_validate.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from falconer.ped_impute import pairs as Pa, types as T  # noqa: E402
from falconer.ped_impute.eval import plots as PL, validate as V  # noqa: E402


def test_metrics_calibrated_and_overconfident():
    rng = np.random.default_rng(0)
    n, K = 20000, 4
    P = rng.dirichlet(np.ones(K) * 0.5, size=n)
    Y = np.array([rng.choice(K, p=p) for p in P])           # drawn from P: calibrated
    m = V.metrics(P, Y, list('abcd'))
    assert m['ece_top1'] < 0.02 and m['ece_all'] < 0.01
    Q = P ** 3
    Q /= Q.sum(axis=1, keepdims=True)                        # sharpened: overconfident
    assert V.metrics(Q, Y, list('abcd'))['ece_top1'] > 0.08
    rc = V.reliability_by_class(P, Y, list('abcd'))
    assert set(rc) == set('abcd') and all(v['ece'] < 0.02 for v in rc.values())
    for v in rc.values():
        assert abs(v['expected'] - v['observed']) < 0.05 * v['expected']


def test_confusion_rows_and_columns():
    P = np.array([[0.9, 0.1, 0.0], [0.2, 0.8, 0.0], [0.1, 0.1, 0.8], [0.6, 0.3, 0.1]])
    Y = np.array([0, 1, 2, 1])
    c = V.confusion(P, Y, ['a', 'b', 'c'])
    hard, soft = np.array(c['hard']), np.array(c['soft'])
    assert hard.tolist() == [[1, 0, 0], [1, 1, 0], [0, 0, 1]]
    assert np.allclose(soft.sum(axis=1), np.bincount(Y, minlength=3))
    assert c['n_true'] == [1, 2, 1]


def test_plots_on_a_fit(tmp_path=None):
    import tempfile
    from test_ped_impute_pairs import _fitted
    res, truth, inp, lib = _fitted()
    d_max = 4
    # the synthetic truth is already a scored code; map it as the harness does
    tr = {'code': truth, 'degree': np.array([T.get_type(c).degree if c != 'UN' else 99
                                             for c in truth]),
          'kinship': np.zeros(truth.size)}
    ev = V.evaluate(res, tr, d_max)
    assert ev['degree']['ece_top1'] < 0.05
    assert V.metrics_table(ev) and V.degree_table(ev)
    tcl = V.scored_truth(tr, d_max)
    tdeg = np.array([('UN' if c in ('UN', 'CX') else str(T.get_type(c).degree)) for c in tcl])
    out = tempfile.mkdtemp() if tmp_path is None else str(tmp_path)
    made = PL.save_all(out, 't', ev=ev, res=res, truth_class=tcl, truth_deg=tdeg,
                       designs={'x': {'ages': {'learned': dict.fromkeys(
                           ['mother_mean', 'father_mean', 'parent_sd', 'sibling_sd'], 1.0),
                           'simulated': dict.fromkeys(
                           ['mother_mean', 'father_mean', 'parent_sd', 'sibling_sd'], 1.1),
                           'oracle': dict.fromkeys(
                           ['mother_mean', 'father_mean', 'parent_sd', 'sibling_sd'], 1.0)}}})
    for name in ('reliability', 'confusion', 'counts', 'splits', 'landscape', 'population',
                 'em', 'pairs', 'ages'):
        assert os.path.getsize(made[name]) > 5000, name


def test_segment_landscape():
    from falconer.ped_impute import library as L, schema as S
    lib = L.load('segments', min_cm=3)
    rng = np.random.default_rng(5)
    rows = []
    for c, n in (('u1v1a2', 30), ('u2v2a2', 60)):
        st, cov = lib.cov(c)
        mu = lib.mean(c)
        for r in rng.multivariate_normal([mu[k] for k in st], cov, size=n):
            d = dict(zip(st, r))
            d.setdefault('ibd2', 0.0)
            rows.append(d)
    for _ in range(200):
        k = max(1, rng.poisson(1.2))
        rows.append({'ibd1': (k * 3 + rng.gamma(k, 1.5)) / 3560, 'ibd2': 0.0,
                     'n_seg_merged': k})
    n = len(rows)
    iid = np.array(['q%05d' % q for q in range(2 * n)])
    ps = {'id1': iid[0::2], 'id2': iid[1::2], 'profile': np.full(n, 'seg')}
    for s in ('ibd1', 'ibd2', 'n_seg_merged'):
        ps[s] = np.array([max(r[s], 0.0) for r in rows])
    ps['n_seg_merged'] = np.rint(ps['n_seg_merged']).astype(np.int64)
    inp = S.PedInput(individuals={'iid': iid, 'sex': np.full(2 * n, 'unknown')},
                     pair_summary=ps,
                     profiles={'seg': S.EvidenceProfile(tool='simulated', mode='exact',
                                                        min_cm=3.0)}).validate()
    res = Pa.infer_pairs(inp)
    for f in (PL.fig_landscape(res), PL.fig_population(res), PL.fig_em(res.history)):
        f.canvas.draw()


def _two_layers(n=3000, seed=3):
    """Layer-1-like posteriors that know the degree but spread it over its types, and
    pedigree-like ones that also know the type, on true classes drawn from a few groups."""
    from falconer.ped_impute import library as L
    codes = Pa.type_space(L.load('segments', min_cm=3), 6)
    deg = T.degree_array(codes)
    rng = np.random.default_rng(seed)
    pool = ['u1v0a1', 'u0v1a1', 'u1v1a2', 'u1v1a1', 'u2v0a1', 'u1v2a2', 'u2v2a2', 'deg4', 'UN']
    Y = np.array([codes.index(rng.choice(pool)) for _ in range(n)])
    P1 = np.full((n, len(codes)), 1e-4)
    for q, y in enumerate(Y):
        same = deg == deg[y]
        P1[q, same] += 0.9 / same.sum()
    P1 /= P1.sum(axis=1, keepdims=True)
    P3 = P1.copy()
    P3[np.arange(n), Y] += 2.0
    P3 /= P3.sum(axis=1, keepdims=True)
    return codes, Y, P1, P3


def test_compare_layers_by_type():
    codes, Y, P1, P3 = _two_layers()
    c = V.compare_layers({'layer1': P1, 'layer3': P3}, Y, codes)
    assert c['n'] == Y.size
    bt = c['by_type']
    assert {'PO', 'FS', 'HS', 'GP', 'AV', '1C', 'deg4', 'UN', 'all'} <= set(bt)
    for g in ('PO', 'HS', 'GP', 'AV'):
        a, b = bt[g]['layer1'], bt[g]['layer3']
        assert b['log_type'] > a['log_type'] and b['log_within'] > a['log_within']
        assert abs(a['log_degree'] - b['log_degree']) < 0.2      # the degree was known
        assert b['top1_within'] == 1.0 and a['n_zero'] == b['n_zero'] == 0
    # log P(type) = log P(degree) + log P(type | degree), per pair hence on average
    for g, v in bt.items():
        for L in ('layer1', 'layer3'):
            x = v[L]
            assert abs(x['log_type'] - x['log_degree'] - x['log_within']) < 1e-9
    # a degree with one class (deg4) gains only through the degree
    assert abs(bt['deg4']['layer1']['log_within']) < 1e-9
    o = c['po_direction']
    assert abs(o['layer1']['mean_p_direction'] - 0.5) < 1e-9
    assert o['layer3']['right_direction'] == 1.0
    assert c['overall']['layer3']['log_score'] > c['overall']['layer1']['log_score']
    assert c['degree']['layer1']['n'] == Y.size


def test_group_probs_and_mix():
    codes, Y, P1, P3 = _two_layers(n=200)
    G, labels = V.group_probs(P1, codes)
    assert np.allclose(G.sum(axis=1), 1.0)
    assert labels[:3] == ['TW', 'PO', 'FS'] and 'UN' in labels
    po = [codes.index('u1v0a1'), codes.index('u0v1a1')]
    assert np.allclose(G[:, labels.index('PO')], P1[:, po].sum(axis=1))
    Z = np.zeros_like(P3)
    Z[np.arange(Z.shape[0]), P3.argmax(axis=1)] = 1.0          # a posterior with zeros
    M = V.mix(Z, P1, 1e-3)
    assert np.allclose(M.sum(axis=1), 1.0) and (M > 0).all()
    assert np.allclose(V.mix(Z, P1, 0.0), Z)
    W = V.within_degree(P3, P1, codes)
    deg = T.degree_array(codes)
    assert np.allclose(W.sum(axis=1), 1.0)
    for d in np.unique(deg):                 # the degree from P1, the split from P3
        k = deg == d
        assert np.allclose(W[:, k].sum(axis=1), P1[:, k].sum(axis=1))
        assert np.allclose(W[:, k] / W[:, k].sum(axis=1, keepdims=True),
                           P3[:, k] / P3[:, k].sum(axis=1, keepdims=True))


def test_layer_figures():
    import tempfile
    codes, Y, P1, P3 = _two_layers(n=1500)
    c = V.compare_layers({'layer1': P1, 'layer3': P3, 'layer3_floor': V.mix(P3, P1, 0.01)},
                         Y, codes)
    G1, gl = V.group_probs(P1, codes)
    G3, _ = V.group_probs(P3, codes)
    gy = np.array([gl.index(g) for g in V._group_of([codes[y] for y in Y], V.TYPE_GROUPS)])
    rel = {'layer1': V.reliability_by_class(G1, gy, gl),
           'layer3': V.reliability_by_class(G3, gy, gl),
           'pooled_layer1': V.metrics(G1, gy, gl), 'pooled_layer3': V.metrics(G3, gy, gl)}
    curves = {'s1': {'layer1': -0.5, 'layer3': {1.0: {'log_score': -0.3},
                                                2.0: {'log_score': -0.35}}}}
    gain = {'a/b/c': {g: (v['n'], v['layer1']['log_type'], v['layer3']['log_type'])
                      for g, v in c['by_type'].items() if g != 'all'}}
    out = tempfile.mkdtemp()
    made = PL.save_layers(out, 't', rel=rel, cmp=c, curves=curves, gain=gain)
    for name in ('reliability_layers', 'gain_by_type', 'temperature', 'gain'):
        assert os.path.getsize(made[name]) > 5000, name


def test_scored_truth_keeps_long_classes():
    # a complex pair scored by its kinship into a degree class, among short codes only
    t = {'code': np.array(['CX', 'UN']), 'degree': np.array([-1, -1]),
         'kinship': np.array([2.0 ** -5, 0.0])}
    assert V.scored_truth(t, 6).tolist() == ['deg4', 'UN']


if __name__ == '__main__':
    test_metrics_calibrated_and_overconfident()
    test_confusion_rows_and_columns()
    test_plots_on_a_fit()
    test_segment_landscape()
    test_compare_layers_by_type()
    test_group_probs_and_mix()
    test_layer_figures()
    test_scored_truth_keeps_long_classes()
    print('ok')
