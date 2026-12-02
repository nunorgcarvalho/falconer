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

from falconer.ped_impute import pairs as Pa, plots as PL, types as T, validate as V  # noqa: E402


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


if __name__ == '__main__':
    test_metrics_calibrated_and_overconfident()
    test_confusion_rows_and_columns()
    test_plots_on_a_fit()
    print('ok')
