#!/usr/bin/env python3
"""falconer.ped_impute automatic switch-error rate (multiway.resolve_switch_rate, and
multiway.infer_pedigrees using it; task C3b): the rate is estimated from the cohort's
parent-offspring pairs, a user's value wins, and without enough pairs the single-relative
phase terms are turned off with a warning.  The check on simulated cohorts is
`ped_impute/sim/check_switch_rate.py`.

    python3 tests/api/test_ped_impute_switchrate.py        (or: pytest tests/api)
"""
import os
import sys
import warnings
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer.ped_impute import multiway as MW, segments as G  # noqa: E402

try:
    from test_ped_impute_multiway import _two_relatives  # noqa: E402
except ImportError:                                           # pytest, rootdir import
    from tests.api.test_ped_impute_multiway import _two_relatives  # noqa: E402

L = 200.0
CHROM_CM = {str(c): L for c in range(1, 9)}


def _cohort(n, rate, phased=True, seed=2, params=None):
    """(res stand-in, Multiway) of n parent-offspring pairs (whole chromosomes shared on one
    haplotype of the child) with switch errors at `rate`, plus 5 unrelated half-genome pairs."""
    tab = {k: [] for k in ('id1', 'id2', 'hap1', 'hap2', 'chrom', 'start_cm', 'end_cm')}
    ids1, ids2, ibd1, ibd2 = [], [], [], []
    for k in range(n):
        ids1.append('c%02d' % k), ids2.append('p%02d' % k), ibd1.append(0.998), ibd2.append(0.0)
        for c in CHROM_CM:
            for key, v in (('id1', 'c%02d' % k), ('id2', 'p%02d' % k), ('hap1', 0), ('hap2', 1),
                           ('chrom', c), ('start_cm', 0.0), ('end_cm', L)):
                tab[key].append(v)
    for k in range(5):                                      # a sibling pair: not used
        ids1.append('s%02d' % k), ids2.append('t%02d' % k), ibd1.append(0.5), ibd2.append(0.25)
        for key, v in (('id1', 's%02d' % k), ('id2', 't%02d' % k), ('hap1', 0), ('hap2', 0),
                       ('chrom', '1'), ('start_cm', 0.0), ('end_cm', L)):
            tab[key].append(v)
    tab = {k: np.array(v) for k, v in tab.items()}
    if rate > 0:
        tab = G.randomize_phase(tab, seed=seed, switch_per_cm=rate, chrom_cm=CHROM_CM, min_cm=0.0)
    if not phased:
        tab['hap1'] = np.full(len(tab['hap1']), -1)
        tab['hap2'] = np.full(len(tab['hap2']), -1)
    res = SimpleNamespace(codes=['u1v0a1', 'u0v1a1'], post=np.zeros((len(ids1), 2)),
                          data=SimpleNamespace(id1=np.array(ids1), id2=np.array(ids2),
                                               stats={'ibd1': np.array(ibd1),
                                                      'ibd2': np.array(ibd2)}))
    ids = np.unique(np.r_[tab['id1'], tab['id2']])
    mw = MW.Multiway(G.SegmentIndex(tab), ids, params or MW.MultiwayParams(),
                     library=None, hap_library=object(), min_cm=3.0)
    return res, mw


def test_parent_offspring_pairs_from_statistics_or_layer1():
    res, _ = _cohort(12, 0.0)
    po = MW.parent_offspring_pairs(res)
    assert len(po) == 12 and all(a.startswith('c') for a, b in po)
    res.data.stats = {}                                     # no statistics: layer-1 posterior
    res.post[:4, 0] = 0.95
    res.post[4:6, 1] = 0.5
    res.post[4:6, 0] = 0.45
    assert len(MW.parent_offspring_pairs(res)) == 6


@pytest.mark.parametrize('rate', [0.0, 0.003, 0.01])
def test_estimate_recovers_the_rate(rate):
    res, mw = _cohort(40, rate)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        mw2, info = MW.resolve_switch_rate(mw, res)
    assert info['source'] == 'estimated' and info['n_pairs'] == 40
    assert abs(info['switch_per_cm'] - rate) < 0.2 * rate + 0.0005
    assert mw2.params.switch_per_cm == info['switch_per_cm'] and 'hapseq' in mw2.params.terms
    assert mw.params.switch_per_cm == 0.0                   # the argument is not changed


def test_user_rate_is_used_and_nothing_is_estimated():
    res, mw = _cohort(40, 0.01)
    mw2, info = MW.resolve_switch_rate(mw, res, 0.004)
    assert info['source'] == 'user' and mw2.params.switch_per_cm == 0.004
    assert info['n_pairs'] == 0
    mw = _cohort(40, 0.01, params=MW.MultiwayParams(switch_per_cm=0.002))[1]
    mw2, info = MW.resolve_switch_rate(mw, res)
    assert info['source'] == 'params' and mw2 is mw
    mw2, info = MW.resolve_switch_rate(mw, res, 0.0)        # an explicit zero is the user's
    assert info['source'] == 'user' and mw2.params.switch_per_cm == 0.0


def test_too_few_pairs_turns_the_hap_term_off_with_a_warning():
    res, mw = _cohort(MW.MIN_PO_PAIRS - 1, 0.005)
    with pytest.warns(UserWarning, match='phase terms .hapseq. are turned off'):
        mw2, info = MW.resolve_switch_rate(mw, res)
    assert info['source'] == 'unavailable' and info['terms_off'] == ['hapseq']
    assert 'hapseq' not in mw2.params.terms and 'side' in mw2.params.terms
    assert 'hapseq' in mw.params.terms
    # both single-relative terms go off when both are asked for
    mwb = _cohort(MW.MIN_PO_PAIRS - 1, 0.005, params=MW.MultiwayParams(terms=MW.TERMS))[1]
    with pytest.warns(UserWarning):
        assert MW.resolve_switch_rate(mwb, res)[1]['terms_off'] == ['hap', 'hapseq']
    res0, mw0 = _cohort(0, 0.0)                              # no pairs at all
    with pytest.warns(UserWarning):
        assert MW.resolve_switch_rate(mw0, res0)[1]['n_pairs'] == 0
    with warnings.catch_warnings():                          # the user's value needs no pairs
        warnings.simplefilter('error')
        assert MW.resolve_switch_rate(mw0, res0, 0.005)[1]['source'] == 'user'


def test_unphased_segments_need_no_rate():
    res, mw = _cohort(40, 0.0, phased=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        mw2, info = MW.resolve_switch_rate(mw, res)
    assert info['source'] == 'unphased' and mw2 is mw


def test_infer_pedigrees_records_the_outcome():
    res, L2, b, mw = _two_relatives(0)                       # phased, no parent-offspring pairs
    with pytest.warns(UserWarning, match='turned off'):
        l3 = MW.infer_pedigrees(L2, res, mw, blocks=[b])
    sw = l3.params['switch_rate']
    assert sw['source'] == 'unavailable' and sw['terms_off'] == ['hapseq']
    assert 'hapseq' not in l3.params['multiway']['terms']
    l3 = MW.infer_pedigrees(L2, res, mw, blocks=[b], switch_per_cm=0.004)
    assert l3.params['switch_rate']['source'] == 'user'
    assert l3.params['multiway']['switch_per_cm'] == 0.004 and \
        'hapseq' in l3.params['multiway']['terms']
    assert MW.infer_pedigrees(L2, res, None, blocks=[b]).params['switch_rate'] is None


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
