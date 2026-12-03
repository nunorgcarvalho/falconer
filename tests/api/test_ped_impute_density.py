"""Cohort-level density measures of pedImpute (falconer.ped_impute.density)."""
import numpy as np
import pytest

from falconer.ped_impute import density as D


def _table():
    # people 0..7 of a universe of 10: a nuclear family (0 parent of 1, 2; 1 and 2 full
    # siblings), a first cousin (3) of 1 and 2, a half sibling pair (4, 5), and a
    # fifth-degree pair (6, 7); 8 and 9 have no relative
    id1 = np.array([0, 0, 1, 1, 2, 4, 6])
    id2 = np.array([1, 2, 2, 3, 3, 5, 7])
    kin = np.array([0.25, 0.25, 0.25, 1 / 16, 1 / 16, 1 / 8, 1 / 64])
    return {'id1': id1, 'id2': id2, 'kinship': kin}


def test_degrees_from_kinship_bins():
    phi = np.array([0.5, 0.25, 0.18, 0.17, 0.125, 1 / 16, 1 / 32, 1 / 128, 0.0, np.nan])
    assert D.degrees_from_kinship(phi).tolist() == [0, 1, 1, 2, 2, 3, 4, 6, -1, -1]


def test_counts_kin_mass_and_families():
    r = D.density(_table(), 10)
    assert r.counts['1'].tolist() == [2, 2, 2, 0, 0, 0, 0, 0, 0, 0]
    assert r.counts['2-3'].tolist() == [0, 1, 1, 2, 1, 1, 0, 0, 0, 0]
    assert r.counts['4-6'].tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]
    assert r.R3 == pytest.approx((6 + 6) / 10)
    np.testing.assert_allclose(r.kin_mass[:4], [1.0, 1.125, 1.125, 0.25])
    np.testing.assert_allclose(r.kin_mass_3[6:8], [0.0, 0.0])
    # families at degree 3: {0,1,2,3}, {4,5}, singletons 6..9
    assert r.family_size.tolist() == [4, 4, 4, 4, 2, 2, 1, 1, 1, 1]
    assert r.giant == pytest.approx(0.4)
    s = r.summary()
    assert s['families']['n_families'] == 2
    assert s['families']['fraction_in_family_ge']['2'] == pytest.approx(0.6)
    assert s['families']['person_weighted_mean'] == pytest.approx((16 + 4 + 4) / 10)
    assert s['relatives']['1-3']['any'] == pytest.approx(0.6)
    h = r.headline()
    assert h['R3'] == pytest.approx(1.2) and h['giant'] == pytest.approx(0.4)


def test_family_degree_and_string_ids():
    t = _table()
    ids = np.array(['p%d' % i for i in range(10)])
    t2 = dict(t, id1=ids[t['id1']], id2=ids[t['id2']])
    r = D.density(t2, {'iid': ids[::-1]}, family_degree=6)
    # the same people, by name: the fifth-degree pair now joins a family
    s = r.summary()
    assert s['families']['n_families'] == 3
    assert r.n == 10
    with pytest.raises(ValueError):
        D.density(t2, {'iid': ids[:5]})


def test_ibd_fractions_and_given_degrees():
    t = _table()
    ibd = {'id1': t['id1'], 'id2': t['id2'], 'ibd1': 4 * t['kinship'], 'ibd2': 0 * t['kinship']}
    a = D.density(t, 10)
    b = D.density(ibd, 10)
    for band in D.BANDS:
        assert (a.counts[band] == b.counts[band]).all()
    c = D.density(t, 10, degree=np.array([1, 1, 1, 3, 3, 2, 9]))
    assert c.counts['4-6'].sum() == 0               # degree 9 is beyond max_degree
    assert c.kin_mass[0] == pytest.approx(1.0)


def test_duplicate_rows_count_once():
    t = _table()
    t2 = {k: np.r_[v, v[:1]] for k, v in t.items()}
    assert D.density(t2, 10).counts['1'][0] == 2
