#!/usr/bin/env python3
"""falconer.sibreg: the full-sibling front end of falconer.relreg.

Checks (simulated data only):
  * full_sibling_rule, state_shares, rule_bounds and king_sharing_from_counts equal the PI's
    reference package (sibling_rule, state_shares, rule_bounds, king_from_counts), both
    readings of the rule, missing values included; sibreg.fit and sibreg.by_stratum reproduce
    ibd_regression and trait_by_stratum.  The package is not in this repository (see
    data/README_relreg_reference.md): test_golden__<function> compares with its outputs stored
    in data/relreg_golden.npz and always runs; test_live__<function> runs the package from
    $FALCONER_SIBREG_REF and is skipped when that is unset;
  * the rule keeps made-up full siblings and drops half-siblings (the package's check_code.py);
  * sibreg.fit and sibreg.by_stratum are relreg's with the relationship fixed to full siblings;
    the offset of mean sharing from 0.5 is reported; the companion analyses are relreg's own
    functions;
  * importing falconer.sibreg (and relreg) does not import pandas.

    python3 tests/api/test_sibreg_api.py        (or: pytest tests/api)
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import _relreg_reference as ref_  # noqa: E402
from falconer import relreg, sibreg  # noqa: E402


def pairs(seed=3, n=3000):
    rng = np.random.default_rng(seed)
    family = rng.integers(0, 2000, n)
    pi = rng.normal(0.5, 0.036, n)
    g = rng.normal(size=n) * np.sqrt(0.5 * pi)
    y1 = g + rng.normal(size=n) * np.sqrt(1 - 0.5 * pi)
    y2 = g + rng.normal(size=n) * np.sqrt(1 - 0.5 * pi)
    y1[rng.random(n) < 0.05] = np.nan
    flag = (rng.random(n) < 0.5).astype(float)
    anc = np.where(family % 2, 'EUR', 'AFR').astype(object)
    return pi, y1, y2, family, flag, anc


# ---------------------------------------------------------------------------------------------
# equivalence with the reference package (see test_relreg_api.py and _relreg_reference.py)
# ---------------------------------------------------------------------------------------------

def _ibd_lengths():
    rng = np.random.default_rng(1)
    ibd = rng.uniform(0, 1, (3, 2000)) * np.array([[900], [1800], [900]])
    ibd[:, :20] = 0.0                                                # nothing covered
    ibd[1, 20:40] = np.nan
    return ibd


_RULE_OPTIONS = ({}, dict(one_cm=(2000.0, 3400.0), two_cm=(300.0, 2000.0), genome_cm=3500.0))
_ONE_COPY = ('at least one', 'exactly one')


def ours_state_shares():
    a = sibreg.state_shares(*_ibd_lengths())
    return {'columns': list(a.columns), 'table': a.to_numpy()}


def ref_state_shares(P):
    b = P.R.state_shares(*_ibd_lengths())
    return {'columns': list(b.columns), 'table': b.to_numpy()}


def ours_sibling_rule():
    a = sibreg.state_shares(*_ibd_lengths())
    out = {}
    for i, one_copy in enumerate(_ONE_COPY):
        for j, kw in enumerate(_RULE_OPTIONS):
            out['c%d_o%d_keep' % (i, j)], out['c%d_o%d_reason' % (i, j)] = sibreg.full_sibling_rule(
                a.share_one, a.share_two, one_copy=one_copy, **kw)
    return out


def ref_sibling_rule(P):
    b = P.R.state_shares(*_ibd_lengths())
    out = {}
    for i, one_copy in enumerate(_ONE_COPY):
        for j, kw in enumerate(_RULE_OPTIONS):
            out['c%d_o%d_keep' % (i, j)], out['c%d_o%d_reason' % (i, j)] = P.R.sibling_rule(
                b.share_one, b.share_two, one_copy=one_copy, **kw)
    return out


def _bounds(fn):
    out = {}
    for i, args in enumerate(((), ((1.0, 2.0), (0.5, 1.0), 4.0))):
        b = fn(*args)
        out['b%d_keys' % i], out['b%d_values' % i] = list(b), list(b.values())
    return out


def ours_rule_bounds():
    return _bounds(sibreg.rule_bounds)


def ref_rule_bounds(P):
    return _bounds(P.R.rule_bounds)


def _king_counts():
    rng = np.random.default_rng(2)
    n = 500
    hethet = rng.integers(0, 50000, n).astype(float)
    ibs0 = rng.integers(0, 3000, n).astype(float)
    h1, h2 = rng.integers(0, 20000, n).astype(float), rng.integers(0, 20000, n).astype(float)
    hethet[:5], h1[:5] = 0, 0                                         # no heterozygote: NaN
    return hethet, ibs0, h1, h2


def ours_king_from_counts():
    return {'sharing': sibreg.king_sharing_from_counts(*_king_counts())}


def ref_king_from_counts(P):
    return {'sharing': P.B.king_from_counts(*_king_counts())}


def ours_sibreg_ibd_regression():
    pi, y1, y2, family, flag, anc = pairs()
    s = sibreg.fit(pi, y1, y2, family=family, strata=anc)
    return {'combined': [s.var_a[0, 3], s.var_a_se[0, 3]]}


def ref_sibreg_ibd_regression(P):
    pi, y1, y2, family, flag, anc = pairs()
    ref = P.B.ibd_regression(pi, y1, y2, family, anc)
    return {'combined': [ref['h2'], ref['se']]}


def ours_sibreg_trait_by_stratum():
    pi, y1, y2, family, flag, anc = pairs()
    res = sibreg.by_stratum(pi, flag, y1, y2, family, strata=anc)
    out = {'k%d' % j: [res.fits[lab].var_a[0, 3], res.fits[lab].var_a_se[0, 3]] for j, lab in enumerate(res.labels)}
    out['diff_cp'] = [res.difference[0, 2], res.difference_se[0, 2]]
    return out


def ref_sibreg_trait_by_stratum(P):
    pi, y1, y2, family, flag, anc = pairs()
    ref = P.Z.trait_by_stratum(pi, flag, y1, y2, family, anc)
    out = {'k%d' % j: ref['h2'][pk] for j, pk in enumerate(P.Z.STRATUM_KEYS)}
    out['diff_cp'] = ref['cp']['same minus different']
    return out


CASES = {name[len('ours_'):]: (fn, globals()['ref_' + name[len('ours_'):]])
         for name, fn in list(globals().items()) if name.startswith('ours_')}
ref_.make_tests(globals(), CASES)


def test_rule_options():
    a = sibreg.state_shares(*_ibd_lengths())
    assert list(a.columns) == ['share_none', 'share_one', 'share_two']
    try:
        sibreg.full_sibling_rule(a.share_one, a.share_two, one_copy='one')
    except ValueError:
        pass
    else:
        raise AssertionError('accepted a bad one_copy')


def test_rule_keeps_full_siblings():
    """check_code.py part 4: keeps most made-up full siblings and none of the half-siblings."""
    rng = np.random.default_rng(1)
    share_two = np.clip(rng.normal(0.25, 0.04, 1000), 0, 1)
    share_one = np.clip(rng.normal(0.50, 0.05, 1000), 0, 1)
    keep, reason = sibreg.full_sibling_rule(share_one, share_two)
    half_keep, half_reason = sibreg.full_sibling_rule(np.full(10, 0.5), np.zeros(10))
    assert keep.mean() > 0.9 and not half_keep.any()
    assert set(half_reason) == {'too little shared in both copies'}


def test_king_values():
    # full siblings come out near 0.5: KING counts expected for a pair sharing half
    v = sibreg.king_sharing_from_counts([20000], [500], [9000], [9000])
    assert np.isclose(v[0], 1 - (18000 + 2000) / (2 * 29000))


def test_fit_is_relreg_for_full_siblings():
    pi, y1, y2, family, flag, anc = pairs()
    s = sibreg.fit(pi, y1, y2, family=family, strata=anc)
    r = relreg.fit(pi, y1, y2, family=family, strata=anc, relationship='full_sibling', expected=0.5)
    assert np.array_equal(s.var_a, r.var_a) and np.array_equal(s.loo_var_a, r.loo_var_a, equal_nan=True)
    assert s.relationship == ['full_sibling'] and s.expected == {'full_sibling': 0.5}
    off = s.get('offset', 'full_sibling')
    assert np.isclose(off.estimate, np.mean(pi) - 0.5) and off.se > 0
    assert s.strata == ['AFR|full_sibling', 'EUR|full_sibling'] or s.strata == ['EUR|full_sibling', 'AFR|full_sibling']
    for fn, args in ((sibreg.fit, (pi, y1, y2)), (sibreg.by_stratum, (pi, flag, y1, y2))):
        try:
            fn(*args, family=family, relationship='first_cousin')
        except ValueError as e:
            assert 'full siblings' in str(e)
        else:
            raise AssertionError('relationship accepted')


def test_by_stratum_fixes_relationship():
    pi, y1, y2, family, flag, anc = pairs()
    res = sibreg.by_stratum(pi, flag, y1, y2, family, strata=anc)
    r = relreg.by_stratum(pi, flag, y1, y2, family, strata=anc, relationship='full_sibling', expected=0.5)
    for lab in res.labels:
        assert res.fits[lab].relationship == ['full_sibling']
        assert np.array_equal(res.fits[lab].var_a, r.fits[lab].var_a, equal_nan=True)
    assert np.array_equal(res.difference, r.difference, equal_nan=True)


def test_reexports_are_relreg():
    for name in sibreg.__all__:
        assert hasattr(sibreg, name), name
        if hasattr(relreg, name) and name not in ('fit', 'by_stratum'):
            assert getattr(sibreg, name) is getattr(relreg, name), name
    for name in ('placebo', 'class_summary', 'cluster_fixed_effects', 'cluster_variance_of_sharing', 'sharing_gap'):
        assert name in sibreg.__all__


def test_import_is_light():
    code = ("import sys\nimport falconer\nfrom falconer import relreg, sibreg\n"
            "assert 'pandas' not in sys.modules, 'pandas imported'\n")
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', '')))
    assert r.returncode == 0, r.stderr


if __name__ == '__main__':
    ref_.run_as_script(globals())
