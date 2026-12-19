#!/usr/bin/env python3
"""falconer.relreg: relative regression (Haseman-Elston squared-difference, squared-sum and
cross-product regressions of relative pairs on realized sharing) and its companion analyses.

Checks (simulated data only):
  * equivalence with the PI's reference package (not in this repository; see
    data/README_relreg_reference.md): fit against ibd_regression (every returned field,
    leave-one-block-out arrays included), and every ported companion function against the
    package's, on pairs with strata, missing values, families of 2 to 4 siblings and several
    traits.  Two layers (helpers in _relreg_reference.py): test_golden__<function> compares
    with the package's outputs stored in data/relreg_golden.npz and always runs;
    test_live__<function> runs the package itself from $FALCONER_SIBREG_REF and is skipped
    when that is unset.  Tolerance rtol 1e-10 (the two differ only in the order of
    floating-point sums: np.bincount against pandas' groupby means);
  * the planted-truth checks of the package's check_code.py;
  * calibration over replicate simulations with segregating haplotypes: unbiased V_A and a
    jackknife SE close to the SD of the estimates, for full siblings, for first cousins
    (sharing centered on 0.125), and for a mixed fit of both classes with class intercepts;
  * units (trait units, h2 as a ratio, standardize), intercepts, the result API, input errors
    and edge cases.

    python3 tests/api/test_relreg_api.py        (or: pytest tests/api)

Run as a script with $FALCONER_SIBREG_REF set, it also prints the equivalence table (max abs
and rel difference per function).
"""
import itertools
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import pandas as pd  # noqa: E402

import _relreg_reference as ref_  # noqa: E402
from falconer import relreg  # noqa: E402


# ---------------------------------------------------------------------------------------------
# simulation: haplotypes segregating on L independent segments
# ---------------------------------------------------------------------------------------------

def _child(rng, P, Q):
    """Child of parents with haplotype ids P, Q (m, L, 2): one haplotype from each, at random per segment."""
    m, L, _ = P.shape
    a, b = rng.integers(0, 2, (m, L, 1)), rng.integers(0, 2, (m, L, 1))
    return np.concatenate([np.take_along_axis(P, a, 2), np.take_along_axis(Q, b, 2)], axis=2)


def _sharing(I, J):
    """Realized sharing (IBD share, twice the kinship) of two outbred relatives."""
    k = (I[..., 0] == J[..., 0]).astype(float) + (I[..., 0] == J[..., 1]) + (I[..., 1] == J[..., 0]) + (I[..., 1] == J[..., 1])
    return k.mean(axis=1) / 2


def _genetic(eff, H):
    """Genetic values (m, T) of people with haplotype ids H (m, L, 2); eff (T, n_ids, L)."""
    seg = np.arange(H.shape[1])
    return (eff[:, H[..., 0], seg] + eff[:, H[..., 1], seg]).sum(axis=2).T


def _founders(n_fam, per_fam, j, L):
    """Haplotype ids (n_fam, L, 2) of founder j of each family (ids 2j, 2j + 1 inside the family)."""
    base = np.arange(n_fam)[:, None, None] * per_fam + 2 * j
    return np.broadcast_to(base + np.array([0, 1])[None, None, :], (n_fam, L, 2)).copy()


def sibships(rng, n_fam, var_a=0.4, var_c=0.2, var_e=0.4, L=100, sizes=(2, 3, 4), n_traits=1):
    """Families of 2 to 4 full siblings; every pair of a sibship.  Returns dict of pair arrays."""
    M, F = _founders(n_fam, 4, 0, L), _founders(n_fam, 4, 1, L)
    eff = rng.normal(0, math.sqrt(var_a / (2 * L)), (n_traits, n_fam * 4, L))
    size = rng.choice(sizes, n_fam)
    kids = [_child(rng, M, F) for _ in range(max(sizes))]
    c = rng.normal(0, math.sqrt(var_c), (n_fam, n_traits))
    y = [_genetic(eff, H) + c + rng.normal(0, math.sqrt(var_e), (n_fam, n_traits)) for H in kids]
    parts = []
    for i, j in itertools.combinations(range(max(sizes)), 2):
        m = size > j
        parts.append(dict(pi=_sharing(kids[i][m], kids[j][m]), y1=y[i][m], y2=y[j][m], family=np.flatnonzero(m)))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def cousins(rng, n_fam, var_a=0.4, c_sib=0.2, c_cousin=0.05, var_e=0.4, L=100, n_traits=1):
    """Extended families: grandparents, their two children (full siblings) with founder spouses,
    and two children each.  Returns the sibling pairs (2 per family) and the first-cousin pairs
    (4 per family) with a relationship label and the extended family as `family`."""
    GM, GF, SA, SB = (_founders(n_fam, 8, j, L) for j in range(4))
    eff = rng.normal(0, math.sqrt(var_a / (2 * L)), (n_traits, n_fam * 8, L))
    A, Bp = _child(rng, GM, GF), _child(rng, GM, GF)
    X = [_child(rng, A, SA) for _ in range(2)]
    Y = [_child(rng, Bp, SB) for _ in range(2)]
    ext = rng.normal(0, math.sqrt(c_cousin), (n_fam, n_traits))
    nx, ny = (rng.normal(0, math.sqrt(c_sib - c_cousin), (n_fam, n_traits)) for _ in range(2))
    yx = [_genetic(eff, H) + ext + nx + rng.normal(0, math.sqrt(var_e), (n_fam, n_traits)) for H in X]
    yy = [_genetic(eff, H) + ext + ny + rng.normal(0, math.sqrt(var_e), (n_fam, n_traits)) for H in Y]
    fam = np.arange(n_fam)
    parts = [dict(pi=_sharing(X[0], X[1]), y1=yx[0], y2=yx[1], family=fam, rel=np.full(n_fam, 'full_sibling')),
             dict(pi=_sharing(Y[0], Y[1]), y1=yy[0], y2=yy[1], family=fam, rel=np.full(n_fam, 'full_sibling'))]
    for i in range(2):
        for j in range(2):
            parts.append(dict(pi=_sharing(X[i], Y[j]), y1=yx[i], y2=yy[j], family=fam, rel=np.full(n_fam, 'first_cousin')))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


_DATA = {}


def data():
    """Equivalence data: 1,200 sibships of 2 to 4 (about 4,000 pairs), three traits with missing
    values, four ancestry strata (one with a single pair), areas, a flag (same area) and other
    pair properties."""
    if 'eq' in _DATA:
        return _DATA['eq']
    rng = np.random.default_rng(7)
    d = sibships(rng, 1200, n_traits=3)
    n = len(d['pi'])
    y1, y2 = d['y1'].copy(), d['y2'].copy()
    y1[rng.random(y1.shape) < 0.05] = np.nan
    y2[rng.random(y2.shape) < 0.05] = np.nan
    y1[:, 2] *= 2.5                                         # another unit
    y2[:, 2] *= 2.5
    pi = d['pi'].copy()
    pi[rng.random(n) < 0.01] = np.nan
    fam = d['family']
    anc = np.array(['EUR', 'AFR', 'AMR'], dtype=object)[fam % 3]
    anc[np.flatnonzero(np.isfinite(pi))[5]] = 'SAS'           # a stratum with one pair
    home = rng.integers(0, 300, fam.max() + 1)
    stay = rng.random((n, 2)) < 0.5 + 2 * (np.nan_to_num(pi, nan=0.5) - 0.5)[:, None]
    a1 = np.where(stay[:, 0], home[fam], rng.integers(0, 300, n))
    a2 = np.where(stay[:, 1], home[fam], rng.integers(0, 300, n))
    lab1, lab2 = np.array(['area%d' % v for v in a1], dtype=object), np.array(['area%d' % v for v in a2], dtype=object)
    flag = (a1 == a2).astype(float)
    other = ((flag + rng.random(n)) > 1.2).astype(float)
    log_km = np.log10(1 + np.where(flag == 1, 0.0, rng.gamma(2, 50, n)))
    odd = np.clip(pi + rng.normal(0, 0.03, n), 0, 1)
    even = np.clip(2 * pi - odd + rng.normal(0, 0.01, n), 0, 1)
    preds = pd.DataFrame({'years_apart': rng.integers(0, 15, n).astype(float), 'same_sex': (rng.random(n) < 0.5).astype(float),
                          'noise': rng.normal(size=n)})
    preds.loc[rng.random(n) < 0.3, 'noise'] = np.nan
    _DATA['eq'] = dict(pi=pi, y1=y1, y2=y2, fam=fam, anc=anc, lab1=lab1, lab2=lab2, flag=flag, other=other,
                       log_km=log_km, odd=odd, even=even, preds=preds, names=['height', 'bmi', 'income'])
    return _DATA['eq']


# ---------------------------------------------------------------------------------------------
# equivalence with the reference package: CASES = {package function: (ours, ref)}, each
# returning {key: array} on the same seeded inputs.  _relreg_reference.make_tests turns every
# case into test_golden__<case> (against data/relreg_golden.npz, always) and
# test_live__<case> (against the package itself, when $FALCONER_SIBREG_REF is set).
# ---------------------------------------------------------------------------------------------

CLASSES = {'height': 'body', 'bmi': 'body', 'income': 'self-reported'}


def _block_labels():
    rng = np.random.default_rng(1)
    return [rng.integers(0, 10 ** 6, 500), np.array(['fam%d' % v for v in rng.integers(0, 300, 500)]),
            rng.integers(0, 50, 500).astype(float), np.array([1, 'a', None, float('nan'), 2.5, 'a'], dtype=object)]


def _fit():
    """falconer's multi-trait fit of the equivalence data (strata, 100 blocks)."""
    if 'fit' not in _DATA:
        d = data()
        _DATA['fit'] = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], strata=d['anc'], traits=d['names'])
    return _DATA['fit']


def _package_fits(P):
    """The package's ibd_regression of each trait of the equivalence data."""
    key = ('pk', id(P))
    if key not in _DATA:
        d = data()
        _DATA[key] = {d['names'][t]: P.B.ibd_regression(d['pi'], d['y1'][:, t], d['y2'][:, t], d['fam'], d['anc'])
                      for t in range(3)}
    return _DATA[key]


def _weights_ours():
    res = _fit()
    return {name: 1 / res.var_a_se[t, 3] ** 2 for t, name in enumerate(res.traits)}


def _weights_ref(P):
    pk = _package_fits(P)
    return {t: 1 / pk[t]['se'] ** 2 for t in pk}


def ours_family_blocks():
    return {'l%d_nb%d' % (i, nb): relreg.assign_blocks(lab, n_blocks=nb)
            for i, lab in enumerate(_block_labels()) for nb in (100, 37)}


def ref_family_blocks(P):
    return {'l%d_nb%d' % (i, nb): P.B.family_blocks(lab, nb) for i, lab in enumerate(_block_labels()) for nb in (100, 37)}


_IBD_KEYS = ('h2', 'se', 'h2_sums', 'se_sums', 'h2_differences', 'se_differences', 'n_pairs', 'sd_pi', 'sibling_r')


def ours_ibd_regression():
    d = data()
    res = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], strata=d['anc'], traits=d['names'], min_pairs=50)
    out = {}
    for t in range(3):
        out['t%d' % t] = [res.var_a[t, 3], res.var_a_se[t, 3], res.var_a[t, 1], res.var_a_se[t, 1], res.var_a[t, 0],
                          res.var_a_se[t, 0], res.n_pairs[t], res.sd_pi[t], res.pair_r[t]]
        out['t%d_loo' % t] = res.loo_var_a[t, 3]
        out['t%d_loo_sums' % t] = res.loo_var_a[t, 1]
        out['t%d_loo_differences' % t] = res.loo_var_a[t, 0]
    r = relreg.fit(d['pi'], d['y1'][:, 0], d['y2'][:, 0], family=d['fam'], n_blocks=40, min_pairs=50)
    out['no_strata_40'] = [r.var_a[0, 3], r.var_a_se[0, 3], r.sd_pi[0]]
    out['no_strata_40_loo'] = r.loo_var_a[0, 3]
    r = relreg.fit(d['pi'][:100], d['y1'][:100, 0], d['y2'][:100, 0], family=d['fam'][:100])
    out['too_few'] = [r.var_a[0, 3], r.var_a_se[0, 3], r.n_pairs[0]]
    return out


def ref_ibd_regression(P):
    d = data()
    out = {}
    for t in range(3):
        ref = P.B.ibd_regression(d['pi'], d['y1'][:, t], d['y2'][:, t], d['fam'], d['anc'], 100, 50)
        out['t%d' % t] = [ref[k] for k in _IBD_KEYS]
        out['t%d_loo' % t] = ref['loo']
        out['t%d_loo_sums' % t] = ref['loo_sums']
        out['t%d_loo_differences' % t] = ref['loo_differences']
    ref = P.B.ibd_regression(d['pi'], d['y1'][:, 0], d['y2'][:, 0], d['fam'], None, 40, 50)
    out['no_strata_40'] = [ref['h2'], ref['se'], ref['sd_pi']]
    out['no_strata_40_loo'] = ref['loo']
    ref = P.B.ibd_regression(d['pi'][:100], d['y1'][:100, 0], d['y2'][:100, 0], d['fam'][:100])
    out['too_few'] = [ref['h2'], ref['se'], ref['n_pairs']]
    return out


def ours_pair_correlation_loo():
    d = data()
    res = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], traits=d['names'])
    out = {}
    for t in range(3):
        r, se, n, loo = relreg.pair_correlation(d['y1'][:, t], d['y2'][:, t], d['fam'])
        out['t%d' % t], out['t%d_loo' % t] = [r, se, n], loo
        out['t%d_in_fit' % t] = [res.pair_r[t], res.pair_r_se[t]]
    return out


def ref_pair_correlation_loo(P):
    d = data()
    ok = np.isfinite(d['pi'])
    out = {}
    for t in range(3):
        ref = P.B.pair_correlation_loo(d['y1'][:, t], d['y2'][:, t], d['fam'])
        out['t%d' % t], out['t%d_loo' % t] = list(ref[:3]), ref[3]
        out['t%d_in_fit' % t] = list(P.B.pair_correlation_loo(d['y1'][ok, t], d['y2'][ok, t], d['fam'][ok])[:2])
    return out


def ours_mean_with_jackknife():
    res = _fit()
    loo = {name: res.loo_var_a[t, 3] for t, name in enumerate(res.traits)}
    est = {name: res.var_a[t, 3] for t, name in enumerate(res.traits)}
    out = {}
    for i, w in enumerate((None, _weights_ours())):
        out['w%d_over_traits' % i] = relreg.mean_over_traits(res, weights=w)
        out['w%d_direct' % i] = relreg.mean_with_jackknife(loo, est, w)
    return out


def ref_mean_with_jackknife(P):
    pk = _package_fits(P)
    out = {}
    for i, w in enumerate((None, _weights_ref(P))):
        out['w%d_over_traits' % i] = out['w%d_direct' % i] = P.B.mean_with_jackknife(
            {t: pk[t]['loo'] for t in pk}, {t: pk[t]['h2'] for t in pk}, w)
    return out


_HALVES = (('n_traits', 'n_traits'), ('mean_sq_sum', 'mean_sums'), ('se_sq_sum', 'se_sums'), ('mean_sq_diff', 'mean_differences'),
           ('se_sq_diff', 'se_differences'), ('gap', 'gap'), ('se_gap', 'se_gap'), ('z_gap', 'z_gap'))
_HALVES_LOO = (('sq_sum', 'sums'), ('sq_diff', 'differences'), ('gap', 'gap'))


def ours_halves_summary():
    a = [relreg.halves_summary(_fit(), w) for w in (None, _weights_ours())]
    return {'w%d' % i: [x[k] for k, _ in _HALVES] for i, x in enumerate(a)}


def ref_halves_summary(P):
    b = [P.B.halves_summary(_package_fits(P), w) for w in (None, _weights_ref(P))]
    return {'w%d' % i: [x[k] for _, k in _HALVES] for i, x in enumerate(b)}


def ours_halves_loo():
    out = {}
    for i, w in enumerate((None, _weights_ours())):
        a = relreg.halves_loo(_fit(), w)
        for k, _ in _HALVES_LOO:
            out['w%d_%s_0' % (i, k)], out['w%d_%s_1' % (i, k)] = a[k][0], a[k][1]
    return out


def ref_halves_loo(P):
    out = {}
    for i, w in enumerate((None, _weights_ref(P))):
        b = P.B.halves_loo(_package_fits(P), w)
        for k, kb in _HALVES_LOO:
            out['w%d_%s_0' % (i, k)], out['w%d_%s_1' % (i, k)] = b[kb][0], b[kb][1]
    return out


def ours_jackknife_change():
    r = _fit()
    return {'height_bmi': relreg.jackknife_change(r.var_a[0, 3], r.loo_var_a[0, 3], r.var_a[1, 3], r.loo_var_a[1, 3])}


def ref_jackknife_change(P):
    a, b = _package_fits(P)['height'], _package_fits(P)['bmi']
    return {'height_bmi': P.B.jackknife_change(a['h2'], a['loo'], b['h2'], b['loo'])}


def ours__slope_loo():
    d = data()
    slope, loo = relreg.slope_loo(d['odd'], d['even'], d['anc'], relreg.assign_blocks(d['fam']), 100)
    return {'slope': slope, 'loo': loo}


def ref__slope_loo(P):
    d = data()
    slope, loo = P.B._slope_loo(d['odd'], d['even'], d['anc'], P.B.family_blocks(d['fam']), 100)
    return {'slope': slope, 'loo': loo}


def ours__jack_se():
    return {'height': relreg.jackknife_se(_fit().loo_var_a[0, 3])}


def ref__jack_se(P):
    return {'height': P.B._jack_se(_package_fits(P)['height']['loo'])}


_PLACEBO = ('all pairs', 'pairs in one cluster')


def ours_placebo_by_simulation():
    d = data()
    out = {}
    for i, strata in enumerate((None, d['anc'])):
        res = relreg.placebo(d['pi'], d['lab1'], d['lab2'], strata=strata, n_scores=5, n_draws=40, seed=3)
        out['s%d' % i] = [res['%s_over_draws[%s]' % (m, g)][0] for g in _PLACEBO for m in ('mean', 'sd')]
        assert res.extra['slopes'].shape == (40, 2)
    return out


def ref_placebo_by_simulation(P):
    d = data()
    out = {}
    for i, strata in enumerate((None, d['anc'])):
        ref = P.Z.placebo_by_simulation(d['pi'], d['lab1'], d['lab2'], strata, n_scores=5, n_draws=40, seed=3)
        out['s%d' % i] = [ref.mean_over_draws.iloc[0], ref.sd_over_draws.iloc[0], ref.mean_over_draws.iloc[1], ref.sd_over_draws.iloc[1]]
    return out


_STRATUM_KEYS = ('all pairs', 'same zip', 'different zip')


def _by_stratum_ours():
    if 'bs' not in _DATA:
        d = data()
        _DATA['bs'] = relreg.by_stratum(d['pi'], d['flag'], d['y1'], d['y2'], d['fam'], strata=d['anc'], traits=d['names'])
    return _DATA['bs']


def _by_stratum_ref(P):
    key = ('bs', id(P))
    if key not in _DATA:
        d = data()
        _DATA[key] = {d['names'][t]: P.Z.trait_by_stratum(d['pi'], d['flag'], d['y1'][:, t], d['y2'][:, t], d['fam'], d['anc'])
                      for t in range(3)}
    return _DATA[key]


def ours_trait_by_stratum():
    res = _by_stratum_ours()
    out = {}
    for t in range(3):
        for j, lab in enumerate(res.labels):
            f = res.fits[lab]
            out['t%d_k%d_h2' % (t, j)] = [f.var_a[t, 3], f.var_a_se[t, 3]]
            out['t%d_k%d_cp' % (t, j)] = [f.var_a[t, 2], f.var_a_se[t, 2]]
            out['t%d_k%d_loo_h2' % (t, j)] = f.loo_var_a[t, 3]
            out['t%d_k%d_loo_cp' % (t, j)] = f.loo_var_a[t, 2]
        out['t%d_diff_h2' % t] = [res.difference[t, 3], res.difference_se[t, 3]]
        out['t%d_diff_cp' % t] = [res.difference[t, 2], res.difference_se[t, 2]]
        out['t%d_diff_loo_h2' % t] = res.loo_difference[t, 3]
    return out


def ref_trait_by_stratum(P):
    d, ref = data(), _by_stratum_ref(P)
    out = {}
    for t, name in enumerate(d['names']):
        r = ref[name]
        for j, pk in enumerate(_STRATUM_KEYS):
            out['t%d_k%d_h2' % (t, j)], out['t%d_k%d_cp' % (t, j)] = r['h2'][pk], r['cp'][pk]
            out['t%d_k%d_loo_h2' % (t, j)], out['t%d_k%d_loo_cp' % (t, j)] = r['loo']['h2'][pk], r['loo']['cp'][pk]
        out['t%d_diff_h2' % t], out['t%d_diff_cp' % t] = r['h2']['same minus different'], r['cp']['same minus different']
        out['t%d_diff_loo_h2' % t] = r['loo']['h2']['same minus different']
    return out


_CLASS_OURS = ['n_traits', 'estimate_1', 'se_1', 'estimate_0', 'se_0', 'difference', 'se', 'z']
_CLASS_REF = ['n_traits', 'h2_same_zip', 'se_same', 'h2_different_zip', 'se_different', 'same_minus_different', 'se', 'z']


def ours_strata_by_class():
    a = relreg.class_summary(_by_stratum_ours(), CLASSES)
    return {'classes': list(a['class']), 'table': a[_CLASS_OURS].to_numpy(float)}


def ref_strata_by_class(P):
    b = P.Z.strata_by_class(_by_stratum_ref(P), CLASSES)
    return {'classes': list(b['traits']), 'table': b[_CLASS_REF].to_numpy(float)}


def ours_halves_by_class():
    return {'table': relreg.halves_by_class(_fit(), CLASSES).iloc[:, 1:].to_numpy(float)}


def ref_halves_by_class(P):
    return {'table': P.Z.halves_by_class(_package_fits(P), CLASSES).iloc[:, 1:].to_numpy(float)}


def _flagged():
    d = data()
    m = d['flag'] == 1
    return d, m


def ours_zip_fixed_effects():
    d, m = _flagged()
    out = {}
    for i, strata in enumerate((None, d['anc'][m])):
        res = relreg.cluster_fixed_effects(d['pi'][m], d['lab1'][m], d['y1'][m], d['y2'][m], d['fam'][m], strata=strata)
        for j, a in enumerate(relreg._FIXED_NAMES):
            out['s%d_c%d' % (i, j)] = res[a]
        out['s%d_se_family_jackknife' % i] = res['se_family_jackknife'][0]
    return out


def ref_zip_fixed_effects(P):
    d, m = _flagged()
    out = {}
    for i, strata in enumerate((None, d['anc'][m])):
        ref = P.Z.zip_fixed_effects(d['pi'][m], d['lab1'][m], d['y1'][m], d['y2'][m], d['fam'][m], strata)
        for j, b in enumerate(P.Z.ZIP_FIXED_COLUMNS):
            out['s%d_c%d' % (i, j)] = ref[b]
        out['s%d_se_family_jackknife' % i] = ref['se_family_jackknife']
    return out


_VOS = [('share_between_clusters', 'share_between_zip_codes'), ('sd_between_clusters', 'sd_between_zip_codes'),
        ('by_chance_mean', 'by_chance_mean'), ('by_chance_95th', 'by_chance_95th'), ('p', 'p'),
        ('share_of_pairs_in_clusters_with_several_families', 'share_of_pairs_in_zip_codes_with_several_families')]


def ours_zip_variance_of_sharing():
    d, m = _flagged()
    res = relreg.cluster_variance_of_sharing(d['pi'][m], d['lab1'][m], d['fam'][m], strata=d['anc'][m], n_perm=60, seed=5)
    return {'values': [res[a][0] for a, _ in _VOS]}


def ref_zip_variance_of_sharing(P):
    d, m = _flagged()
    ref = P.Z.zip_variance_of_sharing(d['pi'][m], d['lab1'][m], d['fam'][m], d['anc'][m], n_perm=60, seed=5)
    return {'values': [ref[b] for _, b in _VOS]}


def ours_relatedness_gap():
    d = data()
    res = relreg.sharing_gap(d['pi'], d['flag'], d['fam'], strata=d['anc'])
    return {'values': [res['gap'][0], res['gap'][1], res['z'][0], res['share'][0], res['slope'][0], res['slope'][1]]}


def ref_relatedness_gap(P):
    d = data()
    ref = P.B.relatedness_gap(d['pi'], d['flag'], d['fam'], d['anc'])
    return {'values': [ref[k] for k in ('gap', 'se_gap', 'z', 'share', 'reads_as_h2', 'se_h2')]}


def ours_gap_given():
    d = data()
    res = relreg.sharing_gap_given(d['pi'], d['flag'], d['other'], d['fam'], strata=d['anc'])
    return {'values': [res['gap'][0], res['gap'][1], res['z'][0], res['gap_other'][0], res['gap_other'][1], res['z_other'][0]]}


def ref_gap_given(P):
    d = data()
    ref = P.B.gap_given(d['pi'], d['flag'], d['other'], d['fam'], d['anc'])
    return {'values': [ref[k] for k in ('gap', 'se', 'z', 'gap_other', 'se_other', 'z_other')]}


def ours_expected_multiplier():
    d = data()
    return {'slope': relreg.sharing_slope(d['pi'], d['log_km'], d['fam'], strata=d['anc'])['slope']}


def ref_expected_multiplier(P):
    d = data()
    return {'slope': P.B.expected_multiplier(d['pi'], d['log_km'], d['fam'], d['anc'])}


def ours_coresidence_bias():
    d = data()
    res = relreg.flag_bias(d['pi'], d['flag'], d['y1'], d['y2'], d['fam'], strata=d['anc'])
    return {'c%d' % j: res[a] for j, a in enumerate(relreg._BIAS_NAMES)}


def ref_coresidence_bias(P):
    d = data()
    ref = P.Z.coresidence_bias(d['pi'], d['flag'], d['y1'], d['y2'], d['fam'], d['anc'])
    return {'c%d' % j: ref[b] for j, b in enumerate(P.Z.CORESIDENCE_COLUMNS)}


def ours_apart_regression():
    d = data()
    res = relreg.held_fixed_regression(d['pi'], d['y1'], d['y2'], d['log_km'], d['fam'], strata=d['anc'], keep=d['flag'] == 0)
    return {'values': [res['var_a'][0], res['var_a'][1], res['var_a_sq_sum'][0], res['var_a_sq_diff'][0],
                       res['var_a_sq_diff'][1], res['var_a_cross_product'][0], res['var_a_cross_product'][1],
                       res['extremeness'][0], res['extremeness'][1], res['var_a_cross_product_held_fixed'][0],
                       res['var_a_cross_product_held_fixed'][1], res['var_a_sq_diff_held_fixed'][0],
                       res['var_a_sq_diff_held_fixed'][1]]}


def ref_apart_regression(P):
    d = data()
    ref = P.Z.apart_regression(d['pi'], d['y1'], d['y2'], d['log_km'], d['fam'], d['anc'], d['flag'] == 0)
    return {'values': [ref[k] for k in ('h2', 'se', 'h2_sums', 'h2_differences', 'se_differences', 'likeness', 'se_likeness',
                                        'extremeness', 'se_extremeness', 'likeness_distance_held_fixed',
                                        'se_likeness_distance_held_fixed', 'h2_distance_held_fixed', 'se_distance_held_fixed')]}


def ours_relatedness_predictors():
    d = data()
    a, ia = relreg.sharing_predictors(d['pi'], d['preds'], d['fam'], strata=d['anc'])
    return {'table': a.iloc[:, 1:].to_numpy(float), 'joint': [ia['r2_joint'], ia['n_joint']]}


def ref_relatedness_predictors(P):
    d = data()
    b, ib = P.B.relatedness_predictors(d['pi'], d['preds'], d['fam'], d['anc'])
    return {'table': b.iloc[:, 1:].to_numpy(float), 'joint': [ib['r2_joint'], ib['n_joint']]}


def ours_split_correlation():
    d = data()
    out = {}
    for i, trim in enumerate((None, 3.0)):
        res = relreg.split_correlation(d['odd'], d['even'], d['fam'], strata=d['anc'], trim=trim)
        out['trim%d' % i] = [res['r'][0], res['r'][1], res['z'][0], res['family_sd'][0], res['share'][0], res['share'][1]]
    return out


def ref_split_correlation(P):
    d = data()
    out = {}
    for i, trim in enumerate((None, 3.0)):
        ref = P.B.split_correlation(d['odd'], d['even'], d['fam'], None, d['anc'], 100, trim)
        out['trim%d' % i] = [ref[k] for k in ('r', 'se_r', 'z', 'family_sd', 'share', 'se_share')]
    return out


def _odd_mean(keep):
    return float(np.nanmean(data()['odd'][keep]))


def ours_jackknife_statistic():
    return {'odd_mean': relreg.jackknife_statistic(_odd_mean, relreg.assign_blocks(data()['fam']))}


def ref_jackknife_statistic(P):
    return {'odd_mean': P.C.jackknife_statistic(_odd_mean, P.B.family_blocks(data()['fam']))}


def ours_rank_link():
    d = data()
    block = relreg.assign_blocks(d['fam'])
    return {'g%d' % i: relreg.rank_link(d['log_km'], d['pi'], block, group=g) for i, g in enumerate((None, d['anc']))}


def ref_rank_link(P):
    d = data()
    block = P.B.family_blocks(d['fam'])
    return {'g%d' % i: P.C.rank_link(d['log_km'], d['pi'], block, group=g) for i, g in enumerate((None, d['anc']))}


def ours_flag_gap():
    d = data()
    block, hold = relreg.assign_blocks(d['fam']), d['preds'][['years_apart']].to_numpy()
    return {'plain': relreg.flag_gap(d['flag'], d['pi'], block), 'held': relreg.flag_gap(d['flag'], d['pi'], block, hold=hold)}


def ref_flag_gap(P):
    d = data()
    block, hold = P.B.family_blocks(d['fam']), d['preds'][['years_apart']].to_numpy()
    return {'plain': P.C.flag_gap(d['flag'], d['pi'], block), 'held': P.C.flag_gap(d['flag'], d['pi'], block, hold=hold)}


CASES = {name[len('ours_'):]: (fn, globals()['ref_' + name[len('ours_'):]])
         for name, fn in list(globals().items()) if name.startswith('ours_')}
ref_.make_tests(globals(), CASES)


def test_fit_consistency():
    """Without the package: cross-product = the average of the two halves; one trait at a time
    gives the multi-trait fit; a dict of single-trait fits reads as the multi-trait fit; the
    contiguous blocks are equal runs."""
    d, res = data(), _fit()
    assert np.allclose(res.var_a[:, 2], (res.var_a[:, 0] + res.var_a[:, 1]) / 2, rtol=1e-12)
    assert np.allclose(res.loo_var_a[:, 2], (res.loo_var_a[:, 0] + res.loo_var_a[:, 1]) / 2, rtol=1e-12)
    single = {t: relreg.fit(d['pi'], d['y1'][:, i], d['y2'][:, i], family=d['fam'], strata=d['anc'])
              for i, t in enumerate(d['names'])}
    for i, t in enumerate(d['names']):
        assert np.allclose(single[t].var_a[0], res.var_a[i], rtol=1e-13)
        assert np.allclose(single[t].loo_var_a[0], res.loo_var_a[i], rtol=1e-13)
    assert np.allclose(relreg.mean_over_traits(single), relreg.mean_over_traits(res), rtol=1e-13)
    bs = {name: relreg.by_stratum(d['pi'], d['flag'], d['y1'][:, t], d['y2'][:, t], d['fam'], strata=d['anc'])
          for t, name in enumerate(d['names'])}
    a = relreg.class_summary(_by_stratum_ours(), CLASSES)
    assert np.allclose(relreg.class_summary(bs, CLASSES).iloc[:, 1:].to_numpy(float), a.iloc[:, 1:].to_numpy(float), rtol=1e-12)
    c = relreg.assign_blocks(np.repeat(np.arange(30), 3), n_blocks=10, method='contiguous')
    assert np.array_equal(np.bincount(c), np.full(10, 9)) and np.all(np.diff(c) >= 0)


# ---------------------------------------------------------------------------------------------
# planted truth (the package's check_code.py)
# ---------------------------------------------------------------------------------------------

def test_check_code_planted_truth():
    rng = np.random.default_rng(1)
    n = 40000
    family = np.arange(n)
    pi = np.clip(rng.normal(0.5, 0.036, n), 0.35, 0.65)

    def pair_trait(h2, shared=0.2):
        common = rng.normal(size=n)
        g = np.sqrt(h2 * pi) * rng.normal(size=n)

        def make():
            return g + np.sqrt(h2 * (1 - pi)) * rng.normal(size=n) + np.sqrt(shared) * common + np.sqrt(1 - h2 - shared) * rng.normal(size=n)
        return make(), make()

    y1, y2 = pair_trait(0.5)
    fit = relreg.fit(pi, y1, y2, family=family)
    assert abs(fit.var_a[0, 3] - 0.5) < 4 * fit.var_a_se[0, 3], fit.var_a[0, 3]
    z1, z2 = pair_trait(0.0)
    null = relreg.fit(pi, z1, z2, family=family)
    assert abs(null.var_a[0, 3]) < 4 * null.var_a_se[0, 3], null.var_a[0, 3]
    same_area = rng.random(n) < 1 / (1 + np.exp(-(pi - 0.5) / 0.036 * 0.15))
    area_1 = rng.integers(0, 400, n)
    area_2 = np.where(same_area, area_1, rng.integers(400, 800, n))
    plc = relreg.placebo(pi, area_1, area_2, n_draws=100)
    assert plc['mean_over_draws[all pairs]'][0] > 0
    assert abs(plc['mean_over_draws[pairs in one cluster]'][0]) < 4 * plc['sd_over_draws[pairs in one cluster]'][0]
    gap = relreg.sharing_gap(pi, same_area.astype(float), family)
    assert gap['gap'][0] > 0 and gap['slope'][0] > 0
    fits = {'trait with heritability 0.5': relreg.by_stratum(pi, same_area.astype(float), y1, y2, family),
            'trait with none': relreg.by_stratum(pi, same_area.astype(float), z1, z2, family)}
    table = relreg.class_summary(fits, {'trait with heritability 0.5': 'heritable', 'trait with none': 'not heritable'})
    assert list(table['class']) == ['heritable', 'not heritable'] and np.isfinite(table.se).all()


# ---------------------------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------------------------

def _calibrate(make, R, **fit_opts):
    est, se = [], []
    for _ in range(R):
        d = make()
        r = relreg.fit(d['pi'], d['y1'][:, 0], d['y2'][:, 0], family=d['family'], **{k: (v(d) if callable(v) else v) for k, v in fit_opts.items()})
        est.append(r.var_a[0])
        se.append(r.var_a_se[0])
    est, se = np.array(est), np.array(se)
    return est, se, r


def _report(name, est, se, truth):
    sd = est.std(axis=0, ddof=1)
    ratio = se.mean(axis=0) / sd
    print('    %-22s mean var_a %s (planted %.2f; MC se %s); mean SE / SD %s'
          % (name, np.round(est.mean(axis=0), 3), truth, np.round(sd / math.sqrt(len(est)), 3), np.round(ratio, 3)))
    return sd, ratio


def _check(est, se, truth):
    sd = est.std(axis=0, ddof=1)
    ratio = se.mean(axis=0) / sd
    R = len(est)
    assert np.all(np.abs(est.mean(axis=0) - truth) < 4 * sd / math.sqrt(R)), (est.mean(axis=0), sd)
    # the SD of R estimates is known to about 1 / sqrt(2 R) = 4% at R = 300; 0.2 is five of those
    assert np.all(np.abs(ratio - 1) < 0.2), ratio


def test_calibration_full_siblings():
    """Sibships of 2 to 4 (1,500 families, about 5,000 pairs), V_A = 0.4, shared environment
    0.2: unbiased, jackknife SE about the SD of the estimates, for every regression."""
    rng = np.random.default_rng(101)
    est, se, r = _calibrate(lambda: sibships(rng, 1500, var_a=0.4), 300)
    _report('full siblings', est, se, 0.4)
    print('      sharing mean %.4f, SD %.4f' % (r.stratum_mean_pi[0, 0], r.sd_pi[0]))
    _check(est, se, 0.4)
    assert abs(r.sd_pi[0] - 0.035) < 0.005


def test_calibration_first_cousins():
    """First cousins (4,000 extended families, four cousin pairs each): sharing centered on
    0.125, SD about 0.022; the same estimator is unbiased and calibrated."""
    rng = np.random.default_rng(202)

    def make():
        d = cousins(rng, 4000, var_a=0.4)
        m = d['rel'] == 'first_cousin'
        return {k: v[m] for k, v in d.items()}
    est, se, r = _calibrate(make, 300, relationship='first_cousin', expected=0.125)
    _report('first cousins', est, se, 0.4)
    print('      sharing mean %.4f, SD %.4f; offset from 0.125: %.4f (se %.4f)'
          % (r.class_mean_pi[0], r.class_sd_pi[0], r.class_offset[0], r.class_offset_se[0]))
    _check(est, se, 0.4)
    assert abs(r.class_mean_pi[0] - 0.125) < 0.003 and 0.015 < r.class_sd_pi[0] < 0.03


def test_calibration_mixed_classes():
    """Siblings and first cousins of the same extended families in one fit, each class with its
    own intercept (shared environment 0.2 for siblings, 0.05 for cousins): the pooled slope is
    unbiased and calibrated; the class intercepts recover each class's pair covariance."""
    rng = np.random.default_rng(303)
    est, se, ic = [], [], []
    for _ in range(300):
        d = cousins(rng, 2000, var_a=0.4, c_sib=0.2, c_cousin=0.05)
        r = relreg.fit(d['pi'], d['y1'][:, 0], d['y2'][:, 0], family=d['family'], relationship=d['rel'],
                       expected={'full_sibling': 0.5, 'first_cousin': 0.125})
        est.append(r.var_a[0])
        se.append(r.var_a_se[0])
        ic.append(r.intercept[0, 2])
    est, se, ic = np.array(est), np.array(se), np.array(ic)
    _report('siblings + cousins', est, se, 0.4)
    _check(est, se, 0.4)
    assert r.strata == ['full_sibling', 'first_cousin']
    # cross-product intercept at the class mean sharing: c + V_A E[pi]
    want = np.array([0.2 + 0.4 * 0.5, 0.05 + 0.4 * 0.125])
    print('      cross-product intercepts %s (expected %s)' % (np.round(ic.mean(axis=0), 3), want))
    assert np.all(np.abs(ic.mean(axis=0) - want) < 4 * ic.std(axis=0, ddof=1) / math.sqrt(len(ic)))


# ---------------------------------------------------------------------------------------------
# units, intercepts, the result API
# ---------------------------------------------------------------------------------------------

def test_units_and_standardize():
    rng = np.random.default_rng(11)
    d = sibships(rng, 1500, var_a=0.4)
    y1, y2 = d['y1'][:, 0], d['y2'][:, 0]
    a = relreg.fit(d['pi'], y1, y2, family=d['family'])
    b = relreg.fit(d['pi'], 3 * y1, 3 * y2, family=d['family'])
    assert np.allclose(b.var_a, 9 * a.var_a, rtol=1e-12) and np.allclose(b.var_a_se, 9 * a.var_a_se, rtol=1e-12)
    assert np.isclose(b.var_p[0], 9 * a.var_p[0], rtol=1e-12) and np.allclose(b.h2, a.h2, rtol=1e-12)
    assert np.allclose(a.h2[0], a.var_a[0] / a.var_p[0], rtol=1e-13)
    s = relreg.fit(d['pi'], 3 * y1 + 5, 3 * y2 + 5, family=d['family'], standardize=True)
    assert np.isclose(s.var_p[0], 1.0, rtol=1e-12) and np.allclose(s.h2[0], s.var_a[0], rtol=1e-12)
    assert np.isclose(s.scale[0], 3 * math.sqrt(a.var_p[0]), rtol=1e-12)
    # the squared difference is unchanged by the shift, so its estimate is a.h2[sq_diff] exactly
    assert np.isclose(s.var_a[0, 0], a.h2[0, 0], rtol=1e-12)
    # var_p over members: the planted total 1.0
    assert abs(a.var_p[0] - 1.0) < 4 * a.var_p_se[0]


def test_intercepts_and_covariances():
    d = data()
    res = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], strata=d['anc'], traits=d['names'])
    t = 1
    ok = res.pairs_used[:, t]
    for s, lab in enumerate(res.strata):
        m = ok & (d['anc'] == lab)
        prod = d['y1'][m, t] * d['y2'][m, t]
        assert np.isclose(res.intercept[t, 2, s], prod.mean(), rtol=1e-12)
        assert np.isclose(res.intercept[t, 0, s], ((d['y1'][m, t] - d['y2'][m, t]) ** 2).mean(), rtol=1e-12)
        assert np.isclose(res.stratum_mean_pi[t, s], d['pi'][m].mean(), rtol=1e-12)
        assert np.isclose(res.intercept_at_zero[t, 2, s], prod.mean() - res.var_a[t, 2] * d['pi'][m].mean(), rtol=1e-10)
    assert np.allclose(np.sqrt(np.diag(res.var_a_cov[t])), res.var_a_se[t], rtol=1e-12)
    assert np.allclose(np.sqrt(np.diag(res.cov_traits)), res.var_a_se[:, 3], rtol=1e-12)
    assert res.cov_traits.shape == (3, 3) and res.n_families[t] > 1000 and res.n_blocks_used[t] == 100
    # the stratum with one pair has an intercept and no standard error
    s1 = res.strata.index('SAS')
    assert res.stratum_n[t, s1] == 1 and np.isnan(res.intercept_se[t, 0, s1])


def test_result_api():
    d = data()
    one = relreg.fit(d['pi'], d['y1'][:, 0], d['y2'][:, 0], family=d['fam'])
    names = [e.name for e in one.table()]
    for want in ('var_a', 'var_a[sq_diff]', 'var_a[sq_sum]', 'var_a[cross_product]', 'var_p', 'h2', 'h2[sq_diff]',
                 'pair_r', 'intercept[sq_diff:all]', 'intercept[cross_product:all]'):
        assert want in names, (want, names)
    assert one.get('var_a').estimate == one.var_a[0, 3] and one.get('var_a', 'sq_sum').se == one.var_a_se[0, 1]
    many = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], strata=d['anc'], traits=d['names'])
    assert many.get('var_a', traits='bmi').estimate == many.var_a[1, 3]
    assert many.get('intercept', 'sq_sum:EUR', 'income').estimate == many.intercept[2, 1, many.strata.index('EUR')]
    dd = many.to_dict()
    json.dumps(dd)
    assert 'loo_var_a' not in dd and 'block' not in dd and 'estimate.var_a(height)' in dd
    assert many.loo_var_a.shape == (3, 4, 100) and many.pairs_used.shape == (len(d['pi']), 3)
    assert many.trait_index('income') == 2
    bs = relreg.by_stratum(d['pi'], d['flag'], d['y1'], d['y2'], d['fam'], traits=d['names'])
    json.dumps(bs.to_dict())
    assert bs.get('difference', 'combined', 'bmi').estimate == bs.difference[1, 3]
    st = relreg.sharing_gap(d['pi'], d['flag'], d['fam'])
    assert 'gap' in st and st.frame().shape == (4, 4) and set(st.as_dict()) == {'gap', 'z', 'share', 'slope'}
    json.dumps(st.to_dict())
    # relationship classes: diagnostics and offsets
    r = relreg.fit(d['pi'], d['y1'][:, 0], d['y2'][:, 0], family=d['fam'], relationship='full_sibling', expected=0.5)
    off = r.get('offset', 'full_sibling')
    assert np.isclose(off.estimate, np.nanmean(d['pi']) - 0.5) and off.se > 0
    assert np.allclose(r.var_a, one.var_a, rtol=1e-12)          # one class: the same fit
    sb = relreg.sharing_by_class(d['pi'], 'full_sibling', expected=0.5, family=d['fam'])
    assert np.isclose(sb['offset[full_sibling]'][0], off.estimate) and np.isclose(sb['offset[full_sibling]'][1], off.se)


def test_blocks_options():
    d = data()
    base = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], traits=d['names'])
    c = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], blocks='contiguous', n_blocks=50, traits=d['names'])
    g = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], blocks=d['fam'] % 20, traits=d['names'])
    a = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], cluster=d['lab1'], traits=d['names'])
    for r in (c, g, a):                                        # point estimates do not depend on the blocks
        assert np.allclose(r.var_a[:, :3], base.var_a[:, :3], rtol=1e-12)
    assert c.n_blocks == 50 and g.n_blocks == 20 and a.n_blocks == 100
    assert not np.allclose(a.var_a_se, base.var_a_se)
    g2 = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], blocks=d['fam'] % 20, n_blocks=25, traits=d['names'])
    assert g2.n_blocks == 20 and g2.loo_var_a.shape[2] == 20      # given blocks: n_blocks is ignored
    np.testing.assert_allclose(g2.var_a_se, g.var_a_se, rtol=1e-12)
    gap = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], blocks=(d['fam'] % 20) * 5 + 2, traits=d['names'])
    assert gap.n_blocks == 20
    np.testing.assert_allclose(gap.var_a_se, g.var_a_se, rtol=1e-12)
    with pytest.raises(ValueError, match='two blocks'):
        relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], blocks=np.zeros(len(d['fam']), dtype=int), traits=d['names'])
    # each pair its own unit when no labels are given
    r = relreg.fit(d['pi'], d['y1'][:, 0], d['y2'][:, 0])
    assert any('own jackknife unit' in m for m in r.messages) and np.isclose(r.var_a[0, 0], base.var_a[0, 0])


def test_by_stratum_options():
    """standardize=True scales on all pairs before the split (the three fits share units), and a
    per-pair relationship is split with the pairs."""
    d = data()
    flag = d['flag'].copy()
    flag[:50] = np.nan
    a = relreg.by_stratum(d['pi'], flag, d['y1'], d['y2'], d['fam'], strata=d['anc'], traits=d['names'], standardize=True)
    m = np.isfinite(flag)
    f = relreg.fit(d['pi'][m], d['y1'][m], d['y2'][m], family=d['fam'][m], strata=d['anc'][m], traits=d['names'], standardize=True)
    assert np.allclose(a.fits['all pairs'].var_a, f.var_a, rtol=1e-12) and np.allclose(a.fits['all pairs'].var_p, 1.0)
    assert np.allclose(a.fits['flag 1'].scale, f.scale) and not np.allclose(a.fits['flag 1'].var_p, 1.0)
    rel = np.where(d['fam'] % 2, 'x', 'y')
    b = relreg.by_stratum(d['pi'], flag, d['y1'], d['y2'], d['fam'], relationship=rel, traits=d['names'])
    g = relreg.fit(d['pi'][flag == 0], d['y1'][flag == 0], d['y2'][flag == 0], family=d['fam'][flag == 0],
                   relationship=rel[flag == 0], traits=d['names'])
    assert np.allclose(b.fits['flag 0'].var_a, g.var_a, rtol=1e-12) and b.fits['flag 0'].relationship == g.relationship


def test_edge_cases():
    d = data()
    pi, y1, y2, fam = d['pi'], d['y1'], d['y2'], d['fam']
    # fewer pairs than min_pairs: NaN estimates and a message, no error
    r = relreg.fit(pi[:150], y1[:150, 0], y2[:150, 0], family=fam[:150])
    assert np.isnan(r.var_a).all() and any('no estimate' in m for m in r.messages)
    # an all-NaN trait among others
    Y1 = y1.copy()
    Y1[:, 1] = np.nan
    r = relreg.fit(pi, Y1, y2, family=fam, traits=d['names'])
    assert np.isnan(r.var_a[1]).all() and np.isfinite(r.var_a[0]).all() and r.n_pairs[1] == 0
    json.dumps(r.to_dict())
    # a stratum with one pair contributes nothing to the slopes
    keep = d['anc'] != 'SAS'
    a = relreg.fit(pi, y1, y2, family=fam, strata=d['anc'], traits=d['names'])
    b = relreg.fit(pi[keep], y1[keep], y2[keep], family=fam[keep], strata=d['anc'][keep], traits=d['names'])
    assert np.allclose(a.var_a, b.var_a, rtol=1e-12) and np.allclose(a.loo_var_a, b.loo_var_a, rtol=1e-12)
    assert any('single pair' in m for m in a.messages)
    # missing stratum labels: those pairs are left out
    anc = d['anc'].copy()
    anc[:10] = None
    r = relreg.fit(pi, y1, y2, family=fam, strata=anc, traits=d['names'])
    assert any('no stratum' in m for m in r.messages) and r.n_pairs[0] < a.n_pairs[0]
    # constant sharing: an error
    try:
        relreg.fit(np.full(len(pi), 0.5), y1, y2, family=fam)
    except ValueError as e:
        assert 'does not vary' in str(e)
    else:
        raise AssertionError('constant sharing accepted')


def test_input_errors():
    d = data()
    pi, y1, y2, fam = d['pi'], d['y1'], d['y2'], d['fam']
    bad = [
        (dict(y1=y1[:, :2]), 'same shape'),
        (dict(y1=y1[:10], y2=y2[:10]), 'one row per pair'),
        (dict(family=fam[:10]), 'family must have one label'),
        (dict(traits=['a', 'b']), 'name each'),
        (dict(traits=['a', 'a', 'b']), 'distinct'),
        (dict(blocks='random'), "'hash' or 'contiguous'"),
        (dict(blocks=np.full(len(pi), -1)), 'non-negative'),
        (dict(blocks=fam % 20, n_blocks=10), 'must exceed'),
        (dict(n_blocks=1), 'at least 2'),
        (dict(expected=0.5), 'relationship='),
        (dict(relationship=np.where(fam % 2, 'a', 'b'), expected=0.5), '{class: value}'),
        (dict(min_pairs=-1), 'min_pairs'),
        (dict(pi=pi[:, None]), 'pi must be'),
    ]
    for opts, what in bad:
        args = dict(pi=pi, y1=y1, y2=y2)
        args.update({k: opts.pop(k) for k in ('pi', 'y1', 'y2') if k in opts})
        try:
            relreg.fit(args['pi'], args['y1'], args['y2'], **dict(dict(family=fam), **opts))
        except ValueError as e:
            assert what in str(e), (what, str(e))
        else:
            raise AssertionError('accepted: ' + what)


if __name__ == '__main__':
    ref_.run_as_script(globals())
