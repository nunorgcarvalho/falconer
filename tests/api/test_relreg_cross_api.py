#!/usr/bin/env python3
"""falconer.relreg, second part: two or more traits (fit_cross), several relationship types
(fit_by_reltype, fit_cross_by_reltype, pool), strata with several levels (by_stratum), moderated
regression (gxe) and the utilities that go with them.

Checks (simulated data only):
  * equivalence with the PI's round-2 extension package (not in this repository; see
    data/README_relreg_reference.md), one case per package function, on pairs with strata,
    missing values and families shared across relationship types.  Two layers (helpers in
    _relreg_reference.py): test_golden__<function> compares with the package's outputs stored in
    data/relreg_round2_golden.npz and always runs; test_live__<function> runs the package itself
    from $FALCONER_SIBREG_REF_ROUND2 and is skipped when that is unset.  Tolerance rtol 1e-10
    (single-precision project_out_of_matrix: 1e-5);
  * the planted answers of the package's check_extension.py, recovered through falconer;
  * calibration over replicate simulations with segregating haplotypes: an unbiased genetic
    covariance with a jackknife SE close to the SD of the estimates (two traits in sibships),
    and the same for V_A pooled over siblings and first cousins of one extended family;
  * consistency (fit_cross's diagonal is fit to the last bit, symmetric matrices, pooling one reltype
    gives its fit), the result API, input errors.

    python3 tests/api/test_relreg_cross_api.py        (or: pytest tests/api)
"""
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

import _relreg_reference as ref_  # noqa: E402
import test_relreg_api as base  # noqa: E402
from falconer import grm, relreg  # noqa: E402

ROUND = 2
_DATA = {}
PAIRS = ((0, 1), (0, 2), (1, 2))


# ---------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------

def data():
    """Round 1's equivalence data (about 4,000 sibling pairs, three traits with missing values,
    four ancestry strata), plus two moderators with a few missing values and a three-level
    stratum."""
    if 'eq' not in _DATA:
        d = dict(base.data())
        rng = np.random.default_rng(21)
        n = len(d['pi'])
        age = rng.uniform(4.0, 7.0, n)
        gap = 0.4 * np.abs(rng.standard_normal(n))
        gap[rng.random(n) < 0.02] = np.nan
        band = np.array(['young', 'middle', 'old'], dtype=object)[rng.integers(0, 3, n)]
        band[rng.random(n) < 0.02] = None
        d.update(mods={'age': age, 'gap': gap}, band=band)
        _DATA['eq'] = d
    return _DATA['eq']


def _degree(reltype):
    return np.array([k if k is None else str(k).partition(',')[0] for k in reltype], dtype=object)


def simulate_pairs(rng, pi, var_g, var_c=None, var_e=None):
    """Pair values for T traits: y_t = g_t + c_t + e_t per relative, with
    cov(g_1, g_2) = pi var_g (between relatives; var_g is the genetic covariance matrix of the
    traits), c shared by the two relatives (covariance matrix var_c) and e their own (var_e).
    var_c may vary per pair: pass (n, T, T).  Returns (y1, y2), each (n, T)."""
    n = len(pi)
    var_g = np.atleast_2d(var_g)
    T = var_g.shape[0]
    zero = np.zeros((T, T))

    def draw(cov):
        cov = np.broadcast_to(cov, (n, T, T))
        root = np.linalg.cholesky(cov + 1e-12 * np.eye(T))
        return np.einsum('nij,nj->ni', root, rng.standard_normal((n, T)))
    root_pi, root_rest = np.sqrt(pi)[:, None], np.sqrt(1 - pi)[:, None]
    common = draw(var_g)
    shared = draw(zero if var_c is None else var_c)
    y = []
    for _ in range(2):
        own = draw(zero if var_e is None else var_e)
        y.append(root_pi * common + root_rest * draw(var_g) + shared + own)
    return y[0], y[1]


def _sharing(rng, mean, sd, size, low=0.01, high=0.9):
    return np.clip(mean + sd * rng.standard_normal(size), low, high)


def reltypes_data():
    """Pairs of three degrees (full siblings, second and third degree), the latter two split
    by age gap into relationship types; family labels shared across them; two strata; two traits with a
    genetic covariance and a few missing values; an age moderator."""
    if 'reltypes' in _DATA:
        return _DATA['reltypes']
    rng = np.random.default_rng(31)
    #            degree            pairs  E[pi]  sd(pi)  shared env. of trait y
    degrees = (('full siblings', 3000, 0.5, 0.037, 0.2),
               ('second degree', 2500, 0.25, 0.026, 0.05),
               ('third degree', 6000, 0.125, 0.021, 0.0))
    deg, pi, c = [], [], []
    for name, m, mean, sd, cvar in degrees:
        deg += [name] * m
        pi.append(_sharing(rng, mean, sd, m))
        c.append(np.full(m, cvar))
    deg, pi, c = np.array(deg, dtype=object), np.concatenate(pi), np.concatenate(c)
    n = len(pi)
    far = np.abs(9 * rng.standard_normal(n)) >= 10
    reltype = np.array([d if d == 'full siblings' else d + (', far in age' if f else ', near in age')
                        for d, f in zip(deg, far)], dtype=object)
    var_c = np.zeros((n, 2, 2))
    var_c[:, 0, 0] = c
    y1, y2 = simulate_pairs(rng, pi, [[0.5, 0.25], [0.25, 0.5]], var_c,
                            np.stack([np.diag([0.5, 0.5])] * n) - var_c)
    y1[rng.random(n) < 0.03, 0] = np.nan
    y2[rng.random(n) < 0.03, 1] = np.nan
    _DATA['reltypes'] = dict(pi=pi, y1=y1[:, 0], y2=y2[:, 0], z1=y1[:, 1], z2=y2[:, 1], fam=rng.integers(0, 6000, n),
                             reltype=reltype, degree=_degree(reltype), grp=np.where(rng.random(n) < 0.5, 'A', 'B').astype(object),
                             mods={'age': rng.uniform(4.0, 7.0, n)})
    return _DATA['reltypes']


def _cross():
    if 'cross' not in _DATA:
        d = data()
        _DATA['cross'] = relreg.fit_cross(d['pi'], d['y1'], d['y2'], family=d['fam'], strata=d['anc'], traits=d['names'])
    return _DATA['cross']


def _cross_plain():
    if 'cross_plain' not in _DATA:
        d = data()
        _DATA['cross_plain'] = relreg.fit_cross(d['pi'], d['y1'], d['y2'], family=d['fam'], traits=d['names'])
    return _DATA['cross_plain']


def _traits_dict():
    d = data()
    return {name: (d['y1'][:, t], d['y2'][:, t]) for t, name in enumerate(d['names'])}


# ---------------------------------------------------------------------------------------------
# equivalence: CASES = {package function: (ours, ref)}
# ---------------------------------------------------------------------------------------------

def ours_cross_regression():
    d, c, plain = data(), _cross(), _cross_plain()
    out = {}
    for i, j in PAIRS:
        k = 't%d%d' % (i, j)
        out[k] = [c.cov_a[i, j, 3], c.cov_a_se[i, j, 3], c.cov_a[i, j, 1], c.cov_a[i, j, 0], c.n_pairs[i, j], c.cross_cov[i, j],
                  plain.r_p[i, j]]
        out[k + '_loo'] = c.loo_cov_a[i, j, 3]
        out[k + '_loo_cross'] = c.loo_cross_cov[i, j]
    few = relreg.fit_cross(d['pi'][:150], d['y1'][:150], d['y2'][:150], family=d['fam'][:150])
    out['too_few'] = [few.cov_a[0, 1, 3], few.cov_a_se[0, 1, 3], few.n_pairs[0, 1]]
    return out


def ref_cross_regression(P):
    d = data()
    out = {}
    for i, j in PAIRS:
        k = 't%d%d' % (i, j)
        r = P.RR.cross_regression(d['pi'], d['y1'][:, i], d['y2'][:, i], d['y1'][:, j], d['y2'][:, j], d['fam'], d['anc'])
        out[k] = [r['g'], r['se'], r['g_sums'], r['g_differences'], r['n_pairs'], r['cross_covariance'], r['r_within']]
        out[k + '_loo'] = r['loo']
        out[k + '_loo_cross'] = r['loo_cross']
    r = P.RR.cross_regression(d['pi'][:150], d['y1'][:150, 0], d['y2'][:150, 0], d['y1'][:150, 1], d['y2'][:150, 1],
                              d['fam'][:150])
    out['too_few'] = [r['g'], r['se'], r['n_pairs']]
    return out


def ours_cross_trait_table():
    c = _cross()
    out = {}
    for i, j in PAIRS:
        k = 't%d%d' % (i, j)
        g, se = c.cov_a[i, j, 3], c.cov_a_se[i, j, 3]
        out[k] = [c.n_pairs[i, j], g, se, g / se, c.cross_cov[i, j], 2 * c.cross_cov[i, j], c.shared[i, j]]
        out[k + '_loo'] = np.stack([c.loo_cov_a[i, j, 3], 2 * c.loo_cross_cov[i, j], c.loo_shared[i, j]])
    return out


def ref_cross_trait_table(P):
    d = data()
    table, loo = P.U.cross_trait_table(d['pi'], _traits_dict(), d['fam'], group=d['anc'])
    out = {}
    for (i, j), (_, row) in zip(PAIRS, table.iterrows()):
        a, b = d['names'][i], d['names'][j]
        assert (row.trait_a, row.trait_b) == (a, b)
        k = 't%d%d' % (i, j)
        out[k] = [row.n_pairs, row.g, row.se, row.z, row.cross_relatives, row.naive, row.shared]
        out[k + '_loo'] = np.stack([loo['g'][(a, b)], loo['naive'][(a, b)], loo['shared'][(a, b)]])
    return out


def ours_single_trait_table():
    c = _cross()
    out = {}
    for t in range(3):
        mp = c.mean_pi[t, t]
        out['t%d' % t] = [c.n_pairs[t, t], c.cov_a[t, t, 3], c.cov_a_se[t, t, 3], c.cov_a[t, t, 0], c.cov_a[t, t, 1],
                          c.cross_r[t, t], c.cross_r[t, t] - c.cov_a[t, t, 3] * mp]
        out['t%d_loo' % t] = c.loo_cov_a[t, t, 3]
    return out


def ref_single_trait_table(P):
    d = data()
    table, loo = P.U.single_trait_table(d['pi'], _traits_dict(), d['fam'], group=d['anc'])
    out = {}
    for t, (_, row) in enumerate(table.iterrows()):
        out['t%d' % t] = [row.n_pairs, row.h2, row.se, row.h2_differences, row.h2_sums, row.relatives_r, row.shared]
        out['t%d_loo' % t] = loo[d['names'][t]]
    return out


def ours_genetic_correlation():
    d, c = data(), _cross()
    hi = relreg.fit_cross(d['pi'], d['y1'], d['y2'], family=d['fam'], strata=d['anc'], traits=d['names'], least=0.4)
    out = {}
    for i, j in PAIRS:
        k = 't%d%d' % (i, j)
        out[k] = [c.rg[i, j, 3], c.rg_se[i, j, 3], hi.rg[i, j, 3], hi.rg_se[i, j, 3]]
        rg, se, loo = relreg.genetic_correlation(c.cov_a[i, j, 3], c.cov_a[i, i, 3], c.cov_a[j, j, 3], c.loo_cov_a[i, j, 3],
                                                 c.loo_cov_a[i, i, 3], c.loo_cov_a[j, j, 3], least=0.4)
        out[k + '_util'] = [rg, se]
    return out


def ref_genetic_correlation(P):
    d = data()
    h = {t: P.U.ibd_regression(d['pi'], d['y1'][:, t], d['y2'][:, t], d['fam'], group=d['anc']) for t in range(3)}
    out = {}
    for i, j in PAIRS:
        k = 't%d%d' % (i, j)
        r = P.RR.cross_regression(d['pi'], d['y1'][:, i], d['y2'][:, i], d['y1'][:, j], d['y2'][:, j], d['fam'], d['anc'])
        args = (r['g'], h[i]['h2'], h[j]['h2'], r['loo'], h[i]['loo'], h[j]['loo'])
        out[k] = list(P.RR.genetic_correlation(*args)) + list(P.RR.genetic_correlation(*args, least=0.4))
        out[k + '_util'] = list(P.RR.genetic_correlation(*args, least=0.4))
    return out


def _ratio_inputs():
    rng = np.random.default_rng(41)
    lt, lb = rng.normal(1, 0.1, 50), rng.normal(2, 0.1, 50)
    lb[3] = 0.0
    lt[7] = np.nan
    return [(1.1, 2.05, lt, lb), (0.3, 0.0, lt, lb), (np.nan, 1.0, lt, lb), (-0.4, 1.5, lt, lb)]


def ours_ratio_jackknife():
    return {'case%d' % k: list(relreg.ratio_jackknife(*a)[:2]) for k, a in enumerate(_ratio_inputs())}


def ref_ratio_jackknife(P):
    return {'case%d' % k: list(P.RR.ratio_jackknife(*a)) for k, a in enumerate(_ratio_inputs())}


def _meta_inputs():
    rng = np.random.default_rng(42)
    loos = [rng.normal(v, 0.05, 40) for v in (0.5, 0.4, 0.7, 0.2)]
    loos[1][5] = np.nan
    return [([0.5, 0.4, 0.7, 0.2], [0.1, 0.2, 0.15, 0.3], loos), ([0.5, np.nan, 0.7, 0.2], [0.1, 0.2, 0.0, np.nan], loos),
            ([np.nan, 1.0], [0.1, 0.0], None), ([0.3, 0.6], [0.2, 0.1], None)]


def ours_fixed_effect_meta():
    out = {}
    for k, (e, s, lo) in enumerate(_meta_inputs()):
        m = relreg.fixed_effect_meta(e, s, lo)
        out['case%d' % k] = [m['estimate'], m['se'], m['n_groups'], m['se_jackknife']]
        if m['loo'] is not None:
            out['case%d_loo' % k] = m['loo']
    return out


def ref_fixed_effect_meta(P):
    out = {}
    for k, (e, s, lo) in enumerate(_meta_inputs()):
        m = P.RR.fixed_effect_meta(e, s, lo)
        out['case%d' % k] = [m['estimate'], m['se'], m['n_groups'], m['se_jackknife']]
        if m['loo'] is not None:
            out['case%d_loo' % k] = m['loo']
    return out


def ours_expected_se():
    return {'se': [relreg.expected_se(n, sd, r) for n, sd, r in ((19291, 0.037, 0.4), (60000, 0.021, 0.06), (0, 0.03, 0.2))]}


def ref_expected_se(P):
    return {'se': [P.U.expected_se(n, sd, r) for n, sd, r in ((19291, 0.037, 0.4), (60000, 0.021, 0.06), (0, 0.03, 0.2))]}


def _ids():
    rng = np.random.default_rng(43)
    a = np.array(['p%d' % v for v in rng.integers(0, 600, 900)], dtype=object)
    b = np.array(['p%d' % v for v in rng.integers(0, 600, 900)], dtype=object)
    return [(a, b), (rng.integers(0, 50, 30), rng.integers(0, 50, 30)), (np.array(['k1', 'k2', 'k5', 'k3', 'k9', 'k4']), np.array(['k2', 'k6', 'k1', 'k8', 'k3', 'k7']))]


def ours_connected_families():
    return {'case%d' % k: relreg.connected_families(a, b) for k, (a, b) in enumerate(_ids())}


def ref_connected_families(P):
    return {'case%d' % k: P.U.connected_families(a, b) for k, (a, b) in enumerate(_ids())}


def _by_reltype():
    if 'bk' not in _DATA:
        k = reltypes_data()
        _DATA['bk'] = relreg.fit_by_reltype(k['pi'], k['y1'], k['y2'], k['reltype'], groups=k['degree'], reference='full siblings',
                                         family=k['fam'], strata=k['grp'])
    return _DATA['bk']


def ours_pooled_regression():
    res = _by_reltype()
    s = res.set_index('all')
    e, se, lo = res.estimate['var_a'][s][0], res.se['var_a'][s][0], res.loo['var_a'][s][0]
    return {'value': [e[3], se[3], res.n_reltypes['var_a'][s][0, 3], res.n_pairs[s][0], e[1], se[1], e[0], se[0]],
            'loo': lo[3], 'loo_sums': lo[1], 'loo_differences': lo[0]}


def ref_pooled_regression(P):
    k = reltypes_data()
    r = P.RR.pooled_regression(k['pi'], k['y1'], k['y2'], k['fam'], k['reltype'], group=k['grp'])
    return {'value': [r['h2'], r['se'], r['n_kinds'], r['n_pairs'], r['h2_sums'], r['se_sums'], r['h2_differences'],
                      r['se_differences']], 'loo': r['loo'], 'loo_sums': r['loo_sums'], 'loo_differences': r['loo_differences']}


_DEGREES = ('full siblings', 'second degree', 'third degree')


def ours_by_degree():
    res = _by_reltype()
    out = {}
    for name in _DEGREES + ('all',):
        s = res.set_index(name)
        out[name] = [res.estimate['var_a'][s][0, 3], res.se['var_a'][s][0, 3], res.estimate['var_a'][s][0, 0],
                     res.estimate['var_a'][s][0, 1], res.n_pairs[s][0], res.n_reltypes['var_a'][s][0, 3]]
        out[name + '_loo'] = res.loo['var_a'][s][0, 3]
    for name in _DEGREES[1:]:              # the package reports reference minus set
        s = res.set_index(name)
        out['minus ' + name] = [-res.difference['var_a'][s][0, 3], res.difference_se['var_a'][s][0, 3]]
        out['minus %s_loo' % name] = -res.loo_difference['var_a'][s][0, 3]
    return out


def ref_by_degree(P):
    k = reltypes_data()
    table, loo = P.U.by_degree(k['pi'], k['y1'], k['y2'], k['fam'], k['reltype'], group=k['grp'])
    rows = table.set_index('row')
    out = {}
    for name in _DEGREES + ('all',):
        lab = 'all relatives' if name == 'all' else name
        r = rows.loc[lab]
        out[name] = [r.h2, r.se, r.h2_differences, r.h2_sums, r.n_pairs, r.n_kinds]
        out[name + '_loo'] = loo[lab]
    for name in _DEGREES[1:]:
        lab = 'full siblings minus ' + name
        out['minus ' + name] = [rows.loc[lab, 'h2'], rows.loc[lab, 'se']]
        out['minus %s_loo' % name] = loo[lab]
    return out


def ours_pooled_cross_regression():
    k = reltypes_data()
    Y1, Y2 = np.column_stack([k['y1'], k['z1']]), np.column_stack([k['y2'], k['z2']])
    res = relreg.fit_cross_by_reltype(k['pi'], Y1, Y2, k['reltype'], family=k['fam'], strata=k['grp'])
    plain = relreg.fit_cross(k['pi'], Y1, Y2, family=k['fam'])
    s = res.set_index('all')
    return {'value': [res.estimate['cov_a'][s][0, 1, 3], res.se['cov_a'][s][0, 1, 3], res.n_reltypes['cov_a'][s][0, 1, 3],
                      plain.r_p[0, 1]], 'loo': res.loo['cov_a'][s][0, 1, 3]}


def ref_pooled_cross_regression(P):
    k = reltypes_data()
    r = P.RR.pooled_cross_regression(k['pi'], k['y1'], k['y2'], k['z1'], k['z2'], k['fam'], k['reltype'], group=k['grp'])
    return {'value': [r['g'], r['se'], r['n_kinds'], r['r_within']], 'loo': r['loo']}


def ours_moderated_regression():
    d = data()
    m = relreg.gxe(d['pi'], d['y1'], d['y2'], d['mods'], family=d['fam'], strata=d['anc'], traits=d['names'],
                         min_pairs=200)
    out = {}
    for t in range(3):
        k = 't%d' % t
        out[k] = [m.var_a[t, 3], m.var_a_se[t, 3], m.n_pairs[t], m.var_a[t, 1], m.var_a[t, 0]]
        for q, name in enumerate(m.moderators):
            tr, se = m.trend[t, q, 3], m.trend_se[t, q, 3]
            out[k + '_' + name] = [tr, se, tr / se, m.trend[t, q, 1], m.trend[t, q, 0]]
            out[k + '_' + name + '_loo'] = m.loo_trend[t, q, 3]
        out[k + '_loo'] = m.loo_var_a[t, 3]
    return out


def ref_moderated_regression(P):
    d = data()
    out = {}
    for t in range(3):
        k = 't%d' % t
        r = P.U.moderated_regression(d['pi'], d['y1'][:, t], d['y2'][:, t], d['fam'], d['mods'], group=d['anc'], min_pairs=200)
        hv = r['halves']
        out[k] = [r['h2'], r['se'], r['n_pairs'], hv['sums']['h2'], hv['differences']['h2']]
        for name in d['mods']:
            tr = r['trends'][name]
            out[k + '_' + name] = [tr['estimate'], tr['se'], tr['z'], hv['sums']['trends'][name], hv['differences']['trends'][name]]
            out[k + '_' + name + '_loo'] = r['loo_trends'][name]
        out[k + '_loo'] = r['loo']
    return out


def ours_moderated_by_kind():
    k = reltypes_data()
    fits = {}
    for kd in ('full siblings', 'second degree', 'third degree'):
        m = k['degree'] == kd
        fits[kd] = relreg.gxe(k['pi'][m], k['y1'][m], k['y2'][m], {'age': k['mods']['age'][m]}, family=k['fam'][m],
                                    strata=k['grp'][m])
    res = relreg.pool(fits)
    out = {}
    for kd, f in fits.items():
        out[kd] = [f.n_pairs[0], f.var_a[0, 3], f.var_a_se[0, 3], f.trend[0, 0, 3], f.trend_se[0, 0, 3]]
    s = res.set_index('all')
    tr, tse = res.estimate['trend'][s][0, 0, 3], res.se['trend'][s][0, 0, 3]
    out['combined'] = [res.estimate['var_a'][s][0, 3], res.se['var_a'][s][0, 3], tr, tse, tr / tse]
    out['combined_loo'] = res.loo['var_a'][s][0, 3]
    out['combined_loo_trend'] = res.loo['trend'][s][0, 0, 3]
    return out


def ref_moderated_by_kind(P):
    k = reltypes_data()
    table, comb = P.U.moderated_by_kind(k['pi'], k['y1'], k['y2'], k['fam'], k['degree'], k['mods'], group=k['grp'])
    out = {}
    for _, row in table.iterrows():
        out[row.kind] = [row.n_pairs, row.h2, row.se, row['trend: age'], row['se: age']]
    t = comb['trends']['age']
    out['combined'] = [comb['h2'], comb['se'], t['estimate'], t['se'], t['z']]
    out['combined_loo'] = comb['loo']
    out['combined_loo_trend'] = comb['loo_trends']['age']
    return out


def ours_regression_by_stratum():
    d = data()
    r = relreg.by_stratum(d['pi'], d['band'], d['y1'], d['y2'], d['fam'], reference='middle', strata=d['anc'],
                          traits=d['names'], min_pairs=100)
    out = {}
    for t in range(3):
        for lev in r.levels:
            f, k = r.fits[lev], r.levels.index(lev)
            used = np.zeros(len(d['pi']), dtype=bool)
            used[np.flatnonzero(d['band'] == lev)] = f.pairs_used[:, t]
            out['t%d_%s' % (t, lev)] = [f.n_pairs[t], f.sd_pi[t], f.pair_r[t], f.var_a[t, 3], f.var_a_se[t, 3],
                                        f.pair_r[t] - f.var_a[t, 3] * d['pi'][used].mean(), r.contrast[k, t, 3],
                                        r.contrast_se[k, t, 3]]
            out['t%d_%s_loo' % (t, lev)] = f.loo_var_a[t, 3]
    return out


def ref_regression_by_stratum(P):
    d = data()
    out = {}
    for t in range(3):
        table, loo = P.U.regression_by_stratum(d['pi'], d['y1'][:, t], d['y2'][:, t], d['fam'], d['band'], reference='middle',
                                               group=d['anc'], min_pairs=100)
        for _, row in table.iterrows():
            out['t%d_%s' % (t, row.stratum)] = [row.n_pairs, row.sd_sharing, row.relatives_r, row.h2, row.se, row.shared,
                                                row.minus_reference, row.se_difference]
            out['t%d_%s_loo' % (t, row.stratum)] = loo[row.stratum]
    return out


_BLOCK = ['height', ('bmi', -1), 'income']


def ours_block_composite():
    b = relreg.block_composite(_cross(), _BLOCK)
    return {'value': [b['sum_var_a'][0], b['sum_var_a'][1], b['twice_sum_cov_a'][0], b['twice_sum_cov_a'][1],
                      b['mean_cov_a'][0], b['mean_cov_a'][1], b['var_a_of_sum'][0], b['var_a_of_sum'][1],
                      b['share_from_covariance'][0], b.extra['k']]}


def ref_block_composite(P):
    d = data()
    single, single_loo = P.U.single_trait_table(d['pi'], _traits_dict(), d['fam'], group=d['anc'])
    table, loo = P.U.cross_trait_table(d['pi'], _traits_dict(), d['fam'], group=d['anc'])
    b = P.U.block_composite(table, loo, single, single_loo, _BLOCK)
    return {'value': [b['sum_of_h2'], b['se_sum'], b['twice_sum_of_g'], b['se_g'], b['mean_g'], b['se_mean_g'], b['total'],
                      b['se_total'], b['share_from_covariance'], b['k']]}


def _slope_inputs():
    d = data()
    rng = np.random.default_rng(44)
    cls = np.array(['both stayed', 'one moved', 'both moved'], dtype=object)[rng.integers(0, 3, len(d['pi']))]
    same = np.where(cls == 'both stayed', rng.random(len(cls)) < 0.9, rng.random(len(cls)) < 0.2).astype(float)
    same += 0.5 * np.nan_to_num(d['pi'] - 0.5)
    return d['pi'], same, cls, d['fam']


def ours_slope_within_and_between():
    s = relreg.slope_within_and_between(*_slope_inputs())
    return {'value': [s['slope[all pairs]'][0], s['slope[all pairs]'][1], s['slope[within strata]'][0],
                      s['slope[within strata]'][1], s['weight[within strata]'][0], s['contribution[within strata]'][0],
                      s['contribution[within strata]'][1], s['contribution[between strata]'][0],
                      s['contribution[between strata]'][1]]}


def ref_slope_within_and_between(P):
    t = P.U.slope_within_and_between(*_slope_inputs()).set_index('part')
    return {'value': [t.loc['all pairs', 'slope'], t.loc['all pairs', 'se'], t.loc['within strata', 'slope'],
                      t.loc['within strata', 'se'], t.loc['within strata', 'weight'], t.loc['within strata', 'contribution'],
                      t.loc['within strata', 'se_contribution'], t.loc['between strata', 'contribution'],
                      t.loc['between strata', 'se_contribution']]}


def _rows_inputs():
    rng = np.random.default_rng(45)
    v = rng.normal(size=40)
    X = np.column_stack([rng.normal(size=40), rng.normal(size=40)])
    loos = [rng.normal(x, 0.1, 60) for x in v]
    v[3], X[5, 1] = np.nan, np.nan
    loos[8][2] = np.nan
    return v, X, loos


def ours_across_rows_regression():
    v, X, loos = _rows_inputs()
    a = relreg.regression_over_estimates(v, X, loos, ['a', 'b'])
    one = relreg.regression_over_estimates(v, X[:, 0], loos, ['slope'])
    return {'two': [a.estimate, a.se], 'one': [one.estimate, one.se], 'n': [a.extra['n_rows']]}


def ref_across_rows_regression(P):
    v, X, loos = _rows_inputs()
    a = P.U.across_rows_regression(v, X, loos, ['a', 'b'])
    one = P.U.across_rows_regression(v, X[:, 0], loos, ['slope'])
    return {'two': [a.estimate.to_numpy(), a.se.to_numpy()], 'one': [one.estimate.to_numpy(), one.se.to_numpy()],
            'n': [a.n_rows.iloc[0]]}


def _matrix():
    rng = np.random.default_rng(46)
    Z = rng.normal(size=(400, 300))
    K = (Z @ Z.T / 300).astype(np.float32)
    C = np.column_stack([rng.normal(size=400), np.ones(400), rng.normal(size=400) + 0.3 * Z[:, 0]])
    return K, C


def ours_project_out_of_matrix():
    K, C = _matrix()
    return {'K': grm.project_covariates(K, C, chunk=128)}


def ref_project_out_of_matrix(P):
    K, C = _matrix()
    return {'K': P.RR.project_out_of_matrix(K, C)}


CASES = {name[len('ours_'):]: (fn, globals()['ref_' + name[len('ours_'):]])
         for name, fn in list(globals().items()) if name.startswith('ours_')}
ref_.make_tests(globals(), CASES, round=ROUND, tolerances={'project_out_of_matrix': (1e-5, 1e-6)})


# ---------------------------------------------------------------------------------------------
# consistency without the package
# ---------------------------------------------------------------------------------------------

def test_fit_cross_diagonal_is_fit():
    """The diagonal of fit_cross is fit to the last bit; matrices are symmetric; the jackknife
    covariance's diagonal is the squared SEs."""
    d, c = data(), _cross()
    f = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], strata=d['anc'], traits=d['names'])
    for t in range(3):
        assert np.array_equal(c.cov_a[t, t], f.var_a[t]) and np.array_equal(c.cov_a_se[t, t], f.var_a_se[t])
        assert np.array_equal(c.loo_cov_a[t, t], f.loo_var_a[t]) and np.array_equal(c.intercept[t, t], f.intercept[t])
        assert np.array_equal(c.h2[t], f.h2[t]) and c.var_p[t] == f.var_p[t] and c.cross_r[t, t] == f.pair_r[t]
        fin = np.isfinite(c.rg[t, t])                 # rg is NaN where that variance is not positive
        assert np.allclose(c.rg[t, t][fin], 1.0) and fin[3] and np.allclose(c.r_p[t, t], 1.0)
        assert np.array_equal(fin, c.cov_a[t, t] > 0)
    for name in ('cov_a', 'rg', 'cov_a_std', 'cov_p', 'r_p', 'cross_r', 'cross_cov', 'shared', 'n_pairs'):
        a = getattr(c, name)
        assert np.array_equal(a, np.swapaxes(a, 0, 1), equal_nan=True), name
    assert np.allclose(c.cov_a[..., 2], (c.cov_a[..., 0] + c.cov_a[..., 1]) / 2, rtol=1e-12)
    names, C = c.jackknife_cov(('var_a', 'cov_a', 'rg'))
    want = np.r_[c.var_a_se[:, 3], [c.cov_a_se[i, j, 3] for i, j in PAIRS], [c.rg_se[i, j, 3] for i, j in PAIRS]]
    assert names[0] == 'var_a(height)' and names[3] == 'cov_a(height,bmi)' and names[6] == 'rg(height,bmi)'
    assert np.allclose(np.sqrt(np.diag(C)), want, rtol=1e-12)
    # the cross-trait engine run on two copies of one trait gives that trait's variance
    y1 = np.column_stack([d['y1'][:, 0], d['y1'][:, 0]])
    y2 = np.column_stack([d['y2'][:, 0], d['y2'][:, 0]])
    two = relreg.fit_cross(d['pi'], y1, y2, family=d['fam'], strata=d['anc'])
    assert np.allclose(two.cov_a[0, 1], f.var_a[0], rtol=1e-12) and np.allclose(two.cross_r[0, 1], f.pair_r[0], rtol=1e-12)
    assert np.allclose(two.rg[0, 1], 1.0, rtol=1e-12) and np.allclose(two.r_p[0, 1], 1.0, rtol=1e-12)


def test_fit_cross_variances_option():
    d = data()
    keep = np.isfinite(d['y1']).all(axis=1) & np.isfinite(d['y2']).all(axis=1)
    args = (d['pi'][keep], d['y1'][keep], d['y2'][keep])
    own = relreg.fit_cross(*args, family=d['fam'][keep], traits=d['names'])
    com = relreg.fit_cross(*args, family=d['fam'][keep], traits=d['names'], variances='common')
    assert own.var_a_common is None and com.var_a_common.shape == (3, 3, 4)
    assert np.allclose(com.rg, own.rg, rtol=1e-12, equal_nan=True)      # no missing values: the same pairs
    full = relreg.fit_cross(d['pi'], d['y1'], d['y2'], family=d['fam'], traits=d['names'], variances='common')
    i, j = 0, 1
    ok = np.isfinite(d['y1'][:, [i, j]]).all(axis=1) & np.isfinite(d['y2'][:, [i, j]]).all(axis=1)
    sub = relreg.fit(d['pi'][ok], d['y1'][ok, i], d['y2'][ok, i], family=d['fam'][ok])
    assert np.allclose(full.var_a_common[i, j], sub.var_a[0], rtol=1e-12)
    assert np.isclose(full.rg[i, j, 3], full.cov_a[i, j, 3] / math.sqrt(full.var_a_common[i, j, 3] * full.var_a_common[j, i, 3]))
    assert 'var_a_common[bmi](height)' in [e.name for e in full.table()]


def test_pool_one_kind_is_its_fit():
    d = data()
    f = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], strata=d['anc'], traits=d['names'])
    res = relreg.pool({'siblings': f})
    assert res.sets == ['siblings', 'all']
    for s in range(2):
        assert np.array_equal(res.estimate['var_a'][s], f.var_a, equal_nan=True)
        assert np.allclose(res.se['var_a'][s], f.var_a_se, rtol=1e-12)
    bk = relreg.fit_by_reltype(d['pi'], d['y1'], d['y2'], np.full(len(d['pi']), 'siblings', dtype=object), family=d['fam'],
                            strata=d['anc'], traits=d['names'])
    assert np.array_equal(bk.fits['siblings'].var_a, f.var_a, equal_nan=True)
    assert np.allclose(bk.difference['var_a'], 0.0) and np.allclose(bk.difference_se['var_a'], 0.0)
    # reltypes on blocks that do not line up are refused
    g = relreg.fit(d['pi'], d['y1'], d['y2'], family=d['fam'], n_blocks=50, traits=d['names'])
    for bad, what in (({'a': f, 'b': g}, 'blocks'), ({'a': f, 'b': _cross()}, 'one type')):
        try:
            relreg.pool(bad)
        except (ValueError, TypeError) as e:
            assert what in str(e), str(e)
        else:
            raise AssertionError('accepted: ' + what)


def test_by_reltype_api():
    res = _by_reltype()
    k = reltypes_data()
    assert res.reference == 'full siblings' and res.sets[-1] == 'all'
    assert set(res.set_reltypes['third degree']) == {'third degree, near in age', 'third degree, far in age'}
    w = res.weights['var_a'][res.set_index('all')][:, 0, 3]
    assert np.isclose(w.sum(), 1.0) and (w >= 0).all()
    names = [e.name for e in res.table()]
    assert 'var_a[all]' in names and 'difference_var_a[third degree minus full siblings]' in names
    assert 'h2[second degree:sq_diff]' in names
    fr = res.frame('var_a')
    assert {'set', 'estimate', 'se', 'difference', 'z_difference'} <= set(fr.columns)
    json.dumps(res.to_dict())
    # standardize scales once on all pairs: every reltype's fit shares one scale
    st = relreg.fit_by_reltype(k['pi'], k['y1'], k['y2'], k['reltype'], family=k['fam'], standardize=True)
    scales = {float(f.scale[0]) for f in st.fits.values()}
    assert len(scales) == 1 and all(f.standardize for f in st.fits.values())


def test_by_stratum_levels():
    """A flag given as two text labels gives the flag result (where the jackknife values are
    finite); K levels give each level minus the reference."""
    d = data()
    lab = np.where(d['flag'] == 1, 'same', 'different').astype(object)
    a = relreg.by_stratum(d['pi'], d['flag'], d['y1'], d['y2'], d['fam'], traits=d['names'])
    b = relreg.by_stratum(d['pi'], lab, d['y1'], d['y2'], d['fam'], traits=d['names'], reference='different')
    assert a.levels == ['flag 1', 'flag 0'] and a.reference == 'flag 0' and b.reference == 'different'
    assert np.allclose(a.difference, b.difference, rtol=1e-12) and np.allclose(a.difference_se, b.difference_se, rtol=1e-12)
    c = relreg.by_stratum(d['pi'], d['band'], d['y1'], d['y2'], d['fam'], traits=d['names'], reference='old')
    assert c.difference is None and c.contrast.shape == (3, 3, 4)
    k = c.levels.index('young')
    assert np.allclose(c.contrast[k], c.fits['young'].var_a - c.fits['old'].var_a)
    assert np.all(c.contrast[c.levels.index('old')] == 0)
    assert c.get('difference', 'young minus old', 'bmi').estimate == c.contrast[k, 1, 3]
    try:
        relreg.class_summary(c, base.CLASSES)
    except ValueError as e:
        assert 'two' in str(e)
    else:
        raise AssertionError('class_summary accepted three levels')


def test_gxe_api():
    d = data()
    m = relreg.gxe(d['pi'], d['y1'], d['y2'], d['mods'], family=d['fam'], traits=d['names'], min_pairs=200)
    assert np.allclose(m.var_a[:, 2], (m.var_a[:, 0] + m.var_a[:, 1]) / 2, rtol=1e-10)
    assert np.allclose(m.trend[..., 2], (m.trend[..., 0] + m.trend[..., 1]) / 2, rtol=1e-10, atol=1e-14)
    assert m.terms == ['age', 'gap', 'sharing', 'sharing x age', 'sharing x gap'] and m.coef.shape == (3, 3, 5)
    assert np.allclose(-m.coef[:, 0, 2] / 2, m.var_a[:, 0])
    assert m.get('trend', 'age', 'bmi').estimate == m.trend[1, 0, 3]
    assert 'coef[sq_sum:sharing x gap](income)' in [e.name for e in m.table()]
    json.dumps(m.to_dict())
    one = relreg.gxe(d['pi'], d['y1'][:, 0], d['y2'][:, 0], {'age': d['mods']['age']}, family=d['fam'])
    assert one.get('var_a').estimate == one.var_a[0, 3]
    for bad, what in ((dict(moderators={}), 'non-empty'), (dict(moderators={'a': np.ones(5)}), 'one value per pair')):
        try:
            relreg.gxe(d['pi'], d['y1'], d['y2'], bad['moderators'], family=d['fam'])
        except ValueError as e:
            assert what in str(e), str(e)
        else:
            raise AssertionError('accepted: ' + what)


def test_fit_cross_api_and_errors():
    d, c = data(), _cross()
    names = [e.name for e in c.table()]
    for want in ('var_a(height)', 'var_a[sq_diff](bmi)', 'h2(income)', 'cov_a(height,bmi)', 'cov_a[sq_sum](bmi,income)',
                 'rg(height,income)', 'rg[cross_product](height,bmi)', 'cov_p(height,bmi)', 'r_p(height,bmi)',
                 'shared(bmi,income)', 'cross_cov(height,bmi)', 'cov_a_std(height,bmi)'):
        assert want in names, want
    assert c.get('rg', traits=('height', 'bmi')).estimate == c.rg[0, 1, 3]
    dd = c.to_dict()
    json.dumps(dd)
    assert 'loo_cov_a' not in dd and c.loo_cov_a.shape == (3, 3, 4, 100) and c.trait_index('bmi') == 1
    sc = relreg.fit_cross(d['pi'], 2 * d['y1'], 2 * d['y2'], family=d['fam'], strata=d['anc'])
    assert np.allclose(sc.cov_a, 4 * c.cov_a, rtol=1e-12, equal_nan=True)
    assert np.allclose(sc.rg, c.rg, rtol=1e-10, equal_nan=True) and np.allclose(sc.cov_a_std, c.cov_a_std, rtol=1e-10, equal_nan=True)
    for kw, what in ((dict(y1=d['y1'][:, 0], y2=d['y2'][:, 0]), 'at least two traits'), (dict(variances='mean'), 'variances')):
        args = dict(y1=d['y1'], y2=d['y2'])
        args.update({k: kw.pop(k) for k in ('y1', 'y2') if k in kw})
        try:
            relreg.fit_cross(d['pi'], args['y1'], args['y2'], family=d['fam'], **kw)
        except ValueError as e:
            assert what in str(e), str(e)
        else:
            raise AssertionError('accepted: ' + what)


def test_project_covariates():
    K, C = _matrix()
    K64 = K.astype(np.float64)
    out = grm.project_covariates(K64.copy(), C)
    X = np.column_stack([np.ones(len(K)), C[:, [0, 2]]])      # C's constant column is dropped
    P = np.eye(len(K)) - X @ np.linalg.solve(X.T @ X, X.T)
    assert np.allclose(out, P @ K64 @ P, atol=1e-10)
    assert np.allclose(grm.project_covariates(out.copy(), C), out, atol=1e-10)
    k32 = K.copy()
    assert grm.project_covariates(k32, C) is k32 and k32.dtype == np.float32


def test_genetic_correlation_both_variances_negative_in_a_block():
    """A deleted block in which both variances are negative must not give a ratio (their
    product is positive, but sqrt(la lb) is meaningless there): the full-sample rg stands in."""
    n = 20
    la, lb, lg = np.full(n, 0.5), np.full(n, 0.6), np.full(n, 0.2)
    la[0] = lb[0] = -0.001
    lg[0] = 0.05
    rg, se, loo = relreg.genetic_correlation(0.2, 0.5, 0.6, lg, la, lb)
    assert loo[0] == rg and se < 1e-12, (loo[0], se)


def test_utilities_edges():
    assert np.isnan(relreg.ratio_jackknife(1.0, 0.0, np.ones(5), np.ones(5))[0])
    rg, se, loo = relreg.genetic_correlation(0.1, -0.2, 0.3, np.ones(5), np.ones(5), np.ones(5))
    assert np.isnan(rg) and np.isnan(se)
    m = relreg.fixed_effect_meta([np.nan], [0.1])
    assert m['n_groups'] == 0 and np.isnan(m['estimate'])
    try:
        relreg.connected_families(np.array(['a', None], dtype=object), np.array(['b', 'c'], dtype=object))
    except ValueError as e:
        assert 'missing' in str(e)
    else:
        raise AssertionError('missing ids accepted')
    r = relreg.regression_over_estimates([1.0, np.nan], [1.0, 2.0], [np.ones(4), np.ones(4)])
    assert np.isnan(r.estimate).all()


# ---------------------------------------------------------------------------------------------
# planted answers of the package's check_extension.py, through falconer
# ---------------------------------------------------------------------------------------------

def _pairs_of_sibs(rng, n, sd=0.037):
    return np.arange(n), _sharing(rng, 0.5, sd, n, 0.35, 0.65)


def test_check_extension_planted_truth():
    """The answers planted by the package's own check script, recovered through falconer on
    data simulated here (same planted values, our simulator)."""
    rng = np.random.default_rng(2026)
    sqrt = math.sqrt

    # (1) five traits in sibling pairs.  A and B: genetic covariance sqrt(0.5 x 0.18) = 0.3 and
    # shared-environment covariance 0.2; D heritable, unrelated to the others; E only shares
    # environment with A (covariance sqrt(0.2 x 0.3)); F pure noise.
    fam, pi = _pairs_of_sibs(rng, 60000)
    names = ['A', 'B', 'D', 'E', 'F']
    gA, gB = sqrt(0.5), sqrt(0.18)
    var_g = np.zeros((5, 5))
    var_g[0, 0], var_g[1, 1], var_g[2, 2] = 0.5, 0.4, 0.5
    var_g[0, 1] = var_g[1, 0] = gA * gB
    load_c = np.array([sqrt(0.2), sqrt(0.2), 0.0, sqrt(0.3), 0.0])
    var_c = np.outer(load_c, load_c)
    var_e = np.diag(1.0 - np.diag(var_g) - np.diag(var_c))
    Y1, Y2 = simulate_pairs(rng, pi, var_g, var_c, var_e)
    c = relreg.fit_cross(pi, Y1, Y2, family=fam, traits=names)
    a, b, e = names.index('A'), names.index('B'), names.index('E')
    assert abs(c.cov_a[a, b, 3] - 0.3) < 4 * c.cov_a_se[a, b, 3]
    assert abs(c.shared[a, b] - 0.2) < 0.1
    assert abs(c.cov_a[a, e, 3]) < 4 * c.cov_a_se[a, e, 3] and abs(c.shared[a, e] - sqrt(0.06)) < 0.1
    upper = list(zip(*np.triu_indices(5, 1)))
    # a population covariance planted at twice the relatives' one: its share reads 1/2
    pop = np.array([0.6 if (i, j) == (a, b) else 0.0 for i, j in upper]) + 0.01 * rng.standard_normal(len(upper))
    reg = relreg.regression_over_estimates([c.cov_a[i, j, 3] for i, j in upper], pop,
                                           [c.loo_cov_a[i, j, 3] for i, j in upper], ['population'])
    slope, slope_se = reg['coef[population]']
    assert abs(slope - 0.5) < 4 * slope_se
    blk = relreg.block_composite(c, ['A', 'B', 'D'])
    assert abs(blk['mean_cov_a'][0] - 0.1) < 4 * blk['mean_cov_a'][1]      # (0.3 + 0 + 0) / 3

    # (2) V_A rising by 0.15 per decade of the pair's mean age, plus an irrelevant age gap
    fam, pi = _pairs_of_sibs(rng, 80000)
    n = len(pi)
    age, gap = rng.uniform(4.0, 7.0, n), np.abs(0.4 * rng.standard_normal(n))
    va = 0.5 + 0.15 * (age - age.mean())
    g1, g2 = simulate_pairs(rng, pi, [[1.0]])
    env = sqrt(0.1) * rng.standard_normal(n)
    y = [np.sqrt(va) * g[:, 0] + env + np.sqrt(0.9 - va) * rng.standard_normal(n) for g in (g1, g2)]
    m = relreg.gxe(pi, y[0], y[1], {'age (decades)': age, 'age gap (decades)': gap}, family=fam)
    t, tse = m.trend[0, 0, 3], m.trend_se[0, 0, 3]
    assert abs(m.var_a[0, 3] - 0.5) < 4 * m.var_a_se[0, 3] and abs(t - 0.15) < 4 * tse and t > 2 * tse
    decade = np.select([age < 5, age < 6], ['40s', '50s'], '60s').astype(object)
    by_age = relreg.by_stratum(pi, decade, y[0], y[1], fam, reference='40s')
    assert by_age.contrast[by_age.levels.index('60s'), 0, 3] > 0

    # (3) a binary trait (moving away) with liability heritability 0.4; then 'same home area'
    # explained partly within and partly between mover classes
    fam, pi = _pairs_of_sibs(rng, 60000)
    n = len(pi)
    l1, l2 = simulate_pairs(rng, pi, [[0.4]], [[0.2]], [[0.4]])
    moved = [(l[:, 0] > 0.5).astype(float) for l in (l1, l2)]
    klass = np.array(['both stayed', 'one moved', 'both moved'], dtype=object)[(moved[0] + moved[1]).astype(int)]
    z = [(v - v.mean()) / v.std() for v in moved]
    obs = relreg.fit(pi, z[0], z[1], family=fam)
    from statistics import NormalDist
    prevalence = float(np.mean(moved))
    unit = NormalDist()
    to_liability = prevalence * (1 - prevalence) / unit.pdf(unit.inv_cdf(1 - prevalence)) ** 2
    assert abs(obs.var_a[0, 3] * to_liability - 0.4) < 4 * obs.var_a_se[0, 3] * to_liability
    p_same = {'both stayed': 0.9, 'one moved': 0.05, 'both moved': 0.3}
    same_area = (rng.random(n) < np.array([p_same[k] for k in klass])).astype(float)
    split = relreg.slope_within_and_between(pi, same_area, klass, fam)
    whole = split['contribution[within strata]'][0] + split['contribution[between strata]'][0]
    assert abs(whole - split['slope[all pairs]'][0]) < 1e-9

    # (4) relatives of three degrees: V_A = 0.5 in each, shared environment 0.2 / 0.05 / 0
    chains = relreg.connected_families(np.array(['p', 'q', 'r', 's', 't']), np.array(['q', 'r', 'u', 't', 'v']))
    assert len(set(chains[:3])) == 1 and len(set(chains[3:])) == 1 and chains[0] != chains[3]
    plan = {'full siblings': (20000, 0.5, 0.037, 0.2), 'second degree': (12000, 0.25, 0.026, 0.05),
            'third degree': (60000, 0.125, 0.021, 0.0)}
    degree = np.concatenate([np.full(v[0], d, dtype=object) for d, v in plan.items()])
    pi = np.concatenate([_sharing(rng, mean, sd, m_) for m_, mean, sd, _ in plan.values()])
    cvar = np.concatenate([np.full(m_, cv) for m_, _, _, cv in plan.values()])
    n = len(pi)
    fam = np.arange(n)
    gap = np.abs(9 * rng.standard_normal(n))
    band = np.select([gap < 10, gap < 20], ['under 10 years apart', '10 to 19 years apart'], '20 or more years apart')
    reltype = np.where(degree == 'full siblings', degree, degree + ', ' + band.astype(object))
    g1, g2 = simulate_pairs(rng, pi, [[1.0]])
    env = rng.standard_normal(n)
    noise = rng.standard_normal((2, n))
    y = [sqrt(0.5) * g[:, 0] + np.sqrt(cvar) * env + np.sqrt(0.5 - cvar) * noise[i] for i, g in enumerate((g1, g2))]
    res = relreg.fit_by_reltype(pi, y[0], y[1], reltype, groups=degree, reference='full siblings', family=fam)
    for name in list(plan) + ['all']:
        k_ = res.set_index(name)
        assert abs(res.estimate['var_a'][k_][0, 3] - 0.5) < 4 * res.se['var_a'][k_][0, 3], name
    assert res.se['var_a'][res.set_index('all')][0, 3] < res.se['var_a'][res.set_index('full siblings')][0, 3]
    k_ = res.set_index('third degree')
    assert abs(res.difference['var_a'][k_][0, 3]) < 4 * res.difference_se['var_a'][k_][0, 3]
    for name, (m_, mean, sd, cv) in plan.items():
        ratio = res.se['var_a'][res.set_index(name)][0, 3] / relreg.expected_se(m_, sd, 0.5 * mean + cv)
        assert 0.6 < ratio < 1.6, (name, ratio)
    # V_A rising by 0.1 per decade of age in every degree, pooled over degrees
    age = rng.uniform(4.0, 7.0, n)
    va = 0.5 + 0.1 * (age - age.mean())
    ya = [np.sqrt(va) * g[:, 0] + np.sqrt(cvar) * env + np.sqrt(1 - va - cvar) * noise[i] for i, g in enumerate((g1, g2))]
    per_degree = {}
    for name in plan:
        sel = degree == name
        per_degree[name] = relreg.gxe(pi[sel], ya[0][sel], ya[1][sel], {'age (decades)': age[sel]}, family=fam[sel])
    comb = relreg.pool(per_degree)
    k_ = comb.set_index('all')
    t, tse = comb.estimate['trend'][k_][0, 0, 3], comb.se['trend'][k_][0, 0, 3]
    assert abs(t - 0.1) < 4 * tse and abs(comb.estimate['var_a'][k_][0, 3] - 0.5) < 4 * comb.se['var_a'][k_][0, 3]
    # averaging a trend with itself returns it, with the same SE
    loo_t = comb.loo['trend'][k_][0, 0, 3]
    mean, se, used = relreg.mean_with_jackknife({'x': loo_t, 'y': loo_t}, {'x': t, 'y': t})
    assert abs(mean - t) < 1e-12 and abs(se - tse) < 1e-9 and used == 2


# ---------------------------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------------------------

def _two_trait_sibships(rng, n_fam, var_a=0.4, rg=0.5, c=0.2, rc=0.3, var_e=0.4, rho_e=0.2, L=100):
    """Sibships of 2 to 4 (every pair), two traits with additive variance var_a each and genetic
    correlation rg (the same segregating segments carry correlated effects), shared environment
    c each with correlation rc, and individual noise var_e with correlation rho_e."""
    M, F = base._founders(n_fam, 4, 0, L), base._founders(n_fam, 4, 1, L)
    e1 = rng.normal(0, math.sqrt(var_a / (2 * L)), (n_fam * 4, L))
    e2 = rg * e1 + math.sqrt(1 - rg ** 2) * rng.normal(0, math.sqrt(var_a / (2 * L)), (n_fam * 4, L))
    eff = np.stack([e1, e2])
    size = rng.choice((2, 3, 4), n_fam)
    kids = [base._child(rng, M, F) for _ in range(4)]

    def pair_noise(var, rho, m):
        a = rng.normal(size=m)
        return math.sqrt(var) * np.column_stack([a, rho * a + math.sqrt(1 - rho ** 2) * rng.normal(size=m)])
    cf = pair_noise(c, rc, n_fam)
    y = [base._genetic(eff, H) + cf + pair_noise(var_e, rho_e, n_fam) for H in kids]
    parts = []
    for i in range(4):
        for j in range(i + 1, 4):
            m = size > j
            parts.append(dict(pi=base._sharing(kids[i][m], kids[j][m]), y1=y[i][m], y2=y[j][m], family=np.flatnonzero(m)))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def test_calibration_two_traits():
    """Two traits in 1,500 sibships of 2 to 4 (about 5,000 pairs), V_A 0.4 each, genetic
    covariance 0.2 (rg 0.5), correlated shared environment and noise: over 200 replicates the
    covariance is unbiased in every regression and its jackknife SE about the SD."""
    rng = np.random.default_rng(202)
    R = 200
    est, se, rgs = [], [], []
    for _ in range(R):
        d = _two_trait_sibships(rng, 1500)
        c = relreg.fit_cross(d['pi'], d['y1'], d['y2'], family=d['family'])
        est.append(c.cov_a[0, 1])
        se.append(c.cov_a_se[0, 1])
        rgs.append(c.rg[0, 1, 3])
    est, se = np.array(est), np.array(se)
    sd = est.std(axis=0, ddof=1)
    ratio = se.mean(axis=0) / sd
    print('    two traits: mean cov_a %s (planted 0.2; MC se %s); mean SE / SD %s; median rg %.3f'
          % (np.round(est.mean(axis=0), 3), np.round(sd / math.sqrt(R), 3), np.round(ratio, 3), np.median(rgs)))
    assert np.all(np.abs(est.mean(axis=0) - 0.2) < 4 * sd / math.sqrt(R)), est.mean(axis=0)
    assert np.all(np.abs(ratio - 1) < 0.2), ratio


def test_calibration_pooled_reltypes():
    """Siblings and first cousins of 2,000 extended families (the cousin pairs share families
    with the sibling pairs), fitted per reltype and pooled: over 150 replicates V_A pooled over both
    reltypes is unbiased, its jackknife SE about the SD, and the sibling-minus-cousin difference
    has a calibrated SE too (it is not a sum of independent variances)."""
    rng = np.random.default_rng(303)
    R = 150
    pooled, pse, diff, dse = [], [], [], []
    for _ in range(R):
        d = base.cousins(rng, 2000, var_a=0.4)
        res = relreg.fit_by_reltype(d['pi'], d['y1'][:, 0], d['y2'][:, 0], d['rel'], family=d['family'],
                                 reference='full_sibling')
        a, c = res.set_index('all'), res.set_index('first_cousin')
        pooled.append(res.estimate['var_a'][a][0, 3])
        pse.append(res.se['var_a'][a][0, 3])
        diff.append(res.difference['var_a'][c][0, 3])
        dse.append(res.difference_se['var_a'][c][0, 3])
    for name, e, s, truth in (('pooled', pooled, pse, 0.4), ('cousin minus sibling', diff, dse, 0.0)):
        e, s = np.array(e), np.array(s)
        sd = e.std(ddof=1)
        print('    %s: mean %.3f (planted %.2f; MC se %.3f); mean SE / SD %.3f' % (name, e.mean(), truth, sd / math.sqrt(R),
                                                                                  s.mean() / sd))
        assert abs(e.mean() - truth) < 4 * sd / math.sqrt(R)
        assert abs(s.mean() / sd - 1) < 0.2


if __name__ == '__main__':
    ref_.run_as_script(globals())
