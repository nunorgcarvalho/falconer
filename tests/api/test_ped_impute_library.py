#!/usr/bin/env python3
"""falconer.ped_impute.library: theory (identity coefficients, segment counts, the widening of
counts by sex-specific maps), fitting and evaluating densities (marginals over absent
statistics, the count model, PITs), and the shipped library files (every type present, means
equal to theory, and the generator's held-out checks).

    python3 tests/api/test_ped_impute_library.py        (or: pytest tests/api)
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from scipy import special, stats  # noqa: E402

from falconer.ped_impute import library as L, types as T  # noqa: E402
from falconer.ped_impute.eval import calibration as Cal  # noqa: E402
from falconer.ped_impute.schema import EvidenceProfile  # noqa: E402

G = 3560.0            # cM, popstatgensim's human_like map
SHIPPED = ['segments_t0', 'segments_t2', 'segments_t3', 'segments_t4', 'king_seg', 'king_kin']
# acceptance thresholds of the generator's checks (held-out simulated pairs).  Pairs within a
# copy of the designed pedigree share meioses (100 to 200 independent copies), so KS p-values
# are not meaningful; the criterion is a practical bound on the distance itself.
MAX_KS_D = 0.07       # PIT: Kolmogorov-Smirnov distance from uniform
MAX_THEORY_SD = 0.1   # |held-out mean - theory| / SD for statistics whose mean is theory


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


# ---- theory ---------------------------------------------------------------------------------

def test_identity_coefficients_of_every_type():
    for code in T.type_space(6, include_other=False):
        k0, k1, k2 = L.theory_k(code)
        assert abs(k0 + k1 + k2 - 1) < 1e-12 and min(k0, k1, k2) >= 0
        assert abs(k1 / 4 + k2 / 2 - T.kinship(code)) < 1e-12, code
    assert L.theory_k('FS') == (0.25, 0.5, 0.25)
    assert L.theory_k('DFC') == (9 / 16, 6 / 16, 1 / 16)
    assert L.theory_k('PAR') == (0.0, 1.0, 0.0)
    assert L.theory_k('deg5') == (1 - 2 ** -4, 2 ** -4, 0.0)
    assert L.theory_k('UN') == (1.0, 0.0, 0.0)
    assert raises(ValueError, L.theory_k, 'CX')
    assert L.theory_mean('HS', 'kinship', kinship_bias=-0.001) == 0.125 - 0.001 * 0.5
    assert L.theory_mean('HS', 'ibs0') is None and L.theory_mean('HS', 'ibs0', ibs0_scale=0.07) == 0.035


def test_canonical_codes():
    assert L.canonical('u0v1a1') == 'u1v0a1' == L.canonical('PAR') == L.canonical('CHI')
    assert L.canonical('u2v4a1') == 'u4v2a1'        # outside the version-1 type space
    assert L.canonical('deg4') == 'deg4' and L.canonical('FS') == 'u1v1a2'


def test_ersa_counts():
    assert L.ersa_count('PAR', G) == 22.0
    assert abs(L.ersa_count('HS', G) - (2 * 35.6 + 22) / 2) < 1e-9          # about 46.6
    assert abs(L.ersa_count('GP', G) - (35.6 + 22) / 2) < 1e-9              # about 28.8
    assert abs(L.ersa_count('1C', G) - 2 * (4 * 35.6 + 22) / 8) < 1e-9
    assert L.ersa_count('FS', G) is None and L.ersa_count('DFC', G) is None
    assert L.ersa_count('HS', G, min_cm=4) < L.ersa_count('HS', G)


def test_count_widening_by_sex_specific_maps():
    """Design section 2.3: half-siblings about 38 (father) and 55 (mother) against 46.5, a
    grandparent pair about 24.5 or 33 against 29; zero in simulation (ratio 1)."""
    for code in ('PAR', 'FS', 'DFC', 'TW', 'HS', 'GP', '1C'):
        assert L.count_var_factor(code, 1.0, G) == 0.0
    for code in ('PAR', 'FS', 'DFC', 'TW'):
        assert L.count_var_factor(code, 1.6, G) == 0.0
    sd_hs = L.ersa_count('HS', G) * math.sqrt(L.count_var_factor('HS', 1.6, G))
    sd_gp = L.ersa_count('GP', G) * math.sqrt(L.count_var_factor('GP', 1.6, G))
    assert abs(sd_hs - (55 - 38) / 2) < 0.5 and abs(sd_gp - (33 - 24.5) / 2) < 0.4
    assert L.count_var_factor('1C', 1.6, G) > 0 and L.count_var_factor('AV', 1.6, G) > 0
    assert raises(ValueError, L.count_var_factor, 'deg4', 1.6, G)


# ---- fitting and evaluation on synthetic pairs ------------------------------------------------

def _synthetic(rng, n=4000):
    """Pairs drawn from known densities: FS and HS (normal) and two members of deg4."""
    codes, cols = [], {'ibd1': [], 'ibd2': [], 'n_seg_merged': []}
    fs = rng.multivariate_normal([0.5, 0.25, 60], [[0.0016, -0.0008, 0.1], [-0.0008, 0.0016, 0.0],
                                                   [0.1, 0.0, 25.0]], n)
    hs = rng.multivariate_normal([0.5, 46], [[0.0025, 0.2], [0.2, 36.0]], n)
    for x in fs:
        codes.append('u1v1a2'); cols['ibd1'].append(x[0]); cols['ibd2'].append(x[1])  # noqa: E702
        cols['n_seg_merged'].append(round(x[2]))
    for x in hs:
        codes.append('u1v1a1'); cols['ibd1'].append(x[0]); cols['ibd2'].append(0.0)   # noqa: E702
        cols['n_seg_merged'].append(round(x[1]))
    for m, lam in (('u3v2a2', 12.0), ('u2v2a1', 9.0)):
        nn = rng.poisson(lam, n)
        ll = np.array([rng.gamma(2.0 * k, 10.0) if k else 0.0 for k in nn]) + 2.0 * nn
        codes += [m] * n
        cols['ibd1'] += list(ll / G); cols['ibd2'] += [0.0] * n                        # noqa: E702
        cols['n_seg_merged'] += list(nn)
    return np.array(codes), {k: np.array(v, dtype=float) for k, v in cols.items()}


def _fit(codes, data):
    members = {'u1v1a2': ['u1v1a2'], 'u1v1a1': ['u1v1a1'], 'deg4': ['u3v2a2', 'u2v2a1']}
    prov = {'genome_cm': G, 'n_chrom': 22}
    d = Cal.fit_profile('segments', data, codes, members=members, provenance=prov,
                      profile={'tool': 'simulated', 'mode': 'exact', 'min_cm': 2.0},
                      nuisance={'ibd2_zero_sd': 0.002, 'ratio_fm': 1.0},
                      sd_floor={'ibd1': 0.005, 'ibd2': 0.005, 'n_seg_merged': 1.0},
                      min_cm=2.0, listed=data['n_seg_merged'] >= 1)
    return L.Library(d)


def test_fit_recovers_means_from_theory_and_the_count_model():
    rng = np.random.default_rng(3)
    lib = _fit(*_synthetic(rng))
    assert set(lib.codes) == {'u1v1a2', 'u1v1a1', 'deg4', 'u0v0a1'}
    fs = lib.entry('FS')['gauss']
    assert fs['stats'] == ['ibd1', 'ibd2', 'n_seg_merged'] and fs['mean'][:2] == [0.5, 0.25]
    assert fs['mean_source'] == ['theory', 'theory', 'fit'] and abs(fs['mean'][2] - 60) < 0.5
    assert lib.entry('HS')['zero'] == ['ibd2'] and lib.entry('HS')['gauss']['stats'] == ['ibd1', 'n_seg_merged']
    cm = lib.entry('deg4')['count_model']
    comps = {c['member']: c for c in cm['components']}
    assert set(comps) == {'u3v2a2', 'u2v2a1'} and lib.entry('deg4')['members'] == ['u3v2a2', 'u2v2a1']
    for m, lam in (('u3v2a2', 12.0), ('u2v2a1', 9.0)):
        c = comps[m]
        assert c['weight'] == 0.5 and abs(c['mean'] - lam) < 0.25
        assert abs(c['shape_mult'] - 2.0) < 0.25 and abs(c['scale_cm'] - 10.0) < 1.2
    assert abs(lib.mean('deg4')['n_seg_merged'] - 10.5) < 0.2
    p0 = 0.5 * (stats.poisson.pmf(0, comps['u3v2a2']['mean']) + stats.poisson.pmf(0, comps['u2v2a1']['mean']))
    if all(c['family'] == 'poisson' for c in comps.values()):
        assert abs(lib.p_listed('deg4') - (1 - p0)) < 1e-12
    assert lib.entry('TW')['source'] == 'theory only' and lib.mean('TW')['ibd2'] == 1.0


def test_loglik_marginalizes_absent_statistics():
    rng = np.random.default_rng(4)
    lib = _fit(*_synthetic(rng))
    data = {'ibd1': np.array([0.48, 0.51, np.nan, 0.03]), 'ibd2': np.array([0.24, np.nan, 0.26, 0.0]),
            'n_seg_merged': np.array([58, 61, 60, np.nan])}
    ll = lib.loglik(data, ['FS', 'deg4'])
    assert ll.shape == (4, 2)
    st, mu, cov = lib._gauss(lib.entry('FS'), lib.nuisance)
    lp = math.log(lib.entry('FS')['p_listed'])
    full = stats.multivariate_normal(mu, cov).logpdf([0.48, 0.24, 58])
    no2 = stats.multivariate_normal(mu[[0, 2]], cov[np.ix_([0, 2], [0, 2])]).logpdf([0.51, 61])
    no1 = stats.multivariate_normal(mu[1:], cov[1:, 1:]).logpdf([0.26, 60])
    assert np.allclose(ll[:3, 0], [lp + full, lp + no2, lp + no1])
    # the degree class without a count: the compound Poisson-gamma sum over n
    cm = lib.entry('deg4')['count_model']
    ks = np.arange(1, 200)
    ex = 0.03 * G - ks * 2.0
    terms = []
    for c in cm['components']:
        t = (math.log(c['weight']) + lib._comp_dist(c, lib.nuisance).logpmf(ks)
             + stats.gamma.logpdf(ex, c['shape_mult'] * ks, scale=c['scale_cm']) + math.log(G))
        t[ex <= 0] = -np.inf
        terms.append(t)
    want = special.logsumexp(terms) + float(L.zero_logpdf(0.0, 0.002, L.ZERO_EPS,
                                                          L.ZERO_BG_CM / G))
    assert abs(ll[3, 1] - want) < 1e-6
    # a pair with no statistics scores log p_listed; reversed codes and labels agree
    assert np.allclose(lib.loglik({'ibd1': np.array([np.nan])}, ['HS'])[0, 0],
                       math.log(lib.entry('HS')['p_listed']))
    assert np.allclose(lib.loglik(data, ['u1v1a2']), lib.loglik(data, ['FS']))
    assert raises(KeyError, lib.loglik, data, ['GP'])
    assert raises(KeyError, lib.loglik, data, ['FS'], {'no_such': 1.0})


def test_pit_is_uniform_under_the_model():
    rng = np.random.default_rng(5)
    codes, data = _synthetic(rng)
    lib = _fit(codes, data)
    test_codes, test = _synthetic(np.random.default_rng(6))
    lis = test['n_seg_merged'] >= 1
    p = Cal.pit(lib, {k: v[lis] for k, v in test.items()}, test_codes[lis])
    assert set(p) == {'u1v1a2', 'u1v1a1', 'deg4'}
    assert set(p['u1v1a2']) == {'ibd1', 'ibd2', 'n_seg_merged'} and set(p['u1v1a1']) == {'ibd1', 'n_seg_merged'}
    for c, d in p.items():
        for s, u in d.items():
            assert stats.kstest(u, 'uniform').statistic < 0.03, (c, s)


def test_ratio_fm_widens_counts_only_when_set():
    rng = np.random.default_rng(7)
    lib = _fit(*_synthetic(rng))
    far = {'ibd1': np.array([0.5]), 'ibd2': np.array([0.0]), 'n_seg_merged': np.array([70.0])}
    a = lib.loglik(far, ['HS'])[0, 0]
    b = lib.loglik(far, ['HS'], {'ratio_fm': 1.6})[0, 0]
    assert b > a
    _, c1 = lib.cov('HS')
    _, c2 = lib.cov('HS', {'ratio_fm': 1.6})
    assert c2[1, 1] > c1[1, 1] and c2[0, 0] == c1[0, 0]
    assert lib.p_listed('deg4', {'ratio_fm': 1.6}) < lib.p_listed('deg4')


# ---- the shipped libraries ------------------------------------------------------------------

def _shipped():
    have = L.available()
    missing = [n for n in SHIPPED if n not in have]
    assert not missing, 'missing library files: %s' % missing
    return {n: L.load(n) for n in SHIPPED}


def test_shipped_libraries_cover_the_type_space():
    want = set(L.canonical(c) for c in T.type_space(6, include_other=False))
    for name, lib in _shipped().items():
        assert set(lib.codes) - {'UN'} == want, name
        assert ('UN' in lib.codes) == (name == 'king_kin')
        assert lib.provenance['genome_cm'] > 3500 and lib.provenance['limitations']
        for c in T.type_space(6, include_other=False):
            assert lib.mean(c) == lib.mean(T.reverse(c))
    assert L.load('segments', min_cm=3).profile['min_cm'] == 3
    assert L.load(EvidenceProfile(tool='king', mode='kinship')).name == 'king_kin'
    assert L.load(EvidenceProfile(tool='king', mode='ibdseg', min_mb=3.0)).name == 'king_seg'
    assert L.load(EvidenceProfile(tool='simulated', mode='exact', min_cm=2)).profile['min_cm'] == 2
    assert raises(FileNotFoundError, L.load, 'segments', min_cm=7)
    assert raises(ValueError, L.load, 'segments')


def test_shipped_means_are_theory():
    """For each type the library's mean equals theory (IBD fractions, kinship, IBS0), and the
    held-out simulated pairs' means agree with it."""
    libs = _shipped()
    for name, lib in libs.items():
        nu = lib.nuisance
        for c in lib.codes:
            m = lib.mean(c)
            e = lib.entry(c)
            for s in lib.stats:
                th = L.theory_mean(c, s, kinship_bias=nu.get('kinship_bias', 0.0),
                                   ibs0_scale=nu.get('ibs0_scale'))
                if th is None or s in e.get('zero', ()):
                    continue
                if name.startswith('segments') and e.get('count_model') is None:
                    assert abs(m[s] - th) < 1e-12, (name, c, s)
                if name == 'king_kin':
                    assert abs(m[s] - th) < 1e-12, (name, c, s)
        for c, row in lib.checks['theory'].items():
            for s, v in row.items():
                exact = (name == 'king_kin' or (name.startswith('segments') and s != 'n_seg_merged'
                                                 and not c.startswith('deg')))
                if exact and v['diff_over_sd'] is not None:
                    assert abs(v['diff_over_sd']) < MAX_THEORY_SD, (name, c, s, v)
                if exact and v['floor_governed'] and v['diff'] is not None:
                    assert abs(v['diff']) < lib.sd_floor[s], (name, c, s, v)


def test_shipped_pit_checks_pass():
    for name, lib in _shipped().items():
        pit = lib.checks['pit']
        assert pit, name
        for c, row in pit.items():
            for s, v in row.items():
                assert v['n'] >= 300, (name, c, s)
                assert v['ks_d'] < MAX_KS_D, (name, c, s, v['ks_d'])


def test_shipped_discriminate_and_include():
    seg = L.load('segments', min_cm=3)
    codes = [c for c in seg.codes]
    for c in ('FS', 'HS', 'GP', 'AV', '1C', 'deg5'):
        m = seg.mean(c)
        x = {s: np.array([m[s]]) for s in seg.stats}
        x['ibd2'] = np.array([m['ibd2'] if T.get_type(c).explicit and L.theory_k(c)[2] else 0.0])
        ll = seg.loglik(x, codes)[0]
        assert codes[int(np.argmax(ll))] == L.canonical(c), c
    assert 0 < seg.p_included('deg5', 'ibd1>0.05') < seg.p_listed('deg5')
    assert seg.p_included('deg5', 'degree<=3') < seg.p_included('deg5', 'degree<=5')
    kin = L.load('king_kin')
    assert kin.p_included('1C', 'degree<=3') > kin.p_included('deg5', 'degree<=3')
    assert kin.p_included('PAR', 'kinship>0.0442') > 0.99
    assert raises(ValueError, kin.p_included, 'FS', 'n_seg_merged>3')
    ks = L.load('king_seg')
    assert ks.p_listed('FS') > 0.99 and ks.p_listed('deg6') < ks.p_listed('deg4')



def test_ibd2_background_does_not_rule_out_parent_offspring():
    """A parent and child whose other parent is a distant relative share IBD2 on their common
    segments (here 1% of the genome).  At the smallest learnable half-normal scale the
    contaminated density keeps parent-offspring far ahead of full siblings, while a pair with
    sibling-like IBD2 still scores full siblings far ahead."""
    lib = L.load('segments', min_cm=3)
    nu = {'ibd2_zero_sd': 5e-4}
    po = {'ibd1': np.array([0.99, 0.5]), 'ibd2': np.array([0.01, 0.25]),
          'n_seg_merged': np.array([23.0, 47.0])}
    ll = lib.loglik(po, ['u1v0a1', 'u1v1a2'], nu)
    assert ll[0, 0] - ll[0, 1] > 20
    assert ll[1, 1] - ll[1, 0] > 100
    # the background part is what keeps it: without it the parent is ruled out
    nu0 = dict(nu, ibd2_zero_eps=0.0)
    assert lib.loglik(po, ['u1v0a1'], nu0)[0, 0] < ll[0, 0] - 100
    # IBD2 exactly 0 loses at most log(1 - eps)
    z = {'ibd1': np.array([0.99]), 'ibd2': np.array([0.0]), 'n_seg_merged': np.array([23.0])}
    d = lib.loglik(z, ['u1v0a1'], nu)[0, 0] - lib.loglik(z, ['u1v0a1'], nu0)[0, 0]
    assert math.log1p(-L.ZERO_EPS) <= d < 0

if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
