#!/usr/bin/env python3
"""falconer.ped_impute priors, ages, pairs and learn (layer 1): the counts N_R, the defaults
and their sources, the pair form of the birth-year model, the posterior table, and the EM on
pairs simulated from the model itself (rates, enrichment, age parameters under a recruitment
window, user-set values, calibration).  The check on popstatgensim cohorts is
`ped_impute/sim/check_pairs.py`.

    python3 tests/api/test_ped_impute_pairs.py        (or: pytest tests/api)
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from scipy import integrate  # noqa: E402

from falconer.ped_impute import ages as A, learn as Le, library as L, pairs as Pa  # noqa: E402
from falconer.ped_impute import priors as P, schema as S, types as T  # noqa: E402


# ---- priors -------------------------------------------------------------------------------

def test_counts_of_relatives():
    fm = P.FamilyModel(k=2.0, kappa=1.5, eta=0.3, twin_rate=0.004, dfc_rate=0.001)
    want = {'PAR': 2, 'CHI': 2, 'FS': 1.5, 'HS': 0.6, 'GP': 4, 'GC': 4, 'AV': 3, 'NN': 3,
            '1C': 6, 'HAV': 1.2, 'HNN': 1.2, 'GAV': 6, 'GNN': 6, 'GGP': 8, 'GGC': 8,
            'TW': 0.004, 'DFC': 0.001}
    for lab, v in want.items():
        assert math.isclose(P.n_relatives(lab, fm), v), lab
    # a degree class sums its members, lineal ones included
    mem = P.degree_members(4)
    assert 'u4v0a1' in mem and 'u0v4a1' in mem and 'u3v2a2' in mem and 'u2v2a1' in mem
    assert all(T.get_type('deg4').degree == 4 for _ in mem)
    assert math.isclose(P.n_relatives('deg4', fm), sum(P.n_relatives(c, fm) for c in mem))
    for d in (1, 2, 3):
        explicit = [c for c in T.EXPLICIT_CODES if T.degree(c) == d and c != 'u2v2a4']
        assert sorted(P.degree_members(d)) == sorted(explicit)


def test_defaults_have_sources():
    for name, d in P.DEFAULTS.items():
        assert d.source and d.unit and d.meaning and isinstance(d.verified, bool), name
    tab = P.defaults_table()
    assert len(tab['name']) == len(P.DEFAULTS)
    fm = P.FamilyModel.default()
    assert fm.k == P.DEFAULTS['k'].value and fm.eta == P.DEFAULTS['eta'].value
    ap = A.AgeParams.default()
    assert ap.mean_mother == P.DEFAULTS['mean_mother'].value
    assert set(P.CHECKED) == {'ukb_related_pairs', 'map_lengths'}


def test_explicit_space():
    sp = P.explicit_space(6)
    assert sp[-1] == 'UN' and 'CX' not in sp and 'deg6' in sp and 'u1v0a1' in sp
    assert 'u0v1a1' in sp


# ---- ages ---------------------------------------------------------------------------------

def _integral(ag, code, si=-1, sj=-1):
    f = lambda d: float(np.exp(ag.log_density(code, [d], si, sj))[0])  # noqa: E731
    pts = [-ag.params.min_parent_age, ag.params.min_parent_age]
    return integrate.quad(f, -250, 250, limit=500, points=pts)[0]


def test_densities_integrate_to_one():
    ag = A.Ages(A.AgeParams(28.0, 31.0, 5.0, 3.5))
    for c in ('PAR', 'CHI', 'FS', 'HS', 'GP', 'AV', '1C', 'HAV', 'GGC', 'deg4', 'deg5'):
        for s in (0, 1, -1):
            assert abs(_integral(ag, c, s, s) - 1.0) < 1e-6, (c, s)


def test_gap_moments():
    ap = A.AgeParams(28.0, 31.0, 5.0, 3.5, rounding_var=0.0)
    ag = A.Ages(ap)
    sv = 5.0 ** 2 + 3.5 ** 2
    # full siblings differ by spacing only
    assert np.allclose(ag.moments('FS'), (0.0, math.sqrt(2) * 3.5))
    # half siblings through one parent: two steps from that parent
    assert np.allclose(ag.moments('HS'), (0.0, math.sqrt(2 * sv)))
    # a mother (id2 female) is mean_mother older; a father mean_father
    assert np.allclose(ag.moments('PAR', -1, 0), (-28.0, math.sqrt(sv)))
    assert np.allclose(ag.moments('PAR', -1, 1), (-31.0, math.sqrt(sv)))
    assert np.allclose(ag.moments('CHI', 1, -1), (31.0, math.sqrt(sv)))
    # grandfather: one paternal step, one of unknown sex (a 50:50 mixture)
    m, s = ag.moments('GP', -1, 1)
    assert math.isclose(m, -(31.0 + 29.5))
    assert math.isclose(s, math.sqrt(2 * sv + 1.5 ** 2))
    # first cousins: 2 S + 2 steps of unknown sex
    m, s = ag.moments('1C')
    assert math.isclose(m, 0.0, abs_tol=1e-12)
    assert math.isclose(s, math.sqrt(2 * 3.5 ** 2 + 2 * sv + 2 * 1.5 ** 2))
    # reversal mirrors the density
    d = np.linspace(-80, 80, 33)
    assert np.allclose(ag.log_density('GAV', d), ag.log_density('GNN', -d))
    # parent and child are at least min_parent_age apart
    assert np.isneginf(ag.log_density('CHI', [10.0])[0])


def test_missing_ages_average_over_cohort():
    ag = A.Ages()
    yrs = np.arange(1940, 1970, dtype=float)
    hist = (yrs, np.full(yrs.size, 1 / yrs.size))
    nan = np.nan
    b1 = np.array([1950.0, nan, nan])
    b2 = np.array([nan, 1950.0, nan])
    sx = np.full(3, -1, dtype=np.int8)
    ev = np.zeros(3)
    gp = ag.log_density_pairs('GP', b1, b2, sx, sx, ev, hist)
    fs = ag.log_density_pairs('FS', b1, b2, sx, sx, ev, hist)
    # in a 30-year window grandparents are nearly impossible, siblings likely
    assert (gp < fs - 5).all()
    # the one-missing value is the average of the density over h
    direct = np.log(np.mean(np.exp(ag.log_density('FS', yrs - 1950.0))))
    assert math.isclose(fs[0], direct, rel_tol=1e-9)


def test_window_mass():
    ag = A.Ages()
    # with no window the mass is 1; a window cuts a child born far away
    assert math.isclose(float(np.exp(ag.log_window_mass('CHI', [1950.0], -1, -1, 0.0,
                                                        (-1e9, 1e9)))[0]), 1.0, rel_tol=1e-9)
    m = float(np.exp(ag.log_window_mass('CHI', [1950.0], 0, -1, 0.0, (1939.5, 1969.5)))[0])
    assert 0.0 < m < 0.2


# ---- synthetic pairs from the model ---------------------------------------------------------

TRUE_AGES = A.AgeParams(29.0, 32.5, 4.0, 3.2)
WINDOW = (1925.0, 2000.0)


def _simulate(n_pairs, rng, lib, probs, ages=TRUE_AGES, window=WINDOW, ibs0_scale=None,
              parent_years=None):
    """Pairs of independent people: type drawn from `probs` (code -> probability), birth
    years from the model inside the window (rejection), KING kinship and IBS0 from the
    library's normal density of the type.  With `parent_years` = (mean, sd) the parent of a
    parent-offspring pair is born at that normal and the child from the model after it (a
    cohort whose parents cluster in time, as in a pedigree of generations)."""
    ag = A.Ages(ages)
    codes = list(probs)
    p = np.array([probs[c] for c in codes])
    rows = []
    nu = dict(lib.nuisance)
    if ibs0_scale is not None:
        nu['ibs0_scale'] = ibs0_scale
    while len(rows) < n_pairs:
        c = codes[rng.choice(len(codes), p=p / p.sum())]
        si, sj = rng.integers(0, 2, size=2)
        bi = rng.uniform(*window)
        if c == 'UN':
            bj = rng.uniform(*window)
        else:
            w, m, v, sgn = ag.components(T.get_type(c).code, int(si), int(sj))
            for _ in range(100):
                q = rng.choice(w.size, p=w / w.sum())
                d = rng.normal(m[q], math.sqrt(v[q]))
                if sgn[q] == 1 and d < ages.min_parent_age:
                    continue
                if sgn[q] == -1 and d > -ages.min_parent_age:
                    continue
                break
            bj = bi + d
            if parent_years is not None and c in ('u1v0a1', 'u0v1a1'):
                par = rng.normal(*parent_years)
                bi, bj = (par - d, par) if c == 'u1v0a1' else (par, par + d)
            if not (window[0] <= bi <= window[1] and window[0] <= bj <= window[1]):
                continue                                   # not recruited
        st, mu, cov = lib.cov(c, nu)[0], lib.mean(c, nu), lib.cov(c, nu)[1]
        x = rng.multivariate_normal([mu[s] for s in st], cov)
        rec = dict(zip(st, x))
        if 'ibs0' not in rec:                              # zero-predicted IBS0 (PO)
            rec['ibs0'] = abs(rng.normal(0, nu['ibs0_floor_sd']))
        rows.append((c, int(si), int(sj), math.floor(bi), math.floor(bj), rec))
    n = len(rows)
    iid = np.array(['p%06d' % q for q in range(2 * n)])
    sex = np.empty(2 * n, dtype=np.int8)
    by = np.empty(2 * n)
    ps = {'id1': iid[0::2], 'id2': iid[1::2], 'kinship': np.empty(n), 'ibs0': np.empty(n),
          'profile': np.full(n, 'king_kin')}
    truth = []
    for q, (c, si, sj, bi, bj, rec) in enumerate(rows):
        sex[2 * q], sex[2 * q + 1] = si, sj
        by[2 * q], by[2 * q + 1] = bi, bj
        ps['kinship'][q], ps['ibs0'][q] = rec['kinship'], rec['ibs0']
        truth.append(c)
    inp = S.PedInput(individuals={'iid': iid, 'sex': S.sex_int8_to_names(sex), 'birth_year': by},
                     pair_summary=ps,
                     profiles={'king_kin': S.EvidenceProfile(tool='king', mode='kinship')},
                     ).validate()
    return inp, np.array(truth)


PROBS = {'UN': 0.30, 'u1v0a1': 0.04, 'u0v1a1': 0.04, 'u1v1a2': 0.10, 'u1v1a1': 0.04,
         'u2v0a1': 0.03, 'u0v2a1': 0.03, 'u2v1a2': 0.06, 'u1v2a2': 0.06, 'u2v2a2': 0.20,
         'deg4': 0.10}


_CACHE = {}


def _fitted():
    if 'res' not in _CACHE:
        rng = np.random.default_rng(7)
        lib = L.load('king_kin')
        inp, truth = _simulate(4000, rng, lib, PROBS, ibs0_scale=0.06)
        # the synthetic cohort has no distant relatives (its 'UN' pairs are KING's noise
        # alone): the type space before the distant class of D-0063; and a table of every
        # pair, so no pre-filter (min_kinship=None, as in every fit of this file)
        res = Pa.infer_pairs(inp, min_kinship=None, d_max=4, d_distant=None)
        _CACHE['res'] = (res, truth, inp, lib)
    return _CACHE['res']


def test_em_calibrated_by_degree():
    res, truth, _, _ = _fitted()
    D, labels = res.degree_probs()
    tdeg = np.array(['UN' if c == 'UN' else str(T.degree(c)) for c in truth])
    for k, lab in enumerate(labels):
        obs = (tdeg == lab).sum()
        exp = D[:, k].sum()
        assert abs(exp - obs) <= 4 * math.sqrt(obs + 1) + 0.02 * obs, (lab, exp, obs)
    # the top call is right for nearly every pair of degree 1 (kinship and IBS0 separate them)
    top, _ = res.top()
    d1 = tdeg == '1'
    assert (np.array([T.degree(c) for c in top[d1]]) == 1).mean() > 0.97


def test_em_learns_sample_values():
    res, truth, _, lib = _fitted()
    sp = res.params
    # KING's IBS0 scale (allele-frequency dependent) is learned from the sample
    assert abs(sp.nuisance['ibs0_scale'] - 0.06) < 0.003
    assert sp.provenance['nuisance.ibs0_scale'].startswith('learned')
    # orientation of parent-offspring pairs comes from ages: both directions present
    top, p = res.top()
    po = np.isin(truth, ['u1v0a1', 'u0v1a1'])
    assert (top[po] == truth[po]).mean() > 0.97
    # age parameters recovered from confident pairs, through the window correction (about
    # 160 parent-offspring pairs per parent sex: each mean has a sampling SD near 0.6)
    ap = sp.ages
    assert abs(ap.mean_mother - TRUE_AGES.mean_mother) < 1.5
    assert abs(ap.mean_father - TRUE_AGES.mean_father) < 1.5
    assert abs(ap.sd_spacing - TRUE_AGES.sd_spacing) < 0.4
    assert abs(math.hypot(ap.sd_interval, ap.sd_spacing)
               - math.hypot(TRUE_AGES.sd_interval, TRUE_AGES.sd_spacing)) < 0.5
    assert sp.provenance['ages.mean_mother'].startswith('learned')
    # EM is monotone up to the inexact age step
    ll = [h['loglik'] for h in res.history]
    assert ll[-1] >= ll[0]


def test_age_fit_corrects_for_the_recruitment_window():
    """In a 30-year window parent-offspring pairs are at most 30 years apart, so a plain
    average of their gaps is biased low; the window-conditional likelihood is not."""
    rng = np.random.default_rng(12)
    lib = L.load('king_kin')
    probs = {'UN': 0.05, 'u1v0a1': 0.45, 'u0v1a1': 0.45, 'u1v1a2': 0.05}
    inp, truth = _simulate(8000, rng, lib, probs, window=(1940.0, 1970.0))
    assert np.isin(truth, ['u1v0a1', 'u0v1a1']).sum() > 2500
    res = Pa.infer_pairs(inp, min_kinship=None, d_max=4, learn=('rates', 'ages', 'nuisance'))
    ap = res.params.ages
    po = np.isin(truth, ['u1v0a1', 'u0v1a1'])
    gap = np.abs(res.data.b2 - res.data.b1)[po]
    naive = gap.mean()
    true_mid = 0.5 * (TRUE_AGES.mean_mother + TRUE_AGES.mean_father)
    assert naive < true_mid - 3.0                     # the window's bias
    assert abs(0.5 * (ap.mean_mother + ap.mean_father) - true_mid) < 1.0
    assert abs(ap.mean_father - ap.mean_mother - 3.5) < 1.5


def test_age_fit_conditions_on_the_parent():
    """When the parents' birth years cluster (a generation born just before the window), the
    child's birth year given the parent's follows the model but the parent's given the
    child's does not; the fit conditions on the parent, so the means are still recovered."""
    rng = np.random.default_rng(21)
    lib = L.load('king_kin')
    probs = {'UN': 0.05, 'u1v0a1': 0.45, 'u0v1a1': 0.45, 'u1v1a2': 0.05}
    inp, truth = _simulate(8000, rng, lib, probs, window=(1940.0, 1970.0),
                           parent_years=(1930.0, 6.0))
    res = Pa.infer_pairs(inp, min_kinship=None, d_max=4, learn=('rates', 'ages', 'nuisance'))
    ap = res.params.ages
    true_mid = 0.5 * (TRUE_AGES.mean_mother + TRUE_AGES.mean_father)
    assert abs(0.5 * (ap.mean_mother + ap.mean_father) - true_mid) < 0.75, ap
    assert abs(math.hypot(ap.sd_interval, ap.sd_spacing) -
               math.hypot(TRUE_AGES.sd_interval, TRUE_AGES.sd_spacing)) < 1.0, ap


def test_type_split_within_degree_two():
    res, truth, _, _ = _fitted()
    col = {c: q for q, c in enumerate(res.codes)}
    for c in ('u1v1a1', 'u2v0a1', 'u2v1a2'):
        rev = T.reverse(c)
        cols = [col[c]] + ([col[rev]] if rev != c else [])
        exp = res.post[:, cols].sum()
        obs = np.isin(truth, [c, rev]).sum()
        assert abs(exp - obs) < 4 * math.sqrt(obs) + 0.1 * obs, (c, exp, obs)


def test_cohort_without_birth_years_has_no_age_factor():
    """With no birth year in the cohort the age factor is left out (not evaluated at a
    placeholder gap of 0, which ruled out parent-offspring): the prior is
    $\\log r_d + \\log e_R + \\log N_R$ normalized, and parent-offspring pairs are found."""
    _, truth, inp0, lib = _fitted()
    ind = {k: v for k, v in inp0.individuals.items() if k != 'birth_year'}
    inp = S.PedInput(individuals=ind, pair_summary=inp0.pair_summary,
                     profiles=inp0.profiles).validate()
    res = Pa.infer_pairs(inp, min_kinship=None, d_max=4, d_distant=None)
    assert not res.data.ages_known
    sp = res.params
    ref = np.array([math.log(sp.rates[Le.group_of(c)]) + math.log(sp.enrich.get(c, 1.0))
                    + (0.0 if c == T.UNRELATED else math.log(P.n_relatives(c, sp.family)))
                    for c in res.codes])
    ref = ref - np.log(np.exp(ref - ref.max()).sum()) - ref.max()
    assert np.allclose(res.logprior, ref[None, :])
    q = [res.codes.index(c) for c in ('u1v0a1', 'u0v1a1')]
    po = np.isin(truth, ['u1v0a1', 'u0v1a1'])
    assert po.sum() > 50 and res.post[po][:, q].sum(axis=1).mean() > 0.95
    # the two orientations are equally likely without ages
    assert np.allclose(res.post[po][:, q[0]], res.post[po][:, q[1]], atol=0.02)


def test_user_values_are_kept():
    rng = np.random.default_rng(3)
    lib = L.load('king_kin')
    inp, _ = _simulate(800, rng, lib, PROBS)
    res = Pa.infer_pairs(inp, min_kinship=None, d_max=4, d_distant=None,
                         params={'ages': {'mean_mother': 25.0},
                                 'nuisance': {'noise_scale': 1.3}})
    assert res.params.ages.mean_mother == 25.0
    assert res.params.provenance['ages.mean_mother'] == 'user'
    assert res.params.nuisance['noise_scale'] == 1.3
    assert res.params.provenance['nuisance.noise_scale'] == 'user'
    # learn=False keeps every default
    res0 = Pa.infer_pairs(inp, min_kinship=None, d_max=4, learn=False)
    assert res0.params.ages == A.AgeParams.default()
    assert all(v == 'default' for v in res0.params.provenance.values())
    assert np.allclose(res0.post.sum(axis=1), 1.0)


def test_pairs_table_and_absent_term():
    res, _, _, lib = _fitted()
    tab = res.table(min_p=0.05)
    keys = np.char.add(np.char.add(tab['id1'], '|'), tab['id2'])
    _, inv = np.unique(keys, return_inverse=True)
    assert np.allclose(np.bincount(inv, weights=tab['p']), 1.0)
    assert (tab['p'] == tab['p_pairwise']).all()
    assert set(np.unique(tab['type'])) <= set(res.codes) | {S.OTHER}
    # an implied second-degree relationship with no row under KING --degree 2 is unlikely
    assert Pa.absent_logp(lib, 'u2v1a2', 'degree<=2') < math.log(0.05)
    assert Pa.absent_logp(lib, 'deg4', 'degree<=2') > math.log(0.5)
    assert Pa.absent_logp(lib, 'UN', 'degree<=2') == 0.0
    assert res.absent_logp('u1v1a2', 'degree<=3') < -5


def test_truth_class():
    assert Pa.truth_class('u1v0a1', 1, 6) == 'u1v0a1'
    assert Pa.truth_class('DFC', 2, 6) == 'u2v2a4'
    assert Pa.truth_class('u3v2a2', 4, 6) == 'deg4'
    assert Pa.truth_class('u4v4a2', 7, 6) == 'UN'
    assert Pa.truth_class('u3v2a2', 4, 3) == 'UN'
    assert Pa.truth_class('CX', -1, 6) == 'CX'


def test_background_fit_recovers_parameters():
    rng = np.random.default_rng(11)
    true = Pa.Background('count', lam=1.4, shape_mult=1.2, scale=1.5, min_cm=3.0,
                         genome_cm=3560.0)
    n = 20000
    k = rng.poisson(true.lam, size=4 * n)
    k = k[k >= 1][:n]
    ex = rng.gamma(true.shape_mult * k, true.scale)
    st = {'ibd1': (ex + 3.0 * k) / 3560.0, 'ibd2': np.zeros(n), 'n_seg_merged': k.astype(float)}
    fit = Pa.Background('count', min_cm=3.0, genome_cm=3560.0).fit(st, np.ones(n))
    assert abs(fit.lam - 1.4) < 0.05
    assert abs(fit.shape_mult * fit.scale - 1.8) < 0.05
    ll = fit.loglik(st)
    assert np.isfinite(ll).all()
    # the marginal over the count (no n_seg_merged) is a proper mixture
    st2 = dict(st, n_seg_merged=np.full(n, np.nan))
    assert np.isfinite(fit.loglik(st2)).all()


def test_degree_class_is_an_age_weighted_mixture_of_members():
    """A degree class is scored as $\\sum_m N_m g_m(\\Delta) f_m(t)$: the prior keeps
    $N_d g_d = \\sum_m N_m g_m$, the log likelihood mixes the library's member densities
    with the pair's weights $N_m g_m(\\Delta) / \\sum N g$, and members the library lacks take
    the fitted one with the same meioses and common ancestors."""
    from scipy import special
    lib = L.load('segments', min_cm=3)
    ag = A.Ages()
    fm = ag.family
    d = np.linspace(-70.0, 70.0, 29)
    for c in ('deg4', 'deg5', 'deg6'):
        dd = T.get_type(c).degree
        # the class's age density is the N-weighted sum of its members' (unknown sexes)
        tot = special.logsumexp([math.log(P.n_relatives(m, fm)) + ag.log_density(m, d)
                                 for m in P.degree_members(dd)], axis=0)
        assert np.allclose(math.log(P.n_relatives(c, fm)) + ag.log_density(c, d), tot)
        # member columns with the stored weights give the library's own density
        x = {'ibd1': np.array([0.004, 0.01, np.nan, 0.02, 0.0]),
             'ibd2': np.zeros(5), 'n_seg_merged': np.array([3.0, 6.0, 4.0, np.nan, 0.0])}
        mem, Lm = lib.member_loglik(x, c)
        w = np.array([q['weight'] for q in lib.entry(c)['count_model']['components']])
        assert np.allclose(special.logsumexp(Lm + np.log(w), axis=1), lib.loglik(x, [c])[:, 0])
        # every prior member maps to one fitted member of equal meioses and ancestors
        for m, cols in Pa.member_map(lib, c):
            u, v, a = T.parse_code(L.canonical(m))
            assert len(cols) == 1
            x_, y_, z_ = T.parse_code(mem[cols[0]])
            assert (x_ + y_, z_) == (u + v, a)
            if L.canonical(m) in mem:
                assert mem[cols[0]] == L.canonical(m)
    # weights: same-generation pairs are second cousins, a 30-year gap a once-removed type
    by = np.array([1950.0, 1950.0, 1950.0, np.nan])
    by2 = np.array([1950.0, 1980.0, 1920.0, 1950.0])
    n = by.size
    ps = {'id1': np.array(['a%d' % q for q in range(n)]),
          'id2': np.array(['b%d' % q for q in range(n)]), 'profile': np.full(n, 'seg'),
          'ibd1': np.full(n, 12 * 18.0 / 3560), 'ibd2': np.zeros(n),
          'n_seg_merged': np.full(n, 12)}
    iid = np.r_[ps['id1'], ps['id2']]
    yrs = np.r_[by, by2]
    inp = S.PedInput(individuals={'iid': iid, 'sex': np.full(2 * n, 'unknown'),
                                  'birth_year': yrs},
                     pair_summary=ps,
                     profiles={'seg': S.EvidenceProfile(tool='simulated', mode='exact',
                                                        min_cm=3.0)}).validate()
    pd = Pa.PairData.from_input(inp)
    lw = Pa.member_log_weights(pd, 'deg5', lib, ag)
    mem = lib.members('deg5')
    assert np.allclose(np.exp(lw).sum(axis=1), 1.0)
    assert np.exp(lw[0, mem.index('u3v3a2')]) > 0.9
    assert np.exp(lw[1, mem.index('u3v2a1')]) > 0.5
    assert np.exp(lw[2, mem.index('u3v2a1')]) > 0.5
    assert np.isfinite(lw[3]).all()
    # the joint of a class is the mixture of products, by brute force
    codes = ['deg4', 'deg5', 'deg6', 'UN']
    bg = Pa.Background.initial('segments', pd.stats, lib, 3.0, 6)
    L0 = Pa.loglik_matrix(pd, codes, lib, None, bg)
    L1 = Pa.loglik_matrix(pd, codes, lib, None, bg, ages=ag)
    S0 = Pa.prior_matrix(pd, codes, ag)
    assert np.allclose(L0[:, 3], L1[:, 3])
    # the switch off gives the library's equal weights
    sp = Le.SampleParams(rates={}, enrich={}, ages=ag.params, family=fm,
                         nuisance=dict(lib.nuisance), background=bg)
    Loff, Lm = Le._loglik(pd, codes, lib, sp, ag, age_weighted=False)
    assert not Lm and np.allclose(Loff, np.where(np.isfinite(L0), L0, -1e6))
    Lon, Lm = Le._loglik(pd, codes, lib, sp, ag)
    assert sorted(Lm) == [0, 1, 2] and np.allclose(Lon, np.where(np.isfinite(L1), L1, -1e6))
    for q, c in enumerate(codes[:3]):
        mem, Lm = lib.member_loglik(pd.stats, c)
        unk = np.full(n, -1, dtype=np.int8)
        terms = [math.log(P.n_relatives(m, fm))
                 + ag.log_density_pairs(m, pd.b1, pd.b2, unk, unk, pd.extra_var, pd.hist)
                 + Lm[:, cols[0]] for m, cols in Pa.member_map(lib, c)]
        assert np.allclose(S0[:, q] + L1[:, q], special.logsumexp(terms, axis=0))


def test_background_distant_components_are_overdispersed():
    """The background's theory components take the library's deepest degree class's count
    shape: a negative binomial with Var = lam (1 + phi), zero-truncated, and ERSA's mean
    scaled as the class's fit.  Distant counts drawn with that overdispersion fit it better
    than a Poisson."""
    k = np.arange(1, 400, dtype=float)
    for lam, phi in ((3.7, 0.25), (0.3, 0.25), (6.0, 0.0)):
        p = np.exp(Pa._zt_count_logpmf(k, lam, phi))
        assert abs(p.sum() - 1) < 1e-9
        # untruncated moments: mean lam, variance lam (1 + phi)
        p0 = (1 + phi) ** (-lam / phi) if phi else math.exp(-lam)
        m1 = (p * k).sum() * (1 - p0)
        m2 = (p * k * k).sum() * (1 - p0)
        assert abs(m1 - lam) < 1e-6 and abs(m2 - m1 ** 2 - lam * (1 + phi)) < 1e-6
    lib = L.load('segments', min_cm=3)
    ratio, phi = Pa.distant_count_shape(lib, 6, 3.0)
    assert 0.9 < ratio < 1.05 and 0.1 < phi < 0.4
    st0 = {'ibd1': np.array([0.01]), 'ibd2': np.zeros(1), 'n_seg_merged': np.array([2.0])}
    bg = Pa.Background.initial('segments', st0, lib, 3.0, 6)
    assert bg.phi == phi and bg.to_dict()['phi'] == phi
    for d, comps in bg.distant:
        theory = {round(L.ersa_count(c, lib.genome_cm, 22, 3.0), 6)
                  for c in P.degree_members(d) if 0 not in T.parse_code(c)[:2]}
        assert all(round(c[0] / ratio, 6) in theory for c in comps)
    rng = np.random.default_rng(3)
    r = 3.0 / 0.25
    n = rng.negative_binomial(r, r / (r + 3.0), size=20000).astype(float)
    n = n[n >= 1]
    nan = np.full(n.size, np.nan)
    pois = bg._comp_logpdf(3.0, 1.0, 12.5, n, nan, np.ones(n.size, bool),
                           np.zeros(n.size, bool), 0.0)
    nb = bg._comp_logpdf(3.0, 1.0, 12.5, n, nan, np.ones(n.size, bool),
                         np.zeros(n.size, bool), 0.25)
    assert nb.mean() > pois.mean() + 0.01


def test_segments_profile_with_background():
    """A tiny segments input: the background supplies 'UN' (or 'DS'), every row is scored."""
    lib = L.load('segments', min_cm=3)
    rng = np.random.default_rng(5)
    rows = []
    for c, n in (('u1v1a2', 30), ('u2v2a2', 60)):
        st, cov = lib.cov(c)
        mu = lib.mean(c)
        x = rng.multivariate_normal([mu[s] for s in st], cov, size=n)
        for r in x:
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
    res = Pa.infer_pairs(inp, min_kinship=None, d_distant=None)
    assert res.codes[-1] == 'UN' and 'deg6' in res.codes
    top, _ = res.top()
    assert (top[90:] == 'UN').mean() > 0.95
    assert (top[:30] == 'u1v1a2').all()
    assert res.params.provenance['background'].startswith('learned')
    # with the distant class (D-0063) the background is 'DS': sharing of a few short
    # segments is a distant relative's, and theory beyond degree D rarely wins
    res = Pa.infer_pairs(inp, min_kinship=None)
    assert 'DS' in res.codes and res.codes[-1] == 'UN'
    top, _ = res.top()
    assert np.isin(top[90:], ['DS', 'UN']).mean() > 0.95 and (top[90:] == 'DS').mean() > 0.5
    assert (top[:30] == 'u1v1a2').all()


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)


# ---- known participation by age at the visit (D-0193) -------------------------------------------

def test_participation_mass_reduces_to_windows():
    """One band of weight 1 is the flat window of the birth years eligible at the visit; two
    bands are the weighted sum of their windows; rows without a visit keep the flat window."""
    ag = A.Ages()
    bi = np.array([1940.0, 1955.0, 1950.0])
    vis = np.array([2008.0, 2007.25, np.nan])
    win = (1930.0, 1975.0)
    one = A.Participation((40, 70), (1.0,))
    m1 = ag.log_window_mass('CHI', bi, 0, -1, 0.0, win, visit=vis, participation=one)
    for q in range(2):
        ref = ag.log_window_mass('CHI', bi[q:q + 1], 0, -1, 0.0, (vis[q] - 70, vis[q] - 40))
        assert math.isclose(m1[q], ref[0], rel_tol=1e-9)
    assert math.isclose(m1[2], ag.log_window_mass('CHI', bi[2:], 0, -1, 0.0, win)[0],
                        rel_tol=1e-9)
    two = A.Participation((40, 55, 70), (0.03, 0.09))
    m2 = ag.log_window_mass('FS', bi[:1], -1, -1, 0.0, win, visit=vis[:1], participation=two)
    a = np.exp(ag.log_window_mass('FS', bi[:1], -1, -1, 0.0, (2008 - 55, 2008 - 40)))
    b = np.exp(ag.log_window_mass('FS', bi[:1], -1, -1, 0.0, (2008 - 70, 2008 - 55)))
    assert math.isclose(float(np.exp(m2[0])), float(0.03 * a[0] + 0.09 * b[0]), rel_tol=1e-9)
    assert np.allclose(two.weight_at([39.9, 40.0, 54.9, 55.0, 69.9, 70.0]),
                       [0, 0.03, 0.03, 0.09, 0.09, 0])
    assert A.Participation.from_dict(two.to_dict()) == two


def _selected_po(rng, ap, part, n=40000):
    """Parent-offspring pairs from the model, both sampled with probability proportional to
    the participation at their age at a visit drawn in 2006-2010 (parents born 1936-1952)."""
    bp = rng.uniform(1936, 1952, n)
    sexp = rng.integers(0, 2, n)
    mu = np.where(sexp == 1, ap.mean_father, ap.mean_mother)
    bc = bp + mu + rng.normal(0, math.sqrt(ap.step_var), n)
    vp, vc = rng.uniform(2006, 2010.5, n), rng.uniform(2006, 2010.5, n)
    wmax = max(part.weights)
    keep = ((rng.random(n) < part.weight_at(vp - bp) / wmax)
            & (rng.random(n) < part.weight_at(vc - bc) / wmax) & (bc - bp >= ap.min_parent_age))
    return bp[keep], bc[keep], sexp[keep].astype(np.int8), vp[keep], vc[keep]


def test_participation_recovers_ages_that_a_flat_window_biases():
    """Under an age gradient in participation (3% at 40-44 rising to 9% at 60-69), the flat
    window misreads the parents' ages and the participation-weighted likelihood recovers them;
    SEs are reported for every learned value."""
    from types import SimpleNamespace
    rng = np.random.default_rng(7)
    truth = A.AgeParams(27.5, 30.5, 3.5, 3.5)
    part = A.Participation((40, 45, 50, 55, 60, 70), (0.03, 0.045, 0.06, 0.075, 0.09))
    bp, bc, sexp, vp, vc = _selected_po(rng, truth, part)
    n = bp.size
    assert n > 500
    pd = SimpleNamespace(b1=bp, b2=bc, sex1=sexp, sex2=np.full(n, -1, np.int8),
                         extra_var=np.zeros(n), v1=vp, v2=vc,
                         window=(math.floor(min(bp.min(), bc.min())) - 0.5,
                                 math.floor(max(bp.max(), bc.max())) + 0.5))
    codes = ['u0v1a1']
    gamma = np.ones((n, 1))
    fixed = {'ages.sd_interval', 'ages.sd_spacing'}
    est = {}
    for label, rec in (('flat', None), ('part', part)):
        sp = Le.SampleParams(rates={}, enrich={}, ages=truth.replace(mean_mother=25.0,
                                                                     mean_father=28.0),
                             family=P.FamilyModel.default(), nuisance={}, recruitment=rec)
        sp, n_po, _ = Le._update_ages(sp, pd, codes, gamma, fixed, age_pseudo=0.0)
        assert n_po == n
        est[label] = sp
    sp = est['part']
    assert abs(sp.ages.mean_mother - truth.mean_mother) < 4 * sp.ages_se['mean_mother'] + 0.1
    assert abs(sp.ages.mean_father - truth.mean_father) < 4 * sp.ages_se['mean_father'] + 0.1
    assert set(sp.ages_se) == {'mean_mother', 'mean_father'}
    bias_flat = abs(est['flat'].ages.mean_father - truth.mean_father)
    assert bias_flat > abs(sp.ages.mean_father - truth.mean_father) + 0.5
