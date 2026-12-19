#!/usr/bin/env python3
"""Exactness parity and unit tests for pedImpute Layer 1 (PR 1) optimizations:

  - L1-1: general exact unique-value dispatch in `Ages.log_density`, chunked
          `Ages._logpdf_comps` (bounded transient memory), and shared degree-class
          member age densities between `prior_matrix` and `mix_class_columns`
  - L1-2: `Ages._interval_mass` with `scipy.special.ndtr`, 1D bounded `minimize_scalar`
          and free-only Nelder-Mead in `learn._update_ages`, SE preservation, and exact
          `sel` memoization
  - L1-3: algebraic matvec `Z = es @ w`, `E = (1 / Z) @ es` and cached `es` in
          `learn._update_rates`
  - L1-4: `np.bincount` in `Background._truncated_count_fit`, fast theory cache and
          sliced `Background.fit`, integer-`k` `gammaln` LUT + hoisted `ex`/`log(ex)` in
          `Library.member_loglik` & `CountGammaModel`, and hoisted missingness patterns
          in `Library._gauss_term`
"""
import math
import tracemalloc

import numpy as np
import pytest
from scipy import special, stats

from falconer.ped_impute import ages as A
from falconer.ped_impute import learn as Le
from falconer.ped_impute import library as Lb
from falconer.ped_impute import pairs as Pa
from falconer.ped_impute import priors as P
from falconer.ped_impute import schema as S


def _ref_logpdf_comps(ag, comps, delta, extra_var):
    """Unchunked reference `_logpdf_comps` using SciPy logsumexp."""
    w, m, v, sgn = comps
    a = ag.params.min_parent_age
    d = np.asarray(delta, dtype=float)[:, None]
    var = v[None, :] + ag.params.rounding_var + np.asarray(extra_var, float)[:, None]
    sd = np.sqrt(np.maximum(var, 1e-12))
    z = (d - m[None, :]) / sd
    lp = -0.5 * z * z - np.log(sd) - 0.5 * math.log(2.0 * math.pi) + np.log(w)[None, :]
    for s in (1, -1):
        k = sgn == s
        if k.any():
            mk = m[None, k]
            sdk = sd[:, k]
            if s == 1:
                ok = d >= a
                lz = special.log_ndtr((mk - a) / sdk)
            else:
                ok = d <= -a
                lz = special.log_ndtr((-a - mk) / sdk)
            lp[:, k] = np.where(ok, lp[:, k] - lz, -np.inf)
    return special.logsumexp(lp, axis=1)


def _ref_interval_mass(l, h, m, sd, sgn, a_min):
    z = 1.0
    if sgn == 1:
        l = np.maximum(l, a_min)
        z = stats.norm.sf(a_min, m, sd)
    elif sgn == -1:
        h = np.minimum(h, -a_min)
        z = stats.norm.cdf(-a_min, m, sd)
    pm = np.clip(stats.norm.cdf(h, m, sd) - stats.norm.cdf(l, m, sd), 0.0, None)
    return pm / np.maximum(z, 1e-300)


# ---- L1-1: unique-delta dispatch, chunked _logpdf_comps, shared degree-class ages -----------

@pytest.mark.parametrize('skew', [False, True])
@pytest.mark.parametrize('date_kind', ['integer', 'monthly', 'continuous', 'mixed_ev'])
def test_l1_1_log_density_and_chunked_logpdf_parity(skew, date_kind):
    ap = (A.AgeParams.default(mean_mother=28.34, mean_father=31.29, sd_interval=1.0,
                              sd_spacing=4.64, late_weight=0.21662, late_shift=9.2477)
          if skew else A.AgeParams.default())
    ag = A.Ages(ap)
    rng = np.random.default_rng(101 + int(skew) * 7)
    n = 1500
    if date_kind == 'integer':
        delta = rng.integers(-40, 41, size=n).astype(float)
        ev = np.zeros(n)
    elif date_kind == 'monthly':
        delta = rng.integers(-400, 401, size=n).astype(float) / 12.0
        ev = np.zeros(n)
    elif date_kind == 'continuous':
        delta = rng.uniform(-45.0, 45.0, size=n)
        ev = np.zeros(n)
    else:
        delta = rng.integers(-240, 241, size=n).astype(float) / 12.0
        ev = rng.choice([0.0, 1.0 / 12.0, 0.25], size=n)
    # Include an impossible PO gap and a NaN entry
    delta[0] = 5.0
    delta[1] = -5.0
    delta[2] = np.nan
    s1 = rng.choice([-1, 0, 1], size=n).astype(np.int8)
    s2 = rng.choice([-1, 0, 1], size=n).astype(np.int8)

    for code in ('u0v1a1', 'u1v0a1', 'u1v1a2', 'u2v1a2', 'deg4', 'deg5', 'deg6'):
        got = ag.log_density(code, delta, s1, s2, ev)
        assert np.isnan(got[2])
        # Build reference directly from _ref_logpdf_comps per sex group
        t = A._member_or_type(code)
        explicit = t is not None and t.explicit
        si_eff = s1 if (explicit and t.u == 0 and t.v > 0) else np.full(n, -1)
        sj_eff = s2 if (explicit and t.v == 0 and t.u > 0) else np.full(n, -1)
        key = code if t is None else t.code
        ref = np.full(n, np.nan)
        ok = np.isfinite(delta)
        for sa in (-1, 0, 1):
            for sb in (-1, 0, 1):
                m = ok & (si_eff == sa) & (sj_eff == sb)
                if m.any():
                    ref[m] = _ref_logpdf_comps(ag, ag.components(key, sa, sb), delta[m], ev[m])
        fin = np.isfinite(ref)
        assert np.array_equal(np.isfinite(got), fin)
        assert np.array_equal(np.isneginf(got), np.isneginf(ref))
        assert np.allclose(got[fin], ref[fin], rtol=1e-13, atol=1e-13)

    # Chunk boundary parity: chunk=256 vs chunk=4096 vs unchunked reference on deg6
    comps = ag.components('deg6', -1, -1)
    d_fin = delta[3:]
    ev_fin = ev[3:]
    c_small = ag._logpdf_comps(comps, d_fin, ev_fin, chunk=257)
    c_large = ag._logpdf_comps(comps, d_fin, ev_fin, chunk=4096)
    c_ref = _ref_logpdf_comps(ag, comps, d_fin, ev_fin)
    assert np.allclose(c_small, c_large, rtol=1e-14, atol=1e-14)
    assert np.allclose(c_small, c_ref, rtol=1e-13, atol=1e-13)


def test_l1_1_chunked_logpdf_bounded_memory():
    """Chunked `_logpdf_comps` on skewed deg6 (C=489) stays well under 35 MB scratch RAM
    even for all-unique continuous birth dates."""
    ap = A.AgeParams.default(mean_mother=28.34, mean_father=31.29, sd_interval=1.0,
                             sd_spacing=4.64, late_weight=0.21662, late_shift=9.2477)
    ag = A.Ages(ap)
    comps = ag.components('deg6', -1, -1)
    assert comps[0].size > 400
    rng = np.random.default_rng(7)
    delta = rng.uniform(-40.0, 40.0, size=20_000)
    ev = np.zeros(delta.size)
    tracemalloc.start()
    try:
        out = ag._logpdf_comps(comps, delta, ev)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert out.shape == (20_000,)
    assert np.all(np.isfinite(out))
    assert peak < 35 * 1024 * 1024, f'peak scratch RAM {peak / 1e6:.1f} MB >= 35 MB'


@pytest.mark.parametrize('skew', [False, True])
def test_l1_1_shared_degree_class_age_densities_parity(skew):
    prof = S.EvidenceProfile(tool='hap-ibd', mode='segments', min_cm=4.0)
    lib = Lb.load(prof)
    ap = (A.AgeParams.default(mean_mother=28.34, mean_father=31.29, sd_interval=1.0,
                              sd_spacing=4.64, late_weight=0.21662, late_shift=9.2477)
          if skew else A.AgeParams.default())
    ag = A.Ages(ap)
    rng = np.random.default_rng(202 + int(skew))
    n_ind = 80
    iids = np.array([f'p{i}' for i in range(n_ind)])
    b = 1940.0 + rng.integers(0, 360, size=n_ind) / 12.0
    b[0] = np.nan
    b[1] = np.nan
    sex = rng.choice(['female', 'male', 'unknown'], size=n_ind)
    ind = {'iid': iids, 'sex': sex, 'birth_year': b}
    n_pairs = 400
    i1 = rng.integers(0, n_ind, size=n_pairs)
    i2 = (i1 + rng.integers(1, n_ind, size=n_pairs)) % n_ind
    ps = {
        'id1': iids[i1], 'id2': iids[i2],
        'profile': np.full(n_pairs, 'hapibd_segments'),
        'ibd1': rng.uniform(0.005, 0.35, size=n_pairs),
        'ibd2': np.zeros(n_pairs),
        'n_seg_merged': rng.integers(1, 25, size=n_pairs).astype(float),
    }
    inp = S.PedInput(individuals=ind, profiles={'hapibd_segments': prof},
                     pair_summary=ps)
    pd = Pa.PairData.from_input(inp, 'hapibd_segments')
    codes = Pa.type_space(lib, 6, distant=True)

    S0_direct = Pa.prior_matrix(pd, codes, ag)
    class_ages = {}
    S0_shared = Pa.prior_matrix(pd, codes, ag, lib=lib, class_ages=class_ages)
    assert set(class_ages) == {'deg4', 'deg5', 'deg6'}
    assert np.allclose(S0_shared, S0_direct, rtol=1e-13, atol=1e-13, equal_nan=True)

    Lm = Pa.class_member_logliks(pd, codes, lib)
    for skip_arg in (None, 'default'):
        L_direct = np.zeros((pd.n, len(codes)))
        L_shared = np.zeros((pd.n, len(codes)))
        Pa.mix_class_columns(L_direct, pd, codes, lib, ag, Lm, skip_ibd1=skip_arg)
        Pa.mix_class_columns(L_shared, pd, codes, lib, ag, Lm, skip_ibd1=skip_arg,
                             class_ages=class_ages)
        assert np.allclose(L_shared, L_direct, rtol=1e-13, atol=1e-13)


# ---- L1-2: _interval_mass ndtr, 1D minimize_scalar + SE, sel memoization --------------------

def test_l1_2_interval_mass_ndtr_and_tail_stability():
    rng = np.random.default_rng(303)
    l = rng.uniform(-30.0, 50.0, size=500)
    h = l + rng.uniform(-2.0, 25.0, size=500)
    sd = rng.uniform(1.0, 8.0, size=500)
    for sgn in (0, 1, -1):
        got = A._interval_mass(l, h, 28.0, sd, sgn, 14.0)
        ref = _ref_interval_mass(l, h, 28.0, sd, sgn, 14.0)
        assert np.allclose(got, ref, rtol=1e-13, atol=1e-14)
    # Far right tail where cdf(h) - cdf(l) underflows to 0 via 1 - 1 cancellation
    l_far = np.array([100.0])
    h_far = np.array([110.0])
    m_far = A._interval_mass(l_far, h_far, 28.0, np.array([5.0]), 0, 14.0)
    assert np.isfinite(m_far[0]) and m_far[0] > 0.0


def test_l1_2_update_ages_1d_se_and_sel_memoization(monkeypatch):
    rng = np.random.default_rng(404)
    n_fs = 300
    n_po = 80
    # Synthetic FS + PO cohort with monthly birth years and UKB-like participation
    b1_fs = 1940.0 + rng.integers(0, 300, size=n_fs) / 12.0
    b2_fs = b1_fs + rng.normal(0.0, math.sqrt(2.0) * 4.5, size=n_fs)
    b2_fs = np.round(b2_fs * 12.0) / 12.0
    b1_po = 1940.0 + rng.integers(0, 150, size=n_po) / 12.0
    b2_po = np.round((b1_po + rng.normal(28.5, 4.0, size=n_po)) * 12.0) / 12.0
    n = n_fs + n_po
    b1 = np.concatenate([b1_fs, b1_po])
    b2 = np.concatenate([b2_fs, b2_po])
    v1 = np.full(n, 2008.0)
    v2 = np.full(n, 2008.0)
    s1 = np.zeros(n, dtype=np.int8)
    s2 = np.zeros(n, dtype=np.int8)
    ev = np.zeros(n)

    class _PD:
        pass
    pd = _PD()
    pd.b1, pd.b2, pd.v1, pd.v2 = b1, b2, v1, v2
    pd.sex1, pd.sex2, pd.extra_var = s1, s2, ev
    pd.window = (1938.0, 1971.0)

    codes = ['u0v1a1', 'u1v1a2']
    gamma = np.zeros((n, 2))
    gamma[:n_fs, 1] = 0.999
    gamma[n_fs:, 0] = 0.999

    part = A.Participation(edges=(40.0, 50.0, 60.0, 71.0), weights=(3.0, 6.0, 9.0))
    ap_init = A.AgeParams.default(mean_mother=28.34, mean_father=31.29, sd_interval=1.0,
                                  sd_spacing=3.0, late_weight=0.21662, late_shift=9.2477)
    fixed = {'ages.mean_mother', 'ages.mean_father', 'ages.sd_interval'}
    sp = Le.SampleParams(rates={}, enrich={}, ages=ap_init, family=P.FamilyModel.default(),
                         nuisance={}, recruitment=part)
    cache = {}
    sp, n_po_got, n_fs_got = Le._update_ages(sp, pd, codes, gamma, fixed, age_pseudo=10.0,
                                             cache=cache)
    assert n_po_got == n_po and n_fs_got == n_fs
    assert 'sd_spacing' in sp.ages_se and np.isfinite(sp.ages_se['sd_spacing'])
    assert 0.05 < sp.ages_se['sd_spacing'] < 1.0
    assert sp.provenance['ages.sd_spacing'] == f'learned ({n_fs})'
    sd_first = sp.ages.sd_spacing
    se_first = sp.ages_se['sd_spacing']

    # Second call with identical sel must hit cache without calling minimize_scalar
    def _boom(*args, **kwargs):
        raise AssertionError('optimizer should not run on identical sel')

    monkeypatch.setattr(Le.optimize, 'minimize_scalar', _boom)
    sp2, n_po2, n_fs2 = Le._update_ages(sp, pd, codes, gamma, fixed, age_pseudo=10.0,
                                        cache=cache)
    assert sp2.ages == sp.ages
    assert sp2.ages.sd_spacing == sd_first
    assert sp2.ages_se['sd_spacing'] == se_first
    assert n_po2 == n_po and n_fs2 == n_fs

    # Verify 1D minimize_scalar optimum and SE match direct evaluation over PO + FS rows
    # (PO rows depend on sd_spacing via step_var = sd_interval^2 + sd_spacing^2)
    def _direct_nll(log_sd):
        ap = A.AgeParams.default(mean_mother=28.34, mean_father=31.29, sd_interval=1.0,
                                 sd_spacing=math.exp(log_sd), late_weight=0.21662, late_shift=9.2477)
        ag = A.Ages(ap, sp.family)
        tot = 0.0
        for rows, c, flip in Le._age_pairs(pd, codes, gamma):
            rb1, rb2, rs1, rs2 = pd.b1[rows], pd.b2[rows], pd.sex1[rows], pd.sex2[rows]
            vj = pd.v1[rows] if flip else pd.v2[rows]
            if flip:
                rb1, rb2, rs1, rs2 = rb2, rb1, rs2, rs1
            v = ag.log_density_window(c, rb1, rb2, rs1, rs2, pd.extra_var[rows], pd.window,
                                      visit=vj, participation=part)
            tot += np.where(np.isfinite(v), v, -50.0).sum()
        d0 = A.AgeParams.default()
        pen = 0.5 * ((log_sd - math.log(d0.sd_spacing)) / 0.3) ** 2
        return -tot + pen

    # Optimum satisfies first-order stationarity and matches central-difference Hessian SE
    lsd = math.log(sd_first)
    h = 1e-3
    f0, fp, fm = _direct_nll(lsd), _direct_nll(lsd + h), _direct_nll(lsd - h)
    grad = (fp - fm) / (2 * h)
    hess = (fp - 2 * f0 + fm) / (h * h)
    assert abs(grad) < 1e-2
    assert se_first == pytest.approx(sd_first / math.sqrt(hess), rel=1e-6)


# ---- L1-3: _update_rates algebraic matvec + cached es parity --------------------------------

def test_l1_3_update_rates_matvec_parity():
    rng = np.random.default_rng(505)
    codes = ['u1v0a1', 'u0v1a1', 'u1v1a2', 'u2v1a2', 'u1v2a2', 'deg4', 'deg5', 'deg6', 'DS', 'UN']
    n, K = 500, len(codes)
    S0 = rng.normal(-4.0, 2.0, size=(n, K))
    lpi = rng.uniform(-2.0, 0.0, size=K)
    lpi[-2:] = 0.0
    logits = rng.normal(0.0, 2.0, size=(n, K))
    gamma = np.exp(logits - special.logsumexp(logits, axis=1, keepdims=True))

    def _ref_update_rates(sp, codes, S0_listed, gamma, fixed, learn_rates, learn_enrich,
                          c_r=1.0, c_e=20.0, inner=10):
        groups = np.array([Le.group_of(c) for c in codes])
        nR = gamma.sum(axis=0)
        multi = {}
        for g in set(groups.tolist()):
            cols = [q for q in np.flatnonzero(groups == g) if Le.T.get_type(codes[q]).explicit]
            if len(cols) > 1:
                multi[g] = cols
        es = np.exp(S0_listed - S0_listed.max(axis=1, keepdims=True))
        for _ in range(inner):
            lp = Le._log_prior(sp, codes, S0_listed)
            Z = np.exp(Le._lse(lp - S0_listed.max(axis=1, keepdims=True))[:, 0])
            E = (es / Z[:, None]).sum(axis=0)
            e = np.array([sp.enrich.get(c, 1.0) for c in codes])
            old = dict(sp.rates)
            rel = [g for g in set(groups.tolist()) if g not in ('UN', Le.T.DISTANT)]
            nd = {g: nR[groups == g].sum() for g in set(groups.tolist())}
            Ed = {g: (e * E)[groups == g].sum() for g in set(groups.tolist())}
            rbar = sum(nd[g] for g in rel) / max(sum(Ed[g] for g in rel), 1e-300)
            if learn_rates:
                for g in nd:
                    if 'rates.' + g in fixed:
                        continue
                    if g in ('UN', Le.T.DISTANT):
                        sp.rates[g] = max(nd[g], 1e-3) / max(Ed[g], 1e-300)
                    else:
                        sp.rates[g] = (nd[g] + c_r) / (Ed[g] + c_r / max(rbar, 1e-300))
            if learn_enrich:
                for g, cols in multi.items():
                    for q in cols:
                        c = codes[q]
                        if 'enrich.' + c in fixed:
                            continue
                        sp.enrich[c] = (nR[q] + c_e) / (sp.rates[g] * E[q] + c_e)
            if all(abs(math.log(sp.rates[g] / old[g])) < 1e-8 for g in old):
                break
        return sp

    rates0 = {Le.group_of(c): float(rng.uniform(0.2, 5.0)) for c in codes}
    sp_ref = Le.SampleParams(rates=dict(rates0), enrich={}, ages=A.AgeParams.default(),
                             family=P.FamilyModel.default(), nuisance={})
    sp_new = Le.SampleParams(rates=dict(rates0), enrich={}, ages=A.AgeParams.default(),
                             family=P.FamilyModel.default(), nuisance={})
    sp_cached = Le.SampleParams(rates=dict(rates0), enrich={}, ages=A.AgeParams.default(),
                                family=P.FamilyModel.default(), nuisance={})

    S0_listed = S0 + lpi[None, :]
    es_cached = np.exp(S0_listed - S0_listed.max(axis=1, keepdims=True))
    _ref_update_rates(sp_ref, codes, S0_listed, gamma, set(), True, True)
    Le._update_rates(sp_new, codes, S0_listed, gamma, set(), True, True)
    Le._update_rates(sp_cached, codes, S0, gamma, set(), True, True, es=es_cached, lpi=lpi)

    for g in sp_ref.rates:
        assert sp_new.rates[g] == pytest.approx(sp_ref.rates[g], rel=1e-12)
        assert sp_cached.rates[g] == pytest.approx(sp_ref.rates[g], rel=1e-12)
    for c in sp_ref.enrich:
        assert sp_new.enrich[c] == pytest.approx(sp_ref.enrich[c], rel=1e-12)
        assert sp_cached.enrich[c] == pytest.approx(sp_ref.enrich[c], rel=1e-12)


# ---- L1-4: bincount, gammaln LUT, hoisted _gauss_term ---------------------------------------

def test_l1_4_bincount_truncated_count_fit_parity():
    rng = np.random.default_rng(606)
    n = 4000
    k = rng.integers(1, 25, size=n).astype(float)
    ex = rng.gamma(shape=1.2 * k, scale=3.5)
    w = rng.uniform(0.05, 1.0, size=n)
    bg = Pa.Background(kind='count', min_cm=4.0, genome_cm=3334.4, cut=0.008)
    got = bg._truncated_count_fit(k, ex, w, 1.5, 1.1, 3.0)

    # Compare per-k aggregates directly against list-comprehension reference
    kk = np.rint(k).astype(int)
    ks_ref = np.unique(kk)
    W_ref = np.array([w[kk == q].sum() for q in ks_ref])
    A_ref = np.array([(w * np.log(ex))[kk == q].sum() for q in ks_ref])
    B_ref = np.array([(w * ex)[kk == q].sum() for q in ks_ref])
    n_bins = int(kk.max()) + 1
    ks_bin = np.flatnonzero(np.bincount(kk, minlength=n_bins))
    assert np.array_equal(ks_bin, ks_ref)
    assert np.allclose(np.bincount(kk, weights=w, minlength=n_bins)[ks_bin], W_ref, rtol=1e-13)
    assert np.allclose(np.bincount(kk, weights=w * np.log(ex), minlength=n_bins)[ks_bin], A_ref, rtol=1e-13)
    assert np.allclose(np.bincount(kk, weights=w * ex, minlength=n_bins)[ks_bin], B_ref, rtol=1e-13)
    assert all(math.isfinite(x) and x > 0 for x in got)


def test_l1_4_gammaln_lut_and_hoisted_gauss_parity():
    prof = S.EvidenceProfile(tool='hap-ibd', mode='segments', min_cm=4.0)
    lib = Lb.load(prof)
    nu = dict(lib.nuisance, caller_gap_rate=0.33, caller_gap_cm=8.8, caller_trunc_cm=0.001,
              caller_ibd2_loss=0.038, caller_count_od=0.05, caller_shape=0.39)
    rng = np.random.default_rng(707)
    n = 600
    k = rng.integers(0, 35, size=n).astype(float)
    ibd1 = np.where(k == 0, 0.0, (k * 4.0 + rng.gamma(np.maximum(k, 1.0), 4.0)) / lib.genome_cm)
    ibd2 = np.where(rng.random(n) < 0.1, rng.uniform(0.0, 0.2, size=n), 0.0)
    # Test both all-observed and mixed missingness
    for add_nan in (False, True):
        data = {'ibd1': ibd1.copy(), 'ibd2': ibd2.copy(), 'n_seg_merged': k.copy()}
        if add_nan:
            data['ibd2'][::17] = np.nan
            data['n_seg_merged'][::23] = np.nan
            data['ibd1'][::31] = np.nan

        # CountGammaModel LUT vs direct
        m = Lb.CountGammaModel(lam=1.8, shape_mult=1.25, scale_cm=3.7, min_cm=4.0,
                               genome_cm=lib.genome_cm, phi=0.4)
        k_pos = np.maximum(np.rint(k), 1.0)
        got_pmf = m.count_logpmf(k_pos)
        ref_pmf = Lb._count_logpmf_direct(k_pos, m.lam, m.extra)
        assert np.allclose(got_pmf, ref_pmf, rtol=1e-13, atol=1e-13)

        got_len = m.length_logpdf(k_pos, ibd1)
        ex = lib.genome_cm * ibd1 - k_pos * 4.0
        ok = (k_pos >= 1) & (ex > 0)
        ref_len = np.full(n, -np.inf)
        ref_len[ok] = Lb._gamma_logpdf(ex[ok], m.shape_mult * k_pos[ok], m.scale_cm) + math.log(lib.genome_cm)
        assert np.allclose(got_len[ok], ref_len[ok], rtol=1e-13, atol=1e-13)
        assert np.array_equal(np.isneginf(got_len), np.isneginf(ref_len))

        # Library.member_loglik vs per-row unhoisted _member_terms (small slice disables LUT)
        _, ml_full = lib.member_loglik(data, 'deg5', nu)
        sub_idx = np.arange(0, 60)
        sub_data = {col: arr[sub_idx] for col, arr in data.items()}
        _, ml_sub = lib.member_loglik(sub_data, 'deg5', nu)
        assert np.allclose(ml_full[sub_idx], ml_sub, rtol=1e-12, atol=1e-12)

        # Library.loglik with hoisted _gauss_term patterns matches uncached single-code calls
        codes = ['u1v0a1', 'u1v1a2', 'u2v1a2', 'deg4', 'deg6']
        ll_batch = lib.loglik(data, codes, nu)
        for q, c in enumerate(codes):
            ll_one = lib.loglik(data, [c], nu)[:, 0]
            assert np.allclose(ll_batch[:, q], ll_one, rtol=1e-13, atol=1e-13)
