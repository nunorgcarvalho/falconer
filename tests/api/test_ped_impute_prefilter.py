#!/usr/bin/env python3
"""falconer.ped_impute.pairs.prefilter: rows below a kinship threshold are dropped before layer 1
and treated as unlisted (the inclusion rule, the library's listing probabilities, and the
truncation of the segment profiles' 'DS' and 'UN' at the threshold).

    python3 tests/api/test_ped_impute_prefilter.py        (or: pytest tests/api)
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from scipy import special, stats  # noqa: E402

from falconer.ped_impute import library as L, pairs as Pa, schema as S  # noqa: E402


def _segments_input(rng, n_close=60, n_dist=400):
    """Half siblings and first cousins from the library, and distant pairs sharing a few
    short segments."""
    lib = L.load('segments', min_cm=3)
    rows = []
    for c, n in (('u1v1a2', n_close // 2), ('u2v2a2', n_close // 2)):
        st, cov = lib.cov(c)
        mu = lib.mean(c)
        for r in rng.multivariate_normal([mu[s] for s in st], cov, size=n):
            d = dict(zip(st, r))
            d.setdefault('ibd2', 0.0)
            rows.append(d)
    for _ in range(n_dist):
        k = max(1, rng.poisson(1.3))
        rows.append({'ibd1': (k * 3 + rng.gamma(k, 4.0)) / 3560, 'ibd2': 0.0,
                     'n_seg_merged': k})
    n = len(rows)
    iid = np.array(['q%05d' % q for q in range(2 * n)])
    ps = {'id1': iid[0::2], 'id2': iid[1::2], 'profile': np.full(n, 'seg')}
    for s in ('ibd1', 'ibd2', 'n_seg_merged'):
        ps[s] = np.array([max(r[s], 0.0) for r in rows])
    ps['n_seg_merged'] = np.rint(ps['n_seg_merged']).astype(np.int64)
    return S.PedInput(individuals={'iid': iid, 'sex': np.full(2 * n, 'unknown')},
                      pair_summary=ps,
                      profiles={'seg': S.EvidenceProfile(tool='simulated', mode='exact',
                                                         min_cm=3.0,
                                                         inclusion_rule='n_seg_merged>=1')}
                      ).validate()


def test_filter_rule():
    assert Pa.filter_rule('', 0.002) == 'kinship>=0.002'
    assert Pa.filter_rule('n_seg_merged>=1', 0.002) == 'kinship>=0.002'
    assert Pa.filter_rule("KING's own listing (a segment of at least 10 Mb)", 0.002) == \
        'kinship>=0.002'
    # a table's own, stricter threshold wins
    assert Pa.filter_rule('degree<=4', 0.002) == 'kinship>=%.6g' % 2.0 ** -5.5
    assert Pa.filter_rule('kinship>=0.001', 0.002) == 'kinship>=0.002'


def test_prefilter_drops_rows_and_sets_the_rule():
    inp = _segments_input(np.random.default_rng(1))
    kin = Pa.row_kinship(inp.pair_summary)
    out, kept = Pa.prefilter(inp, 0.002)
    assert kept.dtype == bool and kept.size == kin.size
    assert np.array_equal(kept, kin >= 0.002)
    assert len(out.pair_summary['id1']) == kept.sum()
    assert out.profiles['seg'].inclusion_rule == 'kinship>=0.002'
    assert inp.profiles['seg'].inclusion_rule == 'n_seg_merged>=1'      # input untouched
    same, kept0 = Pa.prefilter(inp, None)
    assert same is inp and kept0.all()


def test_count_model_tail_matches_simulation():
    """`p_included` with a kinship rule on a degree class uses the compound count-length
    model, not a normal: check it against draws from the model."""
    lib = L.load('segments', min_cm=3)
    e = lib.entry('deg6')
    cm = e['count_model']
    nu = lib._nuis(None)
    rng = np.random.default_rng(4)
    draws = []
    for c in cm['components']:
        m = int(round(40000 * c['weight']))
        n = lib._comp_dist(c, nu).rvs(size=4 * m, random_state=rng)
        n = n[n >= 1][:m]
        ell = (rng.gamma(c['shape_mult'] * np.maximum(n, 1), c['scale_cm']) + n * cm['min_cm'])
        draws.append(ell / lib.genome_cm)
    ibd1 = np.concatenate(draws)
    for x in (0.001, 0.002, 0.004):
        p_mc = (ibd1 / 4 >= x).mean()
        p = lib.p_included('deg6', 'kinship>=%g' % x) / lib.p_listed('deg6')
        assert abs(p - p_mc) < 0.01, (x, p, p_mc)
    # monotone, and no cut is the listing alone
    ps = [lib.p_included('deg6', 'kinship>=%g' % x) for x in (0.0, 0.001, 0.002, 0.004)]
    assert abs(ps[0] - lib.p_listed('deg6')) < 1e-9 and all(np.diff(ps) < 0)


def test_background_components_truncated_at_the_cut():
    """A truncated component integrates to 1 over the region the filter keeps."""
    bg = Pa.Background('count', lam=1.4, shape_mult=1.2, scale=4.0, min_cm=3.0,
                       genome_cm=3560.0, cut=4 * 0.002)
    grid = np.linspace(bg.cut, 0.2, 40001)
    tot = 0.0
    for k in range(1, 30):
        nn = np.full(grid.size, float(k))
        lp = bg._comp_logpdf(bg.lam, bg.shape_mult, bg.scale, nn, grid,
                             np.ones(grid.size, bool), np.ones(grid.size, bool))
        tot += np.trapezoid(np.exp(lp), grid)
    assert abs(tot - 1.0) < 2e-3, tot
    g = Pa.Background('gamma', shape_mult=1.5, scale=0.004, cut=0.006)
    ll = g.loglik({'ibd1': np.linspace(0.006, 0.5, 20001)})
    assert abs(np.trapezoid(np.exp(ll), np.linspace(0.006, 0.5, 20001)) - 1.0) < 2e-3


def test_free_component_fit_under_truncation():
    """The free component fitted to the rows kept recovers the untruncated parameters (its
    moments alone would describe the truncated sharing)."""
    rng = np.random.default_rng(6)
    lam, kappa, theta, t, g = 1.2, 1.1, 5.0, 3.0, 3560.0
    n = rng.poisson(lam, 200000)
    n = n[n >= 1]
    ex = rng.gamma(kappa * n, theta)
    ibd1 = (ex + n * t) / g
    cut = 4 * 0.002
    keep = ibd1 >= cut
    bg = Pa.Background('count', min_cm=t, genome_cm=g, cut=cut)
    lf, af, tf = bg._truncated_count_fit(n[keep].astype(float), ex[keep],
                                         np.ones(keep.sum()), 2.0, 1.0, 8.0)
    assert abs(lf - lam) < 0.1 and abs(af * tf - kappa * theta) < 0.6, (lf, af, tf)
    x = rng.gamma(1.5, 0.004, 100000)
    gb = Pa.Background('gamma', cut=0.006)
    a, sc = gb._truncated_gamma_fit(x[x >= 0.006], np.ones((x >= 0.006).sum()), 3.0, 0.004)
    assert abs(a - 1.5) < 0.15 and abs(sc - 0.004) < 0.0005, (a, sc)
    # the shape is kept at 1 or more (a decreasing density above the cut gives 1)
    y = rng.exponential(0.01, 100000)
    a, sc = gb._truncated_gamma_fit(y[y >= 0.006], np.ones((y >= 0.006).sum()), 0.5, 0.01)
    assert 1.0 <= a < 1.1 and abs(sc - 0.01) < 0.001, (a, sc)


def test_layer1_with_prefilter():
    inp = _segments_input(np.random.default_rng(2))
    full = Pa.infer_pairs(inp, n_iter=20, min_kinship=None)
    res = Pa.infer_pairs(inp, n_iter=20, min_kinship=0.002)
    kin = Pa.row_kinship(inp.pair_summary)
    assert full.min_kinship is None and np.array_equal(full.rows, np.arange(kin.size))
    assert res.min_kinship == 0.002 and res.n_input == kin.size
    assert np.array_equal(res.rows, np.flatnonzero(kin >= 0.002))
    assert res.data.profile.inclusion_rule == 'kinship>=0.002'
    assert res.params.background.cut == 4 * 0.002
    # the close relatives keep their answer
    col = {c: q for q, c in enumerate(res.codes)}
    close = res.rows < 60
    assert close.sum() == 60
    top, _ = res.top()
    assert (top[close][:30] == 'u1v1a2').all()
    assert np.abs(res.post[close] - full.post[:60]).max() < 0.05
    # an implied degree-6 pair with no row is now more probable (it may have been dropped)
    assert res.absent_logp('deg6') > full.absent_logp('deg6')
    assert res.absent_logp('DS') == 0.0
    assert math.isfinite(res.post[:, col['DS']].sum())


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)
