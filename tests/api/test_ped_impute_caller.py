"""The caller model of the `segments` library (`library` module notes; D-0108, D-0109) and
its fit on certain pairs (`learn.fit_caller`), plus the crude adapter of `segments`:

  * the defaults are the exact library (densities unchanged);
  * the normal block's moments follow the stated linear map;
  * the count model thins segments and shortens them;
  * `fit_caller` recovers the parameters of pairs drawn from the model, with standard errors;
  * layer 1 with the caller model as user nuisance values calls caller-like parent-offspring
    and full-sibling pairs correctly where the exact library does not;
  * `summarize_pairs` with `CRUDE_ADAPTER` divides by the scaled genome and merges wider gaps."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer.ped_impute import library as Lb, pairs as Pa, segments as G  # noqa: E402
from falconer.ped_impute.eval import calibration as Cal  # noqa: E402
import test_ped_impute_search as TS  # noqa: E402

PO, FS = 'u1v0a1', 'u1v1a2'
CALLER = dict(caller_gap_rate=0.6, caller_gap_cm=3.0, caller_trunc_cm=1.5,
              caller_ibd2_loss=0.08, caller_count_od=0.5)


def _lib():
    return Lb.load('segments', 4)


def test_defaults_are_the_exact_library():
    lib = _lib()
    for k, v in Lb.CALLER_PARAMS.items():
        assert lib.nuisance[k] == v == 0.0
    rng = np.random.default_rng(0)
    data = {'ibd1': rng.uniform(0.01, 1, 50), 'ibd2': rng.uniform(0, 0.3, 50),
            'n_seg_merged': rng.integers(1, 60, 50).astype(float)}
    a = lib.loglik(data)
    zero = {k: 0.0 for k in Lb.CALLER_PARAMS}
    np.testing.assert_array_equal(a, lib.loglik(data, nuisance=zero))
    cm = lib.entry('deg4')['count_model']
    assert lib._components(cm, lib._nuis(None)) is cm['components']


def test_normal_block_moments():
    lib = _lib()
    G_ = lib.genome_cm
    m0 = lib.mean(PO)
    m1 = lib.mean(PO, CALLER)
    r, lg, tau = 0.006, 3.0, 1.5
    L = m0['ibd1'] * G_
    assert m1['n_seg_merged'] == pytest.approx(m0['n_seg_merged'] + r * L)
    assert m1['ibd1'] == pytest.approx((1 - r * lg) * m0['ibd1']
                                       - 2 * tau * m0['n_seg_merged'] / G_)
    f0, f1 = lib.mean(FS), lib.mean(FS, CALLER)
    assert f1['ibd2'] == pytest.approx((1 - 0.08) * (1 - r * lg) * f0['ibd2'])
    # coverage (ibd1 + ibd2) loses the gaps and the ends only, not the IBD2 under-call
    cov0, cov1 = f0['ibd1'] + f0['ibd2'], f1['ibd1'] + f1['ibd2']
    assert cov1 == pytest.approx((1 - r * lg) * cov0 - 2 * tau * f0['n_seg_merged'] / G_)
    st, C = lib.cov(PO, CALLER)
    assert np.all(np.linalg.eigvalsh(C) > 0)
    q = list(st).index('n_seg_merged')
    assert C[q, q] > lib.cov(PO)[1][q, q]


def test_count_model_thins_and_shortens():
    lib = _lib()
    for c in ('deg4', 'deg5', 'deg6'):
        assert lib.p_listed(c, {'caller_trunc_cm': 2.0}) < lib.p_listed(c)
        a, b = lib.mean(c), lib.mean(c, {'caller_trunc_cm': 2.0})
        assert b['n_seg_merged'] < a['n_seg_merged']
    # a short excess is thinned more than a long one
    cm = lib.entry('deg6')['count_model']
    comps = lib._components(cm, lib._nuis({'caller_trunc_cm': 2.0}))
    for c0, c1 in zip(cm['components'], comps):
        assert 0 < c1['mean'] < c0['mean']
        assert c1['shape_mult'] > 0 and c1['scale_cm'] > 0
    rng = np.random.default_rng(1)
    nn = rng.integers(1, 8, 30).astype(float)
    data = {'ibd1': nn * rng.uniform(4.5, 15, 30) / lib.genome_cm, 'ibd2': np.zeros(30),
            'n_seg_merged': nn}
    assert np.isfinite(lib.loglik(data, ['deg5'], dict(CALLER))).all()


def _draw(lib, nu, n_po, n_fs, seed=0, shape=None):
    rng = np.random.default_rng(seed)
    data = {'ibd1': [], 'ibd2': [], 'n_seg_merged': []}
    codes = []
    for c, n in ((PO, n_po), (FS, n_fs)):
        if shape is None:
            st, m, C = lib._gauss(lib.entry(c), nu)
            d = dict(zip(st, rng.multivariate_normal(m, C, size=n).T))
        else:                       # a gamma error intensity per pair
            rows = []
            for w in rng.gamma(shape, 1.0 / shape, size=n):
                nw = dict(nu, caller_gap_rate=nu['caller_gap_rate'] * w,
                          caller_trunc_cm=nu['caller_trunc_cm'] * w)
                st, m, C = lib._gauss(lib.entry(c), nw)
                rows.append(rng.multivariate_normal(m, C))
            d = dict(zip(st, np.array(rows).T))
        for k in data:
            data[k].append(d[k] if k in d else np.abs(rng.normal(0, 0.002, n)))
        codes += [c] * n
    data = {k: np.concatenate(v) for k, v in data.items()}
    data['n_seg_merged'] = np.rint(data['n_seg_merged'])
    return data, codes


def test_fit_caller_recovers_the_parameters():
    lib = _lib()
    data, codes = _draw(lib, lib._nuis(CALLER), 800, 2000)
    f = Cal.fit_caller(lib, data, codes, trim=0)
    assert f.converged
    for k, v in CALLER.items():
        assert abs(f.values[k] - v) < 4 * f.se[k] + 0.05 * v, (k, f.values[k], f.se[k])
        assert f.se[k] > 0
    assert set(f.caller()) == set(Lb.CALLER_PARAMS)
    assert f.nuisance()['ibd2_zero_sd'] == f.values['ibd2_zero_sd'] and 'ratio_fm' in f.nuisance()
    d = f.to_dict()
    assert d['n'] == {PO: 800, FS: 2000} and len(d['cov']) == len(f.names)
    # trimming leaves out the stated share of each type
    f2 = Cal.fit_caller(lib, data, codes, trim=0.01)
    assert f2.n_trimmed == {PO: 8, FS: 20} and f2.n == {PO: 792, FS: 1980}


def test_fit_caller_with_varying_intensity():
    """A gamma-distributed error intensity per pair (caller_shape): the mixture density
    recovers the shape and the mean rates."""
    lib = _lib()
    het = dict(CALLER, caller_shape=0.7)
    data, codes = _draw(lib, lib._nuis(het), 600, 1500, seed=3, shape=0.7)
    f = Cal.fit_caller(lib, data, codes, trim=0)
    assert f.converged
    for k in ('caller_shape', 'caller_gap_rate', 'caller_trunc_cm'):
        assert abs(f.values[k] - het[k]) < 4 * f.se[k] + 0.1 * het[k], (k, f.values[k], f.se[k])
    # the mixture's means are the means over the intensity (linear in w)
    m1, m0 = lib.mean(PO, het), lib.mean(PO, CALLER)
    assert m1['n_seg_merged'] == pytest.approx(m0['n_seg_merged'], rel=1e-6)
    assert len(lib._nodes(lib._nuis(het))) == Lb.CALLER_NODES
    assert np.isfinite(lib.loglik(data, [PO, FS], het)).all()
    w = lib.caller_intensity({k: v[:600] for k, v in data.items()}, PO, het)
    assert w.shape == (600,) and abs(w.mean() - 1) < 0.2 and w.std() > 0.2
    np.testing.assert_array_equal(lib.caller_intensity(data, PO, CALLER), 1.0)


def test_layer1_with_the_caller_model():
    lib = _lib()
    po = lib.mean(PO, CALLER)
    fs = lib.mean(FS, CALLER)
    sex = [1, 0, 1, 0, 1, 0]
    year = [1960, 1985, 1962, 1965, 1940, 1942]
    pairs = [(0, 1, po), (2, 3, fs), (4, 5, fs)]
    inp = TS.make_input(sex, year, pairs, n_extra=10)
    out = {}
    for name, nu in (('exact', None), ('caller', dict(CALLER))):
        res = Pa.infer_pairs(inp, learn=False, params={'nuisance': nu} if nu else None)
        top = np.array(res.codes)[res.post.argmax(1)]
        out[name] = top
        if nu:
            for k in CALLER:
                assert res.params.provenance['nuisance.' + k] == 'user'
    assert out['caller'][0] in (PO, 'u0v1a1') and out['caller'][1] == FS


def test_crude_adapter():
    t = {'id1': np.array(['a', 'a']), 'id2': np.array(['b', 'b']),
         'hap1': np.array([0, 0]), 'hap2': np.array([0, 0]), 'chrom': np.array(['1', '1']),
         'start_cm': np.array([0.0, 13.0]), 'end_cm': np.array([10.0, 20.0]),
         'start_bp': np.array([0, 130]), 'end_bp': np.array([100, 200]),
         'ibd_type': np.array([-1, -1]), 'p_ibd': np.ones(2)}
    a = G.summarize_pairs(t, 100.0)
    b = G.summarize_pairs(t, 100.0, **G.CRUDE_ADAPTER)
    assert a['n_seg_merged'][0] == 2 and b['n_seg_merged'][0] == 1
    assert a['ibd1'][0] == pytest.approx(0.17)
    assert b['ibd1'][0] == pytest.approx(0.17 / 0.95)
    c = G.summarize_pairs(t, 17.5, **G.CRUDE_ADAPTER)        # 17/16.6 > 1: capped
    assert c['ibd1'][0] == 1.0


def test_normal_block_noise_includes_the_overdispersion():
    """The added noise of the normal block (`_caller_gauss`, zero input covariance) matches a
    Monte Carlo of the caller model's gaps: a negative-binomial count of mean $rL$ and variance
    $(1 + \\phi) rL$, each gap exponential of mean $l_g$, plus $2k$ exponential end losses of
    mean $\\tau$. Var of the removed length is $(2 + \\phi) r L l_g^2 + 2 k \\tau^2$ and its
    covariance with the added count is $-(1 + \\phi) r L l_g$."""
    lib = _lib()
    G_ = lib.genome_cm
    nu = lib._nuis(dict(caller_gap_rate=2.0, caller_gap_cm=3.0, caller_trunc_cm=1.5,
                        caller_count_od=2.0))
    st = ('ibd1', 'n_seg_merged')
    u, k = 0.5, 20.0
    _, C = lib._caller_gauss(st, np.array([u, k]), np.zeros((2, 2)), nu)
    r, lg, tau, phi = 0.02, 3.0, 1.5, 2.0
    L = u * G_
    rng = np.random.default_rng(1)
    n_mc = 400_000
    mu = r * L                          # negative binomial: mean mu, variance (1 + phi) mu
    lam = rng.gamma(mu / phi, phi, size=n_mc)
    N = rng.poisson(lam)
    S = rng.gamma(np.maximum(N, 1e-300), lg) * (N > 0)    # sum of N exponentials of mean lg
    T = rng.gamma(2 * k, tau, size=n_mc)                  # 2k end losses of mean tau
    ibd1 = -(S + T) / G_
    assert C[0, 0] == pytest.approx(np.var(ibd1), rel=0.02)
    assert C[1, 1] == pytest.approx(np.var(N), rel=0.02)
    assert C[0, 1] == pytest.approx(np.cov(ibd1, N)[0, 1], rel=0.03)
    assert C[0, 0] == pytest.approx(((2 + phi) * r * L * lg * lg + 2 * k * tau * tau) / G_ ** 2)
    assert C[0, 1] == pytest.approx(-(1 + phi) * r * L * lg / G_)
