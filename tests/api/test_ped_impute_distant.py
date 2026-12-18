#!/usr/bin/env python3
"""falconer.ped_impute.distant and the distant class 'DS' (decision D-0063): the Hill and Weir
(2011) variance of realized IBD against their closed forms, the compound sharing model, the
KING kinship density of distant relatives conditioned on being listed, the split of the segment
profiles' background into 'DS' and 'UN', and layer 1 with 'DS' end to end.

    python3 tests/api/test_ped_impute_distant.py        (or: pytest tests/api)
"""
import math
import os
import sys
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from scipy import special  # noqa: E402

from falconer.ped_impute import distant as Di, library as L, pairs as Pa  # noqa: E402
from falconer.ped_impute import schema as S, skeleton as Sk, types as T  # noqa: E402
from falconer.ped_impute.eval import validate as V  # noqa: E402

CHROM = Di.chrom_lengths(3560.0, 22)


def _phi(n, ell):
    """Hill and Weir (2011) eq. 4b: $\\phi_n(l)$ for a chromosome of l Morgans."""
    if n == 0:
        return 0.0
    tot = sum(special.comb(n, r) * (2 * r * ell - 1 + math.exp(-2 * r * ell)) / r ** 2
              for r in range(1, n + 1))
    return tot * 0.25 ** n / (2 * ell * ell)


def _genome(f):
    """Hill and Weir eq. 5 over the chromosomes: sum l_k^2 f(l_k) / L^2."""
    ell = CHROM / 100.0
    return sum(e * e * f(e) for e in ell) / ell.sum() ** 2


def test_variance_matches_hill_weir_closed_forms():
    cases = {
        'u1v1a1': lambda e: 4 * _phi(2, e) - 2 * _phi(1, e),                   # half sibs
        'u2v2a2': lambda e: 8 * _phi(4, e) - 4 * _phi(3, e) + 1.5 * _phi(2, e)
        - 0.5 * _phi(1, e),                                                    # first cousins
        'u2v1a2': lambda e: 8 * _phi(3, e) - 4 * _phi(2, e) + 0.5 * _phi(1, e),  # avuncular
        'u3v0a1': lambda e: _phi(2, e),                                        # lineal, g = 3
        'u3v3a1': lambda e: 4 * _phi(6, e) - 2 * _phi(5, e) + 0.5 * _phi(4, e),  # half, g = 6
    }
    for code, f in cases.items():
        mean, var = Di.ibd_moments(code, CHROM)
        u, v, a = T.parse_code(code)
        assert abs(mean - a * 2.0 ** (1 - u - v)) < 1e-12, code     # k1 = 4 x kinship
        assert abs(var - _genome(f)) < 1e-10 * max(var, 1e-12), (code, var, _genome(f))
    # the library's simulated realized spread of IBD1 (segments, threshold 0)
    lib = L.load('segments', min_cm=0)
    for code in ('u1v1a1', 'u2v0a1', 'u2v2a2', 'u3v1a2'):
        sd = lib.entry(code)['sim']['sd']['ibd1']
        assert abs(math.sqrt(Di.ibd_moments(code, CHROM)[1]) - sd) < 0.004, (code, sd)


def test_compound_model_reproduces_the_moments():
    edges = np.linspace(0.0, 0.6, 3001)
    x = 0.5 * (edges[1:] + edges[:-1])
    for d in (5, 6, 8):
        p0, mass = Di.realized_cells(d, CHROM, edges)
        assert abs(p0 + mass.sum() - 1.0) < 1e-6
        m = (mass * x).sum()
        assert abs(m - 2.0 ** (1 - d)) < 2e-3 * 2.0 ** (1 - d) + 1e-5, d
        mem, _ = Di.degree_weights(d)
        v = sum(w * (Di.ibd_moments(c, CHROM)[1] + Di.ibd_moments(c, CHROM)[0] ** 2)
                for c, w in mem) - m * m
        assert abs((mass * (x - m) ** 2).sum() + p0 * m * m - v) < 0.03 * v, d
    sh = Di.sharing_shape('u3v3a2', CHROM)       # second cousins: slightly overdispersed
    assert 0.0 < sh['phi'] < 0.5 and sh['shape'] == 1.0


def test_kinship_distant_is_conditioned_on_listing():
    lib = L.load('king_kin')
    nu = lib._nuis(None)
    kd = Di.KinshipDistant.initial(lib, 4, 9, 'degree<=4')
    assert kd.threshold == 2.0 ** -5.5 and kd.degrees == (5, 6, 7, 8, 9)
    pi = kd.p_listed(nu, lib)
    assert np.all(np.diff(pi) < 0) and 0.05 < pi[0] < 0.5
    # each degree's density, conditioned on being listed, integrates to 1 above the threshold
    k = np.linspace(kd.threshold, 0.2, 4001)
    comp = kd.component_loglik({'kinship': k, 'ibs0': np.full(k.size, np.nan)}, nu, lib)
    tot = np.exp(comp).sum(axis=1) * (k[1] - k[0])
    assert np.allclose(tot[:3], 1.0, atol=0.02), tot
    # prior: N_d times P(listed), normalized; most listed distant pairs are of degree 5
    assert abs(sum(kd.prior) - 1.0) < 1e-12 and kd.prior[0] > 0.8
    # a listed pair at the threshold is plausible under 'DS' and essentially impossible under
    # the library's 'UN' (pure estimation noise)
    st = {'kinship': np.array([0.024]), 'ibs0': np.array([nu['ibs0_scale'] * 0.9])}
    assert kd.loglik(st, nu, lib)[0] > lib.loglik(st, ['UN'])[0, 0] + 20
    # the M step moves the weights toward the degrees that explain the pairs
    hi = {'kinship': np.full(50, 0.05), 'ibs0': np.full(50, nu['ibs0_scale'] * 0.8)}
    kd2 = kd.fit(hi, np.ones(50), nu, lib)
    assert kd2.weights[0] >= kd.weights[0]
    assert abs(sum(kd2.weights) - 1.0) < 1e-9
    # the band of cells around each estimate gives the full sum wherever it matters
    rng = np.random.default_rng(3)
    kin = rng.uniform(0.02, 0.09, 300)
    st = {'kinship': kin, 'ibs0': nu['ibs0_scale'] * (1 - 4 * kin) + rng.normal(0, 3e-4, 300)}
    st['ibs0'][:20] = np.nan
    st['kinship'][20:30] = np.nan
    for scale in (1.0, 5.0):
        nu2 = dict(nu, noise_scale=nu['noise_scale'] * scale)
        a = kd.component_loglik(st, nu2, lib)
        b = kd._component_loglik_full(st, nu2, lib)
        near = b > b.max(axis=0, keepdims=True) - 30
        assert np.allclose(a[near], b[near], rtol=0, atol=1e-6)


def _king_input(rng, n_close=150, n_dist=150, rule='degree<=4'):
    """Listed KING kinship pairs: first cousins from the library, and distant pairs of degree
    5 to 7 drawn from the compound model plus KING's noise, kept above the threshold."""
    lib = L.load('king_kin')
    nu = lib._nuis(None)
    thr = Di.listing_threshold(rule)
    st, cov = lib.cov('u2v2a2', nu)
    mu = lib.mean('u2v2a2', nu)
    rows, truth = [], []
    for x in rng.multivariate_normal([mu[s] for s in st], cov, size=n_close):
        rows.append(dict(zip(st, x)))
        truth.append(('u2v2a2', 3))
    _, ncov = lib.cov('UN', nu)
    while len(rows) < n_close + n_dist:
        d = int(rng.integers(5, 8))
        mem, _ = Di.degree_weights(d)
        c = mem[rng.choice(len(mem), p=[w for _, w in mem])][0]
        sh = Di.sharing_shape(c, CHROM)
        lam, phi = sh['lam'], sh['phi']
        n = rng.negative_binomial(lam / phi, 1 / (1 + phi)) if phi > 0 else rng.poisson(lam)
        x = rng.gamma(sh['shape'] * n, sh['scale_cm']) / 3560.0 if n else 0.0
        e = rng.multivariate_normal([0.0, 0.0], ncov)
        kin = x / 4 + nu['kinship_bias'] * (1 - x) + e[0]
        if kin <= thr:
            continue
        rows.append({'kinship': kin, 'ibs0': nu['ibs0_scale'] * (1 - x) + e[1]})
        truth.append((c, d))
    n = len(rows)
    iid = np.array(['k%05d' % q for q in range(2 * n)])
    ps = {'id1': iid[0::2], 'id2': iid[1::2], 'profile': np.full(n, 'kk'),
          'kinship': np.array([r['kinship'] for r in rows]),
          'ibs0': np.array([r['ibs0'] for r in rows])}
    inp = S.PedInput(individuals={'iid': iid, 'sex': np.full(2 * n, 'unknown')},
                     pair_summary=ps,
                     profiles={'kk': S.EvidenceProfile(tool='king', mode='kinship',
                                                       inclusion_rule=rule)}).validate()
    tr = {'code': np.array([c for c, _ in truth]), 'degree': np.array([d for _, d in truth]),
          'kinship': np.array([2.0 ** -(d + 1) for _, d in truth])}
    return inp, tr


def test_layer1_with_distant_class_scores_every_listed_pair():
    rng = np.random.default_rng(11)
    inp, tr = _king_input(rng)
    res = Pa.infer_pairs(inp, d_max=4, n_iter=15)
    assert res.d_distant == Pa.D_DISTANT_DEFAULT
    assert T.DISTANT in res.codes and res.codes[-1] == T.UNRELATED
    assert res.params.provenance['distant'].startswith('learned')
    tc = V.scored_truth(tr, 4, res.d_distant)
    assert set(tc.tolist()) == {'u2v2a2', 'DS'}
    col = {c: q for q, c in enumerate(res.codes)}
    p_true = res.post[np.arange(tc.size), [col[c] for c in tc]]
    assert p_true.min() > 1e-6                    # no listed pair is ruled out
    ds = tc == 'DS'
    assert res.post[ds, col['DS']].mean() > 0.5
    # expected and observed numbers of distant pairs agree
    assert abs(res.post[:, col['DS']].sum() - ds.sum()) < 0.25 * ds.sum()
    D, dl = res.degree_probs()
    assert dl[-2:] == ['DS', 'UN'] and np.allclose(D.sum(axis=1), 1.0)
    ev = V.evaluate(res, tr, 4)
    assert 'DS' in ev['degree']['counts']
    # without the class every distant pair is 'UN', which KING's noise rules out
    old = Pa.infer_pairs(inp, d_max=4, n_iter=15, d_distant=None)
    assert T.DISTANT not in old.codes and old.d_distant is None
    tc0 = V.scored_truth(tr, 4)
    col0 = {c: q for q, c in enumerate(old.codes)}
    p0 = old.post[np.arange(tc0.size), [col0[c] for c in tc0]]
    assert (p0[ds] < 1e-6).mean() > 0.5
    # the skeleton and blocks treat 'DS' as distant
    L2 = Sk.build(res, inp.individuals)
    assert L2.summary() is not None


def test_background_split_into_distant_and_unrelated():
    lib = L.load('segments', min_cm=3)
    rng = np.random.default_rng(2)
    st = {'ibd1': np.r_[rng.gamma(4, 6, 300), rng.gamma(1, 4, 100) + 3] / 3560.0,
          'ibd2': np.zeros(400),
          'n_seg_merged': np.r_[rng.integers(2, 7, 300), np.ones(100)].astype(float)}
    bg = Pa.Background.initial('segments', st, lib, 3.0, 6, n_distant=6, split=True)
    # 'DS' is the background mixture (degrees 7 to 12 and the free component); 'UN' the
    # theory components of degrees 13 to 18 with fixed weights
    assert bg.split and len(bg.weights) == 7 and abs(sum(bg.prior) - 1) < 1e-12
    assert [d for d, _ in bg.beyond] == list(range(13, 19))
    assert abs(sum(bg.beyond_w) - 1) < 1e-12
    old = Pa.Background.initial('segments', st, lib, 3.0, 6)
    assert not old.split and len(old.weights) == 7
    ld, lu = bg.loglik_distant(st), bg.loglik(st)
    assert np.isfinite(ld).all() and np.isfinite(lu).all()
    assert np.allclose(ld, old.loglik(st))            # 'DS' = the version before D-0063
    # pairs sharing several segments are far more likely within degree 12 than beyond it
    many = st['n_seg_merged'] >= 3
    assert (ld[many] > lu[many]).mean() > 0.9
    w_ds = np.r_[np.ones(300), np.zeros(100)]
    bg2 = bg.fit(st, 1.0 - w_ds, w_ds)
    assert bg2.split and abs(sum(bg2.weights) - 1.0) < 1e-9 and bg2.weights != bg.weights
    assert bg2.beyond_w == bg.beyond_w
    # the mixture is fitted to the 'DS' posteriors, as the version before to the 'UN' ones
    assert np.allclose(replace(bg2, ibd2_sd=old.ibd2_sd).loglik_distant(st),
                       replace(old.fit(st, w_ds), ibd2_sd=old.ibd2_sd).loglik(st))
    # king_seg: 'DS' the free gamma; 'UN' theory components on KING's segment threshold with
    # overdispersion from Hill and Weir
    ks = Pa.Background.initial('king_seg', {'ibd1': st['ibd1'], 'ibd2': st['ibd2']},
                               L.load('king_seg'), None, 4, n_distant=8, split=True)
    assert ks.kind == 'gamma' and ks.min_cm == 3.0 and len(ks.beyond_phis) == 6
    assert [d for d, _ in ks.beyond] == list(range(13, 19))
    st2 = {'ibd1': st['ibd1'], 'ibd2': st['ibd2']}
    assert np.isfinite(ks.loglik_distant(st2)).all() and np.isfinite(ks.loglik(st2)).all()


def test_truth_classes_with_distant():
    assert Pa.truth_class('u4v4a2', 7, 6, 12) == 'DS'
    assert Pa.truth_class('u4v4a2', 7, 6) == 'UN'
    assert Pa.truth_class('u7v7a1', 14, 6, 12) == 'UN'
    assert Pa.truth_class('UN', -1, 4, 12) == 'UN'
    t = {'code': np.array(['CX', 'CX']), 'degree': np.array([-1, -1]),
         'kinship': np.array([2.0 ** -7, 2.0 ** -20])}
    assert V.scored_truth(t, 4, 12).tolist() == ['DS', 'UN']


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)
