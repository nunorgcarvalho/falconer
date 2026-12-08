#!/usr/bin/env python3
"""falconer.fam_impute machinery (task FI-1b): the method registry and coverage tokens, the
LinearPlan and the NumPy engine over packed / Bed / dense genotypes, the population mean
models and the expected-value (2 p) fill, the methods observed / af_pop / uaf_pop, the
cascade, and the fam_impute.v1 sink.  Simulated data only (Mendelian transmission under
Hardy-Weinberg frequencies).

Checks: lone-proband and trio cases analytic and exact; a Mendelian test of the 2 p fill;
results identical across block_snps and n_threads; fam_impute.v1 round trip (uint16 error at
most 6e-5).

    python3 tests/api/test_fam_impute_api.py        (or: pytest tests/api)
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer import grm  # noqa: E402
from falconer.fam_impute import _registry  # noqa: E402
from falconer.geno import Bed  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


# ---- simulation ------------------------------------------------------------------------------

def trios(n, m, seed=0, p=None, n_extra_kids=0):
    """n families with a mother, a father and one child (plus n_extra_kids full sibs of the
    first families' child, all by Mendelian transmission).  Returns dict(G, p, mo, fa, kids)
    with G the (rows, m) dosages: mothers 0..n-1, fathers n..2n-1, then the children."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.1, 0.9, m) if p is None else p
    gm = rng.binomial(2, p, (n, m))
    gf = rng.binomial(2, p, (n, m))
    kid = lambda: rng.binomial(1, gm / 2.0) + rng.binomial(1, gf / 2.0)  # noqa: E731
    rows = [gm, gf, kid()]
    for _ in range(n_extra_kids):
        rows.append(kid())
    G = np.vstack(rows).astype(np.float64)
    nk = len(rows) - 2
    mo = np.full(G.shape[0], -1)
    fa = np.full(G.shape[0], -1)
    for k in range(nk):
        mo[2 * n + k * n:2 * n + (k + 1) * n] = np.arange(n)
        fa[2 * n + k * n:2 * n + (k + 1) * n] = n + np.arange(n)
    kids = np.arange(2 * n, G.shape[0])
    return dict(G=G, p=p, mo=mo, fa=fa, kids=kids, gm=gm, gf=gf, n=n, m=m)


def graph(d):
    """FamilyGraph of a trios() fixture: full-sib children share their couple's rows."""
    probands = np.zeros(d['G'].shape[0], dtype=bool)
    probands[d['kids']] = True
    return fi.FamilyGraph.from_parents(d['mo'], d['fa'], probands=probands)


def with_missing(G, frac, seed):
    rng = np.random.default_rng(seed)
    X = G.copy()
    X[rng.random(X.shape) < frac] = np.nan
    return X


def sources(G):
    """The three genotype forms of a dense (n, m) matrix (NaN = missing)."""
    return {'dense': G, 'bed': Bed.from_dosage(G), 'packed': (Bed.from_dosage(G).packed, G.shape[0])}


# ---- registry, tokens, cascade ------------------------------------------------------------------

def test_registry():
    keys = {r['key']: r for r in fi.methods()}
    assert {'observed', 'af_pop', 'uaf_pop'} <= set(keys)
    assert keys['observed']['requires'] == ['trio'] and keys['uaf_pop']['kind'] == 'linear'
    assert keys['observed']['targets'] == ['par_sum']
    # the registry listing survives the subpackage of the same name
    assert callable(fi.methods) and fi.methods is _registry.methods
    assert isinstance(fi.resolve('uaf_pop'), fi.Method)
    assert raises(KeyError, fi.resolve, 'no_such_method')
    assert raises(ValueError, fi.resolve, 'uaf_pop:weights=equal')       # takes no parameters
    assert raises(ValueError, fi.resolve, 'uaf_pop:bad')
    casc = fi.resolve(['observed', 'uaf_pop'])
    assert [m.key for m in casc.methods] == ['observed', 'uaf_pop']
    assert casc.label == 'cascade(observed+uaf_pop)'

    class Toy(fi.Method):
        requires = frozenset({'FS', 'deg_leq2'})
        params = {'weights': (str, 'blup'), 'degree': (int, 2)}

        @property
        def label(self):
            return '%s[%s]' % (self.key, self.options['weights'])

    fi.register(['toy_a', 'toy_b'], Toy)
    try:
        assert raises(ValueError, fi.register, 'toy_a', Toy)
        m = fi.resolve('toy_b:weights=equal,degree=3')
        assert m.key == 'toy_b' and m.options == {'weights': 'equal', 'degree': 3}
        assert m.label == 'toy_b[equal]' and fi.resolve('toy_a').options['degree'] == 2
        assert raises(ValueError, fi.resolve, 'toy_a:nope=1')
        fi.register_cascade('toy_casc', ['toy_a', 'observed'])
        assert [x.key for x in fi.resolve('toy_casc').methods] == ['toy_a', 'observed']
        assert fi.resolve('toy_casc').label == 'toy_casc'
        assert raises(ValueError, fi.register, 'toy_casc', Toy)
        assert {r['key'] for r in fi.methods()} >= {'toy_a', 'toy_b', 'toy_casc'}
    finally:
        for k in ('toy_a', 'toy_b'):
            _registry._REGISTRY.pop(k, None)
        _registry._CASCADES.pop('toy_casc', None)


def designed_graph():
    """Genotyped rows 0..10; node = row except latents.  Couple A (0 f, 1 m) has genotyped
    children 2, 3 (so trio, full sibs); 0's mother is row 9 (a grandparent of 2 and 3).
    Couple B: latent mother, genotyped father 4; children rows 5, 6 (full sibs).  Couple C:
    genotyped mother 7, latent father, child row 8 (only child).  Row 10: a lone founder."""
    # nodes: 0..10 rows; 11 latent mother of B, 12 latent father of C
    mother = np.array([9, -1, 0, 0, -1, 11, 11, -1, 7, -1, -1, -1, -1])
    father = np.array([-1, -1, 1, 1, -1, 4, 4, -1, 12, -1, -1, -1, -1])
    row = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, -1, -1])
    return fi.FamilyGraph.from_pedigree(mother, father, row)


def test_coverage_tokens():
    g = designed_graph()
    rows = np.array([2, 3, 5, 6, 8, 10])
    cov = fi.Coverage(g, rows)
    tok = {t: cov.token(t).tolist() for t in fi.GRAPH_TOKENS}
    assert tok['proband'] == [True] * 6
    assert tok['trio'] == [True, True, False, False, False, False]
    assert tok['mat'] == [True, True, False, False, True, False]
    assert tok['pat'] == [True, True, True, True, False, False]
    assert tok['par'] == [True, True, True, True, True, False]
    assert tok['FS'] == [True, True, True, True, False, False]
    assert tok['deg_eq1'] == [True, True, True, True, True, False]
    assert tok['deg_eq2'] == [True, True, False, False, False, False]    # the grandmother
    assert tok['deg_leq1'] == tok['deg_eq1']
    assert tok['deg_leq2'] == [True, True, True, True, True, False]
    assert tok['deg_eq3'] == [False] * 6 and tok['deg_leq4'] == tok['deg_leq2']
    assert tok['any_relative'] == [True, True, True, True, True, False]
    assert raises(ValueError, cov.token, 'nonsense')
    # covers(): the AND of a method's graph tokens
    obs = fi.resolve('observed')
    assert obs.covers(g, rows).tolist() == tok['trio']
    assert fi.resolve('uaf_pop').covers(g, rows).all()
    # a proband that is not in the graph: every graph token False except 'proband'
    g2 = fi.FamilyGraph.from_pedigree([-1, 0], [-1, 0 + 0 - 1], [0, 1], n_rows=4)
    assert fi.Coverage(g2, [3]).token('par').tolist() == [False]
    assert fi.Coverage(g2, [3]).token('proband').tolist() == [True]
    # a cascade assigns each proband to the first method covering it
    casc = fi.resolve(['observed', 'uaf_pop'])
    assert casc.assign(g, rows).tolist() == [0, 0, 1, 1, 1, 1]
    assert fi.Cascade([fi.resolve('observed')]).assign(g, rows).tolist() == [0, 0, -1, -1, -1, -1]

    class NeedsIbd(fi.Method):
        requires = frozenset({'par', 'ibd'})
    ni = NeedsIbd('needs_ibd')
    ctx = fi.Context(g, rows)
    assert ni.run_tokens_missing(ctx) == ['ibd'] and not ctx.has('map')
    assert fi.Cascade([ni, fi.resolve('uaf_pop')]).assign(g, rows, ctx).tolist() == [1] * 6
    assert fi.Context(g, rows, ibd=object()).has('ibd')


# ---- analytic cases: lone proband and trio --------------------------------------------------------

def test_lone_proband_and_trio_exact():
    d = trios(60, 40, seed=3, n_extra_kids=1)
    g = graph(d)
    G, p_in = d['G'], d['G'].mean(0) / 2
    kids = d['kids']
    for name, geno in sources(G).items():
        # observed: exactly G_m + G_f
        r = fi.impute(geno, g, 'observed', targets=kids)
        assert np.allclose(r.par_sum, np.vstack([d['gm'] + d['gf']] * 2), atol=1e-5), name
        assert r.method == 'observed' and set(r.source) == {'observed'}
        assert (r.parent_status == 0).all() and r.n_targets == d['n']          # one per couple
        assert np.allclose(r.theta, 1) and np.allclose(r.tau2, 0) and np.allclose(r.theta_perp, 1)
        assert r.target[:d['n']].tolist() == r.target[d['n']:].tolist()        # full sibs share
        assert np.array_equal(r.mother_row[:d['n']], np.arange(d['n']))
        # uaf_pop: the lone-proband BLUP, 2 p + (g - 2 p) / 2, S = 2 T = g + 2 p
        u = fi.impute(geno, g, 'uaf_pop', targets=kids)
        assert np.allclose(u.par_sum, G[kids] + 2 * p_in, atol=1e-5), name
        assert u.n_targets == kids.size and (u.parent_status == 1).all()
        assert np.allclose(u.theta, 0.5) and np.allclose(u.theta_perp, 0)
        assert np.allclose(u.tau2, 0.25)
        # af_pop: 4 p, one shared target, theta 0, theta_perp -1 (below the lone proband)
        a = fi.impute(geno, g, 'af_pop', targets=kids)
        assert a.n_targets == 1 and np.allclose(a.par_sum, 4 * p_in, atol=1e-5)
        assert np.allclose(a.theta, 0) and np.allclose(a.theta_perp, -1) and np.allclose(a.tau2, 0.5)
    # missing calls: observed fills a missing parent call with 2 p (so T_hat = p + g_other / 2)
    X = G.copy()
    X[0, :10] = np.nan                                  # mother of the first couple, 10 SNPs
    X[d['n'] + 1, 5:12] = np.nan                        # father of the second couple
    p_x = np.nanmean(X, 0) / 2
    for name, geno in sources(X).items():
        r = fi.impute(geno, g, 'observed', targets=kids)
        want = np.vstack([d['gm'] + d['gf']] * 2).astype(float)
        want[[0, d['n']], :10] = (2 * p_x[:10] + G[d['n'], :10])[None, :]
        want[[1, d['n'] + 1], 5:12] = (G[1, 5:12] + 2 * p_x[5:12])[None, :]
        assert np.allclose(r.par_sum, want, atol=1e-5), name
        assert r.diagnostics['filled_cells']['observed'] == 17       # target cells with a fill
    # uaf with a missing proband call: T_hat = 2 p
    Y = G.copy()
    Y[kids[0], :7] = np.nan
    r = fi.impute(Y, g, 'uaf_pop', targets=kids)
    assert np.allclose(r.par_sum[0, :7], 4 * (np.nanmean(Y, 0) / 2)[:7], atol=1e-5)


def dense_tau2_uaf(g, node):
    """Var(T - T_hat) for T_hat = mu + (g_i - mu) / 2 by the dense kinship algebra (sigma^2 units)."""
    m, f = g.mother[node], g.father[node]
    nodes = [m, f, node]
    Phi = g.kinship_matrix(nodes)
    var_t = 0.25 * (2 * Phi[0, 0] + 2 * Phi[1, 1] + 4 * Phi[0, 1])
    s = 0.5 * (2 * Phi[0, 2] + 2 * Phi[1, 2])
    k_ii = 2 * Phi[2, 2]
    return var_t, var_t - 2 * 0.5 * s + 0.25 * k_ii, var_t - s ** 2 / k_ii


def test_accuracies_match_dense_kinship_algebra():
    # a sib-mating child (inbred), a half-sib-mating child and an outbred one
    mother = np.array([-1, -1, 0, 0, -1, 2, 3, 5, 5, -1])
    father = np.array([-1, -1, 1, 1, -1, 4, 4, 6, 6, -1])
    g = fi.FamilyGraph.from_pedigree(mother, father, np.arange(10))
    assert g.inbreeding[7] > 0 and g.inbreeding[2] == 0
    for node in (2, 5, 7):
        pl = fi.plan(g, 'uaf_pop', targets=[node])
        var_t, tau2, tau2_self = dense_tau2_uaf(g, node)
        assert np.isclose(pl.var_target[0], var_t) and np.isclose(pl.tau2[0], tau2)
        assert np.isclose(pl.theta[0], 1 - tau2 / var_t)
        assert np.isclose(pl.theta_perp[0], 1 - tau2 / tau2_self)
    ob = fi.plan(g, 'observed', targets=[7])
    assert np.isclose(ob.theta[0], 1) and np.isclose(ob.tau2[0], 0)
    assert np.isclose(ob.var_target[0], dense_tau2_uaf(g, 7)[0])


def test_plan_without_genotypes():
    d = trios(8, 5, seed=1, n_extra_kids=1)
    g = graph(d)
    pl = fi.plan(g, 'observed')
    assert isinstance(pl, fi.LinearPlan) and pl.key == 'observed' and pl.n_targets == 8
    assert pl.probands.tolist() == d['kids'].tolist() and pl.mode == 'centered' and pl.scale == 2.0
    assert np.allclose(pl.W.sum(1), 1.0)                         # (1/2 + 1/2) on T
    rows, w = pl.weights_of(0)
    assert rows.tolist() == [0, 8] and np.allclose(w, 0.5)
    lst = fi.plan(g, ['observed', 'uaf_pop'])
    assert isinstance(lst, list) and [p.key for p in lst] == ['observed']      # all are trios
    assert raises(ValueError, fi.plan, g, 'observed', targets=[0])             # not a trio child
    # validation of a LinearPlan
    assert raises(ValueError, fi.LinearPlan, key='x', rows=[2, 1], W=sp.csr_matrix((1, 2)),
                  probands=[0], target=[0], theta=[0], theta_perp=[0], tau2=[0],
                  status=np.zeros((1, 2)))
    assert raises(ValueError, fi.LinearPlan, key='x', rows=[1], W=sp.csr_matrix((1, 1)),
                  probands=[0], target=[1], theta=[0], theta_perp=[0], tau2=[0],
                  status=np.zeros((1, 2)))


def test_mz_parent_shares_weight():
    # father is an MZ pair (rows 3 and 4): one node, the members share the father's weight
    # nodes: 0 mother (row 0), 1 twin A (row 1), 2 twin B (row 2), 3 child (row 3)
    g = fi.FamilyGraph.from_pedigree([-1, -1, -1, 0], [-1, -1, -1, 1], [0, 1, 2, 3], mz=[[1, 2]])
    pl = fi.plan(g, 'observed', targets=[3])
    rows, w = pl.weights_of(0)
    assert rows.tolist() == [0, 1, 2] and np.allclose(w, [0.5, 0.25, 0.25])


# ---- the 2 p fill, by a Mendelian simulation ---------------------------------------------------------

def test_expected_fill_helper():
    mu = np.array([0.4, 1.0, 1.6])
    x = np.array([[1.0, np.nan, 2.0], [-1.0, 1.0, np.nan]])
    out = fi._fill.expected(x, mu)
    assert np.allclose(out, [[1.0, 1.0, 2.0], [0.4, 1.0, 1.6]])
    assert fi._fill.is_missing(x).tolist() == [[False, True, False], [True, False, True]]


def test_mendelian_2p_fill():
    """Mendelian trios with 25% of the parental calls missing at random.  Filling a missing
    call with 2 p is the conditional mean (no bias, error variance 2 p (1 - p)); the wrong
    rule (p) would be biased by -p per call."""
    n, m = 4000, 60
    d = trios(n, m, seed=11)
    G = d['G']
    X = with_missing(np.vstack([G[:2 * n], G[2 * n:]]), 0.0, 0)
    rng = np.random.default_rng(5)
    mask = np.zeros(X.shape, dtype=bool)
    mask[:2 * n] = rng.random((2 * n, m)) < 0.25
    X[mask] = np.nan
    g = graph(d)
    S = d['gm'] + d['gf']
    res = fi.impute(X, g, 'observed', targets=d['kids'], freq=d['p'])            # true frequencies
    err = res.par_sum - S
    one = (mask[:n] ^ mask[n:2 * n])                      # exactly one parent missing
    both = mask[:n] & mask[n:2 * n]
    none = ~mask[:n] & ~mask[n:2 * n]
    assert np.abs(err[none]).max() < 1e-5                                   # exact where observed
    var1 = (2 * d['p'] * (1 - d['p']))[None, :] * np.ones((n, 1))
    for sel, mult in ((one, 1.0), (both, 2.0)):
        e, v = err[sel], (var1 * mult)[sel]
        assert abs(e.mean()) < 4 * e.std() / np.sqrt(e.size)               # unbiased
        assert abs((e ** 2).sum() / v.sum() - 1) < 0.04                     # error variance
    # the wrong rule, filling with p, is visibly biased
    wrong = np.where(np.isnan(X[:n]), (d['p'])[None, :], X[:n]) + np.where(np.isnan(X[n:2 * n]), d['p'][None, :], X[n:2 * n])
    assert abs((wrong - S)[one].mean()) > 0.2
    # in-sample frequencies (the default mean model): still unbiased to sampling error
    r2 = fi.impute(X, g, 'observed', targets=d['kids'])
    assert abs((r2.par_sum - S)[one].mean()) < 0.03
    # the lone proband (uaf_pop) is a calibrated predictor: slope of S on S_hat 1, R^2 of
    # T on T_hat = theta = 1/2
    u = fi.impute(G, g, 'uaf_pop', targets=d['kids'], freq=d['p'])
    sh, truth = u.par_sum - 4 * d['p'], S - 4 * d['p']
    slope = (sh * truth).sum() / (sh * sh).sum()
    r2 = (sh * truth).sum() ** 2 / ((sh ** 2).sum() * (truth ** 2).sum())
    assert abs(slope - 1) < 0.03 and abs(r2 - 0.5) < 0.02
    mse = ((u.par_sum - S) ** 2 / 4).mean(0)                     # Var(T - T_hat) per SNP
    assert abs((mse / (2 * d['p'] * (1 - d['p']))).mean() - 0.25) < 0.01      # tau2 = 1/4 in sigma^2


# ---- engine: blocks, threads, sites, mean models, errors --------------------------------------------------

def mixed_fixture():
    """Some trios, some one-parent probands, some orphans, missing calls: a cascade has work."""
    d = trios(30, 53, seed=21, n_extra_kids=1)
    X = with_missing(d['G'], 0.08, 4)
    mo, fa = d['mo'].copy(), d['fa'].copy()
    # make the last 20 children one-parent / no-parent probands
    mo[-20:-10] = -1
    fa[-10:] = -1
    probands = np.zeros(X.shape[0], dtype=bool)
    probands[d['kids']] = True
    g = fi.FamilyGraph.from_parents(mo, fa, probands=probands)
    return X, g, d


def test_block_and_thread_invariance():
    X, g, d = mixed_fixture()
    kids = d['kids']
    for name, geno in sources(X).items():
        ref = fi.impute(geno, g, ['observed', 'uaf_pop'], targets=kids, block_snps=53, n_threads=1)
        assert set(ref.source) == {'observed', 'uaf_pop'} and ref.diagnostics['n_blocks'] == 1
        base = np.asarray(ref.target_par_sum)
        for w in (1, 5, 16, 52):
            for nt in (1, 2):
                r = fi.impute(geno, g, ['observed', 'uaf_pop'], targets=kids, block_snps=w,
                              n_threads=nt)
                assert np.array_equal(np.asarray(r.target_par_sum), base, equal_nan=True), (name, w, nt)
                assert r.diagnostics['n_blocks'] == -(-53 // w)
                assert np.array_equal(r.target, ref.target) and np.array_equal(r.theta, ref.theta)
        # the three genotype forms agree
        if name != 'dense':
            dn = fi.impute(X, g, ['observed', 'uaf_pop'], targets=kids)
            assert np.allclose(np.asarray(dn.target_par_sum), base, atol=1e-5, equal_nan=True)
        # a sites subset equals the columns of the full run only up to the frequencies, which
        # are in-sample over the *requested* sites: with freq= they agree exactly
        f = np.clip(np.nanmean(X, 0) / 2, 0.01, 0.99)
        full = fi.impute(geno, g, 'uaf_pop', targets=kids, freq=f, block_snps=7)
        sub = np.array([40, 3, 17, 18, 52])
        part = fi.impute(geno, g, 'uaf_pop', targets=kids, freq=f, sites=sub, block_snps=2)
        assert part.sites.tolist() == sub.tolist()
        assert np.array_equal(part.par_sum, full.par_sum[:, sub])


def test_cascade_and_uncovered():
    X, g, d = mixed_fixture()
    kids = d['kids']
    cov = fi.Coverage(g, kids).token('trio')
    assert 0 < cov.sum() < kids.size
    r = fi.impute(X, g, ['observed', 'uaf_pop'], targets=kids)
    assert (r.source == np.where(cov, 'observed', 'uaf_pop')).all()
    assert r.method == 'cascade(observed+uaf_pop)'
    assert not np.isnan(r.par_sum).any()
    assert r.diagnostics['n_probands'] == {'observed': int(cov.sum()), 'uaf_pop': int((~cov).sum())}
    ob = fi.impute(X, g, 'observed', targets=kids)
    assert (ob.source[~cov] == '').all() and np.isnan(ob.par_sum[~cov]).all()
    assert not np.isnan(ob.par_sum[cov]).any() and ob.diagnostics['n_uncovered'] == int((~cov).sum())
    assert np.isnan(ob.theta[ob.target[~cov][0]]) and ob.target_ids[ob.target[~cov][0]] == 'uncovered'
    assert (ob.parent_status[~cov] == -1).all()
    # a single method that the run cannot serve is an error, a cascade skips it
    class Ibd(fi.Method):
        requires = frozenset({'ibd'})
        def plan(self, ctx):
            raise AssertionError('not built')
    ibd = Ibd('needs_ibd')
    assert raises(ValueError, fi.impute, X, g, ibd, targets=kids)
    r2 = fi.impute(X, g, [ibd, 'uaf_pop'], targets=kids)
    assert set(r2.source) == {'uaf_pop'}
    # default probands: genotyped nodes with a known parent
    assert fi.impute(X, g, 'uaf_pop').individuals.tolist() == fi.impute(X, g, 'uaf_pop', targets='parents').individuals.tolist()
    assert set(fi.impute(X, g, 'uaf_pop').individuals) <= set(kids)
    mask = np.zeros(X.shape[0], dtype=bool)
    mask[kids[:5]] = True
    assert fi.impute(X, g, 'uaf_pop', targets=mask).individuals.tolist() == kids[:5].tolist()


def test_mean_models_and_errors():
    d = trios(20, 12, seed=2)
    g = graph(d)
    G = d['G']
    f = np.linspace(0.05, 0.95, 12)
    r = fi.impute(G, g, 'uaf_pop', targets=d['kids'], freq=f)
    assert np.allclose(r.par_sum, G[d['kids']] + 2 * f, atol=1e-5)
    assert r.options['mean_model'] == {'kind': 'given', 'n_pcs': 0}
    # in-sample frequencies over chosen rows
    r = fi.impute(G, g, 'uaf_pop', targets=d['kids'], freq_rows=np.arange(40))
    assert np.allclose(r.par_sum, G[d['kids']] + 2 * (G[:40].mean(0) / 2), atol=1e-5)
    # unusable frequencies: NaN output at those sites only
    f2 = f.copy()
    f2[3] = np.nan
    f2[8] = 1.5
    r = fi.impute(G, g, 'uaf_pop', targets=d['kids'], freq=f2)
    assert np.isnan(r.par_sum[:, [3, 8]]).all() and not np.isnan(np.delete(r.par_sum, [3, 8], 1)).any()
    assert any('without a usable frequency' in line for line in r.messages)
    # a monomorphic site imputes without error
    G0 = G.copy()
    G0[:, 0] = 2.0
    r = fi.impute(G0, g, 'observed', targets=d['kids'])
    assert np.allclose(r.par_sum[:, 0], 4.0)
    # errors
    assert raises(ValueError, fi.impute, G, g, 'uaf_pop', mean='pc')       # uaf_pop refuses a PC mean (FI-4)
    assert raises(ValueError, fi.impute, G, g, 'uaf_pop', freq=f[:5])
    assert raises(ValueError, fi.impute, G, g, 'uaf_pop', mean='pop', freq=f)
    assert raises(ValueError, fi.impute, G, g, 'uaf_pop', sites=[0, 99])
    assert raises(ValueError, fi.impute, G, g, 'uaf_pop', targets=[0, 999])
    assert raises(ValueError, fi.impute, G, g, 'uaf_pop', dtype='float16')
    assert raises(ValueError, fi.impute, G[:-1], g, 'uaf_pop')                       # graph larger
    # a graph over fewer rows than geno: fine for probands inside it, an error beyond it
    small = fi.FamilyGraph.from_pedigree([-1, -1, 0], [-1, -1, 1], [0, 1, 2])
    r = fi.impute(G, small, 'uaf_pop', targets=[2])
    assert r.n_rows == G.shape[0] and r.individuals.tolist() == [2]
    assert raises(ValueError, fi.impute, G, small, 'uaf_pop', targets=[5])
    assert raises(ValueError, fi.impute, G, g, 'uaf_pop', kinship='bogus')


# ---- a renormalized plan and a block method, as the method authors will write them -------------------------

def test_renormalized_plan_exact_missingness():
    """Equal weights over a set with exact per-SNP missingness (the mode lin's equal weights
    use): the mean of the called members, mu when none is called."""
    class MeanOfSibs(fi.Method):
        requires = frozenset({'FS'})

        def plan(self, ctx):
            rows = np.arange(4)                       # members: rows 0..3 for every proband
            W = sp.csr_matrix(np.ones((len(ctx.probands), 4)))
            n = len(ctx.probands)
            return fi.LinearPlan(key='mean_of_sibs[equal]', rows=rows, W=W, probands=ctx.probands,
                                 target=np.arange(n), theta=np.full(n, np.nan),
                                 theta_perp=np.full(n, np.nan), tau2=np.full(n, np.nan),
                                 status=np.ones((n, 2), np.int8), mode='renormalized',
                                 weights='equal')
    rng = np.random.default_rng(0)
    G = rng.binomial(2, 0.4, (7, 9)).astype(float)
    G[rng.random(G.shape) < 0.4] = np.nan
    G[:4, 2] = np.nan                                  # all members missing at SNP 2
    g = fi.FamilyGraph.from_pedigree([-1] * 7, [-1] * 7, np.arange(7))
    for name, geno in sources(G).items():
        mth = MeanOfSibs('mean_of_sibs')
        mth.covers = lambda fam, probands, coverage=None: np.ones(len(probands), bool)
        r = fi.impute(geno, g, mth, targets=[5, 6], freq=np.full(9, 0.4), block_snps=4)
        called = ~np.isnan(G[:4])
        want = np.where(called.any(0), np.nansum(G[:4], 0) / np.maximum(called.sum(0), 1), 0.8)
        assert np.allclose(r.par_sum, 2 * want[None, :], atol=1e-5), name       # stored = 2 T_hat
        assert r.options['weights'] == 'equal' and r.source[0] == 'mean_of_sibs[equal]'
        assert np.allclose(r.par_sum[:, 2], 1.6)


def test_non_uniform_mean_model_hook():
    """A mean model whose mean differs by individual plugs in through apply_centered (the
    place FI-4's PC mean goes); here a dense reference computes T_hat = mu_T + W (g - mu)."""
    d = trios(25, 14, seed=6)
    g = graph(d)
    G = with_missing(d['G'], 0.1, 2)
    f = np.full(14, 0.4)
    shift = np.linspace(-0.3, 0.3, G.shape[0])             # an individual-specific mean offset

    class Shifted(fi.MeanModel):
        uniform = False

        def apply_centered(self, src, stk, pos, cols, buf, nt):
            mu = 2 * self.freq[pos][None, :] + shift[stk.rows][:, None]       # (r, b)
            X = G[np.ix_(stk.rows, cols)]
            Z = np.where(np.isnan(X), 0.0, X - mu)                            # missing -> mean
            return ((stk.W @ Z).T + 2 * self.freq[pos][:, None]) * stk.scale[None, :]

    mm = Shifted('given', f)
    r = fi.impute(G, g, 'uaf_pop', targets=d['kids'], mean=mm, block_snps=5)
    X = G[d['kids']]
    mu = 2 * f[None, :] + shift[d['kids']][:, None]
    want = 4 * f[None, :] + np.where(np.isnan(X), 0.0, X - mu)
    assert np.allclose(r.par_sum, want, atol=1e-5)
    assert raises(ValueError, fi.impute, G, g, 'af_pop', mean=fi.MeanModel('given', f[:3]))
    assert raises(NotImplementedError, fi.MeanModel('given', f).apply_centered, None, None, 0, 0, 0, 1)


def test_block_method_dispatch():
    """The block-method interface (provisional, FI-5 extends it): the engine hands decoded
    NaN-missing blocks of the method's rows and takes (b, n_targets) back; a cascade mixes it
    with a linear method."""
    class RowMean(fi.Method):
        kind = 'block'
        requires = frozenset({'trio'})

        def prepare(self, ctx):
            pp = ctx.fam.parents_of(ctx.probands)
            uc, target = np.unique(pp.couple, return_inverse=True)
            rows = np.unique(np.concatenate([pp.mother_row, pp.father_row]))
            return fi.BlockPlan(key='rowmean', rows=rows, n_targets=uc.size,
                                probands=ctx.probands, target=target,
                                status=np.zeros((len(ctx.probands), 2), np.int8),
                                state=(uc, rows, ctx.fam))

        def impute_block(self, plan, block):
            uc, rows, fam = plan.state
            assert block.g.shape == (rows.size, block.cols.size) and block.rows is plan.rows
            cp = fam.couples()
            out = np.empty((block.cols.size, uc.size), np.float32)
            for i, c in enumerate(uc):
                a = np.searchsorted(rows, fam.row[cp.mother[c]])
                b = np.searchsorted(rows, fam.row[cp.father[c]])
                out[:, i] = block.g[a] + block.g[b]
            return out
    X, g, d = mixed_fixture()
    kids = d['kids']
    r = fi.impute(X, g, [RowMean('rowmean'), 'uaf_pop'], targets=kids, block_snps=10)
    cov = fi.Coverage(g, kids).token('trio')
    assert (r.source == np.where(cov, 'rowmean', 'uaf_pop')).all()
    pp = g.parents_of(kids)
    want = X[pp.mother_row[cov]] + X[pp.father_row[cov]]                 # NaN where a call is missing
    assert np.allclose(r.par_sum[cov], want, atol=1e-6, equal_nan=True)
    assert np.isnan(r.theta[r.target[cov]]).all()                           # block methods: NaN accuracies
    assert not np.isnan(r.par_sum[~cov]).any()


# ---- fam_impute.v1 ------------------------------------------------------------------------------------------

def test_fixed_point():
    x = np.array([0.0, 4.0, 2.0, 1e-5, 3.99999, np.nan, 1.2345678, -0.5, 4.5])
    e = fi.encode_u16(x)
    assert e.dtype == np.uint16 and e[5] == 65535 and e[1] == 65534 and e[0] == 0
    dcd = fi.decode_u16(e)
    assert np.isnan(dcd[5])
    ok = np.isfinite(x) & (x >= 0) & (x <= 4)
    assert np.abs(dcd[ok] - x[ok]).max() <= 2.0 / 65534 + 1e-9 < 6e-5
    assert dcd[7] == 0 and dcd[8] == np.float32(4.0)                  # clipped
    stored = fi.encode_u16(np.random.default_rng(0).uniform(0, 4, (30, 7)))
    v = fi.FixedPointView(stored)
    full = fi.decode_u16(stored).T
    assert v.shape == (7, 30) and np.array_equal(np.asarray(v), full)
    assert np.array_equal(v[[3, 1]], full[[3, 1]]) and np.array_equal(v[2], full[2])
    assert np.array_equal(v[2:5], full[2:5]) and v[2, 4] == full[2, 4]
    assert np.array_equal(v[:, 5:9], full[:, 5:9]) and np.array_equal(v[[1, 2], 3:6], full[[1, 2], 3:6])


def fam_table(n, shuffle=False, seed=0):
    import pandas as pd
    ids = np.array(['i%d' % k for k in range(n)])
    return pd.DataFrame({'FID': 'f' + ids, 'IID': ids, 'PID': '0', 'MID': '0', 'SEX': 0,
                         'PHENO': -9})


def test_v1_round_trip():
    X, g, d = mixed_fixture()
    kids = d['kids']
    bed = Bed.from_dosage(X, fam=fam_table(X.shape[0]))
    with tempfile.TemporaryDirectory() as tmp:
        for dtype in ('float32', 'uint16'):
            prefix = os.path.join(tmp, 'sub', 'run_' + dtype)
            mem = fi.impute(bed, g, ['observed', 'uaf_pop'], targets=kids, dtype=dtype)
            res = fi.impute(bed, g, ['observed', 'uaf_pop'], targets=kids, dtype=dtype, out=prefix)
            for suffix in ('par_sum.npy', 'bim', 'probands.tsv', 'targets.tsv', 'json'):
                assert os.path.exists('%s.%s' % (prefix, suffix)), suffix
            stored = np.load(prefix + '.par_sum.npy')
            assert stored.shape == (53, res.n_targets) and str(stored.dtype) == (
                'float32' if dtype == 'float32' else 'uint16')
            man = json.load(open(prefix + '.json'))
            assert man['format'] == 'fam_impute.v1' and man['scale'] == 'par_sum_0_4'
            assert man['counted_allele'] == 'A1' and man['n_snps'] == 53
            assert man['n_targets'] == res.n_targets and man['dtype'] == dtype
            assert man['mean_model'] == {'kind': 'pop', 'n_pcs': 0} and man['weights'] is None
            assert man['kinship'] == 'expected' and len(man['source_bim_sha1']) == 40
            if dtype == 'uint16':
                assert man['fixed_point_scale'] == 16383.5 and man['missing_code'] == 65535
                assert isinstance(res.target_par_sum, fi.FixedPointView)
            else:
                assert 'fixed_point_scale' not in man
            # read back, aligned to fam by FID/IID, and by the row column
            rd = fi.read_v1(prefix, fam=bed.fam)
            rd2 = fi.read_v1(prefix)
            for r in (rd, rd2):
                assert np.array_equal(r.individuals, res.individuals)
                assert np.array_equal(r.target, res.target)
                assert np.array_equal(r.source, res.source)
                assert np.array_equal(r.parent_status, res.parent_status)
                assert np.array_equal(r.theta, res.theta, equal_nan=True)
                assert np.array_equal(r.target_ids, res.target_ids)
                assert r.method == res.method
                assert np.array_equal(np.asarray(r.target_par_sum), np.asarray(res.target_par_sum),
                                      equal_nan=True)
            assert np.array_equal(rd.mother_row, res.mother_row) and rd.n_rows == X.shape[0]
            # file result = in-memory result (exact for float32, 6e-5 for uint16)
            a, b = np.asarray(res.target_par_sum), np.asarray(mem.target_par_sum)
            assert np.array_equal(np.isnan(a), np.isnan(b))
            tol = 0.0 if dtype == 'float32' else 6e-5
            assert np.nanmax(np.abs(a - b)) <= tol
            # and the in-memory float32 run: error of the fixed point against the float32 values
            ref = np.asarray(fi.impute(bed, g, ['observed', 'uaf_pop'], targets=kids).target_par_sum)
            assert np.nanmax(np.abs(a - ref)) <= (1e-6 if dtype == 'float32' else 6e-5)
            # write_v1 of an in-memory result gives the same fileset content
            p2 = os.path.join(tmp, 'again_' + dtype)
            fi.write_v1(mem, p2, bim=bed.bim, ids=bed.fam)
            rd3 = fi.read_v1(p2, fam=bed.fam)
            assert np.array_equal(np.asarray(rd3.target_par_sum), a, equal_nan=True)
            assert open(prefix + '.probands.tsv').read() == open(p2 + '.probands.tsv').read()
            assert open(prefix + '.bim').read() == open(p2 + '.bim').read()
            assert json.load(open(p2 + '.json')) == man
        # byte-identical filesets across block sizes and thread counts
        for suffix in ('par_sum.npy', 'probands.tsv', 'targets.tsv', 'bim', 'json'):
            other = os.path.join(tmp, 'other')
            if suffix == 'par_sum.npy':
                fi.impute(bed, g, ['observed', 'uaf_pop'], targets=kids, dtype='uint16', out=other,
                          block_snps=7, n_threads=2)
            a = open(os.path.join(tmp, 'sub', 'run_uint16.' + suffix), 'rb').read()
            assert a == open('%s.%s' % (other, suffix), 'rb').read(), suffix
        # the probands table: header, parents as IIDs, '0' for a missing parent, NA source
        import pandas as pd
        pr = pd.read_csv(os.path.join(tmp, 'sub', 'run_float32.probands.tsv'), sep='\t',
                         dtype=str, keep_default_na=False)
        assert list(pr.columns) == ['FID', 'IID', 'target', 'mother_iid', 'father_iid',
                                    'status_mother', 'status_father', 'oriented', 'source',
                                    'theta', 'theta_perp', 'tau2', 'row', 'theta_perp_from',
                                    'tp_nuclear', 'tp_relatives', 'tp_deg2', 'tp_deg3', 'tp_deg4',
                                    'mean_model', 'mean_weight', 'nu_direct', 'theta_perp_emp']
        assert pr['FID'][0] == 'f' + pr['IID'][0]
        # the information profile reads back as written
        rp = fi.read_v1(os.path.join(tmp, 'sub', 'run_float32'), fam=bed.fam)
        mem32 = fi.impute(bed, g, ['observed', 'uaf_pop'], targets=kids)
        f1, f2 = rp.frame(), mem32.frame()
        for c in ('theta_perp_from', 'mean_model'):
            assert f1[c].tolist() == f2[c].tolist()
        for c in ('tp_nuclear', 'tp_relatives', 'mean_weight'):
            assert np.allclose(f1[c], f2[c], equal_nan=True)
        assert (pr['mother_iid'] == '0').sum() > 0 and (pr['mother_iid'] != '0').sum() > 0
        tg = pd.read_csv(os.path.join(tmp, 'sub', 'run_float32.targets.tsv'), sep='\t')
        assert list(tg.columns) == ['target', 'target_id', 'n_probands']
        assert tg['n_probands'].sum() == kids.size
        # alignment: a differently ordered fam is matched by FID/IID, an absent proband refused
        sh = bed.fam.iloc[::-1].reset_index(drop=True)
        rows = fi.read_v1(os.path.join(tmp, 'sub', 'run_float32'), fam=sh)
        assert rows.individuals.tolist() == sorted(X.shape[0] - 1 - kids)
        assert raises(ValueError, fi.read_v1, os.path.join(tmp, 'sub', 'run_float32'),
                      fam=bed.fam.iloc[:10])
        # uncovered probands: all-NaN target column, 65535 in uint16
        un = fi.impute(bed, g, 'observed', targets=kids, dtype='uint16', out=os.path.join(tmp, 'un'))
        nul = un.target[un.source == ''][0]
        assert (np.load(os.path.join(tmp, 'un.par_sum.npy'))[:, nul] == 65535).all()
        # no bim / fam (dense input): placeholders, row numbers as ids
        pd_ = os.path.join(tmp, 'dense')
        fi.impute(X, g, 'uaf_pop', targets=kids, out=pd_)
        assert len(open(pd_ + '.bim').read().splitlines()) == 53
        assert fi.read_v1(pd_).individuals.tolist() == kids.tolist()


def test_rdr_args_feed_grm_rdr():
    """The in-memory result goes straight into grm.rdr: observed = the trio's parents."""
    d = trios(50, 30, seed=8)
    g = graph(d)

    def dense(S, k):
        n, A, o = S.n, np.zeros((S.n, S.n)), 0
        g = S.G[k].astype(np.float64)
        for j in range(n):
            A[j:, j] = g[o:o + n - j]
            o += n - j
        return (A + np.tril(A, -1).T) / S.wt[k]

    f = np.clip(d['G'].mean(0) / 2, 0.05, 0.95)
    for G, kw in ((d['G'], {}), (with_missing(d['G'], 0.05, 1), {'freq': f})):
        r = fi.impute(G, g, 'observed', targets=d['kids'], **kw)       # fill 2 p, as rdr does
        ref = grm.rdr(G, mother=d['mo'], father=d['fa'], rows=d['kids'], **kw)
        got = grm.rdr(G, **r.rdr_args(), **kw)
        assert got.names == ref.names and list(got.n_snps) == list(ref.n_snps)
        for k in range(3):
            assert np.allclose(dense(got, k), dense(ref, k), atol=1e-4)


def test_result_options_and_messages():
    d = trios(10, 6, seed=0)
    g = graph(d)
    logged = []
    r = fi.impute(d['G'], g, 'uaf_pop', targets=d['kids'], log=logged.append, block_snps=4)
    assert logged == r.messages and r.options['block_snps'] == 4 and r.options['dtype'] == 'float32'
    assert r.timing['total'] >= 0 and r.n_rows == d['G'].shape[0]
    assert np.isclose(r.get('theta').estimate, 0.5)
    json.dumps(r.to_dict())
    assert r.frame()['source'].unique().tolist() == ['uaf_pop']


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
