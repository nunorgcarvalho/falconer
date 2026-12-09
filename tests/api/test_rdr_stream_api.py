#!/usr/bin/env python3
"""falconer.rdr.fit_streaming / rdr.operators: randomized Haseman-Elston RDR from genotypes,
against falconer.rdr.fit on falconer.grm.rdr's matrices built from the same genotypes.

    python3 tests/api/test_rdr_stream_api.py        (or: pytest tests/api)

Every part computed exactly (R_k A, y'R y, the traces and diagonals, the covariate terms, the
frequencies) must agree with the exact route to single precision (grm.rdr holds the matrices
in single precision), for each way of giving the parents; the probe traces must be unbiased;
the fit must approach the exact one as probes are added.  Simulated genotypes, one thread."""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from falconer import grm, he, rdr, rdr_stream  # noqa: E402
from test_he_stream_api import close, pack  # noqa: E402

_DATA = {}


def data():
    """120 nuclear families (two parents, two children), 700 sites with 1% missing calls,
    parents and children as rows of one genotype matrix; a phenotype on the children with one
    missing value, two PCs, one covariate, and noisy parental sums."""
    if 'd' not in _DATA:
        rng = np.random.default_rng(11)
        nf, m = 120, 700
        P = rng.binomial(2, rng.uniform(0.05, 0.5, m), (2 * nf, m)).astype(np.float64)
        mo, fa = np.arange(nf), np.arange(nf, 2 * nf)
        kids = [rng.binomial(1, P[mo] / 2) + rng.binomial(1, P[fa] / 2) for _ in range(2)]
        G = np.vstack([P] + kids).astype(np.float64)
        G[rng.random(G.shape) < 0.01] = np.nan
        N = G.shape[0]
        mother, father = np.full(N, -1), np.full(N, -1)
        mother[2 * nf:], father[2 * nf:] = np.r_[mo, mo], np.r_[fa, fa]
        n = 2 * nf
        y = rng.normal(size=n)
        y[5] = np.nan
        pcs = rng.normal(size=(n, 2))
        X = rng.normal(size=(n, 1))
        kid_rows = np.arange(2 * nf, N)
        S = (np.nan_to_num(G[mother[kid_rows]]) + np.nan_to_num(G[father[kid_rows]])
             + rng.normal(0, 0.1, (n, m)))
        S[rng.random(S.shape) < 0.01] = np.nan
        _DATA['d'] = dict(G=G, N=N, mother=mother, father=father, y=y, pcs=pcs, X=X,
                          kid_rows=kid_rows, S=S, nf=nf, rng=rng)
    return _DATA['d']


def exact_parts(E, ops, y, Xc, what):
    """The exactly computed parts against grm.rdr + he.fit."""
    rng = np.random.default_rng(1)
    A = rng.normal(size=(ops.n, 3))
    for k in range(3):
        close(ops.symv(k, A), E.symv(k, A), 2e-5, '%s: R_%d A' % (what, k),
              atol=2e-6 * np.abs(E.symv(k, A)).max())
    ex = he.fit(E, y, Xc)
    st = rdr_stream._he_fit(ops, y, Xc, n_probes=8, se=None)
    close(st.q, ex.q, 1e-5, '%s: q' % what, atol=1e-6 * np.abs(ex.q).max())
    close(st.M[:, 3], ex.M[:, 3], 1e-5, '%s: trace column' % what,
          atol=1e-6 * np.abs(ex.M[:, 3]).max())
    close(np.nan_to_num(ops.freq), np.nan_to_num(E.freq), 1e-12, '%s: p_o' % what)
    close(np.nan_to_num(ops.freq_parents), np.nan_to_num(E.freq_parents), 1e-12, '%s: p_par' % what)
    assert ops.n_snps == int(E.n_snps[0]), what


def test_exact_parts_every_parent_form():
    d = data()
    G, mo, fa, kid = d['G'], d['mother'], d['father'], d['kid_rows']
    Xc = np.column_stack([d['X'], d['pcs']])
    # true parents as rows of geno: dense and packed
    for nm, geno in (('dense', G), ('packed', (pack(G), d['N']))):
        exact_parts(grm.rdr(geno, mo, fa), rdr.operators(geno, mo, fa, n_blocks=6), d['y'], Xc,
                    'index ' + nm)
    # aligned parental genotypes: a packed mother and a dense father
    Gk = G[kid]
    Mg, Fg = G[mo[kid]], G[fa[kid]]
    Mp = (pack(Mg), len(kid))
    exact_parts(grm.rdr(Gk, Mp, Fg), rdr.operators(Gk, Mp, Fg, n_blocks=5), d['y'], Xc, 'pair')
    # dense parental sums, and the same stored once per family (values_mt, target_of)
    S = d['S']
    exact_parts(grm.rdr(Gk, parental_sum=S), rdr.operators(Gk, parental_sum=S, n_blocks=4),
                d['y'], Xc, 'sum')
    nf = d['nf']
    tof = np.r_[np.arange(nf), np.arange(nf)]
    vals = np.ascontiguousarray(S[:nf].T, dtype=np.float32)          # sibling 1's row per family
    Sx = np.vstack([S[:nf], S[:nf]]).astype(np.float32).astype(np.float64)   # as stored
    exact_parts(grm.rdr(Gk, parental_sum=Sx), rdr.operators(Gk, parental_sum=(vals, tof), n_blocks=4),
                d['y'], Xc, 'target')
    # external frequencies and a subset of offspring rows
    f = np.clip(np.nanmean(G, axis=0) / 2, 0.01, 0.99)
    rows = kid[::2]
    E = grm.rdr(G, mo, fa, rows=rows, freq=f)
    ops = rdr.operators(G, mo, fa, rows=rows, freq=f, n_blocks=3)
    sub = np.arange(0, len(kid), 2)
    exact_parts(E, ops, d['y'][sub], Xc[sub], 'freq + rows')


def test_probe_traces_are_unbiased():
    d = data()
    E = grm.rdr(d['G'], d['mother'], d['father'])
    ops = rdr.operators(d['G'], d['mother'], d['father'], n_blocks=5)
    Xc = np.column_stack([d['X'], d['pcs']])
    ex = he.fit(E, d['y'], Xc)
    Ms = np.array([rdr_stream._he_fit(ops, d['y'], Xc, n_probes=10, seed=s, se=None).M
                   for s in range(150)])
    z = (Ms.mean(0) - ex.M) / (Ms.std(0) / np.sqrt(len(Ms)) + 1e-300)
    assert np.all(np.abs(z[:3, :3]) < 4), z[:3, :3]
    close(Ms.mean(0)[:3, :3], ex.M[:3, :3], 0.02, 'mean probe M')


def test_many_probes_approach_exact_fit():
    """The whole RDR fit (PCs, direct PCs, a covariate, a missing phenotype) with 1000 probes
    against rdr.fit(method='he') on grm.rdr: the PC parts are exact given the components."""
    d = data()
    E = grm.rdr(d['G'], d['mother'], d['father'])
    dp = d['pcs'] + d['rng'].normal(size=d['pcs'].shape)
    ex = rdr.fit(E, d['y'], d['pcs'], d['X'], method='he', direct_pcs=dp)
    st = rdr.fit_streaming(d['G'], d['y'], d['pcs'], d['X'], mother=d['mother'],
                           father=d['father'], direct_pcs=dp, n_probes=1000, n_blocks=10, seed=3)
    assert st.n == ex.n and st.fit.n_probes == 1000 and st.fit.seed == 3
    assert np.array_equal(st.individuals, ex.individuals)
    sd = np.asarray(ex.var_se)
    assert np.all(np.abs(st.var - ex.var) < 0.15 * sd), (st.var, ex.var, sd)
    for e1, e2 in zip(ex.table(), st.table()):
        if e1.name.startswith('pc_'):
            assert abs(e1.estimate - e2.estimate) < 0.05 * max(abs(e1.estimate), e1.se), e1.name
    assert np.all(np.isfinite(st.var_se)) and st.fit.se_method == 'jackknife'


def test_reuse_subset_and_errors():
    d = data()
    ops = rdr.operators(d['G'], d['mother'], d['father'], n_blocks=4)
    r1 = rdr.fit_streaming(ops, d['y'], d['pcs'], n_probes=20, se=None)
    r2 = rdr.fit(ops, d['y'], d['pcs'], method='he', n_probes=20, se=None)
    close(r1.var, r2.var, 1e-12, 'fit_streaming = fit on operators')
    # a subset of the operators is the same as dropping the phenotype there
    keep = np.flatnonzero(np.isfinite(d['y']))
    r3 = rdr.fit(ops.subset(keep), d['y'][keep], d['pcs'][keep], method='he', n_probes=20, se=None)
    close(r3.var, r1.var, 1e-10, 'subset = missing phenotype')
    for bad, kw in ((dict(method='reml'), {}), (dict(method='he', pc_effect='random'), {})):
        try:
            rdr.fit(ops, d['y'], d['pcs'], **bad)
        except ValueError:
            pass
        else:
            raise AssertionError('accepted %s' % bad)
    try:
        rdr.fit_streaming(ops, d['y'], mother=d['mother'], father=d['father'])
    except ValueError:
        pass
    else:
        raise AssertionError('accepted parents with an RDROperators')
    r4 = rdr.fit_streaming(ops, d['y'], n_probes=20, diagonal=True)
    assert r4.fit.diagonal and r4.fit.n_blocks == 4


def test_sandwich_approaches_exact_and_auto_default():
    """se='sandwich' on the operators gives the exact route's sandwich (he.fit with exact
    traces) for true parents (rows of geno) and parental sums; se='auto' (the default) is the
    sandwich for parental sums and the jackknife over sites for parental genotypes."""
    d = data()
    kid = d['kid_rows']
    forms = (('index', grm.rdr(d['G'], d['mother'], d['father']),
              rdr.operators(d['G'], d['mother'], d['father'], n_blocks=5)),
             ('sum', grm.rdr(d['G'][kid], parental_sum=d['S']),
              rdr.operators(d['G'][kid], parental_sum=d['S'], n_blocks=5)))
    for what, E, ops in forms:
        ex = rdr.fit(E, d['y'], d['pcs'], d['X'], method='he', n_probes=0)
        st = rdr.fit(ops, d['y'], d['pcs'], d['X'], method='he', n_probes=2000, seed=4,
                     se='sandwich', se_probes=2000)
        assert st.fit.se_method == 'sandwich' and st.fit.se_probes == 2000, what
        close(st.var_se, ex.var_se, 0.05, what + ': var se')
        close([st.v_direct_se, st.v_nondirect_se], [ex.v_direct_se, ex.v_nondirect_se], 0.05,
              what + ': totals se')
        auto = rdr.fit(ops, d['y'], d['pcs'], d['X'], method='he', n_probes=20)
        assert auto.fit.se_method == ('sandwich' if what == 'sum' else 'jackknife'), what
        assert np.all(np.isfinite(auto.var_se)), what
        if what == 'sum':
            assert auto.fit.se_probes == 20, what                         # the default
    try:
        rdr.fit(ops, d['y'], method='he', se='bootstrap')
    except ValueError as e:
        assert 'se must be' in str(e)
    else:
        raise AssertionError('accepted se=bootstrap')


TESTS = [test_exact_parts_every_parent_form, test_probe_traces_are_unbiased,
         test_many_probes_approach_exact_fit, test_reuse_subset_and_errors,
         test_sandwich_approaches_exact_and_auto_default]

if __name__ == '__main__':
    ok = 0
    for t in TESTS:
        t0 = time.time()
        t()
        ok += 1
        print('%-50s ok  (%.1f s)' % (t.__name__, time.time() - t0))
    print('\n%d / %d passed' % (ok, len(TESTS)))
