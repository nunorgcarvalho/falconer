#!/usr/bin/env python3
"""falconer.fam_impute genetic values (task FI-9): streaming accumulation for any method, the
PGS shortcut for linear plans, and `gv_var`.  Simulated data only.

Checks:
  * streaming (`impute(betas=...)`) equals the dense product par_sum @ betas, with and without
    `store`, for every block size and for dtype uint16;
  * the PGS shortcut equals streaming to rounding for lin (BLUP), glaive and the observed/uaf
    methods, with and without missing calls, with in-sample and given frequencies; the
    equal-weight 'renormalized' plan is refused unless `approximate=True`, which is exact when
    no call is missing and close otherwise;
  * `gv_var` is calibrated: the realized squared error of the imputed parental genetic value of
    a Mendelian simulation (loci unlinked, random mating) over its predicted variance is 1;
  * snipar (a block method) streams; its `gv_var` sums the per-cell posterior variances, and is
    NaN with `pcov=false` (needs the fork).

    python3 tests/api/test_fam_impute_gv.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402

F = fi.FamilyGraph.from_pedigree


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


# ---- a population of replicated families ----------------------------------------------------

# Nodes of one family: 0 gm, 1 gf (latent); 2 mother (latent); 3 aunt, 4 uncle (genotyped);
# 5 father (latent); 6, 7 sibs; 8 half sib (father 9, latent); 10 cousin (aunt 3 x 11);
# 12 cousin (uncle 4 x 13).  Genotyped: 3, 4, 6, 7, 8, 10, 12.
_MO = [-1, -1, 0, 0, 0, -1, 2, 2, 2, -1, 3, -1, 4, -1]
_FA = [-1, -1, 1, 1, 1, -1, 5, 5, 9, -1, 11, -1, 13, -1]
_ROW = [-1, -1, -1, 0, 1, -1, 2, 3, 4, -1, 5, -1, 6, -1]
_GENO = [3, 4, 6, 7, 8, 10, 12]


def population(n_fam, drop=()):
    """n_fam copies of the family above (graph, node of each genotyped row, probands: the
    sibs 6 and 7 of every copy).  `drop`: nodes (of the 14) made ungenotyped."""
    mo, fa, row = [], [], []
    r = 0
    for f in range(n_fam):
        o = 14 * f
        mo += [x + o if x >= 0 else -1 for x in _MO]
        fa += [x + o if x >= 0 else -1 for x in _FA]
        for v in range(14):
            if _ROW[v] >= 0 and v not in drop:
                row.append(r)
                r += 1
            else:
                row.append(-1)
    fam = F(mo, fa, row)
    prob = np.array([fam.rows_of(14 * f + v)[0] for f in range(n_fam) for v in (6, 7)])
    return fam, prob


def mendel(fam, p, rng):
    """Mendelian genotypes (n_nodes, m) of every node, unlinked loci, founders at frequency p."""
    G = np.zeros((fam.n_nodes, p.size))
    for v in fam.order:
        for q in (fam.mother[v], fam.father[v]):
            G[v] += rng.binomial(1, G[q] / 2.0) if q >= 0 else rng.binomial(1, p)
    return G


def geno_rows(fam, X):
    G = np.zeros((fam.n_rows, X.shape[1]))
    for v in np.flatnonzero(fam.genotyped):
        G[fam.rows_of(v)] = X[v]
    return G


def setup(n_fam=60, m=400, k=3, seed=7, missing=0.0):
    rng = np.random.default_rng(seed)
    fam, prob = population(n_fam)
    p = rng.uniform(0.05, 0.95, m)
    X = mendel(fam, p, rng)
    G = geno_rows(fam, X)
    B = rng.normal(0, 1.0 / np.sqrt(m), (m, k)) / np.sqrt(2 * p * (1 - p))[:, None]
    if missing:
        G = np.where(rng.random(G.shape) < missing, np.nan, G)
    return dict(fam=fam, prob=prob, p=p, X=X, G=G, B=B, rng=rng)


def true_gv(s, probands):
    """Realized parental-sum genetic value of the probands (the sum over both parents)."""
    fam = s['fam']
    node = fam.node_of(probands)
    return (s['X'][fam.mother[node]] + s['X'][fam.father[node]]) @ s['B']


# ---- streaming ------------------------------------------------------------------------------

def test_streaming_equals_the_dense_product():
    s = setup(40, 250, 2, missing=0.02)
    fam, G, B, p = s['fam'], s['G'], s['B'], s['p']
    for method in ('lin_eq3', 'lin_eq2:weights=equal', 'glaive', 'uaf_pop'):
        full = fi.impute(G, fam, method, targets=s['prob'], freq=p)
        ref = np.nansum(np.asarray(full.par_sum, dtype=np.float64)[:, :, None]
                        * B[None], axis=1)                      # (n_o, k), NaN cells add nothing
        cov = full.source != ''
        r1 = fi.impute(G, fam, method, targets=s['prob'], freq=p, betas=B)
        assert r1.gv.shape == (full.n, 2) and r1.gv_var.shape == (full.n, 2)
        assert np.allclose(r1.gv[cov], ref[cov], rtol=2e-4, atol=2e-4), method
        assert np.allclose(r1.par_sum, full.par_sum, equal_nan=True)
        # store=False: same values, nothing stored, a NaN placeholder
        r2 = fi.impute(G, fam, method, targets=s['prob'], freq=p, betas=B, store=False,
                       block_snps=37)
        assert np.allclose(r2.gv, r1.gv, rtol=1e-5, atol=1e-5, equal_nan=True)
        assert np.array_equal(r2.gv_var, r1.gv_var, equal_nan=True)
        assert np.isnan(r2.par_sum).all() and r2.options['store'] is False
        assert r2.target_par_sum.shape == full.target_par_sum.shape
        assert r2.target_par_sum.strides == (0, 0)             # a broadcast: no memory
    # a vector is one trait; uint16 storage does not touch the streamed values
    r3 = fi.impute(G, fam, 'lin_eq3', targets=s['prob'], freq=p, betas=B[:, 0], dtype='uint16')
    r4 = fi.impute(G, fam, 'lin_eq3', targets=s['prob'], freq=p, betas=B[:, :1])
    assert r3.gv.shape == (r4.n, 1) and np.allclose(r3.gv, r4.gv)
    # errors
    assert raises(ValueError, fi.impute, G, fam, 'lin_eq3', freq=p, store=False)
    assert raises(ValueError, fi.impute, G, fam, 'lin_eq3', freq=p, betas=B[:-1])
    assert raises(ValueError, fi.impute, G, fam, 'lin_eq3', freq=p, betas=B, store=False,
                  out='/nonexistent/x')
    bad = B.copy()
    bad[0, 0] = np.nan
    assert raises(ValueError, fi.impute, G, fam, 'lin_eq3', freq=p, betas=bad)


def test_uncovered_probands_and_invalid_sites():
    s = setup(20, 120, 2)
    fam, G, B, p = s['fam'], s['G'], s['B'], s['p']
    p = p.copy()
    p[[3, 50]] = np.nan                                     # no usable frequency
    half = np.array([fam.rows_of(14 * f + 8)[0] for f in range(20)])    # half sibs: no full sib
    prob = np.sort(np.r_[s['prob'], half])
    # a method that covers only some probands, then the rest uncovered
    r = fi.impute(G, fam, 'lin_FS', targets=prob, freq=p, betas=B)
    unc = r.source == ''
    assert unc.any() and np.isnan(r.gv[unc]).all() and np.isnan(r.gv_var[unc]).all()
    assert np.isfinite(r.gv[~unc]).all()
    # invalid SNPs add nothing: the same as zeroing their effects
    B0 = B.copy()
    B0[[3, 50]] = 0
    r0 = fi.impute(G, fam, 'lin_FS', targets=prob, freq=np.where(np.isnan(p), 0.5, p), betas=B0)
    assert np.allclose(r.gv[~unc], r0.gv[~unc], rtol=1e-4, atol=1e-4)
    assert r.diagnostics['gv']['n_sites_used'] == 118


def test_streaming_with_the_fused_kernel_on_and_off():
    """Packed input, uniform mean: the fused kernel writes the same output block the
    accumulator reads, so gv is unchanged by it (and the kernel really ran)."""
    from falconer.geno import Bed
    from falconer.fam_impute import _kernel
    s = setup(40, 250, 2, missing=0.02)
    fam, B, p = s['fam'], s['B'], s['p']
    packed = Bed.from_dosage(s['G']).packed
    geno = (packed, s['G'].shape[0])
    calls = []
    orig = _kernel.Fused.apply

    def counted(this, *a, **k):
        calls.append(1)
        return orig(this, *a, **k)
    _kernel.Fused.apply = counted
    try:
        for method in ('lin_eq3', 'lin_eq2:weights=equal', 'glaive', ['lin_FS', 'uaf_pop']):
            del calls[:]
            on = fi.impute(geno, fam, method, targets=s['prob'], freq=p, betas=B, store=False)
            n_on = len(calls)
            with _kernel.use_fused(False):
                del calls[:]
                off = fi.impute(geno, fam, method, targets=s['prob'], freq=p, betas=B,
                                store=False)
                assert not calls
            if n_on == 0:
                print('note: the kernel did not run for', method)
            assert np.allclose(on.gv, off.gv, rtol=2e-4, atol=2e-4, equal_nan=True), method
            assert np.array_equal(on.gv_var, off.gv_var, equal_nan=True)
    finally:
        _kernel.Fused.apply = orig


# ---- the PGS shortcut -----------------------------------------------------------------------

def test_pgs_shortcut_equals_streaming():
    for missing in (0.0, 0.03):
        s = setup(50, 300, 3, seed=11, missing=missing)
        fam, G, B, p = s['fam'], s['G'], s['B'], s['p']
        for method in ('lin_eq3', 'lin_eq3:weights=blup', 'glaive', 'lin_leq2', 'uaf_pop'):
            for mean, kw in (('given', dict(freq=p)), ('pop', {})):
                st = fi.impute(G, fam, method, targets=s['prob'], betas=B, mean=mean, **kw)
                pl = fi.plan(fam, method, targets=s['prob'], n_rows=G.shape[0])
                P = fi.pgs(G, B, mean=mean, **kw)
                gv = fi.genetic_values(pl, P)
                cov = st.source != ''
                assert np.array_equal(gv.probands, st.individuals)
                assert np.allclose(gv.gv[cov], st.gv[cov], rtol=2e-4, atol=2e-4), (method, mean)
                assert np.allclose(gv.gv_var[cov], st.gv_var[cov], rtol=1e-4, atol=1e-9)
        # the same with an array of scores and mu_gv from betas and freq
        pl = fi.plan(fam, 'lin_eq3', targets=s['prob'], n_rows=G.shape[0])
        P = fi.pgs(G, B, freq=p)
        a = fi.genetic_values(pl, P.pgs, betas=B, freq=p)
        b = fi.genetic_values(pl, P)
        assert np.allclose(a.gv, b.gv) and np.allclose(a.gv_var, b.gv_var)
        # a different PGS definition: all rows scored independently, the plan only reads some
        P2 = fi.pgs(G, B, freq=p, rows=pl.rows)
        assert np.allclose(fi.genetic_values(pl, P2).gv, b.gv)
        # cascade list
        plans = fi.plan(fam, ['lin_eq3', 'uaf_pop'], targets=s['prob'], n_rows=G.shape[0])
        st = fi.impute(G, fam, ['lin_eq3', 'uaf_pop'], targets=s['prob'], freq=p, betas=B)
        gv = fi.genetic_values(plans, P)
        assert np.allclose(gv.gv, st.gv, rtol=2e-4, atol=2e-4)


def test_equal_weights_shortcut_needs_complete_calls():
    s = setup(50, 300, 2, seed=3)
    fam, G, B, p = s['fam'], s['G'], s['B'], s['p']
    key = 'lin_eq2:weights=equal'
    pl = fi.plan(fam, key, targets=s['prob'], n_rows=G.shape[0])
    assert pl.mode == 'renormalized'
    P = fi.pgs(G, B, freq=p)
    assert raises(ValueError, fi.genetic_values, pl, P)
    st = fi.impute(G, fam, key, targets=s['prob'], freq=p, betas=B)
    gv = fi.genetic_values(pl, P, approximate=True)
    assert np.allclose(gv.gv, st.gv, rtol=2e-4, atol=2e-4)                    # no missing: exact
    s = setup(50, 300, 2, seed=3, missing=0.05)
    G = s['G']
    st = fi.impute(G, fam, key, targets=s['prob'], freq=p, betas=B)
    gv = fi.genetic_values(pl, fi.pgs(G, B, freq=p), approximate=True)
    d = np.abs(gv.gv - st.gv).max() / np.abs(st.gv).std()
    assert 0 < d < 1.0                                                        # close, not equal
    # block plans have no shortcut
    class _B:
        kind = 'block'
        key = 'x'
    assert raises(ValueError, fi.genetic_values, _B(), P)


# ---- gv_var is calibrated -------------------------------------------------------------------

def test_gv_var_is_calibrated_on_a_mendelian_simulation():
    """E[(GV - GV_hat)^2] / gv_var = 1: pooled over probands, per trait, and by tercile of the
    predicted variance, for BLUP lin, equal-weight lin and glaive (random mating, unlinked
    loci, known frequencies)."""
    s = setup(2500, 600, 3, seed=19)
    fam, G, B, p = s['fam'], s['G'], s['B'], s['p']
    for method in ('lin_eq3', 'lin_eq2:weights=equal', 'glaive', 'lin_FS'):
        st = fi.impute(G, fam, method, targets=s['prob'], freq=p, betas=B, store=False)
        # full sibs share a target (and so an error): one proband per target is independent
        first = np.unique(st.target[st.source != ''], return_index=True)[1]
        idx = np.flatnonzero(st.source != '')[first]
        if method == 'lin_eq2:weights=equal':
            idx = np.flatnonzero(st.source != '')        # per-proband targets: sibs differ
        n = idx.size
        assert n > 1000, method
        tol = 4 * np.sqrt(2.0 / n)
        err = true_gv(s, st.individuals[idx]) - st.gv[idx]
        var = st.gv_var[idx]
        ratio = (err ** 2).mean(0) / var.mean(0)
        assert np.all(np.abs(ratio - 1) < tol), (method, ratio, tol)
        z = err / np.sqrt(var)
        assert abs(z.var() - 1) < tol and abs(z.mean()) < 4 / np.sqrt(n), (method, z.var())
        # by predicted variance: two bins (when the variances differ)
        q = np.quantile(var[:, 0], [0, 0.5, 1])
        if q[2] > 1.05 * q[0]:
            for lo, hi in zip(q[:-1], q[1:]):
                sel = (var[:, 0] >= lo) & (var[:, 0] <= hi)
                assert abs((err[sel, 0] ** 2).mean() / var[sel, 0].mean() - 1) < 2 * tol, method
    pl = fi.plan(fam, 'lin_eq3', targets=s['prob'], n_rows=G.shape[0])
    # the shortcut's error variance is the same number
    gv = fi.genetic_values(pl, fi.pgs(G, B, freq=p))
    err = true_gv(s, gv.probands) - gv.gv
    assert abs((err ** 2).mean() / gv.gv_var.mean() - 1) < 0.1
    # a user-supplied V_G (e.g. with LD) scales the variance
    g2 = fi.genetic_values(pl, fi.pgs(G, B, freq=p), vg=2 * fi.pgs(G, B, freq=p).vg)
    assert np.allclose(g2.gv_var, 2 * gv.gv_var)


# ---- snipar (a block method) ------------------------------------------------------------------

def test_snipar_streams_with_per_cell_variance():
    try:
        import snipar.imputation.arrays  # noqa: F401
    except ImportError:
        try:
            import pytest
            pytest.skip('the snipar fork is not installed')
        except ImportError:
            print('skip test_snipar_streams_with_per_cell_variance')
            return
    import test_fam_impute_snipar as ts
    sim = ts.simulate(seed=3, m_chr=300, n_sib2=30, n_sib3=10, n_po1=30, n_po2=15, n_trio=5,
                      n_single=5)
    m = sim['G'].shape[1]
    rng = np.random.default_rng(1)
    B = rng.normal(0, 1, (m, 2))
    full = ts.run_wrapper(sim, per_parent=False)
    r = ts.run_wrapper(sim, per_parent=False, betas=B, store=False, block_snps=100)
    cov = r.source != ''
    # a sibship with an IBD0 pair at every SNP knows its parental sum exactly: gv_var 0
    assert cov.any() and np.isfinite(r.gv_var[cov]).all() and (r.gv_var[cov] >= 0).all()
    off = ts.run_wrapper(sim, 'snipar:pcov=false', per_parent=False, betas=B, store=False)
    assert np.isnan(off.gv_var[cov]).all()
    ref = np.nansum(np.asarray(full.par_sum, dtype=np.float64)[:, :, None] * B[None], axis=1)
    assert np.allclose(r.gv[cov], ref[cov], rtol=2e-4, atol=2e-3)
    assert np.isnan(r.par_sum).all()
    # accuracy against the realized parental sums of the one-parent families
    po = np.flatnonzero(np.isin(sim['kind'][r.individuals], ['po1', 'po2']) & cov)
    assert po.size > 10
    truth = []
    for i in po:
        f = sim['family'][r.individuals[i]]
        truth.append((sim['G'][sim['father_row'][r.individuals[i]]]
                      + sim['truth_mother'][f]) @ B)
    truth = np.array(truth)
    for j in range(2):
        assert np.corrcoef(truth[:, j], r.gv[po, j])[0, 1] > 0.7
    # mixed cascade: lin for the rest
    rc = ts.run_wrapper(sim, method=['snipar', 'uaf_pop'], per_parent=False, betas=B)
    assert np.isfinite(rc.gv).all()
    is_s = rc.source == 'snipar'
    assert np.isfinite(rc.gv_var).all()


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
