#!/usr/bin/env python3
"""falconer.gwas: every design against an explicit least-squares fit per SNP, the genotype
input forms and the kernel against each other, missing data, and the record views.

    python3 tests/api/test_gwas_api.py        (or: pytest tests/api)
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from falconer import geno, gwas  # noqa: E402


def close(a, b, what, rtol=1e-9, atol=1e-12):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        raise AssertionError('%s: shapes or NaN patterns differ' % what)
    ok = ~np.isnan(a)
    if not np.allclose(a[ok], b[ok], rtol=rtol, atol=atol):
        raise AssertionError('%s: max abs diff %.3g' % (what, np.max(np.abs(a[ok] - b[ok]))))


_DATA = {}


def data():
    """Trios: 40 couples x 3 children; parents are the first 80 rows, children the rest.
    Genotypes with a few missing calls and one SNP monomorphic among the children."""
    if not _DATA:
        rng = np.random.default_rng(5)
        nf, kids, m = 40, 3, 30
        f = rng.uniform(0.05, 0.5, m)
        par = rng.binomial(2, f, (2 * nf, m))
        mo = np.repeat(np.arange(nf), kids)
        fa = np.repeat(np.arange(nf, 2 * nf), kids)
        ch = (rng.binomial(1, par[mo] / 2.0) + rng.binomial(1, par[fa] / 2.0))
        ch[:, 3] = 1
        G = np.vstack([par, ch]).astype(np.int8)
        n = G.shape[0]
        miss = rng.random((n, m)) < 0.01
        miss[:, 3] = False
        G[miss] = -1
        mother = np.r_[np.full(2 * nf, -1), mo]
        father = np.r_[np.full(2 * nf, -1), fa]
        family = np.r_[np.full(2 * nf, -1), np.repeat(np.arange(nf), kids)]
        C = np.column_stack([rng.standard_normal(n), rng.integers(0, 2, n)])
        x0 = np.where(G[:, 0] < 0, 1, G[:, 0])
        Y = np.column_stack([0.4 * x0 + C @ [0.5, -1.0] + rng.standard_normal(n), rng.standard_normal(n)])
        Y[:2 * nf] = np.nan                     # phenotypes of the children only
        _DATA.update(G=G, mother=mother, father=father, family=family, C=C, Y=Y, nf=nf, kids=kids)
    return _DATA


def imputed(g, rows):
    """Dosages of rows with missing calls replaced by the mean of the called ones (over rows)."""
    x = g[rows].astype(np.float64)
    for j in range(x.shape[1]):
        bad = ~(x[:, j] >= 0)
        if bad.any():
            x[bad, j] = x[~bad, j].mean()
    return x


def ols(D, y, j):
    """Coefficient(s) j of y on D, their standard errors and covariance; NaN if D is rank
    deficient."""
    if np.linalg.matrix_rank(D) < D.shape[1]:
        return None
    XtX = D.T @ D
    b = np.linalg.solve(XtX, D.T @ y)
    r = y - D @ b
    s2 = r @ r / (D.shape[0] - D.shape[1])
    V = s2 * np.linalg.inv(XtX)
    return b[j], np.sqrt(np.diag(V)[j]), V[np.ix_(j, j)] if np.ndim(j) else V[j, j], D.shape[0] - D.shape[1]


def check_against(res, Dn, x, Y, rows, what, T=None):
    """res (a GWASResult) against OLS of Y[rows] on [Dn, x_j (, t_j)] per SNP."""
    m, k = x.shape[1], Y.shape[1]
    for j in range(m):
        D = np.column_stack([Dn, x[:, j]] + ([] if T is None else [T[:, j]]))
        for t in range(k):
            o = ols(D, Y[rows, t], [D.shape[1] - 2, D.shape[1] - 1] if T is not None else D.shape[1] - 1)
            if o is None:
                if not np.isnan(res.beta[j, t]):
                    raise AssertionError('%s SNP %d: expected NaN (rank deficient)' % (what, j))
                continue
            b, se, V, df = o
            assert res.df == df, (res.df, df)
            if T is None:
                close(res.beta[j, t], b, '%s beta' % what)
                close(res.se[j, t], se, '%s se' % what)
                close(res.p[j, t], 2 * stats.t.sf(abs(b / se), df), '%s p' % what, rtol=1e-7, atol=1e-300)
            else:
                close([res.beta[j, t], res.beta_parental[j, t]], b, '%s beta' % what)
                close([res.se[j, t], res.se_parental[j, t]], se, '%s se' % what)
                close(res.cov[j, t], V[0, 1], '%s cov' % what)
                close(res.p_parental[j, t], 2 * stats.t.sf(abs(b[1] / se[1]), df), '%s p_parental' % what,
                      rtol=1e-7, atol=1e-300)


def forms(G):
    bed = geno.Bed.from_dosage(G)
    return [('dense', G), ('Bed', bed), ('packed', (bed.packed, bed.n))]


def test_population():
    d = data()
    G, Y, C = d['G'], d['Y'], d['C']
    rows = np.flatnonzero(np.isfinite(Y[:, 0]))
    x = imputed(G, rows)
    for nm, g in forms(G):
        r = gwas.assoc(g, Y, C, n_threads=2, block_snps=7)
        assert r.n == len(rows) and np.array_equal(r.individuals, rows)
        check_against(r, np.column_stack([np.ones(len(rows)), C[rows]]), x, Y, rows, 'population ' + nm)
        called = G[rows] >= 0
        close(r.n_obs, called.sum(0), 'n_obs')
        close(r.freq, np.where(called, G[rows], 0).sum(0) / (2.0 * called.sum(0)), 'freq')
    assert np.isnan(r.beta[3]).all()                     # monomorphic among the children


def test_sib_difference():
    d = data()
    G, Y, C, fam = d['G'], d['Y'], d['C'], d['family'].copy()
    rows_all = np.flatnonzero(np.isfinite(Y[:, 0]))
    fam[rows_all[0]] = -1                                 # unlabelled: dropped
    fam[rows_all[3]] = 10 ** 6                            # alone in its family: dropped
    for labels in (fam, np.where(fam >= 0, np.char.add('f', fam.astype(str)), '')):
        r = gwas.assoc(G, Y, C, design='sib_difference', family=labels, n_threads=1)
        rows = np.sort(rows_all[(np.arange(len(rows_all)) != 0) & (np.arange(len(rows_all)) != 3)])
        assert np.array_equal(r.individuals, rows), (len(r.individuals), len(rows))
        u = np.unique(fam[rows])
        F = (fam[rows][:, None] == u[None, :]).astype(float)
        assert r.n_groups == len(u)
        check_against(r, np.column_stack([F, C[rows]]), imputed(G, rows), Y, rows, 'sib_difference')
    # a covariate constant within families is dropped
    Cf = np.column_stack([C, fam.astype(float)])
    r2 = gwas.assoc(G, Y, Cf, design='sib_difference', family=fam, covariate_names=['a', 'b', 'famcov'])
    assert r2.covariates == ['a', 'b'], r2.covariates
    close(r2.beta, r.beta, 'family-constant covariate dropped', rtol=1e-8, atol=1e-10)


def test_trio():
    d = data()
    G, Y, C, mo, fa = d['G'], d['Y'], d['C'], d['mother'], d['father']
    rows = np.flatnonzero(mo >= 0)
    x = imputed(G, rows)
    # parental genotypes imputed over the parents as they appear in the trio rows
    T = imputed(G, mo[rows]) + imputed(G, fa[rows])
    r = gwas.assoc(G, Y, C, design='trio', mother=mo, father=fa, block_snps=4)
    check_against(r, np.column_stack([np.ones(len(rows)), C[rows]]), x, Y, rows, 'trio (indices)', T=T)
    # the same with parental genotypes aligned with the rows (parents' rows: NaN phenotypes)
    Gm, Gf = G[np.maximum(mo, 0)], G[np.maximum(fa, 0)]
    for nm, g in forms(G):
        pm = geno.Bed.from_dosage(Gm) if nm != 'dense' else Gm
        pf = geno.Bed.from_dosage(Gf) if nm != 'dense' else Gf
        if nm == 'packed':
            pm, pf = (pm.packed, pm.n), (pf.packed, pf.n)
        r2 = gwas.assoc(g, Y, C, design='trio', mother=pm, father=pf, n_threads=3)
        for key in ('beta', 'se', 'beta_parental', 'se_parental', 'cov', 'p', 'p_parental'):
            close(getattr(r2, key), getattr(r, key), 'trio %s: genotypes vs indices, %s' % (nm, key))


def test_kernel_and_numpy_agree():
    """The C kernel (packed genotypes, nothing decoded) against the NumPy path (decoded
    blocks) for every design, with missing calls; trio parents as rows of the same packed
    matrix."""
    d = data()
    G, Y, C = d['G'], d['Y'], d['C']
    bed = geno.Bed.from_dosage(G)
    lib = gwas._lib
    assert lib() is not None, 'the C kernel did not build'
    designs = [dict(), dict(design='sib_difference', family=d['family']),
               dict(design='trio', mother=d['mother'], father=d['father'])]
    for kw in designs:
        a = gwas.assoc(bed, Y, C, n_threads=4, **kw)
        gwas._lib = lambda: None
        try:
            b = gwas.assoc(bed, Y, C, block_snps=5, **kw)
        finally:
            gwas._lib = lib
        assert a.diagnostics['kernel'] and not b.diagnostics['kernel']
        keys = ('beta', 'se', 'p', 'freq', 'n_obs') + \
            (('beta_parental', 'se_parental', 'cov') if a.design == 'trio' else ())
        for key in keys:
            close(getattr(a, key), getattr(b, key), '%s: kernel vs NumPy %s' % (a.design, key),
                  rtol=1e-11, atol=1e-13)


def test_traits_share_the_pass():
    """Each column of Y alone gives the same as all together: default per-trait missingness
    keeps each trait's own sample in one pass, and sample='common' restricts to complete cases."""
    d = data()
    G, Y, C = d['G'], d['Y'].copy(), d['C'].copy()
    rows = np.flatnonzero(np.isfinite(Y[:, 0]))
    Y[rows[5], 1] = np.nan
    C[rows[6], 0] = np.nan

    # Default: exact 1-pass per-trait missingness
    r = gwas.assoc(G, Y, C, traits=['a', 'b'])
    assert r.n == len(rows) - 1
    assert list(r.n_trait) == [len(rows) - 1, len(rows) - 2]
    for t in range(2):
        s = gwas.assoc(G, Y[:, [t]], C)
        close(r.beta[:, t], s.beta[:, 0], 'per-trait %d beta' % t)
        close(r.se[:, t], s.se[:, 0], 'per-trait %d se' % t)
        close(r.p[:, t], s.p[:, 0], 'per-trait %d p' % t, rtol=1e-7, atol=1e-300)
        close(r.freq_trait[:, t], s.freq, 'per-trait %d freq' % t)
        close(r.n_obs_trait[:, t], s.n_obs, 'per-trait %d n_obs' % t)

    # Legacy complete-case intersection via sample='common'
    rc = gwas.assoc(G, Y, C, traits=['a', 'b'], sample='common')
    assert rc.n == len(rows) - 2 and 'have every phenotype and covariate observed' in rc.messages[0]
    for t in range(2):
        Yt = Y[:, [t]].copy()
        Yt[rows[5]] = np.nan
        Yt[rows[6]] = np.nan
        s = gwas.assoc(G, Yt, C)
        close(rc.beta[:, t], s.beta[:, 0], 'common trait %d alone' % t)
        close(rc.se[:, t], s.se[:, 0], 'common trait %d alone, se' % t)


def test_per_trait_missingness_all_designs_and_backends():
    """Exact 1-pass per-trait missingness matches separate single-trait fits for population,
    sib_difference, and trio across both C kernel and NumPy fallback, including sparse (<25%)
    and heavy (>40%) missingness and covariate rank drops."""
    d = data()
    G, C = d['G'], d['C'].copy()
    bed = geno.Bed.from_dosage(G)
    rows = np.flatnonzero(np.isfinite(d['Y'][:, 0]))
    rng = np.random.default_rng(77)
    n_all = G.shape[0]
    Y = np.full((n_all, 4), np.nan)
    Y[rows] = rng.standard_normal((len(rows), 4))
    # Trait 0: complete on rows; Trait 1: 5% missing; Trait 2: same mask as 1; Trait 3: 45% missing
    m1 = rng.random(len(rows)) < 0.05
    m3 = rng.random(len(rows)) < 0.45
    Y[rows[m1], 1] = np.nan
    Y[rows[m1], 2] = np.nan
    Y[rows[m3], 3] = np.nan
    # Make a covariate constant on trait 3's observed subset (tests rank-drop handling)
    C_extra = np.column_stack([C, np.where(np.isfinite(Y[:, 3]), 1.0, rng.standard_normal(n_all))])

    designs = [
        dict(design='population'),
        dict(design='sib_difference', family=d['family']),
        dict(design='trio', mother=d['mother'], father=d['father']),
    ]
    orig_lib = gwas._lib
    for kw in designs:
        r_bed = gwas.assoc(bed, Y, C_extra, n_threads=2, block_snps=11, **kw)
        r_dense = gwas.assoc(G, Y, C_extra, block_snps=11, **kw)
        gwas._lib = lambda: None
        try:
            r_nok = gwas.assoc(bed, Y, C_extra, block_snps=11, **kw)
        finally:
            gwas._lib = orig_lib
        if orig_lib() is not None:
            assert r_bed.diagnostics['kernel'] and not r_nok.diagnostics['kernel']
        else:
            assert not r_bed.diagnostics['kernel'] and not r_nok.diagnostics['kernel']
        for t in range(4):
            ref = gwas.assoc(bed, Y[:, [t]], C_extra, **kw)
            for label, got in (('bed', r_bed), ('dense', r_dense), ('no_kernel', r_nok)):
                close(got.beta[:, t], ref.beta[:, 0], '%s %s t=%d beta' % (kw['design'], label, t), rtol=1e-9, atol=1e-11)
                close(got.se[:, t], ref.se[:, 0], '%s %s t=%d se' % (kw['design'], label, t), rtol=1e-9, atol=1e-11)
                close(got.p[:, t], ref.p[:, 0], '%s %s t=%d p' % (kw['design'], label, t), rtol=1e-7, atol=1e-300)
                assert got.n_trait[t] == ref.n and got.df_trait[t] == ref.df
                if kw['design'] == 'trio':
                    close(got.beta_parental[:, t], ref.beta_parental[:, 0], '%s %s t=%d bpar' % (kw['design'], label, t), rtol=1e-9, atol=1e-11)
                    close(got.se_parental[:, t], ref.se_parental[:, 0], '%s %s t=%d separ' % (kw['design'], label, t), rtol=1e-9, atol=1e-11)
                    close(got.cov[:, t], ref.cov[:, 0], '%s %s t=%d cov' % (kw['design'], label, t), rtol=1e-9, atol=1e-11)


def test_student_t_pvalues_exact():
    """Parallel C Student-t p-values match scipy.stats.t.sf across small/large df and extreme tails."""
    lib = gwas._lib()
    if lib is None:
        return
    t_vals = np.array([0.0, 1e-12, 0.1, 1.0, 1.7, 1.75, 2.0, 5.0, 10.0, 20.0, 35.0, -3.5, np.nan, np.inf, -np.inf])
    dfs = [1.0, 2.0, 5.0, 30.0, 99.0, 100.0, 1000.0, 50000.0, 400000.0]
    t_mat = np.tile(t_vals[:, None], (1, len(dfs)))
    _, p_got = gwas._tp_values(t_mat, np.ones_like(t_mat), np.array(dfs), lib, 2)
    for j, df in enumerate(dfs):
        ref = 2.0 * stats.t.sf(np.abs(t_vals), df)
        close(p_got[:, j], ref, 'tpval df=%g' % df, rtol=1e-10, atol=1e-300)


def test_dense_dosages_and_threads():
    """Dosages that are not whole numbers (imputed) through the dense path; thread counts give
    the same numbers."""
    rng = np.random.default_rng(2)
    n, m = 150, 20
    D = rng.uniform(0, 2, (n, m))
    D[rng.random((n, m)) < 0.02] = np.nan
    y = rng.standard_normal(n)
    r1 = gwas.assoc(D, y, n_threads=1)
    r4 = gwas.assoc(D, y, n_threads=4, block_snps=3)
    close(r1.beta, r4.beta, 'threads', rtol=1e-12)
    x = imputed(np.nan_to_num(D, nan=-1.0), np.arange(n))
    check_against(r1, np.ones((n, 1)), x, y[:, None], np.arange(n), 'dense dosages')


def test_views_and_errors():
    d = data()
    G, Y, C = d['G'], d['Y'], d['C']
    r = gwas.assoc(G, Y, C, design='trio', mother=d['mother'], father=d['father'], traits=['h', 'w'],
                   covariate_names=['pc1', 'sex'])
    names = [e.name for e in r.table()]
    assert names == ['lambda_gc[direct](h)', 'mean_chisq[direct](h)', 'lambda_gc[parental](h)',
                     'mean_chisq[parental](h)', 'lambda_gc[direct](w)', 'mean_chisq[direct](w)',
                     'lambda_gc[parental](w)', 'mean_chisq[parental](w)'], names
    dct = r.to_dict()
    assert dct['design'] == 'trio' and dct['n'] == r.n and 'beta' not in dct and 'estimate.lambda_gc[direct](h)' in dct
    f = r.frame('w', geno._placeholder_bim(G.shape[1]))
    assert list(f.columns[:5]) == ['CHR', 'SNP', 'BP', 'A1', 'A2'] and 'COV' in f.columns
    close(f['BETA_PAR'], r.beta_parental[:, 1], 'frame')
    bad = [dict(design='nope'), dict(design='trio'), dict(design='sib_difference'),
           dict(family=d['family']), dict(mother=d['mother'], father=d['father'])]
    for kw in bad:
        try:
            gwas.assoc(G, Y, C, **kw)
        except ValueError:
            continue
        raise AssertionError('no error for %s' % kw)


if __name__ == '__main__':
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        t0 = time.time()
        fn()
        print('%-50s ok  (%.1f s)' % (name, time.time() - t0))
    print('\n%d / %d passed' % (len(tests), len(tests)))
