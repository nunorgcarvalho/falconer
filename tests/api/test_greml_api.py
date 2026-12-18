#!/usr/bin/env python3
"""falconer.greml: the in-memory API against the program, against the one-GRM core, and on
a relatedness-disequilibrium model with an indefinite cross component.

    python3 tests/api/test_greml_api.py        (or: pytest tests/api)

Everything runs single-threaded.  The program is run as a subprocess on the data of
greml/tests/smoke_test.py (same generator, same seed)."""
import json
import math
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from falconer import greml  # noqa: E402

CLI = os.path.join(ROOT, 'greml', 'fastgreml.py')
_DATA = {}


# ---------------------------------------------------------------------------------------
# the smoke test's data, and the program's outputs on it
# ---------------------------------------------------------------------------------------
def smoke_data():
    if 'smoke' in _DATA:
        return _DATA['smoke']
    work = tempfile.mkdtemp(prefix='falconer_greml_api_')
    rng = np.random.default_rng(1)                       # greml/tests/smoke_test.py, verbatim
    n, m = 600, 1500
    ids = ['id%04d' % i for i in range(n)]
    gval = np.zeros((n, 3))
    G32 = []
    for k in range(3):
        f = rng.uniform(0.05, 0.5, m)
        X = rng.binomial(2, f, (n, m)).astype(np.float64)
        X = (X - X.mean(0)) / X.std(0)
        gval[:, k] = X @ rng.normal(0, np.sqrt(0.15 / m), m)
        G = (X @ X.T).astype(np.float32)
        G32.append(G)
        with open(os.path.join(work, 'g%d.grm.bin' % k), 'wb') as o:
            np.array([n], dtype=np.int32).tofile(o)
            np.array([m], dtype=np.float32).tofile(o)
            G[np.triu_indices(n)].tofile(o)
        open(os.path.join(work, 'g%d.grm.iid' % k), 'w').write('\n'.join(ids) + '\n')
    cov = pd.DataFrame({'IID': ids, 'intercept': 1.0, 'age': rng.normal(size=n), 'sex': rng.integers(0, 2, n)})
    g = gval.sum(1)
    ph = pd.DataFrame({'IID': ids})
    ph['y1'] = 3.0 * (g + 0.3 * cov.age + rng.normal(0, np.sqrt(0.55), n))
    ph['y2'] = 0.5 * g + gval[:, 0] + rng.normal(0, 0.8, n)
    ph['y3'] = gval[:, 1] + rng.normal(0, 0.9, n)
    for c in ('y1', 'y2', 'y3'):
        ph.loc[rng.random(n) < 0.05, c] = np.nan
    ph['b'] = (3.0 * g + 0.3 * cov.age + rng.normal(size=n) > 0.8).astype(int)
    ph.to_csv(os.path.join(work, 'phen.csv'), index=False)
    cov.to_csv(os.path.join(work, 'covar.csv'), index=False)
    for name, ks in (('k3', (0, 1, 2)), ('k1', (0,))):
        open(os.path.join(work, name + '.txt'), 'w').write(''.join('%s 1\n' % os.path.join(work, 'g%d' % k) for k in ks))
    names = [os.path.join(work, 'g%d' % k) for k in range(3)]
    grms = greml.GRMSet.from_arrays(G32, wt=[m] * 3, names=names, n_threads=1)
    _DATA['smoke'] = d = dict(work=work, n=n, m=m, ph=ph, cov=cov, grms=grms, G32=G32, names=names, runs={})
    return d


def cli(label, grm, trait, *extra):
    d = smoke_data()
    if label in d['runs']:
        return d['runs'][label]
    out = os.path.join(d['work'], label)
    w = d['work']
    cmd = [sys.executable, CLI, '--reml', '--grm_list', os.path.join(w, grm + '.txt'), '--phenotype_file',
           os.path.join(w, 'phen.csv'), '--trait', trait, '--covariate_file', os.path.join(w, 'covar.csv'),
           '--covariate_names', 'all', '--num_threads', '1', '--output_file', out] + list(extra)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, env=env)
    if r.returncode != 0:
        raise AssertionError('program failed:\n' + r.stdout[-3000:])
    d['runs'][label] = (out, r.stdout)
    return out, r.stdout


def close(api, written, rtol, what):
    api, written = np.asarray(api, dtype=float).ravel(), np.asarray(written, dtype=float).ravel()
    assert api.shape == written.shape, (what, api.shape, written.shape)
    ok = np.isclose(api, written, rtol=rtol, atol=0, equal_nan=True)
    assert ok.all(), '%s: API %s vs written %s' % (what, api[~ok][:5], written[~ok][:5])


def check_vc(res, prefix):
    vc = pd.read_csv(prefix + '.mq.vc.csv')
    npar = len(res.var)
    close(res.var, vc['var'], 1e-7, 'var')
    close(res.var_se, vc['seV'], 1e-7, 'seV')
    close(res.pve, vc['pve'], 1e-7, 'pve')
    close(res.pve_se, vc['seP'], 1e-7, 'seP')
    close(res.cov, vc.iloc[:, -npar:].values, 1e-7, 'covariance of the estimates')
    if len(res.components) > 1:
        g = [i for i, nm in enumerate(vc.vc_name) if nm != 'err']
        close(res.enrichment[g], vc.enrichment.values[g], 1e-7, 'enrichment')
        close(res.enrichment_se[g], vc.seE.values[g], 1e-7, 'seE')


def check_blue(res, prefix):
    b = pd.read_csv(prefix + '.mq.blue.csv')
    close(res.beta, b.blue, 1e-7, 'BLUE')
    close(res.beta_se, b.se, 1e-7, 'BLUE se')
    close(res.beta_p, b.pval, 1e-5, 'BLUE p')
    close(res.beta_cov, b.iloc[:, 5:].values, 1e-7, 'BLUE covariance')


def check_iter(res, prefix):
    it = pd.read_csv(prefix + '.mq.iter.csv')
    assert len(it) == res.n_iter
    close(res.history['logLL'], it.logLL, 1e-5, 'iteration logLL')
    close(res.history['dLLpred'], it.dLLpred, 1e-5, 'iteration dLLpred')


def check_messages(res, stdout):
    """The lines the program prints about the fit are in result.messages, word for word."""
    i = res.messages.index('\nVariance components (original units):')
    tail = [ln for m in res.messages[i:] for ln in m.split('\n') if ln]
    lines = stdout.split('\n')
    j = lines.index('Variance components (original units):')
    assert lines[j:j + len(tail)] == tail, (tail, lines[j:j + len(tail)])


def _fit_smoke(traits, **kw):
    d = smoke_data()
    return greml.fit(d['grms'], d['ph'][traits].values, d['cov'][['age', 'sex']].values,
                     covariate_names=['age', 'sex'], traits=traits, n_threads=1, **kw)


# ---------------------------------------------------------------------------------------
# the API reproduces the program's files
# ---------------------------------------------------------------------------------------
def test_reproduces_cli_univariate():
    out, stdout = cli('d64', 'k3', 'y1', '--solver', 'direct', '--double')
    # add_intercept=True with X = (age, sex) is the program's model with an intercept column
    res = _fit_smoke(['y1'], solver='direct', double=True, se_at='last_iterate')
    assert res.covariates == ['intercept', 'age', 'sex'] and res.n == int(smoke_data()['ph'].y1.notna().sum())
    check_vc(res, out)
    check_blue(res, out)
    check_iter(res, out)
    check_messages(res, stdout)
    assert res.diagnostics['se_at'].startswith('last evaluated iterate')
    # the default evaluates the standard errors at the estimates: the same iterations and
    # estimates, standard errors a little apart from the program's (taken one step earlier)
    de = _fit_smoke(['y1'], solver='direct', double=True)
    assert de.diagnostics['se_at'] == 'estimates' and de.timing['evaluation at the estimates'] > 0
    assert np.array_equal(de.var, res.var) and de.n_iter == res.n_iter
    rel = np.abs(de.var_se / res.var_se - 1)
    assert 0 < rel.max() < 0.01, rel
    py = pd.read_csv(out + '.mq.py.csv')
    close(res.Py[:, 0], py.y1, 1e-9, 'P y')               # pandas reads floats to ~1e-16, not exactly
    # the same model written the program's way: no added intercept, an intercept column in X
    d = smoke_data()
    res2 = greml.fit(d['grms'], d['ph'].y1.values, d['cov'][['intercept', 'age', 'sex']].values,
                     covariate_names=['intercept', 'age', 'sex'], add_intercept=False, solver='direct',
                     double=True, traits=['y1'], n_threads=1, se_at='last_iterate')
    close(res2.var, res.var, 1e-12, 'add_intercept=False with an intercept column')
    names = [e.name for e in res.table()]
    assert names == ['var[1]', 'var[2]', 'var[3]', 'var_e', 'h2[1]', 'h2[2]', 'h2[3]', 'h2', 'enrichment[1]',
                     'enrichment[2]', 'enrichment[3]', 'beta[intercept]', 'beta[age]', 'beta[sex]'], names
    assert res.components == ['1', '2', '3'] and res.names == ['var[1]', 'var[2]', 'var[3]', 'var_e']
    assert res.get('enrichment', '2').estimate == res.enrichment[1] and 'enrichment' not in res.diagnostics
    dd = res.to_dict()
    json.loads(json.dumps(dd))
    assert 'Py' not in dd and 'model' not in dd and dd['converged'] is True


def test_reproduces_cli_stochastic():
    out, stdout = cli('pcg', 'k3', 'y1', '--solver', 'pcg')
    res = _fit_smoke(['y1'], solver='pcg', se_at='last_iterate')
    check_vc(res, out)                       # includes the Monte-Carlo inflation of the covariance
    check_messages(res, stdout)
    assert res.mc_rel is not None and res.diagnostics['n_cg_solves'] > 0


def test_reproduces_cli_bivariate():
    out, stdout = cli('b_d64', 'k3', 'y1,y2', '--solver', 'direct', '--double')
    res = _fit_smoke(['y1', 'y2'], solver='direct', double=True, se_at='last_iterate')
    check_vc(res, out)
    check_blue(res, out)
    check_messages(res, stdout)
    cor = pd.read_csv(out + '.mq.cor.csv')
    K = 3
    for _, row in cor.iterrows():
        i = K + 1 if row.vc_name == 'G' else K if row.vc_name == 'err' else smoke_data()['names'].index(row.vc_name)
        g, k = res.traits.index(row.trait_x), res.traits.index(row.trait_y)
        close(res.rg[i, g, k], row.cor, 1e-9, 'rg')
        close(res.rg_se[i, g, k], row.se, 1e-9, 'rg se')
    t = {e.name: e for e in res.table()}
    assert {'var[1](y1)', 'var_e(y2)', 'cov[2](y1,y2)', 'cov_e(y1,y2)', 'rg[3](y1,y2)', 'rg_g(y1,y2)',
            'rg_e(y1,y2)', 'h2(y2)', 'h2[1](y1)', 'enrichment[1](y2)', 'beta[age](y2)'} <= set(t), sorted(t)
    close(t['rg_g(y1,y2)'].estimate, cor[cor.vc_name == 'G'].cor, 1e-9, 'table rg')
    assert res.get('rg_g', traits=('y1', 'y2')) == t['rg_g(y1,y2)']
    assert res.get('cov', '2', ('y1', 'y2')).estimate == res.var[res.names.index('cov[2](y1,y2)')]


def test_reproduces_cli_liability():
    out, stdout = cli('liab', 'k3', 'y1,b', '--each_trait', '--solver', 'direct', '--double', '--prevalence', '0.2,0.1')
    res = _fit_smoke(['b'], solver='direct', double=True, prevalence=0.1, se_at='last_iterate')
    out = out + '.b'
    check_vc(res, out)
    liab = pd.read_csv(out + '.liab.csv')
    close(res.h2_liab[0], liab.h2_liability, 1e-5, 'liability h2')
    close(res.h2_liab_se[0], liab.se, 1e-5, 'liability h2 se')
    t = {e.name: e for e in res.table()}
    close(t['h2_liab'].estimate, liab.h2_liability.values[-1], 1e-5, 'table liability h2')
    # a prevalence for a trait that is not 0/1 gives no liability-scale h2 (as the program)
    r1 = _fit_smoke(['y1'], solver='direct', double=True, prevalence=0.2)
    assert np.all(np.isnan(r1.h2_liab)) and 'h2_liab' not in {e.param for e in r1.table()}
    assert res.get('h2_liab', '1').estimate == res.h2_liab[0, 0]


# ---------------------------------------------------------------------------------------
# one GRM: fit against the shared one-GRM core (h2_eigen)
# ---------------------------------------------------------------------------------------
def test_one_grm_against_h2_eigen():
    d = smoke_data()
    ok = d['ph'].y2.notna().values
    K = d['G32'][0].astype(np.float64)[np.ix_(ok, ok)] / d['m']
    y = d['ph'].y2.values[ok]
    X = d['cov'][['age', 'sex']].values[ok]
    G = greml.GRMSet.from_arrays([K], n_threads=1)
    eig = greml.eigen(K)
    e = greml.h2_eigen(y, X, eig=eig)
    eo = greml.h2_eigen(y, X, eig=eig, se='observed')
    assert e.diagnostics['se'] == 'ai' and np.array_equal(eo.var, e.var)
    # standard errors: h2_eigen's default is the average information, as fit reports, both at
    # the estimates.  The 'eigen' solver starts at the optimum and agrees to rounding.
    # 'direct' starts from Haseman-Elston and stops after one iteration at the default tol,
    # with its estimates ~1e-3 SE from the optimum, which moves the standard errors by ~5e-5
    # relative; at tol=1e-4 they agree to ~1e-6.  Taken at the last evaluated iterate (as the
    # program), one step before the estimates, they were 1.6e-3 and 4.5e-5 apart.
    for solver, tol, se_at, rtol in (('eigen', 0.01, 'estimates', 1e-6), ('direct', 0.01, 'estimates', 1e-4),
                                     ('direct', 1e-4, 'estimates', 5e-6), ('direct', 0.01, 'last_iterate', 5e-3),
                                     ('direct', 1e-4, 'last_iterate', 2e-4)):
        r = greml.fit(G, y, X, solver=solver, double=True, tol=tol, n_threads=1, se_at=se_at)
        z = np.abs(r.var - e.var) / r.var_se
        assert z.max() < 0.02, (solver, r.var, e.var)
        assert abs(r.h2[0] - e.h2[0]) < 0.02 * r.h2_se[0]
        close(r.var_se, e.var_se, rtol, 'fit vs h2_eigen var se (%s, tol %g)' % (solver, tol))
        close(r.h2_se, e.h2_se, rtol, 'fit vs h2_eigen h2 se (%s, tol %g)' % (solver, tol))
        close(r.cov, e.cov, 2 * rtol, 'fit vs h2_eigen covariance (%s, tol %g)' % (solver, tol))
        assert abs(r.logL - e.logL) < 1e-3, (r.logL, e.logL)        # both relative to the null model
        # the observed information is another matrix: about 1.4% apart here
        assert 0.005 < abs(r.h2_se[0] / eo.h2_se[0] - 1) < 0.05
    assert [x.name for x in e.table()] == ['var[1]', 'var_e', 'h2[1]', 'h2']
    assert greml.h2_eigen(y, X, eig=eig, grm_name='snp').get('h2', 'snp').estimate == e.h2[0]
    assert e.pval < 0.05 and e.lrt > 0 and isinstance(e, greml.GremlResult)
    json.loads(json.dumps(e.to_dict()))
    try:
        greml.h2_eigen(y, np.column_stack([np.ones(len(y)), X]), eig=eig)
    except ValueError:
        pass
    else:
        raise AssertionError('h2_eigen accepted an intercept column')


def test_se_at_the_estimates_two_grms():
    """The reported covariance is inv(AI) at the returned estimates: AI computed here from
    scratch in double precision, AI_lm = 1/2 (dH_l P y)' P (dH_m P y) at those estimates."""
    d = smoke_data()
    ok = d['ph'].y2.notna().values
    Ks = [d['G32'][k].astype(np.float64)[np.ix_(ok, ok)] / d['m'] for k in range(2)]
    y = d['ph'].y2.values[ok]
    X = d['cov'][['age', 'sex']].values[ok]
    G = greml.GRMSet.from_arrays(Ks, n_threads=1)
    r = greml.fit(G, y, X, solver='direct', double=True, n_threads=1)
    last = greml.fit(G, y, X, solver='direct', double=True, n_threads=1, se_at='last_iterate')
    assert r.diagnostics['se_at'] == 'estimates' and np.array_equal(r.theta, last.theta)
    th, sd = r.theta, r.pheno_sd[0]                     # standardized units: var = theta sd^2
    ys = (y - y.mean()) / sd
    Xf = np.column_stack([np.ones(len(y)), X])
    Hi = np.linalg.inv(th[0] * Ks[0] + th[1] * Ks[1] + th[2] * np.eye(len(y)))
    HX = Hi @ Xf
    P = Hi - HX @ np.linalg.solve(Xf.T @ HX, HX.T)
    Py = P @ ys
    D = np.column_stack([Ks[0] @ Py, Ks[1] @ Py, Py])
    cov = np.linalg.inv(0.5 * D.T @ P @ D) * sd ** 4
    close(r.cov, cov, 1e-6, 'covariance vs inv(AI) at the estimates')
    # the last evaluated iterate is measurably elsewhere (6e-3 here), so the check has power
    assert np.max(np.abs(last.cov / cov - 1)) > 1e-3
    # P y and the fixed effects come from the same evaluation
    assert np.max(np.abs(r.Py[:, 0] - Py / sd)) < 1e-6 * np.max(np.abs(Py / sd)), 'P y at the estimates'
    beta = np.linalg.solve(Xf.T @ HX, HX.T @ ys) * sd
    beta[0] += y.mean()
    close(r.beta[0], beta, 1e-6, 'BLUE at the estimates')


def _dense_reml_logl(r, Ks, y, X):
    """REML log-likelihood relative to the null model (no genetic variance, residual variance
    at its REML value), computed from scratch in double precision at r.theta (standardized
    units): -1/2 [log|H| + log|X'H^-1 X| + y'Py], minus the same at the null."""
    th = r.theta
    n = len(y)
    ys = (y - y.mean()) / r.pheno_sd[0]
    Xf = np.column_stack([np.ones(n), X])
    dof = n - Xf.shape[1]

    def ll(H):
        Hi = np.linalg.inv(H)
        HX = Hi @ Xf
        W = Xf.T @ HX
        P = Hi - HX @ np.linalg.solve(W, HX.T)
        return -0.5 * (np.linalg.slogdet(H)[1] + np.linalg.slogdet(W)[1] + ys @ P @ ys)

    H = th[-1] * np.eye(n) + sum(t * K for t, K in zip(th[:-1], Ks))
    varp = (ys @ ys - ys @ Xf @ np.linalg.solve(Xf.T @ Xf, Xf.T @ ys)) / dof
    return ll(H) - ll(varp * np.eye(n))


def test_logl_and_history_at_the_estimates():
    """logL is the REML log-likelihood at the returned estimates (checked against a dense
    computation there), for one and for two GRMs; the history gets a final row marked as
    that evaluation; se_at='last_iterate' keeps the last iterate's; 'pcg' cannot report it."""
    d = smoke_data()
    ok = d['ph'].y2.notna().values
    Ks = [d['G32'][k].astype(np.float64)[np.ix_(ok, ok)] / d['m'] for k in range(2)]
    y = d['ph'].y2.values[ok]
    X = d['cov'][['age', 'sex']].values[ok]
    for kk in (1, 2):
        G = greml.GRMSet.from_arrays(Ks[:kk], n_threads=1)
        for solver in ('direct', 'chol'):
            r = greml.fit(G, y, X, solver=solver, double=True, n_threads=1)
            want = _dense_reml_logl(r, Ks[:kk], y, X)
            tol = 1e-6 if solver == 'direct' else 1e-5   # single-precision GRMs; chol's factor is float32 (measured 8e-7)
            assert abs(r.logL - want) < tol * max(1.0, abs(want)), (kk, solver, r.logL, want)
            assert r.diagnostics['logL_at'] == 'estimates'
            h = r.history
            assert h['at_estimates'] == [False] * r.n_iter + [True] and len(h['iter']) == r.n_iter + 1
            assert h['logLL'][-1] == r.logL and h['iter'][-1] == r.n_iter
            assert math.isnan(h['dLLpred'][-1]) and h['grad_norm'][-1] >= 0
            last = greml.fit(G, y, X, solver=solver, double=True, n_threads=1, se_at='last_iterate')
            assert 'at_estimates' not in last.history and last.n_iter == r.n_iter
            # at the last iterate 'chol' may have refined an old factor (a timing-based choice),
            # which has no log|H|: then logL is NaN there, as before; the estimates' never is
            if not math.isnan(last.logL):
                assert last.diagnostics['logL_at'] == 'last evaluated iterate'
                assert last.logL == last.history['logLL'][-1]
                # the last iterate is one step short of the optimum, so its value is lower
                assert last.logL <= r.logL + 1e-9
            else:
                assert solver == 'chol' and last.diagnostics['logL_at'] == 'not available'
            # the iterations' own rows are unchanged
            if solver == 'direct':
                assert h['logLL'][:-1] == last.history['logLL']
    G = greml.GRMSet.from_arrays(Ks[:1], n_threads=1)
    e = greml.fit(G, y, X, solver='eigen', double=True, n_threads=1)
    assert abs(e.logL - _dense_reml_logl(e, Ks[:1], y, X)) < 1e-6
    p = greml.fit(G, y, X, solver='pcg', n_threads=1)
    assert math.isnan(p.logL) and p.diagnostics['logL_at'] == 'not available'
    assert math.isnan(p.history['logLL'][-1]) and p.history['at_estimates'][-1]


def test_stochastic_se_within_monte_carlo_error():
    """'chol' and 'pcg' at their own estimates agree with 'direct' within their Monte-Carlo
    error: the estimates within a few Monte-Carlo SDs, the standard errors within one
    (relative to the standard error).  Measured: estimates 0.02 SE apart, standard errors
    1.5e-3 (y1) and 2.2e-3 (y1, y2) relative, against mc_rel up to 0.028 and 0.050."""
    for traits in (['y1'], ['y1', 'y2']):
        ref = _fit_smoke(traits, solver='direct', double=True)
        for solver in ('chol', 'pcg'):
            r = _fit_smoke(traits, solver=solver)
            assert r.diagnostics['se_at'] == 'estimates' and r.mc_rel is not None
            dz = np.abs(r.var - ref.var) / ref.var_se
            assert np.all(dz < 3 * r.mc_rel + 1e-3), (solver, traits, dz, r.mc_rel)
            rel = np.abs(r.var_se / ref.var_se - 1)
            assert rel.max() < r.mc_rel.max(), (solver, traits, rel, r.mc_rel)


# ---------------------------------------------------------------------------------------
# relatedness disequilibrium: offspring, parental and an indefinite cross component
# ---------------------------------------------------------------------------------------
TRUTH = np.array([0.3, 0.15, -0.06, 0.5])   # offspring, parental, offspring-parent covariance, error


def rdr_data():
    """Offspring and parental genotypes of unrelated families; direct and parental effects
    with covariance; y = 2 + Zo b_o + Zp b_p + e.  cov(y) = s_o Ko + s_p Kp + s_op Kop + s_e I
    with Ko = Zo Zo'/m, Kp = Zp Zp'/m and the cross term Kop = (Zo Zp' + Zp Zo')/m, which is
    indefinite."""
    if 'rdr' in _DATA:
        return _DATA['rdr']
    rng = np.random.default_rng(11)
    n, m = 1500, 2000
    so, sp, sop, se = TRUTH
    f = rng.uniform(0.05, 0.5, m)
    gf, gm = rng.binomial(2, f, (n, m)), rng.binomial(2, f, (n, m))
    off = rng.binomial(1, gf / 2) + rng.binomial(1, gm / 2)
    par = gf + gm

    def std(A):
        A = A.astype(np.float64)
        return (A - A.mean(0)) / A.std(0)
    Zo, Zp = std(off), std(par)
    Ks = [Zo @ Zo.T / m, Zp @ Zp.T / m, (Zo @ Zp.T + Zp @ Zo.T) / m]
    b = rng.multivariate_normal([0.0, 0.0], np.array([[so, sop / 2], [sop / 2, sp]]) / m, m)
    y = 2.0 + Zo @ b[:, 0] + Zp @ b[:, 1] + rng.normal(0, np.sqrt(se), n)
    _DATA['rdr'] = d = dict(Ks=Ks, y=y, n=n, grms=greml.GRMSet.from_arrays(Ks, names=['offspring', 'parental', 'cross'],
                                                                              n_threads=1))
    return d


def rdr_reference():
    d = rdr_data()
    if 'rdr_ref' not in d:
        d['rdr_ref'] = greml.fit(d['grms'], d['y'], solver='direct', double=True, n_threads=1)
    return d['rdr_ref']


def test_indefinite_cross_component():
    d = rdr_data()
    ev = np.linalg.eigvalsh(d['Ks'][2])
    assert ev[0] < -0.05 * ev[-1]                        # the cross term is indefinite
    ref = rdr_reference()
    assert ref.converged
    z = (ref.var - TRUTH) / ref.var_se
    print('    direct: var %s  se %s  z %s' % (np.round(ref.var, 3), np.round(ref.var_se, 3), np.round(z, 2)))
    assert np.all(np.abs(z) < 3), z                      # within their standard errors
    assert ref.var[2] < 0                                # a negative component is reported as such
    # no enrichment: these GRMs carry no SNP counts, and the cross term partitions nothing
    assert np.all(np.isnan(ref.enrichment)) and np.all(np.isnan(ref.enrichment_se))
    assert np.all(np.isnan(ref.enrichment_cov)) and 'SNP counts' in ref.diagnostics['enrichment']
    assert 'enrichment' not in {e.param for e in ref.table()}
    for solver in ('chol', 'pcg'):                       # stochastic traces handle it as well
        r = greml.fit(d['grms'], d['y'], solver=solver, n_threads=1)
        dz = np.abs(r.var - ref.var) / ref.var_se
        assert r.converged and dz.max() < 0.15, (solver, dz)


def test_indefinite_failure_modes():
    d = rdr_data()
    Kop = d['Ks'][2]
    # the one-GRM core would clip negative eigenvalues: refused, not a wrong answer
    for call in (lambda: greml.eigen(Kop), lambda: greml.h2_eigen(d['y'], K=Kop),
                 lambda: greml.h2_eigen(d['y'], eig=np.linalg.eigh(Kop))):
        try:
            call()
        except ValueError as e:
            assert 'positive semi-definite' in str(e)
        else:
            raise AssertionError('an indefinite GRM was accepted by the one-GRM core')
    # starting values at which H is not positive definite: a clear error
    bad = np.array([0.0, 0.0, 1.0, 0.05])                # H = Kop + 0.05 I has negative eigenvalues
    try:
        greml.fit(d['grms'], d['y'], solver='direct', double=True, init=bad / np.var(d['y']), n_threads=1)
    except ValueError as e:
        assert 'positive definite' in str(e) and 'starting values' in str(e), e
    else:
        raise AssertionError('fit started from a non-positive-definite H')


def test_enrichment_only_for_snp_partitions():
    """Enrichment is reported when the GRMs come with SNP counts and none is indefinite: with
    counts given, the offspring and parental GRMs (each positive semi-definite) get one, the
    set with the indefinite cross term does not."""
    d = rdr_data()
    y, Ks = d['y'], d['Ks']                     # (a 400 x 400 corner of the cross term is positive definite)
    two = greml.GRMSet.from_arrays(Ks[:2], wt=[2000.0, 1000.0], n_threads=1)
    r = greml.fit(two, y, solver='direct', double=True, grm_names=['offspring', 'parental'], n_threads=1)
    assert 'enrichment' not in r.diagnostics and r.diagnostics['indefinite_grms'] == []
    nv = 3
    share = r.var[:2] / r.var[:2].sum()
    close(r.enrichment[:2], share / (np.array([2000.0, 1000.0]) / 3000.0), 1e-12, 'enrichment')
    assert np.isnan(r.enrichment[nv - 1])                 # the error term has none
    assert r.get('enrichment', 'parental').estimate == r.enrichment[1]
    three = greml.GRMSet.from_arrays(Ks, wt=[1.0, 1.0, 1.0], n_threads=1)
    r3 = greml.fit(three, y, solver='direct', double=True, grm_names=['o', 'p', 'op'], n_threads=1)
    assert r3.diagnostics['indefinite_grms'] == ['op'] and 'indefinite' in r3.diagnostics['enrichment']
    assert np.all(np.isnan(r3.enrichment)) and 'enrichment' not in {e.param for e in r3.table()}
    # the variance components themselves are unaffected by the rule
    close(r3.var, rdr_reference().var, 1e-12, 'var with and without SNP counts')


def test_labels():
    """Any string is a legal GRM, trait or covariate label; names cannot collide."""
    d = smoke_data()
    ok = d['ph'][['y1', 'y2']].notna().all(axis=1).values
    G = d['grms']
    r = greml.fit(G, d['ph'][['y1', 'y2']].values, d['cov'][['age']].values, covariate_names=['e'],
                  traits=['liab', 'e'], grm_names=['e', 'liab', 'a b,c'], solver='direct', n_threads=1)
    names = [x.name for x in r.table()]
    assert len(set(names)) == len(names)
    assert {'var[e](liab)', 'var_e(liab)', 'var[e](e)', 'cov[a b,c](liab,e)', 'beta[e](e)',
            'beta[intercept](liab)'} <= set(names)
    assert 'h2_liab' not in {x.param for x in r.table()}
    assert r.get('var', 'e', 'liab').estimate != r.get('var_e', traits='liab').estimate
    assert r.n == ok.sum()
    for bad in (dict(grm_names=['a', 'a', 'b']), dict(traits=['t', 't'])):
        try:
            greml.fit(G, d['ph'][['y1', 'y2']].values, solver='direct', n_threads=1, **bad)
        except ValueError as e:
            assert 'distinct' in str(e)
        else:
            raise AssertionError('accepted duplicate labels %r' % bad)


def test_single_indefinite_grm_eigen_solver():
    """The 'eigen' solver is exact for negative eigenvalues: with one indefinite GRM it
    agrees with 'direct' (its profile-REML start, which clips them, is not used)."""
    d = rdr_data()
    rng = np.random.default_rng(2)
    Kop = d['Ks'][2]
    S, U = np.linalg.eigh(Kop)
    v = 0.15 * S + 1.0                                  # cov(y) = 0.15 Kop + I, positive definite
    y = 1.0 + U @ (np.sqrt(v) * rng.standard_normal(len(S)))
    G = greml.GRMSet.from_arrays([Kop], n_threads=1)
    a = greml.fit(G, y, solver='direct', double=True, n_threads=1)
    b = greml.fit(G, y, solver='eigen', double=True, n_threads=1)
    assert b.diagnostics['init'] == 'he' and b.diagnostics['min_eigenvalue'] < 0
    assert np.all(np.abs(a.var - b.var) < 0.02 * a.var_se), (a.var, b.var)
    assert np.all(np.abs(a.var - np.array([0.15, 1.0])) < 3 * a.var_se)


# ---------------------------------------------------------------------------------------
# odds and ends
# ---------------------------------------------------------------------------------------
def test_share_and_inputs():
    d = rdr_data()
    a = greml.fit(d['grms'], d['y'], solver='chol', n_threads=1)
    b = greml.fit(d['grms'], d['y'][::-1].copy(), solver='chol', share=a, n_threads=1)
    assert b.model._base is a.model._base               # probes and G * probes reused
    # dense arrays straight into fit, and a packed triangle into from_arrays
    n = 200
    K = d['Ks'][0][:n, :n]
    packed = np.concatenate([K[j:, j] for j in range(n)]).astype(np.float32)
    G1 = greml.GRMSet.from_arrays([packed], n_threads=1)
    r1 = greml.fit([K], d['y'][:n], solver='direct', n_threads=1)
    r2 = greml.fit(G1, d['y'][:n], solver='direct', n_threads=1)
    close(r1.var, r2.var, 1e-12, 'dense vs packed')
    try:
        greml.GRMSet.from_arrays([np.triu(K)])
    except ValueError:
        pass
    else:
        raise AssertionError('a non-symmetric matrix was accepted')
    try:
        greml.fit_glmm([K], d['y'][:n])
    except NotImplementedError:
        pass
    else:
        raise AssertionError('fit_glmm should not be implemented yet')


def test_collapsed_trust_region_returns():
    """Nearly collinear GRMs (and covariates) once sent the trust-region loop into an endless
    series of rejected radius-0 steps; the fit must return, not converged, with a message."""
    import signal

    def _timeout(*a):
        raise AssertionError('greml.fit did not return (trust-region radius collapsed)')

    n, m = 120, 60
    rng = np.random.default_rng(3)
    X = rng.standard_normal((n, m))
    A = X @ X.T / m

    def noise():
        Z = rng.standard_normal((n, m))
        return Z @ Z.T / m

    B = A + 0.1 * noise()
    P = (A + B) / 2 + 0.1 * noise()
    y = rng.standard_normal(n)
    C = np.column_stack([np.ones(n), rng.standard_normal((n, 10))])
    msgs = []
    old = signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(60)
    try:
        r = greml.fit([A, B, P], y, C, solver='direct', double=True, n_threads=1, log=msgs.append)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    assert not r.converged
    assert any('radius collapsed' in m_ for m_ in msgs)
    assert np.all(np.isfinite(r.var))


def test_chol_refactor_heuristic_and_evaluate_at():
    """Priority 2B: `choose_solver` keeps 'chol' default up to 45k (PCG opt-in); `PCGSolver`
    uses 2.2 * cg_expect * t_solve > t_chol with dynamic cg_expect, and `evaluate_at` avoids
    redundant spotrf when L is already valid at theta or compute_loglik=False."""
    from fastgreml import analysis as fg_analysis, reml as fg_reml
    assert fg_analysis.choose_solver('auto', 30000, 1) == 'chol'
    assert fg_analysis.choose_solver('auto', 45000, 1) == 'chol'
    assert fg_analysis.choose_solver('auto', 46000, 1) == 'pcg'

    d = smoke_data()
    ok = d['ph'].y2.notna().values
    K = d['G32'][0].astype(np.float64)[np.ix_(ok, ok)] / d['m']
    y = d['ph'].y2.values[ok]
    X = d['cov'][['age', 'sex']].values[ok]
    G = greml.GRMSet.from_arrays([K], n_threads=1)
    y_std = (y - y.mean()) / y.std()
    X_full = np.column_stack([np.ones(len(y)), X])
    Q, _ = np.linalg.qr(X_full, mode='reduced')
    M = fg_reml.Model(G, y_std[:, None], Q, solver='chol', seed=0, log=lambda *a: None)
    sv = M.solver
    theta0 = np.array([0.2, 0.8])
    ev0 = M.evaluate(theta0)
    assert ev0 is not None and sv.n_factor == 1
    # Simulate large-n regime where t_chol >> t_solve (e.g. ratio 15: 2.2*3=6.6 < 15 < 4*5=20)
    sv.t_chol = 15.0
    sv.t_solve = 1.0
    theta1 = np.array([0.35, 0.65])
    ev1 = M.evaluate(theta1)
    assert ev1 is not None and sv.n_factor == 1, 'should refine with CG rather than refactor'
    assert len(sv.n_cg) >= 1 and sv.cg_expect == max(1, sv.n_cg[0])
    # evaluate_at with compute_loglik=False must NOT force spotrf
    M.theta, M.ev, M.AI, M.history = theta1, ev1, M.average_information(ev1), []
    assert M.evaluate_at(theta1, compute_loglik=False)
    assert sv.n_factor == 1
    # evaluate_at with compute_loglik=True at theta0 (already factored) must NOT refactor
    assert M.evaluate_at(theta0, compute_loglik=True)
    assert sv.n_factor == 1 and M.logL_at_estimates is not None
    # evaluate_at with compute_loglik=True at theta1 (not factored there) refactors once for exact logL
    assert M.evaluate_at(theta1, compute_loglik=True)
    assert sv.n_factor == 2 and M.logL_at_estimates is not None
    # A second evaluate_at at the same theta1 reuses the fresh factor (zero extra spotrf)
    ll1 = M.logL_at_estimates
    assert M.evaluate_at(theta1, compute_loglik=True)
    assert sv.n_factor == 2 and M.logL_at_estimates == ll1


if __name__ == '__main__':
    import time
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        t0 = time.time()
        fn()
        print('%-45s ok  (%.1f s)' % (name, time.time() - t0))
    print('\n%d / %d passed' % (len(tests), len(tests)))
