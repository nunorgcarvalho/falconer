"""falconer.he.fit_pairs: Haseman-Elston over a set of pairs (falconer/he_pairs.py)."""
import numpy as np
import pytest
import scipy.sparse as sp

from falconer import he
from falconer.he_pairs import SparseGRMs, group_matrix, sibling_matrix, table_regressors
from falconer.relreg import assign_blocks


def _rsym(rng, n, dens):
    M = rng.normal(size=(n, n)) * (rng.random((n, n)) < dens)
    M = np.triu(M, 1)
    M = M + M.T
    np.fill_diagonal(M, 1.0)
    return M


@pytest.fixture(scope='module')
def small():
    rng = np.random.default_rng(1)
    n = 60
    d = dict(n=n, fam=rng.integers(0, 15, n), Ks=[_rsym(rng, n, 0.2), _rsym(rng, n, 0.1)],
             y=rng.normal(size=n), X=rng.normal(size=(n, 2)), focal=rng.random(n) < 0.3)
    d['y'][3] = np.nan
    return d


def _brute(d, mode, excl, nb, explicit=None):
    """The moment equations of he.fit (diagonal=False) with the test matrices restricted to the
    enumerated set of pairs, densely, and their solution with each hash block's pairs removed
    (residuals and projection kept)."""
    y, X, Ks, f, fam = d['y'], d['X'], d['Ks'], d['focal'], d['fam']
    used = np.flatnonzero(np.isfinite(y))
    m = len(used)
    Q, _ = np.linalg.qr(np.column_stack([np.ones(m), X[used]]))
    P = np.eye(m) - Q @ Q.T
    r = P @ y[used]
    Kk = [K[np.ix_(used, used)] for K in Ks]
    fu, fa = f[used], fam[used]
    keep_set = None
    if explicit is not None:
        new = {o: k for k, o in enumerate(used)}
        keep_set = {(min(new[a], new[b]), max(new[a], new[b])) for a, b in zip(*explicit) if a in new and b in new}
    S = np.zeros((m, m), dtype=bool)
    for i in range(m):
        for j in range(i + 1, m):
            if mode == 'focal' and not (fu[i] or fu[j]):
                continue
            if mode == 'listed' and all(K[i, j] == 0 for K in Kk):
                continue
            if keep_set is not None and (i, j) not in keep_set:
                continue
            if excl and fa[i] == fa[j]:
                continue
            S[i, j] = S[j, i] = True
    A = [K * S for K in Kk] + [np.eye(m)]
    Km = Kk + [np.eye(m)]
    blk = assign_blocks(fa, n_blocks=nb, method='hash')

    def solve(keep):
        w = np.outer(keep, keep)                       # pairs with no member deleted
        PAP = [P @ Aa @ P for Aa in A]
        M = np.array([[np.sum(PAP[a] * Km[k] * w) for k in range(len(Km))] for a in range(len(A))])
        q = np.array([r @ (Aa * w) @ r for Aa in A])
        return np.linalg.solve(M, q)
    est = solve(np.ones(m, dtype=bool))
    loo = np.array([solve(blk != bb) for bb in range(nb)])
    return est, loo, int(np.triu(S, 1).sum())


@pytest.mark.parametrize('mode', ['all', 'focal', 'listed'])
@pytest.mark.parametrize('excl', [False, True])
def test_matches_brute_force(small, mode, excl):
    pairs = {'all': None, 'focal': small['focal'], 'listed': 'listed'}[mode]
    res = he.fit_pairs(small['Ks'], small['y'], small['X'], pairs=pairs,
                       exclude_within=small['fam'] if excl else None, groups=small['fam'], n_blocks=7,
                       se='jackknife')
    b, loo, n_pairs = _brute(small, mode, excl, 7)
    assert res.n_pairs == n_pairs
    np.testing.assert_allclose(res.estimates[:3], b, rtol=0, atol=1e-10)
    np.testing.assert_allclose(res.loo_raw[:, :3], loo, rtol=0, atol=1e-10)
    assert res.block_method == 'hash'


def test_explicit_pairs(small):
    rng = np.random.default_rng(3)
    n = small['n']
    a = rng.integers(0, n, 300)
    b = rng.integers(0, n, 300)
    keep = a != b
    a, b = a[keep], b[keep]
    res = he.fit_pairs(small['Ks'], small['y'], small['X'], pairs=(a, b), groups=small['fam'], n_blocks=7,
                       se='jackknife')
    bb, loo, n_pairs = _brute(small, 'all', False, 7, explicit=(a, b))
    assert res.n_pairs == n_pairs
    np.testing.assert_allclose(res.estimates[:3], bb, atol=1e-10)
    np.testing.assert_allclose(res.loo_raw[:, :3], loo, atol=1e-10)


def test_input_forms_agree(small):
    Ks = small['Ks']
    r_dense = he.fit_pairs(Ks, small['y'], small['X'], pairs=small['focal'], groups=small['fam'], n_blocks=7)
    r_sparse = he.fit_pairs([sp.csr_matrix(K) for K in Ks], small['y'], small['X'], pairs=small['focal'],
                            groups=small['fam'], n_blocks=7)
    r_set = he.fit_pairs(SparseGRMs(Ks, ['a', 'b']), small['y'], small['X'], pairs=small['focal'],
                         groups=small['fam'], n_blocks=7)
    iu, xu = np.triu_indices(small['n'], 1)
    tab = table_regressors(iu, xu, {'a': Ks[0][iu, xu], 'b': Ks[1][iu, xu]})
    r_tab = he.fit_pairs(tab, small['y'], small['X'], pairs=small['focal'], groups=small['fam'], n_blocks=7,
                         diag={'a': 1.0, 'b': 1.0})
    for r in (r_sparse, r_set, r_tab):
        np.testing.assert_allclose(r.estimates, r_dense.estimates, atol=1e-12)
        np.testing.assert_allclose(r.var_se, r_dense.var_se, rtol=1e-9)
    assert r_set.components == ['a', 'b'] and r_tab.components == ['a', 'b']
    assert r_dense.get('var', 'grm1').estimate == r_dense.var[0]
    assert np.isfinite(r_dense.var_e)


def test_equals_he_fit():
    """Dense matrices, all pairs: he.fit's equations exactly (estimates, jackknife values and the
    exact sandwich); the probe sandwich agrees with the exact one."""
    rng = np.random.default_rng(2)
    n, m = 200, 400
    Z = rng.binomial(2, 0.3, size=(n, m)).astype(float)
    Z = (Z - Z.mean(0)) / Z.std(0)
    K = Z @ Z.T / m
    fam = np.arange(n) // 2
    S = (fam[:, None] == fam[None, :]).astype(float)
    V = 0.5 * K + 0.2 * S + 0.3 * np.eye(n)
    y = np.linalg.cholesky(V) @ rng.normal(size=n) + 2.0
    X = rng.normal(size=(n, 2))
    r0 = he.fit_pairs([K, S], y, X, n_probes=0, groups=fam, n_blocks=20, blocks='contiguous')
    r1 = he.fit_pairs([K, S], y, X, n_probes=400, groups=fam, n_blocks=20)
    h = he.fit([K, S], y, X, n_probes=0)
    hj = he.fit([K, S], y, X, se='jackknife', groups=fam, n_blocks=20)
    np.testing.assert_allclose(r0.var, h.var, rtol=1e-6, atol=1e-7)          # he.fit: single precision
    np.testing.assert_allclose(r0.var_se, h.var_se, rtol=1e-5)
    np.testing.assert_allclose(r0.loo_raw[:, :3], hj.jackknife_raw, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(r0.loo[:, :3], hj.jackknife, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(r0.cov_jackknife[:3, :3], hj.cov, rtol=1e-3, atol=1e-7)
    np.testing.assert_allclose(r0.cov_jackknife_raw[:3, :3], hj.cov_jackknife_raw, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(r1.var_se, r0.var_se, rtol=0.1)
    assert r0.se_probes == 0 and r1.se_probes == 400
    assert r0.cov_jackknife.shape == (4, 4)


def test_validation(small):
    K = small['Ks'][0].copy()
    K[0, 1] += 1.0
    with pytest.raises(ValueError, match='not symmetric'):
        he.fit_pairs([K], small['y'])
    with pytest.raises(ValueError, match='listed twice'):
        he.fit_pairs({'a': (np.array([0, 1]), np.array([1, 0]), np.array([1.0, 1.0]))}, small['y'])
    with pytest.raises(ValueError, match='distinct'):
        he.fit_pairs({'a': (np.array([0, 2]), np.array([0, 1]), np.array([1.0, 1.0]))}, small['y'])
    with pytest.raises(ValueError, match='one jackknife block'):
        he.fit_pairs(small['Ks'], small['y'], exclude_within=small['fam'], groups=np.arange(small['n']))
    msgs = []
    he.fit_pairs({'a': (np.array([0, 2]), np.array([1, 3]), np.array([1.0, 2.0]))},
                 np.r_[np.ones(4), np.zeros(56)] + np.arange(60) * 0.01, n_blocks=5, se='jackknife', log=msgs.append)
    assert any('no diagonal for a' in v for v in msgs)       # a pair table without diag=


def test_group_matrices():
    M = group_matrix(['a', 'b', 'a', None, 'b', 'c'])
    D = M.toarray()
    assert D[0, 2] == 1 and D[1, 4] == 1 and D[0, 1] == 0 and D[3].sum() == 1 and np.all(np.diag(D) == 1)
    S = sibling_matrix([0, 0, 0, -1, 2], [1, 1, 5, 1, 3]).toarray()
    assert S[0, 1] == 1 and S[0, 2] == 0 and S[3].sum() == 1


def test_blocks_line_up_with_sibreg():
    rng = np.random.default_rng(4)
    n = 300
    fam = rng.integers(0, 120, n).astype(str)
    K = group_matrix(fam)
    y = rng.normal(size=n)
    res = he.fit_pairs([K], y, groups=fam, n_blocks=30, se='jackknife')
    np.testing.assert_array_equal(res.block, assign_blocks(fam, n_blocks=30, method='hash'))


def _low_rank_case(seed=3, n=80):
    """Sparse components, low-rank values on every unstored pair, and the dense full matrices."""
    rng = np.random.default_rng(seed)
    mask = np.triu(rng.random((n, n)) < 0.15, 1)
    sparse, lrs, full = [], [], []
    for k in range(3):
        v = np.where(mask, rng.normal(0.1, 0.05, (n, n)), 0.0)
        S = v + v.T
        np.fill_diagonal(S, 1.0)
        U, V = (rng.normal(0, 0.05, (n, 2)), rng.normal(0, 0.05, (n, 2))) if k else \
            (np.zeros((n, 1)), np.zeros((n, 1)))
        F = np.where(mask | mask.T, S, 0.5 * (U @ V.T + V @ U.T))
        np.fill_diagonal(F, 1.0)
        sparse.append(sp.csr_matrix(S))
        lrs.append((U, V))
        full.append(F)
    return dict(n=n, sparse=sparse, lrs=lrs, full=full, y=rng.normal(size=n),
                X=rng.normal(size=(n, 2)), fam=rng.integers(0, 25, n), focal=rng.random(n) < 0.4)


@pytest.mark.parametrize('kw', ['all', 'focal', 'within', 'focal_within', 'focal_pairs'])
def test_low_rank_equals_dense(kw):
    """Sparse components plus low-rank parts give the dense fit of the full matrices: estimates,
    every delete-one-block value and the exact sandwich."""
    d = _low_rank_case()
    opts = {'all': {}, 'focal': dict(pairs=d['focal']), 'within': dict(exclude_within=d['fam']),
            'focal_within': dict(pairs=d['focal'], exclude_within=d['fam']),
            'focal_pairs': dict(pairs=d['focal'], groups=d['fam'],
                                exclude_pairs=(np.array([0, 3, 5, 7]), np.array([1, 9, 6, 70])))}[kw]
    a = he.fit_pairs(d['full'], d['y'], d['X'], se='sandwich', n_probes=0, **opts)
    b = he.fit_pairs(d['sparse'], d['y'], d['X'], se='sandwich', n_probes=0, low_rank=d['lrs'],
                     **opts)
    assert a.n_pairs == b.n_pairs
    assert np.allclose(a.estimates, b.estimates, rtol=1e-10, atol=1e-12)
    assert np.allclose(a.loo_raw, b.loo_raw, rtol=1e-10, atol=1e-12)
    assert np.allclose(a.loo, b.loo, rtol=1e-8, atol=1e-10)              # the correction too
    assert np.allclose(a.cov_sandwich, b.cov_sandwich, rtol=1e-9, atol=1e-14)
    # probes: the same estimator, the sandwich from probes through the low-rank operators
    c = he.fit_pairs(d['sparse'], d['y'], d['X'], n_probes=50, low_rank=d['lrs'], **opts)
    assert np.allclose(c.estimates, b.estimates) and np.all(np.isfinite(c.var_se))


def test_zero_low_rank_changes_nothing():
    d = _low_rank_case()
    z = [(np.zeros((d['n'], 1)), np.zeros((d['n'], 1)))] * 3
    a = he.fit_pairs(d['sparse'], d['y'], d['X'], pairs=d['focal'])
    b = he.fit_pairs(d['sparse'], d['y'], d['X'], pairs=d['focal'], low_rank=z)
    assert np.array_equal(a.estimates, b.estimates) and np.allclose(a.loo, b.loo, rtol=1e-8, atol=1e-10)
    assert np.array_equal(a.cov_sandwich, b.cov_sandwich)
    with pytest.raises(ValueError):
        he.fit_pairs(d['sparse'], d['y'], d['X'], pairs='listed', low_rank=d['lrs'])


# ---- several phenotypes per fit ---------------------------------------------------------------

def _same_fit(a, b, rtol=1e-9):
    """Two HEPairsResult equal to rounding: estimates, delete-one values, both covariances."""
    assert a.n == b.n and a.n_pairs == b.n_pairs and a.components == b.components
    assert np.allclose(a.estimates, b.estimates, rtol=rtol, atol=1e-13)
    assert np.allclose(a.loo_raw, b.loo_raw, rtol=rtol, atol=1e-13, equal_nan=True)
    # the cross-block pair correction's eigenvalue floor carries rounding up to about 1e-11
    assert np.allclose(a.loo, b.loo, rtol=1e-8, atol=1e-9, equal_nan=True)
    assert np.allclose(a.cov_jackknife, b.cov_jackknife, rtol=1e-8, atol=1e-12)
    if b.cov_sandwich is not None:
        assert np.allclose(a.cov_sandwich, b.cov_sandwich, rtol=rtol, atol=1e-15)
    assert np.allclose(a.var_se, b.var_se, rtol=rtol, atol=1e-13)


def _multi_y(rng, n, T, miss=()):
    Y = rng.normal(size=(n, T))
    for i in miss:
        Y[i] = np.nan
    return Y


@pytest.mark.parametrize('kw', ['all', 'focal', 'within', 'focal_within', 'focal_pairs'])
@pytest.mark.parametrize('n_probes', [0, 40])
def test_multi_equals_one_at_a_time_low_rank(kw, n_probes):
    """(n, T) phenotypes share the moments: every column's result equals its own fit, with
    sparse + low-rank components, every pair set, exact and probe sandwiches."""
    d = _low_rank_case()
    opts = {'all': {}, 'focal': dict(pairs=d['focal']), 'within': dict(exclude_within=d['fam']),
            'focal_within': dict(pairs=d['focal'], exclude_within=d['fam']),
            'focal_pairs': dict(pairs=d['focal'], groups=d['fam'],
                                exclude_pairs=(np.array([0, 3, 5, 7]), np.array([1, 9, 6, 70])))}[kw]
    Y = _multi_y(np.random.default_rng(5), d['n'], 4, miss=(2, 11))
    out = he.fit_pairs(d['sparse'], Y, d['X'], n_probes=n_probes, low_rank=d['lrs'], **opts)
    assert isinstance(out, list) and len(out) == 4
    for t in range(4):
        one = he.fit_pairs(d['sparse'], Y[:, t], d['X'], n_probes=n_probes, low_rank=d['lrs'], **opts)
        _same_fit(out[t], one)
        assert np.array_equal(out[t].individuals, one.individuals)


@pytest.mark.parametrize('se', ['sandwich', 'jackknife'])
def test_multi_equals_one_at_a_time_tables(small, se):
    """Pair tables and dense matrices, explicit pair lists and hash blocks."""
    rng = np.random.default_rng(8)
    n = small['n']
    Y = _multi_y(rng, n, 3, miss=(3, 40))
    a, b = np.triu_indices(n, 1)
    keep = rng.random(len(a)) < 0.3
    tab = table_regressors(a[keep], b[keep], {'u': small['Ks'][0][a[keep], b[keep]],
                                              'v': small['Ks'][1][a[keep], b[keep]]})
    for regs, kw in ((small['Ks'], dict(pairs=small['focal'])),
                     (tab, dict(pairs='listed', diag=1.0)),
                     (small['Ks'], dict(pairs=(a[keep][:300], b[keep][:300]))),
                     (small['Ks'], dict(exclude_within=small['fam']))):
        out = he.fit_pairs(regs, Y, small['X'], groups=small['fam'], n_blocks=7, se=se, n_probes=30, **kw)
        for t in range(3):
            _same_fit(out[t], he.fit_pairs(regs, Y[:, t], small['X'], groups=small['fam'], n_blocks=7,
                                           se=se, n_probes=30, **kw))


def test_multi_inputs():
    """One column gives a list of one; differing missingness is refused."""
    d = _low_rank_case()
    Y = _multi_y(np.random.default_rng(2), d['n'], 2)
    out = he.fit_pairs(d['sparse'], Y[:, :1], d['X'])
    assert isinstance(out, list) and len(out) == 1
    _same_fit(out[0], he.fit_pairs(d['sparse'], Y[:, 0], d['X']))
    Y[4, 1] = np.nan
    with pytest.raises(ValueError, match='missingness'):
        he.fit_pairs(d['sparse'], Y, d['X'])


# ---- jackknife: cross-block pairs ---------------------------------------------------------------

def test_jackknife_counts_cross_block_pairs_once(small):
    """The plain delete-one-block jackknife removes a pair across blocks b, b' with b and again
    with b'; the fit subtracts the second count, (B - 1)/B M^-1 (sum_{b<b'} v v') M^-T with v the
    pairs' moment residuals 2 A_ij (r_i r_j - sum_k theta_k K_k,ij), enumerated here densely
    (the covariate projection's share is not part of v), and maps loo to that covariance."""
    y, X, Ks, fam = small['y'], small['X'], small['Ks'], small['fam']
    B = 7
    res = he.fit_pairs(Ks, y, X, groups=fam, n_blocks=B, se='jackknife')
    used = np.flatnonzero(np.isfinite(y))
    Q, _ = np.linalg.qr(np.column_stack([np.ones(used.size), X[used]]))
    r = y[used] - Q @ (Q.T @ y[used])
    blk = assign_blocks(fam[used], n_blocks=B, method='hash')
    th = res.estimates[:2]
    V = {}
    for i in range(used.size):
        for j in range(i + 1, used.size):
            if blk[i] == blk[j]:
                continue
            key = (min(blk[i], blk[j]), max(blk[i], blk[j]))
            fit = sum(th[k] * Ks[k][used[i], used[j]] for k in range(2))
            e = [2 * Ks[a][used[i], used[j]] * (r[i] * r[j] - fit) for a in range(2)] + [0.0]
            V[key] = V.get(key, np.zeros(3)) + np.array(e)
    S = sum(np.outer(v, v) for v in V.values())
    Mi = np.linalg.inv(res.M)
    C = res.cov_jackknife_raw[:3, :3] - (B - 1) / B * Mi @ S @ Mi.T
    w, U = np.linalg.eigh(C)                     # (negative eigenvalues, from 7 blocks, set to 0)
    np.testing.assert_allclose((U * np.maximum(w, 0)) @ U.T, res.cov_jackknife[:3, :3],
                               rtol=1e-6, atol=1e-7)
    jc = lambda L: (len(L) - 1) / len(L) * (L - L.mean(0)).T @ (L - L.mean(0))
    np.testing.assert_allclose(jc(res.loo), res.cov_jackknife, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(jc(res.loo_raw), res.cov_jackknife_raw, rtol=1e-12, atol=1e-15)
    assert np.allclose(res.loo[:, 3], res.loo_raw[:, 3])                     # var_y unchanged


def test_jackknife_calibrated_with_weak_relatedness():
    """Unrelated people with a GRM (all pairs weakly related, the pair-level part dominates):
    over phenotypes, the plain jackknife overstates the empirical SD by about sqrt(2); the
    corrected one matches it, as the sandwich does."""
    rng = np.random.default_rng(3)
    n, m, T = 400, 1500, 40
    Z = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(float)
    Z = (Z - Z.mean(0)) / Z.std(0)
    G = Z @ Z.T / m
    Y = np.column_stack([Z @ rng.normal(0, np.sqrt(0.5 / m), m) + rng.normal(0, np.sqrt(0.5), n)
                         for _ in range(T)])
    out = he.fit_pairs([G], Y, groups=np.arange(n), n_blocks=50, se='sandwich', n_probes=50)
    est = np.array([r.estimates[:2] for r in out])
    sd = est.std(0, ddof=1)
    jk = np.array([np.sqrt(np.diag(r.cov_jackknife)[:2]) for r in out]).mean(0) / sd
    raw = np.array([np.sqrt(np.diag(r.cov_jackknife_raw)[:2]) for r in out]).mean(0) / sd
    sw = np.array([np.sqrt(np.diag(r.cov_sandwich)[:2]) for r in out]).mean(0) / sd
    assert np.all(raw > 1.2), raw
    assert np.all(np.abs(jk - 1) < 0.15), jk
    assert np.all(np.abs(sw - 1) < 0.2), sw


# ---- the dense path ------------------------------------------------------------------------------

def _dense_case(n=150, diag='zero', seed=4):
    """Dense band-like regressors (every pair nonzero in the first), a sibling matrix, covariates
    and phenotypes with two missing rows."""
    rng = np.random.default_rng(seed)
    fam = rng.integers(0, n // 3, n)
    Ks = []
    for dens in (1.0, 0.5, 0.05):
        M = np.triu(rng.exponential(0.01, (n, n)) * (rng.random((n, n)) < dens), 1)
        M = M + M.T
        if diag == 'one':
            np.fill_diagonal(M, 1.0)
        elif diag == 'vary':
            np.fill_diagonal(M, rng.uniform(0.5, 1.5, n))
        Ks.append(M)
    S = group_matrix(fam, diag=0.0 if diag == 'zero' else 1.0)
    Y = rng.normal(size=(n, 3))
    Y[[2, 40]] = np.nan
    return dict(n=n, fam=fam, regs={'a': Ks[0], 'b': Ks[1], 'c': Ks[2], 'sib': S}, Ks=Ks, S=S, Y=Y,
                X=rng.normal(size=(n, 2)))


def _close(x, y, tol):
    """Equal to `tol` of the array's largest entry (rounding in sums of many pairs)."""
    if y is None:
        assert x is None
        return
    scale = max(float(np.nanmax(np.abs(y))), 1e-300)
    np.testing.assert_allclose(x, y, rtol=0, atol=tol * scale, equal_nan=True)


def _same_list(a, b, tol=1e-10):
    """Dense and sparse fits equal to rounding.  The cross-block corrected jackknife is compared
    to 1e-6 of its scale: its inputs (the raw jackknife and the cross-block pair sums) agree to
    about 1e-15, but its map (square roots of a covariance with eigenvalues raised to a floor,
    raw covariances with condition numbers near 1e6 here) amplifies their rounding."""
    a = a if isinstance(a, list) else [a]
    b = b if isinstance(b, list) else [b]
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.n == y.n and x.n_pairs == y.n_pairs and x.components == y.components
        for k in ('estimates', 'loo_raw', 'cov_jackknife_raw', 'cov_sandwich', 'M', 'q'):
            _close(getattr(x, k), getattr(y, k), tol)
        for k in ('loo', 'cov_jackknife'):
            _close(getattr(x, k), getattr(y, k), 1e-6)
        _close(x.var_se, y.var_se, tol if y.se_method == 'sandwich' else 1e-6)
        assert x.n_stored == y.n_stored and x.n_blocks == y.n_blocks
        assert np.array_equal(x.individuals, y.individuals) and np.array_equal(x.block, y.block)
        assert x.diagnostics['path'] == 'dense' and y.diagnostics['path'] == 'sparse'


@pytest.mark.parametrize('diag', ['zero', 'one', 'vary'])
@pytest.mark.parametrize('opts', ['hash', 'contiguous', 'given', 'jackknife', 'exact', 'no_intercept'])
def test_dense_equals_sparse(diag, opts):
    """The dense (BLAS) path gives the sparse path's fit to rounding: estimates, delete-one-block
    values (raw and corrected), both jackknife covariances and the sandwich, for one and several
    phenotypes, every block scheme, constant and varying diagonals."""
    d = _dense_case(diag=diag)
    kw = {'hash': dict(groups=d['fam'], blocks='hash', n_blocks=20, n_probes=30),
          'contiguous': dict(n_blocks=11, n_probes=30),
          'given': dict(blocks=np.arange(d['n']) % 9, n_probes=30),
          'jackknife': dict(groups=d['fam'], n_blocks=10, se='jackknife'),
          'exact': dict(groups=d['fam'], n_blocks=10, n_probes=0),
          'no_intercept': dict(add_intercept=False, n_blocks=10, n_probes=20)}[opts]
    X = None if opts == 'no_intercept' else d['X']
    for Y in (d['Y'], d['Y'][:, 0]):
        _same_list(he.fit_pairs(d['regs'], Y, X, dense=True, n_threads=2, **kw),
                   he.fit_pairs(d['regs'], Y, X, dense=False, **kw))


def test_dense_input_forms():
    """Pair tables (with diag=) and sparse matrices are densified; the fit is the sparse path's."""
    d = _dense_case(diag='zero')
    n = d['n']
    a, b = np.triu_indices(n, 1)
    K = d['Ks'][1]
    keep = K[a, b] != 0
    regs = dict(table_regressors(a[keep], b[keep], {'u': K[a[keep], b[keep]]}),
                dense_one=d['Ks'][0], sp=sp.csr_matrix(d['Ks'][2]))
    kw = dict(groups=d['fam'], n_blocks=12, n_probes=25, diag={'u': 0.5})
    _same_list(he.fit_pairs(regs, d['Y'], d['X'], dense=True, **kw),
               he.fit_pairs(regs, d['Y'], d['X'], dense=False, **kw))


def test_dense_threads_agree():
    """The row pass in 1 or 3 threads gives the same fit to rounding."""
    d = _dense_case(diag='vary')
    kw = dict(groups=d['fam'], n_blocks=15, n_probes=20, dense=True)
    a = he.fit_pairs(d['regs'], d['Y'], d['X'], n_threads=1, **kw)
    b = he.fit_pairs(d['regs'], d['Y'], d['X'], n_threads=3, **kw)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x.estimates, y.estimates, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(x.cov_sandwich, y.cov_sandwich, rtol=1e-12, atol=1e-18)
        np.testing.assert_allclose(x.loo_raw, y.loo_raw, rtol=1e-12, atol=1e-15)


def test_dense_choice():
    """dense=None picks the dense path for a dense regressor at n >= 500 and all pairs; dense=True
    refuses pair sets, exclusions and low-rank parts; the sparse path stays for sparse inputs."""
    d = _dense_case(n=520)
    y = d['Y'][:, 0]
    assert he.fit_pairs(d['regs'], y, d['X'], n_probes=5).diagnostics['path'] == 'dense'
    assert he.fit_pairs({'sib': d['S']}, y, d['X'], n_probes=5).diagnostics['path'] == 'sparse'
    small = _dense_case(n=100)
    assert he.fit_pairs(small['regs'], small['Y'][:, 0], n_probes=5).diagnostics['path'] == 'sparse'
    for kw in (dict(pairs=np.arange(100) < 30), dict(exclude_within=small['fam'])):
        with pytest.raises(ValueError, match='dense path'):
            he.fit_pairs(small['regs'], small['Y'][:, 0], dense=True, **kw)
    with pytest.raises(ValueError, match='dense'):
        he.fit_pairs(small['regs'], small['Y'][:, 0], dense='yes')


def test_fit_pairs_models_shares_regressors():
    """Several models sharing matrices: each result equals its own fit_pairs (sparse path), on
    the dense path (one pass, one set of probe products) and when each model falls back."""
    d = _dense_case(diag='one')
    Ka, Kb, Kc, S = d['Ks'] + [d['S']]
    models = {'m1': {'a': Ka, 'b': Kb}, 'm2': {'a': Ka, 'c': Kc, 'sib': S}, 'm3': {'bc': Kb + Kc},
              'm4': [Ka, Kb, Kc]}
    kw = dict(groups=d['fam'], n_blocks=13, n_probes=25)
    out = he.fit_pairs_models(models, d['Y'], d['X'], dense=True, **kw)
    assert list(out) == list(models)
    for m, regs in models.items():
        _same_list(out[m], he.fit_pairs(regs, d['Y'], d['X'], dense=False, **kw))
    back = he.fit_pairs_models(models, d['Y'], d['X'], dense=False, **kw)
    for m in models:
        _same_fit(back[m][0], he.fit_pairs(models[m], d['Y'], d['X'], dense=False, **kw)[0], rtol=1e-12)
        assert back[m][0].diagnostics['path'] == 'sparse'
    with pytest.raises(ValueError, match='names'):
        he.fit_pairs_models(models, d['Y'], names=['x'])


# ---- IBD-length band matrices from a segment table ------------------------------------------------

def _segments(rng, n=40, S=600):
    i = rng.integers(0, n, S)
    x = (i + rng.integers(1, n, S)) % n                  # never i
    return i, x, rng.exponential(8.0, S)


def test_band_matrices_by_hand():
    """Each band sums length / (2 L) over its segments, symmetric with a zero diagonal; bands
    are half-open [lo, hi); the other forms, the nested forms, the remainder and chunks agree."""
    from falconer.he_pairs import band_matrices, band_name
    rng = np.random.default_rng(11)
    n, L = 40, 3500.0
    i, x, ln = _segments(rng, n)
    ln[:3] = [2.0, 5.0, 100.0]                           # on the edges: in the band above
    edges = [2, 5, 13, 35, 100]
    D = band_matrices(i, x, ln, edges, n, genome_length=L)
    assert list(D) == ['b100', 'b35_100', 'b13_35', 'b5_13', 'b2_5']
    cuts = edges + [np.inf]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        ref = np.zeros((n, n))
        for a, b, v in zip(i, x, ln):
            if lo <= v < hi:
                ref[a, b] += v / (2 * L)
                ref[b, a] += v / (2 * L)
        np.testing.assert_allclose(D[band_name(lo, hi)], ref, rtol=1e-12, atol=1e-15)
    Sd = band_matrices(i, x, ln, edges, n, genome_length=L, form='sparse')
    Tb = band_matrices(i, x, ln, edges, n, genome_length=L, form='table')
    for nm in D:
        np.testing.assert_allclose(Sd[nm].toarray(), D[nm], rtol=1e-12, atol=1e-15)
        a, b, v = Tb[nm]
        assert np.all(a < b)
        T_ = np.zeros((n, n))
        T_[a, b] = v
        np.testing.assert_allclose(T_ + T_.T, D[nm], rtol=1e-12, atol=1e-15)
    C = band_matrices(i, x, ln, edges, n, genome_length=L, cumulative=True)
    assert list(C) == ['ge100', 'ge35', 'ge13', 'ge5', 'ge2']
    np.testing.assert_allclose(C['ge13'], D['b100'] + D['b35_100'] + D['b13_35'], rtol=1e-12)
    Kall = sum(D.values()) + band_matrices(i, x, ln, [0, 2], n, genome_length=L)['b0_2']
    np.fill_diagonal(Kall, 0.7)
    R = band_matrices(i, x, ln, edges, n, genome_length=L, remainder=Kall)
    full = band_matrices(i, x, ln, [0] + edges, n, genome_length=L)
    np.testing.assert_allclose(R['b0_2'], full['b0_2'], atol=1e-14)
    half = len(i) // 2
    for form in ('dense', 'sparse'):
        acc = band_matrices(i[:half], x[:half], ln[:half], edges, n, genome_length=L, form=form)
        acc = band_matrices(i[half:], x[half:], ln[half:], edges, n, genome_length=L, form=form, out=acc)
        for nm in D:
            A = acc[nm].toarray() if form == 'sparse' else acc[nm]
            np.testing.assert_allclose(A, D[nm], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(band_matrices(i, x, ln, edges, n, scale=2.0)['b2_5'],
                               D['b2_5'] * 2.0 * 2 * L, rtol=1e-12)


def test_band_matrices_validation_and_fit():
    """Bad inputs are refused; dense and table bands give the same fit_pairs fit."""
    from falconer.he_pairs import band_matrices
    rng = np.random.default_rng(12)
    n = 60
    i, x, ln = _segments(rng, n, 3000)
    with pytest.raises(ValueError, match='genome_length'):
        band_matrices(i, x, ln, [2, 5], n)
    with pytest.raises(ValueError, match='ascending'):
        band_matrices(i, x, ln, [5, 2], n, genome_length=100.0)
    with pytest.raises(ValueError, match='distinct'):
        band_matrices([1], [1], [3.0], [2], n, genome_length=100.0)
    with pytest.raises(ValueError, match='lie in'):
        band_matrices([1], [n], [3.0], [2], n, genome_length=100.0)
    edges = [0, 5, 13]
    D = band_matrices(i, x, ln, edges, n, genome_length=100.0)
    Tb = band_matrices(i, x, ln, edges, n, genome_length=100.0, form='table')
    y = rng.normal(size=n)
    kw = dict(n_blocks=6, n_probes=20, dense=False)
    a = he.fit_pairs(D, y, **kw)
    b = he.fit_pairs(Tb, y, pairs=None, **kw)
    np.testing.assert_allclose(a.estimates, b.estimates, rtol=1e-10)
    np.testing.assert_allclose(a.cov_sandwich, b.cov_sandwich, rtol=1e-10)


# ---- region blocks --------------------------------------------------------------------------------

def test_region_blocks():
    """One block per region; families kept whole in their most common region; merging into
    n_blocks balanced or hashed; unknown regions in one block of their own."""
    from falconer.he_pairs import grid_regions, region_blocks
    reg = np.array(['a', 'a', 'b', 'b', 'b', 'c', None, 'c', 'd', 'a'], dtype=object)
    blk = region_blocks(reg)
    assert blk.tolist() == [0, 0, 1, 1, 1, 2, 4, 2, 3, 0]
    fam = np.array([0, 0, 0, 1, 1, 2, 2, 3, 4, 5])        # family 0 mostly in 'a'; 2 has one known
    blk = region_blocks(reg, groups=fam)
    assert blk.tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 3, 0]
    tie = region_blocks(np.array(['b', 'a', 'a']), groups=np.array([7, 7, 8]))
    assert tie.tolist() == [0, 0, 1]                     # the tie goes to the region seen first
    rng = np.random.default_rng(5)
    reg = rng.choice(40, 3000, p=rng.dirichlet(np.ones(40)))
    bal = region_blocks(reg, n_blocks=8)
    sizes = np.bincount(bal)
    assert len(sizes) == 8 and sizes.min() > 0
    for r in range(40):                                  # a region is never split
        assert len(np.unique(bal[reg == r])) <= 1
    hs = region_blocks(reg, n_blocks=8, method='hash')
    assert np.array_equal(hs, assign_blocks(reg, n_blocks=8, method='hash'))
    with pytest.raises(ValueError, match='two blocks'):
        region_blocks(np.array(['a', 'a']))
    u = rng.normal(size=500)
    v = rng.normal(size=500)
    u[3] = np.nan
    g = grid_regions(u, v, n_u=4, n_v=5)
    assert g[3] == -1 and g.max() < 20 and len(np.unique(g[g >= 0])) == 20
    assert abs(np.bincount(g[g >= 0] // 5).min() - 499 / 4) <= 1
    b2 = region_blocks(g)
    assert b2[3] == b2.max() and len(np.unique(b2)) == 21


def test_region_blocks_in_fit():
    """region_blocks output works as fit_pairs blocks, with families nested in the regions."""
    from falconer.he_pairs import region_blocks
    d = _dense_case(n=120)
    rng = np.random.default_rng(9)
    region = rng.integers(0, 12, d['n'])
    blk = region_blocks(region, groups=d['fam'])
    regs = {k: v for k, v in d['regs'].items() if k != 'sib'}
    res = he.fit_pairs(regs, d['Y'][:, 0], d['X'], blocks=blk, exclude_within=d['fam'],
                       se='jackknife', dense=False)
    assert res.block_method == 'given' and res.n_blocks == len(np.unique(blk))
    assert np.all(np.isfinite(res.var_se))


# ---- the naive HE SE predictor ----------------------------------------------------------------------

def test_predict_se_by_hand():
    """Var(y) sqrt[(Xc'Xc)^-1] over all pairs, from dense, sparse and pair-table inputs."""
    from falconer.he_pairs import predict_se
    rng = np.random.default_rng(13)
    n = 50
    Ks = [_rsym(rng, n, 0.6), _rsym(rng, n, 0.1)]
    a, b = np.triu_indices(n, 1)
    Xc = np.column_stack([K[a, b] for K in Ks])
    Xc = Xc - Xc.mean(0)
    ref = 2.0 * np.sqrt(np.diag(np.linalg.inv(Xc.T @ Xc)))
    out = predict_se(Ks, var_y=2.0)
    np.testing.assert_allclose(out['se'], ref, rtol=1e-10)
    assert out['n_pairs'] == n * (n - 1) // 2 and out['names'] == ['grm1', 'grm2']
    np.testing.assert_allclose(predict_se([sp.csr_matrix(K) for K in Ks], var_y=2.0)['se'], ref, rtol=1e-10)
    keep = Ks[1][a, b] != 0
    tab = table_regressors(a[keep], b[keep], {'u': Ks[1][a[keep], b[keep]]})
    mixed = predict_se(dict(tab, d=Ks[0]), var_y=2.0)
    np.testing.assert_allclose(mixed['se'], ref[::-1], rtol=1e-10)
    np.testing.assert_allclose(predict_se(tab, n=n)['se'],
                               1 / np.sqrt(np.sum((Xc[:, 1]) ** 2)), rtol=1e-10)
    assert predict_se(Ks, var_y=[1.0, 2.0])['se'].shape == (2, 2)
    with pytest.raises(ValueError, match='give n'):
        predict_se(tab)


def test_predict_se_calibrated_with_weak_relatedness():
    """Unrelated people with a GRM: the prediction matches the SD of the fitted slope over
    phenotypes (and the sandwich)."""
    from falconer.he_pairs import predict_se
    rng = np.random.default_rng(14)
    n, m, T = 300, 1200, 60
    Z = rng.binomial(2, rng.uniform(0.1, 0.5, m), (n, m)).astype(float)
    Z = (Z - Z.mean(0)) / Z.std(0)
    G = Z @ Z.T / m
    Y = np.column_stack([Z @ rng.normal(0, np.sqrt(0.3 / m), m) + rng.normal(0, np.sqrt(0.7), n)
                         for _ in range(T)])
    out = he.fit_pairs([G], Y, n_blocks=20, se='sandwich', n_probes=30, dense=False)
    sd = np.std([r.estimates[0] for r in out], ddof=1)
    pred = predict_se([G], var_y=1.0)['se'][0]
    assert 0.7 < sd / pred < 1.4, sd / pred


def test_dense_validation():
    """The dense path refuses a matrix that is not symmetric or not finite, as the sparse one."""
    d = _dense_case(n=90)
    y = d['Y'][:, 0]
    bad = d['Ks'][0].copy()
    bad[3, 70] += 1.0
    with pytest.raises(ValueError, match='not symmetric'):
        he.fit_pairs({'a': bad}, y, dense=True)
    bad = d['Ks'][0].copy()
    bad[5, 5] = np.inf
    with pytest.raises(ValueError, match='finite'):
        he.fit_pairs({'a': bad}, y, dense=True)
    with pytest.raises(ValueError, match='must be'):
        he.fit_pairs({'a': d['Ks'][0][:50, :50]}, y, dense=True)


def test_given_blocks_count_only_distinct_labels():
    """Given integer blocks: B is the number of distinct labels (relabeled 0..B-1), whatever
    n_blocks is; empty blocks (n_blocks above the labels, gaps in the labels) never enter the
    jackknife.  Dense and sparse paths."""
    from falconer._he_core import resolve_blocks
    d = _dense_case(n=120)
    rng = np.random.default_rng(11)
    from falconer.he_pairs import region_blocks
    blk = region_blocks(rng.integers(0, 10, d['n']), groups=d['fam'])     # 10 given blocks
    assert len(np.unique(blk)) == 10
    regs = {k: v for k, v in d['regs'].items() if k != 'sib'}
    for dense in (False, True):
        out = []
        for nb in (None, 5, 10, 100, 250):
            out.append(he.fit_pairs(regs, d['Y'][:, 0], d['X'], blocks=blk, n_blocks=nb,
                                    groups=d['fam'], se='jackknife', dense=dense))
        for r in out:
            assert r.n_blocks == 10 and r.loo.shape[0] == 10
            np.testing.assert_allclose(r.var_se, out[0].var_se, rtol=1e-12)
            np.testing.assert_allclose(r.loo, out[0].loo, rtol=1e-12)
    # gaps in the labels: same result as the compact labels
    gap = (blk * 7 + 3)
    a = he.fit_pairs(regs, d['Y'][:, 0], d['X'], blocks=gap, exclude_within=d['fam'], se='jackknife')
    b = he.fit_pairs(regs, d['Y'][:, 0], d['X'], blocks=blk, exclude_within=d['fam'], se='jackknife')
    assert a.n_blocks == 10
    np.testing.assert_allclose(a.var_se, b.var_se, rtol=1e-12)
    # unit level
    bb, B, m = resolve_blocks(6, None, np.array([4, 4, 9, 9, 2, 2]), 100)
    assert bb.tolist() == [1, 1, 2, 2, 0, 0] and B == 3 and m == 'given'
    with pytest.raises(ValueError, match='two blocks'):
        resolve_blocks(4, None, np.array([5, 5, 5, 5]), 100)


def test_targets_are_the_moments_of_an_unfitted_covariance():
    """fit_pairs(targets=): tr(P A_a P S) of every test matrix against a covariance that is not
    fitted, with the fit's set, projection and blocks.  A target equal to a regressor (as a pair
    table, a dense matrix, or with a low-rank part) gives that regressor's column of M and of its
    per-block parts DM; a dense target is the same as its sparse form."""
    from falconer.he_pairs import fit_pairs
    rng = np.random.default_rng(0)
    n = 300
    i, x = np.triu_indices(n, 1)
    m = rng.random(i.size) < 0.05
    i, x = i[m], x[m]
    v1, v2 = rng.random(i.size), rng.random(i.size)
    y = rng.normal(size=n)
    X = rng.normal(size=(n, 2))
    fam = rng.integers(0, 120, n)
    foc = rng.random(n) < 0.5
    Da = np.zeros((n, n))
    Da[i, x] = Da[x, i] = v1
    np.fill_diagonal(Da, 2.0)
    U, V = rng.random((n, 2)), rng.random((n, 2))
    regs = {'a': (i, x, v1), 'b': (i, x, v2)}
    for kw, lr in ((dict(pairs=foc, exclude_within=fam), None), (dict(pairs=foc, groups=fam), (U, V))):
        r = fit_pairs(regs, y, X, diag={'a': 2.0, 'b': 0.0}, se='jackknife', n_blocks=20,
                      low_rank=None if lr is None else {'b': lr},
                      targets={'ta': (i, x, v1), 'tb': (i, x, v2), 'dense': Da},
                      target_diag={'ta': 2.0, 'tb': 0.0}, target_low_rank=None if lr is None else {'tb': lr}, **kw)
        assert r.target_names == ['ta', 'tb', 'dense'] and r.target_M.shape == (3, 3)
        assert r.target_DM.shape == (r.n_blocks, 3, 3) and r.DM.shape == (r.n_blocks, 3, 3)
        for j, k in ((0, 0), (1, 1), (2, 0)):
            np.testing.assert_allclose(r.target_M[:, j], r.M[:, k], rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(r.target_DM[:, :, j], r.DM[:, :, k], rtol=1e-10, atol=1e-10)
        r0 = fit_pairs(regs, y, X, diag={'a': 2.0, 'b': 0.0}, se='jackknife', n_blocks=20,
                       low_rank=None if lr is None else {'b': lr}, **kw)
        np.testing.assert_allclose(r.var, r0.var, rtol=1e-12)         # targets do not change the fit
    with pytest.raises(ValueError, match='sparse path'):
        fit_pairs(regs, y, dense=True, targets={'ta': (i, x, v1)})
