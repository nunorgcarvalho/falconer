#!/usr/bin/env python3
"""The fam_impute benchmark runner (fam_impute/bench/vs_popstatgensim.py, task BEN-1).

Checks:
  * the PLINK 2-bit decoder and the missing-call injector: decoded dosages equal the packed
    ones, and injected cells (only those) decode as missing;
  * the pooled statistics from per-proband sums equal a direct computation;
  * the pedigree-error injectors: a parent-offspring pair recorded as sibs, sibs recorded as
    parent and child, and a spurious cousin link change exactly the intended records and
    report the probands whose recorded family changed;
  * an end-to-end run on a tiny popstatgensim population (skipped without popstatgensim on
    the path, PYTHONPATH=<popstatgensim>/src): uaf_pop's r^2 is about 1/2, equal-weight lin_FS
    has the slope 2/3 predicted for one genotyped sib, glaive's reported tau2 matches its
    realized error, and the pedigree given through pedImpute's hand-over
    (FamilyStructure.from_pedigree) reproduces the pedigree-graph results.
Simulated data only.

    python3 tests/api/test_fam_impute_bench.py        (or: pytest tests/api)
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'fam_impute_bench', os.path.join(ROOT, 'fam_impute', 'bench', 'vs_popstatgensim.py'))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def pack(G):
    """(m, ceil(n/4)) PLINK SNP-major bytes of (n, m) dosages of A1 (NaN = missing)."""
    n, m = G.shape
    code = np.where(np.isnan(G), 1, np.where(G == 2, 0, np.where(G == 1, 2, 3))).astype(np.uint8)
    out = np.zeros((m, (n + 3) // 4), dtype=np.uint8)
    for i in range(n):
        out[:, i // 4] |= code[i] << (2 * (i % 4))
    return out


def test_unpack_and_set_missing():
    rng = np.random.default_rng(1)
    G = rng.integers(0, 3, (13, 9)).astype(np.float32)
    G[rng.random(G.shape) < 0.1] = np.nan
    P = pack(G)
    np.testing.assert_array_equal(bench.unpack(P, 13), G)
    rows, cols = np.array([12, 0, 5]), np.array([8, 2])
    np.testing.assert_array_equal(bench.unpack(P, 13, rows, cols), G[np.ix_(rows, cols)])
    mask = rng.random(G.shape) < 0.3
    Q = bench.set_missing(P, 13, mask)
    D = bench.unpack(Q, 13)
    assert np.all(np.isnan(D[mask]))
    np.testing.assert_array_equal(D[~mask], G[~mask])
    np.testing.assert_array_equal(bench.unpack(P, 13), G)       # the input is untouched


def test_pooled_statistics():
    rng = np.random.default_rng(2)
    U = rng.standard_normal((6, 50))
    T = 0.7 * U + 0.3 * rng.standard_normal((6, 50))
    acc = {'n': np.full(6, 50.0), 'su': U.sum(1), 'st': T.sum(1), 'suu': (U * U).sum(1),
           'stt': (T * T).sum(1), 'sut': (U * T).sum(1), 'see': ((U - T) ** 2).sum(1)}
    idx = np.array([0, 2, 3, 5])
    st = bench._pooled(acc, idx)
    u, t = U[idx].ravel(), T[idx].ravel()
    assert np.isclose(st['r2'], np.corrcoef(u, t)[0, 1] ** 2)
    assert np.isclose(st['slope'], np.cov(u, t, bias=True)[0, 1] / np.var(u))
    assert np.isclose(st['mse'], np.mean((u - t) ** 2))
    assert np.isclose(st['bias'], np.mean(u - t))


def _pedigree():
    """Grandparents 0-3; their children 4 (F, of 0x1), 5 (M, of 2x3), 6 (M, of 0x1), 7 (F, of
    2x3); couples 4x5 -> kids 8, 9 and 7x6 -> kid 10.  Genotyped: 4, 8, 9, 10."""
    mo = np.array([-1, -1, -1, -1, 0, 2, 0, 2, 4, 4, 7])
    fa = np.array([-1, -1, -1, -1, 1, 3, 1, 3, 5, 5, 6])
    sex = np.array([0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0], dtype=np.int8)
    row = np.array([-1, -1, -1, -1, 0, -1, -1, -1, 1, 2, 3])
    return dict(mother=mo, father=fa, sex=sex, row=row, generation=np.array([0] * 4 + [1] * 4 + [2] * 3))


def test_pedigree_errors():
    a = _pedigree()
    ped, aff = bench.perturb_pedigree(a, None, 1.0, 0)
    np.testing.assert_array_equal(ped['mother'], a['mother'])
    assert aff.size == 0
    # 8 and 9 have the genotyped mother 4, whose parents are known: both become 4's sibs
    ped, aff = bench.perturb_pedigree(a, 'po_fs', 1.0, 0)
    assert ped['mother'][8] == 0 and ped['father'][8] == 1 and ped['mother'][9] == 0
    np.testing.assert_array_equal(aff, [1, 2])
    # sibs 8 (M) and 9: 9 recorded as 8's child
    ped, aff = bench.perturb_pedigree(a, 'fs_po', 1.0, 0)
    assert ped['father'][9] == 8 and ped['mother'][9] == 4
    np.testing.assert_array_equal(aff, [2])
    # fathers 5 and 6, mothers 4 and 7: a father recorded as a mother's full sib
    ped, aff = bench.perturb_pedigree(a, 'cousin', 1.0, 3)
    changed = np.flatnonzero((ped['mother'] != a['mother']) | (ped['father'] != a['father']))
    assert changed.size >= 1 and set(changed) <= {5, 6}
    assert aff.size >= 1 and set(aff) <= {1, 2, 3}


def test_tiny_run_end_to_end():
    try:
        bench._psgs()
    except ImportError:
        print('     (popstatgensim not on the path: skipped)')
        return
    bench.SIZES['unit'] = dict(n_gen=400, m=300, n_chrom=2, n_causal=60, rdr_n=500, n_nodes_test=20)
    sim = bench.simulate('rm', 'unit', 3)
    meth = ['uaf_pop', 'lin_FS[blup]', 'lin_FS[equal]', 'glaive']
    rows = bench.run_variant(sim, 'rm', 'base', 'unit', 3, 1, meth, lambda *a: None)
    v = {(r['method'], r['cls'], r['metric']): r['value'] for r in rows}
    assert 0.4 < v[('uaf_pop', 'all', 'r2')] < 0.6
    assert abs(v[('uaf_pop', 'all', 'slope')] - 1) < 0.1
    assert abs(v[('lin_FS[equal]', 'sib1', 'slope')] - 2 / 3) < 0.12
    assert abs(v[('lin_FS[blup]', 'sib1', 'slope')] - 1) < 0.12
    assert 0.8 < v[('glaive', 'all', 'tau2_ratio')] < 1.25
    assert v[('lin_FS[blup]', 'trio', 'r2')] > 0.999
    rows5 = bench.run_variant(sim, 'rm', 'ped_true', 'unit', 3, 1, ['glaive', 'lin_FS[blup]'],
                              lambda *a: None)
    v5 = {(r['method'], r['cls'], r['metric']): r['value'] for r in rows5}
    for m in ('glaive', 'lin_FS[blup]'):
        assert np.isclose(v5[(m, 'all', 'r2')], v[(m, 'all', 'r2')], rtol=1e-6)
        assert np.isclose(v5[(m, 'all', 'mse')], v[(m, 'all', 'mse')], rtol=1e-6)


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
