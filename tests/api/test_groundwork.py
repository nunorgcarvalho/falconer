#!/usr/bin/env python3
"""Shared pieces of the in-memory API: falconer.threads.blas_threads, falconer.results,
falconer.geno.Bed.from_dosage / from_packed.

    python3 tests/api/test_groundwork.py        (or: pytest tests/api)
"""
import json
import math
import os
import sys
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.geno import Bed  # noqa: E402
from falconer.results import Estimate, Result, estimate_name  # noqa: E402
from falconer.threads import blas_threads  # noqa: E402


def _blas_limits():
    from threadpoolctl import threadpool_info
    return sorted((d['internal_api'], d['filepath'], d['num_threads'])
                  for d in threadpool_info() if d['user_api'] == 'blas')


def test_blas_threads_restores():
    try:
        import threadpoolctl  # noqa: F401
    except ImportError:
        with blas_threads(1) as ctl:                # no-op without threadpoolctl
            assert ctl is None
        return
    np.ones((4, 4)) @ np.ones((4, 4))               # make sure the BLAS is loaded
    from threadpoolctl import threadpool_limits
    with threadpool_limits(2, user_api='blas'):     # a known starting point other than 1
        before = _blas_limits()
        assert before and all(t == 2 for _, _, t in before)
        with blas_threads(1):
            assert all(t == 1 for _, _, t in _blas_limits())
        assert _blas_limits() == before
        try:
            with blas_threads(1):
                raise KeyError('inside')
        except KeyError:
            pass
        assert _blas_limits() == before             # restored on an exception too
        with blas_threads(None) as ctl:             # None: unchanged
            assert ctl is None and _blas_limits() == before


def test_bed_from_dosage_roundtrip():
    rng = np.random.default_rng(3)
    for n in (1, 4, 7, 50, 101):                    # every padding of the last byte
        m = 13
        G = rng.integers(0, 3, (n, m)).astype(np.int8)
        miss = rng.random((n, m)) < 0.1
        Gi = G.copy()
        Gi[miss] = -1
        bed = Bed.from_dosage(Gi)
        assert bed.packed.shape == (m, (n + 3) // 4) and bed.packed.dtype == np.uint8
        assert bed.n == n and bed.m == m and len(bed.bim) == m and len(bed.fam) == n
        D = bed.dosage(np.arange(m), impute=False)
        assert np.array_equal(np.isnan(D), miss)
        assert np.array_equal(D[~miss], G[~miss].astype(float))
        Gf = G.astype(float)
        Gf[miss] = np.nan                           # float input with NaN = the same packing
        assert np.array_equal(Bed.from_dosage(Gf).packed, bed.packed)
        again = Bed.from_packed(bed.packed, n)      # from_packed takes the layout as it is
        assert again.packed is bed.packed
        # standardized() (C kernel or NumPy) sees the same genotypes as a direct computation
        ok = (~miss).sum(0) > 1
        cols = np.nonzero(ok & (np.nanstd(np.where(miss, np.nan, G), axis=0) > 0))[0]
        if len(cols) and n > 2:
            Xs = bed.standardized(cols)
            g = np.where(miss, np.nan, G.astype(float))[:, cols]
            mu = np.nanmean(g, axis=0)
            g = np.where(np.isnan(g), mu, g)
            ref = (g - g.mean(0)) / g.std(0, ddof=1)
            assert np.allclose(Xs, ref.T, atol=1e-10)


def test_bed_matches_plink_file(tmp_path=None):
    """from_dosage packs exactly as a .bed file written by hand from PLINK's specification."""
    import tempfile
    d = tempfile.mkdtemp() if tmp_path is None else str(tmp_path)
    rng = np.random.default_rng(5)
    n, m = 9, 4
    G = rng.integers(0, 3, (n, m))
    code = {2: 0b00, 1: 0b10, 0: 0b11}
    body = bytearray()
    for j in range(m):
        for b in range(0, n, 4):
            byte = 0
            for k in range(4):
                if b + k < n:
                    byte |= code[int(G[b + k, j])] << (2 * k)
            body.append(byte)
    pfx = os.path.join(d, 'x')
    with open(pfx + '.bed', 'wb') as o:
        o.write(bytes([0x6c, 0x1b, 1]) + bytes(body))
    with open(pfx + '.bim', 'w') as o:
        o.write(''.join('1 s%d 0 %d A C\n' % (j, j + 1) for j in range(m)))
    with open(pfx + '.fam', 'w') as o:
        o.write(''.join('f%d i%d 0 0 0 -9\n' % (i, i) for i in range(n)))
    disk = Bed(pfx)
    mem = Bed.from_dosage(G, bim=disk.bim, fam=disk.fam)
    assert np.array_equal(disk.packed, mem.packed)


def test_bed_rejects_bad_input():
    for bad in (np.full((3, 2), 3), np.full((3, 2), -2), np.full((3, 2), 0.5)):
        try:
            Bed.from_dosage(bad)
        except ValueError:
            continue
        raise AssertionError('accepted %r' % bad)
    try:
        Bed.from_packed(np.zeros((2, 3), np.uint8), n=5)
    except ValueError:
        pass
    else:
        raise AssertionError('accepted a packed matrix of the wrong width')


@dataclass
class _Toy(Result):
    h2: float
    h2_se: float
    var: np.ndarray
    big: np.ndarray = None
    sub: Result = None
    _dict_exclude = ('big',)

    def _params(self):
        yield 'h2', None, (), self.h2, self.h2_se
        for i, v in enumerate(self.var, 1):
            yield 'var', 'grm %d' % i, (), v, None
        yield 'rg', 'snp', ('edu', 'income'), 0.5, 0.1
        yield 'var_e', None, 'edu', 1.0, None


def test_result_views():
    r = _Toy(np.float64(0.25), 'NA', np.array([1.0, np.nan]), big=np.zeros(5),
             sub=_Toy(0.1, 0.01, np.array([2.0])),
             messages=['line'], timing={'fit': 0.5}, diagnostics={'solver': 'direct', 'n': np.int64(3),
                                                                  'obj': object()})
    t = r.table()
    assert t[0][:3] == ('h2', 0.25, t[0].se) and math.isnan(t[0].se)
    assert t[0] == Estimate('h2', 0.25, t[0].se, 'h2', None, ())
    assert [e.name for e in t] == ['h2', 'var[grm 1]', 'var[grm 2]', 'rg[snp](edu,income)', 'var_e(edu)']
    assert math.isnan(t[2].estimate)
    assert all(isinstance(e.estimate, float) and isinstance(e.se, float) for e in t)
    assert t[1].param == 'var' and t[1].label == 'grm 1' and t[1].traits == ()
    assert t[3].traits == ('edu', 'income') and t[4].traits == ('edu',)
    d = r.to_dict()
    assert 'big' not in d and 'diagnostics.obj' not in d
    assert d['h2'] == 0.25 and d['var'][0] == 1.0 and math.isnan(d['var'][1])
    assert d['timing.fit'] == 0.5 and d['diagnostics.solver'] == 'direct' and d['diagnostics.n'] == 3
    assert d['sub.h2'] == 0.1 and d['sub.var'] == [2.0] and d['messages'] == ['line']
    assert d['estimate.var[grm 1]'] == 1.0 and math.isnan(d['se.var[grm 1]'])
    assert d['estimate.rg[snp](edu,income)'] == 0.5 and d['se.rg[snp](edu,income)'] == 0.1
    assert d['sub.estimate.h2'] == 0.1 and d['sub.se.h2'] == 0.01
    assert not any(isinstance(v, dict) for v in d.values())
    json.loads(json.dumps(d))                       # JSON-safe (NaN allowed)


def test_estimate_names():
    assert estimate_name('h2') == 'h2'
    assert estimate_name('h2_liab') == 'h2_liab'
    assert estimate_name('var', 'snp') == 'var[snp]'
    assert estimate_name('h2', 'coding') == 'h2[coding]'
    assert estimate_name('rg', 'snp', ('edu', 'income')) == 'rg[snp](edu,income)'
    assert estimate_name('var_e', None, 'edu') == 'var_e(edu)'
    # any string is a legal label, and a label never collides with a reserved name
    assert estimate_name('h2', 'liab') == 'h2[liab]' != estimate_name('h2_liab')
    assert estimate_name('var', 'e') == 'var[e]' != estimate_name('var_e')
    assert estimate_name('h2', '') == 'h2[]' != estimate_name('h2')


def test_result_get():
    r = _Toy(0.25, 0.05, np.array([1.0, 2.0]))
    assert r.get('h2') == r.table()[0]
    assert r.get('var', 'grm 2').estimate == 2.0
    assert r.get('rg', 'snp', ('edu', 'income')).se == 0.1
    assert r.get('var_e', traits='edu').estimate == 1.0         # one trait may be given as a string
    for bad in (('var',), ('var', 'grm 3'), ('rg', 'snp', ('income', 'edu')), ('var_e',), ('h2', 'h2')):
        try:
            r.get(*bad)
        except KeyError:
            pass
        else:
            raise AssertionError('found %r' % (bad,))

if __name__ == '__main__':
    n_ok = 0
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        fn()
        print('%-40s ok' % name)
        n_ok += 1
    print('\n%d / %d passed' % (n_ok, len(tests)))
