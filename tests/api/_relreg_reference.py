#!/usr/bin/env python3
"""Shared helpers for the equivalence tests of falconer.relreg and falconer.sibreg.

The reference for those modules is the PI's unpublished replication package (modules
sibibd_lib, zipmech_lib, chain_lib, sibrule_lib).  It is not part of this repository.  The
tests check against it in two layers (see data/README_relreg_reference.md):

  * golden values: the package's outputs on seeded inputs that the tests generate themselves,
    stored as numbers (no code) in data/relreg_golden.npz.  These tests always run;
  * live comparison: when the environment variable FALCONER_SIBREG_REF names a directory
    holding the package, the same inputs go through the package itself, and the result is
    compared both with falconer and with the stored golden values.  Without it those tests
    are skipped.

Each test module defines CASES = {case: (ours, ref)}: `ours()` returns falconer's outputs as
{key: array} and `ref(pkg)` the package's outputs on the same inputs, with the same keys
(pkg has attributes B, Z, C, R for sibibd_lib, zipmech_lib, chain_lib, sibrule_lib).

Regenerate the golden file (only when the reference or the seeded inputs change):

    FALCONER_SIBREG_REF=/path/to/ukb_replication_package python3 tests/api/_relreg_reference.py
"""
import importlib
import os
import sys
import types

import numpy as np

ENV = 'FALCONER_SIBREG_REF'
CLUSTER_COPY = '/n/scratch/users/n/nur479/ukb_data/sibreg/reference/ukb_replication_package'
HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, 'data', 'relreg_golden.npz')
SEP = '__'
RTOL, ATOL = 1e-10, 1e-13
EQUIV = {}                      # case -> [max abs diff, max rel diff], filled as tests run

_MODULES = (('B', 'sibibd_lib'), ('Z', 'zipmech_lib'), ('C', 'chain_lib'), ('R', 'sibrule_lib'))
_PKG = {}
_GOLD = {}


def reference_path():
    """The directory named by FALCONER_SIBREG_REF if it holds the package, else None."""
    path = os.environ.get(ENV, '')
    if path and all(os.path.isfile(os.path.join(path, mod + '.py')) for _, mod in _MODULES):
        return path
    return None


def reference():
    """The reference package's modules (attributes B, Z, C, R), or skip the calling test."""
    if 'pkg' in _PKG:
        return _PKG['pkg']
    path = reference_path()
    if path is None:
        import pytest
        why = 'unset' if not os.environ.get(ENV) else 'set to %r, which does not hold the package' % os.environ[ENV]
        pytest.skip('reference package not available (%s is %s); set it to a copy of the PI\'s replication '
                    'package, on this cluster %s, to run the live comparison' % (ENV, why, CLUSTER_COPY))
    if path not in sys.path:
        sys.path.insert(0, path)
    pkg = types.SimpleNamespace(**{short: importlib.import_module(mod) for short, mod in _MODULES})
    _PKG['pkg'] = pkg
    return pkg


def golden():
    """The stored golden values as {case: {key: array}}."""
    if not _GOLD:
        if not os.path.isfile(GOLDEN):
            raise AssertionError('missing %s: regenerate it with %s set (python3 %s)' % (GOLDEN, ENV, __file__))
        with np.load(GOLDEN, allow_pickle=False) as z:
            for full in z.files:
                case, key = full.split(SEP, 1)
                _GOLD.setdefault(case, {})[key] = z[full]
    return _GOLD


def _is_exact(x):
    return x.dtype.kind in 'USb'


def same(case, a, b, rtol=RTOL, atol=ATOL, record=True):
    """Assert a (falconer) == b (reference) to tolerance, NaN where NaN; text and booleans exactly."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (case, a.shape, b.shape)
    if _is_exact(a) or _is_exact(b):
        assert np.array_equal(a.astype(str), b.astype(str)), (case, a, b)
        return
    a, b = a.astype(float), b.astype(float)
    assert np.array_equal(np.isnan(a), np.isnan(b)), (case, 'NaN pattern differs', a, b)
    fin = np.isfinite(b)
    assert np.array_equal(a[~fin], b[~fin], equal_nan=True), (case, 'infinite values differ')
    d = np.abs(a[fin] - b[fin])
    if record:
        rel = d / np.maximum(np.abs(b[fin]), 1e-300)
        e = EQUIV.setdefault(case, [0.0, 0.0])
        if d.size:
            e[0], e[1] = max(e[0], float(d.max())), max(e[1], float(np.where(d > 0, rel, 0).max()))
    assert np.allclose(a[fin], b[fin], rtol=rtol, atol=atol), (case, a, b, d.max() if d.size else 0)


def same_outputs(case, ours, ref, record=True):
    """Compare two {key: array} outputs of one case key by key."""
    assert sorted(ours) == sorted(ref), (case, sorted(set(ours) ^ set(ref)))
    for key in sorted(ours):
        same(case, ours[key], ref[key], record=record)


def as_arrays(out):
    """{key: value} -> {key: ndarray} with text as unicode (never object, so no pickling)."""
    res = {}
    for key, v in out.items():
        assert SEP not in key, key
        x = np.asarray(v)
        if x.dtype.kind == 'O':
            x = x.astype(str) if all(isinstance(e, str) for e in x.ravel()) else x.astype(float)
        res[key] = x
    return res


def make_tests(namespace, cases):
    """Add test_golden__<case> and test_live__<case> to a test module's namespace."""
    for case, (ours, ref) in cases.items():
        def golden_test(case=case, ours=ours):
            stored = golden()
            assert case in stored, 'no golden values for %s: regenerate %s' % (case, GOLDEN)
            same_outputs(case, as_arrays(ours()), stored[case], record=False)

        def live_test(case=case, ours=ours, ref=ref):
            pkg = reference()
            fresh = as_arrays(ref(pkg))
            same_outputs(case, as_arrays(ours()), fresh)
            stored = golden()
            assert case in stored, 'no golden values for %s: regenerate %s' % (case, GOLDEN)
            same_outputs(case, stored[case], fresh, record=False)  # the stored file is current

        golden_test.__name__ = 'test_golden__' + case
        golden_test.__doc__ = 'falconer reproduces the stored reference outputs of %s.' % case
        live_test.__name__ = 'test_live__' + case
        live_test.__doc__ = 'falconer and the stored golden values match the reference package live (%s).' % case
        namespace[golden_test.__name__] = golden_test
        namespace[live_test.__name__] = live_test


def regenerate(path=None):
    """Write data/relreg_golden.npz from the reference package's outputs on the tests' inputs."""
    if path:
        os.environ[ENV] = path
    if reference_path() is None:
        raise SystemExit('set %s to a copy of the reference package (on this cluster: %s)' % (ENV, CLUSTER_COPY))
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    pkg = reference()
    out = {}
    for modname in ('test_relreg_api', 'test_sibreg_api'):
        mod = importlib.import_module(modname)
        for case, (_, ref) in mod.CASES.items():
            assert case not in {k.split(SEP, 1)[0] for k in out}, 'duplicate case ' + case
            for key, x in as_arrays(ref(pkg)).items():
                out[case + SEP + key] = x
    np.savez_compressed(GOLDEN, **out)
    print('wrote %s: %d arrays, %d cases' % (GOLDEN, len(out), len({k.split(SEP, 1)[0] for k in out})))


def equivalence_table():
    """The max abs and rel differences against the reference package, after the live tests ran."""
    lines = ['%-34s %12s %12s' % ('reference function', 'max abs', 'max rel')]
    for k, (a, r) in sorted(EQUIV.items()):
        lines.append('%-34s %12.3g %12.3g' % (k, a, r))
    return '\n'.join(lines)


def run_as_script(namespace):
    """Run a test module's tests without pytest; skipped tests are reported, not failed."""
    import time
    try:
        import pytest
        skip_exc = pytest.skip.Exception
    except ImportError:                                  # pragma: no cover
        skip_exc = ()
    tests = [(k, v) for k, v in list(namespace.items()) if k.startswith('test_') and callable(v)]
    n_skip = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print('%-50s ok  (%.1f s)' % (name, time.time() - t0))
        except skip_exc as e:
            n_skip += 1
            print('%-50s skipped: %s' % (name, e))
    print('\n%d passed, %d skipped, of %d\n' % (len(tests) - n_skip, n_skip, len(tests)))
    if EQUIV:
        print(equivalence_table())


if __name__ == '__main__':
    regenerate(sys.argv[1] if len(sys.argv) > 1 else None)
