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

The round-2 package (modules relreg_lib and ukbext_lib, the extension to two traits, several
kinds of relative pair, strata and moderators) is the reference of test_relreg_cross_api.py in
the same way, with its own variable FALCONER_SIBREG_REF_ROUND2 and golden file
data/relreg_round2_golden.npz; there pkg has attributes RR (relreg_lib) and U (ukbext_lib).
Both packages ship a module named sibibd_lib; the two copies are identical, so whichever is
imported first serves both.

Regenerate a golden file (only when the reference or the seeded inputs change):

    FALCONER_SIBREG_REF=/path/to/ukb_replication_package python3 tests/api/_relreg_reference.py
    FALCONER_SIBREG_REF_ROUND2=/path/to/ukb_extension_package python3 tests/api/_relreg_reference.py --round 2
"""
import importlib
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEP = '__'
RTOL, ATOL = 1e-10, 1e-13
EQUIV = {}                      # case -> [max abs diff, max rel diff], filled as tests run

# one entry per reference package: environment variable, our copy on the cluster, modules
# (attribute, module name), golden file, test modules whose CASES it covers
ROUNDS = {
    1: dict(env='FALCONER_SIBREG_REF',
            copy='/n/scratch/users/n/nur479/ukb_data/sibreg/reference/ukb_replication_package',
            modules=(('B', 'sibibd_lib'), ('Z', 'zipmech_lib'), ('C', 'chain_lib'), ('R', 'sibrule_lib')),
            golden=os.path.join(HERE, 'data', 'relreg_golden.npz'),
            tests=('test_relreg_api', 'test_sibreg_api'), what="the PI's replication package"),
    2: dict(env='FALCONER_SIBREG_REF_ROUND2',
            copy='/n/groups/price/nuno/h2est/data/input/sibreg_packages/round2/ukb_extension_package',
            modules=(('RR', 'relreg_lib'), ('U', 'ukbext_lib')),
            golden=os.path.join(HERE, 'data', 'relreg_round2_golden.npz'),
            tests=('test_relreg_cross_api', 'test_he_cross_api'), what="the PI's round-2 extension package"),
}
ENV, CLUSTER_COPY, GOLDEN = ROUNDS[1]['env'], ROUNDS[1]['copy'], ROUNDS[1]['golden']
_PKG = {}
_GOLD = {}


def reference_path(round=1):
    """The directory named by the round's variable if it holds the package, else None."""
    cfg = ROUNDS[round]
    path = os.environ.get(cfg['env'], '')
    if path and all(os.path.isfile(os.path.join(path, mod + '.py')) for _, mod in cfg['modules']):
        return path
    return None


def reference(round=1):
    """The reference package's modules (round 1: attributes B, Z, C, R; round 2: RR, U), or
    skip the calling test.  No bytecode is written into the package's directory."""
    if round in _PKG:
        return _PKG[round]
    cfg = ROUNDS[round]
    path = reference_path(round)
    if path is None:
        import pytest
        env = cfg['env']
        why = 'unset' if not os.environ.get(env) else 'set to %r, which does not hold the package' % os.environ[env]
        pytest.skip('reference package not available (%s is %s); set it to a copy of %s, on this cluster %s, '
                    'to run the live comparison' % (env, why, cfg['what'], cfg['copy']))
    if path not in sys.path:
        sys.path.insert(0, path)
    before = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        pkg = types.SimpleNamespace(**{short: importlib.import_module(mod) for short, mod in cfg['modules']})
    finally:
        sys.dont_write_bytecode = before
    _PKG[round] = pkg
    return pkg


def golden(round=1):
    """The stored golden values of a round as {case: {key: array}}."""
    if round not in _GOLD:
        cfg = ROUNDS[round]
        if not os.path.isfile(cfg['golden']):
            raise AssertionError('missing %s: regenerate it with %s set (python3 %s%s)'
                                 % (cfg['golden'], cfg['env'], __file__, '' if round == 1 else ' --round %d' % round))
        gold = {}
        with np.load(cfg['golden'], allow_pickle=False) as z:
            for full in z.files:
                case, key = full.split(SEP, 1)
                gold.setdefault(case, {})[key] = z[full]
        _GOLD[round] = gold
    return _GOLD[round]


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


def same_outputs(case, ours, ref, record=True, tol=(RTOL, ATOL)):
    """Compare two {key: array} outputs of one case key by key."""
    assert sorted(ours) == sorted(ref), (case, sorted(set(ours) ^ set(ref)))
    for key in sorted(ours):
        same(case, ours[key], ref[key], rtol=tol[0], atol=tol[1], record=record)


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


def make_tests(namespace, cases, round=1, tolerances=None):
    """Add test_golden__<case> and test_live__<case> to a test module's namespace.
    tolerances: {case: (rtol, atol)} for cases computed in single precision."""
    gold_file = ROUNDS[round]['golden']
    tolerances = tolerances or {}
    for case, (ours, ref) in cases.items():
        tol = tolerances.get(case, (RTOL, ATOL))

        def golden_test(case=case, ours=ours, tol=tol):
            stored = golden(round)
            assert case in stored, 'no golden values for %s: regenerate %s' % (case, gold_file)
            same_outputs(case, as_arrays(ours()), stored[case], record=False, tol=tol)

        def live_test(case=case, ours=ours, ref=ref, tol=tol):
            pkg = reference(round)
            fresh = as_arrays(ref(pkg))
            same_outputs(case, as_arrays(ours()), fresh, tol=tol)
            stored = golden(round)
            assert case in stored, 'no golden values for %s: regenerate %s' % (case, gold_file)
            same_outputs(case, stored[case], fresh, record=False, tol=tol)  # the stored file is current

        golden_test.__name__ = 'test_golden__' + case
        golden_test.__doc__ = 'falconer reproduces the stored reference outputs of %s.' % case
        live_test.__name__ = 'test_live__' + case
        live_test.__doc__ = 'falconer and the stored golden values match the reference package live (%s).' % case
        namespace[golden_test.__name__] = golden_test
        namespace[live_test.__name__] = live_test


def regenerate(path=None, round=1):
    """Write the round's golden file from the reference package's outputs on the tests' inputs."""
    cfg = ROUNDS[round]
    if path:
        os.environ[cfg['env']] = path
    if reference_path(round) is None:
        raise SystemExit('set %s to a copy of the reference package (on this cluster: %s)' % (cfg['env'], cfg['copy']))
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    pkg = reference(round)
    out = {}
    for modname in cfg['tests']:
        mod = importlib.import_module(modname)
        for case, (_, ref) in mod.CASES.items():
            assert case not in {k.split(SEP, 1)[0] for k in out}, 'duplicate case ' + case
            for key, x in as_arrays(ref(pkg)).items():
                out[case + SEP + key] = x
    np.savez_compressed(cfg['golden'], **out)
    print('wrote %s: %d arrays, %d cases' % (cfg['golden'], len(out), len({k.split(SEP, 1)[0] for k in out})))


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
    args = sys.argv[1:]
    rnd = 1
    if '--round' in args:
        i = args.index('--round')
        rnd = int(args[i + 1])
        del args[i:i + 2]
    regenerate(args[0] if args else None, rnd)
