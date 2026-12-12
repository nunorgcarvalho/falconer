"""`unique_rows`: matches np.unique(axis=0) and lets exceptions raised mid-call surface as
they are (np.unique(axis=0) re-raises them as a structured-dtype TypeError)."""

import signal

import numpy as np
import pytest

from falconer.fam_impute.transmission._rows import unique_rows


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.uint64])
@pytest.mark.parametrize("shape", [(0, 3), (1, 4), (7, 1), (200, 5), (500, 12)])
def test_matches_np_unique(dtype, shape):
    rng = np.random.default_rng(shape[0] * 31 + shape[1])
    lo = 0 if np.dtype(dtype).kind == 'u' else -1
    a = rng.integers(lo, 3, size=shape).astype(dtype)
    a = np.asfortranarray(a)[:, ::-1]                     # non-contiguous input
    rows, first, inv = unique_rows(a, return_index=True)
    ur, uf, ui = np.unique(a, axis=0, return_index=True, return_inverse=True)
    assert rows.dtype == a.dtype
    np.testing.assert_array_equal(rows, ur)
    np.testing.assert_array_equal(first, uf)
    np.testing.assert_array_equal(inv, ui.ravel())
    assert inv.dtype == np.int64
    np.testing.assert_array_equal(rows[inv], a)


def test_zero_columns():
    a = np.zeros((5, 0), np.int8)
    rows, inv = unique_rows(a)
    assert rows.shape == (1, 0) and rows.dtype == np.int8
    np.testing.assert_array_equal(inv, np.zeros(5, np.int64))
    rows, inv = unique_rows(np.zeros((0, 0), np.int8))
    assert rows.shape == (0, 0) and inv.size == 0


def test_rejects_non_2d():
    with pytest.raises(ValueError):
        unique_rows(np.zeros(3, np.int8))


class _Alarm(Exception):
    pass


def _alarm_loop(fn, trials=150):
    """Raise _Alarm from a timer while `fn` runs in a loop; the exception types that came out."""
    def handler(signum, frame):
        raise _Alarm()
    old = signal.signal(signal.SIGALRM, handler)
    seen = set()
    try:
        for t in range(trials):
            signal.setitimer(signal.ITIMER_REAL, 1e-4 * (1 + t % 40))
            try:
                while True:
                    fn()
            except Exception as e:                  # noqa: BLE001 - recording the type is the test
                seen.add(type(e))
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
    finally:
        signal.signal(signal.SIGALRM, old)
    return seen


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
def test_alarm_exception_surfaces_unchanged():
    # regression: a soft-chain census timed out (SIGALRM) inside np.unique(oc, axis=0) in
    # _SoftRunner._sjump and died with "Cannot compare structured arrays ..." instead
    rng = np.random.default_rng(0)
    oc = rng.integers(-1, 4, size=(2000, 6)).astype(np.int8)
    assert _alarm_loop(lambda: unique_rows(oc)) == {_Alarm}


def test_no_unique_axis_in_transmission():
    # the transmission package runs under census timeouts: keep np.unique(axis=...) out of it
    import pathlib
    import re
    import falconer.fam_impute.transmission as T
    pat = re.compile(r"np\.unique\([^)]*axis\s*=")
    bad = [p.name for p in pathlib.Path(T.__file__).parent.glob("*.py")
           if p.name != "_rows.py" and pat.search(p.read_text())]
    assert bad == []
