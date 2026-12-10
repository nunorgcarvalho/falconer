"""pytest configuration for tests/api.

Stage B's transmission tests (test_transmission_*.py) run twice: once with the C kernel
(`transmission._kernel`, skipped when it cannot be built here) and once on the pure-Python
reference path, so both paths pass the same tests.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _transmission_module(metafunc):
    """A stage B test module run on both paths (test_transmission_kernel compares the paths
    itself)."""
    name = metafunc.module.__name__.rsplit('.', 1)[-1]
    return name.startswith('test_transmission_') and name != 'test_transmission_kernel'


def pytest_generate_tests(metafunc):
    if 'tm_path' in metafunc.fixturenames and _transmission_module(metafunc):
        metafunc.parametrize('tm_path', ['c', 'py'], indirect=True)


@pytest.fixture(autouse=True)
def tm_path(request):
    """The transmission path of a test: 'c' (the kernel), 'py' (the reference), or None
    (tests outside stage B: no change)."""
    path = getattr(request, 'param', None)
    if path is None:
        yield None
        return
    from falconer.fam_impute.transmission import _kernel
    if path == 'c' and not _kernel.available():
        pytest.skip('the transmission C kernel is not available here')
    with _kernel.use_kernel(path == 'c'):
        yield path
