"""Importing the streaming modules before falconer.he must work (no circular import)."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize('first', ['falconer.he_stream', 'falconer.rdr_stream', 'falconer.he'])
def test_import_order(first):
    code = (
        "import %s\n"
        "from falconer import he, he_stream\n"
        "assert he.fit_streaming is he_stream.fit_streaming\n"
        "assert he.HEStreamResult is he_stream.HEStreamResult\n"
        "from falconer.he import HEStreamResult, fit_streaming\n"
        "from falconer.he_stream import _expand, _project, _fit_ops\n"
    ) % first
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
