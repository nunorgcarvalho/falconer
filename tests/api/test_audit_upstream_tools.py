"""Regression tests for the D-0211 audit fixes in the upstream falconer tools (batch 2).

Each test reproduces one verified claim of notes/math_audit_20261218/verification_falconer_batch2.md
(thesisMgr) on a small toy, and fails on the code before the fix.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer._tools import import_tool  # noqa: E402


# --- #2 SLDP spectrum truncation --------------------------------------------------------------
def test_sldp_truncated_keeps_crossing_value():
    S = import_tool('fastldsc', 'sldp')
    assert S.truncated(np.array([.96, .04]), 95) == 1          # was 0: an empty SVD
    assert S.truncated(np.array([.5, .3, .16, .04]), 95) == 3  # was 2: only 80% kept
    assert S.truncated(np.array([.5, .5]), 100) == 2
    # cumulative share short of pct by rounding: keep everything
    assert S.truncated(np.array([1.0, 1e-17]), 100.0 + 1e-12) == 2
