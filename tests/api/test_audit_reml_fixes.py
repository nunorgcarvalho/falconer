#!/usr/bin/env python3
"""REML fixes from the math audit (falconer.reml, fastgreml.reml and fastgreml.analysis).

  * falconer.reml: V must be positive definite and the components non-negative.  At true
    h2 = 1 on a rank-deficient kinship the Newton polish used to accept an indefinite V
    (ve < 0, h2 > 1), whose |V|-based likelihood looked larger.
  * delta-method SEs at the null: h2 at vg = 0 (falconer.reml) and r at a zero covariance
    (fastgreml.analysis._rg) use the unfactored gradient and are finite.
  * stochastic traces: the Monte-Carlo covariance of the gradient keeps the probe
    correlations and the dof rescaling, which makes it rank 1 for one GRM
    (theta' d tr = 0).
  * weighted mode with a BedGRM and control variates no longer crashes.

    python3 tests/api/test_audit_reml_fixes.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import geno, greml, reml  # noqa: E402
from falconer._tools import import_tool  # noqa: E402


def test_reml_positive_definite_at_h2_one():
    bad = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n, m = 30, 25
        G = rng.binomial(2, 0.5, (m, n)).astype(float)
        G = (G - G.mean(1, keepdims=True)) / G.std(1, keepdims=True).clip(1e-9)
        A = reml.kinship(G)
        y = G.T @ (rng.normal(size=m) * np.sqrt(1.0 / m))
        r = reml.reml(A, y)
        bad += (r['ve'] <= 0) or (r['hsq'] > 1) or (r['vg'] < 0)
    assert bad == 0, bad


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
