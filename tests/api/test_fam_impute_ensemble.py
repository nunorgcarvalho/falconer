#!/usr/bin/env python3
"""falconer.fam_impute._ensemble.mixture_plan on small hand-built ensembles.

    python3 tests/api/test_fam_impute_ensemble.py        (or: pytest tests/api)

  * tau2_self is the proband's own: with both parents genotyped and the proband the child
    with the higher row (the couple's representative child is then not a requested row),
    the plan is exact (theta_perp = 1) instead of an IndexError;
  * a parent enters exactly only if the same genotyped person is that parent in every member.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.fam_impute._ensemble import FamilyEnsemble, _row_moments, mixture_plan  # noqa: E402
from falconer.fam_impute._family import FamilyGraph  # noqa: E402


def test_tau2_self_is_the_probands_own():
    # node 0 the proband (row 3), 1 mother (row 0), 2 father (row 1), 3 its full sib (row 2)
    mo, fa = np.array([1, -1, -1, 1]), np.array([2, -1, -1, 2])
    row, sex = np.array([3, 0, 1, 2]), np.array([1, 0, 1, 0], np.int8)
    g = FamilyGraph.from_pedigree(mo, fa, row, sex, n_rows=4)
    pl = mixture_plan(FamilyEnsemble([(g, 1.0)]), np.array([3]))
    assert np.allclose(pl.theta_perp, 1.0) and np.allclose(pl.tau2, 0.0)
    # Var(T) - Cov(T, own genotype)^2 / Var(own genotype) = 1/2 - (1/2)^2 = 1/4 (no inbreeding)
    _, _, _, ts = _row_moments(g, np.array([3]), np.array([0, 1, 3]))
    assert np.allclose(ts, 0.25)


def test_exact_parent_needs_the_same_row_in_every_member():
    mo, fa = np.array([-1, -1, 0]), np.array([-1, -1, 1])
    sex = np.array([0, 1, 1], np.int8)
    g0 = FamilyGraph.from_pedigree(mo, fa, np.array([0, -1, 2]), sex, n_rows=3)
    g1 = FamilyGraph.from_pedigree(mo, fa, np.array([1, -1, 2]), sex, n_rows=3)
    pl = mixture_plan(FamilyEnsemble([(g0, 0.5), (g1, 0.5)]), np.array([2]))
    assert pl.status.tolist() == [[1, 1]], pl.status
    same = mixture_plan(FamilyEnsemble([(g0, 0.5), (g0, 0.5)]), np.array([2]))
    assert same.status.tolist() == [[0, 1]], same.status


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
