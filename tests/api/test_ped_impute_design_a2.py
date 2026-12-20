"""Tests for pedImpute Design A2 work-unit budget, bit-exact RSS trim, and fail-fast worker pools."""
import gc
import os
import sys
import weakref

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer.ped_impute import search as Se  # noqa: E402
import test_ped_impute_search as TS  # noqa: E402


def _harder_block():
    """5-person block with enough branching to exercise pruning, max_expand, and fallback."""
    return TS.case([0, 1, 1, 0, 0], [1945, 1953, 1986, 1994, 1973],
                   [(0, 2, TS.FS_NOSEG), (0, 3, TS.SECOND), (1, 2, TS.FS_NOSEG),
                    (1, 3, TS.FS_NOSEG), (2, 4, TS.SECOND)], n_extra=10)


def test_left_rss_trim_releases_pruned_partitions_and_preserves_fallback(monkeypatch):
    """Once _greedy_seed supplies a complete hypothesis, pruned states must not be pinned in
    a `left` list; when delta=inf disables _greedy_seed, the fallback completion still works."""
    res, L2, b = _harder_block()

    # Track weak references to every _State created during search_block and check how many
    # remain alive inside _assemble (with the old `left` list, every pruned state stayed live).
    created_refs = []
    alive_at_assemble = []
    orig_finish = Se._Search.finish
    orig_assemble = Se._assemble

    def _spy_finish(self, st):
        out = orig_finish(self, st)
        created_refs.append(weakref.ref(out))
        return out

    def _spy_assemble(M, completes, residual_lse, approximate, stats, delta):
        gc.collect()
        alive_at_assemble.append(sum(r() is not None for r in created_refs))
        return orig_assemble(M, completes, residual_lse, approximate, stats, delta)

    monkeypatch.setattr(Se._Search, 'finish', _spy_finish)
    monkeypatch.setattr(Se, '_assemble', _spy_assemble)
    br = Se.search_block(L2, res, b, max_expand=5, time_limit=300.0)
    assert br.approximate is True
    assert br.stats['expanded'] == 5
    assert br.stats['hit_max_expand'] is True
    assert len(created_refs) > br.stats['complete'] + 5
    # Only the complete hypotheses (plus at most `seed`) may remain live entering _assemble.
    assert alive_at_assemble[0] <= br.stats['complete'] + 1

    # Also verify exact search and delta=inf early-stop fallback (seed is None, completes empty).
    created_refs.clear()
    alive_at_assemble.clear()
    br_exact = Se.search_block(L2, res, b, max_expand=None, time_limit=300.0)
    assert br_exact.approximate is False
    assert br_exact.n_pedigrees >= 1
    assert alive_at_assemble[0] <= br_exact.stats['complete'] + 1

    br_fallback = Se.search_block(L2, res, b, delta=np.inf, max_expand=1, time_limit=300.0)
    assert br_fallback.approximate is True
    assert br_fallback.n_pedigrees == 1
    assert br_fallback.stats['hit_max_expand'] is True
