"""Tests for pedImpute Design A2 work-unit budget, bit-exact RSS trim, and fail-fast worker pools."""
import concurrent.futures as cf
import gc
import os
import signal
import sys
import time
import weakref

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer.ped_impute import dense as Dn, outputs as O, search as Se  # noqa: E402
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


def _sigkill_dense_job(job):
    """Top-level worker helper that simulates an abrupt kernel OOM SIGKILL on job 1 while
    job 0 stays busy, verifying the parent never hangs."""
    _, idx = job
    if idx == 0:
        time.sleep(30.0)
        return idx, 'slow'
    if idx == 1:
        time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGKILL)
    return idx, 'ok'


def _sigkill_assemble_span(span):
    lo, hi = span
    if lo == 0:
        time.sleep(30.0)
        return lo
    if lo == 1:
        time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGKILL)
    return lo


def test_dense_run_all_fails_fast_on_worker_sigkill(monkeypatch):
    """When a forked worker dies via SIGKILL (e.g. OOM killer), dense._run_all must raise
    BrokenProcessPool immediately rather than hanging on Pool.map_async.get()."""
    monkeypatch.setattr(Dn, '_run', _sigkill_dense_job)

    # Single-tier path (n_jobs <= head_n + procs)
    jobs_small = [('block', i) for i in range(4)]
    t0 = time.perf_counter()
    with pytest.raises(cf.process.BrokenProcessPool):
        Dn._run_all(jobs_small, procs=2)
    assert time.perf_counter() - t0 < 5.0

    # Two-tier path (n_jobs > head_n + procs): head single-futures + batched tail chunks
    jobs_large = [('block', i) for i in range(30)]
    t0 = time.perf_counter()
    with pytest.raises(cf.process.BrokenProcessPool):
        Dn._run_all(jobs_large, procs=2)
    assert time.perf_counter() - t0 < 5.0


def test_outputs_assemble_pool_fails_fast_on_worker_sigkill(monkeypatch):
    """Parallel outputs.assemble must also raise BrokenProcessPool immediately on worker SIGKILL."""
    monkeypatch.setattr(O, '_assemble_chunk', _sigkill_assemble_span)
    spans = [(i, i + 1) for i in range(4)]
    t0 = time.perf_counter()
    with pytest.raises(cf.process.BrokenProcessPool):
        O._assemble_chunks_parallel(spans, procs=2)
    assert time.perf_counter() - t0 < 5.0


def test_max_work_sets_approximate_and_stop_reason():
    """Hitting max_work must flag approximate=True and stop_reason='max_work' even when
    expanded << max_expand and wall time << time_limit."""
    res, L2, b = _harder_block()
    br_exact = Se.search_block(L2, res, b, max_expand=5000, max_work=None, time_limit=300.0)
    assert br_exact.approximate is False
    assert br_exact.stats['stop_reason'] == 'exact'
    assert br_exact.stats['hit_max_work'] is False
    assert br_exact.stats['work'] == br_exact.stats['generated'] + br_exact.stats['n_age_misses']
    assert br_exact.stats['work'] > 20

    cap = max(5, br_exact.stats['work'] // 3)
    br_mw = Se.search_block(L2, res, b, max_expand=5000, max_work=cap, time_limit=300.0)
    assert br_mw.approximate is True
    assert br_mw.stats['hit_max_work'] is True
    assert br_mw.stats['hit_max_expand'] is False
    assert br_mw.stats['hit_time_limit'] is False
    assert br_mw.stats['stop_reason'] == 'max_work'
    assert br_mw.stats['expanded'] < 5000
    assert br_mw.stats['seconds'] < 30.0
    assert br_mw.stats['work'] == br_mw.stats['generated'] + br_mw.stats['n_age_misses']
    assert br_mw.stats['work'] >= cap

    br_me = Se.search_block(L2, res, b, max_expand=5, max_work=None, time_limit=300.0)
    assert br_me.approximate is True
    assert br_me.stats['hit_max_expand'] is True
    assert br_me.stats['hit_max_work'] is False
    assert br_me.stats['stop_reason'] == 'max_expand'


def test_max_work_procs_determinism_and_forwarding():
    """procs=1 vs procs=2/4 must be bit-identical when max_work bounds search, and
    multiway.infer_pedigrees must forward max_work / window_max_work to dense."""
    from falconer.ped_impute import multiway as MW, pairs as Pa, skeleton as Sk

    sex = [0, 1, 1, 0, 0,  0, 1, 1, 0, 0,  1, 0, 1,  1, 0, 0, 1]
    by = [1945, 1953, 1986, 1994, 1973,
          1946, 1952, 1985, 1993, 1974,
          1960, 1958, 1957,
          1990, 1962, TS.NAN, TS.NAN]
    pairs = [
        (0, 2, TS.FS_NOSEG), (0, 3, TS.SECOND), (1, 2, TS.FS_NOSEG), (1, 3, TS.FS_NOSEG),
        (2, 4, TS.SECOND),
        (5, 7, TS.FS_NOSEG), (5, 8, TS.SECOND), (6, 7, TS.FS_NOSEG), (6, 8, TS.FS_NOSEG),
        (7, 9, TS.SECOND),
        (10, 11, '1C'), (10, 12, '1C'),
        (11, 12, {'ibd1': 0.4, 'ibd2': 0.0016, 'n_seg_merged': 36}),
        (13, 14, TS.PAR), (13, 15, TS.SECOND), (14, 15, TS.FS_NOSEG), (13, 16, TS.SECOND),
    ]
    inp = TS.make_input(sex, by, pairs, n_extra=20)
    res = Pa.infer_pairs(inp, learn=False)
    L2 = Sk.build(res, inp.individuals)

    dkw_base = {'block_time_limit': 300.0, 'window_time_limit': 300.0, 'window_max_work': 10}
    L3_1 = MW.infer_pedigrees(L2, res, None, max_expand=5000, max_work=40,
                              dense_kw={**dkw_base, 'procs': 1})
    assert L3_1.params['dense']['block_max_work'] == 40
    assert L3_1.params['dense']['window_max_work'] == 10
    r_1 = O.assemble(res, L2, L3_1, individuals=inp.individuals)

    n_hit_mw = sum(1 for br in L3_1.blocks.values() if br.stats['hit_max_work'])
    n_exact = sum(1 for br in L3_1.blocks.values() if not br.approximate)
    assert n_hit_mw >= 2 and n_exact >= 1
    assert L3_1.summary()['hit_max_work'] == n_hit_mw
    assert all(br.stats['stop_reason'] == 'max_work'
               for br in L3_1.blocks.values() if br.stats['hit_max_work'])

    for procs in (2, 4):
        L3_p = MW.infer_pedigrees(L2, res, None, max_expand=5000, max_work=40,
                                  dense_kw={**dkw_base, 'procs': procs})
        r_p = O.assemble(res, L2, L3_p, individuals=inp.individuals)
        assert np.array_equal(L3_1.post, L3_p.post)
        assert np.array_equal(L3_1.blended_post(), L3_p.blended_post())
        assert np.array_equal(L3_1.searched, L3_p.searched)
        assert np.array_equal(L3_1.method, L3_p.method)
        assert set(L3_1.blocks) == set(L3_p.blocks)
        for bid in L3_1.blocks:
            b1, bp = L3_1.blocks[bid], L3_p.blocks[bid]
            assert b1.approximate == bp.approximate
            assert b1.residual == bp.residual
            for k in ('expanded', 'applied', 'generated', 'n_age_misses', 'work',
                      'deduplicated', 'complete', 'kept', 'pruned_beam',
                      'hit_max_expand', 'hit_max_work', 'hit_time_limit', 'stop_reason'):
                assert b1.stats[k] == bp.stats[k]
            assert len(b1.hypotheses) == len(bp.hypotheses)
            for h1, hp in zip(b1.hypotheses, bp.hypotheses):
                assert h1.log_score == hp.log_score
                assert h1.p == hp.p
                assert h1.types == hp.types
                assert h1.partition.canonical_key() == hp.partition.canonical_key()
        for tname in ('pairs', 'pedigree_weights', 'blocks', 'components'):
            t1, tp = getattr(r_1, tname), getattr(r_p, tname)
            for col in t1:
                a1, ap = np.asarray(t1[col]), np.asarray(tp[col])
                assert np.array_equal(a1, ap, equal_nan=(a1.dtype.kind == 'f'))


