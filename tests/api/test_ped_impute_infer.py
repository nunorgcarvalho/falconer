#!/usr/bin/env python3
"""Tests for the top-level `falconer.ped_impute.infer()` entry point and pandas TSV I/O in
`falconer.ped_impute.schema`.

    python3 tests/api/test_ped_impute_infer.py        (or: pytest tests/api)
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import falconer.ped_impute as PI  # noqa: E402
from falconer.ped_impute import mates as Mt, multiway as MW, outputs as O  # noqa: E402
from falconer.ped_impute import pairs as Pa, schema as S, segments as Seg  # noqa: E402
from falconer.ped_impute import skeleton as Sk  # noqa: E402

import test_ped_impute_search as TP  # noqa: E402


def _assert_results_equal(a, b):
    assert isinstance(a, PI.PedImputeResult) and isinstance(b, PI.PedImputeResult)
    for k in a.pairs:
        va, vb = a.pairs[k], b.pairs[k]
        if np.issubdtype(va.dtype, np.floating):
            np.testing.assert_allclose(va, vb, atol=1e-12, equal_nan=True)
        else:
            assert np.array_equal(va, vb), k
    for k in a.skeleton:
        va, vb = a.skeleton[k], b.skeleton[k]
        if np.issubdtype(va.dtype, np.floating):
            np.testing.assert_allclose(va, vb, atol=1e-12, equal_nan=True)
        else:
            assert np.array_equal(va, vb), k
    np.testing.assert_allclose(a.pedigree_weights['p'], b.pedigree_weights['p'], atol=1e-12)
    assert np.array_equal(a.pedigree_weights['block'], b.pedigree_weights['block'])
    assert set(a.moments) == set(b.moments)
    for tname in a.moments:
        ta, tb = a.moments[tname], b.moments[tname]
        assert set(ta) == set(tb), tname
        for k in ta:
            va, vb = ta[k], tb[k]
            if np.issubdtype(va.dtype, np.floating):
                np.testing.assert_allclose(va, vb, atol=1e-12, equal_nan=True)
            else:
                assert np.array_equal(va, vb), (tname, k)


def test_infer_matches_manual_pipeline_basic():
    """`ped_impute.infer()` matches manual Layer 1 -> Layer 2 -> Layer 3 -> assemble exactly."""
    inp = TP.make_input(
        [1, 0, 1, 0], [1990, 1992, 1965, 1975],
        [(0, 1, TP.FS), (0, 2, TP.SECOND), (1, 2, TP.SECOND), (2, 3, 'u1v2a2')],
        n_extra=30)

    got = PI.infer(inp, learn=False)

    res = Pa.infer_pairs(inp, learn=False)
    L2 = Sk.build(res, inp.individuals)
    L3 = MW.infer_pedigrees(L2, res, None, driver='dense')
    ref = O.assemble(res, L2, L3, individuals=inp.individuals)

    _assert_results_equal(got, ref)
    # Also accepts a plain dict of PedInput fields and stratified calibration option
    got_dict = PI.infer(
        {'individuals': inp.individuals, 'pair_summary': inp.pair_summary,
         'profiles': inp.profiles, 'universe': inp.universe},
        learn=False, stratified=True, driver='plain')
    assert got_dict.params['calibration_mode'] == 'stratified'
    assert got_dict.validate() is got_dict


def test_infer_with_segments_and_mates():
    """`ped_impute.infer()` automatically wires `Multiway` (from `inp.segments`) and
    `MateEvidence` (from `inp.mates`), matching manual invocation."""
    inp0 = TP.make_input(
        [1, 0, 1], [1990, 1940, 1942],
        [(0, 1, TP.SECOND), (0, 2, TP.SECOND)], n_extra=30)
    iids = inp0.individuals['iid']
    seg = {
        'id1': np.array([iids[0]] * 6 + [iids[0]] * 6, dtype=str),
        'hap1': np.array([0] * 6 + [1] * 6, dtype=np.int64),
        'id2': np.array([iids[1]] * 6 + [iids[2]] * 6, dtype=str),
        'hap2': np.array([0] * 12, dtype=np.int64),
        'chrom': np.array([str(c) for c in range(1, 7)] * 2, dtype=str),
        'start_bp': np.zeros(12, dtype=np.int64),
        'end_bp': np.full(12, 40_000_000, dtype=np.int64),
        'start_cm': np.zeros(12, dtype=np.float64),
        'end_cm': np.full(12, 40.0, dtype=np.float64),
        'ibd_type': np.ones(12, dtype=np.int64),
        'p_ibd': np.ones(12, dtype=np.float64),
    }
    mates_tab = {
        'id1': np.array([iids[1]], dtype=str),
        'id2': np.array([iids[2]], dtype=str),
        'p_mate': np.array([0.95], dtype=np.float64),
    }
    inp = S.PedInput(
        individuals=inp0.individuals, pair_summary=inp0.pair_summary,
        profiles=inp0.profiles, universe=inp0.universe,
        segments=seg, mates=mates_tab).validate()

    got = PI.infer(inp, learn=False, layer3_kw={'switch_per_cm': 0.0})

    res = Pa.infer_pairs(inp, learn=False)
    L2 = Sk.build(res, inp.individuals)
    mw = MW.Multiway(Seg.SegmentIndex(inp.segments), inp.individuals['iid'],
                     min_cm=res.data.profile.min_cm)
    me = Mt.MateEvidence.from_input(inp)
    L3 = MW.infer_pedigrees(L2, res, mw, mates=me, driver='dense', switch_per_cm=0.0)
    ref = O.assemble(res, L2, L3, individuals=inp.individuals, mates=me)

    _assert_results_equal(got, ref)
    assert got.mate_pairs is not None and len(got.mate_pairs['id1']) >= 1

    # mates=False disables mate tables even when inp.mates is present
    no_mates = PI.infer(inp, learn=False, mates=False, layer3_kw={'switch_per_cm': 0.0})
    assert no_mates.mate_pairs is None


def test_schema_pandas_tsv_roundtrip(tmp_path):
    """Pandas-backed `write_table` / `read_table` preserves dtypes, NA sentinels, string IDs
    named 'NA', empty tables, gzip compression, and rejects embedded tabs/newlines."""
    ind = {
        'iid': np.array(['NA', 'p1', 'p2'], dtype=str),
        'sex': np.array(['female', 'male', 'unknown'], dtype=str),
        'birth_year': np.array([1970.5, np.nan, 1995.0], dtype=np.float64),
        'genotyped': np.array([True, False, True], dtype=np.bool_),
    }
    for ext in ('.tsv', '.tsv.gz'):
        path = tmp_path / ('individuals' + ext)
        S.write_table('individuals', ind, path)
        back = S.read_table('individuals', path)
        assert back['iid'].tolist() == ['NA', 'p1', 'p2']
        assert back['sex'].tolist() == ['female', 'male', 'unknown']
        np.testing.assert_allclose(back['birth_year'], ind['birth_year'], equal_nan=True)
        assert back['genotyped'].dtype == np.bool_
        assert back['genotyped'].tolist() == [True, False, True]

    # segments: unphased row keeps hap1=-1, phased row writes ibd_type=-1 as NA and reads -1
    seg = {
        'id1': np.array(['a', 'a'], dtype=str),
        'hap1': np.array([-1, 0], dtype=np.int64),
        'id2': np.array(['b', 'c'], dtype=str),
        'hap2': np.array([-1, 1], dtype=np.int64),
        'chrom': np.array(['1', '2'], dtype=str),
        'start_bp': np.array([100, 200], dtype=np.int64),
        'end_bp': np.array([500, 900], dtype=np.int64),
        'ibd_type': np.array([1, -1], dtype=np.int64),
        'p_ibd': np.array([1.0, 0.9], dtype=np.float64),
    }
    sp = tmp_path / 'segments.tsv'
    S.write_table('segments', seg, sp)
    txt = sp.read_text()
    assert '\tNA\t0.9' in txt
    sback = S.read_table('segments', sp)
    assert sback['hap1'].tolist() == [-1, 0]
    assert sback['ibd_type'].tolist() == [1, -1]

    # empty table round-trip
    ep = tmp_path / 'empty.tsv'
    S.write_table('individuals', S.empty_table('individuals'), ep)
    eback = S.read_table('individuals', ep)
    assert len(eback['iid']) == 0 and eback['sex'].dtype.kind == 'U'

    # embedded tab or newline rejected
    bad = {'iid': np.array(['a\tb'], dtype=str), 'sex': np.array(['male'], dtype=str)}
    with pytest.raises(S.SchemaError):
        S.write_table('individuals', bad, tmp_path / 'bad.tsv')


def test_core_import_has_no_matplotlib():
    """Importing `falconer.ped_impute` must not pull in Matplotlib."""
    env = dict(os.environ, PYTHONPATH=ROOT)
    out = subprocess.check_output(
        [sys.executable, '-c',
         'import sys, falconer.ped_impute; '
         'assert "matplotlib" not in sys.modules, "matplotlib imported!"; '
         'print("ok")'],
        env=env, text=True)
    assert out.strip() == 'ok'


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
