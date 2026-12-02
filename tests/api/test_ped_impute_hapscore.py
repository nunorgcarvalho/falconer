#!/usr/bin/env python3
"""falconer.ped_impute phased haplotype scores (segments.hap_scores, multiway HapLibrary and the
`hap` term, the psgs segment adapter; task C3): the score on hand-made pairs, the loader of a
raw popstatgensim export, the library's densities, and the term on small blocks (a half-sibling
pair against a grandparent pair).  The check on simulated cohorts is
`ped_impute/sim/check_multiway.py` (variant `hap`) and `check_hapscore.py`.

    python3 tests/api/test_ped_impute_hapscore.py        (or: pytest tests/api)
"""
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.ped_impute import multiway as MW, search as Se, segments as G  # noqa: E402
from falconer.ped_impute import schema as S  # noqa: E402
from falconer.ped_impute.adapters import psgs as Ap  # noqa: E402

try:
    from test_ped_impute_multiway import make_case, SECOND, HS, GP, AV  # noqa: E402
except ImportError:                                           # pytest, rootdir import
    from tests.api.test_ped_impute_multiway import make_case, SECOND, HS, GP, AV  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'c4')
NAN = np.nan


def _pair(rows):
    """PairSegments of x = 'a' from rows (chrom, start, end, hap_x, hap_y)."""
    tab = {'id1': np.array(['a'] * len(rows)), 'id2': np.array(['b'] * len(rows)),
           'chrom': np.array([str(r[0]) for r in rows]), 'start_cm': np.array([r[1] for r in rows], float),
           'end_cm': np.array([r[2] for r in rows], float),
           'hap1': np.array([r[3] for r in rows]), 'hap2': np.array([r[4] for r in rows])}
    return G.SegmentIndex(tab).pair('a', 'b')


# ---- the score -----------------------------------------------------------------------------

def test_scores_of_sided_and_mosaic_pairs():
    # x's sharing on one haplotype per chromosome (the index flips between chromosomes, which
    # a phaser's arbitrary indices do): score 1; y's sharing alternates within chromosomes
    rows = [(1, 0.0, 40.0, 0, 0), (1, 40.0, 80.0, 0, 1), (2, 0.0, 30.0, 1, 0),
            (2, 30.0, 90.0, 1, 1)]
    hs = G.hap_scores(_pair(rows))
    assert hs.h_x == 1.0
    assert math.isclose(hs.cm, 170.0)
    assert math.isclose(hs.h_y, (40 + 60) / 170.0)
    # reversing the pair swaps the scores
    tab = {'id1': np.array(['a'] * 4), 'id2': np.array(['b'] * 4), 'chrom': np.array(['1', '1', '2', '2']),
           'start_cm': np.array([0.0, 40, 0, 30]), 'end_cm': np.array([40.0, 80, 30, 90]),
           'hap1': np.array([r[3] for r in rows]), 'hap2': np.array([r[4] for r in rows])}
    r = G.SegmentIndex(tab).pair('b', 'a')
    assert math.isclose(G.hap_scores(r).h_x, hs.h_y) and G.hap_scores(r).h_y == 1.0


def test_switch_errors_and_ibd2_and_unphased():
    # a switch error halves a chromosome's sharing across the two indices
    sw = G.hap_scores(_pair([(1, 0.0, 60.0, 0, 0), (1, 60.0, 100.0, 1, 0)]))
    assert math.isclose(sw.h_x, 0.6) and sw.h_y == 1.0
    # IBD2 (overlap on different haplotypes of both) is masked
    two = G.hap_scores(_pair([(1, 0.0, 50.0, 0, 0), (1, 20.0, 50.0, 1, 1), (1, 60.0, 90.0, 0, 0)]))
    assert math.isclose(two.cm, 50.0)                      # (50 - 30 of IBD2) + 30
    assert two.h_x == 1.0
    un = G.hap_scores(_pair([(1, 0.0, 10.0, -1, -1)]))
    assert np.isnan(un.h_x) and np.isnan(G.hap_scores(_pair([])).h_y)


# ---- the psgs adapter -----------------------------------------------------------------------

def test_psgs_export_is_shifted_to_zero_one():
    raw = os.path.join(DATA, 'exact.segments.tsv')
    got = Ap.read_segments(raw)
    with open(raw) as f:
        rows = [ln.split('\t') for ln in f.read().split('\n')[1:] if ln]
    h1 = np.array([int(r[1]) for r in rows])
    assert got['hap1'].min() == 0 and got['hap1'].max() == 1
    assert (got['hap1'] == h1 - 1).all()
    assert (got['ibd_type'] == -1).all()                  # NA on a phased row is accepted
    # the schema accepts the table and the index is phased
    S.validate_table('segments', got)
    assert G.SegmentIndex(got).phased
    # a table that is already 0/1 or holds other values is refused
    try:
        Ap.shift_haplotypes({'hap1': np.array([0, 1]), 'hap2': np.array([1, 2])})
    except S.SchemaError:
        pass
    else:
        raise AssertionError('0 is not a psgs haplotype')
    # a state-level export (NA haplotypes) stays unphased
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'state.tsv')
        with open(p, 'w') as f:
            f.write('id1\thap1\tid2\thap2\tchrom\tstart_bp\tend_bp\tstart_cm\tend_cm\tibd_type\tp_ibd\n')
            f.write('a\tNA\tb\tNA\t1\t0\t1000000\t0.0\t1.0\t1\t1\n')
        t = Ap.read_segments(p)
        assert t['hap1'].tolist() == [-1] and t['ibd_type'].tolist() == [1]
        assert not G.SegmentIndex(t).phased


# ---- the library and the term ----------------------------------------------------------------

def test_library_term_prefers_the_type_the_scores_say():
    lib = MW.HapLibrary.load(3.0)
    rho = 0.0
    # both scores near 1: half-siblings; younger near 1 and older low: grandparent or aunt,
    # oriented; both low: neither
    assert lib.term(HS, 1.0, 1.0, rho) > 0.5 and lib.term(GP, 1.0, 1.0, rho) < -2
    assert lib.term(GP, 1.0, 0.82, rho) > 0.5 and lib.term(HS, 1.0, 0.82, rho) < -2
    # orientation: the same scores read from the grandparent's side prefer the reversed code
    assert lib.term('u0v2a1', 0.82, 1.0, rho) > 0.5 and lib.term(GP, 0.82, 1.0, rho) < -2
    # the mixture reference: a term never exceeds log of the number of types of the degree
    assert lib.term(HS, 1.0, 1.0, rho) <= math.log(len(lib.by_degree[2])) + 1e-9
    assert lib.term('u2v2a4', 0.9, 0.9, rho) == 0.0       # not in the library
    # with switch errors at the highest rate the scores lose their power
    hi = lib.rho[-1]
    assert abs(lib.term(HS, 1.0, 1.0, hi)) < abs(lib.term(HS, 1.0, 1.0, rho))
    # the density is interpolated between the grid's rates
    mid = 0.5 * (lib.rho[1] + lib.rho[2])
    a, b = lib.logpdf(HS, 0.97, 0.97, lib.rho[1]), lib.logpdf(HS, 0.97, 0.97, lib.rho[2])
    assert min(a, b) - 1e-9 <= lib.logpdf(HS, 0.97, 0.97, mid) <= max(a, b) + 1e-9


def _hs_or_gp_case(hy):
    """Person 0 and a second-degree relative 1 sharing 10 chromosomes: 0's sharing on one
    haplotype throughout; 1's on one haplotype (hy = 'one': half-sibling) or moving between two haplotypes along
    the chromosomes (82/18) (hy = 'mix': 1 is an older relative, as a grandparent)."""
    seg = []
    for c in range(1, 11):
        if hy == 'one':
            seg.append((0, 1, 0, 0, c, 0.0, 100.0))
        else:
            seg.append((0, 1, 0, 0, c, 0.0, 82.0))
            seg.append((0, 1, 0, 1, c, 82.0, 100.0))
    return make_case([1, 0], [1990, NAN], [(0, 1, SECOND)], seg)


def test_term_separates_half_sibling_from_grandparent():
    out = {}
    for hy in ('one', 'mix'):
        res, L2, b, mw = _hs_or_gp_case(hy)
        assert mw.hap_library is not None
        wide = Se.search_block(L2, res, b, delta=MW.DEFAULT_SEARCH_DELTA)
        base = MW.rescore_block(L2, res, wide, None)
        w = {'side': 0.0, 'overlap': 0.0, 'sibship': 0.0}
        got = MW.rescore_block(L2, res, wide, mw.block(L2, b), weights=w)
        assert all('hap' in h.multiway for h in got.hypotheses)
        r = int(np.flatnonzero(((res.data.row1 == 0) & (res.data.row2 == 1)))[0])
        k_hs, k_gp = res.codes.index(HS), res.codes.index('u2v0a1')
        out[hy] = (base.pair_post[r][k_hs], got.pair_post[r][k_hs], got.pair_post[r][k_gp])
        # the degree is the pairs' business
        from falconer.ped_impute import types as T
        d2 = [q for q, c in enumerate(res.codes) if T.get_type(c).degree == 2]
        assert abs(base.pair_post[r][d2].sum() - got.pair_post[r][d2].sum()) < 1e-3
    assert out['one'][1] > max(0.9, out['one'][0])           # both scores 1: half-sibling
    assert out['mix'][1] < 0.05 and out['mix'][2] > out['mix'][0] - 0.05   # 0 younger: grandparent


def test_unphased_segments_add_nothing():
    res, L2, b, mw = _hs_or_gp_case('one')
    idx = G.SegmentIndex({k: (np.full(v.shape, -1) if k.startswith('hap') else v)
                          for k, v in {'id1': np.array(['p00'] * 10), 'id2': np.array(['p01'] * 10),
                                       'hap1': np.zeros(10, int), 'hap2': np.zeros(10, int),
                                       'chrom': np.arange(1, 11).astype(str),
                                       'start_cm': np.zeros(10), 'end_cm': np.full(10, 100.0),
                                       'ibd_type': np.ones(10, int)}.items()})
    m2 = MW.Multiway(idx, mw.iids, MW.MultiwayParams(), min_cm=3.0)
    assert m2.hap_library is None
    wide = Se.search_block(L2, res, b, delta=MW.DEFAULT_SEARCH_DELTA)
    got = MW.rescore_block(L2, res, wide, m2.block(L2, b))
    assert all(h.multiway['hap'] == 0.0 for h in got.hypotheses)


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
