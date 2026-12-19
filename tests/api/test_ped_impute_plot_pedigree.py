#!/usr/bin/env python3
"""falconer.ped_impute.plot_pedigree (task B5): the layout, the link and latent marginals, and
the figures on the fixed small cases of design section 9.  Simulated data only.

    python3 tests/api/test_ped_impute_plot_pedigree.py        (or: pytest tests/api)
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import test_ped_impute_search as TP  # noqa: E402
from falconer.ped_impute import outputs as O, search as Se  # noqa: E402
from falconer.ped_impute import skeleton as Sk  # noqa: E402
from falconer.ped_impute.eval import plot_pedigree as PP  # noqa: E402
from falconer.ped_impute.eval.plots import _plt  # noqa: E402

NAN = np.nan
CASES = {
    'trio': ([1, 0, 1], [NAN] * 3, [(0, 1, TP.PAR), (0, 2, TP.PAR)]),
    'aunt': ([1, 0, 0], [1990, 1962, NAN], [(0, 1, TP.PAR), (0, 2, TP.SECOND), (1, 2, TP.FS_NOSEG)]),
    'implied': ([1, 0, 0], [1990, 1962, NAN], [(0, 1, TP.PAR), (0, 2, TP.SECOND)]),
    'opposite': ([1, 0, 1], [1990, NAN, NAN], [(0, 1, TP.SECOND), (0, 2, TP.SECOND)]),
    'four': ([1, 0, 1, 0], [1990, 1992, 1965, 1975],
             [(0, 1, TP.FS), (0, 2, TP.SECOND), (1, 2, TP.SECOND), (2, 3, 'u1v2a2')]),
}


def _result(name):
    sex, year, pairs = CASES[name]
    inp = TP.make_input(sex, year, pairs)
    res = TP.Pa.infer_pairs(inp, learn=False)
    L2 = Sk.build(res, inp.individuals)
    b = int(L2.block_of[0])
    L3 = Se.infer_pedigrees(L2, res, blocks=[b])
    r = O.assemble(res, L2, L3, individuals=inp.individuals)
    years = dict(zip(inp.individuals['iid'], inp.individuals['birth_year']))
    return r, b, years


def test_layout_invariants():
    """Parents sit above their children, the two parents of a nuclear family on one
    generation, and nobody overlaps within a generation."""
    for name in CASES:
        r, b, _ = _result(name)
        peds, w = PP._block_tables(r, b)
        for rows in peds.values():
            pos = PP.pedigree_layout(rows)
            assert set(rows['iid'].tolist()) <= set(pos)
            for c, f, m in zip(rows['iid'].tolist(), rows['father'].tolist(),
                               rows['mother'].tolist()):
                for p in (f, m):
                    if p:
                        assert pos[p][1] > pos[c][1], (name, c, p)
                if f and m:
                    assert pos[f][1] == pos[m][1]
            by = {}
            for i, (x, y) in pos.items():
                by.setdefault(y, []).append(x)
            for xs in by.values():
                xs = np.sort(xs)
                assert (np.diff(xs) >= 1.0 - 1e-9).all(), name


def test_marginals_match_the_result():
    for name in ('implied', 'opposite', 'four'):
        r, b, _ = _result(name)
        peds, w = PP._block_tables(r, b)
        assert abs(sum(w.values()) - 1) < 1e-9
        lp = PP.latent_probabilities(r, b)
        got = {i: p for bb, i, p in zip(r.latent['block'].tolist(), r.latent['iid'].tolist(),
                                        r.latent['p'].tolist()) if bb == b}
        assert set(lp) == set(got)
        assert all(abs(lp[i] - got[i]) < 1e-9 for i in got)
        lm = PP.link_marginals(r, b)
        assert all(0 < p <= 1 for p in lm.values())
        # every pedigree's links are listed, and a link in all of them has probability 1
        common = set.intersection(*[PP._links(rows) for rows in peds.values()])
        assert all(abs(lm[e] - 1) < 1e-9 for e in common)
        # the marginal of a link is the weight of the pedigrees having it
        e = next(iter(lm))
        assert abs(lm[e] - sum(w[k] for k, rows in peds.items() if e in PP._links(rows))) < 1e-9


def test_figures_on_small_cases():
    plt = _plt()
    with tempfile.TemporaryDirectory() as d:
        for name in CASES:
            r, b, years = _result(name)
            fig = PP.fig_block(r, b, years=years)
            assert len(fig.axes) >= 2
            fig.savefig(os.path.join(d, name + '.png'))
            plt.close(fig)
            assert os.path.getsize(os.path.join(d, name + '.png')) > 5000
        # targets off, no years, no alternatives
        fig = PP.fig_block(r, b, top=0, targets=False)
        plt.close(fig)
        paths = PP.save_block_figures(r, d, [b], years=years)
        assert len(paths) == 1 and os.path.exists(paths[0])


def test_targets_count_relatives():
    r, b, _ = _result('aunt')
    peds, w = PP._block_tables(r, b)
    rows = next(iter(peds.values()))
    t = PP._targets(r, rows)
    assert t, 'a latent parent of a sampled person is a target'
    for (m, f), (txt, lat) in t.items():
        a, o = map(int, txt.split('+'))
        assert a >= 1 and o >= 0 and all(p in (m, f) for p in lat)


def test_pick_blocks():
    r, b, _ = _result('four')
    assert PP.pick_blocks(r, n=3, seed=1, min_sampled=3) == [b]
    assert PP.pick_blocks(r, n=3, seed=1, min_sampled=99) == []


if __name__ == '__main__':
    for k, f in sorted(globals().items()):
        if k.startswith('test_') and callable(f):
            f()
            print('ok', k)
