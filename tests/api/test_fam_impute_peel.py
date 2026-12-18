#!/usr/bin/env python3
"""falconer.fam_impute `_peel`: the exact relatives' prior of `snipar_rel` (`prior='mendelian'`;
hybrid design section 2.5; task HB-5).

Checks:
  * the prior equals brute-force enumeration of the whole pedigree on small pedigrees (an aunt
    and a cousin, grandparents with a genotyped father, a first-cousin couple, an inbred mother
    with a grandchild through a latent child, an MZ pair), with missing calls; couples batched
    together give the same tables as one at a time; Mendelian-inconsistent relatives give
    Hardy-Weinberg, counted;
  * `snipar_rel:prior=mendelian` equals `snipar:backup=true` without relatives (values, per-parent
    values, pcov), and with relatives on three-generation clans removes at least the Gaussian
    prior's share of snipar's error, with calibrated pcov; couples wider than `max_width` get the
    Gaussian prior exactly; block size and a genotyped grandchild change nothing;
  * moment tables and ensembles are refused.
Simulated data only.

    python3 tests/api/test_fam_impute_peel.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import test_fam_impute_snipar as ts  # noqa: E402
import test_fam_impute_snipar_rel as tl  # noqa: E402
from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import _peel as P  # noqa: E402
from falconer.fam_impute._messages import hwe  # noqa: E402

needs_fork = ts.needs_fork
raises = ts.raises


# ---- brute force ---------------------------------------------------------------------------------

def brute(fam, couple, evidence, g, p):
    """(b, 3, 3) law of the couple's parents given the calls g[node] (b,) (NaN missing) of the
    `evidence` nodes, by enumerating every genotype of every node of the couple's pedigree
    component except the couple's genotyped children and their descendants."""
    cp = fam.couples()
    M, F = int(cp.mother[couple]), int(cp.father[couple])
    kids = cp.children_of(couple)
    excl = set(kids[fam.genotyped[kids]].tolist())
    grew = True
    while grew:
        grew = False
        for v in range(fam.n_nodes):
            if v not in excl and (fam.mother[v] in excl or fam.father[v] in excl):
                excl.add(v)
                grew = True
    comp = fam.components().label
    nodes = [v for v in range(fam.n_nodes) if v not in excl and comp[v] == comp[M]]
    pos = {v: i for i, v in enumerate(nodes)}
    H, T1, T3 = hwe(p), P.one_parent(p), P.mendel()
    cfg = np.indices((3,) * len(nodes)).reshape(len(nodes), -1)        # (n, 3^n) genotypes
    w = np.ones((cfg.shape[1], p.size))
    for v in nodes:
        x, m, f = cfg[pos[v]], fam.mother[v], fam.father[v]
        if m >= 0 and f >= 0:
            w *= T3[cfg[pos[m]], cfg[pos[f]], x][:, None]
        elif m >= 0 or f >= 0:
            w *= T1[:, cfg[pos[m if m >= 0 else f]], x].T
        else:
            w *= H[:, x].T
    for e in evidence:
        w *= np.where(np.isnan(g[e])[None, :], 1.0, (g[e][None, :] == cfg[pos[e]][:, None]))
    out = np.zeros((p.size, 3, 3))
    for a in range(3):
        for c in range(3):
            out[:, a, c] = w[(cfg[pos[M]] == a) & (cfg[pos[F]] == c)].sum(0)
    return out / out.sum(axis=(1, 2), keepdims=True)


def pedigree(mother, father, typed, b=25, seed=0, miss=0.1, mz=None):
    """A FamilyGraph, true genotypes (n_nodes, b) dropped down the pedigree with a `miss` share
    of missing calls, and frequencies."""
    rng = np.random.default_rng(seed)
    mother, father = np.asarray(mother), np.asarray(father)
    typed = np.asarray(typed, dtype=bool)
    n = mother.size
    p = rng.uniform(0.05, 0.95, b)
    g = np.zeros((n, b))
    order = np.argsort([0] * n)                       # parents precede children in these inputs
    for v in order:
        if mz is not None and v in mz[1:]:
            g[v] = g[mz[0]]
            continue
        a1 = rng.random(b) < (g[mother[v]] / 2 if mother[v] >= 0 else p)
        a2 = rng.random(b) < (g[father[v]] / 2 if father[v] >= 0 else p)
        g[v] = a1.astype(float) + a2
    g[rng.random((n, b)) < miss] = np.nan
    row = np.full(n, -1, dtype=np.int64)
    row[typed] = np.arange(int(typed.sum()))
    fam = fi.FamilyGraph.from_pedigree(mother, father, row)
    return fam, g, p


# (mother, father, genotyped, couple (mother, father)); parents always precede children
SHAPES = {
    # grandparents latent; an aunt and her child (a cousin) genotyped; two genotyped kids
    'aunt_cousin': ([-1, -1, 0, 0, -1, 3, -1, 2, 2], [-1, -1, 1, 1, -1, 4, -1, 6, 6],
                    [0, 0, 0, 1, 0, 1, 0, 1, 1], (2, 6)),
    # both grandparent pairs genotyped, the father genotyped (a one-parent family)
    'gp_father': ([-1, -1, 0, -1, -1, 3, 2], [-1, -1, 1, -1, -1, 4, 5],
                  [1, 1, 0, 1, 1, 1, 1], (2, 5)),
    # a first-cousin couple (a loop): an uncle's spouse and an aunt genotyped
    'cousin_couple': ([-1, -1, 0, 0, -1, 2, -1, 3, 5, 5], [-1, -1, 1, 1, -1, 4, -1, 6, 7, 7],
                      [0, 0, 0, 1, 1, 0, 0, 0, 1, 1], (5, 7)),
    # two full-sib cousins through an aunt and her spouse; the spouse is no relative of the
    # couple, so the degree restriction keeps him as a founder (dropping him would make the
    # cousins half sibs)
    'aunt_two_cousins': ([-1, -1, 0, 0, -1, 3, 3, -1, 2, 2], [-1, -1, 1, 1, -1, 4, 4, -1, 7, 7],
                         [0, 0, 0, 0, 0, 1, 1, 0, 1, 1], (2, 7)),
    # an inbred mother (her parents are half sibs) and a genotyped grandchild through a latent
    # child of the couple
    'inbred_grandchild': ([-1, -1, -1, 1, 2, 3, -1, 5, 5, 5, -1, 9],
                          [-1, -1, -1, 0, 0, 4, -1, 6, 6, 6, -1, 10],
                          [0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1], (5, 6)),
}


def test_peel_equals_brute_force():
    """The exact prior equals enumeration of the whole pedigree, with 10% missing calls, at
    degree None and at the default degree 3 (nothing is cut on these pedigrees); its evidence
    is the Gaussian prior's conditioning set without the genotyped parent.  The restriction
    to `degree` is exact on these pedigrees (a spouse outside it stays a founder), so every
    `ancestors` option agrees."""
    for name, (mo, fa, typed, cpl) in SHAPES.items():
        for seed in (0, 1):
            fam, g, p = pedigree(mo, fa, typed, seed=seed)
            cp = fam.couples()
            c = int(np.flatnonzero((cp.mother == cpl[0]) & (cp.father == cpl[1]))[0])
            G = g[np.flatnonzero(np.asarray(typed, dtype=bool))]
            for deg, anc in ((None, 'degree'), (3, 'degree'), (3, 'auto'), (3, 'all')):
                pp = P.peel_plan(fam, [c], degree=deg, max_relatives=None, ancestors=anc)
                assert pp.status[0] == P.STATUS_PEEL, (name, pp.diagnostics)
                J, bad = pp.priors(G[pp.rows], 2 * p)
                ref = brute(fam, c, pp.ev_nodes.tolist(), g, p)
                assert bad == 0
                assert np.abs(J[0] - ref).max() < 1e-12, (name, seed, deg, anc)
                assert pp.diagnostics['n_extended'] == 0
                assert cpl[0] not in pp.ev_nodes and cpl[1] not in pp.ev_nodes
    # the loop is wider than a tree
    fam, g, p = pedigree(*SHAPES['cousin_couple'][:3])
    cp = fam.couples()
    c = int(np.flatnonzero((cp.mother == 5) & (cp.father == 7))[0])
    assert P.peel_plan(fam, [c]).width[0] == 4
    assert P.peel_plan(fam, [c], max_width=3).status[0] == P.STATUS_FALLBACK


def test_mz_and_batching():
    """An MZ pair of aunts is one node (its members' calls multiply, so either twin's call
    serves where the other's is missing); couples of two shapes peeled together give the tables
    of each peeled alone; genotyped grandparents force the latent parent's genotype."""
    # two copies of 'aunt_cousin' and one 'gp_father' in one graph; the first aunt has an MZ twin
    blocks = [SHAPES['aunt_cousin'], SHAPES['aunt_cousin'], SHAPES['gp_father']]
    mo, fa, ty, cpls = [], [], [], []
    for bm, bf, bt, (cm, cf) in blocks:
        off = len(mo)
        mo += [x + off if x >= 0 else -1 for x in bm]
        fa += [x + off if x >= 0 else -1 for x in bf]
        ty += list(bt)
        cpls.append((cm + off, cf + off))
    twin = len(mo)                                  # the last node: no index shifts below it
    mo.append(0)
    fa.append(1)
    ty.append(1)
    rng = np.random.default_rng(5)
    b = 20
    p = rng.uniform(0.1, 0.9, b)
    mo, fa = np.array(mo), np.array(fa)
    typed = np.array(ty, dtype=bool)
    n = mo.size
    g = np.zeros((n, b))
    for v in range(n):
        a1 = rng.random(b) < (g[mo[v]] / 2 if mo[v] >= 0 else p)
        a2 = rng.random(b) < (g[fa[v]] / 2 if fa[v] >= 0 else p)
        g[v] = a1.astype(float) + a2
    g[twin] = g[3]
    row = np.full(n, -1, dtype=np.int64)
    row[typed] = np.arange(int(typed.sum()))
    G = g[typed].copy()
    G[row[twin], :5] = np.nan                       # the twin is missing where...
    G[row[3], 5:10] = np.nan                        # ...or her sister is
    fam = fi.FamilyGraph.from_pedigree(mo, fa, row, mz=[[3, twin]])
    cp = fam.couples()
    cs = [int(np.flatnonzero((cp.mother == a) & (cp.father == f))[0]) for a, f in cpls]
    pp = P.peel_plan(fam, cs, max_relatives=None)
    assert (pp.status == P.STATUS_PEEL).all() and pp.diagnostics['n_shapes'] == 2
    J, bad = pp.priors(G[pp.rows], 2 * p)
    assert bad == 0
    for k, c in enumerate(cs):
        one = P.peel_plan(fam, [c], max_relatives=None)
        J1, _ = one.priors(G[one.rows], 2 * p)
        assert np.allclose(J[k], J1[0], atol=1e-14)
    # the MZ node: the prior of one aunt called everywhere
    ev = P.peel_plan(fam, [cs[0]], max_relatives=None).ev_nodes.tolist()
    ref = brute(fam, cs[0], ev, g[:twin], p)
    assert np.abs(J[0] - ref).max() < 1e-12
    # both maternal grandparents of the third family 0: the mother is 0; 0 x 2: she is 1
    G3 = G.copy()
    G3[row[18], 0], G3[row[19], 0] = 0.0, 0.0
    G3[row[18], 1], G3[row[19], 1] = 0.0, 2.0
    J3, _ = pp.priors(G3[pp.rows], 2 * p, targets=[2])
    assert np.isclose(J3[0, 0].sum(1)[0], 1.0) and np.isclose(J3[0, 1].sum(1)[1], 1.0)


def test_inconsistent_relatives_give_hwe():
    """Relatives whose calls cannot all be true (an aunt 2 while her parents are both 0) make
    the prior Hardy-Weinberg at that SNP, and the count says so."""
    mo, fa, typed = [-1, -1, 0, 0, -1], [-1, -1, 1, 1, -1], [1, 1, 0, 1, 0]
    mo2, fa2 = mo + [2, 2], fa + [4, 4]
    fam, g, p = pedigree(mo2, fa2, typed + [1, 1], miss=0.0, seed=3)
    G = g[np.flatnonzero(np.asarray(typed + [1, 1], dtype=bool))].copy()
    G[0, :3], G[1, :3], G[2, :3] = 0.0, 0.0, 2.0     # grandparents 0, 0; the aunt 2
    cp = fam.couples()
    c = int(np.flatnonzero((cp.mother == 2) & (cp.father == 4))[0])
    pp = P.peel_plan(fam, [c])
    assert pp.status[0] == P.STATUS_PEEL
    J, bad = pp.priors(G[pp.rows], 2 * p)
    assert bad == 3
    H = hwe(p[:3])
    assert np.allclose(J[0, :3], H[:, :, None] * H[:, None, :])
    assert np.isfinite(J).all() and np.allclose(J.sum(axis=(2, 3)), 1.0)


def test_refuses_moment_tables_and_ensembles():
    fam, _, _ = pedigree(*SHAPES['aunt_cousin'][:3])
    ens = fi.FamilyGraph.from_ensemble([(fam, 0.5), (fam, 0.5)])
    assert raises(NotImplementedError, P.peel_plan, ens, [0])
    assert raises(ValueError, P.peel_plan, fam, [0], max_width=1)
    assert raises(ValueError, fi.resolve, 'snipar_rel:prior=exact')
    assert fi.resolve('snipar_rel').options['prior'] == 'auto'
    assert fi.resolve('snipar_rel:prior=linear').options['prior'] == 'linear'


@needs_fork
def test_default_prior_is_mendelian_on_pedigrees_linear_otherwise():
    """prior='auto' (the default): the exact Mendelian prior on a pedigree, the linear prior on a moment
    table or an ensemble with no error; explicit 'mendelian' there still raises."""
    sim = tl.simulate_clans(2, m=120, configs=((2, False, 'aunt', 'none'),), n_per=6)
    a = tl.run_clans(sim, 'snipar_rel', block_snps=60)
    b = tl.run_clans(sim, 'snipar_rel:prior=mendelian', block_snps=60)
    c = tl.run_clans(sim, 'snipar_rel:prior=linear', block_snps=60)
    assert a.diagnostics['snipar_rel']['prior'] == 'mendelian'
    assert c.diagnostics['snipar_rel']['prior'] == 'linear'
    assert np.array_equal(np.asarray(a.target_par_sum), np.asarray(b.target_par_sum),
                          equal_nan=True)
    assert not np.array_equal(np.asarray(a.target_par_sum), np.asarray(c.target_par_sum),
                              equal_nan=True)


# ---- snipar_rel:prior=mendelian ----------------------------------------------------------------------

@needs_fork
def test_peel_equals_snipar_without_relatives():
    """On nuclear families only, `snipar_rel:prior=mendelian` is snipar with backup cell for cell
    (values, per-parent values, pcov), with 3% missing calls."""
    sim = ts.simulate(4, m_chr=300)
    n, m = sim['G'].shape
    mask = np.random.default_rng(3).random((n, m)) < 0.03
    a = ts.run_wrapper(sim, 'snipar_rel:prior=mendelian', mask=mask, block_snps=110)
    b = ts.run_wrapper(sim, 'snipar:backup=true', mask=mask, block_snps=110)
    # The vectorized snipar_rel likelihood rounds in a different order from snipar's per-call
    # path, so the float32 outputs agree to a few float32 ULPs (observed <= 2.4e-7), not bitwise.
    A, B = (np.asarray(x.target_par_sum, dtype=np.float64) for x in (a, b))
    assert np.array_equal(np.isnan(A), np.isnan(B))
    assert np.allclose(A, B, rtol=0, atol=1e-6, equal_nan=True)
    for x, y in ((a.target_mother, b.target_mother), (a.target_father, b.target_father)):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        assert np.array_equal(np.isnan(x), np.isnan(y))
        assert np.allclose(x, y, rtol=0, atol=1e-6, equal_nan=True)
    assert np.allclose(a.pcov.diagonal(), b.pcov.diagonal(), atol=1e-7)
    d = a.diagnostics['snipar_rel']
    assert d['prior'] == 'mendelian' and d['mendelian']['n_exact'] == 0
    assert d['relatives']['n_with_relatives'] == 0 and d['pcov']['mismatch_cells'] == 0


@needs_fork
def test_peel_on_clans():
    """Three-generation clans: the exact prior removes at least the Gaussian prior's share of
    snipar's error in every configuration with relatives (clearly more with both grandparents
    on each side), equals snipar where none has relatives, and its pcov is calibrated."""
    sim = tl.simulate_clans(1, m=400, n_per=40)
    pe = tl.run_clans(sim, 'snipar_rel:prior=mendelian', block_snps=150)
    ga = tl.run_clans(sim, 'snipar_rel:prior=linear,kappa=0.7', block_snps=150)
    sn = tl.run_clans(sim, 'snipar:backup=true', block_snps=150)
    E, G, S = (tl.by_config(sim, r) for r in (pe, ga, sn))
    d = pe.diagnostics['snipar_rel']
    assert d['mendelian']['n_exact'] == 40 * 5 and d['mendelian']['n_fallback'] == 0
    assert d['mendelian']['inconsistent_cells'] == 0 and d['pcov']['mismatch_cells'] == 0
    for ci, (nk, fa, rm, rf) in enumerate(sim['configs']):
        ep, rp, _ = E[ci]
        eg, _, _ = G[ci]
        es, rs, _ = S[ci]
        if rm == 'none' and rf == 'none':
            assert abs(ep - es) < 1e-9 and abs(rp - rs) < 1e-6
            continue
        assert ep < es and ep <= eg * 1.005, (sim['configs'][ci], ep, eg, es)
        assert abs(ep / rp - 1) < 0.12, (sim['configs'][ci], ep, rp)
    i = sim['configs'].index((2, False, 'gp', 'gp'))
    assert E[i][0] < 0.95 * G[i][0], (E[i], G[i])


@needs_fork
def test_peel_fallback_blocks_and_grandchildren():
    """With max_width=2 every couple falls back to the Gaussian prior, which then equals
    `snipar_rel` (prior='linear'); results do not depend on the block size; a genotyped
    grandchild of the couple changes nothing."""
    cf = ((2, False, 'aunt', 'none'), (1, True, 'gp', 'none'), (2, False, 'none', 'cousin'))
    sim = tl.simulate_clans(2, m=240, configs=cf, n_per=12, miss=0.02, grandchild=True)
    fb = tl.run_clans(sim, 'snipar_rel:prior=mendelian,max_width=2', block_snps=80)
    ga = tl.run_clans(sim, 'snipar_rel:prior=linear', block_snps=80)
    assert fb.diagnostics['snipar_rel']['mendelian']['n_fallback'] == 36
    assert np.array_equal(np.asarray(fb.target_par_sum), np.asarray(ga.target_par_sum),
                          equal_nan=True)
    a = tl.run_clans(sim, 'snipar_rel:prior=mendelian', phased=True, block_snps=60)
    b = tl.run_clans(sim, 'snipar_rel:prior=mendelian', phased=True, block_snps=240)
    for x, y in ((a.target_par_sum, b.target_par_sum), (a.target_mother, b.target_mother)):
        assert np.allclose(np.asarray(x, float), np.asarray(y, float), atol=1e-12,
                           equal_nan=True)
    S = np.asarray(a.target_par_sum, dtype=np.float64)
    Mo, Fa = (np.asarray(x, dtype=np.float64) for x in (a.target_mother, a.target_father))
    cov = np.unique(a.target[a.source != ''])
    assert np.allclose((Mo + Fa)[cov], S[cov], atol=2e-6, equal_nan=True)
    G2 = sim['G'].copy()
    G2[sim['gc_rows']] = np.nan
    c = fi.impute(G2, sim['graph'], 'snipar_rel:prior=mendelian', targets=sim['kids'],
                  freq=sim['freq'], pos=sim['pos'], chrom=sim['chrom'], cm=sim['cm'],
                  ibd=ts.seg_arrays(sim['segs']), block_snps=60)
    d = tl.run_clans(sim, 'snipar_rel:prior=mendelian', block_snps=60)
    assert np.array_equal(np.asarray(c.target_par_sum), np.asarray(d.target_par_sum),
                          equal_nan=True)


if __name__ == '__main__':
    import traceback
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            try:
                f()
                print('ok  ', name)
            except Exception:                                      # noqa: BLE001
                fails += 1
                print('FAIL', name)
                traceback.print_exc()
    sys.exit(1 if fails else 0)
