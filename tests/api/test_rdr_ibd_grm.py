"""RDR-IBD segment pass and assembly (falconer.rdr_ibd_grm; design notes/fam_impute/
rdr_ibd_design.md sections 2.2, 2.3, 3, 4, 10, 11).

Fast tests run on synthetic pair sums and hand-built units; the exactness test runs the whole
path (trace every couple, pass the true segments) on a small popstatgensim cohort and compares
every class with the truth from the founder labels (skipped without popstatgensim)."""
import os
import sys

import numpy as np
import scipy.sparse as sps
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from falconer import rdr_ibd_grm as G  # noqa: E402
from falconer.rdr_ibd_grm import _make_units, _join, _NK  # noqa: E402


# ---- the join ------------------------------------------------------------------------------------

def _units(pieces, n, length=30.0):
    """_Units from rows (hap code, unit, x0, x1, v0, v1), blocks of 5 cM."""
    a = np.array(pieces, float)
    return _make_units(a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], 5.0, length, n=n)


def _seg(u, a, b, s, e, part):
    """Segments split at the blocks, as the pass does: arguments for `_join`."""
    row, lo, hi, k = G._split(np.asarray(s, float), np.asarray(e, float), 5.0)
    return (np.asarray(a)[row] * u.nb + k, np.asarray(b)[row] * u.nb + k, lo, hi,
            np.asarray(part)[row])


def _numeric(f, g, lo, hi, m=200001):
    x = np.linspace(lo, hi, m)
    return np.trapezoid(f(x) * g(x), x)


def test_join_integrates_products_of_linear_pieces():
    n = 3
    # person 0: U (side 0) on hap code 2 (person 1's hap 0), ramp 0 -> 1 on [0, 10], then 1
    # person 2: T (side 1) on hap code 4 (own hap 0), constant 1 on [0, 30]
    u0 = 0 * _NK + 1 * 2 + 0
    t2 = 2 * _NK + 0 * 2 + 1
    U = _units([(2, u0, 0, 10, 0, 1), (2, u0, 10, 30, 1, 1), (4, t2, 0, 30, 1, 1)], n)
    a, b = np.array([2]), np.array([4])
    s, e = np.array([5.0]), np.array([25.0])
    key, col, val = _join(U, *_seg(U, a, b, s, e, [0]), n)
    f = lambda x: np.where(x < 10, x / 10, 1.0)  # noqa: E731
    want = _numeric(f, lambda x: np.ones_like(x), 5, 25)
    assert key.tolist() == [0 * n + 2] * key.size
    assert set(col.tolist()) == {2 * 1 + 0}           # class UT (person 0's U, person 2's T)
    assert abs(val.sum() - want) < 1e-9
    # the segment listed from the other end: the same class of the pair (0, 2)
    key, col, val = _join(U, *_seg(U, b, a, s, e, [1]), n)
    assert set(col.tolist()) == {2 * 1 + 1} and abs(val.sum() - want) < 1e-9


def test_join_coincidence_and_same_person():
    n = 2
    # one haplotype (code 0, person 0's hap 0) carries person 0's own T and person 1's U
    t0 = 0 * _NK + 0 * 2 + 0
    u1 = 1 * _NK + 1 * 2 + 1
    U = _units([(0, t0, 0, 10, 1, 1), (0, u1, 0, 10, 1, 0)], n)
    key, col, val = _join(U, *_seg(U, [0], [0], [0.0], [10.0], [0]), n, coincide=True)
    # TU of the pair (0, 1): integral of 1 * (1 - x/10) on [0, 10] = 5, counted once
    assert set(col.tolist()) == {2 * 2 + 0}
    assert abs(val.sum() - 5.0) < 1e-12


# ---- the Mendelian contrast's Tc weights (audit B4 #1) -----------------------------------------

def _sib_windows(seeds):
    """Carrier maps of two-sibling windows with both parents latent (the transmission tests'
    simulated families), read as trace_cohort reads them, with the simulation."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location('rdr_ibd_grm_tc',
                                                  os.path.join(here, 'test_transmission_carriers.py'))
    tcar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tcar)
    from falconer.fam_impute.transmission import read_ibd
    for seed in seeds:
        sim = tcar.Sim(dict(nkids=2), seed=seed, L=600.0)
        pairs = [('n0', 'n1', tuple(sim.kids('n0', 'n1')))]
        cm, _ = read_ibd(sim.ct, pairs, carrier_pairs=[0])
        yield tcar, sim, cm


def _tc_weights(cm, ids, chrom='1', L=600.0):
    """_build_units on one map: {(person row, own hap): weight function} of the Tc pieces
    (summed over the parental sides) on the person's own haplotypes."""
    cmaps = G.CohortMaps(ids=np.asarray(ids), chroms=[chrom], length={chrom: L},
                         mask={chrom: []}, couple_of={}, carriers={(0, chrom): cm}, kinships={},
                         status={0: {chrom: 'ok'}})
    pindex = {p: k for k, p in enumerate(ids)}
    u = G._build_units(cmaps, chrom, pindex, len(ids))
    kind = (u.unit % _NK) // 2
    person = u.unit // _NK

    def weight(p, h, x):
        j = np.flatnonzero((kind == G._TC) & (person == p) & (u.H == 2 * p + h)
                           & (u.x0 <= x) & (u.x1 >= x))
        if not j.size:
            return 0.0
        return float(sum(G._value(u, np.array([k]), x)[0] for k in
                         {int(u.unit[k]): k for k in j}.values()))
    return weight


def test_tc_weights_are_the_joint_posterior():
    """Audit B4 #1 (D-0244): on a two-sibling window with the parental side unresolved, the Tc
    weight of a proband's own haplotype (summed over the sides) is the probability that the
    untransmitted allele of the parent who transmitted it is covered: 0 for the haplotype shared
    with the sibling on an IBD1 stretch and 1 for the unshared one; the product of the marginal
    posteriors (maps without q_covered) gives 1/2 and 1/2 there."""
    import dataclasses
    import warnings
    checked = wrong = 0
    for tcar, sim, cm in _sib_windows(range(4)):
        kids = list(cm.pairs[0].probands)
        ids = sorted(sim.ids)
        rank = tcar._rank(kids + [p for p in sorted(sim.ids) if p not in kids])
        w = _tc_weights(cm, ids)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            w_old = _tc_weights(dataclasses.replace(cm, q_covered=None), ids)
        with pytest.warns(RuntimeWarning, match='q_covered'):
            _tc_weights(dataclasses.replace(cm, q_covered=None), ids)
        for x in tcar._midpoints(sim.ct):
            i = sim.piece(x)
            for j in kids:
                p = ids.index(j)
                for h in (0, 1):
                    f = int(sim.H[i, sim.obs[j], h])
                    truth = 0.0
                    for par in (0, 1):
                        if sim.role_founder(i, j, par, True) == f and \
                                sim.carrier(i, f, rank) == (j, h) and \
                                sim.carrier(i, sim.role_founder(i, j, par, False), rank) is not None:
                            truth = 1.0
                    assert abs(w(p, h, x) - truth) < 1e-6, (x, j, h, w(p, h, x), truth)
                    checked += 1
                    wrong += abs(w_old(p, h, x) - truth) > 0.25
    assert checked > 0 and wrong > 0


# ---- fills and calibration (design section 3) -------------------------------------------------

def _toy(n=1200, seed=1, seg=5.0, L=3500.0, mu=4e-4, sd=0.8, hold=0.25, coverage=None):
    """Pair sums of a cohort with pair-specific IBD rates (family effects) and coverage 0, 1/2,
    3/4 or 1 (or `coverage` for everyone); IBD counts Poisson in segments of `seg` cM.
    Returns the sums and the truth of the full untransmitted classes."""
    rng = np.random.default_rng(seed)
    c = rng.choice([0.0, 0.5, 0.75, 1.0], size=n, p=[0.5, 0.25, 0.15, 0.1])
    if coverage is not None:
        c = np.full(n, float(coverage))
    fam = rng.integers(0, n // 3, n)
    ii, xx = np.triu_indices(n, 1)
    fe = rng.normal(0, sd, n // 3)
    rho = mu * np.exp(fe[fam[ii]] + fe[fam[xx]] - sd * sd)
    tp = np.array([1 - hold, hold])
    out = np.zeros((ii.size, 6, 2))
    for part in (0, 1):
        for k, ex in enumerate((np.ones(ii.size), c[ii], c[xx], c[ii] * c[xx])):
            out[:, k, part] = rng.poisson(rho * 4 * tp[part] * ex * L / seg) * seg
    truth = np.zeros((ii.size, 3))
    for k, ex in ((1, c[ii]), (2, c[xx]), (3, c[ii] * c[xx])):
        truth[:, k - 1] = out[:, k].sum(1) + rng.poisson(rho * 4 * (1 - ex) * L / seg) * seg
    keep = out.reshape(ii.size, -1).sum(1) > 0
    cov = np.zeros((n, 2, 2))
    cov[:, :, 0] = (c * L * tp[0])[:, None]
    cov[:, :, 1] = (c * L * tp[1])[:, None]
    ps = G.PairSums(ids=np.arange(n).astype(str), keys=(ii * n + xx)[keep], sums=out[keep],
                    window=np.zeros(keep.sum()), cov=cov, certain=np.stack([c * L] * 2, 1),
                    mapped=np.full(n, L), L=L, L_part=L * tp, sibship=-1 - np.arange(n),
                    family=fam, certain_sum=2 * c * L)
    return ps, ii, xx, out, truth / L, c, rho


def test_calibrated_fill_toy():
    ps, ii, xx, out, truth, c, rho = _toy()
    cal = G.calibrate_fill(ps)
    # mean rate and rate variance of the realized pair rates, within a few SE
    assert abs(cal.mu - rho.mean()) < 4 * cal.mu_se
    assert abs(cal.tau2 - rho.var()) < 4 * cal.tau2_se + 0.1 * rho.var()
    assert 0 < cal.w_none < cal.w_one < cal.w_full < 1
    D = out.sum(2)[:, :4] / ps.L
    e = np.stack([c[ii], c[xx], c[ii] * c[xx]], 1)
    slopes = {}
    for rule in ('mean', 'ratio', 'calibrated'):
        F = G.fill_classes(D, e, rule, cal)
        part = (e[:, 0] > 0) & (e[:, 0] < 1)
        slopes[rule] = np.polyfit(F[part, 1], truth[part, 0], 1)[0]
    # design section 3: true entries more spread than mean-filled ones (slope > 1), ratio
    # noisy (slope < 1), calibrated fill the conditional expectation (slope 1)
    assert slopes['mean'] > 1.15
    assert slopes['ratio'] < 0.9
    assert abs(slopes['calibrated'] - 1) < 0.08


def test_calibration_exposure_of_uu_on_the_kept_part():
    """D_UU's exposure on the kept part is 4 c0_i c0_x / t0 (coverage(part=0) is a share of
    the whole genome), so at full coverage every pair's kept exposure is 16 t0, and the
    sampling variance per unit exposure is the Poisson one, mu seg / L (no rate variance)."""
    seg, L, mu, hold = 5.0, 3500.0, 4e-4, 0.25
    ps, ii, xx, out, truth, c, rho = _toy(n=400, seed=3, seg=seg, L=L, mu=mu, sd=0.0,
                                          hold=hold, coverage=1.0)
    t0 = 1 - hold
    m = G._calib_moments(ps, np.arange(ps.n), np.ones(ps.keys.size, bool))
    n_pairs = ps.n * (ps.n - 1) / 2
    assert abs(m['S_E'] - 16 * t0 * n_pairs) < 1e-6 * n_pairs
    cal = G.calibrate_fill(ps, n_blocks=20)
    want = mu * seg / L
    assert abs(cal.sigma2 / want - 1) < 0.05


def _sums_of(F):
    """The class sums S = (D_TT, D_UT + D_TU, D_UU) of filled classes F (P, 4)."""
    return np.stack([F[:, 0], F[:, 1] + F[:, 2], F[:, 3]], 1)


def test_class_map_fill_and_low_rank():
    """class_map holds the calibrated fill of the true sums: on the listed pairs fill_classes'
    values (D_UU with its own slope by default), on the pairs without IBD its Chebyshev low-rank
    form, equal to the direct fill of zero observed classes; uu='pooled' is the old fill."""
    from falconer import rdr_ibd
    ps, ii, xx, out, truth, c, rho = _toy(n=300, seed=4)
    cal = G.calibrate_fill(ps, n_blocks=20)
    tab = ps.table()
    cov = ps.people()['coverage']
    cm = G.class_map(tab, cal, cov)
    D = np.stack([tab[k] for k in rdr_ibd.CLASS_COLUMNS], 1)
    e = np.stack([tab[k] for k in ('e_UT', 'e_TU', 'e_UU')], 1)
    np.testing.assert_allclose(cm.sums(), _sums_of(G.fill_classes(D, e, 'calibrated', cal, uu='separate')))
    cp = G.class_map(tab, cal, cov, uu='pooled')
    np.testing.assert_allclose(cp.sums(), _sums_of(G.fill_classes(D, e, 'calibrated', cal, uu='pooled')))
    # fill_classes defaults to the separate slope, as class_map
    np.testing.assert_allclose(cm.sums(), _sums_of(G.fill_classes(D, e, 'calibrated', cal)))
    n = ps.n
    I, X = np.triu_indices(n, 1)
    e0 = np.stack([cov[I], cov[X], cov[I] * cov[X]], 1)
    for m_, uu in ((cm, 'separate'), (cp, 'pooled')):
        F0 = _sums_of(G.fill_classes(np.zeros((I.size, 4)), e0, 'calibrated', cal, uu=uu))
        lr = m_.low_rank()
        assert lr[0] is None
        for k in (1, 2):
            U, V = lr[k]
            val = 0.5 * ((U[I] * V[X]).sum(1) + (U[X] * V[I]).sum(1))
            assert np.abs(val - F0[:, k]).max() < 1e-10 * np.abs(F0[:, k]).max()
    t, low, dg = cm.targets()
    assert set(t) == {'S_TT', 'S_x', 'S_UU'} and dg == {'S_TT': 2.0, 'S_x': 0.0, 'S_UU': 2.0}
    assert low['S_TT'] is None and len(low['S_x']) == 3
    # w = 0 (the mean fill): the zero-IBD value is 4 mu (missing exposure)
    z = G.FillCalibration(mu=cal.mu, tau2=0.0, sigma2=cal.sigma2, slope=0, w_full=0, w_one=0, w_none=0,
                          tau2_uu=0.0)
    U, V = G.class_map(tab, z, cov).low_rank()[1]
    np.testing.assert_allclose(U[3] @ V[7], 4 * cal.mu * (2 - cov[3] - cov[7]), rtol=1e-10)
    with pytest.raises(ValueError, match='tau2_uu'):
        G.class_map(tab, G.FillCalibration(mu=cal.mu, tau2=cal.tau2, sigma2=cal.sigma2, slope=0, w_full=0,
                                           w_one=0, w_none=0), cov)


def test_calibrate_fill_uu_slope():
    """D_UU's own slope, calibrated by hiding on pairs covered on both sides: in the toy every
    class has the pair's rate, so tau2_uu estimates tau2 and mu_uu estimates mu; the bands of
    the calibration's delete-one values carry them (columns 7 to 9)."""
    ps, ii, xx, out, truth, c, rho = _toy(n=1200, seed=1)
    cal = G.calibrate_fill(ps, n_blocks=20)
    assert abs(cal.tau2_uu - cal.tau2) < 4 * cal.tau2_uu_se
    assert abs(cal.mu_uu - cal.mu) < 4 * cal.mu_uu_se
    assert cal.w_uu(16.0) == pytest.approx(cal.w_full * cal.tau2_uu / cal.tau2)
    assert cal.loo.shape[1] == 10 and np.allclose(cal.loo[:, 7].mean(), cal.tau2_uu, rtol=0.2)
    # the separate fill's D_UU predicts the held-out truth with slope about 1, as the pooled one
    D = out.sum(2)[:, :4] / ps.L
    e = np.stack([c[ii], c[xx], c[ii] * c[xx]], 1)
    F = G.fill_classes(D, e, 'calibrated', cal, uu='separate')
    part = (e[:, 2] > 0) & (e[:, 2] < 1)
    assert abs(np.polyfit(F[part, 3], truth[part, 2], 1)[0] - 1) < 0.1


def test_fill_rules_on_fully_covered_pairs_change_nothing():
    D = np.array([[0.1, 0.02, 0.03, 0.01]])
    e = np.ones((1, 3))
    cal = G.FillCalibration(mu=1e-3, tau2=1e-6, sigma2=1e-6, slope=0.5, w_full=0, w_one=0,
                            w_none=0)
    for rule in ('mean', 'ratio', 'calibrated'):
        assert np.allclose(G.fill_classes(D, e, rule, cal), D)


def test_assemble_dense_equals_sparse_plus_low_rank():
    import dataclasses
    ps, *_ = _toy(n=120, seed=3)
    cal0 = G.calibrate_fill(ps, n_blocks=10)
    # D_UU's own slope well away from the pooled one, so 'separate' and 'pooled' differ
    cal = dataclasses.replace(cal0, tau2_uu=0.5 * cal0.tau2)
    foc = G.select_focal(ps, 'expected', 0.5)
    for rule, uu in (('mean', 'separate'), ('calibrated', 'separate'), ('calibrated', 'pooled')):
        dn = G.assemble(ps, fill=rule, calibration=cal, focal=foc, output='dense', uu=uu)
        sp = G.assemble(ps, fill=rule, calibration=cal, focal=foc, output='sparse', uu=uu)
        if rule == 'calibrated':
            tab = ps.table()
            D = np.stack([tab[k] for k in ('D_TT', 'D_UT', 'D_TU', 'D_UU')], 1)
            e = np.stack([tab[k] for k in ('e_UT', 'e_TU', 'e_UU')], 1)
            np.testing.assert_allclose(sp.filled, G.fill_classes(D, e, 'calibrated', cal, uu=uu))
            if uu == 'separate':     # the default
                df = G.assemble(ps, fill=rule, calibration=cal, focal=foc, output='sparse')
                np.testing.assert_allclose(df.filled, sp.filled)
                for nm in ('R_op', 'R_pp'):
                    np.testing.assert_allclose(df.low_rank[nm][0] @ df.low_rank[nm][1].T,
                                               sp.low_rank[nm][0] @ sp.low_rank[nm][1].T)
        s = 1 - dn.k0
        cen = {'R_oo': 2 * dn.k0 / s, 'R_op': 4 * dn.k0 / s, 'R_pp': 4 * dn.k0 / s}
        listed = np.zeros((ps.n, ps.n), bool)
        listed[ps.i, ps.x] = listed[ps.x, ps.i] = True
        off = ~np.eye(ps.n, dtype=bool)
        for name in ('R_oo', 'R_op', 'R_pp'):
            Dm, Sm = getattr(dn, name), getattr(sp, name).toarray()
            assert np.allclose(np.diag(Dm), 1.0) and np.allclose(np.diag(Sm), 1.0)
            assert np.allclose(Dm[listed], Sm[listed] - cen[name])
            U, V = sp.low_rank[name]
            low = U @ V.T
            un = off & ~listed
            if rule == 'mean':
                assert np.allclose(Dm[un], low[un] - cen[name], atol=1e-12)
            else:   # w at a common exposure: the order of mu w differences
                assert np.abs(Dm[un] - (low[un] - cen[name])).max() < 4 * cal.mu / s
        if rule == 'calibrated':
            # the zero-IBD value at the common exposure, D_UU with its own slope
            c = ps.coverage()
            Eb = 4.0 * (1.0 + 2 * c.mean() + c.mean() ** 2)
            m0 = cal.mu * (1 - cal.w(Eb))
            m0u = cal.mu * (1 - (cal.w_uu(Eb) if uu == 'separate' else cal.w(Eb)))
            want = (m0 * (2 - c[:, None] - c[None, :]) + m0u * (1 - np.outer(c, c))) / s
            U, V = sp.low_rank['R_pp']
            np.testing.assert_allclose((U @ V.T)[off], want[off], rtol=1e-12, atol=1e-15)


def test_combine_and_save_round_trip(tmp_path):
    ps, *_ = _toy(n=80, seed=5)
    # split the pairs into two "chromosomes" and sum back
    h = ps.keys.size // 2
    parts = []
    for sl in (slice(0, h), slice(h, None)):
        parts.append(G.PairSums(ids=ps.ids, keys=ps.keys[sl], sums=ps.sums[sl] / 1.0,
                                window=ps.window[sl], cov=ps.cov / 2, certain=ps.certain / 2,
                                mapped=ps.mapped / 2, L=ps.L, L_part=ps.L_part / 2,
                                sibship=ps.sibship, family=ps.family,
                                certain_sum=ps.certain_sum / 2))
    parts[1].save(tmp_path / 'b.npz')
    back = G.combine([parts[0], G.PairSums.load(tmp_path / 'b.npz')])
    assert np.array_equal(back.keys, ps.keys)
    assert np.allclose(back.certain_sum, ps.certain_sum)
    assert np.allclose(back.coverage('certain'), back.coverage('certain_role'))
    # pair sums without the parental-sum coverage fall back to the per-role figure, warning
    old = G.combine([G.PairSums(**dict(vars(parts[0]), certain_sum=None)), parts[1]])
    assert old.certain_sum is None
    with pytest.warns(RuntimeWarning, match='parental-sum'):
        assert np.allclose(old.coverage('certain'), old.coverage('certain_role'))
    assert np.allclose(back.sums, ps.sums) and np.allclose(back.cov, ps.cov)
    t0, t1 = back.table(), ps.table()
    for k in t1:
        assert np.allclose(t0[k], t1[k])


def test_select_focal_rules():
    people = dict(coverage=np.array([0.0, 0.3, 0.6, 1.0]),
                  coverage_certain=np.array([0.0, 0.0, 0.5, 1.0]),
                  coverage_certain_role=np.array([0.0, 0.0, 0.3, 1.0]))
    assert G.select_focal(people).tolist() == [False, False, True, True]
    assert G.select_focal(people, 'certain_role').tolist() == [False, False, False, True]
    assert G.select_focal(people, 'expected', 0.5).tolist() == [False, False, True, True]
    assert G.select_focal(people, 'any').tolist() == [False, True, True, True]
    assert G.select_focal(people, 'everyone').all()


# ---- the whole path on popstatgensim -------------------------------------------------------------

def _psgs_cohort(seed, n_founders=150, gens=3):
    import test_transmission_chain as tc
    psg = tc._psgs()
    if psg is None:
        return None
    try:
        from popstatgensim.cohort.relatedness import ibd_segments_among
    except Exception:
        return None
    from falconer.fam_impute import FamilyGraph
    from falconer.fam_impute.transmission import SexMaps
    from falconer.ped_impute.segments import SegmentIndex
    gm = psg.GenomeMap.uniform(3000, n_chrom=2, morgans=0.8).with_sex_ratio(1.6)
    names = ['0', '1']
    pop = psg.Population(genome=gm, founders=psg.founders.Independent(n=n_founders),
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=seed)
    pop.run(gens)
    ind = pop.individuals
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    gen = np.asarray(ind.generation)
    Gm = gen.max()
    rng = np.random.default_rng(seed)
    geno = (((gen == Gm) & (rng.random(gen.size) < 0.8)) |
            ((gen == Gm - 1) & (rng.random(gen.size) < 0.4)) |
            ((gen == Gm - 2) & (rng.random(gen.size) < 0.3)))
    gidx = np.flatnonzero(geno)
    row = np.full(gen.size, -1)
    row[gidx] = np.arange(gidx.size)
    fam = FamilyGraph(mo, fa, row, sex=np.asarray(ind.sex))
    ids = np.arange(gen.size).astype(str)
    hs = ibd_segments_among(pop, gidx)
    tab = dict(id1=hs.i.astype(str), id2=hs.j.astype(str), hap1=hs.hap_i.astype(int),
               hap2=hs.hap_j.astype(int), chrom=np.array(names)[hs.chrom],
               start_cm=hs.start_cm, end_cm=hs.end_cm)
    maps = SexMaps.from_genome_map(gm, names=names)
    return pop, fam, geno, ids, SegmentIndex(tab), maps, names


def _labels_on_grid(pop, idx, chrom, grid_cm):
    store = pop.genome
    mp = store.map
    mos = store.mosaics(np.asarray(idx, np.int64))
    base = int(np.asarray(mp.chrom_ticks)[chrom])
    ticks = base + np.floor(np.asarray(grid_cm) * mp.ticks_per_morgan / 100.0).astype(np.int64)
    off, left, fnd = mos.offsets, np.asarray(mos.left, np.int64), np.asarray(mos.founder)
    out = np.empty((len(idx) * 2, ticks.size), fnd.dtype)
    for r in range(len(idx) * 2):
        lo, hi = off[r], off[r + 1]
        j = np.searchsorted(left[lo:hi], ticks, 'right') - 1
        out[r] = fnd[lo + np.clip(j, 0, hi - lo - 1)]
    return out.reshape(len(idx), 2, ticks.size)


def _coverage_on_grid(cm, ps, chrom, grid, T):
    """(n, 2, G) the maps' P(U covered), attached to the true parental side (the map's side is
    matched through the founder label of its T role's carrier: the chain does not identify
    mother and father)."""
    pos = {p: q for q, p in enumerate(ps.ids.tolist())}
    cov = np.zeros((ps.n, 2, grid.size))
    for (c, ch), m in cm.carriers.items():
        if ch != chrom:
            continue
        inside, k0, k1, t = m.locate(grid)
        for r in range(m.n_roles):
            p = pos.get(str(m.role_proband[r]))
            if m.role_transmitted[r] or p is None:
                continue
            v = 1.0 - m.uncovered[:, r]
            val = np.where(inside, (1 - t) * v[np.where(inside, k0, 0)] +
                           t * v[np.where(inside, k1, 0)], 0.0)
            s = int(m.role_parent[r])
            rt = m.role(m.role_proband[r], s, True)
            car, qq = m.carriers_of(rt, grid)
            best = car[np.argmax(qq, axis=1)]
            cp = np.array([pos[str(x)] for x in m.carrier_person[best]])
            lab = T[cp, m.carrier_hap[best], np.arange(grid.size)]
            # where i's two parental labels coincide (autozygous: inbreeding in a small
            # population) the side is not identified, and either assignment gives the same
            # truth: keep the map's
            ts = np.where((lab == T[p, s]) | (T[p, 0] == T[p, 1]), s, 1 - s)
            for ss in (0, 1):
                cov[p, ss, ts == ss] = val[ts == ss]
    return cov


def _sides_resolved(cm, ps):
    """(n,) bool: every T role of the person has one carrier with q >= 0.99 at every site
    of its maps (True for people without a map)."""
    pos = {p: q for q, p in enumerate(ps.ids.tolist())}
    out = np.ones(ps.n, bool)
    for m in cm.carriers.values():
        for r in np.flatnonzero(m.role_transmitted).tolist():
            p = pos.get(str(m.role_proband[r]))
            if p is None:
                continue
            _, q = m.carriers_of(r)
            if q.size and q.max(1).min() < 0.99:
                out[p] = False
    return out


def _runs_at_least(eq, min_pts):
    """eq (..., G) bool: only the True runs of at least min_pts grid points."""
    eq = np.asarray(eq, bool)
    if min_pts <= 1:
        return eq
    e2 = eq.reshape(-1, eq.shape[-1])
    out = np.zeros_like(e2)
    for r in range(e2.shape[0]):
        d = np.diff(np.r_[0, e2[r].astype(np.int8), 0])
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for a, b in zip(st[(en - st) >= min_pts].tolist(), en[(en - st) >= min_pts].tolist()):
            out[r, a:b] = True
    return out.reshape(eq.shape)


def _truth(pop, ps, cm, names, step, keys, full, min_cm=0.0):
    """Per pair (keys) the six classes (cM) from the founder labels; U weighted by the maps'
    coverage, or (full) every U counted.  IBD of every length (min_cm 0: right for a recent
    pedigree, where all IBD is long), or (min_cm > 0) only the runs of shared label of at
    least min_cm between real haplotypes, for segments called at that threshold (a long
    ancestral history has much IBD below it; validation finding F1)."""
    if min_cm > 0:
        return _truth_threshold(pop, ps, cm, names, step, keys, full, min_cm)
    anal = ps.ids.astype(np.int64)
    ind = pop.individuals
    par = np.stack([np.asarray(ind.mother)[anal], np.asarray(ind.father)[anal]], 1)
    need = np.unique(np.r_[anal, par[par >= 0]])
    where = {v: q for q, v in enumerate(need.tolist())}
    n = ps.n
    I, X = keys // n, keys % n
    out = np.zeros((keys.size, 6))
    for ci, name in enumerate(names):
        grid = np.arange(step / 2, cm.length[name], step)
        lab = _labels_on_grid(pop, need, ci, grid)
        T = lab[[where[v] for v in anal.tolist()]]
        U = np.zeros_like(T)
        for s in (0, 1):
            ok = par[:, s] >= 0
            P = lab[[where[v] for v in par[ok, s].tolist()]]
            U[ok, s] = np.where(P[:, 0] == T[ok, s], P[:, 1], P[:, 0])
        cov = np.ones((n, 2, grid.size)) if full else _coverage_on_grid(cm, ps, name, grid, T)
        for q, (i, x) in enumerate(zip(I.tolist(), X.tolist())):
            tt = T[i][:, None] == T[x][None, :]
            ci_, cx_ = cov[i][:, None], cov[x][None, :]
            out[q] += step * np.array([
                tt.sum(), ((U[i][:, None] == T[x][None, :]) * ci_).sum(),
                ((T[i][:, None] == U[x][None, :]) * cx_).sum(),
                ((U[i][:, None] == U[x][None, :]) * ci_ * cx_).sum(), (tt * ci_).sum(),
                (tt * cx_).sum()])
    return out


@pytest.fixture(scope='module')
def psgs_path():
    """A popstatgensim cohort (150 founders, 3 generations, 232 genotyped) traced with the
    chain's limits at a tenth of the defaults: about 8 minutes on one core (30 at the
    defaults, a few inbred windows dominating)."""
    from falconer.fam_impute.transmission import LabelModel
    from falconer.fam_impute.transmission import ChainOptions
    co = _psgs_cohort(7)
    if co is None:
        pytest.skip('popstatgensim (PSGS_SRC) not available')
    pop, fam, geno, ids, segs, maps, names = co
    labels = LabelModel.preset('phased', ids[geno], switch_per_cm=0.0)
    opts = ChainOptions(max_live=4_000, max_steps=8_000_000, start_steps=800_000,
                        lump_max_steps=8_000_000)
    cm = G.trace_cohort(fam, segs, maps, labels, ids=ids, opts=opts)
    ps = G.segment_pass(cm, segs)
    return pop, fam, ids, segs, names, cm, ps


def _truth_threshold(pop, ps, cm, names, step, keys, full, min_cm):
    """`_truth` with IBD runs of at least min_cm between real haplotypes: the untransmitted
    allele is each parental haplotype where it was not transmitted, so a run never splices two
    of the parent's haplotypes (popstatgensim's segments are maximal runs per haplotype pair)."""
    anal = ps.ids.astype(np.int64)
    ind = pop.individuals
    par = np.stack([np.asarray(ind.mother)[anal], np.asarray(ind.father)[anal]], 1)
    n = ps.n
    I, X = keys // n, keys % n
    people = np.unique(np.r_[I, X])
    need = np.unique(np.r_[anal, par[people][par[people] >= 0]])
    where = {v: q for q, v in enumerate(need.tolist())}
    out = np.zeros((keys.size, 6))
    mp = int(round(min_cm / step))
    for ci, name in enumerate(names):
        grid = np.arange(step / 2, cm.length[name], step)
        lab = _labels_on_grid(pop, need, ci, grid)
        T = lab[[where[v] for v in anal.tolist()]]
        cov = np.ones((n, 2, grid.size)) if full else _coverage_on_grid(cm, ps, name, grid, T)

        def haps(p):
            us = []
            for s_ in (0, 1):
                if par[p, s_] < 0:
                    us.append([])
                    continue
                P = lab[where[int(par[p, s_])]]
                u1 = P[0] == T[p, s_]               # hap 1 untransmitted where hap 0 is T
                us.append([(P[0], ~u1), (P[1], u1)])
            return [T[p, 0], T[p, 1]], us

        def eqf(a, b):
            return _runs_at_least(a == b, mp)
        for q, (i, x) in enumerate(zip(I.tolist(), X.tolist())):
            ti, ui = haps(i)
            tx, ux = haps(x)
            tt = np.array([[eqf(ti[a], tx[b]) for b in range(2)] for a in range(2)], float)
            ut = np.zeros((2, 2, grid.size))
            tu = np.zeros((2, 2, grid.size))
            uu = np.zeros((2, 2, grid.size))
            for s_ in range(2):
                for h, w in ui[s_]:
                    for b in range(2):
                        ut[s_, b] += eqf(h, tx[b]) * w
                for h, w in ux[s_]:
                    for a in range(2):
                        tu[a, s_] += eqf(ti[a], h) * w
                for h, w in ui[s_]:
                    for s2 in range(2):
                        for h2, w2 in ux[s2]:
                            uu[s_, s2] += eqf(h, h2) * w * w2
            ci_, cx_ = cov[i][:, None], cov[x][None, :]
            out[q] += step * np.array([
                tt.sum(), (ut * ci_).sum(), (tu * cx_).sum(), (uu * ci_ * cx_).sum(),
                (tt * ci_).sum(), (tt * cx_).sum()])
    return out


def _implied(pop, ps, cm, names, step, keys, min_cm=0.0):
    """Per pair (keys) the six classes (cM) implied by the pass's own units (carrier posteriors)
    with true IBD (founder labels) in place of segments: what the pass must return given exact
    segments, computed without the join.  min_cm > 0: true IBD runs of at least min_cm between
    the carriers' real haplotypes (segments called at that threshold; finding F1)."""
    if min_cm > 0:
        return _implied_threshold(pop, ps, cm, names, step, keys, min_cm)
    anal = ps.ids.astype(np.int64)
    n = ps.n
    pidx = {p: q for q, p in enumerate(ps.ids.tolist())}
    I, X = keys // n, keys % n
    out = np.zeros((keys.size, 6))
    for ci, name in enumerate(names):
        grid = np.arange(step / 2, cm.length[name], step)
        T = _labels_on_grid(pop, anal, ci, grid)
        u = G._build_units(cm, name, pidx, n)
        F = int(T.max()) + 1
        acc = {}
        for j in range(u.H.size):
            p, k = divmod(int(u.unit[j]), _NK)
            a, b = np.searchsorted(grid, u.x0[j]), np.searchsorted(grid, u.x1[j])
            if b <= a:
                continue
            y = np.arange(a, b)
            t = (grid[y] - u.x0[j]) / max(u.x1[j] - u.x0[j], 1e-12)
            h = int(u.H[j])
            acc.setdefault((p, k // 2), []).append(
                (y * F + T[h // 2, h % 2, y], u.v0[j] + (u.v1[j] - u.v0[j]) * t))
        W = {}
        for key, lst in acc.items():
            kk = np.concatenate([x for x, _ in lst])
            uk, inv = np.unique(kk, return_inverse=True)
            W[key] = (uk, np.bincount(inv.ravel(), weights=np.concatenate([v for _, v in lst])))

        def dot(a, b):
            if a not in W or b not in W:
                return 0.0
            _, ia, ib = np.intersect1d(W[a][0], W[b][0], return_indices=True)
            return float((W[a][1][ia] * W[b][1][ib]).sum()) * step
        for q, (i, x) in enumerate(zip(I.tolist(), X.tolist())):
            out[q] += [dot((i, 0), (x, 0)), dot((i, 1), (x, 0)), dot((i, 0), (x, 1)),
                       dot((i, 1), (x, 1)), dot((i, 2), (x, 0)), dot((i, 0), (x, 2))]
    return out


def _implied_threshold(pop, ps, cm, names, step, keys, min_cm):
    anal = ps.ids.astype(np.int64)
    n = ps.n
    pidx = {p: q for q, p in enumerate(ps.ids.tolist())}
    I, X = keys // n, keys % n
    want = set(np.r_[I, X].tolist())
    out = np.zeros((keys.size, 6))
    mp = int(round(min_cm / step))
    for ci, name in enumerate(names):
        grid = np.arange(step / 2, cm.length[name], step)
        T = _labels_on_grid(pop, anal, ci, grid)
        u = G._build_units(cm, name, pidx, n)
        W = {}                                   # (person, class) -> {haplotype: weights (G,)}
        for j in range(u.H.size):
            p, k = divmod(int(u.unit[j]), _NK)
            if p not in want:
                continue
            a, b = np.searchsorted(grid, u.x0[j]), np.searchsorted(grid, u.x1[j])
            if b <= a:
                continue
            y = np.arange(a, b)
            t = (grid[y] - u.x0[j]) / max(u.x1[j] - u.x0[j], 1e-12)
            arr = W.setdefault((p, k // 2), {}).setdefault(int(u.H[j]), np.zeros(grid.size))
            arr[y] += u.v0[j] + (u.v1[j] - u.v0[j]) * t
        cache = {}

        def eqf(h1, h2):
            key = (min(h1, h2), max(h1, h2))
            if key not in cache:
                cache[key] = _runs_at_least(T[h1 // 2, h1 % 2] == T[h2 // 2, h2 % 2], mp)
            return cache[key]

        def dot(a, b):
            if a not in W or b not in W:
                return 0.0
            return step * sum(float((w1 * w2 * eqf(h1, h2)).sum())
                              for h1, w1 in W[a].items() for h2, w2 in W[b].items())
        for q, (i, x) in enumerate(zip(I.tolist(), X.tolist())):
            out[q] += [dot((i, 0), (x, 0)), dot((i, 1), (x, 0)), dot((i, 0), (x, 1)),
                       dot((i, 1), (x, 1)), dot((i, 2), (x, 0)), dot((i, 0), (x, 2))]
    return out


def test_pass_at_a_threshold(psgs_path):
    """Finding F1: segments called at 4 cM.  The pass on them equals the threshold-aware
    implied classes (runs of shared label of at least 4 cM between the carriers' real
    haplotypes) for nearly every pair in different windows (the rest at the threshold's edge
    on the truth's 0.02 cM grid), and D_TT the threshold-aware truth; the helpers at 0 cM give
    the earlier values, and at 4 cM never more."""
    from popstatgensim.cohort.relatedness import ibd_segments_among
    from falconer.ped_impute.segments import SegmentIndex
    pop, fam, ids, segs, names, cm, ps = psgs_path
    gidx = ps.ids.astype(np.int64)
    hs = ibd_segments_among(pop, gidx, min_cm=4.0)
    tab = dict(id1=hs.i.astype(str), id2=hs.j.astype(str), hap1=hs.hap_i.astype(int),
               hap2=hs.hap_j.astype(int), chrom=np.array(names)[hs.chrom],
               start_cm=hs.start_cm, end_cm=hs.end_cm)
    p4 = G.segment_pass(cm, SegmentIndex(tab))
    step = 0.02
    cw = p4.window > 0
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(np.flatnonzero(~cw), min(150, int((~cw).sum())), replace=False))
    keys = p4.keys[pick]
    got = p4.sums.sum(2)[pick]
    imp4 = _implied(pop, p4, cm, names, step, keys, min_cm=4.0)
    imp0 = _implied(pop, p4, cm, names, step, keys)
    assert np.all(imp4 <= imp0 + 1e-9)
    close = np.abs(got - imp4).max(1) < 0.1
    assert close.mean() > 0.95, np.abs(got - imp4).max(0)
    tru4 = _truth(pop, p4, cm, names, step, keys, full=False, min_cm=4.0)
    assert (np.abs(got[:, 0] - tru4[:, 0]) < 0.1).mean() > 0.95
    # with min_cm 0 the threshold-aware helpers are the plain ones
    k2 = keys[:20]
    assert np.allclose(_implied_threshold(pop, p4, cm, names, step, k2, 0.0), imp0[:20], atol=1e-9)
    assert np.allclose(_truth_threshold(pop, p4, cm, names, step, k2, False, 0.0),
                       _truth(pop, p4, cm, names, step, k2, full=False), atol=1e-9)


def test_pass_equals_truth(psgs_path):
    """Design 6.1: true segments, transmissions hidden.

    * Pairs in different windows: every class equals the value implied by the carrier maps
      with true IBD (up to the 0.02 cM grid of the truth), so the pass is exact given the
      maps; D_TT equals the truth itself (a person's own two haplotypes carry its two
      transmitted alleles).  The untransmitted classes equal the truth where the chain's
      carrier posterior is sharp; where it is diffuse (which relative carries an allele) they
      are posterior means, unbiased on average (checked loosely here; validation measures it).
    * Full siblings (one window): D_TT equals the truth over the whole genome; the
      untransmitted classes are the window's posterior means, equal to the truth for nearly
      every sibship (not where the parents are related and the window cannot tell their
      haplotypes apart).
    * The contrast terms (TcT, TTc) equal the truth for people whose map knows which of their
      own haplotypes came from which parent; elsewhere they are posterior means (linear, so
      the expected contrast given the data)."""
    pop, fam, ids, segs, names, cm, ps = psgs_path
    step = 0.02
    cw = ps.window > 0
    got = ps.sums.sum(2)
    assert (~cw).sum() > 50 and cw.sum() > 20
    imp = _implied(pop, ps, cm, names, step, ps.keys[~cw])
    d = np.abs(got[~cw] - imp)
    assert d.max() < 0.1, d.max(axis=0)
    tru = _truth(pop, ps, cm, names, step, ps.keys[~cw], full=False)
    dt = np.abs(got[~cw] - tru)
    assert dt[:, 0].max() < 0.1, dt.max(axis=0)
    # the contrast terms equal the truth where the map knows which of i's own haplotypes
    # came from which parent; where it does not (q 1/2 on each), they are posterior means
    res = _sides_resolved(cm, ps)
    ok = res[ps.i[~cw]] & res[ps.x[~cw]]
    assert ok.mean() > 0.5 and dt[ok][:, [4, 5]].max() < 0.1, dt[ok].max(axis=0)
    e = (imp - tru)[:, 1:4].sum(1)
    assert abs(e.mean()) < 0.2 * tru[:, 1:4].sum(1).mean()
    sib = cw & (ps.sibship[ps.i] == ps.sibship[ps.x])
    assert sib.sum() > 10
    trw = _truth(pop, ps, cm, names, step, ps.keys[sib], full=True)
    dw = got[sib, :4] - trw[:, :4]
    assert np.abs(dw[:, 0]).max() < 0.1
    # the untransmitted classes of siblings are the window's posterior means: exact for nearly
    # every sibship, diffuse in a few windows where the parents are related (inbreeding)
    assert (np.abs(dw).max(1) < 0.1).mean() > 0.9
    assert np.abs(dw[:, 1:].mean(0)).max() < 0.05 * trw[:, 1:4].mean()


def test_coverage_shares(psgs_path):
    """Covered shares against design section 3: with a genotyped parent each, both
    untransmitted haplotypes covered for certain; singletons none."""
    pop, fam, ids, segs, names, cm, ps = psgs_path
    pe = ps.people()
    cp = fam.couples()
    gen = np.asarray(fam.genotyped)
    pos = {p: q for q, p in enumerate(ps.ids.tolist())}
    both = [pos[str(ids[k])] for c in range(cp.mother.size) for k in cp.children_of(c).tolist()
            if gen[k] and gen[cp.mother[c]] and gen[cp.father[c]] and str(ids[k]) in pos]
    if both:
        assert np.median(pe['coverage_certain'][both]) > 0.95
    no_parents = [q for q, p in enumerate(ps.ids.tolist()) if p not in cm.couple_of]
    assert np.all(pe['coverage'][no_parents] == 0)
    # certain stretches have posterior at least 1 - certain_tol (0.01), so the certain share
    # is at most the expected share over 0.99
    assert np.all(pe['coverage_certain'] <= pe['coverage'] / 0.99 + 1e-9)
    # counted on the parental sum (decision D1) it is at least the per-role figure (up to the
    # tolerance of two near-certain sides).  For people with one genotyped full sibling and
    # both parents latent it recovers much of the gap to the expected coverage: the count of
    # covered untransmitted alleles is known where the sibling covers, whichever parent's they
    # are (equal to the expected coverage when siblings are the only cover, as in
    # test_transmission_carriers.test_parental_sum_coverage_one_sibling; here, a small inbred
    # population, other relatives add partial cover)
    assert ps.certain_sum is not None
    assert np.all(pe['coverage_certain'] >= pe['coverage_certain_role'] - 0.02)
    sibs = [pos[str(ids[k])] for c in range(cp.mother.size) for k in cp.children_of(c).tolist()
            if gen[k] and not gen[cp.mother[c]] and not gen[cp.father[c]] and str(ids[k]) in pos
            and int(gen[cp.children_of(c)].sum()) == 2]
    if len(sibs) >= 10:
        cc, ce, cr = (np.mean(pe[k][sibs]) for k in ('coverage_certain', 'coverage',
                                                     'coverage_certain_role'))
        assert cr < cc <= ce + 1e-9 and cc - cr > 0.25 * (ce - cr), (cc, ce, cr)


def test_by_chrom_sums_to_whole(psgs_path):
    pop, fam, ids, segs, names, cm, ps = psgs_path
    parts = G.segment_pass(cm, segs, by_chrom=True)
    back = G.combine(list(parts.values()))
    assert np.array_equal(back.keys, ps.keys)
    assert np.allclose(back.sums, ps.sums) and np.allclose(back.window, ps.window)


def test_focal_pass_keeps_analysis_pairs_exactly(psgs_path, tmp_path):
    pop, fam, ids, segs, names, cm, ps = psgs_path
    people = G.people_table(cm)
    pe = ps.people()
    for k in ('coverage', 'coverage_certain', 'mapped'):
        assert np.allclose(people[k], pe[k])
    foc = G.select_focal(people)
    assert 0 < foc.sum() < foc.size
    pf = G.segment_pass(cm, segs, focal=foc)
    want = foc[ps.i] | foc[ps.x]
    assert np.array_equal(pf.keys, ps.keys[want])
    assert np.allclose(pf.sums, ps.sums[want]) and np.allclose(pf.window, ps.window[want])
    assert pf.diagnostics['rows'] <= ps.diagnostics['rows']
    back = G.combine(list(G.segment_pass(cm, segs, focal=foc, by_chrom=True).values()))
    assert np.array_equal(back.keys, pf.keys) and np.array_equal(back.focal, foc)
    pf.save(tmp_path / 'f.npz')
    assert np.array_equal(G.PairSums.load(tmp_path / 'f.npz').focal, foc)
    # the calibration's pair universe and the assembled analysis pairs agree with the full pass
    cal_f = G.calibrate_fill(pf, n_blocks=20)
    nf = int((~foc).sum())
    assert cal_f.n_pairs == ps.n * (ps.n - 1) // 2 - nf * (nf - 1) // 2
    Rf = G.assemble(pf, fill='none', output='dense')
    R = G.assemble(ps, fill='none', focal=foc, output='dense')
    assert np.isclose(Rf.k0, R.k0)
    an = foc[:, None] | foc[None, :]
    assert np.allclose(Rf.R_pp[an], R.R_pp[an]) and np.allclose(Rf.R_op[an], R.R_op[an])
    assert np.isnan(Rf.R_pp[np.ix_(~foc, ~foc)][~np.eye(nf, dtype=bool)]).all()


def test_pair_table_feeds_the_fit_path(psgs_path):
    """The pair table, person arrays and assembled sparse matrices go straight into
    falconer.rdr_ibd (fit_classes, fit_contrast) and falconer.rdr.fit (sparse, HE)."""
    from falconer import rdr, rdr_ibd
    from falconer.he_pairs import table_regressors
    pop, fam, ids, segs, names, cm, ps = psgs_path
    tab, pe = ps.table(), ps.people()
    assert np.all(tab['i'] < tab['x']) and np.unique(ps.keys).size == ps.keys.size
    reg = table_regressors(tab['i'], tab['x'], {k: tab[k] for k in rdr_ibd.CLASS_COLUMNS})
    assert set(reg) == set(rdr_ibd.CLASS_COLUMNS)
    y = np.random.default_rng(0).normal(size=ps.n)
    cov = pe['coverage_certain']
    rc = rdr_ibd.fit_classes(tab, y, coverage=cov, sibship=ps.sibship)
    assert np.isfinite(rc.get('var', 'o').estimate) and rc.n_pairs > 0
    rk = rdr_ibd.fit_contrast(tab, y, coverage=cov, sibship=ps.sibship, family=ps.sibship,
                              min_sib_pairs=10, n_blocks=20)
    assert np.isfinite(rk.slope) and rk.diagnostics['n_table_rows'] == tab['i'].size
    R = G.assemble(ps, fill='none', focal=G.select_focal(pe))
    fit = rdr.fit([R.R_oo, R.R_pp, R.R_op], y, method='he', n_blocks=20)
    assert np.isfinite(fit.v_direct) and np.isfinite(fit.v_nondirect)


def test_mask_pass_and_masked_fill(psgs_path):
    """Coverage masking: the masked sides lose their coverage and nothing else does; D_TT and
    the pairs without a masked member are untouched and the U classes only shrink; the masked
    fill's regression runs on the class fit's pairs and blocks, and fit_classes takes its fill
    as a ClassMap (with g's delete-one-block values in the map's SE)."""
    from falconer import rdr_ibd
    pop, fam, ids, segs, names, cm, ps = psgs_path
    pe = ps.people()
    mp = G.mask_pass(cm, segs, pe, share=0.6, seed=3)
    m = mp.mask
    assert m.any() and not (m[:, 0] & m[:, 1]).any()
    cs = np.stack([pe['coverage_side0'], pe['coverage_side1']], 1)
    assert np.all(cs[m] >= mp.min_side)
    pm = mp.ps.people()
    cm_ = np.stack([pm['coverage_side0'], pm['coverage_side1']], 1)
    assert np.allclose(cm_[m], 0.0, atol=1e-12)
    assert np.allclose(cm_[~m], cs[~m], rtol=1e-10, atol=1e-12)
    mk = m.any(1)
    assert np.all(mk[mp.ps.i] | mk[mp.ps.x])
    full = ps.classes()
    pos = np.searchsorted(ps.keys, mp.ps.keys)
    assert np.array_equal(ps.keys[pos], mp.ps.keys)
    Dm = mp.ps.classes()
    assert np.allclose(Dm[:, 0], full[pos, 0], rtol=1e-10, atol=1e-14)
    assert np.all(Dm[:, 1:4] <= full[pos, 1:4] + 1e-12)
    assert (Dm[:, 1:4].sum() < full[pos, 1:4].sum() - 1e-9)
    # pairs without a masked member: the same as a pass of the full maps (masking is local)
    foc = G.select_focal(pe, 'expected', 0.3)
    mf = G.masked_fill(ps, mp, focal=foc, n_blocks=20, min_pairs=5)
    assert mf.g.size == len(mf.names) and np.all(np.isfinite(mf.g)) and np.all(np.isfinite(mf.g_se))
    assert mf.g_loo.shape[1] == mf.g.size and mf.n_masked == int(mk.sum())
    y = np.random.default_rng(0).normal(size=ps.n)
    tab = ps.table()
    r = rdr_ibd.fit_classes(tab, y, focal=foc, sibship=ps.sibship, calibration=mf, n_blocks=20)
    assert r.map_kind == 'he' and np.all(np.isfinite(r.v)) and np.all(np.isfinite(r.v_se))
    assert r.diagnostics['map_calibration_blocks'] == mf.g_loo.shape[0]
    # the fill adds hidden parts only where exposure is hidden
    H = mf.hidden()
    assert np.isfinite(H).all()
    full_x = (mf.e[:, 0] + mf.e[:, 1]) >= 2 - 1e-12
    assert np.allclose(H[full_x, 0], 0.0) and np.allclose(H[mf.e[:, 2] >= 1 - 1e-12, 1], 0.0)


def _phenotype(pop, names, length, seed=0, gamma=0.5, h=0.5):
    """y = g + gamma (g_mother + g_father) + e, g a sum of random effects of the founder
    haplotype labels on a 1 cM grid (an IBD-based genetic value; founders' parents count 0)."""
    rng = np.random.default_rng(seed)
    ind = pop.individuals
    N = len(np.asarray(ind.mother))
    g = np.zeros(N)
    for ci, name in enumerate(names):
        grid = np.arange(0.5, length[name], 1.0)
        lab = _labels_on_grid(pop, np.arange(N), ci, grid)
        eff = rng.normal(size=(int(lab.max()) + 1, grid.size))
        g += eff[lab, np.arange(grid.size)].sum(axis=(1, 2))
    g /= g.std()
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    par = np.where(mo >= 0, g[np.maximum(mo, 0)], 0.0) + np.where(fa >= 0, g[np.maximum(fa, 0)], 0.0)
    gen = g + gamma * par
    return gen / gen.std() * np.sqrt(h) + rng.normal(0, np.sqrt(1 - h), N)


def test_end_to_end(psgs_path):
    """The whole chain on a popstatgensim cohort, as validation runs it:

        cm  = G.trace_cohort(fam, segs, maps, labels, ids=ids, opts=opts)   # (the fixture)
        ps  = G.segment_pass(cm, segs)
        pe  = ps.people();  tab = ps.table()
        foc = G.select_focal(pe)                                 # certain coverage >= 1/2
        cal = G.calibrate_fill(ps)
        R   = G.assemble(ps, fill='calibrated', calibration=cal, focal=foc, output='sparse')
        mats, lr = R.rdr_inputs()                                # [R_oo, R_pp, R_op], low-rank
        cls = rdr_ibd.fit_classes(tab, y, focal=foc, sibship=ps.sibship, k0=R.k0,
                                  n_blocks=B)                    # window pairs left out
        con = rdr_ibd.fit_contrast(tab, y, coverage=pe['coverage_certain'], focal=foc,
                                   sibship=ps.sibship, k0=R.k0, n_blocks=B)
        fil = rdr.fit(mats, y, method='he', grm_names=['o', 'p', 'op'], low_rank=lr,
                      pairs=foc, groups=ps.sibship, blocks='hash', n_blocks=B)
        r   = rdr_ibd.direct_population_correlation(con, fil)

    The cohort is too small for the estimates to mean anything (232 genotyped); this checks
    the plumbing and the exactness of the low-rank part, not bias (validation's job)."""
    from falconer import rdr, rdr_ibd
    pop, fam, ids, segs, names, cm, ps = psgs_path
    B = 20
    pe, tab = ps.people(), ps.table()
    foc = G.select_focal(pe)
    cal = G.calibrate_fill(ps, n_blocks=B)
    assert np.isfinite(cal.mu) and cal.holdout_share > 0
    R = G.assemble(ps, fill='calibrated', calibration=cal, focal=foc, output='sparse')
    mats, lr = R.rdr_inputs()
    assert lr[0] is not None and lr[2] is not None
    yall = _phenotype(pop, names, cm.length)
    y = yall[ps.ids.astype(np.int64)]
    cls = rdr_ibd.fit_classes(tab, y, focal=foc, sibship=ps.sibship, k0=R.k0, n_blocks=B)
    assert np.all(np.isfinite(cls.v)) and np.all(np.isfinite(cls.v_se))
    con = rdr_ibd.fit_contrast(tab, y, coverage=pe['coverage_certain'], focal=foc,
                               sibship=ps.sibship, k0=R.k0, n_blocks=B, min_sib_pairs=20)
    assert np.isfinite(con.slope) and np.isfinite(con.v_o)
    nwin = int(((tab['window'] > 0) & (foc[tab['i']] | foc[tab['x']])
                & (ps.sibship[tab['i']] != ps.sibship[tab['x']])).sum())
    con_all = rdr_ibd.fit_contrast(tab, y, coverage=pe['coverage_certain'], focal=foc,
                                   sibship=ps.sibship, k0=R.k0, n_blocks=B, min_sib_pairs=20,
                                   max_window=None)
    assert con_all.n_pairs - con.n_pairs == nwin > 0
    fil = rdr.fit(mats, y, method='he', grm_names=['o', 'p', 'op'], low_rank=lr, pairs=foc,
                  groups=ps.sibship, blocks='hash', n_blocks=B)
    assert np.isfinite(fil.v_direct) and np.isfinite(fil.v_nondirect)
    # the low-rank part solved exactly: with the mean fill (one value per coverage pair, no
    # per-pair w) the dense filled matrices, uncentered, give the same fit
    from falconer.he_pairs import fit_pairs
    Rm = G.assemble(ps, fill='mean', focal=foc, output='sparse')
    Dm = G.assemble(ps, fill='mean', focal=foc, output='dense')
    s0 = 1 - Dm.k0
    off = ~np.eye(ps.n, dtype=bool)
    dense = []
    for M, c0 in zip((Dm.R_oo, Dm.R_pp, Dm.R_op), (2 * Dm.k0, 4 * Dm.k0, 4 * Dm.k0)):
        M = M.copy()
        M[off] += c0 / s0
        dense.append(M)
    mats_m, lr_m = Rm.rdr_inputs()
    kw = dict(pairs=foc, groups=ps.sibship, blocks='hash', n_blocks=B, n_probes=0)
    fd = fit_pairs(dense, y, **kw)
    fs = fit_pairs(mats_m, y, low_rank=lr_m, **kw)
    assert np.allclose(fd.estimates, fs.estimates, rtol=1e-8, atol=1e-12)
    assert np.allclose(fd.loo, fs.loo, rtol=1e-8, atol=1e-12)
    assert np.allclose(fd.cov_sandwich, fs.cov_sandwich, rtol=1e-6, atol=1e-14)
    r = rdr_ibd.direct_population_correlation(con, fil)
    assert r.n_blocks == B and (np.isfinite(r.r) or r.v_o <= 0 or r.var_pop <= 0)


def test_indicators(psgs_path):
    pop, fam, ids, segs, names, cm, ps = psgs_path
    ind = G.indicators(fam, ps.ids, ids=ids)
    S, M = ind['sibling'], ind['mate_pair']
    assert (S != S.T).nnz == 0 and S.diagonal().sum() == 0
    i, x = S.nonzero()
    assert np.all(ps.sibship[i] == ps.sibship[x])
    # mate pairs are exactly the couples with both parents analysis people (in a small
    # random-mating population some mates are siblings, so sibship labels cannot tell)
    cp = fam.couples()
    pos = {p: q for q, p in enumerate(ps.ids.tolist())}
    want = {tuple(sorted((pos[str(ids[m])], pos[str(ids[f])])))
            for m, f in zip(cp.mother.tolist(), cp.father.tolist())
            if str(ids[m]) in pos and str(ids[f]) in pos}
    i, x = sps.triu(M).nonzero()
    assert set(zip(i.tolist(), x.tolist())) == want and len(want) > 0
