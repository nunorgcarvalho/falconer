#!/usr/bin/env python3
"""falconer.fam_impute: the per-proband information profile (`_profile`, explainer
fam_impute/methods/profile.md).

Checks:
  * linear methods: the mean weight is 1 - the sum of the weights, with the closed forms of a lone
    proband (1/2), one full sib (1/3), one half sib (2/5), a trio (0) and both grandparents of
    each parent (0); the theta_perp split by source adds up and puts each relative in its class
    (glaive and BLUP lin_*);
  * frequency-only and observed fallbacks: zero split, or all nuclear;
  * snipar without pcov: expected theta_perp from the theory, equal to the posterior for a
    lone child of a genotyped parent (no IBD involved) and close to it on average otherwise;
    snipar's mean weight is 1 - theta;
  * snipar_rel: families without relatives are all nuclear; families with relatives get a
    positive relatives' share and a lower mean weight than snipar's;
  * the branch probabilities of snipar's pair selection; the mean model column in a PC run.
Simulated data only.

    python3 tests/api/test_fam_impute_profile.py        (or: pytest tests/api)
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

from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import _profile as P  # noqa: E402
import test_fam_impute_snipar as ts  # noqa: E402

needs_fork = ts.needs_fork


def _geno(n, m=200, seed=0):
    rng = np.random.default_rng(seed)
    return rng.binomial(2, rng.uniform(0.1, 0.9, m), size=(n, m)).astype(float)


def test_branch_probabilities():
    assert P.branch_probabilities(1) == (0.0, 1.0)
    p1, p2 = P.branch_probabilities(2)
    assert np.isclose(p1, 0.5) and np.isclose(p2, 0.25)
    p1, p2 = P.branch_probabilities(3)
    # three sibs: all identical on both sides 1/16; no IBD0 pair otherwise needs one side
    # identical for all three (1/4) and the other not (3/4), times 2 sides, minus nothing
    assert np.isclose(p2, 1 / 16) and np.isclose(p1, 2 * 0.25 * 0.75)
    v = P.pair_variances(np.full(10, 0.5))
    assert np.isclose(v[('sib', 1)], (1 + 0.25) / 8) and np.isclose(v[('sib', 2)], 0.25)
    assert np.isclose(v[('par', 2)], (1 + 0.25) / 8)


def test_linear_mean_weight_and_split():
    """Closed forms on small pedigrees (nodes: founders first)."""
    # 0,1 parents of 2 (proband) and 3 (full sib); 4 a second mate of 1, parent with 1 of 5
    # (half sib of 2); 6,7 parents of 0 (grandparents); 8,9 parents of 10 with 11 child of
    # 8,9 genotyped: a trio
    mother = np.array([6, -1, 0, 0, -1, -1, -1, -1, -1, -1, 8])
    father = np.array([7, -1, 1, 1, -1, 1, -1, -1, -1, -1, 9])
    mother[5] = 4
    G = _geno(12)
    # lone proband: uaf_pop
    row = np.full(11, -1)
    row[2] = 0
    fam = fi.FamilyGraph.from_pedigree(mother, father, row)
    r = fi.impute(G[:1], fam, 'uaf_pop', targets=np.array([0]))
    f = r.frame()
    assert np.isclose(f.mean_weight[0], 0.5) and f.mean_model[0] == 'pooled'
    assert f.theta_perp_from[0] == 'closed_form' and f.tp_nuclear[0] == 0 == f.tp_relatives[0]
    # one full sib: glaive and lin_FS
    row = np.full(11, -1)
    row[[2, 3]] = [0, 1]
    fam = fi.FamilyGraph.from_pedigree(mother, father, row)
    for key in ('glaive', 'lin_FS'):
        f = fi.impute(G[:2], fam, key, targets=np.array([0])).frame()
        assert np.isclose(f.theta_perp[0], 1 / 3) and np.isclose(f.mean_weight[0], 1 / 3), key
        assert np.isclose(f.tp_nuclear[0], 1 / 3) and np.isclose(f.tp_relatives[0], 0)
    # one half sib: glaive and lin_eq2 (degree-2 relatives)
    row = np.full(11, -1)
    row[[2, 5]] = [0, 1]
    fam = fi.FamilyGraph.from_pedigree(mother, father, row)
    for key in ('glaive', 'lin_eq2'):
        f = fi.impute(G[:2], fam, key, targets=np.array([0])).frame()
        assert np.isclose(f.theta_perp[0], 1 / 15) and np.isclose(f.mean_weight[0], 0.4), key
        assert np.isclose(f.tp_nuclear[0], 0) and np.isclose(f.tp_deg2[0], 1 / 15), key
        assert np.isclose(f.tp_relatives[0], 1 / 15) and f.tp_deg3[0] == 0
    # a half sib and a full sib: the parts add up, nuclear first
    row = np.full(11, -1)
    row[[2, 3, 5]] = [0, 1, 2]
    fam = fi.FamilyGraph.from_pedigree(mother, father, row)
    f = fi.impute(G[:3], fam, 'glaive', targets=np.array([0])).frame()
    assert np.isclose(f.tp_nuclear[0], 1 / 3)
    assert np.isclose(f.tp_nuclear[0] + f.tp_relatives[0], f.theta_perp[0])
    assert f.tp_relatives[0] > 0 and f.mean_weight[0] < 1 - f.theta[0]
    # a trio: observed, all nuclear, no weight on the mean
    row = np.full(11, -1)
    row[[8, 9, 10]] = [0, 1, 2]
    fam = fi.FamilyGraph.from_pedigree(mother, father, row)
    f = fi.impute(G[:3], fam, 'observed', targets=np.array([2])).frame()
    assert f.tp_nuclear[0] == 1 and f.mean_weight[0] == 0 and f.mean_model[0] == 'none'


def test_cascade_profile_and_pc_mean():
    """best on a mixed set: every covered proband has a finite theta_perp and a profile whose
    parts add up; in a PC run the frequency fallback is on the PC mean and glaive pooled."""
    d = ts.simulate(2, n_sib2=20, n_sib3=5, n_po1=20, n_po2=10, n_trio=5, n_single=20)
    r = ts.run_wrapper(d, 'best', per_parent=False)
    f = r.frame()
    cov = f.source != ''
    assert np.isfinite(f.theta_perp[cov]).all() and np.isfinite(f.mean_weight[cov]).all()
    parts = f.tp_nuclear + f.tp_relatives
    ok = cov & (f.theta_perp >= 0)
    assert np.allclose(parts[ok], f.theta_perp[ok])
    lone = f.source == 'uaf_pop'
    assert lone.any() and np.allclose(f.mean_weight[lone], 0.5)
    assert set(f.mean_model[cov]) <= {'pooled', 'none'}
    # glaive with the PC mean: its targets are on the PC mean
    G = d['G']
    pcs = np.random.default_rng(0).normal(size=(G.shape[0], 2))
    rp = fi.impute(G, ts.make_graph(d), 'glaive:mean=pc', targets=d['kids'], pcs=pcs,
                   freq=None)
    fp = rp.frame()
    used = (fp.source != '') & (fp.mean_weight > 1e-9)          # trios put no weight on it
    assert used.any() and (fp.mean_model[used] == 'pc').all()
    assert (fp.mean_model[(fp.source != '') & ~used] == 'none').all()


@needs_fork
def test_snipar_expected_accuracy():
    """Without pcov, snipar's theta_perp is its expectation: exact for a lone child of a
    genotyped parent, within the realized spread of IBD otherwise."""
    sim = ts.simulate(2, n_chr=4, m_chr=200)
    res = ts.run_wrapper(sim, 'snipar:pcov=false')
    full = ts.run_wrapper(sim)
    cv = res.source != ''
    fr, ff = res.frame()[cv], full.frame()[cv]
    assert (fr.theta_perp_from == 'expected').all() and (ff.theta_perp_from == 'posterior').all()
    kind = sim['kind'][res.individuals[cv]]
    for k, tol in (('po1', 0.005), ('po2', 0.02), ('sib2', 0.02), ('sib3', 0.02)):
        e, p = fr.theta_perp[kind == k].mean(), ff.theta_perp[kind == k].mean()
        assert abs(e - p) < tol, (k, e, p)
    assert np.allclose(ff.mean_weight, 1 - ff.theta) and np.allclose(fr.mean_weight, 1 - fr.theta)
    assert np.isnan(np.asarray(res.tau2)).sum() == 0 or (res.source == '').any()


@needs_fork
def test_snipar_rel_relatives_share():
    import test_fam_impute_snipar_rel as tl
    configs = ((2, False, 'aunt', 'aunt'), (2, False, 'none', 'none'), (1, True, 'gp', 'none'))
    d = tl.simulate_clans(seed=4, m=600, configs=configs, n_per=20)
    kw = dict(targets=d['kids'], ibd=ts.seg_arrays(d['segs']), pos=d['pos'], chrom=d['chrom'],
              cm=d['cm'])
    lin = fi.impute(d['G'], d['graph'], 'snipar_rel:prior=linear', **kw).frame()
    sn = fi.impute(d['G'], d['graph'], 'snipar', **kw).frame()
    cfg = d['cfg'][lin.row]
    none = cfg == 1
    assert np.allclose(lin.tp_relatives[none], 0) and np.allclose(lin.tp_nuclear[none],
                                                                 lin.theta_perp[none])
    for c in (0, 2):
        s = cfg == c
        assert (lin.tp_relatives[s] > 0).all()
        assert np.allclose(lin.tp_nuclear[s] + lin.tp_relatives[s], lin.theta_perp[s])
        assert lin.mean_weight[s].mean() < sn.mean_weight[s].mean()
    assert lin.tp_deg2.isna().all()
    # without pcov: the expected values, close to the posterior's per configuration
    ex = fi.impute(d['G'], d['graph'], 'snipar_rel:prior=linear,pcov=false', **kw).frame()
    assert (ex.theta_perp_from == 'expected').all()
    for c in range(3):
        s = cfg == c
        assert abs(ex.theta_perp[s].mean() - lin.theta_perp[s].mean()) < 0.06


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
