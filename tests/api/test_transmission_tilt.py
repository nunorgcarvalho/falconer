#!/usr/bin/env python3
"""falconer.fam_impute.transmission, the kinship tilt of stage C (TM-4b; design
notes/fam_impute/descent_design.md sections 4.3 and 11.6, D-0082).

Checks:
  * reduction, nothing traced: with only the couple in the readout, its posterior is
    `snipar_rel`'s linear prior (the relatives-only Gaussian message, tilted) exactly, for a
    latent couple and for a one-parent family;
  * reduction with the children: on a window holding only the nuclear family (every relative
    of the parents is tier 3), the readout with the single-locus weights and the tilt equals
    snipar's likelihood times `snipar_rel`'s linear prior (`block_posterior`), cell by cell;
  * no double counting: a tier-3 cousin whose mother (a traced aunt) is conditioned on adds
    nothing; conditioning on the children changes nothing; without the traced kinship the
    cousin tilts;
  * pedImpute-style inputs: a point-mass degree posterior reproduces the pedigree's moments,
    and a mixture is the average of its components;
  * section 11.6 and calibration on a small simulation (a traced aunt, tier-3 cousins on both
    sides, an unrelated person): by relative class, the regression of the imputed mother and
    parental sum on the relative's genotype matches the true one with the tilt (kappa 1),
    is attenuated without it, and the imputed values are calibrated.
Simulated data only.

    python3 tests/api/test_transmission_tilt.py        (or: pytest tests/api)
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import falconer.fam_impute as fi  # noqa: E402
from falconer.fam_impute import transmission as T  # noqa: E402
from falconer.fam_impute._messages import message_plan  # noqa: E402
from falconer.fam_impute._snipar_lik import block_posterior, ParentPrior  # noqa: E402
from falconer.fam_impute._snipar_pcov import SniparFamilies, NAN_INT  # noqa: E402
from falconer.fam_impute.transmission._compile import _pair_code  # noqa: E402
from falconer.fam_impute.transmission._readout import read_configs, single_locus_weights  # noqa: E402
from falconer.fam_impute.transmission._states import StateSpace  # noqa: E402
from falconer.fam_impute.transmission._tilt import (TiltInput, kinship_tilt,  # noqa: E402
                                                    kinship_from_degrees, tier3_relatives)
from falconer.fam_impute.transmission._window import couple_window  # noqa: E402


# ---- simulation --------------------------------------------------------------------------------

def gene_drop(mother, father, b, rng, p=None):
    """Founder-allele labels (n, b, 2) dropped down a pedigree (parents precede children; allele
    0 from the mother, 1 from the father), allele values (n, b, 2) and frequencies (b,)."""
    mother, father = np.asarray(mother), np.asarray(father)
    n = mother.size
    if p is None:
        p = rng.uniform(0.05, 0.95, b)
    lab = np.zeros((n, b, 2), np.int64)
    nf = 0
    for v in range(n):
        for s, par in enumerate((mother[v], father[v])):
            if par < 0:
                lab[v, :, s] = nf + np.arange(b) * 0
                nf += 1
            else:
                pick = rng.integers(0, 2, b)
                lab[v, :, s] = lab[par, np.arange(b), pick]
    val = (rng.random((b, nf)) < p[:, None]).astype(float)       # (b, founder alleles)
    r = np.arange(b)[None, :]
    vals = np.stack([val[r, lab[:, :, 0]], val[r, lab[:, :, 1]]], axis=2)
    return lab, vals, p


def graph(mother, father, typed):
    typed = np.asarray(typed, bool)
    row = np.full(typed.size, -1, np.int64)
    row[typed] = np.arange(int(typed.sum()))
    return fi.FamilyGraph.from_pedigree(np.asarray(mother), np.asarray(father), row)


def window_readout_inputs(fam, couple, lab, G, constrain='all'):
    """(cp, gid, ids_obs, keys, W) of the couple's window at cap 3, with the single-locus
    weights given the true IBD codes of the window's pairs ('all', perfect tracing at one
    locus) or of the children's pairs only ('kids').  G (n_nodes, b) calls by node."""
    win = couple_window(fam, couple, 3)
    nodes = np.asarray(win['nodes'])
    gid = [str(v) for v in nodes.tolist()]
    cp = T.compile_pedigree(win['mother'], win['father'], genotyped=win['genotyped'],
                            targets=win['targets'], sex=win['sex'])
    sp = StateSpace(cp)
    ids_obs = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
    b = lab.shape[1]
    kids = set(str(k) for k in fam.couples().children_of(couple) if fam.genotyped[k])
    codes = np.full((b, sp.n_pairs), -1, np.int64)
    for q in range(sp.n_pairs):
        a, c = ids_obs[int(sp.pair_a[q])], ids_obs[int(sp.pair_b[q])]
        if constrain == 'kids' and not (a in kids and c in kids):
            continue
        A, B = lab[int(a)], lab[int(c)]
        codes[:, q] = [_pair_code(A[k], False, B[k], False) for k in range(b)]
    rowsu, inv = np.unique(codes, axis=0, return_inverse=True)
    keys, Wr = single_locus_weights(cp, gid, rowsu)
    return cp, nodes, ids_obs, keys, Wr[inv.ravel()]


# ---- reduction: nothing traced ---------------------------------------------------------------------

# aunt and cousin genotyped, latent grandparents, latent couple (2, 6), two genotyped kids
AUNT_COUSIN = ([-1, -1, 0, 0, -1, 3, -1, 2, 2], [-1, -1, 1, 1, -1, 4, -1, 6, 6],
               [0, 0, 0, 1, 0, 1, 0, 1, 1], (2, 6))
# genotyped grandparents of the mother, genotyped father: a one-parent family (2, 5)
GP_FATHER = ([-1, -1, 0, -1, -1, 3, 2], [-1, -1, 1, -1, -1, 4, 5],
             [1, 1, 0, 1, 1, 1, 1], (2, 5))


def _couple_index(fam, M, F):
    cp = fam.couples()
    return int(np.flatnonzero((cp.mother == M) & (cp.father == F))[0])


def test_nothing_traced_equals_snipar_rel_prior():
    """Only the couple in the readout: its law is snipar_rel's linear prior (kappa 0.7,
    missing calls filled), for a latent couple ('pair') and a one-parent family ('single')."""
    for mo, fa, typed, (M, F) in (AUNT_COUSIN, GP_FATHER):
        fam = graph(mo, fa, typed)
        rng = np.random.default_rng(3)
        b = 400
        lab, vals, p = gene_drop(mo, fa, b, rng)
        g = vals.sum(2)
        g[rng.random(g.shape) < 0.1] = np.nan
        c = _couple_index(fam, M, F)
        kids = set(fam.couples().children_of(c).tolist())
        gen = np.asarray(typed, bool)
        given = (bool(gen[M]), bool(gen[F]))
        rel = [v for v in np.flatnonzero(gen).tolist() if v not in kids and v not in (M, F)]
        tl = kinship_tilt(TiltInput.from_kinship(fam.kinship, M, F, rel, given=given), kappa=0.7)
        cond = [int(x) for x in tl.cond]
        lf = tl.log_factor(g[cond], p)
        # the readout's configuration: the couple only (a given parent as an unlabeled person)
        cls = []
        for v in (M, F):
            kind = ('obs', str(v), -1) if gen[v] else ('target', str(v), -1)
            cls += [(kind,), (kind,)]
        keys = [tuple(sorted(cls))]
        obs = [str(v) for v in (M, F) if gen[v]]
        Gobs = np.stack([g[int(x)] for x in obs]) if obs else np.zeros((0, b))
        r = read_configs(keys, np.ones((b, 1)), obs, Gobs, p, error=0.0, couple=(str(M), str(F)),
                         parent_tilt=lf, keep_calls=False)
        mp = message_plan(fam, [c], degree=None, kappa=0.7, missing='fill', max_relatives=None)
        rows = np.asarray(mp.rows)
        grow = np.full((rows.size, b), np.nan)
        for i, x in enumerate(rows.tolist()):
            grow[i] = g[int(fam.row_node[x])]
        pr = mp.priors(grow, 2 * p)
        k3 = np.arange(3.0)
        if mp.kind[0] == 'pair':
            law = pr.pair[0]
            em, ef = (law.sum(2) * k3).sum(1), (law.sum(1) * k3).sum(1)
            assert np.abs(r.mother - em).max() < 1e-10
            assert np.abs(r.father - ef).max() < 1e-10
            assert np.abs(tl.prior(g[cond], p) - law).max() < 1e-10
        else:
            assert mp.kind[0] == 'single' and given == (False, True)
            em = (pr.single[0] * k3).sum(1)
            assert np.abs(r.mother - em).max() < 1e-10
            ok = np.isfinite(g[F])
            assert np.abs(r.father[ok] - g[F][ok]).max() < 1e-10


# ---- reduction with the children ------------------------------------------------------------------

# the mother's first cousin (degree 4 from the children) and her child genotyped; nothing else
# within the window but the nuclear family.  Couple (5, 10), children 11 and 12.
COUSIN_ONLY = ([-1, -1, 0, 0, -1, 2, -1, 3, -1, 7, -1, 5, 5],
               [-1, -1, 1, 1, -1, 4, -1, 6, -1, 8, -1, 10, 10],
               [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1], (5, 10))


def test_children_and_tilt_equal_snipar_rel_linear():
    """Window = the nuclear family, relatives all tier 3: readout (children's IBD, single-locus
    weights) with the tilt equals block_posterior with snipar_rel's linear prior."""
    mo, fa, typed, (M, F) = COUSIN_ONLY
    fam = graph(mo, fa, typed)
    c = _couple_index(fam, M, F)
    win = couple_window(fam, c, 3)
    assert sorted(win['nodes'].tolist()) == [M, F, 11, 12], win['nodes']
    rng = np.random.default_rng(11)
    b = 500
    lab, vals, p = gene_drop(mo, fa, b, rng)
    g = vals.sum(2)
    g[rng.random(g.shape) < 0.05] = np.nan
    cp, nodes, ids_obs, keys, W = window_readout_inputs(fam, c, lab, g, 'kids')
    rel = tier3_relatives(fam, c, nodes)
    assert rel.tolist() == [7, 9]
    assert tier3_relatives(fam, c, nodes, max_relatives=1).tolist() == [7]
    tl = kinship_tilt(TiltInput.from_kinship(fam.kinship, M, F, rel), kappa=0.7)
    cond = [int(x) for x in tl.cond]
    G = np.stack([g[int(x)] for x in ids_obs])
    r = read_configs(keys, W, ids_obs, G, p, error=0.0, couple=(str(M), str(F)),
                     parent_tilt=tl.log_factor(g[cond], p))
    mp = message_plan(fam, [c], degree=None, kappa=0.7, missing='fill', max_relatives=None)
    grow = np.stack([g[int(fam.row_node[x])] for x in np.asarray(mp.rows).tolist()])
    pr = mp.priors(grow, 2 * p)
    kids = ['11', '12']
    Gs = np.stack([g[int(k)] for k in kids])
    Gs = np.where(np.isfinite(Gs), Gs, NAN_INT).astype(np.int8)
    fams = SniparFamilies([[0, 1]], [-1], kids)
    A, B = lab[11], lab[12]
    cnt = np.array([_pair_code(A[k], False, B[k], False) for k in range(b)])
    segs, k = [], 0
    while k < b:
        e = k
        while e + 1 < b and cnt[e + 1] == cnt[k]:
            e += 1
        segs.append([k, e, int(cnt[k])])
        k = e + 1
    lp = block_posterior(fams, Gs, None, {('11', '12'): segs}, np.arange(b),
                         prior=ParentPrior(joint=pr.pair[:1]), obs_is_mother=np.array([False]))
    ok = np.isfinite(lp.S[0])
    assert ok.mean() > 0.8
    for mine, ref in ((r.par_sum, lp.S[0]), (r.mother, lp.mother[0]), (r.father, lp.father[0]),
                      (r.par_var, lp.V[0])):
        err = np.abs(mine[ok] - ref[ok]).max()
        assert err < 1e-9, err


# ---- no double counting, and pedImpute-style inputs -----------------------------------------------

def test_traced_conditioning():
    """The aunt is traced, her child (a cousin of the mother) is tier 3: given the aunt the cousin
    carries nothing on the mother (W and J vanish); without the traced kinship she tilts.  Adding
    the children to the conditioning set changes nothing."""
    mo, fa, typed, (M, F) = AUNT_COUSIN
    fam = graph(mo, fa, typed)
    tl = kinship_tilt(TiltInput.from_kinship(fam.kinship, M, F, [5], traced=[3]))
    assert np.abs(tl.W).max() < 1e-12 and np.abs(tl.J).max() < 1e-12
    assert abs(tl.r2_rel[0]) < 1e-12
    tl0 = kinship_tilt(TiltInput.from_kinship(fam.kinship, M, F, [5]))
    assert np.abs(tl0.W).max() > 0.05 and tl0.J[0, 0] > 0
    # the children in T: same message (their information is independent of R given P)
    tlk = kinship_tilt(TiltInput.from_kinship(fam.kinship, M, F, [3, 5], traced=[7, 8]))
    tln = kinship_tilt(TiltInput.from_kinship(fam.kinship, M, F, [3, 5]))
    assert np.abs(tlk.J - tln.J).max() < 1e-10
    assert np.abs(tlk.W[:, tlk.n_traced:] - tln.W).max() < 1e-10
    assert np.abs(tlk.W[:, :tlk.n_traced]).max() < 1e-10


def test_posterior_inputs():
    """kinship_from_degrees: a degree-4 relative of the child on the mother's side has
    phi = 1/16 with the mother; a point-mass posterior gives the pedigree's message; a mixture
    of components is their average; a descendant of the child weighs zero."""
    mo, fa, typed, (M, F) = COUSIN_ONLY
    fam = graph(mo, fa, typed)
    ped = TiltInput.from_kinship(fam.kinship, M, F, [7])
    assert np.allclose(ped.phi_parents[0], [1 / 16, 0.0])              # first cousin of M
    assert abs(fam.kinship(np.array([7]), np.array([11]))[0] - 1 / 32) < 1e-12
    post = TiltInput.from_posterior(['7'], [{'degrees': {4: 1.0}, 'p_mother': 1.0}])
    assert np.allclose(post.phi_parents, ped.phi_parents)
    a, b_ = kinship_tilt(ped), kinship_tilt(post)
    assert np.allclose(a.W, b_.W) and np.allclose(a.J, b_.J)
    # traced moments pass through from_posterior as from_kinship
    mo2, fa2, typed2, (M2, F2) = AUNT_COUSIN
    fam2 = graph(mo2, fa2, typed2)
    k2 = TiltInput.from_kinship(fam2.kinship, M2, F2, [5], traced=[3])
    p2 = TiltInput.from_posterior(['5'], [k2.phi_parents[0]], k2.phi_rel, traced=['3'],
                                  phi_traced=k2.phi_traced,
                                  phi_traced_parents=k2.phi_traced_parents,
                                  phi_traced_rel=k2.phi_traced_rel)
    assert np.allclose(kinship_tilt(p2).W, kinship_tilt(k2).W)
    mix = TiltInput.from_posterior(['x'], [[(0.25, 0.125, 0.0), (0.75, 0.0, 0.0625)]])
    assert np.allclose(mix.phi_parents[0], [0.25 * 0.125, 0.75 * 0.0625])
    assert np.allclose(kinship_from_degrees({2: 1.0}, 0.5, p_descendant=1.0), 0.0)
    assert np.allclose(kinship_from_degrees({3: 0.5, 4: 0.5}, 0.0), [0.0, 0.5 / 8 + 0.5 / 16])


# ---- section 11.6 and calibration ----------------------------------------------------------------

# maternal side: great-grandparents 0, 1; grandmother 2 and great-aunt 3; their spouses 4, 5;
# mother 6, aunt 7 (genotyped, traced), the mother's first cousin 8 (tier 3) with spouse 9 and
# child 10 (tier 3).  Paternal side: 11, 12; grandfather 13, great-aunt 14; spouses 15, 16;
# father 17, the father's first cousin 18 (tier 3) with spouse 19 and child 20 (tier 3).
# 21 unrelated (genotyped); children 22, 23 of (6, 17), genotyped.
SIM = ([-1, -1, 0, 0, -1, -1, 2, 2, 3, -1, 8, -1, -1, 11, 11, -1, -1, 15, 14, -1, 19, -1, 6, 6],
       [-1, -1, 1, 1, -1, -1, 4, 4, 5, -1, 9, -1, -1, 12, 12, -1, -1, 13, 16, -1, 18, -1, 17, 17],
       [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1], (6, 17))
CLASSES = {'traced': [7], 'tier3': [8, 18, 10, 20], 'unrelated': [21], 'children': [22, 23]}


def simulate(reps=4, b=1500, kappas=(1.0,), seed=0, traced_kinship=True):
    """Truth and imputed couples over `reps` replicates of SIM: dict with per-SNP standardized
    arrays (reps * b,): 'g:<node>' relatives' genotypes, 'M', 'F', 'S' truth, and per tilt
    setting ('none' or kappa) the imputed 'M', 'F', 'S' and the posterior variances."""
    mo, fa, typed, (M, F) = SIM
    fam = graph(mo, fa, typed)
    c = _couple_index(fam, M, F)
    rng = np.random.default_rng(seed)
    out = {}

    def add(k, v):
        out.setdefault(k, []).append(v)
    for _ in range(reps):
        lab, vals, p = gene_drop(mo, fa, b, rng)
        g = vals.sum(2)
        cp, nodes, ids_obs, keys, W = window_readout_inputs(fam, c, lab, g, 'all')
        G = np.stack([g[int(x)] for x in ids_obs])
        rel = tier3_relatives(fam, c, nodes)
        assert sorted(rel.tolist()) == sorted(CLASSES['tier3']), rel
        trc = [int(x) for x in ids_obs] if traced_kinship else None
        inp = TiltInput.from_kinship(fam.kinship, M, F, rel, traced=trc)
        sd = np.sqrt(2 * p * (1 - p))
        for v in sum(CLASSES.values(), []):
            add('g:%d' % v, (g[v] - 2 * p) / sd)
        add('M', (g[M] - 2 * p) / sd)
        add('F', (g[F] - 2 * p) / sd)
        add('S', (g[M] + g[F] - 4 * p) / sd)
        settings = [('none', None)] + [(kp, kinship_tilt(inp, kappa=kp)) for kp in kappas]
        for name, tl in settings:
            lf = None if tl is None else tl.log_factor(g[[int(x) for x in tl.cond]], p)
            r = read_configs(keys, W, ids_obs, G, p, error=0.0, couple=(str(M), str(F)),
                             parent_tilt=lf)
            add('%s:M' % name, (r.mother - 2 * p) / sd)
            add('%s:F' % name, (r.father - 2 * p) / sd)
            add('%s:S' % name, (r.par_sum - 4 * p) / sd)
            add('%s:vM' % name, r.mother_var / sd ** 2)
            add('%s:vS' % name, r.par_var / sd ** 2)
    return {k: np.concatenate(v) for k, v in out.items()}


def regression_table(d, settings):
    """{(class, node, target): {'true': slope, setting: slope}}: the slope of the true and
    imputed target (M, F, S) on the relative's standardized genotype."""
    tab = {}
    for cls, vs in CLASSES.items():
        for v in vs:
            x = d['g:%d' % v]
            sxx = (x * x).sum()
            for tgt in ('M', 'F', 'S'):
                row = {'true': (d[tgt] * x).sum() / sxx}
                for s in settings:
                    row[s] = (d['%s:%s' % (s, tgt)] * x).sum() / sxx
                tab[(cls, v, tgt)] = row
    return tab


def calibration(d, setting):
    """Per target: slope of truth on imputed (1 if calibrated), mean squared error and mean
    posterior variance (equal if calibrated)."""
    out = {}
    for tgt, var in (('M', 'vM'), ('S', 'vS')):
        e = d['%s:%s' % (setting, tgt)]
        t = d[tgt]
        ec = e - e.mean()
        out[tgt] = dict(slope=float((ec * (t - t.mean())).sum() / (ec * ec).sum()),
                        mse=float(((t - e) ** 2).mean()),
                        post_var=float(d['%s:%s' % (setting, var)].mean()))
    return out


SIDE = {7: 'M', 8: 'M', 10: 'M', 18: 'F', 20: 'F'}     # the parent each relative is related to


def pooled(d, settings):
    """{class: {target: row}}: per relative class and target (M, F, S), the true slopes summed
    over the class's relatives with a nonzero expected covariance with the target (the
    target's side; both for S), and per setting the imputed slopes summed and their ratio."""
    out = {}
    for cls, vs in CLASSES.items():
        out[cls] = {}
        for tgt in ('M', 'F', 'S'):
            use = [v for v in vs if tgt == 'S' or SIDE.get(v, tgt) == tgt]
            num = {s: 0.0 for s in settings}
            den = 0.0
            for v in use:
                x = d['g:%d' % v]
                sxx = (x * x).sum()
                den += (d[tgt] * x).sum() / sxx
                for s in settings:
                    num[s] += (d['%s:%s' % (s, tgt)] * x).sum() / sxx
            row = {'true_slope_sum': den, 'n_relatives': len(use)}
            for s in settings:
                row['%s_slope_sum' % s] = num[s]
                row[str(s)] = num[s] / den if abs(den) > 1e-12 else float('nan')
            out[cls][tgt] = row
    return out


def test_section_11_6_regressions_and_calibration():
    """Section 11.6 by relative class: with the tilt (kappa 1, conditioned on the traced
    people) the imputed mother, father and parental sum reproduce the true regressions on the
    tier-3 relatives (pooled slope ratio near 1; about 0.54 to 0.79 without the tilt), and keep
    those on the traced aunt and the children; the unrelated person stays at zero; the imputed
    values are calibrated.  (kappa 0.7 gives ratios near 0.9: fam_impute/bench/tm4b_tilt.py.)"""
    d = simulate(reps=8, b=2000, kappas=(1.0,), seed=5)
    tab = pooled(d, ['none', 1.0])
    se = 1.0 / np.sqrt(d['M'].size)
    for tgt in ('M', 'F', 'S'):
        row = tab['tier3'][tgt]
        # pooled ratios over 8 seeds: 0.91 to 1.13 with the tilt (sampling error about 0.05);
        # 0.49 to 0.84 without
        assert 0.85 < row['1.0'] < 1.18, (tgt, row)
        assert row['none'] < (0.9 if tgt == 'S' else 0.8), (tgt, row)
        for cls in ('traced', 'children'):
            row = tab[cls][tgt]
            if row['true_slope_sum'] > 0.1:
                assert abs(row['1.0'] - 1.0) < 0.03, (cls, tgt, row)
        row = tab['unrelated'][tgt]
        assert abs(row['1.0_slope_sum']) < 4 * se, (tgt, row)
    for tgt, cal in calibration(d, 1.0).items():
        assert abs(cal['slope'] - 1.0) < 0.04, (tgt, cal)
        assert abs(cal['mse'] / cal['post_var'] - 1.0) < 0.05, (tgt, cal)


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)


def test_rare_snp_floor():
    """The variance floor (`maf_floor`): SNPs with MAF >= the floor are unchanged, and at a rare
    SNP a carrier first cousin no longer makes the heterozygous parent near certain (the
    unguarded Gaussian factor's log-odds grow like 1/f)."""
    mo, fa, typed, (M, F) = COUSIN_ONLY
    fam = graph(mo, fa, typed)
    c = _couple_index(fam, M, F)
    nodes = couple_window(fam, c, 3)['nodes']
    rel = T.tier3_relatives(fam, c, nodes)
    assert rel.size
    inp = TiltInput.from_kinship(fam.kinship, M, F, rel)
    t0 = kinship_tilt(inp, kappa=1.0, maf_floor=0.0)
    t1 = kinship_tilt(inp, kappa=1.0)
    assert t1.maf_floor == T.TILT_MAF_FLOOR == 0.05
    p = np.array([0.001, 0.01, 0.05, 0.2, 0.5, 0.95, 0.999])
    cond = [int(x) for x in t1.cond]
    g = np.zeros((len(cond), p.size))
    g[:] = 1.0                                   # every relative a heterozygous carrier
    l0, l1 = t0.log_factor(g, p), t1.log_factor(g, p)
    common = np.minimum(p, 1 - p) >= 0.05
    assert np.abs(l0[common] - l1[common]).max() < 1e-12
    # the mother's log-odds of 1 vs 0 copies (father at 0) at the rarest SNP
    lo0 = l0[0, 1, 0] - l0[0, 0, 0]
    lo1 = l1[0, 1, 0] - l1[0, 0, 0]
    assert lo0 > 20.0 and lo1 < 8.0
    # monotone in the floor between the two
    assert np.all(np.abs(l1[~common]) <= np.abs(l0[~common]) + 1e-12)
