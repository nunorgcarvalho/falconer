#!/usr/bin/env python3
"""falconer.fam_impute `_snipar_lik` (task HB-1 of snipar_lin): snipar's pair likelihoods over
ordered parental genotypes and the posterior under any prior.

Checks (design notes/fam_impute/hybrid_design.md, section 8, row HB-1):
  (a) under Hardy-Weinberg priors the tables reproduce F5's polynomials, and the posterior
      reproduces F5 and snipar's core in every cell (unphased, phased, missing calls, backup,
      per-row frequencies, mate frequencies as a prior);
  (b) for one and two children, every pair posterior equals brute-force enumeration of the full
      single-locus model (ordered parental alleles, inheritance, haplotype labels and
      haplotype IBD) under random joint priors;
  (c) variance identities: the law of total variance holds exactly over all data; V >= 0;
      the pairs of a list agree with true IBD (D = 0); realized error over reported variance is
      1 on simulated families whose parents are drawn from side-specific and joint priors.
Simulated data only.

    python3 tests/api/test_fam_impute_snipar_lik.py        (or: pytest tests/api)
"""
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from falconer.fam_impute import _snipar_lik as LK  # noqa: E402
from falconer.fam_impute import _snipar_pcov as F5  # noqa: E402
import test_fam_impute_snipar as TS  # noqa: E402

needs_fork = TS.needs_fork
NAN = F5.NAN_INT
NORD = {0: 1, 1: 2, 2: 1}


def random_joint(rng, n=None):
    """A random joint law on the 3x3 grid, (3, 3) or (n, 3, 3), every cell positive, far from
    Hardy-Weinberg and not a product."""
    shape = (3, 3) if n is None else (n, 3, 3)
    p = rng.dirichlet(np.ones(9) * 0.7, size=None if n is None else n).reshape(shape)
    return np.maximum(p, 1e-3) / np.maximum(p, 1e-3).sum((-1, -2), keepdims=True)


# ---- (a) the tables ------------------------------------------------------------------------------

def test_tables_are_laws_symmetric_and_reproduce_f5():
    """Each table sums to 1 over the codes; the no-parent tables are symmetric in the two
    parents; contracted with Hardy-Weinberg priors they are F5's polynomials over the number
    of inheritance patterns of the state (4, 8, 4)."""
    L, T = LK.lik_tables(), F5.pair_tables()
    f = np.linspace(0.02, 0.98, 13)
    h = LK.hwe(f)
    npat = {0: 4, 1: 8, 2: 4}
    for s in range(3):
        Ls, Lp = L[('sib', s)], L[('par', s)]
        assert np.allclose(Ls.sum(0), 1) and np.allclose(Lp.reshape(3, 9, 3).sum(1), 1)
        assert np.allclose(Ls, Ls.transpose(0, 2, 1))
        for code in range(9):
            B, A1, A2 = F5._evaluate(T[('sib', s)], code, f)
            w = [(a, c, Ls[code, a, c] * h[:, a] * h[:, c]) for a in range(3) for c in range(3)]
            assert np.allclose(B, npat[s] * sum(x for _, _, x in w), atol=1e-14)
            assert np.allclose(A1, npat[s] * sum((a + c) * x for a, c, x in w), atol=1e-14)
            assert np.allclose(A2, npat[s] * sum((a + c) ** 2 * x for a, c, x in w), atol=1e-14)
        for code in range(27):
            B, A1, A2 = F5._evaluate(T[('par', s)], code, f)
            w = [(c, Lp[code, c] * h[:, c]) for c in range(3)]
            assert np.allclose(B, npat[s] * sum(x for _, x in w), atol=1e-14)
            assert np.allclose(A1, npat[s] * sum(c * x for c, x in w), atol=1e-14)
            assert np.allclose(A2, npat[s] * sum(c * c * x for c, x in w), atol=1e-14)


def test_one_parent_ibd0_impossible_cells_are_the_cores():
    """With one genotyped parent and both children possible given her call, an IBD0 pair is
    impossible under the table exactly where the core's range check (g1 + g2 - gp outside
    0..2) rejects it, so the table can replace the check."""
    L = LK.lik_tables()[('par', 0)]
    for gp, g1, g2 in itertools.product(range(3), repeat=3):
        if not (F5._possible(np.array(g1), np.array(gp)) and F5._possible(np.array(g2), np.array(gp))):
            continue
        assert (L[gp * 9 + g1 * 3 + g2].sum() > 0) == (0 <= g1 + g2 - gp <= 2), (gp, g1, g2)


# ---- (b) brute force -----------------------------------------------------------------------------

def brute(prior, n_kids, *, par=False, phased=False, states=True):
    """The exact single-locus posterior by enumeration of the full model: ordered parental
    alleles (weight prior[a, c] over the orders of each genotype), each child's inheritance
    (which copy of each parent), in phased mode each child's haplotype labels (either order)
    and the genotyped parent's (the mother when `par`), and the true haplotype IBD among them.
    Returns {observation: (Z, Z E[S], Z E[S^2], Z E[G_M], Z E[G_F^2])}."""
    acc = {}
    kid_tr = list(itertools.product(itertools.product((0, 1), repeat=2), repeat=n_kids))
    swaps = list(itertools.product((0, 1), repeat=n_kids)) if phased else [None]
    psw = (0, 1) if (phased and par) else (0,)
    for m in itertools.product((0, 1), repeat=2):
        for f in itertools.product((0, 1), repeat=2):
            a, c = sum(m), sum(f)
            w0 = prior[a, c] / (NORD[a] * NORD[c])
            for tr in kid_tr:
                for sw in swaps:
                    for ps in psw:
                        w = w0 / (len(kid_tr) * len(swaps) * len(psw))
                        if not phased:
                            g = tuple(m[im] + f[jf] for im, jf in tr)
                            st = tuple((tr[i][0] == tr[j][0]) + (tr[i][1] == tr[j][1])
                                       for i in range(n_kids) for j in range(i)) if states else ()
                            key = (a if par else None, g, st)
                        else:
                            src = []                    # each child's labeled haplotypes
                            for (im, jf), s in zip(tr, sw):
                                h = [('M', im), ('F', jf)]
                                src.append(h if s == 0 else h[::-1])
                            vals = tuple(tuple(m[x[1]] if x[0] == 'M' else f[x[1]] for x in h)
                                         for h in src)
                            sib = tuple(tuple(src[i][u] == src[j][v] for u in (0, 1) for v in (0, 1))
                                        for i in range(n_kids) for j in range(i))
                            pk, pv = (), None
                            if par:
                                pc = (0, 1) if ps == 0 else (1, 0)        # mother's labeled copies
                                pv = tuple(m[x] for x in pc)
                                pk = tuple(tuple(('M', pc[u]) == src[k][v] for u in (0, 1)
                                                 for v in (0, 1)) for k in range(n_kids))
                            key = (pv, vals, sib, pk)
                        z = acc.setdefault(key, np.zeros(5))
                        z += w * np.array([1.0, a + c, (a + c) ** 2, a, c * c])
    return acc


def _check(mine, ref, tol=1e-12):
    Z, s1, s2, em, _ = ref
    mu, var, e = mine
    assert abs(mu - s1 / Z) < tol and abs(var - (s2 / Z - (s1 / Z) ** 2)) < tol, (mine, ref)
    if e is not None:
        assert abs(e - em / Z) < tol


def test_unphased_pairs_equal_brute_force():
    """No genotyped parent: a pair in each IBD state and a lone child (an IBD2 self pair);
    one genotyped parent (the mother; the joint prior conditioned on her call): a pair in each
    state and a parent-child duo.  Mean, variance and the mother's margin, for every
    observation, under random joint priors."""
    rng = np.random.default_rng(1)
    for rep in range(4):
        P = random_joint(rng)
        for (_, g, st), z in brute(P, 2).items():
            mu, var, em, ok = LK.sib_pair(st[0], g[0], g[1], P)
            assert ok
            _check((mu, var, em), z)
        for (_, g, _), z in brute(P, 1).items():
            mu, var, em, ok = LK.sib_pair(2, g[0], g[0], P)
            _check((mu, var, em), z)
        for (gp, g, st), z in brute(P, 2, par=True).items():
            mu, var, ok = LK.par_pair(st[0], gp, g[0], g[1], P[gp])
            Z, s1, s2, em, ef2 = z
            ef = (s1 - em) / Z
            assert ok and abs(mu - ef) < 1e-12 and abs(var - (ef2 / Z - ef * ef)) < 1e-12
        for (gp, g, _), z in brute(P, 1, par=True).items():
            mu, var, ok = LK.par_pair(2, gp, g[0], g[0], P[gp])
            Z, s1, s2, em, ef2 = z
            assert abs(mu - (s1 - em) / Z) < 1e-12
        # impossible data have zero probability under the table too
        L = LK.lik_tables()
        seen = {(st[0], g) for (_, g, st) in brute(P, 2)}
        for s in range(3):
            for g in itertools.product(range(3), repeat=2):
                assert (L[('sib', s)][g[0] * 3 + g[1]].sum() > 0) == ((s, g) in seen)


def test_backup_equals_brute_force():
    """No IBD information: the posterior given all children (one to three), no parent or the
    mother genotyped."""
    rng = np.random.default_rng(2)
    P = random_joint(rng)
    for k in (1, 2, 3):
        for (_, g, _), z in brute(P, k, states=False).items():
            gk = np.array(g).reshape(k, 1)
            mu, var, em, ok = LK.sib_backup(gk, np.ones_like(gk, dtype=bool), lambda a, c: P[a, c])
            _check((mu[0], var[0], em[0]), z)
        for (gp, g, _), z in brute(P, k, par=True, states=False).items():
            gk = np.array(g).reshape(k, 1)
            mu, var, ok = LK.par_backup(np.array([gp]), gk, P[gp])
            Z, s1, s2, em, ef2 = z
            assert abs(mu[0] - (s1 - em) / Z) < 1e-12
    # missing calls are skipped
    gk = np.array([[1], [NAN]])
    mu, _, _, _ = LK.sib_backup(gk, gk != NAN, lambda a, c: P[a, c])
    ref = brute(P, 1, states=False)[(None, (1,), ())]
    assert abs(mu[0] - ref[1] / ref[0]) < 1e-12


def _phased_obs(key):
    _, vals, sib, pk = key
    return vals, sib, pk


def test_phased_no_parent_ibd1_equals_brute_force():
    """No genotyped parent, phased pair with exactly one shared haplotype pair (IBD1): the
    posterior with the sum over which parent the shared haplotype came from equals the
    enumeration over parental alleles, inheritance and haplotype labels.  Under Hardy-Weinberg
    it is the core's x + y1 + y2 + f."""
    rng = np.random.default_rng(3)
    for rep in range(4):
        P = random_joint(rng)
        n = 0
        for key, z in brute(P, 2, phased=True).items():
            vals, sib, _ = _phased_obs(key)
            fl = sib[0]                                   # child 2 x child 1: (u, v) u on child 1
            if sum(fl) != 1:
                continue
            u, v = divmod(fl.index(True), 2)              # child 2's hap u, child 1's hap v
            h2, h1 = vals[1], vals[0]
            x, y1, y2 = h1[v], h1[1 - v], h2[1 - u]
            mu, var, em, ok = LK.sib_phased_ibd1(x, y1, y2, P)
            _check((mu, var, em), z)
            n += 1
        assert n == 32
    f = np.linspace(0.05, 0.95, 5)
    for x, y1, y2 in itertools.product((0, 1), repeat=3):
        mu, var, _, _ = LK.sib_phased_ibd1(x, y1, y2, lambda a, c: LK.hwe(f)[:, a] * LK.hwe(f)[:, c])
        assert np.allclose(mu, x + y1 + y2 + f) and np.allclose(var, f * (1 - f))


def test_phased_one_parent_branches_equal_brute_force():
    """One genotyped parent (the mother), phased: IBD1 case A (the sibs share her haplotype,
    the missing parent transmitted distinct copies), case B (they share the missing parent's
    haplotype, read from the shared haplotype itself), IBD2, and a parent-child duo; the
    missing parent's prior is the joint prior given the mother's call."""
    rng = np.random.default_rng(4)
    for rep in range(3):
        P = random_joint(rng)
        cnt = {'A': 0, 'B': 0, 'ibd2': 0, 'duo': 0}
        for key, z in brute(P, 2, par=True, phased=True).items():
            pv, vals, sib, pk = key
            gp = sum(pv)
            fl = sib[0]
            if sum(fl) not in (1, 2):
                continue
            Z, s1, s2, em, ef2 = z
            ef = (s1 - em) / Z
            # child k's hap shared with the parent (exactly one with true IBD)
            off = [pk[k].index(True) % 2 for k in range(2)]
            if sum(fl) == 1:
                u, v = divmod(fl.index(True), 2)          # child 2's hap u, child 1's hap v
                sh1, sh2 = v, u
                if off[0] == sh1:
                    assert off[1] == sh2
                    mu, var, ok = LK.par_distinct(vals[0][1 - off[0]], vals[1][1 - off[1]], P[gp])
                    cnt['A'] += 1
                else:
                    assert off[1] != sh2
                    mu, var, ok = LK.par_transmitted(vals[0][sh1], P[gp])
                    cnt['B'] += 1
            else:
                mu, var, ok = LK.par_transmitted(vals[0][1 - off[0]], P[gp])
                cnt['ibd2'] += 1
            assert ok and abs(mu - ef) < 1e-12 and abs(var - (ef2 / Z - ef * ef)) < 1e-12
        for key, z in brute(P, 1, par=True, phased=True).items():
            pv, vals, _, pk = key
            Z, s1, s2, em, ef2 = z
            mu, var, ok = LK.par_transmitted(vals[0][1 - pk[0].index(True) % 2], P[sum(pv)])
            assert abs(mu - (s1 - em) / Z) < 1e-12
            cnt['duo'] += 1
        assert min(cnt.values()) > 0, cnt


def test_law_of_total_variance_over_all_data():
    """Exact identities under a random prior: summed over every possible observation with its
    probability, the posterior means average to the prior mean of S (and of G_M), and the
    posterior variances plus the variance of the means give the prior variance of S."""
    rng = np.random.default_rng(5)
    P = random_joint(rng)
    a = np.arange(3)
    ES = (P * (a[:, None] + a[None, :])).sum()
    ES2 = (P * (a[:, None] + a[None, :]) ** 2).sum()
    EM = (P * a[:, None]).sum()
    L = LK.lik_tables()
    for s in range(3):
        tot = np.zeros(4)
        for code in range(9):
            pr = (L[('sib', s)][code] * P).sum()
            mu, var, em, ok = LK.sib_pair(s, code // 3, code % 3, P)
            if ok:
                tot += pr * np.array([1, mu, var + mu * mu, em])
        assert np.allclose(tot, [1, ES, ES2, EM], atol=1e-13)
    tot = np.zeros(3)
    for x, y1, y2 in itertools.product((0, 1), repeat=3):
        # P(x, y1, y2 | a, c) up to the factor 1/2 for the shared haplotype's labels
        pr = sum(0.5 * (LK._T1[i, x] * LK._D2[j, y1, y2] + LK._T1[j, x] * LK._D2[i, y1, y2]) * P[i, j]
                 for i in range(3) for j in range(3))
        mu, var, em, ok = LK.sib_phased_ibd1(x, y1, y2, P)
        tot += pr * np.array([1, mu, var + mu * mu])
    assert np.allclose(tot, [1, ES, ES2], atol=1e-13)


# ---- the block posterior: families simulated from side-specific and joint priors ----------------

def tilted(rng, f, n):
    """Random laws on {0, 1, 2} (n, m, 3): Hardy-Weinberg at f tilted by exp(eta k - lam k^2/2),
    the shape of HB-2's relatives' message."""
    k = np.arange(3)
    eta = rng.normal(0, 1.2, (n, f.size, 1))
    lam = rng.uniform(0, 1.5, (n, f.size, 1))
    w = LK.hwe(f)[None] * np.exp(eta * k - 0.5 * lam * k * k)
    return w / w.sum(-1, keepdims=True)


def sim_prior_families(seed, m=500, n_sib2=120, n_sib3=40, n_po1=80, n_po2=60, swap=True,
                       joint_share=0.3, miss=0.0):
    """Nuclear families on one 100 cM chromosome whose parents' genotypes are drawn, at every
    SNP, from a per-family prior: tilted laws of each side, and for a share of the families a
    joint law with the couple's genotypes correlated.  One-parent families have the father
    genotyped.  `swap`: each child's haplotype labels are in random order (phasing without
    parent of origin), else (paternal, maternal).  Returns the inputs of `block_posterior`
    and the truth."""
    rng = np.random.default_rng(seed)
    pos = (np.arange(m) + 1) * 1000
    cmc = np.linspace(0.0, 100.0, m)
    f = rng.uniform(0.05, 0.95, m)
    plan = ([('sib2', 2, False)] * n_sib2 + [('sib3', 3, False)] * n_sib3
            + [('po1', 1, True)] * n_po1 + [('po2', 2, True)] * n_po2)
    plan = [plan[i] for i in rng.permutation(len(plan))]
    F = len(plan)
    pm, pf = tilted(rng, f, F), tilted(rng, f, F)
    jrows = np.flatnonzero(rng.random(F) < joint_share)
    a = np.arange(3)
    rho = rng.uniform(0.5, 1.5, (jrows.size, 1, 1, 1))
    jl = pm[jrows][..., :, None] * pf[jrows][..., None, :] * np.exp(
        rho * (a[:, None] - 2 * f[None, :, None, None]) * (a[None, :] - 2 * f[None, :, None, None]))
    jl /= jl.sum((-1, -2), keepdims=True)
    joint = pm[:, :, :, None] * pf[:, :, None, :]
    joint[jrows] = jl
    cell = np.minimum((rng.random((F, m, 1)) > np.cumsum(joint.reshape(F, m, 9), -1)).sum(-1), 8)
    GM, GF = cell // 3, cell % 3

    def alleles(g):
        x = np.stack([g >= 1, g == 2]).astype(np.int8)        # (2, m)
        flip = (g == 1) & (rng.random(m) < 0.5)
        x[:, flip] = x[::-1, flip]
        return x

    def gamete(h):
        cuts = np.sort(rng.uniform(0, 100, rng.poisson(1.0)))
        origin = ((rng.integers(2) + np.searchsorted(cuts, cmc)) % 2).astype(np.int8)
        return h[origin, np.arange(m)], origin

    ph, offspring, parent, segs, kinds = [], [], [], [], []
    for fi, (kd, nk, has_p) in enumerate(plan):
        ma, pa = alleles(GM[fi]), alleles(GF[fi])
        prow = -1
        if has_p:
            prow = len(ph)
            ph.append(pa.T.copy())
        rows, origins = [], []
        for _ in range(nk):
            hp, op = gamete(pa)
            hm, om = gamete(ma)
            h = np.stack([hp, hm], axis=1)
            if swap and rng.random() < 0.5:
                h = h[:, ::-1]
            rows.append(len(ph))
            ph.append(h)
            origins.append((op, om))
        for i in range(nk):
            for j in range(i):
                s = (origins[i][0] == origins[j][0]).astype(int) + (origins[i][1] == origins[j][1])
                brk = np.flatnonzero(np.diff(s)) + 1
                for lo, hi in zip(np.r_[0, brk], np.r_[brk - 1, m - 1]):
                    segs.append((rows[j], rows[i], int(pos[lo]), int(pos[hi]), int(s[lo])))
        offspring.append(rows)
        parent.append(prow)
        kinds.append(kd)
    PH = np.stack(ph).astype(np.int8)
    U = PH.sum(2).astype(np.int8)
    if miss:
        mk = rng.random(U.shape) < miss
        U[mk] = NAN
        PH[mk] = NAN
    iid = np.array(['g%d' % r for r in range(U.shape[0])])
    ibd = {}
    for r1, r2, s0, s1, st in segs:
        ibd.setdefault((iid[r1], iid[r2]), []).extend([s0, s1, st])
    fams = F5.SniparFamilies(offspring, parent, iid)
    prior = LK.ParentPrior(pm, pf, joint=jl, joint_rows=jrows)
    return dict(U=U, PH=PH, iid=iid, ibd=ibd, pos=pos, f=f, fams=fams, prior=prior,
                GM=GM, GF=GF, kinds=np.array(kinds), parent=np.array(parent), offspring=offspring,
                pm=pm, pf=pf, joint=joint, jrows=jrows)


def _calibration(sim, r):
    """Per family kind: (realized MSE of S, mean reported V, cells)."""
    S = (sim['GM'] + sim['GF']).astype(np.float64)
    out = {}
    for kd in np.unique(sim['kinds']):
        sel = (sim['kinds'] == kd)[:, None] & np.isfinite(r.S)
        out[kd] = (float(((r.S - S)[sel] ** 2).mean()), float(r.V[sel].mean()), int(sel.sum()))
    return out


def test_posterior_is_calibrated_under_side_specific_and_joint_priors():
    """Families whose parents are drawn from the prior given to `block_posterior`: realized
    error of the parental sum over the reported posterior variance within 4% of 1 for every
    family kind, unphased with backup, phased (haplotype labels in random order, case B read
    from the shared haplotype) and with 3% missing calls (a one-parent family whose parent's
    call is missing uses the prior of both sides); the pairs of a list agree (D = 0); V >= 0; the
    per-parent means are unbiased and better than the prior means; snipar's Hardy-Weinberg
    prior on the same data has a larger error."""
    for seed, phased, miss in ((11, False, 0.0), (12, True, 0.0), (21, False, 0.03)):
        sim = sim_prior_families(seed, miss=miss)
        obs_m = np.zeros(sim['fams'].n, dtype=bool)
        kw = dict(core=None, PH=sim['PH'] if phased else None, use_backup=not phased,
                  obs_is_mother=obs_m, core_hap_read=False)
        r = LK.block_posterior(sim['fams'], sim['U'], None, sim['ibd'], sim['pos'],
                               prior=sim['prior'], **kw)
        fin = np.isfinite(r.S)
        assert fin.mean() > 0.97
        if miss:
            # one-parent families where the parent's call is missing: the no-parent branch
            # under the prior of both sides
            par = sim['parent']
            pm = np.zeros_like(fin)
            pm[par >= 0] = sim['U'][par[par >= 0]] == NAN
            S = (sim['GM'] + sim['GF']).astype(np.float64)
            sel = pm & fin
            assert sel.sum() > 1000
            assert abs(((r.S - S)[sel] ** 2).mean() / r.V[sel].mean() - 1) < 0.15
        assert (r.V[fin] >= 0).all() and np.allclose(r.D[fin], 0)
        assert np.allclose((r.mother + r.father)[fin], r.S[fin])
        for kd, (real, rep, n) in _calibration(sim, r).items():
            assert abs(real / rep - 1) < 0.04, (seed, phased, kd, real, rep, n)
        for side, G, p in (('mother', sim['GM'], sim['pm']), ('father', sim['GF'], sim['pf'])):
            e = getattr(r, side)[fin] - G[fin]
            prior_mean = (p * np.arange(3)).sum(-1)[fin]
            assert abs(e.mean()) < 0.01
            assert (e ** 2).mean() < 0.8 * ((prior_mean - G[fin]) ** 2).mean()
        # snipar's prior (Hardy-Weinberg at the population frequency) does worse
        hw = LK.ParentPrior.from_hwe(sim['f'])
        r0 = LK.block_posterior(sim['fams'], sim['U'], None, sim['ibd'], sim['pos'],
                                prior=hw, **kw)
        S = (sim['GM'] + sim['GF']).astype(np.float64)
        both = fin & np.isfinite(r0.S)
        assert ((r.S - S)[both] ** 2).mean() < 0.9 * ((r0.S - S)[both] ** 2).mean()


def test_core_hap_read_matters_only_with_unordered_haplotype_labels():
    """The one-parent phased IBD1 case B: with every child's haplotypes in (paternal,
    maternal) order the core's read and the shared haplotype agree in every cell; with random
    labels they differ in some cells, and only the shared haplotype's read is calibrated."""
    sim = sim_prior_families(13, n_sib2=0, n_sib3=0, n_po1=0, n_po2=150, swap=False)
    kw = dict(PH=sim['PH'], obs_is_mother=np.zeros(sim['fams'].n, dtype=bool))
    a = LK.block_posterior(sim['fams'], sim['U'], None, sim['ibd'], sim['pos'],
                           prior=sim['prior'], core_hap_read=True, **kw)
    b = LK.block_posterior(sim['fams'], sim['U'], None, sim['ibd'], sim['pos'],
                           prior=sim['prior'], core_hap_read=False, **kw)
    assert np.array_equal(a.S, b.S, equal_nan=True)
    sim = sim_prior_families(13, n_sib2=0, n_sib3=0, n_po1=0, n_po2=150, swap=True)
    kw['PH'] = sim['PH']
    a = LK.block_posterior(sim['fams'], sim['U'], None, sim['ibd'], sim['pos'],
                           prior=sim['prior'], core_hap_read=True, **kw)
    b = LK.block_posterior(sim['fams'], sim['U'], None, sim['ibd'], sim['pos'],
                           prior=sim['prior'], core_hap_read=False, **kw)
    diff = np.isfinite(a.S) & (np.abs(a.S - b.S) > 1e-9)
    assert 0.005 < diff.mean() < 0.2
    ra, rb = _calibration(sim, a)['po2'], _calibration(sim, b)['po2']
    assert abs(rb[0] / rb[1] - 1) < 0.04
    assert ra[0] / ra[1] > 1.1 and ra[0] > rb[0]


def test_joint_prior_conditions_on_the_genotyped_parent():
    """A one-parent family's missing parent under a joint law: the law given the genotyped
    parent's call, not the margin; the product law gives the side's own law."""
    rng = np.random.default_rng(6)
    P = random_joint(rng, 4)[:, None]                               # (4, 1, 3, 3)
    gp = np.array([[0], [1], [2], [1]])
    obs_m = np.array([True, True, False, False])
    g = LK.ParentPrior(np.full((4, 1, 3), 1 / 3), np.full((4, 1, 3), 1 / 3), joint=P,
                       joint_rows=np.arange(4)).view(np.arange(4), obs_m)
    w = g.missing(gp)
    for i in range(4):
        want = P[i, 0, gp[i, 0], :] if obs_m[i] else P[i, 0, :, gp[i, 0]]
        got = np.array([w(c)[i, 0] for c in range(3)])
        assert np.allclose(got, want)
    pm, pf = rng.dirichlet(np.ones(3), (2, 1)), rng.dirichlet(np.ones(3), (2, 1))
    g = LK.ParentPrior(pm, pf).view(np.arange(2), np.array([True, False]))
    w = g.missing(np.zeros((2, 1), dtype=int))
    assert np.allclose([w(c)[0, 0] for c in range(3)], pf[0, 0])
    assert np.allclose([w(c)[1, 0] for c in range(3)], pm[1, 0])
    try:
        LK.ParentPrior(pm)
    except ValueError:
        pass
    else:
        raise AssertionError('a prior without both sides or a joint law must fail')


# ---- (a) against F5 and snipar's core --------------------------------------------------------------

def _core_inputs(sim_seed, phased, miss, backup, mate, rng):
    sim = TS.simulate(sim_seed)
    n, m = sim['G'].shape
    mask = rng.random((n, m)) < miss if miss else None
    keep, iid, father, mother, fid, U, P = TS._fork_arrays(sim, mask=mask)
    segs = [x for x in sim['segs'] if not backup or rng.random() > 0.3]
    ibd = {}
    for r1, r2, _, s0, s1, st in segs:
        ibd.setdefault(('g%d' % r1, 'g%d' % r2), []).extend([s0, s1, st])
    fr, core = sim['freq'], slice(None)
    mf = np.clip(sim['freq'] + rng.normal(0, 0.05, m), 0.01, 0.99) if mate else None
    if mate == 'rows':
        fr = np.clip(fr[None, :] + rng.normal(0, 0.05, (U.shape[0], m)), 0.02, 0.98)
        mf = np.where(rng.random(fr.shape) < 0.1, np.nan, np.clip(fr + 0.03, 0, 1))
        core = slice(100, 400)
    return sim, iid, father, mother, fid, U, P, ibd, fr, mf, core


CONFIGS = ((2, False, 0.03, False, False), (2, True, 0.03, False, True),
           (3, False, 0.0, True, False), (3, True, 0.02, True, True),
           (4, False, 0.02, True, 'rows'), (4, True, 0.02, False, 'rows'))


@needs_fork
def test_hardy_weinberg_reproduces_f5_and_the_core():
    """prior=None (the core's own priors, branch by branch) equals F5's recomputation (h, V and
    D to 1e-12, except at mate frequencies clipped to exactly 0 or 1, where the prior is kept
    inside (0, 1): 1e-5) and the core's value in every cell, for the configurations of F5's
    parity test."""
    for seed, phased, miss, backup, mate in CONFIGS:
        rng = np.random.default_rng(seed + 40)
        sim, iid, father, mother, fid, U, P, ibd, fr, mf, core = _core_inputs(
            seed, phased, miss, backup, mate, rng)
        res = TS.sarr.impute_arrays(U, iid, father, mother, ibd, sim['pos'],
                                    phased=P if phased else None, freqs=fr, fid=fid, threads=1,
                                    use_backup=backup, mate_freqs=mf)
        fams = F5.SniparFamilies(res['offspring'], res['parent'], iid)
        PH = P if phased else None
        h, V, D = F5.block_posterior(fams, U, fr, ibd, sim['pos'], core=core, PH=PH, mate=mf,
                                     use_backup=backup)
        r = LK.block_posterior(fams, U, fr, ibd, sim['pos'], core=core, PH=PH, mate=mf,
                               use_backup=backup)
        hc = res['imputed_par_gts'][:, core]
        assert np.array_equal(np.isnan(r.h), np.isnan(h)) and np.array_equal(np.isnan(r.h), np.isnan(hc))
        tol = 1e-5 if mate == 'rows' else 1e-12
        assert np.allclose(r.h, h, atol=tol, rtol=0, equal_nan=True), (seed, phased)
        assert np.allclose(r.V, V, atol=tol, rtol=0, equal_nan=True)
        assert np.allclose(r.D, D, atol=tol, rtol=0, equal_nan=True)
        assert np.allclose(r.h, hc, atol=1e-5, equal_nan=True)


@needs_fork
def test_explicit_hardy_weinberg_and_mate_prior_equal_the_core():
    """An explicit ParentPrior equal to the core's frequencies gives the core's values: pooled
    frequencies, unphased and phased, with the missing parent's side at `mate_freqs` (backup
    off and the genotyped parents fully called, the cells where the core uses the children's
    frequency for the missing parent instead)."""
    for seed, phased, mate in ((2, False, False), (2, True, True), (5, False, True)):
        rng = np.random.default_rng(seed + 40)
        sim, iid, father, mother, fid, U, P, ibd, fr, mf, core = _core_inputs(
            seed, phased, 0.0, False, mate, rng)
        kid = np.isin(np.arange(U.shape[0]), sim['kids'])
        mk = (rng.random(U.shape) < 0.03) & kid[:, None]
        U = np.where(mk, NAN, U).astype(np.int8)
        P = np.where(mk[..., None], NAN, P).astype(np.int8)
        res = TS.sarr.impute_arrays(U, iid, father, mother, ibd, sim['pos'],
                                    phased=P if phased else None, freqs=fr, fid=fid, threads=1,
                                    use_backup=False, mate_freqs=mf)
        fams = F5.SniparFamilies(res['offspring'], res['parent'], iid)
        n = fams.n
        side = np.broadcast_to(LK.hwe(fr)[None], (n,) + fr.shape + (3,))
        mis = side.copy()
        if mf is not None:
            for gr in fams.groups:
                if gr['single']:
                    mis[gr['fam']] = LK.hwe(mf)
        # one-parent families: the genotyped parent is the father in this simulator, so the
        # mother's side is the missing parent's (at mate_freqs)
        prior = LK.ParentPrior(mis, side)
        r = LK.block_posterior(fams, U, None, ibd, sim['pos'], prior=prior,
                               PH=P if phased else None, obs_is_mother=np.zeros(n, dtype=bool))
        hc = res['imputed_par_gts']
        assert np.array_equal(np.isnan(r.h), np.isnan(hc))
        assert np.allclose(r.h, hc, atol=1e-5, equal_nan=True), seed


@needs_fork
def test_core_reads_case_b_shared_haplotype():
    """With random haplotype labels, the (fixed) core's one-parent phased values equal parity
    mode with the shared haplotype's read in every cell, and differ from the earlier core's read
    (core_hap_read=True) where the two sibs carry the shared haplotype at different indices."""
    sim = sim_prior_families(14, n_sib2=0, n_sib3=0, n_po1=20, n_po2=80, swap=True)
    U, PH, iid = sim['U'], sim['PH'], sim['iid']
    n = U.shape[0]
    father = np.array(['0'] * n, dtype=object)
    mother = np.array(['0'] * n, dtype=object)
    fid = np.array(['p%d' % r for r in range(n)], dtype=object)
    for f, rows in enumerate(sim['offspring']):
        for r in rows:
            father[r] = iid[sim['parent'][f]]
            mother[r] = '~c%d.M' % f
            fid[r] = 'c%d' % f
    keys = list(sim['ibd'])
    flat = [np.asarray(sim['ibd'][k]).reshape(-1, 3) for k in keys]
    ibd = TS.sarr.ibd_dict_from_segments(
        [k[0] for k, x in zip(keys, flat) for _ in x], [k[1] for k, x in zip(keys, flat) for _ in x],
        np.concatenate([x[:, 0] for x in flat]), np.concatenate([x[:, 1] for x in flat]),
        np.concatenate([x[:, 2] for x in flat]))
    fr = sim['f']
    res = TS.sarr.impute_arrays(U, iid.astype(str), father.astype(str), mother.astype(str), ibd,
                                sim['pos'], phased=PH, freqs=fr, fid=fid.astype(str), threads=1,
                                use_backup=False)
    fams = F5.SniparFamilies(res['offspring'], res['parent'], iid)
    a = LK.block_posterior(fams, U, fr, ibd, sim['pos'], PH=PH, core_hap_read=False)
    b = LK.block_posterior(fams, U, fr, ibd, sim['pos'], PH=PH, core_hap_read=True)
    hc = res['imputed_par_gts']
    assert np.allclose(a.h, hc, atol=1e-5, equal_nan=True)
    assert (np.abs(b.h - hc) > 1e-3)[np.isfinite(hc)].mean() > 0.01


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)
