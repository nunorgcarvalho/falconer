#!/usr/bin/env python3
"""falconer.fam_impute relatives-only messages (task HB-2, `_messages.py`): the prior of the
snipar+glaive hybrid `snipar_lin`.

Checks (hybrid design section 8, row HB-2):
  * R_p^2 matches the table of design 6.1 on canonical pedigrees, in both forms;
  * the covariance and precision forms give the same message on random pedigrees (related
    couples, one-parent families, latent children with genotyped descendants included);
  * a genotyped grandchild of the couple does not change the message, also when it reaches
    the parents through a latent relative (the precision form then falls back);
  * no eligible relative gives Hardy-Weinberg; the tilt is a valid law and is
    Hardy-Weinberg at kappa = 0; it equals the design simulation's prototype;
  * MZ groups are one node; a one-parent family's message conditions on the genotyped parent;
  * moment tables (from_structure), pair tables (from_pairs) and ensembles.
Simulated data only.

    python3 tests/api/test_fam_impute_messages.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import _messages as M  # noqa: E402
from falconer.ped_impute.result import FamilyStructure  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


# ---- pedigrees ----------------------------------------------------------------------------------

def canon(gtyped, n_kids=2, extra=None, mz=None):
    """The design simulation's pedigree (Appendix A): on each side (M, F) two grandparents
    GM, GF, the latent parent P, her full sibs A1 and A2, A1's founder spouse S1 and their
    child C1; the couple's children K0..; `extra(add, ix)` adds nodes.  `gtyped` names the
    genotyped nodes, in row order.  Returns (fam, ix)."""
    mo, fa = [], []
    ix = {}

    def add(name, m=-1, f=-1):
        mo.append(m)
        fa.append(f)
        ix[name] = len(mo) - 1
        return ix[name]
    for s in ('M', 'F'):
        add('GM' + s)
        add('GF' + s)
        add('P' + s, ix['GM' + s], ix['GF' + s])
        add('A1' + s, ix['GM' + s], ix['GF' + s])
        add('A2' + s, ix['GM' + s], ix['GF' + s])
        add('S1' + s)
        add('C1' + s, ix['A1' + s], ix['S1' + s])
    for k in range(n_kids):
        add('K%d' % k, ix['PM'], ix['PF'])
    if extra is not None:
        extra(add, ix)
    row = np.full(len(mo), -1)
    for r, name in enumerate(gtyped):
        row[ix[name]] = r
    mzg = None if mz is None else [[ix[x] for x in grp] for grp in mz]
    fam = fi.FamilyGraph.from_pedigree(np.array(mo), np.array(fa), row, mz=mzg)
    return fam, ix


def couple_of(fam, mother, father):
    cp = fam.couples()
    c = np.flatnonzero((cp.mother == mother) & (cp.father == father))
    assert c.size == 1
    return c


def local_pedigree(seed, n0=30, n_gen=5, p_new=0.3, mean_kids=2.2):
    """A random multi-generation pedigree (couples at random within a generation, so related
    couples occur; unrelated newcomers; Poisson sibships; some remarriages).  Returns mother,
    father, sex and the generation of each node."""
    rng = np.random.default_rng(seed)
    mo, fa, sex, gen = [], [], [], []

    def add(g, m=-1, f=-1):
        mo.append(m)
        fa.append(f)
        gen.append(g)
        sex.append(int(rng.integers(0, 2)))
        return len(gen) - 1
    layer = [add(0) for _ in range(n0)]
    for g in range(1, n_gen):
        pool = layer + [add(g - 1) for _ in range(int(p_new * len(layer)))]
        fem = [x for x in pool if sex[x] == 0]
        mal = [x for x in pool if sex[x] == 1]
        rng.shuffle(fem)
        rng.shuffle(mal)
        k = min(len(fem), len(mal))
        couples = set(zip(fem[:k], mal[:k]))
        for _ in range(int(0.2 * k)):
            couples.add((int(rng.choice(fem)), int(rng.choice(mal))))
        nxt = []
        for m_, f_ in sorted(couples):
            for _ in range(rng.poisson(mean_kids)):
                nxt.append(add(g, m_, f_))
        layer = nxt
    return np.array(mo), np.array(fa), np.array(sex, dtype=np.int8), np.array(gen)


def random_graph(seed, p_geno=0.6):
    """A FamilyGraph of a random pedigree with a share of its last three generations
    genotyped, and the couples with a genotyped child and a latent parent."""
    mo, fa, sex, gen = local_pedigree(seed)
    rng = np.random.default_rng(seed + 1000)
    keep = (gen >= gen.max() - 2) & (rng.random(gen.size) < p_geno)
    nodes = np.flatnonzero(keep)
    row = np.full(gen.size, -1)
    row[nodes] = np.arange(nodes.size)
    fam = fi.FamilyGraph.from_pedigree(mo, fa, row, sex, n_rows=nodes.size)
    return fam, (mo, fa, sex, row, nodes), usable_couples(fam)


def usable_couples(fam):
    cp = fam.couples()
    gen = fam.genotyped
    out = []
    for c in range(cp.n):
        k = cp.children_of(c)
        if gen[k].any() and not (gen[cp.mother[c]] and gen[cp.father[c]]):
            out.append(c)
    return np.array(out, dtype=np.int64)


def block(mp, seed, b=40, p_miss=0.0):
    """Random dosages (rows of the plan) and 2 p for a block."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.5, b)
    g = rng.binomial(2, p[None, :], size=(mp.rows.size, b)).astype(np.float64)
    if p_miss:
        g[rng.random(g.shape) < p_miss] = np.nan
    return g, 2.0 * p


def per_side(mp):
    """{(target, side): {node: weight}} of a plan's W."""
    W = mp.W.tocsr()
    out = {}
    for r in range(W.shape[0]):
        s = slice(W.indptr[r], W.indptr[r + 1])
        out[(r // 2, r % 2)] = dict(zip(mp.nodes[W.indices[s]].tolist(), W.data[s].tolist()))
    return out


def max_w_diff(a, b, map_b=None):
    wa, wb = per_side(a), per_side(b)
    d = 0.0
    for key in set(wa) | set(wb):
        x, y = wa.get(key, {}), wb.get(key, {})
        if map_b is not None:
            y = {map_b[n]: v for n, v in y.items()}
        for n in set(x) | set(y):
            d = max(d, abs(x.get(n, 0.0) - y.get(n, 0.0)))
    return d


# ---- R^2 (design 6.1) --------------------------------------------------------------------------

def add_half_sib(add, ix):
    add('S2M')
    add('HM', ix['GMM'], ix['S2M'])         # a half sib of the mother


R2_TABLE = [                                # relatives of the mother, R^2 (design 6.1)
    ([], 0.0),
    (['A1M'], 1 / 4),                       # one full sib (an aunt of the children)
    (['A1M', 'A2M'], 1 / 3),                # two full sibs
    (['GMM'], 1 / 4),                       # one parent (a grandparent of the children)
    (['GMM', 'GFM'], 1 / 2),                # both parents
    (['HM'], 1 / 16),                       # one half sib
    (['C1M'], 1 / 16),                      # one niece or nephew (a cousin of the children)
    (['A1M', 'C1M'], 1 / 4),                # a full sib and her child
]


def test_r2_matches_design_table():
    for rel, want in R2_TABLE:
        fam, ix = canon(['K0', 'K1'] + rel, extra=add_half_sib)
        c = couple_of(fam, ix['PM'], ix['PF'])
        for kw in ({'form': 'covariance'}, {'form': 'covariance', 'degree': None},
                   {'form': 'precision'}):
            mp = M.message_plan(fam, c, **kw)
            assert mp.kind[0] == 'pair' and tuple(mp.side[0]) == (0, 0)
            assert np.isclose(mp.r2[0, 0], want, atol=1e-12), (rel, kw, mp.r2[0])
            assert abs(mp.r2[0, 1]) < 1e-12
            # the theta_u of design 6.1 follows: R^2 / (2 - R^2)
        assert np.isclose(want / (2 - want), {0: 0, 1 / 4: 1 / 7, 1 / 3: 1 / 5, 1 / 2: 1 / 3,
                                              1 / 16: 1 / 31}[want])


def test_r2_both_sides_and_weights():
    """An aunt on each side: two independent messages, weight 1/2 on each aunt."""
    fam, ix = canon(['K0', 'K1', 'A1M', 'A1F'])
    c = couple_of(fam, ix['PM'], ix['PF'])
    mp = M.message_plan(fam, c)
    assert np.allclose(mp.r2[0], 0.25)
    w = per_side(mp)
    assert np.isclose(w[(0, 0)][ix['A1M']], 0.5) and np.isclose(w[(0, 1)][ix['A1F']], 0.5)
    assert ix['A1F'] not in w[(0, 0)] and ix['A1M'] not in w[(0, 1)]
    assert np.allclose(mp.sigma[0], np.diag([0.75, 0.75]))
    assert np.allclose(mp.J[0], np.diag([1 / 0.75 - 1, 1 / 0.75 - 1]))
    assert mp.n_relatives[0] == 2


# ---- the two forms ------------------------------------------------------------------------------

def test_forms_agree_on_random_pedigrees():
    n_rel_couple = n_single = n_fall = 0
    for seed in (1, 2, 3):
        fam, _, cs = random_graph(seed)
        a = M.message_plan(fam, cs, form='covariance', degree=None, max_relatives=None)
        b = M.message_plan(fam, cs, form='precision', max_relatives=None)
        assert np.array_equal(a.side, b.side) and np.array_equal(a.kind, b.kind)
        assert max_w_diff(a, b) < 1e-9
        assert np.abs(a.sigma - b.sigma).max() < 1e-9
        assert np.abs(a.J - b.J).max() < 1e-8
        g, mu = block(a, seed)
        gb = g[np.searchsorted(a.rows, b.rows)]
        pa, pb = a.priors(g, mu), b.priors(gb, mu)
        assert np.nanmax(np.abs(pa.pair - pb.pair)) < 1e-9
        if (a.kind == 'single').any():
            assert np.nanmax(np.abs(pa.single - pb.single)) < 1e-9
        n_rel_couple += int(np.sum(np.abs(a.sigma[:, 0, 1]) > 1e-9))
        n_single += int(np.sum(a.kind == 'single'))
        n_fall += b.diagnostics['precision_fallback']
    # the random pedigrees hold related couples (a joint message) and one-parent families
    assert n_rel_couple > 0 and n_single > 0


# ---- eligibility ---------------------------------------------------------------------------------

def test_genotyped_grandchild_does_not_change_the_message():
    def grandkids(add, ix):
        add('SP')                                    # K0's founder spouse
        add('GC', ix['K0'], ix['SP'])                # their child
    base = ['K0', 'K1', 'A1M', 'C1F']
    fam0, ix = canon(base, extra=grandkids)
    fam1, _ = canon(base + ['GC'], extra=grandkids)
    fam2, _ = canon(base + ['GC', 'SP'], extra=grandkids)
    c = couple_of(fam0, ix['PM'], ix['PF'])
    for form in ('covariance', 'precision'):
        m0 = M.message_plan(fam0, c, form=form)
        for f in (fam1, fam2):
            m1 = M.message_plan(f, c, form=form)
            assert max_w_diff(m0, m1) < 1e-12 and np.allclose(m0.sigma, m1.sigma)
            assert m1.diagnostics.get('precision_fallback', 0) == 0
    # a latent child of the couple with a genotyped child (a nephew of the probands' sibship)
    # is eligible: he carries alleles of both parents
    def nephew(add, ix):
        add('KL', ix['PM'], ix['PF'])
        add('SN')
        add('NE', ix['KL'], ix['SN'])
    fam3, ix3 = canon(['K0', 'K1', 'NE'], extra=nephew)
    c3 = couple_of(fam3, ix3['PM'], ix3['PF'])
    for form in ('covariance', 'precision'):
        m3 = M.message_plan(fam3, c3, form=form)
        assert np.allclose(m3.r2[0], 1 / 16) and m3.sigma[0, 0, 1] < -1e-6


def test_grandchild_through_a_latent_cousin():
    """K0 married to a latent first cousin (her parents latent too), with a genotyped child:
    the grandchild informs the parents through the cousin, so the precision form's removal is
    not exact; it falls back to the covariance form, which excludes the grandchild."""
    def inbred(add, ix):
        add('CZ', ix['A1M'], ix['S1M'])              # a latent first cousin of K0
        add('GC', ix['K0'], ix['CZ'])
    fam, ix = canon(['K0', 'K1', 'A2M', 'GC'], extra=inbred)      # the cousin's mother latent
    ref, _ = canon(['K0', 'K1', 'A2M'], extra=inbred)
    c = couple_of(fam, ix['PM'], ix['PF'])
    cov = M.message_plan(fam, c, degree=None, max_relatives=None)
    pre = M.message_plan(fam, c, form='precision', max_relatives=None)
    r = M.message_plan(ref, c, form='precision', max_relatives=None)
    assert pre.diagnostics['precision_fallback'] == 1 and pre.solver[0] == 'precision_fallback'
    assert r.diagnostics['precision_fallback'] == 0
    assert max_w_diff(cov, pre) < 1e-12 and max_w_diff(r, pre) < 1e-12
    assert np.allclose(r.sigma, pre.sigma)


# ---- Hardy-Weinberg and the tilt -----------------------------------------------------------------

def test_no_relatives_gives_hardy_weinberg():
    fam, ix = canon(['K0', 'K1', 'K2'], n_kids=3)
    c = couple_of(fam, ix['PM'], ix['PF'])
    for form in ('covariance', 'precision'):
        mp = M.message_plan(fam, c, form=form)
        assert mp.nodes.size == 0 and np.all(mp.J == 0)
        g = np.zeros((0, 25))
        p = np.linspace(0.0, 1.0, 25)
        pr = mp.priors(g, 2 * p)
        h = M.hwe(p)
        assert np.allclose(pr.pair[0], h[:, :, None] * h[:, None, :])
    # one parent genotyped and no relative of the other: the missing parent's HWE
    fam, ix = canon(['K0', 'PM', 'A1M'], n_kids=1)
    mp = M.message_plan(fam, couple_of(fam, ix['PM'], ix['PF']))
    assert mp.kind[0] == 'single' and tuple(mp.side[0]) == (M.SIDE_GIVEN, M.SIDE_MESSAGE)
    g, mu = block(mp, 0)
    pr = mp.priors(g, mu)
    assert pr.free_side[0] == 1 and np.allclose(pr.single[0], M.hwe(mu / 2))
    assert np.isnan(pr.pair[0]).all()


def test_tilt_is_a_valid_law_and_hwe_at_kappa_zero():
    rng = np.random.default_rng(7)
    n = 2000
    p = np.concatenate([rng.uniform(0, 1, n - 4), [0.0, 1.0, 1e-9, 1 - 1e-9]])
    eta = rng.normal(0, 30, (n, 2))
    A = rng.normal(0, 10, (n, 2, 2))
    lam = A @ np.swapaxes(A, 1, 2)
    pp = M.tilt_pair(eta, lam, p)
    ps = M.tilt_single(eta[:, 0], lam[:, 0, 0], p)
    for q, ax in ((pp, (-2, -1)), (ps, -1)):
        assert np.isfinite(q).all() and (q >= 0).all() and np.allclose(q.sum(ax), 1)
    h = M.hwe(p)
    assert np.allclose(M.tilt_pair(0 * eta, 0 * lam, p), h[:, :, None] * h[:, None, :])
    assert np.allclose(M.tilt_single(0 * eta[:, 0], 0 * lam[:, 0, 0], p), h)
    # through a plan: kappa = 0 is Hardy-Weinberg, whatever the relatives
    fam, ix = canon(['K0', 'K1', 'GMM', 'GFM', 'A1F'])
    mp = M.message_plan(fam, couple_of(fam, ix['PM'], ix['PF']))
    g, mu = block(mp, 1)
    h = M.hwe(mu / 2)
    assert np.allclose(mp.priors(g, mu, kappa=0.0).pair[0], h[:, :, None] * h[:, None, :])
    pr = mp.priors(g, mu)
    assert np.allclose(pr.pair.sum((-2, -1)), 1) and (pr.pair >= 0).all()


def prototype_tilt(m, v, p, kappa=1.0):
    """The design simulation's tilt (notes/fam_impute/hybrid_design_sim/hybrid_sim.py)."""
    s2 = 2 * p * (1 - p)
    lam = kappa * np.maximum(1.0 / v - 1.0 / s2, 0.0)
    eta = kappa * (m / v - 2 * p / s2)
    k = np.arange(3)[:, None]
    logw = np.log(M.hwe(p).T) + eta * k - 0.5 * lam * k * k
    logw -= logw.max(0, keepdims=True)
    w = np.exp(logw)
    return (w / w.sum(0, keepdims=True)).T


def test_tilt_equals_the_design_prototype():
    """Two aunts and a grandparent on the mother's side, a cousin on the father's: each
    parent's prior is the prototype's tilt of her relatives-only BLUP (blup_parent)."""
    fam, ix = canon(['K0', 'K1', 'A1M', 'A2M', 'GMM', 'C1F'])
    mp = M.message_plan(fam, couple_of(fam, ix['PM'], ix['PF']))
    g, mu = block(mp, 3, b=200)
    p = mu / 2
    pr = mp.priors(g, mu)
    for side, rel in ((0, ['A1M', 'A2M', 'GMM']), (1, ['C1F'])):
        P = ix['PM'] if side == 0 else ix['PF']
        R = [ix[x] for x in rel]
        Phi = fam.kinship_matrix(np.array([P] + R))
        c, K = 2 * Phi[0, 1:], 2 * Phi[1:, 1:]
        w = np.linalg.solve(K, c)
        gr = g[np.searchsorted(mp.rows, fam.row[R])].T
        m = mu + (gr - mu[:, None]) @ w
        v = 2 * p * (1 - p) * (1 - c @ w)
        for kappa in (1.0, 0.8):
            want = prototype_tilt(m, v, p, kappa)
            got = mp.priors(g, mu, kappa=kappa).pair[0].sum(axis=2 - side)
            assert np.abs(got - want).max() < 1e-12
        assert np.allclose(mp.means(g, mu)[0, :, side], m)
    # unrelated parents with no cross-term: the pair prior is the product of the margins
    assert np.allclose(pr.pair[0], pr.pair[0].sum(2)[:, :, None] * pr.pair[0].sum(1)[:, None, :])


def test_monomorphic_and_missing_calls():
    fam, ix = canon(['K0', 'K1', 'A1M'])
    mp = M.message_plan(fam, couple_of(fam, ix['PM'], ix['PF']), missing='exact')
    g = np.array([[2.0, 0.0, np.nan, 1.0]])
    mu = np.array([0.0, 2.0, 0.6, 0.6])
    pr = mp.priors(g, mu)
    assert np.isclose(pr.pair[0, 0, 0, 0], 1) and np.isclose(pr.pair[0, 1, 2, 2], 1)
    h = M.hwe(0.3)
    assert np.allclose(pr.pair[0, 2], np.outer(h, h))             # a missing call: no message
    assert np.isclose(mp.means(g, mu)[0, 2, 0], 0.6)
    assert not np.allclose(pr.pair[0, 3], np.outer(h, h))


def test_missing_calls_leave_the_relative_out():
    """An aunt and her child: where the aunt's call is missing the child carries the message
    (the plan of the pedigree without the aunt genotyped); with both missing, Hardy-Weinberg.
    'fill' keeps the full precision instead."""
    fam, ix = canon(['K0', 'K1', 'A1M', 'C1M'])
    nophant, _ = canon(['K0', 'K1', 'C1M'])
    c = couple_of(fam, ix['PM'], ix['PF'])
    mp = M.message_plan(fam, c, missing='exact')
    ref = M.message_plan(nophant, c, missing='exact')
    assert M.message_plan(fam, c).missing == 'fill' and M.KAPPA == 0.7
    assert np.isclose(mp.r2[0, 0], 0.25) and np.isclose(ref.r2[0, 0], 1 / 16)
    g, mu = block(mp, 11, b=60)
    a1 = int(np.searchsorted(mp.rows, fam.row[ix['A1M']]))
    c1 = int(np.searchsorted(mp.rows, fam.row[ix['C1M']]))
    g[a1, :20] = np.nan
    g[[a1, c1], 20:30] = np.nan
    pr = mp.priors(g, mu)
    want = ref.priors(g[[c1]][:, :20], mu[:20])
    assert np.allclose(pr.pair[0, :20], want.pair[0])
    h = M.hwe(mu[20:30] / 2)
    assert np.allclose(pr.pair[0, 20:30], h[:, :, None] * h[:, None, :])
    full = M.message_plan(fam, c, missing='exact').priors(g[:, 30:], mu[30:])
    assert np.allclose(pr.pair[0, 30:], full.pair[0])
    assert np.allclose(mp.means(g, mu)[0, :20, 0], ref.means(g[[c1]][:, :20], mu[:20])[0, :, 0])
    mf = M.message_plan(fam, c, missing='fill')
    assert mf.rows.size == 1                        # the child has weight 0 given the aunt
    fill = mf.priors(g[np.searchsorted(mp.rows, mf.rows)], mu)
    assert not np.allclose(fill.pair[0, 20:30], pr.pair[0, 20:30])
    assert np.allclose(fill.pair[0, 30:], pr.pair[0, 30:])
    pre = M.message_plan(fam, c, form='precision')
    assert pre.kin[0] is None
    assert np.allclose(pre.priors(g[np.searchsorted(mp.rows, pre.rows)], mu).pair[0],
                       fill.pair[0])
    # a subset of targets gives the same rows
    fam2, _, cs = random_graph(6)
    m2 = M.message_plan(fam2, cs)
    g2, mu2 = block(m2, 12, p_miss=0.1)
    sub = np.arange(0, cs.size, 3)
    a, b = m2.priors(g2, mu2), m2.priors(g2, mu2, targets=sub)
    assert np.allclose(a.pair[sub], b.pair, equal_nan=True)
    assert np.allclose(a.single[sub], b.single, equal_nan=True)


def test_missing_downdate_equals_a_direct_solve():
    """With many relatives missing at random, each cell's mean and message equal the BLUP from
    the called members alone, solved directly."""
    fam, _, cs = random_graph(8)
    mp = M.message_plan(fam, cs, degree=None, max_relatives=None, missing='exact')
    g, mu = block(mp, 13, b=30, p_miss=0.3)
    x = mp.node_dosages(g) - mu[None, :]
    m = mp.means(g, mu)
    eta, lam = mp.message(g, mu, kappa=1.0)
    s2 = mu / 2 * (1 - mu / 2) * 2
    n_checked = 0
    for t in range(0, cs.size, 4):
        ms = np.flatnonzero(mp.side[t] == M.SIDE_MESSAGE)
        oc = mp.obs_cols[t]
        if not ms.size or not oc.size:
            continue
        P = mp.slots[t, ms]
        for j in range(0, 30, 7):
            called = oc[~np.isnan(x[oc, j])]
            nodes = np.concatenate([P, mp.nodes[called]])
            Phi2 = 2 * fam.kinship_matrix(nodes)
            k = P.size
            A, C, K = Phi2[:k, :k], Phi2[:k, k:], Phi2[k:, k:]
            B = np.linalg.solve(K, C.T).T if called.size else np.zeros((k, 0))
            Sig = A - B @ C.T
            want = mu[j] + B @ x[called, j]
            assert np.allclose(m[t, j, ms], want, atol=1e-9)
            J = np.linalg.inv(Sig) - np.linalg.inv(A)
            assert np.allclose(lam[t, j][np.ix_(ms, ms)] * s2[j], J, atol=1e-7)
            n_checked += 1
    assert n_checked > 20


# ---- MZ, one-parent families ---------------------------------------------------------------------

def test_mz_groups_are_one_node():
    def twin(add, ix):
        add('A1Mt', ix['GMM'], ix['GFM'])
    one, ix = canon(['K0', 'K1', 'A1M'], extra=twin)
    two, ix2 = canon(['K0', 'K1', 'A1M', 'A1Mt'], extra=twin, mz=[['A1M', 'A1Mt']])
    c1 = couple_of(one, ix['PM'], ix['PF'])
    c2 = couple_of(two, two.mother[two.row_node[0]], two.father[two.row_node[0]])
    for form in ('covariance', 'precision'):
        a, b = M.message_plan(one, c1, form=form), M.message_plan(two, c2, form=form)
        assert np.allclose(a.r2, b.r2) and np.allclose(a.sigma, b.sigma)
        assert b.rows.size == 2 and b.nodes.size == 1
        ga, mu = block(a, 5)
        gb = np.vstack([ga, ga])
        gb[1, ::3] = np.nan                         # one twin's call missing: the other's
        gb[0, 1::3] = np.nan
        assert np.allclose(a.priors(ga, mu).pair, b.priors(gb, mu).pair)
    # MZ children: one node, excluded with the sibship
    kids, ixk = canon(['K0', 'K1', 'A1M'], mz=[['K0', 'K1']])
    ck = couple_of(kids, kids.mother[kids.row_node[0]], kids.father[kids.row_node[0]])
    mk = M.message_plan(kids, ck, form='precision')
    assert np.allclose(mk.r2[0], [0.25, 0.0]) and mk.solver[0] == 'precision'


def test_one_parent_family_conditions_on_the_genotyped_parent():
    """First cousins as a couple (their mothers are sisters), the mother genotyped: the
    father's prior is his BLUP from his relatives and the mother."""
    def cousins(add, ix):
        add('GMF2', -1, -1)
        add('X', ix['GMM'], ix['GFM'])               # a sister of the mother ...
        add('Y', ix['X'], ix['GMF2'])                # ... whose son marries the mother
        add('Z', ix['PM'], ix['Y'])
        add('Z2', ix['PM'], ix['Y'])
        add('W', ix['X'], ix['GMF2'])                # the father's full sib
    fam, ix = canon(['Z', 'Z2', 'PM', 'W', 'A1M'], extra=cousins)
    c = couple_of(fam, ix['PM'], ix['Y'])
    for form in ('covariance', 'precision'):
        mp = M.message_plan(fam, c, form=form)
        assert mp.kind[0] == 'single' and tuple(mp.side[0]) == (M.SIDE_GIVEN, M.SIDE_MESSAGE)
        O = [ix['PM'], ix['W'], ix['A1M']]
        Phi = fam.kinship_matrix(np.array([ix['Y']] + O))
        cc, K = 2 * Phi[0, 1:], 2 * Phi[1:, 1:]
        w = np.linalg.solve(K, cc)
        got = per_side(mp)[(0, 1)]
        assert all(abs(got.get(o, 0.0) - wv) < 1e-12 for o, wv in zip(O, w))
        assert abs(got[ix['PM']]) > 0.01             # the couple is related: she informs him
        assert np.isclose(mp.sigma[0, 1, 1], 2 * Phi[0, 0] - cc @ w)
        g, mu = block(mp, 2)
        pr = mp.priors(g, mu)
        assert pr.free_side[0] == 1 and np.allclose(pr.single[0].sum(-1), 1)


# ---- other family inputs -------------------------------------------------------------------------

def _structure(fam, mo, fa, sex, nodes):
    fs = FamilyStructure.from_pedigree({'mother': mo, 'father': fa, 'sex': sex}, nodes)
    return fi.FamilyGraph.from_structure(fs)


def test_moment_tables_equal_the_pedigree():
    for seed in (4, 5):
        fam, (mo, fa, sex, row, nodes), cs = random_graph(seed)
        sg = _structure(fam, mo, fa, sex, nodes)
        a = M.message_plan(fam, cs)
        # the skeleton couple of each pedigree couple, through a genotyped child's row
        cps, cpp = sg.couples(), fam.couples()
        cs_s = []
        for c in cs:
            k = cpp.children_of(int(c))
            k = k[fam.genotyped[k]]
            cs_s.append(int(cps.of_node[sg.row_node[fam.row[k[0]]]]))
        b = M.message_plan(sg, np.array(cs_s))
        assert np.array_equal(a.side, b.side)
        to_ped = {int(v): int(fam.row_node[sg.row[v]]) for v in b.nodes}
        assert max_w_diff(a, b, to_ped) < 1e-9
        assert np.abs(a.sigma - b.sigma).max() < 1e-9 and np.allclose(a.r2, b.r2, equal_nan=True)
    assert raises(NotImplementedError, M.message_plan, sg, cs_s[:1], form='precision')


def test_pair_tables():
    """from_pairs: two full sibs and their aunt (avuncular to both): one latent parent of the
    sibship has R^2 = 1/4 (she is the aunt's full sib), the other 0."""
    fam = fi.FamilyGraph.from_pairs([0, 0, 1], [1, 2, 2], ['FS', 'AV', 'AV'])
    c = fam.couples().of_node[fam.row_node[[0]]]
    mp = M.message_plan(fam, c)
    assert mp.kind[0] == 'pair'
    assert np.allclose(np.sort(mp.r2[0]), [0.0, 0.25])


def test_ensembles_mix_the_members_priors():
    fam_a, ix = canon(['K0', 'K1', 'A1M', 'C1F'])
    fam_b, _ = canon(['K0', 'K1', 'A1M', 'C1F'],
                     extra=lambda add, i: None)
    # member b: the aunt is the mother's half sib instead (a different grandfather)
    mo, fa = fam_b.mother.copy(), fam_b.father.copy()
    fa[ix['A1M']] = -1
    fam_b = fi.FamilyGraph.from_pedigree(mo, fa, fam_b.row)
    ens = fi.FamilyGraph.from_ensemble([(fam_a, 0.3), (fam_b, 0.7)])
    ca = couple_of(fam_a, ix['PM'], ix['PF'])
    cb = couple_of(fam_b, ix['PM'], ix['PF'])
    cm = couple_of(ens.map, ix['PM'], ix['PF'])
    mix = M.message_plan(ens, cm)
    pa, pb = M.message_plan(fam_a, ca), M.message_plan(fam_b, cb)
    g, mu = block(mix, 9)
    sel = lambda p: g[np.searchsorted(mix.rows, p.rows)]            # noqa: E731
    want = 0.3 * pa.priors(sel(pa), mu).pair + 0.7 * pb.priors(sel(pb), mu).pair
    assert np.allclose(mix.priors(g, mu).pair, want)
    assert np.isclose(pa.r2[0, 0], 0.25) and np.isclose(pb.r2[0, 0], 1 / 16)
    one = fi.FamilyGraph.from_ensemble([(fam_a, 1.0)])
    assert np.allclose(M.message_plan(one, ca).priors(sel(pa), mu).pair,
                       pa.priors(sel(pa), mu).pair)


def test_options_and_errors():
    fam, ix = canon(['K0', 'K1', 'A1M', 'A2M', 'GMM'])
    c = couple_of(fam, ix['PM'], ix['PF'])
    capped = M.message_plan(fam, c, max_relatives=1)
    assert capped.diagnostics['n_sets_capped'] == 1 and np.isclose(capped.r2[0, 0], 0.25)
    famh, ixh = canon(['K0', 'K1', 'HM'], extra=add_half_sib)
    ch = couple_of(famh, ixh['PM'], ixh['PF'])
    assert np.isclose(M.message_plan(famh, ch, degree=1).r2[0, 0], 0.0)       # half sib: degree 2
    assert np.isclose(M.message_plan(famh, ch, degree=2).r2[0, 0], 1 / 16)
    assert raises(ValueError, M.message_plan, fam, c, form='nope')
    assert raises(NotImplementedError, M.message_plan, fam, c, kinship='realized')
    assert raises(ValueError, M.message_plan, fam, [99])
    assert raises(ValueError, M.message_plan, fam, c, max_relatives=0)
    # both parents genotyped: nothing to impute
    fam2, ix2 = canon(['K0', 'PM', 'PF', 'A1M'], n_kids=1)
    m2 = M.message_plan(fam2, couple_of(fam2, ix2['PM'], ix2['PF']))
    assert m2.kind[0] == 'none' and m2.nodes.size == 0
    g, mu = block(m2, 0)
    pr = m2.priors(g, mu)
    assert np.isnan(pr.pair).all() and np.isnan(pr.single).all()


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
