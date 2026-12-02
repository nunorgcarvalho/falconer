"""The Gaussian engine, covariance form (design section 5.4; the glaive port, task FI-3a).

Model.  Under the kinship model, genotypes in a pedigree are jointly Gaussian with
Cov(g_a, g_b) = 2 phi_ab sigma^2 (sigma^2 = 2 p (1 - p) per SNP).  The target of a proband is
the mean parent T = (G_m + G_f) / 2 of its parents (a, b).  For a group of targets and the
set O of genotyped nodes they condition on, in sigma^2 units:

    K   = 2 Phi_OO                                  (relationship matrix of the observed)
    S_t = Phi_{a_t, O} + Phi_{b_t, O}               (Cov(T_t, g_O))
    M   = Cov(T_t, T_t') = (phi_aa' + phi_ab' + phi_ba' + phi_bb') / 2

and the conditional expectation (BLUP) and posterior covariance are

    B = S K^{-1},     T_hat = mu_T + B (g_O - mu_O),     P = M - B S'.

Per target: tau2 = P_tt, theta = 1 - tau2 / Var(T), and
theta_perp = 1 - tau2 / tau2_self, with tau2_self = Var(T) - s_i^2 / (2 phi_ii) the variance
given the representative child i alone (1/4 for an outbred couple; then theta_perp = 2 theta - 1,
glaive's formula).  B does not depend on the SNP: the method is a `LinearPlan`.

Targets.  A proband whose two parents are known nodes targets its couple (full sibs share
one target).  A proband with an unknown parent (-1 in the graph: a distinct founder) gets
its own target, with a *phantom* parent: a founder whose only child is the proband, so
phi(phantom, x) = L_{x, i} / 4 (L the gene-flow matrix of `_kinship.Henderson`).

Groups (what is solved jointly).
  degree=None   the connected component of the pedigree: every genotyped node in it
                (glaive's per-component solve).
  degree=K      the connected component of the genotyped nodes linked by relationships of
                degree <= K (default 3, glaive's): the targets of a component share one
                conditioning set, so their P block is exact.
A component with more than `max_component` genotyped nodes is not solved jointly: each of
its targets conditions on its own neighborhood (the couple's genotyped children and
parents, and the genotyped relatives within degree K of any child; K = 3 when degree is
None), capped at `max_relatives` members of highest s (`_neighborhood`, task FI-7).  Those
targets get tau2 exactly, and P between two of them whose children are within degree K of
each other by the two-conditioning-set formula (`_neighborhood.two_set_pcov`); `solver`
records which way each target went.

The theta_perp decomposition (glaive's sidecar).  For the representative child i of a
target, every other observed node o is given a degree (from 2 phi_oi) and, when the
pedigree makes it certain, a type: FS, par (a parent), offspring (a child of i), avuncular
(a full sib of a parent), grandparent (a parent of a parent), half_sib (shares exactly one
parent), first_cousin (a parent of each are full sibs).  A type reached through a latent
node created by `_augment`'s degree convention (`fam.assumed`) is not certain and counts
by degree only.  The theta_perp of a class is that of the BLUP from {i} plus the class's
nodes, clipped to [0, 1]; degree classes deg_eqK / deg_leqK run to 4.  `classes` lists the
classes that contributed ('self;FS;deg3').

Mean.  The plan is on centered genotypes: T_hat - mu_T = B (g - mu), whatever the mean model
(population, given, or the PC mean of task FI-4 through the engine's non-uniform hook).  The
plan records each target's parent slots (`slots`, -1 for a phantom) and representative row
so a mean model can form mu_T.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ._kinship import degree_of_kinship
from ._neighborhood import cap_groups, neighbor_pairs, pedigree_score, set_pairs, two_set_pcov
from ._plan import LinearPlan, assemble, node_entries

__all__ = ['GaussianPlan', 'covariance_plan', 'THETA_PERP_CLASSES', 'MAX_COMPONENT',
           'MAX_RELATIVES', 'classify', 'targets_of', 'Targets']

THETA_PERP_CLASSES = ('FS', 'par', 'offspring', 'avuncular', 'grandparent', 'half_sib',
                      'first_cousin', 'deg_eq1', 'deg_eq2', 'deg_eq3', 'deg_eq4',
                      'deg_leq1', 'deg_leq2', 'deg_leq3', 'deg_leq4')
MAX_COMPONENT = 2000            # genotyped nodes above which a component is not solved jointly
MAX_RELATIVES = 200             # default cap on a neighborhood's conditioning set (glaive)
_NEIGHBORHOOD_DEGREE = 3        # neighborhoods of oversized components when degree is None
_MAX_CLASS_DEGREE = 4
_W_EPS = 1e-12                  # weights at or below this are dropped from W
_N_REL_EPS = 1e-8               # glaive's threshold for counting a relative as used
_CAT = {c: k for k, c in enumerate(THETA_PERP_CLASSES)}
_TYPE_CAT = {'FS': 'FS', 'parent': 'par', 'offspring': 'offspring', 'avuncular': 'avuncular',
             'grandparent': 'grandparent', 'half_sib': 'half_sib',
             'first_cousin': 'first_cousin'}


@dataclass
class GaussianPlan(LinearPlan):
    """A `LinearPlan` from the Gaussian engine, with what the covariance form adds:

    slots          (t, 2) int64 parent nodes [mother, father] of each target, -1 for a phantom
                   (an unknown parent: a founder whose only child is `rep`)
    rep            (t,) int64 node of the representative child (smallest genotype row among
                   the couple's genotyped children; the proband for a phantom target)
    rep_row        (t,) int64 its genotype row
    group          (t,) int64 group (jointly solved set) of each target
    solver         (t,) str 'component' (solved jointly with its group; exact P block) or
                   'neighborhood' (its own conditioning set; two-set P with its neighbors)
    tau2_self      (t,) the posterior variance from the representative child alone
    theta_perp_by  (t, len(categories)) theta_perp per relationship class, or None
    classes        (t,) str classes that contributed, ';'-joined, or None
    categories     names of the columns of theta_perp_by (THETA_PERP_CLASSES)

    `pcov` is the block-diagonal P over targets (CSR, sigma^2 units)."""
    slots: np.ndarray = None
    rep: np.ndarray = None
    rep_row: np.ndarray = None
    group: np.ndarray = None
    solver: np.ndarray = None
    tau2_self: np.ndarray = None
    theta_perp_by: np.ndarray = None
    classes: np.ndarray = None
    categories: tuple = THETA_PERP_CLASSES


# ---- targets -----------------------------------------------------------------------------------

@dataclass
class Targets:
    """Targets of probands: one per couple, or one per proband with an unknown parent.

    slots (t, 2) parent nodes (-1 phantom); rep (t,) representative child node;
    couple (t,) couple index or -1; target (p,) target of each proband."""
    slots: np.ndarray
    rep: np.ndarray
    couple: np.ndarray
    target: np.ndarray

    @property
    def n(self):
        return int(self.rep.size)


def targets_of(fam, probands):
    """The `Targets` of `probands` (sorted genotype rows, all in the graph), ordered by the
    genotype row of their representative child."""
    pp = fam.parents_of(probands)
    if np.any(pp.node < 0):
        raise ValueError('a proband is not in the family graph')
    cp = fam.couples()
    has_c = pp.couple >= 0
    key = np.where(has_c, pp.couple, cp.n + pp.node)
    ukey, inv = np.unique(key, return_inverse=True)
    inv = inv.ravel()
    t = ukey.size
    is_c = ukey < cp.n
    couple = np.where(is_c, ukey, -1).astype(np.int64)
    slots = np.full((t, 2), -1, dtype=np.int64)
    rep = np.empty(t, dtype=np.int64)
    if is_c.any():
        cc = ukey[is_c]
        slots[is_c, 0] = cp.mother[cc]
        slots[is_c, 1] = cp.father[cc]
        # representative: the couple's genotyped child with the smallest genotype row
        kids = cp.children
        owner = np.repeat(np.arange(cp.n), np.diff(cp.indptr))
        r = fam.row[kids]
        ok = r >= 0
        best = np.full(cp.n, -1, dtype=np.int64)
        o = np.lexsort((r[ok], owner[ok]))
        ko, kn = owner[ok][o], kids[ok][o]
        first = np.concatenate([[True], ko[1:] != ko[:-1]]) if ko.size else np.zeros(0, bool)
        best[ko[first]] = kn[first]
        rep[is_c] = best[cc]
    if (~is_c).any():
        nn = ukey[~is_c] - cp.n
        slots[~is_c, 0] = fam.mother[nn]
        slots[~is_c, 1] = fam.father[nn]
        rep[~is_c] = nn
    order = np.argsort(fam.row[rep], kind='stable')
    newpos = np.empty(t, dtype=np.int64)
    newpos[order] = np.arange(t)
    return Targets(slots=slots[order], rep=rep[order], couple=couple[order],
                   target=newpos[inv].astype(np.int64))


# ---- groups --------------------------------------------------------------------------------------

def _children_nodes(fam, tg, t):
    """Genotyped children of target t (its couple's genotyped children, or the proband)."""
    c = tg.couple[t]
    if c < 0:
        return np.array([tg.rep[t]], dtype=np.int64)
    cp = fam.couples()
    kids = cp.children_of(c)
    # fam.row at the children only: fam.genotyped builds an (N,) mask per call, which made
    # the per-target loops quadratic in the cohort size
    return kids[fam.row[kids] >= 0]


def _groups(fam, tg, degree, max_component):
    """The jointly solved groups: a list of (observed nodes, target indices, solver)."""
    lab = fam.components().label
    gen = fam.genotyped
    comp_of_t = lab[tg.rep]
    want = np.zeros(lab.max() + 1 if lab.size else 0, dtype=bool)
    want[comp_of_t] = True
    cand = np.flatnonzero(gen & want[lab]) if lab.size else np.zeros(0, np.int64)
    rel = None
    if degree is None:
        glab_c = lab[cand]
    else:
        rel = fam.relatives(cand, int(degree), min_degree=1, genotyped_only=True)
        pos = np.full(fam.n_nodes, -1, dtype=np.int64)
        pos[cand] = np.arange(cand.size)
        r = np.repeat(np.arange(cand.size), np.diff(rel.indptr))
        c = pos[rel.nodes]
        ok = c >= 0
        g = sp.csr_matrix((np.ones(int(ok.sum())), (r[ok], c[ok])), shape=(cand.size,) * 2)
        _, glab_c = connected_components(g, directed=False)
    gl = np.full(fam.n_nodes, -1, dtype=np.int64)
    gl[cand] = glab_c
    o = np.lexsort((cand, glab_c))
    sc, sl = cand[o], glab_c[o]
    starts = np.flatnonzero(np.concatenate([[True], sl[1:] != sl[:-1]])) if sl.size else \
        np.zeros(0, np.int64)
    bounds = np.concatenate([starts, [sl.size]])
    members = {int(sl[a]): sc[a:b] for a, b in zip(bounds[:-1], bounds[1:])}
    tgl = gl[tg.rep]
    out = []
    big_targets = []
    for g_lab in np.unique(tgl):
        ts = np.flatnonzero(tgl == g_lab)
        obs = members[int(g_lab)]
        if obs.size <= max_component:
            out.append((obs, ts, 'component'))
        else:
            big_targets.append(ts)
    if big_targets:
        kdeg = _NEIGHBORHOOD_DEGREE if degree is None else int(degree)
        if rel is None or degree is None:
            rel = fam.relatives(cand, kdeg, min_degree=1, genotyped_only=True)
        rpos = np.full(fam.n_nodes, -1, dtype=np.int64)
        rpos[cand] = np.arange(cand.size)
        for t in np.sort(np.concatenate(big_targets)):
            kids = _children_nodes(fam, tg, t)
            parts = [kids] + [rel.of(int(rpos[k]))[0] for k in kids]
            sl_ = tg.slots[t]
            parts.append(sl_[(sl_ >= 0)][gen[sl_[sl_ >= 0]]])
            out.append((np.unique(np.concatenate(parts)), np.array([t]), 'neighborhood'))
    return out


# ---- kinship of a group, phantoms included ------------------------------------------------------

class _GroupKin:
    """Kinship among a group's real nodes R (observed nodes and known parent slots) and its
    targets' parent slots, phantoms included.  `phi` (|R|, |R|) dense; `slot_r` (2t, |R|)
    kinship of each slot (target-major: mother, father) with R; `slot_slot` (2t, 2t)."""

    def __init__(self, fam, obs, ts, tg, R, phi):
        slots = tg.slots[ts]                                     # (t, 2)
        self.R = R
        self.obs_pos = np.searchsorted(R, obs)
        self.phi = phi
        L = fam.henderson.L
        t = ts.size
        flat = slots.reshape(-1)                                 # (2t,)
        rep2 = np.repeat(tg.rep[ts], 2)
        phantom = flat < 0
        sr = np.empty((2 * t, R.size))
        if (~phantom).any():
            sr[~phantom] = self.phi[np.searchsorted(R, flat[~phantom])]
        if phantom.any():
            # phi(phantom parent of i, x) = L[x, i] / 4
            pr = rep2[phantom]
            sr[phantom] = 0.25 * _l_entries(L, R, pr).T
        self.slot_r = sr
        ss = np.empty((2 * t, 2 * t))
        rp = ~phantom
        if rp.any():
            pos = np.searchsorted(R, flat[rp])
            ss[np.ix_(rp, rp)] = self.phi[np.ix_(pos, pos)]
        if phantom.any():
            if rp.any():
                cross = 0.25 * _l_entries(L, flat[rp], rep2[phantom])      # (n_real, n_ph)
                ss[np.ix_(rp, phantom)] = cross
                ss[np.ix_(phantom, rp)] = cross.T
            ss[np.ix_(phantom, phantom)] = 0.5 * np.eye(int(phantom.sum()))
        self.slot_slot = ss


def _l_entries(L, xs, cols):
    """(len(xs), len(cols)) dense block of L at rows xs and columns cols."""
    xs = np.asarray(xs, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if not xs.size or not cols.size:
        return np.zeros((xs.size, cols.size))
    return L[xs][:, cols].toarray()


def _moments(gk):
    """(K, S, M) of a group from its _GroupKin (sigma^2 units)."""
    o = gk.obs_pos
    K = 2.0 * gk.phi[np.ix_(o, o)]
    sr = gk.slot_r[:, o]
    S = sr[0::2] + sr[1::2]
    ss = gk.slot_slot
    M = 0.5 * (ss[0::2, 0::2] + ss[0::2, 1::2] + ss[1::2, 0::2] + ss[1::2, 1::2])
    return K, S, M


def _solve(K, S):
    """B = S K^{-1} for a stack (g, o, o), (g, t, o); a singular K falls back to lstsq."""
    try:
        return np.linalg.solve(K, S.transpose(0, 2, 1)).transpose(0, 2, 1)
    except np.linalg.LinAlgError:
        out = np.empty_like(S)
        for k in range(K.shape[0]):
            out[k] = np.linalg.lstsq(K[k], S[k].T, rcond=None)[0].T
        return out


# ---- classification and the decomposition ------------------------------------------------------

def classify(fam, rep, slots, others, two_phi, assumed=None):
    """(degree, type) of each node in `others` relative to the representative child `rep` of
    a target with parent nodes `slots` ([mother, father], -1 phantom); `two_phi` (len(others),)
    is 2 phi(o, rep).  type is one of 'FS', 'parent', 'offspring', 'avuncular',
    'grandparent', 'half_sib', 'first_cousin', or None (degree only); degree is -1 when
    unrelated.  `assumed` (N,) bool marks latent nodes of the degree convention (types through
    them are not certain).  glaive's classify_relative, on a FamilyGraph."""
    mo, fa = fam.mother, fam.father
    asm = assumed if assumed is not None else np.zeros(fam.n_nodes, dtype=bool)
    a, b = int(slots[0]), int(slots[1])
    real = [s for s in (a, b) if s >= 0]
    deg = np.where(two_phi > 1e-6, degree_of_kinship(0.5 * np.asarray(two_phi, float)), -1)
    types = []
    for k, o in enumerate(np.asarray(others, dtype=np.int64)):
        om, of_ = int(mo[o]), int(fa[o])
        opar = {x for x in (om, of_) if x >= 0}
        t = None
        if a >= 0 and b >= 0 and opar == {a, b}:
            t = 'FS'
        elif o in real:
            t = 'parent'
        elif rep in opar:
            t = 'offspring'
        else:
            for p in real:
                # o shares both parents with a parent of the couple (a full-sib link is
                # certain whatever wiring later reached those parents), or is its parent
                pp_ = {x for x in (int(mo[p]), int(fa[p])) if x >= 0}
                if len(pp_) == 2 and opar == pp_ and o != p:
                    t = 'avuncular'
                    break
                if o in pp_:
                    t = 'grandparent'
                    break
            if t is None:
                shared = set(real) & opar
                if len(shared) == 1 and not asm[next(iter(shared))]:
                    t = 'half_sib'
            if t is None:
                for s1 in real:
                    g1 = (int(mo[s1]), int(fa[s1]))
                    if g1[0] < 0 or g1[1] < 0:
                        continue
                    for s2 in opar:
                        g2 = (int(mo[s2]), int(fa[s2]))
                        if set(g1) == set(g2) and not (asm[g1[0]] or asm[g1[1]]):
                            t = 'first_cousin'
                            break
                    if t is not None:
                        break
        if t in ('FS', 'parent', 'offspring'):
            deg[k] = 1
        types.append(t)
    return deg, types


def _decompose(fam, gk, K, S_t, rep, slots, var_t, tau2_self, assumed):
    """theta_perp per class and the classes string of one target (see the module docstring)."""
    R, o = gk.R, gk.obs_pos
    obs = R[o]
    i = int(np.flatnonzero(obs == rep)[0])
    # only relatives of the representative can have a type or a degree
    others = np.flatnonzero((obs != rep) & (K[:, i] > 1e-6))
    two_phi = K[others, i]
    deg, types = classify(fam, rep, slots, obs[others], two_phi, assumed)
    members = {c: [] for c in THETA_PERP_CLASSES}
    classes = {'self'}
    for k, (d, ty) in enumerate(zip(deg, types)):
        j = int(others[k])
        if ty is not None:
            classes.add(ty)
            members[_TYPE_CAT[ty]].append(j)
        if 1 <= d <= _MAX_CLASS_DEGREE:
            members['deg_eq%d' % d].append(j)
            for kk in range(d, _MAX_CLASS_DEGREE + 1):
                members['deg_leq%d' % kk].append(j)
            if ty is None:
                classes.add('deg%d' % d)
    out = np.zeros(len(THETA_PERP_CLASSES))
    done = {}                       # classes often share a node set (FS = deg_eq1 = ...)
    for c, js in members.items():
        if not js:
            continue
        key = tuple(sorted(js))
        if key not in done:
            idx = np.array([i] + list(key))
            s = S_t[idx]
            sks = float(s @ np.linalg.solve(K[np.ix_(idx, idx)], s))
            done[key] = min(max(1.0 - (var_t - sks) / tau2_self, 0.0), 1.0)
        out[_CAT[c]] = done[key]
    return out, ';'.join(sorted(classes))


# ---- the plan --------------------------------------------------------------------------------------

def _nb_pairs(fam, tg, degree, ts, uncapped):
    """Positions (a, b) in `ts` of the neighborhood-target pairs that get a two-set entry:
    from the uncapped sets (`uncapped`: target -> set, from `_groups`) when given, else by a
    relatives search (`neighbor_pairs`)."""
    kids = [_children_nodes(fam, tg, int(x)) for x in ts]
    if uncapped is not None:
        return set_pairs(fam.n_nodes, [uncapped[int(x)] for x in ts], kids)
    kdeg = _NEIGHBORHOOD_DEGREE if degree is None else int(degree)
    return neighbor_pairs(fam, kids, kdeg)


def _uncapped_sets(groups):
    """Target -> its uncapped neighborhood set, for the neighborhood groups of `_groups`."""
    return {int(ts[0]): obs for obs, ts, how in groups if how == 'neighborhood'}


def _two_set(fam, tg, degree, nb_t, nb_nodes, nb_w, structure, uncapped=None):
    """Two-set P between the neighborhood targets `nb_t` (sets `nb_nodes`, weights `nb_w`)
    whose genotyped children are within the neighborhood degree: (rows, cols, values), rows
    < cols, target indices.  `uncapped`: the targets' sets before the cap (`_uncapped_sets`),
    which give the pairs without a second relatives search."""
    ts = np.asarray(nb_t, dtype=np.int64)
    a, b = _nb_pairs(fam, tg, degree, ts, uncapped)
    v = two_set_pcov(fam, tg, ts, nb_nodes, nb_w, a, b, structure)
    return ts[a], ts[b], v


def _solver_diagnostics(groups, max_relatives, n_capped, n_pairs):
    """The per-component solver choice (design 8.6): how many groups were solved jointly,
    how many targets on their own neighborhood sets, the cap, and the two-set pairs."""
    n_comp = sum(1 for g in groups if g[2] == 'component')
    nb = [g[0].size for g in groups if g[2] == 'neighborhood']
    return {'solvers': {'component': n_comp, 'neighborhood': len(nb)},
            'max_relatives': None if max_relatives is None else int(max_relatives),
            'n_sets_capped': int(n_capped),
            'max_neighborhood_obs': int(max(nb, default=0)),
            'pcov_two_set_pairs': int(n_pairs)}


def _group_nodes(obs, ts, tg):
    """Sorted real nodes of a group: its observed nodes and its targets' known parents."""
    slots = tg.slots[ts]
    return np.unique(np.concatenate([obs, slots[slots >= 0]]))


def _group_phis(fam, Rs):
    """Dense kinship matrices among each node set in `Rs`, from one batched kinship call."""
    ia, ib, sizes = [], [], []
    for R in Rs:
        a, b = np.triu_indices(R.size)
        ia.append(R[a])
        ib.append(R[b])
        sizes.append(a.size)
    if not Rs:
        return []
    v = fam.kinship(np.concatenate(ia), np.concatenate(ib))
    out, off = [], 0
    for R, n in zip(Rs, sizes):
        a, b = np.triu_indices(R.size)
        m = np.empty((R.size, R.size))
        m[a, b] = v[off:off + n]
        m[b, a] = v[off:off + n]
        out.append(m)
        off += n
    return out


def covariance_plan(fam, probands, *, degree=3, max_component=MAX_COMPONENT, decompose=True,
                    pcov=True, key='glaive', max_relatives=None):
    """The covariance-form Gaussian plan (a `GaussianPlan`) for `probands` (sorted distinct
    genotype rows in `fam`): see the module docstring.

    degree         relationships of degree <= degree link a group (default 3); None: the
                   pedigree's connected components
    max_component  groups with more genotyped nodes than this go to per-target neighborhoods
    decompose      compute the theta_perp decomposition (`theta_perp_by`, `classes`)
    pcov           return the posterior covariance P over targets (exact blocks of the
                   components; two-set entries between neighborhood targets)
    max_relatives  cap on the size of a neighborhood set (None: no cap)"""
    probands = np.asarray(probands, dtype=np.int64).reshape(-1)
    tg = targets_of(fam, probands)
    t = tg.n
    groups = _groups(fam, tg, degree, int(max_component))
    uncapped = _uncapped_sets(groups)
    groups, n_capped = cap_groups(groups, tg.rep, pedigree_score(fam, tg), max_relatives)
    assumed = getattr(fam, 'assumed', None)

    tau2 = np.empty(t)
    var_t = np.empty(t)
    tau2_self = np.empty(t)
    group = np.empty(t, dtype=np.int64)
    solver = np.empty(t, dtype=object)
    by = np.full((t, len(THETA_PERP_CLASSES)), np.nan) if decompose else None
    classes = np.empty(t, dtype=object) if decompose else None
    ent_t, ent_n, ent_w = [], [], []
    p_rows, p_cols, p_vals = [], [], []
    n_rel = np.zeros(t)
    eff_n = np.zeros(t)
    nb_t, nb_nodes, nb_w = [], [], []

    # moments of every group, then batched solves by (n_obs, n_targets)
    Rs = [_group_nodes(obs, ts, tg) for obs, ts, _ in groups]
    phis = _group_phis(fam, Rs)
    mom = []
    for g, (obs, ts, how) in enumerate(groups):
        gk = _GroupKin(fam, obs, ts, tg, Rs[g], phis[g])
        K, S, M = _moments(gk)
        mom.append((gk, K, S, M))
    shape_of = {}
    for g, (_, K, S, _) in enumerate(mom):
        shape_of.setdefault(S.shape, []).append(g)
    Bs = [None] * len(groups)
    for shp, gs in sorted(shape_of.items()):
        Ks = np.stack([mom[g][1] for g in gs])
        Ss = np.stack([mom[g][2] for g in gs])
        Bb = _solve(Ks, Ss)
        for k, g in enumerate(gs):
            Bs[g] = Bb[k]

    for g, ((obs, ts, how), (gk, K, S, M), B) in enumerate(zip(groups, mom, Bs)):
        P = M - B @ S.T
        P = 0.5 * (P + P.T)
        obs_n = gk.R[gk.obs_pos]
        rep_pos = np.searchsorted(obs_n, tg.rep[ts])
        v = np.diag(M).copy()
        s_rep = S[np.arange(ts.size), rep_pos]
        k_rep = K[rep_pos, rep_pos]
        tau2[ts] = np.diag(P)
        var_t[ts] = v
        tau2_self[ts] = v - s_rep ** 2 / k_rep
        group[ts] = g
        solver[ts] = how
        for k, tt in enumerate(ts):
            w = B[k]
            keep = np.abs(w) > _W_EPS
            ent_t.append(np.full(int(keep.sum()), tt))
            ent_n.append(obs_n[keep])
            ent_w.append(w[keep])
            used = np.abs(w) > _N_REL_EPS
            n_rel[tt] = used.sum()
            eff_n[tt] = (w.sum() ** 2) / (np.sum(w ** 2) + 1e-30) if used.any() else 0.0
            if decompose:
                by[tt], classes[tt] = _decompose(fam, gk, K, S[k], int(tg.rep[tt]), tg.slots[tt],
                                                 v[k], tau2_self[tt], assumed)
        if pcov:
            if how == 'component':
                r, c = np.meshgrid(ts, ts, indexing='ij')
                p_rows.append(r.ravel())
                p_cols.append(c.ravel())
                p_vals.append(P.ravel())
            else:
                p_rows.append(ts)
                p_cols.append(ts)
                p_vals.append(np.diag(P))
                nb_t.append(int(ts[0]))
                nb_nodes.append(obs_n)
                nb_w.append(B[0])
    n_pairs = 0
    if pcov and len(nb_t) > 1:
        r_, c_, v_ = _two_set(fam, tg, degree, nb_t, nb_nodes, nb_w, structure=False,
                              uncapped=uncapped)
        p_rows += [r_, c_]
        p_cols += [c_, r_]
        p_vals += [v_, v_]
        n_pairs = r_.size

    # W on genotype rows: an MZ node's weight is split among its rows
    if ent_t:
        et, en, ew = np.concatenate(ent_t), np.concatenate(ent_n), np.concatenate(ent_w)
    else:
        et, en, ew = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
    idx, rows, w = node_entries(fam, en, ew)
    rows_u, W = assemble(t, et[idx], rows, w)
    with np.errstate(divide='ignore', invalid='ignore'):
        theta = 1.0 - tau2 / var_t
        theta_perp = 1.0 - tau2 / tau2_self
    pc = None
    if pcov:
        pc = sp.csr_matrix((np.concatenate(p_vals) if p_vals else np.zeros(0),
                            (np.concatenate(p_rows) if p_rows else np.zeros(0, np.int64),
                             np.concatenate(p_cols) if p_cols else np.zeros(0, np.int64))),
                           shape=(t, t))
        pc.sort_indices()
    # status: a genotyped parent enters exactly (the BLUP passes it through), else imputed
    sl = tg.slots[tg.target]
    status = np.where((sl >= 0) & fam.genotyped[np.maximum(sl, 0)], 0, 1).astype(np.int8)
    rep_row = fam.row[tg.rep]
    tid = np.where(tg.couple >= 0, np.char.add('c', rep_row.astype(str)),
                   np.char.add('p', rep_row.astype(str)))
    n_nb = int(np.sum(solver == 'neighborhood'))
    diag = {'n_groups': len(groups), 'max_group_obs': int(max((g[0].size for g in groups),
                                                               default=0)),
            'n_targets_neighborhood': n_nb,
            'n_targets_phantom_parent': int(np.sum(tg.slots < 0, axis=1).astype(bool).sum()),
            'degree': None if degree is None else int(degree)}
    diag.update(_solver_diagnostics(groups, max_relatives, n_capped, n_pairs))
    return GaussianPlan(
        key=key, rows=rows_u, W=W, probands=probands, target=tg.target, theta=theta,
        theta_perp=theta_perp, tau2=tau2, status=status, var_target=var_t,
        n_relatives=n_rel, eff_n_relatives=eff_n, target_ids=tid, weights='blup', pcov=pc,
        diagnostics=diag, slots=tg.slots, rep=tg.rep, rep_row=rep_row, group=group,
        solver=solver.astype(str), tau2_self=tau2_self, theta_perp_by=by,
        classes=None if classes is None else classes.astype(str))
