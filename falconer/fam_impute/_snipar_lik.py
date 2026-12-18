r"""snipar's pair likelihoods over ordered parental genotypes, and the posterior under any prior
(task HB-1 of `snipar_rel`; design notes/fam_impute/hybrid_design.md, sections 2 and 3).

At one locus, the genotyped children of a nuclear family are independent of the genotyped
relatives outside it given the two parents' genotypes, so the posterior of the latent parents
factorizes:
$$\Pr(G_M=a,G_F=c\mid D_k,D_{\rm rel})\ \propto\ L_k(a,c)\,\pi(a,c),$$
with $L_k$ the likelihood of what snipar's core uses for pair $k$ (the two children's
genotypes, their IBD state, the genotyped parent, and in phased mode which haplotypes they
share) and $\pi$ the prior from the relatives (HB-2).  snipar's core is the special case
$\pi=\mathrm{HWE}(f)\otimes\mathrm{HWE}(f)$; `_snipar_pcov` (F5) evaluates that case as
polynomials in $f$.  This module keeps the core's structure (the pair list of one IBD state,
the average over its pairs, the self pairs, the backup and the Mendelian checks, as F5 mirrors
them) and replaces the prior:

* Unphased pairs: tables `lik_tables()`, $L_s[\text{code}][a,c]=\Pr(g_1,g_2\mid G_M=a,G_F=c,s)$
  with no genotyped parent and $L_s[\text{code}][c]=\Pr(g_1,g_2\mid g_p,G_{\rm mis}=c,s)$ with
  one.  The inheritance patterns of a state are equally likely (snipar's model), so these are
  symmetric in the two parents, but they are kept over ordered $(a,c)$: with side-specific
  priors the two latent parents are no longer exchangeable, and the per-parent margins differ.
* Phased IBD1 with no genotyped parent: the shared haplotype carries allele $x$ from one parent,
  who is the mother or the father with probability 1/2 each (phased data carry no parent of
  origin), and the other parent transmitted distinct copies $y_1,y_2$:
  $$L(a,c)=\tfrac12\big[t_a(x)\,d_c(y_1,y_2)+t_c(x)\,d_a(y_1,y_2)\big],$$
  $t_a(x)$ the probability that a parent of genotype $a$ transmits allele $x$, and $d_c(y_1,y_2)$
  that one of genotype $c$ transmits distinct copies $y_1$, $y_2$.  The core's shortcut
  ($x+y_1+y_2+f$) is this posterior under Hardy-Weinberg priors.
* Phased branches with one genotyped parent: the parent-offspring haplotype IBD fixes which
  allele came from the missing parent, so $L(c)=d_c(y_1,y_2)$ (case A of IBD1: she transmitted
  distinct copies), $t_c(x)$ (case B of IBD1: she transmitted $x$ to both) or $t_c(y)$ (IBD2).
* Backup (no IBD information): $\prod_k\Pr(g_k\mid a,c)$ over the called children, the exact
  single-locus posterior given all children.

Priors (`ParentPrior`) are per family and core SNP: a law on $\{0,1,2\}$ for each side, mother
and father, or an ordered $3\times3$ joint law for chosen families (a related couple).  In a
family with one genotyped parent the missing parent's side is used (a joint law is conditioned
on the genotyped parent's call); the genotyped parent's side is used only at SNPs where her call
is missing, where the core falls back to the no-parent branch.

`block_posterior(..., prior=None)` rebuilds the core's own Hardy-Weinberg priors branch by
branch (float32 frequencies in the pair branches, the children's frequency in both backups,
`mate_freqs` for the missing parent), and so reproduces F5 and the core in every cell.

One reading of the core is a choice, `core_hap_read`.  In the one-parent phased IBD1 case B the
missing parent's shared allele is sib 2's haplotype at the index of the shared haplotype in
sib 2 (`phased_gts[sib2, snp, sibship_shared_allele_sib2]`, as fixed in the fork).  Before that
fix the core read sib 2's haplotype at the index of sib 1's shared haplotype, which is the
shared allele only when the two sibs carry it at the same haplotype index; otherwise it is the
allele the genotyped parent gave sib 2.  `core_hap_read=False` (default) reads the shared
haplotype, so that a family with Hardy-Weinberg priors equals the fixed snipar; True keeps the
earlier core's read and matches only a snipar build without the fix.

Data that are impossible under the prior (zero likelihood times prior) make a pair unusable:
in the unphased branches the cell is NaN, as the core does for a Mendelian-inconsistent pair;
in the phased branches the pair is skipped, as the core skips a pair with inconsistent
haplotype IBD."""
import functools
import itertools
from collections import namedtuple

import numpy as np

NAN_INT = -11                      # snipar.config.nan_integer
_HAPS = ((0, 0), (0, 1), (1, 0), (1, 1))          # the core's haplotype pair order h00..h11
# prob_offspring_on_parent[i, j, k] of the core
_TRANS = np.array([[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 1.0, 0.0]],
                   [[0.5, 0.5, 0.0], [0.25, 0.5, 0.25], [0.0, 0.5, 0.5]],
                   [[0.0, 1.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]]])
# one-parent cases the core writes as a constant (no ratio in f): gp=0 with children (0,1);
# gp=1 with (0,0) or (2,2); gp=2 with (1,2), at IBD1.
_PAR1_CONST = frozenset([0 * 9 + 0 * 3 + 1, 0 * 9 + 1 * 3 + 0, 1 * 9 + 0, 1 * 9 + 2 * 3 + 2,
                         2 * 9 + 1 * 3 + 2, 2 * 9 + 2 * 3 + 1])


def _ratio_mask(kind, state):
    """(n_codes,) bool: the core's formula for the code is a ratio in f."""
    if kind == 'sib' or state == 0:
        return np.zeros(27 if kind == 'par' else 9, dtype=bool)
    r = np.ones(27, dtype=bool)
    if state == 1:
        r[list(_PAR1_CONST)] = False
    return r


def hap_ibd(h1, h2, half_window, threshold):
    """The core's haplotype IBD along the last axis: the share of agreeing sites in the window
    [i - half_window, i + half_window] (clipped to the array) above `threshold`, and the two
    alleles equal at i.  Missing codes compare like values, as in the core."""
    eq = (h1 == h2)
    L = eq.shape[-1]
    cum = np.concatenate([np.zeros(eq.shape[:-1] + (1,), dtype=np.int64),
                          np.cumsum(eq, axis=-1, dtype=np.int64)], axis=-1)
    i = np.arange(L)
    lo, hi = np.maximum(0, i - half_window), np.minimum(L, i + half_window + 1)
    pct = (cum[..., hi] - cum[..., lo]) / (hi - lo).astype(np.float64)
    return (pct > threshold) & eq


class SniparFamilies:
    """The core's families grouped by number of children and kind, from `impute_arrays`'
    output: `offspring[f]` the local rows of family f's children (the core's order), `parent[f]`
    the local row of its genotyped parent (-1 none).  `iid` labels the local rows (the ids in
    the IBD dictionary)."""

    def __init__(self, offspring, parent, iid):
        parent = np.asarray(parent, dtype=np.int64)
        self.n = parent.size
        self.iid = np.asarray(iid).astype(str)
        self.groups = []
        k_of = np.array([len(o) for o in offspring], dtype=np.int64)
        keys = []
        for k in np.unique(k_of):
            for single in (False, True):
                fams = np.flatnonzero((k_of == k) & ((parent >= 0) == single))
                if not fams.size:
                    continue
                kids = np.array([offspring[f] for f in fams], dtype=np.int64).reshape(fams.size, k)
                I, J = [], []
                for i in range(1, k):
                    for j in range(i):
                        I.append(i)
                        J.append(j)
                I, J = np.array(I, dtype=np.int64), np.array(J, dtype=np.int64)
                pid = np.arange(len(keys), len(keys) + fams.size * I.size).reshape(fams.size, I.size)
                for r in range(fams.size):
                    for i, j in zip(I, J):
                        keys.append((self.iid[kids[r, i]], self.iid[kids[r, j]]))
                self.groups.append(dict(k=int(k), single=single, fam=fams, kids=kids,
                                        parent=parent[fams], I=I, J=J, pid=pid))
        self.pair_keys = keys
        self._seg_key, self._seg = None, None

    def _segments(self, ibd):
        if self._seg_key is ibd:
            return self._seg
        st, en, sv, ptr = [], [], [], [0]
        for a, b in self.pair_keys:
            s = ibd.get((a, b))
            if s is None:
                s = ibd.get((b, a))
            if s:
                s = np.asarray(s, dtype=np.int64).reshape(-1, 3)
                o = np.argsort(s[:, 0], kind='stable')
                st.append(s[o, 0])
                en.append(s[o, 1])
                sv.append(s[o, 2])
                ptr.append(ptr[-1] + s.shape[0])
            else:
                ptr.append(ptr[-1])
        cat = (lambda x: np.concatenate(x) if x else np.zeros(0, dtype=np.int64))
        self._seg = (cat(st), cat(en), cat(sv), np.asarray(ptr, dtype=np.int64))
        self._seg_key = ibd
        return self._seg

    def states(self, ibd, pos):
        """(n_pairs, b) int8 IBD state of each pair at `pos`, -1 where no segment covers it."""
        npair = len(self.pair_keys)
        pos = np.asarray(pos, dtype=np.int64)
        out = np.full((npair, pos.size), -1, dtype=np.int8)
        if not npair or not pos.size or not ibd:
            return out
        st, en, sv, ptr = self._segments(ibd)
        if not st.size:
            return out
        base = int(max(st.max(), en.max(), pos.max())) + 2
        key = np.repeat(np.arange(npair, dtype=np.int64), np.diff(ptr)) * base + st
        step = max(1, (1 << 21) // max(pos.size, 1))
        for a in range(0, npair, step):
            p = np.arange(a, min(npair, a + step), dtype=np.int64)
            q = p[:, None] * base + pos[None, :]
            g = np.searchsorted(key, q, side='right') - 1
            ok = (g >= ptr[p][:, None]) & (g >= 0)
            gs = np.maximum(g, 0)
            ok &= en[gs] >= pos[None, :]
            out[p] = np.where(ok, sv[gs], -1).astype(np.int8)
        return out


def _agg(mask, mu, V):
    """(mean, mean V, spread, K) over the axis-1 entries selected by `mask`."""
    K = mask.sum(1)
    Ks = np.maximum(K, 1)
    m = np.where(mask, mu, 0.0).sum(1) / Ks
    v = np.where(mask, V, 0.0).sum(1) / Ks
    d = np.where(mask, (mu - m[:, None]) ** 2, 0.0).sum(1) / Ks
    return m, v, d, K


def _possible(child, parent):
    """The core's is_possible_child (False where either call is missing)."""
    return (((parent == 2) & (child >= 1) & (child <= 2)) | ((parent == 1) & (child >= 0) & (child <= 2))
            | ((parent == 0) & (child >= 0) & (child <= 1)))

# ordered allele pairs of a genotype
_ORD = {0: ((0, 0),), 1: ((0, 1), (1, 0)), 2: ((1, 1),)}
# t[a, x]: a parent of genotype a transmits allele x
_T1 = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
# d[c, y1, y2]: a parent of genotype c transmits her two distinct copies, y1 to one child and
# y2 to the other
_D2 = np.zeros((3, 2, 2))
_D2[0, 0, 0] = 1.0
_D2[1, 0, 1] = _D2[1, 1, 0] = 0.5
_D2[2, 1, 1] = 1.0
_CLIP = 1e-6                         # F5's clip of f inside (0, 1) for the enumerated tables

# Constant moment contraction matrices over ordered parental genotypes (a, c) -> idx = 3*a + c
_S_AC = np.array([a + c for a in range(3) for c in range(3)], dtype=np.float64)
_S2_AC = _S_AC * _S_AC
_M_AC = np.array([a for a in range(3) for c in range(3)], dtype=np.float64)
_MOM2 = np.ascontiguousarray(np.column_stack([np.ones(9), _S_AC, _S2_AC, _M_AC]))       # (9, 4)
_MOM2_33 = _MOM2.reshape(3, 3, 4)                                                        # (3, 3, 4)
_MOM1 = np.array([[1.0, 0.0, 0.0],
                  [1.0, 1.0, 1.0],
                  [1.0, 2.0, 4.0]], dtype=np.float64)                                    # (3, 3)
_TRANS_G = np.ascontiguousarray(_TRANS.transpose(2, 0, 1))                               # (3_g, 3_a, 3_c)
_TRANS_P = np.ascontiguousarray(_TRANS.transpose(0, 2, 1))                               # (3_gp, 3_g, 3_c)


@functools.lru_cache(maxsize=None)
def lik_tables():
    r"""Pair likelihoods over ordered parental genotypes, per IBD state s = 0, 1, 2:
    {('sib', s): (9, 3, 3) array L[g1*3 + g2, a, c] = P(g1, g2 | G_M = a, G_F = c, s);
     ('par', s): (27, 3) array L[gp*9 + g1*3 + g2, c] = P(g1, g2 | g_p, G_mis = c, s)}.
    A parent's two alleles are in either order with equal weight, and the inheritance patterns
    of a state (child 1 takes copy a1 of one parent and b1 of the other, child 2 a2 and b2;
    s = [a1 == a2] + [b1 == b2]) are equally likely.  Each table sums to 1 over the codes.
    Contracted with Hardy-Weinberg priors they are F5's `pair_tables` divided by the number of
    patterns of the state (4, 8, 4)."""
    pats = [p for p in itertools.product((0, 1), repeat=4)]
    npat = {s: sum(((a1 == a2) + (b1 == b2)) == s for a1, b1, a2, b2 in pats) for s in range(3)}
    out = {}
    for s in range(3):
        sp = [p for p in pats if (p[0] == p[2]) + (p[1] == p[3]) == s]
        L = np.zeros((9, 3, 3))
        for a in range(3):
            for c in range(3):
                w = 1.0 / (len(_ORD[a]) * len(_ORD[c]) * npat[s])
                for xm in _ORD[a]:
                    for xf in _ORD[c]:
                        for a1, b1, a2, b2 in sp:
                            L[(xm[a1] + xf[b1]) * 3 + xm[a2] + xf[b2], a, c] += w
        out[('sib', s)] = L
        L = np.zeros((27, 3))
        for gp in range(3):
            for c in range(3):
                w = 1.0 / (len(_ORD[gp]) * len(_ORD[c]) * npat[s])
                for xp in _ORD[gp]:
                    for xm in _ORD[c]:
                        for a1, b1, a2, b2 in sp:
                            L[gp * 9 + (xp[a1] + xm[b1]) * 3 + xp[a2] + xm[b2], c] += w
        out[('par', s)] = L
    return out


def hwe(f):
    r"""Hardy-Weinberg law on {0, 1, 2} at frequency f: shape f.shape + (3,)."""
    f = np.asarray(f, dtype=np.float64)
    return np.stack([(1 - f) ** 2, 2 * f * (1 - f), f * f], axis=-1)


# ---- moments of a posterior over the cells of the prior ------------------------------------------

def _wfun(prior, ndim2):
    """A callable giving the prior weight of a cell: `prior` is a callable already, or an array
    with the cells on its last axis (3,) or two last axes (3, 3)."""
    if callable(prior):
        return prior
    p = np.asarray(prior, dtype=np.float64)
    if ndim2:
        return lambda a, c: p[..., a, c]
    return lambda c: p[..., c]


def _moments2_from_raw(M):
    Z = M[..., 0]
    ok = Z > 0
    Zs = np.where(ok, Z, 1.0)
    mu = M[..., 1] / Zs
    return mu, np.maximum(M[..., 2] / Zs - mu * mu, 0.0), M[..., 3] / Zs, ok


def _moments1_from_raw(M):
    Z = M[..., 0]
    ok = Z > 0
    Zs = np.where(ok, Z, 1.0)
    mu = M[..., 1] / Zs
    return mu, np.maximum(M[..., 2] / Zs - mu * mu, 0.0), ok


def _agg_sparse2(F, b, fi, bi, mu, var, em):
    """Aggregate (mu, var, em) over active pairs (fi, bi) into (F, b) arrays (m, v, d, e, K),
    matching `_agg` exactly without allocating (F, P, b) float64 arrays."""
    idx = fi * b + bi
    fb = F * b
    K = np.bincount(idx, minlength=fb)
    Ks = np.maximum(K, 1)
    m = np.bincount(idx, weights=mu, minlength=fb) / Ks
    v = np.bincount(idx, weights=var, minlength=fb) / Ks
    e = np.bincount(idx, weights=em, minlength=fb) / Ks
    d = np.bincount(idx, weights=(mu - m[idx]) ** 2, minlength=fb) / Ks
    return m.reshape(F, b), v.reshape(F, b), d.reshape(F, b), e.reshape(F, b), K.reshape(F, b)


def _agg_sparse1(F, b, fi, bi, mu, var):
    """Aggregate (mu, var) over active pairs (fi, bi) into (F, b) arrays (m, v, d, K)."""
    idx = fi * b + bi
    fb = F * b
    K = np.bincount(idx, minlength=fb)
    Ks = np.maximum(K, 1)
    m = np.bincount(idx, weights=mu, minlength=fb) / Ks
    v = np.bincount(idx, weights=var, minlength=fb) / Ks
    d = np.bincount(idx, weights=(mu - m[idx]) ** 2, minlength=fb) / Ks
    return m.reshape(F, b), v.reshape(F, b), d.reshape(F, b), K.reshape(F, b)


@functools.lru_cache(maxsize=None)
def _phased_lik_tables():
    """Flattened likelihood tables for phased branches:
    'sib_ibd1': (8, 9), 'par_distinct': (4, 3), 'par_transmitted': (2, 3)."""
    Lph = np.zeros((8, 3, 3), dtype=np.float64)
    for x in (0, 1):
        for y1 in (0, 1):
            for y2 in (0, 1):
                code = (x << 2) | (y1 << 1) | y2
                for a in range(3):
                    for c in range(3):
                        Lph[code, a, c] = 0.5 * (_T1[a, x] * _D2[c, y1, y2] + _T1[c, x] * _D2[a, y1, y2])
    Ld = np.zeros((4, 3), dtype=np.float64)
    for y1 in (0, 1):
        for y2 in (0, 1):
            Ld[(y1 << 1) | y2] = _D2[:, y1, y2]
    return {
        'sib_ibd1': np.ascontiguousarray(Lph.reshape(8, 9)),
        'par_distinct': np.ascontiguousarray(Ld),
        'par_transmitted': np.ascontiguousarray(_T1.T),
    }


def moments2(lik, prior):
    r"""Posterior moments over ordered (G_M, G_F) = (a, c): `lik` (callable `(a, c) -> arr` or
    `(..., 3, 3)` array) and `prior` (callable or `(..., 3, 3)` array) broadcast together.
    Returns (E[S], Var(S), E[G_M], ok), S = a + c, ok = the data have positive probability
    under the prior."""
    if callable(lik):
        L = np.stack([np.stack([np.asarray(lik(a, c), dtype=np.float64) for c in range(3)], axis=-1)
                      for a in range(3)], axis=-2)
    else:
        L = np.asarray(lik, dtype=np.float64)
    if callable(prior):
        P = np.stack([np.stack([np.asarray(prior(a, c), dtype=np.float64) for c in range(3)], axis=-1)
                      for a in range(3)], axis=-2)
    else:
        P = np.asarray(prior, dtype=np.float64)
    M = np.einsum('...ij,...ij,ijm->...m', L, P, _MOM2_33)
    return _moments2_from_raw(M)


def moments1(lik, prior):
    r"""Posterior moments of the missing parent's genotype c: `lik` (callable `c -> arr` or
    `(..., 3)` array) and `prior` (callable or `(..., 3)` array).  Returns (E[G], Var(G), ok)."""
    if callable(lik):
        L = np.stack([np.asarray(lik(c), dtype=np.float64) for c in range(3)], axis=-1)
    else:
        L = np.asarray(lik, dtype=np.float64)
    if callable(prior):
        P = np.stack([np.asarray(prior(c), dtype=np.float64) for c in range(3)], axis=-1)
    else:
        P = np.asarray(prior, dtype=np.float64)
    M = np.einsum('...i,...i,im->...m', L, P, _MOM1)
    return _moments1_from_raw(M)


# ---- the pair posteriors, one per branch of the core ---------------------------------------------

def sib_pair(state, g1, g2, prior):
    r"""No genotyped parent, unphased pair (g1, g2) in IBD state `state` (a self pair: g1 = g2,
    state 2).  Returns (E[S], Var(S), E[G_M], ok), broadcast over the inputs."""
    L = lik_tables()[('sib', int(state))]
    code = np.asarray(g1) * 3 + np.asarray(g2)
    return moments2(L[code], prior)


def sib_phased_ibd1(x, y1, y2, prior):
    r"""No genotyped parent, phased IBD1 pair: x the allele on the shared haplotypes, y1 and y2
    the alleles on the two sibs' other haplotypes.  The shared parent is the mother or the
    father with probability 1/2 each.  Returns (E[S], Var(S), E[G_M], ok)."""
    x, y1, y2 = np.asarray(x), np.asarray(y1), np.asarray(y2)
    return moments2(lambda a, c: 0.5 * (_T1[a, x] * _D2[c, y1, y2] + _T1[c, x] * _D2[a, y1, y2]),
                    prior)


def sib_backup(gk, called, prior):
    r"""No IBD information: the posterior given all children, independent given the parents.
    gk (..., k, b) calls (anything where not called), called (..., k, b) bool, prior weights
    broadcast to (..., b).  Returns (E[S], Var(S), E[G_M], ok); ok also needs a called child."""
    g0 = np.where(called, gk, 0)
    L = np.prod(np.where(called[..., None, None], _TRANS_G[g0], 1.0), axis=-4)
    mu, var, em, ok = moments2(L, prior)
    return mu, var, em, ok & called.any(-2)


def par_pair(state, gp, g1, g2, prior):
    r"""One genotyped parent (call gp), unphased pair (g1, g2) in IBD state `state` (a self pair:
    g1 = g2, state 2); prior over the missing parent.  Returns (E[G_mis], Var(G_mis), ok)."""
    L = lik_tables()[('par', int(state))]
    code = np.asarray(gp) * 9 + np.asarray(g1) * 3 + np.asarray(g2)
    return moments1(L[code], prior)


def par_distinct(y1, y2, prior):
    r"""One genotyped parent, phased IBD1 case A: the missing parent transmitted her distinct
    copies y1 and y2.  Returns (E[G_mis], Var(G_mis), ok)."""
    y1, y2 = np.asarray(y1), np.asarray(y2)
    return moments1(lambda c: _D2[c, y1, y2], prior)


def par_transmitted(x, prior):
    r"""One genotyped parent, phased IBD1 case B or phased IBD2: the missing parent transmitted
    allele x (to both sibs, or to the child).  Returns (E[G_mis], Var(G_mis), ok)."""
    x = np.asarray(x)
    return moments1(lambda c: _T1[c, x], prior)


def par_backup(gp, gk, prior):
    r"""One genotyped parent, no IBD information: the posterior of the missing parent given the
    parent's call gp (..., b) and all children gk (..., k, b) (every call present; the core
    makes the cell NaN otherwise).  Returns (E[G_mis], Var(G_mis), ok)."""
    gp = np.asarray(gp)[..., None, :]
    L = np.prod(_TRANS_P[gp, gk], axis=-3)
    return moments1(L, prior)


# ---- priors --------------------------------------------------------------------------------------

class ParentPrior:
    r"""The prior over a nuclear family's two latent parents, per family and core SNP of a block.

    mother, father  (n, b, 3) laws on {0, 1, 2} (or (1, b, 3), shared by every family); each
                    row is used up to a positive factor, so unnormalized weights are fine
    joint           optional (J, b, 3, 3) ordered (mother, father) laws for the families
                    `joint_rows` (J,) (all n families when `joint_rows` is None), replacing the
                    product of the two sides there: a related couple
    The families are those of `SniparFamilies` (the core's order); b is the block's core SNPs.
    With one genotyped parent the missing parent's side is her prior; a joint law is
    conditioned on the genotyped parent's call.  Build Hardy-Weinberg priors with `hwe`."""

    def __init__(self, mother=None, father=None, joint=None, joint_rows=None):
        self.mother = None if mother is None else np.asarray(mother, dtype=np.float64)
        self.father = None if father is None else np.asarray(father, dtype=np.float64)
        self.joint = None if joint is None else np.asarray(joint, dtype=np.float64)
        self.joint_rows = None if joint_rows is None else np.asarray(joint_rows, dtype=np.int64)
        if self.joint is None and (self.mother is None or self.father is None):
            raise ValueError('ParentPrior needs mother and father laws, or a joint law for '
                             'every family')
        if self.joint is not None and self.joint_rows is None and self.mother is None:
            self.mother = self.joint.sum(-1)
            self.father = self.joint.sum(-2)
        for x in (self.mother, self.father):
            if x is not None and (x.ndim != 3 or x.shape[-1] != 3):
                raise ValueError('mother and father laws are (n, b, 3) arrays')
        if self.joint is not None and (self.joint.ndim != 4 or self.joint.shape[-2:] != (3, 3)):
            raise ValueError('a joint law is a (J, b, 3, 3) array')

    @classmethod
    def from_hwe(cls, f_mother, f_father=None):
        """Hardy-Weinberg laws at (n, b) or (b,) frequencies of each side."""
        fm = np.atleast_2d(np.asarray(f_mother, dtype=np.float64))
        ff = fm if f_father is None else np.atleast_2d(np.asarray(f_father, dtype=np.float64))
        return cls(hwe(fm), hwe(ff))

    def n_snps(self):
        return (self.mother if self.mother is not None else self.joint).shape[1]

    def view(self, rows, obs_is_mother):
        """The prior of the families `rows` (F,): per-side laws (F or 1, b, 3) and the joint
        laws of those that have one."""
        side = (lambda x: None if x is None else (x if x.shape[0] == 1 else x[rows]))
        jl, jv = None, None
        if self.joint is not None:
            if self.joint_rows is None:
                jl, jv = np.arange(len(rows)), self.joint[rows]
            else:
                pos = {int(r): k for k, r in enumerate(self.joint_rows)}
                hit = [(i, pos[int(r)]) for i, r in enumerate(rows) if int(r) in pos]
                if hit:
                    jl = np.array([h[0] for h in hit], dtype=np.int64)
                    jv = self.joint[[h[1] for h in hit]]
        return _GroupPrior(len(rows), side(self.mother), side(self.father), jl, jv,
                           obs_is_mother)


class _GroupPrior:
    """Prior weights of one group of families (F of them) at b SNPs."""

    def __init__(self, F, pm, pf, jl, jv, obs_is_mother):
        self.F, self.pm, self.pf, self.jl, self.jv = F, pm, pf, jl, jv
        self.obs_m = obs_is_mother

    def pair(self, a, c):
        """(F or 1, b) weight of (G_M, G_F) = (a, c)."""
        return self.pair_array()[..., 3 * a + c]

    def missing(self, gp):
        """The missing parent's weights (callable c -> (F, b)) given the genotyped parent's
        calls gp (F, b)."""
        arr = self.missing_array(gp)
        return lambda c: arr[..., c]

    def pair_array(self):
        """(F or 1, b, 9) float64 prior weights for ordered (G_M, G_F) = (a, c)."""
        if self.pm is not None and self.pf is not None:
            b = self.pm.shape[1]
            W = (self.pm[:, :, :, None] * self.pf[:, :, None, :]).reshape(self.pm.shape[0], b, 9)
        else:
            b = self.jv.shape[1]
            W = np.zeros((self.F, b, 9), dtype=np.float64)
        if self.jl is not None:
            if W.shape[0] == 1:
                W = np.broadcast_to(W, (self.F, b, 9)).copy()
            W[self.jl] = self.jv.reshape(self.jl.size, b, 9)
        return W

    def missing_array(self, gp):
        """(F, b, 3) float64 prior weights of the missing parent given genotyped parent calls gp."""
        om = np.asarray(self.obs_m, dtype=bool)[:, None]
        if self.pm is not None and self.pf is not None:
            out = np.where(om[..., None], self.pf, self.pm)
        else:
            out = np.zeros((self.F, gp.shape[1], 3), dtype=np.float64)
        if self.jl is not None:
            g = np.clip(gp[self.jl], 0, 2)
            Fi = np.arange(self.jl.size)[:, None]
            Bi = np.arange(g.shape[1])[None, :]
            jm = om[self.jl]
            out[self.jl] = np.where(jm[..., None], self.jv[Fi, Bi, g, :], self.jv[Fi, Bi, :, g])
        return out


class _HWEGroup:
    """The core's own priors for one group (parity mode): Hardy-Weinberg at the float32
    frequency clipped inside (0, 1) in the pair branches, at the double frequency in the
    backup; `f` (F or 1, b)."""

    def __init__(self, f32, fdbl):
        self.p32 = hwe(np.clip(f32, _CLIP, 1 - _CLIP))
        self.pdb = hwe(fdbl)

    def pair(self, a, c):
        return self.p32[..., a] * self.p32[..., c]

    def backup(self, a, c):
        return self.pdb[..., a] * self.pdb[..., c]

    def pair_array(self):
        return (self.p32[:, :, :, None] * self.p32[:, :, None, :]).reshape(self.p32.shape[0], -1, 9)

    def backup_array(self):
        return (self.pdb[:, :, :, None] * self.pdb[:, :, None, :]).reshape(self.pdb.shape[0], -1, 9)


# ---- the branches --------------------------------------------------------------------------------

def _sib_branch(gI, gJ, in0, in1, in2, selfs, gk, mk, use_backup, phased, W_pair, W_back):
    """No-parent imputation of S: (S, V, D, EM) each (F, b), NaN = none; EM = E[G_M].
    `W_pair` and `W_back` are (F or 1, b, 9) prior weights for the pair branches and the backup.
    Evaluates moments only on active cells/pairs via BLAS contraction `_MOM2`."""
    F, b = gk.shape[0], gk.shape[2]
    S = np.full((F, b), np.nan)
    V = np.full((F, b), np.nan)
    D = np.zeros((F, b))
    EM = np.full((F, b), np.nan)
    n0, n1 = in0.sum(1), in1.sum(1)
    n2 = in2.sum(1) + sum(m.sum(1) for m, _ in selfs)
    done = np.zeros((F, b), dtype=bool)
    lt = lik_tables()
    w1 = W_pair.shape[0] == 1

    def put(sel, m, v, d, e):
        S[sel], V[sel], D[sel], EM[sel] = m[sel], v[sel], d[sel], e[sel]

    if phased is not None and in1.shape[1]:
        flags, ph1, ph2 = phased                         # (F, P, 4, b), (F, P, b, 2) x2
        sel_ph = (n0 == 0) & (n1 > 0)
        if sel_ph.any():
            cons = in1 & (flags.sum(2) == 1) & sel_ph[:, None, :]
            fi, pi, bi = np.nonzero(cons)
            if fi.size:
                f2 = flags[fi, pi, 2, bi]
                f3 = flags[fi, pi, 3, bi]
                f1 = flags[fi, pi, 1, bi]
                sh1 = f2 | f3
                sh2 = f1 | f3
                c1 = np.clip(ph1[fi, pi, bi], 0, 1)
                c2 = np.clip(ph2[fi, pi, bi], 0, 1)
                x = np.where(sh1, c1[:, 1], c1[:, 0])
                y1 = np.where(sh1, c1[:, 0], c1[:, 1])
                y2 = np.where(sh2, c2[:, 0], c2[:, 1])
                code = (x << 2) | (y1 << 1) | y2
                w = W_pair[0, bi] if w1 else W_pair[fi, bi]
                Lph = _phased_lik_tables()['sib_ibd1']
                mu, var, em, ok = _moments2_from_raw((Lph[code] * w) @ _MOM2)
                if ok.any():
                    m, v, d, e, K = _agg_sparse2(F, b, fi[ok], bi[ok], mu[ok], var[ok], em[ok])
                    hit = sel_ph & (K > 0)
                    put(hit, m, v, d, e)
                    done |= hit
    if use_backup:
        sel = ~done & (n0 == 0) & (n1 == 0) & (n2 == 0)
        if sel.any():
            fi, bi = np.nonzero(sel)
            gk_s = gk[fi, :, bi]                                   # (N, k)
            called_s = ~mk[fi, :, bi]                              # (N, k)
            g0_s = np.where(called_s, gk_s, 0)
            L_s = np.prod(np.where(called_s[..., None, None], _TRANS_G[g0_s], 1.0), axis=1)
            w_s = W_back[0, bi] if W_back.shape[0] == 1 else W_back[fi, bi]
            mu, var, em, ok = _moments2_from_raw((L_s.reshape(-1, 9) * w_s) @ _MOM2)
            ok &= called_s.any(1) & (mu >= 0) & (mu <= 4)
            if ok.any():
                fo, bo = fi[ok], bi[ok]
                S[fo, bo], V[fo, bo], D[fo, bo], EM[fo, bo] = mu[ok], var[ok], 0.0, em[ok]
            done |= sel
    for state in (0, 1, 2):
        sel = ~done & ((n0, n1, n2)[state] > 0)
        if not sel.any():
            continue
        if state < 2:
            mask, g1, g2 = (in0, in1)[state], gI, gJ
        else:
            mask = np.concatenate([in2] + [ms for ms, _ in selfs], axis=1)
            g1 = np.concatenate([gI] + [g for _, g in selfs], axis=1)
            g2 = np.concatenate([gJ] + [g for _, g in selfs], axis=1)
        active = mask & sel[:, None, :]
        fi, pi, bi = np.nonzero(active)
        if fi.size:
            L9 = lt[('sib', state)].reshape(9, 9)
            code = g1[fi, pi, bi] * 3 + g2[fi, pi, bi]
            w = W_pair[0, bi] if w1 else W_pair[fi, bi]
            mu, var, em, ok = _moments2_from_raw((L9[code] * w) @ _MOM2)
            bad = np.zeros(F * b, dtype=bool)
            if not ok.all():
                bad[(fi * b + bi)[~ok]] = True
            m, v, d, e, _ = _agg_sparse2(F, b, fi, bi, mu, var, em)
            put(sel & ~bad.reshape(F, b), m, v, d, e)
        done |= sel
    return S, V, D, EM


def _par_branch(gp, gI, gJ, in0, in1, in2, selfs, gk, mk, use_backup, phased, W_mis, W_back,
                edge, core_hap_read):
    """One-parent imputation of the missing parent where the parent's call is present:
    (M, V, D), (F, b), NaN = none.  `W_mis` and `W_back` are (F or 1, b, 3) prior weights of
    the missing parent for the pair branches and the backup.  Evaluates moments only on active
    cells/pairs via BLAS contraction `_MOM1`."""
    F, b = gk.shape[0], gk.shape[2]
    M = np.full((F, b), np.nan)
    V = np.full((F, b), np.nan)
    D = np.zeros((F, b))
    err = (~_possible(gk, gp[:, None, :])).any(1)
    gp = np.clip(gp, 0, 2)                      # uncalled cells are `err` and never selected
    n0, n1 = in0.sum(1), in1.sum(1)
    n2 = in2.sum(1) + sum(s[0].sum(1) for s in selfs)
    done = err.copy()
    lt = lik_tables()
    w1 = W_mis.shape[0] == 1
    if phased is not None:
        ptab = _phased_lik_tables()
        sflags, pflags, ph, I, J = phased
        ph = np.clip(ph, 0, 1)
        pcons = pflags.sum(2) == 1                                     # (F, k, b)
        po_off = pflags[:, :, 1] | pflags[:, :, 3]          # the child's hap shared with the parent
        if in1.shape[1]:
            sel_p1 = ~done & (n0 == 0) & (n1 > 0)
            if sel_p1.any():
                scons = sflags.sum(2) == 1
                sh1 = sflags[:, :, 2] | sflags[:, :, 3]
                sh2 = sflags[:, :, 1] | sflags[:, :, 3]
                pc1, pc2 = pcons[:, I], pcons[:, J]
                o1, o2 = po_off[:, I], po_off[:, J]
                okp = in1 & scons & pc1 & pc2 & sel_p1[:, None, :]
                caseA = okp & (o1 == sh1) & (o2 == sh2)
                caseB = okp & (o1 != sh1) & (o2 != sh2)
                fi, pi, bi = np.nonzero(caseA | caseB)
                if fi.size:
                    isA = caseA[fi, pi, bi]
                    ki, kj = I[pi], J[pi]
                    ph1 = ph[fi, ki, bi]
                    ph2 = ph[fi, kj, bi]
                    o1s = o1[fi, pi, bi]
                    o2s = o2[fi, pi, bi]
                    sh1s = sh1[fi, pi, bi]
                    ya = np.where(o1s, ph1[:, 0], ph1[:, 1])
                    yb = np.where(o2s, ph2[:, 0], ph2[:, 1])
                    if core_hap_read:
                        xb = np.where(sh1s, ph2[:, 1], ph2[:, 0])
                    else:
                        xb = np.where(sh1s, ph1[:, 1], ph1[:, 0])
                    w = W_mis[0, bi] if w1 else W_mis[fi, bi]
                    L_use = np.where(isA[:, None], ptab['par_distinct'][(ya << 1) | yb],
                                     ptab['par_transmitted'][xb])
                    mu, var, ok = _moments1_from_raw((L_use * w) @ _MOM1)
                    if ok.any():
                        m, v, d, K = _agg_sparse1(F, b, fi[ok], bi[ok], mu[ok], var[ok])
                        hit = sel_p1 & (K > 0)
                        M[hit], V[hit], D[hit] = m[hit], v[hit], d[hit]
                        done |= hit
        sel_p2 = ~done & (n0 == 0) & (n1 == 0) & (n2 > 0)
        if sel_p2.any():
            masks = [in2] + [s[0] for s in selfs]
            sib1 = [np.broadcast_to(I[None, :, None], in2.shape)] + [
                np.broadcast_to(np.asarray(s[2]).reshape((1, -1, 1)) if np.ndim(s[2]) else
                                np.full((1, 1, 1), int(s[2])), s[0].shape) for s in selfs]
            mask = np.concatenate(masks, axis=1)
            kid = np.concatenate(sib1, axis=1)
            active = mask & sel_p2[:, None, :]
            fi, pi, bi = np.nonzero(active)
            if fi.size:
                ks = kid[fi, pi, bi]
                pc = pcons[fi, ks, bi]
                if pc.any():
                    fi, ks, bi = fi[pc], ks[pc], bi[pc]
                    off = po_off[fi, ks, bi]
                    phs = ph[fi, ks, bi]
                    y = np.where(off, phs[:, 0], phs[:, 1])
                    w = W_mis[0, bi] if w1 else W_mis[fi, bi]
                    mu, var, okt = _moments1_from_raw((ptab['par_transmitted'][y] * w) @ _MOM1)
                    if okt.any():
                        m, v, d, K = _agg_sparse1(F, b, fi[okt], bi[okt], mu[okt], var[okt])
                        hit = sel_p2 & (K > 0)
                        good = hit & (m >= 0) & (m <= 2)
                        M[good], V[good], D[good] = m[good], v[good], d[good]
                        done |= hit
    if use_backup:
        sel = ~done & (n0 == 0) & (n1 == 0) & (n2 == 0)
        if sel.any():
            fi, bi = np.nonzero(sel)
            gp_s = gp[fi, bi]
            gk_s = np.where(mk[fi, :, bi], 0, gk[fi, :, bi])
            L_s = np.prod(_TRANS_P[gp_s[:, None], gk_s], axis=1)
            w_s = W_back[0, bi] if W_back.shape[0] == 1 else W_back[fi, bi]
            m, v, ok = _moments1_from_raw((L_s * w_s) @ _MOM1)
            if ok.any():
                fo, bo = fi[ok], bi[ok]
                M[fo, bo], V[fo, bo] = m[ok], v[ok]
            done |= sel
    for state in (0, 1, 2):
        sel = ~done & ((n0, n1, n2)[state] > 0)
        if not sel.any():
            continue
        if state < 2:
            mask, g1, g2 = (in0, in1)[state], gI, gJ
        else:
            mask = np.concatenate([in2] + [s[0] for s in selfs], axis=1)
            g1 = np.concatenate([gI] + [s[1] for s in selfs], axis=1)
            g2 = np.concatenate([gJ] + [s[1] for s in selfs], axis=1)
        active = mask & sel[:, None, :]
        fi, pi, bi = np.nonzero(active)
        if fi.size:
            Lt = lt[('par', state)]
            code = gp[fi, bi] * 9 + g1[fi, pi, bi] * 3 + g2[fi, pi, bi]
            w = W_mis[0, bi] if w1 else W_mis[fi, bi]
            mu, var, ok = _moments1_from_raw((Lt[code] * w) @ _MOM1)
            if edge is not None and state > 0:
                fe = edge[0, bi] if edge.shape[0] == 1 else edge[fi, bi]
                at = (fe <= 0) | (fe >= 1)
                if np.any(at):
                    pe = hwe(np.clip(fe[at], 0, 1))
                    B0 = np.einsum('nc,nc->n', Lt[code[at]], pe)
                    bad_e = _ratio_mask('par', state)[code[at]] & ~(B0 > 0)
                    ok[at] &= ~bad_e
            bad = np.zeros(F * b, dtype=bool)
            if not ok.all():
                bad[(fi * b + bi)[~ok]] = True
            m, v, d, _ = _agg_sparse1(F, b, fi, bi, mu, var)
            s = sel & ~bad.reshape(F, b)
            M[s], V[s], D[s] = m[s], v[s], d[s]
        done |= sel
    return M, V, D


LinPosterior = namedtuple('LinPosterior', 'h S V D mother father')
LinPosterior.__doc__ = r"""Per family (the core's order) and core SNP, float64 (n, b), NaN = none:
    h       the core's per-parent value (imputed_par_gts): S/2 with no genotyped parent or where
            her call is missing, else the missing parent's posterior mean
    S       the parental sum's posterior mean (0..4)
    V       the mean over the pairs used of Var(S | pair), F5's $\bar V$
    D       the spread of the pair estimates about their mean (0 with true IBD)
    mother  E[G_M], averaged over the pairs as S is (the genotyped parent's call where she is
            the mother); mother + father = S
    father  E[G_F]"""


def block_posterior(fams, G, freqs, ibd, pos, *, prior=None, core=None, PH=None, mate=None,
                    use_backup=False, half_window=50, ibd_threshold=0.999, obs_is_mother=None,
                    core_hap_read=False):
    r"""snipar's imputation of one block under any prior over the latent parents, with the
    posterior variance and the per-parent means.

    fams           SniparFamilies of the call (`_snipar_pcov`)
    G              (n_loc, b_ext) genotypes as the core sees them (int8, NAN_INT missing)
    freqs          (b_ext,) or (n_loc, b_ext) frequencies passed to the core; used only when
                   `prior` is None (may then be None)
    ibd, pos       the core's IBD dictionary and (b_ext,) positions
    prior          None: the core's own Hardy-Weinberg priors, branch by branch (reproduces
                   the core and F5 in every cell); or a `ParentPrior` over the core SNPs
    core           slice of the block's own SNPs within b_ext (default all)
    PH             (n_loc, b_ext, 2) int8 phased haplotypes (NAN_INT missing) or None
    mate           None, (b_ext,) or (n_loc, b_ext) mate_freqs (parity mode only)
    obs_is_mother  (n,) bool: the genotyped parent of a one-parent family is the mother
                   (default: the father); orients the prior's sides and the margins
    core_hap_read  True: read the one-parent phased IBD1 case-B allele as the core did before
                   the fork's fix (module docstring); default False reads the shared haplotype
    Returns a `LinPosterior`."""
    G = np.asarray(G)
    b_ext = G.shape[1]
    core = slice(0, b_ext) if core is None else core
    b = len(range(*core.indices(b_ext)))
    parity = prior is None
    if parity:
        freqs = np.asarray(freqs, dtype=np.float64)
    elif not isinstance(prior, ParentPrior):
        raise TypeError('prior is None or a ParentPrior')
    elif prior.n_snps() != b:
        raise ValueError('the prior has %d SNPs; the block has %d core SNPs' % (prior.n_snps(), b))
    obs_m = (np.zeros(fams.n, dtype=bool) if obs_is_mother is None
             else np.asarray(obs_is_mother, dtype=bool).reshape(-1))
    st_all = fams.states(ibd, np.asarray(pos)[core])
    thr = float(np.float32(ibd_threshold))
    out = {k: np.full((fams.n, b), np.nan) for k in LinPosterior._fields}
    out['D'] = np.zeros((fams.n, b))
    Gc = G[:, core].astype(np.int16)
    for gr in fams.groups:
        k, kids, I, J = gr['k'], gr['kids'], gr['I'], gr['J']
        rows = gr['fam']
        Fk = kids.shape[0]
        gk = Gc[kids]                                            # (F, k, b)
        mk = gk == NAN_INT
        g0 = np.where(mk, 0, gk)
        if parity:
            fk = freqs[core][None, :] if freqs.ndim == 1 else freqs[kids][:, :, core].mean(1)
            fk32 = fk.astype(np.float32).astype(np.float64)
            hg = _HWEGroup(fk32, fk)
            W_pair, W_back = hg.pair_array(), hg.backup_array()
        else:
            gpr = prior.view(rows, obs_m[rows])
            W_pair = W_back = gpr.pair_array()
        st = st_all[gr['pid']] if I.size else np.zeros((Fk, 0, b), dtype=np.int8)
        gI, gJ = g0[:, I], g0[:, J]
        mI, mJ = mk[:, I], mk[:, J]
        both = ~mI & ~mJ
        in0, in1, in2 = both & (st == 0), both & (st == 1), both & (st == 2)
        if k == 1:
            selfs = [(~mk[:, :1], g0[:, :1], 0)]
        else:
            selfs = [(~mI & mJ, gI, I), (mI & ~mJ, gJ, J)]
        sflags = phk = None
        if PH is not None:
            phk = PH[kids][:, :, core]                            # (F, k, b, 2)
            if I.size:
                hk = PH[kids]
                hI, hJ = hk[:, I], hk[:, J]
                sflags = np.stack([hap_ibd(hI[..., a], hJ[..., c], half_window, thr)
                                   for a, c in _HAPS], axis=2)[..., core]
        ph_sib = None if sflags is None else (sflags, phk[:, I], phk[:, J])
        Ss, Vs, Ds, EMs = _sib_branch(gI, gJ, in0, in1, in2, [s[:2] for s in selfs], gk, mk,
                                      use_backup, ph_sib, W_pair, W_back)
        if not gr['single']:
            out['h'][rows], out['S'][rows], out['V'][rows], out['D'][rows] = Ss / 2.0, Ss, Vs, Ds
            out['mother'][rows], out['father'][rows] = EMs, Ss - EMs
            continue
        prow = gr['parent']
        gp = Gc[prow]                                            # (F, b)
        pcall = gp != NAN_INT
        if parity:
            if mate is None:
                fm = np.full(fk.shape, np.nan)
            else:
                mate_a = np.asarray(mate, dtype=np.float64)
                fm = mate_a[core][None, :] if mate_a.ndim == 1 else mate_a[prow][:, core]
            fp = freqs[core][None, :] if freqs.ndim == 1 else freqs[prow][:, core]
            fm = np.clip(np.where(np.isfinite(fm), fm, 2 * fk - fp), 0.0, 1.0)
            fm32 = fm.astype(np.float32).astype(np.float64)
            W_mis = hwe(np.clip(fm32, _CLIP, 1 - _CLIP))
            W_mback = hwe(fk)
            edge = fm32
        else:
            W_mis = W_mback = gpr.missing_array(gp)
            edge = None
        ph_par = None
        if PH is not None:
            hp = PH[prow]
            hk = PH[kids]
            pflags = np.stack([hap_ibd(hp[:, None, :, a], hk[..., c], half_window, thr)
                               for a, c in _HAPS], axis=2)[..., core]
            ph_par = (sflags if sflags is not None else np.zeros((Fk, 0, 4, b), dtype=bool),
                      pflags, phk, I, J)
        Mp, Vp, Dp = _par_branch(np.where(pcall, gp, NAN_INT), gI, gJ, in0, in1, in2, selfs, gk,
                                 mk, use_backup, ph_par, W_mis, W_mback, edge, core_hap_read)
        gpf = np.where(pcall, gp, 0).astype(np.float64)
        om = obs_m[rows][:, None]
        out['h'][rows] = np.where(pcall, Mp, Ss / 2.0)
        out['S'][rows] = np.where(pcall, gpf + Mp, Ss)
        out['V'][rows] = np.where(pcall, Vp, Vs)
        out['D'][rows] = np.where(pcall, Dp, Ds)
        out['mother'][rows] = np.where(pcall, np.where(om, gpf, Mp), EMs)
        out['father'][rows] = np.where(pcall, np.where(om, Mp, gpf), Ss - EMs)
    return LinPosterior(**out)
