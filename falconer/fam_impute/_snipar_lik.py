r"""snipar's pair likelihoods over ordered parental genotypes, and the posterior under any prior
(task HB-1 of `snipar_lin`; design notes/fam_impute/hybrid_design.md, sections 2 and 3).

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

from ._snipar_pcov import NAN_INT, _HAPS, _TRANS, _agg, _possible, _ratio_mask, hap_ibd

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


def moments2(lik, prior):
    r"""Posterior moments over ordered (G_M, G_F) = (a, c): `lik(a, c)` and the prior weight
    (callable or (..., 3, 3) array) broadcast together.  Returns (E[S], Var(S), E[G_M], ok),
    S = a + c, ok = the data have positive probability under the prior."""
    w = _wfun(prior, True)
    Z = s1 = s2 = em = 0.0
    for a in range(3):
        for c in range(3):
            q = lik(a, c) * w(a, c)
            Z = Z + q
            s1 = s1 + (a + c) * q
            s2 = s2 + (a + c) ** 2 * q
            em = em + a * q
    Z = np.asarray(Z)
    ok = Z > 0
    Zs = np.where(ok, Z, 1.0)
    mu = s1 / Zs
    return mu, np.maximum(s2 / Zs - mu * mu, 0.0), em / Zs, ok


def moments1(lik, prior):
    r"""Posterior moments of the missing parent's genotype c: `lik(c)` and the prior weight
    (callable or (..., 3) array).  Returns (E[G], Var(G), ok)."""
    w = _wfun(prior, False)
    Z = s1 = s2 = 0.0
    for c in range(3):
        q = lik(c) * w(c)
        Z = Z + q
        s1 = s1 + c * q
        s2 = s2 + c * c * q
    Z = np.asarray(Z)
    ok = Z > 0
    Zs = np.where(ok, Z, 1.0)
    mu = s1 / Zs
    return mu, np.maximum(s2 / Zs - mu * mu, 0.0), ok


# ---- the pair posteriors, one per branch of the core ---------------------------------------------

def sib_pair(state, g1, g2, prior):
    r"""No genotyped parent, unphased pair (g1, g2) in IBD state `state` (a self pair: g1 = g2,
    state 2).  Returns (E[S], Var(S), E[G_M], ok), broadcast over the inputs."""
    L = lik_tables()[('sib', int(state))]
    code = np.asarray(g1) * 3 + np.asarray(g2)
    return moments2(lambda a, c: L[:, a, c][code], prior)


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

    def lik(a, c):
        return np.prod(np.where(called, _TRANS[a, c][g0], 1.0), axis=-2)
    mu, var, em, ok = moments2(lik, prior)
    return mu, var, em, ok & called.any(-2)


def par_pair(state, gp, g1, g2, prior):
    r"""One genotyped parent (call gp), unphased pair (g1, g2) in IBD state `state` (a self pair:
    g1 = g2, state 2); prior over the missing parent.  Returns (E[G_mis], Var(G_mis), ok)."""
    L = lik_tables()[('par', int(state))]
    code = np.asarray(gp) * 9 + np.asarray(g1) * 3 + np.asarray(g2)
    return moments1(lambda c: L[:, c][code], prior)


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
    return moments1(lambda c: np.prod(_TRANS[gp, c, gk], axis=-2), prior)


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
        """(F, b) weight of (G_M, G_F) = (a, c)."""
        if self.pm is not None and self.pf is not None:
            w = self.pm[..., a] * self.pf[..., c]
        else:
            w = np.zeros((self.F, self.jv.shape[1]))
        if self.jl is not None:
            w = np.array(np.broadcast_to(w, (self.F,) + w.shape[1:]))
            w[self.jl] = self.jv[..., a, c]
        return w

    def missing(self, gp):
        """The missing parent's weights (callable c -> (F, b)) given the genotyped parent's
        calls gp (F, b) (clipped to 0..2; cells with a missing call are not used)."""
        om = np.asarray(self.obs_m, dtype=bool)[:, None]
        mis = None
        if self.pm is not None and self.pf is not None:
            mis = np.where(om[..., None], self.pf, self.pm)            # (F, b, 3)
        J = None
        if self.jl is not None:
            g = np.clip(gp[self.jl], 0, 2)
            Fi = np.arange(self.jl.size)[:, None]
            Bi = np.arange(g.shape[1])[None, :]
            jm = om[self.jl]
            J = np.where(jm[..., None], self.jv[Fi, Bi, g, :], self.jv[Fi, Bi, :, g])

        def w(c):
            out = mis[..., c] if mis is not None else np.zeros(gp.shape)
            if J is not None:
                out = np.array(np.broadcast_to(out, gp.shape))
                out[self.jl] = J[..., c]
            return out
        return w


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


# ---- the branches --------------------------------------------------------------------------------

def _sib_branch(gI, gJ, in0, in1, in2, selfs, gk, mk, use_backup, phased, wpair, wback):
    """No-parent imputation of S: (S, V, D, EM) each (F, b), NaN = none; EM = E[G_M].
    `wpair(a, c)` and `wback(a, c)` give (F or 1, b) prior weights for the pair branches and
    the backup.  The branch order and the pair rules are F5's `_sib_branch` (the core's)."""
    F, b = gk.shape[0], gk.shape[2]
    S = np.full((F, b), np.nan)
    V = np.full((F, b), np.nan)
    D = np.zeros((F, b))
    EM = np.full((F, b), np.nan)
    n0, n1 = in0.sum(1), in1.sum(1)
    n2 = in2.sum(1) + sum(m.sum(1) for m, _ in selfs)
    done = np.zeros((F, b), dtype=bool)
    wp3 = lambda a, c: wpair(a, c)[:, None, :]          # noqa: E731  (F, 1, b)

    def put(sel, m, v, d, e):
        S[sel], V[sel], D[sel], EM[sel] = m[sel], v[sel], d[sel], e[sel]

    if phased is not None and in1.shape[1]:
        flags, ph1, ph2 = phased                         # (F, P, 4, b), (F, P, b, 2) x2
        cons = in1 & (flags.sum(2) == 1)
        sh1 = flags[:, :, 2] | flags[:, :, 3]            # sib 1's shared haplotype is 1
        sh2 = flags[:, :, 1] | flags[:, :, 3]
        c1 = np.clip(ph1, 0, 1)
        c2 = np.clip(ph2, 0, 1)
        x = np.where(sh1, c1[..., 1], c1[..., 0])
        y1 = np.where(sh1, c1[..., 0], c1[..., 1])
        y2 = np.where(sh2, c2[..., 0], c2[..., 1])
        mu, var, em, ok = sib_phased_ibd1(x, y1, y2, wp3)
        use = cons & ok
        m, v, d, K = _agg(use, mu, var)
        e = _agg(use, em, em)[0]
        sel = (n0 == 0) & (n1 > 0) & (K > 0)
        put(sel, m, v, d, e)
        done |= sel
    if use_backup:
        sel = ~done & (n0 == 0) & (n1 == 0) & (n2 == 0)
        if sel.any():
            mu, var, em, ok = sib_backup(gk, ~mk, wback)
            ok = sel & ok & (mu >= 0) & (mu <= 4)
            put(ok, mu, var, np.zeros_like(mu), em)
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
        mu, var, em, ok = sib_pair(state, g1, g2, wp3)
        bad = (mask & ~ok).any(1)
        m, v, d, _ = _agg(mask, mu, var)
        e = _agg(mask, em, em)[0]
        put(sel & ~bad, m, v, d, e)
        done |= sel
    return S, V, D, EM


def _par_branch(gp, gI, gJ, in0, in1, in2, selfs, gk, mk, use_backup, phased, wmis, wback,
                edge, core_hap_read):
    """One-parent imputation of the missing parent where the parent's call is present:
    (M, V, D), (F, b), NaN = none.  `wmis(c)` and `wback(c)` give (F or 1, b) prior weights of
    the missing parent for the pair branches and the backup; `edge` None or (f_exact (F or 1,
    b)) for the core's NaN at a frequency of exactly 0 or 1 in its ratio formulas (parity
    mode).  Branch order and rules are F5's `_par_branch` (the core's)."""
    F, b = gk.shape[0], gk.shape[2]
    M = np.full((F, b), np.nan)
    V = np.full((F, b), np.nan)
    D = np.zeros((F, b))
    err = (~_possible(gk, gp[:, None, :])).any(1)
    gp = np.clip(gp, 0, 2)                      # uncalled cells are `err` and never selected
    n0, n1 = in0.sum(1), in1.sum(1)
    n2 = in2.sum(1) + sum(s[0].sum(1) for s in selfs)
    done = err.copy()
    wm3 = lambda c: wmis(c)[:, None, :]          # noqa: E731
    if phased is not None:
        sflags, pflags, ph, I, J = phased
        ph = np.clip(ph, 0, 1)
        pcons = pflags.sum(2) == 1                                     # (F, k, b)
        po_off = pflags[:, :, 1] | pflags[:, :, 3]          # the child's hap shared with the parent
        if in1.shape[1]:
            scons = sflags.sum(2) == 1
            sh1 = sflags[:, :, 2] | sflags[:, :, 3]
            sh2 = sflags[:, :, 1] | sflags[:, :, 3]
            pc1, pc2 = pcons[:, I], pcons[:, J]
            o1, o2 = po_off[:, I], po_off[:, J]
            ok = in1 & scons & pc1 & pc2
            caseA = ok & (o1 == sh1) & (o2 == sh2)
            caseB = ok & (o1 != sh1) & (o2 != sh2)
            ph1, ph2 = ph[:, I], ph[:, J]                               # (F, P, b, 2)
            ya = np.where(o1, ph1[..., 0], ph1[..., 1])
            yb = np.where(o2, ph2[..., 0], ph2[..., 1])
            if core_hap_read:
                xb = np.where(sh1, ph2[..., 1], ph2[..., 0])            # the earlier core's read
            else:
                xb = np.where(sh1, ph1[..., 1], ph1[..., 0])            # the shared haplotype
            muA, vA, okA = par_distinct(ya, yb, wm3)
            muB, vB, okB = par_transmitted(xb, wm3)
            use = (caseA & okA) | (caseB & okB)
            mu = np.where(caseA, muA, muB)
            var = np.where(caseA, vA, vB)
            m, v, d, K = _agg(use, mu, var)
            sel = ~done & (n0 == 0) & (n1 > 0) & (K > 0)
            M[sel], V[sel], D[sel] = m[sel], v[sel], d[sel]
            done |= sel
        masks = [in2] + [s[0] for s in selfs]
        sib1 = [np.broadcast_to(I[None, :, None], in2.shape)] + [
            np.broadcast_to(np.asarray(s[2]).reshape((1, -1, 1)) if np.ndim(s[2]) else
                            np.full((1, 1, 1), int(s[2])), s[0].shape) for s in selfs]
        mask = np.concatenate(masks, axis=1)
        kid = np.concatenate(sib1, axis=1)                              # (F, Q, b) sib 1 index
        Fi = np.arange(F)[:, None, None]
        Bi = np.arange(b)[None, None, :]
        pc = pcons[Fi, kid, Bi]
        off = po_off[Fi, kid, Bi]
        y = np.where(off, ph[Fi, kid, Bi, 0], ph[Fi, kid, Bi, 1])
        mu, var, okt = par_transmitted(y, wm3)
        use = mask & pc & okt
        m, v, d, K = _agg(use, mu, var)
        sel = ~done & (n0 == 0) & (n1 == 0) & (n2 > 0) & (K > 0)
        good = sel & (m >= 0) & (m <= 2)
        M[good], V[good], D[good] = m[good], v[good], d[good]
        done |= sel
    if use_backup:
        sel = ~done & (n0 == 0) & (n1 == 0) & (n2 == 0)
        if sel.any():
            m, v, ok = par_backup(gp, np.where(mk, 0, gk), wback)
            ok = sel & ok
            M[ok], V[ok] = m[ok], v[ok]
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
        gpp = np.broadcast_to(gp[:, None, :], g1.shape)
        mu, var, ok = par_pair(state, gpp, g1, g2, wm3)
        if edge is not None and state > 0:
            fe = edge[:, None, :]
            at = (fe <= 0) | (fe >= 1)
            if np.any(at):
                Lt = lik_tables()[('par', state)]
                code = gpp * 9 + g1 * 3 + g2
                pe = hwe(np.clip(fe, 0, 1))
                B0 = sum(Lt[:, c][code] * pe[..., c] for c in range(3))
                ok = ok & ~(at & _ratio_mask('par', state)[code] & ~(B0 > 0))
        bad = (mask & ~ok).any(1)
        m, v, d, _ = _agg(mask, mu, var)
        s = sel & ~bad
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
            wpair, wback = hg.pair, hg.backup
        else:
            gpr = prior.view(rows, obs_m[rows])
            wpair = wback = gpr.pair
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
                                      use_backup, ph_sib, wpair, wback)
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
            pm32 = hwe(np.clip(fm32, _CLIP, 1 - _CLIP))
            pkb = hwe(fk)
            wmis = lambda c, p=pm32: p[..., c]                  # noqa: E731
            wmb = lambda c, p=pkb: p[..., c]                    # noqa: E731
            edge = fm32
        else:
            wmis = wmb = gpr.missing(gp)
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
                                 mk, use_backup, ph_par, wmis, wmb, edge, core_hap_read)
        gpf = np.where(pcall, gp, 0).astype(np.float64)
        om = obs_m[rows][:, None]
        out['h'][rows] = np.where(pcall, Mp, Ss / 2.0)
        out['S'][rows] = np.where(pcall, gpf + Mp, Ss)
        out['V'][rows] = np.where(pcall, Vp, Vs)
        out['D'][rows] = np.where(pcall, Dp, Ds)
        out['mother'][rows] = np.where(pcall, np.where(om, gpf, Mp), EMs)
        out['father'][rows] = np.where(pcall, np.where(om, Mp, gpf), Ss - EMs)
    return LinPosterior(**out)
