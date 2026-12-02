r"""Relatives-only messages: the prior of `snipar_lin` (hybrid design section 2.4; task HB-2).

`snipar_lin` keeps snipar's likelihood of a nuclear family's genotyped children given the latent
parents' genotypes, $L(G_M,G_F)$, and replaces snipar's Hardy-Weinberg prior with the relatives'
prior $\pi(G_M,G_F)=\Pr(G_M,G_F\mid D_{\rm rel})$ (design 2.1).  This module computes that prior
from glaive's Gaussian machinery: per nuclear family, the best linear predictor of the latent
parents' genotypes from their relatives alone, turned into a law on $\{0,1,2\}^2$ by the damped
tilt.  The posterior itself (the generalized likelihood tables) is task HB-1's.

Terms.  A *nuclear family* is a couple and their children; a *family* is the whole related
network.  The *eligible relatives* of a couple are the genotyped nodes of its family except the
couple's genotyped children and every descendant of a genotyped child (design 2.1: given the
parents, the children are independent of everyone else, but not of their own descendants).
Descendants of a *latent* child of the couple stay eligible.

Sides.  Each target (a couple) has two sides, [mother, father]; `side` says what each is:
  SIDE_MESSAGE   a latent parent: she gets a Gaussian message (uninformative when she has no
                 eligible relative, and then her prior is Hardy-Weinberg)
  SIDE_GIVEN     a genotyped parent: she is part of snipar's data, not of the prior.  The other
                 parent's message conditions on her genotype (design 2.4: in the precision form
                 her share moves to the children's terms), so a one-parent family gets a prior
                 over the missing parent alone, $\Pr(G_F\mid G_M=g_M, D_{\rm rel})$
  SIDE_NONE      no parent node (an ensemble member in which the child has an unknown parent):
                 Hardy-Weinberg
  SIDE_OBSERVED  an ensemble member in which this parent is a genotyped node although the MAP
                 graph has her latent: a point mass at her called genotype (Hardy-Weinberg when
                 the call is missing)
A target with no SIDE_GIVEN side has a prior over the ordered pair (`kind` 'pair', 3x3); one with
one SIDE_GIVEN side a prior over the other parent (`kind` 'single', 3-vector); both given:
`kind` 'none' (nothing to impute).

The Gaussian message (covariance form).  In $\sigma$ units ($\sigma^2=2p(1-p)$ per SNP), for the
latent sides $P$ of a target and its conditioning set $O$ (its eligible relatives within
`degree` of a latent parent, plus a genotyped parent), with $A=2\Phi_{PP}$, $C=2\Phi_{PO}$ and
$K=2\Phi_{OO}$:
$$\hat x_P=B\,x_O,\quad B=CK^{-1},\qquad \Sigma=A-BC^\top,\qquad R^2_p=1-\Sigma_{pp}/A_{pp}.$$
$B$ and $\Sigma$ do not depend on the SNP, so the means are one sparse product per block
(`MessagePlan.W`, unitless weights on centered genotypes: $m_p-\mu=W_p(g-\mu)$).  The kinship
comes from `fam.kinship`, so the same path serves a pedigree (`from_pedigree`, `from_parents`,
`from_table`), a pair-table graph (`from_pairs`, whose latent nodes are pedigree nodes) and
pedImpute's moment tables (`from_structure`: latent slot to row from `couple_relative`, within a
couple from `couples`, across couples from `couple_couple`).  Moment tables are used in expected
kinship; the descendants excluded are those of the skeleton.

The precision form (`form='precision'`, a pedigree known as a whole, design 2.4).  glaive's
precision system gives the posterior of the latent sides given every genotyped node of the
pedigree component: mean weights $B_{\rm all}$ (on observed nodes) and covariance $Z$ (the
selected inverse).  The genotyped children enter it through Gaussian factors
$x_c=a^\top x_P+e_c$, $a=(\tfrac12,\tfrac12)$, $\mathrm{Var}(e_c)=D_c$ (Mendelian sampling), so
the relatives-only message is the full posterior with them removed:
$$\Sigma^{-1}=Z^{-1}-\sum_c\frac{aa^\top}{D_c},\qquad
  \Sigma^{-1}\hat x_P=Z^{-1}B_{\rm all}x_O-\sum_c\frac{a\,(x_c-\tfrac12x_{\rm given})}{D_c}.$$
This is exact when the descendants of the genotyped children reach the parents only through the
children.  It is not when a descendant has another latent ancestor related to the parents (a
child married to a latent cousin, with a genotyped grandchild): the grandchild then informs the
parents through that ancestor.  The removal then leaves weight on the children or their
descendants; a target whose weight there exceeds `_EXACT_TOL` is recomputed in the covariance
form (degree none, uncapped), counted in `diagnostics['precision_fallback']`.  On a pedigree the
two forms give the same message (unit test).

The tilt (design 2.4).  The relatives' Gaussian likelihood of $G_P$ is the posterior
$N(\hat x,\Sigma)$ divided by the prior $N(0,A)$: in genotype units $k=\mu+\sigma x$,
$$\log\lambda(k)=\kappa\big(\eta^\top k-\tfrac12k^\top\Lambda k\big),\qquad
  \Lambda=\frac{J}{\sigma^2},\quad \eta=\frac{\Sigma^{-1}(m-\mu)+J\mu}{\sigma^2},\quad
  J=\Sigma^{-1}-A^{-1}\ (\text{clipped to be positive semidefinite}),$$
with $m$ the relatives-only mean and $\mu=2p$.  The prior is
$\pi(a,b)\propto\mathrm{HWE}_p(a)\,\mathrm{HWE}_p(b)\,\lambda(a,b)$: always a valid law,
Hardy-Weinberg when the relatives carry no information or at $\kappa=0$.  $\kappa=0.8$
(`KAPPA`, design 2.4 and Appendix A2) tempers the message, which is sharper than the relatives'
true likelihood.  A related couple has a joint $2\times2$ message; the Hardy-Weinberg base drops
their prior correlation and an inbred parent's excess homozygosity (design 2.4: a small
approximation; dividing by $A$ keeps a couple with no eligible relative exactly at snipar's
prior).  A monomorphic SNP ($\sigma^2=0$) gets the Hardy-Weinberg point mass.

Ensembles (`FamilyEnsemble`, design 8.3).  Targets are couples of the MAP graph, where snipar
runs.  Each member $k$ gives the message of the parents, in that member, of the MAP couple's
representative child, with the MAP's genotyped children and their descendants (in the member)
excluded; the prior is the mixture $\sum_k w_k\pi_k$ of the members' priors over the members of
the couple's component.  Member sides follow the MAP's: a MAP-latent parent who is genotyped in
the member is SIDE_OBSERVED there, an unknown one SIDE_NONE.

Usage (task HB-3):

    mp = message_plan(fam, couples)                 # couples: indices into fam.couples()
    # per block: g (len(mp.rows), b) float dosages (NaN missing) of mp.rows; mu (b,) = 2 p
    pr = mp.priors(g, mu)                           # pr.pair (t, b, 3, 3) over (G_M, G_F)
                                                    # pr.single (t, b, 3), pr.free_side (t,)
    eta, lam = mp.message(g, mu)                    # the tempered Gaussian message itself
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from ._ensemble import FamilyEnsemble
from ._gaussian import MAX_RELATIVES, _group_phis
from ._precision import PrecisionSystem, _restrict

__all__ = ['MessagePlan', 'MixtureMessagePlan', 'Priors', 'message_plan', 'hwe', 'tilt_pair',
           'tilt_single', 'KAPPA', 'SIDE_MESSAGE', 'SIDE_GIVEN', 'SIDE_NONE', 'SIDE_OBSERVED',
           'FORMS']

KAPPA = 0.8                     # tempering of the Gaussian message (design 2.4)
SIDE_MESSAGE, SIDE_GIVEN, SIDE_NONE, SIDE_OBSERVED = 0, 1, 2, 3
FORMS = ('covariance', 'precision')
_W_EPS = 1e-12                  # weights at or below this are dropped from W (as glaive)
_N_REL_EPS = 1e-8               # a relative counts as used above this weight (as glaive)
_EXACT_TOL = 1e-8               # precision form: largest weight left on excluded nodes
_SIG_FLOOR = 1e-10              # floor of the eigenvalues of Sigma (sigma^2 units)
_EIG_RTOL = 1e-10               # K eigenvalues below this times the largest are dropped
_VAR_EPS = 1e-12                # sigma^2 at or below this: a monomorphic SNP
_K3 = np.arange(3.0)


# ---- the tilt ----------------------------------------------------------------------------------

def hwe(p):
    """Hardy-Weinberg proportions of 0, 1, 2 copies: (..., 3) for frequencies p (...)."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([(1.0 - p) ** 2, 2.0 * p * (1.0 - p), p * p], axis=-1)


def _normalize(lw, axes):
    with np.errstate(invalid='ignore'):
        lw = lw - np.max(lw, axis=axes, keepdims=True)
    w = np.exp(lw)
    return w / np.sum(w, axis=axes, keepdims=True)


def _log(x):
    with np.errstate(divide='ignore'):
        return np.log(x)


def tilt_single(eta, lam, p=None, *, base=None):
    r"""The law on $\{0,1,2\}$ proportional to $\mathrm{HWE}_p(k)\exp(\eta k-\tfrac12\lambda k^2)$:
    (..., 3) for eta, lam (...) (already tempered).  `base` (..., 3) replaces the
    Hardy-Weinberg log-probabilities."""
    eta = np.asarray(eta, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    lb = _log(hwe(p)) if base is None else base
    lw = lb + eta[..., None] * _K3 - 0.5 * lam[..., None] * _K3 ** 2
    return _normalize(lw, -1)


def tilt_pair(eta, lam, p=None, *, base=None):
    r"""The law on $\{0,1,2\}^2$ (mother, father) proportional to
    $\mathrm{HWE}_p(a)\mathrm{HWE}_p(b)\exp(\eta^\top k-\tfrac12k^\top\Lambda k)$, $k=(a,b)$:
    (..., 3, 3) for eta (..., 2) and lam (..., 2, 2) (already tempered).  `base` (..., 2, 3)
    replaces the per-side Hardy-Weinberg log-probabilities."""
    eta = np.asarray(eta, dtype=np.float64)
    lam = np.asarray(lam, dtype=np.float64)
    if base is None:
        lh = _log(hwe(p))
        b0, b1 = lh, lh
    else:
        b0, b1 = base[..., 0, :], base[..., 1, :]
    a = _K3[:, None]
    b = _K3[None, :]
    e0, e1 = eta[..., 0, None, None], eta[..., 1, None, None]
    l00, l01, l11 = (lam[..., 0, 0, None, None], lam[..., 0, 1, None, None],
                     lam[..., 1, 1, None, None])
    lw = (b0[..., :, None] + b1[..., None, :] + e0 * a + e1 * b
          - 0.5 * (l00 * a * a + 2.0 * l01 * a * b + l11 * b * b))
    return _normalize(lw, (-2, -1))


@dataclass
class Priors:
    """The relatives' priors of a block, family-major (as `_snipar_pcov.block_posterior`).

    pair       (t, b, 3, 3) prior of (G_M, G_F) for targets of kind 'pair', NaN elsewhere
    single     (t, b, 3) prior of the free parent for targets of kind 'single', NaN elsewhere
    free_side  (t,) 0 (mother) or 1 (father) for kind 'single', -1 elsewhere
    kind       (t,) str 'pair', 'single' or 'none'"""
    pair: np.ndarray
    single: np.ndarray
    free_side: np.ndarray
    kind: np.ndarray


# ---- the plan ----------------------------------------------------------------------------------

@dataclass
class MessagePlan:
    r"""Relatives-only messages of a set of couples (see the module docstring).

    key         'messages[<form>]'
    couples     (t,) couple index of each target in the graph's `couples()` (the MAP graph's
                for an ensemble)
    slots       (t, 2) node of each side [mother, father] (-1: none)
    side        (t, 2) int8 SIDE_* code of each side
    kind        (t,) str 'pair', 'single' or 'none'
    rows        (r,) sorted genotype rows the plan reads (the block's `g` rows)
    nodes       (n,) graph nodes the plan reads; node_indptr, node_pos: CSR of positions in
                `rows` of each node's genotype rows (an MZ group has several)
    W           (2t, n) CSR unitless weights: row 2 i + s is side s of target i,
                $m-\mu=W(g_{\rm node}-\mu)$ (zero rows for sides without a message)
    sigma       (t, 2, 2) relatives-only posterior covariance of the message sides, sigma^2
                units (zero outside them)
    prior_cov   (t, 2, 2) prior covariance $A=2\Phi_{PP}$ of the message sides (zero outside)
    G, J        (t, 2, 2) $\Sigma^{-1}$ and the likelihood precision $J=\Sigma^{-1}-A^{-1}$
                (positive semidefinite) on the message sides, zero outside
    r2          (t, 2) $R_p^2=1-\Sigma_{pp}/A_{pp}$ of message sides, NaN elsewhere
    obs_col     (t, 2) position in `nodes` of a SIDE_OBSERVED side's node, -1 elsewhere
    n_relatives (t,) eligible relatives with a weight above 1e-8
    solver      (t,) str 'covariance', 'precision' or 'precision_fallback'
    kappa       the default tempering of `message` and `priors`
    diagnostics dict of counts"""
    key: str
    couples: np.ndarray
    slots: np.ndarray
    side: np.ndarray
    kind: np.ndarray
    rows: np.ndarray
    nodes: np.ndarray
    node_indptr: np.ndarray
    node_pos: np.ndarray
    W: sp.csr_matrix
    sigma: np.ndarray
    prior_cov: np.ndarray
    G: np.ndarray
    J: np.ndarray
    r2: np.ndarray
    obs_col: np.ndarray
    n_relatives: np.ndarray
    solver: np.ndarray
    kappa: float = KAPPA
    diagnostics: dict = field(default_factory=dict)

    @property
    def n_targets(self):
        return int(self.couples.size)

    def node_dosages(self, g):
        """(n, b) dosage of each node: the mean of its called genotype rows (an MZ group's
        called members), NaN when none is called.  g: (len(rows), b) dosages, NaN missing."""
        g = np.asarray(g, dtype=np.float64)
        if g.ndim != 2 or g.shape[0] != self.rows.size:
            raise ValueError('g must have shape (%d, b)' % self.rows.size)
        n = self.nodes.size
        M = sp.csr_matrix((np.ones(self.node_pos.size), self.node_pos, self.node_indptr),
                          shape=(n, self.rows.size))
        called = ~np.isnan(g)
        s = M @ np.where(called, g, 0.0)
        c = M @ called.astype(np.float64)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(c > 0, s / np.maximum(c, 1.0), np.nan)

    def means(self, g, mu):
        """(t, b, 2) relatives-only mean genotype of each side (genotype units, 0..2), NaN for
        sides without a message.  g: (len(rows), b) dosages (NaN missing, filled with mu as
        the engine does); mu: (b,) expected dosage 2 p."""
        mu = np.asarray(mu, dtype=np.float64).reshape(-1)
        dm = self._centered_means(g, mu)
        m = mu[None, :, None] + dm
        m[self.side != SIDE_MESSAGE] = np.nan
        return m

    def _centered_means(self, g, mu):
        t = self.n_targets
        b = mu.size
        if not self.nodes.size:
            return np.zeros((t, b, 2))
        x = self.node_dosages(g) - mu[None, :]
        x = np.where(np.isnan(x), 0.0, x)
        return np.asarray(self.W @ x).reshape(t, 2, b).transpose(0, 2, 1)

    def message(self, g, mu, kappa=None):
        r"""The tempered Gaussian message in genotype units: (eta (t, b, 2), lam (t, b, 2, 2)),
        $\log\lambda(k)=\eta^\top k-\tfrac12k^\top\Lambda k$; zero for sides without a message and
        at monomorphic SNPs."""
        kappa = self.kappa if kappa is None else float(kappa)
        mu = np.asarray(mu, dtype=np.float64).reshape(-1)
        p = 0.5 * mu
        s2 = 2.0 * p * (1.0 - p)
        ok = s2 > _VAR_EPS
        inv = np.where(ok, kappa / np.where(ok, s2, 1.0), 0.0)            # (b,)
        dm = self._centered_means(g, mu)                                  # (t, b, 2)
        Jmu = self.J.sum(axis=2)                                          # (t, 2): J 1
        eta = (np.einsum('tij,tbj->tbi', self.G, dm) + Jmu[:, None, :] * mu[None, :, None])
        eta = eta * inv[None, :, None]
        lam = self.J[:, None, :, :] * inv[None, :, None, None]
        return eta, lam

    def _base(self, g, mu):
        """(t, b, 2, 3) per-side log base: Hardy-Weinberg, or a point mass at the called
        genotype of a SIDE_OBSERVED side."""
        mu = np.asarray(mu, dtype=np.float64).reshape(-1)
        lh = _log(hwe(0.5 * mu))                                          # (b, 3)
        base = np.broadcast_to(lh[None, :, None, :],
                               (self.n_targets, mu.size, 2, 3)).copy()
        ti, si = np.nonzero(self.side == SIDE_OBSERVED)
        if ti.size:
            dos = self.node_dosages(g)[self.obs_col[ti, si]]               # (k, b)
            k = np.rint(dos)
            okc = ~np.isnan(k)
            pm = np.where(_K3[None, None, :] == np.where(okc, k, -1)[:, :, None], 0.0, -np.inf)
            base[ti, :, si, :] = np.where(okc[:, :, None], pm, base[ti, :, si, :])
        return base

    def priors(self, g, mu, kappa=None):
        """The relatives' priors of a block (`Priors`): g (len(rows), b) dosages (NaN
        missing), mu (b,) the expected dosage 2 p of the run's mean model."""
        mu = np.asarray(mu, dtype=np.float64).reshape(-1)
        t, b = self.n_targets, mu.size
        eta, lam = self.message(g, mu, kappa)
        base = self._base(g, mu)
        pair = np.full((t, b, 3, 3), np.nan)
        single = np.full((t, b, 3), np.nan)
        free = np.full(t, -1, dtype=np.int64)
        ip = np.flatnonzero(self.kind == 'pair')
        if ip.size:
            pair[ip] = tilt_pair(eta[ip], lam[ip], base=base[ip])
        isg = np.flatnonzero(self.kind == 'single')
        if isg.size:
            f = np.where(self.side[isg, 0] == SIDE_GIVEN, 1, 0)
            free[isg] = f
            ar = np.arange(isg.size)
            single[isg] = tilt_single(eta[isg][ar, :, f], lam[isg][ar, :, f, f],
                                      base=base[isg][ar, :, f, :])
        return Priors(pair=pair, single=single, free_side=free, kind=self.kind.copy())


@dataclass
class MixtureMessagePlan:
    """The messages of a FamilyEnsemble: per-member `MessagePlan`s whose priors are mixed with
    the members' weights (module docstring).  `rows` is the union of the members' rows; the
    targets, `slots`, `side` and `kind` are the MAP graph's.

    members   list of (MessagePlan, weight, target): `target` (t_k,) maps the member plan's
              targets to the mixture's
    """
    key: str
    couples: np.ndarray
    slots: np.ndarray
    side: np.ndarray
    kind: np.ndarray
    rows: np.ndarray
    members: list
    kappa: float = KAPPA
    diagnostics: dict = field(default_factory=dict)

    @property
    def n_targets(self):
        return int(self.couples.size)

    def priors(self, g, mu, kappa=None):
        """The mixture of the members' priors (`Priors`); g (len(rows), b), mu (b,)."""
        mu = np.asarray(mu, dtype=np.float64).reshape(-1)
        g = np.asarray(g, dtype=np.float64)
        t, b = self.n_targets, mu.size
        pair = np.zeros((t, b, 3, 3))
        single = np.zeros((t, b, 3))
        free = np.full(t, -1, dtype=np.int64)
        for plan, w, tgt in self.members:
            pos = np.searchsorted(self.rows, plan.rows)
            pr = plan.priors(g[pos], mu, kappa)
            ip = plan.kind == 'pair'
            pair[tgt[ip]] += w * pr.pair[ip]
            isg = plan.kind == 'single'
            single[tgt[isg]] += w * pr.single[isg]
            free[tgt[isg]] = pr.free_side[isg]
        pair[self.kind != 'pair'] = np.nan
        single[self.kind != 'single'] = np.nan
        return Priors(pair=pair, single=single, free_side=free, kind=self.kind.copy())


# ---- targets -----------------------------------------------------------------------------------

def _children_csr(fam):
    """(indptr, children) of every node, children sorted."""
    n = fam.n_nodes
    hm, hf = fam.mother >= 0, fam.father >= 0
    kid = np.concatenate([np.flatnonzero(hm), np.flatnonzero(hf)]).astype(np.int64)
    par = np.concatenate([fam.mother[hm], fam.father[hf]]).astype(np.int64)
    o = np.lexsort((kid, par))
    indptr = np.concatenate([[0], np.cumsum(np.bincount(par, minlength=n))]).astype(np.int64)
    return indptr, kid[o]


def _closure(ch, seeds):
    """Seeds and all their descendants (sorted nodes)."""
    indptr, kids = ch
    seen = np.unique(np.asarray(seeds, dtype=np.int64))
    front = seen
    while front.size:
        cnt = indptr[front + 1] - indptr[front]
        if not cnt.sum():
            break
        start = np.repeat(indptr[front], cnt)
        off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        nxt = np.unique(kids[start + off])
        front = np.setdiff1d(nxt, seen, assume_unique=True)
        seen = np.union1d(seen, front)
    return seen


def _kind(side):
    given = (side == SIDE_GIVEN).sum(axis=1)
    return np.where(given == 0, 'pair', np.where(given == 1, 'single', 'none')).astype('<U6')


@dataclass
class _Targets:
    slots: np.ndarray           # (t, 2)
    side: np.ndarray            # (t, 2) int8
    kids: list                  # genotyped children nodes of each target (precision form)
    excl: list                  # excluded nodes (sorted) of each target


def _couple_targets(fam, couples):
    cp = fam.couples()
    couples = np.asarray(couples, dtype=np.int64).reshape(-1)
    if couples.size and (couples.min() < 0 or couples.max() >= cp.n):
        raise ValueError('couples must index fam.couples() (%d couples)' % cp.n)
    slots = np.stack([cp.mother[couples], cp.father[couples]], axis=1).astype(np.int64)
    gen = fam.genotyped
    side = np.where(gen[slots], SIDE_GIVEN, SIDE_MESSAGE).astype(np.int8)
    ch = _children_csr(fam)
    kids, excl = [], []
    for c in couples:
        k = cp.children_of(int(c))
        k = k[gen[k]]
        kids.append(k)
        excl.append(_closure(ch, k) if k.size else np.zeros(0, np.int64))
    return _Targets(slots=slots, side=side, kids=kids, excl=excl)


# ---- solves ------------------------------------------------------------------------------------

def _psd_clip(M, floor=0.0):
    """Symmetric (..., k, k) with eigenvalues clipped below at `floor`; also whether any was."""
    M = 0.5 * (M + np.swapaxes(M, -1, -2))
    w, V = np.linalg.eigh(M)
    bad = w < floor
    if not bad.any():
        return M, np.zeros(M.shape[:-2], dtype=bool)
    w = np.maximum(w, floor)
    return np.einsum('...ij,...j,...kj->...ik', V, w, V), bad.any(axis=-1)


def _robust_solve(K, C):
    """B = C K^{-1} for one (n, n) K and (k, n) C; K's eigenvalues at or below _EIG_RTOL times
    the largest are dropped (a pseudo-inverse).  Returns (B, repaired)."""
    w, V = np.linalg.eigh(0.5 * (K + K.T))
    keep = w > _EIG_RTOL * max(float(w.max(initial=0.0)), 1e-300)
    rep = bool((~keep).any())
    Vi = V[:, keep] / w[keep]
    return (C @ Vi) @ V[:, keep].T, rep


def _finish(A, Sig):
    """(Sigma clipped, G, J, clipped flags) for stacks of (k, k) A and Sigma."""
    Sig, c1 = _psd_clip(Sig, _SIG_FLOOR)
    G = np.linalg.inv(Sig)
    J, c2 = _psd_clip(G - np.linalg.inv(A), 0.0)
    return Sig, 0.5 * (G + np.swapaxes(G, -1, -2)), J, c1, c2


# ---- the covariance form -------------------------------------------------------------------------

def _sets(fam, tg, degree, max_relatives, idx=None):
    """Conditioning sets (sorted genotyped nodes) of targets `idx` (default all): eligible
    relatives within `degree` of a latent side (the pedigree component when None), plus the
    genotyped nodes of SIDE_GIVEN and SIDE_OBSERVED sides; capped at `max_relatives` (the
    given and observed nodes always kept, then the highest kinship to the latent sides)."""
    idx = np.arange(tg.slots.shape[0]) if idx is None else np.asarray(idx, dtype=np.int64)
    gen = fam.genotyped
    msg = tg.side[idx] == SIDE_MESSAGE
    lat = np.unique(tg.slots[idx][msg])
    rel_of = {}
    if degree is None:
        comp = fam.components()
        gnodes = {}
        for v in lat.tolist():
            c = int(comp.label[v])
            if c not in gnodes:
                nn = comp.nodes_of(c)
                gnodes[c] = nn[gen[nn]]
            rel_of[v] = gnodes[c]
    elif lat.size:
        rel = fam.relatives(lat, int(degree), min_degree=1, genotyped_only=True)
        for k, v in enumerate(lat.tolist()):
            rel_of[v] = rel.of(k)[0]
    sets, keep_always = [], []
    for i in idx.tolist():
        ms = [int(tg.slots[i, s]) for s in (0, 1) if tg.side[i, s] == SIDE_MESSAGE]
        fixed = np.array([int(tg.slots[i, s]) for s in (0, 1)
                          if tg.side[i, s] in (SIDE_GIVEN, SIDE_OBSERVED)], dtype=np.int64)
        parts = [rel_of[v] for v in ms] + [fixed]
        o = np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)
        o = np.setdiff1d(o, tg.excl[i], assume_unique=True)
        o = np.setdiff1d(o, np.asarray(ms, dtype=np.int64), assume_unique=False)
        sets.append(o if ms else np.zeros(0, np.int64))
        keep_always.append(fixed)
    n_capped = 0
    if max_relatives is not None:
        cap = int(max_relatives)
        for j, i in enumerate(idx.tolist()):
            o = sets[j]
            if o.size <= cap:
                continue
            n_capped += 1
            ms = [int(tg.slots[i, s]) for s in (0, 1) if tg.side[i, s] == SIDE_MESSAGE]
            sc = np.zeros(o.size)
            for v in ms:
                sc += fam.kinship(np.full(o.size, v), o)
            fx = np.isin(o, keep_always[j])
            order = np.lexsort((o, -sc, ~fx))
            sets[j] = np.sort(o[order[:cap]])
    return sets, n_capped


def _covariance(fam, tg, degree, max_relatives, idx=None):
    """Messages of targets `idx` (default all) in the covariance form: a list of per-target
    (obs nodes, B (k, n), Sigma (k, k), A (k, k), message sides) and counts."""
    idx = np.arange(tg.slots.shape[0]) if idx is None else np.asarray(idx, dtype=np.int64)
    sets, n_capped = _sets(fam, tg, degree, max_relatives, idx)
    Rs, ks = [], []
    for j, i in enumerate(idx.tolist()):
        ms = np.array([int(tg.slots[i, s]) for s in (0, 1) if tg.side[i, s] == SIDE_MESSAGE],
                      dtype=np.int64)
        Rs.append(np.concatenate([ms, sets[j]]))
        ks.append(ms.size)
    phis = _group_phis(fam, Rs)
    out = [None] * idx.size
    by_shape = {}
    for j in range(idx.size):
        if ks[j]:
            by_shape.setdefault((ks[j], Rs[j].size - ks[j]), []).append(j)
    n_rep = 0
    for (k, n), js in sorted(by_shape.items()):
        P = 2.0 * np.stack([phis[j] for j in js])
        A = P[:, :k, :k]
        C = P[:, :k, k:]
        K = P[:, k:, k:]
        if n:
            try:
                B = np.linalg.solve(K, np.swapaxes(C, 1, 2)).swapaxes(1, 2)
                bad = ~np.isfinite(B).all(axis=(1, 2))
            except np.linalg.LinAlgError:
                B = np.empty_like(C)
                bad = np.ones(len(js), dtype=bool)
            for q in np.flatnonzero(bad):
                B[q], _ = _robust_solve(K[q], C[q])
                n_rep += 1
            Sig = A - B @ np.swapaxes(C, 1, 2)
        else:
            B = np.zeros((len(js), k, 0))
            Sig = A.copy()
        for q, j in enumerate(js):
            out[j] = (Rs[j][k:], B[q], Sig[q], A[q])
    return out, {'n_sets_capped': n_capped, 'n_solve_repairs': n_rep}


# ---- the precision form ------------------------------------------------------------------------

def _precision(fam, tg):
    """Messages of every target by removing the children's terms from the precision form's
    posterior (module docstring); targets where that is not exact come back as None."""
    t = tg.slots.shape[0]
    out = [None] * t
    msg_any = (tg.side == SIDE_MESSAGE).any(axis=1)
    if not msg_any.any():
        return out, 0
    seeds = np.unique(tg.slots[msg_any][tg.side[msg_any] == SIDE_MESSAGE])
    sub = _restrict(fam, seeds)
    sys_ = PrecisionSystem(sub.mother, sub.father, sub.D, sub.observed)
    lpos = lambda v: sys_.lat_pos[sub.loc[np.asarray(v, dtype=np.int64)]]     # noqa: E731
    opos = lambda v: sys_.obs_pos[sub.loc[np.asarray(v, dtype=np.int64)]]     # noqa: E731
    S = np.unique(lpos(seeds))
    X = sys_.inverse_columns(S)
    BS = sys_.weights(S, columns=X)                                           # (|S|, n_O)
    obs_nodes = sub.nodes[sys_.obs]
    n_fall = 0
    for i in np.flatnonzero(msg_any).tolist():
        ms = [int(tg.slots[i, s]) for s in (0, 1) if tg.side[i, s] == SIDE_MESSAGE]
        gv = [int(tg.slots[i, s]) for s in (0, 1) if tg.side[i, s] == SIDE_GIVEN]
        k = len(ms)
        la = lpos(ms)
        sp_ = np.searchsorted(S, la)
        Z = np.empty((k, k))
        Z[np.arange(k), np.arange(k)] = sys_.variance(la)
        if k == 2:
            Z[0, 1] = Z[1, 0] = sys_.entry(la[:1], la[1:])[0]
        Bt = BS[sp_].toarray()                                                 # (k, n_O)
        kid = tg.kids[i]
        Dc = sub.D[sub.loc[kid]]
        oc = opos(kid)
        s1 = float(np.sum(1.0 / Dc))
        Zi = np.linalg.inv(Z)
        a = np.full(k, 0.5)
        Lam = Zi - s1 * np.outer(a, a)
        e = np.zeros(sys_.n_observed)
        np.add.at(e, oc, 1.0 / Dc)
        if gv:
            e[opos(gv)] -= 0.5 * s1
        H = Zi @ Bt - np.outer(a, e)
        wl, _ = np.linalg.eigh(Lam)
        if wl.min() <= 0:
            n_fall += 1
            continue
        Sig = np.linalg.inv(Lam)
        Wt = Sig @ H
        ex = tg.excl[i]
        ex_obs = opos(ex[sub.loc[ex] >= 0]) if ex.size else np.zeros(0, np.int64)
        ex_obs = ex_obs[ex_obs >= 0]
        if ex_obs.size and np.abs(Wt[:, ex_obs]).max() > _EXACT_TOL * max(1.0, np.abs(Wt).max()):
            n_fall += 1
            continue
        if ex_obs.size:
            Wt[:, ex_obs] = 0.0
        nz = np.flatnonzero((np.abs(Wt) > _W_EPS).any(axis=0))
        A = 2.0 * fam.kinship(np.repeat(ms, k), np.tile(ms, k)).reshape(k, k)
        out[i] = (obs_nodes[nz], Wt[:, nz], Sig, A)
    return out, n_fall


# ---- assembly ----------------------------------------------------------------------------------

def _assemble(fam, tg, res, solver, key, kappa, couples, diag):
    t = tg.slots.shape[0]
    side = tg.side
    sigma = np.zeros((t, 2, 2))
    prior = np.zeros((t, 2, 2))
    G = np.zeros((t, 2, 2))
    J = np.zeros((t, 2, 2))
    r2 = np.full((t, 2), np.nan)
    n_rel = np.zeros(t)
    et, en, ew = [], [], []
    n_sig, n_j = 0, 0
    # batch _finish by k
    for k in (1, 2):
        js = [i for i in range(t) if res[i] is not None and res[i][2].shape[0] == k]
        if not js:
            continue
        A = np.stack([res[i][3] for i in js])
        Sg = np.stack([res[i][2] for i in js])
        Sg, Gk, Jk, c1, c2 = _finish(A, Sg)
        n_sig += int(c1.sum())
        n_j += int(c2.sum())
        for q, i in enumerate(js):
            ms = np.flatnonzero(side[i] == SIDE_MESSAGE)
            ix = np.ix_(ms, ms)
            sigma[i][ix], prior[i][ix], G[i][ix], J[i][ix] = Sg[q], A[q], Gk[q], Jk[q]
            r2[i, ms] = 1.0 - np.diag(Sg[q]) / np.diag(A[q])
            obs, B = res[i][0], res[i][1]
            for r, s in enumerate(ms):
                keep = np.abs(B[r]) > _W_EPS
                et.append(np.full(int(keep.sum()), 2 * i + s))
                en.append(obs[keep])
                ew.append(B[r][keep])
            n_rel[i] = int((np.abs(B) > _N_REL_EPS).any(axis=0).sum()) if B.size else 0
    ti, si = np.nonzero(side == SIDE_OBSERVED)
    cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dtype=dt))
    et, en, ew = cat(et, np.int64), cat(en, np.int64), cat(ew, np.float64)
    nodes = np.unique(np.concatenate([en, tg.slots[ti, si]]))
    W = sp.csr_matrix((ew, (et, np.searchsorted(nodes, en))), shape=(2 * t, nodes.size))
    W.sum_duplicates()
    W.sort_indices()
    obs_col = np.full((t, 2), -1, dtype=np.int64)
    obs_col[ti, si] = np.searchsorted(nodes, tg.slots[ti, si])
    cnt = fam.member_indptr[nodes + 1] - fam.member_indptr[nodes]
    starts = np.repeat(fam.member_indptr[nodes], cnt)
    off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    mrows = fam.member_rows[starts + off].astype(np.int64)
    rows = np.unique(mrows)
    node_indptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    node_pos = np.searchsorted(rows, mrows)
    kind = _kind(side)
    diag = dict(diag)
    diag.update({'n_targets': t, 'kind': {k: int(np.sum(kind == k))
                                          for k in ('pair', 'single', 'none')},
                 'n_message_sides': int(np.sum(side == SIDE_MESSAGE)),
                 'n_sides_with_relatives': int(np.sum(np.nan_to_num(r2) > 1e-12)),
                 'sigma_clipped': n_sig, 'likelihood_clipped': n_j,
                 'solver': {s: int(np.sum(solver == s)) for s in np.unique(solver)}})
    return MessagePlan(key=key, couples=np.asarray(couples, dtype=np.int64), slots=tg.slots,
                       side=side, kind=kind, rows=rows, nodes=nodes, node_indptr=node_indptr,
                       node_pos=node_pos, W=W, sigma=sigma, prior_cov=prior, G=G, J=J, r2=r2,
                       obs_col=obs_col, n_relatives=n_rel, solver=solver.astype(str),
                       kappa=float(kappa), diagnostics=diag)


def _plan_targets(fam, tg, couples, form, degree, max_relatives, kappa):
    t = tg.slots.shape[0]
    solver = np.full(t, 'covariance', dtype=object)
    diag = {'form': form, 'degree': None if degree is None else int(degree),
            'max_relatives': None if max_relatives is None else int(max_relatives)}
    if form == 'precision':
        res, n_fall = _precision(fam, tg)
        solver[:] = 'precision'
        fb = np.flatnonzero([(r is None) and (tg.side[i] == SIDE_MESSAGE).any()
                             for i, r in enumerate(res)])
        if fb.size:
            r2, d2 = _covariance(fam, tg, None, None, fb)
            for j, i in enumerate(fb.tolist()):
                res[i] = r2[j]
            solver[fb] = 'precision_fallback'
            diag.update(d2)
        diag['precision_fallback'] = int(fb.size)
    else:
        res, d2 = _covariance(fam, tg, degree, max_relatives)
        diag.update(d2)
    return _assemble(fam, tg, res, solver, 'messages[%s]' % form, kappa, couples, diag)


def _ensemble_plan(ens, couples, degree, max_relatives, kappa):
    mp = ens.map
    tg0 = _couple_targets(mp, couples)
    t = tg0.slots.shape[0]
    cp = mp.couples()
    couples = np.asarray(couples, dtype=np.int64).reshape(-1)
    kid_rows = [mp.row[k] for k in tg0.kids]
    given_rows = np.where(tg0.side == SIDE_GIVEN, mp.row[np.maximum(tg0.slots, 0)], -1)
    rep_row = np.array([r.min() if r.size else -1 for r in kid_rows], dtype=np.int64)
    if np.any(rep_row < 0):
        raise ValueError('every couple needs a genotyped child')
    comp_of = ens.row_component[rep_row]
    members, rows_all = [], []
    n_none = 0
    for k, g in enumerate(ens.graphs):
        tk = np.flatnonzero(comp_of == ens.component[k])
        if not tk.size:
            continue
        gen = g.genotyped
        ch = _children_csr(g)
        slots = np.full((tk.size, 2), -1, dtype=np.int64)
        side = np.full((tk.size, 2), SIDE_NONE, dtype=np.int8)
        excl = []
        for j, i in enumerate(tk.tolist()):
            v = g.row_node[rep_row[i]]
            par = (g.mother[v], g.father[v]) if v >= 0 else (-1, -1)
            for s in (0, 1):
                if tg0.side[i, s] == SIDE_GIVEN:
                    slots[j, s] = g.row_node[given_rows[i, s]]
                    side[j, s] = SIDE_GIVEN if slots[j, s] >= 0 else SIDE_NONE
                elif par[s] >= 0:
                    slots[j, s] = par[s]
                    side[j, s] = SIDE_OBSERVED if gen[par[s]] else SIDE_MESSAGE
            kn = g.row_node[kid_rows[i]]
            kn = kn[kn >= 0]
            excl.append(_closure(ch, kn) if kn.size else np.zeros(0, np.int64))
            n_none += int(np.sum(side[j] == SIDE_NONE))
        # a GIVEN side whose row is missing from the member stays NONE; keep the MAP's kind
        tgk = _Targets(slots=slots, side=side, kids=[None] * tk.size, excl=excl)
        pk = _plan_targets(g, tgk, couples[tk], 'covariance', degree, max_relatives, kappa)
        pk.kind = _kind(np.where(tg0.side[tk] == SIDE_GIVEN, SIDE_GIVEN, side))
        members.append((pk, float(ens.weights[k]), tk))
        rows_all.append(pk.rows)
    rows = np.unique(np.concatenate(rows_all)) if rows_all else np.zeros(0, np.int64)
    diag = {'form': 'covariance', 'n_members': ens.n_members, 'n_targets': t,
            'member_sides_none': n_none,
            'member_sides_observed': int(sum(np.sum(m[0].side == SIDE_OBSERVED)
                                             for m in members))}
    return MixtureMessagePlan(key='messages[mixture]', couples=couples, slots=tg0.slots,
                              side=tg0.side, kind=_kind(tg0.side), rows=rows, members=members,
                              kappa=float(kappa), diagnostics=diag)


def message_plan(fam, couples, *, form='covariance', degree=3, max_relatives=MAX_RELATIVES,
                 kappa=KAPPA, kinship='expected'):
    r"""The relatives-only messages of `couples` (indices into `fam.couples()`; the MAP graph's
    for a FamilyEnsemble): a `MessagePlan` (a `MixtureMessagePlan` for an ensemble).  See the
    module docstring.

    form           'covariance' (default; any family input) or 'precision' (a pedigree known
                   as a whole: the full posterior with the children's terms removed, on the
                   whole pedigree component, so no degree cap)
    degree         relatives within this degree of a latent parent enter the message (default
                   3, glaive's cap); None: the whole pedigree component
    max_relatives  cap on a conditioning set, keeping a genotyped parent and the relatives of
                   highest kinship with the latent parents (default 200; None: no cap)
    kappa          default tempering of the message (`KAPPA` = 0.8)
    kinship        'expected' only (the messages use expected kinship in every input)"""
    if form not in FORMS:
        raise ValueError('form must be one of %s' % (FORMS,))
    if kinship != 'expected':
        raise NotImplementedError("the relatives' messages use expected kinship only, not %r"
                                  % (kinship,))
    if max_relatives is not None and int(max_relatives) < 1:
        raise ValueError('max_relatives must be at least 1 or None')
    if degree is not None and int(degree) < 1:
        raise ValueError('degree must be a positive integer or None')
    if isinstance(fam, FamilyEnsemble):
        if form == 'precision':
            raise NotImplementedError("form='precision' on a FamilyEnsemble")
        return _ensemble_plan(fam, couples, degree, max_relatives, kappa)
    if form == 'precision':
        if getattr(fam, 'moments', None) is not None:
            raise NotImplementedError("form='precision' needs a pedigree: a from_structure "
                                      "graph holds moment tables, which have no A^-1")
        degree, max_relatives = None, None
    tg = _couple_targets(fam, couples)
    return _plan_targets(fam, tg, couples, form, degree, max_relatives, kappa)
