r"""The kinship tilt of stage C (TM-4b; design `descent_design.md` 4.3 and 11.6, decisions D-0082,
D-0079): genotyped relatives that stage B does not trace enter the readout through a single-locus
Gaussian message on the couple's genotypes.

**Tiers** (design 11.6).  Tier 1, the window's genotyped people, is traced by the chain and read
out exactly (`_readout`).  Tier 3, every other detected relative of the couple (degree 4 and
beyond from the children, relatives pedImpute knows only by degree, people outside the window),
enters here: the relatives' likelihood of the parents' genotypes, as a factor
$\lambda(G_M,G_F)$ multiplied into the founder-allele graph of every configuration
(`read_configs(..., parent_tilt=...)`).  Revealed alleles are pinned by the graph's edges and do not
move; the alleles stage B leaves unobserved are tilted away from the frequency $f$, which is the
design's "linear prediction replacing the frequency of the parents' unrevealed alleles".  The
factor also reweights configurations, as any evidence does.  (Tier 2, IBD extensions, is parked;
11.5.  Where it is built, tier 3 takes the remaining expected sharing.)

**The message.**  In $\sigma$ units ($\sigma^2=2p(1-p)$), with $P$ the latent sides of the couple
(the mother, the father or both), $T$ the conditioning people the readout already holds (the
couple's genotyped parent, and the traced window members when their kinship with the relatives
is known) and $R$ the tier-3 relatives, all covariances are $2\Phi$ (expected kinship):
$$\lambda(x_P)\ \propto\ \frac{p(x_P\mid x_T,x_R)}{p(x_P\mid x_T)}
   =\frac{N(x_P;\,B_1x_{TR},\,\Sigma_1)}{N(x_P;\,B_0x_T,\,\Sigma_0)}\ \propto\ p(x_R\mid x_P,x_T),$$
the relatives' likelihood given what the readout conditions on.  With $J=\Sigma_1^{-1}-\Sigma_0^{-1}$
(positive semidefinite, clipped for rounding) and $W_\eta=\Sigma_1^{-1}B_1-[\Sigma_0^{-1}B_0,\,0]$,
in genotype units $k=\mu+\sigma x$,
$$\log\lambda(k)=\kappa\Big(\eta^\top k-\tfrac12k^\top\Lambda k\Big),\qquad
  \eta=\frac{W_\eta(g-\mu)+J\mu}{\sigma^2},\quad \Lambda=\frac{J}{\sigma^2}.$$
With $T$ empty, $\Sigma_0=A=2\Phi_{PP}$ and this is `snipar_rel`'s relatives-only message
(`_messages`, hybrid design 2.4) term for term; then, with nothing traced, the readout's posterior
of the couple is snipar_rel's prior $\mathrm{HWE}\otimes\mathrm{HWE}\cdot\lambda$ (the reduction
check).  Conditioning on $T$ keeps information the readout already has (a parent's traced sibling,
who shares grandparents with a parent's tier-3 cousin) from being counted twice.  When the
kinship between tier-3 relatives and traced people is not given (`TiltInput.phi_traced_rel` None),
the relatives are taken as independent of the traced people given the parents, and $T$ holds only
a genotyped parent.  A missing call counts as the mean (`snipar_rel`'s 'fill' convention).

The factor is normalized per SNP so that its mean under Hardy-Weinberg at $f$ on both sides is 1;
the readout's `log_lik` then adds $\log$ of the relatives' predictive ratio.

**Tempering.**  $\kappa$ multiplies the log-factor; it is a parameter (`kinship_tilt(...,
kappa=)`, `KinshipTilt.log_factor(..., kappa=)`), and `KAPPA_TILT` = 1 is the user's
default (D-0165).  `snipar_rel` uses 0.7 (HB-4) because a close relative's Gaussian
message is sharper than the discrete likelihood.  Tier-3 messages are weak, where the Gaussian
likelihood is right to first order and a tempering $\kappa$ shrinks the imputed parent's
covariance with the relatives by about $\kappa$.  Measured (`fam_impute/bench/tm4b_tilt.py`,
1e6 SNP-replicates, first cousins and their children of each parent): the pooled ratio of the
imputed to the true regression on tier-3 relatives is 1.00 to 1.03 at $\kappa=1$ and 0.87 to
0.95 at 0.7 (0.51 to 0.79 without the tilt), with calibration within 1% for both; so 0.7 fails
the check of 11.6 and 1 is the user's default (D-0165).  The tilt is off by default in the
transmission method and in `best` (D-0177); when on, its variance scale is floored at MAF 0.05.

**Rare SNPs: the variance floor.** The message is linear in $x=(k-\mu)/\sigma$, and in genotype
units its coefficients scale as $1/\sigma^2$. At a rare SNP a relative carrying the minor allele
has $x_R\approx1/\sqrt{2f}$, and the factor's log-odds for a heterozygous parent grow like $1/f$
(about +60 at $f=0.001$ for a parent's first cousin, against a true likelihood ratio of about
$\log 60\approx4$): the Gaussian likelihood is right to first order only while $x$ is of order 1, and
beyond it the discrete readout turns a weak relative into certainty. Measured on the tilt test's
pedigree (lone child or two children, first cousins and their children as tier 3, MAF log-uniform;
`fam_impute/bench/tm4b_tilt_rare.py`), the unguarded factor gave a squared error / posterior
variance of 120 to 190 at MAF <= 0.001, 6 to 7 at 0.001-0.01 and 1.12 at 0.01-0.05 (1.04 to 1.08
without the tilt), with R^2 below the untilted readout's in every bin under MAF 0.05. The guard:
the message's variance scale is floored at $2f_0(1-f_0)$, $f_0$ = `TILT_MAF_FLOOR` = 0.05
(`maf_floor`), the mean kept at $2f$, so the factor's coefficients stay bounded as $f\to0$ and SNPs
with MAF >= 0.05 are unchanged. With it the tilt's R^2 is at or above the untilted readout's in
every MAF bin (0.01-0.05: 0.543 vs 0.543 untilted vs 0.493 unguarded, lone child) and its
calibration ratio 0.82-1.07 (1.10 at 0.01-0.05 with two children, vs 1.08 untilted).

**Inputs from pedImpute** (`TiltInput`).  Per couple: the tier-3 relatives and their expected
kinship with each parent, among themselves, and optionally with the traced people.  Expected
kinship is linear in the posterior, so a posterior over each relative's relationship (degree,
type) and side is a mixture: `kinship_from_degrees` (relative of degree $d$ to the child who does
not descend from it: $\phi=2^{-d}$ with the parent on her side, one meiosis closer; zero for a
descendant of the child; design 11.6) and `TiltInput.from_posterior`.  For simulation the
posterior is a point mass at the true pedigree: `TiltInput.from_kinship` with
`FamilyGraph.kinship`; `tier3_relatives` lists a window's tier-3 relatives.
"""
from dataclasses import dataclass, field

import numpy as np

from .._messages import _finish, _robust_solve, hwe

__all__ = ['TiltInput', 'KinshipTilt', 'kinship_tilt', 'kinship_from_degrees', 'tier3_relatives',
           'KAPPA_TILT', 'TILT_MAF_FLOOR']

KAPPA_TILT = 1.0                # tempering of the tilt (module notes)
TILT_MAF_FLOOR = 0.05           # the message's variance scale floor (module notes, rare SNPs)
_VAR_EPS = 1e-12                # sigma^2 at or below this: a monomorphic SNP (no tilt)
_K3 = np.arange(3.0)


# ---- inputs -----------------------------------------------------------------------------------

def kinship_from_degrees(degree_post, p_mother=0.5, p_descendant=0.0):
    r"""Expected kinship (phi with the mother, phi with the father) of one relative from a
    posterior over her degree to the couple's child (design 11.6).

    degree_post   {degree d >= 1: probability} (need not sum to 1: the rest is 'unrelated')
    p_mother      probability that she is on the mother's side (the side prior from the
                  sex-specific maps, or 1/2)
    p_descendant  probability that she descends from the child (kinship zero with the
                  untransmitted alleles: weight zero)

    A relative of degree $d$ to the child who does not descend from it has $d-1$ meioses' worth
    of relationship to the parent on her side: $\phi=2^{-d}$ (half-sib, grandparent and aunt at
    degree 2 all give 1/4), and 0 with the other parent (an unrelated couple)."""
    e = sum(float(p) * 2.0 ** (-int(d)) for d, p in degree_post.items())
    e *= 1.0 - float(p_descendant)
    return np.array([p_mother * e, (1.0 - p_mother) * e])


@dataclass
class TiltInput:
    """One couple's tier-3 relatives and their expected kinships (phi units; 2 phi is the
    covariance in sigma^2 units).

    relatives        (n,) person ids (genotype row ids) of the tier-3 relatives R
    phi_parents      (n, 2) E phi(R_i, mother), E phi(R_i, father)
    phi_rel          (n, n) E Phi among R (diagonal (1 + F) / 2)
    phi_couple       (2, 2) Phi of (mother, father) (default unrelated, outbred)
    given            (2,) person id of a genotyped parent or None per side [mother, father]:
                     she is conditioned on, not tilted
    traced           (t,) person ids of traced genotyped people conditioned on (besides a given
                     parent), with phi_traced (t, t), phi_traced_parents (t, 2) and
                     phi_traced_rel (t, n); None: the relatives are independent of them given
                     the parents
    phi_given_rel    (2, n) E phi(given parent, R_i) per side (rows of absent sides unused);
                     None: zero (a relative on one side is unrelated to the other parent)
    meta             free-form record of where the moments came from (kept, never read)"""
    relatives: list
    phi_parents: np.ndarray
    phi_rel: np.ndarray
    phi_couple: np.ndarray = None
    given: tuple = (None, None)
    traced: list = None
    phi_traced: np.ndarray = None
    phi_traced_parents: np.ndarray = None
    phi_traced_rel: np.ndarray = None
    phi_given_rel: np.ndarray = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.relatives = [str(x) for x in self.relatives]
        n = len(self.relatives)
        self.phi_parents = np.asarray(self.phi_parents, float).reshape(n, 2)
        self.phi_rel = np.asarray(self.phi_rel, float).reshape(n, n)
        if self.phi_couple is None:
            self.phi_couple = 0.5 * np.eye(2)
        self.phi_couple = np.asarray(self.phi_couple, float).reshape(2, 2)
        self.given = tuple(None if x is None else str(x) for x in self.given)
        if self.traced is not None:
            self.traced = [str(x) for x in self.traced]

    @classmethod
    def from_kinship(cls, kin, mother, father, relatives, *, given=(None, None), traced=None,
                     ids=None):
        """The moments from a kinship function: the point-mass posterior at a known pedigree.

        kin        callable (a (k,), b (k,)) -> phi (k,) on node indices (FamilyGraph.kinship)
        mother, father, relatives, traced   node indices (traced None: not conditioned on)
        given      (bool, bool): which parent is genotyped (conditioned on)
        ids        callable node -> person id (default str(node))"""
        ids = ids or (lambda v: str(int(v)))
        R = np.asarray(relatives, np.int64).reshape(-1)
        P = np.array([mother, father], np.int64)

        def mat(a, b):
            a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
            if not a.size or not b.size:
                return np.zeros((a.size, b.size))
            aa, bb = np.repeat(a, b.size), np.tile(b, a.size)
            return np.asarray(kin(aa, bb), float).reshape(a.size, b.size)
        tr = None if traced is None else np.asarray(traced, np.int64).reshape(-1)
        out = cls(relatives=[ids(v) for v in R], phi_parents=mat(R, P), phi_rel=mat(R, R),
                  phi_couple=mat(P, P),
                  given=tuple(ids(P[s]) if given[s] else None for s in (0, 1)),
                  traced=None if tr is None else [ids(v) for v in tr],
                  phi_traced=None if tr is None else mat(tr, tr),
                  phi_traced_parents=None if tr is None else mat(tr, P),
                  phi_traced_rel=None if tr is None else mat(tr, R),
                  phi_given_rel=mat(P, R), meta={'source': 'kinship'})
        return out

    @classmethod
    def from_posterior(cls, relatives, posteriors, phi_rel=None, *, given=(None, None),
                       phi_couple=None, traced=None, phi_traced=None, phi_traced_parents=None,
                       phi_traced_rel=None, phi_given_rel=None):
        """The moments from per-relative posteriors over relationship and side (pedImpute's).

        posteriors  per relative either (phi_mother, phi_father) already averaged, or a list of
                    (probability, phi_mother, phi_father) mixture components (a component per
                    relationship-and-side hypothesis), or a dict for `kinship_from_degrees`
                    (keys 'degrees', 'p_mother', 'p_descendant')
        phi_rel     (n, n) expected kinship among the relatives (pedImpute's pair posteriors);
                    None: unrelated to each other (diagonal 1/2)
        traced, phi_traced, phi_traced_parents, phi_traced_rel, phi_given_rel   as the
                    fields (pedImpute's pair posteriors between tier-3 and traced people);
                    without phi_traced_rel the relatives are taken as independent of the
                    traced people given the parents."""
        n = len(relatives)
        pp = np.zeros((n, 2))
        for i, post in enumerate(posteriors):
            if isinstance(post, dict):
                pp[i] = kinship_from_degrees(post['degrees'], post.get('p_mother', 0.5),
                                             post.get('p_descendant', 0.0))
            elif np.ndim(post) == 1:
                pp[i] = np.asarray(post, float)
            else:
                c = np.asarray(post, float).reshape(-1, 3)
                pp[i] = (c[:, :1] * c[:, 1:]).sum(0)
        if phi_rel is None:
            phi_rel = 0.5 * np.eye(n)
        return cls(relatives=relatives, phi_parents=pp, phi_rel=phi_rel, phi_couple=phi_couple,
                   given=given, traced=traced, phi_traced=phi_traced,
                   phi_traced_parents=phi_traced_parents, phi_traced_rel=phi_traced_rel,
                   phi_given_rel=phi_given_rel, meta={'source': 'posterior'})


def tier3_relatives(fam, couple, window_nodes, degree=None, max_relatives=None):
    """Tier-3 relatives of couple `couple` (index into `fam.couples()`) on a pedigree: genotyped
    nodes related to a parent (within `degree` of a parent, or the whole component when None)
    that are not in the window (`couple_window(...)['nodes']`), not the couple, and not
    descendants of the couple's children (their kinship with the untransmitted alleles is
    zero; design 11.6).  max_relatives: keep at most this many, those with the highest
    kinship to the couple (ties by node).  Returns sorted node indices."""
    cp = fam.couples()
    M, F = int(cp.mother[couple]), int(cp.father[couple])
    gen = np.asarray(fam.genotyped, bool)
    if degree is None:
        comp = fam.components()
        cand = comp.nodes_of(int(comp.label[M]))
        if comp.label[F] != comp.label[M]:
            cand = np.union1d(cand, comp.nodes_of(int(comp.label[F])))
    else:
        rel = fam.relatives(np.array([M, F]), int(degree), min_degree=1, genotyped_only=True)
        cand = np.unique(rel.nodes)
    cand = np.asarray(cand, np.int64)
    cand = cand[gen[cand]]
    cand = np.setdiff1d(cand, np.asarray(window_nodes, np.int64))
    cand = np.setdiff1d(cand, [M, F])
    if not cand.size:
        return cand
    phim = fam.kinship(np.full(cand.size, M), cand)
    phif = fam.kinship(np.full(cand.size, F), cand)
    keep = (phim + phif) > 0
    kids = cp.children_of(couple)
    for c in np.asarray(kids, np.int64).tolist():
        # l descends from c iff 2 phi(l, c) - phi(l, M) - phi(l, F) > 0
        dev = 2.0 * fam.kinship(np.full(cand.size, c), cand) - phim - phif
        keep &= ~(dev > 1e-9)
    cand, sc = cand[keep], (phim + phif)[keep]
    if max_relatives is not None and cand.size > int(max_relatives):
        cand = cand[np.lexsort((cand, -sc))[:int(max_relatives)]]
    return np.sort(cand)


# ---- the message ------------------------------------------------------------------------------

@dataclass
class KinshipTilt:
    r"""The tier-3 message of one couple (module notes).  Every estimated quantity is kept.

    sides      (k,) latent sides tilted (0 mother, 1 father)
    cond       (q,) person ids the message reads, in the order of W's columns: the conditioning
               people T (a given parent, traced people), then the relatives R
    n_traced   number of leading entries of `cond` that are T
    W          (k, q) $W_\eta$ (unitless)
    B1, sigma1 posterior weights (k, q) and covariance (k, k) of P given T and R
    B0, sigma0 the same given T alone ((k, |T|), (k, k); sigma0 = A when T is empty)
    J          (k, k) likelihood precision $\Sigma_1^{-1}-\Sigma_0^{-1}$
    r2         (k,) $1-\Sigma_{1,pp}/A_{pp}$, the share of each side's variance explained by T
               and R together; r2_rel (k,) the gain over T alone, $1-\Sigma_{1,pp}/\Sigma_{0,pp}$
    kappa      the tempering
    maf_floor  the variance scale's floor (module notes, rare SNPs; 0: none)
    diagnostics dict"""
    sides: np.ndarray
    cond: list
    n_traced: int
    W: np.ndarray
    B1: np.ndarray
    sigma1: np.ndarray
    B0: np.ndarray
    sigma0: np.ndarray
    J: np.ndarray
    r2: np.ndarray
    r2_rel: np.ndarray
    kappa: float = KAPPA_TILT
    maf_floor: float = TILT_MAF_FLOOR
    diagnostics: dict = field(default_factory=dict)

    @property
    def empty(self):
        return self.sides.size == 0 or not np.any(self.W) and not np.any(self.J)

    def message(self, g, f, kappa=None):
        r"""(eta (m, 2), lam (m, 2, 2)) in genotype units over (G_M, G_F), tempered, on the
        floored variance scale (`maf_floor`); zero on sides not tilted and at monomorphic SNPs.  g: (len(cond), m) calls of `cond` (NaN
        missing: the mean); f (m,) allele frequencies."""
        kappa = self.kappa if kappa is None else float(kappa)
        f = np.asarray(f, float).reshape(-1)
        m = f.size
        mu = 2.0 * f
        s2 = 2.0 * f * (1.0 - f)
        ok = s2 > _VAR_EPS
        f0 = min(max(float(self.maf_floor), 0.0), 0.5)
        s2f = np.maximum(s2, 2.0 * f0 * (1.0 - f0))           # the floor (module notes)
        inv = np.where(ok, kappa / np.where(ok, s2f, 1.0), 0.0)
        eta = np.zeros((m, 2))
        lam = np.zeros((m, 2, 2))
        k = self.sides.size
        if not k:
            return eta, lam
        if len(self.cond):
            g = np.asarray(g, float).reshape(len(self.cond), m)
            x = np.where(np.isfinite(g), g - mu[None, :], 0.0)
            e = (self.W @ x).T                                           # (m, k)
        else:
            e = np.zeros((m, k))
        e = e + mu[:, None] * self.J.sum(axis=1)[None, :]
        eta[:, self.sides] = e * inv[:, None]
        lam[np.ix_(np.arange(m), self.sides, self.sides)] = self.J[None] * inv[:, None, None]
        return eta, lam

    def log_factor(self, g, f, kappa=None):
        r"""(m, 3, 3) log-factor over (G_M, G_F), normalized per SNP to mean 1 under
        Hardy-Weinberg at f on both sides: what `read_configs(..., parent_tilt=)` takes."""
        f = np.asarray(f, float).reshape(-1)
        eta, lam = self.message(g, f, kappa)
        a = _K3[None, :, None]
        b = _K3[None, None, :]
        lf = (eta[:, 0, None, None] * a + eta[:, 1, None, None] * b
              - 0.5 * (lam[:, 0, 0, None, None] * a * a + 2.0 * lam[:, 0, 1, None, None] * a * b
                       + lam[:, 1, 1, None, None] * b * b))
        h = hwe(f)
        base = h[:, :, None] * h[:, None, :]
        mx = lf.reshape(f.size, -1).max(1)
        with np.errstate(divide='ignore'):
            norm = np.log((base * np.exp(lf - mx[:, None, None])).sum(axis=(1, 2))) + mx
        return lf - norm[:, None, None]

    def prior(self, g, f, kappa=None):
        """(m, 3, 3) the couple's law HWE x HWE x lambda: the readout's posterior when nothing
        is traced (snipar_rel's prior)."""
        h = hwe(np.asarray(f, float).reshape(-1))
        return h[:, :, None] * h[:, None, :] * np.exp(self.log_factor(g, f, kappa))


def _cov_input(inp):
    """(sides, cond ids, n_traced, Omega over [P, T, R] in sigma^2 units)."""
    sides = np.array([s for s in (0, 1) if inp.given[s] is None], np.int64)
    gsides = [s for s in (0, 1) if inp.given[s] is not None]
    n = len(inp.relatives)
    use_tr = inp.traced is not None and inp.phi_traced_rel is not None
    tr = list(inp.traced) if use_tr else []
    # T = given parents, then traced people (a traced person who is a given parent once)
    T_ids = [inp.given[s] for s in gsides] + [t for t in tr if t not in inp.given]
    tpos = [tr.index(t) for t in tr if t not in inp.given]
    k, nt = sides.size, len(T_ids)
    N = k + nt + n
    Phi = np.zeros((N, N))
    P_all = [int(s) for s in sides]
    # parent-parent
    Phi[:k, :k] = inp.phi_couple[np.ix_(P_all, P_all)]
    # parent sides and given parents
    gi = list(range(k, k + len(gsides)))
    ti = list(range(k + len(gsides), k + nt))
    ri = list(range(k + nt, N))
    for a, s in enumerate(gsides):
        Phi[:k, gi[a]] = Phi[gi[a], :k] = inp.phi_couple[P_all, s]
        for b, s2 in enumerate(gsides):
            Phi[gi[a], gi[b]] = inp.phi_couple[s, s2]
        if n:
            row = (np.zeros(n) if inp.phi_given_rel is None
                   else np.asarray(inp.phi_given_rel, float)[s])
            Phi[gi[a], ri] = Phi[ri, gi[a]] = row
        if tpos:
            ptp = np.asarray(inp.phi_traced_parents, float)
            Phi[gi[a], ti] = Phi[ti, gi[a]] = ptp[tpos, s]
    if n:
        Phi[np.ix_(ri, range(k))] = inp.phi_parents[:, P_all]
        Phi[np.ix_(range(k), ri)] = inp.phi_parents[:, P_all].T
        Phi[np.ix_(ri, ri)] = inp.phi_rel
    if tpos:
        ptp = np.asarray(inp.phi_traced_parents, float)
        Phi[np.ix_(ti, range(k))] = ptp[tpos][:, P_all]
        Phi[np.ix_(range(k), ti)] = ptp[tpos][:, P_all].T
        Phi[np.ix_(ti, ti)] = np.asarray(inp.phi_traced, float)[np.ix_(tpos, tpos)]
        if n:
            ptr = np.asarray(inp.phi_traced_rel, float)[tpos]
            Phi[np.ix_(ti, ri)] = ptr
            Phi[np.ix_(ri, ti)] = ptr.T
    return sides, T_ids + list(inp.relatives), nt, 2.0 * Phi


def _posterior(Om, k, cols):
    """(B (k, |cols|), Sigma (k, k), repaired) of the first k variables given `cols`."""
    A = Om[:k, :k]
    if not len(cols):
        return np.zeros((k, 0)), A.copy(), False
    C = Om[np.ix_(range(k), cols)]
    K = Om[np.ix_(cols, cols)]
    rep = False
    try:
        B = np.linalg.solve(K, C.T).T
        if not np.isfinite(B).all():
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        B, rep = _robust_solve(K, C)
    return B, A - B @ C.T, rep


def kinship_tilt(inp, kappa=KAPPA_TILT, maf_floor=TILT_MAF_FLOOR):
    """The `KinshipTilt` of one couple's `TiltInput` (module notes)."""
    sides, cond, nt, Om = _cov_input(inp)
    k = sides.size
    q = len(cond)
    diag = {'n_relatives': len(inp.relatives), 'n_conditioned': nt,
            'traced_kinship': inp.traced is not None and inp.phi_traced_rel is not None,
            'source': inp.meta.get('source')}
    if not k:
        z = np.zeros((0, q))
        return KinshipTilt(sides, cond, nt, z, z, np.zeros((0, 0)), np.zeros((0, nt)),
                           np.zeros((0, 0)), np.zeros((0, 0)), np.zeros(0), np.zeros(0),
                           float(kappa), float(maf_floor), diag)
    B1, S1, rep1 = _posterior(Om, k, list(range(k, k + q)))
    B0, S0, rep0 = _posterior(Om, k, list(range(k, k + nt)))
    S0c, G0, _, c0, _ = _finish(Om[:k, :k], S0)          # G0 = Sigma_0^{-1}
    S1c, G1, J, c1, cJ = _finish(S0c, S1)                 # J = clip(Sigma_1^{-1} - Sigma_0^{-1})
    W = G1 @ B1
    if nt:
        W[:, :nt] -= G0 @ B0
    A = np.diag(Om[:k, :k])
    r2 = 1.0 - np.diag(S1c) / A
    r2_rel = 1.0 - np.diag(S1c) / np.diag(S0c)
    diag.update(solve_repairs=int(rep0) + int(rep1),
                sigma_clipped=int(np.any(c0)) + int(np.any(c1)), j_clipped=int(np.any(cJ)))
    return KinshipTilt(sides, cond, nt, W, B1, S1c, B0, S0c, J, r2, r2_rel, float(kappa),
                       float(maf_floor), diag)
