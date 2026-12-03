r"""Distant relatives as a modeled class (decision D-0063): the realized sharing of relatives
beyond the last degree class, and the 'DS' density of KING kinship input.

Everyone is related at some degree; above a conventional degree $D$ pedImpute calls a pair
unrelated ('UN').  Between the last degree class $d_{\max}$ and $D$ lies the **distant** class
'DS': a relative of degree $d_{\max} + 1$ to $D$, whose degree is not distinguished.  Realized
sharing at a degree spreads around its expectation (Mendelian sampling and linkage), so a
distant pair can share as much as a closer degree typically does, and a tool that lists pairs
above a threshold lists some of them.  The class expects that a priori instead of ruling such
pairs out.

Realized sharing (Hill and Weir 2011).  For a pair of type $(u, v, a)$ with no IBD2 (every type
beyond degree 2 except double first cousins), let $X(t) \in \{0, 1\}$ be IBD1 at map position
$t$.  Under Haldane's map each meiosis on the path is a two-state inheritance indicator
$b_i(t) = \pm 1$ that switches at rate 1 per Morgan, independently, so
$\mathrm{E}[b_i(0) b_i(t)] = e^{-2t} = 1 - 2c$ ($c$ the recombination fraction).  $X$ is a
function of the indicators; with its Walsh-Fourier expansion $X = \sum_S \hat X(S) \prod_{i
\in S} b_i$, the two-locus covariance is
$$\mathrm{Cov}(X(0), X(t)) = \sum_{j \ge 1} c_j\, e^{-2jt}, \qquad c_j = \sum_{|S| = j}
\hat X(S)^2,$$
which is Hill and Weir's two-locus identity term written in powers of $(1 - 2c)$ (their
eqs. 2 and 4: for half relatives through $g$ meioses it gives their
$4\phi_g - 2\phi_{g-1} + \tfrac12\phi_{g-2}$, and for lineal relatives $\phi_{g-1}$).
Averaged over a chromosome of length $\ell$ Morgans (their eqs. 3 and 4b),
$$V(\ell) = \frac{2}{\ell^2}\sum_j c_j\, \frac{2j\ell - 1 + e^{-2j\ell}}{4j^2},$$
and over chromosomes of lengths $\ell_k$ with $L = \sum_k \ell_k$ (their eq. 5),
$\mathrm{Var}(\bar X) = \sum_k \ell_k^2 V(\ell_k) / L^2$; the mean is $k_1$.  `ibd_moments`
computes this exactly for any $(u, v, a)$, by a Walsh-Hadamard transform over the $2^M$
inheritance vectors ($M = u + v$ meioses for half and lineal types, $u + v + 2$ for full
ones).  It reproduces the realized spreads of the likelihood library's simulations (half
siblings 0.0545 against 0.0541 simulated, first cousins 0.0429 against 0.0427, great-grandparent
0.0569 against 0.0572).

Shape.  The mean and variance fix a distribution only up to its shape, and the listed distant
pairs are in its upper tail.  The total shared length $G\bar X$ ($G$ the map length in cM) is
modeled as a compound sum (ERSA, Huff et al. 2011, Genome Res. 21:768): the number of shared
segments $N$ has ERSA's mean $\lambda = a(rm + c)2^{1-m}$ ($r = G/100$, $c$ chromosomes,
$m$ meioses; `library.ersa_count` at threshold 0), the segments have mean length
$\mu = k_1 G / \lambda$ so the mean is exact, and the dispersion matches Hill and Weir's
variance: with $R = \mathrm{Var}(G\bar X) / (\lambda \mu^2)$, exponential segment lengths and
a negative binomial count with $\mathrm{Var}(N) = \lambda(1 + \varphi)$, $\varphi = R - 2$
(for $R < 2$, a Poisson count and gamma lengths of shape $1/(R - 1)$).  $R$ is 2.07 to 2.3 for
degrees 5 to 8, so $\varphi$ is 0.07 to 0.3, the overdispersion the library fits to
simulated segment counts.  Against Monte Carlo of the inheritance process on the 22 human-like
chromosomes, the tail probabilities $P(\bar X > 1.5 k_1)$, $P(\bar X > 2 k_1)$ and
$P(\bar X > 3 k_1)$ agree within sampling error for second cousins through degree 8.

A degree $d$ mixes its collateral member types ($u, v \ge 1$; `priors.degree_members`; lineal
types of degree 5 and beyond are rare and left out, as in the segment profiles' background)
with weights $N_m$, the expected numbers of such relatives (`priors.n_relatives`).

KING kinship ('king_kin').  Given the realized IBD1 proportion $x$, KING's kinship and IBS0 are
normal about $(x/4 + \delta(1 - x),\ \beta(1 - x))$ with the estimation noise of unrelated
pairs (the library's 'UN' covariance, scaled by `noise_scale`, with its SD floors); the
nuisance parameters $\delta$, $\beta$ are the library's.  The density of degree $d$ is
$f_d(t) = \int p_d(x)\, \varphi_2(t; m(x), \Sigma)\,dx$, by quadrature over cells of $x$
(the compound distribution's mass per cell, and its atom at $x = 0$).

Listing.  KING lists only pairs above a kinship threshold (`--degree`: kinship above
$2^{-(d + 3/2)}$).  A listed distant pair is thus from the upper tail, and each degree's
density is conditioned on being listed, $f_d(t) / \pi_d$ with $\pi_d = P(\text{kinship} >
\text{threshold} \mid d)$ under the same model.  The class density is
$$f_{DS}(t) = \sum_{d = d_{\max} + 1}^{D} v_d\, f_d(t) / \pi_d,$$
with $v_d$ the share of degree $d$ among listed distant pairs.  Its prior is
$v^0_d \propto N_d\, \pi_d$ (how many relatives of each degree there are, times the chance
that one is listed: the number grows fast with degree and the chance falls faster), and the
EM learns $v$ with a Dirichlet pseudo-count `pseudo` toward $v^0$ (`KinshipDistant.fit`).  The
listing probability of the class as a whole is absorbed into its learned rate, as for the
background of segment profiles (`pairs.Background`).

Public names: KinshipDistant, ibd_moments, sharing_shape, chrom_lengths, degree_weights,
realized_cells, listing_threshold, HUMAN_CM.
"""
import itertools
import math
import re
from dataclasses import dataclass, replace

import numpy as np
from scipy import special, stats

from . import library as Lb
from . import priors as P
from . import types as T

__all__ = ['KinshipDistant', 'ibd_moments', 'sharing_shape', 'chrom_lengths',
           'degree_weights', 'realized_cells', 'listing_threshold', 'HUMAN_CM']

# sex-averaged lengths (cM) of the 22 autosomes of popstatgensim's `GenomeMap.human_like`
# (rescaled there and here to the map total), on which the libraries were simulated
HUMAN_CM = (286.28, 268.84, 223.36, 214.54, 204.09, 192.03, 187.16, 168.00, 166.36, 181.14,
            158.22, 174.68, 125.71, 120.20, 141.35, 134.04, 128.49, 117.71, 107.73, 108.22,
            62.79, 74.11)


def chrom_lengths(genome_cm, n_chrom=22):
    """Chromosome lengths (cM) for a map of total `genome_cm`: the human-like autosomes
    (`HUMAN_CM`) rescaled to the total for 22 chromosomes, else equal lengths."""
    if int(n_chrom) == len(HUMAN_CM):
        c = np.array(HUMAN_CM, dtype=float)
        return c * (float(genome_cm) / c.sum())
    return np.full(int(n_chrom), float(genome_cm) / int(n_chrom))


# ---- realized sharing (Hill and Weir 2011) --------------------------------------------------

def _ibd_indicator(u, v, a):
    """(M, f): the number of meioses whose inheritance indicators matter, and f(B) the IBD
    count of the pair for each row of a (k, M) 0/1 array of indicators.  Half relatives
    (a = 1): the two top meioses must pass on the same haplotype of the common ancestor and
    every lower meiosis the ancestor's material.  Lineal (v = 0): the u - 1 lower meioses.
    Full relatives (a = 2): the four meioses of the couple to the two children $c_1, c_2$,
    then on each side below a child a selector (the couple member whose material is passed)
    and keep-indicators; a side with u = 1 is the child itself and carries both."""
    if a == 1 and v == 0:
        M = u - 1
        return M, (lambda B: np.prod(B, axis=1) if M else np.ones(B.shape[0]))
    if a == 1:
        M = u + v
        return M, (lambda B: (B[:, 0] == B[:, 1]) * np.prod(B[:, 2:], axis=1))
    if a != 2 or (u, v) == (1, 1) or min(u, v) < 1:
        raise ValueError('no realized-sharing model for (u, v, a) = (%d, %d, %d)' % (u, v, a))
    M = 4 + (u - 1) + (v - 1)

    def f(B):
        a1, b1, a2, b2 = B[:, 0], B[:, 1], B[:, 2], B[:, 3]
        k = 4
        sides = []
        for n in (u, v):
            if n == 1:
                sides.append(None)
                continue
            s = B[:, k]
            keep = np.prod(B[:, k + 1:k + n - 1], axis=1) if n > 2 else np.ones(B.shape[0])
            k += n - 1
            sides.append((s, keep))
        s1, s2 = sides
        match = lambda s: np.where(s == 0, a1 == a2, b1 == b2)      # noqa: E731
        if s1 is None:
            return s2[1] * match(s2[0])
        if s2 is None:
            return s1[1] * match(s1[0])
        return s1[1] * s2[1] * (s1[0] == s2[0]) * match(s1[0])
    return M, f


_COEF = {}


def _walsh(u, v, a):
    """(mean, c) with c[j] the summed squared Walsh-Fourier coefficients of order j."""
    key = (u, v, a)
    if key not in _COEF:
        M, f = _ibd_indicator(u, v, a)
        B = np.array(list(itertools.product((0, 1), repeat=M)), dtype=np.int64) if M else \
            np.zeros((1, 0), dtype=np.int64)
        h = f(B).astype(float)
        n = 1
        while n < h.size:                                   # fast Walsh-Hadamard transform
            h = h.reshape(-1, 2, n)
            h = np.stack([h[:, 0] + h[:, 1], h[:, 0] - h[:, 1]], axis=1).reshape(-1)
            n *= 2
        h /= h.size
        order = np.array([bin(i).count('1') for i in range(h.size)])
        _COEF[key] = (float(h[0]), np.bincount(order, weights=h * h, minlength=M + 1))
    return _COEF[key]


def ibd_moments(code, chrom_cm):
    """(mean, variance) of the realized IBD1 proportion of a type with no IBD2, over
    chromosomes of lengths `chrom_cm` (cM), under Haldane's map: Hill and Weir (2011), eqs.
    3 to 5 (see the module notes).  The mean is $k_1 = 2^{1-d}$ ($d$ the degree)."""
    u, v, a = T.parse_code(Lb.canonical(code))
    p, c = _walsh(u, v, a)
    ell = np.asarray(chrom_cm, dtype=float) / 100.0
    tot = 0.0
    for j in range(1, c.size):
        if c[j] > 0:
            al = 2.0 * j
            tot += c[j] * (2.0 * (al * ell - 1.0 + np.exp(-al * ell)) / al ** 2).sum()
    return p, float(tot / ell.sum() ** 2)


def sharing_shape(code, chrom_cm):
    """The compound model of a type's total shared length (module notes): a dict with
    'lam' (mean count, ERSA's at threshold 0), 'phi' (count overdispersion,
    $\\mathrm{Var}(N) = \\lambda(1 + \\varphi)$), 'shape' and 'scale_cm' of the gamma segment
    length, 'mean' $k_1$ and 'var' the Hill and Weir variance of the proportion, and 'ratio'
    $R$."""
    chrom_cm = np.asarray(chrom_cm, dtype=float)
    g = float(chrom_cm.sum())
    mean, var = ibd_moments(code, chrom_cm)
    lam = float(Lb.ersa_count(code, g, chrom_cm.size, 0.0))
    mu = mean * g / lam
    ratio = var * g * g / (lam * mu * mu)
    if ratio >= 2.0:
        phi, shape = ratio - 2.0, 1.0
    else:
        phi, shape = 0.0, 1.0 / max(ratio - 1.0, 1e-3)
    return {'lam': lam, 'phi': phi, 'shape': shape, 'scale_cm': mu / shape, 'mean': mean,
            'var': var, 'ratio': ratio}


def degree_weights(d, family=None):
    """[(member code, weight)] of degree d's collateral member types, weights $N_m / N_d$
    (`priors.n_relatives`), and $N_d$ itself."""
    fm = P.FamilyModel.default() if family is None else family
    mem = [c for c in P.degree_members(d) if min(T.parse_code(c)[:2]) >= 1]
    n = np.array([P.n_relatives(c, fm) for c in mem])
    return list(zip(mem, (n / n.sum()).tolist())), float(n.sum())


def _count_pmf(lam, phi, n):
    if phi < 1e-9:
        return stats.poisson.pmf(n, lam)
    r = lam / phi
    return stats.nbinom.pmf(n, r, r / (r + lam))


def realized_cells(d, chrom_cm, edges, family=None):
    """(p0, mass): the probability that a degree-d relative shares nothing ($N = 0$), and the
    probability of its realized IBD1 proportion in each cell [edges[i], edges[i + 1]), for the
    compound model of each member type mixed with weights $N_m$."""
    chrom_cm = np.asarray(chrom_cm, dtype=float)
    g = float(chrom_cm.sum())
    edges = np.asarray(edges, dtype=float)
    p0, mass = 0.0, np.zeros(edges.size - 1)
    seen = {}
    for m, w in degree_weights(d, family)[0]:
        sh = sharing_shape(m, chrom_cm)
        key = (round(sh['lam'], 9), round(sh['phi'], 9), round(sh['shape'], 9))
        if key in seen:                       # members with the same model (same m and a)
            q0, qm = seen[key]
        else:
            lam, phi = sh['lam'], sh['phi']
            hi = int(lam + 12.0 * math.sqrt(lam * (1.0 + phi)) + 30)
            ns = np.arange(0, hi + 1)
            pn = _count_pmf(lam, phi, ns)
            cdf = stats.gamma.cdf(edges[None, :] * g, sh['shape'] * ns[1:, None],
                                  scale=sh['scale_cm'])
            qm = (pn[1:, None] * np.diff(cdf, axis=1)).sum(axis=0)
            q0 = float(pn[0])
            seen[key] = (q0, qm)
        p0 += w * q0
        mass += w * qm
    return p0, mass


def listing_threshold(rule):
    """The kinship above which a KING table lists pairs, from an inclusion rule
    ('degree<=d': $2^{-(d + 3/2)}$, KING's --degree; 'kinship>=x' or 'kinship>x'), else None
    (every pair listed)."""
    rule = (rule or '').replace(' ', '')
    m = re.match(r'^degree<=(\d+)$', rule)
    if m:
        return 2.0 ** -(int(m.group(1)) + 1.5)
    m = re.match(r'^kinship>=?([-+0-9.eE]+)$', rule)
    if m:
        return float(m.group(1))
    return None


# ---- the distant class of KING kinship input --------------------------------------------------

@dataclass
class KinshipDistant:
    """The 'DS' density of `king_kin` input (module notes).

    degrees     the degrees of the class, d_max + 1 ... D
    weights     $v_d$, shares of each degree among listed distant pairs (learned)
    prior       $v^0_d \\propto N_d \\pi_d$ at the default nuisance values
    n_rel       $N_d$, expected numbers of relatives of each degree (`degree_weights`)
    threshold   listing threshold on KING's kinship (None: every pair listed)
    x           (G,) midpoints of the cells of the realized IBD1 proportion
    p0, mass    (D,) atoms at 0 and (D, G) cell masses of each degree's realized sharing
    cov_un      the library's 'UN' covariance under the default nuisance (for reference)
    pseudo      Dirichlet pseudo-count of the weights toward the prior (pairs)
    """
    degrees: tuple
    weights: tuple
    prior: tuple
    n_rel: tuple
    threshold: object
    x: np.ndarray
    p0: np.ndarray
    mass: np.ndarray
    pseudo: float = 10.0

    @classmethod
    def initial(cls, lib, d_max, d_distant, rule='', family=None, n_cells=800, pseudo=10.0):
        """The class for degrees d_max + 1 to d_distant on the library's map, its prior
        weights at the library's default nuisance values, and the weights started there."""
        chrom = chrom_lengths(lib.genome_cm, lib.n_chrom)
        degrees = tuple(range(int(d_max) + 1, int(d_distant) + 1))
        if not degrees:
            raise ValueError('the distant class needs d_distant > d_max')
        top = 0.0
        for d in degrees:
            for m, _ in degree_weights(d, family)[0]:
                mean, var = ibd_moments(m, chrom)
                top = max(top, mean + 15.0 * math.sqrt(var))
        edges = np.linspace(0.0, min(top, 1.0), int(n_cells) + 1)
        p0, mass, n_rel = [], [], []
        for d in degrees:
            a, b = realized_cells(d, chrom, edges, family)
            p0.append(a)
            mass.append(b)
            n_rel.append(degree_weights(d, family)[1])
        out = cls(degrees=degrees, weights=(), prior=(), n_rel=tuple(n_rel),
                  threshold=listing_threshold(rule), x=0.5 * (edges[1:] + edges[:-1]),
                  p0=np.array(p0), mass=np.array(mass), pseudo=float(pseudo))
        pi = out.p_listed(lib._nuis(None), lib)
        v0 = np.array(n_rel) * pi
        v0 = tuple((v0 / v0.sum()).tolist())
        return replace(out, prior=v0, weights=v0)

    def to_dict(self):
        return {'kind': 'king_kin', 'degrees': list(self.degrees),
                'weights': [float(w) for w in self.weights],
                'prior': [float(w) for w in self.prior], 'threshold': self.threshold,
                'pseudo': self.pseudo}

    # -- the observation model -------------------------------------------------------------

    @staticmethod
    def _noise(lib, nu):
        """(stats, (2, 2) covariance) of KING's estimation noise: the library's 'UN' density
        (no realized spread) under the nuisance values nu, with its SD floors."""
        st, cov = lib.cov(T.UNRELATED, nu)
        return list(st), np.asarray(cov, dtype=float)

    def _means(self, nu):
        """(kinship, ibs0) means at x = 0 and at the cell midpoints."""
        x = np.r_[0.0, self.x]
        return (x / 4.0 + nu['kinship_bias'] * (1.0 - x), nu['ibs0_scale'] * (1.0 - x))

    def p_listed(self, nu, lib):
        """(D,) $\\pi_d$: the probability that a degree-d pair's kinship estimate is above the
        listing threshold (1 without one)."""
        if self.threshold is None:
            return np.ones(len(self.degrees))
        st, cov = self._noise(lib, nu)
        sk = math.sqrt(cov[st.index('kinship'), st.index('kinship')])
        mk, _ = self._means(nu)
        tail = stats.norm.sf(self.threshold, mk, sk)
        return np.maximum(self.p0 * tail[0] + self.mass @ tail[1:], 1e-300)

    def component_loglik(self, stats_, nu, lib, chunk=20000, band=9.0):
        """(D, n) $\\log f_d(t) - \\log \\pi_d$ per degree, statistics marginalized where
        absent (a row with neither gives $\\log 1$).

        A pair with a kinship estimate gets the sum over the cells whose mean kinship lies
        within `band` noise SDs of its estimate (and the atom at 0 when it does): the rest
        carry less than $e^{-band^2/2}$ of the kernel.  Pairs with ibs0 alone use every
        cell."""
        kin = np.asarray(stats_.get('kinship'), dtype=float).reshape(-1)
        n = kin.size
        i0 = stats_.get('ibs0')
        ibs = np.full(n, np.nan) if i0 is None else np.asarray(i0, dtype=float).reshape(-1)
        st, cov = self._noise(lib, nu)
        qk, qi = st.index('kinship'), st.index('ibs0')
        vk, vi, ck = cov[qk, qk], cov[qi, qi], cov[qk, qi]
        bi = ck / vk                                  # regression of ibs0 on kinship
        vic = max(vi - bi * ck, 1e-300)
        mk, mi = self._means(nu)
        W = np.column_stack([self.p0, self.mass])     # (D, G + 1); column 0 the atom at 0
        G = self.x.size
        out = np.zeros((len(self.degrees), n))
        hk, hi_ = np.isfinite(kin), np.isfinite(ibs)
        # kinship rows: a band of cells around the estimate (the means are linear in x)
        slope = (mk[2] - mk[1]) / (self.x[1] - self.x[0])
        h = self.x[1] - self.x[0]
        half = band * math.sqrt(vk)
        width = int(math.ceil(2.0 * half / (slope * h))) + 3
        ks_rows = np.flatnonzero(hk)
        off = np.arange(width)
        lk0 = -0.5 * math.log(2 * math.pi * vk)
        li0 = -0.5 * math.log(2 * math.pi * vic)
        for s in range(0, ks_rows.size, chunk):
            rr = ks_rows[s:s + chunk]
            k, i = kin[rr], ibs[rr]
            lo = np.floor((k - half - mk[1]) / (slope * h)).astype(np.int64) - 1
            idx = lo[:, None] + off[None, :]          # cell numbers 0 .. G - 1
            ok = (idx >= 0) & (idx < G)
            col = np.clip(idx, 0, G - 1) + 1          # columns of mk, mi and W
            dk = k[:, None] - mk[col]
            lp = -0.5 * dk * dk / vk + lk0
            b = np.isfinite(i)
            if b.any():
                di = i[b, None] - mi[col[b]] - bi * dk[b]
                lp[b] += -0.5 * di * di / vic + li0
            lp = np.where(ok, lp, -np.inf)
            # the atom at x = 0
            d0 = k - mk[0]
            a0 = -0.5 * d0 * d0 / vk + lk0
            if b.any():
                e0 = i[b] - mi[0] - bi * d0[b]
                a0[b] += -0.5 * e0 * e0 / vic + li0
            mx = np.maximum(lp.max(axis=1), a0)
            e = np.exp(lp - mx[:, None])                # (rows, width)
            f = np.einsum('rw,drw->dr', e, W[:, col]) + W[:, [0]] * np.exp(a0 - mx)[None, :]
            out[:, rr] = np.log(np.maximum(f, 1e-300)) + mx[None, :]
        only_i = np.flatnonzero(hi_ & ~hk)
        for s in range(0, only_i.size, chunk):
            rr = only_i[s:s + chunk]
            di = ibs[rr, None] - mi[None, :]
            lp = -0.5 * di * di / vi - 0.5 * math.log(2 * math.pi * vi)
            mx = lp.max(axis=1, keepdims=True)
            f = np.exp(lp - mx) @ W.T
            out[:, rr] = (np.log(np.maximum(f, 1e-300)) + mx).T
        out -= np.log(self.p_listed(nu, lib))[:, None]
        return out

    def _component_loglik_full(self, stats_, nu, lib):
        """`component_loglik` summing over every cell (reference for the tests)."""
        kin = np.asarray(stats_.get('kinship'), dtype=float).reshape(-1)
        n = kin.size
        i0 = stats_.get('ibs0')
        ibs = np.full(n, np.nan) if i0 is None else np.asarray(i0, dtype=float).reshape(-1)
        st, cov = self._noise(lib, nu)
        qk, qi = st.index('kinship'), st.index('ibs0')
        vk, vi, ck = cov[qk, qk], cov[qi, qi], cov[qk, qi]
        bi = ck / vk
        vic = max(vi - bi * ck, 1e-300)
        mk, mi = self._means(nu)
        W = np.column_stack([self.p0, self.mass])
        lp = np.zeros((n, mk.size))
        hk, hi_ = np.isfinite(kin), np.isfinite(ibs)
        dk = kin[hk, None] - mk[None, :]
        lp[hk] += -0.5 * dk * dk / vk - 0.5 * math.log(2 * math.pi * vk)
        both = hi_[hk]
        di = ibs[hk][both, None] - mi[None, :] - bi * dk[both]
        lp[np.flatnonzero(hk)[both]] += -0.5 * di * di / vic - 0.5 * math.log(2 * math.pi * vic)
        oi = hi_ & ~hk
        di = ibs[oi, None] - mi[None, :]
        lp[oi] += -0.5 * di * di / vi - 0.5 * math.log(2 * math.pi * vi)
        mx = lp.max(axis=1, keepdims=True)
        f = np.exp(lp - mx) @ W.T
        return (np.log(np.maximum(f, 1e-300)) + mx).T - np.log(self.p_listed(nu, lib))[:, None]

    def loglik(self, stats_, nu, lib):
        """(n,) log density of the class, $\\log \\sum_d v_d f_d(t) / \\pi_d$."""
        lw = np.log(np.maximum(np.asarray(self.weights, dtype=float), 1e-300))
        return special.logsumexp(self.component_loglik(stats_, nu, lib) + lw[:, None], axis=0)

    def degree_posterior(self, stats_, nu, lib):
        """(n, D) probabilities of each degree of the class for each pair, given 'DS'."""
        lw = np.log(np.maximum(np.asarray(self.weights, dtype=float), 1e-300))
        z = self.component_loglik(stats_, nu, lib) + lw[:, None]
        return np.exp(z - special.logsumexp(z, axis=0, keepdims=True)).T

    def fit(self, stats_, w, nu, lib):
        """M step of the weights: $v_d = (\\sum_{ij} w_{ij} r_{ijd} + c\\,v^0_d) /
        (\\sum_{ij} w_{ij} + c)$, with $w$ the pairs' posteriors of 'DS' and $r$ the
        responsibilities of the degrees within the class."""
        w = np.asarray(w, dtype=float)
        ok = w > 1e-6
        if w[ok].sum() < 1e-3:
            return self
        sub = {k: np.asarray(v, dtype=float)[ok] for k, v in stats_.items() if v is not None}
        r = self.degree_posterior(sub, nu, lib)
        v0 = np.asarray(self.prior, dtype=float)
        v = (w[ok] @ r + self.pseudo * v0) / (w[ok].sum() + self.pseudo)
        return replace(self, weights=tuple(np.maximum(v / v.sum(), 1e-12).tolist()))
