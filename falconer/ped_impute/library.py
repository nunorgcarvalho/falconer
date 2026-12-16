"""The likelihood library of pedImpute: what each relationship type predicts for a pair's
summary statistics, per evidence profile (design section 2.3).

For each type R and each evidence profile (which statistics a pair table carries and how they
were produced), the library holds a parametric density $f_R(t)$ of a pair's statistics $t$.
Means are set by theory where theory is exact and spreads by simulation in popstatgensim
(the generator is `ped_impute/sim/make_library.py`); the parameters live in one small JSON
file per profile in `library_data/`, with their provenance and the checks they passed.

Profiles and statistics (`pair_summary` column names; keys as in the KING adapter):

    profile        statistics                 source of the training data
    segments       ibd1, ibd2, n_seg_merged   exact IBD segments of length >= min_cm
                                              (min_cm 0, 2, 3 or 4), gaps under 1 cM merged
    king_seg       ibd1, ibd2                 real KING 2.3.2 --ibdseg (IBD1Seg, IBD2Seg)
    king_kin       kinship, ibs0              real KING 2.3.2 --kinship (Kinship, IBS0)

Densities.  With $k = (k_0, k_1, k_2)$ the identity coefficients and $\\phi$ the kinship of R:

* explicit types (degree 0 to 3 and double first cousins): a multivariate normal over the
  statistics, $t \\sim \\mathcal N(\\mu_R, \\Sigma_R)$.  A statistic R predicts to be zero
  (IBD2 when $k_2 = 0$; IBS0 of parent and offspring) is a half-normal at zero,
  $f(x) = 2\\,\\varphi(x / s) / s$ for $x \\ge 0$, with its scale $s$ a nuisance parameter.
  For IBD2 the half-normal is contaminated by background sharing:
  $f(x) = (1 - \\varepsilon)\\, 2\\varphi(x / s) / s + \\varepsilon\\, e^{-x/\\mu} / \\mu$, with
  $\\mu$ the mean length of a background stretch as a fraction of the genome.  A pair of a
  $k_2 = 0$ type shares IBD2 where it also shares through another path (a child whose parents
  are distant relatives shares IBD2 with each parent on their common segments), and a pure
  half-normal, whose scale the EM shrinks toward zero on exact segments, would rule such a
  pair out by thousands of log units.
* degree classes 'deg4' to 'deg6' in `segments` (the ERSA form): an equal mixture over the
  class's member types (collateral types of that degree, `members`) of components in which
  the merged segment count $n$ is Poisson (negative binomial when the simulated counts are
  overdispersed) with mean $\\lambda_m$, and given $n \\ge 1$ the total IBD length
  $L = G\\,\\mathrm{ibd1}$ ($G$ the map length in cM) exceeds $n\\,t_{\\min}$ by a gamma variable,
  $L - n\\,t_{\\min} \\mid n \\sim \\Gamma(\\text{shape } \\kappa_m n, \\text{scale } \\theta_m)$:
  $f(n, \\mathrm{ibd1}) = \\sum_m w_m\\, P_m(n)\\, G\\, g_m(G\\,\\mathrm{ibd1} - n t_{\\min})$ in density
  units of ibd1.  The equal weights $w_m$ are the library's own and what `loglik` uses;
  `member_loglik` gives each member's density $f_m$ alone, which the inference layer mixes
  with pair-specific weights (`pairs.loglik_matrix`: the members' expected counts times their
  birth-year gap densities, so that a pair's age gap selects the member).
* in `king_seg` and `king_kin` every type, degree classes included, is normal (with the
  half-normal factors above); `king_kin` also has 'UN'.

Means.  `segments`: $\\mathrm{E}[\\mathrm{ibd1}] = k_1$ and $\\mathrm{E}[\\mathrm{ibd2}] = k_2$ exactly
(theory), the segment count fitted (ERSA's $\\lambda$ is stored beside it for reference).
`king_kin`: $\\mathrm{E}[\\mathrm{kinship}] = \\phi + \\delta\\,k_0$ and
$\\mathrm{E}[\\mathrm{ibs0}] = \\beta\\,k_0$, with the estimator's bias $\\delta$ and the IBS0 scale
$\\beta$ nuisance parameters (defaults fitted on unrelated pairs).  `king_seg`: fitted, because
KING's segment caller extends segments by 1 to 2 Mb and drops short ones; theory is stored
beside the fit and reported by the checks.  Every covariance is fitted around the library's
mean, plus a small floor in quadrature (`sd_floor`) so that exactly determined statistics
(parent-offspring IBD1 is 1) keep a usable density on real data.

Absent statistics are marginalized, not imputed: a pair with fewer statistics uses the
marginal of the density over the ones it has (a sub-block of the normal; the compound
Poisson-gamma sum for a length without a count; the count model for a count without a length).

Absent pairs.  A pair table lists only pairs its tool reports.  `p_listed(code)` is the
probability that a pair of type R is listed by the tool's own rule as the library was fitted:
for `segments`, at least one segment of length >= min_cm; for `king_seg`, KING's own listing
(including its rule of a segment of at least 10 Mb, which no profile field encodes); for
`king_kin`, every pair.  A further threshold (KING --degree, a kinship cutoff) is
`p_included(code, rule)`.  `loglik` of a listed pair includes $\\log$ `p_listed` (in the count
model's $P(n)$ for degree classes), so that types are compared on what the table shows;
the absent-pair term for pairs with no row is the inference layer's (A5's) to apply.

Nuisance parameters (`Library.nuisance`, defaults in the file; pass overrides to `loglik`):

    ibd2_zero_sd     segments, king_seg   half-normal scale of IBD2 for k2 = 0 types
    ibd2_zero_eps    segments, king_seg   weight of the background part of that density
                                          (default ZERO_EPS, not in the files)
    ibd2_zero_bg_cm  segments, king_seg   its mean IBD2 length in cM (default ZERO_BG_CM)
    ratio_fm         segments             female-to-male map-length ratio; 1 in simulation,
                                          about 1.6 for real data (design section 4.3):
                                          widens segment counts to the mixture over the
                                          sexes along the path
    ibd2_scale       king_seg             under-call factor of IBD2 (multiplies its mean)
    kinship_bias     king_kin             delta above
    ibs0_scale       king_kin             beta above
    noise_scale      king_kin             multiplies the SD of the estimation noise
                                          (the spread beyond realized relatedness)
    ibs0_floor_sd    king_kin             half-normal scale of IBS0 for parent-offspring and twins

The caller model (`segments` libraries; decisions D-0108 and D-0109).  The library is fitted on
exact segments; a real caller (hap-IBD at 4 cM on statistically phased genotypes) reports
fewer cM in more pieces: on UK Biobank, parent-offspring pairs cover about 0.95 of the genome in
about 41 merged regions, where exact segments give 1.0 in about 22.  Six nuisance parameters
carry a small error model of called segments from the true regions of a pair (total length
$L$ cM, $k$ merged regions, IBD2 length $L_2$) to the called ones; all 0 (the defaults) is the
exact library:

    caller_gap_rate   gamma: gaps per Morgan of true sharing (a stretch inside a true segment
                      the caller drops, G of D-0108, usually after a phase switch); each adds
                      a merged region
    caller_gap_cm     l_g: their mean length (cM, exponential)
    caller_trunc_cm   tau: the mean length lost at each end of a true region (cM,
                      exponential; T of D-0108, truncations and the missed ends of regions)
    caller_ibd2_loss  q2: the fraction of true IBD2 called as IBD1 (one haplotype pairing
                      missed)
    caller_count_od   phi: overdispersion of the added regions (variance (1 + phi) times
                      their mean; gaps of one person's phase switch cluster)
    caller_shape      a: the error intensity varies between pairs (phasing quality varies
                      between people): a pair's gap rate and truncation are gamma and tau
                      times w, w ~ Gamma(shape a, mean 1); 0 (the default) for no variation

For a type with a normal block the moments transform exactly as a linear map plus noise:
with $r = \\gamma / 100$, $g = r\\,l_g$ the share of length the gaps remove and $G$ the
library's map length,

$$n_c = n + r L + \\epsilon_n, \\quad L_c = (1 - g)L - 2\\tau k + \\epsilon_L, \\quad
L_{2,c} = (1 - q_2)(1 - g) L_2,$$

with $\\mathrm{Var}\\,\\epsilon_n = rL(1 + \\phi)$, $\\mathrm{Var}\\,\\epsilon_L = 2 r L l_g^2 +
2 k \\tau^2$ and $\\mathrm{Cov}(\\epsilon_n, \\epsilon_L) = -r L l_g$ evaluated at the type's
means, and $\\mathrm{ibd1}_c = (L_c - L_{2,c}) / G$ (`_caller_gauss`).  For a degree class's
count model each true segment ($t_{\\min}$ plus a gamma excess) keeps
$(1 - g)\\,l - 2\\tau$ cM and is called only if that is at least $t_{\\min}$: the count is thinned
by $P(\\text{kept})$ (a negative binomial keeps its size) and the excess of the kept segments
is moment-matched by a gamma (`_components`); the few gaps inside short segments are left out.
Two approximations for the normal block: regions that fall below the threshold are not removed
from $n$, and the noise moments are taken at the type's means.  With `caller_shape` a > 0 every density is the mixture over w, by
quadrature over the gamma's quantiles
(Gauss-Legendre, `CALLER_NODES` nodes, `_nodes`); means, listing probabilities and inclusion
probabilities are mixed the same way (`pit` uses w = 1).  On UK Biobank most
parent-offspring pairs are called nearly exactly and a minority are heavily fragmented, which a
single intensity cannot fit.  The parameters are fitted on
pairs whose relationship is certain (KING parent-offspring and full siblings, genotyped trios)
by `learn.fit_caller` and held fixed in `pairs.infer_pairs` (pass them as user nuisance
values, `params={'nuisance': {...}}`).

Limitations (also in each file's provenance): IBD is counted since the founders of the
simulated pedigrees, so there is no background IBD and no 'UN' density for segment profiles
(the background model is learned in the sample, A5); one sex-averaged map with no crossover
interference (Haldane); no genotyping error, no phasing, no linkage disequilibrium in the
KING training data; `segments` is fitted on exact segments, not on a real caller's.

Public names: Library, load, available, theory_k, theory_mean, ersa_count, count_var_factor,
fit_profile, pit, canonical, zero_logpdf, FORMAT, ZERO_EPS, ZERO_BG_CM, CALLER_PARAMS,
CALLER_NODES.
"""
import json
import math
import os
import re

import numpy as np
from scipy import special, stats

from . import types as T

__all__ = ['Library', 'load', 'available', 'theory_k', 'theory_mean', 'ersa_count',
           'count_var_factor', 'fit_profile', 'pit', 'canonical', 'zero_logpdf', 'FORMAT',
           'DATA_DIR', 'ZERO_EPS', 'ZERO_BG_CM', 'CALLER_PARAMS', 'CALLER_NODES']

FORMAT = 'falconer.ped_impute.library/1'
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'library_data')

# statistics of each profile, in the order used by the normal blocks
PROFILE_STATS = {
    'segments': ('ibd1', 'ibd2', 'n_seg_merged'),
    'king_seg': ('ibd1', 'ibd2'),
    'king_kin': ('kinship', 'ibs0'),
}
COUNT_STATS = ('n_seg_merged',)

_LOG2 = math.log(2.0)

# background part of the density of IBD2 for k2 = 0 types (see the module notes)
ZERO_EPS = 0.01
ZERO_BG_CM = 15.0

# the caller model of `segments` libraries (module notes): name -> default (the exact library)
CALLER_PARAMS = {'caller_gap_rate': 0.0, 'caller_gap_cm': 0.0, 'caller_trunc_cm': 0.0,
                 'caller_ibd2_loss': 0.0, 'caller_count_od': 0.0, 'caller_shape': 0.0}
#: Quadrature nodes over the per-pair error intensity (`caller_shape`, module notes).
CALLER_NODES = 16
_GL_X, _GL_W = np.polynomial.legendre.leggauss(CALLER_NODES)
_GL_U = (_GL_X + 1.0) / 2.0
_GL_LAM = _GL_W / 2.0
_GL_LW = np.log(_GL_LAM)
_GAMMA_NODES_CACHE = {}
_LOG_SQRT_2_OVER_PI = 0.5 * math.log(2.0 / math.pi)


# ---- theory -------------------------------------------------------------------------------

def canonical(code):
    """The code under which the library stores a type: explicit codes with $u \\ge v$ (a
    pair's statistics do not depend on its order), labels resolved to codes.  Any code
    'u{u}v{v}a{a}' is accepted, also outside the version-1 type space (degree-class members)."""
    try:
        u, v, a = T.parse_code(code)
        return T.type_code(max(u, v), min(u, v), a)
    except ValueError:
        pass
    t = T.get_type(code)
    if t.explicit and t.u < t.v:
        return t.reverse_code
    return t.code


def theory_k(code):
    """Outbred identity coefficients $(k_0, k_1, k_2)$ of a type: $k_2 = 1/4$ for full
    siblings, $1/16$ for double first cousins, 1 for twins and 0 otherwise, and
    $k_1 = 4\\phi - 2k_2$; a degree class d has $k_1 = 2^{1-d}$.  'UN' is (1, 0, 0)."""
    t = T.get_type(code)
    if t.code == T.UNRELATED:
        return (1.0, 0.0, 0.0)
    if t.code == T.COMPLEX:
        raise ValueError('complex relationships have no single identity coefficients')
    k2 = {'u0v0a1': 1.0, 'u1v1a2': 0.25, 'u2v2a4': 1.0 / 16}.get(t.code, 0.0)
    k1 = 4.0 * t.kinship - 2.0 * k2
    return (1.0 - k1 - k2, k1, k2)


def _cut_meioses(code):
    """(independent, top_same_sex, fixed) meioses that cut shared material on the path of an
    explicit type: lower meioses of independent sex; for a half relationship the two meioses
    of the single common ancestor (one sex); for a full relationship those two meioses count
    at the sex-averaged length (both parents contribute).  Lineal paths: the ancestor's own
    meiosis only chooses a homolog and does not cut."""
    u, v, a = T.parse_code(code)
    if (u, v) == (0, 0) or a == 4 or (u, v, a) == (1, 1, 2):
        return 0, 0, 0                        # twins, DFC, FS: no sex-dependent spread
    if u == 0 or v == 0:
        return max(u, v) - 1, 0, 0
    if a == 1:
        return u + v - 2, 2, 0
    return u + v - 2, 0, 2


def ersa_count(code, genome_cm, n_chrom=22, min_cm=0.0):
    """Expected number of shared segments of length >= min_cm on a sex-averaged map (Haldane),
    the ERSA form extended to lineal types:
    $\\lambda = a\\,(r\\,m + c)\\,2^{1-m}\\,e^{-m t / 100}$ with $r = G / 100$ Morgans, $c$
    chromosomes and $m$ the meioses that cut (all $u + v$ for collateral types, $u - 1$ for a
    lineal one, which shares $2^{1-u}$ of the genome).  An approximation (chromosome ends,
    merged regions); None for twins, full siblings and double first cousins."""
    u, v, a = T.parse_code(canonical(code))
    if (u, v) == (0, 0) or a == 4 or (u, v, a) == (1, 1, 2):
        return None
    r, c, t = genome_cm / 100.0, float(n_chrom), float(min_cm)
    if v == 0:
        m = u - 1
        return (r * m + c) * 2.0 ** (1 - u) * math.exp(-m * t / 100.0)
    m = u + v
    return a * (r * m + c) * 2.0 ** (1 - m) * math.exp(-m * t / 100.0)


def count_var_factor(code, ratio_fm, genome_cm, n_chrom=22):
    """$\\mathrm{Var}(f)$ of the factor $f$ by which sex-specific maps scale a type's expected
    segment count, over the sexes along its path (design sections 2.3 and 4.3).

    With sex-averaged length $\\bar L = G/100$ Morgans and ratio $\\rho = L_f / L_m$,
    $L_m = 2\\bar L/(1+\\rho)$ and $L_f = \\rho L_m$.  The count scales as
    $f = (\\sum_k L_{s_k} + c) / (m_{\\text{cut}} \\bar L + c)$ over the cutting meioses $k$
    (`_cut_meioses`): independent sexes add $D^2 = ((L_f - L_m)/2)^2$ each to the variance of
    the sum; the two same-sex meioses of a half relationship add $4D^2$.  The widened count
    has variance $\\sigma^2 + \\mu^2 \\mathrm{Var}(f)$.  Half-siblings at $\\rho = 1.6$ on a
    35.6 Morgan map: counts of about 38 through a father and 55 through a mother, against 46.5.
    A degree class averages its members.  Zero at $\\rho = 1$."""
    if ratio_fm is None or ratio_fm == 1.0:
        return 0.0
    code = canonical(code)
    try:
        T.parse_code(code)
    except ValueError:
        raise ValueError('count_var_factor needs an explicit code (a degree class averages '
                         'its members), got %r' % (code,)) from None
    lbar, c = genome_cm / 100.0, float(n_chrom)
    lm = 2.0 * lbar / (1.0 + ratio_fm)
    d2 = ((ratio_fm * lm - lm) / 2.0) ** 2
    ind, top, fixed = _cut_meioses(code)
    m_cut = ind + top + fixed
    if m_cut == 0 or (ind == 0 and top == 0):
        return 0.0
    return d2 * (ind + 4.0 * (top > 0)) / (m_cut * lbar + c) ** 2


def theory_mean(code, stat, *, kinship_bias=0.0, ibs0_scale=None):
    """Theoretical mean of a statistic for a type: ibd1 $= k_1$, ibd2 $= k_2$, ibd0 $= k_0$,
    kinship $= \\phi + \\delta k_0$, ibs0 $= \\beta k_0$ (None without $\\beta$); None for a
    statistic theory does not fix (segment counts)."""
    k0, k1, k2 = theory_k(code)
    if stat == 'ibd1':
        return k1
    if stat == 'ibd2':
        return k2
    if stat == 'ibd0':
        return k0
    if stat == 'kinship':
        return k1 / 4.0 + k2 / 2.0 + kinship_bias * k0
    if stat == 'ibs0':
        return None if ibs0_scale is None else ibs0_scale * k0
    return None


# ---- the library --------------------------------------------------------------------------

def available():
    """Names of the library files shipped in `library_data/` (without '.json')."""
    if not os.path.isdir(DATA_DIR):
        return []
    return sorted(f[:-5] for f in os.listdir(DATA_DIR) if f.endswith('.json'))


def _file_name(profile, min_cm=None):
    if profile == 'segments':
        if min_cm is None:
            raise ValueError("the 'segments' library needs min_cm")
        return 'segments_t%g' % float(min_cm)
    return profile


def load(profile, min_cm=None):
    """Load a library: `load('segments', min_cm=3)`, `load('king_seg')`, `load('king_kin')`,
    an `EvidenceProfile` (its `library` field when set, else chosen by its mode: 'kinship' is
    king_kin, 'ibdseg' king_seg, anything else segments at its min_cm), or a path to a file.
    FileNotFoundError lists the shipped libraries when none matches; another threshold can be
    generated with `ped_impute/sim/make_library.py`."""
    if hasattr(profile, 'tool') and hasattr(profile, 'mode'):
        ep = profile
        if ep.library:
            profile = ep.library
        elif ep.mode == 'kinship':
            profile = 'king_kin'
        elif ep.mode == 'ibdseg':
            profile = 'king_seg'
        else:
            profile, min_cm = 'segments', (0.0 if ep.min_cm is None else ep.min_cm)
    profile = str(profile)
    if os.path.sep in profile or profile.endswith('.json'):
        path = profile
    else:
        name = profile if profile.startswith('segments_t') else _file_name(profile, min_cm)
        path = os.path.join(DATA_DIR, name + '.json')
    if not os.path.exists(path):
        raise FileNotFoundError('no likelihood library %s; shipped: %s'
                                % (path, ', '.join(available()) or 'none'))
    with open(path) as f:
        return Library(json.load(f))


def _caller_on(nu):
    """True when the caller model is not the identity (module notes)."""
    return any(nu.get(k, 0.0) for k in CALLER_PARAMS)


def _halfnormal_logpdf(x, s):
    x = np.maximum(x, 0.0)
    return _LOG_SQRT_2_OVER_PI - math.log(s) - 0.5 * (x / s) ** 2


def _count_logpmf(k, lam, extra, gammaln_k1=None):
    """Exact log PMF of Poisson(lam) (extra <= 0) or NegBinom(r, r/(r+lam)) (r = lam^2/extra)
    at integer-valued float array `k`, using special.gammaln (no SciPy frozen RVs)."""
    k = np.asarray(k, dtype=float)
    if extra <= 0.0:
        if lam <= 0.0:
            return np.where(k == 0.0, 0.0, -np.inf)
        gk1 = special.gammaln(np.maximum(k, 0.0) + 1.0) if gammaln_k1 is None else gammaln_k1
        return np.where(k >= 0.0, k * math.log(lam) - lam - gk1, -np.inf)
    r = lam * lam / extra
    log_p = math.log(r / (r + lam))
    log_q = math.log(lam / (r + lam))
    g_r = float(special.gammaln(r))
    k_pos = np.maximum(k, 0.0)
    gk1 = special.gammaln(k_pos + 1.0) if gammaln_k1 is None else gammaln_k1
    return np.where(k >= 0.0, special.gammaln(k_pos + r) - g_r - gk1 + r * log_p + k_pos * log_q,
                    -np.inf)


def _count_logpmf0(lam, extra):
    if extra <= 0.0:
        return -lam
    r = lam * lam / extra
    return r * math.log(r / (r + lam))


def _count_log_sf0(lam, extra):
    lp0 = _count_logpmf0(lam, extra)
    return math.log(max(-math.expm1(lp0), 1e-300))


def _gamma_logpdf(x, a, scale):
    """Exact log PDF of Gamma(shape=a, scale=scale) at x > 0, a > 0."""
    return (a - 1.0) * np.log(x) - x / scale - special.gammaln(a) - a * math.log(scale)


def zero_logpdf(x, sd, eps=0.0, mean=None):
    """$\\log[(1 - \\varepsilon)\\, 2\\varphi(x / s) / s + \\varepsilon\\, e^{-x/\\mu} / \\mu]$
    for $x \\ge 0$ (negative values count as 0): the half-normal at zero of a statistic a type
    predicts to be zero, contaminated by an exponential with mean `mean` ($\\mu$) of weight
    `eps`.  `eps` 0 is the plain half-normal."""
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    hn = _halfnormal_logpdf(x, sd)
    if not eps:
        return hn
    ex = math.log(eps / mean) - x / mean
    return np.logaddexp(math.log1p(-eps) + hn, ex)


def _mvn_logpdf(x, mean, cov):
    """Row-wise log density of N(mean, cov) at x (n, k)."""
    k = mean.size
    if k == 0:
        return np.zeros(x.shape[0])
    ch = np.linalg.cholesky(cov)
    z = np.linalg.solve(ch, (x - mean).T)
    return (-0.5 * (z * z).sum(axis=0) - np.log(np.diag(ch)).sum()
            - 0.5 * k * math.log(2.0 * math.pi))


class Library:
    """A loaded likelihood library (one evidence profile).

    Attributes: `name`, `profile` (dict: tool, mode, min_cm, min_mb, map, inclusion_rule),
    `stats` (the statistics, in order), `nuisance` (default nuisance values), `provenance`,
    `checks` (theory and PIT results of the generator), `codes` (the stored types, canonical
    codes).  Any code or label is accepted where a type is asked for; reversed codes map to
    the stored canonical one.
    """

    def __init__(self, d):
        if d.get('format') != FORMAT:
            raise ValueError('not a %s file' % FORMAT)
        self._d = d
        self.name = d['name']
        self.profile = d['profile']
        self.stats = tuple(d['stats'])
        self.nuisance = dict(d['nuisance'])
        if 'ibd2_zero_sd' in self.nuisance:
            self.nuisance.setdefault('ibd2_zero_eps', ZERO_EPS)
            self.nuisance.setdefault('ibd2_zero_bg_cm', ZERO_BG_CM)
        if 'n_seg_merged' in self.stats:
            for k, v in CALLER_PARAMS.items():
                self.nuisance.setdefault(k, v)
        self.sd_floor = dict(d.get('sd_floor', {}))
        self.provenance = d['provenance']
        self.checks = d.get('checks', {})
        self._types = d['types']
        self.codes = tuple(self._types)
        self.genome_cm = float(self.provenance['genome_cm'])
        self.n_chrom = int(self.provenance['n_chrom'])
        self._nodes_cache = {}

    def __repr__(self):
        return 'Library(%r, %d types, stats=%s)' % (self.name, len(self.codes), self.stats)

    # -- lookup ------------------------------------------------------------------------------

    def _entry(self, code):
        c = canonical(code)
        if c not in self._types:
            raise KeyError('type %r is not in library %r (has %s)'
                           % (code, self.name, ', '.join(self.codes)))
        return self._types[c]

    def has(self, code):
        """True when the library has a density for the type."""
        try:
            return canonical(code) in self._types
        except KeyError:
            return False

    def entry(self, code):
        """The stored parameters of a type (a dict, read-only by convention)."""
        return self._entry(code)

    def _nuis(self, nuisance):
        out = dict(self.nuisance)
        if nuisance:
            bad = set(nuisance) - set(out)
            if bad:
                raise KeyError('unknown nuisance parameters for %s: %s' % (self.name, sorted(bad)))
            out.update(nuisance)
        return out

    def _gauss(self, e, nu, floor=True):
        """(stats, mean, cov) of a type's normal block under nuisance values nu (with the
        SD floors unless floor is False)."""
        g = e.get('gauss')
        if not g:
            return (), np.zeros(0), np.zeros((0, 0))
        st = list(g['stats'])
        mean = np.array(g['mean'], dtype=float)
        if self.name == 'king_kin':
            k0 = e['k'][0]
            cov = np.array(g['cov_realized'], dtype=float)
            i_ibs0 = st.index('ibs0') if 'ibs0' in st else None
            if i_ibs0 is not None:      # realized IBS0 is beta * ibd0: rescale with beta
                r = nu['ibs0_scale'] / self.nuisance['ibs0_scale']
                cov[i_ibs0, :] *= r
                cov[:, i_ibs0] *= r
            cov = cov + nu['noise_scale'] ** 2 * np.array(g['cov_noise'], dtype=float)
            for q, s in enumerate(st):
                if s == 'kinship':
                    mean[q] = (e['k'][1] / 4.0 + e['k'][2] / 2.0) + nu['kinship_bias'] * k0
                elif s == 'ibs0':
                    mean[q] = nu['ibs0_scale'] * k0
        else:
            cov = np.array(g['cov'], dtype=float)
        if self.name == 'king_seg' and 'ibd2' in st:
            mean[st.index('ibd2')] *= nu['ibd2_scale']
        if 'n_seg_merged' in st and nu.get('ratio_fm', 1.0) != 1.0:
            q = st.index('n_seg_merged')
            cov[q, q] += mean[q] ** 2 * self._var_f(e, nu['ratio_fm'])
        if _caller_on(nu) and 'n_seg_merged' in st:
            mean, cov = self._caller_gauss(st, mean, cov, nu)
        if floor:
            cov = cov + np.diag([self.sd_floor.get(s, 0.0) ** 2 for s in st])
        return tuple(st), mean, cov

    # -- the caller model (module notes) -------------------------------------------------------

    def _nodes(self, nu):
        """[(log weight, nuisance)] of the per-pair error intensity w ~ Gamma(a, mean 1) by
        Gauss-Legendre quadrature over its quantiles (rescaled so that the mean is exactly 1):
        the gap rate and the truncation times w at each node, `caller_shape` 0 there.  One node (w = 1) without variation."""
        a = float(nu.get('caller_shape', 0.0) or 0.0)
        if a <= 0.0 or not _caller_on(nu):
            return [(0.0, nu)]
        cache_key = tuple(sorted(nu.items()))
        cached = self._nodes_cache.get(cache_key)
        if cached is not None:
            return cached
        ws_lw = _GAMMA_NODES_CACHE.get(a)
        if ws_lw is None:
            ws = stats.gamma.ppf(_GL_U, a, scale=1.0 / a)
            ws = ws / float(_GL_LAM @ ws)          # keep the mean intensity exactly 1
            ws_lw = (tuple(ws.tolist()), tuple(_GL_LW.tolist()))
            if len(_GAMMA_NODES_CACHE) >= 128:
                _GAMMA_NODES_CACHE.clear()
            _GAMMA_NODES_CACHE[a] = ws_lw
        ws_t, lw_t = ws_lw
        gap_rate = nu['caller_gap_rate']
        trunc_cm = nu['caller_trunc_cm']
        out = [(float(lk), dict(nu, caller_shape=0.0,
                                caller_gap_rate=gap_rate * w,
                                caller_trunc_cm=trunc_cm * w))
               for w, lk in zip(ws_t, lw_t)]
        if len(self._nodes_cache) >= 64:
            self._nodes_cache.clear()
        self._nodes_cache[cache_key] = out
        return out

    def caller_intensity(self, data, code, nuisance=None):
        """Posterior mean of each pair's error intensity w (mean 1 a priori; `caller_shape`)
        given its statistics, for pairs of the known type `code`; all ones without variation.
        A diagnostic: the share of pairs with a high w is the share the fit treats as heavily
        fragmented."""
        nu = self._nuis(nuisance)
        nodes = self._nodes(nu)
        X, obs = self._matrix(data)
        if len(nodes) == 1:
            return np.ones(X.shape[0])
        e = self._entry(code)
        ll = np.array([lw + self._loglik_one(e, X, obs, nk) for lw, nk in nodes])
        post = np.exp(ll - special.logsumexp(ll, axis=0))
        w = np.array([nk['caller_gap_rate'] / nu['caller_gap_rate'] if nu['caller_gap_rate']
                      else nk['caller_trunc_cm'] / max(nu['caller_trunc_cm'], 1e-300)
                      for _, nk in nodes])
        return w @ post

    def _caller_gauss(self, st, mean, cov, nu):
        """(mean, cov) of a normal block over `st` (with 'n_seg_merged') under the caller
        model: a linear map of the exact moments plus the noise of the added gaps and the
        truncated ends, at the type's means."""
        G = self.genome_cm
        r = nu['caller_gap_rate'] / 100.0
        lg, tau = nu['caller_gap_cm'], nu['caller_trunc_cm']
        q2, phi = nu['caller_ibd2_loss'], nu['caller_count_od']
        g = min(r * lg, 0.999)
        idx = {s: q for q, s in enumerate(st)}
        i1, i2, iN = idx.get('ibd1'), idx.get('ibd2'), idx['n_seg_merged']
        p = len(st)
        A = np.zeros((p, p))
        # n_c = n + r G (ibd1 + ibd2)
        A[iN, iN] = 1.0
        for i in (i1, i2):
            if i is not None:
                A[iN, i] = r * G
        if i2 is not None:
            A[i2, i2] = (1.0 - q2) * (1.0 - g)
        if i1 is not None:
            # ibd1_c = (1 - g)(ibd1 + ibd2) - 2 tau n / G - ibd2_c
            A[i1, i1] = 1.0 - g
            if i2 is not None:
                A[i1, i2] = (1.0 - g) - (1.0 - q2) * (1.0 - g)
            A[i1, iN] = -2.0 * tau / G
        m = A @ mean
        u = sum(float(mean[i]) for i in (i1, i2) if i is not None)
        L = max(u, 0.0) * G
        k = max(float(mean[iN]), 0.0)
        D = np.zeros((p, p))
        D[iN, iN] = r * L * (1.0 + phi)
        if i1 is not None:
            D[i1, i1] = (2.0 * r * L * lg * lg + 2.0 * k * tau * tau) / (G * G)
            D[i1, iN] = D[iN, i1] = -r * L * lg / G
        return m, A @ cov @ A.T + D

    def _components(self, cm, nu):
        """The count model's components under the caller model (module notes): the mean count
        thinned by the chance a segment is still called, the gamma excess moment-matched."""
        comps = cm['components']
        if not _caller_on(nu):
            return comps
        t = float(cm['min_cm'])
        g = min(nu['caller_gap_rate'] / 100.0 * nu['caller_gap_cm'], 0.999)
        tau = nu['caller_trunc_cm']
        s = (t * g + 2.0 * tau) / (1.0 - g)        # excess a segment needs to stay called
        out = []
        for c in comps:
            k, th = c['shape_mult'], c['scale_cm']
            z = s / th
            q0 = float(special.gammaincc(k, z))
            if q0 < 1e-12:
                p_keep, m1, v1 = 1e-12, th * k, th * th * k
            else:
                e1 = k * th * float(special.gammaincc(k + 1, z)) / q0
                e2 = k * (k + 1) * th * th * float(special.gammaincc(k + 2, z)) / q0
                p_keep, m1, v1 = q0, e1 - s, max(e2 - e1 * e1, 1e-9)
            m1 = max((1.0 - g) * m1, 1e-6)
            v1 = (1.0 - g) ** 2 * v1 + 2.0 * tau * tau
            out.append(dict(c, mean=c['mean'] * p_keep, shape_mult=m1 * m1 / v1,
                            scale_cm=v1 / m1))
        return out

    def _var_f(self, e, ratio):
        members = e.get('members') or [e['code']]
        return float(np.mean([count_var_factor(m, ratio, self.genome_cm, self.n_chrom)
                              for m in members]))

    def mean(self, code, nuisance=None):
        """{stat: mean} of a type under the (default) nuisance values."""
        e, nu = self._entry(code), self._nuis(nuisance)
        nodes = self._nodes(nu)
        if len(nodes) > 1:
            parts = [(math.exp(lw), self.mean(code, nk)) for lw, nk in nodes]
            return {k: sum(w * m[k] for w, m in parts) for k in parts[0][1]}
        st, mu, _ = self._gauss(e, nu)
        out = dict(zip(st, mu.tolist()))
        for s in e.get('zero', ()):
            eps, mu = self._zero_bg(s, nu)
            out[s] = (1.0 - eps) * math.sqrt(2.0 / math.pi) * self._zero_sd(s, nu)
            if eps:
                out[s] += eps * mu
        cm = e.get('count_model')
        if cm:
            comps = self._components(cm, nu)
            out[cm['stat']] = sum(c['weight'] * c['mean'] for c in comps)
            out[cm['length']] = sum(c['weight'] * c['mean'] * (c['shape_mult'] * c['scale_cm']
                                                              + cm['min_cm'])
                                    for c in comps) / self.genome_cm
        return out

    def cov(self, code, nuisance=None):
        """(stats, covariance) of a type's normal block (with the floors; over the error
        intensity's mixture where it varies)."""
        e, nu = self._entry(code), self._nuis(nuisance)
        nodes = self._nodes(nu)
        if len(nodes) > 1:
            g = [(math.exp(lw),) + self._gauss(e, nk)[1:] for lw, nk in nodes]
            st = self._gauss(e, nodes[0][1])[0]
            m = sum(w * mu for w, mu, _ in g)
            c = sum(w * (C + np.outer(mu - m, mu - m)) for w, mu, C in g)
            return st, c
        st, _, c = self._gauss(e, nu)
        return st, c

    def _zero_sd(self, s, nu):
        return nu['ibs0_floor_sd'] if s == 'ibs0' else nu['ibd2_zero_sd']

    def _zero_bg(self, s, nu):
        """(eps, mean) of the background part of a zero statistic's density (IBD2 only)."""
        if s != 'ibd2':
            return 0.0, None
        return (nu.get('ibd2_zero_eps', 0.0),
                nu.get('ibd2_zero_bg_cm', ZERO_BG_CM) / self.genome_cm)

    # -- listing -----------------------------------------------------------------------------

    def p_listed(self, code, nuisance=None):
        """P(a pair of this type is listed by the tool's own rule), as fitted (section 2.3):
        1 - P(n = 0) under the count model of a degree class, else the simulated fraction."""
        e = self._entry(code)
        cm = e.get('count_model')
        if cm:
            nodes = self._nodes(self._nuis(nuisance))
            return float(sum(math.exp(lw) * (1.0 - float(self._count_cdf(cm, np.array([0.0]), nk)[0]))
                             for lw, nk in nodes))
        return float(e['p_listed'])

    def p_included(self, code, rule='', nuisance=None):
        """P(listed, and passing `rule`): rule '' (the tool's own listing only),
        '<stat> > x' or '>=' for a statistic of the profile or 'kinship' (in segment profiles
        $\\mathrm{ibd1}/4 + \\mathrm{ibd2}/2$), or 'degree<=d' (kinship above
        $2^{-(d + 3/2)}$, KING's --degree).  Computed from the normal marginal (moment-matched
        for a degree class's count model)."""
        nodes = self._nodes(self._nuis(nuisance))
        if len(nodes) > 1:
            return float(sum(math.exp(lw) * self.p_included(code, rule, nk) for lw, nk in nodes))
        p = self.p_listed(code, nuisance)
        rule = (rule or '').replace(' ', '')
        if not rule:
            return p
        m = re.match(r'^degree<=(\d+)$', rule)
        if m:
            stat, x = 'kinship', 2.0 ** -(int(m.group(1)) + 1.5)
        else:
            m = re.match(r'^([a-z0-9_]+)(>=|>)([-+0-9.eE]+)$', rule)
            if not m:
                raise ValueError('unsupported inclusion rule %r' % rule)
            stat, x = m.group(1), float(m.group(3))
        e = self._entry(code)
        cm = e.get('count_model')
        if cm and stat in (cm['length'], 'kinship'):
            return p * self._count_model_sf(e, cm, stat, x, self._nuis(nuisance))
        mu, var = self._linear_moments(code, stat, nuisance)
        return p * float(stats.norm.sf(x, mu, math.sqrt(max(var, 1e-300))))

    def _count_model_sf(self, e, cm, stat, x, nu):
        """P(length > x, or kinship > x, | listed) of a degree class with a count model, from
        the compound count-length model itself rather than a normal: the class's total
        sharing is skewed (most listed distant pairs share one short segment), so the normal
        approximation misplaces its lower tail, which is where a kinship cutoff sits.  For
        kinship, IBD2 enters at its mean (degree classes share almost no IBD2)."""
        if stat == 'kinship':
            st, mu, _ = self._gauss(e, nu)
            ibd2 = float(mu[list(st).index('ibd2')]) if 'ibd2' in st else 0.0
            y = 4.0 * (x - 0.5 * max(ibd2, 0.0))
        else:
            y = x
        g, t = self.genome_cm, cm['min_cm']
        num = den = 0.0
        for c in self._components(cm, nu):
            dist = self._comp_dist(c, nu)
            hi = int(c['mean'] + 12 * math.sqrt(c['mean'] + self._comp_extra_var(c, nu)) + 30)
            k = np.arange(1, hi + 1, dtype=float)
            sf = stats.gamma.sf(np.maximum(g * y - k * t, 0.0), c['shape_mult'] * k,
                                scale=c['scale_cm'])
            num += c['weight'] * float((dist.pmf(k) * sf).sum())
            den += c['weight'] * float(dist.sf(0.0))
        return min(max(num / max(den, 1e-300), 0.0), 1.0)

    def _linear_moments(self, code, stat, nuisance):
        e, nu = self._entry(code), self._nuis(nuisance)
        st, mu, cov = self._gauss(e, nu)
        if stat in self.stats:
            coef = {stat: 1.0}
        elif stat == 'kinship' and 'ibd1' in self.stats:
            coef = {'ibd1': 0.25, 'ibd2': 0.5}
        else:
            raise ValueError('rule statistic %r not available in library %s' % (stat, self.name))
        w = np.array([coef.get(s, 0.0) for s in st])
        mean, var = float(w @ mu), float(w @ cov @ w)
        cm = e.get('count_model')
        if cm and (stat == cm['length'] or stat == 'kinship' or stat == cm['stat']):
            # moments of the mixture, by the law of total variance over its components
            ms, vs, ws = [], [], []
            for c in self._components(cm, nu):
                lam, extra = c['mean'], self._comp_extra_var(c, nu)
                if stat == cm['stat']:
                    ms.append(lam)
                    vs.append(lam + extra)
                else:
                    a = c['shape_mult'] * c['scale_cm'] + cm['min_cm']          # mean segment
                    k = 1.0 if stat == cm['length'] else 0.25
                    ms.append(k * lam * a / self.genome_cm)
                    vs.append(k * k * (lam * c['shape_mult'] * c['scale_cm'] ** 2
                                       + (lam + extra) * a * a) / self.genome_cm ** 2)
                ws.append(c['weight'])
            ms, vs, ws = np.array(ms), np.array(vs), np.array(ws)
            mm = float(ws @ ms)
            vv = float(ws @ (vs + (ms - mm) ** 2))
            if stat == cm['stat']:
                mean, var = mm, vv
            else:
                mean, var = mean + mm, var + vv
        return mean, var

    # -- the count model of degree classes ------------------------------------------------------
    # A mixture over member types m of P_m(n) Gamma(L - n t; kappa_m n, theta_m), with the
    # stored equal weights in `loglik` and pair-specific ones from `member_loglik`.

    def _comp_extra_var(self, c, nu):
        """Variance beyond Poisson of one component: lambda^2 (1/size + Var f)."""
        lam = c['mean']
        inv = 0.0 if c['family'] == 'poisson' else 1.0 / c['size']
        vf = count_var_factor(c['member'], nu.get('ratio_fm', 1.0), self.genome_cm, self.n_chrom)
        return lam * lam * (inv + vf)

    def _comp_dist(self, c, nu):
        lam, extra = c['mean'], self._comp_extra_var(c, nu)
        if extra <= 0:
            return stats.poisson(lam)
        r = lam * lam / extra
        return stats.nbinom(r, r / (r + lam))

    def _count_cdf(self, cm, n, nu):
        n = np.asarray(n, dtype=float)
        return sum(c['weight'] * self._comp_dist(c, nu).cdf(n) for c in self._components(cm, nu))

    def _comp_length_logpdf(self, cm, c, n, ibd1):
        """log density, in ibd1 units, of the total length given n >= 1 segments."""
        g = self.genome_cm
        ex = g * ibd1 - n * cm['min_cm']
        out = np.full(np.shape(n), -np.inf)
        ok = (n >= 1) & (ex > 0)
        if ok.any():
            out[ok] = (_gamma_logpdf(ex[ok], c['shape_mult'] * n[ok], c['scale_cm'])
                       + math.log(g))
        return out

    def loglik(self, data, codes=None, nuisance=None):
        """Log likelihood of each pair under each type.

        Parameters
        ----------
        data : dict {stat: (n,) array}
            The pair statistics; NaN (or an absent key) where a pair lacks a statistic, which
            is then marginalized.  Statistics not in the profile are ignored.
        codes : sequence of codes or labels, optional
            Types to score (default all of `codes`).
        nuisance : dict, optional
            Overrides of the nuisance values.

        Returns
        -------
        (n, len(codes)) float array.  Densities are in the units of the statistics
        (counts on the counting measure), so rows compare across types.  Includes
        $\\log$ `p_listed`; a row with no statistic at all is $\\log$ `p_listed`.
        """
        codes = list(self.codes if codes is None else codes)
        nu = self._nuis(nuisance)
        X, obs = self._matrix(data)
        out = np.zeros((X.shape[0], len(codes)))
        for q, code in enumerate(codes):
            out[:, q] = self._loglik_one(self._entry(code), X, obs, nu)
        return out

    def _matrix(self, data):
        """(X, observed) of the profile's statistics, (n, len(stats)), NaN where absent."""
        n = None
        cols = {}
        for s in self.stats:
            if s in data and data[s] is not None:
                cols[s] = np.asarray(data[s], dtype=float).reshape(-1)
                n = cols[s].size if n is None else n
                if cols[s].size != n:
                    raise ValueError('statistics of different lengths')
        if n is None:
            n = len(next(iter(data.values()))) if data else 0
        X = np.column_stack([cols.get(s, np.full(n, np.nan)) for s in self.stats]) if n else \
            np.zeros((0, len(self.stats)))
        return X, ~np.isnan(X)

    def _zero_term(self, e, X, obs, idx, nu):
        """Sum of zero_logpdf terms (independent of caller quadrature nodes)."""
        zeros = e.get('zero', ())
        if not zeros:
            return None
        out = np.zeros(X.shape[0])
        for s in zeros:
            q = idx[s]
            m = obs[:, q]
            if m.any():
                eps, mu = self._zero_bg(s, nu)
                out[m] += zero_logpdf(X[m, q], self._zero_sd(s, nu), eps, mu)
        return out

    def _gauss_term(self, e, X, obs, idx, nu):
        """Normal block log density (returns None if e has no gauss block)."""
        st, mu, cov = self._gauss(e, nu)
        if not st:
            return None
        out = np.zeros(X.shape[0])
        cols = np.array([idx[s] for s in st])
        pat = obs[:, cols]
        keys = pat @ (1 << np.arange(len(st)))
        for key in np.unique(keys):
            rows = keys == key
            sel = np.array([(key >> b) & 1 for b in range(len(st))], dtype=bool)
            if not sel.any():
                continue
            out[rows] += _mvn_logpdf(X[np.ix_(rows, cols[sel])], mu[sel],
                                     cov[np.ix_(sel, sel)])
        return out

    def _loglik_one(self, e, X, obs, nu):
        n = X.shape[0]
        idx = {s: q for q, s in enumerate(self.stats)}
        z = self._zero_term(e, X, obs, idx, nu)
        nodes = self._nodes(nu)
        cm = e.get('count_model')
        if len(nodes) > 1:
            acc = None
            lp_base = 0.0 if cm else math.log(max(e['p_listed'], 1e-300))
            for lw, nk in nodes:
                cur = (self._loglik_count_model(cm, e, X, obs, idx, nk)
                       if cm else np.full(n, lp_base))
                gt = self._gauss_term(e, X, obs, idx, nk)
                if gt is not None:
                    cur = cur + gt
                cur = cur + lw
                acc = cur if acc is None else np.logaddexp(acc, cur)
            return acc + z if z is not None else acc
        out = (self._loglik_count_model(cm, e, X, obs, idx, nu)
               if cm else np.full(n, math.log(max(e['p_listed'], 1e-300))))
        if z is not None:
            out += z
        gt = self._gauss_term(e, X, obs, idx, nu)
        if gt is not None:
            out += gt
        return out

    def _loglik_count_model(self, cm, e, X, obs, idx, nu):
        lw = np.log([c['weight'] for c in cm['components']])
        return special.logsumexp(self._member_terms(cm, X, obs, idx, nu) + lw[:, None], axis=0)

    def _member_terms(self, cm, X, obs, idx, nu):
        """(M, n) log densities of the count model's components (one per member type),
        without their weights, with the count or the length marginalized where absent and
        $\\log(1 - P_m(0))$ for a row with neither."""
        qn, ql = idx[cm['stat']], idx[cm['length']]
        has_n, has_l = obs[:, qn], obs[:, ql]
        comps = self._components(cm, nu)
        params = [(c['mean'], self._comp_extra_var(c, nu)) for c in comps]
        out = np.zeros((len(comps), X.shape[0]))
        both = has_n & has_l
        if both.any():
            nn, ll = np.rint(X[both, qn]), X[both, ql]
            gk1 = special.gammaln(np.maximum(nn, 0.0) + 1.0)
            zero = (nn == 0) & (ll <= 0)
            has_zero = bool(zero.any())
            v = np.empty((len(comps), nn.size), dtype=float)
            for qi, (c, (lam, extra)) in enumerate(zip(comps, params)):
                v[qi] = (_count_logpmf(nn, lam, extra, gammaln_k1=gk1)
                         + self._comp_length_logpdf(cm, c, nn, ll))
                if has_zero:
                    v[qi, zero] = _count_logpmf0(lam, extra)
            out[:, both] = v
        only_n = has_n & ~has_l
        if only_n.any():
            nn = np.rint(X[only_n, qn])
            gk1 = special.gammaln(np.maximum(nn, 0.0) + 1.0)
            v = np.empty((len(comps), nn.size), dtype=float)
            for qi, (lam, extra) in enumerate(params):
                v[qi] = _count_logpmf(nn, lam, extra, gammaln_k1=gk1)
            out[:, only_n] = v
        only_l = has_l & ~has_n
        if only_l.any():
            ll = X[only_l, ql]
            hi = max(int(lam + 12 * math.sqrt(lam + extra) + 30) for lam, extra in params)
            ks = np.arange(1, hi + 1, dtype=float)
            gk1_k = special.gammaln(ks + 1.0)
            kk = np.broadcast_to(ks, (ll.size, ks.size))
            lb = np.broadcast_to(ll[:, None], (ll.size, ks.size))
            zero = ll <= 0
            has_zero = bool(zero.any())
            v = np.empty((len(comps), ll.size), dtype=float)
            for qi, (c, (lam, extra)) in enumerate(zip(comps, params)):
                lpmf_k = _count_logpmf(ks, lam, extra, gammaln_k1=gk1_k)
                v[qi] = special.logsumexp(lpmf_k[None, :] + self._comp_length_logpdf(cm, c, kk, lb),
                                          axis=1)
                if has_zero:
                    v[qi, zero] = _count_logpmf0(lam, extra)
            out[:, only_l] = v
        none = ~has_n & ~has_l
        if none.any():
            out[:, none] = np.array([_count_log_sf0(lam, extra)
                                     for lam, extra in params])[:, None]
        return out

    def members(self, code):
        """The member types of a type's density: for a degree class with a count model, the
        canonical codes of its components in order; otherwise the type itself (one density
        for every member)."""
        e = self._entry(code)
        cm = e.get('count_model')
        if cm:
            return tuple(c['member'] for c in cm['components'])
        return (e['code'],)

    def member_loglik(self, data, code, nuisance=None):
        """Log likelihood of each pair under each member type of a type (`members`).

        For a degree class with a count model, column m is the class's density with its
        mixture over members replaced by member m alone, so that
        `loglik(code)` $= \\log \\sum_m w_m \\exp(\\text{column}_m)$ with the stored weights
        $w_m$; `pairs.loglik_matrix` mixes the columns with pair-specific weights instead.
        For any other type, one column equal to `loglik(code)`.

        Returns (members, (n, M) float array)."""
        e = self._entry(code)
        cm = e.get('count_model')
        if not cm:
            return self.members(code), self.loglik(data, [code], nuisance)
        nu = self._nuis(nuisance)
        X, obs = self._matrix(data)
        idx = {s: q for q, s in enumerate(self.stats)}
        z = self._zero_term(e, X, obs, idx, nu)
        has_gauss = bool(e.get('gauss'))
        acc = None
        for lw, nk in self._nodes(nu):
            mt = self._member_terms(cm, X, obs, idx, nk)
            if has_gauss:
                gt = self._gauss_term(e, X, obs, idx, nk)
                if gt is not None:
                    mt = mt + gt[None, :]
            if lw != 0.0:
                mt = mt + lw
            acc = mt if acc is None else np.logaddexp(acc, mt)
        if z is not None:
            acc = acc + z[None, :]
        return self.members(code), acc.T

    # -- probability integral transforms ------------------------------------------------------

    def pit(self, data, code, *, rng=None, nuisance=None, floor=False):
        """Probability integral transforms of pairs of one true type (all statistics present),
        by the Rosenblatt transform: each statistic's CDF given the ones before it in the
        normal block (randomized for counts), the count model's count (conditional on being
        listed) and length given the count (the mixture over components weighted by
        $P(m \\mid n)$).  Under the model each column is uniform.  Statistics the type
        predicts to be zero and statistics whose simulated spread is below the SD floor are
        skipped.  The SD floors (a real-data safeguard) are left out unless `floor`.
        Returns {stat: (n,) array}."""
        rng = np.random.default_rng(0) if rng is None else rng
        e, nu = self._entry(code), self._nuis(nuisance)
        out = {}
        cm = e.get('count_model')
        if cm:
            nn = np.rint(np.asarray(data[cm['stat']], dtype=float))
            ll = np.asarray(data[cm['length']], dtype=float)
            f0 = self._count_cdf(cm, 0.0, nu)
            lo = (self._count_cdf(cm, nn - 1, nu) - f0) / (1 - f0)
            hi = (self._count_cdf(cm, nn, nu) - f0) / (1 - f0)
            out[cm['stat']] = lo + rng.random(nn.size) * (hi - lo)
            comps = self._components(cm, nu)
            lw = np.array([math.log(c['weight']) + self._comp_dist(c, nu).logpmf(nn)
                           for c in comps])
            post = np.exp(lw - special.logsumexp(lw, axis=0))
            ex = self.genome_cm * ll - nn * cm['min_cm']
            cdf = np.array([stats.gamma.cdf(ex, c['shape_mult'] * np.maximum(nn, 1),
                                            scale=c['scale_cm']) for c in comps])
            out[cm['length']] = (post * cdf).sum(axis=0)
        st, mu, cov = self._gauss(e, nu, floor=floor)
        skip = set(e.get('degenerate', ()))
        keep = [q for q, s in enumerate(st) if s not in skip]   # condition on spread stats only
        st, mu, cov = tuple(st[q] for q in keep), mu[keep], cov[np.ix_(keep, keep)]
        for q, s in enumerate(st):
            x = np.asarray(data[s], dtype=float)
            prev = list(range(q))
            if prev:
                s12 = cov[q, prev]
                s22 = cov[np.ix_(prev, prev)]
                w = np.linalg.solve(s22, s12)
                xp = np.column_stack([np.asarray(data[st[p]], dtype=float) for p in prev])
                m = mu[q] + (xp - mu[prev]) @ w
                sd = math.sqrt(max(cov[q, q] - s12 @ w, 1e-300))
            else:
                m, sd = np.full(x.size, mu[q]), math.sqrt(cov[q, q])
            if s in skip:
                continue
            if s in COUNT_STATS:
                lo = stats.norm.cdf(x - 0.5, m, sd)
                hi = stats.norm.cdf(x + 0.5, m, sd)
                out[s] = lo + rng.random(x.size) * (hi - lo)
            else:
                out[s] = stats.norm.cdf(x, m, sd)
        return out


# ---- fitting (used by the generator) --------------------------------------------------------

def _weighted_cov(x, mean, w):
    d = x - mean
    return (d * w[:, None]).T @ d / w.sum()


def fit_profile(name, data, codes, *, members, provenance, profile, nuisance, sd_floor,
                min_cm=0.0, realized=None, listed=None, unrelated=None):
    """Fit a library from simulated pairs (the generator's step; no popstatgensim needed).

    Parameters
    ----------
    name : 'segments', 'king_seg' or 'king_kin'
    data : dict {stat: (n,) array} of training pairs (zeros where a pair has no segments)
    codes : (n,) canonical code of each pair's true type (members of degree classes too)
    members : dict {library code: [member codes]}; explicit types map to themselves, a
        degree class to its equally weighted members
    provenance, profile, nuisance, sd_floor : stored as given (nuisance values that are
        fitted here are filled in)
    min_cm : segment threshold (segments)
    realized : dict {stat: (n,) array} of realized relatedness (king_kin: 'kinship' and
        'ibd0' from exact segments)
    listed : (n,) bool, whether the tool listed each pair (default all)
    unrelated : dict {stat: array} of unrelated pairs (king_kin: fits the bias and the
        IBS0 scale, and the 'UN' type)

    Returns the library as a dict (the JSON content), without checks.
    """
    codes = np.asarray(codes)
    stats_all = PROFILE_STATS[name]
    n = codes.size
    listed = np.ones(n, dtype=bool) if listed is None else np.asarray(listed, dtype=bool)
    X = {s: np.asarray(data[s], dtype=float) for s in stats_all}
    nuisance = dict(nuisance)
    if name == 'king_kin':
        un = {s: np.asarray(unrelated[s], dtype=float) for s in ('kinship', 'ibs0')}
        nuisance['kinship_bias'] = float(np.mean(un['kinship']))
        nuisance['ibs0_scale'] = float(np.mean(un['ibs0']))
    out_types = {}
    genome_cm = float(provenance['genome_cm'])
    for lib_code, mem in members.items():
        mem = list(mem)
        sel = np.isin(codes, mem)
        if not sel.any():
            continue
        # equal weight per member type
        w = np.zeros(n)
        for m in mem:
            k = (codes == m)
            if k.any():
                w[k] = 1.0 / k.sum()
        w = w[sel]
        lis = listed[sel]
        t = T.get_type(lib_code)
        k = theory_k(lib_code)
        e = {'code': lib_code, 'label': t.label, 'degree': t.degree, 'k': list(k),
             'members': mem if mem != [lib_code] else None,
             'n_fit': int(sel.sum()), 'n_listed': int(lis.sum()),
             'p_listed': float((np.sum(w * lis) + 0.5 / sel.sum()) / (w.sum() + 1.0 / sel.sum()))}
        ws = w[lis]
        xs = {s: X[s][sel][lis] for s in stats_all}
        zero = []
        if name in ('segments', 'king_seg') and k[2] == 0:
            zero.append('ibd2')
        if name == 'king_kin' and k[0] == 0:
            zero.append('ibs0')
        e['sim'] = {'mean': {s: float(np.average(xs[s], weights=ws)) for s in stats_all},
                    'sd': {s: float(math.sqrt(np.average((xs[s] - np.average(xs[s], weights=ws)) ** 2,
                                                         weights=ws))) for s in stats_all}}
        theory = {}
        for s in stats_all:
            theory[s] = theory_mean(lib_code, s, kinship_bias=nuisance.get('kinship_bias', 0.0),
                                    ibs0_scale=nuisance.get('ibs0_scale'))
        if 'n_seg_merged' in stats_all:
            if t.explicit:
                theory['n_seg_merged'] = ersa_count(lib_code, genome_cm, provenance['n_chrom'], min_cm)
            else:
                v = [ersa_count(m, genome_cm, provenance['n_chrom'], min_cm) for m in mem]
                theory['n_seg_merged'] = float(np.mean(v))
        e['theory'] = theory
        gstats = [s for s in stats_all if s not in zero]
        if name == 'segments' and not t.explicit:
            # degree class: an equal mixture over member types of a Poisson / negative
            # binomial count and a gamma excess length
            comps = []
            for m in mem:
                km = codes[sel] == m
                if not km.any():
                    continue
                nall = X['n_seg_merged'][sel][km]
                lam, var = float(nall.mean()), float(nall.var())
                lk = km[lis]
                nn, ll = xs['n_seg_merged'][lk], xs['ibd1'][lk] * genome_cm
                pos = nn >= 1
                ex = ll[pos] - nn[pos] * min_cm
                kt = float(ex.sum() / nn[pos].sum())                     # kappa * theta
                kt2 = float(np.mean((ex - kt * nn[pos]) ** 2 / nn[pos]))   # kappa * theta^2
                theta = kt2 / kt
                comps.append({'member': m, 'weight': None, 'mean': lam,
                              'family': 'poisson' if var <= lam else 'negbin',
                              'size': None if var <= lam else lam ** 2 / (var - lam),
                              'shape_mult': kt / theta, 'scale_cm': theta, 'n_fit': int(km.sum())})
            for c in comps:
                c['weight'] = 1.0 / len(comps)
            cm = {'stat': 'n_seg_merged', 'length': 'ibd1', 'min_cm': float(min_cm),
                  'components': comps}
            e['count_model'] = cm
            e['gauss'] = None
            e['zero'] = zero
            e['degenerate'] = []
            out_types[lib_code] = e
            continue
        mean = []
        source = []
        for s in gstats:
            if name == 'segments' and s in ('ibd1', 'ibd2'):
                mean.append(theory[s])
                source.append('theory')
            elif name == 'king_kin':
                mean.append(theory[s])
                source.append('theory')
            else:
                mean.append(e['sim']['mean'][s])
                source.append('fit')
        mean = np.array(mean)
        xm = np.column_stack([xs[s] for s in gstats])
        g = {'stats': gstats, 'mean': mean.tolist(), 'mean_source': source}
        if name == 'king_kin':
            rk = np.asarray(realized['kinship'], dtype=float)[sel][lis]
            r0 = np.asarray(realized['ibd0'], dtype=float)[sel][lis]
            rz = {'kinship': rk, 'ibs0': nuisance['ibs0_scale'] * r0}
            rm = np.column_stack([rz[s] for s in gstats])
            c_real = _weighted_cov(rm, np.average(rm, axis=0, weights=ws), ws)
            # the total spread around the theory mean, split into the realized part and the
            # estimation noise (everything else, kept positive semidefinite)
            c_tot = _weighted_cov(xm, mean, ws)
            c_noise = c_tot - c_real
            ev, evec = np.linalg.eigh(c_noise)
            c_noise = (evec * np.maximum(ev, 0.0)) @ evec.T
            g['cov_realized'] = c_real.tolist()
            g['cov_noise'] = c_noise.tolist()
        else:
            g['cov'] = _weighted_cov(xm, mean, ws).tolist()
        e['gauss'] = g
        e['zero'] = zero
        # spread below the real-data floor: the floor governs, no PIT is taken
        e['degenerate'] = [s for s in gstats if e['sim']['sd'][s] < sd_floor.get(s, 1e-6)]
        e['count_model'] = None
        out_types[lib_code] = e
    if name == 'king_kin' and unrelated is not None:
        xm = np.column_stack([un['kinship'], un['ibs0']])
        mean = np.array([nuisance['kinship_bias'], nuisance['ibs0_scale']])
        c_noise = np.cov(xm.T)
        out_types['UN'] = {
            'code': 'UN', 'label': 'UN', 'degree': None, 'k': [1.0, 0.0, 0.0], 'members': None,
            'n_fit': int(xm.shape[0]), 'n_listed': int(xm.shape[0]), 'p_listed': 1.0,
            'sim': {'mean': {'kinship': float(xm[:, 0].mean()), 'ibs0': float(xm[:, 1].mean())},
                    'sd': {'kinship': float(xm[:, 0].std()), 'ibs0': float(xm[:, 1].std())}},
            'theory': {'kinship': nuisance['kinship_bias'], 'ibs0': nuisance['ibs0_scale']},
            'gauss': {'stats': ['kinship', 'ibs0'], 'mean': mean.tolist(),
                      'mean_source': ['theory', 'theory'],
                      'cov_realized': [[0.0, 0.0], [0.0, 0.0]], 'cov_noise': c_noise.tolist()},
            'zero': [], 'degenerate': [], 'count_model': None}
    # twins and duplicates cannot be simulated by meiosis: theory means, spread from the floors
    tw = {'segments': {'ibd1': 0.0, 'ibd2': 1.0, 'n_seg_merged': float(provenance['n_chrom'])},
          'king_seg': {'ibd1': 0.0, 'ibd2': 1.0},
          'king_kin': {'kinship': 0.5}}[name]
    out_types['u0v0a1'] = {
        'code': 'u0v0a1', 'label': 'TW', 'degree': 0, 'k': [0.0, 0.0, 1.0], 'members': None,
        'n_fit': 0, 'n_listed': 0, 'p_listed': 1.0, 'sim': None, 'source': 'theory only',
        'theory': dict(tw, **({'ibs0': 0.0} if name == 'king_kin' else {})),
        'gauss': ({'stats': list(tw), 'mean': list(tw.values()),
                   'mean_source': ['theory'] * len(tw)} |
                  ({'cov_realized': [[0.0]], 'cov_noise': [[0.0]]} if name == 'king_kin'
                   else {'cov': np.zeros((len(tw), len(tw))).tolist()})),
        'zero': ['ibs0'] if name == 'king_kin' else [], 'degenerate': list(tw),
        'count_model': None}
    return {'format': FORMAT, 'name': name, 'profile': dict(profile), 'stats': list(stats_all),
            'nuisance': nuisance, 'sd_floor': dict(sd_floor), 'provenance': dict(provenance),
            'types': out_types}


def pit(lib, data, codes, *, rng=None, nuisance=None, balance=True):
    """PITs of held-out pairs: {library code: {stat: array}} for each type in the library
    that has listed pairs, using `Library.pit` (pairs of degree-class members are scored under
    their class).  `codes` are the pairs' canonical codes; pairs whose type the library lacks
    are ignored.  `data` must hold only listed pairs; `nuisance` overrides nuisance values
    (sample-level ones such as KING's bias and IBS0 scale, estimated in the held-out sample).
    A degree class is an equal mixture of its members, so with `balance` its held-out pairs
    are subsampled to equal numbers per member before the transform."""
    rng = np.random.default_rng(1) if rng is None else rng
    codes = np.asarray(codes)
    out = {}
    for c in lib.codes:
        e = lib.entry(c)
        mem = e.get('members') or [c]
        sel = np.isin(codes, mem)
        if not sel.any():
            continue
        if balance and len(mem) > 1:
            groups = [np.flatnonzero(codes == m) for m in mem]
            groups = [g for g in groups if g.size]
            k = min(g.size for g in groups)
            sel = np.zeros(codes.size, dtype=bool)
            for g in groups:
                sel[rng.choice(g, size=k, replace=False)] = True
        out[c] = lib.pit({s: np.asarray(v)[sel] for s, v in data.items()}, c, rng=rng,
                         nuisance=nuisance)
    return out
