"""The Gaussian birth-year model of pedImpute, pair form (design section 2.4; S3 section 4.3).

Model.  Each couple has a center (the mean birth year of its children); a child's birth year
is the center plus spacing noise $S \\sim \\mathcal N(0, \\sigma_S^2)$; the center is each
parent's birth year plus a generation interval $G \\sim \\mathcal N(\\mu_G^{\\text{sex}},
\\sigma_G^2)$ ($\\mu_f$ for a mother, $\\mu_m$ for a father).  So a child is $G + S$ years
younger than a parent, full siblings differ by $S - S'$, and half siblings through one parent
by $G - G' + S - S'$.  This is popstatgensim's `BirthYearModel` (same parameter meanings).

The pair form.  For a type $R = (u, v, a)$ read from $i$'s side, $\\Delta = b_j - b_i$ is a
sum of steps down from the common ancestor(s).  With the step of a parent of sex $s$ being
$G_s + S$:

* full collateral ($a = 2$, $u, v \\ge 1$): from the couple's center, one $S$ on each side and
  $u - 1$ and $v - 1$ further steps; variance $2\\sigma_S^2 + (u + v - 2)(\\sigma_G^2 +
  \\sigma_S^2)$;
* half collateral ($a = 1$, $u, v \\ge 1$): one step from the shared parent on each side (its
  sex cancels in the mean) and $u - 1$, $v - 1$ further steps; variance
  $(u + v)(\\sigma_G^2 + \\sigma_S^2)$;
* lineal ($v = 0$: $j$ is the ancestor): $u$ steps, the first of $j$'s sex; and the reverse.

Sexes along the path that are not known (everything but the two people's own) are averaged:
the number of fathers among $m$ unknown steps is Binomial$(m, 1/2)$, so $g_R$ is a finite
mixture of normals.  Parent and child are at least `min_parent_age` apart (the normal is
truncated there).  Twins differ by zero.  Double first cousins use the first-cousin form.  A
degree class mixes its member types with weights $N_R$ (`priors.n_relatives`), and each
member's own density is available too (`pairs.member_log_weights` uses them).  Each pair
adds the rounding variance of its two recorded years (`rounding_var`, 1/6 for two years of
birth) and the people's `birth_year_sd`.

Skewed interval (`AgeParams.late_weight`, `late_shift`).  Real parents' ages at a birth are
right-skewed, so $G$ may be a two-part normal mixture: with probability $1 - w$ the early part
$\\mathcal N(\\mu_s - w d, \\sigma_G^2)$, with probability $w$ the late part $d$ years later; the
mean stays $\\mu_s$ and the variance is $\\sigma_G^2 + w(1 - w)d^2$.  The parts share one SD and
differ only in mean, so every form above stays a finite normal mixture (one Binomial$(n, w)$ count
of late parts per side of a path with $n$ interval steps), and in the joint form a part is one
more affine bit beside the mirror images, on one Cholesky factor (`joint_log_density`).  The
default $w = 0$ is the Gaussian model, unchanged.

Missing ages.  When one age is missing $g_R$ is averaged over the cohort's birth-year
distribution $h$ for the missing person; when both are, over $h \\times h$ (the $W_R$ of the
design).  This is where the recruitment design enters.

Recruitment and estimation.  For type posteriors with known ages the recruitment cancels.
When age parameters are estimated from sampled pairs, it does not: a 30-year window keeps
only parent-offspring pairs less than 30 years apart.  `Ages.log_density_window` gives the
density of $\\Delta$ given $b_i$ and that $b_j$ lies in the recruitment window, which
`learn` maximizes; it reads a parent-offspring pair from the parent's side, since the
child's year given the parent's does not depend on the cohort's distribution of birth years.

Known participation (`Participation`).  A flat window is not enough when eligibility is on age
at a visit and participation varies with that age (UK Biobank: aged 40-69 on the visit date,
participation about 3% at 40-44 and 9% at 60 and over).  Given $b_i$, the sampled relative $j$
with visit year $v_j$ has $b_j$ with density proportional to $g_R(b_j - b_i)\\, w(v_j - b_j)$,
$w$ the relative participation by age at the visit, zero outside the eligible ages:
`log_window_mass` then integrates $g_R$ against $w$, band by band (`log_density_window` omits
the factor $w(v_j - b_j)$ itself, free of the age parameters).  The visit date enters per
pair; rows without one keep the flat window.  The factor cancels between types for posteriors
with known ages, so it matters only where age parameters are learned.  The participation is a
known (user) input, not fitted.

The joint form (layer 3).  On a whole pedigree hypothesis the same model is one Gaussian over
the birth years of everyone in it, with the latent people and the couples' centers integrated
out (`joint_log_density`).  Founders have a flat density, so the result is a density of the
differences between the sampled people's years, the joint counterpart of $g_R$: for two
people related by one path it is the Gaussian part of $g_R$ for the path's sexes.  A sampled
person whose year is missing has it drawn from a normal with the cohort's mean and variance (a
Gaussian stand-in for the average over $h$ of the pair form).

Public names: AgeParams, Participation, Ages, gap_components, joint_log_density.
"""
import ctypes
import itertools
import math
import os
import threading
from dataclasses import dataclass, replace

import numpy as np
from scipy import linalg, special, stats

from .. import build as _build
from . import priors as P
from . import types as T

__all__ = ['AgeParams', 'Participation', 'Ages', 'gap_components', 'joint_log_density',
           'MAX_EXACT_IMAGES', 'MAX_EXACT_PARTS']

_SEXES = (0, 1, -1)       # female, male, unknown (schema coding)
_INT_DELTA_MAX = 120
_INT_DELTAS = np.arange(-_INT_DELTA_MAX, _INT_DELTA_MAX + 1, dtype=float)
_INT_ZEROS = np.zeros(_INT_DELTAS.size, dtype=float)
_LOGPDF_CHUNK = 4096


@dataclass(frozen=True)
class AgeParams:
    """Parameters of the birth-year model (years).

    mean_mother, mean_father   mean generation interval of a mother and of a father
    sd_interval                SD of a parent's age at the couple's center
    sd_spacing                 SD of a child's birth around the couple's center
    min_parent_age             parent and child are at least this far apart
    rounding_var               variance added to every pair's difference (two years of birth
                               rounded down: 2/12)
    late_weight, late_shift    right skew of the generation interval (module notes, "Skewed
                               interval"): a parent's age at the couple's center is a two-part
                               normal mixture, the late part (probability late_weight) late_shift
                               years after the early one, each with SD sd_interval, the mixture
                               mean still mean_mother / mean_father.  0, 0 (default): Gaussian.
    """
    mean_mother: float = 27.3
    mean_father: float = 30.8
    sd_interval: float = 4.5
    sd_spacing: float = 3.0
    min_parent_age: float = 13.0
    rounding_var: float = 1.0 / 6.0
    late_weight: float = 0.0
    late_shift: float = 0.0

    def __post_init__(self):
        if not (0.0 <= self.late_weight < 1.0):
            raise ValueError('AgeParams: late_weight must be in [0, 1)')
        if not (self.late_shift >= 0.0 and math.isfinite(self.late_shift)):
            raise ValueError('AgeParams: late_shift must be finite and >= 0')

    @classmethod
    def default(cls, **overrides):
        v = P.default_values()
        kw = {f: v[f] for f in ('mean_mother', 'mean_father', 'sd_interval', 'sd_spacing',
                                'min_parent_age')}
        kw.update(overrides)
        return cls(**kw)

    def mean(self, sex):
        """Generation interval of a parent of this sex (0 mother, 1 father)."""
        return self.mean_father if sex == 1 else self.mean_mother

    @property
    def step_var(self):
        """Within-part variance of one step (a parent's age at a child's birth)."""
        return self.sd_interval ** 2 + self.sd_spacing ** 2

    @property
    def skewed(self):
        return self.late_weight > 0.0 and self.late_shift > 0.0

    def interval_parts(self):
        """[(weight, offset)] of the interval mixture around the sex's mean: early part at
        $-w d$, late part at $(1 - w) d$ (one part, offset 0, when not skewed)."""
        if not self.skewed:
            return [(1.0, 0.0)]
        w, d = self.late_weight, self.late_shift
        return [(1.0 - w, -w * d), (w, (1.0 - w) * d)]

    @property
    def sd_interval_total(self):
        """SD of a parent's age at the couple's center (mixture SD)."""
        w, d = (self.late_weight, self.late_shift) if self.skewed else (0.0, 0.0)
        return math.sqrt(self.sd_interval ** 2 + w * (1.0 - w) * d * d)

    def to_dict(self):
        return {'mean_mother': self.mean_mother, 'mean_father': self.mean_father,
                'sd_interval': self.sd_interval, 'sd_spacing': self.sd_spacing,
                'min_parent_age': self.min_parent_age, 'rounding_var': self.rounding_var,
                'late_weight': self.late_weight, 'late_shift': self.late_shift}

    def replace(self, **kw):
        return replace(self, **kw)


@dataclass(frozen=True)
class Participation:
    """Known participation of the sampled people by age at their visit (module notes).

    edges     ascending ages (years) bounding the bands [edges[k], edges[k + 1])
    weights   relative participation in each band (only ratios matter; zero outside the
              bands, i.e. not eligible)
    source    where the values come from (free text, kept in the outputs)
    """
    edges: tuple
    weights: tuple
    source: str = ''

    def __post_init__(self):
        e = tuple(float(x) for x in self.edges)
        w = tuple(float(x) for x in self.weights)
        if len(e) != len(w) + 1 or len(w) < 1:
            raise ValueError('Participation: need len(edges) == len(weights) + 1 >= 2')
        if any(b <= a for a, b in zip(e[:-1], e[1:])):
            raise ValueError('Participation: edges must be strictly ascending')
        if any(not math.isfinite(x) or x < 0 for x in w) or max(w) <= 0:
            raise ValueError('Participation: weights must be finite, nonnegative, not all zero')
        object.__setattr__(self, 'edges', e)
        object.__setattr__(self, 'weights', w)

    @classmethod
    def from_dict(cls, d):
        """From {'age_edges': [...], 'weights': [...], 'source': str} (or an instance)."""
        if isinstance(d, cls):
            return d
        return cls(edges=tuple(d['age_edges']), weights=tuple(d['weights']),
                   source=str(d.get('source', '')))

    def to_dict(self):
        return {'age_edges': list(self.edges), 'weights': list(self.weights),
                'source': self.source}

    def weight_at(self, age):
        """Relative participation at ages (array); zero outside the bands."""
        age = np.asarray(age, dtype=float)
        k = np.searchsorted(np.asarray(self.edges), age, side='right') - 1
        ok = (k >= 0) & (k < len(self.weights))
        return np.where(ok, np.asarray(self.weights)[np.clip(k, 0, len(self.weights) - 1)], 0.0)


def _interval_mass(l, h, m, sd, sgn, a_min):
    """Mass on [l, h] of one normal component (mean m, SD sd), truncated at the minimum
    parent age when sgn is +1 or -1 (as in `Ages.components`), per row."""
    z = 1.0
    if sgn == 1:
        l = np.maximum(l, a_min)
        z = special.ndtr((m - a_min) / sd)
    elif sgn == -1:
        h = np.minimum(h, -a_min)
        z = special.ndtr((-a_min - m) / sd)
    zh = (h - m) / sd
    zl = (l - m) / sd
    # Use upper-tail symmetry ndtr(-zl) - ndtr(-zh) when both endpoints are positive
    # to avoid 1 - 1 catastrophic cancellation in the far right tail.
    pos = (zl > 0.0) & (zh > 0.0)
    a1 = np.where(pos, -zl, zh)
    a2 = np.where(pos, -zh, zl)
    pm = np.clip(special.ndtr(a1) - special.ndtr(a2), 0.0, None)
    return pm / np.maximum(z, 1e-300)


def _binom_steps(m, ap):
    """[(weight, mean)] of the sum of the means of m steps with unknown sexes."""
    if m <= 0:
        return [(1.0, 0.0)]
    return [(math.comb(m, f) * 0.5 ** m, f * ap.mean_father + (m - f) * ap.mean_mother)
            for f in range(m + 1)]


def _end_steps(sex, ap):
    """[(weight, mean)] of one step from a parent of known (0, 1) or unknown (-1) sex."""
    if sex in (0, 1):
        return [(1.0, ap.mean(sex))]
    return [(0.5, ap.mean_mother), (0.5, ap.mean_father)]


def _skew_steps(n_i, n_j, ap):
    """[(weight, shift)] of the skew part of $\\Delta$ for n_i interval steps on i's side
    (subtracted) and n_j on j's side (added): the number of late parts on each side is
    Binomial(n, late_weight), each late part adding late_shift and the whole centered."""
    if not ap.skewed or n_i + n_j == 0:
        return [(1.0, 0.0)]
    w, d = ap.late_weight, ap.late_shift
    pi = [(math.comb(n_i, k) * w ** k * (1.0 - w) ** (n_i - k), k) for k in range(n_i + 1)]
    pj = [(math.comb(n_j, k) * w ** k * (1.0 - w) ** (n_j - k), k) for k in range(n_j + 1)]
    out = {}
    for wi, ki in pi:
        for wj, kj in pj:
            sh = ((kj - n_j * w) - (ki - n_i * w)) * d
            key = round(sh, 9)
            out[key] = out.get(key, 0.0) + wi * wj
    return [(wt, sh) for sh, wt in out.items()]


def _with_skew(comps, n_i, n_j, ap):
    """Convolve components [(weight, mean, var)] with the skew part (`_skew_steps`)."""
    sk = _skew_steps(n_i, n_j, ap)
    if len(sk) == 1:
        return comps
    return [(w * ws, m + sh, v) for w, m, v in comps for ws, sh in sk]


def gap_components(code, ap, sex_i=-1, sex_j=-1):
    """Mixture components [(weight, mean, var)] of $\\Delta = b_j - b_i$ under an explicit type
    (u, v, a), without rounding, truncation or degree-class mixing.  Sexes are the schema's
    int codes (0 female, 1 male, -1 unknown).  With a skewed interval (`AgeParams.late_weight`)
    every interval step is itself a two-part mixture (`_skew_steps`)."""
    if not ap.skewed:
        return _gap_components_gauss(code, ap, sex_i, sex_j, skew=False)
    return _merge_keep(_gap_components_gauss(code, ap, sex_i, sex_j, skew=True))


def _gap_components_gauss(code, ap, sex_i, sex_j, skew):
    u, v, a = T.parse_code(code)
    sv = ap.step_var
    if (u, v) == (0, 0):
        return [(1.0, 0.0, 0.0)]
    if a == 4:                                        # double first cousins: 1C form
        u, v, a = 2, 2, 2
    if v == 0:                                        # j is i's ancestor
        out = []
        for w1, m1 in _end_steps(sex_j, ap):
            for w2, m2 in _binom_steps(u - 1, ap):
                out.append((w1 * w2, -(m1 + m2), u * sv))
        return _with_skew(out, u, 0, ap) if skew else out
    if u == 0:                                        # i is j's ancestor
        out = []
        for w1, m1 in _end_steps(sex_i, ap):
            for w2, m2 in _binom_steps(v - 1, ap):
                out.append((w1 * w2, m1 + m2, v * sv))
        return _with_skew(out, 0, v, ap) if skew else out
    var = (2.0 * ap.sd_spacing ** 2 + (u + v - 2) * sv) if a == 2 else (u + v) * sv
    out = []
    for wi, mi in _binom_steps(u - 1, ap):
        for wj, mj in _binom_steps(v - 1, ap):
            out.append((wi * wj, mj - mi, var))
    if not skew:
        return out
    return _with_skew(out, u - 1, v - 1, ap) if a == 2 else _with_skew(out, u, v, ap)


def _merge_keep(comps):
    """Merge components with equal (mean, var), keeping the first-seen order."""
    d = {}
    for w, m, v in comps:
        key = (round(m, 9), round(v, 9))
        if key in d:
            d[key][0] += w
        else:
            d[key] = [w, m, v]
    return [tuple(x) for x in d.values()]


def _member_or_type(code):
    """The `types.RelType` of a code, or None for a code 'u{u}v{v}a{a}' outside the type
    space (a member of a degree class, `priors.degree_members`); KeyError otherwise."""
    try:
        return T.get_type(code)
    except KeyError:
        try:
            T.parse_code(code)
        except ValueError:
            raise KeyError('unknown relationship type %r' % (code,)) from None
        return None


def _merge(comps):
    """Merge components with equal (mean, var)."""
    d = {}
    for w, m, v in comps:
        key = (round(m, 9), round(v, 9))
        d[key] = d.get(key, 0.0) + w
    return [(w, m, v) for (m, v), w in d.items()]


_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


class Ages:
    """The pair form of the birth-year model for one set of parameters and family model.

    `log_density(code, delta, sex_i, sex_j, extra_var)` is $\\log g_R(\\Delta)$ per pair,
    vectorized; NaN deltas are handled by `log_density_pairs` (with the cohort's birth-year
    distribution).  Codes may be explicit, 'deg{d}', labels, or a member 'u{u}v{v}a{a}' of a
    degree class outside the type space (unknown sexes along its path, as in its class, so
    that $N_d\\, g_d = \\sum_m N_m\\, g_m$ over `priors.degree_members(d)`); 'UN' and 'CX' raise.
    """

    def __init__(self, params=None, family=None):
        self.params = AgeParams.default() if params is None else params
        self.family = P.FamilyModel.default() if family is None else family
        self._cache = {}
        self._tbl_cache = {}

    def _int_table(self, key, a, b):
        tk = (key, a, b)
        tbl = self._tbl_cache.get(tk)
        if tbl is None:
            tbl = self._logpdf_comps(self.components(key, a, b), _INT_DELTAS, _INT_ZEROS)
            self._tbl_cache[tk] = tbl
        return tbl

    # -- components ---------------------------------------------------------------------

    def components(self, code, sex_i=-1, sex_j=-1):
        """(weights, means, vars, po_sign) arrays of the mixture for a code and sexes;
        po_sign is +1 where $\\Delta$ must be at least min_parent_age, -1 where at most
        minus it, 0 for no truncation."""
        key = (code, sex_i, sex_j)
        if key in self._cache:
            return self._cache[key]
        ap = self.params
        t = _member_or_type(code)
        if t is None:                     # a degree-class member outside the type space
            comps = [(w, m, v, 0) for w, m, v in gap_components(code, ap, -1, -1)]
        elif t.explicit:
            comps = [(w, m, v, self._po_sign(t)) for w, m, v in
                     gap_components(t.code, ap, sex_i, sex_j)]
        elif T.is_degree_class(t.code):
            mem = P.degree_members(t.degree)
            nr = np.array([P.n_relatives(c, self.family) for c in mem])
            nr = nr / nr.sum()
            comps = []
            for c, wr in zip(mem, nr):
                comps += [(wr * w, m, v, 0) for w, m, v in gap_components(c, ap, -1, -1)]
        else:
            raise ValueError('no age model for %r' % code)
        if all(c[3] == 0 for c in comps):
            comps = [(w, m, v, 0) for w, m, v in _merge([c[:3] for c in comps])]
        out = tuple(np.array(x, dtype=float) for x in zip(*comps))
        self._cache[key] = out
        return out

    @staticmethod
    def _po_sign(t):
        if (t.u, t.v) == (0, 1):
            return 1                  # j is i's child: b_j - b_i >= min age
        if (t.u, t.v) == (1, 0):
            return -1
        return 0

    # -- densities ----------------------------------------------------------------------

    def _logpdf_comps(self, comps, delta, extra_var, *, chunk=_LOGPDF_CHUNK):
        """log density of delta (n,) under the mixture, extra_var (n,) added; truncated
        parent-offspring components renormalized.  Evaluated in chunks to bound transient
        memory (< 35 MB even on large skewed mixtures and continuous birth dates)."""
        w, m, v, sgn = comps
        delta = np.asarray(delta, dtype=float)
        n = delta.size
        if n == 0:
            return np.empty(0, dtype=float)
        ev = np.broadcast_to(np.asarray(extra_var, dtype=float), (n,))
        a = self.params.min_parent_age
        rvar = self.params.rounding_var
        log_w = np.log(w)
        n_comp = w.size
        # Bound per-chunk buffer to <= 16 MB (at most two live (step, n_comp) buffers <= 32 MB)
        step = min(int(chunk), max(256, 2097152 // max(n_comp, 1)))
        k_pos = sgn == 1
        k_neg = sgn == -1
        has_pos = bool(k_pos.any())
        has_neg = bool(k_neg.any())
        ev_const = float(ev[0]) if (ev == ev[0]).all() else None
        out = np.empty(n, dtype=float)
        if ev_const is not None:
            sd_1d = np.sqrt(np.maximum(v + rvar + ev_const, 1e-12))
            c0_1d = log_w - np.log(sd_1d) - _LOG_SQRT_2PI
            lz_pos_1d = special.log_ndtr((m[k_pos] - a) / sd_1d[k_pos]) if has_pos else None
            lz_neg_1d = special.log_ndtr((-a - m[k_neg]) / sd_1d[k_neg]) if has_neg else None
            for start in range(0, n, step):
                end = min(start + step, n)
                d = delta[start:end, None]
                lp = d - m[None, :]
                lp /= sd_1d[None, :]
                np.square(lp, out=lp)
                lp *= -0.5
                lp += c0_1d[None, :]
                if has_pos:
                    sub = lp[:, k_pos] - lz_pos_1d[None, :]
                    lp[:, k_pos] = np.where(d >= a, sub, -np.inf)
                if has_neg:
                    sub = lp[:, k_neg] - lz_neg_1d[None, :]
                    lp[:, k_neg] = np.where(d <= -a, sub, -np.inf)
                if n_comp == 1:
                    out[start:end] = lp[:, 0]
                else:
                    mx = lp.max(axis=1)
                    fin = np.isfinite(mx)
                    sm = np.where(fin, mx, 0.0)
                    lp -= sm[:, None]
                    np.exp(lp, out=lp)
                    with np.errstate(divide='ignore'):
                        res = sm + np.log(lp.sum(axis=1))
                    out[start:end] = np.where(fin, res, mx)
            return out
        v_base = v + rvar
        c_const = log_w - _LOG_SQRT_2PI
        for start in range(0, n, step):
            end = min(start + step, n)
            d = delta[start:end, None]
            var = v_base[None, :] + ev[start:end, None]
            np.maximum(var, 1e-12, out=var)
            sd = np.sqrt(var, out=var)
            lp = d - m[None, :]
            lp /= sd
            np.square(lp, out=lp)
            lp *= -0.5
            lz_pos = (special.log_ndtr((m[None, k_pos] - a) / sd[:, k_pos])
                      if has_pos else None)
            lz_neg = (special.log_ndtr((-a - m[None, k_neg]) / sd[:, k_neg])
                      if has_neg else None)
            np.log(sd, out=sd)
            lp -= sd
            lp += c_const[None, :]
            if has_pos:
                sub = lp[:, k_pos] - lz_pos
                lp[:, k_pos] = np.where(d >= a, sub, -np.inf)
            if has_neg:
                sub = lp[:, k_neg] - lz_neg
                lp[:, k_neg] = np.where(d <= -a, sub, -np.inf)
            if n_comp == 1:
                out[start:end] = lp[:, 0]
            else:
                mx = lp.max(axis=1)
                fin = np.isfinite(mx)
                sm = np.where(fin, mx, 0.0)
                lp -= sm[:, None]
                np.exp(lp, out=lp)
                with np.errstate(divide='ignore'):
                    res = sm + np.log(lp.sum(axis=1))
                out[start:end] = np.where(fin, res, mx)
        return out

    def log_density(self, code, delta, sex_i=-1, sex_j=-1, extra_var=0.0):
        """$\\log g_R(\\Delta)$ for arrays delta (n,), sexes (n,) or scalars, extra variance
        (n,) or scalar.  NaN delta gives NaN."""
        delta = np.atleast_1d(np.asarray(delta, dtype=float))
        n = delta.size
        si = np.broadcast_to(np.asarray(sex_i), (n,))
        sj = np.broadcast_to(np.asarray(sex_j), (n,))
        ev = np.broadcast_to(np.asarray(extra_var, dtype=float), (n,))
        out = np.full(n, np.nan)
        ok = np.isfinite(delta)
        t = _member_or_type(code)
        # only the sexes that matter for this type split the pairs (a degree-class member
        # outside the type space has unknown sexes along its path, as in its class)
        explicit = t is not None and t.explicit
        si_eff = si if (explicit and t.u == 0 and t.v > 0) else np.full(n, -1)
        sj_eff = sj if (explicit and t.v == 0 and t.u > 0) else np.full(n, -1)
        key = code if t is None else t.code
        for a in _SEXES:
            for b in _SEXES:
                k = ok & (si_eff == a) & (sj_eff == b)
                if not k.any():
                    continue
                dk = delta[k]
                evk = ev[k]
                nk = dk.size
                tk = (key, a, b)
                ev_const = bool((evk == evk[0]).all())
                if ev_const and evk[0] == 0.0 and (tk in self._tbl_cache or nk > _INT_DELTAS.size):
                    if ((dk >= -_INT_DELTA_MAX).all() and (dk <= _INT_DELTA_MAX).all()
                            and (dk == np.floor(dk)).all()):
                        tbl = self._int_table(key, a, b)
                        out[k] = tbl[dk.astype(np.int64) + _INT_DELTA_MAX]
                        continue
                # General exact unique-value dispatch for discrete/repeated deltas (integer,
                # monthly, weekly, daily birth dates, with constant or discrete extra_var)
                if nk >= 16 and np.isfinite(evk).all():
                    if ev_const:
                        u, inv = np.unique(dk, return_inverse=True)
                        if u.size <= nk // 4:
                            vals = self._logpdf_comps(self.components(key, a, b),
                                                      u, np.full(u.size, evk[0]))
                            out[k] = vals[inv]
                            continue
                    else:
                        pair_arr = np.empty(nk, dtype=[('d', np.float64), ('e', np.float64)])
                        pair_arr['d'] = dk
                        pair_arr['e'] = evk
                        u, inv = np.unique(pair_arr, return_inverse=True)
                        if u.size <= nk // 4:
                            vals = self._logpdf_comps(self.components(key, a, b), u['d'], u['e'])
                            out[k] = vals[inv]
                            continue
                out[k] = self._logpdf_comps(self.components(key, a, b), dk, evk)
        return out

    def log_density_pairs(self, code, b_i, b_j, sex_i, sex_j, extra_var, hist):
        """$\\log g_R$ per pair with missing ages averaged over the cohort's birth-year
        distribution `hist` = (years, weights): one year missing, an average over $h$ for
        it; both, the double average $W_R$."""
        b_i, b_j = np.asarray(b_i, float), np.asarray(b_j, float)
        sex_i, sex_j = np.asarray(sex_i), np.asarray(sex_j)
        extra_var = np.asarray(extra_var, float)
        n = b_i.size
        out = np.full(n, np.nan)
        both = np.isfinite(b_i) & np.isfinite(b_j)
        if both.any():
            out[both] = self.log_density(code, b_j[both] - b_i[both], sex_i[both], sex_j[both],
                                         extra_var[both])
        yrs, hw = hist
        yrs = np.asarray(yrs, float)
        with np.errstate(divide='ignore'):
            lh = np.log(hw)                       # empty years: -inf, dropped by logsumexp
        t = _member_or_type(code)
        explicit = t is not None and t.explicit
        use_si = explicit and t.u == 0 and t.v > 0
        use_sj = explicit and t.v == 0 and t.u > 0
        for miss_j in (True, False):
            k = (np.isfinite(b_i) & ~np.isfinite(b_j)) if miss_j else \
                (~np.isfinite(b_i) & np.isfinite(b_j))
            if not k.any():
                continue
            known = b_i[k] if miss_j else b_j[k]
            nk = known.size
            sk_i = sex_i[k] if use_si else np.full(nk, -1, dtype=np.int8)
            sk_j = sex_j[k] if use_sj else np.full(nk, -1, dtype=np.int8)
            ev_k = extra_var[k]
            order = np.lexsort((known, ev_k, sk_j, sk_i))
            skn = known[order]
            sev = ev_k[order]
            ssi = sk_i[order]
            ssj = sk_j[order]
            starts = np.empty(nk, dtype=np.bool_)
            starts[0] = True
            if nk > 1:
                starts[1:] = ((skn[1:] != skn[:-1]) | (sev[1:] != sev[:-1])
                              | (ssi[1:] != ssi[:-1]) | (ssj[1:] != ssj[:-1]))
            cuts = np.flatnonzero(starts)
            u_kn = skn[cuts]
            u_ev = sev[cuts]
            u_si = ssi[cuts]
            u_sj = ssj[cuts]
            d = (yrs[None, :] - u_kn[:, None]) if miss_j else (u_kn[:, None] - yrs[None, :])
            lg = self.log_density(code, d.ravel(), np.repeat(u_si, yrs.size),
                                  np.repeat(u_sj, yrs.size),
                                  np.repeat(u_ev, yrs.size)).reshape(u_kn.size, yrs.size)
            u_res = special.logsumexp(lg + lh[None, :], axis=1)
            gid = np.cumsum(starts) - 1
            res_k = np.empty(nk, dtype=float)
            res_k[order] = u_res[gid]
            out[k] = res_k
        none = ~np.isfinite(b_i) & ~np.isfinite(b_j)
        if none.any():
            d = (yrs[None, :] - yrs[:, None]).ravel()
            ww = (lh[:, None] + lh[None, :]).ravel()
            si_none = sex_i[none] if use_si else np.full(int(none.sum()), -1, dtype=np.int8)
            sj_none = sex_j[none] if use_sj else np.full(int(none.sum()), -1, dtype=np.int8)
            res_n = np.empty(si_none.size, dtype=float)
            for a in (_SEXES if use_si else (-1,)):
                for b in (_SEXES if use_sj else (-1,)):
                    kk = (si_none == a) & (sj_none == b)
                    if kk.any():
                        lg = self.log_density(code, d, a, b, 0.0)
                        res_n[kk] = special.logsumexp(lg + ww)
            out[none] = res_n
        return out

    def log_density_window(self, code, b_i, b_j, sex_i, sex_j, extra_var, window,
                           visit=None, participation=None):
        """$\\log$ of the density of $b_j$ given $b_i$ and that $j$ was sampled: with a flat
        window (lo, hi), $g_R(b_j - b_i) / \\int_{lo}^{hi} g_R(b - b_i)\\,db$; with known
        `participation` and $j$'s visit years `visit` (n,), the window is replaced, row by row
        where the visit is known, by the participation by age at the visit (module notes;
        the factor $w(v_j - b_j)$, free of the parameters, is left out).  The likelihood
        `learn` maximizes for the age parameters."""
        lg = self.log_density(code, np.asarray(b_j, float) - np.asarray(b_i, float),
                              sex_i, sex_j, extra_var)
        return lg - self.log_window_mass(code, b_i, sex_i, sex_j, extra_var, window,
                                         visit=visit, participation=participation)

    def log_window_mass(self, code, b_i, sex_i, sex_j, extra_var, window, visit=None,
                        participation=None):
        """$\\log \\int g_R(b - b_i)\\, w(b)\\,db$ per pair (with truncation): $w$ is the
        indicator of the window (lo, hi), or, where `participation` is given and the visit
        year $v_j$ of $j$ is known, the participation by age at that visit ($w(b)$ is
        band $k$'s weight for $v_j - b$ in band $k$)."""
        lo, hi = float(window[0]), float(window[1])
        b_i = np.atleast_1d(np.asarray(b_i, float))
        n = b_i.size
        si = np.broadcast_to(np.asarray(sex_i), (n,))
        sj = np.broadcast_to(np.asarray(sex_j), (n,))
        ev = np.broadcast_to(np.asarray(extra_var, dtype=float), (n,))
        if participation is not None and visit is not None:
            vis = np.broadcast_to(np.asarray(visit, dtype=float), (n,))
            edges = np.asarray(participation.edges)
            wts = np.asarray(participation.weights)
        else:
            vis = np.full(n, np.nan)
            edges = wts = np.zeros(0)
        t = T.get_type(code)
        si_eff = si if (t.explicit and t.u == 0 and t.v > 0) else np.full(n, -1)
        sj_eff = sj if (t.explicit and t.v == 0 and t.u > 0) else np.full(n, -1)
        a_min = self.params.min_parent_age
        out = np.full(n, np.nan)
        for a in _SEXES:
            for b in _SEXES:
                k = (si_eff == a) & (sj_eff == b) & np.isfinite(b_i)
                if not k.any():
                    continue
                w, m, v, sgn = self.components(t.code, a, b)
                sd = np.sqrt(np.maximum(v[None, :] + self.params.rounding_var + ev[k][:, None],
                                        1e-12))
                bi, vk = b_i[k], vis[k]
                has_v = np.isfinite(vk)
                # intervals of Delta = b - b_i and their weights, per row: the flat window
                # where the visit is unknown, else one interval per participation band
                ivs = [(lo - bi, hi - bi, np.where(has_v, 0.0, 1.0))]
                if has_v.any():
                    for q in range(wts.size):
                        if wts[q] > 0:      # age in [e_q, e_q+1)  <=>  b in (v - e_q+1, v - e_q]
                            ivs.append((vk - edges[q + 1] - bi, vk - edges[q] - bi,
                                        np.where(has_v, wts[q], 0.0)))
                mass = np.zeros(bi.size)
                for l, h, ww in ivs:
                    use = ww > 0
                    if not use.any():
                        continue
                    for q in range(w.size):
                        mass[use] += w[q] * ww[use] * _interval_mass(
                            l[use], h[use], m[q], sd[use, q], sgn[q], a_min)
                out[k] = np.log(np.maximum(mass, 1e-300))
        return out

    def moments(self, code, sex_i=-1, sex_j=-1):
        """(mean, sd) of $\\Delta$ under the type (mixture moments, without truncation and
        rounding)."""
        w, m, v, _ = self.components(T.get_type(code).code, sex_i, sex_j)
        mu = float(w @ m)
        return mu, float(math.sqrt(w @ (v + (m - mu) ** 2)))


# ---- joint form (layer 3) ------------------------------------------------------------------

MAX_EXACT_IMAGES = 4        # exact 2**k mirror images up to this k; cumulant approx beyond (PED-A4)
MAX_EXACT_PARTS = 8         # skewed interval: exact over up to this many interval-part bits

_AGES_LIB = None
_AGES_TRIED = False
_TLS = threading.local()


def _bind_ages_lib(lib):
    c_i32 = ctypes.c_int32
    c_d = ctypes.c_double
    c_vp = ctypes.c_void_p

    lib.ped_age_component_sig.argtypes = [
        c_i32, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_vp,
        c_vp, ctypes.POINTER(c_i32),
    ]
    lib.ped_age_component_sig.restype = ctypes.c_int

    lib.ped_joint_log_density.argtypes = [
        c_i32, c_vp, c_vp, c_vp,
        c_i32, c_vp, c_vp, c_vp,
        c_d, c_d, c_d, c_d,
        c_d, c_d,
        c_i32, c_d, c_d,
        c_vp, c_i32, c_i32,
        ctypes.POINTER(c_d), ctypes.POINTER(c_i32),
    ]
    lib.ped_joint_log_density.restype = ctypes.c_int


def _ages_lib():
    global _AGES_LIB, _AGES_TRIED
    if not _AGES_TRIED:
        _AGES_TRIED = True
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_ped_ages.c')
        lib = _build.load(src)
        if lib is not None:
            _bind_ages_lib(lib)
        _AGES_LIB = lib
    return _AGES_LIB


def _ages_scratch(sig_need, k_need):
    buf = getattr(_TLS, 'ages_buf', None)
    if buf is None or buf['sig_cap'] < sig_need or buf['k_cap'] < k_need:
        sc = max(sig_need, 1024)
        kc = max(k_need, 64)
        sig = np.empty(sc, dtype=np.int32)
        ov = np.empty(kc, dtype=np.float64)
        buf = {
            'sig_cap': sc, 'k_cap': kc,
            'sig': sig, 'sig_p': sig.ctypes.data,
            'ov': ov, 'ov_p': ov.ctypes.data,
            'out_len': ctypes.c_int32(0),
            'out_lr': ctypes.c_double(0.0),
            'out_kg': ctypes.c_int32(0),
        }
        _TLS.ages_buf = buf
    return buf


def _as_i32_1d(a):
    if isinstance(a, np.ndarray) and a.dtype == np.int32 and a.ndim == 1 and a.flags.c_contiguous:
        return a
    return np.ascontiguousarray(a, dtype=np.int32).ravel()


def _as_i8_1d(a):
    if isinstance(a, np.ndarray) and a.dtype == np.int8 and a.ndim == 1 and a.flags.c_contiguous:
        return a
    return np.ascontiguousarray(a, dtype=np.int8).ravel()


def _as_f64_1d(a):
    if isinstance(a, np.ndarray) and a.dtype == np.float64 and a.ndim == 1 and a.flags.c_contiguous:
        return a
    return np.ascontiguousarray(a, dtype=np.float64).ravel()


def _as_i64_1d_or_none(a):
    if a is None:
        return None
    if isinstance(a, np.ndarray) and a.dtype == np.int64 and a.ndim == 1 and a.flags.c_contiguous:
        return a
    return np.ascontiguousarray(a, dtype=np.int64).ravel()


def component_signature(mother, father, sex, nodes, group=None):
    """Canonical BFS topological signature of the ancestral subgraph of `nodes` in
    `(mother, father, sex, group)` for `age_component` memoization.  Returns a hashable
    key (`bytes` via `_ped_ages.c`, or nested tuples in pure-Python fallback)."""
    lib = _ages_lib()
    if lib is not None:
        m32 = _as_i32_1d(mother)
        f32 = _as_i32_1d(father)
        s8 = _as_i8_1d(sex)
        nd32 = _as_i32_1d(nodes)
        g64 = _as_i64_1d_or_none(group)
        nc = int(m32.size)
        k = int(nd32.size)
        buf = _ages_scratch(k + 4 * nc, k)
        rc = lib.ped_age_component_sig(
            nc, m32.ctypes.data, f32.ctypes.data, s8.ctypes.data,
            None if g64 is None else g64.ctypes.data,
            k, nd32.ctypes.data,
            buf['sig_p'], ctypes.byref(buf['out_len']),
        )
        if rc == 0:
            return buf['sig'][:int(buf['out_len'].value)].tobytes()
    vid = {}
    order = []
    nd_list = [int(x) for x in nodes]
    for nd in nd_list:
        if nd not in vid:
            vid[nd] = len(order)
            order.append(nd)
    i = 0
    while i < len(order):
        x = order[i]
        i += 1
        mx = int(mother[x])
        if mx >= 0:
            fx = int(father[x])
            if mx not in vid:
                vid[mx] = len(order)
                order.append(mx)
            if fx not in vid:
                vid[fx] = len(order)
                order.append(fx)
    gmap = {}
    sig_nodes = []
    for x in order:
        mx = int(mother[x])
        if mx >= 0:
            lm = vid[mx]
            lf = vid[int(father[x])]
        else:
            lm = lf = -1
        gx = int(group[x]) if group is not None else -1
        if gx >= 0:
            lg = gmap.get(gx)
            if lg is None:
                lg = len(gmap)
                gmap[gx] = lg
        else:
            lg = -1
        sig_nodes.append((lm, lf, int(sex[x]), lg))
    return (tuple(vid[nd] for nd in nd_list), tuple(sig_nodes))


def _bounded_image_logsumexp(const, q0, g_vec, Q_mat, max_exact):
    """Exact 2**K summation over the top `K = max_exact` most-coupled mirror groups combined
    with exact conditional `log(2 cosh)` and closed-form 1st + 2nd cumulants over the
    remaining `k_g - K` groups (PED-A4)."""
    k_g = g_vec.size
    K = int(max_exact)
    q_mid = q0 + 0.5 * float(g_vec.sum()) + 0.25 * float(Q_mat.sum())
    h = 0.5 * (g_vec + Q_mat.sum(axis=1))
    Q_off = Q_mat.copy()
    np.fill_diagonal(Q_off, 0.0)
    base = const - 0.5 * (q_mid + 0.25 * float(np.trace(Q_mat)))

    in_B = [True] * k_g
    A_idx = []
    for _ in range(K):
        best_u = -1
        best_c = -1.0
        best_h = -1.0
        for u in range(k_g):
            if not in_B[u]:
                continue
            sc = 0.0
            for v in range(k_g):
                if in_B[v] and v != u:
                    sc += abs(float(Q_off[u, v]))
            sh = abs(float(h[u]))
            # ties within a relative 1e-9 go to the larger |h|, then the lower index, so that
            # C and Python pick the same bits despite rounding (symmetric parent factors)
            tc = 1e-9 * max(1.0, abs(sc), abs(best_c))
            th_ = 1e-9 * max(1.0, sh, best_h)
            if (best_u < 0 or sc > best_c + tc
                    or (abs(sc - best_c) <= tc and sh > best_h + th_)):
                best_u = u
                best_c = sc
                best_h = sh
        A_idx.append(best_u)
        in_B[best_u] = False
    B_idx = [u for u in range(k_g) if in_B[u]]

    A_arr = np.array(A_idx, dtype=np.int64)
    B_arr = np.array(B_idx, dtype=np.int64)
    hA = h[A_arr]
    hB = h[B_arr]
    QAA = Q_off[np.ix_(A_arr, A_arr)]
    QBA = Q_off[np.ix_(B_arr, A_arr)]
    CBB = -0.25 * Q_off[np.ix_(B_arr, B_arr)]

    nA = 1 << K
    if K > 0:
        sA = 2.0 * (((np.arange(nA, dtype=np.int64)[:, None]
                      >> np.arange(K - 1, -1, -1, dtype=np.int64)[None, :]) & 1).astype(float)) - 1.0
        eA = -0.5 * (sA @ hA) - 0.125 * ((sA @ QAA) * sA).sum(axis=1)
        hB_eff = hB[None, :] + 0.5 * (sA @ QBA.T)
    else:
        eA = np.zeros(1, dtype=float)
        hB_eff = hB[None, :]

    x = 0.5 * hB_eff
    ax = np.abs(x)
    e2 = np.exp(-2.0 * ax)
    zB0 = (ax + np.log1p(e2)).sum(axis=1)
    inv_1pe = 1.0 / (1.0 + e2)
    th = (1.0 - e2) * inv_1pe
    m = np.where(x >= 0.0, -th, th)
    v = 4.0 * e2 * inv_1pe * inv_1pe
    gB = m @ CBB
    k1 = 0.5 * (gB * m).sum(axis=1)
    k2 = 0.5 * (((gB * gB) * v).sum(axis=1) + 0.5 * ((v @ (CBB * CBB)) * v).sum(axis=1))
    return float(base + special.logsumexp(eA + zB0 + k1 + k2))


def joint_log_density(mother, father, sex, persons, years, params, *, obs_var=None,
                      h_mean=None, h_var=None, group=None, max_exact='default',
                      max_exact_parts='default'):
    r"""Log joint density of the birth years of the sampled people of one family under the
    Gaussian model on a pedigree (module notes), summed over mirror images.

    The variables are the birth year $b_x$ of every ancestor-or-self of `persons` and a center
    $c$ per couple, with the factors
    $c - b_{\text{mother}} \sim \mathcal N(\mu_f, \sigma_G^2)$,
    $c - b_{\text{father}} \sim \mathcal N(\mu_m, \sigma_G^2)$ and
    $b_{\text{child}} - c \sim \mathcal N(0, \sigma_S^2)$; an observed year is
    $y = b + e$, $e \sim \mathcal N(0, \text{obs\_var})$, and a missing one is
    $b \sim \mathcal N(\text{h\_mean}, \text{h\_var})$.  Founders are flat.  Every variable
    touched by a single factor integrates out to 1 and is pruned first (the ancestors that
    connect nobody); the rest is integrated exactly:
    $\log\rho = -\tfrac12\sum_e \log(2\pi v_e) + \tfrac p2\log 2\pi - \tfrac12\log|A|
    - \tfrac12(c^\top W c - b^\top A^{-1} b)$ with $A = D^\top W D$, $b = D^\top W c$ for the
    residuals $Dz + c$ of the factors.

    Mirror images.  `group[x]` is the index of the unoriented mirror group a parent x belongs
    to (-1 for none): in the group's mirror image every member's sex, hence its mean interval,
    is swapped.  The density is summed over the $2^k$ images of the k groups that keep a parent
    factor after pruning (exact up to `max_exact`, default `MAX_EXACT_IMAGES = 4`, or uncapped
    when `max_exact=None`; beyond `max_exact`, exact over the top `max_exact` most-coupled
    groups with conditional `log(2 cosh)` plus 1st/2nd cumulant correction over the rest).

    Parameters
    ----------
    mother, father : (C,) int
        Parent of every class (-1 for a founder); both or neither.
    sex : (C,) int
        Sex of every class (0 female, 1 male; parents always have one).
    persons : (k,) int
        The classes of the sampled people of the family.
    years : (k,) float
        Their birth years (NaN unknown).
    params : AgeParams
    obs_var : (k,) float, optional
        Variance of each recorded year (default rounding_var / 2, a year of birth rounded down).
    h_mean, h_var : float
        The cohort's birth-year mean and variance, for missing years.
    group : (C,) int, optional
    max_exact : int or None, optional
        Maximum number of mirror groups enumerated exactly (default `MAX_EXACT_IMAGES`;
        `None` for uncapped exact summation).
    max_exact_parts : int or None, optional
        With a skewed interval (`AgeParams.late_weight`), the maximum number of interval-part
        bits (one per parent factor left after pruning) enumerated exactly (default
        `MAX_EXACT_PARTS`; `None` uncapped).  The sum is exact when both counts are within
        their limits; otherwise the bounded approximation enumerates exactly
        min(k, max_exact) + min(n_parts, max_exact_parts) of the most-coupled bits.

    Skewed interval.  Each parent factor's interval is the two-part mixture of
    `AgeParams.interval_parts` (common SD sd_interval).  The part only moves the factor's mean,
    so, like a mirror image, it is one more bit in the affine quadratic form, with the log
    weight $\log(w / (1 - w))$ added per late part and $\log(1 - w)$ per factor; the precision
    matrix and its Cholesky factor are shared by all parts and images.  The parts are a
    mixture (weights summing to one), not images: they do not count in k.

    Returns
    -------
    (log_sum, k) : the log of the density summed over the mirror images, and the number k of
    mirror groups that mattered (the caller counts every other group as a factor 2).
    """
    ap = params
    if max_exact == 'default':
        max_exact = MAX_EXACT_IMAGES
    if max_exact_parts == 'default':
        max_exact_parts = MAX_EXACT_PARTS
    me_c = -1 if max_exact is None else int(max_exact)
    if max_exact is not None and me_c < 0:
        raise ValueError('max_exact must be >= 0 or None')
    mp_c = -1 if max_exact_parts is None else int(max_exact_parts)
    if max_exact_parts is not None and mp_c < 0:
        raise ValueError('max_exact_parts must be >= 0 or None')
    skew_w = float(ap.late_weight) if ap.skewed else 0.0
    skew_d = float(ap.late_shift) if ap.skewed else 0.0

    lib = _ages_lib()
    if lib is not None:
        m32 = _as_i32_1d(mother)
        f32 = _as_i32_1d(father)
        s8 = _as_i8_1d(sex)
        p32 = _as_i32_1d(persons)
        y64 = _as_f64_1d(years)
        k_p = int(p32.size)
        if k_p == 0:
            return 0.0, 0
        if obs_var is None:
            buf = _ages_scratch(0, k_p)
            ov64 = buf['ov'][:k_p]
            ov64.fill(ap.rounding_var / 2.0)
        elif (isinstance(obs_var, np.ndarray) and obs_var.dtype == np.float64
              and obs_var.ndim == 1 and obs_var.size == k_p and obs_var.flags.c_contiguous):
            ov64 = obs_var
            buf = _ages_scratch(0, 0)
        else:
            ov_arr = np.broadcast_to(np.asarray(obs_var, dtype=np.float64), (k_p,))
            ov64 = np.ascontiguousarray(ov_arr, dtype=np.float64)
            buf = _ages_scratch(0, 0)
        g64 = _as_i64_1d_or_none(group)
        has_h = 1 if (h_mean is not None and h_var is not None) else 0
        hm = float(h_mean) if has_h else 0.0
        hv = float(h_var) if has_h else 0.0
        rc = lib.ped_joint_log_density(
            int(m32.size), m32.ctypes.data, f32.ctypes.data, s8.ctypes.data,
            k_p, p32.ctypes.data, y64.ctypes.data, ov64.ctypes.data,
            float(ap.mean_mother), float(ap.mean_father),
            float(ap.sd_interval), float(ap.sd_spacing),
            skew_w, skew_d,
            has_h, hm, hv,
            None if g64 is None else g64.ctypes.data,
            me_c, mp_c,
            ctypes.byref(buf['out_lr']), ctypes.byref(buf['out_kg']),
        )
        if rc == 0:
            return float(buf['out_lr'].value), int(buf['out_kg'].value)
        if rc == -1:
            raise ValueError('missing years need the cohort moments h_mean and h_var')
        # Fall back to Python for non-PD / >24 exact bits / out-of-range diagnostics

    mother = np.asarray(mother, dtype=np.int64)
    father = np.asarray(father, dtype=np.int64)
    sex = np.asarray(sex)
    persons = np.asarray(persons, dtype=np.int64).ravel()
    years = np.asarray(years, dtype=float).ravel()
    if obs_var is None:
        obs_var = np.full(persons.size, ap.rounding_var / 2.0)
    obs_var = np.broadcast_to(np.asarray(obs_var, dtype=float), persons.shape)
    if np.isnan(years).any() and (h_mean is None or h_var is None):
        raise ValueError('missing years need the cohort moments h_mean and h_var')
    # ancestral closure, as variables 0..nc-1
    seen = {}
    stack = [int(x) for x in persons.tolist()]
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen[x] = len(seen)
        if mother[x] >= 0:
            stack.append(int(mother[x]))
            stack.append(int(father[x]))
    idx = seen
    nv = len(idx)
    centers = {}
    # factors: (from, to, fixed_value, mean, var, parent_class or -1); -1 endpoint = fixed
    frm, to, fix, mean, var, par = [], [], [], [], [], []
    for x, vx in idx.items():
        m = int(mother[x])
        if m < 0:
            continue
        f = int(father[x])
        key = (m, f)
        if key not in centers:
            centers[key] = nv + len(centers)
            cv = centers[key]
            for p in (m, f):
                frm.append(idx[p]); to.append(cv); fix.append(0.0); par.append(p)
                mean.append(ap.mean(int(sex[p])) - skew_w * skew_d)
                var.append(ap.sd_interval ** 2)
        frm.append(centers[key]); to.append(vx); fix.append(0.0); par.append(-1)
        mean.append(0.0); var.append(ap.sd_spacing ** 2)
    fin_y = np.isfinite(years)
    if fin_y.any():
        y_shift = float(np.mean(years[fin_y]))
    elif h_mean is not None:
        y_shift = float(h_mean)
    else:
        y_shift = 0.0
    for q, x in enumerate(persons.tolist()):
        y = years[q]
        if np.isfinite(y):                 # (y - y_shift) - (b_x - y_shift)
            frm.append(idx[x]); to.append(-1); fix.append(float(y) - y_shift); par.append(-1)
            mean.append(0.0); var.append(float(obs_var[q]))
        else:                              # (b_x - y_shift) - (h_mean - y_shift)
            frm.append(-1); to.append(idx[x]); fix.append(-(float(h_mean) - y_shift)); par.append(-1)
            mean.append(0.0); var.append(float(h_var))
    nall = nv + len(centers)
    # prune variables touched by at most one factor
    inc = [[] for _ in range(nall)]
    for e in range(len(frm)):
        for u in (frm[e], to[e]):
            if u >= 0:
                inc[u].append(e)
    alive_e = [True] * len(frm)
    deg = [len(v) for v in inc]
    alive_v = [True] * nall
    queue = [u for u in range(nall) if deg[u] <= 1]
    while queue:
        u = queue.pop()
        if not alive_v[u]:
            continue
        alive_v[u] = False
        for e in inc[u]:
            if alive_e[e]:
                alive_e[e] = False
                for w in (frm[e], to[e]):
                    if w >= 0 and w != u and alive_v[w]:
                        deg[w] -= 1
                        if deg[w] <= 1:
                            queue.append(w)
    E = [e for e in range(len(frm)) if alive_e[e]]
    if not E:
        return 0.0, 0
    keep = [u for u in range(nall) if alive_v[u]]
    pos = {u: k for k, u in enumerate(keep)}
    p = len(keep)
    D = np.zeros((len(E), p))
    c0 = np.zeros(len(E))
    mu = np.zeros(len(E))
    v = np.zeros(len(E))
    gidx = np.full(len(E), -1, dtype=np.int64)
    psex = np.zeros(len(E), dtype=np.int64)
    for k, e in enumerate(E):
        if to[e] >= 0:
            D[k, pos[to[e]]] += 1.0
        else:
            c0[k] += fix[e]
        if frm[e] >= 0:
            D[k, pos[frm[e]]] -= 1.0
        else:
            c0[k] += fix[e]
        mu[k], v[k] = mean[e], var[e]
        if par[e] >= 0:
            psex[k] = int(sex[par[e]])
            if group is not None:
                gidx[k] = int(group[par[e]])
    groups = sorted(set(gidx[gidx >= 0].tolist()))
    k_g = len(groups)
    mf, mm = ap.mean_mother, ap.mean_father
    w = 1.0 / v
    A = (D * w[:, None]).T @ D
    Lc = np.linalg.cholesky(A)
    logdet = 2.0 * np.log(np.diag(Lc)).sum()
    const = -0.5 * np.log(2 * math.pi * v).sum() + 0.5 * p * math.log(2 * math.pi) - 0.5 * logdet
    c_base = c0 - mu
    # interval-part bits: one per surviving parent factor when the interval is skewed
    part_rows = np.flatnonzero(np.array([par[e] >= 0 for e in E])) if skew_w > 0.0 \
        else np.zeros(0, dtype=np.int64)
    n_c = int(part_rows.size)
    if n_c:
        const += n_c * math.log1p(-skew_w)
    n_bits = k_g + n_c
    if n_bits == 0:
        wc = c_base * w
        z = linalg.solve_triangular(Lc, D.T @ wc, lower=True)
        quad = float(c_base @ wc - z @ z)
        return float(const - 0.5 * quad), 0
    # C(bits) = c_base + U @ bits is affine in the flip and part bits, so solving Lc for
    # n_bits + 1 RHS columns yields exact quadratic form values for all 2**n_bits choices.
    gpos = {g: q for q, g in enumerate(groups)}
    U = np.zeros((len(E), n_bits), dtype=float)
    dm = mm - mf
    for k in np.flatnonzero(gidx >= 0).tolist():
        U[k, gpos[int(gidx[k])]] = dm if psex[k] == 1 else -dm
    for q, k in enumerate(part_rows.tolist()):
        U[k, k_g + q] = -skew_d                 # the late part: the factor's mean + d
    R = np.empty((len(E), n_bits + 1), dtype=float)
    R[:, 0] = c_base
    R[:, 1:] = U
    WR = R * w[:, None]
    B_basis = D.T @ WR
    Z_basis = linalg.solve_triangular(Lc, B_basis, lower=True)
    M_gram = R.T @ WR - Z_basis.T @ Z_basis
    q0 = float(M_gram[0, 0])
    g_vec = 2.0 * M_gram[1:, 0]
    if n_c:
        g_vec[k_g:] -= 2.0 * (math.log(skew_w) - math.log1p(-skew_w))
    Q_mat = M_gram[1:, 1:]
    over_g = max_exact is not None and k_g > max_exact
    over_c = max_exact_parts is not None and n_c > max_exact_parts
    if over_g or over_c:
        K = (min(k_g, max_exact) if max_exact is not None else k_g) + \
            (min(n_c, max_exact_parts) if max_exact_parts is not None else n_c)
        return _bounded_image_logsumexp(const, q0, g_vec, Q_mat, K), k_g
    bits = ((np.arange(1 << n_bits, dtype=np.int64)[:, None]
             >> np.arange(n_bits - 1, -1, -1, dtype=np.int64)[None, :]) & 1).astype(float)
    quad = q0 + bits @ g_vec + ((bits @ Q_mat) * bits).sum(axis=1)
    lr = const - 0.5 * quad
    return float(special.logsumexp(lr)), k_g
