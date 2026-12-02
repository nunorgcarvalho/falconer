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
degree class mixes its member types with weights $N_R$ (`priors.n_relatives`).  Each pair
adds the rounding variance of its two recorded years (`rounding_var`, 1/6 for two years of
birth) and the people's `birth_year_sd`.

Missing ages.  When one age is missing $g_R$ is averaged over the cohort's birth-year
distribution $h$ for the missing person; when both are, over $h \\times h$ (the $W_R$ of the
design).  This is where the recruitment design enters.

Recruitment and estimation.  For type posteriors with known ages the recruitment cancels.
When age parameters are estimated from sampled pairs, it does not: a 30-year window keeps
only parent-offspring pairs less than 30 years apart.  `Ages.log_density_window` gives the
density of $\\Delta$ given $b_i$ and that $b_j$ lies in the recruitment window, which
`learn` maximizes; it reads a parent-offspring pair from the parent's side, since the
child's year given the parent's does not depend on the cohort's distribution of birth years.

Public names: AgeParams, Ages, gap_components.
"""
import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import special, stats

from . import priors as P
from . import types as T

__all__ = ['AgeParams', 'Ages', 'gap_components']

_SEXES = (0, 1, -1)       # female, male, unknown (schema coding)


@dataclass(frozen=True)
class AgeParams:
    """Parameters of the birth-year model (years).

    mean_mother, mean_father   mean generation interval of a mother and of a father
    sd_interval                SD of a parent's age at the couple's center
    sd_spacing                 SD of a child's birth around the couple's center
    min_parent_age             parent and child are at least this far apart
    rounding_var               variance added to every pair's difference (two years of birth
                               rounded down: 2/12)
    """
    mean_mother: float = 27.3
    mean_father: float = 30.8
    sd_interval: float = 4.5
    sd_spacing: float = 3.0
    min_parent_age: float = 13.0
    rounding_var: float = 1.0 / 6.0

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
        return self.sd_interval ** 2 + self.sd_spacing ** 2

    def to_dict(self):
        return {'mean_mother': self.mean_mother, 'mean_father': self.mean_father,
                'sd_interval': self.sd_interval, 'sd_spacing': self.sd_spacing,
                'min_parent_age': self.min_parent_age, 'rounding_var': self.rounding_var}

    def replace(self, **kw):
        return replace(self, **kw)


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


def gap_components(code, ap, sex_i=-1, sex_j=-1):
    """Mixture components [(weight, mean, var)] of $\\Delta = b_j - b_i$ under an explicit type
    (u, v, a), without rounding, truncation or degree-class mixing.  Sexes are the schema's
    int codes (0 female, 1 male, -1 unknown)."""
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
        return out
    if u == 0:                                        # i is j's ancestor
        out = []
        for w1, m1 in _end_steps(sex_i, ap):
            for w2, m2 in _binom_steps(v - 1, ap):
                out.append((w1 * w2, m1 + m2, v * sv))
        return out
    var = (2.0 * ap.sd_spacing ** 2 + (u + v - 2) * sv) if a == 2 else (u + v) * sv
    out = []
    for wi, mi in _binom_steps(u - 1, ap):
        for wj, mj in _binom_steps(v - 1, ap):
            out.append((wi * wj, mj - mi, var))
    return out


def _merge(comps):
    """Merge components with equal (mean, var)."""
    d = {}
    for w, m, v in comps:
        key = (round(m, 9), round(v, 9))
        d[key] = d.get(key, 0.0) + w
    return [(w, m, v) for (m, v), w in d.items()]


class Ages:
    """The pair form of the birth-year model for one set of parameters and family model.

    `log_density(code, delta, sex_i, sex_j, extra_var)` is $\\log g_R(\\Delta)$ per pair,
    vectorized; NaN deltas are handled by `log_density_pairs` (with the cohort's birth-year
    distribution).  Codes may be explicit, 'deg{d}' or labels; 'UN' and 'CX' raise.
    """

    def __init__(self, params=None, family=None):
        self.params = AgeParams.default() if params is None else params
        self.family = P.FamilyModel.default() if family is None else family
        self._cache = {}

    # -- components ---------------------------------------------------------------------

    def components(self, code, sex_i=-1, sex_j=-1):
        """(weights, means, vars, po_sign) arrays of the mixture for a code and sexes;
        po_sign is +1 where $\\Delta$ must be at least min_parent_age, -1 where at most
        minus it, 0 for no truncation."""
        key = (code, sex_i, sex_j)
        if key in self._cache:
            return self._cache[key]
        t = T.get_type(code)
        ap = self.params
        if t.explicit:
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

    def _logpdf_comps(self, comps, delta, extra_var):
        """log density of delta (n,) under the mixture, extra_var (n,) added; truncated
        parent-offspring components renormalized."""
        w, m, v, sgn = comps
        a = self.params.min_parent_age
        delta = np.asarray(delta, dtype=float)[:, None]
        var = v[None, :] + self.params.rounding_var + np.asarray(extra_var, float)[:, None]
        sd = np.sqrt(np.maximum(var, 1e-12))
        lp = stats.norm.logpdf(delta, m[None, :], sd) + np.log(w)[None, :]
        for s in (1, -1):
            k = sgn == s
            if k.any():
                if s == 1:
                    ok = delta >= a
                    lz = stats.norm.logsf(a, m[None, k], sd[:, k])
                else:
                    ok = delta <= -a
                    lz = stats.norm.logcdf(-a, m[None, k], sd[:, k])
                sub = lp[:, k] - lz
                lp[:, k] = np.where(ok, sub, -np.inf)
        return special.logsumexp(lp, axis=1)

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
        t = T.get_type(code)
        # only the sexes that matter for this type split the pairs
        si_eff = si if (t.explicit and t.u == 0 and t.v > 0) else np.full(n, -1)
        sj_eff = sj if (t.explicit and t.v == 0 and t.u > 0) else np.full(n, -1)
        for a in _SEXES:
            for b in _SEXES:
                k = ok & (si_eff == a) & (sj_eff == b)
                if k.any():
                    out[k] = self._logpdf_comps(self.components(t.code, a, b), delta[k], ev[k])
        return out

    def log_density_pairs(self, code, b_i, b_j, sex_i, sex_j, extra_var, hist):
        """$\\log g_R$ per pair with missing ages averaged over the cohort's birth-year
        distribution `hist` = (years, weights): one year missing, an average over $h$ for
        it; both, the double average $W_R$."""
        b_i, b_j = np.asarray(b_i, float), np.asarray(b_j, float)
        n = b_i.size
        out = np.full(n, np.nan)
        both = np.isfinite(b_i) & np.isfinite(b_j)
        if both.any():
            out[both] = self.log_density(code, b_j[both] - b_i[both], sex_i[both], sex_j[both],
                                         extra_var[both])
        yrs, hw = hist
        with np.errstate(divide='ignore'):
            lh = np.log(hw)                       # empty years: -inf, dropped by logsumexp
        for miss_j in (True, False):
            k = (np.isfinite(b_i) & ~np.isfinite(b_j)) if miss_j else \
                (~np.isfinite(b_i) & np.isfinite(b_j))
            if not k.any():
                continue
            known = b_i[k] if miss_j else b_j[k]
            d = (yrs[None, :] - known[:, None]) if miss_j else (known[:, None] - yrs[None, :])
            nk = known.size
            lg = self.log_density(code, d.ravel(), np.repeat(sex_i[k], yrs.size),
                                  np.repeat(sex_j[k], yrs.size),
                                  np.repeat(extra_var[k], yrs.size)).reshape(nk, yrs.size)
            out[k] = special.logsumexp(lg + lh[None, :], axis=1)
        none = ~np.isfinite(b_i) & ~np.isfinite(b_j)
        if none.any():
            d = (yrs[None, :] - yrs[:, None]).ravel()
            ww = (lh[:, None] + lh[None, :]).ravel()
            for a in _SEXES:
                for b in _SEXES:
                    kk = none & (sex_i == a) & (sex_j == b)
                    if kk.any():
                        lg = self.log_density(code, d, a, b, 0.0)
                        out[kk] = special.logsumexp(lg + ww)
        return out

    def log_density_window(self, code, b_i, b_j, sex_i, sex_j, extra_var, window):
        """$\\log$ of the density of $b_j$ given $b_i$ and that $b_j$ lies in the recruitment
        window (lo, hi): $g_R(b_j - b_i) / \\int_{lo}^{hi} g_R(b - b_i)\\,db$.  The
        likelihood `learn` maximizes for the age parameters."""
        lg = self.log_density(code, np.asarray(b_j, float) - np.asarray(b_i, float),
                              sex_i, sex_j, extra_var)
        return lg - self.log_window_mass(code, b_i, sex_i, sex_j, extra_var, window)

    def log_window_mass(self, code, b_i, sex_i, sex_j, extra_var, window):
        """$\\log \\int_{lo}^{hi} g_R(b - b_i)\\,db$ per pair (with truncation)."""
        lo, hi = float(window[0]), float(window[1])
        b_i = np.atleast_1d(np.asarray(b_i, float))
        n = b_i.size
        si = np.broadcast_to(np.asarray(sex_i), (n,))
        sj = np.broadcast_to(np.asarray(sex_j), (n,))
        ev = np.broadcast_to(np.asarray(extra_var, dtype=float), (n,))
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
                dlo = lo - b_i[k][:, None]
                dhi = hi - b_i[k][:, None]
                mass = np.zeros((k.sum(), w.size))
                for q in range(w.size):
                    l, h = dlo[:, 0], dhi[:, 0]
                    z = 1.0
                    if sgn[q] == 1:
                        l = np.maximum(l, a_min)
                        z = stats.norm.sf(a_min, m[q], sd[:, q])
                    elif sgn[q] == -1:
                        h = np.minimum(h, -a_min)
                        z = stats.norm.cdf(-a_min, m[q], sd[:, q])
                    pm = np.clip(stats.norm.cdf(h, m[q], sd[:, q]) -
                                 stats.norm.cdf(l, m[q], sd[:, q]), 0.0, None)
                    mass[:, q] = w[q] * pm / np.maximum(z, 1e-300)
                out[k] = np.log(np.maximum(mass.sum(axis=1), 1e-300))
        return out

    def moments(self, code, sex_i=-1, sex_j=-1):
        """(mean, sd) of $\\Delta$ under the type (mixture moments, without truncation and
        rounding)."""
        w, m, v, _ = self.components(T.get_type(code).code, sex_i, sex_j)
        mu = float(w @ m)
        return mu, float(math.sqrt(w @ (v + (m - mu) ** 2)))
