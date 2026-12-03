"""Layer 1 of pedImpute: pair posteriors (design sections 2.5 and 3.1).

For every row of the pair table, over the type space of `priors.explicit_space` (explicit
types through degree 3 in both orientations, degree classes 'deg4' ... 'deg{d_max}', the
distant class 'DS' and 'UN'),

$$P(R \\mid t_{ij}, b_i, b_j) \\propto r_{d(R)}\\, e_R\\, N_R\\, g_R(b_j - b_i)\\; L_R(t_{ij}),$$

with $L_R$ from the likelihood library (`library.Library.loglik`, which includes the
probability that a type-R pair is listed at all), $N_R$ and $g_R$ from `priors` and `ages`,
and the per-degree rates $r_d$, enrichments $e_R$, age parameters and nuisance parameters
learned by `learn.fit` (the EM of section 3.1) unless set by the user.  'CX' has no density and
is not scored.

Degree classes.  A class 'deg{d}' gathers member types $m$ (`priors.degree_members`) whose
segment counts and lengths differ, so its joint with the pair's ages is the mixture of
products $\\sum_m N_m\\, g_m(\\Delta)\\, f_m(t)$, not the product of an age mixture and a
genetic mixture with separate weights.  The prior keeps $N_d\\, g_d(\\Delta) = \\sum_m N_m\\,
g_m(\\Delta)$ and the class's log likelihood is $\\log \\sum_m \\pi_m(\\Delta) f_m(t)$ with
pair-specific weights $\\pi_m(\\Delta) \\propto N_m\\, g_m(\\Delta)$ (`member_log_weights`): in a
one-generation recruitment window a degree-5 pair is a second cousin, not a first cousin twice
removed, and its sharing is scored as such.  Members the library was not fitted on take the
fitted member with the same meioses and common ancestors (`member_map`).

Listed pairs only.  The rows are the pairs the tool listed.  Conditioning on being listed is
exact for them: $P(R \\mid \\text{listed}, t) \\propto P(R)\\,P(\\text{listed} \\mid R)\\,
f(t \\mid R, \\text{listed})$ and the library's `loglik` is the last two factors.  So the rates
learned here are rates in the whole sample, as long as `p_listed` is right.  Pairs with no row
carry evidence through $1 - $ `p_included` (`absent_logp`), which the pedigree layer applies
to implied relationships.

Distant relatives ('DS', decision D-0063).  Everyone is related at some degree; pairs beyond
degree $D$ (`d_distant`, default `D_DISTANT_DEFAULT` = 12) are called unrelated ('UN') by
convention, and the degrees $d_{\\max} + 1$ to $D$ form the class 'DS', scored as a mixture
over those degrees of their realized sharing, each conditioned on the pair being listed, with
weights learned by the EM toward a prior $\\propto N_d\\,P(\\text{listed} \\mid d)$.  For
`king_kin` the class is `distant.KinshipDistant` (the Hill and Weir 2011 spread of realized
IBD plus KING's estimation noise, truncated at the listing threshold); for segment profiles it
is the distant components of `Background` (with `split`), whose free component is then 'UN'
alone.  `d_distant=None` gives the type space before D-0063 (no 'DS'; every degree beyond
d_max is 'UN').

Background ('UN') for segment profiles.  The library has no density for unrelated pairs that
share segments by distant relatedness (S3 section 4.4).  `Background` supplies one, in the
ERSA form (Huff et al. 2011): a mixture of theory components for the degrees just beyond
d_max (the merged segment count zero-truncated negative binomial with ERSA's mean, both
scaled and overdispersed as the library's deepest degree class, see `distant_count_shape`;
the length beyond the threshold exponential with mean 100/m cM for m meioses) and one free
component for older sharing (count zero-truncated Poisson with parameter $\\lambda$, length beyond
$n\\,t_{\\min}$ a gamma $\\Gamma(\\kappa n, \\theta)$), with IBD2 as for the library's $k_2 = 0$
types (a half-normal at zero contaminated by background stretches).  The
weights and the free component are learned in the sample; the listing probability is absorbed
into the weights and $r_{UN}$.  For `king_seg` (no counts)
the background is a gamma on IBD1.  `king_kin` has its own 'UN' density in the library.

One profile at a time.  A pair table may carry several profiles (KING's `king_kin` and
`king_seg` rows of the same pair); their statistics come from the same genotypes and are not
independent, so layer 1 scores the rows of one profile: by default the richest present
('segments' > 'king_seg' > 'king_kin').

Public names: PairData, Background, PairResult, infer_pairs, type_space, loglik_matrix,
D_DISTANT_DEFAULT,
prior_matrix, absent_logp, truth_class, distant_count_shape, member_map, member_log_weights,
class_member_logliks, mix_class_columns, degree_labels, degree_label_order.
"""
import hashlib
import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import special, stats

from . import library as Lb
from . import priors as P
from . import schema as S
from . import types as T

__all__ = ['PairData', 'Background', 'PairResult', 'infer_pairs', 'type_space',
           'loglik_matrix', 'prior_matrix', 'absent_logp', 'truth_class', 'D_MAX_DEFAULT',
           'D_DISTANT_DEFAULT',
           'distant_count_shape', 'member_map', 'member_log_weights', 'class_member_logliks',
           'mix_class_columns', 'degree_labels', 'degree_label_order']

D_MAX_DEFAULT = {'segments': 6, 'king_seg': 4, 'king_kin': 4}
D_DISTANT_DEFAULT = 12       # D: pairs of a higher degree are called unrelated (D-0063)
IBD2_SD_FLOOR = 5e-4         # smallest learned half-normal scale of IBD2 at zero
_PRIORITY = ('segments', 'king_seg', 'king_kin')


# ---- data ----------------------------------------------------------------------------------

def _library_kind(ep):
    """'segments', 'king_seg' or 'king_kin' for an evidence profile."""
    if ep.library:
        name = ep.library
        return 'segments' if name.startswith('segments') else name
    if ep.mode == 'kinship':
        return 'king_kin'
    if ep.mode == 'ibdseg':
        return 'king_seg'
    return 'segments'


@dataclass
class PairData:
    """The rows of one evidence profile, ready for scoring.

    id1, id2        str (n,): canonical pair (id1 < id2)
    row1, row2      int (n,): rows of the two people in the individuals table
    stats           {stat: (n,) float}: the profile's statistics (NaN where absent)
    b1, b2          float (n,): birth years (NaN where unknown)
    sex1, sex2      int8 (n,): 0 female, 1 male, -1 unknown
    extra_var       float (n,): birth_year_sd^2 of the two people
    key             profile key in the pair table
    profile         EvidenceProfile
    kind            'segments', 'king_seg' or 'king_kin'
    hist            (years, weights): the cohort's birth-year distribution h
    window          (lo, hi): the recruitment window of birth years (observed range, with
                    half a year on each side for years of birth)
    n_people        number of people in the universe (or individuals)
    ages_known      False when nobody in the cohort has a birth year: there is no $h$ to
                    average over, and the age factor of the prior is left out (constant
                    across types) rather than evaluated at a placeholder
    """
    id1: np.ndarray
    id2: np.ndarray
    row1: np.ndarray
    row2: np.ndarray
    stats: dict
    b1: np.ndarray
    b2: np.ndarray
    sex1: np.ndarray
    sex2: np.ndarray
    extra_var: np.ndarray
    key: str
    profile: object
    kind: str
    hist: tuple
    window: tuple
    n_people: int
    ages_known: bool = True

    @property
    def n(self):
        return int(self.id1.size)

    @classmethod
    def from_input(cls, inp, profile=None):
        """Build from a validated `PedInput`; `profile` is a key of `inp.profiles` (default the
        richest present)."""
        inp = inp if isinstance(inp, S.PedInput) else S.PedInput(**inp)
        ps = inp.pair_summary
        if ps is None or not len(ps['id1']):
            raise S.SchemaError('no pair_summary rows to score')
        keys = ps['profile'] if 'profile' in ps else np.full(len(ps['id1']), '')
        present = [k for k in dict.fromkeys(keys.tolist()) if k in inp.profiles]
        if profile is None:
            kinds = {k: _library_kind(inp.profiles[k]) for k in present}
            profile = min(present, key=lambda k: _PRIORITY.index(kinds[k]))
        if profile not in inp.profiles:
            raise KeyError('no evidence profile %r (have %s)' % (profile, sorted(inp.profiles)))
        ep = inp.profiles[profile]
        sel = keys == profile
        ind = inp.individuals
        iid = ind['iid']
        pos = {s: q for q, s in enumerate(iid.tolist())}
        id1, id2 = ps['id1'][sel], ps['id2'][sel]
        row1 = np.array([pos[s] for s in id1.tolist()], dtype=np.int64)
        row2 = np.array([pos[s] for s in id2.tolist()], dtype=np.int64)
        kind = _library_kind(ep)
        st = {s: np.asarray(ps[s][sel], float) if s in ps else np.full(sel.sum(), np.nan)
              for s in Lb.PROFILE_STATS[kind]}
        by = np.asarray(ind['birth_year'], float) if 'birth_year' in ind else \
            np.full(len(iid), np.nan)
        bsd = np.asarray(ind['birth_year_sd'], float) if 'birth_year_sd' in ind else \
            np.zeros(len(iid))
        bsd = np.nan_to_num(bsd, nan=0.0)
        sex = S.sex_names_to_int8(ind['sex'])
        yrs = by[np.isfinite(by)]
        if 'genotyped' in ind:
            g = np.asarray(ind['genotyped'], bool) & np.isfinite(by)
            if g.any():
                yrs = by[g]
        if yrs.size:
            lo, hi = math.floor(yrs.min()), math.floor(yrs.max())
            grid = np.arange(lo, hi + 1, dtype=float)
            cnt = np.bincount((np.floor(yrs) - lo).astype(int), minlength=grid.size).astype(float)
            hist = (grid, cnt / cnt.sum())
            window = (lo - 0.5, hi + 0.5)
        else:
            hist = (np.array([0.0]), np.array([1.0]))     # placeholder; ages_known False
            window = (-np.inf, np.inf)
        n_people = len(inp.universe['iid']) if inp.universe is not None else len(iid)
        return cls(id1=id1, id2=id2, row1=row1, row2=row2, stats=st, b1=by[row1], b2=by[row2],
                   sex1=sex[row1], sex2=sex[row2], extra_var=bsd[row1] ** 2 + bsd[row2] ** 2,
                   key=profile, profile=ep, kind=kind, hist=hist, window=window,
                   n_people=n_people, ages_known=bool(yrs.size))

    def subset(self, rows):
        """A PairData of some rows."""
        rows = np.asarray(rows)
        kw = {f: getattr(self, f)[rows] for f in ('id1', 'id2', 'row1', 'row2', 'b1', 'b2',
                                                  'sex1', 'sex2', 'extra_var')}
        return PairData(stats={s: v[rows] for s, v in self.stats.items()}, key=self.key,
                        profile=self.profile, kind=self.kind, hist=self.hist,
                        window=self.window, n_people=self.n_people,
                        ages_known=self.ages_known, **kw)


def type_space(lib, d_max, distant=False):
    """The scored codes for a library: `priors.explicit_space(d_max, distant)` restricted to
    types the library has (any orientation), 'UN' always (a background model supplies it where
    the library lacks it) and 'DS' when `distant` (a distant model supplies it)."""
    out = []
    for c in P.explicit_space(d_max, distant):
        if c in (T.UNRELATED, T.DISTANT) or lib.has(c):
            out.append(c)
    return out


# ---- background ----------------------------------------------------------------------------

_DISTANT_ROWS = {}     # memo of Background._distant_components (a few recent entries)


@dataclass
class Background:
    """Density of listed pairs that are not relatives through degree d_max (the 'UN' class)
    for profiles whose library has none (see the module notes).

    kind        'count' (segments: count, length, IBD2) or 'gamma' (king_seg: IBD1, IBD2)
    lam         zero-truncated Poisson parameter of the free component's merged segment count
    shape_mult  gamma shape per segment of the free component's length beyond the threshold
                (count), or the gamma shape of IBD1 (gamma)
    scale       gamma scale (cM for count; IBD1 units for gamma)
    ibd2_sd     half-normal scale of IBD2
    min_cm      the threshold t_min; genome_cm the map length
    distant     (count only) theory components for the degrees just beyond d_max, as
                ((degree, ((lam, scale_cm, weight), ...)), ...): each an equal mixture over
                the degree's collateral member types (identical members merged) of an ERSA
                count
                (`library.ersa_count`) and an exponential length beyond the threshold with
                mean 100 / m cM (m meioses)
    weights     mixture weights of the distant degrees and, last, the free component (among
                listed background pairs, so each absorbs its own listing probability); with
                `split`, the weights of the distant degrees alone
    phi         overdispersion of the distant components' counts: negative binomial with
                $\\mathrm{Var}(n) = \\lambda (1 + \\phi)$ (0 is Poisson); from the library's
                deepest degree class (`distant_count_shape`)
    split       True when the distant degrees are the 'DS' class of their own (D-0063):
                `loglik_distant` is the class 'DS' (the distant components, `weights` among
                them) and `loglik` the class 'UN' (the free component alone: sharing beyond
                degree D).  False: one 'UN' class, the mixture of everything (the version
                before D-0063)
    phis        per distant degree overdispersion, overriding `phi` (king_seg: from the
                Hill and Weir variance, `distant.sharing_shape`, thinned at the threshold)
    prior       with `split`, the prior weights $v^0_d \\propto N_d\\,P(\\text{listed} \\mid d)$ of
                the distant degrees, toward which `fit` shrinks with pseudo-count `pseudo`
    """
    kind: str
    lam: float = 1.2
    shape_mult: float = 1.0
    scale: float = 2.0
    ibd2_sd: float = 0.002
    min_cm: float = 0.0
    genome_cm: float = 3560.0
    distant: tuple = ()
    weights: tuple = (1.0,)
    phi: float = 0.0
    split: bool = False
    phis: tuple = ()
    prior: tuple = ()
    pseudo: float = 10.0

    def to_dict(self):
        return {'kind': self.kind, 'lam': self.lam, 'shape_mult': self.shape_mult,
                'scale': self.scale, 'ibd2_sd': self.ibd2_sd,
                'distant_degrees': [d for d, _ in self.distant],
                'weights': [float(w) for w in self.weights], 'phi': float(self.phi),
                'split': bool(self.split), 'phis': [float(x) for x in self.phis],
                'prior': [float(x) for x in self.prior]}

    # -- count model components -------------------------------------------------------

    def _comp_logpdf(self, lam, shape_mult, scale, nn, ibd1, has_n, has_l, phi=0.0):
        """log of P(n | n >= 1) Gamma(L - n t; shape_mult n, scale) in ibd1 units, with the
        count or the length marginalized where absent; the count is Poisson, or negative
        binomial with variance lam (1 + phi) for phi > 0."""
        g = self.genome_cm
        lam = max(lam, 1e-9)
        out = np.zeros(nn.size)
        both = has_n & has_l
        if both.any():
            k = np.maximum(np.rint(nn[both]), 1.0)
            ex = g * ibd1[both] - k * self.min_cm
            lp = _zt_count_logpmf(k, lam, phi)
            lg = np.where(ex > 0, stats.gamma.logpdf(np.maximum(ex, 1e-9), shape_mult * k,
                                                     scale=scale) + math.log(g), -50.0)
            out[both] = lp + lg
        only_l = has_l & ~has_n
        if only_l.any():
            ks = np.arange(1, 40, dtype=float)
            lp = _zt_count_logpmf(ks, lam, phi)
            ex = g * ibd1[only_l][:, None] - ks[None, :] * self.min_cm
            lg = np.where(ex > 0, stats.gamma.logpdf(np.maximum(ex, 1e-9),
                                                     shape_mult * ks[None, :],
                                                     scale=scale) + math.log(g), -np.inf)
            out[only_l] = special.logsumexp(lp[None, :] + lg, axis=1)
        only_n = has_n & ~has_l
        if only_n.any():
            k = np.maximum(np.rint(nn[only_n]), 1.0)
            out[only_n] = _zt_count_logpmf(k, lam, phi)
        return out

    def _components(self, stats_):
        """(C, n) log densities of the count model's components (distant degrees, then the
        free one), without weights and IBD2."""
        ibd1 = np.asarray(stats_.get('ibd1'), float)
        nn = np.asarray(stats_.get('n_seg_merged', np.full(ibd1.size, np.nan)), float)
        has_n, has_l = np.isfinite(nn), np.isfinite(ibd1)
        rows = list(self._distant_rows(nn, ibd1, has_n, has_l))
        rows.append(self._comp_logpdf(self.lam, self.shape_mult, self.scale, nn, ibd1,
                                      has_n, has_l))
        return np.array(rows)

    def _distant_rows(self, nn, ibd1, has_n, has_l):
        """(k, n) log densities of the distant degrees' components (no weights, no IBD2)."""
        rows = []
        for q, (_, mem) in enumerate(self.distant):
            phi = self.phis[q] if self.phis else self.phi
            sub = [math.log(wm) + self._comp_logpdf(lam, 1.0, sc, nn, ibd1, has_n, has_l, phi)
                   for lam, sc, wm in mem]
            rows.append(special.logsumexp(np.array(sub), axis=0))
        if not rows:
            return np.zeros((0, np.asarray(ibd1).size))
        return np.array(rows)

    def _distant_components(self, stats_):
        """`_distant_rows` of the pairs in stats_, memoized on the components and the data:
        they do not change across EM iterations (only the weights do), and without segment
        counts (king_seg) each costs a sum over counts per pair."""
        ibd1 = np.asarray(stats_.get('ibd1'), float)
        nn = np.asarray(stats_.get('n_seg_merged', np.full(ibd1.size, np.nan)), float)
        h = hashlib.blake2b(ibd1.tobytes(), digest_size=16)
        h.update(nn.tobytes())
        key = (self.distant, self.phis, self.phi, self.min_cm, self.genome_cm, ibd1.size,
               h.hexdigest())
        out = _DISTANT_ROWS.get(key)
        if out is None:
            out = self._distant_rows(nn, ibd1, np.isfinite(nn), np.isfinite(ibd1))
            while len(_DISTANT_ROWS) >= 4:
                _DISTANT_ROWS.pop(next(iter(_DISTANT_ROWS)))
            _DISTANT_ROWS[key] = out
        return out

    def loglik_distant(self, stats_):
        """Log density of the class 'DS' per pair (`split` only): the distant degrees'
        components with their weights, and IBD2 as for 'UN'."""
        if not self.split:
            raise ValueError('this background has no distant class of its own (split False)')
        ibd1 = np.asarray(stats_.get('ibd1'), float)
        lw = np.log(np.maximum(np.asarray(self.weights, float), 1e-300))
        return self._ibd2_logpdf(stats_, ibd1.size) + special.logsumexp(
            self._distant_components(stats_) + lw[:, None], axis=0)

    def _ibd2_logpdf(self, stats_, n):
        """IBD2 as for the library's k2 = 0 types: a half-normal at zero contaminated by
        background stretches (`library.zero_logpdf`, weight `library.ZERO_EPS`, mean
        `library.ZERO_BG_CM` cM)."""
        out = np.zeros(n)
        if 'ibd2' in stats_:
            x2 = np.asarray(stats_['ibd2'], float)
            ok = np.isfinite(x2)
            out[ok] = Lb.zero_logpdf(x2[ok], self.ibd2_sd, Lb.ZERO_EPS,
                                     Lb.ZERO_BG_CM / self.genome_cm)
        return out

    def loglik(self, stats_):
        """Log density per pair, in the units of the library's densities."""
        ibd1 = np.asarray(stats_.get('ibd1'), float)
        n = ibd1.size
        out = self._ibd2_logpdf(stats_, n)
        if self.kind == 'gamma':
            ok = np.isfinite(ibd1)
            out[ok] += stats.gamma.logpdf(np.maximum(ibd1[ok], 1e-12), self.shape_mult,
                                          scale=self.scale)
            return out
        if self.split:                       # 'UN' alone: the free component
            nn = np.asarray(stats_.get('n_seg_merged', np.full(n, np.nan)), float)
            return out + self._comp_logpdf(self.lam, self.shape_mult, self.scale, nn, ibd1,
                                           np.isfinite(nn), np.isfinite(ibd1))
        lw = np.log(np.maximum(np.asarray(self.weights, float), 1e-300))
        return out + special.logsumexp(self._components(stats_) + lw[:, None], axis=0)

    def fit(self, stats_, w, w_distant=None):
        """Weighted M step (weights w per pair: the posterior of 'UN'); returns a new
        Background.  For the count model one EM step inside the mixture: responsibilities of
        the components, new weights, and the free component's moments.  With `split`,
        `w_distant` (the posterior of 'DS') drives the distant degrees' weights
        (`_fit_split`)."""
        if self.split:
            return self._fit_split(stats_, w, w_distant)
        w = np.asarray(w, float)
        ibd1 = np.asarray(stats_['ibd1'], float)
        ok = np.isfinite(ibd1) & (w > 0)
        if w[ok].sum() < 5:
            return self
        x2 = np.asarray(stats_.get('ibd2', np.full(ibd1.size, np.nan)), float)
        o2 = ok & np.isfinite(x2)
        ibd2_sd = self.ibd2_sd
        if w[o2].sum() >= 5:
            # scale of the half-normal part: weighted by its responsibility against the
            # background part of the density, floored as the library's (`learn.LEARNABLE`)
            x = np.maximum(x2[o2], 0.0)
            hn = Lb.zero_logpdf(x, self.ibd2_sd)
            tot = Lb.zero_logpdf(x, self.ibd2_sd, Lb.ZERO_EPS, Lb.ZERO_BG_CM / self.genome_cm)
            rw = w[o2] * np.exp(math.log1p(-Lb.ZERO_EPS) + hn - tot)
            if rw.sum() >= 5:
                ibd2_sd = max(math.sqrt(np.average(x ** 2, weights=rw)), IBD2_SD_FLOOR)
        if self.kind == 'gamma':
            m = np.average(ibd1[ok], weights=w[ok])
            v = np.average((ibd1[ok] - m) ** 2, weights=w[ok])
            return replace(self, shape_mult=m * m / max(v, 1e-12), scale=max(v, 1e-12) / m,
                           ibd2_sd=ibd2_sd)
        nn = np.asarray(stats_['n_seg_merged'], float)
        ok &= np.isfinite(nn) & (nn >= 1)
        if w[ok].sum() < 5:
            return self
        sub = {k: np.asarray(v, float)[ok] for k, v in stats_.items() if k in ('ibd1',
                                                                               'n_seg_merged')}
        lw = np.log(np.maximum(np.asarray(self.weights, float), 1e-300))
        lc = self._components(sub) + lw[:, None]
        r = np.exp(lc - special.logsumexp(lc, axis=0, keepdims=True))
        ww = w[ok]
        cw = (r * ww[None, :]).sum(axis=1)
        weights = tuple(float(x) for x in np.maximum(cw / cw.sum(), 1e-6))
        wf = ww * r[-1]
        out = replace(self, weights=weights, ibd2_sd=ibd2_sd)
        if wf.sum() < 5:
            return out
        k = np.rint(sub['n_seg_merged'])
        mbar = float(np.average(k, weights=wf))
        lam = _zt_poisson_lambda(mbar)
        ex = np.maximum(self.genome_cm * sub['ibd1'] - k * self.min_cm, 1e-6)
        kt = float((wf * ex).sum() / (wf * k).sum())
        kt2 = float(np.average((ex - kt * k) ** 2 / k, weights=wf))
        theta = max(kt2 / kt, 1e-3)
        return replace(out, lam=lam, shape_mult=kt / theta, scale=theta)

    def _ibd2_sd_fit(self, stats_, w):
        """The half-normal scale of IBD2 from pairs weighted by w (see `fit`)."""
        ibd1 = np.asarray(stats_['ibd1'], float)
        x2 = np.asarray(stats_.get('ibd2', np.full(ibd1.size, np.nan)), float)
        o2 = np.isfinite(ibd1) & (w > 0) & np.isfinite(x2)
        if w[o2].sum() < 5:
            return self.ibd2_sd
        x = np.maximum(x2[o2], 0.0)
        hn = Lb.zero_logpdf(x, self.ibd2_sd)
        tot = Lb.zero_logpdf(x, self.ibd2_sd, Lb.ZERO_EPS, Lb.ZERO_BG_CM / self.genome_cm)
        rw = w[o2] * np.exp(math.log1p(-Lb.ZERO_EPS) + hn - tot)
        if rw.sum() < 5:
            return self.ibd2_sd
        return max(math.sqrt(np.average(x ** 2, weights=rw)), IBD2_SD_FLOOR)

    def _fit_split(self, stats_, w_un, w_ds):
        """M step with a class 'DS' of its own: the distant degrees' weights from the 'DS'
        posteriors (responsibilities within the class, shrunk toward `prior` with `pseudo`
        pairs), the free component's moments from the 'UN' posteriors, and the IBD2 scale
        from both."""
        w_un = np.asarray(w_un, float)
        w_ds = np.zeros_like(w_un) if w_ds is None else np.asarray(w_ds, float)
        out = replace(self, ibd2_sd=self._ibd2_sd_fit(stats_, w_un + w_ds))
        ibd1 = np.asarray(stats_['ibd1'], float)
        ok = np.isfinite(ibd1) & (w_ds > 1e-6)
        if self.distant and w_ds[ok].sum() >= 1e-3:
            lw = np.log(np.maximum(np.asarray(self.weights, float), 1e-300))
            lc = self._distant_components(stats_)[:, ok] + lw[:, None]
            r = np.exp(lc - special.logsumexp(lc, axis=0, keepdims=True))
            v0 = np.asarray(self.prior, float) if self.prior else \
                np.full(len(self.distant), 1.0 / len(self.distant))
            v = (r @ w_ds[ok] + self.pseudo * v0) / (w_ds[ok].sum() + self.pseudo)
            out = replace(out, weights=tuple(float(x) for x in np.maximum(v / v.sum(), 1e-12)))
        ok = np.isfinite(ibd1) & (w_un > 0)
        if w_un[ok].sum() < 5:
            return out
        if self.kind == 'gamma':
            m = np.average(ibd1[ok], weights=w_un[ok])
            v = np.average((ibd1[ok] - m) ** 2, weights=w_un[ok])
            return replace(out, shape_mult=m * m / max(v, 1e-12), scale=max(v, 1e-12) / m)
        nn = np.asarray(stats_['n_seg_merged'], float)
        ok &= np.isfinite(nn) & (nn >= 1)
        wf = w_un[ok]
        if wf.sum() < 5:
            return out
        k = np.rint(nn[ok])
        lam = _zt_poisson_lambda(float(np.average(k, weights=wf)))
        ex = np.maximum(self.genome_cm * ibd1[ok] - k * self.min_cm, 1e-6)
        kt = float((wf * ex).sum() / (wf * k).sum())
        kt2 = float(np.average((ex - kt * k) ** 2 / k, weights=wf))
        theta = max(kt2 / kt, 1e-3)
        return replace(out, lam=lam, shape_mult=kt / theta, scale=theta)

    @staticmethod
    def _distant_theory(lib, d_max, n_distant, min_cm, ratio=1.0, family=None):
        """(distant, prior, member lists) of the theory components for degrees d_max + 1 to
        d_max + n_distant: per degree an equal mixture over its collateral member types
        (identical members merged) of an ERSA count (times `ratio`) and an exponential length
        beyond the threshold with mean 100 / m cM; and the prior weights
        $v^0_d \\propto N_d\\,P(\\text{listed} \\mid d)$ (Poisson listing, `distant.degree_weights`
        for $N_d$)."""
        from . import distant as Di
        distant, prior, members = [], [], []
        for d in range(d_max + 1, d_max + 1 + int(n_distant)):
            mem = {}
            cm = []
            for c in P.degree_members(d):
                u, v, a = T.parse_code(c)
                if u == 0 or v == 0:
                    continue                         # collateral members, as the library
                cm.append(c)
                lam = ratio * float(Lb.ersa_count(c, lib.genome_cm, lib.n_chrom, min_cm))
                key = (round(lam, 9), 100.0 / (u + v))
                mem[key] = mem.get(key, 0) + 1
            tot = sum(mem.values())
            comps = tuple((lam, sc, cnt / tot) for (lam, sc), cnt in mem.items())
            distant.append((d, comps))
            p_list = sum(wm * -math.expm1(-lam) for lam, _, wm in comps)
            prior.append(Di.degree_weights(d, family)[1] * p_list)
            members.append(cm)
        prior = np.asarray(prior, float)
        return tuple(distant), tuple((prior / prior.sum()).tolist()), members

    @classmethod
    def initial(cls, kind, stats_, lib, min_cm, d_max, n_distant=6, split=False, family=None):
        """A starting value.  Count model: theory components for degrees d_max + 1 to
        d_max + n_distant (ERSA means scaled and overdispersed as the library's deepest
        degree class, `distant_count_shape`) and a free component started from the pairs
        sharing least (total IBD below the mean of degree d_max + 2), equal weights.

        With `split` (a class 'DS' of its own, D-0063) the distant weights start at their
        prior $v^0_d \\propto N_d\\,P(\\text{listed} \\mid d)$.  For 'gamma' (king_seg, which has
        no segment counts and no fitted degree class to borrow a shape from) the distant
        components use the profile's segment threshold (`min_mb`, 1 Mb taken as 1 cM) and an
        overdispersion per degree from the Hill and Weir variance (`distant.sharing_shape`,
        thinned at the threshold: $\\varphi_t = \\varphi\\,e^{-m t / 100}$); a pair is taken as
        listed when it has one segment above the threshold, which approximates KING's own
        rule (a segment of at least 10 Mb)."""
        min_cm = float(min_cm or 0.0)
        ibd1 = np.asarray(stats_['ibd1'], float)
        low = np.isfinite(ibd1) & (ibd1 < 2.0 ** (1 - (d_max + 2)))
        if kind != 'segments':
            bg = cls('gamma', shape_mult=1.0, scale=2.0 ** (1 - (d_max + 2)), min_cm=min_cm,
                     genome_cm=lib.genome_cm)
            if split:
                from . import distant as Di
                t = float(min_cm or lib.profile.get('min_mb') or 0.0)
                distant, prior, members = cls._distant_theory(lib, d_max, n_distant, t,
                                                              family=family)
                chrom = Di.chrom_lengths(lib.genome_cm, lib.n_chrom)
                phis = []
                for mem in members:
                    v = []
                    for c in mem:
                        u, vv, _ = T.parse_code(c)
                        phi = Di.sharing_shape(c, chrom)['phi']
                        v.append(phi * math.exp(-(u + vv) * t / 100.0))
                    phis.append(float(np.mean(v)))
                bg = replace(bg, min_cm=t, distant=distant, weights=prior, prior=prior,
                             phis=tuple(phis), split=True)
            return bg.fit(stats_, low.astype(float)) if low.sum() >= 20 else bg
        ratio, phi = distant_count_shape(lib, d_max, min_cm)
        distant, prior, _ = cls._distant_theory(lib, d_max, n_distant, min_cm, ratio, family)
        k = len(distant) + 1
        if split:
            bg = cls('count', min_cm=min_cm, genome_cm=lib.genome_cm, distant=distant,
                     weights=prior, phi=phi, split=True, prior=prior)
        else:
            bg = cls('count', min_cm=min_cm, genome_cm=lib.genome_cm, distant=distant,
                     weights=tuple([1.0 / k] * k), phi=phi)
        if low.sum() >= 20:
            nn = np.asarray(stats_['n_seg_merged'], float)
            ok = low & np.isfinite(nn) & (nn >= 1)
            if ok.sum() >= 20:
                kk = np.rint(nn[ok])
                ex = np.maximum(lib.genome_cm * ibd1[ok] - kk * min_cm, 1e-6)
                kt = float(ex.sum() / kk.sum())
                kt2 = float(np.mean((ex - kt * kk) ** 2 / kk))
                theta = max(kt2 / kt, 1e-3)
                bg = replace(bg, lam=_zt_poisson_lambda(float(kk.mean())),
                             shape_mult=kt / theta, scale=theta)
        return bg


def _zt_count_logpmf(k, lam, phi=0.0):
    """$\\log P(n = k \\mid n \\ge 1)$ for a Poisson count with mean lam (phi = 0) or a
    negative binomial with mean lam and variance $\\lambda (1 + \\phi)$ (size
    $r = \\lambda / \\phi$)."""
    k = np.asarray(k, float)
    if phi < 1e-6:
        return k * math.log(lam) - lam - special.gammaln(k + 1) - math.log(-math.expm1(-lam))
    r = lam / phi
    lq = -math.log1p(phi)                       # log of r / (r + lam)
    l1q = math.log(phi) - math.log1p(phi)       # log of lam / (r + lam)
    return (special.gammaln(k + r) - special.gammaln(r) - special.gammaln(k + 1) + r * lq
            + k * l1q - math.log(-math.expm1(r * lq)))


def distant_count_shape(lib, d_max, min_cm):
    """(ratio, phi) for the background's theory components, from the library's deepest
    degree class up to d_max: `ratio` the mean over its members of the fitted segment count
    over ERSA's (`library.ersa_count`), `phi` the mean of $\\lambda / \\text{size}$ (the
    overdispersion of a negative binomial, $\\mathrm{Var}(n) = \\lambda(1 + \\phi)$; 0 for a
    Poisson member).  (1, 0), ERSA's own Poisson, when the library has no degree class.

    Counts of distant relatives are overdispersed (the segments of one surviving stretch of
    chromosome cluster); in popstatgensim pedigrees $\\phi$ is 0.15 to 0.3 for degrees 6 to 11
    and the fitted mean 0.97 to 1.05 of ERSA's.  A Poisson background makes distant pairs with
    many segments look like the deepest explicit degree."""
    have = sorted(T.get_type(c).degree for c in lib.codes if T.is_degree_class(c)
                  and T.get_type(c).degree <= d_max)
    if not have:
        return 1.0, 0.0
    cm = lib.entry(T.degree_class(have[-1])).get('count_model')
    if not cm:
        return 1.0, 0.0
    ratios, phis = [], []
    for c in cm['components']:
        th = Lb.ersa_count(c['member'], lib.genome_cm, lib.n_chrom, min_cm)
        if th:
            ratios.append(c['mean'] / th)
        phis.append(c['mean'] / c['size'] if c['family'] == 'negbin' and c['size'] else 0.0)
    ratio = float(np.mean(ratios)) if ratios else 1.0
    return ratio, float(np.mean(phis))


def _zt_poisson_lambda(mbar):
    """lambda with lambda / (1 - exp(-lambda)) = mbar (mbar > 1); small for mbar <= 1."""
    if mbar <= 1.0 + 1e-6:
        return 1e-3
    lam = mbar
    for _ in range(50):
        e = math.exp(-lam)
        f = lam / (1 - e) - mbar
        df = (1 - e - lam * e) / (1 - e) ** 2
        lam_new = max(lam - f / df, 1e-6)
        if abs(lam_new - lam) < 1e-10:
            break
        lam = lam_new
    return lam


# ---- matrices -------------------------------------------------------------------------------

def loglik_matrix(pd, codes, lib, nuisance=None, background=None, ages=None, distant=None):
    """(n, K) log likelihoods of the rows under each code (canonical columns computed once;
    'UN' from the library when it has one, else from `background`; 'DS' from `distant` (a
    `distant.KinshipDistant`) when given, else from `background.loglik_distant`).

    With `ages` (an `ages.Ages`), a degree class whose library density is a mixture over
    member types is scored as that mixture with each pair's own weights
    (`member_log_weights`), $\\log \\sum_m \\pi_{ijm} f_m(t_{ij})$, so that with the prior
    matrix's $N_d\\, g_d(\\Delta_{ij})$ the pair's joint is the mixture of products
    $\\sum_m N_m\\, g_m(\\Delta_{ij})\\, f_m(t_{ij})$.  Without, the library's own (equal)
    weights."""
    out = np.zeros((pd.n, len(codes)))
    canon = {}
    mixed = class_member_logliks(pd, codes, lib, nuisance) if ages is not None else {}
    for q, c in enumerate(codes):
        if q in mixed:
            continue
        if c == T.DISTANT:
            if distant is not None:
                out[:, q] = distant.loglik(pd.stats, lib._nuis(nuisance), lib)
            elif background is not None and background.split:
                out[:, q] = background.loglik_distant(pd.stats)
            else:
                raise ValueError('a distant model is needed for DS with library %s' % lib.name)
            continue
        if c == T.UNRELATED and not lib.has(c):
            if background is None:
                raise ValueError('a background model is needed for UN with library %s' % lib.name)
            out[:, q] = background.loglik(pd.stats)
            continue
        canon.setdefault(Lb.canonical(c), []).append(q)
    if canon:
        cc = list(canon)
        L = lib.loglik(pd.stats, cc, nuisance)
        for k, c in enumerate(cc):
            out[:, canon[c]] = L[:, [k]]
    if mixed:
        mix_class_columns(out, pd, codes, lib, ages, mixed)
    return out


def member_map(lib, code):
    """[(member, columns)] for a degree class: each member type of the prior
    (`priors.degree_members`, both orientations, lineal types included) with the columns of
    `library.Library.members(code)` whose density it takes: its own canonical code where the
    library has it, else the fitted member with the same number of meioses ($u + v$) and of
    common ancestors ($a$), the one nearest in $|u - v|$; else every column (the class's
    mixture, equal weights)."""
    lm = list(lib.members(code))
    parsed = [T.parse_code(c) for c in lm]
    out = []
    for m in P.degree_members(T.get_type(code).degree):
        c = Lb.canonical(m)
        if c in lm:
            out.append((m, [lm.index(c)]))
            continue
        u, v, a = T.parse_code(c)
        near = [(abs((x - y) - (u - v)), k) for k, (x, y, z) in enumerate(parsed)
                if x + y == u + v and z == a]
        out.append((m, [min(near)[1]] if near else list(range(len(lm)))))
    return out


def member_log_weights(pd, code, lib, ages):
    """(n, M) log weights of a degree class's library members for each row:
    $\\pi_{ijm} = N_m\\, g_m(\\Delta_{ij}) / \\sum_{m'} N_{m'}\\, g_{m'}(\\Delta_{ij})$ summed over
    the prior's members that take column m (`member_map`), with $N_m$ from
    `priors.n_relatives` and $g_m$ the member's birth-year gap density with unknown sexes along
    the path (`ages.Ages.log_density_pairs`, averaged over the cohort's birth years where an
    age is missing).  In a one-generation recruitment window nearly every degree-5 pair of
    the cohort is a second cousin, and the age gap says so."""
    mm = member_map(lib, code)
    M = len(lib.members(code))
    unk = np.full(pd.n, -1, dtype=np.int8)
    acc = [[] for _ in range(M)]
    for m, cols in mm:
        s = np.full(pd.n, math.log(P.n_relatives(m, ages.family)) - math.log(len(cols)))
        if pd.ages_known:                # else the members' expected counts alone
            s = s + ages.log_density_pairs(m, pd.b1, pd.b2, unk, unk, pd.extra_var, pd.hist)
        s = np.where(np.isfinite(s), s, -np.inf)
        for k in cols:
            acc[k].append(s)
    lw = np.array([special.logsumexp(np.array(a), axis=0) if a else np.full(pd.n, -np.inf)
                   for a in acc]).T
    z = special.logsumexp(lw, axis=1, keepdims=True)
    bad = ~np.isfinite(z[:, 0])
    out = lw - np.where(bad[:, None], 0.0, z)
    if bad.any():                        # no usable age density: the library's own weights
        out[bad] = -math.log(M)
    return out


def class_member_logliks(pd, codes, lib, nuisance=None):
    """{column: (n, M) member log likelihoods} for the codes that are degree classes with
    more than one member in the library (`library.Library.member_loglik`)."""
    out = {}
    for q, c in enumerate(codes):
        if T.is_degree_class(c) and lib.has(c) and len(lib.members(c)) > 1:
            out[q] = lib.member_loglik(pd.stats, c, nuisance)[1]
    return out


def mix_class_columns(L, pd, codes, lib, ages, member_ll):
    """Set the degree-class columns of L (n, K) to their age-weighted member mixtures, from
    `class_member_logliks`; in place, returns L."""
    for q, Lm in member_ll.items():
        lw = member_log_weights(pd, codes[q], lib, ages)
        L[:, q] = special.logsumexp(Lm + lw, axis=1)
    return L


def prior_matrix(pd, codes, ages):
    """(n, K) $\\log N_R + \\log g_R(\\Delta)$ per row and code ('UN' and 'DS': 0, their rates
    carry everything), with missing ages
    averaged over the cohort's birth years.  When nobody in the cohort has a birth year
    (`PairData.ages_known` False) there is no distribution to average over and the age factor
    is left out: $\\log N_R$ alone."""
    out = np.zeros((pd.n, len(codes)))
    for q, c in enumerate(codes):
        if c in (T.UNRELATED, T.DISTANT):
            continue
        out[:, q] = math.log(P.n_relatives(c, ages.family))
        if pd.ages_known:
            out[:, q] += ages.log_density_pairs(c, pd.b1, pd.b2, pd.sex1, pd.sex2,
                                                pd.extra_var, pd.hist)
    return out


def absent_logp(lib, code, rule='', nuisance=None):
    """$\\log P(\\text{no row} \\mid R)$ = log(1 - `p_included(code, rule)`): the absent-pair
    term for a relationship implied between two people of the universe with no row (design
    section 2.3; applied by the pedigree layer).  'UN' and 'DS' give 0 (absence is
    expected)."""
    if code in (T.UNRELATED, T.DISTANT) or not lib.has(code):
        return 0.0
    p = lib.p_included(code, rule, nuisance)
    return math.log(max(1.0 - p, 1e-300))


def truth_class(code, degree, d_max, d_distant=None):
    """Map a true type (popstatgensim's `pair_types` code, from id1's view, and its degree)
    to the scored class: explicit codes as they are ('DFC' to 'u2v2a4'), other degrees 4 to
    d_max to 'deg{d}', degrees d_max + 1 to `d_distant` to 'DS' (when given), degrees above
    and 'UN' to 'UN', and 'CX' kept as 'CX'."""
    code = str(code)
    if code == 'DFC':
        return 'u2v2a4'
    if code in ('UN', 'CX'):
        return code
    d = int(degree)
    if d > d_max:
        return T.DISTANT if d_distant is not None and d <= d_distant else T.UNRELATED
    if d >= 4:
        return T.degree_class(d)
    if code in T.TYPES:
        return code
    return 'CX'


# ---- result -------------------------------------------------------------------------------

@dataclass
class PairResult:
    """Layer-1 output.

    codes       list of the scored codes (columns)
    data        the PairData scored
    post        (n, K) posterior probabilities
    loglik      (n, K) log likelihoods (a degree class's is its members' mixture with the
                pair's own age weights, `loglik_matrix`); logprior (n, K) normalized log prior
    params      the learned / default / user `learn.SampleParams`
    history     list of dicts per EM iteration (marginal log likelihood, rates, ...)
    library     the Library used
    d_distant   D, the last degree of the distant class 'DS' (None: no 'DS')
    """
    codes: list
    data: PairData
    post: np.ndarray
    loglik: np.ndarray
    logprior: np.ndarray
    params: object
    history: list = field(default_factory=list)
    library: object = None
    d_distant: object = None

    @property
    def degrees(self):
        """Degree per column (-1 for 'DS' and 'UN')."""
        return T.degree_array(self.codes)

    def degree_probs(self, d_max=None):
        """((n, D) probabilities, labels) by degree: '0', '1', ..., 'DS' (when scored) and
        'UN' (`degree_labels`)."""
        lab = degree_labels(self.codes)
        labels = degree_label_order(lab)
        out = np.zeros((self.post.shape[0], len(labels)))
        for k, g in enumerate(labels):
            out[:, k] = self.post[:, lab == g].sum(axis=1)
        return out, labels

    def top(self):
        """(codes, p) of each pair's most probable type."""
        k = self.post.argmax(axis=1)
        return np.array(self.codes)[k], self.post[np.arange(k.size), k]

    def table(self, min_p=0.01):
        """The schema 'pairs' table: rows with p >= min_p plus one 'other' row per pair holding
        the rest; `p` and `p_pairwise` are both the layer-1 value until the pedigree layer."""
        keep = self.post >= min_p
        r, c = np.nonzero(keep)
        pv = self.post[r, c]
        rest = 1.0 - np.bincount(r, weights=pv, minlength=self.post.shape[0])
        rr = np.r_[r, np.arange(self.post.shape[0])]
        ty = np.r_[np.array(self.codes, dtype=object)[c], np.full(self.post.shape[0], S.OTHER,
                                                                 dtype=object)]
        pp = np.r_[pv, np.maximum(rest, 0.0)]
        order = np.lexsort((np.r_[c, np.full(self.post.shape[0], len(self.codes))], rr))
        t = {'id1': self.data.id1[rr][order], 'id2': self.data.id2[rr][order],
             'type': ty[order].astype(str), 'orientation': np.full(order.size, ''),
             'p': pp[order], 'p_pairwise': pp[order]}
        return S.validate_table('pairs', t)

    def absent_logp(self, code, rule=None):
        """`absent_logp` with this result's library, nuisance values and the profile's
        inclusion rule (default)."""
        rule = self.data.profile.inclusion_rule if rule is None else rule
        lib_rule = _library_rule(rule)
        return absent_logp(self.library, code, lib_rule, self.params.nuisance)


def degree_labels(codes):
    """The degree label of each code: str(degree), 'DS' for the distant class, and 'UN' for
    'UN' and anything else without a degree."""
    out = []
    for c in codes:
        d = T.get_type(c).degree
        out.append(str(d) if d is not None else (T.DISTANT if c == T.DISTANT else 'UN'))
    return np.array(out, dtype=object)


def degree_label_order(labels):
    """Degree labels present, in order: degrees ascending, then 'DS', then 'UN' (always)."""
    s = set(np.asarray(labels).tolist())
    ds = sorted(int(x) for x in s if x not in ('DS', 'UN'))
    return [str(d) for d in ds] + (['DS'] if 'DS' in s else []) + ['UN']


def _library_rule(rule):
    """Inclusion rules the library understands ('degree<=d', '<stat> >= x'); KING's own
    listing text and the segments rule 'n_seg_merged>=1' are the library's `p_listed`."""
    rule = (rule or '').replace(' ', '')
    if rule.startswith('degree<=') or rule.startswith('kinship'):
        return rule
    return ''


def infer_pairs(inp, *, profile=None, d_max=None, learn=True, params=None, library=None,
                n_iter=30, tol=1e-6, verbose=False, age_weighted_classes=True,
                d_distant=D_DISTANT_DEFAULT):
    """Layer-1 pair posteriors with the sample's parameters learned by EM.

    Parameters
    ----------
    inp : PedInput
        Validated input; individuals should carry sex and birth_year where known.
    profile : str, optional
        Key of the evidence profile whose rows are scored (default the richest present).
    d_max : int, optional
        Largest degree class (default 6 for segments, 4 for KING profiles; capped by the
        library).
    learn : bool or sequence of str
        True learns everything not set by the user ('rates', 'enrich', 'ages', 'nuisance',
        'background'); a sequence learns those; False uses the defaults (and user values).
    params : dict, optional
        User-set sample-level values, overriding `inp.params` (see `learn.SampleParams`;
        each is kept and marked 'user'): {'ages': {...}, 'family': {...}, 'rates': {...}, 'enrich': {...},
        'nuisance': {...}, 'background': {...}}.
    library : Library, optional
        Default `library.load(profile)`.
    age_weighted_classes : bool
        Score each degree class as the mixture of its member types weighted by their expected
        counts and the pair's birth-year gap (default; see the module notes); False uses the
        library's equal weights over members, independent of the gap.
    d_distant : int or None
        D: degrees d_max + 1 to D form the distant class 'DS' and higher degrees are
        unrelated ('UN'), decision D-0063 (default `D_DISTANT_DEFAULT`).  None, or a value
        not above d_max, gives the type space without 'DS' (every degree beyond d_max is
        'UN').

    Returns
    -------
    PairResult
    """
    from . import learn as Le
    pd = PairData.from_input(inp, profile)
    lib = Lb.load(pd.profile) if library is None else library
    if d_max is None:
        d_max = D_MAX_DEFAULT[pd.kind]
    have = [T.get_type(c).degree for c in lib.codes if T.is_degree_class(c)]
    d_max = int(min(d_max, max(have))) if have else 3
    if d_distant is not None and int(d_distant) <= d_max:
        d_distant = None
    codes = type_space(lib, d_max, distant=d_distant is not None)
    user = dict(inp.params or {})
    if params:
        user.update(params)
    sp, post, L, lp, hist = Le.fit(pd, lib, codes, user=user, learn=learn, n_iter=n_iter,
                                   tol=tol, d_max=d_max, verbose=verbose,
                                   age_weighted_classes=age_weighted_classes,
                                   d_distant=d_distant)
    return PairResult(codes=codes, data=pd, post=post, loglik=L, logprior=lp, params=sp,
                      history=hist, library=lib,
                      d_distant=None if d_distant is None else int(d_distant))
