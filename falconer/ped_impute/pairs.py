"""Layer 1 of pedImpute: pair posteriors (design sections 2.5 and 3.1).

For every row of the pair table, over the type space of `priors.explicit_space` (explicit
types through degree 3 in both orientations, degree classes 'deg4' ... 'deg{d_max}', and 'UN'),

$$P(R \\mid t_{ij}, b_i, b_j) \\propto r_{d(R)}\\, e_R\\, N_R\\, g_R(b_j - b_i)\\; L_R(t_{ij}),$$

with $L_R$ from the likelihood library (`library.Library.loglik`, which includes the
probability that a type-R pair is listed at all), $N_R$ and $g_R$ from `priors` and `ages`,
and the per-degree rates $r_d$, enrichments $e_R$, age parameters and nuisance parameters
learned by `learn.fit` (the EM of section 3.1) unless set by the user.  'CX' has no density and
is not scored.

Listed pairs only.  The rows are the pairs the tool listed.  Conditioning on being listed is
exact for them: $P(R \\mid \\text{listed}, t) \\propto P(R)\\,P(\\text{listed} \\mid R)\\,
f(t \\mid R, \\text{listed})$ and the library's `loglik` is the last two factors.  So the rates
learned here are rates in the whole sample, as long as `p_listed` is right.  Pairs with no row
carry evidence through $1 - $ `p_included` (`absent_logp`), which the pedigree layer applies
to implied relationships.

Background ('UN') for segment profiles.  The library has no density for unrelated pairs that
share segments by distant relatedness (S3 section 4.4).  `Background` supplies one, in the
ERSA form: the number of merged segments of a listed background pair is zero-truncated Poisson
with mean parameter $\\lambda$, the total length exceeds $n\\,t_{\\min}$ by a gamma
$\\Gamma(\\kappa n, \\theta)$, and IBD2 is a half-normal at zero; its parameters are learned in
the sample and its listing probability is absorbed into $r_{UN}$.  For `king_seg` (no counts)
the background is a gamma on IBD1.  `king_kin` has its own 'UN' density in the library.

One profile at a time.  A pair table may carry several profiles (KING's `king_kin` and
`king_seg` rows of the same pair); their statistics come from the same genotypes and are not
independent, so layer 1 scores the rows of one profile: by default the richest present
('segments' > 'king_seg' > 'king_kin').

Public names: PairData, Background, PairResult, infer_pairs, type_space, loglik_matrix,
prior_matrix, absent_logp, truth_class.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import special, stats

from . import ages as A
from . import library as Lb
from . import priors as P
from . import schema as S
from . import types as T

__all__ = ['PairData', 'Background', 'PairResult', 'infer_pairs', 'type_space',
           'loglik_matrix', 'prior_matrix', 'absent_logp', 'truth_class', 'D_MAX_DEFAULT']

D_MAX_DEFAULT = {'segments': 6, 'king_seg': 4, 'king_kin': 4}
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
            hist = (np.array([0.0]), np.array([1.0]))
            window = (-np.inf, np.inf)
        n_people = len(inp.universe['iid']) if inp.universe is not None else len(iid)
        return cls(id1=id1, id2=id2, row1=row1, row2=row2, stats=st, b1=by[row1], b2=by[row2],
                   sex1=sex[row1], sex2=sex[row2], extra_var=bsd[row1] ** 2 + bsd[row2] ** 2,
                   key=profile, profile=ep, kind=kind, hist=hist, window=window,
                   n_people=n_people)

    def subset(self, rows):
        """A PairData of some rows."""
        rows = np.asarray(rows)
        kw = {f: getattr(self, f)[rows] for f in ('id1', 'id2', 'row1', 'row2', 'b1', 'b2',
                                                  'sex1', 'sex2', 'extra_var')}
        return PairData(stats={s: v[rows] for s, v in self.stats.items()}, key=self.key,
                        profile=self.profile, kind=self.kind, hist=self.hist,
                        window=self.window, n_people=self.n_people, **kw)


def type_space(lib, d_max):
    """The scored codes for a library: `priors.explicit_space(d_max)` restricted to types the
    library has (any orientation), 'UN' always (a background model supplies it where the
    library lacks it)."""
    out = []
    for c in P.explicit_space(d_max):
        if c == T.UNRELATED or lib.has(c):
            out.append(c)
    return out


# ---- background ----------------------------------------------------------------------------

@dataclass
class Background:
    """Density of listed pairs that are not relatives through degree d_max (the 'UN' class)
    for profiles whose library has none (see the module notes).

    kind        'count' (segments: count, length, IBD2) or 'gamma' (king_seg: IBD1, IBD2)
    lam         zero-truncated Poisson parameter of the merged segment count
    shape_mult  gamma shape per segment of the length beyond the threshold (count), or the
                gamma shape of IBD1 (gamma)
    scale       gamma scale (cM for count; IBD1 units for gamma)
    ibd2_sd     half-normal scale of IBD2
    min_cm      the threshold t_min; genome_cm the map length
    """
    kind: str
    lam: float = 1.2
    shape_mult: float = 1.0
    scale: float = 2.0
    ibd2_sd: float = 0.002
    min_cm: float = 0.0
    genome_cm: float = 3560.0

    def to_dict(self):
        return {'kind': self.kind, 'lam': self.lam, 'shape_mult': self.shape_mult,
                'scale': self.scale, 'ibd2_sd': self.ibd2_sd}

    def loglik(self, stats_):
        """Log density per pair, in the units of the library's densities."""
        ibd1 = np.asarray(stats_.get('ibd1'), float)
        n = ibd1.size
        out = np.zeros(n)
        if 'ibd2' in stats_:
            x2 = np.asarray(stats_['ibd2'], float)
            ok = np.isfinite(x2)
            out[ok] += math.log(2.0) + stats.norm.logpdf(np.maximum(x2[ok], 0.0), 0.0,
                                                         self.ibd2_sd)
        if self.kind == 'gamma':
            ok = np.isfinite(ibd1)
            out[ok] += stats.gamma.logpdf(np.maximum(ibd1[ok], 1e-12), self.shape_mult,
                                          scale=self.scale)
            return out
        g = self.genome_cm
        lam = max(self.lam, 1e-6)
        lz = math.log(-math.expm1(-lam))
        nn = np.asarray(stats_.get('n_seg_merged', np.full(n, np.nan)), float)
        has_n, has_l = np.isfinite(nn), np.isfinite(ibd1)
        both = has_n & has_l
        if both.any():
            k = np.maximum(np.rint(nn[both]), 1.0)
            ex = g * ibd1[both] - k * self.min_cm
            lp = k * math.log(lam) - lam - special.gammaln(k + 1) - lz
            lg = np.where(ex > 0, stats.gamma.logpdf(np.maximum(ex, 1e-9), self.shape_mult * k,
                                                     scale=self.scale) + math.log(g), -50.0)
            out[both] += lp + lg
        only_l = has_l & ~has_n
        if only_l.any():
            ks = np.arange(1, 40, dtype=float)
            lp = ks * math.log(lam) - lam - special.gammaln(ks + 1) - lz
            ex = g * ibd1[only_l][:, None] - ks[None, :] * self.min_cm
            lg = np.where(ex > 0, stats.gamma.logpdf(np.maximum(ex, 1e-9),
                                                     self.shape_mult * ks[None, :],
                                                     scale=self.scale) + math.log(g), -np.inf)
            out[only_l] += special.logsumexp(lp[None, :] + lg, axis=1)
        only_n = has_n & ~has_l
        if only_n.any():
            k = np.maximum(np.rint(nn[only_n]), 1.0)
            out[only_n] += k * math.log(lam) - lam - special.gammaln(k + 1) - lz
        return out

    def fit(self, stats_, w):
        """Weighted M-step (weights w per pair); returns a new Background."""
        w = np.asarray(w, float)
        ibd1 = np.asarray(stats_['ibd1'], float)
        ok = np.isfinite(ibd1) & (w > 0)
        if w[ok].sum() < 5:
            return self
        x2 = np.asarray(stats_.get('ibd2', np.full(ibd1.size, np.nan)), float)
        o2 = ok & np.isfinite(x2)
        ibd2_sd = self.ibd2_sd
        if w[o2].sum() >= 5:
            ibd2_sd = max(math.sqrt(np.average(np.maximum(x2[o2], 0) ** 2, weights=w[o2])), 1e-5)
        if self.kind == 'gamma':
            m = np.average(ibd1[ok], weights=w[ok])
            v = np.average((ibd1[ok] - m) ** 2, weights=w[ok])
            return Background('gamma', shape_mult=m * m / max(v, 1e-12),
                              scale=max(v, 1e-12) / m, ibd2_sd=ibd2_sd,
                              min_cm=self.min_cm, genome_cm=self.genome_cm)
        nn = np.asarray(stats_['n_seg_merged'], float)
        ok &= np.isfinite(nn) & (nn >= 1)
        if w[ok].sum() < 5:
            return self
        ww, k = w[ok], np.rint(nn[ok])
        mbar = float(np.average(k, weights=ww))
        lam = _zt_poisson_lambda(mbar)
        ex = np.maximum(self.genome_cm * ibd1[ok] - k * self.min_cm, 1e-6)
        kt = float((ww * ex).sum() / (ww * k).sum())
        kt2 = float(np.average((ex - kt * k) ** 2 / k, weights=ww))
        theta = max(kt2 / kt, 1e-3)
        return Background('count', lam=lam, shape_mult=kt / theta, scale=theta,
                          ibd2_sd=ibd2_sd, min_cm=self.min_cm, genome_cm=self.genome_cm)

    @classmethod
    def initial(cls, kind, stats_, lib, min_cm, d_max):
        """A starting value from the pairs sharing least (total IBD below the mean of degree
        d_max + 2)."""
        bg = cls('count' if kind == 'segments' else 'gamma', min_cm=float(min_cm or 0.0),
                 genome_cm=lib.genome_cm)
        ibd1 = np.asarray(stats_['ibd1'], float)
        low = np.isfinite(ibd1) & (ibd1 < 2.0 ** (1 - (d_max + 2)))
        if low.sum() >= 20:
            bg = bg.fit(stats_, low.astype(float))
        elif kind == 'gamma':
            bg = cls('gamma', shape_mult=1.0, scale=2.0 ** (1 - (d_max + 2)),
                     min_cm=bg.min_cm, genome_cm=bg.genome_cm)
        return bg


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

def loglik_matrix(pd, codes, lib, nuisance=None, background=None):
    """(n, K) log likelihoods of the rows under each code (canonical columns computed once;
    'UN' from the library when it has one, else from `background`)."""
    out = np.zeros((pd.n, len(codes)))
    canon = {}
    for q, c in enumerate(codes):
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
    return out


def prior_matrix(pd, codes, ages):
    """(n, K) $\\log N_R + \\log g_R(\\Delta)$ per row and code ('UN': 0), with missing ages
    averaged over the cohort's birth years."""
    out = np.zeros((pd.n, len(codes)))
    for q, c in enumerate(codes):
        if c == T.UNRELATED:
            continue
        lg = ages.log_density_pairs(c, pd.b1, pd.b2, pd.sex1, pd.sex2, pd.extra_var, pd.hist)
        out[:, q] = math.log(P.n_relatives(c, ages.family)) + lg
    return out


def absent_logp(lib, code, rule='', nuisance=None):
    """$\\log P(\\text{no row} \\mid R)$ = log(1 - `p_included(code, rule)`): the absent-pair
    term for a relationship implied between two people of the universe with no row (design
    section 2.3; applied by the pedigree layer).  'UN' gives 0 (absence is expected)."""
    if code == T.UNRELATED or not lib.has(code):
        return 0.0
    p = lib.p_included(code, rule, nuisance)
    return math.log(max(1.0 - p, 1e-300))


def truth_class(code, degree, d_max):
    """Map a true type (popstatgensim's `pair_types` code, from id1's view, and its degree)
    to the scored class: explicit codes as they are ('DFC' to 'u2v2a4'), other degrees 4 to
    d_max to 'deg{d}', degrees above d_max and 'UN' to 'UN', and 'CX' kept as 'CX'."""
    code = str(code)
    if code == 'DFC':
        return 'u2v2a4'
    if code in ('UN', 'CX'):
        return code
    d = int(degree)
    if d > d_max:
        return T.UNRELATED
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
    loglik      (n, K) log likelihoods; logprior (n, K) normalized log prior
    params      the learned / default / user `learn.SampleParams`
    history     list of dicts per EM iteration (marginal log likelihood, rates, ...)
    library     the Library used
    """
    codes: list
    data: PairData
    post: np.ndarray
    loglik: np.ndarray
    logprior: np.ndarray
    params: object
    history: list = field(default_factory=list)
    library: object = None

    @property
    def degrees(self):
        """Degree per column (-1 for 'UN')."""
        return T.degree_array(self.codes)

    def degree_probs(self, d_max=None):
        """((n, D) probabilities, labels) by degree: '0', '1', ..., and 'UN'."""
        deg = self.degrees
        ds = sorted(set(deg[deg >= 0].tolist()))
        labels = [str(d) for d in ds] + ['UN']
        out = np.zeros((self.post.shape[0], len(labels)))
        for k, d in enumerate(ds):
            out[:, k] = self.post[:, deg == d].sum(axis=1)
        out[:, -1] = self.post[:, deg < 0].sum(axis=1)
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


def _library_rule(rule):
    """Inclusion rules the library understands ('degree<=d', '<stat> >= x'); KING's own
    listing text and the segments rule 'n_seg_merged>=1' are the library's `p_listed`."""
    rule = (rule or '').replace(' ', '')
    if rule.startswith('degree<=') or rule.startswith('kinship'):
        return rule
    return ''


def infer_pairs(inp, *, profile=None, d_max=None, learn=True, params=None, library=None,
                n_iter=30, tol=1e-6, verbose=False):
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
        User-set sample-level values, overriding `inp.params` (see `learn.SampleParams.
        from_user`): {'ages': {...}, 'family': {...}, 'rates': {...}, 'enrich': {...},
        'nuisance': {...}, 'background': {...}}.
    library : Library, optional
        Default `library.load(profile)`.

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
    codes = type_space(lib, d_max)
    user = dict(inp.params or {})
    if params:
        user.update(params)
    sp, post, L, lp, hist = Le.fit(pd, lib, codes, user=user, learn=learn, n_iter=n_iter,
                                   tol=tol, d_max=d_max, verbose=verbose)
    return PairResult(codes=codes, data=pd, post=post, loglik=L, logprior=lp, params=sp,
                      history=hist, library=lib)
