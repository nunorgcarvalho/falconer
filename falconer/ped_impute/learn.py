"""The sample's own parameters, learned by EM over the pair posteriors (design sections 2.4,
3.1 and 4.2).

E step: the layer-1 posteriors (`pairs`), with each degree class scored as the mixture of
its member types weighted by their expected counts and the pair's birth-year gap
(`pairs.loglik_matrix`), reweighted whenever the age parameters change.  M step, each value shrinking toward its default
with a stated pseudo-count, and never touching a value the user set:

* **rates per degree** $r_d$ (and $r_{UN}$).  The prior of type $R$ for pair $ij$ is
  $\\pi_{ijR} = r_{d(R)} e_R s_{ijR} / Z_{ij}$ with $s_{ijR} = N_R g_R(\\Delta_{ij})$ fixed.
  The rows are listed pairs only, so the likelihood is conditioned on listing: with $q_R$
  the probability that a pair of type $R$ is listed (`library.p_included` with the profile's
  inclusion rule; 1 for 'DS' and 'UN', whose rates are rates among listed pairs), a listed
  pair is of type $R$ with probability
  $r_{d(R)} e_R s_{ijR} q_R / Z'_{ij}$, $Z'_{ij} = \\sum_R r_{d(R)} e_R s_{ijR} q_R$.  With
  expected counts $n_R = \\sum_{ij} \\gamma_{ijR}$ and exposures
  $E_R = \\sum_{ij} s_{ijR} q_R / Z'_{ij}$, the update is the fixed point
  $r_d = (n_d + c_r) / (\\sum_{R \\in d} e_R E_R + c_r / \\bar r)$, which shrinks each degree's
  rate toward the common rate $\\bar r$ (the demographic model's split between degrees);
  $r_{UN}$ and $r_{DS}$ are not shrunk.  Default pseudo-count $c_r = 1$.
* **enrichments** $e_R$ per explicit type in a degree with several types:
  $e_R = (n_R + c_e) / (r_d E_R + c_e)$, a Gamma$(c_e, c_e)$ prior with mean 1; default
  $c_e = 20$ pairs.  Degree classes and 'UN' keep $e = 1$.
* **age parameters** from pairs whose posterior for parent-offspring or full sibling exceeds
  0.99: the density of $b_j$ given $b_i$ and the recruitment window (`ages.Ages.
  log_density_window`; a window keeps only close parent-offspring pairs, which would bias a
  plain average).  A parent-offspring pair is read from the parent's side, so $b_i$ is the
  parent's year: the child's year given the parent's follows the model whatever the cohort's
  distribution of birth years, while the parent's given the child's also depends on how the
  parents' years are spread (in a pedigree of generations they cluster, and conditioning on
  the child biased the means by several years at a 30-year window).  Full siblings are
  symmetric and use the approximation of a flat density of couple centers.  Maximized over $(\\mu_f, \\mu_m, \\log\\sigma_G, \\log\\sigma_S)$ with a normal
  prior at the defaults (SD 3 years for the means, 0.3 for the log SDs, at the default
  `age_pseudo` = 10; its precision scales with `age_pseudo`).  With a known participation
  by age at the visit (user value 'recruitment', `ages.Participation`) and visit years in the
  individuals table, the flat window is replaced, pair by pair, by that participation (the
  selection model of `ages`; D-0193).  Age values the user sets are held fixed (for UK Biobank
  the means and sd_interval come from external births data, and only sd_spacing is learned).
  Standard errors of the learned age values (`SampleParams.ages_se`) come from a numerical
  Hessian of the penalized likelihood at the optimum (the delta method on the log SDs).
* **nuisance parameters** of the library (`LEARNABLE`), one at a time by bounded 1-D
  maximization of the expected complete log likelihood plus a weak normal prior at the
  default; `ratio_fm` is never learned (1 in simulation, set about 1.6 for real data).
  The half-normal scale of IBD2 at zero is bounded below by 5e-4 (about 2 cM): on exact
  segments nearly every $k_2 = 0$ pair has IBD2 exactly 0 and the scale would collapse, and
  IBD2 from background sharing is the job of the density's background part
  (`library.zero_logpdf`), whose weight and mean (`ibd2_zero_eps`, `ibd2_zero_bg_cm`) are
  fixed.
* **background** ('UN' for segment profiles, or 'DS' when the type space has it):
  weighted moments (`pairs.Background.fit`, from the posteriors of its class); and the
  **distant class** 'DS' of `king_kin` (D-0063): the weights of its degrees, from the 'DS'
  posteriors with a Dirichlet pseudo-count toward their prior (`distant.KinshipDistant.fit`).

Provenance of every value: 'default', 'learned (n)' with n the effective number of pairs
behind it, or 'user'.

**The caller model** (`library` module notes; D-0108, D-0109) is not learned by this EM: it is
fitted once on pairs whose relationship is certain (`fit_caller`: maximum likelihood over the
library's densities of the pairs' known types, standard errors from the observed information)
and passed to `pairs.infer_pairs` as user nuisance values, held fixed.  Fitting it inside the
EM would let the posteriors it shapes choose its values (circular, D-0109).

Public names: SampleParams, LEARNABLE, fit, CallerFit, fit_caller, CALLER_FIT_DEFAULT.
"""
import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import optimize

from . import ages as A
from . import priors as P
from . import types as T

__all__ = ['SampleParams', 'LEARNABLE', 'fit', 'CallerFit', 'fit_caller', 'CALLER_FIT_DEFAULT']

# nuisance parameters learned per library: name -> (transform, prior sd on that scale, bounds)
LEARNABLE = {
    'segments': {'ibd2_zero_sd': ('log', 2.0, (5e-4, 0.05))},
    'king_seg': {'ibd2_zero_sd': ('log', 2.0, (5e-4, 0.05)),
                 'ibd2_scale': ('log', 0.5, (0.3, 3.0))},
    'king_kin': {'kinship_bias': ('id', 0.02, (-0.05, 0.05)),
                 'ibs0_scale': ('log', 0.5, (0.01, 0.5)),
                 'noise_scale': ('log', 1.0, (0.1, 10.0)),
                 'ibs0_floor_sd': ('log', 2.0, (1e-5, 0.02))},
}
KINDS = ('rates', 'enrich', 'ages', 'nuisance', 'background')


@dataclass
class SampleParams:
    """Sample-level values with provenance.

    rates       {group: r} with groups 'd0', 'd1', ... and 'UN' (see `group_of`)
    enrich      {code: e}
    ages        ages.AgeParams
    family      priors.FamilyModel (universal; user may set)
    nuisance    {name: value} for the library
    background  pairs.Background or None
    distant     distant.KinshipDistant ('DS' of king_kin) or None (segment profiles keep
                their 'DS' in `background`)
    recruitment ages.Participation (user) or None: the known participation by age at the
                visit used when age parameters are learned
    ages_se     {field: SE} of the learned age values (penalized-likelihood Hessian)
    provenance  {name: 'default' | 'learned (n)' | 'user'} for 'rates.<g>', 'enrich.<code>',
                'ages.<field>', 'family.<field>', 'nuisance.<name>', 'background'
    """
    rates: dict
    enrich: dict
    ages: object
    family: object
    nuisance: dict
    background: object = None
    provenance: dict = field(default_factory=dict)
    distant: object = None
    recruitment: object = None
    ages_se: dict = field(default_factory=dict)

    def to_dict(self):
        """Every value with its provenance, as plain JSON values."""
        out = {'rates': dict(self.rates), 'enrich': dict(self.enrich),
               'ages': self.ages.to_dict(), 'family': self.family.to_dict(),
               'nuisance': dict(self.nuisance),
               'background': None if self.background is None else self.background.to_dict(),
               'distant': None if self.distant is None else self.distant.to_dict(),
               'recruitment': None if self.recruitment is None else self.recruitment.to_dict(),
               'ages_se': dict(self.ages_se),
               'provenance': dict(self.provenance)}
        return out


def group_of(code):
    """Rate group of a code: 'd{degree}', 'DS' or 'UN'."""
    d = T.get_type(code).degree
    if d is None:
        return T.DISTANT if code == T.DISTANT else 'UN'
    return 'd%d' % d


def _apply_user(sp, user):
    """Set user values (dict of dicts) and mark them 'user'."""
    fixed = set()
    if not user:
        return sp, fixed
    if 'ages' in user:
        sp.ages = replace(sp.ages, **user['ages'])
        for k in user['ages']:
            sp.provenance['ages.' + k] = 'user'
            fixed.add('ages.' + k)
    if 'family' in user:
        sp.family = replace(sp.family, **user['family'])
        for k in user['family']:
            sp.provenance['family.' + k] = 'user'
    for part in ('rates', 'enrich', 'nuisance'):
        for k, v in (user.get(part) or {}).items():
            getattr(sp, part)[k] = float(v)
            sp.provenance['%s.%s' % (part, k)] = 'user'
            fixed.add('%s.%s' % (part, k))
    if user.get('recruitment'):
        sp.recruitment = A.Participation.from_dict(user['recruitment'])
        sp.provenance['recruitment'] = 'user'
    if user.get('background'):
        for k, v in user['background'].items():
            setattr(sp.background, k, float(v))
        sp.provenance['background'] = 'user'
        fixed.add('background')
    return sp, fixed


def _log_prior(sp, codes, S0):
    """(n, K) unnormalized log prior: log r + log e + s."""
    lr = np.array([math.log(max(sp.rates[group_of(c)], 1e-300)) for c in codes])
    le = np.array([math.log(sp.enrich.get(c, 1.0)) for c in codes])
    return S0 + (lr + le)[None, :]


def _lse(x):
    """Row-wise log-sum-exp (n, 1), plain NumPy (SciPy's is slow on many small calls)."""
    m = x.max(axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return m + np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def _normalize(x):
    return x - _lse(x)


def _log_listed(pd, codes, lib, sp):
    """(K,) $\\log q_R$, with $q_R$ the probability that a pair of type R is listed (the tool's own
    listing and the profile's inclusion rule, `library.p_included` under the current nuisance
    values).  1 for 'DS' and 'UN', whose rates are rates among listed pairs (the listing
    absorbed: as a rate in the whole sample, KING's 'UN' would be astronomically large under
    a kinship threshold, and the pedigree layer weighs it against the relatives' rates), and
    for codes the library does not hold."""
    from . import pairs as Pa
    rule = Pa._library_rule(pd.profile.inclusion_rule)
    out = np.zeros(len(codes))
    for q, c in enumerate(codes):
        if c in (T.DISTANT, T.UNRELATED):
            continue
        if lib.has(c):
            out[q] = math.log(max(float(lib.p_included(c, rule, sp.nuisance)), 1e-300))
    return out


def _update_rates(sp, codes, S0, gamma, fixed, learn_rates, learn_enrich, c_r=1.0, c_e=20.0,
                  inner=10):
    """Fixed-point M step for the rates and enrichments (see the module notes).  S0 here
    carries $\\log s + \\log q$ (`_log_listed`), so the exposures and the normalizer are
    those of the listed pairs."""
    groups = np.array([group_of(c) for c in codes])
    nR = gamma.sum(axis=0)
    multi = {}
    for g in set(groups.tolist()):
        cols = [q for q in np.flatnonzero(groups == g) if T.get_type(codes[q]).explicit]
        if len(cols) > 1:
            multi[g] = cols
    es = np.exp(S0 - S0.max(axis=1, keepdims=True))
    for _ in range(inner):
        lp = _log_prior(sp, codes, S0)
        Z = np.exp(_lse(lp - S0.max(axis=1, keepdims=True))[:, 0])
        E = (es / Z[:, None]).sum(axis=0)
        e = np.array([sp.enrich.get(c, 1.0) for c in codes])
        old = dict(sp.rates)
        rel = [g for g in set(groups.tolist()) if g not in ('UN', T.DISTANT)]
        nd = {g: nR[groups == g].sum() for g in set(groups.tolist())}
        Ed = {g: (e * E)[groups == g].sum() for g in set(groups.tolist())}
        rbar = sum(nd[g] for g in rel) / max(sum(Ed[g] for g in rel), 1e-300)
        if learn_rates:
            for g in nd:
                if 'rates.' + g in fixed:
                    continue
                if g in ('UN', T.DISTANT):
                    sp.rates[g] = max(nd[g], 1e-3) / max(Ed[g], 1e-300)
                else:
                    sp.rates[g] = (nd[g] + c_r) / (Ed[g] + c_r / max(rbar, 1e-300))
        if learn_enrich:
            for g, cols in multi.items():
                for q in cols:
                    c = codes[q]
                    if 'enrich.' + c in fixed:
                        continue
                    sp.enrich[c] = (nR[q] + c_e) / (sp.rates[g] * E[q] + c_e)
        if all(abs(math.log(sp.rates[g] / old[g])) < 1e-8 for g in old):
            break
    for g in sp.rates:
        if 'rates.' + g not in fixed and learn_rates:
            sp.provenance['rates.' + g] = 'learned (%.0f)' % nR[groups == g].sum()
    if learn_enrich:
        for g, cols in multi.items():
            for q in cols:
                if 'enrich.' + codes[q] not in fixed:
                    sp.provenance['enrich.' + codes[q]] = 'learned (%.0f)' % nR[q]
    return sp


def _age_pairs(pd, codes, gamma, thr=0.99):
    """Confident parent-offspring and full-sibling rows with both years, as
    [(rows, code, flip)]: parent-offspring rows are read from the parent's side ('u0v1a1',
    with id2's values first where id2 is the parent, flip True)."""
    idx = {c: q for q, c in enumerate(codes)}
    both = np.isfinite(pd.b1) & np.isfinite(pd.b2)
    out = []
    for c, as_code, flip in (('u1v0a1', 'u0v1a1', True), ('u0v1a1', 'u0v1a1', False),
                             ('u1v1a2', 'u1v1a2', False)):
        if c in idx:
            r = np.flatnonzero(both & (gamma[:, idx[c]] > thr))
            if r.size:
                out.append((r, as_code, flip))
    return out


def _update_ages(sp, pd, codes, gamma, fixed, age_pseudo=10.0):
    sel = _age_pairs(pd, codes, gamma)
    n_po = sum(r.size for r, c, _ in sel if c != 'u1v1a2')
    n_fs = sum(r.size for r, c, _ in sel if c == 'u1v1a2')
    if n_po + n_fs == 0:
        return sp, 0, 0
    d0 = A.AgeParams.default(min_parent_age=sp.ages.min_parent_age,
                             rounding_var=sp.ages.rounding_var)
    names = ('mean_mother', 'mean_father', 'sd_interval', 'sd_spacing')
    free = [k for k in names if 'ages.' + k not in fixed]
    if not free:
        return sp, n_po, n_fs
    # prior: normal at the defaults, SD 3 years for the means and 0.3 for the log SDs at
    # age_pseudo = 10; its precision scales with age_pseudo
    x0 = np.array([sp.ages.mean_mother, sp.ages.mean_father, math.log(sp.ages.sd_interval),
                   math.log(sp.ages.sd_spacing)])
    prior_mu = np.array([d0.mean_mother, d0.mean_father, math.log(d0.sd_interval),
                         math.log(d0.sd_spacing)])
    prior_sd = np.array([3.0, 3.0, 0.3, 0.3])
    free_mask = np.array([k in free for k in names])

    def unpack(x):
        full = np.where(free_mask, x, x0)
        return replace(sp.ages, mean_mother=full[0], mean_father=full[1],
                       sd_interval=math.exp(full[2]), sd_spacing=math.exp(full[3]))

    part = sp.recruitment

    def nll(x):
        ap = unpack(x)
        ag = A.Ages(ap, sp.family)
        tot = 0.0
        for rows, c, flip in sel:
            b1, b2, s1, s2 = pd.b1[rows], pd.b2[rows], pd.sex1[rows], pd.sex2[rows]
            vj = pd.v1[rows] if flip else pd.v2[rows]      # the visit of the conditioned j
            if flip:
                b1, b2, s1, s2 = b2, b1, s2, s1
            v = ag.log_density_window(c, b1, b2, s1, s2, pd.extra_var[rows], pd.window,
                                      visit=vj, participation=part)
            v = np.where(np.isfinite(v), v, -50.0)
            tot += v.sum()
        z = (np.where(free_mask, x, x0) - prior_mu) / prior_sd
        pen = 0.5 * (z[free_mask] ** 2).sum() * age_pseudo / 10.0
        return -tot + pen

    res = optimize.minimize(nll, x0, method='Nelder-Mead',
                            options={'xatol': 1e-4, 'fatol': 1e-4, 'maxiter': 2000})
    sp.ages = unpack(res.x)
    sp.ages_se = _age_se(nll, res.x, free_mask, names)
    for k in free:
        if k in ('mean_mother', 'mean_father'):
            n = n_po
        elif k == 'sd_spacing':
            n = n_fs
        else:
            n = n_po
        sp.provenance['ages.' + k] = 'learned (%d)' % n
    return sp, n_po, n_fs


def _age_se(nll, x, free_mask, names, h=1e-3):
    """SEs of the free age values from a central-difference Hessian of `nll` at x (the
    means directly, the SDs by the delta method from their logs); NaN where the Hessian is
    not positive definite."""
    idx = np.flatnonzero(free_mask)
    k = idx.size
    H = np.zeros((k, k))
    f0 = nll(x)

    def f(da, db, sa, sb):
        y = x.copy()
        y[da] += sa * h
        if db is not None:
            y[db] += sb * h
        return nll(y)

    for a in range(k):
        ia = idx[a]
        H[a, a] = (f(ia, None, 1, 0) - 2 * f0 + f(ia, None, -1, 0)) / h ** 2
        for b in range(a):
            ib = idx[b]
            H[a, b] = H[b, a] = (f(ia, ib, 1, 1) - f(ia, ib, 1, -1) - f(ia, ib, -1, 1)
                                 + f(ia, ib, -1, -1)) / (4 * h ** 2)
    out = {}
    try:
        np.linalg.cholesky(H)
        se = np.sqrt(np.diag(np.linalg.inv(H)))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    for a in range(k):
        nm = names[idx[a]]
        out[nm] = float(se[a] * math.exp(x[idx[a]])) if nm.startswith('sd_') else float(se[a])
    return out


def _update_nuisance(sp, pd, lib, codes, gamma, fixed, kind, max_rows=20000, seed=0):
    """One bounded 1-D maximization per learnable nuisance parameter of the expected complete
    log likelihood (rows weighted by their posteriors) plus a normal prior at the library's
    default.  Rows with weight on library types are used; above `max_rows` a fixed random
    subsample, its log likelihood scaled up to the full weight."""
    from . import pairs as Pa
    spec = LEARNABLE.get(kind, {})
    todo = [k for k in spec if 'nuisance.' + k not in fixed and k in sp.nuisance]
    if not todo:
        return sp
    # library types, and 'DS' of king_kin, whose density depends on the nuisance values
    cols = [q for q, c in enumerate(codes)
            if (c != T.UNRELATED and c != T.DISTANT) or lib.has(c)
            or (c == T.DISTANT and sp.distant is not None)]
    w = gamma[:, cols]
    rows = np.flatnonzero(w.sum(axis=1) > 1e-3)
    if rows.size < 10:
        return sp
    w_total = w[rows].sum()
    if rows.size > max_rows:
        rows = np.sort(np.random.default_rng(seed).choice(rows, size=max_rows, replace=False))
    sub = pd.subset(rows)
    w = w[rows]
    scale = w_total / max(w.sum(), 1e-300)
    used = w.sum(axis=0) > 1e-6
    ccodes = [codes[q] for k, q in enumerate(cols) if used[k]]
    w = w[:, used]
    for name in todo:
        tr, psd, (lo, hi) = spec[name]
        d0 = lib.nuisance[name]
        f = (lambda x: math.log(x)) if tr == 'log' else (lambda x: x)
        finv = (lambda y: math.exp(y)) if tr == 'log' else (lambda y: y)

        def obj(y):
            nu = dict(sp.nuisance)
            nu[name] = finv(y)
            L = Pa.loglik_matrix(sub, ccodes, lib, nu, None, distant=sp.distant)
            L = np.where(np.isfinite(L), L, -1e6)
            return -scale * (w * L).sum() + 0.5 * ((y - f(d0)) / psd) ** 2

        r = optimize.minimize_scalar(obj, bounds=(f(lo), f(hi)), method='bounded',
                                     options={'xatol': 1e-3})
        sp.nuisance[name] = float(finv(r.x))
        sp.provenance['nuisance.' + name] = 'learned (%.0f)' % w_total
    return sp


def _initial_nuisance(lib, pd, d_max, kind):
    """KING's bias and IBS0 scale depend on the sample's allele frequencies: start them from
    the rows that look unrelated (kinship below the degree d_max + 1 cut), when there are
    enough."""
    nu = dict(lib.nuisance)
    if kind == 'king_kin':
        kin = pd.stats['kinship']
        ibs0 = pd.stats['ibs0']
        low = np.isfinite(kin) & np.isfinite(ibs0) & (kin < 2.0 ** -(d_max + 2.5))
        if low.sum() >= 50:
            nu['kinship_bias'] = float(np.median(kin[low]))
            nu['ibs0_scale'] = float(np.median(ibs0[low]))
    return nu


def _loglik(pd, codes, lib, sp, ages, age_weighted=True):
    """(L, Lm): the (n, K) log likelihood matrix, degree classes scored as their
    age-weighted member mixtures (`pairs.loglik_matrix`), and the classes' member log
    likelihoods {column: (n, M)}, kept so that new age parameters only reweight them."""
    from . import pairs as Pa
    Lm = Pa.class_member_logliks(pd, codes, lib, sp.nuisance) if age_weighted else {}
    rest = [q for q in range(len(codes)) if q not in Lm]
    L = np.zeros((pd.n, len(codes)))
    if rest:
        L[:, rest] = Pa.loglik_matrix(pd, [codes[q] for q in rest], lib, sp.nuisance,
                                      sp.background, distant=sp.distant)
    Pa.mix_class_columns(L, pd, codes, lib, ages, Lm)
    return np.where(np.isfinite(L), L, -1e6), Lm


def fit(pd, lib, codes, *, user=None, learn=True, n_iter=30, tol=1e-6, d_max=6, verbose=False,
        c_r=1.0, c_e=20.0, age_pseudo=10.0, age_weighted_classes=True, d_distant=None):
    """Run the EM.  Returns (SampleParams, posterior (n, K), loglik (n, K), normalized log
    prior (n, K), history).  `age_weighted_classes` False scores degree classes with the
    library's equal member weights (`pairs.infer_pairs`).  When `codes` hold 'DS', its
    degrees are d_max + 1 to `d_distant` (default `pairs.D_DISTANT_DEFAULT`)."""
    from . import pairs as Pa
    if learn is True:
        learn = set(KINDS)
    elif learn is False or learn is None:
        learn = set()
    else:
        learn = set(learn)
        bad = learn - set(KINDS)
        if bad:
            raise ValueError('unknown learn targets %s' % sorted(bad))
    kind = pd.kind
    has_ds = T.DISTANT in codes
    if has_ds and d_distant is None:
        d_distant = Pa.D_DISTANT_DEFAULT
    fam = P.FamilyModel.default()
    bg = dist = None
    if not lib.has(T.UNRELATED):
        n_distant = (int(d_distant) - d_max) if has_ds else 6
        from . import distant as Di
        thr = Di.listing_threshold(Pa._library_rule(pd.profile.inclusion_rule))
        bg = Pa.Background.initial(kind, pd.stats, lib, lib.profile.get('min_cm'), d_max,
                                   n_distant=n_distant, split=has_ds, family=fam,
                                   cut=4.0 * thr if thr else 0.0)
    elif has_ds:
        from . import distant as Di
        dist = Di.KinshipDistant.initial(lib, d_max, d_distant,
                                         Pa._library_rule(pd.profile.inclusion_rule), fam)
    sp = SampleParams(rates={group_of(c): 1.0 for c in codes}, enrich={},
                      ages=A.AgeParams.default(), family=fam,
                      nuisance=_initial_nuisance(lib, pd, d_max, kind), background=bg,
                      distant=dist)
    for k in A.AgeParams.default().to_dict():
        sp.provenance['ages.' + k] = 'default'
    for k in sp.family.to_dict():
        sp.provenance['family.' + k] = 'default'
    for k in sp.nuisance:
        sp.provenance['nuisance.' + k] = 'default'
    for g in sp.rates:
        sp.provenance['rates.' + g] = 'default'
    if bg is not None:
        sp.provenance['background'] = 'default'
    if dist is not None:
        sp.provenance['distant'] = 'default'
    sp, fixed = _apply_user(sp, user)

    ages = A.Ages(sp.ages, sp.family)
    S0 = Pa.prior_matrix(pd, codes, ages)
    S0 = np.where(np.isfinite(S0), S0, -1e3)
    q_un = codes.index(T.UNRELATED) if T.UNRELATED in codes else None
    q_ds = codes.index(T.DISTANT) if has_ds else None
    L, Lm = _loglik(pd, codes, lib, sp, ages, age_weighted_classes)
    lpi = _log_listed(pd, codes, lib, sp)
    lpi_nu = dict(sp.nuisance)
    history = []
    prev = -np.inf
    for it in range(int(n_iter) + 1):
        if sp.nuisance != lpi_nu:
            lpi = _log_listed(pd, codes, lib, sp)
            lpi_nu = dict(sp.nuisance)
        lpu = _log_prior(sp, codes, S0)
        joint = L + lpu
        ll = float((_lse(joint) - _lse(lpu + lpi[None, :])).sum())
        gamma = np.exp(_normalize(joint))
        history.append({'iter': it, 'loglik': ll, 'rates': dict(sp.rates),
                        'ages': sp.ages.to_dict(), 'nuisance': dict(sp.nuisance)})
        if verbose:
            print('EM %d loglik %.3f' % (it, ll), flush=True)
        if it == n_iter or not learn or (it > 2 and abs(ll - prev) < tol * max(pd.n, 1)):
            break
        prev = ll
        sp = _update_rates(sp, codes, S0 + lpi[None, :], gamma, fixed, 'rates' in learn,
                           'enrich' in learn, c_r=c_r, c_e=c_e)
        if 'ages' in learn and it >= 1:
            old = sp.ages
            sp, n_po, n_fs = _update_ages(sp, pd, codes, gamma, fixed, age_pseudo)
            if sp.ages != old:
                ages = A.Ages(sp.ages, sp.family)
                S0 = Pa.prior_matrix(pd, codes, ages)
                S0 = np.where(np.isfinite(S0), S0, -1e3)
                if Lm:
                    cls = list(Lm)
                    Pa.mix_class_columns(L, pd, codes, lib, ages, Lm)
                    L[:, cls] = np.where(np.isfinite(L[:, cls]), L[:, cls], -1e6)
        if 'nuisance' in learn:
            old = dict(sp.nuisance)
            sp = _update_nuisance(sp, pd, lib, codes, gamma, fixed, kind)
            if any(abs(sp.nuisance[k] - old[k]) > 1e-9 * max(abs(old[k]), 1e-12)
                   for k in old):
                L, Lm = _loglik(pd, codes, lib, sp, ages, age_weighted_classes)
        if 'background' in learn and sp.background is not None and 'background' not in fixed:
            sp.background = sp.background.fit(
                pd.stats, gamma[:, q_un], None if q_ds is None else gamma[:, q_ds])
            sp.provenance['background'] = 'learned (%.0f)' % gamma[
                :, q_un if q_ds is None or not sp.background.split else q_ds].sum()
            v = sp.background.loglik(pd.stats)
            L[:, q_un] = np.where(np.isfinite(v), v, -1e6)
            if q_ds is not None and sp.background.split:
                v = sp.background.loglik_distant(pd.stats)
                L[:, q_ds] = np.where(np.isfinite(v), v, -1e6)
        if 'background' in learn and sp.distant is not None and 'distant' not in fixed:
            nu = lib._nuis(sp.nuisance)
            sp.distant = sp.distant.fit(pd.stats, gamma[:, q_ds], nu, lib)
            sp.provenance['distant'] = 'learned (%.0f)' % gamma[:, q_ds].sum()
            v = sp.distant.loglik(pd.stats, nu, lib)
            L[:, q_ds] = np.where(np.isfinite(v), v, -1e6)
    lp = _normalize(_log_prior(sp, codes, S0))
    post = np.exp(_normalize(L + lp))
    return sp, post, L, lp, history


# ---- the caller model, fitted on certain pairs ---------------------------------------------------

# fitted parameter -> (transform, start, bounds on the natural scale)
_CALLER_SPEC = {'caller_gap_rate': ('log', 0.5, (1e-4, 20.0)),
                'caller_gap_cm': ('log', 3.0, (0.01, 50.0)),
                'caller_trunc_cm': ('log', 1.0, (1e-3, 30.0)),
                'caller_ibd2_loss': ('logit', 0.05, (1e-5, 0.9)),
                'caller_count_od': ('log', 0.5, (1e-4, 50.0)),
                'caller_shape': ('log', 1.0, (0.05, 200.0)),
                'ibd2_zero_sd': ('log', 0.002, (5e-4, 0.05))}
#: What `fit_caller` fits by default: the six caller parameters and IBD2's scale at zero.
CALLER_FIT_DEFAULT = ('caller_gap_rate', 'caller_gap_cm', 'caller_trunc_cm', 'caller_ibd2_loss',
                      'caller_count_od', 'caller_shape', 'ibd2_zero_sd')


@dataclass
class CallerFit:
    """The caller model fitted on certain pairs (`fit_caller`).

    values      {name: estimate} of every fitted parameter
    se          {name: standard error} from the inverse observed information (NaN where the
                estimate sits on a bound or the information is singular)
    cov         (p, p) covariance of the estimates, in the order of `names`
    names       the fitted parameters, in order
    fixed       {name: value} of the nuisance values held at their given values
    loglik      the maximized log likelihood (over the kept pairs)
    n           {code: pairs kept}; n_trimmed {code: pairs left out as outliers}
    converged   the optimizer's flag; message its message
    """
    values: dict
    se: dict
    cov: np.ndarray
    names: tuple
    fixed: dict
    loglik: float
    n: dict
    n_trimmed: dict
    converged: bool
    message: str = ''

    def caller(self):
        """{name: value} of the caller parameters only, for `pairs.infer_pairs(params=
        {'nuisance': ...})` (IBD2's scale at zero is left to the EM)."""
        from .library import CALLER_PARAMS
        out = {k: float(self.values[k]) for k in CALLER_PARAMS if k in self.values}
        out.update({k: float(v) for k, v in self.fixed.items() if k in CALLER_PARAMS})
        return out

    def nuisance(self):
        """{name: value} of every fitted or fixed library nuisance value of the fit: the caller
        parameters and IBD2's scale at zero, to hold fixed in `pairs.infer_pairs(params=
        {'nuisance': ...})` (D-0109; it also spares the EM the 1-D searches over the mixture
        density, the costly part of layer 1 under the caller model)."""
        out = {k: float(v) for k, v in self.fixed.items()}
        out.update({k: float(v) for k, v in self.values.items()})
        return out

    def to_dict(self):
        return {'values': {k: float(v) for k, v in self.values.items()},
                'se': {k: float(v) for k, v in self.se.items()},
                'cov': np.asarray(self.cov, float).tolist(), 'names': list(self.names),
                'fixed': {k: float(v) for k, v in self.fixed.items()},
                'loglik': float(self.loglik), 'n': dict(self.n),
                'n_trimmed': dict(self.n_trimmed), 'converged': bool(self.converged),
                'message': str(self.message)}


def _to_z(name, x):
    kind, _, (lo, hi) = _CALLER_SPEC[name]
    x = min(max(float(x), lo), hi)
    return math.log(x) if kind == 'log' else math.log(x / (1.0 - x))


def _from_z(name, z):
    kind = _CALLER_SPEC[name][0]
    return math.exp(z) if kind == 'log' else 1.0 / (1.0 + math.exp(-z))


def fit_caller(lib, data, codes, *, fit=CALLER_FIT_DEFAULT, start=None, nuisance=None,
               trim=0.01, maxiter=500):
    """Fit the caller model of a `segments` library on pairs of known type (D-0109).

    lib       library.Library ('segments' profile)
    data      {stat: (n,) array} of the pairs' statistics (ibd1, ibd2, n_seg_merged)
    codes     (n,) the type of each pair (a code or label: 'PO'/'u1v0a1', 'FS'/'u1v1a2',
              'MZ', any type the library has)
    fit       the parameters to fit (default `CALLER_FIT_DEFAULT`); the others keep their
              values in `nuisance` (or the library's defaults)
    start     {name: start value} (default a generic start)
    trim      within each type, leave out this fraction of pairs with the lowest log
              likelihood under a first fit and fit again (pairs whose label is wrong, or whose
              genome is unusual, would otherwise pull the estimates); 0 for none
    Returns `CallerFit`.  Maximum likelihood over the library's densities of the pairs' types,
    with the parameters on log (logit for `caller_ibd2_loss`) scales and bounds; standard
    errors from the numerical Hessian of the log likelihood on the natural scale.
    """
    from scipy import optimize as opt
    names = tuple(fit)
    for k in names:
        if k not in _CALLER_SPEC:
            raise KeyError('cannot fit %r (fittable: %s)' % (k, sorted(_CALLER_SPEC)))
        if k not in lib.nuisance:
            raise KeyError('library %s has no nuisance parameter %r' % (lib.name, k))
    codes = np.asarray([str(c) for c in codes])
    base = lib._nuis(nuisance)
    fixed = {k: base[k] for k in lib.nuisance if k not in names}
    st0 = {k: _CALLER_SPEC[k][1] for k in names}
    st0.update({k: base[k] for k in names if base.get(k)})
    if start:
        st0.update({k: v for k, v in start.items() if k in names})
    data = {k: np.asarray(v, float) for k, v in data.items()}
    groups = {}
    for c in np.unique(codes):
        groups[c] = np.flatnonzero(codes == c)

    def nu_of(vals):
        nu = dict(fixed)
        nu.update(vals)
        return nu

    def ll_rows(vals, keep):
        out = {}
        nu = nu_of(vals)
        for c, rows in groups.items():
            r = rows[keep[rows]]
            if r.size:
                sub = {k: v[r] for k, v in data.items()}
                out[c] = (r, lib.loglik(sub, [c], nu)[:, 0])
        return out

    def negll(z, keep):
        vals = {k: _from_z(k, zz) for k, zz in zip(names, z)}
        tot = 0.0
        for _, v in ll_rows(vals, keep).values():
            tot += float(np.sum(np.where(np.isfinite(v), v, -1e6)))
        return -tot

    bounds = [(_to_z(k, _CALLER_SPEC[k][2][0]), _to_z(k, _CALLER_SPEC[k][2][1])) for k in names]
    z0 = np.array([_to_z(k, st0[k]) for k in names])
    keep = np.ones(codes.size, dtype=bool)
    r = opt.minimize(negll, z0, args=(keep,), method='L-BFGS-B', bounds=bounds,
                     options={'maxiter': maxiter})
    n_trim = {c: 0 for c in groups}
    if trim and trim > 0:
        vals = {k: _from_z(k, zz) for k, zz in zip(names, r.x)}
        for c, (rows, v) in ll_rows(vals, keep).items():
            k_out = int(math.floor(trim * rows.size))
            if k_out:
                worst = rows[np.argsort(v, kind='stable')[:k_out]]
                keep[worst] = False
                n_trim[c] = k_out
        r = opt.minimize(negll, r.x, args=(keep,), method='L-BFGS-B', bounds=bounds,
                         options={'maxiter': maxiter})
    est = {k: _from_z(k, zz) for k, zz in zip(names, r.x)}
    # observed information on the natural scale
    x0 = np.array([est[k] for k in names])

    def f_nat(x):
        return negll(np.array([_to_z(k, xx) for k, xx in zip(names, x)]), keep)

    p = x0.size
    h = np.maximum(np.abs(x0) * 1e-3, 1e-7)
    H = np.zeros((p, p))
    f0 = f_nat(x0)
    for i in range(p):
        for j in range(i, p):
            if i == j:
                e = np.zeros(p)
                e[i] = h[i]
                H[i, i] = (f_nat(x0 + e) - 2 * f0 + f_nat(x0 - e)) / h[i] ** 2
            else:
                ei, ej = np.zeros(p), np.zeros(p)
                ei[i], ej[j] = h[i], h[j]
                H[i, j] = H[j, i] = (f_nat(x0 + ei + ej) - f_nat(x0 + ei - ej)
                                     - f_nat(x0 - ei + ej) + f_nat(x0 - ei - ej)) / (4 * h[i] * h[j])
    try:
        cov = np.linalg.inv(H)
        if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) <= 0):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        cov = np.full((p, p), np.nan)
    se = {}
    for q, k in enumerate(names):
        lo, hi = _CALLER_SPEC[k][2]
        on_bound = est[k] <= lo * (1 + 1e-6) or est[k] >= hi * (1 - 1e-6)
        se[k] = float('nan') if on_bound else float(math.sqrt(cov[q, q])) \
            if np.isfinite(cov[q, q]) and cov[q, q] > 0 else float('nan')
    return CallerFit(values=est, se=se, cov=cov, names=names, fixed=fixed, loglik=-float(r.fun),
                     n={c: int(keep[rows].sum()) for c, rows in groups.items()},
                     n_trimmed=n_trim, converged=bool(r.success), message=str(r.message))
