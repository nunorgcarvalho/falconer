r"""The per-proband information profile: what each imputation knows about the parents beyond
the proband, where that information comes from, and how much of it rests on the mean model
(design: notes/fam_impute/info_profile_design.md in thesisMgr; explainer
fam_impute/methods/profile.md).

Every imputation of the mean parent can be written
$\hat T=\mu_T+\sum_\ell w_\ell(g_\ell-\mu_\ell)$.  Two numbers describe it for RDR:

* $\theta^\perp=1-\tau^2/\tau^2_{\rm self}$, the share of the parental variance left after the
  proband's own genotype that the imputation recovers (what identifies $v_p$);
* the **mean weight** $m=1-\sum_\ell w_\ell$, the share of $\hat T$ taken from the mean model
  rather than from genotypes.  If the mean model is off for a family by $\Delta$ (pooled
  frequencies under population structure), $\mathbb E[\hat T-T\mid\text{ancestry}]=m\Delta$.

Information that reveals parental alleles (the nuclear family, snipar's IBD) has $m=1-\theta$;
non-nuclear relatives give a lower $m$ at the same $\theta^\perp$, because their genotypes carry
the family's mean beyond what they identify.

`InfoProfile` holds, per target:

    theta_perp_from   'closed_form' (linear BLUP), 'posterior' (a block method's pcov),
                      'expected' (a block method without pcov: the theory below), 'mse'
                      (equal-weight lin_*, not a BLUP), '' (not imputed)
    tp_nuclear        theta_perp from the proband's nuclear family (genotyped parents and full
                      sibs) beyond the proband
    tp_relatives      what the other relatives add on top (theta_perp - tp_nuclear)
    tp_deg2, tp_deg3, tp_deg4
                      tp_relatives as successive increments by the relatives' degree to the
                      proband (2, then 3, then 4 and beyond); NaN where the method does not
                      separate them
    mean_model        'pooled', 'pc', or 'none' (no weight on the mean: a trio, equal weights)
    mean_weight       m

**Theory for the block methods.**  With IBD known at every locus and unphased data, snipar's
core takes the IBD0 pairs of a sibship if any (posterior variance 0), else the IBD1 pairs, else
the IBD2 pairs (a lone child of a genotyped parent: its self pair).  Given the inheritance
pattern, a pair's expected posterior variance depends only on its own state, so
$$\mathbb E[\tau^2]=\Pr(\text{IBD1 branch})\,v_1+\Pr(\text{IBD2 branch})\,v_2 ,$$
the branch probabilities from the $4^n$ equally likely inheritance patterns of $n$ genotyped
children, and $v_s$ the expected posterior variance of a pair of state $s$ under Hardy-Weinberg
priors (`_snipar_lik.lik_tables`), in $\sigma^2$ units of the mean parent, averaged over the
run's SNP frequencies.  No parent genotyped: $v_1=(1+\overline{f(1-f)})/8$, $v_2=1/4$.  Phased
input resolves the ambiguous cells: no parent $v_1=1/8$; one parent $v_1=1/16$, $v_2=1/8$.
snipar's mean weight is $1-\theta$ (every pair posterior reads an allele or fills it at the
frequency).

snipar_lin shrinks each latent parent $p$'s part by the relatives' message: with the tempered
$R^2_{\rm eff}=\kappa R^2_p/(1-R^2_p+\kappa R^2_p)$, the unobserved allele's variance falls by
$\theta_u=R^2_{\rm eff}/(2-R^2_{\rm eff})$ (the analytic rule of HB-3 and HB-4) and its mean
weight becomes $2(1-s)/(2-R^2_{\rm eff})$, $s$ the message's summed weights scaled by
$R^2_{\rm eff}/R^2_p$ (the Gaussian predictor of an allele given the revealed one and the
relatives).  A sibship's part is shared equally by the two parents, a one-parent family's is
the missing parent's."""
import functools
import itertools
from dataclasses import dataclass

import numpy as np

__all__ = ['InfoProfile', 'PROFILE_COLUMNS', 'SPLIT_COLUMNS', 'linear_mean_weight',
           'split_from_cumulative', 'branch_probabilities', 'pair_variances',
           'expected_snipar_tau2', 'relatives_factors', 'freq_histogram']

SPLIT_COLUMNS = ('tp_nuclear', 'tp_deg2', 'tp_deg3', 'tp_deg4')
PROFILE_COLUMNS = ('theta_perp_from', 'tp_nuclear', 'tp_relatives', 'tp_deg2', 'tp_deg3',
                   'tp_deg4', 'mean_model', 'mean_weight')
_STR_COLUMNS = ('theta_perp_from', 'mean_model')
_MAX_KIDS = 8                    # branch probabilities beyond this many children: those of 8


@dataclass
class InfoProfile:
    """Per-target information profile (module docstring).  Arrays are (t,)."""
    theta_perp_from: np.ndarray
    tp_nuclear: np.ndarray
    tp_relatives: np.ndarray
    tp_deg2: np.ndarray
    tp_deg3: np.ndarray
    tp_deg4: np.ndarray
    mean_model: np.ndarray
    mean_weight: np.ndarray

    def __post_init__(self):
        t = None
        for c in PROFILE_COLUMNS:
            v = getattr(self, c)
            v = (np.asarray(v).astype(str).astype(object) if c in _STR_COLUMNS
                 else np.asarray(v, dtype=np.float64)).reshape(-1)
            if t is None:
                t = v.size
            elif v.size != t:
                raise ValueError('InfoProfile: %s has %d entries, expected %d' % (c, v.size, t))
            setattr(self, c, v)

    @classmethod
    def empty(cls, t):
        nan = lambda: np.full(t, np.nan)                       # noqa: E731
        return cls(np.full(t, '', dtype=object), nan(), nan(), nan(), nan(), nan(),
                   np.full(t, '', dtype=object), nan())

    @property
    def n(self):
        return int(self.mean_weight.size)

    def columns(self, index=None):
        """{column: (k,) array} for the targets `index` (default all)."""
        idx = slice(None) if index is None else np.asarray(index)
        return {c: getattr(self, c)[idx] for c in PROFILE_COLUMNS}

    @classmethod
    def from_columns(cls, cols, t):
        """Rebuild from per-target columns (missing ones NaN or '')."""
        e = cls.empty(t)
        for c in PROFILE_COLUMNS:
            if c in cols and cols[c] is not None:
                v = np.asarray(cols[c])
                if c in _STR_COLUMNS:
                    v = np.where(pd_isna(v), '', v)
                setattr(e, c, v)
        e.__post_init__()
        return e


def pd_isna(v):
    v = np.asarray(v, dtype=object)
    return np.array([x is None or (isinstance(x, float) and np.isnan(x)) for x in v.ravel()],
                    dtype=bool).reshape(v.shape)


# ---- linear plans ----------------------------------------------------------------------------

def linear_mean_weight(plan):
    """(t,) mean weight of a linear plan's targets: 1 - sum of its weights (centered mode;
    the mean parent's own mean has weight 1), 0 for renormalized (equal-weight) plans, which
    put no weight on the mean wherever a member is called."""
    if plan.mode == 'renormalized':
        return np.zeros(plan.n_targets)
    return 1.0 - np.asarray(plan.W.sum(axis=1), dtype=np.float64).reshape(-1)


def split_from_cumulative(cum, total):
    """(t, 4) increments [nuclear, deg2, deg3, deg4+] from cumulative theta_perp (t, 3) of the
    proband plus relatives of degree <= 1, <= 2, <= 3 and the total (t,): successive differences,
    the last absorbing everything beyond degree 3.  Small negative increments (rounding, a
    clipped class) are set to 0 and the parts rescaled to the total."""
    cum = np.asarray(cum, dtype=np.float64)
    total = np.asarray(total, dtype=np.float64).reshape(-1)
    c = np.column_stack([cum, total])
    c = np.maximum.accumulate(np.nan_to_num(c, nan=0.0), axis=1)
    inc = np.diff(np.column_stack([np.zeros(c.shape[0]), c]), axis=1)
    return _rescale(inc, total)


def _rescale(parts, total):
    parts = np.maximum(np.asarray(parts, dtype=np.float64), 0.0)
    s = parts.sum(axis=1)
    tot = np.where(np.isfinite(total), np.maximum(total, 0.0), np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        f = np.where(s > 0, tot / s, 0.0)
    out = parts * f[:, None]
    # where nothing was attributed but the total is positive, give it to the nuclear family
    lone = (s <= 0) & (tot > 0)
    out[lone, 0] = tot[lone]
    out[~np.isfinite(tot)] = np.nan
    return out


# ---- snipar theory ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def branch_probabilities(n):
    """(P(IBD1 branch), P(IBD2 branch)) of snipar's pair selection for n genotyped children
    (MZ groups collapsed) with IBD known: the chosen pairs are the IBD0 ones if any (variance
    0), else the IBD1 ones, else the IBD2 ones; one child is its own IBD2 pair."""
    n = int(n)
    if n <= 1:
        return 0.0, 1.0
    n = min(n, _MAX_KIDS)
    pats = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.int8)   # (2^n, n)
    # sharing on one side per pair: [a_c == a_d]; patterns of the two sides independent
    iu, ju = np.triu_indices(n, 1)
    same = (pats[:, iu] == pats[:, ju]).astype(np.int8)                         # (2^n, pairs)
    state = same[:, None, :] + same[None, :, :]                                 # (2^n, 2^n, p)
    has0 = (state == 0).any(axis=2)
    has1 = (state == 1).any(axis=2)
    N = state.shape[0] * state.shape[1]
    p1 = float((~has0 & has1).sum()) / N
    p2 = float((~has0 & ~has1).sum()) / N
    return p1, p2


def freq_histogram(freq, bins=200):
    """(centers, weights) of the valid, polymorphic frequencies (weights sum to 1), or
    ([0.5], [1]) when there are none."""
    f = np.asarray(freq, dtype=np.float64).reshape(-1)
    f = f[np.isfinite(f) & (f > 0) & (f < 1)]
    if not f.size:
        return np.array([0.5]), np.array([1.0])
    h, e = np.histogram(f, bins=bins, range=(0.0, 1.0))
    c = 0.5 * (e[1:] + e[:-1])
    keep = h > 0
    return c[keep], h[keep] / h.sum()


def _pair_var_tables(f):
    """(f,) arrays of the expected pair posterior variance of the mean parent (sigma^2 units)
    for states 1 and 2, no parent and one parent genotyped, unphased (Hardy-Weinberg priors)."""
    from ._snipar_lik import lik_tables, hwe
    L = lik_tables()
    H = hwe(f)                                                      # (k, 3)
    S = np.add.outer(np.arange(3), np.arange(3))
    sig = 2.0 * f * (1.0 - f)
    out = {}
    for s in (1, 2):
        w = L[('sib', s)][:, None] * H[None, :, :, None] * H[None, :, None, :]
        Z = w.sum((2, 3))
        m1 = (w * S).sum((2, 3))
        m2 = (w * S ** 2).sum((2, 3))
        with np.errstate(invalid='ignore', divide='ignore'):
            V = np.where(Z > 0, m2 / Z - (m1 / np.where(Z > 0, Z, 1)) ** 2, 0.0)
        out[('sib', s)] = (Z * V).sum(0) / (4.0 * sig)
        Lp = L[('par', s)].reshape(3, 9, 3)                         # gp, code, c
        w = Lp[:, :, None, :] * H.T[:, None, :, None] * H[None, None, :, :]
        Z = w.sum(3)
        k = np.arange(3)
        m1 = (w * k).sum(3)
        m2 = (w * k ** 2).sum(3)
        with np.errstate(invalid='ignore', divide='ignore'):
            V = np.where(Z > 0, m2 / Z - (m1 / np.where(Z > 0, Z, 1)) ** 2, 0.0)
        out[('par', s)] = (Z * V).sum((0, 1)) / (4.0 * sig)
    return out


def pair_variances(freq, phased=False):
    """{('sib' | 'par', state): v} expected posterior variance of the mean parent (sigma^2
    units) of one pair of each IBD state, averaged over the frequencies `freq`; state 0 is 0."""
    c, w = freq_histogram(freq)
    if phased:
        return {('sib', 1): 0.125, ('sib', 2): 0.25, ('par', 1): 0.0625, ('par', 2): 0.125}
    t = _pair_var_tables(c)
    return {k: float(np.dot(w, v)) for k, v in t.items()}


def expected_snipar_tau2(n_kids, one_parent, v):
    """(t,) expected tau2 of snipar's targets (sigma^2 units) for n_kids genotyped children
    and a genotyped parent (bool), from `pair_variances` v."""
    n_kids = np.asarray(n_kids, dtype=np.int64).reshape(-1)
    one_parent = np.asarray(one_parent, dtype=bool).reshape(-1)
    out = np.empty(n_kids.size)
    for i, (k, op) in enumerate(zip(n_kids, one_parent)):
        p1, p2 = branch_probabilities(int(max(k, 1)))
        key = 'par' if op else 'sib'
        out[i] = p1 * v[(key, 1)] + p2 * v[(key, 2)]
    return out


def relatives_factors(r2, s, kappa):
    r"""Per latent parent: (variance factor $1-\theta_u$, mean-weight factor) of the unobserved
    alleles under the relatives' message with $R^2$ `r2` and summed weights `s` (NaN or 0: no
    relatives, factors 1), tempered by `kappa` (module docstring)."""
    r2 = np.nan_to_num(np.asarray(r2, dtype=np.float64), nan=0.0)
    s = np.nan_to_num(np.asarray(s, dtype=np.float64), nan=0.0)
    k = float(kappa)
    with np.errstate(invalid='ignore', divide='ignore'):
        re = np.where(r2 > 0, k * r2 / (1.0 - r2 + k * r2), 0.0)
        se = np.where(r2 > 0, s * re / np.where(r2 > 0, r2, 1.0), 0.0)
    re = np.clip(re, 0.0, 1.0)
    se = np.clip(se, 0.0, 1.0)
    var_f = 1.0 - re / (2.0 - re)
    mean_f = 2.0 * (1.0 - se) / (2.0 - re)
    return var_f, np.clip(mean_f, 0.0, 1.0)
