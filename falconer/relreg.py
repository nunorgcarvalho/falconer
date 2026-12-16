r"""Relative regression in memory: the additive genetic variance from how relatives' resemblance
tracks their realized genome sharing.

    from falconer import relreg
    res = relreg.fit(pi, y1, y2, family=fam)                       # -> RelRegResult
    res.get('var_a'), res.get('var_a', 'sq_diff'), res.get('h2')
    res = relreg.fit(pi, Y1, Y2, family=fam, strata=ancestry, traits=names)    # several traits
    res = relreg.fit(pi, y1, y2, family=fam, relationship=cls,
                     expected={'full_sibling': 0.5, 'first_cousin': 0.125})    # mixed classes
    relreg.placebo(pi, area_1, area_2)                              # companion analyses (below)
    res = relreg.fit_cross(pi, Y1, Y2, family=fam, traits=names)     # -> CrossResult (two or more traits)
    res.get('cov_a', traits=('bmi', 'waist')), res.get('rg', traits=('bmi', 'waist'))
    res = relreg.fit_by_reltype(pi, y1, y2, reltype, groups=degree, reference='full siblings', family=fam)
    res = relreg.gxe(pi, y1, y2, {'mean age': age / 10}, family=fam)      # V_A along age
    res = relreg.by_stratum(pi, age_band, y1, y2, fam, reference='youngest')    # K levels

`falconer.sibreg` is the full-sibling front end (sibling regression): the same estimator with
the relationship fixed to full siblings, plus the full-sibling rule and KING helpers.

Model
-----
A pair p of relatives has realized genome sharing pi_p (the share of the genome identical by
descent, counted as twice the kinship: about 0.5 for full siblings, 0.125 for first cousins),
trait values y1, y2 of its two members (adjusted for covariates, so mean zero within stratum),
and an intercept stratum s(p).  If, within a relationship class, sharing varies from pair to pair
only by the luck of segregation (independently of everything else about the family), then
under an additive model

    E[y1 y2 | pi]          =  c_s + V_A pi
    E[(y1 - y2)^2 | pi]    =  2 (V_P - c_s - V_A pi)      (slope -2 V_A)
    E[(y1 + y2)^2 | pi]    =  2 (V_P + c_s + V_A pi)      (slope +2 V_A)

with pi centered within stratum.  The stratum intercepts absorb everything the pairs of a
stratum share on average: shared environment, the class's expected sharing, and the stratum's
mean.  Nothing here assumes the expectation is 0.5: the slope is identified by the spread of
sharing around each stratum's own mean (Visscher et al. 2006).  Caveats: only variance whose
pair covariance moves with realized sharing is picked up, so for full siblings part of the
dominance variance enters through the share shared in both copies; noise in measured sharing
attenuates the slope by its reliability; and the slope is biased by anything about a pair that
goes with its sharing (the companion analyses below look for such things).

Estimators
----------
Three Haseman-Elston regressions on the pair list, each with one intercept per stratum (pi and
the response centered within stratum), each giving V_A from its slope:

    sq_diff         Haseman-Elston squared-difference:   V_A = -slope[(y1 - y2)^2] / 2
    sq_sum          Haseman-Elston squared-sum:          V_A = +slope[(y1 + y2)^2] / 2
    cross_product   Haseman-Elston cross-product:        V_A =  slope[y1 y2]

Since y1 y2 = ((y1 + y2)^2 - (y1 - y2)^2) / 4, the cross-product estimate is exactly the plain
average of the other two; it is reported as its own regression.  The squared-difference
regression is free of anything that adds to both members alike (the family's average); the
squared-sum is not.  `combined` (the default `var_a`) weights the two by precision, exactly as
the reference package's `ibd_regression` does:

    var_a = w var_a[sq_diff] + (1 - w) var_a[sq_sum],   w = v_sum / (v_sum + v_diff),

with v the two jackknife variances (w = 0.5 if both are zero), the weight held fixed in the
jackknife of the combined value.

`intercept[<regression>:<stratum>]` is each regression's intercept at the stratum's mean sharing,
i.e. the stratum mean of its response (for the cross-product: the pair covariance at the
stratum's mean sharing, c_s + V_A E_s[pi]).  `intercept_at_zero` (arrays on the result)
extrapolates it to pi = 0 (the c_s of the model for the cross-product; imprecise, since sharing
varies little within a class).

Units: estimates are in the trait's units ("compare variances, not h2").  `var_p` is the trait's
variance over the pair members (pooled within strata), and `h2` = var_a / var_p a derived ratio
with its own jackknife standard error.  standardize=True first centers each trait within
stratum and scales it to unit variance over pair members; var_a is then the heritability as the
reference package reports it (its inputs arrive scaled to variance 1).

Standard errors
---------------
Delete-one-block jackknife.  Pairs are grouped into jackknife units (`cluster`, default the
family label, so that all pairs of a sibship go together; pass an area label to jackknife over
areas).  blocks='hash' (default) puts a unit in block crc32(str(label)) mod n_blocks, the
reference package's `family_blocks`: blocks are a function of the label alone, so they line up
across traits and across subsets of pairs, and leave-one-block-out arrays of different fits can
be subtracted (`jackknife_change`) or averaged (`mean_with_jackknife`).  blocks='contiguous'
groups the units, in order of first appearance, into n_blocks runs of nearly equal numbers of
units; an integer array gives each pair's block directly.  As in the reference, the
leave-one-block-out slope keeps the full-sample stratum means (exact for the sums of squares and
products, not a refit of the stratum means), and the standard error is
sqrt((B - 1) / B sum_b (loo_b - mean)^2) over all B blocks (an empty block's value is the full
estimate).  Measured calibration (tests/api/test_relreg_api.py; 300 replicates; haplotypes
segregating on 100 independent segments, V_A = 0.4 planted, shared environment in the
intercepts), mean jackknife SE over the SD of the estimates:

                                              sq_diff  sq_sum  cross_product  combined
    full siblings: 1,500 sibships of 2-4         0.95    1.02      0.98          0.93
      (about 5,000 pairs; pi 0.5, SD 0.036)
    first cousins: 4,000 extended families       1.04    0.97      1.00          1.00
      (16,000 pairs; pi 0.125, SD 0.022)
    siblings + cousins of 2,000 extended         1.00    0.99      1.02          1.01
      families, one intercept per class

The mean estimates were within 2.2 Monte Carlo SEs of 0.4 (in a separate run of 1,000
replicates, within 1.4).  The combined SE runs a few percent small for siblings: the weight is
estimated from the same jackknife and then held fixed (as in the reference package).  The weight
also ignores the covariance of the two halves, so it is not the minimum-variance combination
when they are correlated; the SE of the combination it does make accounts for that covariance.

The reference implementation
----------------------------
This module ports the estimators of the PI's unpublished replication package (modules
sibibd_lib, zipmech_lib, chain_lib, sibrule_lib).  The package is not part of this repository.
The tests compare against its outputs on seeded inputs, stored as numbers in
tests/api/data/relreg_golden.npz, and also compare live against the package itself when the
environment variable FALCONER_SIBREG_REF points at a copy (see
tests/api/data/README_relreg_reference.md).  The functions below reproduce it to floating-point
tolerance (names on the left are the package's):

    ibd_regression            fit (sq_diff, sq_sum, combined, sd_pi, pair correlation, loo arrays)
    family_blocks             assign_blocks(method='hash')
    _slope_loo, _jack_se      slope_loo, jackknife_se
    pair_correlation_loo      pair_correlation
    mean_with_jackknife, halves_summary, halves_loo, jackknife_change
                              the same names (cross-trait means)
    jackknife_statistic, rank_link, flag_gap      the same names
    placebo_by_simulation     placebo
    trait_by_stratum          by_stratum
    strata_by_class           class_summary
    halves_by_class           halves_by_class
    zip_fixed_effects         cluster_fixed_effects
    zip_variance_of_sharing   cluster_variance_of_sharing
    relatedness_gap           sharing_gap
    gap_given                 sharing_gap_given
    expected_multiplier       sharing_slope
    coresidence_bias          flag_bias
    apart_regression          held_fixed_regression
    relatedness_predictors    sharing_predictors
    split_correlation         split_correlation
    sibling_rule, state_shares, rule_bounds, king_from_counts    in falconer.sibreg

and of the round-2 package (modules relreg_lib, ukbext_lib; tests compare against it live when
FALCONER_SIBREG_REF_ROUND2 points at a copy, and against tests/api/data/relreg_round2_golden.npz):

    cross_regression, cross_trait_table        fit_cross
    pooled_regression, by_degree               fit_by_reltype (differences: set minus reference,
                                               the negative of by_degree's)
    pooled_cross_regression                    fit_cross_by_reltype
    moderated_regression; moderated_by_kind    gxe; pool of gxe fits
    regression_by_stratum                      by_stratum (several levels)
    genetic_correlation, ratio_jackknife, fixed_effect_meta, expected_se, connected_families,
    block_composite, slope_within_and_between  the same names
    across_rows_regression (share_of)          regression_over_estimates
    project_out_of_matrix                      falconer.grm.project_covariates

Not ported from round 2: the pair likelihood fit (pair_likelihood_fit and its helpers; deferred),
mean_se_pairs_independent (needs it), the population HE of backup_fits / population_cross_covariance
(falconer.he), and compositions of the functions here or labeling helpers (single_trait_table,
share_of, gap_on_mates, by_class_of_pair, aligned_mean, slope_through_origin, mean_trend,
class_means, relative_kind, relative_class, degree_of, sharing_by_kind, mean_sharing_by_class,
scale_within_bands, mover_class, distance_km).

"Zip code" is generalized to any cluster or area label (`cluster`, `label_1`, `label_2`), and a
yes/no property of a pair to `flag`.  Not ported (outside the replication analyses, or file and
notebook plumbing): the pedigree REML models (kin_*), the decomposition of the gap between the
halves (gap_design ... gap_search), the KING-table and plink plumbing (king_counts, combine_king,
read_plink_table, plink_*_cmd, write_keep, write_pair_subset, autosome_regions), the region
weighting of sharing (window_relatedness, combine_regions, minimum_variance_weights,
crossfit_minimum_variance), ancestry clustering (kmeans_labels, ancestry_clusters,
central_pairs, sharing_deciles), adjust_relatedness, handled_together, liability_factor,
rank_scale, the third-sibling tests (home_status, third_sibling_sharing, two_slopes), the
notebook table builders of chain_lib (sibling_pairs, pair_properties, links_table, gaps_table,
held_fixed_table, by_inbreeding_table, as_heritability_table, property_summary, claims_table,
birth_spacing_table and their helpers) and of sibrule_lib (set_change, gap_change, the
recombination-map functions, strata_likelihood_fit).  Each is a composition of the functions
here or has no bearing on the estimator.

Two or more traits
------------------
`fit_cross` runs the same three regressions on the cross products of two traits A and B,
(a1 - a2)(b1 - b2), (a1 + a2)(b1 + b2) and (a1 b2 + a2 b1) / 2, whose slopes give the genetic
covariance C_A (-2 C_A, +2 C_A and C_A); a single trait is the case A = B.  `fit` and
`fit_cross` share one engine (`_core`), so the diagonal of fit_cross's covariance matrix is
fit's var_a to the last bit.  The user-facing functions stay apart: `fit` for one trait at a
time, `fit_cross` for pairs of traits (covariances, genetic correlations rg = C_A / sqrt(V_A V_B)
for each regression, within-person and cross-member covariances, the covariance shared at zero
sharing), all with leave-one-block-out values over the same blocks.

Several relationship types
--------------------------
Relative pairs can be split into relationship types (reltypes: for example degree combined with
a band of age gap).  `fit_by_reltype` and `fit_cross_by_reltype` fit each reltype apart (its own
intercepts, so sharing is centered on each reltype's own mean), then `pool` combines the
reltypes by inverse variance, element by element, for groups of reltypes (e.g. degrees) and for
all reltypes, and takes every set minus a reference set.  Pooled leave-one-block-out values are
the same combination of the reltypes' values, so SEs and differences keep the covariance between
reltypes of one family.  `pool` takes any set of `fit`, `fit_cross` or `gxe` results on
the same blocks.

Strata and gene-environment interaction
---------------------------------------
`by_stratum` fits each level of a pair label (a 0/1 flag, an age band, a mover class) and every
level minus a reference.  `gxe` estimates gene-environment interaction: V_A changes linearly
along measured properties of the pair (moderators such as mean age or age gap).  For each
response the slope on sharing gets an interaction with each centered moderator, while the
moderators' own terms absorb purely environmental shifts in resemblance; V_A at the
moderators' means and its trends are combined across the two halves as in `fit`.

Extending to other relationship classes
---------------------------------------
The core is class-agnostic: any pair list with realized sharing and a class label works
(`relationship=`, folded into the strata so that each class has its own intercepts, with
per-class diagnostics of the sharing: count, mean, SD, and the offset of the mean from
`expected`).  Cousin regression is `fit(..., relationship='first_cousin', expected=0.125)`; a
mixed fit pools the slope across classes, each with its own intercepts.  A class-specific front
end (like `falconer.sibreg`) is a thin wrapper that fixes `relationship` and `expected` and adds
that class's pair rules.
"""
import math
import time
import zlib
from dataclasses import dataclass, field

import numpy as np

from .results import Result

__all__ = [
    'RelRegResult', 'CrossResult', 'GxEResult', 'PooledResult', 'ByStratumResult', 'Statistics', 'REGRESSIONS',
    'fit', 'fit_cross', 'gxe', 'fit_by_reltype', 'fit_cross_by_reltype', 'pool',
    'by_stratum', 'class_summary', 'halves_by_class', 'placebo',
    'cluster_fixed_effects', 'cluster_variance_of_sharing',
    'sharing_gap', 'sharing_gap_given', 'sharing_slope', 'sharing_by_class', 'sharing_predictors',
    'split_correlation', 'flag_bias', 'held_fixed_regression',
    'mean_over_traits', 'mean_with_jackknife', 'halves_summary', 'halves_loo', 'jackknife_change',
    'pair_correlation', 'assign_blocks', 'center', 'slope_loo', 'jackknife_se', 'jackknife_cov',
    'jackknife_statistic', 'rank_link', 'flag_gap',
    'genetic_correlation', 'ratio_jackknife', 'fixed_effect_meta', 'expected_se', 'connected_families',
    'regression_over_estimates', 'block_composite', 'slope_within_and_between',
]

REGRESSIONS = ('sq_diff', 'sq_sum', 'cross_product', 'combined')
_NAN = float('nan')


# ---------------------------------------------------------------------------------------------
# general utilities
# ---------------------------------------------------------------------------------------------

def _factorize(labels, use_na_sentinel=True):
    """(codes, uniques) in order of first appearance; missing labels get -1 unless
    use_na_sentinel=False (then they are a value of their own)."""
    import pandas as pd
    arr = np.asarray(labels)
    if arr.dtype.kind not in 'biufUSO':
        arr = arr.astype(object)
    codes, uniq = pd.factorize(arr, use_na_sentinel=use_na_sentinel)
    return np.asarray(codes, dtype=np.int64), list(np.asarray(uniq, dtype=object))


def assign_blocks(labels, *, n_blocks=100, method='hash'):
    """Jackknife block of each row from its unit label (family, area, ...).

    method='hash' (default): crc32(str(label)) mod n_blocks, the reference package's
    `family_blocks`; a unit's block is a function of its label alone, so it is the same
    in every trait and every subset of pairs.  method='contiguous': the units, in order of
    first appearance, in min(n_blocks, number of units) runs of nearly equal numbers of units.  Returns an int64 array."""
    n_blocks = int(n_blocks)
    if n_blocks < 2:
        raise ValueError('n_blocks must be at least 2, got %r' % (n_blocks,))
    if method == 'hash':
        codes, uniq = _factorize(labels)
        h = np.array([zlib.crc32(str(u).encode()) % n_blocks for u in uniq], dtype=np.int64)
        out = h[codes] if len(codes) else np.zeros(0, dtype=np.int64)
        miss = np.flatnonzero(codes < 0)
        if len(miss):                      # missing labels hash as written (None, nan), one by one
            arr = np.asarray(labels, dtype=object)
            out[miss] = [zlib.crc32(str(arr[i]).encode()) % n_blocks for i in miss]
        return out
    if method == 'contiguous':
        codes, uniq = _factorize(labels, use_na_sentinel=False)
        k = len(uniq)
        B = max(1, min(n_blocks, k))
        return (codes * B // max(k, 1)).astype(np.int64)
    raise ValueError("method must be 'hash' or 'contiguous', got %r" % (method,))


def _center_codes(x, code, n_codes):
    cnt = np.bincount(code, minlength=n_codes).astype(float)
    m = np.bincount(code, weights=x, minlength=n_codes) / np.where(cnt > 0, cnt, 1.0)
    return x - m[code]


def center(x, strata=None):
    """x minus its stratum mean (rows whose stratum label is missing get NaN, as a pandas
    groupby would give).  strata=None: one stratum."""
    x = np.asarray(x, dtype=float)
    if strata is None:
        return x - x.mean()
    code, uniq = _factorize(strata)
    out = np.full(len(x), np.nan)
    ok = code >= 0
    out[ok] = _center_codes(x[ok], code[ok], len(uniq))
    return out


def jackknife_se(loo):
    """Delete-one-block jackknife standard error from the leave-one-block-out values:
    sqrt((B - 1) / B sum (loo - mean)^2) over all B values (NaN if any is NaN)."""
    loo = np.asarray(loo, dtype=float)
    n = len(loo)
    return float(np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))


def jackknife_cov(loo):
    """Jackknife covariance matrix of several quantities from their leave-one-block-out values,
    loo (B, k): (B - 1) / B D'D with D the deviations from the column means."""
    loo = np.asarray(loo, dtype=float)
    B = loo.shape[0]
    D = loo - loo.mean(axis=0)
    return (B - 1) / B * D.T @ D


def slope_loo(x, z, strata, block, n_blocks):
    """Slope of z on x with one intercept per stratum, and its leave-one-block-out values (the
    reference package's `_slope_loo`): x and z centered within stratum on all rows, then
    sum(x z) / sum(x x) with each block's sums removed in turn.  Returns (slope, loo (n_blocks,))."""
    x = center(x, strata)
    z = center(z, strata)
    return _slope_loo_centered(x, z, np.asarray(block), n_blocks)


def _slope_loo_centered(x, z, block, n_blocks):
    sxx = np.bincount(block, weights=x * x, minlength=n_blocks)
    sxz = np.bincount(block, weights=x * z, minlength=n_blocks)
    with np.errstate(invalid='ignore', divide='ignore'):
        full = sxz.sum() / sxx.sum()
        loo = (sxz.sum() - sxz) / (sxx.sum() - sxx)
    return float(full), loo


def jackknife_statistic(stat, block, n_blocks=100):
    """Delete-one-block jackknife of an arbitrary statistic.

    stat(keep) computes the statistic on the rows where `keep` (a boolean mask) is True.
    Returns (stat on all rows, jackknife SE over the finite leave-one-block-out values);
    (NaN, NaN) when the full value is not finite or fewer than n_blocks // 2 deletions give a
    finite value.  Reference: chain_lib.jackknife_statistic."""
    block = np.asarray(block)
    full = stat(np.ones(len(block), dtype=bool))
    loo = np.array([stat(block != b) for b in range(n_blocks)], dtype=float)
    loo = loo[np.isfinite(loo)]
    if not np.isfinite(full) or len(loo) < n_blocks // 2:
        return _NAN, _NAN
    return float(full), float(np.sqrt((len(loo) - 1) / len(loo) * ((loo - loo.mean()) ** 2).sum()))


def jackknife_change(value, loo, reference, loo_reference):
    """Difference of two estimates whose leave-one-block-out arrays share blocks, with the
    jackknife SE of the difference.  Returns (value - reference, se, z).  Reference:
    sibibd_lib.jackknife_change."""
    change = float(value - reference)
    se = jackknife_se(np.asarray(loo, dtype=float) - np.asarray(loo_reference, dtype=float))
    return change, se, (change / se if se > 0 else _NAN)


def _resolve_blocks(blocks, n_blocks, units, n):
    """(block per pair (n,), B, method) from the blocks= and n_blocks= options."""
    if isinstance(blocks, str):
        B = 100 if n_blocks is None else int(n_blocks)
        if B < 2:
            raise ValueError('n_blocks must be at least 2, got %r' % (n_blocks,))
        block = assign_blocks(units, n_blocks=B, method=blocks)
        if blocks == 'contiguous':
            B = int(block.max()) + 1 if n else B
            if B < 2:
                raise ValueError('blocks="contiguous" needs at least two jackknife units')
        return block, B, blocks
    block = np.asarray(blocks)
    if block.shape != (n,) or block.dtype.kind not in 'iu':
        raise ValueError('blocks must be "hash", "contiguous" or an integer array with one block per pair (%d)' % n)
    if n and block.min() < 0:
        raise ValueError('block numbers must be non-negative')
    top = int(block.max()) + 1 if n else 0
    B = top if n_blocks is None else int(n_blocks)
    if B < top:
        raise ValueError('n_blocks (%d) must exceed the largest block number (%d)' % (B, top - 1))
    if B < 2:
        raise ValueError('the jackknife needs at least two blocks')
    return block.astype(np.int64), B, 'given'


# ---------------------------------------------------------------------------------------------
# result records
# ---------------------------------------------------------------------------------------------

@dataclass
class RelRegResult(Result):
    """The result of `fit`.  T traits, R = 4 regressions in the order of `regressions`
    (sq_diff, sq_sum, cross_product, combined), S strata, B jackknife blocks.

    table() estimates (traits suffix "(name)" unless one unnamed trait was fitted):
        var_a                     combined additive variance (trait units)
        var_a[sq_diff|sq_sum|cross_product]   each Haseman-Elston regression's estimate
        var_p                     trait variance over pair members (pooled within strata)
        h2, h2[<regression>]      var_a / var_p
        pair_r                    correlation between the two members (each pair both ways)
        intercept[<regression>:<stratum>]   intercept at the stratum's mean sharing
        mean_pi[<class>], offset[<class>]   sharing by relationship class (with relationship=),
                                  offset = mean - expected
    """
    traits: list
    regressions: tuple
    strata: list
    n_blocks: int
    block_method: str
    standardize: bool
    scale: np.ndarray                   # (T,) trait divided by this before fitting (1: none)
    n_pairs: np.ndarray                 # (T,) pairs used
    n_families: np.ndarray              # (T,) distinct family labels among them (0 if no family)
    n_clusters: np.ndarray              # (T,) distinct jackknife units among them
    n_blocks_used: np.ndarray           # (T,) non-empty blocks
    var_a: np.ndarray                   # (T, R)
    var_a_se: np.ndarray                # (T, R)
    var_a_cov: np.ndarray               # (T, R, R) jackknife covariance across the regressions
    weight: np.ndarray                  # (T,) weight of sq_diff in the combined estimate
    var_p: np.ndarray                   # (T,)
    var_p_se: np.ndarray
    h2: np.ndarray                      # (T, R) var_a / var_p
    h2_se: np.ndarray
    cov_traits: np.ndarray              # (T, T) jackknife covariance of the combined var_a across traits
    cov_traits_h2: np.ndarray           # (T, T) the same for the combined h2
    pair_r: np.ndarray                  # (T,)
    pair_r_se: np.ndarray
    sd_pi: np.ndarray                   # (T,) SD of sharing centered within stratum
    intercept: np.ndarray               # (T, 3, S) sq_diff, sq_sum, cross_product, at the stratum mean pi
    intercept_se: np.ndarray
    intercept_at_zero: np.ndarray       # (T, 3, S) extrapolated to pi = 0
    intercept_at_zero_se: np.ndarray
    stratum_n: np.ndarray               # (T, S) pairs per stratum
    stratum_mean_pi: np.ndarray         # (T, S)
    stratum_sd_pi: np.ndarray           # (T, S)
    relationship: list = None           # relationship classes (None: not given)
    expected: dict = None               # {class: expected sharing}
    class_n: np.ndarray = None          # (C,) pairs with sharing per class
    class_mean_pi: np.ndarray = None
    class_mean_pi_se: np.ndarray = None
    class_sd_pi: np.ndarray = None
    class_offset: np.ndarray = None     # mean - expected (NaN where none expected)
    class_offset_se: np.ndarray = None
    loo_var_a: np.ndarray = field(default=None, repr=False)      # (T, R, B)
    loo_var_p: np.ndarray = field(default=None, repr=False)      # (T, B)
    loo_h2: np.ndarray = field(default=None, repr=False)         # (T, R, B)
    loo_pair_r: np.ndarray = field(default=None, repr=False)     # (T, B)
    loo_intercept: np.ndarray = field(default=None, repr=False)  # (T, 3, S, B)
    loo_class_mean_pi: np.ndarray = field(default=None, repr=False)  # (C, B)
    block: np.ndarray = field(default=None, repr=False)          # (n,) block of each input pair
    pairs_used: np.ndarray = field(default=None, repr=False)     # (n, T) bool
    _unnamed: bool = field(default=False, repr=False)

    _dict_exclude = ('loo_var_a', 'loo_var_p', 'loo_h2', 'loo_pair_r', 'loo_intercept',
                     'loo_class_mean_pi', 'block', 'pairs_used', '_unnamed')

    def _tags(self, t):
        return () if self._unnamed else (self.traits[t],)

    def trait_index(self, trait=None):
        """Position of a trait (by name or position; None: the only trait)."""
        if trait is None:
            if len(self.traits) != 1:
                raise ValueError('this result has %d traits: name one' % len(self.traits))
            return 0
        if isinstance(trait, (int, np.integer)) and not isinstance(trait, bool):
            return int(trait)
        if trait not in self.traits:
            raise KeyError('no trait %r; traits: %s' % (trait, self.traits))
        return self.traits.index(trait)

    def _params(self):
        R = self.regressions
        for t in range(len(self.traits)):
            tt = self._tags(t)
            yield 'var_a', None, tt, self.var_a[t, 3], self.var_a_se[t, 3]
            for r in range(3):
                yield 'var_a', R[r], tt, self.var_a[t, r], self.var_a_se[t, r]
            yield 'var_p', None, tt, self.var_p[t], self.var_p_se[t]
            yield 'h2', None, tt, self.h2[t, 3], self.h2_se[t, 3]
            for r in range(3):
                yield 'h2', R[r], tt, self.h2[t, r], self.h2_se[t, r]
            yield 'pair_r', None, tt, self.pair_r[t], self.pair_r_se[t]
            for r in range(3):
                for s, lab in enumerate(self.strata):
                    yield 'intercept', '%s:%s' % (R[r], lab), tt, self.intercept[t, r, s], self.intercept_se[t, r, s]
        if self.relationship is not None:
            for c, lab in enumerate(self.relationship):
                yield 'mean_pi', lab, (), self.class_mean_pi[c], self.class_mean_pi_se[c]
                if np.isfinite(self.class_offset[c]):
                    yield 'offset', lab, (), self.class_offset[c], self.class_offset_se[c]

    def _pool_parts(self):
        """{param: (estimate, se, loo, namer)} of the quantities `pool` combines across reltypes."""
        R = self.regressions

        def namer(prm):
            return lambda idx: (prm, None if idx[1] == 3 else R[idx[1]], self._tags(idx[0]))
        return dict(var_a=(self.var_a, self.var_a_se, self.loo_var_a, namer('var_a')),
                    h2=(self.h2, self.h2_se, self.loo_h2, namer('h2')))

    def _pool_count(self):
        return self.n_pairs, np.isfinite(self.var_a[:, 3])


@dataclass
class ByStratumResult(Result):
    """The result of `by_stratum`: one `fit` on all pairs with a level, one per level, on the
    same jackknife blocks, and every level MINUS the reference level with a jackknife over those
    blocks.

    For a 0/1 flag the levels are 'flag 1' and 'flag 0' and the reference is flag 0.  With two
    levels, `difference` (T, R) and `difference_h2` (T,) are the other level minus the
    reference; `contrast` holds the same for any number of levels, one row per level (the
    reference's row is zero).

    table() estimates: var_a[<fit>:<regression>] and h2[<fit>] for each fit; with two levels
    difference[<regression>] and difference_h2; with more, difference[<level> minus
    <reference>(:<regression>)] and difference_h2[<level> minus <reference>]."""
    labels: tuple                       # names of the fits: all pairs, then the levels
    fits: dict                          # {label: RelRegResult}
    traits: list
    regressions: tuple
    levels: list                        # labels of the levels (labels[1:])
    reference: str                      # label of the reference level
    contrast: np.ndarray                # (L, T, R) var_a, level minus reference
    contrast_se: np.ndarray
    contrast_h2: np.ndarray             # (L, T) combined h2, level minus reference
    contrast_h2_se: np.ndarray
    n_blocks: int
    difference: np.ndarray = None       # (T, R) two levels: the other minus the reference
    difference_se: np.ndarray = None
    difference_h2: np.ndarray = None    # (T,)
    difference_h2_se: np.ndarray = None
    loo_contrast: np.ndarray = field(default=None, repr=False)       # (L, T, R, B)
    loo_contrast_h2: np.ndarray = field(default=None, repr=False)    # (L, T, B)
    loo_difference: np.ndarray = field(default=None, repr=False)     # (T, R, B)
    loo_difference_h2: np.ndarray = field(default=None, repr=False)  # (T, B)
    _unnamed: bool = field(default=False, repr=False)

    _dict_exclude = ('loo_contrast', 'loo_contrast_h2', 'loo_difference', 'loo_difference_h2', '_unnamed')

    def _params(self):
        for t, name in enumerate(self.traits):
            tt = () if self._unnamed else (name,)
            for lab in self.labels:
                f = self.fits[lab]
                for r, reg in enumerate(self.regressions):
                    yield 'var_a', '%s:%s' % (lab, reg), tt, f.var_a[t, r], f.var_a_se[t, r]
                yield 'h2', lab, tt, f.h2[t, 3], f.h2_se[t, 3]
            if self.difference is not None:
                for r, reg in enumerate(self.regressions):
                    yield 'difference', reg, tt, self.difference[t, r], self.difference_se[t, r]
                yield 'difference_h2', None, tt, self.difference_h2[t], self.difference_h2_se[t]
            else:
                for k, lev in enumerate(self.levels):
                    if lev == self.reference:
                        continue
                    tag = '%s minus %s' % (lev, self.reference)
                    yield 'difference', tag, tt, self.contrast[k, t, 3], self.contrast_se[k, t, 3]
                    for r in range(3):
                        yield ('difference', '%s:%s' % (tag, self.regressions[r]), tt, self.contrast[k, t, r],
                               self.contrast_se[k, t, r])
                    yield 'difference_h2', tag, tt, self.contrast_h2[k, t], self.contrast_h2_se[k, t]

    def _pair(self):
        """(label of the non-reference level, label of the reference) of a two-level result."""
        if len(self.levels) != 2:
            raise ValueError('this result has %d levels; a two-level contrast needs two' % len(self.levels))
        other = [lev for lev in self.levels if lev != self.reference][0]
        return other, self.reference


@dataclass
class Statistics(Result):
    """A set of named statistics with standard errors (NaN where none), from one of the
    companion analyses.  `stats[name]` gives (estimate, se); `as_dict()` {name: (estimate, se)};
    `frame()` a pandas DataFrame.  Names are display names, param[label]; `extra` keeps the
    analysis's other outputs (leave-one-block-out arrays, null draws, ...)."""
    analysis: str
    params: list
    labels: list
    estimate: np.ndarray
    se: np.ndarray
    n_pairs: int = 0
    extra: dict = field(default_factory=dict, repr=False)

    _dict_exclude = ('extra',)

    @property
    def names(self):
        from .results import estimate_name
        return [estimate_name(p, lab) for p, lab in zip(self.params, self.labels)]

    def _params(self):
        for p, lab, e, s in zip(self.params, self.labels, self.estimate, self.se):
            yield p, lab, (), e, s

    def __getitem__(self, name):
        names = self.names
        if name not in names:
            raise KeyError('no statistic %r; this result has %s' % (name, ', '.join(names)))
        i = names.index(name)
        return float(self.estimate[i]), float(self.se[i])

    def __contains__(self, name):
        return name in self.names

    def as_dict(self):
        return {nm: (float(e), float(s)) for nm, e, s in zip(self.names, self.estimate, self.se)}

    def frame(self):
        import pandas as pd
        return pd.DataFrame({'param': self.params, 'label': self.labels,
                             'estimate': np.asarray(self.estimate, dtype=float),
                             'se': np.asarray(self.se, dtype=float)})


def _stats(analysis, rows, n_pairs=0, extra=None, messages=None):
    """rows: [(param, label, estimate, se)] -> Statistics."""
    return Statistics(analysis=analysis, params=[r[0] for r in rows], labels=[r[1] for r in rows],
                      estimate=np.array([float(r[2]) for r in rows]), se=np.array([float(r[3]) for r in rows]),
                      n_pairs=int(n_pairs), extra=dict(extra or {}), messages=list(messages or []))


# ---------------------------------------------------------------------------------------------
# the estimator
# ---------------------------------------------------------------------------------------------

def _as_traits(y1, y2, n):
    Y1, Y2 = np.asarray(y1, dtype=float), np.asarray(y2, dtype=float)
    if Y1.shape != Y2.shape:
        raise ValueError('y1 and y2 must have the same shape, got %s and %s' % (Y1.shape, Y2.shape))
    one_d = Y1.ndim == 1
    if one_d:
        Y1, Y2 = Y1[:, None], Y2[:, None]
    if Y1.ndim != 2:
        raise ValueError('y1, y2 must be (n_pairs,) or (n_pairs, n_traits), got shape %s' % (Y1.shape,))
    if Y1.shape[0] != n:
        raise ValueError('y1, y2 must have one row per pair (%d), got %d' % (n, Y1.shape[0]))
    if Y1.shape[1] == 0:
        raise ValueError('y1, y2 have no trait columns')
    return Y1, Y2, one_d


def _labels_arg(v, n, what):
    if v is None:
        return None
    arr = np.asarray(v, dtype=object) if not isinstance(v, np.ndarray) else v
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError('%s must have one label per pair (%d), got shape %s' % (what, n, np.shape(arr)))
    return arr


def _groups(pi, strata, rel_arr):
    """Intercept groups (strata x relationship class), numbered in order of first appearance.
    Returns (valid pairs, group code per pair (-1 if not valid), number of groups, group labels,
    class code per pair, class names (None without relationship))."""
    n = len(pi)
    valid = np.isfinite(pi)
    if strata is not None:
        s_code, s_uniq = _factorize(strata)
        valid &= s_code >= 0
    else:
        s_code, s_uniq = np.zeros(n, dtype=np.int64), ['all']
    if rel_arr is not None:
        c_code, c_uniq = _factorize(rel_arr)
        valid &= c_code >= 0
        c_names = [str(c) for c in c_uniq]
    else:
        c_code, c_uniq, c_names = np.zeros(n, dtype=np.int64), [None], None
    nC = len(c_uniq)
    key = s_code * nC + c_code
    uk, first = np.unique(key[valid], return_index=True)
    rank = np.empty(len(uk), dtype=np.int64)
    rank[np.argsort(first, kind='stable')] = np.arange(len(uk))
    g = np.full(n, -1, dtype=np.int64)
    g[valid] = rank[np.searchsorted(uk, key[valid])]
    labels = [None] * len(uk)
    for k, r in zip(uk, rank):
        s, c = divmod(int(k), nC)
        parts = ([str(s_uniq[s])] if strata is not None else []) + ([str(c_uniq[c])] if rel_arr is not None else [])
        labels[r] = '|'.join(parts) if parts else 'all'
    return valid, g, len(uk), labels, c_code, c_names


def _standardize(Y1, Y2, valid, g, S):
    """Each trait centered within group and scaled to unit variance over pair members, on the
    pairs with both values (NaN scale: no variation).  Returns (Y1, Y2, scale)."""
    Y1, Y2 = Y1.copy(), Y2.copy()
    T = Y1.shape[1]
    scale = np.ones(T)
    for t in range(T):
        ok = valid & np.isfinite(Y1[:, t]) & np.isfinite(Y2[:, t])
        if not ok.any():
            continue
        a, b, s = Y1[ok, t], Y2[ok, t], g[ok]
        cnt = np.bincount(s, minlength=S)
        m = (np.bincount(s, weights=a, minlength=S) + np.bincount(s, weights=b, minlength=S)) / np.where(cnt > 0, 2 * cnt, 1)
        a, b = a - m[s], b - m[s]
        sd = math.sqrt(float((a * a).sum() + (b * b).sum()) / (2 * len(a)))
        if not sd > 0:
            scale[t] = _NAN
            continue
        Y1[ok, t], Y2[ok, t] = a / sd, b / sd
        scale[t] = sd
    return Y1, Y2, scale


def _jk_cols(L):
    """Jackknife SEs of the columns of L (B, k), each as jackknife_se."""
    B = L.shape[0]
    return np.sqrt((B - 1) / B * ((L - L.mean(axis=0)) ** 2).sum(axis=0))


def fit(pi, y1, y2, *, family=None, strata=None, relationship=None, expected=None, cluster=None,
        blocks='hash', n_blocks=None, standardize=False, min_pairs=200, traits=None, log=None):
    """Relative regression of one or several traits on realized sharing.  Returns a
    RelRegResult (see the module docstring for the model, the estimators and the standard
    errors).

    pi            (n_pairs,) realized sharing of each pair (twice the kinship; any class)
    y1, y2        the two members' trait values, (n_pairs,) or (n_pairs, n_traits), adjusted
                  for covariates; NaN = missing (handled trait by trait)
    family        (n_pairs,) family label of each pair (the same for every pair of a sibship); the
                  default jackknife unit, and counted in n_families
    strata        (n_pairs,) intercept groups (ancestry group, say); default one
    relationship  relationship class of each pair, (n_pairs,) labels or one string; folded into
                  the strata (each class gets its own intercepts) and summarized per class
    expected      expected sharing: a number (one class) or {class: value}; with relationship
    cluster       (n_pairs,) jackknife unit (default family; an area label for a jackknife over
                  areas).  With neither, each pair is its own unit
    blocks        'hash' (default: the reference package's family_blocks), 'contiguous', or
                  an integer array with each pair's block
    n_blocks      jackknife blocks; default 100 ('contiguous': at most the number of units;
                  integer blocks: the largest block number + 1)
    standardize   center each trait within stratum and scale it to unit variance over pair
                  members before fitting (var_a is then the heritability)
    min_pairs     a trait with fewer usable pairs gets NaN estimates
    traits        names of the traits (default trait1, trait2, ...)
    log           callable for the progress lines (all lines also go to result.messages)

    Pairs with missing sharing, stratum or relationship are left out; a trait uses the pairs
    with both values present."""
    t_start = time.time()
    msgs = []
    say = _sayer(msgs, log)
    P = _prepare(pi, y1, y2, family, strata, relationship, expected, cluster, blocks, n_blocks, standardize,
                 min_pairs, traits, say)
    n, T, B, S, names = P.n, P.T, P.B, P.S, P.names
    pi, Y1, Y2, g, block, valid = P.pi, P.Y1, P.Y2, P.g, P.block, P.valid

    R = 4
    out = {k: np.full(T, _NAN) for k in ('weight', 'var_p', 'var_p_se', 'pair_r', 'pair_r_se', 'sd_pi')}
    var_a, var_a_se, h2, h2_se = (np.full((T, R), _NAN) for _ in range(4))
    var_a_cov = np.full((T, R, R), _NAN)
    icpt, icpt_se, icpt0, icpt0_se = (np.full((T, 3, S), _NAN) for _ in range(4))
    st_n = np.zeros((T, S), dtype=np.int64)
    st_mean, st_sd = np.full((T, S), _NAN), np.full((T, S), _NAN)
    loo_va, loo_h2 = np.full((T, R, B), _NAN), np.full((T, R, B), _NAN)
    loo_vp, loo_r = np.full((T, B), _NAN), np.full((T, B), _NAN)
    loo_ic = np.full((T, 3, S, B), _NAN)
    n_pairs = np.zeros(T, dtype=np.int64)
    n_fam, n_clu, n_bu = (np.zeros(T, dtype=np.int64) for _ in range(3))
    used = np.zeros((n, T), dtype=bool)
    one_pair = 0

    for t in range(T):
        ok = valid & np.isfinite(Y1[:, t]) & np.isfinite(Y2[:, t])
        n_t = int(ok.sum())
        n_pairs[t] = n_t
        if n_t < max(P.min_pairs, 3):
            say('%s: %d pairs (fewer than %d): no estimate' % (names[t], n_t, max(P.min_pairs, 3)))
            continue
        a, b, p, s, blk = Y1[ok, t], Y2[ok, t], pi[ok], g[ok], block[ok]
        n_fam[t] = len(np.unique(P.fam_code[ok])) if P.fam_code is not None else 0
        n_clu[t] = len(np.unique(P.unit_code[ok]))
        cnt_s = np.bincount(s, minlength=S)
        st_n[t] = cnt_s
        one_pair = max(one_pair, int(((cnt_s > 0) & (cnt_s < 2)).sum()))
        if not np.isfinite(P.scale[t]):
            say('%s: no variation: no estimate' % names[t])
            continue
        x = _center_codes(p, s, S)
        if not np.any(x * x > 0):
            say('%s: sharing does not vary within any stratum on the pairs with this trait: no estimate' % names[t])
            continue
        used[:, t] = ok
        c = _core(a, b, a, b, p, x, s, blk, S, B)
        var_a[t], loo_va[t], var_a_se[t], var_a_cov[t] = c['est'], c['loo'], c['se'], c['cov']
        out['weight'][t], out['sd_pi'][t] = c['weight'], c['sd_pi']
        st_mean[t], st_sd[t] = c['stratum_mean_pi'], c['stratum_sd_pi']
        icpt[t], loo_ic[t], icpt_se[t], icpt0[t], icpt0_se[t] = (c['intercept'], c['loo_intercept'], c['intercept_se'],
                                                                 c['intercept_at_zero'], c['intercept_at_zero_se'])
        vp, lvp = c['cov_p'], c['loo_cov_p']
        out['var_p'][t], loo_vp[t], out['var_p_se'][t] = vp, lvp, c['cov_p_se']
        with np.errstate(invalid='ignore', divide='ignore'):
            h2[t] = var_a[t] / vp
            loo_h2[t] = loo_va[t] / lvp[None, :]
            h2_se[t] = _jk_cols(loo_h2[t].T)
        out['pair_r'][t], loo_r[t], out['pair_r_se'][t] = c['pair_r'], c['loo_pair_r'], c['pair_r_se']
        n_bu[t] = c['n_blocks_used']

    if one_pair:
        say('strata with a single pair contribute nothing to the slopes (up to %d per trait)' % one_pair)
    with np.errstate(invalid='ignore'):
        cov_traits = jackknife_cov(loo_va[:, 3, :].T) if T else np.zeros((0, 0))
        cov_traits_h2 = jackknife_cov(loo_h2[:, 3, :].T) if T else np.zeros((0, 0))

    res = RelRegResult(
        traits=names, regressions=REGRESSIONS, strata=P.s_labels, n_blocks=int(B), block_method=P.method,
        standardize=bool(standardize), scale=P.scale, n_pairs=n_pairs, n_families=n_fam, n_clusters=n_clu,
        n_blocks_used=n_bu, var_a=var_a, var_a_se=var_a_se, var_a_cov=var_a_cov, weight=out['weight'],
        var_p=out['var_p'], var_p_se=out['var_p_se'], h2=h2, h2_se=h2_se, cov_traits=cov_traits,
        cov_traits_h2=cov_traits_h2, pair_r=out['pair_r'], pair_r_se=out['pair_r_se'], sd_pi=out['sd_pi'],
        intercept=icpt, intercept_se=icpt_se, intercept_at_zero=icpt0, intercept_at_zero_se=icpt0_se,
        stratum_n=st_n, stratum_mean_pi=st_mean, stratum_sd_pi=st_sd,
        loo_var_a=loo_va, loo_var_p=loo_vp, loo_h2=loo_h2, loo_pair_r=loo_r, loo_intercept=loo_ic,
        block=block, pairs_used=used, _unnamed=P.unnamed, messages=msgs,
        diagnostics=dict(n_input_pairs=int(n), n_strata=int(S), min_pairs=P.min_pairs))
    _attach_classes(res, P)
    _say_setup(say, P, cluster, family, T)
    for t in range(T):
        say('  %s: %d pairs, %d families, %d blocks with pairs' % (names[t], n_pairs[t], n_fam[t], n_bu[t]))
    for e in res.table():
        if e.param in ('var_a', 'var_p', 'h2'):
            say('  %-34s %12.6g  (se %.4g)' % (e.name, e.estimate, e.se))
    res.timing = dict(total=time.time() - t_start)
    return res


def _sayer(msgs, log):
    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)
    return say


def _prepare(pi, y1, y2, family, strata, relationship, expected, cluster, blocks, n_blocks, standardize, min_pairs,
             traits, say):
    """Input checks and the setup `fit` and `fit_cross` share: trait matrices, names, jackknife
    blocks, intercept groups, the optional scaling and the sharing by relationship class."""
    import types
    pi = np.asarray(pi, dtype=float)
    if pi.ndim != 1:
        raise ValueError('pi must be (n_pairs,), got shape %s' % (pi.shape,))
    n = len(pi)
    Y1, Y2, one_d = _as_traits(y1, y2, n)
    T = Y1.shape[1]
    if traits is None:
        names = ['trait%d' % (t + 1) for t in range(T)]
    else:
        names = [str(traits)] if isinstance(traits, str) else [str(v) for v in traits]
        if len(names) != T:
            raise ValueError('traits must name each of the %d trait columns, got %d names' % (T, len(names)))
        if len(set(names)) != T:
            raise ValueError('trait names must be distinct: %s' % names)
    unnamed = traits is None and one_d
    if isinstance(min_pairs, bool) or int(min_pairs) != min_pairs or min_pairs < 0:
        raise ValueError('min_pairs must be a non-negative integer, got %r' % (min_pairs,))
    min_pairs = int(min_pairs)
    family = _labels_arg(family, n, 'family')
    cluster = _labels_arg(cluster, n, 'cluster')
    strata = _labels_arg(strata, n, 'strata')
    if isinstance(relationship, str):
        rel_arr = np.full(n, relationship, dtype=object)
    else:
        rel_arr = _labels_arg(relationship, n, 'relationship')
    if expected is not None and rel_arr is None:
        raise ValueError('expected= gives the expected sharing of a relationship class: pass relationship= too')

    units = cluster if cluster is not None else family
    if units is None:
        units = np.arange(n)
        say('no family or cluster labels: each pair is its own jackknife unit')
    block, B, method = _resolve_blocks(blocks, n_blocks, units, n)

    valid, g, S, s_labels, c_code, c_names = _groups(pi, strata, rel_arr)
    n_drop = int(np.isfinite(pi).sum() - valid.sum())
    if n_drop:
        say('%d pairs with sharing have no stratum or relationship label and are left out' % n_drop)
    if standardize:
        Y1, Y2, scale = _standardize(Y1, Y2, valid, g, S)
    else:
        scale = np.ones(T)

    if S == 0 or valid.sum() < 2:
        raise ValueError('fewer than two pairs have sharing (and labels)')
    xv = _center_codes(pi[valid], g[valid], S)
    if not np.any(xv * xv > 0):
        raise ValueError('pi does not vary within any stratum: the regressions have no slope')

    # sharing by relationship class (on every pair with sharing and labels)
    expd, cls = {}, None
    if rel_arr is not None:
        if expected is None:
            expd = {}
        elif isinstance(expected, dict):
            expd = {str(k): float(v) for k, v in expected.items()}
        else:
            if len(c_names) != 1:
                raise ValueError('expected= is one number but there are %d relationship classes: give {class: value}'
                                 % len(c_names))
            expd = {c_names[0]: float(expected)}
        unknown = sorted(set(expd) - set(c_names))
        if unknown:
            say('expected sharing given for classes not in the data: %s' % ', '.join(unknown))
        cls = _class_sharing(pi[valid], c_code[valid], len(c_names), block[valid], B, [expd.get(c, _NAN) for c in c_names])
    return types.SimpleNamespace(
        pi=pi, n=n, Y1=Y1, Y2=Y2, one_d=one_d, T=T, names=names, unnamed=unnamed, min_pairs=min_pairs,
        block=block, B=B, method=method, valid=valid, g=g, S=S, s_labels=s_labels, c_names=c_names,
        rel_arr=rel_arr, expd=expd, cls=cls, scale=scale,
        fam_code=_factorize(family)[0] if family is not None else None, unit_code=_factorize(units)[0])


def _attach_classes(res, P):
    """Copy the sharing-by-class diagnostics of _prepare onto a result."""
    if P.rel_arr is not None:
        res.relationship = P.c_names
        res.expected = {c: P.expd[c] for c in P.c_names if c in P.expd}
        (res.class_n, res.class_mean_pi, res.class_mean_pi_se, res.class_sd_pi, res.class_offset,
         res.class_offset_se, res.loo_class_mean_pi) = P.cls


def _say_setup(say, P, cluster, family, T):
    say('relative regression: %d pairs, %d strata, %d traits; jackknife over %d blocks (%s) of %s'
        % (int(P.valid.sum()), P.S, T, P.B, P.method, 'clusters' if cluster is not None else
           ('families' if family is not None else 'pairs')))
    if P.rel_arr is not None:
        n_c, mean, se, sd, off, off_se, _ = P.cls
        for c, lab in enumerate(P.c_names):
            say('  %-20s %7d pairs  mean sharing %.4f (SD %.4f)%s'
                % (lab, n_c[c], mean[c], sd[c],
                   '' if not np.isfinite(off[c]) else
                   ', %+.4f (se %.2g) from the expected %.4g' % (off[c], off_se[c], P.expd[lab])))


def _core_pre(p, x, s, blk, S, B):
    """Pair-independent per-mask precomputation shared across calls to `_core`."""
    idx = s * B + blk
    SB = S * B
    s_cnt = np.bincount(s, minlength=S).astype(float)
    s_inv = 1.0 / np.where(s_cnt > 0, s_cnt, 1.0)
    sxx = np.bincount(blk, weights=x * x, minlength=B)
    sxx_tot = float(sxx.sum())
    nsb = np.bincount(idx, minlength=SB).reshape(S, B).astype(float)
    n_s = nsb.sum(axis=1)
    n_loo = n_s[:, None] - nsb
    psb = np.bincount(idx, weights=p, minlength=SB).reshape(S, B)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean_pi_s = psb.sum(axis=1) / n_s
        loo_mpi = (psb.sum(axis=1)[:, None] - psb) / n_loo
        stratum_sd_pi = np.sqrt(np.bincount(s, weights=(p - mean_pi_s[s]) ** 2, minlength=S) / n_s)
    mem = 2 * nsb
    cnt_b = np.bincount(blk, minlength=B)
    return dict(idx=idx, SB=SB, s_inv=s_inv, sxx=sxx, sxx_tot=sxx_tot, nsb=nsb, n_s=n_s, n_loo=n_loo,
                mean_pi_s=mean_pi_s, loo_mpi=loo_mpi, stratum_sd_pi=stratum_sd_pi, mem=mem,
                mem_s=mem.sum(axis=1), cnt_b=cnt_b, cnt_tot=float(cnt_b.sum()),
                n_blocks_used=int((cnt_b > 0).sum()), sd_pi=float(x.std()))


def _core(a1, a2, b1, b2, p, x, s, blk, S, B, _pre=None):
    """The engine of `fit` and `fit_cross`: the three Haseman-Elston regressions of a pair of
    traits A (a1, a2: the two members) and B (b1, b2) on sharing, and what goes with them, on
    the pairs given (already filtered; x = sharing centered within stratum code s).

    For two traits the responses are (a1 - a2)(b1 - b2), (a1 + a2)(b1 + b2) and the symmetrized
    cross product (a1 b2 + a2 b1) / 2, whose slopes are -2 C_A, +2 C_A and C_A with C_A the
    genetic covariance.  A single trait is the case b = a (pass the same arrays: b1 is a1 and
    b2 is a2), where they are the squared difference, the squared sum and a1 a2; that case is
    computed with exactly the arithmetic of the one-trait fit.

    Returns a dict: est (4,) sq_diff, sq_sum, cross_product, combined; loo (4, B); se (4,); cov
    (4, 4) their jackknife covariance; weight (of sq_diff in combined); sd_pi; per stratum
    intercepts (3, S) at the stratum mean sharing and at zero, with loo and SEs; cov_p, the
    within-person covariance of A and B pooled within strata (a variance when b = a), its loo
    and SE; var_p_a, var_p_b and r_p (within-person correlation) on these pairs, with loo; pair_r,
    the correlation between members (cross-trait: A of one with B of the other, both ways); and
    cross_mean, the mean over pairs of the symmetrized cross product (not centered), with loo."""
    pre = _core_pre(p, x, s, blk, S, B) if _pre is None else _pre
    s_inv, sxx, sxx_tot = pre['s_inv'], pre['sxx'], pre['sxx_tot']
    same = b1 is a1 and b2 is a2
    if same:
        zs = [(a1 - a2) ** 2, (a1 + a2) ** 2, a1 * a2]
    else:
        zs = [(a1 - a2) * (b1 - b2), (a1 + a2) * (b1 + b2), (a1 * b2 + a2 * b1) / 2]
    slopes, loos = [], []
    with np.errstate(invalid='ignore', divide='ignore'):
        sxx_loo = sxx_tot - sxx
        for z in zs:
            zc = z - (np.bincount(s, weights=z, minlength=S) * s_inv)[s]
            sxz = np.bincount(blk, weights=x * zc, minlength=B)
            sxz_tot = sxz.sum()
            slopes.append(float(sxz_tot / sxx_tot))
            loos.append((sxz_tot - sxz) / sxx_loo)
    vd, vs, vc = -slopes[0] / 2, slopes[1] / 2, slopes[2]
    ld, ls, lc = -loos[0] / 2, loos[1] / 2, loos[2]
    jd, js = jackknife_se(ld) ** 2, jackknife_se(ls) ** 2
    w = js / (js + jd) if js + jd > 0 else 0.5
    lcomb = w * ld + (1 - w) * ls
    L = np.column_stack([ld, ls, lc, lcomb])
    out = dict(est=np.array([vd, vs, vc, w * vd + (1 - w) * vs]), loo=L.T, se=_jk_cols(L), cov=jackknife_cov(L),
               weight=w, sd_pi=pre['sd_pi'])
    # per stratum and block sums
    idx, SB = pre['idx'], pre['SB']

    def sb(v):
        return np.bincount(idx, weights=v, minlength=SB).reshape(S, B)
    n_s, n_loo = pre['n_s'], pre['n_loo']
    icpt, loo_ic, icpt_se = np.full((3, S), _NAN), np.full((3, S, B), _NAN), np.full((3, S), _NAN)
    icpt0, icpt0_se = np.full((3, S), _NAN), np.full((3, S), _NAN)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean_pi_s, loo_mpi = pre['mean_pi_s'], pre['loo_mpi']
        out['stratum_mean_pi'] = mean_pi_s
        out['stratum_sd_pi'] = pre['stratum_sd_pi']
        for r, z in enumerate(zs):
            zsb = sb(z)
            mz = zsb.sum(axis=1) / n_s
            lz = (zsb.sum(axis=1)[:, None] - zsb) / n_loo
            icpt[r], loo_ic[r] = mz, lz
            icpt_se[r] = [jackknife_se(row) for row in lz]
            sl = slopes[r]
            icpt0[r] = mz - sl * mean_pi_s
            l0 = lz - loos[r][None, :] * loo_mpi
            icpt0_se[r] = [jackknife_se(row) for row in l0]
        out.update(intercept=icpt, loo_intercept=loo_ic, intercept_se=icpt_se, intercept_at_zero=icpt0,
                   intercept_at_zero_se=icpt0_se)
        # within-person covariance over members, pooled within strata, and its leave-one-block-out values
        mem, mem_s = pre['mem'], pre['mem_s']

        def pooled(Ya, Yb, Y2s, Ms):
            return np.where(Ms > 0, Y2s - Ya * Yb / np.where(Ms > 0, Ms, 1), 0.0).sum(axis=0) / Ms.sum(axis=0)

        def pooled_loo(ya, yb, y2):
            full = float(pooled(ya.sum(axis=1), yb.sum(axis=1), y2.sum(axis=1), mem_s))
            loo = pooled(ya.sum(axis=1)[:, None] - ya, yb.sum(axis=1)[:, None] - yb, y2.sum(axis=1)[:, None] - y2,
                         mem_s[:, None] - mem)
            return full, loo
        ya = sb(a1 + a2)
        if same:
            cp, lcp = pooled_loo(ya, ya, sb(a1 * a1 + a2 * a2))
            out.update(var_p_a=cp, loo_var_p_a=lcp, var_p_b=cp, loo_var_p_b=lcp)
        else:
            yb = sb(b1 + b2)
            cp, lcp = pooled_loo(ya, yb, sb(a1 * b1 + a2 * b2))
            va, lva = pooled_loo(ya, ya, sb(a1 * a1 + a2 * a2))
            vb, lvb = pooled_loo(yb, yb, sb(b1 * b1 + b2 * b2))
            out.update(var_p_a=va, loo_var_p_a=lva, var_p_b=vb, loo_var_p_b=lvb)
        out.update(cov_p=cp, loo_cov_p=lcp, cov_p_se=jackknife_se(lcp))
        out['r_p'] = cp / math.sqrt(out['var_p_a'] * out['var_p_b']) if out['var_p_a'] * out['var_p_b'] > 0 else _NAN
        out['loo_r_p'] = lcp / np.sqrt(out['loo_var_p_a'] * out['loo_var_p_b'])
    # correlation between the members (each pair entered both ways)
    if same:
        r_full, r_loo = _pair_corr_sums(a1, a2, blk, B)
    else:
        r_full, r_loo = _cross_corr_sums(a1, a2, b1, b2, blk, B)
    out.update(pair_r=r_full, loo_pair_r=r_loo, pair_r_se=jackknife_se(r_loo))
    tot, cnt, cnt_tot = np.bincount(blk, weights=zs[2], minlength=B), pre['cnt_b'], pre['cnt_tot']
    with np.errstate(invalid='ignore', divide='ignore'):
        out.update(cross_mean=float(tot.sum() / cnt_tot), loo_cross_mean=(tot.sum() - tot) / (cnt_tot - cnt))
    out['n_blocks_used'] = pre['n_blocks_used']
    return out


def _class_sharing(p, code, C, blk, B, expected):
    """Per class: n, mean, its jackknife SE, SD, offset from expected and its SE, loo means."""
    idx = code * B + blk
    nsb = np.bincount(idx, minlength=C * B).reshape(C, B).astype(float)
    psb = np.bincount(idx, weights=p, minlength=C * B).reshape(C, B)
    n_c = nsb.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = psb.sum(axis=1) / n_c
        loo = (psb.sum(axis=1)[:, None] - psb) / (n_c[:, None] - nsb)
        sd = np.sqrt(np.bincount(code, weights=(p - mean[code]) ** 2, minlength=C) / n_c)
    se = np.array([jackknife_se(row) for row in loo])
    exp = np.asarray(expected, dtype=float)
    offset = mean - exp
    off_se = np.where(np.isfinite(exp), se, _NAN)
    return n_c.astype(np.int64), mean, se, sd, offset, off_se, loo


def _pair_corr_sums(a, b, blk, B):
    sums = [np.bincount(blk, weights=v, minlength=B) for v in (np.ones(len(a)), a + b, a * a + b * b, a * b)]

    def corr(n, s, ss, ab):
        n2 = 2 * n
        mean = s / n2
        var = ss / n2 - mean ** 2
        return (ab / n - mean ** 2) / var
    tot = [v.sum() for v in sums]
    with np.errstate(invalid='ignore', divide='ignore'):
        loo = corr(*[tv - v for tv, v in zip(tot, sums)])
    return float(corr(*tot)), loo


def _cross_corr_sums(a1, a2, b1, b2, blk, B):
    """Correlation of trait A in one member with trait B in the other, each pair entered both
    ways, over the members; the cross-trait form of _pair_corr_sums.  Returns (r, loo)."""
    sums = [np.bincount(blk, weights=v, minlength=B)
            for v in (np.ones(len(a1)), a1 + a2, b1 + b2, a1 * a1 + a2 * a2, b1 * b1 + b2 * b2, a1 * b2 + a2 * b1)]

    def corr(n, sa, sb, saa, sbb, sab):
        n2 = 2 * n
        ma, mb = sa / n2, sb / n2
        return (sab / n2 - ma * mb) / np.sqrt((saa / n2 - ma ** 2) * (sbb / n2 - mb ** 2))
    tot = [v.sum() for v in sums]
    with np.errstate(invalid='ignore', divide='ignore'):
        loo = corr(*[tv - v for tv, v in zip(tot, sums)])
        full = corr(*tot)
    return float(full), loo


def sharing_by_class(pi, relationship, *, expected=None, family=None, cluster=None, blocks='hash',
                     n_blocks=None):
    """Realized sharing by relationship class: n, mean (with a jackknife SE), SD, and the offset
    of the mean from the expected sharing (is the measure centered?  Parent-offspring pairs,
    who share exactly half, check it).  Returns Statistics with n_pairs[<class>],
    mean_pi[<class>], sd_pi[<class>] and offset[<class>]."""
    pi = np.asarray(pi, dtype=float)
    n = len(pi)
    rel = np.full(n, relationship, dtype=object) if isinstance(relationship, str) else _labels_arg(relationship, n, 'relationship')
    units = cluster if cluster is not None else (family if family is not None else np.arange(n))
    block, B, _ = _resolve_blocks(blocks, n_blocks, _labels_arg(units, n, 'cluster'), n)
    code, uniq = _factorize(rel)
    ok = np.isfinite(pi) & (code >= 0)
    names = [str(c) for c in uniq]
    if isinstance(expected, dict):
        exp = [float(expected.get(c, _NAN)) for c in names]
    elif expected is None:
        exp = [_NAN] * len(names)
    else:
        exp = [float(expected)] * len(names)
    n_c, mean, se, sd, off, off_se, loo = _class_sharing(pi[ok], code[ok], len(names), block[ok], B, exp)
    rows = []
    for c, lab in enumerate(names):
        rows += [('n_pairs', lab, n_c[c], _NAN), ('mean_pi', lab, mean[c], se[c]), ('sd_pi', lab, sd[c], _NAN),
                 ('offset', lab, off[c], off_se[c])]
    return _stats('sharing_by_class', rows, int(ok.sum()), dict(loo_mean_pi=loo, expected=dict(zip(names, exp)), n_blocks=B))


# ---------------------------------------------------------------------------------------------
# two or more traits: genetic covariances
# ---------------------------------------------------------------------------------------------

@dataclass
class CrossResult(Result):
    """The result of `fit_cross`.  T traits, R = 4 regressions in the order of `regressions`
    (sq_diff, sq_sum, cross_product, combined), S strata, B jackknife blocks.  Matrices over
    traits are symmetric; entry [i, i] is trait i alone, on the pairs that have it (exactly
    `fit`'s numbers), entry [i, j] the pair of traits on the pairs that have both.

    table() estimates (traits in the suffix: one name for a trait, two for a pair of traits):
        var_a, var_a[<regression>]          (i)  each trait's additive variance (trait units)
        var_p, h2, h2[<regression>], pair_r (i)  as in `fit`
        cov_a, cov_a[<regression>]          (i,j) genetic covariance (trait units)
        rg, rg[<regression>]                (i,j) genetic correlation
        cov_a_std                           (i,j) cov_a over the root of the two var_p
        cov_p, r_p                          (i,j) within-person covariance and correlation
        cross_r                             (i,j) correlation of A in one member with B in the other
        cross_cov                           (i,j) mean of (a1 b2 + a2 b1) / 2 over pairs
        shared                              (i,j) cross_cov - cov_a x mean sharing
        var_a_common[<other trait>]         (i)  with variances='common'
    """
    traits: list
    regressions: tuple
    strata: list
    n_blocks: int
    block_method: str
    standardize: bool
    scale: np.ndarray                   # (T,)
    variances: str                      # 'own' or 'common': the variances in rg's denominator
    least: float                        # rg is NaN unless both variances exceed this
    n_pairs: np.ndarray                 # (T, T)
    n_families: np.ndarray              # (T, T)
    n_clusters: np.ndarray              # (T, T)
    n_blocks_used: np.ndarray           # (T, T)
    cov_a: np.ndarray                   # (T, T, R)
    cov_a_se: np.ndarray
    cov_a_cov: np.ndarray               # (T, T, R, R) jackknife covariance across the regressions
    weight: np.ndarray                  # (T, T) weight of sq_diff in the combined estimate
    cov_a_std: np.ndarray               # (T, T, R) cov_a / sqrt(var_p_i var_p_j); diagonal = h2
    cov_a_std_se: np.ndarray
    rg: np.ndarray                      # (T, T, R)
    rg_se: np.ndarray
    var_p: np.ndarray                   # (T,) each trait's variance over pair members (its own pairs)
    var_p_se: np.ndarray
    cov_p: np.ndarray                   # (T, T) within-person covariance, pooled within strata
    cov_p_se: np.ndarray
    r_p: np.ndarray                     # (T, T) within-person correlation (same pairs as cov_p)
    r_p_se: np.ndarray
    cross_r: np.ndarray                 # (T, T) cross-member correlation; diagonal = pair_r
    cross_r_se: np.ndarray
    cross_cov: np.ndarray               # (T, T) mean over pairs of (a1 b2 + a2 b1) / 2
    cross_cov_se: np.ndarray
    shared: np.ndarray                  # (T, T) cross_cov - cov_a[combined] x mean_pi
    shared_se: np.ndarray
    mean_pi: np.ndarray                 # (T, T) mean sharing of the pairs used
    sd_pi: np.ndarray                   # (T, T) SD of sharing centered within stratum
    intercept: np.ndarray               # (T, T, 3, S) sq_diff, sq_sum, cross_product at the stratum mean pi
    intercept_se: np.ndarray
    intercept_at_zero: np.ndarray       # (T, T, 3, S)
    intercept_at_zero_se: np.ndarray
    stratum_n: np.ndarray               # (T, T, S)
    stratum_mean_pi: np.ndarray         # (T, T, S)
    stratum_sd_pi: np.ndarray           # (T, T, S)
    var_a_common: np.ndarray = None     # (T, T, R) [i, j]: trait i's var_a on the pairs with i and j
    var_a_common_se: np.ndarray = None
    relationship: list = None
    expected: dict = None
    class_n: np.ndarray = None
    class_mean_pi: np.ndarray = None
    class_mean_pi_se: np.ndarray = None
    class_sd_pi: np.ndarray = None
    class_offset: np.ndarray = None
    class_offset_se: np.ndarray = None
    loo_cov_a: np.ndarray = field(default=None, repr=False)          # (T, T, R, B)
    loo_cov_a_std: np.ndarray = field(default=None, repr=False)      # (T, T, R, B)
    loo_rg: np.ndarray = field(default=None, repr=False)             # (T, T, R, B)
    loo_var_p: np.ndarray = field(default=None, repr=False)          # (T, B)
    loo_cov_p: np.ndarray = field(default=None, repr=False)          # (T, T, B)
    loo_r_p: np.ndarray = field(default=None, repr=False)            # (T, T, B)
    loo_cross_r: np.ndarray = field(default=None, repr=False)        # (T, T, B)
    loo_cross_cov: np.ndarray = field(default=None, repr=False)      # (T, T, B)
    loo_shared: np.ndarray = field(default=None, repr=False)         # (T, T, B)
    loo_intercept: np.ndarray = field(default=None, repr=False)      # (T, T, 3, S, B)
    loo_var_a_common: np.ndarray = field(default=None, repr=False)   # (T, T, R, B)
    loo_class_mean_pi: np.ndarray = field(default=None, repr=False)  # (C, B)
    block: np.ndarray = field(default=None, repr=False)              # (n,)
    pairs_used: np.ndarray = field(default=None, repr=False)         # (n, T) each trait's own pairs

    _dict_exclude = ('loo_cov_a', 'loo_cov_a_std', 'loo_rg', 'loo_var_p', 'loo_cov_p', 'loo_r_p', 'loo_cross_r',
                     'loo_cross_cov', 'loo_shared', 'loo_intercept', 'loo_var_a_common', 'loo_class_mean_pi',
                     'block', 'pairs_used', 'intercept', 'intercept_se', 'intercept_at_zero', 'intercept_at_zero_se',
                     'cov_a_cov')

    # the diagonal, in fit's layout
    @property
    def var_a(self):
        """(T, R) each trait's additive variance (the diagonal of cov_a)."""
        return np.array([self.cov_a[t, t] for t in range(len(self.traits))])

    @property
    def var_a_se(self):
        return np.array([self.cov_a_se[t, t] for t in range(len(self.traits))])

    @property
    def h2(self):
        """(T, R) var_a / var_p (the diagonal of cov_a_std)."""
        return np.array([self.cov_a_std[t, t] for t in range(len(self.traits))])

    @property
    def h2_se(self):
        return np.array([self.cov_a_std_se[t, t] for t in range(len(self.traits))])

    def trait_index(self, trait):
        """Position of a trait (by name or position)."""
        if isinstance(trait, (int, np.integer)) and not isinstance(trait, bool):
            return int(trait)
        if trait not in self.traits:
            raise KeyError('no trait %r; traits: %s' % (trait, self.traits))
        return self.traits.index(trait)

    def _matrices(self):
        """{param: (estimate, se, loo)} of the per-pair quantities (estimate (T, T) or (T, T, R))."""
        return dict(cov_a=(self.cov_a, self.cov_a_se, self.loo_cov_a), rg=(self.rg, self.rg_se, self.loo_rg),
                    cov_a_std=(self.cov_a_std, self.cov_a_std_se, self.loo_cov_a_std),
                    cov_p=(self.cov_p, self.cov_p_se, self.loo_cov_p), r_p=(self.r_p, self.r_p_se, self.loo_r_p),
                    cross_r=(self.cross_r, self.cross_r_se, self.loo_cross_r),
                    cross_cov=(self.cross_cov, self.cross_cov_se, self.loo_cross_cov),
                    shared=(self.shared, self.shared_se, self.loo_shared))

    def jackknife_cov(self, params=('var_a', 'cov_a', 'rg'), regression='combined'):
        """Jackknife covariance of a set of this fit's estimates, from their leave-one-block-out
        values (all over the same blocks).  params: any of var_a, h2, var_p (one per trait) and
        cov_a, rg, cov_a_std, cov_p, r_p, cross_r, cross_cov, shared (one per pair of traits);
        regression: which regression for var_a, h2, cov_a, rg, cov_a_std.  Returns (names,
        matrix) with names as in table()."""
        from .results import estimate_name
        r = REGRESSIONS.index(regression)
        T = len(self.traits)
        mats = self._matrices()
        names, cols = [], []
        for prm in params:
            if prm in ('var_a', 'h2', 'var_p'):
                for t in range(T):
                    loo = {'var_a': lambda: self.loo_cov_a[t, t, r], 'h2': lambda: self.loo_cov_a_std[t, t, r],
                           'var_p': lambda: self.loo_var_p[t]}[prm]()
                    names.append(estimate_name(prm, None if prm == 'var_p' or r == 3 else REGRESSIONS[r], (self.traits[t],)))
                    cols.append(loo)
            elif prm in mats:
                loo = mats[prm][2]
                for i in range(T):
                    for j in range(i + 1, T):
                        names.append(estimate_name(prm, None if loo.ndim == 3 or r == 3 else REGRESSIONS[r],
                                                   (self.traits[i], self.traits[j])))
                        cols.append(loo[i, j] if loo.ndim == 3 else loo[i, j, r])
            else:
                raise ValueError('unknown parameter %r' % (prm,))
        return names, jackknife_cov(np.column_stack(cols)) if cols else np.zeros((0, 0))

    def _params(self):
        R, T, tr = self.regressions, len(self.traits), self.traits
        for t in range(T):
            tt = (tr[t],)
            yield 'var_a', None, tt, self.cov_a[t, t, 3], self.cov_a_se[t, t, 3]
            for r in range(3):
                yield 'var_a', R[r], tt, self.cov_a[t, t, r], self.cov_a_se[t, t, r]
            yield 'var_p', None, tt, self.var_p[t], self.var_p_se[t]
            yield 'h2', None, tt, self.cov_a_std[t, t, 3], self.cov_a_std_se[t, t, 3]
            for r in range(3):
                yield 'h2', R[r], tt, self.cov_a_std[t, t, r], self.cov_a_std_se[t, t, r]
            yield 'pair_r', None, tt, self.cross_r[t, t], self.cross_r_se[t, t]
        for i in range(T):
            for j in range(i + 1, T):
                tt = (tr[i], tr[j])
                for prm in ('cov_a', 'rg'):
                    est, se = getattr(self, prm), getattr(self, prm + '_se')
                    yield prm, None, tt, est[i, j, 3], se[i, j, 3]
                    for r in range(3):
                        yield prm, R[r], tt, est[i, j, r], se[i, j, r]
                yield 'cov_a_std', None, tt, self.cov_a_std[i, j, 3], self.cov_a_std_se[i, j, 3]
                for prm in ('cov_p', 'r_p', 'cross_r', 'cross_cov', 'shared'):
                    yield prm, None, tt, getattr(self, prm)[i, j], getattr(self, prm + '_se')[i, j]
        if self.var_a_common is not None:
            for i in range(T):
                for j in range(T):
                    if i != j:
                        yield 'var_a_common', tr[j], (tr[i],), self.var_a_common[i, j, 3], self.var_a_common_se[i, j, 3]
        if self.relationship is not None:
            for c, lab in enumerate(self.relationship):
                yield 'mean_pi', lab, (), self.class_mean_pi[c], self.class_mean_pi_se[c]
                if np.isfinite(self.class_offset[c]):
                    yield 'offset', lab, (), self.class_offset[c], self.class_offset_se[c]

    def _pool_parts(self):
        R, tr = self.regressions, self.traits

        def namer(prm):
            def name(idx):
                i, j, r = idx
                if j < i or (prm == 'rg' and i == j):
                    return None
                return (prm if i != j else {'cov_a': 'var_a', 'cov_a_std': 'h2'}[prm],
                        None if r == 3 else R[r], (tr[i],) if i == j else (tr[i], tr[j]))
            return name
        return {prm: (getattr(self, prm), getattr(self, prm + '_se'), getattr(self, 'loo_' + prm), namer(prm))
                for prm in ('cov_a', 'cov_a_std', 'rg')}

    def _pool_count(self):
        return self.n_pairs, np.isfinite(self.cov_a[..., 3])


def _jk_last(x):
    """Jackknife SE along the last axis (blocks) of x: sqrt((B - 1) var), var over the blocks."""
    x = np.asarray(x, dtype=float)
    return np.sqrt((x.shape[-1] - 1) * x.var(axis=-1))


def _rg_arrays(g, ha, hb, lg, la, lb, least):
    """Elementwise rg = g / sqrt(ha hb) for arrays whose leave-one-block-out versions carry the
    blocks on their last axis.  An element is NaN unless ha and hb both exceed `least`.  In a
    block where la lb is not positive, or the ratio is not finite, the full-sample rg stands in.
    Returns (rg, se, loo)."""
    g, ha, hb, lg, la, lb = [np.asarray(v, float) for v in (g, ha, hb, lg, la, lb)]
    defined = np.isfinite(g) & (ha > least) & (hb > least)
    with np.errstate(invalid='ignore', divide='ignore'):
        rg = np.where(defined, g / np.sqrt(ha * hb), np.nan)
        denominator = la * lb
        denominator[~(denominator > 0)] = np.nan
        per_block = lg / np.sqrt(denominator)
    per_block = np.where(np.isfinite(per_block), per_block, np.expand_dims(rg, -1))
    per_block = np.where(np.expand_dims(defined, -1), per_block, np.nan)
    return rg, _jk_last(per_block), per_block


def genetic_correlation(cov, var_1, var_2, loo_cov, loo_1, loo_2, *, least=0.0):
    """The genetic correlation cov / sqrt(var_1 var_2) of two traits and its jackknife SE.

    Each of the three estimates has its array of delete-one-block values, all on one set of
    blocks; the correlation is recomputed for each deleted block, and a block whose two variances multiply to zero or
    less contributes the full-sample value instead.  The result is NaN unless both variances are
    above `least` (dividing by a variance whose estimate is close to zero gives a meaningless
    number, so set `least` to a few SEs when screening many pairs of traits).  Returns
    (rg, se, loo).  Reference: relreg_lib.genetic_correlation, which returns (rg, se)."""
    rg, se, loo = _rg_arrays(cov, var_1, var_2, loo_cov, loo_1, loo_2, least)
    return float(rg), float(se), loo


def ratio_jackknife(top, bottom, loo_top, loo_bottom):
    """A ratio of two estimates, top / bottom, with its jackknife SE.

    loo_top and loo_bottom are the two estimates recomputed with each block left out (the same
    blocks); the ratio is formed block by block, and a block where it is undefined contributes
    the full-sample ratio.  If top or bottom is not finite, or bottom is zero, everything is
    NaN.  Returns (ratio, se, loo).  Reference: relreg_lib.ratio_jackknife, which returns
    (ratio, se)."""
    top, bottom = float(top), float(bottom)
    size = np.size(loo_top)
    if not (math.isfinite(top) and math.isfinite(bottom)) or bottom == 0.0:
        return _NAN, _NAN, np.full(size, np.nan)
    ratio = top / bottom
    num, den = np.array(loo_top, float), np.array(loo_bottom, float)
    with np.errstate(all='ignore'):
        per_block = num / den
    per_block = np.where(np.isfinite(per_block), per_block, ratio)
    return ratio, jackknife_se(per_block), per_block


def fixed_effect_meta(estimates, ses, loos=None):
    """Combine one quantity estimated separately in G groups into one fixed-effect estimate,
    each group weighted by its inverse squared SE.

    A group enters only if its estimate is finite and its SE is finite and positive.  The SE
    `se` treats the groups as independent.  If loos is given (one leave-one-block-out array per
    group, all over the same blocks; a NaN element stands for the group's full estimate), the
    weighted combination is also formed block by block, and `se_jackknife` is its jackknife SE:
    it stays valid when groups share families, which the independence SE does not.
    Returns a dict with estimate, se, n_groups, loo (None without loos), se_jackknife and
    weights (G,), summing to one over the groups used and zero elsewhere.
    Reference: relreg_lib.fixed_effect_meta (which does not return the weights)."""
    est = np.asarray(estimates, dtype=float).reshape(-1)
    se = np.asarray(ses, dtype=float).reshape(-1)
    keep = np.isfinite(est) & np.isfinite(se) & (se > 0)
    precision = np.zeros(len(est))
    precision[keep] = se[keep] ** -2.0
    total = precision.sum()
    result = dict(estimate=_NAN, se=_NAN, n_groups=int(keep.sum()), loo=None, se_jackknife=_NAN,
                  weights=precision / total if total > 0 else precision)
    if total <= 0:
        return result
    share = result['weights'][keep]
    result['estimate'] = float(share @ est[keep])
    result['se'] = float(total ** -0.5)
    if loos is not None:
        kept = np.vstack([np.asarray(lo, dtype=float).reshape(-1) for lo, k in zip(loos, keep) if k])
        kept = np.where(np.isfinite(kept), kept, est[keep][:, None])
        result['loo'] = share @ kept
        result['se_jackknife'] = jackknife_se(result['loo'])
    return result


def expected_se(n_pairs, sd_pi, pair_r):
    """Approximate SE of `fit`'s combined estimate for one trait of unit variance, before any
    data are seen: useful for planning and for checking a fit.

    With n pairs whose sharing has SD sd_pi around its stratum mean and whose two values
    correlate r, the squared difference and the squared sum behave as independent responses
    with variances 8 (1 - r)^2 and 8 (1 + r)^2 and slopes -2 V_A and 2 V_A, so the pooled Fisher
    information about V_A is n sd_pi^2 (1 + r^2) / (1 - r^2)^2, and the SE is its inverse square
    root (NaN when the information is not positive).  Reference: ukbext_lib.expected_se."""
    r2 = float(pair_r) ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        information = np.float64(n_pairs) * np.float64(sd_pi) ** 2 * (1.0 + r2) / (1.0 - r2) ** 2
    return float(information ** -0.5) if information > 0 else _NAN


def fit_cross(pi, y1, y2, *, family=None, strata=None, relationship=None, expected=None, cluster=None,
              blocks='hash', n_blocks=None, standardize=False, min_pairs=200, traits=None, variances='own',
              least=0.0, log=None):
    """Relative regression of two or more traits: every trait's additive variance and every
    pair of traits' genetic covariance and genetic correlation.  Returns a CrossResult.

    For traits A and B, a pair's sums and differences satisfy, under the model of `fit`,

        E[(a1 + a2)(b1 + b2) | pi]  =  2 (P_AB + c_AB + C_A pi)
        E[(a1 - a2)(b1 - b2) | pi]  =  2 (P_AB - c_AB - C_A pi)
        E[(a1 b2 + a2 b1) / 2 | pi] =  c_AB + C_A pi

    (P_AB the within-person covariance, c_AB what the two members share whatever their sharing,
    C_A the genetic covariance), so the same three Haseman-Elston regressions as in `fit`, on
    the cross products, give C_A from their slopes; for A = B they are fit's regressions.  The
    computation is fit's (one engine for both): the diagonal of cov_a is fit's var_a to the last
    bit, and each covariance has the same four versions (sq_diff, sq_sum, cross_product, and the
    precision-weighted `combined`, its weight from the covariance's own two jackknife variances).

    Pairs: trait i's variance uses the pairs with trait i (as fit); a covariance uses the pairs
    with both traits.  rg[i, j, r] = cov_a[i, j, r] / sqrt(V_i V_j) for each regression r (report
    rg[..., 3], the combined one, by default), NaN unless both variances exceed `least`.  The
    variances V are, with variances='own' (default), the traits' own var_a (the diagonal; all of
    each trait's data, as a bivariate REML fit would use), or with variances='common' each
    trait's var_a refitted on the pairs with both traits (kept in var_a_common), so that
    numerator and denominator come from the same pairs.  cov_a_std divides by the phenotypic SDs
    instead (with standardize=True or traits of variance 1 it equals cov_a, and its diagonal is
    h2).  shared = cross_cov - cov_a[combined] x the pairs' mean sharing: the cross-trait
    covariance of relatives at zero sharing (for one stratum; with strata, its pair-weighted
    average).  Every estimate has a jackknife SE and leave-one-block-out values over the same
    blocks (`jackknife_cov` gives any joint covariance); blocks='hash' blocks also line up with
    any other fit on the same family labels.

    Arguments as `fit`, with y1, y2 (n_pairs, n_traits), n_traits >= 2 (a pair of traits:
    n_traits = 2).  Reference: relreg_lib.cross_regression (one pair) and
    ukbext_lib.cross_trait_table (all pairs) of the PI's round-2 package."""
    t_start = time.time()
    msgs = []
    say = _sayer(msgs, log)
    if variances not in ('own', 'common'):
        raise ValueError("variances must be 'own' or 'common', got %r" % (variances,))
    P = _prepare(pi, y1, y2, family, strata, relationship, expected, cluster, blocks, n_blocks, standardize,
                 min_pairs, traits, say)
    n, T, B, S, names = P.n, P.T, P.B, P.S, P.names
    if T < 2:
        raise ValueError('fit_cross needs at least two traits (y1, y2 of shape (n_pairs, n_traits)); use fit for one')
    pi, Y1, Y2, g, block, valid = P.pi, P.Y1, P.Y2, P.g, P.block, P.valid
    fin = np.isfinite(Y1) & np.isfinite(Y2)
    R = 4

    def full(*shape, dtype=float):
        return np.full(shape, _NAN) if dtype is float else np.zeros(shape, dtype=dtype)
    cov_a, cov_a_se = full(T, T, R), full(T, T, R)
    cov_a_cov, loo_cov_a = full(T, T, R, R), full(T, T, R, B)
    weight, sd_pi, mean_pi = full(T, T), full(T, T), full(T, T)
    m2 = {k: full(T, T) for k in ('cov_p', 'r_p', 'cross_r', 'cross_cov', 'shared')}
    m2se = {k: full(T, T) for k in m2}
    m2loo = {k: full(T, T, B) for k in m2}
    icpt, icpt_se, icpt0, icpt0_se = (full(T, T, 3, S) for _ in range(4))
    loo_ic = full(T, T, 3, S, B)
    st_n = full(T, T, S, dtype=np.int64)
    st_mean, st_sd = full(T, T, S), full(T, T, S)
    n_pairs, n_fam, n_clu, n_bu = (full(T, T, dtype=np.int64) for _ in range(4))
    used = np.zeros((n, T), dtype=bool)
    common = variances == 'common'
    if common:
        vc, vc_se, loo_vc = full(T, T, R), full(T, T, R), full(T, T, R, B)

    def tag(i, j):
        return names[i] if i == j else '%s x %s' % (names[i], names[j])

    from collections import OrderedDict
    mask_cache = OrderedDict()
    _CACHE_MAX = 16

    def _mask_entry(ok):
        key = np.packbits(ok).tobytes()
        entry = mask_cache.get(key)
        if entry is not None:
            mask_cache.move_to_end(key)
            return entry
        n_ij = int(ok.sum())
        if n_ij < max(P.min_pairs, 3):
            entry = (n_ij, None)
        else:
            p, s, blk = pi[ok], g[ok], block[ok]
            nf_v = len(np.unique(P.fam_code[ok])) if P.fam_code is not None else 0
            nc_v = len(np.unique(P.unit_code[ok]))
            sn_v = np.bincount(s, minlength=S)
            x = _center_codes(p, s, S)
            has_var = bool(np.any(x * x > 0))
            mp = float(p.mean())
            pre = _core_pre(p, x, s, blk, S, B) if has_var else None
            entry = (n_ij, (p, s, blk, nf_v, nc_v, sn_v, x, has_var, mp, pre))
        mask_cache[key] = entry
        if len(mask_cache) > _CACHE_MAX:
            mask_cache.popitem(last=False)
        return entry

    for i in range(T):
        for j in range(i, T):
            ok = valid & fin[:, i] & fin[:, j]
            n_ij, meta = _mask_entry(ok)
            n_pairs[i, j] = n_pairs[j, i] = n_ij
            if meta is None:
                say('%s: %d pairs (fewer than %d): no estimate' % (tag(i, j), n_ij, max(P.min_pairs, 3)))
                continue
            p, s, blk, nf_v, nc_v, sn_v, x, has_var, mp, pre = meta
            n_fam[i, j] = n_fam[j, i] = nf_v
            n_clu[i, j] = n_clu[j, i] = nc_v
            st_n[i, j] = st_n[j, i] = sn_v
            if not (np.isfinite(P.scale[i]) and np.isfinite(P.scale[j])):
                say('%s: no variation: no estimate' % tag(i, j))
                continue
            if not has_var:
                say('%s: sharing does not vary within any stratum on these pairs: no estimate' % tag(i, j))
                continue
            a1, a2 = Y1[ok, i], Y2[ok, i]
            if i == j:
                used[:, i] = ok
                c = _core(a1, a2, a1, a2, p, x, s, blk, S, B, _pre=pre)
            else:
                b1, b2 = Y1[ok, j], Y2[ok, j]
                c = _core(a1, a2, b1, b2, p, x, s, blk, S, B, _pre=pre)
            for (u, v) in ((i, j), (j, i)):
                cov_a[u, v], cov_a_se[u, v], cov_a_cov[u, v], loo_cov_a[u, v] = c['est'], c['se'], c['cov'], c['loo']
                weight[u, v], sd_pi[u, v], mean_pi[u, v] = c['weight'], c['sd_pi'], mp
                icpt[u, v], loo_ic[u, v], icpt_se[u, v] = c['intercept'], c['loo_intercept'], c['intercept_se']
                icpt0[u, v], icpt0_se[u, v] = c['intercept_at_zero'], c['intercept_at_zero_se']
                st_mean[u, v], st_sd[u, v] = c['stratum_mean_pi'], c['stratum_sd_pi']
                n_bu[u, v] = c['n_blocks_used']
                for k, key in (('cov_p', 'cov_p'), ('r_p', 'r_p'), ('cross_r', 'pair_r'), ('cross_cov', 'cross_mean')):
                    m2[k][u, v], m2loo[k][u, v] = c[key], c['loo_' + key]
                    m2se[k][u, v] = jackknife_se(c['loo_' + key])
                gc, lgc = c['est'][3], c['loo'][3]
                m2['shared'][u, v] = c['cross_mean'] - gc * mp
                m2loo['shared'][u, v] = c['loo_cross_mean'] - np.where(np.isfinite(lgc), lgc, gc) * mp
                m2se['shared'][u, v] = jackknife_se(m2loo['shared'][u, v])
            if common:
                if i == j:
                    vc[i, i], vc_se[i, i], loo_vc[i, i] = c['est'], c['se'], c['loo']
                else:
                    for (u, v), (q1, q2) in (((i, j), (a1, a2)), ((j, i), (b1, b2))):
                        cu = _core(q1, q2, q1, q2, p, x, s, blk, S, B, _pre=pre)
                        vc[u, v], vc_se[u, v], loo_vc[u, v] = cu['est'], cu['se'], cu['loo']

    var_p = np.array([m2['cov_p'][t, t] for t in range(T)])
    var_p_se = np.array([m2se['cov_p'][t, t] for t in range(T)])
    loo_vp = np.array([m2loo['cov_p'][t, t] for t in range(T)])
    with np.errstate(invalid='ignore', divide='ignore'):
        den = np.sqrt(var_p[:, None] * var_p[None, :])
        cov_a_std = cov_a / den[:, :, None]
        loo_std = loo_cov_a / np.sqrt(loo_vp[:, None, :] * loo_vp[None, :, :])[:, :, None, :]
        cov_a_std_se = np.sqrt((B - 1) / B * ((loo_std - loo_std.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1))
    if common:
        ha, hb, la, lb = vc, np.swapaxes(vc, 0, 1), loo_vc, np.swapaxes(loo_vc, 0, 1)
    else:
        diag, ldiag = np.array([cov_a[t, t] for t in range(T)]), np.array([loo_cov_a[t, t] for t in range(T)])
        ha, hb = np.broadcast_to(diag[:, None], cov_a.shape), np.broadcast_to(diag[None, :], cov_a.shape)
        la, lb = np.broadcast_to(ldiag[:, None], loo_cov_a.shape), np.broadcast_to(ldiag[None, :], loo_cov_a.shape)
    rg, rg_se, loo_rg = _rg_arrays(cov_a, ha, hb, loo_cov_a, la, lb, float(least))

    res = CrossResult(
        traits=names, regressions=REGRESSIONS, strata=P.s_labels, n_blocks=int(B), block_method=P.method,
        standardize=bool(standardize), scale=P.scale, variances=variances, least=float(least), n_pairs=n_pairs,
        n_families=n_fam, n_clusters=n_clu, n_blocks_used=n_bu, cov_a=cov_a, cov_a_se=cov_a_se, cov_a_cov=cov_a_cov,
        weight=weight, cov_a_std=cov_a_std, cov_a_std_se=cov_a_std_se, rg=rg, rg_se=rg_se, var_p=var_p,
        var_p_se=var_p_se, cov_p=m2['cov_p'], cov_p_se=m2se['cov_p'], r_p=m2['r_p'], r_p_se=m2se['r_p'],
        cross_r=m2['cross_r'], cross_r_se=m2se['cross_r'], cross_cov=m2['cross_cov'], cross_cov_se=m2se['cross_cov'],
        shared=m2['shared'], shared_se=m2se['shared'], mean_pi=mean_pi, sd_pi=sd_pi, intercept=icpt,
        intercept_se=icpt_se, intercept_at_zero=icpt0, intercept_at_zero_se=icpt0_se, stratum_n=st_n,
        stratum_mean_pi=st_mean, stratum_sd_pi=st_sd,
        var_a_common=vc if common else None, var_a_common_se=vc_se if common else None,
        loo_cov_a=loo_cov_a, loo_cov_a_std=loo_std, loo_rg=loo_rg, loo_var_p=loo_vp, loo_cov_p=m2loo['cov_p'],
        loo_r_p=m2loo['r_p'], loo_cross_r=m2loo['cross_r'], loo_cross_cov=m2loo['cross_cov'],
        loo_shared=m2loo['shared'], loo_intercept=loo_ic, loo_var_a_common=loo_vc if common else None,
        block=block, pairs_used=used, messages=msgs,
        diagnostics=dict(n_input_pairs=int(n), n_strata=int(S), min_pairs=P.min_pairs))
    _attach_classes(res, P)
    _say_setup(say, P, cluster, family, T)
    say('  %d traits, %d pairs of traits; rg from the %s variances' % (T, T * (T - 1) // 2, variances))
    res.timing = dict(total=time.time() - t_start)
    return res


# ---------------------------------------------------------------------------------------------
# gxe: V_A along measured properties of the pair (gene-environment interaction)
# ---------------------------------------------------------------------------------------------

_RESPONSES = ('sq_diff', 'sq_sum', 'cross_product')


@dataclass
class GxEResult(Result):
    """The result of `gxe`.  T traits, K moderators, R = 4 regressions (sq_diff, sq_sum,
    cross_product, combined), P = 2K + 1 terms, B blocks.

    table() estimates (trait suffix unless one unnamed trait was fitted):
        var_a, var_a[<regression>]             V_A at the moderators' means
        trend[<moderator>], trend[<moderator>:<regression>]   change of V_A per unit of the moderator
        coef[<response>:<term>]               every coefficient of the three regressions, in the
                                              response's own units (terms: the moderators,
                                              'sharing', 'sharing x <moderator>')
    """
    traits: list
    regressions: tuple
    moderators: list
    terms: list
    strata: list
    n_blocks: int
    block_method: str
    standardize: bool
    scale: np.ndarray                   # (T,)
    n_pairs: np.ndarray                 # (T,)
    moderator_mean: np.ndarray          # (T, K) the centering values
    var_a: np.ndarray                   # (T, R)
    var_a_se: np.ndarray
    trend: np.ndarray                   # (T, K, R)
    trend_se: np.ndarray
    weight: np.ndarray                  # (T, K + 1) weight of sq_diff in each combined coefficient
    coef: np.ndarray                    # (T, 3, P) responses sq_diff, sq_sum, cross_product
    coef_se: np.ndarray
    loo_var_a: np.ndarray = field(default=None, repr=False)     # (T, R, B)
    loo_trend: np.ndarray = field(default=None, repr=False)     # (T, K, R, B)
    loo_coef: np.ndarray = field(default=None, repr=False)      # (T, 3, P, B)
    block: np.ndarray = field(default=None, repr=False)
    pairs_used: np.ndarray = field(default=None, repr=False)    # (n, T)
    _unnamed: bool = field(default=False, repr=False)

    _dict_exclude = ('loo_var_a', 'loo_trend', 'loo_coef', 'block', 'pairs_used', '_unnamed')

    def _tags(self, t):
        return () if self._unnamed else (self.traits[t],)

    def _params(self):
        R = self.regressions
        for t in range(len(self.traits)):
            tt = self._tags(t)
            yield 'var_a', None, tt, self.var_a[t, 3], self.var_a_se[t, 3]
            for r in range(3):
                yield 'var_a', R[r], tt, self.var_a[t, r], self.var_a_se[t, r]
            for k, m in enumerate(self.moderators):
                yield 'trend', m, tt, self.trend[t, k, 3], self.trend_se[t, k, 3]
                for r in range(3):
                    yield 'trend', '%s:%s' % (m, R[r]), tt, self.trend[t, k, r], self.trend_se[t, k, r]
            for q, resp in enumerate(_RESPONSES):
                for p, term in enumerate(self.terms):
                    yield 'coef', '%s:%s' % (resp, term), tt, self.coef[t, q, p], self.coef_se[t, q, p]

    def _pool_parts(self):
        R, mods = self.regressions, self.moderators

        def name_va(idx):
            t, r = idx
            return 'var_a', None if r == 3 else R[r], self._tags(t)

        def name_tr(idx):
            t, k, r = idx
            return 'trend', mods[k] if r == 3 else '%s:%s' % (mods[k], R[r]), self._tags(t)
        return dict(var_a=(self.var_a, self.var_a_se, self.loo_var_a, name_va),
                    trend=(self.trend, self.trend_se, self.loo_trend, name_tr))

    def _pool_count(self):
        return self.n_pairs, np.isfinite(self.var_a[:, 3])


def _block_xtx(X, blk, B):
    """Per block X'X (B, P, P)."""
    P = X.shape[1]
    XtX = np.empty((B, P, P))
    for a in range(P):
        Xa = X[:, a]
        for b in range(a, P):
            XtX[:, a, b] = XtX[:, b, a] = np.bincount(blk, weights=Xa * X[:, b], minlength=B)
    return XtX


def _block_xtz(X, z, blk, B):
    """Per block X'z (B, P)."""
    return np.column_stack([np.bincount(blk, weights=X[:, a] * z, minlength=B) for a in range(X.shape[1])])


def _block_gram(X, z, blk, B):
    """Per block X'X (B, P, P) and X'z (B, P)."""
    return _block_xtx(X, blk, B), _block_xtz(X, z, blk, B)


def gxe(pi, y1, y2, moderators, *, family=None, strata=None, relationship=None, cluster=None,
        blocks='hash', n_blocks=None, standardize=False, min_pairs=500, traits=None, log=None):
    """Gene-environment interaction in relative regression: V_A may change along measured
    properties of each pair, the moderators (for example mean age and age gap of the two).
    Returns a GxEResult.

    The estimate is a gene-environment interaction, not an environmental effect: what it
    measures is how the slope of resemblance on sharing, and so V_A, changes with a pair-level
    variable.  A moderator that only moves the pairs' resemblance or the trait's variance up or
    down, whatever their sharing, is an environmental shift; it is taken up by the moderator's
    own terms (below) and leaves the trend at zero.

    Let m_1 ... m_K be the moderators, each centered at its mean over the pairs used, and pi the
    sharing centered within stratum.  Each of fit's three responses z (squared difference,
    squared sum, cross product) is regressed, with every column demeaned within stratum (one
    intercept per stratum), on

        m_1 ... m_K,   pi,   pi m_1 ... pi m_K.

    The coefficient of pi, converted to V_A units (multiplied by -1/2, +1/2 and 1 for the three
    responses), is V_A at the average moderator values; the coefficient of pi m_k, converted the
    same way, is the trend, the change in V_A per unit of m_k.  The terms in m_k alone absorb
    any change of the trait's variance or of the pairs' resemblance with the moderator.  As in
    `fit`, the squared-difference and squared-sum estimates are combined into the combined
    estimate with weights from their jackknife variances, separately for V_A and for each
    trend; the cross-product estimate is also kept (it equals the plain average of the other
    two).  A trend in V_A is a trend in heritability only if the trait's total variance does not
    change along the moderator; if it might, rescale the trait within moderator bands first, or
    report both versions.

    moderators: {name: (n_pairs,) values} or a DataFrame, in the units in which the trend should
    be expressed (age in decades gives a trend per decade).  Pairs with any moderator missing are
    dropped.  The jackknife recomputes the coefficients with each block's contribution removed
    from the normal equations (stratum means and moderator centering stay at their full-sample
    values).  Other arguments are as in `fit`; with several traits in y1, y2 each trait is fitted
    on its own.  Reference: ukbext_lib.moderated_regression of the PI's round-2 package."""
    t_start = time.time()
    msgs = []
    say = _sayer(msgs, log)
    pi = np.asarray(pi, dtype=float)
    n = len(pi)
    if hasattr(moderators, 'columns'):
        moderators = {str(c): moderators[c].to_numpy() for c in moderators.columns}
    if not isinstance(moderators, dict) or not moderators:
        raise ValueError('moderators must be a non-empty {name: values per pair} dict')
    mods = [str(k) for k in moderators]
    M = np.column_stack([np.asarray(v, dtype=float).reshape(-1) for v in moderators.values()])
    if M.shape[0] != n:
        raise ValueError('each moderator must have one value per pair (%d), got %d' % (n, M.shape[0]))
    P_ = _prepare(pi, y1, y2, family, strata, relationship, None, cluster, blocks, n_blocks, standardize,
                  min_pairs, traits, say)
    T, B, S, names = P_.T, P_.B, P_.S, P_.names
    Y1, Y2, g, block = P_.Y1, P_.Y2, P_.g, P_.block
    base = P_.valid & np.isfinite(M).all(axis=1)
    K = len(mods)
    NP = 2 * K + 1
    terms = mods + ['sharing'] + ['sharing x %s' % m for m in mods]
    R = 4
    var_a, var_a_se = np.full((T, R), _NAN), np.full((T, R), _NAN)
    trend, trend_se = np.full((T, K, R), _NAN), np.full((T, K, R), _NAN)
    loo_va, loo_tr = np.full((T, R, B), _NAN), np.full((T, K, R, B), _NAN)
    weight = np.full((T, K + 1), _NAN)
    coef, coef_se, loo_coef = np.full((T, 3, NP), _NAN), np.full((T, 3, NP), _NAN), np.full((T, 3, NP, B), _NAN)
    n_pairs = np.zeros(T, dtype=np.int64)
    mmean = np.full((T, K), _NAN)
    used = np.zeros((n, T), dtype=bool)
    for t in range(T):
        ok = base & np.isfinite(Y1[:, t]) & np.isfinite(Y2[:, t])
        n_pairs[t] = int(ok.sum())
        if n_pairs[t] < max(P_.min_pairs, NP + 2) or not np.isfinite(P_.scale[t]):
            say('%s: %d pairs (fewer than %d) or no variation: no estimate' % (names[t], n_pairs[t], max(P_.min_pairs, NP + 2)))
            continue
        a, b, p, s, blk, m = Y1[ok, t], Y2[ok, t], pi[ok], g[ok], block[ok], M[ok]
        mmean[t] = m.mean(0)
        mc = m - mmean[t]
        pc = _center_codes(p, s, S)
        X = np.empty((len(p), NP))
        X[:, :K], X[:, K], X[:, K + 1:] = mc, pc, mc * pc[:, None]       # moderators, sharing, interactions
        for j in range(NP):
            X[:, j] = _center_codes(X[:, j], s, S)
        used[:, t] = ok
        G_b = _block_xtx(X, blk, B)
        G = G_b.sum(0)
        if np.linalg.matrix_rank(G) < NP:
            say('%s: the moderators are collinear with each other or with sharing: no estimate' % names[t])
            continue
        for q, z in enumerate(((a - b) ** 2, (a + b) ** 2, a * b)):
            Xtz_b = _block_xtz(X, _center_codes(z, s, S), blk, B)
            h = Xtz_b.sum(0)
            coef[t, q] = np.linalg.solve(G, h)
            loo_coef[t, q] = np.array([np.linalg.solve(G - G_b[k], h - Xtz_b[k]) for k in range(B)]).T
            coef_se[t, q] = _jk_cols(loo_coef[t, q].T)
        # rows: V_A, then one trend per moderator; converted to V_A units per response
        to_va = np.array([-0.5, 0.5, 1.0])[:, None]
        per = coef[t, :, K:] * to_va                                  # (3, K + 1)
        per_loo = loo_coef[t, :, K:, :] * to_va[..., None]            # (3, K + 1, B)
        v_diff, v_sum = _jk_last(per_loo[0]) ** 2, _jk_last(per_loo[1]) ** 2
        tot = v_diff + v_sum
        w = np.divide(v_sum, tot, out=np.full(K + 1, 0.5), where=tot > 0)
        weight[t] = w
        comb = w * per[0] + (1 - w) * per[1]
        comb_loo = w[:, None] * per_loo[0] + (1 - w[:, None]) * per_loo[1]
        est = np.concatenate([per, comb[None]])                       # (4, K + 1)
        L = np.concatenate([per_loo, comb_loo[None]])                 # (4, K + 1, B)
        se = _jk_last(L)
        var_a[t], loo_va[t], var_a_se[t] = est[:, 0], L[:, 0], se[:, 0]
        trend[t], loo_tr[t], trend_se[t] = est[:, 1:].T, L[:, 1:].transpose(1, 0, 2), se[:, 1:].T
    res = GxEResult(
        traits=names, regressions=REGRESSIONS, moderators=mods, terms=terms, strata=P_.s_labels, n_blocks=int(B),
        block_method=P_.method, standardize=bool(standardize), scale=P_.scale, n_pairs=n_pairs, moderator_mean=mmean,
        var_a=var_a, var_a_se=var_a_se, trend=trend, trend_se=trend_se, weight=weight, coef=coef, coef_se=coef_se,
        loo_var_a=loo_va, loo_trend=loo_tr, loo_coef=loo_coef, block=block, pairs_used=used,
        _unnamed=P_.unnamed, messages=msgs, diagnostics=dict(n_input_pairs=int(n), n_strata=int(S), min_pairs=P_.min_pairs))
    say('gene-environment interaction: %d traits, moderators %s; jackknife over %d blocks (%s)'
        % (T, ', '.join(mods), B, P_.method))
    for e in res.table():
        if e.param in ('var_a', 'trend') and (e.label is None or ':' not in e.label):
            say('  %-40s %12.6g  (se %.4g)' % (e.name, e.estimate, e.se))
    res.timing = dict(total=time.time() - t_start)
    return res


# ---------------------------------------------------------------------------------------------
# several relationship types (reltypes): per-reltype fits pooled by inverse variance
# ---------------------------------------------------------------------------------------------

@dataclass
class PooledResult(Result):
    """The result of `pool`, `fit_by_reltype` and `fit_cross_by_reltype`.

    Sets: each reltype (its own fit), each group of reltypes (with groups=), and 'all' (every
    reltype), in that order.  For every pooled quantity (`params`: var_a and h2 from `fit`; cov_a,
    cov_a_std and rg from `fit_cross`; var_a and trend from `gxe`), each set's estimate is
    the inverse-variance combination of its reltypes' estimates, element by element (each with its
    own SE; a reltype without a finite estimate and positive SE is left out of that element), and
    its leave-one-block-out values the same combination of the reltypes' values, so that its SE
    (and any difference between sets) keeps the covariance between reltypes that share families.
    `difference` is every set MINUS the reference set (labels "<set> minus <reference>").

    Arrays are dicts keyed by param, each (n_sets, *element shape) (loo: (..., B)); the element
    shape is the per-reltype result's ((T, R) for fit's var_a, (T, T, R) for fit_cross's cov_a,
    ...).  `frame(param)` lays one quantity out as a table; table() names its rows
    <param>[<set>(:<regression>)](traits) and difference_<param>[<set> minus <reference>...].
    """
    reltypes: list
    sets: list
    set_reltypes: dict
    reference: str
    params: list
    traits: list
    n_blocks: int
    estimate: dict
    se: dict                            # jackknife SE
    se_meta: dict                       # sqrt(1 / sum of weights): reltypes taken as independent
    n_reltypes: dict                    # reltypes used per element
    weights: dict                       # (n_sets, n_reltypes, *E) normalized weights (0: not used)
    difference: dict                    # set minus reference
    difference_se: dict
    n_pairs: np.ndarray                 # (n_sets, ...) pairs in the reltypes used (as the fits count them)
    fits: dict = field(default=None, repr=False)            # {reltype: result}
    loo: dict = field(default=None, repr=False)
    loo_difference: dict = field(default=None, repr=False)
    _namers: dict = field(default=None, repr=False)

    _dict_exclude = ('fits', 'loo', 'loo_difference', '_namers', 'weights')

    def set_index(self, name):
        if name not in self.sets:
            raise KeyError('no set %r; sets: %s' % (name, self.sets))
        return self.sets.index(name)

    def _rows(self):
        """(param, label, traits, set, estimate, se, se_meta, n_reltypes, difference, difference_se)."""
        for k, sname in enumerate(self.sets):
            for prm in self.params:
                namer = self._namers[prm]
                est = self.estimate[prm][k]
                for idx in np.ndindex(est.shape):
                    nm = namer(idx)
                    if nm is None:
                        continue
                    p, lab, tt = nm
                    yield (p, lab, tt, sname, est[idx], self.se[prm][k][idx], self.se_meta[prm][k][idx],
                           self.n_reltypes[prm][k][idx],
                           self.difference[prm][k][idx] if self.reference is not None else _NAN,
                           self.difference_se[prm][k][idx] if self.reference is not None else _NAN)

    def _params(self):
        diffs = []
        for p, lab, tt, sname, e, s, _, _, d, ds in self._rows():
            yield p, sname if lab is None else '%s:%s' % (sname, lab), tt, e, s
            if self.reference is not None and sname != self.reference:
                tag = '%s minus %s' % (sname, self.reference)
                diffs.append(('difference_' + p, tag if lab is None else '%s:%s' % (tag, lab), tt, d, ds))
        yield from diffs

    def frame(self, param=None):
        """A DataFrame of the pooled estimates (one row per set and element): param, label,
        traits, set, estimate, se, se_meta, n_reltypes, difference (set minus reference),
        difference_se, z_difference.  param: keep only rows of that name (e.g. 'var_a', 'rg')."""
        import pandas as pd
        rows = [r for r in self._rows() if param is None or r[0] == param]
        df = pd.DataFrame(rows, columns=['param', 'label', 'traits', 'set', 'estimate', 'se', 'se_meta', 'n_reltypes',
                                         'difference', 'difference_se'])
        df['traits'] = [','.join(t) for t in df['traits']]
        with np.errstate(invalid='ignore', divide='ignore'):
            df['z_difference'] = np.where(df.difference_se > 0, df.difference / df.difference_se, np.nan)
        return df


def _pool_stack(parts):
    """Inverse-variance combination over the first axis: parts (est (K, *E), se, loo (K, *E, B)).
    Returns (estimate, jackknife se, meta se, loo, n used, normalized weights (K, *E))."""
    est, se, loo = parts
    use = (se > 0) & np.isfinite(se) & np.isfinite(est)
    with np.errstate(invalid='ignore', divide='ignore'):
        w = np.where(use, 1 / np.where(use, se, 1.0) ** 2, 0.0)
        W = w.sum(axis=0)
        wn = w / np.where(W > 0, W, 1.0)
        value = (wn * np.where(use, est, 0.0)).sum(axis=0)
        filled = np.where(np.isfinite(loo), loo, est[..., None])
        lv = (wn[..., None] * np.where(use[..., None], filled, 0.0)).sum(axis=0)
        none = W == 0
        value = np.where(none, np.nan, value)
        lv = np.where(none[..., None], np.nan, lv)
        B = lv.shape[-1]
        jse = np.sqrt((B - 1) / B * ((lv - lv.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1))
        mse = np.where(none, np.nan, np.sqrt(1 / np.where(none, 1.0, W)))
    return value, jse, mse, lv, use.sum(axis=0), wn


def pool(fits, *, groups=None, reference=None, all_label='all'):
    """Combine fits of several relationship types (reltypes) by inverse variance.

    fits: {reltype: result} with results of one type (`fit`, `fit_cross` or `gxe`), fitted
    on the same jackknife blocks (blocks='hash' on the same family labels, or one integer block
    array cut by reltype) and with the same traits.  groups: {reltype: group} (e.g. the degree of
    each reltype); each group is pooled over its reltypes, and `all_label` over every reltype.
    reference: the set the differences are taken against (a reltype or a group; default the first
    group, or the first reltype without groups); every difference is set MINUS reference.  Returns
    a PooledResult (see there).  Reference: relreg_lib.pooled_regression and
    pooled_cross_regression (pooling), ukbext_lib.by_degree (groups and differences, which there
    are reference minus set) and moderated_by_kind (moderated fits) of the PI's round-2 package."""
    reltypes = list(fits)
    if not reltypes:
        raise ValueError('pool needs at least one fit')
    first = fits[reltypes[0]]
    fit_type = type(first)
    if not hasattr(first, '_pool_parts'):
        raise TypeError('cannot pool %s results' % fit_type.__name__)
    msgs = []
    for k in reltypes:
        f = fits[k]
        if type(f) is not fit_type:
            raise TypeError('all fits must be of one type: %r is %s, %r is %s'
                            % (reltypes[0], fit_type.__name__, k, type(f).__name__))
        if f.n_blocks != first.n_blocks:
            raise ValueError('fits are on different numbers of blocks (%d for %r, %d for %r)'
                             % (first.n_blocks, reltypes[0], f.n_blocks, k))
        if list(f.traits) != list(first.traits):
            raise ValueError('fits have different traits: %s for %r, %s for %r' % (first.traits, reltypes[0], f.traits, k))
        if getattr(f, 'block_method', 'hash') == 'contiguous':
            msgs.append('%r was fitted on contiguous blocks, which line up across reltypes only if they were cut '
                        'from one list: prefer blocks="hash"' % (k,))
    set_reltypes = {str(k): [k] for k in reltypes}
    group_names = []
    if groups is not None:
        missing = [k for k in reltypes if k not in groups]
        if missing:
            raise ValueError('groups has no group for reltypes %s' % missing)
        for k in reltypes:
            gname = str(groups[k])
            if gname not in group_names:
                group_names.append(gname)
        for gname in group_names:
            members = [k for k in reltypes if str(groups[k]) == gname]
            if gname in set_reltypes and members != [k for k in reltypes if str(k) == gname]:
                raise ValueError('group %r has the name of a reltype but other members too' % gname)
            set_reltypes[gname] = members
    if all_label in set_reltypes and set_reltypes[all_label] != reltypes:
        raise ValueError('a reltype or group is named %r: pass another all_label' % all_label)
    set_reltypes[all_label] = reltypes
    sets = list(set_reltypes)
    if reference is None:
        reference = group_names[0] if group_names else str(reltypes[0])
    reference = str(reference)
    if reference not in set_reltypes:
        raise ValueError('reference %r is not a reltype or a group; sets: %s' % (reference, sets))
    parts = {k: fits[k]._pool_parts() for k in reltypes}
    params = list(parts[reltypes[0]])
    pos = {k: i for i, k in enumerate(reltypes)}
    est, se, mse, loo, nk, wts, namers = {}, {}, {}, {}, {}, {}, {}
    for prm in params:
        namers[prm] = parts[reltypes[0]][prm][3]
        E = np.stack([parts[k][prm][0] for k in reltypes])
        S_ = np.stack([parts[k][prm][1] for k in reltypes])
        L = np.stack([parts[k][prm][2] for k in reltypes])
        out = [_pool_stack((E[[pos[k] for k in set_reltypes[s]]], S_[[pos[k] for k in set_reltypes[s]]],
                            L[[pos[k] for k in set_reltypes[s]]])) for s in sets]
        est[prm], se[prm], mse[prm], loo[prm], nk[prm] = (np.stack([o[q] for o in out]) for q in range(5))
        w_all = np.zeros((len(sets),) + E.shape)
        for i, s in enumerate(sets):
            w_all[i, [pos[k] for k in set_reltypes[s]]] = out[i][5]
        wts[prm] = w_all
    diff, dse, dloo = {}, {}, {}
    r = sets.index(reference)
    for prm in params:
        filled = np.where(np.isfinite(loo[prm]), loo[prm], est[prm][..., None])
        dl = filled - filled[r][None]
        B = dl.shape[-1]
        with np.errstate(invalid='ignore'):
            diff[prm] = est[prm] - est[prm][r][None]
            dse[prm] = np.sqrt((B - 1) / B * ((dl - dl.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1))
        dloo[prm] = dl
    counts = np.stack([fits[k]._pool_count()[0] for k in reltypes])
    finite = np.stack([fits[k]._pool_count()[1] for k in reltypes])
    n_pairs = np.stack([np.where(finite[[pos[k] for k in set_reltypes[s]]], counts[[pos[k] for k in set_reltypes[s]]], 0).sum(0)
                        for s in sets])
    return PooledResult(reltypes=[str(k) for k in reltypes], sets=sets, set_reltypes={s: [str(k) for k in v] for s, v in set_reltypes.items()},
                        reference=reference, params=params, traits=list(first.traits), n_blocks=int(first.n_blocks),
                        estimate=est, se=se, se_meta=mse, n_reltypes=nk, weights=wts, difference=diff, difference_se=dse,
                        n_pairs=n_pairs, fits=dict(fits), loo=loo, loo_difference=dloo, _namers=namers, messages=msgs)


def _by_reltype(fitter, pi, y1, y2, reltype, groups, reference, family, strata, cluster, blocks, n_blocks, standardize,
                traits, options):
    """Fit each reltype with `fitter` on one set of blocks (assigned on the whole list) and
    pool; standardize=True scales each trait once on all pairs (centered within reltype and
    stratum), so that every reltype is in the same units."""
    pi = np.asarray(pi, dtype=float)
    n = len(pi)
    Y1, Y2, one_d = _as_traits(y1, y2, n)
    reltype = _labels_arg(reltype, n, 'reltype')
    code, uniq = _factorize(reltype)
    family = _labels_arg(family, n, 'family')
    cluster = _labels_arg(cluster, n, 'cluster')
    strata = _labels_arg(strata, n, 'strata')
    units = cluster if cluster is not None else family
    if units is None:
        units = np.arange(n)
    block, B, _ = _resolve_blocks(blocks, n_blocks, units, n)
    scale = np.ones(Y1.shape[1])
    if standardize:
        valid, g, S, _, _, _ = _groups(pi, strata, np.where(code >= 0, reltype, None))
        Y1, Y2, scale = _standardize(Y1, Y2, valid, g, S)
    if isinstance(groups, dict) or groups is None:
        gmap = groups
    else:
        garr = _labels_arg(groups, n, 'groups')
        gmap = {}
        for c, k in enumerate(uniq):
            vals = set(str(v) for v in garr[code == c])
            if len(vals) != 1:
                raise ValueError('groups must be constant within a reltype; reltype %r has %s' % (k, sorted(vals)))
            gmap[k] = vals.pop()
    fits, msgs = {}, []
    for c, k in enumerate(uniq):
        m = code == c
        try:
            f = fitter(pi[m], Y1[m, 0] if one_d else Y1[m], Y2[m, 0] if one_d else Y2[m],
                       family=None if family is None else family[m], strata=None if strata is None else strata[m],
                       cluster=None if cluster is None else cluster[m], blocks=block[m], n_blocks=B, traits=traits,
                       **options)
        except ValueError as e:
            msgs.append('%s: not fitted (%s)' % (k, e))
            continue
        if standardize:
            f.standardize, f.scale = True, scale
        fits[k] = f
        msgs += ['[%s] %s' % (k, line) for line in f.messages]
    if not fits:
        raise ValueError('no reltype could be fitted: %s' % '; '.join(msgs))
    if gmap is not None:
        gmap = {k: gmap[k] for k in fits}
    res = pool(fits, groups=gmap, reference=reference)
    res.messages = msgs + res.messages
    return res


def fit_by_reltype(pi, y1, y2, reltype, *, groups=None, reference=None, family=None, strata=None, cluster=None,
                   blocks='hash', n_blocks=None, standardize=False, traits=None, **options):
    """V_A estimated from several relationship types (reltypes) at once.  Each reltype gets its own
    `fit` (with its own intercepts, so each reltype's sharing is centered on that reltype's mean);
    the per-reltype estimates are then pooled by inverse variance into each group of reltypes and
    into all reltypes, and every set is compared with a reference set.  Returns a PooledResult
    whose fits are RelRegResults and whose pooled params are var_a and h2.

    Why per reltype rather than one regression with a reltype-specific intercept: such a regression
    gives every pair the same weight, although a pair of distant relatives (lower resemblance,
    narrower spread of sharing) carries much less information about V_A than a sibling pair.
    Pooling the per-reltype estimates by their own precision avoids that.

    reltype: (n_pairs,) the reltype of each pair (e.g. degree combined with a band of age gap);
    pairs with no reltype are dropped.  groups: (n_pairs,) labels, constant within a reltype (e.g.
    the degree), or a {reltype: group} dict.  reference: a reltype or a group (default: the first
    group, or the first reltype without groups); differences are each set MINUS the reference.
    Jackknife blocks are assigned once over all pairs, so pairs of different reltypes from one
    family are always removed together and the SEs of pooled estimates and differences include the
    covariance between reltypes.  Remaining options (relationship, min_pairs, log, ...) are passed
    to `fit`.  Reference: relreg_lib.pooled_regression and ukbext_lib.by_degree of the PI's round-2
    package (by_degree reports the reference minus each degree, the negative of ours)."""
    return _by_reltype(fit, pi, y1, y2, reltype, groups, reference, family, strata, cluster, blocks, n_blocks,
                       standardize, traits, options)


def fit_cross_by_reltype(pi, y1, y2, reltype, *, groups=None, reference=None, family=None, strata=None,
                         cluster=None, blocks='hash', n_blocks=None, standardize=False, traits=None, **options):
    """`fit_cross` within each relationship type (reltype), pooled by inverse variance as in
    `fit_by_reltype` (pooled params cov_a, cov_a_std and rg, each element by its own SE).  Returns
    a PooledResult whose fits are CrossResults.  Reference: relreg_lib.pooled_cross_regression of
    the PI's round-2 package."""
    return _by_reltype(fit_cross, pi, y1, y2, reltype, groups, reference, family, strata, cluster, blocks, n_blocks,
                       standardize, traits, options)


# ---------------------------------------------------------------------------------------------
# estimates over many traits or pairs of traits; pair-list utilities
# ---------------------------------------------------------------------------------------------

def connected_families(id_1, id_2):
    """Group a list of relative pairs into clusters of connected people, for use as `family`.

    Two pairs belong to the same cluster when they have a person in common, or are joined
    through a sequence of pairs that do.  With siblings only, a cluster is a sibship; once
    cousins, aunts and half-siblings are added, one person can appear in many pairs of
    different reltypes, and the pairs stop being independent units.  Passing these cluster labels
    as `family` keeps every cluster inside one jackknife block.  Compute them once on the full
    list of pairs (all reltypes together) and reuse them in every analysis, so that blocks agree.

    id_1, id_2: (n_pairs,) the two people of each pair (any hashable labels, none missing).
    Returns int64 (n_pairs,): each cluster is labeled by the smallest first-appearance index
    (over id_1 followed by id_2) of its members.  Reference: ukbext_lib.connected_families."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    id_1, id_2 = np.asarray(id_1, dtype=object), np.asarray(id_2, dtype=object)
    if id_1.shape != id_2.shape or id_1.ndim != 1:
        raise ValueError('id_1 and id_2 must be 1-D and of the same length')
    codes, people = _factorize(np.concatenate([id_1, id_2]))
    if (codes < 0).any():
        raise ValueError('every pair needs both ids (missing ids found)')
    n, m = len(id_1), len(people)
    a, b = codes[:n], codes[n:]
    graph = coo_matrix((np.ones(n), (a, b)), shape=(m, m))
    n_sets, comp = connected_components(graph, directed=False)
    first = np.full(n_sets, m, dtype=np.int64)
    np.minimum.at(first, comp, np.arange(m, dtype=np.int64))
    return first[comp[a]]


def regression_over_estimates(values, X, loos, terms=None):
    """Regress a set of estimates on known explanatory columns, with SEs from the jackknife.

    Typical use: one estimated genetic covariance per pair of traits regressed on a known
    property of each pair of traits (its population covariance, a cross-mate correlation, ...).
    The estimates are computed from the same people, so their sampling errors are correlated
    and ordinary regression SEs do not apply.  Instead, each estimate comes with the values it
    takes when each block is deleted (one common set of blocks; NaN stands for the full value),
    and the regression is solved once on the full estimates and once on each block's
    leave-one-out values; the spread of the latter gives the SEs.  X is treated as fixed.

    values: (k,) estimates; X: (k,) or (k, P) columns, no intercept added (include a column of
    ones to get one); loos: k arrays of length B; terms: names of the columns (default x0, x1,
    ...).  Rows with a non-finite value or X are dropped; with no more rows than columns, all
    coefficients are NaN.  Returns Statistics with coef[<term>]; extra: loo (P, B), n_rows.
    Reference: ukbext_lib.across_rows_regression (its share_of and gap_on_mates are this with
    one or two columns)."""
    y = np.asarray(values, dtype=float).reshape(-1)
    design = np.asarray(X, dtype=float)
    design = design.reshape(len(y), -1)
    names = ['x%d' % i for i in range(design.shape[1])] if terms is None else [str(t) for t in terms]
    if len(names) != design.shape[1]:
        raise ValueError('terms must name the %d columns of X' % design.shape[1])
    rows = np.flatnonzero(np.isfinite(y) & np.isfinite(design).all(axis=1))
    if len(rows) <= design.shape[1]:
        return _stats('regression_over_estimates', [('coef', t, _NAN, _NAN) for t in names], 0,
                      dict(n_rows=len(rows)))
    responses = np.empty((len(rows), 1 + len(np.asarray(loos[rows[0]]).reshape(-1))))
    responses[:, 0] = y[rows]
    for out_row, r in enumerate(rows):
        lo = np.asarray(loos[r], dtype=float).reshape(-1)
        responses[out_row, 1:] = np.where(np.isfinite(lo), lo, y[r])
    solution = np.linalg.lstsq(design[rows], responses, rcond=None)[0]       # (P, 1 + B)
    beta, loo = solution[:, 0], solution[:, 1:]
    return _stats('regression_over_estimates',
                  [('coef', t, b_, s_) for t, b_, s_ in zip(names, beta, _jk_last(loo))], 0,
                  dict(loo=loo, n_rows=len(rows)))


def block_composite(result, members, *, regression='combined'):
    """How much of the additive variance of a sum of traits comes from their genetic covariances.

    For traits t_1 ... t_k, V_A(t_1 + ... + t_k) = sum_i V_A(t_i) + 2 sum_{i<j} C_A(t_i, t_j).
    The second term measures shared genetic effects (pleiotropy) within the set; divided by the
    number of pairs of traits it is the set's average genetic covariance, which pools many
    covariances and so has a much smaller SE than any single one.

    result: a `fit_cross` result containing the traits.  members: trait names; a member given
    as (name, -1) enters with its sign reversed (to align traits that move in opposite
    directions).  Each variance is the trait's own (the diagonal of cov_a); a trait or a pair of
    traits without an estimate is skipped.  regression: which of fit's regressions to use.
    Returns Statistics: sum_var_a, twice_sum_cov_a, mean_cov_a, var_a_of_sum and
    share_from_covariance (= twice_sum_cov_a / var_a_of_sum, jackknifed as a ratio); extra
    holds k, n_pairs_of_traits, traits and the leave-one-block-out array of each.  Units are
    those of the traits (for traits of unit variance, sum_var_a is a sum of heritabilities).
    Reference: ukbext_lib.block_composite."""
    r = REGRESSIONS.index(regression)
    names, signs = [], []
    for member in members:
        name, sgn = (member, 1.0) if isinstance(member, str) else (str(member[0]), float(member[1]))
        if name in result.traits and name not in names:
            names.append(name)
            signs.append(sgn)
    idx = np.array([result.traits.index(nm) for nm in names], dtype=np.int64)
    flip = np.outer(signs, signs)
    est = result.cov_a[np.ix_(idx, idx)][..., r] * flip                     # (k, k)
    loo = result.loo_cov_a[np.ix_(idx, idx)][..., r, :] * flip[..., None]   # (k, k, B)
    loo = np.where(np.isfinite(loo), loo, est[..., None])
    B = loo.shape[-1]
    diag = np.arange(len(idx))
    upper = np.triu_indices(len(idx), 1)
    var_est, var_loo = est[diag, diag], loo[diag, diag]
    cov_est, cov_loo = est[upper], loo[upper]
    var_ok, cov_ok = np.isfinite(var_est), np.isfinite(cov_est)
    sum_var, sum_var_loo = var_est[var_ok].sum(), var_loo[var_ok].sum(axis=0)
    two_cov, two_cov_loo = 2.0 * cov_est[cov_ok].sum(), 2.0 * cov_loo[cov_ok].sum(axis=0)
    of_sum, of_sum_loo = sum_var + two_cov, sum_var_loo + two_cov_loo
    if cov_ok.any():
        mean_cov, mean_cov_loo = cov_est[cov_ok].mean(), cov_loo[cov_ok].mean(axis=0)
    else:
        mean_cov, mean_cov_loo = _NAN, np.full(B, np.nan)
    share, share_se, share_loo = ratio_jackknife(two_cov, of_sum, two_cov_loo, of_sum_loo)
    rows = [('sum_var_a', None, sum_var, jackknife_se(sum_var_loo)),
            ('twice_sum_cov_a', None, two_cov, jackknife_se(two_cov_loo)),
            ('mean_cov_a', None, mean_cov, jackknife_se(mean_cov_loo)),
            ('var_a_of_sum', None, of_sum, jackknife_se(of_sum_loo)),
            ('share_from_covariance', None, share, share_se)]
    extra = dict(k=int(var_ok.sum()), n_pairs_of_traits=int(cov_ok.sum()), traits=names,
                 loo_sum_var_a=sum_var_loo, loo_twice_sum_cov_a=two_cov_loo, loo_mean_cov_a=mean_cov_loo,
                 loo_var_a_of_sum=of_sum_loo, loo_share_from_covariance=share_loo)
    return _stats('block_composite', rows, 0, extra)


def slope_within_and_between(pi, outcome, stratum, family, *, n_blocks=100):
    """Within- and between-stratum parts of the regression of a pair-level outcome on
    sharing.

    With S_xx and S_xy the centered sums of squares and products of sharing and the outcome over
    all pairs, and W_xx, W_xy the same after centering within each stratum,

        slope = S_xy / S_xx = W_xy / S_xx + (S_xy - W_xy) / S_xx,

    the two terms being the within and between contributions.  The within slope is W_xy / W_xx
    and its weight w = W_xx / S_xx; the between slope is (S_xy - W_xy) / (S_xx - W_xx), the slope
    of the strata means.  Example: the outcome 'both live in the same area' and strata from
    who moved; the between part then holds any tendency of closer relatives to make the same
    moving decision.  With few strata the between slope is very noisy, while its contribution
    is not.  SEs are delete-one-block jackknife SEs, with blocks hashed from `family`.

    Returns Statistics: slope[all pairs | within strata | between strata], weight[within
    strata], contribution[within strata | between strata]; extra['loo'] (B, 4) holds the
    leave-one-block-out total slope, within slope, between slope and w.
    Reference: ukbext_lib.slope_within_and_between (which leaves the between slope blank)."""
    x = np.asarray(pi, dtype=float)
    y = np.asarray(outcome, dtype=float)
    code, _ = _factorize(stratum)
    keep = np.isfinite(x) & np.isfinite(y) & (code >= 0)
    x, y, code = x[keep], y[keep], code[keep]
    blk = assign_blocks(np.asarray(family, dtype=object)[keep], n_blocks=n_blocks)
    x, y = x - x.mean(), y - y.mean()           # shifts change no slope; they keep the sums accurate
    n_codes = int(code.max()) + 1 if len(code) else 0
    cell = blk * n_codes + code
    size = n_blocks * n_codes
    # per (block, stratum) cell: count and raw sums
    sums = np.stack([np.bincount(cell, weights=w, minlength=size).reshape(n_blocks, n_codes)
                     for w in (np.ones_like(x), x, y, x * x, x * y)])               # (5, B, C)
    full = sums.sum(axis=1)                                                       # (5, C)
    drop = full[:, None, :] - sums                                                # (5, B, C)

    def decompose(s):
        """s: (5, ..., C) cell sums -> total, within, between, w (each (...))."""
        n_c, sx_c, sy_c, sxx_c, sxy_c = s
        n_t, sx_t, sy_t = n_c.sum(-1), sx_c.sum(-1), sy_c.sum(-1)
        with np.errstate(all='ignore'):
            sxx = sxx_c.sum(-1) - sx_t ** 2 / n_t
            sxy = sxy_c.sum(-1) - sx_t * sy_t / n_t
            safe = np.where(n_c > 0, n_c, 1.0)
            wxx = (sxx_c - sx_c ** 2 / safe).sum(-1)
            wxy = (sxy_c - sx_c * sy_c / safe).sum(-1)
            return np.stack([sxy / sxx, wxy / wxx, (sxy - wxy) / (sxx - wxx), wxx / sxx], axis=-1)

    est = decompose(full)
    loo = decompose(drop)                                                         # (B, 4)
    within_c, between_c = est[1] * est[3], est[0] - est[1] * est[3]
    loo_within_c = loo[:, 1] * loo[:, 3]
    loo_between_c = loo[:, 0] - loo_within_c
    se = _jk_last(loo.T)
    rows = [('slope', 'all pairs', est[0], se[0]), ('slope', 'within strata', est[1], se[1]),
            ('slope', 'between strata', est[2], se[2]), ('weight', 'within strata', est[3], se[3]),
            ('contribution', 'within strata', within_c, jackknife_se(loo_within_c)),
            ('contribution', 'between strata', between_c, jackknife_se(loo_between_c))]
    return _stats('slope_within_and_between', rows, int(keep.sum()), dict(loo=loo))


# ---------------------------------------------------------------------------------------------
# fits on subsets: by stratum, by class of trait, across traits
# ---------------------------------------------------------------------------------------------

def by_stratum(pi, stratum, y1, y2, family=None, *, reference=None, strata=None, cluster=None, blocks='hash',
               n_blocks=None, standardize=False, min_pairs=200, labels=None, **options):
    """`fit` on all pairs with a level of `stratum` and on the pairs of each level, plus every
    level MINUS the reference level for every regression and for h2, jackknifed over the same
    blocks (assigned once on the whole pair list).

    stratum: (n_pairs,) labels (an age band, a mover class, ...), missing = left out.  A 0/1 flag
    (numbers 0 and 1 only, NaN = missing) gives the levels 'flag 1' and 'flag 0' with flag 0 the
    reference, and difference = flag 1 minus flag 0; otherwise the levels are the labels in order
    of first appearance and the reference is the first unless given.  reference: a level's value
    or its label.  labels: names of the fits (all pairs first, then the levels in order).

    standardize=True scales the traits once on all pairs with a level, so the fits share
    units.  Other options (relationship, expected, traits, log) go to `fit`.  Leave-one-block-out
    values: for a flag a contrast whose leave-one-block-out values are not all finite gets a NaN
    SE (as round 1); for more levels a non-finite value is read as the full estimate (as round
    2).  Returns a ByStratumResult.  Reference: zipmech_lib.trait_by_stratum (a flag: same /
    different zip code) and ukbext_lib.regression_by_stratum (several levels)."""
    pi = np.asarray(pi, dtype=float)
    n = len(pi)
    st = np.asarray(stratum)
    if st.shape != (n,):
        raise ValueError('stratum must have one value per pair (%d), got shape %s' % (n, st.shape))
    flag_mode = False
    if st.dtype.kind in 'biuf':
        sf = st.astype(float)
        flag_mode = set(np.unique(sf[np.isfinite(sf)]).tolist()) <= {0.0, 1.0}
    if flag_mode:
        values, masks, have = [1.0, 0.0], [sf == 1, sf == 0], np.isfinite(sf)
        default = ('all pairs', 'flag 1', 'flag 0')
    else:
        code, uniq = _factorize(st)
        values, masks, have = list(uniq), [code == c for c in range(len(uniq))], code >= 0
        default = ('all pairs',) + tuple(str(u) for u in uniq)
    if len(values) < 1:
        raise ValueError('stratum has no non-missing value')
    labels = tuple(default if labels is None else labels)
    if len(labels) != len(values) + 1 or len(set(labels)) != len(labels):
        raise ValueError('labels must name the %d fits (all pairs, then each level) with distinct names'
                         % (len(values) + 1))
    levels = list(labels[1:])
    if reference is None:
        ref = levels[1] if flag_mode else levels[0]
    elif reference in levels:
        ref = reference
    else:
        hit = [lab for lab, v in zip(levels, values) if v == reference or str(v) == str(reference)]
        if not hit:
            raise ValueError('reference %r is not a level of stratum; levels: %s' % (reference, levels))
        ref = hit[0]
    Y1, Y2, one_d = _as_traits(y1, y2, n)
    fam = _labels_arg(family, n, 'family')
    units = _labels_arg(cluster, n, 'cluster') if cluster is not None else fam
    if units is None:
        units = np.arange(n)
    block, B, _ = _resolve_blocks(blocks, n_blocks, units, n)
    scale = np.ones(Y1.shape[1])
    if standardize:
        rel = options.get('relationship')
        rel_arr = np.full(n, rel, dtype=object) if isinstance(rel, str) else _labels_arg(rel, n, 'relationship')
        valid, g, S, _, _, _ = _groups(pi, _labels_arg(strata, n, 'strata'), rel_arr)
        Y1, Y2, scale = _standardize(Y1, Y2, valid & have, g, S)
    fits = {}
    for lab, m in zip(labels, [have] + masks):
        opts = dict(options)
        rel = opts.get('relationship')
        if rel is not None and not isinstance(rel, str):
            opts['relationship'] = np.asarray(rel, dtype=object)[m]
        sub_y1 = Y1[m] if not one_d else Y1[m, 0]
        sub_y2 = Y2[m] if not one_d else Y2[m, 0]
        fits[lab] = fit(pi[m], sub_y1, sub_y2, family=None if fam is None else fam[m],
                        strata=None if strata is None else np.asarray(strata, dtype=object)[m],
                        cluster=None if cluster is None else np.asarray(cluster, dtype=object)[m],
                        blocks=block[m], n_blocks=B, min_pairs=min_pairs, **opts)
        if standardize:                    # scaled on all pairs, before the split
            fits[lab].standardize, fits[lab].scale = True, scale
    f0 = fits[ref]
    T = f0.var_a.shape[0]
    L = len(levels)
    con, con_se = np.full((L, T, 4), _NAN), np.full((L, T, 4), _NAN)
    con_h2, con_h2_se = np.full((L, T), _NAN), np.full((L, T), _NAN)
    loo_con, loo_con_h2 = np.full((L, T, 4, B), _NAN), np.full((L, T, B), _NAN)

    def filled(loo, est):
        return np.where(np.isfinite(loo), loo, est[..., None])
    for k, lev in enumerate(levels):
        f1 = fits[lev]
        con[k] = f1.var_a - f0.var_a
        con_h2[k] = f1.h2[:, 3] - f0.h2[:, 3]
        if flag_mode:
            loo_con[k] = f1.loo_var_a - f0.loo_var_a
            loo_con_h2[k] = f1.loo_h2[:, 3, :] - f0.loo_h2[:, 3, :]
            for t in range(T):
                for r in range(4):
                    if np.isfinite(loo_con[k, t, r]).all():
                        con_se[k, t, r] = jackknife_se(loo_con[k, t, r])
                if np.isfinite(loo_con_h2[k, t]).all():
                    con_h2_se[k, t] = jackknife_se(loo_con_h2[k, t])
        else:
            loo_con[k] = filled(f1.loo_var_a, f1.var_a) - filled(f0.loo_var_a, f0.var_a)
            loo_con_h2[k] = filled(f1.loo_h2[:, 3, :], f1.h2[:, 3]) - filled(f0.loo_h2[:, 3, :], f0.h2[:, 3])
            con_se[k] = _jk_cols(loo_con[k].reshape(-1, B).T).reshape(T, 4)
            con_h2_se[k] = _jk_cols(loo_con_h2[k].T)
    msgs = []
    for lab in labels:
        msgs += ['[%s] %s' % (lab, m) for m in fits[lab].messages]
    res = ByStratumResult(labels=labels, fits=fits, traits=list(f0.traits), regressions=REGRESSIONS, levels=levels,
                          reference=ref, contrast=con, contrast_se=con_se, contrast_h2=con_h2, contrast_h2_se=con_h2_se,
                          n_blocks=B, loo_contrast=loo_con, loo_contrast_h2=loo_con_h2, _unnamed=f0._unnamed,
                          messages=msgs)
    if L == 2:
        k = 1 - levels.index(ref)
        res.difference, res.difference_se = con[k], con_se[k]
        res.difference_h2, res.difference_h2_se = con_h2[k], con_h2_se[k]
        res.loo_difference, res.loo_difference_h2 = loo_con[k], loo_con_h2[k]
    return res


def _trait_views(fits, param='var_a'):
    """{trait: {'est': (R,), 'loo': (R, B), 'se': (R,)}} from a RelRegResult or a dict of
    them ({name: single-trait RelRegResult})."""
    if param not in ('var_a', 'h2'):
        raise ValueError("param must be 'var_a' or 'h2', got %r" % (param,))
    if isinstance(fits, RelRegResult):
        fits = {name: (fits, t) for t, name in enumerate(fits.traits)}
    else:
        fits = {name: (f, 0) for name, f in fits.items()}
    out = {}
    for name, (f, t) in fits.items():
        if not isinstance(f, RelRegResult):
            raise TypeError('expected RelRegResult objects, got %s for %r' % (type(f).__name__, name))
        est = f.var_a[t] if param == 'var_a' else f.h2[t]
        loo = f.loo_var_a[t] if param == 'var_a' else f.loo_h2[t]
        se = f.var_a_se[t] if param == 'var_a' else f.h2_se[t]
        out[name] = dict(est=est, loo=loo, se=se)
    return out


def mean_with_jackknife(loo_by_trait, estimates, weights=None):
    """Weighted mean of per-trait estimates with a jackknife SE that keeps the between-trait
    covariance (blocks must be aligned across traits, e.g. blocks='hash').

    loo_by_trait, estimates, weights: dicts keyed by trait; weights default to equal and are
    normalized; traits with a NaN estimate or a non-positive weight are dropped.  NaN entries of
    a trait's leave-one-block-out array are replaced by its full estimate.  Returns (mean, se,
    number of traits used).  Reference: sibibd_lib.mean_with_jackknife."""
    traits = [t for t in estimates if estimates[t] == estimates[t] and (weights is None or weights.get(t, 0) > 0)]
    if not traits:
        return _NAN, _NAN, 0
    w = np.array([1.0 if weights is None else float(weights[t]) for t in traits])
    w = w / w.sum()
    L = np.array([np.where(np.isnan(loo_by_trait[t]), estimates[t], loo_by_trait[t]) for t in traits])
    return float(w @ np.array([estimates[t] for t in traits])), jackknife_se(w @ L), len(traits)


def mean_over_traits(fits, *, regression='combined', param='var_a', weights=None, traits=None):
    """Mean of one regression's estimate over traits, with a jackknife SE from the block-aligned
    leave-one-block-out arrays (`mean_with_jackknife`).  fits: a multi-trait RelRegResult or
    {name: RelRegResult}.  param: 'var_a' (meaningful when the traits share units, e.g. with
    standardize=True) or 'h2'.  Returns (mean, se, number of traits used)."""
    r = REGRESSIONS.index(regression)
    v = _trait_views(fits, param)
    use = [t for t in v if traits is None or t in traits]
    return mean_with_jackknife({t: v[t]['loo'][r] for t in use}, {t: float(v[t]['est'][r]) for t in use}, weights)


def _halves(v, weights):
    """Traits with both halves estimated (and a positive weight)."""
    return [t for t, f in v.items() if np.isfinite(f['est'][1]) and np.isfinite(f['est'][0])
            and (weights is None or weights.get(t, 0) > 0)]


def halves_summary(fits, weights=None, *, param='var_a'):
    """Squared-sum and squared-difference estimates averaged over traits, and their gap
    (sq_sum - sq_diff), each with a between-trait-aware jackknife SE (`mean_with_jackknife`).

    Under the model both regressions estimate V_A, so the expected gap is zero; a positive gap
    points to something that makes pairs sharing more differ in their pair mean.  fits: a
    multi-trait RelRegResult or {name: RelRegResult}; param 'var_a' or 'h2'.  Returns
    dict(n_traits, mean_sq_sum, se_sq_sum, mean_sq_diff, se_sq_diff, gap, se_gap, z_gap).
    Reference: sibibd_lib.halves_summary (keys sums / differences there)."""
    v = _trait_views(fits, param)
    out = dict(n_traits=0, mean_sq_sum=_NAN, se_sq_sum=_NAN, mean_sq_diff=_NAN, se_sq_diff=_NAN, gap=_NAN,
               se_gap=_NAN, z_gap=_NAN)
    traits = _halves(v, weights)
    if not traits:
        return out
    w = None if weights is None else {t: weights[t] for t in traits}

    def filled(loo, value):
        return np.where(np.isfinite(loo), loo, value)
    ms, ss, k = mean_with_jackknife({t: v[t]['loo'][1] for t in traits}, {t: float(v[t]['est'][1]) for t in traits}, w)
    md, sd, _ = mean_with_jackknife({t: v[t]['loo'][0] for t in traits}, {t: float(v[t]['est'][0]) for t in traits}, w)
    g, sg, _ = mean_with_jackknife({t: filled(v[t]['loo'][1], v[t]['est'][1]) - filled(v[t]['loo'][0], v[t]['est'][0]) for t in traits},
                                   {t: float(v[t]['est'][1] - v[t]['est'][0]) for t in traits}, w)
    out.update(n_traits=k, mean_sq_sum=ms, se_sq_sum=ss, mean_sq_diff=md, se_sq_diff=sd, gap=g, se_gap=sg,
               z_gap=g / sg if sg > 0 else _NAN)
    return out


def halves_loo(fits, weights=None, *, param='var_a'):
    """The weighted means of `halves_summary` with their leave-one-block-out arrays, for
    comparing two sets of fits on the same blocks with `jackknife_change`.  Returns {'sq_sum':
    (mean, loo), 'sq_diff': (mean, loo), 'gap': (mean, loo), 'traits': [...]}, or None when no
    trait has both estimates.  Reference: sibibd_lib.halves_loo."""
    v = _trait_views(fits, param)
    traits = _halves(v, weights)
    if not traits:
        return None
    w = np.array([1.0 if weights is None else float(weights[t]) for t in traits])
    w = w / w.sum()
    out = {'traits': traits}
    for half, r in (('sq_sum', 1), ('sq_diff', 0)):
        est = np.array([v[t]['est'][r] for t in traits])
        out[half] = (float(w @ est), w @ np.array([np.where(np.isfinite(v[t]['loo'][r]), v[t]['loo'][r], v[t]['est'][r]) for t in traits]))
    out['gap'] = (out['sq_sum'][0] - out['sq_diff'][0], out['sq_sum'][1] - out['sq_diff'][1])
    return out


def halves_by_class(fits, classes, *, param='var_a'):
    """Per class of traits: mean squared-sum and squared-difference estimates, their gap and
    their average (= the cross-product estimate), with SEs from the block-wise mean of the traits'
    leave-one-block-out arrays (NaN entries are not filled here, unlike `halves_summary`).

    fits: a multi-trait RelRegResult or {name: RelRegResult}; classes: {trait: class}.  Returns a
    DataFrame with class, n_traits, sq_sum, se_sq_sum, sq_diff, se_sq_diff, gap, se_gap, z_gap,
    cross_product, se_cross_product.  Reference: zipmech_lib.halves_by_class."""
    import pandas as pd
    v = _trait_views(fits, param)
    rows = []
    for c in list(dict.fromkeys(classes.values())):
        have = [t for t in v if classes.get(t) == c and v[t]['est'][3] == v[t]['est'][3]]
        if not have:
            continue
        s = np.mean([v[t]['loo'][1] for t in have], axis=0)
        d = np.mean([v[t]['loo'][0] for t in have], axis=0)
        ms, md = float(np.mean([v[t]['est'][1] for t in have])), float(np.mean([v[t]['est'][0] for t in have]))
        se_gap = jackknife_se(s - d)
        rows.append(dict(**{'class': c}, n_traits=len(have), sq_sum=ms, se_sq_sum=jackknife_se(s), sq_diff=md,
                         se_sq_diff=jackknife_se(d), gap=ms - md, se_gap=se_gap,
                         z_gap=(ms - md) / se_gap if se_gap > 0 else _NAN, cross_product=(ms + md) / 2,
                         se_cross_product=jackknife_se((s + d) / 2)))
    return pd.DataFrame(rows, columns=['class', 'n_traits', 'sq_sum', 'se_sq_sum', 'sq_diff', 'se_sq_diff', 'gap',
                                       'se_gap', 'z_gap', 'cross_product', 'se_cross_product'])


def class_summary(fits, classes, *, regression='combined', param='var_a'):
    """Per class of traits: one regression's estimate averaged over the class's traits in the
    flag = 1 fit and in the flag = 0 fit (for any two-level `by_stratum`: the non-reference and
    the reference level), and their difference; SEs from the block-wise mean of the traits'
    leave-one-block-out arrays.

    fits: a multi-trait ByStratumResult or {trait: ByStratumResult}; classes: {trait: class}.  A
    trait enters only if both fits have a finite estimate and finite leave-one-block-out arrays.
    Returns a DataFrame with class, n_traits, estimate_1, se_1, estimate_0, se_0, difference, se, z.
    Reference: zipmech_lib.strata_by_class."""
    import pandas as pd
    r = REGRESSIONS.index(regression)
    if isinstance(fits, ByStratumResult):
        items = {name: (fits, t) for t, name in enumerate(fits.traits)}
    else:
        items = {name: (f, 0) for name, f in fits.items()}

    def view(f, t):
        lab1, lab0 = f._pair()
        out = {}
        for key, lab in (('1', lab1), ('0', lab0)):
            g = f.fits[lab]
            out[key] = (float((g.var_a if param == 'var_a' else g.h2)[t, r]),
                        (g.loo_var_a if param == 'var_a' else g.loo_h2)[t, r])
        out['d'] = (out['1'][0] - out['0'][0], out['1'][1] - out['0'][1])
        return out
    views = {name: view(f, t) for name, (f, t) in items.items()}
    rows = []
    for c in dict.fromkeys(classes.values()):
        have = [t for t in views if classes.get(t) == c and all(np.isfinite(views[t][k][1]).all() and views[t][k][0] == views[t][k][0]
                                                                for k in ('1', '0'))]
        if not have:
            continue
        mean = {k: float(np.mean([views[t][k][0] for t in have])) for k in ('1', '0', 'd')}
        se = {k: jackknife_se(np.mean([views[t][k][1] for t in have], axis=0)) for k in mean}
        rows.append(dict(**{'class': c}, n_traits=len(have), estimate_1=mean['1'], se_1=se['1'], estimate_0=mean['0'],
                         se_0=se['0'], difference=mean['d'], se=se['d'], z=mean['d'] / se['d'] if se['d'] > 0 else _NAN))
    return pd.DataFrame(rows, columns=['class', 'n_traits', 'estimate_1', 'se_1', 'estimate_0', 'se_0', 'difference', 'se', 'z'])


def pair_correlation(y1, y2, family=None, *, blocks='hash', n_blocks=None, min_pairs=200):
    """Intraclass correlation of the two members (pairs entered in both orders), with
    leave-one-block-out values over `family`.  Returns (r, se, n_pairs, loo).  Reference:
    sibibd_lib.pair_correlation_loo."""
    y1, y2 = np.asarray(y1, dtype=float), np.asarray(y2, dtype=float)
    n = len(y1)
    units = np.arange(n) if family is None else _labels_arg(family, n, 'family')
    block, B, _ = _resolve_blocks(blocks, n_blocks, units, n)
    ok = ~(np.isnan(y1) | np.isnan(y2))
    if ok.sum() < min_pairs:
        return _NAN, _NAN, int(ok.sum()), np.full(B, np.nan)
    r, loo = _pair_corr_sums(y1[ok], y2[ok], block[ok], B)
    return r, jackknife_se(loo), int(ok.sum()), loo


# ---------------------------------------------------------------------------------------------
# companion analyses: what goes with sharing besides the genome
# ---------------------------------------------------------------------------------------------

def _grp(strata, ok):
    """Stratum labels of the rows `ok` (one stratum if None), as the package's `group`."""
    if strata is None:
        return np.zeros(int(np.sum(ok)), dtype=object)
    return np.asarray(strata, dtype=object)[ok]


def _mean_products(y1, y2, n):
    """The members' cross-product averaged over the traits observed for that pair (pairs x traits input)."""
    y1, y2 = np.asarray(y1, dtype=float).reshape(n, -1), np.asarray(y2, dtype=float).reshape(n, -1)
    both = np.isfinite(y1) & np.isfinite(y2)
    count = both.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(both, y1 * y2, 0.0).sum(axis=1) / np.where(count > 0, count, np.nan)


def placebo(pi, label_1, label_2, *, strata=None, n_scores=5, n_draws=300, seed=1, min_pairs=200):
    """Placebo trait: independent normal scores per cluster, redrawn n_draws times.

    Each draw assigns every cluster label n_scores N(0, 1) scores, standardizes each score over
    the 2 n members, and regresses the members' cross-product (averaged over scores) on sharing
    (centered within stratum).  The mean slope over draws estimates the bias that a pure
    cluster-level trait picks up through sharing differences between same-cluster and
    different-cluster pairs; the SD over draws is the sampling spread of one such slope.  Among
    pairs in one cluster, sharing is also centered within same/different, so the expected slope
    is zero.  The random stream equals the reference's for the same seed.

    label_1, label_2: each member's cluster.  Returns Statistics with mean_over_draws[<pairs>]
    (se = Monte Carlo SE) and sd_over_draws[<pairs>] for 'all pairs' and 'pairs in one cluster'
    (the latter when at least min_pairs such pairs exist); extra['slopes'] is (n_draws, 2).  Empty
    with fewer than min_pairs pairs.  Reference: zipmech_lib.placebo_by_simulation."""
    pi = np.asarray(pi, dtype=float)
    has = np.array([a is not None and a == a and b is not None and b == b for a, b in zip(label_1, label_2)], dtype=bool)
    ok = np.isfinite(pi) & has
    if ok.sum() < min_pairs:
        return _stats('placebo', [], int(ok.sum()), dict(slopes=np.zeros((0, 2))))
    grp = _grp(strata, ok)
    z1, z2 = np.asarray(label_1, dtype=object)[ok].astype(str), np.asarray(label_2, dtype=object)[ok].astype(str)
    codes = np.unique(np.concatenate([z1, z2]), return_inverse=True)[1]
    c1, c2 = codes[:len(z1)], codes[len(z1):]
    same = c1 == c2
    x_all = center(pi[ok], grp)
    inside = np.array(['%s|%s' % (g, k) for g, k in zip(grp, same)], dtype=object)
    x_in = center(pi[ok], inside)
    rng = np.random.default_rng(seed)
    slopes = np.full((n_draws, 2), np.nan)
    for r in range(n_draws):
        score = rng.normal(size=(codes.max() + 1, n_scores))
        a, b = score[c1], score[c2]
        people = np.concatenate([a, b])
        a, b = (a - people.mean(0)) / people.std(0), (b - people.mean(0)) / people.std(0)
        cp = (a * b).mean(axis=1)
        z_all, z_in = center(cp, grp), center(cp, inside)
        slopes[r, 0] = (x_all * z_all).sum() / (x_all ** 2).sum()
        if same.sum() >= min_pairs:
            slopes[r, 1] = (x_in[same] * z_in[same]).sum() / (x_in[same] ** 2).sum()
    rows = [('mean_over_draws', 'all pairs', slopes[:, 0].mean(), slopes[:, 0].std(ddof=1) / math.sqrt(n_draws)),
            ('sd_over_draws', 'all pairs', slopes[:, 0].std(ddof=1), _NAN)]
    if np.isfinite(slopes[:, 1]).all():
        rows += [('mean_over_draws', 'pairs in one cluster', slopes[:, 1].mean(), slopes[:, 1].std(ddof=1) / math.sqrt(n_draws)),
                 ('sd_over_draws', 'pairs in one cluster', slopes[:, 1].std(ddof=1), _NAN)]
    return _stats('placebo', rows, int(ok.sum()), dict(slopes=slopes, n_same=int(same.sum()), n_scores=n_scores,
                                                       n_draws=n_draws, seed=seed))


def _between_share(x, cluster):
    """Intraclass correlation of x within clusters from a one-way ANOVA (unbalanced n0);
    can be negative."""
    codes = np.unique(cluster, return_inverse=True)[1]
    counts = np.bincount(codes).astype(float)
    k, n = len(counts), float(len(x))
    if k < 2 or n <= k:
        return _NAN
    means = np.bincount(codes, weights=x) / counts
    ssb = float((counts * (means - x.mean()) ** 2).sum())
    ssw = float(((x - means[codes]) ** 2).sum())
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - (counts ** 2).sum() / n) / (k - 1)
    between = (msb - msw) / n0
    return float(between / (between + msw)) if between + msw > 0 else _NAN


def cluster_variance_of_sharing(pi, cluster, family, *, strata=None, n_perm=1000, seed=1, min_pairs=200):
    """Share of the variance of sharing (stratum-centered) between clusters, with a permutation
    null.  The null permutes the cluster labels of family-by-cluster units within stratum, so
    pairs of one family in one cluster move together.

    Returns Statistics: share_between_clusters, sd_between_clusters (in sharing units),
    by_chance_mean, by_chance_95th, p (one-sided, with the +1 correction),
    share_of_pairs_in_clusters_with_several_families (rounded to 0.01); extra['null'].  None
    with fewer than min_pairs pairs.  The random stream equals the reference's for the same seed.
    Reference: zipmech_lib.zip_variance_of_sharing."""
    import pandas as pd
    pi = np.asarray(pi, dtype=float)
    ok = np.isfinite(pi) & np.array([z is not None and z == z for z in cluster], dtype=bool)
    if ok.sum() < min_pairs:
        return None
    grp = _grp(strata, ok)
    x = center(pi[ok], grp)
    zc = np.unique(np.asarray(cluster, dtype=object)[ok].astype(str), return_inverse=True)[1]
    unit = np.array(['%s|%s' % (f, z) for f, z in zip(np.asarray(family, dtype=object)[ok], zc)], dtype=object)
    unit_code = np.unique(unit, return_inverse=True)[1]
    first = np.unique(unit_code, return_index=True)[1]
    unit_zip, unit_grp = zc[first], grp[first]
    observed = _between_share(x, zc)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for r in range(n_perm):
        dealt = unit_zip.copy()
        for g in pd.unique(unit_grp):
            here = np.flatnonzero(unit_grp == g)
            dealt[here] = unit_zip[rng.permutation(here)]
        null[r] = _between_share(x, dealt[unit_code])
    per = np.bincount(unit_zip)
    several = np.isin(zc, np.flatnonzero(per >= 2))
    rows = [('share_between_clusters', None, observed, _NAN),
            ('sd_between_clusters', None, float(np.sqrt(max(observed, 0.0)) * x.std()), _NAN),
            ('by_chance_mean', None, float(np.nanmean(null)), _NAN),
            ('by_chance_95th', None, float(np.nanpercentile(null, 95)), _NAN),
            ('p', None, float((1 + (null >= observed).sum()) / (1 + n_perm)), _NAN),
            ('share_of_pairs_in_clusters_with_several_families', None, round(float(several.mean()), 2), _NAN)]
    return _stats('cluster_variance_of_sharing', rows, int(ok.sum()), dict(null=null, seed=seed))


_FIXED_NAMES = ('cp_plain', 'cp_cluster_fixed_effects', 'cp_between_clusters', 'fixed_effects_minus_plain')


def cluster_fixed_effects(pi, cluster, y1, y2, family, *, strata=None, n_blocks=100, min_pairs=200):
    """Cross-product slope on sharing among the pairs given (typically pairs in one cluster):
    plain, within clusters (cluster fixed effects), and between cluster means (weighted by
    pairs).

    y1, y2: pairs x traits; the cross-product is averaged over the traits observed for that
    pair.  Returns
    Statistics: cp_plain, cp_cluster_fixed_effects, cp_between_clusters,
    fixed_effects_minus_plain (SEs: jackknife over hash blocks of the cluster label, NaN unless
    more than half of the deletions are finite) and se_family_jackknife (cp_plain's SE over
    family blocks).  None with fewer than min_pairs pairs.  Reference:
    zipmech_lib.zip_fixed_effects."""
    pi = np.asarray(pi, dtype=float)
    prods = _mean_products(y1, y2, len(pi))
    ok = np.isfinite(pi) & np.isfinite(prods) & np.array([z is not None and z == z for z in cluster], dtype=bool)
    if ok.sum() < min_pairs:
        return None
    grp = _grp(strata, ok)
    zc = np.asarray(cluster, dtype=object)[ok].astype(str)
    x, z = center(pi[ok], grp), center(prods[ok], grp)
    code = np.unique(zc, return_inverse=True)[1]
    n_cl = int(code.max()) + 1
    zip_block = assign_blocks(zc, n_blocks=n_blocks)
    # Deleting a zip_block drops whole clusters (each cluster label hashes to one block),
    # so per-cluster means and within-cluster sums are invariant across deletions.
    cl_blk = np.empty(n_cl, dtype=np.int64)
    cl_blk[code] = zip_block
    nc = np.bincount(code, minlength=n_cl).astype(float)
    sxc = np.bincount(code, weights=x, minlength=n_cl)
    szc = np.bincount(code, weights=z, minlength=n_cl)
    den_c = np.where(nc > 0, nc, 1.0)
    mxc, mzc = sxc / den_c, szc / den_c
    xi, zi = x - mxc[code], z - mzc[code]
    bn = np.bincount(zip_block, minlength=n_blocks).astype(float)
    bsx = np.bincount(zip_block, weights=x, minlength=n_blocks)
    bsz = np.bincount(zip_block, weights=z, minlength=n_blocks)
    bsxx = np.bincount(zip_block, weights=x * x, minlength=n_blocks)
    bsxz = np.bincount(zip_block, weights=x * z, minlength=n_blocks)
    bin_xx = np.bincount(zip_block, weights=xi * xi, minlength=n_blocks)
    bin_xz = np.bincount(zip_block, weights=xi * zi, minlength=n_blocks)
    bac_xx = np.bincount(cl_blk, weights=nc * mxc * mxc, minlength=n_blocks)
    bac_xz = np.bincount(cl_blk, weights=nc * mxc * mzc, minlength=n_blocks)

    def _cfe_from_sums(kn, sx, sz, sxx, sxz, in_xx, in_xz, ac_xx, ac_xz):
        with np.errstate(invalid='ignore', divide='ignore'):
            xx = sxx - (sx * sx) / kn
            xz = sxz - (sx * sz) / kn
            valid_k = (kn >= min_pairs) & (xx > 0)
            plain = np.where(valid_k, xz / xx, _NAN)
            inside = np.where(valid_k & (in_xx > 0), in_xz / in_xx, _NAN)
            b_xx = ac_xx - (sx * sx) / kn
            b_xz = ac_xz - (sx * sz) / kn
            across = np.where(valid_k & (b_xx > 0), b_xz / b_xx, _NAN)
            diff = np.where(valid_k, inside - plain, _NAN)
        return np.stack([plain, inside, across, diff], axis=-1)

    t_n, t_sx, t_sz = bn.sum(), bsx.sum(), bsz.sum()
    t_sxx, t_sxz = bsxx.sum(), bsxz.sum()
    t_in_xx, t_in_xz = bin_xx.sum(), bin_xz.sum()
    t_ac_xx, t_ac_xz = bac_xx.sum(), bac_xz.sum()
    full = _cfe_from_sums(t_n, t_sx, t_sz, t_sxx, t_sxz, t_in_xx, t_in_xz, t_ac_xx, t_ac_xz)
    loo = _cfe_from_sums(t_n - bn, t_sx - bsx, t_sz - bsz, t_sxx - bsxx, t_sxz - bsxz,
                         t_in_xx - bin_xx, t_in_xz - bin_xz, t_ac_xx - bac_xx, t_ac_xz - bac_xz)
    rows = []
    for k, name in enumerate(_FIXED_NAMES):
        fin = np.isfinite(loo[:, k])
        rows.append((name, None, full[k], jackknife_se(loo[fin, k]) if fin.sum() > n_blocks // 2 else _NAN))
    fam_block = assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks)
    fn = np.bincount(fam_block, minlength=n_blocks).astype(float)
    fsx = np.bincount(fam_block, weights=x, minlength=n_blocks)
    fsz = np.bincount(fam_block, weights=z, minlength=n_blocks)
    fsxx = np.bincount(fam_block, weights=x * x, minlength=n_blocks)
    fsxz = np.bincount(fam_block, weights=x * z, minlength=n_blocks)
    kn = t_n - fn
    kx, kz = t_sx - fsx, t_sz - fsz
    with np.errstate(invalid='ignore', divide='ignore'):
        kxx = (t_sxx - fsxx) - (kx * kx) / kn
        kxz = (t_sxz - fsxz) - (kx * kz) / kn
        loo_f = np.where((kn >= min_pairs) & (kxx > 0), kxz / kxx, _NAN)
    rows.append(('se_family_jackknife', None, jackknife_se(loo_f), _NAN))
    return _stats('cluster_fixed_effects', rows, int(ok.sum()), dict(loo=loo, loo_family=loo_f))


def sharing_gap(pi, flag, family, *, strata=None, n_blocks=100, min_pairs=200):
    """Difference in mean sharing between flag = 1 and flag = 0 pairs (within stratum), and the
    reverse regression of the flag on sharing.

    The second slope is the cross-product estimate of V_A for a 0/1 pair trait that equals the
    flag (identical members when flag = 1).  Family-block jackknife.  Returns Statistics: gap, z,
    share (fraction flagged), slope; extra holds the leave-one-block-out arrays.  Reference:
    sibibd_lib.relatedness_gap (slope = reads_as_h2 there)."""
    pi, flag = np.asarray(pi, dtype=float), np.asarray(flag, dtype=float)
    ok = ~(np.isnan(pi) | np.isnan(flag))
    rows_nan = [('gap', None, _NAN, _NAN), ('z', None, _NAN, _NAN), ('share', None, _NAN, _NAN), ('slope', None, _NAN, _NAN)]
    if ok.sum() < min_pairs or flag[ok].std() == 0:
        return _stats('sharing_gap', rows_nan, int(ok.sum()))
    grp = _grp(strata, ok)
    block = assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks)
    gap, loo_gap = slope_loo(flag[ok], pi[ok], grp, block, n_blocks)
    h2, loo_h2 = slope_loo(pi[ok], flag[ok], grp, block, n_blocks)
    se = jackknife_se(loo_gap)
    rows = [('gap', None, gap, se), ('z', None, gap / se if se > 0 else _NAN, _NAN),
            ('share', None, float(flag[ok].mean()), _NAN), ('slope', None, h2, jackknife_se(loo_h2))]
    return _stats('sharing_gap', rows, int(ok.sum()), dict(loo_gap=loo_gap, loo_slope=loo_h2))


def sharing_gap_given(pi, flag, other, family, *, strata=None, n_blocks=100, min_pairs=200):
    """Sharing regressed on two pair flags jointly (all stratum-centered), family-block
    jackknife.  Returns Statistics: gap and z for `flag`, gap_other and z_other for `other`; NaN
    when either flag is constant or the two are almost collinear.  Reference:
    sibibd_lib.gap_given."""
    pi, flag, other = (np.asarray(v, dtype=float) for v in (pi, flag, other))
    ok = np.isfinite(pi) & np.isfinite(flag) & np.isfinite(other)
    nan_rows = [('gap', None, _NAN, _NAN), ('z', None, _NAN, _NAN), ('gap_other', None, _NAN, _NAN), ('z_other', None, _NAN, _NAN)]
    if ok.sum() < min_pairs:
        return _stats('sharing_gap_given', nan_rows, int(ok.sum()))
    grp = _grp(strata, ok)
    X = np.column_stack([center(flag[ok], grp), center(other[ok], grp)])
    y = center(pi[ok], grp)
    if X.std(axis=0).min() == 0 or abs(np.corrcoef(X.T)[0, 1]) > 0.999:
        return _stats('sharing_gap_given', nan_rows, int(ok.sum()))
    block = assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks)
    xtx, xty = np.zeros((n_blocks, 2, 2)), np.zeros((n_blocks, 2))
    for b in np.unique(block):
        m = block == b
        xtx[b], xty[b] = X[m].T @ X[m], X[m].T @ y[m]
    beta = np.linalg.solve(xtx.sum(0), xty.sum(0))
    loo = np.array([np.linalg.solve(xtx.sum(0) - xtx[b], xty.sum(0) - xty[b]) for b in range(n_blocks)])
    se = np.sqrt((n_blocks - 1) / n_blocks * ((loo - loo.mean(0)) ** 2).sum(0))
    rows = [('gap', None, beta[0], se[0]), ('z', None, beta[0] / se[0] if se[0] > 0 else _NAN, _NAN),
            ('gap_other', None, beta[1], se[1]), ('z_other', None, beta[1] / se[1] if se[1] > 0 else _NAN, _NAN)]
    return _stats('sharing_gap_given', rows, int(ok.sum()), dict(loo=loo))


def sharing_slope(pi, z, family, *, strata=None, keep=None, n_blocks=100, min_pairs=200):
    """Slope of a pair-level quantity z on sharing with stratum intercepts and a family-block
    jackknife, on the pairs in `keep` (default all).  A placebo for pair properties sharing
    cannot cause.  Returns Statistics with `slope`; extra['loo'].  Reference:
    sibibd_lib.expected_multiplier."""
    x, t = np.asarray(pi, dtype=float), np.asarray(z, dtype=float)
    ok = np.isfinite(x) & np.isfinite(t)
    if keep is not None:
        ok &= np.asarray(keep, dtype=bool)
    if ok.sum() < min_pairs:
        return _stats('sharing_slope', [('slope', None, _NAN, _NAN)], int(ok.sum()))
    grp = _grp(strata, ok)
    b, loo = slope_loo(x[ok], t[ok], grp, assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks), n_blocks)
    return _stats('sharing_slope', [('slope', None, b, jackknife_se(loo))], int(ok.sum()), dict(loo=loo))


_BIAS_NAMES = ('slope_flag_on_sharing', 'extra_cross_product_flag', 'implied_bias', 'cp_pooled', 'cp_adjusted_for_flag',
               'cp_within_flag_1', 'cp_within_flag_0', 'flag_1_minus_flag_0')


def flag_bias(pi, flag, y1, y2, family, *, strata=None, n_blocks=100, min_pairs=200):
    """Decomposition of the cross-product slope by a pair flag.

    With all variables stratum-centered: gamma = slope of the flag on sharing, delta = the flag's
    coefficient beside sharing in the regression of the cross-product, so that cp_pooled -
    cp_adjusted_for_flag = gamma * delta exactly; plus the cross-product slope within each flag
    value (needs min_pairs pairs of that value).  y1, y2: pairs x traits, cross-product averaged
    over the traits observed for that pair.  Family-block jackknife SEs.  Returns Statistics with
    slope_flag_on_sharing, extra_cross_product_flag, implied_bias, cp_pooled,
    cp_adjusted_for_flag, cp_within_flag_1, cp_within_flag_0, flag_1_minus_flag_0; None with
    fewer than min_pairs pairs.  Reference: zipmech_lib.coresidence_bias."""
    pi = np.asarray(pi, dtype=float)
    prods = _mean_products(y1, y2, len(pi))
    flag = np.asarray(flag, dtype=float)
    ok = np.isfinite(pi) & np.isfinite(flag) & np.isfinite(prods)
    if ok.sum() < min_pairs:
        return None
    grp = _grp(strata, ok)
    x, s, z = center(pi[ok], grp), center(flag[ok], grp), center(prods[ok], grp)
    kind = flag[ok] == 1
    inside = np.array(['%s|%s' % (g, k) for g, k in zip(grp, kind)], dtype=object)
    xw, zw = center(pi[ok], inside), center(prods[ok], inside)
    block = assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks)
    s_xx = np.bincount(block, weights=x * x, minlength=n_blocks)
    s_xs = np.bincount(block, weights=x * s, minlength=n_blocks)
    s_ss = np.bincount(block, weights=s * s, minlength=n_blocks)
    s_xz = np.bincount(block, weights=x * z, minlength=n_blocks)
    s_sz = np.bincount(block, weights=s * z, minlength=n_blocks)
    k1 = kind.astype(float)
    k0 = (~kind).astype(float)
    n1 = np.bincount(block, weights=k1, minlength=n_blocks)
    n0 = np.bincount(block, weights=k0, minlength=n_blocks)
    w1_xx = np.bincount(block, weights=k1 * xw * xw, minlength=n_blocks)
    w1_xz = np.bincount(block, weights=k1 * xw * zw, minlength=n_blocks)
    w0_xx = np.bincount(block, weights=k0 * xw * xw, minlength=n_blocks)
    w0_xz = np.bincount(block, weights=k0 * xw * zw, minlength=n_blocks)

    def _bias_from_sums(xx, xs, ss, xz, sz, c1, v1, xz1, c0, v0, xz0, drop_b=None):
        if xx <= 0:
            return np.full(len(_BIAS_NAMES), np.nan)
        gamma, pooled = float(xs / xx), float(xz / xx)
        det = xx * ss - xs * xs
        if det > 1e-24 * max(xx * ss, 1e-300):
            adjusted = float((ss * xz - xs * sz) / det)
            delta = float((xx * sz - xs * xz) / det)
        else:
            keep = np.ones(len(x), dtype=bool) if drop_b is None else (block != drop_b)
            adjusted, delta = (float(v) for v in np.linalg.lstsq(
                np.column_stack([x[keep], s[keep]]), z[keep], rcond=None)[0])
        w1 = float(xz1 / v1) if c1 >= min_pairs and v1 > 0 else _NAN
        w0 = float(xz0 / v0) if c0 >= min_pairs and v0 > 0 else _NAN
        return np.array([gamma, delta, gamma * delta, pooled, adjusted, w1, w0, w1 - w0])

    t = (s_xx.sum(), s_xs.sum(), s_ss.sum(), s_xz.sum(), s_sz.sum(),
         n1.sum(), w1_xx.sum(), w1_xz.sum(), n0.sum(), w0_xx.sum(), w0_xz.sum())
    full = _bias_from_sums(*t)
    loo = np.array([_bias_from_sums(
        t[0] - s_xx[b], t[1] - s_xs[b], t[2] - s_ss[b], t[3] - s_xz[b], t[4] - s_sz[b],
        t[5] - n1[b], t[6] - w1_xx[b], t[7] - w1_xz[b], t[8] - n0[b], t[9] - w0_xx[b], t[10] - w0_xz[b],
        drop_b=b) for b in range(n_blocks)])
    rows = [(name, None, full[k], jackknife_se(loo[:, k]) if np.isfinite(loo[:, k]).all() else _NAN)
            for k, name in enumerate(_BIAS_NAMES)]
    return _stats('flag_bias', rows, int(ok.sum()), dict(loo=loo))


def held_fixed_regression(pi, y1, y2, covariate, family, *, strata=None, keep=None, n_blocks=100, min_pairs=200):
    """The three regressions on a subset of pairs (`keep`), with the squared sum, squared
    difference and cross-product each averaged over the traits observed for that pair, plus the
    cross-product and squared-difference slopes with a pair covariate (e.g. log distance) added
    beside sharing.

    Returns Statistics: var_a (precision-weighted, as in `fit`), var_a_sq_sum, var_a_sq_diff,
    var_a_cross_product, extremeness (sq_sum - sq_diff), var_a_cross_product_held_fixed,
    var_a_sq_diff_held_fixed (NaN without a covariate).  Family-block jackknife.  Reference:
    zipmech_lib.apart_regression."""
    pi = np.asarray(pi, dtype=float)
    n = len(pi)
    y1, y2 = (np.asarray(a, dtype=float).reshape(n, -1) for a in (y1, y2))
    keep = np.ones(n, dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    grp = np.asarray(strata, dtype=object) if strata is not None else np.zeros(n, dtype=object)
    fam = np.asarray(family, dtype=object)
    both = np.isfinite(y1) & np.isfinite(y2)
    count = both.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        sums = np.where(both, (y1 + y2) ** 2, 0.0).sum(axis=1) / np.where(count > 0, count, np.nan)
        diffs = np.where(both, (y1 - y2) ** 2, 0.0).sum(axis=1) / np.where(count > 0, count, np.nan)
        prods = np.where(both, y1 * y2, 0.0).sum(axis=1) / np.where(count > 0, count, np.nan)
    names = ('var_a', 'var_a_sq_sum', 'var_a_sq_diff', 'var_a_cross_product', 'extremeness',
             'var_a_cross_product_held_fixed', 'var_a_sq_diff_held_fixed')
    vals = {k: (_NAN, _NAN) for k in names}
    ok = keep & np.isfinite(pi) & np.isfinite(sums)
    extra = {}
    if ok.sum() >= min_pairs:
        block = assign_blocks(fam[ok], n_blocks=n_blocks)
        bs, loo_s = slope_loo(pi[ok], sums[ok], grp[ok], block, n_blocks)
        bd, loo_d = slope_loo(pi[ok], diffs[ok], grp[ok], block, n_blocks)
        hs, hd, loo_s, loo_d = bs / 2, -bd / 2, loo_s / 2, -loo_d / 2
        vs, vd = jackknife_se(loo_s) ** 2, jackknife_se(loo_d) ** 2
        w = vs / (vs + vd) if vs + vd > 0 else 0.5
        vals.update(var_a=(w * hd + (1 - w) * hs, jackknife_se(w * loo_d + (1 - w) * loo_s)),
                    var_a_sq_sum=(hs, math.sqrt(vs)), var_a_sq_diff=(hd, math.sqrt(vd)),
                    var_a_cross_product=((hs + hd) / 2, jackknife_se((loo_s + loo_d) / 2)),
                    extremeness=(hs - hd, jackknife_se(loo_s - loo_d)))
        extra.update(weight=w, loo_sq_sum=loo_s, loo_sq_diff=loo_d)
        if covariate is not None:
            d = np.asarray(covariate, dtype=float)
            okd = ok & np.isfinite(d)
            if okd.sum() >= min_pairs:
                x, k = center(pi[okd], grp[okd]), center(d[okd], grp[okd])
                block_d = assign_blocks(fam[okd], n_blocks=n_blocks)
                nb_ = np.bincount(block_d, minlength=n_blocks)
                s_xx = np.bincount(block_d, weights=x * x, minlength=n_blocks)
                s_xk = np.bincount(block_d, weights=x * k, minlength=n_blocks)
                s_kk = np.bincount(block_d, weights=k * k, minlength=n_blocks)
                t_n, t_xx, t_xk, t_kk = int(nb_.sum()), float(s_xx.sum()), float(s_xk.sum()), float(s_kk.sum())

                def _held_jk(target, sc):
                    zz = center(target[okd], grp[okd])
                    s_xz = np.bincount(block_d, weights=x * zz, minlength=n_blocks)
                    s_kz = np.bincount(block_d, weights=k * zz, minlength=n_blocks)
                    t_xz, t_kz = float(s_xz.sum()), float(s_kz.sum())

                    def _one(cnt, xx, xk, kk, xz, kz, drop_b=None):
                        if cnt < min_pairs:
                            return _NAN
                        det = xx * kk - xk * xk
                        if det > 1e-24 * max(xx * kk, 1e-300):
                            return float(sc * (kk * xz - xk * kz) / det)
                        use = np.ones(len(x), dtype=bool) if drop_b is None else (block_d != drop_b)
                        return float(sc * np.linalg.lstsq(
                            np.column_stack([x[use], k[use]]), zz[use], rcond=None)[0][0])

                    full = _one(t_n, t_xx, t_xk, t_kk, t_xz, t_kz)
                    loo = np.array([_one(t_n - int(nb_[b]), t_xx - s_xx[b], t_xk - s_xk[b], t_kk - s_kk[b],
                                         t_xz - s_xz[b], t_kz - s_kz[b], drop_b=b)
                                    for b in range(n_blocks)], dtype=float)
                    loo = loo[np.isfinite(loo)]
                    if not np.isfinite(full) or len(loo) < n_blocks // 2:
                        return _NAN, _NAN
                    return float(full), float(np.sqrt((len(loo) - 1) / len(loo) * ((loo - loo.mean()) ** 2).sum()))

                vals['var_a_sq_diff_held_fixed'] = _held_jk(diffs, -0.5)
                vals['var_a_cross_product_held_fixed'] = _held_jk(prods, 1.0)
    return _stats('held_fixed_regression', [(k, None, vals[k][0], vals[k][1]) for k in names], int(ok.sum()), extra)


def sharing_predictors(pi, predictors, family, *, strata=None, n_blocks=100, joint_coverage=0.9, min_pairs=200):
    """Standardized regressions of sharing on pair properties, one at a time and jointly.

    Everything is stratum-centered and scaled to SD 1.  `alone`: each predictor on the pairs
    that have it.  `joint`: all predictors observed in at least joint_coverage of the pairs with
    sharing, on the complete cases (tiny ridge for collinear columns).  Family-block jackknife
    SEs.  predictors: a DataFrame or dict of columns.  Returns (DataFrame with predictor,
    coverage, coef_alone, se_alone, z_alone, coef_joint, se_joint, z_joint; dict(r2_joint,
    n_joint)).  Reference: sibibd_lib.relatedness_predictors."""
    import pandas as pd
    if not isinstance(predictors, pd.DataFrame):
        predictors = pd.DataFrame(predictors)
    pi = np.asarray(pi, dtype=float)
    fam = np.asarray(family, dtype=object)
    grp = np.asarray(strata, dtype=object) if strata is not None else np.zeros(len(pi), dtype=object)
    have = np.isfinite(pi)
    rows = {}
    for col in predictors.columns:
        x = pd.to_numeric(predictors[col], errors='coerce').to_numpy(dtype=float)
        ok = have & np.isfinite(x)
        row = dict(predictor=col, coverage=float(ok.sum() / max(have.sum(), 1)), coef_alone=np.nan, se_alone=np.nan,
                   z_alone=np.nan, coef_joint=np.nan, se_joint=np.nan, z_joint=np.nan)
        if ok.sum() >= min_pairs:
            xc, yc = center(x[ok], grp[ok]), center(pi[ok], grp[ok])
            if xc.std() > 0 and yc.std() > 0:
                b, loo = slope_loo(xc / xc.std(), yc / yc.std(), np.zeros(int(ok.sum()), dtype=object),
                                   assign_blocks(fam[ok], n_blocks=n_blocks), n_blocks)
                se = jackknife_se(loo)
                row.update(coef_alone=float(b), se_alone=se, z_alone=float(b / se) if se > 0 else np.nan)
        rows[col] = row
    info = dict(r2_joint=_NAN, n_joint=0)
    cols = [c for c in predictors.columns
            if predictors[c].notna().to_numpy()[have].mean() >= joint_coverage and predictors[c].std() > 0]
    X = predictors[cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float) if cols else np.zeros((len(pi), 0))
    ok = have & np.isfinite(X).all(axis=1)
    if cols and ok.sum() >= max(min_pairs, 5 * len(cols)):
        Xc = np.column_stack([center(X[ok, j], grp[ok]) for j in range(len(cols))])
        sd = Xc.std(axis=0)
        kp = sd > 0
        Xc, used = Xc[:, kp] / sd[kp], [c for c, k in zip(cols, kp) if k]
        y = center(pi[ok], grp[ok])
        y = y / y.std()
        block = assign_blocks(fam[ok], n_blocks=n_blocks)
        k = Xc.shape[1]
        xtx, xty = np.zeros((n_blocks, k, k)), np.zeros((n_blocks, k))
        for b in range(n_blocks):
            m = block == b
            xtx[b], xty[b] = Xc[m].T @ Xc[m], Xc[m].T @ y[m]
        ridge = 1e-9 * np.eye(k)
        beta = np.linalg.solve(xtx.sum(0) + ridge, xty.sum(0))
        loo = np.array([np.linalg.solve(xtx.sum(0) - xtx[b] + ridge, xty.sum(0) - xty[b]) for b in range(n_blocks)])
        se = np.sqrt((n_blocks - 1) / n_blocks * ((loo - loo.mean(0)) ** 2).sum(0))
        for j, col in enumerate(used):
            rows[col].update(coef_joint=float(beta[j]), se_joint=float(se[j]),
                             z_joint=float(beta[j] / se[j]) if se[j] > 0 else np.nan)
        info = dict(r2_joint=float(1 - ((y - Xc @ beta) ** 2).sum() / (y ** 2).sum()), n_joint=k)
    return pd.DataFrame(list(rows.values())), info


def split_correlation(a, b, family, *, whole=None, strata=None, n_blocks=100, trim=None, min_pairs=200):
    """Correlation between sharing measured on two independently segregating genome halves
    (e.g. odd and even chromosomes), stratum-centered.  Segregation alone gives zero; a positive
    correlation measures family-level variance in sharing.

    Returns Statistics: r (jackknife SE), z, family_sd (sqrt of the covariance), share (the
    covariance over the variance of `whole`, default the mean of the halves; jackknife SE).
    trim: first drop pairs with either half beyond trim SDs of its stratum mean.  Reference:
    sibibd_lib.split_correlation."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    w = (a + b) / 2 if whole is None else np.asarray(whole, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(w)
    names = ('r', 'z', 'family_sd', 'share')
    nan_rows = [(k, None, _NAN, _NAN) for k in names]
    if ok.sum() < min_pairs:
        return _stats('split_correlation', nan_rows, int(ok.sum()))
    grp = np.asarray(strata, dtype=object) if strata is not None else np.zeros(len(a), dtype=object)
    fam = np.asarray(family, dtype=object)
    if trim is not None:
        ac, bc = center(a[ok], grp[ok]), center(b[ok], grp[ok])
        inside = (np.abs(ac) <= trim * ac.std()) & (np.abs(bc) <= trim * bc.std())
        ok[np.flatnonzero(ok)[~inside]] = False
        if ok.sum() < min_pairs:
            return _stats('split_correlation', nan_rows, int(ok.sum()))
    ac, bc, wc = center(a[ok], grp[ok]), center(b[ok], grp[ok]), center(w[ok], grp[ok])
    block = assign_blocks(fam[ok], n_blocks=n_blocks)
    sums = [np.bincount(block, weights=v, minlength=n_blocks) for v in (ac * bc, ac * ac, bc * bc, wc * wc, np.ones(len(ac)))]
    tot = [v.sum() for v in sums]
    r = tot[0] / np.sqrt(tot[1] * tot[2])
    share = tot[0] / tot[3]
    with np.errstate(invalid='ignore', divide='ignore'):
        rest = [t - v for t, v in zip(tot, sums)]
        loo_r, loo_share = rest[0] / np.sqrt(rest[1] * rest[2]), rest[0] / rest[3]
    cov = tot[0] / tot[4]
    se_r = jackknife_se(loo_r)
    rows = [('r', None, r, se_r), ('z', None, r / se_r if se_r > 0 else _NAN, _NAN),
            ('family_sd', None, float(np.sqrt(max(cov, 0.0))), _NAN), ('share', None, share, jackknife_se(loo_share))]
    return _stats('split_correlation', rows, int(ok.sum()), dict(loo_r=loo_r, loo_share=loo_share))


# ---------------------------------------------------------------------------------------------
# links between pair properties (chain_lib)
# ---------------------------------------------------------------------------------------------

def rank_link(x, y, block, n_blocks=100, min_pairs=200, group=None):
    """Spearman-type correlation of two pair properties on the pairs with both, with a
    jackknife SE.  With `group`, each property is ranked within group as a fraction and
    group-centered.  Returns (estimate, se).  Reference: chain_lib.rank_link."""
    import pandas as pd
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    group = None if group is None else np.asarray(group, dtype=object)

    def ranks(v, g):
        if g is None:
            return pd.Series(v).rank().to_numpy()
        r = pd.Series(v).groupby(g).rank(pct=True)
        return (r - r.groupby(g).transform('mean')).to_numpy()

    def stat(keep):
        ok = keep & np.isfinite(x) & np.isfinite(y)
        if ok.sum() < min_pairs:
            return _NAN
        g = None if group is None else group[ok]
        a, b = ranks(x[ok], g), ranks(y[ok], g)
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else _NAN
    return jackknife_statistic(stat, block, n_blocks)


def _flag_gap_value(flag, y, ok, min_side, hold=None):
    yes, no = ok & (flag == 1), ok & (flag == 0)
    if min(int(yes.sum()), int(no.sum())) < min_side:
        return _NAN
    if hold is None:
        return float(y[yes].mean() - y[no].mean())
    use = yes | no
    A = np.column_stack([np.ones(int(use.sum())), flag[use], hold[use]])
    return float(np.linalg.lstsq(A, y[use], rcond=None)[0][1])


def flag_gap(flag, y, block, n_blocks=100, min_side=100, hold=None):
    """Mean of y among flag = 1 pairs minus flag = 0 pairs (or, with `hold`, the flag's
    coefficient in an OLS with the held columns), jackknifed over `block`; NaN when either side
    has fewer than min_side pairs.  Returns (estimate, se).  Reference: chain_lib.flag_gap."""
    flag, y = np.asarray(flag, dtype=float), np.asarray(y, dtype=float)
    block = np.asarray(block)
    base = np.isfinite(flag) & np.isfinite(y)
    if hold is not None:
        hold = np.asarray(hold, dtype=float).reshape(len(y), -1)
        base &= np.isfinite(hold).all(axis=1)
    use = base & ((flag == 1) | (flag == 0))
    f_u, y_u = flag[use], y[use]
    blk_raw = block[use]
    if blk_raw.dtype.kind in 'iu':
        blk = np.where((blk_raw >= 0) & (blk_raw < n_blocks), blk_raw, n_blocks).astype(np.int64)
    else:
        blk = np.full(len(blk_raw), n_blocks, dtype=np.int64)
        for b in range(n_blocks):
            blk[blk_raw == b] = b
    B1 = n_blocks + 1
    is1 = f_u == 1
    n1_b = np.bincount(blk, weights=is1.astype(float), minlength=B1)
    n0_b = np.bincount(blk, weights=(~is1).astype(float), minlength=B1)
    t_n1, t_n0 = float(n1_b.sum()), float(n0_b.sum())
    if hold is None:
        y1_b = np.bincount(blk, weights=np.where(is1, y_u, 0.0), minlength=B1)
        y0_b = np.bincount(blk, weights=np.where(~is1, y_u, 0.0), minlength=B1)
        t_y1, t_y0 = float(y1_b.sum()), float(y0_b.sum())
        full = float(t_y1 / t_n1 - t_y0 / t_n0) if min(t_n1, t_n0) >= min_side else _NAN
        kn1, kn0 = t_n1 - n1_b[:n_blocks], t_n0 - n0_b[:n_blocks]
        with np.errstate(invalid='ignore', divide='ignore'):
            loo = np.where(np.minimum(kn1, kn0) >= min_side,
                           (t_y1 - y1_b[:n_blocks]) / kn1 - (t_y0 - y0_b[:n_blocks]) / kn0, _NAN)
    else:
        A = np.column_stack([np.ones(len(y_u)), f_u, hold[use]])
        G_b = _block_xtx(A, blk, B1)
        h_b = _block_xtz(A, y_u, blk, B1)
        G_tot, h_tot = G_b.sum(0), h_b.sum(0)

        def _solve_gap(G, h, c1, c0, drop_b=None):
            if min(c1, c0) < min_side:
                return _NAN
            ev = np.linalg.eigvalsh(G)
            if ev[-1] > 0 and ev[0] > 1e-12 * ev[-1]:
                try:
                    return float(np.linalg.solve(G, h)[1])
                except np.linalg.LinAlgError:
                    pass
            m_u = np.ones(len(y_u), dtype=bool) if drop_b is None else (blk != drop_b)
            return float(np.linalg.lstsq(A[m_u], y_u[m_u], rcond=None)[0][1])

        full = _solve_gap(G_tot, h_tot, t_n1, t_n0)
        loo = np.array([_solve_gap(G_tot - G_b[b], h_tot - h_b[b], t_n1 - n1_b[b], t_n0 - n0_b[b], drop_b=b)
                        for b in range(n_blocks)], dtype=float)
    loo = loo[np.isfinite(loo)]
    if not np.isfinite(full) or len(loo) < n_blocks // 2:
        return _NAN, _NAN
    return float(full), float(np.sqrt((len(loo) - 1) / len(loo) * ((loo - loo.mean()) ** 2).sum()))
