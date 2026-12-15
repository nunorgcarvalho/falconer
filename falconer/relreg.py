r"""Relative regression in memory: the additive genetic variance from how relatives' resemblance
tracks their realized genome sharing.

    from falconer import relreg
    res = relreg.fit(pi, y1, y2, family=fam)                       # -> RelRegResult
    res.get('var_a'), res.get('var_a', 'sq_diff'), res.get('h2')
    res = relreg.fit(pi, Y1, Y2, family=fam, strata=ancestry, traits=names)    # several traits
    res = relreg.fit(pi, y1, y2, family=fam, relationship=cls,
                     expected={'full_sibling': 0.5, 'first_cousin': 0.125})    # mixed classes
    relreg.placebo(pi, area_1, area_2)                              # companion analyses (below)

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
    'RelRegResult', 'ByStratumResult', 'Statistics', 'REGRESSIONS',
    'fit', 'by_stratum', 'class_summary', 'halves_by_class', 'placebo',
    'cluster_fixed_effects', 'cluster_variance_of_sharing',
    'sharing_gap', 'sharing_gap_given', 'sharing_slope', 'sharing_by_class', 'sharing_predictors',
    'split_correlation', 'flag_bias', 'held_fixed_regression',
    'mean_over_traits', 'mean_with_jackknife', 'halves_summary', 'halves_loo', 'jackknife_change',
    'pair_correlation', 'assign_blocks', 'center', 'slope_loo', 'jackknife_se', 'jackknife_cov',
    'jackknife_statistic', 'rank_link', 'flag_gap',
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


@dataclass
class ByStratumResult(Result):
    """The result of `by_stratum`: one `fit` on all pairs (flag finite), one on pairs with
    flag = 1 and one on pairs with flag = 0, on the same jackknife blocks, and the contrast
    flag 1 minus flag 0 with a jackknife over those blocks.

    table() estimates: var_a[<stratum>:<regression>] and h2[<stratum>] for each stratum,
    difference[<regression>] (var_a, flag 1 minus flag 0) and difference_h2."""
    labels: tuple                       # names of the three fits: all, flag 1, flag 0
    fits: dict                          # {label: RelRegResult}
    traits: list
    regressions: tuple
    difference: np.ndarray              # (T, R) var_a, flag 1 minus flag 0
    difference_se: np.ndarray
    difference_h2: np.ndarray           # (T,) combined h2, flag 1 minus flag 0
    difference_h2_se: np.ndarray
    n_blocks: int
    loo_difference: np.ndarray = field(default=None, repr=False)     # (T, R, B)
    loo_difference_h2: np.ndarray = field(default=None, repr=False)  # (T, B)
    _unnamed: bool = field(default=False, repr=False)

    _dict_exclude = ('loo_difference', 'loo_difference_h2', '_unnamed')

    def _params(self):
        for t, name in enumerate(self.traits):
            tt = () if self._unnamed else (name,)
            for lab in self.labels:
                f = self.fits[lab]
                for r, reg in enumerate(self.regressions):
                    yield 'var_a', '%s:%s' % (lab, reg), tt, f.var_a[t, r], f.var_a_se[t, r]
                yield 'h2', lab, tt, f.h2[t, 3], f.h2_se[t, 3]
            for r, reg in enumerate(self.regressions):
                yield 'difference', reg, tt, self.difference[t, r], self.difference_se[t, r]
            yield 'difference_h2', None, tt, self.difference_h2[t], self.difference_h2_se[t]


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

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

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
    expd = {}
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
    fam_code = _factorize(family)[0] if family is not None else None
    unit_code = _factorize(units)[0]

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
        if n_t < max(min_pairs, 3):
            say('%s: %d pairs (fewer than %d): no estimate' % (names[t], n_t, max(min_pairs, 3)))
            continue
        a, b, p, s, blk = Y1[ok, t], Y2[ok, t], pi[ok], g[ok], block[ok]
        n_fam[t] = len(np.unique(fam_code[ok])) if fam_code is not None else 0
        n_clu[t] = len(np.unique(unit_code[ok]))
        cnt_s = np.bincount(s, minlength=S)
        st_n[t] = cnt_s
        one_pair = max(one_pair, int(((cnt_s > 0) & (cnt_s < 2)).sum()))
        if not np.isfinite(scale[t]):
            say('%s: no variation: no estimate' % names[t])
            continue
        x = _center_codes(p, s, S)
        if not np.any(x * x > 0):
            say('%s: sharing does not vary within any stratum on the pairs with this trait: no estimate' % names[t])
            continue
        used[:, t] = ok
        zs = [(a - b) ** 2, (a + b) ** 2, a * b]
        slopes, loos = [], []
        for z in zs:
            sl, lo = _slope_loo_centered(x, _center_codes(z, s, S), blk, B)
            slopes.append(sl)
            loos.append(lo)
        vd, vs, vc = -slopes[0] / 2, slopes[1] / 2, slopes[2]
        ld, ls, lc = -loos[0] / 2, loos[1] / 2, loos[2]
        jd, js = jackknife_se(ld) ** 2, jackknife_se(ls) ** 2
        w = js / (js + jd) if js + jd > 0 else 0.5
        lcomb = w * ld + (1 - w) * ls
        var_a[t] = [vd, vs, vc, w * vd + (1 - w) * vs]
        L = np.column_stack([ld, ls, lc, lcomb])
        loo_va[t] = L.T
        var_a_se[t] = _jk_cols(L)
        var_a_cov[t] = jackknife_cov(L)
        out['weight'][t] = w
        out['sd_pi'][t] = float(x.std())
        # per stratum and block sums
        idx = s * B + blk
        SB = S * B

        def sb(v):
            return np.bincount(idx, weights=v, minlength=SB).reshape(S, B)
        nsb = np.bincount(idx, minlength=SB).reshape(S, B).astype(float)
        n_s = nsb.sum(axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            n_loo = n_s[:, None] - nsb
            psb = sb(p)
            mean_pi_s = psb.sum(axis=1) / n_s
            loo_mpi = (psb.sum(axis=1)[:, None] - psb) / n_loo
            st_mean[t] = mean_pi_s
            st_sd[t] = np.sqrt(np.bincount(s, weights=(p - mean_pi_s[s]) ** 2, minlength=S) / n_s)
            for r, z in enumerate(zs):
                zsb = sb(z)
                mz = zsb.sum(axis=1) / n_s
                lz = (zsb.sum(axis=1)[:, None] - zsb) / n_loo
                icpt[t, r], loo_ic[t, r] = mz, lz
                icpt_se[t, r] = [jackknife_se(row) for row in lz]
                sl = slopes[r]
                icpt0[t, r] = mz - sl * mean_pi_s
                l0 = lz - loos[r][None, :] * loo_mpi
                icpt0_se[t, r] = [jackknife_se(row) for row in l0]
            # variance over members, pooled within strata, and its leave-one-block-out values
            ysb, y2sb = sb(a + b), sb(a * a + b * b)
            mem = 2 * nsb

            def pooled(Ys, Y2s, Ms):
                return np.where(Ms > 0, Y2s - Ys ** 2 / np.where(Ms > 0, Ms, 1), 0.0).sum(axis=0) / Ms.sum(axis=0)
            vp = float(pooled(ysb.sum(axis=1), y2sb.sum(axis=1), mem.sum(axis=1)))
            lvp = pooled(ysb.sum(axis=1)[:, None] - ysb, y2sb.sum(axis=1)[:, None] - y2sb, mem.sum(axis=1)[:, None] - mem)
            out['var_p'][t], loo_vp[t] = vp, lvp
            out['var_p_se'][t] = jackknife_se(lvp)
            h2[t] = var_a[t] / vp
            loo_h2[t] = L.T / lvp[None, :]
            h2_se[t] = _jk_cols(loo_h2[t].T)
        # correlation between the members, each pair entered both ways
        r_full, r_loo = _pair_corr_sums(a, b, blk, B)
        out['pair_r'][t], loo_r[t] = r_full, r_loo
        out['pair_r_se'][t] = jackknife_se(r_loo)
        n_bu[t] = int((np.bincount(blk, minlength=B) > 0).sum())

    if one_pair:
        say('strata with a single pair contribute nothing to the slopes (up to %d per trait)' % one_pair)
    with np.errstate(invalid='ignore'):
        cov_traits = jackknife_cov(loo_va[:, 3, :].T) if T else np.zeros((0, 0))
        cov_traits_h2 = jackknife_cov(loo_h2[:, 3, :].T) if T else np.zeros((0, 0))

    res = RelRegResult(
        traits=names, regressions=REGRESSIONS, strata=s_labels, n_blocks=int(B), block_method=method,
        standardize=bool(standardize), scale=scale, n_pairs=n_pairs, n_families=n_fam, n_clusters=n_clu,
        n_blocks_used=n_bu, var_a=var_a, var_a_se=var_a_se, var_a_cov=var_a_cov, weight=out['weight'],
        var_p=out['var_p'], var_p_se=out['var_p_se'], h2=h2, h2_se=h2_se, cov_traits=cov_traits,
        cov_traits_h2=cov_traits_h2, pair_r=out['pair_r'], pair_r_se=out['pair_r_se'], sd_pi=out['sd_pi'],
        intercept=icpt, intercept_se=icpt_se, intercept_at_zero=icpt0, intercept_at_zero_se=icpt0_se,
        stratum_n=st_n, stratum_mean_pi=st_mean, stratum_sd_pi=st_sd,
        loo_var_a=loo_va, loo_var_p=loo_vp, loo_h2=loo_h2, loo_pair_r=loo_r, loo_intercept=loo_ic,
        block=block, pairs_used=used, _unnamed=unnamed, messages=msgs,
        diagnostics=dict(n_input_pairs=int(n), n_strata=int(S), min_pairs=min_pairs))
    if rel_arr is not None:
        res.relationship = c_names
        res.expected = {c: expd[c] for c in c_names if c in expd}
        (res.class_n, res.class_mean_pi, res.class_mean_pi_se, res.class_sd_pi, res.class_offset,
         res.class_offset_se, res.loo_class_mean_pi) = cls
    say('relative regression: %d pairs, %d strata, %d traits; jackknife over %d blocks (%s) of %s'
        % (int(valid.sum()), S, T, B, method, 'clusters' if cluster is not None else
           ('families' if family is not None else 'pairs')))
    if rel_arr is not None:
        for c, lab in enumerate(c_names):
            say('  %-20s %7d pairs  mean sharing %.4f (SD %.4f)%s'
                % (lab, res.class_n[c], res.class_mean_pi[c], res.class_sd_pi[c],
                   '' if not np.isfinite(res.class_offset[c]) else
                   ', %+.4f (se %.2g) from the expected %.4g' % (res.class_offset[c], res.class_offset_se[c], expd[lab])))
    for t in range(T):
        say('  %s: %d pairs, %d families, %d blocks with pairs' % (names[t], n_pairs[t], n_fam[t], n_bu[t]))
    for e in res.table():
        if e.param in ('var_a', 'var_p', 'h2'):
            say('  %-34s %12.6g  (se %.4g)' % (e.name, e.estimate, e.se))
    res.timing = dict(total=time.time() - t_start)
    return res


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
# fits on subsets: by stratum, by class of trait, across traits
# ---------------------------------------------------------------------------------------------

def by_stratum(pi, flag, y1, y2, family=None, *, strata=None, cluster=None, blocks='hash', n_blocks=None,
               standardize=False, min_pairs=200, labels=('all pairs', 'flag 1', 'flag 0'), **options):
    """`fit` on all pairs with a finite flag, on flag = 1 pairs and on flag = 0 pairs, plus the
    flag 1 minus flag 0 contrast for every regression and for h2, jackknifed over the same
    blocks (assigned once on the whole pair list).

    standardize=True scales the traits once on all pairs, so the three fits share units.  Other
    options (relationship, expected, traits, log) go to `fit`.  Returns a ByStratumResult.
    Reference: zipmech_lib.trait_by_stratum (there the strata are same / different zip code)."""
    pi = np.asarray(pi, dtype=float)
    n = len(pi)
    flag = np.asarray(flag, dtype=float)
    if flag.shape != (n,):
        raise ValueError('flag must have one value per pair (%d), got shape %s' % (n, flag.shape))
    if len(labels) != 3 or len(set(labels)) != 3:
        raise ValueError('labels must name the three fits (all, flag 1, flag 0)')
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
        Y1, Y2, scale = _standardize(Y1, Y2, valid & np.isfinite(flag), g, S)
    masks = {labels[0]: np.isfinite(flag), labels[1]: flag == 1, labels[2]: flag == 0}
    fits = {}
    for lab, m in masks.items():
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
    f1, f0 = fits[labels[1]], fits[labels[2]]
    ld = f1.loo_var_a - f0.loo_var_a
    lh = f1.loo_h2[:, 3, :] - f0.loo_h2[:, 3, :]
    T = f1.var_a.shape[0]
    d_se = np.full((T, 4), _NAN)
    dh_se = np.full(T, _NAN)
    for t in range(T):
        for r in range(4):
            if np.isfinite(ld[t, r]).all():
                d_se[t, r] = jackknife_se(ld[t, r])
        if np.isfinite(lh[t]).all():
            dh_se[t] = jackknife_se(lh[t])
    msgs = []
    for lab in labels:
        msgs += ['[%s] %s' % (lab, m) for m in fits[lab].messages]
    return ByStratumResult(labels=tuple(labels), fits=fits, traits=list(f1.traits), regressions=REGRESSIONS,
                           difference=f1.var_a - f0.var_a, difference_se=d_se,
                           difference_h2=f1.h2[:, 3] - f0.h2[:, 3], difference_h2_se=dh_se, n_blocks=B,
                           loo_difference=ld, loo_difference_h2=lh, _unnamed=f1._unnamed, messages=msgs)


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
    flag = 1 fit and in the flag = 0 fit, and their difference; SEs from the block-wise mean of
    the traits' leave-one-block-out arrays.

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
        lab1, lab0 = f.labels[1], f.labels[2]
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

    def stats(keep):
        xk, zk, ck = x[keep], z[keep], code[keep]
        xx = float(((xk - xk.mean()) ** 2).sum())
        if len(xk) < min_pairs or xx <= 0:
            return np.full(4, np.nan)
        plain = float(((xk - xk.mean()) * (zk - zk.mean())).sum() / xx)
        n = np.bincount(ck, minlength=code.max() + 1).astype(float)
        mx, mz = (np.bincount(ck, weights=v, minlength=code.max() + 1) / np.where(n > 0, n, 1.0) for v in (xk, zk))
        xi, zi = xk - mx[ck], zk - mz[ck]
        inside = float((xi * zi).sum() / (xi ** 2).sum()) if (xi ** 2).sum() > 0 else _NAN
        bx, bz = mx - xk.mean(), mz - zk.mean()
        across = float((n * bx * bz).sum() / (n * bx ** 2).sum()) if (n * bx ** 2).sum() > 0 else _NAN
        return np.array([plain, inside, across, inside - plain])

    full = stats(np.ones(len(x), dtype=bool))
    zip_block = assign_blocks(zc, n_blocks=n_blocks)
    loo = np.array([stats(zip_block != b) for b in range(n_blocks)])
    rows = []
    for k, name in enumerate(_FIXED_NAMES):
        fin = np.isfinite(loo[:, k])
        rows.append((name, None, full[k], jackknife_se(loo[fin, k]) if fin.sum() > n_blocks // 2 else _NAN))
    fam_block = assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks)
    loo_f = np.array([stats(fam_block != b)[0] for b in range(n_blocks)])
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

    def stats(keep):
        xx = float((x[keep] ** 2).sum())
        if xx <= 0:
            return np.full(len(_BIAS_NAMES), np.nan)
        gamma, pooled = float((x[keep] * s[keep]).sum() / xx), float((x[keep] * z[keep]).sum() / xx)
        adjusted, delta = (float(v) for v in np.linalg.lstsq(np.column_stack([x[keep], s[keep]]), z[keep], rcond=None)[0])
        within = []
        for which in (kind, ~kind):
            use = keep & which
            v = float((xw[use] ** 2).sum())
            within.append(float((xw[use] * zw[use]).sum() / v) if use.sum() >= min_pairs and v > 0 else _NAN)
        return np.array([gamma, delta, gamma * delta, pooled, adjusted, within[0], within[1], within[0] - within[1]])

    full = stats(np.ones(len(x), dtype=bool))
    loo = np.array([stats(block != b) for b in range(n_blocks)])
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

                def held(target, sc):
                    zz = center(target[okd], grp[okd])
                    return lambda use: (float(sc * np.linalg.lstsq(np.column_stack([x[use], k[use]]), zz[use], rcond=None)[0][0])
                                        if use.sum() >= min_pairs else _NAN)
                vals['var_a_sq_diff_held_fixed'] = jackknife_statistic(held(diffs, -0.5), block_d, n_blocks)
                vals['var_a_cross_product_held_fixed'] = jackknife_statistic(held(prods, 1.0), block_d, n_blocks)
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
    base = np.isfinite(flag) & np.isfinite(y)
    if hold is not None:
        hold = np.asarray(hold, dtype=float).reshape(len(y), -1)
        base &= np.isfinite(hold).all(axis=1)
    return jackknife_statistic(lambda keep: _flag_gap_value(flag, y, keep & base, min_side, hold), block, n_blocks)
