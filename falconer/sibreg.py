"""Sibling regression in memory: the full-sibling front end of `falconer.relreg`.

    from falconer import sibreg
    res = sibreg.fit(pi, y1, y2, family=sibship)              # -> relreg.RelRegResult
    res.get('var_a'), res.get('var_a', 'sq_diff'), res.get('h2'), res.get('offset', 'full_sibling')
    sibreg.placebo(pi, area_1, area_2)                         # random number per area
    sibreg.by_stratum(pi, same_area, y1, y2, family=sibship)   # same area against different area
    keep, reason = sibreg.full_sibling_rule(share_one, share_two)

The expected IBD sharing of full siblings is 1/2, but Mendelian segregation makes the realized
fraction vary between pairs (SD about 0.036).  Regressing the siblings' resemblance on
their realized sharing estimates the additive variance with no contribution from shared
environment or stratification, which only shift the intercept (Visscher et al. 2006).  The
model, the three Haseman-Elston regressions (squared-difference, squared-sum, cross-product),
the precision-weighted combination, the jackknife and its calibration are those of
`falconer.relreg`, which this module calls: `fit` is `relreg.fit` with the relationship fixed
to full siblings and the expected sharing 0.5 (so the result also reports the offset of mean
sharing from one half, a check that the measure is centered).  The companion analyses of
`relreg` are re-exported under the same names, and `by_stratum` fixes the relationship too.

Sibling-specific pieces, ported from the PI's reference package (sibrule_lib, sibibd_lib):

* `state_shares`: IBD0/IBD1/IBD2 lengths to genome fractions;
* `full_sibling_rule` (package `sibling_rule`): a two-window classifier on IBD fractions
  using the windows of Yengo et al. 2026 (cM of a 3,598 cM genome, applied as fractions).
  Expected full-sibling fractions are IBD1 = 1/2 and IBD2 = 1/4, so the first window, whose
  lower end is 5/8, can only be met by IBD1 + IBD2 (expected 3/4).  That is the default,
  one_copy='at least one'; one_copy='exactly one' applies it to IBD1 alone;
* `rule_bounds`: the windows as genome fractions;
* `king_sharing_from_counts` (package `king_from_counts`): 2 x KING-robust kinship from
  pairwise genotype counts.
"""
import numpy as np

from . import relreg
from .relreg import (REGRESSIONS, ByStratumResult, CrossResult, ModeratedResult, RelRegResult, Statistics,  # noqa: F401
                     assign_blocks, block_composite, connected_families, expected_se, fixed_effect_meta,
                     genetic_correlation, ratio_jackknife, regression_over_estimates, slope_within_and_between,
                     center, class_summary, cluster_fixed_effects, cluster_variance_of_sharing, flag_bias,
                     flag_gap, halves_by_class, halves_loo, halves_summary, held_fixed_regression,
                     jackknife_change, jackknife_cov, jackknife_se, jackknife_statistic, mean_over_traits,
                     mean_with_jackknife, pair_correlation, placebo, rank_link, sharing_by_class, sharing_gap,
                     sharing_gap_given, sharing_predictors, sharing_slope, slope_loo, split_correlation)

__all__ = [
    'RELATIONSHIP', 'EXPECTED_SHARING', 'YENGO_GENOME_CM', 'YENGO_ONE_CM', 'YENGO_TWO_CM',
    'fit', 'by_stratum', 'state_shares', 'full_sibling_rule', 'rule_bounds', 'king_sharing_from_counts',
    'RelRegResult', 'CrossResult', 'ModeratedResult', 'ByStratumResult', 'Statistics', 'REGRESSIONS',
    'genetic_correlation', 'ratio_jackknife', 'fixed_effect_meta', 'expected_se', 'connected_families',
    'regression_over_estimates', 'block_composite', 'slope_within_and_between',
    'placebo', 'class_summary', 'halves_by_class', 'cluster_fixed_effects', 'cluster_variance_of_sharing',
    'sharing_gap', 'sharing_gap_given', 'sharing_slope', 'sharing_by_class', 'sharing_predictors',
    'split_correlation', 'flag_bias', 'held_fixed_regression', 'mean_over_traits', 'mean_with_jackknife',
    'halves_summary', 'halves_loo', 'jackknife_change', 'pair_correlation', 'assign_blocks', 'center',
    'slope_loo', 'jackknife_se', 'jackknife_cov', 'jackknife_statistic', 'rank_link', 'flag_gap',
]

RELATIONSHIP = 'full_sibling'
EXPECTED_SHARING = 0.5

# Default windows of the full-sibling rule (Yengo et al. 2026), in cM of a 3,598 cM genome:
# IBD1 (read here as IBD1 + IBD2) in [2,249, 3,373] and IBD2 in [375, 2,249]
YENGO_GENOME_CM = 3598.0
YENGO_ONE_CM = (2249.0, 3373.0)
YENGO_TWO_CM = (375.0, 2249.0)


def fit(pi, y1, y2, *, expected=EXPECTED_SHARING, **options):
    """Sibling regression: `relreg.fit` with relationship='full_sibling' and expected sharing
    0.5 (see relreg.fit for the arguments; `relationship` cannot be given here).  Returns a
    relreg.RelRegResult."""
    if 'relationship' in options:
        raise ValueError('sibreg.fit fixes the relationship to full siblings: use relreg.fit for other classes')
    return relreg.fit(pi, y1, y2, relationship=RELATIONSHIP, expected=expected, **options)


def by_stratum(pi, stratum, y1, y2, family=None, *, expected=EXPECTED_SHARING, **options):
    """`relreg.by_stratum` for full siblings (all pairs, each level of `stratum` (flag = 1 and
    flag = 0 for a 0/1 flag), and every level minus the reference); see there for the
    arguments."""
    if 'relationship' in options:
        raise ValueError('sibreg.by_stratum fixes the relationship to full siblings: use relreg.by_stratum')
    return relreg.by_stratum(pi, stratum, y1, y2, family, relationship=RELATIONSHIP, expected=expected, **options)


def state_shares(cm_ibd0, cm_ibd1, cm_ibd2):
    """Convert a pair's IBD0/IBD1/IBD2 lengths (cM) to fractions of their total.

    Returns a DataFrame with columns share_none, share_one and share_two, each length divided
    by the sum of the three; a pair whose total is zero gets NaN in all three."""
    import pandas as pd
    a, b, c = (np.asarray(v, dtype=float) for v in (cm_ibd0, cm_ibd1, cm_ibd2))
    total = a + b + c
    total = np.where(total > 0, total, np.nan)
    return pd.DataFrame({'share_none': a / total, 'share_one': b / total, 'share_two': c / total})


def full_sibling_rule(share_one, share_two, *, one_cm=YENGO_ONE_CM, two_cm=YENGO_TWO_CM, genome_cm=YENGO_GENOME_CM,
                      one_copy='at least one'):
    """Classify pairs as full siblings from their IBD1 and IBD2 fractions.

    share_one, share_two: fractions from state_shares().  one_cm and two_cm are (low, high)
    windows in cM of a genome_cm-long genome; dividing by genome_cm turns them into fractions,
    so the rule is independent of the length of the map behind the input.  one_copy selects the
    quantity tested against the first window: 'at least one' (default) uses IBD1 + IBD2,
    'exactly one' uses IBD1 alone.  The output is (keep, reason): a boolean mask and, per pair,
    an empty string when kept or a short explanation otherwise; when both windows fail, the
    IBD2 explanation is the one reported.  Mirrors `sibling_rule` in the reference package."""
    if one_copy not in ('at least one', 'exactly one'):
        raise ValueError("one_copy must be 'at least one' or 'exactly one', got %r" % (one_copy,))
    s1, s2 = np.asarray(share_one, dtype=float), np.asarray(share_two, dtype=float)
    if s1.shape != s2.shape:
        raise ValueError('share_one and share_two must have the same shape')
    first = s1 + s2 if one_copy == 'at least one' else s1
    lo1, hi1 = one_cm[0] / genome_cm, one_cm[1] / genome_cm
    lo2, hi2 = two_cm[0] / genome_cm, two_cm[1] / genome_cm
    reason = np.full(len(s1), '', dtype=object)
    what = 'one copy or both' if one_copy == 'at least one' else 'exactly one copy'
    reason[first > hi1] = 'too much shared in %s' % what
    reason[first < lo1] = 'too little shared in %s' % what
    reason[s2 > hi2] = 'too much shared in both copies'
    reason[s2 < lo2] = 'too little shared in both copies'
    reason[~(np.isfinite(s1) & np.isfinite(s2))] = 'no segments'
    return reason == '', reason


def rule_bounds(one_cm=YENGO_ONE_CM, two_cm=YENGO_TWO_CM, genome_cm=YENGO_GENOME_CM):
    """Windows of full_sibling_rule() expressed as genome fractions, keyed one_low,
    one_high, two_low, two_high."""
    return dict(one_low=one_cm[0] / genome_cm, one_high=one_cm[1] / genome_cm, two_low=two_cm[0] / genome_cm,
                two_high=two_cm[1] / genome_cm)


def king_sharing_from_counts(hethet, ibs0, het_only_1, het_only_2):
    """Relatedness on the sharing scale (2 x the KING-robust kinship) from pairwise counts.

    hethet: sites heterozygous in both; ibs0: sites homozygous for opposite alleles;
    het_only_1, het_only_2: sites heterozygous in one member only.  With m the smaller of the
    two members' heterozygous-site counts, the value is 1 - (het_only_1 + het_only_2 + 4 ibs0) /
    (2 m), and NaN when m <= 0.  Pass counts already totaled over the region of interest:
    totaling counts and then dividing is stable, whereas averaging per-chromosome ratios is not
    when a member has very few heterozygous sites on some chromosome.  Mirrors
    `king_from_counts` in the reference package."""
    hethet, ibs0, h1, h2 = (np.asarray(v, dtype=float) for v in (hethet, ibs0, het_only_1, het_only_2))
    smaller = np.minimum(hethet + h1, hethet + h2)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = 2 * (0.5 - (h1 + h2 + 4 * ibs0) / (4 * smaller))
    out = np.atleast_1d(out)
    out[~(np.atleast_1d(smaller) > 0)] = np.nan
    return out
