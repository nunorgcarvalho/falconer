r"""RDR-IBD fits on haplotype-class pair tables: the two estimators of design D-0190.

    from falconer import rdr_ibd
    res = rdr_ibd.fit_classes(table, y, coverage=cov, sibship=sib,
                              calibration=L)                      # -> ClassFitResult
    res.get('var', 'o'), res.get('var', 'op'), res.get('var', 'p'), res.get('theta', 'TT')
    res = rdr_ibd.fit_contrast(table, y, coverage=cov, sibship=sib, family=fam)
    res.get('var', 'op'), res.get('contrast')                       # -> ContrastResult
    vp = rdr.fit(sparse_R, y, method='he', groups=fam, blocks='hash')   # filled matrices, same blocks
    rr = rdr_ibd.direct_population_correlation(res, vp)              # -> CorrelationResult
    rdr_ibd.theta_from_v(0.4, 0.1, 0.2), rdr_ibd.v_from_theta(theta)

Names (D-0181): RDR-IBD is relatedness disequilibrium regression on relationship matrices built
from IBD segments; RDR-IBS (`falconer.grm.rdr`) on genotype cross products.  The filled
matrices R_oo, R_pp, R_op of RDR-IBD are fitted by `falconer.rdr.fit` (dense: REML or HE;
scipy.sparse: HE through `falconer.he.fit_pairs`).  This module holds the two estimators that
work on the haplotype classes directly.

Scale and constants
-------------------
For a genotyped person i, T_i are the two haplotypes i carries (transmitted to i by its
parents) and U_i the two parental haplotypes i did not receive (untransmitted).  For a pair
(i, x) and sets of haplotypes A, B, D_AB is the sum over the haplotype pairs (h in A, h' in
B) of the share of the (unmasked) genome on which h and h' are IBD; so D_{T_i T_x} = 4 K_ix
and 2 K = D_TT / 2 is RDR's R_oo.  In Young et al.'s model, in falconer.grm.rdr's scale
(each matrix with unit diagonal; v_op = 2 Cov(g_o, g_par)),

    Cov(y_i, y_x) = theta_TT D_TT + theta_x (D_UT + D_TU) + theta_UU D_UU,
    theta_TT = (2 v_o + 2 v_op + v_p) / 4,  theta_x = (v_op + v_p) / 4,  theta_UU = v_p / 4,

and back, v_o = 2 theta_TT - 4 theta_x + 2 theta_UU, v_op = 4 (theta_x - theta_UU),
v_p = 4 theta_UU (`theta_from_v`, `v_from_theta`).  With per-allele direct and parental
effects beta, gamma and c = M p (1 - p): v_o = 2 c beta^2, v_op = 4 c beta gamma,
v_p = 4 c gamma^2, so theta_TT = c (beta + gamma)^2, theta_x = c gamma (beta + gamma),
theta_UU = c gamma^2.  Young's centered matrices are the classes centered by 4 K0 and scaled
by 1 / (1 - K0); the fits keep the projection on the covariates (with their intercept)
exactly, which absorbs a covariance shift common to all pairs and so the centering, and `k0=`
applies the scale (estimates times 1 - K0).

The pair table
--------------
A mapping (dict or pandas DataFrame) with one row per unordered pair (i != x, no pair twice);
pairs it does not list have every value 0:

    i, x      row indices into y
    D_TT      IBD of i's two haplotypes with x's two, whole (unmasked) genome
    D_UT      IBD of U_i with T_x, on the stretches where U_i is covered (each of i's two
              parental sides on its own covered stretches); 0 where nothing is covered
    D_TU      IBD of T_i with U_x, on x's covered stretches
    D_UU      IBD of U_i with U_x, on the stretches covered for both
    C_i       the Mendelian contrast from i's side: summed over i's two parental sides, on the
              stretches where that side's untransmitted haplotype is covered,
              IBD(T_i^side, T_x) - IBD(U_i^side, T_x)  (T_x: both of x's haplotypes)
    C_x       the same from x's side, with T_i

all as shares of the unmasked genome length (cM / L), summed over haplotype pairs.  Person-level
inputs come separately: `coverage` (n,), the covered share of each person's two untransmitted
haplotypes (mean over the two parental sides; 1 for a person with both parents genotyped, 0
for a singleton), and `sibship` (n,), the full-sibling group (the same two parents).  The
coverage is the caller's choice of definition; by default it should be the **certain**
coverage counted on the parental sum (`rdr_ibd_grm.PairSums.people()['coverage_certain']`:
the share of the two untransmitted alleles per position whose covered status is known, e.g.
from siblings or a genotyped parent, a stretch with exactly one covered counting half).  A
diffuse posterior coverage (an aunt or a cousin: about 1/2 everywhere) can be passed instead.  Here it only picks the side of each pair in fit_contrast and the set
of pairs (coverage >= min_coverage); it does not enter the regressors.

Estimator 1: free coefficients on the observed classes (`fit_classes`)
-------------------------------------------------------------------
`falconer.he.fit_pairs` fits the class columns (default D_TT, D_UT, D_TU, D_UU) with free
coefficients b (Haseman-Elston moment equations, as `falconer.he.fit`), plus any extra
components, over the pairs with at least one focal member (coverage >= min_coverage, D-0190
(2); default 0.5).  By default the pairs within a sibship are left out: their classes relate
to the unobserved parts differently from unrelated pairs, so one calibration does not fit
both, and sibling regression uses them for v_o (exclude_within=False keeps them, with a
full-sibling indicator for shared sibling environment).  The unobserved parts of the classes
are not regressors: they enter through a **calibration**, the map L with b = L theta.  theta is
the least-squares solution theta = (L'L)^-1 L' b (combine='ols', the default) or the generalized
one (L' S_b^-1 L)^-1 L' S_b^-1 b, S_b the covariance of b (combine='gls'); with three columns it
is L^-1 b either way.  The default L (no calibration given) is the identity map of fully
observed classes (D_TT -> theta_TT, D_UT and D_TU -> theta_x, D_UU -> theta_UU), right when
every pair in the set is fully covered, and the map of the mean fill.  With partial coverage
pass the calibrated fill, `falconer.rdr_ibd_grm.class_map(table, calibrate_fill(ps), coverage)`
(a ClassMap): fit_classes then builds the **HE-weighted map** from its own moment equations,
L_HE = the class block of M^-1 T, T_ak = tr(P A_a P S_k^fill), over every fitted column (the
extra components included), so that b = L theta holds for this estimator's projection, set of
pairs and weights ([M52-design]'s ruling; `rdr_ibd_grm` module notes, The class map).  With
grm= (a SNP relationship matrix of the people) the **threshold term** is added:
L = (1 + lam) L_HE + q [1, 2, 1], q = the class block of M^-1 z, z_a = tr(P A_a P Z),
Z = 2 grm - (1 + lam) D_TT, for the IBD below the caller's threshold, which the phenotype
follows and the calls miss (design section 15).  The short IBD of a haplotype pair is modeled
as s = s_bar(rho) + lam (b - b_bar) + noise, b its long IBD: lam is the slope of the short IBD on
the long, measured as kappa_ibs over the pairs whose chosen side is covered by full siblings only
(`linkage_kappa`); fit_classes(lam=(value, se)) propagates its SE (lam = 0 gives
L_HE + q [1, 2, 1] with Z = 2 grm - D_TT).  The common factor 1 + lam on L_HE is the same
linkage correction that divides the contrast by 1 + kappa_ibs.  Assumptions: the calibrated fill
is the conditional expectation of the true sums given the pair's pooled observed rate (all
haplotype pairs of two families exchangeable, D_UU with its own slope); the rest of the short IBD
is the same for all haplotype pairs of a pair of families (transmitted or not; true in
expectation by Mendelian exchange, the data only show it for T-T); one lam for every kind of
haplotype pair (T-T, T-U, U-U); SNP relatedness measures all IBD with slope 1.  The map's own
uncertainty (the pairs, the calibration, q) is propagated by recomputing it in every jackknife
block (map_se=True), and lam's by the delta method.  Banded
columns (`rdr_ibd_grm.coverage_bands`, `banded_table`) need nothing more: the HE map has one row
per column.  A fixed L can still be given, with `calibration_loo` (B, C, 3) its delete-one-block
values on the same blocks (then se='jackknife').  The overidentification statistic
(b - L theta_GLS)' S_b^-1 (b - L theta_GLS) ~ chi2(C - 3) tests the map (Hansen's J, on the
GLS residual whatever `combine` is: the OLS residual weighted by S_b^-1 is not chi2).

`constrained_vp` takes v_o and v_op from the contrast (estimator 2), which needs neither the fill
nor the threshold term, and solves the class fit's three equations theta_hat = V_TO_THETA v for
v_p alone (least squares, OLS weights by default; GLS weights only from a covariance not
estimated from the phenotype being fitted, `constrained_weights`, since own-phenotype weights
correlate with the moments' errors and bias v_p); the two spare equations check the map.  Its SE carries the plugged-in values' uncertainty and their
covariance with the class fit (joint jackknife).  It always reports the overidentification
statistic on the class coefficients, Delta' Omega^-1 Delta ~ chi2(C - 1) with
Delta = b - L theta(v_o, v_op, v_p_GLS): the direct test of the map, with Omega best taken from
other phenotypes too (overid_cov=; the fitted phenotype's own Omega came out too large).

Calibration (tests/api/_rdr_ibd_sim.py, unlinked loci, one deme, coverage about 0.5 from
siblings, n about 1500, v = (0.4, 0.1, 0.15), 200 phenotypes over 10 structures): with the
identity calibration on the observed classes, sibships left out, v_o, v_op, v_p unbiased
(|z| <= 1.0) with sandwich SE/SD 1.12, 1.11, 0.99; keeping the sibships (with the sibling
component) also unbiased here, SD about 9% smaller for v_p; GLS and OLS agree (|z| <= 0.7,
same SE/SD), hence OLS by default.

var_e = var_e(fit) + sum_c b_c mean(diag_c) - (v_o + v_op + v_p): the modeled self-variance
not taken by v_o, v_op, v_p and the extras (diag_c the self-values of the class columns,
`diag=`, default D_TT 2, D_UT 0, D_TU 0, D_UU 2; with the identity calibration it is the fit's
own error variance).

Estimator 2: the Mendelian contrast (`fit_contrast`)
----------------------------------------------------
On i's covered stretches, which parental haplotype i received is a coin toss independent of x
and of anything families share, so the contrast C_i is uncorrelated with the sums and with
stratification.  The slope of y_i y_x on C_i / 2, over pairs in different families, is
theta_TT - theta_x = (2 v_o + v_op) / 4 (design section 10), up to two second-order terms
that vanish for unrelated families: segments of i's parental haplotype with both of x's
haplotypes at one position (x's parent autozygous, or assortative mating), and relatives
whose parents share both haplotypes (IBD2, e.g. cousins): there the slope is
theta_TT - 2 theta_x + theta_UU.  So pairs within a family (`family=`, default the
sibship; pass extended-family labels to drop cousins too) are left out.  With an RDR-IBD
table (`falconer.rdr_ibd_grm.PairSums.table`), the pairs related inside a traced window
(column `window` above `max_window`, default 0) are left out too, in both estimators: that
drops cousins and the like without family labels, which in a closed population merge into one
component.  A family labelling whose largest component holds more than 5% of the people is
replaced by the sibships as jackknife units.

**One side per pair.**  When both members are covered, the two contrasts C_i and C_x share
the term in which both transmissions matter, and their average (or a joint fit) does not have
slope theta_TT - theta_x (one segment per position: 4/3 of it for the average).  Each pair
therefore uses one side: the member with the larger `coverage` (ties: i).  Coverage depends
on the siblings' transmissions, not on the member's own, so the choice does not bias the
slope.

v_o comes from sibling regression (`falconer.sibreg.fit` on the full-sibling pairs of the
table with pi = D_TT / 2, its `sib_regression` estimate, default 'combined'), then
v_op = 4 slope - 2 v_o.  Both fits use hash blocks of the `family` labels
(`relreg.assign_blocks`), so their delete-one-block values line up; the standard error of
v_op is the jackknife over the joint values (se='jackknife'), or with se='sandwich' the
slope's sandwich variance plus the jackknife variance of v_o and their jackknife
covariance.  v_p is not identified here (design: from the filled-matrix fit given these).

Shared jackknife blocks and derived quantities
----------------------------------------------
Every fit here (and `falconer.he.fit_pairs`, `falconer.sibreg.fit`, and `falconer.rdr.fit` with
sparse matrices through fit_pairs) can use one set of family jackknife blocks: hash blocks of
the same family labels (`relreg.assign_blocks`, groups=family, blocks='hash', the same
n_blocks).  Their delete-one-block values then line up, and a derived quantity is recomputed
in each replicate, as `falconer.relreg.pool` does for pooled estimates.
`direct_population_correlation` does this for the correlation of direct and population effects
(design section 10.1).

Caveats
-------
* Linkage across a coverage boundary: a segment of x with i's parent that runs from a covered
  into an uncovered stretch can keep its transmission on both sides, so the uncovered parts of
  D_TT and D_UT move with C_i.  At a covered position write the parent's two haplotypes H1
  (transmitted) and H2, A and B their IBD with T_x, and e = +-1 the coin toss; then C_i holds
  e (A - B) on covered positions, S_TT holds (A + B) / 2 + e (A - B) / 2 and S_UT
  (A + B) / 2 - e (A - B) / 2.  So Cov(S_TT, C) = (1 + kappa) Var(C), and the slope is
  (theta_TT - theta_x) (1 + kappa) + delta (theta_x - theta_UU), where delta Var(C) =
  Cov(D_TU, C) = -Cov(D_UU, C) comes from IBD between x's transmitted and untransmitted
  haplotypes at one position (x's parents related to each other; zero in an outbred sample;
  delta (theta_x - theta_UU) = delta v_op / 4).  ([M52-design]) e holds beyond a boundary made by
  a crossover in the carrier's lineage, but flips beyond one made by the proband's own gamete,
  so a boundary's sign depends on what covers the side (full siblings: both kinds equally).
  The kappa that matters is the slope of the IBD that drives the phenotype, which is all IBD,
  not the called segments.
  - kappa_obs = Cov(D_TT, C) / Var(C) - 1 from the called D_TT (`ContrastResult.kappa`,
    always reported).
  - kappa_ibs = Cov(2 R^IBS_oo, C) / Var(C) - 1 from SNP relatedness (fit_contrast(grm=)),
    whose noise is independent of C.
  With a grm, the estimates are divided by 1 + kappa_ibs by default (linkage='auto').
  Phenotype-free check (popstatgensim validation cohort, 3,000 people, 4 cM calls, default
  sample, delete-one-block SEs): slopes on C of the all-IBD true D_TT 1.035 (0.006), of the
  called D_TT (1 + kappa_obs) 1.019 (0.004) and of 2 R^IBS_oo (1 + kappa_ibs) 1.029 (0.006),
  which is exactly the slope of the SNP class sum the phenotypes follow.  The all-IBD slope
  minus the called one was +0.016 (0.002), and with the chosen side covered by full siblings
  only the all-IBD slope was still 1.028 (0.007).  The short IBD (below the threshold) of the
  transmitted and untransmitted haplotypes with x follows their long IBD, so it adds to the
  linkage term.  kappa_obs therefore understates the correction, and the uncorrected and
  kappa_obs versions (`ContrastResult.versions`, reported either way) are NOT a bracket of the
  truth.  With SNP classes as the truth the implied contrast error was +0.044 uncorrected,
  +0.025 with kappa_obs and +0.016 with kappa_ibs.  Over 20 such cohorts (mean, SE over
  cohorts; all-IBD D_TT among the genotyped only): slopes 1.026 (0.001) all-IBD, 1.015 (0.001)
  called, 1.020 (0.001) for 2 R^IBS_oo, and 1.019 (0.001) for 2 R^IBS_oo with sibling-only
  coverage; implied contrast error +0.029 (0.002) uncorrected, +0.015 (0.002) with kappa_obs,
  +0.010 (0.001) with kappa_ibs.  The rest is the delta term, the same in every focal sample;
  kappa_ibs also removed most of the gap between the samples.  Where only IBD
  exists, read the uncorrected and kappa_obs versions as both too high.  The simulations in
  tests/api treat loci as unlinked (kappa about 0).
* The jackknife of a pair statistic tends to overstate the SE where pair-level noise
  dominates; the Gaussian sandwich does not (see falconer.he_pairs) when the covariance model
  is right.  In the validation without population structure the contrast's sandwich SE was
  calibrated (SD/SE 0.95 to 1.02 for the contrast, 1.01 to 1.03 for v_op) and the joint
  jackknife 25 to 30% too large (before the pair-robust correction of he_pairs' jackknife).
* **fit_classes' map.**  The averaged map that `rdr_ibd_grm.class_map` gave before (the pairs'
  mean fill slopes on every row) biased v_op upward: validation (20 cohorts, default sample, no
  environment by deme) v_o -0.054 (0.010), v_op +0.150 (0.015), with v_p right by accident
  (+0.014), the threshold bias landing in v_p alone.  The HE map L_HE corrects the coverage part
  and the threshold term q [1, 2, 1] the threshold part (HE-exact phenotype-free emulation on
  one cohort: all-sharing truth, L_HE alone (+0.031, -0.088, +0.239)).  On the same 20 cohorts
  and phenotypes, errors of (v_o, v_op, v_p) (mean, SE over cohorts): L_HE (+0.020 (0.011),
  -0.082 (0.020), +0.229 (0.028)); L_HE + q (+0.012 (0.010), -0.057 (0.020), +0.032 (0.023));
  (1 + lam) L_HE + q' with lam from sibling-only coverage (+0.019 (0.010), -0.059 (0.019),
  +0.030 (0.023)).  What is left in v_op is the coverage fill's: with the true 4 cM sums as the
  truth (no short IBD) the emulation still gave v_op -0.035 for L_HE.  `constrained_vp` takes
  v_op from the contrast (+0.005 (0.021) with kappa_ibs); its v_p was -0.071 (0.021) with GLS
  weights and -0.016 (0.023) with combine='ols'.  With an environment shared by a deme every
  class-fit version is far off (Population structure, below).
  The class fit keeps the calibrated fill at its 5 cM hold-out blocks, and its v_op of about
  -0.06 is a known bias of that fill: read v_op from `fit_contrast`, not from fit_classes.  The
  block length is not a tuning knob (tau2 falls steadily with longer blocks, with no plateau,
  and the D_UU own loading stays about 0.11 too low at every length).  A coverage-masked fill
  (hiding the coverage of covered sides to learn the hidden parts) was tried and dropped:
  coverage is not missing at random, and sides with genotyped relatives carry far more hidden
  IBD than truly uncovered ones.
* **Population structure: neither SE is calibrated.**  An environment shared by a deme (or a
  region) correlates the pair products of people in different families and blocks, which the
  pair sandwich does not model and a jackknife over family blocks does not see.  With an
  environment-by-deme variance of 0.1 (4 demes) the contrast's sandwich SE was about 30% too
  small (SD/SE 0.68 to 0.72 over the three samples) and the joint jackknife (before the
  pair-robust correction) about 10% too large (1.10).  The other fits move the same way in
  the same runs (SD/SE for v_p: fit_classes' jackknife 1.26 to 0.87, the filled-matrix fit
  0.87 to 0.53), and under a geographic environment the sandwich can be several times too
  small (falconer.he_pairs; a delete-region jackknife closed only part of the gap there).  The
  defaults are unchanged (fit_contrast: se='jackknife'; fit_classes: 'sandwich'); with
  structure in the sample, read either SE as a lower bound and calibrate by simulation.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .results import Result

__all__ = ['ClassFitResult', 'ContrastResult', 'CorrelationResult', 'ConstrainedResult', 'fit_classes',
           'fit_contrast', 'constrained_vp', 'constrained_weights', 'linkage_kappa',
           'direct_population_correlation', 'theta_from_v', 'v_from_theta',
           'THETA_TO_V', 'V_TO_THETA', 'CLASS_COLUMNS', 'CONTRAST_COLUMNS', 'IDENTITY_CALIBRATION']

THETA_NAMES = ('TT', 'x', 'UU')
V_NAMES = ('o', 'op', 'p')
# v = THETA_TO_V @ theta and theta = V_TO_THETA @ v, v = (v_o, v_op, v_p), theta = (TT, x, UU)
THETA_TO_V = np.array([[2.0, -4.0, 2.0], [0.0, 4.0, -4.0], [0.0, 0.0, 4.0]])
V_TO_THETA = np.array([[0.5, 0.5, 0.25], [0.0, 0.25, 0.25], [0.0, 0.0, 0.25]])
CLASS_COLUMNS = ('D_TT', 'D_UT', 'D_TU', 'D_UU')
CONTRAST_COLUMNS = ('C_i', 'C_x')
# the calibration of fully observed classes: rows D_TT, D_UT, D_TU, D_UU; columns theta TT, x, UU
IDENTITY_CALIBRATION = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
_SELF_VALUE = {'D_TT': 2.0, 'D_UT': 0.0, 'D_TU': 0.0, 'D_UU': 2.0}


def theta_from_v(v_o, v_op, v_p):
    """(theta_TT, theta_x, theta_UU) of the variance components (v_o, v_op, v_p)."""
    return V_TO_THETA @ np.array([v_o, v_op, v_p], dtype=np.float64)


def v_from_theta(theta):
    """(v_o, v_op, v_p) of the class coefficients (theta_TT, theta_x, theta_UU)."""
    return THETA_TO_V @ np.asarray(theta, dtype=np.float64)


def _col(table, name, required=True):
    try:
        v = table[name]
    except (KeyError, IndexError):
        if required:
            raise ValueError('the pair table has no column %r' % name)
        return None
    return np.asarray(v)


def _person(v, n, what, dtype=None):
    if v is None:
        return None
    a = np.asarray(v) if dtype is None else np.asarray(v, dtype=dtype)
    if a.shape != (n,):
        raise ValueError('%s must have one entry per individual (%d), got shape %s' % (what, n, a.shape))
    return a


def _residuals(y, X, add_intercept):
    """r = y residualized on [1, X] over the individuals with y and X observed (NaN elsewhere),
    as he_pairs.fit_pairs does; y (n,) or (n, T) with one missingness pattern."""
    from scipy.linalg import qr
    n = y.shape[0]
    Xm = np.zeros((n, 0)) if X is None else np.asarray(X, dtype=np.float64).reshape(n, -1)
    if add_intercept:
        Xm = np.column_stack([np.ones(n), Xm])
    ok = np.isfinite(y if y.ndim == 1 else y[:, 0]) & np.all(np.isfinite(Xm), axis=1)
    r = np.full(y.shape, np.nan)
    if Xm.shape[1]:
        Q, R, piv = qr(Xm[ok], mode='economic', pivoting=True)
        d = np.abs(np.diag(R))
        rank = int(np.sum(d > 1e-5 * d[0])) if len(d) else 0
        Q = Q[:, :rank]
        r[ok] = y[ok] - Q @ (Q.T @ y[ok])
    else:
        r[ok] = y[ok]
    return r


def _phenotypes(y):
    """y as (n,) or (n, T) floats."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        if y.shape[1] == 0:
            raise ValueError('y has no phenotype column')
        return y
    return y.reshape(-1)


def _window_pairs(table, max_window):
    """(i, x) of the table's pairs with a window share above max_window, or None (no `window`
    column, or max_window None)."""
    if max_window is None:
        return None
    w = _col(table, 'window', required=False)
    if w is None:
        return None
    d = np.asarray(w, dtype=np.float64) > float(max_window)
    return _col(table, 'i').astype(np.int64)[d], _col(table, 'x').astype(np.int64)[d]


def _jackknife_units(family, sib, log=None):
    """The family labels as jackknife units, or the sibships when one family holds more than
    5% of the people (a giant component, as in a closed simulated population)."""
    if family is None or sib is None:
        return family
    _, cnt = np.unique(np.asarray(family).astype(str), return_counts=True)
    if cnt.size and cnt.max() > 0.05 * len(family):
        if log is not None:
            log('family labels: the largest holds %d of %d people; sibships are the jackknife units'
                % (int(cnt.max()), len(family)))
        return sib
    return family


def _focal(coverage, focal, min_coverage, n):
    if focal is not None:
        f = _person(focal, n, 'focal').astype(bool)
        return f
    if coverage is None:
        return None
    return _person(coverage, n, 'coverage', np.float64) >= float(min_coverage)


@dataclass
class ClassFitResult(Result):
    """The result of `fit_classes`.

    table() estimates:
        coef[<column>]          free coefficient of each class column
        theta[TT|x|UU]          class coefficients mapped through the calibration
        var[o|op|p]             v_o, v_op, v_p (x (1 - k0))
        var[<extra>]            each extra component (sibling, household, ...)
        var_e                   error variance (see the module docstring)
    calibration                 the map L used (b = L theta); with a ClassMap, L_he, or with grm=
                                (1 + lam) L_he + q [1, 2, 1]
    map_kind                    'fixed' (a given L), 'he' (the HE map of a ClassMap) or
                                'he+threshold' (with grm=)
    L_he, threshold_q(_se)      the HE map's class block of M^-1 T and the threshold term's
                                class block of M^-1 z with its delete-one-block SE
    threshold_lambda(_se)       the lambda used (fit_classes(lam=))
    v_cov_map                   se='sandwich' with a ClassMap: the map's own part of v_cov
    map_loo                     (B, C, 3) the map's delete-one-block values (a ClassMap with
                                map_se, or calibration_loo), else None
    map_dlam                    (C, 3) dL / dlam of the threshold map (grm=), else None
    """
    columns: list
    extra: list
    n: int
    n_pairs: int
    coef: np.ndarray
    coef_se: np.ndarray
    theta: np.ndarray
    theta_se: np.ndarray
    theta_cov: np.ndarray
    v: np.ndarray
    v_se: np.ndarray
    v_cov: np.ndarray
    extra_var: np.ndarray
    extra_se: np.ndarray
    var_e: float
    var_e_se: float
    calibration: np.ndarray
    combine: str
    se_method: str
    k0: float = 0.0
    overid_stat: float = np.nan
    overid_df: int = 0
    overid_p: float = np.nan
    map_kind: str = 'fixed'
    L_he: np.ndarray = None
    threshold_q: np.ndarray = None
    threshold_q_se: np.ndarray = None
    v_cov_map: np.ndarray = None
    threshold_lambda: float = 0.0
    threshold_lambda_se: float = 0.0
    loo_theta: np.ndarray = field(default=None, repr=False)
    loo_v: np.ndarray = field(default=None, repr=False)
    fit: Result = field(default=None, repr=False)
    map_loo: np.ndarray = field(default=None, repr=False)
    map_dlam: np.ndarray = field(default=None, repr=False)

    _dict_exclude = ('loo_theta', 'loo_v', 'fit', 'map_loo', 'map_dlam')

    def _params(self):
        for c, nm in enumerate(self.columns):
            yield 'coef', nm, (), self.coef[c], self.coef_se[c]
        for k, nm in enumerate(THETA_NAMES):
            yield 'theta', nm, (), self.theta[k], self.theta_se[k]
        for k, nm in enumerate(V_NAMES):
            yield 'var', nm, (), self.v[k], self.v_se[k]
        for e, nm in enumerate(self.extra):
            yield 'var', nm, (), self.extra_var[e], self.extra_se[e]
        yield 'var_e', None, (), self.var_e, self.var_e_se


def _class_regressors(table, columns, n):
    i = _col(table, 'i').astype(np.int64)
    x = _col(table, 'x').astype(np.int64)
    if np.any(i == x):
        raise ValueError('the pair table lists a pair of a person with herself')
    if len(i) and (min(i.min(), x.min()) < 0 or max(i.max(), x.max()) >= n):
        raise ValueError('pair table indices must lie in [0, %d)' % n)
    return i, x, {c: (i, x, np.asarray(_col(table, c), dtype=np.float64)) for c in columns}


def fit_classes(table, y, X=None, *, coverage=None, min_coverage=0.5, focal=None, sibship=None,
                columns=CLASS_COLUMNS, calibration=None, calibration_loo=None, extra=None, diag=None,
                k0=0.0, combine='ols', exclude_within=None, family=None, max_window=0.0, blocks=None, n_blocks=100,
                se='sandwich', n_probes=200, seed=0, add_intercept=True, covariate_names=None, grm=None,
                lam=0.0, map_se=True, log=None):
    """Estimator 1 of design D-0190: free coefficients on the observed haplotype classes, mapped
    to (theta_TT, theta_x, theta_UU) and (v_o, v_op, v_p) through a calibration.  Returns a
    ClassFitResult (see the module docstring).

    **What the class fit's map can and cannot do (and which numbers are of record).**  No map
    that can be built from the data makes the hidden class parts orthogonal to the fitted
    columns entry by entry.  The calibrated fill (`rdr_ibd_grm.class_map`) is off entry by
    entry, and it shows in v_op: about -0.06 in the 20-cohort validation.  Its v_p, +0.030
    (0.023) there, is right, but with a map that is off entry by entry the agreement can
    depend on the cohort's coverage pattern (which relatives are genotyped).  Two alternatives
    were tried and dropped: a coverage-masked fill (coverage is not missing at random) and a
    mirror of the transmitted haplotype on uncovered stretches (the stretch-wise swap is not a
    symmetry under linkage, and the cross term between a parent's two haplotypes must be
    borrowed from covered stretches, where it is about 0.34 against 0.42 to 0.44 on uncovered
    ones).  So: v_o and v_op of record come from `fit_contrast` with kappa_ibs and from sibling
    regression; the class fit reports v_p, through `constrained_vp` (v_o and v_op fixed at the
    contrast's) with OLS weights or weights not taken from the fitted phenotype.  Before a
    class-fit v_p from real data (UK Biobank) is reported, run the same validation on a
    simulated cohort with that data's coverage (who has which relatives genotyped, at its
    relatedness density) and report the v_p error there with the estimate.

    table         the pair table (module docstring); the `columns` are the regressors
    y, X          phenotype (n,) and covariates (n, c) (an intercept is added); y may be (n, T),
                  several phenotypes with one missingness pattern: a list of T results, each
                  equal (to rounding) to the fit of its column alone, the moments shared
                  (`falconer.he.fit_pairs`)
    coverage      (n,) covered share of each person's untransmitted haplotypes; the set of pairs
                  is those with a member at coverage >= min_coverage (D-0190 default 0.5);
                  focal= (n,) bool gives the set directly; neither: all pairs
    sibship       (n,) full-sibling group labels: by default the pairs within a sibship are left
                  out (see exclude_within) and the sibships are the jackknife units
    columns       the class columns regressed on, with free coefficients
    calibration   the map L with b = L theta: a `rdr_ibd_grm.ClassMap`
                  (`class_map(table, calibrate_fill(ps), coverage)`; the HE-weighted map of the
                  calibrated fill, built from this fit's own moment equations, module notes),
                  or a fixed (len(columns), 3) matrix; default IDENTITY_CALIBRATION (only for
                  the four default columns, fully covered pairs)
    calibration_loo   (B, len(columns), 3) delete-one-block values of a fixed L, or None
    grm           (n, n) dense SNP relationship matrix of the people (unit diagonal, e.g.
                  `falconer.grm`), with a ClassMap only: adds the threshold term q [1, 2, 1] to
                  the map: L = (1 + lam) L_HE + q [1, 2, 1], q = M^-1 z, z_a = tr(P A_a P Z),
                  Z = 2 grm - (1 + lam) D_TT (module notes)
    lam           with grm: the slope lambda of the short IBD of a haplotype pair on its long IBD,
                  a number or (value, se); measure it as kappa_ibs over the pairs whose chosen
                  side is covered by full siblings only (`linkage_kappa(pairs=)`; the overall
                  kappa_ibs where that subset is thin).  Its SE is propagated.  Default 0
    map_se        with a ClassMap: add the map's own uncertainty (its delete-one-block values:
                  the pairs' part of the moments, the calibration's delete-one-block values
                  and the threshold term) to the standard errors (default True)
    extra         {name: (n, n) matrix} extra components (sibling, household, mate pair)
    diag          self-values of the class columns (default D_TT 2, D_UT 0, D_TU 0, D_UU 2)
    k0            mean kinship of the analysis pairs: estimates of theta and v times (1 - k0)
    combine       'ols' (default) or 'gls'
    exclude_within  (n,) labels: pairs within a label are left out.  Default (None): the
                  sibships, whose classes relate to the unobserved parts differently from
                  unrelated pairs, so one calibration does not fit both (sibling regression uses
                  them for v_o).  False: keep every pair and add the sibling indicator as the
                  extra component 'sib' (unless `extra` names one).  The sibling pairs stay in
                  whatever max_window is: they are window pairs, whose classes come from the
                  window's kinship and lack background IBD among the window's founders
                  (`rdr_ibd_grm` module notes); the other window pairs follow max_window
    family        (n,) jackknife units (default exclude_within's labels, else sibship); hash
                  blocks (relreg.assign_blocks).  A family component holding more than 5% of
                  the people (a closed simulated population) gives few blocks: the sibships
                  are used instead (as `rdr_ibd_grm.calibrate_fill`)
    max_window    with a `window` column in the table (RDR-IBD's pair-level share of the genome
                  read from a traced window's kinship, `rdr_ibd_grm.PairSums.table`): pairs
                  with a window share above this are left out (default 0: every pair related
                  inside a traced window, cousins included; the window kinships leave out
                  background IBD among the window's founders, `rdr_ibd_grm` module notes);
                  None: keep them
    se            'sandwich' (default) or 'jackknife' (forced with calibration_loo)
    """
    from .he_pairs import fit_pairs, group_matrix
    t0 = time.time()
    y = _phenotypes(y)
    n = y.shape[0]
    columns = [str(c) for c in columns]
    C = len(columns)
    # a ClassMap (or any object with its targets / params interface)
    cmap = calibration if (hasattr(calibration, 'targets') and hasattr(calibration, 'params')) else None
    if grm is not None and cmap is None:
        raise ValueError('grm= (the threshold term) needs a ClassMap calibration')
    if cmap is not None:
        if calibration_loo is not None:
            raise ValueError('calibration_loo is for a fixed map; a ClassMap carries its own uncertainty')
        L = np.eye(C, 3)                                 # placeholder: replaced by the HE map
    elif calibration is None:
        if columns != list(CLASS_COLUMNS):
            raise ValueError('calibration is needed unless the columns are the four classes %s' % (CLASS_COLUMNS,))
        L = IDENTITY_CALIBRATION.copy()
    else:
        L = np.asarray(calibration, dtype=np.float64)
    if L.shape != (C, 3):
        raise ValueError('calibration must be (%d, 3) (one row per column), got %s' % (C, L.shape))
    if np.linalg.matrix_rank(L) < 3:
        raise ValueError('the calibration does not identify the three class coefficients (rank < 3)')
    if combine not in ('gls', 'ols'):
        raise ValueError("combine must be 'gls' or 'ols', got %r" % (combine,))
    Lloo = None
    if calibration_loo is not None:
        Lloo = np.asarray(calibration_loo, dtype=np.float64)
        if Lloo.ndim != 3 or Lloo.shape[1:] != (C, 3):
            raise ValueError('calibration_loo must be (B, %d, 3)' % C)
        se = 'jackknife'
    sib = _person(sibship, n, 'sibship')
    fam = _jackknife_units(_person(family, n, 'family'), sib, log)
    keep_sibs = exclude_within is False
    if exclude_within is None or keep_sibs:
        exw = None if keep_sibs else sib
    else:
        exw = _person(exclude_within, n, 'exclude_within')
    if fam is None:
        fam = exw if exw is not None else sib
    exp = _window_pairs(table, max_window)
    if keep_sibs and sib is not None and exp is not None:
        # full siblings are window pairs (their classes come from their window's kinship): kept
        # sibships must not lose them to max_window, or the 'sib' component has no pair
        within = sib[exp[0]] == sib[exp[1]]
        if within.any():
            exp = (exp[0][~within], exp[1][~within])
            if log is not None:
                log('exclude_within=False: %d sibling pairs kept despite max_window' % int(within.sum()))
    f = _focal(coverage, focal, min_coverage, n)
    _, _, regs = _class_regressors(table, columns, n)
    extra = dict(extra or {})
    if sib is not None and 'sib' not in extra and exw is None:
        extra['sib'] = group_matrix(sib)
    enames = list(extra)
    if set(enames) & set(columns):
        raise ValueError('extra component names must differ from the class columns')
    regs.update(extra)
    dmap = dict(_SELF_VALUE)
    if diag is not None:
        dmap.update({str(k): v for k, v in dict(diag).items()})
    dg = {c: dmap.get(c) for c in columns}
    tkw, minfo = {}, None
    lam_v, lam_se = (float(lam[0]), float(lam[1])) if np.ndim(lam) == 1 else (float(lam), 0.0)
    if grm is None and (lam_v != 0 or lam_se != 0):
        raise ValueError('lam= is the threshold term\'s and needs grm=')
    if cmap is not None:
        tkw, minfo = _map_targets(cmap, table, grm, n, map_se)
        minfo.update(lam=lam_v, lam_se=lam_se)
    res = fit_pairs(regs, y, X, pairs=f, exclude_within=exw, exclude_pairs=exp, diag=dg, groups=fam, blocks=blocks,
                    n_blocks=n_blocks, se=se,
                    n_probes=n_probes, seed=seed, add_intercept=add_intercept, covariate_names=covariate_names,
                    log=log, **tkw)
    mp = None
    if minfo is not None:
        r0 = res[0] if y.ndim == 2 else res
        mp = _he_map(r0, C, minfo, combine)
        L = mp['L']
    if y.ndim == 2:
        return [_class_result(r_, columns, enames, L, Lloo, combine, k0, se, t0, mp) for r_ in res]
    return _class_result(res, columns, enames, L, Lloo, combine, k0, se, t0, mp)


def _map_targets(cmap, table, grm, n, map_se):
    """fit_pairs' targets for the HE map of a ClassMap: the three filled sums at the
    calibration, their finite-difference derivatives in the calibration's parameters (for the
    map's standard error) and, for the threshold term, 2 grm and D_TT as separate targets (Z =
    2 grm - (1 + lam) D_TT is formed in `_he_map`)."""
    from .rdr_ibd_grm import CLASS_MAP_PARAMS
    if cmap.n != n:
        raise ValueError('the ClassMap has coverage for %d people, y %d' % (cmap.n, n))
    t, low, dg = cmap.targets()
    p0 = cmap.params()
    steps = {}
    if map_se:
        for k, nm in enumerate(CLASS_MAP_PARAMS):
            if not np.isfinite(p0[k]) or (nm == 'tau2_uu' and cmap.uu != 'separate'):
                continue
            h = 1e-4 * abs(p0[k]) if p0[k] != 0 else 1e-12
            pk = p0.copy()
            pk[k] += h
            tt, ll, dd = cmap.targets(pk, suffix='@' + nm)
            for key in list(tt):
                if key.startswith('S_TT'):               # observed in full: no derivative
                    continue
                t[key], low[key], dg[key] = tt[key], ll[key], dd[key]
            steps[nm] = h
    if grm is not None:
        Rg = np.asarray(grm, dtype=np.float64)
        if Rg.shape != (n, n):
            raise ValueError('grm must be (%d, %d), got %s' % (n, n, Rg.shape))
        Z = Rg + Rg.T                                    # 2 grm, symmetrized, zero diagonal
        np.fill_diagonal(Z, 0.0)
        t['Z_R'] = Z
        t['Z_D'] = (_col(table, 'i').astype(np.int64), _col(table, 'x').astype(np.int64),
                    np.asarray(_col(table, 'D_TT'), dtype=np.float64))
        dg['Z_D'] = 0.0
        low['Z_D'] = None
    return dict(targets=t, target_low_rank=low, target_diag=dg), dict(steps=steps, params=p0, cmap=cmap,
                                                                       grm=grm is not None, map_se=map_se)


_THRESHOLD_ROW = np.array([1.0, 2.0, 1.0])


def _he_map(res, C, info, combine):
    """The HE-weighted map of a ClassMap from a fit's moments (module notes): L_HE, the class
    block of M^-1 T; q, the class block of M^-1 z' (z' from 2 grm - (1 + lam) D_TT);
    L = (1 + lam) L_HE + q [1, 2, 1] (L_HE alone without a grm); and the
    delete-one-block maps (the pairs' part of M, T and z removed, the calibration at its
    delete-one-block values to first order)."""
    from .rdr_ibd_grm import CLASS_MAP_PARAMS, _CLASS_MAP_LOO
    names = list(res.target_names)
    M, DM, TM, DT = res.M, res.DM, res.target_M, res.target_DM
    base = [names.index(k) for k in ('S_TT', 'S_x', 'S_UU')]
    iz = names.index('Z_R') if 'Z_R' in names else None
    idd = names.index('Z_D') if 'Z_D' in names else None
    lam = float(info.get('lam', 0.0))
    glam = 1.0 + lam
    T0, DT0 = TM[:, base], DT[:, :, base]
    dT = {}
    for nm, h in info['steps'].items():
        cols = [names.index(k + '@' + nm) if (k + '@' + nm) in names else None for k in ('S_TT', 'S_x', 'S_UU')]
        g = np.zeros_like(T0)
        for j, cj in enumerate(cols):
            if cj is not None:
                g[:, j] = (TM[:, cj] - T0[:, j]) / h
        dT[nm] = g

    def lmap(Mb, Tb, zb):
        Lf = np.linalg.solve(Mb, Tb)
        Lh = Lf[:C]
        qv = np.linalg.solve(Mb, zb)[:C] if zb is not None else np.zeros(C)
        return Lh, qv
    # z' = tr(P A P (2 grm - (1 + lam) D_TT))
    z0 = TM[:, iz] - glam * TM[:, idd] if iz is not None else None
    L_he, qv = lmap(M, T0, z0)
    gl = glam if iz is not None else 1.0
    L = gl * L_he + np.outer(qv, _THRESHOLD_ROW)
    dL = None
    if iz is not None:                                   # dL / dlam
        dL = L_he - np.outer(np.linalg.solve(M, TM[:, idd])[:C], _THRESHOLD_ROW)
    B = DM.shape[0]
    cal = info['cmap'].calibration
    has = {}
    if dT and getattr(cal, 'loo', None) is not None and getattr(cal, 'loo_blocks', None) is not None:
        has = {int(b): q for q, b in enumerate(np.asarray(cal.loo_blocks).tolist())}
    p0 = info['params']
    Lloo = np.empty((B, C, 3))
    qloo = np.empty((B, C))
    Lheloo = np.empty((B, C, 3))
    for b in range(B):
        Tb = T0 - DT0[b]
        q_ = has.get(b)
        if q_ is not None:
            for k, nm in enumerate(CLASS_MAP_PARAMS):
                if nm in dT:
                    dv = cal.loo[q_, _CLASS_MAP_LOO[k]] - p0[k]
                    if np.isfinite(dv):
                        Tb = Tb + dT[nm] * dv
        zb = None if z0 is None else z0 - (DT[b, :, iz] - glam * DT[b, :, idd])
        try:
            lh, qb = lmap(M - DM[b], Tb, zb)
        except np.linalg.LinAlgError:
            lh, qb = np.full((C, 3), np.nan), np.full(C, np.nan)
        Lheloo[b], qloo[b] = lh, qb
        Lloo[b] = gl * lh + np.outer(qb, _THRESHOLD_ROW)
    f_ = (B - 1) / B
    with np.errstate(invalid='ignore'):
        q_se = np.sqrt(f_ * np.nansum((qloo - np.nanmean(qloo, 0)) ** 2, 0))
    return dict(L=L, L_he=L_he, q=qv, q_se=q_se, loo=Lloo, L_he_loo=Lheloo, q_loo=qloo,
                threshold=iz is not None, cal_blocks=len(has), map_se=bool(info['map_se']),
                lam=lam if iz is not None else 0.0, lam_se=float(info.get('lam_se', 0.0)) if iz is not None else 0.0,
                dL=dL)


def _class_result(res, columns, enames, L, Lloo, combine, k0, se, t0, mp=None):
    """The ClassFitResult of one phenotype's fit_pairs result (fit_classes); mp: the HE map
    of a ClassMap (`_he_map`)."""
    C = len(columns)
    E = len(enames)
    est, cov = res.estimates, res.estimates_cov          # [cols (C), extras (E), var_e, var_y]
    ib = np.arange(C)
    Sb = cov[np.ix_(ib, ib)]
    if combine == 'gls':
        Wt = np.linalg.pinv(Sb)
    else:
        Wt = np.eye(C)
    H = np.linalg.solve(L.T @ Wt @ L, L.T @ Wt)          # theta = H b, (3, C)
    scale = 1.0 - float(k0)
    b = est[ib]
    theta = scale * (H @ b)
    over = np.nan
    df = C - 3
    pval = np.nan
    if df > 0:
        # Hansen's J: chi^2_{C-3} only on the GLS residual, whatever `combine` weights theta by
        Sp = Wt if combine == 'gls' else np.linalg.pinv(Sb)
        Hg = H if combine == 'gls' else np.linalg.solve(L.T @ Sp @ L, L.T @ Sp)
        resid = b - L @ (Hg @ b)
        over = float(resid @ Sp @ resid)
        from scipy.stats import chi2
        pval = float(chi2.sf(over, df))
    # the linear map of the fit's estimates to [theta, v, extras, var_e]
    nest = len(est)
    J = np.zeros((3 + 3 + E + 1, nest))
    J[0:3, ib] = scale * H
    J[3:6] = THETA_TO_V @ J[0:3]
    for e in range(E):
        J[6 + e, C + e] = 1.0
    dcol = np.array(res.diagnostics['mean_diag'][:C], dtype=np.float64)
    J[6 + E] = -J[3:6].sum(axis=0)                      # - (v_o + v_op + v_p)
    J[6 + E, ib] += dcol                                 # + the class columns' self-variance
    J[6 + E, C + E] += 1.0                               # + the fit's var_e
    out = J @ est
    loo = res.loo @ J.T                                 # (B, ...) with H fixed

    def mapped(Lb, e_):
        """[theta, v, var_e] of estimates e_ through the map Lb (the extras do not change)."""
        Hb = np.linalg.solve(Lb.T @ Wt @ Lb, Lb.T @ Wt)
        th = scale * (Hb @ e_[ib])
        return th, THETA_TO_V @ th, e_[C + E] + dcol @ e_[ib] - (THETA_TO_V @ th).sum()
    B = res.n_blocks
    Lb_all = Lloo
    if mp is not None and mp['map_se']:
        Lb_all = mp['loo']
    if Lb_all is not None and Lb_all.shape[0] != B:
        raise ValueError('calibration_loo has %d blocks, the fit %d' % (Lb_all.shape[0], B))
    cov_map = None
    if Lb_all is not None:
        joint = se == 'jackknife' or mp is None
        lmap = np.repeat(out[None], B, axis=0)          # the map's own deletions, b fixed
        for bk in range(B):
            if not np.all(np.isfinite(Lb_all[bk])):
                loo[bk] = np.nan
                lmap[bk] = np.nan
                continue
            th, vv, ve = mapped(Lb_all[bk], res.loo[bk])
            loo[bk, 0:3], loo[bk, 3:6], loo[bk, 6 + E] = th, vv, ve
            th, vv, ve = mapped(Lb_all[bk], est)
            lmap[bk, 0:3], lmap[bk, 3:6], lmap[bk, 6 + E] = th, vv, ve
        if not joint:
            with np.errstate(invalid='ignore'):
                Dm = lmap - np.nanmean(lmap, axis=0)
                cov_map = (B - 1) / B * np.nan_to_num(Dm).T @ np.nan_to_num(Dm)
    with np.errstate(invalid='ignore'):
        Dl = loo - np.nanmean(loo, axis=0)
        cov_jk = (B - 1) / B * np.nan_to_num(Dl).T @ np.nan_to_num(Dl)
    cov_out = cov_jk if se == 'jackknife' else J @ cov @ J.T
    if cov_map is not None:
        cov_out = cov_out + cov_map
    if mp is not None and mp.get('dL') is not None and mp['lam_se'] > 0:
        # lambda's uncertainty (relatedness data only), by the delta method
        h = 1e-6
        th1, vv1, ve1 = mapped(L + h * mp['dL'], est)
        dout = np.zeros_like(out)
        dout[0:3], dout[3:6], dout[6 + E] = (th1 - out[0:3]) / h, (vv1 - out[3:6]) / h, (ve1 - out[6 + E]) / h
        cov_out = cov_out + mp['lam_se'] ** 2 * np.outer(dout, dout)
    sd = np.sqrt(np.maximum(np.diag(cov_out), 0.0))
    csd = np.sqrt(np.maximum(np.diag(cov), 0.0))[ib]
    r = ClassFitResult(
        columns=columns, extra=enames, n=res.n, n_pairs=res.n_pairs, coef=b, coef_se=csd,
        theta=out[0:3], theta_se=sd[0:3], theta_cov=cov_out[0:3, 0:3], v=out[3:6], v_se=sd[3:6],
        v_cov=cov_out[3:6, 3:6], extra_var=out[6:6 + E], extra_se=sd[6:6 + E], var_e=float(out[6 + E]),
        var_e_se=float(sd[6 + E]), calibration=L,
        combine=combine, se_method=se, k0=float(k0), overid_stat=over, overid_df=int(max(df, 0)), overid_p=pval,
        loo_theta=loo[:, 0:3], loo_v=loo[:, 3:6], fit=res, messages=list(res.messages),
        diagnostics=dict(res.diagnostics, n_blocks=int(B)), map_loo=Lb_all,
        map_dlam=None if mp is None else mp.get('dL'))
    if mp is not None:
        r.map_kind = 'he+threshold' if mp['threshold'] else 'he'
        r.L_he, r.threshold_q, r.threshold_q_se = mp['L_he'], mp['q'], mp['q_se']
        r.threshold_lambda, r.threshold_lambda_se = mp['lam'], mp['lam_se']
        r.diagnostics.update(map_calibration_blocks=int(mp['cal_blocks']), map_se=bool(mp['map_se']))
        if cov_map is not None:
            r.v_cov_map = cov_map[3:6, 3:6]
    r.timing = dict(total=time.time() - t0)
    return r


@dataclass
class ContrastResult(Result):
    """The result of `fit_contrast`.

    table() estimates:
        slope                   slope of y_i y_x on C / 2: theta_TT - theta_x
        contrast                2 v_o + v_op = 4 slope
        var[o]                  v_o from sibling regression
        var[op]                 v_op = 4 slope - 2 v_o
    kappa                       kappa_obs = Cov(D_TT, C) / Var(C) - 1 over the contrast's pairs,
                                from the called D_TT (module notes, Caveats)
    kappa_ibs                   Cov(2 grm, C) / Var(C) - 1 from SNP relatedness (with grm=)
    linkage                     the divisor the estimates use: 'none', 'obs' or 'ibs'
    versions                    {'none' | 'obs' | 'ibs': {kappa, contrast, v_op}}: the
                                estimates under each divisor (v_o unchanged); 'none' and 'obs'
                                are the bracket of the module notes where only IBD exists
    """
    n: int
    n_pairs: int
    n_sib_pairs: int
    slope: float
    slope_se: float
    contrast: float
    contrast_se: float
    v_o: float
    v_o_se: float
    v_op: float
    v_op_se: float
    corr_slope_vo: float
    sib_regression: str
    se_method: str
    k0: float = 0.0
    n_blocks: int = 0
    kappa: float = np.nan
    kappa_ibs: float = np.nan
    linkage: str = 'none'
    versions: dict = None
    loo_slope: np.ndarray = field(default=None, repr=False)
    loo_v_o: np.ndarray = field(default=None, repr=False)
    loo_v_op: np.ndarray = field(default=None, repr=False)
    fit: Result = field(default=None, repr=False)
    sib: Result = field(default=None, repr=False)

    _dict_exclude = ('loo_slope', 'loo_v_o', 'loo_v_op', 'fit', 'sib')

    def _params(self):
        yield 'slope', None, (), self.slope, self.slope_se
        yield 'contrast', None, (), self.contrast, self.contrast_se
        yield 'var', 'o', (), self.v_o, self.v_o_se
        yield 'var', 'op', (), self.v_op, self.v_op_se


def fit_contrast(table, y, X=None, *, coverage, sibship, family=None, max_window=0.0, min_coverage=0.5, focal=None,
                 k0=0.0,
                 sib_regression='combined', n_blocks=100, se='jackknife', n_probes=200, seed=0,
                 add_intercept=True, covariate_names=None, min_sib_pairs=200, grm=None, linkage='auto', log=None):
    """Estimator 2 of design D-0190: the Mendelian contrast, slope of y_i y_x on C / 2 over pairs
    in different families (theta_TT - theta_x = (2 v_o + v_op) / 4), with sibling regression
    for v_o, so v_op = 4 slope - 2 v_o.  Returns a ContrastResult (see the module docstring).

    table         the pair table (module docstring): i, x, D_TT, C_i, C_x
    y, X          phenotype (n,) and covariates (n, c) (an intercept is added); y may be (n, T)
                  with one missingness pattern: a list of T results, each equal (to rounding) to
                  the fit of its column alone (the contrast moments shared, the sibling
                  regression of all columns in one relreg call)
    coverage      (n,) covered share of each person's untransmitted haplotypes: picks the side
                  of each pair (the larger; ties i) and, with min_coverage, the set of pairs
                  (pairs with a member at coverage >= min_coverage; or focal= directly)
    sibship       (n,) full-sibling groups: the sibling pairs of the table (pi = D_TT / 2) give
                  v_o by sibling regression
    family        (n,) family labels (default sibship): pairs within a family are left out of
                  the contrast, and the families are the jackknife units of both fits (hash
                  blocks, n_blocks), so their delete-one-block values line up.  A family
                  component holding more than 5% of the people gives few blocks: the sibships
                  are used instead (as `rdr_ibd_grm.calibrate_fill`)
    max_window    with a `window` column in the table (RDR-IBD's pair-level window share):
                  pairs with a window share above this are left out of the contrast (default
                  0: every pair related inside a traced window, cousins included, which is how
                  RDR-IBD drops within-family pairs); None: keep them
    k0            mean kinship of the analysis pairs (the slope times 1 - k0)
    sib_regression  which sibling-regression estimate is v_o: 'combined' (default),
                  'cross_product', 'sq_diff' or 'sq_sum'
    se            'jackknife' (default: the joint jackknife of both fits) or 'sandwich' (the
                  slope's Gaussian sandwich; v_o and the covariance from the jackknife)
    grm           (n, n) dense SNP relationship matrix of the people (unit diagonal, e.g.
                  `falconer.grm`): also measures the linkage term from SNP relatedness,
                  kappa_ibs = Cov(2 grm, C) / Var(C) - 1 over the same pairs (module notes,
                  Caveats)
    linkage       which linkage divisor the estimates use (module notes, Caveats): 'auto'
                  (default) kappa_ibs where grm is given, else none; 'ibs'; 'obs' (or True):
                  kappa from the called D_TT (an overstated correction for sibling coverage);
                  False: none.  The divisor is held fixed (it depends on the relatedness data
                  only); every version is reported (`ContrastResult.versions`)
    """
    from . import sibreg
    from .he_pairs import _labels_codes, fit_pairs
    from .relreg import REGRESSIONS
    t0 = time.time()
    y = _phenotypes(y)
    multi = y.ndim == 2
    n = y.shape[0]
    cov_ = _person(coverage, n, 'coverage', np.float64)
    sib = _person(sibship, n, 'sibship')
    fam = _jackknife_units(_person(family, n, 'family'), sib, log)
    fam = sib if fam is None else fam
    exp = _window_pairs(table, max_window)
    if sib_regression not in REGRESSIONS:
        raise ValueError('sib_regression must be one of %s' % (REGRESSIONS,))
    f = _focal(cov_, focal, min_coverage, n)
    i = _col(table, 'i').astype(np.int64)
    x = _col(table, 'x').astype(np.int64)
    ci = np.asarray(_col(table, 'C_i'), dtype=np.float64)
    cx = np.asarray(_col(table, 'C_x'), dtype=np.float64)
    dtt = np.asarray(_col(table, 'D_TT'), dtype=np.float64)
    side_i = cov_[i] >= cov_[x]
    c = np.where(side_i, ci, cx) / 2.0
    c = np.where(np.isfinite(c), c, 0.0)
    res = fit_pairs({'contrast': (i, x, c)}, y, X, pairs=f, exclude_within=fam, exclude_pairs=exp, groups=fam,
                    blocks='hash',
                    n_blocks=n_blocks, se=se, n_probes=n_probes, seed=seed, add_intercept=add_intercept,
                    covariate_names=covariate_names, log=log)
    ress = res if multi else [res]
    kappa = _linkage_kappa(i, x, c, dtt, f, fam, table, max_window, ress[0].n_pairs, n)
    kappa_ibs = np.nan
    if grm is not None:
        kappa_ibs = _linkage_kappa_ibs(grm, i, x, c, f, fam, table, max_window, ress[0].n_pairs, n)
    if linkage is True:
        linkage = 'obs'
    if linkage == 'auto':
        linkage = 'ibs' if grm is not None else False
    if linkage not in (False, 'obs', 'ibs'):
        raise ValueError("linkage must be 'auto', 'ibs', 'obs' (True) or False, got %r" % (linkage,))
    if linkage == 'ibs' and grm is None:
        raise ValueError("linkage='ibs' needs grm=")
    kap = {False: 0.0, 'obs': kappa, 'ibs': kappa_ibs}[linkage]
    lscale = 1.0 / (1.0 + kap)
    if not np.isfinite(lscale):
        raise ValueError('linkage=%r: kappa is not defined (no contrast variance among the pairs)' % (linkage,))
    B = ress[0].n_blocks
    # sibling regression on the residuals, the same blocks (relreg fits trait by trait)
    r = _residuals(y, X, add_intercept)
    scode, _ = _labels_codes(sib, n, 'sibship')
    same = scode[i] == scode[x]
    si, sx = i[same], x[same]
    pi = dtt[same] / 2.0
    sres_all = sibreg.fit(pi, r[si], r[sx], family=np.asarray(fam, dtype=object)[si], blocks='hash',
                          n_blocks=B, min_pairs=min_sib_pairs, log=log)
    k = list(REGRESSIONS).index(sib_regression)
    out = [_contrast_result(res_, sres_all, t, k, B, k0, se, sib_regression, side_i, i, t0, lscale)
           for t, res_ in enumerate(ress)]
    for o in out:
        o.kappa = kappa
        o.kappa_ibs = kappa_ibs
        o.linkage = linkage if linkage else 'none'
        raw = o.contrast / lscale
        vers = {'none': 0.0, 'obs': kappa}
        if np.isfinite(kappa_ibs):
            vers['ibs'] = kappa_ibs
        o.versions = {nm: dict(kappa=float(kv), contrast=float(raw / (1.0 + kv)),
                               v_op=float(raw / (1.0 + kv) - 2.0 * o.v_o)) for nm, kv in vers.items()}
    return out if multi else out[0]


def _set_pairs_sum(R, f, fc, ex, n):
    """Sum of R_ij over the pairs i < j with a focal member (f; None: all), in different
    families (fc codes), less the pairs ex = (i, x) (window pairs; counted once, only those in
    the set)."""
    tot = (R.sum() - np.trace(R)) / 2.0
    if f is not None and (~f).any():
        g = np.flatnonzero(~f)
        Rg = R[np.ix_(g, g)]
        tot -= (Rg.sum() - np.trace(Rg)) / 2.0
    order = np.argsort(fc, kind='stable')
    ls = fc[order]
    starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
    ends = np.r_[starts[1:], len(ls)]
    for a_, b_ in zip(starts, ends):
        if b_ - a_ < 2:
            continue
        m = order[a_:b_]
        Rm = R[np.ix_(m, m)]
        within = np.triu(Rm, 1)
        if f is not None:
            fm = f[m]
            within = within * (fm[:, None] | fm[None, :])
        tot -= within.sum()
    if ex is not None and len(ex[0]):
        ei, exx = ex
        ok = fc[ei] != fc[exx]
        if f is not None:
            ok &= f[ei] | f[exx]
        tot -= R[ei[ok], exx[ok]].sum()
    return float(tot)


def _linkage_kappa_ibs(grm, i, x, c, f, fam, table, max_window, n_pairs, n):
    """kappa_ibs = Cov(2 grm, C) / Var(C) - 1 over the contrast's pairs (C = 0 on the pairs the
    table does not list): the linkage term from SNP relatedness (module notes, Caveats)."""
    from .he_pairs import _labels_codes
    R = np.asarray(grm, dtype=np.float64)
    if R.shape != (n, n):
        raise ValueError('grm must be (%d, %d), got %s' % (n, n, R.shape))
    fc, _ = _labels_codes(fam, n, 'family')
    keep = np.ones(i.size, bool) if f is None else (f[i] | f[x])
    keep &= fc[i] != fc[x]
    w = _col(table, 'window', required=False)
    ex = None
    if max_window is not None and w is not None:
        wd = np.asarray(w, dtype=np.float64) > float(max_window)
        keep &= ~wd
        ex = (i[wd], x[wd])
    N = float(n_pairs)
    if not keep.any() or N <= 1:
        return np.nan
    cc = c[keep]
    rr = 2.0 * R[i[keep], x[keep]]
    Sr = 2.0 * _set_pairs_sum(R, f, fc, ex, n)
    num = (cc * rr).sum() - cc.sum() * Sr / N
    den = (cc * cc).sum() - cc.sum() ** 2 / N
    return float(num / den - 1.0) if den > 0 else np.nan


def linkage_kappa(table, grm, *, coverage, sibship, family=None, people=None, max_window=0.0,
                  min_coverage=0.5, focal=None, n_blocks=100, log=None):
    """kappa_ibs = Cov(2 grm, C) / Var(C) - 1 with its delete-one-block jackknife SE, over the
    pairs of `fit_contrast` (C the contrast regressor on the chosen side, 0 on the pairs the table
    does not list), optionally only those whose chosen side is in `people`.

    The lambda of `fit_classes(grm=, lam=)`: the slope of a haplotype pair's short IBD on its long
    IBD.  Measure it over the pairs whose chosen side is covered by full siblings only (pass those
    people as `people`), where the called long IBD carries no coverage boundary of its own; where
    that subset is thin, use the overall value (people=None).

    people        (n,) bool: keep the listed pairs whose chosen side (the better covered member,
                  as fit_contrast picks it) is in it; the pairs with C = 0 stay as the background
    n_blocks      hash blocks of the sibships (or family labels), the jackknife units
    Returns dict(kappa, se, n_pairs (pairs with C != 0 kept), n_blocks)."""
    import zlib
    from .he_pairs import _labels_codes
    R = np.asarray(grm, dtype=np.float64)
    cov_ = _person(coverage, R.shape[0], 'coverage', np.float64)
    n = cov_.size
    if R.shape != (n, n):
        raise ValueError('grm must be (%d, %d), got %s' % (n, n, R.shape))
    sib = _person(sibship, n, 'sibship')
    fam = _jackknife_units(_person(family, n, 'family'), sib, log)
    fam = sib if fam is None else fam
    f = _focal(cov_, focal, min_coverage, n)
    fc, _ = _labels_codes(fam, n, 'family')
    i = _col(table, 'i').astype(np.int64)
    x = _col(table, 'x').astype(np.int64)
    ci = np.asarray(_col(table, 'C_i'), dtype=np.float64)
    cx = np.asarray(_col(table, 'C_x'), dtype=np.float64)
    side_i = cov_[i] >= cov_[x]
    c = np.where(side_i, ci, cx) / 2.0
    c = np.where(np.isfinite(c), c, 0.0)
    ok = fc[i] != fc[x]
    if f is not None:
        ok &= f[i] | f[x]
    w = _col(table, 'window', required=False)
    wd = np.zeros(i.size, bool)
    if max_window is not None and w is not None:
        wd = np.asarray(w, dtype=np.float64) > float(max_window)
    sel = ok & ~wd & (c != 0)
    drop = ok & (c != 0) & ~sel                           # listed pairs left out of the background
    if people is not None:
        pp = _person(people, n, 'people').astype(bool)
        keep_p = pp[np.where(side_i, i, x)]
        drop |= sel & ~keep_p
        sel &= keep_p
    drop |= ok & wd
    # blocks
    labs = np.asarray(fam).astype(str)
    blk = np.array([zlib.crc32(s_.encode()) % n_blocks for s_ in labs], np.int64)
    B = int(n_blocks)

    def totals(v, a, b):
        """total of v over pairs (a, b) and (B,) totals without each block."""
        tot = v.sum()
        touch = np.bincount(blk[a], v, B) + np.bincount(blk[b], v, B)
        same = blk[a] == blk[b]
        touch -= np.bincount(blk[a][same], v[same], B)
        return np.r_[tot, tot - touch]
    # every eligible pair (focal member, different families), dense
    mask = fc[:, None] != fc[None, :]
    if f is not None:
        mask &= f[:, None] | f[None, :]
    np.fill_diagonal(mask, False)
    G = np.zeros((n, B))
    G[np.arange(n), blk] = 1.0

    def dense_totals(Mx):
        rs = Mx.sum(1)
        tot = rs.sum() / 2.0
        within = np.einsum('ib,ib->b', G, Mx @ G) / 2.0
        return np.r_[tot, tot - (G.T @ rs - within)]
    Mr = np.where(mask, R + R.T, 0.0)                   # 2 grm, symmetrized
    N = dense_totals(mask.astype(np.float64)) - totals(np.ones(int(drop.sum())), i[drop], x[drop])
    Sr = dense_totals(Mr) - totals((R[i, x] + R[x, i])[drop], i[drop], x[drop])
    del Mr, mask
    a, b = i[sel], x[sel]
    cs = c[sel]
    rr = R[a, b] + R[b, a]
    Sc, Scc, Scr = totals(cs, a, b), totals(cs * cs, a, b), totals(cs * rr, a, b)
    with np.errstate(invalid='ignore', divide='ignore'):
        k = (Scr - Sc * Sr / N) / (Scc - Sc ** 2 / N) - 1.0
    lo = k[1:]
    se = float(np.sqrt((B - 1) / B * np.nansum((lo - np.nanmean(lo)) ** 2))) if sel.any() else np.nan
    return dict(kappa=float(k[0]) if sel.any() else np.nan, se=se, n_pairs=int(sel.sum()), n_blocks=B)


def _linkage_kappa(i, x, c, dtt, f, fam, table, max_window, n_pairs, n):
    """kappa = Cov(D_TT, C) / Var(C) - 1 over the contrast's pairs (the pairs not in the table
    have D_TT = C = 0): the linkage term of the module notes (Caveats), from the data alone."""
    from .he_pairs import _labels_codes
    keep = np.ones(i.size, bool) if f is None else (f[i] | f[x])
    fc, _ = _labels_codes(fam, n, 'family')
    keep &= fc[i] != fc[x]
    w = _col(table, 'window', required=False)
    if max_window is not None and w is not None:
        keep &= np.asarray(w, dtype=np.float64) <= float(max_window)
    N = float(n_pairs)
    if not keep.any() or N <= 1:
        return np.nan
    cc, dd = c[keep], dtt[keep]
    num = (cc * dd).sum() - cc.sum() * dd.sum() / N
    den = (cc * cc).sum() - cc.sum() ** 2 / N
    return float(num / den - 1.0) if den > 0 else np.nan


def _contrast_result(res, sres, t, k, B, k0, se, sib_regression, side_i, i, t0, lscale=1.0):
    """The ContrastResult of phenotype t (fit_contrast): its contrast fit and the t-th trait
    of the sibling regression; lscale = 1 / (1 + kappa) with linkage=True, else 1."""
    scale = (1.0 - float(k0)) * float(lscale)
    slope = scale * float(res.estimates[0])
    loo_s = scale * res.loo[:, 0]
    v_o = float(sres.var_a[t, k])
    loo_vo = np.asarray(sres.loo_var_a[t, k], dtype=np.float64)
    v_op = 4.0 * slope - 2.0 * v_o
    loo_vop = 4.0 * loo_s - 2.0 * loo_vo
    f_ = (B - 1) / B

    def jvar(a, b_=None):
        b_ = a if b_ is None else b_
        return float(f_ * np.sum((a - a.mean()) * (b_ - b_.mean())))
    var_vo = jvar(loo_vo)
    cov_s_vo = jvar(loo_s, loo_vo)
    if se == 'jackknife':
        var_s = jvar(loo_s)
        var_vop = jvar(loo_vop)
    else:
        var_s = scale ** 2 * float(res.estimates_cov[0, 0])
        var_vop = 16.0 * var_s + 4.0 * var_vo - 16.0 * cov_s_vo
    s_se = float(np.sqrt(max(var_s, 0.0)))
    with np.errstate(invalid='ignore', divide='ignore'):
        corr = cov_s_vo / np.sqrt(jvar(loo_s) * var_vo)
    out = ContrastResult(
        n=res.n, n_pairs=res.n_pairs, n_sib_pairs=int(sres.n_pairs[t]), slope=slope, slope_se=s_se,
        contrast=4.0 * slope, contrast_se=4.0 * s_se, v_o=v_o, v_o_se=float(np.sqrt(max(var_vo, 0.0))),
        v_op=float(v_op), v_op_se=float(np.sqrt(max(var_vop, 0.0))), corr_slope_vo=float(corr),
        sib_regression=sib_regression,
        se_method=se, k0=float(k0), n_blocks=int(B), loo_slope=loo_s, loo_v_o=loo_vo, loo_v_op=loo_vop,
        fit=res, sib=sres, messages=list(res.messages) + list(sres.messages),
        diagnostics=dict(res.diagnostics, n_sides_i=int(side_i.sum()), n_table_rows=int(len(i))))
    out.timing = dict(total=time.time() - t0)
    return out


@dataclass
class ConstrainedResult(Result):
    """The result of `constrained_vp`.

    table() estimates:
        var[o|op]               v_o, v_op fixed at the contrast's values (with their SEs)
        var[p]                  v_p, the one unknown of the class fit's three equations
        spare[TT|x|UU]          the equations' residuals theta_hat - theta(v) (two degrees of
                                freedom): a check of the class map
    v_cov                       (3, 3) covariance of (v_o, v_op, v_p), the plugged-in values'
                                uncertainty and their covariance with the class fit included
    check_stat, check_df, check_p   the theta residuals' chi^2 (df 2), on this weighting's
                                residuals
    overid_stat, overid_df, overid_p   the overidentification statistic of the constrained
                                solve on the class coefficients themselves (module notes):
                                Delta' Omega^-1 Delta ~ chi^2(C - 1), Delta = b - L theta(v_o,
                                v_op, v_p) at the GLS v_p, whatever `combine` is; nan without
                                the class fit's coefficients
    overid_resid, overid_resid_se   Delta (C,) and its SEs
    overid_v_p, overid_v_p_se   the v_p of that GLS solve on b
    overid_cov                  the Omega used (C, C); overid_omega 'own' (the fitted
                                phenotype's) or 'given' (constrained_vp(overid_cov=))
    overid_cov_own              the fitted phenotype's own Omega (for `constrained_weights`)
    theta_resid_cov             (3, 3) the covariance of theta_hat - V12 (v_o, v_op) from this
                                phenotype (for `constrained_weights`)
    v_p_se_jackknife            the joint delete-one-block SE of v_p (aligned blocks)"""
    v: np.ndarray
    v_se: np.ndarray
    v_cov: np.ndarray
    theta: np.ndarray
    spare: np.ndarray
    spare_se: np.ndarray
    spare_cov: np.ndarray
    check_stat: float
    check_df: int
    check_p: float
    combine: str
    v_p_se_jackknife: float = np.nan
    cross_covariance: str = 'none'
    overid_stat: float = np.nan
    overid_df: int = 0
    overid_p: float = np.nan
    overid_resid: np.ndarray = None
    overid_resid_se: np.ndarray = None
    overid_v_p: float = np.nan
    overid_v_p_se: float = np.nan
    overid_cov: np.ndarray = field(default=None, repr=False)
    overid_cov_own: np.ndarray = field(default=None, repr=False)
    overid_omega: str = 'own'
    theta_resid_cov: np.ndarray = field(default=None, repr=False)
    loo_v_p: np.ndarray = field(default=None, repr=False)

    _dict_exclude = ('loo_v_p', 'overid_cov', 'overid_cov_own', 'theta_resid_cov')

    def _params(self):
        for k, nm in enumerate(V_NAMES):
            yield 'var', nm, (), self.v[k], self.v_se[k]
        for k, nm in enumerate(THETA_NAMES):
            yield 'spare', nm, (), self.spare[k], self.spare_se[k]


def _corr(L_):
    """Correlation matrix of the columns of delete-one values L_ (B, k)."""
    D_ = L_ - L_.mean(0)
    C_ = D_.T @ D_
    d_ = np.sqrt(np.maximum(np.diag(C_), 1e-300))
    return C_ / np.outer(d_, d_)


def _overid_b(classes, v12, lv, sv, cross, omega=None):
    """The constrained solve's overidentification statistic on the class coefficients
    (`constrained_vp`): Delta = b - L V_TO_THETA (v_o, v_op, v_p), b the class fit's
    coefficients (times 1 - k0) and L its map, minimized over v_p by GLS with Omega the
    covariance of b - L V12 (v_o, v_op): the coefficients' own covariance plus the map's
    (its delete-one-block values at b fixed, and lambda's by the delta method) when the class
    fit added it, and the plugged-in values'; with aligned blocks b's covariance as estimated
    plus the jackknife cross-covariance with the plugged-in values (eigenvalues clipped at 0).
    Returns a dict, or None without the class fit's coefficients."""
    fit = getattr(classes, 'fit', None)
    L = getattr(classes, 'calibration', None)
    if fit is None or L is None or getattr(fit, 'estimates_cov', None) is None:
        return None
    L = np.asarray(L, dtype=np.float64)
    C = L.shape[0]
    if C < 2:
        return None
    scale = 1.0 - float(getattr(classes, 'k0', 0.0))
    ib = np.arange(C)
    beta = scale * np.asarray(fit.estimates, dtype=np.float64)[ib]
    th = np.asarray(classes.theta, dtype=np.float64)
    Su = scale ** 2 * np.asarray(fit.estimates_cov, dtype=np.float64)[np.ix_(ib, ib)]
    mloo = getattr(classes, 'map_loo', None)
    floo = getattr(fit, 'loo', None)
    B = lv.shape[0]
    uloo = None
    if floo is not None and floo.shape[0] == B:
        uloo = scale * np.asarray(floo, dtype=np.float64)[:, ib]
        if mloo is not None and mloo.shape[0] == B:
            uloo = uloo - np.einsum('bcj,j->bc', mloo, th)
        else:
            uloo = uloo - L @ th
    if getattr(classes, 'se_method', None) == 'jackknife' and uloo is not None:
        # a jackknife class fit: b's and the map's deletions together
        ok = np.all(np.isfinite(uloo), axis=1)
        Dj = uloo[ok] - uloo[ok].mean(0)
        Su = (B - 1) / B * Dj.T @ Dj
    elif mloo is not None and getattr(classes, 'v_cov_map', None) is not None:
        # the class fit added the map's own deletions (b fixed) to a sandwich covariance
        Lt = np.einsum('bcj,j->bc', mloo, th)
        ok = np.all(np.isfinite(Lt), axis=1)
        Dm = Lt[ok] - Lt[ok].mean(0)
        Su = Su + (B - 1) / B * Dm.T @ Dm
    dl = getattr(classes, 'map_dlam', None)
    lse = float(getattr(classes, 'threshold_lambda_se', 0.0) or 0.0)
    if dl is not None and lse > 0:
        g_ = np.asarray(dl, dtype=np.float64) @ th
        Su = Su + lse ** 2 * np.outer(g_, g_)
    aligned = cross and uloo is not None and np.all(np.isfinite(uloo))
    Sv = _corr(lv) * np.outer(sv, sv)
    if aligned:
        # b's own covariance as estimated (not D R D: the joint jackknife correlations among the
        # b's are noisier than the sandwich's and understate their near-collinearity, which
        # inflates Omega in the spare directions; cohort 1 on the true map: mean statistic 0.87
        # with D R D, 3.4 with this, 3.3 with the covariance over phenotypes) and the jackknife
        # cross-covariance with the plugged-in values
        D1 = uloo - uloo.mean(0)
        D2 = lv - lv.mean(0)
        Suu, Cuv = Su, (B - 1) / B * D1.T @ D2
    else:
        Suu, Cuv = Su, np.zeros((C, 2))
    A12 = L @ V_TO_THETA[:, :2]
    lp = L @ V_TO_THETA[:, 2]
    y = beta - A12 @ v12
    Om_own = Suu + A12 @ Sv @ A12.T - Cuv @ A12.T - A12 @ Cuv.T
    # mixing estimators need not give a positive semidefinite Omega: clip negative eigenvalues
    ev, U = np.linalg.eigh(0.5 * (Om_own + Om_own.T))
    if ev.min() < 0:
        Om_own = (U * np.maximum(ev, 0.0)) @ U.T
    Om = Om_own if omega is None else np.asarray(omega, dtype=np.float64)
    if Om.shape != (C, C):
        raise ValueError('overid_cov must be (%d, %d), got %s' % (C, C, Om.shape))
    Oi = np.linalg.pinv(Om, rcond=1e-12)
    den = float(lp @ Oi @ lp)
    vp = float(lp @ Oi @ y) / den
    r = y - lp * vp
    stat = float(r @ Oi @ r)
    df = C - 1
    from scipy.stats import chi2
    Ir = np.eye(C) - np.outer(lp, lp @ Oi) / den
    Sr = Ir @ Om @ Ir.T
    return dict(stat=stat, df=df, p=float(chi2.sf(stat, df)), resid=r,
                resid_se=np.sqrt(np.maximum(np.diag(Sr), 0.0)), v_p=vp, v_p_se=float(np.sqrt(1.0 / den)),
                cov=Om, cov_own=Om_own)


def constrained_vp(classes, contrast, *, combine='ols', cross=True, weight_cov=None, overid_cov=None):
    """v_p from the class fit with v_o and v_op fixed at the contrast's values (design section 10,
    plan (c); [M52-design] ruling on the class map): theta_hat = V_TO_THETA (v_o, v_op, v_p) is
    three equations in the one unknown v_p, solved by weighted least squares; the two spare
    equations check the class map.  Returns a ConstrainedResult.

    classes   ClassFitResult (`fit_classes`, best with the HE map of a ClassMap)
    contrast  ContrastResult (`fit_contrast`) of the same phenotype
    combine   'ols' (default) or 'gls': weights the inverse of `weight_cov`, a covariance of
              theta_hat - V_TO_THETA[:, :2] (v_o, v_op) that does NOT come from the phenotype
              being fitted (`constrained_weights`: averaged over the phenotypes of a cohort, or
              another phenotype's).  Weights estimated from the fitted phenotype correlate with
              its moments' errors and bias v_p (the finite-sample bias of optimally weighted
              minimum distance, Altonji and Segal 1996): in the 20-cohort validation with the
              HE map and the threshold term, v_p was off by -0.071 (0.021) with such GLS
              weights and -0.016 (0.023) with OLS, while the map's misfit Delta predicted only
              +0.001 for those weights (v_p moves by -w' Delta / w' l_p).  'gls_own' keeps those
              own-phenotype weights, for diagnostics only.  Recommended when a cohort of
              phenotypes is available: 'gls' with weight_cov from `constrained_weights` over
              the other phenotypes (GLS-(i)).  In the 20-cohort validation (calibrated fill,
              threshold term) its v_p error was -0.009 (0.022) against OLS's -0.016 (0.023) and
              the own weights' -0.071 (0.021), the SD of its errors 0.567 against 0.590 (OLS)
              and 0.549 (own: it keeps about 57% of GLS's variance gain), with calibrated SEs
              (SD / SE 1.01 for both OLS and GLS-(i)).
    weight_cov    (3, 3) the covariance whose inverse weights combine='gls' (`ConstrainedResult.
              theta_resid_cov` averaged over phenotypes, `constrained_weights`)
    overid_cov    (C, C) the Omega of the overidentification statistic, likewise not from the
              fitted phenotype (`ConstrainedResult.overid_cov_own` averaged); without it the
              statistic uses the fitted phenotype's own Omega (calibrated once Omega is not
              D R D; see below)
    cross     True (default): their covariance with the class fit from the joint delete-one-block
              values when both fits have the same blocks (same family labels and n_blocks), as
              `direct_population_correlation` does; else they are treated as independent

    The standard errors carry the uncertainty of theta_hat, of the plugged-in v_o and v_op and,
    with cross, their covariance: each estimate's own SE (classes.theta_se, contrast.v_o_se,
    v_op_se) with the correlations of the joint delete-one-block values (without cross, theta's
    from classes.theta_cov and v_o, v_op's from the contrast's delete-one-block values).

    The **overidentification statistic** (always reported; `ConstrainedResult.overid_*`) is the
    direct test of the map: on the C class coefficients b themselves (times 1 - k0), the model
    b = L V_TO_THETA (v_o, v_op, v_p) with v_o, v_op plugged in has one unknown, so C - 1 spare
    equations (3 with the four class columns).  Delta = b - L theta(v) at the GLS v_p and
    Delta' Omega^-1 Delta ~ chi^2(C - 1) under a right map (Hansen's J), Omega the covariance of
    b - L V12 (v_o, v_op) (the coefficients' and the map's own covariance, the plugged-in values',
    and the jackknife cross-covariance between them; not D R D, whose jackknife correlations
    among the b's inflate Omega in the spare directions: mean 0.87 on 3 df on cohort 1's true
    map, against 3.4 with this Omega).  It includes the class fit's own overidentification (C - 3 df) and the two
    theta residuals (`check_*`, which are on the chosen weighting's residuals)."""
    if combine not in ('gls', 'ols', 'gls_own'):
        raise ValueError("combine must be 'ols', 'gls' or 'gls_own', got %r" % (combine,))
    if combine == 'gls' and weight_cov is None:
        raise ValueError("combine='gls' needs weight_cov, a covariance not estimated from the phenotype being "
                         "fitted (constrained_weights); 'gls_own' is the biased own-phenotype version")
    th = np.asarray(classes.theta, dtype=np.float64)
    St = np.asarray(classes.theta_cov, dtype=np.float64)
    v12 = np.array([contrast.v_o, contrast.v_op], dtype=np.float64)
    lv = np.column_stack([contrast.loo_v_o, contrast.loo_v_op])
    B = lv.shape[0]
    f_ = (B - 1) / B
    sv = np.array([contrast.v_o_se, contrast.v_op_se], dtype=np.float64)
    # The joint covariance of (theta_hat, v_o, v_op) is D R D: each estimate's own SE (D) and the
    # correlations R of the joint delete-one-block values, so that it is positive semidefinite
    # (mixing sandwich variances with jackknife covariances need not be, and an indefinite
    # covariance gives wild GLS weights and too small an SE)
    lt = getattr(classes, 'loo_theta', None)
    aligned = cross and lt is not None and lt.shape[0] == B and np.all(np.isfinite(lt))
    if aligned:
        st = np.sqrt(np.maximum(np.diag(St), 0.0))
        Dg = np.r_[st, sv]
        Sj = _corr(np.column_stack([lt, lv])) * np.outer(Dg, Dg)
        St, Sv, Ctv = Sj[:3, :3], Sj[3:, 3:], Sj[:3, 3:]
    else:
        Sv = _corr(lv) * np.outer(sv, sv)
        Ctv = np.zeros((3, 2))
    V12 = V_TO_THETA[:, :2]
    g = V_TO_THETA[:, 2]
    yv = th - V12 @ v12
    # D R D here, also for the check: unlike on b (`_overid_b`), theta's own covariance with the
    # jackknife cross-covariance made the 2-df check far too large in validation (6 cohorts: median
    # mean 4.8, 19% rejected at 0.05, against 1.5 and 2% with D R D) and the v_p SEs 6% too large
    Sy = St + V12 @ Sv @ V12.T - Ctv @ V12.T - V12 @ Ctv.T
    if combine == 'gls':
        W = np.linalg.pinv(np.asarray(weight_cov, dtype=np.float64))
    elif combine == 'gls_own':
        W = np.linalg.pinv(Sy)
    else:
        W = np.eye(3)
    a = (g @ W) / float(g @ W @ g)
    vp = float(a @ yv)
    var_vp = float(a @ Sy @ a)
    # covariances of (v_o, v_op, v_p): v_p = a theta_hat - a V12 v12
    c12 = Ctv.T @ a - Sv @ V12.T @ a                    # Cov(v12, v_p)
    vcov = np.zeros((3, 3))
    vcov[:2, :2] = Sv
    vcov[:2, 2] = vcov[2, :2] = c12
    vcov[2, 2] = var_vp
    v = np.r_[v12, vp]
    r = yv - g * vp
    Ir = np.eye(3) - np.outer(g, a)
    Sr = Ir @ Sy @ Ir.T
    stat = float(r @ np.linalg.pinv(Sr, rcond=1e-10) @ r)
    from scipy.stats import chi2
    pval = float(chi2.sf(stat, 2))
    loo_vp, se_jk = None, np.nan
    if aligned:
        loo_vp = (lt - lv @ V12.T) @ a
        se_jk = float(np.sqrt(f_ * np.sum((loo_vp - loo_vp.mean()) ** 2)))
    out = ConstrainedResult(v=v, v_se=np.sqrt(np.maximum(np.diag(vcov), 0.0)), v_cov=vcov,
                            theta=V_TO_THETA @ v, spare=r, spare_se=np.sqrt(np.maximum(np.diag(Sr), 0.0)),
                            spare_cov=Sr, check_stat=stat, check_df=2, check_p=pval, combine=combine,
                            v_p_se_jackknife=se_jk, cross_covariance='jackknife' if aligned else 'none',
                            loo_v_p=loo_vp)
    out.theta_resid_cov = Sy
    ov = _overid_b(classes, v12, lv, sv, cross, omega=overid_cov)
    if ov is not None:
        out.overid_stat, out.overid_df, out.overid_p = ov['stat'], ov['df'], ov['p']
        out.overid_resid, out.overid_resid_se, out.overid_cov = ov['resid'], ov['resid_se'], ov['cov']
        out.overid_v_p, out.overid_v_p_se = ov['v_p'], ov['v_p_se']
        out.overid_cov_own = ov['cov_own']
        out.overid_omega = 'own' if overid_cov is None else 'given'
    return out


def constrained_weights(results):
    """(weight_cov, overid_cov): the covariances `constrained_vp` weights by, averaged over
    `results` (ConstrainedResults of several phenotypes of one cohort, e.g. combine='ols'), so
    that no phenotype's weights come from its own moments (the more phenotypes, the less any
    one of them contributes; leave the fitted phenotype out for strictness).  overid_cov is
    None when the results carry none."""
    rs = list(results)
    if not rs:
        raise ValueError('constrained_weights needs at least one result')
    wc = np.mean([np.asarray(r.theta_resid_cov) for r in rs], axis=0)
    oc = [r.overid_cov_own for r in rs if getattr(r, 'overid_cov_own', None) is not None]
    return wc, (np.mean(oc, axis=0) if len(oc) == len(rs) else None)


@dataclass
class CorrelationResult(Result):
    """The result of `direct_population_correlation`.

    table() estimates:
        r                   genome-wide correlation of direct and population effects
        r_bias_corrected    r minus r_bias (the second-order bias from the jackknife covariance)
    r_bias_jackknife: the plain jackknife bias (B - 1) (mean of the replicates - r), a diagnostic
    only (see direct_population_correlation)
        var[o]              v_o (sibling regression)
        contrast            2 v_o + v_op (Mendelian contrast)
        var[p]              v_p (filled-matrix fit)
        var[op]             v_op = contrast - 2 v_o
        var_pop             2 v_o + 2 v_op + v_p, the population-effect variance (scale of v_o)
    """
    r: float
    r_se: float
    r_bias: float
    r_bias_corrected: float
    r_bias_jackknife: float
    v_o: float
    v_o_se: float
    contrast: float
    contrast_se: float
    v_p: float
    v_p_se: float
    v_op: float
    v_op_se: float
    var_pop: float
    var_pop_se: float
    n_blocks: int
    n_blocks_undefined: int
    loo_r: np.ndarray = field(default=None, repr=False)

    _dict_exclude = ('loo_r',)

    def _params(self):
        yield 'r', None, (), self.r, self.r_se
        yield 'r_bias_corrected', None, (), self.r_bias_corrected, self.r_se
        yield 'var', 'o', (), self.v_o, self.v_o_se
        yield 'contrast', None, (), self.contrast, self.contrast_se
        yield 'var', 'p', (), self.v_p, self.v_p_se
        yield 'var', 'op', (), self.v_op, self.v_op_se
        yield 'var_pop', None, (), self.var_pop, self.var_pop_se


def _block_map(fit, individuals=None):
    """{individual row: block} of an HEPairsResult (rows mapped through `individuals`)."""
    rows = np.asarray(fit.individuals)
    if individuals is not None:
        rows = np.asarray(individuals)[rows]
    return rows, np.asarray(fit.block)


def _filled_vp(filled, v_p):
    """(estimate, loo (B,), HEPairsResult or None, row map) of v_p from a filled-matrix fit."""
    from .he_pairs import HEPairsResult
    if isinstance(filled, ClassFitResult):
        return float(filled.v[2]), np.asarray(filled.loo_v[:, 2]), filled.fit, None
    rows = None
    fit = filled
    if not isinstance(filled, HEPairsResult):               # an RDRResult around fit_pairs
        fit = getattr(filled, 'fit', None)
        rows = getattr(filled, 'individuals', None)
        if not isinstance(fit, HEPairsResult):
            raise ValueError('the filled-matrix fit must come from falconer.he.fit_pairs (rdr.fit with '
                             'sparse matrices and method="he", or he.fit_pairs), fit_classes, or carry '
                             'delete-one-block values on the same blocks')
    if v_p not in fit.components:
        raise ValueError('the filled fit has no component %r (components %s)' % (v_p, fit.components))
    k = fit.components.index(v_p)
    return float(fit.estimates[k]), np.asarray(fit.loo[:, k]), fit, rows


def direct_population_correlation(contrast, filled, *, v_p='p'):
    """Genome-wide correlation of direct and population effects (design section 10.1),

        r = (2 v_o + v_op) / sqrt(2 v_o (2 v_o + 2 v_op + v_p)),

    with v_o from sibling regression and 2 v_o + v_op from the Mendelian contrast (both in a
    ContrastResult of `fit_contrast`) and v_p from the filled-matrix fit (an HEPairsResult, an
    RDRResult of rdr.fit with sparse matrices and method='he', or a ClassFitResult; `v_p` names
    its component).  In the class coefficients, r = (theta_TT - theta_x) /
    sqrt((theta_TT - 2 theta_x + theta_UU) theta_TT), the correlation of beta and beta + gamma.

    All three inputs must be on the same jackknife blocks (hash blocks of one set of family
    labels and the same n_blocks: pass groups=family, blocks='hash' to the filled fit); this
    is checked on the people the fits share.  r is recomputed in every delete-one-block
    replicate (a replicate where it is undefined, a square root of a negative number, takes
    the full-sample value and is counted in n_blocks_undefined); its SE is the jackknife SE.

    r_bias is the second-order (delta-method) bias of the ratio, 1/2 tr(H S), H the Hessian of
    r in (v_o, contrast, v_p) at the estimates and S their joint jackknife covariance (from
    the shared delete-one values); r_bias_corrected = r - r_bias.  The plain jackknife bias
    (B - 1) (mean of the replicates - r) is kept as r_bias_jackknife but is not used: it also
    carries the inputs' own jackknife bias terms linearly, and those are not zero for these
    moment estimators although the estimates are unbiased (the filled fit's v_p: about 0.07
    on a true 0.2 at n of about 1500, with the projection held fixed in the deletions, as
    he.fit does).  Calibration (case D of the development study: n about 3000, v = (0.6,
    0.15, 0.2), true r 0.945, 200 phenotypes): observed bias of r +0.020 (se 0.0035); mean
    r_bias 0.020, and r_bias_corrected unbiased (mean 0.9452, z 0.0); the plain jackknife
    bias averaged 0.0075.  The jackknife covariance of the inputs is right for v_o and the
    contrast (ratios 1.00, 1.04) and overstates v_p's variance (1.8), which matters little
    here.  The jackknife SE of r is conservative there (SE/SD about 1.3).
    No sample-overlap correction is applied: the inputs are moment regressions with the noise
    in the response, so their point estimates are unbiased.

    Several phenotypes: lists of contrast and filled fits (as fit_contrast and rdr.fit return for
    an (n, T) phenotype) give a list of results, phenotype by phenotype."""
    if isinstance(contrast, (list, tuple)):              # several phenotypes, fit by fit
        if not isinstance(filled, (list, tuple)) or len(filled) != len(contrast):
            raise ValueError('with a list of contrast fits, filled must be a list of the same length')
        return [direct_population_correlation(c_, f_, v_p=v_p) for c_, f_ in zip(contrast, filled)]
    if not isinstance(contrast, ContrastResult):
        raise ValueError('contrast must be a ContrastResult (rdr_ibd.fit_contrast)')
    vp, loo_vp, fit, rows = _filled_vp(filled, v_p)
    B = contrast.n_blocks
    if len(loo_vp) != B:
        raise ValueError('the fits use different numbers of jackknife blocks (%d and %d)' % (B, len(loo_vp)))
    if fit is not None:
        if fit.block_method != 'hash' or contrast.fit.block_method != 'hash':
            raise ValueError("both fits must use hash blocks of the family labels (blocks='hash')")
        ra, ba = _block_map(contrast.fit)
        rb, bb = _block_map(fit, rows)
        common, ia, ib = np.intersect1d(ra, rb, return_indices=True)
        if len(common) == 0:
            raise ValueError('the fits share no individuals')
        if np.any(ba[ia] != bb[ib]):
            raise ValueError('the fits place some people in different jackknife blocks: use the same family '
                             'labels (groups=) and n_blocks')
    vo, c = contrast.v_o, contrast.contrast
    loo_vo, loo_c = np.asarray(contrast.loo_v_o), 4.0 * np.asarray(contrast.loo_slope)

    def corr(vo_, c_, vp_):
        pop = 2.0 * c_ - 2.0 * vo_ + vp_                   # 2 v_o + 2 v_op + v_p
        with np.errstate(invalid='ignore', divide='ignore'):
            return c_ / np.sqrt(2.0 * vo_ * pop)
    r = float(corr(vo, c, vp))
    lr = np.asarray(corr(loo_vo, loo_c, loo_vp), dtype=np.float64)
    bad = ~np.isfinite(lr)
    if np.isfinite(r):
        lr = np.where(bad, r, lr)
    f_ = (B - 1) / B

    def jse(a):
        return float(np.sqrt(f_ * np.sum((a - a.mean()) ** 2)))
    r_se = jse(lr) if np.isfinite(r) else np.nan
    bias_jk = float((B - 1) * (lr.mean() - r)) if np.isfinite(r) else np.nan
    # second-order bias 1/2 tr(H S) from the joint jackknife covariance of the three inputs
    x0 = np.array([vo, c, vp], dtype=np.float64)
    L = np.column_stack([loo_vo, loo_c, loo_vp])
    Dl = L - L.mean(axis=0)
    Sjk = f_ * Dl.T @ Dl
    bias = np.nan
    if np.isfinite(r):
        h = 1e-4 * np.maximum(np.abs(x0), 1e-3)
        H = np.zeros((3, 3))
        for a in range(3):
            for b_ in range(3):
                ea, eb = np.eye(3)[a] * h[a], np.eye(3)[b_] * h[b_]
                H[a, b_] = (corr(*(x0 + ea + eb)) - corr(*(x0 + ea - eb)) - corr(*(x0 - ea + eb))
                            + corr(*(x0 - ea - eb))) / (4.0 * h[a] * h[b_])
        bias = float(0.5 * np.sum(H * Sjk))
    pop, lpop = 2.0 * c - 2.0 * vo + vp, 2.0 * loo_c - 2.0 * loo_vo + loo_vp
    vop, lvop = c - 2.0 * vo, loo_c - 2.0 * loo_vo
    return CorrelationResult(
        r=r, r_se=r_se, r_bias=bias, r_bias_corrected=r - bias, r_bias_jackknife=bias_jk, v_o=float(vo), v_o_se=jse(loo_vo),
        contrast=float(c), contrast_se=jse(loo_c), v_p=vp, v_p_se=jse(loo_vp), v_op=float(vop), v_op_se=jse(lvop),
        var_pop=float(pop), var_pop_se=jse(lpop), n_blocks=int(B), n_blocks_undefined=int(bad.sum()), loo_r=lr)
