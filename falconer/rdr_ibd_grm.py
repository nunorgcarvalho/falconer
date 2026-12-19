r"""RDR-IBD relationship matrices: one pass over IBD segments through the carrier maps of the
transmission chain (design `notes/fam_impute/rdr_ibd_design.md` sections 2.2, 2.3, 3, 4, 10
and 11; D-0181, D-0190).

    from falconer import rdr_ibd_grm as G
    cm = G.trace_cohort(fam, segments, maps, labels, ids=ids)      # carrier maps of every couple
    ps = G.segment_pass(cm, segments)                              # one pass -> PairSums
    # at scale: ps = G.segment_pass(cm, segments, focal=G.select_focal(G.people_table(cm)))
    tab, people = ps.table(), ps.people()                          # pair table, person table
    cal = G.calibrate_fill(ps)                                     # fill slope by hiding
    R = G.assemble(ps, fill='calibrated', calibration=cal, focal=G.select_focal(people))
    ind = G.indicators(fam, ps.ids, ids=ids)                       # sibling, mate pair

Names (D-0181): RDR-IBD builds the matrices of relatedness disequilibrium regression from IBD
segments ("IBD" is always inherited segments; "background IBD" is IBD between people with no
link in the known pedigree); RDR-IBS (`falconer.grm.rdr`) from genotype cross products.  The
fits are in `falconer.rdr` (`rdr.fit`, dense or sparse) and `falconer.rdr_ibd` (the
haplotype-class estimators, whose pair-table format this module writes).

Units and classes
-----------------
The **analysis people** are the genotyped people with IBD calls.  For a person i whose parents
are a couple of the graph, T_i are the two parental haplotypes i received and U_i the two it
did not (design section 1).  The transmission chain names them per position as **roles**
(mother's or father's transmitted or untransmitted allele relative to i; step 1,
`fam_impute.transmission.read_ibd`) and its carrier map says which genotyped haplotype carries
each role there, with posterior q (one designated carrier per class).  Here every role becomes
a **unit** (person, kind, parental side), kind T or U; a third kind, Tc, is T weighted by the
coverage of the same side's U (for the Mendelian contrast).  Where i has no map (no parents
in the graph, a failed chromosome, a dropped span of the chain) its own two haplotypes are its
T units, by caller index.  Each unit is a set of linear pieces on carrier haplotypes.

For two people i < x and two sets of haplotypes A, B, D_AB is the sum over haplotype pairs of
the share of the unmasked genome on which they are IBD, so D_{T_i T_x} = 4 K_ix.  The pass
accumulates, per pair, the posterior means

    D_TT, D_UT = D_{U_i T_x}, D_TU = D_{T_i U_x}, D_UU,
    D_TcT = sum over i's sides of D(T_i^side, T_x) on the stretches where U_i^side is covered,
    D_TTc likewise from x's side,

each only where the U units are covered (a U unit has q = 0 where its class has no carrier).
The Mendelian contrasts of the fit path are C_i = D_TcT - D_UT and C_x = D_TTc - D_TU.

**How coverage boundaries cut segments.**  Every integral is pointwise along the chromosome:
at position y a segment adds q_u(y) q_u'(y).  So a segment that runs from a covered into an
uncovered stretch of U_i^side adds to D_UT and to D_TcT only over its covered part, and both
terms of the contrast are cut at the same point (the T term is weighted by the same
P(U_i^side covered)(y) that bounds the U term), whatever the segment's length; the uncovered
remainder adds to D_TT only.  With a sharp posterior the cut is at the chain's breakpoint;
near a breakpoint both terms are weighted by the same linear posterior.  (The design's
remaining linkage caveat, that the uncovered part of D_TT moves with the covered contrast, is
about D_TT, not C_i.)

**Posterior means.**  Every class is the posterior mean given the chain's data, never a hard
call.  Where the map does not know which of i's own two haplotypes came from which parent
(the T carriers of both sides at q = 1/2 on each own haplotype; about one mapped person in
five somewhere in a small inbred simulated population), T_i^side, and so D_TcT and C_i, are
averages over the two assignments.  The contrast is linear in the indicators
1[T_i^side on h] 1[U_i^side covered], a product of two indicators of the same hidden state, so
its expectation is the JOINT posterior P(T_i^side on h, U_i^side covered | data)
(`CarrierMap.q_covered`), not the product of the two marginals.  With the joint, C_i is the
expected contrast given the data: each term is still a true transmitted-minus-untransmitted
difference of one parent, mean zero over transmissions, and a regression on the conditional
expectation estimates the same slope (with less precision).  The product of marginals is not
that expectation: a proband with one genotyped full sibling, on an IBD1 stretch whose side is
unresolved, gets weight 1/2 on the haplotype it shares with the sibling (joint: 0, that
parent's other allele is carried by nobody) and 1/2 on the unshared one (joint: 1), which
shrinks Var(C_i) to 3/4 of the true one and scales the fit_contrast slope by 4/3 there
(audit B4 #1, D-0244; about +0.25 v_o leaked into v_op at the validation pilot's coverage).
Maps made before `q_covered` fall back to the product, with a warning.
The untransmitted classes of full siblings in a window whose parents are related are
posterior means in the same way.

The pass (design 2.2, 2.3)
--------------------------
A segment between haplotypes (a, h) and (b, h') on [s, e] adds, for every unit u with a piece
on (a, h) and every unit u' of another person with a piece on (b, h'), the integral of
q_u q_u' over the overlap (exact: both are linear on the overlap).  Two units carried by the
**same** haplotype at a position are IBD there without any segment (for example a proband's
untransmitted maternal allele and her mother's own haplotype); the pass adds that
**coincidence** term too, so parent-offspring pairs and the like are exact.  Segments with an
end outside every unit (in a masked region, or between people who carry nothing of interest)
add nothing.  Exact up to the chain's site interpolation given correct segments; the one
approximation is the product of two posteriors of different windows (design 2.2), which is
exact when both are sharp.

**Pairs within one window.**  When i and x are both probands of mate pairs of one traced window
(full siblings, half siblings, and, with `pair_targets`, cousins and avuncular pairs; design
2.4) and the window constrains their pair (it is not among the pairs the chain leaves
unconstrained because they are related through people outside the window, design 3.4.1;
there the window's kinship is the pedigree prior, not the data), their classes come from that
window's kinship (`WindowKinship.classes`) instead: only the chain knows the identity of
alleles that nobody carries (two siblings' shared untransmitted allele).  The window's
integrals cover its intervals; they are scaled up to the chromosome's unmasked length (a ratio
fill over the chain's dropped spans, usually none).  The window of i's or x's own couple is
used when it qualifies; otherwise the first window that does.  Such pairs have the whole of
every class observed (`window` share in the pair table, exposure 1 there).

The window's kinship is the chain's, which treats the window's ungenotyped founders (the
latent parents) as unrelated: it leaves out background IBD between and within those founders,
which the segment pass counts for pairs in different windows.  Window pairs therefore come out
short by about half their parents' own IBD.  In the validation pilot (a population with a long
history and dense background IBD, segments at 4 cM) full-sibling pairs were short on average
by about 17 cM in D_TT and about 34 cM in D_UT, and the shortfall regressed on the parents' own
IBD with slope about -0.4 (about -0.5 expected).  This is not corrected here; `max_window`
(default 0) in `rdr_ibd.fit_classes` and `fit_contrast` leaves window pairs out.

**Couples with both parents genotyped** have no latent member and no chain window.  Their
children's roles are read directly from the parent-offspring segments: on a stretch where the
child's haplotype h is IBD with the mother's haplotype g, the mother's T is the child's (child,
h) and her U is (mother, 1 - g), with q = 1.  Stretches where only one parent's transmission
is known are left to the own-haplotype rule.

Coverage and the person table
-----------------------------
Per person and parental side, the covered length of U is the integral of P(covered)
(**expected** coverage).  The **certain** coverage (finding 1 of step 1: a parent's sibling or
a cousin gives about 1/2 everywhere, not half the genome for certain) is counted on the
parental sum (validation decision D1): per position, the largest k in 0, 1, 2 such that at
least k of the two untransmitted alleles are covered with posterior at least 1 - `certain_tol`
(from `CarrierMap.uncovered_both`, the joint posterior of the two parents' U), integrated.  A
stretch where exactly one of them is covered, whichever parent's (a sibling IBD1 with the
person, both parents latent), counts half: a person with one genotyped full sibling comes out
near 1/2 (1/4 from IBD0 stretches, 1/4 from IBD1 stretches), as the expected coverage does.
Counted per parent's role instead (`coverage_certain_role`), the IBD1 stretches count only
where the chain resolves the side (about 0.28 in the validation pilot).  `people()` reports
these as shares of the two U haplotypes, the length each person is mapped, and sibship and
family labels.  For a pair in different windows the observed exposure of D_UT is i's expected
coverage (`e_UT` in the pair table), of D_UU the product of the two coverages (positions of
two families' coverage are independent), and 1 within one window.

Fill and calibration (design section 3, D-0190 (1))
---------------------------------------------------
In shares of the genome, the full exposure of a class is 4 (haplotype pairs).  With mu the
mean IBD rate per haplotype pair, r the pair's observed rate (all classes, observed parts) on
exposure E = 4 (1 + e_UT + e_TU + e_UU), the uncovered part of class k is filled with
4 (1 - e_k) m:

  * mean fill: m = mu (0 after centering);
  * ratio: m = the class's own observed rate (mu where it has no exposure);
  * calibrated fill: m = mu + w(E) (r - mu), w(E) = tau^2 / (tau^2 + sigma^2 / E).

`calibrate_fill` estimates mu, tau^2 (variance of pair-specific rates) and sigma^2 (sampling
variance per unit exposure) by hiding: a random part of the genome (blocks of `block_cm`, share
`holdout`, `segment_pass`) is held out; for every pair in different windows, the rate y of
its held-out covered untransmitted IBD (D_UT + D_TU there, exposure F) is compared with its
observed rate r on the rest (exposure E):

    E[(r - mu)(y - mu)] = tau^2,       E[E (r - mu)^2] = E tau^2 + sigma^2,

with tau^2 the F-weighted mean of (r - mu)(y - mu) and sigma^2 the mean of
E ((r - mu)^2 - tau^2), over all pairs (pairs without any IBD in closed form from per-person
sums).  The slope of held-out on observed rates is reported too (F-weighted least squares, the
design's w), and all with delete-one-block jackknife standard errors over hash blocks of
family labels (the blocks of `falconer.relreg.assign_blocks`).

**D_UU's own slope.**  The fill weight above is calibrated on D_UT + D_TU, whose held-out part
needs one member covered; D_UU's needs both.  `calibrate_fill` also estimates D_UU's covariance
with the observed rate on its own, tau2_uu (the F_u-weighted mean of (r - mu)(y_UU - mu) over the
pairs covered on both sides, F_u = 4 c1_i c1_x / t1 the held-out exposure), and its held-out mean
mu_uu as a diagnostic.  With uu='separate' D_UU is filled with w_uu(E) = w(E) tau2_uu / tau2
(the default of `class_map`, `fill_classes` and `assemble`; uu='pooled' gives the slope of
D_UT + D_TU).
In a population where the classes of two families are exchangeable, tau2_uu = tau2.

**The class map of the calibrated fill** (`class_map`; [M52-design]'s ruling on the class
map).  The class regression (`falconer.rdr_ibd.fit_classes`) solves the moment equations
M b = t of `falconer.he.fit_pairs`, t_a = tr(P A_a P V P).  If the covariance is
V = sum_k theta_k S_k (S = (D_TT, D_UT + D_TU, D_UU) the true class sums), then b = M^-1 T theta
exactly, T_ak = tr(P A_a P S_k): the map is whatever the estimator's own equations give, with
the same projection, set of pairs and weights, and M and T run over every fitted column
(environment and other extra components included); L is the class block of M^-1 T.  S_k is
replaced by its calibrated fill, which needs only tr(P A_a P (S_k - S_k^fill)) = 0 for every
column: the fill error orthogonal to each observed column, not small pair by pair.  `class_map`
returns the fill (`ClassMap`): the filled sums of the listed pairs, and, for the pairs without
IBD (observed classes 0, exposures from the two coverages), the fill
4 (1 - e_k) mu (1 - w(E)) as a low-rank form (it depends on (1 + c_i)(1 + c_x) only;
Chebyshev interpolation in one coverage, error near machine precision).  fit_classes computes
T with these as `targets` of fit_pairs.  An averaged map (the pairs' fill slopes on every row,
the map before December 2026) and an ordinary least-squares projection of the filled sums on
the columns (with an intercept) are different estimators' maps: the first biased v_op by about
+0.15 in the validation, the second (dropped in review) moved v_o, v_op and v_p by
(+0.105, -0.320, +0.459) in the HE-exact emulation.

**The threshold term.**  Phenotypes follow all IBD, the calls only the segments above the
caller's threshold m.  The short IBD of a haplotype pair is s = s_bar(rho) + lam (b - b_bar) +
noise, b the pair's long IBD: one lam for every kind of haplotype pair, and the rest the same
for all haplotype pairs of a pair of families (transmitted or not: true in expectation by
Mendelian exchange).  The classes hold 4, 8, 4 haplotype pairs, so V^all = (1 + lam) V^m +
Z (theta_TT + 2 theta_x + theta_UU), Z = 4 s_bar, and b = ((1 + lam) L_HE + q [1, 2, 1]) theta,
q = M^-1 z, z_a = tr(P A_a P Z), the same HE weighting; it stays rank one.  Z comes from SNP
relatedness, Z = 2 R^IBS_oo - (1 + lam) D_TT (fit_classes(grm=, lam=)), assuming SNP
relatedness measures all IBD with slope 1 (design section 15.4, caveat 5); its noise is
independent of the columns and averages out in the trace.  lam is kappa_ibs over the pairs whose
chosen side is covered by full siblings only (`falconer.rdr_ibd.linkage_kappa`), where the
called long IBD has no coverage boundary; the overall kappa_ibs where that subset is thin.  [1, 2, 1] theta =
(2 v_o + 4 v_op + 4 v_p) / 4 (design section 15's factor).

**Standard errors of the map.**  fit_classes(map_se=True, the default) recomputes the map in
every jackknife block: M, T and z less the block's pairs, and T at the calibration's own
delete-one-block values (mu, tau2, sigma2, tau2_uu; to first order, from finite-difference
targets).  With se='jackknife' the estimates and the map are deleted together; with 'sandwich'
the map's jackknife covariance (b fixed) is added to the sandwich (`ClassFitResult.v_cov_map`).
The calibration's blocks line up with the fit's when both are hash blocks of the same labels
(calibrate_fill's default groups and fit_classes' family units agree).

**The coverage-masked fill** (`mask_pass`, `masked_fill`; [M52-design]'s ruling of
2026-12-19).  Write each class sum as observed plus hidden, S_k = K_k + H_k.  K_k is a fitted
column (or a sum of two), so L_HE = M^-1 T = I_obs + G with G_.k = M^-1 tr(P A_a P H_k): the map
needs only the HE regression of each class's hidden part on the fitted columns.  The calibrated
fill gets G from hiding genome blocks, and in the validation it missed in two ways: segments
longer than a block straddle the split (tau2 and so every cross-column loading too high), and
one pooled rate cannot give a class its own-column loading.  The masked fill estimates G
directly.  `mask_pass` removes the coverage of one covered parental side of a share of the
people (`mask_coverage`) and passes the segments again over the pairs with a masked member, so
the parts that masking hides are known: H^known_k = K_k - K_k^mask.  For each hidden type (the
hidden part of D_UT + D_TU, one side hidden, and of D_UU) `masked_fill` solves the class fit's
own moment equations (`falconer.he.fit_pairs`, the same set of pairs, sibships and window pairs
out) of H^known_k on predictors that are the observed rates of the masked data times the
exposure masking hid, 4 (e_k - e_k^mask): the mean term (rate 1), the rate of D_TT (D_TT / 4),
of D_UT + D_TU (over 4 (e_UT + e_TU)) and of D_UU (over 4 e_UU).  The coefficients g are
separate for the three coverage patterns of a pair (A: both members covered, all three rates
observed; B: one, no D_UU rate; C: neither, only D_TT's), a member counting as covered at an
expected coverage of at least `min_coverage`.  Because the predictors are rates scaled by the
hidden exposure, g carries over to the truly hidden parts: H_k = 4 (1 - e_k) sum_r g_kr rate_r
on every pair (`MaskedFill`; for pairs without IBD only the mean term, in low rank), and
fit_classes builds T_ak = M_ak + tr(P A_a P H_k) from it as from a `ClassMap`.  No tau2, w or
pooled rate enters, and the orthogonality holds by construction on the masked sample.  The one
assumption: given the observed rates, masked sides resemble truly uncovered ones (coverage is
set by which relatives are genotyped, not by IBD with unrelated families; the pairs within a
family are out of the fit already).  The SEs of g (delete-one-block values on the class fit's
blocks) are propagated into the map as the calibration's are.

**That assumption fails; the masked fill is opt-in and experimental.**  Coverage is not missing
at random: a masked side has genotyped relatives by construction, so it carries far more hidden
IBD than a truly uncovered side.  On a validation cohort (no phenotypes; true hidden parts
known) the own-rate coefficients from masking were 0.36 (D_UU) and 0.49 (D_UT + D_TU), against
0.11 and 0.32 in the regression of the true hidden parts, and the map was off entry by entry by
up to +0.5 (the D_UU own loading).  With one side masked these errors happen to cancel in v
(emulation errors in (v_o, v_op, v_p) of (+0.06, -0.04, -0.00)); masking every covered side of
a person (`mask_pass(sides='both')`) gives a closer map but a worse v (+0.03, -0.09, +0.09),
because no masked person then has both members covered (pattern A falls back to B).  The
calibrated fill (`ClassMap`) stays the default map.

Assembly (design sections 1 and 4)
----------------------------------
From the filled classes, with K0 the mean of D_TT / 4 over the analysis pairs,

    R_oo = (D_TT / 2 - 2 K0) / (1 - K0),
    R_op = (D_TT / 2 + (D_UT + D_TU) / 4 - 4 K0) / (1 - K0),
    R_pp = ((D_TT + D_UT + D_TU + D_UU) / 4 - 4 K0) / (1 - K0),

Young et al.'s matrices with unit diagonal (set to 1).  Dense output fills every pair.  Sparse
output stores the pairs with any IBD, uncentered (the HE intercept absorbs the constant 4 K0 /
(1 - K0)); a pair without IBD has the filled value of zero observed IBD, which depends on the
two coverages (mean fill: 4 mu (3 - c_i - c_x - c_i c_x) for R_pp's numerator); `assemble`
returns it as a low-rank part (`AssembledR.low_rank`) for the fit path to add.

The pair table (`PairSums.table`; the format of `falconer.rdr_ibd`)
------------------------------------------------------------------
One row per unordered pair of analysis people with any IBD (i < x, no duplicates; unlisted
pairs are 0): i, x (rows of `ids`); D_TT, D_UT, D_TU, D_UU, C_i, C_x as above, shares of the
unmasked genome summed over haplotype pairs; e_UT, e_TU, e_UU the observed share of each
class's exposure; window, the share of the genome on which the row comes from a window.  The
person arrays come separately (`PairSums.people`): coverage (expected), coverage_certain
(counted on the parental sum) and coverage_certain_role (per parent) (covered shares of the two
untransmitted haplotypes), coverage by side, mapped share,
sibship (the parents' couple) and family (extended family: connected components of the pairs
that a window constrains, joined with sibships; pairs within a family are relatives whose
classes relate differently to the unobserved parts, such as cousins).

Scale
-----
Units are built per chromosome; segments stream in chunks (`segment_pass(chunk=...)`); the
accumulator holds one row per pair with IBD (13 floats).  `segment_pass(by_chrom=True)`
returns one `PairSums` per chromosome, each a summable part of the genome-wide result (shares
are of the whole unmasked genome; `combine` sums them, `PairSums.save` / `load` write them),
so a large cohort is processed and stored chromosome by chromosome.  The cost is linear in the
segments times the pieces per carrier haplotype; see the tests and the task log for timings.

Only the analysis pairs (at least one focal member, D-0190 (2)) enter the fit, and most
background IBD links two people neither of whom is focal.  `segment_pass(focal=)` (with
`select_focal(people_table(cmaps))`, which needs only the maps) joins a segment only in the
blocks where one of its haplotypes carries a unit of a focal person and drops the other
pairs; the analysis pairs come out exactly as in the full pass, `calibrate_fill` and
`assemble` take the pair universe from `PairSums.focal`, and the dense output marks the
pairs of two non-focal people NaN (not computed).

One carrier per class
---------------------
Each role uses one designated carrier (step 1).  A union over the carriers of a class (every
genotyped haplotype that carries the role there, as when several offspring each carry a
parent's transmitted allele in turn) would take, per role, the set of carrier pieces with
their posteriors, a join of a segment against each, and the union of the covered intervals
(the probability that some carrier covers the role, not the sum) before the class integrals;
the expected coverage would rise where the designated carrier's posterior is diffuse but
another carrier is certain.  Not built; the step 1 coverage figures bound the gain.
"""
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps

__all__ = ['CohortMaps', 'PairSums', 'FillCalibration', 'AssembledR', 'ClassMap', 'trace_cohort',
           'segment_pass', 'calibrate_fill', 'fill_classes', 'class_map', 'banded_table',
           'coverage_bands', 'assemble', 'indicators', 'select_focal', 'people_table', 'CLASS_MAP_PARAMS',
           'mean_rate', 'combine', 'CLASSES', 'MaskedPass', 'MaskedFill', 'mask_coverage', 'mask_pass',
           'masked_fill']

CLASSES = ('TT', 'UT', 'TU', 'UU', 'TcT', 'TTc')
_T, _U, _TC = 0, 1, 2
# class of a unit pair (kind of the first person's unit, kind of the second's); -1: not used
_CLS = np.full((3, 3), -1, np.int64)
_CLS[_T, _T], _CLS[_U, _T], _CLS[_T, _U], _CLS[_U, _U] = 0, 1, 2, 3
_CLS[_TC, _T], _CLS[_T, _TC] = 4, 5
_NK = 6                                               # units per person: 3 kinds x 2 sides


# ---- cohort maps ------------------------------------------------------------------------------

@dataclass
class CohortMaps:
    """The carrier maps of a cohort (`trace_cohort`).

    ids             (n,) analysis people (genotyped, with calls), the row order of every output
    chroms          chromosome names;  length {chrom: cM};  mask {chrom: [(start, end)] cM}
    couple_of       {person id: couple index} for people whose parents are a traced couple
    carriers        {(couple, chrom): CarrierMap} of the couple's own mate pair (step 1)
    kinships        {(couple, chrom): WindowKinship} of the couple's window (every mate pair)
    status          {couple: {chrom: status}} ('ok', 'direct', or the trace's failure)
    unconstrained   {(couple, chrom): set of (id, id)} genotyped pairs the window leaves
                    unconstrained (related through people outside it; design 3.4.1)
    seconds         wall time of the tracing"""
    ids: np.ndarray
    chroms: list
    length: dict
    mask: dict
    couple_of: dict
    carriers: dict
    kinships: dict
    status: dict
    unconstrained: dict = field(default_factory=dict)
    seconds: float = 0.0

    def unmasked(self, chrom):
        return float(self.length[chrom] - sum(b - a for a, b in self.mask.get(chrom, [])))

    @property
    def L(self):
        """Total unmasked length (cM)."""
        return float(sum(self.unmasked(c) for c in self.chroms))

    @classmethod
    def merge(cls, parts):
        """One `CohortMaps` from parts traced separately (`trace_cohort(couples=...)` on
        disjoint sets of couples of one cohort, e.g. in parallel jobs)."""
        parts = list(parts)
        p0 = parts[0]
        out = cls(ids=p0.ids, chroms=p0.chroms, length=p0.length, mask=p0.mask, couple_of={},
                  carriers={}, kinships={}, status={}, unconstrained={},
                  seconds=sum(p.seconds for p in parts))
        for p in parts:
            if not np.array_equal(p.ids, p0.ids):
                raise ValueError('parts of different cohorts')
            for name in ('couple_of', 'carriers', 'kinships', 'status', 'unconstrained'):
                getattr(out, name).update(getattr(p, name))
        return out


def _mask_spans(masked_regions, chrom):
    if masked_regions is None:
        return []
    if hasattr(masked_regions, 'spans'):
        return [(float(a), float(b)) for a, b in masked_regions.spans(chrom)]
    return [(float(a), float(b)) for a, b in masked_regions.get(chrom, [])]


def trace_cohort(fam, segments, maps, labels=None, *, ids=None, degree=3, extra=True,
                 couples=None, masked_regions=None, called=None, progress=None, **trace_kw):
    """Trace every couple with a genotyped child and read its carrier map and window kinship
    (`fam_impute.transmission.trace_couple`, `read_ibd`); couples with both parents genotyped
    get a direct map from the parent-offspring segments (module notes).

    fam, segments, maps, labels, ids   as `trace_couple` (`SegmentIndex`, `SexMaps`)
    degree          window degree (default 3)
    extra           trace with the other mate pairs' latent parents as targets
                    (`pair_targets`, design 2.4), so that cousins and avuncular pairs get
                    window kinships; False: one mate pair per window
    couples         couple indices to trace (default every couple with a genotyped child)
    masked_regions  `RegionMask` or {chrom: [(start, end)]}: passed to the chain and left out
                    of every length
    called          ids with IBD calls (default every genotyped person)
    progress        callable(done, total) or None
    other keywords go to `trace_couple`"""
    from .fam_impute.transmission import trace_couple, read_ibd, couple_pairs, pair_targets
    from .fam_impute.transmission._carriers import node_index
    t0 = time.time()
    if ids is None:
        lb = getattr(fam, 'labels', None)
        ids = np.asarray(lb).astype(str) if lb is not None else np.arange(fam.n_nodes).astype(str)
    ids = np.asarray(ids).astype(str)
    gen = np.asarray(fam.genotyped, bool)
    anal = ids[gen]
    if called is not None:
        cs = set(map(str, called))
        anal = np.array([p for p in anal if p in cs], dtype=str)
    chroms = [str(c) for c in maps.chroms]
    length = {c: float(maps.length(c)) for c in chroms}
    mask = {c: _mask_spans(masked_regions, c) for c in chroms}
    cp = fam.couples()
    if couples is None:
        couples = [c for c in range(cp.mother.size) if gen[cp.children_of(c)].any()]
    couple_of, carriers, kinships, status, uncon = {}, {}, {}, {}, {}
    aset = set(anal.tolist())
    kw = dict(trace_kw)
    given = kw.pop('windows', None)
    nodes = node_index(ids)
    if masked_regions is not None:
        kw['masked_regions'] = masked_regions
    if called is not None:
        kw['called'] = called
    for n_done, c in enumerate(couples):
        c = int(c)
        kids = [str(ids[v]) for v in cp.children_of(c).tolist() if gen[v] and str(ids[v]) in aset]
        if not kids:
            continue
        for k in kids:
            couple_of[k] = c
        M, F = int(cp.mother[c]), int(cp.father[c])
        if gen[M] and gen[F] and str(ids[M]) in aset and str(ids[F]) in aset:
            st = {}
            for ch in chroms:
                cm = _direct_map(segments, ch, str(ids[M]), str(ids[F]), kids)
                if cm is not None:
                    carriers[(c, ch)] = cm
                st[ch] = 'direct' if cm is not None else 'no_segments'
            status[c] = st
        else:
            # the couple's base windows by degree, computed once and shared by the trace and
            # the readout (couple_window is deterministic)
            wins = _Windows(fam, c) if given is None else given
            et = pair_targets(fam, c, degree, window=wins[degree]) if extra else None
            ct = trace_couple(fam, c, segments, maps, labels, ids=ids, degree=degree,
                              extra_targets=et, windows=wins, **kw)
            st = {}
            if ct is not None:
                for ch, r in ct.chroms.items():
                    st[str(ch)] = r.status
                    if r.status != 'ok':
                        continue
                    w = wins[r.degree if r.degree > 0 else 3]
                    pr = couple_pairs(fam, c, r, ids, extra=extra, window=w, nodes=nodes)
                    cmap, wk = read_ibd(r, pr, carrier_pairs=[0])
                    carriers[(c, str(ch))] = cmap
                    kinships[(c, str(ch))] = wk
                    uncon[(c, str(ch))] = {tuple(sorted((str(a), str(b))))
                                           for a, b in (r.unconstrained or [])} | \
                        {tuple(sorted((str(a), str(b)))) for a in (r.uncalled or [])
                         for b in wk.entities}
            status[c] = st
        if progress is not None:
            progress(n_done + 1, len(couples))
    return CohortMaps(ids=anal, chroms=chroms, length=length, mask=mask, couple_of=couple_of,
                      carriers=carriers, kinships=kinships, status=status,
                      unconstrained=uncon, seconds=time.time() - t0)


class _Windows(dict):
    """{degree: `couple_window(fam, couple, degree)`}, each computed on first use."""

    def __init__(self, fam, couple):
        super().__init__()
        self.fam, self.couple = fam, int(couple)

    def __missing__(self, d):
        from .fam_impute.transmission._window import couple_window
        w = self[d] = couple_window(self.fam, self.couple, int(d))
        return w


def _stretches(ps, code):
    """(start, end, child hap, parent hap) of the parent-offspring segments on chromosome
    `code`, sorted, overlaps (an autozygous parent) resolved to the first."""
    m = ps.chrom == code
    s, e, hc, hp = ps.start[m], ps.end[m], ps.hap_x[m], ps.hap_y[m]
    o = np.argsort(s, kind='stable')
    out = []
    for a, b, x, y in zip(s[o].tolist(), e[o].tolist(), hc[o].tolist(), hp[o].tolist()):
        if out and a < out[-1][1]:
            if b <= out[-1][1]:
                continue
            a = out[-1][1]
        out.append((a, b, int(x), int(y)))
    return out


def _direct_map(segments, chrom, mother, father, kids):
    """A `CarrierMap` for the children of two genotyped parents, from their segments (module
    notes): intervals where both parents' transmissions are known, q = 1."""
    from .fam_impute.transmission import CarrierMap, MatePair
    chs = list(np.asarray(segments.chroms).astype(str))
    if chrom not in chs:
        return None
    code = chs.index(chrom)
    roles, cols, iv_all = [], [], []
    per_kid = []
    for k in kids:
        st = [_stretches(segments.pair(k, p), code) for p in (mother, father)]
        if not st[0] or not st[1]:
            per_kid.append(None)
            continue
        per_kid.append(st)
    if all(p is None for p in per_kid):
        return None
    # common refinement of every kid's stretches: elementary pieces
    cuts = sorted({x for st in per_kid if st is not None for side in st for a, b, _, _ in side
                   for x in (a, b)})
    if len(cuts) < 2:
        return None
    cuts = np.array(cuts)
    mid = 0.5 * (cuts[:-1] + cuts[1:])

    def state(side, x):
        for a, b, hc, hp in side:
            if a <= x < b:
                return hc, hp
        return None
    # a piece is mapped when every kid with stretches has both transmissions there
    rows = []
    for j, x in enumerate(mid.tolist()):
        sts = []
        for st in per_kid:
            if st is None:
                sts.append(None)
                continue
            a, b = state(st[0], x), state(st[1], x)
            if a is None or b is None or a[0] == b[0]:
                sts = False
                break
            sts.append((a, b))
        rows.append(sts)
    pieces = [(cuts[j], cuts[j + 1], r) for j, r in enumerate(rows) if r]
    if not pieces:
        return None
    # merge adjacent pieces with the same states into intervals
    ivs = []
    for a, b, r in pieces:
        if ivs and ivs[-1][1] == a and ivs[-1][2] == r:
            ivs[-1] = (ivs[-1][0], b, r)
        else:
            ivs.append((a, b, r))
    people = list(kids) + [mother, father]
    rank = {p: q for q, p in enumerate(people)}
    hap_index = {}

    def hcol(pid, h):
        key = (pid, int(h))
        if key not in hap_index:
            hap_index[key] = len(hap_index)
        return hap_index[key]
    kept = [k for k, st in zip(kids, per_kid) if st is not None]
    R = 4 * len(kept)
    role_proband = np.repeat(np.array(kept, dtype=object), 4)
    role_parent = np.tile(np.array([0, 0, 1, 1]), len(kept))
    role_tr = np.tile(np.array([True, False, True, False]), len(kept))
    K = 2 * len(ivs)
    pos = np.array([x for a, b, _ in ivs for x in (a, b)], float)
    interval = np.repeat(np.arange(len(ivs)), 2)
    istart = np.repeat(np.array([a for a, _, _ in ivs]), 2)
    iend = np.repeat(np.array([b for _, b, _ in ivs]), 2)
    entries = {}
    unc = np.ones((K, R))
    for t, (a, b, r) in enumerate(ivs):
        kk = 0
        for k, stt in zip(kids, r):
            if stt is None:
                continue
            for side, par in ((0, mother), (1, father)):
                hc, hp = stt[side]
                for tr, (pid, h) in ((True, (k, hc)), (False, (par, 1 - hp))):
                    role = 4 * kk + 2 * side + (0 if tr else 1)
                    c = (role, hcol(pid, h))
                    entries.setdefault(c, np.zeros(K))[2 * t:2 * t + 2] = 1.0
                    unc[2 * t:2 * t + 2, role] = 0.0
            kk += 1
    keys = sorted(entries, key=lambda c: (rank[list(hap_index)[c[1]][0]], c[1], c[0]))
    inv = list(hap_index)
    q = np.stack([entries[c] for c in keys], axis=1) if keys else np.zeros((K, 0))
    return CarrierMap(chrom=str(chrom), pairs=[MatePair(mother, father, tuple(kept))],
                      role_pair=np.zeros(R, np.int64), role_proband=role_proband.astype(str),
                      role_parent=role_parent.astype(np.int64), role_transmitted=role_tr,
                      pos=pos, interval=interval, interval_start=istart, interval_end=iend,
                      carrier_person=np.array([p for p, _ in inv], dtype=str),
                      carrier_hap=np.array([h for _, h in inv], np.int64),
                      col_role=np.array([c[0] for c in keys], np.int64),
                      col_carrier=np.array([c[1] for c in keys], np.int64),
                      q=q, uncovered=unc, unresolved=np.zeros((K, R)),
                      uncovered_both=unc * unc[:, np.arange(R) ^ 2],
                      q_covered=q * (1.0 - unc[:, np.array([c[0] for c in keys], np.int64) ^ 1])
                      if keys else q,
                      diagnostics=dict(direct=True))


# ---- units ------------------------------------------------------------------------------------

def _complement(spans, lo, hi):
    """[lo, hi] minus the union of `spans` (sorted list of (a, b))."""
    out, x = [], lo
    for a, b in sorted(spans):
        if b <= x:
            continue
        if a > x:
            out.append((x, min(a, hi)))
        x = max(x, b)
        if x >= hi:
            break
    if x < hi:
        out.append((x, hi))
    return [(a, b) for a, b in out if b > a]


def _intervals_of(cm):
    """The map's intervals as [(first site, last site)] (cM)."""
    first = np.r_[True, cm.interval[1:] != cm.interval[:-1]]
    s0 = np.flatnonzero(first)
    s1 = np.r_[s0[1:], cm.pos.size] - 1
    return [(float(cm.pos[a]), float(cm.pos[b])) for a, b in zip(s0, s1) if cm.pos[b] > cm.pos[a]]


@dataclass
class _Units:
    """Pieces of the units on one chromosome, split at the blocks (`block` cM) and sorted by
    code = carrier haplotype (2 p + h) * nb + block index; `ucode`, `ustart`, `ucount` index
    the pieces of each code present."""
    H: np.ndarray
    unit: np.ndarray
    x0: np.ndarray
    x1: np.ndarray
    v0: np.ndarray
    v1: np.ndarray
    code: np.ndarray
    ucode: np.ndarray
    ustart: np.ndarray
    ucount: np.ndarray
    nb: int
    cov: dict          # (person, side) -> (x0, x1, v0, v1) coverage pieces of U
    mapped: np.ndarray  # (n,) mapped length on this chromosome

    def lookup(self, codes):
        """(start, count) of the pieces of each code (count 0 when absent)."""
        j = np.searchsorted(self.ucode, codes)
        jj = np.minimum(j, max(self.ucode.size - 1, 0))
        hit = (j < self.ucode.size) & (self.ucode[jj] == codes) if self.ucode.size else \
            np.zeros(np.size(codes), bool)
        return np.where(hit, self.ustart[jj], 0), np.where(hit, self.ucount[jj], 0)


def _make_units(H, U, X0, X1, V0, V1, block, length, cov=None, mapped=None, n=0):
    """`_Units` from pieces (carrier haplotype code, unit, x0, x1, v0, v1): split at the
    blocks, values interpolated, indexed by (haplotype, block)."""
    H, U = np.asarray(H, np.int64), np.asarray(U, np.int64)
    X0, X1, V0, V1 = (np.asarray(v, float) for v in (X0, X1, V0, V1))
    nb = int(np.ceil(length / block)) + 1
    row, lo, hi, k = _split(X0, X1, block)
    d = np.where(X1[row] > X0[row], X1[row] - X0[row], 1.0)
    f0 = V0[row] + (V1[row] - V0[row]) * (lo - X0[row]) / d
    f1 = V0[row] + (V1[row] - V0[row]) * (hi - X0[row]) / d
    code = H[row] * nb + k
    o = np.lexsort((lo, code))
    code = code[o]
    uc, st, ct = np.unique(code, return_index=True, return_counts=True)
    return _Units(H=H[row][o], unit=U[row][o], x0=lo[o], x1=hi[o], v0=f0[o], v1=f1[o],
                  code=code, ucode=uc, ustart=st.astype(np.int64), ucount=ct.astype(np.int64),
                  nb=nb, cov={} if cov is None else cov,
                  mapped=np.zeros(n) if mapped is None else mapped)


def _site_pieces(cm, V):
    """Linear pieces between consecutive sites of one interval: (k, x0, x1) and the values at
    both ends of every column of V (K, C)."""
    same = cm.interval[1:] == cm.interval[:-1]
    k = np.flatnonzero(same & (cm.pos[1:] > cm.pos[:-1]))
    return k, cm.pos[k], cm.pos[k + 1], V[k], V[k + 1]


def _warn_no_joint():
    import warnings
    warnings.warn('a carrier map without CarrierMap.q_covered (made before it was added): its '
                  'Tc pieces use the product of the marginal posteriors, which biases the '
                  'Mendelian contrast where the parental side is unresolved; trace the cohort '
                  'again', RuntimeWarning, stacklevel=3)


def _build_units(cmaps, chrom, pindex, n, block=5.0):
    """The units of every analysis person on one chromosome (module notes)."""
    H, U, X0, X1, V0, V1 = [], [], [], [], [], []
    cov = {}
    mapped_iv = {}
    for (c, ch), cm in cmaps.carriers.items():
        if ch != chrom:
            continue
        rp = np.array([pindex.get(str(p), -1) for p in cm.role_proband])
        kind = np.where(cm.role_transmitted, _T, _U)
        side = cm.role_parent.astype(np.int64)
        unit = np.where(rp >= 0, rp * _NK + kind * 2 + side, -1)
        hp = np.array([pindex.get(str(p), -1) for p in cm.carrier_person])
        hcode = np.where(hp >= 0, 2 * hp + cm.carrier_hap, -1)
        covered = 1.0 - cm.uncovered                     # (K, R) inside the intervals
        # partner U role of each T role: same proband, same side
        partner = {}
        for r in range(cm.n_roles):
            partner[(cm.role_proband[r], int(side[r]), bool(cm.role_transmitted[r]))] = r
        colU = np.array([partner[(cm.role_proband[r], int(side[r]), False)]
                         for r in cm.col_role.tolist()], np.int64)
        isT = cm.role_transmitted[cm.col_role]
        # Tc: the joint posterior P(carrier of T, the same side's U covered), not the product
        # of the two marginals (module notes, "Posterior means")
        qcj = getattr(cm, 'q_covered', None)
        if qcj is None:
            _warn_no_joint()
            qcj = cm.q * covered[:, colU]
        qc = np.where(isT[None, :], qcj, 0.0)
        for vals, kinds_tc in ((cm.q, False), (qc, True)):
            if kinds_tc and not isT.any():
                continue
            cols = np.flatnonzero(isT) if kinds_tc else np.arange(cm.q.shape[1])
            k, x0, x1, va, vb = _site_pieces(cm, vals[:, cols])
            kk, jj = np.nonzero((va > 0) | (vb > 0))
            cc = cols[jj]
            u = unit[cm.col_role[cc]]
            if kinds_tc:
                u = np.where(u >= 0, u + (_TC - _T) * 2, -1)
            h = hcode[cm.col_carrier[cc]]
            ok = (u >= 0) & (h >= 0)
            H.append(h[ok])
            U.append(u[ok])
            X0.append(x0[kk][ok])
            X1.append(x1[kk][ok])
            V0.append(va[kk, jj][ok])
            V1.append(vb[kk, jj][ok])
        # coverage pieces of U per (person, side); per person, of the count of covered U over
        # the two parents: P(count >= 1) (key side 2) and P(count = 2) (key side 3)
        ivs = _intervals_of(cm)
        both = getattr(cm, 'uncovered_both', None)
        for r in range(cm.n_roles):
            if cm.role_transmitted[r] or rp[r] < 0:
                continue
            k, x0, x1, va, vb = _site_pieces(cm, covered[:, [r]])
            cov[(int(rp[r]), int(side[r]))] = (x0, x1, va[:, 0], vb[:, 0])
            if side[r] != 0:
                continue
            if both is None:
                cov[(int(rp[r]), 2)] = None                  # a map made before the joint
                continue
            p2 = 1.0 - cm.uncovered[:, r] - cm.uncovered[:, r ^ 2] + both[:, r]
            k, x0, x1, va, vb = _site_pieces(cm, np.stack([1.0 - both[:, r], p2], axis=1))
            cov[(int(rp[r]), 2)] = (x0, x1, va[:, 0], vb[:, 0])
            cov[(int(rp[r]), 3)] = (x0, x1, va[:, 1], vb[:, 1])
        for p in set(rp[rp >= 0].tolist()):
            mapped_iv[p] = ivs
    # own haplotypes as T outside each person's map, outside the mask
    Lc = cmaps.length[chrom]
    msk = cmaps.mask.get(chrom, [])
    base = _complement(msk, 0.0, Lc)
    mapped = np.zeros(n)
    for p in range(n):
        ivs = mapped_iv.get(p, [])
        free = _complement(list(msk) + list(ivs), 0.0, Lc) if ivs else base
        mapped[p] = sum(b - a for a, b in ivs)
        if not free:
            continue
        a = np.array([x for x, _ in free])
        b = np.array([y for _, y in free])
        for h in (0, 1):
            H.append(np.full(a.size, 2 * p + h, np.int64))
            U.append(np.full(a.size, p * _NK + _T * 2 + h, np.int64))
            X0.append(a)
            X1.append(b)
            V0.append(np.ones(a.size))
            V1.append(np.ones(a.size))
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)  # noqa: E731
    return _make_units(cat(H, np.int64), cat(U, np.int64), cat(X0, float), cat(X1, float),
                       cat(V0, float), cat(V1, float), block, Lc, cov, mapped, n)


# ---- the pass -----------------------------------------------------------------------------------

def _expand(u, codes):
    """For rows with (haplotype, block) codes: (row index, piece index) of every piece there."""
    st, cnt = u.lookup(codes)
    rep = np.repeat(np.arange(codes.size), cnt)
    start = np.repeat(st - (np.cumsum(cnt) - cnt), cnt)
    return rep, start + np.arange(rep.size)


def _value(u, j, x):
    d = u.x1[j] - u.x0[j]
    t = np.where(d > 0, (x - u.x0[j]) / np.where(d > 0, d, 1.0), 0.0)
    return u.v0[j] + (u.v1[j] - u.v0[j]) * t


def _join(u, a, b, s, e, part, n, coincide=False):
    """Pair contributions of segment pieces (a, b: (haplotype, block) codes of the two ends;
    [s, e] inside that block; holdout part): (key, column, value) arrays (module notes)."""
    r1, pa = _expand(u, a)
    ok = (u.x1[pa] > s[r1]) & (u.x0[pa] < e[r1])
    r1, pa = r1[ok], pa[ok]
    lo1 = np.maximum(s[r1], u.x0[pa])
    hi1 = np.minimum(e[r1], u.x1[pa])
    r2, pb = _expand(u, b[r1])
    lo = np.maximum(lo1[r2], u.x0[pb])
    hi = np.minimum(hi1[r2], u.x1[pb])
    ok = hi > lo
    r2, pb, lo, hi = r2[ok], pb[ok], lo[ok], hi[ok]
    pa_ = pa[r2]
    ua, ub = u.unit[pa_], u.unit[pb]
    p, x = ua // _NK, ub // _NK
    ka, kb = (ua % _NK) // 2, (ub % _NK) // 2
    keep = p != x
    cls = _CLS[ka, kb]
    sw = p > x
    cls = np.where(sw, _CLS[kb, ka], cls)       # the pair (x, p): x's kind first
    keep &= cls >= 0
    lo, hi, pa_, pb, p, x, cls = (v[keep] for v in (lo, hi, pa_, pb, p, x, cls))
    rr = r1[r2[keep]]
    fa0, fa1 = _value(u, pa_, lo), _value(u, pa_, hi)
    fb0, fb1 = _value(u, pb, lo), _value(u, pb, hi)
    val = (hi - lo) / 6.0 * (2 * fa0 * fb0 + fa0 * fb1 + fa1 * fb0 + 2 * fa1 * fb1)
    if coincide:
        val = 0.5 * val
    i, j = np.minimum(p, x), np.maximum(p, x)
    return i * np.int64(n) + j, cls * 2 + part[rr], val


def _split(s, e, block):
    """Split [s, e] at multiples of `block`: (row, lo, hi, block index)."""
    k0 = np.floor(s / block).astype(np.int64)
    k1 = np.floor(np.nextafter(e, -np.inf) / block).astype(np.int64)
    k1 = np.maximum(k1, k0)
    cnt = k1 - k0 + 1
    row = np.repeat(np.arange(s.size), cnt)
    k = np.repeat(k0, cnt) + (np.arange(row.size) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    lo = np.maximum(s[row], k * block)
    hi = np.minimum(e[row], (k + 1) * block)
    ok = hi > lo
    return row[ok], lo[ok], hi[ok], k[ok]


_HOLD = {}


def _holdout(chrom, k, share, seed):
    """Part (1 held out, 0 kept) of block k of a chromosome: uniform draws of a generator
    seeded by (seed, chromosome name), so it is reproducible and the same in every call."""
    k = np.atleast_1d(np.asarray(k, np.int64))
    key = (str(chrom), int(seed), float(share))
    need = int(k.max()) + 1 if k.size else 0
    u = _HOLD.get(key)
    if u is None or u.size < need:
        rng = np.random.default_rng([int(seed), zlib.crc32(str(chrom).encode())])
        u = rng.random(max(need, 4096))
        _HOLD[key] = u
    return (u[k] < share).astype(np.int64)


class _Acc:
    """Pair accumulator: key -> (12,) sums, reduced in batches."""

    def __init__(self, n):
        self.n = n
        self.parts = []
        self.size = 0

    def add(self, key, col, val):
        if not key.size:
            return
        k2 = key * 12 + col
        uk, inv = np.unique(k2, return_inverse=True)
        self.parts.append((uk, np.bincount(inv, weights=val, minlength=uk.size)))
        self.size += uk.size
        if self.size > 4_000_000:
            self._reduce()

    def _reduce(self):
        if len(self.parts) <= 1:
            return
        k = np.concatenate([p[0] for p in self.parts])
        v = np.concatenate([p[1] for p in self.parts])
        uk, inv = np.unique(k, return_inverse=True)
        self.parts = [(uk, np.bincount(inv, weights=v, minlength=uk.size))]
        self.size = uk.size

    def result(self):
        self._reduce()
        if not self.parts:
            return np.zeros(0, np.int64), np.zeros((0, 12))
        k2, v = self.parts[0]
        keys, inv = np.unique(k2 // 12, return_inverse=True)
        out = np.zeros((keys.size, 12))
        np.add.at(out, (inv, k2 % 12), v)
        return keys, out


def _segment_chunks(segments, chrom, chunk):
    """(id1, hap1, id2, hap2, start, end) arrays of a chromosome from a `SegmentIndex`, a
    segments table (dict of arrays), or an iterable of such tables (streaming)."""
    if hasattr(segments, '_key'):
        chs = list(np.asarray(segments.chroms).astype(str))
        if chrom not in chs:
            return
        code = chs.index(chrom)
        m = np.flatnonzero(segments._c == code)
        nid = segments.ids.size
        a, b = segments._key[m] // nid, segments._key[m] % nid
        for q in range(0, m.size, chunk):
            sl = slice(q, q + chunk)
            mm = m[sl]
            yield (segments.ids[a[sl]], segments._h1[mm], segments.ids[b[sl]], segments._h2[mm],
                   segments._s[mm], segments._e[mm])
        return
    tables = [segments] if isinstance(segments, dict) else segments
    for t in tables:
        ch = np.asarray(t['chrom']).astype(str)
        m = np.flatnonzero(ch == chrom)
        for q in range(0, m.size, chunk):
            mm = m[q:q + chunk]
            yield (np.asarray(t['id1']).astype(str)[mm], np.asarray(t['hap1'], np.int64)[mm],
                   np.asarray(t['id2']).astype(str)[mm], np.asarray(t['hap2'], np.int64)[mm],
                   np.asarray(t['start_cm'], float)[mm], np.asarray(t['end_cm'], float)[mm])


@dataclass
class PairSums:
    """What one pass leaves (`segment_pass`): per pair with any IBD, the class integrals (cM)
    by holdout part, and per person the coverage.

    ids             (n,) analysis people
    keys            (P,) pair keys i * n + x (i < x), sorted
    sums            (P, 6, 2) integrals of `CLASSES` (cM) in the kept (0) and held-out (1)
                    parts of the genome
    window          (P,) share of the unmasked genome on which the pair's classes come from a
                    window kinship (module notes)
    cov             (n, 2, 2) expected covered length of U (cM) by parental side and part
    certain         (n, 2) length (cM) on which U of that side is covered with posterior at
                    least 1 - certain_tol (per role: `coverage('certain_role')`)
    certain_sum     (n,) the covered untransmitted alleles known for certain, counted on the
                    parental sum: the integral over positions of the largest k (0, 1, 2) with
                    P(at least k of the two U alleles covered) >= 1 - certain_tol, in cM (at
                    most 2 L; `coverage('certain')`); None for maps made before the joint
                    posterior (`CarrierMap.uncovered_both`)
    mapped          (n,) length (cM) of each person's own map
    L, L_part       unmasked length (cM), and by part (2,)
    sibship, family (n,) labels (int)
    focal           (n,) bool, or None: the pass kept only the pairs with at least one focal
                    member (`segment_pass(focal=)`); pairs of two non-focal people are not in
                    `keys` even when they share IBD, and nothing below treats them as zero
    diagnostics     timings and counts"""
    ids: np.ndarray
    keys: np.ndarray
    sums: np.ndarray
    window: np.ndarray
    cov: np.ndarray
    certain: np.ndarray
    mapped: np.ndarray
    L: float
    L_part: np.ndarray
    sibship: np.ndarray
    family: np.ndarray
    focal: np.ndarray = None
    certain_sum: np.ndarray = None
    diagnostics: dict = field(default_factory=dict)

    @property
    def n(self):
        return int(self.ids.size)

    @property
    def i(self):
        return self.keys // self.n

    @property
    def x(self):
        return self.keys % self.n

    def coverage(self, kind='expected', part=None):
        """(n,) covered share of each person's two untransmitted haplotypes (mean over the two
        sides): 'expected' (posterior mean), 'certain' (counted on the parental sum: the share
        of the two untransmitted alleles per position whose covered status is known, so a
        stretch where exactly one is covered, whichever parent's, counts 1/2; `certain_sum`)
        or 'certain_role' (each parent's allele on its own, certain only where its side is
        known); `part` 0/1 for one part of the genome (expected only; as a share of the whole
        unmasked length).  'certain' falls back to 'certain_role', with a warning, for pair
        sums made from carrier maps without the joint posterior."""
        if kind == 'certain':
            if self.certain_sum is None:
                import warnings
                warnings.warn('these pair sums have no parental-sum coverage (carrier maps made '
                              'before CarrierMap.uncovered_both): the certain coverage is per '
                              'role; trace and pass again for the parental-sum figure',
                              RuntimeWarning, stacklevel=2)
                return self.certain.sum(1) / (2.0 * self.L)
            return self.certain_sum / (2.0 * self.L)
        if kind == 'certain_role':
            return self.certain.sum(1) / (2.0 * self.L)
        if kind != 'expected':
            raise ValueError("kind must be 'expected', 'certain' or 'certain_role', got %r" % (kind,))
        c = self.cov.sum(2) if part is None else self.cov[:, :, part]
        return c.sum(1) / (2.0 * self.L)

    def classes(self, part=None):
        """(P, 6) class sums as shares of the unmasked genome (`CLASSES` order)."""
        s = self.sums.sum(2) if part is None else self.sums[:, :, part]
        return s / self.L

    def exposure(self):
        """(P, 3) observed share of the full exposure of D_UT, D_TU, D_UU (module notes)."""
        c = self.coverage()
        ci, cx, w = c[self.i], c[self.x], self.window
        return np.stack([w + (1 - w) * ci, w + (1 - w) * cx, w + (1 - w) * ci * cx], axis=1)

    def table(self):
        """The pair table of the fit path (`falconer.rdr_ibd`): dict of arrays, one row per
        pair with any IBD: i, x (rows of `ids`), D_TT, D_UT, D_TU, D_UU, C_i, C_x (shares of the
        unmasked genome, covered parts only), e_UT, e_TU, e_UU (observed share of each class's
        exposure), window (share from window kinships)."""
        D = self.classes()
        e = self.exposure()
        return dict(i=self.i, x=self.x, D_TT=D[:, 0], D_UT=D[:, 1], D_TU=D[:, 2], D_UU=D[:, 3],
                    C_i=D[:, 4] - D[:, 1], C_x=D[:, 5] - D[:, 2], e_UT=e[:, 0], e_TU=e[:, 1],
                    e_UU=e[:, 2], window=self.window)

    def save(self, path):
        """Write to an .npz file (`PairSums.load` reads it back)."""
        np.savez(path, ids=self.ids, keys=self.keys, sums=self.sums, window=self.window,
                 cov=self.cov, certain=self.certain, mapped=self.mapped, L=self.L,
                 L_part=self.L_part, sibship=self.sibship, family=self.family,
                 **({} if self.focal is None else {'focal': self.focal}),
                 **({} if self.certain_sum is None else {'certain_sum': self.certain_sum}))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(ids=z['ids'], keys=z['keys'], sums=z['sums'], window=z['window'],
                   cov=z['cov'], certain=z['certain'], mapped=z['mapped'], L=float(z['L']),
                   L_part=z['L_part'], sibship=z['sibship'], family=z['family'],
                   focal=z['focal'] if 'focal' in z.files else None,
                   certain_sum=z['certain_sum'] if 'certain_sum' in z.files else None)

    def people(self):
        """Person table: id, coverage (expected), coverage_certain (counted on the parental
        sum), coverage_certain_role (each parent's allele on its own), coverage_side0 and
        coverage_side1 (expected, by the map's parental side: the chain does not tell mother
        from father, so the sides are only labels), mapped share, sibship, family.  See
        `coverage`."""
        cs = self.cov.sum(2) / self.L
        return dict(id=self.ids, coverage=self.coverage(),
                    coverage_certain=self.coverage('certain'),
                    coverage_certain_role=self.coverage('certain_role'),
                    coverage_side0=cs[:, 0], coverage_side1=cs[:, 1],
                    mapped=self.mapped / self.L, sibship=self.sibship, family=self.family)


def _cov_lengths(cov_pieces, chrom, block, share, seed, tol):
    """Expected covered length by part and certain length of one (person, side)."""
    x0, x1, v0, v1 = cov_pieces
    if not x0.size:
        return np.zeros(2), 0.0
    row, lo, hi, k = _split(x0, x1, block)
    d = np.where(x1[row] > x0[row], x1[row] - x0[row], 1.0)
    f0 = v0[row] + (v1[row] - v0[row]) * (lo - x0[row]) / d
    f1 = v0[row] + (v1[row] - v0[row]) * (hi - x0[row]) / d
    part = _holdout(chrom, k, share, seed)
    exp = np.bincount(part, weights=0.5 * (hi - lo) * (f0 + f1), minlength=2)
    thr = 1.0 - tol
    # length where the linear piece is >= thr
    a, b = v0 - thr, v1 - thr
    full = (a >= 0) & (b >= 0)
    cross = (a >= 0) != (b >= 0)
    ln = np.where(full, x1 - x0, 0.0)
    t = np.where(cross, a / np.where(cross, a - b, 1.0), 0.0)
    ln += np.where(cross & (a >= 0), t * (x1 - x0), 0.0)
    ln += np.where(cross & (b >= 0), (1 - t) * (x1 - x0), 0.0)
    return exp, float(ln.sum())


def _labels(cmaps, anal):
    """Sibship (the parents' couple, or a unique negative) and family labels (connected
    components of sibships and of the proband pairs a window constrains; module notes)."""
    n = anal.size
    pindex = {p: q for q, p in enumerate(anal.tolist())}
    sib = np.array([cmaps.couple_of.get(p, -1) for p in anal.tolist()], np.int64)
    sib = np.where(sib >= 0, sib, -1 - np.arange(n))
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def join(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    first = {}
    for q, sb in enumerate(sib.tolist()):
        if sb >= 0:
            if sb in first:
                join(q, first[sb])
            else:
                first[sb] = q
    for (c, ch), wk in cmaps.kinships.items():
        free = cmaps.unconstrained.get((c, ch), set())
        pr = [p for P in wk.pairs for p in P.probands if p in pindex]
        for k, a in enumerate(pr):
            for b in pr[k + 1:]:
                if tuple(sorted((a, b))) not in free:
                    join(pindex[a], pindex[b])
    fam = np.array([find(q) for q in range(n)], np.int64)
    return sib, fam


def segment_pass(cmaps, segments, *, chunk=100_000, holdout=0.25,
                 block_cm=5.0, seed=0, certain_tol=0.01, max_rows=4_000_000, by_chrom=False,
                 chroms=None, focal=None):
    """One pass over the segments through the carrier maps (module notes): `PairSums`.

    cmaps       `CohortMaps` (`trace_cohort`)
    segments    `SegmentIndex`, a segments table (dict of arrays: id1, hap1, id2, hap2, chrom,
                start_cm, end_cm), or an iterable of tables (streamed chunk by chunk)
    chunk       segments per batch;  max_rows: cap on expanded rows per batch (split further)
    holdout     share of the genome held out for `calibrate_fill`, in blocks of `block_cm`,
                chosen by a hash of (chromosome, block, seed)
    certain_tol coverage posterior at least 1 - certain_tol counts as certain
    by_chrom    return {chrom: PairSums}, one per chromosome: every array is a sum over
                chromosomes (shares are of the whole unmasked genome), so `combine` of them, or
                of their tables, gives the genome-wide result; for memory at scale, process
                and save chromosome by chromosome (`PairSums.save`)
    chroms      chromosomes to pass (default all)
    focal       (n,) bool over `cmaps.ids` (`select_focal(people_table(cmaps))`), or None
                (everyone): keep only the pairs with at least one focal member, the analysis
                pairs of D-0190 (2).  A segment is joined only in the blocks where one of its
                two haplotypes carries a unit of a focal person, which skips most background
                IBD between people outside the analysis; every pair with a focal member gets
                exactly what the full pass gives it, and the other pairs are dropped"""
    anal = np.asarray(cmaps.ids).astype(str)
    n = anal.size
    if focal is not None:
        focal = np.asarray(focal, bool)
        if focal.shape != (n,):
            raise ValueError('focal must be an (n,) bool array over cmaps.ids')
    sib, fl = _labels(cmaps, anal)
    out = {}
    for chrom in (cmaps.chroms if chroms is None else [str(c) for c in chroms]):
        out[chrom] = _pass_chrom(cmaps, chrom, segments, anal, sib, fl, chunk, holdout,
                                 block_cm, seed, certain_tol, max_rows, focal)
    return out if by_chrom else combine(list(out.values()))


def people_table(cmaps, *, holdout=0.25, block_cm=5.0, seed=0, certain_tol=0.01):
    """The person table (`PairSums.people`) from the maps alone, before any segments are read:
    for choosing `segment_pass(focal=)` with `select_focal`."""
    return segment_pass(cmaps, [], holdout=holdout, block_cm=block_cm, seed=seed,
                        certain_tol=certain_tol).people()


def _member(a, sorted_codes):
    """(len(a),) bool: a in the sorted array."""
    if not sorted_codes.size:
        return np.zeros(np.size(a), bool)
    j = np.minimum(np.searchsorted(sorted_codes, a), sorted_codes.size - 1)
    return sorted_codes[j] == a


def combine(parts):
    """The sum of `PairSums` of disjoint parts of the genome (per-chromosome results of
    `segment_pass(by_chrom=True)`, possibly loaded from disk): one `PairSums`."""
    parts = list(parts)
    if len(parts) == 1:
        return parts[0]
    p0 = parts[0]
    for p in parts[1:]:
        if (p.focal is None) != (p0.focal is None) or (
                p.focal is not None and not np.array_equal(p.focal, p0.focal)):
            raise ValueError('combine: parts passed with different focal sets')
    keys = np.concatenate([p.keys for p in parts])
    vals = np.concatenate([np.c_[p.sums.reshape(-1, 12), p.window * p.L] for p in parts])
    uk, inv = np.unique(keys, return_inverse=True)
    acc = np.zeros((uk.size, 13))
    np.add.at(acc, inv.ravel(), vals)
    diag = {}
    for p in parts:
        for k, v in p.diagnostics.items():
            if isinstance(v, (int, float)):
                diag[k] = diag.get(k, 0) + v
    cs = None if any(p.certain_sum is None for p in parts) else sum(p.certain_sum for p in parts)
    return PairSums(ids=p0.ids, keys=uk, sums=acc[:, :12].reshape(-1, 6, 2),
                    window=acc[:, 12] / p0.L, cov=sum(p.cov for p in parts),
                    certain=sum(p.certain for p in parts), mapped=sum(p.mapped for p in parts),
                    L=p0.L, L_part=sum(p.L_part for p in parts), sibship=p0.sibship,
                    family=p0.family, focal=p0.focal, certain_sum=cs, diagnostics=diag)


def _pass_chrom(cmaps, chrom, segments, anal, sib, fl, chunk, holdout, block_cm, seed,
                certain_tol, max_rows, focal=None):
    t0 = time.time()
    n = anal.size
    pindex = {p: q for q, p in enumerate(anal.tolist())}
    order = np.argsort(anal)
    srt = anal[order]
    cov = np.zeros((n, 2, 2))
    certain = np.zeros((n, 2))
    certain_sum = np.zeros(n)
    u = _build_units(cmaps, chrom, pindex, n, block_cm)
    for (p, s), pcs in u.cov.items():
        if pcs is None:
            certain_sum = None                              # maps without the joint posterior
            continue
        e, c = _cov_lengths(pcs, chrom, block_cm, holdout, seed, certain_tol)
        if s < 2:
            cov[p, s] += e
            certain[p, s] += c
        elif certain_sum is not None:
            certain_sum[p] += c
    Lc = cmaps.length[chrom]
    free = _complement(cmaps.mask.get(chrom, []), 0.0, Lc)
    L_part = np.zeros(2)
    fa = np.array([a for a, _ in free])
    fb = np.array([b for _, b in free])
    if fa.size:
        row, lo, hi, k = _split(fa, fb, block_cm)
        L_part += np.bincount(_holdout(chrom, k, holdout, seed), weights=hi - lo, minlength=2)
    t_units = time.time() - t0
    persons = u.unit // _NK
    fcodes = None
    if focal is not None:
        # the (haplotype, block) codes that carry a unit of a focal person
        hit = np.maximum.reduceat(focal[persons], u.ustart) if u.code.size else \
            np.zeros(0, bool)
        fcodes = u.ucode[hit]
    cacc = _Acc(n)
    n_seg = n_rows = 0
    for id1, h1, id2, h2, s, e in _segment_chunks(segments, chrom, chunk):
        p1, p2 = _rows_of(srt, order, id1), _rows_of(srt, order, id2)
        ok = (p1 >= 0) & (p2 >= 0) & (h1 >= 0) & (h2 >= 0) & (e > s)
        a, b = 2 * p1[ok] + h1[ok], 2 * p2[ok] + h2[ok]
        n_seg += int(ok.sum())
        row, lo, hi, k = _split(s[ok], e[ok], block_cm)
        part = _holdout(chrom, k, holdout, seed)
        a, b = a[row] * u.nb + k, b[row] * u.nb + k
        if fcodes is not None:
            f = _member(a, fcodes) | _member(b, fcodes)
            a, b, lo, hi, part = a[f], b[f], lo[f], hi[f], part[f]
        for sl in _batches(u, a, b, max_rows):
            key, col, val = _join(u, a[sl], b[sl], lo[sl], hi[sl], part[sl], n)
            n_rows += key.size
            cacc.add(key, col, val)
    # coincidences: units of different people on one haplotype (per block)
    if u.code.size:
        pmin = np.minimum.reduceat(persons, u.ustart)
        pmax = np.maximum.reduceat(persons, u.ustart)
        multi = u.ucode[pmin != pmax]
    else:
        multi = np.zeros(0, np.int64)
    if fcodes is not None:
        multi = multi[_member(multi, fcodes)]
    if multi.size:
        k = multi % u.nb
        lo, hi = k * block_cm, np.minimum((k + 1) * block_cm, Lc)
        part = _holdout(chrom, k, holdout, seed)
        a = multi
        for sl in _batches(u, a, a, max_rows):
            key, col, val = _join(u, a[sl], a[sl], lo[sl], hi[sl], part[sl], n, coincide=True)
            n_rows += key.size
            cacc.add(key, col, val)
    ck, cv = cacc.result()
    # pairs within one window: the window kinship instead
    wk, wv, wl = _window_pairs(cmaps, chrom, pindex, n)
    window = np.zeros(ck.size)
    if wk.size:
        drop = np.isin(ck, wk)
        ck, cv = np.r_[ck[~drop], wk], np.r_[cv[~drop], wv]
        window = np.r_[window[~drop], wl]
        o = np.argsort(ck)
        ck, cv, window = ck[o], cv[o], window[o]
    if focal is not None:
        f = focal[ck // n] | focal[ck % n]
        ck, cv, window = ck[f], cv[f], window[f]
    L = cmaps.L
    return PairSums(ids=anal, keys=ck, sums=cv.reshape(-1, 6, 2), window=window / L, cov=cov,
                    certain=certain, mapped=u.mapped, L=L, L_part=L_part, sibship=sib,
                    family=fl, focal=focal, certain_sum=certain_sum,
                    diagnostics=dict(seconds=time.time() - t0, seconds_units=t_units,
                                     segments=n_seg, rows=n_rows, pairs=int(ck.size)))


def _rows_of(srt, order, idv):
    """Rows of ids `idv` among the analysis people (sorted ids `srt`, `order`); -1 if absent."""
    idv = np.asarray(idv).astype(str)
    j = np.searchsorted(srt, idv).clip(0, max(srt.size - 1, 0))
    ok = srt[j] == idv if srt.size else np.zeros(idv.size, bool)
    return np.where(ok, order[j], -1).astype(np.int64)


def _batches(u, a, b, max_rows):
    """Slices of the segment rows whose expanded size stays under max_rows."""
    w = u.lookup(a)[1] * u.lookup(b)[1]
    cs = np.cumsum(w)
    out, start = [], 0
    while start < a.size:
        base = cs[start - 1] if start else 0
        stop = int(np.searchsorted(cs, base + max_rows, 'right'))
        stop = max(stop, start + 1)
        out.append(slice(start, stop))
        start = stop
    return out


def _window_pairs(cmaps, chrom, pindex, n):
    """Pairs of probands of one window on a chromosome (module notes): keys, (P, 12) values
    (cM, scaled to the unmasked length, part 0) and the unmasked length they stand for."""
    best = {}
    for (c, ch), wk in cmaps.kinships.items():
        if ch != chrom or wk.length <= 0:
            continue
        free = cmaps.unconstrained.get((c, ch), set())
        probs = [(pindex[str(pr)], q, str(pr)) for q, P in enumerate(wk.pairs)
                 for pr in P.probands if str(pr) in pindex]
        for k, (pa, qa, ia) in enumerate(probs):
            own_a = cmaps.couple_of.get(ia) == c
            for pb, qb, ib in probs[k + 1:]:
                if pa == pb or (min(ia, ib), max(ia, ib)) in free:
                    continue
                key = (min(pa, pb), max(pa, pb))
                pri = (0 if own_a or cmaps.couple_of.get(ib) == c else 1, c)
                old = best.get(key)
                if old is None or pri < old[0]:
                    best[key] = (pri, c, (pa, qa, ia), (pb, qb, ib))
    if not best:
        return np.zeros(0, np.int64), np.zeros((0, 12)), np.zeros(0)
    Lc = cmaps.unmasked(chrom)
    by_window = {}
    for key, (_, c, A, B) in best.items():
        if A[0] > B[0]:
            A, B = B, A
        by_window.setdefault(c, []).append((key, A, B))
    keys, vals = [], []
    for c, lst in by_window.items():
        wk = cmaps.kinships[(c, chrom)]
        E = len(wk.entities)
        # (proband id, pair) -> unit indices of (mother T, mother U, father T, father U)
        slot = {}
        for r in range(wk.role_pair.size):
            k4 = 2 * int(wk.role_parent[r]) + (0 if wk.role_transmitted[r] else 1)
            slot.setdefault((str(wk.role_proband[r]), int(wk.role_pair[r])), [0] * 4)[k4] = E + r
        who = sorted({(A[2], A[1]) for _, A, _ in lst} | {(B[2], B[1]) for _, _, B in lst})
        row = {w: q for q, w in enumerate(who)}
        nu = wk.ibd.shape[0]
        AT = np.zeros((len(who), nu))
        AU = np.zeros((len(who), nu))
        for w, q in row.items():
            u4 = slot[w]
            AT[q, [u4[0], u4[2]]] = 1.0
            AU[q, [u4[1], u4[3]]] = 1.0
        IT, IU = wk.ibd @ AT.T, wk.ibd @ AU.T
        TT, UT = AT @ IT, AU @ IT
        TU, UU = AT @ IU, AU @ IU
        sc = Lc / wk.length
        for key, A, B in lst:
            a, b = row[(A[2], A[1])], row[(B[2], B[1])]
            tt = TT[a, b]
            v = np.array([tt, UT[a, b], TU[a, b], UU[a, b], tt, tt]) * sc
            r12 = np.zeros(12)
            r12[0::2] = v
            keys.append(key[0] * n + key[1])
            vals.append(r12)
    o = np.argsort(keys)
    return (np.array(keys, np.int64)[o], np.array(vals)[o], np.full(len(keys), Lc))


# ---- fill calibration ----------------------------------------------------------------------------

def _pair_sum(c1, c2, idx, alpha, beta, gamma):
    """Sum over the unordered pairs of distinct people in `idx` of
    alpha + beta (c1_i + c1_x) + gamma c2_i c2_x."""
    m = idx.size
    s1, s2, q2 = c1[idx].sum(), c2[idx].sum(), (c2[idx] ** 2).sum()
    return alpha * m * (m - 1) / 2 + beta * (m - 1) * s1 + gamma * (s2 * s2 - q2) / 2


def mean_rate(ps):
    """mu: the mean IBD rate per haplotype pair (share of the genome) over the pairs in
    different windows, observed IBD over observed exposure (pairs without IBD included)."""
    m = _calib_moments(ps, np.arange(ps.n), np.ones(ps.keys.size, bool))
    return float(m['S_D'] / m['S_Ef'])


@dataclass
class FillCalibration:
    """The calibrated fill's parameters (`calibrate_fill`; module notes).

    mu, tau2, sigma2    mean rate per haplotype pair (share of the genome), variance of the
                        pair rates, sampling variance per unit exposure
    slope               F-weighted least-squares slope of held-out on observed rates (the
                        design's w at the sample's exposures)
    w_full, w_one, w_none   w(E) for a pair with both members fully covered (E = 16), one
                        (E = 8), none (E = 4)
    tau2_uu             the covariance of the observed rate with the held-out rate of D_UU,
                        calibrated on its own by hiding on the pairs covered on both sides
                        (module notes); w_uu(E) = tau2_uu / (tau2 + sigma2 / E) is D_UU's fill
                        slope with fill_classes(uu='separate')
    mu_uu               the held-out D_UU rate (diagnostic: mu if D_UU is exchangeable with the
                        other classes)
    w_uu_full           w_uu(16)
    *_se                delete-one-block jackknife standard errors
    loo                 (B, 10) the delete-one-block values of mu, tau2, sigma2, slope, w_full,
                        w_one, w_none, tau2_uu, mu_uu, w_uu_full (that order)
    n_pairs, n_blocks, holdout_share"""
    mu: float
    tau2: float
    sigma2: float
    slope: float
    w_full: float
    w_one: float
    w_none: float
    mu_se: float = np.nan
    tau2_se: float = np.nan
    sigma2_se: float = np.nan
    slope_se: float = np.nan
    w_full_se: float = np.nan
    w_one_se: float = np.nan
    w_none_se: float = np.nan
    tau2_uu: float = np.nan
    mu_uu: float = np.nan
    w_uu_full: float = np.nan
    tau2_uu_se: float = np.nan
    mu_uu_se: float = np.nan
    w_uu_full_se: float = np.nan
    n_pairs: int = 0
    n_blocks: int = 0
    holdout_share: float = 0.0
    loo: np.ndarray = field(default=None, repr=False)
    loo_blocks: np.ndarray = field(default=None, repr=False)   # the block of each loo row

    def w(self, E):
        """w(E) = tau^2 / (tau^2 + sigma^2 / E), 0 when tau^2 <= 0."""
        return _w(self.tau2, self.sigma2, E)

    def w_uu(self, E):
        """D_UU's own fill slope tau2_uu / (tau^2 + sigma^2 / E) (0 when tau^2 <= 0); w(E)
        when tau2_uu was not calibrated (a calibration made before it)."""
        t = getattr(self, 'tau2_uu', np.nan)
        if not np.isfinite(t):
            return self.w(E)
        return _w(self.tau2, self.sigma2, E) * (t / self.tau2) if self.tau2 > 0 else \
            np.zeros_like(np.asarray(E, float))


def _w(tau2, sigma2, E):
    E = np.asarray(E, float)
    if not tau2 > 0:
        return np.zeros_like(E)
    return tau2 / (tau2 + sigma2 / np.maximum(E, 1e-300))


def _calib_moments(ps, people_idx, keep_pair):
    """The moment sums of `calibrate_fill` over the pairs of people `people_idx` (pairs with
    IBD restricted by `keep_pair`)."""
    L = ps.L
    D0, D1 = ps.classes(0), ps.classes(1)
    t0, t1 = ps.L_part / L
    c0, c1 = ps.coverage(part=0), ps.coverage(part=1)
    cw = ps.window > 0
    i, x = ps.i, ps.x
    sel = keep_pair & ~cw
    # observed on the kept part, exposure E; held out covered U: Y on exposure F.  c0 is a
    # share of the whole genome, so within the kept part (length t0 L) a person is covered on
    # c0 / t0 of it and D_UU's exposure there is 4 t0 (c0_i / t0) (c0_x / t0) = 4 c0_i c0_x / t0
    O = (D0[:, :4]).sum(1)
    g0 = 1.0 / t0 if t0 > 0 else 0.0
    E = 4 * (t0 + c0[i] + c0[x] + g0 * c0[i] * c0[x])
    Y = D1[:, 1] + D1[:, 2]
    F = 4 * (c1[i] + c1[x])
    # D_UU held out where both members are covered: exposure 4 c1_i c1_x / t1 (as on the kept
    # part), so its calibration rests on the pairs covered on both sides only
    g1 = 1.0 / t1 if t1 > 0 else 0.0
    Yu = D1[:, 3]
    Fu = 4 * g1 * c1[i] * c1[x]
    allD = ps.classes()[:, :4].sum(1)
    c = ps.coverage()
    Efull = 4 * (1 + c[i] + c[x] + c[i] * c[x])
    # pairs without IBD: closed forms over all pairs minus the listed ones (and the window
    # pairs, which are not filled)
    lst = keep_pair
    # the pair universe: pairs of people_idx, with at least one focal member when the pass
    # kept only those (PairSums.focal)
    nf = people_idx[~ps.focal[people_idx]] if ps.focal is not None else people_idx[:0]

    def tot(a, b, al, be, ga):
        return _pair_sum(a, b, people_idx, al, be, ga) - _pair_sum(a, b, nf, al, be, ga)
    N = tot(c, c, 1.0, 0.0, 0.0) - lst.sum() + sel.sum()
    sumE = tot(c0, c0, 4 * t0, 4.0, 4.0 * g0) - E[lst].sum() + E[sel].sum()
    sumF = tot(c1, c1, 0.0, 4.0, 0.0) - F[lst].sum() + F[sel].sum()
    sumFu = tot(c1, c1, 0.0, 0.0, 4.0 * g1) - Fu[lst].sum() + Fu[sel].sum()
    sumEf = tot(c, c, 4.0, 4.0, 4.0) - Efull[lst].sum() + Efull[sel].sum()
    r = O[sel] / E[sel]
    return dict(N=N, S_D=allD[sel].sum(), S_Ef=sumEf, S_E=sumE, S_F=sumF,
                ry=(r * Y[sel]).sum(), Fr=(F[sel] * r).sum(), Y=Y[sel].sum(),
                O2E=(O[sel] ** 2 / E[sel]).sum(), O=O[sel].sum(),
                Fr2=(F[sel] * r * r).sum(), S_Fu=sumFu, ryu=(r * Yu[sel]).sum(),
                Fur=(Fu[sel] * r).sum(), Yu=Yu[sel].sum())


def _calib_params(m):
    mu = m['S_D'] / m['S_Ef']
    num = m['ry'] - mu * m['Fr'] - mu * m['Y'] + mu * mu * m['S_F']
    tau2 = num / m['S_F'] if m['S_F'] > 0 else np.nan
    var_r = m['O2E'] - 2 * mu * m['O'] + mu * mu * m['S_E']
    sigma2 = (var_r - tau2 * m['S_E']) / m['N']
    # F-weighted LS slope of y on r: cov / var, both F-weighted and centered at mu
    vr = m['Fr2'] - 2 * mu * m['Fr'] + mu * mu * m['S_F']
    slope = num / vr if vr > 0 else np.nan
    w = lambda E: tau2 / (tau2 + sigma2 / E) if tau2 > 0 else 0.0  # noqa: E731
    # D_UU on its own: F_u-weighted mean of (r - mu)(y_UU - mu) over the pairs covered on both
    # sides (pairs without IBD in closed form, as for tau2)
    Su = m['S_Fu']
    if Su > 0:
        tau2_uu = (m['ryu'] - mu * m['Fur'] - mu * m['Yu'] + mu * mu * Su) / Su
        mu_uu = m['Yu'] / Su
    else:
        tau2_uu = mu_uu = np.nan
    w_uu = w(16.0) * tau2_uu / tau2 if tau2 > 0 else 0.0
    return np.array([mu, tau2, sigma2, slope, w(16.0), w(8.0), w(4.0), tau2_uu, mu_uu, w_uu])


def calibrate_fill(ps, *, n_blocks=100, groups=None, people=None):
    """Estimate the calibrated fill by hiding covered stretches (module notes): a
    `FillCalibration` with delete-one-block jackknife standard errors.

    ps          `PairSums` (its `holdout` part is the hidden part)
    n_blocks    jackknife blocks: hash blocks of `groups` (default the family labels, or
                the sibships when the largest family holds over 5% of the people, as in a
                closed simulated population), as `falconer.relreg.assign_blocks`
    people      (n,) bool: the analysis people whose pairs enter (default all)"""
    n = ps.n
    sel_people = np.ones(n, bool) if people is None else np.asarray(people, bool)
    if groups is None:
        big = np.unique(ps.family, return_counts=True)[1].max() if n else 0
        grp = ps.family if big <= 0.05 * n else ps.sibship
    else:
        grp = np.asarray(groups)
    blk = np.array([zlib.crc32(str(g).encode()) % n_blocks for g in grp.tolist()], np.int64)
    i, x = ps.i, ps.x
    keep = sel_people[i] & sel_people[x]
    full = _calib_params(_calib_moments(ps, np.flatnonzero(sel_people), keep))
    loo = []
    used = np.unique(blk[sel_people])
    for b in used.tolist():
        pi = sel_people & (blk != b)
        kp = keep & (blk[i] != b) & (blk[x] != b)
        loo.append(_calib_params(_calib_moments(ps, np.flatnonzero(pi), kp)))
    loo = np.array(loo)
    B = loo.shape[0]
    se = np.sqrt((B - 1) / B * ((loo - loo.mean(0)) ** 2).sum(0)) if B > 1 else \
        np.full(full.size, np.nan)
    m = int(sel_people.sum())
    m_nf = 0 if ps.focal is None else int((sel_people & ~ps.focal).sum())
    kw = {nm: float(v) for nm, v in zip(_CALIB_NAMES, full)}
    kw.update({nm + '_se': float(v) for nm, v in zip(_CALIB_NAMES, se)})
    return FillCalibration(**kw, n_pairs=m * (m - 1) // 2 - m_nf * (m_nf - 1) // 2, n_blocks=B,
                           holdout_share=float(ps.L_part[1] / ps.L), loo=loo,
                           loo_blocks=used.astype(np.int64))


_CALIB_NAMES = ('mu', 'tau2', 'sigma2', 'slope', 'w_full', 'w_one', 'w_none', 'tau2_uu', 'mu_uu',
                'w_uu_full')


# ---- the class map of the calibrated fill ------------------------------------------------------

_MAP_COLUMNS = ('D_TT', 'D_UT', 'D_TU', 'D_UU')


@dataclass
class ClassMap:
    """`class_map`'s result: the calibrated fill of the true class sums
    S = (D_TT, D_UT + D_TU, D_UU) on every pair, from which `falconer.rdr_ibd.fit_classes`
    builds its HE-weighted map (module notes, The class map).  Pass it as fit_classes'
    `calibration`.

    i, x        the pair table's rows (listed pairs)
    D, e        (P, 4) observed classes and (P, 3) observed exposures of D_UT, D_TU, D_UU
    coverage    (n,) expected coverage of each person: the exposures of the pairs not listed
                (no IBD: e_UT = c_i, e_TU = c_x, e_UU = c_i c_x)
    calibration the `FillCalibration`
    uu          'separate' (D_UU filled with its own slope w_uu) or 'pooled'
    n_cheb      Chebyshev nodes of the low-rank fill of the pairs not listed"""
    i: np.ndarray
    x: np.ndarray
    D: np.ndarray
    e: np.ndarray
    coverage: np.ndarray
    calibration: object
    uu: str = 'separate'
    n_cheb: int = 12

    @property
    def n(self):
        return int(self.coverage.size)

    def params(self):
        """The calibration's values that set the fill, `CLASS_MAP_PARAMS` order."""
        c = self.calibration
        return np.array([c.mu, c.tau2, c.sigma2, getattr(c, 'tau2_uu', np.nan)], float)

    def sums(self, params=None):
        """(P, 3) the filled sums S_TT, S_x, S_UU of the listed pairs."""
        mu, tau2, sigma2, tau2_uu = self.params() if params is None else params
        F = _fill_core(self.D, self.e, mu, tau2, sigma2, tau2_uu, self.uu)
        return np.stack([F[:, 0], F[:, 1] + F[:, 2], F[:, 3]], 1)

    def low_rank(self, params=None):
        """[None, (U, V), (U, V)]: U[i] @ V[x] the filled S_x, S_UU of a pair not listed
        (none for S_TT, which is observed in full)."""
        mu, tau2, sigma2, tau2_uu = self.params() if params is None else params
        return _zero_fill_low_rank(self.coverage, mu, tau2, sigma2, tau2_uu, self.uu, self.n_cheb)

    @property
    def param_names(self):
        """The parameters the fill depends on (`params` order)."""
        return CLASS_MAP_PARAMS

    def param_active(self, name):
        """Whether the fill moves with this parameter (tau2_uu only with uu='separate')."""
        return not (name == 'tau2_uu' and self.uu != 'separate')

    def param_sums(self, name):
        """The sums this parameter moves (S_TT is observed in full)."""
        return ('S_x', 'S_UU')

    def param_loo(self):
        """(loo (B, 4), blocks (B,)): the calibration's delete-one-block values of `params`
        and the jackknife block of each row, or None."""
        c = self.calibration
        if getattr(c, 'loo', None) is None or getattr(c, 'loo_blocks', None) is None:
            return None
        return np.asarray(c.loo)[:, list(_CLASS_MAP_LOO)], np.asarray(c.loo_blocks, np.int64)

    def targets(self, params=None, suffix=''):
        """({name: (i, x, values)}, {name: low rank}, {name: diag}) of the three sums, the
        `targets` of `falconer.he.fit_pairs`."""
        S = self.sums(params)
        lr = self.low_rank(params)
        names = ['S_TT' + suffix, 'S_x' + suffix, 'S_UU' + suffix]
        t = {nm: (self.i, self.x, S[:, k]) for k, nm in enumerate(names)}
        low = {nm: (None if lr[k] is None else lr[k] + ((self.i, self.x),)) for k, nm in enumerate(names)}
        dg = dict(zip(names, (2.0, 0.0, 2.0)))
        return t, low, dg


CLASS_MAP_PARAMS = ('mu', 'tau2', 'sigma2', 'tau2_uu')
_CLASS_MAP_LOO = (0, 1, 2, 7)                     # their columns in FillCalibration.loo


def _cheb_basis(u, nodes):
    """(len(u), J) Lagrange basis of the Chebyshev (first-kind) nodes at u (barycentric)."""
    J = nodes.size
    wts = (-1.0) ** np.arange(J) * np.sin((2 * np.arange(J) + 1) * np.pi / (2 * J))
    d = u[:, None] - nodes[None, :]
    hit = d == 0
    d = np.where(hit, 1.0, d)
    t = wts[None, :] / d
    out = t / t.sum(1, keepdims=True)
    rows = hit.any(1)
    if rows.any():
        out[rows] = hit[rows].astype(float)
    return out


def _zero_fill_low_rank(c, mu, tau2, sigma2, tau2_uu, uu, n_cheb):
    """The calibrated fill of a pair without IBD (observed classes 0, exposures c_i, c_x,
    c_i c_x) as low-rank factors: S_x = 4 mu (2 - c_i - c_x) (1 - w(E)), S_UU = 4 mu
    (1 - c_i c_x) (1 - w_uu(E)), E = 4 (1 + c_i)(1 + c_x); 1 - w depends on u_i u_x (u = 1 + c
    in [1, 2]) and is interpolated in u_x on n_cheb Chebyshev nodes (error far below the fill's
    own precision for the smooth 1 / (1 + a t))."""
    c = np.clip(np.asarray(c, float), 0.0, 1.0)
    u = 1.0 + c
    J = int(n_cheb)
    nodes = 1.5 + 0.5 * np.cos((2 * np.arange(J) + 1) * np.pi / (2 * J))
    Lb = _cheb_basis(u, nodes)                               # (n, J) basis in u_x
    E = 4.0 * u[:, None] * nodes[None, :]                    # (n, J) at u_i, node j
    sep = uu == 'separate' and np.isfinite(tau2_uu)
    g_x = 1.0 - _w(tau2, sigma2, E)
    g_u = 1.0 - (_w(tau2, sigma2, E) * (tau2_uu / tau2) if sep and tau2 > 0 else _w(tau2, sigma2, E))
    m4 = 4.0 * mu
    Ux = np.hstack([m4 * g_x * (2.0 - c)[:, None], m4 * g_x])
    Vx = np.hstack([Lb, -c[:, None] * Lb])
    Uu = np.hstack([m4 * g_u, -m4 * g_u * c[:, None]])
    Vu = np.hstack([Lb, c[:, None] * Lb])
    return [None, (Ux, Vx), (Uu, Vu)]


def coverage_bands(table, coverage, cuts=(0.9,)):
    """(P,) band of each row of the pair table by the larger coverage of its two members:
    0 below cuts[0], 1 from cuts[0] to cuts[1], and so on (the validation's two bands: the
    better-covered member below or at least 0.9)."""
    c = np.asarray(coverage, float)
    i, x = np.asarray(table['i'], np.int64), np.asarray(table['x'], np.int64)
    return np.digitize(np.maximum(c[i], c[x]), np.asarray(cuts, float)).astype(np.int64)


def banded_table(table, band, n_bands=None, columns=_MAP_COLUMNS):
    """(table, columns): the pair table with each class column split by band, <class>_b<k>
    holding the class where the row is in band k and 0 elsewhere, every other column kept;
    the columns band by band, in the row order of `class_map(band=)`'s L."""
    band = np.asarray(band, np.int64)
    nb = int(band.max()) + 1 if n_bands is None else int(n_bands)
    out = {k: table[k] for k in table}
    cols = []
    for k in range(nb):
        sel = band == k
        for c in columns:
            name = '%s_b%d' % (c, k)
            out[name] = np.where(sel, np.asarray(table[c], float), 0.0)
            cols.append(name)
    return out, cols


def class_map(table, calibration, coverage, *, uu='separate', n_cheb=12):
    """The calibrated fill of the true class sums on every pair, for the HE-weighted class map
    of `falconer.rdr_ibd.fit_classes` (module notes, The class map): a `ClassMap` to pass as
    fit_classes(calibration=).

    table        the pair table (`PairSums.table`: i, x, D_TT .. D_UU, e_UT, e_TU, e_UU)
    calibration  the `FillCalibration` (`calibrate_fill`)
    coverage     (n,) each person's expected coverage (`PairSums.people()['coverage']`): the
                 exposures of the pairs the table does not list (no IBD)
    uu           'separate' (default): D_UU filled with its own calibrated slope (tau2_uu, by
                 hiding on pairs covered on both sides); 'pooled': the slope of D_UT + D_TU
    n_cheb       Chebyshev nodes of the low-rank fill of the pairs not listed"""
    if uu not in ('separate', 'pooled'):
        raise ValueError("uu must be 'separate' or 'pooled', got %r" % (uu,))
    if uu == 'separate' and not np.isfinite(getattr(calibration, 'tau2_uu', np.nan)):
        raise ValueError("uu='separate' needs a calibration with tau2_uu: run calibrate_fill again")
    i, x = np.asarray(table['i'], np.int64), np.asarray(table['x'], np.int64)
    D = np.stack([np.asarray(table[k], float) for k in _MAP_COLUMNS], 1)
    e = np.clip(np.stack([np.asarray(table[k], float) for k in ('e_UT', 'e_TU', 'e_UU')], 1), 0, 1)
    cov = np.asarray(coverage, float)
    if len(i) and max(i.max(), x.max()) >= cov.size:
        raise ValueError('coverage must have one entry per person of the table')
    return ClassMap(i=i, x=x, D=D, e=e, coverage=cov, calibration=calibration, uu=uu, n_cheb=int(n_cheb))


# ---- the coverage-masked fill ------------------------------------------------------------------

def mask_coverage(cmaps, sides):
    """A copy of `cmaps` in which the given parental sides have no coverage: the untransmitted
    role of each (person id, side) (side = the map's role_parent, 0 or 1, as
    `PairSums.people()['coverage_side0/1']`) has no carrier anywhere (uncovered 1, its columns
    of q 0), and the same parent's transmitted role loses its joint covered posterior
    (q_covered 0), as for a side nobody covers.  The maps not touched are shared, not copied."""
    import copy
    want = {}
    for p, sd in sides:
        want.setdefault(str(p), set()).add(int(sd))
    out = copy.copy(cmaps)
    out.carriers = dict(cmaps.carriers)
    for key, cm in cmaps.carriers.items():
        if cm is None:
            continue
        rp = [str(p) for p in cm.role_proband]
        roles = [r for r in range(cm.n_roles)
                 if not cm.role_transmitted[r] and int(cm.role_parent[r]) in want.get(rp[r], ())]
        if not roles:
            continue
        m = copy.copy(cm)
        m._by = None
        m.q, m.uncovered, m.unresolved = cm.q.copy(), cm.uncovered.copy(), cm.unresolved.copy()
        qc = None if cm.q_covered is None else cm.q_covered.copy()
        both = None if cm.uncovered_both is None else cm.uncovered_both.copy()
        for r in roles:
            cu = cm.col_role == r
            m.q[:, cu] = 0.0
            m.uncovered[:, r] = 1.0
            m.unresolved[:, r] = 0.0
            if qc is not None:
                qc[:, cu] = 0.0
                qc[:, cm.col_role == (r ^ 1)] = 0.0           # the same parent's T role
        if both is not None:
            for r in roles:                                    # P(both sides uncovered)
                both[:, r] = both[:, r ^ 2] = m.uncovered[:, r ^ 2]
        m.q_covered, m.uncovered_both = qc, both
        out.carriers[key] = m
    return out


@dataclass
class MaskedPass:
    """`mask_pass`'s result.

    ps          the `PairSums` of the pass with the masked sides' coverage removed, over the
                pairs with at least one masked member (`segment_pass(focal=)`); its coverage
                covers everyone
    mask        (n, 2) bool: the masked (person, side)
    share, min_side, seed, sides   the choice of the masked sides"""
    ps: object
    mask: np.ndarray
    share: float = 0.5
    min_side: float = 0.05
    seed: int = 0
    sides: str = 'one'


def mask_pass(cmaps, segments, people, *, share=0.5, min_side=0.05, seed=0, sides='one', **pass_kw):
    """The pass of the coverage-masked fill (module notes, The coverage-masked fill): a share
    of the people with a covered parental side each lose the coverage of one such side, chosen
    at random, and the segments are passed again over the pairs with a masked member.

    cmaps, segments as `segment_pass`
    people      `PairSums.people()` of the full pass (or a `PairSums`): coverage_side0/1
    share       share of the people with a covered side that are masked (default 1/2)
    min_side    a side counts as covered at an expected coverage of at least this (default
                0.05 of the genome)
    seed        the random choice
    sides       'one' (default): one covered side per masked person; 'both': every covered side
                of a masked person (the masked person then looks like one without genotyped
                relatives)
    pass_kw     further `segment_pass` arguments (chunk, max_rows, by_chrom is not allowed)"""
    if hasattr(people, 'people'):
        people = people.people()
    if pass_kw.get('by_chrom'):
        raise ValueError('mask_pass needs one PairSums: by_chrom is not allowed')
    cs = np.stack([np.asarray(people['coverage_side0'], float),
                   np.asarray(people['coverage_side1'], float)], 1)
    n = cs.shape[0]
    ok = cs >= min_side
    rng = np.random.default_rng([int(seed), 0x6D61736B])
    pick = ok.any(1) & (rng.random(n) < share)
    u = rng.random(n)
    side = np.where(ok[:, 0] & ok[:, 1], (u < 0.5).astype(np.int64), np.where(ok[:, 0], 0, 1))
    if sides not in ('one', 'both'):
        raise ValueError("sides must be 'one' or 'both', got %r" % (sides,))
    mask = np.zeros((n, 2), bool)
    if sides == 'one':
        mask[np.flatnonzero(pick), side[pick]] = True
    else:
        mask[pick] = ok[pick]
    ids = np.asarray(cmaps.ids).astype(str)
    cm2 = mask_coverage(cmaps, [(ids[p], s_) for p, s_ in zip(*np.nonzero(mask))])
    psm = segment_pass(cm2, segments, focal=mask.any(1), **pass_kw)
    return MaskedPass(ps=psm, mask=mask, share=float(share), min_side=float(min_side), seed=int(seed), sides=sides)


_PATTERNS = ('A', 'B', 'C')
_PATTERN_RATES = {'A': ('1', 'TT', 'x', 'UU'), 'B': ('1', 'TT', 'x'), 'C': ('1', 'TT')}


def _lr_mul(f, g):
    """Low-rank factors of the product of two pair functions given as factors (U, V)."""
    (Uf, Vf), (Ug, Vg) = f, g
    n = Uf.shape[0]
    return ((Uf[:, :, None] * Ug[:, None, :]).reshape(n, -1),
            (Vf[:, :, None] * Vg[:, None, :]).reshape(n, -1))


def _pattern_lr(a):
    """Low-rank factors of the pattern indicators of the pairs (module notes): A both members
    covered, C neither, B one (a: (n,) bool covered)."""
    a = np.asarray(a, float)
    one = np.ones_like(a)
    return {'A': (a[:, None], a[:, None]), 'C': ((1 - a)[:, None], (1 - a)[:, None]),
            'B': (np.stack([a, one, -2 * a], 1), np.stack([one, a, a], 1))}


def _pattern_of(a, i, x):
    ai, ax = a[i], a[x]
    return np.where(ai & ax, 0, np.where(ai | ax, 1, 2))


def _rates(D, e):
    """Observed rates per haplotype pair: (r_TT, r_x, r_UU), 0 where the exposure is 0."""
    ex = e[:, 0] + e[:, 1]
    rx = np.where(ex > 0, (D[:, 1] + D[:, 2]) / (4.0 * np.where(ex > 0, ex, 1.0)), 0.0)
    ru = np.where(e[:, 2] > 0, D[:, 3] / (4.0 * np.where(e[:, 2] > 0, e[:, 2], 1.0)), 0.0)
    return {'1': np.ones(D.shape[0]), 'TT': D[:, 0] / 4.0, 'x': rx, 'UU': ru}


@dataclass
class MaskedFill:
    """`masked_fill`'s result: the coverage-masked fill of the hidden class parts on every pair
    (module notes, The coverage-masked fill), with the coefficients g and their delete-one-block
    values.  Pass it as `falconer.rdr_ibd.fit_classes(calibration=)`, as a `ClassMap`.

    i, x, D, e      the pair table's rows, observed classes (P, 4), exposures (P, 3)
    coverage        (n,) expected coverage (the exposures of the pairs not listed)
    min_coverage    a member counts as covered (pattern) at this coverage or more
    names           the coefficients: 'x|A:TT' is the loading of the hidden part of D_UT + D_TU,
                    for pattern A pairs, on the rate of D_TT (A both members covered, B one,
                    C neither; '1' the mean term)
    g, g_se, g_cov  the coefficients, delete-one-block SEs and covariance
    g_loo           (B, K) their delete-one-block values (hash blocks of `groups`, as the class fit)
    patterns        {type: {pattern: number of regression pairs listed}}
    fallback        {pattern: pattern used instead} for patterns without enough masked pairs
    n_masked, n_pairs   masked people, analysis pairs with a masked member listed"""
    i: np.ndarray
    x: np.ndarray
    D: np.ndarray
    e: np.ndarray
    coverage: np.ndarray
    min_coverage: float
    names: list
    g: np.ndarray
    g_se: np.ndarray
    g_cov: np.ndarray
    g_loo: np.ndarray = field(default=None, repr=False)
    patterns: dict = field(default_factory=dict)
    fallback: dict = field(default_factory=dict)
    n_masked: int = 0
    n_pairs: int = 0

    @property
    def n(self):
        return int(self.coverage.size)

    @property
    def param_names(self):
        return tuple(self.names)

    def params(self):
        return np.asarray(self.g, float).copy()

    def param_active(self, name):
        return True

    def param_sums(self, name):
        return ('S_x',) if name.startswith('x|') else ('S_UU',)

    def param_loo(self):
        if self.g_loo is None:
            return None
        return self.g_loo, np.arange(self.g_loo.shape[0], dtype=np.int64)

    def _coef(self, params, typ, pat):
        """{rate: coefficient} of one hidden type and pattern (with the fallback)."""
        pat = self.fallback.get(pat, pat)
        pv = self.g if params is None else params
        return {r: float(pv[self.names.index('%s|%s:%s' % (typ, pat, r))]) for r in _PATTERN_RATES[pat]}

    def hidden(self, params=None):
        """(P, 2) the fill of the hidden parts of D_UT + D_TU and D_UU on the listed pairs."""
        a = self.coverage >= self.min_coverage
        pat = _pattern_of(a, self.i, self.x)
        r = _rates(self.D, self.e)
        h = {'x': 4.0 * (2.0 - self.e[:, 0] - self.e[:, 1]), 'UU': 4.0 * (1.0 - self.e[:, 2])}
        out = np.zeros((self.i.size, 2))
        for k, typ in enumerate(('x', 'UU')):
            for q, pn in enumerate(_PATTERNS):
                sel = pat == q
                if not sel.any():
                    continue
                cf = self._coef(params, typ, pn)
                out[sel, k] = h[typ][sel] * sum(c * r[rn][sel] for rn, c in cf.items())
        return out

    def sums(self, params=None):
        """(P, 3) the filled sums S_TT, S_x, S_UU of the listed pairs."""
        Hh = self.hidden(params)
        return np.stack([self.D[:, 0], self.D[:, 1] + self.D[:, 2] + Hh[:, 0], self.D[:, 3] + Hh[:, 1]], 1)

    def low_rank(self, params=None):
        """[None, (U, V), (U, V)]: the fill of a pair not listed (no IBD: rates 0, so the
        mean terms alone), S_x = 4 (2 - c_i - c_x) g_x(pattern), S_UU = 4 (1 - c_i c_x)
        g_UU(pattern)."""
        c = np.clip(np.asarray(self.coverage, float), 0.0, 1.0)
        one = np.ones_like(c)
        P = _pattern_lr(c >= self.min_coverage)
        hx = (np.stack([4 * (1 - c), 4 * one], 1), np.stack([one, 1 - c], 1))
        hu = (np.stack([4 * one, -4 * c], 1), np.stack([one, c], 1))
        out = [None]
        for typ, h in (('x', hx), ('UU', hu)):
            Us, Vs = [], []
            for pn in _PATTERNS:
                U_, V_ = _lr_mul(h, P[pn])
                Us.append(self._coef(params, typ, pn)['1'] * U_)
                Vs.append(V_)
            out.append((np.hstack(Us), np.hstack(Vs)))
        return out

    def targets(self, params=None, suffix=''):
        """The three filled sums as `falconer.he.fit_pairs` targets (as `ClassMap.targets`)."""
        S = self.sums(params)
        lr = self.low_rank(params)
        names = ['S_TT' + suffix, 'S_x' + suffix, 'S_UU' + suffix]
        t = {nm: (self.i, self.x, S[:, k]) for k, nm in enumerate(names)}
        low = {nm: (None if lr[k] is None else lr[k] + ((self.i, self.x),)) for k, nm in enumerate(names)}
        return t, low, dict(zip(names, (2.0, 0.0, 2.0)))


def masked_fill(ps, masked, *, focal, sibship=None, groups=None, max_window=0.0, n_blocks=100,
                min_coverage=0.05, min_pairs=100, log=None):
    """The coverage-masked fill (module notes, The coverage-masked fill): for each hidden type
    (the hidden part of D_UT + D_TU, one side hidden; of D_UU) the HE regression, in the class
    fit's own moment equations, of the parts that masking hid on the observed rates of the
    masked data, each scaled by the hidden exposure; a `MaskedFill` to pass as
    `falconer.rdr_ibd.fit_classes(calibration=)`.

    Experimental and opt-in: its assumption that masked sides resemble truly uncovered ones
    fails (coverage is not missing at random; module notes), so the map is wrong entry by entry
    even where v comes out close.  The calibrated fill (`ClassMap`) is the default.

    ps          the full pass (`PairSums`)
    masked      `mask_pass`'s result for it
    focal, sibship, max_window   the class fit's set of pairs: pairs with a focal member, not
                within a sibship (default ps.sibship), not related inside a traced window
                (window share above max_window; None keeps them)
    groups, n_blocks   jackknife units and blocks (default the sibships, 100: those of
                fit_classes' default, so the delete-one-block values line up with the fit's)
    min_coverage   a member counts as covered for the pattern at this expected coverage
    min_pairs   a pattern needs this many listed regression pairs; else its pairs use the
                next pattern's coefficients (C -> B -> A), recorded in `fallback`

    Assumption: given the observed rates, a masked side resembles a truly uncovered one (its
    hidden IBD relates to the observed classes as an uncovered side's does).  Coverage is set
    by which relatives are genotyped, not by IBD with unrelated families, and the pairs within
    a family are out of the fit already."""
    from .he_pairs import fit_pairs
    n = ps.n
    sib = ps.sibship if sibship is None else np.asarray(sibship)
    grp = sib if groups is None else np.asarray(groups)
    foc = np.asarray(focal, bool)
    tab = ps.table()
    i, x = np.asarray(tab['i'], np.int64), np.asarray(tab['x'], np.int64)
    D = np.stack([np.asarray(tab[k], float) for k in _MAP_COLUMNS], 1)
    e = np.clip(np.stack([np.asarray(tab[k], float) for k in ('e_UT', 'e_TU', 'e_UU')], 1), 0, 1)
    w = np.asarray(tab['window'], float)
    c = np.clip(ps.coverage(), 0, 1)
    pm = masked.ps
    cm_ = np.clip(pm.coverage(), 0, 1)
    mk = np.asarray(masked.mask, bool).any(1)
    # rows of the regression: the listed pairs with a masked member; their masked values
    R = np.flatnonzero(mk[i] | mk[x])
    iR, xR = i[R], x[R]
    key = iR * n + xR
    km = pm.keys
    pos = np.searchsorted(km, key)
    hit = (pos < km.size) & (km[np.minimum(pos, max(km.size - 1, 0))] == key) if km.size else np.zeros(R.size, bool)
    Dm = np.zeros((R.size, 4))
    if hit.any():
        Dm[hit] = pm.classes()[pos[hit], :4]
    Dm[:, 0] = D[R, 0]                                   # D_TT does not depend on coverage
    wR = w[R]
    em = np.stack([wR + (1 - wR) * cm_[iR], wR + (1 - wR) * cm_[xR], wR + (1 - wR) * cm_[iR] * cm_[xR]], 1)
    am = cm_ >= min_coverage
    patR = _pattern_of(am, iR, xR)
    r = _rates(Dm, em)
    hk = {'x': 4.0 * ((e[R, 0] + e[R, 1]) - (em[:, 0] + em[:, 1])), 'UU': 4.0 * (e[R, 2] - em[:, 2])}
    Hk = {'x': (D[R, 1] + D[R, 2]) - (Dm[:, 1] + Dm[:, 2]), 'UU': D[R, 3] - Dm[:, 3]}
    # pairs without IBD: rates 0, hidden part 0, mean terms h (pattern) in low rank
    d = c - cm_
    one = np.ones(n)
    hlr = {'x': (np.stack([4 * d, 4 * one], 1), np.stack([one, d], 1)),
           'UU': (np.stack([4 * c, -4 * cm_], 1), np.stack([c, cm_], 1))}
    Plr = _pattern_lr(am)
    cnt = {pn: int((patR == q).sum()) for q, pn in enumerate(_PATTERNS)}
    use = [pn for pn in _PATTERNS if cnt[pn] >= min_pairs]
    if not use:
        raise ValueError('masked_fill: no pattern has %d masked pairs' % min_pairs)
    fallback = {}
    for pn in _PATTERNS:
        if pn not in use:
            fallback[pn] = next(q for q in ({'C': 'BA', 'B': 'AC', 'A': 'BC'}[pn]) if q in use)
    exw = None
    if max_window is not None:
        wsel = w > max_window
        exw = (i[wsel], x[wsel])
    names, g, gloo, gcov, patterns = [], [], [], [], {}
    ydum = np.random.default_rng(0).normal(size=n)
    B_ = None
    for typ in ('x', 'UU'):
        regs, low, dg, nm_t = {}, {}, {}, []
        for q, pn in enumerate(_PATTERNS):
            if pn not in use:
                continue
            sel = patR == q
            for rn in _PATTERN_RATES[pn]:
                nm = '%s|%s:%s' % (typ, pn, rn)
                regs[nm] = (iR, xR, np.where(sel, hk[typ] * r[rn], 0.0))
                dg[nm] = 0.0
                low[nm] = (_lr_mul(hlr[typ], Plr[pn]) + ((iR, xR),)) if rn == '1' else None
                nm_t.append(nm)
        res = fit_pairs(regs, ydum, pairs=foc, exclude_within=sib, exclude_pairs=exw, low_rank=low, diag=dg,
                        groups=grp, n_blocks=n_blocks, se='jackknife', n_probes=2, log=log,
                        targets={'H': (iR, xR, Hk[typ])}, target_diag={'H': 0.0})
        K = len(nm_t)
        gt = np.linalg.solve(res.M, res.target_M[:, 0])[:K]
        B = res.DM.shape[0]
        lo = np.full((B, K), np.nan)
        for b in range(B):
            try:
                lo[b] = np.linalg.solve(res.M - res.DM[b], res.target_M[:, 0] - res.target_DM[b, :, 0])[:K]
            except np.linalg.LinAlgError:
                pass
        if B_ is not None and B != B_:
            raise ValueError('masked_fill: the two regressions have different blocks')
        B_ = B
        names += nm_t
        g.append(gt)
        gloo.append(lo)
        patterns[typ] = {pn: cnt[pn] for pn in use}
    g = np.concatenate(g)
    gloo = np.hstack(gloo)
    with np.errstate(invalid='ignore'):
        Dl = gloo - np.nanmean(gloo, 0)
        gc = (B_ - 1) / B_ * np.nan_to_num(Dl).T @ np.nan_to_num(Dl)
    return MaskedFill(i=i, x=x, D=D, e=e, coverage=c, min_coverage=float(min_coverage), names=names, g=g,
                      g_se=np.sqrt(np.maximum(np.diag(gc), 0.0)), g_cov=gc, g_loo=gloo, patterns=patterns,
                      fallback=fallback, n_masked=int(mk.sum()),
                      n_pairs=int(((foc[iR] | foc[xR]) & (sib[iR] != sib[xR])).sum()))


# ---- fill and assembly ------------------------------------------------------------------------

def _fill_core(D, e, mu, tau2, sigma2, tau2_uu=np.nan, uu='pooled'):
    """The calibrated fill (module notes) with the given parameters; uu='separate' fills D_UU
    with w_uu = w tau2_uu / tau2."""
    out = D[:, :4].copy()
    E = 4.0 * (1.0 + e.sum(1))
    r = D[:, :4].sum(1) / E
    w = _w(tau2, sigma2, E)
    miss = 4.0 * (1.0 - e)
    out[:, 1:3] += miss[:, :2] * (mu + w * (r - mu))[:, None]
    wu = w * (tau2_uu / tau2) if (uu == 'separate' and np.isfinite(tau2_uu) and tau2 > 0) else w
    out[:, 3] += miss[:, 2] * (mu + wu * (r - mu))
    return out


def fill_classes(D, e, rule='calibrated', calibration=None, mu=None, uu='separate'):
    """Filled class sums (P, 4) (D_TT, D_UT, D_TU, D_UU; shares of the genome) from observed
    classes D (P, 4) and observed exposures e (P, 3) of D_UT, D_TU, D_UU (module notes).

    rule  'calibrated' (needs `calibration`), 'mean', 'ratio', or 'none' (observed only)
    mu    the mean rate (default the calibration's)
    uu    'separate' (default, as `class_map`): D_UU takes its own calibrated slope
          (`FillCalibration.w_uu`; the pooled slope when the calibration has no tau2_uu);
          'pooled': the slope of the other classes"""
    D = np.asarray(D, float)
    e = np.clip(np.asarray(e, float), 0.0, 1.0)
    out = D[:, :4].copy()
    if rule == 'none':
        return out
    if mu is None:
        if calibration is None:
            raise ValueError("rule %r needs a calibration or mu" % rule)
        mu = calibration.mu
    miss = 4.0 * (1.0 - e)
    if rule == 'mean':
        m = np.full(e.shape, mu)
    elif rule == 'ratio':
        m = np.where(e > 0, D[:, 1:4] / np.where(e > 0, 4.0 * e, 1.0), mu)
    elif rule == 'calibrated':
        if calibration is None:
            raise ValueError("rule 'calibrated' needs a calibration")
        if uu not in ('pooled', 'separate'):
            raise ValueError("uu must be 'pooled' or 'separate', got %r" % (uu,))
        return _fill_core(D, e, mu, calibration.tau2, calibration.sigma2,
                          getattr(calibration, 'tau2_uu', np.nan), uu)
    else:
        raise ValueError('unknown fill rule %r' % rule)
    out[:, 1:4] += miss * m
    return out


def _r_from_classes(F, k0):
    """(R_oo, R_op, R_pp) numerators minus centering, over 1 - K0 (module notes)."""
    s = 1.0 - k0
    oo = (F[..., 0] / 2 - 2 * k0) / s
    op = (F[..., 0] / 2 + (F[..., 1] + F[..., 2]) / 4 - 4 * k0) / s
    pp = (F[..., :4].sum(-1) / 4 - 4 * k0) / s
    return oo, op, pp


@dataclass
class AssembledR:
    """`assemble`'s result.

    R_oo, R_op, R_pp    (n, n) dense (centered, unit diagonal) or scipy.sparse CSR (the pairs
                        with any IBD, uncentered: the value minus nothing; unit diagonal; see
                        low_rank)
    k0                  the mean kinship of the analysis pairs
    fill                the rule;  focal: the (n,) mask that defined the analysis pairs
    low_rank            sparse output only: {name: (U, V)}, U[i] @ V[x] the value of a pair
                        i != x without IBD, uncentered (module notes); with the calibrated
                        rule, w is taken at the exposure of a pair with mean coverages;
                        valid for analysis pairs only when the pass had a focal set
    filled              (P, 4) the filled classes of the listed pairs
    pairs               sparse output: (i, x) of the listed pairs"""
    R_oo: object
    R_op: object
    R_pp: object
    k0: float
    fill: str
    focal: np.ndarray
    low_rank: dict = None
    filled: np.ndarray = None
    pairs: tuple = None

    def rdr_inputs(self):
        """([R_oo, R_pp, R_op], low_rank list in that order): the arguments of
        `falconer.rdr.fit(mats, y, method='he', low_rank=lr, pairs=focal)` (sparse output; the
        low-rank parts are the values of the pairs without IBD, which `he_pairs.fit_pairs`
        solves exactly).  Each low-rank entry is (U, V, (i, x)) with the listed pairs, so that a
        listed pair whose value is 0 (a window pair without IBD) stays 0 rather than taking
        the low-rank value."""
        order = ('R_oo', 'R_pp', 'R_op')
        mats = [getattr(self, k) for k in order]
        if self.low_rank is None:
            return mats, [None] * 3
        lr = [tuple(self.low_rank[k]) + ((self.pairs[0], self.pairs[1]),) for k in order]
        return mats, lr


def assemble(ps, *, fill='calibrated', calibration=None, focal=None, output='sparse', k0=None,
             uu='separate'):
    """R_oo, R_op, R_pp from the pass (module notes): an `AssembledR`.

    fill        'calibrated' (default; `calibration` from `calibrate_fill`), 'mean', 'ratio'
    uu          with the calibrated fill: 'separate' (default, as `class_map`) fills D_UU with
                its own slope w_uu, 'pooled' with the slope of D_UT + D_TU (`fill_classes`)
    focal       (n,) bool: the analysis pairs are those with at least one focal member
                (D-0190 (2)); K0 is their mean kinship.  None: every pair
    output      'sparse' or 'dense'
    k0          override K0"""
    n = ps.n
    tab = ps.table()
    D = np.stack([tab['D_TT'], tab['D_UT'], tab['D_TU'], tab['D_UU']], axis=1)
    e = np.stack([tab['e_UT'], tab['e_TU'], tab['e_UU']], axis=1)
    mu = None
    if fill in ('mean', 'ratio') and calibration is None:
        mu = mean_rate(ps)
    if uu not in ('pooled', 'separate'):
        raise ValueError("uu must be 'pooled' or 'separate', got %r" % (uu,))
    Fl = fill_classes(D, e, fill, calibration, mu=mu, uu=uu)
    if focal is None:
        foc = np.ones(n, bool) if ps.focal is None else ps.focal
    else:
        foc = np.asarray(focal, bool)
        if ps.focal is not None and (foc & ~ps.focal).any():
            raise ValueError('assemble: focal people outside the focal set of the pass')
    i, x = tab['i'], tab['x']
    inset = foc[i] | foc[x]
    n_set = n * (n - 1) / 2 - (n - foc.sum()) * (n - foc.sum() - 1) / 2
    if k0 is None:
        k0 = float(D[inset, 0].sum() / 4.0 / n_set) if n_set > 0 else 0.0
    mu_v = calibration.mu if calibration is not None else mu
    c = ps.coverage()
    if output == 'dense':
        # every pair: zero observed IBD with exposures from the coverages, then the listed
        ii, xx = np.triu_indices(n, 1)
        e0 = np.stack([c[ii], c[xx], c[ii] * c[xx]], axis=1)
        F0 = fill_classes(np.zeros((ii.size, 4)), e0, fill, calibration, mu=mu_v, uu=uu)
        mats = [np.zeros((n, n)) for _ in range(3)]
        for M, v in zip(mats, _r_from_classes(F0, k0)):
            M[ii, xx] = v
        for M, v in zip(mats, _r_from_classes(Fl, k0)):
            M[i, x] = v
        if ps.focal is not None:
            nf = ~ps.focal
            for M in mats:
                M[np.ix_(nf, nf)] = np.nan
        for M in mats:
            M += M.T
            np.fill_diagonal(M, 1.0)
        return AssembledR(*mats, k0=k0, fill=fill, focal=foc, filled=Fl)
    s = 1.0 - k0
    vals = [(Fl[:, 0] / 2) / s, (Fl[:, 0] / 2 + (Fl[:, 1] + Fl[:, 2]) / 4) / s,
            Fl[:, :4].sum(1) / 4 / s]
    mats = []
    for v in vals:
        M = sps.coo_matrix((np.r_[v, v], (np.r_[i, x], np.r_[x, i])), shape=(n, n)).tocsr()
        mats.append((M + sps.identity(n, format='csr')).tocsr())
    # pairs without IBD: filled zero-IBD value, low rank in (1, c) at a fixed w
    if fill == 'none':
        m0 = m0u = 0.0
    elif fill == 'calibrated':
        Ebar = 4.0 * (1.0 + 2 * c.mean() + c.mean() ** 2)
        m0 = mu_v * (1.0 - float(calibration.w(Ebar)))
        m0u = mu_v * (1.0 - float(calibration.w_uu(Ebar))) if uu == 'separate' else m0
    else:
        m0 = m0u = mu_v if mu_v is not None else 0.0
    one = np.ones(n)
    # missing UT + TU: 4 m0 (2 - c_i - c_x), missing UU: 4 m0u (1 - c_i c_x) (m0u = m0 unless
    # D_UU has its own slope); so the zero-IBD value of R_op is m0 (2 - c_i - c_x) / s =
    # U_i . V_x with U = m0/s [1, -c], V = [2 - c, 1]; of R_pp
    # (m0 (2 - c_i - c_x) + m0u (1 - c_i c_x)) / s with U = [1, -c] / s,
    # V = [m0 (2 - c) + m0u, m0 + m0u c] (with m0u = m0: m0/s [1, -c] and [3 - c, 1 + c])
    U = (m0 / s) * np.stack([one, -c], 1)
    low = {'R_oo': (np.zeros((n, 1)), np.zeros((n, 1))),
           'R_op': (U, np.stack([2 - c, one], 1)),
           'R_pp': (np.stack([one, -c], 1) / s, np.stack([m0 * (2 - c) + m0u, m0 + m0u * c], 1))}
    return AssembledR(*mats, k0=k0, fill=fill, focal=foc, low_rank=low, filled=Fl, pairs=(i, x))


# ---- indicators and selection -----------------------------------------------------------------

def indicators(fam, anal_ids, ids=None):
    """Sparse (n, n) indicator matrices over the analysis people `anal_ids` (zero diagonal):
    'sibling' (the same two parents in the graph) and 'mate_pair' (the two parents of a couple,
    both analysis people); design section 4."""
    if ids is None:
        lb = getattr(fam, 'labels', None)
        ids = np.asarray(lb).astype(str) if lb is not None else np.arange(fam.n_nodes).astype(str)
    ids = np.asarray(ids).astype(str)
    anal = np.asarray(anal_ids).astype(str)
    n = anal.size
    row = {p: q for q, p in enumerate(anal.tolist())}
    cp = fam.couples()
    si, sx, mi, mx = [], [], [], []
    for c in range(cp.mother.size):
        kids = [row[ids[v]] for v in cp.children_of(c).tolist() if ids[v] in row]
        for a in range(len(kids)):
            for b in range(a + 1, len(kids)):
                si.append(kids[a])
                sx.append(kids[b])
        m, f = ids[int(cp.mother[c])], ids[int(cp.father[c])]
        if m in row and f in row:
            mi.append(row[m])
            mx.append(row[f])

    def sym(a, b):
        a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
        d = np.ones(2 * a.size)
        return sps.coo_matrix((d, (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    return dict(sibling=sym(si, sx), mate_pair=sym(mi, mx))


def select_focal(people, rule='certain', min_share=0.5):
    """(n,) focal people of D-0190 (2): the analysis pairs are those with at least one focal
    member.  rule 'certain' (default: the certain coverage of the parents, counted on the
    parental sum, at least `min_share`; step 1 finding 1 and validation decision D1: a person
    with one genotyped full sibling has about 1/2, a quarter from the IBD0 stretches and a
    quarter from the IBD1 stretches), 'certain_role' (each parent's allele certain on its own,
    the earlier figure: about 0.28 for one genotyped sibling, since the IBD1 stretches count
    only where the parental side is resolved), 'expected' (posterior mean coverage), 'any'
    (expected coverage above 0), 'everyone' (the negative control).  `people`:
    `PairSums.people()` or a `PairSums`."""
    if hasattr(people, 'people'):
        people = people.people()
    if rule == 'certain':
        return np.asarray(people['coverage_certain']) >= min_share
    if rule == 'certain_role':
        return np.asarray(people['coverage_certain_role']) >= min_share
    if rule == 'expected':
        return np.asarray(people['coverage']) >= min_share
    if rule == 'any':
        return np.asarray(people['coverage']) > 0
    if rule == 'everyone':
        return np.ones(np.asarray(people['coverage']).size, bool)
    raise ValueError('unknown rule %r' % rule)
