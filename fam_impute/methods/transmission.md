# Transmission stage B: decisions that must not depend on the CPU

The `transmission` method's stage B (`falconer/fam_impute/transmission/_chain.py`, `_lumped.py`)
runs a chain over transmission states and prunes light states as it goes. Its floating-point
weights differ between CPU types in their last bits: numpy and OpenBLAS pick different kernels
by instruction set (AVX-512 on Xeon 8468 nodes, AVX2 on Xeon E5-2683 v4 nodes), and an
eigendecomposition or a sum rounds differently. Posteriors and log Z then differ by about
1e-15, which is harmless. A pruning decision that turns on that noise is not: it changes which
states survive, the discarded mass, the step counts, and, near a limit, the outcome. This page
lists the decisions and the rule that makes them CPU-independent. Stage B's C kernels (below)
make none of these decisions, so the rule stays in one place, the Python chain.

## Reading called segments: phased by default (D-0159)

Stage B reads called segments **phased** unless told otherwise. With `labels=None` (or
`'phased'`), `trace_window`, `trace_pedigree` and `trace_couple` label every genotyped person
(in `trace_pedigree`, every person the compile labeled) and give each the label-switch rate
`SWITCH_PER_CM` = 0.033 per cM (sex-averaged) per person. That is the rate the J-3 caller
census measured: label changes along true IBD1 segments of hap-IBD calls with phasing errors at
0.1% of heterozygous sites on array-density founders with LD
(`notes/fam_impute/J3_caller_errors.md`). It is also the rate the J-3b benches used, for the
label model and for the soft model's switch charge (3.3 per Morgan in `j0b_contradictions.py`'s
measured call models), and the default of `LabelModel.preset('phased' | 'origin')`.

The options (`resolve_labels` in `_maps.py`):

| `labels` | reading |
|---|---|
| `None` or `'phased'` | every genotyped person labeled, switch rate `SWITCH_PER_CM` |
| `'unphased'` | nobody labeled: haplotype indices are ignored |
| a `LabelModel` | as given (`LabelModel.preset('phased', ids, switch_per_cm=...)`, `'origin'`, or a model with per-person rates, switch tables and origin evidence) |

Phased reading needs a haplotype index on both sides of every segment. A `SegmentIndex` with
segments lacking them (`SegmentIndex.phased` false) raises a ValueError under the default that
names `labels='unphased'`; there is no silent fallback. On exact segments phasing costs nothing;
the J-3b follow-up found that the cost of the phased level comes from independent label switches
(at most about 4 points of truth weight on ukb_like), with the parental-sum readout at most about
1% worse and better in dense pedigrees. A stress test with realistic phasing (rephased with a
phasing tool, then called) is parked. Tests and benches name their reading explicitly.

## Window members without IBD calls (`called`)

The IBD calls may cover fewer people than the pedigree does. The real UK Biobank 2 cM calls
cover a set closed under KING degree 0-3 and IBDkin degree 3 or closer, but a couple's window
takes its degrees from pedImpute's pedigree, and pedImpute can infer a degree-3 link that
neither KING nor IBDkin reports. A window can then hold a genotyped relative who has no calls.
Read as given, every pair with her would enter the chain as code 0 ("shares nothing"), which is
wrong evidence, not missing evidence: the chain would rule out her sharing with the others.

`trace_window`, `trace_pedigree` and `trace_couple` take `called`, the ids of the people with
IBD calls (a collection of person ids; `None`, the default, means everyone). For an observed
person outside it:

- **Pairs.** Every pair with her is unconstrained (code -1 on the whole chromosome, as for the
  outside mask of design 3.4.1). Segments of hers, if the `SegmentIndex` has any, are ignored.
- **Readout.** She stays observed: the configurations name her alleles, with their sharing
  given by the pedigree alone (and by the called people's segments through the meioses she
  shares with them), and stage C uses her genotypes where they are present. Without
  genotypes she has no edge in the readout, as any missing call.
- **Labels.** Under the phased default she is **unlabeled**: a label is what a segment's
  haplotype indices say about which of her haplotypes came from which parent, and she has no
  segments, so a label bit would carry no evidence (it would be dropped as free and
  side-coded with a posterior of 1/2). Unlabeled, the readout uses her unphased genotype,
  which holds the same information per SNP. A `LabelModel` passed explicitly is used as given:
  origin evidence for her (a parent-of-origin phasing) still labels her. `trace_pedigree`
  takes labels from its compile, so its caller compiles her unlabeled, as `trace_window` does;
  a label bit she keeps there is dropped as free.
- **Free labels.** More generally, a person whose segments all lie in unconstrained pairs
  counts as sharing nothing for the label rule (`people_with_segments` skips unconstrained
  pairs), so her label bit is dropped as free rather than tracked without evidence.
- **Outside mask and links.** `trace_couple` builds the outside mask (`outside_pairs`) and the
  links (`outside_links`, TM-2c) over the called members only: a link for a pair left
  unconstrained anyway would only add bits.

Diagnostics, per chromosome of a window: `ChromTrace.uncalled` (her id and any other's),
`diagnostics['uncalled']` (people) and `diagnostics['pairs_uncalled']` (pairs with at least one
of them); `diagnostics['pairs_unconstrained']` is the total, the outside mask included. The
counts are in the diagnostics of 'failed' and 'over_limit' chromosomes too.

**A 4 cM fallback for these pairs** (not built). If a 4 cM call set covers the uncalled
person (hap-IBD at 4 cM gives haplotype indices too), the plumbing is easy: merge those pairs'
segments into the `SegmentIndex` and make `called` per pair rather than per person. The strict
chain needs nothing else. The soft model does: `SoftModel.min_cm` is one number for every pair,
and the truncation, miss and false-segment weights all depend on it, so mixing 2 cM and 4 cM
pairs in one chain needs a per-pair minimum length. That is a moderate change to `_soft.py`,
and the 4 cM pairs' call model (start values from the J-3 census at 4 cM) is a choice to make.

## Where floating point decides something

| site | decision | robust? |
|---|---|---|
| `_Runner._prune` (exact and lumped chains) | which states are dropped after each step | made robust (below) |
| `LumpedRunner._hidden`, finite-state projection | `lost <= tol`, classes with `yb > tol / nb` | margins checked (below) |
| same, fallback when no class passes `tol / nb` | the heaviest absorbing class | made robust (below) |
| `filter`, `run`, `_jump`, `_to_op` | `s > 0`, `z0 > 0`, `w > 0` (exact zeros) | not noise-sensitive |
| enumeration, closure, consistency checks | which states match an observation | combinatorial |
| `max_live`, `max_steps`, `closure_cap`, root choice | counts compared with limits | combinatorial |
| `_Runner.mask_k` | how many events may cross a masked region, or a restart | scalar `math` on map values (the same libm on every node) |

Everything else that decides (the searches, the step counting, the choice of root by the size
of its compatible set) works on integers and bit patterns, so it is the same on every CPU once
the live sets are.

## The pruning rule

Pruning sorts the normalized weights $a$ of the live states from light to heavy and drops the
lightest states whose cumulative weight is at most `prune` (default 1e-6). The pedigree's
symmetries make some states exactly equal in weight; in floating point they come out equal up
to noise, and when the cut fell inside such a group, the noise decided which of them survived.

The rule:

1. Sort $a$ ascending (stable).
2. Split the sorted weights into **tie groups**: a weight joins the previous one's group when it
   exceeds it by at most `_TIE_RTOL` $\cdot a$ + `_TIE_ATOL` (1e-11 and 1e-13).
3. Inside each group, order the states by index. A live set's order is the same on every CPU:
   sorted by state key in the exact chain, class order in the lumped chain.
4. Cumulate the weights in that order and cut as before: drop the leading states whose cumulative
   weight is at most `prune`, keeping at least one state.

Bit-equal ties were already ordered by index (a stable sort), so the rule changes a result only
where the cut fell inside a group tied up to noise but not bit-equal: decisions that were
within float noise. Where a gap between weights sits within noise of the tolerance, the grouping
could still differ between CPUs; the tolerances are at least 40 times the measured noise, and
gaps between neighboring weights near the cut are rare around 1e-13, so this did not happen on
the benches.

The cumulative weight at the cut needs no tolerance: on the eleven phase-B benches it was never
within 1e-5 (relative) of `prune`, about 1e5 times the noise of that sum.

The finite-state projection of the lumped chain adds every absorbing class with more than
`tol / nb` of the mass. When none has, it adds the heaviest class; among classes tied with the
heaviest under the same tolerance, it takes the first in class order.

`prune = 0` (keep every state of positive weight) is not made robust: a weight that is zero up
to noise can survive on one CPU only. It is a test setting.


## The measurements

Traces of every pruning decision on the eleven phase-B benches (853 windows, 38,908 pruning
decisions), run with falconer's Python on a Xeon 8468 node and on a Xeon E5-2683 v4 node:

- the noise between the two CPUs in the normalized weights, for the same live set, is at most
  about 5e-16 absolute on weights below 1e-4 and 1e-14 near 1;
- in 651 decisions (1.7%) the plain cut fell inside a group tied only up to noise; the rule
  orders those by state key. Before the fix the first such decision changed a window's live
  sets in 3 of the 122 windows of the two benches compared (bn05_sparse_origin and
  called_rm_unphased);
- after the fix the two CPUs give identical live sets, step counts, outcomes and diagnostics in
  all 853 windows. Posteriors differ by at most 5e-13 absolute, log Z by 2e-14 relative, and
  the discarded mass by 2e-9 relative (the same states, summed in a different rounding);
- against the previous code on the 8468 nodes, 126 windows have a different live set (43 with
  different step counts), all from those decisions: no outcome changes, log Z moves by at most
  9e-6 (median 6e-12), about the pruned mass, and the orientation posteriors do not move.

## The C kernels

Stage B's inner loops run in C when falconer's kernels are built (`fam_impute/_transmission.c`,
bound by `transmission/_kernel.py`, D-0121): the memoized search (`StateSpace.start`), the
consistency and single-event move checks, the closure, the pair codes, and the lumped chain's
class listing and class ids. These are the "enumeration, closure, consistency checks" rows of
the table above: integers and bit patterns only, no floating point, so they decide the same on
every CPU. Pruning, the finite-state projection and the rest of the chain's algebra stay in
Python, so the rule above applies unchanged.

The C path gives the Python path's outputs exactly: the same states in the same order, the same
step counts (in algorithm steps, one limit for both paths, D-0110), the same stop reasons, and
therefore the same posteriors and log Z. The Python methods are the reference; `FSG_NO_KERNEL=1`
(all of falconer's kernels) or `_kernel.use_kernel(False)` runs them, and stage B falls back to
them when the kernel cannot be built. The tests run every transmission test on both paths
(`tests/api/conftest.py`) and compare the paths directly (`test_transmission_kernel.py`).

## Soft evidence for called segments (J-3)

With `ChainOptions(soft=SoftModel(...))` the chain runs on edited observations
(`transmission/_soft.py`; design `notes/fam_impute/J3_soft_evidence_design.md`): a live entry is
a (state, pattern) pair, the pattern being the open edits (a shifted segment end, a truncated
one, a false or background run, a gap, a missed segment) that fix each pair's edited code.
The missed-segment edit U is lazy by default (D-0156): it is tried only at a breakpoint where
the chain would otherwise restart; `SoftModel(lazy_u=False)` tries it at every breakpoint (eager
U: slightly fewer confident-wrong sites, lower weight on truth in dense families, about 3x the
states). Nothing new runs in C:
the hidden moves call the closure with a pattern's edited codes, and the breakpoint step calls
the same move check with -1 on the pairs that have a choice, then reads those pairs' codes with
`pair_codes`. So the kernels stay exact against Python, and the decisions keep their rules:

| site | decision | robust? |
|---|---|---|
| `SoftRunner.sfilter` (exact and lumped) | which entries are dropped | the pruning rule above, over entries ordered by pattern (sorted edit tuples) then state key; edit-free entries pruned among themselves (`_sprune`) |
| `_Pattern`, `_combine` | which edits a candidate may open or close | combinatorial (codes, transition indices, distances against the reach) |
| lazy U | whether U is tried at a breakpoint | combinatorial (no candidate survives without it) |
| probe (`_beyond_one_person`) | which impossible intervals are dropped up front | combinatorial (a closure search per person) |
| readout mixing (`chrom_weights`) | none (weights only) | - |
| root patterns (`_root_patterns`) | which edits are enumerated open at the root | combinatorial (codes, distances; combinations only among at most 24 single edits) |

The edits' weights (open and close factors, per-Morgan costs) only scale weights. The live-set
limit counts entries (states times patterns).

Weights (design section 10): every breakpoint of every pair carries one factor per Morgan. The
pairs that follow an event are its host (the event's rate) and witnesses at distance 0 (rho/4
each); a shifted end (S) is a witness at (rho/8)(1 + rho d) e^{-rho d}; further pairs of one
person's switch are its witnesses in the same way. On exact segments every path pays the same
(rho/4)^(k-1) at a breakpoint k pairs see, so S alone gives the strict posterior.

Pruning: entries with no open edit are pruned among themselves (relative to their own mass), as
the strict chain would prune them, and entries with edits against the whole. With S, a path can
take a breakpoint one pair sees alone near another event as that event's shifted witness (a
different meiosis), saving a crossover; such paths can outweigh the strict path by more than
the pruning threshold for a stretch and then die, and with plain pruning the chain restarted on
exact rm segments (3 of 88 chromosomes with the narrow core, 10% with the assumed wide one).

Phased level: a person's phase switch is her label-switch event. At it her pairs whose pieces
are both called follow it, and a pair whose piece beyond is dropped opens T with the switched
code (`flip_label`); switch ends of her pairs at her label switch pay no separate charge.

Readout (`chrom_weights`, design 9.4): besides the core's mixing within the reach, a SNP on the
lower side of a called end one pair sees alone, at distance d below m, takes the weight
s (m - d) of the far side (s the two people's switch rates summed). The chain lists its called
ends in `diagnostics['soft']['ends']`, with the posterior expected number of truncations
(`trunc_expected`) against the called ends (`called_ends`), the check of T against the census.

Impossible intervals: an interval no state matches as called may still be explained by edits, so
the first failed run probes every interval and drops only those that stay impossible with all the
pairs of any one person unconstrained (no edits of one person's pairs, such as the truncations one
phase switch makes, can explain them); the others are dropped one at a time, when a
run proves them impossible. Without the probe, contradiction-dense chromosomes took hundreds of
reruns (224 on one called_rm chromosome, now one probe and about a tenth of the time).

Start values: `SoftModel`'s defaults are those measured for hap-IBD at the pipeline's 4 cM with
phasing errors at 0.1% of heterozygous sites (`notes/fam_impute/J3_caller_errors.md`, design
section 9): a narrow end core (rho 3000 per Morgan, reach 0.3 cM), truncations T (density 6.6
per Morgan of depth, flat up to m, tail of mean 1.6 cM beyond), gaps at 1 per Morgan of sharing
(nu 45, at most 10 cM), misses above m at 0.4 exp(-0.42 per cM (l - m)), q2 0.04. F keeps the
design's assumption until it is fitted on spouse and unrelated pairs. The minimum length m is a
parameter (the design recommends calling at 2 cM for the chain). The J-0b bench runs its
assumed call models with the design's first values (`ASSUMED` there) and its measured ones
('meas', 'meas2', 'meas2f') with these defaults; F is off in measured models without false
segments (the census found none at 4 cM in the simulation), and 'truem', 'truem2' read exact
segments with the 4 cM and 2 cM models (the ceilings of the arms).

## Masked regions (J-3c)

On real data most of the 4 cM calls fall in a few percent of the genetic length (around
centromeres and gaps of the map). Design `J3_soft_evidence_design.md` section 11 makes those
regions **unobserved**, with the same mask as pedImpute and the kinship pipeline. The mask is an
input: `build_track(..., masked_regions=...)` and `trace_pedigree` / `trace_couple` take a
`RegionMask` (from `read_region_mask`, a BED-like table with bp and cM bounds), a
{chromosome: [(start cM, end cM)]} dict, or a list of spans.

- **Calls.** The pipeline's rule, shared with pedImpute and kinship (D-0164, amending D-0157),
  is `mask_rule='piece'`, the default: a call is clipped at the regions, and a piece a region
  cut off that is shorter than the call threshold is dropped (`mask_min_piece_cm`: 4 cM for
  4 cM calls, 2 cM for 2 cM calls); a call no region cuts is kept whole. The threshold has no
  default number: `trace_pedigree` / `trace_couple` take it from the soft model
  (`ChainOptions.soft.min_cm`, the caller's minimum length) when there is one; the strict
  chain, and `build_track`, need it given, and raise a ValueError naming it otherwise. The
  rule and threshold used are in the diagnostics (`mask_rule`, `mask_min_piece_cm`). The
  other rules stay as options: `'midpoint'` drops a call whose midpoint lies in a region and
  clips the others (D-0157's rule; on real 4 cM calls it lost most parent-offspring pairs),
  and `'clip'` clips only.
- **Regions with no genetic length.** Gaps of the map are kept in the mask in bp only; the
  chain works in cM and cannot see them. `mask_calls(table, mask, rule, min_piece_cm)` applies
  the same rule to a call table in bp before the `SegmentIndex` is built: under `'piece'`
  (default) and `'clip'` a call that spans a region, a zero-cM gap included, is cut there into
  one row per piece; a piece's cM ends at a cut are the region's cM bounds, so at a gap the
  pieces keep the call's whole cM length between them, and under `'piece'` each one shorter
  than the threshold is dropped, as at any other region. The kept pieces of a call abut in
  cM, and the track merges them back (a point with no change of code is no transition).
  Under `'midpoint'` a call whose bp midpoint lies in a region is dropped. The pipeline's file
  (`h2est/data/ibd_mask/hapibd_artifact_mask.bed`, from the 4 cM calls; a 2 cM run needs its own)
  is read by `read_region_mask(path)`.
- **Track.** The remaining calls are clipped: ends inside a region, or on its edge, are not
  breakpoints; codes come from the unmasked genome. A region between two intervals is a `MASKED` transition; a region at a
  chromosome's end shortens the track. A chromosome masked wholly is 'failed'.
- **Chain.** A masked transition is the merged window over the region: the observation inside
  is ignored and up to k events happen with their Haldane probabilities. k is the smallest
  number up to `mask_kmax` (default 3) whose tail, the probability of more than k events, is at
  most `mask_tail` (default 1e-3). Without such a k, or when the window's expansion reaches
  `closure_cap`, the chain restarts on the far side: a **mask restart**, counted apart from
  contradictions (`mask_restarts`, `mask_restart_pos`; log Z is then a sum over pieces, as after
  any restart). These two defaults are internal limits, like `kmax` for merged windows.
- **Soft evidence.** No edit stays open across a region and none opens against its edge: a
  region is a barrier for the edits' geometry, entries with an open edit end at it, and the
  edit-free entries cross it as in the strict chain.
- **Error-rate fitting.** Masked genome has no breakpoints and no sites, so the edits' posterior
  masses, the called ends and the expected truncations come from unmasked genome only;
  `observed_cm` in the diagnostics is that length.
- **Readout.** A SNP in a region takes the weights of the two sites on either side, linear in
  its position across the region (the nearest site in a region at a chromosome's end), and
  `Readout.masked` (`masked_snps`) flags it: nothing was observed there.
