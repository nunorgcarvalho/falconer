# pedImpute: mates and in-laws layer (design, as implemented)

Written 2026-12-16 for the pedImpute mates/in-laws task (falconer `ped_impute`, h2est
`scripts/05_intermediates/pedImpute`); updated after the user's decisions of the same day
(section 10) and implemented in `falconer.ped_impute.mates` (module notes there are the reference;
this note keeps the reasoning and the UK Biobank sizing).
Every number below is an aggregate (counts from 1 to 19 are written "<20", as in the mates table's
QC). Sizing script: h2est `scripts/05_intermediates/pedImpute/08_mates_sizing.py` (about 1 min,
0.7 GB); output on scratch, `h2est_scratch/pedImpute_mates/sizing.json`.

Words: a **mate pair** is two people listed in the mates table (UK Biobank: same home cell,
Townsend index, center and day, opposite sex, not related in UKB's KING file, birth years under 13
apart, unique match); **co-parents** are the two parents of one person (sampled or latent) in a
pedigree hypothesis; an **in-law** pair is two people joined by a path with one or two mate edges
and no blood relationship through the third degree.

## 0. Summary

The measurements change the picture the task started from. In UK Biobank the mates and the
genetic families almost never meet *inside* one family except as genetic co-parents, whose status
genetics already settles. So the mates layer is mostly a **reporting layer** (in-laws and
co-parent edges) on top of an unchanged inference, plus a small, cheap **co-parent term** in layer 3
that matters for the rare placement questions where it should (grandparent couples) and for denser
cohorts.

| | count |
|---|---|
| mate pairs (rule_gap13, both EUR, both phased) | 61,735 (a matching: nobody has two) |
| ... neither mate in the D-0180 closure | 29,674 |
| ... one mate in the closure | 25,187 |
| ... both in the closure, different genetic components | 6,264 |
| ... both in the closure, **one** genetic component | 610 |
| ... of which share a genotyped offspring (genetic co-parents) | 595 |
| ... in one component without a shared offspring | <20 |

So the mate term can change a pedigree in fewer than 20 mate pairs of the real cohort. The in-law
layer, in contrast, yields about 52,000 pairs (section 5), against about 104,000 deg 1-3 blood
pairs in SibReg's EUR table.

## 1. How a soft mate edge enters layers 1-3

**Input.** A new input table `mates` (`id1`, `id2` canonical, `p_mate` in (0, 1], `source`
'listed' by default), validated in `PedInput` like the other tables. The schema already has an
unused `known_links` table (child, parent, role, p); mates are a different statement (no child
named), so they get their own table. Mates outside the pedImpute individuals are allowed: they are
used only by the in-law layer (section 5).

**Layer 1 (pairs): no change.** Mates are unrelated by construction and no pair likelihood or pair
prior changes. Layer 1 stays the genetics-and-ages posterior it is.

**Layer 2 (skeleton, components, blocks): annotation only.** Each mate pair is mapped to its two
components and blocks. Mate edges are never fixed as links and do not change components or blocks:
a hypothesis can make two people co-parents only through identifications that relate both to a
common descendant, and those identifications are uncertain pairs of one block (or fixed links of
one skeleton unit), so both mates are already in one block whenever the term can vary. A listed
pair that genetics calls related at degree 3 or closer (impossible under the UKB rule, possible for
other inputs) is recorded as a conflict 'related_mates' and left out of the term (no consanguinity
in v1).

**Layer 3 (pedigrees): one term per mate pair inside a block.** For a hypothesis $H$ let
$\kappa_{ab}(H) = 1$ when $a$ and $b$ are the mother and father of some class of $H$ (sampled or
latent), else 0. The listed link is an observation, and the term added to
$\log P(H \mid \text{data})$ is its log likelihood ratio between the trees in which the two are
co-parents and the coincidence alternative (they are mates and, by another route, relatives of the
same family), mixed with a chance listing that no tree explains:

$$\lambda_{ab}\,\kappa_{ab}(H), \qquad
  \lambda_{ab} = \log\Big(1 - p_{ab} + p_{ab}\,\frac{q}{(1 - q)\,\varepsilon}\Big),$$

with $p_{ab}$ the pair's `p_mate`, $q$ the probability that a real mate of a parent is the
other parent of a given offspring, and $\varepsilon$ the probability that a mate who is *not* the
other parent is nonetheless a close blood relative of that offspring (a coincidental double
relationship). Reading: if the edge is real, being co-parents explains a mate who is a blood
relative of the family's descendants about $q/((1-q)\varepsilon)$ times better than any other
placement; if the edge is a chance co-attendance (probability $1 - p$), it says nothing. Both
parameters are measured in UK Biobank on genotyped offspring of a parent with a listed mate:

| | |
|---|---|
| cases (genotyped offspring, parent with a listed mate) | 976 |
| listed mate is the offspring's other parent | 617, so $q = 0.632$ |
| listed mate is not the parent but a deg-2 KING relative | <20 of 359, so $\varepsilon \approx 0.008$ (default 0.01) |

With $p = 0.95$, $\lambda = \log(0.05 + 0.95 \times 172) \approx 5.1$ nats, the log likelihood
ratio of the observed link; it is never applied to hypotheses without co-parenthood, and it is
bounded by the edge's reliability. $q$ and $\varepsilon$ are fixed parameters with provenance ('learned, UKB, n = 976'),
reported in `params`, never refitted inside a run.

Where it bites: a mate pair $X, Y$ both second-degree to a sampled $C$ is either the grandparent
couple through one parent of $C$ (co-parents of a latent parent) or two relatives on different
sides. The pairwise score gives these about even odds, and phased side and overlap terms help only
with segments; $\lambda \approx 5$ moves the posterior to about 0.99, as $q/(q + (1-q)\varepsilon)$
says it should. Where it does not: co-parents of a sampled offspring are settled by the two
parent-offspring pairs (hundreds of nats either way), so the term changes nothing, which is
correct.

Mechanics in the code:

- mode 'rescore' (the default): the term joins the multi-way terms of `multiway.rescore_block`
  (`terms['mates']`), one O(classes) check of $\kappa$ per kept hypothesis; the residual's
  largest-factor rule covers it unchanged.
- mode 'search': a unit per mate pair in `_State`, and the bound credits $\max(0, \lambda)$ for each
  mate pair in an active group that is not yet co-parent (exact, since the term is 0 or $\lambda$).
- dense driver: a window carries the term when it holds both mates (windows of 8; the rare blocks
  in question are small).
- assemble: a `mates` output table (section 5) with each listed pair's posterior of being
  co-parents in its block.

## 2. The two mate probabilities

- **0.95 (`p_mate`)**: the probability that the two people are current mates (5% are chance
  co-attenders, from the shifted-day placebo). It is the reliability of the edge. It enters the
  in-law probabilities directly (section 5) and $\lambda$ through its mixture with "the edge says
  nothing". Per pair (a constant now; `n_chance_candidates` is the input for a pair-specific value
  later), so a per-pair column replaces the constant without code changes.
- **About 0.61 (per mate pair; 0.632 per offspring)**: the probability that a mate is the other
  parent of a given offspring of one of them (second partnerships, offspring living away). It is
  $q$ in $\lambda$, not an edge weight: using it as the probability of the in-law edge would
  understate every in-law, and using 0.95 as the co-parent probability would overstate step
  families. In UK Biobank the co-parent question for a sampled offspring is answered by genetics
  (both mates are genotyped), so $q$ matters only for latent co-parents. The new `mate_offspring`
  output (section 5) reports, per listed mate pair and sampled offspring of either, the posterior
  that the offspring is the pair's; its mean over the cohort should come back near 0.61-0.63, a
  built-in check.

## 3. In-law classes: what genotypes plus mate edges can tell apart

An in-law pair $(i, j)$ is a path $i \overset{R_1}{\sim} a \overset{\text{mate}}{-} b
\overset{R_2}{\sim} j$ with one mate edge, $R_1, R_2$ blood relationships (or the person itself),
and no blood relationship between $i$ and $j$ through degree 3. Classes, with UK Biobank counts
from listed mates and SibReg's typed EUR pairs (flagged pairs dropped):

| class ($R_1$ ; $R_2$) | pairs | told apart by |
|---|---|---|
| sibling-in-law (self ; full sib) | 11,320 | FS vs PO is near certain from IBD2 |
| parent-in-law / child-in-law (self ; parent) | 1,002 | direction from ages (13+ y) and trios |
| step-parent / step-child (self ; offspring of the mate only) | 356 | genetics: the other mate is not a parent |
| co-parents-in-law (parent ; parent) | 44 | both PO legs |
| sibling of a sibling-in-law (FS ; FS) | 598 | both FS legs |
| sibling's parent-in-law (FS ; parent) | 73 | legs as above |
| step-siblings (offspring of one ; offspring of the other) | <20 | genetics on all four PO pairs |
| second-degree in-law (self ; deg 2) | 5,446 | degree yes; type (grandparent, aunt/uncle, half-sib) only as well as layer 3 types deg 2, ages helping most |
| third-degree in-law (self ; deg 3) | 33,292 | degree only, in practice |

Total 52,125 distinct pairs. What cannot be told apart: married from cohabiting, current from
earlier partnerships (only partners living together in 2006-2010 are listed), and anything through
a mate who is not listed. The direction of a sibling-in-law path (my mate's sibling vs my sibling's
mate) is the same class. Two-mate-edge paths (my mate's sibling's mate) are not reported in v1.

**Probability of an in-law pair.** $P = p_{ab}\,P(R_1)\,P(R_2)\,P(\text{no blood relationship of
} i, j)$, with $P(R)$ the reported (blended) pair marginal of each leg from pedImpute's `pairs`
table, and the self leg 1. The legs usually sit in different components, so the product is exact
there; within one component it is a product of marginals (an approximation, stated in the docs).

## 4. Mates the rule misses (recall about 0.6)

- **A calibrated absence term (user, 2026-12-16).** Two sampled people who are co-parents under
  $H$, both *listable* (in UK Biobank: home coordinates and a baseline assessment visit, from the
  master table, `individuals.mate_listable`), and not listed, are an observation too: its
  likelihood ratio is $P(\bar E \mid \kappa = 1)/P(\bar E \mid \kappa = 0) = 1 - r$, with $r$ the
  rule's recall (default 0.60, `MateParams.recall`), so $H$ gets $\log 0.4 \approx -0.92$ per such
  pair. It never applies to a latent parent, to a non-participant, or to anyone not listable.
  The coverage is selected (same-day attendance, the uniqueness rule), so the constant is a first
  version: a match-pattern likelihood ratio replaces it in a follow-up task. Sensitivity at
  $r$ = 0.4, 0.5 and 0.6 is part of the validation (`ped_impute/sim/check_mates.py`).
- **Match-pattern likelihood ratio (option, `MateParams(absence_model='pattern')`; the user's
  idea, 2026-12-16).** Instead of one factor for every unlisted pair, the pair's *match pattern*
  under the listing rule enters through
  $\mathrm{LR}(x) = P(x \mid \text{co-parents}) / P(x \mid \text{not co-parents, both related to a
  common person})$. The denominator is the real alternative a pedigree weighs (two relatives of
  one person by different routes), not random pairs: families cluster geographically, so random
  pairs would overstate the evidence. Patterns (`pair_pattern`, from `individuals.mate_home`,
  `mate_area`, `mate_center`, `mate_date`): listed; same_day (same home, area, center and day, not
  listed: an ambiguous match); same_home (another day); same_cell (home key only); apart.
  UK Biobank estimates (h2est `10_mate_patterns.py`; EUR; 0.5 added to every count; 95% bootstrap
  intervals over families):

  | pattern | co-parents (of 995) | alternative (of 10,082) | log LR | 95% interval | binary term |
  |---|---|---|---|---|---|
  | listed | 595 | under 20 | 6.10 | 5.67 to 6.81 | log Λ = 5.09 (kept) |
  | same_day | 290 | under 20 | 6.48 | 5.80 to 7.67 | -0.92 |
  | same_home | 74 | under 20 | 4.37 | 3.85 to 5.21 | -0.92 |
  | same_cell | under 20 | 72 | -0.72 | -2.65 to 0.06 | -0.92 |
  | apart | 33 | 9,984 | -3.38 | -3.77 to -3.10 | -0.92 |

  The alternative's subsets give the same 'apart' ratio (-3.35 to -3.40); the pairs confirmed on
  different sides of the common person (567) give smaller positive ratios (same_day 4.19,
  same_home 2.50), the sensitivity variant `pattern_sides` in the simulation check. Listed pairs
  keep $\log \Lambda$ (`pattern_listed=True` uses the data ratio, which is larger). A birth-year
  gap of 13 years or more occurs in no co-parent pair and in about 30% of the alternative; it is
  left out of the patterns, since it belongs to the age model.
- **Latent co-parents need nothing new.** An offspring's other parent is already a latent slot
  when no sampled person is placed there; the mate term only adds a reason to place a listed mate
  there. No prior on "number of mates" is introduced.
- **Genetic co-parents as extra edges for the in-law layer (on).** Two sampled people who are the
  parents of one class in the kept pedigrees are co-parents whether or not they are listed. They
  feed the in-law layer as edges with `source = 'genetic'` and weight equal to their posterior.
  In UK Biobank: 1,001 genetic co-parent pairs, 595 listed; the 406 others add 431 in-law pairs
  (+0.8%). Cheap, small; labeled so analyses can keep or drop them.
- **Outputs state coverage.** The in-law table documents that it lists in-laws through *listed*
  mates and genetic co-parents only; a missing row means "unknown", never "not
  in-laws". Downstream analyses must not use the complement as a control set.

## 5. Outputs (as implemented; `PedImputeResult` fields)

- `mate_pairs`: id1, id2, source ('listed', or 'genetic' for unlisted co-parents of the kept
  pedigrees with probability at least 0.01), p_edge, component1, component2, block, p_coparent
  (`mates.coparent_posteriors`: the posterior over the block's kept pedigrees, and where the
  dense driver windowed the block, the windows' co-parent marginal; 0 for one component but
  different blocks; NaN otherwise), status ('ok', 'outside' when a mate is not in the cohort, 'related' when layer 1
  calls the two relatives, left out of the term).
- `mate_offspring`: the pair, its source, the offspring, p_both (the pair's own), p_one (one of
  them only), method ('pedigrees' when all three are in one block, else 'marginals').
- `inlaws`: one row per path: id1 (where the path starts), id2, class, path (steps: 'mate' or a
  type code), via (the people along it), n_mate_edges (1 or 2), max_leg_degree, source, p_edges,
  p_legs, p_unrelated, p. Paths (user decision (c)): one mate edge with a blood leg of degree 1-3
  on one side; one mate edge with first-degree legs on both sides; two mate edges joined by one
  person or by a blood leg of degree 1-3. Named classes: parent_in_law, child_in_law,
  sibling_in_law, step_parent, step_child, step_sibling, co_parent_in_law,
  sibling_of_sibling_in_law, co_partner, co_sibling_in_law; else deg2_in_law, deg3_in_law,
  affinal_1edge, affinal_2edge. Filter on class, path or n_mate_edges.
- `networks`: iid, network, n_people, n_mate_edges: layer-2 components joined by mate edges,
  mates outside the cohort included (reporting only).
- `window_coparents` (made by `outputs.assemble` whenever layer 3 windowed a block, mates table
  or not): id1, id2, block, p, p_latent, n_windows, p_min, p_max. The windows' pedigrees are not
  listed (the windowed part of a block keeps its skeleton pedigree, first-degree links only), so
  co-parents joined only through a latent offspring would read 0 in `pedigrees`; each window
  returns the co-parent marginals of its people, the driver takes per pair the window whose seed
  set is closest to the pair and keeps the spread over the windows that hold both, and the table
  lists the pairs no exactly searched piece holds. `coparent_posteriors` takes, for those pairs,
  the larger of the pedigree tables' value (1 for a skeleton link) and the window marginal.

They are built by `outputs.assemble(..., mates=MateEvidence)` from the result's pedigrees and pair
marginals; `diagnostics['mates']` holds the counts and `params['mates']` the parameters.

## 6. The closure (D-0180) with mate links

The closure for inference and for the 2 cM and 4 cM calls stays the D-0180 genetic closure
(145,019 people, largest component 26, links of field-22021 people and hubs dropped): mate edges
do not need IBD calls and, as argued in section 1, do not couple blocks. Family networks with
mate links added, as reporting groups:

| | components | median | 90% | 99% | largest | 100 or more |
|---|---|---|---|---|---|---|
| genetic (D-0180) | 59,215 | 2 | 3 | 11 | 26 | 0 |
| + mate links among closure people | 52,954 | 2 | 4 | 18 | 43 | 0 |
| + mates outside the closure attached (25,187 people) | 52,954 | 3 | 5 | 21 | 48 | 0 |

No chain forms (6,134 networks hold two or more mate links). D-0180's drop concerns spurious KING
links, not partnerships, so mate edges of flagged people are kept: 45 mate pairs touch a flagged
person or hub, and fewer than 20 flagged people enter a network only as a mate.

## 7. Cost per layer (UK Biobank, real run)

| step | added cost |
|---|---|
| layer 1 | none |
| layer 2 | mapping 61,735 pairs to components and blocks: seconds |
| layer 3 | the term on the blocks holding both mates (about 610 pairs, almost all already settled): one O(classes) check per kept hypothesis, well under a CPU-minute against about 25 CPU-h |
| outputs | joins giving about 52,000 in-law rows plus 61,735 mate rows: under a minute, under 1 GB |
| networks | union-find over 193,000 genetic and 32,000 mate links: about a second |

The sizing prototype (all of section 0, 3, 4 and 6) runs in about a minute at 0.7 GB.

## 8. Validation (development only; the real run stays held)

On a pinned popstatgensim snapshot, cohorts with the UK 1970 partner and offspring presets and
realistic couple ages (as `check_pedigrees.py`), with the simulator's mate edges as truth. A
listed table is drawn per cohort: true mate pairs kept with probability 0.6, plus false pairs to
precision 0.98 (random unrelated opposite-sex sampled people, birth years under 13 apart). Checks:

1. with no `mates` input, every output is bit-identical to today's;
2. in-law classes: precision and recall per class against truth, and calibration of `p`;
3. placement: blocks with a listed mate pair inside, co-parent posterior with and without the term;
4. `mate_offspring.p_both` mean against the simulated co-parent rate.

Small Slurm gate jobs, `--nice=10000`.

**Results (2026-12-16; pinned psgs 2c41173, `check_mates.py` defaults, seed 1).** Setup:
- Cohort: 10.9k people in 157 blocks, with 2,338 true current-mate pairs.
- Listed table: 1,455 pairs (29 of them false), so recall is 0.61 and precision 0.98.

Findings:
- **Placement.** It is identical across the variants none, link, r0.6, r0.5 and r0.4, so the
  recall sensitivity is nil here.
  - 38 of the 157 blocks keep several pedigrees (second weight up to 0.45). Yet no block's
    weights move under any variant: the largest change is 1e-15.
  - Every kept pedigree of a block agrees on which sampled people are co-parents. The term is
    therefore constant within each block and cancels when the weights are normalized.
  - The genetics decide placement on their own:
    - listed sampled-offspring co-parents: 645 of 645 placed;
    - unlisted sampled-offspring co-parents: 748 of 749 placed;
    - listed non-co-parents (true or false listings): 0 of 598 placed as co-parents.
  - The only misses are co-parents of an unsampled offspring (4 of 11 listed and 4 of 12
    unlisted are right). Their p is exactly 0 or 1: no kept pedigree offers the alternative,
    so the term cannot recover them.
  - The term's arithmetic (an exact shift of λ, or of log(1 − r)) is checked in the tests.
- **In-law rows** at p ≥ 0.5, across all classes: precision 0.96 and recall 0.95 against the
  paths the layer can see. They cover 0.62 of all true in-law paths; the rest go through
  unlisted mates.
  - Per class, precision runs from 0.88 (step_sibling) to 0.98 (deg2_in_law).
  - Recall is at least 0.98 everywhere except affinal_2edge (0.94) and deg3_in_law (0.88).
  - Calibration: observed rates sit above p in the bins 0.3 to 0.9 (conservative).
- **mate_offspring:** mean `p_both` over listed pairs is 0.746, equal to the true rate (0.746).

UK Biobank pilot set (30,198 people; layers 1 to 3 with the term):
- 7,457 listed pairs touch the set; 441 have both mates inside, and 150 of those fall within
  one block.
- Of those 150, 147 reach `p_coparent` ≥ 0.5 (mean 0.98). There are 110 genetic edges.
- The in-law table has 20,900 rows (18,205 with one mate edge). The largest network has 84
  people.
- mate_offspring has 212 listed rows, with mean `p_both` 0.72.

**Binary against match-pattern absence term (2026-12-16).**
- Simulation (`check_mates.py run --variants none,r0.6,pattern,pattern_sides`, the cohort
  above, simulated keys): placement is identical under all four. The 38 blocks with several
  kept pedigrees do not move (largest change 8e-16), because every kept pedigree agrees on which
  sampled people are co-parents. By pattern, sampled-offspring co-parents are placed right in
  645 of 645 listed, 298 of 298 same_day, 75 of 75 same_home, 4 of 4 same_cell and 371 of 372
  apart pairs. The 23 co-parents of a latent child are unchanged (the alternative pedigree is
  never kept, a search question rather than a term question).
- UK Biobank pilot (h2est `11_mates_pattern_pilot.py`, 30,198 people, layer 3 and the outputs
  once per model): no sampled co-parent pair's posterior moves by more than 0.1 (147 listed,
  79 same_day, 25 same_home, fewer than 20 same_cell or apart; all near 1 under both); no block's
  top pedigree changes; 26 of 10,000 blocks move by more than 1e-9 and fewer than 20 by more
  than 0.1 (largest 0.50); 110 genetic edges under both; in-law rows 20,896 and 20,899.

**Co-parents of a latent offspring through the windows (2026-12-16).** The misses above were not
a search failure: 14 of the 23 latent-child pairs lie outside every exactly searched piece, and
10 of those are held by windows whose kept pedigrees place them, but the dense driver kept only
the windows' pair marginals, so the outputs read 0. With `window_coparents` (`check_mates.py`, same cohort; before = the
previous head, after = with the window table):
- Co-parents of a latent offspring, placed at p >= 0.5: before 5 of 11 listed and 4 of 12
  unlisted under every variant; after, with no mate term 7 of 11 and 11 of 12, with the binary
  term (r0.6, default) and with the pattern term 8 of 11 and 11 of 12. Of the 23, 9 lie in an
  exactly searched piece, 10 in a window holding both (window p 1.0), and 4 in no window.
- Nothing else moves: sampled-offspring co-parents, listed non-co-parents, block weights (largest
  change 8e-16), `mate_offspring` (0.746) are as before; genetic edges 752 to 759; in-law recall
  against the visible paths 0.948 to 0.951 at the same precision (0.959). The windows list 365
  co-parent pairs (17 through a latent offspring), all at p > 0.5; the 151 pairs held by several
  windows agree to 1e-16.
- Binary against pattern on the latent-offspring co-parents: both move the same pair from 0 to 1
  against no term; between them one pair differs by 0.034 (window table: one row, 0.034). Block
  weights do not move under either.
- The 4 pairs no window holds would need an extra window per pair with a shared likely
  descendant (option B): 465 such pairs in the 85 pieces over budget, about 60 CPU-s, 20% of
  layer 3's search time (301 CPU-s); those windows place all 4. Not built (over the 10% bar).
- With the block-cut decomposition (Phase 2, default on), a block cut at a vertex returns glued
  full-block pedigrees, so its co-parents come from the pedigree tables; the window table covers
  only what is still windowed. On the same cohort (`check_phase2.py`, mates r0.6) the
  latent-offspring co-parents reach mean p 0.83 (exact path, 19 of 23) and 0.87 (defaults, 20 of
  23), against 0.39 and 0.61 without the window table. A couple split across pieces by a cut
  vertex still gets no credit for a listed mate link (the link term applies within pieces).

## 9. Implementation

falconer: `ped_impute/mates.py`; input table `mates` and column `individuals.mate_listable`
(`schema`); the term through `multiway.rescore_block` / `layer3_block` / `infer_pedigrees(mates=)`
and the dense driver; `outputs.assemble(mates=)`; tests `tests/api/test_ped_impute_mates.py`;
validation `ped_impute/sim/check_mates.py`. h2est: `pi_common.mates_for` (mate pairs, both EUR,
rule_gap13, with at least one member in the set; listable from ukb_master's home_east,
home_north and assess_date) and `04_pilot_pedimpute.py --mates`.

## 10. Decisions (asked at the checkpoint; the user's answers, 2026-12-16)

1. **Role of mates in inference.** (a) the layer-3 co-parent term plus the reporting layer;
   (b) reporting layer only, inference untouched. *Recommend (a)*: same cost, correct for
   grandparent couples, and it matters more in denser cohorts, though in UK Biobank it changes
   fewer than 20 families.
2. **Strength of the term.** (a) $\lambda$ from $q = 0.63$ and $\varepsilon = 0.01$ measured in UK
   Biobank, per pair through `p_mate` (about 5 nats at 0.95); (b) a fixed weight like the
   documented links of D-0047 (0.99). *Recommend (a)*.
3. **Unlisted mates.** (a) no absence term; (b) a weak constant absence factor. *Recommend (a)*.
4. **Genetic co-parents as extra in-law edges.** (a) on, labeled `source = 'genetic'` (+431 pairs);
   (b) off. *Recommend (a)*.
5. **In-law classes reported.** (a) one mate edge; the other leg up to degree 3 (named classes for
   first-degree legs, degree classes for deg 2/3 with the type breakdown as columns) and the
   two-sided first-degree combinations; (b) first-degree legs only (about 13,400 pairs instead of
   52,000); (c) also two-mate-edge paths. *Recommend (a)*.

**Answers:** 1 (a); 2 (a); 3 changed to a calibrated absence term (section 4); 4 (a); 5 changed
to (c), every path labeled. The defaults below stand.

Defaults: the closure for inference and IBD calls stays D-0180;
networks are reporting groups only; mate edges of flagged people are kept; in-law probabilities are
products of marginals; outputs live in `PedImputeResult`.
