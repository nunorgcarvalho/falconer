# pedImpute: mates and in-laws layer (design checkpoint)

Written 2026-12-16 for the pedImpute mates/in-laws task (falconer `ped_impute`, h2est
`scripts/05_intermediates/pedImpute`). Design only; nothing in `falconer.ped_impute` is changed yet.
Every number below is an aggregate (counts from 1 to 19 are written "<20", as in the mates table's
QC). Sizing script: h2est `scripts/05_intermediates/pedImpute/08_mates_sizing.py` (about 1 min,
0.7 GB); output on scratch, `h2est_scratch/pedImpute_mates/sizing.json`.

Words: a **mate pair** is two people listed in the mates table (UK Biobank: same home cell,
Townsend index, center and day, opposite sex, not related in UKB's KING file, birth years under 13
apart, unique match); **co-parents** are the two parents of one person (sampled or latent) in a
pedigree hypothesis; an **in-law** pair is two people joined by a path with exactly one mate edge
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
latent), else 0. The term added to $\log P(H \mid \text{data})$ is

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

With $p = 0.95$, $\lambda = \log(0.05 + 0.95 \times 172) \approx 5.1$ nats. The term is
non-negative, never touches hypotheses without co-parenthood, and is bounded by the edge's
reliability. $q$ and $\varepsilon$ are fixed parameters with provenance ('learned, UKB, n = 976'),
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

- **Absence is not evidence.** An unlisted pair gets no term: no penalty on hypotheses that make
  two unlisted people co-parents, no "absent mate" factor. The coverage is selected (same-day
  attendance, the uniqueness rule drops 29% of co-parent pairs), so a constant absence factor
  $\log(1 - 0.6)$ would be wrong in a way we cannot correct; leaving it out is conservative.
- **Latent co-parents need nothing new.** An offspring's other parent is already a latent slot
  when no sampled person is placed there; the mate term only adds a reason to place a listed mate
  there. No prior on "number of mates" is introduced.
- **Genetic co-parents as extra edges for the in-law layer.** Two sampled people who are the
  parents of one class in the kept pedigrees are co-parents whether or not they are listed. They
  can feed the in-law layer as edges with `source = 'genetic'` and weight equal to their posterior.
  In UK Biobank: 1,001 genetic co-parent pairs, 595 listed; the 406 others add 431 in-law pairs
  (+0.8%). Cheap, small; labeled so analyses can keep or drop them.
- **Outputs state coverage.** The in-law table documents that it lists in-laws through *listed*
  mates (and optionally genetic co-parents) only; a missing row means "unknown", never "not
  in-laws". Downstream analyses must not use the complement as a control set.

## 5. Outputs

- `mates`: id1, id2, p_mate, source, component1, component2, block (or -1), p_coparent (posterior
  that the pair are co-parents of some class in its block; NaN when the mates are in different
  blocks, where the data say nothing).
- `mate_offspring`: id of the mate pair's members, offspring id, p_both (posterior that the
  offspring is the pair's own, from the blended parent-offspring marginals), source.
- `inlaws`: id1, id2, class (named as in section 3, directional where it applies), via1, via2 (the
  mate pair), leg1, leg2 (blood types, degree class for deg 2/3 with the type breakdown kept as
  columns), p, p_edge, source.
- `networks`: family networks, the components of the closure's genetic links plus mate edges
  (reporting groups only; section 6).

All four are cheap joins of the mates table with the pair table, computed by `outputs.assemble`
when `mates=` is given, and they accept mates outside the pedImpute individuals.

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
listed table is drawn per cohort: true mate pairs kept with probability 0.6 (and a selected variant
that drops people with several same-age candidates), plus 5% false pairs (random unrelated
opposite-sex sampled people, birth years under 13 apart). Checks, at UKB-like and dense sampling:

1. with no `mates` input, every output is bit-identical to today's;
2. in-law classes: precision and recall per class against truth, and calibration of `p`;
3. placement: blocks with a listed mate pair inside, co-parent posterior with and without the term;
4. `mate_offspring.p_both` mean against the simulated co-parent rate.

Small Slurm gate jobs, `--nice=10000`.

## 9. Implementation plan (after the user's answers)

falconer: (F1) `mates` input table and validation; (F2) layer-2 annotation and the related-mates
conflict; (F3) the layer-3 term in rescore and search modes and the dense windows, with tests
(enumeration against search with the term, bit-identity without mates); (F4) the `mates`,
`mate_offspring`, `inlaws` and `networks` outputs; (F5) `ped_impute/sim/check_mates.py` and a gate
run. h2est: the mates input builder for the pilot and real-run scripts (step 4 gains `--mates`),
and the sizing script (done). About one to one and a half days of agent work.

## 10. Decisions for the user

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

Defaults I will take unless told otherwise: the closure for inference and IBD calls stays D-0180;
networks are reporting groups only; mate edges of flagged people are kept; in-law probabilities are
products of marginals; outputs live in `PedImputeResult`.
