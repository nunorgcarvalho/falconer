r"""Layer 3 of pedImpute: pedigrees per block, by best-first search (design sections 2.4, 2.5
and 3.3).

A block of layer 2 (`skeleton.Layer2.blocks`) is a set of people whose remaining uncertain
pairs can affect each other.  Starting from the block's skeleton (`Layer2.block_partition`),
the search decides the uncertain pairs one at a time, most certain first, and each complete
decision is a pedigree hypothesis $H$ (a `slots.Partition`).

The score.  For a hypothesis $H$ of a block,

$$\log P(H \mid \text{data}) = \text{const} + \sum_{(i,j)} \tfrac1T\,\ell_{ij}(R_H(i,j))
  + \sum_{g \in G(H)} \pi_g + \log \sum_{\text{images}} \rho(b_{\text{obs}} \mid H),$$

over every pair of people of the block:

* *evidence*.  For a listed pair implied to be of type $R$ (explicit through degree 3, or a
  degree class) the term is the layer-1 log likelihood $\log L_R(t_{ij})$ (`PairResult.loglik`)
  relative to the pair's *distant* term: when $H$ implies no relationship (or one beyond
  `d_max`) the pair can still be a distant relative, and its term is the layer-1 mixture
  $\log \sum_{R \in \mathcal D} \pi_R L_R / \sum_{R \in \mathcal D} \pi_R$ over the distant
  classes $\mathcal D$ ('deg4' ... 'deg{d_max}' and 'UN') with their layer-1 prior weights.
  A pair with no row implied to be of type $R$ takes the absent-pair term
  $\log(1 - p_{\text{included}}(R))$ (`PairResult.absent_logp`).  Complex relationships
  ('CX', two lines of descent) are outside the type space of version 1 (no consanguinity):
  a hypothesis that creates one is rejected (one already in the skeleton is scored as
  distant).  $T$ is the temperature of section 2.5 (default 1).
* *structure*.  $G(H)$ are the generators: the uncertain pairs whose type the search had to
  assert, in the fixed search order (a pair whose type the earlier generators already imply
  counts nothing).  A generator of type $R$ for a listed pair contributes the layer-1 prior
  odds of $R$ against the distant classes without the age factor,
  $\pi_g = \log r_{d(R)} + \log e_R + \log N_R - \log \sum_{\mathcal D}(\ldots) - \log V_R$,
  split evenly over the $V_R$ variants (sides and lines) that the two people's sexes allow.
* *ages*.  The joint Gaussian birth-year model on $H$ (`ages.joint_log_density`), summed over
  the distinct mirror images of the unoriented couples (one image is kept per hypothesis; with
  no ages the sum is the multiplicity).  The density is summed over all $2^k$ flips of the k
  mirror groups and divided by $2^k / m$ for m distinct images (`_log_stabilizer`; flips
  coincide in symmetric structures such as double first cousins).

For a block of two people with one uncertain pair this is exactly the layer-1 posterior (up to
layer 1's renormalization of the parent-offspring gap at the minimum parental age).  With more
people the generators' priors and the joint ages replace the pairwise ones, and every pair of
the block is scored under the hypothesis, including those nobody asserted anything about.
Because the generators follow the search order, the score is a function of the hypothesis
(two orders of decisions never reach one hypothesis): `enumerate_block` checks the search
against an independent enumeration.

The search (section 3.3).  A state is a partition after the first $s$ uncertain pairs (in the
order) are decided.  Expanding it decides pair $s$:

* if the state already implies a relationship for the pair, it either keeps it (*implied*,
  no generator; the final type must be this one) or a generator refines it to another
  candidate type (first cousins become half siblings when their parents merge);
* otherwise, *distant* (no identification: the pair's final type must not be one of its
  candidates), or a candidate type $R$ in each of its variants (`Partition.generators`).
  The candidates are the explicit types holding $1 - \varepsilon_{\text{cand}}$ of the pair's
  layer-1 mass, closed over degrees (every type of a candidate's degree with mass above
  `CAND_FLOOR`): a type outside them can only arrive by implication after a distant choice,
  which the bound cannot foresee, and the likely alternatives are within a degree.  A variant is
  rejected when it breaks sex, cycle or age rules, does not produce type $R$, changes a
  decided pair, or creates a complex relationship.

Children are deduplicated by `Partition.canonical_key` per depth.  Expansion is lazy: a
candidate type enters the queue with an estimated bound and its children (every variant on
every relevant mirror image) are built only when it comes out.  States are expanded best
first by an optimistic bound (*The bound* below).  The search stops when the best bound left
falls below the best complete score less `delta` (default $\log 1000$); at most `beam` states
are expanded per depth (default 2000) and at most `max_expand` in all.  Complete states within
`delta` of the best are kept and normalized.  Each discarded state's mass is estimated from
its undecided uncertain pairs, with sums in place of maxima, capped at the state's bound, and
the block's **residual** is the estimated discarded mass over the total, an estimate, not a
guarantee (`check_search.py` measures it against exhaustive search).  The sums run over every
combination of candidate types, most of which no pedigree realizes (merges conflict) or which
several states share, so uncapped they can exceed the best complete score by many nats although
no completion of the state passes its bound; the cap counts a discarded state as about one
completion at its bound.  A block that hits a limit is flagged approximate.

The bound.  A state's bound is its score plus the most its completions can still gain:

* every undecided uncertain pair: the larger of the best layer-1 log odds of a candidate
  against distant (its own generator) and the best evidence of a candidate (the type arriving
  by implication from another pair's generator, with no prior of its own), $\max(0, \cdot)$,
  and the evidence of a type outside the candidates that only an implication can give it;
  from an implied type, only the candidates it can still be refined to;
* the listed pairs that are not undecided, for evidence that arrives by *implication*
  (`_Search.implied`): one merge can fix many such pairs at once (a relative of a sibship
  becomes related to all of it), and their evidence can rise by far more than any one
  uncertain pair's (tens to hundreds of nats on blocks of 7 to 16 people);
* with `evidence`, the set-level terms' credit (below).

The implication credit rests on two facts about merging classes.  (1) A pair's type only moves
to a closer one: a merge keeps every route between two people and may add some, so the
kinship of a pair never falls, and its type-space code can only become one of larger kinship
(an explicit type), of smaller degree (a degree class), or any (unrelated, or beyond
`d_max`); `_Model.reachable`.  The same rule says which candidates an implied pair can still
be refined to (`_Model.reach_cands`): a pair whose implied type no candidate exceeds is no
longer *live*, and no generator of its own can merge anything (`_Model.live`).  (2) A decision
relates only people of the families (connected sets of related people) it joins: so a pair
can change only when its two people lie in one *active group*, the families joined by the
live undecided uncertain pairs, holding at least one of them.  Each listed pair of an active
group is credited with its best evidence (`delta` plus the per-pair phase terms) over the
codes reachable from its current one, above what it has; a pair decided distant only over
codes outside its candidates; a pair decided as a type keeps it.  Every pair is credited
with its own maximum, so the credit is an upper bound, and it vanishes as the groups are
decided.  `check_search.py` and `check_multiway.py` check on simulated cohorts that no
enumerable block loses its best pedigree.  Left out of the bound: the joint ages (a closer
pedigree can raise or lower them) and the absent-pair terms of unlisted pairs
($\log(1 - p_{\text{included}})$, which only falls as a pair becomes closer).  `implied_gain`
only widens the mass estimate of a pair decided distant (the bound always has it).

Multi-way evidence.  With `evidence` (the block's `multiway.BlockEvidence`) the terms of
`multiway` join the score, so a pedigree that only the segments favor is found rather than
lost to a pairwise window (`multiway.infer_pedigrees` mode 'search'; module notes there).
The terms are computed by multiway; this module only decides when to call them.

* The per-pair phase terms (`hapseq`, and `hap` when on) depend on one pair's type alone, so
  they join that pair's evidence: $\ell_{ij}(R) + x_{ij}(R)$ in the score, and in each
  uncertain pair's candidate gains (`est`, `maxterm`, `massterm`) for the bound.
* The set-level terms are sums over *units*: the side term per focal person, the overlap term
  per focal person, the sibship term per skeleton sibship and relative outside it.  A state
  keeps each unit's value and the side of every related pair of people that share segments
  long enough to read (`_State.sb`); a child recomputes the units whose pairs changed type or
  side (all sides are read again when the child comes from a mirror image).  A complete
  state's score is therefore the hypothesis's pairwise score plus its terms, as
  `multiway.rescore_block` gives them.
* The bound of a partial state adds a credit for what the set terms of its completions can
  still gain.  Only the units of people in the families (connected sets of related people)
  that an undecided uncertain pair touches can still change: a decision relates only
  descendants of the classes it merges, which lie in its two people's families, so every pair
  it changes, directly or by implication, lies there.  For those units: a sibship unit up to
  its best type (`BlockEvidence.sibship_max`), every overlap penalty lifted, and a focal
  person's side term up to the larger of two values: all its candidates free, except those
  already related through both parents (which stay so), and 0, all of them out (related
  through both parents).  A free relative's best side does at least as well as a fixed side
  (a maximum over more groupings), but the term can be well below 0 (relatives whose
  sharing with the focal person conflicts on one haplotype), and it rises when they drop
  out.  The two values cover keeping or dropping all of them, not every subset dropped, so
  the side credit is not a strict bound.  The credit enters
  the bound only; the mass of a discarded state (the residual) is estimated at its current
  terms, since the credit is far too pessimistic for a total.  `search_delta` gives the search a
  margin: it stops at the wider window and keeps the pedigrees within `delta`
  (`multiway.infer_pedigrees` uses log 1e6, the window the rescoring's pairwise search
  needed).
* The side term's candidate relatives must be the same for every state, so they are fixed
  before the search from the search space (`BlockEvidence.prepare_search`): sided in the
  skeleton, or an uncertain pair with a candidate type sided from the focal person.  The
  rescoring takes them from the kept hypotheses instead (`BlockEvidence.prepare`), so the two
  can differ slightly; `rescore_block(prepare=False)` re-scores with the search's.

`tests/api/test_ped_impute_multiway_search.py` checks the search with the terms against every
pedigree enumerated and re-scored with the same candidates; `check_multiway.py` does the same
on the enumerable blocks of simulated cohorts.

**The reported pair marginals are blended with layer 1** (user decision 2026-12-07; checkpoint 2):
$(1 - \varepsilon) P_3 + \varepsilon P_1$ with $P_3$ the pedigree marginal, $P_1$ the
layer-1 posterior and $\varepsilon$ = `DEFAULT_PAIRWISE_WEIGHT` = 0.5 (`blend_posterior`,
`Layer3.blended_post`), which guards against layer 3's overconfidence (windows of the dense
driver most of all).  `Layer3.pairs_table` reports the blended value as `p` and keeps the
pure layer-3 marginal as `p_layer3`; `Layer3.post` stays pure layer 3.  The pairwise moment
table `kinship_expected` (`outputs`) gets the same blend, $\varepsilon$ and all; the moment tables
of latent couples are pedigree averages only.

Public names: Layer3, BlockResult, Hypothesis, ScoreParts, infer_pedigrees, search_block,
enumerate_block, blend_posterior, DEFAULT_DELTA, DEFAULT_BEAM, DEFAULT_EPS_CAND,
DEFAULT_PAIRWISE_WEIGHT.
"""
import ctypes
import heapq
import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import special

from . import ages as A
from . import priors as Pr
from . import schema as S
from . import skeleton as Sk
from . import slots as Sl
from . import types as T

__all__ = ['Layer3', 'BlockResult', 'Hypothesis', 'infer_pedigrees',
           'search_block', 'blend_posterior', 'DEFAULT_DELTA', 'DEFAULT_BEAM',
           'DEFAULT_EPS_CAND', 'DEFAULT_MAX_EXPAND', 'DEFAULT_MAX_WORK',
           'DEFAULT_PAIRWISE_WEIGHT', 'DEFAULT_PAIRWISE_WEIGHT_BLOCK',
           'DEFAULT_PAIRWISE_WEIGHT_WINDOW', 'CAND_FLOOR', 'CAND_FLOOR_FAST']

DEFAULT_DELTA = math.log(1000.0)
DEFAULT_BEAM = 2000
DEFAULT_EPS_CAND = 1e-3
DEFAULT_MAX_EXPAND = 5000
DEFAULT_MAX_WORK = 50000
#: Weight of layer 1 in the reported pair marginals (module notes, `blend_posterior`).
DEFAULT_PAIRWISE_WEIGHT = 0.5
#: Source-stratified calibration defaults (PED-A2): exact blocks vs windowed pairs.
DEFAULT_PAIRWISE_WEIGHT_BLOCK = 0.05
DEFAULT_PAIRWISE_WEIGHT_WINDOW = 0.4
CAND_FLOOR = 1e-8           # candidate types of a candidate's degree need this layer-1 mass
CAND_FLOOR_FAST = 1e-5      # fast-mode candidate floor (PED-A3)
MAX_IMAGE_GROUPS = 6        # a state is expanded from at most 2**6 of its mirror images
_UN, _CX = T.UNRELATED, T.COMPLEX


def _lse1d(vals):
    """Exact log-sum-exp for a 1-D sequence or array without SciPy array-API dispatch."""
    if isinstance(vals, np.ndarray):
        if vals.ndim != 1:
            vals = vals.ravel()
        n = vals.size
        if n == 0:
            return -math.inf
        if n == 1:
            return float(vals[0])
        if n > 64:
            m = float(vals.max())
            if math.isnan(m):
                return math.nan
            if math.isinf(m):
                return m
            return m + math.log(float(np.exp(vals - m).sum()))
        seq = vals.tolist()
    else:
        seq = vals
        n = len(seq)
        if n == 0:
            return -math.inf
        if n == 1:
            return float(seq[0])
        if n > 64:
            arr = np.asarray(seq, dtype=np.float64)
            m = float(arr.max())
            if math.isnan(m):
                return math.nan
            if math.isinf(m):
                return m
            return m + math.log(float(np.exp(arr - m).sum()))
    m = -math.inf
    for x in seq:
        if x != x:
            return math.nan
        if x > m:
            m = x
    if math.isinf(m):
        return m
    s = 0.0
    for x in seq:
        s += math.exp(x - m)
    return m + math.log(s)


# ---- pair types on a quotient (authoritative implementation in `slots.Typer`) ---------------

_Typer = Sl.Typer


def _mirror_info(P):
    """(flip masks of the unoriented groups whose swap changes P, group index per class);
    the masks are those of `Partition.mirror_groups`."""
    if Sl._slots_lib() is not None:
        cg, pg, ng = P._mirror_info_c()
        cand = [cg == g for g in range(ng)] if ng else []
        return cand, pg.astype(np.int64)
    q = P.quotient()
    masks = {}
    for c in P.couples():
        if not c.oriented:
            mk = masks.setdefault(c.group, np.zeros(q.n_classes, dtype=bool))
            mk[list(c.children)] = True
    cand = [mk for g, mk in sorted(masks.items())]
    if cand:
        all_p = np.arange(P.n, dtype=np.int64)
        lab = Sl._relabel_rows(P._image_people_batch(np.array(cand), all_p))
        base = q.cls[None, :]
        cand = [mk for mk, r in zip(cand, lab) if (r != base[0]).any()]
    group = np.full(q.n_classes, -1, dtype=np.int64)
    for g, mk in enumerate(cand):
        ch = np.flatnonzero(mk)
        group[q.mother[ch]] = g
        group[q.father[ch]] = g
    return cand, group


def _mirror_and_canon(P):
    """(canonical_key, masks, group) of P in one pass."""
    if Sl._slots_lib() is not None:
        return P._mirror_and_canon_c()
    masks, group = _mirror_info(P)
    return P.canonical_key(masks), masks, group


def _mirror_and_canon_mult(P):
    """(canonical_key, masks, group, mult) of P in one pass (`mult` may be None on overflow)."""
    if Sl._slots_lib() is not None:
        return P._mirror_and_canon_c(want_mult=True)
    masks, group = _mirror_info(P)
    return P.canonical_key(masks), masks, group, None


def _mirror_and_canon_lazy(P):
    """(canonical_key, compact_masks_or_list, n_groups, group) without computing multiplicity."""
    if Sl._slots_lib() is not None:
        ckey, compact, pg = P._mirror_and_canon_c(want_mult=False, lazy_masks=True)
        return ckey, compact, compact[1], pg
    masks, group = _mirror_info(P)
    return P.canonical_key(masks), masks, len(masks), group


def _log_stabilizer(M, P, n_groups, ckey=None, mult=None, cg=None):
    """$\\log(2^k / m)$ for partition P with k = `n_groups` mirror groups and m distinct mirror
    images (`Partition.multiplicity`): the age term sums over all $2^k$ flips of the groups,
    which counts each distinct image $2^k / m$ times when flips coincide (double first
    cousins: k = 2, m = 2), so this is subtracted to weigh a hypothesis by its distinct
    images.  0 when k < 2 (one group always changes the partition).  Cached on `M` by the
    canonical key when given."""
    if n_groups < 2:
        return 0.0
    cache = M.__dict__.setdefault('_stab', {})
    if ckey is not None:
        v = cache.get(ckey)
        if v is not None:
            return v
    if mult is None:
        if cg is not None and Sl._slots_lib() is not None:
            m = P._multiplicity_from_cg_c(cg.ctypes.data, n_groups)
            if m is None:
                m = P.multiplicity()
        else:
            m = P.multiplicity()
    else:
        m = mult
    v = max(n_groups * math.log(2.0) - math.log(m), 0.0)
    if ckey is not None:
        cache[ckey] = v
    return v


def _images(P, masks, people=None, max_groups=None):
    """P and its distinct mirror images over the groups (flip masks) that touch the slots
    of `people` with parent slots (all groups when people is None), as partitions; and
    whether `max_groups` cut the list (only the first max_groups groups are flipped).
    `masks` may be a list of bool arrays or a lazy `(cg_int32_or_None, ng)` pair."""
    if isinstance(masks, tuple):
        cg, ng = masks
        if ng == 0:
            return [P], False
        q = P.quotient()
        if people is None:
            rel_g = list(range(ng))
        else:
            S = P.S
            inner = P._L.inner_k
            qcls = q.cls
            seen_g = set()
            for p in people:
                base_s = p * S
                for k in inner.tolist():
                    g = int(cg[int(qcls[base_s + k])])
                    if g >= 0:
                        seen_g.add(g)
            rel_g = sorted(seen_g)
        if not rel_g:
            return [P], False
        cut = max_groups is not None and len(rel_g) > max_groups
        if cut:
            rel_g = rel_g[:max_groups]
        rel = [cg == g for g in rel_g]
    else:
        if not masks:
            return [P], False
        q = P.quotient()
        if people is None:
            rel = list(masks)
        else:
            S = P.S
            inner = [k for k in range(S) if Sl.slot_depth(k) < P.depth]
            cls = np.unique(q.cls[[p * S + k for p in people for k in inner]])
            rel = [mk for mk in masks if mk[cls].any()]
        if not rel:
            return [P], False
        cut = max_groups is not None and len(rel) > max_groups
        if cut:
            rel = rel[:max_groups]
    out = [P]
    use_c = Sl._slots_lib() is not None
    nc = q.n_classes
    for bits in itertools.product((False, True), repeat=len(rel)):
        if not any(bits):
            continue
        if use_c:
            flip = np.zeros(nc, dtype=np.uint8)
            for b, mk in zip(bits, rel):
                if b:
                    flip[mk] ^= 1
            out.append(P._apply_flip_c(flip))
        else:
            flip = np.zeros(nc, dtype=bool)
            for b, mk in zip(bits, rel):
                if b:
                    flip ^= mk
            out.append(P._from_classes(P._image(flip), q.pinned))
    return out, cut


def _exact_key(P):
    """Bytes identifying P exactly (its classes numbered by first slot)."""
    return P.quotient().cls.astype('>i4').tobytes()


# ---- the scoring model of one block --------------------------------------------------------

class _Model:
    """Everything the score of a hypothesis of one block needs (module notes)."""

    def __init__(self, L2, res, b, rows, *, temperature=1.0, eps_cand=DEFAULT_EPS_CAND,
                 cand_floor=CAND_FLOOR, implied_gain=False,
                 depth=Sl.DEFAULT_DEPTH, min_gap=Sl.DEFAULT_MIN_GAP, birth_year_sd=None,
                 evidence=None, weights=None):
        self.block = b
        self.res = res
        self.T = float(temperature)
        self.P0, self.reps = L2.block_partition(b, depth=depth, min_gap=min_gap)
        reps = self.reps
        self.n = int(reps.size)
        loc = {int(r): q for q, r in enumerate(reps.tolist())}
        self.sex = np.asarray(L2._sex)[reps]
        self.year = np.asarray(L2._year, float)[reps]
        sd = np.zeros(self.n) if birth_year_sd is None else \
            np.nan_to_num(np.asarray(birth_year_sd, float)[reps])
        ap = res.params.ages
        self.ages = ap
        self.obs_var = ap.rounding_var / 2.0 + sd ** 2
        yrs, hw = res.data.hist
        self.h_mean = float(np.dot(yrs, hw))
        self.h_var = float(np.dot((yrs - self.h_mean) ** 2, hw)) + 1.0 / 12.0
        codes = list(res.codes)
        self.codes = codes
        self.col = {c: k for k, c in enumerate(codes)}
        degs = [T.get_type(c).degree for c in codes]
        cls = [d for c, d in zip(codes, degs) if T.is_degree_class(c)]
        self.d_max = max(cls) if cls else 3
        self.dist_idx = np.array([k for k, d in enumerate(degs) if d is None or d >= 4],
                                 dtype=np.int64)
        self.rev_idx = np.array([self.col.get(T.reverse(c), k) for k, c in enumerate(codes)],
                                dtype=np.int64)
        rep = L2.rep
        pd = res.data
        # listed pairs of the block, by (a, b) with a < b in the block's numbering
        self.rows_of = {}
        self.first_lower = {}                    # row -> is its first person the lower one
        for r in rows:
            a, c = loc[int(rep[pd.row1[r]])], loc[int(rep[pd.row2[r]])]
            if a == c:
                continue
            key = (min(a, c), max(a, c))
            self.rows_of.setdefault(key, []).append(int(r))
            self.first_lower[int(r)] = a < c
        self.ids = self._person_ids(L2, res, rows, reps)
        self._skel_rel = None
        self.flip = {}
        self.ell = {}
        self.ellD = {}
        self.Dpost = {}
        lp, ll = res.logprior, res.loglik
        Di = self.dist_idx
        for key, rs in self.rows_of.items():
            r = rs[0]                               # one row per pair of people (twins)
            flip = not self.first_lower[r]
            self.flip[key] = flip
            lrow = ll[r] / self.T
            prow = lp[r]
            if flip:
                lrow, prow = lrow[self.rev_idx], prow[self.rev_idx]
            self.ell[key] = lrow
            z = prow[Di] + lrow[Di]
            lse_z = _lse1d(z)
            self.ellD[key] = lse_z - _lse1d(prow[Di])
            self.Dpost[key] = np.exp(z - lse_z)
        self._absent = {}
        self._map = {}
        self._setup_delta_table()
        # uncertain pairs: order and candidates (codes in the view of the lower person)
        unc = []
        for r in np.asarray(L2.blocks[b].uncertain, dtype=np.int64).tolist():
            a, c = loc[int(rep[pd.row1[r]])], loc[int(rep[pd.row2[r]])]
            if a == c:
                continue
            key = (min(a, c), max(a, c))
            if any(u[0] == key for u in unc):
                continue
            unc.append((key, r))
        self.eps_cand = float(eps_cand)
        self.cand_floor = float(cand_floor)
        self.implied_gain = bool(implied_gain)
        pre = []
        for key, r in unc:
            post = res.post[r] if not self.flip[key] else res.post[r][self.rev_idx]
            pD = float(post[Di].sum())
            order = np.argsort(-post, kind='stable')
            cand, cum = [], 0.0
            for k in order.tolist():
                if cum >= 1.0 - self.eps_cand and self.eps_cand > 0:
                    break
                cum += post[k]
                c = codes[k]
                t = T.get_type(c)
                if t.explicit and 1 <= t.degree <= 3 and post[k] > 0:
                    cand.append(c)
            # closed over degrees: every type of a candidate's degree with some mass, since a
            # type outside the candidates can only arrive by implication, after a distant
            # choice that the bound cannot foresee
            degs_c = {T.get_type(c).degree for c in cand}
            for k, c in enumerate(codes):
                t = T.get_type(c)
                if (c not in cand and t.explicit and t.degree in degs_c
                        and post[k] > self.cand_floor):
                    cand.append(c)
            pre.append((key, r, post, pD, cand))
        self._setup_evidence(evidence, weights)
        info = []
        for key, r, post, pD, cand in pre:
            pc = np.array([post[self.col[c]] for c in cand])
            top = max(pD, float(pc.max(initial=0.0)))
            lpD = math.log(max(pD, 1e-300))
            # the per-pair phase terms of each candidate (0 without evidence)
            x_c = np.array([self.extra(key, c) for c in cand], dtype=float)
            # evidence-only gain of a type outside the candidates, which the pair can only
            # receive by implication (it then carries no prior of its own)
            gain_nc = np.array([self.ell[key][k] - self.ellD[key] + self.extra(key, c)
                                for k, c in enumerate(codes)
                                if c != _UN and T.get_type(c).degree not in (None, 0)
                                and c not in cand])
            # a candidate can also arrive by implication from another pair's generator, with
            # its evidence and no prior of its own
            ev_c = np.array([self.ell[key][self.col[c]] - self.ellD[key] for c in cand]) + x_c
            lo_c = np.log(np.maximum(pc, 1e-300)) - lpD + x_c
            choose = float(lo_c.max(initial=-np.inf))
            est = {c: max(float(lo_c[k]), float(ev_c[k])) for k, c in enumerate(cand)}
            est_mass = {c: float(np.logaddexp(lo_c[k], ev_c[k])) for k, c in enumerate(cand)}
            maxterm = max(0.0, choose, float(ev_c.max(initial=0.0)))
            massterm = float(np.logaddexp(
                math.log(max(pD + float((pc * np.exp(x_c)).sum()), 1e-300)) - lpD,
                _lse1d(ev_c)))
            dmax = dmass = 0.0
            if self.implied_gain:
                lse_gnc = _lse1d(gain_nc)
                maxterm = max(maxterm, float(gain_nc.max(initial=0.0)))
                massterm = float(np.logaddexp(massterm, lse_gnc))
                dmax = max(0.0, float(gain_nc.max(initial=0.0)))
                dmass = float(np.logaddexp(0.0, lse_gnc))
            info.append({'key': key, 'row': int(r), 'cand': cand, 'top': top,
                         'maxterm': maxterm, 'massterm': massterm, 'dmax': dmax,
                         'dmass': dmass, 'est': est, 'est_mass': est_mass})
        info.sort(key=lambda d: (-d['top'], d['row']))
        self.unc = info
        self.unc_index = {d['key']: t for t, d in enumerate(info)}
        self.cand_set = [set(d['cand']) for d in info]
        self._setup_implied()
        U = len(self.unc)
        self._un_max = [max(d['maxterm'], self.reach_best(d['key'], _UN, t))
                        for t, d in enumerate(self.unc)]
        self._un_mass = [d['massterm'] for d in self.unc]
        suf_max = [0.0] * (U + 1)
        suf_mass = [0.0] * (U + 1)
        for t in range(U - 1, -1, -1):
            suf_max[t] = suf_max[t + 1] + self._un_max[t]
            suf_mass[t] = suf_mass[t + 1] + self._un_mass[t]
        self._suf_max = suf_max
        self._suf_mass = suf_mass
        # structural prior per code and row
        sp = res.params
        self._lr = {}
        for c in codes:
            # rate group as in `learn.group_of`: 'd{degree}', or the class itself ('UN', 'DS')
            g = c if T.get_type(c).degree is None else 'd%d' % T.get_type(c).degree
            self._lr[c] = math.log(max(sp.rates.get(g, 1.0), 1e-300)) + \
                math.log(sp.enrich.get(c, 1.0))
        self.family = sp.family
        self._V = {}
        self._gens = {}
        self._age_cache = {}
        self.n_age_misses = 0
        self.root_cx = set()

    def generators_screened(self, a, b, code):
        """Cached generator variants for `(a, b, code)` pre-screened against static single-pair
        sex/age feasibility on `(a, b)` alone (100% exact: variants that fail on a 2-person
        partition with these sexes/years can never succeed in any refinement)."""
        key = (a, b, code)
        v = self._gens.get(key)
        if v is None:
            raw = self.P0.generators(a, b, code)
            P2 = Sl.Partition(2, [self.sex[a], self.sex[b]], [self.year[a], self.year[b]],
                              depth=self.P0.depth, min_gap=self.P0.min_gap)
            raw2 = P2.generators(0, 1, code)
            v = [g for g, g2 in zip(raw, raw2) if P2.with_identified(g2) is not None]
            self._gens[key] = v
        return v

    @staticmethod
    def _person_ids(L2, res, rows, reps):
        """The ids of the block's people (one per rep, in order) from the pair table's id
        columns over the block's rows; of a twin group, the smallest id seen; a person no row
        names is '#row'.  Stable under any order of the individuals table."""
        rep, pd = np.asarray(L2.rep), res.data
        best = {}
        for col_r, col_i in ((pd.row1, pd.id1), (pd.row2, pd.id2)):
            for r in rows:
                g = int(rep[col_r[r]])
                i = str(col_i[r])
                if g not in best or i < best[g]:
                    best[g] = i
        return tuple(best.get(int(r), '#%d' % int(r)) for r in reps.tolist())

    def skeleton_rel(self):
        """{(a, b): raw code} of every related pair of the block's skeleton (cached)."""
        if self._skel_rel is None:
            q = self.P0.quotient()
            self._skel_rel = _Typer(q).all_pairs(q.node_of_row)
        return self._skel_rel

    def pair_terms(self, rel):
        """{(a, b): composite genetic term of the pair under the relations `rel` ({pair: raw
        code} of the related pairs) minus its term under the skeleton}, the pairs where they
        differ, in order; their sum is the hypothesis's `evidence`."""
        r0 = self.skeleton_rel()
        out = {}
        for k in sorted(rel.keys() | r0.keys()):
            v = self.delta(k, self.mapped(rel.get(k, _UN))) - \
                self.delta(k, self.mapped(r0.get(k, _UN)))
            if v != 0.0:
                out[k] = float(v)
        return out

    # -- per-pair phase evidence (used by `dense` cross-cut gluing) ----------------------------

    def _setup_evidence(self, ev, weights):
        """Keep `ev` (`multiway.BlockEvidence` or None) and its per-pair `hapseq` weight."""
        self.ev = ev
        self._x = {}
        self.w = {}
        if ev is None:
            return
        if ev.n != self.n:
            raise ValueError('evidence of %d people for a block of %d' % (ev.n, self.n))
        w = dict(weights or {})
        self.w = {'hapseq': float(w.get('hapseq', 1.0)) if 'hapseq' in ev.p.terms else 0.0}

    # -- evidence that arrives by implication (module notes, "The bound") ---------------------

    def _setup_implied(self):
        """The related type-space codes a pair can take, their kinship order, and for every
        listed pair of people the codes' evidence (`delta` plus the phase terms); the listed
        pairs that are not uncertain are those whose type only changes by implication."""
        codes = [c for c in T.EXPLICIT_CODES if T.get_type(c).degree >= 1]
        codes += [T.degree_class(d) for d in range(4, self.d_max + 1)]
        self.rel_codes = codes
        self._gain = {}
        self._reach_best = {}
        self._reach_cand = {}
        self.imp_pairs = [k for k in self.rows_of if k not in self.unc_index]

    def gains(self, key):
        """{related code: evidence of listed pair `key` under it} (relative to distant)."""
        g = self._gain.get(key)
        if g is None:
            g = {c: self.delta(key, c) + self.extra(key, c) for c in self.rel_codes}
            self._gain[key] = g
        return g

    def reachable(self, cur):
        """Related codes a pair of current type-space code `cur` can still take, by
        implication or otherwise (module notes): from unrelated (or beyond d_max) any; from an
        explicit type, the explicit types of larger kinship; from a degree class, the codes of
        a smaller degree; none from a complex pair."""
        if cur == _UN:
            return self.rel_codes
        if cur == _CX:
            return []
        t = T.get_type(cur)
        if t.explicit:
            return [c for c in self.rel_codes if T.get_type(c).explicit
                    and T.get_type(c).kinship > t.kinship]
        return [c for c in self.rel_codes if T.get_type(c).degree < t.degree]

    def reach_best(self, key, cur, t=None):
        """The best evidence of listed pair `key` over the codes reachable from `cur` (minus
        the candidates of uncertain pair t, which `_Search._term` credits with their priors,
        or which a distant decision excludes); -inf when none."""
        k = (key, cur, t)
        v = self._reach_best.get(k)
        if v is None:
            g = self.gains(key)
            ex = self.cand_set[t] if t is not None else ()
            v = max((g[c] for c in self.reachable(cur) if c not in ex), default=-math.inf)
            self._reach_best[k] = v
        return v

    def reach_cands(self, t, cur):
        """The candidate types of uncertain pair t that a generator can still give it when its
        current type-space code is `cur` (all of them from unrelated)."""
        k = (t, cur)
        v = self._reach_cand.get(k)
        if v is None:
            if cur == _UN:
                v = list(self.unc[t]['cand'])
            else:
                r = set(self.reachable(cur))
                v = [c for c in self.unc[t]['cand'] if c in r]
            self._reach_cand[k] = v
        return v

    def live(self, t, st):
        """Can undecided uncertain pair t still assert a generator in state st (it is
        unrelated, or a candidate is reachable from its implied type)?  Only such a pair's
        decision merges classes."""
        cur = self.mapped(st.rel.get(self.unc[t]['key'], _UN))
        return cur == _UN or bool(self.reach_cands(t, cur))

    def have(self, key, raw):
        """The evidence of pair `key` under its current raw type (as in the score)."""
        if raw == _UN:
            return 0.0
        return self.delta(key, self.mapped(raw)) + self.extra(key, raw)

    def extra(self, key, raw):
        """The weighted per-pair phase term (`hapseq`) of pair `key` (a < b) under raw type
        `raw` from a's view; 0 without evidence."""
        if self.ev is None or raw == _UN or raw == _CX or not raw.startswith('u'):
            return 0.0                    # degree classes: no phase term
        k = (key, raw)
        v = self._x.get(k)
        if v is None:
            v = self.w['hapseq'] * self.ev.hapseq_pair(key[0], key[1], raw) \
                if self.w.get('hapseq') else 0.0
            self._x[k] = v
        return v

    # -- per-pair terms ---------------------------------------------------------------------

    def _setup_delta_table(self):
        """Precompute integer-indexed flat delta lookup table over all (a, b) pairs and codes."""
        codes = self.codes
        cid = {_UN: 0, _CX: 1}
        cid_list = [_UN, _CX]
        col_for_cid = []
        for i, c in enumerate(codes):
            if c in cid:
                continue
            cid[c] = len(cid_list)
            cid_list.append(c)
            col_for_cid.append(i)
        self._cid = cid
        self._cid_list = cid_list
        m_c = len(cid_list)
        self._absent_row = [0.0, 0.0] + [None] * (m_c - 2)
        n = self.n
        rows = [self._absent_row] * (n * n)
        col_idx = np.array(col_for_cid, dtype=np.int64)
        for (a, b), lrow in self.ell.items():
            ed = self.ellD[(a, b)]
            r = [0.0, 0.0] + (lrow[col_idx] - ed).tolist()
            rows[a * n + b] = r
            rows[b * n + a] = r
        self._delta_rows = rows
        self._mapped_cid = {_UN: (_UN, 0), _CX: (_CX, 1)}

    def _ensure_cid(self, code):
        """Register a type-space code absent from `self.codes` into the flat delta table."""
        cid = self._cid.get(code)
        if cid is not None:
            return cid
        cid = len(self._cid_list)
        self._cid[code] = cid
        self._cid_list.append(code)
        self._absent_row.append(None)
        d = T.get_type(code).degree
        ks = [q for q, c in enumerate(self.codes) if T.get_type(c).degree == d]
        n = self.n
        for (a, b), lrow in self.ell.items():
            if not ks:
                val = 0.0
            else:
                val = _lse1d(lrow[ks]) - math.log(len(ks)) - self.ellD[(a, b)]
            self._delta_rows[a * n + b].append(val)
        return cid

    def mapped(self, raw):
        """The type-space code of a raw code (degree classes up to d_max, else 'UN')."""
        m = self._map.get(raw)
        if m is None:
            m = raw if raw in (_UN, _CX) else Sl.to_type_space(raw, self.d_max)
            self._map[raw] = m
        return m

    def mapped_cid(self, raw):
        """(type-space code, integer code id) for raw code, cached."""
        mc = self._mapped_cid.get(raw)
        if mc is None:
            m = self.mapped(raw)
            cid = self._cid.get(m)
            if cid is None:
                cid = self._ensure_cid(m)
            mc = (m, cid)
            self._mapped_cid[raw] = mc
        return mc

    def delta_by_idx(self, a, b, cid):
        """Evidence of pair (a, b) (a < b) for integer code id `cid`."""
        row = self._delta_rows[a * self.n + b]
        v = row[cid]
        if v is None:
            code = self._cid_list[cid]
            v = float(self.res.absent_logp(code)) / self.T
            self._absent[code] = v
            row[cid] = v
        return v

    def delta(self, key, code):
        """Evidence of a pair of people under a type-space code, relative to the distant term
        (0 for 'UN' and for complex pairs already in the skeleton)."""
        if code == _UN or code == _CX:
            return 0.0
        cid = self._cid.get(code)
        if cid is None:
            cid = self._ensure_cid(code)
        row = self._delta_rows[key[0] * self.n + key[1]]
        v = row[cid]
        if v is None:
            v = float(self.res.absent_logp(code)) / self.T
            self._absent[code] = v
            row[cid] = v
        return v

    def n_variants(self, code, sa, sb):
        """Number of variants of the generator of `code` that two people of these sexes
        allow."""
        k = (code, int(sa), int(sb))
        v = self._V.get(k)
        if v is None:
            P = Sl.Partition(2, [sa, sb], depth=self.P0.depth)
            v = sum(P.with_identified(x) is not None for x in P.generators(0, 1, code))
            self._V[k] = v
        return v

    def gen_prior(self, t, code):
        """$\\pi_g$ of a generator of type `code` (lower person's view) for uncertain pair t,
        per variant."""
        d = self.unc[t]
        key, r = d['key'], d['row']
        c_row = T.reverse(code) if self.flip[key] else code
        lp = self.res.logprior[r]
        logZ = self._lr[_UN] - lp[self.col[_UN]]
        logD = _lse1d(lp[self.dist_idx]) + logZ
        base = self._lr[c_row] + math.log(Pr.n_relatives(c_row, self.family))
        a, b = key
        V = max(self.n_variants(code, self.sex[a], self.sex[b]), 1)
        return base - logD - math.log(V)

    # -- ages ---------------------------------------------------------------------------------

    def age_component(self, q, persons, group):
        """(log density summed over images, number of mirror groups that mattered) of one
        family (a set of people of the block).  With no birth year anywhere in the cohort
        (`PairData.ages_known` False) there is no cohort distribution to integrate the missing
        years over, and the age term is the same for every hypothesis: it is left out (only
        the multiplicity of the mirror images stays, from the caller).  A person without a
        year in a cohort that has some is integrated over the cohort's distribution
        (`ages.joint_log_density`), not pinned."""
        if not self.res.data.ages_known:
            return 0.0, 0
        persons = tuple(sorted(persons))
        p_idx = list(persons)
        nodes = q.node_of_row[p_idx]
        sig = (persons, A.component_signature(q.mother, q.father, q.sex, nodes, group))
        cached = self._age_cache.get(sig)
        if cached is not None:
            return cached
        self.n_age_misses += 1
        val = A.joint_log_density(q.mother, q.father, q.sex, nodes, self.year[p_idx],
                                  self.ages, obs_var=self.obs_var[p_idx],
                                  h_mean=self.h_mean, h_var=self.h_var, group=group)
        self._age_cache[sig] = val
        return val


# ---- states --------------------------------------------------------------------------------

@dataclass
class _State:
    P: object
    depth: int
    rel: dict            # (a, b) -> raw code, for every related pair of people (a < b)
    E: float             # evidence relative to the skeleton's
    G: float             # generator priors
    ages: dict           # frozenset(people) -> (log density summed over images, k groups)
    n_groups: int        # mirror groups whose swap changes the partition
    decided: tuple       # per decided uncertain pair: ('x' | 'i' | 'd', code)
    key: bytes
    masks: list = None   # flip masks of the mirror groups (`_mirror_info`)
    images: list = None  # (pair, mirror images) used to expand it, cached
    score: float = 0.0
    bound: float = 0.0
    mass: float = 0.0
    n_gen: int = 0
    X: float = 0.0       # weighted per-pair phase terms (`_Model.extra`)
    log_stab: float = 0.0  # log(2^n_groups / distinct images) (`_log_stabilizer`)

    @property
    def A(self):
        return sum(v[0] for v in self.ages.values()) + \
            (self.n_groups - sum(v[1] for v in self.ages.values())) * math.log(2.0) - \
            self.log_stab


@dataclass
class _Pending:
    """A candidate type for the next pair of a state, not yet applied (lazy expansion):
    its children are built when it is popped.  bound and mass are estimates from the
    parent's, with the pair's term replaced by that of this type."""
    parent: object
    code: str
    bound: float
    mass: float

    @property
    def depth(self):
        return self.parent.depth

    @property
    def score(self):
        return self.parent.score


def _components(rel, people):
    """Families: connected sets of the related-pairs graph containing `people` (size >= 2)."""
    adj = {}
    for (a, b) in rel:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    out, seen = [], set()
    for x in people:
        if x in seen or x not in adj:
            continue
        comp, stack = set(), [x]
        while stack:
            y = stack.pop()
            if y in comp:
                continue
            comp.add(y)
            stack.extend(adj.get(y, ()))
        seen |= comp
        out.append(frozenset(comp))
    return out


class _Search:
    def __init__(self, model):
        self.M = model
        self.age_cache = model._age_cache
        self.image_cut = False
        self.ccache = {}            # exact key -> (canonical key, masks, group)
        self.seen = None            # per depth: canonical keys already queued (search_block)
        self.n_dup = 0

    def root(self):
        """The skeleton's state, scored from scratch; evidence is kept relative to it."""
        M = self.M
        st = self.full_state(M.P0, depth=0, decided=(), G=0.0, n_gen=0)
        M.root_cx = {k for k, c in st.rel.items() if c == _CX}
        M.E0 = st.E
        st.E = 0.0
        st.score = st.G + st.A + st.X
        return st

    def full_state(self, P, *, depth, decided, G, n_gen):
        """A state with every term computed from scratch."""
        M = self.M
        q = P.quotient()
        ty = _Typer(q)
        rel = ty.all_pairs(q.node_of_row)
        E = sum(M.delta(k, M.mapped(c)) for k, c in rel.items())
        ckey, masks, n_groups, group = _mirror_and_canon_lazy(P)
        cg = masks[0] if isinstance(masks, tuple) else None
        ages = {comp: M.age_component(q, comp, group)
                for comp in _components(rel, range(M.n))}
        st = _State(P=P, depth=depth, rel=rel, E=E, G=G, ages=ages, n_groups=n_groups,
                    decided=decided, key=ckey, masks=masks, n_gen=n_gen,
                    log_stab=_log_stabilizer(M, P, n_groups, ckey, cg=cg))
        if M.ev is not None:
            st.X = sum(M.extra(k, c) for k, c in rel.items())
        st.score = st.E + st.G + st.A + st.X
        return st

    def _term(self, t, cur):
        """(most, log of the total) that undecided pair t can still gain when its current
        type is `cur`: from distant, `maxterm` and `massterm`; from an implied type, what a
        candidate refining it gains over the evidence it already has.  The most also covers a
        type outside the candidates that arrives by implication (`_Model.reach_best`)."""
        M = self.M
        d = M.unc[t]
        if cur == _UN:
            return max(d['maxterm'], M.reach_best(d['key'], cur, t)), d['massterm']
        have = M.delta(d['key'], cur) + M.extra(d['key'], cur)
        g = [d['est'][c] - have for c in M.reach_cands(t, cur)]
        gm = [d['est_mass'][c] - have for c in d['cand'] if c != cur]
        g.append(M.reach_best(d['key'], cur, t) - have)
        return max([0.0] + g), float(np.logaddexp(0.0, _lse1d(gm))) if gm else 0.0

    def implied(self, st):
        """The most that the evidence of the listed pairs which are not undecided can still
        gain by implication (module notes, "The bound").  A pair changes only when a decision
        relates its two people (anew or more closely), and a decision relates only people of
        the families it joins: so only pairs whose two people lie in one *active* group (the
        families joined by the undecided uncertain pairs, holding at least one of them) can
        change.  Each such pair is credited with the best evidence over the types reachable
        from its current one (`_Model.reachable`) above what it has; a pair decided distant
        only over the types outside its candidates; a pair decided as a type (asserted or
        implied) keeps it."""
        M = self.M
        d = st.depth
        U = len(M.unc)
        if d >= U:
            return 0.0
        dsu = Sk.DSU(M.n)
        for comp in st.ages:
            it = iter(comp)
            first = next(it)
            for x in it:
                dsu.union(first, x)
        live = [t for t in range(d, U) if M.live(t, st)]
        if not live:
            return 0.0
        for t in live:
            a, b = M.unc[t]['key']
            dsu.union(a, b)
        active = {dsu.find(M.unc[t]['key'][0]) for t in live}
        C = 0.0
        rel = st.rel
        for k in M.imp_pairs:
            r = dsu.find(k[0])
            if r not in active or dsu.find(k[1]) != r:
                continue
            raw = rel.get(k, _UN)
            v = M.reach_best(k, M.mapped(raw)) - M.have(k, raw)
            if v > 0:
                C += v
        for t in range(d):
            if st.decided[t][0] != 'd':
                continue
            k = M.unc[t]['key']
            r = dsu.find(k[0])
            if r not in active or dsu.find(k[1]) != r:
                continue
            raw = rel.get(k, _UN)
            v = M.reach_best(k, M.mapped(raw), t) - M.have(k, raw)
            if v > 0:
                C += v
        return C

    def finish(self, st):
        """Bound and mass of a state: its score plus, for every undecided uncertain pair, the
        most it can gain (`_term`), the evidence the other listed pairs can still gain by
        implication (`implied`) and the set-level terms' credit (`credit`); the mass adds the
        log of the total each undecided pair can gain (and, with `implied_gain`, what a pair
        decided distant can gain outside its candidates)."""
        M = self.M
        depth = st.depth
        bmax = M._suf_max[depth]
        bm = M._suf_mass[depth]
        unc_index = M.unc_index
        for k, raw in st.rel.items():
            u = unc_index.get(k)
            if u is not None and u >= depth:
                cur = M.mapped(raw)
                if cur != _UN:
                    a, b = self._term(u, cur)
                    bmax += a - M._un_max[u]
                    bm += b - M._un_mass[u]
        if M.implied_gain and depth:
            for t in range(depth):
                if st.decided[t][0] == 'd' and M.mapped(st.rel.get(M.unc[t]['key'], _UN)) == _UN:
                    bm += M.unc[t]['dmass']
        bmax += self.implied(st)
        st.bound = st.score + bmax
        st.mass = st.score + bm
        return st

    def _ok(self, t, decided, code):
        """Does type `code` of uncertain pair t satisfy its decision?"""
        kind, c = decided
        if kind == 'd':
            return code not in self.M.cand_set[t]
        return code == c

    def child(self, st, base, P2, t, code, prior, mirror=None, ty=None,
              ek=None, seen=None, later=None):
        """The state after applying a generator for uncertain pair t to `base` (st's
        partition or one of its mirror images), or None.  `mirror` = (canonical key, masks,
        group) of P2 when known; `ty` reuses a `_Typer(P2.quotient())` already built.
        When `seen`/`later` are provided and `mirror` is None, canonicalization runs only
        after pair checks succeed (skipping wasted canonicalization on invalid variants)."""
        M = self.M
        q0, q = base.quotient(), P2.quotient()
        node = q.node_of_row.tolist()
        key_t = M.unc[t]['key']
        if ty is None:
            ty = _Typer(q)
            # the pair itself first: most variants that fail, fail here (the loop below would
            # reject them too, after typing every affected pair)
            if M.mapped(ty.relationship(node[key_t[0]], node[key_t[1]])) != code:
                return None
        rel = dict(st.rel)
        E = st.E
        X = st.X
        chg = []                                 # pairs whose type changed
        done = set()
        if Sl._slots_lib() is not None and isinstance(ty, Sl._BitmaskTyper):
            aff_people, pair_rels = ty.child_affected_rels(
                q0.cls, q.node_of_row, q0_cls_p=q0._c_ptrs()[0], nodes_p=q._c_ptrs()[5])
            delta_rows = M._delta_rows
            n_p = M.n
            mapped_cid = M._mapped_cid
            unc_index = M.unc_index
            root_cx = M.root_cx
            ev = M.ev
            for a, b, raw in pair_rels:
                k = (a, b)
                done.add(k)
                mc = mapped_cid.get(raw)
                if mc is None:
                    mc = M.mapped_cid(raw)
                m_new, cid_new = mc
                if m_new == _CX and k not in root_cx:
                    return None
                u = unc_index.get(k)
                if u is not None:
                    if u < t and not self._ok(u, st.decided[u], m_new):
                        return None
                    if u == t and m_new != code:
                        return None
                drow = delta_rows[a * n_p + b]
                old = rel.get(k)
                if old is not None:
                    omc = mapped_cid.get(old)
                    if omc is None:
                        omc = M.mapped_cid(old)
                    ov = drow[omc[1]]
                    if ov is None:
                        ov = M.delta_by_idx(a, b, omc[1])
                    E -= ov
                rel[k] = raw
                nv = drow[cid_new]
                if nv is None:
                    nv = M.delta_by_idx(a, b, cid_new)
                E += nv
                if old != raw:
                    chg.append(k)
                    if ev is not None:
                        X += M.extra(k, raw) - (M.extra(k, old) if old is not None else 0.0)
        else:
            C0 = q0.n_classes
            pair = np.unique(q.cls.astype(np.int64) * C0 + q0.cls)
            newc = pair // C0
            cnt = np.bincount(newc, minlength=q.n_classes)
            merged_list = np.flatnonzero(cnt > 1).tolist()
            aff = set()
            for x in merged_list:
                aff |= ty.descendants(x)
            row_of = {nd: a for a, nd in enumerate(node)}
            aff_people = sorted(row_of[x] for x in aff if x in row_of)
            for a in aff_people:
                near = set()
                for x in ty.ancestors(node[a]):
                    near |= ty.descendants(x)
                for x in near:
                    b = row_of.get(x)
                    if b is None or b == a:
                        continue
                    k = (min(a, b), max(a, b))
                    if k in done:
                        continue
                    done.add(k)
                    raw = ty.relationship(node[k[0]], node[k[1]])
                    m_new = M.mapped(raw)
                    if m_new == _CX and k not in M.root_cx:
                        return None
                    old = rel.get(k)
                    if old is not None:
                        E -= M.delta(k, M.mapped(old))
                    rel[k] = raw
                    E += M.delta(k, m_new)
                    if old != raw:
                        chg.append(k)
                        if M.ev is not None:
                            X += M.extra(k, raw) - (M.extra(k, old) if old is not None else 0.0)
                    u = M.unc_index.get(k)
                    if u is not None:
                        if u < t and not self._ok(u, st.decided[u], m_new):
                            return None
                        if u == t and m_new != code:
                            return None
        if key_t not in done:
            return None
        if mirror is None:
            mi = _mirror_and_canon_lazy(P2)
            if ek is not None:
                self.ccache[ek] = mi
            ckey, masks, n_groups, group = mi
            if (seen is not None and ckey in seen) or (later is not None and ckey in later):
                self.n_dup += 1
                return None
            mult = None
        else:
            if len(mirror) == 4:
                ckey, masks, n_groups_or_grp, grp_or_mult = mirror
                if isinstance(n_groups_or_grp, int):
                    n_groups, group, mult = n_groups_or_grp, grp_or_mult, None
                else:
                    n_groups = masks[1] if isinstance(masks, tuple) else len(masks)
                    group, mult = n_groups_or_grp, grp_or_mult
            else:
                ckey, masks, group = mirror
                n_groups = masks[1] if isinstance(masks, tuple) else len(masks)
                mult = None
        cg = masks[0] if isinstance(masks, tuple) else None
        new_comps = _components(rel, aff_people)
        ages = {c: v for c, v in st.ages.items()
                if not any(c & nc for nc in new_comps)}
        for comp in new_comps:
            ages[comp] = M.age_component(q, comp, group)
        nst = _State(P=P2, depth=t + 1, rel=rel, E=E, G=st.G + prior, ages=ages,
                     n_groups=n_groups, decided=st.decided + (('x', code),),
                     key=ckey, masks=masks, n_gen=st.n_gen + 1, X=X,
                     log_stab=_log_stabilizer(M, P2, n_groups, ckey, mult, cg=cg))
        nst.score = nst.E + nst.G + nst.A + nst.X
        return self.finish(nst)

    def expand(self, st):
        """Children of a state (deciding uncertain pair st.depth): (states, pending): the
        child that keeps the pair's type (implied, or distant when unrelated) and one
        `_Pending` per candidate type that a generator can still give it (an implied type
        can be refined: first cousins become half siblings when their parents merge)."""
        M = self.M
        t = st.depth
        d = M.unc[t]
        cur = M.mapped(st.rel.get(d['key'], _UN))
        dec = ('d', None) if cur == _UN else ('i', cur)
        keep = self.finish(_State(P=st.P, depth=t + 1, rel=st.rel, E=st.E, G=st.G,
                                  ages=st.ages, n_groups=st.n_groups,
                                  decided=st.decided + (dec,), key=st.key,
                                  masks=st.masks, score=st.score, n_gen=st.n_gen,
                                  X=st.X, log_stab=st.log_stab))
        mx, ms = self._term(t, cur)
        have = 0.0 if cur == _UN else M.delta(d['key'], cur) + M.extra(d['key'], cur)
        pend = [_Pending(st, c, st.bound - mx + d['est'][c] - have,
                         st.mass - ms + d['est_mass'][c] - have)
                for c in M.reach_cands(t, cur) if cur != _CX]
        return [keep], pend

    def expand_all(self, st):
        """Every child state of st (no laziness)."""
        states, pend = self.expand(st)
        for p in pend:
            states += self.expand_code(st, p.code)
        return states

    def expand_code(self, st, code):
        """The children of st that give its next pair the candidate type `code`."""
        M = self.M
        t = st.depth
        a, b = M.unc[t]['key']
        # a generator is applied to every mirror image that differs on the two people's
        # slots: a sex constraint can make the images lead to different pedigrees
        if st.images is None:
            images, cut = _images(st.P, st.masks, (a, b), MAX_IMAGE_GROUPS)
            self.image_cut |= cut
            st.images = images
        images = st.images
        gens = M.generators_screened(a, b, code)
        if not gens:
            return []
        lib = Sl._slots_lib()
        if lib is not None:
            return self._expand_code_c(st, code, a, b, images, gens, lib)
        out = []
        exact, seen = set(), set()
        later = self.seen[t + 1] if self.seen is not None else set()
        prior = M.gen_prior(t, code)
        for base in images:
            qb = base.quotient()
            bcls = qb.cls.tolist()
            bsex = qb.sex.tolist()
            brow = qb.row.tolist()
            seen_sig = set()
            for v in gens:
                # O(1) per-variant pre-screen against base quotient: sex, sampled, dup-merge
                sig = []
                bad = False
                for s_slot, t_slot in v:
                    cs, ct = bcls[s_slot], bcls[t_slot]
                    if cs == ct:
                        continue
                    ss, st_ = bsex[cs], bsex[ct]
                    if ss >= 0 and st_ >= 0 and ss != st_:
                        bad = True
                        break
                    if brow[cs] >= 0 and brow[ct] >= 0:
                        bad = True
                        break
                    sig.append((cs, ct) if cs < ct else (ct, cs))
                if bad:
                    continue
                sig_key = tuple(sorted(set(sig)))
                if sig_key in seen_sig:
                    continue
                seen_sig.add(sig_key)
                P2 = base.with_identified(v)
                if P2 is None:
                    continue
                ek = _exact_key(P2)
                if ek in exact:
                    continue
                exact.add(ek)
                mi = self.ccache.get(ek)
                if mi is not None and (mi[0] in seen or mi[0] in later):
                    self.n_dup += 1
                    continue
                q2 = P2.quotient()
                nd = q2.node_of_row
                ty = _Typer(q2)
                if M.mapped(ty.relationship(int(nd[a]), int(nd[b]))) != code:
                    continue                    # `child` would reject it: skip the keys
                c = self.child(st, base, P2, t, code, prior, mirror=mi, ty=ty,
                               ek=ek, seen=seen, later=later)
                if c is not None:
                    seen.add(c.key)
                    out.append(c)
        return out

    def _expand_code_c(self, st, code, a, b, images, gens, lib):
        """Fused C scratch probe for `expand_code`: runs identify + exact_key + typer +
        target-pair check + child_affected_rels + earlier-decision checks + mirror/canonical
        duplicate check entirely in thread-local scratch buffers, materializing a `Partition`
        and `Quotient` only for surviving states."""
        M = self.M
        t = st.depth
        key_t = (a, b)
        out = []
        exact, seen = set(), set()
        later = self.seen[t + 1] if self.seen is not None else set()
        prior = M.gen_prior(t, code)
        ccache = self.ccache
        n_p = M.n
        N = st.P._L.N
        S_slots = st.P.S
        has_ages = 1 if st.P._has_ages else 0
        min_gap = st.P.min_gap
        buf = Sl._scratch(N, n_p)
        byref = ctypes.byref
        out_nc_ref = byref(buf['out_nc'])
        out_ng_ref = byref(buf['out_ng'])
        out_naff_ref = byref(buf['out_naff'])
        out_ab_k_ref = byref(buf['out_ab_kind'])
        out_ab_u_ref = byref(buf['out_ab_u'])
        out_ab_v_ref = byref(buf['out_ab_v'])
        out_ab_a_ref = byref(buf['out_ab_aa'])
        out_mult_ref = byref(buf['out_mult'])
        out_ov_ref = byref(buf['out_ov'])

        t_obj = T.TYPES.get(code)
        if t_obj is not None and t_obj.explicit:
            check_target, tk, tu, tv, taa = 1, 1, t_obj.u, t_obj.v, t_obj.a
        else:
            check_target, tk, tu, tv, taa = 0, 0, 0, 0, 0

        delta_rows = M._delta_rows
        mapped_cid = M._mapped_cid
        unc_index = M.unc_index
        root_cx = M.root_cx
        ev = M.ev
        decided = st.decided
        cand_set = M.cand_set
        type_code_fast = Sl._type_code_fast
        stab_cache = M.__dict__.setdefault('_stab', {})
        next_decided = decided + (('x', code),)
        next_depth = t + 1
        next_G = st.G + prior
        next_n_gen = st.n_gen + 1

        c_ident = lib.ped_identify_and_quotient
        c_probe = lib.ped_probe_typer_affected
        c_mgrp = lib.ped_mirror_groups
        c_canon = lib.ped_canonical_flip
        c_mult = lib.ped_multiplicity

        par_out_p = buf['parent_p']
        sz_out_p = buf['size_p']
        csex_out_p = buf['csex_p']
        row_out_p = buf['row_p']
        up_out_p = buf['up_p']
        pin_out_p = buf['pin_p']
        cls_out_p = buf['cls_p']
        mo_out_p = buf['mother_p']
        fa_out_p = buf['father_p']
        qsex_out_p = buf['qsex_p']
        qrow_out_p = buf['qrow_p']
        qpin_out_p = buf['qpin_p']
        lvl_out_p = buf['level_p']
        nor_out_p = buf['nor_p']
        info_out_p = buf['info_p']
        topo_p = buf['topo_p']
        tpos_p = buf['tpos_p']
        anc_p = buf['anc_p']
        desc_p = buf['desc_p']
        aff_p_p = buf['aff_p_p']
        pa_p = buf['pa_p']
        pb_p = buf['pb_p']
        pkind_p = buf['pkind_p']
        pu_p = buf['pu_p']
        pv_p = buf['pv_p']
        paa_p = buf['paa_p']
        cg_p = buf['cg_p']
        pg_p = buf['pg_p']
        flip_p = buf['flip_p']
        rgs_p = buf['rgs_p']

        cls_buf = buf['cls']
        rgs_buf = buf['rgs']
        aff_buf = buf['aff_p']
        pa_buf = buf['pa']
        pb_buf = buf['pb']
        pkind_buf = buf['pkind']
        pu_buf = buf['pu']
        pv_buf = buf['pv']
        paa_buf = buf['paa']

        for base in images:
            qb = base.quotient()
            bcls = qb.cls.tolist()
            bsex = qb.sex.tolist()
            brow = qb.row.tolist()
            par_p, sz_p, csex_p, row_p, up_p, pin_p, sex_p, by_p = base._p_ptrs()
            q0_cls_p = qb._c_ptrs()[0]
            seen_sig = set()
            for v in gens:
                sig = []
                bad = False
                for s_slot, t_slot in v:
                    cs, ct = bcls[s_slot], bcls[t_slot]
                    if cs == ct:
                        continue
                    ss, st_ = bsex[cs], bsex[ct]
                    if ss >= 0 and st_ >= 0 and ss != st_:
                        bad = True
                        break
                    if brow[cs] >= 0 and brow[ct] >= 0:
                        bad = True
                        break
                    sig.append((cs, ct) if cs < ct else (ct, cs))
                if bad:
                    continue
                sig_key = tuple(sorted(set(sig)))
                if sig_key in seen_sig:
                    continue
                seen_sig.add(sig_key)

                m = len(v)
                if m * 2 > buf['pairs'].size:
                    buf['pairs'] = np.empty(max(m * 2, buf['pairs'].size * 2), dtype=np.int32)
                    buf['pairs_p'] = buf['pairs'].ctypes.data
                p_arr = buf['pairs']
                for idx, (s_slot, t_slot) in enumerate(v):
                    p_arr[2 * idx] = s_slot
                    p_arr[2 * idx + 1] = t_slot
                p_ptr = buf['pairs_p'] if m else None

                # 1. Identify + build quotient directly in scratch (zero Python allocations)
                rc = c_ident(
                    n_p, S_slots,
                    par_p, sz_p, csex_p, row_p, up_p, pin_p,
                    by_p, has_ages, min_gap,
                    p_ptr, m,
                    par_out_p, sz_out_p, csex_out_p, row_out_p, up_out_p, pin_out_p,
                    cls_out_p, mo_out_p, fa_out_p, qsex_out_p, qrow_out_p, qpin_out_p,
                    lvl_out_p, nor_out_p, out_nc_ref, info_out_p,
                )
                if rc != 0:
                    continue

                # 2. Exact key dedup directly on scratch cls buffer
                ek = cls_buf[:N].tobytes()
                if ek in exact:
                    continue
                exact.add(ek)
                mi = ccache.get(ek)
                if mi is not None:
                    if mi[0] in seen or mi[0] in later:
                        self.n_dup += 1
                        continue
                    if len(mi) == 1:
                        mi = None  # previously seen duplicate at another depth; compute full

                nc = int(buf['out_nc'].value)
                W = max((nc + 63) >> 6, 1)

                # 3. Fused typer init + target pair check + child_affected_rels in C
                npairs = int(c_probe(
                    N, nc, W,
                    cls_out_p, q0_cls_p, mo_out_p, fa_out_p,
                    nor_out_p, n_p, a, b,
                    check_target, tk, tu, tv, taa,
                    topo_p, tpos_p, anc_p, desc_p,
                    out_ab_k_ref, out_ab_u_ref, out_ab_v_ref, out_ab_a_ref,
                    aff_p_p, out_naff_ref,
                    pa_p, pb_p, pkind_p, pu_p, pv_p, paa_p,
                ))
                if npairs == -3:
                    continue
                if npairs < 0:
                    if npairs == -1:
                        continue
                    raise MemoryError('ped_probe_typer_affected failed')
                if not check_target:
                    ab_k = int(buf['out_ab_kind'].value)
                    if ab_k > 0:
                        ab_raw = type_code_fast(int(buf['out_ab_u'].value),
                                                int(buf['out_ab_v'].value),
                                                int(buf['out_ab_aa'].value))
                    elif ab_k < 0:
                        ab_raw = _CX
                    else:
                        ab_raw = _UN
                    if M.mapped(ab_raw) != code:
                        continue

                # 4. Validate all affected pairs BEFORE copying st.rel or allocating Partition
                found_t = False
                rejected = False
                parsed = []
                if npairs > 0:
                    pa_l = pa_buf[:npairs].tolist()
                    pb_l = pb_buf[:npairs].tolist()
                    pk_l = pkind_buf[:npairs].tolist()
                    pu_l = pu_buf[:npairs].tolist()
                    pv_l = pv_buf[:npairs].tolist()
                    paa_l = paa_buf[:npairs].tolist()
                    for idx in range(npairs):
                        pa_i = pa_l[idx]
                        pb_i = pb_l[idx]
                        k = (pa_i, pb_i)
                        if k == key_t:
                            found_t = True
                        kv = pk_l[idx]
                        if kv > 0:
                            raw = type_code_fast(pu_l[idx], pv_l[idx], paa_l[idx])
                        elif kv < 0:
                            raw = _CX
                        else:
                            raw = _UN
                        mc = mapped_cid.get(raw)
                        if mc is None:
                            mc = M.mapped_cid(raw)
                        m_new, cid_new = mc
                        if m_new == _CX and k not in root_cx:
                            rejected = True
                            break
                        u = unc_index.get(k)
                        if u is not None:
                            if u < t:
                                d_kind, d_c = decided[u]
                                if d_kind == 'd':
                                    if m_new in cand_set[u]:
                                        rejected = True
                                        break
                                elif m_new != d_c:
                                    rejected = True
                                    break
                            elif u == t and m_new != code:
                                rejected = True
                                break
                        parsed.append((pa_i, pb_i, k, raw, cid_new))
                if rejected or not found_t:
                    continue

                # 5. Mirror groups + canonical key directly on scratch (skip alloc on ~81% dups!)
                fresh_mirror = mi is None
                if fresh_mirror:
                    rc_m = c_mgrp(
                        n_p, S_slots, nc,
                        cls_out_p, mo_out_p, fa_out_p, qrow_out_p, qpin_out_p, sex_p, nor_out_p,
                        cg_p, pg_p, out_ng_ref,
                    )
                    if rc_m != 0:
                        raise MemoryError('ped_mirror_groups failed')
                    ng = int(buf['out_ng'].value)
                    if ng == 0:
                        ckey = cls_buf[:N].astype('>i4').tobytes()
                    else:
                        rc_c = c_canon(
                            n_p, S_slots, nc,
                            mo_out_p, fa_out_p, nor_out_p,
                            None, n_p, cg_p, ng, flip_p, rgs_p,
                        )
                        if rc_c != 0:
                            raise MemoryError('ped_canonical_flip failed')
                        ckey = rgs_buf[:N].tobytes()
                    if ckey in seen or ckey in later:
                        self.n_dup += 1
                        ccache[ek] = (ckey,)
                        continue
                    # Surviving state: compute stabilizer multiplicity directly from scratch cg_p
                    if ng < 2:
                        log_stab = 0.0
                    else:
                        log_stab = stab_cache.get(ckey)
                        if log_stab is None:
                            rc_mu = c_mult(
                                n_p, S_slots, nc,
                                mo_out_p, fa_out_p, nor_out_p,
                                cg_p, ng, Sl.MAX_EXACT_GROUPS,
                                out_mult_ref, out_ov_ref,
                            )
                            if rc_mu != 0:
                                raise MemoryError('ped_multiplicity failed')
                            if not buf['out_ov'].value:
                                m_val = int(buf['out_mult'].value)
                                log_stab = max(ng * math.log(2.0) - math.log(m_val), 0.0)
                                stab_cache[ckey] = log_stab
                    compact = (buf['cg'][:nc].copy(), ng) if ng else (None, 0)
                    group = buf['pg'][:nc].astype(np.int64)
                    ccache[ek] = (ckey, compact, ng, group)
                    n_groups = ng
                else:
                    ckey, compact, n_groups, group = mi
                    log_stab = 0.0 if n_groups < 2 else stab_cache.get(ckey)

                # 6. Surviving state (~8%): materialize Partition + Quotient and score!
                naff = int(buf['out_naff'].value)
                aff_people = aff_buf[:naff].tolist()
                P2 = base._materialize_from_scratch(buf, nc)
                q2 = P2._q
                if log_stab is None:
                    cg_arr = compact[0] if isinstance(compact, tuple) else None
                    log_stab = _log_stabilizer(M, P2, n_groups, ckey, cg=cg_arr)

                rel = dict(st.rel)
                E = st.E
                X = st.X
                for pa_i, pb_i, k, raw, cid_new in parsed:
                    drow = delta_rows[pa_i * n_p + pb_i]
                    old = rel.get(k)
                    if old is not None:
                        omc = mapped_cid.get(old)
                        if omc is None:
                            omc = M.mapped_cid(old)
                        ov = drow[omc[1]]
                        if ov is None:
                            ov = M.delta_by_idx(pa_i, pb_i, omc[1])
                        E -= ov
                    rel[k] = raw
                    nv = drow[cid_new]
                    if nv is None:
                        nv = M.delta_by_idx(pa_i, pb_i, cid_new)
                    E += nv
                    if ev is not None and old != raw:
                        X += M.extra(k, raw) - (M.extra(k, old) if old is not None else 0.0)

                new_comps = _components(rel, aff_people)
                ages = {c: v for c, v in st.ages.items()
                        if not any(c & nc_ for nc_ in new_comps)}
                for comp in new_comps:
                    ages[comp] = M.age_component(q2, comp, group)
                nst = _State(P=P2, depth=next_depth, rel=rel, E=E, G=next_G, ages=ages,
                             n_groups=n_groups, decided=next_decided, key=ckey,
                             masks=compact, n_gen=next_n_gen, X=X, log_stab=log_stab)
                nst.score = nst.E + nst.G + nst.A + nst.X
                self.finish(nst)
                seen.add(ckey)
                out.append(nst)
        return out


# ---- results -------------------------------------------------------------------------------

@dataclass
class Hypothesis:
    """A kept pedigree of a block.

    partition   slots.Partition on the block's people (`BlockResult.reps`; one mirror image)
    log_score   unnormalized log posterior; p its normalized probability among the kept
    evidence, structure, ages   the three terms of the score (module notes)
    generators  number of generators asserted
    types       {(a, b): type-space code} of every related pair of people (a < b, from a's
                view; 'UN' pairs are omitted)
    pair_terms  {(a, b): the pair's composite genetic term under this pedigree, minus its
                term under the block's skeleton} for the pairs where they differ (a < b,
                local indices); `evidence` is their sum.  The term is the tempered layer-1
                log likelihood relative to the pair's distant term (or the absent-pair
                term), as `evidence` has always combined them
    extra       the optional factors beyond the composite score (the multi-way terms,
                weighted; 0 without them)
    ids         the ids of the block's people, in local order (`BlockResult.ids`)
    external, covered   set only by an external genetic scorer (`scorers.rescore_genetic`):
                its log likelihood of this pedigree and the pairs it covers; `log_score` then
                has the composite terms of those pairs replaced by `external`

    The score in parts: `log_score` = `structure` + `ages` + `genetic()` + `extra` (the
    constants of the skeleton's own terms aside; they are the same for every pedigree of the
    block), with `genetic(covered)` replaced by `external` under an external scorer.  `parts`
    returns them as a `ScoreParts`.
    """
    partition: object
    log_score: float
    p: float
    evidence: float
    structure: float
    ages: float
    generators: int
    types: dict
    pair_terms: dict = None
    extra: float = 0.0
    ids: tuple = None

    def genetic(self, covered=None):
        """The composite genetic term: the sum of `pair_terms` over the pairs `covered` (a
        set of (a, b) with a < b; default every pair)."""
        pt = self.pair_terms or {}
        if covered is None:
            return float(sum(pt.values()))
        return float(sum(v for k, v in pt.items() if k in covered))


@dataclass
class BlockResult:
    r"""Layer-3 output for one block.

    block       block id;  reps the people (rows) of its partition, in order
    hypotheses  kept pedigrees, most probable first
    residual    estimated mass outside the kept pedigrees (fraction of the total)
    approximate True when a limit (beam, max_expand, time) was hit
    pair_post   {layer-1 row: (K,) probabilities over `PairResult.codes`, in the row's
                orientation} for every listed pair inside the block: the marginal over the
                kept pedigrees, with the residual mass r described by the layer-1 posterior,
                $(1 - r)\,P_{\text{kept}} + r\,P_{\text{layer 1}}$ (a block whose search
                ran out falls back toward layer 1, and no type has probability 0)
    pair_post_kept   the same over the kept pedigrees only
    unlisted    {(a, b): {code: p}} for pairs with no row that some kept pedigree relates
    stats       search counts: n_people, n_uncertain, expanded, generated, deduplicated,
                complete, kept, pruned_beam, seconds
    ids         the ids of the people, in the order of `reps` and of the partitions' people
                (the individuals' ids where the pair table has them, else the row as
                '#row'); `Hypothesis.key` sorts by them
    scorer      which genetic scorer produced the weights: 'composite' (default) or the
                name of an external scorer (`scorers.rescore_genetic`)
    """
    block: int
    reps: np.ndarray
    hypotheses: list
    residual: float
    approximate: bool
    pair_post: dict
    unlisted: dict
    stats: dict
    pair_post_kept: dict = None
    ids: tuple = None

    @property
    def n_pedigrees(self):
        return len(self.hypotheses)

    @property
    def entropy(self):
        p = np.array([h.p for h in self.hypotheses])
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())


def _split(scores, residual_lse, delta):
    """(indices of the kept scores, best first; log of their total mass; residual) for a list
    of log scores: those within `delta` of the best are kept, the others and the discarded
    mass `residual_lse` (log) make the residual, a fraction of the total."""
    best = max(scores)
    kept = sorted([i for i, x in enumerate(scores) if x >= best - delta],
                  key=lambda i: -scores[i])
    dropped = [x for x in scores if x < best - delta]
    lse_kept = _lse1d([scores[i] for i in kept])
    lse_out = _lse1d([residual_lse] + dropped) if (dropped or
                                                   residual_lse > -np.inf) \
        else -np.inf
    residual = float(math.exp(lse_out - np.logaddexp(lse_kept, lse_out))) \
        if lse_out > -np.inf else 0.0
    return kept, lse_kept, residual


def _assemble(M, completes, residual_lse, approximate, stats, delta):
    """BlockResult from complete states."""
    kept, lse_kept, residual = _split([s.score for s in completes], residual_lse, delta)
    hyps = []
    for i in kept:
        s = completes[i]
        p = math.exp(s.score - lse_kept)
        types = {}
        for k, raw in s.rel.items():
            m = M.mapped(raw)
            if m != _UN:
                types[k] = m
        h = Hypothesis(partition=s.P, log_score=s.score, p=p, evidence=s.E,
                       structure=s.G, ages=s.A, generators=s.n_gen, types=types,
                       pair_terms=M.pair_terms(s.rel),
                       extra=getattr(s, 'X', 0.0) + getattr(s, 'W', 0.0),
                       ids=M.ids)
        h._rel = s.rel
        hyps.append(h)
    br = _block_result(M, hyps, residual, approximate, stats)
    br._model = M
    return br


def _block_result(M, hyps, residual, approximate, stats):
    """BlockResult from the kept hypotheses (with their probabilities `p`) and the residual:
    the pair marginals over them (`pair_post`, `pair_post_kept`, `unlisted`)."""
    K = len(M.codes)
    acc = {key: np.zeros(K) for key in M.rows_of}
    unl = {}
    for h in hyps:
        p, types = h.p, h.types
        for key in M.rows_of:
            m = types.get(key, _UN)
            if m in (_UN, _CX):
                acc[key][M.dist_idx] += p * M.Dpost[key]
            else:
                acc[key][M.col[m]] += p
        for k, m in types.items():
            if k not in M.rows_of:
                d = unl.setdefault(k, {})
                d[m] = d.get(m, 0.0) + p
    kept_post, pair_post = {}, {}
    for key, rs in M.rows_of.items():
        for r in rs:
            kp = acc[key] if M.first_lower[r] else acc[key][M.rev_idx]
            kept_post[r] = kp
            pair_post[r] = (1.0 - residual) * kp + residual * M.res.post[r]
    stats = dict(stats, kept=len(hyps))
    return BlockResult(block=M.block, reps=M.reps, hypotheses=hyps, residual=residual,
                       approximate=approximate, pair_post=pair_post, unlisted=unl,
                       stats=stats, pair_post_kept=kept_post, ids=M.ids)


def _block_rows(L2, res):
    """{block: [layer-1 rows with both people in the block]}."""
    pd = res.data
    rep = L2.rep
    b1 = L2.block_of[rep[pd.row1]]
    b2 = L2.block_of[rep[pd.row2]]
    ok = np.flatnonzero((b1 == b2) & (b1 >= 0) & (rep[pd.row1] != rep[pd.row2]))
    out = {}
    for r, b in zip(ok.tolist(), b1[ok].tolist()):
        out.setdefault(b, []).append(r)
    return out


def _greedy_seed(S_, root, U):
    """One fast greedy DFS dive from `root` to depth `U`, picking the highest-bound child at
    each depth, to initialize `best` with a genuine complete hypothesis score."""
    cur = root
    while cur.depth < U:
        states, pend = S_.expand(cur)
        best_c = states[0]
        if pend:
            pend.sort(key=lambda p: -p.bound)
            for p in pend:
                if p.bound <= best_c.bound:
                    break
                for c in S_.expand_code(cur, p.code):
                    if c.bound > best_c.bound:
                        best_c = c
        cur = best_c
    return cur


def search_block(L2, res, b, *, rows=None, delta=DEFAULT_DELTA, beam=DEFAULT_BEAM,
                 eps_cand=DEFAULT_EPS_CAND, cand_floor=CAND_FLOOR, temperature=1.0,
                 max_expand=DEFAULT_MAX_EXPAND, max_work=DEFAULT_MAX_WORK, time_limit=None,
                 birth_year_sd=None, implied_gain=False, depth=Sl.DEFAULT_DEPTH,
                 min_gap=Sl.DEFAULT_MIN_GAP):
    """Best-first search of block b (module notes).  Returns a `BlockResult`.

    rows        the layer-1 rows inside the block (default: found from L2)
    delta       keep pedigrees within this log ratio of the best (default log 1000); inf
                keeps every complete pedigree
    beam        at most this many states expanded per depth (None: no limit)
    eps_cand    candidate types of an uncertain pair hold 1 - eps_cand of its layer-1 mass
                (0: every explicit type with positive mass)
    temperature T of section 2.5 (default 1)
    max_expand, max_work, time_limit   overall limits (the block is then flagged approximate);
                `max_work` bounds exact integer work `generated + n_age_misses`
    implied_gain  a wider residual estimate that also counts, for a pair decided distant, the
                mass of a type outside its candidates (reachable only by implication; the
                bound always credits it)
    """
    t0 = time.perf_counter()
    if rows is None:
        rows = _block_rows(L2, res).get(b, [])
    stop = delta
    M = _Model(L2, res, b, rows, temperature=temperature, eps_cand=eps_cand,
               cand_floor=cand_floor, depth=depth, min_gap=min_gap,
               birth_year_sd=birth_year_sd, implied_gain=implied_gain)
    S_ = _Search(M)
    root = S_.finish(S_.root())
    U = len(M.unc)
    stats = {'n_people': M.n, 'n_uncertain': U, 'expanded': 0, 'applied': 0, 'generated': 1,
             'n_age_misses': 0, 'work': 0, 'deduplicated': 0, 'complete': 0, 'pruned_beam': 0,
             'hit_max_expand': False, 'hit_max_work': False, 'hit_time_limit': False,
             'stop_reason': 'exact'}
    heap = [(-root.bound, 0, root)]
    counter = itertools.count(1)
    completes = []
    seed = _greedy_seed(S_, root, U) if (U > 0 and not math.isinf(stop)) else None
    best = seed.score if seed is not None else -np.inf
    # Discard pruned states immediately once a complete hypothesis is guaranteed (by `_greedy_seed`
    # or once `completes` is non-empty); otherwise track only the single highest-score fallback.
    need_left = seed is None
    best_left = None
    if not need_left:
        root = None
    seen = [set() for _ in range(U + 1)]
    seen[0].add(heap[0][2].key)
    S_.seen = seen
    expanded = [0] * (U + 1)
    out_mass = []
    approximate = False
    beam = None if beam is None else int(beam)
    max_expand = None if max_expand is None else int(max_expand)
    max_work = None if max_work is None else int(max_work)
    stopped = False
    while heap:
        nb, _, st = heapq.heappop(heap)
        if -nb < best - stop:
            out_mass.append(min(st.mass, st.bound))
            if need_left and (best_left is None or st.score > best_left.score):
                best_left = st
            stopped = True
            break
        if isinstance(st, _Pending):            # build the children of one candidate type
            hit_work = max_work is not None and (stats['generated'] + M.n_age_misses) >= max_work
            hit_time = (not hit_work) and (time_limit is not None and
                                           time.perf_counter() - t0 > time_limit)
            if hit_work or hit_time:
                out_mass.append(min(st.mass, st.bound))
                if need_left and (best_left is None or st.score > best_left.score):
                    best_left = st
                stats['hit_max_work'] = bool(hit_work)
                stats['hit_time_limit'] = bool(hit_time)
                approximate = True
                stopped = True
                break
            stats['applied'] += 1
            for c in S_.expand_code(st.parent, st.code):
                stats['generated'] += 1
                if c.key in seen[c.depth]:
                    stats['deduplicated'] += 1
                    continue
                seen[c.depth].add(c.key)
                if c.bound < best - stop:
                    out_mass.append(min(c.mass, c.bound))
                    if need_left and (best_left is None or c.score > best_left.score):
                        best_left = c
                    continue
                heapq.heappush(heap, (-c.bound, next(counter), c))
            continue
        if st.depth == U:
            completes.append(st)
            if need_left:
                need_left = False
                best_left = None
                root = None
            if st.score > best:
                best = st.score
                if not math.isinf(stop):
                    floor = best - stop
                    for cs in completes:
                        if cs.P is not None and cs.score < floor:
                            cs.P = None
                            cs.rel = None
                            cs.ages = None
                            cs.masks = None
            continue
        if beam is not None and expanded[st.depth] >= beam:
            out_mass.append(min(st.mass, st.bound))
            if need_left and (best_left is None or st.score > best_left.score):
                best_left = st
            stats['pruned_beam'] += 1
            approximate = True
            continue
        hit_work = max_work is not None and (stats['generated'] + M.n_age_misses) >= max_work
        hit_expand = (not hit_work) and (max_expand is not None and stats['expanded'] >= max_expand)
        hit_time = (not hit_work and not hit_expand) and (
            time_limit is not None and time.perf_counter() - t0 > time_limit)
        if hit_work or hit_expand or hit_time:
            out_mass.append(min(st.mass, st.bound))
            if need_left and (best_left is None or st.score > best_left.score):
                best_left = st
            stats['hit_max_work'] = bool(hit_work)
            stats['hit_max_expand'] = bool(hit_expand)
            stats['hit_time_limit'] = bool(hit_time)
            approximate = True
            stopped = True
            break
        expanded[st.depth] += 1
        stats['expanded'] += 1
        states, pend = S_.expand(st)
        for c in states:
            stats['generated'] += 1
            if c.key in seen[c.depth]:
                stats['deduplicated'] += 1
                continue
            seen[c.depth].add(c.key)
            if c.bound < best - stop:
                out_mass.append(min(c.mass, c.bound))
                if need_left and (best_left is None or c.score > best_left.score):
                    best_left = c
                continue
            heapq.heappush(heap, (-c.bound, next(counter), c))
        for p in pend:
            if p.bound < best - stop:
                out_mass.append(min(p.mass, p.bound))
                if need_left and (best_left is None or p.score > best_left.score):
                    best_left = p
                continue
            heapq.heappush(heap, (-p.bound, next(counter), p))
    st = states = pend = c = p = None
    if stopped:
        out_mass.extend(min(s.mass, s.bound) for _, _, s in heap)
        if need_left:
            for _, _, s in heap:
                if best_left is None or s.score > best_left.score:
                    best_left = s
    heap.clear()
    if seed is not None and seed.key not in {s.key for s in completes}:
        # the seed set the pruning floor (`best`), so it is kept even when the search stopped
        # early (beam, max_expand, time_limit) before reaching it again
        completes.append(seed)
    if not completes:                     # complete the best state left with distant choices
        st = best_left if best_left is not None else root
        best_left = None
        if isinstance(st, _Pending):
            st = st.parent
        while st.depth < U:
            st = S_.expand(st)[0][0]          # the implied or the distant child
        completes.append(st)
        approximate = True
    best_left = None
    root = None
    stats['complete'] = len(completes)
    stats['image_cut'] = S_.image_cut
    stats['deduplicated'] += S_.n_dup
    stats['n_age_misses'] = int(M.n_age_misses)
    stats['work'] = int(stats['generated'] + M.n_age_misses)
    approximate |= S_.image_cut
    if stats['hit_max_work']:
        stats['stop_reason'] = 'max_work'
    elif stats['hit_max_expand']:
        stats['stop_reason'] = 'max_expand'
    elif stats['hit_time_limit']:
        stats['stop_reason'] = 'time_limit'
    elif stats['pruned_beam'] > 0:
        stats['stop_reason'] = 'beam'
    elif S_.image_cut:
        stats['stop_reason'] = 'image_cut'
    elif approximate:
        stats['stop_reason'] = 'fallback'
    else:
        stats['stop_reason'] = 'exact'
    S_.ccache.clear()
    S_.seen = None
    seen.clear()
    lse = _lse1d(out_mass) if out_mass else -np.inf
    stats['seconds'] = time.perf_counter() - t0
    return _assemble(M, completes, lse, approximate, stats, delta)


# ---- the whole cohort ----------------------------------------------------------------------

def _temper_posterior(P, temperature):
    """Row-wise log-temperature scaling $P^{(T)}_{rc} \\propto P_{rc}^{1/T}$ ($T > 0$)."""
    T_ = float(temperature)
    if T_ <= 0.0:
        raise ValueError('temperature must be positive')
    P = np.asarray(P, float)
    if T_ == 1.0 or P.size == 0:
        return P
    with np.errstate(divide='ignore'):
        lp = np.where(P > 0.0, np.log(P) / T_, -np.inf)
    lse = special.logsumexp(lp, axis=-1, keepdims=True)
    ok = np.isfinite(lse)
    out = np.where(ok, np.exp(lp - np.where(ok, lse, 0.0)), P)
    return out


def blend_posterior(P3, P1, eps=DEFAULT_PAIRWISE_WEIGHT, *, temperature=1.0):
    """The blended pair posterior (1 - eps) P3^(1/T) + eps P1 (module notes, PED-A2): P3 the
    layer-3 marginals, P1 the layer-1 posterior, eps a scalar or per-row (m,) array in [0, 1]
    (0: P3 unchanged), temperature T > 0 (default 1.0)."""
    P3 = _temper_posterior(P3, temperature)
    if np.ndim(eps) == 0:
        eps = float(eps)
        if not 0.0 <= eps <= 1.0:
            raise ValueError('the pairwise weight must be in [0, 1]')
        if eps == 0.0:
            return P3
        return (1.0 - eps) * P3 + eps * np.asarray(P1, float)
    w = np.asarray(eps, float)
    if w.ndim != 1 or w.shape[0] != P3.shape[0]:
        raise ValueError('per-row pairwise weights must have shape (%d,)' % P3.shape[0])
    if (w < 0.0).any() or (w > 1.0).any():
        raise ValueError('the pairwise weight must be in [0, 1]')
    return (1.0 - w[:, None]) * P3 + w[:, None] * np.asarray(P1, float)


@dataclass
class Layer3:
    """Output of `infer_pedigrees` (and of the default layer 3,
    `multiway.infer_pedigrees`).

    blocks      {block id: BlockResult} for the searched blocks
    post        (m, K) pair posteriors over `PairResult.codes`: the pedigree marginals for
                the rows inside a searched block, the layer-1 values elsewhere
    searched    (m,) bool, rows whose value is a pedigree marginal
    params      the search settings
    """
    blocks: dict
    post: np.ndarray
    searched: np.ndarray
    params: dict
    _res: object = field(repr=False, default=None)
    _L2: object = field(repr=False, default=None)

    def blocks_table(self):
        """The schema table 'blocks' (residual, approximate) over the searched blocks."""
        ids = sorted(self.blocks)
        return S.validate_table('blocks', {
            'block': np.array(ids, dtype=np.int64),
            'residual': np.array([min(self.blocks[b].residual, 1.0) for b in ids]),
            'approximate': np.array([self.blocks[b].approximate for b in ids], dtype=bool)})

    def components_table(self):
        """The schema table 'components' with n_pedigrees and entropy filled in."""
        t = self._L2.components_table()
        npd = t['n_pedigrees'].copy()
        ent = t['entropy'].copy()
        pos = {int(b): q for q, b in enumerate(t['block'].tolist())}
        for b, br in self.blocks.items():
            npd[pos[b]] = br.n_pedigrees
            ent[pos[b]] = br.entropy
        t = dict(t, n_pedigrees=npd, entropy=ent)
        return S.validate_table('components', t)

    def pairwise_weights(self, pairwise_weight=DEFAULT_PAIRWISE_WEIGHT, *,
                         pairwise_weight_block=None, pairwise_weight_window=None,
                         stratified=False):
        """Resolve pairwise blending weight(s): returns a scalar float in uniform mode (default,
        backward-compatible) or a (m,) per-row array in source-stratified mode (`stratified=True`
        or either `pairwise_weight_block` / `pairwise_weight_window` provided)."""
        if stratified or pairwise_weight_block is not None or pairwise_weight_window is not None:
            eb = (DEFAULT_PAIRWISE_WEIGHT_BLOCK if pairwise_weight_block is None
                  else float(pairwise_weight_block))
            ew = (DEFAULT_PAIRWISE_WEIGHT_WINDOW if pairwise_weight_window is None
                  else float(pairwise_weight_window))
            if not (0.0 <= eb <= 1.0 and 0.0 <= ew <= 1.0):
                raise ValueError('the pairwise weight must be in [0, 1]')
            m = self.post.shape[0]
            method = getattr(self, 'method', None)
            if method is not None:
                # DenseLayer3.method codes: 0=layer1, 1=block, 2=window, 3=fallback
                w = np.ones(m, dtype=float)
                w[method == 1] = eb
                w[method == 2] = ew
                return w
            w = np.ones(m, dtype=float)
            w[np.asarray(self.searched, dtype=bool)] = eb
            return w
        w = DEFAULT_PAIRWISE_WEIGHT if pairwise_weight is None else float(pairwise_weight)
        if not 0.0 <= w <= 1.0:
            raise ValueError('the pairwise weight must be in [0, 1]')
        return w

    def blended_post(self, eps=DEFAULT_PAIRWISE_WEIGHT, *, pairwise_weight_block=None,
                     pairwise_weight_window=None, stratified=False, temperature=1.0):
        """(m, K) the reported pair posteriors: `blend_posterior` of `post` and layer 1."""
        w = self.pairwise_weights(eps, pairwise_weight_block=pairwise_weight_block,
                                  pairwise_weight_window=pairwise_weight_window,
                                  stratified=stratified)
        return blend_posterior(self.post, self._res.post, w, temperature=temperature)

    def pairs_table(self, min_p=0.01, pairwise_weight=DEFAULT_PAIRWISE_WEIGHT, *,
                    pairwise_weight_block=None, pairwise_weight_window=None,
                    stratified=False, temperature=1.0, validate=True):
        """The schema 'pairs' table: `p` the reported (blended) marginal, `p_layer3` the
        pure pedigree marginal, `p_pairwise` layer 1.  `pairwise_weight` 0 reports the pure layer-3
        marginal as `p`.  Supports source-stratified weights (`stratified=True`,
        `pairwise_weight_block`, `pairwise_weight_window`) and post-hoc `temperature`.  Rows
        are the types with at least `min_p` in layer 3 or layer 1, and one 'other' row per pair."""
        res = self._res
        P3, P1 = self.post, res.post
        P = self.blended_post(pairwise_weight, pairwise_weight_block=pairwise_weight_block,
                              pairwise_weight_window=pairwise_weight_window,
                              stratified=stratified, temperature=temperature)
        keep = (P3 >= min_p) | (P1 >= min_p)
        r, c = np.nonzero(keep)
        m = P.shape[0]

        def col(X):
            rest = 1.0 - np.bincount(r, weights=X[r, c], minlength=m)
            return np.r_[X[r, c], np.maximum(rest, 0.0)]
        rr = np.r_[r, np.arange(m, dtype=np.int64)]
        c_all = np.r_[c.astype(np.int64), np.full(m, len(res.codes), dtype=np.int64)]
        order = np.lexsort((c_all, rr))
        rr_o = rr[order]
        c_o = c_all[order]
        del rr, c_all
        codes_arr = np.array(list(res.codes) + [S.OTHER], dtype=str)
        d = res.data
        t = {'id1': d.id1[rr_o], 'id2': d.id2[rr_o], 'type': codes_arr[c_o],
             'orientation': np.full(order.size, '', dtype='<U1'),
             'p': np.clip(col(P)[order], 0, 1),
             'p_layer3': np.clip(col(P3)[order], 0, 1),
             'p_pairwise': np.clip(col(P1)[order], 0, 1)}
        del P, rr_o, c_o, order
        return S.validate_table('pairs', t) if validate else t

    def summary(self):
        """Aggregate statistics of the search (no individual-level values)."""
        br = list(self.blocks.values())
        if not br:
            return {'n_blocks': 0}
        sec = np.array([b.stats['seconds'] for b in br])
        exp = np.array([b.stats['expanded'] for b in br])
        wrk = np.array([b.stats.get('work', 0) for b in br])
        res_ = np.array([b.residual for b in br])
        nped = np.array([b.n_pedigrees for b in br])

        def q(x):
            return {str(k): float(np.quantile(x, k)) for k in (0.5, 0.9, 0.99, 1.0)}
        return {'n_blocks': len(br), 'seconds_total': float(sec.sum()),
                'seconds': q(sec), 'expanded': q(exp), 'work': q(wrk), 'residual': q(res_),
                'n_pedigrees': q(nped),
                'approximate': int(sum(b.approximate for b in br)),
                'hit_max_expand': int(sum(bool(b.stats.get('hit_max_expand', False)) for b in br)),
                'hit_max_work': int(sum(bool(b.stats.get('hit_max_work', False)) for b in br)),
                'hit_time_limit': int(sum(bool(b.stats.get('hit_time_limit', False)) for b in br)),
                'residual_over_1e-3': int((res_ > 1e-3).sum())}


def infer_pedigrees(L2, res, *, blocks=None, delta=DEFAULT_DELTA, beam=DEFAULT_BEAM,
                    eps_cand=DEFAULT_EPS_CAND, cand_floor=CAND_FLOOR, temperature=1.0,
                    max_expand=DEFAULT_MAX_EXPAND, max_work=DEFAULT_MAX_WORK, time_limit=None,
                    max_people=None, birth_year_sd=None, verbose=False):
    """Layer 3 over the blocks of layer 2 (module notes).

    L2          skeleton.Layer2;  res  the pairs.PairResult it was built from
    blocks      block ids to search (default every block with an uncertain pair, or with a
                listed pair inside it)
    max_people  skip blocks with more people (they keep layer-1 values; default no limit)
    Other arguments as `search_block`.  Returns `Layer3`.
    """
    rows_by = _block_rows(L2, res)
    if blocks is None:
        blocks = [b.block for b in L2.blocks if b.uncertain.size or rows_by.get(b.block)]
    post = res.post.copy()
    searched = np.zeros(post.shape[0], dtype=bool)
    out = {}
    for b in blocks:
        if max_people is not None and L2.blocks[b].reps.size > max_people:
            continue
        br = search_block(L2, res, b, rows=rows_by.get(b, []), delta=delta, beam=beam,
                          eps_cand=eps_cand, cand_floor=cand_floor, temperature=temperature,
                          max_expand=max_expand, max_work=max_work, time_limit=time_limit,
                          birth_year_sd=birth_year_sd)
        br.__dict__.pop('_model', None)    # the scoring model holds L2, res and caches
        out[b] = br
        for r, p in br.pair_post.items():
            post[r] = p
            searched[r] = True
        if verbose:
            print('block %d: %d people, %d uncertain, %d expanded, %d kept, residual %.2g, '
                  '%.2fs' % (b, br.stats['n_people'], br.stats['n_uncertain'],
                             br.stats['expanded'], br.n_pedigrees, br.residual,
                             br.stats['seconds']), flush=True)
    return Layer3(blocks=out, post=post, searched=searched,
                  params={'delta': delta, 'beam': beam, 'eps_cand': eps_cand,
                          'cand_floor': cand_floor, 'temperature': temperature,
                          'max_expand': max_expand, 'max_work': max_work,
                          'time_limit': time_limit, 'max_people': max_people},
                  _res=res, _L2=L2)
