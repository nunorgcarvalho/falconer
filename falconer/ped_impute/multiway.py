r"""Segment-level multi-way evidence for pedImpute's pedigrees (design sections 2.5 and 3.6;
tasks C2, C3 and the phase-term combination that followed them).

Layer 3 scores a pedigree hypothesis $H$ of a block by a product of pairwise likelihoods.
Pairs cannot see *where* on the genome, and on which haplotype, two relatives share with a
third person, and that is what tells a relative's side of the family and an aunt from a
grandparent.  This module adds three set-level terms to the score of each hypothesis.  All
three are read off $H$'s partition (`slots.Partition`) with the segments of the block's people
(`segments.SegmentIndex`), and all are ratios against a reference that does not depend on $H$,
so hypotheses are compared on the same data.

**Sides (phased segments).**  For a focal person $i$, a relative $j$ is *sided* under $H$ when
every route from $i$ to their most recent common ancestors leaves $i$ through the same parent
(half-siblings, grandparents, aunts and uncles, cousins, a sampled parent; not full siblings,
descendants, nieces and nephews, double first cousins).  A sided relative shares with $i$ on
that parent's haplotype only.  Phasing gives each of $i$'s segments a haplotype index that is
arbitrary per chromosome and flipped by switch errors, so one relative alone says nothing
about sides, but two relatives say whether they are on the same haplotype.  Along each
chromosome a hidden state $z(x) \in \{0, 1\}$ (which index is the first side's haplotype) flips
at switch errors, a Poisson process of rate $\rho$ per cM.  The observations are runs of
sharing (intervals): between two runs $d$ cM apart the state stays with probability
$(1 + e^{-2\rho d})/2$; inside a run it stays (a factor $e^{-\rho \ell}$ for a run of
length $\ell$); where two runs of one relative abut (gap at most `overlap_tol_cm`) a change of
index is a point both runs show, weighted $\rho$ against the rate $b$ of the other causes of
a boundary (`_forward`; $b$ cancels from every comparison but against a segment error).  A
run of relative $j$ reports index $o = z \oplus g_j$ with probability $1 - \delta$ (only the
parts of $j$'s segments that no other candidate relative shares are observations: a
relative's descendant shares inside the relative's own sharing, and those copies would agree
whatever the pedigree) ($g_j \in \{0, 1\}$ the side of $j$ under $H$).  The term is

$$\log P(o_{\text{all sided}} \mid g) - \sum_j \log P(o_j),$$

the forward algorithm over all of $i$'s sided relatives' segments together, minus each
relative's own: the cross-relative information only.  It depends on the grouping alone, not
on which parent is which, so mirror images of unoriented couples score the same.  Every
hypothesis of a block is scored on the same relatives of $i$: those that some kept hypothesis
makes sided.  A hypothesis that leaves one of them unrelated (or beyond the types it
represents) does not say which side its sharing is on, and such a relative takes the side that
fits best (a profile over its side); one related to $i$ through both parents is independent of
the others' phase.  So the term never rewards relating: a distant relative through one parent
has its sharing on one haplotype too, and a hypothesis that calls it close gains nothing for
that; the term only costs hypotheses whose sides the phase contradicts.  (Summing a free
relative's side with probability one half each was tried: it charges every hypothesis
$\log 2$ per relative it leaves unrelated, which in simulated blocks moved mass to pedigrees
that over-relate distant relatives through one parent.)  The single-relative part ($j$'s
segments all on one haplotype of $i$ or not) is the `hapseq` term below.

**Overlap test (Bonsai; phased or not).**  Two relatives $j$, $k$ on the same side of $i$
whose lines are disjoint (no most recent common ancestor of $(i, j)$ is an ancestor of, or the
same as, one of $(i, k)$: for example through $i$'s maternal grandmother and maternal
grandfather) can never share with $i$ at the same place, since at every locus $i$'s haplotype
from that parent came through one line only.  An overlap of their sharing longer than
`overlap_tol_cm` under such an $H$ costs $\log \varepsilon_{\text{ov}}$ (caller error and
sharing through other lines).  With phase, two relatives that share with $i$ at one place on
$i$'s two different haplotypes are on different sides, and an $H$ that puts them on one side
(with nested lines) costs the same.  The term is conservative: nothing is credited when no overlap
is seen.

**Sibships (CREST, DRUID).**  For a relative $X$ of a full sibship $S$ of $k \ge 2$ members of
the skeleton, with the same type $R$ to every member, the statistic (`sibship_psi`)

$$\psi = \frac{\sum_{s < s'} |C_s \cap C_{s'}|}{\sum_{s < s'} |C_s|\,|C_{s'}|}$$

($C_s$ the union of $X$'s segments with $s$, lengths as fractions of the genome) is the
inverse of how much of the sibship's parental genomes $X$'s sharing covers: about 1 for a
grandparent, half-sibling or niece, 1.5 for an aunt or uncle (IBD2 with the parent on a quarter
of the genome), 2 for every third-degree relative.  The term is
$\log f_{R,k}(\psi) - \log \bar f_{d(R),k}(\psi)$ with $f_{R,k}$ the sibship library's density
of $\log \psi$, a Student-t with `PSI_DF` degrees of freedom and the location and scale fitted
by simulation (`library_data/multiway_t*.json`) and $\bar f_{d,k}$ the equal mixture of
the library's types of degree $d$: it refines the type within a degree and never moves the
degree, which the pairs decide.  Types the library lacks, and degrees outside 2 and 3, score
0 (the mixture).  Sibships are those of the block's skeleton (fixed, so every hypothesis is
scored on the same groups); $k$ above the library's largest uses the largest (conservative).

**How the terms enter.**  Two ways (`infer_pedigrees` `mode`).  Mode 'search', inside the search:
`search.search_block` takes the block's `BlockEvidence` and adds the terms to the score of
every state, so the best-first search is guided by them and keeps the pedigrees within
`delta` of the best total score; a pedigree that only the segments favor is found however far
the pairs alone put it (`search` module notes, "Multi-way evidence", for the bound).  This
needs every term as a sum of units the search can update as it decides pairs: the side and
overlap terms per focal person (`side_value`, `overlap_focal`), the sibship term per sibship
and outside relative (`sibship_unit`), the single-relative terms per pair (`hapseq_pair`,
`hap_pair`); the whole-hypothesis methods (`terms`) are their sums.  The side term's
candidate relatives are fixed before the search from the search space
(`BlockEvidence.prepare_search`).  The default for now is the earlier way, mode 'rescore'
(the search's bound missed evidence that arrives by implication on pairs that are not
uncertain, so the search with the terms could stop short of the best pedigree; 'search' stays
available):
the pairwise search with a wider `search_delta`, each kept hypothesis re-scored by the terms
and those within `delta` of the new best kept (`rescore_block`, candidates from the kept
hypotheses, `BlockEvidence.prepare`), the residual carried over with the largest term of a
kept hypothesis added to the discarded mass; there a pedigree the pairwise search pruned
cannot be recovered.  `infer_pedigrees` returns a `search.Layer3` either way.

**One relative's phase (`hapseq`; phased input).**  The side term leaves out what one relative
says alone: whether its sharing lies on one haplotype of $i$ at all.  That tells a
half-sibling from a grandparent or an aunt or uncle and orients the pair, and `hapseq` reads
it in the side model itself.  From $i$'s view a relative $j$ of type $R$ is one of three:
*sided* (the index stays but for switch errors, rate $\rho$); $i$ is $j$'s *ancestor*
(a grandparent's sharing with a grandchild moves between the grandparent's two haplotypes at
the crossovers of the grandparent's own transmission: the index also changes at rate
$\lambda$ = `mosaic_per_cm`, 0.01 per cM on a Haldane map); or $i$ is a *sibling* of $j$'s
ancestor (an aunt or uncle: the index follows which of the sibling's haplotypes $j$ carries,
rate $\lambda$, but inside a run of sharing only half of those changes show, since the other
half end the run: $\rho + \lambda/2$ inside runs).  For each pair that $H$ calls a type $R$ of
degree 2 or 3 the term is

$$\log P(o_{i \leftarrow j} \mid R) + \log P(o_{j \leftarrow i} \mid R) - \log \bar P_{d(R)},$$

each factor the forward algorithm of one relative under the view $R$ gives that member
(`seq_loglik`), and $\bar P_d$ the equal mixture over the explicit types of degree $d$ (double
first cousins left out): as the sibship term, it refines the type within a degree.  For a
sided view the factor is exactly the marginal the side term subtracts.

**Haplotype scores (`hap`; PONDEROSA; task C3).**  The same single-relative evidence from a
summary.  For a pair $(i, j)$ the haplotype score of $i$ (`segments.hap_scores`) is the
fraction of the pair's sharing that lies on one haplotype of $i$, chromosome by chromosome,
IBD2 left out: near 1 when the sharing runs through one parent of $i$, about 0.6 or lower when
it moves between $i$'s haplotypes.  The term is $\log f_R(h_i, h_j) - \log \bar f_{d(R)}(h_i,
h_j)$ for each pair that $H$ calls a second- or third-degree type $R$ and that shares segments,
with $f_R$ from the haplotype library (`HapLibrary`, `library_data/hapscore_t*.json`:
histograms of $1 - h$ per type and member from designed-pedigree simulations, at a grid of
switch-error rates interpolated at `switch_per_cm`; the two scores independent given the type)
and $\bar f_d$ the equal mixture over the types of degree $d$.

**Combining the phase terms: each observation once.**  The phase observations of $i$ are
$O_i = (S_i, Q_i)$: each relative's own pattern $S_i$ (where along $i$'s chromosomes its
index changes) and how the relatives' indices line up $Q_i$, so

$$P(O_i \mid H) = P(S_i \mid H)\, P(Q_i \mid S_i, H).$$

The side term is the second factor in the side model (joint minus each relative's own), and
`hapseq` the first, in the same model and on the same runs, so their sum is the forward
algorithm over all of $i$'s relatives together: every observation enters once, and a switch
error of $i$, which moves the index of $i$'s sharing with every relative at once, enters once
(the joint holds one copy of $i$'s phase; `tests/api/test_ped_impute_hapscore.py` checks the
identity).  PONDEROSA's haplotype score (`hap`, task C3; `HapLibrary`, `segments.hap_scores`) is
the same first factor written in another model: per pair, from an empirical library, with the
pairs independent.  Added to the side term it counts again what the side model already holds
and treats correlated pairs as independent: $i$'s switch errors lower its scores with all
its relatives together, and a descendant's sharing lies inside its relative's.  With exact
phase the two agree; with switch errors the sum loses to the side term alone (simulated
cohorts, switch errors at 0.01 per cM: second-degree type within the degree 0.978 for side
plus `hap`, 0.991 for side alone, 0.997 for side plus `hapseq`).  So the default terms
(`DEFAULT_TERMS`) use `hapseq`, not `hap`; `hap` stays available as a term and for checks, and
should not be combined with `hapseq` (both are the single-relative factor).  `hapseq` alone
counts $i$'s switch errors once per relative too, so it belongs with the side term.  The
model assumes switch errors at a known constant rate and crossovers without interference;
caller errors enter only through $\delta$.  The rate must be the data's: with a rate below the
truth both single-relative terms read switch errors as crossovers and are overconfident, so
`infer_pedigrees` sets it itself (`resolve_switch_rate`): a user's value, else the estimate
from the cohort's parent-offspring pairs (`estimate_switch_rate`), else (fewer than
`MIN_PO_PAIRS` such pairs) `hap` and `hapseq` are off with a warning.

New terms follow the same pattern: a method of `BlockEvidence` added to `terms` and to TERMS,
which `rescore_block` uses unchanged.  For the search the term also needs its unit form: a
per-pair term (a function of one pair's type) is added to `search._Model.extra`; a set-level
term needs units and a bound in `search._Search` (`_update_units`, `credit`).

Public names: MultiwayParams, Multiway, BlockEvidence, SibshipLibrary, HapLibrary, Structure,
sibship_psi, log_psi, side_loglik, estimate_switch_rate, parent_offspring_pairs,
resolve_switch_rate, rescore_block, layer3_block, side_probabilities, infer_pedigrees,
sided_code, DEFAULT_SEARCH_DELTA, PSI_FLOOR, PSI_DF, MIN_PO_PAIRS, TERMS, DEFAULT_TERMS.
"""
import copy
import math
import os
import json
import time
import warnings
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
from scipy import special, stats

from . import search as Se
from . import segments as G
from . import slots as Sl
from . import types as T

__all__ = ['MultiwayParams', 'Multiway', 'BlockEvidence', 'SibshipLibrary', 'HapLibrary',
           'Structure',
           'sibship_psi', 'log_psi', 'side_loglik', 'estimate_switch_rate', 'rescore_block',
           'side_probabilities', 'layer3_block', 'infer_pedigrees', 'adaptive_search_delta',
           'parent_offspring_pairs',
           'resolve_switch_rate', 'sided_code', 'MIN_PO_PAIRS', 'DEFAULT_SEARCH_DELTA',
           'MAX_EXACT_FREE', 'PSI_FLOOR', 'PSI_DF', 'TERMS', 'DEFAULT_TERMS']

DEFAULT_SEARCH_DELTA = math.log(1e6)
PSI_FLOOR = 0.1             # psi is scored on log(max(psi, PSI_FLOOR))
PSI_DF = 8                  # degrees of freedom of the Student-t of log psi
MIN_PIECE_CM = 2.0          # shortest exclusive piece of a segment used as a phase observation
MAX_FREE = 10               # free relatives summed over in the side term (the most observed)
MAX_EXACT_FREE = 4          # components with <= this many free relatives use exact 2^k (PED-A4)
TERMS = ('side', 'overlap', 'sibship', 'hap', 'hapseq')
DEFAULT_TERMS = ('side', 'overlap', 'sibship', 'hapseq')     # module notes: not 'hap' with these
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'library_data')
_UN, _CX = T.UNRELATED, T.COMPLEX


@dataclass(frozen=True)
class MultiwayParams:
    """Settings of the multi-way terms (module notes).

    terms            which terms to add (subset of TERMS; default DEFAULT_TERMS: 'hap' and
                     'hapseq' are two forms of one factor, never both)
    seg_error        $\\delta$: probability that a segment reports the wrong haplotype index
                     (also covers sharing through another line)
    switch_per_cm    $\\rho$: switch errors per cM of the phasing (0: exact phase;
                     `estimate_switch_rate` reads it from parent-offspring pairs)
    min_side_cm      segments shorter than this are left out of the side and overlap terms
                     (background sharing through distant lines is mostly short)
    overlap_tol_cm   overlaps up to this long are not counted (caller boundary error)
    overlap_eps      $\\varepsilon_{\\text{ov}}$: probability of an overlap that the pedigree
                     forbids
    sib_degrees      degrees (to the sibship) at which the sibship term applies
    hap_degrees      degrees of the pairs the haplotype-score terms (`hap`, `hapseq`) apply to
    psi_sd_floor     added in quadrature to the library's scale of log psi
    mosaic_per_cm    $\\lambda$: rate per cM at which the haplotype index of a relative that is
                     not sided changes (`hapseq`): one meiosis, 0.01 on a Haldane map in cM
    """
    terms: tuple = DEFAULT_TERMS
    seg_error: float = 0.01
    switch_per_cm: float = 0.0
    min_side_cm: float = 5.0
    overlap_tol_cm: float = 1.0
    overlap_eps: float = 0.01
    sib_degrees: tuple = (2, 3)
    hap_degrees: tuple = (2, 3)
    psi_sd_floor: float = 0.01
    mosaic_per_cm: float = 0.01
    max_exact_free: int = MAX_EXACT_FREE


# ---- the sibship statistic and its library -----------------------------------------------------

def log_psi(psi):
    """The scale psi is scored on: log(max(psi, PSI_FLOOR))."""
    return np.log(np.maximum(psi, PSI_FLOOR))


def sibship_psi(covs, genome_cm):
    """(psi, mean pairwise fraction) of a relative's sharing with the members of a sibship
    (module notes).  `covs` are the coverages (disjoint interval sets, `SegmentIndex.coverage`)
    of the relative with each member; psi is NaN when no two members share with it."""
    m = np.array([G.length(c) for c in covs]) / genome_cm
    num = den = 0.0
    for a in range(len(covs)):
        if m[a] <= 0:
            continue
        for b in range(a + 1, len(covs)):
            if m[b] <= 0:
                continue
            num += G.length(G.intersect(covs[a], covs[b])) / genome_cm
            den += m[a] * m[b]
    psi = num / den if den > 0 else float('nan')
    return psi, float(m.mean()) if m.size else 0.0


class SibshipLibrary:
    """The fitted normals of psi per raw type (from a sibling's view) and sibship size."""

    def __init__(self, d):
        self.d = d
        self.min_cm = float(d['min_cm'])
        self.k_max = int(d['k_max'])
        self.genome_cm = float(d['genome_cm'])
        self.df = float(d.get('df', PSI_DF))
        self.types = {c: {int(k): (v['log_mean'], v['log_sd']) for k, v in e.items()}
                      for c, e in d['types'].items()}
        self.by_degree = {}
        for c in self.types:
            self.by_degree.setdefault(T.degree(c) if c in T.TYPES else
                                      _raw_degree(c), []).append(c)

    @classmethod
    def load(cls, min_cm=None, path=None):
        """The shipped library at threshold `min_cm` (the nearest one at or below it), or a
        file."""
        if path is None:
            have = sorted(float(f[len('multiway_t'):-5]) for f in os.listdir(DATA_DIR)
                          if f.startswith('multiway_t') and f.endswith('.json'))
            if not have:
                raise FileNotFoundError('no multiway library in %s' % DATA_DIR)
            t = 0.0 if min_cm is None else float(min_cm)
            below = [h for h in have if h <= t + 1e-9]
            t = below[-1] if below else have[0]
            path = os.path.join(DATA_DIR, 'multiway_t%g.json' % t)
        with open(path) as f:
            return cls(json.load(f))

    def logpdf(self, code, k, psi, sd_floor=0.0):
        """log density of log psi under the type (a Student-t with `df` degrees of freedom,
        the library's location and scale), or None when the library lacks the type."""
        e = self.types.get(code)
        if e is None:
            return None
        k = min(int(k), self.k_max)
        if k not in e:
            return None
        mu, sd = e[k]
        sd = math.hypot(sd, sd_floor)
        return float(stats.t.logpdf((float(log_psi(psi)) - mu) / sd, self.df) - math.log(sd))

    def term(self, code, k, psi, sd_floor=0.0):
        """log f_R(psi) - log of the equal mixture over the library's types of R's degree
        (0 when the library lacks R)."""
        lr = self.logpdf(code, k, psi, sd_floor)
        if lr is None:
            return 0.0
        d = _raw_degree(code)
        mix = [self.logpdf(c, k, psi, sd_floor) for c in self.by_degree.get(d, [])]
        mix = [x for x in mix if x is not None]
        return float(lr - (special.logsumexp(mix) - math.log(len(mix))))


class HapLibrary:
    """The haplotype-score densities of the types (module notes), from `library_data/hapscore_t*.json`.

    Per raw type (from the younger member's view as simulated: the first member x, the second y)
    and per switch-error rate on the library's grid, a histogram of $1 - h$ for x and for y over
    `edges`; log densities are interpolated linearly in the rate."""

    def __init__(self, d):
        self.d = d
        self.min_cm = float(d['min_cm'])
        self.edges = np.asarray(d['edges'], float)
        self.rho = np.asarray(d['rho'], float)
        w = np.diff(self.edges)
        self.types = {}
        for c, e in d['types'].items():
            self.types[c] = tuple(np.log(np.maximum(np.asarray(e[m], float), 1e-12) / w)
                                  for m in ('x', 'y'))        # (rates, bins)
        self._all = set(self.types) | {_reverse(c) for c in self.types}
        self.by_degree = {}
        for c in sorted(self._all):
            self.by_degree.setdefault(_raw_degree(c), []).append(c)

    @classmethod
    def load(cls, min_cm=None, path=None):
        """The shipped library at threshold `min_cm` (the nearest one at or below it), or a
        file."""
        if path is None:
            have = sorted(float(f[len('hapscore_t'):-5]) for f in os.listdir(DATA_DIR)
                          if f.startswith('hapscore_t') and f.endswith('.json'))
            if not have:
                raise FileNotFoundError('no haplotype-score library in %s' % DATA_DIR)
            t = 0.0 if min_cm is None else float(min_cm)
            below = [h for h in have if h <= t + 1e-9]
            t = below[-1] if below else have[0]
            path = os.path.join(DATA_DIR, 'hapscore_t%g.json' % t)
        with open(path) as f:
            return cls(json.load(f))

    def _dens(self, arr, u, rho):
        b = min(max(int(np.searchsorted(self.edges, u, 'right')) - 1, 0), arr.shape[1] - 1)
        r = float(np.clip(rho, self.rho[0], self.rho[-1]))
        k = min(max(int(np.searchsorted(self.rho, r, 'right')) - 1, 0), self.rho.size - 2) \
            if self.rho.size > 1 else 0
        if self.rho.size == 1:
            return float(arr[0, b])
        w = (r - self.rho[k]) / (self.rho[k + 1] - self.rho[k])
        return float((1 - w) * arr[k, b] + w * arr[k + 1, b])

    def logpdf(self, code, h_a, h_b, rho=0.0):
        """log density of the scores (h_a of the first person, h_b of the second, whose
        relationship is `code` from the first's view) under the type, or None when the library
        has neither the type nor its reverse."""
        if code in self.types:
            lx, ly = self.types[code]
            ua, ub = 1.0 - h_a, 1.0 - h_b
        elif _reverse(code) in self.types:
            lx, ly = self.types[_reverse(code)]
            ua, ub = 1.0 - h_b, 1.0 - h_a
        else:
            return None
        return self._dens(lx, ua, rho) + self._dens(ly, ub, rho)

    def term(self, code, h_a, h_b, rho=0.0):
        """log f_R(h_a, h_b) minus the log of the equal mixture over the library's types of R's
        degree (0 when the library lacks R)."""
        lr = self.logpdf(code, h_a, h_b, rho)
        if lr is None:
            return 0.0
        mix = [self.logpdf(c, h_a, h_b, rho) for c in self.by_degree.get(_raw_degree(code), [])]
        mix = [x for x in mix if x is not None]
        return float(lr - (special.logsumexp(mix) - math.log(len(mix))))


_subtract = G.subtract


def _raw_degree(code):
    u, v, a = T.parse_code(code)
    return T.degree_of_kinship(a * 0.5 ** (u + v + 1))


def _reverse(code):
    """The same relationship from the other person's view."""
    u, v, a = T.parse_code(code)
    return T.type_code(v, u, a)


def _view(u, a):
    """How the person u generations below the most recent common ancestors (a of them) sees
    the relative: 'sided' (through one parent: u >= 2, or u = 1 with one ancestor), 'ancestor'
    (the person is the ancestor, u = 0) or 'sibling' (the ancestors are the person's parents,
    u = 1 and a = 2: an aunt or uncle of the relative)."""
    if u == 0:
        return 'ancestor'
    return 'sibling' if (u == 1 and a == 2) else 'sided'


def sided_code(code):
    """Is a relative of raw type `code` (the first person's view, 'u{u}v{v}a{a}') sided:
    every route to the common ancestors leaves through one parent (`Structure.side`)?  True
    for u >= 1 with one common ancestor and u >= 2 with a couple; not for an ancestor (u = 0),
    full siblings and aunts or uncles (u = 1, a couple) or double relatives (a = 4)."""
    if code in (None, _UN, _CX):
        return False
    u, v, a = T.parse_code(code)
    return (a == 1 and u >= 1) or (a == 2 and u >= 2)


def _seq_types(d):
    """The explicit types of degree d that `hapseq` scores (double first cousins left out, as
    in the haplotype-score library): {code: (view of the first person, of the second)}."""
    out = {}
    for c in T.EXPLICIT_CODES:
        u, v, a = T.parse_code(c)
        if a <= 2 and T.degree(c) == d:
            out[c] = (_view(u, a), _view(v, a))
    return out


def _forward(start, end, O, same, seg_error, rate_gap, rate_in, boundary, tol):
    """log P(observations) of the side model on one chromosome, for each row of O (rows:
    groupings; O the index the hidden state must take at each observation, after the side of
    its relative).  Observations are intervals sorted by start; the hidden state (which index
    is the first side's haplotype) changes at rate `rate_gap` per cM between them and stays
    inside each (a factor exp(-rate_in * length)); between two pieces of one relative (`same`)
    that abut (gap at most `tol`) a change is a point the pieces show, weighted `rate_in`
    against `boundary` for no change (the rate of the other causes of a boundary).  Each piece
    reports the state with probability 1 - seg_error."""
    lib = G._seg_lib()
    if lib is not None:
        st_a = np.ascontiguousarray(start, dtype=np.float64)
        en_a = np.ascontiguousarray(end, dtype=np.float64)
        O_a = np.ascontiguousarray(O, dtype=np.int8)
        sm_a = np.ascontiguousarray(same, dtype=np.uint8)
        R, M = int(O_a.shape[0]), int(O_a.shape[1])
        out = np.empty(R, dtype=np.float64)
        rc = lib.ped_hmm_forward(
            R, M, st_a.ctypes.data, en_a.ctypes.data,
            O_a.ctypes.data, sm_a.ctypes.data,
            float(seg_error), float(rate_gap), float(rate_in),
            float(boundary), float(tol), out.ctypes.data,
        )
        if rc == 0:
            return out
    e = float(seg_error)
    le, l1 = math.log(e), math.log1p(-e)
    lb = math.log(boundary)
    lc = math.log(rate_in) if rate_in > 0 else -np.inf
    L0 = np.where(O == 0, l1, le)
    L1 = np.where(O == 1, l1, le)
    a0 = math.log(0.5) + L0[:, 0]
    a1 = math.log(0.5) + L1[:, 0]
    top = end[0]
    for q in range(1, start.size):
        gap = start[q] - top
        if same[q] and gap <= tol:
            ls, lf = lb, lc
        else:
            st_ = 0.5 * (1.0 + math.exp(-2.0 * rate_gap * max(gap, 0.0)))
            ls, lf = math.log(st_), (math.log1p(-st_) if st_ < 1 else -np.inf)
        a0, a1 = (np.logaddexp(a0 + ls, a1 + lf) + L0[:, q],
                  np.logaddexp(a1 + ls, a0 + lf) + L1[:, q])
        top = max(top, end[q])
    return np.logaddexp(a0, a1) - rate_in * float(np.sum(end - start))


# ---- the side model ----------------------------------------------------------------------------

def side_loglik(pos, obs, seg_error, switch_per_cm):
    """log P(observations) on one chromosome under the side model (module notes): `pos` the
    sorted positions (cM), `obs` the reported indices already XOR-ed with each relative's
    side.  Forward algorithm over the two hidden states, uniform at the start."""
    if len(pos) == 0:
        return 0.0
    e = float(seg_error)
    le, l1 = math.log(e), math.log1p(-e)
    # log alpha for z = 0, 1
    a0 = math.log(0.5) + (l1 if obs[0] == 0 else le)
    a1 = math.log(0.5) + (l1 if obs[0] == 1 else le)
    for q in range(1, len(pos)):
        d = pos[q] - pos[q - 1]
        if switch_per_cm > 0:
            st = 0.5 * (1.0 + math.exp(-2.0 * switch_per_cm * d))
            ls, lf = math.log(st), math.log1p(-st) if st < 1 else -np.inf
            b0 = np.logaddexp(a0 + ls, a1 + lf)
            b1 = np.logaddexp(a1 + ls, a0 + lf)
        else:
            b0, b1 = a0, a1
        o = obs[q]
        a0 = b0 + (l1 if o == 0 else le)
        a1 = b1 + (l1 if o == 1 else le)
    return float(np.logaddexp(a0, a1))


def estimate_switch_rate(index, pairs, min_cm=5.0, orient=False):
    """Switch errors per cM from (child, parent) id pairs: on each chromosome the child's
    segments with a parent all lie on one haplotype, so every change of the child's index
    between consecutive segments of length >= min_cm is a switch error (two for a switch
    inside a gap, counted once: a lower bound).  Returns (rate, changes, cM spanned).

    orient  the pairs are parent-offspring pairs of unknown direction: each is read from the
            member whose index changes less (the parent's index also changes at every
            crossover of the transmitted haplotype, about 0.01 per cM, above the child's
            switch rate at any rate of practical interest)"""
    ch = span = 0.0
    for c, p in pairs:
        views = [(c, p), (p, c)] if orient else [(c, p)]
        best = None
        for x, y in views:
            s = index.pair(x, y)
            if not s.n:
                continue
            ok = s.length_cm >= min_cm
            cc, st, en, h = s.chrom[ok], s.start[ok], s.end[ok], s.hap_x[ok]
            n_ch = n_sp = 0.0
            for k_ in np.unique(cc):
                k = cc == k_
                n_ch += int((np.diff(h[k]) != 0).sum())
                n_sp += float(en[k].max() - st[k].min())
            if best is None or n_ch < best[0]:
                best = (n_ch, n_sp)
        if best is not None:
            ch += best[0]
            span += best[1]
    return (ch / span if span > 0 else 0.0), int(ch), span


MIN_PO_PAIRS = 10           # parent-offspring pairs needed to estimate the switch rate
MIN_PO_POST = 0.9           # layer-1 probability of parent-offspring for a pair to be used


def parent_offspring_pairs(res, min_post=MIN_PO_POST):
    """Id pairs that are parent-offspring, direction unknown.  With the pair statistics of the
    `segments` profile (`res.data.stats` 'ibd1', 'ibd2'), a parent-offspring pair is one that
    shares nearly the whole genome on one haplotype and none on both (ibd1 >= 0.9, ibd2 <=
    0.05); this needs neither ages nor layer 1's prior, which can put no weight on parents
    (a cohort without birth years).  Otherwise, the pairs whose layer-1 posterior of the two
    parent-child types is at least `min_post`.  `res` is a `pairs.PairResult`."""
    st = res.data.stats
    if 'ibd1' in st and 'ibd2' in st:
        k = np.flatnonzero((st['ibd1'] >= 0.9) & (st['ibd2'] <= 0.05))
    else:
        cols = [res.codes.index(c) for c in ('u1v0a1', 'u0v1a1') if c in res.codes]
        if not cols:
            return []
        k = np.flatnonzero(res.post[:, cols].sum(axis=1) >= min_post)
    return [(res.data.id1[r], res.data.id2[r]) for r in k]


def resolve_switch_rate(mw, res, switch_per_cm='auto', *, min_pairs=MIN_PO_PAIRS,
                        min_post=MIN_PO_POST):
    """The cohort's `Multiway` with the phaser's switch rate set (module notes), and a dict
    of diagnostics.

    switch_per_cm   a number: used as given (source 'user').  'auto': a nonzero
                    `mw.params.switch_per_cm` is the user's (source 'params'); otherwise it is
                    estimated (`estimate_switch_rate`, source 'estimated') from the
                    parent-offspring pairs of the cohort (`parent_offspring_pairs`), directions
                    unknown.  With fewer than `min_pairs` such pairs (each with segments) the
                    estimate is not usable: the single-relative phase terms (`hap`, `hapseq`) are
                    turned off and a warning is issued (source 'unavailable'; the rate stays as
                    in `mw`).
                    Unphased segments need no rate (source 'unphased').
    Returns (mw, info); `mw` is the argument itself when nothing changed, else a shallow copy
    with new params.  info: source, switch_per_cm, n_pairs, changes, span_cm, terms_off."""
    info = {'source': None, 'switch_per_cm': float(mw.params.switch_per_cm), 'n_pairs': 0,
            'changes': 0, 'span_cm': 0.0, 'terms_off': []}
    if not mw.phased:
        info['source'] = 'unphased'
        return mw, info
    if switch_per_cm != 'auto' and switch_per_cm is not None:
        info.update(source='user', switch_per_cm=float(switch_per_cm))
    elif mw.params.switch_per_cm != 0:
        info['source'] = 'params'
    else:
        pairs = [(a, b) for a, b in parent_offspring_pairs(res, min_post)
                 if mw.index.pair(a, b).n]
        rate, ch, span = estimate_switch_rate(mw.index, pairs, min_cm=0.0, orient=True)
        info.update(n_pairs=len(pairs), changes=ch, span_cm=span)
        if len(pairs) >= min_pairs:
            # Two switches closer than the shortest segment the caller reports leave no
            # change between the pieces that remain: the count thins by about
            # e^{-2 rho m}, undone here with m the shortest piece.
            m = min(float(mw.index.pair(a, b).length_cm.min()) for a, b in pairs)
            info.update(source='estimated', switch_per_cm=float(rate * math.exp(2 * rate * m)))
        else:
            info['source'] = 'unavailable'
    params = mw.params
    if info['source'] in ('user', 'estimated'):
        params = replace(params, switch_per_cm=info['switch_per_cm'])
    off = [t for t in ('hap', 'hapseq') if t in params.terms]
    if info['source'] == 'unavailable' and off:
        params = replace(params, terms=tuple(t for t in params.terms if t not in off))
        info['terms_off'] = off
        warnings.warn('pedImpute: %d parent-offspring pairs with segments (at least %d are '
                      'needed to estimate the phasing switch rate); the single-relative phase '
                      'terms (%s) are turned off' % (info['n_pairs'], min_pairs, ', '.join(off)),
                      stacklevel=3)
    if params is mw.params:
        return mw, info
    mw = copy.copy(mw)
    mw.params = params
    return mw, info


# ---- what a hypothesis says ----------------------------------------------------------------------

class Structure:
    """Relations of the block's people under one hypothesis (a `slots.Partition`).

    rel     {(a, b): raw code from a's view} for every related ordered pair (a != b)
    side    {(a, b): parent class of a through which b connects, or -1 (not sided)}
    mrca    {(a, b): frozenset of most recent common ancestor classes}
    mother, father   (n,) parent classes of each person
    anc     memoized ancestor sets of classes
    """

    def __init__(self, P, rel=None):
        q = P.quotient()
        self.q = q
        ty = Se._Typer(q)
        self._ty = ty
        node = q.node_of_row.tolist()
        n = len(node)
        self.n = n
        self.mother = q.mother[q.node_of_row]
        self.father = q.father[q.node_of_row]
        self.rel, self.side, self.mrca = {}, {}, {}
        if rel is None:
            pairs_iter = ((a, b, code) for (a, b), code in ty.all_pairs(q.node_of_row).items())
        else:
            pairs_iter = ((a, b, code) for (a, b), code in rel.items())
        for a, b, code in pairs_iter:
            if code in (_UN, _CX):
                continue
            self.rel[(a, b)] = code
            u, v, aa = T.parse_code(code)
            self.rel[(b, a)] = T.type_code(v, u, aa)
            mrca, fa, fb = ty.lines(node[a], node[b])
            self.mrca[(a, b)] = self.mrca[(b, a)] = mrca
            for x, y, f0 in ((a, b, fa), (b, a, fb)):
                if f0 is not None:
                    self.side[(x, y)] = int(q.mother[node[x]] if f0 == 'm'
                                            else q.father[node[x]])
                else:
                    self.side[(x, y)] = -1

    def is_ancestor_or_self(self, x, y):
        """Is class y an ancestor of class x, or x itself?"""
        return self._ty.is_ancestor_or_self(x, y)

    def nested(self, a, b, c):
        """Can the lines from a to b and from a to c meet (some MRCA of (a, b) is an ancestor
        of, or the same as, some MRCA of (a, c), or the reverse)?"""
        for x in self.mrca[(a, b)]:
            for y in self.mrca[(a, c)]:
                if self.is_ancestor_or_self(x, y) or self.is_ancestor_or_self(y, x):
                    return True
        return False


def sibships(P):
    """Full sibships (lists of block people, size >= 2) of a partition: people with the same
    mother class and father class."""
    q = P.quotient()
    node = q.node_of_row
    groups = {}
    for a in range(node.size):
        m, f = int(q.mother[node[a]]), int(q.father[node[a]])
        if m >= 0 and f >= 0:
            groups.setdefault((m, f), []).append(a)
    return [g for g in groups.values() if len(g) >= 2]


# ---- evidence of one block -----------------------------------------------------------------------

class Multiway:
    """Segment evidence of a cohort for the multi-way terms.

    index    `segments.SegmentIndex` of the cohort's segments
    iids     (n,) person id of every row of the individuals table (as in `PedInput`)
    params   `MultiwayParams`
    library  `SibshipLibrary` (default: the shipped one at the segments' threshold `min_cm`)
    hap_library   `HapLibrary` for the haplotype-score term (default: the shipped one at `min_cm`
             when the term is on and the segments are phased)
    min_cm   the segments' detection threshold, for the library (default 0)
    genome_cm   total map length (default the library's)
    """

    def __init__(self, index, iids, params=None, *, library=None, min_cm=None, genome_cm=None,
                 hap_library=None):
        self.index = index
        self.iids = np.asarray(iids).astype(str)
        self.params = params or MultiwayParams()
        if 'sibship' in self.params.terms and library is None:
            library = SibshipLibrary.load(min_cm)
        self.library = library
        if 'hap' in self.params.terms and hap_library is None and index.phased:
            hap_library = HapLibrary.load(min_cm)
        self.hap_library = hap_library
        self.genome_cm = float(genome_cm) if genome_cm else (
            library.genome_cm if library is not None else None)

    @property
    def phased(self):
        return self.index.phased

    def block(self, L2, b):
        """`BlockEvidence` of block b of a `skeleton.Layer2`."""
        P0, reps = L2.block_partition(b)
        return BlockEvidence(self, P0, self.iids[reps])


class BlockEvidence:
    """The multi-way terms of the hypotheses of one block (module notes).

    mw    the cohort's `Multiway`;  P0  the block's skeleton partition;  ids  the block
    people's ids (in the partition's order)
    """

    sided = staticmethod(sided_code)

    def __init__(self, mw, P0, ids):
        self.mw = mw
        self.p = mw.params
        self.ids = [str(x) for x in ids]
        self.n = len(self.ids)
        self.sibs = sibships(P0)
        self._obs = {}          # (a, b) -> (chrom, pos, hap of a) of segments >= min_side_cm
        self._marg = {}         # (a, b) -> {chrom: log marginal}
        self._joint = {}        # (a, fixed sides, free relatives) -> term
        self._cand = None       # focal -> candidate relatives of the side term (`prepare`)
        self._ovl = {}          # (a, b, c) -> overlap above tolerance?
        self._sib = {}          # (sibship, x, code) -> term
        self._psi = {}          # (sibship, x) -> (psi, k)
        self._cov = {}
        self._hs = {}           # (a, b) -> haplotype scores of the pair
        self._hap = {}          # (a, b, code) -> haplotype-score term
        self._seq = {}          # (a, b, sided?) -> log P(b's phase observations at a)
        self._seqt = {}         # (a, b, code) -> hapseq term
        self._ovp = {}          # a -> pairs of relatives whose sharing with a overlaps
        self._other_cov = {}    # a -> ({b: union of other candidates}, union of all candidates)

    # -- data ---------------------------------------------------------------------------------

    def _cov_long(self, a, b):
        k = (min(a, b), max(a, b))
        iv = self._cov.get(k)
        if iv is None:
            s = self.mw.index.pair(self.ids[a], self.ids[b])
            ok = s.length_cm >= self.p.min_side_cm
            iv = G.union(s.chrom[ok], s.start[ok], s.end[ok])
            self._cov[k] = iv
        return iv

    def _segs_long(self, a, b):
        """(chrom, start, end, haplotype of a) of the segments of (a, b) at least min_side_cm
        long."""
        s = self.mw.index.pair(self.ids[a], self.ids[b])
        ok = s.length_cm >= self.p.min_side_cm
        return s.chrom[ok], s.start[ok], s.end[ok], s.hap_x[ok]

    @staticmethod
    def _union2(u, v):
        if not u[0].size:
            return v
        if not v[0].size:
            return u
        return G.union(np.concatenate([u[0], v[0]]), np.concatenate([u[1], v[1]]),
                       np.concatenate([u[2], v[2]]))

    def _others_coverage(self, a, b):
        """Union of long segments of all candidate relatives of `a` other than `b`,
        computed in O(k) per focal person via prefix/suffix unions."""
        entry = self._other_cov.get(a)
        if entry is None:
            cand_a = list((self._cand or {}).get(a, ()))
            empty = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
            k = len(cand_a)
            if k == 0:
                entry = ({}, empty)
            elif k == 1:
                entry = ({cand_a[0]: empty}, self._cov_long(a, cand_a[0]))
            else:
                covs = [self._cov_long(a, x) for x in cand_a]
                pref = [empty] * (k + 1)
                for i in range(k):
                    pref[i + 1] = self._union2(pref[i], covs[i])
                suff = [empty] * (k + 1)
                for i in range(k - 1, -1, -1):
                    suff[i] = self._union2(covs[i], suff[i + 1])
                by_b = {cand_a[i]: self._union2(pref[i], suff[i + 1]) for i in range(k)}
                entry = (by_b, pref[k])
            self._other_cov[a] = entry
        by_b, all_cov = entry
        return by_b.get(b, all_cov)

    def observations(self, a, b):
        """(chrom, start, end, haplotype of a) of the phase observations of relative b of
        focal person a, sorted by chromosome and start: the parts of their segments (at least
        min_side_cm long) that no other candidate relative of a (`prepare`) shares, at least
        MIN_PIECE_CM long.  A relative's descendant shares with a only inside the relative's
        own sharing, so these are physically distinct pieces of a's genome, whose haplotype
        indices agree by chance alone when the relatives are on unrelated sides; where two
        relatives overlap, the overlap term reads it."""
        k = (a, b)
        o = self._obs.get(k)
        if o is None:
            c, st, en, h = self._segs_long(a, b)
            if c.size:
                oc = self._others_coverage(a, b)
                if oc[0].size:
                    pc, ps, pe, ph = [], [], [], []
                    for q in range(c.size):
                        one = (c[q:q + 1], st[q:q + 1], en[q:q + 1])
                        rest = _subtract(one, oc)
                        for cc, s0, e0 in zip(*rest):
                            if e0 - s0 >= MIN_PIECE_CM:
                                pc.append(cc), ps.append(s0), pe.append(e0), ph.append(h[q])
                    c = np.array(pc, np.int64)
                    st, en = np.array(ps, float), np.array(pe, float)
                    h = np.array(ph, np.int64)
            order = np.lexsort((st, c))
            o = (c[order], st[order], en[order], h[order])
            self._obs[k] = o
        return o

    def _marginal(self, a, b):
        """{chrom: log P(b's observations at a)} under the side model of one sided relative."""
        m = self._marg.get((a, b))
        if m is None:
            m = self._chrom_loglik(a, b, self.p.switch_per_cm, self.p.switch_per_cm)
            self._marg[(a, b)] = m
        return m

    def _chrom_loglik(self, a, b, rate_gap, rate_in):
        c, st, en, h = self.observations(a, b)
        bw = self.p.switch_per_cm + self.p.mosaic_per_cm
        out = {}
        for ch in np.unique(c).tolist():
            k = c == ch
            out[ch] = float(_forward(st[k], en[k], h[k][None, :], np.ones(int(k.sum()), bool),
                                     self.p.seg_error, rate_gap, rate_in, bw,
                                     self.p.overlap_tol_cm)[0])
        return out

    # -- terms --------------------------------------------------------------------------------

    def prepare(self, structures):
        """Fix each focal person's candidate relatives for the side term: every relative that
        some hypothesis (`structures`, one per kept hypothesis) makes sided, with segments
        long enough to observe.  Hypotheses are then scored on the same relatives (module
        notes); `rescore_block` calls it."""
        cand = {}
        for st in structures:
            for (a, b), s in st.side.items():
                if s >= 0:
                    cand.setdefault(a, set()).add(b)
        self._set_candidates(cand)

    def prepare_search(self, P0, pair_codes):
        """Fix the candidate relatives before a search (`search.search_block` with
        evidence), from the search space rather than from hypotheses: a relative is a
        candidate of focal person a when it is sided from a in the skeleton `P0`, or when
        their pair is an uncertain pair with a candidate type that is sided from a's view.
        `pair_codes` {(a, b): candidate type codes from a's view} lists the uncertain pairs.
        A relative that only implication (another pair's decision) makes sided is not a
        candidate: its sharing with a is not a phase observation of any hypothesis."""
        cand = {}
        for (a, b), s in Structure(P0).side.items():
            if s >= 0:
                cand.setdefault(a, set()).add(b)
        for (a, b), codes in pair_codes.items():
            for c in codes:
                if sided_code(c):
                    cand.setdefault(a, set()).add(b)
                if sided_code(_reverse(c)):
                    cand.setdefault(b, set()).add(a)
        self._set_candidates(cand)

    def _set_candidates(self, cand):
        self._cand = {a: sorted(b for b in v if self._segs_long(a, b)[0].size)
                      for a, v in cand.items()}
        self._obs, self._marg, self._joint = {}, {}, {}
        self._seq, self._seqt = {}, {}
        self._other_cov = {}

    def candidates(self, a):
        """The candidate relatives of focal person a (after `prepare` or `prepare_search`)."""
        return (self._cand or {}).get(a, [])

    def long_pair(self, a, b):
        """Do a and b share segments of at least `min_side_cm` (the side and overlap terms
        read only these)?"""
        return bool(self._cov_long(a, b)[0].size)

    def side_term(self, st):
        """Sum over focal people of the side term (module notes).  Each focal person's
        candidate relatives (`prepare`; without it, those sided under this hypothesis) are
        sided under the hypothesis (their side fixed), related through both parents (left
        out: independent of the phase of the others), or unrelated under it (free: the side
        that fits best)."""
        if not self.mw.phased:
            return 0.0
        tot = 0.0
        for a in range(self.n):
            mo = int(st.mother[a])
            if self._cand is not None:
                R = self._cand.get(a, [])
            else:
                R = [b for b in range(self.n) if b != a and st.side.get((a, b), -1) >= 0
                     and self._segs_long(a, b)[0].size]
            fixed, free = [], []
            for b in R:
                s_ = st.side.get((a, b), -1)
                if s_ >= 0:
                    fixed.append((b, 0 if s_ == mo else 1))
                elif (a, b) not in st.rel:
                    free.append(b)
            tot += self.side_value(a, fixed, free)
        return tot

    def side_value(self, a, fixed, free):
        """The side term of focal person a: `fixed` [(relative, side bit)] its sided
        candidates (bit 0 through the mother) in candidate order, `free` its candidates that
        the hypothesis leaves unrelated (`side_term`)."""
        if not self.mw.phased or len(fixed) + len(free) < 2:
            return 0.0
        if len(free) > MAX_FREE:
            free = sorted(free, key=lambda b: -self.observations(a, b)[0].size)[:MAX_FREE]
            free.sort()
        if fixed and fixed[0][1] == 1:
            fixed = [(b, 1 - x) for b, x in fixed]
        key = (a, tuple(fixed), tuple(free))
        v = self._joint.get(key)
        if v is None:
            v = self._side_term(a, fixed, free)
            self._joint[key] = v
        return v

    def _side_comp_icm(self, cds, vars_r, comp_has_fix, n_fixed, fixed_g, rho, bw,
                       max_exact_free):
        """Exact 2**k solve on the top `max_exact_free` most-observed free relatives plus
        2-restart ICM coordinate ascent over all free relatives in the component (O(kr) vs
        O(2**kr); PED-A4)."""
        kr = len(vars_r)
        # Count observations of each free var inside this component's chromosomes
        obs_cnt = {fv: 0 for fv in vars_r}
        for _, _, _, wk, _, loc_free, _ in cds:
            for fv in loc_free:
                obs_cnt[fv] += int((wk == n_fixed + fv).sum())
        ordered = sorted(vars_r, key=lambda fv: (-obs_cnt[fv], fv))
        pin0 = not comp_has_fix
        k_top = min(kr, max(int(max_exact_free), 1))
        top_vars = ordered[:k_top]
        rest_vars = ordered[k_top:]
        top_set = set(top_vars)
        top_pos = {fv: i for i, fv in enumerate(top_vars)}

        # Step 1: exact 2**n_top solve on top_vars (restricted to fixed + top_vars)
        n_top_bits = k_top - 1 if pin0 else k_top
        n_top_states = 1 << n_top_bits
        top_tot = np.zeros(n_top_states, dtype=float)
        if n_top_states > 1:
            t_arr = np.arange(n_top_states, dtype=np.int64)
            for stk, enk, hk, wk, _, loc_free, _ in cds:
                present_top = [fv for fv in loc_free if fv in top_set]
                if not present_top:
                    continue
                mask = (wk < n_fixed)
                for fv in present_top:
                    mask |= (wk == n_fixed + fv)
                w_sub = wk[mask]
                if np.unique(w_sub).size < 2:
                    continue
                st_s, en_s, h_s = stk[mask], enk[mask], hk[mask]
                same_s = np.r_[True, w_sub[1:] == w_sub[:-1]]
                kf = len(present_top)
                loc_pos = {fv: i for i, fv in enumerate(present_top)}
                n_loc = 1 << kf
                O = np.empty((n_loc, h_s.size), dtype=np.int64)
                lbits = (np.arange(n_loc, dtype=np.int64)[:, None]
                         >> np.arange(kf, dtype=np.int64)[None, :]) & 1
                is_fix = w_sub < n_fixed
                if is_fix.any():
                    O[:, is_fix] = (h_s[is_fix] ^ fixed_g[w_sub[is_fix]])[None, :]
                if not is_fix.all():
                    fr_idx = np.flatnonzero(~is_fix)
                    col_in_loc = np.array([loc_pos[int(j) - n_fixed]
                                           for j in w_sub[fr_idx].tolist()], dtype=np.int64)
                    O[:, fr_idx] = h_s[fr_idx][None, :] ^ lbits[:, col_in_loc]
                vals = _forward(st_s, en_s, O, same_s, self.p.seg_error, rho, rho, bw,
                                self.p.overlap_tol_cm)
                s_idx = np.zeros(n_top_states, dtype=np.int64)
                for bit_out, fv in enumerate(present_top):
                    vp = top_pos[fv]
                    if pin0:
                        if vp == 0:
                            continue
                        bit_in = vp - 1
                    else:
                        bit_in = vp
                    s_idx |= ((t_arr >> bit_in) & 1) << bit_out
                top_tot += vals[s_idx]
        top_order = np.argsort(-top_tot, kind='stable')
        s_best = int(top_order[0])
        s_second = int(top_order[1]) if n_top_states > 1 else s_best

        def _unpack_top(state_int):
            g = {}
            for vp, fv in enumerate(top_vars):
                if pin0:
                    g[fv] = 0 if vp == 0 else int((state_int >> (vp - 1)) & 1)
                else:
                    g[fv] = int((state_int >> vp) & 1)
            return g

        # Precompute per-chrom contiguous arrays and variable index lists for zero-alloc flips
        n_ch = len(cds)
        ch_base = []
        ch_idx = []
        chroms_of = {fv: [] for fv in ordered}
        for ci, (stk, enk, hk, wk, same, loc_free, _) in enumerate(cds):
            st_c = np.ascontiguousarray(stk, dtype=np.float64)
            en_c = np.ascontiguousarray(enk, dtype=np.float64)
            sm_c = np.ascontiguousarray(same, dtype=np.uint8)
            base_o = np.ascontiguousarray(hk, dtype=np.int8)
            is_fix = wk < n_fixed
            if is_fix.any():
                base_o[is_fix] ^= fixed_g[wk[is_fix]].astype(np.int8)
            ch_base.append((st_c, en_c, base_o, sm_c, loc_free))
            idx_map = {}
            for fv in loc_free:
                idx_map[fv] = np.flatnonzero(wk == n_fixed + fv)
                chroms_of[fv].append(ci)
            ch_idx.append(idx_map)

        seg_lib = G._seg_lib()
        seg_err = float(self.p.seg_error)
        tol_cm = float(self.p.overlap_tol_cm)
        out1 = np.empty(1, dtype=np.float64)
        out1_ptr = out1.ctypes.data

        def _eval_one(ci, o_row):
            st_c, en_c, _, sm_c, _ = ch_base[ci]
            if seg_lib is not None:
                rc = seg_lib.ped_hmm_forward(
                    1, int(o_row.size), st_c.ctypes.data, en_c.ctypes.data,
                    o_row.ctypes.data, sm_c.ctypes.data,
                    seg_err, rho, rho, bw, tol_cm, out1_ptr)
                if rc == 0:
                    return float(out1[0])
            return float(_forward(st_c, en_c, o_row[None, :], sm_c.astype(bool),
                                  seg_err, rho, rho, bw, tol_cm)[0])

        sweep_vars = ordered[1:] if pin0 else ordered

        def _icm_from(g_init, greedy_rest=False):
            g = dict(g_init)
            # Build mutable int8 observation rows for each chromosome
            cur_o = []
            ch_val = []
            for ci in range(n_ch):
                _, _, base_o, _, loc_free = ch_base[ci]
                o = base_o.copy()
                imap = ch_idx[ci]
                for fv in loc_free:
                    if g[fv]:
                        o[imap[fv]] ^= 1
                cur_o.append(o)
                ch_val.append(_eval_one(ci, o))
            tot = float(sum(ch_val))

            def _try_flip(fv):
                nonlocal tot
                cis = chroms_of[fv]
                if not cis:
                    return False
                alt_vals = []
                cur_sum = alt_sum = 0.0
                for ci in cis:
                    idx_f = ch_idx[ci][fv]
                    o = cur_o[ci]
                    o[idx_f] ^= 1
                    nv = _eval_one(ci, o)
                    alt_vals.append(nv)
                    cur_sum += ch_val[ci]
                    alt_sum += nv
                if alt_sum > cur_sum + 1e-12:
                    g[fv] ^= 1
                    for ci, nv in zip(cis, alt_vals):
                        ch_val[ci] = nv
                    tot += (alt_sum - cur_sum)
                    return True
                # Revert in-place
                for ci in cis:
                    cur_o[ci][ch_idx[ci][fv]] ^= 1
                return False

            if greedy_rest:
                for fv in rest_vars:
                    _try_flip(fv)
            for _ in range(10):
                changed = False
                for fv in sweep_vars:
                    if _try_flip(fv):
                        changed = True
                if not changed:
                    break
            return tot, g

        # Restart 0: top_vars = s_best, greedy initialization of rest_vars then ICM
        g0 = _unpack_top(s_best)
        for fv in rest_vars:
            g0[fv] = 0
        best_tot, best_g = _icm_from(g0, greedy_rest=True)

        # Restart 1: top_vars = s_second, complement rest_vars then ICM
        g1 = _unpack_top(s_second)
        for fv in rest_vars:
            g1[fv] = 1 - best_g[fv]
        tot1, _ = _icm_from(g1, greedy_rest=False)
        return max(best_tot, tot1)

    def _side_term(self, a, fixed, free, *, max_exact_free=None):
        n_fixed = len(fixed)
        nf = len(free)
        rel = [b for b, _ in fixed] + list(free)
        obs = [self.observations(a, b) for b in rel]
        c = np.concatenate([o[0] for o in obs])
        if not c.size:
            return 0.0
        st = np.concatenate([o[1] for o in obs])
        en = np.concatenate([o[2] for o in obs])
        h = np.concatenate([o[3] for o in obs])
        who = np.concatenate([np.full(o[0].size, q, np.int64) for q, o in enumerate(obs)])
        rho = float(self.p.switch_per_cm)
        bw = rho + self.p.mosaic_per_cm
        fixed_g = np.array([g for _, g in fixed], dtype=np.int64)

        # Group chromosomes with >= 2 relatives present; union free variables that co-occur
        # on any chromosome so maximization factors exactly across independent components.
        uf = list(range(nf))

        def fnd(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        marg = 0.0
        fixed_tot = 0.0
        chrom_data = []
        for ch in np.unique(c).tolist():
            k = np.flatnonzero(c == ch)
            present = np.unique(who[k])
            if present.size < 2:
                continue
            k = k[np.lexsort((en[k], st[k]))]
            wk = who[k]
            same = np.r_[True, wk[1:] == wk[:-1]]
            marg += sum(self._marginal(a, rel[j])[ch] for j in present.tolist())
            loc_free = [int(j) - n_fixed for j in present.tolist() if j >= n_fixed]
            if not loc_free:
                O = (h[k] ^ fixed_g[wk])[None, :]
                fixed_tot += float(_forward(st[k], en[k], O, same, self.p.seg_error, rho, rho,
                                            bw, self.p.overlap_tol_cm)[0])
                continue
            r0 = fnd(loc_free[0])
            for fv in loc_free[1:]:
                rf = fnd(fv)
                if rf != r0:
                    uf[max(r0, rf)] = min(r0, rf)
                    r0 = min(r0, rf)
            has_fix = bool((present < n_fixed).any())
            chrom_data.append((st[k], en[k], h[k], wk, same, loc_free, has_fix))

        if not chrom_data:
            return float(fixed_tot - marg)

        comp_chroms = {}
        comp_vars = {}
        comp_has_fix = {}
        for cd in chrom_data:
            r = fnd(cd[5][0])
            comp_chroms.setdefault(r, []).append(cd)
            comp_has_fix[r] = comp_has_fix.get(r, False) or cd[6]
        for fv in range(nf):
            r = fnd(fv)
            if r in comp_chroms:
                comp_vars.setdefault(r, []).append(fv)

        mef = self.p.max_exact_free if max_exact_free is None else max_exact_free
        tot_max = fixed_tot
        for r, cds in comp_chroms.items():
            vars_r = comp_vars[r]
            kr = len(vars_r)
            if mef is not None and kr > mef:
                tot_max += self._side_comp_icm(cds, vars_r, comp_has_fix[r], n_fixed,
                                               fixed_g, rho, bw, mef)
                continue
            vpos = {fv: i for i, fv in enumerate(vars_r)}
            # Without fixed relatives on any chromosome of this component, _forward is exact
            # under global flip O -> 1 - O, so pinning vars_r[0] = 0 halves the search space.
            pin0 = not comp_has_fix[r]
            n_bits = kr - 1 if pin0 else kr
            n_states = 1 << n_bits
            comp_tot = np.zeros(n_states, dtype=float)
            for stk, enk, hk, wk, same, loc_free, _ in cds:
                kf = len(loc_free)
                loc_pos = {fv: i for i, fv in enumerate(loc_free)}
                # Evaluate _forward only on the 2**kf assignments of loc_free on this chrom.
                n_loc = 1 << kf
                O = np.empty((n_loc, hk.size), dtype=np.int64)
                lbits = (np.arange(n_loc, dtype=np.int64)[:, None]
                         >> np.arange(kf, dtype=np.int64)[None, :]) & 1
                is_fix = wk < n_fixed
                if is_fix.any():
                    O[:, is_fix] = (hk[is_fix] ^ fixed_g[wk[is_fix]])[None, :]
                if not is_fix.all():
                    fr_idx = np.flatnonzero(~is_fix)
                    col_in_loc = np.array([loc_pos[int(j) - n_fixed] for j in wk[fr_idx].tolist()],
                                          dtype=np.int64)
                    O[:, fr_idx] = hk[fr_idx][None, :] ^ lbits[:, col_in_loc]
                vals = _forward(stk, enk, O, same, self.p.seg_error, rho, rho, bw,
                                self.p.overlap_tol_cm)
                # Map each component state s in 0..n_states-1 to its local index in 0..n_loc-1
                s_idx = np.zeros(n_states, dtype=np.int64)
                states_arr = np.arange(n_states, dtype=np.int64)
                for bit_out, fv in enumerate(loc_free):
                    vp = vpos[fv]
                    if pin0:
                        if vp == 0:
                            continue            # pinned to 0
                        bit_in = vp - 1
                    else:
                        bit_in = vp
                    s_idx |= ((states_arr >> bit_in) & 1) << bit_out
                comp_tot += vals[s_idx]
            tot_max += float(comp_tot.max())
        return float(tot_max - marg)

    def overlap_term(self, st):
        """log eps for every (focal, relative, relative) triple whose relatives are on the same
        side with disjoint lines and overlap by more than the tolerance."""
        tot = 0.0
        for a in range(self.n):
            sided = {b: st.side[(a, b)] for b in range(self.n)
                     if b != a and st.side.get((a, b), -1) >= 0}
            tot += self.overlap_focal(a, sided, lambda b, c, a=a: st.nested(a, b, c))[0]
        return tot

    def overlap_pairs(self, a):
        """[(b, c, overlap, other_hap)]: the pairs of relatives b < c of focal person a whose
        sharing with a overlaps by more than the tolerance (`overlap`), or, phased, on a's two
        different haplotypes (`other_hap`).  Only these can be penalized."""
        v = self._ovp.get(a)
        if v is None:
            R = [b for b in range(self.n) if b != a and self.long_pair(a, b)]
            v = []
            for i in range(len(R)):
                for j in range(i + 1, len(R)):
                    b, c = R[i], R[j]
                    o1 = self._overlaps(a, b, c)
                    o2 = bool(self.mw.phased and self._overlaps_other_hap(a, b, c))
                    if o1 or o2:
                        v.append((b, c, o1, o2))
            self._ovp[a] = v
        return v

    def overlap_focal(self, a, sided, nested):
        """(overlap term of focal person a, the penalized pairs of relatives): `sided`
        {relative: side} of a's sided relatives (any labels that are equal for one side),
        `nested(b, c)` whether the lines from a to b and to c can meet."""
        le = math.log(self.p.overlap_eps)
        tot, pen = 0.0, []
        for b, c, o1, o2 in self.overlap_pairs(a):
            sb, sc = sided.get(b), sided.get(c)
            if sb is None or sc is None or sb != sc:
                continue
            if (o2 if nested(b, c) else o1):
                tot += le
                pen.append((b, c))
        return tot, pen

    def _overlaps_other_hap(self, a, b, c):
        """Do b and c share with a at one place on a's two different haplotypes (phased)?
        Then they are on different sides of a."""
        k = (a, min(b, c), max(b, c), 'h')
        v = self._ovl.get(k)
        if v is None:
            v = False
            sb, sc = self._segs_long(a, b), self._segs_long(a, c)
            for hb in (0, 1):
                mb, mc = sb[3] == hb, sc[3] == 1 - hb
                iv = G.intersect(G.union(sb[0][mb], sb[1][mb], sb[2][mb]),
                                 G.union(sc[0][mc], sc[1][mc], sc[2][mc]))
                if iv[0].size and (iv[2] - iv[1]).max() > self.p.overlap_tol_cm:
                    v = True
            self._ovl[k] = v
        return v

    def _overlaps(self, a, b, c):
        k = (a, min(b, c), max(b, c))
        v = self._ovl.get(k)
        if v is None:
            iv = G.intersect(self._cov_long(a, b), self._cov_long(a, c))
            v = bool(iv[0].size and (iv[2] - iv[1]).max() > self.p.overlap_tol_cm)
            self._ovl[k] = v
        return v

    def sibship_term(self, st):
        """Sum over (relative, skeleton sibship) groups of the sibship term."""
        if self.mw.library is None:
            return 0.0
        tot = 0.0
        for gi, S in enumerate(self.sibs):
            Sset = set(S)
            for x in range(self.n):
                if x in Sset:
                    continue
                tot += self.sibship_unit(gi, x, [st.rel.get((s, x)) for s in S])
        return tot

    def _psi_of(self, gi, x):
        pk = self._psi.get((gi, x))
        if pk is None:
            S = self.sibs[gi]
            covs = [self.mw.index.coverage(self.ids[x], self.ids[s]) for s in S]
            pk = (sibship_psi(covs, self.mw.genome_cm)[0], len(S))
            self._psi[(gi, x)] = pk
        return pk

    def sibship_unit(self, gi, x, codes):
        """The sibship term of skeleton sibship gi and relative x outside it: `codes` x's
        raw type from each member's view (None when unrelated or complex)."""
        lib = self.mw.library
        if lib is None:
            return 0.0
        codes = set(codes)
        if len(codes) != 1:
            return 0.0
        code = codes.pop()
        if code is None or code in (_UN, _CX) or _raw_degree(code) not in self.p.sib_degrees:
            return 0.0
        key = (gi, x, code)
        v = self._sib.get(key)
        if v is None:
            psi, k = self._psi_of(gi, x)
            v = 0.0 if not np.isfinite(psi) else lib.term(code, k, psi, self.p.psi_sd_floor)
            self._sib[key] = v
        return v

    def sibship_max(self, gi, x):
        """The most the sibship term of (gi, x) can be under any type (0 when no type
        scores): a bound for the search."""
        lib = self.mw.library
        if lib is None:
            return 0.0
        psi, k = self._psi_of(gi, x)
        if not np.isfinite(psi):
            return 0.0
        v = [lib.term(c, k, psi, self.p.psi_sd_floor) for c in lib.types
             if _raw_degree(c) in self.p.sib_degrees]
        return max([0.0] + v)

    def hap_scores(self, a, b):
        """`segments.HapScores` of block people a and b (a's view), cached."""
        k = (a, b)
        v = self._hs.get(k)
        if v is None:
            v = G.hap_scores(self.mw.index.pair(self.ids[a], self.ids[b]))
            self._hs[k] = v
        return v

    def hap_term(self, st):
        """Sum over pairs sharing segments that the hypothesis calls a type of degree in
        `hap_degrees` of the haplotype-score term (module notes)."""
        if self.mw.hap_library is None or not self.mw.phased:
            return 0.0
        return sum(self.hap_pair(a, b, code) for (a, b), code in st.rel.items() if a < b)

    def hap_pair(self, a, b, code):
        """The haplotype-score term of block people a < b under raw type `code` (a's view)."""
        lib = self.mw.hap_library
        if lib is None or not self.mw.phased or code in (_UN, _CX) or \
                _raw_degree(code) not in self.p.hap_degrees:
            return 0.0
        key = (a, b, code)
        v = self._hap.get(key)
        if v is None:
            hs = self.hap_scores(a, b)
            v = 0.0 if not np.isfinite(hs.h_x) or not np.isfinite(hs.h_y) else lib.term(
                code, hs.h_x, hs.h_y, self.p.switch_per_cm)
            self._hap[key] = v
        return v

    def seq_loglik(self, a, b, view):
        """log P(the phase observations of relative b at a, `observations`) under the model of
        one relative seen from a (module notes): `view` 'sided' (the index stays, but for
        switch errors at rate `switch_per_cm`), 'ancestor' (a is b's ancestor: the index also
        changes at a's crossovers, rate `mosaic_per_cm`) or 'sibling' (a is a sibling of b's
        ancestor: it changes at the sibling's crossovers, half of them inside a run of
        sharing).  Chromosomes summed."""
        k = (a, b, view)
        v = self._seq.get(k)
        if v is None:
            rho, lam = self.p.switch_per_cm, self.p.mosaic_per_cm
            if view == 'sided':
                m = self._marginal(a, b)
            elif view == 'ancestor':
                m = self._chrom_loglik(a, b, rho + lam, rho + lam)
            else:
                m = self._chrom_loglik(a, b, rho + lam, rho + 0.5 * lam)
            v = float(sum(m.values()))
            self._seq[k] = v
        return v

    def hapseq_term(self, st):
        """Sum over pairs that the hypothesis calls a type of degree in `hap_degrees` of the
        single-relative phase term (module notes): log P(both views | the type's sides) minus
        the log of the equal mixture over the types of the degree."""
        if not self.mw.phased:
            return 0.0
        return sum(self.hapseq_pair(a, b, code) for (a, b), code in st.rel.items() if a < b)

    def hapseq_pair(self, a, b, code):
        """The hapseq term of block people a < b under raw type `code` (a's view)."""
        if not self.mw.phased or code in (_UN, _CX):
            return 0.0
        d = _raw_degree(code)
        if d not in self.p.hap_degrees:
            return 0.0
        key = (a, b, code)
        v = self._seqt.get(key)
        if v is None:
            types = _seq_types(d)
            if code not in types:
                v = 0.0
            else:
                L = {p: self.seq_loglik(a, b, p[0]) + self.seq_loglik(b, a, p[1])
                     for p in set(types.values())}
                mix = [L[p] for p in types.values()]
                v = float(L[types[code]] - (special.logsumexp(mix) - math.log(len(mix))))
            self._seqt[key] = v
        return v

    def terms(self, P, st=None):
        """{term: value} for hypothesis P (a `slots.Partition` on the block's people) and the
        `Structure` used."""
        st = st or Structure(P)
        out = {}
        if 'side' in self.p.terms:
            out['side'] = self.side_term(st)
        if 'overlap' in self.p.terms:
            out['overlap'] = self.overlap_term(st)
        if 'sibship' in self.p.terms:
            out['sibship'] = self.sibship_term(st)
        if 'hap' in self.p.terms:
            out['hap'] = self.hap_term(st)
        if 'hapseq' in self.p.terms:
            out['hapseq'] = self.hapseq_term(st)
        return out, st


# ---- re-weighting the hypotheses of a block ------------------------------------------------------

def rescore_block(L2, res, br, ev, *, rows=None, delta=Se.DEFAULT_DELTA, temperature=1.0,
                  eps_cand=Se.DEFAULT_EPS_CAND, cand_floor=Se.CAND_FLOOR, weights=None,
                  structures=None, prepare=True, model=None, mates=None):
    """A `search.BlockResult` with every kept hypothesis of `br` (a search result, typically
    with a wide delta) re-scored by the multi-way terms of `ev` (a `BlockEvidence`; None adds
    nothing) and kept within `delta` of the new best.  `weights` {term: factor} scales the
    terms (default 1).  Each hypothesis gets attributes `multiway` (the terms) and
    `log_score_pairwise`; stats gain 'multiway_seconds'.  `rows`, `temperature`, `eps_cand`
    must be those of the search.  `structures` {id(partition): Structure} reuses structures
    already read from the hypotheses' partitions.  `prepare` False keeps the candidate
    relatives `ev` already has (from `BlockEvidence.prepare_search`, as a search with the
    terms used) instead of taking them from the hypotheses.  `model` reuses `search._Model`
    from `search_block` when already built.  `mates` (a prepared `mates.MateEvidence`, or
    None) adds the term 'mates': the log likelihood ratio of the mate observations, listed
    and missing (`mates` module notes)."""
    t0 = time.perf_counter()
    if model is not None:
        M = model
    else:
        if rows is None:
            rows = Se._block_rows(L2, res).get(br.block, [])
        M = Se._Model(L2, res, br.block, rows, temperature=temperature, eps_cand=eps_cand,
                      cand_floor=cand_floor)
    w = weights or {}
    states, terms = [], []
    sts = [(structures or {}).get(id(h.partition))
           or Structure(h.partition, rel=getattr(h, '_rel', None))
           for h in br.hypotheses]
    if ev is not None and prepare:
        ev.prepare(sts)
    for h, st in zip(br.hypotheses, sts):
        tv = ev.terms(h.partition, st)[0] if ev is not None else {}
        if mates is not None:
            tv = dict(tv, mates=mates.term(h.partition, M.reps)[0])
        x = sum(w.get(k, 1.0) * v for k, v in tv.items())
        rel = {k: c for k, c in st.rel.items() if k[0] < k[1]}
        s = SimpleNamespace(P=h.partition, rel=rel, E=h.evidence, G=h.structure, A=h.ages,
                            n_gen=h.generators, score=h.log_score + x, X=h.extra + x, W=0.0)
        states.append(s)
        terms.append((tv, x, h.log_score))
    # the discarded mass: its pairwise bound, times the largest factor of a kept hypothesis
    r = min(max(br.residual, 0.0), 1.0)
    if r > 0 and br.hypotheses:
        lse_kept = float(special.logsumexp([h.log_score for h in br.hypotheses]))
        lse_out = lse_kept + (math.log(r) - math.log1p(-r) if r < 1 else 50.0)
        lse_out += max(t[1] for t in terms)
    else:
        lse_out = -np.inf
    out = Se._assemble(M, states, lse_out, br.approximate, dict(br.stats), delta)
    by_key = {id(s.P): t for s, t in zip(states, terms)}
    for h in out.hypotheses:
        tv, x, ls = by_key[id(h.partition)]
        h.multiway = tv
        h.log_score_pairwise = ls
    out.stats['multiway_seconds'] = time.perf_counter() - t0
    return out


def side_probabilities(br, a, b, c, structures=None):
    """(P(b and c on the same side of a), P(on different sides), P(not both sided)) over the
    kept hypotheses of a `search.BlockResult` (block people a, b, c; kept mass, not
    multiplied by 1 - residual)."""
    out = np.zeros(3)
    for h in br.hypotheses:
        st = (structures or {}).get(id(h.partition)) or Structure(h.partition)
        s1, s2 = st.side.get((a, b), -1), st.side.get((a, c), -1)
        out[(0 if s1 == s2 else 1) if (s1 >= 0 and s2 >= 0) else 2] += h.p
    return out


def adaptive_search_delta(ev, delta=Se.DEFAULT_DELTA, *, weights=None):
    """Block-adaptive `search_delta` (PED-A3): `delta + min(log(1e6), max(2.0, bound_mw))`
    when `ev` has active multi-way units, or `delta` when `ev` is None or `bound_mw == 0`
    (unphased with no active sibship/overlap units).

    Returns `(effective_search_delta, bound_mw)`."""
    delta = float(delta)
    if ev is None or math.isinf(delta):
        return delta, 0.0
    w = dict(weights or {})
    terms = ev.p.terms

    def _w(name):
        return float(w.get(name, 1.0)) if name in terms else 0.0

    w_side = _w('side') if ev.mw.phased else 0.0
    w_ovl = _w('overlap')
    w_sib = _w('sibship') if ev.mw.library is not None else 0.0
    w_hapseq = _w('hapseq') if ev.mw.phased else 0.0
    w_hap = _w('hap') if (ev.mw.phased and ev.mw.hap_library is not None) else 0.0

    bound_mw = 0.0
    n = ev.n
    # 1. Side term bound: chromosomes with >= 2 long relatives of focal person a
    if w_side > 0.0 and n >= 3:
        ln2 = math.log(2.0)
        for a in range(n):
            ch_cnt = {}
            for b in range(n):
                if b == a:
                    continue
                c = ev._segs_long(a, b)[0]
                if c.size:
                    for ch in np.unique(c).tolist():
                        ch_cnt[ch] = ch_cnt.get(ch, 0) + 1
            for cnt in ch_cnt.values():
                if cnt >= 2:
                    bound_mw += w_side * (cnt - 1) * ln2
    # 2. Overlap term bound
    if w_ovl > 0.0 and n >= 3:
        pen = abs(math.log(ev.p.overlap_eps))
        for a in range(n):
            n_ov = len(ev.overlap_pairs(a))
            if n_ov:
                bound_mw += w_ovl * n_ov * pen
    # 3. Sibship term bound
    if w_sib > 0.0 and ev.sibs:
        lib = ev.mw.library
        sib_codes = [c for c in lib.types if _raw_degree(c) in ev.p.sib_degrees]
        for gi, S_ in enumerate(ev.sibs):
            Sset = set(S_)
            for x in range(n):
                if x in Sset:
                    continue
                psi, k = ev._psi_of(gi, x)
                if not np.isfinite(psi):
                    continue
                vals = [lib.term(c, k, psi, ev.p.psi_sd_floor) for c in sib_codes]
                if vals:
                    bound_mw += w_sib * (max(0.0, max(vals)) - min(0.0, min(vals)))
    # 4. Single-relative phase terms (hapseq / hap)
    if (w_hapseq > 0.0 or w_hap > 0.0) and n >= 2:
        for a in range(n):
            for b in range(a + 1, n):
                if not ev.long_pair(a, b):
                    continue
                if w_hapseq > 0.0:
                    vals = [ev.hapseq_pair(a, b, c)
                            for d in ev.p.hap_degrees for c in _seq_types(d)]
                    if vals:
                        bound_mw += w_hapseq * (max(0.0, max(vals)) - min(0.0, min(vals)))
                if w_hap > 0.0:
                    vals = [ev.hap_pair(a, b, c)
                            for d in ev.p.hap_degrees
                            for c in ev.mw.hap_library.by_degree.get(d, ())]
                    if vals:
                        bound_mw += w_hap * (max(0.0, max(vals)) - min(0.0, min(vals)))
    if bound_mw <= 0.0:
        return delta, 0.0
    eff = delta + min(DEFAULT_SEARCH_DELTA, max(2.0, bound_mw))
    return eff, float(bound_mw)


def layer3_block(L2, res, b, rows, mw, *, mode='rescore', delta=Se.DEFAULT_DELTA,
                 search_delta='adaptive', weights=None, mates=None, **search_kw):
    """One block's layer 3 with the multi-way terms of `mw` (None: pairwise only), in `mode`
    'rescore' or 'search' (`infer_pedigrees`).  `L2` may be anything `search.search_block`
    reads (a `skeleton.Layer2`, or the windows of `dense`).  Returns a `search.BlockResult`
    with stats 'multiway_seconds' and 'search_delta'.

    `search_delta` is a float (e.g. `DEFAULT_SEARCH_DELTA`, the exact margin) or 'adaptive'
    (default, PED-A3): `adaptive_search_delta`, `delta + min(log(1e6), max(2, bound_mw))` for
    a bound `bound_mw` on what the multi-way terms can move, or `delta` when there are none.
    The bound does not cover the mate terms, so with `mates` an 'adaptive' margin is
    `DEFAULT_SEARCH_DELTA`.

    `mates` (a prepared `mates.MateEvidence`) adds the mate terms: in mode 'rescore' with the
    other terms; in mode 'search' as a re-scoring of the search's pedigrees kept at
    `search_delta`, trimmed to `delta`."""
    ev = mw.block(L2, b) if mw is not None else None
    bound_mw = None
    if search_delta == 'adaptive' or search_delta is None:
        if mates is not None:
            eff_sd = DEFAULT_SEARCH_DELTA
        else:
            eff_sd, bound_mw = adaptive_search_delta(ev, delta=delta, weights=weights)
    else:
        eff_sd = float(search_delta)
    rkw = dict(temperature=search_kw.get('temperature', 1.0),
               eps_cand=search_kw.get('eps_cand', Se.DEFAULT_EPS_CAND),
               cand_floor=search_kw.get('cand_floor', Se.CAND_FLOOR))

    def _tag(br):
        # drop the scoring model (it holds L2, res and the block's caches): kept, it is pickled
        # with every block result a worker returns
        br.__dict__.pop('_model', None)
        br.stats['search_delta'] = eff_sd
        if bound_mw is not None:
            br.stats['bound_mw'] = bound_mw
        return br

    if mode == 'search' and ev is not None:
        br = Se.search_block(L2, res, b, rows=rows,
                             delta=delta if mates is None else eff_sd, evidence=ev,
                             weights=weights, search_delta=eff_sd, **search_kw)
        br.stats['multiway_seconds'] = br.stats['evidence_seconds']
        if mates is None:
            return _tag(br)
        sec = br.stats['multiway_seconds']
        out = rescore_block(L2, res, br, None, rows=rows, delta=delta, weights=weights,
                            mates=mates, **rkw)
        out.stats['multiway_seconds'] += sec
        return _tag(out)
    br = Se.search_block(L2, res, b, rows=rows, delta=eff_sd, **search_kw)
    out = rescore_block(L2, res, br, ev, rows=rows, delta=delta, weights=weights,
                        mates=mates, model=getattr(br, '_model', None), **rkw)
    return _tag(out)


def infer_pedigrees(L2, res, mw, *, blocks=None, delta=Se.DEFAULT_DELTA,
                    search_delta='adaptive', weights=None, max_people=None,
                    verbose=False, switch_per_cm='auto', min_po_pairs=MIN_PO_PAIRS,
                    mode='rescore', driver='dense', dense_kw=None, mates=None, **search_kw):
    """Layer 3 with the multi-way terms over the blocks: pedImpute's default layer 3.  `mw`
    is a `Multiway` (None: pairwise only).  Other keyword arguments go to `search_block`.
    Returns a `search.Layer3` (a `dense.DenseLayer3` with the dense driver) whose params
    record the multi-way settings and the driver.

    mode            'rescore' (default): the pairwise search at the wider `search_delta`,
                    its kept pedigrees re-scored by the terms and trimmed to `delta`
                    (`rescore_block`; the method of tasks C2 and C3).  'search': the terms
                    are part of the search's score (`search.search_block` with the block's
                    evidence), so pedigrees that only the segments favor are found; it stops
                    at `search_delta` (a margin for its bound, which misses what arrives by
                    implication) and keeps the pedigrees within `delta`.  With `mw` None:
                    the pairwise layer 3 at `search_delta`, trimmed to `delta`.

    driver          'dense' (default, for every cohort, sparse or dense): the blocks go
                    through `dense.infer_pedigrees_dense`, which searches a block within its
                    budget exactly and splits or windows a block over it (cousin fallback,
                    windows; `dense` module notes); each exact search and each window runs
                    the `mode` above.  In a sparse cohort most blocks are within budget and
                    the answer is the plain driver's, at lower cost where large sparse blocks
                    are split (notes/fam_impute/pedImpute_density.md, section 5).  `dense_kw`
                    goes to `infer_pedigrees_dense` (budget `max_people`, `max_uncertain`,
                    `window_people`, `rounds`, `procs`, time limits, ...); a `time_limit` in
                    the search arguments is its `block_time_limit`.  'plain': every block
                    searched whole, as before (`max_people` skips larger blocks, which keep
                    layer 1).

    switch_per_cm   the phaser's switch-error rate (`MultiwayParams.switch_per_cm`): a number
                    is used as given; 'auto' (default) uses a nonzero rate set in `mw.params`,
                    else estimates it from the parent-offspring pairs of the cohort and, with fewer
                    than `min_po_pairs` of them, turns the single-relative phase terms off with a
                    warning (`resolve_switch_rate`).  The outcome is in `params['switch_rate']`.

    mates           a `mates.MateEvidence` (None: no mate terms); prepared here on `L2` and
                    `res`.  Its parameters are recorded in `params['mates']`.

    The pair marginals to report are the blended ones (`search.Layer3.blended_post`,
    `outputs.assemble`)."""
    if mode not in ('search', 'rescore'):
        raise ValueError("mode must be 'search' or 'rescore'")
    if driver not in ('dense', 'plain'):
        raise ValueError("driver must be 'dense' or 'plain'")
    if driver == 'dense' and max_people is not None:
        raise ValueError("max_people (skip larger blocks) is for driver 'plain'; the dense "
                         "driver's budget is dense_kw['max_people']")
    sw_info = None
    if mw is not None:
        mw, sw_info = resolve_switch_rate(mw, res, switch_per_cm, min_pairs=min_po_pairs)
    if mates is not None:
        mates.prepare(L2, res)
    params = {'delta': delta, 'search_delta': search_delta, 'max_people': max_people,
              'mates': None if mates is None else mates.params.to_dict(),
              'mode': mode, 'driver': driver,
              'multiway': None if mw is None else dict(vars(mw.params), phased=mw.phased),
              'switch_rate': sw_info,
              **search_kw}
    if driver == 'dense':
        from . import dense as Dn
        kw = dict(dense_kw or {})
        skw = dict(search_kw)
        if 'time_limit' in skw:
            kw.setdefault('block_time_limit', skw.pop('time_limit'))
        L3 = Dn.infer_pedigrees_dense(
            L2, res, blocks=blocks, verbose=verbose,
            multiway={'mw': mw, 'mode': mode, 'delta': delta, 'search_delta': search_delta,
                      'weights': weights, 'mates': mates}, **kw, **skw)
        L3.params = dict(params, dense=dict(L3.params))
        return L3
    rows_by = Se._block_rows(L2, res)
    if blocks is None:
        blocks = [b.block for b in L2.blocks if b.uncertain.size or rows_by.get(b.block)]
    post = res.post.copy()
    searched = np.zeros(post.shape[0], dtype=bool)
    out = {}
    for b in blocks:
        if max_people is not None and L2.blocks[b].reps.size > max_people:
            continue
        br = layer3_block(L2, res, b, rows_by.get(b, []), mw, mode=mode, delta=delta,
                          search_delta=search_delta, weights=weights, mates=mates,
                          **search_kw)
        out[b] = br
        for r, p in br.pair_post.items():
            post[r] = p
            searched[r] = True
        if verbose:
            print('block %d: %d people, %d kept, residual %.2g, %.2fs + %.2fs' % (
                b, br.stats['n_people'], br.n_pedigrees, br.residual, br.stats['seconds'],
                br.stats['multiway_seconds']), flush=True)
    return Se.Layer3(blocks=out, post=post, searched=searched, params=params, _res=res,
                     _L2=L2)
