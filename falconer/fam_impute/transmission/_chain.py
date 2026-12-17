r"""Stage B of `transmission`: the chain over transmission states on the crossover scale
(TM-2; design `descent_design.md` 3.2-3.5, 4.3, 4.5.2).

**The model.**  Along a chromosome the tracked states $\mathbf s$ of a compiled pedigree move
by events (`CompiledPedigree.events`): a crossover in a meiosis at rate 1 per Morgan of its
transmitting parent's map (female or male; the orientation bit of an unoriented couple swaps
them), a label switch at the person's switch rate.  Events are independent Poisson processes
(Haldane, D-0078), so the chain is reversible with the uniform law over the compiled states as
its stationary law.  The data are the observation track (`Track`): the pair codes of the
genotyped people per interval between breakpoints.  Inside interval $j$ the state may move only
within the compatible set $C_j$ (hidden moves), at a breakpoint exactly one event happens
(weight: its local rate), in a merged window up to `kmax` events (weights: Haldane
probabilities over the window):
$$\alpha^+_j=\alpha_j\exp(\ell_j Q_{C_jC_j}),\qquad
  \alpha_{j+1}(\mathbf s')=\sum_{\mathbf s\to\mathbf s'}\alpha^+_j(\mathbf s)\,\lambda_e(b_{j+1}).$$
$Q_{CC}$ is the generator restricted to the compatible set: off-diagonal entries are the
events' lengths over the interval (each on its own map), and the diagonal loses the length of
every event, so the mass lost is the probability that something observable happened.  Over an
interval the generator uses each map's integrated length (exact when the maps are
proportional along the interval; the exact time-ordered product differs only through the
variation of the female-to-male ratio inside one interval).

**Rooted forward-backward (4.5.2).**  The full compatible set is enumerated only at the root,
the interval with the smallest compatible set among the `n_start` intervals with the most
active segments.  Since the chain is reversible, the chromosome is a two-branch tree at the
root.  Per branch: a filter outward from the root that reaches new states only by `closure`
(one-event moves inside the compatible set) and by the events at breakpoints, and prunes, after
every step, the lightest states whose total weight is at most `prune` (their mass is
reported); then the backward messages inward on the same live sets.  The root's posterior is
$\pi\,e\,L\,R$; the posterior at every other site is a re-run of the filter from the root with
the other branch's message folded in, on the stored operators.  The normalizer is
$Z_H=\Pr(\text{segments}\mid H)$: a density of the observed segments, complete and comparable
between pedigrees: the start weight is $2^{-B}$ over the tracked states (fixed bits have
prior mass 1 on their value; constant bits take their prior), the survival between breakpoints
is in the restricted exponential, and each point breakpoint contributes its event's local rate
as a density per Morgan (of sex-averaged position); no constant is dropped.  A merged window
(tolerance > 0) contributes the probability of its events over the window instead, the same
for every pedigree given the segments.  `log_z_const` is $\log Z_H$ given each value of the
constant bits (the orientation bits), without their prior.  After a restart, $\log Z_H$ is the
sum over the pieces between restarts, each with its own start weight: it is reported, with the
restarts' count and positions, but it is **not comparable between pedigrees** (a pedigree that
needs a restart is not penalized for the contradiction).

**Limits (D-0079 with 4.5.2).**  The live states after pruning are bounded by `max_live`, and
the search steps (candidate states tested against an observation: enumeration at the root,
closures, breakpoint successors) by `max_steps`; reaching either raises `LimitExceeded`, and the
caller falls back (degree cap 2).  Steps are **algorithm steps** (D-0110): the work the plain
algorithm would do, whatever is replayed or skipped (`_states` module notes), so a limit stops
the chain at the same point in every implementation.  **Restart (3.4):** when no compatible
state is reached at a breakpoint, the chain restarts there from the stationary law on the new
compatible set and the event is counted.

**CPU-robust pruning.**  The weights differ between CPU types in their last bits (numpy's and
OpenBLAS's kernels differ by instruction set), so a decision on floating-point weights must not
turn on that noise; the live sets, the discarded mass's states and the step counts are then the
same on every CPU.  Pruning is the one such decision of the exact chain (the searches, closures
and limits are combinatorial).  States the model makes exactly equal in weight (symmetries of
the pedigree) come out tied up to that noise, and the lightest-first cut used to fall inside
such a group, dropping the part that the noise happened to sort first.  So the sorted normalized
weights are split into **tie groups** (a neighbor at most `_TIE_RTOL` times the larger weight
plus `_TIE_ATOL` above the previous one joins its group), and inside a group the states are
ordered by index, not by weight (a live set's order is CPU-independent: sorted by state key in
the exact chain, class order in the lumped chain); the cut is then the usual one, the lightest
states in that order whose cumulative weight is at most `prune`.  Bit-equal ties were already
ordered by index, so the result changes only where the cut fell inside a group of weights tied
up to noise but not bit-equal.  The tolerances sit at least 40 times above the noise measured
between Xeon E5-2683 v4 and Xeon 8468 nodes (at most about 5e-16 absolute on weights below
1e-4, 1e-14 near 1) and below the gaps between weights that differ for a reason.  The
cumulative weight at the cut was never within 1e-5 (relative) of `prune` on the phase-B
benches, about 1e5 times the noise of that sum, so the threshold itself needs no tolerance.
The lumped chain's finite-state projection breaks ties the same way when it adds the heaviest
absorbing class.  (Decisions with `prune=0`, which keep the states of positive weight, are not
made robust: there a weight that is zero up to noise can survive on one CPU only.)

**The exponential of the hidden moves (TM-7).**  Without links, with the C kernel, the
generator $Q_{CC}=O-\mathrm{diag}(L)$ ($O$ the symmetric rates of the flips that stay in the
closure, $L$ each state's total rate) is never formed as a matrix: $e^{Q}x$ is applied to each
vector by uniformization, $\sum_k \mathrm{Pois}(k;\mu)P^kx$ with $\mu=\max L$ and
$P=I+Q/\mu\ge0$ (`_kernel.Generator`, K10).  Every term is nonnegative, so each entry is
accurate to a few ulps relative, where the dense eigendecomposition is accurate to about 1e-16
of the largest entry; the cost is a few sparse products per application instead of a cubic
eigendecomposition (and `dense_max` no longer applies).  The two agree to about 1e-15 absolute
on the weights; the arithmetic is plain C, the same on every CPU.  The breakpoint step's
entries are applied with `np.bincount` (`_Coo`), which sums in another order than scipy's
sparse product: the last bits differ, below the pruning tie tolerances.  With links, or
without the kernel, the dense (`eigh`) and sparse (`expm_multiply`) paths stay.

**Impossible intervals** (an observation no state matches) cannot be restarted into; they are
dropped from the track (`run_chain`).  They are found by **probes**, a search for one state of
each interval.  With `probes='lazy'` (the default, D-0110) the chain first runs without probing;
on exact input there is nothing to find, and the probes, which cost most of the time on dense
pedigrees, are never run.  The first time the chain proves an interval impossible (a restart
into it, or every root candidate, finds no state), every interval is probed and the chain is
rerun without the impossible ones.  Every step is charged to `max_steps`, those of an abandoned
run included.  `probes='all'` probes every interval before the chain (the previous rule).  The
two give the same result wherever both finish; 'lazy' charges fewer steps when no interval is
impossible, so it can finish where 'all' reaches the step limit, and it never runs probes 'all'
would not.

**Masked regions** (design `J3_soft_evidence_design.md` section 11; `_track` module notes).  A
masked transition is the merged-window transition over the region: the observation inside is
ignored and up to $k$ events happen, with their Haldane probabilities over the region's length.
$k$ is the smallest number, at most `mask_kmax`, whose tail (the probability of more than $k$
events, the events independent, each at its largest probability over the orientation bits) is
at most `mask_tail`; a region where no such $k$ exists, or whose expansion reaches
`closure_cap`, is crossed by a restart on the far side.  These **mask restarts** (allowed with
on_contradiction='fail' too) are counted apart from the restarts of contradictions (diagnostics 'mask_restarts', 'mask_restart_pos'),
and like them they make log Z a sum over pieces.  The choice of $k$ is computed with scalar
`math` on the map values, so it is the same on every CPU.  With soft evidence no edit stays
open across a masked region (`_soft`).  Diagnostics 'masked_regions', 'masked_cm' and
'mask_k' (per region the $k$ used, -1 for a restart).

**Label evidence (3.3).**  `origin_prior` is a likelihood at the chromosome's start and
`origin_evidence` at its records' midpoints, on "haplotype 1 is truly maternal"
$=\sigma_i\oplus o$; switches are events.  A labeled person who shares no segment with the
window on a chromosome has a free label there: her bit is fixed and her label posterior comes
from her own evidence (`two_state_posterior`).

Sites.  Every interval has a site at its start and its end, and knots at most `knot_cm` apart
inside; posteriors (and the transmission map) are reported at the sites.

**Links (TM-2c, design 3.4.2).**  A link value bit flips at a rate that depends on its own
value (entering or leaving), so each link event has a pair of maps, entering at an even index
and leaving at the next, and the bit that says the direction plays the part of an orientation
bit in choosing between them (`ev_orient`).  The stationary law is then the uniform law over
the other bits times each group's law over its values (`link_weight`): the start weight, the
restart weight and log Z use it, the dense exponential is taken of the symmetrized generator
$D^{1/2}QD^{-1/2}$ ($D$ the stationary weights, the chain being reversible), the sparse one
pushes forward with $Q^\top$, and a merged window's backward pass uses each event's
probability at the state it leads to.
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
import scipy.sparse as sps
from scipy.sparse.linalg import expm_multiply

from ._compile import KIND_MEIOSIS, KIND_LINK
from ._states import LimitExceeded
from ._track import WINDOW, RESTART, MASKED
from . import _kernel

__all__ = ['ChainOptions', 'ChainSpec', 'ChainResult', 'run_chain', 'prepare_track', 'Prepared',
           'two_state_posterior', 'ChainError']

# tie tolerance of pruning (module notes, "CPU-robust pruning"): two normalized weights are
# tied when they differ by at most _TIE_RTOL times the larger plus _TIE_ATOL
_TIE_RTOL = 1e-11
_TIE_ATOL = 1e-13


class ChainError(Exception):
    """The chain cannot run: an interval whose observation no state matches."""


class _Impossible(ChainError):
    """The chain found intervals whose observation no state matches (a restart into one, or
    every root candidate): `intervals`, indices into the runner's track."""

    def __init__(self, msg, intervals):
        super().__init__(msg)
        self.intervals = [int(j) for j in intervals]


@dataclass
class ChainOptions:
    """Options of the chain (module notes).

    max_live    live states per site after pruning (D-0079's limit)
    max_steps   search steps per chromosome (algorithm steps, module notes)
    prune       per step, the lightest states whose total normalized weight is at most this
                are dropped (0: exact)
    n_start     candidate root intervals (the most active segments)
    start_steps search steps per candidate root enumeration
    knot_cm     largest distance between sites inside an interval (default 20 cM, D-0179: the
                readout interpolates linearly between sites; 5 cM gave the same theta)
    dense_max   live sets up to this size use a dense matrix exponential (with links or
                without the kernel; module notes)
    closure_cap a closure larger than this many states stops the chain ('live')
    on_contradiction  'restart' (default, design 3.4) or 'fail' (raise `ChainError`)
    probes      how impossible intervals are found (module notes): 'lazy' (default) or 'all'
    root        force the root interval (tests: the result does not depend on it)
    soft        the error model of called segments (J-3, `_soft.SoftModel`): the chain runs on
                edited observations (`_soft` module notes); None (default): the strict chain
    mask_kmax   most events across a masked region (module notes, "Masked regions")
    mask_tail   a masked region is crossed with the fewest events (at most mask_kmax) whose
                tail probability is at most this; else by a restart on the far side

  The lumped chain (TM-2b, `_lumped`; `run_chain(chain='lumped')`):
    lump_seed   states enumerated at a root candidate or a restart to seed its classes
    lump_enum   a class's states are enumerated (the compiler's search on the configuration) up
                to this many; past it the class's size is estimated (`_lumped`)
    lump_enum_steps  search steps per class enumeration
    lump_samples  a class's event shares are computed on all its states up to this many, else
                on a uniform sample of this many
    lump_max_steps  class evaluations (states whose class is computed) per chromosome
    lump_root_cap   classes per root candidate or restart (a larger set is truncated)
    lump_root_tries root candidates tried (at least n_start)
    lump_fsp_tol    mass a hidden move may lose to classes not yet reached (finite-state
                projection, `_lumped`); what is lost is counted as discarded

    The limits' defaults (D-0122, the phase-B precision sweep's S16V4L4): max_live 4e4,
    max_steps 8e7, start_steps 8e6, lump_max_steps 8e7, lump_root_cap 1600; four times the
    earlier live and lumped limits and sixteen times the earlier step limits, which the
    compiled kernels (`_kernel`) make affordable."""
    max_live: int = 40_000
    max_steps: int = 80_000_000
    prune: float = 1e-6
    n_start: int = 5
    start_steps: int = 8_000_000
    knot_cm: float = 20.0
    dense_max: int = 300
    closure_cap: int = 100000
    on_contradiction: str = 'restart'
    probes: str = 'lazy'
    root: int = None
    soft: object = None
    mask_kmax: int = 3
    mask_tail: float = 1e-3
    lump_seed: int = 2000
    lump_enum: int = 20000
    lump_enum_steps: int = 2_000_000
    lump_samples: int = 512
    lump_max_steps: int = 80_000_000
    lump_root_cap: int = 1600
    lump_root_tries: int = 10
    lump_fsp_tol: float = 1e-7
    uexp_tail: float = 1e-18
    beam_k: int = None

    @classmethod
    def preset(cls, name='exact', **overrides):
        """Build `ChainOptions` from a named preset ('exact'/'default', or 'fast'/'phase2')."""
        nm = str(name).strip().lower()
        if nm in ('exact', 'default'):
            return cls(**overrides)
        if nm in ('fast', 'phase2'):
            kw = dict(uexp_tail=1e-12, beam_k=512, lump_samples=128, lump_enum=2000)
            kw.update(overrides)
            return cls(**kw)
        raise ValueError("unknown ChainOptions preset %r (expected 'exact' or 'fast'/'phase2')" % (name,))


@dataclass
class ChainSpec:
    """What the chain needs besides the track.

    sp         `StateSpace` (with its fixed bits)
    maps       list of `PiecewiseMap`: 0 female, 1 male, then one per label-switch process
    ev_base    (E,) map of each event (meiosis: its parent's sex in the graph; label: its map)
    ev_orient  (E,) orientation bit that swaps a meiosis event's sex (-1 none)
    evidence   list of (position cM, label bit, orientation bit or -1, prob): likelihood
               factors prob / 1 - prob on "haplotype 1 maternal" (sigma xor o)
    n_fixed    fixed bits (prior mass 1 on their value)
    const_prior  the prior of the constant bits (the orientation bits, which no event flips):
               a table {tuple of values in `const_bits` order: probability} over their joint
               values (missing combinations have probability 0), or {bit: P(bit = 1)} for
               independent bits; default uniform
    links      per link group of the compiled pedigree: dict(bits (values' bits), pi_off,
               pi (stationary weights of the values)); empty without links"""
    sp: object
    maps: list
    ev_base: np.ndarray
    ev_orient: np.ndarray
    evidence: list = field(default_factory=list)
    n_fixed: int = 0
    const_prior: dict = field(default_factory=dict)
    links: list = field(default_factory=list)

    @property
    def n_link_bits(self):
        return int(sum(len(g['bits']) for g in self.links))

    def link_weight(self, P):
        """(k,) stationary weight of the link values of states P (1 without links)."""
        out = np.ones(P.shape[0])
        for g in self.links:
            bits = np.stack([self.sp.bit(P, b) for b in g['bits']], axis=1).astype(bool)
            w = np.full(P.shape[0], g['pi_off'])
            for q in range(bits.shape[1]):
                w = np.where(bits[:, q], g['pi'][q], w)
            out *= w
        return out

    @property
    def const_bits(self):
        """The free constant bits (orientation bits not fixed)."""
        return [int(b) for b in self.sp.cp._orient_bits if int(b) not in self.sp.fixed]

    @classmethod
    def build(cls, sp, sexmaps, chrom, labels=None, ids=None, label_maps=None,
              const_prior=None):
        """A spec for one chromosome: `sexmaps` (`SexMaps`), the `LabelModel` and the ids of
        the observed people (for the labels' switch maps and evidence).  label_maps: {node:
        PiecewiseMap} to override."""
        cp = sp.cp
        L = sexmaps.length(chrom)
        maps = [sexmaps.sex_map(chrom, 0), sexmaps.sex_map(chrom, 1)]
        node_id = {}
        if ids is not None:
            for j, v in enumerate(cp.observed.tolist()):
                node_id[v] = ids[j]
        lmap = {}
        ev = cp.events
        base = np.zeros(len(ev), np.int64)
        orient = np.full(len(ev), -1, np.int64)
        from ._maps import PiecewiseMap
        for k, e in enumerate(ev):
            if e.kind == KIND_MEIOSIS:
                base[k] = int(e.sex0) if e.sex0 >= 0 else 0
                orient[k] = int(e.orient)
            elif e.kind == KIND_LINK:
                continue                         # below, after the label maps
            else:
                v = int(e.person)
                if v not in lmap:
                    if label_maps is not None and v in label_maps:
                        pm = label_maps[v]
                    elif labels is not None and v in node_id:
                        pm = labels.switch_map(node_id[v], chrom, L)
                    else:
                        pm = PiecewiseMap([0, L], [0, 0])
                    lmap[v] = len(maps)
                    maps.append(pm)
                base[k] = lmap[v]
        # link events (TM-2c): (enter, leave) maps at an even index, the direction bit
        lgroups = []
        if cp.links:
            from ._links import group_law, leave_map, scaled
            if len(maps) % 2:
                maps.append(PiecewiseMap([0, L], [0, 0]))
            pair_maps = {}
            for g, G in enumerate(cp.links):
                law = G['meta']
                if law is None:
                    raise ValueError('link %d has no law (LinkInput.meta)' % g)
                pi_off, pi = group_law(law, G['doubles'])
                lgroups.append(dict(bits=list(G['bits']), pi_off=float(pi_off), pi=pi))
                npair = len(G['pairs'])
            for k, e in enumerate(ev):
                if e.kind != KIND_LINK:
                    continue
                G, gl = cp.links[e.link], lgroups[e.link]
                law = G['meta']
                npair = len(G['pairs'])
                q = e.side                       # the value whose bit is the direction bit
                if q < 0:                        # single k1 <-> single k2 (k1's bit)
                    k1, k2 = G['switches'][-1 - q]
                    key = (e.link, 'switch', k1, k2)
                    if key not in pair_maps:
                        pair_maps[key] = len(maps)
                        maps += [leave_map(sexmaps, chrom, law.switch.get((k2, k1), (0.0, 0.0))),
                                 leave_map(sexmaps, chrom, law.switch.get((k1, k2), (0.0, 0.0)))]
                    base[k] = pair_maps[key]
                    orient[k] = int(e.dirbit)
                    continue
                if q < npair:                    # off <-> single q
                    ratio = gl['pi'][q] / gl['pi_off']
                    lm_c = law.pairs[e.value]
                else:                            # single (the other pair) <-> double
                    k1, k2 = G['doubles'][q - npair]
                    other = k1 if e.value == k2 else k2
                    ratio = gl['pi'][q] / gl['pi'][other]
                    lm_c = law.total(e.value)
                key = (e.link, e.value, q, round(float(ratio), 15))
                if key not in pair_maps:
                    lm = leave_map(sexmaps, chrom, lm_c)
                    pair_maps[key] = len(maps)
                    maps += [scaled(lm, ratio), lm]
                base[k] = pair_maps[key]
                orient[k] = int(e.dirbit)
        evid = []
        if labels is not None and ids is not None:
            for v, b in cp.label_bit.items():
                if b in sp.fixed:
                    continue
                pid = node_id.get(v)
                if pid is None:
                    continue
                o = int(cp.label_orientation.get(b, -1))
                p0 = labels.prior(pid)
                if p0 != 0.5:
                    evid.append((0.0, b, o, p0))
                for x, pr in labels.evidence(pid, chrom):
                    evid.append((x, b, o, pr))
        cpri = {}
        for k, v in (const_prior or {}).items():
            cpri[tuple(int(x) for x in k) if isinstance(k, tuple) else int(k)] = float(v)
        return cls(sp, maps, base, orient, evid, len(sp.fixed), cpri, lgroups)

    def const_weight(self, P):
        """(k,) prior of the constant bits' values of states P."""
        cb = self.const_bits
        out = np.ones(P.shape[0])
        if not cb:
            return out
        cv = np.stack([self.sp.bit(P, b) for b in cb], axis=1).astype(np.int64)
        joint = {k: v for k, v in self.const_prior.items() if isinstance(k, tuple)}
        if joint:
            if any(len(k) != len(cb) for k in joint):
                raise ValueError('a joint prior needs one value per constant bit %s' % cb)
            code = cv @ (1 << np.arange(len(cb)))
            tab = np.zeros(1 << len(cb))
            for k, v in joint.items():
                tab[int(np.dot(k, 1 << np.arange(len(cb))))] = v
            return tab[code]
        for q, b in enumerate(cb):
            p1 = self.const_prior.get(b, 0.5)
            out *= np.where(cv[:, q] == 1, p1, 1.0 - p1)
        return out


@dataclass
class ChainResult:
    """One chromosome's chain.

    log_z        log Z_H (natural log): the density of the observed segments (module notes);
                 after a restart, the sum over the pieces between restarts
    log_z_const  {values of the constant bits (tuple, in `const_bits` order): log Z_H given
                 them} (one entry, key (), without constant bits)
    const_bits   the constant bits
    pos          (K,) site positions (cM); interval (K,) their intervals, in `track`
    track        the track the sites refer to: the input, or the input without the intervals
                 no state can explain (`run_chain`)
    live, post   per site: the live states (packed) and their posterior weights
    orientation  {orientation bit: P(bit = 1)}
    diagnostics  dict: root, root_size, candidates, steps, max_live, discarded, restarts,
                 restart_pos [(lo, hi)], restart_skipped_cm, skipped [(lo, hi)] (spans
                 dropped as impossible), skipped_cm, skipped_pairs [(start, end, pairs)]
                 (for up to 20 impossible intervals, the pairs whose observation alone makes
                 them impossible), states (sum of live sizes over sites),
                 limits (max_live, max_steps, prune); masked regions (module notes):
                 mask_restarts, mask_restart_pos, masked_regions, masked_cm, mask_k,
                 observed_cm (the length of the intervals, unmasked and not dropped)"""
    log_z: float
    pos: np.ndarray
    interval: np.ndarray
    live: list
    post: list
    orientation: dict
    diagnostics: dict
    log_z_const: dict = None
    const_bits: list = None
    track: object = None


def two_state_posterior(pos, switch_map, prior, evidence):
    """P(sigma = 1) at positions `pos` (sorted, cM) of a two-state label with flips on
    `switch_map`, P(sigma = 1) = `prior` at 0 and `evidence` [(x, prob)] (applied at the
    nearest site at or before x); also the log-likelihood of the evidence."""
    pos = np.asarray(pos, float)
    K = pos.size
    em = np.ones((K, 2))
    em[0] *= (1 - prior, prior)
    for x, pr in evidence:
        k = int(np.clip(np.searchsorted(pos, x, side='right') - 1, 0, K - 1))
        em[k] *= (1 - pr, pr)
    cum = switch_map.at(pos) / 100.0
    pf = 0.5 * (1 - np.exp(-2 * np.diff(cum)))
    a = np.zeros((K, 2))
    ll = 0.0
    v = em[0].copy()
    for k in range(K):
        if k:
            v = np.array([v[0] * (1 - pf[k - 1]) + v[1] * pf[k - 1],
                          v[1] * (1 - pf[k - 1]) + v[0] * pf[k - 1]]) * em[k]
        s = v.sum()
        ll += np.log(s)
        v = v / s
        a[k] = v
    b = np.ones(2)
    out = np.zeros(K)
    for k in range(K - 1, -1, -1):
        g = a[k] * b
        out[k] = g[1] / g.sum()
        if k:
            bb = b * em[k]
            b = np.array([bb[0] * (1 - pf[k - 1]) + bb[1] * pf[k - 1],
                          bb[1] * (1 - pf[k - 1]) + bb[0] * pf[k - 1]])
            b /= b.sum()
    return out, ll


# ---- operators ------------------------------------------------------------------------------

class _Op:
    """A step of the chain from the live states of one site (src) to the next (dst).
    fwd(v) maps a vector on src to dst; back(v) a vector on dst to src."""

    def restrict(self, kept):
        raise NotImplementedError


class _Mat(_Op):
    def __init__(self, M):
        self.M = M.tocsr()

    def fwd(self, v):
        return self.M.T @ v

    def back(self, v):
        return self.M @ v

    def restrict(self, kept):
        self.M = self.M[:, kept].tocsr()


class _Coo(_Op):
    """A sparse step from COO entries (src row, dst column, weight), applied with bincount
    (no scipy matrix: the steps are small and many)."""

    def __init__(self, rows, cols, data, n_src, n_dst):
        self.r, self.c, self.d = rows, cols, data
        self.ns, self.nd = int(n_src), int(n_dst)

    def fwd(self, v):
        return np.bincount(self.c, weights=self.d * v[self.r], minlength=self.nd)

    def back(self, v):
        return np.bincount(self.r, weights=self.d * v[self.c], minlength=self.ns)

    def restrict(self, kept):
        new = np.full(self.nd, -1, np.int64)
        new[kept] = np.arange(kept.size)
        nc = new[self.c]
        sel = nc >= 0
        self.r, self.c, self.d = self.r[sel], nc[sel], self.d[sel]
        self.nd = int(kept.size)


class _Dense(_Op):
    def __init__(self, E, src_idx):
        self.E = E[src_idx]                           # rows: src, columns: the closure set

    def fwd(self, v):
        return v @ self.E

    def back(self, v):
        return self.E @ v

    def restrict(self, kept):
        self.E = np.ascontiguousarray(self.E[:, kept])


class _Sparse(_Op):
    def __init__(self, A, src_idx, n):
        self.A, self.src_idx, self.n = A, src_idx, n
        self.AT = A.T.tocsr()
        self.kept = np.arange(n)

    def fwd(self, v):
        x = np.zeros(self.n)
        x[self.src_idx] = v
        return expm_multiply(self.AT, x)[self.kept]

    def back(self, v):
        x = np.zeros(self.n)
        x[self.kept] = v
        return expm_multiply(self.A, x)[self.src_idx]

    def restrict(self, kept):
        self.kept = self.kept[kept]


class _Unif(_Op):
    """exp(A) of the hidden moves without links (K10, `_kernel.Generator`): applied to vectors
    by uniformization, never formed; fwd and back are the same product, A being symmetric."""

    def __init__(self, gen, src_idx):
        self.g, self.src_idx = gen, np.ascontiguousarray(src_idx, np.int64)
        self.kept = np.arange(gen.n, dtype=np.int64)

    def fwd(self, v):
        return self.g.expm_io(self.src_idx, v, self.kept)

    def back(self, v):
        return self.g.expm_io(self.kept, v, self.src_idx)

    def restrict(self, kept):
        self.kept = np.ascontiguousarray(self.kept[kept], np.int64)


class _Window(_Op):
    """A merged window: the product over the active events e of F_e = (1 - p_e) I + p_e X_e
    (X_e flips event e's bits; Haldane p_e from the window's length on e's map), keeping at most
    kmax events in all when kmax >= 0.  The F_e commute and are symmetric (an event never flips
    an orientation bit, so p_e(s) = p_e(s ^ mask_e)), so fwd and back are the same expansion run
    from either end.  Vectors are pushed through the events one at a time over (state, count)
    entries, so no (source, state) table is formed; the entries are capped at `cap`."""

    def __init__(self, runner, src, lens, act, kmax, dst, cap, reverse=False):
        self.r, self.src, self.lens, self.act = runner, src, lens, act
        self.kmax, self.dst, self.cap = kmax, dst, cap
        # going leftward the operator is the time reversal of the left-to-right product: the
        # same events in reverse order (the same as forward unless link events, whose flip
        # probabilities depend on the state, make the factors not commute)
        self.reverse = bool(reverse)

    def _p(self, S, e):
        """Probability of event e's flip over the window from states S: a two-state chain
        with the rate from S and the rate back (equal except for link events)."""
        mi = self.r._mapidx(S)[:, e]
        l1 = self.lens[mi]
        if not self.r.link_ev[e]:
            return 0.5 * (1.0 - np.exp(-2.0 * l1))
        l2 = self.lens[mi ^ 1]
        tot = l1 + l2
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(tot > 0, l1 / np.where(tot > 0, tot, 1) * (1.0 - np.exp(-tot)), 0.0)

    def push(self, S, w, transpose=False):
        """(states, weights) after the events, from (states, weights) before them;
        transpose=True applies the transposed operator (the backward pass: events in the
        opposite order, each flip weighted by its probability at the state it leads to)."""
        sp, kmax = self.r.sp, self.kmax
        c = np.zeros(S.shape[0], np.int64)
        order = self.act[::-1] if (transpose != self.reverse) else self.act
        for e in order:
            p = self._p(S, e)
            pf = self._p(S ^ sp.event_masks[e], e) if (transpose and self.r.link_ev[e]) else p
            go = pf > 0
            if kmax >= 0:
                go &= c < kmax
            Sn = S[go] ^ sp.event_masks[e]
            wn, cn = w[go] * pf[go], c[go] + 1
            if self.r.link_ev[e]:
                ok = sp.valid(Sn)                # a link value never jumps to another
                Sn, wn, cn = Sn[ok], wn[ok], cn[ok]
            S = np.concatenate([S, Sn])
            w = np.concatenate([w * (1.0 - p), wn])
            c = np.concatenate([c, cn])
            if kmax >= 0:
                key = np.concatenate([S, c.astype('<i8').view(np.uint8).reshape(-1, 8)], axis=1)
            else:
                key = S
            kk = np.ascontiguousarray(key).view(np.dtype((np.void, key.shape[1]))).ravel()
            _, first, inv = np.unique(kk, return_index=True, return_inverse=True)
            w = np.bincount(inv.ravel(), weights=w, minlength=first.size)
            S, c = S[first], c[first]
            if S.shape[0] > self.cap:
                raise LimitExceeded('live', 'window expansion')
        return S, w

    def _to(self, S, w, target):
        U, inv = self.r.sp.unique(S)
        wu = np.bincount(inv, weights=w, minlength=U.shape[0])
        out = np.zeros(target.shape[0])
        i = self.r.sp.lookup(U, target)
        out[i >= 0] = wu[i[i >= 0]]
        return out

    def fwd(self, v):
        return self._to(*self.push(self.src, np.asarray(v, float)), self.dst)

    def back(self, v):
        return self._to(*self.push(self.dst, np.asarray(v, float), transpose=True), self.src)

    def restrict(self, kept):
        self.dst = self.dst[kept]


class _Restart(_Op):
    def __init__(self, n_src, pi):
        self.n_src, self.pi = n_src, pi

    def fwd(self, v):
        return v.sum() * self.pi

    def back(self, v):
        return np.full(self.n_src, float(self.pi @ v))

    def restrict(self, kept):
        self.pi = self.pi[kept]


# ---- the chain ------------------------------------------------------------------------------

class _Runner:
    def __init__(self, spec, track, opts):
        self.spec, self.track, self.o = spec, track, opts
        self.sp = spec.sp
        sp = self.sp
        self.steps = 0
        self.restarts = 0
        self.discarded = 0.0
        self.max_live = 0
        E = len(sp.cp.events)
        self.E = E
        self.free = np.array([sp.event_free[k] and sp.cp.events[k].mask != 0
                              for k in range(E)], bool) if E else np.zeros(0, bool)
        self.const = spec.const_bits
        self.log_prior = -np.log(2.0) * (sp.B - spec.n_fixed - len(self.const)
                                         - spec.n_link_bits)
        self.link_ev = np.array([e.kind == KIND_LINK for e in sp.cp.events], bool) if E else \
            np.zeros(0, bool)
        self.has_links = bool(spec.links)
        self.restart_pos = []
        self.mask_restarts = 0
        self.mask_restart_pos = []
        self._mask_k = {}
        self._mask_restarted = set()
        self.pos, self.itv = self._sites(track, opts)
        self.K = self.pos.size
        self.first = np.r_[True, self.itv[1:] != self.itv[:-1]]
        # evidence per site: at the start site of the interval holding the position
        self.site_ev = [[] for _ in range(self.K)]
        starts = np.flatnonzero(self.first)
        for x, b, o, pr in spec.evidence:
            j = int(np.clip(np.searchsorted(track.start, x, side='right') - 1, 0, track.J - 1))
            self.site_ev[int(starts[j])].append((b, o, pr))
        self.cum = np.array([m.at(self.pos) for m in spec.maps]) / 100.0     # (n_maps, K)

    # -- helpers --------------------------------------------------------------------------

    def _knots(self, a, b):
        """Number of steps between the sites of an interval [a, b] (0: one site)."""
        return max(1, int(np.ceil((b - a) / self.o.knot_cm))) if b > a else 0

    def _sites(self, track, opts):
        """(positions, interval) of the sites: every interval's start and end, and knots at
        most `knot_cm` apart inside."""
        pos, itv = [], []
        for j in range(track.J):
            a, b = float(track.start[j]), float(track.end[j])
            n = self._knots(a, b)
            xs = [a] if n == 0 else list(np.linspace(a, b, n + 1))
            pos += xs
            itv += [j] * len(xs)
        return np.array(pos), np.array(itv, np.int64)

    def _mapidx(self, P):
        """(k, E) map index of every event for states P."""
        sp, spec = self.sp, self.spec
        mi = np.broadcast_to(spec.ev_base, (P.shape[0], self.E)).copy()
        for ob in np.unique(spec.ev_orient[spec.ev_orient >= 0]).tolist():
            sel = spec.ev_orient == ob
            mi[:, sel] ^= sp.bit(P, ob)[:, None].astype(np.int64)
        return mi

    def _active(self, vals):
        """Events usable with per-map values `vals` (any state's map value positive)."""
        spec = self.spec
        ok = vals[spec.ev_base] > 0
        o = spec.ev_orient >= 0
        ok[o] |= vals[spec.ev_base[o] ^ 1] > 0
        return np.flatnonzero(self.free & ok)

    def _emit(self, k, P):
        out = np.ones(P.shape[0])
        sp = self.sp
        for b, o, pr in self.site_ev[k]:
            t = sp.bit(P, b)
            if o >= 0:
                t = t ^ sp.bit(P, o)
            out *= np.where(t == 1, pr, 1.0 - pr)
        return out

    def _pi(self, P):
        """Start weights: 1/2 per tracked bit, the prior of each constant bit, the
        stationary law of each link group."""
        return np.exp(self.log_prior) * self.spec.const_weight(P) * self.spec.link_weight(P)

    def _budget(self):
        return self.o.max_steps - self.steps

    def _count(self, n):
        self.steps += int(n)
        if self.steps > self.o.max_steps:
            raise LimitExceeded('steps')

    def _enumerate(self, j, cap=None, max_steps=None):
        P, st, stopped = self.sp.start(self.track.codes[j], cap=cap, max_steps=max_steps)
        return P, st, stopped

    # -- operators ------------------------------------------------------------------------

    @staticmethod
    def _components(n, r0, c0):
        """Connected component ids (n,) and count of an undirected graph with edges (r0, c0)."""
        if n <= 1:
            return np.zeros(n, np.int32), int(n)
        parent = list(range(n))
        for u, v in zip(r0.tolist(), c0.tolist()):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            if u != v:
                parent[u] = v
        roots = {}
        comp = np.empty(n, np.int32)
        for i in range(n):
            u = i
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            cid = roots.get(u)
            if cid is None:
                cid = roots[u] = len(roots)
            comp[i] = cid
        return comp, len(roots)

    def _hidden(self, k, src, alpha, codes=None):
        """Hidden moves from site k to k+1 (same interval), inside the compatible set of
        `codes` (default: the interval's)."""
        sp = self.sp
        lens = self.cum[:, k + 1] - self.cum[:, k]
        act = self._active(lens)
        j = int(self.itv[k])
        if act.size == 0:
            return _Mat(sps.identity(src.shape[0], format='csr')), src, alpha.copy()
        cj = self.track.codes[j] if codes is None else codes
        h = sp._kernel()
        # Hoisted interval closure reuse (exact): when stepping across knots within the same
        # interval with the same active events and every connected component hit by src, the
        # closure S and CSR topology are identical to the previous knot's.
        hc = getattr(self, '_hid_cache', None) if (codes is None and not self.has_links) else None
        if (hc is not None and hc['j'] == j and hc['sidx'] is not None
                and np.array_equal(hc['act'], act) and src.shape[0]):
            sidx = hc['sidx']
            if hc['n_comp'] <= 1 or np.unique(hc['comp'][sidx]).size == hc['n_comp']:
                S, n = hc['S'], hc['n']
                mi = hc['mi']
                ell = lens[mi]
                r0, c0, q0 = hc['r0'], hc['c0'], hc['q0']
                w0 = ell[r0, q0]
                L = ell.sum(axis=1)
                if not (np.isfinite(w0).all() and np.isfinite(L).all()):
                    raise ChainError('non-finite map length between %.6g and %.6g cM'
                                     % (self.pos[k], self.pos[k + 1]))
                if h is not None:
                    op = _Unif(_kernel.Generator(h.lib, n, r0, c0, w0, L,
                                                 uexp_tail=getattr(self.o, 'uexp_tail', 1e-18)),
                               np.ascontiguousarray(sidx, np.int64))
                    return op, S, np.maximum(op.fwd(alpha), 0.0)
                idx = np.arange(n)
                rows = np.concatenate([r0, idx])
                cols = np.concatenate([c0, idx])
                vals = np.concatenate([w0, -L])
                A = sps.csr_matrix((vals, (rows, cols)), shape=(n, n))
                if n <= self.o.dense_max:
                    Ad = A.toarray()
                    w, V = np.linalg.eigh(Ad)
                    Ex = (V * np.exp(w)) @ V.T
                    np.maximum(Ex, 0.0, out=Ex)
                    op = _Dense(Ex, sidx)
                else:
                    op = _Sparse(A, sidx, n)
                return op, S, np.maximum(op.fwd(alpha), 0.0)
        if h is not None and not self.has_links and src.shape[0]:
            # K11 (`_kernel.hidden`): closure, generator and source indices in one call; K10
            # for the exponential (module notes)
            st, status, size, S, g, sidx, bad = _kernel.hidden(
                h, src, cj, act, self.spec.ev_base, self.spec.ev_orient, lens,
                self._budget(), self.o.closure_cap, uexp_tail=getattr(self.o, 'uexp_tail', 1e-18))
            if status == 1:
                raise LimitExceeded('steps', 'closure')
            if status == 2:
                raise LimitExceeded('live', 'closure of %d states' % size)
            self._count(st)
            if bad:
                raise ChainError('non-finite map length between %.6g and %.6g cM'
                                 % (self.pos[k], self.pos[k + 1]))
            if codes is None and getattr(self, '_hoist_enabled', False):
                r0, c0, q0 = _kernel.flip_entries(h, S, act)
                mi = _kernel.mapidx(h, S, act, self.spec.ev_base, self.spec.ev_orient)
                comp, n_comp = self._components(S.shape[0], r0, c0)
                self._hid_cache = dict(j=j, act=act.copy(), S=S, n=S.shape[0], comp=comp,
                                       n_comp=n_comp, r0=r0, c0=c0, q0=q0, mi=mi,
                                       sidx=np.arange(S.shape[0], dtype=np.int64))
            op = _Unif(g, sidx)
            return op, S, np.maximum(op.fwd(alpha), 0.0)
        S, st = sp.closure(src, cj, act, budget=self._budget(), cap=self.o.closure_cap)
        self._count(st)
        n = S.shape[0]
        fast = h is not None and not self.has_links
        mi = _kernel.mapidx(h, S, act, self.spec.ev_base, self.spec.ev_orient) if fast else \
            self._mapidx(S)[:, act]
        ell = lens[mi]
        if self.has_links:
            # a link event into a state that is not valid (one value straight to another) is
            # not a move of the chain: no rate
            for q, e in enumerate(act.tolist()):
                if self.link_ev[e]:
                    ell[:, q] *= sp.valid(S ^ sp.event_masks[e])
        idx = np.arange(n)
        if fast:
            # K6 (`_kernel.flip_entries`) for the entries, K10 (`_kernel.Generator`) for the
            # exponential: uniformization, applied to vectors (module notes)
            r0, c0, q0 = _kernel.flip_entries(h, S, act)
            w0 = ell[r0, q0]
            L = ell.sum(axis=1)
            if not (np.isfinite(w0).all() and np.isfinite(L).all()):
                raise ChainError('non-finite map length between %.6g and %.6g cM'
                                 % (self.pos[k], self.pos[k + 1]))
            if codes is None and getattr(self, '_hoist_enabled', False):
                comp, n_comp = self._components(n, r0, c0)
                self._hid_cache = dict(j=j, act=act.copy(), S=S, n=n, comp=comp, n_comp=n_comp,
                                       r0=r0, c0=c0, q0=q0, mi=mi,
                                       sidx=np.arange(n, dtype=np.int64))
            op = _Unif(_kernel.Generator(h.lib, n, r0, c0, w0, L,
                                         uexp_tail=getattr(self.o, 'uexp_tail', 1e-18)),
                       np.ascontiguousarray(sp.lookup(S, src), np.int64))
            return op, S, np.maximum(op.fwd(alpha), 0.0)
        else:
            rows_e, cols_e, qs_e, vals_e = [], [], [], []
            for q, e in enumerate(act.tolist()):
                part = sp.lookup(S, S ^ sp.event_masks[e])
                sel = part >= 0
                r_q = idx[sel]
                rows_e.append(r_q)
                cols_e.append(part[sel])
                qs_e.append(np.full(r_q.size, q, np.int64))
                vals_e.append(ell[sel, q])
            r0 = np.concatenate(rows_e) if rows_e else np.zeros(0, np.int64)
            c0 = np.concatenate(cols_e) if cols_e else np.zeros(0, np.int64)
            q0 = np.concatenate(qs_e) if qs_e else np.zeros(0, np.int64)
            w0 = np.concatenate(vals_e) if vals_e else np.zeros(0, np.float64)
            L = ell.sum(axis=1)
            rows = np.concatenate([r0, idx])
            cols = np.concatenate([c0, idx])
            vals = np.concatenate([w0, -L])
            if codes is None and not self.has_links and getattr(self, '_hoist_enabled', False):
                comp, n_comp = self._components(n, r0, c0)
                self._hid_cache = dict(j=j, act=act.copy(), S=S, n=n, comp=comp, n_comp=n_comp,
                                       r0=r0, c0=c0, q0=q0, mi=mi,
                                       sidx=np.arange(n, dtype=np.int64))
        A = sps.csr_matrix((vals, (rows, cols)), shape=(n, n))
        src_idx = sp.lookup(S, src)
        if not np.isfinite(vals).all():
            raise ChainError('non-finite map length between %.6g and %.6g cM'
                             % (self.pos[k], self.pos[k + 1]))
        if n <= self.o.dense_max:
            # numpy's eigh (LAPACK syevd): scipy's default driver (syevr) has failed with
            # "Internal Error" on some valid symmetric generators here.  With links the
            # generator is reversible, not symmetric: symmetrize by the stationary weights
            Ad = A.toarray()
            if self.has_links:
                d = np.sqrt(self.spec.link_weight(S))
                Ad = Ad * d[:, None] / d[None, :]
                Ad = 0.5 * (Ad + Ad.T)
            w, V = np.linalg.eigh(Ad)
            Ex = (V * np.exp(w)) @ V.T
            if self.has_links:
                Ex = Ex / d[:, None] * d[None, :]
            np.maximum(Ex, 0.0, out=Ex)
            op = _Dense(Ex, src_idx)
        else:
            op = _Sparse(A, src_idx, n)
        return op, S, np.maximum(op.fwd(alpha), 0.0)

    def _jump(self, k, src, alpha, j_next, x):
        """A point breakpoint at x: exactly one event, into interval j_next."""
        sp = self.sp
        rates = self._rates(x)
        act = self._active(rates)
        if act.size == 0 or src.shape[0] == 0:
            return None
        h = sp._kernel()
        if h is not None and sp.incremental and not (self.has_links and sp.lazy):
            # K5 (`_kernel.jump`): the same moves, distinct states, check and entries in C
            nu, U, er, ec, ed = _kernel.jump(h, src, act, self.spec.ev_base,
                                             self.spec.ev_orient, rates,
                                             self.track.codes[j_next],
                                             self.track.codes[int(self.itv[k])])
            self._count(nu)
            if U.shape[0] == 0:
                return None
            op = _Coo(er, ec, ed, src.shape[0], U.shape[0])
            return op, U, np.maximum(op.fwd(alpha), 0.0)
        mi = self._mapidx(src)[:, act]
        lam = rates[mi]                                                # (k, Ea)
        cand = (src[:, None, :] ^ sp.event_masks[act][None, :, :]).reshape(-1, sp.nbytes)
        w = lam.reshape(-1)
        si = np.repeat(np.arange(src.shape[0]), act.size)
        ev = np.tile(act, src.shape[0])
        keep = w > 0
        cand, w, si, ev = cand[keep], w[keep], si[keep], ev[keep]
        codes = self.track.codes[j_next]
        if self.has_links and sp.lazy:
            cand, w, si = self._composite(cand, w, si, ev)
            U, inv = sp.unique(cand)
            self._count(U.shape[0])
            ok = sp.consistent(U, codes)
        else:
            # single-event moves from live states that match this interval's codes
            U, first, inv = sp.unique(cand, return_index=True)
            self._count(U.shape[0])
            ok = sp.consistent_moves(src, si[first], U, ev[first], codes,
                                     prev=self.track.codes[int(self.itv[k])])
        if not ok.any():
            return None
        newi = np.cumsum(ok) - 1
        m = ok[inv]
        M = sps.csr_matrix((w[m], (si[m], newi[inv[m]])), shape=(src.shape[0], int(ok.sum())))
        op = _Mat(M)
        return op, U[ok], np.maximum(op.fwd(alpha), 0.0)

    def _rates(self, x):
        """Per-map local rates (slopes) at x: for the transitions' left ends, all at once on
        first use (the same arithmetic as one slope call per map and position)."""
        jr = getattr(self, '_jr', None)
        if jr is None:
            X = np.asarray(self.track.lo, float)
            R = np.array([m.slope(X) for m in self.spec.maps], float).reshape(-1, X.size)
            jr = self._jr = {float(X[j]): np.ascontiguousarray(R[:, j]) for j in range(X.size)}
        r = jr.get(float(x))
        return r if r is not None else np.array([m.slope(x) for m in self.spec.maps], float)

    def _composite(self, cand, w, si, ev):
        """Lazy links (`StateSpace.lazy`): a lazy chain holds a link off while it is not
        needed, so *off* stands for "off, or on where nothing observed shows it" (the dormant
        value lumped with off, as configurations are in design 4.5.3).  A window event can
        then make a dormant value visible, or hide one: with each candidate after a window
        event, the same state with one group turned on to value v (weight times
        pi_v / pi_off: the lumped state's chance of being in v) or turned off (weight times 1).
        The consistency check keeps only the moves the observation needs."""
        sp, spec = self.sp, self.spec
        base = ~self.link_ev[ev]
        C, W, I = [cand], [w], [si]
        bc, bw, bi = cand[base], w[base], si[base]
        if not bc.shape[0]:
            return cand, w, si
        for g in spec.links:
            bits = g['bits']
            on = np.zeros(bc.shape[0], bool)
            for b in bits:
                on |= sp.bit(bc, b).astype(bool)
            off = np.flatnonzero(~on)
            for q, b in enumerate(bits):
                t = bc[off].copy()
                t[:, b >> 3] |= np.uint8(1 << (b & 7))
                C.append(t)
                W.append(bw[off] * (g['pi'][q] / g['pi_off']))
                I.append(bi[off])
            onr = np.flatnonzero(on)
            if onr.size:
                t = bc[onr].copy()
                for b in bits:
                    t[:, b >> 3] &= np.uint8(0xFF ^ (1 << (b & 7)))
                C.append(t)
                W.append(bw[onr])
                I.append(bi[onr])
        return np.concatenate(C), np.concatenate(W), np.concatenate(I)

    def _window(self, k, src, alpha, j_next, lo, hi, kmax, reverse=False):
        """A merged window [lo, hi]: up to kmax events (Haldane probabilities)."""
        sp = self.sp
        lens = np.array([(m.at(hi) - m.at(lo)) / 100.0 for m in self.spec.maps])
        act = self._active(lens).tolist()
        op = _Window(self, src, lens, act, kmax, None, self.o.closure_cap, reverse)
        S, _ = op.push(src, np.ones(src.shape[0]))
        U, _ = sp.unique(S)
        self._count(U.shape[0])
        ok = sp.consistent(U, self.track.codes[j_next])
        if not ok.any():
            return None
        op.dst = U[ok]
        return op, op.dst, np.maximum(op.fwd(alpha), 0.0)

    def _restart(self, src, j_next, where=None):
        if self.o.on_contradiction == 'fail' and not getattr(self, '_masking', False):
            raise ChainError('no compatible state is reached at %s' % (where,))
        P, st, stopped = self._enumerate(j_next, cap=self.o.max_live,
                                         max_steps=max(1, min(self.o.start_steps, self._budget())))
        self._count(st)
        if stopped is not None:
            raise LimitExceeded('live' if stopped == 'cap' else 'steps', 'restart')
        if P.shape[0] == 0:
            raise _Impossible('no state matches the observation of interval %d' % j_next,
                              [j_next])
        self.restarts += 1
        if where is not None:
            self.restart_pos.append(where)
        return _Restart(src.shape[0], self._pi(P)), P

    def _step(self, k, kn, src, alpha):
        """The operator from site k to site kn (kn = k +- 1), the dst live set and the
        propagated (not yet emitted) weights."""
        lo_k, hi_k = min(k, kn), max(k, kn)
        if self.itv[lo_k] == self.itv[hi_k]:
            # hidden moves: the operator is symmetric, so the same in both directions
            return self._hidden_dir(lo_k, src, alpha)
        j = int(self.itv[lo_k])                       # transition j -> j+1
        jn = int(self.itv[kn])
        tr = self.track
        if tr.kind[j] == RESTART:
            op, P = self._restart(src, jn, (float(tr.lo[j]), float(tr.hi[j])))
            return op, P, op.fwd(alpha)
        if tr.kind[j] == MASKED:
            return self._masked(k, kn, src, alpha, j, jn)
        if tr.kind[j] == WINDOW:
            r = self._window(k, src, alpha, jn, tr.lo[j], tr.hi[j], int(tr.kmax[j]), kn < k)
        else:
            r = self._jump(k, src, alpha, jn, float(tr.lo[j]))
        if r is None:
            op, P = self._restart(src, jn, (float(tr.lo[j]), float(tr.hi[j])))
            return op, P, op.fwd(alpha)
        return r

    def _hidden_dir(self, lo_k, src, alpha):
        return self._hidden(lo_k, src, alpha)

    # -- masked regions -------------------------------------------------------------------

    def mask_k(self, j):
        """The most events across the masked transition j (module notes), or None: restart."""
        if j in self._mask_k:
            return self._mask_k[j]
        import math
        tr, spec, o = self.track, self.spec, self.o
        lo, hi = float(tr.lo[j]), float(tr.hi[j])
        lens = [(float(m.at(hi)) - float(m.at(lo))) / 100.0 for m in spec.maps]
        kmax = int(o.mask_kmax)
        # tail of the number of events: a Poisson-binomial law, by its first kmax + 2 terms
        dist = [1.0] + [0.0] * (kmax + 1)
        for e in self._active(np.array(lens, float)).tolist():
            mis = [int(spec.ev_base[e])]
            if spec.ev_orient[e] >= 0:
                mis.append(mis[0] ^ 1)
            if self.link_ev[e]:
                p = max(1.0 - math.exp(-lens[mi]) for mi in mis)
            else:
                p = max(0.5 * (1.0 - math.exp(-2.0 * lens[mi])) for mi in mis)
            for n in range(kmax + 1, 0, -1):
                dist[n] = dist[n] * (1.0 - p) + dist[n - 1] * p
            dist[0] *= 1.0 - p
        k, acc = None, 0.0
        for n in range(kmax + 1):
            acc += dist[n]
            if 1.0 - acc <= o.mask_tail:
                k = n
                break
        self._mask_k[j] = k
        return k

    def _mask_restart(self, src, jn, where):
        """A restart on the far side of a masked region, counted apart from contradictions."""
        n0 = len(self.restart_pos)
        self._masking = True                  # not a contradiction: allowed with 'fail' too
        try:
            op, P = self._restart(src, jn, where)
        finally:
            self._masking = False
        self.restarts -= 1
        del self.restart_pos[n0:]
        self.mask_restarts += 1
        self.mask_restart_pos.append(where)
        return op, P

    def _masked(self, k, kn, src, alpha, j, jn):
        """The masked transition j (module notes): a merged window of at most `mask_k(j)`
        events, else a restart on the far side."""
        tr = self.track
        where = (float(tr.lo[j]), float(tr.hi[j]))
        km = self.mask_k(j)
        r = None
        if km is not None and src.shape[0]:
            try:
                r = self._window(k, src, alpha, jn, where[0], where[1], int(km), kn < k)
                if r is not None:
                    # the backward pass expands from the far side: check it fits too
                    r[0].back(np.ones(r[1].shape[0]))
            except LimitExceeded as e:
                if e.what != 'live':
                    raise
                r = None
        if r is None:
            self._mask_restarted.add(j)
            op, P = self._mask_restart(src, jn, where)
            return op, P, op.fwd(alpha)
        return r

    def _mask_diag(self):
        tr = self.track
        mr = [tuple(map(float, x)) for x in getattr(tr, 'masked_regions', ())]
        ks = [(-1 if (self._mask_k.get(j) is None or j in self._mask_restarted)
               else int(self._mask_k[j]))
              for j in np.flatnonzero(np.asarray(tr.kind) == MASKED).tolist()]
        return dict(mask_restarts=int(self.mask_restarts),
                    mask_restart_pos=list(self.mask_restart_pos), masked_regions=mr,
                    masked_cm=float(sum(b - a for a, b in mr)), mask_k=ks,
                    observed_cm=float(np.sum(np.asarray(tr.end) - np.asarray(tr.start))))

    def _prune(self, a):
        """Indices kept after pruning a normalized vector, and the mass dropped."""
        if a.size <= 1:
            return np.arange(a.size), 0.0
        bk = getattr(self.o, 'beam_k', None)
        use_beam = bk is not None and int(bk) > 0 and a.size > int(bk)
        if self.o.prune <= 0 and not use_beam:
            return np.flatnonzero(a > 0), float(a[a <= 0].sum())
        r = _kernel.prune(a, self.o.prune, _TIE_RTOL, _TIE_ATOL, beam_k=bk)   # K12
        if r is not None:
            return r
        o = np.argsort(a, kind='stable')
        s = a[o]
        # tie groups (module notes, "CPU-robust pruning"): sorted neighbors closer than the
        # tie tolerance are one group; inside a group the states go in index order
        grp = np.r_[0, np.cumsum(np.diff(s) > _TIE_RTOL * s[1:] + _TIE_ATOL)]
        o = o[np.lexsort((o, grp))]
        c = np.cumsum(a[o])
        if self.o.prune > 0:
            nd = int(np.searchsorted(c, self.o.prune, side='right'))
        else:
            nd = int(np.searchsorted(a[o], 0.0, side='right'))
        if use_beam and a.size - nd > int(bk):
            nd = a.size - int(bk)
        nd = min(nd, a.size - 1)
        keep = np.sort(o[nd:])
        return keep, float(c[nd - 1]) if nd > 0 else 0.0

    def filter(self, k0, root, a0, direction):
        """Filter outward from site k0 (direction +1 or -1): live sets, operators, weights."""
        live = {k0: root}
        ops = {}
        s0 = float(a0.sum())
        if not s0 > 0:
            raise ChainError('zero normalizer: the observation has probability zero')
        a = a0 / s0
        alphas = {k0: a}
        self._hid_cache = None
        self._hoist_enabled = (type(self) is _Runner)
        k = k0
        while 0 <= k + direction < self.K:
            kn = k + direction
            same_itv = self.itv[min(k, kn)] == self.itv[max(k, kn)]
            if not same_itv:
                self._hid_cache = None
            op, P, an = self._step(k, kn, live[k], a)
            an = an * self._emit(kn, P)
            s = an.sum()
            if not s > 0:
                self._hid_cache = None
                op, P = self._restart(live[k], int(self.itv[kn]), (float(self.pos[min(k, kn)]),
                                                                  float(self.pos[max(k, kn)])))
                an = op.fwd(a) * self._emit(kn, P)
                s = an.sum()
                if not s > 0:
                    raise ChainError('no weight after a restart')
            an = an / s
            keep, dropped = self._prune(an)
            if keep.size < an.size:
                op.restrict(keep)
                P = P[keep]
                an = an[keep] / an[keep].sum()
                self.discarded += dropped
                if self._hid_cache is not None and same_itv:
                    if isinstance(op, (_Unif, _Dense, _Sparse)):
                        self._hid_cache['sidx'] = keep
                    else:
                        self._hid_cache = None
            elif self._hid_cache is not None and same_itv and isinstance(op, (_Unif, _Dense, _Sparse)):
                self._hid_cache['sidx'] = np.arange(P.shape[0], dtype=np.int64)
            if P.shape[0] > self.o.max_live:
                raise LimitExceeded('live', '%d states at site %d' % (P.shape[0], kn))
            self.max_live = max(self.max_live, P.shape[0])
            live[kn] = P
            ops[k] = op
            alphas[kn] = an
            a = an
            k = kn
        self._hid_cache = None
        self._hoist_enabled = False
        return live, ops, alphas

    def backward(self, k0, live, ops, direction):
        """Messages toward the root: msg[k] = P(data beyond k | s_k) (scaled), and the sum of
        the log scales."""
        ks = sorted(live, reverse=(direction > 0))       # from the far end to the root
        msg = {ks[0]: np.ones(live[ks[0]].shape[0])}
        logs = 0.0
        for k in ks[1:]:
            kn = k + direction
            v = ops[k].back(self._emit(kn, live[kn]) * msg[kn])
            s = v.max() if v.size else 0.0
            if not s > 0:
                v = np.ones_like(v)
                s = 1.0
            logs += np.log(s)
            msg[k] = v / s
        return msg, logs

    def rerun(self, k0, live, ops, init, msg, direction):
        """Posterior at every site of one branch: the filter from the root with `init`
        (normalized), on the stored operators, times the branch's messages."""
        post = {}
        a = init / init.sum()
        g = a * msg[k0]
        post[k0] = g / g.sum()
        k = k0
        while (k + direction) in live:
            kn = k + direction
            a = ops[k].fwd(a) * self._emit(kn, live[kn])
            s = a.sum()
            a = a / s if s > 0 else a
            g = a * msg[kn]
            gs = g.sum()
            post[kn] = g / gs if gs > 0 else g
            k = kn
        return post

    def _root_candidates(self):
        """Candidate root intervals: the most active segments, then the longest."""
        tr, o = self.track, self.o
        order = np.lexsort((-(tr.end - tr.start), -tr.n_active))
        return order[:max(1, o.n_start)].tolist() if o.root is None else [int(o.root)]

    def _choose_root(self):
        """(root interval, its live states, the candidates tried): the smallest compatible set
        among the candidates."""
        o = self.o
        best = None
        tried = []
        for j in self._root_candidates():
            P, st, stopped = self._enumerate(j, cap=o.max_live, max_steps=o.start_steps)
            self._count(st)
            tried.append((int(j), int(P.shape[0]), stopped))
            if stopped is None and P.shape[0] and (best is None or P.shape[0] < best[1].shape[0]):
                best = (j, P)
        if best is None:
            if all(t[1] == 0 and t[2] is None for t in tried):
                raise _Impossible('no state matches the observation at the start',
                                  [t[0] for t in tried])
            raise LimitExceeded('start', str(tried))
        return best[0], best[1], tried

    def _const_tab(self):
        """(1 << len(self.const),) float64 prior lookup table for `const_weight`."""
        cb = self.const
        if not cb:
            return np.ones(1, dtype=np.float64)
        n = 1 << len(cb)
        joint = {k: v for k, v in self.spec.const_prior.items() if isinstance(k, tuple)}
        if joint:
            if any(len(k) != len(cb) for k in joint):
                raise ValueError('a joint prior needs one value per constant bit %s' % cb)
            tab = np.zeros(n, dtype=np.float64)
            w = 1 << np.arange(len(cb))
            for k, v in joint.items():
                tab[int(np.dot(k, w))] = v
            return tab
        tab = np.ones(n, dtype=np.float64)
        codes = np.arange(n, dtype=np.int64)
        for q, b in enumerate(cb):
            p1 = self.spec.const_prior.get(b, 0.5)
            tab *= np.where((codes >> q) & 1, p1, 1.0 - p1)
        return tab

    def _run_c(self, h, j0, k0, root, tried):
        """Fused C execution of `_Runner.run()` via `tm_run_chain` (no links, no WINDOW/MASKED)."""
        tr, o, sp, spec = self.track, self.o, self.sp, self.spec
        if sp._kplan[1] is None:
            sp._kplan[1] = _kernel.SearchPlan(h, sp.fixed)
        splan = sp._kplan[1]
        J = int(tr.J)
        n_maps = len(spec.maps)
        if J > 1:
            X = np.asarray(tr.lo, dtype=np.float64)
            rates = np.ascontiguousarray(
                np.array([m.slope(X) for m in spec.maps], dtype=np.float64).reshape(n_maps, J - 1).T
            )
        else:
            rates = np.zeros((0, n_maps), dtype=np.float64)
        # CSR site evidence
        evid_ptr = np.zeros(self.K + 1, dtype=np.int32)
        eb_l, eo_l, epr_l = [], [], []
        for k, evs in enumerate(self.site_ev):
            for b, ob, pr in evs:
                eb_l.append(int(b))
                eo_l.append(int(ob))
                epr_l.append(float(pr))
            evid_ptr[k + 1] = len(eb_l)
        evid_b = np.array(eb_l, dtype=np.int32)
        evid_o = np.array(eo_l, dtype=np.int32)
        evid_pr = np.array(epr_l, dtype=np.float64)
        const_bits = np.array(self.const, dtype=np.int32)
        const_tab = self._const_tab()
        rc = _kernel.run_chain_c(
            h, splan, self.K, J, n_maps,
            self.itv, self.pos, tr.codes, tr.kind, tr.lo, tr.hi,
            self.cum, rates,
            spec.ev_base, spec.ev_orient, self.free,
            evid_ptr, evid_b, evid_o, evid_pr,
            const_bits, const_tab, self.log_prior, k0, root,
            o.max_live, o.max_steps, o.start_steps, o.closure_cap, self.steps,
            o.prune, _TIE_RTOL, _TIE_ATOL, o.on_contradiction == 'fail',
            uexp_tail=o.uexp_tail, beam_k=o.beam_k,
        )
        self.steps = rc['steps']
        st = rc['status']
        if st != 0:
            if st == 1:
                if rc['err_int0'] == 1:
                    raise LimitExceeded('live', 'closure of %d states' % rc['err_int1'])
                if rc['err_int0'] == 2:
                    raise LimitExceeded('live', '%d states at site %d' % (rc['err_int1'], int(rc['err_d0'])))
                raise LimitExceeded('live', 'restart')
            if st == 2:
                if rc['err_int0'] == 1:
                    raise LimitExceeded('steps', 'closure')
                if rc['err_int0'] == 3:
                    raise LimitExceeded('steps', 'restart')
                raise LimitExceeded('steps')
            if st == 3:
                raise ChainError('no compatible state is reached at %s'
                                 % ((rc['err_d0'], rc['err_d1']),))
            if st == 4:
                jn = rc['err_int0']
                raise _Impossible('no state matches the observation of interval %d' % jn, [jn])
            if st == 5:
                raise ChainError('zero normalizer: the observation has probability zero')
            if st == 6:
                raise ChainError('non-finite map length between %.6g and %.6g cM'
                                 % (rc['err_d0'], rc['err_d1']))
            raise ChainError('no weight after a restart')
        self.max_live = rc['max_live']
        self.discarded = rc['discarded']
        self.restarts = rc['restarts']
        self.restart_pos = rc['rpos']
        log_z = rc['log_z']
        site_off = rc['site_off']
        all_words = rc['all_words']
        all_post = rc['all_post']
        all_packed = _kernel.to_packed(all_words, sp.nbytes)
        live = [all_packed[site_off[k]:site_off[k + 1]] for k in range(self.K)]
        post = [all_post[site_off[k]:site_off[k + 1]] for k in range(self.K)]
        # log Z given the constant bits: use msgR0, msgL0 and exact log_z
        lzc = {}
        if self.const:
            e0 = self._emit(k0, root)
            msgL0, msgR0 = rc['msgL0'], rc['msgR0']
            w0 = self._pi(root) * e0 * msgR0 * msgL0
            z0 = float(w0.sum())
            ls_sum = log_z - float(np.log(z0))
            cv = np.stack([sp.bit(root, b) for b in self.const], axis=1)
            base = np.exp(self.log_prior) * e0 * msgR0 * msgL0
            for vals in {tuple(int(x) for x in r) for r in cv}:
                m = np.all(cv == np.array(vals), axis=1)
                zc = float(base[m].sum())
                lzc[vals] = float(np.log(zc) + ls_sum) if zc > 0 else -np.inf
        else:
            lzc[()] = float(log_z)
        g0 = post[k0]
        orient = {}
        for b in sp.cp._orient_bits:
            if b in sp.fixed:
                orient[b] = float(sp.fixed[b])
            else:
                orient[b] = float(g0[sp.bit(root, b) == 1].sum())
        lim = dict(max_live=int(o.max_live), max_steps=int(o.max_steps), prune=float(o.prune))
        if o.beam_k is not None:
            lim['beam_k'] = int(o.beam_k)
        if o.uexp_tail != 1e-18:
            lim['uexp_tail'] = float(o.uexp_tail)
        diag = dict(root=int(j0), root_size=int(root.shape[0]), candidates=tried,
                    steps=int(self.steps), max_live=int(self.max_live),
                    discarded=float(self.discarded), restarts=int(self.restarts),
                    restart_pos=list(self.restart_pos),
                    restart_skipped_cm=float(sum(h_ - l_ for l_, h_ in self.restart_pos)),
                    limits=lim,
                    states=int(rc['total_states']), sites=int(self.K),
                    intervals=int(tr.J))
        diag.update(self._mask_diag())
        if self.restarts or self.mask_restarts:
            diag['log_z_pieces'] = True
        res = ChainResult(float(log_z), self.pos, self.itv, live, post, orient, diag, lzc,
                          list(self.const))
        res._c_words = all_words
        res._c_post = all_post
        res._c_off = site_off
        return res

    def run(self):
        tr, o, sp = self.track, self.o, self.sp
        # the root: the smallest compatible set among the intervals with most active segments
        j0, root, tried = self._choose_root()
        k0 = int(np.flatnonzero(self.itv == j0)[0])
        h = sp._kernel()
        if (type(self) is _Runner and h is not None and not self.has_links
                and sp.memo and sp.incremental and len(self.const) <= 16
                and _Runner.filter is _BASE_FILTER and _Runner.backward is _BASE_BACKWARD
                and _Runner.rerun is _BASE_RERUN
                and not (tr.kind.size and np.any((tr.kind == WINDOW) | (tr.kind == MASKED)))):
            return self._run_c(h, j0, k0, root, tried)
        self.max_live = root.shape[0]
        pi = self._pi(root)
        e0 = self._emit(k0, root)
        pie0 = pi * e0
        # Run left branch (filter(-1) + backward(-1)) BEFORE right branch so filter(+1) starts
        # directly from pi * e0 * msgL[k0] and skips rerun(+1) for all root sizes.
        liveL, opsL, alphaL = self.filter(k0, root, pie0, -1)
        msgL, lsL = self.backward(k0, liveL, opsL, -1)
        a0R = pie0 * msgL[k0]
        if not a0R.sum() > 0:
            raise ChainError('zero normalizer: the observation has probability zero')
        liveR, opsR, alphaR = self.filter(k0, root, a0R, +1)
        msgR, lsR = self.backward(k0, liveR, opsR, +1)
        w0 = pie0 * msgR[k0] * msgL[k0]
        z0 = w0.sum()
        if not z0 > 0:
            # a zero normalizer (every state of the root has zero weight once the branches'
            # messages are applied): no posterior exists, restarting cannot help; never 'ok'
            # with log Z = -inf and NaN posteriors
            raise ChainError('zero normalizer: the observation has probability zero')
        log_z = np.log(z0) + lsR + lsL
        # log Z given the constant bits: the root's states split by their values
        lzc = {}
        if self.const:
            cv = np.stack([sp.bit(root, b) for b in self.const], axis=1)
            # Z given the values: the uniform start weight over the other bits, no prior
            base = np.exp(self.log_prior) * e0 * msgR[k0] * msgL[k0]
            for vals in {tuple(int(x) for x in r) for r in cv}:
                m = np.all(cv == np.array(vals), axis=1)
                zc = base[m].sum()
                lzc[vals] = float(np.log(zc) + lsR + lsL) if zc > 0 else -np.inf
        else:
            lzc[()] = float(log_z)
        # Right branch posteriors directly from alphaR * msgR (no rerun(+1)!)
        postR = {k0: w0 / z0}
        for k in range(k0 + 1, self.K):
            g = alphaR[k] * msgR[k]
            gs = g.sum()
            postR[k] = g / gs if gs > 0 else g
        # Left branch posteriors: skip rerun(-1) when root has 1 state, k0 == K - 1, or
        # msgR[k0] is constant on positive-weight root states
        pos_r = pie0 > 0
        mR0 = msgR[k0][pos_r]
        skip_L = (root.shape[0] == 1) or (k0 == self.K - 1) or (mR0.size == 0) or np.all(mR0 == mR0[0])
        if skip_L:
            postL = {k0: postR[k0]}
            for k in range(k0):
                g = alphaL[k] * msgL[k]
                gs = g.sum()
                postL[k] = g / gs if gs > 0 else g
        else:
            postL = self.rerun(k0, liveL, opsL, pie0 * msgR[k0], msgL, -1)
        live = [None] * self.K
        post = [None] * self.K
        for k in range(self.K):
            if k >= k0:
                live[k], post[k] = liveR[k], postR[k]
            else:
                live[k], post[k] = liveL[k], postL[k]
        g0 = post[k0]
        orient = {}
        for b in sp.cp._orient_bits:
            if b in sp.fixed:
                orient[b] = float(sp.fixed[b])
            else:
                orient[b] = float(g0[sp.bit(root, b) == 1].sum())
        lim = dict(max_live=int(o.max_live), max_steps=int(o.max_steps), prune=float(o.prune))
        if o.beam_k is not None:
            lim['beam_k'] = int(o.beam_k)
        if o.uexp_tail != 1e-18:
            lim['uexp_tail'] = float(o.uexp_tail)
        diag = dict(root=int(j0), root_size=int(root.shape[0]), candidates=tried,
                    steps=int(self.steps), max_live=int(self.max_live),
                    discarded=float(self.discarded), restarts=int(self.restarts),
                    restart_pos=list(self.restart_pos),
                    restart_skipped_cm=float(sum(h - l for l, h in self.restart_pos)),
                    limits=lim,
                    states=int(sum(x.shape[0] for x in live)), sites=int(self.K),
                    intervals=int(tr.J))
        diag.update(self._mask_diag())
        if self.restarts or self.mask_restarts:
            diag['log_z_pieces'] = True
        return ChainResult(float(log_z), self.pos, self.itv, live, post, orient, diag, lzc,
                           list(self.const))


_BASE_FILTER = _Runner.filter
_BASE_BACKWARD = _Runner.backward
_BASE_RERUN = _Runner.rerun


def impossible_intervals(sp, track, max_steps=500_000, skip=None):
    """(J,) bool: intervals whose observation no state matches (the search for one state ends
    empty; a search stopped by `max_steps` counts as possible), and the search steps.
    skip: (J,) bool intervals not searched (reported False)."""
    bad = np.zeros(track.J, bool)
    steps = 0
    for j in range(track.J):
        if skip is not None and skip[j]:
            continue
        P, st, stopped = sp.start(track.codes[j], cap=1, max_steps=max_steps)
        steps += int(st)
        bad[j] = P.shape[0] == 0 and stopped is None
    return bad, steps


def _beyond_one_person(sp, track, bad, max_steps=500_000):
    """(J,) bool: the intervals of `bad` that stay impossible with all the pairs of any one
    person unconstrained (no edits of one person's pairs, such as the truncations one phase
    switch makes, can explain them; this covers any single pair's edit), and the search
    steps."""
    out = bad.copy()
    steps = 0
    people = np.unique(np.r_[sp.pair_a, sp.pair_b]).tolist()
    for j in np.flatnonzero(bad).tolist():
        for i in people:
            codes = track.codes[j].copy()
            codes[(sp.pair_a == i) | (sp.pair_b == i)] = -1
            P, st, stopped = sp.start(codes, cap=1, max_steps=max_steps)
            steps += int(st)
            if P.shape[0] or stopped is not None:
                out[j] = False
                break
    return out, steps


def culprit_pairs(sp, track, bad, max_steps=500_000):
    """For up to 20 impossible intervals (`bad`, in order): (start, end, the pairs whose
    observation alone makes the interval impossible: with that pair unconstrained a state
    is found, or the search stops at `max_steps`), and the search steps."""
    steps = 0
    out = []
    for j in np.flatnonzero(bad)[:20].tolist():
        c = []
        for p in np.flatnonzero(track.codes[j] >= 0).tolist():
            codes = track.codes[j].copy()
            codes[p] = -1
            P, st, stopped = sp.start(codes, cap=1, max_steps=max_steps)
            steps += int(st)
            if P.shape[0] or stopped is not None:
                c.append(int(p))
        out.append((float(track.start[j]), float(track.end[j]), c))
    return out, steps


class Prepared:
    """What the runs on one chromosome's track know about its impossible intervals
    (`prepare_track`): the intervals found so far (`bad`), whether every interval has been
    searched (`probed`), the culprit pairs once found, and the search steps charged to the
    exact chain for finding them and for its abandoned runs (`steps`).  A run that finds an
    impossible interval adds it here, so a later run on the same object (the lumped chain
    after the exact chain, `trace_pedigree`) starts from what the earlier run found."""

    def __init__(self, track):
        self.track = track
        self.bad = np.zeros(track.J, bool)
        self.probed = False
        self.culprits = None
        self.steps = 0


def _probe_steps(opts):
    return max(1, min(opts.start_steps, opts.max_steps))


def prepare_track(spec, track, opts=None):
    """The probe of `run_chain` before any run: a `Prepared` to pass to the runs on (spec,
    track).  With probes='all' every interval is searched here (raises `ChainError` with
    on_contradiction='fail' when one matches no state); with 'lazy' nothing is searched until a
    run meets an impossible interval (module notes)."""
    opts = opts or ChainOptions()
    if opts.probes not in ('lazy', 'all'):
        raise ValueError("probes must be 'lazy' or 'all'")
    if opts.soft is not None and opts.probes != 'lazy':
        raise ValueError("soft evidence finds impossible intervals lazily (probes='lazy'): an "
                         "interval no state matches may still be explained by edits")
    p = Prepared(track)
    if opts.probes == 'all':
        sp, ms = spec.sp, _probe_steps(opts)
        p.bad, p.steps = impossible_intervals(sp, track, ms)
        p.culprits, st = culprit_pairs(sp, track, p.bad, ms)
        p.steps += st
        p.probed = True
        if opts.on_contradiction == 'fail' and p.bad.any():
            raise ChainError('%d of %d intervals match no state' % (int(p.bad.sum()), track.J))
    return p


def run_chain(spec, track, opts=None, chain='exact', prepared=None):
    """Run the chain of one chromosome (module notes): a `ChainResult`.

    An interval whose observation no state matches (segments the window's pedigree cannot
    explain: relatedness through people outside the window, or contradictory calls) cannot be
    restarted into.  With on_contradiction='restart' such intervals are dropped: the chain
    restarts at the next interval it can explain, the dropped spans are reported (diagnostics
    'skipped', 'skipped_cm', and in 'restart_pos' with their length), and the sites refer to
    the reduced track (`ChainResult.track`).  With 'fail' they raise `ChainError`.  Raises
    `LimitExceeded` when a limit is reached.  How the impossible intervals are found is
    `opts.probes` (module notes); diagnostics 'reruns' counts the runs abandoned on finding
    one.

    chain     'exact' (the chain over transmission states) or 'lumped' (the chain over copy
              configurations, design 4.5.3, TM-2b: `_lumped`; for imputation, not for
              comparing pedigrees); 'lumped-state' runs the lumped machinery with every state
              its own class (equal to 'exact'; a test of the machinery).  The lumped chain
              counts its own steps (`lump_max_steps`), not the probe's.
    prepared  a `Prepared` from `prepare_track` on (spec, track, opts): runs on one object
              share the impossible intervals found (and update it)"""
    opts = opts or ChainOptions()
    if chain not in ('exact', 'lumped', 'lumped-state'):
        raise ValueError("chain must be 'exact', 'lumped' or 'lumped-state'")
    if prepared is None:
        prepared = prepare_track(spec, track, opts)
    elif prepared.track is not track:
        raise ValueError('prepared belongs to another track')
    p = prepared
    sp = spec.sp
    J = track.J
    ms = _probe_steps(opts)
    fail = opts.on_contradiction == 'fail'
    exact = chain == 'exact'
    reruns = 0
    while True:
        if p.bad.all():
            raise ChainError('no interval matches any state')
        run_track, spans = track.drop(p.bad) if p.bad.any() else (track, [])
        if exact:
            if opts.soft is not None:
                from ._soft import SoftRunner
                r = SoftRunner(spec, run_track, opts)
            else:
                r = _Runner(spec, run_track, opts)
            r.steps = int(p.steps)
        else:
            mode = 'state' if chain == 'lumped-state' else 'config'
            if opts.soft is not None:
                from ._soft import SoftLumpedRunner
                r = SoftLumpedRunner(spec, run_track, opts, mode=mode)
            else:
                from ._lumped import LumpedRunner
                r = LumpedRunner(spec, run_track, opts, mode=mode)
            r.steps = 0
        try:
            res = r.run()
            break
        except ChainError as e:
            if opts.probes == 'all':
                raise
            if fail:
                # report an impossible interval as probes='all' does
                more, _ = impossible_intervals(sp, track, ms)
                if more.any():
                    raise ChainError('%d of %d intervals match no state'
                                     % (int(more.sum()), J)) from e
                raise
            if not isinstance(e, _Impossible):
                raise
            if exact:
                p.steps = r.steps                # the abandoned run's steps stay charged
            kept = np.flatnonzero(~p.bad)        # the run's intervals in `track`
            # with soft evidence an interval no state matches as called may be explained by
            # edits: the probe drops only those that no change of one person's pair codes
            # explains (one switch edits a person's pairs); the rest are dropped when a run
            # proves them impossible
            if not p.probed:
                p.probed = True
                more, st = impossible_intervals(sp, track, ms, skip=p.bad)
                if opts.soft is not None:
                    more, st2 = _beyond_one_person(sp, track, more, ms)
                    st += st2
                p.bad |= more
                p.steps += st
            p.bad[kept[e.intervals]] = True
            reruns += 1
    if p.culprits is None:
        p.culprits, st = culprit_pairs(sp, track, p.bad, ms)
        p.steps += st
        if exact:
            r._count(st)
    res.track = run_track
    res.diagnostics['steps'] = int(r.steps)
    res.diagnostics['reruns'] = reruns
    res.diagnostics['chain'] = chain
    res.diagnostics['skipped'] = spans
    res.diagnostics['skipped_pairs'] = p.culprits
    res.diagnostics['skipped_cm'] = float(sum(h - l for l, h in spans))
    return res
