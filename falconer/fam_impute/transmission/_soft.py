r"""Soft evidence for called IBD segments: the error model of J-3 in stage B (design note
`notes/fam_impute/J3_soft_evidence_design.md`, sections 2 to 4; decisions D-0108, D-0109).

**The idea.**  The strict chain (`_chain`) asks every state to reproduce every pair's called
code and places exactly one event at each breakpoint.  Called segments have errors, and one
displaced segment end makes the strict chain restart.  Here the chain stays strict, but against
an **edited** observation: an edit says, for one pair over one stretch, that the caller got the
code wrong in a named way, and carries a weight from the error model.  The chain's state is
(transmission state, open edits); the set of open edits is a **pattern**, which fixes the
edited code of every pair.  Inside an interval each pattern runs the strict chain's hidden
moves on its edited codes (`closure`, the restricted generator), times $e^{-c\,l}$ with $c$
the summed per-Morgan cost of its open edits.  Only the step at a breakpoint is new.

**Edits** (lengths in Morgans of the sex-averaged map; $m$ the caller's minimum length):

  =====  ===========================================  =====================================
  edit   what the caller did                          weight of the whole stretch, length l
  =====  ===========================================  =====================================
  S      moved the pair's segment end from the        $\tfrac\rho4 e^{-\rho l}$, l <= W
         event's position to its breakpoint (the
         narrow core, both directions)
  T      truncated the segment: the call ends before   a switch charge, times 1 for
         the true end or starts after the true start   l <= m, $e^{-(l-m)/c}$ beyond;
                                                       l <= m + 3c
         (inward only: the edited code has more
         shared alleles than the called one)
  F      reported a false or background run           $\lambda\mu e^{-\mu(l-m)}$
  G      dropped a stretch inside a true segment      $\gamma\nu e^{-\nu l}$, l <= G_max
                                                      (a switch at each end)
  U      missed a segment (one more shared allele)    1 for l <= m, $\pi_0 e^{-\kappa(l-m)}$
                                                      beyond; l <= m + 4/kappa
  =====  ===========================================  =====================================

Each weight is split as the square root of its constant at the edit's opening and closing and
its per-Morgan rate in the hidden moves while it is open ($\rho$ for S, $\mu$ for F, $\nu$ for
G, none for T and U, whose length rules are applied where the length is known: U when it
closes, T at the end that meets the event).  T is design section 9 (the caller census,
`J3_caller_errors.md`): a phase switch near a segment end leaves a piece shorter than m that the
caller drops.

**Switch charges** (design 9.1).  T's end at the pair's breakpoint and both ends of G are
switch ends: one person's phase switch, which cuts all of that person's pairs at once.  At a
breakpoint the switch ends of a candidate are attributed to people: a pair with a person
whose switch token is live is a witness of that switch; the rest go greedily to the person in most of them (ties
by index), who pays `switch_rate` once and gets a token (an entry (-1, 'W', transition,
person) of the pattern) that stays live for W.  G's per-pair factors are divided by the
charge, so an uncoupled G still weighs $\gamma\nu e^{-\nu l}$.  The attribution sees the tokens of
the side already filtered, so the coupled charges depend slightly on the root (tested to 1e-3);
`coupled=False` charges each switch end the two people's rates, exactly root-independent.

**Witnesses** (design 10).  Every breakpoint of every pair carries one factor per Morgan: the
pairs that follow an event are its host (the event's rate) and witnesses at distance 0
($\rho/4$ each); a pair whose end S shifts by d is a witness at $\tfrac\rho8(1+\rho d)e^{-\rho d}$
(the square root of $\rho/8$ at each end, $\rho$ per Morgan while open, $1+\rho d$ where d is
known); further switch ends of a person's switch are witnesses of it in the same way.  On
exact segments every path pays the same $(\rho/4)^{k-1}$ at a breakpoint k pairs see, so S
alone leaves the strict posterior unchanged.

**Phased T.**  At the phased level a person's phase switch is her label-switch event, an event
of the chain with its own rate.  At it, the pairs of hers whose pieces are both called follow
(host and witnesses), and a pair whose piece beyond the switch is dropped opens T with the
switched code (`flip_label`); in the other direction such a T closes at the switch.  Switch
ends of her pairs at her label switch follow it and pay no switch charge.  With `q2` set, a U on a pair that
already shares (IBD2 called as IBD1) has the weight `q2` instead of the length rule.

**At a breakpoint** each live (state, pattern) either takes no event (every pair whose called
code changes there is absorbed by an edit) or one event, a single-event move of the state as in
the strict chain.  Each pair is classified from its edited code before, its code after, whether
and how its called code changes, and its open edit (design 3, the table): a pair without an
edit whose called code changes either follows (a **host**) or opens a postponed S, an F (a run
one allele above the codes on both sides) or a G (a run one allele below them, at most G_max
long); a pair whose called code does not change keeps its code, or opens an advanced S (its
next breakpoint, within W, shows the new code) or a U (one more shared allele); open edits stay
or close as the table says, and any other change of a pair's called code while it has an edit
open ends the path.  T opens like S, at a pair's breakpoint where its shared alleles fall
(postponed) or with the event before a breakpoint where they rise (advanced).  An event needs a
host.  At most `max_islands` F, G and U edits are open at once; S and T are not capped (one
event seen by k pairs opens up to k - 1 of them).  A postponed S or T stays only while a
breakpoint ahead within its reach could still host the event.

The test of a candidate move runs the existing consistency check (`consistent_moves`: the C
kernel or the Python reference, exactly as the strict chain) with each pattern's fixed codes
and -1 on the pairs with a choice ("open" pairs); the survivors' codes on the open pairs are
then read (`pair_codes`) and classified.  So nothing new runs below the state space: the kernels
are the strict chain's, on edited codes.

**Directions.**  The rooted forward-backward (`_chain`) filters outward from the root in both
directions.  Every rule above is symmetric under reflection (a postponed S going left is an
advanced S going right, F and G close at the other end of their run, U's length rule is
symmetric), so each direction runs the same step on the mirrored geometry.  Edits are named
(pair, kind, anchor transition, edited code), with the anchor in track coordinates: the
transition where a postponed S or a U opened, the one where an advanced S, an F or a G closes.

**Root.**  The root's site is the midpoint of a root interval at least 2W long where possible
(soft runs put a site there), so that no S can be open at it, and the root is enumerated under
no edit, under an F or G for each called run that covers it, under a T for each pair whose
nearest breakpoint on either side is within T's reach, and under combinations of up to
`root_edits` of these on distinct pairs (when there are at most 24 single ones); one `start`
search each.  An interval no state matches as called can be the root through its edited
patterns.  A U open at the root, and more edits than that, are not represented (stated
approximations).

**Restarts** happen only when no (state, pattern) survives a breakpoint: the data contradict
the pedigree beyond the error model.  An interval no state matches as called is dropped up
front only when no change of one person's pair codes explains it (`_chain._beyond_one_person`,
at the first failed run); otherwise only when the chain proves it impossible (a restart into it).  Merged windows (`tol_cm` > 0) are not supported: shifts replace them.

**Masked regions** (design section 11, `_chain` module notes).  A masked transition is a
barrier for the edits, as a restart is: no edit stays open across it (entries with an open edit
end there; switch tokens lapse), none opens against its edge (no host, breakpoint or run end
is looked for beyond it), and the edit-free entries cross it by the strict chain's masked step
(a merged window of a bounded number of events, or a restart on the far side, counted apart).
Masked genome has no breakpoints and no sites, so the edits' posterior masses, the called ends
and the expected truncations (the counts an error-rate fit uses) come from unmasked genome
only; diagnostics 'observed_cm' is its length.

**Lazy U** (`lazy_u`, the default, D-0156): U is tried only at a breakpoint where the chain would
otherwise restart.  `lazy_u=False` (eager U) tries U at every breakpoint.

**Output.**  `ChainResult.live` and `post` sum over patterns (one row per state, as the strict
chain's), so the readout is unchanged; `ChainResult.edits[k]` is the posterior mass of each
(edit kind, pair) at site k, the chain's own list of the calls it did not believe; diagnostics
'soft' holds the model, the live entries (states times patterns), the patterns and the lazy U
passes.  Live states (`max_live`, 'max_live', 'states') are counted over patterns.

**Approximations** (design 2, 7 and 9): the S weight uses the constant $\rho/4$ (exact at
$d = 1/\rho$), events sit at breakpoints, the survival terms of F and G are left out, U is
not represented at the root and at most `root_edits` other edits are, and the greedy switch
attribution is not exactly the same from both sides.
"""
import itertools
import math
from dataclasses import dataclass, asdict

import numpy as np
import scipy.sparse as sps

from ._chain import _Runner, _Op, _Mat, _Restart, ChainError, _Impossible, ChainResult
from ._states import LimitExceeded
from ._maps import SWITCH_PER_CM
from ._track import POINT, RESTART, MASKED
from ._lumped import LumpedRunner
from ._rows import unique_rows

__all__ = ['SoftModel', 'SoftRunner', 'SoftLumpedRunner', 'plus_one', 'n_shared']

_ISLAND = ('F', 'G', 'U', 'U2')
_ROOT_COMBOS = 24          # several edits open at the root only among at most this many single ones


@dataclass
class SoftModel:
    """The error model of called segments (module notes).  Rates per Morgan of the
    sex-averaged map; lengths in cM.

    The defaults are the start values measured for hap-IBD at m = 4 cM with phasing errors at
    0.1% of heterozygous sites (`notes/fam_impute/J3_caller_errors.md`, design section 9),
    except F's, which are the design's assumption (the simulation has no false segments at
    4 cM; F is to be fitted on spouse and unrelated pairs).

    edits         the edits in use, a subset of 'SFGTU'
    rho           S, the narrow end-error core: Laplace rate (3000 is a sd of 0.05 cM)
    reach_cm      W, the largest core shift of a segment end
    min_cm        m, the caller's minimum segment length (a parameter: 4 cM is the pipeline's,
                  2 cM the design's recommendation for the chain)
    false_rate    lambda, false or background runs per Morgan per pair
    false_mu      mu, the rate of their length beyond m
    gap_rate      gamma, gaps per Morgan of true sharing
    gap_nu        nu, the rate of their length
    gap_max_cm    G_max, the longest gap
    switch_rate   s_i, a person's phase switches per Morgan: the charge of the switch that
                  causes a truncation or a gap edge (coupled: once per person and switch);
                  default 100 * SWITCH_PER_CM = 3.3, the label model's rate (design 9.1: every
                  switch within depth m of an end truncates, so the two are one parameter)
    coupled       T and G coupled by person (design 9.1): the edits whose switch ends are at one
                  breakpoint are attributed greedily to people, each person pays s_i once, and
                  a token keeps the switch paid for W after it; False: each pays the two
                  people's rates summed
    trunc_tail_cm c, the mean of T's depth beyond m (two close switches); T reaches m + 3c
    u_pi0         pi0, the chance a segment just longer than m is missed
    kappa         beyond m a missed segment's weight falls as pi0 exp(-kappa (l - m))
    q2            with a value, the weight of a U on a pair that already shares (IBD2 called
                  as IBD1) instead of the length rule
    max_islands   F, G and U edits open at once
    lazy_u        U only where the chain would otherwise restart (default True, D-0156);
                  False tries U at every breakpoint (eager)
    root_edits    the most edits (F, G, T) represented open together at the root (on distinct
                  pairs; an approximation, module notes)"""
    edits: str = 'SFGTU'
    rho: float = 3000.0
    reach_cm: float = 0.3
    min_cm: float = 4.0
    false_rate: float = 1.0 / 35.6
    false_mu: float = 100.0
    gap_rate: float = 1.0
    gap_nu: float = 45.0
    gap_max_cm: float = 10.0
    switch_rate: float = 100.0 * SWITCH_PER_CM
    coupled: bool = True
    trunc_tail_cm: float = 1.6
    u_pi0: float = 0.4
    kappa: float = 42.0
    q2: float = 0.04
    max_islands: int = 2
    lazy_u: bool = True
    root_edits: int = 2

    def __post_init__(self):
        self.edits = ''.join(sorted(set(self.edits), key='SFGTU'.index)) if self.edits else ''
        if set(self.edits) - set('SFGTU'):
            raise ValueError("edits must be a subset of 'SFGTU'")

    @property
    def m(self):
        return self.min_cm / 100.0

    @property
    def sw(self):
        """S's factor at each end besides the length term: the square root of rho/8."""
        return math.sqrt(self.rho / 8.0)

    def s_len(self, d_cm):
        """S's length term 1 + rho d, at the end where the shift's length is known."""
        return 1.0 + self.rho * d_cm / 100.0

    @property
    def w0(self):
        """A witness of an event at the same breakpoint (distance 0): rho/4 (design 10)."""
        return self.rho / 4.0

    def witness(self, d_cm):
        """A witness shifted by d (cM) from its event: (rho/8)(1 + rho d) e^{-rho d}; rho/4
        at d = 0 (design 10)."""
        if d_cm <= 0.0:
            return self.w0
        r = self.rho * d_cm / 100.0
        return self.rho / 8.0 * (1.0 + r) * math.exp(-r)

    @property
    def fw(self):
        return math.sqrt(self.false_rate * self.false_mu * math.exp(self.false_mu * self.m))


    @property
    def s_end(self):
        """The charge of one switch: a person's rate (coupled) or the pair's two summed."""
        return self.switch_rate if self.coupled else 2.0 * self.switch_rate

    @property
    def gw(self):
        """G's factor at each end besides the switch charge (gamma nu in all, uncoupled)."""
        return math.sqrt(self.gap_rate * self.gap_nu) / self.s_end

    @property
    def t_reach_cm(self):
        return self.min_cm + 3.0 * self.trunc_tail_cm

    def tg(self, d_cm):
        """T's factor at its event end, of depth d (cM): 1 up to m, then exponential with mean
        c (the switch end pays the switch)."""
        return math.exp(-max(0.0, d_cm - self.min_cm) / self.trunc_tail_cm)

    @property
    def u_reach_cm(self):
        return self.min_cm + 100.0 * 4.0 / self.kappa

    def h(self, l):
        """U's weight for a missed stretch of l Morgans: 1 up to m, then
        pi0 exp(-kappa (l - m))."""
        if l <= self.m:
            return 1.0
        return self.u_pi0 * math.exp(-self.kappa * (l - self.m))

    def rate(self, kind):
        """Per-Morgan cost of an open edit."""
        if kind in ('Sp', 'Sa'):
            return self.rho
        if kind == 'F':
            return self.false_mu
        if kind == 'G':
            return self.gap_nu
        return 0.0

    def as_dict(self):
        return asdict(self)


def plus_one(kind, a):
    """Codes with exactly one more shared allele than code `a` of a pair of `kind` (the state
    space's pair kinds: 0 both labeled, 1 and 2 one labeled, 3 neither)."""
    a = int(a)
    if a < 0:
        return []
    if kind == 3:
        return [a + 1] if a < 2 else []
    if kind == 0:
        return [a | (1 << i) for i in range(4) if not a & (1 << i)]
    c0, c1 = a % 3, a // 3
    return ([a + 1] if c0 < 2 else []) + ([a + 3] if c1 < 2 else [])


def n_shared(kind, a):
    """Shared alleles of code `a` of a pair of `kind` (the count `plus_one` adds one to)."""
    a = int(a)
    if kind == 3:
        return a
    if kind == 0:
        return bin(a).count('1')
    return a % 3 + a // 3


def flip_label(kind, a, side):
    """Code `a` of a pair of `kind` after a label switch of its person on `side` (0 the pair's
    first person, 1 its second); the same code when that person is unlabeled."""
    a = int(a)
    if a < 0:
        return a
    if kind == 0:
        b = [(a >> i) & 1 for i in range(4)]          # bits (x, y) = (0,0) (0,1) (1,0) (1,1)
        b = [b[2], b[3], b[0], b[1]] if side == 0 else [b[1], b[0], b[3], b[2]]
        return b[0] | b[1] << 1 | b[2] << 2 | b[3] << 3
    if (kind == 1 and side == 0) or (kind == 2 and side == 1):
        return a // 3 + 3 * (a % 3)
    return a


def _letter(kind):
    return kind[0]


class _Geometry:
    """The track as the edits see it: transition positions, each pair's breakpoints, and the
    barriers (restart transitions) that no edit crosses."""

    def __init__(self, track):
        self.track = track
        self.x = np.asarray(track.lo, float)
        self.T = int(track.J) - 1
        self.codes = track.codes
        self.barrier = np.asarray(track.kind) != POINT
        if self.T > 0:
            ch = (self.codes[:-1] != self.codes[1:]) & ~self.barrier[:, None]
        else:
            ch = np.zeros((0, self.codes.shape[1]), bool)
        self.bps = [np.flatnonzero(ch[:, p]) for p in range(self.codes.shape[1])]
        self.bar = np.flatnonzero(self.barrier)

    def before(self, t, p, d):
        return int(self.codes[t if d > 0 else t + 1, p])

    def after(self, t, p, d):
        return int(self.codes[t + 1 if d > 0 else t, p])

    def _clear(self, t1, t2):
        """No barrier strictly between transitions t1 < t2."""
        i = np.searchsorted(self.bar, t1, side='right')
        return not (i < self.bar.size and self.bar[i] < t2)

    def next_bp(self, t, p, d):
        """The next breakpoint of pair p after transition t in direction d, with no barrier in
        between; None."""
        b = self.bps[p]
        if d > 0:
            i = np.searchsorted(b, t, side='right')
            if i == b.size:
                return None
            t2 = int(b[i])
            return t2 if self._clear(t, t2) else None
        i = np.searchsorted(b, t, side='left') - 1
        if i < 0:
            return None
        t2 = int(b[i])
        return t2 if self._clear(t2, t) else None

    def bp_at_or_after(self, j, p, d):
        """From interval j, the first breakpoint of p in direction d (d > 0: a transition >= j;
        d < 0: <= j - 1), with no barrier in between; None."""
        return self.next_bp(j - 1, p, 1) if d > 0 else self.next_bp(j, p, -1)

    def next_t(self, t, d):
        """The next transition after t in direction d (a possible host), unless a barrier."""
        t2 = t + d
        if t2 < 0 or t2 >= self.T or self.barrier[t2]:
            return None
        return t2

    def dist(self, t1, t2):
        return abs(float(self.x[t1]) - float(self.x[t2]))

    def dist_x(self, t, x):
        return abs(float(self.x[t]) - x)


class _Pattern:
    """What a pattern does at one breakpoint in one direction (`SoftRunner._pattern`).

    before   (n_pairs,) edited codes before the breakpoint
    fixed    (n_pairs,) the one admissible code after it, -1 on open and unconstrained pairs
    open     indices of the open pairs (more than one admissible code), and their tables
    base     (edits, factor, host, switch-end pairs) of the pairs with one admissible outcome
    multi    option lists of the pairs with one admissible code but several outcomes
    noevent  [(new pattern, factor)] without an event
    tokens   the live switch tokens of the pattern (kept in every new pattern)
    coup     (switch-end pairs, tokens) -> (charge, new tokens): the switch charges"""

    __slots__ = ('before', 'fixed', 'open', 'open_tabs', 'base', 'multi', 'noevent', '_ev',
                 'max_islands', 'tokens', 'coup', 'w0', 'pab', 'nob')

    def event_combos(self, row, lab=-1):
        """[(new pattern, factor)] of an event whose candidate has codes `row` on the open
        pairs; it needs a host.  `lab`: the person whose label switch the event is, else -1."""
        key = (tuple(int(v) for v in row), lab)
        out = self._ev.get(key)
        if out is not None:
            return out
        lists = list(self.multi)
        for tb, b in zip(self.open_tabs, key[0]):
            lst = tb.get(b)
            if lst is None:
                self._ev[key] = []
                return []
            lists.append(lst)
        out = _combine(self.base, lists, True, self.max_islands, self.tokens, self.coup, self.w0,
                       lab, self.pab, self.nob)
        self._ev[key] = out
        return out


def _combine(base, lists, need_host, max_islands, tokens=(), coup=None, w=1.0, lab=-1,
             pab=None, nob=1):
    """[(pattern, factor)] from the fixed outcomes `base` and one choice per option list; the
    switch ends of the choice are charged by `coup` (with the live `tokens`).  Of the pairs that
    follow the event, one is its host and each other is a witness at distance 0 with factor `w`
    (design 10).  With `lab` >= 0 the event is the label switch of that person: switch ends of
    her pairs are its witnesses (they follow it) and pay no switch charge; a switch end coded
    -2 - (pair * nob + person) needs the label switch of that person (phased T)."""
    edits0, f0, h0, sw0 = base
    acc = {}
    for combo in itertools.product(*lists) if lists else [()]:
        f, h, ed, sw = f0, int(h0), list(edits0), list(sw0)
        for e, fe, he, se in combo:
            f *= fe
            h += he
            if e is not None:
                ed.append(e)
            if se != -1:
                sw.append(se)
        rest, bad = [], False
        hosted = 0
        for se in sw:
            if se <= -2:
                if (-2 - se) % nob != lab:
                    bad = True
                    break
                hosted += 1
            elif lab >= 0 and lab in pab[se]:
                hosted += 1
            else:
                rest.append(se)
        if bad:
            continue
        h += hosted
        if need_host and not h:
            continue
        if h > 1:
            f *= w ** (h - 1)
        if sum(1 for e in ed if e[1] in _ISLAND) > max_islands:
            continue
        toks = tokens
        if rest or hosted:
            c, toks = coup(tuple(sorted(rest)), tokens, lab if hosted else -1)
            f *= c
        nk = tuple(sorted(ed + list(toks)))
        acc[nk] = acc.get(nk, 0.0) + f
    return sorted(acc.items())


class _Chain2(_Op):
    """Two operators in a row (the first not restricted)."""

    def __init__(self, a, b):
        self.a, self.b = a, b

    def fwd(self, v):
        return self.b.fwd(self.a.fwd(v))

    def back(self, v):
        return self.a.back(self.b.back(v))

    def restrict(self, kept):
        self.b.restrict(kept)


class _Blocks(_Op):
    """Block-diagonal operator: one operator per pattern on its rows, times a scale (the open
    edits' cost over the stretch)."""

    def __init__(self, n_src, blocks):
        self.n_src = n_src
        self.blocks = [list(b) for b in blocks]          # [src rows, op, n_dst, scale]

    def fwd(self, v):
        if not self.blocks:
            return np.zeros(0)
        return np.concatenate([s * op.fwd(v[rows]) for rows, op, n, s in self.blocks])

    def back(self, v):
        out = np.zeros(self.n_src)
        o = 0
        for rows, op, n, s in self.blocks:
            out[rows] += s * op.back(v[o:o + n])
            o += n
        return out

    def restrict(self, kept):
        kept = np.asarray(kept, np.int64)
        o = 0
        for b in self.blocks:
            n = b[2]
            loc = kept[(kept >= o) & (kept < o + n)] - o
            b[1].restrict(loc)
            b[2] = int(loc.size)
            o += n


class SoftRunner(_Runner):
    """The exact chain on edited observations (module notes)."""

    def __init__(self, spec, track, opts):
        self.model = opts.soft
        if not isinstance(self.model, SoftModel):
            raise ValueError('ChainOptions.soft must be a SoftModel')
        if (np.asarray(track.kind) == 1).any():
            raise ValueError('soft evidence needs a track without merged windows (tol_cm=0)')
        super().__init__(spec, track, opts)
        self.geo = _Geometry(track)
        sp = self.sp
        # per event, the observed index of the person whose labels it switches (else -1)
        from ._compile import KIND_LABEL
        obs = {int(v): j for j, v in enumerate(sp.observed.tolist())}
        self._lp = np.array([obs.get(int(e.person), -1) if e.kind == KIND_LABEL else -1
                             for e in sp.cp.events], np.int64)
        self._nob = int(sp.observed.size)
        self._pab = [(int(a), int(b)) for a, b in zip(sp.pair_a, sp.pair_b)]
        self._pcache = {}
        self._dcache = {}
        self._scache = {}
        self.lazy_u_passes = 0
        self.max_patterns = 1
        self.entries = 0

    # -- sites and root -----------------------------------------------------------------------

    def _sites(self, track, opts):
        """As the strict chain's, with a site at the midpoint of every interval at least 2W
        long (a root site no shift can reach)."""
        self.o = opts
        W = 2.0 * opts.soft.reach_cm
        pos, itv = [], []
        for j in range(track.J):
            a, b = float(track.start[j]), float(track.end[j])
            n = self._knots(a, b)
            if b - a >= W and n % 2:
                n += 1
            xs = [a] if n == 0 else list(np.linspace(a, b, n + 1))
            pos += xs
            itv += [j] * len(xs)
        return np.array(pos), np.array(itv, np.int64)

    def _root_candidates(self):
        tr, o = self.track, self.o
        if o.root is not None:
            return [int(o.root)]
        order = np.lexsort((-(tr.end - tr.start), -tr.n_active))
        long_ = order[(tr.end - tr.start)[order] >= 2.0 * self.model.reach_cm]
        pick = long_ if long_.size else order
        return pick[:self._n_root()].tolist()

    def _n_root(self):
        return max(1, self.o.n_start)

    def _root_site(self, j0):
        ks = np.flatnonzero(self.itv == j0)
        mid = 0.5 * (self.track.start[j0] + self.track.end[j0])
        return int(ks[np.argmin(np.abs(self.pos[ks] - mid))])

    def _root_patterns(self, j0):
        """[(right key, left key, codes)] of the edits open at the root besides none: an F or a
        G for each called run of a pair covering interval j0."""
        g, M = self.geo, self.model
        out = []
        codes = self.track.codes[j0]
        xr = float(self.pos[self._root_site(j0)])
        for p in range(self.sp.n_pairs):
            c_in = int(codes[p])
            if c_in < 0:
                continue
            kind = int(self.sp.pair_kind[p])
            tR = g.bp_at_or_after(j0, p, 1)
            tL = g.bp_at_or_after(j0, p, -1)
            if 'T' in M.edits:
                # a truncation open at the root: the pair's call ends (or starts) on one side
                # of it and the true sharing reaches across
                for ta, side in ((tL, -1), (tR, 1)):
                    if ta is None or g.dist_x(ta, xr) > M.t_reach_cm:
                        continue
                    # the other side needs a transition within the reach to host the event
                    th = j0 if side < 0 else j0 - 1
                    if th < 0 or th >= g.T or g.barrier[th] or g.dist(th, ta) > M.t_reach_cm:
                        continue
                    c = int(self.track.codes[ta if side < 0 else ta + 1, p])
                    if c < 0 or n_shared(kind, c) <= n_shared(kind, c_in):
                        continue
                    e = codes.copy()
                    e[p] = c
                    kp, ka = (p, 'Tp', ta, c), (p, 'Ta', ta, c)
                    out.append(((kp,), (ka,), e) if side < 0 else ((ka,), (kp,), e))
            if tR is None or tL is None:
                continue
            c = int(self.track.codes[tR + 1, p])
            if int(self.track.codes[tL, p]) != c:
                continue
            for k_, ok in (('F', 'F' in M.edits and c_in in plus_one(kind, c)),
                           ('G', 'G' in M.edits and c in plus_one(kind, c_in)
                            and g.dist(tL, tR) <= M.gap_max_cm)):
                if ok:
                    e = codes.copy()
                    e[p] = c
                    out.append((((p, k_, tR, c),), ((p, k_, tL, c),), e))
        # several edits open at once, on distinct pairs (at most max_islands of F and G)
        single = list(out)
        for r in range(2, int(M.root_edits) + 1 if len(single) <= _ROOT_COMBOS else 2):
            for combo in itertools.combinations(single, r):
                ps = [kr[0][0] for kr, _, _ in combo]
                if len(set(ps)) < r or sum(kr[0][1] in _ISLAND for kr, _, _ in combo) > \
                        M.max_islands:
                    continue
                e = codes.copy()
                for kr, _, _ in combo:
                    e[kr[0][0]] = kr[0][3]
                out.append((tuple(sorted(kr[0] for kr, _, _ in combo)),
                            tuple(sorted(kl[0] for _, kl, _ in combo)), e))
        return out

    # -- patterns -------------------------------------------------------------------------------

    def _ecodes(self, j, key):
        c = self.track.codes[j]
        if not key:
            return c
        c = c.copy()
        for e in key:
            if e[0] >= 0:
                c[e[0]] = e[3]
        return c

    def _end_table(self):
        """The called ends for the readout (design 9.4): (position cM, pairs that change, and
        for one pair alone the side its sharing is lower on, -1 left / 1 right, else 0) of
        every point breakpoint."""
        tr, sp = self.track, self.sp
        c = np.asarray(tr.codes, np.int64)
        out = []
        for t in range(c.shape[0] - 1):
            if int(tr.kind[t]) != POINT:
                continue
            ch = np.flatnonzero((c[t] != c[t + 1]) & (c[t] >= 0) & (c[t + 1] >= 0))
            low = 0
            if ch.size == 1:
                p = int(ch[0])
                k = int(sp.pair_kind[p])
                d = n_shared(k, c[t + 1, p]) - n_shared(k, c[t, p])
                low = -1 if d > 0 else (1 if d < 0 else 0)
            out.append((float(tr.lo[t]), int(ch.size), low))
        return out

    def _sprune(self, an, pt):
        """Pruning with the edit-free entries kept as the strict chain would keep them: those
        are pruned among themselves (normalized to their own mass), the entries with edits
        against the whole.  On exact segments the strict chain's paths then survive every
        lighter-than-prune stretch where edited paths lead (they end later when the data
        contradict them)."""
        keys, pidx = pt
        free = np.array([all(e[0] < 0 for e in k) for k in keys], bool)
        f = free[pidx] if pidx.size else np.zeros(0, bool)
        if not f.any() or f.all():
            return self._prune(an)
        keep_all, _ = self._prune(an)
        fi = np.flatnonzero(f)
        kf, _ = self._prune(an[fi] / an[fi].sum())
        mask = np.zeros(an.size, bool)
        mask[keep_all] = True
        mask[fi] = False
        mask[fi[kf]] = True
        keep = np.flatnonzero(mask)
        return keep, float(an.sum() - an[keep].sum())

    def _lse(self, p, side):
        """The switch end of pair p that needs the label switch of its person on `side`."""
        return -2 - (p * self._nob + self._pab[p][side])

    def _cost(self, key):
        return sum(self.model.rate(e[1]) for e in key)

    def _host_ahead(self, t, anchor, d, reach=None):
        t2 = self.geo.next_t(t, d)
        reach = self.model.reach_cm if reach is None else reach
        return t2 is not None and self.geo.dist(t2, anchor) <= reach

    def _default_tables(self, t, d, allow_u):
        """Per pair, the outcomes without an open edit: {code after: [(edit, factor,
        host)]} (None: unconstrained pair)."""
        ck = (t, d, allow_u)
        out = self._dcache.get(ck)
        if out is not None:
            return out
        g, M, sp = self.geo, self.model, self.sp
        out = []
        for p in range(sp.n_pairs):
            cb, ca = g.before(t, p, d), g.after(t, p, d)
            if cb < 0:
                out.append(None)
                continue
            kind = int(sp.pair_kind[p])
            if cb != ca:
                tb = {ca: [(None, 1.0, True, -1)]}
                ab = []
                if 'S' in M.edits and self._host_ahead(t, t, d):
                    ab.append(((p, 'Sp', t, cb), M.sw, False, -1))
                if 'T' in M.edits and ca >= 0 and n_shared(kind, cb) > n_shared(kind, ca) and \
                        self._host_ahead(t, t, d, M.t_reach_cm):
                    ab.append(((p, 'Tp', t, cb), 1.0, False, p))
                    # phased T: the label switch of one of the pair's people at t, whose piece
                    # beyond is dropped (the edited code is the switched one)
                    for side in (0, 1):
                        c2 = flip_label(kind, cb, side)
                        if c2 != cb:
                            tb.setdefault(c2, []).append(
                                ((p, 'Tp', t, c2), 1.0, False, self._lse(p, side)))
                t2 = g.next_bp(t, p, d)
                if t2 is not None and g.after(t2, p, d) == cb:
                    if 'F' in M.edits and ca in plus_one(kind, cb):
                        ab.append(((p, 'F', t2, cb), M.fw, False, -1))
                    if 'G' in M.edits and cb in plus_one(kind, ca) and \
                            g.dist(t, t2) <= M.gap_max_cm:
                        ab.append(((p, 'G', t2, cb), M.gw, False, p))
                if ab:
                    tb[cb] = ab
            else:
                tb = {cb: [(None, 1.0, False, -1)]}
                if 'S' in M.edits or 'T' in M.edits:
                    t2 = g.next_bp(t, p, d)
                    if t2 is not None:
                        b = g.after(t2, p, d)
                        dd = g.dist(t, t2)
                        if 'S' in M.edits and dd <= M.reach_cm:
                            tb.setdefault(b, []).append(((p, 'Sa', t2, b), M.sw * M.s_len(dd), False,
                                                         -1))
                        if 'T' in M.edits and dd <= M.t_reach_cm and b >= 0 and \
                                n_shared(kind, b) > n_shared(kind, cb):
                            tb.setdefault(b, []).append(((p, 'Ta', t2, b), M.tg(dd), False,
                                                         -1))
                            for side in (0, 1):              # phased T (closes at a switch)
                                b2 = flip_label(kind, b, side)
                                if b2 != b:
                                    tb.setdefault(b2, []).append(
                                        ((p, 'Ta', t2, b2), M.tg(dd), False, -1))
                if allow_u:
                    for b in plus_one(kind, cb):
                        if M.q2 is not None and cb != 0:
                            tb.setdefault(b, []).append(((p, 'U2', t, b), float(M.q2), False,
                                                         -1))
                        else:
                            tb.setdefault(b, []).append(((p, 'U', t, b), 1.0, False, -1))
            out.append(tb)
        self._dcache[ck] = out
        return out

    def _edit_table(self, t, d, e):
        """The outcomes of a pair with the open edit e (None: the path ends)."""
        g, M = self.geo, self.model
        p, kind, anchor, code = e
        cb, ca = g.before(t, p, d), g.after(t, p, d)
        changed = cb != ca
        if kind in ('Sa', 'Ta', 'F', 'G'):
            if anchor == t:
                if not changed:
                    return None
                if ca != code:
                    if kind != 'Ta':
                        return None
                    k_ = int(self.sp.pair_kind[p])
                    lst = [(None, 1.0, False, self._lse(p, side)) for side in (0, 1)
                           if flip_label(k_, code, side) != code and
                           flip_label(k_, code, side) == ca]
                    return {ca: lst} if lst else None
                w, sw = {'Sa': (M.sw, -1), 'Ta': (1.0, p), 'F': (M.fw, -1),
                         'G': (M.gw, p)}[kind]
                return {code: [(None, w, False, sw)]}
            if changed:
                return None
            return {code: [(e, 1.0, False, -1)]}
        if kind == 'Sp':
            if changed or g.dist(t, anchor) > M.reach_cm:
                return None
            tb = {cb: [(None, M.sw * M.s_len(g.dist(t, anchor)), False, -1)]}
            if self._host_ahead(t, anchor, d):
                tb[code] = [(e, 1.0, False, -1)]
            return tb
        if kind == 'Tp':
            dd = g.dist(t, anchor)
            if changed or dd > M.t_reach_cm:
                return None
            tb = {cb: [(None, M.tg(dd), False, -1)]}
            if self._host_ahead(t, anchor, d, M.t_reach_cm):
                tb[code] = [(e, 1.0, False, -1)]
            return tb
        # U, U2
        if changed:
            return None
        lm = g.dist(t, anchor) / 100.0
        tb = {cb: [(None, M.h(lm) if kind == 'U' else 1.0, False, -1)]}
        if g.dist(t, anchor) <= M.u_reach_cm:
            tb[code] = [(e, 1.0, False, -1)]
        return tb

    def _switch(self, t, sw, tokens, lab=-1):
        """The switch charge of the T and G edits whose switch ends (pairs `sw`) are at
        transition t, given the live `tokens`, and the tokens after it (design 9.1 and 10).
        Coupled: a pair with a person whose token is live is a witness of that switch (the
        witness factor at its distance); the others go greedily to the person in most of them
        (ties by index), who pays `switch_rate` for the first and rho/4 for each further one,
        and gets a token.
        Uncoupled: each pays the two people's rates.  `lab` >= 0: the event is that person's
        label switch, which some of the switch ends followed; she gets a token."""
        M = self.model
        if not M.coupled:
            return M.s_end ** len(sw), tokens
        ck = (t, sw, tokens, lab)
        r = self._scache.get(ck)
        if r is not None:
            return r
        sp, g = self.sp, self.geo
        wit = {}                              # person -> witness factor of its nearest token
        for e in tokens:
            wit[e[3]] = max(wit.get(e[3], 0.0), M.witness(g.dist(t, e[2])))
        charge, new, rest = 1.0, [], []
        for p in sw:
            w = max(wit.get(int(sp.pair_a[p]), 0.0), wit.get(int(sp.pair_b[p]), 0.0))
            if w > 0.0:
                charge *= w
            else:
                rest.append(p)
        while rest:
            cnt = {}
            for p in rest:
                for i in (int(sp.pair_a[p]), int(sp.pair_b[p])):
                    cnt[i] = cnt.get(i, 0) + 1
            i = min(cnt, key=lambda q: (-cnt[q], q))
            # the first pair pays the switch, the others are its witnesses at distance 0
            charge *= M.switch_rate * M.w0 ** (cnt[i] - 1)
            new.append((-1, 'W', int(t), i))
            rest = [p for p in rest if i not in (int(sp.pair_a[p]), int(sp.pair_b[p]))]
        if lab >= 0:
            new.append((-1, 'W', int(t), int(lab)))
        r = (charge, tuple(sorted(set(tokens + tuple(new)))))
        self._scache[ck] = r
        return r

    def _pattern(self, t, d, key, allow_u):
        """The `_Pattern` of `key` at transition t in direction d, or None when the pattern
        cannot cross it."""
        ck = (t, d, key, allow_u)
        if ck in self._pcache:
            return self._pcache[ck]
        jb = t if d > 0 else t + 1
        before = self._ecodes(jb, key).copy()
        tabs = list(self._default_tables(t, d, allow_u))
        # switch tokens (-1, 'W', transition paid, person) live within W of their switch
        toks = tuple(e for e in key if e[0] < 0 and self.geo.dist(t, e[2]) <= self.model.reach_cm)
        for e in key:
            if e[0] < 0:
                continue
            tb = self._edit_table(t, d, e)
            if tb is None:
                self._pcache[ck] = None
                return None
            tabs[e[0]] = tb
        P = _Pattern()
        P.before = np.asarray(before, np.int8)
        fixed = np.full(before.size, -1, np.int8)
        ed, f0, h0, sw0 = [], 1.0, 0, []
        multi, opn, otabs = [], [], []
        ne_ok = True
        ne_lists = []
        for p, tb in enumerate(tabs):
            if tb is None:
                continue
            a = int(before[p])
            if len(tb) == 1:
                (b, lst), = tb.items()
                fixed[p] = b
                if len(lst) == 1:
                    e, f, h, se = lst[0]
                    if e is not None:
                        ed.append(e)
                    if se != -1:
                        sw0.append(se)
                    f0 *= f
                    h0 += h
                else:
                    multi.append(lst)
                if b != a:
                    ne_ok = False
            else:
                opn.append(p)
                otabs.append(tb)
                lst = tb.get(a)
                if lst is None:
                    ne_ok = False
                else:
                    ne_lists.append(lst)
        P.fixed = fixed
        P.open = np.array(opn, np.int64)
        P.open_tabs = otabs
        P.base = (tuple(ed), f0, h0, tuple(sw0))
        P.multi = multi
        P.max_islands = int(self.model.max_islands)
        P.tokens = toks
        P.coup = lambda sw, tk, lab=-1, t=t: self._switch(t, sw, tk, lab)
        P.w0 = self.model.w0
        P.pab = self._pab
        P.nob = self._nob
        P.noevent = _combine((tuple(ed), f0, 0, tuple(sw0)), multi + ne_lists, False,
                             P.max_islands, toks, P.coup, 1.0, -1, P.pab, P.nob) if ne_ok else []
        P._ev = {}
        self._pcache[ck] = P
        return P

    # -- steps ----------------------------------------------------------------------------------

    def _shidden(self, lo_k, src, spt, alpha):
        """Hidden moves per pattern, each on its edited codes, times its edits' cost."""
        keys, pidx = spt
        j = int(self.itv[lo_k])
        dl = (self.pos[lo_k + 1] - self.pos[lo_k]) / 100.0
        blocks, Ps, pids, ans = [], [], [], []
        nk = []
        for q, key in enumerate(keys):
            rows = np.flatnonzero(pidx == q)
            if not rows.size:
                continue
            op, S, an = self._hidden(lo_k, src[rows], alpha[rows], self._ecodes(j, key))
            s = math.exp(-self._cost(key) * dl) if key else 1.0
            blocks.append((rows, op, S.shape[0], s))
            Ps.append(S)
            pids.append(np.full(S.shape[0], len(nk), np.int64))
            ans.append(s * an)
            nk.append(key)
        op = _Blocks(src.shape[0], blocks)
        if not Ps:
            return op, src[:0], ([], np.zeros(0, np.int64)), np.zeros(0)
        return op, np.concatenate(Ps), (nk, np.concatenate(pids)), np.concatenate(ans)

    def _candidates(self, S, act, lam):
        sp = self.sp
        cand = (S[:, None, :] ^ sp.event_masks[act][None, :, :]).reshape(-1, sp.nbytes)
        w = lam.reshape(-1)
        si = np.repeat(np.arange(S.shape[0]), act.size)
        ev = np.tile(act, S.shape[0])
        keep = w > 0
        return cand[keep], w[keep], si[keep], ev[keep]

    def _check(self, S, si, ev, cand, pat):
        """(unique candidates U, inverse, ok (U,), codes of the open pairs of U[ok]).  With lazy
        links the candidates are the composite ones (`_Runner._composite`) and `ev` unused."""
        sp = self.sp
        if self.has_links and sp.lazy:
            U, first, inv = sp.unique(cand, return_index=True)
            self._count(U.shape[0])
            # the lazy rule depends on the whole observation, so each distinct code row is
            # checked as it stands
            codes = sp.pair_codes(U)
            con = pat.fixed >= 0
            ok = (codes[:, con] == pat.fixed[con][None, :]).all(axis=1)
            if ok.any():
                rows = np.flatnonzero(ok)
                full = codes[rows].copy()
                full[:, self.track.codes[0] < 0] = -1
                ur, ui = unique_rows(full)
                for r in range(ur.shape[0]):
                    sel = rows[ui == r]
                    ok[sel] = sp.consistent(U[sel], ur[r])
            return U, inv, ok, codes[ok][:, pat.open]
        U, first, inv = sp.unique(cand, return_index=True)
        self._count(U.shape[0])
        ok = sp.consistent_moves(S, si[first], U, ev[first], pat.fixed, prev=pat.before)
        oc = sp.pair_codes(U[ok])[:, pat.open] if (ok.any() and pat.open.size) else \
            np.zeros((int(ok.sum()), 0), np.int8)
        return U, inv, ok, oc

    def _sjump(self, src, spt, alpha, t, d, allow_u):
        """A point breakpoint (transition t, direction d): no event or one event, with edits.
        Returns (op, dst, dst patterns, propagated weights) or None."""
        sp = self.sp
        x = float(self.track.lo[t])
        rates = np.array([m.slope(x) for m in self.spec.maps], float)
        act = self._active(rates)
        keys, pidx = spt
        out = {}                                       # pattern -> [(src rows, states, w)]
        for q, key in enumerate(keys):
            rows = np.flatnonzero(pidx == q)
            if not rows.size:
                continue
            pat = self._pattern(t, d, key, allow_u)
            if pat is None:
                continue
            S = src[rows]
            for nk, f in pat.noevent:
                out.setdefault(nk, []).append((rows, S, np.full(rows.size, f)))
            if act.size == 0:
                continue
            lam = rates[self._mapidx(S)[:, act]]
            cand, w, si, ev = self._candidates(S, act, lam)
            if not cand.shape[0]:
                continue
            lpc = self._lp[ev]                      # label switch of whom, per candidate
            if self.has_links and sp.lazy:
                cand, w, si = self._composite(cand, w, si, ev)
                lpc = np.full(cand.shape[0], -1, np.int64)
            U, inv, ok, oc = self._check(S, si, ev, cand, pat)
            if not ok.any():
                continue
            oki = np.flatnonzero(ok)
            if oc.shape[1]:
                ur, ui = unique_rows(oc)
            else:
                ur, ui = np.zeros((1, 0), np.int8), np.zeros(oki.size, np.int64)
            for r in range(ur.shape[0]):
                mark = np.zeros(U.shape[0], bool)
                mark[oki[ui == r]] = True
                m0 = mark[inv]
                if not m0.any():
                    continue
                for lab in np.unique(lpc[m0]).tolist():
                    combos = pat.event_combos(ur[r], lab)
                    if not combos:
                        continue
                    m = m0 & (lpc == lab)
                    st, sr, sw = U[inv[m]], rows[si[m]], w[m]
                    for nk, f in combos:
                        out.setdefault(nk, []).append((sr, st, sw * f))
        return self._assemble(out, src.shape[0], alpha)

    def _assemble(self, out, n_src, alpha):
        """The operator of a breakpoint from {new pattern: [(source rows, states, weights)]}:
        (op, dst, dst patterns, propagated weights), or None."""
        sp = self.sp
        if not out:
            return None
        nks = sorted(out)
        rr, cc, vv, Ps, pids = [], [], [], [], []
        off = 0
        for i, nk in enumerate(nks):
            parts = out[nk]
            st = np.concatenate([p_[1] for p_ in parts])
            Uu, inv = sp.unique(st)
            rr.append(np.concatenate([p_[0] for p_ in parts]))
            cc.append(off + inv)
            vv.append(np.concatenate([p_[2] for p_ in parts]))
            Ps.append(Uu)
            pids.append(np.full(Uu.shape[0], i, np.int64))
            off += Uu.shape[0]
        M = sps.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                           shape=(n_src, off))
        op = _Mat(M)
        an = np.maximum(op.fwd(alpha), 0.0)
        return op, np.concatenate(Ps), (nks, np.concatenate(pids)), an

    def _sstep(self, k, kn, src, spt, alpha):
        lo_k, hi_k = min(k, kn), max(k, kn)
        if self.itv[lo_k] == self.itv[hi_k]:
            return self._shidden(lo_k, src, spt, alpha)
        t = int(self.itv[lo_k])
        jn = int(self.itv[kn])
        d = 1 if kn > k else -1
        tr = self.track
        where = (float(tr.lo[t]), float(tr.hi[t]))
        if tr.kind[t] == MASKED:
            return self._smasked(k, kn, src, spt, alpha, t, jn)
        if tr.kind[t] != RESTART:
            M = self.model
            u = 'U' in M.edits
            r = self._sjump(src, spt, alpha, t, d, u and not M.lazy_u)
            if r is None and u and M.lazy_u:
                r = self._sjump(src, spt, alpha, t, d, True)
                if r is not None:
                    self.lazy_u_passes += 1
            if r is not None:
                return r
        op, P = self._restart(src, jn, where)
        return op, P, ([()], np.zeros(P.shape[0], np.int64)), op.fwd(alpha)

    def _smasked(self, k, kn, src, spt, alpha, t, jn):
        """A masked transition (module notes): the edit-free entries cross it by the strict
        chain's masked step; entries with an open edit end here."""
        keys, pidx = spt
        free = np.array([all(e[0] < 0 for e in key) for key in keys], bool)
        rows = np.flatnonzero(free[pidx]) if pidx.size else np.zeros(0, np.int64)
        if rows.size:
            sub, a_sub = src[rows], alpha[rows]
            # the edit-free entries may still differ by their switch tokens: one row per state
            U, inv = self.sp.unique(sub)
            if U.shape[0] < sub.shape[0]:
                G = sps.csr_matrix((np.ones(rows.size), (np.arange(rows.size), inv)),
                                   shape=(rows.size, U.shape[0]))
                a_u = G.T @ a_sub
            else:
                G, a_u = None, a_sub
            op, P, an = self._masked(k, kn, U, a_u, t, jn)
            if G is not None:
                op = _Chain2(_Mat(G), op)
            op = _Blocks(src.shape[0], [(rows, op, P.shape[0], 1.0)])
            return op, P, ([()], np.zeros(P.shape[0], np.int64)), an
        # no edit-free entry reaches the region: restart on the far side
        op, P = self._mask_restart(src, jn, (float(self.track.lo[t]), float(self.track.hi[t])))
        self._mask_restarted.add(t)
        return op, P, ([()], np.zeros(P.shape[0], np.int64)), op.fwd(alpha)

    # -- the chain ------------------------------------------------------------------------------

    def sfilter(self, k0, root, spt, a0, direction):
        """`_Runner.filter` over (state, pattern) entries: live sets, operators, patterns."""
        live, pats, ops = {k0: root}, {k0: spt}, {}
        a = a0 / a0.sum()
        k = k0
        while 0 <= k + direction < self.K:
            kn = k + direction
            op, P, pt, an = self._sstep(k, kn, live[k], pats[k], a)
            an = an * self._emit(kn, P)
            s = an.sum()
            if not s > 0:
                op, P = self._restart(live[k], int(self.itv[kn]), (float(self.pos[min(k, kn)]),
                                                                  float(self.pos[max(k, kn)])))
                pt = ([()], np.zeros(P.shape[0], np.int64))
                an = op.fwd(a) * self._emit(kn, P)
                s = an.sum()
                if not s > 0:
                    raise ChainError('no weight after a restart')
            an = an / s
            keep, dropped = self._sprune(an, pt)
            if keep.size < an.size:
                op.restrict(keep)
                P = P[keep]
                pt = (pt[0], pt[1][keep])
                an = an[keep] / an[keep].sum()
                self.discarded += dropped
            if P.shape[0] > self.o.max_live:
                raise LimitExceeded('live', '%d entries at site %d' % (P.shape[0], kn))
            self.max_live = max(self.max_live, P.shape[0])
            self.max_patterns = max(self.max_patterns, int(np.unique(pt[1]).size))
            live[kn], pats[kn], ops[k] = P, pt, op
            a = an
            k = kn
        return live, ops, pats

    def _choose_root(self):
        """The strict chain's root choice (on the soft candidates), then the root's patterns:
        (j0, P, pattern index, right keys, left keys, tried)."""
        try:
            j0, P0, tried = super()._choose_root()
            cands = [j0]
        except _Impossible as e:
            # no state matches a candidate as called: edits open at the root may explain it
            j0, P0, tried, cands = None, None, [], self._root_candidates()
            err = e
        for j in cands:
            Ps, pid, kR, kL = [], [], [], []
            if P0 is not None:
                Ps, pid, kR, kL = [P0], [np.zeros(P0.shape[0], np.int64)], [()], [()]
            for keyR, keyL, codes in self._root_patterns(j):
                P = self._root_states(j, codes)
                if P is None:
                    continue
                if not kR:                               # no row without an edit
                    Ps, pid, kR, kL = [P[:0]], [np.zeros(0, np.int64)], [()], [()]
                Ps.append(P)
                pid.append(np.full(P.shape[0], len(kR), np.int64))
                kR.append(keyR)
                kL.append(keyL)
            if kR:
                return j, np.concatenate(Ps), np.concatenate(pid), kR, kL, tried or \
                    [(int(j), 0, None)]
        raise err

    def _root_states(self, j0, codes):
        """The root's live states under edited codes (None: none, or a limit reached)."""
        o = self.o
        P, st, stopped = self.sp.start(codes, cap=o.max_live, max_steps=o.start_steps)
        self._count(st)
        return P if stopped is None and P.shape[0] else None

    def run(self):
        sp, o, tr = self.sp, self.o, self.track
        j0, root, rpid, kR, kL, tried = self._choose_root()
        k0 = self._root_site(j0)
        self.max_live = root.shape[0]
        pi = self._pi(root)
        e0 = self._emit(k0, root)
        liveR, opsR, patsR = self.sfilter(k0, root, (kR, rpid), pi * e0, +1)
        liveL, opsL, patsL = self.sfilter(k0, root, (kL, rpid), pi * e0, -1)
        msgR, lsR = self.backward(k0, liveR, opsR, +1)
        msgL, lsL = self.backward(k0, liveL, opsL, -1)
        w0 = pi * e0 * msgR[k0] * msgL[k0]
        z0 = w0.sum()
        if not z0 > 0:
            raise ChainError('zero normalizer: the observation has probability zero')
        log_z = np.log(z0) + lsR + lsL
        lzc = {}
        if self.const:
            cv = np.stack([sp.bit(root, b) for b in self.const], axis=1)
            base = np.exp(self.log_prior) * e0 * msgR[k0] * msgL[k0]
            for vals in {tuple(int(x) for x in r) for r in cv}:
                m = np.all(cv == np.array(vals), axis=1)
                zc = base[m].sum()
                lzc[vals] = float(np.log(zc) + lsR + lsL) if zc > 0 else -np.inf
        else:
            lzc[()] = float(log_z)
        postR = self.rerun(k0, liveR, opsR, pi * e0 * msgL[k0], msgR, +1)
        postL = self.rerun(k0, liveL, opsL, pi * e0 * msgR[k0], msgL, -1)
        live, post, edits = [None] * self.K, [None] * self.K, [None] * self.K
        entries = 0
        t_max = {}                     # each truncation: its largest posterior mass at a site
        for k in range(self.K):
            P, g, (keys, pidx) = (liveR[k], postR[k], patsR[k]) if k >= k0 else \
                (liveL[k], postL[k], patsL[k])
            entries += P.shape[0]
            U, inv = sp.unique(P)
            live[k] = U
            post[k] = np.bincount(inv, weights=g, minlength=U.shape[0])
            mass = np.bincount(pidx, weights=g, minlength=len(keys))
            ek, tk = {}, {}
            for key, w in zip(keys, mass.tolist()):
                for e in key:
                    if e[0] < 0:
                        continue
                    kk = (_letter(e[1]), int(e[0]))
                    ek[kk] = ek.get(kk, 0.0) + w
                    if e[1] in ('Tp', 'Ta'):
                        tk[e] = tk.get(e, 0.0) + w
            for e, w in tk.items():
                t_max[e] = max(t_max.get(e, 0.0), w)
            edits[k] = ek
        g0 = post[k0]
        orient = {}
        for b in sp.cp._orient_bits:
            if b in sp.fixed:
                orient[b] = float(sp.fixed[b])
            else:
                orient[b] = float(g0[sp.bit(live[k0], b) == 1].sum())
        # mean posterior mass on patterns with each kind of edit, over sites
        kinds = {}
        for ek in edits:
            seen = {}
            for (kl, p), w in ek.items():
                seen[kl] = seen.get(kl, 0.0) + w
            for kl, w in seen.items():
                kinds[kl] = kinds.get(kl, 0.0) + w / self.K
        ends = self._end_table()
        diag = dict(root=int(j0), root_size=int(root.shape[0]), candidates=tried,
                    steps=int(self.steps), max_live=int(self.max_live),
                    discarded=float(self.discarded), restarts=int(self.restarts),
                    restart_pos=list(self.restart_pos),
                    restart_skipped_cm=float(sum(h - l for l, h in self.restart_pos)),
                    limits=dict(max_live=int(o.max_live), max_steps=int(o.max_steps),
                                prune=float(o.prune)),
                    states=int(entries), sites=int(self.K), intervals=int(tr.J),
                    **self._mask_diag(),
                    soft=dict(model=self.model.as_dict(), root_site=int(k0),
                              root_patterns=len(kR), max_patterns=int(self.max_patterns),
                              unique_states=int(sum(x.shape[0] for x in live)),
                              lazy_u_passes=int(self.lazy_u_passes), edit_mass=kinds,
                              ends=ends, called_ends=int(sum(e[1] for e in ends)),
                              trunc_expected=float(sum(t_max.values()))))
        if self.restarts or self.mask_restarts:
            diag['log_z_pieces'] = True
        res = ChainResult(float(log_z), self.pos, self.itv, live, post, orient, diag, lzc,
                          list(self.const))
        res.edits = edits
        return res


class SoftLumpedRunner(SoftRunner, LumpedRunner):
    """The lumped chain (TM-2b, `_lumped`) on edited observations: the same patterns and
    classification, on the classes' codes (a class has one code per pair, so the outcome of
    every pair is the same for all of its states; design 4.1).  Live entries are (class
    representative, pattern)."""

    def __init__(self, spec, track, opts, mode='config'):
        SoftRunner.__init__(self, spec, track, opts)
        if mode != 'config':
            from ._lumped import _Classes
            self.C = _Classes(self, mode)

    def _n_root(self):
        return max(1, self.o.n_start, self.o.lump_root_tries)

    def _root_states(self, j0, codes):
        o = self.o
        S, stopped, complete = self._interval_classes(
            j0, max(1, min(o.start_steps, self._budget())), o.lump_root_cap, codes)
        self.root_truncated = self.root_truncated or (bool(S) and not complete)
        return self.C.rep_rows(S) if S and len(S) <= o.max_live else None

    def _sjump(self, src, spt, alpha, t, d, allow_u):
        x = float(self.track.lo[t])
        rates = np.array([m.slope(x) for m in self.spec.maps], float)
        ev_on = self._active(rates).size > 0
        keys, pidx = spt
        C = self.C
        cids = C.of_reps(src) if src.shape[0] else np.zeros(0, np.int64)
        out = {}
        for q, key in enumerate(keys):
            rows = np.flatnonzero(pidx == q)
            if not rows.size:
                continue
            pat = self._pattern(t, d, key, allow_u)
            if pat is None:
                continue
            for nk, f in pat.noevent:
                out.setdefault(nk, []).append((rows, src[rows], np.full(rows.size, f)))
            if not ev_on:
                continue
            sr, dc, w, lb = [], [], [], []
            for i in rows.tolist():
                c = int(cids[i])
                p = C.profile(c)
                if not p.dc.size:
                    continue
                v = rates[C.mapidx(c)][p.de] * p.df
                m = v > 0
                sr.append(np.full(int(m.sum()), i, np.int64))
                dc.append(p.dc[m])
                w.append(v[m])
                lb.append(self._lp[p.de[m]])
            if not sr:
                continue
            sr, dc, w = np.concatenate(sr), np.concatenate(dc), np.concatenate(w)
            lb = np.concatenate(lb)
            D, inv = np.unique(dc, return_inverse=True)
            inv = inv.ravel()
            C.compatible(D.tolist(), np.full(self.sp.n_pairs, -1, np.int8))  # batch codes
            codes = np.stack([C.pair_codes(int(c)) for c in D.tolist()]) if D.size else \
                np.zeros((0, self.sp.n_pairs), np.int8)
            con = pat.fixed >= 0
            ok = (codes[:, con] == pat.fixed[con][None, :]).all(axis=1)
            if not ok.any():
                continue
            oki = np.flatnonzero(ok)
            oc = codes[oki][:, pat.open]
            if oc.shape[1]:
                ur, ui = unique_rows(oc)
            else:
                ur, ui = np.zeros((1, 0), np.int8), np.zeros(oki.size, np.int64)
            for r in range(ur.shape[0]):
                mark = np.zeros(D.size, bool)
                mark[oki[ui == r]] = True
                m0 = mark[inv]
                if not m0.any():
                    continue
                for lab in np.unique(lb[m0]).tolist():
                    combos = pat.event_combos(ur[r], lab)
                    if not combos:
                        continue
                    m = m0 & (lb == lab)
                    st = C.rep_rows(D[inv[m]])
                    for nk, f in combos:
                        out.setdefault(nk, []).append((sr[m], st, w[m] * f))
        return self._assemble(out, src.shape[0], alpha)

    def run(self):
        return self._lump_extras(SoftRunner.run(self))
