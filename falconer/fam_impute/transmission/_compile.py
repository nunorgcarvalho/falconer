r"""The pedigree compiler of `transmission` (TM-1; design `notes/fam_impute/descent_design.md`
sections 2, 3.1 and 3.3).

A family is reduced once per pedigree shape to its **tracked two-valued states** $B$, and the
compiled object answers three questions that stages B and C ask over and over:
which observed partition a state vector implies (`partition`, `pairs`), which state vectors
imply a given observation (`compatible`, `iter_compatible`, `closure`), and how a single
event (a crossover, a label switch) moves a state (`events`, `flip`, `transitions`).  It
holds no rates, priors or map values: stage B supplies every number per state at run time,
from the metadata of the bits and events.

Notation (`relative_covariance.tex`, design 2.1).  Person $i$ carries a maternal and a
paternal allele, sides $u\in\{m,p\}$ coded 0 and 1; $u(i)$ is the corresponding parent.  The
**transmission state** of the meiosis $(i,u)$ at variant $k$ is
$s^{(u)}_{ik}\in\{m,p\}$: $\mathring x^{(u)}_{ik}$ is a copy of $\mathring x^{(s)}_{u(i),k}$.
A bit value 0 is $s=m$ and 1 is $s=p$ (the writeup's indicator is
$T^{(u)}_{ik}=1-s$).  Every allele is a copy of one **founder allele**; the alleles of the
genotyped people, grouped by founder allele, form the observed IBD partition $\Pi^O$.

Labels (design 3.3).  The data present a genotyped person's alleles under two labels,
"haplotype 1" and "haplotype 2" (coded 0 and 1).  A person is **labeled** when her labels are
tracked (any phase or parent-of-origin evidence, however soft), **unlabeled** when they carry
nothing (unphased; her two alleles are then exchangeable in the observation).  The flag is per
person; the three data levels of the design are presets of the numbers stage B attaches, not
modes of the compiler.  A labeled non-founder $i$ has a **label state**
$\sigma_i\in\{0,1\}$: $\sigma_i=1$ when haplotype 1 is her allele from her mother *in the
graph* (side 0), so label $l$ holds side $l\oplus(1-\sigma_i)$.  When her parents' couple is
unoriented (below), her true maternal allele is side $o$, so "haplotype 1 is truly maternal"
is $\sigma_i\oplus o$; `label_orientation` names that $o$.  A labeled genotyped founder needs
no label state: her two alleles are interchangeable in the model, so her labels are taken as
its sides (label $l$ = side $l$), and origin evidence on her is meaningless.

Tracked states (design 3.1).  The compiler
  1. drops latent people who are not targets and have no genotyped or target descendant;
  2. gives a missing parent's side a fresh founder allele (a latent founder with one child is
     the special case of item 3 with nothing to track);
  3. **pins** one meiosis of every founder whose two alleles are exchangeable (any founder but
     a labeled genotyped one) to $s=m$, and tracks her other meioses relative to it (the
     Lander-Green founder reduction): a founder with $c$ children contributes $c-1$ bits;
  4. gives every group of **unoriented couples** (pedImpute's `oriented=false`: which member
     is the mother is not known; couples sharing a person form one group, since her sex ties
     their orientations) one constant **orientation** bit $o$: $o=0$ when the graph's roles
     are the true sexes, $o=1$ when every member's sex is the other one.  It has no events
     (constant along the genome); it changes only which map the meioses *out of* the group's
     members use, and how origin evidence on their children is read ($\sigma\oplus o$).
     `orientation='exchangeable'` leaves it out (one orientation is tracked and the other
     follows).  That is valid whenever nothing can tell the orientations apart: sex-averaged
     maps and no origin evidence on the couple's children (stage B decides; the graph's
     sides are then mere names).  A further reduction by the couple's mirror image would
     need both members exchangeable in the graph (both founders with the same children); the
     compiler does not attempt it.
Each label state is one more bit.  $B$ = tracked meioses + label states + orientation bits.

Bits are ordered so that a person's bits (her two incoming meioses, then her label state)
follow those of her ancestors; orientation bits come last.  A state vector is a Python int
whose bit $j$ is the value of tracked bit $j$; `to_bits` and `from_bits` convert.

Events.  Stage B's chain moves by events, each flipping a fixed set of bits (`events`):
  * a crossover in a tracked meiosis flips its bit (kind 'meiosis');
  * a crossover in a pinned founder meiosis flips every other tracked meiosis of that founder
    (the quotient of the founder symmetry), kind 'meiosis';
  * a label switch of a labeled non-founder flips her label state (kind 'label'); a labeled
    non-founder's own meioses to her children refer to the model's sides and are untouched;
  * a label switch of a labeled genotyped founder flips every one of her meioses (her labels
    are the model's sides), kind 'label'.
Pinned meioses of founders with a single child flip nothing and are listed in `silent`.
Each event names its transmitting parent and that parent's sex in the graph (`sex0`), and the
orientation bit that swaps it (`orient`, -1 when none): stage B picks the female or male map
from those.

Observations.  The observed people are the genotyped ones.  Their **slots** are coded per
person $j$ (position in `observed`): a labeled person has slots $2j$ (haplotype 1) and $2j+1$
(haplotype 2); an unlabeled person has the single code $2j$, used for both of her alleles.
  * `partition(state)` is the observed IBD partition, canonical: a `Partition`, the sorted
    tuple of its classes, each the sorted tuple of the slot codes of its alleles (an
    unlabeled person's code appears twice in one class when her two alleles are IBD).  It is
    the partition of the labeled haplotypes up to exchanging each unlabeled person's two
    alleles, and a complete invariant of that orbit.  Mixed pairs are natural: a class may hold
    "haplotype 1 of a labeled person" and "an allele of an unlabeled one".
  * `partition(state, targets=True)` adds the targets' alleles, slot codes
    $2n_O+2t+u$ for target $t$ and side $u$: the joint partition that fixes the targets' copy
    configuration $c$ (design 2.3; a target allele in a class without observed slots is
    "unobserved", and two target alleles can share such a class).  A target that is a founder
    of the subpedigree (a latent parent whose own parents are outside it) has exchangeable
    alleles: both get the code $2n_O+2t$, like an unlabeled person's, and her alleles are
    told apart only by whom they are shared with (`target_exchangeable`).
  * `pairs(state)` is the pairwise summary a set of IBD segments gives (`PairObservation`), per
    pair of observed people $a<b$: two labeled people, the 2x2 sharing of their haplotypes
    (code $e_{00}+2e_{01}+4e_{10}+8e_{11}$, $e_{xy}$ = haplotype $x$ of $a$ IBD with
    haplotype $y$ of $b$); a labeled $a$ and an unlabeled $b$, how many of $b$'s alleles each
    haplotype of $a$ shares (code $c_0+3c_1$, and symmetrically); two unlabeled people, the IBD
    count $\sum_c\min(m_a(c),m_b(c))$ over classes $c$ with multiplicities $m$ (0, 1 or 2).
    A self entry per person (her two alleles IBD: a run of homozygosity in an inbred person)
    is part of the format, `None` when not observed (the default; v1 assumes outbred data).
    Several partitions can share one pair summary (which haplotype three unlabeled people
    share is not stated); stage C weighs them (design 3.3).

Enumeration.  `iter_compatible(obs)` lists the compatible set
$C=\{\mathbf s:\ \text{obs}(\mathbf s)=\text{obs}\}$ lazily, by depth-first search over the
people in topological order: a person's alleles are fixed once her bits are, and she is checked
against every observed person before her (exact pairwise tests, then the exact partition at the
leaf), so no branch outside $C$ survives past the first observed person it contradicts.
`fixed` pins chosen bits (for instance a label state known from parent of origin), so states of
zero weight are never created.  `compatible` collects up to a cap on the states and a limit on
the search steps (`max_steps`): in large windows the work per state found, not the number of
states, is what grows (dead branches below the first contradicted observed person).  `closure(seeds, obs)` is
the lazy form stage B uses along the chromosome: the states of $C$ reachable from `seeds` by
single events inside $C$ (hidden moves), never touching the rest of $C$.

Usage:

    cp = compile_pedigree(mother, father, genotyped=g, labeled=lab, targets=t, sex=sex)
    cp.B, cp.bits, cp.events
    obs = cp.pairs(state)                    # or cp.partition(state)
    cs = cp.compatible(obs, cap=10000)       # CompatibleSet(states, complete)
    for s in cp.iter_compatible(obs, fixed={bit: value}): ...
    reach = cp.closure(seeds, obs)
    src, dst, ev = cp.transitions(states)
"""
from dataclasses import dataclass, field

import numpy as np

__all__ = ['compile_pedigree', 'CompiledPedigree', 'Partition', 'PairObservation',
           'CompatibleSet', 'KIND_MEIOSIS', 'KIND_LABEL', 'KIND_ORIENTATION', 'KIND_LINK',
           'KIND_SIDE', 'KIND_NAMES', 'LinkInput']

KIND_MEIOSIS, KIND_LABEL, KIND_ORIENTATION, KIND_LINK, KIND_SIDE = 0, 1, 2, 3, 4
KIND_NAMES = ('meiosis', 'label', 'orientation', 'link', 'side')

# how a person's allele of one side is obtained (`_src`)
_SRC_OWN = 0                    # a founder allele of her own (founder, or a missing parent)
_SRC_PIN = 1                    # pinned meiosis: the parent's maternal allele
_SRC_BIT = 2                    # tracked meiosis: the parent's allele chosen by a bit


@dataclass(frozen=True)
class Partition:
    """A canonical observed (or joint) IBD partition: `classes` is the sorted tuple of the
    classes, each a sorted tuple of slot codes (module notes).  Hashable."""
    classes: tuple

    def __len__(self):
        return len(self.classes)


@dataclass(frozen=True)
class LinkInput:
    r"""A link between two founder units of a (sub)pedigree (TM-2c, design 3.4.2): the
    structure the compiler needs; the law (stationary probabilities, rates) is stage B's.

    a, b      input node indices of the two ends; an end is a founder of the subpedigree (both
              of her alleles are founder alleles) or a non-founder with a missing parent (the
              allele of that side)
    pairs     tuple of (i, j): allele i of a and allele j of b (sides: 0 maternal, 1 paternal,
              the person's true sides) are copies of one allele outside; one value *on(i, j)*
              each.  For a non-founder end the side must be her missing parent's
    doubles   tuple of (k1, k2), indices into `pairs` whose two values may be on at once (the
              relationship can share both alleles; the pairs must involve both alleles of
              each end); one value each
    switches  tuple of (k1, k2), indices into `pairs` whose values one crossover can turn into
              each other (two outside paths that fork above a shared meiosis, design 3.4.2
              as built in TM-2c)
    meta      anything stage B needs to price the values (carried along, not read here)"""
    a: int
    b: int
    pairs: tuple
    doubles: tuple = ()
    meta: object = None
    switches: tuple = ()


@dataclass(frozen=True)
class PairObservation:
    """The pairwise IBD summary of the observed people (module notes).

    codes     tuple, one code per pair (a, b), a < b, in the order of `CompiledPedigree.pair_index`;
              a negative code leaves the pair unconstrained (TM-2: a pair whose sharing comes
              through people outside the window)
    self_ibd  tuple of 0/1 per observed person (her two alleles IBD), or None: not observed"""
    codes: tuple
    self_ibd: tuple = None


@dataclass
class CompatibleSet:
    """States of a compatible set: `states` a list of ints (state vectors), `complete` False
    when the enumeration stopped early; `stopped` says why: 'cap' (then `states` holds the
    first `cap`), 'steps' (the work limit `max_steps` was reached), or None (complete)."""
    states: list
    complete: bool
    stopped: str = None

    def __len__(self):
        return len(self.states)


def _pair_code(A, la, B, lb):
    """The pair code of two people with allele ids A and B (each (id of label/side 0, id of
    label/side 1)); la, lb: whether each is labeled (module notes)."""
    if la and lb:
        return ((A[0] == B[0]) + 2 * (A[0] == B[1]) + 4 * (A[1] == B[0])
                + 8 * (A[1] == B[1]))
    if la:
        return (A[0] == B[0]) + (A[0] == B[1]) + 3 * ((A[1] == B[0]) + (A[1] == B[1]))
    if lb:
        return (B[0] == A[0]) + (B[0] == A[1]) + 3 * ((B[1] == A[0]) + (B[1] == A[1]))
    if A[0] == A[1]:
        return min(2, (B[0] == A[0]) + (B[1] == A[0]))
    return min(1, (B[0] == A[0]) + (B[1] == A[0])) + min(1, (B[0] == A[1]) + (B[1] == A[1]))


def _topo_order(mo, fa):
    """A topological order (parents first; ties by index), or ValueError on a cycle."""
    n = mo.size
    depth = np.full(n, -1, dtype=np.int64)
    for v in range(n):
        if depth[v] >= 0:
            continue
        stack = [v]
        on = set()
        while stack:
            x = stack[-1]
            if depth[x] >= 0:
                stack.pop()
                continue
            on.add(x)
            todo = [p for p in (mo[x], fa[x]) if p >= 0 and depth[p] < 0]
            if todo:
                for p in todo:
                    if p in on:
                        raise ValueError('the pedigree has a cycle')
                stack.extend(todo)
                continue
            depth[x] = 1 + max([depth[p] for p in (mo[x], fa[x]) if p >= 0], default=-1)
            on.discard(x)
            stack.pop()
    return np.lexsort((np.arange(n), depth)), depth


def compile_pedigree(mother, father, *, genotyped, labeled=None, targets=None, sex=None,
                     unoriented=(), orientation='track', prune=True, links=()):
    r"""Compile a (sub)pedigree: a `CompiledPedigree`.

    mother, father  (n,) int parent of each node (-1 unknown), any node order (no cycles)
    genotyped       (n,) bool: the observed people
    labeled         (n,) bool: whose labels are tracked (default none: all unphased); only
                    genotyped people are labeled
    targets         node indices of the latent people whose alleles are wanted (default: the
                    latent parents of genotyped people)
    sex             (n,) int8 sex in the graph (0 female, 1 male, -1 unknown, then taken from
                    the node's role as a parent); event metadata only
    unoriented      iterable of (mother, father) couples whose orientation is not known
    orientation     'track' (default): one constant bit per group of unoriented couples;
                    'exchangeable': no bit (module notes for when this is valid)
    prune           drop latent non-targets without a genotyped or target descendant
                    (default True)
    links           iterable of `LinkInput` (TM-2c): links between founder units; a link with
                    an end dropped by pruning is left out (`links_dropped`)"""
    mo = np.asarray(mother, dtype=np.int64).ravel()
    fa = np.asarray(father, dtype=np.int64).ravel()
    n = mo.size
    if fa.size != n:
        raise ValueError('mother and father must have the same length')
    if np.any((mo < -1) | (mo >= n) | (fa < -1) | (fa >= n)):
        raise ValueError('parent indices out of range')
    if np.any((mo >= 0) & (mo == fa)):
        raise ValueError('a node has the same mother and father')
    gen = np.asarray(genotyped, dtype=bool).ravel()
    if gen.size != n:
        raise ValueError('genotyped must have %d entries' % n)
    lab = np.zeros(n, dtype=bool) if labeled is None else np.asarray(labeled, dtype=bool).ravel()
    if lab.size != n:
        raise ValueError('labeled must have %d entries' % n)
    if np.any(lab & ~gen):
        raise ValueError('only genotyped people can be labeled')
    if orientation not in ('track', 'exchangeable'):
        raise ValueError("orientation must be 'track' or 'exchangeable'")
    if targets is None:
        par = np.concatenate([mo[gen], fa[gen]])
        par = np.unique(par[par >= 0])
        tg = par[~gen[par]]
    else:
        tg = np.unique(np.asarray(targets, dtype=np.int64).ravel())
        if np.any((tg < 0) | (tg >= n)):
            raise ValueError('targets out of range')
        if np.any(gen[tg]):
            raise ValueError('targets must be latent')
    sx = (np.full(n, -1, dtype=np.int8) if sex is None
          else np.asarray(sex, dtype=np.int8).ravel().copy())
    if sx.size != n:
        raise ValueError('sex must have %d entries' % n)
    sx[mo[mo >= 0]] = np.where(sx[mo[mo >= 0]] < 0, 0, sx[mo[mo >= 0]])
    sx[fa[fa >= 0]] = np.where(sx[fa[fa >= 0]] < 0, 1, sx[fa[fa >= 0]])
    order, _ = _topo_order(mo, fa)

    # 1. barren latent nodes (no genotyped or target node at or below them)
    keep = np.ones(n, dtype=bool)
    if prune:
        need = gen.copy()
        need[tg] = True
        for v in order[::-1].tolist():
            if need[v]:
                for p in (mo[v], fa[v]):
                    if p >= 0:
                        need[p] = True
        keep = need
    nodes = order[keep[order]]
    m = nodes.size
    loc = np.full(n, -1, dtype=np.int64)
    loc[nodes] = np.arange(m)
    lmo = np.where(mo[nodes] >= 0, loc[np.maximum(mo[nodes], 0)], -1)
    lfa = np.where(fa[nodes] >= 0, loc[np.maximum(fa[nodes], 0)], -1)
    lk, dropped = [], []
    for L in links or ():
        if not (0 <= L.a < n and 0 <= L.b < n) or L.a == L.b:
            raise ValueError('a link needs two distinct nodes in range')
        if loc[L.a] < 0 or loc[L.b] < 0:
            dropped.append(L)
            continue
        lk.append(LinkInput(int(loc[L.a]), int(loc[L.b]), tuple(tuple(int(x) for x in q)
                                                                  for q in L.pairs),
                            tuple(tuple(int(x) for x in q) for q in L.doubles), L.meta,
                            tuple(tuple(int(x) for x in q) for q in L.switches)))
    out = CompiledPedigree._build(nodes, lmo, lfa, gen[nodes], lab[nodes], loc[tg], sx[nodes],
                                  [(int(loc[a]), int(loc[b])) for a, b in unoriented
                                   if 0 <= a < n and 0 <= b < n and loc[a] >= 0 and loc[b] >= 0],
                                  orientation, lk)
    out.links_dropped = dropped
    return out


@dataclass
class CompiledPedigree:
    r"""A compiled (sub)pedigree (module notes).  Local nodes are numbered in topological order.

    nodes        (n,) input index of each local node
    mother, father  (n,) local parents (-1: missing; that side is a fresh founder allele)
    genotyped, labeled  (n,) bool
    sex          (n,) int8 sex in the graph (role-filled)
    targets      (t,) local target nodes, in the order of their input indices
    observed     (n_O,) local genotyped nodes in the order of their input indices: the order of
                 the slot codes and of the pairs
    B            number of tracked bits
    bit_kind     (B,) KIND_MEIOSIS / KIND_LABEL / KIND_ORIENTATION
    bit_person   (B,) the child of a meiosis, the labeled person, or -1 (orientation)
    bit_side     (B,) side of a meiosis in the child (0 maternal, 1 paternal), else -1
    bit_parent   (B,) the transmitting parent of a meiosis, else -1
    bit_group    (B,) the group of an orientation bit (index into `orientation_groups`), else -1
    meiosis_bit  dict (child, side) -> bit, for tracked meioses
    pinned       list of (child, side, parent) pinned founder meioses
    label_bit    dict person -> bit
    label_orientation  dict label bit -> the orientation bit of the person's parents' couple
    orientation_groups list of (members (local nodes), bit or -1)
    orient_of    (n,) orientation bit of each node's group, -1 when oriented
    events       list of `Event`; `silent` the pinned meioses whose crossovers flip nothing
    n_founder_alleles  number of founder-allele ids
    pair_index   list of (a, b) positions into `observed`, the order of `PairObservation.codes`"""
    nodes: np.ndarray
    mother: np.ndarray
    father: np.ndarray
    genotyped: np.ndarray
    labeled: np.ndarray
    sex: np.ndarray
    targets: np.ndarray
    observed: np.ndarray
    B: int
    bit_kind: np.ndarray
    bit_person: np.ndarray
    bit_side: np.ndarray
    bit_parent: np.ndarray
    bit_group: np.ndarray
    meiosis_bit: dict
    pinned: list
    label_bit: dict
    label_orientation: dict
    orientation_groups: list
    orient_of: np.ndarray
    events: list
    silent: list
    n_founder_alleles: int
    pair_index: list
    _src: list = field(repr=False, default=None)
    _unit_bits: list = field(repr=False, default=None)
    _obs_pos: np.ndarray = field(repr=False, default=None)
    _orient_bits: list = field(repr=False, default=None)
    _enum_order: list = field(repr=False, default=None)
    links: list = field(default_factory=list)
    side_bit: dict = field(default_factory=dict)
    _link_order: list = field(repr=False, default_factory=list)
    links_dropped: list = field(default_factory=list)

    # -- construction ---------------------------------------------------------------------

    @classmethod
    def _build(cls, nodes, mo, fa, gen, lab, tg, sx, couples, orientation, links=()):
        n = nodes.size
        founder = (mo < 0) & (fa < 0)
        kids = [[] for _ in range(n)]
        for v in range(n):
            for u, p in ((0, mo[v]), (1, fa[v])):
                if p >= 0:
                    kids[p].append((v, u))
        # orientation groups: union-find over the members of unoriented couples
        lab_g = list(range(n))

        def find(x):
            while lab_g[x] != x:
                lab_g[x] = lab_g[lab_g[x]]
                x = lab_g[x]
            return x
        inc = set()
        for a, b in couples:
            inc.update((a, b))
            ra, rb = find(a), find(b)
            if ra != rb:
                lab_g[max(ra, rb)] = min(ra, rb)
        groups = {}
        for v in sorted(inc):
            groups.setdefault(find(v), []).append(v)
        bit_kind, bit_person, bit_side, bit_parent, bit_group = [], [], [], [], []

        def new_bit(kind, person=-1, side=-1, parent=-1, group=-1):
            bit_kind.append(kind)
            bit_person.append(person)
            bit_side.append(side)
            bit_parent.append(parent)
            bit_group.append(group)
            return len(bit_kind) - 1
        # pins: a founder whose alleles are exchangeable pins her first meiosis
        pin = set()
        for p in range(n):
            if founder[p] and not (gen[p] and lab[p]) and kids[p]:
                pin.add(kids[p][0])
        src = [[None, None] for _ in range(n)]
        unit_bits = [[] for _ in range(n)]
        meiosis_bit, label_bit, pinned = {}, {}, []
        nid = 0
        for v in range(n):
            if founder[v]:
                src[v] = [(_SRC_OWN, nid), (_SRC_OWN, nid + 1)]
                nid += 2
            else:
                for u, p in ((0, mo[v]), (1, fa[v])):
                    if p < 0:
                        src[v][u] = (_SRC_OWN, nid)
                        nid += 1
                    elif (v, u) in pin:
                        src[v][u] = (_SRC_PIN, int(p))
                        pinned.append((v, u, int(p)))
                    else:
                        b = new_bit(KIND_MEIOSIS, v, u, int(p))
                        meiosis_bit[(v, u)] = b
                        src[v][u] = (_SRC_BIT, int(p), b)
                        unit_bits[v].append(b)
            if gen[v] and lab[v] and not founder[v]:
                b = new_bit(KIND_LABEL, v)
                label_bit[v] = b
                unit_bits[v].append(b)
        orient_of = np.full(n, -1, dtype=np.int64)
        ogroups = []
        obits = []
        for gi, (r, mem) in enumerate(sorted(groups.items())):
            b = -1
            if orientation == 'track':
                b = new_bit(KIND_ORIENTATION, group=gi)
                obits.append(b)
            for v in mem:
                orient_of[v] = b
            ogroups.append((np.array(mem, dtype=np.int64), b))
        label_orientation = {}
        for v, b in label_bit.items():
            o = orient_of[mo[v]] if mo[v] >= 0 else -1
            if o < 0 and fa[v] >= 0:
                o = orient_of[fa[v]]
            label_orientation[b] = int(o)
        # the enumeration's order: a topological order that reaches observed people as soon
        # as possible.  Greedily, the unplaced observed person whose unplaced ancestors carry
        # the fewest bits is placed next, after those ancestors (in topological order), so a
        # branch is checked as soon as few bits have been chosen; the rest follows
        anc = []
        for v in range(n):
            a = {v}
            for p in (mo[v], fa[v]):
                if p >= 0:
                    a |= anc[p]
            anc.append(a)
        nb = [len(unit_bits[v]) for v in range(n)]
        placed = [False] * n
        eo = []
        todo = [v for v in range(n) if gen[v]]
        while todo:
            o = min(todo, key=lambda x: (sum(nb[a] for a in anc[x] if not placed[a]), x))
            todo.remove(o)
            for a in sorted(anc[o]):
                if not placed[a]:
                    placed[a] = True
                    eo.append(a)
        eo += [v for v in range(n) if not placed[v]]
        # links (TM-2c, design 3.4.2): a side bit per linked founder whose two alleles are
        # exchangeable in the model (pinned, or labeled with her labels as sides), then the
        # one-hot value bits of each group, owned by the end placed later in `eo`
        eopos = {v: i for i, v in enumerate(eo)}
        side_bit = {}
        groups = []
        for g, L in enumerate(links or ()):
            a, b = int(L.a), int(L.b)
            pairs = [tuple(int(x) for x in q) for q in L.pairs]
            if not pairs:
                raise ValueError('a link needs at least one pair')
            for v, sd in [(a, q[0]) for q in pairs] + [(b, q[1]) for q in pairs]:
                if sd not in (0, 1):
                    raise ValueError('link sides are 0 or 1')
                if not founder[v] and src[v][sd][0] != _SRC_OWN:
                    raise ValueError('a link end that is not a founder needs a missing parent '
                                     'on the linked side')
            for k1, k2 in L.doubles:
                (i1, j1), (i2, j2) = pairs[k1], pairs[k2]
                if i1 == i2 or j1 == j2 or not (founder[a] and founder[b]):
                    raise ValueError('a double value needs both alleles of two founders')
            for v in (a, b):
                if founder[v] and v not in side_bit and (kids[v] or (gen[v] and lab[v])):
                    side_bit[v] = new_bit(KIND_SIDE, v)
                    unit_bits[v].append(side_bit[v])
            later, early = (b, a) if eopos[b] > eopos[a] else (a, b)
            bits = []
            for k in range(len(pairs) + len(L.doubles)):
                bits.append(new_bit(KIND_LINK, later, k, -1, g))
                unit_bits[later].append(bits[-1])

            def rw(i, j):
                # (later node, its side, its side bit, earlier node, its side, its side bit)
                li, ei = (i, j) if later == a else (j, i)
                return (later, li, side_bit.get(later, -1), early, ei, side_bit.get(early, -1))
            rws = [[rw(i, j)] for i, j in pairs] + \
                [[rw(*pairs[k1]), rw(*pairs[k2])] for k1, k2 in L.doubles]
            sw = sorted({tuple(sorted((int(x), int(y)))) for x, y in L.switches})
            if any(x == y or not (0 <= x < len(pairs) and 0 <= y < len(pairs)) for x, y in sw):
                raise ValueError('a switch joins two different pairs of the link')
            groups.append(dict(ends=(a, b), later=later, early=early, pairs=pairs,
                               doubles=[tuple(int(x) for x in d) for d in L.doubles],
                               switches=sw, bits=bits, rewrites=rws, meta=L.meta))
        # events
        events, silent = [], []
        for (v, u), b in meiosis_bit.items():
            p = int(mo[v] if u == 0 else fa[v])
            events.append(Event(mask=1 << b, kind=KIND_MEIOSIS, person=v, side=u, parent=p,
                                sex0=int(sx[p]), orient=int(orient_of[p])))
        for v, u, p in pinned:
            mask = 0
            for c, w in kids[p]:
                if (c, w) in meiosis_bit:
                    mask |= 1 << meiosis_bit[(c, w)]
            if p in side_bit:
                mask |= 1 << side_bit[p]
            if mask:
                events.append(Event(mask=mask, kind=KIND_MEIOSIS, person=v, side=u, parent=p,
                                    sex0=int(sx[p]), orient=int(orient_of[p])))
            else:
                silent.append((v, u, p))
        for v, b in label_bit.items():
            events.append(Event(mask=1 << b, kind=KIND_LABEL, person=v))
        for v in range(n):
            if founder[v] and gen[v] and lab[v]:
                mask = 0
                for c, w in kids[v]:
                    mask |= 1 << meiosis_bit[(c, w)]
                if v in side_bit:
                    mask |= 1 << side_bit[v]
                if mask:
                    events.append(Event(mask=mask, kind=KIND_LABEL, person=v))
        for g, G in enumerate(groups):
            bits, npair = G['bits'], len(G['pairs'])
            for k in range(npair):
                events.append(Event(mask=1 << bits[k], kind=KIND_LINK, person=G['later'],
                                    side=k, link=g, value=k, dirbit=bits[k]))
            for q, (k1, k2) in enumerate(G['doubles']):
                bd = bits[npair + q]
                # between the single value k1 and the double: path k2 turns on or off
                events.append(Event(mask=(1 << bd) | (1 << bits[k1]), kind=KIND_LINK,
                                    person=G['later'], side=npair + q, link=g, value=k2,
                                    dirbit=bd))
                events.append(Event(mask=(1 << bd) | (1 << bits[k2]), kind=KIND_LINK,
                                    person=G['later'], side=npair + q, link=g, value=k1,
                                    dirbit=bd))
            for q, (k1, k2) in enumerate(G['switches']):
                # single k1 <-> single k2: the direction bit is k1's (1: from k1 to k2)
                events.append(Event(mask=(1 << bits[k1]) | (1 << bits[k2]), kind=KIND_LINK,
                                    person=G['later'], side=-1 - q, link=g, value=k2,
                                    dirbit=bits[k1]))
        events.sort(key=lambda e: (e.kind, e.person, e.side, e.mask))
        # groups in the order their later ends are placed: an earlier end's alleles are final
        # when a later end copies them
        link_order = sorted(range(len(groups)), key=lambda g: eopos[groups[g]['later']])
        observed = np.flatnonzero(gen).astype(np.int64)
        observed = observed[np.argsort(nodes[observed], kind='stable')]   # by input index
        obs_pos = np.full(n, -1, dtype=np.int64)
        obs_pos[observed] = np.arange(observed.size)
        no = observed.size
        pair_index = [(a, b) for a in range(no) for b in range(a + 1, no)]
        B = len(bit_kind)
        return cls(nodes=np.asarray(nodes, dtype=np.int64), mother=np.asarray(mo, np.int64),
                   father=np.asarray(fa, np.int64), genotyped=np.asarray(gen, bool),
                   labeled=np.asarray(lab, bool), sex=np.asarray(sx, np.int8),
                   targets=np.asarray(tg, dtype=np.int64), observed=observed, B=B,
                   bit_kind=np.array(bit_kind, dtype=np.int8),
                   bit_person=np.array(bit_person, dtype=np.int64),
                   bit_side=np.array(bit_side, dtype=np.int8),
                   bit_parent=np.array(bit_parent, dtype=np.int64),
                   bit_group=np.array(bit_group, dtype=np.int64),
                   meiosis_bit=meiosis_bit, pinned=pinned, label_bit=label_bit,
                   label_orientation=label_orientation, orientation_groups=ogroups,
                   orient_of=orient_of, events=events, silent=silent, n_founder_alleles=nid,
                   pair_index=pair_index, _src=src, _unit_bits=unit_bits, _obs_pos=obs_pos,
                   _orient_bits=obits, _enum_order=eo, links=groups, side_bit=side_bit,
                   _link_order=link_order)

    # -- sizes and metadata ---------------------------------------------------------------

    @property
    def n(self):
        return int(self.nodes.size)

    @property
    def n_meioses(self):
        """Meioses in the subpedigree (tracked, pinned)."""
        return len(self.meiosis_bit) + len(self.pinned)

    def counts(self):
        """dict of the bit counts by kind, and the meioses pinned."""
        k = np.bincount(self.bit_kind.astype(np.int64), minlength=5) if self.B else np.zeros(5, int)
        return {'B': self.B, 'meiosis': int(k[0]), 'label': int(k[1]),
                'orientation': int(k[2]), 'link': int(k[3]), 'side': int(k[4]),
                'links': len(self.links), 'pinned': len(self.pinned), 'nodes': self.n,
                'observed': int(self.observed.size), 'targets': int(self.targets.size)}

    def describe_bit(self, b):
        """A readable name of bit b (local node indices)."""
        k = int(self.bit_kind[b])
        if k == KIND_MEIOSIS:
            return 'meiosis %d->%d (%s side)' % (self.bit_parent[b], self.bit_person[b],
                                                 'maternal' if self.bit_side[b] == 0 else 'paternal')
        if k == KIND_LABEL:
            return 'label of %d' % self.bit_person[b]
        if k == KIND_SIDE:
            return 'side of %d' % self.bit_person[b]
        if k == KIND_LINK:
            return 'link %d value %d' % (self.bit_group[b], self.bit_side[b])
        return 'orientation of group %d' % self.bit_group[b]

    # -- states -------------------------------------------------------------------------

    def to_bits(self, states):
        """(k, B) uint8 bits of state vectors (ints)."""
        s = list(states)
        out = np.zeros((len(s), self.B), dtype=np.uint8)
        for i, x in enumerate(s):
            for b in range(self.B):
                out[i, b] = (x >> b) & 1
        return out

    @staticmethod
    def from_bits(bits):
        """State vectors (list of ints) of a (k, B) 0/1 array."""
        bits = np.asarray(bits)
        return [int(sum(int(v) << j for j, v in enumerate(row))) for row in bits]

    def flip(self, state, event):
        """The state after `event` (an `Event` or its index)."""
        e = self.events[event] if not isinstance(event, Event) else event
        return state ^ e.mask

    def sigma(self, state, v):
        """The label state of labeled node v (1: haplotype 1 is her graph-maternal allele);
        1 for a labeled founder (her labels are the model's sides)."""
        b = self.label_bit.get(int(v))
        return 1 if b is None else (state >> b) & 1

    # -- the state-to-partition function --------------------------------------------------

    def _founder_map(self, state):
        """Founder-allele ids after the link values of `state` (TM-2c): a list, raw id -> id
        (an on value makes the later end's allele a copy of the earlier end's), or None when
        the state is not valid: two values of one group on, or one founder allele made a copy
        of two different alleles."""
        fid = list(range(self.n_founder_alleles))
        for g in self._link_order:
            G = self.links[g]
            on = [k for k, b in enumerate(G['bits']) if (state >> b) & 1]
            if len(on) > 1:
                return None
            if not on:
                continue
            for lv, ls, la, ev, es, ea in G['rewrites'][on[0]]:
                lr = self._src[lv][ls ^ (((state >> la) & 1) if la >= 0 else 0)][1]
                er = self._src[ev][es ^ (((state >> ea) & 1) if ea >= 0 else 0)][1]
                new = fid[er]
                if fid[lr] != lr and fid[lr] != new:
                    return None
                fid[lr] = new
        return fid

    def valid(self, state):
        """Whether a state is valid (always, without links; `_founder_map`)."""
        return not self.links or self._founder_map(state) is not None

    def _person_alleles(self, v, state, al, fid=None):
        out = []
        for s in self._src[v]:
            if s[0] == _SRC_OWN:
                out.append(s[1] if fid is None else fid[s[1]])
            elif s[0] == _SRC_PIN:
                out.append(al[s[1]][0])
            else:
                out.append(al[s[1]][(state >> s[2]) & 1])
        return out

    def alleles(self, state, links=True):
        """Founder-allele id of each node's (maternal, paternal) allele: a list of pairs;
        None for a state that is not valid.  links=False ignores the link values (the
        window's own partition)."""
        fid = None
        if self.links and links:
            fid = self._founder_map(state)
            if fid is None:
                return None
        al = [None] * self.n
        for v in range(self.n):
            al[v] = self._person_alleles(v, state, al, fid)
        return al

    def class_map(self, states):
        """Vectorized founder-allele ids: (k, n, 2) int64 for state vectors `states` (with
        links: per state, -1 for states that are not valid)."""
        if self.links:
            out = []
            for s in states:
                al = self.alleles(int(s))
                out.append(np.full((self.n, 2), -1) if al is None else np.array(al))
            return np.array(out, dtype=np.int64).reshape(-1, self.n, 2)
        bits = self.to_bits(states).astype(np.int64)
        k = bits.shape[0]
        cm = np.zeros((k, self.n, 2), dtype=np.int64)
        for v in range(self.n):
            for u, s in enumerate(self._src[v]):
                if s[0] == _SRC_OWN:
                    cm[:, v, u] = s[1]
                elif s[0] == _SRC_PIN:
                    cm[:, v, u] = cm[:, s[1], 0]
                else:
                    cm[:, v, u] = np.where(bits[:, s[2]] == 0, cm[:, s[1], 0], cm[:, s[1], 1])
        return cm

    def _labeled_ids(self, v, a, state):
        """The founder ids of an observed person's alleles in label order (labeled) or side
        order (unlabeled)."""
        if self.labeled[v]:
            return (a[0], a[1]) if self.sigma(state, v) else (a[1], a[0])
        return (a[0], a[1])

    def _canon(self, al, state, targets):
        cls = {}
        for j, v in enumerate(self.observed.tolist()):
            h = self._labeled_ids(v, al[v], state)
            if self.labeled[v]:
                cls.setdefault(h[0], []).append(2 * j)
                cls.setdefault(h[1], []).append(2 * j + 1)
            else:
                cls.setdefault(h[0], []).append(2 * j)
                cls.setdefault(h[1], []).append(2 * j)
        if targets:
            base = 2 * self.observed.size
            for t, v in enumerate(self.targets.tolist()):
                ex = self.mother[v] < 0 and self.father[v] < 0
                for u in (0, 1):
                    cls.setdefault(al[v][u], []).append(base + 2 * t + (0 if ex else u))
        return Partition(tuple(sorted(tuple(sorted(c)) for c in cls.values())))

    def partition(self, state, targets=False, links=True):
        """The canonical observed IBD partition of a state (`Partition`); targets=True: the
        joint partition with the targets' alleles (their copy configuration).  None for a
        state that is not valid; links=False: the window's own partition."""
        al = self.alleles(state, links)
        return None if al is None else self._canon(al, state, targets)

    def pairs(self, state, self_ibd=False):
        """The pairwise IBD summary of a state (`PairObservation`); self_ibd=True also fills
        the self entries (her two alleles IBD)."""
        al = self.alleles(state)
        if al is None:
            return None
        ids = [self._labeled_ids(v, al[v], state) for v in self.observed.tolist()]
        lab = self.labeled[self.observed].tolist()
        codes = tuple(int(_pair_code(ids[a], lab[a], ids[b], lab[b])) for a, b in self.pair_index)
        si = tuple(int(i[0] == i[1]) for i in ids) if self_ibd else None
        return PairObservation(codes, si)

    def observe(self, state, like):
        """The observation of a state of the same kind as `like` (a Partition or a
        PairObservation, with or without self entries)."""
        if isinstance(like, Partition):
            return self.partition(state)
        return self.pairs(state, self_ibd=like.self_ibd is not None)

    @property
    def target_exchangeable(self):
        """(t,) bool: targets that are founders of the subpedigree, whose two alleles are
        exchangeable (their sides have no meaning in the model)."""
        v = self.targets
        return (self.mother[v] < 0) & (self.father[v] < 0)

    def target_slot(self, t, u):
        """Slot code of side u of target t (position in `targets`) in joint partitions; one
        code for both alleles of an exchangeable target."""
        ex = bool(self.target_exchangeable[int(t)])
        return 2 * int(self.observed.size) + 2 * int(t) + (0 if ex else int(u))

    # -- enumeration ----------------------------------------------------------------------

    def _expectations(self, obs):
        """Per observed person the expected self code, and per pair the expected code, of an
        observation; plus the partition to check at the leaves (None for pair summaries)."""
        no = int(self.observed.size)
        lab = self.labeled[self.observed].tolist()
        if isinstance(obs, PairObservation):
            if len(obs.codes) != len(self.pair_index):
                raise ValueError('the pair observation has %d codes, expected %d'
                                 % (len(obs.codes), len(self.pair_index)))
            exp = {}
            for (a, b), c in zip(self.pair_index, obs.codes):
                exp[(a, b)] = int(c)
            si = None
            if obs.self_ibd is not None:
                if len(obs.self_ibd) != no:
                    raise ValueError('self_ibd must have %d entries' % no)
                si = [int(x) for x in obs.self_ibd]
            return exp, si, None
        if not isinstance(obs, Partition):
            raise TypeError('obs must be a Partition or a PairObservation')
        where = {}
        for ci, c in enumerate(obs.classes):
            for code in c:
                where.setdefault(code, []).append(ci)
        ids = []
        for j in range(no):
            if lab[j]:
                a, b = where.get(2 * j, []), where.get(2 * j + 1, [])
                if len(a) != 1 or len(b) != 1:
                    raise ValueError('the partition does not match the observed people')
                ids.append((a[0], b[0]))
            else:
                a = where.get(2 * j, [])
                if len(a) != 2 or (2 * j + 1) in where:
                    raise ValueError('the partition does not match the observed people')
                ids.append((a[0], a[1]))
        if sum(len(x) for x in where.values()) != sum(len(c) for c in obs.classes) or \
                any(code >= 2 * no for code in where):
            raise ValueError('the partition has slots of no observed person')
        exp = {(a, b): int(_pair_code(ids[a], lab[a], ids[b], lab[b])) for a, b in self.pair_index}
        si = [int(i[0] == i[1]) for i in ids]
        return exp, si, obs

    def _fixed(self, fixed):
        fm, fv = 0, 0
        for b, x in (fixed or {}).items():
            b = int(b)
            if not 0 <= b < self.B:
                raise ValueError('fixed bit %d out of range' % b)
            fm |= 1 << b
            if int(x):
                fv |= 1 << b
        return fm, fv

    def iter_compatible(self, obs, fixed=None, max_steps=None):
        """Generate the compatible set of `obs` (a Partition or a PairObservation) lazily, as
        state vectors, in depth-first order.  fixed: {bit: value} pins bits.  max_steps: stop
        after this many search steps (a step places one person's bits), a bound on the work
        that a cap on the number of states does not give (`compatible` reports which limit
        stopped it)."""
        return self._search(obs, fixed, max_steps, {})

    def _search(self, obs, fixed, max_steps, info):
        """The depth-first search of `iter_compatible`; sets info['stopped'] = 'steps' when it
        ends at `max_steps`, and counts the search steps in info['steps']."""
        exp, si, final = self._expectations(obs)
        budget = -1 if max_steps is None else int(max_steps)
        fm, fv = self._fixed(fixed)
        n = self.n
        lab = self.labeled
        obs_pos = self._obs_pos
        al = [None] * n
        ids = [None] * int(self.observed.size)
        ofree = [b for b in self._orient_bits if not (fm >> b) & 1]
        eo = self._enum_order
        # per observed node, the observed people processed before her (enumeration order)
        before, done = {}, []
        for v in eo:
            if obs_pos[v] >= 0:
                before[v] = list(done)
                done.append((int(obs_pos[v]), bool(lab[v])))

        # link groups by their later end (TM-2c): applied when she is placed
        later_of = {}
        for g in self._link_order:
            later_of.setdefault(self.links[g]['later'], []).append(g)
        links = self.links
        # per node: her free bits, her fixed bits' values, how her alleles are obtained, and
        # the bit of her label state (-2: unlabeled, -1: labeled founder, sigma = 1)
        free, fixv = [], []
        for v in range(n):
            fr, fx = [], 0
            for b in self._unit_bits[v]:
                if (fm >> b) & 1:
                    fx |= fv & (1 << b)
                else:
                    fr.append(1 << b)
            combos = []
            for c in range(1 << len(fr)):
                x = fx
                for k, mk in enumerate(fr):
                    if (c >> k) & 1:
                        x |= mk
                combos.append(x)
            for g in later_of.get(v, ()):
                gm = [1 << b for b in self.links[g]['bits']]
                combos = [x for x in combos if sum(1 for mk in gm if x & mk) <= 1]
            free.append(combos)
        src = self._src
        sbit = [(-2 if not lab[v] else self.label_bit.get(v, -1)) for v in range(n)]
        pos = [int(x) for x in obs_pos]
        exp_l = [[None] * len(ids) for _ in range(len(ids))]
        for (a, b), c in exp.items():
            exp_l[a][b] = c
        ocombos = []
        for c in range(1 << len(ofree)):
            x = 0
            for k, b in enumerate(ofree):
                if (c >> k) & 1:
                    x |= 1 << b
            ocombos.append(x)
        start = fv & sum(1 << b for b in self._orient_bits) if self._orient_bits else 0
        states = [start] * (n + 1)
        nxt = [0] * (n + 1)
        i = 0
        while i >= 0:
            if i == n:
                st = states[n]
                if final is None or self._canon(al, st, False) == final:
                    for x in ocombos:
                        yield st | x
                i -= 1
                continue
            v = eo[i]
            k = nxt[i]
            cv = free[v]
            if k >= len(cv):
                nxt[i] = 0
                i -= 1
                continue
            if budget == 0:
                info['stopped'] = 'steps'
                return
            budget -= 1
            info['steps'] = info.get('steps', 0) + 1
            nxt[i] = k + 1
            s = states[i] | cv[k]
            a = []
            for sr in src[v]:
                if sr[0] == _SRC_OWN:
                    a.append(sr[1])
                elif sr[0] == _SRC_PIN:
                    a.append(al[sr[1]][0])
                else:
                    a.append(al[sr[1]][(s >> sr[2]) & 1])
            if v in later_of:
                okl = True
                for g in later_of[v]:
                    G = links[g]
                    on = [q for q, b in enumerate(G['bits']) if (s >> b) & 1]
                    if not on:
                        continue
                    for lv, ls, la, ev_, es, ea in G['rewrites'][on[0]]:
                        sl = ls ^ (((s >> la) & 1) if la >= 0 else 0)
                        se = es ^ (((s >> ea) & 1) if ea >= 0 else 0)
                        new = al[ev_][se]
                        if a[sl] != src[v][sl][1] and a[sl] != new:
                            okl = False
                            break
                        a[sl] = new
                    if not okl:
                        break
                if not okl:
                    continue
            al[v] = a
            j = pos[v]
            if j >= 0:
                sb = sbit[v]
                if sb == -2 or sb == -1 or (s >> sb) & 1:
                    h = (a[0], a[1])
                else:
                    h = (a[1], a[0])
                if si is not None and int(h[0] == h[1]) != si[j]:
                    continue
                lv = sb != -2
                ok = True
                for jb, lb in before[v]:
                    if jb < j:
                        e = exp_l[jb][j]
                        if e >= 0 and _pair_code(ids[jb], lb, h, lv) != e:
                            ok = False
                            break
                    else:
                        e = exp_l[j][jb]
                        if e >= 0 and _pair_code(h, lv, ids[jb], lb) != e:
                            ok = False
                            break
                if not ok:
                    continue
                ids[j] = h
            states[i + 1] = s
            i += 1

    def compatible(self, obs, cap=None, fixed=None, max_steps=None):
        """The compatible set of `obs` (`CompatibleSet`), at most `cap` states (None: all),
        searched in at most `max_steps` steps (None: no limit; `iter_compatible`)."""
        out, info = [], {}
        for s in self._search(obs, fixed, max_steps, info):
            if cap is not None and len(out) >= int(cap):
                return CompatibleSet(out, False, 'cap')
            out.append(s)
        if info.get('stopped'):
            return CompatibleSet(out, False, info['stopped'])
        return CompatibleSet(out, True)

    def closure(self, seeds, obs, cap=None, fixed=None):
        """The states of the compatible set of `obs` reachable from `seeds` (states that must
        be compatible; incompatible ones are ignored) by single events inside the set, events
        on fixed bits excluded (`CompatibleSet`; complete False at the cap)."""
        fm, _ = self._fixed(fixed)
        masks = [e.mask for e in self.events if not (e.mask & fm)]
        seen, out, stack = set(), [], []
        for s in seeds:
            s = int(s)
            if s not in seen and self.observe(s, obs) == obs:
                seen.add(s)
                out.append(s)
                stack.append(s)
        while stack:
            s = stack.pop()
            for mk in masks:
                t = s ^ mk
                if t in seen:
                    continue
                if self.observe(t, obs) == obs:
                    if cap is not None and len(out) >= int(cap):
                        return CompatibleSet(out, False, 'cap')
                    seen.add(t)
                    out.append(t)
                    stack.append(t)
                else:
                    seen.add(t)            # not compatible: never revisit
        return CompatibleSet(out, True)

    def transitions(self, states, to_states=None):
        """Single-event moves between state sets: (src (k,), dst (k,), event (k,)) int64 index
        arrays with to_states[dst] == states[src] ^ events[event].mask; to_states defaults to
        states (the moves inside a set)."""
        st = [int(s) for s in states]
        tt = st if to_states is None else [int(s) for s in to_states]
        at = {s: i for i, s in enumerate(tt)}
        src, dst, ev = [], [], []
        for i, s in enumerate(st):
            for k, e in enumerate(self.events):
                j = at.get(s ^ e.mask)
                if j is not None:
                    src.append(i)
                    dst.append(j)
                    ev.append(k)
        return (np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64),
                np.array(ev, dtype=np.int64))


@dataclass(frozen=True)
class Event:
    """A move of the chain (module notes).

    mask    bits it flips (int)
    kind    KIND_MEIOSIS (a crossover) or KIND_LABEL (a label switch)
    person  the child of the meiosis, or the labeled person
    side    the meiosis's side in the child (0 maternal, 1 paternal), -1 for labels
    parent  the transmitting parent, -1 for labels
    sex0    the parent's sex in the graph (0 female, 1 male), -1 for labels
    orient  the orientation bit that swaps the parent's sex, -1 when none
    link    KIND_LINK: the link group (index into `CompiledPedigree.links`), else -1
    value   KIND_LINK: the pair (index into the group's `pairs`) whose path turns on or off
    dirbit  KIND_LINK: the bit whose value says the direction (0: the path turns on, 1: off)"""
    mask: int
    kind: int
    person: int
    side: int = -1
    parent: int = -1
    sex0: int = -1
    orient: int = -1
    link: int = -1
    value: int = -1
    dirbit: int = -1
