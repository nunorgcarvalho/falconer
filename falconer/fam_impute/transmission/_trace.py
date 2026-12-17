r"""Stage B per couple: windows, chromosomes, the fallback, and the transmission map (TM-2;
design `descent_design.md` 3.2, 4.3, 4.5.2, 6.1; decisions D-0079 and D-0086).

`trace_couple(fam, couple, segments, maps, labels)` traces a couple's window
(`couple_window`, degree cap `degree`, default 3) chromosome by chromosome with `run_chain`.
When a chromosome reaches a limit of the chain (live states after pruning, or search steps), the
couple falls back to the degree cap `fallback_degree` (default 2):
  * `fallback_scope='chromosome'` (the default, D-0086): only the chromosomes over the limit
    are redone at cap 2; chromosomes are independent, so this is exact on every chromosome
    for its cap;
  * `fallback_scope='couple'` (D-0079's wording): every chromosome of the couple is redone at
    cap 2.
Before falling back, a chromosome over a limit is run on the chain over copy configurations
(TM-2b, design 4.5.3, D-0106; `lumped=True`, the default here): the cap is kept, and the
chromosome falls back only when that chain reaches a limit too.  A chromosome still over the
limit at cap 2 (both chains), or whose observation no state matches, is
'failed' (no transmission map; the method then falls back to `snipar_lin`, TM-4).

Labels (D-0159): segments are read phased by default, every genotyped person labeled with the
J-3 census's switch rate (`SWITCH_PER_CM`); `labels='unphased'` reads them without haplotype
indices, and a `LabelModel` is used as given (`_maps.resolve_labels`).

People without IBD calls (`called`): the calls may cover fewer people than the pedigree (a
relative pedImpute links who is outside the called set).  Every pair with such a person is left
unconstrained (missing evidence, not code 0, "shares nothing"); she stays observed, so the
configurations name her alleles and the readout uses her genotypes, and under the phased
default she is unlabeled (no segments, so no haplotype indices to label her).  Counts per
chromosome are in the diagnostics ('uncalled', 'pairs_uncalled'); `fam_impute/methods/
transmission.md` has the reasoning.

Per chromosome (`trace_window`): labeled people who share no segment with the window there have
a free label; their label bit is fixed and their label posterior comes from their own evidence
(4.5.2 point 4).  A label known exactly (origin prior 0 or 1, no switches, no orientation bit)
is fixed too.  The couple's orientation bit is tracked only when something can tell the
orientations apart (sex-specific maps, or label evidence); otherwise the compile is
'exchangeable' (TM-1).

**The transmission map** (`CoupleTrace.tables`, schema of 6.1, as dicts of arrays ready for
Parquet): `sites` (chromosome, degree, site position cM, its interval's start and end cM,
configuration id, posterior weight; configurations below `min_weight` are left out and their
mass is in the diagnostics) and `configurations` (configuration id, class, target allele or
observed haplotype, person id, label).  A configuration is the joint IBD partition of the
window's genotyped people and the couple's alleles (design 2.3): one row per member of each
class; a target allele whose class has no genotyped member copies nobody's observed allele,
and two target alleles in one such class share an unobserved allele.  Labels: 0 and 1 are a
labeled person's haplotypes 1 and 2, -1 an allele of an unlabeled person, and 2 and 3 the
graph-maternal and graph-paternal allele of a person whose free label was dropped on that
chromosome (`ChromTrace.side_coded`; her `label_post` maps them to her haplotypes).  A target's two
alleles are numbered 0 and 1 in class order, not by side: which of her own parents each came
from is not part of the configuration (stage C does not need it, and it is often not
identifiable); the live states keep it if a later output needs it.
"""
from dataclasses import dataclass, field

import numpy as np

from ._compile import compile_pedigree
from ._window import couple_window
from ._states import StateSpace, LimitExceeded
from ._track import build_track, check_mask_rule, people_with_segments, unconstrained_mask
from ._chain import (ChainSpec, ChainOptions, run_chain, prepare_track, two_state_posterior,
                     ChainError)
from . import _kernel

__all__ = ['trace_couple', 'trace_window', 'trace_pedigree', 'CoupleTrace', 'ChromTrace',
           'pedigree_cycle_rank', 'window_complexity', 'transmission_preset',
           'STATIC_ROUTE_DEFAULTS']

# Default window-complexity thresholds for static routing (FALC-A2).
STATIC_ROUTE_DEFAULTS = dict(
    lump_b=18,
    lump_n_obs=10,
    lump_cycle_rank=2,
    cap2_b=56,
    cap2_n_obs=18,
    cap2_cycle_rank=3,
)


def pedigree_cycle_rank(mother, father):
    """Marriage-graph cyclomatic number (independent pedigree loops) of a subpedigree.
    Returns 0 for any tree pedigree (including multi-child full/half sibships) and >= 1 for
    inbreeding or marriage loops (e.g. double first cousins)."""
    mo = np.asarray(mother, dtype=np.int64)
    fa = np.asarray(father, dtype=np.int64)
    n = int(mo.size)
    if n == 0:
        return 0
    marriages = {}
    edges = []
    for v in range(n):
        m, f = int(mo[v]), int(fa[v])
        if m < 0 and f < 0:
            continue
        key = (m, f)
        mid = marriages.get(key)
        if mid is None:
            mid = n + len(marriages)
            marriages[key] = mid
            if m >= 0:
                edges.append((m, mid))
            if f >= 0:
                edges.append((f, mid))
        edges.append((v, mid))
    V = n + len(marriages)
    E = len(edges)
    if E == 0:
        return 0
    parent = list(range(V))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    comps = V
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            comps -= 1
    return max(0, E - V + comps)


def window_complexity(cp, fixed=None):
    """Window complexity summary `(n_obs, B, B_free, cycle_rank)` for static routing (FALC-A2)."""
    n_obs = int(cp.observed.size)
    B = int(cp.B)
    n_fix = 0 if fixed is None else len(fixed)
    return dict(
        n_obs=n_obs,
        B=B,
        B_free=max(0, B - n_fix),
        cycle_rank=pedigree_cycle_rank(cp.mother, cp.father),
    )


def _route_cfg(static_route):
    """Normalize `static_route` (False/None, True, or threshold dict) for FALC-A2."""
    if not static_route:
        return None
    cfg = dict(STATIC_ROUTE_DEFAULTS)
    if isinstance(static_route, dict):
        alias = {'b': 'lump_b', 'n_obs': 'lump_n_obs', 'cycle_rank': 'lump_cycle_rank'}
        for k, v in static_route.items():
            kk = alias.get(k, k)
            if kk not in cfg:
                raise ValueError('unknown static_route key %r' % (k,))
            cfg[kk] = int(v)
    return cfg


def _should_route_lumped(cx, rcfg):
    return (cx['B_free'] >= rcfg['lump_b'] or cx['n_obs'] >= rcfg['lump_n_obs']
            or cx['cycle_rank'] >= rcfg['lump_cycle_rank'])


def _should_route_cap2(cx, rcfg):
    return (cx['B'] >= rcfg['cap2_b'] or cx['n_obs'] >= rcfg['cap2_n_obs']
            or cx['cycle_rank'] >= rcfg['cap2_cycle_rank'])


def transmission_preset(mode='exact'):
    """Return a dict of Phase 2A approximation parameters for `mode` ('exact' or 'fast'/'phase2')."""
    nm = str(mode).strip().lower()
    if nm in ('exact', 'default'):
        return dict(
            max_genotyped_relatives=None,
            static_route=False,
            min_weight=1e-9,
            max_cum_mass=1.0,
            renormalize_weights=False,
            merge_tol_cm=0.0,
            uexp_tail=1e-18,
            beam_k=None,
            lump_samples=512,
            lump_enum=20000,
        )
    if nm in ('fast', 'phase2'):
        return dict(
            max_genotyped_relatives=12,
            static_route=True,
            min_weight=1e-3,
            max_cum_mass=0.999,
            renormalize_weights=True,
            merge_tol_cm=0.0,
            uexp_tail=1e-12,
            beam_k=512,
            lump_samples=128,
            lump_enum=2000,
        )
    raise ValueError("unknown transmission mode/preset %r (expected 'exact', 'fast', or 'phase2')"
                     % (mode,))


class _LazyKeys:
    """Descriptor for `ChromTrace.keys`: materializes string-tuple keys lazily from
    `_cfg_table` only when inspected, keeping the Stage B -> Stage C handoff integer-only."""

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        k = obj.__dict__.get('_keys')
        if k is None:
            tbl = obj.__dict__.get('_cfg_table')
            if tbl is not None:
                k = tbl.to_keys()
                obj.__dict__['_keys'] = k
        return k

    def __set__(self, obj, val):
        obj.__dict__['_keys'] = None if val is self else val
        if val is not self:
            obj.__dict__.pop('_cfg_table', None)


@dataclass
class ChromTrace:
    """Stage B on one chromosome of a couple.

    chrom, degree   the chromosome and the degree cap of the window traced
    status          'ok'; 'over_limit' (a limit of the chain was reached: `limit`; only when
                    no fallback is applied); or 'failed' (`reason`: an impossible observation
                    with on_contradiction='fail', or the fallback also over the limit)
    limit           the limit reached on this window: 'live', 'steps', 'start', or None (with
                    chain='lumped': the exact chain's limit, which the lumped chain avoided)
    first_reason    why the first cap failed when this is a fallback (None otherwise)
    log_z           log Z_H on this chromosome: the density of the observed segments given
                    the pedigree (start weight 1/2^B, survival between breakpoints, local
                    rates per Morgan at breakpoints; after restarts, over the pieces)
    log_z_const     {values of the constant bits: log Z_H given them}; const_names names
                    the constant bits (the person ids of each orientation group)
    discarded       mass pruned by the chain (sum over steps of the normalized mass dropped)
    pos, interval, interval_start, interval_end   (K,) the sites
    configs         per site: (configuration keys list index array, weights)
    keys            list of configuration keys (sorted tuple of classes; module notes)
    label_post      {person id: (K,) P(haplotype 1 maternal)}
    side_coded      ids of labeled people with a free label here (dropped from the chain):
                    configurations name their alleles by side (labels 2, 3)
    orientation     {(mother id, father id) members: P(the graph's roles are the sexes)}
    unconstrained   pairs of observed ids left unconstrained (design 3.4.1: kinship differs
                    between the full pedigree and the window, a member without IBD calls
                    (`called`), or given by the caller)
    uncalled        ids of the observed people without IBD calls (`called`): every pair with
                    one of them is unconstrained.  The diagnostics count them ('uncalled')
                    and their pairs ('pairs_uncalled')
    skipped         spans [(lo, hi)] (cM) dropped as matching no state (`run_chain`): no site
                    falls inside; stage C fills them with the single-locus readout (TM-4)
    diagnostics     the chain's, plus 'dropped_mass' (configurations below min_weight)
    chain           'exact', or 'lumped' (TM-2b: the exact chain reached a limit, `limit`
                    says which, and the chain over copy configurations ran instead; its log Z
                    is not for comparing pedigrees)"""
    chrom: str
    degree: int
    status: str
    reason: str = None
    limit: str = None
    first_reason: str = None
    log_z: float = float('nan')
    log_z_const: dict = None
    const_names: list = None
    discarded: float = float('nan')
    pos: np.ndarray = None
    interval: np.ndarray = None
    interval_start: np.ndarray = None
    interval_end: np.ndarray = None
    configs: list = None
    keys: list = _LazyKeys()
    label_post: dict = None
    orientation: dict = None
    side_coded: list = field(default_factory=list)
    unconstrained: list = field(default_factory=list)
    uncalled: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    seconds: float = 0.0
    chain: str = 'exact'


@dataclass
class CoupleTrace:
    """Stage B on a couple: per chromosome a `ChromTrace`; `targets` the ids of the latent
    couple members traced; `scope` the fallback scope used."""
    couple: int
    targets: list
    chroms: dict
    scope: str

    @property
    def n_fallback(self):
        return sum(1 for c in self.chroms.values() if c.first_reason is not None)

    @property
    def n_lumped(self):
        return sum(1 for c in self.chroms.values() if c.status == 'ok' and c.chain == 'lumped')

    @property
    def log_z(self):
        return float(sum(c.log_z for c in self.chroms.values() if c.status == 'ok'))

    def tables(self, family=None, candidate=0):
        """The transmission map as two tables (module notes)."""
        kid = {}
        S = {k: [] for k in ('family', 'candidate', 'chrom', 'degree', 'pos_cm', 'start_cm',
                             'end_cm', 'config', 'weight')}
        C = {k: [] for k in ('config', 'cls', 'member', 'person', 'label', 'allele')}
        for ch in self.chroms.values():
            if ch.status != 'ok':
                continue
            for k in range(ch.pos.size):
                ix, w = ch.configs[k]
                for i, wt in zip(ix.tolist(), w.tolist()):
                    key = ch.keys[i]
                    c = kid.get(key)
                    if c is None:
                        c = kid[key] = len(kid)
                        nal = {}
                        for q, cls in enumerate(sorted(key)):
                            for kind, pid, lab in cls:
                                al = -1
                                if kind == 'target':
                                    al = nal.get(pid, -1) + 1
                                    nal[pid] = al
                                C['config'].append(c)
                                C['cls'].append(q)
                                C['member'].append(kind)
                                C['person'].append(pid)
                                C['label'].append(lab)
                                C['allele'].append(al)
                    S['family'].append(-1 if family is None else family)
                    S['candidate'].append(candidate)
                    S['chrom'].append(ch.chrom)
                    S['degree'].append(ch.degree)
                    S['pos_cm'].append(float(ch.pos[k]))
                    S['start_cm'].append(float(ch.interval_start[k]))
                    S['end_cm'].append(float(ch.interval_end[k]))
                    S['config'].append(c)
                    S['weight'].append(float(wt))
        sites = {k: np.asarray(v) for k, v in S.items()}
        configs = {k: np.asarray(v) for k, v in C.items()}
        return sites, configs

    def gaps(self, family=None, candidate=0):
        """Spans with no configuration, as a table (family, candidate, chrom, degree, start_cm,
        end_cm, why): 'skipped' (dropped as matching no state), or the chromosome's status
        when it has no map ('failed', 'over_limit').  Stage C fills them from the
        single-locus readout (design 3.4.1; TM-4)."""
        G = {k: [] for k in ('family', 'candidate', 'chrom', 'degree', 'start_cm', 'end_cm',
                             'why')}

        def add(ch, a, b, why):
            G['family'].append(-1 if family is None else family)
            G['candidate'].append(candidate)
            G['chrom'].append(ch.chrom)
            G['degree'].append(ch.degree)
            G['start_cm'].append(float(a))
            G['end_cm'].append(float(b))
            G['why'].append(why)
        for ch in self.chroms.values():
            if ch.status != 'ok':
                add(ch, 0.0, float('nan'), ch.status)
                continue
            for a, b in ch.skipped:
                add(ch, a, b, 'skipped')
        return {k: np.asarray(v) for k, v in G.items()}


def _config_key(part, cp, ids, tids, side_coded=()):
    """A configuration key in person ids: sorted tuple of classes (a tuple, not a frozenset: two
    classes with the same members, as when both alleles of an unlabeled person are shared with
    nobody, stay as two entries), each a sorted tuple of members
    ('obs', person id, label) or ('target', person id, -1); label 2 + side for the people in
    `side_coded` (dropped free labels: her graph-maternal (2) or graph-paternal (3) allele;
    her label posterior says which haplotype that is).  A target's two alleles are not
    told apart by side (which of her parents each came from): stage C does not need it, and
    it is often not identifiable (module notes)."""
    no = int(cp.observed.size)
    lab = cp.labeled[cp.observed]
    out = []
    for cls in part.classes:
        mem = []
        for code in cls:
            if code < 2 * no:
                j = code // 2
                if not lab[j]:
                    mem.append(('obs', ids[j], -1))
                elif ids[j] in side_coded:               # label state fixed at 0: label l
                    mem.append(('obs', ids[j], 2 + (1 - int(code % 2))))   # holds side 1 - l
                else:
                    mem.append(('obs', ids[j], int(code % 2)))
            else:
                mem.append(('target', tids[(code - 2 * no) // 2], -1))
        out.append(tuple(sorted(mem)))
    return tuple(sorted(out))


def _called_set(called):
    """`called` as a frozenset of person ids (str), or None (everyone has calls).  A bare string
    is refused: it would read as a collection of one-character ids."""
    if called is None:
        return None
    if isinstance(called, (str, bytes)):
        raise TypeError('called must be a collection of person ids, not a string')
    return frozenset(str(x) for x in called)


def trace_window(win, ids, segments, maps, labels=None, *, chroms=None, unoriented=(),
                 orientation_prior=None, links=(), called=None, **kw):
    """Stage B on a window (`couple_window` output), per chromosome: {chrom: ChromTrace}
    (`trace_pedigree`, whose keywords it takes).

    win        dict(nodes, mother, father, genotyped, sex, targets) of `couple_window`
    ids        (N,) person id (str) of each graph node
    unoriented couples (graph nodes) whose orientation is not known
    orientation_prior  {(mother node, father node): P(the roles are the sexes)}
    labels     None or 'phased' (the default, D-0159: every genotyped person of the window
               with IBD calls labeled, switch rate `SWITCH_PER_CM`), 'unphased', or a
               `LabelModel` (`resolve_labels`); phased reading of segments without haplotype
               indices raises.  Under the phased default a genotyped person without calls
               (`called`) is unlabeled: her label is what segments' haplotype indices tell,
               and she has none.  A `LabelModel` is used as given (her origin evidence, if
               any, still labels her)
    links      `LinkInput`s in the window's local node indices (TM-2c; `outside_links`)
    called     ids of the people with IBD calls (`trace_pedigree`); None: everyone"""
    from ._maps import resolve_labels
    nodes = np.asarray(win['nodes'])
    gid = [str(ids[v]) for v in nodes.tolist()]
    gen = np.asarray(win['genotyped'], bool)
    has = _called_set(called)
    labels = resolve_labels(labels, [g for g, x in zip(gid, gen)
                                     if x and (has is None or g in has)], segments)
    lab = np.array([gen[i] and labels.is_labeled(gid[i]) for i in range(nodes.size)], bool)
    loc = {int(v): i for i, v in enumerate(nodes.tolist())}
    uo = [(loc[int(a)], loc[int(b)]) for a, b in unoriented if int(a) in loc and int(b) in loc]
    track_o = bool(uo) and (maps.sex_specific or bool(labels.origin_evidence) or
                            bool(orientation_prior) or
                            any(labels.prior(gid[i]) != 0.5 for i in np.flatnonzero(lab)))
    cp = compile_pedigree(win['mother'], win['father'], genotyped=gen, labeled=lab,
                          targets=win['targets'], sex=win['sex'], unoriented=uo,
                          orientation='track' if track_o else 'exchangeable', links=links)
    cpri = {}
    for (a, b), pr in (orientation_prior or {}).items():
        if int(a) in loc and int(b) in loc:
            la = int(np.flatnonzero(cp.nodes == loc[int(a)])[0]) if (cp.nodes == loc[int(a)]).any() else -1
            if la >= 0 and cp.orient_of[la] >= 0:
                cpri[int(cp.orient_of[la])] = 1.0 - float(pr)
    return trace_pedigree(cp, gid, segments, maps, labels, chroms=chroms,
                          constant_prior=cpri, called=called, **kw)


def trace_pedigree(cp, ids, segments, maps, labels=None, *, chroms=None, constant_prior=None,
                   opts=None, tol_cm=0.0, merge_tol_cm=None, kmax=2, edge_cm=1e-3,
                   unconstrained=None, masked_regions=None, mask_rule='piece',
                   mask_min_piece_cm=None, min_weight=1e-9, max_cum_mass=1.0,
                   renormalize_weights=False, configs=True, lazy=False, config_links=False,
                   lumped=False, static_route=False, called=None):
    """Stage B on a compiled pedigree, per chromosome: {chrom: ChromTrace}.  No couple is
    assumed: the observed people are the compiled pedigree's genotyped ones and the targets
    may be empty (then configurations are the observed partition alone).  A chromosome over a
    limit comes back with status 'over_limit' and its `limit`: the caller decides (pedigree
    scoring compares candidates at one common cap; `trace_couple` falls back).

    cp         `CompiledPedigree`
    ids        person id (str) of each input node of the compile (`cp.nodes` indexes it)
    segments   `SegmentIndex` (segments among the observed people; others are ignored)
    maps       `SexMaps`
    labels     None or 'phased' (the default, D-0159: the compile's labeled people, switch rate
               `SWITCH_PER_CM`), 'unphased', or a `LabelModel` (`resolve_labels`).  Who has a
               label bit is the compile's choice (`compile_pedigree(labeled=...)`); the label
               model gives their switch rates and evidence.  Phased reading of segments without
               haplotype indices raises
    chroms     chromosomes (default every chromosome of `maps`)
    constant_prior  {constant bit: P(bit = 1)} (orientation bits; default 1/2)
    opts       `ChainOptions` (limits, pruning, on_contradiction)
    tol_cm, kmax  merging of breakpoints (`build_track`)
    edge_cm       segment ends this close to a chromosome end are moved there (`build_track`)
    unconstrained pairs of person ids left unconstrained (`build_track`)
    called     ids of the people with IBD calls (a collection of person ids; None: everyone).
               An observed person outside it has no calls, which is missing evidence, not
               "shares nothing": every pair with her is left unconstrained (her segments, if
               any were given, are ignored), and she stays observed, so the configurations
               still name her alleles and the readout uses her genotypes where they are
               present.  Counts per chromosome: diagnostics 'uncalled', 'pairs_uncalled';
               ids in `ChromTrace.uncalled`.  Who is labeled is the compile's choice: compile
               her unlabeled (as `trace_window` does under the phased default); a label bit
               she keeps has no segment evidence, so it is dropped as free (side-coded)
    masked_regions  regions where the calls are unobserved (`build_track`, `RegionMask`; design
               `J3_soft_evidence_design.md` section 11): the same mask as the caller's
               pipeline.  A chromosome masked wholly is 'failed'.  The masked spans are in the
               diagnostics ('masked_regions'); the readout flags SNPs inside them
    mask_rule  the rule for calls that reach into a masked region (`build_track`, D-0164):
               'piece' (default: clip, drop pieces a region cut off shorter than the call
               threshold), 'midpoint' or 'clip'
    mask_min_piece_cm  the piece rule's minimum, the call threshold of the segments (cM).
               Default None: the soft model's `min_cm` (`opts.soft`, the caller's minimum
               length) when the chain runs with soft evidence; the strict chain has no
               threshold of its own, so with `masked_regions` under the piece rule it must be
               given (ValueError).  The rule and minimum used are in the diagnostics
               ('mask_rule', 'mask_min_piece_cm')
    min_weight configurations below it are left out of the map (mass in the diagnostics)
    lazy       links (TM-2c) only where the observation needs them, dormant values lumped
               with off (`StateSpace`); default False, the exact link model
    config_links  configurations with the link values applied (outside sharing merged into
               the classes); default False: the window's own partition, as without links
    lumped     where the exact chain reaches a limit, run the chain over copy configurations
               (TM-2b, `_lumped`; D-0106) before reporting 'over_limit'.  Default False here:
               this entry point serves pedigree scoring, which compares log Z and stays on the
               exact chain until the lumped chain's log Z is checked; `trace_couple`
               (imputation) turns it on.  'always': the lumped chain only (benches)"""
    import time
    from ._maps import resolve_labels
    opts = opts or ChainOptions()
    if merge_tol_cm is not None:
        if tol_cm and abs(float(tol_cm) - float(merge_tol_cm)) > 1e-15:
            raise ValueError('pass either tol_cm or merge_tol_cm, not conflicting values')
        tol_cm = float(merge_tol_cm)
    rcfg = _route_cfg(static_route)
    mcm = 1.0 if max_cum_mass is None else float(max_cum_mass)
    renorm = bool(renormalize_weights)
    gid = [str(x) for x in ids]
    ids_obs = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
    labels = resolve_labels(labels, [ids_obs[j] for j, v in enumerate(cp.observed.tolist())
                                     if cp.label_bit.get(v) is not None], segments)
    tids = [gid[int(cp.nodes[v])] for v in cp.targets.tolist()]
    cnames = {int(b): tuple(gid[int(cp.nodes[m])] for m in mem)
              for mem, b in cp.orientation_groups if b >= 0}
    # people without IBD calls: their pairs unconstrained (missing evidence, not code 0)
    sp0 = StateSpace(cp)
    has = _called_set(called)
    unc_obs = np.array([has is not None and x not in has for x in ids_obs], bool)
    by_calls = unc_obs[sp0.pair_a] | unc_obs[sp0.pair_b] if sp0.n_pairs else \
        np.zeros(0, bool)
    free = unconstrained_mask(sp0, ids_obs, unconstrained) | by_calls
    uncalled = [x for x, u in zip(ids_obs, unc_obs.tolist()) if u]
    if (masked_regions is not None and mask_rule == 'piece' and mask_min_piece_cm is None
            and opts.soft is not None):
        mask_min_piece_cm = float(opts.soft.min_cm)
    mask_min_piece_cm = check_mask_rule(mask_rule, mask_min_piece_cm, masked_regions is not None)
    base = dict(B=int(cp.B), uncalled=len(uncalled), pairs_uncalled=int(by_calls.sum()))
    if masked_regions is not None:
        base.update(mask_rule=mask_rule, mask_min_piece_cm=mask_min_piece_cm)
    out = {}
    part_memo = {}                  # configurations' label row -> Partition, for every chromosome
    key_memo = {}                   # (Partition, side-coded people) -> configuration key
    for ch in (maps.chroms if chroms is None else [str(c) for c in chroms]):
        t0 = time.time()
        L = maps.length(ch)
        shares = people_with_segments(sp0, ids_obs, segments, ch, masked_regions, L,
                                      mask_rule=mask_rule, mask_min_piece_cm=mask_min_piece_cm,
                                      unconstrained=free)
        fixed, own = {}, []
        for j, v in enumerate(cp.observed.tolist()):
            b = cp.label_bit.get(v)
            if b is None:
                continue
            pid = ids_obs[j]
            o = int(cp.label_orientation.get(b, -1))
            ev = labels.evidence(pid, ch)
            p0 = labels.prior(pid)
            if o < 0 and p0 in (0.0, 1.0) and not ev and not labels.has_switches(pid, ch):
                fixed[b] = int(p0)                       # known exactly
            elif not shares[j] and (o < 0 or (not ev and p0 == 0.5)):
                fixed[b] = 0                             # free: dropped, side-coded
                own.append((pid, b))
        sp = StateSpace(cp, fixed, lazy=lazy)
        sp._part_memo = part_memo                        # keyed by the slot codes (cp only)
        spec = ChainSpec.build(sp, maps, ch, labels, ids_obs, const_prior=constant_prior)
        exact_limit, exact_reason, exact_seconds = None, None, 0.0
        cx = window_complexity(cp, fixed) if rcfg is not None else None
        route_lump = (rcfg is not None and lumped and lumped != 'always'
                      and not (lazy and cp.links) and _should_route_lumped(cx, rcfg))
        try:
            tr = build_track(sp, ids_obs, segments, ch, L, tol_cm=tol_cm, kmax=kmax,
                             edge_cm=edge_cm, unconstrained=free,
                             masked_regions=masked_regions, mask_rule=mask_rule,
                             mask_min_piece_cm=mask_min_piece_cm)
            prep = prepare_track(spec, tr, opts)
            try:
                if lumped == 'always':
                    res = run_chain(spec, tr, opts, chain='lumped', prepared=prep)
                    exact_limit = 'not run'
                elif route_lump:
                    res = run_chain(spec, tr, opts, chain='lumped', prepared=prep)
                    exact_limit = 'static_route'
                else:
                    res = run_chain(spec, tr, opts, prepared=prep)
            except LimitExceeded as e:
                if exact_limit is not None:
                    raise
                if not lumped or (lazy and cp.links):
                    raise
                exact_limit, exact_reason = e.what, str(e)
                exact_seconds = time.time() - t0
                res = run_chain(spec, tr, opts, chain='lumped', prepared=prep)
        except LimitExceeded as e:
            both = exact_limit not in (None, 'not run', 'static_route')
            reason = 'exact: %s; lumped: %s' % (exact_reason, e) if both else str(e)
            diag_ov = dict(base, lumped_limit=None if exact_limit is None else e.what)
            if exact_limit == 'static_route':
                diag_ov['static_routed'] = 'lumped'
                diag_ov['complexity'] = cx
            out[ch] = ChromTrace(chrom=ch, degree=-1, status='over_limit',
                                 limit=exact_limit if both else e.what,
                                 reason=reason, seconds=time.time() - t0, uncalled=uncalled,
                                 diagnostics=diag_ov)
            continue
        except (ChainError, ValueError) as e:
            if isinstance(e, ValueError) and 'is masked' not in str(e):
                raise
            out[ch] = ChromTrace(chrom=ch, degree=-1, status='failed', reason=str(e),
                                 seconds=time.time() - t0, uncalled=uncalled,
                                 diagnostics=dict(base))
            continue
        ct = ChromTrace(chrom=ch, degree=-1, status='ok', log_z=res.log_z, pos=res.pos,
                        interval=res.interval, interval_start=res.track.start[res.interval],
                        interval_end=res.track.end[res.interval], diagnostics=dict(res.diagnostics),
                        discarded=float(res.diagnostics['discarded']),
                        chain='exact' if exact_limit is None else 'lumped',
                        limit=None if exact_limit in (None, 'not run', 'static_route') else exact_limit)
        if exact_limit == 'static_route':
            ct.diagnostics['static_routed'] = 'lumped'
            ct.diagnostics['complexity'] = cx
        elif exact_limit not in (None, 'not run'):
            ct.diagnostics['exact_reason'] = exact_reason
            ct.diagnostics['exact_seconds'] = exact_seconds
        ct.const_names = [cnames.get(b, ()) for b in res.const_bits]
        ct.skipped = list(res.diagnostics.get('skipped', []))
        ct.uncalled = uncalled
        ct.diagnostics.update(base)
        ct.unconstrained = [(ids_obs[int(sp.pair_a[p])], ids_obs[int(sp.pair_b[p])])
                            for p in np.flatnonzero(free).tolist()]
        ct.diagnostics['skipped_pairs'] = [
            (a, b, [(ids_obs[int(sp.pair_a[p])], ids_obs[int(sp.pair_b[p])]) for p in c])
            for a, b, c in res.diagnostics.get('skipped_pairs', [])]
        ct.diagnostics['pairs'] = int(sp.n_pairs)
        ct.diagnostics['pairs_unconstrained'] = int(free.sum())
        # label posteriors
        lp = {}
        bm = getattr(res, 'bit_mean', None)
        lab = []                                         # (j, label bit, orientation bit)
        for j, v in enumerate(cp.observed.tolist()):
            b = cp.label_bit.get(v)
            if b is not None and b not in fixed:
                lab.append((j, b, int(cp.label_orientation.get(b, -1))))
        h_k = sp._kernel(lazy_ok=True) if not sp.has_links else None
        c_words = getattr(res, '_c_words', None)
        c_post = getattr(res, '_c_post', None)
        c_off = getattr(res, '_c_off', None)
        if lab and bm is None:
            # all labels at once per site: P(bit b, xor its orientation bit, is 1)
            bb = np.array([b for _, b, _ in lab], np.int64)
            ob = np.array([o for _, _, o in lab], np.int64)
            if h_k is not None and c_words is not None:
                arrs = _kernel.label_post(c_words, c_post, c_off, h_k.W, bb, ob)
            else:
                arrs = np.empty((len(lab), res.pos.size))
                for k in range(res.pos.size):
                    P = res.live[k]
                    bits = np.unpackbits(P, axis=1, bitorder='little')
                    t = bits[:, bb]
                    if (ob >= 0).any():
                        t = t ^ np.where(ob >= 0, bits[:, np.maximum(ob, 0)], 0).astype(t.dtype)
                    arrs[:, k] = np.asarray(res.post[k], float) @ t
            for q, (j, _, _) in enumerate(lab):
                lp[ids_obs[j]] = arrs[q]
            lab = []
        for j, b, o in lab:
            arr = np.empty(res.pos.size)
            for k in range(res.pos.size):
                P = res.live[k]
                if bm is not None:                       # lumped: the share within a class
                    t = bm[k][:, b]
                    if o >= 0:
                        t = np.where(sp.bit(P, o) == 1, 1.0 - t, t)
                    arr[k] = float((res.post[k] * t).sum())
                    continue
                t = sp.bit(P, b)
                if o >= 0:
                    t = t ^ sp.bit(P, o)
                arr[k] = float(res.post[k][t == 1].sum())
            lp[ids_obs[j]] = arr
        ll_own = 0.0
        for pid, b in own:
            arr, ll = two_state_posterior(res.pos, labels.switch_map(pid, ch, L),
                                          labels.prior(pid), labels.evidence(pid, ch))
            lp[pid] = arr
            ll_own += ll
        for j, v in enumerate(cp.observed.tolist()):
            b = cp.label_bit.get(v)
            if b is not None and b in fixed and ids_obs[j] not in lp:
                lp[ids_obs[j]] = np.full(res.pos.size, float(fixed[b]))
        ct.label_post = lp
        ct.log_z = res.log_z + ll_own
        ct.log_z_const = {k: v + ll_own for k, v in res.log_z_const.items()}
        ct.orientation = {cnames[b]: 1.0 - v for b, v in res.orientation.items()}
        side_coded = {pid for pid, _ in own}
        ct.side_coded = sorted(side_coded)
        if configs:
            if h_k is not None and not config_links:
                from ._readout import ConfigTable
                if c_words is None:
                    K_ = res.pos.size
                    lens_ = np.array([P.shape[0] for P in res.live], np.int64)
                    c_off = np.zeros(K_ + 1, np.int64)
                    if K_:
                        c_off[1:] = np.cumsum(lens_)
                    tot_ = int(c_off[-1])
                    if tot_:
                        c_words = _kernel.to_words(np.concatenate(res.live, axis=0), h_k.W)
                        c_post = np.ascontiguousarray(
                            np.concatenate([np.asarray(w, np.float64) for w in res.post]),
                            dtype=np.float64,
                        )
                    else:
                        c_words = np.zeros((0, h_k.W), np.uint64)
                        c_post = np.zeros(0, np.float64)
                lab_obs = cp.labeled[cp.observed]
                obs_kind = np.array(
                    [0 if not lab_obs[j] else (2 if ids_obs[j] in side_coded else 1)
                     for j in range(len(ids_obs))],
                    dtype=np.int8,
                )
                cfg_ncls, cfg_slots, sptr, scid, sw, dropped = _kernel.extract_configs(
                    h_k, c_words, c_post, c_off, obs_kind, min_weight,
                    max_cum_mass=mcm, renormalize=renorm,
                )
                ct._cfg_table = ConfigTable.from_c_slots(ids_obs, tids, obs_kind,
                                                         cfg_ncls, cfg_slots)
                ct._site_ptr, ct._site_cid, ct._site_w = sptr, scid, sw
                ct.configs = [(scid[sptr[k]:sptr[k + 1]], sw[sptr[k]:sptr[k + 1]])
                              for k in range(res.pos.size)]
                ct.diagnostics['dropped_mass'] = dropped
            else:
                keys, kidx = [], {}
                kmemo = key_memo.setdefault(frozenset(side_coded), {})   # Partition -> key
                per = []
                dropped = 0.0
                prev = None                                  # (live set, parts, index)
                use_cum = 0.0 < mcm < 1.0
                for k in range(res.pos.size):
                    P = res.live[k]
                    if prev is not None and (P is prev[0] or (P.shape == prev[0].shape
                                                              and np.array_equal(P, prev[0]))):
                        parts, pix = prev[1], prev[2]  # the same live set as the site before
                    else:
                        parts, pix = sp.configurations(P, links=config_links)
                        prev = (P, parts, pix)
                    w = np.bincount(pix, weights=np.asarray(res.post[k], float),
                                    minlength=len(parts))
                    # Merge equal keys (exchangeable relabelings) before weight filtering so
                    # the Python path matches `tm_extract_configs` identically.
                    key_w = {}
                    for p in range(len(parts)):
                        wp = float(w[p])
                        key = kmemo.get(parts[p])
                        if key is None:
                            key = kmemo[parts[p]] = _config_key(parts[p], cp, ids_obs, tids,
                                                                side_coded)
                        key_w[key] = key_w.get(key, 0.0) + wp
                    if not key_w:
                        per.append((np.zeros(0, np.int64), np.zeros(0, np.float64)))
                        continue
                    items = list(key_w.items())
                    if not use_cum and not renorm:
                        kept_items = [(ky, wk) for ky, wk in items if wk >= min_weight]
                        dr_k = sum(wk for _, wk in items if wk < min_weight)
                        if not kept_items:
                            best_item = max(items, key=lambda kv: kv[1])
                            kept_items = [best_item]
                            dr_k = max(0.0, dr_k - best_item[1])
                    else:
                        tot_w = sum(wk for _, wk in items)
                        max_w = max(wk for _, wk in items)
                        thr = float(min_weight) * tot_w
                        eff_min = thr if max_w >= thr else 0.5 * max_w
                        cand_items = [(ky, wk) for ky, wk in items if wk >= eff_min]
                        if use_cum and len(cand_items) > 1:
                            cand_items.sort(key=lambda kv: (-kv[1], kv[0]))
                            target = mcm * tot_w
                            cum = cand_items[0][1]
                            cut_w = cand_items[0][1]
                            n_sel = 1
                            for idx_i in range(1, len(cand_items)):
                                wi = cand_items[idx_i][1]
                                if cum < target:
                                    cum += wi
                                    cut_w = wi
                                    n_sel = idx_i + 1
                                elif cut_w - wi <= 1e-11 * cut_w + 1e-13:
                                    cum += wi
                                    n_sel = idx_i + 1
                                else:
                                    break
                            cand_items = cand_items[:n_sel]
                        kept_sum = sum(wk for _, wk in cand_items)
                        dr_k = max(0.0, tot_w - kept_sum)
                        if renorm and kept_sum > 0.0:
                            inv_s = 1.0 / kept_sum
                            kept_items = [(ky, wk * inv_s) for ky, wk in cand_items]
                        else:
                            kept_items = cand_items
                    dropped = max(dropped, float(dr_k))
                    pairs = []
                    for key, wk in kept_items:
                        q = kidx.get(key)
                        if q is None:
                            q = kidx[key] = len(keys)
                            keys.append(key)
                        pairs.append((q, wk))
                    pairs.sort(key=lambda x: x[0])
                    ix = np.array([q for q, _ in pairs], np.int64)
                    ww = np.array([wk for _, wk in pairs], np.float64)
                    per.append((ix, ww))
                ct.configs, ct.keys = per, keys
                ct.diagnostics['dropped_mass'] = dropped
        ct.diagnostics['B'] = int(cp.B)
        ct.diagnostics['fixed'] = len(fixed)
        ct.diagnostics['links'] = len(cp.links)
        ct.diagnostics['link_bits'] = int(sum(len(G['bits']) for G in cp.links))
        if cp.links:
            # mass on states with some link on, over the sites
            on = []
            for k in range(res.pos.size):
                P = res.live[k]
                m = np.zeros(P.shape[0], bool)
                for G in cp.links:
                    for b in G['bits']:
                        m |= sp.bit(P, b).astype(bool)
                on.append(float(res.post[k][m].sum()))
            ct.diagnostics['link_on_mean'] = float(np.mean(on)) if on else 0.0
        ct.seconds = time.time() - t0
        out[ch] = ct
    return out


def outside_pairs(fam, win, ids, tol=1e-9):
    """Pairs of the window's genotyped members (as id pairs) whose kinship in the full
    pedigree `fam` differs from their kinship in the window: their sharing may come through
    people outside the window, so the chain leaves them unconstrained (design 3.4.1)."""
    from .._kinship import kinship_matrix
    nodes = np.asarray(win['nodes'])
    g = np.flatnonzero(np.asarray(win['genotyped'], bool))
    if g.size < 2:
        return []
    full = fam.kinship_matrix(nodes[g])
    loc = kinship_matrix(np.asarray(win['mother']), np.asarray(win['father']), g)
    a, b = np.nonzero(np.triu(np.abs(full - loc) > tol, 1))
    return [(str(ids[int(nodes[g[i]])]), str(ids[int(nodes[g[j]])]))
            for i, j in zip(a.tolist(), b.tolist())]


def _with_targets(win, extra):
    """The window `win` with the latent members among graph nodes `extra` added to its targets
    (`trace_couple`'s extra_targets); `win` itself when there are none (or no window)."""
    if win is None or extra is None:
        return win
    nodes = np.asarray(win['nodes'])
    gen = np.asarray(win['genotyped'], bool)
    loc = {int(v): i for i, v in enumerate(nodes.tolist())}
    add = [loc[int(v)] for v in np.asarray(extra, np.int64).tolist()
           if int(v) in loc and not gen[loc[int(v)]]]
    tg = np.unique(np.r_[np.asarray(win['targets'], np.int64), np.asarray(add, np.int64)])
    return dict(win, targets=tg.astype(np.int64))


def trace_couple(fam, couple, segments, maps, labels=None, *, ids=None, degree=3,
                 fallback_degree=2, fallback_scope='chromosome', chroms=None,
                 mask_outside=True, unconstrained=None, links=None, lumped=True, called=None,
                 extra_targets=None, windows=None, max_genotyped_relatives=None,
                 static_route=False, mode=None, preset=None, **kw):
    """Stage B on a couple (module notes): a `CoupleTrace`, or None when the couple has no
    window (no genotyped child, or no latent member).

    fam       FamilyGraph;  couple: index into `fam.couples()`
    segments  `SegmentIndex` of the genotyped people (ids as `ids`)
    maps      `SexMaps`
    labels    None or 'phased' (the default, D-0159: every genotyped person labeled, switch rate
              `SWITCH_PER_CM` = 0.033 per cM, the J-3 caller census's rate), 'unphased' (segments
              read without haplotype indices), or a `LabelModel`; phased reading of segments
              without haplotype indices raises a ValueError naming labels='unphased'
    ids       (N,) person id of each graph node (default: `fam.labels`, else the node index)
    windows   optional degree-to-base-window mapping for this couple, shared with the readout
    fallback_scope  'chromosome' (default, D-0086) or 'couple'
    fallback_degree None: no fallback; chromosomes over a limit come back 'over_limit'
    mask_outside    leave unconstrained the genotyped pairs whose kinship in `fam` differs from
                    the window's (`outside_pairs`, design 3.4.1), recomputed per window
    unconstrained   more pairs of person ids to leave unconstrained (e.g. pairs pedImpute
                    reports as related at the degree level only)
    links           None (TM-2's mask only) or a dict for `outside_links` (threshold,
                    max_links, depth; TM-2c, design 3.4.2): pairs above the threshold whose
                    outside relationship is linked are constrained again; with mask_outside.
                    Each window's builder counts are in the chromosomes' diagnostics
                    ('link_build').  Pass lazy=True for lazy links
    lumped          on a chromosome where the exact chain reaches a limit, run the chain over
                    copy configurations (TM-2b, D-0106) before falling back; default True (for
                    imputation).  Lumped chromosomes have `chain='lumped'`
    called          ids of the genotyped people with IBD calls (None: everyone).  A genotyped
                    window member outside it (a relative pedImpute linked who is outside the
                    called set) has every pair left unconstrained, is unlabeled under the
                    phased default, and is read out from her genotypes alone
                    (`trace_pedigree`, `trace_window`).  The outside mask and the links are
                    built over the called members only: a link for a pair that is
                    unconstrained anyway would only add bits
    extra_targets   graph nodes of other latent people whose alleles are wanted too (a
                    grandparent, a latent aunt; the `transmission` method's `nodes`): those in
                    a window, and latent there, become targets of its compile (their alleles
                    are named in the configurations; the chain itself does not change)
    other keywords: `trace_window` / `trace_pedigree` (unoriented, orientation_prior, opts,
    tol_cm, kmax, edge_cm, masked_regions, mask_rule, mask_min_piece_cm, min_weight,
    configs).  With `masked_regions` the piece rule (the default, D-0164) needs the call
    threshold: `mask_min_piece_cm`, or a soft model in `opts`"""
    if fallback_scope not in ('chromosome', 'couple'):
        raise ValueError("fallback_scope must be 'chromosome' or 'couple'")
    if mode is not None and preset is not None and str(mode).strip().lower() != str(preset).strip().lower():
        raise ValueError('pass either mode or preset, not conflicting values (%r vs %r)'
                         % (mode, preset))
    p_name = mode if mode is not None else preset
    if p_name is not None:
        ps = transmission_preset(p_name)
        if max_genotyped_relatives is None:
            max_genotyped_relatives = ps['max_genotyped_relatives']
        if static_route is False:
            static_route = ps['static_route']
        kw.setdefault('min_weight', ps['min_weight'])
        kw.setdefault('max_cum_mass', ps['max_cum_mass'])
        kw.setdefault('renormalize_weights', ps['renormalize_weights'])
        opts_in = kw.get('opts')
        if opts_in is None:
            kw['opts'] = ChainOptions(
                uexp_tail=ps['uexp_tail'], beam_k=ps['beam_k'],
                lump_samples=ps['lump_samples'], lump_enum=ps['lump_enum'],
            )
        else:
            from dataclasses import replace
            exact_co = ChainOptions()
            is_fast = str(p_name).strip().lower() in ('fast', 'phase2')
            upd = {}
            for k in ('uexp_tail', 'beam_k', 'lump_samples', 'lump_enum'):
                if is_fast and getattr(opts_in, k) == getattr(exact_co, k):
                    upd[k] = ps[k]
            if upd:
                kw['opts'] = replace(opts_in, **upd)
        if 'tol_cm' not in kw and 'merge_tol_cm' not in kw:
            soft_on = kw['opts'].soft is not None
            kw['tol_cm'] = 0.0 if soft_on else ps['merge_tol_cm']
    rcfg = _route_cfg(static_route)
    if ids is None:
        lb = getattr(fam, 'labels', None)
        ids = np.asarray(lb).astype(str) if lb is not None else np.arange(fam.n_nodes).astype(str)
    chs = maps.chroms if chroms is None else [str(c) for c in chroms]

    def window(d):
        if windows is not None and d in windows:
            base = windows[d]
        else:
            base = couple_window(fam, couple, d, max_genotyped_relatives=max_genotyped_relatives)
        return _with_targets(base, extra_targets)

    w = window(degree)
    if w is None:
        return None
    tids = [str(ids[int(w['nodes'][t])]) for t in np.asarray(w['targets']).tolist()]
    extra = [tuple(map(str, x)) for x in (unconstrained or [])]
    has = _called_set(called)

    def mask(win):
        """(unconstrained pairs, links, builder info) of a window (over its called members)."""
        if has is not None:
            gen = np.asarray(win['genotyped'], bool)
            ok = np.array([str(ids[int(v)]) in has for v in np.asarray(win['nodes']).tolist()],
                          bool)
            win = dict(win, genotyped=gen & ok)
        if not mask_outside:
            return extra, [], None
        if links is None:
            return outside_pairs(fam, win, ids) + extra, [], None
        from ._links import outside_links
        L, unc, info = outside_links(fam, win, ids, **links)
        return unc + extra, L, info

    def run(win, chs_):
        unc, L, info = mask(win)
        out_ = trace_window(win, ids, segments, maps, labels, chroms=chs_, unconstrained=unc,
                            links=L, lumped=lumped, static_route=static_route, called=has, **kw)
        if info is not None:
            for r in out_.values():
                r.diagnostics['link_build'] = dict(info)
        return out_

    # Static cap-2 routing (FALC-A2): skip degree-3 completely on extreme windows
    if rcfg is not None and fallback_degree is not None and int(degree) > int(fallback_degree):
        gen_w = np.asarray(w['genotyped'], bool)
        n_obs_w = int(gen_w.sum())
        cyc_w = pedigree_cycle_rank(w['mother'], w['father'])
        b_upper = int((np.asarray(w['mother']) >= 0).sum() + (np.asarray(w['father']) >= 0).sum()) + n_obs_w
        route_fb = (n_obs_w >= rcfg['cap2_n_obs'] or cyc_w >= rcfg['cap2_cycle_rank'])
        b_exact = -1
        if not route_fb and b_upper >= rcfg['cap2_b']:
            from ._maps import resolve_labels
            gid_w = [str(ids[int(v)]) for v in np.asarray(w['nodes']).tolist()]
            labs_w = resolve_labels(labels, [g for g, x in zip(gid_w, gen_w)
                                             if x and (has is None or g in has)], segments)
            lab_arr = np.array([gen_w[i] and labs_w.is_labeled(gid_w[i])
                                for i in range(gen_w.size)], bool)
            cp_chk = compile_pedigree(w['mother'], w['father'], genotyped=gen_w,
                                      labeled=lab_arr, targets=w['targets'], sex=w['sex'],
                                      orientation='exchangeable')
            b_exact = int(cp_chk.B)
            route_fb = b_exact >= rcfg['cap2_b']
        if route_fb:
            w2 = window(fallback_degree)
            second = run(w2, chs) if w2 else {}
            out = {}
            for c in chs:
                r = second.get(c)
                if r is None:
                    r = ChromTrace(chrom=c, degree=int(fallback_degree), status='failed',
                                   reason='no window')
                r.degree = int(fallback_degree)
                r.first_reason = 'static_route'
                r.diagnostics['static_routed'] = 'fallback_degree'
                r.diagnostics['route_complexity'] = dict(n_obs=n_obs_w, B=b_exact,
                                                         cycle_rank=cyc_w)
                if r.status == 'over_limit':
                    r.status = 'failed'
                    r.reason = 'over the limit at the fallback cap too: ' + str(r.reason)
                out[c] = r
            return CoupleTrace(int(couple), tids, {c: out[c] for c in chs}, fallback_scope)

    first = run(w, chs)
    over = [c for c in chs if first[c].status == 'over_limit']
    out = {}
    for c in chs:
        first[c].degree = int(degree)
        out[c] = first[c]
    redo = over if fallback_scope == 'chromosome' else (chs if over else [])
    if redo and fallback_degree is not None:
        w2 = window(fallback_degree)
        second = run(w2, redo) if w2 else {}
        for c in redo:
            why = first[c].limit if first[c].status == 'over_limit' else 'scope'
            r = second.get(c)
            if r is None:
                r = ChromTrace(chrom=c, degree=int(fallback_degree), status='failed',
                               reason='no window')
            r.degree = int(fallback_degree)
            r.first_reason = why
            if r.status == 'over_limit':
                r.status = 'failed'
                r.reason = 'over the limit at the fallback cap too: ' + str(r.reason)
            out[c] = r
    return CoupleTrace(int(couple), tids, {c: out[c] for c in chs}, fallback_scope)
