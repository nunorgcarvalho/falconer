r"""RDR-IBD from stage B: the carrier map and the within-window kinship (design
`notes/fam_impute/rdr_ibd_design.md` sections 2.1 to 2.4 and 3; D-0181, D-0190).

**What it reads.**  A `ChromTrace` (stage B on one chromosome of a window, exact or lumped
chain) gives at its sites the posterior weights of the window's copy configurations: the
partition of the genotyped people's alleles and the targets' alleles into classes of copies of
one founder allele (`ChromTrace.keys`).  Nothing else is needed, except the caller's IBD
segments when some people are unlabeled (below).

**Mate pairs and roles.**  A mate pair is (mother, father, probands): its probands are the
genotyped offspring of the pair in the window.  Each parent is a member of the configurations
(a target, or a genotyped person) or `None`, a latent founder summed out of the window (her
alleles reach no other member, so the proband's allele from her is shared with no one through
the window and her other allele is in no class).  Per proband $j$ the pair has four **roles**,
the four parental alleles relative to $j$ (design section 1: $T_j$ and $U_j$), named as
`Readout.alleles`: 'mother_transmitted', 'mother_untransmitted', 'father_transmitted',
'father_untransmitted'.  Which of $j$'s alleles came from which parent is read from the
configuration as the readout does (`_readout._transmission`): the class shared with the
mother is the maternal one; if both orders fit (only with a loop) they are averaged with equal
weight, independently between probands.  So a role is a class of each configuration, and
siblings' roles name the same physical alleles in different ways (the mother's allele
transmitted to one and not to the other is one role of each).  A pair whose two parents are
targets of one window together with another pair's parents gives the kinship between those
parents too (design 2.4: `trace_couple(extra_targets=pair_targets(...))`, then
`couple_pairs`).

**The carrier map** (`CarrierMap`, design 2.2).  In each class one genotyped haplotype with IBD
calls is the **designated carrier**, by a fixed rule: haplotypes whose caller index is known
first, then by person (`order`, default: the pairs' probands, then their genotyped parents,
then the other members by id).  People without calls (`ChromTrace.uncalled`) are never
carriers: they have no segments with anyone.  For each role $r$ and carrier haplotype
$(a,h)$, $q_{r\to(a,h)}(x)$ is the posterior that $(a,h)$ is the designated carrier of $r$'s
class; `uncovered` is the posterior that the class has no carrier.  Per site
$\sum_{(a,h)}q_{r\to(a,h)}+\text{uncovered}_r=1$.  An outside haplotype $h'$ is then IBD with
role $r$ at $x$ with posterior mean $\sum_{(a,h)}q_{r\to(a,h)}(x)S_{(a,h),h'}(x)$ on the covered
part (design 2.2).  The proband's own transmitted alleles are roles too, so the same carrier
rule serves her own kinship ("the same rule for genotyped people", design 2.2).

**Haplotype indices** (design 2.2, Phase).  Carriers are named by the caller's haplotype index
(0 and 1: the segments' hap1/hap2 values), which the downstream pass looks up.
  * Labeled people: the configuration's label is the caller's index (stage B tracks switches).
  * Side-coded people (a free label dropped on the chromosome; labels 2, 3 are her
    graph-maternal and graph-paternal allele): index 0 holds the maternal allele with her label
    posterior `ChromTrace.label_post`; the carrier's mass is split between her two indices by
    it.
  * Unlabeled people: the index is read off the window's own segments (`segments`, with
    haplotype indices) in the interval: a segment between $(a,h)$ and $(b,h')$ says the two
    are in one class; these constraints are propagated from labeled people and between
    unlabeled ones (arc consistency over each person's two possible assignments).  Where the
    index stays open (for example both alleles of a sibling IBD0 with the proband, or no
    segments given) the mass is split 1/2 and 1/2 between her indices.  Sums over both
    parents, and over the two alleles of one parent, do not depend on the split; the split
    only spreads a parent's maternal and paternal halves.
The mass split this way is reported per role and site (`unresolved`); unlabeled or side-coded
people are designated only when no member with a known index is in the class.

**Within-window kinship** (`WindowKinship`, design 2.1).  Units are the members of the window
(genotyped people and targets; two alleles each) and the roles (one allele each).  At a site
the posterior mean number of IBD allele pairs between units $u$ and $v$ is
$\sum_c w_c\sum_{a\in u,b\in v}[\text{class}_c(a)=\text{class}_c(b)]$: an allele with itself
counts 1, so a member with herself has $2+2F$ and a role with itself 1.  `ibd` is its integral
over the chain's intervals (cM), `length` the intervals' total length; the kinship of members
$a$, $b$ is `ibd[a, b] / (4 length)`, and the class sums of design section 1 ($D_{T_iU_j}$ and
so on) are sums of role entries (`WindowKinship.classes`).  Exact under the chain's model up to
the linear interpolation between sites; the masked regions and dropped spans, which no interval
covers, are left out of the integrals and of `length`.

**Interpolation.**  Values between the sites of an interval are linear in the position, the
readout's `chrom_weights` without the soft-evidence mixing at breakpoints (`site_lookup`).  That
mixing moves equal mass across a breakpoint in both directions, so the integrals are unchanged
to first order.  Positions outside every interval (dropped spans, masked regions, past the
chromosome's ends) have no map: zero carriers and zero uncovered (`CarrierMap.at`'s `inside`).
"""
import itertools
from dataclasses import dataclass, field

import numpy as np

from ._readout import parse_config, site_lookup

__all__ = ['ROLES', 'MatePair', 'CarrierMap', 'WindowKinship', 'CarrierIndex', 'read_ibd',
           'read_carriers', 'window_kinship', 'couple_pairs', 'pair_targets']

ROLES = ('mother_transmitted', 'mother_untransmitted', 'father_transmitted',
         'father_untransmitted')


@dataclass(frozen=True)
class MatePair:
    """A mate pair of a window: mother and father ids (str; None for a latent founder summed out
    of the window) and the ids of its genotyped offspring in the window (probands)."""
    mother: object = None
    father: object = None
    probands: tuple = ()


def _as_pairs(pairs):
    out = []
    for p in pairs:
        if not isinstance(p, MatePair):
            m, f, pr = p
            p = MatePair(m, f, pr)
        mo = None if p.mother is None else str(p.mother)
        fa = None if p.father is None else str(p.father)
        pr = tuple(str(x) for x in (p.probands or ()))
        if mo is None and fa is None:
            raise ValueError('a mate pair needs at least one parent in the window')
        if not pr:
            raise ValueError('mate pair (%s, %s) has no proband' % (mo, fa))
        out.append(MatePair(mo, fa, pr))
    return out


def _orders(cs, child, mother, father):
    """(mother T, mother U, father T, father U) class quadruples of `child` in the parsed
    configuration `cs`, equally weighted (module notes); -1: the allele of a parent summed out
    of the window, in no class."""
    c = cs.obs.get(child)
    if c is None:
        raise ValueError('proband %s is not a genotyped member of the configurations' % child)

    def cls(pid):
        if pid is None:
            return None
        if pid in cs.targets:
            return cs.targets[pid]
        if pid in cs.obs:
            return cs.obs[pid][1:]
        raise ValueError('parent %s is not in the configurations: make her a target '
                         '(trace_couple(extra_targets=...)), or give None for a parent summed '
                         'out of the window' % pid)
    M, F = cls(mother), cls(father)
    kind, a, b = c
    out = []
    for mat, pat in ([(a, b)] if kind == 's' else [(a, b), (b, a)]):
        if (M is None or mat in M) and (F is None or pat in F):
            mu = -1 if M is None else (M[1] if M[0] == mat else M[0])
            fu = -1 if F is None else (F[1] if F[0] == pat else F[0])
            q = (mat, mu, pat, fu)
            if q not in out:
                out.append(q)
    if not out:
        raise ValueError('proband %s fits neither parent order in a configuration' % child)
    return out


class _Key:
    """A configuration parsed for this module: members per class, the role classes of each
    parent order (subs: [(weight, (R,) class or -1)]), and the members' allele classes."""
    __slots__ = ('cs', 'n', 'members', 'subs', 'ent', 'unl')

    def __init__(self, key, pairs, roles, entities):
        cs = parse_config(key)
        self.cs = cs
        self.n = cs.n
        members = [[] for _ in range(cs.n)]
        self.unl = {}
        for pid, (kind, a, b) in cs.obs.items():
            la, lb = {'u': (-1, -1), 'l': (0, 1), 's': (2, 3)}[kind]
            members[a].append((pid, la))
            members[b].append((pid, lb))
            if kind == 'u':
                self.unl[pid] = (a, b)
        self.members = members
        per = []                                   # per (pair, proband): list of quadruples
        for p in pairs:
            for j in p.probands:
                per.append(_orders(cs, j, p.mother, p.father))
        subs = []
        for combo in itertools.product(*per):
            w = 1.0
            for o in per:
                w /= len(o)
            rc = np.array([q for quad in combo for q in quad], np.int64)
            subs.append((w, rc))
        self.subs = subs
        ent = np.full((len(entities), 2), -1, np.int64)
        for e, pid in enumerate(entities):
            if pid in cs.targets:
                ent[e] = cs.targets[pid]
            elif pid in cs.obs:
                ent[e] = cs.obs[pid][1:]
        self.ent = ent

    def pair_counts(self, n_roles):
        """(U, U) the IBD allele-pair counts between units (members, then roles), averaged over
        the parent orders."""
        E = self.ent.shape[0]
        U = E + n_roles
        N = np.zeros((U, U))
        for w, rc in self.subs:
            A = np.zeros((U, self.n + n_roles))
            for e in range(E):
                for c in self.ent[e]:
                    if c >= 0:
                        A[e, c] += 1.0
            for r in range(n_roles):
                c = rc[r]
                A[E + r, c if c >= 0 else self.n + r] = 1.0     # an absent allele: its own class
            N += w * (A @ A.T)
        return N


def _resolve(key, cons):
    """Arc consistency over the unlabeled people's assignments in configuration `key` (module
    notes): {person: (class of her index 0, class of her index 1)} for those it fixes.
    `cons` [(a, ha, b, hb)]: segments in the interval (people of the configuration).  A
    person with both alleles in one class is fixed whatever the segments say."""
    same = {pid: (a, b) for pid, (a, b) in key.unl.items() if a == b}
    if not key.unl or not cons:
        return same
    cs = key.cs
    dom, cl = {}, {}
    for pid, (kind, a, b) in cs.obs.items():
        if kind == 'l':
            dom[pid], cl[pid] = (0,), (a, b)
        elif kind == 'u':
            dom[pid], cl[pid] = ((0,) if a == b else (0, 1)), (a, b)

    def of(pid, h, s):
        c = cl[pid]
        return c[h ^ s]
    cons = [c for c in cons if c[0] in dom and c[2] in dom]
    changed = True
    while changed:
        changed = False
        for a, ha, b, hb in cons:
            na = tuple(s for s in dom[a] if any(of(a, ha, s) == of(b, hb, t) for t in dom[b]))
            nb = tuple(t for t in dom[b] if any(of(a, ha, s) == of(b, hb, t) for s in na))
            if not na or not nb:
                return same                        # the segments contradict the configuration
            if na != dom[a] or nb != dom[b]:
                dom[a], dom[b] = na, nb
                changed = True
    out = {}
    for pid in key.unl:
        if len(dom[pid]) == 1:
            s = dom[pid][0]
            out[pid] = (of(pid, 0, s), of(pid, 1, s))
    return out


class _Reader:
    """Shared parsing of a trace for `read_ibd`."""

    def __init__(self, ct, pairs, segments=None, order=None, entities=None):
        if ct.status != 'ok' or ct.configs is None:
            raise ValueError('the trace of chromosome %s has no configurations (status %s)'
                             % (ct.chrom, ct.status))
        self.ct = ct
        self.pairs = _as_pairs(pairs)
        roles = []
        for pi, p in enumerate(self.pairs):
            for j in p.probands:
                for k in range(4):
                    roles.append((pi, j, k // 2, k % 2 == 0))
        self.roles = roles
        k0 = ct.keys[0] if ct.keys else ()
        cs0 = parse_config(k0) if ct.keys else None
        obs = sorted(cs0.obs) if cs0 else []
        tgs = sorted(cs0.targets) if cs0 else []
        self.entities = list(entities) if entities is not None else obs + tgs
        self.keys = [_Key(k, self.pairs, roles, self.entities) for k in ct.keys]
        uncalled = set(ct.uncalled or [])
        self.callers = [p for p in obs if p not in uncalled]
        if order is None:
            order = [j for p in self.pairs for j in p.probands]
            order += [x for p in self.pairs for x in (p.mother, p.father) if x in obs]
            order += obs
        rank = {}
        for x in order:
            if x is not None:
                rank.setdefault(str(x), len(rank))
        for x in obs:
            rank.setdefault(x, len(rank))
        self.rank = rank
        self.uncalled = uncalled
        self.side = set(ct.side_coded or [])
        self.segments = segments
        pos = np.asarray(ct.pos, float)
        itv = np.asarray(ct.interval)
        self.pos, self.itv = pos, itv
        first = np.r_[True, itv[1:] != itv[:-1]] if itv.size else np.zeros(0, bool)
        self.s0 = np.flatnonzero(first)
        self.s1 = np.r_[self.s0[1:], pos.size] - 1
        self.ival = np.cumsum(first) - 1                  # (K,) interval number of each site
        self._cons = self._constraints() if (segments is not None and any(
            k.unl for k in self.keys)) else None

    # ---- segments inside the window, per interval (unlabeled people) ----------------------
    def _constraints(self):
        """Per interval: the window's segments with both haplotype indices that span its
        midpoint, as (a, ha, b, hb)."""
        ct, seg = self.ct, self.segments
        chs = [str(c) for c in seg.chroms.tolist()]
        if str(ct.chrom) not in chs:
            return [[] for _ in self.s0]
        code = chs.index(str(ct.chrom))
        people = self.callers
        st = np.asarray(ct.interval_start, float)[self.s0]
        en = np.asarray(ct.interval_end, float)[self.s0]
        mid = 0.5 * (st + en)
        out = [[] for _ in self.s0]
        for a, b in itertools.combinations(people, 2):
            ps = seg.pair(a, b)
            if not ps.n:
                continue
            on = (ps.chrom == code) & (ps.hap_x >= 0) & (ps.hap_y >= 0)
            for s, e, ha, hb in zip(ps.start[on].tolist(), ps.end[on].tolist(),
                                    ps.hap_x[on].tolist(), ps.hap_y[on].tolist()):
                for q in np.flatnonzero((mid > s) & (mid < e)).tolist():
                    out[q].append((a, int(ha), b, int(hb)))
        return out

    # ---- carriers ---------------------------------------------------------------------------
    def _side_resolved(self, q):
        """Side-coded people whose label posterior is 0 or 1 at every site of interval q."""
        lp = self.ct.label_post or {}
        out = set()
        for pid in self.side:
            v = lp.get(pid)
            if v is None:
                continue
            v = np.asarray(v, float)[self.s0[q]:self.s1[q] + 1]
            if np.all((v == 0.0) | (v == 1.0)):
                out.add(pid)
        return out

    def plan(self, i, q, memo):
        """Carrier plan of configuration i in interval q: [(role, weight, person, mode, value)]
        with mode 0 (caller index `value`), 1 (side-coded: side `value`, 0 maternal) or 2
        (unresolved unlabeled: half on each index); person None: uncovered."""
        res = memo.get((i, q))
        if res is not None:
            return res
        key = self.keys[i]
        fixed = _resolve(key, self._cons[q] if self._cons is not None else ())
        sres = self._side_resolved(q) if self.side else set()
        best = []                                  # per class: (person, mode, value) or None
        for c in range(key.n):
            cand = []
            for pid, lab in key.members[c]:
                if pid in self.uncalled:
                    continue
                if lab in (0, 1):
                    ent = (0, pid, 0, lab)
                elif lab in (2, 3):
                    ent = (0 if pid in sres else 1, pid, 1, lab - 2)
                else:
                    f = fixed.get(pid)
                    if f is not None:
                        h = 0 if f[0] == c else 1
                        ent = (0, pid, 0, h)
                    else:
                        ent = (1, pid, 2, 0)
                cand.append((ent[0], self.rank.get(pid, 1 << 30), pid, ent[2], ent[3]))
            best.append(min(cand)[2:] if cand else None)
        acc = {}
        for w, rc in key.subs:
            for r, c in enumerate(rc.tolist()):
                b = best[c] if c >= 0 else None
                k = (r,) + (b if b is not None else (None, 0, 0))
                acc[k] = acc.get(k, 0.0) + w
        res = [(k[0], w, k[1], k[2], k[3]) for k, w in acc.items()]
        memo[(i, q)] = res
        return res

    def carriers(self):
        ct = self.ct
        K = self.pos.size
        R = len(self.roles)
        unc = np.zeros((K, R))
        unres = np.zeros((K, R))
        col = {}                                   # (role, person, hap) -> column
        vals = []
        lp = ct.label_post or {}
        memo = {}

        def add(r, pid, h, k, v):
            c = col.get((r, pid, h))
            if c is None:
                c = col[(r, pid, h)] = len(vals)
                vals.append(np.zeros(K))
            vals[c][k] += v
        for k in range(K):
            ix, w = ct.configs[k]
            w = np.asarray(w, float)
            tot = w.sum()
            if tot <= 0:
                continue
            w = w / tot
            q = int(self.ival[k])
            for i, wi in zip(np.asarray(ix).tolist(), w.tolist()):
                for r, om, pid, mode, val in self.plan(i, q, memo):
                    v = wi * om
                    if pid is None:
                        unc[k, r] += v
                    elif mode == 0:
                        add(r, pid, val, k, v)
                    elif mode == 1:
                        p1 = float(np.asarray(lp.get(pid, np.full(K, 0.5)))[k])
                        p0 = p1 if val == 0 else 1.0 - p1     # P(index 0 holds this side)
                        if p0 > 0:
                            add(r, pid, 0, k, v * p0)
                        if p0 < 1:
                            add(r, pid, 1, k, v * (1.0 - p0))
                        if 0.0 < p0 < 1.0:
                            unres[k, r] += v
                    else:
                        add(r, pid, 0, k, 0.5 * v)
                        add(r, pid, 1, k, 0.5 * v)
                        unres[k, r] += v
        cl = sorted(col, key=lambda t: (self.rank.get(t[1], 1 << 30), t[1], t[2], t[0]))
        car, cidx = [], {}
        for _, pid, h in cl:
            if (pid, h) not in cidx:
                cidx[(pid, h)] = len(car)
                car.append((pid, h))
        Q = np.stack([vals[col[t]] for t in cl], axis=1) if cl else np.zeros((K, 0))
        return CarrierMap(
            chrom=str(ct.chrom), pairs=list(self.pairs),
            role_pair=np.array([r[0] for r in self.roles], np.int64),
            role_proband=np.array([r[1] for r in self.roles], dtype=object),
            role_parent=np.array([r[2] for r in self.roles], np.int8),
            role_transmitted=np.array([r[3] for r in self.roles], bool),
            pos=self.pos, interval=self.itv,
            interval_start=np.asarray(ct.interval_start, float),
            interval_end=np.asarray(ct.interval_end, float),
            carrier_person=np.array([c[0] for c in car], dtype=object),
            carrier_hap=np.array([c[1] for c in car], np.int8),
            col_role=np.array([t[0] for t in cl], np.int64),
            col_carrier=np.array([cidx[(t[1], t[2])] for t in cl], np.int64),
            q=Q, uncovered=unc, unresolved=unres,
            diagnostics=dict(configs=len(ct.keys), chain=ct.chain, degree=ct.degree,
                             uncalled=sorted(self.uncalled), side_coded=sorted(self.side),
                             segments=self.segments is not None))

    # ---- kinship ----------------------------------------------------------------------------
    def kinship(self):
        ct = self.ct
        K = self.pos.size
        R = len(self.roles)
        E = len(self.entities)
        U = E + R
        Nk = np.stack([k.pair_counts(R) for k in self.keys]) if self.keys else \
            np.zeros((0, U, U))
        S = np.zeros((K, U, U))
        for k in range(K):
            ix, w = ct.configs[k]
            w = np.asarray(w, float)
            tot = w.sum()
            if tot > 0:
                S[k] = np.tensordot(w / tot, Nk[np.asarray(ix, np.int64)], axes=1)
        I = np.zeros((U, U))
        length = 0.0
        for a, b in zip(self.s0.tolist(), self.s1.tolist()):
            for k in range(a, b):
                d = self.pos[k + 1] - self.pos[k]
                I += 0.5 * d * (S[k] + S[k + 1])
            length += float(self.pos[b] - self.pos[a])
        units = [('member', e, -1) for e in self.entities] + \
            [('role', r[1], i) for i, r in enumerate(self.roles)]
        return WindowKinship(
            chrom=str(ct.chrom), pairs=list(self.pairs), entities=list(self.entities),
            role_pair=np.array([r[0] for r in self.roles], np.int64),
            role_proband=np.array([r[1] for r in self.roles], dtype=object),
            role_parent=np.array([r[2] for r in self.roles], np.int8),
            role_transmitted=np.array([r[3] for r in self.roles], bool),
            units=units, pos=self.pos, interval=self.itv, site=S, ibd=I, length=length)


# ---- results ----------------------------------------------------------------------------------

class _Roles:
    """Role lookup shared by the two results."""

    def role(self, proband, parent, transmitted, pair=None):
        """Index of the role (proband id, parent 'mother'/'father' or 0/1, transmitted bool);
        `pair` (index) when the proband is in several pairs."""
        par = {'mother': 0, 'father': 1}.get(parent, parent)
        ok = (self.role_proband == str(proband)) & (self.role_parent == int(par)) & \
            (self.role_transmitted == bool(transmitted))
        if pair is not None:
            ok &= self.role_pair == int(pair)
        hit = np.flatnonzero(ok)
        if hit.size != 1:
            raise KeyError('no unique role (%s, %s, %s)' % (proband, parent, transmitted))
        return int(hit[0])

    def roles_of(self, proband, pair=None):
        """The four role indices of a proband, in `ROLES` order."""
        return [self.role(proband, k // 2, k % 2 == 0, pair) for k in range(4)]

    def role_name(self, r):
        return '%s:%s' % (self.role_proband[r], ROLES[2 * int(self.role_parent[r]) +
                                                    (0 if self.role_transmitted[r] else 1)])


@dataclass
class CarrierMap(_Roles):
    """The carrier map of the mate pairs of one window on one chromosome (module notes).

    chrom           the chromosome
    pairs           the `MatePair`s; roles are numbered pair by pair, proband by proband, in
                    `ROLES` order (mother T, mother U, father T, father U)
    role_pair, role_proband, role_parent (0 mother, 1 father), role_transmitted   (R,)
    pos, interval, interval_start, interval_end   (K,) the chain's sites (`ChromTrace`)
    carrier_person, carrier_hap   (H,) the carrier haplotypes: person id, caller index 0/1
    col_role, col_carrier         (C,) the columns of `q`: a (role, carrier) pair each, sorted
                    by carrier (person rank, then index) then role
    q               (K, C) per site, P(the carrier haplotype is the designated carrier of the
                    role's class)
    uncovered       (K, R) per site, P(the role's class has no genotyped carrier with calls)
    unresolved      (K, R) per site, the part of the role's carrier mass whose caller index is
                    not determined (split between the two indices; module notes)
    Per site and role, the role's columns of `q` plus `uncovered` sum to 1."""
    chrom: str
    pairs: list
    role_pair: np.ndarray
    role_proband: np.ndarray
    role_parent: np.ndarray
    role_transmitted: np.ndarray
    pos: np.ndarray
    interval: np.ndarray
    interval_start: np.ndarray
    interval_end: np.ndarray
    carrier_person: np.ndarray
    carrier_hap: np.ndarray
    col_role: np.ndarray
    col_carrier: np.ndarray
    q: np.ndarray
    uncovered: np.ndarray
    unresolved: np.ndarray
    diagnostics: dict = field(default_factory=dict)
    _by: dict = field(default=None, repr=False)

    @property
    def n_roles(self):
        return int(self.role_pair.size)

    def _carrier_cols(self):
        if self._by is None:
            by = {}
            for c, h in enumerate(self.col_carrier.tolist()):
                key = (str(self.carrier_person[h]), int(self.carrier_hap[h]))
                by.setdefault(key, []).append(c)
            self._by = {k: np.array(v, np.int64) for k, v in by.items()}
        return self._by

    def carrier(self, person, hap):
        """Columns of `q` whose carrier is (person, caller index hap) (empty if none)."""
        return self._carrier_cols().get((str(person), int(hap)), np.zeros(0, np.int64))

    def locate(self, x):
        """(inside (m,), k0, k1, t) for positions x (cM): the sites around each position and
        the linear weight of k1 (module notes)."""
        _, _, _, _, _, inside, k0, k1, t = site_lookup(self.pos, self.interval,
                                                       self.interval_start, self.interval_end,
                                                       np.atleast_1d(np.asarray(x, float)))
        return inside, k0, k1, t

    def interp(self, arr, x):
        """Site values `arr` (K, ...) at positions x: (m, ...), linear within an interval, 0
        outside every interval."""
        inside, k0, k1, t = self.locate(x)
        arr = np.asarray(arr, float)
        sh = (-1,) + (1,) * (arr.ndim - 1)
        out = (1.0 - t).reshape(sh) * arr[np.where(inside, k0, 0)] + \
            t.reshape(sh) * arr[np.where(inside, k1, 0)]
        out[~inside] = 0.0
        return out

    def carried_by(self, person, hap, x):
        """What the haplotype (person, caller index hap) carries at positions x (cM): (roles
        (n,), q (m, n)), q the posterior that it is the designated carrier of each role there
        (0 outside the map)."""
        cols = self.carrier(person, hap)
        if not cols.size:
            return np.zeros(0, np.int64), np.zeros((np.atleast_1d(x).size, 0))
        return self.col_role[cols], self.interp(self.q[:, cols], x)

    def carriers_of(self, role, x=None):
        """The carriers of a role: (carrier indices (n,), q (K, n) at the sites, or (m, n) at
        positions x)."""
        cols = np.flatnonzero(self.col_role == int(role))
        v = self.q[:, cols]
        return self.col_carrier[cols], (v if x is None else self.interp(v, x))

    def covered(self, role, x=None):
        """P(the role's class has a carrier): (K,) at the sites, or (m,) at positions x (0
        outside the map)."""
        v = self.q[:, self.col_role == int(role)].sum(1)
        return v if x is None else self.interp(v, x)

    def _integral(self, v):
        first = np.r_[True, self.interval[1:] != self.interval[:-1]]
        s0 = np.flatnonzero(first)
        s1 = np.r_[s0[1:], self.pos.size] - 1
        tot, length = 0.0, 0.0
        for a, b in zip(s0.tolist(), s1.tolist()):
            p = self.pos[a:b + 1]
            tot += float(np.sum(0.5 * np.diff(p) * (v[a:b] + v[a + 1:b + 1])))
            length += float(p[-1] - p[0])
        return tot, length

    def compact(self, tol=1e-12):
        """The same map on fewer sites: an interior site of an interval is dropped when every
        value there (`q`, `uncovered`, `unresolved`) is within `tol` of the linear interpolation
        between the kept sites around it, so `interp` gives the same values up to `tol` (an
        interval's first and last sites are kept).  With exact segments most knots go."""
        V = np.concatenate([self.q, self.uncovered, self.unresolved], axis=1)
        p = self.pos
        first = np.r_[True, self.interval[1:] != self.interval[:-1]]
        s0 = np.flatnonzero(first)
        s1 = np.r_[s0[1:], p.size] - 1
        keep = np.zeros(p.size, bool)
        for a, b in zip(s0.tolist(), s1.tolist()):
            keep[a] = keep[b] = True
            last = a
            for k in range(a + 1, b):
                nxt = k + 1
                mid = np.arange(last + 1, nxt)
                d = p[nxt] - p[last]
                t = (p[mid] - p[last]) / d if d > 0 else np.zeros(mid.size)
                lin = (1.0 - t)[:, None] * V[last] + t[:, None] * V[nxt]
                if np.abs(lin - V[mid]).max() > tol:
                    keep[k] = True
                    last = k
        if keep.all():
            return self
        from dataclasses import replace
        return replace(self, pos=self.pos[keep], interval=self.interval[keep],
                       interval_start=self.interval_start[keep],
                       interval_end=self.interval_end[keep], q=self.q[keep],
                       uncovered=self.uncovered[keep], unresolved=self.unresolved[keep],
                       diagnostics=dict(self.diagnostics, sites_dropped=int((~keep).sum())),
                       _by=None)

    def covered_share(self, role):
        """The posterior mean share of the mapped length on which the role is covered."""
        tot, length = self._integral(self.covered(role))
        return tot / length if length > 0 else float('nan')

    @property
    def length(self):
        """The total length of the chain's intervals (cM; masked and dropped spans excluded)."""
        return self._integral(np.zeros(self.pos.size))[1]

    def table(self):
        """The map as a long table (dict of arrays, ready for Parquet): one row per site and
        nonzero column (chrom, site, pos_cm, start_cm, end_cm, pair, proband, parent,
        transmitted, person, hap, q), and the uncovered mass as rows with person '' and
        hap -1."""
        k, c = np.nonzero(self.q > 0)
        ku, ru = np.nonzero(self.uncovered > 0)
        r = np.r_[self.col_role[c], ru].astype(np.int64)
        kk = np.r_[k, ku].astype(np.int64)
        h = self.col_carrier[c]
        return dict(chrom=np.full(kk.size, self.chrom, dtype=object), site=kk,
                    pos_cm=self.pos[kk], start_cm=self.interval_start[kk],
                    end_cm=self.interval_end[kk], pair=self.role_pair[r],
                    proband=self.role_proband[r],
                    parent=np.where(self.role_parent[r] == 0, 'mother', 'father').astype(object),
                    transmitted=self.role_transmitted[r],
                    person=np.r_[self.carrier_person[h], np.full(ru.size, '', dtype=object)],
                    hap=np.r_[self.carrier_hap[h], np.full(ru.size, -1, np.int8)],
                    q=np.r_[self.q[k, c], self.uncovered[ku, ru]])


@dataclass
class WindowKinship(_Roles):
    """The within-window kinship of one window on one chromosome (module notes).

    entities        the members (genotyped people, then targets; ids)
    role_*          the roles, as `CarrierMap`
    units           [(kind 'member' or 'role', id, role index or -1)]: members first, then roles
    pos, interval   (K,) the chain's sites
    site            (K, U, U) per site, the posterior mean number of IBD allele pairs
    ibd             (U, U) its integral over the intervals (cM)
    length          the intervals' total length (cM; masked and dropped spans excluded)"""
    chrom: str
    pairs: list
    entities: list
    role_pair: np.ndarray
    role_proband: np.ndarray
    role_parent: np.ndarray
    role_transmitted: np.ndarray
    units: list
    pos: np.ndarray
    interval: np.ndarray
    site: np.ndarray
    ibd: np.ndarray
    length: float

    def member(self, pid):
        return self.entities.index(str(pid))

    def kinship(self, a, b):
        """The posterior mean kinship of members a and b over the mapped length (a == b: her
        self-kinship (1 + F) / 2)."""
        i, j = self.member(a), self.member(b)
        return float(self.ibd[i, j] / (4.0 * self.length))

    def kinship_matrix(self):
        """(E, E) the members' posterior mean kinships."""
        E = len(self.entities)
        return self.ibd[:E, :E] / (4.0 * self.length)

    def role_unit(self, r):
        return len(self.entities) + int(r)

    def D(self, A, B):
        """Integrated IBD (cM) between two sets of units (unit indices: `member`,
        `role_unit`): the sum over unit pairs."""
        A = np.atleast_1d(np.asarray(A, np.int64))
        B = np.atleast_1d(np.asarray(B, np.int64))
        return float(self.ibd[np.ix_(A, B)].sum())

    def classes(self, i, j, pair_i=None, pair_j=None):
        """The class sums of design section 1 for probands i and j of the window (integrated,
        cM): dict TT, TU, UT, UU with T the proband's two transmitted roles and U her two
        untransmitted ones (TU = D_{T_i, U_j})."""
        ri = self.roles_of(i, pair_i)
        rj = self.roles_of(j, pair_j)
        T = lambda rr: [self.role_unit(rr[0]), self.role_unit(rr[2])]  # noqa: E731
        U = lambda rr: [self.role_unit(rr[1]), self.role_unit(rr[3])]  # noqa: E731
        return dict(TT=self.D(T(ri), T(rj)), TU=self.D(T(ri), U(rj)),
                    UT=self.D(U(ri), T(rj)), UU=self.D(U(ri), U(rj)))


# ---- entry points -----------------------------------------------------------------------------

def read_ibd(ct, pairs, *, segments=None, order=None, entities=None, carriers=True,
             kinship=True, compact=True):
    """The RDR-IBD readout of a `ChromTrace` (module notes): (CarrierMap or None,
    WindowKinship or None).

    ct        `ChromTrace` with status 'ok' (exact or lumped chain)
    pairs     mate pairs: `MatePair`s or (mother id, father id, probands) tuples; a parent is a
              member of the configurations (a target or a genotyped person) or None (a latent
              founder summed out of the window)
    segments  `SegmentIndex` of the window's calls, with haplotype indices: resolves the
              caller index of unlabeled carriers (module notes); None leaves them split
    order     person ids, the carrier priority (default: probands, genotyped parents, others)
    entities  members to report in the kinship (default every member of the configurations)
    compact   drop the carrier map's interior sites that linear interpolation reproduces
              (`CarrierMap.compact`; the kinship always uses every site)"""
    rd = _Reader(ct, pairs, segments=segments, order=order, entities=entities)
    cm = None
    if carriers:
        cm = rd.carriers()
        if compact:
            cm = cm.compact()
    return cm, (rd.kinship() if kinship else None)


def read_carriers(ct, pairs, **kw):
    """`read_ibd`'s `CarrierMap` alone."""
    return read_ibd(ct, pairs, kinship=False, **kw)[0]


def window_kinship(ct, pairs, **kw):
    """`read_ibd`'s `WindowKinship` alone."""
    return read_ibd(ct, pairs, carriers=False, **kw)[1]


def couple_pairs(fam, couple, ct, ids=None, *, extra=True, window=None):
    """The mate pairs of a couple's `ChromTrace` for `read_ibd`: the couple with its genotyped
    children among the members, then (with `extra`) every other couple of `fam` with a
    genotyped child among the members whose parents are each a member of the configurations
    or outside the window (`window`: the couple's `couple_window` at the trace's degree,
    default recomputed).  A couple with a latent parent in the window that is not a target is
    left out: make her a target (`trace_couple(extra_targets=...)`) to report it (design 2.4)."""
    from ._window import couple_window
    if ids is None:
        lb = getattr(fam, 'labels', None)
        ids = np.asarray(lb).astype(str) if lb is not None else \
            np.arange(fam.n_nodes).astype(str)
    cs = parse_config(ct.keys[0])
    members = set(cs.obs) | set(cs.targets)
    cp = fam.couples()
    gen = np.asarray(fam.genotyped, bool)

    def pair(c, strict):
        M, F = int(cp.mother[c]), int(cp.father[c])
        kids = cp.children_of(c)
        pr = tuple(str(ids[v]) for v in kids[gen[kids]].tolist() if str(ids[v]) in cs.obs)
        if not pr:
            return None
        par = []
        for v in (M, F):
            pid = str(ids[v])
            if pid in members:
                par.append(pid)
            elif v in wnodes:
                if strict:
                    raise ValueError('parent %s of the couple is not in the configurations' % pid)
                return None
            else:
                par.append(None)
        if par[0] is None and par[1] is None:
            return None
        return MatePair(par[0], par[1], pr)
    if window is None:
        window = couple_window(fam, couple, ct.degree if ct.degree > 0 else 3)
    wnodes = set(np.asarray(window['nodes']).tolist()) if window is not None else set()
    out = [pair(int(couple), True)]
    if extra:
        for c in range(cp.mother.size):
            if c == int(couple):
                continue
            p = pair(c, False)
            if p is not None:
                out.append(p)
    return [p for p in out if p is not None]


def pair_targets(fam, couple, degree=3, window=None):
    """Graph nodes to pass as `trace_couple(extra_targets=...)` so that every mate pair of the
    couple's window is reported (design 2.4): the latent parents, in the window, of the other
    couples with a genotyped child in the window.  `window`: the couple's `couple_window` at
    `degree` (default recomputed)."""
    from ._window import couple_window
    if window is None:
        window = couple_window(fam, couple, degree)
    if window is None:
        return np.zeros(0, np.int64)
    nodes = np.asarray(window['nodes'])
    gen = np.asarray(window['genotyped'], bool)
    inwin = set(nodes.tolist())
    latent = set(nodes[~gen].tolist())
    cp = fam.couples()
    fgen = np.asarray(fam.genotyped, bool)
    out = set()
    for c in range(cp.mother.size):
        if c == int(couple):
            continue
        kids = cp.children_of(c)
        if not any(int(k) in inwin and fgen[k] for k in kids.tolist()):
            continue
        for v in (int(cp.mother[c]), int(cp.father[c])):
            if v in latent:
                out.add(v)
    out -= {int(cp.mother[int(couple)]), int(cp.father[int(couple)])}
    return np.array(sorted(out), np.int64)


class CarrierIndex:
    """Carrier maps of many windows and chromosomes, looked up by carrier haplotype.

    maps     a dict {name: CarrierMap} or a list (names are the positions)
    `lookup(person, hap, chrom, x)` -> [(name, roles (n,), q (m, n))]: every map in which the
    haplotype (person, caller index hap) is a carrier on that chromosome, with what it carries
    at positions x (cM).  The streaming pass over segments looks both ends of a segment up
    here (design 2.3)."""

    def __init__(self, maps):
        self.maps = dict(maps) if isinstance(maps, dict) else dict(enumerate(maps))
        by = {}
        for name, cm in self.maps.items():
            for (pid, h) in cm._carrier_cols():
                by.setdefault((pid, h, str(cm.chrom)), []).append(name)
        self._by = by

    def names(self, person, hap, chrom):
        return list(self._by.get((str(person), int(hap), str(chrom)), []))

    def lookup(self, person, hap, chrom, x):
        out = []
        for name in self.names(person, hap, chrom):
            roles, q = self.maps[name].carried_by(person, hap, x)
            out.append((name, roles, q))
        return out
