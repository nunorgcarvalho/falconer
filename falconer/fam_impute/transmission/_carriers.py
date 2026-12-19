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
chromosome's ends) have no map: zero carriers and zero uncovered (`CarrierMap.locate`'s `inside`).
"""
import itertools
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps

from ._readout import ConfigStruct, parse_config, site_lookup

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
        cs = key if isinstance(key, ConfigStruct) else parse_config(key)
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

    def incidence(self, n_roles):
        """Per parent order: (weight, unit rows, class columns) of the unit-by-class incidence
        (members, then roles; a member with both alleles in one class appears twice there; an
        absent allele of a role is its own class, column n + role)."""
        E = self.ent.shape[0]
        er = np.repeat(np.arange(E), 2)
        ec = self.ent.ravel()
        ok = ec >= 0
        er, ec = er[ok], ec[ok]
        out = []
        for w, rc in self.subs:
            rr = np.arange(n_roles)
            cc = np.where(rc >= 0, rc, self.n + rr)
            out.append((w, np.r_[er, E + rr], np.r_[ec, cc]))
        return out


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
    """Shared parsing of a trace for `read_ibd`.

    Two paths with the same results.  The vectorized one (`fast`) encodes every configuration
    as the class of each allele slot (two per member: a labeled person's caller indices, a
    side-coded person's sides, an unlabeled person's or a target's two alleles in their order
    in the key) and computes roles, carriers and kinships with array operations across
    configurations; a configuration in which some proband fits both parent orders (a loop) is
    read by the per-configuration path.  The per-configuration path (`_Key`) reads everything
    when an unlabeled person with calls is in the window (her caller index depends on the
    segments in each interval), or when `fast=False`."""

    def __init__(self, ct, pairs, segments=None, order=None, entities=None, fast=True):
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
        tbl = getattr(ct, '_cfg_table', None)
        self._tbl = tbl
        nk = tbl.n_cfg if tbl is not None else len(ct.keys)
        self.nk = nk
        if tbl is not None:
            if nk > 0:
                kmap = ('u', 'l', 's')
                obs_raw = [(pid, kmap[int(kd)])
                           for pid, kd in zip(tbl.obs_ids, tbl.obs_kind[0].tolist()) if kd >= 0]
                obs = sorted(pid for pid, _ in obs_raw)
                self.kinds = dict(obs_raw)
                tgs = sorted(pid for pid, a in zip(tbl.tgt_ids, tbl.tgt_a[0].tolist()) if a >= 0)
            else:
                obs, tgs, self.kinds = [], [], {}
        else:
            cs0 = parse_config(ct.keys[0]) if ct.keys else None
            obs = sorted(cs0.obs) if cs0 else []
            tgs = sorted(cs0.targets) if cs0 else []
            self.kinds = {} if cs0 is None else {p: cs0.obs[p][0] for p in obs}
        self.entities = [str(e) for e in entities] if entities is not None else obs + tgs
        uncalled = set(ct.uncalled or [])
        self.uncalled = uncalled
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
        self.side = set(ct.side_coded or [])
        self.segments = segments
        pos = np.asarray(ct.pos, float)
        itv = np.asarray(ct.interval)
        self.pos, self.itv = pos, itv
        first = np.r_[True, itv[1:] != itv[:-1]] if itv.size else np.zeros(0, bool)
        self.s0 = np.flatnonzero(first)
        self.s1 = np.r_[self.s0[1:], pos.size] - 1
        self.ival = np.cumsum(first) - 1                  # (K,) interval number of each site
        unl_callers = any(self.kinds[p] == 'u' for p in self.callers)
        self.fast = bool(fast) and not unl_callers and (
            tbl is not None or not any(isinstance(k, (frozenset, set)) for k in ct.keys))
        self._keyobj = {}
        self.slow = np.ones(nk, bool)
        if self.fast:
            self._encode(obs, tgs)
        self._cons = self._constraints() if (segments is not None and unl_callers) else None
        self.W = self._site_weights()

    def key(self, i):
        """The per-configuration parse of configuration i (`_Key`), made on first use."""
        k = self._keyobj.get(i)
        if k is None:
            src = self._tbl.struct_at(i) if self._tbl is not None else self.ct.keys[i]
            k = self._keyobj[i] = _Key(src, self.pairs, self.roles, self.entities)
        return k

    # ---- the vectorized encoding ------------------------------------------------------------
    def _encode(self, obs, tgs):
        slots, base = [], {}
        for pid in obs:
            base[pid] = len(slots)
            slots += [(pid, self.kinds[pid], 0), (pid, self.kinds[pid], 1)]
        for pid in tgs:
            base[pid] = len(slots)
            slots += [(pid, 't', 0), (pid, 't', 1)]
        S = len(slots)
        tbl = self._tbl
        if tbl is not None:
            nk = tbl.n_cfg
            C = np.empty((nk, S), np.int64)
            if nk:
                opos = {pid: j for j, pid in enumerate(tbl.obs_ids)}
                tpos = {pid: t for t, pid in enumerate(tbl.tgt_ids)}
                if obs:
                    oidx = np.array([opos[pid] for pid in obs], np.int64)
                    if np.any(tbl.obs_kind[:, oidx] < 0):
                        raise ValueError('configuration does not name every allele of the window')
                    C[:, :2 * len(obs):2] = tbl.obs_a[:, oidx]
                    C[:, 1:2 * len(obs):2] = tbl.obs_b[:, oidx]
                if tgs:
                    tidx = np.array([tpos[pid] for pid in tgs], np.int64)
                    if np.any(tbl.tgt_a[:, tidx] < 0):
                        raise ValueError('configuration does not name every allele of the window')
                    o0 = 2 * len(obs)
                    C[:, o0::2] = tbl.tgt_a[:, tidx]
                    C[:, o0 + 1::2] = tbl.tgt_b[:, tidx]
            n = tbl.n_cls.astype(np.int64, copy=False)
        else:
            keys = self.ct.keys
            nk = len(keys)
            C = np.empty((nk, S), np.int64)
            n = np.empty(nk, np.int64)
            for i, key in enumerate(keys):
                r = [-1] * S
                for q, cls in enumerate(key):
                    for kind, pid, lab in cls:
                        b = base[pid]
                        if lab == 0 or lab == 1:
                            s = b + lab
                        elif lab == 2 or lab == 3:
                            s = b + lab - 2
                        else:
                            s = b if r[b] < 0 else b + 1
                        r[s] = q
                if -1 in r:
                    raise ValueError('configuration %d does not name every allele of the window' % i)
                C[i] = r
                n[i] = len(key)
        self.slots, self.base, self.C, self.n = slots, base, C, n
        # roles: the classes of each proband's four parental alleles, where one order fits
        R = len(self.roles)
        RC = np.empty((nk, R), np.int64)
        two = np.zeros(nk, bool)

        def cls(pid):
            return None if pid is None else (C[:, base[pid]], C[:, base[pid] + 1])

        def has(P, x):
            return np.ones(nk, bool) if P is None else (x == P[0]) | (x == P[1])

        def other(P, x):
            return np.full(nk, -1, np.int64) if P is None else np.where(P[0] == x, P[1], P[0])
        r0 = 0
        for p in self.pairs:
            for who in (p.mother, p.father):
                if who is not None and who not in base:
                    raise ValueError('parent %s is not in the configurations: make her a '
                                     'target (trace_couple(extra_targets=...)), or give None '
                                     'for a parent summed out of the window' % who)
            M, F = cls(p.mother), cls(p.father)
            for j in p.probands:
                if self.kinds.get(j) is None:
                    raise ValueError('proband %s is not a genotyped member of the '
                                     'configurations' % j)
                a, b = cls(j)
                q1 = (a, other(M, a), b, other(F, b))
                q2 = (b, other(M, b), a, other(F, a))
                ok1 = has(M, a) & has(F, b)
                ok2 = (has(M, b) & has(F, a)) if self.kinds[j] != 's' else np.zeros(nk, bool)
                same = np.all([x == y for x, y in zip(q1, q2)], axis=0)
                if np.any(~ok1 & ~ok2):
                    raise ValueError('proband %s fits neither parent order in a configuration'
                                     % j)
                two |= ok1 & ok2 & ~same
                for t in range(4):
                    RC[:, r0 + t] = np.where(ok1, q1[t], q2[t])
                r0 += 4
        self.RC = RC
        self.slow = two                              # loops: read per configuration

    def _carrier_slots(self):
        """(nk, R) the slot of each role's designated carrier (-1: uncovered), for the
        vectorized configurations."""
        C, n, S = self.C, self.n, len(self.slots)
        nk = C.shape[0]
        BIG = np.iinfo(np.int64).max
        G = np.full((nk, int(n.max()) if nk else 0), BIG, np.int64)
        rows = np.arange(nk)
        npeople = len(self.rank) + 1
        for s, (pid, kind, j) in enumerate(self.slots):
            if kind not in ('l', 's') or pid in self.uncalled:
                continue
            tier = 0 if kind == 'l' else 1
            code = ((tier * npeople + self.rank.get(pid, npeople - 1)) * 2 + j) * S + s
            c = C[:, s]
            G[rows, c] = np.minimum(G[rows, c], code)
        best = np.where(G < BIG, G % S, -1)
        RC = self.RC
        return np.where(RC >= 0, best[rows[:, None], np.maximum(RC, 0)], -1)

    # ---- site weights -----------------------------------------------------------------------
    def _site_weights(self):
        """(K, n_keys) sparse: each site's configuration weights, normalized."""
        ct = self.ct
        K = self.pos.size
        nk = self.nk
        sptr = getattr(ct, '_site_ptr', None)
        if sptr is not None and self._tbl is not None and sptr.size == K + 1:
            scid = np.asarray(ct._site_cid, np.int64)
            sw = np.asarray(ct._site_w, float)
            if sw.size == 0:
                return sps.csr_matrix((K, nk))
            counts = np.diff(sptr)
            nz = counts > 0
            tots = np.zeros(K, float)
            if nz.any():
                tots[nz] = np.add.reduceat(sw, sptr[:-1][nz])
            row_tot = np.repeat(tots, counts)
            ok = row_tot > 0
            if ok.all():
                return sps.csr_matrix((sw / row_tot, scid, sptr.astype(np.int64)), shape=(K, nk))
            rows = np.repeat(np.arange(K, dtype=np.int64), counts)[ok]
            return sps.csr_matrix((sw[ok] / row_tot[ok], scid[ok]), shape=(K, nk))
        rows, cols, vals = [], [], []
        for k in range(K):
            ix, w = ct.configs[k]
            w = np.asarray(w, float)
            tot = w.sum()
            if tot <= 0:
                continue
            rows.append(np.full(w.size, k))
            cols.append(np.asarray(ix, np.int64))
            vals.append(w / tot)
        if not rows:
            return sps.csr_matrix((K, nk))
        return sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows),
                                                      np.concatenate(cols))),
                              shape=(K, nk))

    # ---- segments inside the window, per interval (unlabeled people) ----------------------
    def _constraints(self):
        """Per interval: the window's segments with both haplotype indices that span its
        midpoint, as (a, ha, b, hb)."""
        ct, seg = self.ct, self.segments
        chs = [str(c) for c in seg.chroms.tolist()]
        if str(ct.chrom) not in chs:
            return [[] for _ in self.s0]
        code = chs.index(str(ct.chrom))
        st = np.asarray(ct.interval_start, float)[self.s0]
        en = np.asarray(ct.interval_end, float)[self.s0]
        mid = 0.5 * (st + en)
        out = [[] for _ in self.s0]
        for a, b in itertools.combinations(self.callers, 2):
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
    def _plan(self, i, fixed):
        """Carrier plan of configuration i, per-configuration path: [(role, weight, person,
        mode, value)] with mode 0 (caller index `value`), 1 (side-coded: side `value`, 0
        maternal) or 2 (unresolved unlabeled: half on each index); person None: uncovered.
        `fixed`: the unlabeled people whose caller index is fixed ({person: (class of index 0,
        class of index 1)}).  Also {role: weight} of the sub-configurations in which the role
        and its partner (role ^ 2: the same proband's allele of the same kind from the other
        parent) both have no carrier.  Each entry's last field is the part of its weight in
        which the role's partner of the other kind (role ^ 1: the same parent's untransmitted
        allele for a transmitted role) has a carrier, for the joint posterior `q_covered`."""
        key = self.key(i)
        best = []                                  # per class: (person, mode, value) or None
        for c in range(key.n):
            cand = []
            for pid, lab in key.members[c]:
                if pid in self.uncalled:
                    continue
                if lab in (0, 1):
                    ent = (0, 0, lab)
                elif lab in (2, 3):
                    ent = (1, 1, lab - 2)
                else:
                    f = fixed.get(pid)
                    ent = (0, 0, 0 if f[0] == c else 1) if f is not None else (1, 2, 0)
                cand.append((ent[0], self.rank.get(pid, 1 << 30), pid, ent[1], ent[2]))
            best.append(min(cand)[2:] if cand else None)
        acc = {}
        accc = {}
        both = {}
        for w, rc in key.subs:
            unc = [c < 0 or best[c] is None for c in rc.tolist()]
            for r, c in enumerate(rc.tolist()):
                b = best[c] if c >= 0 else None
                k = (r,) + (b if b is not None else (None, 0, 0))
                acc[k] = acc.get(k, 0.0) + w
                if not unc[r ^ 1]:
                    accc[k] = accc.get(k, 0.0) + w
                if unc[r] and unc[r ^ 2]:
                    both[r] = both.get(r, 0.0) + w
        return [(k[0], w, k[1], k[2], k[3], accc.get(k, 0.0)) for k, w in acc.items()], both

    def _plans(self):
        """(W (K, plans) sparse, entries): the sites' weights on carrier plans, and the plans'
        entries as arrays (plan, role, register index, weight, weight with the role's partner of
        the other kind (role ^ 1) covered) with the register [(role,
        person, mode, value)]; the uncovered roles (plan, role, weight), and the roles
        uncovered together with their partner (role ^ 2) likewise.  A plan is a configuration, or with unlabeled people with calls a
        configuration in the context of an interval (which of them the segments fix)."""
        ct = self.ct
        reg, regs = {}, []

        def rid(t):
            x = reg.get(t)
            if x is None:
                x = reg[t] = len(regs)
                regs.append(t)
            return x
        ep, er, ex, ew, ec = [], [], [], [], []
        unc_p, unc_r, unc_w = [], [], []
        both_p, both_r, both_w = [], [], []
        if self._cons is None:
            W = self.W
            nplans = self.nk
            fast = np.flatnonzero(~self.slow) if self.fast else np.zeros(0, np.int64)
            if fast.size:
                car = self._carrier_slots()[fast]
                kk, rr = np.nonzero(car >= 0)
                ss = car[kk, rr]
                S = len(self.slots)
                u, inv = np.unique(rr * S + ss, return_inverse=True)
                ids = np.array([rid((int(x // S), self.slots[x % S][0],
                                     0 if self.slots[x % S][1] == 'l' else 1,
                                     self.slots[x % S][2])) for x in u.tolist()], np.int64)
                ep.append(fast[kk])
                er.append(rr)
                ex.append(ids[inv.ravel()] if u.size else np.zeros(0, np.int64))
                ew.append(np.ones(kk.size))
                ec.append((car[kk, rr ^ 1] >= 0).astype(float))
                ku, ru = np.nonzero(car < 0)
                unc_p.append(fast[ku])
                unc_r.append(ru)
                unc_w.append(np.ones(ku.size))
                partner = np.arange(car.shape[1]) ^ 2
                kb, rb = np.nonzero((car < 0) & (car[:, partner] < 0))
                both_p.append(fast[kb])
                both_r.append(rb)
                both_w.append(np.ones(kb.size))
            slow = np.flatnonzero(self.slow) if self.fast else np.arange(self.nk)
            plans = [(int(i), self._plan(int(i), _resolve(self.key(int(i)), ())))
                     for i in slow.tolist()]
        else:
            # unlabeled callers: plans per (configuration, interval context)
            ctx_memo, pid_of, plans = {}, {}, []
            rows, cols, vals = [], [], []
            Wc = self.W.tocsr()
            for k in range(self.pos.size):
                q = int(self.ival[k])
                lo, hi = Wc.indptr[k], Wc.indptr[k + 1]
                for i, wi in zip(Wc.indices[lo:hi].tolist(), Wc.data[lo:hi].tolist()):
                    fx = ctx_memo.get((i, q))
                    if fx is None:
                        fx = ctx_memo[(i, q)] = tuple(sorted(
                            _resolve(self.key(i), self._cons[q]).items()))
                    p = pid_of.get((i, fx))
                    if p is None:
                        p = pid_of[(i, fx)] = len(plans)
                        plans.append((p, self._plan(i, dict(fx))))
                    rows.append(k)
                    cols.append(p)
                    vals.append(wi)
            nplans = len(plans)
            W = sps.csr_matrix((vals, (rows, cols)), shape=(self.pos.size, nplans))
        for p, (plan, both) in plans:
            for r, om in both.items():
                both_p.append([p])
                both_r.append([r])
                both_w.append([om])
            for r, om, pid, mode, val, omc in plan:
                if pid is None:
                    unc_p.append([p])
                    unc_r.append([r])
                    unc_w.append([om])
                else:
                    ep.append([p])
                    er.append([r])
                    ex.append([rid((r, pid, mode, val))])
                    ew.append([om])
                    ec.append([omc])
        cat = lambda L, dt: np.concatenate([np.asarray(x, dt) for x in L]) if L else \
            np.zeros(0, dt)                                                 # noqa: E731
        ent = (cat(ep, np.int64), cat(er, np.int64), cat(ex, np.int64), cat(ew, float),
               cat(ec, float))
        unc = (cat(unc_p, np.int64), cat(unc_r, np.int64), cat(unc_w, float))
        both = (cat(both_p, np.int64), cat(both_r, np.int64), cat(both_w, float))
        return W, nplans, ent, unc, both, regs

    def carriers(self):
        ct = self.ct
        K = self.pos.size
        R = len(self.roles)
        W, npl, (ep, er, ex, ew, ec), (up, ur, uw), (bp, br, bw), regs = self._plans()
        P = sps.csr_matrix((ew, (ep, ex)), shape=(npl, len(regs)))
        V = np.asarray((W @ P).todense()) if regs else np.zeros((K, 0))
        Pc = sps.csr_matrix((ec, (ep, ex)), shape=(npl, len(regs)))
        Vc = np.asarray((W @ Pc).todense()) if regs else np.zeros((K, 0))
        unc = np.asarray((W @ sps.csr_matrix((uw, (up, ur)), shape=(npl, R))).todense())
        both = np.asarray((W @ sps.csr_matrix((bw, (bp, br)), shape=(npl, R))).todense())
        unres = np.zeros((K, R))
        lp = ct.label_post or {}
        col, cols, colc = {}, [], []

        def hap_col(r, pid, h):
            c = col.get((r, pid, h))
            if c is None:
                c = col[(r, pid, h)] = len(cols)
                cols.append(np.zeros(K))
                colc.append(np.zeros(K))
            return c
        # q and q_covered take the same split over caller indices: the side-coded label
        # posterior is the same factor in every configuration of the window
        for g, (r, pid, mode, val) in enumerate(regs):
            v, vc = V[:, g], Vc[:, g]
            if mode == 0:
                c = hap_col(r, pid, val)
                cols[c] += v
                colc[c] += vc
            elif mode == 1:                         # side-coded: index 0 holds side val w.p. p0
                p1 = np.asarray(lp.get(pid, np.full(K, 0.5)), float)
                p0 = p1 if val == 0 else 1.0 - p1
                c0, c1 = hap_col(r, pid, 0), hap_col(r, pid, 1)
                cols[c0] += v * p0
                cols[c1] += v * (1.0 - p0)
                colc[c0] += vc * p0
                colc[c1] += vc * (1.0 - p0)
                unres[:, r] += v * ((p0 > 0.0) & (p0 < 1.0))
            else:
                c0, c1 = hap_col(r, pid, 0), hap_col(r, pid, 1)
                cols[c0] += 0.5 * v
                cols[c1] += 0.5 * v
                colc[c0] += 0.5 * vc
                colc[c1] += 0.5 * vc
                unres[:, r] += v
        cl = sorted(col, key=lambda t: (self.rank.get(t[1], 1 << 30), t[1], t[2], t[0]))
        car, cidx = [], {}
        for _, pid, h in cl:
            if (pid, h) not in cidx:
                cidx[(pid, h)] = len(car)
                car.append((pid, h))
        Q = np.stack([cols[col[t]] for t in cl], axis=1) if cl else np.zeros((K, 0))
        Qc = np.stack([colc[col[t]] for t in cl], axis=1) if cl else np.zeros((K, 0))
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
            q=Q, uncovered=unc, unresolved=unres, uncovered_both=both, q_covered=Qc,
            diagnostics=dict(configs=self.nk, plans=npl, chain=ct.chain, degree=ct.degree,
                             vectorized=bool(self.fast),
                             per_configuration=int(self.slow.sum()) if self.fast else
                             self.nk,
                             uncalled=sorted(self.uncalled), side_coded=sorted(self.side),
                             segments=self.segments is not None))

    # ---- kinship ----------------------------------------------------------------------------
    def _incidence(self, weights):
        """(U, U) sum over configurations i of weights[i] times the IBD allele-pair counts
        between units (members, then roles), averaged over parent orders: B B^T with B the
        stacked unit-by-class incidences scaled by sqrt(weight)."""
        R = len(self.roles)
        E = len(self.entities)
        U = E + R
        rows, cols, vals = [], [], []
        off = 0
        weights = np.asarray(weights, float)
        if self.fast:
            f = np.flatnonzero(~self.slow & (weights > 0))
            if f.size:
                es = np.array([[self.base[e], self.base[e] + 1] for e in self.entities],
                              np.int64).reshape(-1) if E else np.zeros(0, np.int64)
                width = self.n[f] + R
                o = off + np.r_[0, np.cumsum(width)[:-1]]
                ec = self.C[f][:, es] + o[:, None]                          # (F, 2E)
                rc = self.RC[f]
                rc = np.where(rc >= 0, rc, self.n[f][:, None] + np.arange(R)) + o[:, None]
                sq = np.sqrt(weights[f])[:, None]
                rows.append(np.broadcast_to(np.r_[np.repeat(np.arange(E), 2), E + np.arange(R)],
                                            (f.size, 2 * E + R)).ravel())
                cols.append(np.concatenate([ec, rc], axis=1).ravel())
                vals.append(np.broadcast_to(sq, (f.size, 2 * E + R)).ravel())
                off += int(width.sum())
            slow = np.flatnonzero(self.slow & (weights > 0))
        else:
            slow = np.flatnonzero(weights > 0)
        for i in slow.tolist():
            key = self.key(i)
            for om, rr, cc in key.incidence(R):
                rows.append(rr)
                cols.append(cc + off)
                vals.append(np.full(rr.size, np.sqrt(weights[i] * om)))
                off += key.n + R
        if not rows:
            return np.zeros((U, U))
        B = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(U, off))
        return np.asarray((B @ B.T).todense())

    def kinship(self, sites=False):
        ct = self.ct
        K = self.pos.size
        R = len(self.roles)
        E = len(self.entities)
        U = E + R
        coef = np.zeros(K)                          # trapezoid weight of each site
        length = 0.0
        for a, b in zip(self.s0.tolist(), self.s1.tolist()):
            d = np.diff(self.pos[a:b + 1])
            coef[a:b] += 0.5 * d
            coef[a + 1:b + 1] += 0.5 * d
            length += float(self.pos[b] - self.pos[a])
        I = self._incidence(self.W.T @ coef)
        S = None
        if sites:
            S = np.zeros((K, U, U))
            Wd = self.W.tocsr()
            for k in range(K):
                S[k] = self._incidence(np.asarray(Wd[k].todense()).ravel())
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
    uncovered_both  (K, R) per site, P(the role's class and its partner's both have no
                    carrier), the partner being the same proband's allele of the same kind from
                    the other parent (role ^ 2); equal for the two partners.  With `uncovered`
                    it gives the distribution of the number of covered untransmitted alleles
                    summed over the parents, which is known where the parental sides are not
                    (a sibling IBD1 with the proband covers exactly one of them).  None in maps
                    made before it was added
    q_covered       (K, C) per site, P(the carrier haplotype is the designated carrier of the
                    role's class AND the class of the role's partner of the other kind (role ^ 1:
                    the same parent's untransmitted allele, for a transmitted role) has a
                    carrier): the joint posterior, not q times the partner's coverage.  On a
                    full-sibling IBD1 stretch with the parental side unresolved, the haplotype
                    the proband shares with the sibling has q 1/2 but q_covered 0 (its parent's
                    other allele is carried by nobody), the unshared one q 1/2 and q_covered
                    1/2 per side.  None in maps made before it was added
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
    uncovered_both: np.ndarray = None
    q_covered: np.ndarray = None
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

    def only_pairs(self, pairs):
        """The map restricted to the roles of the pairs at indices `pairs` (their own numbering
        is kept in `role_pair`)."""
        keep = np.isin(self.role_pair, np.asarray(list(pairs), np.int64))
        new = np.full(keep.size, -1, np.int64)
        new[keep] = np.arange(int(keep.sum()))
        cols = np.flatnonzero(keep[self.col_role])
        used = np.unique(self.col_carrier[cols])
        hmap = np.full(self.carrier_person.size, -1, np.int64)
        hmap[used] = np.arange(used.size)
        from dataclasses import replace
        return replace(self, role_pair=self.role_pair[keep],
                       role_proband=self.role_proband[keep],
                       role_parent=self.role_parent[keep],
                       role_transmitted=self.role_transmitted[keep],
                       carrier_person=self.carrier_person[used],
                       carrier_hap=self.carrier_hap[used],
                       col_role=new[self.col_role[cols]], col_carrier=hmap[self.col_carrier[cols]],
                       q=self.q[:, cols], uncovered=self.uncovered[:, keep],
                       unresolved=self.unresolved[:, keep],
                       uncovered_both=None if self.uncovered_both is None else
                       self.uncovered_both[:, keep],
                       q_covered=None if self.q_covered is None else self.q_covered[:, cols],
                       _by=None)

    def compact(self, tol=1e-12):
        """The same map on fewer sites: an interior site of an interval is dropped when every
        value there (`q`, `uncovered`, `unresolved`, `uncovered_both`, `q_covered`) is within `tol` of the linear interpolation
        between the kept sites around it, so `interp` gives the same values up to `tol` (an
        interval's first and last sites are kept).  With exact segments most knots go."""
        V = np.concatenate([self.q, self.uncovered, self.unresolved] +
                           ([] if self.uncovered_both is None else [self.uncovered_both]) +
                           ([] if self.q_covered is None else [self.q_covered]), axis=1)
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
                       uncovered_both=None if self.uncovered_both is None else
                       self.uncovered_both[keep],
                       q_covered=None if self.q_covered is None else self.q_covered[keep],
                       diagnostics=dict(self.diagnostics, sites_dropped=int((~keep).sum())),
                       _by=None)

    def untransmitted_covered(self, proband, pair=None, x=None):
        """Distribution of the number of the proband's two untransmitted alleles (one per
        parent) that have a carrier: (K, 3) P(0), P(1), P(2) at the sites, or (m, 3) at
        positions x (0 outside the map).  Identified where the parental sides are not: with
        a sibling IBD1 with the proband exactly one is covered, whichever parent it is."""
        if self.uncovered_both is None:
            raise ValueError('this carrier map was made before uncovered_both: read it again '
                             '(read_ibd / read_carriers)')
        r0, r1 = self.roles_of(proband, pair)[1::2]
        p0 = self.uncovered_both[:, r0]
        p2 = 1.0 - self.uncovered[:, r0] - self.uncovered[:, r1] + p0
        out = np.stack([p0, 1.0 - p0 - p2, p2], axis=1)
        return out if x is None else self.interp(out, x)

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
    site            (K, U, U) per site, the posterior mean number of IBD allele pairs (with
                    `read_ibd(kinship_sites=True)`; None otherwise)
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
             kinship=True, compact=True, kinship_sites=False, fast=True, carrier_pairs=None):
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
              (`CarrierMap.compact`; the kinship always uses every site)
    kinship_sites  also keep the kinship per site (`WindowKinship.site`, (K, U, U))
    fast      the vectorized path where it applies (`_Reader`); False reads configuration by
              configuration (the reference; the same results)
    carrier_pairs  indices into `pairs` of the pairs whose roles go into the carrier map
              (default all).  A mate pair that is a target of its relatives' windows (design
              2.4) is also traced in its own window; reading its carriers there only
              (`carrier_pairs=[0]` with `couple_pairs`, whose first pair is the couple) keeps one
              carrier map per pair, while the kinship still covers every pair"""
    rd = _Reader(ct, pairs, segments=segments, order=order, entities=entities, fast=fast)
    cm = None
    if carriers:
        cm = rd.carriers()
        if carrier_pairs is not None:
            cm = cm.only_pairs(carrier_pairs)
        if compact:
            cm = cm.compact()
    return cm, (rd.kinship(kinship_sites) if kinship else None)


def read_carriers(ct, pairs, **kw):
    """`read_ibd`'s `CarrierMap` alone."""
    return read_ibd(ct, pairs, kinship=False, **kw)[0]


def window_kinship(ct, pairs, **kw):
    """`read_ibd`'s `WindowKinship` alone."""
    return read_ibd(ct, pairs, carriers=False, **kw)[1]


def node_index(ids):
    """{id: graph node} of `ids` (one str per node, distinct), for `couple_pairs(nodes=...)`:
    build it once per cohort."""
    ids = np.asarray(ids).astype(str)
    out = {s: v for v, s in enumerate(ids.tolist())}
    if len(out) != ids.size:
        raise ValueError('ids must be distinct')
    return out


def couple_pairs(fam, couple, ct, ids=None, *, extra=True, window=None, nodes=None):
    """The mate pairs of a couple's `ChromTrace` for `read_ibd`: the couple with its genotyped
    children among the members, then (with `extra`) every other couple of `fam` with a
    genotyped child among the members whose parents are each a member of the configurations
    or outside the window (`window`: the couple's `couple_window` at the trace's degree,
    default recomputed).  A couple with a latent parent in the window that is not a target is
    left out: make her a target (`trace_couple(extra_targets=...)`) to report it (design 2.4).
    `nodes`: `node_index(ids)`, built once per cohort (default built here).  Only the couples
    of the members' genotyped children are visited, in couple order."""
    from ._window import couple_window
    if ids is None:
        lb = getattr(fam, 'labels', None)
        ids = np.asarray(lb).astype(str) if lb is not None else \
            np.arange(fam.n_nodes).astype(str)
    tbl = getattr(ct, '_cfg_table', None)
    if tbl is not None and tbl.n_cfg > 0:
        obs_set = {pid for pid, kd in zip(tbl.obs_ids, tbl.obs_kind[0].tolist()) if kd >= 0}
        tgt_set = {pid for pid, a in zip(tbl.tgt_ids, tbl.tgt_a[0].tolist()) if a >= 0}
    else:
        cs = parse_config(ct.keys[0])
        obs_set = set(cs.obs)
        tgt_set = set(cs.targets)
    members = obs_set | tgt_set
    cp = fam.couples()
    gen = np.asarray(fam.genotyped, bool)

    def pair(c, strict):
        M, F = int(cp.mother[c]), int(cp.father[c])
        kids = cp.children_of(c)
        pr = tuple(str(ids[v]) for v in kids[gen[kids]].tolist() if str(ids[v]) in obs_set)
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
        # a couple yields a pair only with a genotyped child among the members: the couples of
        # the members' genotyped nodes, in couple order, are every candidate
        if nodes is None:
            nodes = node_index(ids)
        ob = np.array([v for pid in obs_set for v in ([nodes[pid]] if pid in nodes else [])],
                      np.int64)
        cand = np.unique(cp.of_node[ob[gen[ob]]]) if ob.size else np.zeros(0, np.int64)
        for c in cand[(cand >= 0) & (cand != int(couple))].tolist():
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
    nodes = np.asarray(window['nodes']).astype(np.int64)
    gen = np.asarray(window['genotyped'], bool)
    cp = fam.couples()
    fgen = np.asarray(fam.genotyped, bool)
    # the couples with a genotyped child in the window: those of the window's genotyped nodes
    cand = np.unique(cp.of_node[nodes[fgen[nodes]]])
    cand = cand[(cand >= 0) & (cand != int(couple))]
    par = np.concatenate([cp.mother[cand], cp.father[cand]])
    out = np.unique(par[np.isin(par, nodes[~gen])])
    out = out[~np.isin(out, [int(cp.mother[int(couple)]), int(cp.father[int(couple)])])]
    return out.astype(np.int64)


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
