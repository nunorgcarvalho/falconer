r"""The observation track of stage B (TM-2; design `descent_design.md` 3.2 and 3.4): the
pairwise IBD summary of a window's genotyped people along one chromosome, from their segments.

The observed partition is piecewise constant and changes at **breakpoints**, the ends of the
segments between genotyped people.  `Track` holds the intervals between breakpoints, the pair
codes of each (`PairObservation` order of the compiled pedigree) and, between consecutive
intervals, a transition:
  * a **point** at a breakpoint: exactly one event (a crossover, a label switch) happens there,
    weighted by its local rate;
  * a **window** $[a, b]$: breakpoints closer than the tolerance `tol_cm` are merged (design
    3.4); the observation inside is ignored and up to `kmax` events may happen in it, each with
    its Haldane probability over the window.  A window may also join two equal observations
    (a blip shorter than the tolerance), and then no event is allowed too.

Pair codes from segments (the compiled pedigree's conventions; a segment's haplotype index $h$
is label $h$, label 0 being "haplotype 1"):
  * both labeled: the bits $e_{xy}$ of the active segments, code
    $e_{00}+2e_{01}+4e_{10}+8e_{11}$;
  * one labeled ($a$): $c_0+3c_1$, $c_x$ the number of $b$'s alleles sharing with $a$'s
    haplotype $x$ (distinct haplotypes of $b$, or segments when $b$'s are unknown);
  * neither: the IBD count, the largest one-to-one matching of the active haplotype pairs for
    phased segments, or the sum of `ibd_type` (1 or 2) for unphased ones, at most 2.
A point where no pair's code changes is not a transition: the intervals on both sides are
merged (`build_track`), else the chain would need exactly one event there (a crossover or label
switch that does not change the observation), restart, and change log Z.
Segment ends within `edge_cm` (default 0.001 cM) of the chromosome's ends are moved to them:
segment callers report a segment as far as the first or last marker, and the map may run a
little beyond, which would leave a sliver where nobody shares, which no pedigree with a
parent-child pair can explain.  Keep it small: a larger value moves real segment ends near a
chromosome end and creates such contradictions instead.
A pair may be left **unconstrained** (code -1; `unconstrained`): any state matches it.  This is
for a pair whose sharing comes through a path outside the window (open design point T6), so that
the pair is excluded rather than whole intervals dropped (`run_chain`).
`Track.manual` builds a track from given intervals (tests, and the prototype's loci).
"""
from dataclasses import dataclass

import numpy as np

__all__ = ['Track', 'build_track', 'unconstrained_mask', 'POINT', 'WINDOW', 'RESTART']

POINT, WINDOW, RESTART = 0, 1, 2


@dataclass
class Track:
    """One chromosome's observation track (module notes).

    chrom    chromosome name
    length   sex-averaged length (cM)
    start, end   (J,) interval bounds (cM)
    codes    (J, n_pairs) int8 pair codes of each interval
    kind     (J-1,) POINT, WINDOW or RESTART: the transition from interval j to j+1 (RESTART:
             intervals between them were dropped as impossible, `drop`)
    lo, hi   (J-1,) its position (lo == hi for a point)
    kmax     (J-1,) most events in a window (-1: no limit, exact)
    n_active (J,) active segments per interval (to choose the start)
    tol_cm   the merging tolerance used"""
    chrom: str
    length: float
    start: np.ndarray
    end: np.ndarray
    codes: np.ndarray
    kind: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    kmax: np.ndarray
    n_active: np.ndarray
    tol_cm: float = 0.0

    @property
    def J(self):
        return int(self.start.size)

    def drop(self, bad):
        """The track without the intervals marked in `bad` ((J,) bool), and the dropped spans
        [(lo, hi)].  Where kept intervals are separated by dropped ones, the transition becomes
        a RESTART over the gap (from the end of the one to the start of the other)."""
        bad = np.asarray(bad, bool)
        keep = np.flatnonzero(~bad)
        if keep.size == 0:
            raise ValueError('every interval dropped')
        spans = []
        j = 0
        while j < self.J:
            if bad[j]:
                i = j
                while j < self.J and bad[j]:
                    j += 1
                spans.append((float(self.start[i]), float(self.end[j - 1])))
            else:
                j += 1
        kind, lo, hi, km = [], [], [], []
        for a, b in zip(keep[:-1], keep[1:]):
            if b == a + 1:
                kind.append(self.kind[a]), lo.append(self.lo[a]), hi.append(self.hi[a])
                km.append(self.kmax[a])
            else:
                kind.append(RESTART), lo.append(self.end[a]), hi.append(self.start[b])
                km.append(-1)
        tr = Track(self.chrom, self.length, self.start[keep], self.end[keep], self.codes[keep],
                   np.array(kind, np.int8), np.array(lo, float), np.array(hi, float),
                   np.array(km, np.int64), self.n_active[keep], self.tol_cm)
        return tr, spans

    @classmethod
    def manual(cls, chrom, starts, ends, codes, kind=None, kmax=None, n_active=None):
        """A track from intervals [starts, ends] and their codes; transitions between them are
        points when an interval ends where the next starts, else windows (default kmax -1)."""
        st = np.asarray(starts, float)
        en = np.asarray(ends, float)
        J = st.size
        lo, hi = en[:-1].copy(), st[1:].copy()
        if kind is None:
            kind = np.where(hi > lo, WINDOW, POINT)
        kind = np.asarray(kind, np.int8)
        km = np.full(max(J - 1, 0), -1, np.int64) if kmax is None else \
            np.broadcast_to(np.asarray(kmax, np.int64), (max(J - 1, 0),)).copy()
        na = np.zeros(J, np.int64) if n_active is None else np.asarray(n_active, np.int64)
        return cls(str(chrom), float(en[-1]), st, en, np.asarray(codes, np.int8).reshape(J, -1),
                   kind, lo, hi, km, na)


def _codes_for_pair(kind, s, e, ha, hb, ty, mids):
    """(J,) codes of one pair at the interval midpoints `mids`."""
    act = (s[:, None] <= mids[None, :]) & (mids[None, :] < e[:, None])      # (n_seg, J)
    J = mids.size
    if kind == 0:
        if (ha < 0).any() or (hb < 0).any():
            raise ValueError('labeled people need phased segments (haplotype indices)')
        bit = (1 << (2 * ha + hb)).astype(np.int64)
        out = np.zeros(J, np.int64)
        for q in range(s.size):
            out |= np.where(act[q], bit[q], 0)
        return out
    if kind in (1, 2):
        hx, hy = (ha, hb) if kind == 1 else (hb, ha)       # x: the labeled person
        if (hx < 0).any():
            raise ValueError('labeled people need phased segments (haplotype indices)')
        c = np.zeros((2, J), np.int64)
        for x in (0, 1):
            m = hx == x
            if not m.any():
                continue
            if (hy[m] >= 0).all():
                for y in (0, 1):
                    c[x] += (act[m & (hy == y)].any(axis=0)).astype(np.int64)
            else:
                c[x] += (act[m] * ty[m][:, None]).sum(axis=0)
        c = np.minimum(c, 2)
        return c[0] + 3 * c[1]
    if (ha >= 0).all() and (hb >= 0).all():
        e_ = np.zeros((2, 2, J), bool)
        for q in range(s.size):
            e_[ha[q], hb[q]] |= act[q]
        two = (e_[0, 0] & e_[1, 1]) | (e_[0, 1] & e_[1, 0])
        return np.where(two, 2, e_.reshape(4, J).any(axis=0).astype(np.int64))
    return np.minimum(2, (act * ty[:, None]).sum(axis=0))


def build_track(sp, ids, segments, chrom, length, tol_cm=0.0, kmax=2, edge_cm=1e-3,
                unconstrained=None):
    """The `Track` of a chromosome (module notes).

    sp        `StateSpace` of the window (its observed people and pair order)
    ids       person id (str) of each observed person, in `cp.observed` order
    segments  a `falconer.ped_impute.segments.SegmentIndex`
    chrom     chromosome name (as in `segments.chroms`)
    length    the chromosome's sex-averaged length (cM)
    tol_cm    breakpoints closer than this are merged into a window
    kmax      most events in a merged window
    edge_cm   segment ends this close to 0 or `length` are moved there
    unconstrained  pairs left unconstrained (code -1 on the whole chromosome): a (n_pairs,) bool
              mask, or pairs of person ids (any order); their segments add no breakpoints"""
    chrom = str(chrom)
    L = float(length)
    cc = np.flatnonzero(np.asarray(segments.chroms).astype(str) == chrom)
    code = int(cc[0]) if cc.size else -1
    free = unconstrained_mask(sp, ids, unconstrained)
    per = []
    for p in range(sp.n_pairs):
        a, b = int(sp.pair_a[p]), int(sp.pair_b[p])
        if code < 0 or free[p]:
            continue
        ps = segments.pair(ids[a], ids[b])
        m = ps.chrom == code
        if not m.any():
            continue
        s, e = np.clip(ps.start[m], 0, L), np.clip(ps.end[m], 0, L)
        s = np.where(s < edge_cm, 0.0, s)
        e = np.where(e > L - edge_cm, L, e)
        ok = e > s
        if not ok.any():
            continue
        sl = segments._slice(str(ids[a]), str(ids[b]))
        ty = np.ones(int(m.sum()), np.int64)
        if sl is not None:
            ty = segments._t[sl[0]:sl[1]][m].astype(np.int64)
        per.append((p, s[ok], e[ok], ps.hap_x[m][ok].astype(np.int64),
                    ps.hap_y[m][ok].astype(np.int64), ty[ok]))
    ends = np.concatenate([np.r_[q[1], q[2]] for q in per]) if per else np.zeros(0)
    bp = np.unique(ends[(ends > 0) & (ends < L)])
    # clusters of breakpoints closer than the tolerance
    groups = []
    for x in bp.tolist():
        if groups and x - groups[-1][-1] < tol_cm:
            groups[-1].append(x)
        else:
            groups.append([x])
    lo = np.array([g[0] for g in groups], float)
    hi = np.array([g[-1] for g in groups], float)
    kind = np.array([POINT if len(g) == 1 else WINDOW for g in groups], np.int8)
    km = np.array([-1 if len(g) == 1 else min(int(kmax), len(g)) for g in groups], np.int64)
    st = np.r_[0.0, hi]
    en = np.r_[lo, L]
    mids = 0.5 * (st + en)
    J = st.size
    codes = np.zeros((J, sp.n_pairs), np.int8)
    nact = np.zeros(J, np.int64)
    for p, s, e, ha, hb, ty in per:
        codes[:, p] = _codes_for_pair(int(sp.pair_kind[p]), s, e, ha, hb, ty, mids)
        nact += ((s[:, None] <= mids[None, :]) & (mids[None, :] < e[:, None])).sum(axis=0)
    codes[:, free] = -1
    # a point between two intervals with equal codes is no transition (a segment split in two
    # abutting pieces, a phase split, a haplotype switch of a pair whose bit is not tracked):
    # merge them, or the chain would force exactly one event there
    if J > 1:
        same = (kind == POINT) & (codes[:-1] == codes[1:]).all(axis=1)
        if same.any():
            first = np.r_[True, ~same]                      # intervals that start a merged one
            gid = np.cumsum(first) - 1
            G = int(gid[-1]) + 1
            fi = np.flatnonzero(first)
            la = np.r_[fi[1:] - 1, J - 1]
            na = np.zeros(G, np.int64)
            np.maximum.at(na, gid, nact)
            kk = ~same                                      # transitions that remain
            st, en, codes, nact = st[fi], en[la], codes[fi], na
            kind, lo, hi, km = kind[kk], lo[kk], hi[kk], km[kk]
    return Track(chrom, L, st, en, codes, kind, lo, hi, km, nact, float(tol_cm))


def unconstrained_mask(sp, ids, unconstrained):
    """(n_pairs,) bool from `build_track`'s `unconstrained` argument."""
    if unconstrained is None:
        return np.zeros(sp.n_pairs, bool)
    u = np.asarray(unconstrained) if not isinstance(unconstrained, (set, frozenset)) else None
    if u is not None and u.dtype == bool:
        if u.shape != (sp.n_pairs,):
            raise ValueError('unconstrained mask must have one entry per pair')
        return u.copy()
    want = {frozenset((str(x), str(y))) for x, y in unconstrained}
    return np.array([frozenset((str(ids[int(sp.pair_a[p])]), str(ids[int(sp.pair_b[p])]))) in want
                     for p in range(sp.n_pairs)], bool)


def people_with_segments(sp, ids, segments, chrom):
    """(n_O,) bool: observed people with a segment on `chrom` with another observed person."""
    chrom = str(chrom)
    cc = np.flatnonzero(np.asarray(segments.chroms).astype(str) == chrom)
    out = np.zeros(len(ids), bool)
    if not cc.size:
        return out
    for p in range(sp.n_pairs):
        a, b = int(sp.pair_a[p]), int(sp.pair_b[p])
        ps = segments.pair(ids[a], ids[b])
        if (ps.chrom == cc[0]).any():
            out[a] = out[b] = True
    return out
