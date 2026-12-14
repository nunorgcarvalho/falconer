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

**Masked regions** (design `J3_soft_evidence_design.md` section 11; `RegionMask`).  Regions where
the caller's output is mostly artifacts (around centromeres and gaps of the genetic map) are
unobserved, with the same mask the caller of the pipeline (pedImpute, the kinship pipeline)
uses.  Segments are clipped at the mask's edges: an end inside a masked region (or on its edge)
is not a breakpoint, and the pair codes come from the unmasked genome only.  A masked region
between two intervals is a **masked** transition (`MASKED`) from the interval that ends at its
left edge to the one that starts at its right edge: the chain treats it as a merged window
(the observation inside ignored, a bounded number of events with their probabilities over the
region's length, `ChainOptions.mask_kmax`), or restarts on the far side when more events are
likely (counted apart from the restarts of contradictions).  A masked region at a chromosome's
end shortens the track instead (its first interval starts at the region's right edge, or its
last ends at the left edge).  `Track.masked_regions` lists every masked span on the chromosome.
"""
from dataclasses import dataclass

import numpy as np

__all__ = ['Track', 'build_track', 'unconstrained_mask', 'RegionMask', 'read_region_mask',
           'mask_calls',
           'POINT', 'WINDOW', 'RESTART', 'MASKED']

POINT, WINDOW, RESTART, MASKED = 0, 1, 2, 3


def _chrom_key(c):
    """A chromosome name compared without a leading 'chr' (so 'chr1' matches '1')."""
    c = str(c)
    return c[3:] if c.lower().startswith('chr') else c


class RegionMask:
    """Masked regions of the genome (module notes): genetic intervals per chromosome, in cM of
    the sex-averaged map the segments are on (the physical bounds are kept for reference).

    spans   {chromosome: [(start cM, end cM)]}; bp optional {chromosome: [(start, end)]}
    Overlapping or abutting spans of a chromosome are merged.  Chromosome names match with or
    without a leading 'chr'."""

    def __init__(self, spans, bp=None, source=None):
        self._cm = {}
        for c, xs in (spans or {}).items():
            iv = sorted((float(a), float(b)) for a, b in xs if float(b) > float(a))
            out = []
            for a, b in iv:
                if out and a <= out[-1][1]:
                    out[-1] = (out[-1][0], max(out[-1][1], b))
                else:
                    out.append((a, b))
            self._cm[_chrom_key(c)] = out
        self.bp = {_chrom_key(c): list(v) for c, v in (bp or {}).items()}
        self.source = source

    @classmethod
    def from_table(cls, chrom, start_cm, end_cm, start_bp=None, end_bp=None, source=None):
        """From columns (arrays of equal length)."""
        spans, bp = {}, {}
        ch = np.asarray(chrom).astype(str)
        a, b = np.asarray(start_cm, float), np.asarray(end_cm, float)
        for i in range(ch.size):
            spans.setdefault(ch[i], []).append((a[i], b[i]))
            if start_bp is not None:
                bp.setdefault(ch[i], []).append((int(start_bp[i]), int(end_bp[i])))
        return cls(spans, bp, source)

    @property
    def chroms(self):
        return sorted(self._cm)

    def spans(self, chrom):
        """[(start cM, end cM)] of a chromosome, sorted and merged ([] if none)."""
        return list(self._cm.get(_chrom_key(chrom), []))

    def length_cm(self, chrom=None):
        cs = self._cm if chrom is None else {_chrom_key(chrom): self.spans(chrom)}
        return float(sum(b - a for v in cs.values() for a, b in v))

    def contains(self, chrom, x):
        """(n,) bool: positions `x` (cM) inside a span of `chrom` (closed)."""
        x = np.asarray(x, float)
        sp = self.spans(chrom)
        if not sp:
            return np.zeros(x.shape, bool)
        lo = np.array([a for a, _ in sp])
        hi = np.array([b for _, b in sp])
        i = np.searchsorted(lo, x, side='right') - 1
        ii = np.clip(i, 0, lo.size - 1)
        return (i >= 0) & (x <= hi[ii])


def mask_calls(table, mask):
    """The rows of a segments table (dict of arrays with 'chrom', and 'start_bp'/'end_bp' or
    'start_cm'/'end_cm'; the id1/id2 table a `SegmentIndex` is built from) whose midpoint does
    not lie in a region of `mask` (a `RegionMask`): the pipeline's rule for the mask.  With bp
    columns and bp bounds in the mask the midpoint is physical (BED-style regions, [start,
    end)), which also drops calls in regions with no genetic length (gaps of the map); else
    it is the cM midpoint.  Returns (table, number of rows dropped)."""
    ch = np.asarray(table['chrom']).astype(str)
    keep = np.ones(ch.size, bool)
    use_bp = 'start_bp' in table and 'end_bp' in table and bool(mask.bp)
    if use_bp:
        mid = 0.5 * (np.asarray(table['start_bp'], float) + np.asarray(table['end_bp'], float))
    else:
        mid = 0.5 * (np.asarray(table['start_cm'], float) + np.asarray(table['end_cm'], float))
    for c in np.unique(ch).tolist():
        sel = np.flatnonzero(ch == c)
        if use_bp:
            for a, b in mask.bp.get(_chrom_key(c), []):
                keep[sel[(mid[sel] >= a) & (mid[sel] < b)]] = False
        else:
            keep[sel[mask.contains(c, mid[sel])]] = False
    out = {k: (np.asarray(v)[keep] if np.ndim(v) and len(v) == ch.size else v)
           for k, v in table.items()}
    return out, int((~keep).sum())


def read_region_mask(path):
    """A `RegionMask` from a BED-like text file: lines starting with '#' are comments; then
    either a header line naming the columns or none.  With a header, the columns are found by
    name: the chromosome ('chrom', 'chr', '#chrom'), the cM bounds (names with 'cm' and
    'start' or 'end'), the bp bounds (the other 'start' and 'end' columns).  Without one, the
    columns are chromosome, start bp, end bp, start cM, end cM.  Whitespace or tab separated;
    further columns are ignored."""
    rows, header = [], None
    with open(path) as f:
        for line in f:
            t = line.strip()
            if not t:
                continue
            parts = t.split()
            if t.startswith('#'):
                # a comment naming the columns ('# Columns: chr start_bp ...'): the last one
                # before the data, labels ending in ':' left out
                low = [x.lstrip('#').lower() for x in parts]
                low = [x for x in low if x and not x.endswith(':')]
                if not rows and any(x in ('chrom', 'chr', 'chromosome') for x in low) and \
                        any('cm' in x and 'start' in x for x in low) and \
                        any('cm' in x and 'end' in x for x in low):
                    header = low
                continue
            if header is None and not rows:
                try:
                    float(parts[1])
                except (ValueError, IndexError):
                    header = [x.lower() for x in parts]
                    continue
            rows.append(parts)
    if not rows:
        return RegionMask({}, source=str(path))
    if header is None:
        ic, isb, ieb, isc, iec = 0, 1, 2, 3, 4
    else:
        def find(pred, what):
            for i, x in enumerate(header):
                if pred(x):
                    return i
            raise ValueError('%s: no %s column in the header %s' % (path, what, header))
        ic = find(lambda x: x in ('chrom', 'chr', 'chromosome'), 'chromosome')
        isc = find(lambda x: 'cm' in x and 'start' in x, 'start cM')
        iec = find(lambda x: 'cm' in x and 'end' in x, 'end cM')
        try:
            isb = find(lambda x: 'start' in x and 'cm' not in x, 'start bp')
            ieb = find(lambda x: 'end' in x and 'cm' not in x, 'end bp')
        except ValueError:
            isb = ieb = None
    col = lambda i: [r[i] for r in rows]  # noqa: E731
    return RegionMask.from_table(col(ic), np.array(col(isc), float), np.array(col(iec), float),
                                 None if isb is None else np.array(col(isb), float).astype(np.int64),
                                 None if ieb is None else np.array(col(ieb), float).astype(np.int64),
                                 source=str(path))


def region_spans(masked_regions, chrom, length, edge_cm=1e-3):
    """[(lo, hi)] masked spans of one chromosome from `build_track`'s `masked_regions` (a
    `RegionMask`, a {chrom: spans} dict, or a list of spans), clipped to [0, length], merged,
    and with bounds within `edge_cm` of the chromosome's ends moved to them."""
    if masked_regions is None:
        return []
    if isinstance(masked_regions, RegionMask):
        xs = masked_regions.spans(chrom)
    elif isinstance(masked_regions, dict):
        xs = RegionMask(masked_regions).spans(chrom)
    else:
        xs = RegionMask({chrom: list(masked_regions)}).spans(chrom)
    L = float(length)
    out = []
    for a, b in xs:
        a, b = max(0.0, float(a)), min(L, float(b))
        a = 0.0 if a < edge_cm else a
        b = L if b > L - edge_cm else b
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _clip_pieces(s, e, hx, hy, ty, mreg, min_cm):
    """Segments split at the masked spans `mreg` into their pieces outside them; a piece a
    span cut off (an end on a span's edge) shorter than `min_cm` is dropped."""
    out = []
    for q in range(s.size):
        x0, x1 = float(s[q]), float(e[q])
        cuts = [(a, b) for a, b in mreg if a < x1 and b > x0]
        if not cuts:
            out.append((x0, x1, q))
            continue
        cur = x0
        for a, b in cuts:
            if a > cur and (a - cur >= min_cm):
                out.append((cur, a, q))
            cur = max(cur, b)
        if x1 > cur and (x1 - cur >= min_cm):
            out.append((cur, x1, q))
    ix = np.array([o[2] for o in out], np.int64)
    return (np.array([o[0] for o in out], float), np.array([o[1] for o in out], float),
            hx[ix], hy[ix], ty[ix])


def _inside(spans, x):
    """(n,) bool: positions inside a span (closed)."""
    x = np.asarray(x, float)
    if not spans:
        return np.zeros(x.shape, bool)
    lo = np.array([a for a, _ in spans])
    hi = np.array([b for _, b in spans])
    i = np.searchsorted(lo, x, side='right') - 1
    ii = np.clip(i, 0, lo.size - 1)
    return (i >= 0) & (x <= hi[ii])


@dataclass
class Track:
    """One chromosome's observation track (module notes).

    chrom    chromosome name
    length   sex-averaged length (cM)
    start, end   (J,) interval bounds (cM)
    codes    (J, n_pairs) int8 pair codes of each interval
    kind     (J-1,) POINT, WINDOW, RESTART or MASKED: the transition from interval j to j+1
             (RESTART: intervals between them were dropped as impossible, `drop`; MASKED: a
             masked region, module notes)
    lo, hi   (J-1,) its position (lo == hi for a point)
    kmax     (J-1,) most events in a window (-1: no limit, exact)
    n_active (J,) active segments per interval (to choose the start)
    tol_cm   the merging tolerance used
    masked_regions  [(lo, hi)] the masked spans of the chromosome (cM), terminal ones included"""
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
    masked_regions: list = ()

    @property
    def J(self):
        return int(self.start.size)

    def drop(self, bad):
        """The track without the intervals marked in `bad` ((J,) bool), and the dropped spans
        [(lo, hi)] (a masked region between dropped intervals is not part of a span).  Where kept intervals are separated by dropped ones, the transition becomes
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
                # a run of dropped intervals that abut (a masked region between two of them
                # is not dropped genome: it ends the span)
                while j + 1 < self.J and bad[j + 1] and self.kind[j] != MASKED:
                    j += 1
                spans.append((float(self.start[i]), float(self.end[j])))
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
                   np.array(km, np.int64), self.n_active[keep], self.tol_cm,
                   list(self.masked_regions))
        return tr, spans

    def masked(self, masked_regions, edge_cm=1e-3):
        """This track with `masked_regions` (as `build_track`'s) applied: intervals clipped at
        the regions' edges, transitions inside them removed, and each region between two
        intervals a MASKED transition (tests and benches on tracks built from codes)."""
        mreg = region_spans(masked_regions, self.chrom, self.length, edge_cm)
        mreg = sorted(set(map(tuple, list(self.masked_regions) + mreg)))
        mreg = region_spans(mreg, self.chrom, self.length, edge_cm)
        if not mreg:
            return self
        pieces = []                                 # (start, end, original interval)
        for j in range(self.J):
            x0, x1 = float(self.start[j]), float(self.end[j])
            for a, b in mreg:
                if b <= x0 or a >= x1:
                    continue
                if a > x0:
                    pieces.append((x0, a, j))
                x0 = max(x0, b)
                if x0 >= x1:
                    break
            if x1 > x0:
                pieces.append((x0, x1, j))
        if not pieces:
            raise ValueError('every position of chromosome %s is masked' % self.chrom)
        kind, lo, hi, km = [], [], [], []
        for (s0, e0, u), (s1, e1, v) in zip(pieces[:-1], pieces[1:]):
            if e0 < s1:                              # a masked region between them
                kind.append(MASKED), lo.append(e0), hi.append(s1), km.append(-1)
            elif v == u + 1:
                kind.append(self.kind[u]), lo.append(self.lo[u]), hi.append(self.hi[u])
                km.append(self.kmax[u])
            else:
                kind.append(RESTART), lo.append(e0), hi.append(s1), km.append(-1)
        ix = np.array([q[2] for q in pieces], np.int64)
        return Track(self.chrom, self.length, np.array([q[0] for q in pieces]),
                     np.array([q[1] for q in pieces]), self.codes[ix],
                     np.array(kind, np.int8), np.array(lo, float), np.array(hi, float),
                     np.array(km, np.int64), self.n_active[ix], self.tol_cm, mreg)

    @classmethod
    def manual(cls, chrom, starts, ends, codes, kind=None, kmax=None, n_active=None,
               masked_regions=()):
        """A track from intervals [starts, ends] and their codes; transitions between them are
        points when an interval ends where the next starts, else windows (default kmax -1);
        gaps that coincide with a span of `masked_regions` are masked transitions."""
        st = np.asarray(starts, float)
        en = np.asarray(ends, float)
        J = st.size
        lo, hi = en[:-1].copy(), st[1:].copy()
        mr = [(float(a), float(b)) for a, b in masked_regions]
        if kind is None:
            kind = np.where(hi > lo, WINDOW, POINT)
            for q in range(lo.size):
                if any(abs(lo[q] - a) < 1e-12 and abs(hi[q] - b) < 1e-12 for a, b in mr):
                    kind[q] = MASKED
        kind = np.asarray(kind, np.int8)
        km = np.full(max(J - 1, 0), -1, np.int64) if kmax is None else \
            np.broadcast_to(np.asarray(kmax, np.int64), (max(J - 1, 0),)).copy()
        na = np.zeros(J, np.int64) if n_active is None else np.asarray(n_active, np.int64)
        L = max([float(en[-1])] + [b for _, b in mr])
        return cls(str(chrom), L, st, en, np.asarray(codes, np.int8).reshape(J, -1),
                   kind, lo, hi, km, na, 0.0, mr)


def _codes_for_pair(kind, s, e, ha, hb, ty, mids):
    """(J,) codes of one pair at the interval midpoints `mids`."""
    act = (s[:, None] <= mids[None, :]) & (mids[None, :] < e[:, None])      # (n_seg, J)
    J = mids.size
    if kind == 0:
        if (ha < 0).any() or (hb < 0).any():
            raise ValueError('labeled people need phased segments (haplotype indices); '
                             "read unphased segments with labels='unphased'")
        bit = (1 << (2 * ha + hb)).astype(np.int64)
        out = np.zeros(J, np.int64)
        for q in range(s.size):
            out |= np.where(act[q], bit[q], 0)
        return out
    if kind in (1, 2):
        hx, hy = (ha, hb) if kind == 1 else (hb, ha)       # x: the labeled person
        if (hx < 0).any():
            raise ValueError('labeled people need phased segments (haplotype indices); '
                             "read unphased segments with labels='unphased'")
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
                unconstrained=None, masked_regions=None, mask_midpoint=True,
                mask_min_piece_cm=0.0):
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
              mask, or pairs of person ids (any order); their segments add no breakpoints
    masked_regions  regions where the calls are not observed (module notes): a `RegionMask`,
              {chrom: [(lo, hi)]} or [(lo, hi)] in cM; segment ends inside them (or on their
              edges) are no breakpoints, and each region between intervals is a MASKED
              transition.  Raises ValueError when the whole chromosome is masked
    mask_midpoint  with `masked_regions`: drop a segment whose midpoint lies in a masked region
              (the pipeline's rule for the mask, shared with pedImpute; it removes artifact
              calls that reach past a region's edges) before clipping the others; False: clip
              only
    mask_min_piece_cm  with `masked_regions`: after clipping, a piece of a call that a region
              cut off and that is shorter than this is dropped (an alternative to the midpoint
              rule that keeps the outside parts of long true segments; 0: none dropped)"""
    chrom = str(chrom)
    L = float(length)
    cc = np.flatnonzero(np.asarray(segments.chroms).astype(str) == chrom)
    code = int(cc[0]) if cc.size else -1
    free = unconstrained_mask(sp, ids, unconstrained)
    mreg = region_spans(masked_regions, chrom, L, edge_cm)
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
        if mask_midpoint and mreg:
            ok &= ~_inside(mreg, 0.5 * (np.asarray(ps.start[m], float) +
                                        np.asarray(ps.end[m], float)))
        if not ok.any():
            continue
        sl = segments._slice(str(ids[a]), str(ids[b]))
        ty = np.ones(int(m.sum()), np.int64)
        if sl is not None:
            ty = segments._t[sl[0]:sl[1]][m].astype(np.int64)
        s, e, hx, hy, ty = (s[ok], e[ok], ps.hap_x[m][ok].astype(np.int64),
                            ps.hap_y[m][ok].astype(np.int64), ty[ok])
        if mreg and mask_min_piece_cm > 0:
            s, e, hx, hy, ty = _clip_pieces(s, e, hx, hy, ty, mreg, float(mask_min_piece_cm))
            if not s.size:
                continue
        per.append((p, s, e, hx, hy, ty))
    t0 = mreg[0][1] if mreg and mreg[0][0] <= 0.0 else 0.0          # the track's ends
    t1 = mreg[-1][0] if mreg and mreg[-1][1] >= L else L
    if t1 <= t0:
        raise ValueError('every position of chromosome %s is masked' % chrom)
    inner = [(a, b) for a, b in mreg if a > 0.0 and b < L]
    ends = np.concatenate([np.r_[q[1], q[2]] for q in per]) if per else np.zeros(0)
    # segments are clipped at the masked regions: an end inside one (or on its edge) is
    # unobserved, not a breakpoint
    bp = np.unique(ends[(ends > t0) & (ends < t1) & ~_inside(mreg, ends)])
    # clusters of breakpoints closer than the tolerance (never across a masked region)
    region = np.searchsorted(np.array([a for a, _ in inner], float), bp) if inner else \
        np.zeros(bp.size, np.int64)
    groups = []
    for x, r in zip(bp.tolist(), region.tolist()):
        if groups and x - groups[-1][-1] < tol_cm and r == groups[-1][0]:
            groups[-1].append(x)
        else:
            groups.append([r, x])
    cuts = [(g[1], g[-1], POINT if len(g) == 2 else WINDOW,
             -1 if len(g) == 2 else min(int(kmax), len(g) - 1)) for g in groups]
    cuts += [(a, b, MASKED, -1) for a, b in inner]
    cuts.sort(key=lambda c: c[0])
    lo = np.array([c[0] for c in cuts], float)
    hi = np.array([c[1] for c in cuts], float)
    kind = np.array([c[2] for c in cuts], np.int8)
    km = np.array([c[3] for c in cuts], np.int64)
    st = np.r_[t0, hi]
    en = np.r_[lo, t1]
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
    return Track(chrom, L, st, en, codes, kind, lo, hi, km, nact, float(tol_cm), mreg)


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


def people_with_segments(sp, ids, segments, chrom, masked_regions=None, length=None,
                         mask_midpoint=True, unconstrained=None):
    """(n_O,) bool: observed people with a segment on `chrom` with another observed person
    (with `masked_regions`, and the chromosome's `length`: a segment that lies wholly inside
    masked regions, or with `mask_midpoint` whose midpoint does, does not count).  Segments of
    pairs left `unconstrained` (as `build_track`'s argument) do not count: the chain ignores
    them."""
    chrom = str(chrom)
    cc = np.flatnonzero(np.asarray(segments.chroms).astype(str) == chrom)
    out = np.zeros(len(ids), bool)
    if not cc.size:
        return out
    mreg = region_spans(masked_regions, chrom, length if length is not None else np.inf) \
        if masked_regions is not None else []
    free = unconstrained_mask(sp, ids, unconstrained)
    for p in range(sp.n_pairs):
        if free[p]:
            continue
        a, b = int(sp.pair_a[p]), int(sp.pair_b[p])
        ps = segments.pair(ids[a], ids[b])
        m = ps.chrom == cc[0]
        if not m.any():
            continue
        if mreg:
            s, e = np.asarray(ps.start[m], float), np.asarray(ps.end[m], float)
            # wholly masked: both ends in one span
            lo = np.array([x for x, _ in mreg])
            i = np.searchsorted(lo, s, side='right') - 1
            ii = np.clip(i, 0, lo.size - 1)
            hi = np.array([y for _, y in mreg])
            whole = (i >= 0) & (e <= hi[ii])
            if mask_midpoint:
                whole |= _inside(mreg, 0.5 * (s + e))
            if whole.all():
                continue
        out[a] = out[b] = True
    return out
