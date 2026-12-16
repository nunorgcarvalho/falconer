r"""IBD segments for pedImpute's segment-level evidence (design sections 2.3 and 3.6).

The layers 1 to 3 score pairs by their summaries (`pair_summary`).  Segment-level evidence
needs the segments themselves: where on the genome each pair shares, and, for phased input,
on which haplotype of each person.  This module holds them and the geometry the multi-way
terms (`multiway`) and the phased haplotype scores need.

`SegmentIndex(table)` indexes a `segments` table (schema section 6.1; for example from the
hap-IBD adapter) by unordered pair of people.  `pair(x, y)` returns the pair's segments seen
from x: chromosome, start and end in cM, and the haplotype of x and of y (0 or 1; -1 when
unphased).  `coverage(x, y)` is the union of the pair's segments over both haplotypes, as
sorted disjoint intervals.

Interval sets are tuples `(chrom, start, end)` of arrays, sorted by chromosome and start, and
disjoint once passed through `union`.  `union`, `intersect`, `length` work on them.

`summarize_pairs` derives the `segments` profile's pair statistics (ibd1, ibd2, n_seg_merged)
from haplotype segments, as popstatgensim's `pair_ibd_summary` does from exact ones, so that
segment input (hap-IBD) runs layers 1 to 3.

Phase.  A phased caller's haplotype index is arbitrary on each chromosome of each person
(statistical phasing knows no parent of origin) and switch errors flip it along the
chromosome.  popstatgensim's exact segments carry the true parent of origin (0 maternal, 1
paternal), which would be side evidence no real data have.  `randomize_phase` turns them into
what a phased caller would report: an independent flip per person and chromosome, and
optionally switch errors at a rate per cM, which split the segments they fall in.

`hap_scores` is PONDEROSA's haplotype score of a phased pair (task C3): the fraction of the
pair's sharing that lies on one haplotype of a person, chromosome by chromosome, for each
member of the pair.

The crude adapter (`CRUDE_ADAPTER`, a stopgap for real callers).  The likelihood library is
fitted on exact segments; on real hap-IBD calls parent-offspring pairs cover about 0.95 of the
genome in about twice the true number of regions (gaps after phase switches, truncated ends).
`summarize_pairs(table, genome_cm, **CRUDE_ADAPTER)` merges gaps under 5 cM and divides by
0.95 of the genome, which brings the statistics of close relatives back toward the library's.
It is a blunt correction (it inflates every pair's sharing alike and merges true gaps of
distant relatives); the caller model of `library` (fitted with `learn.fit_caller`) is the
proper one.

Public names: SegmentIndex, PairSegments, union, intersect, subtract, length, summarize_pairs,
randomize_phase, HapScores, hap_scores, CRUDE_ADAPTER.
"""
from collections import namedtuple
from dataclasses import dataclass

import numpy as np

__all__ = ['SegmentIndex', 'PairSegments', 'union', 'intersect', 'subtract', 'length',
           'summarize_pairs', 'randomize_phase', 'HapScores', 'hap_scores', 'CRUDE_ADAPTER']

#: The crude adapter for real calls (module notes): `summarize_pairs(..., **CRUDE_ADAPTER)`.
CRUDE_ADAPTER = {'merge_gap_cm': 5.0, 'genome_scale': 0.95}


# ---- interval sets -----------------------------------------------------------------------------

def _empty():
    return (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))


def union(chrom, start, end):
    """The union of intervals as sorted disjoint intervals `(chrom, start, end)` (touching
    intervals are merged)."""
    chrom = np.asarray(chrom, np.int64)
    start = np.asarray(start, float)
    end = np.asarray(end, float)
    if chrom.size == 0:
        return _empty()
    o = np.lexsort((start, chrom))
    c, s, e = chrom[o], start[o], end[o]
    # running maximum of the end within each chromosome
    out_c, out_s, out_e = [], [], []
    cc, cs, ce = c[0], s[0], e[0]
    for k in range(1, c.size):
        if c[k] == cc and s[k] <= ce:
            if e[k] > ce:
                ce = e[k]
        else:
            out_c.append(cc), out_s.append(cs), out_e.append(ce)
            cc, cs, ce = c[k], s[k], e[k]
    out_c.append(cc), out_s.append(cs), out_e.append(ce)
    return (np.array(out_c, np.int64), np.array(out_s), np.array(out_e))


def length(iv):
    """Total length of a set of disjoint intervals."""
    return float(np.sum(iv[2] - iv[1])) if iv[0].size else 0.0


def intersect(a, b):
    """The intersection of two sets of disjoint sorted intervals, as such a set."""
    ca, sa, ea = a
    cb, sb, eb = b
    i = j = 0
    out_c, out_s, out_e = [], [], []
    while i < ca.size and j < cb.size:
        if ca[i] < cb[j] or (ca[i] == cb[j] and ea[i] <= sb[j]):
            i += 1
            continue
        if cb[j] < ca[i] or (ca[i] == cb[j] and eb[j] <= sa[i]):
            j += 1
            continue
        lo, hi = max(sa[i], sb[j]), min(ea[i], eb[j])
        if hi > lo:
            out_c.append(ca[i]), out_s.append(lo), out_e.append(hi)
        if ea[i] < eb[j]:
            i += 1
        else:
            j += 1
    if not out_c:
        return _empty()
    return (np.array(out_c, np.int64), np.array(out_s), np.array(out_e))


def subtract(a, b):
    """Interval set a minus interval set b (both sorted and disjoint), as such a set."""
    out_c, out_s, out_e = [], [], []
    j = 0
    cb, sb, eb = b
    for c, s0, e0 in zip(*a):
        cur = s0
        while j < cb.size and (cb[j] < c or (cb[j] == c and eb[j] <= cur)):
            j += 1
        k = j
        while k < cb.size and cb[k] == c and sb[k] < e0:
            if sb[k] > cur:
                out_c.append(c), out_s.append(cur), out_e.append(sb[k])
            cur = max(cur, eb[k])
            k += 1
        if cur < e0:
            out_c.append(c), out_s.append(cur), out_e.append(e0)
    if not out_c:
        return _empty()
    return (np.array(out_c, np.int64), np.array(out_s), np.array(out_e))


# ---- the index ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class PairSegments:
    """The segments of one pair seen from its first person x: `chrom` (int codes of
    `SegmentIndex.chroms`), `start`, `end` (cM), `hap_x`, `hap_y` (0 or 1, -1 unphased),
    sorted by chromosome and start."""
    chrom: np.ndarray
    start: np.ndarray
    end: np.ndarray
    hap_x: np.ndarray
    hap_y: np.ndarray

    @property
    def n(self):
        return int(self.chrom.size)

    @property
    def length_cm(self):
        return self.end - self.start


_NONE = PairSegments(np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0, np.int64),
                     np.zeros(0, np.int64))


class SegmentIndex:
    """IBD segments indexed by unordered pair of people (module notes).

    table    a `segments` table (dict of arrays: id1, hap1, id2, hap2, chrom, start_cm,
             end_cm; schema section 6.1), or a `PedInput` with one
    min_cm   keep segments of at least this length (default: all)

    Attributes: `ids` (sorted person ids with a segment), `chroms` (chromosome names; codes
    index this array), `phased` (every segment has both haplotype indices), `n` (segments).
    """

    def __init__(self, table, *, min_cm=None):
        if hasattr(table, 'segments'):
            table = table.segments
        if table is None:
            raise ValueError('no segments table')
        for c in ('start_cm', 'end_cm'):
            if c not in table or np.isnan(np.asarray(table[c], float)).any():
                raise ValueError('segment-level evidence needs start_cm and end_cm for every '
                                 'segment (give the adapter a genetic map)')
        id1, id2 = np.asarray(table['id1']), np.asarray(table['id2'])
        # Keep homogeneous integer row IDs compact until only distinct labels remain.
        integer_ids = id1.dtype == id2.dtype and id1.dtype.kind in 'iu'
        if not integer_ids:
            id1, id2 = id1.astype(str, copy=False), id2.astype(str, copy=False)
        s = np.asarray(table['start_cm'], float)
        e = np.asarray(table['end_cm'], float)
        n = id1.size
        h1 = np.asarray(table['hap1'], np.int64) if 'hap1' in table else np.full(n, -1)
        h2 = np.asarray(table['hap2'], np.int64) if 'hap2' in table else np.full(n, -1)
        ty = np.asarray(table['ibd_type'], np.int64) if 'ibd_type' in table else np.ones(n, np.int64)
        keep = np.ones(n, bool) if min_cm is None else (e - s) >= float(min_cm)
        keep &= id1 != id2
        id1, id2, s, e, h1, h2, ty = (x[keep] for x in (id1, id2, s, e, h1, h2, ty))
        self.chroms, ch = np.unique(np.asarray(table['chrom']).astype(str, copy=False)[keep],
                                    return_inverse=True)
        ch = ch.ravel().astype(np.int64)
        self.ids, inv = np.unique(np.r_[id1, id2], return_inverse=True)
        if integer_ids:
            labels = self.ids.astype(str)
            order = np.argsort(labels)
            self.ids = labels[order]
            rank = np.empty_like(order)
            rank[order] = np.arange(order.size)
            inv = rank[inv]
        a, b = inv[:id1.size], inv[id1.size:]
        sw = a > b
        a, b = np.where(sw, b, a), np.where(sw, a, b)
        h1, h2 = np.where(sw, h2, h1), np.where(sw, h1, h2)
        key = a * np.int64(self.ids.size) + b
        o = np.lexsort((s, ch, key))
        self._key = key[o]
        self._c, self._s, self._e, self._h1, self._h2 = ch[o], s[o], e[o], h1[o], h2[o]
        self._t = ty[o]
        self._pos = {x: q for q, x in enumerate(self.ids.tolist())}
        self.phased = bool(n and (self._h1 >= 0).all() and (self._h2 >= 0).all())
        self._cov = {}

    @property
    def n(self):
        return int(self._key.size)

    def _slice(self, x, y):
        p, q = self._pos.get(x), self._pos.get(y)
        if p is None or q is None or p == q:
            return None
        k = min(p, q) * np.int64(self.ids.size) + max(p, q)
        lo = np.searchsorted(self._key, k, 'left')
        hi = np.searchsorted(self._key, k, 'right')
        return (lo, hi, p > q) if hi > lo else None

    def has(self, x, y):
        """Do x and y share any segment?"""
        return self._slice(str(x), str(y)) is not None

    def pair(self, x, y):
        """`PairSegments` of (x, y) from x's view (empty when they share none)."""
        sl = self._slice(str(x), str(y))
        if sl is None:
            return _NONE
        lo, hi, sw = sl
        h1, h2 = self._h1[lo:hi], self._h2[lo:hi]
        return PairSegments(self._c[lo:hi], self._s[lo:hi], self._e[lo:hi],
                            h2 if sw else h1, h1 if sw else h2)

    def coverage(self, x, y):
        """Union of the pair's segments (both haplotypes) as disjoint intervals (cached)."""
        x, y = str(x), str(y)
        k = (x, y) if x < y else (y, x)
        iv = self._cov.get(k)
        if iv is None:
            p = self.pair(x, y)
            iv = union(p.chrom, p.start, p.end)
            self._cov[k] = iv
        return iv


# ---- pair summaries ----------------------------------------------------------------------------

def summarize_pairs(table, genome_cm, *, merge_gap_cm=1.0, min_cm=None, profile='segments',
                    genome_scale=1.0):
    """The `segments` profile's pair statistics from a `segments` table: per pair with a
    segment, `ibd1` and `ibd2` (fractions of `genome_scale` times `genome_cm`) and
    `n_seg_merged` (IBD regions of either state after merging gaps under `merge_gap_cm`), as
    popstatgensim's `pair_ibd_summary`.  `genome_scale` other than 1 and a wider
    `merge_gap_cm` are the crude adapter (`CRUDE_ADAPTER`, module notes); with a scaled
    genome, IBD1 + IBD2 is capped at 1.  IBD2 is where two haplotype segments of the pair overlap on different
    haplotypes of both people (phased), or where segments with `ibd_type` 2 lie (unphased).
    Returns a `pair_summary` table (dict of arrays, canonical pairs) with `profile` filled."""
    idx = SegmentIndex(table, min_cm=min_cm)
    genome_cm = float(genome_cm) * float(genome_scale)
    out = {'id1': [], 'id2': [], 'ibd1': [], 'ibd2': [], 'n_seg_merged': []}
    keys, first = np.unique(idx._key, return_index=True)
    ends = np.r_[first[1:], idx._key.size]
    for k, lo, hi in zip(keys.tolist(), first.tolist(), ends.tolist()):
        c, s, e = idx._c[lo:hi], idx._s[lo:hi], idx._e[lo:hi]
        cov = union(c, s, e)
        if idx.phased:
            iv2 = _ibd2(PairSegments(c, s, e, idx._h1[lo:hi], idx._h2[lo:hi]))
        else:
            m2 = idx._t[lo:hi] == 2
            iv2 = union(c[m2], s[m2], e[m2])
        l_all, l2 = length(cov), length(iv2)
        # merged regions: gaps under merge_gap_cm joined
        cc, cs, ce = cov
        if cc.size:
            new = np.ones(cc.size, bool)
            new[1:] = (cc[1:] != cc[:-1]) | ((cs[1:] - ce[:-1]) >= merge_gap_cm)
            nm = int(new.sum())
        else:
            nm = 0
        a, b = divmod(k, idx.ids.size)
        out['id1'].append(idx.ids[a])
        out['id2'].append(idx.ids[b])
        out['ibd1'].append((l_all - l2) / genome_cm)
        out['ibd2'].append(l2 / genome_cm)
        out['n_seg_merged'].append(nm)
    t = {k: np.array(v) for k, v in out.items()}
    if genome_scale != 1.0 and t['ibd1'].size:     # the scaled genome can exceed 1: cap
        t['ibd2'] = np.minimum(t['ibd2'].astype(float), 1.0)
        t['ibd1'] = np.minimum(t['ibd1'].astype(float), 1.0 - t['ibd2'])
    t['id1'] = t['id1'].astype(str)
    t['id2'] = t['id2'].astype(str)
    t['n_seg_merged'] = t['n_seg_merged'].astype(np.int64)
    t['profile'] = np.full(t['id1'].size, profile)
    return t


# ---- haplotype scores ----------------------------------------------------------------------------

HapScores = namedtuple('HapScores', 'h_x h_y cm')
HapScores.__doc__ = """The haplotype scores of a pair seen from its first person x: `h_x`, `h_y`
(in [1/2, 1]; NaN when the pair has no phased sharing outside IBD2) and `cm`, the length of the
sharing they are computed over."""


def _ibd2(ps):
    """The IBD2 regions of a phased pair: where two haplotype segments overlap on different
    haplotypes of both people (as `summarize_pairs`)."""
    two = []
    for p in range(ps.n):
        for q in range(p + 1, ps.n):
            if ps.chrom[q] != ps.chrom[p] or ps.start[q] >= ps.end[p]:
                break
            if ps.hap_x[p] != ps.hap_x[q] and ps.hap_y[p] != ps.hap_y[q]:
                lo, hi = max(ps.start[p], ps.start[q]), min(ps.end[p], ps.end[q])
                if hi > lo:
                    two.append((ps.chrom[p], lo, hi))
    return union(*map(np.array, zip(*two))) if two else _empty()


def hap_scores(ps, *, mask_ibd2=True):
    r"""PONDEROSA's haplotype scores of a phased pair (`PairSegments`, from x's view): for a
    person with haplotype index $h$ on each segment,

    $$h_x = \frac{\sum_c \max_{k \in \{0, 1\}} \ell_{c,k}}{\sum_c \ell_c},$$

    with $\ell_{c,k}$ the length of the pair's sharing on chromosome $c$ lying on x's haplotype
    $k$ (a union, so overlapping segments count once) and IBD2 regions left out
    (`mask_ibd2`).  $h_y$ is the same with y's haplotype.  It is near 1 for a person whose
    sharing with the other runs through one parent (half-sibling, grandchild with a
    grandparent, niece with an aunt: that person's score), and lower for the other member
    ($\approx 0.5$ plus the chance of a long run, as the transmitting parent's crossovers move the sharing
    between that person's two haplotypes).  Haplotype indices are arbitrary per chromosome, which the
    max over $k$ removes; switch errors lower a score toward 1/2.  Unphased pairs give NaN."""
    nan = HapScores(float('nan'), float('nan'), 0.0)
    if ps.n == 0 or (ps.hap_x < 0).any() or (ps.hap_y < 0).any():
        return nan
    mask = _ibd2(ps) if mask_ibd2 else _empty()
    tot = {}
    for who, h in (('x', ps.hap_x), ('y', ps.hap_y)):
        best = 0.0
        full = 0.0
        for k in (0, 1):
            m = h == k
            iv = union(ps.chrom[m], ps.start[m], ps.end[m])
            if mask[0].size:
                iv = subtract(iv, mask)
            tot[(who, k)] = iv
        for c in np.unique(np.r_[tot[(who, 0)][0], tot[(who, 1)][0]]):
            l = [float(np.sum((tot[(who, k)][2] - tot[(who, k)][1])[tot[(who, k)][0] == c]))
                 for k in (0, 1)]
            best += max(l)
            full += sum(l)
        tot[who] = (best, full)
    full = tot['x'][1]
    if full <= 0:
        return nan
    return HapScores(tot['x'][0] / full, tot['y'][0] / tot['y'][1] if tot['y'][1] > 0 else float('nan'),
                     float(full))


# ---- phase as a statistical phaser reports it ----------------------------------------------------

def randomize_phase(table, *, seed=0, switch_per_cm=0.0, chrom_cm=None, min_cm=0.0):
    """A copy of a phased `segments` table whose haplotype indices are what a statistical
    phaser would give (module notes): each person's index is flipped independently on each
    chromosome, and with `switch_per_cm` > 0 switch errors fall on each person's chromosomes
    as a Poisson process (`chrom_cm`: {chrom: length in cM}, needed then); a segment is split at
    every switch of either person, each piece takes the indices in force there, and pieces
    shorter than `min_cm` are dropped.  bp positions of split pieces are interpolated linearly
    in cM.  Simulated data only: it is how exact segments are made realistic."""
    rng = np.random.default_rng(seed)
    id1 = np.asarray(table['id1']).astype(str)
    id2 = np.asarray(table['id2']).astype(str)
    chrom = np.asarray(table['chrom']).astype(str)
    h1 = np.asarray(table['hap1'], np.int64)
    h2 = np.asarray(table['hap2'], np.int64)
    if (h1 < 0).any() or (h2 < 0).any():
        raise ValueError('randomize_phase needs phased segments')
    s = np.asarray(table['start_cm'], float)
    e = np.asarray(table['end_cm'], float)
    sb = np.asarray(table['start_bp'], np.int64) if 'start_bp' in table else None
    eb = np.asarray(table['end_bp'], np.int64) if 'end_bp' in table else None
    people = np.unique(np.r_[id1, id2])
    chroms = np.unique(chrom)
    flip = rng.integers(0, 2, size=(people.size, chroms.size))
    pi1 = np.searchsorted(people, id1)
    pi2 = np.searchsorted(people, id2)
    ci = np.searchsorted(chroms, chrom)
    sw = {}
    if switch_per_cm > 0:
        if chrom_cm is None:
            raise ValueError('switch errors need chrom_cm')
        for p in range(people.size):
            for c, name in enumerate(chroms.tolist()):
                L = float(chrom_cm[name])
                k = rng.poisson(switch_per_cm * L)
                if k:
                    sw[(p, c)] = np.sort(rng.uniform(0.0, L, k))
    rows = {k: [] for k in ('id1', 'hap1', 'id2', 'hap2', 'chrom', 'start_cm', 'end_cm',
                            'start_bp', 'end_bp')}
    for r in range(id1.size):
        p1, p2, c = int(pi1[r]), int(pi2[r]), int(ci[r])
        x1 = sw.get((p1, c), np.zeros(0))
        x2 = sw.get((p2, c), np.zeros(0))
        cuts = np.unique(np.r_[x1, x2])
        cuts = cuts[(cuts > s[r]) & (cuts < e[r])]
        bounds = np.r_[s[r], cuts, e[r]]
        for q in range(bounds.size - 1):
            a, b = bounds[q], bounds[q + 1]
            if b - a < min_cm:
                continue
            mid = 0.5 * (a + b)
            f1 = (flip[p1, c] + np.searchsorted(x1, mid)) % 2
            f2 = (flip[p2, c] + np.searchsorted(x2, mid)) % 2
            rows['id1'].append(id1[r]), rows['id2'].append(id2[r])
            rows['hap1'].append(int(h1[r] ^ f1)), rows['hap2'].append(int(h2[r] ^ f2))
            rows['chrom'].append(chrom[r]), rows['start_cm'].append(a), rows['end_cm'].append(b)
            if sb is not None:
                w = (e[r] - s[r]) or 1.0
                rows['start_bp'].append(int(sb[r] + (eb[r] - sb[r]) * (a - s[r]) / w))
                rows['end_bp'].append(int(sb[r] + (eb[r] - sb[r]) * (b - s[r]) / w))
    out = {'id1': np.array(rows['id1'], dtype=str), 'hap1': np.array(rows['hap1'], np.int64),
           'id2': np.array(rows['id2'], dtype=str), 'hap2': np.array(rows['hap2'], np.int64),
           'chrom': np.array(rows['chrom'], dtype=str),
           'start_cm': np.array(rows['start_cm']), 'end_cm': np.array(rows['end_cm'])}
    if sb is not None:
        out['start_bp'] = np.array(rows['start_bp'], np.int64)
        out['end_bp'] = np.array(rows['end_bp'], np.int64)
    else:
        out['start_bp'] = np.round(out['start_cm'] * 1e6).astype(np.int64)
        out['end_bp'] = np.round(out['end_cm'] * 1e6).astype(np.int64)
    n = out['id1'].size
    out['ibd_type'] = np.ones(n, np.int64)
    out['p_ibd'] = np.ones(n)
    return out
