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
from collections import OrderedDict, namedtuple
import ctypes
from dataclasses import dataclass
import os

import numpy as np

from .. import build as _build

__all__ = ['SegmentIndex', 'PairSegments', 'union', 'intersect', 'subtract', 'length',
           'summarize_pairs', 'randomize_phase', 'HapScores', 'hap_scores', 'CRUDE_ADAPTER']

#: The crude adapter for real calls (module notes): `summarize_pairs(..., **CRUDE_ADAPTER)`.
CRUDE_ADAPTER = {'merge_gap_cm': 5.0, 'genome_scale': 0.95}
MAX_COV_CACHE = 8192        # LRU bound on SegmentIndex._cov

# ---- C kernel binding (_ped_segments.c) --------------------------------------------------------

_SEG_LIB = None
_SEG_TRIED = False


def _bind_seg_lib(lib):
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_d = ctypes.c_double
    c_vp = ctypes.c_void_p

    lib.ped_seg_find_pair.argtypes = [
        c_vp, c_vp, c_vp, c_i32, c_i32, ctypes.POINTER(c_i64), ctypes.POINTER(c_i64),
    ]
    lib.ped_seg_find_pair.restype = ctypes.c_int

    lib.ped_interval_is_sorted.argtypes = [c_i64, c_vp, c_vp]
    lib.ped_interval_is_sorted.restype = ctypes.c_int

    lib.ped_interval_union_sorted.argtypes = [c_i64, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp]
    lib.ped_interval_union_sorted.restype = c_i64

    lib.ped_interval_intersect.argtypes = [
        c_i64, c_vp, c_vp, c_vp, c_i64, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.ped_interval_intersect.restype = c_i64

    lib.ped_interval_subtract.argtypes = [
        c_i64, c_vp, c_vp, c_vp, c_i64, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.ped_interval_subtract.restype = c_i64

    lib.ped_phased_ibd2.argtypes = [
        c_i64, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.ped_phased_ibd2.restype = c_i64

    lib.ped_summarize_pairs.argtypes = [
        c_i64, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_d, c_d, c_i32, c_vp, c_vp, c_vp,
    ]
    lib.ped_summarize_pairs.restype = None

    lib.ped_hmm_forward.argtypes = [
        c_i64, c_i64, c_vp, c_vp, c_vp, c_vp,
        c_d, c_d, c_d, c_d, c_d, c_vp,
    ]
    lib.ped_hmm_forward.restype = ctypes.c_int

    lib.ped_hmm_forward_chroms.argtypes = [
        c_i64, c_vp, c_vp, c_vp, c_vp,
        c_d, c_d, c_d, c_d, c_d,
        c_vp, c_vp, ctypes.POINTER(c_i64),
    ]
    lib.ped_hmm_forward_chroms.restype = ctypes.c_int


def _seg_lib():
    global _SEG_LIB, _SEG_TRIED
    if not _SEG_TRIED:
        _SEG_TRIED = True
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_ped_segments.c')
        lib = _build.load(src)
        if lib is not None:
            _bind_seg_lib(lib)
        _SEG_LIB = lib
    return _SEG_LIB


# ---- interval sets -----------------------------------------------------------------------------

def _empty():
    return (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))


def union(chrom, start, end):
    """The union of intervals as sorted disjoint intervals `(chrom, start, end)` (touching
    intervals are merged)."""
    chrom = np.ascontiguousarray(chrom, dtype=np.int64)
    start = np.ascontiguousarray(start, dtype=np.float64)
    end = np.ascontiguousarray(end, dtype=np.float64)
    n = int(chrom.size)
    if n == 0:
        return _empty()
    lib = _seg_lib()
    if lib is not None:
        if not lib.ped_interval_is_sorted(n, chrom.ctypes.data, start.ctypes.data):
            o = np.lexsort((start, chrom))
            chrom = np.ascontiguousarray(chrom[o])
            start = np.ascontiguousarray(start[o])
            end = np.ascontiguousarray(end[o])
        oc = np.empty(n, dtype=np.int64)
        os_ = np.empty(n, dtype=np.float64)
        oe = np.empty(n, dtype=np.float64)
        m = int(lib.ped_interval_union_sorted(
            n, chrom.ctypes.data, start.ctypes.data, end.ctypes.data,
            oc.ctypes.data, os_.ctypes.data, oe.ctypes.data,
        ))
        return (oc[:m], os_[:m], oe[:m])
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
    na, nb = int(ca.size), int(cb.size)
    if na == 0 or nb == 0:
        return _empty()
    lib = _seg_lib()
    if lib is not None:
        ca = np.ascontiguousarray(ca, dtype=np.int64)
        sa = np.ascontiguousarray(sa, dtype=np.float64)
        ea = np.ascontiguousarray(ea, dtype=np.float64)
        cb = np.ascontiguousarray(cb, dtype=np.int64)
        sb = np.ascontiguousarray(sb, dtype=np.float64)
        eb = np.ascontiguousarray(eb, dtype=np.float64)
        cap = na + nb
        oc = np.empty(cap, dtype=np.int64)
        os_ = np.empty(cap, dtype=np.float64)
        oe = np.empty(cap, dtype=np.float64)
        m = int(lib.ped_interval_intersect(
            na, ca.ctypes.data, sa.ctypes.data, ea.ctypes.data,
            nb, cb.ctypes.data, sb.ctypes.data, eb.ctypes.data,
            oc.ctypes.data, os_.ctypes.data, oe.ctypes.data,
        ))
        return _empty() if m == 0 else (oc[:m], os_[:m], oe[:m])
    i = j = 0
    out_c, out_s, out_e = [], [], []
    while i < na and j < nb:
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
    ca, sa, ea = a
    cb, sb, eb = b
    na, nb = int(ca.size), int(cb.size)
    if na == 0:
        return _empty()
    if nb == 0:
        return (np.array(ca, dtype=np.int64, copy=True),
                np.array(sa, dtype=np.float64, copy=True),
                np.array(ea, dtype=np.float64, copy=True))
    lib = _seg_lib()
    if lib is not None:
        ca = np.ascontiguousarray(ca, dtype=np.int64)
        sa = np.ascontiguousarray(sa, dtype=np.float64)
        ea = np.ascontiguousarray(ea, dtype=np.float64)
        cb = np.ascontiguousarray(cb, dtype=np.int64)
        sb = np.ascontiguousarray(sb, dtype=np.float64)
        eb = np.ascontiguousarray(eb, dtype=np.float64)
        cap = na + nb
        oc = np.empty(cap, dtype=np.int64)
        os_ = np.empty(cap, dtype=np.float64)
        oe = np.empty(cap, dtype=np.float64)
        m = int(lib.ped_interval_subtract(
            na, ca.ctypes.data, sa.ctypes.data, ea.ctypes.data,
            nb, cb.ctypes.data, sb.ctypes.data, eb.ctypes.data,
            oc.ctypes.data, os_.ctypes.data, oe.ctypes.data,
        ))
        return _empty() if m == 0 else (oc[:m], os_[:m], oe[:m])
    out_c, out_s, out_e = [], [], []
    j = 0
    for c, s0, e0 in zip(ca, sa, ea):
        cur = s0
        while j < nb and (cb[j] < c or (cb[j] == c and eb[j] <= cur)):
            j += 1
        k = j
        while k < nb and cb[k] == c and sb[k] < e0:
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


_NONE = PairSegments(np.zeros(0, np.int8), np.zeros(0, np.float64), np.zeros(0, np.float64),
                     np.zeros(0, np.int8), np.zeros(0, np.int8))


class SegmentIndex:
    """IBD segments indexed by unordered pair of people (module notes).

    table      a `segments` table (dict of arrays: id1, hap1, id2, hap2, chrom, start_cm,
               end_cm; schema section 6.1), or a `PedInput` with one
    min_cm     keep segments of at least this length (default: all)
    cm_dtype   float dtype for start_cm/end_cm (default float64 for exact <1e-9 cM precision;
               pass np.float32 to halve cM storage when 1e-5 cM rounding is acceptable)
    cov_cache  maximum entries in the per-pair coverage LRU cache (default MAX_COV_CACHE)

    Attributes: `ids` (sorted person ids with a segment), `chroms` (chromosome names; codes
    index this array), `phased` (every segment has both haplotype indices), `n` (segments).
    """

    def __init__(self, table, *, min_cm=None, cm_dtype=np.float64, cov_cache=MAX_COV_CACHE):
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
        s = np.asarray(table['start_cm'], np.float64)
        e = np.asarray(table['end_cm'], np.float64)
        n = id1.size
        h1 = np.asarray(table['hap1'], np.int8) if 'hap1' in table else np.full(n, -1, np.int8)
        h2 = np.asarray(table['hap2'], np.int8) if 'hap2' in table else np.full(n, -1, np.int8)
        ty = np.asarray(table['ibd_type'], np.int8) if 'ibd_type' in table else np.ones(n, np.int8)
        keep = np.ones(n, bool) if min_cm is None else (e - s) >= float(min_cm)
        keep &= id1 != id2
        id1, id2, s, e, h1, h2, ty = (x[keep] for x in (id1, id2, s, e, h1, h2, ty))
        self.chroms, ch = np.unique(np.asarray(table['chrom']).astype(str, copy=False)[keep],
                                    return_inverse=True)
        n_ch = self.chroms.size
        c_dtype = np.int8 if n_ch <= 127 else (np.int16 if n_ch <= 32767 else np.int32)
        ch = ch.ravel().astype(c_dtype)
        self.ids, inv = np.unique(np.r_[id1, id2], return_inverse=True)
        if integer_ids:
            labels = self.ids.astype(str)
            order = np.argsort(labels)
            self.ids = labels[order]
            rank = np.empty_like(order)
            rank[order] = np.arange(order.size)
            inv = rank[inv]
        n_ids = int(self.ids.size)
        a, b = inv[:id1.size], inv[id1.size:]
        sw = a > b
        a, b = np.where(sw, b, a), np.where(sw, a, b)
        h1, h2 = np.where(sw, h2, h1), np.where(sw, h1, h2)
        key = a * np.int64(n_ids) + b
        o = np.lexsort((s, ch, key))
        N = int(o.size)
        self._n = N
        cm_dt = np.dtype(cm_dtype)
        self._c = np.ascontiguousarray(ch[o], dtype=c_dtype)
        self._s = np.ascontiguousarray(s[o], dtype=cm_dt)
        self._e = np.ascontiguousarray(e[o], dtype=cm_dt)
        self._h1 = np.ascontiguousarray(h1[o], dtype=np.int8)
        self._h2 = np.ascontiguousarray(h2[o], dtype=np.int8)
        self.phased = bool(n and (self._h1 >= 0).all() and (self._h2 >= 0).all())
        self._t = np.ascontiguousarray(ty[o], dtype=np.int8)     # kept phased too (fam_impute reads it)

        # CSR pair offsets: _row_ptr[p].._row_ptr[p+1] slices _pair_col (sorted partner q > p),
        # and _starts[idx].._starts[idx+1] slices the segment arrays.
        if N:
            key_s = key[o]
            change = np.empty(N, dtype=bool)
            change[0] = True
            change[1:] = key_s[1:] != key_s[:-1]
            first = np.flatnonzero(change)
            pkeys = key_s[first]
            starts = np.empty(first.size + 1, dtype=np.int64)
            starts[:-1] = first
            starts[-1] = N
            pa = (pkeys // n_ids).astype(np.int32)
            pb = (pkeys % n_ids).astype(np.int32)
            row_ptr = np.zeros(n_ids + 1, dtype=np.int32)
            np.cumsum(np.bincount(pa, minlength=n_ids), out=row_ptr[1:])
        else:
            starts = np.zeros(1, dtype=np.int64)
            pb = np.zeros(0, dtype=np.int32)
            row_ptr = np.zeros(n_ids + 1, dtype=np.int32)
        self._row_ptr = np.ascontiguousarray(row_ptr, dtype=np.int32)
        self._pair_col = np.ascontiguousarray(pb, dtype=np.int32)
        self._starts = np.ascontiguousarray(starts, dtype=np.int64)
        self._rp_ptr = self._row_ptr.ctypes.data
        self._pc_ptr = self._pair_col.ctypes.data
        self._st_ptr = self._starts.ctypes.data
        self._lo_c = ctypes.c_int64(0)
        self._hi_c = ctypes.c_int64(0)
        self._pos = {x: q for q, x in enumerate(self.ids.tolist())}
        self._cov = OrderedDict()
        self._cov_max = int(cov_cache)

    @property
    def n(self):
        return self._n

    @property
    def _key(self):
        """(n,) int64 pair key of each segment, a * n_ids + b (a < b): the sorted key of the
        former layout, built on first use from the CSR offsets (read by `rdr_ibd_grm`)."""
        k = self.__dict__.get('_key_cache')
        if k is None:
            n_ids = np.int64(self.ids.size)
            pa = np.repeat(np.arange(self.ids.size, dtype=np.int64), np.diff(self._row_ptr))
            pkey = pa * n_ids + self._pair_col.astype(np.int64)
            k = np.repeat(pkey, np.diff(self._starts))
            self.__dict__['_key_cache'] = k
        return k

    def _slice(self, x, y):
        p = self._pos.get(x)
        if p is None:
            return None
        q = self._pos.get(y)
        if q is None or p == q:
            return None
        sw = p > q
        if sw:
            p, q = q, p
        lib = _seg_lib()
        if lib is not None:
            found = lib.ped_seg_find_pair(
                self._rp_ptr, self._pc_ptr, self._st_ptr,
                p, q, ctypes.byref(self._lo_c), ctypes.byref(self._hi_c),
            )
            return (self._lo_c.value, self._hi_c.value, sw) if found else None
        r0 = int(self._row_ptr[p])
        r1 = int(self._row_ptr[p + 1])
        if r0 == r1:
            return None
        pos = r0 + int(np.searchsorted(self._pair_col[r0:r1], q))
        if pos < r1 and int(self._pair_col[pos]) == q:
            return (int(self._starts[pos]), int(self._starts[pos + 1]), sw)
        return None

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
        """Union of the pair's segments (both haplotypes) as disjoint intervals (LRU cached)."""
        x, y = str(x), str(y)
        k = (x, y) if x < y else (y, x)
        iv = self._cov.get(k)
        if iv is not None:
            self._cov.move_to_end(k)
            return iv
        p = self.pair(x, y)
        iv = union(p.chrom, p.start, p.end)
        if self._cov_max > 0:
            if len(self._cov) >= self._cov_max:
                self._cov.popitem(last=False)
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
    g_cm = float(genome_cm) * float(genome_scale)
    n_pairs = int(idx._pair_col.size)
    if n_pairs == 0:
        return {
            'id1': np.zeros(0, dtype=str), 'id2': np.zeros(0, dtype=str),
            'ibd1': np.zeros(0, dtype=np.float64), 'ibd2': np.zeros(0, dtype=np.float64),
            'n_seg_merged': np.zeros(0, dtype=np.int64),
            'profile': np.zeros(0, dtype=str),
        }
    counts = np.diff(idx._row_ptr)
    a_idx = np.repeat(np.arange(idx.ids.size, dtype=np.int32), counts)
    b_idx = idx._pair_col
    lib = _seg_lib()
    if lib is not None:
        ibd1 = np.empty(n_pairs, dtype=np.float64)
        ibd2 = np.empty(n_pairs, dtype=np.float64)
        nseg = np.empty(n_pairs, dtype=np.int64)
        ch32 = np.ascontiguousarray(idx._c, dtype=np.int32)
        s64 = np.ascontiguousarray(idx._s, dtype=np.float64)
        e64 = np.ascontiguousarray(idx._e, dtype=np.float64)
        lib.ped_summarize_pairs(
            n_pairs, idx._starts.ctypes.data,
            ch32.ctypes.data, s64.ctypes.data, e64.ctypes.data,
            idx._h1.ctypes.data, idx._h2.ctypes.data,
            idx._t.ctypes.data if idx._t is not None else None,
            1 if idx.phased else 0, g_cm, float(merge_gap_cm),
            1 if genome_scale != 1.0 else 0,
            ibd1.ctypes.data, ibd2.ctypes.data, nseg.ctypes.data,
        )
        return {
            'id1': idx.ids[a_idx].astype(str),
            'id2': idx.ids[b_idx].astype(str),
            'ibd1': ibd1,
            'ibd2': ibd2,
            'n_seg_merged': nseg,
            'profile': np.full(n_pairs, profile),
        }
    ibd1 = np.empty(n_pairs, dtype=np.float64)
    ibd2 = np.empty(n_pairs, dtype=np.float64)
    nseg = np.empty(n_pairs, dtype=np.int64)
    starts = idx._starts.tolist()
    for p in range(n_pairs):
        lo, hi = starts[p], starts[p + 1]
        c, s, e = idx._c[lo:hi], idx._s[lo:hi], idx._e[lo:hi]
        cov = union(c, s, e)
        if idx.phased:
            iv2 = _ibd2(PairSegments(c, s, e, idx._h1[lo:hi], idx._h2[lo:hi]))
        else:
            m2 = idx._t[lo:hi] == 2
            iv2 = union(c[m2], s[m2], e[m2])
        l_all, l2 = length(cov), length(iv2)
        cc, cs, ce = cov
        if cc.size:
            new = np.ones(cc.size, bool)
            new[1:] = (cc[1:] != cc[:-1]) | ((cs[1:] - ce[:-1]) >= merge_gap_cm)
            nm = int(new.sum())
        else:
            nm = 0
        ibd1[p] = (l_all - l2) / g_cm
        ibd2[p] = l2 / g_cm
        nseg[p] = nm
    if genome_scale != 1.0:
        ibd2 = np.minimum(ibd2, 1.0)
        ibd1 = np.minimum(ibd1, 1.0 - ibd2)
    return {
        'id1': idx.ids[a_idx].astype(str),
        'id2': idx.ids[b_idx].astype(str),
        'ibd1': ibd1,
        'ibd2': ibd2,
        'n_seg_merged': nseg,
        'profile': np.full(n_pairs, profile),
    }


# ---- haplotype scores ----------------------------------------------------------------------------

HapScores = namedtuple('HapScores', 'h_x h_y cm')
HapScores.__doc__ = """The haplotype scores of a pair seen from its first person x: `h_x`, `h_y`
(in [1/2, 1]; NaN when the pair has no phased sharing outside IBD2) and `cm`, the length of the
sharing they are computed over."""


def _ibd2(ps):
    """The IBD2 regions of a phased pair: where two haplotype segments overlap on different
    haplotypes of both people (as `summarize_pairs`), computed in O(n) via a 4-state sweep."""
    n = ps.n
    if n == 0:
        return _empty()
    lib = _seg_lib()
    if lib is not None:
        c = np.ascontiguousarray(ps.chrom, dtype=np.int64)
        s = np.ascontiguousarray(ps.start, dtype=np.float64)
        e = np.ascontiguousarray(ps.end, dtype=np.float64)
        h1 = np.ascontiguousarray(ps.hap_x, dtype=np.int8)
        h2 = np.ascontiguousarray(ps.hap_y, dtype=np.int8)
        oc = np.empty(n, dtype=np.int64)
        os_ = np.empty(n, dtype=np.float64)
        oe = np.empty(n, dtype=np.float64)
        m = int(lib.ped_phased_ibd2(
            n, c.ctypes.data, s.ctypes.data, e.ctypes.data,
            h1.ctypes.data, h2.ctypes.data,
            oc.ctypes.data, os_.ctypes.data, oe.ctypes.data,
        ))
        return _empty() if m == 0 else (oc[:m], os_[:m], oe[:m])
    out_c, out_s, out_e = [], [], []
    ch_l = ps.chrom.tolist()
    s_l = ps.start.tolist()
    e_l = ps.end.tolist()
    h1_l = ps.hap_x.tolist()
    h2_l = ps.hap_y.tolist()
    cur_c = None
    max_end = [-float('inf')] * 4
    d2_active = False
    d2_c, d2_s, d2_e = 0, 0.0, 0.0
    for i in range(n):
        c = ch_l[i]
        if c != cur_c:
            if d2_active:
                out_c.append(d2_c), out_s.append(d2_s), out_e.append(d2_e)
                d2_active = False
            cur_c = c
            max_end = [-float('inf')] * 4
        s, e = s_l[i], e_l[i]
        st = (h1_l[i] << 1) | h2_l[i]
        me = max_end[st ^ 3]
        hi = e if e < me else me
        if hi > s:
            if not d2_active:
                d2_c, d2_s, d2_e, d2_active = c, s, hi, True
            elif s <= d2_e:
                if hi > d2_e:
                    d2_e = hi
            else:
                out_c.append(d2_c), out_s.append(d2_s), out_e.append(d2_e)
                d2_c, d2_s, d2_e = c, s, hi
        if e > max_end[st]:
            max_end[st] = e
    if d2_active:
        out_c.append(d2_c), out_s.append(d2_s), out_e.append(d2_e)
    if not out_c:
        return _empty()
    return (np.array(out_c, np.int64), np.array(out_s, np.float64), np.array(out_e, np.float64))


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
