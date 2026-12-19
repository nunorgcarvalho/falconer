r"""The slot partition of pedImpute: pedigrees as identifications of slots (design sections 2.1
and 2.2).

Slots.  Every sampled person i (a row, 0 <= i < n) has slots: i itself, its mother M(i) and
father F(i), their parents, and so on to depth D (default 3, great-grandparents), so
S = 2**(D + 1) - 1 slots per person (15 for D = 3).  A slot is named by its path from the
person, read outward: '' is i, 'M' its mother, 'FM' its father's mother.  In arrays a slot is
the global index i * S + k, where k is the heap index of the path (k = 0 for '', and the
mother and father of heap index k are 2k + 1 and 2k + 2): `path_index`, `slot_path`.

Hypotheses.  A pedigree hypothesis H is an equivalence relation on the slots (which slots are
the same person), held by `Partition` as a union-find structure, that satisfies

1. closure: if s ~ t then M(s) ~ M(t) and F(s) ~ F(t) (kept by congruence closure at every
   identification);
2. sex: mother slots are female and father slots male, a sampled person is identified only with
   slots of their own sex (unknown sex takes the slot's), and two sampled people are never one
   person (twins and duplicates are merged before);
3. no cycles: nobody is their own ancestor;
4. age: with birth years b, a parent is older than a child by at least `min_gap` years,
   $b_{\mathrm{parent}} \le b_{\mathrm{child}} - g$ on every parent edge, and every latent person
   must admit such a birth year.

An identification that breaks one raises `PartitionConflict` and leaves the partition as it
was (`identify`, `identify_all`); `with_identified` returns a new partition or None, which is
what a search wants.  "Everyone unrelated" is `Partition(n, ...)` with no identifications.
`generators(i, j, code)` lists the smallest sets of identifications that make j the given type
of relative of i, one list per variant (side and line), as in the table of section 2.1.

The quotient.  Each class of the partition is one person; the classes with their mother and
father classes form the quotient pedigree (`Partition.quotient`).  Classes without parent
slots (the depth-D slots, and anything identified only with them) are founders: unrelated
and not inbred.  Pair types and kinship are read off the quotient with the same functions that
read them off any pedigree given as parent arrays (`relationship`, `kinship_pairs`,
`kinship_matrix`, `inbreeding`).  `Partition.from_parents` builds the partition a known
pedigree implies.

Pair types (section 2.2).  For a pair (i, j), take the common ancestors (including i and j
themselves) and keep the most recent ones (MRCAs: those with no other common ancestor below
them).  When every route from i or j up to a common ancestor passes through exactly one MRCA,
i and j each reach every MRCA by one route only, and the pair has no Wright path (two routes
up to a common ancestor that meet only there) besides the ones through the MRCAs:

- one MRCA at u generations above i and v above j gives the type (u, v, 1);
- two MRCAs that are the mother and father of one person on i's route and of one person on
  j's route give (u, v, 2);
- two such couples at u = v = 2 give double first cousins, 'u2v2a4';

no common ancestor gives 'UN', and anything else (two lines of descent, related members of
the MRCA couple, i or j inbred through the MRCA) is complex, 'CX'.  An inbred MRCA keeps the
type (as popstatgensim's `Pedigree.relate` labels it); its effect is in the kinship.  `relationship` returns the raw code 'u{u}v{v}a{a}' (any u, v) with
the orientation, the sexes on i's side ('m'/'f' from i outward: for a = 1 the u steps to the
MRCA, for a = 2 the u - 1 steps to the couple's child); `to_type_space` maps a raw code to the
version-1 type space of `types` (explicit through degree 3 and DFC, then 'deg{d}').

Kinship.  Pedigree (expected) kinship, exact for any acyclic pedigree including inbreeding,
by Henderson's decomposition $2\Phi = T D T^\top$: $T_{xs}$ is the expected fraction of x's
genome inherited from ancestor s ($\sum 2^{-\text{steps}}$ over routes, $T_{xx} = 1$) and
$D_s = 1 - (2 + F'_{M(s)} + F'_{F(s)})/4$ the Mendelian-sampling variance of s, with
$F' = -1$ for an unknown parent (so $D = 1$ for a founder and $1/2$ for an outbred child of
two known parents); $F_x = \phi(M(x), F(x))$ is computed one generation at a time.  So
$\phi(x, x) = (1 + F_x)/2$, and in an outbred pedigree a relationship of type (u, v, a) has
$\phi = a\,2^{-(u + v + 1)}$.

Couples and orientation.  A couple is the pair (mother class, father class) of a class that
has parents.  With no sex-specific genetic evidence the labels "mother" and "father" of a
latent couple are arbitrary: swapping them (swapping the subtrees above them) gives a mirror
hypothesis that no data can tell apart.  Couples that share a member must swap together, so
the unit is a group: the couples of one connected component of the graph whose edges are
couples.  A group is oriented when one of its member classes holds a sampled person of known
sex, or was pinned with `orient` (side evidence); otherwise it is unoriented, and the search
enumerates one of the mirror images and weighs it by `multiplicity()` (the number of distinct
images, 2 for each group whose swap changes the hypothesis).  `canonical_key()` is the same for
all mirror images and different for different pedigrees, so two search paths that reach the
same pedigree, or mirror images of it, are stored once.  It is exact up to MAX_EXACT_GROUPS
unoriented groups whose swap matters and a greedy local minimum beyond (documented there).

Public names: PartitionConflict, Partition, Quotient, Couple, DEFAULT_DEPTH, DEFAULT_MIN_GAP,
MAX_EXACT_GROUPS, n_slots, slot_depth, slot_path, path_index, relationship, to_type_space,
kinship_pairs, kinship_matrix, inbreeding.
"""
import ctypes
import itertools
import os
import threading
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .. import build as _build
from . import types as _types
from . import schema as _schema

__all__ = ['PartitionConflict', 'Partition', 'Quotient', 'Couple', 'Typer', 'DEFAULT_DEPTH',
           'DEFAULT_MIN_GAP', 'MAX_EXACT_GROUPS', 'n_slots', 'slot_depth', 'slot_path',
           'path_index', 'relationship', 'to_type_space', 'kinship_pairs', 'kinship_matrix',
           'inbreeding']

DEFAULT_DEPTH = 3           # great-grandparents (design section 2.1)
DEFAULT_MIN_GAP = 13.0      # years between a parent's birth and a child's (as h2est)
MAX_EXACT_GROUPS = 12       # canonical_key enumerates 2**k mirror images up to this k
_DENSE_MAX = 2000           # ancestral closures up to this size use dense T (kinship)

# ---- C kernel binding (_ped_slots.c) ---------------------------------------------------------

_SLOTS_LIB = None
_SLOTS_TRIED = False
_TLS = threading.local()
_TYPE_CODE_CACHE = {}


def _type_code_fast(u, v, a):
    k = (u, v, a)
    c = _TYPE_CODE_CACHE.get(k)
    if c is None:
        c = _types.type_code(u, v, a)
        _TYPE_CODE_CACHE[k] = c
    return c


def _bind_slots_lib(lib):
    c_i32 = ctypes.c_int32
    c_i8 = ctypes.c_int8
    c_d = ctypes.c_double
    c_vp = ctypes.c_void_p

    lib.ped_build_quotient_and_check.argtypes = [
        c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_i32, c_d,
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_vp, c_vp,
        ctypes.POINTER(c_i32),
    ]
    lib.ped_build_quotient_and_check.restype = ctypes.c_int

    lib.ped_identify_and_quotient.argtypes = [
        c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_i32, c_d,
        c_vp, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_vp, c_vp,
        ctypes.POINTER(c_i32), c_vp,
    ]
    lib.ped_identify_and_quotient.restype = ctypes.c_int

    lib.ped_typer_init.argtypes = [
        c_i32, c_i32, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.ped_typer_init.restype = ctypes.c_int

    lib.ped_typer_rel.argtypes = [
        c_i32, c_i32, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32,
        ctypes.POINTER(c_i32), ctypes.POINTER(c_i32), ctypes.POINTER(c_i32),
        ctypes.c_char_p, c_i32, ctypes.POINTER(c_i32),
    ]
    lib.ped_typer_rel.restype = ctypes.c_int

    lib.ped_typer_all_pairs.argtypes = [
        c_i32, c_i32, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_i32, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.ped_typer_all_pairs.restype = None

    lib.ped_typer_lines.argtypes = [
        c_i32, c_i32, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32,
        c_vp, ctypes.POINTER(c_i32),
        ctypes.POINTER(c_i8), ctypes.POINTER(c_i8),
    ]
    lib.ped_typer_lines.restype = ctypes.c_int

    lib.ped_mirror_groups.argtypes = [
        c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, ctypes.POINTER(c_i32),
    ]
    lib.ped_mirror_groups.restype = ctypes.c_int

    lib.ped_canonical_flip.argtypes = [
        c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp,
        c_vp, c_i32,
        c_vp, c_i32,
        c_vp, c_vp,
    ]
    lib.ped_canonical_flip.restype = ctypes.c_int

    lib.ped_multiplicity.argtypes = [
        c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp,
        c_vp, c_i32, c_i32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(c_i32),
    ]
    lib.ped_multiplicity.restype = ctypes.c_int

    lib.ped_merged_classes.argtypes = [c_i32, c_i32, c_vp, c_vp, c_vp]
    lib.ped_merged_classes.restype = c_i32

    lib.ped_child_affected_rels.argtypes = [
        c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_i32,
        c_vp, ctypes.POINTER(c_i32),
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.ped_child_affected_rels.restype = c_i32

    lib.ped_probe_typer_affected.argtypes = [
        c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_i32,
        c_i32, c_i32,
        c_i32, c_i8, c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp,
        ctypes.POINTER(c_i8), ctypes.POINTER(c_i32), ctypes.POINTER(c_i32), ctypes.POINTER(c_i32),
        c_vp, ctypes.POINTER(c_i32),
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.ped_probe_typer_affected.restype = c_i32

    lib.ped_apply_flip.argtypes = [
        c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_i32, c_d,
        c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp,
        ctypes.POINTER(c_i32),
    ]
    lib.ped_apply_flip.restype = ctypes.c_int

    lib.ped_henderson_dense.argtypes = [
        c_i32, c_vp, c_vp,
        c_i32, c_vp, c_i32,
        c_vp,
    ]
    lib.ped_henderson_dense.restype = c_i32


def _addr(a):
    """Raw integer data pointer for a contiguous NumPy array (None stays None)."""
    return None if a is None else a.ctypes.data


def _slots_lib():
    global _SLOTS_LIB, _SLOTS_TRIED
    if not _SLOTS_TRIED:
        _SLOTS_TRIED = True
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_ped_slots.c')
        lib = _build.load(src)
        if lib is not None:
            _bind_slots_lib(lib)
        _SLOTS_LIB = lib
    return _SLOTS_LIB


def _scratch(N, n):
    """Thread-local reusable output buffers for ped_identify_and_quotient, probe, and mirror/canon."""
    buf = getattr(_TLS, 'slots_buf', None)
    if buf is None or buf['cap_N'] < N or buf['cap_n'] < n:
        cN = max(N, 256)
        cn = max(n, 32)
        cW = max((cN + 63) >> 6, 1)
        mp = max(cn * (cn - 1) // 2, 64)
        parent = np.empty(cN, dtype=np.int32)
        size = np.empty(cN, dtype=np.int32)
        csex = np.empty(cN, dtype=np.int8)
        row = np.empty(cN, dtype=np.int32)
        up = np.empty(cN, dtype=np.int32)
        pin = np.empty(cN, dtype=np.uint8)
        cls = np.empty(cN, dtype=np.int32)
        mother = np.empty(cN, dtype=np.int32)
        father = np.empty(cN, dtype=np.int32)
        qsex = np.empty(cN, dtype=np.int8)
        qrow = np.empty(cN, dtype=np.int32)
        qpin = np.empty(cN, dtype=np.uint8)
        level = np.empty(cN, dtype=np.int32)
        nor = np.empty(cn, dtype=np.int32)
        info = np.empty(2, dtype=np.int32)
        pairs = np.empty(64, dtype=np.int32)
        cg = np.empty(cN, dtype=np.int32)
        pg = np.empty(cN, dtype=np.int32)
        flip = np.empty(cN, dtype=np.uint8)
        rgs = np.empty(cN, dtype=np.uint32)
        topo = np.empty(cN, dtype=np.int32)
        tpos = np.empty(cN, dtype=np.int32)
        anc = np.empty((cN, cW), dtype=np.uint64)
        desc = np.empty((cN, cW), dtype=np.uint64)
        aff_p = np.empty(cn, dtype=np.int32)
        pa = np.empty(mp, dtype=np.int32)
        pb = np.empty(mp, dtype=np.int32)
        pkind = np.empty(mp, dtype=np.int8)
        pu = np.empty(mp, dtype=np.int32)
        pv = np.empty(mp, dtype=np.int32)
        paa = np.empty(mp, dtype=np.int32)
        buf = {
            'cap_N': cN, 'cap_n': cn, 'cap_W': cW, 'cap_mp': mp,
            'parent': parent, 'size': size, 'csex': csex, 'row': row, 'up': up, 'pin': pin,
            'cls': cls, 'mother': mother, 'father': father, 'qsex': qsex, 'qrow': qrow,
            'qpin': qpin, 'level': level, 'nor': nor, 'info': info, 'pairs': pairs,
            'cg': cg, 'pg': pg, 'flip': flip, 'rgs': rgs,
            'topo': topo, 'tpos': tpos, 'anc': anc, 'desc': desc,
            'aff_p': aff_p, 'pa': pa, 'pb': pb, 'pkind': pkind, 'pu': pu, 'pv': pv, 'paa': paa,
            'parent_p': parent.ctypes.data, 'size_p': size.ctypes.data,
            'csex_p': csex.ctypes.data, 'row_p': row.ctypes.data,
            'up_p': up.ctypes.data, 'pin_p': pin.ctypes.data,
            'cls_p': cls.ctypes.data, 'mother_p': mother.ctypes.data,
            'father_p': father.ctypes.data, 'qsex_p': qsex.ctypes.data,
            'qrow_p': qrow.ctypes.data, 'qpin_p': qpin.ctypes.data,
            'level_p': level.ctypes.data, 'nor_p': nor.ctypes.data,
            'info_p': info.ctypes.data, 'pairs_p': pairs.ctypes.data,
            'cg_p': cg.ctypes.data, 'pg_p': pg.ctypes.data,
            'flip_p': flip.ctypes.data, 'rgs_p': rgs.ctypes.data,
            'topo_p': topo.ctypes.data, 'tpos_p': tpos.ctypes.data,
            'anc_p': anc.ctypes.data, 'desc_p': desc.ctypes.data,
            'aff_p_p': aff_p.ctypes.data, 'pa_p': pa.ctypes.data, 'pb_p': pb.ctypes.data,
            'pkind_p': pkind.ctypes.data, 'pu_p': pu.ctypes.data, 'pv_p': pv.ctypes.data,
            'paa_p': paa.ctypes.data,
            'out_nc': ctypes.c_int32(0), 'out_ng': ctypes.c_int32(0),
            'out_naff': ctypes.c_int32(0),
            'out_ab_kind': ctypes.c_int8(0), 'out_ab_u': ctypes.c_int32(0),
            'out_ab_v': ctypes.c_int32(0), 'out_ab_aa': ctypes.c_int32(0),
            'out_mult': ctypes.c_uint64(0), 'out_ov': ctypes.c_int32(0),
        }
        _TLS.slots_buf = buf
    return buf


def _relabel_rows(L):
    """Renumber each row of an (I, N) label array by first appearance."""
    I, N = L.shape
    C = int(L.max()) + 1
    key = (np.arange(I, dtype=np.int64)[:, None] * C + L).ravel()
    uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
    row_u = uk // C
    order = np.argsort(first, kind='stable')
    rank = np.empty(uk.size, dtype=np.int64)
    rank[order] = np.arange(uk.size)
    start = np.searchsorted(np.sort(row_u), np.arange(I))
    return (rank - start[row_u])[inv.ravel()].reshape(I, N)


class Typer:
    """Pair relationship and ancestral-line typer on a `Quotient`, with C bitmask acceleration
    (`_BitmaskTyper`) or pure-Python memoized routes when `FSG_NO_KERNEL=1`."""

    def __new__(cls, q):
        if _slots_lib() is not None:
            return _BitmaskTyper(q)
        return super().__new__(cls)

    def __init__(self, q):
        self.q = q
        self.m = q.mother.tolist()
        self.f = q.father.tolist()
        self._R = {}
        self._kids = None
        self._desc = {}

    def is_ancestor_or_self(self, x, y):
        return y in self.routes(x)

    def ancestors(self, x):
        return set(self.routes(x))

    def all_pairs(self, nodes):
        nd = np.asarray(nodes, dtype=np.int64).tolist()
        n = len(nd)
        rel = {}
        for a in range(n):
            for b in range(a + 1, n):
                c = self.relationship(nd[a], nd[b])
                if c != _types.UNRELATED:
                    rel[(a, b)] = c
        return rel

    def routes(self, x):
        """{ancestor: [route, ...]} of node x, x itself with route ''; routes read outward."""
        R = self._R.get(x)
        if R is not None:
            return R
        R = {x: ['']}
        for par, c in ((self.m[x], 'm'), (self.f[x], 'f')):
            if par >= 0:
                for a, ps in self.routes(par).items():
                    R.setdefault(a, []).extend([c + p for p in ps])
        self._R[x] = R
        return R

    def descendants(self, x):
        """Set of nodes at or below x."""
        d = self._desc.get(x)
        if d is not None:
            return d
        if self._kids is None:
            kids = [[] for _ in self.m]
            for c, (a, b) in enumerate(zip(self.m, self.f)):
                if a >= 0:
                    kids[a].append(c)
                    kids[b].append(c)
            self._kids = kids
        d = {x}
        for c in self._kids[x]:
            d |= self.descendants(c)
        self._desc[x] = d
        return d

    def relationship(self, i, j):
        """Raw code of nodes (i, j) from i's point of view ('u{u}v{v}a{a}', 'UN' or 'CX')."""
        m, f = self.m, self.f
        if i == j:
            return _type_code_fast(0, 0, 1)
        Ri, Rj = self.routes(i), self.routes(j)
        common = set(Ri) & set(Rj)
        if not common:
            return _types.UNRELATED
        Rc = {c: self.routes(c) for c in common}
        mrca = [c for c in common if not any(c in Rc[d] for d in common if d != c)]
        for R in (Ri, Rj):
            for s in common:
                through = 0
                for c in mrca:
                    if s in Rc[c]:
                        through += len(R[c]) * len(Rc[c][s])
                if through != len(R[s]):
                    return _types.COMPLEX
        if any(len(Ri[c]) != 1 or len(Rj[c]) != 1 for c in mrca):
            return _types.COMPLEX
        if len(mrca) == 1:
            u, v, a = len(Ri[mrca[0]][0]), len(Rj[mrca[0]][0]), 1
        else:
            by_child = {}
            for c in mrca:
                p, q_ = Ri[c][0], Rj[c][0]
                if not p or not q_:
                    return _types.COMPLEX
                by_child.setdefault((p[:-1], q_[:-1]), []).append((p[-1], q_[-1]))
            for ends in by_child.values():
                if sorted(ends) != [('f', 'f'), ('m', 'm')]:
                    return _types.COMPLEX
            keys = list(by_child)
            if len(keys) == 1:
                p, q_ = keys[0]
                u, v, a = len(p) + 1, len(q_) + 1, 2
            elif len(keys) == 2 and all(len(p) == 1 and len(q_) == 1 for p, q_ in keys):
                u, v, a = 2, 2, 4
            else:
                return _types.COMPLEX
        if _n_wright_paths(m, f, i, j, Ri, Rj, common) != a:
            return _types.COMPLEX
        return _type_code_fast(u, v, a)

    def lines(self, i, j):
        """(most recent common ancestors, first step of i, first step of j) of related nodes:
        a first step is 'm' or 'f' when every route to the ancestors leaves through that
        parent (the relative is *sided*, `multiway.Structure`), else None."""
        Ri, Rj = self.routes(i), self.routes(j)
        common = set(Ri) & set(Rj)
        mrca = frozenset(c for c in common
                         if not any(c in self.routes(o) for o in common if o != c))
        out = []
        for R in (Ri, Rj):
            first = {r[0] if r else '' for c in mrca for r in R[c]}
            out.append(first.pop() if (len(first) == 1 and '' not in first) else None)
        return mrca, out[0], out[1]


class _BitmaskTyper:
    """C bitmask-accelerated pair relationship and lines typer on a Quotient."""

    def __init__(self, q):
        lib = _slots_lib()
        self._lib = lib
        self.q = q
        self.C = q.n_classes
        self.W = max((self.C + 63) >> 6, 1)
        qm, qf = q.mother, q.father
        if qm.dtype == np.int32 and qm.flags.c_contiguous and qf.dtype == np.int32 and qf.flags.c_contiguous:
            self.m = qm
            self.f = qf
            _, self._m_ptr, self._f_ptr, _, _, _ = q._c_ptrs()
        else:
            self.m = np.ascontiguousarray(qm, dtype=np.int32)
            self.f = np.ascontiguousarray(qf, dtype=np.int32)
            self._m_ptr = self.m.ctypes.data
            self._f_ptr = self.f.ctypes.data
        self.topo = np.empty(self.C, dtype=np.int32)
        self.topo_pos = np.empty(self.C, dtype=np.int32)
        self.anc = np.empty((self.C, self.W), dtype=np.uint64)
        self.desc = np.empty((self.C, self.W), dtype=np.uint64)
        self._topo_ptr = self.topo.ctypes.data
        self._tpos_ptr = self.topo_pos.ctypes.data
        self._anc_ptr = self.anc.ctypes.data
        self._desc_ptr = self.desc.ctypes.data
        rc = lib.ped_typer_init(
            self.C, self.W, self._m_ptr, self._f_ptr,
            self._topo_ptr, self._tpos_ptr,
            self._anc_ptr, self._desc_ptr,
        )
        if rc != 0:
            raise ValueError('the pedigree has a cycle')
        self._ou = ctypes.c_int32(0)
        self._ov = ctypes.c_int32(0)
        self._oa = ctypes.c_int32(0)
        self._olen = ctypes.c_int32(0)
        self._obuf = None
        self._mrca_buf = None
        self._onm = ctypes.c_int32(0)
        self._ofa = ctypes.c_int8(0)
        self._ofb = ctypes.c_int8(0)
        self._R = None
        self._desc_cache = {}
        self._anc_cache = {}

    def relationship(self, i, j):
        rc = self._lib.ped_typer_rel(
            self.C, self.W, self._m_ptr, self._f_ptr,
            self._topo_ptr, self._tpos_ptr, self._anc_ptr, self._desc_ptr,
            int(i), int(j),
            ctypes.byref(self._ou), ctypes.byref(self._ov), ctypes.byref(self._oa),
            None, 0, None,
        )
        if rc == 0:
            return _types.UNRELATED
        if rc < 0:
            return _types.COMPLEX
        return _type_code_fast(self._ou.value, self._ov.value, self._oa.value)

    def relationship_with_orient(self, i, j):
        if self._obuf is None:
            self._obuf = ctypes.create_string_buffer(max(self.C + 1, 64))
        rc = self._lib.ped_typer_rel(
            self.C, self.W, self._m_ptr, self._f_ptr,
            self._topo_ptr, self._tpos_ptr, self._anc_ptr, self._desc_ptr,
            int(i), int(j),
            ctypes.byref(self._ou), ctypes.byref(self._ov), ctypes.byref(self._oa),
            self._obuf, len(self._obuf), ctypes.byref(self._olen),
        )
        if rc == 0:
            return _types.UNRELATED, ''
        if rc < 0:
            return _types.COMPLEX, ''
        orient = self._obuf.raw[:self._olen.value].decode('ascii') if self._olen.value else ''
        return _type_code_fast(self._ou.value, self._ov.value, self._oa.value), orient

    def all_pairs(self, nodes):
        """{(a, b): raw_code} for all related pairs 0 <= a < b < len(nodes)."""
        nd = np.ascontiguousarray(nodes, dtype=np.int32)
        np_ = int(nd.size)
        m = np_ * (np_ - 1) // 2
        if m == 0:
            return {}
        buf = _scratch(self.C, np_)
        self._lib.ped_typer_all_pairs(
            self.C, self.W, self._m_ptr, self._f_ptr,
            self._topo_ptr, self._tpos_ptr, self._anc_ptr, self._desc_ptr,
            nd.ctypes.data, np_,
            buf['pkind_p'], buf['pu_p'], buf['pv_p'], buf['paa_p'],
        )
        rel = {}
        k_l = buf['pkind'][:m].tolist()
        u_l = buf['pu'][:m].tolist()
        v_l = buf['pv'][:m].tolist()
        a_l = buf['paa'][:m].tolist()
        idx = 0
        for a in range(np_):
            for b in range(a + 1, np_):
                kv = k_l[idx]
                if kv > 0:
                    rel[(a, b)] = _type_code_fast(u_l[idx], v_l[idx], a_l[idx])
                elif kv < 0:
                    rel[(a, b)] = _types.COMPLEX
                idx += 1
        return rel

    def child_affected_rels(self, q0_cls, nodes, *, q0_cls_p=None, nodes_p=None):
        """(aff_people_list, [(a, b, raw_code), ...]) for all affected related pairs in child()."""
        q_cls = self.q.cls
        q_cls_p = self.q._c_ptrs()[0]
        if q0_cls_p is None:
            q0_cls_p = q0_cls.ctypes.data
        if nodes_p is not None:
            np_ = int(nodes.size)
            nd_p = nodes_p
        elif nodes.dtype == np.int32 and nodes.flags.c_contiguous:
            np_ = int(nodes.size)
            nd_p = nodes.ctypes.data
        else:
            nd = np.ascontiguousarray(nodes, dtype=np.int32)
            np_ = int(nd.size)
            nd_p = nd.ctypes.data
        buf = _scratch(int(q_cls.size), np_)
        npairs = int(self._lib.ped_child_affected_rels(
            int(q_cls.size), self.C, self.W,
            q_cls_p, q0_cls_p,
            self._m_ptr, self._f_ptr,
            self._topo_ptr, self._tpos_ptr, self._anc_ptr, self._desc_ptr,
            nd_p, np_,
            buf['aff_p_p'], ctypes.byref(buf['out_naff']),
            buf['pa_p'], buf['pb_p'], buf['pkind_p'],
            buf['pu_p'], buf['pv_p'], buf['paa_p'],
        ))
        naff = int(buf['out_naff'].value)
        aff_people = buf['aff_p'][:naff].tolist()
        if npairs <= 0:
            return aff_people, []
        pa_l = buf['pa'][:npairs].tolist()
        pb_l = buf['pb'][:npairs].tolist()
        k_l = buf['pkind'][:npairs].tolist()
        u_l = buf['pu'][:npairs].tolist()
        v_l = buf['pv'][:npairs].tolist()
        a_l = buf['paa'][:npairs].tolist()
        out = []
        for idx in range(npairs):
            kv = k_l[idx]
            if kv > 0:
                code = _type_code_fast(u_l[idx], v_l[idx], a_l[idx])
            elif kv < 0:
                code = _types.COMPLEX
            else:
                code = _types.UNRELATED
            out.append((pa_l[idx], pb_l[idx], code))
        return aff_people, out

    def lines(self, i, j):
        if self._mrca_buf is None:
            self._mrca_buf = np.empty(max(self.C, 1), dtype=np.int32)
        self._lib.ped_typer_lines(
            self.C, self.W, self._m_ptr, self._f_ptr,
            self._topo_ptr, self._tpos_ptr, self._anc_ptr, self._desc_ptr,
            int(i), int(j),
            self._mrca_buf.ctypes.data, ctypes.byref(self._onm),
            ctypes.byref(self._ofa), ctypes.byref(self._ofb),
        )
        nm = self._onm.value
        mrca = frozenset(self._mrca_buf[:nm].tolist())
        fa = None if self._ofa.value < 0 else ('m' if self._ofa.value == 0 else 'f')
        fb = None if self._ofb.value < 0 else ('m' if self._ofb.value == 0 else 'f')
        return mrca, fa, fb

    def is_ancestor_or_self(self, x, y):
        tx = int(self.topo_pos[x])
        ty = int(self.topo_pos[y])
        return bool((int(self.anc[tx, ty >> 6]) >> (ty & 63)) & 1)

    def _mask_to_set(self, row):
        out = set()
        topo = self.topo
        for w in range(self.W):
            word = int(row[w])
            base = w << 6
            while word:
                lsb = word & -word
                out.add(int(topo[base + lsb.bit_length() - 1]))
                word ^= lsb
        return out

    def descendants(self, x):
        x = int(x)
        d = self._desc_cache.get(x)
        if d is None:
            d = self._mask_to_set(self.desc[int(self.topo_pos[x])])
            self._desc_cache[x] = d
        return d

    def ancestors(self, x):
        x = int(x)
        a = self._anc_cache.get(x)
        if a is None:
            a = self._mask_to_set(self.anc[int(self.topo_pos[x])])
            self._anc_cache[x] = a
        return a

    def routes(self, x):
        """Fallback route dict on demand (only if a caller inspects route strings)."""
        if self._R is None:
            self._R = {}
            self._ml = self.m.tolist()
            self._fl = self.f.tolist()
        R = self._R.get(x)
        if R is not None:
            return R
        R = {x: ['']}
        for par, c in ((self._ml[x], 'm'), (self._fl[x], 'f')):
            if par >= 0:
                for a, ps in self.routes(par).items():
                    R.setdefault(a, []).extend([c + p for p in ps])
        self._R[x] = R
        return R


class PartitionConflict(ValueError):
    """An identification breaks a constraint.  `reason` is 'sampled' (two sampled people in
    one class), 'sex', 'cycle' or 'age'."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


# ---- slots -----------------------------------------------------------------------------------

def n_slots(depth=DEFAULT_DEPTH):
    """Slots per person at depth D: 2**(D + 1) - 1."""
    return 2 ** (int(depth) + 1) - 1


def slot_depth(k):
    """Generations from the person to the slot of heap index k (0 for the person)."""
    return (int(k) + 1).bit_length() - 1


def path_index(path):
    """Heap index of a path of 'M'/'F' read from the person outward ('' -> 0, 'M' -> 1,
    'F' -> 2, 'MM' -> 3, 'MF' -> 4, ...)."""
    k = 0
    for c in str(path).upper():
        if c == 'M':
            k = 2 * k + 1
        elif c == 'F':
            k = 2 * k + 2
        else:
            raise ValueError('a slot path is made of M and F, got %r' % (path,))
    return k


def _slot_path_compute(k):
    k = int(k)
    out = []
    while k > 0:
        p = (k - 1) // 2
        out.append('M' if k == 2 * p + 1 else 'F')
        k = p
    return ''.join(reversed(out))


_SLOT_PATHS = tuple(_slot_path_compute(k) for k in range(128))


def slot_path(k):
    """The path ('' or 'M'/'F' letters, read outward) of heap index k."""
    ki = int(k)
    if 0 <= ki < 128:
        return _SLOT_PATHS[ki]
    return _slot_path_compute(ki)


class _Layout:
    """Static arrays of a slot layout (n people, depth D), shared by every partition of it."""

    _cache = {}

    def __init__(self, n, depth):
        S = n_slots(depth)
        self.n, self.depth, self.S, self.N = n, depth, S, n * S
        k = np.arange(S)
        dep = np.array([slot_depth(x) for x in range(S)])
        self.k = np.tile(k, n)
        self.person = np.repeat(np.arange(n), S)
        self.inner_k = k[dep < depth]                      # heap indices with parent slots
        inner = (dep < depth)[self.k]
        self.inner = np.flatnonzero(inner)                 # global slots with parent slots
        base = self.person[self.inner] * S
        self.mslot = base + 2 * self.k[self.inner] + 1
        self.fslot = base + 2 * self.k[self.inner] + 2
        self.self_slots = np.arange(n) * S
        # role sex of the parent slots: 0 for mother (odd k), 1 for father (even k > 0)
        role = np.where(self.k % 2 == 1, 0, 1).astype(np.int8)
        role[self.k == 0] = -1
        self.role = role
        self.init_parent = np.arange(self.N, dtype=np.int32)
        self.init_size = np.ones(self.N, dtype=np.int32)
        rows = np.full(self.N, -1, dtype=np.int32)
        rows[self.self_slots] = np.arange(n, dtype=np.int32)
        self.init_row = rows
        up = np.full(self.N, -1, dtype=np.int32)
        up[self.inner] = self.inner.astype(np.int32)
        self.init_up = up
        self.init_pin = np.zeros(self.N, dtype=np.uint8)

    @classmethod
    def get(cls, n, depth):
        key = (n, depth)
        if key not in cls._cache:
            cls._cache[key] = cls(n, depth)
        return cls._cache[key]


def _sex_array(sex, n):
    if sex is None:
        return np.full(n, _schema.SEX_UNKNOWN, dtype=np.int8)
    s = np.asarray(sex)
    if s.shape != (n,):
        raise ValueError('sex must have one entry per sampled person (%d)' % n)
    if not np.isin(s, (-1, 0, 1)).all():
        raise ValueError('sex is coded 0 female, 1 male, -1 unknown')
    return s.astype(np.int8)


def _year_array(birth_year, n):
    if birth_year is None:
        return np.full(n, np.nan)
    b = np.asarray(birth_year, dtype=np.float64)
    if b.shape != (n,):
        raise ValueError('birth_year must have one entry per sampled person (%d)' % n)
    return b.copy()


def _rgs_key(labels):
    """Key of a partition given as a label per slot: labels renumbered by first appearance
    (a restricted growth string), as big-endian bytes, so equal partitions give equal keys and
    bytes order is lexicographic order."""
    labels = np.asarray(labels)
    uniq, first, inv = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(uniq.size, dtype=np.int64)
    rank[np.argsort(first, kind='stable')] = np.arange(uniq.size)
    return rank[inv.ravel()].astype('>i4').tobytes()


# ---- kinship on parent arrays -------------------------------------------------------------------

def _as_parents(mother, father):
    m = np.ascontiguousarray(np.asarray(mother, dtype=np.int64).ravel())
    f = np.ascontiguousarray(np.asarray(father, dtype=np.int64).ravel())
    if m.size != f.size:
        raise ValueError('mother and father must have the same length')
    n = m.size
    for name, p in (('mother', m), ('father', f)):
        if ((p < -1) | (p >= n)).any():
            raise ValueError('%s must hold -1 or an index in [0, %d)' % (name, n))
        if (p == np.arange(n)).any():
            raise ValueError('a person cannot be their own %s' % name)
    both = (m >= 0) & (f >= 0)
    if (m[both] == f[both]).any():
        raise ValueError('mother and father of a person must differ')
    return m, f


def _closure(m, f, nodes):
    """Sorted nodes and all their ancestors."""
    n = m.size
    if n <= 1024:
        ml, fl = m.tolist(), f.tolist()
        seen = [False] * n
        stack = []
        for x in np.asarray(nodes, dtype=np.int64).ravel().tolist():
            if not seen[x]:
                seen[x] = True
                stack.append(x)
        i = 0
        while i < len(stack):
            u = stack[i]
            i += 1
            mu = ml[u]
            if mu >= 0 and not seen[mu]:
                seen[mu] = True
                stack.append(mu)
            fu = fl[u]
            if fu >= 0 and not seen[fu]:
                seen[fu] = True
                stack.append(fu)
        stack.sort()
        return np.array(stack, dtype=np.int64)
    seen = np.zeros(n, dtype=bool)
    front = np.unique(np.asarray(nodes, dtype=np.int64))
    while front.size:
        seen[front] = True
        par = np.concatenate([m[front], f[front]])
        par = par[par >= 0]
        front = np.unique(par[~seen[par]])
    return np.flatnonzero(seen)


def _henderson_dense_fast(m, f, Q):
    """Exact dense (k, k) kinship matrix among query nodes `Q` via C kernel (falling back
    to Python `_Henderson` when `FSG_NO_KERNEL=1` or closure exceeds `_DENSE_MAX`)."""
    Q = np.asarray(Q, dtype=np.int64).ravel()
    k = Q.size
    if k == 0:
        return np.zeros((0, 0), dtype=np.float64)
    lib = _slots_lib()
    if lib is not None:
        m32 = np.ascontiguousarray(m, dtype=np.int32)
        f32 = np.ascontiguousarray(f, dtype=np.int32)
        q32 = np.ascontiguousarray(Q, dtype=np.int32)
        phi = np.empty((k, k), dtype=np.float64)
        rc = lib.ped_henderson_dense(
            int(m32.size), m32.ctypes.data, f32.ctypes.data,
            int(k), q32.ctypes.data, _DENSE_MAX,
            phi.ctypes.data,
        )
        if rc == 0:
            return phi
        if rc == -1:
            raise ValueError('the pedigree has a cycle (someone is their own ancestor)')
    return _Henderson(m, f, Q).dense_matrix(Q)


class _Henderson:
    """T, D and F over the ancestral closure of `nodes` (module notes)."""

    def __init__(self, m, f, nodes):
        clo = _closure(m, f, nodes)
        nc = clo.size
        pos = np.full(m.size, -1, dtype=np.int64)
        pos[clo] = np.arange(nc)
        lm = np.where(m[clo] >= 0, pos[np.maximum(m[clo], 0)], -1)
        lf = np.where(f[clo] >= 0, pos[np.maximum(f[clo], 0)], -1)
        lev = np.zeros(nc, dtype=np.int64)
        hm, hf = lm >= 0, lf >= 0
        for _ in range(nc + 2):
            new = np.zeros(nc, dtype=np.int64)
            new[hm] = lev[lm[hm]] + 1
            new[hf] = np.maximum(new[hf], lev[lf[hf]] + 1)
            if np.array_equal(new, lev):
                break
            lev = new
        else:
            raise ValueError('the pedigree has a cycle (someone is their own ancestor)')
        order = np.argsort(lev, kind='stable')
        rank = np.empty(nc, dtype=np.int64)
        rank[order] = np.arange(nc)
        lm = np.where(lm[order] >= 0, rank[np.maximum(lm[order], 0)], -1)
        lf = np.where(lf[order] >= 0, rank[np.maximum(lf[order], 0)], -1)
        lev = lev[order]
        self.nodes = clo[order]
        self.pos = np.full(m.size, -1, dtype=np.int64)
        self.pos[self.nodes] = np.arange(nc)
        F = np.zeros(nc)
        D = np.ones(nc)
        bounds = np.searchsorted(lev, np.arange(int(lev.max(initial=0)) + 2))
        self.dense = nc <= _DENSE_MAX
        T = np.zeros((nc, nc)) if self.dense else sp.csr_matrix((0, nc))
        for L in range(len(bounds) - 1):
            a, b = int(bounds[L]), int(bounds[L + 1])
            k = b - a
            if k == 0:
                continue
            pm, pf = lm[a:b], lf[a:b]
            if self.dense:
                # T_x = e_x + (T_M(x) + T_F(x)) / 2, the parents' rows already final
                T[np.arange(a, b), np.arange(a, b)] = 1.0
                if L > 0:
                    for par in (pm, pf):
                        h = np.flatnonzero(par >= 0)
                        T[a + h, :a] += 0.5 * T[par[h], :a]
                Tp = T
            else:
                ident = sp.csr_matrix((np.ones(k), (np.arange(k), np.arange(a, b))),
                                      shape=(k, nc))
                if L == 0:
                    Tl = ident
                else:
                    r = np.concatenate([np.flatnonzero(pm >= 0), np.flatnonzero(pf >= 0)])
                    c = np.concatenate([pm[pm >= 0], pf[pf >= 0]])
                    Sel = sp.csr_matrix((np.full(r.size, 0.5), (r, c)), shape=(k, a))
                    Tl = (Sel @ T[:a] + ident).tocsr()
                Tp = T
            if L > 0:
                both = np.flatnonzero((pm >= 0) & (pf >= 0))
                if both.size:
                    if self.dense:
                        X = Tp[pm[both], :a] * Tp[pf[both], :a]
                        F[a + both] = 0.5 * (X @ D[:a])
                    else:
                        X = Tp[pm[both]].multiply(Tp[pf[both]])
                        F[a + both] = 0.5 * np.asarray(X @ D).ravel()
                Fm = np.where(pm >= 0, F[np.maximum(pm, 0)], -1.0)
                Ff = np.where(pf >= 0, F[np.maximum(pf, 0)], -1.0)
                D[a:b] = 1.0 - (2.0 + Fm + Ff) / 4.0
            if not self.dense:
                T = sp.vstack([T, Tl], format='csr')
        self.T, self.D, self.F = T, D, F

    def rows(self, nodes):
        return self.T[self.pos[np.asarray(nodes, dtype=np.int64)]]

    def pairs(self, a, b):
        if self.dense:
            return 0.5 * ((self.rows(a) * self.rows(b)) @ self.D)
        X = self.rows(a).multiply(self.rows(b))
        return 0.5 * np.asarray(X @ self.D).ravel()

    def matrix(self, nodes):
        """Kinship among nodes, a scipy csr matrix (zeros not stored)."""
        Tq = self.rows(nodes)
        if self.dense:
            return sp.csr_matrix(0.5 * ((Tq * self.D) @ Tq.T))
        K = (0.5 * (Tq @ sp.diags(self.D) @ Tq.T)).tocsr()
        K.eliminate_zeros()
        return K

    def dense_matrix(self, nodes):
        """Dense (k, k) kinship matrix among nodes."""
        if self.dense:
            Tq = self.rows(nodes)
            return 0.5 * ((Tq * self.D) @ Tq.T)
        return self.matrix(nodes).toarray()


def kinship_pairs(mother, father, a, b):
    """Pedigree kinship $\\phi(a_k, b_k)$ of each pair, exact (module notes).

    mother, father   (N,) int: parents of every node, -1 when unknown (founders)
    a, b             int arrays of nodes, broadcast against each other
    Returns a float array of the broadcast shape; $\\phi(x, x) = (1 + F_x)/2$."""
    m, f = _as_parents(mother, father)
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
    shape = a.shape
    a, b = a.ravel(), b.ravel()
    if not a.size:
        return np.zeros(shape)
    H = _Henderson(m, f, np.concatenate([a, b]))
    return H.pairs(a, b).reshape(shape)


def kinship_matrix(mother, father, nodes):
    """Sparse pedigree kinship matrix (scipy csr, k x k) among `nodes`; zeros not stored."""
    m, f = _as_parents(mother, father)
    nodes = np.asarray(nodes, dtype=np.int64).ravel()
    if not nodes.size:
        return sp.csr_matrix((0, 0))
    return _Henderson(m, f, nodes).matrix(nodes)


def inbreeding(mother, father, nodes):
    """Inbreeding coefficient $F_x = \\phi(M(x), F(x))$ of each node (0 for a founder)."""
    m, f = _as_parents(mother, father)
    nodes = np.asarray(nodes, dtype=np.int64).ravel()
    if not nodes.size:
        return np.zeros(0)
    H = _Henderson(m, f, nodes)
    return H.F[H.pos[nodes]]


# ---- pair types on parent arrays --------------------------------------------------------------

def _routes_up(m, f, x, max_depth=None):
    """{ancestor: [route, ...]} of x within max_depth steps, x itself with route ''; a route is
    a string of 'm'/'f' from x outward."""
    out = {x: ['']}
    front = {x: ['']}
    d = 0
    limit = len(m) + 1
    while front and (max_depth is None or d < max_depth):
        if d > limit:
            raise ValueError('the pedigree has a cycle')
        nxt = {}
        for y, ps in front.items():
            for par, c in ((m[y], 'm'), (f[y], 'f')):
                if par >= 0:
                    nxt.setdefault(par, []).extend(p + c for p in ps)
        for y, ps in nxt.items():
            out.setdefault(y, []).extend(ps)
        front = nxt
        d += 1
    return out


def relationship(mother, father, i, j, *, max_depth=None, _lists=None):
    """Type of the pair (i, j) of nodes of a pedigree, from i's point of view (module notes).

    Returns (code, orientation): code is 'u{u}v{v}a{a}' (raw, any u and v; 'u0v0a1' when
    i == j), 'UN' or 'CX'; orientation is the sexes on i's side, '' when it does not apply.
    max_depth limits the routes followed (generations above i, j and the common ancestors),
    for deep pedigrees; None follows all of them."""
    if _lists is None:
        m, f = _as_parents(mother, father)
        m, f = m.tolist(), f.tolist()
    else:
        m, f = _lists
    i, j = int(i), int(j)
    if i == j:
        return _types.type_code(0, 0, 1), ''
    Ri = _routes_up(m, f, i, max_depth)
    Rj = _routes_up(m, f, j, max_depth)
    common = set(Ri) & set(Rj)
    if not common:
        return _types.UNRELATED, ''
    Rc = {c: _routes_up(m, f, c, max_depth) for c in common}
    mrca = [c for c in common
            if not any(c in Rc[d] for d in common if d != c)]
    # every route from i (from j) to a common ancestor passes through exactly one MRCA
    for R in (Ri, Rj):
        for s in common:
            through = 0
            for c in mrca:
                if s in Rc[c]:
                    for p in R[c]:
                        for q in Rc[c][s]:
                            if max_depth is None or len(p) + len(q) <= max_depth:
                                through += 1
            if through != len(R[s]):
                return _types.COMPLEX, ''
    if any(len(Ri[c]) != 1 or len(Rj[c]) != 1 for c in mrca):
        return _types.COMPLEX, ''
    if len(mrca) == 1:
        p, q = Ri[mrca[0]][0], Rj[mrca[0]][0]
        u, v, a, orient = len(p), len(q), 1, p
    else:
        # couples: two MRCAs reached through the same person on i's side and on j's side
        by_child = {}
        for c in mrca:
            p, q = Ri[c][0], Rj[c][0]
            if not p or not q:
                return _types.COMPLEX, ''
            by_child.setdefault((p[:-1], q[:-1]), []).append((p[-1], q[-1]))
        for ends in by_child.values():
            if sorted(ends) != [('f', 'f'), ('m', 'm')]:
                return _types.COMPLEX, ''
        keys = list(by_child)
        if len(keys) == 1:
            p, q = keys[0]
            u, v, a, orient = len(p) + 1, len(q) + 1, 2, p
        elif len(keys) == 2 and all(len(p) == 1 and len(q) == 1 for p, q in keys):
            u, v, a, orient = 2, 2, 4, ''
        else:
            return _types.COMPLEX, ''
    # no further line: the pair has exactly a Wright paths (routes up to a common ancestor
    # that meet only there).  More means the members of a couple are related, or the two
    # couples of double first cousins are; an inbred MRCA adds no path and keeps the type
    if _n_wright_paths(m, f, i, j, Ri, Rj, common) != a:
        return _types.COMPLEX, ''
    return _types.type_code(u, v, a), orient


def _route_nodes(m, f, x, route):
    out = [x]
    for c in route:
        x = m[x] if c == 'm' else f[x]
        out.append(x)
    return out


def _n_wright_paths(m, f, i, j, Ri, Rj, common):
    """Number of pairs of routes (i up to s, j up to s), s a common ancestor, that share no
    person but s."""
    n = 0
    for s in common:
        side = [set(_route_nodes(m, f, i, p)[:-1]) for p in Ri[s]]
        for q in Rj[s]:
            nq = _route_nodes(m, f, j, q)[:-1]
            n += sum(1 for sp in side if sp.isdisjoint(nq))
    return n


def to_type_space(code, d_max=None):
    """Map a raw code of `relationship` to the version-1 type space: explicit types are kept,
    any other u{u}v{v}a{a} becomes its degree class 'deg{d}', or 'UN' (background) when the
    degree exceeds d_max (None: no limit).  'UN' and 'CX' are kept."""
    if code in _types.TYPES:
        return code
    u, v, a = _types.parse_code(code)
    d = _types.degree_of_kinship(a * 0.5 ** (u + v + 1))
    if d_max is not None and d > int(d_max):
        return _types.UNRELATED
    return _types.degree_class(d)


# ---- the partition ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Quotient:
    """The quotient pedigree of a partition: one node per class.

    cls         (n * S,) class of every slot; classes are numbered by their first slot, so
                this array is also the partition's canonical labeling
    mother, father   (C,) parent class of each class, -1 for none (a founder)
    sex         (C,) int8 sex of each class (from the slot roles and the sampled people)
    row         (C,) sampled row in the class, -1 for a latent person
    pinned      (C,) bool, orientation pinned by `Partition.orient`
    level       (C,) generations above the founders (longest path)
    node_of_row (n,) class of each sampled person
    """
    cls: np.ndarray
    mother: np.ndarray
    father: np.ndarray
    sex: np.ndarray
    row: np.ndarray
    pinned: np.ndarray
    level: np.ndarray
    node_of_row: np.ndarray
    _cptrs: object = field(default=None, init=False, repr=False, compare=False)
    _qpin_u8: object = field(default=None, init=False, repr=False, compare=False)

    @property
    def n_classes(self):
        return len(self.mother)

    def _c_ptrs(self):
        ptrs = self._cptrs
        if ptrs is None:
            qpin_u8 = self.pinned.view(np.uint8)
            ptrs = (
                self.cls.ctypes.data,
                self.mother.ctypes.data,
                self.father.ctypes.data,
                self.row.ctypes.data,
                qpin_u8.ctypes.data,
                self.node_of_row.ctypes.data,
            )
            object.__setattr__(self, '_qpin_u8', qpin_u8)
            object.__setattr__(self, '_cptrs', ptrs)
        return ptrs


@dataclass(frozen=True)
class Couple:
    """A couple of the quotient: the parent classes of `children` (classes), its mirror group,
    and whether the group is oriented (module notes)."""
    mother: int
    father: int
    children: tuple
    group: int
    oriented: bool


class Partition:
    """A pedigree hypothesis on n sampled people as a partition of their slots (module notes).

    Partition(n, sex=None, birth_year=None, *, depth=3, min_gap=13.0) is "everyone unrelated".
    sex is int8 per sampled person (0 female, 1 male, -1 unknown), birth_year a float per
    person (NaN unknown).  Slots are global indices (`slot(i, path)`).

    building     generators(i, j, code), identify(s, t), identify_all(pairs) (in place,
                 PartitionConflict), with_identified(pairs) (new or None), orient(s),
                 from_parents(mother, father, rows, ...) (a known pedigree)
    reading      same(s, t), quotient(), relationship(i, j), pair_type(i, j, d_max),
                 pair_types(d_max), kinship(i, j), kinship_slots(s, t), kinship_matrix()
    couples      couples(), mirror_groups(), multiplicity(), canonical_key(), canonical(),
                 key() (exact, labels as given)
    output       names(iids), pedigree_table(iids, block=, pedigree=, latent=)
    """

    def __init__(self, n, sex=None, birth_year=None, *, depth=DEFAULT_DEPTH,
                 min_gap=DEFAULT_MIN_GAP):
        n, depth = int(n), int(depth)
        if n < 0:
            raise ValueError('n must be non-negative')
        if depth < 1:
            raise ValueError('depth must be at least 1')
        L = _Layout.get(n, depth)
        self.n, self.depth, self.S = n, depth, L.S
        self.sex = _sex_array(sex, n)
        self.birth_year = np.ascontiguousarray(_year_array(birth_year, n), dtype=np.float64)
        self._has_ages = bool(n and not np.isnan(self.birth_year).all())
        self.min_gap = float(min_gap)
        self._L = L
        role = L.role.copy()
        role[L.self_slots] = self.sex
        self._parent = L.init_parent.copy()
        self._size = L.init_size.copy()
        self._csex = role
        self._row = L.init_row.copy()
        self._up = L.init_up.copy()
        self._pin = L.init_pin.copy()
        self._q = None
        self._H = None
        self._ty = None
        self._canon = None
        self._cptrs = None

    def _p_ptrs(self):
        ptrs = self._cptrs
        if ptrs is None:
            ptrs = (
                self._parent.ctypes.data,
                self._size.ctypes.data,
                self._csex.ctypes.data,
                self._row.ctypes.data,
                self._up.ctypes.data,
                self._pin.ctypes.data,
                self.sex.ctypes.data,
                self.birth_year.ctypes.data if self._has_ages else None,
            )
            self._cptrs = ptrs
        return ptrs

    def __getstate__(self):
        """Compact pickle state: skips cached `_Layout` tables (`_L`) and lazily rebuilt
        `_q`, `_H`, `_ty`, storing only the compact union-find arrays and canonical flag."""
        return (
            self.n,
            self.depth,
            self.min_gap,
            self.sex.tobytes(),
            self.birth_year.tobytes() if self._has_ages else None,
            self._parent.tobytes(),
            self._size.tobytes(),
            self._csex.tobytes(),
            self._row.tobytes(),
            self._up.tobytes(),
            self._pin.tobytes() if self._pin.any() else None,
            self._canon is self,
        )

    def __setstate__(self, state):
        (n, depth, min_gap, sex_b, by_b, parent_b, size_b, csex_b,
         row_b, up_b, pin_b, is_canon) = state
        L = _Layout.get(n, depth)
        self.n, self.depth, self.S = n, depth, L.S
        self.min_gap = float(min_gap)
        self._L = L
        self.sex = np.frombuffer(sex_b, dtype=np.int8).copy()
        if by_b is None:
            self.birth_year = np.full(n, np.nan, dtype=np.float64)
            self._has_ages = False
        else:
            self.birth_year = np.frombuffer(by_b, dtype=np.float64).copy()
            self._has_ages = True
        self._parent = np.frombuffer(parent_b, dtype=np.int32).copy()
        self._size = np.frombuffer(size_b, dtype=np.int32).copy()
        self._csex = np.frombuffer(csex_b, dtype=np.int8).copy()
        self._row = np.frombuffer(row_b, dtype=np.int32).copy()
        self._up = np.frombuffer(up_b, dtype=np.int32).copy()
        if pin_b is None:
            self._pin = np.zeros(L.N, dtype=np.uint8)
        else:
            self._pin = np.frombuffer(pin_b, dtype=np.uint8).copy()
        self._q = None
        self._H = None
        self._ty = None
        self._canon = self if is_canon else None
        self._cptrs = None

    # -- basics ------------------------------------------------------------------------------

    @property
    def n_slots(self):
        return self._L.N

    def slot(self, i, path=''):
        """Global index of the slot `path` of sampled person i."""
        i, k = int(i), path_index(path)
        if not 0 <= i < self.n:
            raise IndexError('person %d out of range' % i)
        if slot_depth(k) > self.depth:
            raise ValueError('path %r is deeper than the partition (depth %d)' % (path, self.depth))
        return i * self.S + k

    def slot_name(self, s):
        """(person, path) of a global slot."""
        s = int(s)
        return s // self.S, slot_path(s % self.S)

    def copy(self):
        p = Partition.__new__(Partition)
        p.__dict__.update(self.__dict__)
        p._parent = self._parent.copy()
        p._size = self._size.copy()
        p._csex = self._csex.copy()
        p._row = self._row.copy()
        p._up = self._up.copy()
        p._pin = self._pin.copy()
        p._canon = None
        p._cptrs = None
        return p

    def find(self, s):
        """Root slot of the class of slot s."""
        par = self._parent
        s = int(s)
        p = int(par[s])
        while p != s:
            gp = int(par[p])
            par[s] = gp
            s = gp
            p = int(par[s])
        return s

    def same(self, s, t):
        """True when slots s and t are the same person under this hypothesis."""
        return self.find(int(s)) == self.find(int(t))

    def key(self):
        """Bytes identifying this partition exactly (labels as given)."""
        return self.quotient().cls.astype('>i4').tobytes()

    def __eq__(self, other):
        return (isinstance(other, Partition) and other.n == self.n
                and other.depth == self.depth and other.key() == self.key())

    def __hash__(self):
        return hash(self.key())

    # -- identifications ---------------------------------------------------------------------

    def _identify_c(self, pairs, *, raise_conflict):
        lib = _slots_lib()
        L = self._L
        N = L.N
        buf = _scratch(N, self.n)
        if isinstance(pairs, np.ndarray) and pairs.ndim == 2 and pairs.shape[1] == 2:
            m = int(pairs.shape[0])
            p_arr = np.ascontiguousarray(pairs.ravel(), dtype=np.int32)
            p_ptr = p_arr.ctypes.data if m else None
        else:
            plist = pairs if isinstance(pairs, (list, tuple)) else list(pairs)
            m = len(plist)
            if m * 2 > buf['pairs'].size:
                buf['pairs'] = np.empty(max(m * 2, buf['pairs'].size * 2), dtype=np.int32)
                buf['pairs_p'] = buf['pairs'].ctypes.data
            p_arr = buf['pairs']
            for idx, (s, t) in enumerate(plist):
                p_arr[2 * idx] = int(s)
                p_arr[2 * idx + 1] = int(t)
            p_ptr = buf['pairs_p'] if m else None
        par_p, sz_p, csex_p, row_p, up_p, pin_p, _, by_p = self._p_ptrs()
        rc = lib.ped_identify_and_quotient(
            self.n, self.S,
            par_p, sz_p, csex_p, row_p, up_p, pin_p,
            by_p, 1 if self._has_ages else 0, self.min_gap,
            p_ptr, m,
            buf['parent_p'], buf['size_p'], buf['csex_p'],
            buf['row_p'], buf['up_p'], buf['pin_p'],
            buf['cls_p'], buf['mother_p'], buf['father_p'],
            buf['qsex_p'], buf['qrow_p'], buf['qpin_p'],
            buf['level_p'], buf['nor_p'],
            ctypes.byref(buf['out_nc']), buf['info_p'],
        )
        if rc == 0:
            return self._materialize_from_scratch(buf, int(buf['out_nc'].value))
        if rc == -1:
            raise IndexError('slot out of range')
        if rc == -2:
            raise MemoryError('ped_identify_and_quotient out of memory')
        if not raise_conflict:
            return None
        info0, info1 = int(buf['info'][0]), int(buf['info'][1])
        if rc == 1:
            raise PartitionConflict('sampled', 'sampled people %d and %d would be one person'
                                    % (info0, info1))
        if rc == 2:
            raise PartitionConflict('sex', 'slots %s and %s have different sexes'
                                    % (self.slot_name(info0), self.slot_name(info1)))
        if rc == 3:
            raise PartitionConflict('cycle', 'someone would be their own ancestor')
        raise PartitionConflict('age', 'birth years leave no room for a parent at least '
                                '%g years older than the child' % self.min_gap)

    def _materialize_from_scratch(self, buf, nc):
        """Copy Partition + Quotient arrays out of thread-local scratch buffer `buf`."""
        N = self._L.N
        p = Partition.__new__(Partition)
        p.__dict__.update(self.__dict__)
        p._parent = buf['parent'][:N].copy()
        p._size = buf['size'][:N].copy()
        p._csex = buf['csex'][:N].copy()
        p._row = buf['row'][:N].copy()
        p._up = buf['up'][:N].copy()
        p._pin = buf['pin'][:N].copy()
        p._q = Quotient(
            buf['cls'][:N].copy(), buf['mother'][:nc].copy(), buf['father'][:nc].copy(),
            buf['qsex'][:nc].copy(), buf['qrow'][:nc].copy(), buf['qpin'][:nc].astype(bool),
            buf['level'][:nc].copy(), buf['nor'][:self.n].copy(),
        )
        p._H = None
        p._ty = None
        p._canon = None
        p._cptrs = None
        return p

    def _apply_flip_c(self, flip):
        """Return a new Partition for mirror flip mask `flip` (bool/uint8[nc]) via C."""
        lib = _slots_lib()
        q = self.quotient()
        nc = q.n_classes
        N = self._L.N
        buf = _scratch(max(N, nc), self.n)
        fl = np.ascontiguousarray(flip, dtype=np.uint8)
        _, m_p, f_p, _, qpin_p, nor_p = q._c_ptrs()
        _, _, _, _, _, _, sex_p, by_p = self._p_ptrs()
        rc = lib.ped_apply_flip(
            self.n, self.S, nc,
            m_p, f_p, nor_p, qpin_p, sex_p,
            by_p, 1 if self._has_ages else 0, self.min_gap,
            fl.ctypes.data,
            buf['parent_p'], buf['size_p'], buf['csex_p'],
            buf['row_p'], buf['up_p'], buf['pin_p'],
            buf['cls_p'], buf['mother_p'], buf['father_p'],
            buf['qsex_p'], buf['qrow_p'], buf['qpin_p'],
            buf['level_p'], buf['nor_p'],
            ctypes.byref(buf['out_nc']),
        )
        if rc == 0:
            return self._materialize_from_scratch(buf, int(buf['out_nc'].value))
        if rc == 1:
            raise PartitionConflict('sampled', 'two sampled people would be one person')
        if rc == 2:
            raise PartitionConflict('sex', 'a class holds slots of both sexes')
        if rc == 3:
            raise PartitionConflict('cycle', 'someone would be their own ancestor')
        if rc == 4:
            raise PartitionConflict('age', 'birth years leave no room for a parent at least '
                                    '%g years older than the child' % self.min_gap)
        raise MemoryError('ped_apply_flip failed')

    def _identify_inplace_py(self, pairs):
        N = self._L.N
        queue = [(int(s), int(t)) for s, t in pairs]
        for s, t in queue:
            if not (0 <= s < N and 0 <= t < N):
                raise IndexError('slot out of range')
        par = self._parent.tolist()
        sz = self._size.tolist()
        csex = self._csex.tolist()
        row = self._row.tolist()
        up = self._up.tolist()
        pin = self._pin.tolist()
        S = self.S

        def fnd(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        queue.reverse()
        while queue:
            a, b = queue.pop()
            ra, rb = fnd(a), fnd(b)
            if ra == rb:
                continue
            if row[ra] >= 0 and row[rb] >= 0:
                raise PartitionConflict('sampled', 'sampled people %d and %d would be one person'
                                        % (row[ra], row[rb]))
            sa, sb = csex[ra], csex[rb]
            if sa >= 0 and sb >= 0 and sa != sb:
                raise PartitionConflict('sex', 'slots %s and %s have different sexes'
                                        % (self.slot_name(a), self.slot_name(b)))
            if sz[ra] < sz[rb]:
                ra, rb = rb, ra
            par[rb] = ra
            sz[ra] += sz[rb]
            csex[ra] = sa if sa >= 0 else sb
            row[ra] = row[ra] if row[ra] >= row[rb] else row[rb]
            pin[ra] = pin[ra] | pin[rb]
            ua, ub = up[ra], up[rb]
            if ua >= 0 and ub >= 0:
                ka, kb = ua % S, ub % S
                ba, bb = ua - ka, ub - kb
                queue.append((ba + 2 * ka + 1, bb + 2 * kb + 1))
                queue.append((ba + 2 * ka + 2, bb + 2 * kb + 2))
            elif ua < 0:
                up[ra] = ub
        self._parent = np.array(par, dtype=np.int32)
        self._size = np.array(sz, dtype=np.int32)
        self._csex = np.array(csex, dtype=np.int8)
        self._row = np.array(row, dtype=np.int32)
        self._up = np.array(up, dtype=np.int32)
        self._pin = np.array(pin, dtype=np.uint8)
        self._q = None
        self._H = None
        self._ty = None
        self._canon = None
        self._cptrs = None
        self._check()

    def _identify_inplace(self, pairs):
        if _slots_lib() is not None:
            work = self._identify_c(pairs, raise_conflict=True)
            self.__dict__.update(work.__dict__)
            return
        self._identify_inplace_py(pairs)

    def identify_all(self, pairs):
        """Identify every (s, t) slot pair, with closure; raise PartitionConflict (leaving the
        partition unchanged) if a constraint breaks.  Returns self."""
        if _slots_lib() is not None:
            work = self._identify_c(pairs, raise_conflict=True)
            self.__dict__.update(work.__dict__)
            return self
        work = self.copy()
        work._identify_inplace_py(pairs)
        self.__dict__.update(work.__dict__)
        return self

    def identify(self, s, t):
        """Identify slots s and t (see identify_all).  Returns self."""
        return self.identify_all([(s, t)])

    def with_identified(self, pairs):
        """A new partition with the pairs identified, or None if a constraint breaks."""
        if _slots_lib() is not None:
            return self._identify_c(pairs, raise_conflict=False)
        work = self.copy()
        try:
            work._identify_inplace_py(pairs)
        except PartitionConflict:
            return None
        return work

    def orient(self, s):
        """Pin the orientation of the couple(s) the class of slot s is a member of (side
        evidence says which parent it is).  Returns self."""
        self._pin[self.find(int(s))] = 1
        self._q = None
        self._ty = None
        self._canon = None
        return self

    # -- the quotient and the constraints ---------------------------------------------------

    def quotient(self):
        """The quotient pedigree (`Quotient`), cached until the next identification."""
        if self._q is None:
            self._q = self._build_quotient()
        return self._q

    def _build_quotient(self, *, check_ages=False):
        lib = _slots_lib()
        L = self._L
        N = L.N
        if lib is not None:
            buf = _scratch(N, self.n)
            par_p, _, csex_p, row_p, _, pin_p, _, by_p = self._p_ptrs()
            rc = lib.ped_build_quotient_and_check(
                self.n, self.S,
                par_p, csex_p, row_p, pin_p,
                by_p if (check_ages and self._has_ages) else None,
                1 if (check_ages and self._has_ages) else 0, self.min_gap,
                buf['cls_p'], buf['mother_p'], buf['father_p'],
                buf['qsex_p'], buf['qrow_p'], buf['qpin_p'],
                buf['level_p'], buf['nor_p'],
                ctypes.byref(buf['out_nc']),
            )
            if rc == 3:
                raise PartitionConflict('cycle', 'someone would be their own ancestor')
            if rc == 4:
                raise PartitionConflict('age', 'birth years leave no room for a parent at least '
                                        '%g years older than the child' % self.min_gap)
            if rc != 0:
                raise MemoryError('ped_build_quotient_and_check failed')
            nc = int(buf['out_nc'].value)
            return Quotient(
                buf['cls'][:N].copy(), buf['mother'][:nc].copy(), buf['father'][:nc].copy(),
                buf['qsex'][:nc].copy(), buf['qrow'][:nc].copy(), buf['qpin'][:nc].astype(bool),
                buf['level'][:nc].copy(), buf['nor'][:self.n].copy(),
            )
        roots = self._parent.astype(np.int64, copy=True)
        while True:                                   # pointer jumping to the roots
            nxt = roots[roots]
            if np.array_equal(nxt, roots):
                break
            roots = nxt
        uniq, first, inv = np.unique(roots, return_index=True, return_inverse=True)
        order = np.argsort(first, kind='stable')
        rank = np.empty(uniq.size, dtype=np.int32)
        rank[order] = np.arange(uniq.size, dtype=np.int32)
        cls = rank[inv.ravel()]
        root_of = uniq[order]
        nc = int(uniq.size)
        mother = np.full(nc, -1, dtype=np.int32)
        father = np.full(nc, -1, dtype=np.int32)
        mother[cls[L.inner]] = cls[L.mslot]
        father[cls[L.inner]] = cls[L.fslot]
        sex = self._csex[root_of].copy()
        row = self._row[root_of].copy()
        pinned = self._pin[root_of].astype(bool)
        # O(C) Kahn topological sort + level computation
        mo_l, fa_l = mother.tolist(), father.tolist()
        kids = [[] for _ in range(nc)]
        indeg = [0] * nc
        for c in range(nc):
            m_, f_ = mo_l[c], fa_l[c]
            if m_ >= 0:
                kids[m_].append(c)
                indeg[c] += 1
            if f_ >= 0:
                kids[f_].append(c)
                indeg[c] += 1
        level_l = [0] * nc
        topo = [c for c in range(nc) if indeg[c] == 0]
        qh = 0
        while qh < len(topo):
            u = topo[qh]
            qh += 1
            nl = level_l[u] + 1
            for v in kids[u]:
                if nl > level_l[v]:
                    level_l[v] = nl
                indeg[v] -= 1
                if indeg[v] == 0:
                    topo.append(v)
        if len(topo) < nc:
            raise PartitionConflict('cycle', 'someone would be their own ancestor')
        q = Quotient(cls, mother, father, sex, row, pinned,
                     np.array(level_l, dtype=np.int32), cls[L.self_slots])
        if check_ages and self._has_ages:
            self._check_ages_py(q, topo)
        return q

    def _check_ages_py(self, q, topo=None):
        nc = q.n_classes
        if nc == 0:
            return
        by = self.birth_year
        row_l = q.row.tolist()
        lo = [-float('inf')] * nc
        hi = [float('inf')] * nc
        any_k = False
        for c in range(nc):
            r = row_l[c]
            if r >= 0:
                v = float(by[r])
                if v == v:
                    lo[c] = hi[c] = v
                    any_k = True
        if not any_k:
            return
        mo_l, fa_l = q.mother.tolist(), q.father.tolist()
        if topo is None:
            topo = np.argsort(q.level, kind='stable').tolist()
        g = self.min_gap
        for c in topo:
            m_, f_ = mo_l[c], fa_l[c]
            if m_ >= 0:
                v = lo[m_] + g
                if v > lo[c]:
                    lo[c] = v
            if f_ >= 0:
                v = lo[f_] + g
                if v > lo[c]:
                    lo[c] = v
        for c in reversed(topo):
            m_, f_ = mo_l[c], fa_l[c]
            if m_ >= 0:
                v = hi[c] - g
                if v < hi[m_]:
                    hi[m_] = v
            if f_ >= 0:
                v = hi[c] - g
                if v < hi[f_]:
                    hi[f_] = v
        for c in range(nc):
            if lo[c] > hi[c] + 1e-9:
                raise PartitionConflict('age', 'birth years leave no room for a parent at least '
                                        '%g years older than the child' % g)

    def _check(self):
        if self._q is None:
            self._q = self._build_quotient(check_ages=True)
            return
        if self._has_ages:
            self._check_ages_py(self._q)

    # -- pair types and kinship ---------------------------------------------------------------

    def _typer(self):
        if self._ty is None and _slots_lib() is not None:
            self._ty = _BitmaskTyper(self.quotient())
        return self._ty

    def relationship(self, i, j):
        """(raw code, orientation) of sampled people i and j, from i's point of view (see
        `relationship`)."""
        q = self.quotient()
        ty = self._typer()
        if ty is not None:
            return ty.relationship_with_orient(int(q.node_of_row[int(i)]),
                                               int(q.node_of_row[int(j)]))
        return relationship(None, None, q.node_of_row[int(i)], q.node_of_row[int(j)],
                            _lists=(q.mother.tolist(), q.father.tolist()))

    def pair_type(self, i, j, d_max=None):
        """Type code of the pair (i, j) in the version-1 type space (`to_type_space`)."""
        return to_type_space(self.relationship(i, j)[0], d_max)

    def pair_types(self, d_max=None):
        """(n, n) array of type codes, entry [i, j] from i's point of view."""
        q = self.quotient()
        ty = self._typer()
        if ty is not None:
            n = self.n
            out = np.full((n, n), _types.UNRELATED, dtype=object)
            self_code = to_type_space(_type_code_fast(0, 0, 1), d_max)
            for i in range(n):
                out[i, i] = self_code
            rel = ty.all_pairs(q.node_of_row)
            for (i, j), c in rel.items():
                out[i, j] = to_type_space(c, d_max)
                if c == _types.COMPLEX:
                    out[j, i] = _types.COMPLEX
                else:
                    u, v, a = _types.parse_code(c)
                    out[j, i] = to_type_space(_type_code_fast(v, u, a), d_max)
            return out.astype(str)
        lists = (q.mother.tolist(), q.father.tolist())
        out = np.empty((self.n, self.n), dtype=object)
        for i in range(self.n):
            for j in range(self.n):
                c = relationship(None, None, q.node_of_row[i], q.node_of_row[j], _lists=lists)[0]
                out[i, j] = to_type_space(c, d_max)
        return out.astype(str)

    def _henderson(self):
        if self._H is None:
            q = self.quotient()
            self._H = _Henderson(q.mother, q.father, np.arange(q.n_classes))
        return self._H

    def kinship_slots(self, s, t):
        """Kinship of the people in slots s and t (arrays broadcast)."""
        q = self.quotient()
        s, t = np.broadcast_arrays(np.asarray(s, dtype=np.int64), np.asarray(t, dtype=np.int64))
        return self._henderson().pairs(q.cls[s.ravel()], q.cls[t.ravel()]).reshape(s.shape)

    def kinship(self, i, j):
        """Kinship of sampled people i and j (arrays broadcast)."""
        q = self.quotient()
        i, j = np.broadcast_arrays(np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64))
        return self._henderson().pairs(q.node_of_row[i.ravel()],
                                       q.node_of_row[j.ravel()]).reshape(i.shape)

    def kinship_matrix(self):
        """Dense (n, n) kinship matrix among the sampled people."""
        q = self.quotient()
        return self._henderson().matrix(q.node_of_row).toarray()

    # -- couples and mirror images ------------------------------------------------------------

    def couples(self):
        """The couples of the quotient (list of `Couple`), in order of their first child."""
        q = self.quotient()
        nc = q.n_classes
        mo = q.mother.tolist()
        fa = q.father.tolist()
        order = {}
        for c in range(nc):
            mc = mo[c]
            if mc >= 0:
                key = mc * nc + fa[c]
                lst = order.get(key)
                if lst is None:
                    order[key] = [c]
                else:
                    lst.append(c)
        uf = list(range(nc))

        def fnd(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        for k in order:
            a, b = fnd(k // nc), fnd(k % nc)
            if a != b:
                if a < b:
                    uf[b] = a
                else:
                    uf[a] = b
        qrow = q.row.tolist()
        qpin = q.pinned.tolist()
        sex = self.sex.tolist()
        orient = {}
        for k in order:
            m_, f_ = divmod(k, nc)
            g = fnd(m_)
            if not orient.get(g):
                if qpin[m_] or (qrow[m_] >= 0 and sex[qrow[m_]] >= 0) or \
                   qpin[f_] or (qrow[f_] >= 0 and sex[qrow[f_]] >= 0):
                    orient[g] = True
        return [Couple(k // nc, k % nc, tuple(ch), fnd(k // nc), orient.get(fnd(k // nc), False))
                for k, ch in order.items()]

    def _couples_oriented(self, cm, cf):
        """Boolean array of orientation flags for couple pairs `(cm[i], cf[i])`, exact match to
        `{(c.mother, c.father): c.oriented for c in self.couples()}` without building `Couple`
        records."""
        q = self.quotient()
        nc = q.n_classes
        mo = q.mother.tolist()
        fa = q.father.tolist()
        uf = list(range(nc))

        def fnd(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        has_par = []
        for c in range(nc):
            mc = mo[c]
            if mc >= 0:
                fc = fa[c]
                has_par.append((mc, fc))
                a, b = fnd(mc), fnd(fc)
                if a != b:
                    if a < b:
                        uf[b] = a
                    else:
                        uf[a] = b
        qrow = q.row.tolist()
        qpin = q.pinned.tolist()
        sex = self.sex.tolist()
        orient = [False] * nc
        seen_c = set()
        for mc, fc in has_par:
            key = mc * nc + fc
            if key in seen_c:
                continue
            seen_c.add(key)
            g = fnd(mc)
            if not orient[g]:
                if qpin[mc] or (qrow[mc] >= 0 and sex[qrow[mc]] >= 0) or \
                   qpin[fc] or (qrow[fc] >= 0 and sex[qrow[fc]] >= 0):
                    orient[g] = True
        return np.array([orient[fnd(a)] if (a * nc + b) in seen_c else False
                         for a, b in zip(cm.tolist(), cf.tolist())], dtype=bool)

    def _image(self, flip):
        """Slot labels (classes of this partition) of the mirror image that swaps the parents
        of every class where flip is True."""
        q, L = self.quotient(), self._L
        m = np.where(flip, q.father, q.mother)
        f = np.where(flip, q.mother, q.father)
        C = np.empty((self.n, self.S), dtype=np.int64)
        C[:, 0] = q.node_of_row
        for k in L.inner_k:
            C[:, 2 * k + 1] = m[C[:, k]]
            C[:, 2 * k + 2] = f[C[:, k]]
        return C.ravel()

    def _image_people(self, flip, people):
        """Slot labels of the sampled people `people` (1-D int array) under one flip mask."""
        q, L = self.quotient(), self._L
        m = np.where(flip, q.father, q.mother)
        f = np.where(flip, q.mother, q.father)
        C = np.empty((people.size, self.S), dtype=np.int64)
        C[:, 0] = q.node_of_row[people]
        for k in L.inner_k:
            C[:, 2 * k + 1] = m[C[:, k]]
            C[:, 2 * k + 2] = f[C[:, k]]
        return C.ravel()

    def _image_people_batch(self, flips, people):
        """(I, len(people) * S) slot labels of `people` under flip masks `flips` (I, C)."""
        q, L = self.quotient(), self._L
        I = flips.shape[0]
        m = np.where(flips, q.father[None, :], q.mother[None, :])
        f = np.where(flips, q.mother[None, :], q.father[None, :])
        C = np.empty((I, people.size, self.S), dtype=np.int64)
        C[:, :, 0] = q.node_of_row[people][None, :]
        rows = np.arange(I)[:, None]
        for k in L.inner_k:
            x = C[:, :, k]
            C[:, :, 2 * k + 1] = m[rows, x]
            C[:, :, 2 * k + 2] = f[rows, x]
        return C.reshape(I, -1)

    def _quotient_components(self):
        """Root id per quotient class for undirected parent-child connected components."""
        q = self.quotient()
        nc = q.n_classes
        uf = list(range(nc))

        def fnd(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        mo_l, fa_l = q.mother.tolist(), q.father.tolist()
        for c in range(nc):
            m_ = mo_l[c]
            if m_ >= 0:
                ra, rb = fnd(c), fnd(m_)
                if ra != rb:
                    uf[max(ra, rb)] = min(ra, rb)
                rc = fnd(fa_l[c])
                ra = fnd(c)
                if ra != rc:
                    uf[max(ra, rc)] = min(ra, rc)
        return [fnd(c) for c in range(nc)]

    @staticmethod
    def _solve_component_exact_py(nc, S, mo_l, fa_l, nor_l, comp_people, loc_cgrp, kr):
        """Exact level-wise frontier minimization (with DFS branch-and-bound fallback if frontier
        exceeds 512) for one connected component's mirror groups.  100% exact for any kr."""
        MAX_FRONTIER = 512
        # Compact class indexing for classes reachable from comp_people
        c2l = {}
        bfs = []
        for p in comp_people:
            r = nor_l[p]
            if r not in c2l:
                c2l[r] = len(bfs)
                bfs.append(r)
        qi = 0
        while qi < len(bfs):
            u = bfs[qi]
            qi += 1
            m_ = mo_l[u]
            if m_ >= 0:
                if m_ not in c2l:
                    c2l[m_] = len(bfs)
                    bfs.append(m_)
                f_ = fa_l[u]
                if f_ not in c2l:
                    c2l[f_] = len(bfs)
                    bfs.append(f_)
        nloc = len(bfs)
        l_mo = [c2l[mo_l[u]] if mo_l[u] >= 0 else -1 for u in bfs]
        l_fa = [c2l[fa_l[u]] if fa_l[u] >= 0 else -1 for u in bfs]
        l_cg = [loc_cgrp[u] for u in bfs]

        # Each frontier state: (dec_list, rmap_list, scls_list, next_id)
        frontier = [([-1] * kr, [-1] * nloc, [0] * S, 0)]
        overflow = False
        for p in comp_people:
            root_l = c2l[nor_l[p]]
            for k in range(S):
                nxt = []
                best_r = 1 << 30
                pk = (k - 1) >> 1
                side = (k - 1) & 1
                for dec, rmap, sc, nid in frontier:
                    if k == 0:
                        c = root_l
                        r = rmap[c]
                        if r < 0:
                            r = nid
                        if r > best_r:
                            continue
                        if r < best_r:
                            best_r = r
                            nxt = []
                        nrm = list(rmap)
                        nsc = [0] * S
                        nsc[0] = c
                        nnid = nid
                        if nrm[c] < 0:
                            nrm[c] = r
                            nnid = nid + 1
                        nxt.append((list(dec), nrm, nsc, nnid))
                    else:
                        u = sc[pk]
                        g = l_cg[u]
                        if g >= 0 and dec[g] < 0:
                            c0 = l_mo[u] if side == 0 else l_fa[u]
                            c1 = l_fa[u] if side == 0 else l_mo[u]
                            r0 = rmap[c0] if rmap[c0] >= 0 else nid
                            r1 = rmap[c1] if rmap[c1] >= 0 else nid
                            lo = r0 if r0 < r1 else r1
                            if lo > best_r:
                                continue
                            if lo < best_r:
                                best_r = lo
                                nxt = []
                            for b, cb, rb in ((0, c0, r0), (1, c1, r1)):
                                if rb != best_r:
                                    continue
                                ndec = list(dec)
                                ndec[g] = b
                                nrm = list(rmap)
                                nsc = list(sc)
                                nsc[k] = cb
                                nnid = nid
                                if nrm[cb] < 0:
                                    nrm[cb] = rb
                                    nnid = nid + 1
                                nxt.append((ndec, nrm, nsc, nnid))
                        else:
                            fl = dec[g] if g >= 0 else 0
                            c = l_mo[u] if (side ^ fl) == 0 else l_fa[u]
                            r = rmap[c] if rmap[c] >= 0 else nid
                            if r > best_r:
                                continue
                            if r < best_r:
                                best_r = r
                                nxt = []
                            nrm = list(rmap)
                            nsc = list(sc)
                            nsc[k] = c
                            nnid = nid
                            if nrm[c] < 0:
                                nrm[c] = r
                                nnid = nid + 1
                            nxt.append((list(dec), nrm, nsc, nnid))
                if len(nxt) > MAX_FRONTIER:
                    overflow = True
                    break
                frontier = nxt
            if overflow:
                break

        if not overflow:
            return [1 if x == 1 else 0 for x in frontier[0][0]]

        # Exact DFS branch-and-bound fallback (O(kr) memory, 100% exact).
        M = len(comp_people) * S
        best_rgs = None
        best_bits = [0] * kr
        cur_rgs = [0] * M
        cur_cls = [0] * M
        rmap = [-1] * nloc
        dec = [-1] * kr
        roots = [c2l[nor_l[p]] for p in comp_people]

        def dfs(pos, nid, tied):
            nonlocal best_rgs, best_bits
            if pos == M:
                if best_rgs is None or not tied:
                    best_rgs = list(cur_rgs)
                    best_bits = [1 if x == 1 else 0 for x in dec]
                return
            pi, k = divmod(pos, S)
            if k == 0:
                c = roots[pi]
            else:
                u = cur_cls[pi * S + ((k - 1) >> 1)]
                side = (k - 1) & 1
                g = l_cg[u]
                if g >= 0 and dec[g] < 0:
                    c0 = l_mo[u] if side == 0 else l_fa[u]
                    c1 = l_fa[u] if side == 0 else l_mo[u]
                    r0 = rmap[c0] if rmap[c0] >= 0 else nid
                    r1 = rmap[c1] if rmap[c1] >= 0 else nid
                    if r0 < r1:
                        if best_rgs is not None and tied and r0 > best_rgs[pos]:
                            return
                        dec[g] = 0
                        cur_cls[pos] = c0
                        cur_rgs[pos] = r0
                        wn = rmap[c0] < 0
                        if wn:
                            rmap[c0] = r0
                        dfs(pos + 1, nid + wn, tied and (best_rgs is None or r0 == best_rgs[pos]))
                        if wn:
                            rmap[c0] = -1
                        dec[g] = -1
                        return
                    if r1 < r0:
                        if best_rgs is not None and tied and r1 > best_rgs[pos]:
                            return
                        dec[g] = 1
                        cur_cls[pos] = c1
                        cur_rgs[pos] = r1
                        wn = rmap[c1] < 0
                        if wn:
                            rmap[c1] = r1
                        dfs(pos + 1, nid + wn, tied and (best_rgs is None or r1 == best_rgs[pos]))
                        if wn:
                            rmap[c1] = -1
                        dec[g] = -1
                        return
                    for b, cb in ((0, c0), (1, c1)):
                        if best_rgs is not None and tied and r0 > best_rgs[pos]:
                            break
                        dec[g] = b
                        cur_cls[pos] = cb
                        cur_rgs[pos] = r0
                        rmap[cb] = r0
                        dfs(pos + 1, nid + 1, tied and (best_rgs is None or r0 == best_rgs[pos]))
                        rmap[cb] = -1
                        dec[g] = -1
                    return
                fl = dec[g] if g >= 0 else 0
                c = l_mo[u] if (side ^ fl) == 0 else l_fa[u]
            r = rmap[c] if rmap[c] >= 0 else nid
            if best_rgs is not None and tied and r > best_rgs[pos]:
                return
            wn = rmap[c] < 0
            if wn:
                rmap[c] = r
            cur_cls[pos] = c
            cur_rgs[pos] = r
            dfs(pos + 1, nid + wn, tied and (best_rgs is None or r == best_rgs[pos]))
            if wn:
                rmap[c] = -1

        dfs(0, 0, True)
        return best_bits

    def _canonical_flip_and_key_c(self, child_grp, ng, people_order=None, want_key=True):
        lib = _slots_lib()
        q = self.quotient()
        nc = q.n_classes
        if people_order is None:
            p_ord = None
            p_len = self.n
        else:
            p_ord = np.ascontiguousarray(people_order, dtype=np.int32)
            p_len = int(p_ord.size)
        cg = np.ascontiguousarray(child_grp, dtype=np.int32)
        m_rgs = p_len * self.S
        buf = _scratch(max(nc, m_rgs), self.n)
        _, m_p, f_p, _, _, nor_p = q._c_ptrs()
        rc = lib.ped_canonical_flip(
            self.n, self.S, nc,
            m_p, f_p, nor_p,
            p_ord.ctypes.data if p_ord is not None else None, p_len,
            cg.ctypes.data, int(ng),
            buf['flip_p'], buf['rgs_p'] if want_key else None,
        )
        if rc != 0:
            raise MemoryError('ped_canonical_flip failed')
        return (buf['flip'][:nc].astype(bool),
                buf['rgs'][:m_rgs].tobytes() if want_key else None)

    def _component_canonical_flip(self, masks=None, people_order=None,
                                  exact_groups=MAX_EXACT_GROUPS):
        """Exact mirror-group flip vector minimizing the RGS key over `people_order` (default
        0..n-1), factored independently by quotient connected components and solved exactly
        via incremental RGS frontier / branch-and-bound (exact for any number of groups)."""
        del exact_groups
        q = self.quotient()
        nc = q.n_classes
        if masks is None:
            if _slots_lib() is not None:
                cg, _, ng = self._mirror_info_c()
                if ng == 0:
                    return np.zeros(nc, dtype=bool)
                return self._canonical_flip_and_key_c(cg, ng, people_order=people_order,
                                                      want_key=False)[0]
            masks = self.mirror_groups()
        if not masks:
            return np.zeros(nc, dtype=bool)
        if _slots_lib() is not None:
            cg = np.full(nc, -1, dtype=np.int32)
            for g, mk in enumerate(masks):
                cg[mk] = g
            return self._canonical_flip_and_key_c(cg, len(masks), people_order=people_order,
                                                  want_key=False)[0]
        flip = np.zeros(nc, dtype=bool)
        comp_of = self._quotient_components()
        comp_masks = {}
        for mk in masks:
            nz = np.flatnonzero(mk)
            if nz.size:
                comp_masks.setdefault(comp_of[int(nz[0])], []).append(mk)
        if not comp_masks:
            return flip
        p_ord = (list(range(self.n)) if people_order is None
                 else np.asarray(people_order, dtype=np.int64).tolist())
        nor_l = q.node_of_row.tolist()
        mo_l, fa_l = q.mother.tolist(), q.father.tolist()
        comp_people = {}
        for p in p_ord:
            r = comp_of[nor_l[p]]
            if r in comp_masks:
                comp_people.setdefault(r, []).append(p)
        for r, cmasks in comp_masks.items():
            plist = comp_people.get(r)
            if not plist:
                continue
            k_r = len(cmasks)
            loc_cgrp = [-1] * nc
            for g, mk in enumerate(cmasks):
                for c in np.flatnonzero(mk).tolist():
                    loc_cgrp[c] = g
            bits = self._solve_component_exact_py(nc, self.S, mo_l, fa_l, nor_l,
                                                  plist, loc_cgrp, k_r)
            for b, mk in zip(bits, cmasks):
                if b:
                    flip |= mk
        return flip

    def _mirror_info_c(self):
        """(child_grp[nc], parent_grp[nc], ng) via _ped_slots.c."""
        lib = _slots_lib()
        q = self.quotient()
        nc = q.n_classes
        buf = _scratch(nc, self.n)
        cls_p, m_p, f_p, row_p, qpin_p, nor_p = q._c_ptrs()
        sex_p = self._p_ptrs()[6]
        rc = lib.ped_mirror_groups(
            self.n, self.S, nc,
            cls_p, m_p, f_p, row_p, qpin_p, sex_p, nor_p,
            buf['cg_p'], buf['pg_p'], ctypes.byref(buf['out_ng']),
        )
        if rc != 0:
            raise MemoryError('ped_mirror_groups failed')
        return buf['cg'][:nc].copy(), buf['pg'][:nc].copy(), int(buf['out_ng'].value)

    def _multiplicity_from_cg_c(self, cg_ptr, ng):
        """Component-factored multiplicity from precomputed child_grp pointer & ng
        (returns None on uint64 overflow so caller falls back to arbitrary-precision Python)."""
        if ng <= 0:
            return 1
        if ng == 1:
            return 2
        lib = _slots_lib()
        q = self.quotient()
        nc = q.n_classes
        buf = _scratch(nc, self.n)
        _, m_p, f_p, _, _, nor_p = q._c_ptrs()
        rc = lib.ped_multiplicity(
            self.n, self.S, nc,
            m_p, f_p, nor_p,
            cg_ptr, int(ng), MAX_EXACT_GROUPS,
            ctypes.byref(buf['out_mult']), ctypes.byref(buf['out_ov']),
        )
        if rc != 0:
            raise MemoryError('ped_multiplicity failed')
        if buf['out_ov'].value:
            return None
        return int(buf['out_mult'].value)

    def _mirror_and_canon_c(self, want_mult=False, lazy_masks=False):
        """(canonical_key_bytes, masks_or_compact, parent_group_int64[, mult]) in minimal C calls.
        When `lazy_masks=True`, the second element is `(cg_int32_copy_or_None, ng)` instead of
        building `[cg == g for g in range(ng)]` bool arrays eagerly."""
        lib = _slots_lib()
        q = self.quotient()
        nc = q.n_classes
        N = self._L.N
        buf = _scratch(max(nc, N), self.n)
        cls_p, m_p, f_p, row_p, qpin_p, nor_p = q._c_ptrs()
        sex_p = self._p_ptrs()[6]
        rc = lib.ped_mirror_groups(
            self.n, self.S, nc,
            cls_p, m_p, f_p, row_p, qpin_p, sex_p, nor_p,
            buf['cg_p'], buf['pg_p'], ctypes.byref(buf['out_ng']),
        )
        if rc != 0:
            raise MemoryError('ped_mirror_groups failed')
        ng = int(buf['out_ng'].value)
        pg = buf['pg'][:nc].astype(np.int64)
        if ng == 0:
            ckey = q.cls.astype('>i4').tobytes()
            m_out = (None, 0) if lazy_masks else []
            return (ckey, m_out, pg, 1) if want_mult else (ckey, m_out, pg)
        rc2 = lib.ped_canonical_flip(
            self.n, self.S, nc,
            m_p, f_p, nor_p,
            None, self.n,
            buf['cg_p'], ng,
            buf['flip_p'], buf['rgs_p'],
        )
        if rc2 != 0:
            raise MemoryError('ped_canonical_flip failed')
        mult = None
        if want_mult:
            if ng == 1:
                mult = 2
            else:
                rc3 = lib.ped_multiplicity(
                    self.n, self.S, nc,
                    m_p, f_p, nor_p,
                    buf['cg_p'], ng, MAX_EXACT_GROUPS,
                    ctypes.byref(buf['out_mult']), ctypes.byref(buf['out_ov']),
                )
                if rc3 != 0:
                    raise MemoryError('ped_multiplicity failed')
                if not buf['out_ov'].value:
                    mult = int(buf['out_mult'].value)
        cg = buf['cg'][:nc]
        m_out = (cg.copy(), ng) if lazy_masks else [cg == g for g in range(ng)]
        ckey = buf['rgs'][:N].tobytes()
        return (ckey, m_out, pg, mult) if want_mult else (ckey, m_out, pg)

    def mirror_groups(self):
        """Flip masks (bool per class: swap its parents) of the unoriented groups whose swap
        changes the partition."""
        q = self.quotient()
        if _slots_lib() is not None:
            cg, _, ng = self._mirror_info_c()
            if ng == 0:
                return []
            return [cg == g for g in range(ng)]
        base = _rgs_key(q.cls)
        masks = {}
        for c in self.couples():
            if not c.oriented:
                mk = masks.setdefault(c.group, np.zeros(q.n_classes, dtype=bool))
                mk[list(c.children)] = True
        return [mk for g, mk in sorted(masks.items())
                if _rgs_key(self._image(mk)) != base]

    def mirror_keys(self):
        """Keys of the distinct mirror images (this partition's among them); exact up to
        MAX_EXACT_GROUPS groups, otherwise None."""
        masks = self.mirror_groups()
        if len(masks) > MAX_EXACT_GROUPS:
            return None
        q = self.quotient()
        keys = set()
        for bits in itertools.product((False, True), repeat=len(masks)):
            flip = np.zeros(q.n_classes, dtype=bool)
            for b, mk in zip(bits, masks):
                if b:
                    flip ^= mk
            keys.add(_rgs_key(self._image(flip)))
        return keys

    def _multiplicity_py(self):
        """Pure-Python reference for component-factored multiplicity."""
        masks = self.mirror_groups()
        if not masks:
            return 1
        q = self.quotient()
        comp_of = self._quotient_components()
        comp_masks = {}
        for mk in masks:
            nz = np.flatnonzero(mk)
            if nz.size:
                comp_masks.setdefault(comp_of[int(nz[0])], []).append(mk)
        nor = q.node_of_row.tolist()
        comp_people = {}
        for p in range(self.n):
            r = comp_of[nor[p]]
            if r in comp_masks:
                comp_people.setdefault(r, []).append(p)
        mult = 1
        for r, cmasks in comp_masks.items():
            k_r = len(cmasks)
            if k_r == 1:
                mult *= 2
            elif k_r <= MAX_EXACT_GROUPS:
                p_arr = np.array(comp_people[r], dtype=np.int64)
                bits = ((np.arange(1 << k_r, dtype=np.int64)[:, None]
                         >> np.arange(k_r - 1, -1, -1, dtype=np.int64)[None, :]) & 1)
                flips = (bits @ np.array(cmasks, dtype=np.int64)) % 2 == 1
                lab = _relabel_rows(self._image_people_batch(flips, p_arr)).astype('>i4')
                mult *= len({row.tobytes() for row in lab})
            else:
                mult *= 2 ** k_r
        return mult

    def multiplicity(self):
        """Number of distinct mirror images of this hypothesis (1 when every group is oriented
        or symmetric); factored by quotient connected components (exact per component up to
        MAX_EXACT_GROUPS groups, 2**k_r for larger components)."""
        lib = _slots_lib()
        if lib is not None:
            q = self.quotient()
            nc = q.n_classes
            buf = _scratch(nc, self.n)
            qpin = q.pinned.view(np.uint8)
            rc = lib.ped_mirror_groups(
                self.n, self.S, nc,
                q.cls.ctypes.data, q.mother.ctypes.data, q.father.ctypes.data,
                q.row.ctypes.data, qpin.ctypes.data, self.sex.ctypes.data,
                q.node_of_row.ctypes.data,
                buf['cg_p'], buf['pg_p'], ctypes.byref(buf['out_ng']),
            )
            if rc != 0:
                raise MemoryError('ped_mirror_groups failed')
            m = self._multiplicity_from_cg_c(buf['cg_p'], int(buf['out_ng'].value))
            if m is not None:
                return m
        return self._multiplicity_py()

    def _canonical_flip(self):
        return self._component_canonical_flip()

    def canonical_key(self, masks=None):
        """Key shared by all mirror images of this hypothesis: the smallest image key,
        computed exactly via component-factored incremental RGS branch-and-bound.  Precomputed
        `masks` (from `mirror_groups()`) may be passed to avoid recomputing them."""
        if masks is not None:
            q = self.quotient()
            if not masks:
                return q.cls.astype('>i4').tobytes()
            if _slots_lib() is not None:
                cg = np.full(q.n_classes, -1, dtype=np.int32)
                for g, mk in enumerate(masks):
                    cg[mk] = g
                return self._canonical_flip_and_key_c(cg, len(masks), want_key=True)[1]
            flip = self._component_canonical_flip(masks=masks)
            return _rgs_key(self._image(flip))
        if _slots_lib() is not None:
            cg, _, ng = self._mirror_info_c()
            if ng == 0:
                return self.quotient().cls.astype('>i4').tobytes()
            return self._canonical_flip_and_key_c(cg, ng, want_key=True)[1]
        return _rgs_key(self._image(self._canonical_flip()))

    def canonical(self):
        """The mirror image whose key is `canonical_key()`, as a new partition."""
        if self._canon is not None:
            return self._canon
        q = self.quotient()
        flip = self._canonical_flip()
        if not flip.any():
            self._canon = self
            return self
        c = self._apply_flip_c(flip) if _slots_lib() is not None else \
            self._from_classes(self._image(flip), q.pinned)
        c._canon = c
        self._canon = c
        return c

    # -- construction from labels or a known pedigree -------------------------------------------

    def _from_classes(self, labels, pinned=None):
        """A partition like self (n, sex, ages, depth) whose classes are given as a label per
        slot; the labeling must be closed.  `pinned` is per label (or None)."""
        L = self._L
        labels = np.asarray(labels, dtype=np.int64)
        uniq, first, inv = np.unique(labels, return_index=True, return_inverse=True)
        inv = inv.ravel()
        nc = uniq.size
        # closure
        mo = inv[L.mslot]
        pair = np.unique(inv[L.inner] * nc + mo)
        if np.unique(pair // nc).size != pair.size:
            raise ValueError('the labeling is not closed (one class with two mothers)')
        fa = inv[L.fslot]
        pair = np.unique(inv[L.inner] * nc + fa)
        if np.unique(pair // nc).size != pair.size:
            raise ValueError('the labeling is not closed (one class with two fathers)')
        role = L.role.copy()
        role[L.self_slots] = self.sex
        has = role >= 0
        smin = np.full(nc, 9, dtype=np.int64)
        smax = np.full(nc, -1, dtype=np.int64)
        np.minimum.at(smin, inv[has], role[has])
        np.maximum.at(smax, inv[has], role[has])
        if ((smax >= 0) & (smin != smax)).any():
            raise PartitionConflict('sex', 'a class holds slots of both sexes')
        nself = np.bincount(inv[L.self_slots], minlength=nc)
        if (nself > 1).any():
            raise PartitionConflict('sampled', 'two sampled people would be one person')
        p = Partition.__new__(Partition)
        p.__dict__.update(self.__dict__)
        rep = first                                  # root slot of each class
        parent = rep[inv]
        p._parent = parent.astype(np.int32)
        size = np.zeros(L.N, dtype=np.int32)
        size[rep] = np.bincount(inv, minlength=nc)
        p._size = size
        csex = np.full(L.N, -1, dtype=np.int8)
        csex[rep] = smax
        p._csex = csex
        row = np.full(L.N, -1, dtype=np.int32)
        row[rep[inv[L.self_slots]]] = np.arange(self.n, dtype=np.int32)
        p._row = row
        up = np.full(L.N, -1, dtype=np.int32)
        upc = np.full(nc, -1, dtype=np.int32)
        np.maximum.at(upc, inv[L.inner], L.inner)
        up[rep] = upc
        p._up = up
        pin = np.zeros(L.N, dtype=np.uint8)
        if pinned is not None:
            pinned = np.asarray(pinned, dtype=bool)
            pin[rep] = pinned[uniq]
        p._pin = pin
        p._q = None
        p._H = None
        p._ty = None
        p._canon = None
        p._cptrs = None
        p._check()
        return p

    @classmethod
    def from_parents(cls, mother, father, rows, *, sex=None, birth_year=None,
                     depth=DEFAULT_DEPTH, min_gap=DEFAULT_MIN_GAP):
        """The partition implied by a known pedigree.

        mother, father  (N,) int: parents of every node, -1 when unknown
        rows            (n,) int: the node of each sampled person (row)
        sex, birth_year optional, one entry per NODE (as mother and father); the sampled
                        people's values are read at `rows`
        Slots past an unknown parent stay latent singletons.  Raises PartitionConflict when
        the pedigree breaks a constraint (a mother of male sex, ages)."""
        m, f = _as_parents(mother, father)
        rows = np.asarray(rows, dtype=np.int64).ravel()
        if np.unique(rows).size != rows.size or ((rows < 0) | (rows >= m.size)).any():
            raise ValueError('rows must be distinct nodes of the pedigree')
        n = rows.size
        sx = None if sex is None else np.asarray(sex)[rows]
        by = None if birth_year is None else np.asarray(birth_year, dtype=np.float64)[rows]
        p = cls(n, sx, by, depth=depth, min_gap=min_gap)
        # label every slot by its node; an unknown parent is one latent person per child
        # (label, side), numbered past the nodes level by level
        lab = np.full((n, p.S), -1, dtype=np.int64)
        lab[:, 0] = rows
        latent = {}                                    # (child label, side) -> label
        for k in p._L.inner_k:
            x = lab[:, k]
            real = x < m.size
            for side, par in ((1, m), (2, f)):
                y = np.where(real, par[np.minimum(x, m.size - 1)], -1)
                miss = np.flatnonzero(y < 0)
                if miss.size:
                    ux, inv = np.unique(x[miss], return_inverse=True)
                    ids = np.array([latent.setdefault((c, side), m.size + len(latent))
                                    for c in ux.tolist()], dtype=np.int64)
                    y[miss] = ids[inv.ravel()]
                lab[:, 2 * k + side] = y
        return p._from_classes(lab.ravel())

    # -- generators and names -------------------------------------------------------------------

    def generators(self, i, j, code):
        """The variants of the generator that makes j the relative `code` of i (a code or a
        label): a list of variants, each a list of (slot, slot) identifications, as in the
        table of design section 2.1.  Variants run over the sides and lines (the sexes on the
        path); those that break sex constraints are left for `with_identified` to reject.
        ValueError for 'TW' (merged before), degree classes, 'UN', 'CX', or a type deeper
        than the partition."""
        t = _types.get_type(code)
        if not t.explicit or (t.u == 0 and t.v == 0):
            raise ValueError('no generator for %r' % (code,))
        u, v, a = t.u, t.v, t.a
        if max(u, v) > self.depth:
            raise ValueError('%r needs depth %d' % (code, max(u, v)))

        def paths(k):
            return [''.join(x) for x in itertools.product('MF', repeat=k)]

        out = []
        if a == 1:
            if v == 0:
                for P in paths(u):
                    out.append([(self.slot(i, P), self.slot(j))])
            elif u == 0:
                for Q in paths(v):
                    out.append([(self.slot(i), self.slot(j, Q))])
            else:
                for p in paths(u - 1):
                    for q in paths(v - 1):
                        for x in 'MF':
                            out.append([(self.slot(i, p + x), self.slot(j, q + x))])
        elif a == 2:
            for p in paths(u - 1):
                for q in paths(v - 1):
                    out.append([(self.slot(i, p + 'M'), self.slot(j, q + 'M')),
                                (self.slot(i, p + 'F'), self.slot(j, q + 'F'))])
        else:                                          # double first cousins
            for x, y in (('M', 'F'), ('F', 'M')):
                out.append([(self.slot(i, 'MM'), self.slot(j, x + 'M')),
                            (self.slot(i, 'MF'), self.slot(j, x + 'F')),
                            (self.slot(i, 'FM'), self.slot(j, y + 'M')),
                            (self.slot(i, 'FF'), self.slot(j, y + 'F'))])
        return out

    def _names_subset(self, iids=None, subset=None):
        """Class names for all classes (`subset=None`) or for class indices `subset`."""
        q, L = self.quotient(), self._L
        n = self.n
        if iids is None:
            iids_l = [str(i) for i in range(n)]
        else:
            iids_arr = np.asarray(iids)
            if iids_arr.shape != (n,):
                raise ValueError('iids must have one entry per sampled person')
            iids_l = iids_arr.astype(str).tolist()
        if n <= 64:
            order_l = sorted(range(n), key=iids_l.__getitem__)
            rank = np.empty(n, dtype=np.int64)
            for r, p in enumerate(order_l):
                rank[p] = r
        else:
            iids_a = np.array(iids_l, dtype=str)
            order_a = np.argsort(iids_a, kind='stable')
            rank = np.empty(n, dtype=np.int64)
            rank[order_a] = np.arange(n)
            order_l = order_a.tolist()
        S = self.S
        score = rank[L.person] * S + L.k
        best = np.full(q.n_classes, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(best, q.cls, score)
        best_l = best.tolist()
        qrow = q.row.tolist()
        pref = _schema.LATENT_PREFIX
        indices = range(q.n_classes) if subset is None else subset
        out = []
        for c in indices:
            rc = qrow[c]
            if rc >= 0:
                out.append(iids_l[rc])
            else:
                r, k = divmod(best_l[c], S)
                out.append('%s%s.%s' % (pref, iids_l[order_l[r]],
                                        _SLOT_PATHS[k] if k < 128 else _slot_path_compute(k)))
        return out

    def names(self, iids=None):
        """Name of every class: the sampled person's id, or '~<iid>.<path>' from the slot of
        the lowest-sorting person in the class (shortest path, then M before F)."""
        return np.array(self._names_subset(iids), dtype=str)

    def pedigree_table(self, iids=None, *, block=0, pedigree=0, latent='used', validate=True):
        """This hypothesis as rows of the schema table 'pedigrees'.  latent='used' lists the
        sampled people, their parents, and every latent person at or below one with two or
        more children (where lines of descent branch: the people the hypothesis says something
        about); 'all' lists every class.  A parent that is not listed is written ''."""
        q = self.quotient()
        nc = q.n_classes
        mo = q.mother.tolist()
        fa = q.father.tolist()
        qrow = q.row.tolist()
        if latent == 'used':
            kids = [0] * nc
            for c in range(nc):
                mc = mo[c]
                if mc >= 0:
                    kids[mc] += 1
                    kids[fa[c]] += 1
            below = [k > 1 for k in kids]
            lev = q.level.tolist()
            for c in sorted(range(nc), key=lev.__getitem__):
                mc = mo[c]
                if mc >= 0 and (below[mc] or below[fa[c]]):
                    below[c] = True
            keep = [below[c] or (qrow[c] >= 0) for c in range(nc)]
            for r in q.node_of_row.tolist():
                mc = mo[r]
                if mc >= 0:
                    keep[mc] = True
                    keep[fa[r]] = True
            idx_l = [c for c in range(nc) if keep[c]]
        elif latent == 'all':
            keep = [True] * nc
            idx_l = list(range(nc))
        else:
            raise ValueError("latent must be 'used' or 'all'")
        kept_names = self._names_subset(iids, subset=idx_l)
        name_of = {}
        for c, nm in zip(idx_l, kept_names):
            name_of[c] = nm
        fa_names = [name_of[fa[c]] if (fa[c] >= 0 and keep[fa[c]]) else '' for c in idx_l]
        mo_names = [name_of[mo[c]] if (mo[c] >= 0 and keep[mo[c]]) else '' for c in idx_l]
        idx = np.array(idx_l, dtype=np.int64)
        sexnames = _schema.sex_int8_to_names(q.sex[idx])
        t = {'block': np.full(idx.size, block, dtype=np.int64),
             'pedigree': np.full(idx.size, pedigree, dtype=np.int64),
             'iid': np.array(kept_names, dtype=str),
             'father': np.array(fa_names, dtype=str),
             'mother': np.array(mo_names, dtype=str),
             'sex': sexnames,
             'sampled': q.row[idx] >= 0}
        return _schema.validate_table('pedigrees', t) if validate else t
