"""FamilyGraph: the family input of every fam_impute method (design section 3.2).

A FamilyGraph is a pedigree over N nodes, genotyped and latent:

    mother, father   (N,) int64 node index of each parent, -1 when unknown
    sex              (N,) int8: 0 female, 1 male, -1 unknown (falconer.ped_impute.schema's
                     SEX_FEMALE, SEX_MALE, SEX_UNKNOWN)
    row              (N,) int64 genotype row of the node, -1 for a latent node; for a
                     collapsed MZ group, its smallest row
    member_indptr, member_rows
                     CSR layout of the genotype rows of each node: one row for a genotyped
                     person, every row of an MZ group, none for a latent node (sorted)
    row_node         (n_rows,) int64 node of each genotype row, -1 when not in the graph
    labels           (N,) str array, or None
    depth            (N,) int32: 0 without known parents, else 1 + the deepest known parent
    order            (N,) int64 topological order, nodes sorted by (depth, index)

An unknown parent (-1) is a distinct founder, unrelated to everyone and not inbred.

MZ twins (review M2).  A twin group is one node: its genotype is the mean of the group's
called genotypes at each SNP, and its kinship is that of one person.  Groups given as `mz`
(lists of indices) or `twin_of` (index of a twin, -1 for none; chains and triplets are
joined) are collapsed when the graph is built: the node keeps the smallest index of the
group (the others are removed and later indices shift down), the parents and the sex of the
members must agree where known, and the children of every member become the node's
children.

Sex.  Arrays of sex codes must be int8 in the internal coding; a file's codes go through
`sex_from_plink` or `sex_from_ukb` (falconer.ped_impute.schema), never as raw integers.
A node used as a mother must not be male, a father not female; unknown sex is set from that
use (a mother is female).

Determinism.  Node indices follow the input order (from_parents: genotype rows, then the
latent parents of each sibship in the order of its smallest row, mother first; from_table:
the table's rows, then parents absent from it sorted by id).  Couples are sorted by
(mother, father), children and component members by node index, components by their
smallest node.  No set or dict iteration order reaches an output.

Constructors (this task: from_parents, from_pedigree, from_table; from_pairs and
from_ensemble came with task FI-3a, from_structure with FI-6):

    FamilyGraph.from_parents(mother_row, father_row, family=None, sex=None, ...)
    FamilyGraph.from_pedigree(mother, father, row, sex=None, labels=None, ...)
    FamilyGraph.from_table(table, fam, sex_coding='plink', ...)
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ..ped_impute.schema import (SEX_FEMALE, SEX_MALE, SEX_UNKNOWN, LATENT_PREFIX,
                                 sex_from_plink, sex_from_ukb, sex_names_to_int8)
from . import _kinship

__all__ = ['FamilyGraph', 'Couples', 'Components', 'Relatives', 'ProbandParents']

_MISSING_PARENT_IDS = ('0', '')


# ---- small records -------------------------------------------------------------------------

@dataclass(frozen=True)
class Couples:
    """The couples of a graph: pairs of known parents with at least one child.

    mother, father   (C,) int64 nodes, sorted by (mother, father)
    indptr, children CSR layout of each couple's children (nodes, sorted)
    of_node          (N,) int64 couple of each node as a child, -1 when a parent is unknown
    """
    mother: np.ndarray
    father: np.ndarray
    indptr: np.ndarray
    children: np.ndarray
    of_node: np.ndarray

    @property
    def n(self):
        return int(self.mother.size)

    def children_of(self, c):
        return self.children[self.indptr[c]:self.indptr[c + 1]]


@dataclass(frozen=True)
class Components:
    """Connected components of the parent-child graph.

    label         (N,) int64 component of each node; components are numbered in the order
                  of their smallest node
    indptr, nodes CSR layout of each component's nodes (sorted)
    """
    label: np.ndarray
    indptr: np.ndarray
    nodes: np.ndarray

    @property
    def n(self):
        return int(self.indptr.size - 1)

    @property
    def sizes(self):
        return np.diff(self.indptr)

    def nodes_of(self, c):
        return self.nodes[self.indptr[c]:self.indptr[c + 1]]


@dataclass(frozen=True)
class Relatives:
    """Relatives of query nodes within a degree range (FamilyGraph.relatives).

    query            (q,) int64 the query nodes
    indptr           (q + 1,) CSR layout over the query nodes
    nodes            relatives of each query node, sorted by node index
    kinship, degree  their kinship with the query node and its degree
    """
    query: np.ndarray
    indptr: np.ndarray
    nodes: np.ndarray
    kinship: np.ndarray
    degree: np.ndarray

    def of(self, i):
        """(nodes, kinship, degree) of the i-th query node."""
        s = slice(self.indptr[i], self.indptr[i + 1])
        return self.nodes[s], self.kinship[s], self.degree[s]


@dataclass(frozen=True)
class ProbandParents:
    """The parents of probands (FamilyGraph.parents_of), one entry per proband row.

    node             (n,) int64 node of the proband, -1 when the row is not in the graph
    mother, father   (n,) int64 parent nodes, -1 when unknown
    mother_row, father_row
                     (n,) int64 genotype row of a genotyped parent, else -1
    status           (n, 2) int8 [mother, father]: 0 observed (genotyped), 1 latent (to be
                     imputed), -1 none (unknown parent, or the proband is not in the graph)
    couple           (n,) int64 couple of the parents (FamilyGraph.couples), -1 when a
                     parent is unknown
    """
    node: np.ndarray
    mother: np.ndarray
    father: np.ndarray
    mother_row: np.ndarray
    father_row: np.ndarray
    status: np.ndarray
    couple: np.ndarray


# ---- helpers ---------------------------------------------------------------------------------

def _int_array(x, name, n=None):
    a = np.asarray(x)
    if a.dtype.kind not in 'iu':
        if a.dtype.kind == 'f' and np.all(np.isfinite(a)) and np.all(a == np.round(a)):
            a = a.astype(np.int64)
        else:
            raise ValueError('%s must hold integers' % name)
    a = np.ascontiguousarray(a.astype(np.int64).ravel())
    if n is not None and a.size != n:
        raise ValueError('%s must have %d entries, got %d' % (name, n, a.size))
    return a


def _sex_array(sex, n):
    if sex is None:
        return np.full(n, SEX_UNKNOWN, dtype=np.int8)
    s = np.asarray(sex)
    if s.dtype != np.int8:
        raise ValueError('sex must be an int8 array (0 female, 1 male, -1 unknown), got %s; '
                         'convert file codes with sex_from_plink or sex_from_ukb' % s.dtype)
    s = np.ascontiguousarray(s.ravel())
    if s.size != n:
        raise ValueError('sex must have %d entries, got %d' % (n, s.size))
    if s.size and (int(s.min()) < -1 or int(s.max()) > 1):
        raise ValueError('sex codes must be 0 (female), 1 (male) or -1 (unknown)')
    return s.copy()


def _union_find_groups(n, pairs):
    """Groups of indices joined by `pairs` ((k, 2) int64): (rep,) with rep[i] the smallest
    index of i's group."""
    parent = np.arange(n, dtype=np.int64)
    if len(pairs):
        g = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        first = np.full(lab.max() + 1, n, dtype=np.int64)
        np.minimum.at(first, lab, np.arange(n, dtype=np.int64))
        parent = first[lab]
    return parent


def _mz_pairs(n, mz, twin_of, name):
    """MZ pairs (k, 2) from groups and/or a twin_of array, over indices [0, n)."""
    pairs = []
    if mz is not None:
        for grp in mz:
            g = _int_array(grp, name + ' group')
            if g.size and (g.min() < 0 or g.max() >= n):
                raise ValueError('%s: index out of range' % name)
            if np.unique(g).size != g.size:
                raise ValueError('%s: an index is repeated within a group' % name)
            pairs.extend((int(g[0]), int(x)) for x in g[1:])
    if twin_of is not None:
        t = _int_array(twin_of, 'twin_of', n)
        if np.any((t < -1) | (t >= n)) or np.any(t == np.arange(n)):
            raise ValueError('twin_of must hold -1 or the index of another node')
        k = np.flatnonzero(t >= 0)
        pairs.extend(zip(k.tolist(), t[k].tolist()))
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


# ---- the graph -----------------------------------------------------------------------------

class FamilyGraph:
    """Pedigree of genotyped and latent nodes (see the module docstring for the fields and
    conventions).  Build one with a constructor (`from_parents`, `from_pedigree`,
    `from_table`, `from_pairs`; `from_ensemble` for weighted alternatives);
    `FamilyGraph(mother, father, row, ...)` is `from_pedigree`.

    Queries: couples(), parents_of(rows), components(), inbreeding, kinship(a, b),
    kinship_matrix(nodes), degree(a, b), relatives(nodes, max_degree), a_inverse()."""

    def __init__(self, mother, father, row, sex=None, labels=None, *, mz=None, twin_of=None,
                 n_rows=None):
        mother = _int_array(mother, 'mother')
        n = mother.size
        father = _int_array(father, 'father', n)
        row = _int_array(row, 'row', n)
        sex = _sex_array(sex, n)
        if labels is not None:
            labels = np.asarray(labels).astype(str).ravel()
            if labels.size != n:
                raise ValueError('labels must have %d entries' % n)
            if (len(set(labels.tolist())) != n) if n <= 64 else (np.unique(labels).size != n):
                raise ValueError('labels must be distinct')
        for name, par in (('mother', mother), ('father', father)):
            if n and (int(par.min()) < -1 or int(par.max()) >= n):
                raise ValueError('%s must hold -1 or a node index in [0, %d)' % (name, n))
        if n and int(row.min()) < -1:
            raise ValueError('row must hold -1 (latent) or a genotype row')
        geno = row[row >= 0]
        if geno.size and ((len(set(geno.tolist())) != geno.size) if geno.size <= 64
                          else (np.unique(geno).size != geno.size)):
            raise ValueError('two nodes have the same genotype row (give MZ twins and '
                             'duplicates as mz groups instead)')
        if n_rows is None:
            n_rows = int(geno.max()) + 1 if geno.size else 0
        elif geno.size and int(geno.max()) >= n_rows:
            raise ValueError('row holds a genotype row >= n_rows')
        self.n_rows = int(n_rows)

        # members (genotype rows) of each input node, before any collapse
        has = row >= 0
        m_indptr = np.concatenate([[0], np.cumsum(has)]).astype(np.int64)
        m_rows = row[has]

        pairs = _mz_pairs(n, mz, twin_of, 'mz')
        n_in = n
        if len(pairs):
            mother, father, sex, labels, m_indptr, m_rows = self._collapse(
                pairs, mother, father, sex, labels, m_indptr, m_rows)
            n = mother.size
        self.n_collapsed = n_in - n         # nodes removed by MZ collapsing

        _kinship._parents(mother, father)       # self-parent, mother == father
        # sexes: parents must fit their role; unknown sex is set from the role
        m_pos = mother[mother >= 0]
        f_pos = father[father >= 0]
        for p_arr, want, other, word in ((m_pos, SEX_FEMALE, SEX_MALE, 'mother'),
                                         (f_pos, SEX_MALE, SEX_FEMALE, 'father')):
            if p_arr.size:
                if np.any(sex[p_arr] == other):
                    raise ValueError('a node of the wrong sex is used as a %s' % word)
                sex[p_arr[sex[p_arr] == SEX_UNKNOWN]] = want
        if m_pos.size and f_pos.size:
            if n <= 64:
                if not set(m_pos.tolist()).isdisjoint(f_pos.tolist()):
                    raise ValueError('a node is used both as a mother and as a father')
            elif np.intersect1d(m_pos, f_pos).size:
                raise ValueError('a node is used both as a mother and as a father')

        self.mother, self.father, self.sex, self.labels = mother, father, sex, labels
        self.member_indptr, self.member_rows = m_indptr, m_rows
        cnt = np.diff(m_indptr)
        self.row = np.full(n, -1, dtype=np.int64)
        self.row[cnt > 0] = m_rows[m_indptr[:-1][cnt > 0]]
        m_nodes = np.repeat(np.arange(n, dtype=np.int64), cnt)
        if self.n_rows > 4096 and m_rows.size * 8 < self.n_rows:
            self._row_node = None
            o_mr = np.argsort(m_rows, kind='stable')
            self._m_rows_sorted = m_rows[o_mr]
            self._m_nodes_sorted = m_nodes[o_mr]
        else:
            rn = np.full(self.n_rows, -1, dtype=np.int64)
            rn[m_rows] = m_nodes
            self._row_node = rn
            self._m_rows_sorted = None
            self._m_nodes_sorted = None
        self.depth = _kinship.depth(mother, father)
        self.order = np.lexsort((np.arange(n), self.depth)).astype(np.int64)
        self._hend = None
        self._couples = None
        self._components = None

    # -- MZ collapse --------------------------------------------------------------------------

    @staticmethod
    def _collapse(pairs, mother, father, sex, labels, m_indptr, m_rows):
        n = mother.size
        rep = _union_find_groups(n, pairs)
        keep = rep == np.arange(n)
        new_of_kept = np.cumsum(keep) - 1
        new = new_of_kept[rep]                  # new index of every old node
        nn = int(keep.sum())

        def merge(vals, unknown, what):
            out = np.full(nn, unknown, dtype=vals.dtype)
            known = vals != unknown
            tgt = new[known]
            v = vals[known]
            out[tgt] = v
            if np.any(out[tgt] != v):
                raise ValueError('MZ group members have different %s' % what)
            return out

        # parents: map to new indices first (a parent may itself be a collapsed twin)
        mo = np.where(mother >= 0, new[np.maximum(mother, 0)], -1)
        fa = np.where(father >= 0, new[np.maximum(father, 0)], -1)
        mother2 = merge(mo, -1, 'mothers')
        father2 = merge(fa, -1, 'fathers')
        sex2 = merge(sex, SEX_UNKNOWN, 'sexes')
        labels2 = None if labels is None else labels[keep]
        # members: all rows of the group, sorted
        cnt = np.diff(m_indptr)
        owner = np.repeat(new, cnt)
        o = np.lexsort((m_rows, owner))
        rows2 = m_rows[o]
        indptr2 = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=nn))])
        return mother2, father2, sex2, labels2, indptr2.astype(np.int64), rows2

    # -- constructors -------------------------------------------------------------------------

    @classmethod
    def from_pedigree(cls, mother, father, row, sex=None, labels=None, *, mz=None,
                      twin_of=None, n_rows=None):
        """A full pedigree with latent nodes (simulated truth, a registry, a MAP pedigree).

        mother, father  (N,) node index of each parent, -1 unknown
        row             (N,) genotype row of each node, -1 latent
        sex             (N,) int8 (0 female, 1 male, -1 unknown), default all unknown
        labels          (N,) distinct names, optional
        mz, twin_of     MZ groups as lists of node indices, or (N,) index of a twin (-1
                        none); collapsed to one node (module docstring)
        n_rows          size of the genotype row space (default 1 + the largest row)"""
        return cls(mother, father, row, sex, labels, mz=mz, twin_of=twin_of, n_rows=n_rows)

    @classmethod
    def from_parents(cls, mother_row, father_row, family=None, sex=None, *, mz=None,
                     twin_of=None, labels=None, probands=None):
        """The first-degree skeleton over genotype rows 0..n-1 (as falconer.ped_impute's
        FamilyStructure skeleton), with a latent parent created where one is not genotyped.

        mother_row, father_row  (n,) genotype row of a genotyped parent, -1 none
        family     (n,) int sibship label (full sibs), -1 none; default none
        sex        (n,) int8, default unknown
        mz, twin_of  MZ groups of rows, or (n,) row of a twin (-1 none)
        labels     (n,) ids of the rows; latent parents are then named
                   '~<id>.M' / '~<id>.F' after the sibship's first row
        probands   rows that get latent parents (indices or (n,) bool mask; default all)

        Sibships: rows with the same family label, else rows with the same two genotyped
        parents; a row with one genotyped parent and no family label is its own sibship
        (its unknown parent is not assumed shared), as is a row with neither.  Within a
        family the genotyped parents must agree; MZ twins must share a sibship.  Each sibship
        missing a genotyped mother (father) gets one latent mother (father)."""
        mrow = _int_array(mother_row, 'mother_row')
        n = mrow.size
        frow = _int_array(father_row, 'father_row', n)
        fam = np.full(n, -1, dtype=np.int64) if family is None else _int_array(family, 'family', n)
        for name, a in (('mother_row', mrow), ('father_row', frow)):
            if np.any((a < -1) | (a >= n)):
                raise ValueError('%s must hold -1 or a row in [0, %d)' % (name, n))
        if probands is None:
            pmask = np.ones(n, dtype=bool)
        else:
            p = np.asarray(probands)
            pmask = p.astype(bool) if p.dtype == bool else np.zeros(n, dtype=bool)
            if p.dtype != bool:
                pmask[_int_array(p, 'probands')] = True
            if pmask.size != n:
                raise ValueError('probands mask must have %d entries' % n)
        if labels is not None:
            labels = np.asarray(labels).astype(str).ravel()
            if labels.size != n:
                raise ValueError('labels must have %d entries' % n)
        pairs = _mz_pairs(n, mz, twin_of, 'mz')
        twin_rep = _union_find_groups(n, pairs)

        # sibship key per row: family label, else both genotyped parents, else the twin group
        key = np.empty((n, 4), dtype=np.int64)        # (kind, a, b, c), lexicographic
        has_f = fam >= 0
        both = ~has_f & (mrow >= 0) & (frow >= 0)
        rest = ~has_f & ~both
        key[has_f] = np.stack([np.zeros(has_f.sum(), np.int64), fam[has_f],
                               np.zeros(has_f.sum(), np.int64),
                               np.zeros(has_f.sum(), np.int64)], axis=1)
        key[both] = np.stack([np.ones(both.sum(), np.int64), mrow[both], frow[both],
                              np.zeros(both.sum(), np.int64)], axis=1)
        key[rest] = np.stack([np.full(rest.sum(), 2, np.int64), twin_rep[rest],
                              np.zeros(rest.sum(), np.int64), np.zeros(rest.sum(), np.int64)],
                             axis=1)
        _, sib = np.unique(key, axis=0, return_inverse=True)
        sib = sib.ravel()
        if len(pairs) and np.any(sib[pairs[:, 0]] != sib[pairs[:, 1]]):
            raise ValueError('MZ twins must belong to the same sibship')
        n_sib = int(sib.max()) + 1 if n else 0
        # the sibship's genotyped parents (must agree within a family)
        sm = np.full(n_sib, -1, dtype=np.int64)
        sf = np.full(n_sib, -1, dtype=np.int64)
        for s_arr, r_arr, what in ((sm, mrow, 'mothers'), (sf, frow, 'fathers')):
            k = r_arr >= 0
            s_arr[sib[k]] = r_arr[k]
            if np.any(s_arr[sib[k]] != r_arr[k]):
                raise ValueError('rows of one family have different genotyped %s' % what)
        # latent parents for sibships with a proband, in order of the sibship's first row
        first = np.full(n_sib, n, dtype=np.int64)
        np.minimum.at(first, sib, np.arange(n, dtype=np.int64))
        has_proband = np.zeros(n_sib, dtype=bool)
        has_proband[sib[pmask]] = True
        sorder = np.argsort(first, kind='stable')
        mother = np.full(n, -1, dtype=np.int64)
        father = np.full(n, -1, dtype=np.int64)
        new_m, new_f = sm.copy(), sf.copy()
        lat_lab = []
        nxt = n
        for s in sorder[has_proband[sorder]]:
            for arr, suffix in ((new_m, '.M'), (new_f, '.F')):
                if arr[s] < 0:
                    arr[s] = nxt
                    nxt += 1
                    if labels is not None:
                        lat_lab.append(LATENT_PREFIX + labels[first[s]] + suffix)
        n_lat = nxt - n
        # every row takes its sibship's parents (a sibship without probands keeps only its
        # genotyped ones)
        mother[:] = new_m[sib]
        father[:] = new_f[sib]
        sex_all = np.concatenate([_sex_array(sex, n), np.full(n_lat, SEX_UNKNOWN, np.int8)])
        mother = np.concatenate([mother, np.full(n_lat, -1, np.int64)])
        father = np.concatenate([father, np.full(n_lat, -1, np.int64)])
        is_lat_m = np.zeros(n + n_lat, dtype=bool)
        is_lat_m[new_m[new_m >= n]] = True
        sex_all[n:][is_lat_m[n:]] = SEX_FEMALE
        sex_all[n:][~is_lat_m[n:]] = SEX_MALE
        row = np.concatenate([np.arange(n, dtype=np.int64), np.full(n_lat, -1, np.int64)])
        lab_all = None if labels is None else np.concatenate([labels, np.array(lat_lab, dtype=str)])
        twins = None
        if len(pairs):
            twins = np.concatenate([np.where(twin_rep != np.arange(n), twin_rep, -1),
                                    np.full(n_lat, -1, np.int64)])
        return cls(mother, father, row, sex_all, lab_all, twin_of=twins, n_rows=n)

    @classmethod
    def from_table(cls, table, fam, sex_coding='plink', *, mz=None):
        """A pedigree table in snipar's layout, FID IID FATHER_ID MOTHER_ID [SEX] (or a .fam's
        PID MID columns), one row per person.

        table       a pandas DataFrame or a dict of columns
        fam         the genotype rows' ids: a DataFrame with an IID column (as
                    falconer.geno.read_fam returns), or a sequence of IIDs, in row order.  A
                    person of the table whose IID is in fam is genotyped; anyone else
                    (including the reserved latent ids, '~...') is a latent node.
        sex_coding  coding of the SEX column: 'plink' (1 male, 2 female, else unknown; a
                    .fam or PED), 'ukb' (1 male, 0 female), 'names' ('male', 'female',
                    'unknown'); without a SEX column sex is unknown
        mz          MZ groups as lists of IIDs

        Parent id '0' or '' is unknown.  A parent id that is not in the IID column becomes a
        latent founder (nodes after the table's rows, sorted by id).  Ids are matched on IID
        alone, so they must be unique in the table and in fam."""
        def col(*names):
            for c in names:
                if c in table:
                    return np.asarray(table[c]).astype(str)
            return None
        iid = col('IID')
        dad = col('FATHER_ID', 'PID')
        mom = col('MOTHER_ID', 'MID')
        if iid is None or dad is None or mom is None:
            raise ValueError('the table needs columns IID, FATHER_ID (or PID) and MOTHER_ID '
                             '(or MID)')
        if np.unique(iid).size != iid.size:
            raise ValueError('IIDs of the table are not unique')
        fam_ids = np.asarray(fam['IID'] if hasattr(fam, 'columns') or isinstance(fam, dict)
                             else fam).astype(str)
        if np.unique(fam_ids).size != fam_ids.size:
            raise ValueError('IIDs of fam are not unique')
        par_ids = np.concatenate([dad, mom])
        par_ids = par_ids[~np.isin(par_ids, _MISSING_PARENT_IDS)]
        extra = np.unique(par_ids[~np.isin(par_ids, iid)])
        ids = np.concatenate([iid, extra])
        order = np.argsort(ids, kind='stable')
        sorted_ids = ids[order]

        def index(x):
            out = np.full(x.size, -1, dtype=np.int64)
            ok = ~np.isin(x, _MISSING_PARENT_IDS)
            pos = np.minimum(np.searchsorted(sorted_ids, x[ok]), sorted_ids.size - 1)
            hit = sorted_ids[pos] == x[ok]
            out[np.flatnonzero(ok)[hit]] = order[pos[hit]]
            return out
        n = ids.size
        mother = np.concatenate([index(mom), np.full(extra.size, -1, np.int64)])
        father = np.concatenate([index(dad), np.full(extra.size, -1, np.int64)])
        fo = np.argsort(fam_ids, kind='stable')
        fs = fam_ids[fo]
        pos = np.searchsorted(fs, ids)
        pos_c = np.minimum(pos, max(fs.size - 1, 0))
        found = (pos < fs.size) & (fs[pos_c] == ids) if fs.size else np.zeros(n, dtype=bool)
        row = np.where(found, fo[pos_c], -1).astype(np.int64)
        sexcol = col('SEX')
        if sexcol is None:
            sex = np.full(n, SEX_UNKNOWN, dtype=np.int8)
        else:
            if sex_coding == 'plink':
                s = sex_from_plink(np.asarray(table['SEX'], dtype=np.float64))
            elif sex_coding == 'ukb':
                s = sex_from_ukb(np.asarray(table['SEX'], dtype=np.float64))
            elif sex_coding == 'names':
                s = sex_names_to_int8(sexcol)
            else:
                raise ValueError("sex_coding must be 'plink', 'ukb' or 'names'")
            sex = np.concatenate([s, np.full(extra.size, SEX_UNKNOWN, np.int8)])
        groups = None
        if mz is not None:
            groups = [index(np.asarray(g).astype(str).ravel()) for g in mz]
            if any(np.any(g < 0) for g in groups):
                raise ValueError('mz: an id is not in the table')
        return cls(mother, father, row, sex, ids, mz=groups, n_rows=fam_ids.size)

    @classmethod
    def from_pairs(cls, row1, row2, kind, p=None, kinship=None, **kw):
        """The augmented pedigree of a pair table (relationship types or degrees between
        genotype rows, optional probabilities and kinship; glaive's builder): see
        falconer.fam_impute._augment.from_pairs for the arguments and the wiring rules."""
        from ._augment import from_pairs
        return from_pairs(row1, row2, kind, p, kinship, **kw)

    @staticmethod
    def from_structure(fs, *, iids=None, realized=None):
        """pedImpute's FamilyStructure (falconer.ped_impute.result): the skeleton graph, with
        kinship from the moment tables (a StructureGraph), the pair table for lin's soft
        membership, the pedigree sets as `.ensemble`, and optional realized kinship: see
        falconer.fam_impute._structure.from_structure for the arguments."""
        from ._structure import from_structure
        return from_structure(fs, iids=iids, realized=realized)

    @staticmethod
    def from_ensemble(members, component=None):
        """Weighted alternative pedigrees, [(graph_k, weight_k)] with an optional family label
        per member: a FamilyEnsemble (falconer.fam_impute._ensemble), which linear methods
        mix and everything else sees as its MAP graph."""
        from ._ensemble import from_ensemble
        return from_ensemble(members, component)

    # -- basic properties ---------------------------------------------------------------------

    @property
    def n_nodes(self):
        return int(self.mother.size)

    @property
    def latent(self):
        """(N,) bool: nodes without a genotype row."""
        return self.row < 0

    @property
    def genotyped(self):
        """(N,) bool: nodes with at least one genotype row."""
        return self.row >= 0

    def rows_of(self, v):
        """Genotype rows of node v (several for an MZ group, none for a latent node)."""
        return self.member_rows[self.member_indptr[v]:self.member_indptr[v + 1]]

    @property
    def row_node(self):
        """(n_rows,) int64 node of each genotype row (-1 when not in the graph).  Materialized
        on demand for sparse small-block graphs so ensembles do not allocate O(n_members * n_rows)."""
        if self._row_node is not None:
            return self._row_node
        rn = np.full(self.n_rows, -1, dtype=np.int64)
        if self._m_rows_sorted is not None and self._m_rows_sorted.size:
            rn[self._m_rows_sorted] = self._m_nodes_sorted
        return rn

    @row_node.setter
    def row_node(self, value):
        self._row_node = value

    def _node_of_int(self, r):
        """Node of a single genotype row `r` (-1 when not in the graph), without materializing
        dense `row_node`."""
        r = int(r)
        if self._row_node is not None:
            return int(self._row_node[r])
        mr = self._m_rows_sorted
        if mr is None or mr.size == 0:
            return -1
        pos = int(np.searchsorted(mr, r))
        if pos < mr.size and int(mr[pos]) == r:
            return int(self._m_nodes_sorted[pos])
        return -1

    def node_of(self, rows):
        """Node of each genotype row (-1 when not in the graph)."""
        rows = _int_array(rows, 'rows')
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= self.n_rows):
            raise ValueError('rows must be in [0, %d)' % self.n_rows)
        if self._row_node is not None:
            return self._row_node[rows]
        mr = self._m_rows_sorted
        if mr is None or mr.size == 0 or rows.size == 0:
            return np.full(rows.size, -1, dtype=np.int64)
        pos = np.searchsorted(mr, rows)
        pos_c = np.minimum(pos, mr.size - 1)
        hit = (pos < mr.size) & (mr[pos_c] == rows)
        return np.where(hit, self._m_nodes_sorted[pos_c], -1)

    def __repr__(self):
        return ('FamilyGraph(%d nodes: %d genotyped, %d latent; %d genotype rows; depth %d)'
                % (self.n_nodes, int(self.genotyped.sum()), int(self.latent.sum()),
                   self.n_rows, int(self.depth.max()) if self.n_nodes else 0))

    # -- structure ---------------------------------------------------------------------------

    def couples(self):
        """Couples (pairs of known parents with a child), sorted by (mother, father); see
        `Couples`."""
        if self._couples is None:
            n = self.n_nodes
            both = (self.mother >= 0) & (self.father >= 0)
            kids = np.flatnonzero(both)
            pm, pf = self.mother[kids], self.father[kids]
            pair = np.stack([pm, pf], axis=1)
            uniq, inv = (np.unique(pair, axis=0, return_inverse=True) if kids.size
                         else (np.zeros((0, 2), np.int64), np.zeros(0, np.int64)))
            inv = inv.ravel()
            of_node = np.full(n, -1, dtype=np.int64)
            of_node[kids] = inv
            o = np.lexsort((kids, inv))
            counts = np.bincount(inv, minlength=uniq.shape[0])
            self._couples = Couples(mother=uniq[:, 0].astype(np.int64),
                                    father=uniq[:, 1].astype(np.int64),
                                    indptr=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                                    children=kids[o].astype(np.int64), of_node=of_node)
        return self._couples

    def parents_of(self, rows=None):
        """Parents of the probands at genotype `rows` (default every row in the graph, in
        row order); see `ProbandParents`."""
        if rows is None:
            rows = (np.flatnonzero(self._row_node >= 0) if self._row_node is not None
                    else (self._m_rows_sorted.copy() if self._m_rows_sorted is not None
                          else np.zeros(0, dtype=np.int64)))
        node = self.node_of(rows)
        ok = node >= 0
        nn = np.maximum(node, 0)
        mo = np.where(ok, self.mother[nn], -1)
        fa = np.where(ok, self.father[nn], -1)
        mrow = np.where(mo >= 0, self.row[np.maximum(mo, 0)], -1)
        frow = np.where(fa >= 0, self.row[np.maximum(fa, 0)], -1)
        status = np.full((node.size, 2), -1, dtype=np.int8)
        for j, (p, r) in enumerate(((mo, mrow), (fa, frow))):
            status[(p >= 0) & (r >= 0), j] = 0
            status[(p >= 0) & (r < 0), j] = 1
        couple = np.where(ok, self.couples().of_node[nn], -1)
        return ProbandParents(node=node, mother=mo, father=fa, mother_row=mrow,
                              father_row=frow, status=status, couple=couple)

    def components(self):
        """Connected components of the parent-child graph; see `Components`."""
        if self._components is None:
            n = self.n_nodes
            r = np.concatenate([np.flatnonzero(self.mother >= 0), np.flatnonzero(self.father >= 0)])
            c = np.concatenate([self.mother[self.mother >= 0], self.father[self.father >= 0]])
            g = sp.csr_matrix((np.ones(r.size), (r, c)), shape=(n, n))
            k, lab = connected_components(g, directed=False) if n else (0, np.zeros(0, int))
            first = np.full(k, n, dtype=np.int64)
            np.minimum.at(first, lab, np.arange(n, dtype=np.int64))
            rank = np.empty(k, dtype=np.int64)
            rank[np.argsort(first, kind='stable')] = np.arange(k)
            label = rank[lab].astype(np.int64)
            o = np.lexsort((np.arange(n), label))
            counts = np.bincount(label, minlength=k)
            self._components = Components(label=label,
                                          indptr=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                                          nodes=o.astype(np.int64))
        return self._components

    # -- kinship ------------------------------------------------------------------------------

    @property
    def henderson(self):
        """The `_kinship.Henderson` record of the graph (L, D, F), computed on first use."""
        if self._hend is None:
            self._hend = _kinship.Henderson(self.mother, self.father, self.depth)
        return self._hend

    @property
    def inbreeding(self):
        """(N,) inbreeding coefficients F (Meuwissen and Luo)."""
        return self.henderson.F

    def kinship(self, a, b):
        """Kinship phi(a, b) of node pairs (arrays broadcast against each other)."""
        return self.henderson.kinship(a, b)

    def kinship_matrix(self, nodes=None, sparse=False):
        """Kinship matrix Phi among `nodes` (default all): dense, or CSR with sparse=True.
        The relationship matrix is K = 2 Phi."""
        return self.henderson.kinship_matrix(nodes, sparse)

    def degree(self, a, b):
        """Degree of relationship of node pairs from their kinship: round(-log2(phi) - 1),
        0 for a node with itself, -1 for unrelated pairs."""
        return _kinship.degree_of_kinship(self.kinship(a, b))

    def relatives(self, nodes, max_degree, min_degree=1, genotyped_only=False):
        """Relatives of each node in `nodes` with degree in [min_degree, max_degree] (the
        neighborhood within degree K); see `Relatives`.  genotyped_only: list only genotyped
        nodes.  The query node itself is listed only when min_degree is 0.  Cost: each query
        node's kinship row over the graph; in a deep pedigree (everyone sharing founders)
        those rows are dense, so trim it to a generation window above the cohort first."""
        nodes = _int_array(nodes, 'nodes')
        if np.any((nodes < 0) | (nodes >= self.n_nodes)):
            raise ValueError('nodes out of range')
        cand = self.genotyped if genotyped_only else None
        indptr, rel, phi, deg = _kinship.relatives_of(self.henderson, nodes, int(max_degree),
                                                      int(min_degree), cand)
        return Relatives(query=nodes, indptr=indptr, nodes=rel, kinship=phi, degree=deg)

    def a_inverse(self):
        """Henderson's A^-1 over all nodes, (N, N) CSR: the precision matrix of the genotypes
        in sigma units, A = 2 Phi (design section 5.4)."""
        return self.henderson.a_inverse()
