"""Result records of pedImpute (design sections 6.3 and 7.1).

`PedImputeResult` is a `falconer.results.Result` holding the output tables of `schema`
(pairs, skeleton, pedigrees, pedigree_weights, blocks, components) and the parameters used.
`FamilyStructure` is what `for_fam_impute()` hands to fam_impute: the skeleton arrays, the
pair table, the pedigree sets and the five second-moment tables of section 7.1, indexed by
rows of the genotype source, with sex as an int8 array (0 female, 1 male, -1 unknown).

This is the skeleton (task A1): the records, their validation and `pair_probs`.  The methods
that need the pedigree layer (`map_pedigree`, `expected_kinship`, `to_ped`, `for_fam_impute`)
raise NotImplementedError until their tasks land.  `FamilyStructure.from_pedigree` builds the
hand-over from a known pedigree (simulated truth) without inference, and `moment_tables`
computes the five second-moment tables of one pedigree.
"""
from dataclasses import dataclass, field

import numpy as np

from ..results import Result
from . import schema, slots, types

__all__ = ['PedImputeResult', 'FamilyStructure', 'moment_tables']

_MOMENT_TABLES = ('couples', 'proband_couple', 'couple_relative', 'couple_couple',
                  'kinship_expected')
_OUTPUT_TABLES = ('pairs', 'skeleton', 'pedigrees', 'pedigree_weights', 'blocks',
                  'components')


@dataclass
class FamilyStructure:
    """The hand-over to fam_impute (design section 7.1), indexed by rows of the genotype source.

    sex          int8 (n,): 0 female, 1 male, -1 unknown
    family       int64 (n,): sibship label, -1 for none
    mother_row   int64 (n,): row of a sampled mother, -1 for none
    father_row   int64 (n,): row of a sampled father, -1 for none
    pairs        the pair table (schema 'pairs'), or None
    pedigrees, pedigree_weights, blocks    the pedigree sets (schema tables), or None
    couples, proband_couple, couple_relative, couple_couple, kinship_expected
                 the second-moment tables of section 7.1 (schema tables), or None
    """
    sex: np.ndarray
    family: np.ndarray
    mother_row: np.ndarray
    father_row: np.ndarray
    pairs: object = None
    pedigrees: object = None
    pedigree_weights: object = None
    blocks: object = None
    couples: object = None
    proband_couple: object = None
    couple_relative: object = None
    couple_couple: object = None
    kinship_expected: object = None

    @property
    def n(self):
        return len(self.sex)

    @classmethod
    def from_pedigree(cls, pedigree, rows, *, sex=None, base_generation=None):
        r"""The hand-over of a known pedigree (simulated truth), without inference: the
        first-degree skeleton and the five second-moment tables of section 7.1.

        pedigree   anything with `mother` and `father` arrays over its nodes (global indices,
                   -1 for an unknown parent), as attributes or keys, and optionally `sex`
                   (0 female, 1 male, -1 unknown) and `generation`; a popstatgensim
                   `Pedigree` qualifies
        rows       (n,) int: the node of each genotype row, in row order
        sex        optional int (n,) per row; default: the pedigree's sex at `rows`, else -1
        base_generation   nodes of this generation or earlier are treated as unrelated and
                   not inbred (their parents are dropped), as popstatgensim's
                   `Pedigree.kinship(..., base_generation)`; needs `generation`

        Every row gets a couple: its two parents.  Full siblings share one; a parent missing
        from the pedigree (a founder's, or past `base_generation`) is a new latent founder of
        that row alone.  `family` is the couple id, `mother_row`/`father_row` the row of a
        genotyped parent (-1 otherwise), and every couple is oriented.  The tables hold the
        exact pedigree kinship $\phi$ (with inbreeding), so `couples.phi_mm` is
        $(1 + F_M)/2$; see `moment_tables` for which pairs are listed.  The pair table and the
        pedigree sets are left None.
        """
        m, f, psex, gen = _pedigree_arrays(pedigree)
        N = m.size
        rows = np.asarray(rows, dtype=np.int64).ravel()
        if np.unique(rows).size != rows.size or ((rows < 0) | (rows >= N)).any():
            raise ValueError('rows must be distinct nodes of the pedigree')
        n = rows.size
        if base_generation is not None:
            if gen is None:
                raise ValueError('base_generation needs the pedigree generation array')
            cut = gen <= int(base_generation)
            m = np.where(cut, -1, m)
            f = np.where(cut, -1, f)
        pm, pf = m[rows].copy(), f[rows].copy()
        miss_m, miss_f = np.flatnonzero(pm < 0), np.flatnonzero(pf < 0)
        pm[miss_m] = N + np.arange(miss_m.size)
        pf[miss_f] = N + miss_m.size + np.arange(miss_f.size)
        extra = miss_m.size + miss_f.size
        m = np.concatenate([m, np.full(extra, -1, dtype=np.int64)])
        f = np.concatenate([f, np.full(extra, -1, dtype=np.int64)])
        m[rows], f[rows] = pm, pf
        couple_of = {}
        row_couple = np.empty(n, dtype=np.int64)
        for r, key in enumerate(zip(pm.tolist(), pf.tolist())):
            row_couple[r] = couple_of.setdefault(key, len(couple_of))
        cm = np.array([k[0] for k in couple_of], dtype=np.int64)
        cf = np.array([k[1] for k in couple_of], dtype=np.int64)
        row_of = np.full(m.size, -1, dtype=np.int64)
        row_of[rows] = np.arange(n)
        tables = moment_tables(m, f, rows, cm, cf, row_couple=row_couple,
                               couple_oriented=np.ones(cm.size, dtype=bool))
        if sex is not None:
            s = np.asarray(sex)
            if s.shape != (n,):
                raise ValueError('sex must have one entry per row')
        elif psex is not None:
            s = np.asarray(psex)[rows]
        else:
            s = np.full(n, schema.SEX_UNKNOWN)
        fs = cls(sex=s.astype(np.int8), family=row_couple, mother_row=row_of[pm],
                 father_row=row_of[pf], **tables)
        return fs.validate()

    def validate(self):
        """Check the arrays and every table present; returns self."""
        self.sex = np.asarray(self.sex)
        if self.sex.dtype != np.int8:
            raise schema.SchemaError('FamilyStructure.sex must be an int8 array '
                                     '(0 female, 1 male, -1 unknown), got %s' % self.sex.dtype)
        schema.sex_int8_to_names(self.sex)      # raises on any other code
        sk = schema.validate_table('skeleton', {
            'family': self.family, 'mother_row': self.mother_row,
            'father_row': self.father_row, 'twin_of': np.full(self.n, -1, dtype=np.int64),
            'p_skeleton': np.ones(self.n)})
        if len(sk['family']) != self.n:
            raise schema.SchemaError('FamilyStructure: arrays of different lengths')
        for name in ('pairs', 'pedigrees', 'pedigree_weights', 'blocks') + _MOMENT_TABLES:
            t = getattr(self, name)
            if t is not None:
                setattr(self, name, schema.validate_table(name, t))
        for name, cols in (('proband_couple', ('row',)), ('couple_relative', ('genotyped_row',)),
                           ('kinship_expected', ('row1', 'row2'))):
            t = getattr(self, name)
            if t is not None:
                for c in cols:
                    if len(t[c]) and (t[c].min() < 0 or t[c].max() >= self.n):
                        raise schema.SchemaError('%s.%s: row out of range' % (name, c))
        if self.couples is not None:
            ids = set(self.couples['couple_id'].tolist())
            for name, cols in (('proband_couple', ('couple_id',)), ('couple_relative', ('couple_id',)),
                               ('couple_couple', ('couple_id1', 'couple_id2'))):
                t = getattr(self, name)
                if t is not None:
                    for c in cols:
                        if not set(t[c].tolist()) <= ids:
                            raise schema.SchemaError('%s.%s: couple_id not in couples' % (name, c))
        return self


def _pedigree_arrays(pedigree):
    """mother, father (int64), sex (or None), generation (or None) of a pedigree object or
    mapping."""
    def get(name):
        if hasattr(pedigree, 'keys'):
            return pedigree[name] if name in pedigree else None
        return getattr(pedigree, name, None)

    m, f = get('mother'), get('father')
    if m is None or f is None:
        raise ValueError('the pedigree needs mother and father arrays')
    m, f = slots._as_parents(m, f)
    sex, gen = get('sex'), get('generation')
    if sex is not None:
        sex = np.asarray(sex).ravel()
        if sex.size != m.size:
            raise ValueError('pedigree sex must have one entry per node')
    if gen is not None:
        gen = np.asarray(gen).ravel()
        if gen.size != m.size:
            raise ValueError('pedigree generation must have one entry per node')
    return m, f, sex, gen


def moment_tables(mother, father, row_node, couple_mother, couple_father, *, row_couple=None,
                  couple_oriented=None):
    r"""The five second-moment tables of design section 7.1 for ONE pedigree, with exact
    pedigree kinship $\phi$ (`slots.kinship_matrix`).  Averaging them over a pedigree
    posterior (task B4) gives the hand-over; `FamilyStructure.from_pedigree` uses one.

    mother, father         (N,) int: parents of every node, -1 for unknown
    row_node               (n,) int: the node of each genotype row
    couple_mother, couple_father   (C,) int: the two parent nodes of each couple (couple_id is
                           the position)
    row_couple             (n,) int: couple of each row, -1 for none (default: none)
    couple_oriented        (C,) bool (default: all True)

    Returns {name: table} for 'couples' (every couple), 'proband_couple' (rows with a couple),
    'couple_relative' (each couple with every row of nonzero kinship to either parent; a
    genotyped parent is a relative of her own couple, with her self-kinship), 'couple_couple'
    (pairs couple_id1 < couple_id2 with any nonzero kinship between their parents) and
    'kinship_expected' (every row with itself, and pairs row1 < row2 of nonzero kinship;
    pairs not listed have kinship 0).
    """
    m, f = slots._as_parents(mother, father)
    rn = np.asarray(row_node, dtype=np.int64).ravel()
    cm = np.asarray(couple_mother, dtype=np.int64).ravel()
    cf = np.asarray(couple_father, dtype=np.int64).ravel()
    n, C = rn.size, cm.size
    if cf.size != C or (cm == cf).any():
        raise ValueError('a couple is two distinct parent nodes')
    rc = (np.full(n, -1, dtype=np.int64) if row_couple is None
          else np.asarray(row_couple, dtype=np.int64).ravel())
    ori = (np.ones(C, dtype=bool) if couple_oriented is None
           else np.asarray(couple_oriented, dtype=bool).ravel())
    Q = np.unique(np.concatenate([rn, cm, cf]))
    Phi = slots.kinship_matrix(m, f, Q)
    pr, pm, pf = (np.searchsorted(Q, x) for x in (rn, cm, cf))

    def at(A, i, j):
        return np.asarray(A[i, j]).ravel() if len(i) else np.zeros(0)

    out = {'couples': {'couple_id': np.arange(C), 'oriented': ori,
                       'phi_mm': at(Phi, pm, pm), 'phi_ff': at(Phi, pf, pf),
                       'phi_mf': at(Phi, pm, pf)}}
    has = np.flatnonzero(rc >= 0)
    out['proband_couple'] = {'row': has, 'couple_id': rc[has]}
    # couple_relative: rows related to either parent
    Pm, Pf = Phi[pm][:, pr], Phi[pf][:, pr]
    nz = ((Pm != 0) + (Pf != 0)).tocoo()
    o = np.lexsort((nz.col, nz.row))
    c, r = nz.row[o].astype(np.int64), nz.col[o].astype(np.int64)
    out['couple_relative'] = {'couple_id': c, 'genotyped_row': r,
                              'phi_mother': at(Pm, c, r), 'phi_father': at(Pf, c, r)}
    # couple_couple: c1 < c2 with any kinship between their parents
    blocks = {'phi_mm': Phi[pm][:, pm], 'phi_mf': Phi[pm][:, pf],
              'phi_fm': Phi[pf][:, pm], 'phi_ff': Phi[pf][:, pf]}
    nz = None
    for B in blocks.values():
        nz = (B != 0) if nz is None else nz + (B != 0)
    nz = nz.tocoo() if C else None
    if C:
        keep = nz.row < nz.col
        c1, c2 = nz.row[keep].astype(np.int64), nz.col[keep].astype(np.int64)
        o = np.lexsort((c2, c1))
        c1, c2 = c1[o], c2[o]
    else:
        c1 = c2 = np.zeros(0, dtype=np.int64)
    cc = {'couple_id1': c1, 'couple_id2': c2}
    for name, B in blocks.items():
        cc[name] = at(B, c1, c2)
    out['couple_couple'] = cc
    # kinship_expected among rows: the diagonal and the nonzero pairs above it
    K = Phi[pr][:, pr].tocoo()
    keep = K.row < K.col
    r1 = np.concatenate([np.arange(n), K.row[keep].astype(np.int64)])
    r2 = np.concatenate([np.arange(n), K.col[keep].astype(np.int64)])
    o = np.lexsort((r2, r1))
    r1, r2 = r1[o], r2[o]
    out['kinship_expected'] = {'row1': r1, 'row2': r2, 'phi': at(Phi[pr][:, pr], r1, r2)}
    return {name: schema.validate_table(name, t) for name, t in out.items()}


@dataclass
class PedImputeResult(Result):
    """Output of pedImpute (design section 6.3).

    pairs             table 'pairs': id1, id2, type, orientation, p, p_pairwise
    skeleton          table 'skeleton': family, mother_row, father_row, twin_of, p_skeleton
                      (by row of the sampled people)
    pedigrees, pedigree_weights, blocks    pedigree sets per block (schema tables), or None
                      in the pairs-only phase
    components        table 'components', or None
    iids              str array (n,): the sampled people's ids, by row
    sex               int8 array (n,) in fam_impute's coding, or None
    params            every prior and nuisance value with its provenance (a dict)

    `messages`, `timing` and `diagnostics` are those of `falconer.results.Result`.
    """
    pairs: dict = None
    skeleton: dict = None
    pedigrees: object = None
    pedigree_weights: object = None
    blocks: object = None
    components: object = None
    iids: object = None
    sex: object = None
    params: dict = field(default_factory=dict)

    _dict_exclude = ('pairs', 'skeleton', 'pedigrees', 'pedigree_weights', 'blocks',
                     'components', 'iids', 'sex')

    def validate(self):
        """Validate every table present (normalizing it in place) and the links between them;
        returns self."""
        for name in _OUTPUT_TABLES:
            t = getattr(self, name)
            if t is not None:
                setattr(self, name, schema.validate_table(name, t))
        if self.pairs is None or self.skeleton is None:
            raise schema.SchemaError('PedImputeResult needs pairs and skeleton')
        n = len(self.skeleton['family'])
        if self.iids is not None:
            self.iids = np.asarray(self.iids).astype(str)
            if len(self.iids) != n:
                raise schema.SchemaError('iids has %d entries, the skeleton %d' % (len(self.iids), n))
        if self.sex is not None:
            self.sex = np.asarray(self.sex)
            if self.sex.dtype != np.int8 or len(self.sex) != n:
                raise schema.SchemaError('sex must be an int8 array over the sampled people')
            schema.sex_int8_to_names(self.sex)
        if self.pedigree_weights is not None:
            if self.pedigrees is None:
                raise schema.SchemaError('pedigree_weights without pedigrees')
            a = set(zip(self.pedigrees['block'].tolist(), self.pedigrees['pedigree'].tolist()))
            b = set(zip(self.pedigree_weights['block'].tolist(),
                        self.pedigree_weights['pedigree'].tolist()))
            if a != b:
                raise schema.SchemaError('pedigrees and pedigree_weights list different pedigrees')
        # the pairs of each id pair account for all the mass
        p = self.pairs
        if len(p['p']):
            keys = np.char.add(np.char.add(p['id1'], '\t'), p['id2'])
            _, inv = np.unique(keys, return_inverse=True)
            tot = np.bincount(inv, weights=p['p'])
            if np.abs(tot - 1).max() > 1e-6:
                raise schema.SchemaError("pairs: the p of each pair (with its 'other' row) "
                                         "must sum to 1")
        return self

    def pair_probs(self, i, j):
        """{type code: p} for the pair (i, j), read from i's point of view, from the
        pedigree marginals (`p`); includes 'other'.  Types are reversed when i > j (the table
        is canonical).  Empty dict if the pair has no rows."""
        i, j = str(i), str(j)
        flip = i > j
        a, b = (j, i) if flip else (i, j)
        m = (self.pairs['id1'] == a) & (self.pairs['id2'] == b)
        out = {}
        for ty, p in zip(self.pairs['type'][m].tolist(), self.pairs['p'][m].tolist()):
            if flip and ty != schema.OTHER:
                ty = types.reverse(ty)
            out[ty] = out.get(ty, 0.0) + p
        return out

    def map_pedigree(self):
        raise NotImplementedError('needs the pedigree layer (design task B4)')

    def expected_kinship(self, *args, **kwargs):
        raise NotImplementedError('needs the pedigree layer (design task B4)')

    def to_ped(self, path):
        raise NotImplementedError('needs the pedigree layer (design task B4)')

    def for_fam_impute(self):
        raise NotImplementedError('needs the pedigree layer (design task B4)')
