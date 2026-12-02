"""Result records of pedImpute (design sections 6.3 and 7.1).

`PedImputeResult` is a `falconer.results.Result` holding the output tables of `schema`
(pairs, skeleton, pedigrees, pedigree_weights, blocks, components) and the parameters used.
`FamilyStructure` is what `for_fam_impute()` hands to fam_impute: the skeleton arrays, the
pair table, the pedigree sets and the five second-moment tables of section 7.1, indexed by
rows of the genotype source, with sex as an int8 array (0 female, 1 male, -1 unknown).

This is the skeleton (task A1): the records, their validation and `pair_probs`.  The methods
that need the pedigree layer (`map_pedigree`, `expected_kinship`, `to_ped`, `for_fam_impute`)
raise NotImplementedError until their tasks land.
"""
from dataclasses import dataclass, field

import numpy as np

from ..results import Result
from . import schema, types

__all__ = ['PedImputeResult', 'FamilyStructure']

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
