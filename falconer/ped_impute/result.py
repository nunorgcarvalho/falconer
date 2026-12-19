"""Result records of pedImpute (design sections 6.3 and 7.1).

`PedImputeResult` is a `falconer.results.Result` holding the output tables of `schema`
(pairs, skeleton, pedigrees, pedigree_weights, blocks, components) and the parameters used.
`FamilyStructure` is what `for_fam_impute()` hands to fam_impute: the skeleton arrays, the
pair table, the pedigree sets and the five second-moment tables of section 7.1, indexed by
rows of the genotype source, with sex as an int8 array (0 female, 1 male, -1 unknown).

The records, their validation, `pair_probs` (task A1) and the methods of the pedigree layer
(task B4: `map_pedigree`, `expected_kinship`, `to_ped`, `for_fam_impute`, built from the
tables `outputs.assemble` fills).  `FamilyStructure.from_pedigree` builds the hand-over from a
known pedigree (simulated truth) without inference, and `moment_tables` computes the five
second-moment tables of one pedigree.
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from ..results import Result
from . import schema, slots, types

__all__ = ['PedImputeResult', 'FamilyStructure', 'moment_tables']

_MOMENT_TABLES = ('couples', 'proband_couple', 'couple_relative', 'couple_couple',
                  'kinship_expected')
_OUTPUT_TABLES = ('pairs', 'skeleton', 'pedigrees', 'pedigree_weights', 'blocks',
                  'components', 'window_coparents', 'mate_pairs', 'mate_offspring', 'inlaws',
                  'networks')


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
    twin_of      int64 (n,), as the skeleton table: the lowest row of the twin group for its
                 other members, the second member for the lowest row, -1 for none; or None
                 (no twins).  A twin group is one node of the moment tables: its members
                 have identical rows in every table and kinship $\tfrac12(1+F)$ with each
                 other.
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
    twin_of: object = None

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
            'father_row': self.father_row,
            'twin_of': (np.full(self.n, -1, dtype=np.int64) if self.twin_of is None
                        else self.twin_of),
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
            cids = self.couples['couple_id']
            if cids.size:
                cmin, cmax = int(cids.min()), int(cids.max())
                use_mask = cmin >= 0 and cmax <= max(cids.size * 4, 10_000_000)
            else:
                cmin = cmax = 0
                use_mask = True
            if use_mask:
                present = np.zeros(cmax + 1 if cids.size else 0, dtype=np.bool_)
                if cids.size:
                    present[cids] = True
                for name, cols in (('proband_couple', ('couple_id',)), ('couple_relative', ('couple_id',)),
                                   ('couple_couple', ('couple_id1', 'couple_id2'))):
                    t = getattr(self, name)
                    if t is not None:
                        for c in cols:
                            v = t[c]
                            if v.size and (v.min() < 0 or v.max() >= present.size or not present[v].all()):
                                raise schema.SchemaError('%s.%s: couple_id not in couples' % (name, c))
            else:
                ids = set(cids.tolist())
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
                  couple_oriented=None, validate=True):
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
    pairs not listed have kinship 0).  `validate=False` returns the raw dicts of arrays
    (the pedigree average of `outputs` validates once, at the end).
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
    pr, pm, pf = (np.searchsorted(Q, x) for x in (rn, cm, cf))
    if Q.size <= 500:
        Phi = (slots._henderson_dense_fast(m, f, Q)
               if Q.size else np.zeros((0, 0), dtype=float))
        out = {'couples': {'couple_id': np.arange(C, dtype=np.int64), 'oriented': ori,
                           'phi_mm': Phi[pm, pm] if C else np.zeros(0),
                           'phi_ff': Phi[pf, pf] if C else np.zeros(0),
                           'phi_mf': Phi[pm, pf] if C else np.zeros(0)}}
        has = np.flatnonzero(rc >= 0)
        out['proband_couple'] = {'row': has, 'couple_id': rc[has]}
        if C and n:
            Pm = Phi[pm][:, pr]
            Pf = Phi[pf][:, pr]
            c, r = np.nonzero((Pm != 0) | (Pf != 0))
            out['couple_relative'] = {'couple_id': c.astype(np.int64),
                                      'genotyped_row': r.astype(np.int64),
                                      'phi_mother': Pm[c, r], 'phi_father': Pf[c, r]}
        else:
            out['couple_relative'] = {'couple_id': np.zeros(0, dtype=np.int64),
                                      'genotyped_row': np.zeros(0, dtype=np.int64),
                                      'phi_mother': np.zeros(0), 'phi_father': np.zeros(0)}
        if C > 1:
            Pm_all = Phi[pm]
            Pf_all = Phi[pf]
            Bmm = Pm_all[:, pm]
            Bmf = Pm_all[:, pf]
            Bfm = Pf_all[:, pm]
            Bff = Pf_all[:, pf]
            nz = (Bmm != 0) | (Bmf != 0) | (Bfm != 0) | (Bff != 0)
            c1, c2 = np.nonzero(np.triu(nz, k=1))
            out['couple_couple'] = {'couple_id1': c1.astype(np.int64),
                                    'couple_id2': c2.astype(np.int64),
                                    'phi_mm': Bmm[c1, c2], 'phi_mf': Bmf[c1, c2],
                                    'phi_fm': Bfm[c1, c2], 'phi_ff': Bff[c1, c2]}
        else:
            out['couple_couple'] = {'couple_id1': np.zeros(0, dtype=np.int64),
                                    'couple_id2': np.zeros(0, dtype=np.int64),
                                    'phi_mm': np.zeros(0), 'phi_mf': np.zeros(0),
                                    'phi_fm': np.zeros(0), 'phi_ff': np.zeros(0)}
        if n:
            K = Phi[pr][:, pr]
            mask = np.triu(K != 0, k=1)
            mask[np.arange(n), np.arange(n)] = True
            r1, r2 = np.nonzero(mask)
            out['kinship_expected'] = {'row1': r1.astype(np.int64),
                                       'row2': r2.astype(np.int64),
                                       'phi': K[r1, r2]}
        else:
            out['kinship_expected'] = {'row1': np.zeros(0, dtype=np.int64),
                                       'row2': np.zeros(0, dtype=np.int64),
                                       'phi': np.zeros(0)}
    else:
        Phi = slots.kinship_matrix(m, f, Q)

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
    if not validate:
        return out
    return {name: schema.validate_table(name, t) for name, t in out.items()}


@dataclass
class PedImputeResult(Result):
    """Output of pedImpute (design section 6.3).

    pairs             table 'pairs': id1, id2, type, orientation, p (the reported, blended
                      marginal), p_pairwise (layer 1), p_layer3 (pure layer 3)
    skeleton          table 'skeleton': family, mother_row, father_row, twin_of, p_skeleton
                      (by row of the sampled people)
    pedigrees, pedigree_weights, blocks    pedigree sets per block (schema tables), or None
                      in the pairs-only phase
    components        table 'components', or None
    iids              str array (n,): the sampled people's ids, by row
    sex               int8 array (n,) in fam_impute's coding, or None
    params            every prior and nuisance value with its provenance (a dict)
    moments           {name: table} of the five second-moment tables of section 7.1 (by row),
                      averaged over the pedigree posterior, or None
    latent            {'block', 'iid', 'p'} arrays: the probability that each latent person
                      exists (is listed by the kept pedigrees), or None
    window_coparents  table 'window_coparents': co-parent marginals of the dense driver's
                      windows for pairs no exactly searched piece holds (`dense` module notes),
                      or None
    mate_pairs, mate_offspring, inlaws, networks   the mates and in-laws layer (`mates`
                      module notes), or None without a mates table
    `outputs.assemble` builds the record from the three layers.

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
    moments: dict = None
    latent: dict = None
    mate_pairs: dict = None
    mate_offspring: dict = None
    inlaws: dict = None
    networks: dict = None
    window_coparents: dict = None

    _dict_exclude = ('pairs', 'skeleton', 'pedigrees', 'pedigree_weights', 'blocks',
                     'components', 'iids', 'sex', 'moments', 'latent', 'mate_pairs',
                     'mate_offspring', 'inlaws', 'networks', 'window_coparents')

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
        if self.moments is not None:
            for name in _MOMENT_TABLES:
                if name not in self.moments and name != 'couple_couple':
                    raise schema.SchemaError('moments lacks the table %r' % name)
            self.moments = {k: schema.validate_table(k, v) for k, v in self.moments.items()}
        if self.pedigree_weights is not None:
            if self.pedigrees is None:
                raise schema.SchemaError('pedigree_weights without pedigrees')
            pb, pp = self.pedigrees['block'], self.pedigrees['pedigree']
            wb, wp = self.pedigree_weights['block'], self.pedigree_weights['pedigree']
            if pb.size:
                psorted = (pb.size == 1) or bool(
                    ((pb[1:] > pb[:-1]) | ((pb[1:] == pb[:-1]) & (pp[1:] >= pp[:-1]))).all()
                )
                if psorted:
                    psb, psp = pb, pp
                else:
                    po = np.lexsort((pp, pb))
                    psb, psp = pb[po], pp[po]
                pm = np.empty(pb.size, dtype=np.bool_)
                pm[0] = True
                if pb.size > 1:
                    pm[1:] = (psb[1:] != psb[:-1]) | (psp[1:] != psp[:-1])
                ub_p, up_p = psb[pm], psp[pm]
            else:
                ub_p = up_p = np.zeros(0, dtype=np.int64)
            if wb.size:
                wsorted = (wb.size == 1) or bool(
                    ((wb[1:] > wb[:-1]) | ((wb[1:] == wb[:-1]) & (wp[1:] >= wp[:-1]))).all()
                )
                if wsorted:
                    wsb, wsp = wb, wp
                else:
                    wo = np.lexsort((wp, wb))
                    wsb, wsp = wb[wo], wp[wo]
                wm = np.empty(wb.size, dtype=np.bool_)
                wm[0] = True
                if wb.size > 1:
                    wm[1:] = (wsb[1:] != wsb[:-1]) | (wsp[1:] != wsp[:-1])
                ub_w, up_w = wsb[wm], wsp[wm]
            else:
                ub_w = up_w = np.zeros(0, dtype=np.int64)
            if not (np.array_equal(ub_p, ub_w) and np.array_equal(up_p, up_w)):
                raise schema.SchemaError('pedigrees and pedigree_weights list different pedigrees')
        # the pairs of each id pair account for all the mass
        p = self.pairs
        if len(p['p']):
            id1, id2, pv = p['id1'], p['id2'], p['p']
            if id1.size == 1:
                tot = pv
            else:
                diff = (id1[1:] != id1[:-1]) | (id2[1:] != id2[:-1])
                n_runs = int(diff.sum()) + 1
                cuts = np.empty(n_runs, dtype=np.int64)
                cuts[0] = 0
                cuts[1:] = np.flatnonzero(diff) + 1
                r1, r2 = id1[cuts], id2[cuts]
                if n_runs == 1 or bool(((r1[1:] > r1[:-1])
                                        | ((r1[1:] == r1[:-1]) & (r2[1:] > r2[:-1]))).all()):
                    runs_distinct = True
                else:
                    ro = np.lexsort((r2, r1))
                    sr1, sr2 = r1[ro], r2[ro]
                    runs_distinct = not bool(((sr1[1:] == sr1[:-1]) & (sr2[1:] == sr2[:-1])).any())
                if runs_distinct:
                    tot = np.add.reduceat(pv, cuts)
                else:
                    keys = np.char.add(np.char.add(id1, '\t'), id2)
                    _, inv = np.unique(keys, return_inverse=True)
                    tot = np.bincount(inv, weights=pv)
            if np.abs(tot - 1).max() > 1e-6:
                raise schema.SchemaError("pairs: the p of each pair (with its 'other' row) "
                                         "must sum to 1")
        return self

    def pair_probs(self, i, j):
        """{type code: p} for the pair (i, j), read from i's point of view, from the
        reported (blended) marginals (`p`); includes 'other'.  Types are reversed when i > j (the table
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

    def _rows_of(self, ids):
        """Rows of the given ids (a scalar or a sequence)."""
        if self.iids is None:
            raise ValueError('the result has no iids')
        ids = np.atleast_1d(np.asarray(ids)).astype(str)
        order = np.argsort(self.iids, kind='stable')
        pos = np.minimum(np.searchsorted(self.iids[order], ids), len(order) - 1)
        if (self.iids[order][pos] != ids).any():
            raise KeyError('unknown id')
        return order[pos]

    def map_pedigree(self, block=None):
        """The most probable pedigree of each block (or of one block): the rows of
        `pedigrees` with the largest weight per block (ties: the first), with `pedigree`
        renumbered 0.  None when there are no pedigree sets."""
        if self.pedigrees is None:
            return None
        w = self.pedigree_weights
        best = {}
        for b, k, p in zip(w['block'].tolist(), w['pedigree'].tolist(), w['p'].tolist()):
            if block is None or b == block:
                if b not in best or p > best[b][1]:
                    best[b] = (k, p)
        ped = self.pedigrees
        n = len(ped['iid'])
        if not best or n == 0:
            keep = np.zeros(n, dtype=bool)
        else:
            b_keys = np.array(sorted(best), dtype=np.int64)
            k_vals = np.array([best[int(b)][0] for b in b_keys], dtype=np.int64)
            pb = ped['block']
            pos = np.searchsorted(b_keys, pb)
            in_range = pos < b_keys.size
            idx = np.minimum(pos, b_keys.size - 1)
            keep = in_range & (b_keys[idx] == pb) & (ped['pedigree'] == k_vals[idx])
        out = {c: v[keep] for c, v in ped.items()}
        out['pedigree'] = np.zeros(int(keep.sum()), dtype=np.int64)
        return schema.validate_table('pedigrees', out)

    def expected_kinship(self, i=None, j=None):
        r"""The pedigree-expected kinship $\bar\phi$ among the sampled people, from the
        table `kinship_expected` (pairs not listed are 0).  `expected_kinship()` returns the
        symmetric sparse (n, n) matrix over rows; `expected_kinship(i, j)` the value for ids
        (scalars or equal-length sequences; `i == j` gives the self-kinship)."""
        if self.moments is None:
            raise ValueError('the result has no moment tables')
        k = self.moments['kinship_expected']
        n = len(self.iids)
        a, b, v = k['row1'], k['row2'], k['phi']
        off = a != b
        M = sp.coo_matrix((np.concatenate([v, v[off]]),
                           (np.concatenate([a, b[off]]), np.concatenate([b, a[off]]))),
                          shape=(n, n)).tocsr()
        if i is None and j is None:
            return M
        ri, rj = self._rows_of(i), self._rows_of(j)
        out = np.asarray(M[ri, rj]).ravel()
        return float(out[0]) if np.ndim(i) == 0 and np.ndim(j) == 0 else out

    def to_ped(self, path, *, sex=False, latent=True):
        """Write the most probable pedigrees (`map_pedigree`) in snipar's layout, `FID IID
        FATHER_ID MOTHER_ID` (space separated; a missing parent is 0).  Rows in no pedigree
        set (lone people) are written as founders; latent people are rows named `~<iid>.<slot>`.
        `sex=True` adds a `SEX` column in PLINK's coding.  `latent=False` writes only the
        sampled people (their latent parents stay named in the parent columns, with no row of
        their own).  Returns the path."""
        from .outputs import write_ped
        ped = self.map_pedigree()
        if ped is None:
            ped = {'iid': np.array([], dtype=str), 'father': np.array([], dtype=str),
                   'mother': np.array([], dtype=str), 'sex': np.array([], dtype=str),
                   'sampled': np.array([], dtype=bool)}
        if not latent:
            ped = {c: v[ped['sampled']] for c, v in ped.items()}
        sx = None
        if sex and self.sex is not None:
            ped = dict(ped)
            lone = np.setdiff1d(self.iids, ped['iid'])
            s_of = dict(zip(self.iids.tolist(),
                            schema.sex_int8_to_names(self.sex).tolist()))
            ped['iid'] = np.concatenate([ped['iid'], lone])
            ped['father'] = np.concatenate([ped['father'], np.full(lone.size, '')])
            ped['mother'] = np.concatenate([ped['mother'], np.full(lone.size, '')])
            ped['sex'] = np.concatenate([ped['sex'], np.array([s_of[i] for i in lone.tolist()],
                                                              dtype=str)])
            sx = True
        return write_ped(ped, path, None if sx else self.iids, sex=sx)

    def for_fam_impute(self):
        """The hand-over of section 7.1 as a `FamilyStructure` by genotype row: the skeleton
        arrays, the pair table, the pedigree sets and the five moment tables (ids of the rows:
        `self.iids`, which the pair table and the pedigree sets use).

        The kinship among genotyped rows handed over is the pedigree average (`phi_layer3` of
        `moments['kinship_expected']`) wherever the kept pedigrees give a nonzero kinship, so
        that it agrees with the four pedigree-only tables (couples, couple_relative, ...), and
        the layer-1 blend (`phi`) only where they give 0: relatives known from layer 1 alone,
        such as pairs across the pieces of a split block or in windows.  Blending an entry the
        pedigrees give breaks the joint matrix's positive semidefiniteness (a genotyped parent
        is both a slot and a row, so the two must have the same kinship with the child).  The
        entries the pedigrees give are exact averages of pedigree kinships; the layer-1-only
        entries are approximate, and with them the joint matrix can still be indefinite in rare
        cases, which fam_impute's repairs handle and count (`diagnostics['repairs']`).
        `moments` itself keeps the blend."""
        if self.moments is None:
            raise ValueError('the result has no moment tables (build it with outputs.assemble)')
        moments = dict(self.moments)
        ke = moments.get('kinship_expected')
        if ke is not None and 'phi_layer3' in ke:
            ke = dict(ke)
            ph3 = np.asarray(ke['phi_layer3'], float)
            ke['phi'] = np.where(ph3 != 0, ph3, np.asarray(ke['phi'], float))
            moments['kinship_expected'] = ke
        n = len(self.skeleton['family'])
        sex = self.sex if self.sex is not None else np.full(n, schema.SEX_UNKNOWN, np.int8)
        sk = self.skeleton
        tw = sk['twin_of'] if (np.asarray(sk['twin_of']) >= 0).any() else None
        return FamilyStructure(
            sex=sex, family=sk['family'], mother_row=sk['mother_row'],
            father_row=sk['father_row'], pairs=self.pairs, pedigrees=self.pedigrees,
            pedigree_weights=self.pedigree_weights, blocks=self.blocks, twin_of=tw,
            **moments).validate()
