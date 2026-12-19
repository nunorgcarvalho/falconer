"""Tables of pedImpute: definitions, validation and text files (design sections 6 and 7.1).

In memory a table is a dict {column: 1-D NumPy array}, all columns of one length.  A table is
described by a `TableSpec` (columns with a kind, whether required, and for enums the allowed
values); `validate_table(name, table)` checks one against the spec of that name and returns a
normalized copy (arrays of the spec's dtype), `read_table` / `write_table` move one to and from
tab-separated text (gzipped when the path ends in .gz).  Missing numbers are NaN in memory and
'NA' in files.  Strings are never interpreted: an id 'NA' stays an id.

Kinds: 'str' (str array), 'float', 'int' (int64), 'bool', and 'enum' (str array whose values
must be in the spec's list).  Columns not in the spec are an error with `extra='error'`, are
left alone with `extra='keep'` (the default) and are dropped with `extra='drop'`.

Input tables (section 6.1)         individuals, pair_summary, segments, side_evidence,
                                   known_links, universe, mates
Mates and in-laws (`mates`)        mate_pairs, mate_offspring, inlaws, networks
Output tables (section 6.3)        pairs, skeleton, pedigrees, pedigree_weights, blocks,
                                   components, window_coparents
Hand-over tables (section 7.1)     couples, proband_couple, couple_relative, couple_couple,
                                   kinship_expected

`EvidenceProfile` names the evidence a pair table carries (tool, mode, thresholds, map,
inclusion rule, library); `PedInput` bundles the input tables, the profiles and the params
(a plain dict) and validates the references between them.

Sex.  Inside the package sex is an int8 array in popstatgensim's coding: 0 female, 1 male,
-1 unknown (SEX_FEMALE, SEX_MALE, SEX_UNKNOWN).  The input table `individuals` and the
pedigree tables hold the names 'male', 'female', 'unknown' (SEX_NAMES); named converters
(`sex_names_to_int8`, `sex_int8_to_names`, `sex_from_plink`, `sex_from_ukb`,
`sex_to_plink`) are the only way file codes get in or out.

Ids.  Canonical pairs have id1 < id2 as strings.  An id is non-empty and does not begin with
'-' (a PLINK option) or '~' (the prefix of latent people, `LATENT_PREFIX`); with
`strict_ids=True` it also has no '_' (IBDkin and snipar join FID_IID).

Public names: SchemaError, Column, TableSpec, SPECS, SEX_*, sex converters, LATENT_PREFIX,
OTHER, validate_table, empty_table, read_table, write_table, canonical_pair, check_ids,
EvidenceProfile, PedInput.
"""
import csv
import json
import math
import os
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from . import types as _types

__all__ = ['SchemaError', 'Column', 'TableSpec', 'SPECS', 'SEX_FEMALE', 'SEX_MALE',
           'SEX_UNKNOWN', 'SEX_NAMES', 'sex_names_to_int8', 'sex_int8_to_names',
           'sex_from_plink', 'sex_from_ukb', 'sex_to_plink', 'LATENT_PREFIX', 'OTHER',
           'validate_table', 'empty_table', 'read_table', 'write_table', 'canonical_pair',
           'check_ids', 'EvidenceProfile', 'PedInput']

LATENT_PREFIX = '~'     # latent people are named ~<iid>.M, ~<iid>.FM, ...; no real id begins so
OTHER = 'other'         # type of the residual row of a pair in the `pairs` table

SEX_FEMALE, SEX_MALE, SEX_UNKNOWN = 0, 1, -1
SEX_NAMES = ('male', 'female', 'unknown')


class SchemaError(ValueError):
    """A table or record does not match its definition."""


# ---- sex ---------------------------------------------------------------------------------

def sex_names_to_int8(names):
    """'female' -> 0, 'male' -> 1, 'unknown' -> -1, as an int8 array.  Anything else is an
    error (no silent fallback)."""
    names = np.asarray(names).astype(str)
    out = np.full(names.shape, SEX_UNKNOWN, dtype=np.int8)
    out[names == 'female'] = SEX_FEMALE
    out[names == 'male'] = SEX_MALE
    bad = ~np.isin(names, SEX_NAMES)
    if bad.any():
        raise SchemaError("sex must be 'male', 'female' or 'unknown'; got %s"
                          % sorted(set(names[bad].tolist()))[:5])
    return out


_SEX_LUT = np.array(['female', 'male', 'unknown'])


def sex_int8_to_names(codes):
    """0 -> 'female', 1 -> 'male', -1 -> 'unknown' (a str array)."""
    codes = np.asarray(codes)
    if codes.dtype.kind in 'iu':
        if codes.size and (int(codes.min()) < -1 or int(codes.max()) > 1):
            raise SchemaError('sex codes must be 0 (female), 1 (male) or -1 (unknown)')
        return _SEX_LUT[codes]
    if not np.isin(codes, (SEX_FEMALE, SEX_MALE, SEX_UNKNOWN)).all():
        raise SchemaError('sex codes must be 0 (female), 1 (male) or -1 (unknown)')
    return _SEX_LUT[codes.astype(np.int8)]


def _as_float_codes(codes):
    return np.asarray(codes, dtype=np.float64)


def sex_from_plink(codes):
    """PLINK .fam/.psam coding (1 male, 2 female, 0 or anything else unknown) to int8."""
    c = _as_float_codes(codes)
    out = np.full(c.shape, SEX_UNKNOWN, dtype=np.int8)
    out[c == 1] = SEX_MALE
    out[c == 2] = SEX_FEMALE
    return out


def sex_to_plink(codes):
    """int8 sex to PLINK coding (1 male, 2 female, 0 unknown), an int8 array."""
    codes = np.asarray(codes)
    out = np.zeros(codes.shape, dtype=np.int8)
    out[codes == SEX_MALE] = 1
    out[codes == SEX_FEMALE] = 2
    return out


def sex_from_ukb(codes):
    """UK Biobank coding (1 male, 0 female, NaN or anything else unknown) to int8."""
    c = _as_float_codes(codes)
    out = np.full(c.shape, SEX_UNKNOWN, dtype=np.int8)
    out[c == 1] = SEX_MALE
    out[c == 0] = SEX_FEMALE
    return out


# ---- ids ---------------------------------------------------------------------------------

def check_ids(ids, what='id', strict_ids=False):
    """Raise SchemaError if an id is empty, begins with '-' or '~' (or, when strict_ids,
    contains '_')."""
    a = np.asarray(ids)
    if a.size == 0:
        return
    if a.dtype.kind != 'U':
        a = a.astype(str)
    bad = (a == '') | np.char.startswith(a, '-') | np.char.startswith(a, LATENT_PREFIX)
    if strict_ids:
        bad |= np.char.find(a, '_') >= 0
    if bad.any():
        i = str(a[int(np.flatnonzero(bad)[0])])
        if i == '':
            raise SchemaError('%s: empty id' % what)
        if i[0] in '-' + LATENT_PREFIX:
            raise SchemaError("%s: an id cannot begin with %r (%r)" % (what, i[0], i))
        raise SchemaError("%s: '_' in id %r (strict_ids)" % (what, i))


def canonical_pair(id1, id2):
    """(id1, id2) ordered as strings, smaller first."""
    id1, id2 = str(id1), str(id2)
    return (id1, id2) if id1 <= id2 else (id2, id1)


# ---- specs -------------------------------------------------------------------------------

_KINDS = ('str', 'float', 'int', 'bool', 'enum')


@dataclass(frozen=True)
class Column:
    """One column: name, kind, required, allowed values (enum only), and a one-line note."""
    name: str
    kind: str
    required: bool = False
    values: tuple = ()
    note: str = ''

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise ValueError('bad column kind %r' % self.kind)


@dataclass(frozen=True)
class TableSpec:
    """A table: its name, its columns in file order, and `key` (columns that identify a row,
    unique together when `unique`)."""
    name: str
    columns: tuple
    key: tuple = ()
    unique: bool = False
    note: str = ''

    def column(self, name):
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    @property
    def names(self):
        return tuple(c.name for c in self.columns)


def _c(name, kind, required=False, values=(), note=''):
    return Column(name, kind, required, tuple(values), note)


_SEX = ('male', 'female', 'unknown')
_ROLE = ('mother', 'father')

SPECS = {s.name: s for s in [
    TableSpec('individuals', (
        _c('iid', 'str', True), _c('sex', 'enum', True, _SEX),
        _c('p_male', 'float', note='probabilistic sex'),
        _c('birth_year', 'float'), _c('birth_year_sd', 'float'),
        _c('visit_year', 'float', note='date of the recruitment visit in years (e.g. 2008.5); '
           'with a known participation by age at the visit (`params` "recruitment") it '
           'replaces the flat birth-year window when age parameters are learned'),
        _c('genotyped', 'bool', note='false for placeholders supplied by the user'),
        _c('F_hbd', 'float'), _c('population', 'str'), _c('pofo_prob', 'float'),
        _c('mate_listable', 'bool', note='could have been listed in the mates table (UK '
           'Biobank: home coordinates and an assessment visit); the absence term of `mates` '
           'applies only to pairs of such people; absent: nobody'),
        _c('mate_home', 'str', note="the listing rule's home key (UK Biobank: the 1 km home "
           "cell), for the match-pattern absence term of `mates`; '' unknown"),
        _c('mate_area', 'str', note="the rule's area key (UK Biobank: the Townsend index of "
           "the home's output area); '' unknown"),
        _c('mate_center', 'str', note="the rule's visit place (UK Biobank: assessment center)"),
        _c('mate_date', 'str', note="the rule's visit day; '' unknown"),
    ), key=('iid',), unique=True, note='one row per sampled person'),
    TableSpec('universe', (_c('iid', 'str', True),), key=('iid',), unique=True,
              note='everyone the pair table was computed over'),
    TableSpec('pair_summary', (
        _c('id1', 'str', True), _c('id2', 'str', True),
        _c('profile', 'str', note='key of the evidence profile; empty for the only one'),
        _c('kinship', 'float'), _c('ibs0', 'float'), _c('hethet', 'float'), _c('n_snp', 'int'),
        _c('ibd0', 'float'), _c('ibd1', 'float'), _c('ibd2', 'float'),
        _c('n_seg_ibd1', 'int'), _c('n_seg_ibd2', 'int'),
        _c('len_ibd1_cm', 'float'), _c('len_ibd2_cm', 'float'), _c('n_seg_merged', 'int'),
        _c('hap_score_1', 'float'), _c('hap_score_2', 'float'),
        _c('x_ibd_cm', 'float'), _c('x_max_seg_cm', 'float'), _c('mt_mvs', 'float'),
        _c('degree_call', 'str', note='the source tool call, for comparison only'),
        _c('type_call', 'str', note='the source tool call, for comparison only'),
    ), key=('id1', 'id2', 'profile'), unique=True, note='canonical pairs, id1 < id2'),
    TableSpec('segments', (
        _c('id1', 'str', True), _c('hap1', 'int', note='-1 when unphased'),
        _c('id2', 'str', True), _c('hap2', 'int', note='-1 when unphased'),
        _c('chrom', 'str', True), _c('start_bp', 'int', True), _c('end_bp', 'int', True),
        _c('start_cm', 'float'), _c('end_cm', 'float'),
        _c('ibd_type', 'int', note='1 or 2; -1 (NA in files) only for a phased row (hap1, hap2 >= 0), '
                                   'where two overlapping haplotype segments mean IBD2'),
        _c('p_ibd', 'float', note='1 when missing'),
    ), note='IBD segments, long'),
    TableSpec('side_evidence', (
        _c('target', 'str', True), _c('relative', 'str', True),
        _c('p_maternal', 'float', True, note='P(relative connects through target\'s mother)'),
        _c('method', 'str'),
    )),
    TableSpec('mates', (
        _c('id1', 'str', True), _c('id2', 'str', True),
        _c('p_mate', 'float', True, note='probability that the two are mates (the listing is '
           'correct); UK Biobank 0.95'),
        _c('source', 'str', note="'listed' (default)"),
    ), key=('id1', 'id2'), unique=True,
        note='mate pairs, canonical id1 < id2; ids may be outside individuals (used by the '
             'in-law layer only)'),
    TableSpec('known_links', (
        _c('child', 'str', True), _c('parent', 'str', True),
        _c('role', 'enum', True, _ROLE), _c('p', 'float', note='weight, default 0.99'),
    ), key=('child', 'role'), unique=True),
    # outputs
    TableSpec('pairs', (
        _c('id1', 'str', True), _c('id2', 'str', True), _c('type', 'str', True),
        _c('orientation', 'str', True, note="'' or path sexes of the u side, e.g. 'm', 'mf'"),
        _c('p', 'float', True, note='reported marginal: (1 - eps) p_layer3 + eps p_pairwise, '
           'eps the pairwise weight (default 0.5)'),
        _c('p_pairwise', 'float', True, note='layer-1 value'),
        _c('p_layer3', 'float', False, note='pure layer-3 pedigree marginal (absent before '
           'layer 3)'),
    ), key=('id1', 'id2', 'type', 'orientation'), unique=True,
        note="p >= 0.01 rows plus one 'other' row per pair"),
    TableSpec('skeleton', (
        _c('family', 'int', True, note='sibship label, -1 for none'),
        _c('mother_row', 'int', True, note='row of a sampled mother, -1 for none'),
        _c('father_row', 'int', True, note='row of a sampled father, -1 for none'),
        _c('twin_of', 'int', True, note='row of the twin, -1 for none'),
        _c('p_skeleton', 'float', True),
    ), note='arrays over the sampled people, by row'),
    TableSpec('pedigrees', (
        _c('block', 'int', True), _c('pedigree', 'int', True), _c('iid', 'str', True),
        _c('father', 'str', True), _c('mother', 'str', True),
        _c('sex', 'enum', True, _SEX), _c('sampled', 'bool', True),
    ), key=('block', 'pedigree', 'iid'), unique=True,
        note="latent people are named ~<iid>.M, ~<iid>.FM, ...; '' for no parent"),
    TableSpec('pedigree_weights', (
        _c('block', 'int', True), _c('pedigree', 'int', True),
        _c('log_score', 'float', True), _c('p', 'float', True),
    ), key=('block', 'pedigree'), unique=True),
    TableSpec('blocks', (
        _c('block', 'int', True), _c('residual', 'float', True),
        _c('approximate', 'bool', True),
    ), key=('block',), unique=True, note='mass outside the kept pedigrees, per block'),
    TableSpec('components', (
        _c('block', 'int', True), _c('n_sampled', 'int', True), _c('n_latent', 'int', True),
        _c('n_pedigrees', 'int', True), _c('entropy', 'float', True), _c('flags', 'str'),
    ), key=('block',), unique=True),
    TableSpec('window_coparents', (
        _c('id1', 'str', True), _c('id2', 'str', True), _c('block', 'int', True),
        _c('p', 'float', True, note='probability that the two are the parents of one person '
           '(sampled or latent), from the window closest to the pair'),
        _c('p_latent', 'float', True, note='the part of p in which the offspring is latent'),
        _c('n_windows', 'int', True, note='windows holding both people'),
        _c('p_min', 'float', True), _c('p_max', 'float', True),
    ), key=('id1', 'id2'), unique=True,
        note='co-parent marginals of the dense driver\'s windows, for pairs of one block that no '
             'exactly searched piece holds (dense module notes)'),
    # hand-over (section 7.1)
    TableSpec('couples', (
        _c('couple_id', 'int', True), _c('oriented', 'bool', True),
        _c('phi_mm', 'float', True), _c('phi_ff', 'float', True), _c('phi_mf', 'float', True),
    ), key=('couple_id',), unique=True),
    TableSpec('proband_couple', (_c('row', 'int', True), _c('couple_id', 'int', True)),
              key=('row',), unique=True),
    TableSpec('couple_relative', (
        _c('couple_id', 'int', True), _c('genotyped_row', 'int', True),
        _c('phi_mother', 'float', True), _c('phi_father', 'float', True),
    ), key=('couple_id', 'genotyped_row'), unique=True),
    TableSpec('couple_couple', (
        _c('couple_id1', 'int', True), _c('couple_id2', 'int', True),
        _c('phi_mm', 'float', True), _c('phi_mf', 'float', True),
        _c('phi_fm', 'float', True), _c('phi_ff', 'float', True),
    ), key=('couple_id1', 'couple_id2'), unique=True),
    # mates and in-laws layer (`mates`)
    TableSpec('mate_pairs', (
        _c('id1', 'str', True), _c('id2', 'str', True), _c('source', 'str', True),
        _c('p_edge', 'float', True), _c('component1', 'int', True),
        _c('component2', 'int', True), _c('block', 'int', True),
        _c('p_coparent', 'float', True, note='posterior that the two are the parents of one '
           'person (sampled or latent) of their block; NaN when not in one block'),
        _c('status', 'str', True),
    ), key=('id1', 'id2', 'source'), unique=True),
    TableSpec('mate_offspring', (
        _c('id1', 'str', True), _c('id2', 'str', True), _c('source', 'str', True),
        _c('offspring', 'str', True),
        _c('p_both', 'float', True, note="posterior that the offspring is the pair's own"),
        _c('p_one', 'float', True, note='posterior that it is the offspring of one of them '
           'only'),
        _c('method', 'str', True),
    ), key=('id1', 'id2', 'source', 'offspring'), unique=True),
    TableSpec('inlaws', (
        _c('id1', 'str', True), _c('id2', 'str', True), _c('class', 'str', True),
        _c('path', 'str', True, note="steps from id1 to id2, '|'-joined: 'mate' or a type code"),
        _c('via', 'str', True, note="the people along the path, ','-joined"),
        _c('n_mate_edges', 'int', True), _c('max_leg_degree', 'int', True),
        _c('source', 'str', True), _c('p_edges', 'float', True), _c('p_legs', 'float', True),
        _c('p_unrelated', 'float', True), _c('p', 'float', True),
    ), key=('id1', 'id2', 'path', 'via'), unique=True,
        note='one row per path; id1 is where the path starts'),
    TableSpec('networks', (
        _c('iid', 'str', True), _c('network', 'int', True), _c('n_people', 'int', True),
        _c('n_mate_edges', 'int', True),
    ), key=('iid',), unique=True,
        note='family networks: components of the related pairs plus mate edges (reporting)'),
    TableSpec('kinship_expected', (
        _c('row1', 'int', True), _c('row2', 'int', True), _c('phi', 'float', True),
    ), key=('row1', 'row2'), unique=True),
]}

_NP = {'str': str, 'float': np.float64, 'int': np.int64, 'bool': np.bool_, 'enum': str}


def _spec(name):
    try:
        return SPECS[name]
    except KeyError:
        raise SchemaError('no table named %r; the tables are %s' % (name, ', '.join(SPECS)))


def _coerce(col, x, table):
    """One column to its kind; SchemaError on failure."""
    a = np.asarray(x)
    if a.ndim != 1:
        raise SchemaError('%s.%s: not one-dimensional' % (table, col.name))
    try:
        if col.kind in ('str', 'enum'):
            if a.dtype.kind not in 'USO':
                raise SchemaError('%s.%s: expected strings, got dtype %s' % (table, col.name, a.dtype))
            if a.dtype.kind == 'O' and not all(isinstance(v, str) for v in a.tolist()):
                raise SchemaError('%s.%s: expected strings' % (table, col.name))
            out = a.astype(str)
            if col.kind == 'enum':
                bad = ~np.isin(out, col.values)
                if bad.any():
                    raise SchemaError('%s.%s: values must be in %s; got %s'
                                      % (table, col.name, list(col.values),
                                         sorted(set(out[bad].tolist()))[:5]))
            return out
        if col.kind == 'float':
            if a.dtype.kind not in 'biuf':
                raise SchemaError('%s.%s: expected numbers, got dtype %s' % (table, col.name, a.dtype))
            return a.astype(np.float64)
        if col.kind == 'int':
            if a.dtype.kind == 'f':
                if not np.isfinite(a).all() or (a != np.round(a)).any():
                    raise SchemaError('%s.%s: expected integers' % (table, col.name))
            elif a.dtype.kind not in 'iub':
                raise SchemaError('%s.%s: expected integers, got dtype %s' % (table, col.name, a.dtype))
            return a.astype(np.int64)
        if col.kind == 'bool':
            if a.dtype.kind != 'b':
                raise SchemaError('%s.%s: expected booleans, got dtype %s' % (table, col.name, a.dtype))
            return a.astype(np.bool_)
    except (TypeError, ValueError) as e:
        raise SchemaError('%s.%s: %s' % (table, col.name, e))
    raise AssertionError(col.kind)


def _check_content(name, t, strict_ids):
    """Checks beyond kinds: canonical pairs, ranges, keys."""
    n = len(next(iter(t.values()))) if t else 0
    if name in ('individuals', 'universe'):
        check_ids(t['iid'], name + '.iid', strict_ids)
    if name == 'individuals':
        for c in ('p_male', 'pofo_prob'):
            if c in t and (np.nanmin(t[c], initial=0) < 0 or np.nanmax(t[c], initial=0) > 1):
                raise SchemaError('individuals.%s: not in [0, 1]' % c)
        if 'birth_year_sd' in t and np.nanmin(t['birth_year_sd'], initial=0) < 0:
            raise SchemaError('individuals.birth_year_sd: negative')
    if name in ('pair_summary', 'pairs', 'segments'):
        check_ids(t['id1'], name, strict_ids)
        check_ids(t['id2'], name, strict_ids)
        if (t['id1'] >= t['id2']).any():
            raise SchemaError('%s: pairs must be canonical (id1 < id2 as strings)' % name)
    if name == 'pair_summary':
        for c in ('ibd0', 'ibd1', 'ibd2'):
            if c in t and (np.nanmin(t[c], initial=0) < 0 or np.nanmax(t[c], initial=0) > 1):
                raise SchemaError('pair_summary.%s: not in [0, 1]' % c)
    if name == 'segments':
        phased = np.ones(n, dtype=bool)
        for c in ('hap1', 'hap2'):
            if c in t:
                phased &= t[c] >= 0
            else:
                phased[:] = False
        if 'ibd_type' in t:
            if not (np.isin(t['ibd_type'], (1, 2)) | (phased & (t['ibd_type'] == -1))).all():
                raise SchemaError('segments.ibd_type must be 1 or 2 (missing, NA, only for a '
                                  'phased row: hap1 and hap2 >= 0)')
        elif not phased.all():
            raise SchemaError('segments: ibd_type is required for rows that are not phased')
        if (t['end_bp'] < t['start_bp']).any():
            raise SchemaError('segments: end_bp before start_bp')
        if 'end_cm' in t and 'start_cm' in t and (t['end_cm'] < t['start_cm']).any():
            raise SchemaError('segments: end_cm before start_cm')
        for c in ('hap1', 'hap2'):
            if c in t and not np.isin(t[c], (-1, 0, 1)).all():
                raise SchemaError('segments.%s must be -1, 0 or 1' % c)
        if 'p_ibd' in t and (np.nanmin(t['p_ibd'], initial=1) < 0 or np.nanmax(t['p_ibd'], initial=0) > 1):
            raise SchemaError('segments.p_ibd: not in [0, 1]')
    if name == 'side_evidence':
        p = t['p_maternal']
        if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
            raise SchemaError('side_evidence.p_maternal: must be in [0, 1], no NaN')
    if name == 'mates':
        check_ids(t['id1'], name, strict_ids)
        check_ids(t['id2'], name, strict_ids)
        if (t['id1'] >= t['id2']).any():
            raise SchemaError('mates: pairs must be canonical (id1 < id2 as strings)')
        p = t['p_mate']
        if np.isnan(p).any() or (p <= 0).any() or (p > 1).any():
            raise SchemaError('mates.p_mate: must be in (0, 1], no NaN')
    if name == 'known_links':
        check_ids(t['child'], name, strict_ids)
        check_ids(t['parent'], name, strict_ids)
        if (t['child'] == t['parent']).any():
            raise SchemaError('known_links: a person is their own parent')
        if 'p' in t and (np.nanmin(t['p'], initial=1) <= 0 or np.nanmax(t['p'], initial=0) > 1):
            raise SchemaError('known_links.p: must be in (0, 1]')
    if name == 'pairs':
        for ty in np.unique(t['type']):
            if ty != OTHER:
                try:
                    _types.get_type(ty)
                except KeyError:
                    raise SchemaError('pairs.type: unknown type %r' % ty)
        for c in ('p', 'p_pairwise', 'p_layer3'):
            if c not in t:
                continue
            x = t[c]
            if (x < 0).any() or (x > 1 + 1e-9).any():       # NaN allowed for p_pairwise only
                raise SchemaError('pairs.%s: not in [0, 1]' % c)
        if np.isnan(t['p']).any():
            raise SchemaError('pairs.p: NaN')
    if name == 'skeleton':
        for c in ('family', 'mother_row', 'father_row', 'twin_of'):
            if (t[c] < -1).any():
                raise SchemaError('skeleton.%s: below -1' % c)
        for c in ('mother_row', 'father_row', 'twin_of'):
            if (t[c] >= n).any():
                raise SchemaError('skeleton.%s: row index out of range' % c)
        rows = np.arange(n)
        for c in ('mother_row', 'father_row', 'twin_of'):
            if (t[c] == rows).any():
                raise SchemaError('skeleton.%s: a person is their own relative' % c)
        both = (t['mother_row'] >= 0) & (t['mother_row'] == t['father_row'])
        if both.any():
            raise SchemaError('skeleton: mother_row equals father_row')
        if (t['p_skeleton'] < 0).any() or (t['p_skeleton'] > 1 + 1e-9).any():
            raise SchemaError('skeleton.p_skeleton: not in [0, 1]')
    if name == 'pedigrees':
        _check_pedigrees(t)
    if name in ('pedigree_weights',):
        if (t['p'] < 0).any() or (t['p'] > 1 + 1e-9).any():
            raise SchemaError('pedigree_weights.p: not in [0, 1]')
    if name == 'blocks':
        if (t['residual'] < 0).any() or (t['residual'] > 1 + 1e-9).any():
            raise SchemaError('blocks.residual: not in [0, 1]')
    for c in ('phi', 'phi_mm', 'phi_ff', 'phi_mf', 'phi_fm', 'phi_mother', 'phi_father'):
        if name in ('couples', 'couple_couple', 'couple_relative', 'kinship_expected') and c in t:
            if np.isnan(t[c]).any():
                raise SchemaError('%s.%s: NaN' % (name, c))


def _check_pedigrees(t):
    blk = t['block']
    ped = t['pedigree']
    iid = t['iid']
    fa = t['father']
    mo = t['mother']
    n = blk.size
    if n:
        sorted_ok = (n == 1) or bool(
            ((blk[1:] > blk[:-1]) | ((blk[1:] == blk[:-1]) & (ped[1:] >= ped[:-1]))).all()
        )
        if sorted_ok:
            sb, sp = blk, ped
            si = iid.tolist()
            sf = fa.tolist()
            sm = mo.tolist()
        else:
            order = np.lexsort((ped, blk))
            sb = blk[order]
            sp = ped[order]
            si = iid[order].tolist()
            sf = fa[order].tolist()
            sm = mo[order].tolist()
        starts = np.empty(n, dtype=np.bool_)
        starts[0] = True
        if n > 1:
            starts[1:] = (sb[1:] != sb[:-1]) | (sp[1:] != sp[:-1])
        cuts = np.flatnonzero(starts)
        sbl = sb[cuts].tolist()
        spl = sp[cuts].tolist()
        ends = cuts[1:].tolist() + [n]
        for g in range(cuts.size):
            lo, hi = int(cuts[g]), ends[g]
            ids = set(si[lo:hi])
            for who, par in (('father', sf), ('mother', sm)):
                for idx in range(lo, hi):
                    p = par[idx]
                    i = si[idx]
                    if p != '' and p not in ids:
                        raise SchemaError('pedigrees: %s %r of %r is not in pedigree %d/%d'
                                          % (who, p, i, sbl[g], spl[g]))
                    if p == i:
                        raise SchemaError('pedigrees: %r is their own %s' % (i, who))
    if n and (np.char.startswith(iid, LATENT_PREFIX) & t['sampled']).any():
        raise SchemaError("pedigrees: a sampled person's id begins with %r" % LATENT_PREFIX)


def _has_duplicate_keys(cols):
    """Exact duplicate-key check across 1-D key columns `cols` (non-empty, n_rows > 1)."""
    n_rows = len(cols[0])
    if len(cols) == 1:
        c0 = cols[0]
        if bool((c0[1:] > c0[:-1]).all()):
            return False
        order = np.argsort(c0)
        sc = c0[order]
        return bool((sc[1:] == sc[:-1]).any())
    gt = np.zeros(n_rows - 1, dtype=np.bool_)
    eq = np.ones(n_rows - 1, dtype=np.bool_)
    for c in cols:
        gt |= eq & (c[1:] > c[:-1])
        eq &= (c[1:] == c[:-1])
        if not eq.any():
            break
    if bool(gt.all()):
        return False
    # Grouped-prefix fast path (e.g. 'pairs' grouped by (id1, id2)): avoids 4-column
    # string lexsort across all rows when each (c0, c1) appears in a single contiguous run.
    if len(cols) >= 3 and n_rows >= 64:
        c0, c1 = cols[0], cols[1]
        diff_pref = (c0[1:] != c0[:-1]) | (c1[1:] != c1[:-1])
        n_runs = int(diff_pref.sum()) + 1
        if n_runs < n_rows:
            cuts = np.empty(n_runs, dtype=np.int64)
            cuts[0] = 0
            cuts[1:] = np.flatnonzero(diff_pref) + 1
            r0, r1 = c0[cuts], c1[cuts]
            if n_runs == 1 or bool(((r0[1:] > r0[:-1])
                                    | ((r0[1:] == r0[:-1]) & (r1[1:] > r1[:-1]))).all()):
                runs_distinct = True
            else:
                ro = np.lexsort((r1, r0))
                sr0, sr1 = r0[ro], r1[ro]
                runs_distinct = not bool(((sr0[1:] == sr0[:-1]) & (sr1[1:] == sr1[:-1])).any())
            if runs_distinct:
                tail = cols[2:]
                run_lens = np.diff(np.append(cuts, n_rows))
                c2 = cuts[run_lens == 2]
                if c2.size:
                    dup2 = np.ones(c2.size, dtype=np.bool_)
                    for tc in tail:
                        dup2 &= (tc[c2] == tc[c2 + 1])
                        if not dup2.any():
                            break
                    if dup2.any():
                        return True
                c3_mask = run_lens >= 3
                if c3_mask.any():
                    c3_starts = cuts[c3_mask]
                    c3_lens = run_lens[c3_mask]
                    tot3 = int(c3_lens.sum())
                    rid3 = np.repeat(np.arange(c3_starts.size, dtype=np.int64), c3_lens)
                    cum = np.empty(c3_starts.size, dtype=np.int64)
                    cum[0] = 0
                    if c3_starts.size > 1:
                        np.cumsum(c3_lens[:-1], out=cum[1:])
                    idx3 = (np.repeat(c3_starts, c3_lens)
                            + (np.arange(tot3, dtype=np.int64) - np.repeat(cum, c3_lens)))
                    tail_codes = []
                    for tc in tail:
                        sub = tc[idx3]
                        if bool((sub == sub[0]).all()):
                            continue
                        if sub.dtype.kind in ('U', 'S', 'O'):
                            _, inv = np.unique(sub, return_inverse=True)
                            tail_codes.append(inv.ravel())
                        else:
                            tail_codes.append(sub)
                    if not tail_codes:
                        return True
                    keys3 = [rid3] + tail_codes
                    o3 = np.lexsort(tuple(reversed(keys3)))
                    dup3 = np.ones(tot3 - 1, dtype=np.bool_)
                    for kc in keys3:
                        sk = kc[o3]
                        dup3 &= (sk[1:] == sk[:-1])
                        if not dup3.any():
                            break
                    if dup3.any():
                        return True
                return False
    order = np.lexsort(tuple(reversed(cols)))
    dup = np.ones(n_rows - 1, dtype=np.bool_)
    for c in cols:
        sc = c[order]
        dup &= (sc[1:] == sc[:-1])
        if not dup.any():
            break
    return bool(dup.any())


def validate_table(name, table, *, extra='keep', strict_ids=False):
    """Check `table` (a dict of 1-D arrays) against the spec `name`; return a normalized copy.

    Raises SchemaError for a missing required column, unequal lengths, a wrong kind, a value
    outside an enum or range, an id that breaks the id rules, non-canonical pairs, duplicate
    keys, or a table-specific constraint (see the spec's note).  `extra`: what to do with
    columns the spec does not list ('keep', 'drop' or 'error')."""
    spec = _spec(name)
    if extra not in ('keep', 'drop', 'error'):
        raise ValueError("extra must be 'keep', 'drop' or 'error'")
    if not hasattr(table, 'keys'):
        raise SchemaError('%s: a table is a dict of arrays' % name)
    for c in spec.columns:
        if c.required and c.name not in table:
            raise SchemaError('%s: missing required column %r' % (name, c.name))
    unknown = [k for k in table if k not in spec.names]
    if unknown and extra == 'error':
        raise SchemaError('%s: columns not in the schema: %s' % (name, unknown))
    out = {}
    for c in spec.columns:
        if c.name in table:
            out[c.name] = _coerce(c, table[c.name], name)
    if extra == 'keep':
        for k in unknown:
            out[k] = np.asarray(table[k])
    lens = {len(v) for v in out.values()}
    if len(lens) > 1:
        raise SchemaError('%s: columns have different lengths' % name)
    _check_content(name, out, strict_ids)
    if spec.unique and spec.key and all(k in out for k in spec.key) and len(next(iter(out.values()))):
        n_rows = len(out[spec.key[0]])
        if n_rows > 1:
            cols = [out[k] for k in spec.key]
            if _has_duplicate_keys(cols):
                raise SchemaError('%s: duplicate rows for key %s' % (name, spec.key))
    return out


def empty_table(name):
    """A valid table with the spec's required columns and no rows."""
    return {c.name: np.zeros(0, dtype=_NP[c.kind]) for c in _spec(name).columns if c.required}


# ---- text files --------------------------------------------------------------------------

_INT_NA = ('hap1', 'hap2', 'ibd_type')     # integer columns whose -1 is read as NA


def write_table(name, table, path):
    """Write a validated table as tab-separated text (gzipped if `path` ends in .gz): a
    header line, then one line per row; NaN as 'NA'.  Strings must not contain tabs or
    newlines."""
    t = validate_table(name, table)
    spec = _spec(name)
    cols = [c for c in spec.columns if c.name in t]
    out = {}
    for c in cols:
        arr = t[c.name]
        if c.kind in ('str', 'enum'):
            if arr.size and ((np.char.find(arr, '\t') >= 0).any()
                             or (np.char.find(arr, '\n') >= 0).any()):
                raise SchemaError('%s.%s: a tab or newline in a value' % (name, c.name))
            out[c.name] = arr
        elif c.name == 'ibd_type':
            s = arr.astype(str)
            out[c.name] = np.where(arr == -1, 'NA', s)
        else:
            out[c.name] = arr
    pd.DataFrame(out).to_csv(
        path, sep='\t', index=False, na_rep='NA', quoting=csv.QUOTE_NONE,
        compression='gzip' if str(path).endswith('.gz') else None)


_BOOL_MAP = {'True': True, 'true': True, '1': True,
             'False': False, 'false': False, '0': False}


def _parse_series(col, s, name):
    try:
        if len(s) == 0:
            return np.zeros(0, dtype=_NP[col.kind])
        if col.kind == 'float':
            return s.replace({'NA': 'nan', 'NaN': 'nan', '': 'nan'}).astype(np.float64).to_numpy()
        if col.kind == 'int':
            if col.name in _INT_NA:
                return s.replace({'NA': '-1', '': '-1'}).astype(np.int64).to_numpy()
            return s.astype(np.int64).to_numpy()
        if col.kind == 'bool':
            mapped = s.map(_BOOL_MAP)
            if mapped.isna().any():
                bad = s[mapped.isna()].iloc[0]
                raise KeyError(bad)
            return mapped.to_numpy(dtype=np.bool_)
    except (ValueError, KeyError, TypeError) as e:
        raise SchemaError('%s.%s: cannot read a value (%s)' % (name, col.name, e))
    return s.to_numpy(dtype=str)


def read_table(name, path, *, extra='keep', strict_ids=False, validate=True):
    """Read a tab-separated file written by `write_table` (or by hand: same header, 'NA' or an
    empty field for a missing number) and validate it (unless `validate=False`).  Columns not
    in the spec are read as strings."""
    spec = _spec(name)
    try:
        df = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, na_filter=False,
                         quoting=csv.QUOTE_NONE, engine='c')
    except pd.errors.EmptyDataError:
        raise SchemaError('%s: empty file %s' % (name, path))
    except pd.errors.ParserError as e:
        raise SchemaError('%s: %s' % (name, e))
    if df.isna().any().any():
        raise SchemaError('%s: a row has fewer fields than the header (%d)' % (name, len(df.columns)))
    t = {}
    spec_names = set(spec.names)
    for h in df.columns:
        s = df[h]
        t[h] = _parse_series(spec.column(h), s, name) if h in spec_names else s.to_numpy(dtype=str)
    return validate_table(name, t, extra=extra, strict_ids=strict_ids) if validate else t


# ---- evidence profile and the input bundle -----------------------------------------------

@dataclass(frozen=True)
class EvidenceProfile:
    """What a pair table's evidence is: the likelihood library and the absent-pair term are
    chosen by it (design section 6.1).

    tool            source ('king', 'hap-ibd', 'ibdkin', 'ibis', 'simulated', ...)
    mode            statistics available ('kinship', 'segments', 'exact', ...)
    min_cm, min_mb  segment-length threshold in centimorgans or megabases (None if not used)
    map             genetic map ('sex-averaged', a file, ...), or ''
    inclusion_rule  which pairs the table lists ('degree<=4', 'kinship>0.0442', ...), or ''
    library         name of the likelihood library, or '' (chosen from tool and mode)
    """
    tool: str
    mode: str
    min_cm: object = None
    min_mb: object = None
    map: str = ''
    inclusion_rule: str = ''
    library: str = ''

    def __post_init__(self):
        if not isinstance(self.tool, str) or not self.tool:
            raise SchemaError('EvidenceProfile.tool must be a non-empty string')
        if not isinstance(self.mode, str) or not self.mode:
            raise SchemaError('EvidenceProfile.mode must be a non-empty string')
        for f in ('min_cm', 'min_mb'):
            v = getattr(self, f)
            if v is not None and not (isinstance(v, (int, float)) and v >= 0):
                raise SchemaError('EvidenceProfile.%s must be None or a number >= 0' % f)
        for f in ('map', 'inclusion_rule', 'library'):
            if not isinstance(getattr(self, f), str):
                raise SchemaError('EvidenceProfile.%s must be a string' % f)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass
class PedInput:
    """The inputs of `infer` as validated tables (design section 6.1).

    individuals   table 'individuals' (required)
    pair_summary  table 'pair_summary', or None
    profiles      {profile key: EvidenceProfile}; the key '' is the profile of rows whose
                  `profile` is empty or absent
    universe      table 'universe', or None (None: the individuals)
    segments, side_evidence, known_links   tables, or None
    mates         table 'mates' (mate pairs; ids may be outside individuals), or None
    params        dict of universal defaults and user-set sample-level values (YAML on disk)
    """
    individuals: dict
    pair_summary: object = None
    profiles: dict = field(default_factory=dict)
    universe: object = None
    segments: object = None
    side_evidence: object = None
    known_links: object = None
    mates: object = None
    params: dict = field(default_factory=dict)

    _TABLES = ('individuals', 'pair_summary', 'universe', 'segments', 'side_evidence',
               'known_links', 'mates')

    def validate(self, strict_ids=False):
        """Validate every table, then the references between them; returns a normalized
        PedInput.  Every id in a table must be in `individuals` (or `universe`), every profile
        a pair_summary row names must be defined, and a pair_summary needs at least one
        profile."""
        tabs = {}
        for n in self._TABLES:
            v = getattr(self, n)
            if v is None:
                if n == 'individuals':
                    raise SchemaError('individuals is required')
                tabs[n] = None
            else:
                tabs[n] = validate_table(n, v, strict_ids=strict_ids)
        known = set(tabs['individuals']['iid'].tolist())
        if tabs['universe'] is not None:
            known |= set(tabs['universe']['iid'].tolist())
        for n, cols in (('pair_summary', ('id1', 'id2')), ('segments', ('id1', 'id2')),
                        ('side_evidence', ('target', 'relative')),
                        ('known_links', ('child', 'parent'))):
            if tabs[n] is not None:
                for c in cols:
                    miss = set(tabs[n][c].tolist()) - known
                    if miss:
                        raise SchemaError('%s.%s: %d ids are not in individuals or universe'
                                          % (n, c, len(miss)))
        profiles = {}
        for k, p in self.profiles.items():
            profiles[str(k)] = p if isinstance(p, EvidenceProfile) else EvidenceProfile.from_dict(p)
        ps = tabs['pair_summary']
        if ps is not None:
            used = set(ps['profile'].tolist()) if 'profile' in ps else {''}
            miss = used - set(profiles)
            if miss:
                raise SchemaError('pair_summary uses profiles with no definition: %s' % sorted(miss))
        if not isinstance(self.params, dict):
            raise SchemaError('params must be a dict')
        return PedInput(profiles=profiles, params=dict(self.params), **tabs)

    # -- files: a directory with <table>.tsv, profiles.json and params.yaml (or .json) --

    def write(self, directory):
        """Write the bundle into `directory` (created): one <table>.tsv per table present,
        profiles.json, and params.yaml (JSON text, which YAML reads, when PyYAML is absent)."""
        v = self.validate()
        os.makedirs(directory, exist_ok=True)
        for n in self._TABLES:
            if getattr(v, n) is not None:
                write_table(n, getattr(v, n), os.path.join(directory, n + '.tsv'))
        with open(os.path.join(directory, 'profiles.json'), 'w') as f:
            json.dump({k: p.to_dict() for k, p in v.profiles.items()}, f, indent=1)
        try:
            import yaml
            text = yaml.safe_dump(v.params, sort_keys=True)
        except ImportError:
            text = json.dumps(v.params, indent=1, sort_keys=True)
        with open(os.path.join(directory, 'params.yaml'), 'w') as f:
            f.write(text)

    @classmethod
    def read(cls, directory):
        """Read a directory written by `write`; tables are read from <table>.tsv or .tsv.gz."""
        tabs = {}
        for n in cls._TABLES:
            for ext in ('.tsv', '.tsv.gz'):
                p = os.path.join(directory, n + ext)
                if os.path.exists(p):
                    tabs[n] = read_table(n, p)
                    break
        p = os.path.join(directory, 'profiles.json')
        profiles = {}
        if os.path.exists(p):
            with open(p) as f:
                profiles = {k: EvidenceProfile.from_dict(d) for k, d in json.load(f).items()}
        params = {}
        p = os.path.join(directory, 'params.yaml')
        if os.path.exists(p):
            with open(p) as f:
                text = f.read()
            try:
                import yaml
                params = yaml.safe_load(text) or {}
            except ImportError:
                params = json.loads(text) if text.strip() else {}
        if 'individuals' not in tabs:
            raise SchemaError('no individuals table in %s' % directory)
        return cls(profiles=profiles, params=params, **tabs).validate()
