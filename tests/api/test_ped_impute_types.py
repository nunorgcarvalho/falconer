#!/usr/bin/env python3
"""falconer.ped_impute: the type algebra (degree, kinship and reversal of every type) and the
tables of its schema (validation, round trip through text files, the result records).

    python3 tests/api/test_ped_impute_types.py        (or: pytest tests/api)
"""
import itertools
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.ped_impute import types as T, schema as S  # noqa: E402
from falconer.ped_impute.result import PedImputeResult, FamilyStructure  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


# ---- type algebra --------------------------------------------------------------------------

# code: (label, degree, kinship), written out from the design table, not from the formula
EXPECTED = {
    'u0v0a1': ('TW', 0, 1 / 2),
    'u1v0a1': ('PAR', 1, 1 / 4), 'u0v1a1': ('CHI', 1, 1 / 4), 'u1v1a2': ('FS', 1, 1 / 4),
    'u1v1a1': ('HS', 2, 1 / 8), 'u2v0a1': ('GP', 2, 1 / 8), 'u0v2a1': ('GC', 2, 1 / 8),
    'u2v1a2': ('AV', 2, 1 / 8), 'u1v2a2': ('NN', 2, 1 / 8), 'u2v2a4': ('DFC', 2, 1 / 8),
    'u2v2a2': ('1C', 3, 1 / 16), 'u2v1a1': ('HAV', 3, 1 / 16), 'u1v2a1': ('HNN', 3, 1 / 16),
    'u3v1a2': ('GAV', 3, 1 / 16), 'u1v3a2': ('GNN', 3, 1 / 16),
    'u3v0a1': ('GGP', 3, 1 / 16), 'u0v3a1': ('GGC', 3, 1 / 16),
}
REVERSE = {
    'u0v0a1': 'u0v0a1', 'u1v0a1': 'u0v1a1', 'u0v1a1': 'u1v0a1', 'u1v1a2': 'u1v1a2',
    'u1v1a1': 'u1v1a1', 'u2v0a1': 'u0v2a1', 'u0v2a1': 'u2v0a1', 'u2v1a2': 'u1v2a2',
    'u1v2a2': 'u2v1a2', 'u2v2a4': 'u2v2a4', 'u2v2a2': 'u2v2a2', 'u2v1a1': 'u1v2a1',
    'u1v2a1': 'u2v1a1', 'u3v1a2': 'u1v3a2', 'u1v3a2': 'u3v1a2', 'u3v0a1': 'u0v3a1',
    'u0v3a1': 'u3v0a1',
}


def test_explicit_types():
    assert set(T.EXPLICIT_CODES) == set(EXPECTED) and len(T.EXPLICIT_CODES) == len(EXPECTED)
    for code, (lab, deg, phi) in EXPECTED.items():
        assert T.label(code) == lab, code
        assert T.degree(code) == deg, code
        assert math.isclose(T.kinship(code), phi), code
        assert T.get_type(lab).code == code
        assert T.reverse(code) == REVERSE[code], code
        assert T.reverse(lab) == REVERSE[code]
        # reversing twice is the identity, and reversal keeps degree and kinship
        assert T.reverse(T.reverse(code)) == code
        assert T.degree(T.reverse(code)) == deg
        assert math.isclose(T.kinship(T.reverse(code)), phi)
        assert T.is_symmetric(code) == (REVERSE[code] == code)
        # degree and kinship agree: phi = 2**-(degree + 1)
        assert math.isclose(phi, 2.0 ** -(deg + 1))
        # the path formula
        u, v, a = T.parse_code(code)
        assert math.isclose(phi, a * 0.5 ** (u + v + 1))
        assert T.type_code(u, v, a) == code


def test_symmetric_types_are_the_expected_ones():
    sym = {c for c in EXPECTED if T.is_symmetric(c)}
    assert {EXPECTED[c][0] for c in sym} == {'TW', 'FS', 'HS', 'DFC', '1C'}


def test_degree_classes_and_other():
    for d in range(1, 9):
        c = T.degree_class(d)
        assert T.is_degree_class(c) and c == 'deg%d' % d
        assert T.degree(c) == d and math.isclose(T.kinship(c), 2.0 ** -(d + 1))
        assert T.reverse(c) == c and T.is_symmetric(c) and T.label(c) == c
    assert T.degree('UN') is None and T.kinship('UN') == 0.0 and T.reverse('UN') == 'UN'
    assert T.degree('CX') is None and math.isnan(T.kinship('CX')) and T.reverse('CX') == 'CX'
    assert raises(ValueError, T.degree_class, 0)
    for bad in ('deg0', 'u1v1', 'nonsense', 'u1v1a2x', ''):
        assert raises(KeyError, T.get_type, bad), bad
    assert raises(ValueError, T.parse_code, 'FS')


def test_degree_of_kinship_roundtrip():
    for d in range(0, 12):
        assert T.degree_of_kinship(T.kinship_of_degree(d)) == d
    assert T.degree_of_kinship(0.0) is None and T.degree_of_kinship(math.nan) is None


def test_type_space():
    sp4 = T.type_space(4)
    assert sp4 == list(T.EXPLICIT_CODES) + ['deg4', 'UN', 'CX']
    sp6 = T.type_space(6, include_other=False)
    assert sp6[-3:] == ['deg4', 'deg5', 'deg6'] and 'UN' not in sp6
    assert len(set(sp6)) == len(sp6)
    assert raises(ValueError, T.type_space, 2)
    # every code of the space resolves, and the space is closed under reversal
    for c in T.type_space(6):
        assert T.reverse(c) in T.type_space(6)
    # no two types of one degree class share a code or a label
    labels = [T.label(c) for c in sp4]
    assert len(set(labels)) == len(labels)


def test_arrays():
    codes = ['u1v1a2', 'u2v1a2', 'deg4', 'UN', 'CX']
    k = T.kinship_array(codes)
    assert k.dtype == np.float64 and k[0] == 0.25 and k[3] == 0.0 and np.isnan(k[4])
    assert T.degree_array(codes).tolist() == [1, 2, 4, T.NO_DEGREE, T.NO_DEGREE]
    assert T.reverse_array(codes).tolist() == ['u1v1a2', 'u1v2a2', 'deg4', 'UN', 'CX']


# ---- schema --------------------------------------------------------------------------------

def individuals(n=6):
    return {'iid': np.array(['p%d' % i for i in range(n)]),
            'sex': np.array(['female', 'male', 'unknown'] * (n // 3)),
            'birth_year': np.array([1950.0, 1952.0, math.nan] * (n // 3)),
            'genotyped': np.ones(n, dtype=bool)}


def pair_summary():
    return {'id1': np.array(['p0', 'p0', 'p1']), 'id2': np.array(['p1', 'p2', 'p2']),
            'profile': np.array(['king', 'king', 'king']),
            'kinship': np.array([0.25, 0.12, math.nan]), 'n_snp': np.array([1000, 1000, 900]),
            'ibd1': np.array([1.0, 0.5, math.nan])}


def tables_equal(a, b):
    assert list(a) == list(b), (list(a), list(b))
    for k in a:
        assert a[k].dtype == b[k].dtype, (k, a[k].dtype, b[k].dtype)
        if a[k].dtype.kind == 'f':
            assert np.array_equal(a[k], b[k], equal_nan=True), k
        else:
            assert np.array_equal(a[k], b[k]), k


def roundtrip(name, t, tmp, ext='.tsv'):
    path = os.path.join(tmp, name + ext)
    v = S.validate_table(name, t)
    S.write_table(name, v, path)
    tables_equal(v, S.read_table(name, path))


def test_input_tables_roundtrip():
    segs = {'id1': np.array(['p0', 'p0']), 'hap1': np.array([0, -1]),
            'id2': np.array(['p1', 'p1']), 'hap2': np.array([1, -1]),
            'chrom': np.array(['1', 'X']), 'start_bp': np.array([100, 5]),
            'end_bp': np.array([5000, 9000]), 'start_cm': np.array([0.1, math.nan]),
            'end_cm': np.array([7.25, math.nan]), 'ibd_type': np.array([1, 2]),
            'p_ibd': np.array([1.0, 0.5])}
    side = {'target': np.array(['p0']), 'relative': np.array(['p1']),
            'p_maternal': np.array([0.8]), 'method': np.array(['pofo'])}
    links = {'child': np.array(['p0', 'p0']), 'parent': np.array(['p1', 'p2']),
             'role': np.array(['mother', 'father']), 'p': np.array([0.99, 0.99])}
    with tempfile.TemporaryDirectory() as tmp:
        roundtrip('individuals', individuals(), tmp)
        roundtrip('individuals', individuals(), tmp, '.tsv.gz')
        roundtrip('pair_summary', pair_summary(), tmp)
        roundtrip('segments', segs, tmp)
        roundtrip('side_evidence', side, tmp)
        roundtrip('known_links', links, tmp)
        roundtrip('universe', {'iid': np.array(['NA', 'p1'])}, tmp)     # an id 'NA' stays an id


def test_empty_tables_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        for name in ('individuals', 'pair_summary', 'segments', 'known_links', 'pairs', 'skeleton',
                     'pedigrees', 'couples', 'kinship_expected'):
            roundtrip(name, S.empty_table(name), tmp)


def output_tables():
    pairs = {'id1': np.array(['p0', 'p0', 'p0']), 'id2': np.array(['p1', 'p1', 'p1']),
             'type': np.array(['u1v1a2', 'u1v1a1', 'other']),
             'orientation': np.array(['', '', '']),
             'p': np.array([0.7, 0.25, 0.05]), 'p_pairwise': np.array([0.6, 0.3, math.nan])}
    skel = {'family': np.array([0, 0, -1]), 'mother_row': np.array([-1, -1, -1]),
            'father_row': np.array([2, 2, -1]), 'twin_of': np.array([-1, -1, -1]),
            'p_skeleton': np.array([1.0, 1.0, 1.0])}
    ped = {'block': np.zeros(4, dtype=np.int64), 'pedigree': np.zeros(4, dtype=np.int64),
           'iid': np.array(['p0', 'p1', 'p2', '~p0.M']),
           'father': np.array(['p2', 'p2', '', '']), 'mother': np.array(['~p0.M', '~p0.M', '', '']),
           'sex': np.array(['female', 'male', 'male', 'female']),
           'sampled': np.array([True, True, True, False])}
    w = {'block': np.array([0]), 'pedigree': np.array([0]), 'log_score': np.array([-3.5]),
         'p': np.array([0.99])}
    blocks = {'block': np.array([0]), 'residual': np.array([0.01]),
              'approximate': np.array([False])}
    comp = {'block': np.array([0]), 'n_sampled': np.array([3]), 'n_latent': np.array([1]),
            'n_pedigrees': np.array([1]), 'entropy': np.array([0.1]), 'flags': np.array([''])}
    return pairs, skel, ped, w, blocks, comp


def test_output_tables_roundtrip():
    names = ('pairs', 'skeleton', 'pedigrees', 'pedigree_weights', 'blocks', 'components')
    with tempfile.TemporaryDirectory() as tmp:
        for n, t in zip(names, output_tables()):
            roundtrip(n, t, tmp)
        moments = {
            'couples': {'couple_id': np.array([0]), 'oriented': np.array([False]),
                        'phi_mm': np.array([.5]), 'phi_ff': np.array([.5]), 'phi_mf': np.array([0.])},
            'proband_couple': {'row': np.array([0, 1]), 'couple_id': np.array([0, 0])},
            'couple_relative': {'couple_id': np.array([0]), 'genotyped_row': np.array([2]),
                                'phi_mother': np.array([0.]), 'phi_father': np.array([.5])},
            'couple_couple': {'couple_id1': np.array([0]), 'couple_id2': np.array([0]),
                              'phi_mm': np.array([.5]), 'phi_mf': np.array([0.]),
                              'phi_fm': np.array([0.]), 'phi_ff': np.array([.5])},
            'kinship_expected': {'row1': np.array([0]), 'row2': np.array([1]), 'phi': np.array([.25])}}
        for n, t in moments.items():
            roundtrip(n, t, tmp)


def test_validation_errors():
    ind = individuals()
    bad = dict(ind, sex=np.array(['F'] * 6))
    assert raises(S.SchemaError, S.validate_table, 'individuals', bad)
    assert raises(S.SchemaError, S.validate_table, 'individuals', {'iid': ind['iid']})  # no sex
    assert raises(S.SchemaError, S.validate_table, 'individuals',
                  dict(ind, iid=np.array(['a', 'a', 'b', 'c', 'd', 'e'])))             # duplicate
    assert raises(S.SchemaError, S.validate_table, 'individuals',
                  dict(ind, iid=np.array(['-a', 'b', 'c', 'd', 'e', 'f'])))
    assert raises(S.SchemaError, S.validate_table, 'individuals',
                  dict(ind, iid=np.array(['~a', 'b', 'c', 'd', 'e', 'f'])))
    assert raises(S.SchemaError, S.validate_table, 'individuals',
                  dict(ind, iid=np.array(['a_b', 'b', 'c', 'd', 'e', 'f'])), strict_ids=True)
    S.validate_table('individuals', dict(ind, iid=np.array(['a_b', 'b', 'c', 'd', 'e', 'f'])))
    assert raises(S.SchemaError, S.validate_table, 'individuals', dict(ind, birth_year=ind['birth_year'][:3]))
    assert raises(S.SchemaError, S.validate_table, 'individuals', dict(ind, extra_col=np.arange(6)),
                  extra='error')
    assert 'extra_col' in S.validate_table('individuals', dict(ind, extra_col=np.arange(6)))
    assert 'extra_col' not in S.validate_table('individuals', dict(ind, extra_col=np.arange(6)),
                                               extra='drop')
    ps = pair_summary()
    assert raises(S.SchemaError, S.validate_table, 'pair_summary',
                  dict(ps, id1=np.array(['p1', 'p0', 'p1'])))                          # not canonical
    assert raises(S.SchemaError, S.validate_table, 'pair_summary', dict(ps, ibd1=np.array([2., 0, 0])))
    assert raises(S.SchemaError, S.validate_table, 'pair_summary', dict(ps, n_snp=np.array([1.5, 2, 3])))
    assert raises(S.SchemaError, S.validate_table, 'nosuchtable', {})
    pairs, skel, ped, w, blocks, comp = output_tables()
    assert raises(S.SchemaError, S.validate_table, 'pairs', dict(pairs, type=np.array(['FS', 'x', 'other'])))
    S.validate_table('pairs', dict(pairs, type=np.array(['u1v1a2', 'deg4', 'UN'])))
    assert raises(S.SchemaError, S.validate_table, 'skeleton', dict(skel, mother_row=np.array([0, -1, -1])))
    assert raises(S.SchemaError, S.validate_table, 'skeleton', dict(skel, father_row=np.array([5, 5, -1])))
    assert raises(S.SchemaError, S.validate_table, 'pedigrees',
                  dict(ped, father=np.array(['zz', 'p2', '', ''])))                    # parent absent
    assert raises(S.SchemaError, S.validate_table, 'pedigrees',
                  dict(ped, sampled=np.array([True, True, True, True])))               # sampled latent


def test_sex_converters():
    assert S.sex_names_to_int8(['female', 'male', 'unknown']).tolist() == [0, 1, -1]
    assert S.sex_names_to_int8(['female']).dtype == np.int8
    assert S.sex_int8_to_names(np.array([0, 1, -1], dtype=np.int8)).tolist() == ['female', 'male', 'unknown']
    assert S.sex_from_plink([1, 2, 0, 7]).tolist() == [1, 0, -1, -1]
    assert S.sex_from_plink([1, 2, 0]).dtype == np.int8
    assert S.sex_from_ukb([1, 0, math.nan]).tolist() == [1, 0, -1]
    assert S.sex_to_plink(np.array([1, 0, -1], dtype=np.int8)).tolist() == [1, 2, 0]
    assert raises(S.SchemaError, S.sex_names_to_int8, ['M'])
    assert raises(S.SchemaError, S.sex_int8_to_names, np.array([2]))
    # names round trip through int8
    names = np.array(['male', 'unknown', 'female', 'male'])
    assert S.sex_int8_to_names(S.sex_names_to_int8(names)).tolist() == names.tolist()


def test_ped_input_roundtrip():
    prof = {'king': S.EvidenceProfile('king', 'kinship', inclusion_rule='degree<=4')}
    inp = S.PedInput(individuals=individuals(), pair_summary=pair_summary(), profiles=prof,
                     params={'k': 4, 'min_age_gap': 13.0, 'prior': {'a': [1, 2]}})
    v = inp.validate()
    with tempfile.TemporaryDirectory() as tmp:
        v.write(tmp)
        r = S.PedInput.read(tmp)
    tables_equal(v.individuals, r.individuals)
    tables_equal(v.pair_summary, r.pair_summary)
    assert r.profiles == v.profiles and r.params == v.params
    assert r.segments is None and r.universe is None
    # references
    assert raises(S.SchemaError, S.PedInput(individuals=individuals(), pair_summary=pair_summary()).validate)
    ps = pair_summary()
    ps['id2'] = np.array(['p1', 'p9', 'p9'])
    assert raises(S.SchemaError, S.PedInput(individuals=individuals(), pair_summary=ps, profiles=prof).validate)
    assert raises(S.SchemaError, S.EvidenceProfile, '', 'kinship')
    assert raises(S.SchemaError, S.EvidenceProfile, 'king', 'kinship', min_cm=-1)


def result_obj():
    pairs, skel, ped, w, blocks, comp = output_tables()
    return PedImputeResult(pairs=pairs, skeleton=skel, pedigrees=ped, pedigree_weights=w,
                           blocks=blocks, components=comp, iids=np.array(['p0', 'p1', 'p2']),
                           sex=np.array([0, 1, 1], dtype=np.int8), params={'k': 4})


def test_result_skeleton():
    r = result_obj().validate()
    assert r.pair_probs('p0', 'p1') == {'u1v1a2': 0.7, 'u1v1a1': 0.25, 'other': 0.05}
    # asked from the other side, directional types are reversed
    r.pairs['type'][0] = 'u1v0a1'
    r.pairs['type'][1] = 'u2v1a2'
    pr = r.pair_probs('p1', 'p0')
    assert set(pr) == {'u0v1a1', 'u1v2a2', 'other'}
    assert r.pair_probs('p0', 'p2') == {}
    d = r.to_dict()
    assert d['params.k'] == 4 and 'pairs' not in d
    assert raises(ValueError, r.for_fam_impute)         # no moment tables (outputs.assemble)
    assert r.map_pedigree() is not None                 # the record carries pedigree sets
    bad = result_obj()
    bad.pairs['p'][0] = 0.1
    assert raises(S.SchemaError, bad.validate)
    bad = result_obj()
    bad.sex = np.array([0, 1, 1])        # int64, not int8
    assert raises(S.SchemaError, bad.validate)
    bad = result_obj()
    bad.pedigree_weights['pedigree'][0] = 3
    assert raises(S.SchemaError, bad.validate)


def test_family_structure():
    fs = FamilyStructure(sex=np.array([0, 1, 1], dtype=np.int8), family=np.array([0, 0, -1]),
                         mother_row=np.array([-1, -1, -1]), father_row=np.array([2, 2, -1]),
                         couples={'couple_id': np.array([0]), 'oriented': np.array([False]),
                                  'phi_mm': np.array([.5]), 'phi_ff': np.array([.5]),
                                  'phi_mf': np.array([0.])},
                         proband_couple={'row': np.array([0, 1]), 'couple_id': np.array([0, 0])})
    assert fs.validate().n == 3
    fs.proband_couple['couple_id'][0] = 7
    assert raises(S.SchemaError, fs.validate)
    assert raises(S.SchemaError, FamilyStructure(sex=np.array([0, 1]), family=np.array([0, 0]),
                                                 mother_row=np.array([-1, -1]),
                                                 father_row=np.array([-1, -1])).validate)


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
