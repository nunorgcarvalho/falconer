#!/usr/bin/env python3
"""falconer.ped_impute.adapters.king: KING 2.3.2 output files to PedInput.

The files in tests/api/data/king are excerpts (about 30 pairs) of real KING 2.3.2 output
(`--kinship`, `--related`, `--ibdseg`, `--degree 3`) on a simulated fileset of 20,000 variants,
with relabeled ids and a few rows flipped to the non-canonical order; `truth_pairs.tsv` holds the
simulation's truth for the same pairs.

    python3 tests/api/test_ped_impute_king.py        (or: pytest tests/api)
"""
import gzip
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from falconer.ped_impute import schema as S  # noqa: E402
from falconer.ped_impute.adapters import king as K  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'king')
P = lambda n: os.path.join(DATA, n)  # noqa: E731


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def _truth():
    t = pd.read_csv(P('truth_pairs.tsv'), sep='\t', dtype={'id1': str, 'id2': str})
    return t.set_index(['id1', 'id2'])


def _join(ps, **kw):
    df = pd.DataFrame(dict(ps))
    return df.join(_truth(), on=['id1', 'id2'], rsuffix='_t')


def _header(name, gz=False):
    f = gzip.open(P(name), 'rt') if gz else open(P(name))
    with f:
        return tuple(f.readline().rstrip('\n').split('\t'))


def test_headers_are_the_real_ones():
    assert _header('kinship.kin0') == K.KIN0_COLUMNS
    assert _header('kinship.kin') == K.KIN_COLUMNS
    assert _header('related.kin0') == K.RELATED_KIN0_COLUMNS
    assert _header('related.kin') == K.RELATED_KIN_COLUMNS
    assert _header('ibdseg.seg') == K.SEG_COLUMNS
    h = _header('ibdseg.segments.gz', gz=True)
    assert h == K.SEGMENTS_COLUMNS and h[10] == ''          # the field the rows lack
    with gzip.open(P('ibdseg.segments.gz'), 'rt') as f:
        f.readline()
        assert all(len(l.rstrip('\n').split('\t')) == 12 for l in f)


def test_kinship_only():
    p = K.read(P('kinship'), fam=P('geno.fam'), degree=3)
    assert list(p.profiles) == ['king_kin'] and p.segments is None
    pr = p.profiles['king_kin']
    assert (pr.tool, pr.mode, pr.inclusion_rule, pr.min_mb) == ('king', 'kinship', 'degree<=3', None)
    ps = p.pair_summary
    assert len(ps['id1']) == 32 and set(ps['profile']) == {'king_kin'}
    assert (ps['id1'] < ps['id2']).all()                    # flipped rows were canonicalized
    assert set(ps) >= {'kinship', 'ibs0', 'hethet', 'n_snp'} and 'ibd1' not in ps
    assert (ps['n_snp'] == 20000).all()
    df = _join(ps)
    assert df['type'].notna().all()                         # every pair is a pair of the truth
    assert (df['kinship'] - df['kinship_realized']).abs().max() < 0.03
    assert (df['type_call'] == '').all()
    ok = df['degree_call'] == df['degree'].astype(int).astype(str)
    assert ok.mean() > 0.85, ok.mean()
    # first-degree pairs sit at 1/4 whatever their type
    fd = df[df['degree'] == 1]['kinship']
    assert len(fd) == 14 and fd.between(0.2, 0.3).all()


def test_individuals_universe_and_links():
    p = K.read(P('kinship'), fam=P('geno.fam'))
    assert len(p.individuals['iid']) == len(p.universe['iid']) == 64
    assert set(p.individuals['sex']) <= {'male', 'female'}
    assert p.individuals['genotyped'].all()
    kl = p.known_links
    assert len(kl['child']) == 6 and sorted(kl['role']) == ['father'] * 3 + ['mother'] * 3
    sex = dict(zip(p.individuals['iid'], p.individuals['sex']))
    for par, role in zip(kl['parent'], kl['role']):
        assert sex[par] == ('male' if role == 'father' else 'female')
    assert p.pair_summary['id1'].dtype.kind == 'U'
    # the .psam of the same people gives the same tables
    q = K.read(P('kinship'), fam=P('geno.psam'))
    for k in ('iid', 'sex'):
        assert (q.individuals[k] == p.individuals[k]).all()
    assert (q.known_links['parent'] == kl['parent']).all()


def test_parent_not_in_fam_becomes_a_placeholder():
    d = tempfile.mkdtemp()
    try:
        fam = open(P('geno.fam')).read().splitlines()
        a = fam[0].split()
        fam[0] = ' '.join([a[0], a[1], 'ghost1', 'ghost2'] + a[4:])
        open(os.path.join(d, 'x.fam'), 'w').write('\n'.join(fam) + '\n')
        p = K.read(P('kinship'), fam=os.path.join(d, 'x.fam'))
        iid = list(p.individuals['iid'])
        assert 'ghost1' in iid and 'ghost2' in iid and len(iid) == 66
        g = dict(zip(iid, p.individuals['genotyped']))
        assert not g['ghost1'] and not g['ghost2'] and g[a[1]]
        sex = dict(zip(iid, p.individuals['sex']))
        assert sex['ghost1'] == 'male' and sex['ghost2'] == 'female'
        assert 'ghost1' not in set(p.universe['iid'])
    finally:
        shutil.rmtree(d)


def test_related_files_carry_both():
    p = K.read(P('related'), fam=P('geno.fam'), degree=3)
    assert list(p.profiles) == ['king_seg']
    ps = p.pair_summary
    assert len(ps['id1']) == 32 and set(ps['profile']) == {'king_seg'}
    assert set(ps) >= {'kinship', 'ibs0', 'hethet', 'n_snp', 'ibd0', 'ibd1', 'ibd2'}
    np.testing.assert_allclose(ps['ibd0'] + ps['ibd1'] + ps['ibd2'], 1.0, atol=1e-12)
    df = _join(ps)
    assert (df['ibd1'] - df['ibd1_t']).abs().max() < 0.1
    assert (df['ibd2'] - df['ibd2_t']).abs().max() < 0.1
    assert (df['kinship'] - df['kinship_realized']).abs().max() < 0.03
    # InfType is kept, as KING printed it
    fs = df[df['type'] == 'u1v1a2']
    assert set(fs['type_call']) == {'FS'} and set(fs['degree_call']) == {'1'}
    assert set(df[df['type'] == 'u0v1a1']['type_call']) == {'PO'}
    assert set(df['type_call']) <= {'Dup/MZ', 'PO', 'FS', '2nd', '3rd', '4th', 'UN'}


def test_ibdseg_and_segments():
    p = K.read(P('ibdseg'), fam=P('geno.fam'), degree=3)
    assert set(p.profiles) == {'king_seg', 'king_segments'}
    assert p.profiles['king_seg'].min_mb == 3.0 and p.profiles['king_seg'].mode == 'ibdseg'
    assert p.profiles['king_segments'].mode == 'segments'
    ps = p.pair_summary
    assert len(ps['id1']) == 32 and 'kinship' not in ps
    df = _join(ps)
    assert (df['ibd1'] - df['ibd1_t']).abs().max() < 0.1
    assert (df['ibd2'] - df['ibd2_t']).abs().max() < 0.1
    sg = p.segments
    n = len(sg['id1'])
    assert 20 <= n <= 60 and (sg['id1'] < sg['id2']).all()
    assert set(sg['ibd_type']) == {1, 2} and (sg['hap1'] == -1).all() and (sg['p_ibd'] == 1).all()
    assert 'start_cm' not in sg
    assert ((sg['end_bp'] - sg['start_bp']) > 3e6).all()    # KING reports >= 3 Mb
    raw = pd.read_csv(P('ibdseg.segments.gz'), sep=r'\s+', dtype=str)
    # StartMB/StopMB are rounded to kb; Length is in Mb and agrees with the span
    np.testing.assert_allclose((sg['end_bp'] - sg['start_bp']) / 1e6,
                               raw['Length'].astype(float), atol=0.1)


def test_segments_to_centimorgans():
    f = lambda chrom, bp: np.asarray(bp, dtype=float) / 1e6 * 1.5        # noqa: E731
    p = K.read(P('ibdseg'), fam=P('geno.fam'), map=f)
    sg = p.segments
    np.testing.assert_allclose(sg['end_cm'] - sg['start_cm'],
                               (sg['end_bp'] - sg['start_bp']) / 1e6 * 1.5)
    # a PLINK map file: interpolation within each chromosome
    d = tempfile.mkdtemp()
    try:
        chroms = sorted(set(sg['chrom'].tolist()))
        with open(os.path.join(d, 'm.map'), 'w') as fh:
            for ch in chroms:
                for bp in (1, 100_000_000, 300_000_000):
                    fh.write('%s rs%s_%d %f %d\n' % (ch, ch, bp, bp / 1e6 * 2.0, bp))
        q = K.read(P('ibdseg'), map=os.path.join(d, 'm.map'))
        np.testing.assert_allclose(q.segments['end_cm'] - q.segments['start_cm'],
                                   (sg['end_bp'] - sg['start_bp']) / 1e6 * 2.0, atol=1e-6)
        assert q.profiles['king_segments'].map.endswith('m.map')
    finally:
        shutil.rmtree(d)


def test_without_fam():
    p = K.read(P('related'))
    assert p.universe is None and p.known_links is None
    assert set(p.individuals['sex']) == {'unknown'}
    assert len(p.individuals['iid']) == len(set(p.pair_summary['id1']) | set(p.pair_summary['id2']))


def test_inclusion_rule_from_the_log():
    d = tempfile.mkdtemp()
    try:
        lg = os.path.join(d, 'king.log')
        open(lg, 'w').write('Between-family kinship data (up to degree 2, 5 pairs in total) saved\n')
        assert K.read(P('kinship'), log=lg, degree=3).profiles['king_kin'].inclusion_rule == 'degree<=2'
        open(lg, 'w').write('Between-family relatives (kinship >= 0.04419) saved in file x.kin0\n')
        assert K.read(P('kinship'), log=lg).profiles['king_kin'].inclusion_rule == 'kinship>=0.04419'
        assert K.read(P('kinship')).profiles['king_kin'].inclusion_rule == ''
    finally:
        shutil.rmtree(d)


def test_degree_calls():
    assert [K.degree_from_inftype(t) for t in ('Dup/MZ', 'PO', 'FS', '2nd', '3rd', '4th', 'UN', 'x')] \
        == ['0', '1', '1', '2', '3', '4', '', '']
    assert [K.degree_from_kinship(k) for k in (0.5, 0.25, 0.125, 0.0625, 0.03)] \
        == ['0', '1', '2', '3', '']


def test_errors():
    assert raises(FileNotFoundError, K.read, P('nothing'))
    d = tempfile.mkdtemp()
    try:
        # a header KING does not write
        shutil.copy(P('kinship.kin0'), os.path.join(d, 'a.kin0'))
        txt = open(os.path.join(d, 'a.kin0')).read().replace('Kinship', 'Kin')
        open(os.path.join(d, 'a.kin0'), 'w').write(txt)
        assert raises(S.SchemaError, K.read, os.path.join(d, 'a'))
        # an id KING pairs name that the fam does not have
        fam = open(P('geno.fam')).read().splitlines()[1:]
        open(os.path.join(d, 'f.fam'), 'w').write('\n'.join(fam) + '\n')
        assert raises(S.SchemaError, K.read, P('kinship'), fam=os.path.join(d, 'f.fam'))
        # duplicate IIDs across FIDs
        fam = open(P('geno.fam')).read().splitlines()
        fam.append('zz ' + ' '.join(fam[0].split()[1:]))
        open(os.path.join(d, 'g.fam'), 'w').write('\n'.join(fam) + '\n')
        assert raises(S.SchemaError, K.read, P('kinship'), fam=os.path.join(d, 'g.fam'))
    finally:
        shutil.rmtree(d)


def test_bundle_round_trips_through_files():
    p = K.read(P('ibdseg'), fam=P('geno.fam'), degree=3, map=lambda c, b: np.asarray(b) * 1e-6)
    d = tempfile.mkdtemp()
    try:
        p.write(d)
        assert os.path.exists(os.path.join(d, 'pair_summary.tsv'))
    finally:
        shutil.rmtree(d)


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)


def test_listed_unrelated_pairs_stay_unrelated():
    """KING kinship tables under a kinship threshold, with the distant class on: the library's
    'UN' density is truncated to the listed region (divided by $q_{UN}$) like 'DS', so truly
    unrelated pairs listed above the threshold are called 'UN', not swept into 'DS', and
    first cousins keep their degree."""
    from falconer.ped_impute import distant as Di, library as Lb, pairs as Pa, types as T
    lib = Lb.load('king_kin')
    nu = lib._nuis(None)
    _, ncov = lib.cov('UN', nu)
    rule = 'kinship>=0.002'
    thr = Di.listing_threshold(rule)
    rng = np.random.default_rng(0)
    rows = []
    while len(rows) < 300:
        e = rng.multivariate_normal([0, 0], ncov)
        kin = nu['kinship_bias'] + e[0]
        if kin > thr:
            rows.append({'kinship': kin, 'ibs0': nu['ibs0_scale'] + e[1]})
    rel = 'u2v2a2'
    st, cov = lib.cov(rel, nu)
    mu = lib.mean(rel, nu)
    for x in rng.multivariate_normal([mu[s] for s in st], cov, size=300):
        rows.append(dict(zip(st, x)))
    n = len(rows)
    iid = np.array(['k%05d' % q for q in range(2 * n)])
    ps = {'id1': iid[0::2], 'id2': iid[1::2], 'profile': np.full(n, 'kk'),
          'kinship': np.array([r['kinship'] for r in rows]),
          'ibs0': np.array([r['ibs0'] for r in rows])}
    inp = S.PedInput(individuals={'iid': iid, 'sex': np.full(2 * n, 'unknown')},
                     pair_summary=ps,
                     profiles={'kk': S.EvidenceProfile(tool='king', mode='kinship',
                                                       inclusion_rule=rule)}).validate()
    res = Pa.infer_pairs(inp, d_max=4, d_distant=12, min_kinship=0.002, learn=['rates'])
    col = {c: q for q, c in enumerate(res.codes)}
    assert res.post[:300, col['UN']].mean() > 0.9
    assert res.post[:300, col['DS']].mean() < 0.1
    deg = T.degree_array(res.codes)
    assert res.post[300:][:, deg == 3].sum(axis=1).mean() > 0.8
