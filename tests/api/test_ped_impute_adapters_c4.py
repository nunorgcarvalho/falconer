#!/usr/bin/env python3
"""falconer.ped_impute.adapters: hap-IBD, IBDkin, IBIS, parent-of-origin and probabilistic channels.

tests/api/data/c4 holds a 36-person excerpt of a simulated cohort (popstatgensim export, 3
chromosomes, 40,000 variants, ids numeric):
 - hapibd.ibd.gz, hapibd.hbd.gz, ibdkin.kinship.gz are REAL hap-IBD 1.0 and IBDkin 2.8 output
   run on the cohort's phased VCF (hbd: a few lines only);
 - exact.chr{1,2,3}.ibd.gz, exact.segments.tsv, exact.states.tsv are popstatgensim's exact-IBD
   writers (`hapibd.ibd`, `ibd.segments` at haplotype and state level) for the same people;
 - geno.fam, map.plink (thinned), truth_pairs.tsv, samples.tsv.
IBIS is NOT installed: its fixture files are written here in the format its README and source
document, so that part of the test checks our reading of that documented format only.

    python3 tests/api/test_ped_impute_adapters_c4.py        (or: pytest tests/api)
"""
import gzip
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from falconer.ped_impute import schema as S  # noqa: E402
from falconer.ped_impute.adapters import hapibd  # noqa: E402
from falconer.ped_impute.adapters._archive import ibdkin, ibis, pofo, probabilistic  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'c4')
P = lambda n: os.path.join(DATA, n)  # noqa: E731


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def _truth():
    return pd.read_csv(P('truth_pairs.tsv'), sep='\t', dtype={'ID1': str, 'ID2': str})


def _df(t, cols):
    return pd.DataFrame({c: t[c] for c in cols})


# ---- hap-IBD ----------------------------------------------------------------------------

def test_hapibd_real_output():
    p = hapibd.read(P('hapibd.ibd.gz'), fam=P('geno.fam'), map=P('map.plink'), min_cm=3.0)
    seg = p.segments
    n = len(seg['id1'])
    assert n == 1114 and list(p.profiles) == ['hapibd_segments']
    pr = p.profiles['hapibd_segments']
    assert (pr.tool, pr.mode, pr.min_cm) == ('hap-ibd', 'segments', 3.0)
    assert (seg['id1'] < seg['id2']).all()
    assert set(np.unique(seg['hap1'])) == {0, 1} and set(np.unique(seg['hap2'])) == {0, 1}
    assert (seg['ibd_type'] == 1).all() and (seg['p_ibd'] == 1).all()
    assert (seg['length_cm'] >= 3.0).all()
    # the map gives endpoints whose difference is hap-IBD's printed length (3 decimals)
    assert np.abs((seg['end_cm'] - seg['start_cm']) - seg['length_cm']).max() < 0.05
    assert p.pair_summary is None and p.universe is not None and len(p.individuals['iid']) == 36


def test_hapibd_matches_the_exact_segments_of_the_simulator():
    """Round trip against the psgs writers: the exact `hapibd.ibd` read by the adapter equals the
    `ibd.segments` table of the same segments (ids, haplotypes, positions), and real hap-IBD calls
    recover them."""
    ex = hapibd.read_ibd([P('exact.chr%d.ibd.gz' % c) for c in (1, 2, 3)], map=P('map.plink'))
    tab = pd.read_csv(P('exact.segments.tsv'), sep='\t', dtype={'id1': str, 'id2': str, 'chrom': str})
    a = _df(ex, ['id1', 'hap1', 'id2', 'hap2', 'chrom', 'start_bp', 'end_bp'])
    b = pd.DataFrame({'id1': tab.id1, 'hap1': tab.hap1 - 1, 'id2': tab.id2, 'hap2': tab.hap2 - 1,
                      'chrom': tab.chrom, 'start_bp': tab.start_bp, 'end_bp': tab.end_bp})
    k = list(a.columns)
    a = a.sort_values(k).reset_index(drop=True)
    b = b.sort_values(k).reset_index(drop=True)
    assert len(a) == len(b) == len(tab) and (a.values == b.values).all()
    order = np.lexsort((ex['start_bp'], ex['chrom'], ex['id2'], ex['id1']))
    cm = np.asarray(ex['start_cm'])[order]
    tcm = tab.sort_values(['id1', 'id2', 'chrom', 'start_bp']).start_cm.to_numpy()
    assert np.abs(cm - tcm).max() < 0.02      # a segment from the chromosome start is at cM 0 there
    # real hap-IBD against the exact segments: nearly every call overlaps a true segment
    real = hapibd.read_ibd(P('hapibd.ibd.gz'))
    key = ['id1', 'hap1', 'id2', 'hap2', 'chrom']
    fr = _df(real, key + ['start_bp', 'end_bp'])
    m = fr.merge(a, on=key, suffixes=('_c', '_t'))
    over = (np.minimum(m.end_bp_c, m.end_bp_t) > np.maximum(m.start_bp_c, m.start_bp_t))
    called = m[over][key + ['start_bp_c']].drop_duplicates().shape[0]
    assert called >= 0.99 * len(fr)
    truth = m[over][key + ['start_bp_t']].drop_duplicates().shape[0]
    assert truth >= 0.99 * len(a)


def test_hapibd_hbd_glob_and_ids():
    f = hapibd.read_hbd(P('hapibd.hbd.gz'))
    assert len(f[0]) >= 1 and (f[1] > 0).all()
    p = hapibd.read(P('exact.chr*.ibd.gz'))              # glob; no fam: individuals from the ids
    assert (p.individuals['sex'] == 'unknown').all() and p.universe is None
    assert raises(ValueError, hapibd.read, P('hapibd.ibd.gz'), hbd=P('hapibd.hbd.gz'))
    assert raises(FileNotFoundError, hapibd.read, P('nothing*.ibd.gz'))


def test_hapibd_fid_sep():
    ids = hapibd.C.strip_fid(['F1_A', 'B', 'F2_C_D'], '_')
    assert ids.tolist() == ['A', 'B', 'C_D']
    assert hapibd.C.strip_fid(['F1_A'], None).tolist() == ['F1_A']


def test_hapibd_rejects_bad_files():
    import tempfile
    d = tempfile.mkdtemp()
    bad = os.path.join(d, 'x.ibd')
    open(bad, 'w').write('a\t1\tb\t3\t1\t5\t9\t3.0\n')           # haplotype index 3
    assert raises(S.SchemaError, hapibd.read_ibd, bad)
    open(bad, 'w').write('a\t1\tb\t1\t1\t5\t9\n')                 # seven fields
    assert raises(S.SchemaError, hapibd.read_ibd, bad)


# ---- IBDkin -----------------------------------------------------------------------------

def test_ibdkin_real_output():
    p = ibdkin.read(P('ibdkin.kinship.gz'), fam=P('geno.fam'), cutcm=4)
    ps = p.pair_summary
    assert len(ps['id1']) == 191 and set(ps['profile']) == {'ibdkin'}
    pr = p.profiles['ibdkin']
    assert (pr.tool, pr.mode, pr.min_cm) == ('ibdkin', 'ibd-fractions', 4.0)
    assert (ps['id1'] < ps['id2']).all()
    # the format's identities: ibd0 + ibd1 + ibd2 = 1 and kinship = ibd1/4 + ibd2/2
    assert np.abs(ps['ibd0'] + ps['ibd1'] + ps['ibd2'] - 1).max() < 2e-6
    assert np.abs(ps['kinship'] - (ps['ibd1'] / 4 + ps['ibd2'] / 2)).max() < 2e-6
    assert set(ps['degree_call']) <= {'0', '1', '2', '3', '>3'}
    # agrees with the simulation: parent-offspring has ibd2 = 0, kinship near 1/4
    df = pd.DataFrame({'id1': ps['id1'], 'id2': ps['id2'], 'kinship': ps['kinship'], 'k2': ps['ibd2']}).merge(
        _truth(), left_on=['id1', 'id2'], right_on=['ID1', 'ID2'])
    po = df[df.label == 'PO']
    assert len(po) >= 5 and (po.k2 < 0.02).all() and abs(po.kinship.median() - 0.25) < 0.03
    fs = df[df.label == 'FS']
    assert len(fs) == 0 or fs.k2.median() > 0.1


def test_ibdkin_rejects_other_files():
    assert raises(S.SchemaError, ibdkin.read, P('geno.fam'))


# ---- IBIS (documented format; no real IBIS output) -----------------------------------------

def _write_ibis(d, states, famid='F'):
    """Write IBIS .seg (headerless) and .coef from the exact IBD1/IBD2 runs, in the format of
    IBIS's README and source: ids FID:IID, tab separated, %f floats."""
    seg = os.path.join(d, 'ibis.seg')
    with open(seg, 'w') as f:
        for r in states.itertuples():
            cm = r.end_cm - r.start_cm
            f.write('%s:%s\t%s:%s\t%s\t%d\t%d\tIBD%d\t%f\t%f\t%f\t%d\t%d\t%f\n' % (
                famid, r.id1, famid, r.id2, r.chrom, r.start_bp, r.end_bp, r.ibd_type, r.start_cm,
                r.end_cm, cm, 300, 0, 0.0))
    g = states.assign(cm=states.end_cm - states.start_cm)
    coef = os.path.join(d, 'ibis.coef')
    tot = 782.0
    with open(coef, 'w') as f:
        for (a, b), x in g.groupby(['id1', 'id2']):
            l1 = x[x.ibd_type == 1].cm.sum()
            l2 = x[x.ibd_type == 2].cm.sum()
            phi = (0.25 * l1 + 0.5 * l2) / tot + 0.00138
            f.write('%s:%s\t%s:%s\t%.6f\t%.6f\t%d\t%d\n' % (famid, a, famid, b, phi, l2 / tot,
                                                            len(x), 2))
    return seg, coef


def test_ibis_round_trip_documented_format():
    import tempfile
    d = tempfile.mkdtemp()
    st = pd.read_csv(P('exact.states.tsv'), sep='\t', dtype={'id1': str, 'id2': str, 'chrom': str})
    seg, coef = _write_ibis(d, st)
    p = ibis.read(seg, coef, fam=P('geno.fam'), supplement=0.00138)
    s = p.segments
    assert len(s['id1']) == len(st) and (s['hap1'] == -1).all() and (s['hap2'] == -1).all()
    a = pd.DataFrame({'id1': s['id1'], 'id2': s['id2'], 'chrom': s['chrom'], 'bp': s['start_bp'],
                      't': s['ibd_type'], 'cm': s['start_cm']}).sort_values(['id1', 'id2', 'chrom', 'bp'])
    b = st.rename(columns={'start_bp': 'bp', 'ibd_type': 't', 'start_cm': 'cm'})[
        ['id1', 'id2', 'chrom', 'bp', 't', 'cm']].sort_values(['id1', 'id2', 'chrom', 'bp'])
    assert (a[['id1', 'id2', 'chrom', 'bp', 't']].values == b[['id1', 'id2', 'chrom', 'bp', 't']].values).all()
    assert np.abs(a.cm.to_numpy() - b.cm.to_numpy()).max() < 1e-5
    ps = p.pair_summary
    assert set(ps['profile']) == {'ibis_coef'} and (ps['id1'] < ps['id2']).all()
    assert set(p.profiles) == {'ibis_segments', 'ibis_coef'}
    # coef kinship, with the supplement removed, is the segment-length kinship
    g = st.assign(cm=st.end_cm - st.start_cm)
    k = g.groupby(['id1', 'id2']).apply(
        lambda x: (0.25 * x[x.ibd_type == 1].cm.sum() + 0.5 * x[x.ibd_type == 2].cm.sum()) / 782.0,
        include_groups=False)
    got = pd.Series(ps['kinship'], index=pd.MultiIndex.from_arrays([ps['id1'], ps['id2']]))
    assert np.abs(got.reindex(k.index).to_numpy() - k.to_numpy()).max() < 2e-6
    # headers, -noFamID and gzip variants
    with open(seg) as f, open(os.path.join(d, 'h.seg'), 'w') as g2:
        g2.write('\t'.join(ibis.SEG_COLUMNS) + '\n' + f.read())
    q = ibis.read(os.path.join(d, 'h.seg'), fam=P('geno.fam'))
    assert len(q.segments['id1']) == len(st)
    with open(coef) as f, open(os.path.join(d, 'h.coef'), 'w') as g2:
        g2.write('Individual1\tIndividual2\tKinship_Coefficient\tIBD2_Fraction\tSegment_Count\tDegree\n'
                 + f.read())
    assert len(ibis.read(None, os.path.join(d, 'h.coef'), fam=P('geno.fam')).pair_summary['id1']) == len(ps['id1'])
    plain = open(seg).read().replace('F:', '')
    with gzip.open(os.path.join(d, 'n.seg.gz'), 'wt') as f:
        f.write(plain)
    r = ibis.read(os.path.join(d, 'n.seg.gz'), fam=P('geno.fam'), fid_sep=None)
    assert (r.segments['id1'] == s['id1']).all()
    assert raises(ValueError, ibis.read)
    open(os.path.join(d, 'bad.seg'), 'w').write('a\tb\t1\t5\t9\tIBD3\t0\t1\t1\t1\t0\t0\n')
    assert raises(S.SchemaError, ibis.read_seg, os.path.join(d, 'bad.seg'))


# ---- parent-of-origin as side evidence --------------------------------------------------------

def test_side_from_haplotypes_recovers_the_parent_side():
    """In popstatgensim haplotype 1 (column value 0) is maternal.  With q = 1 for everyone, a
    child's side evidence about its parent is 1 for a mother and 0 for a father."""
    ex = hapibd.read_ibd([P('exact.chr%d.ibd.gz' % c) for c in (1, 2, 3)])
    ids = set(ex['id1'].tolist()) | set(ex['id2'].tolist())
    side = pofo.side_from_haplotypes(ex, {i: 1.0 for i in ids})
    assert (side['method'] == 'pofo_hap').all()
    sex = pd.read_csv(P('samples.tsv'), sep='\t', dtype=str).set_index('IID').sex
    tp = _truth()
    tp = tp[tp.label == 'PO']
    got = pd.Series(side['p_maternal'], index=pd.MultiIndex.from_arrays([side['target'], side['relative']]))
    checked = 0
    for r in tp.itertuples():
        par, child = (r.ID1, r.ID2) if r.type == 'u0v1a1' else (r.ID2, r.ID1)
        if (child, par) not in got.index:
            continue
        want = 1.0 if sex[par] == '0' else 0.0
        assert abs(got[(child, par)] - want) < 1e-9
        checked += 1
    assert checked >= 5
    # the weak side: q = 1/2 gives no information
    half = pofo.side_from_haplotypes(ex, {i: 0.5 for i in ids})
    assert np.allclose(half['p_maternal'], 0.5)


def test_side_table_and_person_probs():
    import tempfile
    t = pofo.side_from_table(['a', 'b'], ['c', 'c'], [0.9, 0.2])
    assert t['method'].tolist() == ['pofo', 'pofo']
    assert raises(S.SchemaError, pofo.side_from_table, ['a'], ['c'], [1.2])
    assert raises(S.SchemaError, pofo.side_from_table, ['a'], ['a'], [0.5])
    d = tempfile.mkdtemp()
    open(os.path.join(d, 's.tsv'), 'w').write('target\trelative\tp_mat\nx\ty\t0.3\n')
    r = pofo.read_side(os.path.join(d, 's.tsv'))
    assert r['p_maternal'].tolist() == [0.3]
    assert np.isnan(pofo.person_probs(['a'], [0.4], ['a', 'z'])[1])
    assert raises(S.SchemaError, pofo.person_probs, ['a'], [1.4])
    p = hapibd.read(P('hapibd.ibd.gz'), fam=P('geno.fam'))
    iid = p.individuals['iid'][:2].tolist()
    p2 = pofo.attach(p, side=pofo.side_from_table(iid[:1], iid[1:], [0.7]), pofo_prob={iid[0]: 0.8})
    assert p2.side_evidence['p_maternal'].tolist() == [0.7]
    assert p2.individuals['pofo_prob'][0] == 0.8 and np.isnan(p2.individuals['pofo_prob'][1])


# ---- probabilistic channels ------------------------------------------------------------------

def test_probabilistic_channels():
    p = hapibd.read(P('hapibd.ibd.gz'))                  # no fam: every sex unknown
    assert probabilistic.channels(p) == {}
    iid = p.individuals['iid'].tolist()
    pm = {iid[0]: 0.99, iid[1]: 0.01, iid[2]: 0.6}
    q = probabilistic.with_p_male(p, pm)
    assert q.individuals['sex'][:3].tolist()[:2] == ['male', 'female'] and q.individuals['sex'][2] == 'unknown'
    assert probabilistic.channels(q) == {'sex': 3}
    n = len(q.segments['id1'])
    pi = np.ones(n)
    pi[:10] = 0.3
    r = probabilistic.with_p_ibd(q, pi)
    assert probabilistic.channels(r) == {'sex': 3, 'segments': 10}
    h = probabilistic.hard_calls(r, min_p_ibd=0.5)
    assert len(h.segments['id1']) == n - 10 and (h.segments['p_ibd'] == 1).all()
    assert raises(S.SchemaError, probabilistic.with_p_ibd, q, np.full(n, 1.5))
    assert raises(S.SchemaError, probabilistic.with_p_ibd, q, np.ones(3))
    assert raises(S.SchemaError, probabilistic.with_p_male, p, {iid[0]: 1.3})
    # a known sex is never overwritten
    k = hapibd.read(P('hapibd.ibd.gz'), fam=P('geno.fam'))
    s0 = k.individuals['sex'][0]
    assert s0 != 'unknown'
    k2 = probabilistic.with_p_male(k, {k.individuals['iid'][0]: 0.99 if s0 == 'female' else 0.01})
    assert k2.individuals['sex'][0] == s0
    # links: p is the weight of a documented link
    assert raises(S.SchemaError, probabilistic.with_link_weights, p, 0.9)        # none in p
    from dataclasses import replace
    lk = {'child': np.array(['a']), 'parent': np.array(['b']), 'role': np.array(['mother'])}
    q2 = replace(p, known_links=lk, individuals={'iid': np.array(['a', 'b']), 'sex': np.array(['unknown'] * 2)},
                 segments=None, universe=None)
    w = probabilistic.with_link_weights(q2, 0.8)
    assert w.known_links['p'].tolist() == [0.8] and probabilistic.channels(w) == {'links': 1}


def test_segments_schema_reads_psgs_haplotype_level_export():
    """psgs `ibd.segments` at `level="haplotype"` writes `ibd_type` as NA (two overlapping
    haplotype segments mean IBD2) and haplotypes 1/2; with the haplotypes shifted to the schema's
    0/1 the file reads, round-trips, and keeps the missing type as -1.  Unphased rows still need
    a type."""
    import tempfile
    tab = pd.read_csv(P('exact.segments.tsv'), sep='\t', dtype=str, keep_default_na=False)
    tab['hap1'] = (tab.hap1.astype(int) - 1).astype(str)
    tab['hap2'] = (tab.hap2.astype(int) - 1).astype(str)
    d = tempfile.mkdtemp()
    f = os.path.join(d, 'hap.tsv')
    tab.to_csv(f, sep='\t', index=False)
    t = S.read_table('segments', f)
    assert len(t['id1']) == len(tab) and (t['ibd_type'] == -1).all() and (t['hap1'] >= 0).all()
    g = os.path.join(d, 'again.tsv')
    S.write_table('segments', t, g)
    assert open(g).read().split('\n')[1].split('\t')[9] == 'NA'
    t2 = S.read_table('segments', g)
    assert all((t[k] == t2[k]).all() for k in t)
    # the same file without a type column is fine when every row is phased, not otherwise
    S.validate_table('segments', {k: v for k, v in t.items() if k != 'ibd_type'})
    bad = dict(t, hap1=np.full(len(t['hap1']), -1))
    assert raises(S.SchemaError, S.validate_table, 'segments', bad)
    assert raises(S.SchemaError, S.validate_table, 'segments',
                  {k: v for k, v in bad.items() if k != 'ibd_type'})
    # the unphased state-level export reads too (haplotypes NA -> -1, types 1 or 2)
    st = S.read_table('segments', P('exact.states.tsv'))
    assert (st['hap1'] == -1).all() and np.isin(st['ibd_type'], (1, 2)).all()


if __name__ == '__main__':
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            try:
                f()
                print('ok  ', name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print('FAIL', name, repr(e))
    sys.exit(1 if fails else 0)
