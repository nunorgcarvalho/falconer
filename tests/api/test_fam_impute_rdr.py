#!/usr/bin/env python3
"""The RDR hookup of fam_impute (task FI-13): `grm.rdr(parental_sum=(values_mt, target_of))`
with blockwise expansion of targets to offspring rows, `FamImputeResult.rdr_args()` in that
form, `fam_impute.rdr_inputs` (a fam_impute.v1 fileset aligned to a genotype fileset), and
`falconer grm --rdr --parental-sum <prefix>`; and the information rule (decision D-0065):
probands with theta_perp below `min_theta_perp` are left out.  Simulated data only.

Check: the file path equals the in-memory path equals the dense path, with full sibs sharing
a target and with uint16 fixed-point storage (every imputed proband, min_theta_perp=None); the
three paths leave out the same probands by default and report them.

    python3 tests/api/test_fam_impute_rdr.py        (or: pytest tests/api)
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer import grm  # noqa: E402
from falconer.geno import Bed  # noqa: E402


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


def fixture(n=30, m=53, seed=21):
    """n couples with two full-sib children each (rows: mothers, fathers, children of sib
    1, children of sib 2); the last 10 couples have a latent mother (their children are
    one-parent probands), and 8% of the calls are missing.  Returns X (NaN missing), the
    FamilyGraph, the child rows and a fam table whose IDs are shuffled relative to rows."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.1, 0.9, m)
    gm, gf = rng.binomial(2, p, (n, m)), rng.binomial(2, p, (n, m))
    kid = lambda: rng.binomial(1, gm / 2.0) + rng.binomial(1, gf / 2.0)  # noqa: E731
    X = np.vstack([gm, gf, kid(), kid()]).astype(np.float64)
    X[rng.random(X.shape) < 0.08] = np.nan
    N = X.shape[0]
    mo, fa = np.full(N, -1), np.full(N, -1)
    kids = np.arange(2 * n, N)
    mo[kids] = np.tile(np.arange(n), 2)
    fa[kids] = n + np.tile(np.arange(n), 2)
    lat = np.r_[np.arange(n - 10, n)]                  # drop these mothers' genotypes
    X[lat] = np.nan
    mo[np.isin(mo, lat)] = -1
    probands = np.zeros(N, dtype=bool)
    probands[kids] = True
    g = fi.FamilyGraph.from_parents(mo, fa, probands=probands)
    ids = np.array(['i%d' % k for k in range(N)])
    fam = pd.DataFrame({'FID': 'f' + ids, 'IID': ids, 'PID': '0', 'MID': '0', 'SEX': 0,
                        'PHENO': -9})
    return X, g, kids, fam


def bim_table(m, flip=()):
    b = pd.DataFrame({'CHR': ['1'] * m, 'SNP': ['rs%d' % j for j in range(m)], 'CM': 0.0,
                      'BP': np.arange(1, m + 1), 'A1': 'A', 'A2': 'G'})
    for j in flip:
        b.loc[j, ['A1', 'A2']] = ['G', 'A']
    return b


def packed_dense(S, k):
    n, A, o = S.n, np.zeros((S.n, S.n)), 0
    g = S.G[k].astype(np.float64)
    for j in range(n):
        A[j:, j] = g[o:o + n - j]
        o += n - j
    return (A + np.tril(A, -1).T) / S.wt[k]


def same(a, b, atol=2e-6, flip=()):
    assert a.names == b.names and list(a.n_snps) == list(b.n_snps)
    assert np.array_equal(a.individuals, b.individuals)
    for k in range(3):
        assert np.allclose(packed_dense(a, k), packed_dense(b, k), atol=atol)
    want = b.freq_parents.copy()
    want[list(flip)] = 1 - want[list(flip)]                 # the counted allele is the other one
    assert np.allclose(a.freq_parents, want, equal_nan=True)


def test_in_memory_target_form_equals_dense():
    X, g, kids, fam = fixture()
    for dtype in ('float32', 'uint16'):
        r = fi.impute(X, g, ['observed', 'uaf_pop'], targets=kids, dtype=dtype)
        assert r.n_targets < r.n                              # full sibs share a target
        a = r.rdr_args(min_theta_perp=None)
        values_mt, target_of = a['parental_sum']
        assert values_mt.dtype == (np.uint16 if dtype == 'uint16' else np.float32)
        assert values_mt.shape == (X.shape[1], r.n_targets) and target_of.shape == (X.shape[0],)
        dense = r.rdr_args(dense=True, min_theta_perp=None)
        assert np.array_equal(a['rows'], dense['rows'])
        assert a['rows'].size == r.n
        for kw in ({}, {'freq': np.clip(np.nanmean(X, 0) / 2, 0.05, 0.95)}):
            ref = grm.rdr(X, **dense, **kw)
            same(grm.rdr(X, **a, **kw), ref)
            same(grm.rdr(X, **a, block_snps=7, **kw), ref)          # blocks do not matter
    # a row of `rows` without a target, and shape errors
    bad = np.array(target_of)
    bad[a['rows'][0]] = -1
    assert raises(ValueError, grm.rdr, X, parental_sum=(values_mt, bad), rows=a['rows'])
    assert raises(ValueError, grm.rdr, X, parental_sum=(values_mt[:-1], target_of))
    assert raises(ValueError, grm.rdr, X, parental_sum=(values_mt, target_of[:-1]))
    assert raises(ValueError, grm.rdr, X, mother=target_of, father=target_of,
                  parental_sum=(values_mt, target_of))


def test_file_path_equals_in_memory_and_dense():
    X, g, kids, fam = fixture()
    m = X.shape[1]
    bim = bim_table(m)
    bed = Bed.from_dosage(X, bim=bim, fam=fam)
    for dtype in ('float32', 'uint16'):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = os.path.join(tmp, 'run')
            r = fi.impute(bed, g, ['observed', 'uaf_pop'], targets=kids, dtype=dtype,
                          out=prefix, ids=fam, bim=bim)
            allp = dict(min_theta_perp=None)
            ref = grm.rdr(bed, **r.rdr_args(dense=True, **allp))
            same(grm.rdr(bed, **r.rdr_args(**allp)), ref)
            inp = fi.rdr_inputs(prefix, fam, bim, **allp)
            assert inp['use'].all() and np.array_equal(inp['rows'], r.rdr_args(**allp)['rows'])
            same(grm.rdr(bed, parental_sum=inp['parental_sum'], rows=inp['rows']), ref)
            # a different genotype row order: aligned by FID/IID
            perm = np.random.default_rng(3).permutation(X.shape[0])
            bed2 = Bed.from_dosage(X[perm], bim=bim,
                                   fam=fam.iloc[perm].reset_index(drop=True))
            inp2 = fi.rdr_inputs(prefix, bed2.fam, bim, **allp)
            R2 = grm.rdr(bed2, parental_sum=inp2['parental_sum'], rows=inp2['rows'])
            order = np.argsort(perm[R2.individuals])
            assert np.array_equal(np.sort(perm[R2.individuals]), ref.individuals)
            for k in range(3):
                A, B = packed_dense(R2, k), packed_dense(ref, k)
                assert np.allclose(A[np.ix_(order, order)], B, atol=2e-6)
            # swapped alleles: the genotypes recoded 2 - x, A1/A2 swapped -> 4 - s, same GRMs
            flip = [0, 5, 17, 40]
            Y = X.copy()
            Y[:, flip] = 2 - Y[:, flip]
            bedf = Bed.from_dosage(Y, bim=bim_table(m, flip), fam=fam)
            inpf = fi.rdr_inputs(prefix, fam, bedf.bim, **allp)
            same(grm.rdr(bedf, parental_sum=inpf['parental_sum'], rows=inpf['rows']), ref,
                 atol=5e-6, flip=flip)
            # SNP subset (a mask) and SNPs the fileset lacks
            keep = np.arange(m) % 3 != 0
            inps = fi.rdr_inputs(prefix, fam, bim, snp=keep, **allp)
            assert np.array_equal(inps['use'], keep)
            sub = (np.ascontiguousarray(bed.packed[keep]), bed.n)
            refs = grm.rdr(sub, parental_sum=r.rdr_args(dense=True, **allp)['parental_sum'][:, keep],
                           rows=inps['rows'])
            same(grm.rdr(sub, parental_sum=inps['parental_sum'], rows=inps['rows']), refs)
            extra = pd.concat([bim, bim_table(3).assign(SNP=['x0', 'x1', 'x2'])],
                              ignore_index=True)
            assert not fi.rdr_inputs(prefix, fam, extra)['use'][m:].any()
            # a real allele disagreement, or an unknown proband, is refused
            wrong = bim.copy()
            wrong.loc[2, 'A2'] = 'T'
            assert raises(ValueError, fi.rdr_inputs, prefix, fam, wrong)
            assert raises(ValueError, fi.rdr_inputs, prefix, fam.iloc[:-2], bim)


def test_cli_rdr_parental_sum():
    X, g, kids, fam = fixture()
    m = X.shape[1]
    bim = bim_table(m)
    bed = Bed.from_dosage(X, bim=bim, fam=fam)
    with tempfile.TemporaryDirectory() as tmp:
        P = lambda s: os.path.join(tmp, s)  # noqa: E731
        with open(P('g.bed'), 'wb') as fh:
            fh.write(bytes([0x6c, 0x1b, 0x01]))
            fh.write(bed.packed.tobytes())
        bim.to_csv(P('g.bim'), sep='\t', header=False, index=False)
        fam.to_csv(P('g.fam'), sep=' ', header=False, index=False)
        for dtype in ('float32', 'uint16'):
            fi.impute(bed, g, ['observed', 'uaf_pop'], targets=kids, dtype=dtype,
                      out=P('v1_' + dtype), ids=fam, bim=bim)
            r = subprocess.run([sys.executable, os.path.join(ROOT, 'bin', 'falconer'), 'grm',
                                '--bfile', P('g'), '--out', P('cli_' + dtype), '--rdr',
                                '--parental-sum', P('v1_' + dtype)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert r.returncode == 0, r.stdout
            res = fi.read_v1(P('v1_' + dtype), fam=fam)
            ref = grm.rdr(bed, **res.rdr_args(dense=True))          # the default rule, as the CLI
            fid = fam['FID'].to_numpy()[ref.individuals]
            iid = fam['IID'].to_numpy()[ref.individuals]
            grm.write(ref, P('api_' + dtype), fid=fid, iid=iid)
            for suffix in ('o', 'p', 'op'):
                a = np.fromfile(P('cli_%s.%s.grm.bin' % (dtype, suffix)), dtype=np.float32)
                b = np.fromfile(P('api_%s.%s.grm.bin' % (dtype, suffix)), dtype=np.float32)
                assert a.shape == b.shape and np.allclose(a, b, atol=2e-6), (dtype, suffix)
                ids_a = open(P('cli_%s.%s.grm.id' % (dtype, suffix))).read()
                ids_b = open(P('api_%s.%s.grm.id' % (dtype, suffix))).read()
                assert ids_a == ids_b
        # --parental-sum needs --rdr; a mismatching .bim is refused
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'bin', 'falconer'), 'grm',
                            '--bfile', P('g'), '--out', P('bad'), '--parental-sum', P('v1_float32')],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert r.returncode != 0


def test_information_rule():
    """Decision D-0065: RDR leaves out probands whose imputation knows almost nothing about their
    parents beyond their own genotype (theta_perp < min_theta_perp), in the API, the fileset
    reader and the CLI, and reports how many and why."""
    # the rule itself
    tp = np.array([1.0, 0.0, 0.01, 0.5, np.nan, -1.0, 0.3, -1e-12])
    src = np.array(['observed', 'uaf_pc', 'lin_eq4[blup]', 'glaive', 'snipar', 'af_pop', '',
                    'uaf_pc'])
    f = fi.rdr_information(tp, src, 0.02)
    assert f['keep'].tolist() == [True, False, False, True, True, False, False, False]
    assert f['excluded_by_source'] == {'uaf_pc': 2, 'af_pop': 1, 'lin_eq4[blup]': 1}
    assert (f['n_imputed'], f['n_kept'], f['n_excluded'], f['n_unknown']) == (7, 3, 4, 1)
    assert 'uaf_pc 2' in f['message'] and 'no theta_perp kept' in f['message']
    f = fi.rdr_information(tp, src, None)
    assert f['keep'].tolist() == [True] * 6 + [False, True] and f['n_excluded'] == 0
    assert raises(ValueError, fi.rdr_information, tp, src, np.nan)
    assert raises(ValueError, fi.rdr_information, tp[:-1], src)
    assert fi.RDR_MIN_THETA_PERP > 0

    X, g, kids, fam = fixture()
    m = X.shape[1]
    bim = bim_table(m)
    bed = Bed.from_dosage(X, bim=bim, fam=fam)
    # the 20 trios' children are observed (theta_perp 1), the 10 one-parent families' children
    # fall to the lone-proband imputation (theta_perp 0) and are left out by default
    r = fi.impute(X, g, ['observed', 'uaf_pop'], targets=kids)
    frame = r.frame()
    lone = frame['source'].to_numpy() == 'uaf_pop'
    assert lone.sum() == 20 and np.allclose(frame['theta_perp'][lone], 0, atol=1e-9)
    lines = []
    a = r.rdr_args(log=lines.append)
    assert np.array_equal(a['rows'], r.individuals[~lone])
    assert r.diagnostics['rdr_filter']['excluded_by_source'] == {'uaf_pop': 20}
    assert len(lines) == 1 and 'uaf_pop 20' in lines[0]
    # only the rows change: the same GRMs as every proband's sums restricted to those rows
    ref = grm.rdr(X, parental_sum=r.rdr_args(dense=True, min_theta_perp=None)['parental_sum'],
                  rows=a['rows'])
    same(grm.rdr(X, **a), ref)
    same(grm.rdr(X, **r.rdr_args(dense=True)), ref)
    # a stricter threshold, and nothing left: an error that says how to keep them
    assert raises(ValueError, r.rdr_args, min_theta_perp=1.5)
    u = fi.impute(X, g, 'uaf_pop', targets=kids)
    assert raises(ValueError, u.rdr_args)
    assert u.rdr_args(min_theta_perp=None)['rows'].size == u.n
    # glaive knows the one-parent families' parents: nothing is left out
    gl = fi.impute(X, g, ['observed', 'glaive'], targets=kids)
    assert gl.rdr_filter()['n_excluded'] == 0 and gl.rdr_args()['rows'].size == gl.n

    with tempfile.TemporaryDirectory() as tmp:
        P = lambda s: os.path.join(tmp, s)  # noqa: E731
        fi.impute(bed, g, ['observed', 'uaf_pop'], targets=kids, out=P('v1'), ids=fam, bim=bim)
        inp = fi.rdr_inputs(P('v1'), fam, bim)
        assert np.array_equal(inp['rows'], a['rows'])
        assert np.array_equal(inp['excluded']['rows'], r.individuals[lone])
        assert inp['excluded']['n_excluded'] == 20 and 'keep' not in inp['excluded']
        same(grm.rdr(bed, parental_sum=inp['parental_sum'], rows=inp['rows']), ref)
        assert fi.rdr_inputs(P('v1'), fam, bim, min_theta_perp=None)['rows'].size == r.n
        # the CLI: the default rule, the list of those left out, --all-probands
        with open(P('g.bed'), 'wb') as fh:
            fh.write(bytes([0x6c, 0x1b, 0x01]))
            fh.write(bed.packed.tobytes())
        bim.to_csv(P('g.bim'), sep='\t', header=False, index=False)
        fam.to_csv(P('g.fam'), sep=' ', header=False, index=False)

        def cli(*args):
            return subprocess.run([sys.executable, os.path.join(ROOT, 'bin', 'falconer'), 'grm',
                                   '--bfile', P('g'), '--rdr', '--parental-sum', P('v1')]
                                  + list(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True)
        out = cli('--out', P('dflt'))
        assert out.returncode == 0, out.stdout
        assert 'uaf_pop 20' in out.stdout
        ex = pd.read_csv(P('dflt.rdr_excluded.tsv'), sep='\t', dtype={'FID': str, 'IID': str})
        assert ex.columns.tolist() == ['FID', 'IID', 'source', 'theta_perp']
        assert sorted(ex['IID']) == sorted(fam['IID'].to_numpy()[r.individuals[lone]])
        ids = open(P('dflt.o.grm.id')).read().split()
        assert len(ids) == 2 * (r.n - 20)
        out = cli('--out', P('all'), '--all-probands')
        assert out.returncode == 0 and not os.path.exists(P('all.rdr_excluded.tsv'))
        assert len(open(P('all.o.grm.id')).read().split()) == 2 * r.n
        out = cli('--out', P('strict'), '--min-theta-perp', '1.5')
        assert out.returncode != 0 and '--all-probands' in out.stdout
        assert cli('--out', P('bad'), '--all-probands', '--min-theta-perp', '0.1').returncode != 0
        # the help states the library's default
        from greml import makegrm
        assert ('(default %g)' % fi.RDR_MIN_THETA_PERP) in ' '.join(
            makegrm.build_parser().format_help().split())


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
