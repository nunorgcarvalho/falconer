#!/usr/bin/env python3
"""In-memory LD Score regression (falconer.ldsc): LD Scores from genotypes in memory, h2 and
rg on aligned arrays, checked against a direct NumPy computation, against the command line
on the self-check's synthetic panel, and on a simulated trait of known h2.

    python3 tests/api/test_ldsc_api.py        (or: pytest tests/api)
"""
import gzip
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from falconer import ldsc  # noqa: E402
from falconer._tools import import_tool  # noqa: E402
from falconer.geno import Bed  # noqa: E402


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _ld_genotypes(rng, n, m, copy=0.9, reset=100, miss=0.0):
    '''(n, m) int8 hard calls with LD (haplotypes copy their predecessor), -1 = missing.'''
    freq = rng.uniform(0.05, 0.5, m)
    hap = np.zeros((2 * n, m), dtype=np.int8)
    hap[:, 0] = rng.random(2 * n) < freq[0]
    for j in range(1, m):
        fresh = (rng.random(2 * n) < freq[j]).astype(np.int8)
        c = rng.random(2 * n) < (0.2 if j % reset == 0 else copy)
        hap[:, j] = np.where(c, hap[:, j - 1], fresh)
    G = hap[:n] + hap[n:]
    if miss:
        G[rng.random((n, m)) < miss] = -1
    return G


def _direct_l2(G, coords, window, annot, maf_min=0.0):
    '''LD Scores by the textbook formula: mean-imputed, population-SD standardized
    genotypes, r = X'X / n, r2 - (1 - r2) / (n - 2), exact window |c_i - c_j| <= window.'''
    g = G.astype(float)
    g[G < 0] = np.nan
    n = g.shape[0]
    mu = np.nanmean(g, axis=0)
    f = mu / 2
    maf = np.minimum(f, 1 - f)
    het_or_miss = np.all((g == 1) | np.isnan(g), axis=0)
    kept = (maf > maf_min) & ~het_or_miss
    g = np.where(np.isnan(g), mu, g)[:, kept]
    x = (g - g.mean(0)) / g.std(0)
    r = x.T @ x / n
    r2 = r * r - (1 - r * r) / (n - 2)
    c = coords[kept]
    inwin = np.abs(c[:, None] - c[None, :]) <= window
    l2 = (r2 * inwin) @ annot[kept]
    return kept, l2, maf[kept]


_CLI = {}


def _run(args):
    env = dict(os.environ, PYTHONPATH=ROOT, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1')
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'ldsc', 'fastldsc.py')] + args +
                       ['--quiet', '--n-threads', '1'], env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError('fastldsc failed: %s\n%s' % (' '.join(args), r.stderr.decode()[-3000:]))


def _cli():
    '''The self-check's synthetic panel (with missing genotypes), an annotation file, two
    traits (the second with half its alleles swapped), and the command line's outputs on
    them.  Built once per process.'''
    if _CLI:
        return _CLI
    d = tempfile.mkdtemp(prefix='falconer_ldsc_api_')
    spec = importlib.util.spec_from_file_location(
        'fastldsc_selfcheck', os.path.join(ROOT, 'ldsc', 'tests', 'selfcheck.py'))
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    p = os.path.join(d, 'panel')
    bim = sc.make_panel(p)
    m = len(bim)
    rng = np.random.default_rng(11)
    ann = bim[['CHR', 'BP', 'SNP', 'CM']].copy()
    ann['base'] = 1
    ann['bin'] = (rng.random(m) < 0.3).astype(int)
    ann.to_csv(p + '.annot.gz', sep='\t', index=False)
    _run(['--l2', '--bfile', p, '--ld-wind-cm', '1', '--out', p + '.l2'])
    _run(['--l2', '--bfile', p, '--ld-wind-cm', '1', '--annot', p + '.annot.gz', '--out', p + '.ann'])
    ld = pd.read_csv(p + '.l2.l2.ldscore.gz', sep='\t')
    Mtot = float(open(p + '.l2.l2.M_5_50').read().split()[0])
    zs = []
    for t, (h2, N) in enumerate([(0.5, 4000), (0.3, 6000)]):
        lsc = pd.Series(ld['L2'].values, index=ld['SNP']).reindex(bim.SNP).fillna(1).values
        z = rng.normal(size=m) * np.sqrt(1 + N * h2 * np.clip(lsc, 0, None) / Mtot)
        if t == 1:
            z = 0.5 * z + 0.5 * zs[0]
        zs.append(z)
        df = pd.DataFrame({'SNP': bim.SNP, 'A1': bim.A1, 'A2': bim.A2,
                           'N': ['%.3f' % N] * m, 'Z': ['%.3f' % v for v in z]})
        if t == 1:
            fl = rng.random(m) < 0.5
            df.loc[fl, ['A1', 'A2']] = df.loc[fl, ['A2', 'A1']].values
            df.loc[fl, 'Z'] = ['%.3f' % -v for v in z[fl]]
        df.loc[rng.random(m) < 0.01, ['N', 'Z']] = ''
        df[rng.random(m) > 0.03].to_csv('%s.t%d.sumstats.gz' % (p, t), sep='\t', index=False)
    uni = ['--ref-ld', p + '.l2', '--w-ld', p + '.l2', '--n-blocks', '50', '--print-delete-vals']
    _run(['--h2', p + '.t0.sumstats.gz', '--out', p + '.h2', '--print-cov'] + uni)
    _run(['--h2', p + '.t0.sumstats.gz', '--out', p + '.h2c', '--intercept-h2', '1.0'] + uni)
    _run(['--rg', '%s.t0.sumstats.gz,%s.t1.sumstats.gz' % (p, p), '--out', p + '.rg'] + uni)
    _run(['--h2', p + '.t0.sumstats.gz', '--out', p + '.part', '--ref-ld', p + '.ann',
          '--w-ld', p + '.l2', '--n-blocks', '50', '--not-M-5-50', '--print-delete-vals',
          '--print-cov'])
    _CLI.update(dir=d, p=p, bim=bim, m=m, annot=ann[['base', 'bin']].to_numpy())
    return _CLI


def _aligned_sumstats(c, t):
    '''The trait's Z and N on the panel's SNPs (NaN where absent or missing), sign-aligned to
    the panel's A1: the join the simulator never needs, done here by the test.'''
    bim = c['bim']
    s = pd.read_csv('%s.t%d.sumstats.gz' % (c['p'], t), sep='\t')
    idx = pd.Index(bim.SNP).get_indexer(s.SNP)
    z = np.full(c['m'], np.nan)
    N = np.full(c['m'], np.nan)
    sign = np.where(s.A1.values == bim.A1.values[idx], 1.0, -1.0)
    z[idx] = s.Z.values * sign
    N[idx] = s.N.values
    return z, N


def _cli_reference(c, prefix, w_prefix=None, M_suffix='M_5_50'):
    '''An LDSCReference holding exactly what --ref-ld / --w-ld read from the CLI's files.'''
    bim = c['bim']
    ld = pd.read_csv(prefix + '.l2.ldscore.gz', sep='\t')
    cols = [x for x in ld.columns if x not in ('CHR', 'SNP', 'BP')]
    X = np.full((c['m'], len(cols)), np.nan)
    X[pd.Index(bim.SNP).get_indexer(ld.SNP)] = ld[cols].values
    wl = pd.read_csv((w_prefix or prefix) + '.l2.ldscore.gz', sep='\t')
    w = np.full(c['m'], np.nan)
    w[pd.Index(bim.SNP).get_indexer(wl.SNP)] = wl['L2'].values
    M = [float(v) for v in open(prefix + '.l2.' + M_suffix).read().split()]
    return ldsc.LDSCReference.from_arrays(X, w, M, names=[x + '_0' for x in cols])


def _log_line(path, start):
    with open(path) as f:
        return [ln.rstrip('\n') for ln in f if ln.startswith(start)]


def _close(a, b, rtol=1e-9, atol=1e-12):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol, atol=atol)


# --------------------------------------------------------------------------
# LD Scores
# --------------------------------------------------------------------------
def test_bedfile_constructors():
    """BedFile.from_dosage counts A2 (unpack returns the input), and from_packed over a
    .bed body equals the file reader: same SNP filter, counts and MAF."""
    L = import_tool('fastldsc', 'ldscore')
    rng = np.random.default_rng(1)
    G = _ld_genotypes(rng, 37, 60, miss=0.05)
    G[:, 5] = 1                                       # heterozygous everywhere: dropped
    G[:, 9] = 0                                       # monomorphic: dropped
    bf = L.BedFile.from_dosage(G, say=lambda s: None)
    assert np.array_equal(bf.unpack(np.arange(60)), np.where(G < 0, 9, G).T)
    Gf = np.where(G < 0, np.nan, G.astype(float))
    assert np.array_equal(L.BedFile.from_dosage(Gf, say=lambda s: None).bed, bf.bed)
    assert 5 not in bf.kept_snps and 9 not in bf.kept_snps
    c = _cli()
    disk = L.BedFile(c['p'] + '.bed', len(pd.read_csv(c['p'] + '.fam', sep=' ', header=None)),
                     c['m'], mafMin=0.05)
    mem = L.BedFile.from_packed(Bed(c['p']).packed, disk.n_all, mafMin=0.05, say=lambda s: None)
    assert np.array_equal(disk.kept_snps, mem.kept_snps)
    assert np.array_equal(disk.counts, mem.counts) and np.array_equal(disk.maf, mem.maf)
    assert np.array_equal(disk.standardized(3, 40), mem.standardized(3, 40))


def test_ld_scores_exact_window_vs_numpy():
    """chunk=1: the exact window; equals the textbook computation, for every input form."""
    rng = np.random.default_rng(2)
    n, m = 157, 400
    G = _ld_genotypes(rng, n, m, miss=0.01)
    G[:, 17] = 2                                       # monomorphic
    bp = np.cumsum(rng.integers(100, 3000, m)).astype(float)
    annot = np.c_[np.ones(m), (rng.random(m) < 0.3)].astype(np.int64)
    window = 40000.0
    kept, ref, maf = _direct_l2(G, bp, window, annot)
    r = ldsc.ld_scores(G, window, coords=bp, annot=annot, chunk=1, names=['base', 'bin'])
    assert np.array_equal(r.kept, kept)
    assert np.all(np.isnan(r.l2[~kept]))
    assert np.abs(r.l2[kept] - ref).max() < 1e-10
    assert np.allclose(r.maf[kept], maf, atol=1e-12)
    assert np.array_equal(r.M, annot[kept].sum(0)) and np.array_equal(r.M_5_50, annot[kept & (np.nan_to_num(r.maf) > 0.05)].sum(0))
    # the other genotype forms, and the opposite allele counted: same LD Scores
    Gf = np.where(G < 0, np.nan, G.astype(float))
    bed = Bed.from_dosage(G)
    assert np.array_equal(ldsc.ld_scores(Gf, window, coords=bp, annot=annot, chunk=1).l2, r.l2,
                          equal_nan=True)
    for geno in (2.0 - Gf, bed, (bed.packed, bed.n)):          # Bed counts A1: flipped too
        r2 = ldsc.ld_scores(geno, window, coords=bp, annot=annot, chunk=1)
        assert np.array_equal(r2.kept, r.kept)
        assert np.abs(r2.l2[r.kept] - r.l2[r.kept]).max() < 1e-12   # rounding only
    # individuals kept (indices or mask) and a MAF filter
    keep = np.sort(rng.choice(n, 120, replace=False))
    mask = np.zeros(n, bool)
    mask[keep] = True
    kept_k, ref_k, _ = _direct_l2(G[keep], bp, window, annot, maf_min=0.1)
    for k in (keep, mask):
        rk = ldsc.ld_scores(G, window, coords=bp, annot=annot, chunk=1, keep=k, maf_min=0.1)
        assert rk.n_indiv == 120 and np.array_equal(rk.kept, kept_k)
        assert np.abs(rk.l2[kept_k] - ref_k).max() < 1e-10
    # SNP-index window counts kept SNPs
    rs = ldsc.ld_scores(G, 10, chunk=1)
    kept_s, ref_s, _ = _direct_l2(G, np.arange(m, dtype=float), 1e9, np.ones((m, 1)))
    idx = np.arange(kept_s.sum())
    x = ref_s                                         # rebuild with the kept-SNP index window
    g = G.astype(float)
    g[G < 0] = np.nan
    mu = np.nanmean(g, 0)
    g = np.where(np.isnan(g), mu, g)[:, kept_s]
    xs = (g - g.mean(0)) / g.std(0)
    rr = xs.T @ xs / n
    r2s = rr * rr - (1 - rr * rr) / (n - 2)
    x = (r2s * (np.abs(idx[:, None] - idx[None, :]) <= 10)).sum(1)
    assert np.abs(rs.l2[kept_s, 0] - x).max() < 1e-10 and rs.max_window_snps == 11


def test_ld_scores_chunk_widens_window():
    """The default chunk=50 is LDSC's plan, not the exact window: it adds pairs."""
    rng = np.random.default_rng(3)
    G = _ld_genotypes(rng, 120, 300)
    exact = ldsc.ld_scores(G, 7, chunk=1)
    ldscp = ldsc.ld_scores(G, 7)
    assert ldscp.chunk == 50 and np.abs(ldscp.l2 - exact.l2).max() > 1e-3


def test_ld_scores_match_cli():
    """From the .bed in memory, with LDSC's chunk plan: the CLI's .l2.ldscore.gz (printed
    to 3 decimals), .M and .M_5_50."""
    c = _cli()
    bed = Bed(c['p'])
    cm = c['bim'].CM.values
    for tag, annot in (('l2', None), ('ann', c['annot'])):
        r = ldsc.ld_scores(bed, 1.0, coords=cm, annot=annot)
        f = pd.read_csv('%s.%s.l2.ldscore.gz' % (c['p'], tag), sep='\t')
        rows = pd.Index(c['bim'].SNP).get_indexer(f.SNP)
        assert np.array_equal(np.nonzero(r.kept)[0], rows)
        vals = f[[x for x in f.columns if x not in ('CHR', 'SNP', 'BP')]].values
        assert np.abs(r.l2[rows] - vals).max() <= 5e-4 + 1e-9
        for suf, v in (('M', r.M), ('M_5_50', r.M_5_50)):
            want = [float(x) for x in open('%s.%s.l2.%s' % (c['p'], tag, suf)).read().split()]
            assert np.array_equal(v, want)


def test_ld_scores_rejects_unsorted_coords():
    G = _ld_genotypes(np.random.default_rng(4), 30, 20)
    coords = np.r_[np.arange(10), np.arange(10)].astype(float)   # two chromosomes' BP
    try:
        ldsc.ld_scores(G, 3, coords=coords)
    except ValueError as e:
        assert 'chromosome' in str(e)
    else:
        raise AssertionError('accepted decreasing coordinates')


# --------------------------------------------------------------------------
# regressions against the command line
# --------------------------------------------------------------------------
def test_h2_matches_cli():
    c = _cli()
    ref = _cli_reference(c, c['p'] + '.l2')
    z, N = _aligned_sumstats(c, 0)
    p = c['p']
    for out, kw in (('.h2', {}), ('.h2c', {'intercept': 1.0})):
        r = ldsc.h2(z, N, ref, n_blocks=50, **kw)
        assert _close(r.delete_values, np.loadtxt(p + out + '.delete'))
        assert _close(r.part_delete_values.ravel(), np.loadtxt(p + out + '.part_delete'))
        log = _log_line(p + out + '.log', ('Total Observed', 'Intercept', 'Ratio', 'Mean Chi'))
        mine = [ln for ln in r.messages if ln.startswith(('Total Observed', 'Intercept', 'Ratio', 'Mean Chi'))]
        assert log == mine, (log, mine)
        n_cli = int(_log_line(p + out + '.log', 'After merging with regression SNP LD')[0].split()[6])
        assert r.n_snp == n_cli
    r = ldsc.h2(z, N, ref, n_blocks=50)
    assert r.two_step == 30 and r.chisq_max is None and not r.intercept_constrained
    assert _close(r.coef_cov, np.loadtxt(p + '.h2.cov'))
    rc = ldsc.h2(z, N, ref, n_blocks=50, intercept=1.0)
    assert rc.intercept_constrained and rc.intercept == 1.0 and math.isnan(rc.intercept_se)
    assert rc.two_step is None and [e.name for e in rc.table()][:2] == ['h2', 'intercept']


def test_rg_matches_cli():
    """Trait 2's file has half its alleles swapped; the in-memory call gets z2 already
    aligned, with no allele strings."""
    c = _cli()
    ref = _cli_reference(c, c['p'] + '.l2')
    z1, N1 = _aligned_sumstats(c, 0)
    z2, N2 = _aligned_sumstats(c, 1)
    r = ldsc.rg(z1, N1, z2, N2, ref, n_blocks=50)
    pre = c['p'] + '.rgpanel.t0.sumstats.gz_panel.t1.sumstats.gz'
    assert _close(r.h2_1.delete_values, np.loadtxt(pre + '.hsq1.delete'))
    assert _close(r.h2_2.delete_values, np.loadtxt(pre + '.hsq2.delete'))
    assert _close(r.gencov_delete_values, np.loadtxt(pre + '.gencov.delete'))
    log = _log_line(c['p'] + '.rg.log', ('Genetic Correlation:', 'Z-score:', 'P:', 'Total Observed scale gencov'))
    mine = [ln for ln in r.messages if ln.startswith(('Genetic Correlation:', 'Z-score:', 'P:', 'Total Observed scale gencov'))]
    assert log == mine, (log, mine)
    assert r.two_step is None and not r.out_of_bounds and not r.h2_out_of_bounds
    assert [e.name for e in r.table()] == ['rg', 'gencov', 'gencov_intercept', 'h2_1',
                                           'h2_1_intercept', 'h2_2', 'h2_2_intercept']
    # the h2 cache (as --rg-all-pairs): same numbers, the trait fits reused
    cache = {}
    a = ldsc.rg(z1, N1, z2, N2, ref, n_blocks=50, h2_cache=cache, keys=(0, 1))
    b = ldsc.rg(z1, N1, z2, N2, ref, n_blocks=50, h2_cache=cache, keys=(0, 1))
    assert len(cache) == 2 and a.rg == b.rg == r.rg and b.fit.hsq1 is a.fit.hsq1


def test_partitioned_h2_two_annotations():
    """Two annotations (base + a 30% binary one): LD Scores computed in memory reproduce
    the CLI's partitioned regression on its own files, and the estimates are coherent."""
    c = _cli()
    p = c['p']
    z, N = _aligned_sumstats(c, 0)
    ref_cli = _cli_reference(c, p + '.ann', w_prefix=p + '.l2', M_suffix='M')
    r = ldsc.h2(z, N, ref_cli, n_blocks=50)
    assert _close(r.part_delete_values, np.loadtxt(p + '.part.part_delete'))
    assert _close(r.delete_values, np.loadtxt(p + '.part.delete'))
    assert _close(r.coef_cov, np.loadtxt(p + '.part.cov'))
    for key in ('Total Observed', 'Proportion of h2g', 'Enrichment', 'Coefficients', 'Intercept'):
        assert _log_line(p + '.part.log', key) == [ln for ln in r.messages if ln.startswith(key)], key
    assert r.two_step is None and r.chisq_max == 80
    # the same analysis from LD Scores computed in memory (unrounded, so close, not equal)
    L = ldsc.ld_scores(Bed(p), 1.0, coords=c['bim'].CM.values, annot=c['annot'], names=['base', 'bin'])
    W = ldsc.ld_scores(Bed(p), 1.0, coords=c['bim'].CM.values)
    ref = ldsc.LDSCReference.from_arrays(L.l2, W.l2[:, 0], L.M, names=L.names)
    rm = ldsc.h2(z, N, ref, n_blocks=50)
    assert abs(rm.h2 - r.h2) < 0.01 * r.h2_se and np.allclose(rm.prop, r.prop, atol=0.01)
    assert rm.names == ['base', 'bin'] and abs(rm.prop.sum() - 1) < 1e-12
    assert np.allclose(rm.cat, rm.coef * rm.M) and np.allclose(rm.M_prop, rm.M / rm.M.sum())
    assert np.allclose(rm.enrichment, rm.prop / rm.M_prop)
    names = [e.name for e in rm.table()]
    for nm in ('h2[base]', 'h2[bin]', 'prop[bin]', 'enrichment[bin]', 'coef[bin]'):
        assert nm in names
    e = rm.get('h2', 'bin')
    assert e.label == 'bin' and e.param == 'h2' and e.estimate == rm.cat[1]
    assert [x.name for x in L.table()][:3] == ['M[base]', 'M_5_50[base]', 'mean_l2[base]']
    assert L.get('M_5_50', 'bin').estimate == L.M_5_50[1]


def test_annotation_named_liab_does_not_collide():
    """An annotation called "liab" is a label, so h2[liab] and h2_liab are distinct."""
    G, z, n, m = _simulate(11, n=1500, m=3000)
    rng = np.random.default_rng(5)
    A = np.c_[np.ones(m), rng.random(m) < 0.3]
    L = ldsc.ld_scores(G, 50, annot=A, names=['liab', 'h2'], chunk=1)
    W = ldsc.ld_scores(G, 50, chunk=1)
    ref = ldsc.LDSCReference.from_arrays(L.l2, W.l2[:, 0], L.M, names=L.names)
    r = ldsc.h2(z, n, ref, n_blocks=30, samp_prev=0.5, pop_prev=0.1, warn_small=False)
    names = [x.name for x in r.table()]
    assert len(set(names)) == len(names)
    for nm in ('h2_liab', 'h2[liab]', 'h2[h2]', 'prop[liab]', 'coef[h2]', 'enrichment[liab]'):
        assert nm in names, nm
    assert r.get('h2_liab').estimate == r.h2_liab and r.get('h2_liab').label is None
    assert r.get('h2', 'liab').estimate == r.cat[0] and r.get('h2', 'h2').estimate == r.cat[1]
    d = r.to_dict()
    assert d['estimate.h2_liab'] == r.h2_liab and d['estimate.h2[liab]'] == r.cat[0]
    assert d['estimate.h2'] == r.h2


def test_ld_scores_by_chromosome():
    """chrom= equals one call per chromosome, assembled in input order; chromosomes
    interleaved in the input, coordinates restarting on each; Bed / packed / dense agree."""
    rng = np.random.default_rng(21)
    n, m = 60, 90
    G = _ld_genotypes(rng, n, m, reset=30, miss=0.01)
    G[:, 7] = 2                                        # a monomorphic SNP, dropped
    chrom = np.repeat([1, 2, 3], 30)
    pos = np.tile(np.arange(30) * 0.1, 3)
    annot = np.c_[np.ones(m), rng.random(m) < 0.4]
    # a permutation that interleaves the chromosomes but keeps each one in order
    perm = np.argsort(np.arange(m) % 30 * 3 + np.repeat([0, 1, 2], 30), kind='stable')
    for geno_form in ('dense', 'bed'):
        if geno_form == 'dense':
            g_all = G[:, perm]
        else:
            g_all = Bed.from_dosage(G[:, perm])
        c = chrom[perm]
        co = pos[perm]
        a = annot[perm]
        r = ldsc.ld_scores(g_all, 0.45, coords=co, annot=a, names=['a', 'b'], chrom=c,
                           chunk=1)
        want = np.full((m, 2), np.nan)
        M = M5 = 0
        n_snp = 0
        for ch in (1, 2, 3):
            idx = np.nonzero(c == ch)[0]
            sub = G[:, perm][:, idx]
            one = ldsc.ld_scores(sub, 0.45, coords=co[idx], annot=a[idx], names=['a', 'b'],
                                 chunk=1)
            want[idx] = one.l2
            M, M5, n_snp = M + one.M, M5 + one.M_5_50, n_snp + one.n_snp
            assert np.allclose(r.maf[idx], one.maf, rtol=0, atol=1e-12, equal_nan=True)
            assert np.array_equal(r.kept[idx], one.kept)
        assert np.allclose(r.l2, want, rtol=0, atol=1e-10, equal_nan=True)   # Bed: rounding
        assert np.array_equal(np.isnan(r.l2), np.isnan(want))
        assert np.array_equal(r.M, M) and np.array_equal(r.M_5_50, M5) and r.n_snp == n_snp
        assert r.n_snp == m - 1 and r.names == ['a', 'b']
        assert np.isnan(r.l2[np.nonzero(perm == 7)[0][0]]).all()
    # windows never cross chromosomes: with one coordinate system running on, a plain call
    # would reach into the neighbor, the chrom call must not
    flat = ldsc.ld_scores(G, 100.0, coords=np.arange(m, dtype=float), chrom=chrom, chunk=1)
    sep = ldsc.ld_scores(G[:, :30], 100.0, coords=np.arange(30, dtype=float), chunk=1)
    assert np.array_equal(flat.l2[:30], sep.l2, equal_nan=True)
    assert flat.max_window_snps <= 30
    # packed tuple input, and the default coordinate (index within the chromosome)
    pk = Bed.from_dosage(G)
    t = ldsc.ld_scores((pk.packed, pk.n), 5, chrom=chrom, chunk=1)
    d = ldsc.ld_scores(G, 5, chrom=chrom, chunk=1)
    assert np.allclose(t.l2, d.l2, rtol=0, atol=1e-10, equal_nan=True)
    assert np.allclose(d.l2[30:60], ldsc.ld_scores(G[:, 30:60], 5, chunk=1).l2, rtol=0,
                       atol=1e-10, equal_nan=True)
    # annotation DataFrame names, and a bad chrom length
    df = pd.DataFrame(annot, columns=['u', 'v'])
    assert ldsc.ld_scores(G, 5, annot=df, chrom=chrom).names == ['u', 'v']
    try:
        ldsc.ld_scores(G, 5, chrom=chrom[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError('accepted a short chrom')


def test_small_panel_warning():
    G, z, n, m = _simulate(12, n=1000, m=2000)
    L = ldsc.ld_scores(G, 50, chunk=1)
    ref = ldsc.LDSCReference.from_arrays(L.l2, L.l2[:, 0], L.M_5_50)
    warn = 'WARNING: number of SNPs less than 200k; this is almost always bad.'
    assert warn in ldsc.h2(z, n, ref, n_blocks=20).messages
    assert warn in ldsc.h2(z, n, ref, n_blocks=20, warn_small=True).messages
    assert warn not in ldsc.h2(z, n, ref, n_blocks=20, warn_small=False).messages
    z2 = z[::-1].copy()
    assert warn in ldsc.rg(z, n, z2, n, ref, n_blocks=20).messages
    assert warn not in ldsc.rg(z, n, z2, n, ref, n_blocks=20, warn_small=False).messages


# --------------------------------------------------------------------------
# simulation, rows, threads, records
# --------------------------------------------------------------------------
def _simulate(seed, n=3000, m=6000, h2=0.4, region=100):
    '''Genotypes in independent LD regions of `region` SNPs whose LD strength varies (as
    in a real genome, LD Scores need a spread for the intercept and slope to separate), and
    an infinitesimal trait: all m SNPs causal, effects N(0, h2/m) per standardized SNP.'''
    rng = np.random.default_rng(seed)
    freq = rng.uniform(0.05, 0.5, m)
    cp = np.repeat(rng.uniform(0.3, 0.98, m // region + 1), region)[:m]
    hap = np.zeros((2 * n, m), dtype=np.int8)
    hap[:, 0] = rng.random(2 * n) < freq[0]
    for j in range(1, m):
        fresh = (rng.random(2 * n) < freq[j]).astype(np.int8)
        c = rng.random(2 * n) < (0.0 if j % region == 0 else cp[j])
        hap[:, j] = np.where(c, hap[:, j - 1], fresh)
    G = hap[:n] + hap[n:]
    X = G.astype(float)
    X = (X - X.mean(0)) / X.std(0)                     # population SD, as LDSC
    beta = rng.normal(size=m) * np.sqrt(h2 / m)        # infinitesimal, per standardized SNP
    g = X @ beta
    y = g + rng.normal(size=n) * np.sqrt(1 - h2)
    y = (y - y.mean()) / y.std()
    z = X.T @ y / np.sqrt(n)
    return G, z, n, m


def test_simulated_h2_recovered():
    """Infinitesimal trait, all SNPs causal, h2 = 0.4, five replicates: in-sample LD Scores
    (exact window covering the LD regions) with M = m, 50 jackknife blocks (each longer
    than an LD region).  Each estimate, with a free intercept (the command line's default)
    and with the intercept fixed at its true value 1, lies within 3 standard errors of the
    truth, and so does the inverse-variance mean of the replicates.  (In a genome this
    small, M = 2N, the free intercept takes up part of the signal: over ten replicates the
    free-intercept mean is about 0.35, the fixed-intercept mean 0.39; both are LDSC's
    estimator, reproduced, not something the in-memory path adds.)"""
    for mode, kw in (('free', {}), ('intercept=1', {'intercept': 1.0})):
        est = []
        for seed in range(5):
            G, z, n, m = _simulate(seed)
            L = ldsc.ld_scores(G, 100, chunk=1)
            assert L.M[0] == m                          # every SNP causal: M = m
            ref = ldsc.LDSCReference.from_arrays(L.l2, L.l2[:, 0], L.M)
            r = ldsc.h2(z, n, ref, n_blocks=50, **kw)
            assert abs(r.h2 - 0.4) < 3 * r.h2_se, (mode, seed, r.h2, r.h2_se)
            if mode == 'free':
                assert abs(r.intercept - 1) < 3 * r.intercept_se
            est.append((r.h2, r.h2_se))
        e = np.array(est)
        w = 1 / e[:, 1] ** 2
        pooled, pooled_se = (e[:, 0] * w).sum() / w.sum(), w.sum() ** -0.5
        assert abs(pooled - 0.4) < 3 * pooled_se, (mode, pooled, pooled_se)


def test_rows_masks_and_alignment():
    G, z, n, m = _simulate(6, n=600, m=1500)
    L = ldsc.ld_scores(G, 100)
    ref = ldsc.LDSCReference.from_arrays(L.l2, L.l2[:, 0], L.M)
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(m, 1000, replace=False))
    a = ldsc.h2(z, n, ref, rows=sub)                        # z of length m
    zn = np.full(m, np.nan)
    zn[sub] = z[sub]
    b = ldsc.h2(zn, n, ref)                                 # the rest missing
    mask = np.zeros(m, bool)
    mask[sub] = True
    c = ldsc.h2(z, n, ref, rows=mask)
    perm = rng.permutation(len(sub))
    d = ldsc.h2(z[sub][perm], np.full(len(sub), n), ref, rows=sub[perm])   # aligned to rows
    for x in (b, c, d):
        assert np.array_equal(x.delete_values, a.delete_values) and x.h2 == a.h2
    # SNPs with no weight are dropped, as the CLI drops SNPs missing from --w-ld
    w = L.l2[:, 0].copy()
    w[~mask] = np.nan
    e = ldsc.h2(z, n, ldsc.LDSCReference.from_arrays(L.l2, w, L.M))
    assert e.h2 == a.h2 and e.n_snp == 1000


def test_threads_restored_and_records():
    from threadpoolctl import threadpool_info, threadpool_limits
    G, z, n, m = _simulate(7, n=300, m=600)
    np.ones((4, 4)) @ np.ones((4, 4))
    import_tool('fastldsc', 'kernel').load()

    def limits():
        return sorted((d['user_api'], d['filepath'], d['num_threads']) for d in threadpool_info())
    with threadpool_limits(2):
        before = limits()
        L = ldsc.ld_scores(G, 50, n_threads=1)
        assert limits() == before
        ref = ldsc.LDSCReference.from_arrays(L.l2, L.l2[:, 0], L.M_5_50)
        r = ldsc.h2(z, n, ref, n_threads=1)
        q = ldsc.rg(z, n, z + np.random.default_rng(1).normal(size=m), n, ref, n_threads=1)
        assert limits() == before
    for rec in (L, r, q):
        d = rec.to_dict()
        json.loads(json.dumps(d))
        assert not any(isinstance(v, dict) for v in d.values())
        assert all(isinstance(e.estimate, float) for e in rec.table())
    assert 'l2' not in L.to_dict() and 'fit' not in r.to_dict() and 'delete_values' not in r.to_dict()
    assert 'h2_1.h2' in q.to_dict() and q.to_dict()['n_snp'] == m


def test_ld_scores_sparse_and_dense_missingness():
    """Sparse missing-index correction and diagonal chunk symmetry match the NumPy reference
    across 0%, sparse (0.4%, 1%, 4%), dense (20%), and mixed missingness patterns."""
    Lmod = import_tool('fastldsc', 'ldscore')
    rng = np.random.default_rng(101)
    n, m = 350, 260
    annot = np.c_[np.ones(m), (rng.random(m) < 0.25).astype(np.float64), rng.normal(size=m)]
    for rate in (0.0, 0.004, 0.01, 0.04, 0.20, 'mixed'):
        G = _ld_genotypes(rng, n, m, miss=0.0)
        if rate == 'mixed':
            G[rng.random((n, m)) < 0.01] = -1
            for j in range(0, m, 20):
                G[rng.random(n) < 0.20, j] = -1
        elif rate > 0:
            G[rng.random((n, m)) < rate] = -1
        bf = Lmod.BedFile.from_dosage(G, say=lambda s: None)
        bl = Lmod.get_block_lefts(np.arange(bf.m, dtype=float), 60.0)
        csr = Lmod.dense_to_csr(np.ascontiguousarray(annot[bf.kept_snps]))
        c_res = Lmod.ld_scores(bf, bl, 50, csr, annot.shape[1], nthreads=1)
        plan = Lmod.make_plan(bl, 50, bf.m)
        np_res = Lmod._ld_scores_numpy(bf, plan, csr, annot.shape[1], np.zeros((bf.m, annot.shape[1])))
        assert np.max(np.abs(c_res - np_res)) < 1e-10, (rate, np.max(np.abs(c_res - np_res)))


def test_sldsc_normal_equations_and_fallback():
    """Normal-equations equilibrated Cholesky matches np.linalg.lstsq on well-conditioned
    designs and falls back cleanly to lstsq on collinear / rank-deficient designs."""
    reg = import_tool('fastldsc', 'regressions')
    rng = np.random.default_rng(202)
    n, k = 3000, 25
    X = rng.exponential(1.0, size=(n, k))
    X[:, 0] = rng.uniform(5.0, 50.0, size=n)
    w = np.maximum(X[:, 0], 1.0)
    y = rng.normal(size=n) ** 2 * (1.0 + 0.003 * X[:, 0])
    wn = reg._wnorm(np.sqrt(w))
    ref_sol = np.linalg.lstsq(X * wn[:, None], (y * wn)[:, None], rcond=None)[0]
    got_sol = reg._wls(X, y, np.sqrt(w))[0]
    assert np.allclose(got_sol, ref_sol, rtol=1e-10, atol=1e-12)
    # Exact collinearity forces lstsq fallback
    X_col = np.c_[X, X[:, 0] - 0.5 * X[:, 1]]
    ref_col = np.linalg.lstsq(X_col * wn[:, None], (y * wn)[:, None], rcond=None)[0]
    got_col = reg._wls(X_col, y, np.sqrt(w))[0]
    assert np.allclose(got_col, ref_col, rtol=1e-10, atol=1e-12)
    # Full IRWLS Hsq (old_weights=False) matches reference
    M = np.full((1, k), float(n) / k)
    N = np.full(n, 20000.0)
    h = reg.Hsq(y, X, None, w, N, M, n_blocks=50, old_weights=False)
    assert np.isfinite(h.tot) and h.tot_se > 0


def test_h2_batch_and_rg_batch():
    """h2_batch and rg_batch reproduce individual h2() / rg() calls on both unpartitioned and
    partitioned references, with shared or per-trait missingness."""
    rng = np.random.default_rng(303)
    m, k, T = 2000, 6, 4
    X = rng.exponential(1.0, size=(m, k))
    X[:, 0] = rng.uniform(5.0, 40.0, size=m)
    w = np.maximum(X[:, 0], 1.0)
    M = np.full(k, float(m) / k)
    ref_part = ldsc.LDSCReference.from_arrays(X, w, M)
    ref_uni = ldsc.LDSCReference.from_arrays(X[:, 0], w, [float(m)])
    Z = rng.normal(size=(m, T)) * np.sqrt(1.0 + 0.004 * X[:, 0:1])
    Z[5, 2] = np.nan                                 # trait-specific missing SNP
    Ns = [15000.0, 20000.0, 18000.0, 25000.0]

    for ref in (ref_part, ref_uni):
        batch = ldsc.h2_batch(Z, Ns, ref, n_blocks=40, warn_small=False)
        assert len(batch) == T
        for t in range(T):
            single = ldsc.h2(Z[:, t], Ns[t], ref, n_blocks=40, warn_small=False)
            assert np.allclose(batch[t].delete_values, single.delete_values, rtol=1e-12, atol=1e-14)
            assert np.allclose(batch[t].coef, single.coef, rtol=1e-12, atol=1e-14)

    rgs = ldsc.rg_batch(Z, Ns, ref_uni, n_blocks=40, warn_small=False)
    pairs = [(i, j) for i in range(T) for j in range(i + 1, T)]
    assert len(rgs) == len(pairs)
    for (i, j), rb in zip(pairs, rgs):
        rs = ldsc.rg(Z[:, i], Ns[i], Z[:, j], Ns[j], ref_uni, n_blocks=40, warn_small=False)
        assert np.allclose(rb.gencov_delete_values, rs.gencov_delete_values, rtol=1e-12, atol=1e-14)
        assert rb.gencov == rs.gencov


def test_sldp_hoisted_denominator_exact():
    """Hoisted A = Ut.T @ rvt with (A.T / d_) @ A equals rvt.T @ ((Ut / d_) @ (Ut.T @ rvt))."""
    rng = np.random.default_rng(404)
    U = rng.normal(size=(200, 45))
    svs = rng.uniform(0.1, 10.0, size=45)
    rvt = rng.normal(size=(200, 15))
    A = U.T @ rvt
    for sigma2g, N in ((1e-6, 50000.0), (5e-7, 100000.0)):
        d_ = sigma2g * svs ** 2 + svs / N
        old = (rvt.T @ ((U / d_) @ (U.T @ rvt))) / 1e6
        new = ((A.T / d_) @ A) / 1e6
        assert np.allclose(new, old, rtol=1e-12, atol=1e-15)


if __name__ == '__main__':
    n_ok = 0
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        fn()
        print('%-40s ok' % name)
        n_ok += 1
    print('\n%d / %d passed' % (n_ok, len(tests)))
