#!/usr/bin/env python3
"""falconer.fam_impute `snipar_rel` (task HB-3) and the allele-level `best` (decision D-0062).

Checks (hybrid design, section 8, row HB-3):
  * without eligible relatives `snipar_rel` equals `snipar` with backup cell by cell (values,
    per-parent values, pcov), unphased and phased, with missing calls; `snipar_rel:backup=false`
    equals `snipar`;
  * with relatives (a three-generation simulation: grandparents, aunts and uncles, cousins) it
    removes part of snipar's error where the design says it should, its pcov is calibrated
    (realized over reported error near 1), and the per-parent margins sum to the parental sum;
  * the results do not depend on block size or threads, and a genotyped grandchild of the
    couple (a descendant of a genotyped child) changes nothing;
  * `best` is observed, snipar_rel, glaive, ...: every proband covered, snipar_rel's couples
    equal snipar_rel alone; `best_proband` is the earlier cascade; theta, theta_perp and tau2
    of block targets follow from pcov; gv_var of block methods is calibrated;
  * `impute` without a method runs `best` with snipar_rel's Mendelian prior (D-0112);
  * `snipar_rel:mean=pc` reads the PC mean's per-individual frequencies: equal to the pooled
    run without PCs, more accurate and without most of the error along the deme axis in two
    demes;
  * `best` runs its PC form (snipar_rel, glaive and lin_* on the PC mean) when the run has a PC
    mean (decision D-0115), `best:mean=pop` opts out, and without PCs `best` equals
    `best:mean=pop`; `lin_*:mean=pc` centers at the PC mean.
Simulated data only.

    python3 tests/api/test_fam_impute_snipar_rel.py        (or: pytest tests/api)
"""
import functools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import test_fam_impute_snipar as ts  # noqa: E402
from falconer import fam_impute as fi  # noqa: E402

needs_fork = ts.needs_fork
raises = ts.raises

RELS = ('none', 'aunt', 'aunts2', 'gp', 'cousin')


# ---- a three-generation simulation -------------------------------------------------------------

@functools.lru_cache(maxsize=8)
def simulate_clans(seed=1, m=400, configs=None, n_per=20, miss=0.0, grandchild=False,
                   demes=0.0):
    """Clans of three generations on one 100 cM chromosome of `m` SNPs: maternal and paternal
    grandparents (founders), the mother and father of a nuclear family and their full sibs
    (the children's aunts and uncles), each aunt or uncle with a founder spouse and one child (a
    cousin of the children), and the nuclear family's children.

    configs  tuple of (n_kids, father_genotyped, rel_mother, rel_father), rel one of RELS:
             'aunt' one genotyped full sib of that parent, 'aunts2' two, 'gp' both grandparents
             genotyped, 'cousin' one genotyped child of a latent full sib, 'none'; `n_per` clans
             of each.  The children are always genotyped, the mother never.
    grandchild  give the first child of every clan a founder spouse and a genotyped child
    demes    population structure: clans alternate between two demes whose frequencies are
             freq +- d (d ~ N(0, demes) per SNP, clipped to 0.02..0.98); every founder of a
             clan (spouses included) is drawn from its deme
    Returns G (n, m) dosages (NaN missing, a `miss` share), PH (n, m, 2) haplotypes, the
    FamilyGraph (from_pedigree), kids (rows of the nuclear children), cfg (n_rows,) index of
    the clan's configuration for kids (-1 otherwise), freq, pos, chrom, cm, segs (the
    children's true IBD segments), truth_m / truth_f (clans, m) the true genotypes of the
    mother and father, clan_of (n_rows,) clan of each kid row, gc_rows (grandchild rows)."""
    if configs is None:
        configs = ((2, False, 'aunt', 'aunt'), (2, False, 'aunt', 'none'), (1, True, 'aunt', 'none'),
                   (2, False, 'gp', 'gp'), (2, False, 'none', 'none'), (3, False, 'aunts2', 'cousin'),
                   (2, True, 'none', 'none'))
    rng = np.random.default_rng(seed)
    pos = (np.arange(m) + 1) * 1000
    cm = np.linspace(0.0, 100.0, m)
    freq = rng.uniform(0.05, 0.95, m)
    dfreq = None
    if demes:
        d = rng.normal(0.0, demes, m)
        dfreq = np.clip(np.stack([freq - d, freq + d]), 0.02, 0.98)
    cur = [freq]

    def founder():
        return (rng.random((2, m)) < cur[0]).astype(np.int8)

    def gamete(h):
        cuts = np.sort(rng.uniform(0, 100, rng.poisson(1.0)))
        origin = ((rng.integers(2) + np.searchsorted(cuts, cm)) % 2).astype(np.int8)
        return h[origin, np.arange(m)], origin

    def child(mo, fa):
        hm, om = gamete(mo)
        hf, of = gamete(fa)
        return np.stack([hf, hm]), (of, om)             # (paternal, maternal) haplotypes

    mother, father, hap, geno, node_clan = [], [], [], [], []      # nodes

    def node(mo=-1, fa=-1, h=None, typed=False):
        mother.append(mo)
        father.append(fa)
        hap.append(h)
        geno.append(typed)
        node_clan.append(clan)
        return len(mother) - 1

    kids, cfg_of, clan_of, segs, truth_m, truth_f, gc_nodes = [], [], [], [], [], [], []
    clan = 0
    for ci, (nk, fa_typed, rm, rf) in enumerate(configs):
        for _ in range(n_per):
            if dfreq is not None:
                cur[0] = dfreq[clan % 2]
            sides = []
            for rel in (rm, rf):
                g1, g2 = founder(), founder()
                gm = node(h=g1, typed=rel == 'gp')
                gf = node(h=g2, typed=rel == 'gp')
                h_par, _ = child(g1, g2)
                n_sib = {'aunt': 1, 'aunts2': 2, 'cousin': 1}.get(rel, 0)
                for _ in range(n_sib):
                    hs, _ = child(g1, g2)
                    s = node(gm, gf, hs, typed=rel in ('aunt', 'aunts2'))
                    if rel == 'cousin':
                        sp = founder()
                        spn = node(h=sp)
                        hc, _ = child(hs, sp)
                        node(s, spn, hc, typed=True)
                sides.append((gm, gf, h_par))
            (mgm, mgf, hm), (fgm, fgf, hf) = sides
            M = node(mgm, mgf, hm, typed=False)
            F = node(fgm, fgf, hf, typed=fa_typed)
            truth_m.append(hm.sum(0))
            truth_f.append(hf.sum(0))
            kn, orig = [], []
            for _ in range(nk):
                h, o = child(hm, hf)
                kn.append(node(M, F, h, typed=True))
                orig.append(o)
            if grandchild:
                sp = founder()
                spn = node(h=sp)
                hg, _ = child(hap[kn[0]], sp)
                gc_nodes.append(node(kn[0], spn, hg, typed=True))
            kids.append((kn, ci, clan))
            for i in range(nk):
                for j in range(i):
                    st = ((orig[i][0] == orig[j][0]).astype(int)
                          + (orig[i][1] == orig[j][1]).astype(int))
                    segs.append((kn[j], kn[i], st))
            clan += 1
    geno = np.array(geno)
    row = np.full(len(mother), -1, dtype=np.int64)
    row[geno] = np.arange(int(geno.sum()))
    n = int(geno.sum())
    PH = np.stack([hap[v].T for v in np.flatnonzero(geno)]).astype(np.int8)     # (n, m, 2)
    G = PH.sum(2).astype(np.float64)
    if miss:
        mk = rng.random(G.shape) < miss
        G[mk] = np.nan
        PH[mk] = ts.nan_integer
    graph = fi.FamilyGraph.from_pedigree(np.array(mother), np.array(father), row)
    kid_rows, cfg, clan_rows = [], np.full(n, -1), np.full(n, -1)
    deme_rows = (np.array(node_clan)[geno] % 2) if demes else np.zeros(n, dtype=np.int64)
    seg_out = []
    for kn, ci, c in kids:
        for v in kn:
            kid_rows.append(row[v])
            cfg[row[v]] = ci
            clan_rows[row[v]] = c
    for a, b, st in segs:
        brk = np.flatnonzero(np.diff(st)) + 1
        for s0, s1 in zip(np.r_[0, brk], np.r_[brk - 1, m - 1]):
            seg_out.append((int(row[a]), int(row[b]), '1', int(pos[s0]), int(pos[s1]),
                            int(st[s0])))
    return {'G': G, 'PH': PH, 'graph': graph, 'kids': np.sort(np.array(kid_rows)), 'cfg': cfg,
            'clan_of': clan_rows, 'freq': freq, 'deme': deme_rows, 'pos': pos, 'chrom': np.full(m, '1'), 'cm': cm,
            'segs': seg_out, 'truth_m': np.stack(truth_m), 'truth_f': np.stack(truth_f),
            'configs': configs, 'gc_rows': row[np.array(gc_nodes, dtype=np.int64)]}


def run_clans(sim, method, phased=False, targets=None, **kw):
    args = dict(targets=sim['kids'] if targets is None else targets, freq=sim['freq'],
                pos=sim['pos'], chrom=sim['chrom'], cm=sim['cm'],
                ibd=ts.seg_arrays(sim['segs']), per_parent=True)
    if phased:
        args['phased'] = sim['PH']
    args.update(kw)
    return fi.impute(sim['G'], sim['graph'], method, **args)


def errors(sim, res):
    """Per covered kid: (configuration, realized mean squared error of the mean parent in
    sigma^2 units over SNPs, reported pcov, target)."""
    p = sim['freq']
    s2 = 2 * p * (1 - p)
    P = res.pcov.diagonal()
    out = []
    for i, r in enumerate(res.individuals):
        if res.source[i] == '':
            continue
        c = sim['clan_of'][r]
        T = 0.5 * (sim['truth_m'][c] + sim['truth_f'][c])
        Th = 0.5 * np.asarray(res.par_sum[i], dtype=np.float64)
        Th = np.where(np.isfinite(Th), Th, 2 * p)
        out.append((sim['cfg'][r], np.mean((Th - T) ** 2 / s2), P[res.target[i]], res.target[i]))
    return out


def by_config(sim, res):
    """{config index: (realized mean, reported mean)} over the covered couples (one kid each)."""
    e = errors(sim, res)
    out = {}
    seen = set()
    for ci, err, rep, t in e:
        if t in seen:
            continue
        seen.add(t)
        a = out.setdefault(int(ci), [[], []])
        a[0].append(err)
        a[1].append(rep)
    return {k: (float(np.mean(v[0])), float(np.mean(v[1])), len(v[0])) for k, v in out.items()}


# ---- 1. no relatives: snipar ------------------------------------------------------------------

@needs_fork
def test_equals_snipar_without_relatives():
    """On nuclear families only (no eligible relative anywhere), snipar_rel is snipar with
    backup cell for cell: values, NaN pattern, per-parent values, pcov; with backup off it is
    snipar.  Unphased and phased, with 3% missing calls."""
    sim = ts.simulate(4, m_chr=300)
    n, m = sim['G'].shape
    mask = np.random.default_rng(3).random((n, m)) < 0.03
    for phased in (False, True):
        for lin, ref in (('snipar_rel', 'snipar:backup=true'),
                         ('snipar_rel:backup=false', 'snipar')):
            a = ts.run_wrapper(sim, lin, phased=phased, mask=mask, block_snps=110)
            b = ts.run_wrapper(sim, ref, phased=phased, mask=mask, block_snps=110)
            assert np.array_equal(a.source != '', b.source != '')
            assert (a.source[a.source != ''] == 'snipar_rel').all()
            A, B = (np.asarray(x.target_par_sum, dtype=np.float64) for x in (a, b))
            assert np.array_equal(np.isnan(A), np.isnan(B)), (phased, lin)
            assert np.allclose(A, B, rtol=0, atol=1e-6, equal_nan=True), (phased, lin)
            for x, y in ((a.target_mother, b.target_mother), (a.target_father, b.target_father)):
                xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
                assert np.array_equal(np.isnan(xa), np.isnan(ya)), (phased, lin)
                assert np.allclose(xa, ya, rtol=0, atol=1e-6, equal_nan=True), (phased, lin)
            assert np.allclose(a.pcov.diagonal(), b.pcov.diagonal(), atol=1e-7)
            d = a.diagnostics['snipar_rel']
            assert d['relatives']['n_with_relatives'] == 0 and d['pcov']['mismatch_cells'] == 0
            assert np.allclose(a.theta, b.theta, atol=1e-6, equal_nan=True)
    assert fi.resolve('snipar_rel').options['backup'] is True
    assert raises(ValueError, fi.resolve, 'snipar_rel:mate_freqs=1')
    assert raises(ValueError, fi.resolve, 'snipar_rel:missing=drop')


# ---- 2. with relatives -------------------------------------------------------------------------

@needs_fork
def test_relatives_reduce_snipar_error_and_pcov_is_calibrated():
    """Three-generation clans: the error of the mean parent falls where the latent parents have
    genotyped relatives (and equals snipar's where they have none); realized over reported error
    stays near 1; snipar's own pcov is calibrated on the same data (the baseline)."""
    sim = simulate_clans(1, m=400, n_per=40)
    lin = run_clans(sim, 'snipar_rel', block_snps=150)
    snp = run_clans(sim, 'snipar:backup=true', block_snps=150)
    L, S = by_config(sim, lin), by_config(sim, snp)
    d = lin.diagnostics['snipar_rel']
    assert d['pcov']['nan_cells'] == 0 and d['pcov']['mismatch_cells'] == 0
    for ci, (nk, fa, rm, rf) in enumerate(sim['configs']):
        el, rl, nl = L[ci]
        es, rs, _ = S[ci]
        assert nl == 40
        if rm == 'none' and rf == 'none':
            assert abs(el - es) < 1e-9 and abs(rl - rs) < 1e-6
        else:
            assert el < es and rl < rs, (sim['configs'][ci], el, es, rl, rs)
        # calibration: the per-configuration means agree within 12% (40 couples x 400 SNPs)
        assert abs(el / rl - 1) < 0.12, (sim['configs'][ci], el, rl)
    # the analytic gain of design 6.1 for two children with one aunt on each side: about 12%
    i = sim['configs'].index((2, False, 'aunt', 'aunt'))
    gain = 1 - L[i][0] / S[i][0]
    assert 0.04 < gain < 0.25, gain
    r2 = d['relatives']['r2']
    assert np.nanmax(r2) < 1 and d['relatives']['n_with_relatives'] == 40 * 5


@needs_fork
def test_margins_side_specific_blocks_threads_and_grandchildren():
    """Per-parent margins sum to the parental sum; with relatives on the mother's side only her
    margin moves away from snipar's; results are identical across block sizes and threads, and
    a genotyped grandchild of the couple (a descendant of a genotyped child) changes nothing."""
    cf = ((2, False, 'aunt', 'none'), (1, True, 'gp', 'none'), (2, False, 'none', 'cousin'))
    sim = simulate_clans(2, m=240, configs=cf, n_per=12, miss=0.02, grandchild=True)
    a = run_clans(sim, 'snipar_rel', phased=True, block_snps=60, n_threads=1)
    b = run_clans(sim, 'snipar_rel', phased=True, block_snps=240, n_threads=2)
    for x, y in ((a.target_par_sum, b.target_par_sum), (a.target_mother, b.target_mother),
                 (a.target_father, b.target_father)):
        assert np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)
    assert np.allclose(a.pcov.diagonal(), b.pcov.diagonal(), rtol=1e-12)
    S = np.asarray(a.target_par_sum, dtype=np.float64)
    Mo, Fa = (np.asarray(x, dtype=np.float64) for x in (a.target_mother, a.target_father))
    cov = np.unique(a.target[a.source != ''])
    assert np.allclose((Mo + Fa)[cov], S[cov], atol=2e-6, equal_nan=True)
    # side-specific margins in the two-sib families with a maternal aunt
    sn = run_clans(sim, 'snipar:backup=true', phased=True, block_snps=60)
    k0 = [i for i, r in enumerate(a.individuals) if sim['cfg'][r] == 0]
    t_l, t_s = a.target[k0], sn.target[k0]
    dm = np.nanmean(np.abs(Mo[t_l] - np.asarray(sn.target_mother, float)[t_s]))
    df = np.nanmean(np.abs(Fa[t_l] - np.asarray(sn.target_father, float)[t_s]))
    assert dm > 0.02 and dm > 1.5 * df, (dm, df)
    # grandchildren: the run with them as genotyped rows equals the one with them masked out
    G2 = sim['G'].copy()
    G2[sim['gc_rows']] = np.nan
    c = fi.impute(G2, sim['graph'], 'snipar_rel', targets=sim['kids'], freq=sim['freq'],
                  pos=sim['pos'], chrom=sim['chrom'], cm=sim['cm'],
                  ibd=ts.seg_arrays(sim['segs']), block_snps=60)
    d = run_clans(sim, 'snipar_rel', block_snps=60)
    assert np.array_equal(np.asarray(c.target_par_sum), np.asarray(d.target_par_sum),
                          equal_nan=True)


@needs_fork
def test_missing_fill_and_kappa_zero():
    """`missing='fill'` (the default) differs from 'exact' only where relatives' calls are missing;
    kappa=0 switches the prior off (snipar with backup).  Defaults: kappa 0.7, missing 'fill'."""
    cf = ((2, False, 'aunts2', 'aunt'),)
    sim = simulate_clans(3, m=200, configs=cf, n_per=10, miss=0.05)
    o = fi.resolve('snipar_rel').options
    assert o['kappa'] == 0.7 and o['missing'] == 'fill'
    assert fi.resolve('snipar_rel:missing=exact,kappa=0.8').options['missing'] == 'exact'
    ex = run_clans(sim, 'snipar_rel:prior=linear,missing=exact', block_snps=100)
    fl = run_clans(sim, 'snipar_rel:prior=linear', block_snps=100)
    fl2 = run_clans(sim, 'snipar_rel:prior=linear,missing=fill', block_snps=100)
    assert np.array_equal(np.asarray(fl.target_par_sum), np.asarray(fl2.target_par_sum),
                          equal_nan=True)
    k0 = run_clans(sim, 'snipar_rel:prior=linear,kappa=0', block_snps=100)
    sb = run_clans(sim, 'snipar:backup=true', block_snps=100)
    A, B, C, D = (np.asarray(x.target_par_sum, dtype=np.float64) for x in (ex, fl, k0, sb))
    assert not np.allclose(A, B, equal_nan=True) and np.allclose(A, B, atol=0.5, equal_nan=True)
    assert np.allclose(C, D, atol=1e-5, equal_nan=True)
    assert fl.diagnostics['snipar_rel']['missing'] == 'fill'
    assert fl.diagnostics['snipar_rel']['kappa'] == 0.7


# ---- 3. best ----------------------------------------------------------------------------------

@needs_fork
def test_best_is_allele_level_and_best_proband_is_the_old_cascade():
    """best: observed, transmission, snipar_rel, glaive, ...; with IBD states (not segments in
    cM) transmission is skipped and the fallback cascade serves everyone: every proband covered,
    a lone child with no genotyped parent goes to glaive, snipar_rel's couples equal snipar_rel
    alone; best_proband is the earlier list.  theta, theta_perp and tau2 of every target follow
    from pcov."""
    keys = {m['key']: m for m in fi.methods()}
    assert keys['best']['members'] == ['observed', 'transmission:require_relative=true',
                                       'snipar_rel', 'glaive', 'lin_FS', 'lin_eq2',
                                       'lin_eq3', 'lin_eq4', 'uaf_pc', 'uaf_pop', 'af_pc',
                                       'af_pop']
    assert keys['best_proband']['members'][1] == 'snipar'
    assert fi.resolve('best').pcs_on_request and fi.resolve('best_proband').pcs_on_request
    cf = ((2, False, 'aunt', 'aunt'), (1, False, 'aunt', 'aunt'), (1, True, 'aunt', 'none'),
          (2, False, 'none', 'none'))
    sim = simulate_clans(4, m=200, configs=cf, n_per=10)
    best = run_clans(sim, 'best', block_snps=100)
    lin = run_clans(sim, 'snipar_rel', block_snps=100)
    old = run_clans(sim, 'best_proband', block_snps=100)
    src = best.source.astype(str)
    cfg = sim['cfg'][best.individuals]
    assert (src != '').all() and np.isfinite(np.asarray(best.par_sum, float)).all()
    assert (src[cfg == 1] == 'glaive').all()                    # lone child, no parent typed
    assert (src[np.isin(cfg, [0, 2, 3])] == 'snipar_rel').all()
    assert all(x.startswith('snipar') for x in old.source.astype(str)[np.isin(cfg, [0, 2, 3])])
    on = src == 'snipar_rel'
    assert np.array_equal(np.asarray(best.par_sum)[on], np.asarray(lin.par_sum)[on])
    # best and best_proband differ only where the couples have relatives
    rel = np.isin(cfg, [0, 2])
    Sb, So = (np.asarray(x.par_sum, float) for x in (best, old))
    assert np.allclose(Sb[cfg == 3], So[cfg == 3], atol=1e-5)
    assert not np.allclose(Sb[rel], So[rel], atol=1e-3)
    # accuracies from pcov, for block and linear targets alike
    P = best.pcov.diagonal()
    t = best.target
    assert np.isfinite(best.theta[t]).all() and np.isfinite(best.theta_perp[t]).all()
    assert np.allclose(best.tau2[t[on]], P[t[on]])
    assert np.allclose(best.theta[t[on]], 1 - P[t[on]] / 0.5)
    assert np.allclose(best.theta_perp[t[on]], 1 - P[t[on]] / 0.25)
    # snipar_rel is more accurate than snipar where relatives exist, in theta too
    assert best.theta[t[cfg == 0]].mean() > old.theta[old.target[cfg == 0]].mean()



@needs_fork
def test_default_is_best_with_mendelian_snipar_rel():
    """D-0112: `impute` without a method runs `best`, whose snipar_rel slot uses the exact
    Mendelian prior on a pedigree; the result equals method='best' explicitly."""
    import inspect
    assert inspect.signature(fi.impute).parameters['method'].default == 'best'
    cf = ((2, False, 'aunt', 'aunt'), (1, True, 'gp', 'none'), (1, False, 'aunt', 'none'))
    sim = simulate_clans(6, m=120, configs=cf, n_per=4)
    kw = dict(targets=sim['kids'], freq=sim['freq'], pos=sim['pos'], chrom=sim['chrom'],
              cm=sim['cm'], ibd=ts.seg_arrays(sim['segs']), block_snps=60)
    d = fi.impute(sim['G'], sim['graph'], **kw)
    b = fi.impute(sim['G'], sim['graph'], 'best', **kw)
    assert d.method == b.method
    assert np.array_equal(d.source, b.source)
    assert np.array_equal(np.asarray(d.par_sum), np.asarray(b.par_sum), equal_nan=True)
    src = d.source.astype(str)
    assert 'snipar_rel' in set(src) and 'glaive' in set(src)
    assert d.diagnostics['snipar_rel']['prior'] == 'mendelian'


@needs_fork
def test_block_gv_var_is_calibrated():
    """gv_var of snipar_rel and snipar targets (the per-cell sum of beta^2 V): finite, on average
    4 tau2 V_G (couple by couple they differ: the IBD states along the genome decide which
    effects are well imputed), and realized over reported genetic-value error near 1, pooled
    over 8 traits and the couples."""
    sim = simulate_clans(5, m=400, n_per=30)
    m = sim['G'].shape[1]
    B = np.random.default_rng(8).normal(0, 1, (m, 8))
    for key in ('snipar_rel', 'snipar:backup=true'):
        r = run_clans(sim, key, betas=B, block_snps=150, per_parent=False)
        cov = r.source != ''
        assert np.isfinite(r.gv_var[cov]).all() and (r.gv_var[cov] >= 0).all()
        assert key.split(':')[0] in r.diagnostics['gv']['gv_var_methods']
        vg = np.asarray(r.diagnostics['gv']['vg'])
        approx = 4 * r.tau2[r.target[cov]][:, None] * vg[None, :]
        assert np.allclose(r.gv_var[cov].mean(0), approx.mean(0), rtol=0.05)
        err, var = [], []
        seen = set()
        for i in np.flatnonzero(cov):
            if r.target[i] in seen:
                continue
            seen.add(r.target[i])
            c = sim['clan_of'][r.individuals[i]]
            err.append((sim['truth_m'][c] + sim['truth_f'][c]) @ B - r.gv[i])
            var.append(r.gv_var[i])
        err, var = np.array(err), np.array(var)
        ratio = (err ** 2).mean(0) / var.mean(0)
        assert abs(ratio.mean() - 1) < 0.12 and np.all(np.abs(ratio - 1) < 0.35), (key, ratio)



# ---- 3. the PC mean ----------------------------------------------------------------------------

def _clan_pc_model(sim, n_pcs, pcs=None):
    """The PC mean of a clan simulation, fitted on one child per clan."""
    kids = sim['kids']
    _, first = np.unique(sim['clan_of'][kids], return_index=True)
    return fi.MeanModel.pc(sim['G'], np.arange(sim['G'].shape[1]), sim['graph'], pcs=pcs,
                           n_pcs=n_pcs, unrelated=kids[first])


@needs_fork
def test_pc_mean_per_individual_frequencies():
    """snipar_rel:mean=pc (label snipar_rel[pc]) reads the PC mean's per-individual frequencies.
    With no PCs (every frequency the fit set's pooled one) it equals snipar_rel, both priors,
    at every SNP whose frequency the PC mean does not clip.  In two demes it is more accurate
    than snipar_rel on the pooled frequency, for both priors, and removes most of the error
    along the deme axis (the Mendelian prior's founders carry their descendants' ancestry).  It needs the PC mean of the run."""
    cf = ((2, False, 'gp', 'aunt'), (1, False, 'aunt', 'cousin'), (1, True, 'none', 'aunts2'),
          (3, False, 'cousin', 'gp'), (2, False, 'none', 'none'))
    sim = simulate_clans(2, m=300, configs=cf, n_per=8, miss=0.02)
    mm = _clan_pc_model(sim, 0)
    ok = (mm.freq > mm.eps) & (mm.freq < 1 - mm.eps)
    for prior in ('mendelian', 'linear'):
        a = run_clans(sim, 'snipar_rel:prior=%s' % prior, mean=mm, freq=None, block_snps=110)
        b = run_clans(sim, 'snipar_rel:prior=%s,mean=pc' % prior, mean=mm, freq=None,
                      block_snps=110)
        assert (b.source[b.source != ''] == 'snipar_rel[pc]').all()
        assert b.diagnostics['snipar_rel[pc]']['mean'] == 'pc'
        for x, y in ((a.target_par_sum, b.target_par_sum), (a.target_mother, b.target_mother)):
            X, Y = (np.asarray(z, dtype=np.float64)[:, ok] for z in (x, y))
            assert np.allclose(X, Y, atol=1e-6, equal_nan=True), prior
    assert raises(ValueError, run_clans, sim, 'snipar_rel:mean=pc')     # no PC mean in the run
    assert raises(ValueError, fi.resolve, 'snipar_rel:mean=pca')
    # two demes: the PCs are the deme labels (with noise)
    cf = ((2, False, 'gp', 'aunt'), (1, False, 'aunt', 'cousin'), (1, True, 'none', 'aunts2'),
          (3, False, 'cousin', 'gp'), (1, False, 'aunt', 'aunt'))
    sim = simulate_clans(3, m=300, configs=cf, n_per=16, miss=0.02, demes=0.2)
    n = sim['G'].shape[0]
    pcs = (2.0 * sim['deme'] - 1.0)[:, None] + np.random.default_rng(0).normal(0, 0.05, (n, 1))
    mm = _clan_pc_model(sim, 1, pcs=pcs)

    def stats(res):
        E, axis = [], []
        for i, r in enumerate(res.individuals):
            c = sim['clan_of'][r]
            E.append(0.5 * np.asarray(res.par_sum[i], dtype=np.float64)
                     - 0.5 * (sim['truth_m'][c] + sim['truth_f'][c]))
            axis.append(1.0 if sim['deme'][r] == 1 else -1.0)
        E = np.array(E)
        d = np.asarray(mm.freq_block(np.array([[1.0, 1.0], [1.0, -1.0]]), slice(None)))
        dirn = 0.5 * (d[0] - d[1])                         # deme 1 minus the middle, per SNP
        along = np.nanmean(E * np.array(axis)[:, None] * dirn[None, :]) / np.mean(dirn ** 2)
        return float(np.nanmean(E ** 2)), float(along)
    for prior in ('mendelian', 'linear'):
        mse0, al0 = stats(run_clans(sim, 'snipar_rel:prior=%s' % prior, mean=mm, freq=None))
        mse1, al1 = stats(run_clans(sim, 'snipar_rel:prior=%s,mean=pc' % prior, mean=mm,
                                    freq=None))
        assert mse1 < 0.97 * mse0, (prior, mse0, mse1)
        assert al0 < -0.05 and abs(al1) < 0.2 * abs(al0), (prior, al0, al1)


# ---- 4. best's PC form (D-0115) ----------------------------------------------------------------

PC_SOURCES = ('observed', 'uaf_pc', 'af_pc')


def _deme_sim():
    cf = ((2, False, 'gp', 'aunt'), (1, False, 'aunt', 'cousin'), (1, True, 'none', 'aunts2'),
          (3, False, 'cousin', 'gp'), (1, False, 'aunt', 'aunt'))
    sim = simulate_clans(3, m=300, configs=cf, n_per=16, miss=0.02, demes=0.2)
    n = sim['G'].shape[0]
    pcs = (2.0 * sim['deme'] - 1.0)[:, None] + np.random.default_rng(0).normal(0, 0.05, (n, 1))
    return sim, pcs


@needs_fork
def test_best_runs_its_pc_form_when_the_run_has_pcs():
    """With a PC mean (a MeanModel.pc, or pcs= given) `best` is its PC form: every
    relatives-based member reads the PC mean (sources end in [pc]) and the result equals
    `best:mean=pc`; `best:mean=pop` is the population-mean form under the same PC mean (the
    PC mean then serves only uaf_pc and af_pc), and has more error along the deme axis."""
    sim, pcs = _deme_sim()
    mm = _clan_pc_model(sim, 1, pcs=pcs)
    a = run_clans(sim, 'best', mean=mm, freq=None)
    b = run_clans(sim, 'best:mean=pc', mean=mm, freq=None)
    c = run_clans(sim, 'best:mean=pop', mean=mm, freq=None)
    assert a.options['cascade_mean'] == 'pc' and c.options['cascade_mean'] == 'pop'
    sa, sc = a.source.astype(str), c.source.astype(str)
    assert (sa != '').all() and (sc != '').all()
    assert all(x.endswith('[pc]') or x.endswith(',pc]') or x in PC_SOURCES for x in sa)
    assert 'snipar_rel[pc]' in sa and 'glaive[pc]' in sa
    assert not any('[pc]' in x or ',pc]' in x for x in sc)
    assert np.array_equal(sa, b.source.astype(str))
    A, B, C = (np.asarray(x.par_sum, dtype=np.float64) for x in (a, b, c))
    assert np.array_equal(A, B, equal_nan=True) and not np.allclose(A, C)
    # pcs= given (the engine builds the PC mean from them) is a PC run too
    kids = sim['kids']
    _, first = np.unique(sim['clan_of'][kids], return_index=True)
    d = run_clans(sim, 'best', pcs=pcs, freq=None,
                  mean_options=dict(n_pcs=1, unrelated=kids[first]))
    assert d.options['mean_model']['kind'] == 'pc' and d.options['cascade_mean'] == 'pc'
    assert np.allclose(np.asarray(d.par_sum, dtype=np.float64), A, atol=1e-5, equal_nan=True)

    def along(res):
        E, axis = [], []
        for i, r in enumerate(res.individuals):
            cl = sim['clan_of'][r]
            E.append(0.5 * np.asarray(res.par_sum[i], dtype=np.float64)
                     - 0.5 * (sim['truth_m'][cl] + sim['truth_f'][cl]))
            axis.append(1.0 if sim['deme'][r] == 1 else -1.0)
        E = np.array(E)
        f = np.asarray(mm.freq_block(np.array([[1.0, 1.0], [1.0, -1.0]]), slice(None)))
        dirn = 0.5 * (f[0] - f[1])
        return float(np.nanmean(E * np.array(axis)[:, None] * dirn[None, :]) / np.mean(dirn ** 2))
    al_pc, al_pop = along(a), along(c)
    assert al_pop < -0.05 and abs(al_pc) < 0.3 * abs(al_pop), (al_pc, al_pop)


@needs_fork
def test_best_without_pcs_equals_the_population_mean_form():
    """Without a PC mean `best`, `best:mean=pop` and impute's default are the same run;
    `best:mean=pc` needs the PC mean (an error with given frequencies); cascade parameters
    are checked."""
    sim = simulate_clans(4, m=200, n_per=6, miss=0.02)
    a = run_clans(sim, 'best', block_snps=100)
    b = run_clans(sim, 'best:mean=pop', block_snps=100)
    args = dict(targets=sim['kids'], freq=sim['freq'], pos=sim['pos'], chrom=sim['chrom'],
                cm=sim['cm'], ibd=ts.seg_arrays(sim['segs']), per_parent=True, block_snps=100)
    c = fi.impute(sim['G'], sim['graph'], **args)
    for r in (b, c):
        assert np.array_equal(a.source, r.source)
        assert np.array_equal(np.asarray(a.par_sum), np.asarray(r.par_sum), equal_nan=True)
        assert r.options['cascade_mean'] == 'pop'
    assert a.options['cascade_mean'] == 'pop' and a.options['mean_model']['kind'] != 'pc'
    assert raises(ValueError, run_clans, sim, 'best:mean=pc')            # given frequencies
    for bad in ('best:mean=pca', 'best:foo=1', 'best_proband:mean=pop', 'best_proband:tilt=1',
                'best:degree=2'):
        assert raises(ValueError, fi.resolve, bad)
    c = fi.resolve('best:mean=pc')
    assert not c.pcs_on_request and all(
        'pcs' in m.requires for m in c.methods if m.key in ('snipar_rel', 'glaive', 'lin_FS'))


def test_cascade_pc_form_is_not_used_on_an_ensemble():
    """On a FamilyEnsemble the PC forms of glaive and snipar_rel are not defined: `best` under
    a PC mean keeps its population-mean members there, with a note."""
    from falconer.fam_impute._registry import Context

    class _PC:
        kind = 'pc'
    A = fi.FamilyGraph.from_pedigree([3, 3, 3, -1, -1], [4, 4, 4, -1, -1], [0, 1, 2, -1, -1])
    B = fi.FamilyGraph.from_pedigree([3, 3, 3, -1, -1, -1], [4, 4, 5, -1, -1, -1],
                                     [0, 1, 2, -1, -1, -1])
    ens = fi.FamilyGraph.from_ensemble([(A, 7.0), (B, 3.0)])
    notes = []
    c = fi.resolve('best')
    on_ens = c.for_mean(Context(ens, np.arange(3), _PC(), log=notes.append))
    on_ped = c.for_mean(Context(A, np.arange(3), _PC()))
    assert on_ens is c and notes and 'FamilyEnsemble' in notes[0]
    assert on_ped.mean == 'pc' and on_ped.methods[2].label == 'snipar_rel[pc]'


def test_lin_mean_pc():
    """lin_*:mean=pc (label lin_eq2[blup,pc]) asks for the PC mean; in a cascade under a PC mean
    it differs from the population-mean lin_eq2, and with no PCs (the pooled frequency) it
    equals it.  Equal weights take no PC mean."""
    sim, pcs = _deme_sim()
    m = fi.resolve('lin_eq2:mean=pc')
    assert m.label == 'lin_eq2[blup,pc]' and 'pcs' in m.requires
    assert raises(ValueError, fi.resolve, 'lin_eq2:weights=equal,mean=pc')
    assert raises(ValueError, fi.resolve, 'lin_eq2:mean=pca')
    out = {}
    for k in (0, 1):
        mm = _clan_pc_model(sim, k, pcs=pcs if k else None)
        ok = (mm.freq > mm.eps) & (mm.freq < 1 - mm.eps)
        for key in ('lin_eq2', 'lin_eq2:mean=pc'):
            r = run_clans(sim, [key, 'uaf_pc'], mean=mm, freq=None, ibd=None, per_parent=False)
            on = np.char.startswith(r.source.astype(str), 'lin_eq2')
            assert on.any()
            out[k, key] = np.asarray(r.par_sum, dtype=np.float64)[on][:, ok]
    assert np.allclose(out[0, 'lin_eq2'], out[0, 'lin_eq2:mean=pc'], atol=1e-5)
    assert not np.allclose(out[1, 'lin_eq2'], out[1, 'lin_eq2:mean=pc'], atol=1e-3)


def test_snipar_rel_skips_core_when_ibd_given_and_maf_single_scan():
    """Priority 2C: (a) SniparRel skips Snipar._call_core when ibd != 'infer' (segments or None);
    (b) impute(..., min_maf=...) scans genotypes once (reusing _maf_sites frequencies in
    make_mean_model); (c) glaive:decompose=0 + neff=False gives bit-identical par_sum,
    theta_perp, and RDR GRMs vs default glaive + neff=True."""
    from unittest import mock
    from falconer import geno, grm
    from falconer.fam_impute.methods.snipar_rel import SniparRel

    cf = ((2, False, 'gp', 'aunt'), (1, True, 'none', 'aunts2'), (2, False, 'none', 'none'))
    sim = simulate_clans(11, m=120, configs=cf, n_per=4, miss=0.02)
    bed = geno.Bed.from_dosage(sim['G'])

    # (a) SniparRel must not call _call_core when ibd segments are given (or ibd=None)
    with mock.patch.object(SniparRel, '_call_core',
                           side_effect=AssertionError('_call_core must be skipped')):
        r_seg = run_clans(sim, 'snipar_rel', block_snps=50)
        r_none = run_clans(sim, 'snipar_rel', ibd=None, block_snps=50)
    assert np.isfinite(np.asarray(r_seg.target_par_sum)).any()
    assert np.isfinite(np.asarray(r_none.target_par_sum)).any()

    # (b) min_maf scans packed genotypes only once
    orig_called = grm._Geno.called
    n_called = [0]

    def counted(self, *a, **kw):
        n_called[0] += 1
        return orig_called(self, *a, **kw)

    with mock.patch.object(grm._Geno, 'called', counted):
        r_maf = fi.impute(bed, sim['graph'], 'glaive:decompose=0', targets=sim['kids'],
                          min_maf=0.05, neff=False)
    assert n_called[0] == 1, n_called[0]
    assert np.isfinite(np.asarray(r_maf.target_par_sum)).all()

    # (c) glaive:decompose=0 + neff=False is bit-identical to default glaive + neff=True
    r_def = fi.impute(bed, sim['graph'], 'glaive', targets=sim['kids'], neff=True)
    r_fst = fi.impute(bed, sim['graph'], 'glaive:decompose=0', targets=sim['kids'], neff=False)
    assert np.array_equal(np.asarray(r_def.target_par_sum), np.asarray(r_fst.target_par_sum),
                          equal_nan=True)
    assert np.array_equal(r_def.theta_perp, r_fst.theta_perp, equal_nan=True)
    S_def = grm.rdr(bed, **r_def.rdr_args())
    S_fst = grm.rdr(bed, **r_fst.rdr_args())
    for k in range(3):
        assert np.array_equal(S_def.G[k], S_fst.G[k])


if __name__ == '__main__':
    import traceback
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            try:
                f()
                print('ok  ', name)
            except Exception:                                      # noqa: BLE001
                fails += 1
                print('FAIL', name)
                traceback.print_exc()
    sys.exit(1 if fails else 0)
