#!/usr/bin/env python3
"""falconer.fam_impute `snipar_pc` and the proband-level cascade, now `best_proband` (task FI-8;
`best` itself is allele-level since task HB-3: tests/api/test_fam_impute_snipar_rel.py).

Checks: full coverage of a mixed-configuration fixture; mixed probands (snipar SNPs filled by the
next method) marked in `source`; `snipar_pc` with pooled frequencies and backup off equals
`snipar`; the frequencies `snipar_pc` hands to the core (one per row, the latent mate's through
`mate_freqs`, the no-parent families' latent-parent value); the PC mean in `best` reaches only
uaf_pc and af_pc.  Simulated data only (the snipar tests' generator).

    python3 tests/api/test_fam_impute_best.py        (or: pytest tests/api)
"""
import os
import sys
import tempfile
from unittest import mock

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


def fixture(seed=5, m=240, **kw):
    kw = dict(dict(n_sib2=24, n_sib3=8, n_po1=16, n_po2=12, n_trio=8, n_single=8), **kw)
    sim = ts.simulate(seed, n_chr=1, m_chr=m, **kw)
    return sim, ts.make_graph(sim)


def holey_segments(sim, n_fam=8):
    """The true IBD segments with the second segment of each pair of the first `n_fam` sibships
    (families of two or more sibs with no genotyped parent) removed: snipar has no IBD there
    and, without backup, leaves those SNPs NaN."""
    drop_rows = set()
    for f, kd in enumerate(sim['fam_kind']):
        if kd in ('sib2', 'sib3') and len(drop_rows) < 4 * n_fam:
            drop_rows.update(sim['fam_kids'][f])
        if len([1 for g, k in enumerate(sim['fam_kind']) if k in ('sib2', 'sib3')
                and sim['fam_kids'][g][0] in drop_rows]) >= n_fam:
            break
    seen, out = {}, []
    for s in sim['segs']:
        key = (s[0], s[1])
        seen[key] = seen.get(key, 0) + 1
        if s[0] in drop_rows and seen[key] == 2:
            continue
        out.append(s)
    return out


def run(sim, graph, method, segs=None, **kw):
    args = dict(targets=sim['kids'], freq=sim['freq'], pos=sim['pos'], chrom=sim['chrom'],
                cm=sim['cm'], ibd=ts.seg_arrays(sim['segs'] if segs is None else segs))
    args.update(kw)
    return fi.impute(sim['G'], graph, method, **args)


def rows_of(res, mask):
    """par_sum (n_probands, m) of the probands in `mask`."""
    return np.asarray(res.par_sum, dtype=np.float64)[mask]


# ---- 1. full coverage, mixed probands marked ---------------------------------------------------

@needs_fork
def test_best_full_coverage_and_mixed_probands_marked():
    sim, graph = fixture()
    segs = holey_segments(sim)
    kids = sim['kids']
    with tempfile.TemporaryDirectory() as d:
        best = run(sim, graph, 'best_proband', segs, block_snps=70, out=os.path.join(d, 'b'))
        back = fi.read_v1(os.path.join(d, 'b'))
        assert np.array_equal(np.asarray(back.par_sum), np.asarray(best.par_sum), equal_nan=True)
    snp = run(sim, graph, 'snipar', segs, block_snps=70)
    gla = run(sim, graph, 'glaive', segs, block_snps=70)
    S = np.asarray(best.par_sum, dtype=np.float64)
    # full coverage: every proband, every SNP
    assert (best.source != '').all() and np.isfinite(S).all()
    assert best.diagnostics['n_uncovered'] == 0
    kind = np.array([sim['kind'][r] for r in kids])
    # who is what: trios are observed, singles fall to uaf_pop, the rest start with snipar
    base = best.source.astype(str)
    assert (base[kind == 'trio'] == 'observed').all()
    assert (base[kind == 'single'] == 'uaf_pop').all()
    assert all(x.startswith('snipar') for x in base[np.isin(kind, ['sib2', 'sib3', 'po1', 'po2'])])
    # snipar alone has NaN cells exactly where the IBD was removed; those probands are the mixed
    Ssn = np.asarray(snp.par_sum, dtype=np.float64)
    nan_sn = np.isnan(Ssn)
    has_nan = nan_sn.any(axis=1) & (snp.source == 'snipar')
    assert has_nan.sum() >= 8
    mixed = np.array(['+' in x for x in base])
    assert np.array_equal(mixed, has_nan)
    assert (base[mixed] == 'snipar+glaive').all()
    # values: snipar where it has one, glaive's where it does not, never anything else
    ok = (snp.source == 'snipar')
    assert np.allclose(S[ok][~nan_sn[ok]], Ssn[ok][~nan_sn[ok]], atol=1e-5)
    Sg = np.asarray(gla.par_sum, dtype=np.float64)
    assert np.allclose(S[ok][nan_sn[ok]], Sg[ok][nan_sn[ok]], atol=1e-4)
    # the fill count is reported and equals the NaN cells of snipar
    cf = best.diagnostics['cascade_fill']['snipar+glaive']
    n_cells = int(nan_sn[ok].sum())
    assert cf['probands'] == int(mixed.sum())
    # cells are counted once per family target, probands share them
    tgt = best.target
    fam_cells = sum(int(nan_sn[ok][np.flatnonzero(tgt[ok] == t)[0]].sum())
                    for t in np.unique(tgt[ok][has_nan[ok]]))
    assert cf['cells'] == fam_cells and cf['targets'] == np.unique(tgt[mixed]).size
    assert n_cells >= cf['cells']
    # a mixed proband's posterior variance is the SNP average of snipar's (where snipar imputed) and glaive's (the filled
    # SNPs): P = (v + c * P_glaive) / n, with v / n = P_snipar - c / (2 n) (snipar alone counts
    # its NaN cells at the prior 1/2)
    P = best.pcov.tocsr()
    Pd = P.diagonal()
    # and its tau2, theta and theta_perp follow from that average (outbred, unrelated couples)
    assert np.allclose(best.tau2[tgt[mixed]], Pd[tgt[mixed]])
    assert np.allclose(best.theta[tgt[mixed]], 1 - Pd[tgt[mixed]] / 0.5)
    assert np.allclose(best.theta_perp[tgt[mixed]], 1 - Pd[tgt[mixed]] / 0.25)
    assert np.isfinite(Pd[tgt[mixed]]).all()
    Psn, Pgl = snp.pcov.diagonal(), gla.pcov.diagonal()
    nv = snp.m                                     # every SNP is valid (frequencies 0.05..0.95)
    for i in np.flatnonzero(mixed):
        c = int(nan_sn[i].sum())
        want = Psn[snp.target[i]] - 0.5 * c / nv + c / nv * Pgl[gla.target[i]]
        assert abs(Pd[tgt[i]] - want) < 1e-9, (Pd[tgt[i]], want)
    lin_t = tgt[(best.source == 'glaive') | (best.source == 'uaf_pop')]
    assert lin_t.size == 0 or not np.isnan(Pd[lin_t]).any()
    # a BLUP plan without its own pcov (uaf_pop) carries its tau2
    u = tgt[best.source == 'uaf_pop']
    assert u.size and np.allclose(Pd[u], best.tau2[u]) and (Pd[u] > 0).all()
    # and the unmixed snipar probands carry snipar's own variance
    pure = (base == 'snipar')
    assert np.allclose(Pd[tgt[pure]], Psn[snp.target[pure]])
    # status: both parents are marked as in the plain method's result
    assert (best.parent_status[kind == 'trio'] == 0).all()


@needs_fork
def test_one_parent_family_keeps_the_observed_parent():
    """A one-parent family that snipar does not cover (two sibs, no IBD in the run) goes to
    glaive, which conditions on the genotyped parent exactly (status 0 on her side); one child is
    snipar's, with the parent's call and the other parent imputed."""
    sim, graph = fixture(seed=6)
    kids = sim['kids']
    best = run(sim, graph, 'best_proband', ibd=None, block_snps=60)
    kind = np.array([sim['kind'][r] for r in kids])
    S = np.asarray(best.par_sum, dtype=np.float64)
    assert np.isfinite(S).all()
    src = best.source.astype(str)
    assert (src[kind == 'po1'] == 'snipar').all()           # one child: no IBD needed
    assert (src[kind == 'po2'] == 'glaive').all()
    assert (src[np.isin(kind, ['sib2', 'sib3'])] == 'glaive').all()
    assert (best.parent_status[kind == 'po2'][:, 1] == 0).all()     # the father is genotyped
    gla = run(sim, graph, 'glaive', ibd=None, block_snps=60)
    assert np.allclose(S[kind == 'po2'], np.asarray(gla.par_sum)[kind == 'po2'], atol=1e-4)
    # snipar's one-parent value is the parent's call plus the mate's expected genotype
    sn = run(sim, graph, 'snipar', ibd=None, block_snps=60)
    po1 = kind == 'po1'
    assert np.allclose(S[po1], np.asarray(sn.par_sum)[po1], atol=1e-5)


@needs_fork
def test_fills_with_one_column_per_fallback_and_an_uncovered_target():
    """A cascade [snipar, uaf_pop] falls back per proband (sibs have different uaf_pop targets):
    a family's probands get a column each (the first pair is filled in place), unmixed probands
    share snipar's column, and [snipar, glaive] on the same data leaves the lone children
    uncovered (the null target is the last column)."""
    sim, graph = fixture(seed=7)
    segs = holey_segments(sim)
    kids = sim['kids']
    r = run(sim, graph, ['snipar', 'uaf_pop'], segs, block_snps=64)
    snp = run(sim, graph, 'snipar', segs, block_snps=64)
    uaf = run(sim, graph, 'uaf_pop', segs, block_snps=64)
    S, Ssn, Su = (np.asarray(x.par_sum, dtype=np.float64) for x in (r, snp, uaf))
    nan_sn = np.isnan(Ssn)
    cov = snp.source == 'snipar'
    assert np.isfinite(S[cov]).all()
    assert np.allclose(S[cov][~nan_sn[cov]], Ssn[cov][~nan_sn[cov]], atol=1e-5)
    assert np.allclose(S[cov][nan_sn[cov]], Su[cov][nan_sn[cov]], atol=1e-4)
    mixed = np.array(['+' in x for x in r.source.astype(str)])
    assert np.array_equal(mixed, nan_sn.any(axis=1) & cov)
    assert (r.source.astype(str)[mixed] == 'snipar+uaf_pop').all()
    # sibs of one family differ in their fallback, so mixed sibs have separate columns
    for f, kd in enumerate(sim['fam_kind']):
        ks = [np.searchsorted(r.individuals, x) for x in sim['fam_kids'][f]]
        if kd in ('sib2', 'sib3') and mixed[ks].all():
            assert len(set(r.target[ks].tolist())) == len(ks)
        if kd in ('sib2', 'sib3') and not mixed[ks].any():
            assert len(set(r.target[ks].tolist())) == 1
    # uncovered: [snipar, glaive] on lone children
    g2 = run(sim, graph, ['snipar', 'glaive'], segs, block_snps=64)
    kind = np.array([sim['kind'][x] for x in kids])
    un = g2.source == ''
    assert un.sum() >= 1 and (kind[un] == 'single').all()
    assert (g2.target[un] == g2.target_par_sum.shape[0] - 1).all()
    assert np.isnan(np.asarray(g2.par_sum)[un]).all()
    assert np.isfinite(np.asarray(g2.par_sum)[~un]).all()


@needs_fork
def test_best_with_genetic_values_per_parent_and_block_size():
    sim, graph = fixture(seed=8)
    segs = holey_segments(sim)
    m = sim['G'].shape[1]
    B = np.random.default_rng(2).normal(0, 1, (m, 2))
    a = run(sim, graph, 'best_proband', segs, block_snps=50, betas=B, per_parent=True)
    b = run(sim, graph, 'best_proband', segs, block_snps=240, per_parent=True)
    assert np.array_equal(np.asarray(a.par_sum), np.asarray(b.par_sum), equal_nan=True)
    assert np.allclose(a.gv, np.asarray(a.par_sum, dtype=np.float64) @ B, rtol=1e-4, atol=1e-3)
    assert a.target_mother.shape == a.target_par_sum.shape
    # per-parent values are not defined where a fallback filled the sum
    assert np.isnan(a.target_mother[a.target[np.array(['+' in x for x in a.source.astype(str)])]]
                    ).any()


# ---- 2. snipar_pc ---------------------------------------------------------------------------------

def _pc_model(sim, graph, k, pcs=None, seed=3):
    n = sim['G'].shape[0]
    if pcs is None and k:
        pcs = np.random.default_rng(seed).normal(size=(n, k))
    return fi.MeanModel.pc(sim['G'], np.arange(sim['G'].shape[1]), graph, n_pcs=k, pcs=pcs,
                           unrelated=fi.unrelated_rows(graph, n))


@needs_fork
def test_snipar_pc_with_pooled_frequencies_and_no_backup_equals_snipar():
    sim, graph = fixture(seed=9, m=200)
    segs = holey_segments(sim)
    model = _pc_model(sim, graph, 0)
    eps = model.eps
    inside = (model.freq > 2 * eps) & (model.freq < 1 - 2 * eps)
    assert inside.mean() > 0.9
    for phased in (False, True):
        extra = dict(phased=sim['PH']) if phased else {}
        pc = fi.impute(sim['G'], graph, 'snipar_pc:backup=false', targets=sim['kids'], mean=model,
                       pos=sim['pos'], chrom=sim['chrom'], cm=sim['cm'],
                       ibd=ts.seg_arrays(segs), per_parent=True, block_snps=80, **extra)
        sn = fi.impute(sim['G'], graph, 'snipar', targets=sim['kids'], freq=model.freq,
                       pos=sim['pos'], chrom=sim['chrom'], cm=sim['cm'],
                       ibd=ts.seg_arrays(segs), per_parent=True, block_snps=80, **extra)
        cov = sn.source == 'snipar'
        assert cov.sum() > 40 and np.array_equal(pc.source == 'snipar_pc', cov)
        A, B = (np.asarray(x.par_sum, dtype=np.float64)[cov] for x in (pc, sn))
        assert np.isnan(B).any()                                    # the holes are there
        assert np.array_equal(np.isnan(A)[:, inside], np.isnan(B)[:, inside])
        assert np.allclose(A[:, inside], B[:, inside], atol=1e-6, equal_nan=True)
        for x, y in ((pc.target_mother, sn.target_mother), (pc.target_father, sn.target_father)):
            x, y = np.asarray(x)[pc.target[cov]], np.asarray(y)[sn.target[cov]]
            assert np.allclose(x[:, inside], y[:, inside], atol=1e-6, equal_nan=True)
    # backup is on by default for snipar_pc and off for snipar
    pc_b = fi.impute(sim['G'], graph, 'snipar_pc', targets=sim['kids'], mean=model, pos=sim['pos'],
                     chrom=sim['chrom'], cm=sim['cm'], ibd=ts.seg_arrays(segs))
    cb = pc_b.source != ''
    assert cb.sum() > 40 and np.isfinite(np.asarray(pc_b.par_sum, dtype=np.float64)[cb]).all()
    sn_b = fi.impute(sim['G'], graph, 'snipar:backup=true', targets=sim['kids'], freq=model.freq,
                     pos=sim['pos'], chrom=sim['chrom'], cm=sim['cm'], ibd=ts.seg_arrays(segs))
    assert np.allclose(np.asarray(pc_b.par_sum)[cb][:, inside],
                       np.asarray(sn_b.par_sum)[cb][:, inside], atol=1e-6, equal_nan=True)
    assert fi.resolve('snipar_pc').options['backup'] is True
    assert fi.resolve('snipar').options['backup'] is False
    assert raises(ValueError, fi.resolve, 'snipar_pc:mate_freqs=1')


@needs_fork
def test_snipar_pc_hands_the_pc_frequencies_to_the_core():
    """Capture the arrays reaching `impute_arrays`: every row's own frequency, the latent mate's
    frequency in `mate_freqs` at the genotyped parent's row, and in a family without a
    genotyped parent the latent parents' value for all its children."""
    from snipar.imputation import arrays as sarr
    sim, graph = fixture(seed=10, m=60)
    model = _pc_model(sim, graph, 2, seed=4)
    seen = []
    real = sarr.impute_arrays

    def spy(gts, iid, father, mother, ibd, pos, **kw):
        seen.append((iid, father, mother, kw))
        return real(gts, iid, father, mother, ibd, pos, **kw)

    with mock.patch.object(sarr, 'impute_arrays', spy):
        fi.impute(sim['G'], graph, 'snipar_pc', targets=sim['kids'], mean=model, pos=sim['pos'],
                  chrom=sim['chrom'], cm=sim['cm'], ibd=ts.seg_arrays(sim['segs']),
                  block_snps=60)
    assert len(seen) == 1
    iid, father, mother, kw = seen[0]
    freqs, mate = kw['freqs'], kw['mate_freqs']
    rows = np.array([int(x[1:]) for x in iid])                     # labels 'r<row>'
    pos = slice(0, 60)
    own = model.freq_block(model.row_design(rows), pos)
    nd = model.node_design()
    cp = graph.couples()
    nodes = graph.node_of(rows)
    n_one = n_nop = 0
    for k, r in enumerate(rows):
        nd_k = nodes[k]
        pa_m, pa_f = mother[k], father[k]
        if pa_m == '0' and pa_f == '0':                            # a genotyped parent row
            continue
        couple = graph.parents_of(np.array([r])).couple[0]
        m_node, f_node = cp.mother[couple], cp.father[couple]
        if pa_m.startswith('~') and pa_f.startswith('~'):         # no genotyped parent
            want = 0.5 * (model.freq_block(nd[[m_node]], pos) + model.freq_block(nd[[f_node]], pos))
            assert np.allclose(freqs[k], want[0], atol=1e-12)
            n_nop += 1
        else:                                                       # one-parent family
            assert np.allclose(freqs[k], own[k], atol=1e-12)
            par = int(pa_m[1:]) if not pa_m.startswith('~') else int(pa_f[1:])
            mate_node = f_node if not pa_m.startswith('~') else m_node
            pl = int(np.flatnonzero(rows == par)[0])
            assert np.allclose(mate[pl], model.freq_block(nd[[mate_node]], pos)[0], atol=1e-12)
            n_one += 1
    assert n_nop > 10 and n_one > 10
    assert np.isnan(mate[~np.isin(np.arange(len(rows)), [
        int(np.flatnonzero(rows == int(x[1:]))[0]) for x in set(mother) | set(father)
        if x not in ('0',) and not x.startswith('~')])]).all()
    # the model's own mate_design agrees with the family's mate for single-child parents
    md = model.mate_design(graph, rows)
    ok = ~np.isnan(md[:, 0])
    assert ok.sum() > 0
    assert np.allclose(model.freq_block(md[ok], pos), mate[ok], atol=1e-12, equal_nan=True)


@needs_fork
def test_snipar_pc_needs_the_pc_mean_and_builds_it():
    sim, graph = fixture(seed=11, m=80)
    r = fi.impute(sim['G'], graph, 'snipar_pc', targets=sim['kids'], pos=sim['pos'],
                  chrom=sim['chrom'], cm=sim['cm'], ibd=ts.seg_arrays(sim['segs']),
                  mean_options=dict(n_pcs=1))
    assert r.options['mean_model']['kind'] == 'pc'
    assert np.isfinite(np.asarray(r.par_sum, dtype=np.float64)[r.source != '']).all()
    assert raises(ValueError, fi.impute, sim['G'], graph, 'snipar_pc', targets=sim['kids'],
                  freq=sim['freq'], pos=sim['pos'], chrom=sim['chrom'], cm=sim['cm'],
                  ibd=ts.seg_arrays(sim['segs']))


# ---- 3. the PC mean inside best ----------------------------------------------------------------

@needs_fork
def test_best_uses_the_pc_mean_only_when_asked_and_only_for_the_fallbacks():
    sim, graph = fixture(seed=12, m=120)
    segs = holey_segments(sim)
    kids = sim['kids']
    kind = np.array([sim['kind'][r] for r in kids])
    plain = run(sim, graph, 'best_proband', segs, freq=None, block_snps=50)
    assert plain.options['mean_model']['kind'] == 'pop'
    assert (plain.source.astype(str)[kind == 'single'] == 'uaf_pop').all()
    pcs = np.random.default_rng(6).normal(size=(sim['G'].shape[0], 2))
    model = fi.MeanModel.pc(sim['G'], np.arange(120), graph, pcs=pcs, n_pcs=2,
                            unrelated=fi.unrelated_rows(graph, sim['G'].shape[0]))
    for kw in (dict(pcs=pcs, mean_options=dict(n_pcs=2)), dict(mean=model)):
        r = run(sim, graph, 'best_proband', segs, freq=None, block_snps=50, **kw)
        assert r.options['mean_model']['kind'] == 'pc'
        src = r.source.astype(str)
        assert (src[kind == 'single'] == 'uaf_pc').all()
        assert (src[kind == 'trio'] == 'observed').all()
        assert np.isfinite(np.asarray(r.par_sum, dtype=np.float64)).all()
    # the population-mean methods see the model's pooled frequency: glaive inside best equals
    # glaive on those frequencies
    pooled = run(sim, graph, 'glaive', segs, freq=model.freq, block_snps=50)
    sn = run(sim, graph, 'snipar', segs, freq=model.freq, block_snps=50)
    assert np.allclose(np.asarray(r.par_sum)[src == 'snipar'],
                       np.asarray(sn.par_sum)[src == 'snipar'], atol=1e-5)
    gl = np.asarray(pooled.par_sum, dtype=np.float64)
    mixed = np.array(['+' in x for x in src])
    assert mixed.any()
    snc = np.isnan(np.asarray(sn.par_sum, dtype=np.float64))
    assert np.allclose(np.asarray(r.par_sum, dtype=np.float64)[mixed][snc[mixed]],
                       gl[mixed][snc[mixed]], atol=1e-4)
    # uaf_pc, the lone children, differs from uaf_pop on the pooled mean (the ancestry enters)
    up = fi.impute(sim['G'], graph, 'uaf_pop', targets=kids, freq=model.freq)
    lone = kind == 'single'
    assert not np.allclose(np.asarray(r.par_sum)[lone], np.asarray(up.par_sum)[lone], atol=1e-3)


@needs_fork
def test_best_packed_input_with_the_pc_mean_uses_the_kernel_for_the_pooled_group():
    """Packed genotypes, PC mean present: the population-mean methods (glaive here, for the
    mixed probands) run through the fused kernel, uaf_pc through the PC hook, and the values equal
    the dense run's."""
    from falconer import fam_impute as fi_
    from falconer.fam_impute import _kernel
    from falconer.geno import Bed
    sim, graph = fixture(seed=14, m=100)
    segs = holey_segments(sim)
    pcs = np.random.default_rng(7).normal(size=(sim['G'].shape[0], 2))
    kw = dict(freq=None, pcs=pcs, mean_options=dict(n_pcs=2), block_snps=40)
    dense = run(sim, graph, 'best_proband', segs, **kw)
    calls = []
    real = _kernel.Fused.apply

    def spy(self, *a, **k):
        calls.append(self.mode)
        return real(self, *a, **k)

    packed = Bed.from_dosage(sim['G'])
    with mock.patch.object(_kernel.Fused, 'apply', spy):
        r = fi_.impute(packed, graph, 'best_proband', targets=sim['kids'], pos=sim['pos'],
                       chrom=sim['chrom'], cm=sim['cm'], ibd=ts.seg_arrays(segs), **kw)
    assert len(calls) > 0 and set(calls) <= {'centered'}
    assert np.array_equal(r.source, dense.source)
    assert np.allclose(np.asarray(r.par_sum, dtype=np.float64),
                       np.asarray(dense.par_sum, dtype=np.float64), atol=1e-4)


def test_best_on_structure_graphs_expected_and_realized():
    """`best` on a pedImpute-style `from_structure` graph: glaive and the lin methods go through
    the structure plans, expected kinship equals the pedigree graph's run, realized kinship runs
    end to end (every proband covered), with and without the PC mean."""
    import test_fam_impute_structure as tst
    mo, fa, sex, row = tst.local_pedigree(11, n0=30, n_gen=4)
    mo, fa, sex, row, nodes = tst.genotype_subset(mo, fa, sex, row, 3, 0.75, 0.1)
    fam, sg, fs = tst.both_graphs(mo, fa, sex, row, nodes)
    rng = np.random.default_rng(1)
    p = rng.uniform(0.1, 0.9, 60)
    X = tst.gene_drop(fam, p, rng)
    G = np.empty((nodes.size, p.size))
    G[fam.row[fam.row >= 0]] = X[fam.row >= 0]
    G[rng.random(G.shape) < 0.02] = np.nan
    rows = np.arange(nodes.size)
    nd = fam.row_node[rows]
    targets = rows[(fam.mother[nd] >= 0) & (fam.father[nd] >= 0)]
    r1 = fi.impute(G, fam, 'best', targets=targets, freq=p, block_snps=25)
    r2 = fi.impute(G, sg, 'best', targets=targets, freq=p, block_snps=25)
    assert (r1.source != '').all() and (r2.source != '').all()
    assert np.array_equal(r1.source, r2.source)
    # the pedigree gets snipar_rel's exact prior (default), the structure graph (moment tables)
    # the Gaussian one: close, not equal
    a1, a2 = np.asarray(r1.par_sum, float), np.asarray(r2.par_sum, float)
    assert np.nanmean(np.abs(a1 - a2)) < 0.15 and np.corrcoef(a1.ravel(), a2.ravel())[0, 1] > 0.98
    assert np.isfinite(np.asarray(r2.par_sum, float)).all()
    Z = np.where(np.isnan(G), 2 * p, G)
    Z = (Z - 2 * p) / np.sqrt(2 * p * (1 - p))
    grm = Z @ Z.T / p.size
    s2 = fi.FamilyGraph.from_structure(fs, realized=0.25 * (grm + grm.T))
    r3 = fi.impute(G, s2, 'best', targets=targets, freq=p, kinship='realized', block_snps=25)
    assert r3.options['kinship'] == 'realized' and (r3.source != '').all()
    assert np.isfinite(np.asarray(r3.par_sum, float)).all()
    # with the PC mean: best runs its PC form (D-0115), the lone probands use uaf_pc
    pcs = np.random.default_rng(2).normal(size=(nodes.size, 2))
    r4 = fi.impute(G, s2, 'best', targets=targets, pcs=pcs,
                   mean_options=dict(n_pcs=2, unrelated=rows[::2]),
                   kinship='realized', block_snps=25)
    assert r4.options['mean_model']['kind'] == 'pc' and (r4.source != '').all()
    assert r4.options['cascade_mean'] == 'pc'
    assert np.isfinite(np.asarray(r4.par_sum, float)).all()


def test_best_proband_is_registered_with_h2ests_order():
    keys = {m['key']: m for m in fi.methods()}
    assert keys['best_proband']['kind'] == 'cascade' and keys['best']['kind'] == 'cascade'
    assert keys['best_proband']['members'] == ['observed', 'snipar', 'glaive', 'lin_FS', 'lin_eq2',
                                               'lin_eq3', 'lin_eq4', 'uaf_pc', 'uaf_pop', 'af_pc',
                                               'af_pop']
    # best is the same list with snipar_rel in snipar's slot (allele-level, D-0062), led by
    # transmission (D-0167)
    assert keys['best']['members'] == ['observed', 'transmission:require_relative=true'] + [
        'snipar_rel' if k == 'snipar' else k for k in keys['best_proband']['members'][1:]]
    assert 'snipar_pc' in keys and 'snipar_rel' in keys
    for key in ('best', 'best_proband'):
        c = fi.resolve(key)
        assert [m.key for m in c.methods] == [k.split(':')[0] for k in keys[key]['members']]
        assert c.key == key and c.pcs_on_request


def test_best_without_the_fork_skips_snipar_with_a_note():
    sim, graph = fixture(seed=13, m=40)
    with mock.patch.dict(sys.modules, {'snipar.imputation.arrays': None}):
        r = fi.impute(sim['G'], graph, 'best', targets=sim['kids'], freq=sim['freq'])
    src = r.source.astype(str)
    assert (src != '').all() and not any(x.startswith('snipar') for x in src)
    assert any('snipar' in x and 'skipped' in x for x in r.messages)
    assert np.isfinite(np.asarray(r.par_sum, dtype=np.float64)).all()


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
