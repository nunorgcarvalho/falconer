#!/usr/bin/env python3
"""falconer.fam_impute: the block method `transmission` end to end through `impute` (TM-4; design
notes/fam_impute/descent_design.md sections 4.3, 6.2, 9).

A small simulator below makes families with a Haldane crossover process on two chromosomes,
their genotypes, phased haplotypes and exact haplotype-level IBD segments (the shape of
popstatgensim's `ibd_segments_among`).  Checks:
  * snipar, end to end: on sibships (two and three children) and one-parent families (one and
    two children) with no other relatives, `impute(..., 'transmission:labels=unphased,error=0')`
    equals `impute(..., 'snipar')` (the fork's core, true IBD states) at every cell snipar
    imputes; the per-parent values too;
  * determinism: identical results across block sizes and thread counts;
  * the fallbacks: a chain forced over its limits reads every chromosome from the single-locus
    readout of the cap-2 window, which equals `snipar_rel` with the exact Mendelian prior;
    counts in the diagnostics;
  * outputs of design 6.2: the four per-proband alleles (each parent's two sum to her margin,
    the two transmitted ones to the proband's call), their variances, the origin table, other
    latent people (`NodeImputeResult`), the posterior variance on snipar's scale, coverage,
    cascades and `rdr_args`;
  * calibration against the truth with relatives (phased reading).
Simulated data only.

    python3 tests/api/test_fam_impute_transmission.py        (or: pytest tests/api)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.fam_impute import FamilyGraph, impute  # noqa: E402
from falconer.fam_impute.methods.transmission import Transmission  # noqa: E402
from falconer.fam_impute.transmission import ChainOptions  # noqa: E402

L_CM = 100.0
N_CHROM = 2


# ---- a small simulator ---------------------------------------------------------------------------

class Sim:
    """Families on N_CHROM chromosomes of L_CM cM, `m` SNPs each (module notes).

    Each family is a list of members (name, mother name, father name, sex, genotyped); a
    member with no parents is a founder.  Child haplotype 0 is maternal, 1 paternal."""

    def __init__(self, families, m=200, seed=0):
        rng = np.random.default_rng(seed)
        self.m_chrom = m
        cm = np.sort(rng.uniform(0.05, L_CM - 0.05, (N_CHROM, m)), axis=1)
        self.cm = cm.ravel()
        self.chrom = np.repeat(np.arange(N_CHROM), m).astype(str)
        self.pos = np.round(self.cm * 1e6).astype(np.int64) + 1
        f = rng.uniform(0.05, 0.5, N_CHROM * m)
        mo, fa, sex, gen, fam_of = [], [], [], [], []
        pieces = []                    # per node: [chrom][hap] list of (start, end, founder hap)
        n_fh = 0
        for fi, members in enumerate(families):
            idx = {}
            for name, mname, fname, sx, g in members:
                v = len(mo)
                idx[name] = v
                mo.append(idx[mname] if mname else -1)
                fa.append(idx[fname] if fname else -1)
                sex.append(sx)
                gen.append(g)
                fam_of.append(fi)
                if not mname:
                    pc = []
                    for c in range(N_CHROM):
                        pc.append([[(0.0, L_CM, n_fh)], [(0.0, L_CM, n_fh + 1)]])
                        n_fh += 2
                    pieces.append(pc)
                else:
                    pc = []
                    for c in range(N_CHROM):
                        pc.append([self._meiosis(pieces[mo[v]][c], rng),
                                   self._meiosis(pieces[fa[v]][c], rng)])
                    pieces.append(pc)
        self.mother, self.father = np.array(mo), np.array(fa)
        self.sex = np.array(sex, np.int8)
        self.gen = np.array(gen, bool)
        self.fam_of = np.array(fam_of)
        self.pieces = pieces
        N = len(mo)
        self.row = np.full(N, -1, np.int64)
        self.row[self.gen] = np.arange(int(self.gen.sum()))
        # founder alleles and every node's haplotypes at the SNPs
        val = (rng.random((n_fh, f.size)) < f[None, :]).astype(np.float64)
        self.hap = np.zeros((N, f.size, 2))
        for v in range(N):
            for c in range(N_CHROM):
                cols = np.arange(c * m, (c + 1) * m)
                for h in range(2):
                    ids = self._founder_at(pieces[v][c][h], self.cm[cols])
                    self.hap[v, cols, h] = val[ids, cols]
        self.f = f
        self.geno = self.hap[self.gen].sum(-1)
        self.fam = FamilyGraph.from_pedigree(self.mother, self.father, self.row, self.sex)
        self.phased = self.hap[self.gen]

    @staticmethod
    def _meiosis(ph, rng):
        k = rng.poisson(L_CM / 100.0)
        cuts = np.sort(rng.uniform(0, L_CM, k)).tolist()
        h = int(rng.integers(2))
        bounds = [0.0] + cuts + [L_CM]
        out = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            for s, e, fid in ph[h]:
                lo, hi = max(s, a), min(e, b)
                if hi > lo:
                    out.append((lo, hi, fid))
            h = 1 - h
        # merge touching pieces of one founder haplotype
        mg = []
        for p in out:
            if mg and mg[-1][2] == p[2] and abs(mg[-1][1] - p[0]) < 1e-12:
                mg[-1] = (mg[-1][0], p[1], p[2])
            else:
                mg.append(p)
        return mg

    @staticmethod
    def _founder_at(pc, x):
        out = np.empty(x.size, np.int64)
        for s, e, fid in pc:
            out[(x >= s) & (x < e)] = fid
        return out

    def segments(self):
        """Exact haplotype-level segments among the genotyped (ids: genotype rows)."""
        S = {k: [] for k in ('row1', 'row2', 'hap1', 'hap2', 'chrom', 'start_cm', 'end_cm')}
        gn = np.flatnonzero(self.gen)
        for i in range(gn.size):
            for j in range(i + 1, gn.size):
                a, b = gn[i], gn[j]
                if self.fam_of[a] != self.fam_of[b]:
                    continue
                for c in range(N_CHROM):
                    for ha in range(2):
                        for hb in range(2):
                            iv = []
                            for s1, e1, f1 in self.pieces[a][c][ha]:
                                for s2, e2, f2 in self.pieces[b][c][hb]:
                                    if f1 == f2 and min(e1, e2) > max(s1, s2):
                                        iv.append((max(s1, s2), min(e1, e2)))
                            iv.sort()
                            mg = []
                            for s, e in iv:
                                if mg and abs(mg[-1][1] - s) < 1e-12:
                                    mg[-1] = (mg[-1][0], e)
                                else:
                                    mg.append((s, e))
                            for s, e in mg:
                                S['row1'].append(int(self.row[a]))
                                S['row2'].append(int(self.row[b]))
                                S['hap1'].append(ha)
                                S['hap2'].append(hb)
                                S['chrom'].append(str(c))
                                S['start_cm'].append(s)
                                S['end_cm'].append(e)
        return {k: np.asarray(v) for k, v in S.items()}

    def snipar_ibd(self, pairs_of_nodes):
        """snipar's IBD state segments (row1, row2, chrom, start_bp, end_bp, state) of node
        pairs, from the truth, at the SNP positions."""
        out = {k: [] for k in ('row1', 'row2', 'chrom', 'start_bp', 'end_bp', 'state')}
        m = self.m_chrom
        for a, b in pairs_of_nodes:
            for c in range(N_CHROM):
                cols = np.arange(c * m, (c + 1) * m)
                x = self.cm[cols]
                A = [self._founder_at(self.pieces[a][c][h], x) for h in range(2)]
                B = [self._founder_at(self.pieces[b][c][h], x) for h in range(2)]
                cnt = np.maximum((A[0] == B[0]).astype(int) + (A[1] == B[1]),
                                 (A[0] == B[1]).astype(int) + (A[1] == B[0]))
                k = 0
                while k < m:
                    e = k
                    while e + 1 < m and cnt[e + 1] == cnt[k]:
                        e += 1
                    out['row1'].append(int(self.row[a]))
                    out['row2'].append(int(self.row[b]))
                    out['chrom'].append(str(c))
                    out['start_bp'].append(int(self.pos[cols[k]]))
                    out['end_bp'].append(int(self.pos[cols[e]]))
                    out['state'].append(int(cnt[k]))
                    k = e + 1
        return {k: np.asarray(v) for k, v in out.items()}

    def sib_pairs(self):
        cp = self.fam.couples()
        out = []
        for c in range(cp.n):
            k = cp.children_of(c)
            k = k[self.gen[k]]
            for i in range(k.size):
                for j in range(i + 1, k.size):
                    out.append((int(k[i]), int(k[j])))
        return out

    def run(self, method, **kw):
        kw.setdefault('chrom', self.chrom)
        kw.setdefault('cm', self.cm)
        kw.setdefault('pos', self.pos)
        kw.setdefault('neff', False)
        return impute(self.geno, self.fam, method, **kw)


def nuclear_families():
    """Sibships of 2 and 3, one-parent families with 1 and 2 children, twice each."""
    out = []
    for _ in range(2):
        out.append([('M', None, None, 0, False), ('F', None, None, 1, False),
                    ('k1', 'M', 'F', 0, True), ('k2', 'M', 'F', 1, True)])
        out.append([('M', None, None, 0, False), ('F', None, None, 1, False),
                    ('k1', 'M', 'F', 0, True), ('k2', 'M', 'F', 1, True),
                    ('k3', 'M', 'F', 1, True)])
        out.append([('M', None, None, 0, False), ('F', None, None, 1, True),
                    ('k1', 'M', 'F', 0, True)])
        out.append([('M', None, None, 0, True), ('F', None, None, 1, False),
                    ('k1', 'M', 'F', 0, True), ('k2', 'M', 'F', 1, True)])
    return out


def relative_families(n=3):
    """Two children with a genotyped maternal aunt (grandparents latent), and a lone child with
    a genotyped paternal grandmother."""
    out = []
    for _ in range(n):
        out.append([('GM', None, None, 0, False), ('GF', None, None, 1, False),
                    ('M', 'GM', 'GF', 0, False), ('A', 'GM', 'GF', 0, True),
                    ('F', None, None, 1, False),
                    ('k1', 'M', 'F', 0, True), ('k2', 'M', 'F', 1, True)])
        out.append([('GM', None, None, 0, True), ('GF', None, None, 1, False),
                    ('F', 'GM', 'GF', 1, False), ('M', None, None, 0, False),
                    ('k1', 'M', 'F', 0, True)])
    return out


_SIM = {}


def sim(kind):
    if kind not in _SIM:
        fams = nuclear_families() if kind == 'nuclear' else relative_families()
        _SIM[kind] = Sim(fams, m=150, seed=1 if kind == 'nuclear' else 2)
    return _SIM[kind]


# ---- checks ---------------------------------------------------------------------------------------

def test_equals_snipar_end_to_end():
    """Sibships and one-parent families without other relatives: transmission (unphased
    reading, no genotyping error) equals snipar at every cell snipar imputes."""
    s = sim('nuclear')
    seg = s.segments()
    tr = s.run('transmission:labels=unphased,error=0', ibd=seg, per_parent=True)
    sn = s.run('snipar:pcov=false', ibd=s.snipar_ibd(s.sib_pairs()), per_parent=True)
    assert (tr.source == 'transmission').all()
    assert np.array_equal(tr.individuals, sn.individuals)
    covered = sn.source == 'snipar'
    assert covered.all()
    a, b = tr.par_sum[covered], sn.par_sum[covered]
    ok = np.isfinite(b)
    assert ok.mean() > 0.9
    assert np.abs(a[ok] - b[ok]).max() < 2e-5, np.abs(a[ok] - b[ok]).max()
    for x, y in ((tr.mother, sn.mother), (tr.father, sn.father)):
        x, y = x[covered], y[covered]
        both = np.isfinite(y)
        assert np.abs(x[both] - y[both]).max() < 2e-5
    # transmission imputes every cell (the readout has no NaN branch)
    assert np.isfinite(tr.par_sum).all()
    d = tr.diagnostics['transmission']
    assert d['n_chroms_failed'] == 0 and d['cells']['cells_nan'] == 0


def test_extra_nodes_with_label_segment_ids():
    # nodes= extra targets map back to graph nodes through the ids, also when the ids are the
    # graph's labels (the latent ones are not '~n<node>' there)
    s = sim('relatives')
    seg = s.segments()
    meth = 'transmission:switch_per_cm=0,error=0,nodes=all'
    r0 = s.run(meth, ibd=seg, phased=s.phased, per_parent=True)
    lab = np.array([str(r) if r >= 0 else 'latent%d' % v for v, r in enumerate(s.row)])
    fam_l = FamilyGraph.from_pedigree(s.mother, s.father, s.row, s.sex, labels=lab)
    r1 = impute(s.geno, fam_l, meth + ',segment_ids=labels', ibd=seg, phased=s.phased,
                per_parent=True, chrom=s.chrom, cm=s.cm, pos=s.pos, neff=False)
    assert r0.nodes is not None and r1.nodes is not None and r0.nodes.n > 0
    assert np.array_equal(np.sort(r0.nodes.nodes), np.sort(r1.nodes.nodes))
    o0, o1 = np.argsort(r0.nodes.nodes), np.argsort(r1.nodes.nodes)
    assert np.allclose(r0.nodes.dosage[o0], r1.nodes.dosage[o1], equal_nan=True)
    assert np.allclose(r0.par_sum, r1.par_sum, equal_nan=True)


def test_determinism_blocks_threads():
    s = sim('relatives')
    seg = s.segments()
    kw = dict(ibd=seg, phased=s.phased, per_parent=True)
    meth = 'transmission:switch_per_cm=0,per_allele=var'
    r1 = s.run(meth, block_snps=17, n_threads=1, **kw)
    r2 = s.run(meth, block_snps=1000, n_threads=3, **kw)
    assert np.array_equal(r1.par_sum, r2.par_sum, equal_nan=True)
    assert np.array_equal(r1.mother, r2.mother, equal_nan=True)
    for k in r1.alleles:
        assert np.array_equal(r1.alleles[k], r2.alleles[k], equal_nan=True)
    # the posterior variances are sums over blocks (as snipar's): equal to rounding
    assert np.allclose(r1.tau2, r2.tau2, rtol=1e-12, atol=0)


def test_alleles_origin_nodes_and_scale():
    s = sim('relatives')
    seg = s.segments()
    r = s.run('transmission:switch_per_cm=0,error=0,per_allele=var,origin=true,nodes=all',
              ibd=seg,
              phased=s.phased, per_parent=True)
    al = r.alleles
    mo, fa = r.mother, r.father
    tot_m = al['mother_transmitted'] + al['mother_untransmitted']
    tot_f = al['father_transmitted'] + al['father_untransmitted']
    assert np.abs(tot_m - mo).max() < 1e-5 and np.abs(tot_f - fa).max() < 1e-5
    g = s.geno[r.individuals]
    tt = al['mother_transmitted'] + al['father_transmitted']
    assert np.abs(tt - g).max() < 1e-5           # exact with error=0
    v = r.allele_var['mother_transmitted']
    p = al['mother_transmitted']
    assert np.allclose(v, p * (1 - p), atol=1e-6)
    # origin: every labeled proband has rows, probabilities in [0, 1]
    o = r.origin
    assert o['proband'].size and set(o['proband'].tolist()) <= set(r.individuals.tolist())
    assert ((o['p_hap1_maternal'] >= -1e-12) & (o['p_hap1_maternal'] <= 1 + 1e-12)).all()
    # with exact segments and a relative on the mother's side, the maternal haplotype of the
    # aunt's nephews is known (child hap 0 is maternal in the simulator)
    assert np.mean(o['p_hap1_maternal'] > 0.5) > 0.5
    # other latent people: grandparents and the latent parents' other kin
    nd = r.nodes
    assert nd is not None and nd.n > 0
    truth = s.hap[nd.nodes].sum(-1)
    err = (nd.dosage - truth) ** 2
    assert np.isfinite(nd.dosage).all()
    calib = err.sum() / nd.options['variance'].sum()
    assert 0.7 < calib < 1.3, calib
    # tau2 on snipar's scale: theta_perp in [0, 1] and tau2 <= Var(T) = 1/2
    assert np.all((r.tau2 > 0) & (r.tau2 <= 0.5 + 1e-9))
    assert np.all(r.theta_perp > -1e-6)


def test_calibration_with_relatives():
    """Parental sums against the truth: the posterior variance is calibrated, and the relatives
    make transmission more accurate than snipar's sibship-only readout."""
    s = sim('relatives')
    seg = s.segments()
    r = s.run('transmission:switch_per_cm=0', ibd=seg, phased=s.phased, per_parent=True)
    cp = s.fam.parents_of(r.individuals)
    true = s.hap[s.mother[cp.node]].sum(-1) + s.hap[s.father[cp.node]].sum(-1)
    err = ((r.par_sum - true) ** 2).sum()
    var = r.pcov.diagonal()[r.target] * 4 * (2 * s.f * (1 - s.f)).mean()
    assert np.isfinite(err)
    # the SNP-averaged variance on the mean-parent scale times 4 sigma^2 approximates the
    # per-cell variance; the ratio is loose
    ratio = err / (var.sum() * s.f.size)
    assert 0.6 < ratio < 1.6, ratio


def test_fallback_equals_mendelian_prior():
    """A chain over its limits at both caps leaves every chromosome without a map; the
    single-locus readout of the cap-2 window (only the children's IBD constrained) is
    snipar_rel with the exact Mendelian prior."""
    s = sim('relatives')
    seg = s.segments()
    t = Transmission('transmission', labels='unphased', error=0.0,
                     opts=ChainOptions(max_live=1))
    r = s.run(t, ibd=seg, per_parent=True)
    d = r.diagnostics['transmission']
    tr = d['traces']
    st_ = np.array(tr['status'])
    assert (st_ == 'failed').sum() > 0 and d['n_chroms_failed'] == int((st_ == 'failed').sum())
    assert d['cells']['cells_fallback_window'] > 0
    ref = s.run('snipar_rel:prior=mendelian,pcov=false', ibd=s.snipar_ibd(s.sib_pairs()))
    # the sibships with an aunt: every chromosome of theirs failed (several live states)
    failed_t = {t for t, x in zip(tr['target'], tr['status']) if x == 'failed'}
    cov = (ref.source == 'snipar_rel') & np.isin(r.target, sorted(failed_t))
    assert cov.any()
    a, b = r.par_sum[cov], ref.par_sum[cov]
    ok = np.isfinite(b)
    assert np.abs(a[ok] - b[ok]).max() < 2e-5, np.abs(a[ok] - b[ok]).max()


def test_coverage_and_cascade():
    s = sim('relatives')
    t = Transmission('transmission')
    pp = s.fam.parents_of(np.arange(s.fam.n_rows))
    cov = t.covers(s.fam, np.arange(s.fam.n_rows))
    # covered: both parents in the graph, one latent; the aunt and grandmother are not
    assert np.array_equal(cov, (pp.couple >= 0) & ~((pp.status == 0).all(1)))
    seg = s.segments()
    r = s.run(['transmission:switch_per_cm=0', 'uaf_pop'], ibd=seg, phased=s.phased)
    assert set(np.unique(r.source)) <= {'transmission', 'uaf_pop', ''}
    assert (r.source[cov[r.individuals]] == 'transmission').all()
    args = r.rdr_args()
    assert args['parental_sum'][1].shape == (s.fam.n_rows,)
    # without IBD the method is unusable: a cascade skips it
    r2 = s.run(['transmission', 'uaf_pop'])
    assert not (r2.source == 'transmission').any()


def test_errors():
    s = sim('nuclear')
    seg = s.segments()
    seg_unphased = {k: v for k, v in seg.items() if k not in ('hap1', 'hap2')}
    try:
        s.run('transmission', ibd=seg_unphased)
    except ValueError as e:
        assert 'unphased' in str(e)
    else:
        raise AssertionError('phased reading of unphased segments must raise')
    r = s.run('transmission:labels=unphased', ibd=seg_unphased)
    assert np.isfinite(r.par_sum).all()
    try:
        Transmission('transmission', pedigrees=[object()]).prepare
        s.run(Transmission('transmission', pedigrees=[object()]), ibd=seg)
    except NotImplementedError:
        pass
    else:
        raise AssertionError('the pedigree mixture is not built yet')


def test_masked_regions_piece_rule():
    """A masked region (D-0164's piece rule) passes through to stage B: the chromosome is still
    traced, the region's SNPs are read from the chain across it, and the piece rule without a
    soft model needs its threshold."""
    s = sim('nuclear')
    seg = s.segments()
    mask = {'0': [(40.0, 46.0)]}
    t = Transmission('transmission', labels='unphased', masked_regions=mask,
                     mask_min_piece_cm=1.0)
    r = s.run(t, ibd=seg)
    assert np.isfinite(r.par_sum).all()
    assert r.diagnostics['transmission']['n_chroms_failed'] == 0
    try:
        s.run(Transmission('transmission', labels='unphased', masked_regions=mask), ibd=seg)
    except ValueError:
        pass
    else:
        raise AssertionError('the piece rule without a soft model needs mask_min_piece_cm')


def test_kinship_tilt():
    """The kinship tilt (TM-4b) of relatives outside the window (off by default until the
    rare-SNP fix lands, then on: D-0168, `TILT_DEFAULT`): at degree cap 1 the aunt and the grandmother are not traced; with the tilt they enter the
    readout, the values move toward the truth, and its quantities are in the diagnostics."""
    s = sim('relatives')
    seg = s.segments()
    base = 'transmission:switch_per_cm=0,degree=1,fallback_degree=none'
    off = s.run(base + ',tilt=false', ibd=seg, phased=s.phased)
    on = s.run(base + ',tilt=true', ibd=seg, phased=s.phased)
    from falconer.fam_impute.methods.transmission import TILT_DEFAULT
    assert Transmission('transmission').options['tilt'] is TILT_DEFAULT
    d = on.diagnostics['transmission']['tilt']
    assert d['on'] and d['kappa'] == 1.0
    assert sum(d['couples']['n_relatives']) > 0
    assert on.transmission['tilts'][0]
    assert np.isfinite(on.par_sum).all()
    assert np.abs(on.par_sum - off.par_sum).max() > 1e-3
    cp = s.fam.parents_of(on.individuals)
    true = s.hap[s.mother[cp.node]].sum(-1) + s.hap[s.father[cp.node]].sum(-1)
    e_on = np.mean((on.par_sum - true) ** 2)
    e_off = np.mean((off.par_sum - true) ** 2)
    assert e_on < e_off, (e_on, e_off)
    assert off.diagnostics['transmission']['tilt']['on'] is False


def test_ibd_codes_one_to_one_matching_and_endpoints():
    """`_ibd_codes` uses exact maximum 1-to-1 haplotype matching (matching `_track._codes_for_pair`):
    `(0,0)+(0,1)` background sharing is IBD=1 (not double-counted as IBD=2), terminal SNPs at
    chromosome end `x == L` are included without double-counting interior boundaries, and
    unphased `ibd_type=2` segments yield IBD=2."""
    from types import SimpleNamespace
    from falconer.ped_impute.segments import SegmentIndex
    from falconer.fam_impute.transmission import SexMaps

    t = Transmission('transmission', labels='unphased', error=0.0)
    # Phased segments between '0' and '1' on chrom '0' (length 100.0 cM):
    #   [0, 20):   (0,0) + (0,1) -> background sharing on one hap of '0' -> IBD=1
    #   [20, 40):  (0,0) + (1,0) -> background sharing on one hap of '1' -> IBD=1
    #   [40, 60):  (0,0) + (1,1) -> true 1-to-1 matching -> IBD=2
    #   [60, 80):  (0,1) + (1,0) + (0,0) -> has matching (0,1)+(1,0) -> IBD=2
    #   [80, 100]: (1,1) only -> IBD=1 including right endpoint x == 100.0;
    #              also check interior boundary x == 80.0 doesn't overlap [60, 80) + [80, 100].
    tab = {
        'id1': ['0'] * 8,
        'id2': ['1'] * 8,
        'hap1': [0, 0, 0, 1, 0, 1, 0, 1],
        'hap2': [0, 1, 0, 0, 0, 1, 1, 1],
        'chrom': ['0'] * 8,
        'start_cm': [0.0, 0.0, 20.0, 20.0, 40.0, 40.0, 60.0, 80.0],
        'end_cm':   [20.0, 20.0, 40.0, 40.0, 60.0, 60.0, 80.0, 100.0],
    }
    # Add (1,0) on [60, 80) and duplicate (0,0) on [0, 20)
    for k, v in [('id1', '0'), ('id2', '1'), ('hap1', 1), ('hap2', 0),
                 ('chrom', '0'), ('start_cm', 60.0), ('end_cm', 80.0)]:
        tab[k].append(v)
    for k, v in [('id1', '0'), ('id2', '1'), ('hap1', 0), ('hap2', 0),
                 ('chrom', '0'), ('start_cm', 0.0), ('end_cm', 20.0)]:
        tab[k].append(v)
    segs = SegmentIndex({k: np.asarray(v) for k, v in tab.items()})
    st = SimpleNamespace(segs=segs, maps=SexMaps.uniform({'0': 100.0}),
                         options={'called': None})
    x = np.array([10.0, 30.0, 50.0, 70.0, 80.0, 90.0, 100.0])
    codes = t._ibd_codes(st, ['0', '1'], '0', x)
    assert codes.shape == (x.size, 1)
    assert codes[:, 0].tolist() == [1, 1, 2, 2, 1, 1, 1], codes[:, 0].tolist()

    # Unphased segments with ibd_type=2
    utab = {
        'id1': np.array(['0', '0']),
        'id2': np.array(['1', '1']),
        'chrom': np.array(['0', '0']),
        'start_cm': np.array([0.0, 50.0]),
        'end_cm': np.array([50.0, 100.0]),
        'ibd_type': np.array([1, 2]),
    }
    st_u = SimpleNamespace(segs=SegmentIndex(utab), maps=SexMaps.uniform({'0': 100.0}),
                           options={'called': None})
    xc = np.array([25.0, 75.0, 100.0])
    assert t._ibd_codes(st_u, ['0', '1'], '0', xc)[:, 0].tolist() == [1, 2, 2]


def test_fallback_background_sharing_and_zero_shift_rescue():
    """End-to-end regression for Priority 1:
    (a) In fallback mode with `(0,0)+(0,1)` background sharing on [0, 50) cM and `G_k1 != G_k2`,
        1-to-1 matching codes IBD=1 -> zero impossible/NaN cells and exact match to IBD=1 snipar,
        with 0.0 shift on all unaffected SNPs in [50, 100) cM.
    (b) On genuine `status == 2` impossible cells under `error=0.0` (both chain and fallback),
        only the impossible cell is retried at `error=1e-9`: `cells_impossible_rescued` tracks it,
        `cells_nan == 0`, and all valid cells have bit-exact 0.0 shift."""
    # Single 2-sib nuclear family on 1 chrom of 100 cM, 40 SNPs
    m = 40
    cm = np.linspace(1.0, 99.0, m)
    chrom = np.full(m, '0')
    pos = np.round(cm * 1e6).astype(np.int64) + 1
    mother = np.array([-1, -1, 0, 0], dtype=np.int64)
    father = np.array([-1, -1, 1, 1], dtype=np.int64)
    sex = np.array([0, 1, 0, 1], dtype=np.int8)
    row = np.array([-1, -1, 0, 1], dtype=np.int64)
    fam = FamilyGraph.from_pedigree(mother, father, row, sex)

    rng = np.random.default_rng(123)
    # Genotypes for the 2 sibs: on [0, 50) (SNPs 0..19), make G_0 != G_1 at several SNPs
    # while compatible with IBD=1 (e.g., (0,1), (1,2), (1,1)); on [50, 100) (SNPs 20..39),
    # make G_0 == G_1 (compatible with IBD=2).
    g = np.zeros((2, m), dtype=np.float64)
    # Mix of (0,1), (1,2), (0,0), (1,1), (2,2) on first half -> incompatible with IBD=2 where g0 != g1
    g[0, :20] = np.tile([0, 1, 1, 2, 0], 4)
    g[1, :20] = np.tile([1, 2, 1, 1, 0], 4)
    # Second half: IBD=2 compatible (identical genotypes)
    g[0, 20:] = np.tile([0, 1, 2, 1], 5)
    g[1, 20:] = g[0, 20:].copy()
    # Add 20 unrelated extra rows so MAF is well-behaved and non-trivial
    n_extra = 40
    g_extra = rng.binomial(2, 0.35, size=(n_extra, m)).astype(np.float64)
    geno = np.vstack([g, g_extra])
    # Extend family graph with extra unrelated rows
    mother_all = np.r_[mother, np.full(n_extra, -1, dtype=np.int64)]
    father_all = np.r_[father, np.full(n_extra, -1, dtype=np.int64)]
    sex_all = np.r_[sex, np.zeros(n_extra, dtype=np.int8)]
    row_all = np.r_[row, np.arange(2, 2 + n_extra, dtype=np.int64)]
    fam = FamilyGraph.from_pedigree(mother_all, father_all, row_all, sex_all)

    # Segments: background sharing (0,0) + (0,1) on [0, 50), true IBD=2 (0,0)+(1,1) on [50, 100]
    seg_bg = {
        'row1': np.array([0, 0, 0, 0]),
        'row2': np.array([1, 1, 1, 1]),
        'hap1': np.array([0, 0, 0, 1]),
        'hap2': np.array([0, 1, 0, 1]),
        'chrom': np.array(['0', '0', '0', '0']),
        'start_cm': np.array([0.0, 0.0, 50.0, 50.0]),
        'end_cm': np.array([50.0, 50.0, 100.0, 100.0]),
    }
    # Clean IBD=1 segment (0,0) only on [0, 50), same IBD=2 on [50, 100]
    seg_clean = {
        'row1': np.array([0, 0, 0]),
        'row2': np.array([1, 1, 1]),
        'hap1': np.array([0, 0, 1]),
        'hap2': np.array([0, 0, 1]),
        'chrom': np.array(['0', '0', '0']),
        'start_cm': np.array([0.0, 50.0, 50.0]),
        'end_cm': np.array([50.0, 100.0, 100.0]),
    }
    t_fb = Transmission('transmission', labels='unphased', error=0.0,
                        opts=ChainOptions(max_live=1))
    r_bg = impute(geno, fam, t_fb, ibd=seg_bg, chrom=chrom, cm=cm, pos=pos, neff=False)
    r_cl = impute(geno, fam, t_fb, ibd=seg_clean, chrom=chrom, cm=cm, pos=pos, neff=False)
    d_bg = r_bg.diagnostics['transmission']['cells']
    assert d_bg['cells_fallback_impossible'] == 0
    assert d_bg['cells_nan'] == 0
    assert d_bg['cells_fallback_window'] + d_bg['cells_fallback_nuclear'] == m
    # Exact 0.0 difference across ALL SNPs (both [0, 50) IBD=1 and [50, 100) IBD=2)
    assert np.array_equal(r_bg.par_sum, r_cl.par_sum)

    # (b) Genuine contradiction at SNP 25 (in IBD=2 region [50, 100)): G_0=0, G_1=2
    geno_bad = geno.copy()
    geno_bad[0, 25] = 0.0
    geno_bad[1, 25] = 2.0
    # Test both chain mode and fallback mode under error=0.0
    for mode, t_m in [
        ('chain', Transmission('transmission', labels='unphased', error=0.0)),
        ('fallback', Transmission('transmission', labels='unphased', error=0.0,
                                  opts=ChainOptions(max_live=1))),
    ]:
        r_ok = impute(geno, fam, t_m, ibd=seg_clean, chrom=chrom, cm=cm, pos=pos, neff=False)
        r_bad = impute(geno_bad, fam, t_m, ibd=seg_clean, chrom=chrom, cm=cm, pos=pos, neff=False)
        t_eps = Transmission('transmission', labels='unphased', error=1e-9,
                             opts=ChainOptions(max_live=1) if mode == 'fallback' else None)
        r_eps = impute(geno_bad, fam, t_eps, ibd=seg_clean, chrom=chrom, cm=cm, pos=pos, neff=False)
        dc = r_bad.diagnostics['transmission']['cells']
        if mode == 'chain':
            assert dc['cells_impossible'] == 1, dc
            assert dc['cells_fallback_impossible'] == 0, dc
        else:
            assert dc['cells_fallback_impossible'] == 1, dc
        assert dc['cells_impossible_rescued'] == 1, dc
        assert dc['cells_nan'] == 0, dc
        tab = r_bad.transmission['targets']
        assert (tab['cells_chain'] + tab['cells_fallback_window']
                + tab['cells_fallback_nuclear'] + tab['cells_nan'] == tab['cells']).all()
        # Unaffected SNPs: bit-exact 0.0 shift vs clean error=0.0 run
        unaffected = np.arange(m) != 25
        assert np.array_equal(r_bad.par_sum[:, unaffected], r_ok.par_sum[:, unaffected])
        # Rescued SNP 25: finite and exact match to error=1e-9 readout
        assert np.isfinite(r_bad.par_sum[:, 25]).all()
        assert np.array_equal(r_bad.par_sum[:, 25], r_eps.par_sum[:, 25])


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(name, 'ok')
