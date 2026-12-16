#!/usr/bin/env python3
r"""TM-5: the `transmission` method against snipar, snipar_rel, lin_FS and glaive on
popstatgensim populations with sex-specific maps (design notes/fam_impute/descent_design.md,
sections 7 and 9).  Simulated data only; aggregates only.

Populations (`POPS`) on a human-like genome of 22 chromosomes (`GenomeMap.human_like`) with a
constant female-to-male map ratio of 1.6 (`with_sex_ratio`, as the design's prototype):

    rm           random mating (J-0's demography: generations of 6,000, 20/35/60% sampled)
    bn05_sparse  two demes at F = 0.05, biobank-like sparse sampling (3/6/12% of 24,000)
    ukb_like     popstatgensim's UK Biobank-like preset (`simulation:ukb_like`, its default
                 version: realistic founders, D-0134/D-0135, and crossover interference)
    ukb_like_h   its version 4: the same without interference (Haldane meiosis)
    ukb_like_v3  its version 3: Haldane meiosis and simple founders

`prepare --nu NU` sets gamma-renewal crossover interference of shape NU on rm and bn05_sparse's
map (`GenomeMap.with_interference`; default none, Haldane's meiosis).

A trait (direct 0.4, parental genetic 0.1, noise 0.5) is simulated for RDR.  Inputs are the
true pedigree (`fam_impute_input(cohort, window=3)`), the true sib IBD states for snipar and
snipar_rel, popstatgensim's exact haplotype segments among the genotyped people for
transmission, and the true haplotypes as the phased input (perfect phase: the design's level 2).

Methods (`METHODS`): each runs as the cascade [method, uaf_pop]; a proband is scored for the
method when the method itself imputed it (its `source`).  `truth` is the ceiling for RDR.

Classes: per proband with a latent parent, the nuclear class (`parent`: one genotyped parent;
`sib1`: two genotyped children of the couple; `sibs2+`: three or more; `lone`: one genotyped
child and no genotyped parent) crossed with the relatives of the latent parents
(`vs_popstatgensim.relative_classes`: 2gp, gp, 2aunt, aunt, cousin, other, none; ':both',
':one' or ':missing').

Stages (each reads `prep.pkl` in --work; `run` writes one `run_<method>[_<k>of<K>].pkl`):

    python3 fam_impute/bench/tm5_bench.py prepare --pop rm --seed 1 --work W [--scale 1]
    python3 fam_impute/bench/tm5_bench.py run --work W --method tm [--shard 0/8]
    python3 fam_impute/bench/tm5_bench.py rdr --work W --methods truth,tm,snipar_rel,...
    python3 fam_impute/bench/tm5_bench.py report --work W1,W2,... --out tables

popstatgensim through PSGS_SRC (its src/ directory); falconer is this checkout.
"""
import argparse
import glob
import json
import os
import pickle
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
if os.environ.get('PSGS_SRC') and os.environ['PSGS_SRC'] not in sys.path:
    sys.path.insert(0, os.environ['PSGS_SRC'])

import vs_popstatgensim as V  # noqa: E402

POPS = {
    'rm': dict(n=6000, pop='random_mating@1', fractions=(0.2, 0.35, 0.6)),
    'bn05_sparse': dict(n=24000, pop='demes@1', params=dict(fst=0.05, migration=0.0),
                        fractions=(0.03, 0.06, 0.12)),
    'ukb_like': dict(sim='ukb_like', n_cohort=10000),
    # controls for crossover interference: version 4 is version 5 without it (Haldane meiosis;
    # the same pedigree and cohort members for a seed), version 3 also has simple founders
    'ukb_like_h': dict(sim='ukb_like@4', n_cohort=10000),
    'ukb_like_v3': dict(sim='ukb_like@3', n_cohort=10000),
}
N_SITES = 4000
RATIO_FM = 1.6
NUC = ('parent', 'sib1', 'sibs2+', 'lone')
RDR_N = 4000

# label -> (registry key or a callable(prep) giving the Method, inputs)
#   inputs: 'pairs' (true sib IBD states), 'segs' (exact segments + phased haplotypes)
METHODS = {
    'uaf_pop': ('uaf_pop', ()),
    'lin_FS': ('lin_FS', ()),
    'glaive': ('glaive', ()),
    'snipar': ('snipar', ('pairs',)),
    'snipar_rel': ('snipar_rel', ('pairs',)),
    'best': ('best', ('pairs',)),
    # snipar and snipar_rel with the true haplotypes as phased input (the design's level 2, as
    # transmission reads exact segments)
    'snipar_ph': ('snipar', ('pairs', 'phased')),
    'snipar_rel_ph': ('snipar_rel', ('pairs', 'phased')),
    'tm': ('transmission', ('segs',), dict(switch_per_cm=0.0, tilt=False)),
    'tm_tilt': ('transmission', ('segs',), dict(switch_per_cm=0.0, tilt=True)),
    'tm_unph': ('transmission', ('segs',), dict(labels='unphased', tilt=False)),
    # the plain rows set the tilt off explicitly (off is also the default, D-0177)
    # called segments (`calls` stage: the measured caller at 2 cM, phased with switch errors),
    # read with the method's defaults (D-0159: phased, switch rate 0.033 per cM) and the soft
    # model with the caller's start values
    'tm_called': ('transmission', ('called',), dict(tilt=False)),
    'tm_called_tilt': ('transmission', ('called',), dict(tilt=True)),
}
# the measured caller (j0b_contradictions CALLS['meas2']; J3_caller_errors.md): 2 cM threshold,
# true ends moved by N(0, 0.05 cM), a phase switch per person at 0.033 per cM (sex-averaged)
CALL_MIN_CM = 2.0
CALL_END_SD = 0.05
CALL_SWITCH_PER_CM = 0.033
# MAF bins (at the bench's frequency) of the per-bin scores: realized error and matched reported
# variance per proband, bin k covering MAF in [MAF_BINS[k], MAF_BINS[k+1])
MAF_BINS = (0.0, 0.01, 0.05, 0.5 + 1e-9)
ALLELES = ('mother_transmitted', 'mother_untransmitted', 'father_transmitted',
           'father_untransmitted')


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def _dump(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)


def _load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


class PcovTap:
    """Per-target sums of the posterior variances block methods report (`Snipar._pcov_add`, which
    snipar, snipar_rel and transmission call per block), restricted to a SNP set, so that the
    reported variance and the realized error cover the same SNPs.  The engine's tau2 averages
    over every SNP polymorphic at the run's frequency; the bench's MSE used MAF >= 0.01 only, and
    below it the variances can be far off (the tilt at rare SNPs), so the ratio of the two mixed
    SNP sets.  Records, per SNP, the run's frequency and the engine's validity, and per target
    (by target id) the sum of V / (4 sigma^2) over valid SNPs with MAF >= `min_maf` (at `freq`)
    and their count, NaN cells counted as the prior 1/2 as the engine does."""

    def __init__(self, freq, min_maf=0.01, sites=None):
        self.p_ref = np.asarray(freq, np.float64)
        self.min_maf = float(min_maf)
        # the run's columns (impute's `sites`) as global SNP indices: blocks index the run's
        # columns, `freq_run` and `valid` are kept per run column
        self.sites = (np.arange(self.p_ref.size) if sites is None
                      else np.asarray(sites, np.int64))
        self.freq_run = None
        self.valid = None
        self.sums = {}

    def install(self):
        from falconer.fam_impute.methods.snipar import Snipar
        tap = self
        orig = Snipar._pcov_add
        self._orig = orig

        def pcov_add(self_, plan, block, S, Sm, V, D, check=None):
            try:
                tap._add(self_, plan, block, S, V)
            except Exception as e:                               # noqa: BLE001
                log('PcovTap: %r' % (e,))
            return orig(self_, plan, block, S, Sm, V, D, check)
        Snipar._pcov_add = pcov_add

    def remove(self):
        from falconer.fam_impute.methods.snipar import Snipar
        Snipar._pcov_add = self._orig

    def _add(self, mth, plan, block, S, V):
        st = plan.state
        m = self.sites.size
        if self.freq_run is None:
            self.freq_run = np.full(m, np.nan)
            self.valid = np.zeros(m, bool)
        pos = np.arange(block.pos.start, block.pos.stop)
        p = np.asarray(block.mu, dtype=np.float64) / 2.0
        if getattr(mth, '_v_freq32', False):
            p = p.astype(np.float32).astype(np.float64)
        s2 = 2.0 * p * (1.0 - p)
        valid = ~np.asarray(block.invalid, dtype=bool) & (s2 > 0)
        self.freq_run[pos] = p
        self.valid[pos] = valid
        pr = self.p_ref[self.sites[pos]]
        mr = np.minimum(pr, 1 - pr)
        keep = valid & (mr >= self.min_maf)
        fin = np.isfinite(S)
        with np.errstate(invalid='ignore', divide='ignore'):
            v = V / (4.0 * s2[None, :])
        v = np.where(fin & np.isfinite(v), v, 0.5)
        tids = np.asarray(plan.target_ids).astype(str)
        ft = np.asarray(st.fam_t)
        nb = len(MAF_BINS) - 1
        key = (mth.label, id(plan))
        ent = self.sums.setdefault(key, dict(ids=tids, v=np.zeros(len(tids)), n=0,
                                             vb=np.zeros((nb, len(tids))),
                                             nb=np.zeros(nb, np.int64)))
        vs = np.zeros(len(tids))
        np.add.at(vs, ft, np.where(keep[None, :], v, 0.0).sum(1))
        ent['v'] += vs
        ent['n'] += int(keep.sum())
        # per MAF bin (at `p_ref`), over the valid SNPs
        for b in range(nb):
            kb = valid & (mr >= MAF_BINS[b]) & (mr < MAF_BINS[b + 1])
            if kb.any():
                vb = np.zeros(len(tids))
                np.add.at(vb, ft, np.where(kb[None, :], v, 0.0).sum(1))
                ent['vb'][b] += vb
                ent['nb'][b] += int(kb.sum())

    def tau2(self, res, sel):
        """(len(sel),) the matched tau2 at MAF >= min_maf of the result rows `sel` (NaN for
        targets of methods without block variances)."""
        look = {}
        for ent in self.sums.values():
            n = max(ent['n'], 1)
            for i, t in enumerate(ent['ids'].tolist()):
                look[t] = ent['v'][i] / n
        tids = np.asarray(res.target_ids).astype(str)
        tgt = np.asarray(res.target)[sel]
        return np.array([look.get(tids[t], np.nan) if t >= 0 else np.nan for t in tgt])

    def tau2_bins(self, res, sel):
        """(n_bins, len(sel)) the matched tau2 per MAF bin (`MAF_BINS`, at `p_ref`; NaN where a
        bin has no valid SNP or the target has no block variances)."""
        nb = len(MAF_BINS) - 1
        look = {}
        for ent in self.sums.values():
            with np.errstate(invalid='ignore', divide='ignore'):
                vb = ent['vb'] / np.where(ent['nb'] > 0, ent['nb'], np.nan)[:, None]
            for i, t in enumerate(ent['ids'].tolist()):
                look[t] = vb[:, i]
        tids = np.asarray(res.target_ids).astype(str)
        tgt = np.asarray(res.target)[sel]
        none = np.full(nb, np.nan)
        return np.array([look.get(tids[t], none) if t >= 0 else none for t in tgt]).T


# ---- prepare -----------------------------------------------------------------------------------

def simulate(pop_key, seed, scale, n_sites, n_chrom=22, nu=None):
    import popstatgensim as psg
    from popstatgensim import profiles
    P = POPS[pop_key]
    gmap = psg.GenomeMap.human_like(n_sites, n_chrom=n_chrom).with_sex_ratio(RATIO_FM)
    if nu is not None:
        if 'sim' in P:
            raise ValueError('--nu is for rm and bn05_sparse; ukb_like_h is the Haldane control')
        gmap = gmap.with_interference(float(nu))
    arch = psg.Architecture()
    arch.trait('y', psg.Additive(var=0.4, n_causal=500),
               psg.ParentalGenetic(var=0.1, n_causal=500), psg.Noise(var=0.5))
    if 'sim' in P:
        sc = profiles.simulation(P['sim']).cohort(
            int(P['n_cohort'] * scale), population_seed=seed, sampling_seed=seed + 2,
            genome=gmap, traits=arch, storage='mosaic')
    else:
        pop = profiles.population(P['pop'], **P.get('params', {})).build(
            int(P['n'] * scale), seed=seed, genome=gmap, traits=arch)
        sc = profiles.ascertainment('generations@1', fractions=P['fractions']).sample(
            pop, seed=seed + 1000)
    return sc


def nuclear_class(fam, rows):
    """(len(rows),) 'trio', 'parent', 'sib1', 'sibs2+', 'lone', or '' (no couple)."""
    pp = fam.parents_of(rows)
    n_par = (pp.status == 0).sum(axis=1)
    cp = fam.couples()
    gen = np.asarray(fam.genotyped).astype(np.int64)
    per = np.add.reduceat(gen[cp.children], cp.indptr[:-1]) if cp.children.size else \
        np.zeros(0, np.int64)
    ok = pp.couple >= 0
    nk = np.zeros(rows.size, np.int64)
    nk[ok] = per[pp.couple[ok]]
    out = np.full(rows.size, '', dtype=object)
    out[ok & (nk == 1)] = 'lone'
    out[ok & (nk == 2)] = 'sib1'
    out[ok & (nk >= 3)] = 'sibs2+'
    out[ok & (n_par == 1)] = 'parent'
    out[ok & (n_par == 2)] = 'trio'
    return out.astype(str), pp


def stage_prepare(a):
    from popstatgensim.cohort.famimpute import fam_impute_input
    from popstatgensim.cohort.relatedness import ibd_segments_among
    os.makedirs(a.work, exist_ok=True)
    t0 = time.time()
    sc = simulate(a.pop, a.seed, a.scale, a.sites, a.chroms, a.nu)
    records = V.profile_records(sc)
    cohort = sc.cohort
    pop = cohort.pop
    gm = pop.genome.map
    idx = np.asarray(cohort.idx)
    log(V.profile_summary(records))
    log('%s seed %d: %d individuals, %d sampled; map sex-specific %s, interference %s (%.0f s)'
        % (a.pop, a.seed, pop.individuals.n, idx.size, getattr(gm, 'sex_specific', None),
           getattr(gm, 'interference_nu', None), time.time() - t0))
    t0 = time.time()
    inp = fam_impute_input(cohort, window=3)
    fam = _fam(dict(arrays=inp.arrays))
    packed, n = inp.geno
    S = inp.true_parent_sum().astype(np.float32)
    freq = np.asarray(inp.freq)
    names = [str(c) for c in range(int(np.asarray(gm.chrom).max()) + 1)]
    chrom = np.array(names)[np.asarray(gm.chrom)[inp.sites]]
    cm = np.asarray(gm.pos_cm)[inp.sites]
    pairs = inp.true_ibd().arrays()
    log('fam_impute input: %d rows, %d sites, %d sib IBD runs (%.0f s)'
        % (n, inp.sites.size, len(pairs[0]), time.time() - t0))
    t0 = time.time()
    hs = ibd_segments_among(pop, idx)
    row_of = np.full(pop.individuals.n, -1, np.int64)
    row_of[idx] = np.arange(idx.size)
    segs = dict(row1=row_of[np.asarray(hs.i)], row2=row_of[np.asarray(hs.j)],
                hap1=np.asarray(hs.hap_i).astype(np.int64),
                hap2=np.asarray(hs.hap_j).astype(np.int64),
                chrom=np.array(names)[np.asarray(hs.chrom, int)],
                start_cm=np.asarray(hs.start_cm, float), end_cm=np.asarray(hs.end_cm, float))
    log('exact segments among the genotyped: %d (%.0f s)' % (segs['row1'].size, time.time() - t0))
    # true haplotypes (n, m, 2), [:, :, 0] maternal
    h = pop.genome.haplotypes(idx, inp.sites)
    haps = np.ascontiguousarray(np.transpose(h, (0, 2, 1)))
    # truth per allele: each proband's transmitted alleles (its haplotypes) and the parents'
    # genotypes (untransmitted = parent - transmitted)
    ind = pop.individuals
    mo, fa = np.asarray(ind.mother)[idx], np.asarray(ind.father)[idx]
    has = np.isfinite(S[:, 0])
    Gm = np.full(S.shape, np.nan, np.float32)
    Gf = np.full(S.shape, np.nan, np.float32)
    r = np.flatnonzero(has)
    for b in range(0, r.size, 2000):
        rr = r[b:b + 2000]
        Gm[rr] = pop.genome.genotypes(mo[rr], inp.sites)
        Gf[rr] = pop.genome.genotypes(fa[rr], inp.sites)
    # trait and the true components (RDR)
    y = np.asarray(pop.values.get('y', None, individuals=idx), dtype=np.float64)
    g_dir = np.asarray(pop.values.get('y', 'additive', individuals=idx), dtype=np.float64)
    g_par = np.asarray(pop.values.get('y', 'parental_genetic', individuals=idx), dtype=np.float64)
    # classes
    rows = np.flatnonzero(has)
    nuc = np.full(n, '', dtype=object)
    nuc_r, pp = nuclear_class(fam, rows)
    nuc[rows] = nuc_r
    saved = V.SNIPAR_CLASSES
    V.SNIPAR_CLASSES = NUC
    try:
        relcls = np.full(n, '', dtype=object)
        pred = np.full(n, np.nan)
        rc, pr, _ = V.relative_classes(fam, rows, nuc[rows].astype(str))
        relcls[rows], pred[rows] = rc, pr
    finally:
        V.SNIPAR_CLASSES = saved
    couple = np.full(n, -1, np.int64)
    couple[rows] = pp.couple
    counts = {k: int(v) for k, v in zip(*np.unique(relcls[rows].astype(str),
                                                    return_counts=True))}
    log('classes:', json.dumps({k: v for k, v in sorted(counts.items())}))
    label = a.pop if a.nu is None else '%s_nu%g' % (a.pop, a.nu)
    prep = dict(pop=label, seed=a.seed, scale=a.scale, n_chrom=a.chroms, profiles=records, n=int(n),
                arrays=inp.arrays, packed=packed, S=S, Gm=Gm, Gf=Gf, freq=freq, chrom=chrom,
                cm=cm, pos=np.asarray(inp.pos), pairs=pairs, segs=segs, haps=haps,
                y=y, g_dir=g_dir, g_par=g_par, nuc=nuc.astype(str), relcls=relcls.astype(str),
                pred=pred, couple=couple, gm=gm.to_dict() if hasattr(gm, 'to_dict') else None,
                names=names, map_arrays=dict(
                    chrom=np.asarray(gm.chrom), pos_cm=np.asarray(gm.pos_cm),
                    chrom_cm=np.asarray(gm.chrom_cm),
                    pos_cm_female=np.asarray(gm.pos_cm_female),
                    pos_cm_male=np.asarray(gm.pos_cm_male),
                    chrom_cm_female=np.asarray(gm.chrom_cm_female),
                    chrom_cm_male=np.asarray(gm.chrom_cm_male)),
                sex_specific=bool(getattr(gm, 'sex_specific', False)),
                interference_nu=getattr(gm, 'interference_nu', None))
    _dump(prep, os.path.join(a.work, 'prep.pkl'))
    log('prepared; peak RSS %.1f GB' % peak_rss_gb())


# ---- called segments ---------------------------------------------------------------------------

def stage_calls(a):
    """Called segments from the exact ones: per person and chromosome a Poisson process of
    phase switches (`CALL_SWITCH_PER_CM`); a segment is cut at every switch of either person and
    the pieces after an odd number of a person's switches carry her other haplotype index; true
    ends move by N(0, `CALL_END_SD`); pieces below `CALL_MIN_CM` are lost.  The phased
    haplotypes are switched at the same points (a phased data set with those errors)."""
    prep = _load(os.path.join(a.work, 'prep.pkl'))
    rng = np.random.default_rng([prep['seed'], 5150])
    n = prep['n']
    M = prep['map_arrays']
    names = prep['names']
    L = np.asarray(M['chrom_cm'], float)
    C = L.size
    # switch points per (person, chromosome)
    k = rng.poisson(CALL_SWITCH_PER_CM * L[None, :], size=(n, C))
    sw = {}
    for i, c in zip(*np.nonzero(k)):
        sw[(int(i), int(c))] = np.sort(rng.uniform(0.0, L[c], k[i, c]))
    S = prep['segs']
    ci = {nm: q for q, nm in enumerate(names)}
    keep = (S['end_cm'] - S['start_cm']) >= CALL_MIN_CM - 4 * CALL_END_SD
    idx = np.flatnonzero(keep)
    z = np.zeros(0)
    out = {q: [] for q in ('row1', 'row2', 'hap1', 'hap2', 'chrom', 'start_cm', 'end_cm')}
    r1, r2 = S['row1'][idx], S['row2'][idx]
    h1, h2 = S['hap1'][idx], S['hap2'][idx]
    ch = np.array([ci[x] for x in S['chrom'][idx].tolist()], np.int64)
    s0 = S['start_cm'][idx] + rng.normal(0, CALL_END_SD, idx.size)
    e0 = S['end_cm'][idx] + rng.normal(0, CALL_END_SD, idx.size)
    s0 = np.clip(s0, 0, L[ch])
    e0 = np.clip(e0, 0, L[ch])
    for q in range(idx.size):
        x1 = sw.get((int(r1[q]), int(ch[q])), z)
        x2 = sw.get((int(r2[q]), int(ch[q])), z)
        s, e = float(s0[q]), float(e0[q])
        if e - s < CALL_MIN_CM:
            continue
        if not x1.size and not x2.size:
            b = (s, e)
        else:
            cuts = np.unique(np.r_[x1, x2])
            cuts = cuts[(cuts > s) & (cuts < e)]
            b = np.r_[s, cuts, e]
        for j in range(len(b) - 1):
            if b[j + 1] - b[j] < CALL_MIN_CM:
                continue
            mid = 0.5 * (b[j] + b[j + 1])
            f1 = int(np.searchsorted(x1, mid) % 2)
            f2 = int(np.searchsorted(x2, mid) % 2)
            out['row1'].append(r1[q])
            out['row2'].append(r2[q])
            out['hap1'].append(int(h1[q]) ^ f1)
            out['hap2'].append(int(h2[q]) ^ f2)
            out['chrom'].append(names[int(ch[q])])
            out['start_cm'].append(b[j])
            out['end_cm'].append(b[j + 1])
    segs = dict(row1=np.asarray(out['row1'], np.int64), row2=np.asarray(out['row2'], np.int64),
                hap1=np.asarray(out['hap1'], np.int64), hap2=np.asarray(out['hap2'], np.int64),
                chrom=np.asarray(out['chrom']), start_cm=np.asarray(out['start_cm'], float),
                end_cm=np.asarray(out['end_cm'], float))
    # the phased haplotypes, switched at the same points
    H = prep['haps'].copy()
    sc = np.array([ci[x] for x in prep['chrom'].tolist()], np.int64)
    cm = np.asarray(prep['cm'], float)
    for (i, c), x in sw.items():
        cols = np.flatnonzero(sc == c)
        if not cols.size:
            continue
        flip = (np.searchsorted(x, cm[cols]) % 2) == 1
        cc = cols[flip]
        H[i, cc, 0], H[i, cc, 1] = prep['haps'][i, cc, 1], prep['haps'][i, cc, 0]
    _dump(dict(segs=segs, haps=H, min_cm=CALL_MIN_CM, end_sd=CALL_END_SD,
               switch_per_cm=CALL_SWITCH_PER_CM, n_switches=int(k.sum())),
          os.path.join(a.work, 'called.pkl'))
    log('called segments: %d (of %d exact, %d at least %.1f cM); %d phase switches'
        % (segs['row1'].size, S['row1'].size,
           int(((S['end_cm'] - S['start_cm']) >= CALL_MIN_CM).sum()), CALL_MIN_CM, int(k.sum())))


# ---- run ---------------------------------------------------------------------------------------

def _fam(prep):
    """The true FamilyGraph, built with this checkout's falconer."""
    from falconer.fam_impute import FamilyGraph
    A = prep['arrays']
    return FamilyGraph.from_pedigree(A['mother'], A['father'], A['row'], A['sex'],
                                     n_rows=A['n_rows'])


def _maps(prep):
    from falconer.fam_impute.transmission import SexMaps
    M = prep['map_arrays']
    return SexMaps.from_arrays(M['chrom'], M['pos_cm'], M['chrom_cm'], names=prep['names'],
                               pos_cm_female=M['pos_cm_female'], pos_cm_male=M['pos_cm_male'],
                               chrom_cm_female=M['chrom_cm_female'],
                               chrom_cm_male=M['chrom_cm_male'])


def make_method(label, prep, extra=None):
    from falconer.fam_impute.methods.transmission import Transmission
    spec = METHODS[label]
    key, needs = spec[0], spec[1]
    if key == 'transmission':
        kw = dict(spec[2]) if len(spec) > 2 else {}
        if 'called' in needs:
            from falconer.fam_impute.transmission import SoftModel, ChainOptions
            # the soft model's measured start values at the caller's threshold; no false
            # segments in the call model, so F is off (as j0b's measured arms)
            kw['opts'] = ChainOptions(soft=SoftModel(min_cm=CALL_MIN_CM,
                                                     switch_rate=100.0 * CALL_SWITCH_PER_CM,
                                                     edits='SGTU'))
        kw.update(extra or {})
        return Transmission('transmission', maps=_maps(prep), **kw), needs
    return key, needs


def per_proband(res, prep, rows_sel, tap=None):
    """Per-proband sums over the valid SNPs (MAF >= 0.01), on the mean-parent scale in sigma
    units: u = (S_hat - 4p) / (2 sigma), t the truth; and the reported quantities."""
    p = prep['freq'].astype(np.float64)
    maf = np.minimum(p, 1 - p)
    # columns of the result (`res.sites`, all SNPs unless the run was --maf-sites) and their
    # global SNP indices, restricted to the scored SNPs (MAF >= 0.01)
    sites = np.asarray(getattr(res, 'sites', None) if getattr(res, 'sites', None) is not None
                       else np.arange(p.size), np.int64)
    rc = np.flatnonzero(maf[sites] >= 0.01)
    vc = sites[rc]
    sig = np.sqrt(2 * p * (1 - p))
    mu, s2 = 4 * p[vc], 2 * sig[vc]
    ind = np.asarray(res.individuals, np.int64)
    pos = {int(r): i for i, r in enumerate(ind.tolist())}
    sel = np.array([pos[int(r)] for r in rows_sel], np.int64)
    k = rows_sel.size
    acc = {q: np.zeros(k) for q in ('n', 'su', 'st', 'suu', 'stt', 'sut', 'see')}
    ps = res.par_sum
    S = prep['S']
    for a in range(0, k, 1024):
        i = slice(a, a + 1024)
        U = (np.asarray(ps[sel[i]], dtype=np.float64)[:, rc] - mu) / s2
        T = (S[rows_sel[i]][:, vc].astype(np.float64) - mu) / s2
        fin = np.isfinite(U) & np.isfinite(T)
        U0, T0 = np.where(fin, U, 0.0), np.where(fin, T, 0.0)
        acc['n'][i] = fin.sum(1)
        acc['su'][i], acc['st'][i] = U0.sum(1), T0.sum(1)
        acc['suu'][i], acc['stt'][i] = (U0 ** 2).sum(1), (T0 ** 2).sum(1)
        acc['sut'][i], acc['see'][i] = (U0 * T0).sum(1), ((U0 - T0) ** 2).sum(1)
    # matched to the reported variances (`PcovTap`): the run's frequency and validity, over
    # every valid SNP ('all', the engine's tau2) and over those with MAF >= 0.01 ('m01')
    # (`tap` keeps the run's columns, `sites`; `cols` index them, `gc` the global SNPs)
    if tap is not None and tap.valid is not None:
        pr = tap.freq_run
        ok = tap.valid & np.isfinite(pr)
        maf_r = maf[sites]
        m01 = ok & (maf_r >= 0.01)
        for name, cols in (('all', np.flatnonzero(ok)), ('m01', np.flatnonzero(m01))):
            gc = sites[cols]
            sg = np.sqrt(2 * pr[cols] * (1 - pr[cols]))
            mu_, s2_ = 4 * pr[cols], 2 * sg
            n_, e_ = np.zeros(k), np.zeros(k)
            for a in range(0, k, 1024):
                i = slice(a, a + 1024)
                U = (np.asarray(ps[sel[i]], dtype=np.float64)[:, cols] - mu_) / s2_
                T = (S[rows_sel[i]][:, gc].astype(np.float64) - mu_) / s2_
                fin = np.isfinite(U) & np.isfinite(T)
                n_[i] = fin.sum(1)
                e_[i] = np.where(fin, (U - T) ** 2, 0.0).sum(1)
            acc['n_' + name], acc['see_' + name] = n_, e_
        # per MAF bin (at the bench's frequency) over the valid SNPs: the realized error on the
        # bench's scale (theta; `see_b<k>`) and on the run's frequency (matched to the reported
        # variances; `see_rb<k>`)
        for b in range(len(MAF_BINS) - 1):
            cols = np.flatnonzero(ok & (maf_r >= MAF_BINS[b]) & (maf_r < MAF_BINS[b + 1]))
            gc = sites[cols]
            n_, e_, er_ = np.zeros(k), np.zeros(k), np.zeros(k)
            if cols.size:
                pb, prb = p[gc], pr[cols]
                mu_b, s2_b = 4 * pb, 2 * np.sqrt(2 * pb * (1 - pb))
                mu_r, s2_r = 4 * prb, 2 * np.sqrt(2 * prb * (1 - prb))
                for a in range(0, k, 1024):
                    i = slice(a, a + 1024)
                    P_ = np.asarray(ps[sel[i]], dtype=np.float64)[:, cols]
                    T_ = S[rows_sel[i]][:, gc].astype(np.float64)
                    fin = np.isfinite(P_) & np.isfinite(T_)
                    n_[i] = fin.sum(1)
                    e_[i] = np.where(fin, ((P_ - T_) / s2_b) ** 2, 0.0).sum(1)
                    er_[i] = np.where(fin, ((P_ - T_) / s2_r) ** 2, 0.0).sum(1)
            acc['n_b%d' % b], acc['see_b%d' % b], acc['see_rb%d' % b] = n_, e_, er_
    tgt = np.asarray(res.target)[sel]
    out = dict(rows=rows_sel, acc=acc,
               tau2=np.asarray(res.tau2, np.float64)[tgt],
               tau2_m01=(tap.tau2(res, sel) if tap is not None else np.full(k, np.nan)),
               tau2_bins=(tap.tau2_bins(res, sel) if tap is not None and tap.valid is not None
                          else np.full((len(MAF_BINS) - 1, k), np.nan)),
               theta=np.asarray(res.theta, np.float64)[tgt],
               theta_perp=np.asarray(res.theta_perp, np.float64)[tgt],
               pdiag=(np.asarray(res.pcov.diagonal(), np.float64)[tgt]
                      if res.pcov is not None else np.full(k, np.nan)),
               theta_perp_emp=(np.asarray(res.theta_perp_emp, np.float64)[sel]
                               if getattr(res, 'theta_perp_emp', None) is not None
                               else np.full(k, np.nan)))
    # per allele (transmission's `alleles`): P(allele is A1) against the true allele
    al = getattr(res, 'alleles', None)
    if al:
        H = prep['haps']
        truth = {'mother_transmitted': lambda r: H[r][:, :, 0].astype(np.float64),
                 'father_transmitted': lambda r: H[r][:, :, 1].astype(np.float64),
                 'mother_untransmitted': lambda r: prep['Gm'][r].astype(np.float64)
                 - H[r][:, :, 0],
                 'father_untransmitted': lambda r: prep['Gf'][r].astype(np.float64)
                 - H[r][:, :, 1]}
        # the alleles' rows: one per proband of the result (relative to the row's proband)
        out['allele'] = {}
        for name in ALLELES:
            if name not in al:
                continue
            A = al[name]
            d = {q: np.zeros(k) for q in ('n', 'sp', 'st', 'spp', 'stt', 'spt', 'sv', 'hit')}
            for a in range(0, k, 1024):
                i = slice(a, a + 1024)
                P = np.asarray(A[sel[i]], dtype=np.float64)[:, rc]
                T = truth[name](rows_sel[i])[:, vc]
                fin = np.isfinite(P) & np.isfinite(T)
                P0, T0 = np.where(fin, P, 0.0), np.where(fin, T, 0.0)
                d['n'][i] = fin.sum(1)
                d['sp'][i], d['st'][i] = P0.sum(1), T0.sum(1)
                d['spp'][i], d['stt'][i] = (P0 ** 2).sum(1), (T0 ** 2).sum(1)
                d['spt'][i] = (P0 * T0).sum(1)
                d['sv'][i] = (P0 * (1 - P0)).sum(1)
                d['hit'][i] = (fin & ((P0 > 0.5) == (T0 > 0.5))).sum(1)
            out['allele'][name] = d
    return out


def _shard_rows(prep, k, K, cover):
    rows = np.flatnonzero(cover)
    if K <= 1:
        return rows
    c = prep['couple'][rows]
    return rows[(c % K) == k]


def _trace_cache(a, sfx):
    """Stage B's traces are the same for every readout option (tilt, per_allele): with
    --save-traces the run pickles each couple's `CoupleTrace`, with --load-traces <tag> it reads
    those of the run <tag> instead of tracing again.  Returns the function that undoes the
    patch."""
    import falconer.fam_impute.transmission as TR
    orig = TR.trace_couple
    if a.load_traces:
        cache = _load(os.path.join(a.work, 'traces_%s%s.pkl' % (a.load_traces, sfx)))

        def traced(fam, c, *args, **kw):
            return cache[int(c)]
    elif a.save_traces:
        cache = {}

        def traced(fam, c, *args, **kw):
            ct = orig(fam, c, *args, **kw)
            cache[int(c)] = ct
            return ct
    else:
        return None
    TR.trace_couple = traced

    def restore():
        TR.trace_couple = orig
        if a.save_traces:
            _dump(cache, os.path.join(a.work, 'traces_%s%s.pkl' % (a.tag or a.method, sfx)))
    return restore


def stage_run(a):
    from falconer.fam_impute import impute
    prep = _load(os.path.join(a.work, 'prep.pkl'))
    fam = _fam(prep)
    n = prep['n']
    k, K = (int(x) for x in a.shard.split('/')) if a.shard else (0, 1)
    label = a.method
    has = np.isfinite(prep['S'][:, 0])
    latent = has & np.isin(prep['nuc'], NUC)
    extra = json.loads(a.options) if a.options else None
    if label == 'truth':
        return
    m, needs = make_method(label, prep, extra)
    if a.knot_cm is not None:
        # stage B's knot spacing (`ChainOptions.knot_cm`), keeping any other chain options
        import dataclasses
        from falconer.fam_impute.transmission import ChainOptions
        o = m.options.get('opts') or ChainOptions()
        m.options['opts'] = dataclasses.replace(o, knot_cm=float(a.knot_cm))
    rows = _shard_rows(prep, k, K, latent)
    if label.startswith('tm'):
        pp = fam.parents_of(rows)
        trio = (pp.status[:, 0] == 0) & (pp.status[:, 1] == 0)
        rows = rows[(pp.couple >= 0) & ~trio]
    kw = dict(chrom=prep['chrom'], pos=prep['pos'], cm=prep['cm'], per_parent=True,
              n_threads=a.threads, targets=rows, neff=True)
    if a.maf_sites:
        # impute only the scored SNPs (MAF >= 0.01 at the bench's frequency), so the reported
        # tau2 and the realized MSE share one SNP set (the engine's `min_maf` rule, on the
        # bench's own frequency)
        p = prep['freq'].astype(np.float64)
        kw['sites'] = np.flatnonzero(np.minimum(p, 1 - p) >= 0.01)
    if 'pairs' in needs:
        kw['ibd'] = prep['pairs']
    if 'phased' in needs:
        kw['phased'] = prep['haps']
    if 'segs' in needs:
        kw['ibd'] = prep['segs']
        kw['phased'] = prep['haps']
    if 'called' in needs:
        cal = _load(os.path.join(a.work, 'called.pkl'))
        kw['ibd'] = cal['segs']
        kw['phased'] = cal['haps']
    if label.startswith('tm'):
        m.options['per_allele'] = True
    method = [m, 'uaf_pop'] if label != 'uaf_pop' else 'uaf_pop'
    log('%s shard %d/%d: %d probands' % (label, k, K, rows.size))
    sfx = '' if K <= 1 else '__s%dof%d' % (k, K)
    tag = label if not a.tag else a.tag
    restore = _trace_cache(a, sfx) if label.startswith('tm') else None
    t0 = time.time()
    c0 = time.process_time()
    tap = PcovTap(prep['freq'], sites=kw.get('sites'))
    tap.install()
    try:
        res = impute((prep['packed'], n), fam, method, **kw)
    finally:
        tap.remove()
    wall, cpu = time.time() - t0, time.process_time() - c0
    if restore is not None:
        restore()
    src = np.asarray(res.source).astype(str)
    own = src != 'uaf_pop' if label != 'uaf_pop' else np.ones(src.size, bool)
    ind = np.asarray(res.individuals, np.int64)
    pp_ = per_proband(res, prep, ind, tap)
    diag = {}
    d = res.diagnostics or {}
    if 'transmission' in d:
        dt = d['transmission']
        diag['transmission'] = {kk: vv for kk, vv in dt.items() if kk not in ('cells',)}
    try:
        diag['neff'] = res.neff()
    except Exception as e:                                       # noqa: BLE001
        diag['neff'] = 'error: %r' % (e,)
    out = dict(method=label, shard=(k, K), n_probands=int(rows.size), wall=wall, cpu=cpu,
               peak_rss_gb=peak_rss_gb(), timing=dict(res.timing or {}), own=own,
               source=src, per=pp_, diag=diag, options=extra, knot_cm=a.knot_cm,
               maf_sites=bool(a.maf_sites))
    # the imputed sums (RDR reads them)
    np.save(os.path.join(a.work, 'parsum_%s%s.npy' % (tag, sfx)),
            np.asarray(res.par_sum, dtype=np.float32))
    np.save(os.path.join(a.work, 'parsum_%s%s_rows.npy' % (tag, sfx)), ind)
    _dump(out, os.path.join(a.work, 'run_%s%s.pkl' % (tag, sfx)))
    log('%s: %.1f s wall, %.1f s CPU, peak RSS %.2f GB; own %d of %d'
        % (label, wall, cpu, peak_rss_gb(), own.sum(), own.size))


# ---- RDR ---------------------------------------------------------------------------------------

def _result_params(r):
    """Every estimated component of a falconer Result, with its SE, and the sampling
    covariance where the fit has one."""
    out = {}
    try:
        tab = r.table()
        out['table'] = tab.to_dict(orient='records') if hasattr(tab, 'to_dict') else tab
    except Exception as e:                                       # noqa: BLE001
        out['table'] = 'error: %r' % (e,)
    for nm in ('var', 'var_se', 'cov', 'var_cov', 'vcov', 'ai_inv'):
        v = getattr(r, nm, None)
        if v is not None:
            out[nm] = np.asarray(v).tolist()
    f = getattr(r, 'fit', None)
    if f is not None:
        for nm in ('var', 'var_se', 'cov', 'pve', 'pve_se', 'pve_cov', 'logL', 'converged'):
            v = getattr(f, nm, None)
            if v is not None:
                out['fit_' + nm] = np.asarray(v).tolist()
    return out


def stage_rdr(a):
    from falconer import grm, rdr
    prep = _load(os.path.join(a.work, 'prep.pkl'))
    n = prep['n']
    labels = a.methods.split(',')
    ps = {}
    for lab in labels:
        if lab == 'truth':
            continue
        fs = sorted(glob.glob(os.path.join(a.work, 'parsum_%s_rows.npy' % lab))
                    + glob.glob(os.path.join(a.work, 'parsum_%s__s*_rows.npy' % lab)))
        if not fs:
            raise SystemExit('no runs of %s in %s' % (lab, a.work))
        val = np.full(prep['S'].shape, np.nan, np.float32)
        own = np.zeros(n, bool)
        for f in fs:
            r = np.load(f)
            v = np.load(f.replace('_rows.npy', '.npy'))
            run = _load(os.path.join(a.work, os.path.basename(f).replace('parsum_', 'run_')
                                     .replace('_rows.npy', '.pkl')))
            val[r] = v
            own[r[run['own']]] = True
        ps[lab] = (val, own)
    has = np.isfinite(prep['S'][:, 0])
    common = has & np.isin(prep['nuc'], NUC)
    for lab, (_, own) in ps.items():
        common &= own
    # one proband per couple (full sibs share the target), at most RDR_N
    rows = np.flatnonzero(common)
    _, first = np.unique(prep['couple'][rows], return_index=True)
    rows = np.sort(rows[first])
    rng = np.random.default_rng(prep['seed'] + 17)
    if rows.size > a.n:
        rows = np.sort(rng.choice(rows, a.n, replace=False))
    log('RDR on %d probands (one per couple, covered by %s)' % (rows.size, ','.join(ps)))
    p = prep['freq']
    vc = np.flatnonzero(np.minimum(p, 1 - p) >= 0.01)
    X = V.unpack(prep['packed'], n, rows, vc)
    y = prep['y'][rows]
    out = dict(rows=rows.size, fits={}, true=dict(
        v_o=float(np.var(prep['g_dir'][rows])), v_p=float(np.var(prep['g_par'][rows])),
        c_op=float(2 * np.cov(prep['g_dir'][rows], prep['g_par'][rows])[0, 1])))
    R_true = None
    for lab in ['truth'] + [x for x in labels if x != 'truth']:
        S = prep['S'][rows][:, vc] if lab == 'truth' else ps[lab][0][rows][:, vc]
        t0 = time.time()
        G = grm.rdr(X, parental_sum=S.astype(np.float32), n_threads=a.threads)
        # the expected Haseman-Elston bias given the genotypes (no phenotype noise), against
        # the true parents' matrices, at the simulated components (vs_popstatgensim)
        R = [G.columns(j, np.arange(rows.size)).astype(np.float64) for j in range(3)]
        if lab == 'truth':
            R_true = R
        eb = V._expected_he_bias(R, R_true)
        fits = {'he_expected_bias': dict(zip(('v_o', 'v_p', 'c_op'), map(float, eb)))}
        del R
        for meth in ('reml', 'he'):
            try:
                r = rdr.fit(G, y, method=meth, n_threads=a.threads)
                fits[meth] = _result_params(r)
            except Exception as e:                               # noqa: BLE001
                fits[meth] = 'error: %r' % (e,)
        out['fits'][lab] = fits
        log('RDR %s: %.0f s' % (lab, time.time() - t0))
    _dump(out, os.path.join(a.work, 'rdr.pkl'))
    with open(os.path.join(a.work, 'rdr.json'), 'w') as f:
        json.dump(out, f, indent=1, default=str)


# ---- report ------------------------------------------------------------------------------------

def _pooled(acc, idx):
    N = acc['n'][idx].sum()
    if N == 0:
        return None
    m = {q: acc[q][idx].sum() / N for q in ('su', 'st', 'suu', 'stt', 'sut', 'see')}
    vu, vt = m['suu'] - m['su'] ** 2, m['stt'] - m['st'] ** 2
    c = m['sut'] - m['su'] * m['st']
    # SE of theta_mse = 1 - mse / 0.5 over probands (ratio estimator)
    ni = acc['n'][idx]
    ei = acc['see'][idx]
    mse = m['see']
    k = idx.size
    se_mse = (np.sqrt(np.sum((ei - mse * ni) ** 2)) / N * np.sqrt(k / max(k - 1, 1))
              if k > 1 else np.nan)
    return dict(N=N, k=k, mse=mse, var_t=m['stt'], r2=c * c / (vu * vt) if vu > 0 else np.nan,
                slope=c / vu if vu > 0 else np.nan, theta=1 - mse / 0.5,
                theta_se=se_mse / 0.5)


def _allele_stats(d, idx):
    N = d['n'][idx].sum()
    if N == 0:
        return None
    m = {q: d[q][idx].sum() / N for q in ('sp', 'st', 'spp', 'stt', 'spt', 'sv', 'hit')}
    vp, vt = m['spp'] - m['sp'] ** 2, m['stt'] - m['st'] ** 2
    c = m['spt'] - m['sp'] * m['st']
    mse = m['stt'] - 2 * m['spt'] + m['spp']
    return dict(r2=c * c / (vp * vt) if vp > 0 and vt > 0 else np.nan,
                slope=c / vp if vp > 0 else np.nan, mse=mse, var_reported=m['sv'],
                calib=mse / m['sv'] if m['sv'] > 0 else np.nan, accuracy=m['hit'])


def load_runs(work):
    """{label: merged per-proband record over shards}."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(work, 'run_*.pkl'))):
        r = _load(f)
        lab = os.path.basename(f)[4:-4].split('__s')[0]
        runs.setdefault(lab, []).append(r)
    merged = {}
    for lab, rs in runs.items():
        per = [r['per'] for r in rs]
        rows = np.concatenate([p['rows'] for p in per])
        own = np.concatenate([r['own'] for r in rs])
        acc = {q: np.concatenate([p['acc'][q] for p in per]) for q in per[0]['acc']
               if all(q in p['acc'] for p in per)}
        oth = {q: np.concatenate([p.get(q, np.full(p['rows'].size, np.nan)) for p in per])
               for q in ('tau2', 'tau2_m01', 'theta', 'theta_perp', 'pdiag', 'theta_perp_emp')}
        allele = None
        if all('allele' in p for p in per):
            allele = {nm: {q: np.concatenate([p['allele'][nm][q] for p in per])
                           for q in per[0]['allele'][nm]} for nm in per[0]['allele']}
        cost = dict(wall=sum(r['wall'] for r in rs), cpu=sum(r['cpu'] for r in rs),
                    peak_rss_gb=max(r['peak_rss_gb'] for r in rs), shards=len(rs),
                    n_probands=sum(r['n_probands'] for r in rs))
        stage_b = []
        for r in rs:
            dt = r['diag'].get('transmission')
            if dt and 'traces' in dt:
                stage_b.append(dt['traces'])
        merged[lab] = dict(rows=rows, own=own, acc=acc, allele=allele, cost=cost,
                           stage_b=stage_b, diag=[r['diag'] for r in rs], **oth)
    return merged


WIN_BINS = (1, 3, 6, 10, 15, 25, 10 ** 6)


def side_classes(prep):
    """(n,) '<nuclear>|<label of one side>/<label of the other>' (sorted; 'obs' for a
    genotyped parent) for the probands with a latent parent: the two sides of the design's
    section 7 rows ('aunt/aunt' is an aunt or uncle on each side).  Labels as
    `vs_popstatgensim.relative_classes` (strongest relative of each latent parent)."""
    fam = _fam(prep)
    gen = np.asarray(fam.genotyped, bool)
    mo, fa = fam.mother, fam.father
    cp = fam.couples()
    gk = np.flatnonzero(gen)
    ngk = np.zeros(fam.n_nodes, np.int64)
    np.add.at(ngk, mo[gk][mo[gk] >= 0], 1)
    np.add.at(ngk, fa[gk][fa[gk] >= 0], 1)
    memo = {}

    def side(p):
        if p in memo:
            return memo[p]
        if gen[p]:
            return 'obs'
        n_gp = int(mo[p] >= 0 and gen[mo[p]]) + int(fa[p] >= 0 and gen[fa[p]])
        n_aunt = n_cous = 0
        c = cp.of_node[p]
        if c >= 0:
            sibs = cp.children_of(int(c))
            sibs = sibs[sibs != p]
            n_aunt = int(gen[sibs].sum())
            n_cous = int(ngk[sibs].sum())
        lab = ('2gp' if n_gp == 2 else 'gp' if n_gp == 1 else '2aunt' if n_aunt >= 2
               else 'aunt' if n_aunt == 1 else 'cousin' if n_cous else 'rest')
        memo[p] = lab
        return lab
    out = np.full(prep['n'], '', dtype=object)
    rows = np.flatnonzero(np.isin(prep['nuc'], NUC))
    pp = fam.parents_of(rows)
    for i, r in enumerate(rows.tolist()):
        a, b = sorted((side(int(pp.mother[i])), side(int(pp.father[i]))))
        out[r] = '%s|%s/%s' % (prep['nuc'][r], a, b)
    return out.astype(str)





def stage_b_by_size(prep, traces, pop, seed, lab):
    """Stage-B seconds per couple and per couple-chromosome by the size of the couple's
    window (genotyped people at the degree cap 3), with the share of chromosomes on the
    lumped chain, at the fallback cap and failed (a TM-7 input)."""
    from falconer.fam_impute.transmission import couple_window
    fam = _fam(prep)
    cpl, sec, chain, deg, status = [], [], [], [], []
    for tr in traces:
        cpl += list(tr['couple'])
        sec += list(tr['seconds'])
        chain += list(tr['chain'])
        deg += list(tr['degree'])
        status += list(tr['status'])
    cpl, sec = np.asarray(cpl), np.asarray(sec, float)
    chain, deg, status = np.asarray(chain).astype(str), np.asarray(deg), np.asarray(status)
    size = {}
    for c in np.unique(cpl).tolist():
        w = couple_window(fam, int(c), 3)
        size[c] = 0 if w is None else int(np.asarray(w['genotyped']).sum())
    ws = np.array([size[c] for c in cpl.tolist()])
    b = np.digitize(ws, WIN_BINS) - 1
    rows = []
    for k in range(len(WIN_BINS) - 1):
        sel = b == k
        if not sel.any():
            continue
        u, inv = np.unique(cpl[sel], return_inverse=True)
        per_c = np.bincount(inv, weights=sec[sel])
        rows.append(dict(pop=pop, seed=seed, method=lab, scope='stageb_by_window',
                         cls='%d-%d' % (WIN_BINS[k], WIN_BINS[k + 1] - 1), n=int(u.size),
                         sec_couple_mean=float(per_c.mean()),
                         sec_couple_median=float(np.median(per_c)),
                         sec_couple_p90=float(np.quantile(per_c, 0.9)),
                         sec_couple_max=float(per_c.max()),
                         sec_chrom_mean=float(sec[sel].mean()),
                         share_lumped=float((chain[sel] == 'lumped').mean()),
                         share_cap2=float((deg[sel] < 3).mean()),
                         share_failed=float((status[sel] != 'ok').mean()),
                         sec_total=float(sec[sel].sum())))
    return rows


def stage_report(a):
    works = a.work.split(',')
    out_rows = []
    for w in works:
        prep = _load(os.path.join(w, 'prep.pkl'))
        runs = load_runs(w)
        pop, seed = prep['pop'], prep['seed']
        relcls = prep['relcls']
        nuc = prep['nuc']
        uaf = runs.get('uaf_pop')
        uaf_see = None
        if uaf is not None:
            uaf_see = np.full(prep['n'], np.nan)
            uaf_see[uaf['rows']] = uaf['acc']['see']
        groups = [('all', np.isin(nuc, NUC))] + [(c, nuc == c) for c in NUC]
        for v in sorted(set(relcls[relcls != ''].tolist())):
            groups.append((v, relcls == v))
        sides = side_classes(prep)
        for v in sorted(set(sides[sides != ''].tolist())):
            groups.append(('sides:' + v, sides == v))
        common = np.isin(nuc, NUC)
        for lab, r in runs.items():
            if lab in ('uaf_pop',):
                continue
            m = np.zeros(prep['n'], bool)
            m[r['rows'][r['own']]] = True
            common &= m if lab in a.common.split(',') else True
        for lab, r in runs.items():
            rows = r['rows']
            own = r['own']
            for scope in ('own', 'common'):
                for gname, gsel in groups:
                    g = gsel[rows] & own
                    if scope == 'common':
                        g &= common[rows]
                    idx = np.flatnonzero(g)
                    st = _pooled(r['acc'], idx)
                    if st is None:
                        continue
                    row = dict(pop=pop, seed=seed, method=lab, scope=scope, cls=gname,
                               n=int(idx.size), r2=st['r2'], theta=st['theta'],
                               theta_se=st['theta_se'], slope=st['slope'], mse=st['mse'])
                    ta = r['tau2'][idx]
                    fin = np.isfinite(ta)
                    if fin.any():
                        s2 = _pooled(r['acc'], idx[fin])
                        row['tau2_rep'] = float(ta[fin].mean())
                        row['tau2_ratio'] = s2['mse'] / row['tau2_rep'] \
                            if row['tau2_rep'] > 0 else np.nan
                        # matched SNP sets (`PcovTap`): all valid SNPs (the engine's tau2) and
                        # MAF >= 0.01; tau2_ratio above mixes the two (kept for comparison)
                        a_ = r['acc']
                        if 'see_all' in a_:
                            j = idx[fin]
                            row['tau2_ratio_all'] = (a_['see_all'][j].sum() / a_['n_all'][j].sum()
                                                     / row['tau2_rep'])
                            t01 = r['tau2_m01'][j]
                            f01 = np.isfinite(t01)
                            if f01.any():
                                jj = j[f01]
                                row['tau2_rep_m01'] = float(t01[f01].mean())
                                row['tau2_ratio_m01'] = (a_['see_m01'][jj].sum()
                                                         / a_['n_m01'][jj].sum()
                                                         / row['tau2_rep_m01'])
                    row['theta_perp_rep'] = float(np.nanmean(r['theta_perp'][idx])) \
                        if np.isfinite(r['theta_perp'][idx]).any() else np.nan
                    if uaf_see is not None:
                        us = uaf_see[rows[idx]]
                        ok = np.isfinite(us)
                        if ok.any() and us[ok].sum() > 0:
                            row['theta_perp_real'] = 1 - r['acc']['see'][idx][ok].sum() / \
                                us[ok].sum()
                    row['pred_rel'] = float(np.nanmean(prep['pred'][rows[idx]]))
                    if r['allele'] is not None:
                        for nm, d in r['allele'].items():
                            s = _allele_stats(d, idx)
                            if s:
                                for q in ('r2', 'calib', 'accuracy'):
                                    row['%s_%s' % (nm, q)] = s[q]
                    out_rows.append(row)
        # cost
        for lab, r in runs.items():
            c = r['cost']
            row = dict(pop=pop, seed=seed, method=lab, scope='cost', cls='all',
                       n=c['n_probands'], wall=c['wall'], cpu=c['cpu'],
                       peak_rss_gb=c['peak_rss_gb'], shards=c['shards'])
            nfam = np.unique(prep['couple'][r['rows']]).size
            row['n_couples'] = int(nfam)
            row['cpu_per_couple'] = c['cpu'] / max(nfam, 1)
            if r['stage_b']:
                out_rows.extend(stage_b_by_size(prep, r['stage_b'], pop, seed, lab))
            secs = []
            for tr in r['stage_b']:
                if isinstance(tr, dict) and 'seconds' in tr:
                    s = np.asarray(tr['seconds'], float)
                    cpl = np.asarray(tr['couple'])
                    u, inv = np.unique(cpl, return_inverse=True)
                    secs.append(np.bincount(inv, weights=s))
            if secs:
                s = np.concatenate(secs)
                row.update(stageb_mean=float(s.mean()), stageb_median=float(np.median(s)),
                           stageb_p99=float(np.quantile(s, 0.99)), stageb_max=float(s.max()),
                           stageb_total=float(s.sum()))
            out_rows.append(row)
    import pandas as pd
    df = pd.DataFrame(out_rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, 'tm5_table.csv'), index=False)
    log('wrote %d rows to %s' % (len(df), os.path.join(a.out, 'tm5_table.csv')))
    summary(df, a.out)


def _md(df, index=True, fmt='%.3f'):
    """A markdown table without tabulate."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]

    def f(v):
        if isinstance(v, (float, np.floating)):
            return '' if not np.isfinite(v) else fmt % v
        return str(v)
    rows = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    rows += ['| ' + ' | '.join(f(v) for v in r) + ' |' for r in d.itertuples(index=False)]
    return '\n'.join(rows)


def summary(df, out, min_n=20):
    """Wide tables (markdown): theta = 1 - MSE / Var(T) per class and method, on the probands
    every method of the common set imputed; with the class size and theta's SE."""
    lines = []
    for pop in df['pop'].unique():
        for scope in ('common', 'own'):
            d = df[(df['pop'] == pop) & (df.scope == scope)]
            if d.empty:
                continue
            for val in ('theta', 'tau2_ratio_m01', 'tau2_ratio_all', 'tau2_ratio',
                        'theta_perp_real', 'mother_untransmitted_r2'):
                if val not in d or d[val].isna().all():
                    continue
                w = d.pivot_table(index='cls', columns='method', values=val, aggfunc='mean')
                n = d.pivot_table(index='cls', columns='method', values='n', aggfunc='max')
                w.insert(0, 'n', n.max(axis=1))
                w = w[w['n'] >= min_n]
                lines.append('\n### %s, %s probands: %s\n' % (pop, scope, val))
                lines.append(_md(w))
        sb = df[(df['pop'] == pop) & (df.scope == 'stageb_by_window')]
        if not sb.empty:
            cols = ['method', 'cls', 'n', 'sec_couple_mean', 'sec_couple_median', 'sec_couple_p90',
                    'sec_couple_max', 'sec_chrom_mean', 'share_lumped', 'share_cap2',
                    'share_failed']
            lines.append('\n### %s: stage B by window size (genotyped people at cap 3)\n' % pop)
            lines.append(_md(sb[cols], index=False, fmt='%.2f'))
        c = df[(df['pop'] == pop) & (df.scope == 'cost')]
        if not c.empty:
            cols = [x for x in ('method', 'n', 'n_couples', 'cpu', 'cpu_per_couple', 'peak_rss_gb',
                                'stageb_mean', 'stageb_median', 'stageb_p99', 'stageb_max')
                    if x in c]
            lines.append('\n### %s: cost (CPU s; stage B s per couple)\n' % pop)
            lines.append(_md(c[cols], index=False, fmt='%.2f'))
    with open(os.path.join(out, 'tm5_summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    log('wrote', os.path.join(out, 'tm5_summary.md'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--pop', required=True, choices=sorted(POPS))
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--scale', type=float, default=1.0)
    p.add_argument('--sites', type=int, default=N_SITES)
    p.add_argument('--nu', type=float, default=None,
                   help='crossover interference (gamma shape) on rm/bn05_sparse; default none')
    p.add_argument('--chroms', type=int, default=22,
                   help='the first k human-like autosomes (stage B scales with them)')
    p.add_argument('--work', required=True)
    p = sub.add_parser('calls')
    p.add_argument('--work', required=True)
    p = sub.add_parser('run')
    p.add_argument('--work', required=True)
    p.add_argument('--method', required=True, choices=sorted(METHODS))
    p.add_argument('--shard', default=None)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--options', default=None, help='JSON of extra transmission options')
    p.add_argument('--tag', default=None, help='output label (default: the method)')
    p.add_argument('--maf-sites', action='store_true',
                   help='impute only the scored SNPs (MAF >= 0.01): tau2 on the MSE\'s SNP set')
    p.add_argument('--knot-cm', type=float, default=None,
                   help="transmission stage B's knot spacing (ChainOptions.knot_cm; default 20, D-0179)")
    p.add_argument('--save-traces', action='store_true')
    p.add_argument('--load-traces', default=None)
    p = sub.add_parser('rdr')
    p.add_argument('--work', required=True)
    p.add_argument('--methods', required=True)
    p.add_argument('--n', type=int, default=RDR_N)
    p.add_argument('--threads', type=int, default=1)
    p = sub.add_parser('report')
    p.add_argument('--work', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--common', default='snipar_rel,lin_FS,glaive,tm,tm_tilt')
    a = ap.parse_args(argv)
    {'prepare': stage_prepare, 'calls': stage_calls, 'run': stage_run, 'rdr': stage_rdr,
     'report': stage_report}[a.cmd](a)


if __name__ == '__main__':
    main()
