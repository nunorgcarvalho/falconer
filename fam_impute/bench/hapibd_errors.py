r"""Error profile of the cohort's IBD caller (hap-IBD at the h2est pipeline's settings) on simulated
genotypes, as start values for J-3's error model of called segments (thesisMgr
notes/fam_impute/J3_soft_evidence_design.md: edits S, F, U, G and the reach W).
Simulated data only; aggregates only.

Populations are popstatgensim profiles: `rm` is `random_mating@1` sampled by
`generations@1(fractions=(0.2, 0.35, 0.6))` as in `j0_headroom.POPS`, and `ukb` is the
`ukb_like@3` simulation profile. The genome is `GenomeMap.human_like` at the density of the
cohort's phased array (716,197 sites, about 200 per cM). Two kinds of founders:

* ``pinned``: the profile's own founders (independent alleles at U(0.05, 0.95) frequencies).
* ``ld``: the profile's spec with only the founders replaced by popstatgensim's `Copying`
  founders (linkage disequilibrium from a panel of 16 haplotypes, 300 switches per Morgan) on an
  `Independent` base whose frequencies are resampled from an allele-frequency file (``--afreq``,
  a plink2 ``.afreq``; aggregate frequencies only). The override is recorded in the output.
* ``ld_post``: the same law for populations too large for `Copying` (it draws every founder
  eagerly: founders x 2 x sites bytes). The population is built with the profile's own (lazy)
  founders; then, per chromosome, the founder haplotypes the cohort's mosaics use (`origin`)
  get alleles from a `Copying` draw of just that many haplotypes. Founder haplotypes copy the
  panel independently, so this has the distribution of ``ld`` on the cohort.

Error conditions applied to the decoded haplotypes before calling:

* ``clean``: none (the founders' haplotypes as simulated, phase known).
* ``ph1``, ``ph3``: phase switch errors at 0.1% or 0.3% of each person's heterozygous sites, plus
  allele errors at 1e-4 per allele.
* ``ph1_m2``: ``ph1`` called at 2 cM instead of 4.

hap-IBD runs as in h2est/scripts/05_intermediates/IBD_hapibd/01_run_hapibd_array.sbatch:
``min-seed=4 min-output=4`` and otherwise its defaults, on a phased VCF per chromosome (the
pipeline's wrapper streams the same VCF from plink2 pfiles; the caller sees the same input).

Scoring is per pair of cohort members, against the exact IBD segments of
`cohort.relatedness.ibd_segments_among`, at the pair level (the union of the four haplotype
pairings, what J-3's unphased pair codes see), plus IBD2 and haplotype labels.

    python3 fam_impute/bench/hapibd_errors.py run --pop rm --founders ld --afreq F --work W
    python3 fam_impute/bench/hapibd_errors.py score --work W [--cond clean,ph1]
    python3 fam_impute/bench/hapibd_errors.py report --work W1,W2,... [--md out.md]

popstatgensim through PYTHONPATH (its src/ directory).
"""
import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

N_SITES = 716197             # sites of the cohort's phased array over chromosomes 1-22
POPS = {
    'rm': dict(pop='random_mating@1', n=6000, fractions=(0.2, 0.35, 0.6)),
    'ukb': dict(sim='ukb_like@3', n_cohort=8000),
}
LD = dict(panel_size=16, switches_per_morgan=300.0)
CONDS = {
    'clean': dict(min_cm=4.0),
    'ph1': dict(min_cm=4.0, switch=1e-3, allele=1e-4),
    'ph3': dict(min_cm=4.0, switch=3e-3, allele=1e-4),
    'ph1_m2': dict(min_cm=2.0, switch=1e-3, allele=1e-4, data='ph1'),
}
JAR = os.path.expanduser('~/my_software/hap-ibd/hap-ibd.jar')
TRUTH_MIN_CM = 0.5           # true segments shorter than this are not kept (they never matter)
W_CM = 2.5                   # J-3's default reach
TOUCH_CM = 0.02              # called pieces closer than this (a few markers) are one run
LEN_BINS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 1e9)


def log(*a):
    print('[%s]' % time.strftime('%H:%M:%S'), *a, flush=True)


# ---- simulation ----------------------------------------------------------------------------------

def _afs(path, n, rng):
    """`n` frequencies resampled from the polymorphic sites of a plink2 .afreq (aggregate)."""
    import pandas as pd
    a = pd.read_csv(path, sep='\t')['ALT_FREQS'].to_numpy(float)
    a = a[(a > 0) & (a < 1)]
    return rng.choice(a, size=n, replace=True), a


def _population(label, n, seed, gmap, founders):
    """Build the population of profile `label` at `n` per generation, optionally with the
    founders of its spec replaced (recorded in the build record's notes)."""
    from popstatgensim import profiles
    from popstatgensim.profiles.build import RECORD_KEY
    from popstatgensim.simulation.population import Population
    from popstatgensim.study.spec import PopulationSpec
    P = profiles.population(label)
    ps, record = P._prepare(n, seed, True, {'genome': gmap})
    d = ps.to_dict()
    d['storage'] = 'mosaic'
    note = None
    if founders is not None:
        founders = dict(founders)
        founders['base'] = dict(founders['base'], n=d['founders']['n'])
        d['founders'] = founders
        note = ('bench override: founders replaced by %s (panel_size %d, %g switches per Morgan) '
                'on an independent base with resampled array frequencies'
                % (founders['kind'], founders['panel_size'], founders['switches_per_morgan']))
    pop = Population.from_spec(PopulationSpec.from_dict(d))
    rec = record.to_dict()
    if note:
        rec['notes'] = list(rec.get('notes', ())) + [note]
    pop._initial[RECORD_KEY] = rec
    return pop


def simulate(pop_key, seed, founders_kind, afreq, scale):
    import popstatgensim as psg
    from popstatgensim import profiles
    from vs_popstatgensim import profile_records
    P = POPS[pop_key]
    gmap = psg.GenomeMap.human_like(N_SITES)
    fspec, afs_note, freq = None, None, None
    if founders_kind in ('ld', 'ld_post'):
        rng = np.random.default_rng(seed + 77)
        freq, src = _afs(afreq, N_SITES, rng)
        if founders_kind == 'ld':
            fspec = dict(kind='copying', base=dict(kind='independent', afs=freq), **LD)
        maf = np.minimum(src, 1 - src)
        afs_note = dict(source_sites=int(src.size), mean_2pq=float(np.mean(2 * src * (1 - src))),
                        maf_hist_edges=[0, .001, .005, .01, .05, .1, .2, .3, .4, .5],
                        maf_hist=np.histogram(maf, [0, .001, .005, .01, .05, .1, .2, .3, .4, .5])[0]
                        .tolist())
    if 'sim' in P:
        S = profiles.simulation(P['sim'])
        n_cohort = int(P['n_cohort'] * scale)
        seeds = S._seeds(seed, None, None)
        n = S.population_size(n_cohort)
        pop = _population(S.population_profile.label, n, seeds['population'], gmap, fspec)
        sc = S.cohort(n_cohort, pop=pop, sampling_seed=seeds['sampling'])
    else:
        pop = _population(P['pop'], int(P['n'] * scale), seed, gmap, fspec)
        sc = profiles.ascertainment('generations@1', fractions=P['fractions']).sample(
            pop, seed=seed + 1000)
    rec = profile_records(sc)
    rec['bench'] = dict(founders=founders_kind, ld=LD if freq is not None else None,
                        afs=afs_note, n_sites=N_SITES, genome='human_like')
    if founders_kind == 'ld_post':
        rec['bench']['note'] = ('founder alleles of the haplotypes used by the cohort replaced per '
                                'chromosome by a Copying draw (see the module docstring)')
    cohort = sc.cohort
    return cohort.pop, np.sort(np.asarray(cohort.idx)), rec, freq


def ld_haplotypes(pop, idx, sites, freq, rng, block=4096):
    """(n, 2, m) haplotypes of `idx` at one chromosome's `sites`, with the founder haplotypes
    the cohort uses drawn from `Copying` founders (`ld_post`)."""
    import popstatgensim as psg
    from popstatgensim.founders import Copying, Independent
    gm = pop.genome.map
    used = None
    for b in range(0, sites.size, block):
        o = pop.genome.origin(idx, sites[b:b + block])
        if used is None:
            used = np.zeros(int(o.max()) + 1, bool)
        elif o.max() >= used.size:
            used = np.concatenate([used, np.zeros(int(o.max()) + 1 - used.size, bool)])
        used[o.ravel()] = True
    comp = np.cumsum(used) - 1
    k = int(used.sum())
    sub = psg.GenomeMap.from_arrays(np.zeros(sites.size, np.int32), np.asarray(gm.pos_bp)[sites],
                                    np.asarray(gm.pos_cm)[sites],
                                    np.asarray(gm.chrom_cm)[[int(np.asarray(gm.chrom)[sites[0]])]])
    F = Copying(base=Independent(n=(k + 1) // 2, afs=freq[sites]), **LD).generate(sub, rng)
    A = F.haplotypes
    h = np.empty((idx.size, 2, sites.size), np.uint8)
    for b in range(0, sites.size, block):
        o = comp[pop.genome.origin(idx, sites[b:b + block])]
        Ab = A.block(b, min(b + block, sites.size))
        h[:, :, b:b + block] = Ab[o, np.arange(Ab.shape[1])]
    return h, k


# ---- calling -------------------------------------------------------------------------------------

def _errors(h, switch, allele, rng):
    """Phase switches at a share `switch` of each person's heterozygous sites and allele errors
    at `allele` per allele, on (n, 2, m) haplotypes (in place)."""
    if switch:
        het = h[:, 0] != h[:, 1]
        sw = het & (rng.random(het.shape) < switch)
        flip = (np.cumsum(sw, axis=1) & 1).astype(bool)
        a = h[:, 0].copy()
        h[:, 0] = np.where(flip, h[:, 1], h[:, 0])
        h[:, 1] = np.where(flip, a, h[:, 1])
    if allele:
        e = rng.random(h.shape) < allele
        h ^= e.astype(h.dtype)
    return h


def write_vcf(path, h, chrom_name, pos_bp, ids):
    n, _, m = h.shape
    with open(path, 'wb') as f:
        f.write(b'##fileformat=VCFv4.2\n##contig=<ID=%s>\n' % chrom_name.encode())
        f.write(('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n#CHROM\tPOS\tID\t'
                 'REF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t' + '\t'.join(ids) + '\n').encode())
        buf = np.empty((n, 4), np.uint8)
        buf[:, 1] = ord('|')
        buf[:, 3] = ord('\t')
        step = 2048
        for b in range(0, m, step):
            hb = h[:, :, b:b + step]
            out = []
            for k in range(hb.shape[2]):
                buf[:, 0] = hb[:, 0, k] + 48
                buf[:, 2] = hb[:, 1, k] + 48
                row = buf.tobytes()[:-1]
                out.append(b'%s\t%d\tv%d\tA\tC\t.\tPASS\t.\tGT\t' % (
                    chrom_name.encode(), pos_bp[b + k], b + k) + row + b'\n')
            f.write(b''.join(out))


def write_map(path, chrom_name, pos_cm, pos_bp):
    with open(path, 'w') as f:
        for c, b in zip(pos_cm, pos_bp):
            f.write('%s\t.\t%.6f\t%d\n' % (chrom_name, c, b))


def _save(path, **arrays):
    """np.savez through a temporary name (parallel array tasks write identical files)."""
    tmp = '%s.%d.npz' % (path[:-4], os.getpid())
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def stage_run(a):
    os.makedirs(a.work, exist_ok=True)
    t0 = time.time()
    pop, idx, rec, freq = simulate(a.pop, a.seed, a.founders, a.afreq, a.scale)
    n = idx.size
    tmpj = os.path.join(a.work, 'profiles.json.%d' % os.getpid())
    with open(tmpj, 'w') as f:
        json.dump(rec, f, indent=1, default=str)
    os.replace(tmpj, os.path.join(a.work, 'profiles.json'))
    log('%s/%s seed %d: cohort %d (%.0f s)' % (a.pop, a.founders, a.seed, n, time.time() - t0))
    from popstatgensim.cohort.relatedness import ibd_segments_among
    hs = ibd_segments_among(pop, idx, min_cm=TRUTH_MIN_CM)
    row = np.empty(int(idx.max()) + 1, np.int64)
    row[idx] = np.arange(n)
    _save(os.path.join(a.work, 'truth.npz'), i=row[np.asarray(hs.i)], j=row[np.asarray(hs.j)],
             hi=np.asarray(hs.hap_i), hj=np.asarray(hs.hap_j), chrom=np.asarray(hs.chrom),
             s=np.asarray(hs.start_cm, float), e=np.asarray(hs.end_cm, float), n=n)
    log('truth: %d haplotype segments >= %.1f cM (%.0f s)' % (hs.i.size, TRUTH_MIN_CM, time.time() - t0))
    gm = pop.genome.map
    chrom = np.asarray(gm.chrom)
    pos_cm, pos_bp = np.asarray(gm.pos_cm, float), np.asarray(gm.pos_bp, np.int64)
    _save(os.path.join(a.work, 'map.npz'), chrom=chrom, pos_cm=pos_cm, pos_bp=pos_bp,
             chrom_cm=np.asarray(gm.chrom_cm, float))
    ids = ['s%d' % k for k in range(n)]
    conds = a.cond.split(',')
    chroms = range(int(chrom.max()) + 1) if a.chroms is None else [int(c) - 1 for c in a.chroms.split(',')]
    tmp = os.path.join(a.work, 'tmp_%d' % os.getpid())
    os.makedirs(tmp, exist_ok=True)
    for c in chroms:
        sites = np.flatnonzero(chrom == c)
        name = str(c + 1)
        if a.founders == 'ld_post':
            h0, k = ld_haplotypes(pop, idx, sites, freq, np.random.default_rng([a.seed, c, 99]))
            log('chr%s: %d founder haplotypes used, drawn from Copying' % (name, k))
        else:
            h0 = pop.genome.haplotypes(idx, sites)
        mp = os.path.join(tmp, 'chr%s.map' % name)
        write_map(mp, name, pos_cm[sites], pos_bp[sites])
        data_done = {}
        for cond in conds:
            C = CONDS[cond]
            dkey = C.get('data', cond)
            vcf = os.path.join(tmp, '%s.chr%s.vcf' % (dkey, name))
            if dkey not in data_done:
                rng = np.random.default_rng([a.seed, c, sorted(CONDS).index(dkey)])
                h = _errors(h0.copy(), C.get('switch', 0.0), C.get('allele', 0.0), rng)
                write_vcf(vcf, h, name, pos_bp[sites], ids)
                del h
                data_done[dkey] = vcf
            od = os.path.join(a.work, cond)
            os.makedirs(od, exist_ok=True)
            mc = '%g' % C['min_cm']
            cmd = ['java', '-Xmx%dg' % a.java_gb, '-jar', JAR, 'gt=' + vcf, 'map=' + mp,
                   'out=' + os.path.join(od, 'chr' + name), 'min-seed=' + mc, 'min-output=' + mc,
                   'nthreads=%d' % a.threads]
            t1 = time.time()
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            log('chr%s %s: hap-IBD %.0f s' % (name, cond, time.time() - t1))
        for v in data_done.values():
            os.remove(v)
        os.remove(mp)
    shutil.rmtree(tmp, ignore_errors=True)
    log('run done (%.0f s)' % (time.time() - t0))


# ---- scoring -------------------------------------------------------------------------------------

def _read_calls(work, cond, mp):
    """Called haplotype segments of a condition: rows i < j, haplotypes 0/1, chrom 0-based, cM."""
    I, J, HI, HJ, CH, S, E = [], [], [], [], [], [], []
    chrom = mp['chrom']
    for c in range(int(chrom.max()) + 1):
        f = os.path.join(work, cond, 'chr%d.ibd.gz' % (c + 1))
        if not os.path.exists(f):
            continue
        sel = chrom == c
        pb, pc = mp['pos_bp'][sel], mp['pos_cm'][sel]
        rows = []
        with gzip.open(f, 'rt') as fh:
            for line in fh:
                x = line.split('\t')
                rows.append((int(x[0][1:]), int(x[1]) - 1, int(x[2][1:]), int(x[3]) - 1,
                             int(x[5]), int(x[6])))
        if not rows:
            continue
        r = np.array(rows, np.int64)
        sw = r[:, 0] > r[:, 2]
        i = np.where(sw, r[:, 2], r[:, 0])
        j = np.where(sw, r[:, 0], r[:, 2])
        hi = np.where(sw, r[:, 3], r[:, 1])
        hj = np.where(sw, r[:, 1], r[:, 3])
        I.append(i); J.append(j); HI.append(hi); HJ.append(hj)
        CH.append(np.full(i.size, c)); S.append(np.interp(r[:, 4], pb, pc)); E.append(np.interp(r[:, 5], pb, pc))
    cat = (lambda L, t: np.concatenate(L).astype(t) if L else np.zeros(0, t))
    return dict(i=cat(I, np.int64), j=cat(J, np.int64), hi=cat(HI, np.int64), hj=cat(HJ, np.int64),
                chrom=cat(CH, np.int64), s=cat(S, float), e=cat(E, float))


def _union(s, e, touch):
    """Merge intervals sorted by start that overlap or lie within `touch` cM of each other."""
    out = []
    for a, b in zip(s, e):
        if out and a <= out[-1][1] + touch:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _ibd2(seg):
    """IBD2 runs of one pair-chromosome from haplotype segments (hi, hj, s, e): where two segments
    on disjoint haplotypes overlap."""
    out = []
    for x in range(len(seg)):
        for y in range(x + 1, len(seg)):
            a, b = seg[x], seg[y]
            if a[0] != b[0] and a[1] != b[1]:
                lo, hi = max(a[2], b[2]), min(a[3], b[3])
                if hi > lo:
                    out.append((lo, hi))
    out.sort()
    return _union([o[0] for o in out], [o[1] for o in out], TOUCH_CM)


def _groups(d):
    key = (d['i'] * 1_000_003 + d['j']) * 32 + d['chrom']
    o = np.lexsort((d['s'], key))
    k = key[o]
    cut = np.flatnonzero(k[1:] != k[:-1]) + 1
    st = np.concatenate([[0], cut])
    en = np.concatenate([cut, [k.size]])
    return {int(k[a]): o[a:b] for a, b in zip(st, en)}


def score(work, cond):
    t0 = time.time()
    T = dict(np.load(os.path.join(work, 'truth.npz')))
    mp = dict(np.load(os.path.join(work, 'map.npz')))
    n = int(T['n'])
    C = _read_calls(work, cond, mp)
    m = CONDS[cond]['min_cm']
    chrom_cm = mp['chrom_cm']
    called = np.array([os.path.exists(os.path.join(work, cond, 'chr%d.ibd.gz' % (c + 1)))
                       for c in range(chrom_cm.size)])
    keep = called[T['chrom']]
    T = {k: (v[keep] if isinstance(v, np.ndarray) and v.shape == keep.shape else v) for k, v in T.items()}
    gT, gC = _groups(T), _groups(C)
    # pair classes: whether the pair has a true pair-level run >= m anywhere
    related = set()
    runs_T = {}
    for k, o in gT.items():
        r = _union(T['s'][o], T['e'][o], 1e-9)
        runs_T[k] = r
        if any(b - a >= m for a, b in r):
            related.add(k // 32)
    out = dict(true_len=[], true_det=[], true_cov=[], true_ncall=[],
               end_d=[], end_side=[], end_len=[], end_bridge=[], end_pos=[], end_pair=[],
               gap_len=[], gap_true_len=[], gap_lo=[], gap_hi=[], gap_pair=[],
               false_len=[], false_related=[], over_len=[],
               ibd2_true_len=[], ibd2_det=[], ibd2_ibd1det=[], ibd2_false_len=[],
               lab_len=[], lab_changes=[], lab_wrong_len=[], lab_cov=[])
    for k in set(gT) | set(gC):
        c = k % 32
        L = chrom_cm[c]
        tr = runs_T.get(k, [])
        oc = gC.get(k)
        cr = _union(C['s'][oc], C['e'][oc], TOUCH_CM) if oc is not None else []
        # true runs
        for a, b in tr:
            ov = [(x, y) for x, y in cr if y > a and x < b]
            out['true_len'].append(b - a)
            out['true_det'].append(bool(ov))
            out['true_cov'].append(sum(min(y, b) - max(x, a) for x, y in ov))
            out['true_ncall'].append(len(ov))
            if not ov:
                continue
            for x0, y0 in zip(ov[:-1], ov[1:]):
                out['gap_len'].append(y0[0] - x0[1])
                out['gap_true_len'].append(b - a)
                out['gap_lo'].append(x0[1])
                out['gap_hi'].append(y0[0])
                out['gap_pair'].append(k)
            # ends (outward positive); a call that also overlaps another true run bridges it
            first, last = ov[0], ov[-1]
            for side, d, call, edge in ((0, a - first[0], first, a <= 1e-6),
                                        (1, last[1] - b, last, b >= L - 1e-6)):
                if edge:
                    continue
                br = sum(1 for p, q in tr if q > call[0] and p < call[1]) > 1
                out['end_d'].append(d)
                out['end_side'].append(side)
                out['end_len'].append(b - a)
                out['end_bridge'].append(br)
                out['end_pos'].append(call[0] if side == 0 else call[1])
                out['end_pair'].append(k)
        # false calls (no overlap with any true run of the pair, at >= TRUTH_MIN_CM)
        for x, y in cr:
            if not any(q > x and p < y for p, q in tr):
                out['false_len'].append(y - x)
                out['false_related'].append((k // 32) in related)
        # IBD2
        if oc is not None or k in gT:
            ts = [(T['hi'][q], T['hj'][q], T['s'][q], T['e'][q]) for q in gT.get(k, [])]
            cs = [(C['hi'][q], C['hj'][q], C['s'][q], C['e'][q]) for q in (oc if oc is not None else [])]
            t2, c2 = _ibd2(ts), _ibd2(cs)
            for a, b in t2:
                out['ibd2_true_len'].append(b - a)
                out['ibd2_det'].append(any(y > a and x < b for x, y in c2))
                out['ibd2_ibd1det'].append(any(y > a and x < b for x, y in cr))
            for x, y in c2:
                if not any(q > x and p < y for p, q in t2):
                    out['ibd2_false_len'].append(y - x)
            # haplotype labels on true IBD1-only haplotype segments >= m
            if not t2 and cs:
                for hi_, hj_, a, b in ts:
                    if b - a < m:
                        continue
                    pieces = sorted((max(x, a), min(y, b), (p, q)) for p, q, x, y in cs if y > a and x < b)
                    if not pieces:
                        continue
                    labs = [z[2] for z in pieces]
                    out['lab_len'].append(b - a)
                    out['lab_changes'].append(sum(1 for u, v in zip(labs[:-1], labs[1:]) if u != v))
                    out['lab_wrong_len'].append(sum(y - x for x, y, l in pieces if l != (hi_, hj_)))
                    out['lab_cov'].append(sum(y - x for x, y, l in pieces))
    res = {k: np.asarray(v) for k, v in out.items()}
    res['n'] = n
    res['n_related_pairs'] = len(related)
    res['genome_M'] = float(chrom_cm[called].sum()) / 100.0
    res['min_cm'] = m
    res['n_calls'] = C['i'].size
    np.savez(os.path.join(work, 'score_%s.npz' % cond), **res)
    log('scored %s: %d calls, %d true runs (%.0f s)' % (cond, C['i'].size, res['true_len'].size, time.time() - t0))


def stage_score(a):
    for cond in a.cond.split(','):
        if os.path.isdir(os.path.join(a.work, cond)):
            score(a.work, cond)


# ---- report --------------------------------------------------------------------------------------

def summarize(R):
    m = float(R['min_cm'])
    n = int(R['n'])
    pairs = n * (n - 1) / 2
    GM = float(R['genome_M'])
    d = R['end_d'][~R['end_bridge'].astype(bool)]
    ad = np.abs(d)
    core = ad[ad <= W_CM]
    b = float(core.mean())                           # Laplace scale within the reach
    sd = float(np.sqrt(2) * b)
    tl, det = R['true_len'], R['true_det'].astype(bool)
    # kappa: MLE of P(miss | l) = exp(-kappa (l - m)) for l > m
    sel = tl > m
    x, miss = tl[sel] - m, ~det[sel]
    kap = _kappa(x, miss)
    detL = float(tl[det].sum()) / 100.0
    rel = R['false_related'].astype(bool)
    nrel = int(R['n_related_pairs'])
    S = dict(
        n=n, pairs=pairs, calls=int(R['n_calls']), min_cm=m,
        end_n=int(d.size), end_bridged=int(R['end_bridge'].sum()),
        end_mean=float(d.mean()), end_median=float(np.median(d)), end_sd_raw=float(d.std()),
        end_q=[float(q) for q in np.quantile(d, [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])],
        end_b=b, end_sd_laplace=sd, rho=100.0 / b,
        end_mean_in_reach=float(d[ad <= W_CM].mean()),
        tail_2sd=float((ad > 2 * sd).mean()), tail_3sd=float((ad > 3 * sd).mean()),
        tail_5sd=float((ad > 5 * sd).mean()), tail_W=float((ad > W_CM).mean()),
        tail_W_in=float((d < -W_CM).mean()), tail_W_out=float((d > W_CM).mean()),
        tail_5cm_in=float((d < -5).mean()),
        laplace_tail_5sd=float(np.exp(-5 * np.sqrt(2))),
        w999=float(np.quantile(ad, 0.999)), w99=float(np.quantile(ad, 0.99)),
        long_trunc_per_M=float((d < -W_CM).sum()) / detL,
        miss_by_len=[(LEN_BINS[k], LEN_BINS[k + 1], int(((tl >= LEN_BINS[k]) & (tl < LEN_BINS[k + 1])).sum()),
                      float(1 - det[(tl >= LEN_BINS[k]) & (tl < LEN_BINS[k + 1])].mean())
                      if ((tl >= LEN_BINS[k]) & (tl < LEN_BINS[k + 1])).any() else float('nan'))
                     for k in range(len(LEN_BINS) - 1)],
        kappa_per_cm=kap,
        u2=_u2(x, miss),
        trunc_excess_mean=float((-d[d < -W_CM] - W_CM).mean()) if (d < -W_CM).any() else float('nan'),
        trunc_q=[float(q) for q in np.quantile(-d[d < -W_CM], [0.5, 0.9, 0.99])] if (d < -W_CM).any() else [],
        inward_tail_share=float((d < -2 * sd).mean() - (d > 2 * sd).mean()),
        coverage=float(R['true_cov'][det].sum() / tl[det].sum()),
        gaps=int(R['gap_len'].size),
        gamma_per_cm=float(R['gap_len'].size) / float(tl[det].sum()),
        gap_mean=float(R['gap_len'].mean()) if R['gap_len'].size else float('nan'),
        gap_q=[float(q) for q in np.quantile(R['gap_len'], [0.5, 0.9, 0.99])] if R['gap_len'].size else [],
        false_n=int(R['false_len'].size), false_rel=int(rel.sum()),
        false_rate_unrel=float((~rel).sum()) / ((pairs - nrel) * GM),
        false_rate_rel=float(rel.sum()) / (max(nrel, 1) * GM),
        false_rate_all=float(R['false_len'].size) / (pairs * GM),
        false_mean_excess=float((R['false_len'] - m).mean()) if R['false_len'].size else float('nan'),
        false_q=[float(q) for q in np.quantile(R['false_len'], [0.5, 0.9, 0.99])] if R['false_len'].size else [],
        n_related=nrel,
        ibd2_n=int((R['ibd2_true_len'] >= m).sum()),
        ibd2_q2=float(1 - R['ibd2_det'][(R['ibd2_true_len'] >= m) & R['ibd2_ibd1det'].astype(bool)].mean())
        if ((R['ibd2_true_len'] >= m) & R['ibd2_ibd1det'].astype(bool)).any() else float('nan'),
        ibd2_false=int(R['ibd2_false_len'].size),
        lab_switch_per_cm=float(R['lab_changes'].sum()) / float(R['lab_cov'].sum()) if R['lab_cov'].size else float('nan'),
        lab_wrong_share=float(R['lab_wrong_len'].sum()) / float(R['lab_cov'].sum()) if R['lab_cov'].size else float('nan'),
    )
    return S


def _binned(x, miss, width=0.05):
    """Counts of (trials, misses) on bins of x (cM) of `width`, with the bins' mean x."""
    b = np.floor(x / width).astype(np.int64)
    n = np.bincount(b)
    k = np.bincount(b, weights=miss.astype(float))
    sx = np.bincount(b, weights=x)
    ok = n > 0
    return sx[ok] / n[ok], n[ok].astype(float), k[ok]


def _fit_u(x, miss, p0_grid):
    """MLE of (pi0, kappa) in P(miss) = pi0 exp(-kappa x), x = l - m > 0, on binned counts."""
    xb, n, k = _binned(x, miss)
    best = (-np.inf, 1.0, 0.0)
    for p0 in p0_grid:
        lo, hi = 1e-4, 50.0
        for _ in range(60):
            kap = 0.5 * (lo + hi)
            p = np.minimum(p0 * np.exp(-kap * xb), 1 - 1e-12)
            g = np.sum(-k * xb + (n - k) * xb * p / (1 - p))
            lo, hi = (kap, hi) if g > 0 else (lo, kap)
        p = np.minimum(p0 * np.exp(-kap * xb), 1 - 1e-12)
        ll = float(np.sum(k * np.log(p) + (n - k) * np.log1p(-p)))
        if ll > best[0]:
            best = (ll, float(p0), float(kap))
    return best[1], best[2]


def _u2(x, miss):
    return list(_fit_u(x, miss, np.linspace(0.01, 1.0, 100)))


def _kappa(x, miss):
    """kappa of J-3's law (pi0 = 1)."""
    return 0.0 if not miss.any() else _fit_u(x, miss, [1.0])[1]


def stage_report(a):
    rows = []
    for w in a.work.split(','):
        with open(os.path.join(w, 'profiles.json')) as f:
            rec = json.load(f)
        for cond in CONDS:
            p = os.path.join(w, 'score_%s.npz' % cond)
            if os.path.exists(p):
                S = summarize(dict(np.load(p)))
                S.update(work=os.path.basename(w.rstrip('/')), cond=cond,
                         profile=rec['population']['profile'])
                rows.append(S)
    with open(a.json or os.path.join(a.work.split(',')[0], 'summary.json'), 'w') as f:
        json.dump(rows, f, indent=1, default=float)
    L = []
    L.append('| run | cond | m | cohort | calls | end n | bias (cM) | median | Laplace b | sd | rho/M | >W | >W inward | >5 cM inward | >5 sd (Laplace %.3f%%) | 99.9%% abs |'
             % (100 * np.exp(-5 * np.sqrt(2))))
    L.append('|' + '---|' * 16)
    for S in rows:
        L.append('| %s | %s | %g | %d | %d | %d | %+.3f | %+.3f | %.3f | %.3f | %.0f | %.2f%% | %.2f%% | %.3f%% | %.3f%% | %.2f |' % (
            S['work'], S['cond'], S['min_cm'], S['n'], S['calls'], S['end_n'], S['end_mean'],
            S['end_median'], S['end_b'], S['end_sd_laplace'], S['rho'], 100 * S['tail_W'],
            100 * S['tail_W_in'], 100 * S['tail_5cm_in'], 100 * S['tail_5sd'], S['w999']))
    L.append('')
    L.append('| run | cond | miss <2 | 2-3 | 3-4 | 4-5 | 5-6 | 6-8 | 8-10 | 10-15 | 15-20 | >20 cM | kappa/cM | coverage |')
    L.append('|' + '---|' * 14)
    for S in rows:
        mb = {(lo): (cnt, f) for lo, hi, cnt, f in S['miss_by_len']}
        def mm(lo_list):
            c = sum(mb[x][0] for x in lo_list)
            if not c:
                return 'n/a'
            return '%.1f%%' % (100 * sum(mb[x][0] * mb[x][1] for x in lo_list if mb[x][0]) / c)
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %.3f | %.3f |' % (
            S['work'], S['cond'], mm([0, 1]), mm([2]), mm([3]), mm([4]), mm([5]), mm([6]), mm([8]),
            mm([10]), mm([15]), mm([20, 30]), S['kappa_per_cm'], S['coverage']))
    L.append('')
    L.append('| run | cond | false n | in related pairs | rate/pair/M unrelated | rate/pair/M related | mean excess over m (cM) | false len q50/q90/q99 | gaps | gamma per cM shared | gap mean (cM) | gap q50/q90/q99 | long trunc per M detected | IBD2 segs | q2 | false IBD2 | label switches per cM | wrong-label share |')
    L.append('|' + '---|' * 18)
    for S in rows:
        L.append('| %s | %s | %d | %d | %.2e | %.2e | %.2f | %s | %d | %.4f | %.2f | %s | %.4f | %d | %.3f | %d | %.4f | %.3f |' % (
            S['work'], S['cond'], S['false_n'], S['false_rel'], S['false_rate_unrel'], S['false_rate_rel'],
            S['false_mean_excess'], '/'.join('%.1f' % q for q in S['false_q']), S['gaps'],
            S['gamma_per_cm'], S['gap_mean'], '/'.join('%.2f' % q for q in S['gap_q']),
            S['long_trunc_per_M'], S['ibd2_n'], S['ibd2_q2'], S['ibd2_false'],
            S['lab_switch_per_cm'], S['lab_wrong_share']))
    L.append('')
    L.append('| run | cond | S: core sd (cM) | rho/M | bias | ends beyond W | truncation beyond W: mean excess, q50/q90/q99 of depth (cM) | U: kappa/cM (pi0=1) | U: pi0, kappa/cM | F: rate/pair/M, mean excess (cM) | G: gamma/cM, nu/cM | q2 | label switches per cM shared |')
    L.append('|' + '---|' * 13)
    for S in rows:
        L.append('| %s | %s | %.3f | %.0f | %+.3f | %.2f%% | %.2f, %s | %.3f | %.2f, %.3f | %.2e, %.2f | %.4f, %.2f | %.3f | %.4f |' % (
            S['work'], S['cond'], S['end_sd_laplace'], S['rho'], S['end_mean_in_reach'], 100 * S['tail_W'],
            S['trunc_excess_mean'], '/'.join('%.1f' % q for q in S['trunc_q']), S['kappa_per_cm'],
            S['u2'][0], S['u2'][1], S['false_rate_all'], S['false_mean_excess'], S['gamma_per_cm'],
            1.0 / S['gap_mean'] if S['gap_mean'] == S['gap_mean'] and S['gap_mean'] > 0 else float('nan'),
            S['ibd2_q2'], S['lab_switch_per_cm']))
    txt = '\n'.join(L)
    print(txt)
    if a.md:
        with open(a.md, 'w') as f:
            f.write(txt + '\n')


DEPTH_BINS = (0, 0.1, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10, 15, 1e9)
NEAR_CM = 0.1


def _person_events(R, W):
    """Events per (person, chromosome): truncated ends (inward beyond W) and gap edges, with
    the pair they belong to. Returns sorted composite keys, positions and pair keys."""
    keep = ~R['end_bridge'].astype(bool)
    d, pos, pk = R['end_d'][keep], R['end_pos'][keep], R['end_pair'][keep]
    tr = d < -W
    ev_pos = np.concatenate([pos[tr], R['gap_lo'], R['gap_hi']])
    ev_pair = np.concatenate([pk[tr], R['gap_pair'], R['gap_pair']]).astype(np.int64)
    return (pos[tr], pk[tr].astype(np.int64)), (ev_pos, ev_pair)


def _split(pk):
    c = pk % 32
    pair = pk // 32
    return pair // 1_000_003, pair % 1_000_003, c


def _near_share(q_pos, q_pair, ev_pos, ev_pair, shift=0.0):
    """Share of queries (truncated ends) with an event of the same person in another pair on
    the same chromosome within NEAR_CM (queries moved by `shift` cM for a chance baseline)."""
    qi, qj, qc = _split(q_pair)
    ei, ej, ec = _split(ev_pair)
    # each event belongs to both its persons
    p_all = np.concatenate([ei, ej])
    key = (p_all * 32 + np.concatenate([ec, ec])).astype(float)
    pos = np.concatenate([ev_pos, ev_pos])
    pr = np.concatenate([ev_pair, ev_pair]) // 32
    comp = key * 1000.0 + pos
    o = np.argsort(comp, kind='stable')
    comp, pr = comp[o], pr[o]
    hit = np.zeros(q_pos.size, bool)
    qp = q_pos + shift
    for person in (qi, qj):
        base = (person * 32 + qc).astype(float) * 1000.0
        lo = np.searchsorted(comp, base + qp - NEAR_CM, 'left')
        hi = np.searchsorted(comp, base + qp + NEAR_CM, 'right')
        own = q_pair // 32
        for n in np.flatnonzero(hi > lo):
            if not hit[n] and np.any(pr[lo[n]:hi[n]] != own[n]):
                hit[n] = True
    return float(hit.mean()) if hit.size else float('nan')


def stage_coinc(a):
    rows = []
    for w in a.work.split(','):
        for cond in a.cond.split(','):
            p = os.path.join(w, 'score_%s.npz' % cond)
            if not os.path.exists(p):
                continue
            R = dict(np.load(p))
            if 'end_pos' not in R:
                log('%s %s: rescore first (no positions)' % (w, cond))
                continue
            (qp, qk), (ep, ek) = _person_events(R, W_CM)
            d = R['end_d'][~R['end_bridge'].astype(bool)]
            depth = -d
            hist = [float(((depth >= DEPTH_BINS[b]) & (depth < DEPTH_BINS[b + 1])).mean())
                    for b in range(len(DEPTH_BINS) - 1)]
            row = dict(work=os.path.basename(w.rstrip('/')), cond=cond, truncated=int(qp.size),
                       outward=float((d > 0).mean()), depth_hist=hist,
                       near=_near_share(qp, qk, ep, ek),
                       near_null=0.5 * (_near_share(qp, qk, ep, ek, 1.0)
                                        + _near_share(qp, qk, ep, ek, -1.0)))
            rows.append(row)
            log('%s %s: %d truncated ends; near another pair of the same person %.3f (chance %.3f)'
                % (row['work'], cond, qp.size, row['near'], row['near_null']))
    with open(a.json, 'w') as f:
        json.dump(rows, f, indent=1)
    L = ['| run | cond | truncated ends | within %.1f cM of a truncated end or gap edge of the same person in another pair | same, positions moved by 1 cM (chance) |' % NEAR_CM,
         '|---|---|---|---|---|']
    for r in rows:
        L.append('| %s | %s | %d | %.1f%% | %.1f%% |' % (r['work'], r['cond'], r['truncated'],
                                                          100 * r['near'], 100 * r['near_null']))
    L.append('')
    lab = ['%g-%g' % (DEPTH_BINS[b], DEPTH_BINS[b + 1]) for b in range(len(DEPTH_BINS) - 2)] + ['>15']
    L.append('| run | cond | outward | ' + ' | '.join(lab) + ' cM inward |')
    L.append('|' + '---|' * (len(lab) + 3))
    for r in rows:
        L.append('| %s | %s | %.1f%% | ' % (r['work'], r['cond'], 100 * r['outward'])
                 + ' | '.join('%.2f%%' % (100 * h) for h in r['depth_hist']) + ' |')
    txt = '\n'.join(L)
    print(txt)
    if a.md:
        with open(a.md, 'w') as f:
            f.write(txt + '\n')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    r = sub.add_parser('run')
    r.add_argument('--pop', required=True, choices=sorted(POPS))
    r.add_argument('--founders', default='ld', choices=('pinned', 'ld', 'ld_post'))
    r.add_argument('--afreq')
    r.add_argument('--seed', type=int, default=1)
    r.add_argument('--scale', type=float, default=1.0)
    r.add_argument('--cond', default='clean,ph1,ph3,ph1_m2')
    r.add_argument('--chroms', default=None, help='1-based, comma separated (default all)')
    r.add_argument('--threads', type=int, default=4)
    r.add_argument('--java-gb', type=int, default=12)
    r.add_argument('--work', required=True)
    s = sub.add_parser('score')
    s.add_argument('--work', required=True)
    s.add_argument('--cond', default=','.join(CONDS))
    p = sub.add_parser('report')
    p.add_argument('--work', required=True)
    p.add_argument('--md')
    p.add_argument('--json')
    q = sub.add_parser('coinc', help='truncations shared across pairs of one person; depth histogram')
    q.add_argument('--work', required=True)
    q.add_argument('--cond', default='ph1,ph3,ph1_m2')
    q.add_argument('--json', required=True)
    q.add_argument('--md')
    a = ap.parse_args()
    if a.stage == 'run':
        if a.founders != 'pinned' and not a.afreq:
            ap.error('--founders ld needs --afreq')
        stage_run(a)
        if a.chroms is None:
            stage_score(argparse.Namespace(work=a.work, cond=a.cond))
    elif a.stage == 'score':
        stage_score(a)
    elif a.stage == 'coinc':
        stage_coinc(a)
    else:
        stage_report(a)


if __name__ == '__main__':
    main()
