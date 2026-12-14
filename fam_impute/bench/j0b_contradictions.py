#!/usr/bin/env python3
r"""J-0b: census of the contradictions of the strict transmission chain on called IBD segments
under the true pedigree (notes/fam_impute/joint_pedimpute_transmission.md, sections 3 and 8).
Simulated data only; aggregates only.

Populations: J-0's (`j0_headroom.simulate`: rm, dense, bn05_sparse and the UK Biobank-like preset
on a human-like genome of 22 chromosomes, sex-averaged map), the true pedigree of
`fam_impute_input(cohort, window=3)`, and a random sample of couples with a latent member and a
genotyped child, as TM-2's bench.  Each couple is traced with TM-2's `trace_couple` (degree cap 3,
fallback to 2 per chromosome, pairs related outside the window masked, on_contradiction='restart'
with reporting): a chromosome with any contradiction is one that on_contradiction='fail' would
fail.

**Called segments.**  popstatgensim's hap-IBD export is the exact haplotype segments of at least a
threshold length (2 cM by default; h2est runs hap-IBD at 4).  It has no other error, so the bench
adds the errors a real caller makes, one kind at a time (`CALLS`), each piece of every called
segment keeping its provenance (the true segment it came from, or none for a false one):
  * threshold: segments shorter than `min_cm` are missed (applied last, to every piece);
  * switch: switch errors of the phasing, a Poisson process per person and chromosome at
    `switch_per_cm`; a segment is cut at every switch of either person, the pieces after a
    switch carry the swapped haplotype index, and pieces below the threshold are lost.  At the
    phased level the label model is told the true switch rate;
  * end: each end of each piece moves by a normal error of sd `end_sd` cM;
  * false: background or false segments, `false_rate` per pair per genome (35.6 Morgans) on every
    genotyped pair of the couple's window, uniform position and haplotypes, length the threshold
    plus an exponential of mean `false_mean` cM;
  * `tol_cm` > 0 merges breakpoints closer than it into windows (design 3.4) with `kmax` events.
At the phased level every person's haplotype indices are also flipped at random per chromosome
(as `randomize_phase`), in the truth and the calls alike.

**Attribution.**  A contradiction is a dropped interval (no state matches its observation) or a
restart at a breakpoint (no state compatible with the next interval is reachable by the events
allowed).  For each one, the pairs of the window (not masked) whose called pair code differs from
the code of their true segments within the event (dropped interval) or within `eps_cm` of it
(restart) are found, and each such pair's difference is classified by provenance: 'false' (a false
segment is active), 'end' (a called piece extends past its true segment, or a true segment is
missing near its end after the jitter), 'short' (a true segment below the threshold), 'switch' (a
true segment cut or relabeled by a switch error), else 'other'.  An event with no such pair is
'none' (the model: relatedness outside the pedigree used, or a limit of the chain).  Each pair is
also given its true relationship (popstatgensim `pair_types`).  Per error item (a false segment,
a missed short segment, a jittered piece, a switched segment) the bench records whether it was
behind a contradiction, so the share of items that cause one is reported independently of the
rates chosen.  Exposure per relationship (pairs, pair-cM and called segments of the unmasked
window pairs) gives the denominators.

With --truth, the weight of the true configuration at sites away from interval ends (TM-2's
truth check) measures what the chain's posterior loses on called segments where it did not
contradict.

**Soft evidence (J-3).**  `--soft S|SFG|SFGU|SFGU-lazy|ST|SFGT|SFGTU|SFGTU-lazy|SFGTU-pp` (-pp:
T and G per pair, not coupled by person) runs the chain
on edited observations (`transmission._soft`) with the error model's start values matched to
the call model.  For the assumed call models (`ASSUMED`): end error Laplace with rate 283 per
Morgan (0.5 cM) and reach 2.5 cM, gaps and misses as the design first assumed.  For the
measured ones ('meas', 'meas2': the caller census `J3_caller_errors.md`, where a phase switch
per person at 0.033 per cM drops the short pieces of segments): `SoftModel`'s defaults, the
measured start values.  In both, false runs at `false_rate` per pair per genome (1 when the
call model has none) with lengths beyond the threshold of mean `false_mean` cM, the call's
threshold as the caller's minimum length, and the switch charge of T and G a person's switch
rate (T and G coupled by person, design 9.1).  Each chromosome also records its
live states (summed over sites), the most live, the search steps and the chain that finished.

**Masked regions (J-3c, design section 11).**  On real data most calls fall in a few percent of
the genetic length (centromeres, map gaps), which the pipeline masks.  The call models with
'art' inject such artifacts: on every chromosome two regions (`art_regions`: around 40% and
80% of its length, each 3% of it and at least m + 1 cM), and artifact calls in them on random
pairs of the window, as many as `art` / (1 - `art`) times the chromosome's real calls (78% of
calls in 6% of the length, as measured), each of length m plus an exponential of mean 1 cM
inside its region, and a share `art_spill` reaching up to 0.5 cM past an edge (none in the
'art0' models).  With 'mask'
the chain gets the regions as masked regions (`build_track`'s `masked_regions`; calls whose
midpoint lies in a region dropped, the others clipped; 'clip': clipped only; 'piece': clipped,
and the pieces a region cut off shorter than the model's threshold dropped).  The 'rart' and
'rmask' models use the pipeline's mask (`--mask-file`, e.g. h2est's hapibd_artifact_mask.bed)
placed on the simulated genome by chromosome (chr i on the i-th simulated chromosome) at the
same cM positions (the simulated map is human-like, not the same map: an approximation;
regions with no genetic length are left out), with artifact calls centered in a region chosen
at random and of length m plus an exponential of mean 1 cM, so that they reach past short
regions as on real data.  Truth is
read at sites outside the regions in every arm ('sites_in_regions' counts the others);
contradiction restarts and dropped spans are counted as before, mask restarts apart.

**Phased against unphased.**  'truem_lsw' and 'truem2_lsw' are exact segments with label
switches only: the measured caller's switch process (its draws shared with 'meas' and
'meas2f'), no threshold and no end error, so a switch relabels the rest of a segment without
truncating it.  With --readout each traced chromosome is also read out (`readout_sums`, as the
J-3 calibration bench): the parental sum's calibration and confident-wrong share at the sites
the chain maps.  At the phased level the labeled people's haplotypes are the phased calls,
switched at the calls' switch errors as a phased data set would be ('read'), and, for
comparison, unswitched ('read_true').

Usage (popstatgensim through PYTHONPATH, its src/ directory):

    python3 fam_impute/bench/j0b_contradictions.py census --pop rm --preset unphased \
        --calls true,thr2,thr4,end,false,switch,all --couples 40 --truth --out rm_u.json
    python3 fam_impute/bench/j0b_contradictions.py report --inputs rm_u.json,...
"""
import argparse
import importlib.util
import json
import os
import signal
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE, os.path.join(ROOT, 'ped_impute', 'sim')):
    if p not in sys.path:
        sys.path.insert(0, p)

GENOME_CM = 3560.0

CALLS = {
    'true': dict(min_cm=0.0),
    'thr2': dict(min_cm=2.0),
    'thr4': dict(min_cm=4.0),
    'end': dict(min_cm=2.0, end_sd=0.5),
    'end_tol': dict(min_cm=2.0, end_sd=0.5, tol_cm=1.0),
    'false': dict(min_cm=2.0, false_rate=1.0),
    'switch': dict(min_cm=2.0, switch_per_cm=0.01),
    'all': dict(min_cm=2.0, end_sd=0.5, false_rate=1.0, switch_per_cm=0.01),
    'all_tol': dict(min_cm=2.0, end_sd=0.5, false_rate=1.0, switch_per_cm=0.01, tol_cm=1.0),
    # the measured caller (J3_caller_errors.md: hap-IBD, phasing errors at 0.1% of heterozygous
    # sites): ends within 0.05 cM, and a phase switch per person at 0.033 per cM, whose short
    # pieces the threshold drops (truncations, gaps, misses just above it); called at the
    # pipeline's 4 cM or at 2 cM
    'meas': dict(min_cm=4.0, end_sd=0.05, switch_per_cm=0.033, measured=True),
    'meas2': dict(min_cm=2.0, end_sd=0.05, switch_per_cm=0.033, measured=True),
    # 2 cM calls with the census's false segments at 2 cM (1.8e-3 per pair per Morgan, 2 cM plus
    # an exponential of mean 0.17 cM) and its 2 cM start values for the soft model: U's pi0 and
    # kappa, gaps' nu, q2, and the switch charge at a seventh (with m halved, T's mass falls by
    # the census's factor of 14)
    # exact segments read with the measured models (the ceilings of 'meas' and 'meas2f'): the
    # model's m is the caller's, nothing is dropped from the calls
    'truem': dict(min_cm=0.0, measured=True, soft=dict(min_cm=4.0, switch_rate=3.3)),
    'truem2': dict(min_cm=0.0, measured=True,
                   soft=dict(min_cm=2.0, false_rate=0.0018, false_mu=100.0 / 0.17, u_pi0=0.24,
                             kappa=111.0, gap_nu=103.0, q2=0.009, switch_rate=3.3 / 7.0)),
    'meas2f': dict(min_cm=2.0, end_sd=0.05, switch_per_cm=0.033, measured=True,
                   false_rate=0.0018 * GENOME_CM / 100.0, false_mean=0.17,
                   soft=dict(u_pi0=0.24, kappa=111.0, gap_nu=103.0, q2=0.009,
                             switch_rate=3.3 / 7.0)),
    # exact segments with label switches only: the measured caller's switch process (0.033 per
    # cM per person, its draws shared with 'meas' / 'meas2f' through 'draws'), every piece kept
    # (no threshold, no end error), so a switch relabels the rest of a segment without
    # truncating it; read with the models of 'truem' / 'truem2'
    'truem_lsw': dict(min_cm=0.0, switch_per_cm=0.033, measured=True, draws='meas',
                      soft=dict(min_cm=4.0, switch_rate=3.3)),
}
CALLS['truem2_lsw'] = dict(CALLS['truem2'], switch_per_cm=0.033, draws='meas2f')
# J-3c: an artifact-heavy region injected into the calls, unmasked and masked (module notes)
_ART = dict(art=0.78, art_spill=0.1)
for _k in ('meas', 'meas2f', 'truem'):
    CALLS[_k + '_art'] = dict(CALLS[_k], **_ART)
    CALLS[_k + '_art_mask'] = dict(CALLS[_k], mask=True, **_ART)
    CALLS[_k + '_mask'] = dict(CALLS[_k], mask=True)
    CALLS[_k + '_art0_mask'] = dict(CALLS[_k], mask=True, art=_ART['art'], art_spill=0.0)
    # the pipeline's mask (--mask-file) on the simulated genome, artifacts centered in it
    CALLS[_k + '_rart'] = dict(CALLS[_k], real=True, art=_ART['art'])
    CALLS[_k + '_rart_mask'] = dict(CALLS[_k], real=True, art=_ART['art'], mask=True)
    CALLS[_k + '_rart_clip'] = dict(CALLS[_k], real=True, art=_ART['art'], mask=True, clip=True)
    CALLS[_k + '_rmask'] = dict(CALLS[_k], real=True, mask=True)
    # the piece rule: clip, then drop the pieces a region cut off shorter than the threshold
    CALLS[_k + '_rart_piece'] = dict(CALLS[_k], real=True, art=_ART['art'], mask=True,
                                     clip=True, piece=True)
    CALLS[_k + '_rpiece'] = dict(CALLS[_k], real=True, mask=True, clip=True, piece=True)
FALSE_MEAN = 1.0
EPS_CM = 1.0
KINDS = ('false', 'end', 'short', 'switch', 'other')


def log(*a):
    print(*a, flush=True)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- setup ---------------------------------------------------------------------------------------

def setup(pop_key, seed, scale):
    import j0_headroom as J0
    from popstatgensim.cohort.famimpute import fam_impute_input
    from popstatgensim.cohort.relatedness import ibd_segments_among
    from falconer.fam_impute.transmission import SexMaps
    t0 = time.time()
    pop, cohort, idx, records = J0.simulate(pop_key, seed, scale)
    inp = fam_impute_input(cohort, window=3)
    fam = inp.fam
    nodes = np.asarray(inp.nodes)
    ids = nodes.astype(str)
    gen = np.asarray(fam.genotyped, bool)
    hs = ibd_segments_among(pop, nodes[gen])
    gm = pop.genome.map
    names = [str(c) for c in range(int(np.asarray(gm.chrom).max()) + 1)]
    tab = dict(id1=hs.i.astype(str), id2=hs.j.astype(str), hap1=hs.hap_i.astype(np.int64),
               hap2=hs.hap_j.astype(np.int64),
               chrom=np.array(names)[np.asarray(hs.chrom, int)],
               start_cm=np.asarray(hs.start_cm, float), end_cm=np.asarray(hs.end_cm, float))
    maps = SexMaps.from_genome_map(gm, names=names)
    log('%s seed %d scale %g: %d people in the graph, %d genotyped, %d true segments (%.0f s)'
        % (pop_key, seed, scale, ids.size, gen.sum(), tab['id1'].size, time.time() - t0))
    return dict(profiles=records, pop=pop, gm=gm, fam=fam, ids=ids, gen=gen, tab=tab, maps=maps, names=names,
                nodes=nodes, index=person_index(tab))


def window_people(fam, c, ids, degree=3):
    from falconer.fam_impute.transmission import couple_window
    w = couple_window(fam, c, degree)
    if w is None:
        return None
    nodes = np.asarray(w['nodes'])
    g = np.asarray(w['genotyped'], bool)
    return sorted(str(ids[v]) for v in nodes[g].tolist())


# ---- the call model ------------------------------------------------------------------------------

def _rng(seed, *keys):
    h = zlib.crc32(('|'.join(str(k) for k in keys)).encode())
    return np.random.default_rng([int(seed), int(h)])


def person_index(tab):
    """{person id: rows of `tab` where the person is id1 or id2}."""
    ids = np.r_[tab['id1'], tab['id2']]
    rows = np.r_[np.arange(tab['id1'].size), np.arange(tab['id2'].size)]
    o = np.argsort(ids, kind='stable')
    ids, rows = ids[o], rows[o]
    u, st = np.unique(ids, return_index=True)
    en = np.r_[st[1:], ids.size]
    return {x: rows[a:b] for x, a, b in zip(u.tolist(), st.tolist(), en.tolist())}


def subset(tab, people, index=None):
    """Rows of `tab` with both people in `people`, oriented id1 < id2 (haplotypes follow)."""
    ps = set(people)
    if index is not None:
        cand = np.unique(np.concatenate([index.get(p, np.zeros(0, np.int64)) for p in people]))
    else:
        cand = np.arange(tab['id1'].size)
    a, b = tab['id1'][cand], tab['id2'][cand]
    m = np.fromiter(((x in ps) and (y in ps) for x, y in zip(a.tolist(), b.tolist())), bool,
                    count=a.size)
    out = {k: np.asarray(v)[cand[m]] for k, v in tab.items()}
    sw = out['id1'] > out['id2']
    for x, y in (('id1', 'id2'), ('hap1', 'hap2')):
        out[x], out[y] = np.where(sw, out[y], out[x]), np.where(sw, out[x], out[y])
    out['src'] = np.arange(out['id1'].size)
    return out


def call(T, cfg, people, maps, seed, couple, cname, phased, false_pairs=None):
    """(called table, truth in label space): `T` the couple's true segments (`subset`), `cfg` a
    `CALLS` entry.  Both carry 'src' (the row of `T`; -1 for a false segment); the called one
    also 'sw' (the piece was cut or relabeled by a switch error).  False segments go on every
    pair of `people`, or on `false_pairs` when given."""
    # the arms of one call model with and without artifacts or a mask share their draws
    cname = cfg.get('draws', cname.split('_')[0])
    rng = _rng(seed, couple, cname)
    chroms = list(maps.chroms)
    L = {c: float(maps.length(c)) for c in chroms}
    pi = {p: q for q, p in enumerate(people)}
    # no random flip of the haplotype indices at the phased level: with origin prior 1/2 the
    # problem is the same (TM-2's bench, --truth), and the truth check can read the labels
    flip = np.zeros((len(people), len(chroms)), np.int64)
    ci = {c: q for q, c in enumerate(chroms)}
    rate = float(cfg.get('switch_per_cm', 0.0))
    sws = {}
    if rate > 0:
        for p in range(len(people)):
            for c in chroms:
                k = rng.poisson(rate * L[c])
                if k:
                    sws[(p, ci[c])] = np.sort(rng.uniform(0.0, L[c], k))
    n = T['id1'].size
    p1 = np.array([pi[x] for x in T['id1'].tolist()], np.int64)
    p2 = np.array([pi[x] for x in T['id2'].tolist()], np.int64)
    cc = np.array([ci[x] for x in T['chrom'].tolist()], np.int64)
    truth = dict(T)
    truth['hap1'] = T['hap1'] ^ flip[p1, cc] if n else T['hap1']
    truth['hap2'] = T['hap2'] ^ flip[p2, cc] if n else T['hap2']
    rows = []
    z = np.zeros(0)
    for r in range(n):
        x1 = sws.get((int(p1[r]), int(cc[r])), z)
        x2 = sws.get((int(p2[r]), int(cc[r])), z)
        s, e = float(T['start_cm'][r]), float(T['end_cm'][r])
        cuts = np.unique(np.r_[x1, x2])
        cuts = cuts[(cuts > s) & (cuts < e)]
        b = np.r_[s, cuts, e]
        for q in range(b.size - 1):
            mid = 0.5 * (b[q] + b[q + 1])
            f1 = np.searchsorted(x1, mid) % 2
            f2 = np.searchsorted(x2, mid) % 2
            rows.append((r, b[q], b[q + 1], int(truth['hap1'][r] ^ f1),
                         int(truth['hap2'][r] ^ f2), int(cuts.size > 0)))
    src = np.array([x[0] for x in rows], np.int64)
    s = np.array([x[1] for x in rows], float)
    e = np.array([x[2] for x in rows], float)
    h1 = np.array([x[3] for x in rows], np.int64)
    h2 = np.array([x[4] for x in rows], np.int64)
    swf = np.array([x[5] for x in rows], np.int64)
    sd = float(cfg.get('end_sd', 0.0))
    if sd > 0 and src.size:
        ln = np.array([L[c] for c in T['chrom'][src].tolist()])
        ds, de = rng.normal(0, sd, s.size), rng.normal(0, sd, e.size)
        if cfg.get('measured'):
            # only the true segment's own ends move; pieces cut by a switch abut
            ds = np.where(s == T['start_cm'][src], ds, 0.0)
            de = np.where(e == T['end_cm'][src], de, 0.0)
        s = np.clip(s + ds, 0, ln)
        e = np.clip(e + de, 0, ln)
    C = dict(id1=T['id1'][src], id2=T['id2'][src], hap1=h1, hap2=h2, chrom=T['chrom'][src],
             start_cm=s, end_cm=e, src=src, sw=swf)
    fr = float(cfg.get('false_rate', 0.0))
    if fr > 0:
        lens = np.array([L[c] for c in chroms])
        add = []
        fp = false_pairs if false_pairs is not None else \
            [(x, y) for i, x in enumerate(people) for y in people[i + 1:]]
        for x, y in fp:
            k = rng.poisson(fr)
            for _ in range(k):
                c = int(rng.choice(len(chroms), p=lens / lens.sum()))
                ln = float(cfg['min_cm']) + rng.exponential(cfg.get('false_mean', FALSE_MEAN))
                st = rng.uniform(0, max(lens[c] - ln, 0.0))
                add.append((x, y, int(rng.integers(2)), int(rng.integers(2)), chroms[c], st,
                            min(st + ln, lens[c])))
        if add:
            C = {k: np.r_[C[k], np.array(v, dtype=C[k].dtype)] for k, v in zip(
                ('id1', 'id2', 'hap1', 'hap2', 'chrom', 'start_cm', 'end_cm'), zip(*add))} | dict(
                src=np.r_[C['src'], np.full(len(add), -1, np.int64)],
                sw=np.r_[C['sw'], np.zeros(len(add), np.int64)])
    keep = (C['end_cm'] - C['start_cm']) >= max(float(cfg['min_cm']), 1e-9)
    C = {k: v[keep] for k, v in C.items()}
    C = inject_artifacts(C, cfg, people, maps, _rng(seed, couple, cname, 'art'))
    C['_switches'] = {(people[p], chroms[c]): x for (p, c), x in sws.items()}
    return C, truth


REAL_MASK = None          # a RegionMask (--mask-file) for the 'real' call models


def art_regions(cfg, length, chrom=None):
    """The artifact regions of a chromosome of `length` cM (module notes): the pipeline's
    mask placed on the simulated genome for the 'real' call models, else two simulated ones."""
    if cfg.get('real'):
        if REAL_MASK is None:
            raise SystemExit("the 'real' call models need --mask-file")
        xs = REAL_MASK.spans(str(int(chrom) + 1))
        return [(a, min(b, length)) for a, b in xs if a < length]
    m = float((cfg.get('soft') or {}).get('min_cm', cfg.get('min_cm', 0.0))) or 4.0
    out = []
    for c, f, extra in ((0.4, 0.03, 1.0), (0.8, 0.03, 1.0)):
        w = max(f * length, m + extra)
        a = max(0.0, c * length - w / 2)
        out.append((a, min(length, a + w)))
    return out


def inject_artifacts(C, cfg, people, maps, rng):
    """Artifact calls in each chromosome's `art_regions` (module notes), appended to `C` with
    src -2."""
    frac = float(cfg.get('art', 0.0))
    if frac <= 0 or len(people) < 2:
        return C
    m = float(cfg.get('min_cm', 0.0)) or float((cfg.get('soft') or {}).get('min_cm', 4.0))
    pairs = [(x, y) for i, x in enumerate(people) for y in people[i + 1:]]
    add = []
    for ch in maps.chroms:
        L = float(maps.length(ch))
        n_true = int(((C['chrom'] == ch) & (C['src'] >= 0)).sum())
        n = int(rng.poisson(frac / (1.0 - frac) * max(n_true, 1)))
        regs = art_regions(cfg, L, ch)
        if not regs:
            continue
        w = np.array([b - a for a, b in regs])
        for _ in range(n):
            if cfg.get('real'):
                # the pipeline's regions are often shorter than m: an artifact call is
                # centered in its region and reaches past it, as on real data
                a, b = regs[int(rng.integers(len(regs)))]
                ln = m + rng.exponential(1.0)
                mid = rng.uniform(a, b)
                st, en = max(0.0, mid - ln / 2), min(L, mid + ln / 2)
                x, y = pairs[int(rng.integers(len(pairs)))]
                add.append((x, y, int(rng.integers(2)), int(rng.integers(2)), ch, st, en))
                continue
            a, b = regs[int(rng.choice(len(regs), p=w / w.sum()))]
            ln = min(m + rng.exponential(1.0), b - a)
            st = rng.uniform(a, b - ln)
            en = st + ln
            if rng.random() < float(cfg.get('art_spill', 0.0)):
                if rng.random() < 0.5:
                    st = max(0.0, a - rng.uniform(0.0, 0.5))
                else:
                    en = min(L, b + rng.uniform(0.0, 0.5))
            x, y = pairs[int(rng.integers(len(pairs)))]
            add.append((x, y, int(rng.integers(2)), int(rng.integers(2)), ch, st, en))
    if not add:
        return C
    out = {k: np.r_[C[k], np.array(v, dtype=C[k].dtype)] for k, v in zip(
        ('id1', 'id2', 'hap1', 'hap2', 'chrom', 'start_cm', 'end_cm'), zip(*add))}
    out['src'] = np.r_[C['src'], np.full(len(add), -2, np.int64)]
    out['sw'] = np.r_[C['sw'], np.zeros(len(add), np.int64)]
    return out


def mask_of(cfg, maps):
    """{chrom: regions} for a call model with 'mask', else None."""
    if not cfg.get('mask'):
        return None
    return {ch: art_regions(cfg, float(maps.length(ch)), ch) for ch in maps.chroms}


def pair_rows(tab):
    """{(id1, id2): row indices} of a table oriented id1 < id2."""
    out = {}
    for r, k in enumerate(zip(tab['id1'].tolist(), tab['id2'].tolist())):
        out.setdefault(k, []).append(r)
    return {k: np.array(v, np.int64) for k, v in out.items()}


# ---- attribution ---------------------------------------------------------------------------------

def _codes(kind, tab, rows, ch, x):
    from falconer.fam_impute.transmission._track import _codes_for_pair
    if rows is None:
        return np.zeros(x.size, np.int64)
    m = rows[tab['chrom'][rows] == ch]
    if not m.size:
        return np.zeros(x.size, np.int64)
    return _codes_for_pair(kind, tab['start_cm'][m], tab['end_cm'][m],
                           tab['hap1'][m].astype(np.int64), tab['hap2'][m].astype(np.int64),
                           np.ones(m.size, np.int64), x)


def _probe(tabs, rows, ch, lo, hi):
    """Probe points in [lo, hi]: every segment end of the pair inside, the midpoints between
    consecutive ones, and the bounds."""
    pts = [lo, hi]
    for tab, rr in zip(tabs, rows):
        if rr is None:
            continue
        m = rr[tab['chrom'][rr] == ch]
        pts += tab['start_cm'][m].tolist() + tab['end_cm'][m].tolist()
    p = np.unique(np.clip(np.array(pts, float), lo, hi))
    mids = 0.5 * (p[1:] + p[:-1])
    return np.unique(np.r_[p, mids])


def classify(C, Tl, T, crow, trow, ch, x, cfg, people_sw):
    """Cause of a code difference of one pair at position x, and the items behind it."""
    act_c = [] if crow is None else [r for r in crow.tolist()
                                     if C['chrom'][r] == ch and C['start_cm'][r] <= x < C['end_cm'][r]]
    act_t = [] if trow is None else [r for r in trow.tolist()
                                     if Tl['chrom'][r] == ch and Tl['start_cm'][r] <= x < Tl['end_cm'][r]]
    for r in act_c:
        if C['src'][r] < 0:
            return 'false', ('false', int(r))
    for r in act_c:
        q = int(C['src'][r])
        if not (Tl['start_cm'][q] <= x < Tl['end_cm'][q]):
            return 'end', ('end', q)
    have = {int(C['src'][r]) for r in act_c}
    mn = float(cfg['min_cm'])
    for q in act_t:
        if q not in have:
            ln = float(T['end_cm'][q] - T['start_cm'][q])
            if ln < mn:
                return 'short', ('short', q)
            if people_sw(q):
                return 'switch', ('switch', q)
            if cfg.get('end_sd', 0) > 0:
                return 'end', ('end', q)
            return 'other', ('other', q)
    for r in act_c:
        if C['sw'][r]:
            return 'switch', ('switch', int(C['src'][r]))
    return 'other', ('other', -1)


# ---- the census ----------------------------------------------------------------------------------

class _Timeout(Exception):
    pass


_FIRED = [False]           # set by the alarm: library code can re-raise _Timeout as another type


def _alarm(signum, frame):
    _FIRED[0] = True
    raise _Timeout()


def trace(S, c, segs, labels, opts, cfg, truth, chrom_seconds):
    from falconer.fam_impute.transmission import trace_couple
    kw = dict(ids=S['ids'], degree=3, fallback_degree=2, fallback_scope='chromosome', opts=opts,
              configs=truth, mask_outside=True, tol_cm=float(cfg.get('tol_cm', 0.0)), kmax=2,
              masked_regions=mask_of(cfg, S['maps']),
              mask_rule='piece' if cfg.get('piece') else 'clip' if cfg.get('clip') else 'midpoint',
              mask_min_piece_cm=float(cfg.get('min_cm', 0.0)) if cfg.get('piece') else None)
    if not chrom_seconds:
        ct = trace_couple(S['fam'], c, segs, S['maps'], labels, **kw)
        return ([] if ct is None else [ct]), []
    cts, timed = [], []
    old = signal.signal(signal.SIGALRM, _alarm)
    try:
        for ch in S['maps'].chroms:
            _FIRED[0] = False
            signal.setitimer(signal.ITIMER_REAL, float(chrom_seconds))
            try:
                try:
                    ct = trace_couple(S['fam'], c, segs, S['maps'], labels, chroms=[ch], **kw)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            except Exception as e:
                # an exception raised by the alarm handler inside numpy can come out as another
                # type (np.unique(axis=0) turns it into a TypeError), so the flag decides
                if not (isinstance(e, _Timeout) or _FIRED[0]):
                    raise
                timed.append(str(ch))
                continue
            if ct is None:
                return [], []
            cts.append(ct)
    finally:
        signal.signal(signal.SIGALRM, old)
    return cts, timed


def rel_labels(S, people, cache):
    """{(a, b): (label, degree)} of the pairs of `people` (sorted ids), from the pedigree."""
    from popstatgensim.cohort.relatedness import pair_types
    todo = [(a, b) for i, a in enumerate(people) for b in people[i + 1:] if (a, b) not in cache]
    if todo:
        gi = np.array([int(a) for a, _ in todo], np.int64)
        gj = np.array([int(b) for _, b in todo], np.int64)
        t = pair_types(S['pop'].pedigree, gi, gj)
        for k, pr in enumerate(todo):
            cache[pr] = (str(t['label'][k]), int(t['degree'][k]))
    return cache


# U arms name their mode explicitly (lazy U is the SoftModel default since D-0156)
SOFT = {'S': dict(edits='S'), 'SFG': dict(edits='SFG'),
        'SFGU': dict(edits='SFGU', lazy_u=False),
        'SFGU-lazy': dict(edits='SFGU', lazy_u=True), 'SU': dict(edits='SU', lazy_u=False),
        'SF': dict(edits='SF'), 'SFU': dict(edits='SFU', lazy_u=False), 'ST': dict(edits='ST'),
        'SFGT': dict(edits='SFGT'), 'SFGTU': dict(edits='SFGTU', lazy_u=False),
        'SFGTU-lazy': dict(edits='SFGTU', lazy_u=True),
        'SFGTU-pp': dict(edits='SFGTU', coupled=False, lazy_u=False)}
# the design's first assumptions, for J-0b's assumed call models (a 0.5 cM end error)
ASSUMED = dict(rho=283.0, reach_cm=2.5, gap_rate=2.0, gap_nu=100.0, gap_max_cm=5.0, u_pi0=1.0,
               kappa=200.0, q2=None)


def soft_model(name, cfg):
    """The `SoftModel` of a --soft variant for a call model (module notes); None for ''."""
    if not name:
        return None
    from falconer.fam_impute.transmission import SoftModel
    kw = dict(SOFT[name])
    if not cfg.get('measured'):
        kw.update(ASSUMED)
    kw['min_cm'] = float(cfg.get('min_cm', 0.0))
    fr = float(cfg.get('false_rate', 0.0))
    kw['false_rate'] = (fr if fr > 0 else 1.0) / (GENOME_CM / 100.0)
    kw['false_mu'] = 100.0 / float(cfg.get('false_mean', FALSE_MEAN))
    # the switch charge of T and G: a person's switch rate (a tenth of the measured caller's
    # when the call model has no switches)
    kw['switch_rate'] = 100.0 * float(cfg.get('switch_per_cm', 0.0)) or 0.33
    kw.update(cfg.get('soft', {}))
    if cfg.get('measured') and not fr and 'false_rate' not in cfg.get('soft', {}):
        # the census found no false segments at 4 cM in the simulation: F is off
        kw['edits'] = kw.get('edits', 'SFGTU').replace('F', '')
    return SoftModel(**kw)


def census_couple(S, c, cname, cfg, preset, seed, opts, truth, chrom_seconds, rcache, th,
                  soft='', readout=False):
    import dataclasses
    from falconer.fam_impute.transmission import LabelModel, couple_window
    from falconer.fam_impute.transmission._trace import outside_pairs
    from falconer.ped_impute.segments import SegmentIndex
    people = window_people(S['fam'], c, S['ids'])
    if people is None:
        return None
    T = subset(S['tab'], people, S['index'])
    phased = preset == 'phased'
    C, Tl = call(T, cfg, people, S['maps'], seed, c, cname, phased)
    switches = C.pop('_switches')
    segs = SegmentIndex({k: v for k, v in C.items() if k not in ('src', 'sw')})
    gl = people if phased else []
    labels = LabelModel.preset('phased' if phased else 'unphased', gl,
                               switch_per_cm=float(cfg.get('switch_per_cm', 0.0)) if phased else 0.0)
    if soft:
        if float(cfg.get('tol_cm', 0.0)) > 0:
            return None                      # soft evidence replaces merged windows
        opts = dataclasses.replace(opts, soft=soft_model(soft, cfg))
    t0 = time.time()
    cts, timed = trace(S, c, segs, labels, opts, cfg, truth, chrom_seconds)
    sec = time.time() - t0
    if not cts and not timed:
        return None
    rel_labels(S, people, rcache)
    crows, trows = pair_rows(C), pair_rows(Tl)
    kind = 0 if phased else 3
    # switches per true row (either person has a switch inside it)
    sw_rows = set(int(q) for q in C['src'][C['sw'] > 0].tolist() if q >= 0)
    out = []
    for ch in timed:
        out.append(dict(chrom=ch, status='timeout', degree=-1, length=float(S['maps'].length(ch))))
    wins = {}
    for ct in cts:
        for ch, r in ct.chroms.items():
            L = float(S['maps'].length(ch))
            rec = dict(chrom=ch, status=r.status, degree=int(r.degree), first=r.first_reason,
                       length=L, seconds=float(r.seconds), reason=r.reason)
            if r.status == 'ok':
                dg = r.diagnostics
                rec.update(chain=r.chain, states=int(dg.get('states', 0)),
                           max_live=int(dg.get('max_live', 0)), steps=int(dg.get('steps', 0)),
                           sites=int(dg.get('sites', 0)),
                           soft={k: v for k, v in dg.get('soft', {}).items()
                                 if k not in ('model', 'ends')})
            if r.status != 'ok':
                out.append(rec)
                continue
            if r.degree not in wins:
                w = couple_window(S['fam'], c, r.degree)
                gp = sorted(str(S['ids'][v]) for v in
                            np.asarray(w['nodes'])[np.asarray(w['genotyped'], bool)].tolist())
                masked = {tuple(sorted(p)) for p in outside_pairs(S['fam'], w, S['ids'])}
                wins[r.degree] = [(a, b) for i, a in enumerate(gp) for b in gp[i + 1:]
                                  if (a, b) not in masked]
            pairs = wins[r.degree]
            d = r.diagnostics
            spans = [tuple(map(float, x)) for x in d.get('skipped', [])]
            rpos = [tuple(map(float, x)) for x in d.get('restart_pos', [])]
            # restarts over a dropped span are counted with the span
            bp = [x for x in rpos if not any(x[0] <= a + 1e-9 and b <= x[1] + 1e-9
                                             for a, b in spans)]
            events = [('span', a, b) for a, b in spans] + [('restart', a, b) for a, b in bp]
            # exposure per relationship
            expo = {}
            for a, b in pairs:
                lab, dg = rcache[(a, b)]
                cr = crows.get((a, b))
                nseg = 0 if cr is None else int((C['chrom'][cr] == ch).sum())
                e = expo.setdefault(lab, [0, 0.0, 0])
                e[0] += 1
                e[1] += L
                e[2] += nseg
            # error items per kind on this chromosome (unmasked pairs)
            items = {k: set() for k in KINDS}
            for a, b in pairs:
                cr, tr = crows.get((a, b)), trows.get((a, b))
                if cr is not None:
                    m = cr[C['chrom'][cr] == ch]
                    items['false'] |= {('false', int(r_)) for r_ in m[C['src'][m] < 0].tolist()}
                    if cfg.get('end_sd', 0) > 0:
                        items['end'] |= {('end', int(q)) for q in C['src'][m][C['src'][m] >= 0].tolist()}
                if tr is not None:
                    m = tr[Tl['chrom'][tr] == ch]
                    ln = T['end_cm'][m] - T['start_cm'][m]
                    items['short'] |= {('short', int(q)) for q in m[ln < float(cfg['min_cm'])].tolist()}
                    items['switch'] |= {('switch', int(q)) for q in m.tolist() if int(q) in sw_rows}
            hit = set()
            evs = []
            for typ, a, b in events:
                lo, hi = (a, b) if typ == 'span' else (a - EPS_CM, b + EPS_CM)
                lo, hi = max(lo, 0.0), min(hi, L)
                found = []
                for pa, pb in pairs:
                    cr, tr = crows.get((pa, pb)), trows.get((pa, pb))
                    if cr is None and tr is None:
                        continue
                    x = _probe((C, Tl), (cr, tr), ch, lo, hi)
                    dc = _codes(kind, C, cr, ch, x) != _codes(kind, Tl, tr, ch, x)
                    if not dc.any():
                        continue
                    xs = x[np.flatnonzero(dc)]
                    # the difference nearest the event
                    xm = xs[np.argmin(np.abs(xs - 0.5 * (a + b)))]
                    cause, item = classify(C, Tl, T, cr, tr, ch, float(xm), cfg,
                                           lambda q: q in sw_rows)
                    lab, dg = rcache[(pa, pb)]
                    found.append((cause, lab, dg))
                    if item[0] in items:
                        hit.add(item)
                evs.append(dict(type=typ, lo=a, hi=b, pairs=found))
            rec.update(n_span=len(spans), span_cm=float(sum(b - a for a, b in spans)),
                       n_mask_restart=int(d.get('mask_restarts', 0)),
                       masked_cm=float(d.get('masked_cm', 0.0)),
                       n_restart=len(bp), events=evs, expo=expo,
                       items={k: [len(v), len(v & hit)] for k, v in items.items()},
                       pairs=len(pairs), n_called=int(sum(e[2] for e in expo.values())))
            out.append(rec)
    sites = []
    skipped_reg = []
    if truth and th is not None:
        for ct in cts:
            sites += truth_weights(th, S['pop'], S['gm'], S['fam'], S['ids'], ct, labels,
                                   S['names'], S['nodes'], switches,
                                   regions=({ch: art_regions(cfg, float(S['maps'].length(ch)), ch)
                                             for ch in S['maps'].chroms}
                                            if (cfg.get('art') or cfg.get('mask')) else None),
                                   skipped=skipped_reg)
    if readout:
        ro = {}
        for ct in cts:
            ro.update(readout_sums(S, ct, labels, switches))
        for rec in out:
            if rec['chrom'] in ro:
                rec['readout'] = ro[rec['chrom']]
    return dict(couple=int(c), rows=out, sites=sites, seconds=sec, n_people=len(people),
                sites_in_regions=len(skipped_reg))


def readout_sums(S, ct, labels, switches=None):
    """Readout calibration of the parental sum per traced chromosome (as the J-3 calibration
    bench, j3cal: `read_chrom` at every map site of the chromosome with genotyping error 1e-3,
    realized founder frequencies; err = ((S - S_true) / 2)^2 / 2f(1-f) and var = V / 4 / 2f(1-f)
    summed over the sites the chain maps; confident wrong: off by at least 1/2 allele with
    z^2 > 16).  At the phased level the labeled people's haplotypes are passed as the phased
    calls, switched at the calls' switch errors `switches` {(id, chrom): positions} as a phased
    data set would be ('read'), and also unswitched, the true haplotypes ('read_true', as j3cal
    passes them).  {chrom: {variant: dict(n, err, var, cw)}}."""
    from falconer.fam_impute import transmission as TT
    from falconer.fam_impute.transmission import read_chrom
    pop, gm, fam, ids, glob = S['pop'], S['gm'], S['fam'], S['ids'], S['nodes']
    store = pop.genome
    if 'f_founders' not in S:
        founders = np.flatnonzero(np.asarray(pop.individuals.generation) == 0)
        S['f_founders'] = np.clip(store.allele_freq(founders), 1e-3, 1 - 1e-3)
    site_cm, site_ch = np.asarray(gm.pos_cm), np.asarray(gm.chrom)
    cps = fam.couples()
    M, F = int(cps.mother[ct.couple]), int(cps.father[ct.couple])
    out = {}
    for ch, r in ct.chroms.items():
        if r.status != 'ok':
            continue
        sel = np.flatnonzero(site_ch == S['names'].index(ch))
        x, f = site_cm[sel], S['f_founders'][sel]
        sig = 2 * f * (1 - f)
        w = TT.couple_window(fam, ct.couple, r.degree)
        obs = [int(v) for v in np.asarray(w['nodes'])[np.asarray(w['genotyped'], bool)].tolist()]
        oid = [str(ids[v]) for v in obs]
        G = store.genotypes(glob[obs], sel).astype(np.float64)
        St = store.genotypes(glob[[M, F]], sel).astype(np.float64).sum(0)
        variants = {'read': None}
        if labels.labeled:
            H0 = np.transpose(store.haplotypes(glob[obs], sel), (0, 2, 1)).astype(np.float64)
            H = H0.copy()
            for i, pid in enumerate(oid):
                xs = (switches or {}).get((pid, ch))
                if xs is not None and len(xs):
                    odd = (np.searchsorted(xs, x) % 2).astype(bool)
                    H[i, odd] = H[i, odd][:, ::-1]
            variants = {'read': H, 'read_true': H0}
        res = {}
        for vn, H in variants.items():
            rd = read_chrom(r, x, oid, G, f, haps=H, error=1e-3,
                            couple=(str(ids[M]), str(ids[F])))
            Sh, V = np.asarray(rd.par_sum, float), np.asarray(rd.par_var, float)
            mp = np.isfinite(Sh)
            V = np.where(np.isfinite(V), V, 0.0)
            dev = np.abs(Sh - St)
            z2 = dev ** 2 / np.maximum(V, 1e-12)
            res[vn] = dict(n=int(mp.sum()), err=float((((Sh - St) / 2) ** 2 / sig)[mp].sum()),
                           var=float((V / 4 / sig)[mp].sum()),
                           cw=int((mp & (dev >= 0.5) & (z2 > 16)).sum()))
        out[ch] = res
    return out


def truth_weights(th, pop, gm, fam, ids, ct, labels, names, glob, switches=None, regions=None,
                  skipped=None):
    """Per site away from interval ends: (weight on the true configuration, sum of squared
    weights, max weight), as TM-2's truth check (`_truth_weights` of the chain tests), except
    that the true transmission is read at a map site inside the site's interval, at least 0.1 cM
    from its ends (the human-like map has about 0.9 cM between sites, so the nearest site can
    lie past an interval end); sites with no such map site are skipped.  `switches` {(id,
    chrom): positions} are the switch errors of the calls: past an odd number of them a
    labeled person's haplotype 1 is her paternal one.  `regions` {chrom: [(lo, hi)]}: sites
    whose map site lies in one are left out (counted in `skipped`, a list, when given)."""
    from falconer.fam_impute import transmission as TT
    from falconer.fam_impute.transmission._trace import _config_key
    site_cm, site_ch = np.asarray(gm.pos_cm), np.asarray(gm.chrom)
    out = []
    for ch, r in ct.chroms.items():
        if r.status != 'ok':
            continue
        w = TT.couple_window(fam, ct.couple, r.degree)
        lab = np.array([w['genotyped'][i] and labels.is_labeled(ids[v])
                        for i, v in enumerate(w['nodes'])])
        cp = TT.compile_pedigree(w['mother'], w['father'], genotyped=w['genotyped'], labeled=lab,
                                 targets=w['targets'], sex=w['sex'], orientation='exchangeable')
        Pobj = type('P', (), dict(mo=list(w['mother']), fa=list(w['father']),
                                  gen=list(w['genotyped']), lab=list(lab)))()
        Fm = th.Full(Pobj, list(w['targets']))
        ids_obs = [ids[w['nodes'][cp.nodes[v]]] for v in cp.observed]
        tids = [ids[w['nodes'][cp.nodes[v]]] for v in cp.targets]
        nf = [i for i in range(len(w['nodes'])) if w['mother'][i] >= 0 or w['father'][i] >= 0]
        sel = np.flatnonzero(site_ch == names.index(ch))
        scm = site_cm[sel]
        keep, sites = [], []
        for k in np.flatnonzero(r.interval_end - r.interval_start > 1.0).tolist():
            lo, hi = r.interval_start[k] + 0.1, r.interval_end[k] - 0.1
            a, b = np.searchsorted(scm, lo), np.searchsorted(scm, hi)
            if b <= a:
                continue
            q = a + int(np.argmin(np.abs(scm[a:b] - r.pos[k])))
            if regions is not None and any(lo_ <= scm[q] <= hi_ for lo_, hi_ in regions[ch]):
                if skipped is not None:
                    skipped.append(1)
                continue
            keep.append(k)
            sites.append(sel[q])
        if not keep or not nf:
            continue
        wn = np.asarray(w['nodes'])[nf]
        st = pop.genome.transmitted_strands(np.asarray(glob)[wn], np.array(sites))
        for i, k in enumerate(keep):
            S = 0
            for qq, v in enumerate(nf):
                for u in (0, 1):
                    if (v, u) in Fm.mbit:
                        S |= int(st[qq, u, i]) << Fm.mbit[(v, u)]
            for v in Fm.lpeople:
                pid = ids[w['nodes'][v]]
                b = 0 if pid in r.side_coded else 1
                if b and switches:
                    xs = switches.get((pid, ch))
                    if xs is not None:
                        b ^= int(np.searchsorted(xs, site_cm[sites[i]]) % 2)
                S |= b << Fm.sbit[v]
            key = _config_key(cp.partition(Fm.reduce(cp, S), targets=True), cp, ids_obs, tids,
                              set(r.side_coded))
            ix, ww = r.configs[k]
            if ww.size == 0 or not np.isfinite(ww).all():
                out.append((np.nan, np.nan, np.nan))     # no posterior at the site (counted)
                continue
            m = np.array([r.keys[j] == key for j in ix], bool)
            out.append((float(ww[m].sum()), float((ww ** 2).sum()), float(ww.max())))
    return out


def patch_merge_equal():
    """No-op since `build_track` merges consecutive intervals with equal pair codes itself (the
    flag is kept so earlier command lines still run)."""


def cmd_census(a):
    global REAL_MASK
    from falconer.fam_impute.transmission import ChainOptions
    if a.mask_file:
        from falconer.fam_impute.transmission import read_region_mask
        REAL_MASK = read_region_mask(a.mask_file)
    if a.merge_equal:
        patch_merge_equal()
    S = setup(a.pop, a.seed, a.scale)
    fam, gen = S['fam'], S['gen']
    cps = fam.couples()
    ok = [c for c in range(cps.n) if gen[cps.children_of(c)].any()
          and not (gen[cps.mother[c]] and gen[cps.father[c]])]
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(ok, min(a.couples, len(ok)), replace=False).tolist()
    k, n = (int(x) for x in a.part.split('/'))
    pick = pick[k::n]
    log('%d candidate couples, %d sampled (part %s)' % (len(ok), len(pick), a.part))
    opts = ChainOptions(max_live=a.max_live, max_steps=a.max_steps, prune=a.prune,
                        on_contradiction='restart')
    th = _load('tm2_chain_tests', ('tests', 'api', 'test_transmission_chain.py')) if a.truth \
        else None
    calls = a.calls.split(',')
    R = dict(profiles=S['profiles'], pop=a.pop,
             preset=a.preset + ('+merge' if a.merge_equal else '') +
             ('+soft:' + a.soft if a.soft else ''), soft=a.soft, seed=a.seed, scale=a.scale,
             n_candidates=len(ok), mask_file=a.mask_file,
             calls={k: CALLS[k] for k in calls}, couples={k: [] for k in calls},
             opts=dict(max_live=opts.max_live, max_steps=opts.max_steps, prune=opts.prune,
                       chrom_seconds=a.chrom_seconds, eps_cm=EPS_CM, false_mean=FALSE_MEAN))
    rcache = {}
    t1 = time.time()
    for q, c in enumerate(pick):
        if a.budget and time.time() - t1 > a.budget:
            log('budget reached after %d couples' % q)
            break
        for cn in calls:
            r = census_couple(S, c, cn, CALLS[cn], a.preset, a.seed, opts, a.truth,
                              a.chrom_seconds, rcache, th, soft=a.soft, readout=a.readout)
            if r is not None:
                R['couples'][cn].append(r)
        if a.out:
            with open(a.out + '.partial', 'w') as f:
                json.dump(R, f)
        log('couple %d/%d done (%.0f s)' % (q + 1, len(pick), time.time() - t1))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(R, f)
        if os.path.exists(a.out + '.partial'):
            os.remove(a.out + '.partial')
    for line in report_lines([R]):
        log(line)


# ---- report --------------------------------------------------------------------------------------

def _deg_class(lab, dg):
    if dg == 1:
        return 'deg1 ' + lab
    if dg in (2, 3):
        return 'deg%d' % dg
    if dg > 3:
        return 'deg4+'
    return 'unrelated/complex'


def summarize(R):
    out = []
    for cn, cps in R['couples'].items():
        rows = [r for x in cps for r in x['rows']]
        if not rows:
            continue
        ok = [r for r in rows if r['status'] == 'ok']
        L = sum(r['length'] for r in rows)
        Lok = sum(r['length'] for r in ok)
        anyc = [r for r in ok if r['n_span'] or r['n_restart']]
        ev = [e for r in ok for e in r['events']]
        cause = {}
        for e in ev:
            cs = sorted({p[0] for p in e['pairs']}) or ['none']
            k = '+'.join(cs)
            cause[k] = cause.get(k, 0) + 1
        # relationship of the pairs behind contradictions, against exposure
        rel_ev, rel_expo = {}, {}
        for r in ok:
            for lab, v in r['expo'].items():
                e = rel_expo.setdefault(lab, [0, 0.0, 0])
                e[0] += v[0]
                e[1] += v[1]
                e[2] += v[2]
            for e in r['events']:
                for cs, lab, dg in e['pairs']:
                    rel_ev[lab] = rel_ev.get(lab, 0) + 1
        items = {k: [0, 0] for k in KINDS}
        for r in ok:
            for k, (n, h) in r['items'].items():
                items[k][0] += n
                items[k][1] += h
        S = np.array([s for x in cps for s in x['sites']], float).reshape(-1, 3)
        tr = {}
        bad = ~np.isfinite(S).all(axis=1) if S.size else np.zeros(0, bool)
        S = S[~bad]
        if S.size:
            tw, sq, mx = S[:, 0], S[:, 1], S[:, 2]
            conf = mx > 0.99
            tr = dict(sites=int(S.shape[0]), truth_mean=float(tw.mean()), sq_mean=float(sq.mean()),
                      confident=float(conf.mean()),
                      confident_wrong=float((conf & (tw < 0.01)).mean()),
                      no_posterior=int(bad.sum()))
        ro = {}
        for r in ok:
            for vn, d in r.get('readout', {}).items():
                a_ = ro.setdefault(vn, dict(n=0, err=0.0, var=0.0, cw=0))
                for k in a_:
                    a_[k] += d[k]
        for d in ro.values():
            d['calib'] = d['err'] / d['var'] if d['var'] > 0 else float('nan')
        out.append(dict(
            readout=ro,
            pop=R['pop'], preset=R['preset'], call=cn, couples=len(cps), chroms=len(rows),
            status={s: sum(1 for r in rows if r['status'] == s) for s in
                    sorted({r['status'] for r in rows})},
            fallback=float(np.mean([r.get('first') is not None for r in rows])),
            chrom_with_contradiction=len(anyc) / max(1, len(ok)),
            couples_with_contradiction=float(np.mean([
                any((r['status'] == 'ok' and (r['n_span'] or r['n_restart'])) or
                    r['status'] == 'failed' for r in x['rows']) for x in cps])),
            spans=sum(r['n_span'] for r in ok), restarts=sum(r['n_restart'] for r in ok),
            mask_restarts=sum(r.get('n_mask_restart', 0) for r in ok),
            masked_cm_share=sum(r.get('masked_cm', 0.0) for r in ok) / max(Lok, 1e-9),
            sites_in_regions=sum(x.get('sites_in_regions', 0) for x in cps),
            per_100cM=(sum(r['n_span'] + r['n_restart'] for r in ok) / max(Lok, 1e-9)) * 100,
            span_cm_share=sum(r['span_cm'] for r in ok) / max(Lok, 1e-9),
            failed_cm_share=sum(r['length'] for r in rows if r['status'] == 'failed') / max(L, 1e-9),
            span_len_q=[float(np.percentile([e['hi'] - e['lo'] for e in ev if e['type'] == 'span'], q))
                        for q in (50, 90)] if any(e['type'] == 'span' for e in ev) else [],
            causes=cause, rel_ev=rel_ev, rel_expo=rel_expo, items=items,
            called_per_pair=sum(r['n_called'] for r in ok) / max(1, sum(r['pairs'] for r in ok)),
            sec_mean=float(np.mean([x['seconds'] for x in cps])), truth=tr))
    return out


def report_lines(runs):
    rows = [s for R in runs for s in summarize(R)]
    L = []
    L.append('| population | level | calls | couples | couple-chromosomes | with a contradiction '
             '(would fail) | couples with one | per 100 cM | dropped intervals | restarts at a '
             'breakpoint | cM dropped | cM in failed chromosomes | fall back to cap 2 | seconds per couple |')
    L.append('|' + '---|' * 14)
    for r in rows:
        L.append('| %s | %s | %s | %d | %d | %.1f%% | %.1f%% | %.3f | %d | %d | %.3f%% | %.2f%% | %.1f%% | %.0f |'
                 % (r['pop'], r['preset'], r['call'], r['couples'], r['chroms'],
                    100 * r['chrom_with_contradiction'], 100 * r['couples_with_contradiction'],
                    r['per_100cM'], r['spans'], r['restarts'], 100 * r['span_cm_share'],
                    100 * r['failed_cm_share'], 100 * r['fallback'], r['sec_mean']))
    L.append('')
    L.append('| population | level | calls | contradictions by cause of the pairs involved | '
             'share of error items behind a contradiction (items) |')
    L.append('|---|---|---|---|---|')
    for r in rows:
        n = sum(r['causes'].values())
        cs = ', '.join('%s %.0f%%' % (k, 100 * v / max(1, n)) for k, v in
                       sorted(r['causes'].items(), key=lambda kv: -kv[1])) or '-'
        it = ', '.join('%s %.1f%% (%d)' % (k, 100 * h / max(1, t), t)
                       for k, (t, h) in r['items'].items() if t) or '-'
        L.append('| %s | %s | %s | %s | %s |' % (r['pop'], r['preset'], r['call'], cs, it))
    L.append('')
    L.append('| population | level | calls | relationship | window pairs | called segments '
             'per pair | pairs behind contradictions | per pair | share of pairs behind |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        tot = sum(r['rel_ev'].values())
        for lab in sorted(r['rel_expo'], key=lambda k: -r['rel_expo'][k][0]):
            npair, cm, ns = r['rel_expo'][lab]
            ev = r['rel_ev'].get(lab, 0)
            if npair < 20 and not ev:
                continue
            L.append('| %s | %s | %s | %s | %d | %.1f | %d | %.3f | %.0f%% |'
                     % (r['pop'], r['preset'], r['call'], lab, npair, ns / max(1, npair), ev,
                        ev / max(1, npair), 100 * ev / max(1, tot)))
    if any(r['mask_restarts'] or r['masked_cm_share'] or r['sites_in_regions'] for r in rows):
        L.append('')
        L.append('| population | level | calls | contradiction restarts | dropped spans | cM dropped '
                 '| mask restarts | cM masked | truth sites left out (in regions) |')
        L.append('|---|---|---|---|---|---|---|---|---|')
        for r in rows:
            L.append('| %s | %s | %s | %d | %d | %.3f%% | %d | %.2f%% | %d |'
                     % (r['pop'], r['preset'], r['call'], r['restarts'], r['spans'],
                        100 * r['span_cm_share'], r['mask_restarts'],
                        100 * r['masked_cm_share'], r['sites_in_regions']))
    if any(r['readout'] for r in rows):
        L.append('')
        L.append('| population | level | calls | readout | mapped sites | calibration (sum err / '
                 'sum var) | confident wrong |')
        L.append('|---|---|---|---|---|---|---|')
        for r in rows:
            for vn, d in sorted(r['readout'].items()):
                L.append('| %s | %s | %s | %s | %d | %.3f | %.2f%% |'
                         % (r['pop'], r['preset'], r['call'], vn, d['n'], d['calib'],
                            100 * d['cw'] / max(1, d['n'])))
    if any(r['truth'] for r in rows):
        L.append('')
        L.append('| population | level | calls | sites | mean weight on the truth | mean sum of '
                 'squared weights | confident (max > 0.99) | confident and wrong | sites with no '
                 'posterior |')
        L.append('|---|---|---|---|---|---|---|---|---|')
        for r in rows:
            t = r['truth']
            if t:
                L.append('| %s | %s | %s | %d | %.3f | %.3f | %.1f%% | %.2f%% | %d |'
                         % (r['pop'], r['preset'], r['call'], t['sites'], t['truth_mean'],
                            t['sq_mean'], 100 * t['confident'], 100 * t['confident_wrong'],
                            t.get('no_posterior', 0)))
    return L


def detail_lines(runs):
    """Extra tables: pairs involved per contradiction (the 'thin shell' question), contradictions
    by degree class of the pairs against exposure, and the length of dropped intervals."""
    L = ['', '| population | level | calls | events | pairs differing per event: 0 / 1 / 2 / 3+ '
         '| dropped interval length, cM: median (p90) |', '|---|---|---|---|---|---|']
    D = ['', '| population | level | calls | degree class | window pairs | pair-events | per pair '
         '| share of pair-events | share of window pairs |', '|---|---|---|---|---|---|---|---|---|']
    for R in runs:
        for cn, cps in R['couples'].items():
            ok = [r for x in cps for r in x['rows'] if r['status'] == 'ok']
            ev = [e for r in ok for e in r['events']]
            if not ok:
                continue
            npd = np.array([len(e['pairs']) for e in ev], int)
            sl = np.array([e['hi'] - e['lo'] for e in ev if e['type'] == 'span'])
            cnt = [int((npd == 0).sum()), int((npd == 1).sum()), int((npd == 2).sum()),
                   int((npd >= 3).sum())]
            L.append('| %s | %s | %s | %d | %s | %s |' % (
                R['pop'], R['preset'], cn, len(ev),
                ' / '.join('%.0f%%' % (100 * c / max(1, len(ev))) for c in cnt),
                '%.2f (%.2f)' % (np.median(sl), np.percentile(sl, 90)) if sl.size else '-'))
            expo, hits = {}, {}
            for r in ok:
                for lab, v in r['expo'].items():
                    k = _deg_class2(lab)
                    expo[k] = expo.get(k, 0) + v[0]
                for e in r['events']:
                    for c_, lab, dg in e['pairs']:
                        k = _deg_class2(lab, dg)
                        hits[k] = hits.get(k, 0) + 1
            th, te = sum(hits.values()), sum(expo.values())
            for k in ('degree 1 (PO, FS)', 'degree 2 (HS, AV, GP)', 'degree 3', 'degree 4+',
                      'unrelated', 'complex'):
                if k in expo or k in hits:
                    D.append('| %s | %s | %s | %s | %d | %d | %.3f | %.0f%% | %.0f%% |' % (
                        R['pop'], R['preset'], cn, k, expo.get(k, 0), hits.get(k, 0),
                        hits.get(k, 0) / max(1, expo.get(k, 0)), 100 * hits.get(k, 0) / max(1, th),
                        100 * expo.get(k, 0) / max(1, te)))
    return L + D


_DEG = {'PO': 1, 'FS': 1, 'HS': 2, 'AV': 2, 'GP': 2, 'DFC': 2, '1C': 3, 'HAV': 3, 'GAV': 3,
        'GGP': 3, 'HFC': 4, '1C1R': 4, '2C': 5}


def _deg_class2(lab, dg=None):
    d = _DEG.get(lab, dg)
    if d is None and lab.startswith('deg'):
        d = int(lab[3:])
    if lab == 'UN':
        return 'unrelated'
    if lab == 'CX' or d is None or d < 0:
        return 'complex'
    return {1: 'degree 1 (PO, FS)', 2: 'degree 2 (HS, AV, GP)', 3: 'degree 3'}.get(d, 'degree 4+')


def cmd_report(a):
    runs = []
    for p in a.inputs.split(','):
        with open(p) as f:
            runs.append(json.load(f))
    for line in report_lines(runs) + (detail_lines(runs) if a.detail else []):
        print(line)


# ---- snipar_rel on called IBD (J-0's populations and arms) ---------------------------------------

def site_states(C, pairs, imp, names):
    """TrueIBD-style arrays (row1, row2, chrom, start_bp, end_bp, state) of the cohort-row pairs
    `pairs` from the called haplotype segments `C` (ids are global indices), at J-0's sites."""
    from falconer.fam_impute.transmission._track import _codes_for_pair
    from popstatgensim.cohort.famimpute import _runs
    chrom, cm, pos = np.asarray(imp['chrom']), np.asarray(imp['cm'], float), np.asarray(imp['pos'])
    m = cm.size
    rows = pair_rows(C)
    st = np.zeros((len(pairs), m), np.int8)
    for q, (k, key) in enumerate(pairs):
        rr = rows.get(key)
        if rr is None:
            continue
        for ch in np.unique(C['chrom'][rr]).tolist():
            r2 = rr[C['chrom'][rr] == ch]
            sel = np.flatnonzero(chrom == names.index(ch))
            st[q, sel] = _codes_for_pair(3, C['start_cm'][r2], C['end_cm'][r2],
                                         C['hap1'][r2].astype(np.int64),
                                         C['hap2'][r2].astype(np.int64),
                                         np.ones(r2.size, np.int64), cm[sel])
    p, ch, s, e, state = _runs(st, chrom, pos)
    pr = np.array([k for k, _ in pairs], np.int64).reshape(-1, 2)
    return pr[p, 0], pr[p, 1], ch, s, e, state.astype(np.int8)


def cmd_snipar(a):
    """snipar_rel (prior='mendelian') on J-0's true pedigree with the IBD of its sib-candidate pairs
    from called segments, against the exact IBD (J-0's `imp.pkl`), plus snipar's own inferred
    IBD ('infer'); glaive takes no segments.  MSE / Var(T) of the parental sum."""
    import j0_headroom as J0
    from falconer import fam_impute as fi
    from falconer.fam_impute.transmission import SexMaps
    from popstatgensim.cohort.relatedness import ibd_segments_among
    imp = J0._load(os.path.join(a.work, 'imp.pkl'))
    prep = J0._load(os.path.join(a.work, 'prep.pkl'))
    t0 = time.time()
    pop, cohort, idx, records = J0.simulate(prep['pop'], prep['seed'], prep['scale'])
    assert np.array_equal(np.asarray(idx), np.asarray(prep['idx'])), 'population differs from J-0'
    cand = np.asarray(imp['ibd_pairs'])
    people_rows = np.unique(cand)
    hs = ibd_segments_among(pop, idx[people_rows])
    gm = pop.genome.map
    names = [str(c) for c in range(int(np.asarray(gm.chrom).max()) + 1)]
    maps = SexMaps.from_genome_map(gm, names=names)
    tab = dict(id1=hs.i.astype(str), id2=hs.j.astype(str), hap1=hs.hap_i.astype(np.int64),
               hap2=hs.hap_j.astype(np.int64), chrom=np.array(names)[np.asarray(hs.chrom, int)],
               start_cm=np.asarray(hs.start_cm, float), end_cm=np.asarray(hs.end_cm, float))
    keys = [tuple(sorted((str(idx[i]), str(idx[j])))) for i, j in cand.tolist()]
    pairs = list(zip(cand.tolist(), keys))
    want = set(keys)
    m = np.fromiter((tuple(sorted((x, y))) in want for x, y in
                     zip(tab['id1'].tolist(), tab['id2'].tolist())), bool, count=tab['id1'].size)
    T = subset({k: v[m] for k, v in tab.items()}, sorted({x for k in keys for x in k}))
    log('%s: %d IBD pairs, %d true segments among them (%.0f s)'
        % (prep['pop'], len(pairs), T['id1'].size, time.time() - t0))
    n = imp['n']
    arr = imp['arrays']
    fam = fi.FamilyGraph.from_pedigree(arr['mother'], arr['father'], arr['row'], arr['sex'],
                                       n_rows=n)
    kw = dict(chrom=imp['chrom'], pos=imp['pos'], cm=imp['cm'], n_threads=a.threads)
    geno = (imp['packed'], n)
    probands = np.flatnonzero(np.isfinite(imp['S'][:, 0]))
    arms = {}

    def run(key, **o):
        t1 = time.time()
        r = fi.impute(geno, fam, key, **kw, **o)
        rows = np.asarray(r.individuals, dtype=np.int64)
        ps = np.full((n, imp['S'].shape[1]), np.nan, dtype=np.float32)
        ps[rows] = np.asarray(r.par_sum, dtype=np.float32)
        log('  %s: %d probands, %.0f s' % (key, rows.size, time.time() - t1))
        return ps
    arms['uaf'] = run('uaf_pop')
    arms['exact (J-0)'] = run('snipar_rel:prior=mendelian', ibd=imp['ibd'])
    for cn in a.calls.split(','):
        if cn == 'infer':
            arms['infer'] = run('snipar_rel:prior=mendelian', ibd='infer')
            continue
        C, _ = call(T, CALLS[cn], sorted({x for k in keys for x in k}), maps, a.seed, 'snipar',
                    cn, False, false_pairs=keys)
        C.pop('_switches', None)
        arms[cn] = run('snipar_rel:prior=mendelian', ibd=site_states(C, pairs, imp, names))
    ok = np.ones(probands.size, bool)
    errs = {}
    for name, ps in arms.items():
        see, stt, cnt = J0.sq_errors(imp, probands, ps[probands])
        errs[name] = (see, stt, cnt)
        if name != 'uaf':
            ok &= cnt > 0
    out = dict(profiles=records, pop=prep['pop'], probands=int(ok.sum()), arms={})
    for name, (see, stt, cnt) in errs.items():
        out['arms'][name] = float(see[ok].sum() / max(stt[ok].sum(), 1e-300))
    u, t = out['arms']['uaf'], out['arms']['exact (J-0)']
    log('%s: %d probands covered by every arm' % (prep['pop'], out['probands']))
    for name, v in out['arms'].items():
        log('  %-12s MSE/Var(T) %.4f  loss vs exact %.4f (%.1f%% of uaf-exact)'
            % (name, v, v - t, 100 * (v - t) / max(u - t, 1e-12)))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(out, f)


def main(argv=None):
    from falconer.fam_impute.transmission import ChainOptions
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('census')
    c.add_argument('--pop', default='rm')
    c.add_argument('--preset', default='unphased', choices=('unphased', 'phased'))
    c.add_argument('--calls', default='true,thr2,thr4,end,false,all')
    c.add_argument('--seed', type=int, default=1)
    c.add_argument('--scale', type=float, default=1.0)
    c.add_argument('--couples', type=int, default=40)
    c.add_argument('--max-live', type=int, default=ChainOptions().max_live)
    c.add_argument('--max-steps', type=int, default=ChainOptions().max_steps)
    c.add_argument('--prune', type=float, default=1e-6)
    c.add_argument('--chrom-seconds', type=float, default=120.0)
    c.add_argument('--budget', type=float, default=None)
    c.add_argument('--truth', action='store_true')
    c.add_argument('--readout', action='store_true',
                   help='readout calibration of the parental sum (readout_sums)')
    c.add_argument('--merge-equal', action='store_true',
                   help='merge consecutive intervals with equal codes (bench-only patch)')
    c.add_argument('--part', default='0/1', help='k/n: this job traces couples k, k+n, ...')
    c.add_argument('--soft', default='', choices=[''] + sorted(SOFT),
                   help='soft evidence (J-3): the edits in use (module notes)')
    c.add_argument('--mask-file', default=None,
                   help="a masked-regions file (read_region_mask) for the 'real' call models")
    c.add_argument('--out')
    sn = sub.add_parser('snipar')
    sn.add_argument('--work', required=True, help="a J-0 work directory (prep.pkl, imp.pkl)")
    sn.add_argument('--calls', default='true,thr2,thr4,end,false,switch,all,infer')
    sn.add_argument('--seed', type=int, default=1)
    sn.add_argument('--threads', type=int, default=1)
    sn.add_argument('--out')
    r = sub.add_parser('report')
    r.add_argument('--inputs', required=True)
    r.add_argument('--detail', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'census':
        cmd_census(a)
    elif a.cmd == 'snipar':
        cmd_snipar(a)
    else:
        cmd_report(a)


if __name__ == '__main__':
    main()
