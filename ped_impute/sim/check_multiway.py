"""Check of pedImpute's segment-level multi-way evidence (task C2) on simulated cohorts.

Three stages, each a subcommand, so that runs split into Slurm jobs:

prepare   simulate a population with popstatgensim, recruit a cohort, and build the input:
          exact IBD segments of at least --min-cm among the recruited, their pair summaries
          (the `segments` profile, as `check_pairs.py`) and the segments themselves with the
          phase a statistical phaser would report (`segments.randomize_phase`: an independent
          flip of each person's haplotype index per chromosome, optional switch errors at
          --switch-per-cm, which split segments).  Layer 1 (`pairs.infer_pairs`, sample values
          learned) and layer 2 (`skeleton.build`) run on it.  Writes `cache.pkl` (simulated
          data only): the input, both layers, the true class of every listed pair and the
          population's parent arrays for the true pedigree of each block.
run       per block (in parallel): the pairwise search at --search-delta, then the kept
          hypotheses re-weighted by each variant (`multiway.rescore_block`, trimmed to delta
          log 1000): 'pairwise' (no term), 'all' (the terms of C2 and C3: side, overlap,
          sibship, hap), each term alone, the two single-relative phase terms with the side
          term ('side_hap', 'side_hapseq') and 'all_hapseq' (the default terms,
          `multiway.DEFAULT_TERMS`); plus B3's layer 3 as it
          is ('layer3', `search.search_block` at the default delta) for the reference and the
          cost; 'search', the default terms inside the search (`search.search_block` with
          the block's evidence, stopping at --search-delta and keeping delta log 1000;
          `multiway.infer_pedigrees` mode 'search'), and 'rescore_spacecand', the wide set re-scored by the same terms with
          the search's candidate relatives (`BlockEvidence.prepare_search`), which separates
          the candidate rule from the search.  Exactness: on blocks with at most --enum-max
          combinations that the search finished, every pedigree is enumerated
          (`search.enumerate_block`) and re-scored with the search's candidates; the kept
          set and posteriors are compared with the search's.  For every block the true pedigree is built from the population
          (`slots.Partition.from_parents`) and read with the same code as the hypotheses
          (`multiway.Structure`): the true type of every pair of its people, and the true side
          of every relative of every person.  Writes `rows.npz` (pair posteriors of every
          variant for the listed pairs inside a block, their true class, flags) and
          `triples.npz` (side probabilities: for every person and two relatives that are both
          sided in the true pedigree, the probability each variant gives to "same side",
          "different sides" and neither) and `blocks.json` (cost, residual, P(true pedigree)).
report    metrics by variant, written as `report.json` and `report.md`: second- and
          third-degree accuracy within the degree (top-1, log score, Brier) on all searched
          pairs and on the pairs between a sibship of the skeleton and a relative outside it;
          side assignment (accuracy, log score, Brier, reliability) on all such triples and on
          those whose two relatives are not related to each other within degree 3 (where the
          pairs cannot tell); calibration (ECE, reliability) of the pair posteriors; cost.

With `prepare --caller hapibd` the segments are REAL hap-IBD 1.0 calls on a phased VCF of the
cohort (phase randomized per person and chromosome afterwards), and the pair statistics are
derived from them (`segments.summarize_pairs`); the likelihood library stays the exact
`segments` one (no hap-IBD profile exists yet), as does the sibship library.

Populations: `age_matched` (D-0059: `BirthYearModel.realistic_couples()` with
`Assortment(r=0.85, on="age")`) or `random` (birth years after the run), with popstatgensim's
UK 1970 partner and offspring presets.  Designs: popstatgensim presets with --fraction and
--enrich (first-degree relatives of the recruited added, which makes sibships).

    PYTHONPATH=<popstatgensim>/src python ped_impute/sim/check_multiway.py prepare --out DIR
        [--n 30000] [--generations 6] [--design sparse_all_ages] [--fraction 0.04]
        [--enrich 0.5] [--min-cm 3] [--switch-per-cm 0] [--seed 1] [--population age_matched]
    python ped_impute/sim/check_multiway.py run --out DIR [--procs 4] [--time-limit 20]
        [--search-delta 13.8] [--max-people 40]
    python ped_impute/sim/check_multiway.py report --runs NAME=DIR ... --out DIR
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from falconer.ped_impute import multiway as MW         # noqa: E402
from falconer.ped_impute import pairs as Pa            # noqa: E402
from falconer.ped_impute import schema as S            # noqa: E402
from falconer.ped_impute import search as Se           # noqa: E402
from falconer.ped_impute import segments as G          # noqa: E402
from falconer.ped_impute import skeleton as Sk         # noqa: E402
from falconer.ped_impute import slots as Sl            # noqa: E402
from falconer.ped_impute import types as T             # noqa: E402
from falconer.ped_impute import validate as V          # noqa: E402

VARIANTS = ('layer3', 'pairwise', 'all', 'all_nohap', 'side', 'overlap', 'sibship', 'hap',
            'hapseq', 'side_hap', 'side_hapseq', 'all_hapseq', 'rescore_spacecand', 'search')
_OFF = {t: 0.0 for t in MW.TERMS}
WEIGHTS = {'pairwise': None,
           'all': dict(_OFF, side=1.0, overlap=1.0, sibship=1.0, hap=1.0),   # tasks C2 + C3
           'all_nohap': dict(_OFF, side=1.0, overlap=1.0, sibship=1.0),     # the terms of C2
           'side': dict(_OFF, side=1.0), 'overlap': dict(_OFF, overlap=1.0),
           'sibship': dict(_OFF, sibship=1.0), 'hap': dict(_OFF, hap=1.0),
           'hapseq': dict(_OFF, hapseq=1.0),
           'side_hap': dict(_OFF, side=1.0, hap=1.0),
           'side_hapseq': dict(_OFF, side=1.0, hapseq=1.0),
           'all_hapseq': dict(_OFF, side=1.0, overlap=1.0, sibship=1.0, hapseq=1.0)}
# the default terms inside the search ('search', `multiway.infer_pedigrees` mode 'search'), and
# the same terms re-scoring the wide set with the search's candidate relatives
WEIGHTS['search'] = WEIGHTS['rescore_spacecand'] = WEIGHTS['all_hapseq']
# unoriented second-degree classes (task C3): raw type codes of half-siblings, grandparent and
# grandchild, aunt/uncle and niece/nephew
CLASS3 = {'HS': ('u1v1a1',), 'GP': ('u2v0a1', 'u0v2a1'), 'AV': ('u2v1a2', 'u1v2a2')}
DIST = 'D'


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


# ---- prepare -------------------------------------------------------------------------------

def simulate(args):
    import popstatgensim as psg
    from popstatgensim.mating import Assortment, Mating, Offspring, Partners
    from popstatgensim.population import BirthYearModel, assign_birth_years
    kw = dict(partners=Partners.preset('uk_1970'), offspring=Offspring.preset('uk_1970'))
    if args.population == 'age_matched':
        pop = psg.Population(genome=psg.GenomeMap.human_like(args.n_sites),
                             founders=psg.founders.Independent(n=args.n), seed=args.seed,
                             storage='mosaic', birth_years=BirthYearModel.realistic_couples(),
                             mating=Mating(assortment=Assortment(r=args.age_r, on='age'), **kw))
        pop.run(args.generations)
    else:
        pop = psg.Population(genome=psg.GenomeMap.human_like(args.n_sites),
                             founders=psg.founders.Independent(n=args.n), seed=args.seed,
                             storage='mosaic', mating=Mating(**kw))
        pop.run(args.generations)
        assign_birth_years(pop, BirthYearModel(), seed=args.seed + 1)
    return pop


def cohort_input(pop, idx, min_cm, switch_per_cm, seed):
    """(PedInput with pair_summary and phased segments, true types of the listed pairs,
    {chrom: cM})."""
    from popstatgensim.cohort import relatedness as R
    ind = pop.individuals
    seg = R.ibd_segments_among(pop, idx, min_cm)
    s = R.pair_ibd_summary(pop, seg, R.ibd_states(pop, seg), merge_gap_cm=1.0)
    label = np.random.default_rng(seed).permutation(idx.size)
    name = {int(g): 's%07d' % label[q] for q, g in enumerate(idx.tolist())}
    ids = np.array([name[int(g)] for g in idx])
    a = np.array([name[int(g)] for g in s.i])
    b = np.array([name[int(g)] for g in s.j])
    flip = a > b
    gi, gj = np.where(flip, s.j, s.i), np.where(flip, s.i, s.j)
    a, b = np.where(flip, b, a), np.where(flip, a, b)
    chrom_cm = {str(c + 1): float(x) for c, x in enumerate(np.asarray(pop.genome.map.chrom_cm))}
    tab = {'id1': np.array([name[int(g)] for g in seg.i]),
           'id2': np.array([name[int(g)] for g in seg.j]),
           'hap1': seg.hap_i.astype(np.int64), 'hap2': seg.hap_j.astype(np.int64),
           'chrom': (seg.chrom + 1).astype(str), 'start_cm': seg.start_cm,
           'end_cm': seg.end_cm, 'start_bp': np.round(seg.start_cm * 1e6).astype(np.int64),
           'end_bp': np.round(seg.end_cm * 1e6).astype(np.int64)}
    sw = tab['id1'] > tab['id2']                        # canonical pairs, id1 < id2
    tab['id1'], tab['id2'] = np.where(sw, tab['id2'], tab['id1']), np.where(sw, tab['id1'],
                                                                            tab['id2'])
    tab['hap1'], tab['hap2'] = np.where(sw, tab['hap2'], tab['hap1']), np.where(sw, tab['hap1'],
                                                                                tab['hap2'])
    tab = G.randomize_phase(tab, seed=seed + 7, switch_per_cm=switch_per_cm, chrom_cm=chrom_cm,
                            min_cm=min_cm)
    individuals = {'iid': ids,
                   'sex': S.sex_int8_to_names(np.asarray(ind.sex)[idx].astype(np.int8)),
                   'birth_year': np.floor(np.asarray(ind.attrs['birth_year'])[idx])}
    ps = {'id1': a, 'id2': b, 'profile': np.full(a.size, 'segments'),
          'ibd1': s.ibd1, 'ibd2': s.ibd2, 'n_seg_merged': s.n_seg_merged.astype(np.int64)}
    prof = S.EvidenceProfile(tool='simulated', mode='exact', min_cm=float(min_cm),
                             map='sex-averaged', inclusion_rule='n_seg_merged>=1')
    inp = S.PedInput(individuals=individuals, pair_summary=ps, profiles={'segments': prof},
                     universe={'iid': ids}, segments=tab).validate()
    truth = R.pair_types(pop.pedigree, gi, gj)
    return inp, truth, chrom_cm


def hapibd_input(pop, idx, inp_exact, args, work):
    """The cohort's input from REAL hap-IBD 1.0 run on its phased genotypes (as the C4 check):
    a phased VCF of the map's sites (phase as simulated, so the haplotype index is the parent of
    origin; `randomize_phase` then flips each person's index per chromosome, which is what
    statistical phasing gives, switch errors aside), a PLINK map, hap-IBD with
    min-output --min-cm, the adapter (`adapters.hapibd.read`), and pair statistics from the
    called segments (`segments.summarize_pairs`).  Same people, ids, sex and birth years as the
    exact input.  Returns (PedInput, global index of each listed pair's two people)."""
    import gzip
    import subprocess
    from falconer.ped_impute.adapters import hapibd as H
    os.makedirs(work, exist_ok=True)
    mp_ = pop.genome.map
    chrom = np.asarray(mp_.chrom)
    pos = np.asarray(mp_.pos_bp)
    cm = np.asarray(mp_.pos_cm)
    ids = np.asarray(inp_exact.individuals['iid'])
    t0 = time.time()
    hap = np.asarray(pop.genome.haplotypes(idx))              # (n, 2, m)
    lut = np.array([b'0|0', b'0|1', b'1|0', b'1|1'], dtype=object)
    code = (2 * hap[:, 0, :].astype(np.int8) + hap[:, 1, :]).T   # (m, n)
    del hap
    vcf = os.path.join(work, 'phased.vcf.gz')
    with gzip.open(vcf, 'wb', compresslevel=1) as f:
        f.write(b'##fileformat=VCFv4.2\n##FORMAT=<ID=GT,Number=1,Type=String,Description='
                b'"Genotype">\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t'
                + '\t'.join(ids.tolist()).encode() + b'\n')
        for k in range(code.shape[0]):
            f.write(('%d\t%d\tv%d\tA\tC\t.\t.\t.\tGT\t' % (chrom[k] + 1, pos[k], k)).encode()
                    + b'\t'.join(lut[code[k]].tolist()) + b'\n')
    mpath = os.path.join(work, 'map.plink')
    with open(mpath, 'w') as f:
        for k in range(chrom.size):
            f.write('%d\tv%d\t%.6f\t%d\n' % (chrom[k] + 1, k, cm[k], pos[k]))
    log('wrote the phased VCF (%d sites, %.0fs)' % (chrom.size, time.time() - t0))
    jar = os.path.expanduser('~/my_software/hap-ibd/hap-ibd.jar')
    cmd = ['java', '-Xmx%dg' % args.java_gb, '-jar', jar, 'gt=' + vcf, 'map=' + mpath,
           'out=' + os.path.join(work, 'hapibd'), 'min-output=%g' % args.min_cm,
           'min-markers=%d' % args.min_markers, 'nthreads=%d' % args.threads]
    t0 = time.time()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    log('hap-IBD (%.0fs): %s' % (time.time() - t0, ' '.join(cmd[3:])))
    seg = H.read_ibd(os.path.join(work, 'hapibd.ibd.gz'), map=mpath)
    seg = G.randomize_phase(seg, seed=args.seed + 11, min_cm=0.0)
    genome_cm = float(np.asarray(mp_.chrom_cm).sum())
    ps = G.summarize_pairs(seg, genome_cm)
    prof = S.EvidenceProfile(tool='hap-ibd', mode='segments', min_cm=float(args.min_cm),
                             map='sex-averaged', inclusion_rule='haplotype segments of at least '
                                                                '%g cM' % args.min_cm)
    inp = S.PedInput(individuals=inp_exact.individuals, pair_summary=ps,
                     profiles={'segments': prof}, universe=inp_exact.universe,
                     segments=seg).validate()
    g_of = {x: int(g) for x, g in zip(ids.tolist(), idx.tolist())}
    gi = np.array([g_of[x] for x in ps['id1'].tolist()], np.int64)
    gj = np.array([g_of[x] for x in ps['id2'].tolist()], np.int64)
    return inp, gi, gj


def stage_prepare(args):
    from popstatgensim.cohort import SamplingDesign, sample_cohort
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    pop = simulate(args)
    log('simulated %d individuals (%.0fs)' % (pop.individuals.n, time.time() - t0))
    sc = sample_cohort(pop, SamplingDesign.preset(args.design, fraction=args.fraction,
                                                  enrich=args.enrich), seed=args.seed + 2)
    idx = np.asarray(sc.cohort.idx)
    inp, truth, chrom_cm = cohort_input(pop, idx, args.min_cm, args.switch_per_cm, args.seed + 3)
    if args.no_ages:
        ind_ = dict(inp.individuals, birth_year=np.full(idx.size, np.nan))
        inp = S.PedInput(individuals=ind_, pair_summary=inp.pair_summary, profiles=inp.profiles,
                         universe=inp.universe, segments=inp.segments).validate()
    if args.caller == 'hapibd':
        from popstatgensim.cohort import relatedness as R
        n_exact = len(inp.segments['id1'])
        inp, gi, gj = hapibd_input(pop, idx, inp, args, os.path.join(args.out, 'hapibd'))
        truth = R.pair_types(pop.pedigree, gi, gj)
        log('hap-IBD: %d segments (exact: %d)' % (len(inp.segments['id1']), n_exact))
    log('cohort %d (%d enriched), %d listed pairs, %d segments' % (
        idx.size, int(sc.enriched.sum()), len(inp.pair_summary['id1']), len(inp.segments['id1'])))
    t1 = time.time()
    res = Pa.infer_pairs(inp, min_kinship=None, n_iter=60)
    L2 = Sk.build(res, inp.individuals)
    d_max = int(max(T.degree_array(res.codes)))
    tcl = V.scored_truth(truth, d_max)
    log('layers 1 and 2 (%.0fs): %d blocks' % (time.time() - t1, len(L2.blocks)))
    ind = pop.individuals
    cache = {'args': vars(args), 'inp': inp, 'res': res, 'L2': L2, 'truth_class': tcl,
             'glob': idx, 'mother': np.asarray(ind.mother, np.int64),
             'father': np.asarray(ind.father, np.int64), 'chrom_cm': chrom_cm,
             'genome_cm': float(sum(chrom_cm.values())),
             'info': {'n_individuals': int(ind.n), 'n_sampled': int(idx.size),
                      'n_enriched': int(sc.enriched.sum()), 'n_listed': int(res.data.n),
                      'n_segments': int(len(inp.segments['id1'])),
                      'n_blocks': len(L2.blocks),
                      'sibships': int(np.unique(L2.skeleton['family'][
                          L2.skeleton['family'] >= 0]).size),
                      'seconds_prepare': time.time() - t0}}
    with open(os.path.join(args.out, 'cache.pkl'), 'wb') as f:
        pickle.dump(cache, f)
    log('wrote cache: %s' % json.dumps(cache['info']))


# ---- run -----------------------------------------------------------------------------------

_G = {}


def _mapped(raw, d_max):
    if raw in (T.UNRELATED, T.COMPLEX):
        return raw
    return Sl.to_type_space(raw, d_max)


def _close(code):
    """Explicit type of degree 1 to 3, else None."""
    if code in (None, T.UNRELATED, T.COMPLEX) or not code.startswith('u'):
        return None
    t = T.get_type(code) if code in T.TYPES else None
    return code if (t is not None and t.explicit and t.degree is not None
                    and 1 <= t.degree <= 3) else None


def _config(st, n, d_max):
    """{(a, b): explicit type of degree <= 3} of a Structure (a < b)."""
    out = {}
    for a in range(n):
        for b in range(a + 1, n):
            c = st.rel.get((a, b))
            m = _close(_mapped(c, d_max)) if c is not None else None
            if m is not None:
                out[(a, b)] = m
    return out


def _run_block(b):
    g = _G
    L2, res, rows, mw = g['L2'], g['res'], g['rows'], g['mw']
    r = rows.get(b, [])
    kw = dict(time_limit=g['time_limit'])
    out = {'block': b}
    t0 = time.perf_counter()
    l3 = Se.search_block(L2, res, b, rows=r, **kw)
    out['seconds_layer3'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    wide = Se.search_block(L2, res, b, rows=r, delta=g['search_delta'], **kw)
    out['seconds_wide'] = time.perf_counter() - t0
    ev = mw.block(L2, b)
    reps = np.asarray(wide.reps)
    n = reps.size
    # the true pedigree of the block, read like the hypotheses
    Pt = Sl.Partition.from_parents(g['mother'], g['father'], g['glob'][reps])
    st_t = MW.Structure(Pt)
    d_max = g['d_max']
    truth_cfg = _config(st_t, n, d_max)
    representable = not any(c == T.COMPLEX for c in
                            (_mapped(st_t.rel.get((a, bb)), d_max) for a in range(n)
                             for bb in range(a + 1, n) if (a, bb) in st_t.rel))
    # structures of the wide set (shared by every variant)
    sts = {id(h.partition): MW.Structure(h.partition) for h in wide.hypotheses}
    t0 = time.perf_counter()
    ev.prepare(list(sts.values()))
    terms = {id(h.partition): ev.terms(h.partition, sts[id(h.partition)])[0]
             for h in wide.hypotheses}
    out['seconds_terms'] = time.perf_counter() - t0
    # side triples of the truth: person a, relatives b < c both sided (degree <= 3)
    trip = []
    for a in range(n):
        rel = [x for x in range(n) if x != a and st_t.side.get((a, x), -1) >= 0
               and _close(_mapped(st_t.rel[(a, x)], d_max)) is not None]
        for i in range(len(rel)):
            for j in range(i + 1, len(rel)):
                bb, c = rel[i], rel[j]
                same = st_t.side[(a, bb)] == st_t.side[(a, c)]
                related = _close(_mapped(st_t.rel.get((bb, c)), d_max)) is not None \
                    if (bb, c) in st_t.rel else False
                trip.append((a, bb, c, same, related))
    # the default terms inside the search, with their own candidate relatives
    ev_s = mw.block(L2, b)
    t0 = time.perf_counter()
    srch = Se.search_block(L2, res, b, rows=r, evidence=ev_s, weights=WEIGHTS['search'],
                           search_delta=g['search_delta'], **kw)
    out['seconds_search'] = time.perf_counter() - t0
    out['search_evidence_seconds'] = srch.stats['evidence_seconds']
    out['approximate_search'] = bool(srch.approximate)
    out['approximate_layer3'] = bool(l3.approximate)
    out['expanded'] = {'layer3': l3.stats['expanded'], 'wide': wide.stats['expanded'],
                       'search': srch.stats['expanded']}
    # exactness: every pedigree enumerated, re-scored with the search's candidates
    out['exact'] = {'enumerated': False}
    if g['enum_max'] and not srch.approximate:
        t0 = time.perf_counter()
        try:
            en = Se.enumerate_block(L2, res, b, rows=r, max_combos=g['enum_max'])
        except ValueError:
            en = None
        if en is not None:
            rs = MW.rescore_block(L2, res, en, ev_s, rows=r, weights=WEIGHTS['search'],
                                  prepare=False)
            ks = sorted(h.partition.canonical_key() for h in srch.hypotheses)
            ke = sorted(h.partition.canonical_key() for h in rs.hypotheses)
            dp = max([float(np.abs(srch.pair_post_kept[q] - rs.pair_post_kept[q]).max())
                      for q in rs.pair_post_kept] + [0.0])
            pe = {h.partition.canonical_key(): h.p for h in rs.hypotheses}
            dh = max([abs(h.p - pe.get(h.partition.canonical_key(), 0.0))
                      for h in srch.hypotheses] + [0.0])
            out['exact'] = {'enumerated': True, 'same_set': ks == ke, 'max_dpair': dp,
                            'max_dhyp': dh, 'n_enumerated': len(en.hypotheses),
                            'kept': len(ke), 'seconds': time.perf_counter() - t0}
            # the pairwise searches against the same enumeration, each at its own window:
            # layer 3 at the default delta, and the wide search mode 'rescore' starts from
            lse = [h.log_score for h in en.hypotheses]
            top = max(lse)
            for name, br, dl in (('layer3', l3, Se.DEFAULT_DELTA),
                                 ('wide', wide, g['search_delta'])):
                if br.approximate:
                    out['exact'][name + '_same_set'] = None
                    continue
                kb = sorted(h.partition.canonical_key() for h in br.hypotheses)
                kn = sorted(h.partition.canonical_key() for h in en.hypotheses
                            if h.log_score >= top - dl)
                out['exact'][name + '_same_set'] = kb == kn
                out['exact'][name + '_best_kept'] = bool(
                    br.hypotheses and abs(br.hypotheses[0].log_score - top) < 1e-6)
    sib_people = set(x for S_ in ev.sibs for x in S_)
    out['n_people'] = int(n)
    out['n_sibships'] = len(ev.sibs)
    out['representable'] = bool(representable)
    out['wide_kept'] = wide.n_pedigrees
    out['wide_residual'] = wide.residual
    out['approximate'] = bool(wide.approximate)
    res_v, side_v, cfg_v = {}, {}, {}
    for v in VARIANTS:
        if v == 'layer3':
            br = l3
            hyps = [(h, MW.Structure(h.partition)) for h in br.hypotheses]
        elif v == 'search':
            br = srch
            hyps = [(h, MW.Structure(h.partition)) for h in br.hypotheses]
        elif v == 'rescore_spacecand':
            br = MW.rescore_block(L2, res, wide, ev_s, rows=r, weights=WEIGHTS[v],
                                  structures=sts, prepare=False)
            hyps = [(h, sts[id(h.partition)]) for h in br.hypotheses]
        else:
            w = WEIGHTS[v]
            br = MW.rescore_block(L2, res, wide, None if w is None else ev, rows=r,
                                  weights=w, structures=sts)
            hyps = [(h, sts[id(h.partition)]) for h in br.hypotheses]
        res_v[v] = {int(k): np.asarray(p) for k, p in br.pair_post.items()}
        ps = np.zeros((len(trip), 3))
        pc = 0.0
        for h, st in hyps:
            for q, (a, bb, c, same, related) in enumerate(trip):
                s1, s2 = st.side.get((a, bb), -1), st.side.get((a, c), -1)
                if s1 >= 0 and s2 >= 0:
                    ps[q, 0 if s1 == s2 else 1] += h.p
                else:
                    ps[q, 2] += h.p
            if _config(st, n, d_max) == truth_cfg:
                pc += h.p
        side_v[v] = ps
        cfg_v[v] = {'p_true': (1.0 - br.residual) * pc, 'residual': br.residual,
                    'kept': br.n_pedigrees,
                    'top_true': bool(hyps and _config(hyps[0][1], n, d_max) == truth_cfg)}
    out['rows'] = res_v
    out['trip'] = [(a, bb, c, same, related, a in sib_people) for a, bb, c, same, related
                   in trip]
    out['side'] = side_v
    out['config'] = cfg_v
    # rows of pairs between a skeleton sibship and a relative outside it
    pos = {int(x): q for q, x in enumerate(reps.tolist())}
    grp = {}
    for rr in r:
        a = pos.get(int(L2.rep[res.data.row1[rr]]))
        c = pos.get(int(L2.rep[res.data.row2[rr]]))
        if a is None or c is None:
            continue
        grp[int(rr)] = any((a in S_) != (c in S_) for S_ in ev.sibs)
    out['sib_group_row'] = grp
    return out


def stage_run(args):
    with open(os.path.join(args.out, 'cache.pkl'), 'rb') as f:
        c = pickle.load(f)
    res, L2, inp = c['res'], c['L2'], c['inp']
    auto = args.model_switch_per_cm == 'auto'
    params = MW.MultiwayParams(terms=MW.TERMS,
                               switch_per_cm=0.0 if auto else float(args.model_switch_per_cm))
    seg = inp.segments
    if args.extra_switch_per_cm > 0:        # more phase errors on top of the prepared ones
        seg = G.randomize_phase(seg, seed=args.seed + 31,
                                switch_per_cm=args.extra_switch_per_cm,
                                chrom_cm=c['chrom_cm'], min_cm=c['args']['min_cm'])
        log('extra switch errors at %g per cM: %d segments (was %d)' % (
            args.extra_switch_per_cm, len(seg['id1']), len(inp.segments['id1'])))
    idx = G.SegmentIndex(seg)
    mw = MW.Multiway(idx, inp.individuals['iid'], params, min_cm=c['args']['min_cm'],
                     genome_cm=c['genome_cm'])
    sw_info = None
    if auto:                                # the rate from the cohort's parent-offspring pairs
        mw, sw_info = MW.resolve_switch_rate(mw, res)
        params = mw.params
        log('switch rate (auto): %s' % (sw_info,))
    rows = Se._block_rows(L2, res)
    blocks = [b.block for b in L2.blocks if b.uncertain.size or rows.get(b.block)]
    if args.max_people:
        blocks = [b for b in blocks if L2.blocks[b].reps.size <= args.max_people]
    size = {b: int(L2.blocks[b].reps.size) for b in blocks}
    blocks.sort(key=lambda b: -size[b])
    if args.max_blocks and len(blocks) > args.max_blocks:     # a spread over sizes (debug)
        blocks = [blocks[q] for q in np.linspace(0, len(blocks) - 1, args.max_blocks)
                  .round().astype(int)]
    d_max = int(max(T.degree_array(res.codes)))
    _G.update(L2=L2, res=res, rows=rows, mw=mw, time_limit=args.time_limit,
              enum_max=args.enum_max,
              search_delta=args.search_delta, mother=c['mother'], father=c['father'],
              glob=np.asarray(c['glob']), d_max=d_max)
    log('%d blocks (max %d people), %d processes' % (len(blocks), max(size.values()),
                                                      args.procs))
    t0 = time.time()
    if args.procs > 1:
        with mp.get_context('fork').Pool(args.procs) as pool:
            outs = pool.map(_run_block, blocks, chunksize=1)
    else:
        outs = [_run_block(b) for b in blocks]
    wall = time.time() - t0
    log('searched in %.0fs' % wall)
    tcl = c['truth_class']
    col = {cc: q for q, cc in enumerate(res.codes)}
    R_rows, R_y, R_blk, R_sib, R_grp, R_rep = [], [], [], [], [], []
    P = {v: [] for v in VARIANTS}
    for o in outs:
        rs = sorted(o['rows']['pairwise'])
        for rr in rs:
            if tcl[rr] not in col:
                continue
            R_rows.append(rr)
            R_y.append(col[tcl[rr]])
            R_blk.append(o['block'])
            R_sib.append(o['n_sibships'] > 0)
            R_grp.append(o['sib_group_row'].get(rr, False))
            R_rep.append(o['representable'])
            for v in VARIANTS:
                P[v].append(o['rows'][v].get(rr, res.post[rr]))
    rows_arr = np.array(R_rows, np.int64)
    np.savez_compressed(os.path.join(args.out, 'rows.npz'), row=rows_arr, y=np.array(R_y),
                        block=np.array(R_blk), sib_block=np.array(R_sib, bool),
                        sib_group=np.array(R_grp, bool), representable=np.array(R_rep, bool),
                        layer1=res.post[rows_arr], codes=np.array(res.codes),
                        **{'post_' + v: np.array(P[v]) for v in VARIANTS})
    T_same, T_rel, T_sib, T_rep, T_blk = [], [], [], [], []
    SP = {v: [] for v in VARIANTS}
    for o in outs:
        for q, (a, bb, cc, same, related, insib) in enumerate(o['trip']):
            T_same.append(same)
            T_rel.append(related)
            T_sib.append(insib)
            T_rep.append(o['representable'])
            T_blk.append(o['block'])
            for v in VARIANTS:
                SP[v].append(o['side'][v][q])
    np.savez_compressed(os.path.join(args.out, 'triples.npz'), same=np.array(T_same, bool),
                        related=np.array(T_rel, bool), focal_in_sibship=np.array(T_sib, bool),
                        representable=np.array(T_rep, bool), block=np.array(T_blk),
                        **{'side_' + v: np.array(SP[v]).reshape(-1, 3) for v in VARIANTS})
    blocks_out = [{k: o[k] for k in ('block', 'n_people', 'n_sibships', 'representable',
                                     'wide_kept', 'wide_residual', 'approximate',
                                     'seconds_layer3', 'seconds_wide', 'seconds_terms',
                                     'seconds_search', 'search_evidence_seconds',
                                     'approximate_search',
                                     'approximate_layer3', 'expanded', 'exact',
                                     'config')} for o in outs]
    with open(os.path.join(args.out, 'blocks.json'), 'w') as f:
        json.dump({'wall_seconds': wall, 'procs': args.procs, 'args': vars(args),
                   'multiway_params': dict(vars(params)), 'switch_rate': sw_info, 'phased': mw.phased,
                   'blocks': blocks_out}, f, indent=0, default=float)
    log('wrote rows.npz (%d rows), triples.npz (%d), blocks.json' % (rows_arr.size,
                                                                     len(T_same)))


# ---- report --------------------------------------------------------------------------------

def _within(P, Y, codes, d):
    """Metrics within degree d over rows whose true type has degree d: the posterior
    restricted to the degree's types and renormalized."""
    deg = T.degree_array(codes)
    cols = np.flatnonzero(deg == d)
    m = np.isin(Y, cols)
    if not m.any():
        return None
    Q = P[m][:, cols]
    mass = Q.sum(axis=1, keepdims=True)
    Q = Q / np.maximum(mass, 1e-300)
    y = np.searchsorted(cols, Y[m])
    k = np.arange(y.size)
    onehot = np.zeros_like(Q)
    onehot[k, y] = 1
    return {'n': int(m.sum()), 'top1': float((Q.argmax(axis=1) == y).mean()),
            'log_score': float(np.log(np.clip(Q[k, y], 1e-300, 1)).mean()),
            'brier': float(((Q - onehot) ** 2).sum(axis=1).mean()),
            'p_degree': float(mass.mean())}


def _by_class(P, Y, codes):
    """Second-degree rows by the true unoriented class (CLASS3): the top-1 within degree 2 of
    the class (posterior mass summed over its orientations) and the mean probability of the
    class, per class and over all three (accuracy: the class with most mass is the true one)."""
    deg = T.degree_array(codes)
    cols = np.flatnonzero(deg == 2)
    col = {c: q for q, c in enumerate(codes)}
    grp = {g: [col[c] for c in cs if c in col] for g, cs in CLASS3.items()}
    m = np.isin(Y, cols)
    Q = P[m][:, cols]
    Q = Q / np.maximum(Q.sum(axis=1, keepdims=True), 1e-300)
    pos = {int(c): q for q, c in enumerate(cols)}
    M3 = np.stack([Q[:, [pos[c] for c in grp[g] if c in pos]].sum(axis=1) for g in CLASS3], 1)
    true = np.array([[g for g, cs in grp.items() if int(y) in cs][0] if any(
        int(y) in cs for cs in grp.values()) else '' for y in Y[m]])
    out = {}
    for q, g in enumerate(CLASS3):
        k = true == g
        if k.any():
            out[g] = {'n': int(k.sum()), 'accuracy': float((M3[k].argmax(axis=1) == q).mean()),
                      'mean_p': float(M3[k, q].mean())}
    k = true != ''
    names = list(CLASS3)
    out['all'] = {'n': int(k.sum()), 'accuracy': float(np.mean(
        [names[a] == t for a, t in zip(M3[k].argmax(axis=1), true[k])]))} if k.any() else None
    return out


def _side_metrics(S3, same):
    """Side assignment: S3 (n, 3) probabilities of same / different / not both sided."""
    if not len(same):
        return None
    y = np.where(same, 0, 1)
    k = np.arange(y.size)
    p = np.clip(S3[k, y], 1e-300, 1)
    onehot = np.zeros_like(S3)
    onehot[k, y] = 1
    # P(same | both sided), for reliability
    both = S3[:, 0] + S3[:, 1]
    ps = np.where(both > 0, S3[:, 0] / np.maximum(both, 1e-300), 0.5)
    bins = np.linspace(0, 1, 6)
    b = np.clip(np.digitize(ps, bins[1:-1]), 0, 4)
    rel = [{'bin': [float(bins[q]), float(bins[q + 1])], 'n': int((b == q).sum()),
            'mean_p_same': float(ps[b == q].mean()), 'freq_same': float(same[b == q].mean())}
           for q in range(5) if (b == q).any()]
    ece = sum((b == q).sum() * abs(ps[b == q].mean() - same[b == q].mean())
              for q in range(5) if (b == q).any()) / y.size
    return {'n': int(y.size), 'accuracy': float((S3.argmax(axis=1) == y).mean()),
            'log_score': float(np.log(p).mean()),
            'brier': float(((S3 - onehot) ** 2).sum(axis=1).mean()),
            'p_true_mean': float(S3[k, y].mean()), 'ece_same': float(ece),
            'reliability_same': rel, 'frac_same_true': float(same.mean())}


def stage_report(args):
    os.makedirs(args.out, exist_ok=True)
    rep = {}
    for spec in args.runs:
        name, d = spec.split('=', 1)
        R = np.load(os.path.join(d, 'rows.npz'), allow_pickle=True)
        Tr = np.load(os.path.join(d, 'triples.npz'))
        with open(os.path.join(d, 'blocks.json')) as f:
            B = json.load(f)
        codes = list(R['codes'])
        labels = [T.label(c) for c in codes]
        Y = R['y']
        ok = R['representable']
        deg = T.degree_array(codes)
        close = np.isin(deg[Y], (1, 2, 3)) & ok
        out = {'blocks': len(B['blocks']), 'rows': int(Y.size),
               'rows_close': int(close.sum()),
               'rows_sib_group': int((R['sib_group'] & close).sum())}
        for v in VARIANTS:
            Pv = R['post_' + v]
            e = {'close': V.metrics(Pv[close], Y[close], labels),
                 'deg2': _within(Pv[ok], Y[ok], codes, 2),
                 'deg3': _within(Pv[ok], Y[ok], codes, 3)}
            sg = R['sib_group'] & ok
            e['deg2_by_class'] = _by_class(Pv[ok], Y[ok], codes)
            e['deg2_sib_group'] = _within(Pv[sg], Y[sg], codes, 2)
            e['deg3_sib_group'] = _within(Pv[sg], Y[sg], codes, 3)
            for k in ('close',):
                e[k] = {kk: e[k][kk] for kk in ('n', 'log_score', 'brier', 'top1', 'ece_top1',
                                                'ece_all')}
            tm = Tr['representable']
            S3 = Tr['side_' + v]
            e['side_all'] = _side_metrics(S3[tm], Tr['same'][tm])
            un = tm & ~Tr['related']
            e['side_unrelated_relatives'] = _side_metrics(S3[un], Tr['same'][un])
            cfg = [b['config'][v] for b in B['blocks'] if b['representable']]
            e['config'] = {'n_blocks': len(cfg),
                           'mean_p_true': float(np.mean([c['p_true'] for c in cfg])),
                           'top_true': float(np.mean([c['top_true'] for c in cfg])),
                           'mean_kept': float(np.mean([c['kept'] for c in cfg])),
                           'mean_residual': float(np.mean([c['residual'] for c in cfg]))}
            out[v] = e
        sec = {k: float(sum(b[k] for b in B['blocks'])) for k in
               ('seconds_layer3', 'seconds_wide', 'seconds_terms', 'seconds_search',
                'search_evidence_seconds')}
        out['cost'] = dict(sec, wall_seconds=B['wall_seconds'], procs=B['procs'],
                           approximate=int(sum(b['approximate'] for b in B['blocks'])),
                           approximate_layer3=int(sum(b['approximate_layer3']
                                                      for b in B['blocks'])),
                           approximate_search=int(sum(b['approximate_search']
                                                      for b in B['blocks'])),
                           max_people=int(max(b['n_people'] for b in B['blocks'])))
        out['cost_per_block'] = {}
        for k, f in (('layer3', lambda b: b['seconds_layer3']),
                     ('rescore', lambda b: b['seconds_wide'] + b['seconds_terms']),
                     ('search', lambda b: b['seconds_search'])):
            x = np.array([f(b) for b in B['blocks']])
            out['cost_per_block'][k] = {q: float(np.quantile(x, float(q)))
                                        for q in ('0.5', '0.9', '0.99', '1.0')}
        ex = [b['exact'] for b in B['blocks'] if b['exact'].get('enumerated')]
        out['exact'] = {'n_enumerated': len(ex),
                        'same_set': int(sum(e['same_set'] for e in ex)),
                        'max_dpair': float(max([e['max_dpair'] for e in ex] + [0.0])),
                        'max_dhyp': float(max([e['max_dhyp'] for e in ex] + [0.0])),
                        'n_dpair_over_1e-6': int(sum(e['max_dpair'] > 1e-6 for e in ex)),
                        'max_people': int(max([b['n_people'] for b in B['blocks']
                                               if b['exact'].get('enumerated')] + [0])),
                        'mean_enumerated': float(np.mean([e['n_enumerated'] for e in ex]))
                        if ex else 0.0}
        for v in ('layer3', 'wide'):          # the pairwise searches (none before this check)
            ev_ = [e for e in ex if e.get(v + '_same_set') is not None]
            if ev_:
                out['exact'][v] = {'n': len(ev_),
                                   'same_set': int(sum(e[v + '_same_set'] for e in ev_)),
                                   'best_kept': int(sum(e[v + '_best_kept'] for e in ev_))}
        rep[name] = out
    with open(os.path.join(args.out, 'report.json'), 'w') as f:
        json.dump(rep, f, indent=1, default=float)
    lines = []
    for name, out in rep.items():
        lines.append('## %s\n' % name)
        lines.append('blocks %d, listed pairs in blocks %d (degree 1-3: %d; sibship-relative '
                     'pairs: %d); cost %s\n' % (out['blocks'], out['rows'], out['rows_close'],
                                                out['rows_sib_group'], json.dumps(out['cost'])))
        lines.append('seconds per block (quantiles) %s\n' % json.dumps(out['cost_per_block']))
        lines.append('exactness on enumerable blocks %s\n' % json.dumps(out['exact']))
        lines.append('| variant | close log | close Brier | close top1 | ECE top1 | deg2 top1 '
                     '| deg2 log | deg2 n | deg2 sib top1 | deg2 sib log | deg2 sib n | deg3 '
                     'top1 | side acc | side log | side n | side acc (unrel.) | side log '
                     '(unrel.) | side n (unrel.) | P(true ped) |')
        lines.append('|' + '---|' * 19)
        for v in VARIANTS:
            e = out[v]

            def g(x, k, f='%.3f'):
                return (f % x[k]) if x else '-'
            lines.append('| %s | %.4f | %.4f | %.4f | %.4f | %s | %s | %s | %s | %s | %s | %s '
                         '| %s | %s | %s | %s | %s | %s | %.4f |' % (
                             v, e['close']['log_score'], e['close']['brier'],
                             e['close']['top1'], e['close']['ece_top1'],
                             g(e['deg2'], 'top1'), g(e['deg2'], 'log_score'),
                             g(e['deg2'], 'n', '%d'), g(e['deg2_sib_group'], 'top1'),
                             g(e['deg2_sib_group'], 'log_score'),
                             g(e['deg2_sib_group'], 'n', '%d'), g(e['deg3'], 'top1'),
                             g(e['side_all'], 'accuracy'), g(e['side_all'], 'log_score'),
                             g(e['side_all'], 'n', '%d'),
                             g(e['side_unrelated_relatives'], 'accuracy'),
                             g(e['side_unrelated_relatives'], 'log_score'),
                             g(e['side_unrelated_relatives'], 'n', '%d'),
                             e['config']['mean_p_true']))
        lines.append('second-degree class (unoriented), accuracy / mean P of the true class '
                     '(n per class: %s)\n' % ', '.join('%s %d' % (g, v['n']) for g, v in
                                                       out['pairwise']['deg2_by_class'].items()
                                                       if g != 'all' and v))
        lines.append('| variant | HS | GP | AV | all |')
        lines.append('|---|---|---|---|---|')
        for v in VARIANTS:
            bc = out[v]['deg2_by_class']
            lines.append('| %s | %s |' % (v, ' | '.join(
                ('%.3f / %.3f' % (bc[g]['accuracy'], bc[g]['mean_p'])) if bc.get(g) else '-'
                for g in CLASS3) + ' | ' + (('%.3f' % bc['all']['accuracy']) if bc.get('all')
                                            else '-')))
        lines.append('')
    with open(os.path.join(args.out, 'report.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=30000)
    p.add_argument('--generations', type=int, default=6)
    p.add_argument('--design', default='sparse_all_ages')
    p.add_argument('--fraction', type=float, default=0.04)
    p.add_argument('--enrich', type=float, default=0.5)
    p.add_argument('--min-cm', type=float, default=3.0)
    p.add_argument('--switch-per-cm', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--population', choices=['age_matched', 'random'], default='age_matched')
    p.add_argument('--age-r', type=float, default=0.85)
    p.add_argument('--n-sites', type=int, default=200000)
    p.add_argument('--no-ages', action='store_true', help='drop the birth years (ablation)')
    p.add_argument('--caller', choices=['exact', 'hapibd'], default='exact',
                   help="segments: popstatgensim's exact ones, or real hap-IBD on the phased "
                        "genotypes")
    p.add_argument('--min-markers', type=int, default=100, help="hap-IBD's min-markers")
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--java-gb', type=int, default=8)
    p = sub.add_parser('run')
    p.add_argument('--out', required=True)
    p.add_argument('--procs', type=int, default=4)
    p.add_argument('--time-limit', type=float, default=20.0)
    p.add_argument('--search-delta', type=float, default=MW.DEFAULT_SEARCH_DELTA)
    p.add_argument('--max-people', type=int, default=0)
    p.add_argument('--extra-switch-per-cm', type=float, default=0.0,
                   help='re-randomize the prepared segments with this extra switch-error rate')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--max-blocks', type=int, default=0,
                   help='debug: run this many blocks spread over the sizes (0: all)')
    p.add_argument('--enum-max', type=int, default=10000,
                   help='exactness check: enumerate blocks with at most this many combinations '
                        '(0: off)')
    p.add_argument('--model-switch-per-cm', default='0',
                   help='the model\'s switch rate, or auto (the data\'s is set in prepare)')
    p = sub.add_parser('report')
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    {'prepare': stage_prepare, 'run': stage_run, 'report': stage_report}[args.stage](args)


if __name__ == '__main__':
    main()
