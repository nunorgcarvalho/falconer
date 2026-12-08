"""Validation of pedImpute's pedigree layer (task B6) on simulated cohorts from popstatgensim.

Layer 1 (pair posteriors) against layer 3 (pedigrees per block, pair types as their marginals)
on the same listed pairs, by true type, evidence input, sampling design and seed; reliability
of both layers; the temperature of design section 2.5 fitted by the held-out log probability of
the true pair types; and block-level checks of the pedigrees themselves.  Three stages, each a
subcommand, so the runs split into Slurm jobs of their own:

prepare   simulate a population, sample it by each design, and build the inputs:
            segments   exact IBD segments of at least --min-cm (as `check_pairs.py`)
            king_seg   real KING 2.3.2 `--ibdseg` (IBD1Seg, IBD2Seg; KING's own listing)
            king_kin   real KING 2.3.2 `--kinship --degree 4` (Kinship, IBS0)
            segments_noages   the segments input without birth years (the age ablation)
          on a PLINK export of the same people (`popstatgensim.export`), with sex and birth
          years from the simulation in every input but the last.  Layer 1 (`pairs.infer_pairs`, every
          sample-level value learned) and layer 2 (`skeleton.build`) run on each input, and the
          true class of every listed pair and of every pair of people inside a block is read
          from the pedigree.  Writes `cache_<design>_<input>.pkl` (simulated data only).
search    layer 3 (`search.search_block`, in parallel over blocks) on one cache at each
          temperature of --temperatures: every block at the first, blocks of at most
          --grid-max-people people at the others.  Writes `rows_<design>_<input>.npz` (per
          listed pair inside a block: both layers' posteriors, its true class, block, block
          size, residual) and `blocks_<design>_<input>.json` (search statistics, and per block
          the probability given to the true configuration).
refit     re-run layers 1 and 2 on the inputs of an earlier prepare (`--from`), with the
          current code, into a new run directory: the population is simulated and sampled again
          with the earlier arguments (deterministic in the seed; the people are checked to be the
          same), so the KING runs are reused.  Writes `cache_<design>_<input>.pkl` as prepare.
report    reads any number of run directories and writes, under --out, `report.json`,
          `report.md` (the tables) and `figures/` (reliability of both layers by type, the gain
          by type, the temperature curves).

Populations (--population): `random` is the population of `check_pairs.py` (random mating
with popstatgensim's UK 1970 partner and offspring presets, birth years assigned after the run
by `BirthYearModel(method=--birth-years)`); `age_matched` draws birth years during the run
(`BirthYearModel.realistic_couples()`) and matches partners on age
(`Assortment(r=--age-r, on="age")`).  The age-matched population's limitations are in the
checkpoint notes: its child-parent gap still regresses on the parent's year (slope about
-0.24 at r = 0.9) and its within-generation spread of birth years is wide (about 9 years).

The block-level check: the *configuration* of a block is the type (explicit types of degree 1
to 3, or 'distant') of every pair of its people, listed or not.  The probability layer 3 gives
the true configuration is the kept mass of the hypotheses that imply exactly it, times
$1 - r$ for the block's residual $r$; blocks whose truth holds a close complex relationship
(outside version 1's type space) are counted apart.

Needs popstatgensim on PYTHONPATH (the integration checkout) for prepare.  Usage:

    python ped_impute/sim/check_pedigrees.py prepare --out DIR [--seed 1] [--n 100000]
        [--generations 6] [--fraction 0.05] [--min-cm 3] [--designs ...] [--inputs ...]
        [--population random|age_matched] [--n-sites 200000] [--cpus 4]
    python ped_impute/sim/check_pedigrees.py refit --from DIR --out DIR2 [--designs ...]
        [--inputs ...] [--d-distant 12]
    python ped_impute/sim/check_pedigrees.py search --out DIR --design D --input I
        [--temperatures 1 1.25 1.5 2 3] [--procs 4] [--time-limit 20] [--grid-max-people 16]
    python ped_impute/sim/check_pedigrees.py report --runs NAME=DIR ... --out DIR
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from falconer.ped_impute import pairs as Pa            # noqa: E402
from falconer.ped_impute import schema as S            # noqa: E402
from falconer.ped_impute import search as Se           # noqa: E402
from falconer.ped_impute import skeleton as Sk         # noqa: E402
from falconer.ped_impute import types as T             # noqa: E402
from falconer.ped_impute import validate as V          # noqa: E402

INPUTS = ('segments', 'king_seg', 'king_kin', 'segments_noages')
DESIGNS = ('sparse_window', 'sparse_all_ages')
KING_DEGREE = 4
DISTANT = 'D'


# ---- prepare -------------------------------------------------------------------------------

def simulate(args):
    """The population and a dict of aggregate facts about it."""
    import popstatgensim as psg
    from popstatgensim.mating import Assortment, Mating, Offspring, Partners
    from popstatgensim.population import BirthYearModel, age_gap_stats, assign_birth_years
    import check_pairs as CP
    t0 = time.time()
    kw = dict(partners=Partners.preset('uk_1970'), offspring=Offspring.preset('uk_1970'))
    if args.population == 'age_matched':
        model = BirthYearModel.realistic_couples()
        pop = psg.Population(genome=psg.GenomeMap.human_like(args.n_sites),
                             founders=psg.founders.Independent(n=args.n), seed=args.seed,
                             storage='mosaic', birth_years=model,
                             mating=Mating(assortment=Assortment(r=args.age_r, on='age'), **kw))
        pop.run(args.generations)
    else:
        pop = psg.Population(genome=psg.GenomeMap.human_like(args.n_sites),
                             founders=psg.founders.Independent(n=args.n), seed=args.seed,
                             storage='mosaic', mating=Mating(**kw))
        pop.run(args.generations)
        model = assign_birth_years(pop, BirthYearModel(method=args.birth_years),
                                   seed=args.seed + 1).model
    info = {'population': args.population, 'n_individuals': int(pop.individuals.n),
            'age_gap_stats': age_gap_stats(pop), 'birth_year_model': model.to_dict(),
            'gap_on_parent_deviation': CP.gap_regression(pop),
            'family_realized': CP.family_stats(pop), 'seconds_simulate': time.time() - t0}
    if args.population == 'age_matched':
        info['couple_age_difference_sd'] = couple_age_sd(pop)
    return pop, info


def couple_age_sd(pop):
    """SD of the birth-year difference of the parents of each union with children."""
    ind = pop.individuals
    year = np.asarray(ind.attrs['birth_year'], float)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    c = np.flatnonzero(mo >= 0)
    key = np.unique(mo[c] * np.int64(ind.n) + fa[c])
    m, f = key // ind.n, key % ind.n
    return float(np.std(year[f] - year[m]))


def king_input(pop, idx, seg_inp, work, cpus, seed):
    """{'king_seg': PedInput, 'king_kin': PedInput} from real KING on a PLINK export of the
    sampled people, with the ids, sex and birth years of the segments input (so rows of
    `individuals` are the same in every input), and timings."""
    from popstatgensim.export import Layout, Output, VariantScheme, export_cohort
    import pandas as pd
    from falconer.ped_impute.adapters import king as K
    king = os.path.expanduser(os.environ.get('KING', '~/my_software/king'))
    os.makedirs(work, exist_ok=True)
    bdir = os.path.join(work, 'geno')
    shutil.rmtree(bdir, ignore_errors=True)
    shutil.rmtree(bdir + '.truth', ignore_errors=True)
    lay = Layout(name='b6', variants=VariantScheme(bim_a1='minor'),
                 outputs=(Output(writer='plink1', path='geno'),))
    t0 = time.time()
    export_cohort(pop.cohort(idx=idx), bdir, lay, seed=seed)
    times = {'export': time.time() - t0}
    smp = pd.read_csv(os.path.join(bdir + '.truth', 'samples.tsv'), sep='\t', dtype={'IID': str})
    g_of = dict(zip(smp['IID'], smp['global_index']))
    pos = {int(g): q for q, g in enumerate(np.asarray(idx).tolist())}
    name = {iid: str(seg_inp.individuals['iid'][pos[int(g)]]) for iid, g in g_of.items()}
    bed = os.path.join(bdir, 'geno.bed')
    out = {}
    for key, mode, extra in (('king_seg', 'ibdseg', []),
                             ('king_kin', 'kinship', ['--degree', str(KING_DEGREE)])):
        prefix = os.path.join(work, mode)
        log = prefix + '.stdout'
        t0 = time.time()
        with open(log, 'w') as fh:
            subprocess.run([king, '-b', bed, '--%s' % mode, *extra, '--cpus', str(cpus),
                            '--prefix', prefix], check=True, stdout=fh, stderr=fh)
        times[key] = time.time() - t0
        kin = K.read(prefix, log=log, degree=KING_DEGREE if mode == 'kinship' else None)
        ps = {k: np.asarray(v) for k, v in kin.pair_summary.items()}
        a = np.array([name[x] for x in ps['id1']])
        b = np.array([name[x] for x in ps['id2']])
        flip = a > b
        ps['id1'], ps['id2'] = np.where(flip, b, a), np.where(flip, a, b)
        out[key] = S.PedInput(individuals=dict(seg_inp.individuals), pair_summary=ps,
                              profiles={key: kin.profiles[key]},
                              universe={'iid': seg_inp.individuals['iid']}).validate()
    shutil.rmtree(bdir, ignore_errors=True)
    shutil.rmtree(bdir + '.truth', ignore_errors=True)
    return out, times


def truth_of_pairs(pop, idx, r1, r2, d_max, d_distant=None, raw=False):
    """Scored true class of pairs of sample rows (r1's view); degrees d_max + 1 to
    `d_distant` are the distant class 'DS'.  With `raw`, also the true codes, degrees and
    kinships ({'code', 'degree', 'kinship'} arrays)."""
    from popstatgensim.cohort import relatedness as R
    if np.asarray(r1).size == 0:
        e = np.array([], dtype=object)
        return (e, {'code': e, 'degree': e, 'kinship': e}) if raw else e
    t = R.pair_types(pop.pedigree, idx[np.asarray(r1)], idx[np.asarray(r2)])
    tc = V.scored_truth(t, d_max, d_distant)
    if raw:
        return tc, {k: np.asarray(t[k]) for k in ('code', 'degree', 'kinship')}
    return tc


def block_truth(pop, idx, L2, d_max, d_distant=None):
    """{block: {(i, j): true class from i's view}} over the pairs of people (sample rows,
    i < j; one person per merged twin group) of every block with an uncertain pair."""
    out = {}
    for blk in L2.blocks:
        if not blk.uncertain.size:
            continue
        reps = np.sort(np.asarray(blk.reps))
        a, b = np.triu_indices(reps.size, 1)
        tc = truth_of_pairs(pop, idx, reps[a], reps[b], d_max, d_distant)
        out[blk.block] = dict(zip(zip(reps[a].tolist(), reps[b].tolist()), tc.tolist()))
    return out


def stage_prepare(args):
    import check_pairs as CP
    from popstatgensim.cohort import SamplingDesign, sample_cohort
    os.makedirs(args.out, exist_ok=True)
    pop, info = simulate(args)
    print('simulated', json.dumps(info, default=float), flush=True)
    meta = {'args': vars(args), 'population': info, 'designs': {}}
    for d in args.designs:
        t0 = time.time()
        sc = sample_cohort(pop, SamplingDesign.preset(d, fraction=args.fraction),
                           seed=args.seed + 2)
        idx = np.asarray(sc.cohort.idx)
        seg_inp, _ = CP.cohort_input(pop, idx, args.min_cm, seed=args.seed + 3)
        inputs = {'segments': seg_inp}
        if 'segments_noages' in args.inputs:
            ind = dict(seg_inp.individuals)
            ind['birth_year'] = np.full(idx.size, np.nan)
            inputs['segments_noages'] = S.PedInput(
                individuals=ind, pair_summary=seg_inp.pair_summary, profiles=seg_inp.profiles,
                universe=seg_inp.universe).validate()
        dm = {'n_sampled': int(idx.size), 'seconds_segments': time.time() - t0, 'inputs': {}}
        if any(i.startswith('king') for i in args.inputs):
            kin, times = king_input(pop, idx, seg_inp, os.path.join(args.work, d), args.cpus,
                                    seed=args.seed + 4)
            inputs.update(kin)
            dm['seconds_king'] = times
        for name in args.inputs:
            dm['inputs'][name] = layers_and_truth(pop, idx, inputs[name], d, name, args)
        meta['designs'][d] = dm
        with open(os.path.join(args.out, 'prepare_%s_%s.json' % (
                '_'.join(args.designs), '_'.join(args.inputs))), 'w') as f:
            json.dump(meta, f, indent=1, default=float)


def layers_and_truth(pop, idx, inp, design, name, args):
    """Layers 1 and 2 on one input and the truth of its listed pairs and blocks; writes the
    cache and returns its summary."""
    t1 = time.time()
    res = Pa.infer_pairs(inp, min_kinship=None, n_iter=args.n_iter,
                         d_distant=args.d_distant)
    t2 = time.time()
    L2 = Sk.build(res, inp.individuals)
    d_max = int(max(T.degree_array(res.codes)))
    dd = getattr(res, 'd_distant', None)
    tcl, raw = truth_of_pairs(pop, idx, res.data.row1, res.data.row2, d_max, dd, raw=True)
    bt = block_truth(pop, idx, L2, d_max, dd)
    out = {'n_listed': int(res.data.n), 'seconds_layer1': t2 - t1,
           'em_iterations': len(res.history) - 1, 'd_max': d_max, 'd_distant': dd,
           'layer2': L2.summary()}
    with open(os.path.join(args.out, 'cache_%s_%s.pkl' % (design, name)), 'wb') as f:
        pickle.dump({'inp': inp, 'res': res, 'L2': L2, 'truth_class': tcl, 'truth_raw': raw,
                     'block_truth': bt, 'design': design, 'input': name,
                     'seed': args.seed, 'population': args.population}, f)
    print(design, name, json.dumps(out, default=float)[:2000], flush=True)
    return out


def stage_refit(args):
    """Layers 1 and 2 again on an earlier prepare's inputs (see the module notes)."""
    import check_pairs as CP
    from popstatgensim.cohort import SamplingDesign, sample_cohort
    old = None
    for fn in sorted(os.listdir(args.src)):
        if fn.startswith('prepare_') and fn.endswith('.json'):
            with open(os.path.join(args.src, fn)) as f:
                old = json.load(f)['args']
            break
    if old is None:
        raise FileNotFoundError('no prepare_*.json in %s' % args.src)
    for k in ('n', 'generations', 'fraction', 'min_cm', 'seed', 'population', 'birth_years',
              'age_r', 'n_sites'):
        setattr(args, k, old[k])
    os.makedirs(args.out, exist_ok=True)
    pop, info = simulate(args)
    meta = {'args': vars(args), 'from': args.src, 'population': info, 'designs': {}}
    for d in args.designs:
        sc = sample_cohort(pop, SamplingDesign.preset(d, fraction=args.fraction),
                           seed=args.seed + 2)
        idx = np.asarray(sc.cohort.idx)
        label = np.random.default_rng(args.seed + 3).permutation(idx.size)
        ids = np.array(['s%07d' % label[q] for q in range(idx.size)])
        dm = {'n_sampled': int(idx.size), 'inputs': {}}
        for name in args.inputs:
            with open(os.path.join(args.src, 'cache_%s_%s.pkl' % (d, name)), 'rb') as f:
                inp = pickle.load(f)['inp']
            iid = np.asarray(inp.individuals['iid']).astype(str)
            if iid.size != ids.size or not (iid == ids).all():
                raise RuntimeError('the resampled cohort of %s differs from the cached one' % d)
            dm['inputs'][name] = layers_and_truth(pop, idx, inp, d, name, args)
        meta['designs'][d] = dm
        with open(os.path.join(args.out, 'refit_%s_%s.json' % (
                '_'.join(args.designs), '_'.join(args.inputs))), 'w') as f:
            json.dump(meta, f, indent=1, default=float)


# ---- search --------------------------------------------------------------------------------

_G = {}


def _run_block(b):
    br = Se.search_block(_G['L2'], _G['res'], b, rows=_G['rows'].get(b, []), **_G['kw'])
    for h in br.hypotheses:              # partitions are not needed past this point
        h.partition = None
    return br


def _block_config(br, M):
    """(P(true configuration), top hypothesis right, truth representable) for one block;
    M the block's true classes ({(i, j): class from i's view} over sample rows, i < j)."""
    reps = np.asarray(br.reps).tolist()
    n = len(reps)
    want = {}
    representable = True
    for a in range(n):
        for b in range(a + 1, n):
            i, j = reps[a], reps[b]
            c = M.get((i, j)) if i < j else M.get((j, i))
            if c is None:
                continue
            if i > j:
                c = T.reverse(c)
            if c == 'CX':
                representable = False
            # caches written before validate.scored_truth returned objects may hold a
            # degree class truncated to 'de' (a block whose other pairs were all 'UN' or
            # 'CX'); every degree class is 'distant' here
            t = T.get_type(c) if c not in ('', 'UN', 'CX', 'de') else None
            if t is not None and t.explicit and t.degree is not None and t.degree <= 3:
                want[(a, b)] = c
    p = 0.0
    top = None
    for h in br.hypotheses:
        got = {k: v for k, v in h.types.items()
               if T.get_type(v).explicit and T.get_type(v).degree <= 3}
        ok = got == want
        if top is None:
            top = ok
        if ok:
            p += h.p
    return (1.0 - br.residual) * p, bool(top), representable


def stage_search(args):
    path = os.path.join(args.out, 'cache_%s_%s.pkl' % (args.design, args.input))
    with open(path, 'rb') as f:
        c = pickle.load(f)
    res, L2, tcl = c['res'], c['L2'], c['truth_class']
    if not getattr(res.data, 'ages_known', True):
        # Nobody has a birth year.  search.py's joint age term would still draw every missing
        # year from the cohort histogram, a placeholder at one year (a fix is filed), and any
        # stand-in histogram adds a term that depends on how many people a hypothesis
        # connects.  The age term carries no information here, so it is dropped: each family
        # contributes log 1 and its mirror groups count by multiplicity, as search.py does when
        # no year is given.  This patch is the harness's, until search.py does it itself.
        Se._Model.age_component = lambda self, q, persons, group: (0.0, 0)
    rows = Se._block_rows(L2, res)
    blocks = [b.block for b in L2.blocks if b.uncertain.size or rows.get(b.block)]
    size = {b: int(L2.blocks[b].reps.size) for b in blocks}
    nunc = {b: int(L2.blocks[b].uncertain.size) for b in blocks}
    blocks.sort(key=lambda b: -size[b] * max(nunc[b], 1))     # long blocks first
    srows = np.array(sorted(r for b in blocks for r in rows.get(b, [])), dtype=np.int64)
    at = {int(r): q for q, r in enumerate(srows.tolist())}
    temps = [float(t) for t in args.temperatures]
    K = len(res.codes)
    post3 = np.full((len(temps), srows.size, K), np.nan)
    resid = np.full((len(temps), srows.size), np.nan)
    appr = np.zeros((len(temps), srows.size), bool)
    blk_of = np.full(srows.size, -1, dtype=np.int64)
    unc = np.zeros(srows.size, bool)
    for b in blocks:
        for r in rows.get(b, []):
            blk_of[at[r]] = b
        for r in np.asarray(L2.blocks[b].uncertain).tolist():
            if r in at:
                unc[at[r]] = True
    report = {'args': vars(args), 'n_blocks': len(blocks), 'n_rows': int(srows.size),
              'layer2': L2.summary(), 'temperatures': {}}
    blocks_out = {}
    for k, T_ in enumerate(temps):
        bl = blocks if k == 0 else [b for b in blocks if size[b] <= args.grid_max_people]
        _G.update(L2=L2, res=res, rows=rows,
                  kw={'temperature': T_, 'time_limit': args.time_limit,
                      'max_expand': args.max_expand, 'beam': args.beam})
        t0 = time.time()
        with mp.get_context('fork').Pool(args.procs) as pool:
            brs = pool.map(_run_block, bl, chunksize=1)
        wall = time.time() - t0
        cfg = []
        for br in brs:
            for r, p in br.pair_post.items():
                post3[k, at[r]] = p
                resid[k, at[r]] = br.residual
                appr[k, at[r]] = br.approximate
            M = c['block_truth'].get(br.block)
            if M is not None and br.stats['n_uncertain'] > 0:
                pc, top, ok = _block_config(br, M)
                cfg.append({'block': int(br.block), 'people': size[br.block],
                            'uncertain': nunc[br.block], 'p_true': pc, 'top_right': top,
                            'representable': ok, 'residual': br.residual,
                            'approximate': bool(br.approximate), 'kept': br.n_pedigrees,
                            'seconds': br.stats['seconds']})
        sec = np.array([br.stats['seconds'] for br in brs])
        report['temperatures'][str(T_)] = {
            'n_blocks': len(bl), 'wall_seconds': wall, 'cpu_seconds': float(sec.sum()),
            'approximate': int(sum(br.approximate for br in brs)),
            'residual_over_1e-2': int(sum(br.residual > 1e-2 for br in brs)),
            'seconds_max': float(sec.max()) if sec.size else 0.0}
        blocks_out[str(T_)] = cfg
        print(args.design, args.input, 'T=%g' % T_,
              json.dumps(report['temperatures'][str(T_)]), flush=True)
    np.savez_compressed(os.path.join(args.out, 'rows_%s_%s.npz' % (args.design, args.input)),
                        rows=srows, truth=np.asarray(tcl)[srows].astype(str),
                        post1=res.post[srows], post3=post3, residual=resid, approximate=appr,
                        block=blk_of, people=np.array([size.get(b, 0) for b in blk_of]),
                        uncertain=unc, temperatures=np.array(temps), codes=np.array(res.codes))
    report['blocks'] = blocks_out
    with open(os.path.join(args.out, 'blocks_%s_%s.json' % (args.design, args.input)),
              'w') as f:
        json.dump(report, f, indent=1, default=float)


# ---- report --------------------------------------------------------------------------------

def load_run(d, design, inp):
    p = os.path.join(d, 'rows_%s_%s.npz' % (design, inp))
    if not os.path.exists(p):
        return None
    z = dict(np.load(p, allow_pickle=False))
    with open(os.path.join(d, 'blocks_%s_%s.json' % (design, inp))) as f:
        z['blocks'] = json.load(f)
    return z


def _Y(z):
    codes = [str(c) for c in z['codes']]
    col = {c: k for k, c in enumerate(codes)}
    keep = np.array([t in col for t in z['truth']])
    Y = np.array([col.get(t, -1) for t in z['truth']])
    return codes, keep, Y


_FLOOR = {'p': 1e-6}           # log probabilities in the report are clipped here (--floor)


def mean_log(P, Y):
    return float(np.log(np.clip(P[np.arange(Y.size), Y], _FLOOR['p'], 1.0)).mean())


def temperature_table(z, max_people):
    """Mean log probability of the true type on rows in blocks of at most max_people people
    (searched at every temperature), per temperature and for layer 1."""
    codes, keep, Y = _Y(z)
    sel = keep & (z['people'] <= max_people) & ~np.isnan(z['post3'][:, :, 0]).any(axis=0)
    out = {'n': int(sel.sum()), 'layer1': mean_log(z['post1'][sel], Y[sel]), 'layer3': {}}
    for k, T_ in enumerate(z['temperatures']):
        P = z['post3'][k][sel]
        out['layer3'][float(T_)] = {'log_score': mean_log(P, Y[sel]),
                                    'brier': V.metrics(P, Y[sel], codes)['brier']}
    return out, sel


def floor_curve(z, k, sel, eps_grid):
    codes, keep, Y = _Y(z)
    P3, P1 = z['post3'][k][sel], z['post1'][sel]
    return {float(e): mean_log(V.mix(P3, P1, e), Y[sel]) for e in eps_grid}


def stage_report(args):
    from falconer.ped_impute import plots as PL
    _FLOOR['p'] = args.floor
    os.makedirs(args.out, exist_ok=True)
    figdir = os.path.join(args.out, 'figures')
    runs = {}
    for spec in args.runs:
        name, d = spec.split('=', 1) if '=' in spec else (os.path.basename(spec), spec)
        runs[name] = d
    eps_grid = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    rep = {'runs': runs, 'cells': {}}
    # cells: (population label, design, input); runs named '<pop>_s<seed>'
    cells = {}
    for name, d in runs.items():
        pop = name.rsplit('_s', 1)[0]
        for design in args.designs:
            for inp in args.inputs:
                z = load_run(d, design, inp)
                if z is not None:
                    cells.setdefault((pop, design, inp), {})[name] = z
    for (pop, design, inp), zs in sorted(cells.items()):
        key = '%s/%s/%s' % (pop, design, inp)
        cell = {'seeds': {}}
        # temperature and floor: fit on each seed, score on the others (held out)
        tt = {}
        for name, z in zs.items():
            tab, sel = temperature_table(z, args.grid_max_people)
            temps = [float(t) for t in z['temperatures']]
            k_best = int(np.argmax([tab['layer3'][t]['log_score'] for t in temps]))
            fl = floor_curve(z, k_best, sel, eps_grid)
            fl1 = floor_curve(z, 0, sel, eps_grid)
            tt[name] = {'table': tab, 'best_T': temps[k_best], 'floor_at_best_T': fl,
                        'floor_at_T1': fl1,
                        'best_eps_T1': max(fl1, key=fl1.get)}
        cell['temperature'] = tt
        names = sorted(zs)
        held = {}
        for name in names:
            others = [o for o in names if o != name]
            if not others:
                continue
            # T and eps chosen on the other seeds, scored here
            temps = [float(t) for t in zs[name]['temperatures']]
            score_T = {t: np.mean([tt[o]['table']['layer3'][t]['log_score'] for o in others])
                       for t in temps}
            T_star = max(score_T, key=score_T.get)
            score_e = {e: np.mean([tt[o]['floor_at_T1'][e] for o in others]) for e in eps_grid}
            e_star = max(score_e, key=score_e.get)
            held[name] = {'T_chosen': T_star, 'eps_chosen_T1': e_star,
                          'log_score_layer1': tt[name]['table']['layer1'],
                          'log_score_T1': tt[name]['table']['layer3'][1.0]['log_score']
                          if 1.0 in tt[name]['table']['layer3'] else None,
                          'log_score_T_chosen': tt[name]['table']['layer3'][T_star]['log_score'],
                          'log_score_eps_chosen_T1': tt[name]['floor_at_T1'][e_star]}
        cell['held_out'] = held
        # gain by type at T = 1 (every block), per seed and pooled
        P1s, P3s, P3f, P3w, Ys, codes = [], [], [], [], [], None
        for name, z in zs.items():
            codes, keep, Y = _Y(z)
            ok = keep & ~np.isnan(z['post3'][0, :, 0])
            P1s.append(z['post1'][ok])
            P3s.append(z['post3'][0][ok])
            e = held.get(name, {}).get('eps_chosen_T1', 0.0)
            P3f.append(V.mix(z['post3'][0][ok], z['post1'][ok], e))
            P3w.append(V.within_degree(z['post3'][0][ok], z['post1'][ok], codes))
            Ys.append(Y[ok])
            cmp_s = V.compare_layers({'layer1': z['post1'][ok], 'layer3': z['post3'][0][ok]},
                                     Y[ok], codes, floor=args.floor)
            unc = z['uncertain'][ok]
            cmp_u = V.compare_layers({'layer1': z['post1'][ok][unc],
                                      'layer3': z['post3'][0][ok][unc]}, Y[ok][unc], codes,
                                     floor=args.floor) \
                if unc.any() else None
            sib = sibship_split(z, ok, Y, codes)
            bl = z['blocks']['blocks'].get('1.0', [])
            cfg = [b for b in bl if b['representable']]
            cell['seeds'][name] = {
                'compare': cmp_s, 'compare_uncertain': cmp_u,
                'n_rows': int(ok.sum()), 'n_uncertain_rows': int(unc.sum()),
                'sibship_split': sib,
                'search': z['blocks']['temperatures'],
                'configuration': {
                    'n_blocks': len(bl), 'n_representable': len(cfg),
                    'mean_p_true': float(np.mean([b['p_true'] for b in cfg])) if cfg else None,
                    'top_right': float(np.mean([b['top_right'] for b in cfg])) if cfg else None,
                    'p_true_over_0.5': float(np.mean([b['p_true'] > 0.5 for b in cfg]))
                    if cfg else None,
                    'by_size': config_by_size(cfg)}}
        P1, P3, Pf, Pw, Y = (np.concatenate(x) for x in (P1s, P3s, P3f, P3w, Ys))
        cell['pooled'] = V.compare_layers({'layer1': P1, 'layer3': P3, 'layer3_floor': Pf,
                                           'layer3_within': Pw}, Y, codes, floor=args.floor)
        G1, gl = V.group_probs(P1, codes)
        G3, _ = V.group_probs(P3, codes)
        gy = np.array([gl.index(g) if g in gl else gl.index('UN')
                       for g in _groups_of_codes([codes[y] for y in Y])])
        rel = {'layer1': V.reliability_by_class(G1, gy, gl),
               'layer3': V.reliability_by_class(G3, gy, gl),
               'pooled_layer1': V.metrics(G1, gy, gl), 'pooled_layer3': V.metrics(G3, gy, gl)}
        cell['reliability'] = {L: {g: {'ece': v['ece'], 'expected': v['expected'],
                                       'observed': v['observed']} for g, v in rel[L].items()}
                               for L in ('layer1', 'layer3')}
        rep['cells'][key] = cell
        tag = '%s_%s_%s' % (pop, design, inp)
        PL.save_layers(figdir, tag, rel=rel, cmp=cell['pooled'],
                       curves={n: tt[n]['table'] for n in tt}, title=tag.replace('_', ' '))
    with open(os.path.join(args.out, 'report.json'), 'w') as f:
        json.dump(rep, f, indent=1, default=float)
    with open(os.path.join(args.out, 'report.md'), 'w') as f:
        f.write(md_report(rep))
    PL.save_layers(figdir, 'summary', gain=summary_gain(rep))
    print('wrote', os.path.join(args.out, 'report.md'))


def sibship_split(z, ok, Y, codes):
    """Change in mean log P(true type), layer 3 minus layer 1, for close (degree 1 to 3) and
    distant true types, in blocks that hold a true full-sibling pair and in the others: the
    product of pairwise likelihoods counts the sharing of a relative with each member of a
    sibship as independent evidence (design section 2.5, item 2)."""
    tr = z['truth'][ok]
    blk = z['block'][ok]
    has = np.isin(blk, np.unique(blk[tr == 'u1v1a2']))
    ar = np.arange(Y[ok].size)
    l1 = np.log(np.clip(z['post1'][ok][ar, Y[ok]], _FLOOR['p'], 1.0))
    l3 = np.log(np.clip(z['post3'][0][ok][ar, Y[ok]], _FLOOR['p'], 1.0))
    dist = np.isin(tr, ['deg4', 'deg5', 'deg6', 'DS', 'UN'])
    out = {}
    for name, h in (('with_sibship', has), ('without_sibship', ~has)):
        for g, m in (('close', ~dist), ('distant', dist)):
            sel = h & m
            out['%s_%s' % (name, g)] = {'n': int(sel.sum()),
                                        'dlog': float((l3[sel] - l1[sel]).mean())
                                        if sel.any() else None}
    return out


def _groups_of_codes(codes):
    g_of = {c: g for g, cs in V.TYPE_GROUPS.items() for c in cs}
    return [g_of.get(c, 'UN') for c in codes]


def config_by_size(cfg):
    bins = [(2, 2), (3, 4), (5, 8), (9, 16), (17, 10 ** 9)]
    out = []
    for lo, hi in bins:
        s = [b for b in cfg if lo <= b['people'] <= hi]
        if s:
            out.append({'people': '%d-%s' % (lo, hi if hi < 10 ** 9 else 'max'),
                        'blocks': len(s), 'mean_p_true': float(np.mean([b['p_true'] for b in s])),
                        'top_right': float(np.mean([b['top_right'] for b in s])),
                        'approximate': int(sum(b['approximate'] for b in s))})
    return out


def summary_gain(rep):
    """{cell: {group: (n, log_type L1, log_type L3)}} from the pooled comparisons."""
    out = {}
    for key, cell in rep['cells'].items():
        bt = cell['pooled']['by_type']
        out[key] = {g: (v['n'], v['layer1']['log_type'], v['layer3']['log_type'])
                    for g, v in bt.items() if g != 'all'}
    return out


def headline(rep):
    """One row per cell (population, design, input), seeds pooled: the clipped log score,
    Brier score, top-1 accuracy and ECE of layer 1, layer 3 (T = 1) and layer 3 floored (the
    held-out floor), and the change in mean log P(true type) for the second- and third-degree
    types and the distant classes."""
    rows = []
    for key, cell in rep['cells'].items():
        o = cell['pooled']['overall']
        bt = cell['pooled']['by_type']

        def d(g, L='layer3'):
            return bt[g][L]['log_type'] - bt[g]['layer1']['log_type'] if g in bt else None
        cfg = [s['configuration']['mean_p_true'] for s in cell['seeds'].values()
               if s['configuration']['mean_p_true'] is not None]
        ts = [t['best_T'] for t in cell['temperature'].values()]
        es = [h['eps_chosen_T1'] for h in cell['held_out'].values()]
        rows.append({'cell': key, 'n': cell['pooled']['n'],
                     'log': [o[L]['log_score_clip'] for L in ('layer1', 'layer3', 'layer3_floor',
                                                              'layer3_within')],
                     'brier': [o[L]['brier'] for L in ('layer1', 'layer3', 'layer3_floor',
                                                      'layer3_within')],
                     'top1': [o[L]['top1'] for L in ('layer1', 'layer3')],
                     'ece': [o[L]['ece_top1'] for L in ('layer1', 'layer3', 'layer3_floor',
                                                        'layer3_within')],
                     'dlog': {g: d(g) for g in ('HS', 'GP', 'AV', 'DFC', '1C', 'HAV', 'GAV',
                                                'GGP', 'deg4', 'deg5', 'deg6', 'DS', 'UN')},
                     'p_config': float(np.mean(cfg)) if cfg else None,
                     'best_T': ts, 'eps': es})
    return rows


def md_report(rep):
    L = ['# pedImpute B6: layer 1 against the pedigree layer', '',
         'Headline (seeds pooled; log score clipped at %g; floored = layer 3 mixed with layer 1 '
         'at the held-out floor; within = the degree from layer 1, its split into types from '
         'layer 3):' % _FLOOR['p'], '',
         '| cell | pairs | log L1 | L3 | floored | within | Brier L1 | L3 | floored | within | '
         'top-1 L1 | L3 | ECE L1 | L3 | floored | within | P(true config) | best T per seed | '
         'floor chosen |',
         '|' + '---|' * 19]
    for h in headline(rep):
        L.append('| %s | %d | %s | %s | %s | %s | %s | %s | %s |' % (
            h['cell'], h['n'], ' | '.join('%.4f' % x for x in h['log']),
            ' | '.join('%.4f' % x for x in h['brier']), ' | '.join('%.4f' % x for x in h['top1']),
            ' | '.join('%.4f' % x for x in h['ece']),
            '%.3f' % h['p_config'] if h['p_config'] is not None else '-',
            ', '.join('%g' % t for t in h['best_T']), ', '.join('%g' % e for e in h['eps'])))
    L += ['', 'Change in mean log P(true type), layer 3 minus layer 1 (seeds pooled, T = 1):', '',
          '| cell | ' + ' | '.join(next(iter(headline(rep)))['dlog']) + ' |',
          '|---|' + '---|' * 12] if rep['cells'] else []
    for h in headline(rep):
        L.append('| %s | %s |' % (h['cell'], ' | '.join(
            '%+.3f' % v if v is not None else '-' for v in h['dlog'].values())))
    L.append('')
    for key, cell in rep['cells'].items():
        L += ['## %s' % key, '']
        L += ['| seed | rows | uncertain | log L1 | log L3 | Brier L1 | L3 | top-1 L1 | L3 | '
              'ECE L1 | L3 | P(true config) | top config right | blocks approx |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for name, s in sorted(cell['seeds'].items()):
            o = s['compare']['overall']
            c = s['configuration']
            ap = s['search'].get('1.0', {}).get('approximate', 0)
            L.append('| %s | %d | %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | '
                     '%s | %s | %d |' % (
                         name, s['n_rows'], s['n_uncertain_rows'],
                         o['layer1']['log_score_clip'], o['layer3']['log_score_clip'], o['layer1']['brier'], o['layer3']['brier'],
                         o['layer1']['top1'], o['layer3']['top1'], o['layer1']['ece_top1'],
                         o['layer3']['ece_top1'],
                         '%.3f' % c['mean_p_true'] if c['mean_p_true'] is not None else '-',
                         '%.3f' % c['top_right'] if c['top_right'] is not None else '-', ap))
        L += ['', 'Change in mean log P(true type), layer 3 minus layer 1, in blocks with a true '
              'full-sibling pair and without (n in brackets):', '']
        for name, s in sorted(cell['seeds'].items()):
            sp = s['sibship_split']
            L.append('- %s: ' % name + '; '.join(
                '%s %s [%d]' % (k.replace('_', ' '), '%+.3f' % v['dlog'] if v['dlog'] is not None
                                else '-', v['n']) for k, v in sp.items()))
        L += ['', 'By true type (seeds pooled, T = 1): n; mean log P(true type) L1 -> L3; mean '
              'log P(type | degree) L1 -> L3; top-1 within the degree L1 -> L3; pairs with '
              'P(true type) < 1e-12 L1 / L3.', '',
              '| type | n | log P(type) L1 | L3 | L3 floored | L3 within | log P(type given degree) '
              'L1 | L3 | top-1 within L1 | L3 | zero L1 | L3 |', '|' + '---|' * 12]
        for g, v in cell['pooled']['by_type'].items():
            a, b, f, w = v['layer1'], v['layer3'], v['layer3_floor'], v['layer3_within']
            L.append('| %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %d | %d |'
                     % (g, v['n'], a['log_type'], b['log_type'], f['log_type'], w['log_type'],
                        a['log_within'],
                b['log_within'], a['top1_within'], b['top1_within'], a['n_zero'], b['n_zero']))
        po = cell['pooled'].get('po_direction')
        if po:
            L += ['', 'Parent-offspring direction (n = %d): mean P(true direction) L1 %.3f, '
                  'L3 %.3f; right direction L1 %.3f, L3 %.3f.' % (
                      po['n'], po['layer1']['mean_p_direction'],
                      po['layer3']['mean_p_direction'], po['layer1']['right_direction'],
                      po['layer3']['right_direction'])]
        L += ['', 'Temperature and floor (blocks searched at every temperature):', '',
              '| seed | rows | log L1 | ' + ' | '.join(
                  'T=%g' % t for t in next(iter(cell['temperature'].values()))['table'][
                      'layer3']) + ' | best T | best eps (T=1) |',
              '|' + '---|' * (5 + len(next(iter(cell['temperature'].values()))['table'][
                  'layer3']))]
        for name, t in sorted(cell['temperature'].items()):
            tab = t['table']
            L.append('| %s | %d | %.4f | %s | %g | %g |' % (
                name, tab['n'], tab['layer1'],
                ' | '.join('%.4f' % v['log_score'] for v in tab['layer3'].values()),
                t['best_T'], t['best_eps_T1']))
        if cell['held_out']:
            L += ['', 'Held out (chosen on the other seeds, scored on this one):', '',
                  '| seed | T chosen | log T=1 | log T chosen | eps chosen | log floored |',
                  '|---|---|---|---|---|---|']
            for name, h in sorted(cell['held_out'].items()):
                L.append('| %s | %g | %.4f | %.4f | %g | %.4f |' % (
                    name, h['T_chosen'], h['log_score_T1'], h['log_score_T_chosen'],
                    h['eps_chosen_T1'], h['log_score_eps_chosen_T1']))
        L.append('')
    return '\n'.join(L)


# ---- main ----------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', required=True)
    p.add_argument('--work', default=None, help='scratch for the PLINK export and KING')
    p.add_argument('--n', type=int, default=100000)
    p.add_argument('--generations', type=int, default=6)
    p.add_argument('--fraction', type=float, default=0.05)
    p.add_argument('--min-cm', type=float, default=3.0)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--designs', nargs='+', default=list(DESIGNS))
    p.add_argument('--inputs', nargs='+', default=list(INPUTS[:3]), choices=INPUTS)
    p.add_argument('--population', choices=['random', 'age_matched'], default='random')
    p.add_argument('--birth-years', choices=['joint', 'forward'], default='joint')
    p.add_argument('--age-r', type=float, default=0.85)
    p.add_argument('--n-sites', type=int, default=None,
                   help='sites of the genome (default 200000 with a KING input, else 2000; '
                        'the pedigree and the IBD segments do not depend on it)')
    p.add_argument('--n-iter', type=int, default=60)
    p.add_argument('--cpus', type=int, default=4)
    p.add_argument('--d-distant', type=int, default=Pa.D_DISTANT_DEFAULT,
                   help="D: degrees d_max + 1 to D are the distant class 'DS' (0: none)")
    f = sub.add_parser('refit')
    f.add_argument('--from', dest='src', required=True, help='the directory of prepare')
    f.add_argument('--out', required=True)
    f.add_argument('--designs', nargs='+', default=list(DESIGNS))
    f.add_argument('--inputs', nargs='+', default=list(INPUTS), choices=INPUTS)
    f.add_argument('--n-iter', type=int, default=60)
    f.add_argument('--d-distant', type=int, default=Pa.D_DISTANT_DEFAULT)
    s = sub.add_parser('search')
    s.add_argument('--out', required=True, help='the directory of prepare')
    s.add_argument('--design', required=True)
    s.add_argument('--input', required=True)
    s.add_argument('--temperatures', nargs='+', type=float, default=[1.0, 1.25, 1.5, 2.0, 3.0])
    s.add_argument('--grid-max-people', type=int, default=16)
    s.add_argument('--procs', type=int, default=4)
    s.add_argument('--time-limit', type=float, default=20.0)
    s.add_argument('--max-expand', type=int, default=Se.DEFAULT_MAX_EXPAND)
    s.add_argument('--beam', type=int, default=Se.DEFAULT_BEAM)
    r = sub.add_parser('report')
    r.add_argument('--runs', nargs='+', required=True,
                   help="NAME=DIR, NAME '<population>_s<seed>'")
    r.add_argument('--out', required=True)
    r.add_argument('--designs', nargs='+', default=list(DESIGNS))
    r.add_argument('--inputs', nargs='+', default=list(INPUTS))
    r.add_argument('--grid-max-people', type=int, default=16)
    r.add_argument('--floor', type=float, default=1e-6,
                   help='log probabilities are clipped here (pairs the model rules out are '
                        'counted apart)')
    args = ap.parse_args(argv)
    if getattr(args, 'd_distant', None) == 0:
        args.d_distant = None
    if args.stage == 'prepare':
        if args.n_sites is None:
            args.n_sites = 200000 if any(i.startswith('king') for i in args.inputs) else 2000
        if args.work is None:
            args.work = os.path.join(args.out, 'work')
        stage_prepare(args)
    elif args.stage == 'refit':
        stage_refit(args)
    elif args.stage == 'search':
        stage_search(args)
    else:
        stage_report(args)


if __name__ == '__main__':
    main()
