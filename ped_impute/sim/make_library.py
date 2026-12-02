#!/usr/bin/env python3
"""
Generate pedImpute's likelihood library (falconer/ped_impute/library_data/*.json) by
simulation in popstatgensim (design section 2.3, task A4).

One designed pedigree holds every type of the library: a four-generation tree below a founder
couple (three full siblings and two half-siblings through the father, each full sibling with a
married-in spouse and two children per generation), and a family of double first cousins (two
brothers-and-sisters married to each other's siblings).  It is repeated as disjoint copies with
popstatgensim (`Population.from_pedigree`, mosaic store, `GenomeMap.human_like`: 22 autosomes,
35.6 Morgans sex-averaged, Haldane).  Pair types are read from the design (most recent common
ancestors of each pair of roles, checked against popstatgensim's pedigree kinship), since the
married-in spouses make the generations non-discrete.

Two populations are simulated: one to fit (--copies-train) and one held out (--copies-test).
For each:
  * exact IBD segments among everyone (`cohort.relatedness`), at each --min-cm, summarized per
    pair (ibd1, ibd2, n_seg_merged with gaps under 1 cM merged); also the realized kinship and
    IBD0 at 0 cM;
  * on the first --king-copies-* copies, in batches of --batch copies: a PLINK export
    (bim A1 = minor allele, which KING --ibdseg requires) and real KING (--kinship and --ibdseg,
    --cpus 1).  KING's own segment caller extends segments by 1 to 2 Mb and drops short ones,
    so the king_seg library must be fitted on KING's output, not on exact segments.

The library is fitted on the first population (`falconer.ped_impute.library.fit_profile`), and
each file records two checks on the second: each type's mean against theory, and the
probability integral transforms (PIT) of the held-out pairs (Kolmogorov-Smirnov distance from
uniform, and decile counts).  Pairs within a copy share meioses, so the KS p-values are
anti-conservative; the distance D is the criterion.

usage: PYTHONPATH=<popstatgensim>/src python ped_impute/sim/make_library.py \
           --work /scratch/dir [--out falconer/ped_impute/library_data]
"""
import argparse
import datetime
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from falconer.ped_impute import library as L          # noqa: E402
from falconer.ped_impute import types as T            # noqa: E402

# library codes -> member codes (canonical, u >= v); degree classes are equal mixtures of
# collateral types of that degree
EXPLICIT = ['u1v0a1', 'u1v1a2', 'u1v1a1', 'u2v0a1', 'u2v1a2', 'u2v2a4', 'u2v2a2', 'u2v1a1',
            'u3v1a2', 'u3v0a1']
CLASSES = {'deg4': ['u3v2a2', 'u2v2a1', 'u4v1a2', 'u3v1a1'],
           'deg5': ['u3v3a2', 'u4v2a2', 'u3v2a1', 'u4v1a1'],
           'deg6': ['u4v3a2', 'u3v3a1', 'u4v2a1']}
MEMBERS = dict({c: [c] for c in EXPLICIT}, **CLASSES)
TARGET = sorted({m for v in MEMBERS.values() for m in v})

SD_FLOOR = {'ibd1': 0.005, 'ibd2': 0.005, 'n_seg_merged': 1.0,
            'kinship': 0.001, 'ibs0': 0.0005}
LIMITATIONS = [
    'IBD counted since the founders of disjoint simulated pedigrees: no background IBD, '
    'so no UN density for segment profiles (A5 learns the background in the sample)',
    'one sex-averaged map, Haldane (no crossover interference); real data widen segment '
    'counts through the ratio_fm nuisance parameter (design section 4.3)',
    'KING training data: independent sites (no LD), no genotyping error or missing calls, '
    'allele frequencies Uniform(0.05, 0.95)',
    'segments profiles are fitted on exact segments, not on a real caller',
    'degree classes are equal mixtures of collateral member types',
    'twins (TW) are theory only',
]


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


# ---- the design ----------------------------------------------------------------------------

def design():
    """The individuals of one copy of the designed pedigree (psgs.pedigree/1 entries)."""
    ind = []
    sex_of = {}

    def add(i, g, m=None, f=None, sex=None):
        d = {'id': i, 'generation': g}
        if m:
            d['mother'], d['father'] = m, f
        if sex:
            d['sex'] = sex
            sex_of[i] = sex
        ind.append(d)
        return i

    add('Af', 0, sex='F'); add('Am', 0, sex='M'); add('Xf', 0, sex='F')   # noqa: E702
    tops = [add('c1', 1, 'Af', 'Am', 'M'), add('c2', 1, 'Af', 'Am', 'F'),
            add('c3', 1, 'Af', 'Am', 'M'), add('h1', 1, 'Xf', 'Am', 'F')]
    add('h2', 1, 'Xf', 'Am', 'M')
    n = [0]

    def grow(p, g, depth):
        if depth == 0:
            return
        n[0] += 1
        s = add('s%d' % n[0], g - 1, sex='M' if sex_of[p] == 'F' else 'F')
        m, f = (p, s) if sex_of[p] == 'F' else (s, p)
        for k in range(2):
            grow(add('%s.%d' % (p, k), g, m, f, sex='F' if k == 0 else 'M'), g + 1, depth - 1)

    for t in tops:
        grow(t, 2, 3)
    add('Bf', 0, sex='F'); add('Bm', 0, sex='M'); add('Ef', 0, sex='F'); add('Em', 0, sex='M')  # noqa: E702
    add('d1', 1, 'Bf', 'Bm', 'M'); add('d2', 1, 'Bf', 'Bm', 'F')         # noqa: E702
    add('e1', 1, 'Ef', 'Em', 'F'); add('e2', 1, 'Ef', 'Em', 'M')         # noqa: E702
    for k in range(2):
        add('x%d' % k, 2, 'e1', 'd1'); add('y%d' % k, 2, 'd2', 'e2')     # noqa: E702
    return ind


def _ancestors(par, x):
    out, stack = {}, [(x, 0)]
    while stack:
        y, d = stack.pop()
        out.setdefault(y, set()).add(d)
        for p in par.get(y, ()):
            stack.append((p, d + 1))
    return out


def type_of(par, a, b):
    """Type code of the pair (a, b) from a's view by its most recent common ancestors
    (u2v2a4 for double first cousins, CX for any other complex relationship)."""
    A, B = _ancestors(par, a), _ancestors(par, b)
    common = set(A) & set(B)
    if not common:
        return 'UN'
    anc = {c: set(_ancestors(par, c)) - {c} for c in common}
    mrca = [c for c in common if not any(c in anc[o] for o in common if o != c)]
    if any(len(A[c]) > 1 or len(B[c]) > 1 for c in mrca):
        return 'CX'
    us, vs = {min(A[c]) for c in mrca}, {min(B[c]) for c in mrca}
    if len(us) != 1 or len(vs) != 1:
        return 'CX'
    u, v = us.pop(), vs.pop()
    if len(mrca) == 1:
        return T.type_code(u, v, 1)
    if len(mrca) == 2 and u >= 1 and v >= 1 and any(set(p) == set(mrca) for p in par.values()):
        return T.type_code(u, v, 2)
    if len(mrca) == 4 and u == 2 and v == 2:
        return T.type_code(2, 2, 4)
    return 'CX'


def role_types(ind):
    """(roles x roles) array of canonical codes of the design."""
    par = {d['id']: (d['mother'], d['father']) for d in ind if 'mother' in d}
    ids = [d['id'] for d in ind]
    nr = len(ids)
    tab = np.empty((nr, nr), dtype=object)
    for a in range(nr):
        for b in range(nr):
            c = 'TW' if a == b else type_of(par, ids[a], ids[b])
            tab[a, b] = L.canonical(c) if c.startswith('u') else c
    return tab


# ---- one population ------------------------------------------------------------------------

def simulate(psg, ind, copies, n_sites, seed):
    from popstatgensim.simulation.designed import read_pedigree
    spec = {'schema': 'psgs.pedigree/1', 'individuals': ind, 'copies': int(copies)}
    dp = read_pedigree(spec)
    pop = psg.Population.from_pedigree(spec, genome=psg.GenomeMap.human_like(n_sites),
                                       founders=psg.founders.Independent(n=dp.n_founders),
                                       seed=seed, storage='mosaic')
    return pop, dp


def target_pairs(dp, tab):
    """Within-copy pairs (global indices, i < j) of the target types, with codes."""
    out_i, out_j, out_c = [], [], []
    roles = np.arange(tab.shape[0])
    ra, rb = np.meshgrid(roles, roles, indexing='ij')
    keep = np.isin(tab, TARGET) & (ra < rb)
    pa, pb = ra[keep], rb[keep]
    codes = tab[keep].astype(str)
    for f in range(dp.copies):
        g = np.flatnonzero(dp.family == f)
        pos = np.empty(tab.shape[0], dtype=np.int64)
        pos[dp.role[g]] = g
        out_i.append(pos[pa]); out_j.append(pos[pb]); out_c.append(codes)   # noqa: E702
    i, j, c = np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_c)
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    return lo, hi, c


def check_types(pop, i, j, codes):
    """The design's types must give popstatgensim's pedigree kinship."""
    kin = pop.pedigree.kinship(i, j)
    want = np.array([a * 0.5 ** (u + v + 1) for u, v, a in map(T.parse_code, codes)])
    bad = np.abs(kin - want) > 1e-12
    if bad.any():
        raise RuntimeError('%d pairs: design type disagrees with pedigree kinship' % bad.sum())


def exact_summaries(pop, R, i, j, thresholds):
    """{t: dict of (n,) arrays ibd1, ibd2, n_seg_merged} for the pairs, zeros where none."""
    n_all = pop.individuals.n
    key = i * n_all + j
    seg0 = R.ibd_segments_among(pop, np.arange(n_all), 0.0)
    out = {}
    for t in thresholds:
        ok = seg0.length_cm >= t
        seg = R.HaplotypeSegments(*(getattr(seg0, f)[ok] for f in (
            'i', 'j', 'hap_i', 'hap_j', 'chrom', 'start_tick', 'end_tick', 'start_cm', 'end_cm')))
        s = R.pair_ibd_summary(pop, seg, R.ibd_states(pop, seg), merge_gap_cm=1.0)
        sk = np.minimum(s.i, s.j) * n_all + np.maximum(s.i, s.j)
        order = np.argsort(sk)
        sk = sk[order]
        pos = np.searchsorted(sk, key)
        pos = np.minimum(pos, max(sk.size - 1, 0))
        hit = (sk.size > 0) & (sk[pos] == key) if sk.size else np.zeros(key.size, bool)
        d = {}
        for f in ('ibd1', 'ibd2', 'n_seg_merged'):
            v = np.zeros(key.size)
            v[hit] = getattr(s, f)[order][pos[hit]]
            d[f] = v
        out[t] = d
    return out


def run_king(psg, pop, dp, copies, batch, n_sites, work, king, seed, rng, n_unrelated):
    """Real KING on the first `copies` copies in batches: per target pair kinship, ibs0,
    ibd1, ibd2 and whether --ibdseg listed it; and a sample of unrelated (cross-copy) pairs."""
    from popstatgensim.export import Layout, Output, VariantScheme, export_cohort
    lay = Layout(name='lib', variants=VariantScheme(bim_a1='minor'),
                 outputs=(Output(writer='plink1', path='geno'),))
    rows, un = [], []
    for b0 in range(0, copies, batch):
        fams = np.arange(b0, min(copies, b0 + batch))
        idx = np.flatnonzero(np.isin(dp.family, fams))
        bdir = os.path.join(work, 'king_%d' % b0)
        shutil.rmtree(bdir, ignore_errors=True)
        shutil.rmtree(bdir + '.truth', ignore_errors=True)
        export_cohort(pop.cohort(idx=idx), bdir, lay, seed=seed + b0)
        bed = os.path.join(bdir, 'geno.bed')
        for mode in ('kinship', 'ibdseg'):
            with open(os.path.join(work, 'king_%d_%s.log' % (b0, mode)), 'w') as fh:
                subprocess.run([king, '-b', bed, '--%s' % mode, '--cpus', '1', '--prefix',
                                os.path.join(bdir, mode)], check=True, stdout=fh, stderr=fh)
        smp = pd.read_csv(os.path.join(bdir + '.truth', 'samples.tsv'), sep='\t',
                          dtype={'IID': str})
        gi = dict(zip(smp['IID'], smp['global_index']))
        kin = pd.read_csv(os.path.join(bdir, 'kinship.kin0'), sep='\t', dtype={'ID1': str, 'ID2': str})
        seg = pd.read_csv(os.path.join(bdir, 'ibdseg.seg'), sep='\t', dtype={'ID1': str, 'ID2': str})
        for d in (kin, seg):
            a, c = d['ID1'].map(gi).to_numpy(), d['ID2'].map(gi).to_numpy()
            d['i'], d['j'] = np.minimum(a, c), np.maximum(a, c)
        kin = kin.merge(seg[['i', 'j', 'IBD1Seg', 'IBD2Seg']], on=['i', 'j'], how='left')
        same = dp.family[kin['i'].to_numpy()] == dp.family[kin['j'].to_numpy()]
        rows.append(kin.loc[same, ['i', 'j', 'Kinship', 'IBS0', 'IBD1Seg', 'IBD2Seg']])
        cross = np.flatnonzero(~same)
        take = rng.choice(cross, size=min(cross.size, n_unrelated // max(1, -(-copies // batch))),
                          replace=False)
        un.append(kin.iloc[take][['Kinship', 'IBS0']])
        shutil.rmtree(bdir, ignore_errors=True)
        shutil.rmtree(bdir + '.truth', ignore_errors=True)
        log('  KING batch of copies %d-%d: %d samples' % (fams[0], fams[-1], idx.size))
    return pd.concat(rows, ignore_index=True), pd.concat(un, ignore_index=True)


def collect(psg, R, ind, tab, copies, king_copies, args, seed, rng):
    pop, dp = simulate(psg, ind, copies, args.n_sites, seed)
    log('simulated %d copies (%d individuals), seed %d' % (copies, pop.individuals.n, seed))
    i, j, codes = target_pairs(dp, tab)
    check_types(pop, i, j, codes)
    thresholds = sorted(set([0.0] + list(args.min_cm)))
    ex = exact_summaries(pop, R, i, j, thresholds)
    log('exact IBD summaries for %d target pairs at thresholds %s' % (i.size, thresholds))
    out = {'codes': codes, 'exact': ex, 'genome_cm': float(np.asarray(pop.genome.map.chrom_cm).sum()),
           'n_chrom': int(np.asarray(pop.genome.map.chrom_cm).size)}
    if king_copies:
        kr, un = run_king(psg, pop, dp, king_copies, args.batch, args.n_sites, args.work,
                          args.king, seed * 1000, rng, args.n_unrelated)
        n_all = pop.individuals.n
        key = i * n_all + j
        kk = kr['i'].to_numpy() * n_all + kr['j'].to_numpy()
        m = pd.Series(np.arange(kk.size), index=kk)
        sel = np.isin(key, kk)
        at = m.loc[key[sel]].to_numpy()
        k = {'codes': codes[sel],
             'kinship': kr['Kinship'].to_numpy()[at], 'ibs0': kr['IBS0'].to_numpy()[at],
             'ibd1': np.nan_to_num(kr['IBD1Seg'].to_numpy()[at]),
             'ibd2': np.nan_to_num(kr['IBD2Seg'].to_numpy()[at]),
             'listed': ~np.isnan(kr['IBD1Seg'].to_numpy()[at]),
             'real_kinship': ex[0.0]['ibd1'][sel] / 4 + ex[0.0]['ibd2'][sel] / 2,
             'real_ibd0': 1 - ex[0.0]['ibd1'][sel] - ex[0.0]['ibd2'][sel]}
        out['king'] = k
        out['unrelated'] = {'kinship': un['Kinship'].to_numpy(), 'ibs0': un['IBS0'].to_numpy()}
        log('KING: %d target pairs, %d unrelated pairs' % (sel.sum(), len(un)))
    return out


# ---- checks --------------------------------------------------------------------------------

def theory_check(lib, data, codes, listed, nuisance=None):
    """Per type and statistic: theory, library mean, held-out mean with its standard error,
    and the difference in units of the type's SD (at least the SD floor, which governs
    statistics with less simulated spread).  `nuisance`: sample-level values of the held-out
    sample (theory is recomputed with them)."""
    nu = dict(lib.nuisance, **(nuisance or {}))
    out = {}
    for c in lib.codes:
        e = lib.entry(c)
        if e.get('sim') is None:
            continue
        mem = e.get('members') or [c]
        sel = np.isin(codes, mem) & listed
        if not sel.any():
            continue
        w = np.zeros(codes.size)
        for m in mem:
            k = sel & (codes == m)
            if k.any():
                w[k] = 1.0 / k.sum()
        w = w[sel] / w[sel].sum()
        lm = lib.mean(c, nuisance)
        row = {}
        for s in lib.stats:
            x = np.asarray(data[s], dtype=float)[sel]
            mu = float(np.sum(w * x))
            sd = float(np.sqrt(np.sum(w * (x - mu) ** 2)))
            neff = 1.0 / np.sum(w ** 2)
            th = e['theory'].get(s)
            if nuisance and th is not None and s in ('kinship', 'ibs0'):
                th = L.theory_mean(c, s, kinship_bias=nu['kinship_bias'], ibs0_scale=nu['ibs0_scale'])
            # a statistic whose spread is below the SD floor is governed by the floor: its
            # deviation from theory is reported in absolute terms only
            floor_gov = s in e.get('degenerate', ()) or sd < lib.sd_floor.get(s, 0.0)
            row[s] = {'theory': th, 'library': lm.get(s), 'heldout_mean': mu, 'heldout_sd': sd,
                      'se': sd / np.sqrt(neff), 'n': int(sel.sum()),
                      'diff_over_sd': None if th is None or floor_gov else (mu - th) / sd,
                      'diff': None if th is None else mu - th, 'floor_governed': floor_gov,
                      'library_minus_theory': None if th is None or lm.get(s) is None
                      else lm[s] - th}
        out[c] = row
    return out


def pit_check(lib, data, codes, listed, rng, nuisance=None):
    """KS distance of each type's PITs from uniform, its p-value and decile counts."""
    p = L.pit(lib, {s: np.asarray(v)[listed] for s, v in data.items()}, codes[listed], rng=rng,
              nuisance=nuisance)
    out = {}
    for c, d in p.items():
        out[c] = {}
        for s, u in d.items():
            u = u[np.isfinite(u)]
            ks = stats.kstest(u, 'uniform')
            out[c][s] = {'n': int(u.size), 'ks_d': float(ks.statistic), 'ks_p': float(ks.pvalue),
                         'deciles': np.histogram(u, bins=10, range=(0, 1))[0].tolist()}
    return out


def summarize(lib_dict, name):
    ch = lib_dict['checks']
    d = [v['ks_d'] for t in ch['pit'].values() for v in t.values()]
    worst = max(((v['ks_d'], t, s) for t, r in ch['pit'].items() for s, v in r.items()),
                default=(None, None, None))
    th = [abs(v['diff_over_sd']) for r in ch['theory'].values() for s, v in r.items()
          if v['diff_over_sd'] is not None and s in ('ibd1', 'ibd2', 'kinship', 'ibs0')]
    log('%s: PIT KS D median %.3f, max %.3f (%s %s); |held-out mean - theory|/SD max %.3f'
        % (name, np.median(d), worst[0], worst[1], worst[2], max(th) if th else float('nan')))


# ---- main ----------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--work', required=True, help='scratch directory')
    ap.add_argument('--out', default=os.path.join(ROOT, 'falconer', 'ped_impute', 'library_data'))
    ap.add_argument('--copies-train', type=int, default=400)
    ap.add_argument('--copies-test', type=int, default=200)
    ap.add_argument('--king-copies-train', type=int, default=150)
    ap.add_argument('--king-copies-test', type=int, default=100)
    ap.add_argument('--batch', type=int, default=10, help='copies per KING run')
    ap.add_argument('--n-sites', type=int, default=200000)
    ap.add_argument('--min-cm', type=float, nargs='+', default=[0.0, 2.0, 3.0, 4.0])
    ap.add_argument('--n-unrelated', type=int, default=20000)
    ap.add_argument('--king', default=os.path.expanduser('~/my_software/king'))
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--reuse', action='store_true',
                    help='refit from the simulated pairs cached in --work (same arguments)')
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    import popstatgensim as psg
    from popstatgensim.cohort import relatedness as R

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    ind = design()
    tab = role_types(ind)
    def git(path):
        try:
            return subprocess.run(['git', '-C', path, 'describe', '--always', '--dirty'],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except Exception:      # noqa: BLE001
            return 'unknown'

    cache = os.path.join(args.work, 'collected.pkl')
    if args.reuse and os.path.exists(cache):
        with open(cache, 'rb') as f:
            train, test, sim_meta = pickle.load(f)
        log('reusing the simulated pairs in %s' % cache)
    else:
        # commits as imported, before the simulation (a shared checkout can move meanwhile)
        sim_meta = {'popstatgensim_commit': git(os.path.dirname(os.path.dirname(psg.__file__))),
                    'falconer_commit_simulation': git(ROOT)}
        train = collect(psg, R, ind, tab, args.copies_train, args.king_copies_train, args,
                        args.seed, rng)
        test = collect(psg, R, ind, tab, args.copies_test, args.king_copies_test, args,
                       args.seed + 1, rng)
        with open(cache, 'wb') as f:
            pickle.dump((train, test, sim_meta), f)

    king_version = subprocess.run([args.king], capture_output=True, text=True).stdout.split('\n')[0]
    base = {'generator': 'ped_impute/sim/make_library.py',
            'falconer_commit': git(ROOT),
            'popstatgensim_commit': sim_meta['popstatgensim_commit'],
            'falconer_commit_simulation': sim_meta['falconer_commit_simulation'],
            'popstatgensim_version': getattr(psg, '__version__', 'unknown'),
            'created': datetime.date.today().isoformat(),
            'map': 'popstatgensim GenomeMap.human_like: 22 autosomes, sex-averaged, Haldane',
            'genome_cm': train['genome_cm'], 'n_chrom': train['n_chrom'],
            'n_sites': args.n_sites, 'seed': args.seed,
            'design': 'designed pedigree (4-generation tree with a half-sib branch, and a '
                      'double-first-cousin family), %d sampled roles per copy' % len(ind),
            'copies_train': args.copies_train, 'copies_test': args.copies_test,
            'members': {k: v for k, v in MEMBERS.items() if k.startswith('deg')},
            'limitations': LIMITATIONS}
    seg_nuis = {'ibd2_zero_sd': 0.002, 'ratio_fm': 1.0}
    written = []
    for t in args.min_cm:
        d = train['exact'][t]
        prof = {'tool': 'simulated', 'mode': 'exact', 'min_cm': t, 'min_mb': None,
                'map': base['map'], 'inclusion_rule': 'n_seg_merged>=1'}
        lib = L.fit_profile('segments', d, train['codes'], members=MEMBERS,
                            provenance=dict(base, kind='exact IBD segments'), profile=prof,
                            nuisance=seg_nuis, sd_floor=SD_FLOOR, min_cm=t,
                            listed=d['n_seg_merged'] >= 1)
        lib['name'] = 'segments'
        L_obj = L.Library(lib)
        dt = test['exact'][t]
        lis = dt['n_seg_merged'] >= 1
        lib['checks'] = {'theory': theory_check(L_obj, dt, test['codes'], lis),
                         'pit': pit_check(L_obj, dt, test['codes'], lis, rng)}
        written.append(_write(args.out, 'segments_t%g' % t, lib))
        summarize(lib, 'segments t=%g' % t)
    kprov = dict(base, kind='real KING output', king=king_version,
                 king_copies_train=args.king_copies_train, king_copies_test=args.king_copies_test,
                 king_batch_copies=args.batch, n_snp=args.n_sites)
    tk, sk = train['king'], test['king']
    prof = {'tool': 'king', 'mode': 'ibdseg', 'min_cm': None, 'min_mb': 3.0, 'map': '',
            'inclusion_rule': "KING's own listing (a segment of at least 10 Mb)"}
    lib = L.fit_profile('king_seg', tk, tk['codes'], members=MEMBERS, provenance=kprov,
                        profile=prof, nuisance={'ibd2_zero_sd': 0.002, 'ibd2_scale': 1.0},
                        sd_floor=SD_FLOOR, listed=tk['listed'])
    L_obj = L.Library(lib)
    lib['checks'] = {'theory': theory_check(L_obj, sk, sk['codes'], sk['listed']),
                     'pit': pit_check(L_obj, sk, sk['codes'], sk['listed'], rng)}
    written.append(_write(args.out, 'king_seg', lib))
    summarize(lib, 'king_seg')
    prof = {'tool': 'king', 'mode': 'kinship', 'min_cm': None, 'min_mb': None, 'map': '',
            'inclusion_rule': ''}
    lib = L.fit_profile('king_kin', tk, tk['codes'], members=MEMBERS, provenance=kprov,
                        profile=prof, nuisance={'kinship_bias': 0.0, 'ibs0_scale': 0.0,
                                                'noise_scale': 1.0, 'ibs0_floor_sd': 0.001},
                        sd_floor=SD_FLOOR,
                        realized={'kinship': tk['real_kinship'], 'ibd0': tk['real_ibd0']},
                        unrelated=train['unrelated'])
    L_obj = L.Library(lib)
    # KING's bias and the IBS0 scale depend on the sample's allele frequencies: as in the
    # sample-level learning of A5, the held-out sample's values come from its own unrelated pairs
    un_t = test['unrelated']
    nu_t = {'kinship_bias': float(np.mean(un_t['kinship'])), 'ibs0_scale': float(np.mean(un_t['ibs0']))}
    codes_un = np.concatenate([sk['codes'], np.full(un_t['kinship'].size, 'UN')])
    dat_un = {s: np.concatenate([sk[s], un_t[s]]) for s in ('kinship', 'ibs0')}
    lib['checks'] = {'heldout_nuisance': nu_t,
                     'theory': theory_check(L_obj, sk, sk['codes'], np.ones(sk['codes'].size, bool), nu_t),
                     'pit': pit_check(L_obj, dat_un, codes_un, np.ones(codes_un.size, bool), rng, nu_t)}
    written.append(_write(args.out, 'king_kin', lib))
    summarize(lib, 'king_kin')
    log('wrote %s in %.1f min' % (', '.join(written), (time.time() - t0) / 60))


def _write(out, name, lib):
    path = os.path.join(out, name + '.json')

    def r(x):
        if isinstance(x, float):
            return float('%.6g' % x)
        if isinstance(x, dict):
            return {k: r(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [r(v) for v in x]
        if isinstance(x, np.generic):
            return r(x.item())
        return x
    with open(path, 'w') as f:
        json.dump(r(lib), f, indent=1)
        f.write('\n')
    return os.path.basename(path)


if __name__ == '__main__':
    main()
