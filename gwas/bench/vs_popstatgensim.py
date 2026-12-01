#!/usr/bin/env python3
"""falconer.gwas against popstatgensim's native GWAS (cohort/gwas.py), the implementation it
was written to reproduce: agreement per design and statistic, and time and memory.

A simulated cohort: `--families` couples of founders (allele frequencies uniform on
[0.05, 0.95], no LD among founders) with `--kids` children each on a linked map of `--m`
sites; the GWAS sample is the children (one generation, sibships of `--kids`), whose parents
are the founders.  Phenotypes: `--traits` columns, each 100 causal sites plus covariate
effects plus noise; covariates: `--covariates` standard normals and a 0/1 column.

Every step runs in its own process so that /usr/bin/time -v reports its own peak memory:

    S=gwas/bench/vs_popstatgensim.py; W=$FALCONER_SCRATCH/gwas_bench
    python3 $S prep     --work $W --families 10000 --kids 2 --m 50000      # inputs for Falconer
    /usr/bin/time -v python3 $S psgs     --work $W --families 10000 --kids 2 --m 50000
    /usr/bin/time -v python3 $S falconer --work $W --threads 4
    python3 $S compare  --work $W

popstatgensim is found through PSGS_SRC (its src/ directory) unless it is installed.  `psgs`
rebuilds the same cohort from the seed (popstatgensim's GWAS needs its genome store) and
times only the GWAS calls; `falconer` reads the packed genotypes `prep` wrote.  Each step
also records the peak resident memory of the GWAS calls alone (VmHWM after resetting it
through /proc/self/clear_refs), beside the whole-process figure of /usr/bin/time."""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DESIGNS = ('population', 'sib_difference', 'trio')


def _psgs():
    src = os.environ.get('PSGS_SRC')
    if src and src not in sys.path:
        sys.path.insert(0, src)
    import popstatgensim  # noqa: F401


def _status(key):
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith(key + ':'):
                return int(line.split()[1]) * 1024
    return -1


def _reset_peak():
    try:
        with open('/proc/self/clear_refs', 'w') as f:
            f.write('5')
        return True
    except OSError:
        return False


def cohort(a):
    """The popstatgensim genome store and the children's, mothers' and fathers' indices."""
    _psgs()
    from popstatgensim.genome import DenseStore, FounderHaplotypes, GenomeMap, draw_transmission
    rng = np.random.default_rng(a.seed)
    gmap = GenomeMap.uniform(a.m, n_chrom=a.chrom, morgans=a.chrom * 1.0)
    n0 = 2 * a.families
    p = rng.uniform(0.05, 0.95, a.m).astype(np.float32)
    hap = np.empty((2 * n0, a.m), dtype=np.uint8)
    for lo in range(0, 2 * n0, 1000):
        hi = min(2 * n0, lo + 1000)
        hap[lo:hi] = rng.random((hi - lo, a.m), dtype=np.float32) < p
    store = DenseStore(gmap, FounderHaplotypes(hap), keep_last=None)
    del hap
    pool = rng.permutation(n0)
    mo = np.repeat(pool[:a.families], a.kids).astype(np.int64)
    fa = np.repeat(pool[a.families:], a.kids).astype(np.int64)
    store.add_generation(mo, fa, None, transmission=draw_transmission(gmap, 2 * len(mo), rng))
    kids = np.arange(n0, n0 + len(mo), dtype=np.int64)
    fam = np.repeat(np.arange(a.families, dtype=np.int64), a.kids)
    return store, kids, mo, fa, fam, rng


def phenotypes(view, fam, a, rng):
    n = view.n
    C = np.column_stack([rng.standard_normal((n, a.covariates)), rng.integers(0, 2, n)])
    Y = np.empty((n, a.traits))
    for t in range(a.traits):
        causal = np.sort(rng.choice(view.m, 100, replace=False))
        x = view.dosages(causal).astype(np.float64)
        g = (x - x.mean(0)) @ rng.normal(0, np.sqrt(0.3 / 100), 100)
        Y[:, t] = g + C @ rng.normal(0, 0.3, C.shape[1]) + rng.normal(0, np.sqrt(0.7), n) \
            + rng.normal(0, 0.3, a.families)[fam]
    return Y, C


def prep(a):
    from popstatgensim.cohort.genotypes import GenotypeView
    store, kids, mo, fa, fam, rng = cohort(a)
    views = [GenotypeView(store, i) for i in (kids, mo, fa)]
    Y, C = phenotypes(views[0], fam, a, rng)
    t0 = time.time()
    packed = [v.packed_bed() for v in views]
    t_pack = time.time() - t0
    os.makedirs(a.work, exist_ok=True)
    for nm, pk in zip(('child', 'mother', 'father'), packed):
        np.save(os.path.join(a.work, nm + '.npy'), pk)
    np.savez(os.path.join(a.work, 'pheno.npz'), Y=Y, C=C, fam=fam, n=views[0].n)
    json.dump(dict(pack_seconds=t_pack), open(os.path.join(a.work, 'prep.json'), 'w'))
    print('prep: n = %d, m = %d, %d traits; packing the three views took %.1f s' % (views[0].n, views[0].m, a.traits, t_pack))


def run_psgs(a):
    from threadpoolctl import threadpool_limits
    from popstatgensim.cohort.genotypes import GenotypeView
    from popstatgensim.cohort.gwas import gwas_arrays
    store, kids, mo, fa, fam, rng = cohort(a)
    view = GenotypeView(store, kids)
    Y, C = phenotypes(view, fam, a, rng)
    P = np.load(os.path.join(a.work, 'pheno.npz'))
    assert np.array_equal(P['Y'], Y), 'the cohort differs from the one prep wrote'
    mview, fview = GenotypeView(store, mo), GenotypeView(store, fa)
    out, timing = {}, {}
    with threadpool_limits(limits=a.threads, user_api='blas'):
        for d in DESIGNS:
            kw = dict(family=fam) if d == 'sib_difference' else \
                dict(mother=mview, father=fview) if d == 'trio' else {}
            rss0 = _status('VmRSS')
            _reset_peak()
            t0 = time.time()
            r = gwas_arrays(view, Y, covariates=C, design=d, **kw)
            timing[d] = dict(seconds=time.time() - t0, peak_extra_bytes=_status('VmHWM') - rss0)
            for key, v in r.items():
                out['%s.%s' % (d, key)] = v
            print('psgs %-15s %.2f s' % (d, timing[d]['seconds']), flush=True)
    np.savez(os.path.join(a.work, 'psgs.npz'), **out)
    json.dump(timing, open(os.path.join(a.work, 'psgs_t%d.json' % a.threads), 'w'), indent=1)


def run_falconer(a):
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from falconer import gwas
    P = np.load(os.path.join(a.work, 'pheno.npz'))
    Y, C, fam, n = P['Y'], P['C'], P['fam'], int(P['n'])
    child, mother, father = (np.load(os.path.join(a.work, nm + '.npy')) for nm in ('child', 'mother', 'father'))
    gwas.assoc((child[:2], n), Y, C, n_threads=1)                  # compile the kernel outside the timing
    out, timing = {}, {}
    for d in DESIGNS:
        kw = dict(family=fam) if d == 'sib_difference' else \
            dict(mother=(mother, n), father=(father, n)) if d == 'trio' else {}
        rss0 = _status('VmRSS')
        _reset_peak()
        t0 = time.time()
        r = gwas.assoc((child, n), Y, C, design=d, n_threads=a.threads, **kw)
        timing[d] = dict(seconds=time.time() - t0, peak_extra_bytes=_status('VmHWM') - rss0, stages=r.timing)
        for key in ('beta', 'se', 't', 'p', 'freq', 'n_obs') + \
                (('beta_parental', 'se_parental', 't_parental', 'p_parental', 'cov') if d == 'trio' else ()):
            out['%s.%s' % (d, key)] = getattr(r, key)
        out['%s.n' % d], out['%s.df' % d] = r.n, r.df
        print('falconer %-15s %.2f s  %s' % (d, timing[d]['seconds'],
                                             ', '.join('%s %.2f' % kv for kv in r.timing.items())), flush=True)
    np.savez(os.path.join(a.work, 'falconer.npz'), **out)
    json.dump(timing, open(os.path.join(a.work, 'falconer_t%d.json' % a.threads), 'w'), indent=1)


def compare(a):
    from scipy.special import stdtr
    F = np.load(os.path.join(a.work, 'falconer.npz'))
    S = np.load(os.path.join(a.work, 'psgs.npz'))
    rows = []
    for d in DESIGNS:
        df = int(S['%s.df' % d])
        assert int(F['%s.df' % d]) == df and int(F['%s.n' % d]) == int(S['%s.n_used' % d])
        pairs = [('beta', 'beta'), ('se', 'se'), ('freq', 'freq')]
        if d == 'trio':
            pairs += [('beta_parental', 'beta_parental'), ('se_parental', 'se_parental'), ('cov', 'cov')]
        stats = {}
        for fk, sk in pairs:
            f, s = F['%s.%s' % (d, fk)], S['%s.%s' % (d, sk)]
            stats[fk] = (f, s)
        stats['t'] = (F['%s.t' % d], S['%s.beta' % d] / S['%s.se' % d])
        stats['p'] = (F['%s.p' % d], 2 * stdtr(df, -np.abs(stats['t'][1])))
        if d == 'trio':
            tp = S['%s.beta_parental' % d] / S['%s.se_parental' % d]
            stats['t_parental'] = (F['%s.t_parental' % d], tp)
            stats['p_parental'] = (F['%s.p_parental' % d], 2 * stdtr(df, -np.abs(tp)))
        for nm, (f, s) in stats.items():
            same_nan = bool(np.array_equal(np.isnan(f), np.isnan(s)))
            ok = np.isfinite(f) & np.isfinite(s)
            diff = float(np.max(np.abs(f[ok] - s[ok]))) if ok.any() else 0.0
            rel = float(np.max(np.abs(f[ok] - s[ok]) / np.maximum(np.abs(s[ok]), 1e-300))) if ok.any() else 0.0
            rows.append((d, nm, diff, rel, same_nan, int(np.sum(~np.isfinite(s)))))
        rows.append((d, 'n', abs(int(F['%s.n' % d]) - int(S['%s.n_used' % d])), 0.0, True, 0))
    print('%-15s %-14s %12s %12s %8s %6s' % ('design', 'statistic', 'max_abs_diff', 'max_rel_diff', 'same_NaN', 'NaN'))
    for r in rows:
        print('%-15s %-14s %12.3g %12.3g %8s %6d' % r)
    json.dump([dict(zip(('design', 'statistic', 'max_abs_diff', 'max_rel_diff', 'same_nan', 'n_nan'), r))
               for r in rows], open(os.path.join(a.work, 'compare.json'), 'w'), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['prep', 'psgs', 'falconer', 'compare'])
    p.add_argument('--work', required=True)
    p.add_argument('--families', type=int, default=10000)
    p.add_argument('--kids', type=int, default=2)
    p.add_argument('--m', type=int, default=50000)
    p.add_argument('--chrom', type=int, default=10)
    p.add_argument('--traits', type=int, default=4)
    p.add_argument('--covariates', type=int, default=10)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=7)
    a = p.parse_args()
    if a.step in ('prep', 'psgs'):
        _psgs()
    dict(prep=prep, psgs=run_psgs, falconer=run_falconer, compare=compare)[a.step](a)


if __name__ == '__main__':
    main()
