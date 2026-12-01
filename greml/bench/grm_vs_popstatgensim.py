#!/usr/bin/env python3
"""falconer.grm against popstatgensim's native GRMs (cohort/grm.py `grm`, cohort/partition.py
`grm_partition`), the implementation it was written to reproduce: agreement per matrix, and
time and memory.

A simulated cohort: `--families` couples of founders (allele frequencies uniform on
[0.05, 0.95], no LD among founders) with `--kids` children each on a linked map of `--m`
sites on `--chrom` chromosomes; the GRM sample is the children (sibships of `--kids`).
Matrices (`--what`, comma-separated): `grm` (alpha = -1), `alpha0` (alpha = 0), `maf3` (one
GRM per MAF class, popstatgensim's preset: < 0.01, 0.01-0.05, >= 0.05; the founders'
frequencies make the first class empty, so in practice two classes), `loco` (one GRM per
chromosome left out; popstatgensim keeps one (n, n) float64 matrix per chromosome plus one,
so keep n small for it).

Every step runs in its own process so that /usr/bin/time -v reports its own peak memory:

    S=greml/bench/grm_vs_popstatgensim.py; W=$FALCONER_SCRATCH/grm_bench
    python3 $S prep     --work $W --families 10000 --kids 2 --m 50000      # packed genotypes
    /usr/bin/time -v python3 $S psgs     --work $W --families 10000 --kids 2 --m 50000 --what grm,maf3
    /usr/bin/time -v python3 $S falconer --work $W --threads 4 --what grm,maf3
    python3 $S compare  --work $W --what grm,maf3

popstatgensim is found through PSGS_SRC (its src/ directory) unless it is installed.  `psgs`
rebuilds the same cohort from the seed (its GRMs need the genome store) and times only the
GRM calls; `falconer` reads the packed genotypes `prep` wrote.  Each step also records the
peak resident memory of the GRM calls alone (VmHWM after resetting it through
/proc/self/clear_refs).  Matrices are compared on `--check-rows` rows (all rows when n is
at most that), every column, and on the full diagonal."""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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
    """The popstatgensim genome store and the children's indices."""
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
    return store, kids, gmap


def check_rows(n, k, seed=1):
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, k, replace=False))


def prep(a):
    from popstatgensim.cohort.genotypes import GenotypeView
    store, kids, gmap = cohort(a)
    view = GenotypeView(store, kids)
    t0 = time.time()
    packed = view.packed_bed()
    t_pack = time.time() - t0
    os.makedirs(a.work, exist_ok=True)
    np.save(os.path.join(a.work, 'child.npy'), packed)
    np.savez(os.path.join(a.work, 'meta.npz'), n=view.n, chrom=np.asarray(gmap.chrom)[view.sites])
    json.dump(dict(pack_seconds=t_pack), open(os.path.join(a.work, 'prep.json'), 'w'))
    print('prep: n = %d, m = %d; packing took %.1f s' % (view.n, view.m, t_pack))


def _save(out, key, K, rows):
    out[key + '.rows'] = np.asarray(K[rows], dtype=np.float64)
    out[key + '.diag'] = np.diag(K).astype(np.float64)


def run_psgs(a):
    from threadpoolctl import threadpool_limits
    from popstatgensim.cohort.genotypes import GenotypeView
    from popstatgensim.cohort.grm import grm
    from popstatgensim.cohort.partition import grm_partition
    store, kids, gmap = cohort(a)
    view = GenotypeView(store, kids)
    _ = view.freq                                          # computed once, outside the timings
    rows = check_rows(view.n, a.check_rows)
    out, timing = {}, {}
    with threadpool_limits(limits=a.threads, user_api='blas'):
        for what in a.what.split(','):
            rss0 = _status('VmRSS')
            _reset_peak()
            t0 = time.time()
            if what in ('grm', 'alpha0'):
                r = {what: grm(view, alpha=-1.0 if what == 'grm' else 0.0)}
            elif what == 'maf3':
                part = grm_partition(view, 'maf3')
                r = {'maf3.' + g.label: g for g in part}
            elif what == 'loco':
                r = {'loco.%s' % c: g for c, g in grm(view, loco=True).items()}
            else:
                raise SystemExit('unknown matrix %s' % what)
            timing[what] = dict(seconds=time.time() - t0, peak_extra_bytes=_status('VmHWM') - rss0)
            for key, g in r.items():
                _save(out, key, g.K, rows)
                out[key + '.n_sites'] = g.n_sites
            del r
            print('psgs %-7s %.2f s, peak above inputs %.2f GB' % (what, timing[what]['seconds'],
                  timing[what]['peak_extra_bytes'] / 1e9), flush=True)
    np.savez(os.path.join(a.work, 'psgs.npz'), **out)
    json.dump(timing, open(os.path.join(a.work, 'psgs_t%d.json' % a.threads), 'w'), indent=1)


def _dense_rows(S, k, rows):
    """Rows `rows` of GRM k of a GRMSet (normalized), and its diagonal."""
    return S.columns(k, rows).T.astype(np.float64), S.diag(k)


def run_falconer(a):
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from falconer import grm
    M = np.load(os.path.join(a.work, 'meta.npz'))
    n, chrom = int(M['n']), M['chrom']
    child = np.load(os.path.join(a.work, 'child.npy'))
    grm.build((child[:64], n), n_threads=1)               # compile the kernels outside the timing
    rows = check_rows(n, a.check_rows)
    freq = grm.allele_freq((child, n))[0]
    maf = np.minimum(freq, 1 - freq)
    out, timing = {}, {}
    for what in a.what.split(','):
        rss0 = _status('VmRSS')
        _reset_peak()
        t0 = time.time()
        if what in ('grm', 'alpha0'):
            r = {what: (grm.build((child, n), alpha=-1.0 if what == 'grm' else 0.0, n_threads=a.threads), 0)}
        elif what == 'maf3':
            cls = np.digitize(maf, [0.01, 0.05])
            lab = np.array(['maf_0_0p01', 'maf_0p01_0p05', 'maf_0p05_0p5'])[cls]
            S = grm.build((child, n), classes=lab, n_threads=a.threads)
            r = {'maf3.' + nm: (S, k) for k, nm in enumerate(S.names)}
        elif what == 'loco':
            L = grm.build((child, n), loco=True, chrom=chrom, n_threads=a.threads)
            r = {'loco.%s' % c: (S, 0) for c, S in L.items()}
        else:
            raise SystemExit('unknown matrix %s' % what)
        timing[what] = dict(seconds=time.time() - t0, peak_extra_bytes=_status('VmHWM') - rss0,
                            stages=next(iter(r.values()))[0].timing)
        for key, (S, k) in r.items():
            R, d = _dense_rows(S, k, rows)
            out[key + '.rows'], out[key + '.diag'], out[key + '.n_sites'] = R, d, S.n_snps[k]
        del r
        print('falconer %-7s %.2f s, peak above inputs %.2f GB  (%s)'
              % (what, timing[what]['seconds'], timing[what]['peak_extra_bytes'] / 1e9,
                 ', '.join('%s %.2f' % kv for kv in timing[what]['stages'].items())), flush=True)
    np.savez(os.path.join(a.work, 'falconer.npz'), **out)
    json.dump(timing, open(os.path.join(a.work, 'falconer_t%d.json' % a.threads), 'w'), indent=1)


def compare(a):
    F = np.load(os.path.join(a.work, 'falconer.npz'))
    S = np.load(os.path.join(a.work, 'psgs.npz'))
    keys = sorted(k[:-5] for k in S.files if k.endswith('.rows'))
    missing = [k for k in keys if k + '.rows' not in F.files]
    if missing:
        raise SystemExit('falconer has no %s' % missing)
    rows = []
    for k in keys:
        f, s = F[k + '.rows'], S[k + '.rows']
        fd, sd = F[k + '.diag'], S[k + '.diag']
        off = np.abs(f - s)
        rows.append((k, int(F[k + '.n_sites']), int(S[k + '.n_sites']), float(off.max()),
                     float(np.abs(fd - sd).max()), float(np.abs(fd - sd).max() / np.abs(sd).max())))
    print('%-22s %8s %8s %13s %13s %13s' % ('matrix', 'm_falc', 'm_psgs', 'max_abs_diff', 'diag_abs', 'diag_rel'))
    for r in rows:
        print('%-22s %8d %8d %13.3g %13.3g %13.3g' % r)
    json.dump([dict(zip(('matrix', 'n_sites_falconer', 'n_sites_psgs', 'max_abs_diff', 'diag_max_abs_diff',
                         'diag_max_rel_diff'), r)) for r in rows],
              open(os.path.join(a.work, 'compare.json'), 'w'), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['prep', 'psgs', 'falconer', 'compare'])
    p.add_argument('--work', required=True)
    p.add_argument('--families', type=int, default=10000)
    p.add_argument('--kids', type=int, default=2)
    p.add_argument('--m', type=int, default=50000)
    p.add_argument('--chrom', type=int, default=10)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--what', default='grm,maf3')
    p.add_argument('--check-rows', type=int, default=256)
    a = p.parse_args()
    if a.step in ('prep', 'psgs'):
        _psgs()
    dict(prep=prep, psgs=run_psgs, falconer=run_falconer, compare=compare)[a.step](a)


if __name__ == '__main__':
    main()
