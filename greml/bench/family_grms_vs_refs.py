#!/usr/bin/env python3
"""falconer.grm.rdr and falconer.grm.dgrm against popstatgensim's native `rdr_grms` and `dgrm`
(cohort/grm.py) and against the DGREML authors' makeDGRM (Zhang et al. 2025; Zenodo record
14429245): agreement per matrix, time and memory.

A simulated cohort as in grm_vs_popstatgensim.py: `--families` couples of founders (allele
frequencies uniform on [0.05, 0.95], no LD among founders) with `--kids` children each, on a
linked map of `--m` sites on `--chrom` chromosomes; the sample is the children.  Matrices
(`--what`, comma-separated): `rdr` (R_oo, R_pp, R_op with the parents' genotypes),
`dgrm_b` (between-chromosome DGRM), `dgrm_g` (genome-wide DGRM).

    S=greml/bench/family_grms_vs_refs.py; W=$SCRATCH/famgrm
    python3 $S prep     --work $W --families 1000 --kids 2 --m 20000 --chrom 22
    /usr/bin/time -v python3 $S psgs     --work $W --families 1000 --kids 2 --m 20000 --chrom 22 --what rdr,dgrm_b
    /usr/bin/time -v python3 $S falconer --work $W --threads 4 --what rdr,dgrm_b
    /usr/bin/time -v python3 $S makedgrm --work $W --threads 4 --makedgrm /path/to/makeDGRM
    python3 $S compare  --work $W

popstatgensim is found through PSGS_SRC (its src/ directory) unless installed.  `prep` also
writes the children as a PLINK fileset (chromosomes numbered 1..K, as makeDGRM requires).
Each step records the time and the peak resident memory above its inputs of the matrix calls
alone; matrices are compared on `--check-rows` rows, every column, and the full diagonal."""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grm_vs_popstatgensim import _psgs, _reset_peak, _status, check_rows  # noqa: E402


def cohort(a):
    """The genome store, the children and their mothers and fathers (global indices)."""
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
    return store, kids, mo, fa, gmap


def prep(a):
    _psgs()
    from popstatgensim.cohort.genotypes import GenotypeView
    store, kids, mo, fa, gmap = cohort(a)
    os.makedirs(a.work, exist_ok=True)
    for nm, ind in (('child', kids), ('mother', mo), ('father', fa)):
        np.save(os.path.join(a.work, nm + '.npy'), GenotypeView(store, ind).packed_bed())
    chrom = np.asarray(gmap.chrom)
    lab = np.unique(chrom, return_inverse=True)[1].reshape(-1) + 1      # 1..K in map order
    n = len(kids)
    np.savez(os.path.join(a.work, 'meta.npz'), n=n, chrom=lab)
    pfx = os.path.join(a.work, 'child')
    with open(pfx + '.bed', 'wb') as f:
        f.write(b'\x6c\x1b\x01' + np.load(pfx + '.npy').tobytes())
    with open(pfx + '.bim', 'w') as f:
        f.writelines('%d\tv%d\t0\t%d\tA\tG\n' % (c, j, j + 1) for j, c in enumerate(lab))
    with open(pfx + '.fam', 'w') as f:
        f.writelines('k%d k%d 0 0 0 -9\n' % (i, i) for i in range(n))
    print('prep: %d children, %d sites on %d chromosomes' % (n, a.m, lab.max()))


def _keep(out, key, K, rows):
    out[key + '.rows'] = np.asarray(K[rows], dtype=np.float64)
    out[key + '.diag'] = np.diag(K).astype(np.float64)


def _timed(timing, what, fn):
    rss0 = _status('VmRSS')
    _reset_peak()
    t0 = time.time()
    r = fn()
    timing[what] = dict(seconds=time.time() - t0, peak_extra_bytes=_status('VmHWM') - rss0)
    print('%-8s %.2f s, peak above inputs %.2f GB' % (what, timing[what]['seconds'],
                                                     timing[what]['peak_extra_bytes'] / 1e9), flush=True)
    return r


def run_psgs(a):
    _psgs()
    from threadpoolctl import threadpool_limits
    from popstatgensim.cohort.genotypes import GenotypeView
    from popstatgensim.cohort.grm import dgrm, rdr_grms
    store, kids, mo, fa, gmap = cohort(a)
    views = [GenotypeView(store, ind) for ind in (kids, mo, fa)]
    for v in views:
        _ = v.freq
    rows = check_rows(views[0].n, a.check_rows)
    out, timing = {}, {}
    with threadpool_limits(limits=a.threads, user_api='blas'):
        for what in a.what.split(','):
            if what == 'rdr':
                r = _timed(timing, what, lambda: rdr_grms(*views))
                for g, k in zip(r, ('o', 'p', 'op')):
                    _keep(out, 'rdr.' + k, g.K, rows)
            elif what in ('dgrm_b', 'dgrm_g'):
                meth = 'between_chroms' if what == 'dgrm_b' else 'genome_wide'
                r = _timed(timing, what, lambda: dgrm(views[0], method=meth))
                _keep(out, what, r.K, rows)
            else:
                raise SystemExit('unknown matrix %s' % what)
            del r
    np.savez(os.path.join(a.work, 'psgs.npz'), **out)
    json.dump(timing, open(os.path.join(a.work, 'psgs_t%d.json' % a.threads), 'w'), indent=1)


def _dense_rows(S, k, rows):
    return S.columns(k, rows).T.astype(np.float64), S.diag(k)


def run_falconer(a):
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from falconer import grm
    M = np.load(os.path.join(a.work, 'meta.npz'))
    n, chrom = int(M['n']), M['chrom']
    if a.chrom_per_snp:
        chrom = np.arange(len(chrom))
    P = {nm: np.load(os.path.join(a.work, nm + '.npy')) for nm in ('child', 'mother', 'father')}
    grm.build((P['child'][:64], n), n_threads=1)                 # compile the kernels first
    rows = check_rows(n, a.check_rows)
    out, timing = {}, {}
    for what in a.what.split(','):
        if what == 'rdr':
            S = _timed(timing, what, lambda: grm.rdr((P['child'], n), (P['mother'], n), (P['father'], n),
                                                     n_threads=a.threads))
            keys = ['rdr.o', 'rdr.p', 'rdr.op']
        elif what in ('dgrm_b', 'dgrm_g'):
            meth = 'between_chroms' if what == 'dgrm_b' else 'genome_wide'
            S = _timed(timing, what, lambda: grm.dgrm((P['child'], n), method=meth, chrom=chrom,
                                                      strategy=a.strategy, within=a.within,
                                                      n_threads=a.threads, log=print))
            keys = [what]
        else:
            raise SystemExit('unknown matrix %s' % what)
        timing[what]['stages'] = S.timing
        for k, key in enumerate(keys):
            out[key + '.rows'], out[key + '.diag'] = _dense_rows(S, k, rows)
        del S
    tag = '_' + a.tag if a.tag else ''
    np.savez(os.path.join(a.work, 'falconer%s.npz' % tag), **out)
    json.dump(timing, open(os.path.join(a.work, 'falconer%s_t%d.json' % (tag, a.threads)), 'w'), indent=1)


def run_makedgrm(a):
    pfx = os.path.join(a.work, 'child')
    t0 = time.time()
    subprocess.run([a.makedgrm, '--bfile', pfx, '--out', pfx + '_mk', '--nthreads', str(a.threads)],
                   check=True, stdout=subprocess.DEVNULL)
    sec = time.time() - t0
    n = int(np.load(os.path.join(a.work, 'meta.npz'))['n'])
    rows = check_rows(n, a.check_rows)
    out = {}
    for key, f in (('dgrm_b', '.gpd.grm.bin'), ('grm', '.grm.bin')):
        v = np.fromfile(pfx + '_mk' + f, dtype=np.float32)
        K = np.zeros((n, n), dtype=np.float32)
        K[np.tril_indices(n)] = v
        K += np.tril(K, -1).T
        _keep(out, key, K, rows)
        del K, v
    np.savez(os.path.join(a.work, 'makedgrm.npz'), **out)
    json.dump(dict(seconds=sec), open(os.path.join(a.work, 'makedgrm_t%d.json' % a.threads), 'w'))
    print('makeDGRM %.1f s' % sec)


def compare(a):
    F = np.load(os.path.join(a.work, 'falconer.npz'))
    for ref in ('psgs', 'makedgrm'):
        path = os.path.join(a.work, ref + '.npz')
        if not os.path.exists(path):
            continue
        R = np.load(path)
        for key in sorted(k[:-5] for k in R.files if k.endswith('.rows')):
            if key + '.rows' not in F.files:
                continue
            d = max(np.abs(F[key + '.rows'] - R[key + '.rows']).max(), np.abs(F[key + '.diag'] - R[key + '.diag']).max())
            print('%-9s %-8s max |diff| %.2e   (mean diagonal %.4f)' % (ref, key, d, R[key + '.diag'].mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['prep', 'psgs', 'falconer', 'makedgrm', 'compare'])
    p.add_argument('--work', required=True)
    p.add_argument('--families', type=int, default=1000)
    p.add_argument('--kids', type=int, default=2)
    p.add_argument('--m', type=int, default=20000)
    p.add_argument('--chrom', type=int, default=22)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--what', default='rdr,dgrm_b,dgrm_g')
    p.add_argument('--strategy', default='auto')
    p.add_argument('--within', default='auto')
    p.add_argument('--chrom-per-snp', action='store_true', help='falconer: every site its own chromosome')
    p.add_argument('--tag', default='', help='falconer: suffix of the output files')
    p.add_argument('--makedgrm', default=os.environ.get('MAKEDGRM'))
    p.add_argument('--check-rows', type=int, default=500)
    a = p.parse_args()
    {'prep': prep, 'psgs': run_psgs, 'falconer': run_falconer, 'makedgrm': run_makedgrm,
     'compare': compare}[a.step](a)


if __name__ == '__main__':
    main()
