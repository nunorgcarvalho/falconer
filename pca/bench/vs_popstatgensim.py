#!/usr/bin/env python3
"""falconer.pca against popstatgensim's native PCA (cohort/pca.py), the implementation it was
written to reproduce: agreement and accuracy of the exact and randomized methods, time and
memory, and how the randomized method scales with the numbers of individuals and SNPs.

A structured sample simulated by popstatgensim: founders from a Balding-Nichols tree of two
groups (F_ST 0.01 from the root) of four demes each (0.004 below their group), plus 10%
admixed founders (Dirichlet(0.5) proportions over the eight demes), at `--m` independent
sites with frequencies uniform on [0.05, 0.95]; `--n` founders in all.  Seven components
stand out of the bulk, at very different distances from it; the remaining ones requested are
bulk components.

Every step runs in its own process so that /usr/bin/time -v reports its own peak memory:

    S=pca/bench/vs_popstatgensim.py; W=$FALCONER_SCRATCH/pca_bench
    python3 $S prep     --work $W --n 20000 --m 50000            # packed genotypes for Falconer
    /usr/bin/time -v python3 $S psgs     --work $W --n 20000 --m 50000 --methods randomized
    /usr/bin/time -v python3 $S falconer --work $W --methods exact,randomized --threads 4
    python3 $S compare  --work $W
    python3 $S scale    --work $W --threads 4                    # randomized: subsets of n and m

popstatgensim is found through PSGS_SRC (its src/ directory) unless it is installed.  `psgs`
rebuilds the same sample from the seed (popstatgensim's PCA needs its genome store) and times
only the PCA calls (default options: randomized with 4 power iterations and 10 extra
columns); `falconer` reads the packed genotypes `prep` wrote.  `compare` takes Falconer's
exact result as the reference (--ref: another, e.g. falconer.randomized_tol1e-10 when the
exact one is too large to run) (after checking it against popstatgensim's exact one when
both ran) and reports, per result, the largest relative eigenvalue error and the sine of the
angle between each component and the reference one (and of the largest principal angle
between the two k-dimensional subspaces).  Each step also records the peak resident memory
of the PCA calls alone (VmHWM after resetting it through /proc/self/clear_refs)."""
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


def sample(a):
    """popstatgensim's view of the simulated founders."""
    _psgs()
    from popstatgensim.cohort.genotypes import GenotypeView
    from popstatgensim.founders.structured import Node, Structured
    from popstatgensim.genome import DenseStore, GenomeMap
    n_adm = a.n // 10
    per = (a.n - n_adm) // 8
    sizes = [per] * 7 + [a.n - n_adm - 7 * per]
    groups = tuple(Node(fst=0.01, children=tuple(Node(fst=0.004, n=sizes[4 * g + d]) for d in range(4)))
                   for g in range(2))
    spec = Structured(tree=Node(children=groups), admixture=('dirichlet', 0.5), n_admixed=n_adm)
    gmap = GenomeMap.uniform(a.m, n_chrom=a.chrom, morgans=a.chrom * 1.0)
    f = spec.generate(gmap, np.random.default_rng(a.seed))
    store = DenseStore(gmap, f.haplotypes, keep_last=None)
    return GenotypeView(store, np.arange(a.n, dtype=np.int64))


def prep(a):
    t0 = time.time()
    view = sample(a)
    t1 = time.time()
    packed = view.packed_bed()
    os.makedirs(a.work, exist_ok=True)
    np.save(os.path.join(a.work, 'geno.npy'), packed)
    json.dump(dict(n=view.n, m=view.m, simulate_seconds=t1 - t0, pack_seconds=time.time() - t1),
              open(os.path.join(a.work, 'prep.json'), 'w'))
    print('prep: n = %d, m = %d; simulation %.1f s, packing %.1f s' % (view.n, view.m, t1 - t0, time.time() - t1))


def _record(out, timing, tag, r, seconds, extra, vectors, values, loadings, more=None):
    out[tag + '.vectors'], out[tag + '.values'], out[tag + '.loadings'] = vectors, values, loadings
    timing[tag] = dict(seconds=seconds, peak_extra_bytes=extra, **(more or {}))
    print('%-22s %8.2f s  peak above inputs %.2f GB' % (tag, seconds, extra / 1e9), flush=True)


def run_psgs(a):
    from threadpoolctl import threadpool_limits
    from popstatgensim.cohort.pca import pca
    view = sample(a)
    _ = view.freq
    out, timing = {}, {}
    with threadpool_limits(limits=a.threads, user_api='blas'):
        for meth in a.methods.split(','):
            rss0 = _status('VmRSS')
            _reset_peak()
            t0 = time.time()
            r = pca(view, a.k, method=meth)
            _record(out, timing, 'psgs.' + meth, r, time.time() - t0, _status('VmHWM') - rss0,
                    r.vectors, r.values, r.loadings)
            out['psgs.trace'] = r.trace
    np.savez(os.path.join(a.work, 'psgs.npz'), **out)
    json.dump(timing, open(os.path.join(a.work, 'psgs_t%d.json' % a.threads), 'w'), indent=1)


def _falconer():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from falconer import pca
    return pca


def run_falconer(a):
    pca = _falconer()
    P = json.load(open(os.path.join(a.work, 'prep.json')))
    packed = np.load(os.path.join(a.work, 'geno.npy'))
    pca.pca((packed[:64], P['n']), 2, 'randomized', n_threads=1)          # compile outside the timing
    out, timing = {}, {}
    for meth in a.methods.split(','):
        rss0 = _status('VmRSS')
        _reset_peak()
        t0 = time.time()
        r = pca.pca((packed, P['n']), a.k, meth, tol=a.tol, max_iter=a.max_iter, n_threads=a.threads)
        tag = meth if meth == 'exact' or a.tol == 1e-4 else '%s_tol%g' % (meth, a.tol)
        _record(out, timing, 'falconer.' + tag, r, time.time() - t0, _status('VmHWM') - rss0,
                r.vectors, r.values, r.loadings, dict(stages=r.timing, diagnostics=r.diagnostics))
        out['falconer.trace'] = r.trace
        print('   ', ', '.join('%s %.2f' % kv for kv in r.timing.items()),
              ' '.join('%s=%s' % (k, v) for k, v in r.diagnostics.items() if k != 'residuals'))
    tag = '_'.join(a.methods.split(',')) + ('' if a.tol == 1e-4 else '_tol%g' % a.tol)
    np.savez(os.path.join(a.work, 'falconer_%s.npz' % tag), **out)
    json.dump(timing, open(os.path.join(a.work, 'falconer_%s_t%d.json' % (tag, a.threads)), 'w'), indent=1)


def _accuracy(U, val, Ur, valr):
    """largest relative eigenvalue error, per-component sines ||u - v v'u|| (u, v unit), and the
    sine of the largest principal angle between the subspaces, ||(I - Ur Ur') U||_2"""
    k = min(U.shape[1], Ur.shape[1])
    U, Ur = U[:, :k], Ur[:, :k]
    rel = np.abs(val[:k] - valr[:k]) / valr[:k]
    sin = np.linalg.norm(U - Ur * np.sum(Ur * U, axis=0), axis=0)
    R = U - Ur @ (Ur.T @ U)
    return rel, sin, float(np.linalg.svd(R, compute_uv=False).max())


def compare(a):
    R = {}
    for fn in sorted(os.listdir(a.work)):
        if fn.endswith('.npz') and (fn.startswith('psgs') or fn.startswith('falconer')):
            R.update(dict(np.load(os.path.join(a.work, fn))))
    ref = a.ref
    rows = []
    if 'psgs.exact.values' in R and ref + '.values' in R:
        rel, sin, sub = _accuracy(R['psgs.exact.vectors'], R['psgs.exact.values'], R[ref + '.vectors'],
                                  R[ref + '.values'])
        d = np.max(np.abs(R['psgs.exact.vectors'] - R[ref + '.vectors']))
        dl = np.max(np.abs(R['psgs.exact.loadings'] - R[ref + '.loadings']))
        print('Falconer exact vs popstatgensim exact: max |values rel diff| %.2e, max |vectors diff| %.2e '
              '(signs included), max |loadings diff| %.2e, trace %.3e rel' % (
                  rel.max(), d, dl, abs(R['falconer.trace'] - R['psgs.trace']) / R['psgs.trace']))
        rows.append(dict(result='psgs.exact', vectors_maxabs=float(d), loadings_maxabs=float(dl)))
    print('reference: %s; eigenvalues %s' % (ref, ' '.join('%.4g' % x for x in R[ref + '.values'])))
    print('%-22s %12s %12s  %s' % ('result', 'eig_rel_max', 'subspace_sin', 'sin per component'))
    for tag in sorted({k.rsplit('.', 1)[0] for k in R if k.endswith('.values')}):
        if tag == ref:
            continue
        rel, sin, sub = _accuracy(R[tag + '.vectors'], R[tag + '.values'], R[ref + '.vectors'], R[ref + '.values'])
        print('%-22s %12.2e %12.2e  %s' % (tag, rel.max(), sub, ' '.join('%.1e' % x for x in sin)))
        rows.append(dict(result=tag, eig_rel=[float(x) for x in rel], sin=[float(x) for x in sin], subspace_sin=sub))
    json.dump(rows, open(os.path.join(a.work, 'compare.json'), 'w'), indent=1)


def scale(a):
    """Randomized method on subsets: the first n' individuals of a random order, the first m'
    SNPs; time, blocks, passes and accuracy against the exact result on the same subset when
    min(n', m') is small enough (--exact-max)."""
    pca = _falconer()
    P = json.load(open(os.path.join(a.work, 'prep.json')))
    packed = np.load(os.path.join(a.work, 'geno.npy'))
    n, m = P['n'], P['m']
    order = np.random.default_rng(1).permutation(n)
    pca.pca((packed[:64], n), 2, 'randomized', n_threads=1)
    rows = []
    sizes = [(int(n * f), m) for f in (0.25, 0.5, 1.0)] + [(n, int(m * f)) for f in (0.25, 0.5)]
    for nn, mm in sizes:
        ind = np.sort(order[:nn])
        g = (np.ascontiguousarray(packed[:mm]), n)
        t0 = time.time()
        r = pca.pca(g, a.k, 'randomized', individuals=ind, tol=a.tol, n_threads=a.threads)
        sec = time.time() - t0
        row = dict(n=nn, m=mm, seconds=sec, setup=r.timing['setup'], blocks=r.diagnostics['blocks'],
                   passes=r.diagnostics['passes'], residual=r.diagnostics['residual'])
        if min(nn, mm) <= a.exact_max:
            t0 = time.time()
            e = pca.pca(g, a.k, 'exact', individuals=ind, n_threads=a.threads)
            row['exact_seconds'] = time.time() - t0
            rel, sin, sub = _accuracy(r.vectors, r.values, e.vectors, e.values)
            row.update(eig_rel=float(rel.max()), sin_max=float(sin.max()), subspace_sin=sub)
        rows.append(row)
        print(' '.join('%s=%s' % (k, ('%.3g' % v) if isinstance(v, float) else v) for k, v in row.items()), flush=True)
    json.dump(rows, open(os.path.join(a.work, 'scale_t%d.json' % a.threads), 'w'), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['prep', 'psgs', 'falconer', 'compare', 'scale'])
    p.add_argument('--work', required=True)
    p.add_argument('--n', type=int, default=20000)
    p.add_argument('--m', type=int, default=50000)
    p.add_argument('--chrom', type=int, default=10)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--methods', default='exact,randomized')
    p.add_argument('--tol', type=float, default=1e-4)
    p.add_argument('--max-iter', type=int, default=50)
    p.add_argument('--ref', default='falconer.exact', help='compare: the reference result')
    p.add_argument('--exact-max', type=int, default=0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=7)
    a = p.parse_args()
    if a.step in ('prep', 'psgs'):
        _psgs()
    dict(prep=prep, psgs=run_psgs, falconer=run_falconer, compare=compare, scale=scale)[a.step](a)


if __name__ == '__main__':
    main()
