#!/usr/bin/env python3
"""Self-contained check of `falconer pca` (no external files, no cluster).

A structured sample is simulated and written as a PLINK fileset: four Balding-Nichols
demes, a few missing calls, a monomorphic SNP.  Checks, for each method: the command's
.eigenval and .eigenvec against a dense eigendecomposition of K = Z Z' / m (to the eight
significant digits written; eigenvectors up to the sign convention, the entry of largest
magnitude positive), the loadings (--loadings) against Z'U / sqrt(m values), the row order
and identifiers, --keep, and the log.  The in-memory API is tested in
tests/api/test_pca_api.py.

usage: python3 pca/tests/selfcheck.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from falconer import geno  # noqa: E402

OK = True


def check(cond, what):
    global OK
    print('%-4s %s' % ('ok' if cond else 'FAIL', what))
    OK = OK and bool(cond)


def simulate(rng, n=500, m=1200, demes=4, fst=0.03):
    p0 = rng.uniform(0.05, 0.95, m)
    P = rng.beta(p0 * (1 - fst) / fst, (1 - p0) * (1 - fst) / fst, (demes, m))
    G = rng.binomial(2, P[rng.integers(0, demes, n)]).astype(np.int8)
    G[:, 7] = 0
    G[rng.random(G.shape) < 0.01] = -1
    return G


def write_bed(prefix, G):
    n, m = G.shape
    bed = geno.Bed.from_dosage(G)
    with open(prefix + '.bed', 'wb') as f:
        f.write(bytes([0x6c, 0x1b, 0x01]))
        f.write(bed.packed.tobytes())
    pd.DataFrame({'CHR': 1, 'SNP': ['rs%d' % j for j in range(m)], 'CM': 0, 'BP': np.arange(m) * 100 + 1,
                  'A1': 'A', 'A2': 'G'}).to_csv(prefix + '.bim', sep='\t', header=False, index=False)
    fam = pd.DataFrame({'FID': ['f%d' % i for i in range(n)], 'IID': ['i%d' % i for i in range(n)],
                        'PID': 0, 'MID': 0, 'SEX': 0, 'PHENO': -9})
    fam.to_csv(prefix + '.fam', sep=' ', header=False, index=False)
    return fam


def reference(G, k):
    X = G.astype(np.float64)
    X[X < 0] = np.nan
    p = np.nanmean(X, axis=0) / 2
    ok = (p > 0) & (p < 1)
    Z = np.where(ok, (X - 2 * p) / np.sqrt(np.where(ok, 2 * p * (1 - p), 1.0)), 0.0)
    Z[np.isnan(Z)] = 0.0
    mp = int(ok.sum())
    ev, U = np.linalg.eigh(Z @ Z.T / mp)
    ev, U = ev[::-1][:k], U[:, ::-1][:, :k]
    i = np.argmax(np.abs(U), axis=0)
    U = U * np.sign(U[i, np.arange(k)])
    return ev, U, Z.T @ U / np.sqrt(ev * mp)


def run(*args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'bin', 'falconer'), 'pca'] + list(args),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        print(r.stdout)
    return r.returncode


def compare(out, G, k, ids, what, loadings=False):
    ev, U, L = reference(G, k)
    val = np.loadtxt(out + '.eigenval')
    check(np.allclose(val, ev, rtol=1e-7, atol=0), '%s: eigenvalues (%d)' % (what, k))
    vec = pd.read_csv(out + '.eigenvec', sep='\t')
    check(list(vec.columns) == ['#FID', 'IID'] + ['PC%d' % (j + 1) for j in range(k)], '%s: .eigenvec header' % what)
    check(list(vec['IID']) == list(ids), '%s: one row per individual used, in .fam order' % what)
    V = vec[['PC%d' % (j + 1) for j in range(k)]].to_numpy()
    check(np.allclose(V, U, rtol=1e-6, atol=1e-8), '%s: eigenvectors, signs included' % what)
    if loadings:
        var = pd.read_csv(out + '.eigenvec.var', sep='\t')
        check(list(var.columns[:5]) == ['CHR', 'SNP', 'BP', 'A1', 'A2'] and len(var) == G.shape[1],
              '%s: .eigenvec.var columns and rows' % what)
        check(np.allclose(var[['PC%d' % (j + 1) for j in range(k)]].to_numpy(), L, rtol=1e-6, atol=1e-8),
              '%s: loadings' % what)


def main():
    rng = np.random.default_rng(11)
    G = simulate(rng)
    n = G.shape[0]
    with tempfile.TemporaryDirectory() as d:
        pre = os.path.join(d, 'geno')
        fam = write_bed(pre, G)
        out = os.path.join(d, 'ex')
        check(run('--bfile', pre, '--pcs', '5', '--method', 'exact', '--loadings', '--out', out) == 0, 'exact runs')
        compare(out, G, 5, fam['IID'], 'exact', loadings=True)
        out = os.path.join(d, 'rnd')
        check(run('--bfile', pre, '--pcs', '3', '--method', 'randomized', '--tol', '1e-9', '--threads', '2',
                  '--out', out) == 0, 'randomized runs')
        compare(out, G, 3, fam['IID'], 'randomized')
        check(not os.path.exists(out + '.eigenvec.var'), 'randomized: no loadings without --loadings')
        log = open(out + '.log').read()
        check('randomized: block' in log and 'done in' in log, 'randomized: log')
        keep = np.sort(rng.permutation(n)[:300])
        pd.DataFrame({0: fam['FID'][keep], 1: fam['IID'][keep]}).to_csv(os.path.join(d, 'keep.txt'), sep=' ',
                                                                          header=False, index=False)
        out = os.path.join(d, 'keep')
        check(run('--bfile', pre, '--pcs', '4', '--keep', os.path.join(d, 'keep.txt'), '--out', out) == 0,
              '--keep runs')
        compare(out, G[keep], 4, fam['IID'][keep], '--keep (auto: exact)')
    print('\nALL OK' if OK else '\nFAILURES')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
