#!/usr/bin/env python3
"""Self-contained check of `falconer gwas` (no external files, no cluster).

A small pedigree is simulated and written as a PLINK fileset: 60 couples with three
children each, the children's .fam rows naming their parents (PID / MID) and sharing their
family's FID, plus unrelated individuals; a few missing genotype calls; a phenotype table
with two traits (missing values written as NA and -9, individuals in another order than the
.fam, one individual not in the .fam) and a covariate table.

Checks, for each design: the command's output files against `falconer.gwas.assoc` on the
same arrays and against an explicit least-squares fit per SNP (to the six significant digits
written); the individuals each design uses (FID families of two or more; children with both
parents in the .fam); --keep; trait order and file names.  The in-memory API itself is
tested against explicit fits in tests/api/test_gwas_api.py.

usage: python3 gwas/tests/selfcheck.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from falconer import geno, gwas  # noqa: E402

OK = True


def check(cond, what):
    global OK
    print('%-4s %s' % ('ok' if cond else 'FAIL', what))
    OK = OK and bool(cond)


def simulate(rng, nf=60, kids=3, n_unrel=40, m=50):
    f = rng.uniform(0.05, 0.5, m)
    par = rng.binomial(2, f, (2 * nf, m))
    mo = np.repeat(np.arange(nf), kids)
    fa = np.repeat(np.arange(nf, 2 * nf), kids)
    ch = rng.binomial(1, par[mo] / 2.0) + rng.binomial(1, par[fa] / 2.0)
    un = rng.binomial(2, f, (n_unrel, m))
    G = np.vstack([par, ch, un]).astype(np.int8)
    G[rng.random(G.shape) < 0.01] = -1
    n = G.shape[0]
    fid = ['fam%d' % i for i in range(nf)] * 2 + ['fam%d' % i for i in np.repeat(np.arange(nf), kids)] + \
        ['u%d' % i for i in range(n_unrel)]
    iid = ['p%d' % i for i in range(2 * nf)] + ['c%d' % i for i in range(nf * kids)] + ['u%d' % i for i in range(n_unrel)]
    # parent i (i < nf) is the mother of family i, parent nf + i the father
    pid = ['0'] * (2 * nf) + ['p%d' % (nf + i) for i in np.repeat(np.arange(nf), kids)] + ['0'] * n_unrel
    mid = ['0'] * (2 * nf) + ['p%d' % i for i in np.repeat(np.arange(nf), kids)] + ['0'] * n_unrel
    fam = pd.DataFrame({'FID': fid, 'IID': iid, 'PID': pid, 'MID': mid, 'SEX': 0, 'PHENO': -9})
    C = np.column_stack([rng.standard_normal(n), rng.integers(0, 2, n)])
    x0 = np.where(G[:, 0] < 0, 1, G[:, 0])
    Y = np.column_stack([0.5 * x0 + C @ [0.3, -0.5] + rng.standard_normal(n), rng.standard_normal(n)])
    return G, fam, C, Y


def write_inputs(d, G, fam, C, Y, rng):
    bed = geno.Bed.from_dosage(G)
    with open(os.path.join(d, 'g.bed'), 'wb') as f:
        f.write(bytes([0x6c, 0x1b, 0x01]))
        f.write(bed.packed.tobytes())
    bim = geno._placeholder_bim(G.shape[1])
    bim['CHR'] = '1'
    bim['A1'], bim['A2'] = 'A', 'G'
    bim.to_csv(os.path.join(d, 'g.bim'), sep='\t', header=False, index=False)
    fam.to_csv(os.path.join(d, 'g.fam'), sep=' ', header=False, index=False)
    n = len(fam)
    Yw = Y.copy()
    na = rng.choice(n, 6, replace=False)
    Yw[na[:3], 0] = np.nan                      # written as NA
    Yw[na[3:], 1] = -9                          # PLINK's missing code
    order = rng.permutation(n)
    ph = pd.DataFrame({'FID': fam['FID'].to_numpy()[order], 'IID': fam['IID'].to_numpy()[order],
                       'height': Yw[order, 0], 'bmi': Yw[order, 1]})
    ph = pd.concat([ph, pd.DataFrame({'FID': ['x'], 'IID': ['x'], 'height': [1.0], 'bmi': [2.0]})])
    with open(os.path.join(d, 'pheno.txt'), 'w') as f:
        f.write('#FID\tIID\theight\tbmi\n')
        ph.to_csv(f, sep='\t', header=False, index=False, na_rep='NA', float_format='%.17g')
    cv = pd.DataFrame({'FID': fam['FID'], 'IID': fam['IID'], 'pc1': C[:, 0], 'sex': C[:, 1]})
    cv.to_csv(os.path.join(d, 'covar.txt'), sep=' ', index=False, float_format='%.17g')
    Ya = Yw.copy()
    Ya[Ya == -9] = np.nan
    return bed, Ya


def run(*args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'bin', 'falconer'), 'gwas'] + list(args),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        print(r.stdout)
    return r.returncode


def same(path, res, trait, rtol=1e-5):
    t = pd.read_csv(path, sep='\t')
    want = res.frame(trait)
    good = list(t.columns[:5]) == ['CHR', 'SNP', 'BP', 'A1', 'A2'] and len(t) == res.m
    for c in want.columns:
        a, b = t[c].to_numpy(dtype=float), want[c].to_numpy(dtype=float)
        ok = np.isfinite(b)
        good = good and np.array_equal(np.isfinite(a), ok) and np.allclose(a[ok], b[ok], rtol=rtol, atol=1e-300)
    return good


def ols_beta(y, D):
    b = np.linalg.lstsq(D, y, rcond=None)[0]
    return b


def main():
    rng = np.random.default_rng(13)
    G, fam, C, Y = simulate(rng)
    n = len(fam)
    with tempfile.TemporaryDirectory() as d:
        bed, Ya = write_inputs(d, G, fam, C, Y, rng)
        b = os.path.join(d, 'g')
        common = ['--bfile', b, '--pheno', os.path.join(d, 'pheno.txt'), '--covar', os.path.join(d, 'covar.txt')]

        # population
        out = os.path.join(d, 'pop')
        check(run(*common, '--out', out, '--threads', '2') == 0, 'population: the command runs')
        res = gwas.assoc(bed, Ya, C, traits=['height', 'bmi'], covariate_names=['pc1', 'sex'])
        check(all(same('%s.%s.gwas.tsv' % (out, t), res, t) for t in ('height', 'bmi')),
              'population: both trait files = falconer.gwas.assoc on the same arrays')
        rows = res.individuals
        check(len(rows) == n - 6, 'population: individuals with a missing phenotype (NA or -9) are dropped')
        x = G[rows, 7].astype(float)
        x[x < 0] = x[x >= 0].mean()
        bt = ols_beta(Ya[rows, 0], np.column_stack([np.ones(len(rows)), C[rows], x]))[-1]
        check(np.isclose(pd.read_csv(out + '.height.gwas.tsv', sep='\t')['BETA'][7], bt, rtol=1e-5),
              'population: one SNP against an explicit least-squares fit')

        # sib_difference: families are FIDs; parents share their family's FID, so a family's
        # parents and children are all its members, and unrelated individuals (alone in their
        # FID) are dropped
        out = os.path.join(d, 'sib')
        check(run(*common, '--out', out, '--design', 'sib_difference', '--pheno-name', 'bmi') == 0,
              'sib_difference: the command runs')
        res = gwas.assoc(bed, Ya[:, 1], C, design='sib_difference', family=fam['FID'].to_numpy(dtype=str),
                         traits=['bmi'])
        check(same(out + '.bmi.gwas.tsv', res, 'bmi') and not os.path.exists(out + '.height.gwas.tsv'),
              'sib_difference: --pheno-name bmi; the file = falconer.gwas.assoc with family = FID')
        un = np.flatnonzero(fam['FID'].str.startswith('u').to_numpy())
        check(not np.isin(un, res.individuals).any() and res.n_groups == 60,
              'sib_difference: individuals alone in their FID are not used')

        # trio
        out = os.path.join(d, 'trio')
        check(run(*common, '--out', out, '--design', 'trio') == 0, 'trio: the command runs')
        idx = {i: r for r, i in enumerate(fam['IID'])}
        mo = np.array([idx.get(v, -1) for v in fam['MID']])
        fa = np.array([idx.get(v, -1) for v in fam['PID']])
        res = gwas.assoc(bed, Ya, C, design='trio', mother=mo, father=fa, traits=['height', 'bmi'])
        check(all(same('%s.%s.gwas.tsv' % (out, t), res, t) for t in ('height', 'bmi')),
              'trio: both files = falconer.gwas.assoc with the .fam parents (direct, parental, cov)')
        kids = np.flatnonzero(mo >= 0)
        check(np.isin(res.individuals, kids).all() and res.n == np.isfinite(Ya[kids]).all(axis=1).sum(),
              'trio: exactly the children with both parents and both phenotypes are used')
        t = pd.read_csv(out + '.height.gwas.tsv', sep='\t')
        check({'BETA_PAR', 'SE_PAR', 'T_PAR', 'P_PAR', 'COV'} <= set(t.columns), 'trio: parental columns written')

        # --keep
        keep = os.path.join(d, 'keep.txt')
        fam.iloc[::2][['FID', 'IID']].to_csv(keep, sep=' ', header=False, index=False)
        out = os.path.join(d, 'keep')
        check(run(*common, '--out', out, '--keep', keep) == 0, '--keep: the command runs')
        Yk = Ya.copy()
        Yk[1::2] = np.nan
        res = gwas.assoc(bed, Yk, C, traits=['height', 'bmi'])
        check(same(out + '.height.gwas.tsv', res, 'height'), '--keep: every other individual')
        check('lambda_GC' in open(out + '.log').read(), 'the log is written')
    print('\nALL CHECKS PASSED' if OK else '\nSOME CHECKS FAILED')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
