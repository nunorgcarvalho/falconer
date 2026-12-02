#!/usr/bin/env python3
"""Self-contained check of `falconer fam-impute` (no external files, no cluster).

Simulated families are written as a PLINK fileset in which only the children (and, in some
families, one parent) are genotyped: 25 sibships of three whose parents are named in the .fam but
not genotyped, 15 children with one genotyped parent, and 20 unrelated people; two chromosomes,
a few missing calls.

Checks: the command's fam_impute.v1 fileset against `falconer.fam_impute.impute` on the same
arrays (values, sources, manifest); the pedigree from the .fam, from a --pedigree table and from a
--pairs table; --pfile against --bfile; the uint16 fixed-point file; --pgen against the v1 file
(the .pgen holds the mean-parent dosage, so its values times 2 equal the v1 sums to 6.1e-5);
--targets, --chrom, --freq, --pcs with the pc mean, --betas (genetic values equal the sums times
the effects) and --gv-only; --sidecars-only; the `fam_impute` spelling and --list-methods.

usage: python3 fam_impute/tests/selfcheck.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from falconer import geno, fam_impute as fi  # noqa: E402

OK = True


def check(cond, what):
    global OK
    print('%-4s %s' % ('ok' if cond else 'FAIL', what))
    OK = OK and bool(cond)


def simulate(rng, m=60, n_sib=25, n_one=15, n_un=20):
    f = rng.uniform(0.1, 0.5, m)
    rows, fid, iid, pid, mid, sex = [], [], [], [], [], []

    def child(par_m, par_f):
        return rng.binomial(1, par_m / 2.0) + rng.binomial(1, par_f / 2.0)
    for i in range(n_sib):
        pm, pf = rng.binomial(2, f), rng.binomial(2, f)
        for k in range(3):
            rows.append(child(pm, pf))
            fid.append('s%d' % i), iid.append('s%dc%d' % (i, k))
            pid.append('s%dF' % i), mid.append('s%dM' % i), sex.append(1 + k % 2)
    for i in range(n_one):
        pm, pf = rng.binomial(2, f), rng.binomial(2, f)
        rows += [pf, child(pm, pf)]
        fid += ['o%d' % i] * 2
        iid += ['o%dF' % i, 'o%dc' % i]
        pid += ['0', 'o%dF' % i]
        mid += ['0', 'o%dM' % i]
        sex += [1, 2]
    for i in range(n_un):
        rows.append(rng.binomial(2, f))
        fid.append('u%d' % i), iid.append('u%d' % i), pid.append('0'), mid.append('0'), sex.append(1)
    G = np.array(rows, dtype=np.int8)
    G[rng.random(G.shape) < 0.01] = -1
    fam = pd.DataFrame({'FID': fid, 'IID': iid, 'PID': pid, 'MID': mid, 'SEX': sex, 'PHENO': -9})
    bim = geno._placeholder_bim(m)
    bim['CHR'] = ['1'] * (m // 2) + ['2'] * (m - m // 2)
    bim['A1'], bim['A2'] = 'A', 'G'
    return G, fam, bim, f


def write_bfile(d, G, fam, bim):
    b = geno.Bed.from_dosage(G)
    with open(os.path.join(d, 'g.bed'), 'wb') as fh:
        fh.write(bytes([0x6c, 0x1b, 0x01]))
        fh.write(b.packed.tobytes())
    bim.to_csv(os.path.join(d, 'g.bim'), sep='\t', header=False, index=False)
    fam.to_csv(os.path.join(d, 'g.fam'), sep=' ', header=False, index=False)


def write_pfile(d, G, fam, bim):
    import pgenlib
    n, m = G.shape
    w = pgenlib.PgenWriter(os.path.join(d, 'p.pgen').encode(), n, m, False, 2, False, True)
    for j in range(m):
        w.append_dosages(np.where(G[:, j] < 0, -9, G[:, j]).astype(np.float32))
    w.close()
    pd.DataFrame({'#CHROM': bim['CHR'], 'POS': bim['BP'], 'ID': bim['SNP'], 'REF': bim['A2'],
                  'ALT': bim['A1']}).to_csv(os.path.join(d, 'p.pvar'), sep='\t', index=False)
    pd.DataFrame({'#FID': fam['FID'], 'IID': fam['IID'], 'PAT': fam['PID'], 'MAT': fam['MID'],
                  'SEX': fam['SEX']}).to_csv(os.path.join(d, 'p.psam'), sep='\t', index=False)


def run(*args, cmd='fam-impute'):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'bin', 'falconer'), cmd] + list(args),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        print(r.stdout[-3000:])
    return r.returncode, r.stdout


def load(prefix):
    return np.load(prefix + '.par_sum.npy'), pd.read_csv(prefix + '.probands.tsv', sep='\t', dtype=str)


def main():
    rng = np.random.default_rng(29)
    G, fam, bim, f = simulate(rng)
    n, m = G.shape
    with tempfile.TemporaryDirectory() as d:
        P = lambda s: os.path.join(d, s)    # noqa: E731
        write_bfile(d, G, fam, bim)
        write_pfile(d, G, fam, bim)
        b = P('g')
        bed = geno.Bed(b)
        graph = fi.FamilyGraph.from_table(fam, fam)
        methods = ['glaive', 'lin_FS', 'uaf_pop']

        # 1. the command against the API; the .fam pedigree
        rc, _ = run('--bfile', b, '--method', *methods, '--out', P('a'), '--threads', '2')
        check(rc == 0, 'the command runs')
        want = fi.impute(bed, graph, methods)
        V, pr = load(P('a'))
        check(V.shape == (m, want.n_targets) and np.array_equal(V.T, np.asarray(want.target_par_sum), equal_nan=True),
              'v1 par_sum = fi.impute on the same arrays (cascade glaive, lin_FS, uaf_pop)')
        check(list(pr['source']) == list(want.source) and len(pr) == want.n,
              'v1 sources and probands = the API (%d probands, sources %s)' % (want.n, sorted(set(pr['source']))))
        man = json.load(open(P('a.json')))
        check(man['format'] == 'fam_impute.v1' and man['n_snps'] == m and man['source_bim_sha1'],
              'the manifest is fam_impute.v1 with the .bim digest')

        # 2. pedigree table and pair table
        ped = fam.rename(columns={'PID': 'FATHER_ID', 'MID': 'MOTHER_ID'})
        ped.to_csv(P('ped.txt'), sep='\t', index=False)
        rc, _ = run('--bfile', b, '--pedigree', P('ped.txt'), '--method', *methods, '--out', P('b'))
        V2, _ = load(P('b'))
        check(rc == 0 and np.array_equal(V, V2, equal_nan=True), '--pedigree table (header) = the .fam pedigree')
        fam.to_csv(P('ped2.txt'), sep=' ', header=False, index=False)
        rc, _ = run('--bfile', b, '--pedigree', P('ped2.txt'), '--method', *methods, '--out', P('b2'))
        V2, _ = load(P('b2'))
        check(rc == 0 and np.array_equal(V, V2, equal_nan=True), '--pedigree headerless PED = the .fam pedigree')
        sib = fam[fam['IID'].str.contains('c') & fam['FID'].str.startswith('s')]
        pairs = [(sib['IID'].iloc[3 * i], sib['IID'].iloc[3 * i + k], 'FS') for i in range(25) for k in (1, 2)]
        pd.DataFrame(pairs, columns=['IID1', 'IID2', 'KIND']).to_csv(P('pairs.txt'), sep='\t', index=False)
        rc, _ = run('--bfile', b, '--pairs', P('pairs.txt'), '--method', 'lin_FS', 'uaf_pop', '--out', P('pairs'))
        _, prp = load(P('pairs'))
        check(rc == 0 and len(prp) > 0 and (prp['source'].str.startswith('lin_FS')).any(),
              '--pairs table: runs and lin_FS serves the sibs')

        # 3. pfile, uint16, pgen
        rc, _ = run('--pfile', P('p'), '--method', *methods, '--out', P('pf'))
        V2, _ = load(P('pf'))
        check(rc == 0 and np.allclose(V, V2, atol=1e-6, equal_nan=True), '--pfile = --bfile')
        rc, _ = run('--bfile', b, '--method', *methods, '--dtype', 'uint16', '--pgen', '--out', P('u'))
        U, _ = load(P('u'))
        dec = fi.decode_u16(U)
        check(rc == 0 and U.dtype == np.uint16 and np.array_equal(np.isnan(dec), np.isnan(V)) and
              np.nanmax(np.abs(dec - V)) < 6.2e-5, 'uint16 v1 = float32 v1 to the fixed-point step')
        from falconer.fam_impute._pgen import read_pgen_dosages
        D = read_pgen_dosages(P('u'))
        tg = pr['target'].astype(int).to_numpy()
        want_s = dec[:, tg]
        ok_nan = np.array_equal(np.isnan(D), np.isnan(want_s))
        err = np.nanmax(np.abs(2 * D - want_s))
        check(rc == 0 and D.shape == (m, len(pr)) and ok_nan and err < 6.2e-5,
              'v1 sums = 2 x .pgen dosages per proband (max difference %.1e)' % err)
        psam = pd.read_csv(P('u.psam'), sep='\t', dtype=str)
        pvar = pd.read_csv(P('u.pvar'), sep='\t', dtype=str)
        check(list(psam['IID']) == list(pr['IID']) and list(pvar['ID']) == list(bim['SNP']) and
              list(pvar['ALT']) == list(bim['A1']), '.psam samples = probands.tsv; .pvar = the .bim (ALT = A1)')

        # 4. targets, chromosome, frequencies, PCs
        keep = pr[['FID', 'IID']].iloc[::2]
        keep.to_csv(P('t.txt'), sep=' ', header=False, index=False)
        rc, _ = run('--bfile', b, '--method', 'uaf_pop', '--targets', P('t.txt'), '--out', P('tg'))
        _, ptg = load(P('tg'))
        check(rc == 0 and list(ptg['IID']) == sorted(keep['IID'], key=list(fam['IID']).index),
              '--targets: exactly the listed probands')
        rc, _ = run('--bfile', b, '--method', 'uaf_pop', '--chrom', '2', '--out', P('ch'))
        Vc, _ = load(P('ch'))
        want = fi.impute(bed, graph, 'uaf_pop', sites=np.arange(m // 2, m))
        check(rc == 0 and Vc.shape[0] == m - m // 2 and np.allclose(Vc.T, np.asarray(want.target_par_sum), equal_nan=True),
              '--chrom 2: the SNPs of chromosome 2 only')
        pd.DataFrame({'SNP': bim['SNP'], 'FREQ': f}).to_csv(P('freq.txt'), sep='\t', index=False)
        rc, _ = run('--bfile', b, '--method', 'uaf_pop', '--freq', P('freq.txt'), '--out', P('fq'))
        Vf, _ = load(P('fq'))
        want = fi.impute(bed, graph, 'uaf_pop', freq=f)
        check(rc == 0 and np.allclose(Vf.T, np.asarray(want.target_par_sum), equal_nan=True) and
              json.load(open(P('fq.json')))['mean_model']['kind'] == 'given', '--freq: the given mean')
        pcs = rng.standard_normal((n, 3))
        pd.concat([fam[['FID', 'IID']], pd.DataFrame(pcs, columns=['PC1', 'PC2', 'PC3'])], axis=1).to_csv(
            P('pcs.txt'), sep='\t', index=False)
        rc, _ = run('--bfile', b, '--method', 'uaf_pc', '--pcs', P('pcs.txt'), '--out', P('pc'))
        Vp, _ = load(P('pc'))
        want = fi.impute(bed, graph, 'uaf_pc', pcs=pcs)
        check(rc == 0 and np.allclose(Vp.T, np.asarray(want.target_par_sum), equal_nan=True) and
              json.load(open(P('pc.json')))['mean_model']['kind'] == 'pc', '--pcs: the PC mean (uaf_pc)')

        # 5. genetic values
        beta = rng.standard_normal((m, 2))
        bt = pd.DataFrame({'SNP': bim['SNP'], 'A1': bim['A1'], 'h': beta[:, 0], 'bmi': beta[:, 1]})
        bt.to_csv(P('betas.txt'), sep='\t', index=False)
        rc, _ = run('--bfile', b, '--method', *methods, '--betas', P('betas.txt'), '--out', P('gv'))
        gv = pd.read_csv(P('gv.gv.tsv'), sep='\t')
        S = np.nan_to_num(V.T[tg])             # probands x SNPs
        check(rc == 0 and np.allclose(gv[['h', 'bmi']].to_numpy(), S @ beta, atol=1e-3) and
              list(gv['IID']) == list(pr['IID']), '--betas: genetic values = imputed sums x effects')
        flip = bt.copy()
        flip['A1'] = bim['A2']
        flip[['h', 'bmi']] *= -1
        flip.to_csv(P('betas2.txt'), sep='\t', index=False)
        rc, _ = run('--bfile', b, '--method', *methods, '--betas', P('betas2.txt'), '--gv-only', '--out', P('gv2'))
        gv2 = pd.read_csv(P('gv2.gv.tsv'), sep='\t')
        check(rc == 0 and np.allclose(gv2[['h', 'bmi']], gv[['h', 'bmi']], atol=1e-5) and not os.path.exists(P('gv2.par_sum.npy')),
              '--betas with swapped alleles and --gv-only: the same values, no .par_sum.npy')

        # 6. plan only, spelling, registry
        rc, _ = run('--bfile', b, '--method', 'lin_FS', '--sidecars-only', '--out', P('sc'))
        sc = pd.read_csv(P('sc.plan.tsv'), sep='\t')
        check(rc == 0 and len(sc) > 0 and sc['theta'].between(0, 1).all() and not os.path.exists(P('sc.par_sum.npy')),
              '--sidecars-only: a plan table with theta in [0, 1], no genotypes')
        rc, out = run('--list-methods', cmd='fam_impute')
        check(rc == 0 and 'glaive' in out and 'best' in out, "`falconer fam_impute` (underscore) and --list-methods")
        rc, out = run('--bfile', b, '--out', P('x'), '--method', 'no_such_method')
        check(rc != 0, 'an unknown method is an error')
    print('\nALL CHECKS PASSED' if OK else '\nSOME CHECKS FAILED')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
