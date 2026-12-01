#!/usr/bin/env python3
"""Self-contained check of `falconer grm` (no external files, no cluster).

A small panel is simulated and written as a PLINK fileset (two chromosomes, a few missing
calls, a related block of individuals), with a keep list, an extract list, a SNP-class table
and a PLINK 2 .afreq file.  Checks: the command's files (GCTA and MPH formats) against
`falconer.grm.build` on the same arrays, for one GRM, --missing pairwise, --partition,
--maf-bins, --loco, --keep / --remove / --extract / --chr / --maf and --read-freq; that
`falconer greml` fits the written --grm_list; and, when GCTA is found (environment variable
GCTA, or gcta64 on the PATH), the --missing pairwise GRM against `gcta64 --make-grm`.
On a second, family fileset (parents in the .fam PAT / MAT columns): --rdr against
`falconer.grm.rdr`, --dgrm (both methods, --dgrm-chrom-per-snp) against `falconer.grm.dgrm`,
falconer greml fitting the GRM + DGRM list, and, when the authors' makeDGRM is found
(environment variable MAKEDGRM), its GRM and DGRM files against --dgrm.  The
in-memory API itself is tested against explicit computations in tests/api/test_grm_api.py.

usage: python3 greml/tests/grm_selfcheck.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from falconer import geno, grm  # noqa: E402
from falconer._tools import import_tool  # noqa: E402

OK = True


def check(cond, what):
    global OK
    print('%-4s %s' % ('ok' if cond else 'FAIL', what))
    OK = OK and bool(cond)


def falconer(*args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'bin', 'falconer')] + [str(a) for a in args],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        raise SystemExit('FAILED: falconer %s' % ' '.join(map(str, args)))
    return r.stdout


def simulate(work, rng, n=300, m=1200):
    f = rng.uniform(0.005, 0.5, m)
    G = rng.binomial(2, f, (n, m)).astype(np.float64)
    G[250:270] = G[200:220]                              # a related block
    G[rng.random((n, m)) < 0.01] = np.nan
    bim = pd.DataFrame({'CHR': np.repeat(['1', '2'], [700, 500]), 'SNP': ['rs%d' % j for j in range(m)],
                        'CM': 0.0, 'BP': np.r_[np.arange(700), np.arange(500)] * 1000 + 1,
                        'A1': rng.choice(['A', 'G'], m), 'A2': 'C'})
    fam = pd.DataFrame({'FID': ['F%d' % (i // 3) for i in range(n)], 'IID': ['I%d' % i for i in range(n)],
                        'PID': '0', 'MID': '0', 'SEX': 0, 'PHENO': -9})
    b = geno.Bed.from_dosage(G, bim=bim, fam=fam)
    pfx = os.path.join(work, 'sim')
    with open(pfx + '.bed', 'wb') as o:
        o.write(b'\x6c\x1b\x01' + b.packed.tobytes())
    bim.to_csv(pfx + '.bim', sep='\t', header=False, index=False)
    fam.to_csv(pfx + '.fam', sep=' ', header=False, index=False)
    return pfx, G, bim, fam


def family(work, rng, couples=60, kids=2, m=800):
    """Founder couples and their children on four chromosomes; .fam PAT / MAT filled."""
    f = rng.uniform(0.05, 0.5, m)
    P = rng.binomial(2, f, (2 * couples, m)).astype(np.float64)
    mo = np.repeat(np.arange(couples), kids)
    fa = mo + couples
    C = (rng.binomial(1, P[mo] / 2) + rng.binomial(1, P[fa] / 2)).astype(np.float64)
    G = np.vstack([P, C])
    G[rng.random(G.shape) < 0.01] = np.nan
    n = len(G)
    chrom = np.repeat(['1', '2', '3', '4'], m // 4)
    bim = pd.DataFrame({'CHR': chrom, 'SNP': ['fs%d' % j for j in range(m)], 'CM': 0.0,
                        'BP': np.tile(np.arange(m // 4), 4) * 1000 + 1, 'A1': 'A', 'A2': 'G'})
    fid = ['fam%d' % (i % couples) for i in range(2 * couples)] + ['fam%d' % k for k in mo]
    iid = ['p%d' % i for i in range(2 * couples)] + ['c%d' % i for i in range(len(mo))]
    pat = ['0'] * (2 * couples) + ['p%d' % k for k in fa]
    mat = ['0'] * (2 * couples) + ['p%d' % k for k in mo]
    fam = pd.DataFrame({'FID': fid, 'IID': iid, 'PID': pat, 'MID': mat, 'SEX': 0, 'PHENO': -9})
    b = geno.Bed.from_dosage(G, bim=bim, fam=fam)
    pfx = os.path.join(work, 'fam')
    with open(pfx + '.bed', 'wb') as o:
        o.write(b'\x6c\x1b\x01' + b.packed.tobytes())
    bim.to_csv(pfx + '.bim', sep='\t', header=False, index=False)
    fam.to_csv(pfx + '.fam', sep=' ', header=False, index=False)
    mo_idx = np.r_[np.full(2 * couples, -1), mo].astype(np.int64)
    fa_idx = np.r_[np.full(2 * couples, -1), fa].astype(np.int64)
    return pfx, G, chrom, iid, mo_idx, fa_idx


def read(prefix, ids, fmt):
    GRMSet = import_tool('fastgreml', 'grm').GRMSet
    S = GRMSet([prefix], ids, 1, log=lambda *a: None)
    return S, (S.G[0] / S.wt[0]).astype(np.float64)


def packed(S, k=0):
    return S.G[k].astype(np.float64) / S.wt[k]


def main():
    rng = np.random.default_rng(8)
    work = tempfile.mkdtemp(prefix='falconer_grm_')
    try:
        pfx, G, bim, fam = simulate(work, rng)
        ids = list(fam.IID)
        out = os.path.join(work, 'out')

        falconer('grm', '--bfile', pfx, '--out', out + '/one', '--threads', 2)
        S0 = grm.build(G)
        _, K = read(out + '/one', ids, 'gcta')
        check(np.abs(K - packed(S0)).max() < 1e-6, 'one GRM (GCTA format) = falconer.grm.build')
        N = np.fromfile(out + '/one.grm.N.bin', dtype=np.float32)
        check(np.all(N == S0.wt[0]), '--missing mean: .grm.N.bin holds the SNP count for every pair')
        with open(out + '/one.grm.id') as f:
            check(f.readline().split() == ['F0', 'I0'], '.grm.id: FID IID from the .fam')

        falconer('grm', '--bfile', pfx, '--out', out + '/pair', '--missing', 'pairwise', '--format', 'mph')
        S1 = grm.build(G, missing='pairwise')
        R, K = read(out + '/pair', ids, 'mph')
        check(np.abs(K - packed(S1)).max() < 1e-6 and R.wt[0] == S1.wt[0] and R.wt_given,
              '--missing pairwise, MPH format (SNP count kept)')

        lab = np.where(np.arange(G.shape[1]) % 3 == 0, 'odd', np.where(np.arange(G.shape[1]) % 3 == 1, 'even', ''))
        pd.DataFrame({'SNP': bim.SNP[lab != ''], 'CLASS': lab[lab != '']}).to_csv(
            os.path.join(work, 'classes.txt'), sep=' ', index=False)
        falconer('grm', '--bfile', pfx, '--out', out + '/part', '--partition', os.path.join(work, 'classes.txt'),
                 '--format', 'mph')
        S2 = grm.build(G, classes=lab, class_names=['even', 'odd'])
        okp = True
        for k, c in enumerate(['even', 'odd']):
            R, K = read(out + '/part.' + c, ids, 'mph')
            okp &= np.abs(K - packed(S2, k)).max() < 1e-6 and R.wt[0] == S2.wt[k]
        lst = open(out + '/part.grm_list.txt').read().split()
        check(okp and lst == [out + '/part.even', out + '/part.odd'], '--partition: one GRM per class, grm_list')

        falconer('grm', '--bfile', pfx, '--out', out + '/maf', '--maf-bins', '0.01,0.05')
        p = np.nanmean(G, axis=0) / 2
        maf = np.minimum(p, 1 - p)
        cls = np.array(['maf_0_0p01', 'maf_0p01_0p05', 'maf_0p05_0p5'])[np.digitize(maf, [0.01, 0.05])]
        S3 = grm.build(G, classes=np.where(maf > 0, cls, ''))
        okm = True
        for k, c in enumerate(S3.names):
            okm &= np.abs(read(out + '/maf.' + c, ids, 'gcta')[1] - packed(S3, k)).max() < 1e-6
        check(okm and len(S3.names) == 3, '--maf-bins: %s' % ', '.join(S3.names))

        falconer('grm', '--bfile', pfx, '--out', out + '/loco', '--loco', '--format', 'mph')
        okl = True
        for c in ('1', '2'):
            Sc = grm.build(G, classes=(bim.CHR != c).to_numpy())
            okl &= np.abs(read(out + '/loco.loco' + c, ids, 'mph')[1] - packed(Sc)).max() < 1e-6
        check(okl and os.path.exists(out + '/loco.loco1.grm_list.txt'), '--loco: one GRM per chromosome left out')

        keep = fam.iloc[::2]
        keep[['FID', 'IID']].to_csv(os.path.join(work, 'keep.txt'), sep=' ', header=False, index=False)
        fam.iloc[:10][['FID', 'IID']].to_csv(os.path.join(work, 'remove.txt'), sep=' ', header=False, index=False)
        bim.SNP[::2].to_csv(os.path.join(work, 'extract.txt'), header=False, index=False)
        falconer('grm', '--bfile', pfx, '--out', out + '/sub', '--keep', os.path.join(work, 'keep.txt'),
                 '--remove', os.path.join(work, 'remove.txt'), '--extract', os.path.join(work, 'extract.txt'),
                 '--chr', '2', '--maf', '0.02')
        rows = np.arange(10, G.shape[0], 2)
        rows = rows[rows % 2 == 0]
        pr = np.nanmean(G[rows], axis=0) / 2
        sel = (np.arange(G.shape[1]) % 2 == 0) & (bim.CHR == '2').to_numpy() & (np.minimum(pr, 1 - pr) >= 0.02)
        S4 = grm.build(G, classes=sel, rows=rows)
        ids4 = [ids[i] for i in rows]
        ok4 = np.abs(read(out + '/sub', ids4, 'gcta')[1] - packed(S4)).max() < 1e-6
        snps = pd.read_csv(out + '/sub.grm.snps.tsv', sep='\t')
        check(ok4 and len(snps) == sel.sum(), '--keep --remove --extract --chr --maf (%d individuals, %d SNPs)'
              % (len(rows), sel.sum()))

        fr = rng.uniform(0.05, 0.95, G.shape[1])
        flip = np.arange(G.shape[1]) % 4 == 0                       # file counts the other allele
        af = pd.DataFrame({'#CHROM': bim.CHR, 'ID': bim.SNP, 'REF': np.where(flip, bim.A1, bim.A2),
                           'ALT': np.where(flip, bim.A2, bim.A1), 'ALT_FREQS': np.where(flip, 1 - fr, fr),
                           'OBS_CT': 600})
        af = af[np.arange(len(af)) != 5]                            # one SNP without a frequency
        af.to_csv(os.path.join(work, 'f.afreq'), sep='\t', index=False)
        falconer('grm', '--bfile', pfx, '--out', out + '/frq', '--read-freq', os.path.join(work, 'f.afreq'))
        S5 = grm.build(G, freq=fr, classes=np.arange(G.shape[1]) != 5)
        check(np.abs(read(out + '/frq', ids, 'gcta')[1] - packed(S5)).max() < 1e-6,
              '--read-freq (.afreq, alleles aligned to the .bim A1)')

        # falconer greml fits the GRMs written for it
        y = rng.normal(size=len(ids))
        pd.DataFrame({'IID': ids, 'y': y}).to_csv(os.path.join(work, 'phen.csv'), index=False)
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'bin', 'falconer'), 'greml', '--reml', '--grm_list',
                            out + '/part.grm_list.txt', '--phenotype_file', os.path.join(work, 'phen.csv'),
                            '--trait', 'y', '--num_threads', '2', '--output_file', out + '/fit'],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        check(r.returncode == 0 and os.path.exists(out + '/fit.mq.vc.csv'), 'falconer greml reads the --grm_list')

        # RDR and DGRM on a family fileset
        fpfx, FG, fchrom, fiid, mo, fa = family(work, rng)
        falconer('grm', '--bfile', fpfx, '--out', out + '/rdr', '--rdr')
        off = np.flatnonzero(mo >= 0)
        R = grm.rdr(FG, mo, fa)
        lst = open(out + '/rdr.grm_list.txt').read().split()
        okr = lst == [out + '/rdr.' + k for k in ('o', 'p', 'op')]
        for k, nm in enumerate(('o', 'p', 'op')):
            okr &= np.abs(read(out + '/rdr.' + nm, [fiid[i] for i in off], 'gcta')[1] - packed(R, k)).max() < 1e-6
        check(okr, '--rdr: R_oo, R_pp, R_op of the children (parents from the .fam) = falconer.grm.rdr')
        fids = list(fiid)
        for meth in ('between_chroms', 'genome_wide'):
            falconer('grm', '--bfile', fpfx, '--out', out + '/am_' + meth, '--dgrm', meth)
            D = grm.dgrm(FG, method=meth, chrom=fchrom, with_grm=True)
            okd = np.abs(read(out + '/am_' + meth, fids, 'gcta')[1] - packed(D, 0)).max() < 1e-6
            okd &= np.abs(read(out + '/am_' + meth + '.dgrm', fids, 'gcta')[1] - packed(D, 1)).max() < 1e-6
            check(okd, '--dgrm %s: GRM and DGRM = falconer.grm.dgrm' % meth)
        falconer('grm', '--bfile', fpfx, '--out', out + '/am_snp', '--dgrm', '--dgrm-chrom-per-snp')
        D = grm.dgrm(FG, chrom=np.arange(FG.shape[1]))
        check(np.abs(read(out + '/am_snp.dgrm', fids, 'gcta')[1] - packed(D, 0)).max() < 1e-6,
              '--dgrm --dgrm-chrom-per-snp (every SNP its own chromosome)')
        yf = rng.normal(size=len(fids))
        pd.DataFrame({'IID': fids, 'y': yf}).to_csv(os.path.join(work, 'phenf.csv'), index=False)
        r = subprocess.run([sys.executable, os.path.join(ROOT, 'bin', 'falconer'), 'greml', '--reml', '--grm_list',
                            out + '/am_between_chroms.grm_list.txt', '--phenotype_file',
                            os.path.join(work, 'phenf.csv'), '--trait', 'y', '--num_threads', '2',
                            '--output_file', out + '/fitd'],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        check(r.returncode == 0 and os.path.exists(out + '/fitd.mq.vc.csv'),
              'falconer greml fits the GRM + DGRM list (DGREML)')
        mk = os.environ.get('MAKEDGRM')
        if mk:
            subprocess.run([mk, '--bfile', fpfx, '--out', out + '/mk', '--nthreads', '2'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            okm = True
            for a_, b_ in (('/mk.grm.bin', '/am_between_chroms.grm.bin'),
                           ('/mk.gpd.grm.bin', '/am_between_chroms.dgrm.grm.bin')):
                x = np.fromfile(out + a_, dtype=np.float32)
                z = np.fromfile(out + b_, dtype=np.float32)
                okm &= x.shape == z.shape and np.abs(x - z).max() < 1e-6
            check(okm, 'makeDGRM GRM and DGRM = falconer grm --dgrm (%s)' % mk)
        else:
            print('skip makeDGRM comparison (set MAKEDGRM=/path/to/makeDGRM)')

        gcta = os.environ.get('GCTA') or shutil.which('gcta64')
        if gcta:
            subprocess.run([gcta, '--bfile', pfx, '--make-grm', '--out', out + '/gcta', '--thread-num', '2'],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            falconer('grm', '--bfile', pfx, '--out', out + '/pairg', '--missing', 'pairwise')
            okg = open(out + '/gcta.grm.id').read() == open(out + '/pairg.grm.id').read()
            for ext in ('.grm.bin', '.grm.N.bin'):
                a = np.fromfile(out + '/gcta' + ext, dtype=np.float32)
                b = np.fromfile(out + '/pairg' + ext, dtype=np.float32)
                okg &= a.shape == b.shape and np.abs(a - b).max() < 1e-6
            check(okg, 'GCTA --make-grm = falconer grm --missing pairwise (%s)' % gcta)
        else:
            print('skip GCTA comparison (set GCTA=/path/to/gcta64)')
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print('\nALL OK' if OK else '\nSOME CHECKS FAILED')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
