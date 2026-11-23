#!/usr/bin/env python3
"""Self-contained check of `falconer impute` (no external files): a reference panel and a
separate, larger GWAS sample are simulated from the same haplotype process, GWAS Z-scores
are computed for every SNP, part of the SNPs is hidden, and the command is run on the rest.

Checks: the command against a textbook dense implementation window by window; identical
output for 1 and 2 worker processes and for traits run together or alone; allele flips;
accuracy against the hidden Z-scores and calibration of the predicted r2; the (Z, N) scaling.

usage: python3 sumstats/tests/selfcheck.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from falconer import geno, impute as I  # noqa: E402

OK = True


def check(cond, what):
    global OK
    print('%-78s %s' % (what, 'ok' if cond else 'FAILED'))
    OK &= bool(cond)


def genotypes(rng, n, m, thr):
    H = rng.randn(2, n, m)
    for h in H:
        for j in range(1, m):
            h[:, j] = 0.97 * h[:, j - 1] + np.sqrt(1 - 0.97 ** 2) * h[:, j]
    return (H[0] > thr).astype(float) + (H[1] > thr)


def write_bed(prefix, G, bp, a1, a2):
    n, m = G.shape
    code = np.array([3, 2, 0], dtype=np.uint8)[G.astype(int)]
    pad = np.zeros(((n + 3) // 4 * 4, m), dtype=np.uint8)
    pad[:n] = code
    by = (pad[0::4] | (pad[1::4] << 2) | (pad[2::4] << 4) | (pad[3::4] << 6)).T
    with open(prefix + '.bed', 'wb') as f:
        f.write(bytes([0x6c, 0x1b, 1]))
        f.write(np.ascontiguousarray(by).tobytes())
    with open(prefix + '.bim', 'w') as f:
        for j in range(m):
            f.write('7\trs%d\t0\t%d\t%s\t%s\n' % (j + 1, bp[j], a1[j], a2[j]))
    with open(prefix + '.fam', 'w') as f:
        for i in range(n):
            f.write('f%d i%d 0 0 0 -9\n' % (i, i))


def run(args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'bin', 'falconer'), 'impute'] + args,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    if r.returncode:
        print(r.stdout)
    return r.returncode == 0


def main():
    rng = np.random.RandomState(11)
    m, n_ref, n_gwas = 1500, 300, 4000
    thr = rng.uniform(-0.8, 0.8, m)
    Gr, Gg = genotypes(rng, n_ref, m, thr), genotypes(rng, n_gwas, m, thr)
    bp = 2000000 + np.cumsum(rng.randint(200, 1800, m))                # about 1.5 Mb: several windows
    pairs = [('A', 'G'), ('C', 'T'), ('A', 'C'), ('G', 'T')]
    a1 = np.array([pairs[j % 4][0] for j in range(m)], dtype=object)
    a2 = np.array([pairs[j % 4][1] for j in range(m)], dtype=object)
    Xg = (Gg - Gg.mean(0)) / Gg.std(0)
    Ztrue = np.empty((m, 3))
    for t in range(3):
        b = np.zeros(m)
        b[rng.choice(m, 6, replace=False)] = rng.randn(6) * 0.08
        y = Xg @ b + rng.randn(n_gwas)
        Ztrue[:, t] = Xg.T @ (y - y.mean()) / y.std() / np.sqrt(n_gwas)
    Nt = np.array([4000.0, 4000.0, 4000.0])
    typed = [rng.rand(m) < 0.3]
    typed.append(typed[0].copy())                                      # traits 1 and 2: the same SNPs
    typed.append(rng.rand(m) < 0.3)                                    # trait 3: other SNPs
    comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    with tempfile.TemporaryDirectory() as d:
        write_bed(os.path.join(d, 'ref'), Gr, bp, a1, a2)
        files = []
        for t in range(3):
            path = os.path.join(d, 'trait%d.sumstats' % (t + 1))
            files.append(path)
            with open(path, 'w') as f:
                f.write('SNP\tA1\tA2\tZ\tN\n')
                for j in np.flatnonzero(typed[t]):
                    x1, x2, z = a1[j], a2[j], Ztrue[j, t]
                    if (j + t) % 3 == 0:
                        x1, x2, z = x2, x1, -z
                    if (j + t) % 5 == 0:
                        x1, x2 = comp[x1], comp[x2]
                    f.write('rs%d\t%s\t%s\t%.8f\t%d\n' % (j + 1, x1, x2, z, Nt[t]))
        base = ['--bfile', os.path.join(d, 'ref'), '--window', '400000', '--buffer', '100000', '--min-r2', '0']
        check(run(['--sumstats'] + files + base + ['--out', os.path.join(d, 'all')]), 'falconer impute runs (3 traits, 1 process)')
        check(run(['--sumstats'] + files + base + ['--out', os.path.join(d, 'par'), '--threads', '2']), '... and with 2 processes')
        check(run(['--sumstats', files[2]] + base + ['--out', os.path.join(d, 'one')]), '... and for one trait alone')
        check(run(['--sumstats'] + files[:1] + base + ['--out', os.path.join(d, 'raw'), '--scale', 'raw',
                                                         '--shrink', '2/sqrt(n)', '--ridge', '0', '--eigen-threshold', '1e-6']),
              "... and with --scale raw --shrink '2/sqrt(n)'")
        rd = lambda tag, t: pd.read_csv(os.path.join(d, '%s.trait%d.sumstats.gz' % (tag, t)), sep='\t').set_index('SNP')  # noqa: E731
        tabs = [rd('all', t) for t in (1, 2, 3)]
        same = all(tabs[t - 1].equals(rd('par', t)) for t in (1, 2, 3))          # (gzip headers carry a time stamp)
        check(same, 'identical tables with 1 and 2 worker processes')
        check(tabs[2].equals(rd('one', 3)), 'a trait imputed with others == the same trait imputed alone')
        # dense reference, window by window
        bed = geno.Bed(os.path.join(d, 'ref'))
        X = bed.standardized(np.arange(m), mode=2, zero_mono=True)
        C = np.corrcoef(X)
        worst = worst_r2 = 0.0
        covered = True
        for t in range(3):
            tab = tabs[t]
            start = bp[0]
            while start <= bp[-1]:
                end = start + 400000
                reg = np.flatnonzero((bp >= start - 100000) & (bp < end + 100000))
                o = reg[typed[t][reg]]
                mm = np.flatnonzero((bp >= start) & (bp < end) & ~typed[t])
                if len(o) >= 4 and len(mm):
                    mu, r2, _ = I.dense(C, o, mm, Ztrue[o, t])
                    ids = ['rs%d' % (j + 1) for j in mm]
                    covered &= all(i in tab.index for i in ids)
                    got = tab.loc[ids]
                    worst = max(worst, np.abs(got.Z.values * np.sqrt(got.R2.values) - mu).max())
                    worst_r2 = max(worst_r2, np.abs(got.R2.values - r2).max())
                start = end
        check(covered and worst < 5e-4 and worst_r2 < 1e-4,
              'command == dense reference in every window (Z %.1e, r2 %.1e)' % (worst, worst_r2))
        t1 = tabs[0]
        ty = t1[t1.IMPUTED == 0]
        idx = np.array([int(s[2:]) - 1 for s in ty.index])
        check(len(ty) == typed[0].sum() and np.abs(ty.Z.values - Ztrue[idx, 0]).max() < 1e-5 and
              (ty.A1.values == a1[idx]).all(), 'typed SNPs are written on the panel alleles with their own Z')
        im = t1[t1.IMPUTED == 1]
        check(np.allclose(im.N.values, 4000.0 * im.R2.values, atol=0.5), 'imputed N = largest typed N x predicted r2')
        raw = rd('raw', 1)
        check((raw[raw.IMPUTED == 1].N == 4000).all(), '--scale raw keeps N')
        # accuracy against the hidden Z-scores
        hi = im[im.R2 >= 0.6]
        j = np.array([int(s[2:]) - 1 for s in hi.index])
        zt = Ztrue[j, 0]
        cor = np.corrcoef(hi.Z.values, zt)[0, 1]
        check(cor > 0.75, 'imputed vs hidden Z at predicted r2 >= 0.6: correlation %.3f over %d SNPs' % (cor, len(hi)))
        mu = hi.Z.values * np.sqrt(hi.R2.values)
        slope = float(mu @ zt / (mu @ mu))
        check(0.8 < slope < 1.2, 'conditional mean is calibrated: slope of hidden Z on it = %.3f' % slope)
    print('ALL CHECKS PASSED' if OK else 'SOME CHECKS FAILED')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
