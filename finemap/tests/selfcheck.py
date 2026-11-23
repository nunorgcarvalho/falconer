#!/usr/bin/env python3
"""Self-contained check of the fine-mapping tool on simulated data (no external files):
a small PLINK reference panel and summary statistics for three traits at two loci are
written to a temporary directory, `falconer coloc` is run on them, and the results are checked
against the simulated truth and against direct calls of falconer.susie / falconer.coloc.

usage: python3 finemap/tests/selfcheck.py
"""
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from falconer import coloc, geno, susie as S  # noqa: E402

OK = True


def check(cond, what):
    global OK
    print('%-74s %s' % (what, 'ok' if cond else 'FAILED'))
    OK &= bool(cond)


def write_bed(prefix, G, chrom, bp, a1, a2):
    """G: n x m dosages of A1 (0/1/2)"""
    n, m = G.shape
    code = np.array([3, 2, 0], dtype=np.uint8)[G.astype(int)]          # 0 -> 11, 1 -> 10, 2 -> 00
    pad = np.zeros(((n + 3) // 4 * 4, m), dtype=np.uint8)
    pad[:n] = code
    by = (pad[0::4] | (pad[1::4] << 2) | (pad[2::4] << 4) | (pad[3::4] << 6)).T
    with open(prefix + '.bed', 'wb') as f:
        f.write(bytes([0x6c, 0x1b, 1]))
        f.write(np.ascontiguousarray(by).tobytes())
    with open(prefix + '.bim', 'w') as f:
        for j in range(m):
            f.write('%s\trs%d\t0\t%d\t%s\t%s\n' % (chrom, j + 1, bp[j], a1[j], a2[j]))
    with open(prefix + '.fam', 'w') as f:
        for i in range(n):
            f.write('f%d i%d 0 0 0 -9\n' % (i, i))


def main():
    rng = np.random.RandomState(7)
    n, m = 600, 900
    H = rng.randn(2, n, m)
    for h in H:
        for j in range(1, m):
            h[:, j] = 0.97 * h[:, j - 1] + np.sqrt(1 - 0.97 ** 2) * h[:, j]
    thr = rng.uniform(-0.8, 0.8, m)
    G = (H[0] > thr).astype(float) + (H[1] > thr).astype(float)
    G[:, 450] = G[:, 449]                                             # a pair in perfect LD
    bp = 1000000 + 1000 * np.arange(m)
    alleles = [('A', 'G'), ('C', 'T'), ('A', 'C'), ('G', 'T')]
    a1 = np.array([alleles[j % 4][0] for j in range(m)], dtype=object)
    a2 = np.array([alleles[j % 4][1] for j in range(m)], dtype=object)
    a1[5], a2[5] = 'A', 'T'                                           # strand-ambiguous: dropped
    Xs = (G - G.mean(0)) / G.std(0)
    R = Xs.T.dot(Xs) / n
    N = np.array([50000.0, 20000.0, 80000.0])
    # locus 1 = SNPs 0..499, locus 2 = SNPs 500..899; traits 1 and 2 share SNP 120,
    # trait 3 has its own signal at SNP 300; traits 1 and 3 share SNP 700
    causal = [{120: 0.05, 700: 0.04}, {120: -0.08}, {300: 0.04, 700: -0.035}]
    Z = np.empty((m, 3))
    for t in range(3):
        b = np.zeros(m)
        for j, v in causal[t].items():
            b[j] = v
        Z[:, t] = np.sqrt(N[t]) * R.dot(b) + Xs.T.dot(rng.randn(n)) / np.sqrt(n)
    with tempfile.TemporaryDirectory() as d:
        write_bed(os.path.join(d, 'ref.7'), G, '7', bp, a1, a2)
        files = []
        for t in range(3):
            path = os.path.join(d, 'trait%d.sumstats' % (t + 1))
            files.append(path)
            order = rng.permutation(m)
            with open(path, 'w') as f:
                f.write('SNP\tA1\tA2\tZ\tN\n')
                for j in order:
                    x1, x2, z = a1[j], a2[j], Z[j, t]
                    if (j + t) % 3 == 0:                              # swapped alleles
                        x1, x2, z = x2, x1, -z
                    if (j + t) % 5 == 0:                              # other strand
                        comp = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
                        x1, x2 = comp[x1], comp[x2]
                    f.write('rs%d\t%s\t%s\t%.10g\t%d\n' % (j + 1, x1, x2, z, N[t]))
        with open(os.path.join(d, 'loci.txt'), 'w') as f:
            f.write('CHR START END NAME\n7 %d %d locus1\nchr7 %d %d locus2\n' % (bp[0], bp[499], bp[500], bp[899]))
        out = os.path.join(d, 'res')
        for threads, tag in ((1, ''), (2, '.t2')):
            cmd = [sys.executable, os.path.join(ROOT, 'bin', 'falconer'), 'coloc', '--sumstats'] + files + \
                ['--bfile', os.path.join(d, 'ref.@'), '--loci', os.path.join(d, 'loci.txt'), '--out', out + tag,
                 '--threads', str(threads), '--min-pip', '0']
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
            if r.returncode:
                print(r.stdout)
            check(r.returncode == 0, 'falconer coloc runs (%d thread%s)' % (threads, 's' if threads > 1 else ''))
        import pandas as pd
        cs = pd.read_csv(out + '.cs.tsv', sep='\t')
        pip = pd.read_csv(out + '.pip.tsv', sep='\t')
        co = pd.read_csv(out + '.coloc.tsv', sep='\t')
        same = all(open(out + '.%s.tsv' % k).read() == open(out + '.t2.%s.tsv' % k).read() for k in ('cs', 'pip', 'coloc'))
        check(same, 'identical output with 1 and 2 threads')
        check('rs6' not in set(pip.SNP) and len(pip) == 3 * (m - 1), 'strand-ambiguous SNP dropped, all others aligned')
        # truth
        found = True
        for t in range(3):
            for j in causal[t]:
                loc = 'locus1' if j < 500 else 'locus2'
                x = pip[(pip.TRAIT == 'trait%d' % (t + 1)) & (pip.LOCUS == loc) & (pip.SNP == 'rs%d' % (j + 1))]
                found &= len(x) == 1 and x.CS.iloc[0] != 'NA' and str(x.CS.iloc[0]) != 'nan'
        check(found, 'every simulated causal variant is in a credible set')
        check(len(cs) == 5, 'five credible sets in total (found %d)' % len(cs))

        def h(loc, t1, t2, method):
            return co[(co.LOCUS == loc) & (co.TRAIT1 == t1) & (co.TRAIT2 == t2) & (co.METHOD == method)]
        x = h('locus1', 'trait1', 'trait2', 'susie')
        check(len(x) == 1 and x['PP.H4'].iloc[0] > 0.9, 'coloc.susie: shared variant -> H4')
        x = h('locus1', 'trait1', 'trait3', 'susie')
        check(len(x) == 1 and x['PP.H3'].iloc[0] > 0.9, 'coloc.susie: different variants -> H3')
        x = h('locus2', 'trait1', 'trait3', 'susie')
        check(len(x) == 1 and x['PP.H4'].iloc[0] > 0.9, 'coloc.susie: second locus, shared variant -> H4')
        x = h('locus1', 'trait1', 'trait2', 'abf')
        check(x['PP.H4'].iloc[0] > 0.9 and h('locus1', 'trait1', 'trait3', 'abf')['PP.H3'].iloc[0] > 0.9, 'coloc.abf agrees')
        # direct calls: LD matrix instead of the genotype factor, one trait at a time
        bed = geno.Bed(os.path.join(d, 'ref.7'))
        keep = np.array([j for j in range(500) if j != 5])
        X = bed.standardized(keep, mode=2, zero_mono=True).T
        Rl = np.corrcoef(X, rowvar=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fits = [S.susie_rss(Z[keep, t], Rl, n=N[t], max_iter=100) for t in range(3)]
            fx = S.susie_rss(Z[keep], X=X, n=N, max_iter=100)
        worst = 0.0
        for t in range(3):
            x = pip[(pip.TRAIT == 'trait%d' % (t + 1)) & (pip.LOCUS == 'locus1')].set_index('SNP')
            mine = x.loc[['rs%d' % (j + 1) for j in keep], 'PIP'].values
            worst = max(worst, np.abs(mine - fits[t].pip).max(), np.abs(fx[t].pip - fits[t].pip).max())
        check(worst < 1e-5, 'tool (genotype factor, 3 traits together) == LD matrix, one trait at a time (%.1e)' % worst)
        s = coloc.susie(fits[0], fits[1])['summary']
        check(abs(s['PP.H4.abf'].iloc[0] - h('locus1', 'trait1', 'trait2', 'susie')['PP.H4'].iloc[0]) < 1e-5,
              'coloc of the tool == coloc of the direct fits')
        tie = fits[0].alpha[:, [449 - 1, 450 - 1]]                   # indices shift by one (SNP 5 dropped)
        check(np.array_equal(tie[:, 0], tie[:, 1]), 'variants in perfect LD get bit-identical posterior weights')
    print('ALL CHECKS PASSED' if OK else 'SOME CHECKS FAILED')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
