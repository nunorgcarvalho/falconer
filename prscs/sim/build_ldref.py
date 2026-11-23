#!/usr/bin/env python3
"""
Build an LD reference panel in PRS-CS's format from PLINK bed/bim/fam files.

PRS-CS reads, from --ref_dir (whose base name must contain '1kg' or 'ukbb'):

    snpinfo_1kg_hm3                     CHR SNP BP A1 A2 MAF   (MAF = frequency of A1)
    ldblk_1kg_chr<N>.hdf5               groups blk_1 .. blk_K, each with
                                           ldblk   (m x m float64 correlation matrix)
                                           snplist (m SNP ids, bytes)

The official panels were built from 1000 Genomes phase 3 (or UK Biobank) on HapMap3
SNPs with MAF > 1%, strand-ambiguous SNPs removed, using the approximately independent
LD blocks of Berisa & Pickrell (ldetect).  This script follows the same recipe so that
a panel can be produced where the official download is not available:

    python sim/build_ldref.py --bfile-chr /path/1000G.EUR. --blocks data/ldetect_EUR_fourier_ls-all.bed \
           --out-dir /path/ldblk_1kg_eur --chrom 22

Each chromosome writes its own hdf5 file and `snpinfo_1kg_hm3.chr<N>`; `--merge` joins
the per-chromosome snpinfo pieces into `snpinfo_1kg_hm3`.
"""
import argparse
import os
import sys

import numpy as np

# genotypes and allele rules come from the suite's shared core (falconer)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from falconer import geno, sumstats as gss  # noqa: E402


def read_bed(prefix):
    """PLINK 1 bed -> (n x m int8 matrix of A1 allele counts, -1 = missing), .bim rows as
    lists of strings (also used by simulate_sumstats.py)."""
    bed = geno.Bed(prefix)
    G = bed.standardized(np.arange(bed.m), mode=-1).T.astype(np.int8)
    return G, [line.split() for line in open(prefix + '.bim')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bfile-chr', help='PLINK prefix; the chromosome number is appended')
    ap.add_argument('--blocks', help='ldetect bed file (chr start stop)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--chrom', type=int)
    ap.add_argument('--maf', type=float, default=0.01)
    ap.add_argument('--tag', default='1kg', help="'1kg' or 'ukbb' (PRS-CS file naming)")
    ap.add_argument('--merge', action='store_true', help='concatenate snpinfo pieces and exit')
    a = ap.parse_args()

    info = os.path.join(a.out_dir, 'snpinfo_%s_hm3' % a.tag)
    if a.merge:
        with open(info, 'w') as out:
            out.write('CHR\tSNP\tBP\tA1\tA2\tMAF\n')
            for c in range(1, 23):
                f = info + '.chr%d' % c
                if os.path.exists(f):
                    out.write(open(f).read())
        return

    import h5py
    os.makedirs(a.out_dir, exist_ok=True)
    c = a.chrom
    bed = geno.Bed(a.bfile_chr + str(c), mmap=True)
    n = bed.n
    bim = bed.bim.values.tolist()                   # CHR SNP CM BP A1 A2
    bp = bed.bim['BP'].to_numpy(dtype=np.int64)
    a1 = bed.bim['A1'].tolist()
    a2 = bed.bim['A2'].tolist()
    frq = np.empty(bed.m)                           # frequency of A1 among observed calls
    for s0 in range(0, bed.m, 20000):
        cols = np.arange(s0, min(s0 + 20000, bed.m))
        frq[cols] = bed.standardized(cols, mode=-1, want_stats=True)[1] / 2.0
    c1, c2 = gss.encode(a1, upper=False), gss.encode(a2, upper=False)
    keep = gss.is_acgt(c1, c2) & ~gss.ambiguous(c1, c2)          # A/C/G/T, not strand-ambiguous
    keep &= (np.minimum(frq, 1 - frq) > a.maf)
    seen = set()
    for j in range(len(bim)):                       # unique ids, first occurrence
        if keep[j]:
            if bim[j][1] in seen:
                keep[j] = False
            seen.add(bim[j][1])
    order = np.argsort(bp[keep], kind='stable')
    idx = np.flatnonzero(keep)[order]

    blocks = []
    for l in open(a.blocks):
        t = l.split()
        if t and t[0] == 'chr%d' % c:
            blocks.append((int(t[1]), int(t[2])))
    blocks.sort()
    stops = np.array([b[1] for b in blocks])
    # block k holds start <= bp < stop; positions outside the first/last block join it
    blk = np.minimum(np.searchsorted(stops, bp[idx], side='right'), len(blocks) - 1)

    tot = 0
    with h5py.File(os.path.join(a.out_dir, 'ldblk_%s_chr%d.hdf5' % (a.tag, c)), 'w') as h, \
            open(info + '.chr%d' % c, 'w') as out:
        k = 0
        for b in range(len(blocks)):
            jj = idx[blk == b]
            if len(jj) == 0:
                continue
            k += 1
            X = bed.standardized(jj, mode=1)        # SNPs x individuals, mean-imputed, centred
            X /= np.sqrt((X ** 2).sum(axis=1))[:, None]
            R = X @ X.T
            g = h.create_group('blk_%d' % k)
            g.create_dataset('ldblk', data=R)
            g.create_dataset('snplist', data=np.array([bim[j][1].encode() for j in jj]))
            for j in jj:
                out.write('%d\t%s\t%d\t%s\t%s\t%.6g\n' % (c, bim[j][1], bp[j], a1[j], a2[j], frq[j]))
            tot += len(jj) ** 2
    sys.stderr.write('chr%d: %d SNPs kept of %d, %d blocks, %.2f GB\n'
                     % (c, len(idx), len(bim), k, tot * 8 / 2.0 ** 30))


if __name__ == '__main__':
    main()
