#!/usr/bin/env python3
'''
falconer grm: genetic relationship matrices from a PLINK .bed, one or several classes of SNPs
(GCTA --make-grm-part, GREML-LDMS), optionally leaving each chromosome out, in one pass; the
files `falconer greml`, GCTA and MPH read.

  falconer grm --bfile geno --out out/grm [--keep keep.txt] [--extract snps.txt] [--maf 0.01]
               [--partition snp_class.txt | --maf-bins 0.01,0.05] [--loco] [--alpha -1]
               [--missing mean|pairwise] [--read-freq geno.afreq] [--format gcta|mph]
               [--threads 8]

K = Z Z' / D, Z the genotypes (copies of the .bim A1) centred at 2p and scaled by
[2p(1-p)]^(alpha/2), D = sum [2p(1-p)]^(1+alpha) (the number of SNPs at alpha = -1), over
the SNPs polymorphic among the individuals used; p in-sample (or --read-freq).  Missing
calls: --missing mean (default) counts them as 2p, with one denominator for every pair (MPH,
popstatgensim); --missing pairwise divides each pair by the number of SNPs called in both
(GCTA).  See falconer/grm.py.

SNPs: --extract (IDs, first column), --chr (comma-separated), --maf (in-sample minor allele
frequency >= this).  Classes: --partition, a whitespace-separated table SNP CLASS (an
optional header line starting with SNP; SNPs not listed are not used), or --maf-bins EDGES
(classes maf_<lo>_<hi> of the in-sample MAF).  Individuals: --keep / --remove (FID IID).

Outputs (format gcta: .grm.bin, .grm.N.bin, .grm.id; format mph: .grm.bin, .grm.iid, which
keeps the SNP counts greml uses for enrichments):
    <out>.grm.*                      one GRM
    <out>.<class>.grm.*              one per class
    <out>.loco<chr>[.<class>].grm.*  with --loco, leaving out chromosome <chr>
    <out>[.loco<chr>].grm_list.txt   the prefixes, for falconer greml --grm_list
    <out>.grm.snps.tsv               the SNPs used: SNP CHR CLASS FREQ
    <out>.log
Options are accepted with dashes or underscores.
'''
import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def add(name, **kw):
        names = [name] + ([name.replace('-', '_').replace('__', '--', 1)] if '-' in name[2:] else [])
        p.add_argument(*names, **kw)
    add('--bfile', required=True, help='PLINK .bed/.bim/.fam prefix')
    add('--out', required=True, help='output prefix')
    add('--format', default='gcta', choices=['gcta', 'mph'])
    add('--keep', default=None, help='individuals to use: FID IID per line')
    add('--remove', default=None, help='individuals to leave out: FID IID per line')
    add('--extract', default=None, help='SNPs to use: one ID per line (first column)')
    add('--chr', default=None, help='comma-separated chromosomes to use')
    add('--maf', type=float, default=None, help='minimum in-sample minor allele frequency')
    add('--partition', default=None, help='table SNP CLASS: one GRM per class')
    add('--maf-bins', default=None, help='comma-separated MAF edges: one GRM per MAF class')
    add('--loco', action='store_true', help='also leave each chromosome out (one set per chromosome)')
    add('--alpha', type=float, default=-1.0, help='frequency weighting [2p(1-p)]^(1+alpha) (default -1)')
    add('--missing', default='mean', choices=['mean', 'pairwise'])
    add('--read-freq', default=None,
        help='frequencies to standardize with: PLINK 2 .afreq (ID ALT ALT_FREQS) or PLINK 1.9 .frq (SNP A1 MAF)')
    add('--double', action='store_true', help='accumulate in double precision (twice the memory)')
    add('--threads', type=int, default=1)
    add('--block-snps', type=int, default=None, help='SNPs decoded at a time (default: about 128 MB)')
    add('--mmap', action='store_true', help='memory-map the .bed instead of reading it')
    return p


def read_ids(path):
    import pandas as pd
    k = pd.read_csv(path, sep=r'\s+', header=None, usecols=[0, 1], dtype=str, comment='#')
    return pd.MultiIndex.from_arrays([k[0], k[1]])


def read_freq(path, bim):
    """Frequency of each .bim A1 from a PLINK frequency file (NaN where absent)."""
    import numpy as np
    import pandas as pd
    t = pd.read_csv(path, sep=r'\s+', dtype=str)
    t.columns = [c.lstrip('#') for c in t.columns]
    if {'ID', 'ALT', 'ALT_FREQS'} <= set(t.columns):
        snp, al, f = t['ID'], t['ALT'], t['ALT_FREQS']
    elif {'SNP', 'A1', 'MAF'} <= set(t.columns):
        snp, al, f = t['SNP'], t['A1'], t['MAF']
    else:
        raise SystemExit('%s: expected the columns ID ALT ALT_FREQS (.afreq) or SNP A1 MAF (.frq)' % path)
    if snp.duplicated().any():
        raise SystemExit('%s: a SNP ID appears more than once' % path)
    t = pd.DataFrame({'al': al.to_numpy(), 'f': pd.to_numeric(f, errors='coerce').to_numpy()}, index=snp.to_numpy())
    t = t.reindex(bim['SNP'].to_numpy())
    a1, a2 = bim['A1'].to_numpy(), bim['A2'].to_numpy()
    fa = t['f'].to_numpy(dtype=np.float64)
    al = t['al'].to_numpy()
    out = np.where(al == a1, fa, np.where(al == a2, 1.0 - fa, np.nan))
    return out, int(np.sum(np.isfinite(fa) & ~np.isfinite(out)))


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.partition and a.maf_bins:
        raise SystemExit('use --partition or --maf-bins, not both')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    logf = open(a.out + '.log', 'w')

    def log(msg):
        print(msg)
        logf.write(msg + '\n')
        logf.flush()

    t0 = time.time()
    log('falconer grm ' + ' '.join(sys.argv[1:] if argv is None else argv))
    from falconer.threads import pin_blas
    pin_blas(a.threads)
    import numpy as np
    import pandas as pd
    from falconer import geno, grm

    bed = geno.Bed(a.bfile, mmap=a.mmap)
    fam, bim, n, m = bed.fam, bed.bim, bed.n, bed.m
    log('%d individuals and %d SNPs in %s' % (n, m, a.bfile))
    key = pd.MultiIndex.from_arrays([fam['FID'], fam['IID']])
    if key.duplicated().any():
        raise SystemExit('%s.fam: an individual (FID, IID) appears more than once' % a.bfile)
    use = np.ones(n, dtype=bool)
    if a.keep:
        use &= key.isin(read_ids(a.keep))
        log('--keep: %d individuals' % use.sum())
    if a.remove:
        use &= ~key.isin(read_ids(a.remove))
        log('--remove: %d individuals left' % use.sum())
    rows = np.flatnonzero(use)
    if len(rows) == 0:
        raise SystemExit('no individuals left')

    snp = np.ones(m, dtype=bool)
    if a.extract:
        ex = pd.read_csv(a.extract, sep=r'\s+', header=None, usecols=[0], dtype=str, comment='#')[0]
        snp &= bim['SNP'].isin(set(ex)).to_numpy()
        log('--extract: %d SNPs' % snp.sum())
    if a.chr:
        snp &= bim['CHR'].isin([c.strip() for c in a.chr.split(',')]).to_numpy()
        log('--chr: %d SNPs' % snp.sum())
    freq = None
    if a.read_freq:
        freq, bad = read_freq(a.read_freq, bim)
        if bad:
            log('--read-freq: %d SNP(s) whose alleles do not match the .bim left out' % bad)
        snp &= np.isfinite(freq)
        log('--read-freq: frequencies for %d of the SNPs' % snp.sum())
    p_in = None
    if a.maf is not None or a.maf_bins:
        p_in = grm.allele_freq(bed, rows, n_threads=a.threads)[0] if freq is None else freq
        maf = np.minimum(p_in, 1.0 - p_in)
    if a.maf is not None:
        snp &= maf >= a.maf
        log('--maf %g: %d SNPs' % (a.maf, snp.sum()))
    if a.partition:
        t = pd.read_csv(a.partition, sep=r'\s+', header=None, dtype=str, comment='#', usecols=[0, 1])
        if t.iloc[0, 0].upper() == 'SNP':
            t = t.iloc[1:]
        if t[0].duplicated().any():
            raise SystemExit('%s: a SNP appears more than once' % a.partition)
        lab = t.set_index(0)[1].reindex(bim['SNP'].to_numpy()).fillna('').to_numpy(dtype=object)
        lab[~snp] = ''
        log('--partition: %d of the SNPs in %d class(es)' % ((lab != '').sum(), len(set(lab) - {''})))
        names = None
    elif a.maf_bins:
        edges = np.sort(np.array([float(x) for x in a.maf_bins.split(',')]))
        if edges.min() <= 0 or edges.max() >= 0.5:
            raise SystemExit('--maf-bins: edges must lie strictly between 0 and 0.5')
        e = np.r_[0.0, edges, 0.5]

        def f(x):
            return ('%g' % x).replace('.', 'p')
        labels = ['maf_%s_%s' % (f(lo), f(hi)) for lo, hi in zip(e[:-1], e[1:])]
        k = np.digitize(np.where(np.isfinite(maf), maf, 0.0), edges)
        lab = np.array([labels[i] for i in k], dtype=object)
        lab[~snp | ~np.isfinite(maf) | (maf <= 0)] = ''
        present = [x for x in labels if (lab == x).any()]
        log('--maf-bins: classes %s' % ', '.join('%s (%d SNPs)' % (x, (lab == x).sum()) for x in present))
        names = present
    else:
        lab = snp
        names = None
    res = grm.build(bed, classes=lab, class_names=names, loco=a.loco, alpha=a.alpha, freq=freq,
                    rows=rows, missing=a.missing, double=a.double, block_snps=a.block_snps,
                    log=log, n_threads=a.threads)
    sets = res if a.loco else {None: res}
    fid = fam['FID'].to_numpy()[rows]
    iid = fam['IID'].to_numpy()[rows]
    for c, S in sets.items():
        pfx = a.out if c is None else '%s.loco%s' % (a.out, c)
        written = grm.write(S, pfx, format=a.format, fid=fid, iid=iid, n_threads=a.threads)
        with open(pfx + '.grm_list.txt', 'w') as f:
            f.writelines(w + '\n' for w in written)
        log('%s: %s' % ('all chromosomes' if c is None else 'without chromosome %s' % c,
                        ', '.join('%s (%d SNPs)' % (w, k) for w, k in zip(written, S.n_snps))))
    S0 = next(iter(sets.values()))
    p = S0.freq
    used = np.isfinite(p) & (2 * p * (1 - p) > 0) & ((lab != '') if lab.dtype == object else lab)
    cls = np.where(lab == '', '', lab) if lab.dtype == object else np.where(lab, 'all', '')
    pd.DataFrame({'SNP': bim['SNP'].to_numpy()[used], 'CHR': bim['CHR'].to_numpy()[used],
                  'CLASS': np.asarray(cls)[used], 'FREQ': p[used]}).to_csv(
        a.out + '.grm.snps.tsv', sep='\t', index=False, float_format='%.6g')
    log('done in %.1f s' % (time.time() - t0))
    logf.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
