#!/usr/bin/env python3
'''
falconer grm: genetic relationship matrices from a PLINK .bed, one or several classes of SNPs
(GCTA --make-grm-part, GREML-LDMS), optionally leaving each chromosome out, in one pass; the
files `falconer greml`, GCTA and MPH read.

  falconer grm --bfile geno --out out/grm [--keep keep.txt] [--extract snps.txt] [--maf 0.01]
               [--partition snp_class.txt | --maf-bins 0.01,0.05] [--loco] [--alpha -1]
               [--missing mean|pairwise] [--read-freq geno.afreq] [--format gcta|mph]
               [--threads 8]
  falconer grm --bfile geno --out out/rdr --rdr [--keep ...] [--extract ...] [--maf ...]
               [--parental-sum fam_impute_prefix [--min-theta-perp 0.01 | --all-probands]]
  falconer grm --bfile geno --out out/am  --dgrm [between_chroms|genome_wide] [--keep ...]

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

RDR (--rdr; relatedness disequilibrium regression, Young et al. 2018): the three matrices
R_oo, R_pp, R_op of the offspring in the fileset whose father and mother (the .fam PAT and MAT
columns, within the same FID) are also in it, from one pass: <out>.o / .p / .op.grm.*.  Parents
need not be kept (--keep / --remove choose the offspring).  --parental-sum PREFIX takes the
parental sums of a fam_impute.v1 fileset instead (falconer fam-impute --out PREFIX): the
probands are aligned to the .fam by FID and IID, the SNPs to the .bim by ID (a SNP the fileset
lacks is left out; swapped A1 and A2 use 4 - s; other allele disagreements are refused), and
the targets, shared by full sibs, are expanded to offspring block by block.  The offspring are
the probands the fileset imputed (--keep / --remove choose among them), less those whose
imputation knows almost nothing about their parents beyond their own genotype: theta_perp (the
probands.tsv column; 0 for a lone proband imputed from allele frequencies, 1 for a trio) below
--min-theta-perp, default 0.01.  Their imputed parental sum is their own genotype plus a mean, so
they identify nothing in RDR and, under population structure, can wreck the fit.  The count by
method is logged and the probands left out are listed in <out>.rdr_excluded.tsv (FID IID source
theta_perp); --all-probands keeps everyone.  See fam_impute/methods/rdr.md.  Other imputed or
parental dosages go through the Python API (falconer.grm.rdr, which takes aligned dense
parental genotypes or parental sums).  Only --missing mean; --partition, --maf-bins, --loco, --alpha, --read-freq
do not apply.

DGRM (--dgrm; DGREML's disequilibrium relationship matrix, Zhang et al. 2025): the GRM and the
between-chromosome (default, makeDGRM's construction) or genome-wide DGRM of the same SNPs:
<out>.grm.* and <out>.dgrm.grm.*, both in <out>.grm_list.txt for falconer greml.  Chromosomes
are the .bim CHR column; --dgrm-chrom-per-snp treats every SNP as its own chromosome
(independent sites).  --read-freq applies; classes, --loco and --alpha do not.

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
    add('--rdr', action='store_true', help="RDR's R_oo, R_pp, R_op for the offspring with both parents (.fam PAT/MAT) in the fileset")
    add('--parental-sum', default=None, metavar='PREFIX',
        help='--rdr: parental sums from a fam_impute.v1 fileset (falconer fam-impute --out PREFIX) instead of the .fam parents')
    add('--min-theta-perp', type=float, default=None, metavar='T',
        help='--parental-sum: leave out probands whose theta_perp (information about their parents beyond their own '
             'genotype) is below T (default 0.01)')
    add('--all-probands', action='store_true',
        help='--parental-sum: keep every imputed proband, however little is known about its parents')
    add('--dgrm', nargs='?', const='between_chroms', default=None, choices=['between_chroms', 'genome_wide'],
        help="DGREML's GRM and DGRM (default method between_chroms)")
    add('--dgrm-chrom-per-snp', action='store_true', help='--dgrm: every SNP its own chromosome (independent sites)')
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
    if a.rdr and a.dgrm:
        raise SystemExit('use --rdr or --dgrm, not both')
    if a.rdr or a.dgrm:
        bad = [o for o, v in (('--partition', a.partition), ('--maf-bins', a.maf_bins), ('--loco', a.loco),
                              ('--alpha', a.alpha != -1.0), ('--missing pairwise', a.missing != 'mean'),
                              ('--double', a.double), ('--read-freq', a.rdr and a.read_freq)) if v]
        if bad:
            raise SystemExit('%s: not used with %s' % (', '.join(bad), '--rdr' if a.rdr else '--dgrm'))
    if a.parental_sum and not a.rdr:
        raise SystemExit('--parental-sum needs --rdr')
    if (a.min_theta_perp is not None or a.all_probands) and not a.parental_sum:
        raise SystemExit('--min-theta-perp and --all-probands need --parental-sum')
    if a.min_theta_perp is not None and a.all_probands:
        raise SystemExit('use --min-theta-perp or --all-probands, not both')
    if a.dgrm_chrom_per_snp and not a.dgrm:
        raise SystemExit('--dgrm-chrom-per-snp needs --dgrm')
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
    if a.rdr or a.dgrm:
        return _family_matrices(a, bed, rows, snp, freq, log, t0, logf)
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


def _family_matrices(a, bed, rows, snp, freq, log, t0, logf):
    """--rdr and --dgrm."""
    import numpy as np
    import pandas as pd
    from falconer import grm
    fam, bim = bed.fam, bed.bim
    cols = np.flatnonzero(snp)
    if len(cols) == 0:
        raise SystemExit('no SNPs left')
    inp = None
    if a.rdr and a.parental_sum:
        from falconer.fam_impute import rdr_inputs, RDR_MIN_THETA_PERP
        thr = None if a.all_probands else (RDR_MIN_THETA_PERP if a.min_theta_perp is None
                                           else a.min_theta_perp)
        try:
            inp = rdr_inputs(a.parental_sum, fam, bim, snp=snp, min_theta_perp=thr)
        except ValueError as e:
            raise SystemExit('--parental-sum: %s' % e)
        ex = inp['excluded']
        log('--parental-sum: ' + ex['message'])
        if ex['n_excluded']:
            res = inp['result']
            out = np.isin(res.individuals, ex['rows'])
            pd.DataFrame({'FID': fam['FID'].to_numpy()[res.individuals[out]],
                          'IID': fam['IID'].to_numpy()[res.individuals[out]],
                          'source': res.source[out],
                          'theta_perp': res.theta_perp[res.target[out]]}).to_csv(
                a.out + '.rdr_excluded.tsv', sep='\t', index=False, float_format='%.6g')
            log('the probands left out -> %s.rdr_excluded.tsv (--all-probands keeps them)' % a.out)
        if inp['use'].sum() < len(cols):
            log('--parental-sum: %d of the %d SNPs are not in %s and are left out'
                % (len(cols) - inp['use'].sum(), len(cols), a.parental_sum))
        cols = np.flatnonzero(inp['use'])
    sub = bed if len(cols) == bed.m else (np.ascontiguousarray(bed.packed[cols]), bed.n)
    if inp is not None:
        off = np.intersect1d(rows, inp['rows'])
        log('--rdr: %d of the %d individuals used are probands imputed in %s%s'
            % (len(off), len(rows), a.parental_sum,
               '' if thr is None else ' with theta_perp >= %g' % thr))
        if len(off) == 0:
            raise SystemExit('--rdr: no individual used is a proband imputed in %s%s'
                             % (a.parental_sum, '' if thr is None else
                                ' with theta_perp >= %g (--all-probands keeps everyone)' % thr))
        S = grm.rdr(sub, parental_sum=inp['parental_sum'], rows=off, block_snps=a.block_snps,
                    log=log, ids=list(fam['IID'].astype(str).to_numpy()[off]), n_threads=a.threads)
        out_rows = off
        snp_freq = S.freq
    elif a.rdr:
        fid, iid = fam['FID'].astype(str).to_numpy(), fam['IID'].astype(str).to_numpy()
        pos = {(f, i): k for k, (f, i) in enumerate(zip(fid, iid))}
        par = {}
        for col, nm in (('MID', 'mother'), ('PID', 'father')):
            ids = fam[col].astype(str).to_numpy()
            par[nm] = np.array([pos.get((f, p), -1) if p not in ('0', '') else -1
                                for f, p in zip(fid, ids)], dtype=np.int64)
        both = (par['mother'] >= 0) & (par['father'] >= 0)
        off = rows[both[rows]]
        log('--rdr: %d of the %d individuals used have both parents in the fileset' % (len(off), len(rows)))
        if len(off) == 0:
            raise SystemExit('--rdr: no individual with both parents (.fam PAT and MAT) in the fileset')
        S = grm.rdr(sub, par['mother'], par['father'], rows=off, block_snps=a.block_snps, log=log,
                    ids=list(iid[off]), n_threads=a.threads)
        out_rows = off
        prefix_names = None
        snp_freq = S.freq
    else:
        chrom = np.arange(len(cols)) if a.dgrm_chrom_per_snp else bim['CHR'].to_numpy()[cols]
        S = grm.dgrm(sub, method=a.dgrm, chrom=chrom, rows=rows, with_grm=True,
                     freq=None if freq is None else freq[cols], block_snps=a.block_snps, log=log,
                     ids=list(fam['IID'].astype(str).to_numpy()[rows]), n_threads=a.threads)
        out_rows = rows
        snp_freq = S.freq
    fidr, iidr = fam['FID'].to_numpy()[out_rows], fam['IID'].to_numpy()[out_rows]
    if a.dgrm:
        written = [grm.write(_one(S, 0), a.out, format=a.format, fid=fidr, iid=iidr, n_threads=a.threads)[0],
                   grm.write(_one(S, 1), a.out + '.dgrm', format=a.format, fid=fidr, iid=iidr,
                             n_threads=a.threads)[0]]
    else:
        written = grm.write(S, a.out, format=a.format, fid=fidr, iid=iidr, n_threads=a.threads)
    with open(a.out + '.grm_list.txt', 'w') as f:
        f.writelines(w + '\n' for w in written)
    log('written: %s (%d SNPs)' % (', '.join(written), int(S.n_snps[0])))
    used = np.isfinite(snp_freq) & (snp_freq > 0) & (snp_freq < 1)
    if a.rdr:
        used &= np.isfinite(S.freq_parents) & (S.freq_parents > 0) & (S.freq_parents < 1)
    pd.DataFrame({'SNP': bim['SNP'].to_numpy()[cols][used], 'CHR': bim['CHR'].to_numpy()[cols][used],
                  'CLASS': 'rdr' if a.rdr else 'dgrm', 'FREQ': snp_freq[used]}).to_csv(
        a.out + '.grm.snps.tsv', sep='\t', index=False, float_format='%.6g')
    log('done in %.1f s' % (time.time() - t0))
    logf.close()
    return 0


def _one(S, k):
    """GRM k of a GRMSet as a GRMSet of its own (for writing it under its own prefix)."""
    from falconer.grm import _grmset_class
    T = _grmset_class().from_arrays([S.G[k]], wt=[float(S.wt[k])], names=[S.names[k]], n_threads=1, ids=S.ids)
    T.n_snps = S.n_snps[k:k + 1]
    T.pair_counts = None
    return T


if __name__ == '__main__':
    sys.exit(main())
