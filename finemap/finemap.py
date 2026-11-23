#!/usr/bin/env python3
'''
falconer susie / coloc: SuSiE fine-mapping and colocalisation of GWAS summary statistics, for many loci
and many traits, against a PLINK reference panel.

  falconer susie --sumstats t1.sumstats.gz [t2.sumstats.gz ...] --bfile ref/1000G.EUR.@ \\
                  --loci loci.txt --out res
  falconer coloc --sumstats gwas.sumstats.gz eqtl.sumstats.gz --bfile ref/1000G.EUR.@ \\
                  --chr 11 --from-bp 61000000 --to-bp 62000000 --out res

Summary statistics need the columns SNP A1 A2 Z (and N, unless --n is given).  Loci are
given as a file with columns CHR START END [NAME], or one locus with --chr/--from-bp/--to-bp.
In --bfile, @ stands for the chromosome.

At each locus the SNPs present in the reference panel and in every trait are aligned to the
panel's alleles (strand-ambiguous SNPs are dropped unless --keep-ambiguous), and all traits
are fitted together against the same LD (falconer.susie).  With fewer reference samples than
SNPs the genotypes themselves are used as a factor of the LD matrix, which is then never
formed.  `coloc` additionally evaluates every pair of traits: every pair of credible sets
(coloc.susie) and the single-causal-variant test (coloc.abf).

Output: <out>.cs.tsv (one line per credible set), <out>.pip.tsv (SNPs in a credible set or
with PIP >= --min-pip), and for coloc <out>.coloc.tsv.
'''
import argparse
import os
import sys
import time
import warnings

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd')
    sub.required = True
    for cmd in ('susie', 'coloc'):
        p = sub.add_parser(cmd)
        p.add_argument('--sumstats', nargs='+', required=True, help='one file per trait (SNP A1 A2 Z [N])')
        p.add_argument('--names', nargs='+', default=None, help='trait names (default: file names)')
        p.add_argument('--bfile', required=True, help='PLINK reference panel prefix; @ = chromosome')
        p.add_argument('--loci', default=None, help='file: CHR START END [NAME]')
        p.add_argument('--chr', default=None)
        p.add_argument('--from-bp', type=int, default=None)
        p.add_argument('--to-bp', type=int, default=None)
        p.add_argument('--n', nargs='+', type=float, default=None, help='sample size per trait (default: column N)')
        p.add_argument('--L', type=int, default=10, help='maximum number of causal variants per trait')
        p.add_argument('--coverage', type=float, default=0.95)
        p.add_argument('--min-abs-corr', type=float, default=0.5)
        p.add_argument('--max-iter', type=int, default=100)
        p.add_argument('--estimate-residual-variance', action='store_true',
                       help='only with LD from the GWAS sample itself')
        p.add_argument('--maf', type=float, default=0.0, help='minimum allele frequency in the reference panel')
        p.add_argument('--keep-ambiguous', action='store_true', help='keep A/T and C/G SNPs')
        p.add_argument('--min-pip', type=float, default=0.01)
        p.add_argument('--threads', type=int, default=1)
        p.add_argument('--out', required=True)
        if cmd == 'coloc':
            p.add_argument('--p1', type=float, default=1e-4)
            p.add_argument('--p2', type=float, default=1e-4)
            p.add_argument('--p12', type=float, default=5e-6)
    return parser


def read_loci(opt):
    import pandas as pd
    if opt.loci is None:
        if opt.chr is None or opt.from_bp is None or opt.to_bp is None:
            raise SystemExit('give --loci, or --chr with --from-bp and --to-bp')
        return [(str(opt.chr), opt.from_bp, opt.to_bp, '%s:%d-%d' % (opt.chr, opt.from_bp, opt.to_bp))]
    df = pd.read_csv(opt.loci, sep=r'\s+', header=None, dtype=str, comment='#')
    if not df.iloc[0, 1].lstrip('-').isdigit():
        df = df.iloc[1:]
    out = []
    for r in df.itertuples(index=False):
        c = r[0][3:] if r[0].lower().startswith('chr') else r[0]
        a, b = int(r[1]), int(r[2])
        out.append((c, a, b, r[3] if len(r) > 3 else '%s:%d-%d' % (c, a, b)))
    return out


class Trait(object):
    """one trait's summary statistics, indexed by SNP id"""

    def __init__(self, path, name, n):
        from falconer import sumstats as gss
        import numpy as np
        df = gss.read(path, required=('SNP', 'A1', 'A2', 'Z'), optional=('N',))
        df = df[np.isfinite(df['Z'].values.astype(float))]
        df = df.drop_duplicates('SNP')
        self.name, self.n_fixed = name, n
        self.snp = df['SNP'].values
        self.z = df['Z'].values.astype(float)
        self.N = df['N'].values.astype(float) if 'N' in df.columns else None
        if n is None and self.N is None:
            raise SystemExit('%s has no N column: give --n' % path)
        self.a1, self.a2 = df['A1'].values, df['A2'].values
        self.pos = dict(zip(self.snp, range(len(self.snp))))


_BEDS = {}
_STATE = None             # (options, traits, kernel threads): set before workers are forked


def panel(prefix, chrom):
    from falconer import geno
    path = prefix.replace('@', str(chrom))
    if path not in _BEDS:
        bed = geno.Bed(path, mmap=True)
        import numpy as np
        _BEDS[path] = (bed, bed.bim['CHR'].values.astype(str), bed.bim['BP'].values.astype(np.int64))
    return _BEDS[path]


def fit_locus(job):
    """fine-map one locus for all traits; returns (cs rows, pip rows, coloc rows, log line)"""
    import numpy as np
    from falconer import coloc, sumstats as gss, susie as S
    opt, traits, nthreads = _STATE
    chrom, start, stop, name = job
    t0 = time.time()
    bed, bchr, bbp = panel(opt.bfile, chrom)
    cols = np.flatnonzero((bchr == chrom) & (bbp >= start) & (bbp <= stop))
    ids = bed.bim['SNP'].values[cols]
    rows = np.array([[t.pos.get(s, -1) for s in ids] for t in traits])
    keep = (rows >= 0).all(0)
    n_any, n_all = int((rows >= 0).any(0).sum()), int(keep.sum())
    policy = gss.PRSCS if opt.keep_ambiguous else gss.LDSC
    r1 = policy.encode(bed.bim['A1'].values[cols])
    r2 = policy.encode(bed.bim['A2'].values[cols])
    Z = np.zeros((len(cols), len(traits)))
    for k, t in enumerate(traits):
        j = np.where(rows[k] >= 0, rows[k], 0)
        ok, flip = policy.align(policy.encode(t.a1[j]), policy.encode(t.a2[j]), r1, r2)
        keep &= ok
        Z[:, k] = np.where(flip, -t.z[j], t.z[j])
    cols, rows, Z = cols[keep], rows[:, keep], Z[keep]
    if len(cols):
        G, mu, sd = bed.standardized(cols, mode=2, zero_mono=True, want_stats=True)
        frq = mu / 2.0
        ok = (sd > 0) & (np.minimum(frq, 1.0 - frq) >= opt.maf)
        if not ok.all():
            cols, rows, Z, G = cols[ok], rows[:, ok], Z[ok], np.ascontiguousarray(G[ok])
    if len(cols) < 2:
        return [], [], [], '%s\t%d SNPs: skipped' % (name, len(cols))
    X = G.T                                    # reference samples x SNPs, Fortran-ordered: used in place
    N = np.array([t.n_fixed if t.n_fixed is not None else np.nanmedian(t.N[rows[k]]) for k, t in enumerate(traits)])
    snp = bed.bim['SNP'].values[cols]
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter('always')
        fits = S.susie_rss(Z, X=X, n=N, L=opt.L, coverage=opt.coverage, min_abs_corr=opt.min_abs_corr,
                           max_iter=opt.max_iter, estimate_residual_variance=opt.estimate_residual_variance,
                           nthreads=nthreads, names=snp)
    bp = bbp[cols]
    a1, a2 = bed.bim['A1'].values[cols], bed.bim['A2'].values[cols]
    cs_rows, pip_rows, co_rows = [], [], []
    for k, (t, f) in enumerate(zip(traits, fits)):
        member = f.cs_of()
        label = np.array(['NA'] * len(snp), dtype=object)
        for q in range(len(f.sets)):
            s, e = f.sets.cs[q], int(f.sets.cs_index[q])
            top = s[np.argmax(f.pip[s])]
            label[member == q] = 'L%d' % (e + 1)
            cs_rows.append((name, t.name, 'L%d' % (e + 1), len(s), f.sets.coverage[q]) + tuple(f.sets.purity[q]) +
                           (f.lbf[e], f.V[e], snp[top], f.pip[top], int(f.converged)))
        for j in np.flatnonzero((member >= 0) | (f.pip >= opt.min_pip)):
            pip_rows.append((name, t.name, snp[j], chrom, bp[j], a1[j], a2[j], Z[j, k], f.pip[j], label[j]))
    if opt.cmd == 'coloc':
        tab = coloc.susie_multi(fits, [t.name for t in traits], opt.p1, opt.p2, opt.p12)
        for r in tab.itertuples(index=False):
            co_rows.append((name, r.trait1, r.trait2, 'susie', 'L%d' % (r.idx1 + 1), 'L%d' % (r.idx2 + 1),
                            r.hit1, r.hit2, r.nsnps) + tuple(r[5:10]))
        for i in range(len(traits)):
            for j in range(i + 1, len(traits)):
                nu, pp = coloc.abf(Z[:, i] / np.sqrt(N[i]), np.full(len(snp), 1.0 / N[i]),
                                   Z[:, j] / np.sqrt(N[j]), np.full(len(snp), 1.0 / N[j]),
                                   p1=opt.p1, p2=opt.p2, p12=opt.p12)
                co_rows.append((name, traits[i].name, traits[j].name, 'abf', 'NA', 'NA',
                                snp[np.argmax(np.abs(Z[:, i]))], snp[np.argmax(np.abs(Z[:, j]))], nu) + tuple(pp))
    notes = sorted({str(w.message) for w in wlist})
    # SNPs are used when every trait reports them: traits that cover different SNPs shrink the locus
    note = gss.overlap_note(n_all, n_any, '', 'panel SNPs reported by at least one trait')
    if note:
        notes.append(note)
    log = '%s\t%d SNPs, %d reference samples, %d credible sets, %.2fs%s' % (
        name, len(snp), X.shape[0], len(cs_rows), time.time() - t0, ('; ' + '; '.join(notes)) if notes else '')
    return cs_rows, pip_rows, co_rows, log


def _fmt(v):
    if isinstance(v, float):
        return '%.6g' % v
    return str(v)


def main(argv=None):
    opt = build_parser().parse_args(argv)
    from falconer import threads
    loci = read_loci(opt)
    par = min(max(1, opt.threads), len(loci))
    if par > 1:
        threads.pin_blas(1)                      # loci run in forked workers: one BLAS thread each
        os.environ['OMP_NUM_THREADS'] = '1'
    names = opt.names or [os.path.basename(p).split('.sumstats')[0].split('.tsv')[0].split('.txt')[0] for p in opt.sumstats]
    if len(names) != len(opt.sumstats) or len(set(names)) != len(names):
        raise SystemExit('--names must give one distinct name per --sumstats file')
    if opt.n is not None and len(opt.n) not in (1, len(opt.sumstats)):
        raise SystemExit('--n must have one value, or one per --sumstats file')
    if opt.cmd == 'coloc' and len(opt.sumstats) < 2:
        raise SystemExit('coloc needs at least two --sumstats files')
    t0 = time.time()
    ns = [None] * len(names) if opt.n is None else [opt.n[k % len(opt.n)] for k in range(len(names))]
    traits = [Trait(p, nm, n) for p, nm, n in zip(opt.sumstats, names, ns)]
    print('read %d trait(s) in %.1fs; %d loci' % (len(traits), time.time() - t0, len(loci)))
    global _STATE
    _STATE = (opt, traits, 1 if par > 1 else max(1, opt.threads))
    if par > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(par) as pool:
            results = pool.map(fit_locus, loci, chunksize=1)
    else:
        results = [fit_locus(j) for j in loci]
    heads = {
        'cs': 'LOCUS TRAIT CS SIZE COVERAGE MIN_ABS_CORR MEAN_ABS_CORR MEDIAN_ABS_CORR LBF PRIOR_VAR TOP_SNP TOP_PIP CONVERGED',
        'pip': 'LOCUS TRAIT SNP CHR BP A1 A2 Z PIP CS',
        'coloc': 'LOCUS TRAIT1 TRAIT2 METHOD CS1 CS2 HIT1 HIT2 NSNPS PP.H0 PP.H1 PP.H2 PP.H3 PP.H4'}
    for k, key in enumerate(('cs', 'pip', 'coloc')):
        if key == 'coloc' and opt.cmd != 'coloc':
            continue
        with open('%s.%s.tsv' % (opt.out, key), 'w') as f:
            f.write(heads[key].replace(' ', '\t') + '\n')
            for res in results:
                for row in res[k]:
                    f.write('\t'.join(_fmt(v) for v in row) + '\n')
    with open(opt.out + '.log', 'w') as f:
        f.write(' '.join(sys.argv) + '\n')
        for res in results:
            f.write(res[3] + '\n')
    print('%d loci, %d credible sets, total time %.1fs' % (len(loci), sum(len(r[0]) for r in results), time.time() - t0))


if __name__ == '__main__':
    main()
