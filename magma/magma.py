#!/usr/bin/env python3
'''
falconer magma: MAGMA gene and gene-set analysis (de Leeuw et al. 2015; magma v1.10), for one
or many GWAS in one call.

  # 1. SNPs -> genes (MAGMA: --annotate window=35,10 --snp-loc ... --gene-loc ...)
  falconer magma --annotate --snp-loc panel.bim --gene-loc NCBI37.3.gene.loc --window 35,10 --out ann
  # 2. gene analysis (MAGMA: --bfile panel --pval gwas.txt ncol=N --gene-annot ann.genes.annot)
  falconer magma --bfile panel --sumstats a.sumstats.gz,b.sumstats.gz --names a,b \\
                 --gene-annot ann.genes.annot --out res [--threads 8] [--set-annot sets.txt]
  # 3. gene-set analysis (MAGMA: --gene-results res.a.genes.raw --set-annot sets.txt)
  falconer magma --gene-results res.a.genes.raw,res.b.genes.raw --names a,b --set-annot sets.txt --out res

Step 2 writes <out>.<name>.genes.out and <out>.<name>.genes.raw in MAGMA's formats (<out>.genes.*
when there is one GWAS and no --names; <out><name>.genes.* when --out ends with /), and with --set-annot also <out>.<name>.gsa.out without
reading the .genes.raw files back.  Gene model: SNP-wise mean (MAGMA's default for summary
statistics).  GWAS input: the suite's format (columns SNP Z, and N unless --n is given; alleles
are not used by this model) or MAGMA's p-value files (--pval, columns SNP P and optionally N).
The panel is one PLINK file set, or one per chromosome with @ in --bfile.  Nothing is imputed:
a GWAS that covers few of the panel's SNPs in genes gets a warning (see falconer impute).
'''
import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))


def _peak_mb():
    """peak resident memory of this process so far (MB)"""
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0 * 1024.0) if sys.platform == 'darwin' else r / 1024.0


def _list(vals):
    return [x for v in (vals or []) for x in str(v).split(',') if x]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotate', action='store_true', help='write <out>.genes.annot')
    p.add_argument('--snp-loc', help='SNP locations: a .bim file, or SNP id, chromosome, position per line')
    p.add_argument('--gene-loc', help='gene id, chromosome, start, stop[, strand] per line (e.g. NCBI37.3.gene.loc)')
    p.add_argument('--window', default='0', help='kb added before,after each gene (one number: both sides)')
    p.add_argument('--ignore-strand', action='store_true')
    p.add_argument('--bfile', help='PLINK reference panel prefix; @ = chromosome')
    p.add_argument('--gene-annot', help='.genes.annot file (from --annotate or from MAGMA)')
    p.add_argument('--sumstats', nargs='+', help='GWAS files in the suite format, comma or space separated')
    p.add_argument('--pval', nargs='+', help='GWAS files in MAGMA format (SNP, P[, N] with a header line)')
    p.add_argument('--pval-cols', default='SNP,P,N', help='column names of --pval files (the third is optional)')
    p.add_argument('--n', nargs='+', help='sample size per GWAS (one value for all, or one each); default: column N')
    p.add_argument('--names', nargs='+', help='one name per GWAS')
    p.add_argument('--gene-results', nargs='+', help='.genes.raw files for the gene-set analysis')
    p.add_argument('--set-annot', help='gene sets: one set per line, the name followed by gene ids')
    p.add_argument('--set-cols', default=None, help='gene,set column numbers when the file has one pair per line')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--out', required=True)
    return p


def read_trait(path, kind, n_fixed, cols, np, pd, special, M):
    """-> dict(snp, chi2, n): SNPs with a usable statistic; a SNP listed more than once is
    dropped altogether and SNPs with N < 50 are dropped, as MAGMA does"""
    if kind == 'sumstats':
        head = list(pd.read_csv(path, sep=r'\s+', nrows=0).columns)
        if 'SNP' not in head or 'Z' not in head:
            raise SystemExit('%s: columns SNP and Z are required' % path)
        use = ['SNP', 'Z'] + (['N'] if 'N' in head and n_fixed is None else [])
        d = pd.read_csv(path, sep=r'\s+', usecols=use, dtype={'SNP': str})
        z = pd.to_numeric(d['Z'], errors='coerce').values.astype(float)
        chi2 = np.minimum(z * z, M.CHI_MAX)
    else:
        head = list(pd.read_csv(path, sep=r'\s+', nrows=0).columns)
        cs, cp = cols[0], cols[1]
        cn = cols[2] if len(cols) > 2 and cols[2] in head and n_fixed is None else None
        if cs not in head or cp not in head:
            raise SystemExit('%s: columns %s and %s not found' % (path, cs, cp))
        d = pd.read_csv(path, sep=r'\s+', usecols=[cs, cp] + ([cn] if cn else []), dtype={cs: str})
        d = d.rename(columns={cs: 'SNP', cp: 'P', cn: 'N'})
        pv = pd.to_numeric(d['P'], errors='coerce').values.astype(float)
        pv[(pv <= 0) | (pv > 1)] = np.nan
        chi2 = special.ndtri(0.5 * np.clip(pv, M.DBL_MIN, M.P_MAX)) ** 2       # chi-square(1) quantile
    if n_fixed is not None:
        n = np.full(len(d), float(n_fixed))
    elif 'N' in d.columns:
        n = np.floor(pd.to_numeric(d['N'], errors='coerce').values.astype(float) + 0.5)
    else:
        raise SystemExit('%s has no N column: give --n' % path)
    ok = np.isfinite(chi2) & np.isfinite(n) & (n >= M.MIN_N) & ~d['SNP'].duplicated(keep=False).values
    return dict(snp=d['SNP'].values[ok], chi2=chi2[ok], n=n[ok])


def main(argv=None):
    opt = build_parser().parse_args(argv)
    from falconer import threads
    threads.pin_blas(1)                        # parallelism is over stretches of genes (forked workers)
    import numpy as np
    import pandas as pd
    from scipy import special
    from falconer import geno, magma as M, sumstats as gss
    t0 = time.time()
    if opt.out.endswith('/') or os.path.dirname(opt.out):
        os.makedirs(opt.out if opt.out.endswith('/') else os.path.dirname(opt.out), exist_ok=True)
    logf = open(opt.out + ('magma.log' if opt.out.endswith('/') else '.log'), 'w')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
    logf.write('falconer magma ' + ' '.join(sys.argv[1:]) + '\n')

    if opt.annotate:
        if not opt.snp_loc or not opt.gene_loc:
            raise SystemExit('--annotate needs --snp-loc and --gene-loc')
        w = [float(x) for x in opt.window.split(',')]
        up, down = (w[0], w[0]) if len(w) == 1 else (w[0], w[1])
        M.annotate(opt.gene_loc, opt.snp_loc, opt.out, int(round(up * 1000)), int(round(down * 1000)),
                   ignore_strand=opt.ignore_strand, log=log)
        log('total time %.1fs' % (time.time() - t0))
        return

    files = [(f, 'sumstats') for f in _list(opt.sumstats)] + [(f, 'pval') for f in _list(opt.pval)]
    raws = _list(opt.gene_results)
    names = _list(opt.names)
    k = len(files) or len(raws)
    if names and len(names) != k or len(set(names)) != len(names):
        raise SystemExit('--names must give one distinct name per GWAS')
    single = k == 1 and not names
    if not names:
        names = [os.path.basename(f).split('.sumstats')[0].split('.genes.raw')[0] for f, _ in files] or \
                [os.path.basename(f).split('.genes.raw')[0] for f in raws]
        if len(set(names)) != len(names):
            raise SystemExit('give --names: the file names do not give distinct names')

    def prefix(nm):
        if opt.out.endswith('/'):               # a directory: <dir>/<name>.genes.out ...
            return opt.out + nm
        return opt.out if single else '%s.%s' % (opt.out, nm)

    results = None
    if files:
        if not opt.bfile or not opt.gene_annot:
            raise SystemExit('gene analysis needs --bfile and --gene-annot')
        nfix = _list(opt.n)
        if nfix and len(nfix) not in (1, k):
            raise SystemExit('--n must have one value, or one per GWAS')
        if '@' in opt.bfile:
            pre = [opt.bfile.replace('@', str(c)) for c in list(range(1, 23)) + ['X', 'Y']]
            pre = [x for x in pre if os.path.exists(x + '.bed')]
        else:
            pre = [opt.bfile]
        if not pre:
            raise SystemExit('no panel files found for ' + opt.bfile)
        # only the SNP ids of the .bim files are needed (and only until everything is indexed by position)
        beds = [geno.Bed(x, bim=pd.read_csv(x + '.bim', sep=r'\s+', header=None, usecols=[1], names=['SNP'], dtype=str,
                                            keep_default_na=False), mmap=True) for x in pre]
        pidx = M.panel_index(beds)
        for b in beds:
            b.bim = None
        genes = M.read_annot(opt.gene_annot, pidx)
        traits = []
        for i, (f, kind) in enumerate(files):
            tr = read_trait(f, kind, float(nfix[i % len(nfix)]) if nfix else None, opt.pval_cols.split(','), np, pd, special, M)
            tr['name'] = names[i]
            traits.append(M.index_trait(tr, pidx))          # SNP ids -> positions in the panel
        log('read panel index, annotation and %d GWAS in %.1fs (peak memory %.0f MB)' % (k, time.time() - t0, _peak_mb()))
        t1 = time.time()
        pidx = (None, pidx[1])                     # the ids are no longer needed
        results, info = M.gene_analysis(beds, genes, traits, threads=max(1, opt.threads), log=log, pidx=pidx)
        if not info['kernel']:
            log('WARNING: the C kernel could not be built; tail probabilities are computed in Python (slow)')
        usable = info['gene_snps'] - info['snps_failing_qc']
        for t, r in enumerate(results):
            log('%s: %d genes analysed; %d of the %d usable panel SNPs in genes have statistics'
                % (r.name, len(r.gene), info['found'][t], usable))
            note = gss.overlap_note(int(info['found'][t]), usable, r.name, 'panel SNPs in genes')
            if note:
                log(note)
        log('gene analysis: %.1fs (peak memory %.0f MB)' % (time.time() - t1, _peak_mb()))
        t1 = time.time()
        for r in results:
            M.write_genes_out(prefix(r.name) + '.genes.out', r)
            M.write_genes_raw(prefix(r.name) + '.genes.raw', r)
        log('wrote %d x (.genes.out, .genes.raw): %.1fs' % (k, time.time() - t1))
    elif raws:
        results = [M.read_genes_raw(f, nm) for f, nm in zip(raws, names)]
        log('read %d .genes.raw file(s) in %.1fs' % (k, time.time() - t0))
    else:
        raise SystemExit('nothing to do: give --annotate, --sumstats / --pval, or --gene-results')

    if opt.set_annot:
        t1 = time.time()
        sets = M.read_sets(opt.set_annot, [int(x) for x in opt.set_cols.split(',')] if opt.set_cols else None)
        for g in M.gene_set_analysis(results, sets, log=log):
            M.write_gsa(prefix(g['name']) + '.gsa.out', g)
            if g['skipped']:
                log('%s: %d set(s) skipped (collinear with the intercept)' % (g['name'], len(g['skipped'])))
        log('gene-set analysis of %d sets: %.1fs' % (len(sets), time.time() - t1))
    elif raws:
        raise SystemExit('--gene-results needs --set-annot')
    log('total time %.1fs (peak memory %.0f MB)' % (time.time() - t0, _peak_mb()))
    logf.close()


if __name__ == '__main__':
    main()
