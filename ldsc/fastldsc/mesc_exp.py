"""
MESC step 1: expression scores (run_mesc.py --compute-expscore-sumstat and
--compute-expscore-indiv), same estimators and output files as MESC.

--compute-expscore-sumstat
    MESC walks the eQTL file line by line in Python (several full passes, one more per
    chromosome), builds a DataFrame per gene and runs a small LD Score regression per
    gene through DataFrames and SVD-based least squares.  Here the file is parsed once,
    genes are index ranges, and each per-gene regression is three passes over a few
    hundred numbers in C.  Deterministic, so the outputs can be compared exactly.

--compute-expscore-indiv
    MESC launches, for every gene, PLINK (extract the cis region), PLINK (GRM), GCTA
    (REML) and PLINK (LASSO) as subprocesses communicating through temporary files.
    Those two per-gene estimates - cis-heritability and LASSO eQTL weights - are exactly
    what a TWAS weight panel holds, so this step is done by the suite's TWAS weights
    engine (fasttwas, on the shared REML and lasso of falconer): one pass over the
    expression data yields the MESC expression scores and a weight panel usable for TWAS.
    Results are deterministic for a given --seed.  They are not MESC's digits: MESC's
    own LASSO penalty is random (PLINK seeds it from the clock) and its GCTA binary stops
    short of the REML optimum.
"""
import os
import sys
from collections import OrderedDict, defaultdict

import numpy as np
import pandas as pd

from . import kernel
from . import ldscore as L
from . import regressions as reg
from . import sumstats as ss
from .util import TIMER


def _write_expscore(fname, chr_s, snp_s, bp_s, names, vals, nthreads):
    prefixes = (pd.Series(chr_s).astype(str) + '\t' + pd.Series(snp_s).astype(str) + '\t' +
                pd.Series(bp_s).astype(str)).tolist()
    L.write_ldscore(fname, ['CHR', 'SNP', 'BP'] + list(names), prefixes, vals, np.arange(len(prefixes)),
                    nthreads=nthreads, decimals=5)


# ==========================================================================
# expression scores from eQTL summary statistics
# ==========================================================================
def qbins(x, q, first=0):
    """quantile bin (first .. first + q - 1) of every value"""
    return pd.qcut(np.asarray(x, dtype=np.float64), q, labels=range(first, first + q)).astype(int)


def read_gene_sets(fname):
    gsets = OrderedDict()
    with open(fname) as f:
        for line in f:
            line = line.strip().split()
            if line:
                gsets[line[0]] = list(dict.fromkeys(line[1:]))      # unique, file order
    return gsets


def expscore_sumstat(args, log):
    nthreads = max(1, getattr(args, 'n_threads', 1) or 1)
    if args.columns:
        columns = [int(x) - 1 for x in args.columns.split(',')]
        if len(columns) != 7:
            raise ValueError('Must specify 7 column indices with --columns')
    else:
        columns = list(range(7))
    colnames = ['GENE', 'GENE_LOC', 'SNP', 'CHROM', 'BP', 'N', 'Z']
    print('Reading eQTL summary statistics')
    with TIMER('read eQTL file'):
        hdr = pd.read_csv(args.eqtl_sumstat, sep=r'\s+', nrows=0)
        if len(hdr.columns) < 7:
            raise ValueError('Not enough columns')
        use = [hdr.columns[c] for c in columns]
        try:
            raw = pd.read_csv(args.eqtl_sumstat, sep=r'\s+', header=0, usecols=use,
                              dtype={use[0]: str, use[2]: str})
        except Exception as e:
            raise ValueError(str(e) + '\nPlease double check that the proper columns in the eQTL file are specified.')
        df = pd.DataFrame({nm: raw[u].to_numpy() for nm, u in zip(colnames, use)})
        del raw
    try:
        chrom = df['CHROM'].to_numpy().astype(np.int64)
        gloc = df['GENE_LOC'].to_numpy().astype(np.int64)
        bp = df['BP'].to_numpy().astype(np.int64)
        nn = df['N'].to_numpy().astype(np.int64)
        z = df['Z'].to_numpy().astype(np.float64)
    except Exception as e:
        raise ValueError(str(e) + '\nPlease double check that the proper columns in the eQTL file are specified.')
    gene = df['GENE'].to_numpy()
    snp = df['SNP'].to_numpy()
    n_lines = len(df)
    del df
    # genes and chromosomes must come in contiguous blocks (as MESC checks)
    print('Checking that genes and chromosomes are sorted')
    gstart = np.concatenate(([0], np.nonzero(gene[1:] != gene[:-1])[0] + 1))
    gnames = gene[gstart]
    if len(set(gnames.tolist())) != len(gnames):
        raise ValueError('Genes not sorted. eQTLs for each gene must be in one continguous block.')
    gchr = chrom[gstart]
    cstart = np.concatenate(([0], np.nonzero(gchr[1:] != gchr[:-1])[0] + 1))
    if len(set(gchr[cstart].tolist())) != len(cstart):
        raise ValueError('Chromosomes not sorted. eQTLs on each chromosome must be in one contiguous block.')
    gend = np.concatenate((gstart[1:], [n_lines]))
    gsets = None
    if args.gene_sets is not None:
        gsets = read_gene_sets(args.gene_sets)
        print('{} gene sets read from {}'.format(len(gsets), args.gene_sets))
    keep_snps = pd.Index(pd.read_csv(args.keep, header=None)[0].astype(str))
    lib = kernel.load()
    total_genes = len(gstart)
    gene_num = 0
    cend = np.concatenate((cstart[1:], [len(gstart)]))
    for ci in range(len(cstart)):
        chr_ = int(gchr[cstart[ci]])
        g0, g1 = cstart[ci], cend[ci]
        r0, r1 = gstart[g0], gend[g1 - 1]
        print('Analyzing chromosome {}'.format(chr_))
        # reference LD Scores and frequencies of this chromosome
        geno_name = ss.sub_chr(args.ref_ld_chr, chr_) + '.l2.ldscore'
        s_, comp = ss.which_compression(geno_name)
        ref_ld = pd.read_csv(geno_name + s_, sep='\t', compression=comp)
        # SNP list: SNPs of this chromosome's rows (first occurrence), in the reference, by (CHR, BP)
        print('Getting SNP list')
        rows_chr = np.nonzero(chrom == chr_)[0]          # MESC scans the whole file for the chromosome
        s_chr = snp[rows_chr]
        first = ~pd.Series(s_chr).duplicated().to_numpy()
        sl_snp, sl_bp = s_chr[first], bp[rows_chr][first]
        inref = pd.Index(ref_ld['SNP'].to_numpy()).get_indexer(sl_snp) >= 0
        sl_snp, sl_bp = sl_snp[inref], sl_bp[inref]
        o = np.argsort(sl_bp, kind='stable')
        sl_snp, sl_bp = sl_snp[o], sl_bp[o]
        snp_index = pd.Index(sl_snp)
        ref_f = ref_ld[ref_ld['SNP'].isin(sl_snp)]
        ref_l2 = pd.Series(ref_f.iloc[:, 3].to_numpy(dtype=np.float64), index=ref_f['SNP'].to_numpy())
        frq = pd.read_csv(ss.sub_chr(args.frqfile_chr, chr_) + '.frq', sep=r'\s+')
        frq = frq[frq['MAF'] > 0.05]
        frq_index = pd.Index(frq['SNP'].to_numpy())
        # per-row lookups for the chromosome block
        blk_snp = snp[r0:r1]
        row_sl = snp_index.get_indexer(blk_snp)           # row in the SNP list (-1: not used)
        row_l2 = ref_l2.reindex(blk_snp).to_numpy()
        row_frq = frq_index.get_indexer(blk_snp)
        all_herit, all_summ = [], []
        with TIMER('per-gene h2cis'):
            for gi in range(g0, g1):
                a, b = gstart[gi] - r0, gend[gi] - r0
                gene_num += 1
                gname = gnames[gi]
                sl = row_sl[a:b]
                # drop duplicated SNPs (first kept), sort by BP, keep SNPs of the list
                gs = blk_snp[a:b]
                keep = np.ones(b - a, dtype=bool)
                if len(set(gs.tolist())) != (b - a):
                    keep = ~pd.Series(gs).duplicated().to_numpy()
                idx = np.nonzero(keep)[0]
                idx = idx[np.argsort(bp[r0 + a + idx], kind='stable')]
                idx = idx[sl[idx] >= 0]
                if len(idx) <= 10:
                    print('<= 10 SNPs around gene; skipping')
                    continue
                fr = row_frq[a:b][idx]
                if (fr >= 0).sum() == 0:
                    print('No SNPs match reference list; skipping')
                    continue
                infrq = np.nonzero(fr >= 0)[0]
                M_annot = np.array(fr[infrq[-1]] - fr[infrq[0]] + 1, dtype=np.float64).reshape((1, 1))
                zz = np.ascontiguousarray(z[r0 + a + idx])
                Ng = np.ascontiguousarray(nn[r0 + a + idx].astype(np.float64))
                l2 = np.ascontiguousarray(row_l2[a:b][idx])
                if lib is not None:
                    h = reg.Hsq.fast(zz, Ng, l2, l2, None, M_annot, n_blocks=10, want_lambda=False)
                else:
                    h = reg.Hsq(zz ** 2, l2[:, None], None, l2, Ng, M_annot, n_blocks=10, x_tot=l2)
                herit, herit_se = h.tot, h.tot_se
                from scipy.stats import norm
                herit_p = 2 * norm.sf(abs(herit / herit_se))     # two-sided (MESC reports half of it)
                eff = zz ** 2 / Ng - 1 / Ng
                all_herit.append([gname, chr_, herit, herit_se, herit_p])
                all_summ.append((gname, herit, sl[idx], eff))
        print('Computing expression scores for chromosome {}'.format(chr_))
        genes = [x[0] for x in all_summ]
        eqtl_herits = [x[1] for x in all_summ]
        if gsets is not None:
            gset_names = ['Cis_herit_bin_{}'.format(x) for x in range(1, args.num_bins + 1)]
            for k in gsets.keys():
                gset_names.extend(['{}_Cis_herit_bin_{}'.format(k, x) for x in range(1, args.num_gene_bins + 1)])
            gene_gset_dict = defaultdict(list)
            gene_bins = qbins(eqtl_herits, args.num_bins, 1)
            all_gset_gene_bins = qbins(eqtl_herits, args.num_gene_bins, 1)
            for ix, g in enumerate(genes):
                gene_gset_dict[g].append('Cis_herit_bin_{}'.format(gene_bins[ix]))
            gene_pos = {g: i for i, g in enumerate(genes)}
            for k, v in gsets.items():
                print('Computing expression scores for gene set: {}'.format(k))
                v = [x for x in v if x in gene_pos]
                if len(v) > 0:
                    gene_indices = np.where(np.isin(genes, v))[0]
                    v = [genes[i] for i in gene_indices]  # same order as the bins computed below
                    if len(v) == 1:
                        gset_gene_bins = all_gset_gene_bins[gene_indices]
                    else:
                        gset_gene_bins = qbins(np.array(eqtl_herits)[gene_indices], args.num_gene_bins, 1)
                    for ix, g in enumerate(v):
                        gene_gset_dict[g].append('{}_Cis_herit_bin_{}'.format(k, gset_gene_bins[ix]))
            eqtl_annot = np.zeros((len(sl_snp), len(gset_names)))
            g_annot = np.zeros((len(all_summ), len(gset_names)))
            gset_indices = dict(zip(gset_names, range(len(gset_names))))
            for j in range(len(all_summ)):
                gset_idx = [gset_indices[x] for x in gene_gset_dict[genes[j]]]
                g_annot[j, gset_idx] = 1
                for gix in gset_idx:
                    eqtl_annot[all_summ[j][2], gix] += all_summ[j][3]
            G = np.sum(g_annot, axis=0)
            ave_cis_herit = np.divide(np.dot(g_annot.T, eqtl_herits), G, out=np.zeros_like(G), where=G != 0)
            g_annot = g_annot.astype(int)
        else:
            g_annot = np.zeros((len(all_summ), args.num_bins), dtype=int)
            eqtl_annot = np.zeros((len(sl_snp), args.num_bins))
            gene_bins = qbins(eqtl_herits, args.num_bins)
            gset_names = ['Cis_herit_bin_{}'.format(x) for x in range(1, args.num_bins + 1)]
            for j in range(len(all_summ)):
                g_annot[j, gene_bins[j]] = 1
                eqtl_annot[all_summ[j][2], gene_bins[j]] += all_summ[j][3]
            G = np.sum(g_annot, axis=0)
            # the mean h2cis of each bin, as the gene-set path and expscore_indiv use (MESC
            # took the median here only)
            ave_cis_herit = [np.mean(np.array(eqtl_herits)[np.where(gene_bins == j)[0]])
                             for j in range(args.num_bins)]
        out = '{}.{}'.format(args.out, chr_)
        ga = pd.DataFrame(g_annot, columns=gset_names)
        ga.insert(0, 'Gene', genes)
        ga.to_csv(out + '.gannot.gz', sep='\t', index=False, compression='gzip')
        np.savetxt(out + '.G', G.reshape((1, len(G))), fmt='%d')
        np.savetxt(out + '.ave_h2cis', np.array(ave_cis_herit).reshape((1, len(ave_cis_herit))), fmt="%.5f")
        kk = keep_snps.get_indexer(sl_snp) >= 0
        _write_expscore(out + '.expscore.gz', np.full(int(kk.sum()), chr_), sl_snp[kk], sl_bp[kk], gset_names,
                        np.ascontiguousarray(eqtl_annot[kk]), nthreads)
        pd.DataFrame.from_records(all_herit, columns=['Gene', 'Chrom', 'h2cis', 'h2cis_se', 'h2cis_p']).to_csv(
            out + '.hsq', sep='\t', index=False, float_format='%.5f')
        print('Done chromosome {}'.format(chr_))
    print('All done!')


# ==========================================================================
# expression scores from individual-level data
# ==========================================================================
def gene_models(args, columns, keep_ids, nthreads, log=print):
    """Cis-heritability and LASSO eQTL weights of every gene on args.chr from the suite's
    TWAS weights engine (fasttwas.weights.run_batch): REML on the cis kinship (falconer.reml)
    and the lasso at the heritability-derived penalty (falconer.penreg), covariates as fixed
    effects.  The cis window is +-500 kb around the gene coordinate, SNPs restricted to
    `keep_ids`.  Also writes the weight panel <out>.<chr>.weights.{npz,pos,hsq.tsv}, which
    fasttwas assoc / post / focus can use directly.

    Returns (gene names, results): per gene ('NO_PLINK',) or (h2, se, p, None) or
    (h2, se, p, (SNP ids, weights, bias-corrected weights))."""
    import argparse
    from fasttwas import weights as tw
    expmat = args.expression_matrix
    with TIMER('read expression'):
        ex = pd.read_csv(expmat, sep=r'\s+', header=0, dtype=str, compression=ss.get_compression(expmat))
    samples = [str(c) for c in ex.columns[columns[3]:]]
    on_chr = (pd.to_numeric(ex.iloc[:, columns[1]], errors='coerce') == args.chr).values
    ex = ex[on_chr]
    gnames = ex.iloc[:, columns[0]].astype(str).values
    coords = pd.to_numeric(ex.iloc[:, columns[2]]).astype(np.int64).values
    vals = ex.iloc[:, columns[3]:].values
    # one row per distinct gene id for the engine (MESC skips repeated ids and ids with '/')
    first = {}
    for k, g in enumerate(gnames):
        if g not in first and '/' not in g:
            first[g] = k
    rows = [[str(args.chr), str(max(1, coords[k])), str(coords[k]), g] + list(vals[k]) for g, k in first.items()]
    prefix = '{}.{}.weights'.format(args.out, args.chr)
    opt = argparse.Namespace(bfile=args.exp_bfile, expr=expmat, expr_table=(samples, rows), covar=args.covariates,
                             extract=keep_ids, window=500000, out=prefix, threads=nthreads, models='lasso',
                             hsq_p=1.0, crossval=0, seed=args.seed if args.seed is not None else 1,
                             no_rdat=True)
    with TIMER('per-gene REML + LASSO (fasttwas engine)'):
        recs = tw.run_batch(opt, log=lambda *a: None)
    by_gene = {r['id']: r for r in recs}
    results = []
    for g in gnames:
        r = by_gene.get(g)
        if r is None or r['nsnp'] == 0:
            results.append(('NO_PLINK',))
            continue
        h2, se, pv = r['hsq'], r['hsq_se'], r['hsq_pv']
        out = None
        if r['status'] == 'ok' and h2 > 0:
            gr = r['gene']
            w = np.asarray(gr['W'])[:, gr['models'].index('lasso')]
            nz = np.isfinite(w) & (w != 0)
            if nz.any():
                w = w[nz]
                emp = float(np.sum(np.square(w)))
                bias = np.sqrt(h2 / emp) if emp > 0 else 0.0
                out = (np.asarray(gr['snp'])[nz], w, w * bias)
        results.append((h2, se, pv, out))
    return gnames, results


def expscore_indiv(args, log):
    nthreads = max(1, getattr(args, 'n_threads', 1) or 1)
    if args.columns:
        columns = [int(x) - 1 for x in args.columns.split(',')]
        if len(columns) != 4:
            raise ValueError('Must specify 4 column indices with --columns')
    else:
        columns = list(range(4))
    # SNPs to use: --keep list restricted to the --geno-bfile panel
    keep_snps = pd.read_csv(args.keep, header=None)
    keep_geno = pd.read_csv(args.geno_bfile + '.bim', header=None, sep=r'\s+')
    keep_snps = keep_snps[keep_snps[0].isin(keep_geno[1])]
    keep_index = pd.Index(keep_snps[0].astype(str))
    print('Analyzing chromosome {}'.format(args.chr))
    gnames, results = gene_models(args, columns, keep_index.values, nthreads)
    n_genes = len(gnames)
    all_lasso, all_herit, glist = [], [], set()
    for k in range(n_genes):
        gene = gnames[k]
        print('Estimating eQTL effect sizes for gene {} of {}: {}'.format(k + 1, n_genes, gene))
        if gene in glist:
            print('Skipping; duplicate gene')
            continue
        if '/' in gene:
            print('Skipping; "/" in gene name')
            continue
        r = results[k]
        if r[0] == 'NO_PLINK':
            print('Skipping; no SNPS around gene')
        else:
            if np.isnan(r[0]):
                print('Skipping; REML failed')
            elif not r[0] > 0:
                print('Skipping; h2cis = 0')
            elif not isinstance(r[3], tuple):
                print('Skipping; LASSO selected no SNP')
            all_herit.append([gene, args.chr, r[0], r[1], r[2]])
            if isinstance(r[3], tuple):
                all_lasso.append((gene, r[0], r[3]))
        glist.add(gene)
    if len(all_lasso) == 0:
        raise ValueError('No weights estimated; something is wrong with input data.')
    all_herit = pd.DataFrame.from_records(all_herit, columns=['Gene', 'Chrom', 'h2cis', 'h2cis_se', 'h2cis_p'])
    all_herit.to_csv('{}.{}.hsq'.format(args.out, args.chr), sep='\t', index=False, float_format='%.5f', na_rep='NA')
    with open('{}.{}.lasso'.format(args.out, args.chr), 'w') as f:
        f.write('GENE\tCHR\tSNP\tEFFECT\n')
        for gene, _, (snps, w, _) in all_lasso:
            for s_, v in zip(snps, w):
                f.write('%s\t%s\t%s\t%.8f\n' % (gene, args.chr, s_, v))
    if not args.est_lasso_only:
        array_indivs = L.PlinkFAMFile(args.geno_bfile + '.fam')
        array_snps = L.PlinkBIMFile(args.geno_bfile + '.bim')
        keep_idx = np.where((array_snps.df['CHR'] == args.chr).values &
                            (keep_index.get_indexer(array_snps.df['SNP'].astype(str).values) >= 0))[0]
        with open(os.devnull, 'w') as devnull:
            so, sys.stdout = sys.stdout, devnull
            try:
                geno = L.BedFile(args.geno_bfile + '.bed', array_indivs.n, array_snps.n, keep_snps=keep_idx,
                                 nthreads=nthreads)
            finally:
                sys.stdout = so
        gsnp = array_snps.df['SNP'].values[geno.kept_snps].astype(str)
        snp_indices = pd.Index(gsnp)
        tmp = [x for x in all_lasso if not np.isnan(x[1]) and x[1] > 0]
        lasso_herits = [x[1] for x in tmp]
        g_annot = np.zeros((len(tmp), args.num_bins), dtype=int)
        eqtl_annot = np.zeros((geno.m, args.num_bins))
        gene_bins = qbins(lasso_herits, args.num_bins)
        g_bin_names = ['Cis_herit_bin_{}'.format(x) for x in range(1, args.num_bins + 1)]
        for j in range(len(tmp)):
            g_annot[j, gene_bins[j]] = 1
            si = snp_indices.get_indexer(tmp[j][2][0])
            if (si < 0).any():
                raise KeyError(tmp[j][2][0][si < 0][0])
            eqtl_annot[si, gene_bins[j]] += np.square(tmp[j][2][2])
        ga = pd.DataFrame(g_annot, columns=g_bin_names)
        ga.insert(0, 'Gene', [x[0] for x in tmp])
        ga.to_csv('{}.{}.gannot.gz'.format(args.out, args.chr), sep='\t', index=False, compression='gzip')
        matched = all_herit.loc[all_herit['Gene'].isin(ga['Gene']), 'h2cis'].values
        G = np.sum(g_annot, axis=0)
        with np.errstate(divide='raise', invalid='raise'):
            ave = np.dot(matched, g_annot) / G
        np.savetxt('{}.{}.G'.format(args.out, args.chr), G.reshape((1, len(G))), fmt='%d')
        np.savetxt('{}.{}.ave_h2cis'.format(args.out, args.chr), ave.reshape((1, len(ave))), fmt="%.5f")
        print('Computing expression scores')
        gbp = array_snps.df['BP'].values[geno.kept_snps]
        with TIMER('expression scores (LD)'):
            block_left = L.get_block_lefts(gbp, 1e6)
            res = L.ld_scores(geno, block_left, 50, L.dense_to_csr(eqtl_annot, nthreads), args.num_bins,
                              nthreads=nthreads)
        _write_expscore('{}.{}.expscore.gz'.format(args.out, args.chr),
                        array_snps.df['CHR'].values[geno.kept_snps], gsnp, gbp, g_bin_names, res, nthreads)
    print('Done chromosome {}'.format(args.chr))
    print('All done!')
