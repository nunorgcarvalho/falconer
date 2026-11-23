#!/usr/bin/env python3
'''
falconer pops: polygenic priority scores (PoPS, Weeks et al. 2023) for one or many traits.

  falconer pops --gene-annot-path gene_annot.txt --features native_dir \\
                --magma-prefix scz,prad,height --control-features-path control.txt \\
                --out-prefix out [--loco] [--threads 8]
  falconer pops munge --feature-mat-prefix pops_features --num-feature-chunks 12 --out native_dir

Inputs, as the published pops.py: a gene annotation (ENSGID CHR TSS), MAGMA gene results
(<prefix>.genes.out and <prefix>.genes.raw) for each trait, and the gene x feature matrix, either
as written by the published munge_feature_directory.py (--feature-mat-prefix, --num-feature-chunks)
or in the suite's own one-file layout (--features; made once by `falconer pops munge`).

Outputs, for each trait, the three files of the published program with the same columns:
    <out>.preds  <out>.coefs  <out>.marginals          one trait and no --names
    <out>.<name>.preds ...                             several traits (names: --names or the file names)
With --loco (every chromosome) or --loco-chr (the ones listed) each chromosome is also left out in
turn of the covariate projection, the feature selection and the ridge fit:
    <out>[.<name>].loco.preds     ENSGID CHR PoPS_Score Y Y_proj: score of each gene from the fit that
                                  did not see its chromosome
    <out>[.<name>].loco.coefs     one row per left-out chromosome and parameter
    <out>[.<name>].loco_chr<c>.{preds,coefs,marginals}   with --loco-write-folds: what the published
                                  program writes when run with the three --*_chromosomes options set
                                  to all chromosomes but <c>

Method and what is done differently from the published program: falconer/pops.py and pops/README.md.
Only the default model (ridge) and MAGMA input are implemented (no --y_path, lasso, linreg,
forward stepwise selection).  Options are accepted with dashes or underscores.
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
    add('--gene-annot-path', required=True, help='gene annotation with columns ENSGID, CHR, TSS')
    add('--features', default=None, help='feature matrix in the native layout (directory made by `falconer pops munge`)')
    add('--feature-mat-prefix', default=None, help='feature matrix as written by munge_feature_directory.py')
    add('--num-feature-chunks', type=int, default=None)
    add('--magma-prefix', nargs='+', required=True, help='one prefix per trait (spaces or commas)')
    add('--names', nargs='+', default=None, help='trait names for the output files')
    add('--out-prefix', required=True)
    add('--use-magma-covariates', dest='use_cov', action='store_true', default=True)
    add('--ignore-magma-covariates', dest='use_cov', action='store_false')
    add('--use-magma-error-cov', dest='use_err', action='store_true', default=True)
    add('--ignore-magma-error-cov', dest='use_err', action='store_false')
    add('--project-out-covariates-chromosomes', nargs='*', default=None)
    add('--project-out-covariates-remove-hla', dest='hla_project', action='store_true', default=True)
    add('--project-out-covariates-keep-hla', dest='hla_project', action='store_false')
    add('--subset-features-path', default=None)
    add('--control-features-path', default=None)
    add('--feature-selection-chromosomes', nargs='*', default=None)
    add('--feature-selection-p-cutoff', type=float, default=0.05)
    add('--feature-selection-max-num', type=int, default=None)
    add('--feature-selection-remove-hla', dest='hla_select', action='store_true', default=True)
    add('--feature-selection-keep-hla', dest='hla_select', action='store_false')
    add('--training-chromosomes', nargs='*', default=None)
    add('--training-remove-hla', dest='hla_train', action='store_true', default=True)
    add('--training-keep-hla', dest='hla_train', action='store_false')
    add('--method', default='ridge', choices=['ridge'])
    add('--loco', action='store_true', help='also leave each chromosome out in turn')
    add('--loco-chr', nargs='+', default=None, help='leave only these chromosomes out')
    add('--loco-write-folds', action='store_true', help='write the three files of every left-out chromosome')
    add('--error-cov-ridge', type=float, default=None,
        help='use this ridge on the error covariance for every trait instead of the published rule (which depends '
             'on var(Z) of each trait); traits with the same MAGMA correlations then share the whitened features')
    add('--chunk', type=int, default=512, help='features whitened at a time')
    add('--default-malloc', action='store_true',
        help='do not change the C allocator settings (see falconer.pops.keep_freed_memory)')
    add('--threads', type=int, default=1)
    add('--verbose', action='store_true')
    add('--no-verbose', dest='verbose', action='store_false')
    add('--random-seed', type=int, default=42, help='accepted for compatibility; nothing here is random')
    return p


def munge(argv):
    p = argparse.ArgumentParser(prog='falconer pops munge', description='convert a munged PoPS feature matrix to '
                                'the native one-file layout')
    p.add_argument('--feature-mat-prefix', '--feature_mat_prefix', required=True)
    p.add_argument('--num-feature-chunks', '--num_feature_chunks', type=int, required=True)
    p.add_argument('--chunk', type=int, default=1000, help='features per block of the native file')
    p.add_argument('--out', required=True, help='directory to create')
    a = p.parse_args(argv)
    from falconer import pops as P
    t0 = time.time()
    st = P.FeatureStore(prefix=a.feature_mat_prefix, num_chunks=a.num_feature_chunks)
    nb = P.write_native(st, a.out, a.chunk)
    print('%d genes x %d features, %.2f GB written to %s in %.1fs' % (st.n, st.p, nb / 1e9, a.out, time.time() - t0))


def _names(v):
    return None if v is None else [x for item in v for x in str(item).split(',') if x != '']


def fmt(x):
    return '' if x != x else repr(float(x))


def write_trait(P, prefix, annot, store, res, loco, write_folds):
    import numpy as np
    import pandas as pd
    cols = store.cols

    def three(pre, r):
        d = {'ENSGID': store.rows, 'PoPS_Score': r['pred'], 'Y': r['y']}
        if r['y_proj'] is not None:
            d['Y_proj'] = r['y_proj']
            d['project_out_covariates_gene'] = r['flags'][0]
        d['feature_selection_gene'] = r['flags'][1]
        d['training_gene'] = r['flags'][2]
        pd.DataFrame(d).to_csv(pre + '.preds', sep='\t', index=False)
        with open(pre + '.coefs', 'w') as f:
            f.write('parameter\tbeta\nMETHOD\tRidgeCV\nSELECTED_CV_ALPHA\t%r\nBEST_CV_SCORE\t%r\n' % (r['alpha'], r['score']))
            f.write(''.join('%s\t%r\n' % (cols[j], float(b)) for j, b in zip(r['features'], r['coef'])))
        m = r['marginals']
        pd.DataFrame({'beta': m[:, 0], 'se': m[:, 1], 'pval': m[:, 2], 'r2': m[:, 3], 'selected': r['selected']},
                     index=cols).to_csv(pre + '.marginals', sep='\t')
    three(prefix, res)
    if loco:
        chrom, pred, yproj = P.loco_scores(annot, store, res, loco)
        d = {'ENSGID': store.rows, 'CHR': chrom, 'PoPS_Score': pred, 'Y': res['y']}
        if res['y_proj'] is not None:
            d['Y_proj'] = yproj
        pd.DataFrame(d).to_csv(prefix + '.loco.preds', sep='\t', index=False)
        with open(prefix + '.loco.coefs', 'w') as f:
            f.write('CHR_OUT\tparameter\tbeta\n')
            for c in loco:
                r = res['folds'][c]
                f.write('%s\tSELECTED_CV_ALPHA\t%r\n%s\tBEST_CV_SCORE\t%r\n' % (c, r['alpha'], c, r['score']))
                f.write(''.join('%s\t%s\t%r\n' % (c, cols[j], float(b)) for j, b in zip(r['features'], r['coef'])))
        if write_folds:
            for c in loco:
                three('%s.loco_chr%s' % (prefix, c), res['folds'][c])


_G = {}


def _sink(t, r):
    """write the files of trait t (runs in the process that fitted it); returns the log line"""
    from falconer import pops as P
    g = _G
    write_trait(P, g['prefix'][t], g['annot'], g['store'], r, g['opt'].loco, g['write_folds'])
    return ('%s: error-covariance ridge %.6g, %d features selected, penalty %.6g, leave-one-out score %.6g%s'
            % (g['names'][t], r['ridge'], len(r['features']), r['alpha'], r['score'],
               ''.join('; chr%s out: %d features, penalty %.4g' % (c, len(f['features']), f['alpha'])
                       for c, f in r['folds'].items()) if g['verbose'] else
               ('; %d folds' % len(r['folds']) if r['folds'] else '')))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == 'munge':
        return munge(argv[1:])
    a = build_parser().parse_args(argv)
    prefixes = _names(a.magma_prefix)
    names = _names(a.names)
    if (a.features is None) == (a.feature_mat_prefix is None):
        raise SystemExit('give either --features (native directory) or --feature-mat-prefix with --num-feature-chunks')
    if a.feature_mat_prefix is not None and a.num_feature_chunks is None:
        raise SystemExit('--feature-mat-prefix needs --num-feature-chunks')
    if names is None:
        names = [os.path.basename(x) for x in prefixes]
        single = len(prefixes) == 1
    else:
        single = False
    if len(names) != len(prefixes) or len(set(names)) != len(names):
        raise SystemExit('--names must give one distinct name per --magma-prefix')
    from falconer import threads
    threads.pin_blas(1)                      # parallelism is over feature blocks, folds and traits (forked workers)
    import numpy as np
    from falconer import pops as P
    if not a.default_malloc:
        P.keep_freed_memory()
    t0 = time.time()
    annot = P.GeneAnnot(a.gene_annot_path)
    for k in ('project_out_covariates_chromosomes', 'feature_selection_chromosomes', 'training_chromosomes'):
        v = getattr(a, k)
        if v is not None and not set(v) <= set(annot.chromosomes):
            raise SystemExit('invalid --%s' % k.replace('_', '-'))
    loco = []
    if a.loco or a.loco_chr:
        loco = _names(a.loco_chr) if a.loco_chr else list(annot.chromosomes)
        if not set(loco) <= set(annot.chromosomes):
            raise SystemExit('--loco-chr: unknown chromosome')

    def listfile(path):
        return None if path is None else set(open(path).read().split())
    opt = P.Options(use_covariates=a.use_cov, use_error_cov=a.use_err, chr_project=a.project_out_covariates_chromosomes,
                    chr_select=a.feature_selection_chromosomes, chr_train=a.training_chromosomes,
                    hla_project=a.hla_project, hla_select=a.hla_select, hla_train=a.hla_train,
                    p_cutoff=a.feature_selection_p_cutoff, max_num=a.feature_selection_max_num,
                    subset=listfile(a.subset_features_path), control=listfile(a.control_features_path), loco=loco,
                    fold_tables=a.loco_write_folds, fixed_ridge=a.error_cov_ridge, width=a.chunk)
    store = P.FeatureStore(native=a.features) if a.features else P.FeatureStore(prefix=a.feature_mat_prefix,
                                                                             num_chunks=a.num_feature_chunks)
    magmas = [P.Magma(x) for x in prefixes]
    par = max(1, a.threads)
    print('%d trait(s); %d genes x %d features; inputs read in %.1fs' % (len(magmas), store.n, store.p, time.time() - t0), flush=True)
    _G.update(annot=annot, store=store, opt=opt, names=names, verbose=a.verbose, write_folds=a.loco_write_folds,
              prefix=[a.out_prefix if single else '%s.%s' % (a.out_prefix, nm) for nm in names])
    log = open(a.out_prefix + '.log', 'w')
    log.write(' '.join(sys.argv) + '\n')
    lines, groups = P.run(annot, store, magmas, opt, _sink, threads=par,
                          log=(lambda s: print(s, flush=True)) if a.verbose else None)
    lines.insert(0, '%d trait(s) in %d group(s) sharing the whitening' % (len(magmas), len(groups)))
    for ln in lines:
        print(ln)
        log.write(ln + '\n')
    msg = 'done in %.1fs' % (time.time() - t0)
    print(msg)
    log.write(msg + '\n')
    log.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
