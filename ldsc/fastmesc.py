#!/usr/bin/env python3
'''
fastmesc: fast, output-equivalent reimplementation of MESC (mediated expression score
regression; Yao et al. 2020, https://github.com/douglasyao/mesc).  Same flags as
run_mesc.py; see README for what is done differently and what is (and is not) exactly
reproducible.
'''
import argparse
import os
import sys
import time
import traceback

MASTHEAD = "*********************************************************************\n"
MASTHEAD += "* fastmesc -- fast Mediated Expression Score Regression\n"
MASTHEAD += "* output-equivalent to MESC by Douglas Yao 2019\n"
MASTHEAD += "*********************************************************************\n"

parser = argparse.ArgumentParser()
parser.add_argument('--out', default=None, type=str)
# expression scores from individual-level data
parser.add_argument('--compute-expscore-indiv', default=False, action='store_true')
parser.add_argument('--plink-path', default=None, type=str, help='accepted for compatibility; not used')
parser.add_argument('--expression-matrix', default=None, type=str)
parser.add_argument('--exp-bfile', default=None, type=str)
parser.add_argument('--chr', default=None, type=int)
parser.add_argument('--geno-bfile', default=None, type=str)
parser.add_argument('--covariates', default=None, type=str)
parser.add_argument('--gcta-path', default=None, type=str, help='accepted for compatibility; not used')
parser.add_argument('--tmp', default=None, type=str, help='accepted for compatibility; not used')
parser.add_argument('--keep', default=None, type=str)
parser.add_argument('--est-lasso-only', default=False, action='store_true')
# expression scores from eQTL summary statistics
parser.add_argument('--compute-expscore-sumstat', default=False, action='store_true')
parser.add_argument('--eqtl-sumstat', default=None, type=str)
parser.add_argument('--gene-sets', default=None, type=str)
parser.add_argument('--columns', default=None, type=str)
parser.add_argument('--num-bins', default=5, type=int)
parser.add_argument('--num-gene-bins', default=3, type=int)
# mediated heritability
parser.add_argument('--h2med', default=None, type=str)
parser.add_argument('--exp', default=None, type=str)
parser.add_argument('--exp-chr', default=None, type=str)
parser.add_argument('--batch-size', default=100, type=int)
parser.add_argument('--ref-ld', default=None, type=str)
parser.add_argument('--ref-ld-chr', default=None, type=str)
parser.add_argument('--w-ld', default=None, type=str)
parser.add_argument('--w-ld-chr', default=None, type=str)
parser.add_argument('--frqfile', default=None, type=str)
parser.add_argument('--frqfile-chr', default=None, type=str)
parser.add_argument('--ref-ld-remove-annot', default=None, type=str)
parser.add_argument('--ref-ld-keep-annot', default=None, type=str)
parser.add_argument('--exp-remove-annot', default=None, type=str)
parser.add_argument('--exp-keep-annot', default=None, type=str)
parser.add_argument('--chisq-max', default=None, type=float)
# fastmesc only
parser.add_argument('--mesc-data', default=None, type=str,
                    help="MESC's data/ directory: supplies the same defaults as run_mesc.py for --keep "
                    '(hm3_snps.txt), --frqfile-chr, --w-ld-chr and --ref-ld-chr.')
parser.add_argument('--n-threads', default=0, type=int)
parser.add_argument('--seed', default=None, type=int,
                    help='--compute-expscore-indiv: seed of the null draws that set the LASSO penalty [1].')
parser.add_argument('--timing', default=False, action='store_true')
parser.add_argument('--quiet', default=False, action='store_true')


def main(argv=None):
    args = parser.parse_args(argv)
    if not args.out:
        raise ValueError('Must specify --out')
    if args.n_threads <= 0:
        env = os.environ.get('OMP_NUM_THREADS', '')
        try:
            args.n_threads = int(env) if env.isdigit() else len(os.sched_getaffinity(0))
        except AttributeError:
            args.n_threads = os.cpu_count() or 1
    if args.compute_expscore_indiv:
        import fastldsc  # noqa: F401  (puts the suite's shared core on the path)
        from falconer import threads
        threads.pin_blas(1)           # genes are processed by forked worker processes
    from fastldsc.util import Logger, sec_to_str, set_print_options, TIMER
    set_print_options()
    d = args.mesc_data
    if args.keep is None and d:
        args.keep = os.path.join(d, 'hm3_snps.txt')
    if args.frqfile_chr is None and d:
        args.frqfile_chr = os.path.join(d, 'frq_common/1000G.EUR.QC.')
    log = Logger(args.out, quiet=args.quiet)
    start_time = time.time()
    try:
        defaults = vars(parser.parse_args(''))
        opts = vars(args)
        non_defaults = [x for x in opts.keys() if opts[x] != defaults[x]]
        header = MASTHEAD + "Call: \n" + 'falconer mesc \\\n'
        options = ['--' + x.replace('_', '-') + ' ' + str(opts[x]) + ' \\' for x in non_defaults]
        header += '\n'.join(options).replace('True', '').replace('False', '')
        header = header[0:-1] + '\n'
        log.log(header)
        log.log('Beginning analysis at {T}'.format(T=time.ctime()))
        if args.compute_expscore_indiv and args.compute_expscore_sumstat:
            raise ValueError('Cannot set both --compute-expscore-indiv and --compute-expscore-sumstat')
        if args.compute_expscore_indiv:
            if args.expression_matrix is None:
                raise ValueError('Must specify --expression-matrix with --compute-expscore-indiv')
            if not args.exp_bfile:
                raise ValueError('Must specify --exp_bfile with --compute-expscore-indiv')
            if not args.chr:
                raise ValueError('Must specify --chr with --compute-expscore-indiv')
            if not args.geno_bfile:
                raise ValueError('Must specify --geno-bfile with --compute-expscore-indiv')
            if not args.keep:
                raise ValueError('Must specify --keep (or --mesc-data)')
            from fastldsc import mesc_exp
            mesc_exp.expscore_indiv(args, log)
        elif args.compute_expscore_sumstat:
            if not args.eqtl_sumstat:
                raise ValueError('Must specify --eqtl-sumstat with --compute-expscore-sumstat')
            if not args.ref_ld_chr and d:
                args.ref_ld_chr = os.path.join(d, '1000G_Phase3_weights_hm3_no_MHC/weights.hm3_noMHC.')
            if not (args.ref_ld_chr and args.keep and args.frqfile_chr):
                raise ValueError('Must specify --ref-ld-chr, --keep and --frqfile-chr (or --mesc-data)')
            from fastldsc import mesc_exp
            mesc_exp.expscore_sumstat(args, log)
        elif args.h2med:
            if not (args.exp or args.exp_chr):
                raise ValueError('Must specify --exp or --exp-chr with --h2med')
            if args.exp and args.exp_chr:
                raise ValueError('Cannot set both --exp and --exp-chr')
            if not (args.ref_ld_chr or args.ref_ld) and d:
                args.ref_ld_chr = os.path.join(d, 'baselineLD_v2.0_pruned/baselineLD.')
            if args.ref_ld_chr and args.ref_ld:
                raise ValueError('Cannot set both --ref-ld and --ref-ld-chr')
            if not (args.w_ld or args.w_ld_chr) and d:
                args.w_ld_chr = os.path.join(d, '1000G_Phase3_weights_hm3_no_MHC/weights.hm3_noMHC.')
            if args.w_ld and args.w_ld_chr:
                raise ValueError('Cannot set both --w-ld and --w-ld-chr')
            if not (args.ref_ld_chr or args.ref_ld) or not (args.w_ld or args.w_ld_chr):
                raise ValueError('Must specify --ref-ld[-chr] and --w-ld[-chr] (or --mesc-data)')
            from fastldsc import mesc_reg
            mesc_reg.estimate_h2med(args, log)
        else:
            print('Error: no analysis selected.')
            print('falconer mesc -h describes options.')
    except Exception:
        log.log(traceback.format_exc())
        raise
    finally:
        if args.timing:
            log.log('\nTiming (s): ' + TIMER.report(), stdout_only=True)
        log.log('Analysis finished at {T}'.format(T=time.ctime()))
        log.log('Total time elapsed: {T}'.format(T=sec_to_str(round(time.time() - start_time, 2))))
        log.close()


if __name__ == '__main__':
    main()
