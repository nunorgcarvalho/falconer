#!/usr/bin/env python3
'''
fastldsc: a fast, output-equivalent reimplementation of LD Score regression
(ldsc.py by Bulik-Sullivan & Finucane).  Same flags as ldsc.py, plus a few
extensions for running many annotations / many traits at once (see README).
'''
import argparse
import os
import sys
import time
import traceback

__version__ = '0.1.0'

MASTHEAD = "*********************************************************************\n"
MASTHEAD += "* fastldsc {V} -- fast LD Score Regression\n".format(V=__version__)
MASTHEAD += "* output-equivalent to LDSC (C) 2014-2019 Bulik-Sullivan and Finucane\n"
MASTHEAD += "* GNU General Public License v3\n"
MASTHEAD += "*********************************************************************\n"

parser = argparse.ArgumentParser()
parser.add_argument('--out', default='ldsc', type=str, help='Output filename prefix.')
# LD Score estimation
parser.add_argument('--bfile', default=None, type=str, help='Prefix for Plink .bed/.bim/.fam file')
parser.add_argument('--l2', default=False, action='store_true', help='Estimate l2.')
parser.add_argument('--extract', default=None, type=str)
parser.add_argument('--keep', default=None, type=str)
parser.add_argument('--ld-wind-snps', default=None, type=int)
parser.add_argument('--ld-wind-kb', default=None, type=float)
parser.add_argument('--ld-wind-cm', default=None, type=float)
parser.add_argument('--print-snps', default=None, type=str)
parser.add_argument('--annot', default=None, type=str,
                    help='Annotation file. EXTENSION: a comma-separated list of files (with a '
                    'matching comma-separated --out list) computes LD Scores for all of them in '
                    'one pass over the genotypes.')
parser.add_argument('--thin-annot', action='store_true', default=False)
parser.add_argument('--cts-bin', default=None, type=str)
parser.add_argument('--cts-breaks', default=None, type=str)
parser.add_argument('--cts-names', default=None, type=str)
parser.add_argument('--per-allele', default=False, action='store_true')
parser.add_argument('--pq-exp', default=None, type=float)
parser.add_argument('--no-print-annot', default=False, action='store_true')
parser.add_argument('--maf', default=None, type=float)
# regressions
parser.add_argument('--h2', default=None, type=str,
                    help='.sumstats[.gz] file. EXTENSION: a comma-separated list (or @file with one '
                    'path per line) runs every trait against the same reference in one process.')
parser.add_argument('--h2-cts', default=None, type=str)
parser.add_argument('--rg', default=None, type=str,
                    help='Comma-separated list of .sumstats files (first vs. the rest, as in LDSC).')
parser.add_argument('--rg-all-pairs', default=False, action='store_true',
                    help='EXTENSION: with --rg, estimate rg for every pair of traits.')
parser.add_argument('--ref-ld', default=None, type=str)
parser.add_argument('--ref-ld-chr', default=None, type=str)
parser.add_argument('--w-ld', default=None, type=str)
parser.add_argument('--w-ld-chr', default=None, type=str)
parser.add_argument('--overlap-annot', default=False, action='store_true')
parser.add_argument('--print-coefficients', default=False, action='store_true')
parser.add_argument('--frqfile', type=str)
parser.add_argument('--frqfile-chr', type=str)
parser.add_argument('--no-intercept', action='store_true')
parser.add_argument('--intercept-h2', action='store', default=None)
parser.add_argument('--intercept-gencov', action='store', default=None)
parser.add_argument('--M', default=None, type=str)
parser.add_argument('--two-step', default=None, type=float)
parser.add_argument('--chisq-max', default=None, type=float)
parser.add_argument('--ref-ld-chr-cts', default=None, type=str)
parser.add_argument('--print-all-cts', action='store_true', default=False)
parser.add_argument('--print-cov', default=False, action='store_true')
parser.add_argument('--print-delete-vals', default=False, action='store_true')
parser.add_argument('--chunk-size', default=50, type=int)
parser.add_argument('--pickle', default=False, action='store_true')
parser.add_argument('--yes-really', default=False, action='store_true')
parser.add_argument('--invert-anyway', default=False, action='store_true')
parser.add_argument('--n-blocks', default=200, type=int)
parser.add_argument('--not-M-5-50', default=False, action='store_true')
parser.add_argument('--return-silly-things', default=False, action='store_true')
parser.add_argument('--no-check-alleles', default=False, action='store_true')
parser.add_argument('--samp-prev', default=None)
parser.add_argument('--pop-prev', default=None)
# fastldsc-only
parser.add_argument('--n-threads', default=0, type=int,
                    help='Threads (default: OMP_NUM_THREADS / all visible cores).')
parser.add_argument('--no-summary', default=False, action='store_true',
                    help='--l2: skip the LD Score / annotation summary tables in the log.')
parser.add_argument('--cache-dir', default=None, type=str,
                    help='Directory for binary caches of parsed reference files '
                    '(LD Scores, annotation overlap). Reused by later runs.')
parser.add_argument('--timing', default=False, action='store_true',
                    help='Print a per-stage timing breakdown.')
parser.add_argument('--quiet', default=False, action='store_true')


def main(argv=None):
    args = parser.parse_args(argv)
    if args.out is None:
        raise ValueError('--out is required.')
    is_l2 = args.bfile is not None
    # Thread budget.  When many traits / pairs / cell types run in parallel, each worker
    # must use a single BLAS thread; this has to be decided before NumPy is imported.
    many = (not is_l2) and ((args.h2 and (',' in args.h2 or args.h2.startswith('@'))) or
                            args.rg_all_pairs or args.h2_cts)
    if args.n_threads <= 0:
        env = os.environ.get('OMP_NUM_THREADS', '')
        try:
            args.n_threads = int(env) if env.isdigit() else len(os.sched_getaffinity(0))
        except AttributeError:
            args.n_threads = os.cpu_count() or 1
    blas = 1 if many else args.n_threads
    if blas and 'numpy' not in sys.modules:
        for v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                  'FLEXIBLAS_NUM_THREADS', 'BLIS_NUM_THREADS'):
            if v == 'OMP_NUM_THREADS' and is_l2:
                continue
            os.environ[v] = str(blas)
    from fastldsc.util import Logger, sec_to_str, set_print_options
    set_print_options()
    log = Logger(args.out.split(',') if is_l2 else args.out, quiet=args.quiet)
    start_time = time.time()
    try:
        defaults = vars(parser.parse_args(''))
        opts = vars(args)
        non_defaults = [x for x in opts.keys() if opts[x] != defaults[x]]
        header = MASTHEAD
        header += "Call: \n"
        header += 'falconer ldsc \\\n'
        options = ['--' + x.replace('_', '-') + ' ' + str(opts[x]) + ' \\' for x in non_defaults]
        header += '\n'.join(options).replace('True', '').replace('False', '')
        header = header[0:-1] + '\n'
        log.log(header)
        log.log('Beginning analysis at {T}'.format(T=time.ctime()))
        if args.n_blocks <= 1:
            raise ValueError('--n-blocks must be an integer > 1.')
        if is_l2:
            if args.annot is not None and args.extract is not None:
                raise ValueError('--annot and --extract are currently incompatible.')
            if args.cts_bin is not None and args.extract is not None:
                raise ValueError('--cts-bin and --extract are currently incompatible.')
            if args.annot is not None and args.cts_bin is not None:
                raise ValueError('--annot and --cts-bin are currently incompatible.')
            if (args.cts_bin is not None) != (args.cts_breaks is not None):
                raise ValueError('Must set both or neither of --cts-bin and --cts-breaks.')
            if args.per_allele and args.pq_exp is not None:
                raise ValueError('Cannot set both --per-allele and --pq-exp (--per-allele is '
                                 'equivalent to --pq-exp 1).')
            if args.per_allele:
                args.pq_exp = 1
            from fastldsc import ldscore
            ldscore.ldscore(args, log)
        elif (args.h2 or args.rg or args.h2_cts) and (args.ref_ld or args.ref_ld_chr) and \
                (args.w_ld or args.w_ld_chr):
            if args.h2 is not None and args.rg is not None:
                raise ValueError('Cannot set both --h2 and --rg.')
            if args.ref_ld and args.ref_ld_chr:
                raise ValueError('Cannot set both --ref-ld and --ref-ld-chr.')
            if args.w_ld and args.w_ld_chr:
                raise ValueError('Cannot set both --w-ld and --w-ld-chr.')
            if (args.samp_prev is not None) != (args.pop_prev is not None):
                raise ValueError('Must set both or neither of --samp-prev and --pop-prev.')
            if not args.overlap_annot or args.not_M_5_50:
                if args.frqfile is not None or args.frqfile_chr is not None:
                    log.log('The frequency file is unnecessary and is being ignored.')
                    args.frqfile = None
                    args.frqfile_chr = None
            if args.overlap_annot and not args.not_M_5_50:
                if not ((args.frqfile and args.ref_ld) or (args.frqfile_chr and args.ref_ld_chr)):
                    raise ValueError('Must set either --frqfile and --ref-ld or --frqfile-chr and '
                                     '--ref-ld-chr')
            from fastldsc import sumstats
            if args.rg:
                sumstats.estimate_rg(args, log)
            elif args.h2:
                sumstats.estimate_h2(args, log)
            elif args.h2_cts:
                sumstats.cell_type_specific(args, log)
        else:
            print(header)
            print('Error: no analysis selected.')
            print('falconer ldsc -h describes options.')
    except Exception:
        log.log(traceback.format_exc())
        raise
    finally:
        if args.timing and not is_l2:
            from fastldsc.util import TIMER
            log.log('\nTiming (s): ' + TIMER.report(), stdout_only=True)
        log.log('Analysis finished at {T}'.format(T=time.ctime()))
        time_elapsed = round(time.time() - start_time, 2)
        log.log('Total time elapsed: {T}'.format(T=sec_to_str(time_elapsed)))
        log.close()


if __name__ == '__main__':
    main()
