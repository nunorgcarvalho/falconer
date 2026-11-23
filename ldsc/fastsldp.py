#!/usr/bin/env python3
'''
fastsldp: fast reimplementation of signed LD profile regression (SLDP; Reshef et al.
2018, https://github.com/yakirr/sldp).  Sub-commands and flags mirror SLDP's four
programs; file formats are the same, so the steps can be mixed with the original's.

  falconer sldp preprocessrefpanel --config cfg.json [--chroms ...]
  falconer sldp preprocessannot    --config cfg.json --sannot-chr A. B. ...
  falconer sldp preprocesspheno    --config cfg.json --sumstats-stem trait
  falconer sldp sldp               --config cfg.json --pss-chr trait.KG3.95/ --sannot-chr A. \
                                 --outfile-stem out [--seed 0]

Additions: --n-threads; several traits in one `sldp` run (--pss-chr a/ b/ c/ or
--sumstats-stem a b c); `preprocessrefpanel --no-R2` (the R2 decomposition is only used
by non-default --weights).
'''
import argparse
import json
import os
import sys
import time


def add_default_params(args):
    if args.config is not None:
        with open(args.config, 'r') as f:
            config = {k.replace('-', '_'): v for k, v in json.load(f).items()}
        config.update({k: v for k, v in args.__dict__.items()
                       if (v is not None and v != []) or k not in config.keys()})
        args.__dict__ = config


def _common(p, keys):
    p.add_argument('--chroms', nargs='+', default=list(range(1, 23)), type=int)
    p.add_argument('--config', default=None)
    p.add_argument('--n-threads', default=0, type=int, help='0 = all available cores')
    p.add_argument('--timing', default=False, action='store_true')
    for k in keys:
        p.add_argument('--' + k, default=None)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd')
    sub.required = True

    p = sub.add_parser('preprocessrefpanel')
    p.add_argument('--spectrum-percent', type=float, default=95)
    p.add_argument('--no-R2', default=False, action='store_true',
                   help='skip the R2 decomposition (only needed for non-default --weights)')
    _common(p, ['svd-stem', 'bfile-chr', 'print-snps', 'ld-blocks'])

    p = sub.add_parser('preprocessannot')
    p.add_argument('--sannot-chr', nargs='+', required=True)
    p.add_argument('--alpha', type=float, default=-1)
    _common(p, ['bfile-chr', 'print-snps', 'ld-blocks'])

    p = sub.add_parser('preprocesspheno')
    p.add_argument('--sumstats-stem', required=True, nargs='+')
    p.add_argument('--refpanel-name', default='KG3.95')
    p.add_argument('-no-M-5-50', default=False, action='store_true')
    p.add_argument('--set-h2g', default=None, type=float)
    _common(p, ['bfile-chr', 'svd-stem', 'print-snps', 'ldscores-chr', 'ld-blocks'])

    p = sub.add_parser('sldp')
    p.add_argument('--outfile-stem', required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--pss-chr', default=None, nargs='+')
    g.add_argument('--sumstats-stem', default=None, nargs='+')
    p.add_argument('--sannot-chr', nargs='+', required=True)
    p.add_argument('--verbose-thresh', default=0., type=float)
    p.add_argument('-fastp', default=False, action='store_true')
    p.add_argument('-bothp', default=False, action='store_true')
    p.add_argument('--T', type=int, default=1000000)
    p.add_argument('--jk-blocks', type=int, default=300)
    p.add_argument('--weights', default='Winv_ahat_h')
    p.add_argument('--seed', default=None, type=int)
    p.add_argument('--stat', default='sum')
    p.add_argument('--chi2-thresh', default=0, type=float)
    p.add_argument('--background-sannot-chr', nargs='+', default=[])
    p.add_argument('--refpanel-name', default='KG3.95')
    p.add_argument('--alpha', type=float, default=-1)
    p.add_argument('-no-M-5-50', default=False, action='store_true')
    p.add_argument('--set-h2g', default=None, type=float)
    _common(p, ['svd-stem', 'bfile-reg-chr', 'ld-blocks', 'bfile-chr', 'print-snps', 'ldscores-chr'])
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    cmd = args.cmd
    print('=====')
    print(' '.join(sys.argv))
    print('=====')
    add_default_params(args)
    nt = args.n_threads
    if not nt or nt <= 0:
        try:
            nt = len(os.sched_getaffinity(0))
        except AttributeError:
            nt = os.cpu_count() or 1
    args.n_threads = nt
    # chromosomes / blocks are processed in parallel by this program: one BLAS thread each
    import fastldsc  # noqa: F401  (puts the suite's shared core on the path)
    from falconer import threads
    threads.pin_blas(1)
    from fastldsc import sldp as S
    from fastldsc.util import TIMER
    t0 = time.time()
    args.chroms = list(args.chroms)

    if cmd == 'preprocessrefpanel':
        S.preprocessrefpanel(args)
    elif cmd == 'preprocessannot':
        S.preprocessannot(args)
    elif cmd == 'preprocesspheno':
        stems = args.sumstats_stem
        for s in stems:
            args.sumstats_stem = s
            S.preprocesspheno(args)
    else:
        if args.sumstats_stem is not None:                 # as SLDP: preprocess when needed
            pss = []
            for s in args.sumstats_stem:
                d = s + '.' + args.refpanel_name + '/'
                if not all(os.path.exists(d + str(c) + '.pss.gz') for c in args.chroms) or \
                        not os.path.exists(d + 'info'):
                    print('preprocessing', s)
                    a2 = argparse.Namespace(**dict(args.__dict__, sumstats_stem=s, chroms=list(range(1, 23))))
                    S.preprocesspheno(a2)
                pss.append(d)
            args.pss_chr = pss
        todo = [s for s in args.background_sannot_chr + args.sannot_chr
                if not all(os.path.exists(s + str(c) + '.RV.gz') for c in args.chroms)]
        if todo:
            print('preprocessing annotations', todo)
            S.preprocessannot(argparse.Namespace(**dict(args.__dict__, sannot_chr=todo)))
        S.sldp(args)
    if args.timing:
        print('timing:', TIMER.report())
    print('total time: %.1fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
