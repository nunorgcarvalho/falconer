#!/usr/bin/env python3
"""
falconer twas: fast, output-equivalent reimplementation of the FUSION TWAS pipeline
(gusevlab/fusion_twas) and of FOCUS / MA-FOCUS fine-mapping (mancusolab/ma-focus).

  falconer twas convert  --weights PANEL.pos --weights_dir DIR --out PANEL.npz      (one-time)
  falconer twas assoc    ... same flags as FUSION.assoc_test.R ...
  falconer twas post     ... same flags as FUSION.post_process.R ...
  falconer twas weights  ... same flags as FUSION.compute_weights.R ...
  falconer twas focus    ... same flags as `focus finemap` ...
"""
import argparse
import sys
import time


def _assoc_parser(sub):
    p = sub.add_parser('assoc', help='TWAS association test (FUSION.assoc_test.R)')
    p.add_argument('--sumstats', required=True,
                   help='Summary statistics (SNP, A1, A2, Z). EXTENSION: comma-separated list of files.')
    p.add_argument('--out', required=True,
                   help='Output file (one per --sumstats file, comma-separated). With several '
                        'chromosomes use {chr} in the name, or .<chr>.dat is appended.')
    p.add_argument('--weights', required=True,
                   help='Weights list (.pos: WGT ID CHR P0 P1 ...) or a packed panel (.npz from `convert`)')
    p.add_argument('--weights_dir', default='', help='Directory the WGT paths are relative to')
    p.add_argument('--ref_ld_chr', required=True, help='Prefix of the reference PLINK files by chromosome')
    p.add_argument('--force_model', default=None)
    p.add_argument('--max_impute', type=float, default=0.5,
                   help='skip a gene when more than this fraction of its weight SNPs has no GWAS Z-score '
                        '(nothing is imputed here: see falconer impute)')
    p.add_argument('--min_r2pred', type=float, default=0.7, help='Ignored (no imputation in this step)')
    p.add_argument('--perm', type=int, default=0)
    p.add_argument('--perm_minp', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=None, help='Seed for --perm (FUSION permutations are unseeded)')
    p.add_argument('--chr', default=None,
                   help='Chromosome. EXTENSION: comma-separated list, or omit for all chromosomes in the panel.')
    p.add_argument('--threads', type=int, default=1, help='Genes are processed in parallel')
    p.add_argument('--coloc_P', type=float, default=None)
    p.add_argument('--GWASN', type=int, default=None)
    p.add_argument('--PANELN', default=None)
    return p


def _convert_parser(sub):
    p = sub.add_parser('convert', help='Pack a FUSION weight panel into one binary file (one-time)')
    p.add_argument('--weights', required=True, help='.pos file (WGT ID CHR P0 P1 ...)')
    p.add_argument('--weights_dir', default='', help='Directory the WGT paths are relative to')
    p.add_argument('--out', required=True, help='Output .npz')
    p.add_argument('--threads', type=int, default=8)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd')
    _convert_parser(sub)
    _assoc_parser(sub)
    from fasttwas import cli_extra
    cli_extra.add_parsers(sub)
    opt = ap.parse_args(argv)
    if opt.cmd is None:
        ap.print_help()
        return 1
    t0 = time.time()
    # genes / regions are processed in parallel threads, each with single-threaded BLAS
    import os
    import fasttwas  # noqa: F401  (puts the suite's shared core on the path)
    from falconer import threads
    threads.pin_blas(1)
    if opt.cmd == 'convert':
        from fasttwas import panel
        panel.convert(opt.weights, opt.weights_dir, opt.out, opt.threads)
    elif opt.cmd == 'assoc':
        from fasttwas import assoc
        assoc.run(opt)
    else:
        cli_extra.dispatch(opt)
    sys.stderr.write('fasttwas %s: %.2fs\n' % (opt.cmd, time.time() - t0))
    return 0


if __name__ == '__main__':
    sys.exit(main())
