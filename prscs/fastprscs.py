#!/usr/bin/env python3
"""
fastprscs: PRS-CS (Ge et al., Nat Commun 2019) with the outputs of the reference
implementation (github.com/getian107/PRScs) for a given --seed, several times faster
(identical files in all our comparisons; guaranteed with --linalg=exact).

Usage (PRS-CS's own options, same meaning and defaults):

falconer prscs --ref_dir=PATH_TO_REFERENCE --bim_prefix=VALIDATION_BIM_PREFIX --sst_file=SUM_STATS_FILE
                    --n_gwas=GWAS_SAMPLE_SIZE --out_dir=OUTPUT_DIR
                    [--a=PARAM_A --b=PARAM_B --phi=PARAM_PHI --n_iter=MCMC_ITERATIONS --n_burnin=MCMC_BURNIN
                     --thin=MCMC_THINNING_FACTOR --chrom=CHROM --beta_std=BETA_STD --write_psi=WRITE_PSI
                     --write_pst=WRITE_POSTERIOR_SAMPLES --seed=SEED]

Additional options:

  --n_threads=N        threads (default 1).  Results do not depend on N.
  --sst_file=A,B,...   several traits in one run, with --n_gwas=NA,NB,... (or one value) and
                       --out_dir=OUTA,OUTB,...; inputs and LD are read once.
  --phi=P1,P2,...      several values of the global shrinkage parameter in one run
                       ('auto' = learnt from the data, the default).
  --chrom_batch=K      chromosomes sampled concurrently (default: N).  Memory grows with K.
  --count_kept=TRUE    divide posterior means by the number of retained samples instead of
                       PRS-CS's int((n_iter-n_burnin)/thin), which differs when thin does not
                       divide n_burnin and n_iter (see README, "Problems found").
  --linalg=fast|exact  fast (default): the block update through a blocked lower Cholesky factor.
                       Same algebra and same random numbers as PRS-CS, different rounding; in all
                       our benchmarks the output files were byte-identical to PRS-CS's, but that
                       is an observation, not a guarantee (see README).
                       exact: the very LAPACK/BLAS calls PRS-CS makes, so the output is PRS-CS's
                       by construction; about 1.7 times slower.
  --svd_fallback=FALSE stop with "SVD did not converge" where PRS-CS does (default TRUE: redo that LD
                       block's SVD with LAPACK gesvd and print a warning).
  --stream=auto|c|numpy   where the normal and gamma variates are drawn (default auto: in the
                       compiled kernel if it reproduces NumPy's generator bit for bit here).
"""
import gc
import getopt
import os
import sys
import time

# one BLAS thread, set before NumPy is imported: the kernel parallelises over LD blocks itself,
# and PRS-CS's numbers are reproducible only for a fixed BLAS thread count
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_v] = '1'


_T0 = time.time()


def _mem(stage):
    """FASTPRSCS_TRACE=1: print elapsed time and resident / peak memory at each stage (Linux)."""
    if os.environ.get('FASTPRSCS_TRACE'):
        try:
            st = dict(l.split(':', 1) for l in open('/proc/self/status'))
            mem = 'rss %s  peak %s' % (' '.join(st['VmRSS'].split()), ' '.join(st['VmHWM'].split()))
        except (IOError, KeyError):
            mem = ''
        sys.stderr.write('[trace] %-16s %7.1f s  %s\n' % (stage, time.time() - _T0, mem))


def parse_param(argv):
    long_opts_list = ['ref_dir=', 'bim_prefix=', 'sst_file=', 'a=', 'b=', 'phi=', 'n_gwas=',
                      'n_iter=', 'n_burnin=', 'thin=', 'out_dir=', 'chrom=', 'beta_std=', 'write_psi=',
                      'write_pst=', 'seed=', 'help',
                      'n_threads=', 'chrom_batch=', 'count_kept=', 'stream=', 'linalg=', 'svd_fallback=']
    param_dict = {'ref_dir': None, 'bim_prefix': None, 'sst_file': None, 'a': 1, 'b': 0.5, 'phi': None,
                  'n_gwas': None, 'n_iter': 1000, 'n_burnin': 500, 'thin': 5, 'out_dir': None,
                  'chrom': range(1, 23), 'beta_std': 'FALSE', 'write_psi': 'FALSE', 'write_pst': 'FALSE',
                  'seed': None, 'n_threads': 1, 'chrom_batch': None, 'count_kept': 'FALSE', 'stream': 'auto',
                  'linalg': 'fast', 'svd_fallback': 'TRUE'}
    print('\n')
    if len(argv) > 0:
        try:
            opts, args = getopt.getopt(argv, "h", long_opts_list)
        except getopt.GetoptError:
            print('Option not recognized.')
            print('Use --help for usage information.\n')
            sys.exit(2)
        for opt, arg in opts:
            if opt == "-h" or opt == "--help":
                print(__doc__)
                sys.exit(0)
            elif opt == "--ref_dir": param_dict['ref_dir'] = arg
            elif opt == "--bim_prefix": param_dict['bim_prefix'] = arg
            elif opt == "--sst_file": param_dict['sst_file'] = arg
            elif opt == "--a": param_dict['a'] = float(arg)
            elif opt == "--b": param_dict['b'] = float(arg)
            elif opt == "--phi": param_dict['phi'] = arg
            elif opt == "--n_gwas": param_dict['n_gwas'] = arg
            elif opt == "--n_iter": param_dict['n_iter'] = int(arg)
            elif opt == "--n_burnin": param_dict['n_burnin'] = int(arg)
            elif opt == "--thin": param_dict['thin'] = int(arg)
            elif opt == "--out_dir": param_dict['out_dir'] = arg
            elif opt == "--chrom": param_dict['chrom'] = arg.split(',')
            elif opt == "--beta_std": param_dict['beta_std'] = arg.upper()
            elif opt == "--write_psi": param_dict['write_psi'] = arg.upper()
            elif opt == "--write_pst": param_dict['write_pst'] = arg.upper()
            elif opt == "--seed": param_dict['seed'] = int(arg)
            elif opt == "--n_threads": param_dict['n_threads'] = int(arg)
            elif opt == "--chrom_batch": param_dict['chrom_batch'] = int(arg)
            elif opt == "--count_kept": param_dict['count_kept'] = arg.upper()
            elif opt == "--stream": param_dict['stream'] = arg.lower()
            elif opt == "--linalg": param_dict['linalg'] = arg.lower()
            elif opt == "--svd_fallback": param_dict['svd_fallback'] = arg.upper()
    else:
        print(__doc__)
        sys.exit(0)

    if param_dict['ref_dir'] is None:
        print('* Please specify the directory to the reference panel using --ref_dir\n')
        sys.exit(2)
    elif param_dict['bim_prefix'] is None:
        print('* Please specify the directory and prefix of the bim file for the target dataset using --bim_prefix\n')
        sys.exit(2)
    elif param_dict['sst_file'] is None:
        print('* Please specify the summary statistics file using --sst_file\n')
        sys.exit(2)
    elif param_dict['n_gwas'] is None:
        print('* Please specify the sample size of the GWAS using --n_gwas\n')
        sys.exit(2)
    elif param_dict['out_dir'] is None:
        print('* Please specify the output directory using --out_dir\n')
        sys.exit(2)

    for key in param_dict:
        print('--%s=%s' % (key, param_dict[key]))
    print('\n')

    # several traits / phi values
    sst = param_dict['sst_file'].split(',')
    out = param_dict['out_dir'].split(',')
    ngw = [int(x) for x in param_dict['n_gwas'].split(',')]
    if len(ngw) == 1:
        ngw = ngw * len(sst)
    if len(out) != len(sst) or len(ngw) != len(sst):
        print('* --sst_file, --n_gwas and --out_dir must list the same number of traits\n')
        sys.exit(2)
    if param_dict['phi'] is None:
        phis = [None]
    else:
        phis = [None if x.lower() == 'auto' else float(x) for x in param_dict['phi'].split(',')]
    param_dict.update(sst_file=sst, out_dir=out, n_gwas=ngw, phi=phis)
    return param_dict


def main(argv=None):
    param = parse_param(sys.argv[1:] if argv is None else argv)

    import numpy as np                                    # noqa: F401  (after the thread limits)
    from fastprscs import kernel, mcmc, parse

    t00 = time.time()
    nthr = max(1, param['n_threads'])
    st = kernel.check()
    stream = param['stream']
    if stream == 'auto':
        stream = 'c' if st['rng_exact'] else 'numpy'
    if not st['rng_exact']:
        print('... note: NumPy\'s legacy generators are compiled differently on this platform; '
              'normal and gamma variates are drawn by NumPy (--stream=numpy) ...')
    if not st['quad_exact']:
        print('... note: could not bind the BLAS that np.dot uses; results can differ from PRS-CS '
              'in the last bits ...')

    _mem('imports')
    chroms = [int(c) for c in param['chrom']]
    ref = parse.Reference(param['ref_dir'], chroms)
    print('... parse reference file: %s ...' % ref.file)
    bim = parse.Bim(param['bim_prefix'], chroms)
    print('... parse bim file: %s ...' % bim.file)
    ref_ids = set()
    for c in chroms:
        ref_ids.update(ref.get(c)['SNP'])
    reader = mcmc.LDReader(ref)
    n_ref = dict((c, len(ref.get(c)['SNP'])) for c in chroms)
    n_bim = dict((c, len(bim.get(c))) for c in chroms)

    # match every trait on every requested chromosome, then let go of the raw tables
    matched = {}
    for ti, f in enumerate(param['sst_file']):
        print('... parse sumstats file: %s ...' % f)
        s = parse.Sumstats(f, keep_ids=ref_ids)
        print('... %d SNPs read from %s ...' % (s.n_read, f))
        for c in chroms:
            matched[(ti, c)] = parse.parse_sumstats(ref, bim, s, param['n_gwas'][ti], c)
        del s
    ref_file, bim_file = ref.file, bim.file
    ref.chr.clear()
    bim.chr.clear()
    del ref_ids
    gc.collect()
    _mem('inputs parsed')

    # chromosomes of similar size are sampled together
    order = sorted(chroms, key=lambda c: -n_ref[c])
    kb = param['chrom_batch'] or nthr
    kb = max(1, min(kb, len(order)))
    batches = [order[i:i + kb] for i in range(0, len(order), kb)] if kb > 1 else [[c] for c in chroms]
    multi = len(param['sst_file']) * len(param['phi']) > 1 or kb > 1

    overlap = [[0, 0] for _ in param['sst_file']]
    for batch in batches:
        chains, meta, lds = [], [], []
        for chrom in sorted(batch):
            print('##### process chromosome %d #####' % chrom)
            print('... %d SNPs on chromosome %d read from %s ...' % (n_ref[chrom], chrom, ref_file))
            print('... %d SNPs on chromosome %d read from %s ...' % (n_bim[chrom], chrom, bim_file))
            psd_method = 'svd' if param['linalg'] == 'exact' else 'eigh'
            chrom_ssts = [matched.pop((ti, chrom)) for ti in range(len(param['sst_file']))]
            for ti, sst_dict in enumerate(chrom_ssts):
                print('... %d common SNPs in the reference, sumstats, and validation set ...' % sst_dict['n_comm'])
                overlap[ti][0] += sst_dict['n_comm']
                overlap[ti][1] += sst_dict.get('n_wanted', 0)
            print('... parse reference LD on chromosome %d ...' % chrom)
            sys.stdout.flush()
            chrom_lds = reader.load_many(chrom, chrom_ssts, nthr, param['svd_fallback'] == 'TRUE',
                                         psd_method=psd_method)
            seen_lds = set()
            for ld in chrom_lds:
                if id(ld) not in seen_lds:
                    seen_lds.add(id(ld))
                    lds.append(ld)
            for ti, (sst_dict, ld) in enumerate(zip(chrom_ssts, chrom_lds)):
                for phi in param['phi']:
                    ch = mcmc.Chain(ld, sst_dict['BETA'], param['n_gwas'][ti], param['a'], param['b'], phi,
                                    param['n_iter'], param['n_burnin'], param['thin'], param['seed'],
                                    param['write_pst'] == 'TRUE', param['count_kept'] == 'TRUE',
                                    label='%s chr%d phi=%s' % (param['out_dir'][ti], chrom,
                                                               'auto' if phi is None else '%g' % phi),
                                    linalg=param['linalg'])
                    chains.append(ch)
                    meta.append((sst_dict, chrom, param['out_dir'][ti]))
        _mem('LD loaded')
        print('... MCMC ...' if not multi else '... MCMC: %d chains, %d threads ...' % (len(chains), nthr))
        if multi:
            for i, ch in enumerate(chains):
                print('    [%d] %s (%d SNPs)' % (i + 1, ch.label, ch.p))
        sys.stdout.flush()
        res = mcmc.run(chains, nthr, verbose=(2 if multi else 1), stream=stream)
        _mem('sampling done')
        for ch, (sst_dict, chrom, out_dir) in zip(chains, meta):
            ch.check()
            mcmc.write_chain(ch, sst_dict, chrom, out_dir, param['beta_std'] == 'TRUE',
                             param['write_psi'] == 'TRUE', param['write_pst'] == 'TRUE')
            if ch.phi_updt:
                if multi:
                    print('... [%s] Estimated global shrinkage parameter: %1.2e ...' % (ch.label, ch.phi_est))
                else:
                    print('... Estimated global shrinkage parameter: %1.2e ...' % ch.phi_est)
            ch.close()
        for ld in lds:
            ld.close()
        del chains, meta, lds
        gc.collect()
        print('... Done ...' if not multi else '... Done (%.1f s sampling) ...' % res['seconds'])
        print('\n')
    sys.stdout.flush()
    from falconer import sumstats as gss
    for ti, (found, wanted) in enumerate(overlap):
        note = gss.overlap_note(found, wanted, os.path.basename(param['sst_file'][ti]), 'reference SNPs of the target .bim')
        if note:
            sys.stderr.write(note + '\n')
    sys.stderr.write('fastprscs: %.1f s total\n' % (time.time() - t00))


if __name__ == '__main__':
    main()
