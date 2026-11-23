"""Parsers / dispatch for the subcommands implemented in their own modules."""


def add_parsers(sub):
    p = sub.add_parser('post', help='Joint / conditional analysis (FUSION.post_process.R)')
    p.add_argument('--input', required=True, help='TWAS output file(s); {chr} is replaced by the chromosome')
    p.add_argument('--out', required=True)
    p.add_argument('--sumstats', default=None)
    p.add_argument('--ref_ld_chr', required=True)
    p.add_argument('--weights', default=None,
                   help='Packed panel (.npz) holding the weights named in FILE (else the .RDat files are read)')
    p.add_argument('--weights_dir', default='')
    p.add_argument('--minp_input', type=float, default=1.0)
    p.add_argument('--max_r2', type=float, default=0.90)
    p.add_argument('--min_r2', type=float, default=0.05)
    p.add_argument('--locus_win', type=float, default=100e3)
    p.add_argument('--max_cz_increase', type=float, default=1.96)
    p.add_argument('--omnibus', action='store_true')
    p.add_argument('--omnibus_corr', default=None)
    p.add_argument('--save_loci', action='store_true')
    p.add_argument('--chr', required=True, help='Chromosome (EXTENSION: comma-separated list)')
    p.add_argument('--verbose', type=int, default=1)
    p.add_argument('--zthresh', type=float, default=0.0)


    f = sub.add_parser('focus', help='FOCUS / MA-FOCUS fine-mapping (`focus finemap`)')
    f.add_argument('gwas', help='GWAS summary data (CHR SNP BP A1 A2 Z [P]); populations separated by ":"')
    f.add_argument('ref', help='Reference PLINK fileset(s); populations separated by ":"')
    f.add_argument('weights', help='Weight database(s): FOCUS sqlite .db, or a packed FUSION panel .npz')
    f.add_argument('--weights_dir', default='')
    f.add_argument('--locations', default=None)
    f.add_argument('--trait', default='trait')
    f.add_argument('--chr', default=None)
    f.add_argument('--start', default=None)
    f.add_argument('--stop', default=None)
    f.add_argument('--all-gwas-sig', default=False)
    f.add_argument('--tissue', default=None)
    f.add_argument('--strict-tissue', action='store_true')
    f.add_argument('--p-threshold', default=5e-8, type=float)
    f.add_argument('--ridge-term', default=0.1, type=float)
    f.add_argument('--intercept', action='store_true', default=False)
    f.add_argument('--max-genes', type=int, default=3)
    f.add_argument('--finemap', choices=['focus', 'susie'], default='focus',
                   help='posterior over causal genes: focus = enumerate gene sets of up to --max-genes '
                        '(FOCUS); susie = SuSiE on the gene-level statistics (one population; any '
                        'number of genes, up to --susie-L causal)')
    f.add_argument('--susie-L', type=int, default=10)
    f.add_argument('--prior-prob', default='gencode38')
    f.add_argument('--credible-level', type=float, default=0.9)
    f.add_argument('--min-r2pred', type=float, default=0.7, help='Ignored (no imputation in this step)')
    f.add_argument('--max-impute', type=float, default=0.5,
                   help='drop a model when more than this fraction of its SNPs has no GWAS statistic '
                        '(nothing is imputed here: see falconer impute)')
    f.add_argument('-q', '--quiet', default=False, action='store_true')
    f.add_argument('--verbose', default=False, action='store_true')
    f.add_argument('-o', '--output', default='FOCUS')


    w = sub.add_parser('weights', help='Compute expression weights (FUSION.compute_weights.R)')
    w.add_argument('--bfile', required=True,
                   help='PLINK prefix: cis genotypes of one gene (FUSION mode), or with --expr a whole '
                        'chromosome / genome ({chr} is replaced by the chromosome)')
    w.add_argument('--out', required=True,
                   help='Output prefix (OUT.wgt.RDat); with --expr a directory name: OUT/<id>.wgt.RDat, '
                        'OUT.pos, OUT.npz (packed panel) and OUT.hsq.tsv are written')
    w.add_argument('--tmp', default=None, help='Ignored (no temporary files are needed)')
    w.add_argument('--pheno', default=None, help='Phenotype file (FID IID value) [taken from the .fam otherwise]')
    w.add_argument('--covar', default=None, help='Quantitative covariates (PLINK format, with header)')
    w.add_argument('--resid', action='store_true', help='Also regress the covariates out of the genotypes')
    w.add_argument('--hsq_p', type=float, default=0.01)
    w.add_argument('--hsq_set', type=float, default=None)
    w.add_argument('--crossval', type=float, default=5)
    w.add_argument('--verbose', type=int, default=1)
    w.add_argument('--noclean', action='store_true', help='Ignored')
    w.add_argument('--rn', action='store_true', help='Rank-normalize the phenotype')
    w.add_argument('--save_hsq', action='store_true')
    w.add_argument('--models', default='blup,lasso,top1,enet')
    w.add_argument('--PATH_plink', default=None, help='Ignored (plink is not called)')
    w.add_argument('--PATH_gcta', default=None, help='Ignored (GCTA is not called)')
    w.add_argument('--PATH_gemma', default=None, help='Ignored (GEMMA is not called)')
    w.add_argument('--bslmm_steps', default=None,
                   help='EXTENSION: length of the bslmm MCMC: burn-in sweeps, recorded sweeps, '
                        'inclusion updates per sweep [1000,5000,10]')
    w.add_argument('--seed', type=int, default=1,
                   help='Seed of the Monte-Carlo step that sets the lasso penalty (unseeded in plink) and of the '
                        'bslmm MCMC (GEMMA -seed; time-based in FUSION)')
    w.add_argument('--lasso_lambda', type=float, default=None,
                   help='EXTENSION: fixed minimum lambda for the lasso (plink --lasso h2 LAMBDA) instead of '
                        'the Monte-Carlo estimate')
    w.add_argument('--expr', default=None,
                   help='EXTENSION (batch mode): expression matrix, tab-separated, header '
                        '"#chr start end id <IID> ..."; one row per phenotype')
    w.add_argument('--window', type=float, default=500e3, help='cis window around [start, end] in batch mode')
    w.add_argument('--threads', type=int, default=1, help='Batch mode: windows are processed in parallel')
    w.add_argument('--extract', default=None, help='Batch mode: file with the SNP ids that may enter a window '
                   '(e.g. HapMap 3); default all SNPs of --bfile')
    w.add_argument('--no_rdat', action='store_true', help='Batch mode: only write the packed panel')
    w.add_argument('--no_pack', action='store_true', help='Batch mode: do not write the packed panel')


def dispatch(opt):
    if opt.cmd == 'weights':
        from . import weights
        return weights.run(opt)
    if opt.cmd == 'post':
        from . import post
        post.run(opt)
    elif opt.cmd == 'focus':
        from . import focus
        focus.run(opt)
    else:
        raise SystemExit('unknown command %s' % opt.cmd)
