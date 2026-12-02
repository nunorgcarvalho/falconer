"""The `falconer` command: one program, one subcommand per method.

    falconer ldsc   ...     LD Scores, heritability, partitioned heritability, genetic correlation
    falconer mesc   ...     mediated expression score regression
    falconer sldp   ...     signed LD profile regression
    falconer twas   ...     expression weights, association, conditional analysis, FOCUS
    falconer greml  ...     REML variance components from genetic relationship matrices
    falconer grm    ...     genetic relationship matrices (GCTA --make-grm), classes of SNPs, LOCO, RDR, DGRM
    falconer susie  ...     SuSiE fine-mapping of summary statistics
    falconer coloc  ...     colocalisation of every pair of traits (coloc.susie, coloc.abf)
    falconer prscs  ...     PRS-CS polygenic scores
    falconer impute ...     imputation of summary statistics from a reference panel
    falconer smr ...        SMR and HEIDI tests of eQTL summary data against GWAS
    falconer magma ...      gene and gene-set analysis of summary statistics (MAGMA)
    falconer pops ...       gene prioritisation from MAGMA results and gene features (PoPS)
    falconer gwas ...       linear association of individual genotypes: population, sibships, trios
    falconer pca ...        principal components of individual genotypes, exact or randomized
    falconer fam-impute ... imputation of non-genotyped parents' (and relatives') genotypes in families

Everything after the subcommand is passed to that tool unchanged (`falconer ldsc --help`).
This module imports nothing heavy: several tools pin the number of BLAS threads before
NumPy is loaded.
"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSION = '0.2.0'

# subcommand -> (script relative to the repository root, arguments put in front, one-line help)
COMMANDS = {
    'ldsc': ('ldsc/fastldsc.py', [], 'LD Scores (--l2); heritability and partitioned heritability (--h2, '
                                     '--h2-cts); genetic correlation (--rg)'),
    'mesc': ('ldsc/fastmesc.py', [], 'mediated expression score regression: expression scores, --h2med'),
    'sldp': ('ldsc/fastsldp.py', [], 'signed LD profile regression: preprocessrefpanel, preprocessannot, '
                                     'preprocesspheno, sldp'),
    'twas': ('twas/fasttwas.py', [], 'TWAS: weights, assoc, post (joint / conditional), focus, convert'),
    'greml': ('greml/fastgreml.py', [], 'REML variance components from dense GRMs: one or many traits, '
                                        'genetic correlation, binary and survival traits'),
    'grm': ('greml/makegrm.py', [], 'genetic relationship matrices from a PLINK .bed: classes of SNPs, '
                                    'leave-one-chromosome-out, RDR, DGRM; GCTA / MPH files for falconer greml'),
    'susie': ('finemap/finemap.py', ['susie'], 'SuSiE fine-mapping of summary statistics against a PLINK '
                                              'reference panel, many loci and traits'),
    'coloc': ('finemap/finemap.py', ['coloc'], 'fine-mapping plus colocalisation of every pair of traits'),
    'prscs': ('prscs/fastprscs.py', [], 'PRS-CS polygenic scores, one or many traits'),
    'impute': ('sumstats/impute.py', [], 'impute the summary statistics of untyped SNPs from a reference panel '
                                         '(pre-processing; one or many traits)'),
    'smr': ('smr/smr.py', [], 'SMR and HEIDI tests (smr --smr) of one eQTL data set against one or many GWAS; prep'),
    'magma': ('magma/magma.py', [], 'MAGMA gene and gene-set analysis of summary statistics: annotation, SNP-wise mean '
                                    'gene test, gene-gene correlations, competitive gene sets; one or many traits'),
    'pops': ('pops/pops.py', [], 'polygenic priority scores (PoPS) from MAGMA gene results and a gene x feature '
                                 'matrix: one or many traits, leave-one-chromosome-out; munge'),
    'gwas': ('gwas/gwas.py', [], 'linear association of individual genotypes with one or many traits: population '
                                 'sample, within sibships (sib_difference), trios (direct and parental effects)'),
    'pca': ('pca/pca.py', [], 'principal components of individual genotypes (eigenvectors of the GRM): exact, '
                              'or randomized block Krylov'),
    'fam-impute': ('fam_impute/fam_impute.py', [], 'impute the genotypes of non-genotyped parents (and other '
                                                   'relatives) from genotyped family members: best, glaive, lin, '
                                                   'snipar, allele-frequency methods; fam_impute.v1 / .pgen output'),
}


def usage(out=sys.stdout):
    out.write('usage: falconer <command> [arguments]      (falconer <command> --help for its options)\n\n')
    for name, (_, _, text) in COMMANDS.items():
        out.write('  %-7s %s\n' % (name, text))
    out.write('\nfalconer %s\n' % VERSION)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ('-h', '--help', 'help'):
        usage()
        return 0
    if argv[0] in ('-V', '--version'):
        print('falconer ' + VERSION)
        return 0
    cmd = argv[0]
    if cmd not in COMMANDS and cmd.replace('_', '-') in COMMANDS:
        cmd = cmd.replace('_', '-')              # fam_impute = fam-impute
    if cmd not in COMMANDS:
        sys.stderr.write("falconer: unknown command '%s'\n\n" % cmd)
        usage(sys.stderr)
        return 2
    script, front, _ = COMMANDS[cmd]
    path = os.path.join(ROOT, script)
    # Run the tool's script as the main program: its own directory first on the path (it
    # finds its package next to it), its code in a module registered as __main__ (worker
    # processes look functions up there), and "falconer <command>" as the program name.
    sys.path.insert(0, os.path.dirname(path))
    sys.argv = ['falconer' if front else 'falconer ' + cmd] + front + argv[1:]
    mod = types.ModuleType('__main__')
    mod.__file__ = path
    sys.modules['__main__'] = mod
    with open(path) as f:
        code = compile(f.read(), path, 'exec')
    exec(code, mod.__dict__)
    return 0
