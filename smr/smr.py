#!/usr/bin/env python3
'''
falconer smr: SMR and HEIDI tests (Zhu et al. 2016; the program `smr --smr`) of one eQTL data
set against one or many GWAS in one call.

  falconer smr --beqtl-summary EQTL --bfile PANEL --sumstats t1.ma t2.sumstats.gz [...] \\
               --out OUT [--names t1 t2 ...] [--threads 8]
  falconer smr prep --beqtl-summary EQTL --out NATIVE [--cis-wind 2000]

Inputs
  --beqtl-summary  eQTL summary data: prefix of .besd / .esi / .epi (sparse or dense BESD), or
                   the .npz written by `falconer smr prep`
  --bfile          PLINK reference panel for LD (one prefix, or a pattern with @ = chromosome)
  --sumstats       GWAS, one file per trait (also comma separated): SMR's .ma format
                   (SNP A1 A2 freq b se p n) or the suite's (SNP A1 A2 Z N, optionally BETA SE
                   FRQ P).  Without BETA / SE the per-allele effect is derived from Z, N and the
                   allele frequency (FRQ, else the panel's).

Output  OUT.<name>.smr, the table of the published program:
  probeID ProbeChr Gene Probe_bp topSNP topSNP_chr topSNP_bp A1 A2 Freq b_GWAS se_GWAS p_GWAS
  b_eQTL se_eQTL p_eQTL b_SMR se_SMR p_SMR p_HEIDI nsnp_HEIDI
and OUT.<name>.snp_failed_freq_ck.list (SNPs removed by the allele-frequency check), OUT.log.

Defaults are the published program's.  GWAS that report the same SNPs are analysed as one
group: probe selection, top cis-eQTL, the SNPs of the HEIDI test and their LD are computed
once per group (falconer/smr.py).  Nothing is imputed: a GWAS that covers few of the eQTL
SNPs gets a warning that recommends `falconer impute`.
'''
import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))


def build_parser():
    p = argparse.ArgumentParser(prog='falconer smr', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--beqtl-summary', required=True, help='eQTL summary data: BESD prefix or native .npz')
    p.add_argument('--bfile', help='PLINK reference panel prefix; @ = chromosome')
    p.add_argument('--sumstats', '--gwas-summary', nargs='+', help='GWAS files (.ma or suite format), one per trait')
    p.add_argument('--names', nargs='+', default=None, help='trait names (default: file names)')
    p.add_argument('--format', choices=['auto', 'ma', 'sumstats'], default='auto', help='format of the GWAS files')
    p.add_argument('--peqtl-smr', type=float, default=5.0e-8, help='probes need a cis-eQTL with a p-value below this')
    p.add_argument('--peqtl-heidi', type=float, default=1.5654e-3, help='eQTL p-value threshold of the SNPs of the HEIDI test')
    p.add_argument('--ld-upper-limit', type=float, default=0.9, help='HEIDI: SNPs with LD r2 above this with the top SNP '
                                                                       '(or with each other) are removed')
    p.add_argument('--ld-lower-limit', type=float, default=0.05, help='HEIDI: SNPs with LD r2 below this with the top SNP are removed')
    p.add_argument('--heidi-min-m', type=int, default=3, help='minimum number of SNPs of a HEIDI test')
    p.add_argument('--heidi-max-m', type=int, default=20, help='maximum number of SNPs of a HEIDI test (largest eQTL |z|)')
    p.add_argument('--cis-wind', type=int, default=2000, help='cis window on each side of the probe (kb)')
    p.add_argument('--diff-freq', type=float, default=0.2, help='largest allele-frequency difference between two data sets')
    p.add_argument('--diff-freq-prop', type=float, default=0.05, help='largest proportion of SNPs failing --diff-freq')
    p.add_argument('--disable-freq-ck', action='store_true', help='no allele-frequency check')
    p.add_argument('--heidi-off', action='store_true', help='SMR test only')
    p.add_argument('--psmr', type=float, default=1.0, help='HEIDI only for probes with an SMR p-value up to this')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--out', required=True)
    return p


_S = {}            # state shared with forked workers


def _load(job):
    """read one GWAS and align it to the eQTL data and the panel"""
    from falconer import smr as S
    f, nm = job
    t1 = time.time()
    try:
        t = S.align(_S['ref'], S.read_gwas(f, _S['opt'].format), nm, _S['opt'].diff_freq, _S['opt'].diff_freq_prop,
                    not _S['opt'].disable_freq_ck)
    except S.SmrError as e:
        return None, str(e), time.time() - t1
    return t, None, time.time() - t1


def prep(argv):
    p = argparse.ArgumentParser(prog='falconer smr prep', description='Convert BESD eQTL summary data to the suite\'s layout '
                                '(one .npz: cis entries only, effects and standard errors side by side).')
    p.add_argument('--beqtl-summary', required=True)
    p.add_argument('--cis-wind', type=int, default=2000, help='keep entries within this many kb of the probe')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    from falconer import smr as S
    t0 = time.time()
    eq = S.Eqtl(a.beqtl_summary)
    n = S.write_native(eq, a.out, a.cis_wind)
    print('%s: %s BESD, %d probes, %d SNPs; %d cis entries (within %d kb) written to %s in %.1fs' % (
        a.beqtl_summary, eq.kind, len(eq.epi), len(eq.esi), n, a.cis_wind, a.out if a.out.endswith('.npz') else a.out + '.npz',
        time.time() - t0))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == 'prep':
        return prep(argv[1:])
    opt = build_parser().parse_args(argv)
    if not opt.sumstats:
        raise SystemExit('falconer smr: --sumstats is required')
    if not opt.bfile:
        raise SystemExit('falconer smr: --bfile is required (the panel also defines the SNPs and the reported allele frequency)')
    from falconer import threads
    threads.pin_blas(1)                      # parallelism is over probes (forked workers)
    import numpy as np
    from falconer import smr as S, sumstats as gss
    t0 = time.time()
    files = [f for a in opt.sumstats for f in a.split(',') if f]
    names = [n for a in (opt.names or []) for n in a.split(',') if n] or \
        [os.path.basename(f).split('.sumstats')[0].split('.ma')[0].split('.tsv')[0].split('.txt')[0] for f in files]
    if len(names) != len(files) or len(set(names)) != len(names):
        raise SystemExit('--names must give one distinct name per --sumstats file')
    log = open(opt.out + '.log', 'w')

    def say(msg):
        print(msg, flush=True)
        log.write(msg + '\n')
    log.write('falconer smr ' + ' '.join(argv) + '\n')
    try:
        eq = S.Eqtl(opt.beqtl_summary)
        say('eQTL data: %d probes, %d SNPs, %s (%d entries), read in %.1fs' % (len(eq.epi), len(eq.esi), eq.kind,
                                                                             eq.n_entries, time.time() - t0))
        t1 = time.time()
        ref = S.Reference(eq, S.Panel(opt.bfile))
        say('reference panel: %d individuals, %d SNPs; %d of the eQTL SNPs are in it with matching alleles (%.1fs)' % (
            ref.panel.n, len(ref.panel.snp), int(ref.in_panel.sum()), time.time() - t1))
    except (S.SmrError, IOError) as e:
        raise SystemExit('falconer smr: %s' % e)
    traits, kept, failed = [], [], []
    es = eq.esi
    _S.update(ref=ref, opt=opt)
    jobs = list(zip(files, names))
    if opt.threads > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(opt.threads, len(jobs))) as pool:
            loaded = pool.map(_load, jobs)
    else:
        loaded = map(_load, jobs)
    for (f, nm), (t, err, sec) in zip(jobs, loaded):
        if t is None:
            say('ERROR: %s' % err)
            failed.append(nm)
            continue
        with open('%s.%s.snp_failed_freq_ck.list' % (opt.out, nm), 'w') as fo:
            fo.write('SNP\tAllele\tReferencePanel\tGWAS\teQTL\n')
            for j, gf in zip(t.failed, t.gfreq):
                fo.write('%s\t%s\t%g\t%g\t%g\n' % (es['SNP'].values[j], es['A1'].values[j], ref.freq[j], gf, es['freq'].values[j]))
        say('%s: %d SNPs (%s format); %d in the eQTL data and the panel, %d with consistent alleles, %d removed by the '
            'frequency check, %d used (%.1fs)' % (nm, t.n_gwas, t.format, t.n_common, t.n_alleles, t.n_freq_fail, t.n_used, sec))
        note = gss.overlap_note(t.n_used, int(ref.in_panel.sum()), nm, 'eQTL SNPs in the reference panel')
        if note:
            say(note)
        traits.append(t)
        kept.append(nm)
    if traits:
        t1 = time.time()
        res, groups = S.run(ref, traits, threads=max(1, opt.threads), peqtl_smr=opt.peqtl_smr, peqtl_heidi=opt.peqtl_heidi,
                            ld_upper=opt.ld_upper_limit, ld_lower=opt.ld_lower_limit, heidi_min_m=opt.heidi_min_m,
                            heidi_max_m=opt.heidi_max_m, cis_wind=opt.cis_wind, psmr=opt.psmr, heidi_off=opt.heidi_off)
        say('%d trait(s) in %d group(s) of traits that use the same SNPs; SMR and HEIDI in %.1fs' % (len(traits), len(groups),
                                                                                                    time.time() - t1))
        for nm, df in zip(kept, res):
            S.format_smr(df, '%s.%s.smr' % (opt.out, nm))
            say('%s: %d probes with a cis-eQTL at p < %g, %d with a HEIDI test -> %s.%s.smr' % (
                nm, len(df), opt.peqtl_smr, int(np.isfinite(df['p_HEIDI'].values).sum()), opt.out, nm))
    say('total time %.1fs' % (time.time() - t0))
    log.close()
    if failed:
        raise SystemExit('falconer smr: no result for %s' % ', '.join(failed))


if __name__ == '__main__':
    main()
