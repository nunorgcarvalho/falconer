#!/usr/bin/env python3
"""The HB-5 benchmark (snipar_rel's exact relatives' prior, `prior='mendelian'`, against the Gaussian
prior) as Slurm job arrays: one manifest (one command per line) per resource group, and the
sbatch line that runs it with `array.sh` (line $SLURM_ARRAY_TASK_ID of the manifest under
/usr/bin/time -v).  Task HB-5; simulated data only.

    python3 fam_impute/bench/hb5_jobs.py --work W [--groups small,medium,clans]

Groups (each line: one process; every job writes its own rows file):
  small    HB-4's small populations x seeds 1-3 (rm, am6, bn05, mig05, dense, bn05_sparse):
           snipar with backup, snipar_rel at kappa 0.7 (the recalibrated Gaussian prior) and
           with prior='mendelian', unphased and phased
  medium   rm and the dense cohort at the medium size, seed 1: the same, unphased
  clans    HB-3's three-generation clans (thesisMgr notes/fam_impute/hb5/hb5_clans.py, copied to
           W), unphased and phased
"""
import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))

METHODS = ['uaf_pop', 'snipar[backup]', 'snipar_rel[k0.70]', 'snipar_rel[mendelian]']
PHASED = ['snipar[phased]', 'snipar_rel[k0.70_phased]', 'snipar_rel[mendelian_phased]']
POPS = ('rm', 'am6', 'bn05', 'mig05', 'dense', 'bn05_sparse')

# (cpus, mem, time) per group: each within the standing approval (<= 9 h, <= 128 GB)
RES = {'small': (2, '16G', '2:00:00'), 'medium': (2, '40G', '9:00:00'),
       'clans': (1, '8G', '2:00:00')}


def lines(group, work):
    S = os.path.join(HERE, 'vs_popstatgensim.py')
    run = 'python3 %s run --size %%s --work %s/%%s --threads %%d --no-nodes' % (S, work)
    out = []
    if group == 'small':
        for pop in POPS:
            for s in (1, 2, 3):
                out.append(run % ('small', 'small', 2) + ' --pop %s --seed %d --methods "%s"'
                           % (pop, s, ','.join(METHODS + PHASED)))
    elif group == 'medium':
        for pop in ('rm', 'dense'):
            out.append(run % ('medium', 'medium', 2) + ' --pop %s --seed 1 --methods "%s"'
                       % (pop, ','.join(METHODS)))
    elif group == 'clans':
        K = os.path.join(work, 'hb5_clans.py')
        for ph in ('', ' --phased'):
            out.append('python3 %s --n-per 150 --m 2000%s --out %s/clans/clans%s.json'
                       % (K, ph, work, '_phased' if ph else ''))
    else:
        raise SystemExit('unknown group %r' % group)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--groups', default='small')
    a = ap.parse_args()
    jd = os.path.join(a.work, 'jobs')
    os.makedirs(jd, exist_ok=True)
    for g in a.groups.split(','):
        L = lines(g, a.work)
        f = os.path.join(jd, '%s.txt' % g)
        with open(f, 'w') as fh:
            fh.write('\n'.join(L) + '\n')
        c, mem, t = RES[g]
        print('sbatch -p short -c %d --mem=%s -t %s -J hb5_%s --array=1-%d -o %s/slurm/%%x_%%A_%%a.out '
              '%s/slurm/array.sh %s' % (c, mem, t, g, len(L), a.work, a.work, f))


if __name__ == '__main__':
    main()
