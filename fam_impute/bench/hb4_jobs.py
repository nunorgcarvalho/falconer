#!/usr/bin/env python3
"""The HB-4 benchmark (snipar_rel and the allele-level `best`) as Slurm job arrays: one
manifest (one command per line) per resource group, and the sbatch line that runs it with
`array.sh` (line $SLURM_ARRAY_TASK_ID of the manifest under /usr/bin/time -v).  Task HB-4;
simulated data only.

    python3 fam_impute/bench/hb4_jobs.py --work W [--groups pilot,small,medium]

Groups (each line: one process; every job writes its own rows file and skips finished ones):
  pilot    rm small seed 1 (every HB-4 method, snipar's IBD HMM included; then 1% and 5% missing
           calls with missing=exact and fill), and rm medium seed 1 with snipar and snipar_rel
           only, to size the medium jobs
  small    the small populations x seeds 1-3: rm, am6 (assortative mating), bn05 and mig05
           (structure), dense (a dense cohort), bn05_sparse (biobank-like sampling); every HB-4
           method with the kappa grid; rm seeds 2-3 also with missing calls
  medium   rm and dense at the medium size, seed 1: the HB-4 methods without the kappa grid,
           plus snipar_rel at the recalibrated kappa (`--kappa`)
  kappa    the kappa sweep on HB-3's three-generation clans (thesisMgr notes/fam_impute/hb4/
           hb4_kappa.py, copied to W), unphased and phased
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vs_popstatgensim as V  # noqa: E402

CORE = ['uaf_pop', 'glaive', 'snipar', 'snipar[backup]', 'snipar[phased]', 'snipar_rel',
        'snipar_rel[phased]', 'best', 'best_proband']
KGRID = ['snipar_rel[k%.2f]' % k for k in V.KAPPAS]
MISS = ['uaf_pop', 'glaive', 'snipar[backup]', 'snipar_rel', 'snipar_rel[fill]', 'best',
        'best_proband']
INFER = ['snipar[infer]', 'snipar_rel[infer]']

# (cpus, mem, time) per group: each within the standing approval (<= 9 h, <= 128 GB)
RES = {'pilot': (4, '32G', '2:00:00'), 'small': (4, '16G', '2:00:00'),
       'medium': (4, '40G', '7:00:00'), 'kappa': (2, '8G', '1:00:00')}


def lines(group, work, kappa=None):
    S = os.path.join(HERE, 'vs_popstatgensim.py')
    run = 'python3 %s run --size %%s --work %s/%%s --threads 4 --no-nodes' % (S, work)
    out = []
    if group == 'pilot':
        out.append(run % ('small', 'small') + ' --pop rm --seed 1 --methods "%s"'
                   % ','.join(CORE + KGRID + INFER))
        out.append(run % ('small', 'small') + ' --pop rm --seed 1 --variants miss_r01,miss_r05 '
                   '--methods "%s"' % ','.join(MISS))
        out.append(run % ('medium', 'pilot') + ' --pop rm --seed 1 --tag pilot '
                   '--methods "uaf_pop,snipar[backup],snipar_rel"')
    elif group == 'small':
        for pop in ('rm', 'am6', 'bn05', 'mig05', 'dense', 'bn05_sparse'):
            for s in (1, 2, 3):
                if pop == 'rm' and s == 1:
                    continue                                    # in the pilot
                out.append(run % ('small', 'small') + ' --pop %s --seed %d --methods "%s"'
                           % (pop, s, ','.join(CORE + KGRID)))
        for s in (2, 3):
            out.append(run % ('small', 'small') + ' --pop rm --seed %d --variants '
                       'miss_r01,miss_r05 --methods "%s"' % (s, ','.join(MISS)))
    elif group == 'medium':
        extra = []
        if kappa is not None:
            extra = ['snipar_rel[k%.2f]' % kappa]
        for pop in ('rm', 'dense'):
            out.append(run % ('medium', 'medium') + ' --pop %s --seed 1 --methods "%s"'
                       % (pop, ','.join(CORE + extra)))
    elif group == 'kappa':
        K = os.path.join(work, 'hb4_kappa.py')
        for ph in ('', ' --phased'):
            out.append('python3 %s --n-per 150 --m 2000%s --out %s/kappa/kappa%s.json'
                       % (K, ph, work, '_phased' if ph else ''))
    else:
        raise SystemExit('unknown group %r' % group)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--groups', default='pilot')
    ap.add_argument('--kappa', type=float, default=None,
                    help='the recalibrated kappa for the medium group (must be in KAPPAS)')
    a = ap.parse_args()
    jd = os.path.join(a.work, 'jobs')
    os.makedirs(jd, exist_ok=True)
    for g in a.groups.split(','):
        L = lines(g, a.work, a.kappa)
        f = os.path.join(jd, '%s.txt' % g)
        with open(f, 'w') as fh:
            fh.write('\n'.join(L) + '\n')
        c, mem, t = RES[g]
        print('sbatch -p short -c %d --mem=%s -t %s -J hb4_%s --array=1-%d -o %s/slurm/%%x_%%A_%%a.out '
              '%s/slurm/array.sh %s' % (c, mem, t, g, len(L), a.work, a.work, f))


if __name__ == '__main__':
    main()
