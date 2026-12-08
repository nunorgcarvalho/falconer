#!/usr/bin/env python3
"""The BEN-2 study as Slurm job arrays: one manifest (one command per line) per resource group,
and the sbatch line that runs it with `array.sh` (which runs line $SLURM_ARRAY_TASK_ID of the
manifest under /usr/bin/time -v).  Task BEN-2; simulated data only.

    python3 fam_impute/bench/ben2_jobs.py --work W [--groups grid,s5,...]   # writes W/jobs/*.txt
                                                                           # and prints sbatch lines

Groups (each line: one process; every job writes its own rows file and skips finished ones):
  grid     the medium populations: rm x 3 seeds (the RDR bias with more replicates and the
           impute_nodes test), bn05 and mig05 x 3 seeds (S2b, S2x), rm_unl, bn005, am3, am6
           x 1 seed; every default method except glaive[precision]
  s5       pedigree errors at medium (S5): rm seeds 1-2, expected and realized kinship
  dense    the dense cohort at medium, seeds 1-2: glaive's neighborhood caps (10, 20, 50, 200,
           none; degree 3 and 4) against the default methods
  precise  glaive[precision] alone (its parental plan uses a selected inverse; F4): rm and dense
           at medium, rm at large; each in its own job so a stall costs only that job
  large    rm at the large size, seed 1, every default method except glaive[precision]
  pc       the D-0058 PC-aware RDR/GREML check (pc_downstream.py): bn05, mig05 and their sparse
           samples, seeds 1-3
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vs_popstatgensim as V  # noqa: E402

DEFAULT = [m for m, _, _ in V.METHODS if m not in V.OPT_IN]
NO_PRECISION = [m for m in DEFAULT if m != 'glaive[precision]']  # (run() also drops it at sizes above small)
CAP_METHODS = ['uaf_pop', 'glaive', 'glaive[pc]', 'snipar', 'snipar[phased]', 'best', 'best_pc',
               'lin_leq3[blup]'] + ['glaive[cap%d]' % k for k in V.CAPS] + \
              ['glaive[nocap]', 'glaive[deg4]', 'glaive[deg4-nocap]']

# (cpus, mem, time) per group: each within the standing approval (<= 9 h, <= 128 GB)
RES = {'grid': (4, '32G', '4:00:00'), 's5': (4, '40G', '5:00:00'),
       'dense': (4, '48G', '5:00:00'), 'precise': (4, '64G', '4:00:00'),
       'large': (4, '110G', '9:00:00'), 'pc': (4, '40G', '6:00:00')}


def lines(group, work):
    S = os.path.join(HERE, 'vs_popstatgensim.py')
    P = os.path.join(HERE, 'pc_downstream.py')
    run = 'python3 %s run --size %%s --work %s/%%s --threads 4' % (S, work)
    out = []
    if group == 'grid':
        plan = [('rm', s) for s in (1, 2, 3)] + [('bn05', s) for s in (1, 2, 3)] + \
               [('mig05', s) for s in (1, 2, 3)] + [('rm_unl', 1), ('bn005', 1), ('am3', 1),
                                                    ('am6', 1)]
        for pop, s in plan:
            out.append(run % ('medium', 'grid') + ' --pop %s --seed %d --methods "%s"'
                       % (pop, s, ','.join(NO_PRECISION)))
    elif group == 's5':
        for s in (1, 2):
            for real in ('', '_real'):
                v = ','.join('ped_%s%s' % (k, real) for k in ('true', 'po_fs', 'fs_po', 'cousin'))
                out.append(run % ('medium', 's5') + ' --pop rm --seed %d --variants %s --methods "%s"'
                           % (s, v, ','.join(m for m in V.S5_METHODS)))
    elif group == 'dense':
        for s in (1, 2):
            out.append(run % ('medium', 'dense') + ' --pop dense --seed %d --methods "%s"'
                       % (s, ','.join(CAP_METHODS)))
    elif group == 'precise':
        for pop, size in (('rm', 'medium'), ('dense', 'medium'), ('rm', 'large')):
            out.append(run % (size, 'precise') + ' --pop %s --seed 1 --no-nodes --tag precision '
                       '--methods "uaf_pop,glaive,glaive[precision]"' % pop)
    elif group == 'large':
        out.append(run % ('large', 'large') + ' --pop rm --seed 1 --methods "%s"'
                   % ','.join(NO_PRECISION))
    elif group == 'pc':
        for pop in ('bn05', 'mig05', 'bn05_sparse', 'mig05_sparse'):
            for s in (1, 2, 3):
                out.append('python3 %s run --pop %s --size medium --seed %d --work %s/pc '
                           '--threads 4 --draws 20 --reml-draws 6 --reml-timeout 90'
                           % (P, pop, s, work))
    else:
        raise SystemExit('unknown group %r' % group)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--groups', default='grid,s5,dense,precise,large,pc')
    a = ap.parse_args()
    jd = os.path.join(a.work, 'jobs')
    os.makedirs(jd, exist_ok=True)
    for g in a.groups.split(','):
        L = lines(g, a.work)
        f = os.path.join(jd, '%s.txt' % g)
        with open(f, 'w') as fh:
            fh.write('\n'.join(L) + '\n')
        c, mem, t = RES[g]
        print('sbatch -p short -c %d --mem=%s -t %s -J ben2_%s --array=1-%d -o %s/slurm/%%x_%%A_%%a.out '
              '%s/slurm/array.sh %s' % (c, mem, t, g, len(L), a.work, a.work, f))


if __name__ == '__main__':
    main()
