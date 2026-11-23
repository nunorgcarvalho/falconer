#!/usr/bin/env python3
"""Aggregate the timing log written by jobs/timeit.py (label, wall_s, user_s, sys_s,
maxrss_mb, exit, host, cpus) into the benchmark table of the README.

usage: summarize_timings.py timings.tsv [--md]

Each row of the table is a set of runs (e.g. the 22 per-chromosome FUSION runs of one
trait): number of runs, summed wall time, summed CPU time, largest peak RSS.  Where a
label was run more than once, the last run counts.
"""
import re
import sys

GROUPS = [
    # (title, regex on the label)
    ('Weights, 40 genes (EUR, n=400), lasso+top1+enet: FUSION.compute_weights.R', r'^fusion\.weights\.eur\.[^.]+$'),
    ('  fasttwas weights, one process per gene, 1 thread', r'^fast\.weights\.eur\.nocov\.'),
    ('Weights, 40 genes, with covariates: FUSION', r'^fusion\.weights\.eurcov\.'),
    ('  fasttwas weights, one process per gene, 1 thread', r'^fast\.weights\.eur\.cov\.'),
    ('Weights, genome-wide simulation EUR (covariates, lasso+top1+enet): FUSION', r'^fusion\.weights\.pipe_eur\.'),
    ('  fasttwas weights --fusion_compat, batch mode, 8 processes', r'^fast\.weights\.pipe_eur\.batch\.t8$'),
    ('  fasttwas weights --fusion_compat, batch mode, 1 process', r'^fast\.weights\.pipe_eur\.batch\.t1$'),
    ('  fasttwas weights --fusion_compat, 8 proc., blup+lasso+top1+enet', r'^fast\.weights\.pipe_eur\.batch4\.t8$'),
    ('  fasttwas weights --fusion_compat, 8 proc., blup+lasso+top1 (no enet)', r'^fast\.weights\.pipe_eur\.batch3\.t8$'),
    ('  fasttwas weights, exact solvers without the defects (earlier default), 8 processes', r'^fast\.weights\.pipe_eur\.default\.t8$'),
    ('  fasttwas weights --fusion_compat, 8 processes, in the same job as the unified 8-process rows', r'^fast\.weights\.pipe_eur\.batch\.t8\.ref$'),
    ('  fasttwas weights, unified engine (default), lasso+top1+enet, 8 processes', r'^fast\.weights\.pipe_eur\.unified3\.t8$'),
    ('  fasttwas weights, unified engine, blup+lasso+top1+enet, 8 processes', r'^fast\.weights\.pipe_eur\.unified4\.t8$'),
    ('  fasttwas weights, unified engine, blup+lasso+top1+enet, 1 process', r'^fast\.weights\.pipe_eur\.unified4\.t1$'),
    ('  fasttwas weights, unified engine, all five models (with BSLMM), 8 processes', r'^fast\.weights\.pipe_eur\.unified5\.t8$'),
    ('  fasttwas weights, unified engine, all five models (with BSLMM), 1 process', r'^fast\.weights\.pipe_eur\.unified5\.t1$'),
    ('Weights, all five models (BLUP and BSLMM via GEMMA), 6 genes: FUSION', r'^fusion\.weights5\.eur\.(CPT1B|GRAMD4|H1F0|THAP7|TOP1P2|GP1BB)$'),
    ('  fasttwas weights --fusion_compat, one process per gene, 1 thread', r'^fast\.weights5\.eur\.(CPT1B|GRAMD4|H1F0|THAP7|TOP1P2|GP1BB)$'),
    ('Weights, genome-wide simulation AFR: FUSION', r'^fusion\.weights\.pipe_afr\.'),
    ('  fasttwas weights, batch mode, 8 processes', r'^fast\.weights\.pipe_afr\.batch\.t8$'),
    ('One-time panel conversion, CMC brain panel (5,419 .wgt.RDat), 8 threads', r'^final\.convert$'),
    ('TWAS, CMC brain panel (5,419 genes), 1 trait (PRAD), 22 chr: FUSION.assoc_test.R', r'^fusion\.assoc\.CMC\.BRAIN\.RNASEQ\.PRAD\.chr'),
    ('  fasttwas assoc, packed panel, 1 process', r'^final\.assoc\.PRAD\.t1$'),
    ('  fasttwas assoc, packed panel, 8 processes', r'^final\.assoc\.PRAD\.t8$'),
    ('TWAS, CMC panel, 1 simulated trait, 22 chr: FUSION', r'^fusion\.assoc\.CMC\.BRAIN\.RNASEQ\.sim1\.chr'),
    ('  fasttwas assoc, 50 traits in one run, 8 processes', r'^final\.assoc\.sim50\.t8$'),
    ('TWAS, simulated panel, 1 trait, 22 chr: FUSION', r'^fusion\.assoc\.pipe\.t1\.chr'),
    ('  fasttwas assoc, 1 trait, 1 process', r'^fast\.assoc\.pipe\.1trait\.t1$'),
    ('  fasttwas assoc, 20 traits in one run, 8 processes', r'^fast\.assoc\.pipe\.20traits\.t8$'),
    ('Joint/conditional, CMC panel, PRAD, 22 chr: FUSION.post_process.R', r'^fusion\.post\.PRAD\.chr'),
    ('  fasttwas post', r'^final\.post\.PRAD$'),
    ('Joint/conditional, simulated panel, trait 1: FUSION', r'^fusion\.post\.pipe\.t1\.chr'),
    ('  fasttwas post', r'^fast\.post\.pipe\.t1$'),
    ('FOCUS, CMC panel, PRAD, 22 chr: pyfocus', r'^pyfocus\.PRAD\.chr'),
    ('  fasttwas focus, one process', r'^final\.focus\.single$'),
    ('MA-FOCUS (EUR+AFR), CMC panel, 22 chr: pyfocus', r'^pyfocus\.MAn\.chr'),
    ('  fasttwas focus, one process', r'^final\.focus\.MA$'),
    ('FOCUS, simulated panel, trait 1: pyfocus', r'^pyfocus\.pipe1\.chr'),
    ('  fasttwas focus', r'^fast\.focus\.pipe1$'),
    ('MA-FOCUS, simulated panels (EUR+AFR), trait 1: pyfocus', r'^pyfocus\.pipeMA\.chr'),
    ('  fasttwas focus', r'^fast\.focus\.pipeMA$'),
]


def main():
    path = sys.argv[1]
    last = {}
    for i, l in enumerate(open(path)):
        f = l.rstrip('\n').split('\t')
        if i == 0 or len(f) < 6:
            continue
        try:
            last[f[0]] = (float(f[1]), float(f[2]) + float(f[3]), float(f[4]), int(f[5]))
        except ValueError:
            continue
    print('| benchmark | runs | wall (s) | CPU (s) | peak RSS (MB) |')
    print('|---|---:|---:|---:|---:|')
    for title, rx in GROUPS:
        r = re.compile(rx)
        rows = [v for k, v in last.items() if r.search(k)]
        if not rows:
            continue
        bad = sum(1 for v in rows if v[3] != 0)
        t = title.replace('  ', '&nbsp;&nbsp;&nbsp;↳ ') if title.startswith('  ') else '**' + title + '**'
        print('| %s | %d | %.1f | %.1f | %.0f |%s' % (t, len(rows), sum(v[0] for v in rows), sum(v[1] for v in rows),
                                                     max(v[2] for v in rows), ' (%d non-zero exits)' % bad if bad else ''))


if __name__ == '__main__':
    main()
