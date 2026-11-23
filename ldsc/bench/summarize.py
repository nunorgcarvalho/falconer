#!/usr/bin/env python3
"""
Turn the raw timing tables in results/ (written by bench/timeit.py on the cluster) into
the summary tables of the README.

  python bench/summarize.py [results_dir]

Each raw row is: label, wall seconds, user and system CPU seconds, peak RSS (MB), exit
status, host, CPUs allocated.  The tables grew while the code was being developed, so a
label can occur several times: per-chromosome and per-trait jobs count once, with their
last successful run (the final code); replicates of one single-run benchmark (the same
command on 10 traits, say) are summarised by their median.
"""
import os
import re
import sys

import pandas as pd


def load(d, name):
    f = os.path.join(d, name)
    if not os.path.exists(f):
        return pd.DataFrame(columns=['label', 'wall_s', 'user_s', 'sys_s', 'maxrss_mb', 'exit'])
    t = pd.read_csv(f, sep='\t')
    t = t[t['exit'] == 0].copy()
    t['cpu_s'] = t['user_s'] + t['sys_s']
    return t


def total(t, regex):
    """Sum over the labels matching regex (last successful run of each)."""
    m = t[t.label.str.match(regex + '$')]
    if len(m) == 0:
        return None
    last = m.groupby('label', sort=False).tail(1)
    return len(last), last.wall_s.sum(), last.cpu_s.sum(), last.maxrss_mb.max()


def total_all(t, regex):
    """Sum over every successful row matching regex (repeated runs of one label count)."""
    m = t[t.label.str.match(regex + '$')]
    if len(m) == 0:
        return None
    return len(m), m.wall_s.sum(), m.cpu_s.sum(), m.maxrss_mb.max()


def median(t, regex):
    m = t[t.label.str.match(regex + '$')]
    if len(m) == 0:
        return None
    return len(m), m.wall_s.median(), m.cpu_s.median(), m.maxrss_mb.max()


def fmt(x, what='wall'):
    if x is None:
        return 'n/a'
    n, wall, cpu, rss = x
    if what == 'rss':
        return '%.1f GB' % (rss / 1024.0) if rss >= 100 else '%.0f MB' % rss
    v = wall if what == 'wall' else cpu
    return ('%.0f s' % v) if v >= 100 else ('%.1f s' % v)


def ratio(a, b):
    if a is None or b is None:
        return ''
    return '%.0f×' % (a[1] / b[1]) if a[1] / b[1] >= 10 else '%.1f×' % (a[1] / b[1])


def row(name, ref, f1, f8, note=''):
    return '| %s | %s | %s | %s | %s | %s | %s | %s |' % (
        name, fmt(ref), fmt(f1), fmt(f8), ratio(ref, f1), ratio(ref, f8),
        '%s → %s' % (fmt(ref, 'rss'), fmt(f1 or f8, 'rss')), note)


HEAD = ('| task | reference | fast, 1 thread | fast, 8 threads | speed-up (1t) | speed-up (8t) | peak memory | notes |\n'
        '|---|---|---|---|---|---|---|---|')


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    L, R, M, S = [load(d, f) for f in ('timings.tsv', 'timings_reg.tsv', 'timings_mesc.tsv', 'timings_sldp.tsv')]
    c = r'chr\d+'

    print('**LD Score regression** (reference = CBIIT/ldsc; bulik/ldsc where noted)\n')
    print(HEAD)
    print(row('`--l2`, 97 baselineLD annotations, genome', total(L, r'cbiit\.l2\.annot\.%s\.t1' % c),
              total(L, r'fast\.l2\.annot\.%s\.t1' % c), total(L, r'fast\.l2\.annot\.%s\.t8' % c), 'sum over 22 chromosomes'))
    print(row('`--l2`, no annotation, genome', total(L, r'cbiit\.l2\.plain\.%s\.t1' % c),
              total(L, r'fast\.l2\.plain\.%s\.t1' % c), total(L, r'fast\.l2\.plain\.%s\.t8' % c), 'sum over 22 chromosomes'))
    print(row('`--l2`, 20 cell-type annotations, chr22', total_all(L, r'cbiit\.ctsl2\.one\.chr22\.t1'),
              total(L, r'fast\.ctsl2\.K20\.chr22\.t1'), total(L, r'fast\.ctsl2\.K20\.chr22\.t8'),
              'reference: 20 runs; fast: one pass'))
    print(row('`--h2`, baselineLD, 1 trait', median(R, r'cbiit\.h2\.base\.single\.t1'),
              median(R, r'fast\.h2\.base\.single\.t1'), None, 'median of 10 traits'))
    print(row('`--h2`, 1 LD Score, 1 trait', median(R, r'cbiit\.h2\.uni\.single\.t1'),
              median(R, r'fast\.h2\.uni\.single\.t1'), None, 'median of 10 traits'))

    def times(x, k):
        return None if x is None else (x[0], x[1] * k, x[2] * k, x[3])
    print(row('`--h2`, baselineLD, 50 traits', times(median(R, r'cbiit\.h2\.base\.single\.t1'), 50),
              median(R, r'fast\.h2\.base\.multi50\.t1'), median(R, r'fast\.h2\.base\.multi50\.t8'),
              'reference: 50 × single run'))
    print(row('`--h2`, 1 LD Score, 50 traits', times(median(R, r'cbiit\.h2\.uni\.single\.t1'), 50),
              median(R, r'fast\.h2\.uni\.multi50\.t1'), median(R, r'fast\.h2\.uni\.multi50\.t8'),
              'reference: 50 × single run'))
    print(row('`--h2-cts`, baselineLD + 20 cell types', median(R, r'bulik\.h2cts\.K20\.t1'),
              median(R, r'fast\.h2cts\.K20\.t1'), median(R, r'fast\.h2cts\.K20\.t8'), 'reference: bulik/ldsc (CBIIT crashes)'))
    print(row('`--rg`, 1 trait vs 49', median(R, r'cbiit\.rg\.1v49\.t1'), median(R, r'fast\.rg\.1v49\.t1'),
              median(R, r'fast\.rg\.1v49\.t8'), ''))
    one = median(R, r'cbiit\.rg\.1v49\.t1')
    print(row('`--rg`, all 1,225 pairs of 50 traits', times(one, 1225 / 49.0), median(R, r'fast\.rg\.allpairs50\.t1'),
              median(R, r'fast\.rg\.allpairs50\.t8'), 'reference: extrapolated from 49 pairs'))

    # ---- PLINK 2 --ld-score (computes the exact-window statistic = LDSC --chunk-size 1)
    def cell(x):
        return 'n/a' if x is None else '%s (%s)' % (fmt(x), fmt(x, 'rss'))
    if total(L, r'plink2\.l2\.plain\.%s\.t1' % c) is not None:
        print('\n**LD Scores: PLINK 2 `--ld-score`** (b.1.4, AVX2 Intel build; wall time and peak memory)\n')
        print('| task | CBIIT/ldsc | PLINK 2, 1 thread | PLINK 2, 8 threads | fastldsc, 1 thread | fastldsc, 8 threads |')
        print('|---|---|---|---|---|---|')
        for kind, nm in (('annot', '97 baselineLD annotations'), ('plain', 'no annotation')):
            print('| genome, %s; LDSC default window (fastldsc, CBIIT) vs exact window (PLINK 2) | %s | %s | %s | %s | %s |' % (
                nm, cell(total(L, r'cbiit\.l2\.%s\.%s\.t1' % (kind, c))),
                cell(total(L, r'plink2\.l2\.%s\.%s\.t1' % (kind, c))), cell(total(L, r'plink2\.l2\.%s\.%s\.t8' % (kind, c))),
                cell(total(L, r'fast\.l2\.%s\.%s\.t1' % (kind, c))), cell(total(L, r'fast\.l2\.%s\.%s\.t8' % (kind, c)))))
        for kind, nm in (('annot', '97 annotations'), ('plain', 'no annotation')):
            print('| chr22, %s; same output from both (exact window: fastldsc `--chunk-size 1`) | n/a | %s | %s | %s | %s |' % (
                nm, cell(total(L, r'plink2\.l2\.%s\.chr22\.t1' % kind)), cell(total(L, r'plink2\.l2\.%s\.chr22\.t8' % kind)),
                cell(total(L, r'fast\.l2\.%s\.chunk1\.chr22\.t1' % kind)), cell(total(L, r'fast\.l2\.%s\.chunk1\.chr22\.t8' % kind))))

    print('\n**MESC** (reference = douglasyao/mesc with PLINK 1.9 and its GCTA binary)\n')
    print(HEAD)
    # individual-level expression scores: the unified engine (fastmesc on the TWAS weights engine)
    print(row('expression scores, individual-level, chromosomes 21 + 22', total(M, r'mesc\.indiv\.chr(?:21|22)'),
              total(M, r'unified\.mesc\.indiv\.chr(?:21|22)\.t1'), total(M, r'unified\.mesc\.indiv\.chr(?:21|22)\.t8'), ''))
    allc = total(M, r'unified\.mesc\.indiv\.chr\d+\.t16\.all')
    c2122 = total(M, r'unified\.mesc\.indiv\.chr(?:21|22)\.t8')
    if allc is not None and c2122 is not None:
        tot = (allc[0] + c2122[0], allc[1] + c2122[1], allc[2] + c2122[2], max(allc[3], c2122[3]))
        ref = total(M, r'mesc\.indiv\.%s' % c)
        print('| expression scores, individual-level, all 22 chromosomes | %s | n/a | %s (16 threads) | | %s | %s | 34,854 genes; fast: 16 threads for chr 1–20, 8 for chr 21–22 |' % (
            fmt(ref), fmt(tot), ratio(ref, tot), '%s → %s' % (fmt(ref, 'rss'), fmt(tot, 'rss'))))
    print(row('expression scores, eQTL summary statistics', median(M, r'mesc\.sumstat\.all'), total(M, r'fastmesc\.ss\.t1'),
              total(M, r'fastmesc\.ss\.t8'), '34,854 genes'))
    print(row('same, with 60 gene sets', median(M, r'mesc\.sumstat\.gsets'), total(M, r'fastmesc\.ssg\.t1'),
              total(M, r'fastmesc\.ssg\.t8'), ''))
    for e, nm in (('indiv', '`--h2med`, 5 expression-score bins'), ('ssg8', '`--h2med`, 60 gene sets (185 expression-score columns)')):
        print(row(nm + ', 3 traits', total(M, r'mesc\.h2med\.%s\.t\d' % e), total(M, r'fastmesc\.h2med\.%s\.t\d\.t1' % e),
                  total(M, r'fastmesc\.h2med\.%s\.t\d\.t8' % e), ''))

    print('\n**SLDP** (reference = yakirr/sldp, patched for Python 3)\n')
    print(HEAD)
    print(row('`preprocessrefpanel`, genome (1,693 LD blocks)', total(S, r'sldp\.refpanel\.%s' % c),
              median(S, r'fsldp\.refpanel\.all\.t1'), median(S, r'fsldp\.refpanel\.all\.fork\.t8'), 'reference: sum over 22 chromosomes'))
    print(row('`preprocessannot`, 20 annotations, genome', total(S, r'sldp\.annot\.%s' % c),
              median(S, r'fsldp\.annot\.all\.t1'), median(S, r'fsldp\.annot\.all\.t8'), 'reference: sum over 22 chromosomes'))
    print(row('`preprocesspheno`, 1 trait', median(S, r'sldp\.pheno\.sim\d'), median(S, r'fsldp\.pheno\.sim\d\.t1'),
              median(S, r'fsldp\.pheno\.sim\d\.t8'), 'median of 4 traits'))
    print(row('`sldp`, 1 trait × 20 annotations', median(S, r'sldp\.sldp\.sim\d'), median(S, r'fsldp\.sldp\.sim\d\.t1'),
              median(S, r'fsldp\.sldp\.sim\d\.t8'), 'median of 4 traits'))
    print(row('`sldp`, 4 traits × 20 annotations', total(S, r'sldp\.sldp\.sim\d'), median(S, r'fsldp\.sldp\.sim4traits\.v2\.t1'),
              median(S, r'fsldp\.sldp\.sim4traits\.v2\.t8'), 'fast: one run'))


if __name__ == '__main__':
    if '--readme' in sys.argv:
        # rewrite the block between the results markers of README.md with the tables
        sys.argv.remove('--readme')
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main()
        readme = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'README.md')
        txt = open(readme).read()
        a, b = '<!-- results:begin -->', '<!-- results:end -->'
        i, j = txt.index(a) + len(a), txt.index(b)
        open(readme, 'w').write(txt[:i] + '\n' + buf.getvalue() + txt[j:])
    else:
        main()
