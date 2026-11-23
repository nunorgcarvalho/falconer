#!/usr/bin/env python3
"""
Turn the raw timing table (results/timings.tsv, one row per run written by bench/timeit.py on
the cluster) into the tables of the README.

    python bench/summarize.py [results_dir] [--readme README.md]

Row labels are  <tool>.<tag>.<trait>.chr<N>.t<threads>  (tool: ref = PRScs.py, fast =
fastprscs.py).  Tags ending in "fla" are fastprscs runs in its default mode (--linalg=fast);
the same tag without the suffix is the run with --linalg=exact, and the reference run it is
compared with.  A label can occur more than once because runs were repeated: the last
successful run of a label counts.  Whole-genome rows are sums over the per-chromosome jobs;
"median" rows summarise one command run on several traits.
"""
import os
import sys

import pandas as pd

TRAITS6 = ['t1', 't2', 't3', 't4', 't5', 't6']
ALLC = [str(c) for c in range(1, 23)]
FAILED = set()
# exact-mode / reference tag -> default-mode tag
FAST = {'genome': 'fla', 'phi1e-2': 'phi1e-2fla', 'phi1e-4': 'phi1e-4fla', 'ab': 'abfla', 'pst': 'pstfla',
        'wg': 'wgfla', 'multi': 'multifla', 'off': 'offfla', 'offwg': 'offwgfla', 'scal': 'scalfla'}


def load(d):
    t = pd.read_csv(os.path.join(d, 'timings.tsv'), sep='\t')
    ok = set(t.label[t['exit'] == 0])
    FAILED.update(set(t.label[t['exit'] != 0]) - ok)       # never succeeded
    t = t[t['exit'] == 0].copy()
    t = t.groupby('label', sort=False).tail(1).set_index('label')
    t['cpu_s'] = t['user_s'] + t['sys_s']
    return t


class Agg(object):
    def __init__(self, rows, how='sum'):
        self.n = len(rows)
        if self.n == 0:
            self.wall = self.cpu = self.rss = None
            return
        f = (lambda x: x.sum()) if how == 'sum' else (lambda x: x.median())
        self.wall, self.cpu, self.rss = f(rows.wall_s), f(rows.cpu_s), rows.maxrss_mb.max()


def get(t, tool, tag, traits, chroms, threads, how='sum'):
    labels = ['%s.%s.%s.chr%s.t%d' % (tool, tag, tr, c, threads) for tr in traits for c in chroms]
    have = [l for l in labels if l in t.index]
    a = Agg(t.loc[have], how)
    a.complete = len(have) == len(labels)
    return a


def ft(a):
    if a is None or a.wall is None:
        return 'n/a'
    s = ('%.0f s' % a.wall) if a.wall >= 100 else ('%.1f s' % a.wall)
    return s if a.complete else s + ' (incomplete)'


def sp(a, b):
    if a is None or b is None or a.wall is None or b.wall is None or not (a.complete and b.complete):
        return ''
    x = a.wall / b.wall
    return ('%.0f×' % x) if x >= 10 else ('%.1f×' % x)


def fts(f, r):
    """time with the speed-up over r in brackets"""
    x = sp(r, f)
    return ft(f) + ((' (%s)' % x) if x else '')


def mem(a, b):
    if a is None or b is None or a.rss is None or b.rss is None:
        return ''
    return '%.1f GB → %.1f GB' % (a.rss / 1024.0, b.rss / 1024.0)


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


def ref_ok(t, tag, trait):
    """chromosomes on which the reference run exists / failed for good"""
    bad = [c for c in ALLC if 'ref.%s.%s.chr%s.t1' % (tag, trait, c) in FAILED]
    return [c for c in ALLC if c not in bad], bad


HEAD = ['task', 'PRS-CS', 'PRS-CS, 8 BLAS threads', 'fast, 1 thread', 'fast, 8 threads', '`--linalg=exact`, 1 thread',
        '`--linalg=exact`, 8 threads', 'peak memory (1 thread)', 'notes']


def row(t, name, tag, traits, chroms, how='sum', note='', ref8=False):
    r1 = get(t, 'ref', tag, traits, chroms, 1, how)
    r8 = get(t, 'ref', tag, traits, chroms, 8, how) if ref8 else None
    f1, f8 = get(t, 'fast', FAST[tag], traits, chroms, 1, how), get(t, 'fast', FAST[tag], traits, chroms, 8, how)
    e1, e8 = get(t, 'fast', tag, traits, chroms, 1, how), get(t, 'fast', tag, traits, chroms, 8, how)
    return [name, ft(r1), ft(r8) if ref8 else '', fts(f1, r1), fts(f8, r1), fts(e1, r1), fts(e8, r1), mem(r1, f1), note]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    d = args[0] if args else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
    t = load(d)
    out = []

    # ---- one trait
    out.append('**One trait** (default settings: `--phi` auto, 1,000 iterations. PRS-CS = PRScs.py with one BLAS thread '
               'unless stated; "fast" = `fastprscs.py` as it runs by default; speed-up over PRS-CS in brackets)\n')
    rows = [row(t, 'whole genome, simulated trait (1.18M SNPs)', 'genome', ['t1'], ALLC, note='sum of 22 per-chromosome runs')]
    okc, bad = ref_ok(t, 'genome', 'prca')
    rows.append(row(t, 'whole genome, prostate cancer GWAS', 'genome', ['prca'], okc,
                    note='sum of %d per-chromosome runs%s' % (len(okc), ('; PRS-CS stops on chromosome %s (section 8)'
                                                                         % ','.join(bad)) if bad else '')))
    rows.append(row(t, 'chromosome 1 (97,407 SNPs)', 'genome', ['t1'], ['1'], ref8=True))
    rows.append(row(t, 'chromosome 22 (17,278 SNPs)', 'genome', ['t1'], ['22'], ref8=True))
    rows.append(row(t, 'chromosome 22, six traits', 'genome', TRAITS6, ['22'], 'median', 'median over 6 simulated traits'))
    for name, tag, tr in (('chromosome 22, `--phi=1e-2`', 'phi1e-2', 't1'), ('chromosome 22, `--phi=1e-4 --write_psi`', 'phi1e-4', 't1'),
                          ('chromosome 22, `--a=1.5 --b=1 --beta_std`', 'ab', 't2'),
                          ('chromosome 22, 600 iterations, `--write_pst`', 'pst', 't3')):
        rows.append(row(t, name, tag, [tr], ['22'], note='trait ' + tr))
    out.append(table(HEAD, rows))

    # ---- many chains in one process
    rows = []
    for tr, name in (('t1', 'simulated trait'), ('prca', 'prostate cancer GWAS')):
        okc, bad = ref_ok(t, 'genome', tr)
        r = get(t, 'ref', 'genome', [tr], okc, 1)
        for T in (8, 16):
            f, e = get(t, 'fast', 'wgfla', [tr], ['all'], T), get(t, 'fast', 'wg', [tr], ['all'], T)
            if f.wall is None and e.wall is None:
                continue
            full = len(okc) == 22
            rows.append(['whole genome in one run, %s' % name, ft(r) + ('' if full else ' (%d chromosomes)' % len(okc)), '%d' % T,
                         fts(f, r) if full else ft(f), fts(e, r) if full else ft(e),
                         ('%.1f GB' % (f.rss / 1024.0)) if f.rss else ''])
    labels18 = [('genome', tr) for tr in TRAITS6] + [('phi1e-2', tr) for tr in TRAITS6] + [('phi1e-4', tr) for tr in TRAITS6]
    have = ['ref.%s.%s.chr22.t1' % x for x in labels18 if 'ref.%s.%s.chr22.t1' % x in t.index]
    r18 = Agg(t.loc[have])
    r18.complete = len(have) == 18
    for T in (8, 16):
        f, e = get(t, 'fast', 'multifla', ['+'.join(TRAITS6)], ['22'], T), get(t, 'fast', 'multi', ['+'.join(TRAITS6)], ['22'], T)
        if f.wall is None and e.wall is None:
            continue
        rows.append(['chromosome 22, 6 traits × 3 values of phi (18 chains) in one run', ft(r18) + ' (18 runs)', '%d' % T,
                     fts(f, r18), fts(e, r18), ('%.1f GB' % (f.rss / 1024.0)) if f.rss else ''])
    if rows:
        out.append('\n**Many chains in one process** (chromosomes, traits and `--phi` values share one thread pool; '
                   'PRS-CS = sum of the separate PRScs.py runs)\n')
        out.append(table(['task', 'PRS-CS', 'threads', 'fast', '`--linalg=exact`', 'peak memory (fast)'], rows))

    # ---- the official panel
    okc, bad = ref_ok(t, 'off', 'prca')
    if get(t, 'ref', 'off', ['prca'], okc, 1).wall is not None:
        note = 'sum of %d per-chromosome runs%s' % (len(okc), ('; PRS-CS stops on chromosome %s' % ','.join(bad)) if bad else '')
        rows = [row(t, 'whole genome, prostate cancer GWAS', 'off', ['prca'], okc, note=note),
                row(t, 'chromosome 1, simulated trait', 'off', ['t1'], ['1'], ref8=True),
                row(t, 'chromosome 22, simulated trait', 'off', ['t1'], ['22'], ref8=True)]
        out.append('\n**Official PRS-CS panel** (`ldblk_1kg_eur`, 1,117,425 SNPs)\n')
        out.append(table(HEAD, rows))
        r1 = get(t, 'ref', 'off', ['prca'], okc, 1)
        rows = []
        for T in (8, 16):
            f, e = get(t, 'fast', 'offwgfla', ['prca'], ['all'], T), get(t, 'fast', 'offwg', ['prca'], ['all'], T)
            if f.wall is None and e.wall is None:
                continue
            rows.append(['whole genome in one run, prostate cancer GWAS', ft(r1), '%d' % T, fts(f, r1), fts(e, r1),
                         ('%.1f GB' % (f.rss / 1024.0)) if f.rss else ''])
        if rows:
            out.append('')
            out.append(table(['task', 'PRS-CS', 'threads', 'fast', '`--linalg=exact`', 'peak memory (fast)'], rows))

    # ---- thread scaling (its own batch of jobs: tags scal / scalfla)
    rows = []
    for c, name in (('22', 'chromosome 22 (17,278 SNPs, 24 blocks)'), ('1', 'chromosome 1 (97,407 SNPs, 133 blocks)')):
        r, r8 = get(t, 'ref', 'scal', ['t1'], [c], 1), get(t, 'ref', 'scal', ['t1'], [c], 8)
        for tag, lab in (('scalfla', 'fast'), ('scal', '`--linalg=exact`')):
            rows.append([name, lab, ft(r), ft(r8)] + [fts(get(t, 'fast', tag, ['t1'], [c], T), r) for T in (1, 2, 4, 8, 16)])
    if any(r[4] != 'n/a' for r in rows):
        out.append('\n**Threads** (one chromosome of the simulated trait; these runs were submitted together as one batch)\n')
        out.append(table(['', 'mode', 'PRS-CS', 'PRS-CS, 8 BLAS threads', '1 thread', '2', '4', '8', '16'], rows))

    text = '\n'.join(out) + '\n'
    if '--readme' in sys.argv:
        path = sys.argv[sys.argv.index('--readme') + 1]
        s = open(path).read()
        a, b = '<!-- results:begin -->', '<!-- results:end -->'
        s = s[:s.index(a) + len(a)] + '\n' + text + s[s.index(b):]
        open(path, 'w').write(s)
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
