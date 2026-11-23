#!/usr/bin/env python3
"""results/compare.txt (written by bench/cluster/compare_all.sh) -> the equivalence table of the README.

    python bench/summarize_compare.py [results/compare.txt] [--readme README.md]
"""
import os
import re
import sys

GROUPS = [
    # fastprscs as it runs by default (--linalg=fast)
    ('**Default mode.** One chromosome per run, 1 and 8 threads',
     r'^linalg-fast\.(t\d|prca)\.t\d+\.vs\.ref$',
     'simulated trait t1 on 22 chromosomes; prostate cancer on the 21 chromosomes PRS-CS completes; traits t2-t6 on chromosome 22'),
    ('Default mode. Option combinations (chromosome 22)',
     r'^linalg-fast\.(phi1e-2|phi1e-4|ab|pst)\.',
     '`--phi=1e-2`, `--phi=1e-4 --write_psi`, `--a=1.5 --b=1 --beta_std`, '
     '`--n_iter=600 --n_burnin=300 --thin=3 --write_pst` (100 posterior samples per SNP), 1 and 8 threads'),
    ('Default mode. Thread counts', r'^linalg-fast\.(scal\.|t1\.t8\.vs\.t1)',
     '1, 2, 4, 8 and 16 threads (chromosomes 1 and 22); 8 threads against 1 thread on all chromosomes'),
    ('Default mode. Many chains in one process',
     r'^linalg-fast\.(multi|wholegenome)',
     '18 chains (6 traits × 3 values of φ) at 8 and 16 threads against 18 PRS-CS runs; all chromosomes of a trait in one process'),
    ('Default mode. Official PRS-CS panel',
     r'^official\.linalg-fast',
     'prostate cancer on 22 chromosomes at 1 and 8 threads and in one process (8, 16 threads); simulated trait on chromosomes 1 and 22'),
    # --linalg=exact
    ('**`--linalg=exact`.** One chromosome per run, 1 and 8 threads',
     r'^(genome|chr22)\..*\.vs\.ref$',
     'as for the default mode'),
    ('`--linalg=exact`. Option combinations (chromosome 22)',
     r'^(phi1e-2|phi1e-4|ab|pst|seed\d)\.fast',
     'the same, `--phi=1e-2` and `--phi=1e-4` for all six traits, `--seed=2`, `--seed=3`'),
    ('`--linalg=exact`. Thread counts', r'^(threads\.|scal\.fast)', '1, 2, 4, 8 and 16 threads (chromosomes 1 and 22)'),
    ('`--linalg=exact`. Many chains in one process', r'^(multi|wholegenome)-', 'as for the default mode'),
    ('`--linalg=exact`. Official PRS-CS panel', r'^official\.(prca|t1|wholegenome)', 'as for the default mode'),
    ('PRS-CS against itself: 4 or 8 BLAS threads vs 1',
     r'(^|\.)ref\.blas', 'chromosomes 1 and 22, both panels, two batches'),
]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = args[0] if args else os.path.join(here, 'results', 'compare.txt')
    rows, seeds = [], []
    for line in open(path):
        t = line.rstrip('\n').split('\t')
        if len(t) > 2 and t[1] == 'SUMMARY':
            num = lambda x: int(x.split()[0])                      # noqa: E731
            rows.append((t[0], num(t[2]), num(t[3]), num(t[4]), num(t[5]), num(t[6]), float(t[7].split()[-1])))
        elif t[0].startswith('ref.seed') and len(t) > 5 and 'correlation' in t[-1]:
            seeds.append(float(t[-1].split()[-1]))
    out = ['| | compared with PRS-CS (same `--seed`) | result |', '|---|---|---|']
    for name, rx, desc in GROUPS:
        g = [r for r in rows if re.search(rx, r[0])]
        files, same, miss, vals, diff = (sum(r[i] for r in g) for i in (1, 2, 3, 4, 5))
        worst = max([r[6] for r in g] or [0.0])
        if files == 0:
            continue
        res = '**%d of %d files byte-identical**' % (same, files) if same == files else \
            '%d of %d files byte-identical; %d of %d values differ, largest relative difference %.1e%s' % (
                same, files, diff, vals, worst, ('; %d files missing' % miss) if miss else '')
        out.append('| %s | %s | %s (%s values) |' % (name, desc, res, '{:,}'.format(vals)))
    if seeds:
        out.append('| PRS-CS against itself: other seeds | chromosome 22 of trait t1, seeds 1, 2, 3 | every value differs; '
                   'correlation of the posterior effect sizes %.2f-%.2f |' % (min(seeds), max(seeds)))
    text = '\n'.join(out) + '\n'
    if '--readme' in sys.argv:
        rp = sys.argv[sys.argv.index('--readme') + 1]
        s = open(rp).read()
        a, b = '<!-- equivalence:begin -->', '<!-- equivalence:end -->'
        s = s[:s.index(a) + len(a)] + '\n' + text + s[s.index(b):]
        open(rp, 'w').write(s)
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
