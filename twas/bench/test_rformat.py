#!/usr/bin/env python3
"""Check fasttwas.rformat against R's format() on random numeric vectors.
usage: test_rformat.py RSCRIPT [N_VECTORS]   (writes vectors, runs R, compares strings)"""
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fasttwas import rformat  # noqa: E402

rscript = sys.argv[1]
nvec = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
random.seed(1)
vecs = []
for k in range(nvec):
    n = random.choice([1, 1, 2, 3, 5, 8])
    kind = random.random()
    v = []
    for _ in range(n):
        if kind < 0.25:
            x = random.gauss(0, 1) * 10 ** random.randint(-3, 3)
        elif kind < 0.5:
            x = random.random() * 10 ** random.randint(-40, 2)
        elif kind < 0.6:
            x = float(random.randint(-2000, 200000))
        elif kind < 0.7:
            x = round(random.gauss(0, 5), random.randint(0, 3))
        elif kind < 0.8:
            x = random.choice([0.0, 1.0, 0.5, 9996.0, 99.96, 0.09996, 1e5, 1e15, 123456.7, 1e-5, 0.0001])
        else:
            x = random.gauss(0, 3)
        if random.random() < 0.05:
            x = float('nan')
        v.append(x)
    vecs.append((random.choice([2, 3, 3, 3, 7]), v))
d = tempfile.mkdtemp()
with open(os.path.join(d, 'in.txt'), 'w') as f:
    for dig, v in vecs:
        f.write('%d\t%s\n' % (dig, ' '.join('NA' if x != x else repr(x) for x in v)))
r = '''
con = file("%s/in.txt"); L = readLines(con); close(con)
out = character(length(L))
for (i in seq_along(L)) { p = strsplit(L[i], "\\t")[[1]]; x = suppressWarnings(as.numeric(strsplit(p[2], " ")[[1]]))
  out[i] = paste(format(x, digits=as.integer(p[1])), collapse="|") }
writeLines(out, "%s/out.txt")
''' % (d, d)
subprocess.run([rscript, '-e', r], check=True)
bad = 0
for (dig, v), line in zip(vecs, open(os.path.join(d, 'out.txt')).read().split('\n')):
    mine = '|'.join(rformat.format_real([None if x != x else x for x in v], dig))
    if mine != line:
        bad += 1
        if bad <= 10:
            print('MISMATCH digits=%d %r\n   R   : %s\n   mine: %s' % (dig, v, line, mine))
print('%d vectors, %d mismatches' % (len(vecs), bad))
sys.exit(1 if bad else 0)
