#!/usr/bin/env python3
"""Run a command; append its wall time, CPU time and peak memory as one TSV line.

usage: timeit.py LABEL PERF.tsv -- command [args...]
Columns: label, wall_s, user_s, sys_s, maxrss_mb (peak resident memory of the command and
its children), exit, host, cpus.  Needs only the Python standard library.
"""
import os
import resource
import socket
import subprocess
import sys
import time

label, results = sys.argv[1], sys.argv[2]
cmd = sys.argv[4:]
t0 = time.time()
rc = subprocess.call(cmd)
wall = time.time() - t0
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
line = '\t'.join(map(str, [label, round(wall, 2), round(ru.ru_utime, 2), round(ru.ru_stime, 2),
                           round(ru.ru_maxrss / 1024.0, 1), rc, socket.gethostname(),
                           os.environ.get('SLURM_CPUS_PER_TASK', os.environ.get('SLURM_CPUS_ON_NODE', 'NA'))]))
new = not os.path.exists(results) or os.path.getsize(results) == 0
with open(results, 'a') as f:
    if new:
        f.write('label\twall_s\tuser_s\tsys_s\tmaxrss_mb\texit\thost\tcpus\n')
    f.write(line + '\n')
sys.stderr.write('TIMEIT ' + line + '\n')
sys.exit(rc)
