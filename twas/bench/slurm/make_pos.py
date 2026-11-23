#!/usr/bin/env python3
"""make_pos.py GENES.tsv WEIGHTS_DIR OUT.pos [N] : FUSION .pos list for the .wgt.RDat files present in WEIGHTS_DIR"""
import os, sys
genes, wdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
n = sys.argv[4] if len(sys.argv) > 4 else "NA"
name = os.path.basename(wdir.rstrip("/"))
with open(out, "w") as o:
    o.write("PANEL\tWGT\tID\tCHR\tP0\tP1\tN\n")
    for i, l in enumerate(open(genes)):
        f = l.split()
        if i == 0 or not os.path.exists(os.path.join(wdir, f[0] + ".wgt.RDat")):
            continue
        o.write("\t".join([name, name + "/" + f[0] + ".wgt.RDat", f[0], f[1], f[2], f[3], n]) + "\n")
