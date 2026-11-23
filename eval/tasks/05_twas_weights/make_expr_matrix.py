#!/usr/bin/env python3
"""Per-gene phenotype files (FUSION's input) -> one expression matrix (batch input of
`fasttwas weights --expr`): "#chr start end gene_id <IID> ..." with one row per gene.
usage: make_expr_matrix.py GENES.tsv GENES_DIR OUT.bed.gz"""
import gzip
import sys

genes, gdir, out = sys.argv[1:4]
with gzip.open(out, 'wt') as o:
    for i, ln in enumerate(open(genes)):
        f = ln.split()
        if i == 0:
            continue
        rows = [x.split() for x in open('%s/%s.pheno' % (gdir, f[0]))]
        if i == 1:
            iid = [r[1] for r in rows]
            o.write('#chr\tstart\tend\tgene_id\t' + '\t'.join(iid) + '\n')
        assert [r[1] for r in rows] == iid
        o.write('\t'.join([f[1], f[2], f[3], f[0]] + [r[2] for r in rows]) + '\n')
