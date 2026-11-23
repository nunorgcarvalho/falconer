#!/bin/bash
# Published tool: ldsc.py --l2 (Python 2.7).   usage: reference.sh SET OUTDIR
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; threads 1
case $SET in dev) CHRS="22";; test) CHRS="21 10";; esac
D=$DATA/ldsc
for C in $CHRS; do
  $TI l2.plain.chr$C $OUT/perf.tsv -- $LDSC_PY2 --l2 --bfile $D/1000G.EUR.QC.$C --ld-wind-cm 1 \
      --print-snps $D/print_snps.txt --out $OUT/plain.$C
  $TI l2.annot.chr$C $OUT/perf.tsv -- $LDSC_PY2 --l2 --bfile $D/1000G.EUR.QC.$C --ld-wind-cm 1 \
      --annot $D/baselineLD.$C.annot.gz --print-snps $D/print_snps.txt --out $OUT/annot.$C
done
