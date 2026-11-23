#!/bin/bash
# fastStatGen: fastldsc.py --l2.   usage: ours.sh SET OUTDIR THREADS
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; use_py312; threads $THR
case $SET in dev) CHRS="22";; test) CHRS="21 10";; esac
D=$DATA/ldsc
for C in $CHRS; do
  $TI l2.plain.chr$C $OUT/perf.tsv -- python3 $SUITE/ldsc/fastldsc.py --l2 --bfile $D/1000G.EUR.QC.$C --ld-wind-cm 1 \
      --print-snps $D/print_snps.txt --out $OUT/plain.$C --n-threads $THR
  $TI l2.annot.chr$C $OUT/perf.tsv -- python3 $SUITE/ldsc/fastldsc.py --l2 --bfile $D/1000G.EUR.QC.$C --ld-wind-cm 1 \
      --annot $D/baselineLD.$C.annot.gz --print-snps $D/print_snps.txt --out $OUT/annot.$C --n-threads $THR
done
