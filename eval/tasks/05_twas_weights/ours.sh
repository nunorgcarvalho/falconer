#!/bin/bash
# fastStatGen: fasttwas.py weights, batch mode on the native input (one expression matrix +
# the study genotypes by chromosome), all genes of a batch in one process.
# usage: ours.sh SET OUTDIR THREADS
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/twas.sh"; use_py312; threads 1
case $SET in dev) BATCHES="d1";; test) BATCHES="t1 t2";; multi) BATCHES="m1";; esac
T=$EVAL/tasks/05_twas_weights
for B in $BATCHES; do
  D=$TWAS_DATA/weights/$B
  mkdir -p $OUT/wgt
  $TI weights.$B $OUT/perf.tsv -- $FASTTWAS weights --bfile "$D/study.{chr}" --expr $TWAS_NATIVE/weights/$B/expr.bed.gz \
      --covar $D/covar.txt --out $OUT/wgt/$B --models blup,lasso,top1,enet --threads $THR
  python3 $T/collect.py $OUT/wgt/$B $OUT/$B $D/genes.tsv                      # not timed
done
