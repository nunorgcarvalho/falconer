#!/bin/bash
# Falconer: falconer impute, all traits of the set in one call.   usage: ours.sh SET OUTDIR THREADS
# No LD is precomputed: the panel's PLINK files are read directly.
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/impute.sh"; use_py312; threads 1
case $SET in dev|multi) CHRS="22";; test) CHRS="21 10";; esac
D=$DATA/impute/$SET
NAMES=$(cat $D/traits.txt); FILES=$(for t in $NAMES; do printf "%s/%s.sumstats.gz " $D $t; done)
$TI impute.all $OUT/perf.tsv -- $FALCONER impute --sumstats $FILES --names $NAMES --bfile $DATA/ldsc/1000G.EUR.QC.@ \
    --chr $CHRS --threads $THR --out $OUT/imp
if [ $SET = multi ] && [ $THR = 1 ]; then
  # for information (perf_single.tsv, not part of the run's totals): the same traits one call each
  mkdir -p $OUT/single
  for t in $NAMES; do
    $TI single.$t $OUT/perf_single.tsv -- $FALCONER impute --sumstats $D/$t.sumstats.gz --names $t \
        --bfile $DATA/ldsc/1000G.EUR.QC.@ --chr $CHRS --threads 1 --out $OUT/single/imp > /dev/null
  done
fi
