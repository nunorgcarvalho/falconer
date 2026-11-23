#!/bin/bash
# Falconer: falconer smr, all traits of an analysis in one call, eQTL data in the native layout.
#   usage: ours.sh SET OUTDIR THREADS
# Writes OUTDIR/<analysis>.<trait>.smr.
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/smr.sh"; use_py312; threads 1
while read -r NAME BESD NATIVE BFILE GWAS TRAITS; do
  FILES=$(for T in ${TRAITS//,/ }; do printf "%s/%s/%s.ma " $SMR_DATA $GWAS $T; done)
  $TI smr.$NAME $OUT/perf.tsv -- $FALCONER_SMR --beqtl-summary $SMR_DATA/$NATIVE --bfile $SMR_DATA/$BFILE \
      --sumstats $FILES --names ${TRAITS//,/ } --threads $THR --out $OUT/$NAME
  if [ $SET = multi ] && [ $THR = 1 ]; then
    # for information (perf_single.tsv, not part of the run's totals): the same traits one call each,
    # and the same single call on the BESD files instead of the native layout (perf_besd.tsv)
    mkdir -p $OUT/single
    for T in ${TRAITS//,/ }; do
      $TI single.$NAME.$T $OUT/perf_single.tsv -- $FALCONER_SMR --beqtl-summary $SMR_DATA/$NATIVE --bfile $SMR_DATA/$BFILE \
          --sumstats $SMR_DATA/$GWAS/$T.ma --names $T --threads 1 --out $OUT/single/$NAME > /dev/null
    done
    mkdir -p $OUT/besd
    $TI besd.$NAME $OUT/perf_besd.tsv -- $FALCONER_SMR --beqtl-summary $SMR_DATA/$BESD --bfile $SMR_DATA/$BFILE \
        --sumstats $FILES --names ${TRAITS//,/ } --threads 1 --out $OUT/besd/$NAME > /dev/null
  fi
done < <(smr_analyses $SET)
