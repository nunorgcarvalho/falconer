#!/bin/bash
# Published tool: SMR 1.3.1 (`smr --smr`, defaults), one run per trait, one thread.
#   usage: reference.sh SET OUTDIR
# Writes OUTDIR/<analysis>.<trait>.smr (and SMR's own .snp_failed_freq_ck.list).
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/smr.sh"; threads 1
while read -r NAME BESD NATIVE BFILE GWAS TRAITS; do
  for T in ${TRAITS//,/ }; do
    $TI smr.$NAME.$T $OUT/perf.tsv -- $SMR_BIN --bfile $SMR_DATA/$BFILE --gwas-summary $SMR_DATA/$GWAS/$T.ma \
        --beqtl-summary $SMR_DATA/$BESD --thread-num 1 --out $OUT/$NAME.$T > $OUT/$NAME.$T.log 2>&1
    # for information (perf_v143.tsv, not part of the run's totals): the same run with SMR 1.4.3
    if [ -x "$SMR_BIN_NEW" ]; then
      mkdir -p $OUT/v143
      $TI smr143.$NAME.$T $OUT/perf_v143.tsv -- $SMR_BIN_NEW --bfile $SMR_DATA/$BFILE --gwas-summary $SMR_DATA/$GWAS/$T.ma \
          --beqtl-summary $SMR_DATA/$BESD --thread-num 1 --out $OUT/v143/$NAME.$T > $OUT/v143/$NAME.$T.log 2>&1
    fi
  done
done < <(smr_analyses $SET)
