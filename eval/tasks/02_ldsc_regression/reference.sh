#!/bin/bash
# Published tool: ldsc.py --h2 / --rg (Python 2.7).   usage: reference.sh SET OUTDIR
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/ldsc.sh"; threads 1
source "$EVAL/tasks/02_ldsc_regression/sets.sh" $SET
for t in $H2; do
  $TI h2.$t $OUT/perf.tsv -- $LDSC_PY2 --h2 $SS/$t.sumstats.gz $UNI --out $OUT/h2.$t
done
for t in $PART; do
  $TI part.$t $OUT/perf.tsv -- $LDSC_PY2 --h2 $SS/$t.sumstats.gz $BASE --out $OUT/part.$t
done
i=0
for L in "${RGRUNS[@]}"; do i=$((i+1))
  $TI rg.$i $OUT/perf.tsv -- $LDSC_PY2 --rg $(rglist "$L") $UNI --out $OUT/rg.$i
done
