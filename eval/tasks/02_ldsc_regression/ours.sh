#!/bin/bash
# fastStatGen: fastldsc.py --h2 / --rg.   usage: ours.sh SET OUTDIR THREADS
# Reads the reference LD Score / weight / annotation-overlap files from their binary cache
# ($LDSC_CACHE, filled once by setup/stage_ldsc_family.sh native02); NATIVE=0 parses the text files.
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/ldsc.sh"; use_py312; threads $THR
source "$EVAL/tasks/02_ldsc_regression/sets.sh" $SET
F="$FASTLDSC --n-threads $THR"
[ "${NATIVE:-1}" = 1 ] && F="$F --cache-dir $LDSC_CACHE"
# all traits of a kind in one run against one in-memory reference: writes <out>.<trait>.log[/.results]
# (a single trait is written as <out>.log, so it gets the trait name in --out)
many() {  # many KIND "TRAITS" REFERENCE-OPTIONS...
  local kind=$1 list=$2; shift 2
  set -- $list -- "$@"
  if [ "$2" = "--" ]; then local t=$1; shift 2; $TI $kind.$t $OUT/perf.tsv -- $F --h2 $SS/$t.sumstats.gz "$@" --out $OUT/$kind.$t
  else while [ "$1" != "--" ]; do shift; done; shift; $TI $kind.all $OUT/perf.tsv -- $F --h2 $(rglist "$list") "$@" --out $OUT/$kind; fi
}
many h2 "$H2" $UNI
many part "$PART" $BASE
if [ -n "$RGALL" ]; then
  # every pair of the list in one run: each file parsed once, per-trait fits reused; writes rg.rg.tsv
  $TI rg.allpairs $OUT/perf.tsv -- $F --rg $(rglist "$RGALL") --rg-all-pairs $UNI --out $OUT/rg
else
  i=0
  for L in "${RGRUNS[@]}"; do i=$((i+1))
    $TI rg.$i $OUT/perf.tsv -- $F --rg $(rglist "$L") $UNI --out $OUT/rg.$i
  done
fi
