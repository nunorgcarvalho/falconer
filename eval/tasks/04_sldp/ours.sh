#!/bin/bash
# fastStatGen: fastsldp.py.   usage: ours.sh SET OUTDIR THREADS
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/ldsc.sh"; use_py312; threads $THR
source "$EVAL/tasks/04_sldp/sets.sh" $SET $OUT
CFG="--config $W/config.json --n-threads $THR"
# --no-R2: the second decomposition is only read by non-default regression weights
[ $PREP = 1 ] && $TI refpanel $OUT/perf.tsv -- $FASTSLDP preprocessrefpanel $CFG --no-R2 --chroms $CHRS
[ $PREP = 1 ] && $TI annot $OUT/perf.tsv -- $FASTSLDP preprocessannot $CFG --sannot-chr $AN --chroms $ACHRS
PSS=""
for k in $TRAITS; do
  # --set-h2g: the published estimator's heritability (fastsldp's default is an LD Score regression fit)
  $TI pheno.$k $OUT/perf.tsv -- $FASTSLDP preprocesspheno $CFG --sumstats-stem $W/pheno/sim.$k --set-h2g $(h2g_of $k) --chroms 1 $CHRS
  if [ $SET = multi ]; then PSS="$PSS $W/pheno/sim.$k.KG3.95/"; else
    $TI sldp.$k $OUT/perf.tsv -- $FASTSLDP sldp $CFG --pss-chr $W/pheno/sim.$k.KG3.95/ --sannot-chr $AN \
        --chroms $CHRS --seed 0 --outfile-stem $OUT/sim.$k
  fi
done
# multi: all traits against the annotations in one run (signed LD profiles read once); writes all.gwresults
if [ $SET = multi ]; then
  $TI sldp.all $OUT/perf.tsv -- $FASTSLDP sldp $CFG --pss-chr $PSS --sannot-chr $AN \
      --chroms $CHRS --seed 0 --outfile-stem $OUT/all
fi
