#!/bin/bash
# Published tool on the survival sets: COXMM (Cox proportional-hazards mixed model, Laplace
# approximation), one run per trait, one thread.   usage: survival_reference.sh SET OUTDIR
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/greml.sh"; threads 1
D=$DATA/greml/$SET
for G in $(cat $D/groups.txt); do
  for TRAIT in $(cat $D/$G/traits.txt); do
    $TI $G.$TRAIT $OUT/perf.tsv -- $COXMM_PY $COXMM -e $D/$G/events/$TRAIT.tsv -g $D/$G/gcta -f $D/$G/fixed.tsv \
        -s IID -o $OUT/$G.$TRAIT.coxmm.txt
  done
done
( use_py312; python3 "$EVAL/tasks/08_greml/collect_survival.py" coxmm $D $OUT )
