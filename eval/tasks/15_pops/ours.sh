#!/bin/bash
# Falconer: falconer pops, all traits of the set (and all left-out chromosomes) in one call.
#   usage: ours.sh SET OUTDIR THREADS
# The feature matrix is read from the suite's one-file layout (data/pops/native; conversion timed in prep.tsv).
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/pops.sh"; use_py312; threads 1
source "$EVAL/tasks/15_pops/sets.sh"
PREF=$(for t in $TRAITS; do printf "%s/magma/%s " $D $t; done)
RUN="$FPOPS --gene-annot-path $ANNOT --features $NATIVE --control-features-path $CONTROL"
LOPT=""; [ -z "$LOCO" ] || LOPT="--loco-chr $LOCO --loco-write-folds"
$TI pops.all $OUT/perf.tsv -- $RUN --magma-prefix $PREF --names $TRAITS $LOPT --threads $THR --out-prefix $OUT/pops
if [ $SET = multi ]; then
  # For information only (separate perf files, not part of the run's totals):
  mkdir -p $OUT/loco $OUT/single $OUT/pubfmt $OUT/shared
  # NOT the published model: one error-covariance ridge for all traits (--error-cov-ridge 1.0), so that the 16
  # traits, which have the same MAGMA correlations, share one whitening of the features
  $TI shared.all $OUT/perf_shared.tsv -- $RUN --magma-prefix $PREF --names $TRAITS --error-cov-ridge 1.0 --threads $THR --out-prefix $OUT/shared/pops > $OUT/shared/log.txt
  if [ $THR = 1 ]; then
    # the same traits read from the published layout of the feature matrix
    $TI pubfmt.all $OUT/perf_pubfmt.tsv -- $FPOPS --gene-annot-path $ANNOT --feature-mat-prefix $FEAT --num-feature-chunks $NCH \
        --control-features-path $CONTROL --magma-prefix $PREF --names $TRAITS --threads 1 --out-prefix $OUT/pubfmt/pops > $OUT/pubfmt/log.txt
    # one call per trait
    for t in $TRAITS; do
      $TI single.$t $OUT/perf_single.tsv -- $RUN --magma-prefix $D/magma/$t --names $t --threads 1 --out-prefix $OUT/single/pops > /dev/null
    done
  else
    # every chromosome left out for every trait (the published program would need 22 more runs per trait);
    # only with several threads: on one thread it takes about 6 minutes of the 30 a recording job has
    $TI loco22.all $OUT/perf_loco.tsv -- $RUN --magma-prefix $PREF --names $TRAITS --loco --threads $THR --out-prefix $OUT/loco/pops > $OUT/loco/log.txt
  fi
fi
