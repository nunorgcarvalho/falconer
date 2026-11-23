#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: mesc_h2med.sh WHICH(orig|fast) EXPNAME(indiv|ssg8) [THR]
# h2med for the 3 simulated traits from the expression scores work/mesc/fast/EXPNAME.<chr>.*
WHICH=$1; E=$2; THR=${3:-1}; R=$FALCONER_WORK
for t in 1 2 3; do
  if [ $WHICH = orig ]; then
    $R/jobs/mesc_base.sh h2med.$E.t$t h2med.$E.t$t --h2med $R/work/mesc/full.$t.sumstats.gz --exp-chr $R/work/mesc/fast/$E
  else
    $R/jobs/mesc_fast.sh h2med.$E.t$t $THR h2med.$E.t$t.thr$THR --h2med $R/work/mesc/full.$t.sumstats.gz --exp-chr $R/work/mesc/fast/$E
  fi
done
