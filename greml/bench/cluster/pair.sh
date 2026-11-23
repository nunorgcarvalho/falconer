#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# Paired benchmark on ONE node: MPH and fastgreml back to back, page cache warmed first.
# usage: pair.sh TAG TRAIT SET THREADS REPS [fast variants...]   e.g. pair.sh s20k q1 g 16 2 chol pcg
TAG=$1; TRAIT=$2; SET=$3; THR=$4; REPS=$5; shift 5
ROOT=$FALCONER_WORK; W=$FALCONER_SCRATCH/greml/$TAG
case $SET in all) C="all";; g) C=$(seq -f "g%g" 1 10);; ld) C=$(seq -f "ld%g" 1 6);; chr) C=$(seq -f "chr%g" 1 22);; g5) C=$(seq -f "g%g" 1 5);; h) C=$(seq -f "h%g" 1 4);; esac
hostname; lscpu | grep "Model name"; uptime
for c in $C; do cat $W/grm/$c.grm.bin > /dev/null; done      # same (warm) I/O state for every run
for r in $(seq 1 $REPS); do
  $ROOT/greml_jobs/run.sh mph $TAG $TRAIT $SET $THR pair$r | tail -1
  for v in "$@"; do
    case $v in
      chol) X="--solver chol";; pcg) X="--solver pcg";; direct) X="--solver direct";;
      chol30) X="--solver chol --num_random_vectors 30";; pcg30) X="--solver pcg --num_random_vectors 30";;
      each) X="--each_trait --solver chol";; *) X="";;
    esac
    $ROOT/greml_jobs/run.sh fast $TAG $TRAIT $SET $THR $v.pair$r $X | tail -1
  done
done
