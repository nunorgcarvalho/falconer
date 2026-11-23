#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# Many traits on one node: 10 separate MPH runs vs one fastgreml --each_trait run.
# usage: many.sh TAG SET THREADS
TAG=$1; SET=$2; THR=$3
ROOT=$FALCONER_WORK; W=$FALCONER_SCRATCH/greml/$TAG
export FASTGREML_DIR=$ROOT/greml
case $SET in all) C="all";; g) C=$(seq -f "g%g" 1 10);; ld) C=$(seq -f "ld%g" 1 6);; esac
hostname; uptime
for c in $C; do cat $W/grm/$c.grm.bin > /dev/null; done
TR=q1,q2,q3,q4,q5,q6,q7,q8,q9,q10
$ROOT/greml_jobs/run.sh fast $TAG $TR $SET $THR each_chol --each_trait --solver chol | tail -1
$ROOT/greml_jobs/run.sh fast $TAG $TR $SET $THR each_pcg --each_trait --solver pcg | tail -1
for t in $(echo $TR | tr "," " "); do $ROOT/greml_jobs/run.sh mph $TAG $t $SET $THR many | tail -1; done
[ -n "$SKIP_EXACT" ] || $ROOT/greml_jobs/run.sh fast $TAG $TR $SET $THR each_exact --each_trait --solver direct --double | tail -1
