#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# Binary and survival traits of a simulated cohort (realistic LD, covariates incl. ancestry).
# usage: glmm_real.sh TAG GRMSET(all|ld) MODEL(probit|logit|cox) [ESTIMATOR(reml|pql)]
ROOT=$FALCONER_WORK; R=$ROOT/greml_jobs/run.sh
TAG=$1; SET=$2; MODEL=$3; EST=${4-reml}
B=b1,b2,b3,b4,b5,b6,b7,b8,b9,b10; T=t1,t2,t3,t4,t5,t6,t7,t8,t9,t10; E=e1,e2,e3,e4,e5,e6,e7,e8,e9,e10
hostname; uptime
if [ "$MODEL" = "cox" ]; then
  $R fast $TAG $T $SET 16 cox_$EST --cox_event $E --estimator $EST ${SOLVER:+--solver $SOLVER} | tail -1
else
  $R fast $TAG $B $SET 16 ${MODEL}_$EST --binary $MODEL --each_trait --estimator $EST ${SOLVER:+--solver $SOLVER} | tail -1
fi
