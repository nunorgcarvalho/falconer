#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# case-control experiment and the COXMM comparison (two values of M) side by side
J=$FALCONER_WORK/greml_jobs; L=$FALCONER_WORK/greml_logs
$J/coxmm_nm.sh 3000 300 3 > $L/coxmm_nm.m300.log 2>&1 &
$J/coxmm_nm.sh 3000 30000 3 > $L/coxmm_nm.m30000.log 2>&1 &
$J/casecontrol.sh 0.02 16000
wait
tail -n 12 $L/coxmm_nm.m300.log $L/coxmm_nm.m30000.log
