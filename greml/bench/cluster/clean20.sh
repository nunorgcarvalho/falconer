#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# clean timings on an exclusive node (debug partition, 30 minutes)
J=$FALCONER_WORK/greml_jobs
$J/pair.sh s20k q1 all 16 1 chol pcg
$J/pair.sh s20k q1 ld 16 1 chol pcg
$J/pair.sh s20k q1 g 16 1 chol pcg
$J/pair.sh s20k q1,q2 all 16 1 chol pcg
$J/pair.sh s20k q1,q2 g5 16 1 chol pcg
SKIP_EXACT=1 $J/many.sh s20k ld 16
$J/pair.sh s20k q1 chr 16 1 chol pcg
