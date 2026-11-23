#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
J=$FALCONER_WORK/greml_jobs
SKIP_EXACT=1 $J/many.sh s20k ld 16
$J/pair.sh s20k q1 all 16 2 chol pcg
$J/pair.sh s20k q1 g 16 1 chol pcg
