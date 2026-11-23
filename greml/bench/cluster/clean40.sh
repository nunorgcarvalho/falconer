#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
J=$FALCONER_WORK/greml_jobs
$J/pair.sh s40k q1 all 16 1 chol pcg
$J/pair.sh s40k q1 ld 16 1 chol pcg
$J/pair.sh s40k q1,q2 all 16 1 chol pcg
$J/pair.sh s40k q1 g 16 1 chol pcg
