#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# n = 100k, one GRM: fastgreml only (MPH does not fit in the 30-minute debug limit)
J=$FALCONER_WORK/greml_jobs
hostname; uptime
cat $FALCONER_SCRATCH/greml/s100k/grm/all.grm.bin > /dev/null
$J/run.sh fast s100k q1 all 16 pcg.clean --solver pcg | tail -1
$J/run.sh fast s100k q1 all 16 chol.clean --solver chol | tail -1
