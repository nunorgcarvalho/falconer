#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# correctness check of all solvers on the small cohort
R=$FALCONER_WORK/greml_jobs/run.sh
hostname; uptime
$R fast s5k q1 g 8 d64 --solver direct --double | tail -1
$R fast s5k q1 g 8 d32 --solver direct | tail -1
$R fast s5k q1 g 8 chol --solver chol | tail -1
$R fast s5k q1 g 8 pcg --solver pcg | tail -1
FASTGREML_MKL=0 $R fast s5k q1 g 8 chol_noMKL --solver chol | tail -1
$R fast s5k q1,q2 g5 8 bd64 --solver direct --double | tail -1
$R fast s5k q1,q2 g5 8 bchol --solver chol | tail -1
$R fast s5k q1,q2 g5 8 bpcg --solver pcg | tail -1
$R mph s5k q1 g 8 chk | tail -1
