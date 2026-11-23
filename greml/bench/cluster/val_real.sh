#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# REML (marginal working response) on the binary / survival traits of a simulated cohort:
# one GRM (probit, logit, Cox) and six GRMs (probit, Cox); with a second argument "pql"
# also PQL for comparison.   usage: val_real.sh TAG [pql]
J=$FALCONER_WORK/greml_jobs
for C in "all probit" "all cox" "all logit" "ld probit" "ld cox"; do $J/glmm_real.sh $1 $C reml; done
if [ "$2" = "pql" ]; then for C in "all probit" "all cox" "ld probit" "ld cox"; do SOLVER=chol $J/glmm_real.sh $1 $C pql; done; fi
