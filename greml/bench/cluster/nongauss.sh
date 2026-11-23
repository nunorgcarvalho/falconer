#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
export FASTGREML_DIR=$FALCONER_WORK/greml_dev
R=$FALCONER_WORK/greml_jobs/run.sh
$R fast $1 t1,t2,t3,t4,t5,t6,t7,t8,t9,t10 all 16 cox --solver chol --estimator pql --cox_event e1,e2,e3,e4,e5,e6,e7,e8,e9,e10 | tail -1
$R fast $1 b1,b2,b3,b4,b5,b6,b7,b8,b9,b10 all 16 logit --solver chol --binary logit --estimator pql --each_trait | tail -1
$R fast $1 b1,b2,b3,b4,b5,b6,b7,b8,b9,b10 all 16 probit --solver chol --binary probit --estimator pql --each_trait | tail -1
$R fast $1 b1,b2,b3,b4,b5,b6,b7,b8,b9,b10 all 16 lin01 --solver chol --each_trait | tail -1
$R fast $1 q1,q2,q3,q4,q5,q6,q7,q8,q9,q10 all 16 lin --solver chol --each_trait | tail -1
