#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
module load R/4.5.1 >/dev/null 2>&1
O=$FALCONER_SCRATCH/greml/s5k/surv
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
R_LIBS=$FALCONER_WORK/envs/Rlib Rscript $FALCONER_WORK/greml_dev/bench/coxme_ref.R $O/t$1.all $O/t$1.events.tsv $O/t$1.fixed.tsv 2>&1 | tail -6
