#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: TAG=<snapshot> bench.sh LABEL THREADS SCRIPT [args...]   (BLAS and OpenMP threads = THREADS)
source $FALCONER_WORK/finemap/jobs/env.sh
LABEL=$1; THR=$2; SCRIPT=$3; shift 3
S=$F/snap/$TAG
export R_LIBS=$S/lib:$F/Rlib R_LIBS_USER=$S/lib
export OPENBLAS_NUM_THREADS=$THR OMP_NUM_THREADS=$THR
/usr/bin/python3 $S/run/bench/timeit.py $LABEL.t$THR $F/work/timings.tsv -- Rscript $S/run/bench/$SCRIPT "$@"
