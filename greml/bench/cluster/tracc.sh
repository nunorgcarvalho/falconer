#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: tracc.sh TAG SET TRAIT PROBES
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16
W=$FALCONER_SCRATCH/greml/$1
python3 $FALCONER_WORK/greml/bench/trace_accuracy.py $W/out/list.$2.txt $W/$1.phen.csv $3 $W/$1.covar.csv --probes $4 --seeds 3 --threads 16
