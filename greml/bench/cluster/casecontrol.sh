#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# Case-control ascertainment experiment (bench/case_control.py).  usage: casecontrol.sh [PREV] [M]
ROOT=$FALCONER_WORK; FG=${FASTGREML_DIR-$ROOT/greml}
PREV=${1-0.02}; M=${2-16000}
W=$FALCONER_SCRATCH/greml/cc_$PREV; mkdir -p $W
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export FASTGREML_MKL=$ROOT/envs/greml312/lib/libmkl_rt.so.3 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
hostname; uptime
python3 $FG/bench/case_control.py --npop ${NPOP-200000} --m $M --prev $PREV --h2 0.25,0.5 --reps ${REPS-10} --pql-reps ${PQLREPS-3} \
  --threads 16 --work $W --out $W/res.tsv
