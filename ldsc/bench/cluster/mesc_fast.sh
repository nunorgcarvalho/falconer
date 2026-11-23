#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: mesc_fast.sh LABEL THREADS OUTNAME [fastmesc args...]
LABEL=$1; THR=$2; OUTN=$3; shift 3
ROOT=$FALCONER_WORK
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=$THR OMP_NUM_THREADS=$THR
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py fastmesc.$LABEL.t$THR $ROOT/work/timings_mesc.tsv -- python3 ${FASTROOT:-$ROOT/ldsc}/fastmesc.py "$@" --mesc-data $ROOT/ext/mesc/data --n-threads $THR --timing --out $ROOT/work/mesc/fast/$OUTN
