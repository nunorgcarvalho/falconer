#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: reg.sh TOOL(cbiit|bulik|fast) LABEL THREADS OUTNAME [ldsc args...]
TOOL=$1; LABEL=$2; THR=$3; OUTN=$4; shift 4
ROOT=$FALCONER_WORK
export OPENBLAS_NUM_THREADS=$THR OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR
case $TOOL in
  cbiit) CMD="$ROOT/envs/cbiit39/bin/python $ROOT/ext/ldsc_cbiit/ldsc.py";;
  bulik) CMD="$ROOT/envs/py27/bin/python -s $ROOT/ext/ldsc/ldsc.py";;
  fast)  module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1; CMD="python3 $ROOT/ldsc_run/fastldsc.py --n-threads $THR --timing";;
esac
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py $TOOL.$LABEL.t$THR $ROOT/work/timings_reg.tsv -- $CMD "$@" --out $ROOT/work/reg/$TOOL.$OUTN
