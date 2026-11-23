#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: sldp_fast.sh LABEL CONFIG SUBCOMMAND [args...]   (THR = threads, default 1)
LABEL=$1; CFG=$2; shift 2
ROOT=$FALCONER_WORK
module load Python/3.12.12-gfbf-2024a-Bundle
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
SUB=$1; shift
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py fsldp.$LABEL $ROOT/work/timings_sldp.tsv -- python $ROOT/ldsc/fastsldp.py $SUB --config $CFG --n-threads ${THR:-1} "$@"
