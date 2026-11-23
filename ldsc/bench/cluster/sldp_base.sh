#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: sldp_base.sh LABEL MODULE(sldp|preprocessannot|preprocesspheno|preprocessrefpanel) [args...]
LABEL=$1; MOD=$2; shift 2
ROOT=$FALCONER_WORK
export OPENBLAS_NUM_THREADS=${THR:-1} OMP_NUM_THREADS=${THR:-1}
export PYTHONPATH=$ROOT/ext/sldp_py3:$ROOT/envs/sldp_stub
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py sldp.$LABEL $ROOT/work/timings_sldp.tsv -- $ROOT/envs/sldp39/bin/python -m sldp.$MOD --config $ROOT/work/sldp/orig/config.json "$@"
