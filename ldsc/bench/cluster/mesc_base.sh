#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: mesc_base.sh LABEL OUTNAME [run_mesc.py args...]   (original MESC, python 2.7)
LABEL=$1; OUTN=$2; shift 2
ROOT=$FALCONER_WORK
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=$ROOT/envs/py27_mesc
mkdir -p $ROOT/work/mesc/orig $ROOT/work/mesc/tmp_$OUTN
cd $ROOT/ext/mesc
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py mesc.$LABEL $ROOT/work/timings_mesc.tsv -- $ROOT/envs/py27/bin/python -s run_mesc.py "$@" --out $ROOT/work/mesc/orig/$OUTN
