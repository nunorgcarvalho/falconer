#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: run.sh TOOL(mph|fast) TAG TRAIT GRMSET(all|g|ld|chr) THREADS LABEL [extra args]
TOOL=$1; TAG=$2; TRAIT=$3; SET=$4; THR=$5; LABEL=$6; shift 6
ROOT=$FALCONER_WORK; W=$FALCONER_SCRATCH/greml/$TAG; O=$W/out; mkdir -p $O
case $SET in all) C="all";; g) C=$(seq -f "g%g" 1 10);; ld) C=$(seq -f "ld%g" 1 6);; chr) C=$(seq -f "chr%g" 1 22);; g5) C=$(seq -f "g%g" 1 5);; h) C=$(seq -f "h%g" 1 4);; esac
L=$O/list.$SET.txt; [ -f $L ] || (for c in $C; do echo "$W/grm/$c 1"; done > $L)
export FASTGREML_MKL=${FASTGREML_MKL-$ROOT/envs/greml312/lib/libmkl_rt.so.3}
export OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR OPENBLAS_NUM_THREADS=$THR
TR=$(echo $TRAIT | tr "," "_")
OUT=$O/$TOOL.$SET.$TR.$LABEL
COMMON="--reml --grm_list $L --phenotype_file $W/$TAG.phen.csv --trait $TRAIT --covariate_file $W/$TAG.covar.csv --covariate_names all --num_threads $THR --output_file $OUT"
if [ "$TOOL" = "mph" ]; then CMD="$ROOT/greml_ext/mph/mph_gcc_mkl"; else module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1; CMD="python3 ${FASTGREML_DIR-$ROOT/greml}/fastgreml.py"; fi
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py $TOOL.$TAG.$SET.$TR.$LABEL.t$THR $ROOT/greml_timings.tsv -- $CMD $COMMON "$@" > $OUT.log 2>&1
tail -4 $OUT.log | cut -c1-400
