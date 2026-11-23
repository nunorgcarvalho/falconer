#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: rg.sh TOOL(cbiit|fast) THREADS TAG RGLIST [extra]
TOOL=$1; THR=$2; TAG=$3; RG=$4; shift 4
ROOT=$FALCONER_WORK
export OPENBLAS_NUM_THREADS=$THR OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR
mkdir -p $ROOT/work/rg
REF="--ref-ld-chr $FALCONER_REF/LDSC/eur_w_ld_chr/eur_w_ld_chr/ --w-ld-chr $FALCONER_REF/LDSC/eur_w_ld_chr/eur_w_ld_chr/"
OUT=$ROOT/work/rg/$TOOL.$TAG.t$THR
if [ "$TOOL" = "cbiit" ]; then CMD="$ROOT/envs/cbiit39/bin/python $ROOT/ext/ldsc_cbiit/ldsc.py"; else module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1; CMD="python3 $ROOT/ldsc/fastldsc.py --n-threads $THR"; fi
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py $TOOL.rg.$TAG.t$THR $ROOT/work/timings.tsv -- $CMD --rg $RG $REF --out $OUT "$@"
