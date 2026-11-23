#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: h2.sh TOOL(cbiit|fast) MODE(base|uni) THREADS SUMSTATS TAG [extra]
TOOL=$1; MODE=$2; THR=$3; SS=$4; TAG=$5; shift 5
ROOT=$FALCONER_WORK
export OPENBLAS_NUM_THREADS=$THR OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR
mkdir -p $ROOT/work/h2
if [ "$MODE" = "base" ]; then REF="--ref-ld-chr $FALCONER_REF/LDSC/baselineLD_v2.2/baselineLD. --w-ld-chr $FALCONER_REF/LDSC/WGT/weights.hm3_noMHC. --overlap-annot --frqfile-chr $FALCONER_REF/LDSC/REF/1000G.EUR.QC. --print-coefficients --print-cov --print-delete-vals";
else REF="--ref-ld-chr $FALCONER_REF/LDSC/eur_w_ld_chr/eur_w_ld_chr/ --w-ld-chr $FALCONER_REF/LDSC/eur_w_ld_chr/eur_w_ld_chr/ --print-cov --print-delete-vals"; fi
OUT=$ROOT/work/h2/$TOOL.$MODE.$TAG.t$THR
if [ "$TOOL" = "cbiit" ]; then CMD="$ROOT/envs/cbiit39/bin/python $ROOT/ext/ldsc_cbiit/ldsc.py"; else module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1; CMD="python3 $ROOT/ldsc_run/fastldsc.py --n-threads $THR"; fi
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py $TOOL.h2.$MODE.$TAG.t$THR $ROOT/work/timings.tsv -- $CMD --h2 $SS $REF --out $OUT "$@"
