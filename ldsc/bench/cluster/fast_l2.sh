#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: fast_l2.sh CHR MODE(annot|plain) THREADS [extra args]
CHR=$1; MODE=$2; THR=$3; shift 3
ROOT=$FALCONER_WORK
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=$THR OMP_NUM_THREADS=$THR
OUT=$ROOT/work/fast/fast.$MODE.$CHR.t$THR
if [ "$MODE" = "annot" ]; then EXTRA="--annot $FALCONER_REF/LDSC/baselineLD_v2.2/baselineLD.$CHR.annot.gz"; else EXTRA=""; fi
hostname; lscpu | grep "Model name"
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py fast.l2.$MODE.chr$CHR.t$THR $ROOT/work/timings.tsv -- python3 $ROOT/ldsc_run/fastldsc.py --l2 --bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$CHR --ld-wind-cm 1 $EXTRA --print-snps $FALCONER_REF/LDSC/WGT/baseline.snp --out $OUT --n-threads $THR "$@"
