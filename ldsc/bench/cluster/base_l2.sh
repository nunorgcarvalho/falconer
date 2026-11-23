#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: base_l2.sh CHR MODE(annot|plain) THREADS
CHR=$1; MODE=$2; THR=$3
ROOT=$FALCONER_WORK
export OPENBLAS_NUM_THREADS=$THR OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR
OUT=$ROOT/work/base/ldsc.$MODE.$CHR.t$THR
if [ "$MODE" = "annot" ]; then EXTRA="--annot $FALCONER_REF/LDSC/baselineLD_v2.2/baselineLD.$CHR.annot.gz"; else EXTRA=""; fi
hostname; lscpu | grep "Model name"
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py ldsc.l2.$MODE.chr$CHR.t$THR $ROOT/work/timings.tsv -- $ROOT/envs/py27/bin/python -s $ROOT/ext/ldsc/ldsc.py --l2 --bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$CHR --ld-wind-cm 1 $EXTRA --print-snps $FALCONER_REF/LDSC/WGT/baseline.snp --out $OUT
