#!/bin/bash
# fast_weights_loop.sh SIMDIR OUTDIR TAG [extra args]: one fasttwas process per gene (FUSION-compatible mode)
SIM=$1; OUT=$2; TAG=$3; shift 3
ROOT=$FT_ROOT
mkdir -p $OUT
for g in $(awk "NR>1{print \$1}" $SIM/genes.tsv); do
  /usr/bin/python3 $ROOT/jobs/timeit.py fast.weights.$TAG.$g $ROOT/work/timings.tsv -- python3 $ROOT/src/fasttwas.py weights --fusion_compat --bfile $SIM/genes/$g --pheno $SIM/genes/$g.pheno --out $OUT/$g --verbose 0 "$@"
done
