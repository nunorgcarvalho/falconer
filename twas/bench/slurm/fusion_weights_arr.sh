#!/bin/bash
# array over genes (line number in SIM/genes.tsv, 1-based after header): fusion_weights_arr.sh SIMDIR OUTDIR TAG [extra]
SIM=$1; OUT=$2; TAG=$3; shift 3
GENE=$(awk -v n=$SLURM_ARRAY_TASK_ID "NR==n+1{print \$1}" $SIM/genes.tsv)
exec $FT_ROOT/jobs/fusion_weights.sh $SIM $GENE $OUT $TAG "$@"
