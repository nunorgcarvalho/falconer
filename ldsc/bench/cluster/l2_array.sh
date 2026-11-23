#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage (array job): l2_array.sh TOOL(cbiit|fast) MODE(annot|plain) THREADS ; chromosome = SLURM_ARRAY_TASK_ID
TOOL=$1; MODE=$2; THR=$3; CHR=$SLURM_ARRAY_TASK_ID
ROOT=$FALCONER_WORK
if [ "$TOOL" = "cbiit" ]; then exec $ROOT/jobs/cbiit_l2.sh $CHR $MODE $THR; else exec $ROOT/jobs/fast_l2.sh $CHR $MODE $THR --timing; fi
