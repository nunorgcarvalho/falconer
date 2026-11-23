#!/bin/bash
# array over chromosomes: fusion_arr.sh PANEL SUMSTATS TAG
exec $FT_ROOT/jobs/fusion_assoc.sh $1 $2 $3 $SLURM_ARRAY_TASK_ID
