#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# array: trait index = SLURM_ARRAY_TASK_ID; usage: h2_arr.sh TOOL MODE(base|uni) THREADS
TOOL=$1; MODE=$2; THR=$3; K=$SLURM_ARRAY_TASK_ID
ROOT=$FALCONER_WORK
if [ "$MODE" = "base" ]; then REF="--ref-ld-chr $FALCONER_REF/LDSC/baselineLD_v2.2/baselineLD. --w-ld-chr $FALCONER_REF/LDSC/WGT/weights.hm3_noMHC. --overlap-annot --frqfile-chr $FALCONER_REF/LDSC/REF/1000G.EUR.QC. --print-coefficients --print-cov --print-delete-vals";
else REF="--ref-ld-chr $FALCONER_REF/LDSC/eur_w_ld_chr/eur_w_ld_chr/ --w-ld-chr $FALCONER_REF/LDSC/eur_w_ld_chr/eur_w_ld_chr/ --print-cov --print-delete-vals"; fi
exec $ROOT/jobs/reg.sh $TOOL h2.$MODE.single $THR h2.$MODE.sim50.$K --h2 $ROOT/work/simf/sim50.$K.sumstats.gz $REF
