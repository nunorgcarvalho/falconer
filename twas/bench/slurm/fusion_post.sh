#!/bin/bash
# usage: fusion_post.sh INPUT SUMSTATS OUTTAG CHR [extra]  (chromosome may come from the array index)
INP=$1; SS=$2; TAG=$3; CHR=${4:-$SLURM_ARRAY_TASK_ID}; shift 4
ROOT=$FT_ROOT
module load R/4.5.1 >/dev/null 2>&1
export R_LIBS_USER=$FT_ENVS/Rlib
cd $ROOT/ext/fusion_twas
INP=${INP//\{chr\}/$CHR}
/usr/bin/python3 $ROOT/jobs/timeit.py fusion.post.$TAG.chr$CHR $ROOT/work/timings.tsv -- Rscript FUSION.post_process.R --input $INP --sumstats $SS --ref_ld_chr $LDREF/1000G.EUR. --chr $CHR --out $ROOT/work/fusion_post/$TAG.$CHR --save_loci --locus_win 100000 "$@" > $ROOT/work/fusion_post/$TAG.$CHR.stdout 2>&1
