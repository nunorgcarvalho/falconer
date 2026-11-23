#!/bin/bash
# usage: fusion_assoc.sh PANEL(pos file basename, e.g. CMC.BRAIN.RNASEQ) SUMSTATS TAG CHR [extra]
PANEL=$1; SS=$2; TAG=$3; CHR=$4; shift 4
ROOT=$FT_ROOT
module load R/4.5.1 >/dev/null 2>&1
export R_LIBS_USER=$FT_ENVS/Rlib
mkdir -p $ROOT/work/fusion
cd $ROOT/ext/fusion_twas
/usr/bin/python3 $ROOT/jobs/timeit.py fusion.assoc.$PANEL.$TAG.chr$CHR $ROOT/work/timings.tsv -- Rscript FUSION.assoc_test.R --sumstats $SS --weights $WEIGHTS/$PANEL.pos --weights_dir $WEIGHTS/ --ref_ld_chr $LDREF/1000G.EUR. --chr $CHR --out $ROOT/work/fusion/$PANEL.$TAG.$CHR.dat "$@"
