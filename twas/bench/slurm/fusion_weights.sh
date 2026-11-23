#!/bin/bash
# usage: fusion_weights.sh SIMDIR GENE OUTDIR TAG [extra FUSION.compute_weights.R args]
SIM=$1; GENE=$2; OUT=$3; TAG=$4; shift 4
ROOT=$FT_ROOT
module load R/4.5.1 >/dev/null 2>&1
module load PLINK/1.90-beta-7.11-x86_64 >/dev/null 2>&1
export R_LIBS_USER=$FT_ENVS/Rlib
mkdir -p $OUT/tmp
cd $ROOT/ext/fusion_twas
/usr/bin/python3 $ROOT/jobs/timeit.py fusion.weights.$TAG.$GENE $ROOT/work/timings.tsv -- Rscript FUSION.compute_weights.R --bfile $SIM/genes/$GENE --pheno $SIM/genes/$GENE.pheno --tmp $OUT/tmp/$GENE --out $OUT/$GENE --PATH_plink $FT_ROOT/bin/plink --PATH_gcta $FUSION_DIR/gcta_nr_robust --models lasso,top1,enet "$@"
