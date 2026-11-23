#!/bin/bash
# Published tool: FUSION.compute_weights.R, one R process per gene (it calls plink, gcta_nr_robust,
# GEMMA and glmnet).   usage: reference.sh SET OUTDIR
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/twas.sh"; use_R; threads 1
case $SET in dev) BATCHES="d1";; test) BATCHES="t1 t2";; multi) BATCHES="m1";; esac
T=$EVAL/tasks/05_twas_weights
cd $FUSION_DIR                              # the scripts locate utils/ relative to the working directory
for B in $BATCHES; do
  D=$TWAS_DATA/weights/$B
  mkdir -p $OUT/wgt/$B $OUT/tmp/$B
  for G in $(awk 'NR>1{print $1}' $D/genes.tsv); do
    cp $D/genes/$G.pheno $OUT/tmp/$B/$G.pheno.in        # FUSION writes <pheno>.resid next to the phenotype file
    $TI weights.$B.$G $OUT/perf.tsv -- Rscript FUSION.compute_weights.R --bfile $D/genes/$G --pheno $OUT/tmp/$B/$G.pheno.in \
        --covar $D/covar.txt --tmp $OUT/tmp/$B/$G --out $OUT/wgt/$B/$G --models blup,lasso,top1,enet --save_hsq \
        --PATH_plink $FUSION_PLINK --PATH_gcta $FUSION_GCTA --PATH_gemma $FUSION_GEMMA > $OUT/tmp/$B/$G.stdout 2>&1
  done
  ( use_py312; python3 $T/collect.py $OUT/wgt/$B $OUT/$B $D/genes.tsv )      # not timed: R files -> scored tables
done
