#!/bin/bash
# FUSION baseline with a deterministic lasso (plink wrapper passes a fixed minimum lambda)
SIM=$1; OUT=$2; TAG=$3; shift 3
ROOT=$FT_ROOT
GENE=$(awk -v n=$SLURM_ARRAY_TASK_ID "NR==n+1{print \$1}" $SIM/genes.tsv)
module load R/4.5.1 >/dev/null 2>&1
export R_LIBS_USER=$FT_ENVS/Rlib LASSO_LAMBDA=0.12
mkdir -p $OUT/tmp
cd $ROOT/ext/fusion_twas
# a private copy of the phenotype: FUSION writes <pheno>.resid next to it when --covar is used
cp $SIM/genes/$GENE.pheno $OUT/tmp/$GENE.pheno.in
/usr/bin/python3 $ROOT/jobs/timeit.py fusion.weights.$TAG.$GENE $ROOT/work/timings.tsv -- Rscript FUSION.compute_weights.R --bfile $SIM/genes/$GENE --pheno $OUT/tmp/$GENE.pheno.in --tmp $OUT/tmp/$GENE --out $OUT/$GENE --PATH_plink $ROOT/jobs/plink_fixed_lambda.sh --PATH_gcta $FUSION_DIR/gcta_nr_robust --models lasso,top1,enet "$@"
