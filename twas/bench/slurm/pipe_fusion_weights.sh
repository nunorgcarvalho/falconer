#!/bin/bash
# FUSION.compute_weights.R for every simulated gene of one chromosome (array index) of a population.
# usage: pipe_fusion_weights.sh POP(eur|afr)     lasso made deterministic by the plink wrapper
POP=$1; C=$SLURM_ARRAY_TASK_ID
ROOT=$FT_ROOT; SIM=$ROOT/work/pipe/expr_$POP; OUT=$ROOT/work/pipe/wfusion_$POP
module load R/4.5.1 >/dev/null 2>&1
export R_LIBS_USER=$FT_ENVS/Rlib LASSO_LAMBDA=0.12
mkdir -p $OUT/tmp
cd $ROOT/ext/fusion_twas
for GENE in $(awk -v c=$C "NR>1 && \$2==c{print \$1}" $SIM/genes.tsv); do
  cp $SIM/genes/$GENE.pheno $OUT/tmp/$GENE.pheno.in
  /usr/bin/python3 $ROOT/jobs/timeit.py fusion.weights.pipe_$POP.$GENE $ROOT/work/timings.tsv -- Rscript FUSION.compute_weights.R --bfile $SIM/genes/$GENE --pheno $OUT/tmp/$GENE.pheno.in --covar $SIM/covar.txt --tmp $OUT/tmp/$GENE --out $OUT/$GENE --PATH_plink $ROOT/jobs/plink_fixed_lambda.sh --PATH_gcta $FUSION_DIR/gcta_nr_robust --models lasso,top1,enet --save_hsq > $OUT/tmp/$GENE.stdout 2>&1
done
