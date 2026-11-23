#!/bin/bash
# FUSION.compute_weights.R with all five models (blup, lasso, top1, enet, bslmm), made deterministic by the
# plink wrapper (fixed lasso lambda) and the GEMMA wrapper (-seed).  Array over heritable genes of work/wsim/eur.
ROOT=$FT_ROOT; SIM=$ROOT/work/wsim/eur; OUT=$ROOT/work/wfusion/eur5
GENE=$(awk "NR>1 && \$6>0.05{print \$1}" $SIM/genes.tsv | sed -n ${SLURM_ARRAY_TASK_ID}p)
[ -z "$GENE" ] && exit 0
module load R/4.5.1 >/dev/null 2>&1
export R_LIBS_USER=$FT_ENVS/Rlib LASSO_LAMBDA=0.12 GEMMA_SEED=7
mkdir -p $OUT/tmp
cd $ROOT/ext/fusion_twas
cp $SIM/genes/$GENE.pheno $OUT/tmp/$GENE.pheno.in
/usr/bin/python3 $ROOT/jobs/timeit.py fusion.weights5.eur.$GENE $ROOT/work/timings.tsv -- Rscript FUSION.compute_weights.R --bfile $SIM/genes/$GENE --pheno $OUT/tmp/$GENE.pheno.in --tmp $OUT/tmp/$GENE --out $OUT/$GENE --PATH_plink $ROOT/jobs/plink_fixed_lambda.sh --PATH_gcta $FUSION_DIR/gcta_nr_robust --PATH_gemma $ROOT/jobs/gemma.sh --models blup,lasso,top1,enet,bslmm > $OUT/tmp/$GENE.stdout 2>&1
tail -3 $OUT/tmp/$GENE.stdout
