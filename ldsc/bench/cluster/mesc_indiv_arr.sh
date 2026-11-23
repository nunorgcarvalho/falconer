#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
c=$SLURM_ARRAY_TASK_ID; R=$FALCONER_WORK
exec $R/jobs/mesc_base.sh indiv.chr$c indiv_tmp$c --compute-expscore-indiv --plink-path ${PLINK19:-plink} --gcta-path $R/ext/mesc/gcta_nr_robust --expression-matrix $R/work/mesc/full.expression.txt.gz --covariates $R/work/mesc/full.covar --exp-bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$c --geno-bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$c --chr $c --tmp $R/work/mesc/tmp_indiv$c
