#!/bin/bash
# gcta_logs.sh SIMDIR OUTDIR : plink GRM + gcta_nr_robust REML for every gene, with and without covariates; keeps logs
SIM=$1; OUT=$2; mkdir -p $OUT
P=$FT_ROOT/bin/plink; G=$FUSION_DIR/gcta_nr_robust
for g in $(awk "NR>1{print \$1}" $SIM/genes.tsv); do
  $P --allow-no-sex --bfile $SIM/genes/$g --pheno $SIM/genes/$g.pheno --keep $SIM/genes/$g.pheno --make-bed --out $OUT/$g > /dev/null 2>&1
  $P --allow-no-sex --bfile $OUT/$g --make-grm-bin --out $OUT/$g > /dev/null 2>&1
  $G --grm $OUT/$g --pheno $SIM/genes/$g.pheno --out $OUT/$g.nocov --reml --reml-no-constrain --reml-lrt 1 > $OUT/$g.nocov.gcta.log 2>&1
  $G --grm $OUT/$g --pheno $SIM/genes/$g.pheno --qcovar $SIM/covar.txt --out $OUT/$g.cov --reml --reml-no-constrain --reml-lrt 1 > $OUT/$g.cov.gcta.log 2>&1
done
