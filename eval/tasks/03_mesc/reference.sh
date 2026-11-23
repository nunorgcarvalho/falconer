#!/bin/bash
# Published tool: MESC (run_mesc.py, Python 2.7; PLINK 1.9 and the bundled GCTA).   usage: reference.sh SET OUTDIR
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/ldsc.sh"; threads 1
source "$EVAL/tasks/03_mesc/sets.sh" $SET
mkdir -p $OUT/tmp
# step 1: expression scores from individual-level expression and genotypes
[ $STEP1 = 1 ] && $TI expscore.chr$C $OUT/perf.tsv -- bash -c "mesc_py2 --compute-expscore-indiv --plink-path $PLINK19 \
    --gcta-path $MESC_HOME/gcta_nr_robust --expression-matrix $EXPR --covariates $COVAR --exp-bfile $GENO \
    --geno-bfile $GENO --chr $C --tmp $OUT/tmp --keep $MD/hm3_snps.txt --frqfile-chr $FRQ --out $OUT/own"
# step 2: mediated heritability, from the fixed expression scores (Track A) and from its own (Track B)
for k in $TRAITS; do
  for w in $WHICH; do
    case $w in fixed) E=$FIXED;; own) E=$OUT/own.$C;; esac
    $TI h2med.$w.$k $OUT/perf.tsv -- bash -c "mesc_py2 --h2med $SS.$k.sumstats.gz --exp $E --ref-ld $REFLD \
        --w-ld $WLD --frqfile $FRQ$C --out $OUT/$w.sim.$k"
  done
done
