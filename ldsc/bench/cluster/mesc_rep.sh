#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# run-to-run variability: the original MESC a second time on chr21, and fastmesc with another seed
c=21; R=$FALCONER_WORK
$R/jobs/mesc_fast.sh indiv.chr$c.seed2 8 indiv_s2 --compute-expscore-indiv --expression-matrix $R/work/mesc/full.expression.txt.gz --covariates $R/work/mesc/full.covar --exp-bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$c --geno-bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$c --chr $c --seed 2
$R/jobs/mesc_base.sh indivrep.chr$c indivrep --compute-expscore-indiv --plink-path ${PLINK19:-plink} --gcta-path $R/ext/mesc/gcta_nr_robust --expression-matrix $R/work/mesc/full.expression.txt.gz --covariates $R/work/mesc/full.covar --exp-bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$c --geno-bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$c --chr $c --tmp $R/work/mesc/tmp_indivrep$c
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
C=$R/ldsc/bench/compare_mesc.py
echo "== original run 1 vs original run 2"; python3 $C $R/work/mesc/orig/indiv $R/work/mesc/orig/indivrep $c
echo "== fast seed 1 vs fast seed 2";       python3 $C $R/work/mesc/fast/indiv $R/work/mesc/fast/indiv_s2 $c
echo "== original run 1 vs fast seed 1";    python3 $C $R/work/mesc/orig/indiv $R/work/mesc/fast/indiv $c
