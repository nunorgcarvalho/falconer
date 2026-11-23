#!/bin/bash
# fastStatGen: fastmesc.py.   usage: ours.sh SET OUTDIR THREADS
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/ldsc.sh"; use_py312; threads $THR
source "$EVAL/tasks/03_mesc/sets.sh" $SET
# step 1: expression scores (REML + LASSO of the suite's TWAS engine; --seed fixes the LASSO penalty draws)
if [ $SET = multi ]; then
  # fastmesc --h2med takes one trait per run: nothing is shared between traits.  The traits are
  # independent, so THREADS of them run at a time, each on one thread (one timed command).
  threads 1
  $TI h2med.fixed.all $OUT/perf.tsv -- bash -c "echo $(echo $TRAITS) | tr ' ' '\n' | xargs -P $THR -I{} $FASTMESC --h2med $SS.{}.sumstats.gz \
      --exp $FIXED --ref-ld $REFLD --w-ld $WLD --frqfile $FRQ$C --n-threads 1 --quiet --out $OUT/fixed.sim.{}"
  exit 0
fi
$TI expscore.chr$C $OUT/perf.tsv -- $FASTMESC --compute-expscore-indiv --expression-matrix $EXPR \
    --covariates $COVAR --exp-bfile $GENO --geno-bfile $GENO --chr $C --seed 1 --keep $MD/hm3_snps.txt \
    --frqfile-chr $FRQ --n-threads $THR --out $OUT/own
# step 2: mediated heritability, from the fixed expression scores (Track A) and from its own (Track B)
for k in $TRAITS; do
  for w in fixed own; do
    case $w in fixed) E=$FIXED;; own) E=$OUT/own.$C;; esac
    $TI h2med.$w.$k $OUT/perf.tsv -- $FASTMESC --h2med $SS.$k.sumstats.gz --exp $E --ref-ld $REFLD \
        --w-ld $WLD --frqfile $FRQ$C --n-threads $THR --quiet --out $OUT/$w.sim.$k
  done
done
