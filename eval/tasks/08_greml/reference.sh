#!/bin/bash
# Published tool: MPH --reml, one run per trait and model, one thread.   usage: reference.sh SET OUTDIR [THREADS]
SET=$1; OUT=$2; THR=${3:-1}
case $SET in survival_*) exec bash "$EVAL/tasks/08_greml/survival_reference.sh" "$@";; esac
source "$EVAL/env/cluster.sh"; source "$EVAL/env/greml.sh"; threads $THR
D=$DATA/greml/$SET
if [ "$SET" != multi ]; then
for MODEL in one two; do
  for TRAIT in $(cat $D/traits.txt); do
    $TI $MODEL.$TRAIT $OUT/perf.tsv -- $MPH --reml --grm_list $D/grms.$MODEL.txt --phenotype_file $D/phen.csv \
        --trait $TRAIT --covariate_file $D/covar.csv --covariate_names all --num_threads $THR \
        --output_file $OUT/$MODEL.$TRAIT
  done
done
else
# multi: one run per trait and model (labels uni.*), then one bivariate run per pair of traits with
# the one-GRM model (labels pair.*: genetic covariance and correlation)
for MODEL in one two; do
  for TRAIT in $(cat $D/traits.txt); do
    $TI uni.$MODEL.$TRAIT $OUT/perf.tsv -- $MPH --reml --grm_list $D/grms.$MODEL.txt --phenotype_file $D/phen.csv \
        --trait $TRAIT --covariate_file $D/covar.csv --covariate_names all --num_threads $THR \
        --output_file $OUT/$MODEL.$TRAIT
  done
done
PT=($(cat $D/traits.pairs.txt))
for ((i = 0; i < ${#PT[@]}; i++)); do for ((j = i + 1; j < ${#PT[@]}; j++)); do
  A=${PT[$i]}; B=${PT[$j]}
  $TI pair.$A.$B $OUT/perf.tsv -- $MPH --reml --grm_list $D/grms.one.txt --phenotype_file $D/phen.csv \
      --trait $A,$B --covariate_file $D/covar.csv --covariate_names all --num_threads $THR \
      --output_file $OUT/pair.$A.$B
done; done
fi
