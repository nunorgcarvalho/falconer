#!/bin/bash
# fastStatGen: fastgreml.py --reml.   usage: ours.sh SET OUTDIR THREADS
# fastgreml reads MPH's GRM files as they are (no native format to convert to).
# dev / test: all traits of a model in one process (--each_trait: GRMs read once, probe products and
#   tr(G_i G_j) computed once), solver chol (Cholesky + stochastic traces with control variates, 100
#   probes: the counterpart of what MPH does; the program's default at these sizes, the exact solver
#   "direct", was slower than MPH on one thread).  History: with the suite as first recorded, one
#   analysis of the test set (one.q9) stopped at the boundary sigma_e^2 = 0 under --each_trait, and
#   this script ran one process per trait instead; fixed in the suite (start values / step control,
#   repository commit 80f2449), and the as-designed configuration is restored here.
# multi: many traits on the same individuals.  Univariate: --each_trait, with --solver eigen for the
#   one-GRM model (one eigendecomposition serves every trait) and chol for the two-GRM model.
#   Bivariate (genetic correlations): --pairwise --solver eigen, all pairs in one process.
SET=$1; OUT=$2; THR=${3:-1}
case $SET in survival_*) exec bash "$EVAL/tasks/08_greml/survival_ours.sh" "$@";; esac
source "$EVAL/env/cluster.sh"; source "$EVAL/env/greml.sh"; use_py312; threads $THR
D=$DATA/greml/$SET
TRAITS=$(paste -sd, $D/traits.txt)
FG="python3 $SUITE/greml/fastgreml.py --reml --phenotype_file $D/phen.csv --covariate_file $D/covar.csv --covariate_names all --num_threads $THR"
if [ "$SET" != multi ]; then
  for MODEL in one two; do
    $TI $MODEL.all $OUT/perf.tsv -- $FG --grm_list $D/grms.$MODEL.txt --trait $TRAITS --each_trait \
        ${FASTGREML_ARGS---solver chol} --output_file $OUT/$MODEL
  done
else
  $TI uni.one.all $OUT/perf.tsv -- $FG --grm_list $D/grms.one.txt --trait $TRAITS --each_trait --common_individuals \
      --solver eigen --output_file $OUT/one
  $TI uni.two.all $OUT/perf.tsv -- $FG --grm_list $D/grms.two.txt --trait $TRAITS --each_trait --common_individuals \
      --solver chol --output_file $OUT/two
  PT=$(paste -sd, $D/traits.pairs.txt)
  $TI pair.one.all $OUT/perf.tsv -- $FG --grm_list $D/grms.one.txt --trait $PT --pairwise --common_individuals \
      --solver eigen --output_file $OUT/pair
fi
