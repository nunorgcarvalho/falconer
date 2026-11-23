#!/bin/bash
# fastStatGen on the survival sets: fastgreml.py --cox_event, REML on the marginal working
# response, all traits of a group in one process.   usage: survival_ours.sh SET OUTDIR THREADS
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/greml.sh"; use_py312; threads $THR
D=$DATA/greml/$SET
for G in $(cat $D/groups.txt); do
  TR=$(paste -sd, $D/$G/traits.txt); EV=$(sed 's/^t/e/' $D/$G/traits.txt | paste -sd, -)
  $TI $G.all $OUT/perf.tsv -- python3 $SUITE/greml/fastgreml.py --reml --grm_list $D/$G/grms.txt \
      --phenotype_file $D/$G/phen.csv --trait $TR --cox_event $EV --covariate_file $D/$G/covar.csv \
      --covariate_names all --estimator reml --num_threads $THR --output_file $OUT/$G
done
python3 "$EVAL/tasks/08_greml/collect_survival.py" fastgreml $D $OUT
