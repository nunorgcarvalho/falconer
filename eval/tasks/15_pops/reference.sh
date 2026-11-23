#!/bin/bash
# Published tool: pops.py v0.2 with its defaults, one run per trait, one thread.   usage: reference.sh SET OUTDIR
# The default run fits all chromosomes (labels full.<trait>).  The published program has no leave-one-chromosome-out
# mode: a chromosome is left out by passing the other 21 to --project_out_covariates_chromosomes,
# --feature_selection_chromosomes and --training_chromosomes, one more run per trait and chromosome (labels
# loco.<trait>.chr<c>; the chromosomes of the set are in sets.sh).  combine_loco.py (untimed) then takes each gene's
# score from the run that left its chromosome out.
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/pops.sh"; use_py312; threads 1
source "$EVAL/tasks/15_pops/sets.sh"
RUN="$POPS_PY $POPS_SRC/pops.py --gene_annot_path $ANNOT --feature_mat_prefix $FEAT --num_feature_chunks $NCH --control_features_path $CONTROL"
for t in $TRAITS; do
  $TI full.$t $OUT/perf.tsv -- $RUN --magma_prefix $D/magma/$t --out_prefix $OUT/pops.$t > $OUT/log.$t.txt 2>&1
  for c in $LOCO; do
    CH=$(seq 1 22 | grep -vx $c | tr '\n' ' ')
    $TI loco.$t.chr$c $OUT/perf.tsv -- $RUN --magma_prefix $D/magma/$t --project_out_covariates_chromosomes $CH \
        --feature_selection_chromosomes $CH --training_chromosomes $CH --out_prefix $OUT/pops.$t.loco_chr$c > $OUT/log.$t.chr$c.txt 2>&1
  done
done
[ -z "$LOCO" ] || python3 $EVAL/tasks/15_pops/combine_loco.py $ANNOT $OUT "$TRAITS" "$LOCO"
