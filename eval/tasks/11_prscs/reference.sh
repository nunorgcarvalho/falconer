#!/bin/bash
# Published tool: PRScs.py, one run per trait, one BLAS thread.   usage: reference.sh SET OUTDIR [SEED]
SET=$1; OUT=$2; SEED=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/prscs.sh"; use_prscs_py; threads 1
D=$DATA/prscs/$SET
tail -n +2 $D/traits.tsv | while read TRAIT CHROM N SST; do
  $TI prscs.$TRAIT $OUT/perf.tsv -- python $PRSCS_PY --ref_dir=$PRSCS_REF --bim_prefix=$D/target \
      --sst_file=$D/$SST --n_gwas=$N --chrom=$CHROM --seed=$SEED --out_dir=$OUT/$TRAIT
done
