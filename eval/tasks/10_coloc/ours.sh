#!/bin/bash
# fastStatGen: falconer.coloc + falconer.susie on the PLINK genotypes.   usage: ours.sh SET OUTDIR THREADS   (SET: dev, test or multi)
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/finemap.sh"; use_py312; threads $THR
T=$EVAL/tasks/10_coloc; D=$DATA/finemap/$SET
# all groups of the set, except the 400-trait locus of the multi set (task 09 only: 79,800 pairs)
for G in $(tail -n +2 $D/loci.tsv | cut -f2 | sort -u | grep -v "^t400$"); do
  $TI coloc.$G $OUT/perf.tsv -- python3 $T/ours_coloc.py $D $G $OUT $THR
done
