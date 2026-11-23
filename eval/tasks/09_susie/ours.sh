#!/bin/bash
# fastStatGen: falconer.susie on the PLINK genotypes (no LD matrix is built when the panel
# has fewer samples than the locus has variants).   usage: ours.sh SET OUTDIR THREADS   (SET: dev, test or multi)
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/finemap.sh"; use_py312; threads $THR
T=$EVAL/tasks/09_susie; D=$DATA/finemap/$SET
for G in $(tail -n +2 $D/loci.tsv | cut -f2 | sort -u); do
  $TI susie.$G $OUT/perf.tsv -- python3 $T/ours_susie.py $D $G $OUT $THR
done
