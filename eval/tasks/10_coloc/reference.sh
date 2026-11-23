#!/bin/bash
# Published tool: coloc 6.0.3 (coloc.abf; runsusie + coloc.susie).   usage: reference.sh SET OUTDIR   (SET: dev, test or multi)
# Two timed steps per group of loci: ld.<group> builds the dense LD matrices from the PLINK
# genotypes (runsusie needs the matrix), coloc.<group> reads them and does the rest.
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/finemap.sh"; use_R_finemap; threads 1
T=$EVAL/tasks/10_coloc; D=$DATA/finemap/$SET
mkdir -p "$OUT/tmp"; export TMPDIR=$OUT/tmp
# all groups of the set, except the 400-trait locus of the multi set (task 09 only: 79,800 pairs)
for G in $(tail -n +2 $D/loci.tsv | cut -f2 | sort -u | grep -v "^t400$"); do
  $TI ld.$G $OUT/perf.tsv -- Rscript $T/ref_ld.R $D $G $OUT/tmp
  $TI coloc.$G $OUT/perf.tsv -- Rscript $T/ref_coloc.R $D $G $OUT/tmp $OUT
done
