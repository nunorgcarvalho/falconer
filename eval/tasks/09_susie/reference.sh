#!/bin/bash
# Published tool: susieR 2.0.0, susie_rss(z, R, n, L = 10).   usage: reference.sh SET OUTDIR   (SET: dev, test or multi)
# Two timed steps per group of loci: ld.<group> builds the dense LD matrices from the PLINK
# genotypes (susie_rss needs R; storing it would take 8 p^2 bytes per locus), susie.<group>
# reads them and fits.  score.py reports the steps separately.
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/finemap.sh"; use_R_finemap; threads 1
T=$EVAL/tasks/09_susie; D=$DATA/finemap/$SET
mkdir -p "$OUT/tmp"; export TMPDIR=$OUT/tmp
for G in $(tail -n +2 $D/loci.tsv | cut -f2 | sort -u); do
  $TI ld.$G $OUT/perf.tsv -- Rscript $T/ref_ld.R $D $G $OUT/tmp
  $TI susie.$G $OUT/perf.tsv -- Rscript $T/ref_susie.R $D $G $OUT/tmp $OUT
done
