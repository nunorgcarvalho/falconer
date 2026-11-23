#!/bin/bash
# Published program: MAGMA v1.10, one thread (it has none), one run per trait as it is designed.
#   usage: reference.sh SET OUTDIR
# Steps: annotation (once), gene analysis (SNP-wise mean, its default for summary statistics) and
# competitive gene-set analysis per trait.  The GWAS are read in MAGMA's own format (data/magma/<set>/pval).
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/magma.sh"; threads 1
magma_set $SET || exit 1
D=$MAGMA_DATA/$SET
mkdir -p $OUT/stdout
$TI annot $OUT/perf.tsv -- $MAGMA --annotate window=$WINDOW --snp-loc $PANEL.bim --gene-loc $MAGMA_GENELOC --out $OUT/annot > $OUT/stdout/annot.txt
for t in $(cat $D/traits.txt); do
  $TI genes.$t $OUT/perf.tsv -- $MAGMA --bfile $PANEL --pval $D/pval/$t.pval ncol=N --gene-annot $OUT/annot.genes.annot --out $OUT/$t > $OUT/stdout/$t.genes.txt
  $TI gsa.$t $OUT/perf.tsv -- $MAGMA --gene-results $OUT/$t.genes.raw --set-annot $D/sets.txt --out $OUT/$t > $OUT/stdout/$t.gsa.txt
done
