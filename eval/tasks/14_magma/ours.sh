#!/bin/bash
# Falconer: falconer magma, all traits of the set in one call.   usage: ours.sh SET OUTDIR THREADS
# Annotation, then gene analysis and gene-set analysis of every trait in one process (the gene-set
# step uses the gene results in memory; the .genes.raw files are written as well).
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/magma.sh"; use_py312; threads 1
magma_set $SET || exit 1
D=$MAGMA_DATA/$SET; T=$EVAL/tasks/14_magma
python3 -c "import sys; sys.path.insert(0, '$SUITE'); from falconer import magma, geno; magma._lib(); geno._lib()"   # kernels are built outside the timed commands
NAMES=$(cat $D/traits.txt | tr '\n' ' '); FILES=$(for t in $NAMES; do printf "%s/%s.sumstats.gz " $D $t; done)
$TI annot $OUT/perf.tsv -- $FALCONER_MAGMA --annotate --snp-loc $PANEL.bim --gene-loc $MAGMA_GENELOC --window $WINDOW --out $OUT/annot
$TI genes_gsa.all $OUT/perf.tsv -- $FALCONER_MAGMA --bfile $PANEL --sumstats $FILES --names $NAMES --gene-annot $OUT/annot.genes.annot \
    --set-annot $D/sets.txt --threads $THR --out $OUT/
# For information, not part of the run's totals:
# (a) perf_extra.tsv: the gene-set step alone on the published program's own .genes.raw files, when a
#     recording of it exists; isolates the gene-set model from the differences between the two gene
#     analyses (score.py: gsa_fixed)
REF=$T/expected/$SET/reference
if [ -f $REF/$(echo $NAMES | cut -d' ' -f1).genes.raw ]; then
  mkdir -p $OUT/fixed
  $TI gsa.fixed $OUT/perf_extra.tsv -- $FALCONER_MAGMA --gene-results $(for t in $NAMES; do printf "%s/%s.genes.raw " $REF $t; done) --names $NAMES \
      --set-annot $D/sets.txt --out $OUT/fixed/ > /dev/null
fi
# (b) perf_single.tsv, on the multi set with one thread: the same traits one call each
if [ $SET = multi ] && [ $THR = 1 ]; then
  mkdir -p $OUT/single
  for t in $NAMES; do
    $TI single.$t $OUT/perf_single.tsv -- $FALCONER_MAGMA --bfile $PANEL --sumstats $D/$t.sumstats.gz --names $t --gene-annot $OUT/annot.genes.annot \
        --set-annot $D/sets.txt --threads 1 --out $OUT/single/ > /dev/null
  done
  # (c) perf_extra.tsv: one call for the traits of the set that report the same SNPs (traits_same_snps.txt)
  SN=$(cat $D/traits_same_snps.txt | tr '\n' ' ')
  $TI same_snps.all $OUT/perf_extra.tsv -- $FALCONER_MAGMA --bfile $PANEL --sumstats $(for t in $SN; do printf "%s/%s.sumstats.gz " $D $t; done) --names $SN \
      --gene-annot $OUT/annot.genes.annot --set-annot $D/sets.txt --threads 1 --out $OUT/same_snps/ > /dev/null
fi
