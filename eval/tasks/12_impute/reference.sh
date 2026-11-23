#!/bin/bash
# Published tool: RAISS 4.0.1 with its defaults, one run per trait and chromosome, one thread.
#   usage: reference.sh SET OUTDIR
# RAISS needs the LD of the panel precomputed per LD region (its own routine: PLINK 1.9 --r within 50
# SNPs and 3 Mb, pairs with r2 <= 0.4 dropped).  That step does not depend on the trait; it is timed
# under the labels ld.chr<c> so that totals with and without it can be read from the steps.
# Inputs are handed to RAISS already aligned to the panel (raiss_io.py prep, untimed), and its output
# is converted to the task's format afterwards (raiss_io.py collect, untimed).
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/impute.sh"; use_py312; threads 1
case $SET in dev|multi) CHRS="22";; test) CHRS="21 10";; esac
D=$DATA/impute/$SET; W=$OUT/raiss; T=$EVAL/tasks/12_impute
export PATH=$(dirname $PLINK19):$PATH
mkdir -p $W
python3 $T/raiss_io.py prep --suite $FALCONER_SUITE --bfile $DATA/ldsc/1000G.EUR.QC.@ --chr $CHRS --data $D --work $W \
    --regions $RAISS_REGIONS || exit 1
for C in $CHRS; do
  $TI ld.chr$C $OUT/perf.tsv -- $RAISS_PY $T/raiss_io.py ld --work $W --chr $C > $W/ld.chr$C.log 2>&1
done
for TRAIT in $(cat $D/traits.txt); do
  for C in $CHRS; do
    $TI impute.$TRAIT.chr$C $OUT/perf.tsv -- $RAISS --chrom chr$C --gwas $TRAIT --ref-folder $W/ref --ld-folder $W/ld \
        --zscore-folder $W/z --output-folder $W/imputed > $W/raiss.$TRAIT.chr$C.log 2>&1
  done
done
python3 $T/raiss_io.py collect --work $W --data $D --out $OUT --ridge 0.1
# the LD files are large and can be regenerated: keep only their size on record
du -sh $W/ld | cut -f1 > $OUT/raiss_ld_size.txt
