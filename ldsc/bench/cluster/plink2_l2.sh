#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: plink2_l2.sh KIND(plain|annot) THREADS   (chromosome = $SLURM_ARRAY_TASK_ID)
# PLINK 2 --ld-score on the benchmark panel; default window = 1 cM radius
KIND=$1; THR=$2; c=$SLURM_ARRAY_TASK_ID; R=$FALCONER_WORK; W=$R/work/plink2
mkdir -p $W
ARGS="--bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$c --ld-score --threads $THR --memory 6000"
if [ $KIND = annot ]; then
  # PLINK 2 wants: variant ID column + one column per annotation (not timed)
  [ -s $W/annot.$c.txt ] || { zcat $FALCONER_REF/LDSC/baselineLD_v2.2/baselineLD.$c.annot.gz | cut -f3,5- | sed "1s/^SNP/ID/" > $W/annot.$c.tmp.$THR && mv $W/annot.$c.tmp.$THR $W/annot.$c.txt; }
  ARGS="$ARGS --ld-score-annot $W/annot.$c.txt"
fi
/usr/bin/python3 $R/ldsc/bench/timeit.py plink2.l2.$KIND.chr$c.t$THR $R/work/timings.tsv -- $R/ext/plink2/plink2 $ARGS --out $W/$KIND.$c.t$THR > /dev/null
