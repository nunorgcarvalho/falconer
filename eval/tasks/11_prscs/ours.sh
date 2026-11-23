#!/bin/bash
# fastStatGen: fastprscs.py, all traits of the set in one process.   usage: ours.sh SET OUTDIR THREADS
# fastprscs reads the published tool's files as they are (no native format to convert to).
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/prscs.sh"; use_prscs_py; threads 1
D=$DATA/prscs/$SET
SST=$(tail -n +2 $D/traits.tsv | awk -v d=$D '{printf "%s%s/%s", (NR>1?",":""), d, $4}')
NG=$(tail -n +2 $D/traits.tsv | awk '{printf "%s%s", (NR>1?",":""), $3}')
OD=$(tail -n +2 $D/traits.tsv | awk -v o=$OUT '{printf "%s%s/%s", (NR>1?",":""), o, $1}')
CHROM=$(tail -n +2 $D/traits.tsv | head -1 | cut -f2)
$TI prscs.all $OUT/perf.tsv -- python $SUITE/prscs/fastprscs.py --ref_dir=$PRSCS_REF --bim_prefix=$D/target \
    --sst_file=$SST --n_gwas=$NG --chrom=$CHROM --seed=1 --out_dir=$OD --n_threads=$THR
