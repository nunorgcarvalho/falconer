#!/bin/bash
# Falconer: falconer twas assoc / post on the packed panels (native format, data/twas/native):
# all chromosomes of a trait in one process, the 8 simulated traits in one run.
# usage: ours.sh SET OUTDIR THREADS
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/twas.sh"; use_py312; threads 1
case $SET in dev) RC="17,22";; test) RC="19,20,21";; esac
G=$TWAS_GWAS; N=$TWAS_NATIVE
if [ $SET = multi ]; then      # the 50 traits in ONE run
  SS=$(for t in $(seq 1 50); do printf "%s," $G/sim50.multi.$t.sumstats.gz; done | sed 's/,$//')
  OO=$(for t in $(seq 1 50); do printf "%s," "$OUT/sim50.$t.{chr}.dat"; done | sed 's/,$//')
  $TI assoc.sim50 $OUT/perf.tsv -- $FALCONER_TWAS assoc --sumstats $SS --weights $N/CMC.multi.npz --ref_ld_chr $LDREF/1000G.EUR. --chr 21,22 --out "$OO" --threads $THR
  exit 0
fi
$TI assoc.PRAD $OUT/perf.tsv -- $FALCONER_TWAS assoc --sumstats $G/PRAD.$SET.sumstats.gz --weights $N/CMC.$SET.npz \
    --ref_ld_chr $LDREF/1000G.EUR. --out "$OUT/PRAD.{chr}.dat" --threads $THR
$TI post.PRAD $OUT/perf.tsv -- $FALCONER_TWAS post --input "$OUT/PRAD.{chr}.dat" --sumstats $G/PRAD.$SET.sumstats.gz --weights $N/CMC.$SET.npz \
    --ref_ld_chr $LDREF/1000G.EUR. --chr $RC --out $OUT/PRAD --save_loci --locus_win 100000
SS=$(for t in 1 2 3 4 5 6 7 8; do printf "%s," $G/sim.$SET.$t.sumstats.gz; done | sed 's/,$//')
OO=$(for t in 1 2 3 4 5 6 7 8; do printf "%s," "$OUT/sim.$t.{chr}.dat"; done | sed 's/,$//')
$TI assoc.sim $OUT/perf.tsv -- $FALCONER_TWAS assoc --sumstats $SS --weights $N/SIM.$SET.npz --ref_ld_chr $LDREF/1000G.EUR. --out "$OO" --threads $THR
