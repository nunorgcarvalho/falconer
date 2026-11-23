#!/bin/bash
# Falconer: falconer twas focus on the packed panel (native format; the FOCUS model-selection
# rule is applied on the fly), all chromosomes in one process; gene-level problems through
# fasttwas.focus.compute_pips.  `focus` has no thread option: THREADS only sets the BLAS threads.
# usage: ours.sh SET OUTDIR THREADS      (FOCUS_MODE=susie: --finemap susie instead of the enumeration)
SET=$1; OUT=$2; THR=${3:-1}
source "$EVAL/env/cluster.sh"; source "$EVAL/env/twas.sh"; use_py312; threads $THR
T=$EVAL/tasks/07_focus; M=${FOCUS_MODE:-focus}
if [ $SET = multi ]; then      # `falconer twas focus` takes one trait per run (":" separates ancestries, not traits)
  for t in $(seq 1 20); do
    $TI focus.sim50_$t $OUT/perf.tsv -- $FALCONER_TWAS focus $TWAS_GWAS/sim50.multi.$t.sumstats.gz $LDREF/1000G.EUR. $TWAS_NATIVE/CMC.multi.npz \
        --locations 37:EUR --prior-prob gencode37 --finemap $M -o $OUT/sim50.$t
  done
  $TI genelevel $OUT/perf.tsv -- python3 $T/genelevel_ours.py $FALCONER_SUITE $TWAS_DATA/focus/genelevel.$SET.npz $OUT/genelevel.pips.tsv $M
  exit 0
fi
$TI focus.PRAD $OUT/perf.tsv -- $FALCONER_TWAS focus $TWAS_GWAS/PRAD.$SET.sumstats.gz $LDREF/1000G.EUR. $TWAS_NATIVE/CMC.$SET.npz \
    --locations 37:EUR --prior-prob gencode37 --finemap $M -o $OUT/PRAD
$TI genelevel $OUT/perf.tsv -- python3 $T/genelevel_ours.py $FALCONER_SUITE $TWAS_DATA/focus/genelevel.$SET.npz $OUT/genelevel.pips.tsv $M
