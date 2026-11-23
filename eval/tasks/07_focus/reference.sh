#!/bin/bash
# Published tool: pyfocus 0.803.  (1) `focus finemap` per chromosome on real data, with the FOCUS
# database of the panel; (2) the gene-level problems through pyfocus's own Bayes-factor code.
# usage: reference.sh SET OUTDIR
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/twas.sh"; threads 1
case $SET in dev) RC="17 22";; test) RC="19 20 21";; esac
T=$EVAL/tasks/07_focus
if [ $SET = multi ]; then      # many traits x one database: 20 simulated GWAS, chromosomes 20-22; then 19,800 gene-level problems
  for t in $(seq 1 20); do
    for C in 20 21 22; do
      $TI focus.sim50_$t.chr$C $OUT/perf.tsv -- $FOCUS_BIN finemap $TWAS_GWAS/sim50.multi.$t.sumstats.gz $LDREF/1000G.EUR.$C $TWAS_DATA/focus/CMC.EUR.db \
          --chr $C --locations 37:EUR --prior-prob gencode37 -o $OUT/pyfocus.sim50.$t.$C
    done
    (f=1; for C in 20 21 22; do x=$OUT/pyfocus.sim50.$t.$C.focus.tsv; [ -s $x ] || continue; if [ $f = 1 ]; then head -1 $x; f=0; fi; tail -n +2 $x; done) > $OUT/sim50.$t.focus.tsv
  done
  $TI genelevel $OUT/perf.tsv -- $FOCUS_PY $T/genelevel_pyfocus.py $TWAS_DATA/focus/genelevel.$SET.npz $OUT/genelevel.pips.tsv
  exit 0
fi
for C in $RC; do
  $TI focus.PRAD.chr$C $OUT/perf.tsv -- $FOCUS_BIN finemap $TWAS_GWAS/PRAD.$SET.sumstats.gz $LDREF/1000G.EUR.$C $TWAS_DATA/focus/CMC.EUR.db \
      --chr $C --locations 37:EUR --prior-prob gencode37 -o $OUT/pyfocus.PRAD.$C
done
(f=1; for C in $RC; do x=$OUT/pyfocus.PRAD.$C.focus.tsv; [ -f $x ] || continue; if [ $f = 1 ]; then head -1 $x; f=0; fi; tail -n +2 $x; done) > $OUT/PRAD.focus.tsv
$TI genelevel $OUT/perf.tsv -- $FOCUS_PY $T/genelevel_pyfocus.py $TWAS_DATA/focus/genelevel.$SET.npz $OUT/genelevel.pips.tsv
