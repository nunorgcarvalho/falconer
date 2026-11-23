#!/bin/bash
# Published tool: SLDP (yakirr/sldp, Python 3 port).   usage: reference.sh SET OUTDIR
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/ldsc.sh"; threads 1
source "$EVAL/tasks/04_sldp/sets.sh" $SET $OUT
CFG="--config $W/config.json"
[ $PREP = 1 ] && $TI refpanel $OUT/perf.tsv -- bash -c "sldp_py3 preprocessrefpanel $CFG --chroms $CHRS"
[ $PREP = 1 ] && $TI annot $OUT/perf.tsv -- bash -c "sldp_py3 preprocessannot $CFG --sannot-chr $AN --chroms $ACHRS"
for k in $TRAITS; do
  # chromosome 1 is listed only because SLDP writes the trait's info file with it (no LD block there).
  # The heritability is SLDP's own estimate (= the value in h2g.tsv).
  $TI pheno.$k $OUT/perf.tsv -- bash -c "sldp_py3 preprocesspheno $CFG --sumstats-stem $W/pheno/sim.$k --chroms 1 $CHRS"
  $TI sldp.$k $OUT/perf.tsv -- bash -c "sldp_py3 sldp $CFG --pss-chr $W/pheno/sim.$k.KG3.95/ --sannot-chr $AN \
      --chroms $CHRS --seed 0 --outfile-stem $OUT/sim.$k"
done
