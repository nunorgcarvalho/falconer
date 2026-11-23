#!/bin/bash
# Published tool: FUSION.assoc_test.R and FUSION.post_process.R, one R process per chromosome
# and trait, on the original panels (.pos + one .wgt.RDat per gene).   usage: reference.sh SET OUTDIR
SET=$1; OUT=$2
source "$EVAL/env/cluster.sh"; source "$EVAL/env/twas.sh"; use_R; threads 1
case $SET in dev) RC="17 22"; SC="16 17 18 19 20 21 22";; test) RC="19 20 21"; SC="9 10 11 12 13 14 15";; esac
G=$TWAS_GWAS; P=$TWAS_DATA/panels
cd $FUSION_DIR
if [ $SET = multi ]; then      # many traits x one panel: 50 simulated GWAS x CMC brain panel, chromosomes 21 and 22
  for t in $(seq 1 50); do for C in 21 22; do
    $TI assoc.sim50_$t.chr$C $OUT/perf.tsv -- Rscript FUSION.assoc_test.R --sumstats $G/sim50.multi.$t.sumstats.gz --weights $P/CMC.multi.pos \
        --weights_dir $P/ --ref_ld_chr $LDREF/1000G.EUR. --chr $C --out $OUT/sim50.$t.$C.dat
  done; done
  exit 0
fi
for C in $RC; do      # real data: prostate-cancer GWAS x CMC brain panel
  $TI assoc.PRAD.chr$C $OUT/perf.tsv -- Rscript FUSION.assoc_test.R --sumstats $G/PRAD.$SET.sumstats.gz --weights $P/CMC.$SET.pos \
      --weights_dir $P/ --ref_ld_chr $LDREF/1000G.EUR. --chr $C --out $OUT/PRAD.$C.dat
done
for C in $RC; do
  $TI post.PRAD.chr$C $OUT/perf.tsv -- Rscript FUSION.post_process.R --input $OUT/PRAD.$C.dat --sumstats $G/PRAD.$SET.sumstats.gz \
      --ref_ld_chr $LDREF/1000G.EUR. --chr $C --out $OUT/PRAD.$C --save_loci --locus_win 100000
done
for t in 1 2 3 4 5 6 7 8; do for C in $SC; do      # simulated GWAS x simulated panel
  $TI assoc.sim$t.chr$C $OUT/perf.tsv -- Rscript FUSION.assoc_test.R --sumstats $G/sim.$SET.$t.sumstats.gz --weights $P/SIM.$SET.pos \
      --weights_dir $P/ --ref_ld_chr $LDREF/1000G.EUR. --chr $C --out $OUT/sim.$t.$C.dat
done; done
