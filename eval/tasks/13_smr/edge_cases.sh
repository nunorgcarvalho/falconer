#!/bin/bash
# Behaviour outside the recorded sets: irregular GWAS files, missing genotype calls in the panel and
# non-default options, the published program against falconer smr (not timed).
#   usage: edge_cases.sh OUTDIR        (needs the staged multi set; writes OUTDIR/edge.tsv)
OUT=$1
source "$EVAL/env/cluster.sh"; source "$EVAL/env/smr.sh"; use_py312; threads 1
T=$EVAL/tasks/13_smr; M=$SMR_DATA/multi; E=$SMR_DATA/edge
mkdir -p $OUT
[ -s $E/messy.ma ] || python3 $T/make_edge.py --suite $SUITE --data $M --out $E || exit 1
: > $OUT/edge.tsv
one() {  # one NAME BFILE GWAS [options common to both programs]
  local name=$1 bfile=$2 gwas=$3; shift 3
  $SMR_BIN --bfile $bfile --gwas-summary $gwas --beqtl-summary $M/eqtl --out $OUT/ref.$name "$@" > $OUT/ref.$name.log 2>&1; local r1=$?
  $FALCONER_SMR --bfile $bfile --sumstats $gwas --names t --beqtl-summary $M/eqtl --out $OUT/ours.$name "$@" > $OUT/ours.$name.log 2>&1; local r2=$?
  python3 $T/compare_smr.py $name $OUT/ref.$name.smr $OUT/ours.$name.t.smr $r1 $r2 $OUT/ref.$name.snp_failed_freq_ck.list \
      $OUT/ours.$name.t.snp_failed_freq_ck.list | tee -a $OUT/edge.tsv
}
G=$M/gwas/sim1.ma
one defaults_missing_calls $E/ref $G
one messy_gwas $M/ref $E/messy.ma
one messy_gwas_missing_calls $E/ref $E/messy.ma
one no_gwas_freq $M/ref $E/nofreq.ma
one bad_freq_stops $M/ref $E/badfreq.ma
one bad_freq_allowed $M/ref $E/badfreq.ma --diff-freq-prop 0.2
one diff_freq_0.1 $E/ref $E/messy.ma --diff-freq 0.1 --diff-freq-prop 0.5
one no_freq_check $M/ref $E/badfreq.ma --disable-freq-ck
one peqtl_heidi_1e-5 $M/ref $G --peqtl-heidi 1e-5
one ld_upper_0.7 $M/ref $G --ld-upper-limit 0.7
one ld_lower_0.2 $M/ref $G --ld-lower-limit 0.2
one heidi_max_m_8 $M/ref $G --heidi-max-m 8
one heidi_min_m_10 $M/ref $G --heidi-min-m 10 --heidi-max-m 12
one heidi_max_m_100 $M/ref $G --heidi-max-m 100
one cis_wind_200 $M/ref $G --cis-wind 200
one peqtl_smr_1e-20 $M/ref $G --peqtl-smr 1e-20
one peqtl_smr_1e-3 $M/ref $G --peqtl-smr 1e-3
one heidi_off $M/ref $G --heidi-off
