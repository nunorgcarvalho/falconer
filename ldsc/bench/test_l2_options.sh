#!/bin/bash
# Equivalence test of --l2 over LDSC's option space, on a small panel WITH missing
# genotypes.  Every case is run with (1) reference LDSC, (2) fastldsc (C kernel),
# (3) fastldsc with the NumPy fallback, and the outputs are compared.
#
# usage: test_l2_options.sh REF_LDSC_CMD FASTLDSC_CMD BFILE WORKDIR [REF2_LDSC_CMD]
#   REF_LDSC_CMD e.g. "/path/env/bin/python /path/ldsc/ldsc.py"
#   FASTLDSC_CMD e.g. "python3 /path/fastldsc.py"
#   REF2_LDSC_CMD: second reference (e.g. the original Python 2 LDSC), used for the
#   cases in which the first reference itself fails
REF=$1; FAST=$2; BFILE=$3; W=$4; REF2=$5
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p $W; D=$W/t
[ -f $D.bed ] || python3 $HERE/make_test_data.py $BFILE $D 6000 1
rm -f $W/summary.tsv
run() { # name, args...
  name=$1; shift
  rm -f $W/ref.$name.* $W/fast.$name.* $W/numpy.$name.*
  $REF --l2 --bfile $D "$@" --out $W/ref.$name > $W/ref.$name.stdout 2>&1
  which=ref1
  if [ ! -f $W/ref.$name.l2.ldscore.gz ] && [ -n "$REF2" ]; then
    $REF2 --l2 --bfile $D "$@" --out $W/ref.$name > $W/ref.$name.stdout2 2>&1; which=ref2
  fi
  $FAST --l2 --bfile $D "$@" --out $W/fast.$name --n-threads 4 > $W/fast.$name.stdout 2>&1
  FASTLDSC_NO_KERNEL=1 $FAST --l2 --bfile $D "$@" --out $W/numpy.$name > $W/numpy.$name.stdout 2>&1
  for v in fast numpy; do
    if [ ! -f $W/ref.$name.l2.ldscore.gz ]; then echo -e "$name\t$v\tREFERENCE FAILED" | tee -a $W/summary.tsv; continue; fi
    a=$(cmp -s <(zcat $W/ref.$name.l2.ldscore.gz) <(zcat $W/$v.$name.l2.ldscore.gz 2>/dev/null) && echo identical || echo DIFFERENT)
    b=$(cmp -s $W/ref.$name.l2.M $W/$v.$name.l2.M && cmp -s $W/ref.$name.l2.M_5_50 $W/$v.$name.l2.M_5_50 && echo identical || echo DIFFERENT)
    c=""; [ -f $W/ref.$name.annot.gz ] && c=$(cmp -s <(zcat $W/ref.$name.annot.gz) <(zcat $W/$v.$name.annot.gz 2>/dev/null) && echo "annot identical" || echo "annot DIFFERENT")
    echo -e "$name\t$v\t$which\tldscore $a\tM $b\t$c" | tee -a $W/summary.tsv
  done
}
run cm1            --ld-wind-cm 1
run cm0.1          --ld-wind-cm 0.1
run kb500          --ld-wind-kb 500
run snps300        --ld-wind-snps 300
run whole          --ld-wind-cm 500 --yes-really
run chunk7         --ld-wind-cm 1 --chunk-size 7
run chunk200       --ld-wind-cm 1 --chunk-size 200
run maf05          --ld-wind-cm 1 --maf 0.05
run keep           --ld-wind-cm 1 --keep $D.keep
run extract        --ld-wind-cm 1 --extract $D.extract
run print          --ld-wind-cm 1 --print-snps $D.print
run annot          --ld-wind-cm 1 --annot $D.annot.gz
run annot_int      --ld-wind-cm 1 --annot $D.int.annot.gz
run annot_thin     --ld-wind-cm 1 --annot $D.thin.annot.gz --thin-annot
run annot_keep_maf --ld-wind-cm 1 --annot $D.annot.gz --keep $D.keep --maf 0.01 --print-snps $D.print
run annot_kb_c13   --ld-wind-kb 200 --annot $D.annot.gz --chunk-size 13
run per_allele     --ld-wind-cm 1 --per-allele
run pq_exp         --ld-wind-cm 1 --pq-exp 0.5 --annot $D.annot.gz
run cts_bin        --ld-wind-cm 1 --cts-bin $D.cts --cts-breaks 0.25,0.5,0.75 --cts-names V
echo; echo "cases: $(cut -f1 $W/summary.tsv | sort -u | wc -l)   failures: $(grep -c -E 'DIFFERENT|FAILED' $W/summary.tsv)"
