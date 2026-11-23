#!/bin/bash
# fasttwas post on the TWAS tables written by FUSION (identical input), simulated pipeline, traits 1-3
ROOT=$FT_ROOT; L=$LDREF; P=$ROOT/work/pipe
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rm -rf $P/post_fast_same; mkdir -p $P/post_fast_same
for T in 1 2 3; do
  python3 src/fasttwas.py post --input "$P/twas_fusion/t$T.{chr}.dat" --sumstats $P/gwas/eur.$T.sumstats.gz --ref_ld_chr $L/1000G.EUR. --chr $(seq -s, 1 22) --out "$P/post_fast_same/t$T.{chr}" --save_loci --locus_win 100000 > $P/post_fast_same.t$T.stdout 2>&1
done
for T in 1 2 3; do for f in $(cd $P/post_fusion; ls t$T.*.joint_included.dat t$T.*.joint_dropped.dat t$T.*.cond 2>/dev/null); do
  if [ -f $P/post_fast_same/$f ]; then python3 src/bench/compare_tables.py $P/post_fusion/$f $P/post_fast_same/$f --label $f; else echo "$f MISSING in fast"; fi
done; done > $P/compare_post_same.txt 2>&1
awk "{n++; if(\$2==\"OK\")ok++} END{print n\" files, \"ok\" OK\"}" $P/compare_post_same.txt; grep -v "	OK	" $P/compare_post_same.txt | cut -c1-170 | head -20
