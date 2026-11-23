#!/bin/bash
# joint/conditional step: fasttwas post on the real-data benchmark and the simulated pipeline, compared with FUSION.post_process.R
ROOT=$FT_ROOT; L=$LDREF; W=$ROOT/work; F=$W/final; P=$W/pipe
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rm -rf $F/post $P/post_fast; mkdir -p $F/post $P/post_fast
/usr/bin/python3 jobs/timeit.py final.post.PRAD work/timings.tsv -- python3 src/fasttwas.py post --input "$W/fusion/CMC.BRAIN.RNASEQ.PRAD.{chr}.dat" --sumstats $W/gwas/PRAD.sumstats.gz --ref_ld_chr $L/1000G.EUR. --weights $F/CMC.npz --chr $(seq -s, 1 22) --out "$F/post/PRAD.{chr}" --save_loci --locus_win 100000 > $F/post.stdout 2>&1
for T in 1 2 3; do
  /usr/bin/python3 jobs/timeit.py fast.post.pipe.t$T work/timings.tsv -- python3 src/fasttwas.py post --input "$P/twas_fast/t$T.{chr}.dat" --sumstats $P/gwas/eur.$T.sumstats.gz --ref_ld_chr $L/1000G.EUR. --weights $P/wfast_eur.npz --chr $(seq -s, 1 22) --out "$P/post_fast/t$T.{chr}" --save_loci --locus_win 100000 > $P/post_fast.t$T.stdout 2>&1
done
for f in $(cd $W/fusion_post; ls PRAD.*.joint_included.dat PRAD.*.joint_dropped.dat PRAD.*.cond 2>/dev/null); do
  if [ -f $F/post/$f ]; then python3 src/bench/compare_tables.py $W/fusion_post/$f $F/post/$f --ignore FILE --label $f; else echo "$f MISSING"; fi; done > $F/compare_post.txt 2>&1
for T in 1 2 3; do for f in $(cd $P/post_fusion; ls t$T.*.joint_included.dat t$T.*.joint_dropped.dat t$T.*.cond 2>/dev/null); do
  if [ -f $P/post_fast/$f ]; then python3 src/bench/compare_tables.py $P/post_fusion/$f $P/post_fast/$f --ignore FILE --label $f; else echo "$f MISSING in fast"; fi
done; done > $P/compare_post.txt 2>&1
for x in $F/compare_post.txt $P/compare_post.txt; do echo $x; awk "{n++; if(\$2==\"OK\")ok++} END{print n\" files, \"ok\" OK\"}" $x; grep -v "	OK	" $x | head -12; done
ls $P/post_fusion | grep -c "cond\|dat"; ls $P/post_fast | grep -c "cond\|dat"
