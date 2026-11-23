#!/bin/bash
# fast TWAS (20 traits at once) + joint/conditional tests on the fast-computed weights; compare with the FUSION chain
TH=${1:-8}
ROOT=$FT_ROOT; P=$ROOT/work/pipe; L=$LDREF
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p $P/twas_fast $P/post_fast
SS=$(for t in $(seq 1 20); do printf "%s," $P/gwas/eur.$t.sumstats.gz; done | sed "s/,$//")
OUT=$(for t in $(seq 1 20); do printf "%s," "$P/twas_fast/t$t.{chr}.dat"; done | sed "s/,$//")
/usr/bin/python3 jobs/timeit.py fast.assoc.pipe.20traits.t$TH work/timings.tsv -- python3 src/fasttwas.py assoc --sumstats $SS --weights $P/wfast_eur.npz --ref_ld_chr $L/1000G.EUR. --out "$OUT" --threads $TH
/usr/bin/python3 jobs/timeit.py fast.assoc.pipe.1trait.t1 work/timings.tsv -- python3 src/fasttwas.py assoc --sumstats $P/gwas/eur.1.sumstats.gz --weights $P/wfast_eur.npz --ref_ld_chr $L/1000G.EUR. --out "$P/twas_fast/single.t1.{chr}.dat" --threads 1
for T in 1 2 3; do
  /usr/bin/python3 jobs/timeit.py fast.post.pipe.t$T work/timings.tsv -- python3 src/fasttwas.py post --input "$P/twas_fast/t$T.{chr}.dat" --sumstats $P/gwas/eur.$T.sumstats.gz --ref_ld_chr $L/1000G.EUR. --weights $P/wfast_eur.npz --chr $(seq -s, 1 22) --out $P/post_fast/t$T --save_loci --locus_win 100000 > $P/post_fast/t$T.stdout 2>&1
done
echo "=== TWAS: FUSION weights + FUSION.assoc_test.R  vs  fast weights + fast assoc"
for T in 1 2 3; do for C in $(seq 1 22); do
  [ -f $P/twas_fusion/t$T.$C.dat ] && python3 src/bench/compare_tables.py $P/twas_fusion/t$T.$C.dat $P/twas_fast/t$T.$C.dat --key ID --ignore PANEL,FILE --label t$T.chr$C
done; done > $P/compare_twas.txt 2>&1
awk "{n++; if(\$2==\"OK\")ok++} END{print n\" tables, \"ok\" OK\"}" $P/compare_twas.txt; grep -v "OK" $P/compare_twas.txt | head -20
echo "=== post_process outputs"
for T in 1 2 3; do for f in $(cd $P/post_fusion; ls t$T.*.joint_included.dat t$T.*.joint_dropped.dat t$T.*.cond 2>/dev/null); do
  g=$(echo $f | sed "s/^t$T\.\([0-9]*\)\./t$T.\1./")
  if [ -f $P/post_fast/$f ]; then python3 src/bench/compare_tables.py $P/post_fusion/$f $P/post_fast/$f --ignore FILE --label $f; else echo "$f MISSING in fast"; fi
done; done > $P/compare_post.txt 2>&1
awk "{n++; if(\$2==\"OK\")ok++} END{print n\" files, \"ok\" OK\"}" $P/compare_post.txt; grep -v "OK" $P/compare_post.txt | head -20
ls $P/post_fusion | sed "s/.*\.\([a-z_]*\(\.dat\|\.cond\|\.stdout\)\)$/\1/" | sort | uniq -c; ls $P/post_fast | sed "s/.*\.\([a-z_]*\(\.dat\|\.cond\|\.stdout\)\)$/\1/" | sort | uniq -c
