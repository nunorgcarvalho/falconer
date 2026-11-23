#!/bin/bash
# Re-run every fasttwas step on the real-data benchmark (CMC brain panel, PRAD GWAS, 50 simulated traits)
# with the final code, compare with the stored FUSION / pyfocus outputs and record timings.
ROOT=$FT_ROOT; L=$LDREF; W=$ROOT/work; F=$W/final
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rm -rf $F; mkdir -p $F/assoc $F/assoc8 $F/sim $F/post $F/focus
T="/usr/bin/python3 jobs/timeit.py"
$T final.convert work/timings.tsv -- python3 src/fasttwas.py convert --weights $WEIGHTS/CMC.BRAIN.RNASEQ.pos --weights_dir $WEIGHTS/ --out $F/CMC.npz --threads 8
P=$F/CMC.npz
$T final.assoc.PRAD.t1 work/timings.tsv -- python3 src/fasttwas.py assoc --sumstats $W/gwas/PRAD.sumstats.gz --weights $P --ref_ld_chr $L/1000G.EUR. --out "$F/assoc/PRAD.{chr}.dat" --threads 1
$T final.assoc.PRAD.t8 work/timings.tsv -- python3 src/fasttwas.py assoc --sumstats $W/gwas/PRAD.sumstats.gz --weights $P --ref_ld_chr $L/1000G.EUR. --out "$F/assoc8/PRAD.{chr}.dat" --threads 8
SS=$(for t in $(seq 1 50); do printf "%s," $W/gwas/sim50.$t.sumstats.gz; done | sed "s/,$//")
OUT=$(for t in $(seq 1 50); do printf "%s," "$F/sim/sim$t.{chr}.dat"; done | sed "s/,$//")
$T final.assoc.sim50.t8 work/timings.tsv -- python3 src/fasttwas.py assoc --sumstats $SS --weights $P --ref_ld_chr $L/1000G.EUR. --out "$OUT" --threads 8
$T final.post.PRAD work/timings.tsv -- python3 src/fasttwas.py post --input "$W/fusion/CMC.BRAIN.RNASEQ.PRAD.{chr}.dat" --sumstats $W/gwas/PRAD.sumstats.gz --ref_ld_chr $L/1000G.EUR. --weights $P --chr $(seq -s, 1 22) --out $F/post/PRAD --save_loci --locus_win 100000 > $F/post.stdout 2>&1
$T final.focus.single work/timings.tsv -- python3 src/fasttwas.py focus $W/gwas/PRAD.sumstats.gz $L/1000G.EUR. $W/focus/CMC.EUR.db --locations 37:EUR --prior-prob gencode37 -o $F/focus/PRAD > $F/focus.single.stdout 2>&1
$T final.focus.MA work/timings.tsv -- python3 src/fasttwas.py focus $W/gwas/PRAD.sumstats.gz:$W/gwas/sim50.3.sumstats.gz $L/1000G.EUR.:$L/1000G.AFR.nomono. $W/focus/CMC.EUR.db:$W/focus/CMC.EUR.db --locations 37:EUR-AFR --prior-prob gencode37 -o $F/focus/MA > $F/focus.ma.stdout 2>&1
{
echo "## TWAS (PRAD, 1 process) vs FUSION.assoc_test.R"
for C in $(seq 1 22); do python3 src/bench/compare_tables.py $W/fusion/CMC.BRAIN.RNASEQ.PRAD.$C.dat $F/assoc/PRAD.$C.dat --key ID --ignore PANEL,FILE --label PRAD.chr$C; done
[ -f $W/fusion/CMC.BRAIN.RNASEQ.PRAD.6.dat.MHC ] && python3 src/bench/compare_tables.py $W/fusion/CMC.BRAIN.RNASEQ.PRAD.6.dat.MHC $F/assoc/PRAD.6.dat.MHC --key ID --ignore PANEL,FILE --label PRAD.chr6.MHC
echo "## TWAS 8 processes vs 1 process (byte comparison)"
for C in $(seq 1 22); do cmp -s $F/assoc/PRAD.$C.dat $F/assoc8/PRAD.$C.dat || echo "chr$C differs"; done; echo done
echo "## 50-trait run: traits sim1, sim2 vs FUSION"
for S in sim1 sim2; do for C in $(seq 1 22); do python3 src/bench/compare_tables.py $W/fusion/CMC.BRAIN.RNASEQ.$S.$C.dat $F/sim/$S.$C.dat --key ID --ignore PANEL,FILE --label $S.chr$C; done; done
echo "## post_process vs FUSION.post_process.R"
for f in $(cd $W/fusion_post; ls PRAD.*.joint_included.dat PRAD.*.joint_dropped.dat PRAD.*.cond 2>/dev/null); do
  if [ -f $F/post/$f ]; then python3 src/bench/compare_tables.py $W/fusion_post/$f $F/post/$f --ignore FILE --label $f; else echo "$f MISSING"; fi; done
echo "## FOCUS vs pyfocus"
(f=1; for c in $(seq 1 22); do x=$W/focus/pyfocus.PRAD.$c.focus.tsv; [ -f $x ] || continue; if [ $f = 1 ]; then head -1 $x; f=0; fi; tail -n +2 $x; done) > $F/focus/pyfocus.PRAD.all.tsv
python3 src/bench/compare_tables.py $F/focus/pyfocus.PRAD.all.tsv $F/focus/PRAD.focus.tsv --key block,ens_gene_id,mol_name --label FOCUS.single
python3 src/bench/compare_tables.py $W/focus/pyfocus.MAn.all.focus.tsv $F/focus/MA.focus.tsv --key block,ens_gene_id,mol_name --label FOCUS.MA
} > $F/compare.txt 2>&1
grep -c "OK" $F/compare.txt; grep -v "	OK	" $F/compare.txt | head -40
