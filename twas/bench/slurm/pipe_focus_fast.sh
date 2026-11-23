#!/bin/bash
ROOT=$FT_ROOT; L=$LDREF; P=$ROOT/work/pipe
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/python3 jobs/timeit.py fast.focus.pipe1 work/timings.tsv -- python3 src/fasttwas.py focus $P/gwas/eur.1.sumstats.gz $L/1000G.EUR. $P/wfast_eur.npz --locations 37:EUR --prior-prob gencode37 --p-threshold 5e-8 -o $P/focus/fast.single
/usr/bin/python3 jobs/timeit.py fast.focus.pipeMA work/timings.tsv -- python3 src/fasttwas.py focus $P/gwas/eur.1.sumstats.gz:$P/gwas/afr.1.sumstats.gz $L/1000G.EUR.:$L/1000G.AFR.nomono. $P/wfast_eur.npz:$P/wfast_afr.npz --locations 37:EUR-AFR --prior-prob gencode37 --p-threshold 5e-8 -o $P/focus/fast.ma
for m in single ma; do
  (f=1; for c in $(seq 1 22); do x=$P/focus/pyfocus.$m.$c.focus.tsv; [ -f $x ] || continue; if [ $f = 1 ]; then head -1 $x; f=0; fi; tail -n +2 $x; done) > $P/focus/pyfocus.$m.all.focus.tsv
  python3 src/bench/compare_tables.py $P/focus/pyfocus.$m.all.focus.tsv $P/focus/fast.$m.focus.tsv --key block,ens_gene_id,mol_name --label FOCUS.$m
done
