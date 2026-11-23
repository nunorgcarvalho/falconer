#!/bin/bash
# MA-FOCUS on the simulated pipeline.  step db: per-ancestry databases with aligned model ids (pyfocus pairs
# models across databases by gene, model id, tissue and ref_name); step py: pyfocus, one chromosome; step fast.
ROOT=$FT_ROOT; L=$LDREF; P=$ROOT/work/pipe; C=$SLURM_ARRAY_TASK_ID
cd $ROOT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case $1 in
db) PY=$FT_ENVS/focus39/bin/python
    (tail -n +2 $P/wfast_eur.pos; tail -n +2 $P/wfast_afr.pos) | cut -f3 | sort -u > $P/focus/ma_ids.txt
    for pop in eur afr; do $PY src/bench/make_focus_db.py $P/wfast_$pop.npz "" $P/focus/${pop}_ma.db --name sim --tissue sim --assay rnaseq --ids $P/focus/ma_ids.txt; done ;;
py) /usr/bin/python3 jobs/timeit.py pyfocus.pipeMA.chr$C work/timings.tsv -- $FT_ENVS/focus39/bin/focus finemap $P/gwas/eur.1.sumstats.gz:$P/gwas/afr.1.sumstats.gz $L/1000G.EUR.$C:$L/1000G.AFR.nomono.$C $P/focus/eur_ma.db:$P/focus/afr_ma.db --chr $C --locations 37:EUR-AFR --prior-prob gencode37 --p-threshold 5e-8 -o $P/focus/pyfocus.ma2.$C ;;
fast) module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
    /usr/bin/python3 jobs/timeit.py fast.focus.pipeMA work/timings.tsv -- python3 src/fasttwas.py focus $P/gwas/eur.1.sumstats.gz:$P/gwas/afr.1.sumstats.gz $L/1000G.EUR.:$L/1000G.AFR.nomono. $P/wfast_eur.npz:$P/wfast_afr.npz --locations 37:EUR-AFR --prior-prob gencode37 --p-threshold 5e-8 -o $P/focus/fast.ma2
    python3 src/fasttwas.py focus $P/gwas/eur.1.sumstats.gz:$P/gwas/afr.1.sumstats.gz $L/1000G.EUR.:$L/1000G.AFR.nomono. $P/focus/eur_ma.db:$P/focus/afr_ma.db --locations 37:EUR-AFR --prior-prob gencode37 --p-threshold 5e-8 -o $P/focus/fastdb.ma2
    (f=1; for c in $(seq 1 22); do x=$P/focus/pyfocus.ma2.$c.focus.tsv; [ -s $x ] || continue; if [ $f = 1 ]; then head -1 $x; f=0; fi; tail -n +2 $x; done) > $P/focus/pyfocus.ma2.all.focus.tsv
    wc -l $P/focus/pyfocus.ma2.all.focus.tsv $P/focus/fast.ma2.focus.tsv $P/focus/fastdb.ma2.focus.tsv
    python3 src/bench/compare_tables.py $P/focus/pyfocus.ma2.all.focus.tsv $P/focus/fastdb.ma2.focus.tsv --key block,ens_gene_id,mol_name --label MA-FOCUS.same-db | cut -c1-300
    python3 src/bench/compare_tables.py $P/focus/pyfocus.ma2.all.focus.tsv $P/focus/fast.ma2.focus.tsv --key block,ens_gene_id,mol_name --ignore tissue,ref_name --label MA-FOCUS.panels-directly | cut -c1-300 ;;
esac
