#!/bin/bash
# pyfocus baseline on the simulated pipeline, one chromosome per array task.  usage: pipe_focus_arr.sh single|ma
ROOT=$FT_ROOT; C=$SLURM_ARRAY_TASK_ID; L=$LDREF; P=$ROOT/work/pipe
cd $ROOT; mkdir -p $P/focus
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
F=$FT_ENVS/focus39/bin/focus
if [ "$1" = "single" ]; then
  /usr/bin/python3 jobs/timeit.py pyfocus.pipe1.chr$C work/timings.tsv -- $F finemap $P/gwas/eur.1.sumstats.gz $L/1000G.EUR.$C $P/focus/eur.db --chr $C --locations 37:EUR --prior-prob gencode37 --p-threshold 5e-8 -o $P/focus/pyfocus.single.$C
else
  /usr/bin/python3 jobs/timeit.py pyfocus.pipeMA.chr$C work/timings.tsv -- $F finemap $P/gwas/eur.1.sumstats.gz:$P/gwas/afr.1.sumstats.gz $L/1000G.EUR.$C:$L/1000G.AFR.nomono.$C $P/focus/eur.db:$P/focus/afr.db --chr $C --locations 37:EUR-AFR --prior-prob gencode37 --p-threshold 5e-8 -o $P/focus/pyfocus.ma.$C
fi
