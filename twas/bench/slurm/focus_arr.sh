#!/bin/bash
# array over chromosomes. usage: focus_arr.sh MODE(single|ma)
ROOT=$FT_ROOT; C=$SLURM_ARRAY_TASK_ID; L=$LDREF
cd $ROOT
if [ "$1" = "single" ]; then
  jobs/focus_base.sh PRAD work/gwas/PRAD.sumstats.gz $L/1000G.EUR.$C work/focus/CMC.EUR.db $C
else
  export LOCS=37:EUR-AFR
  /usr/bin/python3 jobs/timeit.py pyfocus.MAn.chr$C work/timings.tsv -- $FT_ENVS/focus39/bin/focus finemap work/gwas/PRAD.sumstats.gz:work/gwas/sim50.3.sumstats.gz $L/1000G.EUR.$C:$L/1000G.AFR.nomono.$C work/focus/CMC.EUR.db:work/focus/CMC.EUR.db --chr $C --locations 37:EUR-AFR --prior-prob gencode37 -o work/focus/pyfocus.MAn.$C
fi
