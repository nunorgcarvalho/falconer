#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: sim.sh N NSNPS TAG SEED [extra]
N=$1; M=$2; TAG=$3; SEED=$4; shift 4
ROOT=$FALCONER_WORK; W=$FALCONER_SCRATCH/greml/$TAG; mkdir -p $W
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python3 $ROOT/greml/sim/simulate_cohort.py --bfile-chr $FALCONER_REF/LDSC/WGT/1000G.EUR.QC.hm3_noMHC. --n $N --n-snps $M --seed $SEED --out $W/$TAG "$@"
