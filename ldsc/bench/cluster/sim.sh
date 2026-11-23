#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: sim.sh NTRAITS SEED OUTTAG [extra args]
NT=$1; SEED=$2; TAG=$3; shift 3
ROOT=$FALCONER_WORK
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
python3 $ROOT/ldsc/sim/simulate_sumstats.py --bfile-chr $FALCONER_REF/LDSC/REF/1000G.EUR.QC. --annot-chr $FALCONER_REF/LDSC/baselineLD_v2.2/baselineLD. --print-snps $FALCONER_REF/LDSC/WGT/baseline.snp --n-traits $NT --seed $SEED --enrich Coding_UCSC:8,Conserved_LindbladToh:6,Enhancer_Hoffman:3 --out $ROOT/work/sim/$TAG "$@"
